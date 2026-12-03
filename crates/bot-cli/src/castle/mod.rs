//! Thin HTTP/1.0 runner for Gym Leader's Castle (`nc2000-bot castle`).
//!
//! Architecture:
//!   http.rs      — strict HTTP/1.0 + EUC-JP + canonical PD0 cookie
//!   page.rs      — stateless HTML/PDAT parser & Japanese vocabulary
//!   transpile.rs — stateless LLOG -> canonical PS protocol lines + |request| + ActionTable
//!   session.rs   — pure I/O-free 1-game session wrapping persistent ProtocolAgent
//!   mod.rs       — thin polling/submission loop, plaintext logs, NDJSON --events-stdout

pub mod http;
pub mod page;
pub mod session;
pub mod transpile;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nc2000_bot::{BeliefPrior, PickPrior, SplitMix64};
use nc2000_engine::dex::Dex;
use serde_json::{json, Value};
use url::Url;

use crate::assets::{
    live_search, load_dex, load_learnsets, os_entropy_u64, provenance, search_profiles,
    utc_now_file_stamp, utc_now_iso,
};
use crate::castle::http::{
    encode_euc_jp_percent, prepare_castle_team, same_origin, HttpResponse, PbsHttpClient,
};
use crate::castle::page::{
    classify_page, parse_battle_turn_html, parse_pdat_html, parse_room_turn_limit,
    parse_team_preview_html, resolve_bot_outcome, PageKind, ParsedPreview,
};
use crate::castle::session::{
    base_meta_pool, castle_ruleset_for_lturn, legal_options_json, options_signature,
    CastleSession, SessionConfig,
};
use crate::castle::transpile::TurnPhase;
use crate::logger::{append_jsonl, safe_eprintln, safe_println, write_text_atomic};
use crate::teams::{embedded_v5_pool, load_pool_file, load_team_dir, pick_team, ChosenTeam, TeamPool};

#[derive(Debug, Clone)]
pub struct CastleArgs {
    /// PBS room letter (C..O), Castle alias (第1..第6), or full PS.cgi URL
    pub room: String,
    /// Trainer name registered in PS.cgi
    pub name: String,
    /// Entry password (never logged)
    pub pass: String,
    /// Host entry comment
    pub msg: String,
    /// Room entry mode: host | join | auto
    pub mode: String,
    /// Team spec: pool:random | pool:ID | pool:IDX | FILE.json | FILE.txt
    pub team: String,
    /// Custom own-team pool JSON override
    pub pool: Option<String>,
    /// Directory of Showdown .txt teams override
    pub team_dir: Option<String>,
    /// Override fixed battle search iterations (disables adaptive)
    pub iters: Option<u32>,
    /// Override team preview search iterations
    pub preview_iters: Option<u32>,
    /// Base RNG seed
    pub seed: Option<u64>,
    /// Polling interval while waiting (ms)
    pub poll_ms: u64,
    /// Max seconds to wait for opponent before leaving empty room (0 = none)
    pub host_timeout_sec: u64,
    /// Number of games to play (0 = unlimited)
    pub games: u64,
    /// Turn time limit field when hosting as P1 (0 = unlimited)
    pub tlimit: u32,
    /// Max turn limit field when hosting as P1 (0 = unlimited -> castle-free)
    pub lturn: u16,
    /// Disable human-like minimum pacing delays
    pub no_human_delay: bool,
    /// Uniform legal driver (no search)
    pub random: bool,
    /// Emit NDJSON lifecycle events to stdout (diagnostic logs go to stderr)
    pub events_stdout: bool,
    /// Directory for plaintext decision/match/anomaly/raw-HTML logs
    pub log_dir: Option<String>,
    /// Optional community belief prior JSON path
    pub belief_prior: Option<String>,
    /// Optional team preview pick prior JSON path
    pub pick_prior: Option<String>,
    /// Minimal diagnostic logging
    pub quiet: bool,
}

impl Default for CastleArgs {
    fn default() -> Self {
        Self {
            room: "K".to_string(),
            name: "nc2000bot".to_string(),
            pass: "nc2pass".to_string(),
            msg: "よろしくおねがいします".to_string(),
            mode: "host".to_string(),
            team: "pool:random".to_string(),
            pool: None,
            team_dir: None,
            iters: None,
            preview_iters: None,
            seed: None,
            poll_ms: 2500,
            host_timeout_sec: 240,
            games: 1,
            tlimit: 0,
            lturn: 0,
            no_human_delay: false,
            random: false,
            events_stdout: false,
            log_dir: None,
            belief_prior: None,
            pick_prior: None,
            quiet: false,
        }
    }
}

/// Resolve room specifier into a canonical query-free `http://...PS.cgi` base URL and room tag.
/// Rejects `https://` and non-HTTP schemes up front so credentials are never written over raw TCP.
pub fn resolve_room_url(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    if trimmed.contains("://") {
        let mut parsed =
            Url::parse(trimmed).map_err(|e| format!("invalid --room URL `{trimmed}`: {e}"))?;
        if parsed.scheme() != "http" {
            return Err(format!(
                "unsupported --room URL scheme `{}` (Castle HTTP client supports http:// only)",
                parsed.scheme()
            ));
        }
        parsed.set_query(None);
        parsed.set_fragment(None);
        let clean = parsed.to_string();
        let tag = clean
            .split("/PBS/_/")
            .nth(1)
            .and_then(|s| s.split('/').next())
            .unwrap_or("ROOM")
            .to_ascii_uppercase();
        return Ok((clean, tag));
    }
    let mapped = match trimmed {
        "第1" | "第一" | "第１" => "C",
        "第2" | "第二" | "第２" => "D",
        "第3" | "第三" | "第３" => "E",
        "第4" | "第四" | "第４" => "F",
        "第5" | "第五" | "第５" => "G",
        "第6" | "第六" | "第６" => "H",
        other => other,
    };
    let letter: String = mapped
        .chars()
        .map(|c| match c as u32 {
            0xFF21..=0xFF3A => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            0xFF41..=0xFF5A => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            _ => c,
        })
        .collect::<String>()
        .to_ascii_uppercase();
    let tag = if letter.len() == 1 && letter.chars().all(|c| c.is_ascii_alphabetic()) {
        letter
    } else {
        "K".to_string()
    };
    Ok((format!("http://psense.lib.net/PBS/_/{tag}/PS.cgi"), tag))
}

/// Build a companion URL (`?ACTION=PDAT` / `?ACTION=LLOG`) cleanly using URL query APIs,
/// replacing any pre-existing query parameters instead of appending a second `?`.
pub fn url_with_action(base_url: &str, action: &str) -> Result<String, String> {
    let mut parsed =
        Url::parse(base_url).map_err(|e| format!("bad room URL `{base_url}`: {e}"))?;
    parsed.set_fragment(None);
    parsed
        .query_pairs_mut()
        .clear()
        .append_pair("ACTION", action);
    Ok(parsed.to_string())
}

fn emit_event(enabled: bool, value: &Value) {
    if !enabled {
        return;
    }
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{value}");
    let _ = out.flush();
}

fn diag(args: &CastleArgs, msg: &str) {
    if args.quiet {
        return;
    }
    if args.events_stdout {
        safe_eprintln(&format!("[castle:{}] {msg}", args.name));
    } else {
        safe_println(&format!("[castle:{}] {msg}", args.name));
    }
}

fn sleep_ctrl(is_shutdown: &dyn Fn() -> bool, dur: Duration) -> bool {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if is_shutdown() {
            return false;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(rem.min(Duration::from_millis(100)));
    }
    !is_shutdown()
}

fn is_shutdown_ctrl(is_shutdown: &dyn Fn() -> bool) -> bool {
    is_shutdown()
}

fn human_delay(no_delay: bool, is_shutdown: &dyn Fn() -> bool, started: Instant, min_ms: u64) {
    if no_delay {
        return;
    }
    let elapsed = started.elapsed().as_millis() as u64;
    if elapsed < min_ms {
        let _ = sleep_ctrl(is_shutdown, Duration::from_millis(min_ms - elapsed));
    }
}

pub fn run(args: CastleArgs) -> Result<(), String> {
    run_with_hooks(args, || false, |_, _, _| {})
}

pub fn run_with_hooks<S, F>(
    args: CastleArgs,
    is_shutdown: S,
    mut on_entry: F,
) -> Result<(), String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
{
    if !matches!(args.mode.as_str(), "host" | "join" | "auto") {
        return Err(format!(
            "invalid --mode `{}` (expected host | join | auto)",
            args.mode
        ));
    }

    let (room_url, room_tag) = resolve_room_url(&args.room)?;
    let dex = load_dex();
    let learnsets = load_learnsets();
    let ls_cfg = live_search();
    let profiles = search_profiles();

    let adaptive_battle = args.iters.is_none();
    let battle_iters = args.iters.unwrap_or_else(|| ls_cfg.adaptive_cap());
    let preview_iters = args.preview_iters.unwrap_or(ls_cfg.unknown_preview);
    let search_c = profiles.blind.c;
    let ruleset = castle_ruleset_for_lturn(args.lturn);

    let belief_prior = args
        .belief_prior
        .as_deref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| {
            let bp = BeliefPrior::from_json(&raw);
            if bp.is_empty() {
                None
            } else {
                Some(Arc::new(bp))
            }
        });
    let pick_prior = args
        .pick_prior
        .as_deref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| PickPrior::from_json(&raw).ok())
        .map(Arc::new);

    let seed_pinned = args.seed.is_some();
    let base_seed = args.seed.unwrap_or_else(os_entropy_u64);
    let mut team_rng = SplitMix64::new(base_seed);
    let meta_pool = base_meta_pool();

    let (pool, pool_label): (TeamPool, String) = if let Some(dir) = &args.team_dir {
        (
            load_team_dir(Path::new(dir), &dex, &learnsets, ruleset, true)?,
            format!("team-dir:{dir}"),
        )
    } else if let Some(pf) = &args.pool {
        (load_pool_file(Path::new(pf))?, format!("pool:{pf}"))
    } else {
        (embedded_v5_pool(), "v5".to_string())
    };

    let castle_log_root: Option<PathBuf> = args
        .log_dir
        .as_deref()
        .map(|d| PathBuf::from(d).join("castle"));

    diag(
        &args,
        &format!(
            "startup ok: room={room_tag} ({room_url}) mode={} ruleset={} adaptive={adaptive_battle} battle_iters={battle_iters} preview_iters={preview_iters}",
            args.mode,
            ruleset.canonical_id()
        ),
    );

    let mut game_idx = 0u64;
    let mut wins = 0u64;
    let mut losses = 0u64;
    let mut draws = 0u64;

    loop {
        if is_shutdown_ctrl(&is_shutdown) {
            break;
        }
        game_idx += 1;
        let chosen = pick_team(
            &args.team,
            &pool,
            &pool_label,
            &dex,
            &learnsets,
            ruleset,
            &mut team_rng,
        )?;
        let (canonical_sets, pd0_cookie) =
            prepare_castle_team(&chosen.sets, &dex, &learnsets, ruleset)?;
        let prepared_team = ChosenTeam {
            id: chosen.id,
            label: chosen.label,
            sets: canonical_sets,
        };

        let session_cfg = SessionConfig {
            ruleset,
            search_c,
            adaptive_battle,
            battle_iters,
            preview_iters,
            random_driver: args.random,
            seed_pinned,
            base_seed,
            belief_prior: belief_prior.clone(),
            pick_prior: pick_prior.clone(),
        };

        let ctx = GameCtx {
            args: &args,
            dex: &dex,
            room_url: &room_url,
            room_tag: &room_tag,
            castle_log_root: castle_log_root.as_deref(),
            control: &is_shutdown,
        };

        let summary = play_one_game(
            &ctx,
            game_idx,
            &prepared_team,
            &pd0_cookie,
            CastleSession::new(
                args.name.clone(),
                prepared_team.sets.clone(),
                session_cfg,
                meta_pool.clone(),
                game_idx,
            ),
            &mut on_entry,
        )?;

        match summary.outcome.as_str() {
            "WIN" => wins += 1,
            "LOSE" => losses += 1,
            "DRAW" => draws += 1,
            _ => {}
        }

        if is_shutdown_ctrl(&is_shutdown) || (args.games > 0 && game_idx >= args.games) {
            break;
        }
        if !sleep_ctrl(&is_shutdown, Duration::from_secs(3)) {
            break;
        }
    }

    diag(
        &args,
        &format!("session done: games={game_idx} W={wins} L={losses} D={draws}"),
    );
    Ok(())
}

struct GameCtx<'a> {
    args: &'a CastleArgs,
    dex: &'a Dex,
    room_url: &'a str,
    room_tag: &'a str,
    castle_log_root: Option<&'a Path>,
    control: &'a dyn Fn() -> bool,
}

struct GameSummary {
    outcome: String,
}

const MAX_POST_RETRIES: u32 = 3;
const MAX_SELECT_RETRIES: u32 = 5;

#[derive(Clone, Debug)]
struct PendingPost {
    submit_key: String,
    action_type: String,
    move_val: String,
    now_val: String,
    attempts: u32,
}

fn log_anomaly(
    ctx: &GameCtx,
    match_id: &str,
    kind: &str,
    detail: &str,
    raw_html: Option<&str>,
) {
    let Some(root) = ctx.castle_log_root else {
        return;
    };
    let html_file = raw_html.and_then(|h| {
        let name = format!("{match_id}-{kind}-{}.html", utc_now_file_stamp());
        let p = root.join("html").join(&name);
        write_text_atomic(&p, h).ok().map(|_| format!("html/{name}"))
    });
    let _ = append_jsonl(
        &root.join("anomalies.jsonl"),
        &json!({
            "type": "anomaly",
            "ts": utc_now_iso(),
            "match_id": match_id,
            "room": ctx.room_tag,
            "kind": kind,
            "detail": detail,
            "html_file": html_file,
        }),
    );
}

fn play_one_game<F>(
    ctx: &GameCtx,
    game_idx: u64,
    chosen_team: &ChosenTeam,
    pd0_cookie: &str,
    mut session: CastleSession,
    on_entry: &mut F,
) -> Result<GameSummary, String>
where
    F: FnMut(&str, Option<&str>, &str),
{
    let match_id = format!(
        "{}-{}-g{}-p{}",
        utc_now_file_stamp(),
        ctx.room_tag,
        game_idx,
        std::process::id()
    );
    let decisions_rel = format!("decisions/{match_id}.jsonl");
    let decisions_path = ctx.castle_log_root.map(|r| r.join(&decisions_rel));
    let matches_path = ctx.castle_log_root.map(|r| r.join("matches.jsonl"));

    let mut http = PbsHttpClient::new();
    http.set_cookie_for_url(ctx.room_url, "PD0", pd0_cookie)?;
    http.set_cookie_for_url(ctx.room_url, "PASS", &encode_euc_jp_percent(&ctx.args.pass))?;
    http.set_cookie_for_url(ctx.room_url, "NAME", &encode_euc_jp_percent(&ctx.args.name))?;

    let mut entered = false;
    let mut entry_emitted = false;
    let mut entry_attempts = 0u32;
    let mut match_started = false;
    let mut waiting_since: Option<Instant> = None;
    let mut joined_as_p2 = false;
    let mut last_submitted_key: Option<String> = None;
    let mut pending_retry: Option<PendingPost> = None;
    let mut preview_sent = false;
    let mut select_attempts = 0u32;
    let mut check_attempts = 0u32;
    let mut redirect_streak = 0u32;
    let mut pdinput_attempts = 0u32;
    let mut stale_title_resets = 0u32;
    let mut decisions = 0u32;
    let mut last_turn = 0u16;
    let mut last_llog_html: Option<String> = None;
    let mut unknown_streak = 0u32;
    let mut error_streak = 0u32;

    let mut emit_entry = |status: &str, reason: Option<&str>| {
        if entry_emitted {
            return;
        }
        entry_emitted = true;
        on_entry(status, reason, ctx.room_url);
        let mut ev = json!({
            "event": "entry_status",
            "status": status,
            "room": ctx.room_tag,
            "room_url": ctx.room_url,
        });
        if let Some(r) = reason {
            ev["reason"] = json!(r);
        }
        emit_event(ctx.args.events_stdout, &ev);
    };

    let finish_game = |outcome: &str,
                       timed_out: bool,
                       decisions: u32,
                       last_turn: u16,
                       session: &CastleSession,
                       last_llog: Option<&str>|
     -> GameSummary {
        let mut llog_file: Option<String> = None;
        if let (Some(root), Some(html)) = (ctx.castle_log_root, last_llog) {
            let name = format!("llog/{match_id}.html");
            if write_text_atomic(&root.join(&name), html).is_ok() {
                llog_file = Some(name);
            }
        }
        if let Some(mp) = &matches_path {
            let _ = append_jsonl(
                mp,
                &json!({
                    "type": "match",
                    "ts": utc_now_iso(),
                    "match_id": match_id,
                    "room": ctx.room_tag,
                    "outcome": outcome,
                    "timed_out": timed_out,
                    "turns": last_turn,
                    "decisions": decisions,
                    "side": session.my_side,
                    "foe": session.foe_name,
                    "team_id": chosen_team.id,
                    "team_label": chosen_team.label,
                    "own_team": chosen_team.sets,
                    "seed": session.agent_seed(),
                    "ruleset": session.ruleset().canonical_id(),
                    "llog_file": llog_file,
                    "provenance": provenance("nc2000-bot-castle", "blind", &session.ruleset().canonical_id()),
                }),
            );
        }
        emit_event(
            ctx.args.events_stdout,
            &json!({
                "event": "match_end",
                "match_id": match_id,
                "outcome": outcome,
                "decisions": decisions,
                "turns": last_turn,
                "timed_out": timed_out,
                "foe": session.foe_name,
                "log_file": decisions_rel,
            }),
        );
        diag(
            ctx.args,
            &format!(
                "game {game_idx} finished: outcome={outcome} turns={last_turn} decisions={decisions} timed_out={timed_out}"
            ),
        );
        GameSummary {
            outcome: outcome.to_string(),
        }
    };

    let adopt_host_lturn = |html: &str, joined_as_p2: bool, session: &mut CastleSession| {
        if joined_as_p2 && ctx.args.lturn == 0 {
            if let Some(host_lturn) = parse_room_turn_limit(html) {
                let target = castle_ruleset_for_lturn(host_lturn);
                if target != session.ruleset() {
                    session.set_ruleset(target);
                    diag(
                        ctx.args,
                        &format!(
                            "adopted host room L_TURN={host_lturn} -> ruleset={}",
                            session.ruleset().canonical_id()
                        ),
                    );
                }
            }
        }
    };

    let poll_dur = Duration::from_millis(ctx.args.poll_ms.max(500));
    if is_shutdown_ctrl(ctx.control) {
        return Ok(finish_game(
            "ABORTED",
            false,
            decisions,
            last_turn,
            &session,
            last_llog_html.as_deref(),
        ));
    }
    let mut res = http.get(ctx.room_url)?;

    loop {
        let page = classify_page(&res, ctx.room_url);
        if is_shutdown_ctrl(ctx.control) {
            let confirmed_waiting = entered || matches!(page.kind, PageKind::WaitingEntry);
            if confirmed_waiting && !match_started {
                let _ = http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", "TAIJOU"),
                        ("NAME", &ctx.args.name),
                        ("PASS", &ctx.args.pass),
                    ],
                    1,
                );
            }
            return Ok(finish_game(
                "ABORTED",
                false,
                decisions,
                last_turn,
                &session,
                last_llog_html.as_deref(),
            ));
        }
        if let Some(rec) = &page.recovered_from {
            log_anomaly(ctx, &match_id, "PAGE_RECOVERY", rec, Some(&page.html));
        }

        match page.kind {
            PageKind::Finished { reason } => {
                if !entered && decisions == 0 && reason == "match_end_page" && stale_title_resets < 2
                {
                    stale_title_resets += 1;
                    let title_url = url_with_action(ctx.room_url, "TITLE")?;
                    res = http.get(&title_url)?;
                    continue;
                }
                if !entered {
                    emit_entry("failed", Some(&reason));
                }
                let final_llog =
                    fetch_llog_with_retry(&mut http, ctx.room_url, session.preview.as_ref())
                        .or_else(|| last_llog_html.clone());
                let mut outcome = resolve_bot_outcome(
                    &page.html,
                    &ctx.args.name,
                    session.foe_name.as_deref(),
                );
                if outcome == "END" {
                    if let Some(ref lh) = final_llog {
                        outcome =
                            resolve_bot_outcome(lh, &ctx.args.name, session.foe_name.as_deref());
                    }
                }
                return Ok(finish_game(
                    &outcome,
                    false,
                    decisions,
                    last_turn,
                    &session,
                    final_llog.as_deref(),
                ));
            }
            PageKind::RedirectOther { location } => {
                redirect_streak += 1;
                if redirect_streak > 10 {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "REDIRECT_LOOP",
                        &format!("redirect_streak={redirect_streak} location={location}"),
                        Some(&page.html),
                    );
                    if !entered {
                        emit_entry("failed", Some("redirect_loop"));
                    }
                    return Ok(finish_game(
                        "ERROR",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if !same_origin(ctx.room_url, &location) {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "CROSS_ORIGIN_REDIRECT",
                        &format!("refusing redirect to `{location}`"),
                        Some(&page.html),
                    );
                    return Err(format!(
                        "refused cross-origin or non-HTTP redirect from `{}` to `{location}`",
                        ctx.room_url
                    ));
                }
                if redirect_streak > 2 && !sleep_ctrl(ctx.control, Duration::from_millis(500)) {
                    continue;
                }
                res = http.get(&location)?;
                continue;
            }
            PageKind::Error { error_text } => {
                error_streak += 1;
                diag(ctx.args, &format!("PS.cgi ERROR ({error_streak}): {error_text}"));
                log_anomaly(ctx, &match_id, "SERVER_ERROR", &error_text, Some(&page.html));
                if !entered && error_text.contains("入室") {
                    emit_entry("failed", Some("room_occupied"));
                    return Ok(finish_game("FAILED", false, decisions, last_turn, &session, None));
                }
                if error_streak >= 10 {
                    if !entered {
                        emit_entry("failed", Some("server_error"));
                    }
                    return Ok(finish_game(
                        "ERROR",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                res = http.get(ctx.room_url)?;
                continue;
            }
            PageKind::Entory { p1_waiting, p1_name } => {
                error_streak = 0;
                unknown_streak = 0;
                if entered {
                    // Returned to empty entry screen after match ended.
                    return Ok(finish_game(
                        "END",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if ctx.args.mode == "host" && p1_waiting {
                    diag(
                        ctx.args,
                        &format!("room {} occupied (P1={:?}); cannot host", ctx.room_tag, p1_name),
                    );
                    emit_entry("failed", Some("room_occupied"));
                    return Ok(finish_game("OCCUPIED", false, 0, 0, &session, None));
                }
                if ctx.args.mode == "join" && !p1_waiting {
                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                    res = http.get(ctx.room_url)?;
                    continue;
                }
                entry_attempts += 1;
                if entry_attempts > 3 {
                    emit_entry("failed", Some("entry_rejected"));
                    return Ok(finish_game("FAILED", false, 0, 0, &session, None));
                }

                if p1_waiting {
                    joined_as_p2 = true;
                    adopt_host_lturn(&page.html, true, &mut session);
                    diag(ctx.args, &format!("joining room {} as P2...", ctx.room_tag));
                    res = http.post_form(
                        ctx.room_url,
                        &[
                            ("ACTION", "ENTORY"),
                            ("NAME", &ctx.args.name),
                            ("PASS", &ctx.args.pass),
                            ("TEAM", "0"),
                        ],
                        2,
                    )?;
                } else {
                    diag(ctx.args, &format!("hosting room {} as P1...", ctx.room_tag));
                    let tlimit = ctx.args.tlimit.to_string();
                    let lturn = ctx.args.lturn.to_string();
                    res = http.post_form(
                        ctx.room_url,
                        &[
                            ("ACTION", "ENTORY"),
                            ("NAME", &ctx.args.name),
                            ("PASS", &ctx.args.pass),
                            ("MSG", &ctx.args.msg),
                            ("TLIMIT", &tlimit),
                            ("L_TURN", &lturn),
                            ("TEAM", "0"),
                        ],
                        2,
                    )?;
                }
                continue;
            }
            PageKind::RedirectPdinput { location, sim } => {
                redirect_streak = 0;
                pdinput_attempts += 1;
                if pdinput_attempts > 6 {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "PDINPUT_RETRY_MAX",
                        &format!("attempts={pdinput_attempts} location={location}"),
                        Some(&page.html),
                    );
                    if !entered {
                        emit_entry("failed", Some("pdinput_loop"));
                    }
                    return Ok(finish_game(
                        "ERROR",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if !same_origin(ctx.room_url, &location) {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "CROSS_ORIGIN_PDINPUT",
                        &format!("refusing PDINPUT POST to `{location}`"),
                        Some(&page.html),
                    );
                    return Err(format!(
                        "refused cross-origin or non-HTTP PDINPUT redirect from `{}` to `{location}`",
                        ctx.room_url
                    ));
                }
                // Post directly to the resolved same-origin PDINPUT.cgi URL selecting saved
                // party slot 1 (`PD0` cookie via `ACTION=RE&CBAN=1`).
                let pdinput_post_url = Url::parse(&location)
                    .map(|mut u| {
                        u.set_query(None);
                        u.set_fragment(None);
                        u.to_string()
                    })
                    .unwrap_or_else(|_| location.clone());
                diag(ctx.args, &format!("PDINPUT registration via {pdinput_post_url} (sim={sim})"));
                let body = format!(
                    "ACTION=RE&CBAN=1&PD=&sim={}&CH=on&submit=%B7%E8%C4%EA",
                    encode_euc_jp_percent(&sim)
                );
                let pd_res = http.post_raw(&pdinput_post_url, &body, 3)?;
                if !ctx.args.no_human_delay {
                    std::thread::sleep(Duration::from_millis(500));
                }
                if !pd_res.location.is_empty() {
                    let next = Url::parse(&pdinput_post_url)
                        .ok()
                        .and_then(|b| b.join(&pd_res.location).ok())
                        .map(|u| u.to_string())
                        .unwrap_or_else(|| pd_res.location.clone());
                    if !same_origin(ctx.room_url, &next) {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "CROSS_ORIGIN_PDINPUT_RETURN",
                            &format!("refusing PDINPUT return redirect to `{next}`"),
                            Some(&pd_res.html),
                        );
                        return Err(format!(
                            "refused cross-origin PDINPUT return redirect from `{}` to `{next}`",
                            ctx.room_url
                        ));
                    }
                    res = http.get(&next)?;
                } else {
                    res = http.get(ctx.room_url)?;
                }
                continue;
            }
            PageKind::WaitingEntry => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    waiting_since = Some(Instant::now());
                    diag(ctx.args, &format!("entered room {}; waiting for opponent...", ctx.room_tag));
                    emit_entry("success", None);
                }
                if ctx.args.host_timeout_sec > 0 {
                    if let Some(since) = waiting_since {
                        if since.elapsed().as_secs() >= ctx.args.host_timeout_sec {
                            diag(ctx.args, "host wait timeout; leaving room...");
                            let _ = http.post_form(
                                ctx.room_url,
                                &[
                                    ("ACTION", "TAIJOU"),
                                    ("NAME", &ctx.args.name),
                                    ("PASS", &ctx.args.pass),
                                ],
                                2,
                            );
                            return Ok(finish_game("TIMEOUT", true, 0, 0, &session, None));
                        }
                    }
                }
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                res = http.get(ctx.room_url)?;
                continue;
            }
            PageKind::TeamPreviewCheck => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                check_attempts += 1;
                if check_attempts > MAX_SELECT_RETRIES {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "CHECK_REJECTED_MAX",
                        &format!("attempts={check_attempts}"),
                        Some(&page.html),
                    );
                    return Ok(finish_game(
                        "ERROR",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if !entered {
                    entered = true;
                    emit_entry("success", None);
                }
                if check_attempts > 1 && !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                adopt_host_lturn(&page.html, joined_as_p2, &mut session);

                let started = Instant::now();
                let picked = if let Some(prev_pick) = session.picked {
                    // Retry after transient CHECK POST error: reuse exact prior decision!
                    prev_pick
                } else {
                    let dec = session.decide_preview(ctx.dex, &page.html)?;
                    if !match_started {
                        match_started = true;
                        emit_event(
                            ctx.args.events_stdout,
                            &json!({
                                "event": "match_start",
                                "match_id": match_id,
                                "side": dec.my_side,
                                "foe": dec.foe_name,
                                "team_id": chosen_team.id,
                            }),
                        );
                    }
                    decisions += 1;
                    if let Some(fb) = &dec.fallback {
                        log_anomaly(ctx, &match_id, "PREVIEW_FALLBACK", fb, Some(&page.html));
                    }
                    if let Some(dp) = &decisions_path {
                        let _ = append_jsonl(
                            dp,
                            &json!({
                                "type": "decision",
                                "phase": "preview",
                                "ts": utc_now_iso(),
                                "match_id": match_id,
                                "turn": 0,
                                "side": dec.my_side,
                                "foe": dec.foe_name,
                                "picked": dec.picked,
                                "agent_choice": dec.agent_choice,
                                "iterations": dec.iterations,
                                "think_ms": dec.think_ms,
                                "root_policy": dec.root_policy,
                                "belief_info": dec.belief_info,
                                "fallback": dec.fallback,
                                "ruleset": session.ruleset().canonical_id(),
                            }),
                        );
                    }
                    diag(
                        ctx.args,
                        &format!(
                            "preview vs {}: pick {:?} ({} iters, {} ms)",
                            dec.foe_name, dec.picked, dec.iterations, dec.think_ms
                        ),
                    );
                    dec.picked
                };

                human_delay(ctx.args.no_human_delay, ctx.control, started, 800);
                let (sente, p1_key, p2_key) = preview_slot_fields(picked);
                match http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", "CHECK"),
                        ("NAME", &ctx.args.name),
                        ("PASS", &ctx.args.pass),
                        ("SENTE", &sente),
                        (&p1_key, "1"),
                        (&p2_key, "1"),
                    ],
                    1,
                ) {
                    Ok(r) => res = r,
                    Err(e) => {
                        log_anomaly(ctx, &match_id, "CHECK_POST_ERROR", &e, None);
                        if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                        res = http.get(ctx.room_url)?;
                    }
                }
                continue;
            }
            PageKind::TeamPreviewSelect => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    emit_entry("success", None);
                }
                match_started = true;
                let picked = match session.picked {
                    Some(p) => p,
                    None => session::first_legal_pick(&session.own_sets)?,
                };
                if !preview_sent {
                    select_attempts += 1;
                    if select_attempts > MAX_SELECT_RETRIES {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "SELECT_REJECTED_MAX",
                            &format!("attempts={select_attempts}"),
                            Some(&page.html),
                        );
                        return Ok(finish_game(
                            "ERROR",
                            false,
                            decisions,
                            last_turn,
                            &session,
                            last_llog_html.as_deref(),
                        ));
                    }
                    let (sente, p1_key, p2_key) = preview_slot_fields(picked);
                    match http.post_form(
                        ctx.room_url,
                        &[
                            ("ACTION", "SELECT"),
                            ("NAME", &ctx.args.name),
                            ("PASS", &ctx.args.pass),
                            ("SENTE", &sente),
                            (&p1_key, "1"),
                            (&p2_key, "1"),
                        ],
                        1,
                    ) {
                        Ok(r) => {
                            let post_page = classify_page(&r, ctx.room_url);
                            match post_page.kind {
                                PageKind::Error { ref error_text } => {
                                    log_anomaly(
                                        ctx,
                                        &match_id,
                                        "SELECT_POST_REJECTED",
                                        error_text,
                                        Some(&r.html),
                                    );
                                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                                    res = http.get(ctx.room_url)?;
                                }
                                PageKind::TeamPreviewSelect => {
                                    log_anomaly(
                                        ctx,
                                        &match_id,
                                        "SELECT_UNCONSUMED",
                                        &format!("attempt={select_attempts}"),
                                        Some(&r.html),
                                    );
                                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                                    res = http.get(ctx.room_url)?;
                                }
                                PageKind::RedirectOther { .. } => {
                                    // Follow the redirect before deciding whether SELECT was consumed;
                                    // if it bounces back to SELECT, keep `preview_sent = false` to retry.
                                    res = r;
                                }
                                _ => {
                                    preview_sent = true;
                                    res = r;
                                }
                            }
                        }
                        Err(e) => {
                            log_anomaly(ctx, &match_id, "SELECT_POST_ERROR", &e, None);
                            if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                            res = http.get(ctx.room_url)?;
                        }
                    }
                } else {
                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                    res = http.get(ctx.room_url)?;
                }
                continue;
            }
            PageKind::WaitingSelect | PageKind::SelectDone | PageKind::WaitingTurn => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                match_started = true;
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                res = http.get(ctx.room_url)?;
                continue;
            }
            PageKind::BattleInput | PageKind::BattleChange | PageKind::BattleBatonn => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    emit_entry("success", None);
                }
                match_started = true;

                let (phase, action_type) = match page.kind {
                    PageKind::BattleBatonn => (TurnPhase::Batonn, "BATONN"),
                    PageKind::BattleChange => (TurnPhase::Change, "CHANGE"),
                    _ => (TurnPhase::Input, "INPUT"),
                };
                let bt = parse_battle_turn_html(&page.html);
                let opt_sig = options_signature(&bt.options);
                let submit_key = format!("{action_type}:{}:{opt_sig}", bt.now_val);

                // Already acknowledged this exact turn/form state: just poll.
                if last_submitted_key.as_deref() == Some(submit_key.as_str()) {
                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                    res = http.get(ctx.room_url)?;
                    continue;
                }

                // If prior POST failed or was rejected and GET still shows the exact same form,
                // retry up to MAX_POST_RETRIES before failing/falling back safely.
                if let Some(mut pending) = pending_retry.take() {
                    if pending.submit_key == submit_key {
                        if pending.attempts >= MAX_POST_RETRIES {
                            log_anomaly(
                                ctx,
                                &match_id,
                                "POST_RETRY_EXHAUSTED",
                                &format!(
                                    "action={} MOVE={} NOW={} attempts={}",
                                    pending.action_type,
                                    pending.move_val,
                                    pending.now_val,
                                    pending.attempts
                                ),
                                Some(&page.html),
                            );
                            return Ok(finish_game(
                                "ERROR",
                                false,
                                decisions,
                                last_turn,
                                &session,
                                last_llog_html.as_deref(),
                            ));
                        }
                        pending.attempts += 1;
                        diag(
                            ctx.args,
                            &format!(
                                "retrying ({}/{}) {} MOVE={} NOW={}",
                                pending.attempts,
                                MAX_POST_RETRIES,
                                pending.action_type,
                                pending.move_val,
                                pending.now_val
                            ),
                        );
                        match http.post_form(
                            ctx.room_url,
                            &[
                                ("ACTION", &pending.action_type),
                                ("NAME", &ctx.args.name),
                                ("PASS", &ctx.args.pass),
                                ("MOVE", &pending.move_val),
                                ("NOW", &pending.now_val),
                            ],
                            1,
                        ) {
                            Ok(r) => {
                                if post_was_accepted(&r, ctx.room_url, &pending.submit_key) {
                                    last_submitted_key = Some(pending.submit_key);
                                    res = r;
                                } else {
                                    log_anomaly(
                                        ctx,
                                        &match_id,
                                        "POST_RETRY_REJECTED",
                                        &format!(
                                            "attempt={} key={}",
                                            pending.attempts, pending.submit_key
                                        ),
                                        Some(&r.html),
                                    );
                                    pending_retry = Some(pending);
                                    if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                                    res = http.get(ctx.room_url)?;
                                }
                                continue;
                            }
                            Err(e) => {
                                log_anomaly(ctx, &match_id, "POST_RETRY_ERROR", &e, None);
                                pending_retry = Some(pending);
                                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                                res = http.get(ctx.room_url)?;
                                continue;
                            }
                        }
                    }
                }

                let turn_num = bt.now_val.parse::<u16>().unwrap_or(0).saturating_add(1);
                last_turn = last_turn.max(turn_num);

                // Fetch companion PDAT + LLOG via URL query APIs (NEVER pass "" on failure!).
                let pdat_res = url_with_action(ctx.room_url, "PDAT")
                    .ok()
                    .and_then(|u| http.get(&u).ok())
                    .map(|r| parse_pdat_html(&r.html));
                let llog_html =
                    fetch_llog_with_retry(&mut http, ctx.room_url, session.preview.as_ref());
                if let Some(ref lh) = llog_html {
                    last_llog_html = Some(lh.clone());
                } else {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "LLOG_FETCH_FAILED",
                        &format!("turn={turn_num} action={action_type}"),
                        None,
                    );
                }

                let started = Instant::now();
                let dec = session.decide_turn(
                    ctx.dex,
                    &bt,
                    pdat_res.as_ref(),
                    llog_html.as_deref(),
                    phase,
                )?;
                decisions += 1;

                if let Some(fb) = &dec.fallback {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "TURN_FALLBACK",
                        &format!("turn={turn_num} action={action_type} reason={fb}"),
                        llog_html.as_deref().or(Some(&page.html)),
                    );
                }
                if !dec.unrecognized_llog_lines.is_empty() {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "UNRECOGNIZED_LLOG_LINE",
                        &dec.unrecognized_llog_lines.join(" | "),
                        llog_html.as_deref(),
                    );
                }

                if let Some(dp) = &decisions_path {
                    let _ = append_jsonl(
                        dp,
                        &json!({
                            "type": "decision",
                            "phase": action_type.to_ascii_lowercase(),
                            "ts": utc_now_iso(),
                            "match_id": match_id,
                            "turn": turn_num,
                            "now": bt.now_val,
                            "side": session.my_side,
                            "foe": session.foe_name,
                            "submitted": dec.form_value,
                            "resolution": dec.resolution,
                            "agent_choice": dec.agent_choice,
                            "iterations": dec.iterations,
                            "think_ms": dec.think_ms,
                            "protocol_rebuilt": dec.protocol_rebuilt,
                            "protocol_delta": dec.protocol_delta,
                            "request": dec.request_json,
                            "legal_options": legal_options_json(&bt.options),
                            "root_policy": dec.root_policy,
                            "belief_info": dec.belief_info,
                            "fallback": dec.fallback,
                            "unrecognized_llog_lines": dec.unrecognized_llog_lines,
                            "ruleset": session.ruleset().canonical_id(),
                        }),
                    );
                }

                diag(
                    ctx.args,
                    &format!(
                        "T{turn_num} ({action_type}): {} [{}] choice={:?} ({} iters, {} ms)",
                        dec.form_value,
                        dec.resolution,
                        dec.agent_choice,
                        dec.iterations,
                        dec.think_ms
                    ),
                );

                human_delay(ctx.args.no_human_delay, ctx.control, started, 600);
                match http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", action_type),
                        ("NAME", &ctx.args.name),
                        ("PASS", &ctx.args.pass),
                        ("MOVE", &dec.form_value),
                        ("NOW", &bt.now_val),
                    ],
                    1,
                ) {
                    Ok(r) => {
                        if post_was_accepted(&r, ctx.room_url, &submit_key) {
                            last_submitted_key = Some(submit_key);
                            res = r;
                        } else {
                            log_anomaly(
                                ctx,
                                &match_id,
                                "POST_REJECTED",
                                &format!("key={submit_key} status={}", r.status_code),
                                Some(&r.html),
                            );
                            pending_retry = Some(PendingPost {
                                submit_key,
                                action_type: action_type.to_string(),
                                move_val: dec.form_value,
                                now_val: bt.now_val,
                                attempts: 1,
                            });
                            if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                            res = http.get(ctx.room_url)?;
                        }
                    }
                    Err(e) => {
                        log_anomaly(ctx, &match_id, "POST_ERROR", &e, None);
                        pending_retry = Some(PendingPost {
                            submit_key,
                            action_type: action_type.to_string(),
                            move_val: dec.form_value,
                            now_val: bt.now_val,
                            attempts: 1,
                        });
                        if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                        res = http.get(ctx.room_url)?;
                    }
                }
                continue;
            }
            PageKind::Unknown => {
                unknown_streak += 1;
                log_anomaly(
                    ctx,
                    &match_id,
                    "UNKNOWN_PAGE",
                    &format!("streak={unknown_streak}"),
                    Some(&page.html),
                );
                if unknown_streak >= 15 {
                    if !entered {
                        emit_entry("failed", Some("unknown_page"));
                    }
                    return Ok(finish_game(
                        "ERROR",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                res = http.get(ctx.room_url)?;
                continue;
            }
        }
    }
}

/// Verify a battle POST response transitioned away from an error page or the identical unconsumed form.
fn post_was_accepted(resp: &HttpResponse, room_url: &str, submit_key: &str) -> bool {
    if resp.status_code >= 400 {
        return false;
    }
    let post_page = classify_page(resp, room_url);
    match post_page.kind {
        PageKind::WaitingTurn | PageKind::Finished { .. } => true,
        PageKind::BattleInput | PageKind::BattleChange | PageKind::BattleBatonn => {
            let act = match post_page.kind {
                PageKind::BattleBatonn => "BATONN",
                PageKind::BattleChange => "CHANGE",
                _ => "INPUT",
            };
            let bt = parse_battle_turn_html(&post_page.html);
            let next_key = format!("{act}:{}:{}", bt.now_val, options_signature(&bt.options));
            next_key != submit_key
        }
        _ => false,
    }
}

/// Encode 0-based `[lead, bench1, bench2]` roster indices into `PS.cgi` `CHECK`/`SELECT`
/// form values: `SENTE=<lead+1>` plus checkbox field names `P<bench1+1>=1` and `P<bench2+1>=1`.
fn preview_slot_fields(picked: [usize; 3]) -> (String, String, String) {
    (
        (picked[0] + 1).to_string(),
        format!("P{}", picked[1] + 1),
        format!("P{}", picked[2] + 1),
    )
}

fn fetch_llog_with_retry(
    http: &mut PbsHttpClient,
    room_url: &str,
    expected_preview: Option<&ParsedPreview>,
) -> Option<String> {
    let url = url_with_action(room_url, "LLOG").ok()?;
    for attempt in 0..3 {
        if let Ok(r) = http.get(&url) {
            if r.status_code == 200
                && !r.html.trim().is_empty()
                && !matches!(classify_page(&r, room_url).kind, PageKind::Error { .. })
            {
                if let Ok(parsed) = parse_team_preview_html(&r.html) {
                    let identity_ok = match expected_preview {
                        Some(exp) => {
                            exp.p1_name.trim() == parsed.p1_name.trim()
                                && exp.p2_name.trim() == parsed.p2_name.trim()
                                && exp.p1_mons.len() == parsed.p1_mons.len()
                                && exp.p2_mons.len() == parsed.p2_mons.len()
                                && exp
                                    .p1_mons
                                    .iter()
                                    .zip(parsed.p1_mons.iter())
                                    .all(|(a, b)| a.species_id == b.species_id && a.level == b.level)
                                && exp
                                    .p2_mons
                                    .iter()
                                    .zip(parsed.p2_mons.iter())
                                    .all(|(a, b)| a.species_id == b.species_id && a.level == b.level)
                        }
                        None => true,
                    };
                    if identity_ok {
                        return Some(r.html);
                    }
                }
            }
        }
        if attempt < 2 {
            std::thread::sleep(Duration::from_millis(300 * (attempt + 1) as u64));
        }
    }
    None
}
