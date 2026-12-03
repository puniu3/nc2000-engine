//! Razor-thin I/O runner for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`).
//!
//! Architecture:
//!   `castle-wire` (external pure crate) — HTML/Wire -> State & (State, ActionCommit) -> HttpOp
//!   `transport.rs` — `CastleTransport` trait, `PbsTcpTransport`, `prepare_castle_team`
//!   `bridge.rs`    — `ActionTable`, `build_preview_request_json`, `build_battle_request`
//!   `session.rs`   — I/O-free 1-game session wrapping persistent `ProtocolAgent` + `LlogCursor`
//!   `mod.rs`       — thin polling/submission shell, plaintext logs, NDJSON `--events-stdout`

pub mod bridge;
pub mod session;
pub mod transport;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use castle_wire::{
    commit_action, decode_page, decode_pdat, decode_preview, encode_euc_jp_percent,
    resolve_outcome, resolve_pdinput_return, verify_battle_post_accepted,
    verify_select_post_outcome, ActionCommit, BattleSubmitKey, CommitError, CompanionKind,
    EntryMode, FinishedReason, HttpOp, MatchOutcome, PageState, PreviewRoster, RoomContext,
    RoomUrl, SelectConfirmForm, SelectPostOutcome, Vocab, WaitReason,
};
use nc2000_bot::{BeliefPrior, PickPrior, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use serde_json::{json, Value};

use crate::assets::{
    live_search, load_dex, load_learnsets, os_entropy_u64, provenance, search_profiles,
    utc_now_file_stamp, utc_now_iso,
};
use crate::castle::session::{
    base_meta_pool, castle_ruleset_for_lturn, first_legal_pick, legal_options_json, CastleSession,
    SessionConfig,
};
use crate::castle::transport::{prepare_castle_team, CastleTransport, PbsTcpTransport};
use crate::logger::{append_jsonl, safe_eprintln, safe_println, write_text_atomic};
use crate::teams::{embedded_v5_pool, load_pool_file, load_team_dir, pick_team, ChosenTeam, TeamPool};

#[derive(Debug, Clone)]
pub struct CastleArgs {
    /// PBS room letter (C..O), Castle alias (第1..第6), or full `http://...PS.cgi` URL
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
pub fn resolve_room_url(raw: &str) -> Result<(String, String), String> {
    let room = RoomUrl::parse(raw).map_err(|e| e.to_string())?;
    Ok((room.as_str().to_string(), room.room_tag().to_string()))
}

/// Build a companion URL (`?ACTION=PDAT` / `?ACTION=LLOG` / `?ACTION=TITLE`).
pub fn url_with_action(base_url: &str, action: &str) -> Result<String, String> {
    castle_wire::url_with_action(base_url, action).map_err(|e| e.to_string())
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
    on_entry: F,
) -> Result<(), String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
{
    run_loop(args, is_shutdown, on_entry, |ctx, game_idx, team, pd0, session, on_entry| {
        let mut transport = PbsTcpTransport::new();
        play_one_game(ctx, &mut transport, game_idx, team, pd0, session, on_entry)
    })
}

/// Run the production Castle polling loop against an injected [`CastleTransport`].
pub fn run_with_transport<T, S, F>(
    args: CastleArgs,
    transport: &mut T,
    is_shutdown: S,
    on_entry: F,
) -> Result<(), String>
where
    T: CastleTransport,
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
{
    run_loop(args, is_shutdown, on_entry, |ctx, game_idx, team, pd0, session, on_entry| {
        play_one_game(ctx, transport, game_idx, team, pd0, session, on_entry)
    })
}

fn run_loop<S, F, P>(
    args: CastleArgs,
    is_shutdown: S,
    mut on_entry: F,
    mut play_game: P,
) -> Result<(), String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
    P: FnMut(
        &GameCtx,
        u64,
        &ChosenTeam,
        &str,
        CastleSession,
        &mut F,
    ) -> Result<GameSummary, String>,
{
    let entry_mode = match args.mode.as_str() {
        "host" => EntryMode::Host,
        "join" => EntryMode::Join,
        "auto" => EntryMode::Auto,
        other => {
            return Err(format!(
                "invalid --mode `{other}` (expected host | join | auto)"
            ));
        }
    };

    let room_url = RoomUrl::parse(&args.room).map_err(|e| e.to_string())?;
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
            "startup ok: room={} ({}) mode={} ruleset={} adaptive={adaptive_battle} battle_iters={battle_iters} preview_iters={preview_iters}",
            room_url.room_tag(),
            room_url.as_str(),
            args.mode,
            ruleset.canonical_id()
        ),
    );

    let mut game_idx = 0u64;
    let mut wins = 0u64;
    let mut losses = 0u64;
    let mut draws = 0u64;

    loop {
        if is_shutdown() {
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
            entry_mode,
            dex: &dex,
            room_url: &room_url,
            castle_log_root: castle_log_root.as_deref(),
            control: &is_shutdown,
        };

        let summary = play_game(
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

        if is_shutdown() || (args.games > 0 && game_idx >= args.games) {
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
    entry_mode: EntryMode,
    dex: &'a Dex,
    room_url: &'a RoomUrl,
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
    submit_key: BattleSubmitKey,
    option_value: String,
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
            "room": ctx.room_url.room_tag(),
            "kind": kind,
            "detail": detail,
            "html_file": html_file,
        }),
    );
}

fn finished_reason_str(reason: FinishedReason) -> &'static str {
    match reason {
        FinishedReason::RedirectPsHtml => "redirect_ps_html",
        FinishedReason::MatchEndPage => "match_end_page",
    }
}

fn outcome_str(outcome: MatchOutcome) -> &'static str {
    match outcome {
        MatchOutcome::Win => "WIN",
        MatchOutcome::Lose => "LOSE",
        MatchOutcome::Draw => "DRAW",
        MatchOutcome::Undecided => "END",
    }
}

fn play_one_game<T, F>(
    ctx: &GameCtx,
    transport: &mut T,
    game_idx: u64,
    chosen_team: &ChosenTeam,
    pd0_cookie: &str,
    mut session: CastleSession,
    on_entry: &mut F,
) -> Result<GameSummary, String>
where
    T: CastleTransport,
    F: FnMut(&str, Option<&str>, &str),
{
    let room_url_str = ctx.room_url.as_str();
    let room_tag = ctx.room_url.room_tag();
    let room_ctx = RoomContext {
        room_url: ctx.room_url.clone(),
        trainer_name: ctx.args.name.clone(),
        password: ctx.args.pass.clone(),
    };

    let match_id = format!(
        "{}-{}-g{}-p{}",
        utc_now_file_stamp(),
        room_tag,
        game_idx,
        std::process::id()
    );
    let decisions_rel = format!("decisions/{match_id}.jsonl");
    let decisions_path = ctx.castle_log_root.map(|r| r.join(&decisions_rel));
    let matches_path = ctx.castle_log_root.map(|r| r.join("matches.jsonl"));

    transport.set_cookie(room_url_str, "PD0", pd0_cookie)?;
    transport.set_cookie(room_url_str, "PASS", &encode_euc_jp_percent(&ctx.args.pass))?;
    transport.set_cookie(room_url_str, "NAME", &encode_euc_jp_percent(&ctx.args.name))?;

    let mut entered = false;
    let mut entry_emitted = false;
    let mut entry_attempts = 0u32;
    let mut match_started = false;
    let mut waiting_since: Option<Instant> = None;
    let mut joined_as_p2 = false;
    let mut last_submitted_key: Option<BattleSubmitKey> = None;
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
        on_entry(status, reason, room_url_str);
        let mut ev = json!({
            "event": "entry_status",
            "status": status,
            "room": room_tag,
            "room_url": room_url_str,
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
                    "room": room_tag,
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

    let adopt_host_lturn = |host_lturn: Option<u16>, joined_as_p2: bool, session: &mut CastleSession| {
        if joined_as_p2 && ctx.args.lturn == 0 {
            if let Some(lturn) = host_lturn {
                let target = castle_ruleset_for_lturn(lturn);
                if target != session.ruleset() {
                    session.set_ruleset(target);
                    diag(
                        ctx.args,
                        &format!(
                            "adopted host room L_TURN={lturn} -> ruleset={}",
                            session.ruleset().canonical_id()
                        ),
                    );
                }
            }
        }
    };

    let poll_dur = Duration::from_millis(ctx.args.poll_ms.max(500));
    if (ctx.control)() {
        return Ok(finish_game(
            "ABORTED",
            false,
            decisions,
            last_turn,
            &session,
            last_llog_html.as_deref(),
        ));
    }
    let mut wire = transport.get(room_url_str)?;
    let mut current_url = ctx.room_url.clone();

    loop {
        let page = decode_page(&wire, &current_url, Vocab::shared());
        if (ctx.control)() {
            let confirmed_waiting = entered || matches!(page, PageState::WaitingEntry);
            if confirmed_waiting && !match_started {
                if let Ok(op) = commit_action(&page, &ActionCommit::Withdraw, &room_ctx) {
                    let _ = transport.execute(&op, 1);
                }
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

        if let PageState::BattleTurn(ref form) = page {
            if let Some(ref rec) = form.recovered_from {
                log_anomaly(ctx, &match_id, "PAGE_RECOVERY", rec, Some(&wire.html));
            }
        }

        match page {
            PageState::Finished { reason, .. } => {
                if !entered
                    && !match_started
                    && decisions == 0
                    && reason == FinishedReason::MatchEndPage
                    && stale_title_resets < 2
                {
                    stale_title_resets += 1;
                    let op = commit_action(&page, &ActionCommit::ResetStaleTitle, &room_ctx)
                        .map_err(|e| e.to_string())?;
                    current_url = op_target_url(&op, ctx.room_url);
                    wire = transport.execute(&op, 6)?;
                    continue;
                }
                if !entered {
                    emit_entry("failed", Some(finished_reason_str(reason)));
                }
                let final_llog = fetch_llog_with_retry(
                    transport,
                    ctx.room_url,
                    session.preview.as_ref(),
                    ctx.control,
                )
                .or_else(|| last_llog_html.clone());
                let mut outcome = resolve_outcome(
                    &wire.html,
                    &ctx.args.name,
                    session.foe_name.as_deref(),
                );
                if outcome == MatchOutcome::Undecided {
                    if let Some(ref lh) = final_llog {
                        outcome =
                            resolve_outcome(lh, &ctx.args.name, session.foe_name.as_deref());
                    }
                }
                return Ok(finish_game(
                    outcome_str(outcome),
                    false,
                    decisions,
                    last_turn,
                    &session,
                    final_llog.as_deref(),
                ));
            }
            PageState::RedirectOther { ref location } => {
                redirect_streak += 1;
                if redirect_streak > 10 {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "REDIRECT_LOOP",
                        &format!("redirect_streak={redirect_streak} location={location}"),
                        Some(&wire.html),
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
                let op = match commit_action(&page, &ActionCommit::FollowRedirect, &room_ctx) {
                    Ok(op) => op,
                    Err(CommitError::CrossOriginRedirect { target }) => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "CROSS_ORIGIN_REDIRECT",
                            &format!("refusing redirect to `{target}`"),
                            Some(&wire.html),
                        );
                        return Err(format!(
                            "refused cross-origin or non-HTTP redirect from `{room_url_str}` to `{target}`"
                        ));
                    }
                    Err(e) => return Err(e.to_string()),
                };
                if redirect_streak > 2 && !sleep_ctrl(ctx.control, Duration::from_millis(500)) {
                    continue;
                }
                current_url = op_target_url(&op, ctx.room_url);
                wire = transport.execute(&op, 6)?;
                continue;
            }
            PageState::ServerError { ref message } => {
                error_streak += 1;
                diag(ctx.args, &format!("PS.cgi ERROR ({error_streak}): {message}"));
                log_anomaly(ctx, &match_id, "SERVER_ERROR", message, Some(&wire.html));
                if !entered && message.contains("入室") {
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
                current_url = ctx.room_url.clone();
                wire = transport.get(room_url_str)?;
                continue;
            }
            PageState::Entry(ref entry_form) => {
                error_streak = 0;
                unknown_streak = 0;
                if entered {
                    return Ok(finish_game(
                        "END",
                        false,
                        decisions,
                        last_turn,
                        &session,
                        last_llog_html.as_deref(),
                    ));
                }
                let commit = ActionCommit::EnterRoom {
                    mode: ctx.entry_mode,
                    msg: ctx.args.msg.clone(),
                    tlimit: ctx.args.tlimit,
                    lturn: ctx.args.lturn,
                };
                match commit_action(&page, &commit, &room_ctx) {
                    Err(CommitError::RoomOccupied { p1_name }) => {
                        diag(
                            ctx.args,
                            &format!("room {room_tag} occupied (P1={p1_name:?}); cannot host"),
                        );
                        emit_entry("failed", Some("room_occupied"));
                        return Ok(finish_game("OCCUPIED", false, 0, 0, &session, None));
                    }
                    Ok(HttpOp::Wait {
                        reason: WaitReason::WaitingForHost,
                    }) => {
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                        continue;
                    }
                    Ok(op) => {
                        entry_attempts += 1;
                        if entry_attempts > 3 {
                            emit_entry("failed", Some("entry_rejected"));
                            return Ok(finish_game("FAILED", false, 0, 0, &session, None));
                        }
                        if entry_form.p1_waiting {
                            joined_as_p2 = true;
                            adopt_host_lturn(entry_form.host_lturn, true, &mut session);
                            diag(ctx.args, &format!("joining room {room_tag} as P2..."));
                        } else {
                            diag(ctx.args, &format!("hosting room {room_tag} as P1..."));
                        }
                        current_url = op_target_url(&op, ctx.room_url);
                        wire = transport.execute(&op, 2)?;
                        continue;
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
            PageState::RedirectPdinput {
                ref location,
                ref sim,
            } => {
                redirect_streak = 0;
                pdinput_attempts += 1;
                if pdinput_attempts > 6 {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "PDINPUT_RETRY_MAX",
                        &format!("attempts={pdinput_attempts} location={location}"),
                        Some(&wire.html),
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
                let op = match commit_action(&page, &ActionCommit::RegisterParty { slot: 1 }, &room_ctx)
                {
                    Ok(op) => op,
                    Err(CommitError::CrossOriginRedirect { target }) => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "CROSS_ORIGIN_PDINPUT",
                            &format!("refusing PDINPUT POST to `{target}`"),
                            Some(&wire.html),
                        );
                        return Err(format!(
                            "refused cross-origin or non-HTTP PDINPUT redirect from `{room_url_str}` to `{target}`"
                        ));
                    }
                    Err(e) => return Err(e.to_string()),
                };
                let pdinput_post_url = match &op {
                    HttpOp::PostRaw { url, .. } => url.as_str(),
                    _ => location.as_str(),
                };
                diag(
                    ctx.args,
                    &format!("PDINPUT registration via {pdinput_post_url} (sim={sim})"),
                );
                let pd_wire = transport.execute(&op, 3)?;
                if !ctx.args.no_human_delay {
                    let _ = sleep_ctrl(ctx.control, Duration::from_millis(500));
                }
                let ret_op = match resolve_pdinput_return(&pd_wire, pdinput_post_url, ctx.room_url)
                {
                    Ok(op) => op,
                    Err(CommitError::CrossOriginRedirect { target }) => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "CROSS_ORIGIN_PDINPUT_RETURN",
                            &format!("refusing PDINPUT return redirect to `{target}`"),
                            Some(&pd_wire.html),
                        );
                        return Err(format!(
                            "refused cross-origin PDINPUT return redirect from `{room_url_str}` to `{target}`"
                        ));
                    }
                    Err(e) => return Err(e.to_string()),
                };
                current_url = op_target_url(&ret_op, ctx.room_url);
                wire = transport.execute(&ret_op, 6)?;
                continue;
            }
            PageState::WaitingEntry => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    waiting_since = Some(Instant::now());
                    diag(
                        ctx.args,
                        &format!("entered room {room_tag}; waiting for opponent..."),
                    );
                    emit_entry("success", None);
                }
                if ctx.args.host_timeout_sec > 0 {
                    if let Some(since) = waiting_since {
                        if since.elapsed().as_secs() >= ctx.args.host_timeout_sec {
                            diag(ctx.args, "host wait timeout; leaving room...");
                            if let Ok(op) = commit_action(&page, &ActionCommit::Withdraw, &room_ctx) {
                                let _ = transport.execute(&op, 2);
                            }
                            return Ok(finish_game("TIMEOUT", true, 0, 0, &session, None));
                        }
                    }
                }
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                let op = commit_action(&page, &ActionCommit::Poll, &room_ctx)
                    .map_err(|e| e.to_string())?;
                current_url = op_target_url(&op, ctx.room_url);
                wire = transport.execute(&op, 6)?;
                continue;
            }
            PageState::PreviewCheck(ref check_form) => {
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
                        Some(&wire.html),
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
                adopt_host_lturn(check_form.host_lturn, joined_as_p2, &mut session);

                let started = Instant::now();
                let picked = if let Some(prev_pick) = session.picked {
                    prev_pick
                } else {
                    let dec = if let Some(roster) = check_form.roster.clone() {
                        session.decide_preview_roster(ctx.dex, roster)?
                    } else {
                        session.decide_preview(ctx.dex, &wire.html)?
                    };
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
                        log_anomaly(ctx, &match_id, "PREVIEW_FALLBACK", fb, Some(&wire.html));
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
                if (ctx.control)() {
                    continue;
                }
                let op = commit_action(
                    &page,
                    &ActionCommit::SubmitPreview {
                        picked: picked.to_vec(),
                    },
                    &room_ctx,
                )
                .map_err(|e| e.to_string())?;
                match transport.execute(&op, 1) {
                    Ok(r) => {
                        current_url = op_target_url(&op, ctx.room_url);
                        wire = r;
                    }
                    Err(e) => {
                        log_anomaly(ctx, &match_id, "CHECK_POST_ERROR", &e, None);
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                    }
                }
                continue;
            }
            PageState::PreviewSelect(ref select_form) => {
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
                    None => {
                        if let Some(p) = recover_select_hidden_pick(select_form, &session.own_sets)
                        {
                            session.confirm_picked(p);
                            p
                        } else {
                            first_legal_pick(&session.own_sets)?
                        }
                    }
                };
                if !preview_sent {
                    select_attempts += 1;
                    if select_attempts > MAX_SELECT_RETRIES {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "SELECT_REJECTED_MAX",
                            &format!("attempts={select_attempts}"),
                            Some(&wire.html),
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
                    let op = match commit_action(
                        &page,
                        &ActionCommit::ConfirmPreview {
                            picked: picked.to_vec(),
                        },
                        &room_ctx,
                    ) {
                        Ok(op) => op,
                        Err(e) => {
                            log_anomaly(
                                ctx,
                                &match_id,
                                "SELECT_COMMIT_ERROR",
                                &e.to_string(),
                                Some(&wire.html),
                            );
                            return Err(e.to_string());
                        }
                    };
                    match transport.execute(&op, 1) {
                        Ok(r) => {
                            let post_url = op_target_url(&op, ctx.room_url);
                            let post_page = decode_page(&r, &post_url, Vocab::shared());
                            match verify_select_post_outcome(&post_page) {
                                SelectPostOutcome::Rejected => {
                                    if let PageState::ServerError { ref message } = post_page {
                                        log_anomaly(
                                            ctx,
                                            &match_id,
                                            "SELECT_POST_REJECTED",
                                            message,
                                            Some(&r.html),
                                        );
                                    } else {
                                        log_anomaly(
                                            ctx,
                                            &match_id,
                                            "SELECT_UNCONSUMED",
                                            &format!("attempt={select_attempts}"),
                                            Some(&r.html),
                                        );
                                    }
                                    if !sleep_ctrl(ctx.control, poll_dur) {
                                        continue;
                                    }
                                    current_url = ctx.room_url.clone();
                                    wire = transport.get(room_url_str)?;
                                }
                                SelectPostOutcome::FollowRedirect => {
                                    current_url = post_url;
                                    wire = r;
                                }
                                SelectPostOutcome::Accepted => {
                                    preview_sent = true;
                                    session.confirm_picked(picked);
                                    current_url = post_url;
                                    wire = r;
                                }
                            }
                        }
                        Err(e) => {
                            log_anomaly(ctx, &match_id, "SELECT_POST_ERROR", &e, None);
                            if !sleep_ctrl(ctx.control, poll_dur) {
                                continue;
                            }
                            current_url = ctx.room_url.clone();
                            wire = transport.get(room_url_str)?;
                        }
                    }
                } else {
                    if !sleep_ctrl(ctx.control, poll_dur) {
                        continue;
                    }
                    current_url = ctx.room_url.clone();
                    wire = transport.get(room_url_str)?;
                }
                continue;
            }
            PageState::WaitingSelect | PageState::SelectDone | PageState::WaitingTurn => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    emit_entry("success", None);
                }
                match_started = true;
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                let op = commit_action(&page, &ActionCommit::Poll, &room_ctx)
                    .map_err(|e| e.to_string())?;
                current_url = op_target_url(&op, ctx.room_url);
                wire = transport.execute(&op, 6)?;
                continue;
            }
            PageState::BattleTurn(ref form) => {
                error_streak = 0;
                unknown_streak = 0;
                redirect_streak = 0;
                if !entered {
                    entered = true;
                    emit_entry("success", None);
                }
                match_started = true;

                let action_type = form.phase.action_name();
                let submit_key = form.submit_key();

                if last_submitted_key.as_ref() == Some(&submit_key) {
                    if !sleep_ctrl(ctx.control, poll_dur) {
                        continue;
                    }
                    current_url = ctx.room_url.clone();
                    wire = transport.get(room_url_str)?;
                    continue;
                }

                if let Some(mut pending) = pending_retry.take() {
                    if pending.submit_key == submit_key {
                        if pending.attempts >= MAX_POST_RETRIES {
                            log_anomaly(
                                ctx,
                                &match_id,
                                "POST_RETRY_EXHAUSTED",
                                &format!(
                                    "action={} MOVE={} NOW={} attempts={}",
                                    pending.submit_key.phase.action_name(),
                                    pending.option_value,
                                    pending.submit_key.now_token,
                                    pending.attempts
                                ),
                                Some(&wire.html),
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
                                action_type,
                                pending.option_value,
                                form.now_token
                            ),
                        );
                        let op = commit_action(
                            &page,
                            &ActionCommit::SubmitTurn {
                                option_value: pending.option_value.clone(),
                            },
                            &room_ctx,
                        )
                        .map_err(|e| e.to_string())?;
                        match transport.execute(&op, 1) {
                            Ok(r) => {
                                let post_url = op_target_url(&op, ctx.room_url);
                                let post_page = decode_page(&r, &post_url, Vocab::shared());
                                if verify_battle_post_accepted(&post_page, &pending.submit_key) {
                                    last_submitted_key = Some(pending.submit_key);
                                    current_url = post_url;
                                    wire = r;
                                } else {
                                    log_anomaly(
                                        ctx,
                                        &match_id,
                                        "POST_RETRY_REJECTED",
                                        &format!(
                                            "attempt={} action={} now={}",
                                            pending.attempts,
                                            action_type,
                                            form.now_token
                                        ),
                                        Some(&r.html),
                                    );
                                    pending_retry = Some(pending);
                                    if !sleep_ctrl(ctx.control, poll_dur) {
                                        continue;
                                    }
                                    current_url = ctx.room_url.clone();
                                    wire = transport.get(room_url_str)?;
                                }
                                continue;
                            }
                            Err(e) => {
                                log_anomaly(ctx, &match_id, "POST_RETRY_ERROR", &e, None);
                                pending_retry = Some(pending);
                                if !sleep_ctrl(ctx.control, poll_dur) {
                                    continue;
                                }
                                current_url = ctx.room_url.clone();
                                wire = transport.get(room_url_str)?;
                                continue;
                            }
                        }
                    }
                }

                let turn_num = form.now_token.parse::<u16>().unwrap_or(0).saturating_add(1);
                last_turn = last_turn.max(turn_num);

                let pdat_res = commit_action(
                    &page,
                    &ActionCommit::FetchCompanion {
                        kind: CompanionKind::Pdat,
                    },
                    &room_ctx,
                )
                .ok()
                .and_then(|op| transport.execute(&op, 6).ok())
                .and_then(|r| decode_pdat(&r.html, Vocab::shared()).ok());

                let llog_html = fetch_llog_with_retry(
                    transport,
                    ctx.room_url,
                    session.preview.as_ref(),
                    ctx.control,
                );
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

                if (ctx.control)() {
                    continue;
                }

                let started = Instant::now();
                let dec = session.decide_turn(
                    ctx.dex,
                    form,
                    pdat_res.as_ref(),
                    llog_html.as_deref(),
                )?;
                decisions += 1;

                if let Some(fb) = &dec.fallback {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "TURN_FALLBACK",
                        &format!("turn={turn_num} action={action_type} reason={fb}"),
                        llog_html.as_deref().or(Some(&wire.html)),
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
                            "now": form.now_token,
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
                            "legal_options": legal_options_json(&form.options),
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
                if (ctx.control)() {
                    continue;
                }
                let op = commit_action(
                    &page,
                    &ActionCommit::SubmitTurn {
                        option_value: dec.form_value.clone(),
                    },
                    &room_ctx,
                )
                .map_err(|e| e.to_string())?;
                match transport.execute(&op, 1) {
                    Ok(r) => {
                        let post_url = op_target_url(&op, ctx.room_url);
                        let post_page = decode_page(&r, &post_url, Vocab::shared());
                        if verify_battle_post_accepted(&post_page, &submit_key) {
                            last_submitted_key = Some(submit_key);
                            current_url = post_url;
                            wire = r;
                        } else {
                            log_anomaly(
                                ctx,
                                &match_id,
                                "POST_REJECTED",
                                &format!(
                                    "action={} now={} status={}",
                                    action_type, form.now_token, r.status_code
                                ),
                                Some(&r.html),
                            );
                            pending_retry = Some(PendingPost {
                                submit_key,
                                option_value: dec.form_value,
                                attempts: 1,
                            });
                            if !sleep_ctrl(ctx.control, poll_dur) {
                                continue;
                            }
                            current_url = ctx.room_url.clone();
                            wire = transport.get(room_url_str)?;
                        }
                    }
                    Err(e) => {
                        log_anomaly(ctx, &match_id, "POST_ERROR", &e, None);
                        pending_retry = Some(PendingPost {
                            submit_key,
                            option_value: dec.form_value,
                            attempts: 1,
                        });
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                    }
                }
                continue;
            }
            PageState::Unknown => {
                unknown_streak += 1;
                log_anomaly(
                    ctx,
                    &match_id,
                    "UNKNOWN_PAGE",
                    &format!("streak={unknown_streak}"),
                    Some(&wire.html),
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
                current_url = ctx.room_url.clone();
                wire = transport.get(room_url_str)?;
                continue;
            }
        }
    }
}

fn op_target_url(op: &HttpOp, fallback: &RoomUrl) -> RoomUrl {
    match op {
        HttpOp::Get { url } | HttpOp::PostForm { url, .. } | HttpOp::PostRaw { url, .. } => {
            RoomUrl::parse(url).unwrap_or_else(|_| fallback.clone())
        }
        HttpOp::Wait { .. } => fallback.clone(),
    }
}

fn recover_select_hidden_pick(
    form: &SelectConfirmForm,
    own_sets: &[PokemonSet],
) -> Option<[usize; 3]> {
    let lead_1based = form
        .hidden_fields
        .iter()
        .find(|(k, _)| k == "SENTE")
        .and_then(|(_, v)| v.parse::<usize>().ok())?;
    let lead = lead_1based.checked_sub(1)?;
    let mut bench = Vec::new();
    for (k, v) in &form.hidden_fields {
        if v == "1" {
            if let Some(rest) = k.strip_prefix('P') {
                if let Ok(slot_1based) = rest.parse::<usize>() {
                    if let Some(slot) = slot_1based.checked_sub(1) {
                        if slot != lead && !bench.contains(&slot) {
                            bench.push(slot);
                        }
                    }
                }
            }
        }
    }
    if bench.len() != 2 {
        return None;
    }
    let picked = [lead, bench[0], bench[1]];
    if picked.iter().any(|&i| i >= own_sets.len()) {
        return None;
    }
    let lv_sum = own_sets[picked[0]].level as u32
        + own_sets[picked[1]].level as u32
        + own_sets[picked[2]].level as u32;
    (lv_sum <= 155).then_some(picked)
}

fn fetch_llog_with_retry<T: CastleTransport>(
    transport: &mut T,
    room_url: &RoomUrl,
    expected_preview: Option<&PreviewRoster>,
    is_shutdown: &dyn Fn() -> bool,
) -> Option<String> {
    let url = room_url.with_action("LLOG").ok()?;
    for attempt in 0..3 {
        if let Ok(r) = transport.get(&url) {
            if r.status_code == 200
                && !r.html.trim().is_empty()
                && !matches!(
                    decode_page(&r, room_url, Vocab::shared()),
                    PageState::ServerError { .. }
                )
            {
                if let Ok(parsed) = decode_preview(&r.html, Vocab::shared()) {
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
        if attempt < 2 && !sleep_ctrl(is_shutdown, Duration::from_millis(300 * (attempt + 1) as u64))
        {
            break;
        }
    }
    None
}
