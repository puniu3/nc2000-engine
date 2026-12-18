//! Razor-thin I/O runner for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`).
//!
//! Architecture:
//!   `castle-wire` (external pure crate) — HTML/Wire -> State & (State, ActionCommit) -> HttpOp
//!   `transport.rs` — `CastleTransport` trait, `PbsTcpTransport`, `prepare_castle_team`
//!   `bridge.rs`    — `ActionTable`, `build_preview_request_json`, `build_battle_request`
//!   `session.rs`   — I/O-free 1-game session wrapping persistent `ProtocolAgent` + `LlogCursor`
//!   `mod.rs`       — thin polling/submission shell, plaintext logs, NDJSON `--events-stdout`

pub mod bridge;
pub mod fsm;
pub mod session;
pub mod transport;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use castle_wire::{
    commit_action, decode_llog, decode_page, decode_pdat, decode_preview, encode_euc_jp_percent,
    norm_trainer_compare, resolve_outcome, resolve_pdinput_return, verify_battle_post_accepted,
    verify_select_post_outcome, ActionCommit, BattleSubmitKey, CommitError, CompanionKind,
    EntryMode, FinishedReason, HttpOp, LlogOptions, MatchOutcome, PageState, PreviewRoster,
    RoomContext, RoomUrl, SelectConfirmForm, SelectPostOutcome, Vocab, WaitReason,
};
use nc2000_bot::{BeliefPrior, Observer, PickPrior, ProtocolTracker, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use serde_json::{json, Value};

use crate::assets::{
    live_search, load_dex, load_learnsets, os_entropy_u64, provenance, search_profiles,
    utc_now_file_stamp, utc_now_iso,
};
use crate::castle::fsm::{
    BattleTurnDecision, CheckDecision, EntryDecision, FinishedDecision, PdinputDecision,
    PendingPost, RedirectDecision, RunnerFsm, SelectDecision, ServerErrorDecision,
    UnknownDecision, MAX_POST_RETRIES,
};
use crate::castle::session::{
    base_meta_pool, castle_ruleset_for_lturn, detect_my_side, first_legal_pick, legal_options_json,
    CastleSession, SessionConfig,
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
    /// Uniform legal driver (no search, skips protocol bridge)
    pub random: bool,
    /// Full-pipeline probe driver (runs LLOG sync, bridge, `on_request`, `ActionTable`, skips MCTS)
    pub probe_driver: bool,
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
            name: crate::config::DEFAULT_PBS_NAME.to_string(),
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
            probe_driver: false,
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
    run_with_outcome_hooks(args, is_shutdown, on_entry).map(|_| ())
}

/// Like [`run_with_hooks`], returning the final game's outcome tag
/// (e.g. `"WIN"`, `"LOSE"`, `"DRAW"`, `"END"`, `"TIMEOUT"`, `"OCCUPIED"`,
/// `"FAILED"`, `"ERROR"`, `"ABORTED"`) if at least one game ran.
pub fn run_with_outcome_hooks<S, F>(
    args: CastleArgs,
    is_shutdown: S,
    on_entry: F,
) -> Result<Option<String>, String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
{
    run_with_match_hooks(args, is_shutdown, on_entry, || {})
}

/// Like [`run_with_outcome_hooks`], additionally invoking `on_match_start`
/// once per game after entry succeeds and the opponent has joined (`InMatch`).
pub fn run_with_match_hooks<S, F, M>(
    mut args: CastleArgs,
    is_shutdown: S,
    on_entry: F,
    on_match_start: M,
) -> Result<Option<String>, String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
    M: FnMut(),
{
    // Always enforce polite >=500ms polling floor on real network transport.
    args.poll_ms = args.poll_ms.max(500);
    run_loop(
        args,
        is_shutdown,
        on_entry,
        on_match_start,
        |ctx, game_idx, team, pd0, session, on_entry, on_match_start| {
            let mut transport = PbsTcpTransport::new();
            play_one_game(
                ctx,
                &mut transport,
                game_idx,
                team,
                pd0,
                session,
                on_entry,
                on_match_start,
            )
        },
    )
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
    run_with_transport_outcome(args, transport, is_shutdown, on_entry).map(|_| ())
}

/// Like [`run_with_transport`], returning the final game's outcome tag.
pub fn run_with_transport_outcome<T, S, F>(
    args: CastleArgs,
    transport: &mut T,
    is_shutdown: S,
    on_entry: F,
) -> Result<Option<String>, String>
where
    T: CastleTransport,
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
{
    run_with_transport_match_hooks(args, transport, is_shutdown, on_entry, || {})
}

/// Like [`run_with_transport_outcome`], additionally invoking `on_match_start`
/// once per game after entry succeeds and the opponent has joined (`InMatch`).
pub fn run_with_transport_match_hooks<T, S, F, M>(
    args: CastleArgs,
    transport: &mut T,
    is_shutdown: S,
    on_entry: F,
    on_match_start: M,
) -> Result<Option<String>, String>
where
    T: CastleTransport,
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
    M: FnMut(),
{
    run_loop(
        args,
        is_shutdown,
        on_entry,
        on_match_start,
        |ctx, game_idx, team, pd0, session, on_entry, on_match_start| {
            play_one_game(
                ctx,
                transport,
                game_idx,
                team,
                pd0,
                session,
                on_entry,
                on_match_start,
            )
        },
    )
}

fn run_loop<S, F, M, P>(
    args: CastleArgs,
    is_shutdown: S,
    mut on_entry: F,
    mut on_match_start: M,
    mut play_game: P,
) -> Result<Option<String>, String>
where
    S: Fn() -> bool,
    F: FnMut(&str, Option<&str>, &str),
    M: FnMut(),
    P: FnMut(
        &GameCtx,
        u64,
        &ChosenTeam,
        &str,
        CastleSession,
        &mut F,
        &mut M,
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
    let mut last_outcome: Option<String> = None;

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
            probe_driver: args.probe_driver,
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
            &mut on_match_start,
        )?;

        match summary.outcome.as_str() {
            "WIN" => wins += 1,
            "LOSE" => losses += 1,
            "DRAW" => draws += 1,
            _ => {}
        }
        last_outcome = Some(summary.outcome);

        if is_shutdown() || (args.games > 0 && game_idx >= args.games) {
            break;
        }
        if !args.no_human_delay && !sleep_ctrl(&is_shutdown, Duration::from_secs(3)) {
            break;
        }
    }

    diag(
        &args,
        &format!("session done: games={game_idx} W={wins} L={losses} D={draws}"),
    );
    Ok(last_outcome)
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

#[allow(clippy::too_many_arguments)]
fn play_one_game<T, F, M>(
    ctx: &GameCtx,
    transport: &mut T,
    game_idx: u64,
    chosen_team: &ChosenTeam,
    pd0_cookie: &str,
    mut session: CastleSession,
    on_entry: &mut F,
    on_match_start: &mut M,
) -> Result<GameSummary, String>
where
    T: CastleTransport,
    F: FnMut(&str, Option<&str>, &str),
    M: FnMut(),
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

    let mut fsm = RunnerFsm::new();
    let mut entry_emitted = false;
    let mut match_start_emitted = false;
    let mut battle_started = false;
    let mut waiting_since: Option<Instant> = None;
    let mut decisions = 0u32;
    let mut last_turn = 0u16;
    let mut last_llog_html: Option<String> = None;
    let mut rematch_checked = false;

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

    let mut emit_match_start = || {
        if match_start_emitted {
            return;
        }
        match_start_emitted = true;
        on_match_start();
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

    let poll_dur = Duration::from_millis(ctx.args.poll_ms);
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
            if fsm.should_withdraw_on_shutdown(&page) {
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
                match fsm.on_finished(reason, decisions) {
                    FinishedDecision::ResetStaleTitle => {
                        let op = commit_action(&page, &ActionCommit::ResetStaleTitle, &room_ctx)
                            .map_err(|e| e.to_string())?;
                        current_url = op_target_url(&op, ctx.room_url);
                        wire = transport.execute(&op, 6)?;
                        continue;
                    }
                    FinishedDecision::FinishMatch { emit_entry_failed } => {
                        if emit_entry_failed {
                            emit_entry("failed", Some(finished_reason_str(reason)));
                        }
                    }
                }
                let mut outcome = resolve_outcome(
                    &wire.html,
                    &ctx.args.name,
                    session.foe_name.as_deref(),
                );
                let llog_freshness = if outcome == MatchOutcome::Undecided {
                    LlogFreshness::TerminalOutcome
                } else {
                    LlogFreshness::AnyMatching
                };
                let final_llog = fetch_llog_with_retry(
                    transport,
                    ctx.room_url,
                    &session,
                    llog_freshness,
                    !ctx.args.no_human_delay,
                    ctx.control,
                )
                .or_else(|| last_llog_html.clone());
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
                let throttle = match fsm.on_redirect_other() {
                    RedirectDecision::Follow { throttle, .. } => throttle,
                    RedirectDecision::AbortLoop {
                        streak,
                        emit_entry_failed,
                    } => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "REDIRECT_LOOP",
                            &format!("redirect_streak={streak} location={location}"),
                            Some(&wire.html),
                        );
                        if emit_entry_failed {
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
                };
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
                if throttle && !sleep_ctrl(ctx.control, Duration::from_millis(500)) {
                    continue;
                }
                current_url = op_target_url(&op, ctx.room_url);
                wire = transport.execute(&op, 6)?;
                continue;
            }
            PageState::ServerError { ref message } => {
                match fsm.on_server_error(message) {
                    ServerErrorDecision::FailRoomOccupied => {
                        diag(ctx.args, &format!("PS.cgi ERROR: {message}"));
                        log_anomaly(ctx, &match_id, "SERVER_ERROR", message, Some(&wire.html));
                        emit_entry("failed", Some("room_occupied"));
                        return Ok(finish_game("FAILED", false, decisions, last_turn, &session, None));
                    }
                    ServerErrorDecision::AbortMaxErrors {
                        streak,
                        emit_entry_failed,
                    } => {
                        diag(ctx.args, &format!("PS.cgi ERROR ({streak}): {message}"));
                        log_anomaly(ctx, &match_id, "SERVER_ERROR", message, Some(&wire.html));
                        if emit_entry_failed {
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
                    ServerErrorDecision::RetryPoll { streak } => {
                        diag(ctx.args, &format!("PS.cgi ERROR ({streak}): {message}"));
                        log_anomaly(ctx, &match_id, "SERVER_ERROR", message, Some(&wire.html));
                    }
                }
                if !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                current_url = ctx.room_url.clone();
                wire = transport.get(room_url_str)?;
                continue;
            }
            PageState::Entry(ref entry_form) => {
                if fsm.is_entered() {
                    fsm.on_entry_wait();
                    let (outcome, final_llog) = resolve_entry_reset_outcome(
                        ctx,
                        transport,
                        &session,
                        battle_started,
                        last_llog_html.as_deref(),
                    );
                    return Ok(finish_game(
                        outcome_str(outcome),
                        false,
                        decisions,
                        last_turn,
                        &session,
                        final_llog.as_deref(),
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
                        fsm.on_entry_wait();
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
                        fsm.on_entry_wait();
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                        continue;
                    }
                    Ok(op) => {
                        match fsm.on_entry_page(entry_form.p1_waiting) {
                            EntryDecision::FinishAlreadyEntered => {
                                let (outcome, final_llog) = resolve_entry_reset_outcome(
                                    ctx,
                                    transport,
                                    &session,
                                    battle_started,
                                    last_llog_html.as_deref(),
                                );
                                return Ok(finish_game(
                                    outcome_str(outcome),
                                    false,
                                    decisions,
                                    last_turn,
                                    &session,
                                    final_llog.as_deref(),
                                ));
                            }
                            EntryDecision::FailEntryRejected => {
                                emit_entry("failed", Some("entry_rejected"));
                                return Ok(finish_game("FAILED", false, 0, 0, &session, None));
                            }
                            EntryDecision::SubmitEntry { joined_as_p2 } => {
                                if joined_as_p2 {
                                    adopt_host_lturn(entry_form.host_lturn, true, &mut session);
                                    diag(ctx.args, &format!("joining room {room_tag} as P2..."));
                                } else {
                                    diag(ctx.args, &format!("hosting room {room_tag} as P1..."));
                                }
                                current_url = op_target_url(&op, ctx.room_url);
                                wire = transport.execute(&op, 2)?;
                                continue;
                            }
                        }
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
            PageState::RedirectPdinput {
                ref location,
                ref sim,
            } => {
                if let PdinputDecision::AbortMaxRetries {
                    attempt,
                    emit_entry_failed,
                } = fsm.on_redirect_pdinput()
                {
                    log_anomaly(
                        ctx,
                        &match_id,
                        "PDINPUT_RETRY_MAX",
                        &format!("attempts={attempt} location={location}"),
                        Some(&wire.html),
                    );
                    if emit_entry_failed {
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
                if fsm.on_waiting_entry() {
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
                let (needs_poll_sleep, newly_entered) = match fsm.on_preview_check() {
                    CheckDecision::Proceed {
                        needs_poll_sleep,
                        newly_entered,
                        ..
                    } => (needs_poll_sleep, newly_entered),
                    CheckDecision::AbortMaxRetries { attempt } => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "CHECK_REJECTED_MAX",
                            &format!("attempts={attempt}"),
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
                };
                if newly_entered {
                    emit_entry("success", None);
                }
                if needs_poll_sleep && !sleep_ctrl(ctx.control, poll_dur) {
                    continue;
                }
                adopt_host_lturn(check_form.host_lturn, fsm.joined_as_p2(), &mut session);

                let started = Instant::now();
                let picked = if let Some(prev_pick) = session.picked {
                    prev_pick
                } else {
                    let preview_roster = match check_form.roster.clone() {
                        Some(roster) => roster,
                        None => decode_preview(&wire.html, Vocab::shared())
                            .map_err(|e| e.to_string())?,
                    };
                    if !rematch_checked {
                        rematch_checked = true;
                        if let Some(root) = ctx.castle_log_root {
                            restore_rematch(root, ctx.dex, &mut session, &preview_roster);
                        }
                    }
                    let dec = session.decide_preview_roster(ctx.dex, preview_roster)?;
                    if !fsm.is_in_match() {
                        fsm.mark_match_started();
                        emit_match_start();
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
                let select_dec = fsm.on_preview_select();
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
                match select_dec {
                    SelectDecision::AbortMaxRetries { attempt } => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "SELECT_REJECTED_MAX",
                            &format!("attempts={attempt}"),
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
                    SelectDecision::WaitAlreadySent { newly_entered } => {
                        if newly_entered {
                            emit_entry("success", None);
                        }
                        emit_match_start();
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                    }
                    SelectDecision::SubmitConfirm {
                        attempt,
                        newly_entered,
                    } => {
                        if newly_entered {
                            emit_entry("success", None);
                        }
                        emit_match_start();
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
                                let outcome = verify_select_post_outcome(&post_page);
                                fsm.on_select_post_outcome(outcome);
                                match outcome {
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
                                                &format!("attempt={attempt}"),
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
                    }
                }
                continue;
            }
            PageState::WaitingSelect | PageState::SelectDone | PageState::WaitingTurn => {
                if fsm.on_waiting_match() {
                    emit_entry("success", None);
                }
                emit_match_start();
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
                battle_started = true;
                let action_type = form.phase.action_name();
                let submit_key = form.submit_key();

                match fsm.on_battle_turn(&submit_key) {
                    BattleTurnDecision::SkipAlreadySubmitted { newly_entered } => {
                        if newly_entered {
                            emit_entry("success", None);
                        }
                        emit_match_start();
                        if !sleep_ctrl(ctx.control, poll_dur) {
                            continue;
                        }
                        current_url = ctx.room_url.clone();
                        wire = transport.get(room_url_str)?;
                        continue;
                    }
                    BattleTurnDecision::AbortPostRetryExhausted { pending } => {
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
                    BattleTurnDecision::RetryPending {
                        pending,
                        newly_entered,
                    } => {
                        if newly_entered {
                            emit_entry("success", None);
                        }
                        emit_match_start();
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
                                    fsm.on_battle_post_accepted(pending.submit_key);
                                    current_url = post_url;
                                    wire = r;
                                } else {
                                    log_anomaly(
                                        ctx,
                                        &match_id,
                                        "POST_RETRY_REJECTED",
                                        &format!(
                                            "attempt={} action={} now={}",
                                            pending.attempts, action_type, form.now_token
                                        ),
                                        Some(&r.html),
                                    );
                                    fsm.on_battle_post_rejected(pending);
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
                                fsm.on_battle_post_rejected(pending);
                                if !sleep_ctrl(ctx.control, poll_dur) {
                                    continue;
                                }
                                current_url = ctx.room_url.clone();
                                wire = transport.get(room_url_str)?;
                                continue;
                            }
                        }
                    }
                    BattleTurnDecision::DecideFresh { newly_entered } => {
                        if newly_entered {
                            emit_entry("success", None);
                        }
                        emit_match_start();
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
                    &session,
                    LlogFreshness::Turn(form),
                    !ctx.args.no_human_delay,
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

                if !rematch_checked && !session.has_agent() {
                    if let (Some(root), Some(ref lh)) = (ctx.castle_log_root, &llog_html) {
                        if let Ok(reconstructed) = decode_preview(lh, Vocab::shared()) {
                            rematch_checked = true;
                            restore_rematch(root, ctx.dex, &mut session, &reconstructed);
                        }
                    }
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
                            fsm.on_battle_post_accepted(submit_key);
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
                            fsm.on_battle_post_rejected(PendingPost {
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
                        fsm.on_battle_post_rejected(PendingPost {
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
                match fsm.on_unknown_page() {
                    UnknownDecision::AbortMaxUnknown {
                        streak,
                        emit_entry_failed,
                    } => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "UNKNOWN_PAGE",
                            &format!("streak={streak}"),
                            Some(&wire.html),
                        );
                        if emit_entry_failed {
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
                    UnknownDecision::RetryPoll { streak } => {
                        log_anomaly(
                            ctx,
                            &match_id,
                            "UNKNOWN_PAGE",
                            &format!("streak={streak}"),
                            Some(&wire.html),
                        );
                    }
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

enum LlogFreshness<'a> {
    Turn(&'a castle_wire::TurnForm),
    AnyMatching,
    TerminalOutcome,
}

fn resolve_entry_reset_outcome<T: CastleTransport>(
    ctx: &GameCtx,
    transport: &mut T,
    session: &CastleSession,
    battle_started: bool,
    last_llog_html: Option<&str>,
) -> (MatchOutcome, Option<String>) {
    // Only fetch/resolve LLOG when this game actually reached battle AND
    // `session.preview` verified both trainer names and 6-mon rosters.
    // Otherwise:
    // - A reset during rematch preview could read the previous match's LLOG.
    // - A reconnect whose in-game LLOG failed identity verification could
    //   resolve an unrelated cached LLOG.
    if !battle_started || session.preview.is_none() {
        return (MatchOutcome::Undecided, last_llog_html.map(str::to_string));
    }
    let final_llog = fetch_llog_with_retry(
        transport,
        ctx.room_url,
        session,
        LlogFreshness::TerminalOutcome,
        !ctx.args.no_human_delay,
        ctx.control,
    )
    .or_else(|| last_llog_html.map(str::to_string));
    let outcome = final_llog
        .as_deref()
        .map(|lh| resolve_outcome(lh, &ctx.args.name, session.foe_name.as_deref()))
        .unwrap_or(MatchOutcome::Undecided);
    (outcome, final_llog)
}

fn fetch_llog_with_retry<T: CastleTransport>(
    transport: &mut T,
    room_url: &RoomUrl,
    session: &CastleSession,
    freshness: LlogFreshness<'_>,
    retry_backoff: bool,
    is_shutdown: &dyn Fn() -> bool,
) -> Option<String> {
    let url = room_url.with_action("LLOG").ok()?;
    let expected_preview = session.preview.as_ref();
    let mut last_identity_ok: Option<String> = None;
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
                        let effective_side = if expected_preview.is_some() {
                            session.my_side
                        } else {
                            detect_my_side(&parsed, &session.bot_name, &session.own_sets)
                        };
                        let fresh_ok = match freshness {
                            LlogFreshness::Turn(form) => {
                                let req_turns = form.now_token.trim().parse::<u16>().unwrap_or(0)
                                    + u16::from(form.phase.is_force_switch());
                                decode_llog(
                                    &r.html,
                                    Some(&parsed),
                                    &LlogOptions::default(),
                                    Vocab::shared(),
                                )
                                .is_ok_and(|ll| {
                                    if ll.turns_seen < req_turns {
                                        return false;
                                    }
                                    match form.phase {
                                        castle_wire::TurnPhase::Change => {
                                            ll.active_slot[effective_side]
                                                .and_then(|sl| {
                                                    ll.fainted[effective_side].get(sl).copied()
                                                })
                                                .unwrap_or(true)
                                        }
                                        castle_wire::TurnPhase::Input => {
                                            // Verify LLOG active mon matches live top table (catches
                                            // post-faint/pre-replacement stale LLOG at same `NOW`).
                                            for s in 0..2 {
                                                if let Some(live_sp) =
                                                    form.active_sides[s].species_id.as_deref()
                                                {
                                                    if let Some(sl) = ll.active_slot[s] {
                                                        let llog_sp = ll.rosters[s]
                                                            .get(sl)
                                                            .map(|m| m.species_id.as_str());
                                                        let llog_fnt = ll.fainted[s]
                                                            .get(sl)
                                                            .copied()
                                                            .unwrap_or(false);
                                                        if llog_sp != Some(live_sp) || llog_fnt {
                                                            return false;
                                                        }
                                                    }
                                                }
                                            }
                                            true
                                        }
                                        castle_wire::TurnPhase::Batonn => true,
                                    }
                                })
                            }
                            LlogFreshness::AnyMatching => true,
                            LlogFreshness::TerminalOutcome => {
                                resolve_outcome(
                                    &r.html,
                                    &session.bot_name,
                                    session.foe_name.as_deref(),
                                ) != MatchOutcome::Undecided
                            }
                        };
                        if fresh_ok {
                            return Some(r.html);
                        }
                        last_identity_ok = Some(r.html);
                    }
                }
            }
        }
        if attempt < 2
            && retry_backoff
            && !sleep_ctrl(is_shutdown, Duration::from_millis(300 * (attempt + 1) as u64))
        {
            break;
        }
    }
    last_identity_ok
}

fn restore_rematch(root: &Path, dex: &Dex, session: &mut CastleSession, roster: &PreviewRoster) {
    let side = detect_my_side(roster, &session.bot_name, &session.own_sets);
    let foe = if side == 0 { &roster.p2_name } else { &roster.p1_name };
    let Some(current) = preview_observer(dex, side, session.cfg.ruleset, roster) else {
        return;
    };
    if let Some(previous) = load_matching_observer(root, dex, foe, &current) {
        session.set_rematch_observer(previous);
    }
}

fn preview_observer(
    dex: &Dex,
    side: usize,
    ruleset: Ruleset,
    roster: &PreviewRoster,
) -> Option<Observer> {
    let lines = castle_wire::preview_protocol_lines(roster);
    ProtocolTracker::observe_preview_lines(dex, side, ruleset, &lines)
}

fn load_matching_observer(
    root: &Path,
    dex: &Dex,
    foe_name: &str,
    current: &Observer,
) -> Option<Arc<Observer>> {
    let foe = norm_trainer_compare(foe_name);
    if foe.is_empty() {
        return None;
    }
    // Keep the roster limit across rotations, opening older files only if needed.
    let logs = ["matches.jsonl", "matches.jsonl.1", "matches.jsonl.2"].map(|file| {
        std::cell::LazyCell::new(move || fs::read_to_string(root.join(file)).unwrap_or_default())
    });
    let history = logs.iter().flat_map(|raw| raw.lines().rev()).filter_map(|line| {
        let entry: Value = serde_json::from_str(line).ok()?;
        if norm_trainer_compare(entry.get("foe")?.as_str()?) != foe {
            return None;
        }
        Some(read_match_preview(root, dex, &foe, &entry))
    });
    let (html, preview, side, ruleset) = current.latest_rematch(history)?;
    let llog = decode_llog(&html, Some(&preview), &LlogOptions::default(), Vocab::shared()).ok()?;
    let obs = ProtocolTracker::observe_protocol_lines(dex, side, ruleset, &llog.lines)?;
    (obs.has_set_evidence() && current.shell_matches(&obs)).then(|| Arc::new(obs))
}

type MatchSource = (String, PreviewRoster, usize, Ruleset);

fn read_match_preview(
    root: &Path,
    dex: &Dex,
    foe: &str,
    entry: &Value,
) -> Option<(Observer, MatchSource)> {
    let rel = entry.get("llog_file")?.as_str()?;
    if !rel.starts_with("llog/") || rel.contains("..") {
        return None;
    }
    let side = usize::try_from(entry.get("side")?.as_u64()?).ok()?;
    let ruleset = match entry.get("ruleset").and_then(Value::as_str) {
        Some("gen2stadium2nc2000") => Ruleset::PsStadium2,
        _ => Ruleset::castle_free(),
    };
    let html = fs::read_to_string(root.join(rel)).ok()?;
    let preview = decode_preview(&html, Vocab::shared()).ok()?;
    let opponent = match side {
        0 => &preview.p2_name,
        1 => &preview.p1_name,
        _ => return None,
    };
    if norm_trainer_compare(opponent) != foe {
        return None;
    }
    let obs = preview_observer(dex, side, ruleset, &preview)?;
    Some((obs, (html, preview, side, ruleset)))
}

#[cfg(test)]
mod rematch_tests {
    use super::*;

    const SAMPLE_LLOG_1: &str = r#"
<table><tr><td>Alice</td><td rowspan=2>vs</td><td>Bob</td></tr>
<tr><td valign=middle><tt>カビゴン♂ LV55 ○</tt><br><tt>ポリゴン2 LV50 ○</tt><br><tt>ニドラン♂ LV50 ○</tt></td>
<td valign=middle><tt>サンダー LV55 ○</tt><br><tt>サンダース♂ LV50 ○</tt><br><tt>ニドラン♀ LV50 ○</tt></td></tr></table>
<hr>
<P ALIGN="left"><B>Alice</B>は<B>カビゴン</B>を繰り出した！</P>
<P ALIGN="right"><B>Bob</B>は<B>サンダー</B>を繰り出した！</P>
<hr>
<P ALIGN="right"><IMG ALT="Bobの"><B>サンダー</B>の<B>10まんボルト</B>！</P>
<P ALIGN="right"><IMG ALT="Aliceの"><B>カビゴン</B>の HP 292→ 210</P>
<P ALIGN="left"><IMG ALT="Aliceの"><B>カビゴン</B>の<B>ねむる</B>！<BR><B>カビゴン</B>は眠りはじめた！<BR><B>カビゴン</B>の HP 210→ 292</P>
"#;

    const SAMPLE_LLOG_2_DIFF_SHELL: &str = r#"
<table><tr><td>Alice</td><td rowspan=2>vs</td><td>Bob</td></tr>
<tr><td valign=middle><tt>カビゴン♂ LV55 ○</tt><br><tt>ポリゴン2 LV50 ○</tt><br><tt>ニドラン♂ LV50 ○</tt></td>
<td valign=middle><tt>ライコウ LV55 ○</tt><br><tt>サンダース♂ LV50 ○</tt><br><tt>ニドラン♀ LV50 ○</tt></td></tr></table>
<hr>
<P ALIGN="left"><B>Alice</B>は<B>カビゴン</B>を繰り出した！</P>
<P ALIGN="right"><B>Bob</B>は<B>ライコウ</B>を繰り出した！</P>
<hr>
<P ALIGN="right"><IMG ALT="Bobの"><B>ライコウ</B>の<B>かみなり</B>！</P>
"#;

    #[test]
    fn load_matching_observer_reads_latest_entry_for_foe_and_roster() {
        let dex = load_dex();
        let dir = std::env::temp_dir().join(format!(
            "nc2000-rematch-test-{}-{}",
            std::process::id(),
            utc_now_file_stamp()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("llog")).unwrap();
        fs::write(dir.join("llog/m1.html"), SAMPLE_LLOG_1).unwrap();
        fs::write(dir.join("llog/m2.html"), SAMPLE_LLOG_2_DIFF_SHELL).unwrap();

        let matches_path = dir.join("matches.jsonl");
        append_jsonl(
            &matches_path,
            &json!({
                "match_id": "m1",
                "side": 0,
                "foe": "Bob",
                "ruleset": "castle-free",
                "llog_file": "llog/m1.html"
            }),
        )
        .unwrap();

        // First lookup sees m1 (Zapdos revealed Thunderbolt).
        let roster = decode_preview(SAMPLE_LLOG_1, Vocab::shared()).unwrap();
        let current = preview_observer(&dex, 0, Ruleset::castle_free(), &roster).unwrap();
        let obs1 = load_matching_observer(&dir, &dex, "Bob", &current).expect("obs from m1");
        assert_eq!(obs1.mons()[0].species, dex.species.id("zapdos").unwrap());
        assert_eq!(
            obs1.mons()[0].revealed_moves,
            vec![dex.moves.id("thunderbolt").unwrap()]
        );
        // Unrelated opponent gets None.
        assert!(load_matching_observer(&dir, &dex, "Charlie", &current).is_none());

        // Append a second match m2 against Bob with a DIFFERENT shell (Raikou instead of Zapdos).
        append_jsonl(
            &matches_path,
            &json!({
                "match_id": "m2",
                "side": 0,
                "foe": "Bob",
                "ruleset": "castle-free",
                "llog_file": "llog/m2.html"
            }),
        )
        .unwrap();

        // Lookup must return ONLY the last match (m2, Raikou) — never fall back to m1.
        let roster = decode_preview(SAMPLE_LLOG_2_DIFF_SHELL, Vocab::shared()).unwrap();
        let current = preview_observer(&dex, 0, Ruleset::castle_free(), &roster).unwrap();
        let obs2 = load_matching_observer(&dir, &dex, "Bob", &current).expect("obs from m2");
        assert_eq!(obs2.mons()[0].species, dex.species.id("raikou").unwrap());
        assert_eq!(
            obs2.mons()[0].revealed_moves,
            vec![dex.moves.id("thunder").unwrap()]
        );
        assert!(!obs2.shell_matches(&obs1));

        // End-to-end check: wiring obs1 into a fresh CastleSession against the same shell
        // activates the rematch belief at Team Preview (`rematch_active == true`), while
        // obs2 (different shell) stays inactive.
        let own_txt = "\
Snorlax (M) @ Leftovers
Level: 55
- Body Slam
- Curse
- Rest
- Sleep Talk

Porygon2 @ Miracle Berry
Level: 50
- Ice Beam
- Thunderbolt
- Recover
- Double-Edge

Nidoran-M (M) @ Gold Berry
Level: 50
- Tackle
- Leer
- Peck
- Focus Energy
";
        let own_sets = crate::teams::import_showdown_txt(own_txt, &dex).unwrap();
        let preview_same = decode_preview(SAMPLE_LLOG_1, Vocab::shared()).unwrap();
        let make_cfg = || SessionConfig {
            ruleset: Ruleset::castle_free(),
            search_c: 0.4,
            adaptive_battle: false,
            battle_iters: 64,
            preview_iters: 64,
            random_driver: false,
            probe_driver: false,
            seed_pinned: true,
            base_seed: 123,
            belief_prior: None,
            pick_prior: None,
        };
        let mut s_match = CastleSession::new("Alice".into(), own_sets.clone(), make_cfg(), base_meta_pool(), 1);
        s_match.set_rematch_observer(obs1);
        let dec_match = s_match.decide_preview_roster(&dex, preview_same.clone()).unwrap();
        assert_eq!(
            dec_match
                .belief_info
                .as_ref()
                .and_then(|v| v.get("rematch_active"))
                .and_then(|v| v.as_bool()),
            Some(true),
            "same shell rematch must activate rematch belief at Team Preview"
        );

        let mut s_diff = CastleSession::new("Alice".into(), own_sets, make_cfg(), base_meta_pool(), 2);
        s_diff.set_rematch_observer(obs2);
        let dec_diff = s_diff.decide_preview_roster(&dex, preview_same).unwrap();
        assert_eq!(
            dec_diff
                .belief_info
                .as_ref()
                .and_then(|v| v.get("rematch_active"))
                .and_then(|v| v.as_bool()),
            None,
            "different shell in last match must leave rematch belief inactive"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
