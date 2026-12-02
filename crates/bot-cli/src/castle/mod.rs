//! Native Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) bot (`nc2000-bot castle`).
//! Self-contained EUC-JP HTTP/1.0, HTML/PDAT/LLOG observation, `ProtocolAgent`
//! (`castle-free` default), continuation recovery, `--tier default|mercy` boundary,
//! NDJSON `--events-stdout`, and write-time pseudonymized logging.

pub mod html;
pub mod http;
pub mod llog;
pub mod observe;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Args;
use nc2000_bot::{BeliefPrior, PickPrior, ProtocolAgent, RmConfig};
use nc2000_engine::dex::toid;
use nc2000_engine::rules::Ruleset;
use serde_json::{json, Value};
use url::Url;

use crate::assets::{
    live_search, load_dex, load_learnsets, os_entropy_u64, provenance, search_profiles,
    utc_now_file_stamp, utc_now_iso,
};
use crate::castle::html::{
    classify_page, parse_battle_turn_html, parse_pdat_html, parse_room_turn_limit,
    parse_team_preview_html, resolve_bot_outcome, OptionKind, PageKind, PreviewMonInfo,
};
use crate::castle::http::{encode_euc_jp_percent, encode_team_pd0_cookie, PbsHttpClient};
use crate::castle::llog::{advance_llog_to_turn, parse_llog_html};
use crate::castle::observe::{
    base_meta_pool, build_position_spec, load_opponent_db, parse_or_fallback_preview_pick,
    record_opponent_observation, resolve_legal_pbs_option, save_opponent_db, update_seen_foe,
    SeenFoeMon,
};
use crate::logger::{append_jsonl, normalize_set_nicknames, Pseudonymizer};
use crate::teams::{
    embedded_mercy_pool, embedded_v4_pool, load_pool_file, load_team_dir, pick_team, ChosenTeam,
    SmallRng, TeamPool,
};

#[derive(Args, Debug, Clone)]
pub struct CastleArgs {
    /// PBS room letter (C..O), Castle alias (第1..第6), or full PS.cgi URL
    #[arg(long, default_value = "K")]
    pub room: String,
    /// Trainer name registered in PS.cgi
    #[arg(long, default_value = "nc2000bot")]
    pub name: String,
    /// Entry password (never logged)
    #[arg(long, default_value = "nc2pass")]
    pub pass: String,
    /// Host entry comment (never logged)
    #[arg(long, default_value = "よろしくおねがいします")]
    pub msg: String,
    /// Room entry mode: host | join | auto
    #[arg(long, default_value = "host")]
    pub mode: String,
    /// Strength/party tier boundary flag: default | mercy
    #[arg(long, default_value = "default")]
    pub tier: String,
    /// Team spec: pool:random | pool:ID | pool:IDX | FILE.json
    #[arg(long)]
    pub team: Option<String>,
    /// Custom own-team pool JSON override
    #[arg(long)]
    pub pool: Option<String>,
    /// Directory of Showdown .txt teams override
    #[arg(long)]
    pub team_dir: Option<String>,
    /// Override fixed battle search iterations (disables adaptive)
    #[arg(long)]
    pub iters: Option<u32>,
    /// Override team preview search iterations
    #[arg(long)]
    pub preview_iters: Option<u32>,
    /// Base RNG seed
    #[arg(long)]
    pub seed: Option<u64>,
    /// Polling interval while waiting (ms)
    #[arg(long, default_value_t = 2500)]
    pub poll_ms: u64,
    /// Max seconds to wait for opponent before leaving empty room (0 = none)
    #[arg(long, default_value_t = 240)]
    pub host_timeout_sec: u64,
    /// Number of games to play (0 = unlimited)
    #[arg(long, default_value_t = 1)]
    pub games: u64,
    /// Turn time limit field when hosting as P1 (0 = unlimited)
    #[arg(long, default_value_t = 0)]
    pub tlimit: u32,
    /// Max turn limit field when hosting as P1 (0 = unlimited -> castle-free)
    #[arg(long, default_value_t = 0)]
    pub lturn: u16,
    /// Disable human-like minimum pacing delays
    #[arg(long, default_value_t = false)]
    pub no_human_delay: bool,
    /// Uniform legal driver (no search)
    #[arg(long, default_value_t = false)]
    pub random: bool,
    /// Emit NDJSON lifecycle events to stdout (diagnostic logs go to stderr)
    #[arg(long, default_value_t = false)]
    pub events_stdout: bool,
    /// Directory for pseudonymized decision/match/anomaly logs
    #[arg(long)]
    pub log_dir: Option<String>,
    /// Directory for persistent opponent-db.json (defaults to --log-dir)
    #[arg(long)]
    pub state_dir: Option<String>,
    /// Disable persistent opponent DB
    #[arg(long, default_value_t = false)]
    pub no_opponent_db: bool,
    /// Optional community belief prior JSON path
    #[arg(long)]
    pub belief_prior: Option<String>,
    /// Optional team preview pick prior JSON path
    #[arg(long)]
    pub pick_prior: Option<String>,
    /// Salt for player name pseudonymization
    #[arg(long, env = "NC2000_LOG_SALT", default_value = "nc2000-default-salt")]
    pub name_salt: String,
    /// Minimal diagnostic logging
    #[arg(long, default_value_t = false)]
    pub quiet: bool,
}

pub fn resolve_room_url(raw: &str) -> (String, String) {
    let trimmed = raw.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let tag = trimmed
            .split("/PBS/_/")
            .nth(1)
            .and_then(|s| s.split('/').next())
            .unwrap_or("ROOM")
            .to_ascii_uppercase();
        return (trimmed.to_string(), tag);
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
    (format!("http://psense.lib.net/PBS/_/{tag}/PS.cgi"), tag)
}

fn ruleset_id_for_lturn(lturn: u16) -> String {
    match lturn {
        0 => "castle-free".to_string(),
        80 => "castle-tournament".to_string(),
        n => format!("castle-custom-{n}"),
    }
}

fn emit_event(enabled: bool, payload: &Value) {
    if !enabled {
        return;
    }
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{payload}");
    let _ = out.flush();
}

pub fn run(args: CastleArgs) -> Result<(), String> {
    if !matches!(args.mode.as_str(), "host" | "join" | "auto") {
        return Err("--mode must be `host`, `join`, or `auto`".to_string());
    }
    let tier = args.tier.trim().to_ascii_lowercase();
    let is_mercy = match tier.as_str() {
        "default" => false,
        "mercy" => true,
        _ => return Err(format!("invalid --tier `{}`", args.tier)),
    };
    let canonical_tier = if is_mercy { "mercy" } else { "default" };

    let dex = load_dex();
    let learnsets = load_learnsets();
    let ruleset_id = ruleset_id_for_lturn(args.lturn);
    let ruleset = Ruleset::parse_id(&ruleset_id)
        .ok_or_else(|| format!("unknown Castle ruleset `{ruleset_id}`"))?;

    let live = live_search();
    let search_c = search_profiles().blind.c;

    // Tier policy is owned upstream (search spine is 100% unified across tiers):
    // - `default`: full adaptive `policy-v7` search + weighted v4 flagship catalog
    // - `mercy`: same search spine, weaker diverse team pool (`belief-pool-v3`, uniform draw)
    let adaptive_battle = !args.random && args.iters.is_none();
    let battle_iters = args.iters.unwrap_or_else(|| live.adaptive_cap());
    let preview_iters = if let Some(n) = args.preview_iters {
        n
    } else if let Some(n) = args.iters {
        n.saturating_mul(3)
    } else {
        live.unknown_preview
    };

    let belief_prior = if let Some(p) = &args.belief_prior {
        let text = fs::read_to_string(p).map_err(|e| format!("read --belief-prior {p}: {e}"))?;
        let parsed = BeliefPrior::from_json(&text);
        if parsed.is_empty() {
            None
        } else {
            Some(Arc::new(parsed))
        }
    } else {
        None
    };

    let pick_prior = if let Some(p) = &args.pick_prior {
        let text = fs::read_to_string(p).map_err(|e| format!("read --pick-prior {p}: {e}"))?;
        PickPrior::from_json(&text).ok().map(Arc::new)
    } else {
        None
    };

    let (room_url, room_tag) = resolve_room_url(&args.room);
    let seed_pinned = args.seed.is_some();
    let base_seed = args.seed.unwrap_or_else(os_entropy_u64);
    let mut rng = SmallRng::new(base_seed);
    let pseudo = Pseudonymizer::new(args.name_salt.clone());
    let meta_pool = base_meta_pool();

    let log_dir_castle = args
        .log_dir
        .as_ref()
        .map(|d| Path::new(d).join("castle"));
    let opponent_db_path: Option<PathBuf> = if args.no_opponent_db {
        None
    } else {
        args.state_dir
            .as_ref()
            .or(args.log_dir.as_ref())
            .map(|d| Path::new(d).join("castle").join("opponent-db.json"))
    };

    let load_pool = || -> Result<(TeamPool, String), String> {
        if let Some(dir) = &args.team_dir {
            let p = load_team_dir(Path::new(dir), &dex, &learnsets, ruleset, false)?;
            return Ok((p, format!("team-dir:{dir}")));
        }
        if let Some(file) = &args.pool {
            let p = load_pool_file(Path::new(file))?;
            return Ok((p, format!("pool:{file}")));
        }
        if is_mercy {
            return Ok((embedded_mercy_pool(), "mercy-bp3".to_string()));
        }
        Ok((embedded_v4_pool(), "v4".to_string()))
    };

    let log_diag = |msg: &str| {
        if !args.quiet {
            eprintln!("[castle:{room_tag}] {msg}");
        }
    };

    let mut games_done = 0u64;
    while args.games == 0 || games_done < args.games {
        let (pool, pool_label) = load_pool()?;
        let team_spec = args.team.as_deref().unwrap_or("pool:random");
        let mut chosen_team = pick_team(
            team_spec,
            &pool,
            &pool_label,
            &dex,
            &learnsets,
            ruleset,
            &mut rng,
        )?;
        // Align own_sets with PBS cookie workaround (bitterberry -> iceberry) so search & live item match.
        for s in &mut chosen_team.sets {
            if toid(&s.item) == "bitterberry" {
                s.item = "Ice Berry".to_string();
            }
        }
        let pd0_cookie = encode_team_pd0_cookie(&chosen_team.sets, &dex)?;

        let mut ctx = GameRunCtx {
            args: &args,
            dex: &dex,
            meta_pool: &meta_pool,
            ruleset,
            ruleset_id: ruleset_id.clone(),
            room_url: &room_url,
            room_tag: &room_tag,
            canonical_tier,
            adaptive_battle,
            battle_iters,
            preview_iters,
            search_c,
            seed_pinned,
            base_seed,
            belief_prior: belief_prior.as_ref(),
            pick_prior: pick_prior.as_ref(),
            pseudo: &pseudo,
            log_dir: log_dir_castle.as_deref(),
            opponent_db_path: opponent_db_path.as_deref(),
            rng: &mut rng,
        };

        log_diag(&format!(
            "Game #{}: room={} tier={} team={} adaptive={} battle_iters={} preview_iters={} ruleset={}",
            games_done + 1,
            room_url,
            canonical_tier,
            chosen_team.label,
            adaptive_battle,
            battle_iters,
            preview_iters,
            ruleset_id
        ));

        play_one_game(&mut ctx, games_done, &chosen_team, &pd0_cookie)?;
        games_done += 1;
    }

    Ok(())
}

struct GameRunCtx<'a> {
    args: &'a CastleArgs,
    dex: &'a nc2000_engine::dex::Dex,
    meta_pool: &'a nc2000_bot::preview::MetaPool,
    ruleset: Ruleset,
    ruleset_id: String,
    room_url: &'a str,
    room_tag: &'a str,
    canonical_tier: &'a str,
    adaptive_battle: bool,
    battle_iters: u32,
    preview_iters: u32,
    search_c: f64,
    seed_pinned: bool,
    base_seed: u64,
    belief_prior: Option<&'a Arc<BeliefPrior>>,
    pick_prior: Option<&'a Arc<PickPrior>>,
    pseudo: &'a Pseudonymizer,
    log_dir: Option<&'a Path>,
    opponent_db_path: Option<&'a Path>,
    rng: &'a mut SmallRng,
}

impl<'a> GameRunCtx<'a> {
    fn log(&self, msg: &str) {
        if !self.args.quiet {
            eprintln!("[castle:{}] {msg}", self.room_tag);
        }
    }

    /// Independent per-decision seed (fixes fork HIGH-2 intra-game mixed-strategy correlation).
    fn next_decision_seed(&self, game_idx: u64, decision_ordinal: u32, side: usize) -> u64 {
        if !self.seed_pinned {
            return os_entropy_u64();
        }
        let mut z = self
            .base_seed
            .wrapping_add(game_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add((decision_ordinal as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add((side as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn adopt_host_lturn_if_p2(&mut self, my_side: usize, html: &str) {
        if my_side != 1 || self.args.lturn != 0 {
            return;
        }
        if let Some(detected) = parse_room_turn_limit(html) {
            let new_id = ruleset_id_for_lturn(detected);
            if new_id != self.ruleset_id {
                if let Some(rs) = Ruleset::parse_id(&new_id) {
                    self.log(&format!(
                        "Detected host L_TURN={detected} as P2; switching ruleset {} -> {new_id}",
                        self.ruleset_id
                    ));
                    self.ruleset = rs;
                    self.ruleset_id = new_id;
                }
            }
        }
    }

    fn log_anomaly(&self, match_id: &str, code: &str, detail: Value) {
        let Some(dir) = self.log_dir else {
            return;
        };
        let row = json!({
            "ts": utc_now_iso(),
            "match_id": match_id,
            "code": code,
            "detail": detail,
            "provenance": provenance("nc2000-bot-castle", "blind", &self.ruleset_id),
        });
        let _ = append_jsonl(&dir.join("anomalies.jsonl"), &row);
    }
}

fn play_one_game(
    ctx: &mut GameRunCtx<'_>,
    game_idx: u64,
    team: &ChosenTeam,
    pd0_cookie: &str,
) -> Result<(), String> {
    let mut http = PbsHttpClient::new();
    http.set_cookie("PD0", pd0_cookie);
    http.set_cookie("PBS", &format!("{}_{}", ctx.args.name, ctx.args.pass));

    let mut opponent_db = ctx
        .opponent_db_path
        .map(load_opponent_db)
        .unwrap_or_default();

    let match_id = format!(
        "{}-{}-g{}",
        utc_now_file_stamp(),
        ctx.room_tag,
        game_idx + 1
    );
    let decision_log_rel = format!("decisions/{match_id}.jsonl");
    let decision_log_path = ctx.log_dir.map(|d| d.join(&decision_log_rel));

    let mut my_side: Option<usize> = None;
    let mut foe_name: Option<String> = None;
    let mut preview_sides: Option<[Vec<PreviewMonInfo>; 2]> = None;
    let mut picked_roster_slots: Option<[usize; 3]> = None;
    let mut seen_foe: Vec<SeenFoeMon> = Vec::new();
    let mut decisions: u32 = 0;
    let mut last_turn: u16 = 0;
    let mut entered_room = false;
    let mut entry_attempts: u32 = 0;
    let mut entry_status_sent = false;
    let mut host_wait_started: Option<Instant> = None;
    let mut unknown_streak: u32 = 0;
    let mut last_submitted_key: Option<String> = None;
    let mut pending_post_retry: Option<(String, String)> = None;

    let report_entry = |ctx: &GameRunCtx<'_>, sent: &mut bool, status: &str, reason: &str| {
        if *sent {
            return;
        }
        *sent = true;
        emit_event(
            ctx.args.events_stdout,
            &json!({
                "event": "entry_status",
                "status": status,
                "reason": reason,
                "room": ctx.room_tag,
                "room_url": ctx.room_url,
                "tier": ctx.canonical_tier,
            }),
        );
    };

    let finish_game = |ctx: &mut GameRunCtx<'_>,
                       opponent_db: &mut observe::OpponentDb,
                       outcome: &str,
                       timed_out: bool,
                       my_side: Option<usize>,
                       foe_name: Option<&str>,
                       preview_sides: Option<&[Vec<PreviewMonInfo>; 2]>,
                       picked_roster_slots: Option<&[usize; 3]>,
                       seen_foe: &[SeenFoeMon],
                       decisions: u32,
                       last_turn: u16| {
        let foe_token = foe_name
            .map(|n| ctx.pseudo.token(n))
            .unwrap_or_else(|| "p_unknown".to_string());
        if let (Some(side), Some(ps)) = (my_side, preview_sides) {
            let foe_side = 1 - side;
            record_opponent_observation(opponent_db, &foe_token, &ps[foe_side], seen_foe, outcome);
            if let Some(db_path) = ctx.opponent_db_path {
                let _ = save_opponent_db(opponent_db, db_path);
            }
        }
        if let Some(dir) = ctx.log_dir {
            let row = json!({
                "version": 2,
                "type": "match",
                "ts": utc_now_iso(),
                "match_id": match_id,
                "room": ctx.room_tag,
                "tier": ctx.canonical_tier,
                "side": my_side,
                "foe_token": foe_token,
                "team_id": team.id,
                "team_label": team.label,
                "own_team": normalize_set_nicknames(&team.sets),
                "picked_roster_slots": picked_roster_slots,
                "foe_roster": my_side.and_then(|s| preview_sides.map(|ps| &ps[1 - s])),
                "seen_foe": seen_foe,
                "outcome": outcome,
                "timed_out": timed_out,
                "turns": last_turn,
                "decisions": decisions,
                "decision_log": decision_log_rel,
                "provenance": provenance("nc2000-bot-castle", "blind", &ctx.ruleset_id),
            });
            let _ = append_jsonl(&dir.join("matches.jsonl"), &row);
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
                "foe_token": foe_token,
                "log_file": decision_log_rel,
            }),
        );
    };

    let poll_dur = Duration::from_millis(ctx.args.poll_ms.max(250));
    let mut res = http.get(ctx.room_url)?;

    loop {
        let page = classify_page(&res, ctx.room_url);
        if !matches!(page.kind, PageKind::Unknown) {
            unknown_streak = 0;
        }
        if let Some(ref rec) = page.recovered_from {
            ctx.log_anomaly(&match_id, "CONTINUATION_RECOVERED_PAGE", json!({ "from": rec }));
        }

        if entered_room
            && !entry_status_sent
            && matches!(
                page.kind,
                PageKind::WaitingEntry
                    | PageKind::RedirectPdinput { .. }
                    | PageKind::TeamPreviewCheck
                    | PageKind::TeamPreviewSelect
                    | PageKind::WaitingSelect
                    | PageKind::SelectDone
                    | PageKind::WaitingTurn
                    | PageKind::BattleInput
                    | PageKind::BattleChange
                    | PageKind::BattleBatonn
            )
        {
            report_entry(ctx, &mut entry_status_sent, "success", &format!("{:?}", page.kind));
        }

        match page.kind {
            PageKind::Finished { ref reason } => {
                if !entered_room && decisions == 0 && reason == "match_end_page" {
                    res = http.get(&format!("{}?ACTION=TITLE", ctx.room_url))?;
                    continue;
                }
                let mut result_html = page.html.clone();
                if let Ok(llog_res) = http.get(&format!("{}?ACTION=LLOG", ctx.room_url)) {
                    if !llog_res.html.is_empty() {
                        if let (Some(side), Some(ps)) = (my_side, preview_sides.as_ref()) {
                            let parsed_llog = parse_llog_html(&llog_res.html, ps);
                            update_seen_foe(
                                &mut seen_foe,
                                &parsed_llog,
                                1 - side,
                                None,
                                parsed_llog.turn,
                                false,
                            );
                            last_turn = last_turn.max(parsed_llog.turn);
                        }
                        result_html.push('\n');
                        result_html.push_str(&llog_res.html);
                    }
                }
                let outcome =
                    resolve_bot_outcome(&result_html, &ctx.args.name, foe_name.as_deref());
                ctx.log(&format!(
                    "Game #{} finished ({outcome}) after {decisions} decisions.",
                    game_idx + 1
                ));
                finish_game(
                    ctx,
                    &mut opponent_db,
                    &outcome,
                    false,
                    my_side,
                    foe_name.as_deref(),
                    preview_sides.as_ref(),
                    picked_roster_slots.as_ref(),
                    &seen_foe,
                    decisions,
                    last_turn,
                );
                if page.html.to_ascii_uppercase().contains("PS.CGI?ACTION=END") {
                    let _ = http.get(&format!("{}?ACTION=END", ctx.room_url));
                }
                return Ok(());
            }

            PageKind::RedirectOther { location } => {
                res = http.get(&location)?;
                continue;
            }

            PageKind::Error { error_text } => {
                if entered_room && !entry_status_sent {
                    report_entry(ctx, &mut entry_status_sent, "failed", "pbs_error");
                    ctx.log(&format!("PBS entry failed: {error_text}"));
                    finish_game(
                        ctx,
                        &mut opponent_db,
                        "ENTRY_FAILED",
                        false,
                        my_side,
                        foe_name.as_deref(),
                        preview_sides.as_ref(),
                        picked_roster_slots.as_ref(),
                        &seen_foe,
                        decisions,
                        last_turn,
                    );
                    return Ok(());
                }
                ctx.log(&format!("PBS ERROR page: {error_text}"));
                ctx.log_anomaly(&match_id, "PBS_ERROR_PAGE", json!({ "error_text": error_text }));
                std::thread::sleep(poll_dur);
                res = http.get(ctx.room_url)?;
                continue;
            }

            PageKind::Entory {
                p1_waiting,
                p1_name,
            } => {
                if entered_room && decisions > 0 {
                    let mut final_outcome = "END".to_string();
                    if let Ok(llog_res) = http.get(&format!("{}?ACTION=LLOG", ctx.room_url)) {
                        if !llog_res.html.is_empty() {
                            if let (Some(side), Some(ps)) = (my_side, preview_sides.as_ref()) {
                                let parsed_llog = parse_llog_html(&llog_res.html, ps);
                                update_seen_foe(
                                    &mut seen_foe,
                                    &parsed_llog,
                                    1 - side,
                                    None,
                                    parsed_llog.turn,
                                    false,
                                );
                                last_turn = last_turn.max(parsed_llog.turn);
                            }
                            final_outcome = resolve_bot_outcome(
                                &llog_res.html,
                                &ctx.args.name,
                                foe_name.as_deref(),
                            );
                        }
                    }
                    ctx.log(&format!(
                        "Game #{} finished (room reset to ENTORY, outcome={final_outcome}) after {decisions} decisions.",
                        game_idx + 1
                    ));
                    finish_game(
                        ctx,
                        &mut opponent_db,
                        &final_outcome,
                        false,
                        my_side,
                        foe_name.as_deref(),
                        preview_sides.as_ref(),
                        picked_roster_slots.as_ref(),
                        &seen_foe,
                        decisions,
                        last_turn,
                    );
                    return Ok(());
                }

                if p1_waiting {
                    if ctx.args.mode == "host" {
                        if ctx.args.events_stdout {
                            report_entry(ctx, &mut entry_status_sent, "failed", "room_busy");
                            ctx.log("PBS room is already occupied; entry rejected.");
                            finish_game(
                                ctx,
                                &mut opponent_db,
                                "ROOM_BUSY",
                                false,
                                None,
                                p1_name.as_deref(),
                                None,
                                None,
                                &[],
                                0,
                                0,
                            );
                            return Ok(());
                        }
                        ctx.log("P1 already in room; waiting (--mode host)...");
                        std::thread::sleep(poll_dur);
                        res = http.get(ctx.room_url)?;
                        continue;
                    }
                    foe_name = p1_name.or(foe_name);
                    if entered_room && decisions == 0 {
                        if entry_attempts >= 3 {
                            report_entry(ctx, &mut entry_status_sent, "failed", "entry_rejected");
                            ctx.log("PBS P2 entry was rejected repeatedly; aborting cleanly.");
                            finish_game(
                                ctx,
                                &mut opponent_db,
                                "ENTRY_FAILED",
                                false,
                                my_side,
                                foe_name.as_deref(),
                                None,
                                None,
                                &[],
                                0,
                                0,
                            );
                            return Ok(());
                        }
                        std::thread::sleep(poll_dur);
                    }
                    ctx.log("Joining waiting P1 as P2...");
                    my_side = Some(1);
                    entered_room = true;
                    entry_attempts += 1;
                    res = match http.post_form(
                        ctx.room_url,
                        &[
                            ("ACTION", "ENTORY"),
                            ("NAME", &ctx.args.name),
                            ("PASS", &ctx.args.pass),
                        ],
                        1,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            ctx.log_anomaly(
                                &match_id,
                                "POST_RESPONSE_ERROR_RECOVERING",
                                json!({ "action_type": "ENTORY_JOIN", "error": e }),
                            );
                            std::thread::sleep(poll_dur);
                            http.get(ctx.room_url)?
                        }
                    };
                    continue;
                } else {
                    if ctx.args.mode == "join" {
                        let start = *host_wait_started.get_or_insert_with(Instant::now);
                        if ctx.args.host_timeout_sec > 0
                            && start.elapsed() > Duration::from_secs(ctx.args.host_timeout_sec)
                        {
                            ctx.log("Join wait timeout reached.");
                            finish_game(
                                ctx,
                                &mut opponent_db,
                                "TIMEOUT",
                                true,
                                None,
                                None,
                                None,
                                None,
                                &[],
                                0,
                                0,
                            );
                            return Ok(());
                        }
                        std::thread::sleep(poll_dur);
                        res = http.get(ctx.room_url)?;
                        continue;
                    }
                    if entered_room && decisions == 0 {
                        if entry_attempts >= 3 {
                            report_entry(ctx, &mut entry_status_sent, "failed", "entry_rejected");
                            ctx.log("PBS host entry returned empty ENTORY repeatedly; aborting cleanly.");
                            finish_game(
                                ctx,
                                &mut opponent_db,
                                "ENTRY_FAILED",
                                false,
                                my_side,
                                None,
                                None,
                                None,
                                &[],
                                0,
                                0,
                            );
                            return Ok(());
                        }
                        std::thread::sleep(poll_dur);
                    }
                    ctx.log("Entering empty room as P1 (host)...");
                    my_side = Some(0);
                    entered_room = true;
                    entry_attempts += 1;
                    host_wait_started.get_or_insert_with(Instant::now);
                    let lturn_s = ctx.args.lturn.to_string();
                    let tlimit_s = ctx.args.tlimit.to_string();
                    res = match http.post_form(
                        ctx.room_url,
                        &[
                            ("ACTION", "ENTORY"),
                            ("NAME", &ctx.args.name),
                            ("PASS", &ctx.args.pass),
                            ("MSG", &ctx.args.msg),
                            ("L_TURN", &lturn_s),
                            ("TLIMIT", &tlimit_s),
                        ],
                        1,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            ctx.log_anomaly(
                                &match_id,
                                "POST_RESPONSE_ERROR_RECOVERING",
                                json!({ "action_type": "ENTORY_HOST", "error": e }),
                            );
                            std::thread::sleep(poll_dur);
                            http.get(ctx.room_url)?
                        }
                    };
                    continue;
                }
            }

            PageKind::WaitingEntry => {
                let start = *host_wait_started.get_or_insert_with(Instant::now);
                if ctx.args.host_timeout_sec > 0
                    && start.elapsed() > Duration::from_secs(ctx.args.host_timeout_sec)
                {
                    ctx.log(&format!(
                        "Host wait timeout ({}s) reached with no challenger.",
                        ctx.args.host_timeout_sec
                    ));
                    finish_game(
                        ctx,
                        &mut opponent_db,
                        "TIMEOUT",
                        true,
                        my_side,
                        None,
                        None,
                        None,
                        &[],
                        0,
                        0,
                    );
                    return Ok(());
                }
                std::thread::sleep(poll_dur);
                res = http.get(ctx.room_url)?;
                continue;
            }

            PageKind::RedirectPdinput { sim, .. } => {
                ctx.log("Registering 6-mon party via PDINPUT.cgi...");
                let sim_enc = encode_euc_jp_percent(&sim);
                let body = format!(
                    "ACTION=RE&CBAN=1&PD=&sim={sim_enc}&CH=on&submit=%B7%E8%C4%EA"
                );
                let pd_res = http.post_raw("http://psense.lib.net/_/PDINPUT.cgi", &body, 3)?;
                if !pd_res.location.is_empty() {
                    let next = Url::parse(ctx.room_url)
                        .ok()
                        .and_then(|b| b.join(&pd_res.location).ok())
                        .map(|u| u.to_string())
                        .unwrap_or(pd_res.location);
                    res = http.get(&next)?;
                } else {
                    res = http.get(ctx.room_url)?;
                }
                continue;
            }

            PageKind::TeamPreviewCheck => {
                let parsed = parse_team_preview_html(&page.html);
                let side = if parsed.p1_name == ctx.args.name && parsed.p2_name != ctx.args.name {
                    0
                } else if parsed.p2_name == ctx.args.name && parsed.p1_name != ctx.args.name {
                    1
                } else if let Some(s) = my_side {
                    s
                } else {
                    let own_ids: Vec<String> = team.sets.iter().map(|s| toid(&s.species)).collect();
                    let p1_ids: Vec<String> =
                        parsed.p1_mons.iter().map(|m| m.species_id.clone()).collect();
                    if p1_ids == own_ids { 0 } else { 1 }
                };
                my_side = Some(side);
                ctx.adopt_host_lturn_if_p2(side, &page.html);
                let foe_side = 1 - side;
                let detected_foe = if side == 0 {
                    parsed.p2_name.clone()
                } else {
                    parsed.p1_name.clone()
                };
                if !detected_foe.is_empty() {
                    foe_name = Some(detected_foe);
                }
                let foe_token = foe_name
                    .as_deref()
                    .map(|n| ctx.pseudo.token(n))
                    .unwrap_or_else(|| "p_unknown".to_string());

                let ps_arr = [parsed.p1_mons, parsed.p2_mons];
                seen_foe = ps_arr[foe_side]
                    .iter()
                    .map(SeenFoeMon::from_preview)
                    .collect();

                emit_event(
                    ctx.args.events_stdout,
                    &json!({
                        "event": "match_start",
                        "match_id": match_id,
                        "side": side,
                        "foe_token": foe_token,
                        "tier": ctx.canonical_tier,
                        "team_id": team.id,
                    }),
                );

                let spec = build_position_spec(
                    side,
                    0,
                    &ctx.ruleset_id,
                    &team.sets,
                    &ps_arr,
                    None,
                    None,
                    None,
                    None,
                    &seen_foe,
                    false,
                    false,
                );

                let t0 = Instant::now();
                let mut choice_str: Option<String> = None;
                let mut root_policy: Option<Value> = None;
                let mut belief_info: Option<Value> = None;
                let mut done_iters = 0u32;

                if !ctx.args.random {
                    let cfg = RmConfig {
                        c: ctx.search_c,
                        ..RmConfig::default()
                    };
                    let seed = ctx.next_decision_seed(game_idx, decisions + 1, side);
                    let mut agent = ProtocolAgent::new_with_ruleset(
                        ctx.dex,
                        side,
                        ctx.meta_pool.clone(),
                        cfg,
                        seed,
                        ctx.ruleset,
                    );
                    agent.set_own_team(team.sets.clone());
                    if let Some(p) = ctx.belief_prior {
                        agent.set_belief_prior(Arc::clone(p));
                    }
                    if let Some(p) = ctx.pick_prior {
                        agent.set_pick_prior(Arc::clone(p));
                    }
                    match agent.set_position(ctx.dex, &spec) {
                        Ok(()) => match agent.step(ctx.dex, ctx.preview_iters) {
                            Ok(n) => {
                                done_iters = n;
                                choice_str = agent.best(ctx.dex);
                                root_policy =
                                    serde_json::from_str(&agent.root_policy(ctx.dex)).ok();
                                belief_info = serde_json::from_str(&agent.belief_info()).ok();
                            }
                            Err(e) => {
                                ctx.log_anomaly(
                                    &match_id,
                                    "PREVIEW_STEP_ERROR",
                                    json!({ "error": e }),
                                );
                            }
                        },
                        Err(e) => {
                            ctx.log_anomaly(
                                &match_id,
                                "PREVIEW_SET_POSITION_ERROR",
                                json!({ "error": e }),
                            );
                        }
                    }
                }
                let think_ms = t0.elapsed().as_millis() as u64;

                let picked = parse_or_fallback_preview_pick(
                    choice_str.as_deref(),
                    &team.sets,
                    ctx.args.random,
                    ctx.rng,
                );
                picked_roster_slots = Some(picked);
                preview_sides = Some(ps_arr);
                decisions += 1;

                ctx.log(&format!(
                    "Preview pick: lead=#{} bench=#{},#{} (choice={:?}, {}ms, {} iters)",
                    picked[0] + 1,
                    picked[1] + 1,
                    picked[2] + 1,
                    choice_str,
                    think_ms,
                    done_iters
                ));

                if let Some(path) = &decision_log_path {
                    let row = json!({
                        "version": 2,
                        "type": "decision",
                        "ts": utc_now_iso(),
                        "match_id": match_id,
                        "decision": decisions,
                        "phase": "preview",
                        "turn": 0,
                        "side": side,
                        "foe_token": foe_token,
                        "tier": ctx.canonical_tier,
                        "iterations": done_iters,
                        "think_ms": think_ms,
                        "choice": choice_str,
                        "picked_roster_slots": picked,
                        "root_policy": root_policy,
                        "belief_info": belief_info,
                        "position_spec": spec,
                        "provenance": provenance("nc2000-bot-castle", "blind", &ctx.ruleset_id),
                    });
                    let _ = append_jsonl(path, &row);
                }

                let sente = (picked[0] + 1).to_string();
                let p1_key = format!("P{}", picked[1] + 1);
                let p2_key = format!("P{}", picked[2] + 1);
                res = match http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", "CHECK"),
                        ("SENTE", &sente),
                        (&p1_key, "1"),
                        (&p2_key, "1"),
                    ],
                    1,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        ctx.log_anomaly(
                            &match_id,
                            "POST_RESPONSE_ERROR_RECOVERING",
                            json!({ "action_type": "CHECK", "error": e }),
                        );
                        std::thread::sleep(poll_dur);
                        http.get(ctx.room_url)?
                    }
                };
                continue;
            }

            PageKind::TeamPreviewSelect => {
                let picked = picked_roster_slots.unwrap_or([0, 1, 2]);
                let sente = (picked[0] + 1).to_string();
                let p1_key = format!("P{}", picked[1] + 1);
                let p2_key = format!("P{}", picked[2] + 1);
                res = match http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", "SELECT"),
                        ("SENTE", &sente),
                        (&p1_key, "1"),
                        (&p2_key, "1"),
                    ],
                    1,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        ctx.log_anomaly(
                            &match_id,
                            "POST_RESPONSE_ERROR_RECOVERING",
                            json!({ "action_type": "SELECT", "error": e }),
                        );
                        std::thread::sleep(poll_dur);
                        http.get(ctx.room_url)?
                    }
                };
                continue;
            }

            PageKind::WaitingSelect | PageKind::WaitingTurn => {
                std::thread::sleep(poll_dur);
                res = http.get(ctx.room_url)?;
                continue;
            }

            PageKind::SelectDone => {
                res = http.get(ctx.room_url)?;
                continue;
            }

            PageKind::BattleInput | PageKind::BattleChange | PageKind::BattleBatonn => {
                entered_room = true;
                let is_baton = matches!(page.kind, PageKind::BattleBatonn);
                let is_force_switch = !matches!(page.kind, PageKind::BattleInput);
                let action_type = if is_baton {
                    "BATONN"
                } else if is_force_switch {
                    "CHANGE"
                } else {
                    "INPUT"
                };

                let bt = parse_battle_turn_html(&page.html);
                let opt_sig: String = bt
                    .options
                    .iter()
                    .map(|o| format!("{}={}", o.value, o.label))
                    .collect::<Vec<_>>()
                    .join("|");
                let submit_key = format!("{action_type}:{}:{opt_sig}", bt.now_val);
                if last_submitted_key.as_deref() == Some(submit_key.as_str()) {
                    // Guard against duplicate submission if Castle hasn't flipped the page yet,
                    // while still allowing a fresh same-turn CHANGE (e.g., Spikes KO) whose
                    // option list/HP has changed.
                    std::thread::sleep(poll_dur);
                    res = http.get(ctx.room_url)?;
                    continue;
                }
                if let Some((retry_key, retry_val)) = pending_post_retry.take() {
                    if retry_key == submit_key {
                        last_submitted_key = Some(submit_key);
                        res = match http.post_form(
                            ctx.room_url,
                            &[
                                ("ACTION", action_type),
                                ("MOVE", &retry_val),
                                ("NOW", &bt.now_val),
                            ],
                            1,
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                ctx.log_anomaly(
                                    &match_id,
                                    "POST_RETRY_ERROR_RECOVERING",
                                    json!({
                                        "action_type": action_type,
                                        "submitted_value": retry_val,
                                        "error": e,
                                    }),
                                );
                                std::thread::sleep(poll_dur);
                                http.get(ctx.room_url)?
                            }
                        };
                        continue;
                    }
                }

                let raw_now: u16 = bt.now_val.parse().unwrap_or(0);
                let turn_num = raw_now.saturating_add(1);
                last_turn = last_turn.max(turn_num);

                // Fetch companion PDAT + LLOG
                let pdat_res = http.get(&format!("{}?ACTION=PDAT", ctx.room_url)).ok();
                let llog_res = http.get(&format!("{}?ACTION=LLOG", ctx.room_url)).ok();
                let parsed_pdat = pdat_res.as_ref().map(|r| parse_pdat_html(&r.html));

                let side = my_side.unwrap_or(0);
                let foe_side = 1 - side;
                let picked = picked_roster_slots.unwrap_or([0, 1, 2]);
                let foe_token = foe_name
                    .as_deref()
                    .map(|n| ctx.pseudo.token(n))
                    .unwrap_or_else(|| "p_unknown".to_string());

                let mut parsed_llog = preview_sides.as_ref().map(|ps| {
                    let html_str = llog_res.as_ref().map(|r| r.html.as_str()).unwrap_or("");
                    let mut st = parse_llog_html(html_str, ps);
                    if !is_force_switch {
                        advance_llog_to_turn(&mut st, turn_num);
                    }
                    st
                });

                if let Some(ref llog_st) = parsed_llog {
                    update_seen_foe(
                        &mut seen_foe,
                        llog_st,
                        foe_side,
                        Some(&bt),
                        turn_num,
                        is_force_switch,
                    );
                }

                let t0 = Instant::now();
                let mut best_choice: Option<String> = None;
                let mut root_policy: Option<Value> = None;
                let mut belief_info: Option<Value> = None;
                let mut done_iters = 0u32;
                let mut spec_opt = None;

                if let Some(ps_arr) = preview_sides.as_ref() {
                    let spec = build_position_spec(
                        side,
                        turn_num,
                        &ctx.ruleset_id,
                        &team.sets,
                        ps_arr,
                        Some(&picked),
                        Some(&bt),
                        parsed_pdat.as_ref(),
                        parsed_llog.as_ref(),
                        &seen_foe,
                        is_force_switch,
                        is_baton,
                    );

                    // Skip search if there is only 1 playable option (including forced `Value="A"` auto-move)
                    let playable_count = bt
                        .options
                        .iter()
                        .filter(|o| match o.kind {
                            OptionKind::Move => o.pp.map(|p| p > 0).unwrap_or(true),
                            OptionKind::Switch => o.hp.map(|h| h > 0).unwrap_or(true),
                            OptionKind::Auto | OptionKind::Other => true,
                        })
                        .count();

                    if !ctx.args.random && playable_count > 1 {
                        let cfg = RmConfig {
                            c: ctx.search_c,
                            ..RmConfig::default()
                        };
                        let seed = ctx.next_decision_seed(game_idx, decisions + 1, side);
                        let mut agent = ProtocolAgent::new_with_ruleset(
                            ctx.dex,
                            side,
                            ctx.meta_pool.clone(),
                            cfg,
                            seed,
                            ctx.ruleset,
                        );
                        agent.set_own_team(team.sets.clone());
                        if let Some(p) = ctx.belief_prior {
                            agent.set_belief_prior(Arc::clone(p));
                        }
                        if let Some(p) = ctx.pick_prior {
                            agent.set_pick_prior(Arc::clone(p));
                        }
                        match agent.set_position(ctx.dex, &spec) {
                            Ok(()) => {
                                let step_res = if ctx.adaptive_battle {
                                    agent.step_adaptive_battle(ctx.dex, ctx.battle_iters)
                                } else {
                                    agent.step(ctx.dex, ctx.battle_iters)
                                };
                                match step_res {
                                    Ok(n) => {
                                        done_iters = n;
                                        best_choice = agent.best(ctx.dex);
                                        root_policy =
                                            serde_json::from_str(&agent.root_policy(ctx.dex)).ok();
                                        belief_info =
                                            serde_json::from_str(&agent.belief_info()).ok();
                                    }
                                    Err(e) => {
                                        ctx.log_anomaly(
                                            &match_id,
                                            "BATTLE_STEP_ERROR",
                                            json!({ "turn": turn_num, "error": e }),
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                // Continuation-on-error: record redacted diagnostic and continue with current-form legal fallback
                                let redacted = ctx.pseudo.redact_text(
                                    &page.html,
                                    &[
                                        ctx.args.name.as_str(),
                                        foe_name.as_deref().unwrap_or(""),
                                    ],
                                );
                                ctx.log_anomaly(
                                    &match_id,
                                    "SET_POSITION_FALLBACK",
                                    json!({
                                        "turn": turn_num,
                                        "action_type": action_type,
                                        "error": e,
                                        "redacted_html_len": redacted.len(),
                                    }),
                                );
                            }
                        }
                    }
                    spec_opt = Some(spec);
                }

                let resolved = if let Some(ref spec) = spec_opt {
                    resolve_legal_pbs_option(
                        best_choice.as_deref(),
                        root_policy.as_ref(),
                        spec,
                        &picked,
                        &bt.options,
                        &team.sets,
                        ctx.args.random,
                        ctx.rng,
                    )
                } else {
                    let first = bt
                        .options
                        .first()
                        .map(|o| o.value.clone())
                        .unwrap_or_else(|| "W1".to_string());
                    observe::ResolvedOption {
                        value: first,
                        mapping_path: "no-preview-fallback".to_string(),
                        matched_action: None,
                    }
                };

                let think_ms = t0.elapsed().as_millis() as u64;
                decisions += 1;

                if !ctx.args.no_human_delay && think_ms < 400 {
                    std::thread::sleep(Duration::from_millis(400 - think_ms));
                }

                ctx.log(&format!(
                    "T{turn_num} {action_type}: move={} path={} best={:?} ({}ms, {} iters)",
                    resolved.value, resolved.mapping_path, best_choice, think_ms, done_iters
                ));

                if let Some(path) = &decision_log_path {
                    let row = json!({
                        "version": 2,
                        "type": "decision",
                        "ts": utc_now_iso(),
                        "match_id": match_id,
                        "decision": decisions,
                        "phase": action_type,
                        "turn": turn_num,
                        "now_val": bt.now_val,
                        "side": side,
                        "foe_token": foe_token,
                        "tier": ctx.canonical_tier,
                        "iterations": done_iters,
                        "think_ms": think_ms,
                        "best_choice": best_choice,
                        "submitted_value": resolved.value,
                        "mapping_path": resolved.mapping_path,
                        "matched_action": resolved.matched_action,
                        "options": bt.options,
                        "root_policy": root_policy,
                        "belief_info": belief_info,
                        "position_spec": spec_opt,
                        "pdat_foe_remaining": parsed_pdat.as_ref().and_then(|p| p.foe_remaining),
                        "llog_unrecognized": parsed_llog.as_ref().map(|l| l.unrecognized_count).unwrap_or(0),
                        "provenance": provenance("nc2000-bot-castle", "blind", &ctx.ruleset_id),
                    });
                    let _ = append_jsonl(path, &row);
                }

                let _ = parsed_llog.take();
                res = match http.post_form(
                    ctx.room_url,
                    &[
                        ("ACTION", action_type),
                        ("MOVE", &resolved.value),
                        ("NOW", &bt.now_val),
                    ],
                    1,
                ) {
                    Ok(r) => {
                        last_submitted_key = Some(submit_key);
                        pending_post_retry = None;
                        r
                    }
                    Err(e) => {
                        ctx.log_anomaly(
                            &match_id,
                            "POST_RESPONSE_ERROR_RECOVERING",
                            json!({
                                "turn": turn_num,
                                "action_type": action_type,
                                "submitted_value": resolved.value,
                                "error": e,
                            }),
                        );
                        ctx.log(&format!(
                            "POST {action_type} response error ({e}); re-fetching room state via GET."
                        ));
                        // Cache the exact submitted value for at most 1 retry if re-GET proves the
                        // server still serves the exact same actionable form (never re-search).
                        pending_post_retry = Some((submit_key, resolved.value.clone()));
                        std::thread::sleep(poll_dur);
                        http.get(ctx.room_url)?
                    }
                };
                continue;
            }

            PageKind::Unknown => {
                unknown_streak += 1;
                ctx.log_anomaly(
                    &match_id,
                    "UNKNOWN_PAGE",
                    json!({ "streak": unknown_streak, "status_code": res.status_code }),
                );
                if unknown_streak >= 10 {
                    ctx.log("Too many consecutive unknown pages; aborting game cleanly.");
                    finish_game(
                        ctx,
                        &mut opponent_db,
                        "UNKNOWN_ABORT",
                        false,
                        my_side,
                        foe_name.as_deref(),
                        preview_sides.as_ref(),
                        picked_roster_slots.as_ref(),
                        &seen_foe,
                        decisions,
                        last_turn,
                    );
                    return Ok(());
                }
                std::thread::sleep(poll_dur);
                res = http.get(ctx.room_url)?;
                continue;
            }
        }
    }
}

#[cfg(test)]
mod forced_switch_tests;
