//! Zero-imagination deductive human meta-knowledge extractor.
//!
//! Parses human matches from:
//! - Operator host logs (`hm0615g/nc2000-logs`: `appliance/castle/`, `castle/`, `ps/`)
//! - Refuge (避難所) Google Sheet JSONL (`tools/fetch-refuge-logs.py --out-jsonl ...`)
//!
//! Uses ONLY the single authoritative observation core (`castle_wire::decode_llog` +
//! `nc2000_bot::ProtocolTracker::observe_protocol_lines` + `Observer::merge_prior_match`)
//! so ZERO moves, items, spreads, or unseen mons are ever fabricated.
//!
//! Separates Knowledge from Belief:
//! - Emits independent player/session counts (`sessions`) instead of raw rematch counts.
//! - Emits single-match verified 4-move sets (`verified_sets`) and single-match novel
//!   2–3 move co-occurrences (`observed_cooccurrences`, zero padded moves) for Tier-3
//!   generalization across unseen 6-mon shells.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use castle_wire::{decode_llog, decode_preview, norm_trainer_compare, LlogOptions, Vocab};
use nc2000_bot::preview::load_meta_pool;
use nc2000_bot::{Belief, Observer, ProtocolTracker};
use nc2000_bot_cli::assets::load_dex;
use nc2000_engine::dex::{toid, Dex, MoveId};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Gender;
use serde::Serialize;
use serde_json::Value;

#[derive(Clone)]
struct MatchObs {
    source: String,
    match_id: String,
    ts: String,
    foe_key: String,
    session_unit: String,
    rematch: bool,
    bot_outcome: String,
    obs: Observer,
}

#[derive(Clone)]
struct Cluster {
    sources: BTreeSet<String>,
    match_ids: Vec<String>,
    first_ts: String,
    last_ts: String,
    foe_keys: BTreeSet<String>,
    session_units: BTreeSet<String>,
    games: usize,
    bot_wins: usize,
    bot_losses: usize,
    obs: Observer,
    ordered_sig: Vec<(String, u8, String, bool)>,
}

#[derive(Serialize)]
struct OutputArtifact {
    format: &'static str,
    version: u32,
    note: &'static str,
    stats: ExtractStats,
    observed_teams: Vec<ObservedTeamJson>,
    verified_sets: Vec<VerifiedSetJson>,
    observed_cooccurrences: Vec<ObservedCooccurrenceJson>,
}

#[derive(Serialize)]
struct ExtractStats {
    castle_appliance_parsed: usize,
    castle_legacy_parsed: usize,
    ps_parsed: usize,
    refuge_parsed: usize,
    total_matches_parsed: usize,
    raw_clusters: usize,
    subsumed_by_bp3: usize,
    empty_evidence_dropped: usize,
    observed_teams_emitted: usize,
    observed_off_pool_teams: usize,
    observed_in_pool_variants: usize,
    verified_sets_emitted: usize,
    verified_sets_novel_to_bp3: usize,
    cooccurrences_emitted: usize,
}

#[derive(Serialize)]
struct ObservedTeamJson {
    id: String,
    games: usize,
    sessions: usize,
    bot_wins: usize,
    bot_losses: usize,
    sources: Vec<String>,
    matches_pool_shell: bool,
    contradicts_pool: bool,
    pool_shell_ids: Vec<String>,
    first_ts: String,
    last_ts: String,
    mons: Vec<ObservedMonJson>,
}

#[derive(Serialize)]
struct ObservedMonJson {
    species: String,
    level: u8,
    gender: String,
    has_item: bool,
    revealed_moves: Vec<String>,
    item: Option<String>,
    excluded_items: u16,
    hp_type_mask: u16,
    observed_maxhp: Option<i32>,
}

#[derive(Serialize)]
struct VerifiedSetJson {
    species: String,
    level: u8,
    gender: String,
    has_item: bool,
    moves: Vec<String>,
    item: Option<String>,
    hp_type_mask: u16,
    observed_maxhp: Option<i32>,
    games: usize,
    sessions: usize,
    clusters: usize,
    sources: Vec<String>,
    novel_to_bp3: bool,
}

#[derive(Serialize)]
struct ObservedCooccurrenceJson {
    species: String,
    level: u8,
    gender: String,
    has_item: bool,
    moves: Vec<String>,
    item: Option<String>,
    hp_type_mask: u16,
    observed_maxhp: Option<i32>,
    games: usize,
    sessions: usize,
    sources: Vec<String>,
}

fn gender_str(g: Gender) -> String {
    match g {
        Gender::M => "M".to_string(),
        Gender::F => "F".to_string(),
        Gender::N => String::new(),
    }
}

/// Extract a coarse independent session key so one player grinding 30 rematches
/// counts as 1 session rather than 30 independent players:
/// - Castle / PS: `(source, normalized_foe_key)`
/// - Refuge (anonymous): `(source, calendar_date)`
fn compute_session_unit(source: &str, foe_key: &str, ts: &str, match_id: &str) -> String {
    if !foe_key.is_empty() {
        return format!("{source}:foe:{foe_key}");
    }
    let date_part = ts
        .split(['T', ' '])
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(d) = date_part {
        format!("{source}:day:{d}")
    } else {
        format!("{source}:match:{match_id}")
    }
}

fn ordered_sig(dex: &Dex, obs: &Observer) -> Vec<(String, u8, String, bool)> {
    obs.mons()
        .iter()
        .map(|m| {
            (
                dex.species.key(m.species).to_string(),
                m.level,
                gender_str(m.gender),
                m.preview_has_item,
            )
        })
        .collect()
}

fn canonical_move_key(dex: &Dex, m: MoveId) -> String {
    let k = dex.moves.key(m);
    if k.starts_with("hiddenpower") {
        "hiddenpower".to_string()
    } else {
        k.to_string()
    }
}

/// Deduplicate a mon's revealed moves by canonical base move (collapsing generic
/// `"hiddenpower"` + typed `"hiddenpower<ty>"` into ONE slot, preferring the
/// typed move when present).
fn dedup_revealed_moves(dex: &Dex, moves: &[MoveId]) -> Vec<String> {
    let mut by_base: BTreeMap<String, String> = BTreeMap::new();
    for &mid in moves {
        let key = dex.moves.key(mid).to_string();
        let base = if key.starts_with("hiddenpower") {
            "hiddenpower".to_string()
        } else {
            key.clone()
        };
        match by_base.get(&base) {
            Some(existing) if existing != "hiddenpower" => {}
            _ => {
                by_base.insert(base, key);
            }
        }
    }
    let mut out: Vec<String> = by_base.into_values().collect();
    out.sort();
    out
}

fn canonical_move_set(moves: &[String]) -> BTreeSet<String> {
    moves
        .iter()
        .map(|m| {
            if m.starts_with("hiddenpower") {
                "hiddenpower".to_string()
            } else {
                m.clone()
            }
        })
        .collect()
}

/// Zero-Frankenstein guard before merging two observations with the exact same
/// ordered 6-mon shell:
/// 1. `Observer::merge_prior_match` must succeed (no >4 moves, no item/HP/excluded_item conflicts).
/// 2. On EVERY slot where BOTH observations already have >= 1 revealed move, they MUST
///    share at least one canonical move (prevents 2+2, 3+1, 1+2 Frankenstein hybrids).
/// 3. Across the whole team, at least one slot must corroborate a shared move or shared
///    revealed item (when both observations carry set evidence).
fn safe_to_merge(dex: &Dex, a: &Observer, b: &Observer) -> Option<Observer> {
    let merged = a.merge_prior_match(dex, b)?;
    if a.mons().len() != b.mons().len() {
        return None;
    }
    let mut corroborated = false;
    for (ma, mb) in a.mons().iter().zip(b.mons().iter()) {
        let sa: BTreeSet<String> = ma
            .revealed_moves
            .iter()
            .map(|&m| canonical_move_key(dex, m))
            .collect();
        let sb: BTreeSet<String> = mb
            .revealed_moves
            .iter()
            .map(|&m| canonical_move_key(dex, m))
            .collect();
        let shared_moves = sa.intersection(&sb).count();
        if !sa.is_empty() && !sb.is_empty() && shared_moves == 0 {
            return None;
        }
        if shared_moves >= 1 {
            corroborated = true;
        }
        if let (Some(Some(ia)), Some(Some(ib))) = (ma.item.original, mb.item.original) {
            if ia == ib {
                corroborated = true;
            }
        }
    }
    if !corroborated && a.has_set_evidence() && b.has_set_evidence() {
        return None;
    }
    Some(merged)
}

fn update_ts_bounds(first: &mut String, last: &mut String, ts: &str) {
    if ts.is_empty() {
        return;
    }
    if first.is_empty() || ts < first.as_str() {
        *first = ts.to_string();
    }
    if last.is_empty() || ts > last.as_str() {
        *last = ts.to_string();
    }
}

fn parse_appliance_castle(dex: &Dex, logs_root: &Path) -> Vec<MatchObs> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let root = logs_root.join("appliance/castle");
    let matches_path = root.join("matches.jsonl");
    let Ok(raw) = fs::read_to_string(&matches_path) else {
        return out;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let match_id = v
            .get("match_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if !match_id.is_empty() && !seen_ids.insert(match_id.clone()) {
            continue;
        }
        let ts = v.get("ts").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let foe_raw = v.get("foe").and_then(|x| x.as_str()).unwrap_or("");
        let foe_key = norm_trainer_compare(foe_raw);
        let outcome = v
            .get("outcome")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let side = match v.get("side").and_then(|x| x.as_u64()) {
            Some(s) if s <= 1 => s as usize,
            _ => continue,
        };
        let ruleset = match v.get("ruleset").and_then(|x| x.as_str()) {
            Some("gen2stadium2nc2000") => Ruleset::PsStadium2,
            _ => Ruleset::castle_free(),
        };
        let llog_rel = v
            .get("llog_file")
            .and_then(|x| x.as_str())
            .map(|s| root.join(s))
            .unwrap_or_else(|| root.join("llog").join(format!("{match_id}.html")));
        let Ok(html) = fs::read_to_string(&llog_rel) else {
            continue;
        };
        let Ok(preview) = decode_preview(&html, Vocab::shared()) else {
            continue;
        };
        if !foe_key.is_empty() {
            let opp_in_llog = if side == 0 {
                &preview.p2_name
            } else {
                &preview.p1_name
            };
            if norm_trainer_compare(opp_in_llog) != foe_key {
                continue;
            }
        }
        let Ok(llog) = decode_llog(&html, Some(&preview), &LlogOptions::default(), Vocab::shared())
        else {
            continue;
        };
        let Some(obs) = ProtocolTracker::observe_protocol_lines(dex, side, ruleset, &llog.lines)
        else {
            continue;
        };
        if obs.mons().len() != 6 {
            continue;
        }
        let session_unit = compute_session_unit("castle", &foe_key, &ts, &match_id);
        out.push(MatchObs {
            source: "castle".to_string(),
            match_id,
            ts,
            foe_key,
            session_unit,
            rematch: false,
            bot_outcome: outcome,
            obs,
        });
    }
    out
}

fn parse_legacy_castle(dex: &Dex, logs_root: &Path) -> Vec<MatchObs> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let root = logs_root.join("castle");
    let matches_path = root.join("matches.jsonl");
    let Ok(raw) = fs::read_to_string(&matches_path) else {
        return out;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let match_id = v
            .get("match_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if !match_id.is_empty() && !seen_ids.insert(match_id.clone()) {
            continue;
        }
        let ts = v.get("ts").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let foe_key = v
            .get("foe_token")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let dec_path = root.join("decisions").join(format!("{match_id}.jsonl"));
        let Ok(dec_raw) = fs::read_to_string(&dec_path) else {
            continue;
        };
        let last_spec = dec_raw
            .lines()
            .rev()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find_map(|d| d.get("position_spec").cloned());
        let Some(spec_val) = last_spec else {
            continue;
        };
        let Ok(spec) = serde_json::from_value::<nc2000_bot::position::PositionSpec>(spec_val) else {
            continue;
        };
        let Ok(obs) = Observer::from_position_with_ruleset(dex, &spec, Ruleset::castle_free())
        else {
            continue;
        };
        if obs.mons().len() != 6 {
            continue;
        }
        let session_unit = compute_session_unit("castle-legacy", &foe_key, &ts, &match_id);
        out.push(MatchObs {
            source: "castle-legacy".to_string(),
            match_id,
            ts,
            foe_key,
            session_unit,
            rematch: false,
            bot_outcome: v
                .get("outcome")
                .or_else(|| v.get("result"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            obs,
        });
    }
    out
}

fn parse_ps_logs(dex: &Dex, logs_root: &Path) -> Vec<MatchObs> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let root = logs_root.join("ps");
    let matches_path = root.join("matches.jsonl");
    let Ok(raw) = fs::read_to_string(&matches_path) else {
        return out;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let match_id = v
            .get("match_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if !match_id.is_empty() && !seen_ids.insert(match_id.clone()) {
            continue;
        }
        let ts = v.get("ts").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let foe_key = v
            .get("foe_token")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let side = match v.get("side").and_then(|x| x.as_u64()) {
            Some(s) if s <= 1 => s as usize,
            _ => continue,
        };
        let dec_path = root.join("decisions").join(format!("{match_id}.jsonl"));
        let Ok(dec_raw) = fs::read_to_string(&dec_path) else {
            continue;
        };
        let mut lines: Vec<String> = Vec::new();
        for dl in dec_raw.lines() {
            let Ok(d) = serde_json::from_str::<Value>(dl) else {
                continue;
            };
            if let Some(arr) = d.get("protocol_delta").and_then(|x| x.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        lines.push(s.to_string());
                    }
                }
            }
        }
        let Some(obs) =
            ProtocolTracker::observe_protocol_lines(dex, side, Ruleset::PsStadium2, &lines)
        else {
            continue;
        };
        if obs.mons().len() != 6 {
            continue;
        }
        let res = v.get("result").and_then(|x| x.as_str()).unwrap_or("");
        let outcome = match res {
            "W" => "WIN",
            "L" => "LOSE",
            other => other,
        }
        .to_string();
        let session_unit = compute_session_unit("ps", &foe_key, &ts, &match_id);
        out.push(MatchObs {
            source: "ps".to_string(),
            match_id,
            ts,
            foe_key,
            session_unit,
            rematch: false,
            bot_outcome: outcome,
            obs,
        });
    }
    out
}

fn parse_refuge_jsonl(dex: &Dex, path: &Path) -> Result<Vec<MatchObs>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let log_text = v.get("log").and_then(|x| x.as_str()).unwrap_or("");
        let lines: Vec<String> = log_text
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .map(|l| l.to_string())
            .collect();
        let Some(obs) =
            ProtocolTracker::observe_protocol_lines(dex, 0, Ruleset::castle_free(), &lines)
        else {
            continue;
        };
        if obs.mons().len() != 6 {
            continue;
        }
        let winner = v.get("winner").and_then(|x| x.as_str()).unwrap_or("");
        let outcome = match winner {
            "BOT" => "WIN",
            "PLAYER" => "LOSE",
            other => other,
        }
        .to_string();
        let match_id = format!("refuge-{idx:04}");
        let ts = v
            .get("timestamp")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let session_unit = compute_session_unit("refuge", "", &ts, &match_id);
        out.push(MatchObs {
            source: "refuge".to_string(),
            match_id,
            ts,
            foe_key: String::new(),
            session_unit,
            rematch: v.get("rematch").and_then(|x| x.as_bool()).unwrap_or(false),
            bot_outcome: outcome,
            obs,
        });
    }
    Ok(out)
}

fn update_cluster_outcome(c: &mut Cluster, outcome: &str) {
    c.games += 1;
    if outcome == "WIN" {
        c.bot_wins += 1;
    } else if outcome == "LOSE" {
        c.bot_losses += 1;
    }
}

fn new_cluster(dex: &Dex, m: &MatchObs) -> Cluster {
    let mut sources = BTreeSet::new();
    sources.insert(m.source.clone());
    let mut foe_keys = BTreeSet::new();
    if !m.foe_key.is_empty() {
        foe_keys.insert(m.foe_key.clone());
    }
    let mut session_units = BTreeSet::new();
    session_units.insert(m.session_unit.clone());
    let mut c = Cluster {
        sources,
        match_ids: vec![m.match_id.clone()],
        first_ts: m.ts.clone(),
        last_ts: m.ts.clone(),
        foe_keys,
        session_units,
        games: 0,
        bot_wins: 0,
        bot_losses: 0,
        obs: m.obs.clone(),
        ordered_sig: ordered_sig(dex, &m.obs),
    };
    update_cluster_outcome(&mut c, &m.bot_outcome);
    c
}

fn merge_into_cluster(c: &mut Cluster, merged_obs: Observer, other: &Cluster) {
    c.obs = merged_obs;
    c.sources.extend(other.sources.iter().cloned());
    c.match_ids.extend(other.match_ids.iter().cloned());
    c.foe_keys.extend(other.foe_keys.iter().cloned());
    c.session_units.extend(other.session_units.iter().cloned());
    update_ts_bounds(&mut c.first_ts, &mut c.last_ts, &other.first_ts);
    update_ts_bounds(&mut c.first_ts, &mut c.last_ts, &other.last_ts);
    c.games += other.games;
    c.bot_wins += other.bot_wins;
    c.bot_losses += other.bot_losses;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut logs_dir: Option<PathBuf> = None;
    let mut refuge_jsonl: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--logs-dir" => {
                i += 1;
                logs_dir = args.get(i).map(PathBuf::from);
            }
            "--refuge-jsonl" => {
                i += 1;
                refuge_jsonl = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(ref d) = logs_dir {
        if !d.is_dir() {
            eprintln!("logs-dir does not exist or is not a directory: {}", d.display());
            std::process::exit(1);
        }
    }
    if let Some(ref p) = refuge_jsonl {
        if !p.is_file() {
            eprintln!("refuge-jsonl does not exist or is not a file: {}", p.display());
            std::process::exit(1);
        }
    }

    let dex = load_dex();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bp_path = repo_root.join("data/belief-pool-v3/belief-pool.json");
    let bp_pool = load_meta_pool(&bp_path);

    let mut bp3_sets_by_sp: BTreeMap<String, Vec<BTreeSet<String>>> = BTreeMap::new();
    let mut bp3_shell_ids: BTreeMap<Vec<(String, u8)>, Vec<String>> = BTreeMap::new();
    for t in &bp_pool.teams {
        let mut shell: Vec<(String, u8)> = t
            .sets
            .iter()
            .map(|s| (toid(&s.species), s.level))
            .collect();
        shell.sort();
        bp3_shell_ids.entry(shell).or_default().push(t.id.clone());
        for s in &t.sets {
            let sp = toid(&s.species);
            let mvs: BTreeSet<String> = s
                .moves
                .iter()
                .map(|m| {
                    let k = toid(m);
                    if k.starts_with("hiddenpower") {
                        "hiddenpower".to_string()
                    } else {
                        k
                    }
                })
                .collect();
            bp3_sets_by_sp.entry(sp).or_default().push(mvs);
        }
    }

    let castle_app = logs_dir
        .as_deref()
        .map(|d| parse_appliance_castle(&dex, d))
        .unwrap_or_default();
    let castle_leg = logs_dir
        .as_deref()
        .map(|d| parse_legacy_castle(&dex, d))
        .unwrap_or_default();
    let ps_matches = logs_dir
        .as_deref()
        .map(|d| parse_ps_logs(&dex, d))
        .unwrap_or_default();
    let refuge_matches = match refuge_jsonl.as_deref() {
        Some(p) => match parse_refuge_jsonl(&dex, p) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        None => Vec::new(),
    };

    // Harvest single-match verified 4-move sets AND single-match 2–3 move co-occurrences
    // strictly from individual matches (zero cross-game move synthesis).
    type MonMoveKey = (
        String,
        u8,
        String,
        bool,
        Vec<String>,
        Option<String>,
        u16,
        Option<i32>,
    );
    let mut vset_agg: BTreeMap<
        MonMoveKey,
        (usize, BTreeSet<String>, BTreeSet<String>, BTreeSet<String>),
    > = BTreeMap::new();
    let mut cooc_agg: BTreeMap<MonMoveKey, (usize, BTreeSet<String>, BTreeSet<String>)> =
        BTreeMap::new();

    for m in castle_app
        .iter()
        .chain(castle_leg.iter())
        .chain(ps_matches.iter())
        .chain(refuge_matches.iter())
    {
        for mo in m.obs.mons() {
            let mvs = dedup_revealed_moves(&dex, &mo.revealed_moves);
            let sp = dex.species.key(mo.species).to_string();
            let item = match mo.item.original {
                Some(Some(iid)) => Some(dex.items.key(iid).to_string()),
                _ => None,
            };
            let key: MonMoveKey = (
                sp,
                mo.level,
                gender_str(mo.gender),
                mo.preview_has_item,
                mvs.clone(),
                item,
                mo.hp_type_mask,
                mo.observed_maxhp,
            );
            if mvs.len() == 4 {
                let ent = vset_agg.entry(key).or_insert_with(|| {
                    (0, BTreeSet::new(), BTreeSet::new(), BTreeSet::new())
                });
                ent.0 += 1;
                ent.1.insert(m.session_unit.clone());
                ent.2.insert(m.match_id.clone());
                ent.3.insert(m.source.clone());
            } else if mvs.len() == 2 || mvs.len() == 3 {
                let ent = cooc_agg
                    .entry(key)
                    .or_insert_with(|| (0, BTreeSet::new(), BTreeSet::new()));
                ent.0 += 1;
                ent.1.insert(m.session_unit.clone());
                ent.2.insert(m.source.clone());
            }
        }
    }

    // Build known 4-move superset index (bp3 + single-match verified_sets) so
    // observed_cooccurrences emits ONLY strictly novel 2–3 move combinations.
    let mut covered_4m_by_sp = bp3_sets_by_sp.clone();
    for (sp, _, _, _, mvs, _, _, _) in vset_agg.keys() {
        covered_4m_by_sp
            .entry(sp.clone())
            .or_default()
            .push(canonical_move_set(mvs));
    }

    // Stage 1A: Refuge clustering with strict Zero-Frankenstein guard
    let mut merged_refuge: Vec<Cluster> = Vec::new();
    for m in &refuge_matches {
        let sig = ordered_sig(&dex, &m.obs);
        let mut absorbed = false;
        for existing in merged_refuge.iter_mut().rev() {
            if existing.ordered_sig == sig {
                if let Some(merged) = safe_to_merge(&dex, &existing.obs, &m.obs) {
                    existing.obs = merged;
                    existing.match_ids.push(m.match_id.clone());
                    existing.session_units.insert(m.session_unit.clone());
                    update_ts_bounds(&mut existing.first_ts, &mut existing.last_ts, &m.ts);
                    update_cluster_outcome(existing, &m.bot_outcome);
                    absorbed = true;
                    break;
                }
            }
        }
        if !absorbed {
            merged_refuge.push(new_cluster(&dex, m));
        }
    }

    // Stage 1B: Castle & PS matches grouped by (foe_key, ordered_sig) with strict Zero-Frankenstein guard
    let mut castle_clusters: Vec<Cluster> = Vec::new();
    for m in castle_app
        .iter()
        .chain(castle_leg.iter())
        .chain(ps_matches.iter())
    {
        let sig = ordered_sig(&dex, &m.obs);
        let mut absorbed = false;
        for existing in castle_clusters.iter_mut().rev() {
            if existing.ordered_sig == sig
                && !m.foe_key.is_empty()
                && existing.foe_keys.contains(&m.foe_key)
            {
                if let Some(merged) = safe_to_merge(&dex, &existing.obs, &m.obs) {
                    existing.obs = merged;
                    existing.sources.insert(m.source.clone());
                    existing.match_ids.push(m.match_id.clone());
                    existing.session_units.insert(m.session_unit.clone());
                    update_ts_bounds(&mut existing.first_ts, &mut existing.last_ts, &m.ts);
                    update_cluster_outcome(existing, &m.bot_outcome);
                    absorbed = true;
                    break;
                }
            }
        }
        if !absorbed {
            castle_clusters.push(new_cluster(&dex, m));
        }
    }

    // Stage 2: Combine Castle/PS + Refuge clusters
    let mut all_clusters: Vec<Cluster> = castle_clusters;
    for rc in merged_refuge {
        let mut absorbed = false;
        for existing in &mut all_clusters {
            if existing.ordered_sig == rc.ordered_sig {
                if let Some(merged) = safe_to_merge(&dex, &existing.obs, &rc.obs) {
                    merge_into_cluster(existing, merged, &rc);
                    absorbed = true;
                    break;
                }
            }
        }
        if !absorbed {
            all_clusters.push(rc);
        }
    }

    all_clusters.sort_by(|a, b| {
        b.session_units
            .len()
            .cmp(&a.session_units.len())
            .then_with(|| b.games.cmp(&a.games))
            .then_with(|| a.ordered_sig.cmp(&b.ordered_sig))
    });

    let raw_clusters = all_clusters.len();
    let mut subsumed_by_bp3 = 0usize;
    let mut empty_evidence_dropped = 0usize;
    let mut observed_teams: Vec<ObservedTeamJson> = Vec::new();
    let mut observed_off_pool_teams = 0usize;
    let mut observed_in_pool_variants = 0usize;

    for (idx, c) in all_clusters.iter().enumerate() {
        if !c.obs.has_set_evidence() {
            empty_evidence_dropped += 1;
            continue;
        }

        let mut belief_check = Belief::new(&dex, &bp_pool, &c.obs);
        belief_check.set_observed_meta(None);
        belief_check.sync(&dex, &c.obs);
        let mut shell: Vec<(String, u8)> = c
            .obs
            .mons()
            .iter()
            .map(|m| (dex.species.key(m.species).to_string(), m.level))
            .collect();
        shell.sort();
        let pool_ids = bp3_shell_ids.get(&shell).cloned().unwrap_or_default();
        let matches_pool_shell = !pool_ids.is_empty();
        let consistent_with_bp3 = !belief_check.is_fallback();

        if matches_pool_shell && consistent_with_bp3 {
            subsumed_by_bp3 += 1;
            continue;
        }

        let contradicts_pool = matches_pool_shell && !consistent_with_bp3;
        if contradicts_pool {
            observed_in_pool_variants += 1;
        } else {
            observed_off_pool_teams += 1;
        }

        let slug: String = c
            .obs
            .mons()
            .iter()
            .take(3)
            .map(|m| {
                let k = dex.species.key(m.species);
                format!("{}{}", &k[..k.len().min(4)], m.level)
            })
            .collect::<Vec<_>>()
            .join("-");
        let id = format!("obs-{:03}-{slug}", idx + 1);

        let mons: Vec<ObservedMonJson> = c
            .obs
            .mons()
            .iter()
            .map(|m| {
                let mvs = dedup_revealed_moves(&dex, &m.revealed_moves);
                let item = match m.item.original {
                    Some(Some(iid)) => Some(dex.items.key(iid).to_string()),
                    _ => None,
                };
                ObservedMonJson {
                    species: dex.species.key(m.species).to_string(),
                    level: m.level,
                    gender: gender_str(m.gender),
                    has_item: m.preview_has_item,
                    revealed_moves: mvs,
                    item,
                    excluded_items: m.excluded_items,
                    hp_type_mask: m.hp_type_mask,
                    observed_maxhp: m.observed_maxhp,
                }
            })
            .collect();

        observed_teams.push(ObservedTeamJson {
            id,
            games: c.games,
            sessions: c.session_units.len().max(1),
            bot_wins: c.bot_wins,
            bot_losses: c.bot_losses,
            sources: c.sources.iter().cloned().collect(),
            matches_pool_shell,
            contradicts_pool,
            pool_shell_ids: pool_ids,
            first_ts: c.first_ts.clone(),
            last_ts: c.last_ts.clone(),
            mons,
        });
    }

    let mut verified_sets: Vec<VerifiedSetJson> = Vec::new();
    let mut verified_sets_novel_to_bp3 = 0usize;
    for (
        (sp, lv, gender, has_item, moves, item, hp_mask, maxhp),
        (games, sessions, match_ids, sources),
    ) in vset_agg
    {
        let canon = canonical_move_set(&moves);
        let novel = !bp3_sets_by_sp
            .get(&sp)
            .is_some_and(|sets| sets.iter().any(|s| *s == canon));
        if novel {
            verified_sets_novel_to_bp3 += 1;
        }
        verified_sets.push(VerifiedSetJson {
            species: sp,
            level: lv,
            gender,
            has_item,
            moves,
            item,
            hp_type_mask: hp_mask,
            observed_maxhp: maxhp,
            games,
            sessions: sessions.len().max(1),
            clusters: match_ids.len(),
            sources: sources.into_iter().collect(),
            novel_to_bp3: novel,
        });
    }
    verified_sets.sort_by(|a, b| {
        b.novel_to_bp3
            .cmp(&a.novel_to_bp3)
            .then_with(|| b.sessions.cmp(&a.sessions))
            .then_with(|| b.games.cmp(&a.games))
            .then_with(|| a.species.cmp(&b.species))
    });

    // Emit strictly novel 2–3 move single-match co-occurrences (not already covered by
    // any bp3 or single-match verified 4-move set for that species).
    let mut observed_cooccurrences: Vec<ObservedCooccurrenceJson> = Vec::new();
    for ((sp, lv, gender, has_item, moves, item, hp_mask, maxhp), (games, sessions, sources)) in
        cooc_agg
    {
        let canon = canonical_move_set(&moves);
        let already_covered = covered_4m_by_sp
            .get(&sp)
            .is_some_and(|sets| sets.iter().any(|s| canon.is_subset(s)));
        if already_covered {
            continue;
        }
        observed_cooccurrences.push(ObservedCooccurrenceJson {
            species: sp,
            level: lv,
            gender,
            has_item,
            moves,
            item,
            hp_type_mask: hp_mask,
            observed_maxhp: maxhp,
            games,
            sessions: sessions.len().max(1),
            sources: sources.into_iter().collect(),
        });
    }
    observed_cooccurrences.sort_by(|a, b| {
        b.moves
            .len()
            .cmp(&a.moves.len())
            .then_with(|| b.sessions.cmp(&a.sessions))
            .then_with(|| b.games.cmp(&a.games))
            .then_with(|| a.species.cmp(&b.species))
    });

    let stats = ExtractStats {
        castle_appliance_parsed: castle_app.len(),
        castle_legacy_parsed: castle_leg.len(),
        ps_parsed: ps_matches.len(),
        refuge_parsed: refuge_matches.len(),
        total_matches_parsed: castle_app.len()
            + castle_leg.len()
            + ps_matches.len()
            + refuge_matches.len(),
        raw_clusters,
        subsumed_by_bp3,
        empty_evidence_dropped,
        observed_teams_emitted: observed_teams.len(),
        observed_off_pool_teams,
        observed_in_pool_variants,
        verified_sets_emitted: verified_sets.len(),
        verified_sets_novel_to_bp3,
        cooccurrences_emitted: observed_cooccurrences.len(),
    };

    let artifact = OutputArtifact {
        format: "nc2000-observed-meta",
        version: 1,
        note: "Strictly observed partial human party evidence, single-match verified 4-move sets, and single-match novel 2-3 move co-occurrences recovered via castle-wire + Observer with zero imagined slots.",
        stats,
        observed_teams,
        verified_sets,
        observed_cooccurrences,
    };

    let json = serde_json::to_string_pretty(&artifact).expect("serialize artifact");
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&p, &json).expect("write artifact");
    }
    eprintln!(
        "parsed={} (castle_app={} castle_leg={} ps={} refuge={}) clusters={} subsumed_bp3={} empty={} emitted_teams={} (off_pool={} in_pool_var={}) verified_sets={} (novel={}) cooccurrences={}",
        artifact.stats.total_matches_parsed,
        artifact.stats.castle_appliance_parsed,
        artifact.stats.castle_legacy_parsed,
        artifact.stats.ps_parsed,
        artifact.stats.refuge_parsed,
        artifact.stats.raw_clusters,
        artifact.stats.subsumed_by_bp3,
        artifact.stats.empty_evidence_dropped,
        artifact.stats.observed_teams_emitted,
        artifact.stats.observed_off_pool_teams,
        artifact.stats.observed_in_pool_variants,
        artifact.stats.verified_sets_emitted,
        artifact.stats.verified_sets_novel_to_bp3,
        artifact.stats.cooccurrences_emitted,
    );
}
