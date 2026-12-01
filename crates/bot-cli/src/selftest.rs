//! Offline smoke verification & optional Haswell throughput benchmark.

use std::time::Instant;

use nc2000_bot::preview::MetaPool;
use nc2000_bot::{ProtocolAgent, RmConfig};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::json;

use crate::assets::{
    load_dex, load_learnsets, search_profiles, version_info, EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::logger::{Pseudonymizer, PsProtocolSanitizer};
use crate::teams::{canonicalize_sets, embedded_v4_pool, import_showdown_txt, pack_team, unpack_team};

pub fn run(bench_iters: u32) -> Result<(), String> {
    let t0 = Instant::now();
    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v4_pool();
    if pool.teams.len() < 2 {
        return Err("embedded v4 pool has fewer than 2 teams".to_string());
    }
    let meta_pool: MetaPool = serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON)
        .map_err(|e| format!("parse embedded belief pool: {e}"))?;

    // 1. Team pack / unpack / txt import round-trip
    let t_own = &pool.teams[0].sets;
    let t_opp = &pool.teams[1].sets;
    let packed = pack_team(t_own);
    let unpacked = unpack_team(&packed, &dex)?;
    let canon = canonicalize_sets(&unpacked, &dex, &learnsets, Ruleset::PsStadium2)?;
    if canon.len() != t_own.len() {
        return Err(format!(
            "pack/unpack length mismatch: {} vs {}",
            canon.len(),
            t_own.len()
        ));
    }

    let sample_txt = "\
Snorlax (M) @ Leftovers
Level: 55
EVs: 252 HP / 252 Atk / 252 Def / 252 SpA / 252 SpD / 252 Spe
- Double-Edge
- Curse
- Rest
- Sleep Talk
";
    let imported = import_showdown_txt(sample_txt, &dex)?;
    if imported.len() != 1 || imported[0].species != "Snorlax" || imported[0].level != 55 {
        return Err("showdown .txt import smoke failed".to_string());
    }

    // 2. Pseudonymizer & PS protocol sanitizer check
    let pseudo = Pseudonymizer::new("selftest-salt");
    let tok1 = pseudo.ps_token("Alice_123");
    let tok2 = pseudo.ps_token("alice123");
    if tok1 != tok2 || !tok1.starts_with("p_") || tok1.len() != 14 {
        return Err(format!("pseudonymizer unstable: {tok1} vs {tok2}"));
    }
    let mut san = PsProtocolSanitizer::new();
    let p_line = san
        .sanitize_line("|player|p1|Alice_123|1|1500", &pseudo)
        .ok_or("player line dropped")?;
    if p_line.contains("Alice") || !p_line.contains(&tok1) {
        return Err(format!("player line not pseudonymized: {p_line}"));
    }
    if san.sanitize_line("|c|Alice|hello", &pseudo).is_some() {
        return Err("chat line leaked through sanitizer".to_string());
    }

    // 3. PS Stadium 2 ProtocolAgent preview + battle search smoke
    let cfg = RmConfig {
        c: search_profiles().blind.c,
        ..RmConfig::default()
    };
    let mut ps_b = Battle::from_fixture(&dex, "1,2,3,4", t_own, t_opp)
        .map_err(|e| format!("ps battle init: {e:?}"))?;
    let mut ps_agent = ProtocolAgent::new(&dex, 0, meta_pool.clone(), cfg.clone(), 42);
    ps_agent.set_own_team(t_own.clone());
    let mut ch = nc2000_bot::player::PlayerChannel::new(0);
    let frame = ch
        .frame(&mut ps_b, &dex)
        .map_err(|e| format!("player frame: {e}"))?;
    for line in &frame.lines {
        ps_agent.push_line(&dex, line);
    }
    let req_str = frame.request.to_string();
    let owes = ps_agent
        .on_request(&dex, &req_str)
        .map_err(|e| format!("ps on_request: {e}"))?;
    if !owes {
        return Err("ps preview did not owe a decision".to_string());
    }
    let bench_start = Instant::now();
    let done = ps_agent
        .step(&dex, bench_iters.max(64))
        .map_err(|e| format!("ps step: {e}"))?;
    let bench_ms = bench_start.elapsed().as_secs_f64() * 1000.0;
    let ps_choice = ps_agent
        .best(&dex)
        .ok_or("ps preview returned no choice")?;

    // 4. Castle (`castle-free`) ProtocolAgent preview smoke
    let castle_ruleset = Ruleset::parse_id("castle-free").ok_or("castle-free ruleset missing")?;
    let mut castle_b = Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", t_own, t_opp, castle_ruleset)
        .map_err(|e| format!("castle battle init: {e:?}"))?;
    let mut castle_agent =
        ProtocolAgent::new_with_ruleset(&dex, 0, meta_pool, cfg, 43, castle_ruleset);
    castle_agent.set_own_team(t_own.clone());
    let mut castle_ch = nc2000_bot::player::PlayerChannel::new(0);
    let castle_frame = castle_ch
        .frame(&mut castle_b, &dex)
        .map_err(|e| format!("castle frame: {e}"))?;
    for line in &castle_frame.lines {
        castle_agent.push_line(&dex, line);
    }
    let castle_req_str = castle_frame.request.to_string();
    let castle_owes = castle_agent
        .on_request(&dex, &castle_req_str)
        .map_err(|e| format!("castle on_request: {e}"))?;
    if !castle_owes {
        return Err("castle preview did not owe a decision".to_string());
    }
    let castle_done = castle_agent
        .step(&dex, 64)
        .map_err(|e| format!("castle step: {e}"))?;
    let castle_choice = castle_agent
        .best(&dex)
        .ok_or("castle preview returned no choice")?;

    let iters_per_sec = if bench_ms > 0.0 {
        (done as f64) / (bench_ms / 1000.0)
    } else {
        0.0
    };

    let summary = json!({
        "ok": true,
        "version": version_info(),
        "v4_teams": pool.teams.len(),
        "ps_preview_choice": ps_choice,
        "ps_bench_iters": done,
        "ps_bench_ms": (bench_ms * 10.0).round() / 10.0,
        "ps_iters_per_sec": iters_per_sec.round() as u64,
        "castle_ruleset": castle_agent.ruleset().canonical_id(),
        "castle_preview_choice": castle_choice,
        "castle_iters": castle_done,
        "total_ms": t0.elapsed().as_millis(),
    });
    println!("{summary}");
    Ok(())
}
