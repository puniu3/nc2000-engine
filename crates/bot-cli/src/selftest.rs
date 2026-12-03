//! Offline smoke verification & optional throughput benchmark.

use std::time::Instant;

use castle_wire::{decode_battle_turn, decode_llog, decode_preview, LlogOptions, TurnPhase, Vocab};
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{ProtocolAgent, RmConfig};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::json;

use crate::assets::{
    load_dex, load_learnsets, search_profiles, version_info, EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::castle::bridge::build_battle_request;
use crate::castle::transport::prepare_castle_team;
use crate::teams::{canonicalize_sets, embedded_v5_pool, import_showdown_txt, pack_team, unpack_team};

pub fn run(bench_iters: u32) -> Result<(), String> {
    let t0 = Instant::now();
    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v5_pool();
    if pool.teams.len() < 2 {
        return Err("embedded v5 pool has fewer than 2 teams".to_string());
    }
    let meta_pool: MetaPool = serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON)
        .map_err(|e| format!("parse embedded belief pool: {e}"))?;

    // 1. Team pack / unpack / txt import + Castle PD0 preparation smoke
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
    let (_, pd0) = prepare_castle_team(t_own, &dex, &learnsets, Ruleset::castle_free())?;
    if !pd0.starts_with("1_x_") {
        return Err("PD0 cookie encoding failed".to_string());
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

    // 2. Castle LLOG transpiler + live ProtocolAgent producer/consumer smoke (including Rest status preservation)
    let mini_llog = r#"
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
    let parsed_prev = decode_preview(mini_llog, Vocab::shared()).map_err(|e| e.to_string())?;
    let transpiled = decode_llog(
        mini_llog,
        Some(&parsed_prev),
        &LlogOptions {
            emit_next_turn_on_tail: true,
            ..Default::default()
        },
        Vocab::shared(),
    )
    .map_err(|e| e.to_string())?;
    if !transpiled.unknown_lines.is_empty() {
        return Err(format!(
            "castle transpiler smoke had unrecognized lines: {:?}",
            transpiled.unknown_lines
        ));
    }
    let mut tr_agent = ProtocolAgent::new_with_ruleset(
        &dex,
        0,
        meta_pool.clone(),
        RmConfig {
            c: search_profiles().blind.c,
            ..RmConfig::default()
        },
        41,
        Ruleset::castle_free(),
    );
    let mini_own = vec![
        imported[0].clone(),
        import_showdown_txt("Porygon2 @ Miracle Berry\nLevel: 50\n- Ice Beam\n- Recover\n", &dex)?
            .pop()
            .unwrap(),
        import_showdown_txt("Nidoran-M (M) @ Gold Berry\nLevel: 50\n- Horn Attack\n", &dex)?
            .pop()
            .unwrap(),
    ];
    tr_agent.set_own_team(mini_own.clone());
    for line in &transpiled.lines {
        tr_agent.push_line(&dex, line);
    }
    if tr_agent.tracker().mon_status(0, 0) != nc2000_engine::state::Status::Slp {
        return Err("castle transpiler Rest turn lost sleep status in ProtocolTracker".to_string());
    }
    let mini_bt_html = r#"
<table><tr><td>Alice</td><td>Bob</td></tr>
<tr><td>カビゴン♂ L55</td><td>サンダー L55</td></tr>
<tr><td>HP 292/292</td><td>HP 197/197</td></tr>
<tr><td>眠</td><td>通常</td></tr></table>
<select name="MOVE">
<option value="W1">すてみタックル[24]</option>
<option value="W2">のろい[16]</option>
<option value="W3">ねむる[16]</option>
<option value="W4">ねごと[16]</option>
<option value="C2">ポリゴン2[192/192]</option>
<option value="C3">ニドラン♂[153/153]</option>
</select><input type="hidden" name="NOW" value="1">
"#;
    let mini_bt = decode_battle_turn(mini_bt_html, TurnPhase::Input, Vocab::shared());
    let (mini_req, mini_table) = build_battle_request(
        &dex,
        0,
        &mini_own,
        &parsed_prev.p1_mons,
        &[0, 1, 2],
        &mini_bt,
        None,
        Some(&transpiled),
        tr_agent.tracker(),
    )?;
    if !tr_agent.on_request(&dex, &mini_req).map_err(|e| format!("mini on_request: {e}"))? {
        return Err("mini castle battle frame did not owe a decision".to_string());
    }
    tr_agent.step(&dex, 32).map_err(|e| format!("mini step: {e}"))?;
    let mini_choice = tr_agent.best(&dex).ok_or("mini castle battle returned no choice")?;
    if mini_table.resolve(&mini_choice).is_none() {
        return Err(format!("mini choice `{mini_choice}` failed ActionTable lookup"));
    }

    // 3. Castle (`castle-free`) ProtocolAgent preview + benchmark smoke
    let cfg = RmConfig {
        c: search_profiles().blind.c,
        ..RmConfig::default()
    };
    let castle_ruleset = Ruleset::castle_free();
    let mut castle_b =
        Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", t_own, t_opp, castle_ruleset)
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
    let bench_start = Instant::now();
    let castle_done = castle_agent
        .step(&dex, bench_iters.max(64))
        .map_err(|e| format!("castle step: {e}"))?;
    let bench_ms = bench_start.elapsed().as_secs_f64() * 1000.0;
    let castle_choice = castle_agent
        .best(&dex)
        .ok_or("castle preview returned no choice")?;

    let iters_per_sec = if bench_ms > 0.0 {
        (castle_done as f64) / (bench_ms / 1000.0)
    } else {
        0.0
    };

    let summary = json!({
        "ok": true,
        "version": version_info(),
        "v5_teams": pool.teams.len(),
        "castle_ruleset": castle_agent.ruleset().canonical_id(),
        "castle_preview_choice": castle_choice,
        "castle_bench_iters": castle_done,
        "castle_bench_ms": (bench_ms * 10.0).round() / 10.0,
        "castle_iters_per_sec": iters_per_sec.round() as u64,
        "transpile_lines": transpiled.lines.len(),
        "total_ms": t0.elapsed().as_millis(),
    });
    println!("{summary}");
    Ok(())
}
