//! Production `gen2-castle-engine` + `gen2-castle-bot` implementation of [`CastleBrain`],
//! [`CastleBrainFactory`], and [`OwnTrackerView`].
//!
//! Powered by the `64 B` pure-ADT Gen 2 Castle engine, `CfV8/V9_G` Hybrid L1d-resident leaf,
//! Multi-World Bayesian RM+ Team Preview, `SteppedRootDo` + `EndgameRootStats` + `CertCache`,
//! and two-hypothesis Bayesian Rematch Belief (`DEFAULT_REMATCH_SAME_PROB = 0.75`).

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use castle_wire::{decode_battle_turn, decode_llog, decode_preview, LlogOptions, TurnPhase, Vocab};
use gen2_castle_bot::{
    extract_legal_actions_from_request, parse_pool_teams_json, BeliefDagBot, BeliefPool,
    IsDuctConfig, LeafKind, Observer, PreviewConfig, WorldBuilderConfig,
};
use gen2_castle_engine::dex_data::{
    hidden_power_from_name, item_from_name, move_from_name, species_from_name, ITEM_NONE,
    MOVE_HIDDENPOWER, MOVE_NONE, SPECIES_OBS_META, SPECIES_TABLE, TYPE_FIGHTING,
};
use gen2_castle_engine::MonStatic;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::{json, Value};

use crate::assets::{
    load_dex, load_learnsets, version_info, EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::castle::brain::{
    BrainDecision, BrainMetadata, CastleBrain, CastleBrainFactory, CastleMonSpec, OwnTrackerView,
    RematchHistory,
};
use crate::castle::bridge::build_battle_request;
use crate::castle::legacy_brain::{shared_legacy_factory, spec_from_pokemon_set};
use crate::castle::transport::prepare_castle_team;
use crate::teams::{embedded_v5_pool, import_showdown_txt};

pub const POLICY_EPOCH: &str = "policy-v14";
pub const CASTLE_POLICY_EPOCH: &str = "castle-policy-v14";

pub fn brain_metadata() -> BrainMetadata {
    BrainMetadata {
        policy_epoch: POLICY_EPOCH,
        castle_policy_epoch: CASTLE_POLICY_EPOCH,
    }
}

/// Shared parsed Tier-1 `bp3` + embedded authentic priors (`observed-meta`, `rentals`, `supplemental`).
pub fn shared_belief_pool() -> &'static BeliefPool {
    static POOL: OnceLock<BeliefPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let teams = parse_pool_teams_json(EMBEDDED_BELIEF_POOL_V3_JSON)
            .expect("parse embedded belief-pool-v3");
        BeliefPool::with_embedded_priors(teams)
    })
}

/// Convert an engine-agnostic [`CastleMonSpec`] into a compact `gen2-castle-engine` [`MonStatic`],
/// preserving exact Gen 2 DVs, Stat Exp / EVs, happiness (`0` for Frustration), and exact
/// Hidden Power type/power derived from DVs when not explicitly named.
pub fn mon_static_from_spec(spec: &CastleMonSpec) -> MonStatic {
    let species = species_from_name(&spec.species).unwrap_or(0);
    let level = spec.level.clamp(1, 100);
    let item = if spec.item.is_empty() {
        ITEM_NONE
    } else {
        item_from_name(&spec.item).unwrap_or(ITEM_NONE)
    };
    let mut moves = [MOVE_NONE; 4];
    let mut explicit_hp: Option<(u8, Option<u8>)> = None;
    let mut has_frustration = false;
    for (i, mv_str) in spec.moves.iter().take(4).enumerate() {
        if let Some(mid) = move_from_name(mv_str) {
            moves[i] = mid;
            if mid == MOVE_HIDDENPOWER {
                if let Some((ty, pw)) = hidden_power_from_name(mv_str) {
                    explicit_hp = Some((ty, pw));
                }
            }
            if mv_str.eq_ignore_ascii_case("frustration") {
                has_frustration = true;
            }
        }
    }

    let iv_val = |k: &str, fb: Option<&str>| -> u8 {
        spec.ivs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fb.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(30)
    };
    let ev_lvl = |k: &str, fb: Option<&str>| -> u8 {
        let raw = spec
            .evs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fb.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(255);
        ((raw / 4).min(63)) as u8
    };

    let atk_dv = (iv_val("atk", None) / 2).min(15);
    let def_dv = (iv_val("def", None) / 2).min(15);
    let spe_dv = (iv_val("spe", None) / 2).min(15);
    let spc_dv = (iv_val("spa", Some("spd")) / 2).min(15);
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);

    let (hp_type, hp_power) = if let Some((ty, pw)) = explicit_hp {
        (ty, pw.unwrap_or(70))
    } else {
        let ty = TYPE_FIGHTING + (((atk_dv & 3) << 2) | (def_dv & 3));
        let top = ((atk_dv >> 3) << 3) | ((def_dv >> 3) << 2) | ((spe_dv >> 3) << 1) | (spc_dv >> 3);
        let pw = ((5 * top + (spc_dv & 3)) / 2 + 31) as u8;
        (ty, pw)
    };

    let gender = match spec.gender.as_deref() {
        Some("M") | Some("m") => 1,
        Some("F") | Some("f") => 2,
        _ => {
            let meta = SPECIES_OBS_META[species as usize];
            if meta.fixed_gender != 0 {
                if meta.fixed_gender == 3 { 0 } else { meta.fixed_gender }
            } else if atk_dv < meta.female_thresh_16 {
                2
            } else {
                1
            }
        }
    };

    let sp = SPECIES_TABLE[species as usize];
    let meta = SPECIES_OBS_META[species as usize];
    let lv = level as u32;
    let calc_other = |b: u8, dv: u8, eff: u8| -> u16 {
        (((2 * b as u32 + 2 * dv as u32 + eff as u32) * lv) / 100 + 5) as u16
    };
    let max_hp = (((2 * sp.base_hp as u32 + 2 * hp_dv as u32 + ev_lvl("hp", None) as u32) * lv)
        / 100
        + lv
        + 10) as u16;
    let stats = [
        calc_other(sp.base_atk, atk_dv, ev_lvl("atk", None)),
        calc_other(sp.base_def, def_dv, ev_lvl("def", None)),
        calc_other(meta.base_spa, spc_dv, ev_lvl("spa", Some("spd"))),
        calc_other(meta.base_spd, spc_dv, ev_lvl("spd", Some("spa"))),
        calc_other(sp.base_spe, spe_dv, ev_lvl("spe", None)),
    ];
    let happiness = spec
        .happiness
        .unwrap_or(if has_frustration { 0 } else { 255 });

    MonStatic::new(
        species, level, max_hp, stats, moves, item, gender, hp_type, hp_power, happiness,
    )
}

/// Zero-copy [`OwnTrackerView`] backed directly by `gen2_castle_bot::Observer`.
#[repr(transparent)]
pub struct Gen2CastleTrackerView(Observer);

impl Gen2CastleTrackerView {
    #[inline]
    fn from_observer(obs: &Observer) -> &Self {
        // SAFETY: `#[repr(transparent)]` guarantees identical layout & alignment to `Observer`.
        unsafe { &*(obs as *const Observer as *const Self) }
    }
}

impl OwnTrackerView for Gen2CastleTrackerView {
    fn mon_fainted(&self, my_side: usize, slot: usize) -> bool {
        self.0.mon_fainted(my_side, slot)
    }

    fn side_active_slot(&self, my_side: usize) -> Option<usize> {
        self.0.side_active_slot(my_side)
    }

    fn mon_status_str(&self, my_side: usize, slot: usize) -> &'static str {
        self.0.mon_status_str(my_side, slot)
    }

    fn mon_is_transformed(&self, my_side: usize, slot: usize) -> bool {
        self.0.mon_is_transformed(my_side, slot)
    }

    fn own_active_auto_move(&self) -> Option<String> {
        self.0.own_active_auto_move()
    }
}

/// Production [`CastleBrainFactory`] backed by `gen2-castle-bot` (`CfV8/V9_G` Hybrid).
#[derive(Clone)]
pub struct Gen2CastleBrainFactory {
    pool: Arc<BeliefPool>,
    k_worlds: usize,
}

impl Default for Gen2CastleBrainFactory {
    fn default() -> Self {
        Self::new()
    }
}

impl Gen2CastleBrainFactory {
    pub fn new() -> Self {
        Self {
            pool: Arc::new(shared_belief_pool().clone()),
            k_worlds: 16,
        }
    }

    pub fn with_pool(pool: BeliefPool, k_worlds: usize) -> Self {
        Self {
            pool: Arc::new(pool),
            k_worlds: k_worlds.max(1),
        }
    }
}

impl CastleBrainFactory for Gen2CastleBrainFactory {
    fn create_brain(
        &self,
        my_side: usize,
        own_sets: &[CastleMonSpec],
        lturn: u16,
        seed: u64,
        rematch: Option<&RematchHistory>,
    ) -> Box<dyn CastleBrain> {
        let cfg = IsDuctConfig {
            iterations: 1_000_000,
            ucb_c: 0.40,
            max_tt_nodes: 524_288,
            leaf_kind: LeafKind::CfV8,
            hp_buckets: 16,
            use_interior_puct: true,
            use_root_bayes_lp: true,
            delegate_1v1_to_dag: true,
            use_root_do: true,
            use_endgame_root: true,
            ..IsDuctConfig::default()
        };
        let wb = WorldBuilderConfig {
            k_worlds: self.k_worlds,
            ..WorldBuilderConfig::default()
        };
        let mut bot = BeliefDagBot::with_is_duct_configs(
            my_side,
            seed,
            (*self.pool).clone(),
            cfg,
            wb,
        );
        bot.set_exact_hp_feed(true);
        bot.set_preview_config(Some(PreviewConfig {
            leaf_kind: LeafKind::CfV8,
            k_worlds: 8,
            stage2_iters: 4_000,
            stage2_top_k: 18,
            do_guard_rounds: 2,
            ..PreviewConfig::default()
        }));
        bot.set_auto_stage1_preview_belief(true);
        let roster: Vec<MonStatic> = own_sets.iter().map(mon_static_from_spec).collect();
        if !roster.is_empty() {
            bot.set_own_roster(&roster);
        }
        let legacy_lturn_brain = if lturn > 0 {
            Some(shared_legacy_factory().create_brain(my_side, own_sets, lturn, seed, rematch))
        } else {
            None
        };
        let mut brain = Gen2CastleBrain {
            bot,
            my_side,
            own_sets: own_sets.to_vec(),
            seed,
            lturn,
            rematch: rematch.cloned(),
            recorded_lines: Vec::new(),
            legacy_lturn_brain,
            pending_req: None,
            pending_legal: Vec::new(),
            owes_choice: false,
        };
        if let Some(hist) = rematch {
            brain.bot
                .set_rematch_protocol_lines(hist.side, &hist.llog_lines);
        }
        Box::new(brain)
    }

    fn ruleset_id_for_lturn(&self, lturn: u16) -> String {
        if lturn == 0 {
            "castle-free".to_string()
        } else {
            format!("castle-pbs-t{lturn}")
        }
    }
}

/// Live per-match [`CastleBrain`] powered by `gen2-castle-bot` (`64 B` engine + `CfV8/V9_G` Hybrid).
///
/// For `L_TURN = 0` (`castle-free`, the standard Castle room rule), all observation and search
/// run natively in `gen2-castle-bot`. If a host room enforces a finite turn limit (`L_TURN > 0`),
/// search seamlessly delegates to the turn-limit-aware `LegacyCastleBrain` with full protocol
/// and rematch history synchronized.
pub struct Gen2CastleBrain {
    bot: BeliefDagBot,
    my_side: usize,
    own_sets: Vec<CastleMonSpec>,
    seed: u64,
    lturn: u16,
    rematch: Option<RematchHistory>,
    recorded_lines: Vec<String>,
    legacy_lturn_brain: Option<Box<dyn CastleBrain>>,
    pending_req: Option<Value>,
    pending_legal: Vec<String>,
    owes_choice: bool,
}

impl Gen2CastleBrain {
    fn fallback_reason(&self, fallbacks: u32) -> Option<String> {
        if fallbacks == 0 {
            return None;
        }
        if self.bot.observer().out_of_scope {
            Some("out-of-scope-fallback".to_string())
        } else {
            Some("search-fallback".to_string())
        }
    }
}

impl CastleBrain for Gen2CastleBrain {
    fn push_line(&mut self, line: &str) {
        self.recorded_lines.push(line.to_string());
        self.bot.push_line(line);
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            legacy.push_line(line);
        }
    }

    fn tracker_view(&self) -> &dyn OwnTrackerView {
        if let Some(ref legacy) = self.legacy_lturn_brain {
            legacy.tracker_view()
        } else {
            Gen2CastleTrackerView::from_observer(self.bot.observer())
        }
    }

    fn on_request(&mut self, req_json: &str) -> Result<bool, String> {
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            return legacy.on_request(req_json);
        }
        let val: Value =
            serde_json::from_str(req_json).map_err(|e| format!("parse request json: {e}"))?;
        let (legal, owes) = extract_legal_actions_from_request(&val);
        if !owes {
            let _ = self.bot.choose(&val, &legal, false);
        }
        self.pending_req = Some(val);
        self.pending_legal = legal;
        self.owes_choice = owes;
        Ok(owes)
    }

    fn step_preview(&mut self, preview_iters: u32) -> Result<BrainDecision, String> {
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            return legacy.step_preview(preview_iters);
        }
        let Some(ref req) = self.pending_req else {
            return Err("step_preview called before on_request".to_string());
        };
        self.bot.set_preview_budget_scaled(preview_iters);
        let dec = self.bot.choose(req, &self.pending_legal, self.owes_choice)?;
        self.owes_choice = false;
        let fallback = self.fallback_reason(dec.fallbacks);
        Ok(BrainDecision {
            choice: dec.choice,
            iterations: dec.iters,
            root_policy: dec.root_policy,
            belief_info: Some(self.bot.belief_info_json()),
            fallback,
        })
    }

    fn step_battle(&mut self, adaptive: bool, battle_iters: u32) -> Result<BrainDecision, String> {
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            return legacy.step_battle(adaptive, battle_iters);
        }
        let Some(ref req) = self.pending_req else {
            return Err("step_battle called before on_request".to_string());
        };
        self.bot.set_battle_budget(battle_iters.max(1), adaptive);
        let dec = self.bot.choose(req, &self.pending_legal, self.owes_choice)?;
        self.owes_choice = false;
        let fallback = self.fallback_reason(dec.fallbacks);
        Ok(BrainDecision {
            choice: dec.choice,
            iterations: dec.iters,
            root_policy: dec.root_policy,
            belief_info: Some(self.bot.belief_info_json()),
            fallback,
        })
    }

    fn belief_info(&self) -> Option<Value> {
        if let Some(ref legacy) = self.legacy_lturn_brain {
            legacy.belief_info()
        } else {
            Some(self.bot.belief_info_json())
        }
    }

    fn set_lturn(&mut self, lturn: u16) {
        self.lturn = lturn;
        if lturn == 0 {
            self.legacy_lturn_brain = None;
            return;
        }
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            legacy.set_lturn(lturn);
            return;
        }
        let mut legacy = shared_legacy_factory().create_brain(
            self.my_side,
            &self.own_sets,
            lturn,
            self.seed,
            self.rematch.as_ref(),
        );
        for line in &self.recorded_lines {
            legacy.push_line(line);
        }
        self.legacy_lturn_brain = Some(legacy);
    }

    fn ruleset_id(&self) -> String {
        if self.lturn == 0 {
            "castle-free".to_string()
        } else {
            format!("castle-pbs-t{}", self.lturn)
        }
    }

    fn set_rematch_history(&mut self, history: &RematchHistory) {
        self.rematch = Some(history.clone());
        self.bot
            .set_rematch_protocol_lines(history.side, &history.llog_lines);
        if let Some(ref mut legacy) = self.legacy_lturn_brain {
            legacy.set_rematch_history(history);
        }
    }
}

/// Offline smoke verification & throughput benchmark invoked by `--internal-selftest`.
pub fn run_selftest(bench_iters: u32) -> Result<(), String> {
    let t0 = Instant::now();
    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v5_pool();
    if pool.teams.len() < 2 {
        return Err("embedded v5 pool has fewer than 2 teams".to_string());
    }
    let factory = Gen2CastleBrainFactory::new();

    // 1. Team txt import + Castle PD0 preparation smoke
    let t_own = &pool.teams[0].sets;
    let t_opp = &pool.teams[1].sets;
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

    // 2. Castle LLOG transpiler + Gen2CastleBrain Rest status + ActionTable smoke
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

    let mini_own = vec![
        imported[0].clone(),
        import_showdown_txt(
            "Porygon2 @ Miracle Berry\nLevel: 50\n- Ice Beam\n- Recover\n",
            &dex,
        )?
        .pop()
        .unwrap(),
        import_showdown_txt("Nidoran-M (M) @ Gold Berry\nLevel: 50\n- Horn Attack\n", &dex)?
            .pop()
            .unwrap(),
    ];
    let mini_specs: Vec<CastleMonSpec> = mini_own.iter().map(spec_from_pokemon_set).collect();
    let mut brain = factory.create_brain(0, &mini_specs, 0, 41, None);
    for line in &transpiled.lines {
        brain.push_line(line);
    }
    if brain.tracker_view().mon_status_str(0, 0) != "slp" {
        return Err(format!(
            "Gen2CastleBrain lost Rest sleep status in OwnTrackerView (got {:?})",
            brain.tracker_view().mon_status_str(0, 0)
        ));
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
        brain.tracker_view(),
    )?;
    if !brain.on_request(&mini_req)? {
        return Err("mini castle battle frame did not owe a decision".to_string());
    }
    let mini_dec = brain.step_battle(true, bench_iters.max(2_048))?;
    let mini_choice = mini_dec
        .choice
        .ok_or("mini castle battle returned no choice")?;
    if mini_table.resolve(&mini_choice).is_none() {
        return Err(format!(
            "mini choice `{mini_choice}` failed ActionTable lookup"
        ));
    }

    // 3. Full 6-pick-3 Castle (`castle-free`) Team Preview + throughput smoke
    let mut castle_b = Battle::from_fixture_with_ruleset(
        &dex,
        "1,2,3,4",
        t_own,
        t_opp,
        Ruleset::castle_free(),
    )
    .map_err(|e| format!("castle battle init: {e:?}"))?;
    let own_specs: Vec<CastleMonSpec> = t_own.iter().map(spec_from_pokemon_set).collect();
    let mut prev_brain = factory.create_brain(0, &own_specs, 0, 43, None);
    let mut ch = nc2000_bot::player::PlayerChannel::new(0);
    let frame = ch
        .frame(&mut castle_b, &dex)
        .map_err(|e| format!("castle frame: {e}"))?;
    for line in &frame.lines {
        prev_brain.push_line(line);
    }
    if !prev_brain.on_request(&frame.request.to_string())? {
        return Err("castle preview did not owe a decision".to_string());
    }
    let bench_start = Instant::now();
    let prev_dec = prev_brain.step_preview(bench_iters.max(64))?;
    let bench_ms = bench_start.elapsed().as_secs_f64() * 1000.0;
    let castle_choice = prev_dec
        .choice
        .ok_or("castle preview returned no choice")?;
    let castle_done = prev_dec.iterations.max(mini_dec.iterations);
    let iters_per_sec = if bench_ms > 0.0 {
        (castle_done as f64) / (bench_ms / 1000.0)
    } else {
        0.0
    };

    let summary = json!({
        "ok": true,
        "engine": "gen2-castle-engine",
        "version": version_info(),
        "v5_teams": pool.teams.len(),
        "castle_ruleset": prev_brain.ruleset_id(),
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
