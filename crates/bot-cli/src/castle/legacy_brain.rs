//! Legacy `nc2000-engine` / `nc2000-bot` implementation of [`CastleBrain`].
//!
//! This is the sole Castle brain adapter file that imports `nc2000_bot` for
//! search, observation, metadata, and selftest smoke checks. Swapping to a
//! successor engine (`gen2-castle`) replaces this module without touching the
//! Castle wire codec, polling FSM, transport, Discord gateway, or updater.

use std::fs;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use castle_wire::{decode_battle_turn, decode_llog, decode_preview, LlogOptions, TurnPhase, Vocab};
use nc2000_bot::belief::DEFAULT_REMATCH_SAME_PROB;
use nc2000_bot::compiled_preview;
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{BeliefPrior, Observer, PickPrior, ProtocolAgent, ProtocolTracker, RmConfig};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::{CastleOverlayConfig, Ruleset};
use nc2000_engine::state::Battle;
use serde_json::{json, Value};

use crate::assets::{
    load_dex, load_learnsets, search_profiles, version_info, EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::castle::brain::{
    BrainDecision, BrainMetadata, CastleBrain, CastleBrainFactory, CastleMonSpec, OwnTrackerView,
    RematchHistory,
};
use crate::castle::bridge::build_battle_request;
use crate::castle::transport::prepare_castle_team;
use crate::teams::{embedded_v5_pool, import_showdown_txt};

pub fn brain_metadata() -> BrainMetadata {
    BrainMetadata {
        policy_epoch: compiled_preview::POLICY_EPOCH,
        castle_policy_epoch: compiled_preview::CASTLE_POLICY_EPOCH,
    }
}

pub fn shared_dex() -> &'static Dex {
    static DEX: OnceLock<Dex> = OnceLock::new();
    DEX.get_or_init(load_dex)
}

pub fn base_meta_pool() -> MetaPool {
    serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON).expect("embedded belief-pool-v3")
}

/// Shared [`LegacyBrainFactory`] instance used when a Castle host room enforces a finite
/// turn limit (`L_TURN > 0`), where `gen2-castle-engine` (`L_TURN = 0`) delegates to the
/// turn-limit-aware `nc2000-bot` engine.
pub(crate) fn shared_legacy_factory() -> &'static LegacyBrainFactory {
    static FACTORY: OnceLock<LegacyBrainFactory> = OnceLock::new();
    FACTORY.get_or_init(|| {
        LegacyBrainFactory::new(
            Arc::new(load_dex()),
            base_meta_pool(),
            search_profiles().blind.c,
            None,
            None,
        )
    })
}

pub fn castle_ruleset_for_lturn(lturn: u16) -> Ruleset {
    if lturn == 0 {
        Ruleset::castle_free()
    } else {
        Ruleset::CastlePbs(CastleOverlayConfig {
            turn_limit: Some(lturn),
            ..CastleOverlayConfig::free()
        })
    }
}

pub fn lturn_from_ruleset(ruleset: Ruleset) -> u16 {
    match ruleset {
        Ruleset::CastlePbs(cfg) => cfg.turn_limit.unwrap_or(0),
        Ruleset::PsStadium2 => 0,
    }
}

pub fn spec_from_pokemon_set(set: &PokemonSet) -> CastleMonSpec {
    CastleMonSpec {
        name: set.name.clone(),
        species: set.species.clone(),
        item: set.item.clone(),
        ability: set.ability.clone(),
        moves: set.moves.clone(),
        level: set.level,
        evs: set.evs.clone(),
        ivs: set.ivs.clone(),
        happiness: set.happiness,
        gender: set.gender.clone(),
    }
}

pub fn pokemon_set_from_spec(spec: &CastleMonSpec) -> PokemonSet {
    PokemonSet {
        name: spec.name.clone(),
        species: spec.species.clone(),
        item: spec.item.clone(),
        ability: if spec.ability.is_empty() {
            "No Ability".to_string()
        } else {
            spec.ability.clone()
        },
        moves: spec.moves.clone(),
        level: spec.level,
        evs: spec.evs.clone(),
        ivs: spec.ivs.clone(),
        happiness: spec.happiness,
        gender: spec.gender.clone(),
    }
}

impl OwnTrackerView for ProtocolTracker {
    fn mon_fainted(&self, my_side: usize, slot: usize) -> bool {
        let (mons, _) = self.snapshot(my_side);
        mons.get(slot).is_some_and(|m| m.fainted)
    }

    fn side_active_slot(&self, my_side: usize) -> Option<usize> {
        self.side_active_slot(my_side)
    }

    fn mon_status_str(&self, my_side: usize, slot: usize) -> &'static str {
        self.mon_status(my_side, slot).as_str()
    }

    fn mon_is_transformed(&self, my_side: usize, slot: usize) -> bool {
        self.mon_is_transformed(my_side, slot)
    }

    fn own_active_auto_move(&self) -> Option<String> {
        self.own_active_auto_move(shared_dex())
    }
}

#[derive(Clone)]
pub struct LegacyBrainFactory {
    dex: Arc<Dex>,
    meta_pool: MetaPool,
    search_c: f64,
    belief_prior: Option<Arc<BeliefPrior>>,
    pick_prior: Option<Arc<PickPrior>>,
}

impl LegacyBrainFactory {
    pub fn new(
        dex: Arc<Dex>,
        meta_pool: MetaPool,
        search_c: f64,
        belief_prior: Option<Arc<BeliefPrior>>,
        pick_prior: Option<Arc<PickPrior>>,
    ) -> Self {
        Self {
            dex,
            meta_pool,
            search_c,
            belief_prior,
            pick_prior,
        }
    }

    pub fn from_paths(
        dex: Arc<Dex>,
        search_c: f64,
        belief_prior_path: Option<&str>,
        pick_prior_path: Option<&str>,
    ) -> Self {
        let belief_prior = belief_prior_path
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| {
                let bp = BeliefPrior::from_json(&raw);
                if bp.is_empty() {
                    None
                } else {
                    Some(Arc::new(bp))
                }
            });
        let pick_prior = pick_prior_path
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| PickPrior::from_json(&raw).ok())
            .map(Arc::new);
        Self::new(dex, base_meta_pool(), search_c, belief_prior, pick_prior)
    }
}

fn observer_from_rematch(dex: &Dex, history: &RematchHistory) -> Option<Arc<Observer>> {
    let ruleset = match history.ruleset_id.as_str() {
        "gen2stadium2nc2000" => Ruleset::PsStadium2,
        _ => Ruleset::castle_free(),
    };
    let obs = ProtocolTracker::observe_protocol_lines(dex, history.side, ruleset, &history.llog_lines)?;
    obs.has_set_evidence().then(|| Arc::new(obs))
}

impl CastleBrainFactory for LegacyBrainFactory {
    fn create_brain(
        &self,
        my_side: usize,
        own_sets: &[CastleMonSpec],
        lturn: u16,
        seed: u64,
        rematch: Option<&RematchHistory>,
    ) -> Box<dyn CastleBrain> {
        let ruleset = castle_ruleset_for_lturn(lturn);
        let rm_cfg = RmConfig {
            c: self.search_c,
            ..RmConfig::default()
        };
        let mut agent = ProtocolAgent::new_with_ruleset(
            &self.dex,
            my_side,
            self.meta_pool.clone(),
            rm_cfg,
            seed,
            ruleset,
        );
        agent.set_own_team(own_sets.iter().map(pokemon_set_from_spec).collect());
        if let Some(p) = &self.belief_prior {
            agent.set_belief_prior(Arc::clone(p));
        }
        if let Some(p) = &self.pick_prior {
            agent.set_pick_prior(Arc::clone(p));
        }
        if let Some(hist) = rematch {
            if let Some(obs) = observer_from_rematch(&self.dex, hist) {
                agent.set_rematch_observer(obs, DEFAULT_REMATCH_SAME_PROB);
            }
        }
        Box::new(LegacyCastleBrain {
            dex: Arc::clone(&self.dex),
            agent,
        })
    }

    fn ruleset_id_for_lturn(&self, lturn: u16) -> String {
        castle_ruleset_for_lturn(lturn).canonical_id()
    }
}

pub struct LegacyCastleBrain {
    dex: Arc<Dex>,
    agent: ProtocolAgent,
}

impl LegacyCastleBrain {
    pub fn set_rematch_observer(&mut self, prev_obs: Arc<Observer>) {
        if prev_obs.has_set_evidence() {
            self.agent
                .set_rematch_observer(prev_obs, DEFAULT_REMATCH_SAME_PROB);
        }
    }
}

impl CastleBrain for LegacyCastleBrain {
    fn push_line(&mut self, line: &str) {
        self.agent.push_line(&self.dex, line);
    }

    fn tracker_view(&self) -> &dyn OwnTrackerView {
        self.agent.tracker()
    }

    fn on_request(&mut self, req_json: &str) -> Result<bool, String> {
        self.agent.on_request(&self.dex, req_json)
    }

    fn step_preview(&mut self, preview_iters: u32) -> Result<BrainDecision, String> {
        self.agent.step(&self.dex, preview_iters)?;
        Ok(BrainDecision {
            choice: self.agent.best(&self.dex),
            iterations: self.agent.iterations(),
            root_policy: serde_json::from_str(&self.agent.root_policy(&self.dex)).ok(),
            belief_info: serde_json::from_str(&self.agent.belief_info()).ok(),
            fallback: None,
        })
    }

    fn step_battle(&mut self, adaptive: bool, battle_iters: u32) -> Result<BrainDecision, String> {
        if adaptive {
            self.agent
                .step_adaptive_battle(&self.dex, battle_iters)?;
        } else {
            self.agent.step(&self.dex, battle_iters)?;
        }
        Ok(BrainDecision {
            choice: self.agent.best(&self.dex),
            iterations: self.agent.iterations(),
            root_policy: serde_json::from_str(&self.agent.root_policy(&self.dex)).ok(),
            belief_info: serde_json::from_str(&self.agent.belief_info()).ok(),
            fallback: None,
        })
    }

    fn belief_info(&self) -> Option<Value> {
        serde_json::from_str(&self.agent.belief_info()).ok()
    }

    fn set_lturn(&mut self, lturn: u16) {
        self.agent.set_ruleset(castle_ruleset_for_lturn(lturn));
    }

    fn ruleset_id(&self) -> String {
        self.agent.ruleset().canonical_id()
    }

    fn set_rematch_history(&mut self, history: &RematchHistory) {
        if let Some(obs) = observer_from_rematch(&self.dex, history) {
            self.set_rematch_observer(obs);
        }
    }
}

/// Legacy engine selftest & optional throughput benchmark invoked by `--internal-selftest`.
pub fn run_selftest(bench_iters: u32) -> Result<(), String> {
    let t0 = Instant::now();
    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v5_pool();
    if pool.teams.len() < 2 {
        return Err("embedded v5 pool has fewer than 2 teams".to_string());
    }
    let meta_pool: MetaPool = serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON)
        .map_err(|e| format!("parse embedded belief pool: {e}"))?;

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
    if !tr_agent
        .on_request(&dex, &mini_req)
        .map_err(|e| format!("mini on_request: {e}"))?
    {
        return Err("mini castle battle frame did not owe a decision".to_string());
    }
    tr_agent
        .step(&dex, 32)
        .map_err(|e| format!("mini step: {e}"))?;
    let mini_choice = tr_agent
        .best(&dex)
        .ok_or("mini castle battle returned no choice")?;
    if mini_table.resolve(&mini_choice).is_none() {
        return Err(format!(
            "mini choice `{mini_choice}` failed ActionTable lookup"
        ));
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
