//! Pure, I/O-free Gym Leader's Castle game session managing a single persistent
//! `ProtocolAgent` per match, incremental `LLOG` transpilation, authoritative
//! `|request|` construction, and `ActionTable` resolution.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use nc2000_bot::preview::MetaPool;
use nc2000_bot::{BeliefPrior, PickPrior, ProtocolAgent, RmConfig, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::{CastleOverlayConfig, Ruleset};
use serde_json::{json, Value};

use crate::assets::{os_entropy_u64, EMBEDDED_BELIEF_POOL_V3_JSON};
use crate::castle::page::{
    parse_team_preview_html, OptionKind, ParsedBattleTurn, ParsedPdat, ParsedPreview, PbsOption,
    PreviewMonInfo,
};
use crate::castle::transpile::{
    build_battle_request, build_preview_request_json, preview_protocol_lines, transpile_llog,
    ActionTable, TranspileOptions, TranspiledLlog, TurnPhase,
};

#[derive(Clone)]
pub struct SessionConfig {
    pub ruleset: Ruleset,
    pub search_c: f64,
    pub adaptive_battle: bool,
    pub battle_iters: u32,
    pub preview_iters: u32,
    pub random_driver: bool,
    pub seed_pinned: bool,
    pub base_seed: u64,
    pub belief_prior: Option<Arc<BeliefPrior>>,
    pub pick_prior: Option<Arc<PickPrior>>,
}

#[derive(Clone, Debug)]
pub struct PreviewDecision {
    pub my_side: usize,
    pub foe_name: String,
    pub picked: [usize; 3],
    pub agent_choice: Option<String>,
    pub iterations: u32,
    pub think_ms: u64,
    pub root_policy: Option<Value>,
    pub belief_info: Option<Value>,
    pub fallback: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TurnDecision {
    pub form_value: String,
    pub resolution: String,
    pub agent_choice: Option<String>,
    pub iterations: u32,
    pub think_ms: u64,
    pub root_policy: Option<Value>,
    pub belief_info: Option<Value>,
    pub request_json: Option<String>,
    pub protocol_delta: Vec<String>,
    pub protocol_rebuilt: bool,
    pub unrecognized_llog_lines: Vec<String>,
    pub fallback: Option<String>,
}

pub fn base_meta_pool() -> MetaPool {
    serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON).expect("embedded belief-pool-v3")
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

pub struct CastleSession {
    pub bot_name: String,
    pub own_sets: Vec<PokemonSet>,
    pub cfg: SessionConfig,
    pub meta_pool: MetaPool,
    pub my_side: usize,
    pub foe_name: Option<String>,
    pub preview: Option<ParsedPreview>,
    pub picked: Option<[usize; 3]>,
    picked_confirmed: bool,
    pub known_max_hp: [HashMap<usize, i32>; 2],
    agent: Option<ProtocolAgent>,
    emitted_lines: Vec<String>,
    last_turns_seen: u16,
    agent_seed: u64,
    decision_seq: u64,
    rng: SplitMix64,
}

impl CastleSession {
    pub fn new(
        bot_name: String,
        own_sets: Vec<PokemonSet>,
        cfg: SessionConfig,
        meta_pool: MetaPool,
        game_idx: u64,
    ) -> Self {
        let game_seed = if cfg.seed_pinned {
            mix_seed(cfg.base_seed, game_idx.wrapping_add(1))
        } else {
            os_entropy_u64()
        };
        Self {
            bot_name,
            own_sets,
            cfg,
            meta_pool,
            my_side: 0,
            foe_name: None,
            preview: None,
            picked: None,
            picked_confirmed: false,
            known_max_hp: [HashMap::new(), HashMap::new()],
            agent: None,
            emitted_lines: Vec::new(),
            last_turns_seen: 0,
            agent_seed: game_seed,
            decision_seq: 0,
            rng: SplitMix64::new(game_seed),
        }
    }

    pub fn set_ruleset(&mut self, ruleset: Ruleset) {
        self.cfg.ruleset = ruleset;
        if let Some(a) = self.agent.as_mut() {
            a.set_ruleset(ruleset);
        }
    }

    pub fn ruleset(&self) -> Ruleset {
        self.cfg.ruleset
    }

    pub fn agent_seed(&self) -> u64 {
        self.agent_seed
    }

    fn build_fresh_agent(&mut self, dex: &Dex) -> ProtocolAgent {
        self.decision_seq = self.decision_seq.wrapping_add(1);
        let seed = if self.cfg.seed_pinned {
            mix_seed(self.agent_seed, self.decision_seq)
        } else {
            os_entropy_u64()
        };
        let rm_cfg = RmConfig {
            c: self.cfg.search_c,
            ..RmConfig::default()
        };
        let mut agent = ProtocolAgent::new_with_ruleset(
            dex,
            self.my_side,
            self.meta_pool.clone(),
            rm_cfg,
            seed,
            self.cfg.ruleset,
        );
        agent.set_own_team(self.own_sets.clone());
        if let Some(p) = &self.cfg.belief_prior {
            agent.set_belief_prior(Arc::clone(p));
        }
        if let Some(p) = &self.cfg.pick_prior {
            agent.set_pick_prior(Arc::clone(p));
        }
        agent
    }

    fn validate_own_preview(&self, own_preview: &[PreviewMonInfo]) -> Result<(), String> {
        if own_preview.len() != self.own_sets.len() {
            return Err(format!(
                "own preview roster length mismatch: parsed {} vs submitted {}",
                own_preview.len(),
                self.own_sets.len()
            ));
        }
        for (i, (pm, s)) in own_preview.iter().zip(self.own_sets.iter()).enumerate() {
            if pm.species_id != toid(&s.species) || pm.level != s.level {
                return Err(format!(
                    "own preview slot {i} mismatch: parsed {} L{} vs submitted {} L{}",
                    pm.species_id, pm.level, s.species, s.level
                ));
            }
        }
        Ok(())
    }

    /// Team Preview (`ACTION=CHECK`): parse rosters, create persistent `ProtocolAgent`,
    /// run live preview search, and return a legal 3-of-6 pick (`level sum <= 155`).
    pub fn decide_preview(&mut self, dex: &Dex, html: &str) -> Result<PreviewDecision, String> {
        let preview = parse_team_preview_html(html)?;
        let my_side = detect_my_side(&preview, &self.bot_name, &self.own_sets);
        let own_preview = if my_side == 0 {
            &preview.p1_mons
        } else {
            &preview.p2_mons
        };
        self.validate_own_preview(own_preview)?;

        let foe_name = if my_side == 0 {
            preview.p2_name.clone()
        } else {
            preview.p1_name.clone()
        };
        self.my_side = my_side;
        self.foe_name = Some(foe_name.clone());
        self.preview = Some(preview.clone());

        let preview_lines = preview_protocol_lines(&preview);
        let mut agent = self.build_fresh_agent(dex);
        for line in &preview_lines {
            agent.push_line(dex, line);
        }
        self.emitted_lines = preview_lines;
        self.last_turns_seen = 0;

        let t0 = Instant::now();
        if self.cfg.random_driver {
            let picked = random_legal_pick(&self.own_sets, &mut self.rng)?;
            self.picked = Some(picked);
            self.picked_confirmed = true;
            self.agent = Some(agent);
            return Ok(PreviewDecision {
                my_side,
                foe_name,
                picked,
                agent_choice: None,
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info: None,
                fallback: Some("random-driver".to_string()),
            });
        }

        let req_json = build_preview_request_json(dex, my_side, &self.own_sets, own_preview);
        let mut fallback = None;
        let mut agent_choice = None;
        let mut iterations = 0u32;
        let mut root_policy = None;
        let mut belief_info = None;

        match agent.on_request(dex, &req_json) {
            Ok(true) => {
                if let Err(e) = agent.step(dex, self.cfg.preview_iters) {
                    fallback = Some(format!("preview-step-err:{e}"));
                } else {
                    iterations = agent.iterations();
                    agent_choice = agent.best(dex);
                    root_policy = serde_json::from_str(&agent.root_policy(dex)).ok();
                    belief_info = serde_json::from_str(&agent.belief_info()).ok();
                }
            }
            Ok(false) => {
                fallback = Some("preview-no-decision".to_string());
            }
            Err(e) => {
                fallback = Some(format!("preview-on-request-err:{e}"));
            }
        }

        let picked = match agent_choice
            .as_deref()
            .and_then(|c| parse_legal_preview_pick(c, &self.own_sets))
        {
            Some(p) => p,
            None => {
                if fallback.is_none() {
                    fallback = Some("preview-pick-fallback".to_string());
                }
                first_legal_pick(&self.own_sets)?
            }
        };

        self.picked = Some(picked);
        self.picked_confirmed = true;
        self.agent = Some(agent);
        Ok(PreviewDecision {
            my_side,
            foe_name,
            picked,
            agent_choice,
            iterations,
            think_ms: t0.elapsed().as_millis() as u64,
            root_policy,
            belief_info,
            fallback,
        })
    }

    /// Battle / Forced-Switch turn (`ACTION=INPUT` / `CHANGE` / `BATONN`):
    /// incrementally syncs `LLOG` into the persistent `ProtocolAgent`, constructs the
    /// authoritative Castle `|request|` + `ActionTable`, searches, and returns the
    /// verified `<select Name="MOVE">` form value to submit.
    pub fn decide_turn(
        &mut self,
        dex: &Dex,
        bt: &ParsedBattleTurn,
        pdat: Option<&ParsedPdat>,
        llog_html: Option<&str>,
        phase: TurnPhase,
    ) -> Result<TurnDecision, String> {
        let t0 = Instant::now();
        let playable = playable_options(&bt.options);
        if playable.is_empty() {
            return Err("no playable options in Castle battle form".to_string());
        }

        // Fast-path: uniform random driver (no search needed).
        if self.cfg.random_driver {
            let pick = playable[self.rng.below(playable.len())];
            return Ok(TurnDecision {
                form_value: pick.value.clone(),
                resolution: "random-driver".to_string(),
                agent_choice: None,
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info: None,
                request_json: None,
                protocol_delta: Vec::new(),
                protocol_rebuilt: false,
                unrecognized_llog_lines: Vec::new(),
                fallback: None,
            });
        }

        // Update exact max_hp cache from live top status table (pure live server fact).
        if let Some(preview) = &self.preview {
            let rosters = [&preview.p1_mons, &preview.p2_mons];
            for s in 0..2 {
                if let (Some(sp_id), Some(mhp)) =
                    (bt.sides[s].species_id.as_deref(), bt.sides[s].max_hp)
                {
                    if mhp > 0 {
                        if let Some(slot) = rosters[s].iter().position(|m| m.species_id == sp_id) {
                            self.known_max_hp[s].insert(slot, mhp);
                        }
                    }
                }
            }
        }

        // Sync LLOG -> persistent ProtocolAgent. Never overwrite saved history with a
        // missing, malformed, mismatched, or shrinking LLOG, and never search on stale state.
        let mut protocol_delta = Vec::new();
        let mut protocol_rebuilt = false;
        let mut unrecognized_llog_lines = Vec::new();
        let mut sync_err: Option<String> = None;
        let mut transpiled_opt: Option<TranspiledLlog> = None;

        if let Some(html) = llog_html {
            let opts = TranspileOptions {
                emit_next_turn_on_tail: !phase.is_force_switch(),
                known_max_hp: self.known_max_hp.clone(),
            };
            match transpile_llog(html, self.preview.as_ref(), &opts) {
                Ok(tr) => {
                    // Validate match identity (both trainer names AND rosters) before accepting LLOG.
                    let identity_ok = if let Some(prev) = &self.preview {
                        let names_ok = prev.p1_name.trim() == tr.players[0].trim()
                            && prev.p2_name.trim() == tr.players[1].trim();
                        let own_new = &tr.rosters[self.my_side];
                        let opp_new = &tr.rosters[1 - self.my_side];
                        let own_old = if self.my_side == 0 {
                            &prev.p1_mons
                        } else {
                            &prev.p2_mons
                        };
                        let opp_old = if self.my_side == 0 {
                            &prev.p2_mons
                        } else {
                            &prev.p1_mons
                        };
                        names_ok
                            && rosters_match(own_old, own_new)
                            && rosters_match(opp_old, opp_new)
                    } else {
                        let reconstructed = ParsedPreview {
                            p1_name: tr.players[0].clone(),
                            p2_name: tr.players[1].clone(),
                            p1_mons: tr.rosters[0].clone(),
                            p2_mons: tr.rosters[1].clone(),
                        };
                        let side =
                            detect_my_side(&reconstructed, &self.bot_name, &self.own_sets);
                        let own_new = if side == 0 {
                            &reconstructed.p1_mons
                        } else {
                            &reconstructed.p2_mons
                        };
                        if self.validate_own_preview(own_new).is_ok() {
                            self.my_side = side;
                            self.foe_name = Some(if side == 0 {
                                reconstructed.p2_name.clone()
                            } else {
                                reconstructed.p1_name.clone()
                            });
                            self.preview = Some(reconstructed);
                            true
                        } else {
                            false
                        }
                    };

                    let form_now = bt.now_val.trim().parse::<u16>().ok();
                    // PS.cgi leaves NOW="" on Turn 1 and NOW="k" on Turn k+1 during
                    // mid-turn CHANGE/BATONN while LLOG already holds k+1 turns.
                    let min_turns = form_now.unwrap_or(0) + u16::from(phase.is_force_switch());
                    let stale_for_form = tr.turns_seen < min_turns;

                    if !identity_ok {
                        sync_err = Some("llog-identity-mismatch".to_string());
                    } else if stale_for_form {
                        // The live HTML form advanced to a later turn than `LLOG` covers.
                        sync_err = Some("llog-stale".to_string());
                    } else if tr.turns_seen < self.last_turns_seen
                        || tr.lines.len() < self.emitted_lines.len()
                    {
                        // Reject truncated / error-page LLOG so saved good history is never erased.
                        sync_err = Some("llog-shrunk".to_string());
                    } else {
                        unrecognized_llog_lines = tr.unrecognized_lines.clone();
                        let can_append = self.agent.is_some()
                            && tr.lines[..self.emitted_lines.len()] == self.emitted_lines[..];
                        if can_append {
                            let agent = self.agent.as_mut().unwrap();
                            for line in &tr.lines[self.emitted_lines.len()..] {
                                agent.push_line(dex, line);
                                protocol_delta.push(line.clone());
                            }
                            self.emitted_lines = tr.lines.clone();
                        } else {
                            let mut fresh = self.build_fresh_agent(dex);
                            for line in &tr.lines {
                                fresh.push_line(dex, line);
                            }
                            protocol_delta = tr.lines.clone();
                            self.emitted_lines = tr.lines.clone();
                            self.agent = Some(fresh);
                            protocol_rebuilt = true;
                        }
                        self.last_turns_seen = tr.turns_seen;
                        transpiled_opt = Some(tr);
                    }
                }
                Err(e) => {
                    sync_err = Some(format!("transpile-err:{e}"));
                }
            }
        } else {
            sync_err = Some("llog-missing".to_string());
        }

        // Single-option fast path (after syncing LLOG so persistent agent stays completely up to date!).
        if playable.len() == 1 {
            return Ok(TurnDecision {
                form_value: playable[0].value.clone(),
                resolution: "sole-legal-option".to_string(),
                agent_choice: None,
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info: self
                    .agent
                    .as_ref()
                    .and_then(|a| serde_json::from_str(&a.belief_info()).ok()),
                request_json: None,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
                fallback: sync_err,
            });
        }

        // Never search on stale/unsynced state: submit a safe legal form option for this turn.
        if let Some(err_reason) = sync_err {
            return Ok(fallback_turn_decision(
                playable[0],
                &err_reason,
                t0,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
            ));
        }

        let Some(preview) = self.preview.clone() else {
            return Ok(fallback_turn_decision(
                playable[0],
                "no-preview",
                t0,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
            ));
        };
        let own_preview = if self.my_side == 0 {
            &preview.p1_mons
        } else {
            &preview.p2_mons
        };
        if let Err(e) = self.validate_own_preview(own_preview) {
            return Ok(fallback_turn_decision(
                playable[0],
                &format!("preview-mismatch:{e}"),
                t0,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
            ));
        }

        let picked = match (self.picked, self.picked_confirmed) {
            (Some(p), true) => p,
            _ => match recover_picked_slots(
                self.my_side,
                &self.own_sets,
                own_preview,
                bt,
                pdat,
                transpiled_opt.as_ref(),
            ) {
                Ok((p, confirmed)) => {
                    self.picked = Some(p);
                    self.picked_confirmed = confirmed;
                    p
                }
                Err(e) => {
                    return Ok(fallback_turn_decision(
                        playable[0],
                        &format!("pick-recovery-err:{e}"),
                        t0,
                        protocol_delta,
                        protocol_rebuilt,
                        unrecognized_llog_lines,
                    ));
                }
            },
        };

        if self.agent.is_none() {
            return Ok(fallback_turn_decision(
                playable[0],
                "no-agent",
                t0,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
            ));
        }

        let (req_json, table) = {
            let agent = self.agent.as_ref().unwrap();
            match build_battle_request(
                dex,
                self.my_side,
                &self.own_sets,
                own_preview,
                &picked,
                bt,
                pdat,
                transpiled_opt.as_ref(),
                agent.tracker(),
                phase,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    return Ok(fallback_turn_decision(
                        playable[0],
                        &format!("build-req-err:{e}"),
                        t0,
                        protocol_delta,
                        protocol_rebuilt,
                        unrecognized_llog_lines,
                    ));
                }
            }
        };

        // Install decision point; if incremental `on_request` fails, try one deterministic rebuild.
        let mut owes = self.agent.as_mut().unwrap().on_request(dex, &req_json);
        if owes.is_err() && !protocol_rebuilt && !self.emitted_lines.is_empty() {
            let mut fresh = self.build_fresh_agent(dex);
            for line in &self.emitted_lines {
                fresh.push_line(dex, line);
            }
            owes = fresh.on_request(dex, &req_json);
            self.agent = Some(fresh);
            protocol_rebuilt = true;
        }

        let agent = self.agent.as_mut().unwrap();
        match owes {
            Ok(true) => {}
            Ok(false) => {
                return Ok(fallback_turn_decision(
                    playable[0],
                    "agent-wait-request",
                    t0,
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                ));
            }
            Err(e) => {
                return Ok(TurnDecision {
                    form_value: playable[0].value.clone(),
                    resolution: "fallback-first-legal".to_string(),
                    agent_choice: None,
                    iterations: 0,
                    think_ms: t0.elapsed().as_millis() as u64,
                    root_policy: None,
                    belief_info: serde_json::from_str(&agent.belief_info()).ok(),
                    request_json: Some(req_json),
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                    fallback: Some(format!("on-request-err:{e}")),
                });
            }
        }

        let step_res = if self.cfg.adaptive_battle {
            agent.step_adaptive_battle(dex, self.cfg.battle_iters)
        } else {
            agent.step(dex, self.cfg.battle_iters)
        };
        if let Err(e) = step_res {
            return Ok(TurnDecision {
                form_value: playable[0].value.clone(),
                resolution: "fallback-first-legal".to_string(),
                agent_choice: None,
                iterations: agent.iterations(),
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info: serde_json::from_str(&agent.belief_info()).ok(),
                request_json: Some(req_json),
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
                fallback: Some(format!("step-err:{e}")),
            });
        }

        let iterations = agent.iterations();
        let agent_choice = agent.best(dex);
        let root_policy: Option<Value> = serde_json::from_str(&agent.root_policy(dex)).ok();
        let belief_info: Option<Value> = serde_json::from_str(&agent.belief_info()).ok();

        let (form_value, resolution, fallback) =
            resolve_choice_with_table(&table, agent_choice.as_deref(), root_policy.as_ref(), &playable);

        Ok(TurnDecision {
            form_value,
            resolution,
            agent_choice,
            iterations,
            think_ms: t0.elapsed().as_millis() as u64,
            root_policy,
            belief_info,
            request_json: Some(req_json),
            protocol_delta,
            protocol_rebuilt,
            unrecognized_llog_lines,
            fallback,
        })
    }
}

fn rosters_match(a: &[PreviewMonInfo], b: &[PreviewMonInfo]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.species_id == y.species_id && x.level == y.level)
}

fn recover_picked_slots(
    my_side: usize,
    own_sets: &[PokemonSet],
    own_preview: &[PreviewMonInfo],
    bt: &ParsedBattleTurn,
    pdat: Option<&ParsedPdat>,
    transpiled: Option<&TranspiledLlog>,
) -> Result<([usize; 3], bool), String> {
    let mut picked_vec: Vec<usize> = Vec::with_capacity(3);
    let n = own_sets.len();
    let push_unique = |vec: &mut Vec<usize>, slot: usize| {
        if slot < n && !vec.contains(&slot) && vec.len() < 3 {
            vec.push(slot);
        }
    };

    // 1. PDAT lists the exact 3 brought Pokémon on the live server.
    if let Some(pd) = pdat {
        for m in &pd.mons {
            if let Some(sp) = m.species_id.as_deref() {
                if let Some(slot) = own_preview.iter().enumerate().find_map(|(i, pm)| {
                    if !picked_vec.contains(&i) && pm.species_id == sp && pm.level == m.level {
                        Some(i)
                    } else {
                        None
                    }
                }) {
                    push_unique(&mut picked_vec, slot);
                }
            }
        }
    }

    // 2. Supplement with active mon (top table / LLOG), switch options (`C1..C3`), and appeared slots.
    if let Some(sp) = bt.sides[my_side].species_id.as_deref() {
        if let Some(slot) = own_preview.iter().position(|pm| pm.species_id == sp) {
            push_unique(&mut picked_vec, slot);
        }
    }
    if let Some(tr) = transpiled {
        if let Some(slot) = tr.active_slot[my_side] {
            push_unique(&mut picked_vec, slot);
        }
        for (slot, &app) in tr.appeared[my_side].iter().enumerate() {
            if app {
                push_unique(&mut picked_vec, slot);
            }
        }
    }
    for o in &bt.options {
        if o.kind == OptionKind::Switch {
            if let Some(sp) = o.species_id.as_deref() {
                if let Some(slot) = own_preview
                    .iter()
                    .enumerate()
                    .find_map(|(i, pm)| (!picked_vec.contains(&i) && pm.species_id == sp).then_some(i))
                {
                    push_unique(&mut picked_vec, slot);
                }
            }
        }
    }

    // 3. If all 3 slots were directly evidenced, confirm the pick permanently.
    if picked_vec.len() == 3 {
        let lv_sum = own_sets[picked_vec[0]].level as u32
            + own_sets[picked_vec[1]].level as u32
            + own_sets[picked_vec[2]].level as u32;
        if lv_sum <= 155 {
            return Ok(([picked_vec[0], picked_vec[1], picked_vec[2]], true));
        }
    }
    // Otherwise pad temporarily (`confirmed = false`) so later turns can revise when bench reveals.
    let partial = picked_vec.clone();
    for a in 0..n {
        for b in 0..n {
            if b == a {
                continue;
            }
            for c in 0..n {
                if c == a || c == b {
                    continue;
                }
                let triple = [a, b, c];
                if partial.iter().all(|s| triple.contains(s)) {
                    let lv = own_sets[a].level as u32
                        + own_sets[b].level as u32
                        + own_sets[c].level as u32;
                    if lv <= 155 {
                        return Ok((triple, false));
                    }
                }
            }
        }
    }
    first_legal_pick(own_sets).map(|p| (p, false))
}

fn resolve_choice_with_table(
    table: &ActionTable,
    best_choice: Option<&str>,
    root_policy: Option<&Value>,
    playable: &[&PbsOption],
) -> (String, String, Option<String>) {
    if let Some(choice) = best_choice {
        if let Some((val, how)) = table.resolve(choice) {
            return (val, how.to_string(), None);
        }
    }
    if let Some(actions) = root_policy
        .and_then(|rp| rp.get("actions"))
        .and_then(Value::as_array)
    {
        // `ProtocolAgent::root_policy()` emits `actions[].input`, `visits`, `mean`, `frac`
        // already sorted by visits descending; sort defensively by (visits, frac) descending.
        let mut ranked: Vec<(&str, u64, f64, usize)> = actions
            .iter()
            .enumerate()
            .filter_map(|(idx, a)| {
                let c = a
                    .get("input")
                    .or_else(|| a.get("action"))
                    .and_then(Value::as_str)?;
                let visits = a.get("visits").and_then(Value::as_u64).unwrap_or(0);
                let frac = a
                    .get("frac")
                    .or_else(|| a.get("prob"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                Some((c, visits, frac, idx))
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        for (c, _, _, _) in ranked {
            if let Some((val, how)) = table.resolve(c) {
                return (
                    val,
                    format!("policy-{how}"),
                    Some("best-unmapped-used-policy".to_string()),
                );
            }
        }
    }
    (
        playable[0].value.clone(),
        "fallback-first-legal".to_string(),
        Some(format!(
            "unmapped-choice:{}",
            best_choice.unwrap_or("none")
        )),
    )
}

fn fallback_turn_decision(
    opt: &PbsOption,
    reason: &str,
    t0: Instant,
    protocol_delta: Vec<String>,
    protocol_rebuilt: bool,
    unrecognized_llog_lines: Vec<String>,
) -> TurnDecision {
    TurnDecision {
        form_value: opt.value.clone(),
        resolution: "fallback-first-legal".to_string(),
        agent_choice: None,
        iterations: 0,
        think_ms: t0.elapsed().as_millis() as u64,
        root_policy: None,
        belief_info: None,
        request_json: None,
        protocol_delta,
        protocol_rebuilt,
        unrecognized_llog_lines,
        fallback: Some(reason.to_string()),
    }
}

pub fn playable_options(options: &[PbsOption]) -> Vec<&PbsOption> {
    options
        .iter()
        .filter(|o| match o.kind {
            OptionKind::Move => o.pp.map_or(true, |p| p > 0),
            OptionKind::Switch => o.hp.map_or(true, |h| h > 0),
            OptionKind::Auto => true,
            OptionKind::Other => false,
        })
        .collect()
}

pub fn detect_my_side(
    preview: &ParsedPreview,
    bot_name: &str,
    own_sets: &[PokemonSet],
) -> usize {
    let bn = bot_name.trim();
    let p1_match = !bn.is_empty() && preview.p1_name.trim() == bn;
    let p2_match = !bn.is_empty() && preview.p2_name.trim() == bn;
    if p1_match && !p2_match {
        return 0;
    }
    if p2_match && !p1_match {
        return 1;
    }
    // Disambiguate by exact roster match if names are identical or blank.
    let score = |mons: &[crate::castle::page::PreviewMonInfo]| -> usize {
        mons.iter()
            .zip(own_sets.iter())
            .filter(|(pm, s)| pm.species_id == toid(&s.species) && pm.level == s.level)
            .count()
    };
    if score(&preview.p2_mons) > score(&preview.p1_mons) {
        1
    } else {
        0
    }
}

/// Parse `"team 513"` into 0-based `[usize; 3]` verified for bounds, uniqueness, and
/// Gen 2 NC2000 `level sum <= 155`.
pub fn parse_legal_preview_pick(choice: &str, own_sets: &[PokemonSet]) -> Option<[usize; 3]> {
    let rest = choice.trim().strip_prefix("team ")?.trim();
    let digits: Vec<usize> = rest
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| d as usize))
        .collect();
    if digits.len() < 3 {
        return None;
    }
    let a = digits[0].checked_sub(1)?;
    let b = digits[1].checked_sub(1)?;
    let c = digits[2].checked_sub(1)?;
    if a >= own_sets.len() || b >= own_sets.len() || c >= own_sets.len() {
        return None;
    }
    if a == b || a == c || b == c {
        return None;
    }
    let lv_sum = own_sets[a].level as u32 + own_sets[b].level as u32 + own_sets[c].level as u32;
    if lv_sum > 155 {
        return None;
    }
    Some([a, b, c])
}

pub fn first_legal_pick(own_sets: &[PokemonSet]) -> Result<[usize; 3], String> {
    let n = own_sets.len();
    for a in 0..n {
        for b in 0..n {
            if b == a {
                continue;
            }
            for c in 0..n {
                if c == a || c == b {
                    continue;
                }
                let lv = own_sets[a].level as u32
                    + own_sets[b].level as u32
                    + own_sets[c].level as u32;
                if lv <= 155 {
                    return Ok([a, b, c]);
                }
            }
        }
    }
    Err("no legal 3-Pokemon pick with level sum <= 155".to_string())
}

fn random_legal_pick(own_sets: &[PokemonSet], rng: &mut SplitMix64) -> Result<[usize; 3], String> {
    let n = own_sets.len();
    let mut legal = Vec::new();
    for a in 0..n {
        for b in 0..n {
            if b == a {
                continue;
            }
            for c in 0..n {
                if c == a || c == b {
                    continue;
                }
                let lv = own_sets[a].level as u32
                    + own_sets[b].level as u32
                    + own_sets[c].level as u32;
                if lv <= 155 {
                    legal.push([a, b, c]);
                }
            }
        }
    }
    if legal.is_empty() {
        return Err("no legal 3-Pokemon pick with level sum <= 155".to_string());
    }
    Ok(legal[rng.below(legal.len())])
}

fn mix_seed(base: u64, seq: u64) -> u64 {
    let mut z = base.wrapping_add(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn options_signature(options: &[PbsOption]) -> String {
    options
        .iter()
        .map(|o| format!("{}={}", o.value, o.label))
        .collect::<Vec<_>>()
        .join("|")
}

pub fn legal_options_json(options: &[PbsOption]) -> Value {
    json!(options
        .iter()
        .map(|o| json!({
            "value": o.value,
            "kind": o.kind,
            "label": o.label,
            "move_id": o.move_id,
            "pp": o.pp,
            "species_id": o.species_id,
            "hp": o.hp,
            "max_hp": o.max_hp,
        }))
        .collect::<Vec<_>>())
}
