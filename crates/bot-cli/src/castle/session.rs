//! Pure, I/O-free Gym Leader's Castle game session managing a single persistent
//! [`CastleBrain`] per match, delegating all wire parsing and incremental sync
//! verification to `castle-wire`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use castle_wire::{
    decode_llog, decode_preview, norm_trainer_compare, sync_llog, LlogCursor, LlogOptions,
    LlogState, MoveOption, OptionKind, PdatState, PreviewMon, PreviewRoster, SyncError, TurnForm,
    Vocab,
};
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{BeliefPrior, PickPrior};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::Ruleset;
use serde_json::{json, Value};

use crate::assets::os_entropy_u64;
use crate::castle::brain::{
    CastleBrain, CastleBrainFactory, CastleMonSpec, OwnTrackerView, RematchHistory, SplitMix64,
};
use crate::castle::bridge::{build_battle_request, build_preview_request_json, ActionTable};
use crate::castle::castle_brain::Gen2CastleBrainFactory;
use crate::castle::legacy_brain::{
    base_meta_pool as legacy_base_meta_pool, castle_ruleset_for_lturn as legacy_ruleset_for_lturn,
    lturn_from_ruleset, spec_from_pokemon_set,
};

/// Engine-agnostic per-session execution options.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    pub lturn: u16,
    pub adaptive_battle: bool,
    pub battle_iters: u32,
    pub preview_iters: u32,
    pub random_driver: bool,
    /// Full-pipeline verification driver: executes `decode_llog`, `sync_llog`,
    /// `build_battle_request`, `CastleBrain::on_request`, and `ActionTable`
    /// resolution on every turn (including single-option turns) while replacing
    /// only search with uniform selection over verified `ActionTable` bindings.
    pub probe_driver: bool,
    pub seed_pinned: bool,
    pub base_seed: u64,
}

#[derive(Clone)]
pub struct SessionConfig {
    pub ruleset: Ruleset,
    pub search_c: f64,
    pub adaptive_battle: bool,
    pub battle_iters: u32,
    pub preview_iters: u32,
    pub random_driver: bool,
    /// Full-pipeline verification driver: executes `decode_llog`, `sync_llog`,
    /// `build_battle_request`, `CastleBrain::on_request`, and `ActionTable`
    /// resolution on every turn (including single-option turns) while replacing
    /// only search with uniform selection over verified `ActionTable` bindings.
    pub probe_driver: bool,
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
    legacy_base_meta_pool()
}

pub fn castle_ruleset_for_lturn(lturn: u16) -> Ruleset {
    legacy_ruleset_for_lturn(lturn)
}

pub struct CastleSession {
    pub bot_name: String,
    pub own_sets: Vec<PokemonSet>,
    own_specs: Vec<CastleMonSpec>,
    pub opts: SessionOptions,
    factory: Arc<dyn CastleBrainFactory>,
    pub my_side: usize,
    pub foe_name: Option<String>,
    pub preview: Option<PreviewRoster>,
    pub picked: Option<[usize; 3]>,
    picked_confirmed: bool,
    pub known_max_hp: [HashMap<usize, i32>; 2],
    rematch_history: Option<RematchHistory>,
    brain: Option<Box<dyn CastleBrain>>,
    cursor: Option<LlogCursor>,
    agent_seed: u64,
    decision_seq: u64,
    rng: SplitMix64,
}

impl CastleSession {
    /// Engine-agnostic constructor accepting any pluggable [`CastleBrainFactory`].
    pub fn with_factory(
        bot_name: String,
        own_sets: Vec<PokemonSet>,
        opts: SessionOptions,
        factory: Arc<dyn CastleBrainFactory>,
        game_idx: u64,
    ) -> Self {
        let game_seed = if opts.seed_pinned {
            mix_seed(opts.base_seed, game_idx.wrapping_add(1))
        } else {
            os_entropy_u64()
        };
        let own_specs: Vec<CastleMonSpec> = own_sets.iter().map(spec_from_pokemon_set).collect();
        Self {
            bot_name,
            own_sets,
            own_specs,
            opts,
            factory,
            my_side: 0,
            foe_name: None,
            preview: None,
            picked: None,
            picked_confirmed: false,
            known_max_hp: [HashMap::new(), HashMap::new()],
            rematch_history: None,
            brain: None,
            cursor: None,
            agent_seed: game_seed,
            decision_seq: 0,
            rng: SplitMix64::new(game_seed),
        }
    }

    /// Default constructor backed by [`Gen2CastleBrainFactory`].
    pub fn new(
        bot_name: String,
        own_sets: Vec<PokemonSet>,
        cfg: SessionConfig,
        _meta_pool: MetaPool,
        game_idx: u64,
    ) -> Self {
        let factory = Arc::new(Gen2CastleBrainFactory::new());
        let opts = SessionOptions {
            lturn: lturn_from_ruleset(cfg.ruleset),
            adaptive_battle: cfg.adaptive_battle,
            battle_iters: cfg.battle_iters,
            preview_iters: cfg.preview_iters,
            random_driver: cfg.random_driver,
            probe_driver: cfg.probe_driver,
            seed_pinned: cfg.seed_pinned,
            base_seed: cfg.base_seed,
        };
        Self::with_factory(bot_name, own_sets, opts, factory, game_idx)
    }

    pub fn set_lturn(&mut self, lturn: u16) {
        self.opts.lturn = lturn;
        if let Some(b) = self.brain.as_mut() {
            b.set_lturn(lturn);
        }
    }

    pub fn lturn(&self) -> u16 {
        self.opts.lturn
    }

    pub fn ruleset_id(&self) -> String {
        if let Some(b) = self.brain.as_ref() {
            b.ruleset_id()
        } else {
            self.factory.ruleset_id_for_lturn(self.opts.lturn)
        }
    }

    pub fn agent_seed(&self) -> u64 {
        self.agent_seed
    }

    pub fn has_agent(&self) -> bool {
        self.brain.is_some()
    }

    pub fn tracker_view(&self) -> Option<&dyn OwnTrackerView> {
        self.brain.as_ref().map(|b| b.tracker_view())
    }

    pub fn cursor(&self) -> Option<&LlogCursor> {
        self.cursor.as_ref()
    }

    pub fn set_rematch_history(&mut self, history: RematchHistory) {
        if let Some(b) = self.brain.as_mut() {
            b.set_rematch_history(&history);
        }
        self.rematch_history = Some(history);
    }

    /// Record a server-confirmed 3-Pokémon preview pick (e.g., after `ACTION=SELECT`
    /// acceptance or reconnect onto a `SELECT` confirmation page with echoed hidden fields).
    pub fn confirm_picked(&mut self, picked: [usize; 3]) {
        self.picked = Some(picked);
        self.picked_confirmed = true;
    }

    fn build_fresh_brain(&mut self) -> Box<dyn CastleBrain> {
        self.decision_seq = self.decision_seq.wrapping_add(1);
        let seed = if self.opts.seed_pinned {
            mix_seed(self.agent_seed, self.decision_seq)
        } else {
            os_entropy_u64()
        };
        self.factory.create_brain(
            self.my_side,
            &self.own_specs,
            self.opts.lturn,
            seed,
            self.rematch_history.as_ref(),
        )
    }

    fn validate_own_preview(&self, own_preview: &[PreviewMon]) -> Result<(), String> {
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

    fn record_known_max_hp(&mut self, form: &TurnForm) {
        let Some(preview) = &self.preview else {
            return;
        };
        record_visible_max_hp(&mut self.known_max_hp, preview, form);
    }

    /// Team Preview (`ACTION=CHECK`): parse HTML roster, create persistent `ProtocolAgent`,
    /// run live preview search, and return a legal 3-of-6 pick (`level sum <= 155`).
    pub fn decide_preview(&mut self, dex: &Dex, html: &str) -> Result<PreviewDecision, String> {
        let preview = decode_preview(html, Vocab::shared()).map_err(|e| e.to_string())?;
        self.decide_preview_roster(dex, preview)
    }

    /// Same as [`Self::decide_preview`], taking an already-decoded [`PreviewRoster`].
    pub fn decide_preview_roster(
        &mut self,
        dex: &Dex,
        preview: PreviewRoster,
    ) -> Result<PreviewDecision, String> {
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

        let cursor = LlogCursor::from_preview(&preview);
        let mut brain = self.build_fresh_brain();
        for line in &cursor.emitted_lines {
            brain.push_line(line);
        }
        self.cursor = Some(cursor);

        let t0 = Instant::now();
        if self.opts.random_driver {
            let picked = random_legal_pick(&self.own_sets, &mut self.rng)?;
            self.picked = Some(picked);
            self.picked_confirmed = true;
            self.brain = Some(brain);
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

        if self.opts.probe_driver {
            match brain.on_request(&req_json) {
                Ok(true) => {
                    belief_info = brain.belief_info();
                }
                Ok(false) => {
                    fallback = Some("preview-no-decision".to_string());
                }
                Err(e) => {
                    fallback = Some(format!("preview-on-request-err:{e}"));
                }
            }
            let picked = random_legal_pick(&self.own_sets, &mut self.rng)?;
            let team_choice = format!("team {}{}{}", picked[0] + 1, picked[1] + 1, picked[2] + 1);
            self.picked = Some(picked);
            self.picked_confirmed = true;
            self.brain = Some(brain);
            return Ok(PreviewDecision {
                my_side,
                foe_name,
                picked,
                agent_choice: Some(team_choice),
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info,
                fallback,
            });
        }

        match brain.on_request(&req_json) {
            Ok(true) => match brain.step_preview(self.opts.preview_iters) {
                Err(e) => {
                    fallback = Some(format!("preview-step-err:{e}"));
                }
                Ok(dec) => {
                    iterations = dec.iterations;
                    agent_choice = dec.choice;
                    root_policy = dec.root_policy;
                    belief_info = dec.belief_info;
                    if dec.fallback.is_some() {
                        fallback = dec.fallback;
                    }
                }
            },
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
        self.brain = Some(brain);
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
    /// incrementally syncs `LLOG` via `castle_wire::{decode_llog, sync_llog}` into the
    /// persistent `ProtocolAgent`, builds the authoritative `|request|` + `ActionTable`,
    /// searches, and returns the verified `<select Name="MOVE">` form value.
    pub fn decide_turn(
        &mut self,
        dex: &Dex,
        form: &TurnForm,
        pdat: Option<&PdatState>,
        llog_html: Option<&str>,
    ) -> Result<TurnDecision, String> {
        let t0 = Instant::now();
        let playable = form.playable_options();
        if playable.is_empty() {
            return Err("no playable options in Castle battle form".to_string());
        }

        // Fast-path: uniform random driver (no search needed).
        if self.opts.random_driver {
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

        self.record_known_max_hp(form);

        let mut protocol_delta = Vec::new();
        let mut protocol_rebuilt = false;
        let mut unrecognized_llog_lines = Vec::new();
        let mut sync_err: Option<String> = None;
        let mut llog_opt: Option<LlogState> = None;
        let expected_turns = form.now_token.trim().parse::<u16>().unwrap_or(0)
            + u16::from(form.phase.is_force_switch());

        if let Some(html) = llog_html {
            if let Some(prev_cursor) = self.cursor.as_ref() {
                let opts = LlogOptions {
                    emit_next_turn_on_tail: !form.phase.is_force_switch(),
                    known_max_hp: self.known_max_hp.clone(),
                };
                match decode_llog(html, self.preview.as_ref(), &opts, Vocab::shared()) {
                    Ok(llog) => {
                        if llog.outcome_banner.is_some() {
                            sync_err = Some("llog-finished".to_string());
                        } else if form.has_now_input && llog.turns_seen > expected_turns {
                            sync_err = Some("llog-ahead-of-form".to_string());
                        } else {
                            match sync_llog(prev_cursor, &llog, form) {
                                Ok(sync) => {
                                    unrecognized_llog_lines = llog.unknown_lines.clone();
                                    if !sync.rebuilt {
                                        if let Some(brain) = self.brain.as_mut() {
                                            for line in &sync.delta_lines {
                                                brain.push_line(line);
                                            }
                                            protocol_delta = sync.delta_lines;
                                        } else {
                                            let mut fresh = self.build_fresh_brain();
                                            for line in &sync.next_cursor.emitted_lines {
                                                fresh.push_line(line);
                                            }
                                            protocol_delta = sync.next_cursor.emitted_lines.clone();
                                            self.brain = Some(fresh);
                                            protocol_rebuilt = true;
                                        }
                                    } else {
                                        let mut fresh = self.build_fresh_brain();
                                        for line in &sync.next_cursor.emitted_lines {
                                            fresh.push_line(line);
                                        }
                                        protocol_delta = sync.next_cursor.emitted_lines.clone();
                                        self.brain = Some(fresh);
                                        protocol_rebuilt = true;
                                    }
                                    self.cursor = Some(sync.next_cursor);
                                    llog_opt = Some(llog);
                                }
                                Err(e) => {
                                    sync_err = Some(sync_err_tag(&e).to_string());
                                }
                            }
                        }
                    }
                    Err(e) => {
                        sync_err = Some(format!("decode-llog-err:{e}"));
                    }
                }
            } else {
                // Mid-game reconnect without prior Team Preview: parse header first so
                // trainer identity, own roster, and visible top-table `max_hp` are verified
                // and applied on the very first poll (no duplicate rebuild on repeat polls).
                match decode_preview(html, Vocab::shared()) {
                    Ok(reconstructed) => {
                        let side = detect_my_side(&reconstructed, &self.bot_name, &self.own_sets);
                        let (own_name, foe_name, own_new) = if side == 0 {
                            (
                                &reconstructed.p1_name,
                                &reconstructed.p2_name,
                                &reconstructed.p1_mons,
                            )
                        } else {
                            (
                                &reconstructed.p2_name,
                                &reconstructed.p1_name,
                                &reconstructed.p2_mons,
                            )
                        };
                        let bn = self.bot_name.trim();
                        let trainer_matches = bn.is_empty()
                            || norm_trainer_compare(own_name) == norm_trainer_compare(bn);
                        if !trainer_matches || self.validate_own_preview(own_new).is_err() {
                            sync_err = Some("llog-identity-mismatch".to_string());
                        } else {
                            let mut prospective_max_hp = self.known_max_hp.clone();
                            record_visible_max_hp(&mut prospective_max_hp, &reconstructed, form);
                            let opts = LlogOptions {
                                emit_next_turn_on_tail: !form.phase.is_force_switch(),
                                known_max_hp: prospective_max_hp.clone(),
                            };
                            match decode_llog(html, Some(&reconstructed), &opts, Vocab::shared()) {
                                Ok(llog) => {
                                    if llog.outcome_banner.is_some() {
                                        sync_err = Some("llog-finished".to_string());
                                    } else if form.has_now_input && llog.turns_seen > expected_turns
                                    {
                                        sync_err = Some("llog-ahead-of-form".to_string());
                                    } else {
                                        let seed_cursor = LlogCursor::from_preview(&reconstructed);
                                        match sync_llog(&seed_cursor, &llog, form) {
                                            Ok(sync) => {
                                                self.my_side = side;
                                                self.foe_name = Some(foe_name.clone());
                                                self.preview = Some(reconstructed);
                                                self.known_max_hp = prospective_max_hp;
                                                unrecognized_llog_lines = llog.unknown_lines.clone();

                                                let mut fresh = self.build_fresh_brain();
                                                for line in &sync.next_cursor.emitted_lines {
                                                    fresh.push_line(line);
                                                }
                                                protocol_delta =
                                                    sync.next_cursor.emitted_lines.clone();
                                                self.brain = Some(fresh);
                                                self.cursor = Some(sync.next_cursor);
                                                protocol_rebuilt = true;
                                                llog_opt = Some(llog);
                                            }
                                            Err(e) => {
                                                sync_err = Some(sync_err_tag(&e).to_string());
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    sync_err = Some(format!("decode-llog-err:{e}"));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        sync_err = Some(format!("decode-llog-err:{e}"));
                    }
                }
            }
        } else {
            sync_err = Some("llog-missing".to_string());
        }

        // Single-option fast path (after syncing LLOG so persistent brain stays completely up to date).
        // In `probe_driver` mode, intentionally run `build_battle_request` + `on_request` even for
        // single-option turns so `Value="A"` auto-moves and last-survivor forced switches are verified.
        if playable.len() == 1 && !self.opts.probe_driver {
            return Ok(TurnDecision {
                form_value: playable[0].value.clone(),
                resolution: "sole-legal-option".to_string(),
                agent_choice: None,
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info: self.brain.as_ref().and_then(|b| b.belief_info()),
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
                form,
                pdat,
                llog_opt.as_ref(),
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

        let (req_json, table) = {
            let Some(brain) = self.brain.as_ref() else {
                return Ok(fallback_turn_decision(
                    playable[0],
                    "no-agent",
                    t0,
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                ));
            };
            match build_battle_request(
                dex,
                self.my_side,
                &self.own_sets,
                own_preview,
                &picked,
                form,
                pdat,
                llog_opt.as_ref(),
                brain.tracker_view(),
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
        let mut owes = match self.brain.as_mut() {
            Some(brain) => brain.on_request(&req_json),
            None => {
                return Ok(fallback_turn_decision(
                    playable[0],
                    "no-agent",
                    t0,
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                ));
            }
        };
        if owes.is_err() && !protocol_rebuilt {
            if let Some(lines_snapshot) = self
                .cursor
                .as_ref()
                .map(|c| c.emitted_lines.clone())
                .filter(|v| !v.is_empty())
            {
                let mut fresh = self.build_fresh_brain();
                for line in &lines_snapshot {
                    fresh.push_line(line);
                }
                owes = fresh.on_request(&req_json);
                self.brain = Some(fresh);
                protocol_rebuilt = true;
            }
        }

        let Some(brain) = self.brain.as_mut() else {
            return Ok(fallback_turn_decision(
                playable[0],
                "no-agent",
                t0,
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
            ));
        };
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
                    belief_info: brain.belief_info(),
                    request_json: Some(req_json),
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                    fallback: Some(format!("on-request-err:{e}")),
                });
            }
        }

        if self.opts.probe_driver {
            let belief_info: Option<Value> = brain.belief_info();
            let mut verified_choices: Vec<(String, String)> = Vec::new();
            let mut seen_vals = std::collections::HashSet::new();
            for (choice, form_val) in &table.bindings {
                if playable.iter().any(|o| o.value == *form_val) && seen_vals.insert(form_val.clone())
                {
                    verified_choices.push((choice.clone(), form_val.clone()));
                }
            }
            if let Some(auto_val) = &table.auto_value {
                if playable.iter().any(|o| o.value == *auto_val)
                    && seen_vals.insert(auto_val.clone())
                {
                    verified_choices.push(("move struggle".to_string(), auto_val.clone()));
                }
            }
            let unmapped: Vec<&str> = playable
                .iter()
                .filter(|o| !seen_vals.contains(&o.value))
                .map(|o| o.value.as_str())
                .collect();
            let (form_value, agent_choice, resolution, fallback) = if verified_choices.is_empty() {
                (
                    playable[0].value.clone(),
                    None,
                    "fallback-first-legal".to_string(),
                    Some("probe-empty-action-table".to_string()),
                )
            } else {
                let idx = self.rng.below(verified_choices.len());
                let (choice, val) = verified_choices[idx].clone();
                let fb = (!unmapped.is_empty())
                    .then(|| format!("probe-unmapped-playable:{}", unmapped.join(",")));
                (val, Some(choice), "probe-driver".to_string(), fb)
            };
            return Ok(TurnDecision {
                form_value,
                resolution,
                agent_choice,
                iterations: 0,
                think_ms: t0.elapsed().as_millis() as u64,
                root_policy: None,
                belief_info,
                request_json: Some(req_json),
                protocol_delta,
                protocol_rebuilt,
                unrecognized_llog_lines,
                fallback,
            });
        }

        let dec = match brain.step_battle(self.opts.adaptive_battle, self.opts.battle_iters) {
            Ok(d) => d,
            Err(e) => {
                return Ok(TurnDecision {
                    form_value: playable[0].value.clone(),
                    resolution: "fallback-first-legal".to_string(),
                    agent_choice: None,
                    iterations: 0,
                    think_ms: t0.elapsed().as_millis() as u64,
                    root_policy: None,
                    belief_info: brain.belief_info(),
                    request_json: Some(req_json),
                    protocol_delta,
                    protocol_rebuilt,
                    unrecognized_llog_lines,
                    fallback: Some(format!("step-err:{e}")),
                });
            }
        };

        let iterations = dec.iterations;
        let agent_choice = dec.choice;
        let root_policy = dec.root_policy;
        let belief_info = dec.belief_info;
        let brain_fallback = dec.fallback;

        let (form_value, resolution, table_fallback) = resolve_choice_with_table(
            &table,
            agent_choice.as_deref(),
            root_policy.as_ref(),
            &playable,
        );
        let fallback = table_fallback.or(brain_fallback);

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

fn record_visible_max_hp(
    known_max_hp: &mut [HashMap<usize, i32>; 2],
    preview: &PreviewRoster,
    form: &TurnForm,
) {
    let rosters = [&preview.p1_mons, &preview.p2_mons];
    for (s, roster) in rosters.iter().enumerate() {
        if let (Some(sp_id), Some(mhp)) = (
            form.active_sides[s].species_id.as_deref(),
            form.active_sides[s].max_hp,
        ) {
            if mhp > 0 {
                if let Some(slot) = roster.iter().position(|m| m.species_id == sp_id) {
                    known_max_hp[s].insert(slot, mhp);
                }
            }
        }
    }
}

fn sync_err_tag(err: &SyncError) -> &'static str {
    match err {
        SyncError::IdentityMismatch(_) => "llog-identity-mismatch",
        SyncError::StaleForForm { .. } => "llog-stale",
        SyncError::Shrunk { .. } => "llog-shrunk",
    }
}

fn recover_picked_slots(
    my_side: usize,
    own_sets: &[PokemonSet],
    own_preview: &[PreviewMon],
    form: &TurnForm,
    pdat: Option<&PdatState>,
    llog: Option<&LlogState>,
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
    if let Some(sp) = form.active_sides[my_side].species_id.as_deref() {
        if let Some(slot) = own_preview.iter().position(|pm| pm.species_id == sp) {
            push_unique(&mut picked_vec, slot);
        }
    }
    if let Some(tr) = llog {
        if let Some(slot) = tr.active_slot[my_side] {
            push_unique(&mut picked_vec, slot);
        }
        for (slot, &app) in tr.appeared[my_side].iter().enumerate() {
            if app {
                push_unique(&mut picked_vec, slot);
            }
        }
    }
    for o in &form.options {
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
    playable: &[&MoveOption],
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
    opt: &MoveOption,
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

pub fn detect_my_side(
    preview: &PreviewRoster,
    bot_name: &str,
    own_sets: &[PokemonSet],
) -> usize {
    let bn = norm_trainer_compare(bot_name);
    let p1_match = !bn.is_empty() && norm_trainer_compare(&preview.p1_name) == bn;
    let p2_match = !bn.is_empty() && norm_trainer_compare(&preview.p2_name) == bn;
    if p1_match && !p2_match {
        return 0;
    }
    if p2_match && !p1_match {
        return 1;
    }
    // Disambiguate by exact roster match if names are identical or blank.
    let score = |mons: &[PreviewMon]| -> usize {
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

pub fn legal_options_json(options: &[MoveOption]) -> Value {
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
            "status": o.status,
        }))
        .collect::<Vec<_>>())
}
