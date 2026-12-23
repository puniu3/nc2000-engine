//! Information-symmetric protocol bot interface (`RandomBot`, `BeliefDagBot`) for `gen2-castle-bot`.
//!
//! All bots in `gen2-castle-bot` consume the same player-visible protocol stream
//! (`push_line` + `choose`), including wait (`owes_choice == false`) and terminal frames.

use gen2_castle_engine::dex_data::{
    hidden_power_from_name, item_from_name, move_from_name, species_from_name, ITEM_NONE,
    MOVE_HIDDENPOWER, MOVE_NONE, MOVE_STRUGGLE, TYPE_FIGHTING,
};
use gen2_castle_engine::{Action, BattleRng, FastRng, MonStatic};
use serde_json::Value;

use crate::belief::{ActionBeliefState, BeliefPool, DEFAULT_REMATCH_SAME_PROB};
use crate::belief_dag::{search_worlds, BeliefDagConfig, OppWorldPolicy};
use crate::is_duct::{search_worlds_is_duct, IsDuctConfig, IsDuctRootDoSession};
use crate::observer::{parse_condition, parse_details, ObservedTurnAction, Observer};
use crate::preview::{
    build_preview_opp_rosters_with_rematch, solve_preview, PreviewConfig, PreviewSliceSession,
    MAX_PREVIEW_CONFIGS,
};
use crate::root_do::RootDoConfig;
use crate::threads::{self, ThreadStats};
use crate::world_builder::{
    build_worlds_from_obs_full, OwnTeamState, WorldBuilderConfig,
};
use serde_json::json;

/// Supported bot policies inside `gen2-castle-bot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotPolicy {
    /// Uniformly random over referee-verified legal actions (`0` fallbacks, `0` illegal actions).
    Random,
    /// Unified `BeliefDag` search over `Observer` + `BeliefPool` + `WorldBuilder` (`S2b`).
    BeliefDag,
}

impl BotPolicy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "random" | "randombot" => Ok(Self::Random),
            "beliefdag" | "belief-dag" | "search" => Ok(Self::BeliefDag),
            other => Err(format!("unknown gen2-castle-bot policy: {other}")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::BeliefDag => "beliefdag",
        }
    }
}

/// Output of one protocol `choose` step.
#[derive(Clone, Debug, PartialEq)]
pub struct BotDecision {
    pub choice: Option<String>,
    pub iters: u32,
    pub fallbacks: u32,
    pub value: f64,
    pub root_policy: Option<Value>,
    pub threads_stats: ThreadStats,
}

/// Uniformly random protocol-level bot seeded deterministically via `FastRng`.
#[derive(Clone, Debug)]
pub struct RandomBot {
    side: usize,
    rng: FastRng,
    lines_seen: u64,
    decisions: u64,
}

impl RandomBot {
    pub fn new(side: usize, seed: u64) -> Self {
        let mixed = seed ^ ((side as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self {
            side,
            rng: FastRng::new(mixed),
            lines_seen: 0,
            decisions: 0,
        }
    }

    #[inline]
    pub fn side(&self) -> usize {
        self.side
    }

    #[inline]
    pub fn lines_seen(&self) -> u64 {
        self.lines_seen
    }

    #[inline]
    pub fn decisions(&self) -> u64 {
        self.decisions
    }

    /// Feed one public protocol line (called on every frame, including wait & terminal frames).
    #[inline]
    pub fn push_line(&mut self, _line: &str) {
        self.lines_seen += 1;
    }

    /// Handle one protocol frame and return a legal choice iff `owes_choice == true`.
    pub fn choose(
        &mut self,
        _raw_request: &Value,
        legal_actions: &[String],
        owes_choice: bool,
    ) -> Result<BotDecision, String> {
        let _ = threads::poll_threads_now();
        if !owes_choice {
            return Ok(BotDecision {
                choice: None,
                iters: 0,
                fallbacks: 0,
                value: 0.5,
                root_policy: None,
                threads_stats: threads::stats(),
            });
        }
        if legal_actions.is_empty() {
            return Err("owes_choice=true with empty legal_actions".to_string());
        }
        let idx = self.rng.random(legal_actions.len() as u32) as usize;
        self.decisions += 1;
        Ok(BotDecision {
            choice: Some(legal_actions[idx].clone()),
            iters: 0,
            fallbacks: 0,
            value: 0.5,
            root_policy: None,
            threads_stats: threads::stats(),
        })
    }
}

/// Search backend inside `BeliefDagBot`.
#[derive(Clone, Copy, Debug)]
pub enum SearchBackend {
    BeliefDag(BeliefDagConfig),
    IsDuct(IsDuctConfig),
}

/// Unified protocol-level search bot (`Observer` + `BeliefPool` + `WorldBuilder` + `BeliefDag`/`IS-DUCT`).
#[derive(Clone, Debug)]
pub struct BeliefDagBot {
    side: usize,
    seed: u64,
    rng: FastRng,
    obs: Observer,
    pool: BeliefPool,
    backend: SearchBackend,
    wb_cfg: WorldBuilderConfig,
    preview_cfg: Option<PreviewConfig>,
    preview_opp_ev: Option<[f64; MAX_PREVIEW_CONFIGS]>,
    auto_stage1_preview_belief: bool,
    own_roster: [Option<MonStatic>; 6],
    /// Maps each own roster slot `0..6` to its 1-based `side.pokemon` index at Team Preview.
    own_preview_req_pos: [usize; 6],
    own_picked: Option<[usize; 3]>,
    own_live_hp: [Option<u16>; 3],
    own_live_pp: [Option<[u8; 4]>; 3],
    /// Maps each brought party index `0..3` to its 1-based Showdown `side.pokemon` index.
    own_party_req_pos: [usize; 3],
    decisions: u64,
    oracle_opp_pick_mask: Option<u32>,
    action_belief: ActionBeliefState,
    pending_turn_pred: Option<(u16, usize, Vec<OppWorldPolicy>)>,
    rematch_obs: Option<Observer>,
    rematch_same_prob: f64,
}

impl BeliefDagBot {
    pub fn new(side: usize, seed: u64) -> Self {
        Self::with_configs(
            side,
            seed,
            BeliefPool::empty(),
            BeliefDagConfig::default(),
            WorldBuilderConfig::default(),
        )
    }

    pub fn with_configs(
        side: usize,
        seed: u64,
        pool: BeliefPool,
        dag_cfg: BeliefDagConfig,
        wb_cfg: WorldBuilderConfig,
    ) -> Self {
        Self::with_backend(side, seed, pool, SearchBackend::BeliefDag(dag_cfg), wb_cfg)
    }

    pub fn with_is_duct_configs(
        side: usize,
        seed: u64,
        pool: BeliefPool,
        duct_cfg: IsDuctConfig,
        wb_cfg: WorldBuilderConfig,
    ) -> Self {
        Self::with_backend(side, seed, pool, SearchBackend::IsDuct(duct_cfg), wb_cfg)
    }

    fn with_backend(
        side: usize,
        seed: u64,
        pool: BeliefPool,
        backend: SearchBackend,
        wb_cfg: WorldBuilderConfig,
    ) -> Self {
        let mixed = seed ^ ((side as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self {
            side: side & 1,
            seed,
            rng: FastRng::new(mixed),
            obs: Observer::new(side & 1),
            pool,
            backend,
            wb_cfg: WorldBuilderConfig {
                k_worlds: wb_cfg.k_worlds.clamp(1, crate::MAX_BAYES_WORLDS),
                ..wb_cfg
            },
            preview_cfg: Some(PreviewConfig::default()),
            preview_opp_ev: None,
            auto_stage1_preview_belief: false,
            own_roster: [None; 6],
            own_preview_req_pos: [1, 2, 3, 4, 5, 6],
            own_picked: None,
            own_live_hp: [None; 3],
            own_live_pp: [None; 3],
            own_party_req_pos: [1, 2, 3],
            decisions: 0,
            oracle_opp_pick_mask: None,
            action_belief: ActionBeliefState::default(),
            pending_turn_pred: None,
            rematch_obs: None,
            rematch_same_prob: DEFAULT_REMATCH_SAME_PROB,
        }
    }

    #[inline]
    pub fn side(&self) -> usize {
        self.side
    }

    #[inline]
    pub fn observer(&self) -> &Observer {
        &self.obs
    }

    #[inline]
    pub fn set_preview_config(&mut self, cfg: Option<PreviewConfig>) {
        self.preview_cfg = cfg;
    }

    #[inline]
    pub fn set_preview_opp_ev(&mut self, ev: Option<[f64; MAX_PREVIEW_CONFIGS]>) {
        self.preview_opp_ev = ev;
    }

    #[inline]
    pub fn set_auto_stage1_preview_belief(&mut self, enabled: bool) {
        self.auto_stage1_preview_belief = enabled;
    }

    #[inline]
    pub fn set_oracle_opp_pick_mask(&mut self, mask: Option<u32>) {
        self.oracle_opp_pick_mask = mask;
    }

    #[inline]
    pub fn set_pool_and_belief_cfg(&mut self, pool: BeliefPool, belief_cfg: crate::belief::BeliefEvalConfig) {
        self.pool = pool;
        self.wb_cfg.belief_cfg = belief_cfg;
    }

    fn flush_pending_action_belief(&mut self) {
        let p_beta = self.wb_cfg.belief_cfg.action_pick_beta;
        let m_beta = self.wb_cfg.belief_cfg.action_move_beta;
        if p_beta <= 0.0 && m_beta <= 0.0 {
            self.pending_turn_pred = None;
            return;
        }
        let Some((pred_turn, opp_act_slot, policies)) = self.pending_turn_pred.take() else {
            return;
        };
        let opp = self.obs.opp_side();
        let obs_act = if self.obs.last_completed_turn == pred_turn {
            self.obs.last_turn_action[opp]
        } else if self.obs.turn == pred_turn {
            self.obs.cur_turn_action[opp]
        } else {
            ObservedTurnAction::None
        };
        if obs_act == ObservedTurnAction::None && self.obs.turn == pred_turn {
            self.pending_turn_pred = Some((pred_turn, opp_act_slot, policies));
            return;
        }
        self.action_belief.update_from_turn(
            &self.obs,
            opp_act_slot,
            &policies,
            obs_act,
            p_beta,
            m_beta,
        );
    }

    #[inline]
    pub fn preview_opp_ev(&self) -> Option<&[f64; MAX_PREVIEW_CONFIGS]> {
        self.preview_opp_ev.as_ref()
    }

    #[inline]
    pub fn push_line(&mut self, line: &str) {
        self.obs.push_line(line);
    }

    /// Enable or disable exact integer HP feed parsing (true for Castle `PS.cgi` and Refuge).
    #[inline]
    pub fn set_exact_hp_feed(&mut self, exact: bool) {
        self.obs.set_exact_hp_feed(exact);
    }

    /// Install a prior-match [`Observer`] for two-hypothesis rematch Bayesian inference.
    pub fn set_rematch_observer(&mut self, prev: Observer, same_prob: f64) {
        if !same_prob.is_finite() || same_prob <= 0.0 || !prev.has_opp_set_evidence() {
            self.rematch_obs = None;
            return;
        }
        self.rematch_obs = Some(prev);
        self.rematch_same_prob = same_prob.clamp(0.0, 1.0);
    }

    /// Parse a prior match's protocol lines (from perspective `prev_side`) and install as
    /// rematch belief prior if it contains opponent set evidence.
    pub fn set_rematch_protocol_lines(&mut self, prev_side: usize, lines: &[String]) -> bool {
        let mut prev = Observer::new(prev_side & 1);
        prev.set_exact_hp_feed(self.obs.cfg.exact_hp_feed);
        prev.push_lines(lines);
        if !prev.has_opp_set_evidence() {
            return false;
        }
        self.set_rematch_observer(prev, DEFAULT_REMATCH_SAME_PROB);
        true
    }

    /// Select the first (most recent) prior-match log in `history` (each from `self.side`'s POV)
    /// whose opponent preview shell matches the current match and has non-empty set evidence,
    /// scanning across at most 8 distinct newer non-matching shells (matching Castle's cap).
    pub fn set_rematch_history_candidates(&mut self, history: &[Vec<String>]) -> bool {
        let cur_opp = &self.obs.opp().roster;
        if cur_opp.is_empty() {
            return false;
        }
        let mut seen_shells: Vec<Vec<crate::observer::MonObs>> = Vec::new();
        for lines in history {
            let mut prev = Observer::new(self.side);
            prev.set_exact_hp_feed(self.obs.cfg.exact_hp_feed);
            prev.push_lines(lines);
            let prev_opp = &prev.opp().roster;
            if prev_opp.is_empty() {
                continue;
            }
            if Observer::match_preview_shell(cur_opp, prev_opp).is_some() {
                if prev.has_opp_set_evidence() && self.obs.try_merge_rematch(&prev).is_some() {
                    self.set_rematch_observer(prev, DEFAULT_REMATCH_SAME_PROB);
                    return true;
                }
                return false;
            }
            if !seen_shells
                .iter()
                .any(|prior| Observer::match_preview_shell(prior, prev_opp).is_some())
            {
                seen_shells.push(prev_opp.clone());
                if seen_shells.len() >= 8 {
                    return false;
                }
            }
        }
        false
    }

    /// True iff a rematch hypothesis is currently installed, matches the public opponent shell,
    /// and has NOT been refuted by current-match deductions.
    pub fn rematch_active(&self) -> bool {
        self.rematch_obs
            .as_ref()
            .is_some_and(|prev| self.obs.try_merge_rematch(prev).is_some())
    }

    #[inline]
    fn rematch_arg(&self) -> Option<(&Observer, f64)> {
        self.rematch_obs
            .as_ref()
            .map(|p| (p, self.rematch_same_prob))
    }

    /// Pre-populate our own roster (3..=6 mons, before Team Preview / battle frames arrive).
    pub fn set_own_roster(&mut self, roster: &[MonStatic]) {
        let mut arr = [MonStatic::default(); 6];
        for (i, m) in roster.iter().take(6).enumerate() {
            self.own_roster[i] = Some(*m);
            self.own_preview_req_pos[i] = i + 1;
            arr[i] = *m;
        }
        if !roster.is_empty() {
            self.obs.ingest_own_roster(&arr);
        }
    }

    /// Update battle search budget and Root Double-Oracle mode in-place.
    pub fn set_battle_budget(&mut self, iterations: u32, use_root_do: bool) {
        if let SearchBackend::IsDuct(ref mut cfg) = self.backend {
            cfg.iterations = iterations.max(1);
            cfg.max_tt_nodes = (iterations as usize).clamp(72_000, 524_288);
            cfg.use_root_do = use_root_do;
        }
    }

    /// Update Team Preview Stage-2 budget in-place.
    pub fn set_preview_budget(&mut self, stage2_iters: u32) {
        if let Some(ref mut pcfg) = self.preview_cfg {
            pcfg.stage2_iters = stage2_iters;
        }
    }

    /// Map a legacy/wall-clock preview iteration budget (e.g. `720_000` in prod, `16`–`200` in
    /// unit tests) onto our speed-matched Multi-World Bayesian RM+ Preview parameters.
    pub fn set_preview_budget_scaled(&mut self, preview_iters: u32) {
        if let Some(ref mut pcfg) = self.preview_cfg {
            if preview_iters >= 1_200_000 {
                // High-throughput multi-core production profile (verified +27.9 Elo on A-v5)
                pcfg.k_worlds = 8;
                pcfg.stage2_top_k = 18;
                pcfg.stage2_iters = 4_000;
                pcfg.do_guard_rounds = 2;
            } else if preview_iters >= 500_000 {
                // Classic 720k-equivalent production profile
                pcfg.k_worlds = 6;
                pcfg.stage2_top_k = 16;
                pcfg.stage2_iters = 2_400;
                pcfg.do_guard_rounds = 2;
            } else if preview_iters <= 2_000 {
                // Fast smoke/unit test budget: Stage-1 exact 60x60 LP (instant, deterministic)
                pcfg.k_worlds = 4;
                pcfg.stage2_top_k = 8;
                pcfg.stage2_iters = 0;
                pcfg.do_guard_rounds = 0;
            } else {
                pcfg.k_worlds = 4;
                pcfg.stage2_top_k = 12;
                pcfg.stage2_iters = (preview_iters / 250).clamp(120, 2_000);
                pcfg.do_guard_rounds = 1;
            }
        }
    }

    /// Compact JSON telemetry snapshot of current belief & observer state.
    pub fn belief_info_json(&self) -> Value {
        let opp = self.obs.opp();
        let own = self.obs.own();
        let mut matching_shells = 0usize;
        let rematch_active = self.rematch_active();
        if let Some(own_team) = self.build_own_team_state() {
            let (bel, _, _) = build_worlds_from_obs_full(
                &self.obs,
                self.rematch_arg(),
                &self.pool,
                &own_team,
                self.preview_opp_ev.as_ref(),
                None,
                &self.wb_cfg,
            );
            matching_shells = bel.matching_shells;
        }
        let mut obj = serde_json::Map::new();
        obj.insert("turn".into(), json!(self.obs.turn));
        obj.insert("side".into(), json!(self.side));
        obj.insert("opp_roster_len".into(), json!(opp.roster.len()));
        obj.insert("opp_revealed".into(), json!(opp.revealed_count()));
        obj.insert("opp_legal_picks".into(), json!(opp.legal_pick_count()));
        obj.insert("own_alive".into(), json!(own.alive_count()));
        obj.insert("opp_alive".into(), json!(opp.alive_count()));
        obj.insert("matching_shells".into(), json!(matching_shells));
        obj.insert("out_of_scope".into(), json!(self.obs.out_of_scope));
        obj.insert("deduction_conflicts".into(), json!(self.obs.deduction_conflicts));
        if rematch_active {
            obj.insert("rematch_active".into(), Value::Bool(true));
        }
        Value::Object(obj)
    }

    /// Begin a chunked slice-invariant battle or preview search session for
    /// non-blocking WASM Web Workers, position analysis, or interactive progress UIs.
    pub fn begin_root_do_session(
        &mut self,
        raw_request: &Value,
        legal_actions: &[String],
        battle_iters: u32,
    ) -> Result<BattleSliceSession, String> {
        let _ = threads::poll_threads_now();
        self.ingest_own_request_team(raw_request);

        if legal_actions.is_empty() {
            return Err("begin_root_do_session called with empty legal_actions".to_string());
        }
        let is_preview = raw_request
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || legal_actions[0].starts_with("team ");

        if legal_actions.len() == 1 || self.obs.out_of_scope {
            let dec = self.choose(raw_request, legal_actions, true)?;
            return Ok(BattleSliceSession::Immediate {
                decision: Some(dec),
                is_preview,
            });
        }

        if is_preview {
            if let Some(pcfg) = self.preview_cfg {
                if self.own_roster.iter().all(Option::is_some) {
                    let own_r = [
                        self.own_roster[0].unwrap(),
                        self.own_roster[1].unwrap(),
                        self.own_roster[2].unwrap(),
                        self.own_roster[3].unwrap(),
                        self.own_roster[4].unwrap(),
                        self.own_roster[5].unwrap(),
                    ];
                    let opp_ws = build_preview_opp_rosters_with_rematch(
                        &self.obs,
                        self.rematch_arg(),
                        &self.pool,
                        &own_r,
                        pcfg.k_worlds,
                        &self.wb_cfg.belief_cfg,
                    );
                    if !opp_ws.is_empty() {
                        let pseed = self
                            .seed
                            .wrapping_add(self.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let session = PreviewSliceSession::new(&own_r, &opp_ws, &pcfg, pseed);
                        self.decisions += 1;
                        return Ok(BattleSliceSession::Preview {
                            session: Box::new(session),
                            own_preview_req_pos: self.own_preview_req_pos,
                            legal_actions: legal_actions.to_vec(),
                            finished_opp_ev: None,
                        });
                    }
                }
            }
            let dec = self.choose(raw_request, legal_actions, true)?;
            return Ok(BattleSliceSession::Immediate {
                decision: Some(dec),
                is_preview: true,
            });
        }

        if let (SearchBackend::IsDuct(base_cfg), Some(own_team)) =
            (self.backend, self.build_own_team_state())
        {
            if self.preview_opp_ev.is_none()
                && self.auto_stage1_preview_belief
                && own_team.roster.iter().all(|m| m.species != 0)
                && self.obs.opp().roster.len() == 6
            {
                let s1_cfg = PreviewConfig {
                    leaf_kind: base_cfg.leaf_kind,
                    k_worlds: 4,
                    stage2_iters: 0,
                    ..PreviewConfig::default()
                };
                let opp_ws = build_preview_opp_rosters_with_rematch(
                    &self.obs,
                    self.rematch_arg(),
                    &self.pool,
                    &own_team.roster,
                    s1_cfg.k_worlds,
                    &self.wb_cfg.belief_cfg,
                );
                if !opp_ws.is_empty() {
                    let sol = solve_preview(&own_team.roster, &opp_ws, &s1_cfg, self.seed);
                    self.preview_opp_ev = Some(sol.opp_ev60);
                }
            }
            self.flush_pending_action_belief();
            if let Some(m) = self.oracle_opp_pick_mask {
                self.obs.sides[self.side ^ 1].legal_pick_mask = m;
            }
            let ab_ref = if self.wb_cfg.belief_cfg.action_pick_beta > 0.0
                || self.wb_cfg.belief_cfg.action_move_beta > 0.0
            {
                Some(&self.action_belief)
            } else {
                None
            };
            let (_bel, worlds, _) = build_worlds_from_obs_full(
                &self.obs,
                self.rematch_arg(),
                &self.pool,
                &own_team,
                self.preview_opp_ev.as_ref(),
                ab_ref,
                &self.wb_cfg,
            );
            if !worlds.particles.is_empty() {
                let mut cfg = base_cfg;
                cfg.iterations = battle_iters.max(1);
                cfg.max_tt_nodes = (cfg.iterations as usize).clamp(72_000, 262_144);
                let turn_seed = self
                    .seed
                    .wrapping_add(self.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let do_cfg = RootDoConfig::for_budget(cfg.iterations);
                let active_pi = worlds.particles[0].state.active_idx(self.side);
                let session = IsDuctRootDoSession::new(&worlds, self.side, &cfg, turn_seed, do_cfg);
                self.decisions += 1;
                return Ok(BattleSliceSession::Active {
                    session: Box::new(session),
                    target_iters: cfg.iterations,
                    own_team,
                    active_pi,
                    legal_actions: legal_actions.to_vec(),
                    own_party_req_pos: self.own_party_req_pos,
                    side: self.side,
                });
            }
        }

        let dec = self.choose(raw_request, legal_actions, true)?;
        Ok(BattleSliceSession::Immediate {
            decision: Some(dec),
            is_preview,
        })
    }

    /// Expose own built [`OwnTeamState`] for external analyzers (`EvalAnalyzer`).
    pub fn own_team_state(&self) -> Option<OwnTeamState> {
        self.build_own_team_state()
    }

    /// Expose own `1`-based Showdown preview positions (`0..6`).
    #[inline]
    pub fn own_preview_req_pos(&self) -> [usize; 6] {
        self.own_preview_req_pos
    }

    /// Expose own `1`-based Showdown party positions (`0..3`).
    #[inline]
    pub fn own_party_req_pos(&self) -> [usize; 3] {
        self.own_party_req_pos
    }

    /// Expose the active [`BeliefPool`] and [`WorldBuilderConfig`] for external analyzers.
    #[inline]
    pub fn belief_pool(&self) -> &BeliefPool {
        &self.pool
    }

    #[inline]
    pub fn world_builder_cfg(&self) -> &WorldBuilderConfig {
        &self.wb_cfg
    }

    /// Ingest a raw request JSON into the observer and own team state without searching.
    pub fn ingest_request_only(&mut self, raw_request: &Value) {
        self.ingest_own_request_team(raw_request);
    }

    fn ingest_own_request_team(&mut self, req: &Value) {
        self.obs.ingest_own_request(req);
        let Some(pokes) = req.pointer("/side/pokemon").and_then(Value::as_array) else {
            return;
        };
        let is_preview = req
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut picked_slots: Vec<(usize, usize, Option<u16>)> = Vec::with_capacity(3);
        let mut active_party_slot: Option<usize> = None;

        for (req_idx, p) in pokes.iter().enumerate() {
            let Some(details) = p.get("details").and_then(Value::as_str) else {
                continue;
            };
            let (sp_name, level, gender) = parse_details(details);
            let Some(species) = species_from_name(sp_name) else {
                continue;
            };
            let ident_name = p
                .get("ident")
                .and_then(Value::as_str)
                .and_then(|s| s.split_once(": ").map(|x| x.1))
                .unwrap_or(sp_name);
            let (cur_hp, max_hp) = p
                .get("condition")
                .and_then(Value::as_str)
                .map(parse_condition)
                .unwrap_or_default();
            let max_hp = max_hp.unwrap_or(0);

            let stats = ["atk", "def", "spa", "spd", "spe"].map(|key| {
                p.get("stats")
                    .and_then(|st| st.get(key))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u16
            });

            let mut moves = [MOVE_NONE; 4];
            let mut explicit_hp = false;
            let mut hp_type = TYPE_FIGHTING;
            let mut hp_power = 70;
            if let Some(mvs) = p.get("moves").and_then(Value::as_array) {
                for (mi, mv) in mvs.iter().take(4).enumerate() {
                    if let Some(ms) = mv.as_str() {
                        if let Some(mid) = move_from_name(ms) {
                            moves[mi] = mid;
                            if mid == MOVE_HIDDENPOWER {
                                if let Some((ty, power)) = hidden_power_from_name(ms) {
                                    explicit_hp = true;
                                    hp_type = ty;
                                    hp_power = power.unwrap_or(70);
                                }
                            }
                        }
                    }
                }
            }

            let item = p
                .get("item")
                .and_then(Value::as_str)
                .and_then(item_from_name)
                .unwrap_or(ITEM_NONE);

            let roster_slot = self
                .obs
                .own()
                .find_slot(ident_name, Some(sp_name))
                .or_else(|| {
                    (0..6).find(|&i| {
                        self.own_roster[i]
                            .map(|m| m.species == species && m.level() == level)
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(req_idx.min(5));

            if max_hp > 0 && stats[4] > 0 && roster_slot < 6 {
                let mut happiness = 255u8;
                if let Some(existing) = self.own_roster[roster_slot] {
                    if existing.species == species && existing.level() == level {
                        happiness = existing.happiness;
                        if !explicit_hp {
                            hp_type = existing.hp_type();
                            hp_power = existing.hp_power;
                        }
                    }
                }
                let mon = MonStatic::new(
                    species, level, max_hp, stats, moves, item, gender, hp_type, hp_power,
                    happiness,
                );
                self.own_roster[roster_slot] = Some(mon);
                if is_preview {
                    self.own_preview_req_pos[roster_slot] = req_idx + 1;
                }
            }

            if !is_preview && pokes.len() <= 3 && roster_slot < 6 {
                if p.get("active").and_then(Value::as_bool).unwrap_or(false) {
                    active_party_slot = Some(picked_slots.len());
                }
                picked_slots.push((roster_slot, req_idx + 1, cur_hp));
            }
        }

        if !is_preview && picked_slots.len() == 3 {
            if let Some(existing) = self.own_picked {
                // Keep stable party slot indices (`0..3`) matching our first battle turn while updating live HP/req_pos
                for (r_slot, req_pos, hp_opt) in &picked_slots {
                    if let Some(pi) = existing.iter().position(|&x| x == *r_slot) {
                        self.own_party_req_pos[pi] = *req_pos;
                        self.own_live_hp[pi] = *hp_opt;
                    }
                }
            } else {
                self.own_picked = Some([picked_slots[0].0, picked_slots[1].0, picked_slots[2].0]);
                for (pi, &(_, req_pos, hp_opt)) in picked_slots.iter().enumerate() {
                    self.own_party_req_pos[pi] = req_pos;
                    self.own_live_hp[pi] = hp_opt;
                }
            }

            // Update active mon exact live PP from `active[0].moves`
            if let (Some(existing), Some(act_moves)) = (
                self.own_picked,
                req.pointer("/active/0/moves").and_then(Value::as_array),
            ) {
                let act_pi = active_party_slot
                    .and_then(|ps| existing.iter().position(|&r| r == picked_slots[ps].0))
                    .unwrap_or(0);
                if let Some(act_mon) = self.own_roster[existing[act_pi]] {
                    let mut pps = self.own_live_pp[act_pi].unwrap_or_else(|| {
                        let mut d = [0u8; 4];
                        for i in 0..4 {
                            d[i] = gen2_castle_engine::dex_data::MOVE_TABLE[act_mon.moves[i] as usize]
                                .max_pp;
                        }
                        d
                    });
                    for mv in act_moves {
                        if let (Some(id_s), Some(pp_v)) = (
                            mv.get("id").and_then(Value::as_str),
                            mv.get("pp").and_then(Value::as_u64),
                        ) {
                            if let Some(mid) = move_from_name(id_s) {
                                for s in 0..4 {
                                    if act_mon.moves[s] == mid {
                                        pps[s] = pp_v.min(64) as u8;
                                    }
                                }
                            }
                        }
                    }
                    self.own_live_pp[act_pi] = Some(pps);
                }
            }
        }
    }

    fn build_own_team_state(&self) -> Option<OwnTeamState> {
        let picked = self.own_picked?;
        let mut roster = [MonStatic::default(); 6];
        for i in 0..6 {
            if let Some(m) = self.own_roster[i] {
                roster[i] = m;
            }
        }
        // On a mid-battle join, `0 fnt` omits max HP. Keep the slot for
        // switch numbering, but only surviving party members need a full set.
        for (pi, &slot) in picked.iter().enumerate() {
            if roster[slot].species == 0 && self.own_live_hp[pi] != Some(0) {
                return None;
            }
        }
        let mut own = OwnTeamState::from_roster_and_pick(roster, picked);
        own.live_hp = self.own_live_hp;
        own.live_pp = self.own_live_pp;
        Some(own)
    }

    /// Translate an engine `Action` into an exact referee-verified string in `legal_actions`.
    fn match_action_to_legal(
        &self,
        act: Action,
        own_team: &OwnTeamState,
        active_party_idx: usize,
        legal_actions: &[String],
    ) -> Option<String> {
        if act.is_switch() {
            let target_pi = act.switch_target();
            if target_pi < 3 {
                let req_pos = self.own_party_req_pos[target_pi];
                let exact = format!("switch {req_pos}");
                if let Some(found) = legal_actions.iter().find(|a| a.eq_ignore_ascii_case(&exact)) {
                    return Some(found.clone());
                }
            }
            return None;
        }
        if act == Action::FIGHT {
            if let Some(found) = legal_actions
                .iter()
                .find(|a| a.eq_ignore_ascii_case("move struggle"))
            {
                return Some(found.clone());
            }
            let mut moves = legal_actions.iter().filter(|a| a.starts_with("move "));
            let first = moves.next()?;
            return moves.next().is_none().then(|| first.clone());
        }
        if act.0 < 4 && active_party_idx < 3 {
            let slot = act.0 as usize;
            let mon = own_team.roster[own_team.picked[active_party_idx]];
            let mid = mon.moves[slot];
            if mid != MOVE_NONE {
                for cand in legal_actions {
                    let Some(rest) = cand.strip_prefix("move ") else {
                        continue;
                    };
                    if let Ok(num) = rest.trim().parse::<usize>() {
                        if num == slot + 1 {
                            return Some(cand.clone());
                        }
                    } else if let Some(cid) = move_from_name(rest) {
                        if cid == mid {
                            return Some(cand.clone());
                        }
                    } else if mid == MOVE_STRUGGLE && rest.eq_ignore_ascii_case("struggle") {
                        return Some(cand.clone());
                    }
                }
            }
        }
        None
    }

    /// Parse 3 1-based slot numbers from `"team 123"` or `"team 1, 2, 3"`.
    fn parse_preview_action_digits(action: &str) -> Option<[usize; 3]> {
        let rest = action.strip_prefix("team ")?.trim();
        let nums: Vec<usize> = if rest.len() == 3 && rest.bytes().all(|b| b.is_ascii_digit()) {
            rest.bytes().map(|b| (b - b'0') as usize).collect()
        } else {
            rest.split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse::<usize>().ok())
                .collect()
        };
        if nums.len() == 3 {
            Some([nums[0], nums[1], nums[2]])
        } else {
            None
        }
    }

    /// Match a canonical `PreviewPick` (`picked = [lead, b0, b1]` in roster indices) against
    /// `legal_actions` (`"team d1d2d3"` or `"team d1, d2, d3"`), honoring `own_preview_req_pos`
    /// and unordered bench order.
    fn match_preview_to_legal(
        &self,
        picked: [usize; 3],
        legal_actions: &[String],
    ) -> Option<String> {
        let d0 = self.own_preview_req_pos[picked[0]];
        let d1 = self.own_preview_req_pos[picked[1]];
        let d2 = self.own_preview_req_pos[picked[2]];
        legal_actions
            .iter()
            .find(|a| {
                Self::parse_preview_action_digits(a)
                    .map(|[a0, a1, a2]| a0 == d0 && ((a1 == d1 && a2 == d2) || (a1 == d2 && a2 == d1)))
                    .unwrap_or(false)
            })
            .cloned()
    }

    /// Handle one protocol frame and return a legal choice iff `owes_choice == true`.
    pub fn choose(
        &mut self,
        raw_request: &Value,
        legal_actions: &[String],
        owes_choice: bool,
    ) -> Result<BotDecision, String> {
        let _ = threads::poll_threads_now();
        self.ingest_own_request_team(raw_request);

        if !owes_choice {
            return Ok(BotDecision {
                choice: None,
                iters: 0,
                fallbacks: 0,
                value: 0.5,
                root_policy: None,
                threads_stats: threads::stats(),
            });
        }
        if legal_actions.is_empty() {
            return Err("owes_choice=true with empty legal_actions".to_string());
        }
        if legal_actions.len() == 1 {
            self.decisions += 1;
            return Ok(BotDecision {
                choice: Some(legal_actions[0].clone()),
                iters: 0,
                fallbacks: 0,
                value: 0.5,
                root_policy: None,
                threads_stats: threads::stats(),
            });
        }

        let is_preview = raw_request
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || legal_actions[0].starts_with("team ");

        if is_preview && !self.obs.out_of_scope {
            if let Some(pcfg) = self.preview_cfg {
                if self.own_roster.iter().all(Option::is_some) {
                    let own_r = [
                        self.own_roster[0].unwrap(),
                        self.own_roster[1].unwrap(),
                        self.own_roster[2].unwrap(),
                        self.own_roster[3].unwrap(),
                        self.own_roster[4].unwrap(),
                        self.own_roster[5].unwrap(),
                    ];
                    let opp_ws = build_preview_opp_rosters_with_rematch(
                        &self.obs,
                        self.rematch_arg(),
                        &self.pool,
                        &own_r,
                        pcfg.k_worlds,
                        &self.wb_cfg.belief_cfg,
                    );
                    if !opp_ws.is_empty() {
                        let pseed = self
                            .seed
                            .wrapping_add(self.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        let sol = solve_preview(&own_r, &opp_ws, &pcfg, pseed);
                        self.preview_opp_ev = Some(sol.opp_ev60);
                        let iters_u32 = sol.stage2_sims.min(u32::MAX as u64) as u32;
                        let rp = build_preview_root_policy_json(&sol, &self.own_preview_req_pos, iters_u32);
                        if let Some(found) =
                            self.match_preview_to_legal(sol.chosen_pick.picked, legal_actions)
                        {
                            self.decisions += 1;
                            return Ok(BotDecision {
                                choice: Some(found),
                                iters: iters_u32,
                                fallbacks: 0,
                                value: sol.value.clamp(0.0, 1.0),
                                root_policy: Some(rp),
                                threads_stats: threads::stats(),
                            });
                        }
                        // Fallback within preview ranking
                        let mut order: Vec<usize> = (0..sol.own_configs.len()).collect();
                        order.sort_by(|&a, &b| {
                            sol.play_strat[b]
                                .total_cmp(&sol.play_strat[a])
                                .then_with(|| sol.own_strat[b].total_cmp(&sol.own_strat[a]))
                        });
                        for idx in order {
                            if let Some(found) = self.match_preview_to_legal(
                                sol.own_configs[idx].picked,
                                legal_actions,
                            ) {
                                self.decisions += 1;
                                return Ok(BotDecision {
                                    choice: Some(found),
                                    iters: iters_u32,
                                    fallbacks: 0,
                                    value: sol.value.clamp(0.0, 1.0),
                                    root_policy: Some(rp),
                                    threads_stats: threads::stats(),
                                });
                            }
                        }
                    }
                }
            }
        }

        if !is_preview && !self.obs.out_of_scope {
            if let Some(own_team) = self.build_own_team_state() {
                if self.preview_opp_ev.is_none()
                    && self.auto_stage1_preview_belief
                    && own_team.roster.iter().all(|m| m.species != 0)
                    && self.obs.opp().roster.len() == 6
                {
                    let base_leaf = match self.backend {
                        SearchBackend::BeliefDag(ref c) => c.leaf_kind,
                        SearchBackend::IsDuct(ref c) => c.leaf_kind,
                    };
                    let s1_cfg = PreviewConfig {
                        leaf_kind: base_leaf,
                        k_worlds: 4,
                        stage2_iters: 0,
                        ..PreviewConfig::default()
                    };
                    let opp_ws = build_preview_opp_rosters_with_rematch(
                        &self.obs,
                        self.rematch_arg(),
                        &self.pool,
                        &own_team.roster,
                        s1_cfg.k_worlds,
                        &self.wb_cfg.belief_cfg,
                    );
                    if !opp_ws.is_empty() {
                        let sol = solve_preview(&own_team.roster, &opp_ws, &s1_cfg, self.seed);
                        self.preview_opp_ev = Some(sol.opp_ev60);
                    }
                }
                self.flush_pending_action_belief();
                if let Some(m) = self.oracle_opp_pick_mask {
                    self.obs.sides[self.side ^ 1].legal_pick_mask = m;
                }
                let ab_ref = if self.wb_cfg.belief_cfg.action_pick_beta > 0.0
                    || self.wb_cfg.belief_cfg.action_move_beta > 0.0
                {
                    Some(&self.action_belief)
                } else {
                    None
                };
                let (_bel, worlds, _) = build_worlds_from_obs_full(
                    &self.obs,
                    self.rematch_arg(),
                    &self.pool,
                    &own_team,
                    self.preview_opp_ev.as_ref(),
                    ab_ref,
                    &self.wb_cfg,
                );
                if !worlds.particles.is_empty() {
                    let turn_seed = self
                        .seed
                        .wrapping_add(self.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let res = match self.backend {
                        SearchBackend::BeliefDag(ref cfg) => {
                            search_worlds(&worlds, self.side, cfg, turn_seed)
                        }
                        SearchBackend::IsDuct(ref cfg) => {
                            search_worlds_is_duct(&worlds, self.side, cfg, turn_seed)
                        }
                    };
                    if !res.opp_world_policies.is_empty() && self.obs.turn > 0 {
                        if let Some(opp_act_slot) = self.obs.opp().active_slot {
                            self.pending_turn_pred =
                                Some((self.obs.turn, opp_act_slot, res.opp_world_policies.clone()));
                        }
                    }
                    let active_pi = worlds.particles[0].state.active_idx(self.side);
                    let rp = build_battle_root_policy_json(
                        &res,
                        &own_team,
                        active_pi,
                        self.own_party_req_pos,
                        legal_actions,
                    );

                    // 1. Primary: chosen equilibrium action
                    if let Some(matched) =
                        self.match_action_to_legal(res.chosen_action, &own_team, active_pi, legal_actions)
                    {
                        self.decisions += 1;
                        return Ok(BotDecision {
                            choice: Some(matched),
                            iters: res.nodes_expanded as u32,
                            fallbacks: 0,
                            value: res.value.clamp(0.0, 1.0),
                            root_policy: Some(rp),
                            threads_stats: res.threads_stats,
                        });
                    }
                    // 2. Fallback within search ranking (highest play_policy -> highest security)
                    let mut order: Vec<usize> = (0..res.own_actions.len()).collect();
                    order.sort_by(|&a, &b| {
                        res.play_policy[b]
                            .total_cmp(&res.play_policy[a])
                            .then_with(|| res.action_security[b].total_cmp(&res.action_security[a]))
                    });
                    for idx in order {
                        if let Some(matched) = self.match_action_to_legal(
                            res.own_actions[idx],
                            &own_team,
                            active_pi,
                            legal_actions,
                        ) {
                            self.decisions += 1;
                            return Ok(BotDecision {
                                choice: Some(matched),
                                iters: res.nodes_expanded as u32,
                                fallbacks: 0,
                                value: res.value.clamp(0.0, 1.0),
                                root_policy: Some(rp),
                                threads_stats: res.threads_stats,
                            });
                        }
                    }
                }
            }
        }

        // Intentional random preview (when preview solver is explicitly disabled) vs.
        // deterministic 1-ply physics fallback (out-of-scope moves or search unavailable).
        let is_fallback = !is_preview || self.preview_cfg.is_some() || self.obs.out_of_scope;
        let chosen = if is_preview && self.preview_cfg.is_none() && !self.obs.out_of_scope {
            let idx = self.rng.random(legal_actions.len() as u32) as usize;
            legal_actions[idx].clone()
        } else {
            crate::fallback::choose_out_of_scope_fallback(
                &self.obs,
                &self.own_roster,
                &self.own_preview_req_pos,
                self.own_picked,
                &self.own_live_hp,
                &self.own_party_req_pos,
                raw_request,
                legal_actions,
            )
            .unwrap_or_else(|| {
                let idx = self.rng.random(legal_actions.len() as u32) as usize;
                legal_actions[idx].clone()
            })
        };
        self.decisions += 1;
        Ok(BotDecision {
            choice: Some(chosen),
            iters: 0,
            fallbacks: u32::from(is_fallback),
            value: 0.5,
            root_policy: None,
            threads_stats: threads::stats(),
        })
    }
}

/// Extract verified Showdown legal action strings and `owes_choice` directly from a raw
/// Showdown `|request|` JSON object (`teamPreview`, `forceSwitch`, `active`, or `wait`).
pub fn extract_legal_actions_from_request(req: &Value) -> (Vec<String>, bool) {
    if req.get("wait").and_then(Value::as_bool).unwrap_or(false) {
        return (Vec::new(), false);
    }
    let pokes = req
        .pointer("/side/pokemon")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if req
        .get("teamPreview")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let n = pokes.len();
        let levels: Vec<u16> = pokes
            .iter()
            .map(|p| {
                p.get("details")
                    .and_then(Value::as_str)
                    .map(|d| parse_details(d).1 as u16)
                    .unwrap_or(50)
            })
            .collect();
        let mut out = Vec::new();
        if n >= 3 {
            for a in 0..n {
                for b in 0..n {
                    if b == a {
                        continue;
                    }
                    for c in (b + 1)..n {
                        if c == a {
                            continue;
                        }
                        if levels[a] + levels[b] + levels[c] <= 155 {
                            out.push(format!("team {}{}{}", a + 1, b + 1, c + 1));
                        }
                    }
                }
            }
        }
        return (out.clone(), !out.is_empty());
    }

    let mut out = Vec::new();
    let is_force_switch = req
        .get("forceSwitch")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if is_force_switch {
        for (i, p) in pokes.iter().enumerate() {
            let active = p.get("active").and_then(Value::as_bool).unwrap_or(false);
            let cond = p.get("condition").and_then(Value::as_str).unwrap_or("");
            let fainted = cond.contains("fnt") || cond.starts_with("0/");
            if !active && !fainted {
                out.push(format!("switch {}", i + 1));
            }
        }
        return (out.clone(), !out.is_empty());
    }

    if let Some(act) = req
        .get("active")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        let trapped = act.get("trapped").and_then(Value::as_bool).unwrap_or(false);
        if let Some(moves) = act.get("moves").and_then(Value::as_array) {
            for (mi, mv) in moves.iter().enumerate() {
                let disabled = mv.get("disabled").and_then(Value::as_bool).unwrap_or(false)
                    || mv
                        .get("disabled")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty());
                if !disabled {
                    if let Some(id) = mv.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
                    {
                        out.push(format!("move {id}"));
                    } else {
                        out.push(format!("move {}", mi + 1));
                    }
                }
            }
        }
        if !trapped {
            for (i, p) in pokes.iter().enumerate() {
                let active = p.get("active").and_then(Value::as_bool).unwrap_or(false);
                let cond = p.get("condition").and_then(Value::as_str).unwrap_or("");
                let fainted = cond.contains("fnt") || cond.starts_with("0/");
                if !active && !fainted {
                    out.push(format!("switch {}", i + 1));
                }
            }
        }
        return (out.clone(), !out.is_empty());
    }

    (Vec::new(), false)
}

/// Chunked slice-invariant battle or preview search session for WASM/CLI hosts.
pub enum BattleSliceSession {
    Immediate {
        decision: Option<BotDecision>,
        is_preview: bool,
    },
    Preview {
        session: Box<PreviewSliceSession>,
        own_preview_req_pos: [usize; 6],
        legal_actions: Vec<String>,
        finished_opp_ev: Option<[f64; MAX_PREVIEW_CONFIGS]>,
    },
    Active {
        session: Box<IsDuctRootDoSession>,
        target_iters: u32,
        own_team: OwnTeamState,
        active_pi: usize,
        legal_actions: Vec<String>,
        own_party_req_pos: [usize; 3],
        side: usize,
    },
}

impl BattleSliceSession {
    #[inline]
    pub fn is_done(&self) -> bool {
        match self {
            Self::Immediate { decision, .. } => decision.is_none(),
            Self::Preview { session, .. } => session.is_done(),
            Self::Active { session, .. } => session.is_done(),
        }
    }

    #[inline]
    pub fn is_preview(&self) -> bool {
        match self {
            Self::Immediate { is_preview, .. } => *is_preview,
            Self::Preview { .. } => true,
            Self::Active { .. } => false,
        }
    }

    #[inline]
    pub fn iterations_done(&self) -> u32 {
        match self {
            Self::Immediate { decision: Some(d), .. } => d.iters,
            Self::Immediate { decision: None, .. } => 0,
            Self::Preview { session, .. } => session.sims_done(),
            Self::Active { session, .. } => session.iterations(),
        }
    }

    #[inline]
    pub fn target_iterations(&self) -> u32 {
        match self {
            Self::Immediate { decision: Some(d), .. } => d.iters,
            Self::Immediate { decision: None, .. } => 0,
            Self::Preview { session, .. } => session.target_sims(),
            Self::Active { target_iters, .. } => *target_iters,
        }
    }

    /// Take the opponent equilibrium preview EV computed when a [`Self::Preview`] session
    /// completes so the parent [`BeliefDagBot`] can retain it for subsequent battle belief.
    pub fn take_preview_opp_ev(&mut self) -> Option<[f64; MAX_PREVIEW_CONFIGS]> {
        match self {
            Self::Preview { finished_opp_ev, .. } => finished_opp_ev.take(),
            _ => None,
        }
    }

    /// Borrow the underlying [`PreviewSliceSession`] for external multi-worker execution.
    pub fn preview_session_mut(&mut self) -> Option<&mut PreviewSliceSession> {
        match self {
            Self::Preview { session, .. } => Some(session),
            _ => None,
        }
    }

    /// Borrow the underlying [`IsDuctRootDoSession`] for external multi-worker execution.
    pub fn battle_session_mut(&mut self) -> Option<&mut IsDuctRootDoSession> {
        match self {
            Self::Active { session, .. } => Some(session),
            _ => None,
        }
    }

    /// Finalize into a [`BotDecision`] without running more simulations once `is_done()` is true.
    pub fn finalize_if_done(&mut self) -> Option<BotDecision> {
        if self.is_done() {
            self.step(1)
        } else {
            None
        }
    }

    /// Advance search by up to `slice_iters` simulations. Returns `Some(BotDecision)` once complete.
    pub fn step(&mut self, slice_iters: u32) -> Option<BotDecision> {
        match self {
            Self::Immediate { decision, .. } => decision.take(),
            Self::Preview {
                session,
                own_preview_req_pos,
                legal_actions,
                finished_opp_ev,
            } => {
                if !session.is_done() {
                    session.step(slice_iters.max(1));
                }
                if !session.is_done() {
                    return None;
                }
                let sol = session.solution()?;
                *finished_opp_ev = Some(sol.opp_ev60);
                let iters_u32 = sol.stage2_sims.min(u32::MAX as u64) as u32;
                let rp = build_preview_root_policy_json(sol, own_preview_req_pos, iters_u32);
                let match_pick = |picked: [usize; 3]| -> Option<String> {
                    let d0 = own_preview_req_pos[picked[0]];
                    let d1 = own_preview_req_pos[picked[1]];
                    let d2 = own_preview_req_pos[picked[2]];
                    legal_actions
                        .iter()
                        .find(|a| {
                            BeliefDagBot::parse_preview_action_digits(a)
                                .map(|[a0, a1, a2]| {
                                    a0 == d0 && ((a1 == d1 && a2 == d2) || (a1 == d2 && a2 == d1))
                                })
                                .unwrap_or(false)
                        })
                        .cloned()
                };
                let mut chosen = match_pick(sol.chosen_pick.picked);
                if chosen.is_none() {
                    let mut order: Vec<usize> = (0..sol.own_configs.len()).collect();
                    order.sort_by(|&a, &b| {
                        sol.play_strat[b]
                            .total_cmp(&sol.play_strat[a])
                            .then_with(|| sol.own_strat[b].total_cmp(&sol.own_strat[a]))
                    });
                    for idx in order {
                        if let Some(found) = match_pick(sol.own_configs[idx].picked) {
                            chosen = Some(found);
                            break;
                        }
                    }
                }
                let fb = u32::from(chosen.is_none());
                let final_choice = chosen.or_else(|| legal_actions.first().cloned());
                Some(BotDecision {
                    choice: final_choice,
                    iters: iters_u32,
                    fallbacks: fb,
                    value: sol.value.clamp(0.0, 1.0),
                    root_policy: Some(rp),
                    threads_stats: threads::stats(),
                })
            }
            Self::Active {
                session,
                target_iters: _,
                own_team,
                active_pi,
                legal_actions,
                own_party_req_pos,
                side,
            } => {
                if !session.is_done() {
                    session.step(slice_iters.max(1));
                }
                if !session.is_done() {
                    return None;
                }
                let res = session.to_search_result();
                let rp = build_battle_root_policy_json(
                    &res,
                    own_team,
                    *active_pi,
                    *own_party_req_pos,
                    legal_actions,
                );
                let mut chosen = match_action_with_pos(
                    res.chosen_action,
                    own_team,
                    *active_pi,
                    *own_party_req_pos,
                    legal_actions,
                );
                if chosen.is_none() {
                    let mut order: Vec<usize> = (0..res.own_actions.len()).collect();
                    order.sort_by(|&a, &b| {
                        res.play_policy[b]
                            .total_cmp(&res.play_policy[a])
                            .then_with(|| res.action_security[b].total_cmp(&res.action_security[a]))
                    });
                    for idx in order {
                        if let Some(m) = match_action_with_pos(
                            res.own_actions[idx],
                            own_team,
                            *active_pi,
                            *own_party_req_pos,
                            legal_actions,
                        ) {
                            chosen = Some(m);
                            break;
                        }
                    }
                }
                let _ = side;
                let fb = u32::from(chosen.is_none());
                let final_choice = chosen.or_else(|| legal_actions.first().cloned());
                Some(BotDecision {
                    choice: final_choice,
                    iters: res.nodes_expanded as u32,
                    fallbacks: fb,
                    value: res.value.clamp(0.0, 1.0),
                    root_policy: Some(rp),
                    threads_stats: res.threads_stats,
                })
            }
        }
    }
}

fn build_preview_root_policy_json(
    sol: &crate::preview::PreviewSolution,
    own_preview_req_pos: &[usize; 6],
    iters: u32,
) -> Value {
    let mut order: Vec<usize> = (0..sol.own_configs.len()).collect();
    order.sort_by(|&a, &b| {
        sol.play_strat[b]
            .total_cmp(&sol.play_strat[a])
            .then_with(|| sol.own_strat[b].total_cmp(&sol.own_strat[a]))
    });
    let mut rows = Vec::new();
    for idx in order.into_iter().take(8) {
        let p = sol.own_configs[idx].picked;
        let frac = sol.play_strat[idx];
        if frac <= 1e-4 && !rows.is_empty() {
            break;
        }
        rows.push(json!({
            "input": format!(
                "team {}{}{}",
                own_preview_req_pos[p[0]],
                own_preview_req_pos[p[1]],
                own_preview_req_pos[p[2]]
            ),
            "frac": frac,
            "mean": sol.value.clamp(0.0, 1.0),
        }));
    }
    json!({
        "iterations": iters,
        "value": sol.value.clamp(0.0, 1.0),
        "actions": rows,
    })
}

fn build_battle_root_policy_json(
    res: &crate::belief_dag::SearchResult,
    own_team: &OwnTeamState,
    active_pi: usize,
    own_party_req_pos: [usize; 3],
    legal_actions: &[String],
) -> Value {
    let mut order: Vec<usize> = (0..res.own_actions.len()).collect();
    order.sort_by(|&a, &b| {
        res.play_policy[b]
            .total_cmp(&res.play_policy[a])
            .then_with(|| res.action_security[b].total_cmp(&res.action_security[a]))
    });
    let rows: Vec<Value> = order
        .into_iter()
        .map(|idx| {
            let act = res.own_actions[idx];
            let label = match_action_with_pos(
                act,
                own_team,
                active_pi,
                own_party_req_pos,
                legal_actions,
            )
            .unwrap_or_else(|| format!("{act:?}"));
            json!({
                "input": label,
                "frac": res.play_policy[idx],
                "mean": res.action_security[idx],
            })
        })
        .collect();
    json!({
        "iterations": res.nodes_expanded,
        "value": res.value.clamp(0.0, 1.0),
        "actions": rows,
    })
}

fn match_action_with_pos(
    act: Action,
    own_team: &OwnTeamState,
    active_pi: usize,
    own_party_req_pos: [usize; 3],
    legal_actions: &[String],
) -> Option<String> {
    if act == Action::FIGHT {
        return legal_actions
            .iter()
            .find(|a| a.starts_with("move "))
            .cloned();
    }
    if act.is_switch() {
        let target_pi = act.switch_target();
        if target_pi < 3 {
            let req_pos = own_party_req_pos[target_pi];
            let want_num = format!("switch {req_pos}");
            if let Some(s) = legal_actions.iter().find(|a| a.as_str() == want_num) {
                return Some(s.clone());
            }
        }
        return None;
    }
    if act.0 < 4 && active_pi < 3 {
        let slot = act.0 as usize;
        let req_slot = slot + 1;
        let want_num = format!("move {req_slot}");
        if let Some(s) = legal_actions.iter().find(|a| a.as_str() == want_num) {
            return Some(s.clone());
        }
        let act_r = own_team.picked[active_pi];
        let mv_id = own_team.roster[act_r].moves[slot];
        if mv_id != MOVE_NONE {
            for s in legal_actions {
                if let Some(rest) = s.strip_prefix("move ") {
                    if move_from_name(rest) == Some(mv_id) {
                        return Some(s.clone());
                    }
                }
            }
        }
    }
    None
}

/// Unified protocol agent dispatching over `BotPolicy` variants.
#[derive(Clone, Debug)]
pub enum ProtocolBot {
    Random(RandomBot),
    BeliefDag(Box<BeliefDagBot>),
}

impl ProtocolBot {
    pub fn new(policy: BotPolicy, side: usize, seed: u64) -> Self {
        threads::reset_stats();
        let _ = threads::poll_threads_now();
        match policy {
            BotPolicy::Random => Self::Random(RandomBot::new(side, seed)),
            BotPolicy::BeliefDag => Self::BeliefDag(Box::new(BeliefDagBot::new(side, seed))),
        }
    }

    pub fn new_belief_dag(
        side: usize,
        seed: u64,
        pool: BeliefPool,
        dag_cfg: BeliefDagConfig,
        wb_cfg: WorldBuilderConfig,
    ) -> Self {
        threads::reset_stats();
        let _ = threads::poll_threads_now();
        Self::BeliefDag(Box::new(BeliefDagBot::with_configs(
            side, seed, pool, dag_cfg, wb_cfg,
        )))
    }

    pub fn new_is_duct(
        side: usize,
        seed: u64,
        pool: BeliefPool,
        duct_cfg: IsDuctConfig,
        wb_cfg: WorldBuilderConfig,
    ) -> Self {
        threads::reset_stats();
        let _ = threads::poll_threads_now();
        Self::BeliefDag(Box::new(BeliefDagBot::with_is_duct_configs(
            side, seed, pool, duct_cfg, wb_cfg,
        )))
    }

    #[inline]
    pub fn push_line(&mut self, line: &str) {
        match self {
            Self::Random(b) => b.push_line(line),
            Self::BeliefDag(b) => b.push_line(line),
        }
    }

    pub fn choose(
        &mut self,
        raw_request: &Value,
        legal_actions: &[String],
        owes_choice: bool,
    ) -> Result<BotDecision, String> {
        match self {
            Self::Random(b) => b.choose(raw_request, legal_actions, owes_choice),
            Self::BeliefDag(b) => b.choose(raw_request, legal_actions, owes_choice),
        }
    }

    pub fn set_preview_config(&mut self, cfg: Option<PreviewConfig>) {
        if let Self::BeliefDag(b) = self {
            b.set_preview_config(cfg);
        }
    }

    pub fn set_auto_stage1_preview_belief(&mut self, enabled: bool) {
        if let Self::BeliefDag(b) = self {
            b.set_auto_stage1_preview_belief(enabled);
        }
    }

    pub fn set_oracle_opp_pick_mask(&mut self, mask: Option<u32>) {
        if let Self::BeliefDag(b) = self {
            b.set_oracle_opp_pick_mask(mask);
        }
    }

    pub fn set_pool_and_belief_cfg(
        &mut self,
        pool: BeliefPool,
        belief_cfg: crate::belief::BeliefEvalConfig,
    ) {
        if let Self::BeliefDag(b) = self {
            b.set_pool_and_belief_cfg(pool, belief_cfg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn random_bot_deterministic_and_respects_wait_frames() {
        let legal = vec![
            "move bodyslam".to_string(),
            "move rest".to_string(),
            "switch 2".to_string(),
        ];
        let mut a = ProtocolBot::new(BotPolicy::Random, 0, 12345);
        let mut b = ProtocolBot::new(BotPolicy::Random, 0, 12345);

        a.push_line("|turn|1");
        b.push_line("|turn|1");
        let wait_a = a.choose(&json!({"wait": true}), &[], false).unwrap();
        let wait_b = b.choose(&json!({"wait": true}), &[], false).unwrap();
        assert_eq!(wait_a.choice, None);
        assert_eq!(wait_b.choice, None);

        for _ in 0..32 {
            let da = a.choose(&json!({}), &legal, true).unwrap();
            let db = b.choose(&json!({}), &legal, true).unwrap();
            assert_eq!(da.choice, db.choice);
            assert!(legal.contains(da.choice.as_ref().unwrap()));
            assert_eq!(da.fallbacks, 0);
        }
    }

    #[test]
    fn random_bot_errors_on_empty_legal_when_owing_choice() {
        let mut a = ProtocolBot::new(BotPolicy::Random, 1, 99);
        assert!(a.choose(&json!({}), &[], true).is_err());
    }

    #[test]
    fn preview_action_matching_handles_compact_and_comma_formats() {
        assert_eq!(BeliefDagBot::parse_preview_action_digits("team 612"), Some([6, 1, 2]));
        assert_eq!(BeliefDagBot::parse_preview_action_digits("team 6, 1, 2"), Some([6, 1, 2]));
        let bot = BeliefDagBot::new(0, 7);
        let compact = vec!["team 123".to_string(), "team 621".to_string()];
        let comma = vec!["team 1, 2, 3".to_string(), "team 6, 2, 1".to_string()];
        assert_eq!(bot.match_preview_to_legal([5, 0, 1], &compact).as_deref(), Some("team 621"));
        assert_eq!(bot.match_preview_to_legal([5, 0, 1], &comma).as_deref(), Some("team 6, 2, 1"));
    }
}
