//! Observation, belief, search and protocol agents for Gen 2 Gym Leader's Castle.

pub mod bayesian_lp;
pub mod belief;
pub mod belief_dag;
pub mod bound_solver;
pub mod cert;
pub mod cf_v8;
pub mod cf_v8_weights;
pub mod chance;
pub mod endgame_root;
pub mod fallback;
pub mod interior_policy;
pub mod is_duct;
pub mod leaf_net;
pub mod leaf_v10;
pub mod mask;
pub mod nash;
pub mod observer;
pub mod physics;
pub mod preview;
pub mod protocol;
pub mod protocol_emit;
pub mod relay;
pub mod root_do;
pub mod stall;
pub mod threads;
pub mod world_builder;

pub use bayesian_lp::{solve_bayesian_game, BayesianSolution, WorldPayoff, MAX_BAYES_WORLDS};
pub use belief::{
    classify_threats, compute_opponent_belief, compute_opponent_belief_with_rematch,
    compute_pick_posterior, damage_event_log_lik, is_candidate_legal, parse_json_mon_set,
    parse_observed_meta_json, parse_pool_teams_json, satisfies_item_clause, synthesize_mon_static,
    threat_bit, BeliefEvalConfig, BeliefPool, MonCandidate, ObservedPartialMon, OpponentBelief,
    PoolTeam, SpeciesPrior, DEFAULT_REMATCH_SAME_PROB,
};
pub use belief_dag::{
    compute_public_obs_key, eval_leaf_pov, search_open, search_worlds, select_root_action,
    BeliefDagConfig, LeafKind, PublicObsKey, PublicTurnObs, SearchResult,
};
pub use bound_solver::{
    AffineCell, BoundConfig, BoundResult, BoundSolver, BoundStop, Bounds, CorrelatedLoss,
    PolicyLossThresholdReport, PolicyLossThresholdStop, RootCorrelation, RootPayoffs,
};
pub use cert::{certify_position, certify_with_witness, Cert};
pub use cf_v8::{
    eval_cf_v8_logit_from_features, eval_cf_v8_perish_patch, eval_cf_v8_static,
    eval_cf_v8_with_lut, extract_cf_v8_features, CfV8WorldLut,
};
pub use endgame_root::{EndgameActionMetrics, EndgameDecisionInfo, EndgameRegime, EndgameRootStats};
pub use fallback::choose_out_of_scope_fallback;
pub use chance::{expand_cell_chance, ChanceExpansion, DamageRollMode, LazyCellChance};
pub use is_duct::{
    search_open_is_duct, search_worlds_is_duct, BattleShardWorker, IsDuctConfig,
    IsDuctRootDoSession, RootAnalysisCol, RootAnalysisSnapshot, ShardWaveExecCmd,
    ShardWaveExecOut,
};
pub use root_do::{
    apportion_wave_iters, build_world_shards, RootDoConfig, RootDoResult, RootDoWaveCmd,
    WorldShardPlan,
};
pub use gen2_castle_engine;
pub use leaf_net::{
    eval_vnet, eval_vnet_alt, eval_vnet_masked, eval_vnet_static_with_weights_lut,
    eval_vnet_with_weights, eval_vnet_with_weights_lut, extract_vnet_features,
    extract_vnet_features_a1, extract_vnet_features_with_lut, get_global_vnet_alt_arc,
    get_global_vnet_arc, load_global_vnet_alt_from_path, load_global_vnet_from_path,
    set_global_vnet, set_global_vnet_alt, VnetFeatures, VnetWeights, VnetWorldLut, FIELD_FEATS,
    LEGACY_FIELD_FEATS_V1, LEGACY_FIELD_FEATS_V6, LEGACY_MON_FEATS_V6, MON_FEATS, WEIGHT_MAGIC_G2C,
    WEIGHT_MAGIC_G2C_V2, WEIGHT_MAGIC_G2C_V2_F16, WEIGHT_MAGIC_G2C_V4, WEIGHT_MAGIC_G2C_V4_F16,
};
pub use nash::{solve_interval_matrix, solve_matrix_game, IntervalMatrixSolution, MatrixSolution};
pub use observer::{MonObs, ObsDamageEvent, Observer, ObserverConfig, SideObs};
pub use physics::{
    antisym_sigmoid, eval_physics_detailed, eval_s0, eval_s0_bellman, eval_s0_masked,
    swap_battle_sides, swap_bench_slots, PhysicsEval,
};
pub use preview::{
    build_preview_opp_rosters, build_preview_opp_rosters_with_rematch, legal_preview_configs,
    solve_large_matrix_game, solve_preview, LargeMatrixSolution, PreviewCellResult,
    PreviewCellTask, PreviewCellWorker, PreviewConfig, PreviewLut6x6, PreviewPick,
    PreviewSliceSession, PreviewSolution, MAX_PREVIEW_CONFIGS,
};
pub use protocol::{
    extract_legal_actions_from_request, BattleSliceSession, BeliefDagBot, BotDecision, BotPolicy,
    ProtocolBot, RandomBot,
};
pub use protocol_emit::{
    castle_engine_observer_config, format_condition, format_mon_details,
    init_battle_with_observers, status_code, step_with_observers, ProtocolEmitter,
};
pub use stall::{
    canonicalize_for_graph, classify_stall, compute_last_move_quotient_mask, OneSidedHeal,
    StallClass, StallRank, TwoSidedHeal,
};
pub use threads::ThreadStats;
pub use world_builder::{
    build_worlds, build_worlds_from_obs, build_worlds_from_obs_full, canonical_opp_party_order,
    materialize_world, OwnTeamState, WorldBuilderConfig, WorldParticle, WorldSet,
};
