//! nc2000-bot: baseline agents + DUCT MCTS on the engine's search API.
//! M5: Random / MaxDamage / uniform-rollout MCTS. M6: heavy playouts
//! (ε-greedy max-damage rollout policy, truncation, weighted static eval)
//! plus the duel harness + SPSA tuner that set the eval weights. M7: mixed
//! strategies — state-keyed SM-MCTS with regret matching (`smmcts`) and the
//! best-response exploitability probe (`exploit`). M8: baked team-preview
//! tables (`preview`) — offline-solved mixed equilibria over the meta pool,
//! consumed by `BakedPreviewAgent` and probed by `CounterPickAgent`. M10a:
//! imperfect-information machinery (`observe` + `belief`) — observation
//! tracker, belief over the meta pool, and the hidden-field determinizer.
//! M10b: `BlindAgent` (`blind`) — the skuct search restricted to the
//! observe/belief surface via per-iteration determinization. M10c:
//! `BlindSearch` — its stepped form (the wasm/ponder substrate), driven
//! internally by `BlindAgent`. M11a: metagame research (`teamgen`) —
//! legal-set-space mutation operators over the M14a validator/learnsets
//! plus gauntlet fitness, driven by `examples/research_meta.rs`.
//!
//! Agents see the full battle state (both teams) — self-play evaluation
//! mode — except `BlindAgent`, which restricts itself to the
//! `observe`/`belief` surface plus determinized clones.

// Allocator choice cannot affect decisions (PRNG + state only), so this is
// a pure-throughput switch for native search binaries; wasm is excluded at
// the target level (mimalloc does not build there).
#[cfg(all(feature = "mi", not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod accounting;
pub mod adaptive_budget;
pub mod agent;
pub mod analysis;
pub mod belief;
pub mod blind;
pub mod bounds;
pub mod compact_az;
pub(crate) mod compact_az_weights;
pub mod compact_cf_weights;
pub mod corpus;
pub mod compiled_preview;
pub mod decision;
pub mod duel;
pub mod eval;
pub mod endgame;
pub mod endgame_root;
pub mod exact;
pub mod exploit;
pub mod fork;
pub mod hp_transition;
pub mod import;
pub mod linear;
pub mod mask;
pub mod mcts;
pub mod nash_oracle;
mod hp_evidence;
pub mod observe;
pub mod position;
pub mod player;
pub mod player_state;
pub mod pick_prior;
pub mod preview;
pub mod preview_search;
pub mod prior;
pub mod relay;
pub mod rng;
pub(crate) mod root_do;
#[cfg(test)]
mod root_do_tests;
pub mod root_policy;
pub mod runner;
pub mod smmcts;
pub mod stall;
pub mod teamgen;
pub mod tempo;

pub use accounting::LeafSettlementMode;
pub use agent::{Agent, MaxDamageAgent, RandomAgent};
pub use belief::{Belief, FallbackPolicy, FallbackSource};
pub use blind::{baked_preview_pick, open_preview_pick, BlindAgent, BlindSearch, OpenAgent};
pub use observe::{ItemObs, MonObs, Observer};
pub use duel::{run_duel, DuelSpec, DuelStats};
pub use eval::EvalWeights;
pub use exploit::BrAgent;
pub use import::{ProtocolAgent, ProtocolTracker, Request};
pub use mcts::{MctsAgent, MctsConfig, Playout};
pub use pick_prior::{PickPrior, PreviewMon};
pub use position::PositionSpec;
pub use preview::{BakedPreviewAgent, CounterPickAgent, PreviewMode, TableSet};
pub use prior::{BeliefPrior, SpeciesPrior};
pub use rng::SplitMix64;
pub use runner::{play_game, GameResult};
pub use smmcts::{RmAgent, RmConfig, SkuctSearch};
pub use teamgen::{
    gauntlet_eval, gauntlet_eval_weighted, to_sets, EvalCfg, EvalResult, MutOp, NicheConstraint,
    Proposal, TeamGen, WeightedEvalCfg,
};
