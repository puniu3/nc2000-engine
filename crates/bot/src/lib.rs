//! nc2000-bot: imperfect-information search core for Gen 2 Stadium 2 & Gym
//! Leader's Castle (`BlindSearch`, `ProtocolAgent`, `ProtocolTracker`,
//! `Observer`, `Belief`, `SteppedCfPreview`, `SteppedRootDo`, `CF-V_net`/`R5_pure`,
//! Setup-Relay Bellman, and exact/interval endgame solvers).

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
pub mod compact_cf_weights;
pub mod compiled_preview;
pub mod decision;
pub mod eval;
pub mod endgame;
pub mod endgame_root;
pub mod exact;
pub mod hp_transition;
pub mod import;
pub mod interior_policy;
pub(crate) mod interior_policy_weights;
pub mod linear;
pub mod mask;
pub mod mcts;
mod hp_evidence;
pub mod observe;
pub mod observed_meta;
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
pub mod tempo;
pub mod threads;

pub use accounting::LeafSettlementMode;
pub use agent::{Agent, MaxDamageAgent, RandomAgent};
pub use belief::{Belief, FallbackPolicy, FallbackSource};
pub use blind::{BlindAgent, BlindSearch};
pub use observe::{ItemObs, MonObs, Observer};
pub use observed_meta::ObservedMetaPool;
pub use eval::EvalWeights;
pub use import::{ProtocolAgent, ProtocolTracker, Request};
pub use mcts::Playout;
pub use pick_prior::{PickPrior, PreviewMon};
pub use position::PositionSpec;
pub use prior::{BeliefPrior, SpeciesPrior};
pub use rng::SplitMix64;
pub use runner::{play_game, GameResult};
pub use smmcts::{RmConfig, SkuctSearch};

#[cfg(test)]
mod observed_meta_adversarial;
