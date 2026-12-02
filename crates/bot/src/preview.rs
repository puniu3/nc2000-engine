//! Team Preview canonical action space (60 ordered 3-of-6 picks with ascending
//! bench) and `MetaPool` / `MetaTeam` team-catalog representation.

use std::path::Path;

use nc2000_engine::battle::{PokemonSet, SearchChoice};
use nc2000_engine::dex::Dex;
use nc2000_engine::state::Battle;

use crate::agent::Agent;
use crate::rng::SplitMix64;

// ------------------------------------------------------------ action space

/// Canonical preview actions: `[lead, bench_lo, bench_hi]`, 1-based display
/// positions, subsets enumerated lexicographically, leads in subset order.
pub fn preview_actions() -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(60);
    for a in 1..=6u8 {
        for b in a + 1..=6 {
            for c in b + 1..=6 {
                for lead in [a, b, c] {
                    let mut bench = [a, b, c].into_iter().filter(|&x| x != lead);
                    out.push([lead, bench.next().unwrap(), bench.next().unwrap()]);
                }
            }
        }
    }
    debug_assert_eq!(out.len(), 60);
    out
}

/// Canonical index of an arbitrary ordered `Team` triple (lead kept, bench
/// sorted). `None` if malformed.
pub fn action_index(actions: &[[u8; 3]], triple: [u8; 3]) -> Option<usize> {
    let canon = canonical_triple(triple);
    actions.iter().position(|&a| a == canon)
}

/// Lead kept, bench ascending.
pub fn canonical_triple(t: [u8; 3]) -> [u8; 3] {
    if t[1] <= t[2] {
        t
    } else {
        [t[0], t[2], t[1]]
    }
}

// -------------------------------------------------------------- meta pool

#[derive(Clone, serde::Deserialize)]
pub struct MetaPool {
    pub teams: Vec<MetaTeam>,
}

#[derive(Clone, serde::Deserialize)]
pub struct MetaTeam {
    pub id: String,
    pub sets: Vec<PokemonSet>,
    /// Opponent-prior allocation (`Belief`): a pool in which any team
    /// carries a weight is a weighted prior — see the belief module doc.
    /// Absent everywhere = the legacy uniform, file-order semantics.
    #[serde(default)]
    pub weight: Option<f64>,
}

pub fn load_meta_pool(path: &Path) -> MetaPool {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

// ------------------------------------------------------------- rollout agent

/// The M6 heavy-playout policy as a standalone agent (ε-greedy max-damage).
pub struct RolloutAgent {
    playout: crate::mcts::Playout,
    rng: SplitMix64,
    rules: crate::mcts::RolloutRules,
}

impl RolloutAgent {
    pub fn new(eps: f64, seed: u64) -> Self {
        RolloutAgent {
            playout: crate::mcts::Playout::Heavy {
                eps,
                turns: 8,
                weights: crate::eval::EvalWeights::default(),
            },
            rng: SplitMix64::new(seed),
            rules: crate::mcts::RolloutRules::default(),
        }
    }
}

impl Agent for RolloutAgent {
    fn name(&self) -> String {
        "rollout".into()
    }

    fn choose(
        &mut self,
        battle: &Battle,
        dex: &Dex,
        side: usize,
        choices: &[SearchChoice],
    ) -> SearchChoice {
        crate::mcts::playout_pick(
            battle,
            dex,
            &self.playout,
            side,
            choices,
            &mut self.rng,
            self.rules,
        )
    }
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_space_is_canonical() {
        let acts = preview_actions();
        assert_eq!(acts.len(), 60);
        for (i, a) in acts.iter().enumerate() {
            assert!(a[1] < a[2], "bench not ascending: {a:?}");
            assert_ne!(a[0], a[1]);
            assert_ne!(a[0], a[2]);
            assert_eq!(action_index(&acts, *a), Some(i));
            // the non-canonical ordering maps to the same index
            assert_eq!(action_index(&acts, [a[0], a[2], a[1]]), Some(i));
        }
    }
}
