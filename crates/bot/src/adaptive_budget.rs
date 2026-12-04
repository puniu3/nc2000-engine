//! Adaptive iteration budget for one blind battle decision (`policy-v8`).
//!
//! All contested simultaneous-move battle roots run the slice-invariant unified Bayesian Root
//! Double-Oracle (`SteppedRootDo`, `1×1 .. 6×6` natural convergence up to `BATTLE_CAP = 243_000`,
//! mixing only on strong RPS signals `mix_margin = 0.03`). Single-side forced switches
//! (`replies <= 1`) and pre-stepped searches retain deterministic `LegacyAdaptiveBudget` early
//! stopping every `13_500` iters.
use crate::blind::{BlindSearch, RootDoConfig};
use crate::root_do::SteppedRootDo;
use crate::{Belief, Observer};
use nc2000_engine::{battle::SearchChoice, dex::Dex};

pub const BATTLE_CAP: u32 = 243_000;
pub(crate) const INTERVAL: u32 = 13_500;
const MIN_GAP: f64 = 0.01;

#[derive(Default)]
pub(crate) struct LegacyAdaptiveBudget {
    previous: Option<(u32, SearchChoice)>,
    pub(crate) stopped: bool,
}

impl LegacyAdaptiveBudget {
    pub(crate) fn step(
        &mut self,
        search: &mut BlindSearch,
        dex: &Dex,
        belief: &Belief,
        obs: &Observer,
        n: u32,
        cap: u32,
    ) -> u32 {
        if search.is_preview() {
            return search.step(dex, belief, obs, n);
        }
        let mut done = search.iterations();
        if done == 0 && search.eligible_flags().iter().filter(|&&ok| ok).count() == 1 {
            self.stopped = true;
        }
        let target = done.saturating_add(n).min(cap);
        while !self.stopped && done < target {
            let next = target.min(done + INTERVAL - done % INTERVAL);
            done = search.step(dex, belief, obs, next - done);
            if done < cap && done % INTERVAL == 0 {
                let candidate = sole_candidate(search);
                self.record(done, candidate);
            }
        }
        done
    }

    pub(crate) fn record(&mut self, done: u32, candidate: Option<SearchChoice>) {
        self.stopped =
            candidate.is_some_and(|choice| self.previous == Some((done - INTERVAL, choice)));
        self.previous = candidate.map(|choice| (done, choice));
    }
}

pub(crate) struct AdaptiveBattleBudget {
    inner: SteppedRootDo,
    stopped: bool,
}

impl Default for AdaptiveBattleBudget {
    fn default() -> Self {
        Self::with_cap(BATTLE_CAP)
    }
}

impl AdaptiveBattleBudget {
    pub(crate) fn with_cap(cap: u32) -> Self {
        Self {
            inner: SteppedRootDo::new(RootDoConfig::for_budget(cap.min(BATTLE_CAP))),
            stopped: false,
        }
    }

    #[cfg(feature = "eval-ablation")]
    pub(crate) fn with_unclamped_cap(cap: u32) -> Self {
        Self {
            inner: SteppedRootDo::new(RootDoConfig::for_budget_unclamped(cap)),
            stopped: false,
        }
    }

    /// Absolute checkpoints and atomic phase transitions make the decision
    /// 0-ULP independent of caller slice size.
    pub(crate) fn step(
        &mut self,
        search: &mut BlindSearch,
        dex: &Dex,
        belief: &Belief,
        obs: &Observer,
        n: u32,
    ) -> u32 {
        let done = self.inner.step(search, dex, belief, obs, n);
        self.stopped = self.inner.is_done();
        done
    }

    #[cfg(test)]
    fn record(&mut self, done: u32, candidate: Option<SearchChoice>) {
        self.inner.legacy.record(done, candidate);
        self.stopped = self.inner.legacy.stopped;
    }

    /// Whether the driver has certified a decision (or exhausted `BATTLE_CAP`).
    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }
}

pub(crate) fn sole_candidate(search: &BlindSearch) -> Option<SearchChoice> {
    let eligible = search.eligible_flags();
    let visits = search.visits();
    let eq = search.bayesian_equilibrium();
    let q = eq
        .as_ref()
        .map(|e| e.action_values.clone())
        .unwrap_or_else(|| search.means());
    let leader = unique_leader(&eligible, visits, &q)?;
    if let Some(eq) = eq {
        let normal_regime = search.endgame_analysis().is_none_or(|info| {
            matches!(info.regime, crate::endgame_root::EndgameRegime::Normal)
        });
        if normal_regime
            && leader < eq.pure_guarantees.len()
            && eq.override_value > eq.pure_guarantees[leader] + crate::root_policy::MIN_MIX_MARGIN
            && eq.policy[leader] < 0.99
        {
            return None;
        }
    }
    let choice = search.actions()[leader];
    (search.best() == Some(choice)).then_some(choice)
}

fn unique_leader(eligible: &[bool], visits: &[u32], means: &[f64]) -> Option<usize> {
    let leader = (0..visits.len())
        .filter(|&i| eligible[i])
        .max_by_key(|&i| visits[i])?;
    // Every rival must fall below the Bayesian root LP's visit cutoff. Also
    // require sampled alternatives, a value lead, and the actual endgame-aware pick.
    let cutoff = crate::root_policy::min_equilibrium_visits(visits[leader]);
    for i in 0..visits.len() {
        if i != leader
            && eligible[i]
            && (visits[i] == 0 || visits[i] >= cutoff || means[leader] - means[i] < MIN_GAP)
        {
            return None;
        }
    }
    Some(leader)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eligible_rivals_need_visits_and_clear_gaps() {
        let both = [true, true];
        assert_eq!(unique_leader(&both, &[800, 99], &[0.7, 0.6]), Some(0));
        assert_eq!(unique_leader(&both, &[99, 800], &[0.5, 0.7]), Some(1));
        assert_eq!(unique_leader(&both, &[800, 100], &[0.7, 0.6]), None);
        assert_eq!(unique_leader(&both, &[800, 0], &[0.7, 0.5]), None);
        assert_eq!(unique_leader(&both, &[800, 99], &[0.7, 0.685]), Some(0));
        assert_eq!(unique_leader(&both, &[800, 99], &[0.7, 0.695]), None);
        assert_eq!(unique_leader(&both, &[800, 800], &[0.9, 0.5]), None);
        assert_eq!(
            unique_leader(&[false, true, true], &[999, 800, 99], &[0.9, 0.7, 0.6]),
            Some(1)
        );
    }

    #[test]
    fn requires_the_same_candidate_at_adjacent_checkpoints() {
        let mut budget = AdaptiveBattleBudget::default();
        let a = Some(SearchChoice::Switch(1));
        let b = Some(SearchChoice::Switch(2));
        for (step, pick) in [(1, a), (2, None), (3, a), (4, b), (6, b)] {
            budget.record(step * INTERVAL, pick);
            assert!(!budget.stopped);
        }
        budget.record(7 * INTERVAL, b);
        assert!(budget.stopped);
        let live: serde_json::Value =
            serde_json::from_str(include_str!("../../../data/live-search.json")).unwrap();
        assert_eq!(live["battle"]["adaptive"], BATTLE_CAP);
    }
}
