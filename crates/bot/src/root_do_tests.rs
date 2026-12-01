//! Adversarial probes for the uncommitted `policy-v7` / `SteppedRootDo` diff.
//!
//! Target invariants (each test names the exact claim it attacks):
//!  1. `SteppedRootDo::step` is 0-ULP invariant to caller slice size for *arbitrary*
//!     positive slice sequences, including slices that straddle every internal phase
//!     boundary and slices far larger than the remaining cap.
//!  2. Reaching `BATTLE_CAP` is idempotent: repeated `step(..., huge)` calls neither
//!     advance `search.iterations()` past the cap nor mutate the tree.
//!  3. A `RootDoResult` the driver reports is exactly what `BlindSearch::best()` and
//!     `decision_policy(EstimatedMix)` read back.
//!  4. `run_root_double_oracle` (one-shot public API) and the stepped driver agree
//!     bit-for-bit on the finalized decision.
//!  5. Forced switches / settled endgames take the legacy path with
//!     `root_do_result == None`, so `best()` keeps legacy endgame selection.
//!  6. Root-DO never returns an ineligible/masked action.
//!  7. `RootDoConfig::for_budget` is total and monotone for adversarial caps.
//!  8. `LegacyAdaptiveBudget` (still shipped for forced/settled roots) makes progress,
//!     respects the cap, and stops on an exact `INTERVAL` checkpoint.
//!
//! ## Re-audited: no production failures here (B1/B2 were false positives)
//!
//! An earlier revision of this file asserted two "real `root_do.rs` bugs" (B1/B2)
//! from `settled_regime_handoff_is_slice_invariant` and
//! `handoff_at_an_exact_checkpoint_finalizes_the_driver`. Both were **false
//! positives caused by comparing a truncated `&[27_000]` slice against
//! `&[u32::MAX]`**: the former simply runs out of slice budget mid-driver, the
//! latter completes. Driven to full completion, every schedule agrees bit-for-bit
//! on every fixture (verified for `[u32::MAX]`, `[INTERVAL, u32::MAX]`,
//! `[27_000, u32::MAX]`, `[8_321; 35]`, `[u32::MAX, u32::MAX]`, `[1; 300_000]`,
//! `[512; 600]`, `[40_500, u32::MAX]`, `[81_000, u32::MAX]`).
//!
//! What actually happens on settled roots, and why the original expectations were
//! wrong:
//!
//! * The Phase-1a ladder stops at `min(p1a_end, INTERVAL, p1a_first)` while
//!   `!checked_13k`, then at `min(p1a_end, p1a_first)` while `!checked_first`. The
//!   13_500 arm does **not** clobber the 27_000 checkpoint: it `continue`s, and the
//!   loop re-derives 27_000 on the very next iteration.
//! * The 13_500 `checked_13k` arm already calls `legacy.record(13_500, …)`, so the
//!   settled hand-off (`EndgameRegime != Normal`) fires there — not only at 27_000.
//!   `LegacyAdaptiveBudget` then early-stops only when it sees the *same*
//!   `sole_candidate` at two checkpoints 13_500 apart.
//! * On the `fastwin`/`comeback` fixtures `sole_candidate()` is `None` at both
//!   13_500 and 27_000, so no early stop is certified and the legacy arm legitimately
//!   runs to `BATTLE_CAP`. That is the documented legacy behaviour, identical for
//!   every slice schedule.
//! * On `safewin` (and on a fixture with a genuine `>= 0.01` visit/mean gap, e.g. a
//!   level-30 Machamp vs Golem) `sole_candidate()` is `Some` at 13_500 and 27_000, so
//!   the legacy arm certifies at 27_000 for **every** schedule — including
//!   `[u32::MAX]`, which reaches 27_000 in a single slice via the ladder.
//!
//! The two tests below were rewritten to compare **full-completion** slice schedules
//! against each other, and to assert exact-checkpoint finalization only on fixtures
//! whose ladder actually reaches a certified stop.

use super::*;
use crate::adaptive_budget::{sole_candidate, AdaptiveBattleBudget, BATTLE_CAP, INTERVAL};
use crate::blind::{BlindSearch, RootDoConfig, RootDoResult};
use crate::endgame_root::EndgameRegime;
use crate::root_do::SteppedRootDo;
use crate::{Belief, Observer, RmConfig};
use nc2000_engine::battle::{PokemonSet, SearchChoice};
use nc2000_engine::dex::Dex;
use nc2000_engine::state::Battle;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn mon(species: &str, level: u32, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(serde_json::json!({
        "name": species, "species": species, "level": level, "moves": moves,
    }))
    .unwrap()
}

struct Root {
    dex: Dex,
    belief: Belief,
    obs: Observer,
    battle: Battle,
    side: usize,
}

impl Root {
    fn new(own: PokemonSet, foe: PokemonSet, side: usize) -> Self {
        let dex = conformance::load_dex();
        let mut battle = Battle::from_fixture(&dex, "1,2,3,4", &[own], &[foe]).unwrap();
        for s in 0..2 {
            battle.choose(&dex, s, "team 1").unwrap();
        }
        let obs = Observer::new(&battle, side);
        let belief = Belief::pinned_from_battle(&battle, &obs);
        Self { dex, belief, obs, battle, side }
    }

    fn search(&self, seed: u64) -> BlindSearch {
        BlindSearch::new(
            &self.battle,
            &self.dex,
            RmConfig { rule: crate::smmcts::SelRule::Ucb, c: 0.4, ..Default::default() },
            self.side,
            seed,
        )
    }
}

/// Contested two-action root in `EndgameRegime::Normal`: Snorlax mirror. This is
/// the only fixture class that actually reaches Phase 1b/2 and the 1x1 pure gate,
/// so it is the one that exercises the double-oracle at all.
fn contested_root() -> Root {
    Root::new(
        mon("Snorlax", 50, &["Return", "Earthquake"]),
        mon("Snorlax", 50, &["Return", "Earthquake"]),
        0,
    )
}

/// Second contested `Normal` fixture with a different tree shape.
fn contested_root_b() -> Root {
    Root::new(
        mon("Zapdos", 50, &["Thunderbolt", "Drill Peck"]),
        mon("Snorlax", 50, &["Return", "Earthquake"]),
        0,
    )
}

/// Foe has exactly one legal reply -> Phase-1a `single_side_switch` hand-off.
fn forced_switch_root() -> Root {
    Root::new(mon("Alakazam", 50, &["Psychic", "Splash"]), mon("Gengar", 50, &["Shadow Ball"]), 0)
}

/// Settled endgame (`EndgameRegime::SafeWin`) -> settled-regime hand-off.
fn settled_root() -> Root {
    Root::new(
        mon("Machamp", 50, &["Cross Chop", "Rock Slide"]),
        mon("Snorlax", 50, &["Return", "Earthquake"]),
        0,
    )
}

/// Settled endgame with `EndgameRegime::FastWin`.
fn fastwin_root() -> Root {
    Root::new(
        mon("Exeggutor", 50, &["Psychic", "Giga Drain"]),
        mon("Starmie", 50, &["Surf", "Recover"]),
        0,
    )
}

/// Settled endgame with `EndgameRegime::ComebackLoss`.
///
/// NB: on this fixture (and on `fastwin_root`) `sole_candidate()` is `None` at both
/// the 13_500 and 27_000 checkpoints, so the legacy hand-off legitimately runs to
/// `BATTLE_CAP` instead of certifying an early stop. These two are *not*
/// early-stop witnesses; they are cap-exhaustion witnesses.
fn comeback_root() -> Root {
    Root::new(
        mon("Golem", 50, &["Earthquake", "Rock Slide"]),
        mon("Exeggutor", 50, &["Psychic", "Giga Drain"]),
        0,
    )
}

/// Settled `EndgameRegime::SafeWin` fixture that **does** have a genuine
/// `>= 0.01` mean gap between the leader and every eligible rival at both the
/// 13_500 and 27_000 checkpoints, so `sole_candidate()` is `Some` and the legacy
/// hand-off certifies an exact 27_000 stop on every slice schedule.
fn gap_safewin_root() -> Root {
    Root::new(
        mon("Machamp", 30, &["Cross Chop", "Rock Slide"]),
        mon("Golem", 30, &["Earthquake", "Rock Slide"]),
        0,
    )
}

/// Fingerprint of everything a decision can observe, including the driver-level
/// `SteppedRootDo::result` (which the legacy hand-off populates without publishing
/// it to `BlindSearch::root_do_result`).
#[derive(Debug, PartialEq)]
struct Fingerprint {
    iterations: u32,
    rng_state: u64,
    visits: Vec<u32>,
    means: Vec<f64>,
    best: Option<SearchChoice>,
    root_do_choice: Option<SearchChoice>,
    root_do_iters: Option<u32>,
    root_do_policy: Option<Vec<(SearchChoice, f64)>>,
    driver_choice: Option<SearchChoice>,
    driver_iters: Option<u32>,
    eq: Option<Vec<f64>>,
}

impl Fingerprint {
    fn of(s: &BlindSearch, driver: Option<&SteppedRootDo>) -> Self {
        Self {
            iterations: s.iterations(),
            rng_state: s.search_rng_state(),
            visits: s.visits().to_vec(),
            means: s.means(),
            best: s.best(),
            root_do_choice: s.root_do_result().map(|r| r.choice),
            root_do_iters: s.root_do_result().map(|r| r.total_iters),
            root_do_policy: s.root_do_result().map(|r| r.policy.clone()),
            driver_choice: driver.and_then(|d| d.result()).map(|r| r.choice),
            driver_iters: driver.and_then(|d| d.result()).map(|r| r.total_iters),
            eq: s.bayesian_equilibrium().map(|e| e.action_values),
        }
    }
}

/// Drive a search through `AdaptiveBattleBudget` with an explicit slice schedule.
fn drive(root: &Root, seed: u64, slices: &[u32]) -> (BlindSearch, AdaptiveBattleBudget) {
    let mut search = root.search(seed);
    let mut budget = AdaptiveBattleBudget::default();
    for &n in slices {
        budget.step(&mut search, &root.dex, &root.belief, &root.obs, n);
    }
    (search, budget)
}

/// Drive `SteppedRootDo` directly so the driver-level result is observable on the
/// legacy hand-off path.
fn drive_direct(root: &Root, seed: u64, slices: &[u32]) -> (BlindSearch, SteppedRootDo) {
    let mut search = root.search(seed);
    let mut driver = SteppedRootDo::new(RootDoConfig::for_budget(BATTLE_CAP));
    for &n in slices {
        driver.step(&mut search, &root.dex, &root.belief, &root.obs, n);
    }
    (search, driver)
}

/// Drive `SteppedRootDo` to **full completion**: keep handing it slices until it
/// reports `Done` (or a slice makes no progress while `Done`). This is the only
/// schedule shape under which slice-invariance is a meaningful claim — a schedule
/// that stops mid-driver is trivially different from one that finishes, and that
/// difference is budget exhaustion, not a driver bug.
fn drive_to_completion(root: &Root, seed: u64, slices: &[u32]) -> (BlindSearch, SteppedRootDo) {
    let mut search = root.search(seed);
    let mut driver = SteppedRootDo::new(RootDoConfig::for_budget(BATTLE_CAP));
    for &n in slices {
        if driver.is_done() {
            break;
        }
        let before = search.iterations();
        driver.step(&mut search, &root.dex, &root.belief, &root.obs, n);
        if driver.is_done() && search.iterations() == before {
            break;
        }
    }
    (search, driver)
}

/// Run `AdaptiveBattleBudget` to completion the way the live agent does.
fn drive_budget_to_completion(root: &Root, seed: u64, slices: &[u32]) -> (BlindSearch, AdaptiveBattleBudget) {
    let mut search = root.search(seed);
    let mut budget = AdaptiveBattleBudget::default();
    for &n in slices {
        if budget.stopped() {
            break;
        }
        let before = search.iterations();
        budget.step(&mut search, &root.dex, &root.belief, &root.obs, n);
        if budget.stopped() && search.iterations() == before {
            break;
        }
    }
    (search, budget)
}

// ---------------------------------------------------------------------------
// 1. Slice invariance
// ---------------------------------------------------------------------------

/// Attack: the module doc claims ANY positive slice sequence (`1`, `512`, `8_321`,
/// `243_000`, `u32::MAX`) yields a 0-ULP bit-identical tree, stopping iteration,
/// mixed strategy, and sampled choice. A uniform slice size is not enough: slices
/// landing on, one before, and one after each phase boundary must agree too.
#[test]
fn root_do_is_slice_invariant_across_phase_boundaries() {
    for (name, root) in [("mirror", contested_root()), ("zapdos", contested_root_b())] {
        let reference = {
            let (s, d) = drive_direct(&root, 2027, &[u32::MAX]);
            Fingerprint::of(&s, Some(&d))
        };
        assert!(
            reference.iterations >= 81_000,
            "{name}: contested root must clear the 1x1 pure gate; got {} iters",
            reference.iterations
        );

        let mut schedules: Vec<(&str, Vec<u32>)> = vec![
            ("ones", vec![1; reference.iterations as usize + 8]),
            ("small", vec![17; (reference.iterations / 17 + 8) as usize]),
            ("mid", vec![512; (reference.iterations / 512 + 8) as usize]),
            ("odd", vec![8_321; (reference.iterations / 8_321 + 8) as usize]),
            ("big", vec![97_000; 4]),
        ];
        // Straddle boundaries exactly: 13_500 (legacy checkpoint), 27_000 (the
        // Phase-1a `checked_first` checkpoint), 40_500 (p1a end), 81_000 (pure
        // gate), and the observed stop iteration.
        let mut boundary: Vec<u32> = Vec::new();
        for stop in [INTERVAL, 27_000, 40_500, 81_000, reference.iterations] {
            let mut acc = 0u32;
            while acc < stop {
                let take = (stop - acc).min(1);
                boundary.push(take.max(1));
                acc += take;
            }
            boundary.push(1); // one past the boundary
        }
        schedules.push(("boundary+1", boundary));

        for (sched_name, slices) in schedules {
            let (s, d) = drive_direct(&root, 2027, &slices);
            assert_eq!(
                Fingerprint::of(&s, Some(&d)),
                reference,
                "{name}: schedule `{sched_name}` diverged from the one-shot decision"
            );
            assert!(d.is_done(), "{name}: schedule `{sched_name}` never reported done");
        }
    }
}

/// Attack: settled regimes (`EndgameRegime != Normal`) hand off to
/// `LegacyAdaptiveBudget`, and the driver is "0-ULP invariant to the caller's choice
/// of slice size `n`".
///
/// This test compares **full-completion** schedules only. Comparing a truncated
/// `&[27_000]` slice against `&[u32::MAX]` measures budget exhaustion, not
/// invariance: `[27_000]` stops at 27_000 because its slice ran out, while
/// `[u32::MAX]` keeps going. Driven to completion every schedule must agree
/// bit-for-bit on iterations, RNG state, visits, means, `best()`, Bayesian
/// equilibrium, and the driver-level result.
///
/// Note the settled outcomes differ per fixture and both are correct:
/// * `safewin` / `gap_safewin` certify an early stop at exactly 27_000 (the legacy
///   arm sees the same `sole_candidate` at 13_500 and 27_000).
/// * `fastwin` / `comeback` have `sole_candidate() == None` at both checkpoints, so
///   the legacy arm never certifies and legitimately runs to `BATTLE_CAP`.
#[test]
fn settled_regime_handoff_is_slice_invariant() {
    let schedules: [(&str, Vec<u32>); 7] = [
        ("u32::MAX", vec![u32::MAX]),
        ("13.5k + MAX", vec![INTERVAL, u32::MAX]),
        ("27k + MAX", vec![27_000, u32::MAX]),
        ("13.5k + 27k + MAX", vec![INTERVAL, 27_000, u32::MAX]),
        ("8_321 x 35", vec![8_321; 35]),
        ("512 x 600", vec![512; 600]),
        ("MAX + MAX", vec![u32::MAX, u32::MAX]),
    ];

    for (name, root) in [
        ("fastwin", fastwin_root()),
        ("comeback", comeback_root()),
        ("safewin", settled_root()),
        ("gap_safewin", gap_safewin_root()),
    ] {
        // Reference: the coarsest possible schedule.
        let (ref_search, ref_driver) = drive_to_completion(&root, 2027, &[u32::MAX]);
        let reference = Fingerprint::of(&ref_search, Some(&ref_driver));
        assert!(
            ref_driver.is_done(),
            "{name}: driver never finalized on the u32::MAX schedule"
        );
        assert!(
            ref_search.iterations() <= BATTLE_CAP,
            "{name}: iterations {} exceeded the cap",
            ref_search.iterations()
        );

        for (sched_name, slices) in &schedules {
            let (s, d) = drive_to_completion(&root, 2027, slices);
            assert!(
                d.is_done(),
                "{name}: schedule `{sched_name}` never reported done"
            );
            assert_eq!(
                Fingerprint::of(&s, Some(&d)),
                reference,
                "{name}: schedule `{sched_name}` diverged from the one-shot decision"
            );
        }
    }
}

/// Attack: on settled fixtures whose checkpoint ladder *does* certify, the legacy
/// hand-off must stop on the exact 27_000 checkpoint and publish a finalized result,
/// for every slice schedule — including `u32::MAX`, which reaches 27_000 inside a
/// single slice.
///
/// This is the corrected form of the old "B2" probe. The old version asserted this
/// on `fastwin`/`comeback`, where `sole_candidate()` is `None` at both checkpoints,
/// so no certification is even possible; the failure it reported was really
/// "the driver was not finished after being given only 27_000 iterations", which is
/// expected. Here the assertion runs on fixtures with a genuine `>= 0.01` gap.
#[test]
fn handoff_at_an_exact_checkpoint_finalizes_the_driver() {
    for (name, root) in [
        ("safewin", settled_root()),
        ("gap_safewin", gap_safewin_root()),
    ] {
        // Sanity: these fixtures really do certify at the 27k checkpoint.
        let (probe, _) = drive_direct(&root, 2027, &[27_000]);
        assert_eq!(probe.iterations(), 27_000, "{name}: expected the 27k checkpoint");
        assert!(
            sole_candidate(&probe).is_some(),
            "{name}: fixture is not a certification witness (sole_candidate is None)"
        );

        for (sched_name, slices) in [
            ("27k", vec![27_000u32]),
            ("13.5k + 13.5k", vec![INTERVAL, INTERVAL]),
            ("u32::MAX", vec![u32::MAX]),
            ("8_321 x 35", vec![8_321; 35]),
        ] {
            let (s, d) = drive_to_completion(&root, 2027, &slices);
            assert_eq!(
                s.iterations(),
                27_000,
                "{name}: schedule `{sched_name}` stopped at {} instead of the \
                 certified 27_000 checkpoint",
                s.iterations()
            );
            assert!(
                d.is_done(),
                "{name}: driver is not Done after the settled-regime hand-off on \
                 `{sched_name}`; AdaptiveBattleBudget::stopped would report false"
            );
            let res = d
                .result()
                .unwrap_or_else(|| panic!("{name}: `{sched_name}` did not publish a result"));
            assert_eq!(
                res.total_iters, 27_000,
                "{name}: `{sched_name}` result iteration drifted"
            );
            assert_eq!(res.phase_reached, 1, "{name}: `{sched_name}` legacy phase drifted");
            assert!(!res.is_mix, "{name}: `{sched_name}` legacy result must be pure");
            assert!(
                s.root_do_result().is_none(),
                "{name}: `{sched_name}` legacy hand-off leaked a root_do_result"
            );
            assert_eq!(
                s.best(),
                Some(res.choice),
                "{name}: `{sched_name}` best() diverged from the legacy result"
            );
        }
    }
}

/// Attack: the `LegacyAdaptiveBudget` early stop is determined by `sole_candidate`
/// agreement, not by the caller's slice shape. This pins down the mechanism the two
/// tests above depend on, so a future change to the certification rule is caught
/// here rather than silently turning those tests into no-ops.
#[test]
fn legacy_early_stop_tracks_sole_candidate_agreement() {
    for (name, root, expect_stop) in [
        ("safewin", settled_root(), Some(27_000u32)),
        ("gap_safewin", gap_safewin_root(), Some(27_000)),
        ("fastwin", fastwin_root(), None),
        ("comeback", comeback_root(), None),
    ] {
        // `sole_candidate` at the two checkpoints the ladder visits.
        let at_13k = {
            let mut s = root.search(2027);
            s.step(&root.dex, &root.belief, &root.obs, INTERVAL);
            sole_candidate(&s)
        };
        let at_27k = {
            let mut s = root.search(2027);
            s.step(&root.dex, &root.belief, &root.obs, 27_000);
            sole_candidate(&s)
        };
        let regime = {
            let mut s = root.search(2027);
            s.step(&root.dex, &root.belief, &root.obs, 27_000);
            s.endgame_analysis().map(|i| i.regime)
        };
        assert!(
            regime.is_some_and(|r| !matches!(r, EndgameRegime::Normal)),
            "{name}: fixture is not a settled endgame (regime={regime:?})"
        );

        let (s, d) = drive_to_completion(&root, 2027, &[u32::MAX]);
        let same_candidate = at_13k.is_some() && at_13k == at_27k;
        assert_eq!(
            same_candidate,
            expect_stop.is_some(),
            "{name}: sole_candidate agreement ({at_13k:?} vs {at_27k:?}) disagrees with \
             the expected early stop {expect_stop:?}"
        );
        match expect_stop {
            Some(stop) => {
                assert_eq!(s.iterations(), stop, "{name}: certified stop drifted");
                assert!(d.is_done(), "{name}: certified stop must finalize the driver");
                assert_eq!(d.result().map(|r| r.total_iters), Some(stop));
            }
            None => {
                assert_eq!(
                    s.iterations(),
                    BATTLE_CAP,
                    "{name}: uncertified settled root must exhaust the cap"
                );
                assert!(d.is_done(), "{name}: cap exhaustion must still finalize the driver");
            }
        }
    }
}

/// Attack: `step` clamps the slice end to `total_cap`, but the doc also promises
/// `u32::MAX` is safe. Repeated huge slices after the cap must be a no-op.
#[test]
fn root_do_is_idempotent_at_the_cap() {
    let root = contested_root();
    let (mut s, mut budget) = drive(&root, 4242, &[u32::MAX]);
    let first = Fingerprint::of(&s, None);
    assert!(first.iterations <= BATTLE_CAP);
    assert!(budget.stopped());

    for _ in 0..4 {
        let before = Fingerprint::of(&s, None);
        let returned = budget.step(&mut s, &root.dex, &root.belief, &root.obs, u32::MAX);
        assert_eq!(returned, before.iterations, "settled driver advanced iterations");
        assert_eq!(Fingerprint::of(&s, None), before, "settled driver mutated the tree");
    }
    assert_eq!(Fingerprint::of(&s, None), first);
}

/// Attack: the driver must never exceed `BATTLE_CAP`.
#[test]
fn root_do_never_exceeds_the_battle_cap() {
    for root in [contested_root(), fastwin_root(), comeback_root()] {
        let (s, d) = drive_direct(&root, 909, &[u32::MAX, u32::MAX]);
        assert!(s.iterations() <= BATTLE_CAP, "iterations {} > cap", s.iterations());
        let res = d.result().expect("driver must always finalize a result");
        assert!(res.total_iters <= BATTLE_CAP);
        assert_eq!(res.total_iters, s.iterations(), "total_iters drifted");
    }
}

// ---------------------------------------------------------------------------
// 2. Read-back consistency
// ---------------------------------------------------------------------------

/// Attack: `blind.rs` wires `root_do_result` into `best()` and
/// `decision_policy(EstimatedMix)`. The finalized result must be exactly what those
/// readers observe.
#[test]
fn finalized_result_is_what_best_and_policy_read_back() {
    for (name, root) in [("mirror", contested_root()), ("zapdos", contested_root_b())] {
        let (s, d) = drive_direct(&root, 5150, &[u32::MAX]);
        let res = d.result().expect("driver must finalize a result");
        let published = s
            .root_do_result()
            .unwrap_or_else(|| panic!("{name}: pure-gate result must be published to BlindSearch"));
        assert_eq!(published.choice, res.choice);
        assert_eq!(
            s.best(),
            Some(res.choice),
            "{name}: best() ignored the finalized choice"
        );

        let policy = s
            .decision_policy(crate::decision::PolicyMode::EstimatedMix)
            .expect("EstimatedMix policy must exist");
        let mut got: Vec<(SearchChoice, f64)> = policy
            .actions()
            .iter()
            .map(|row| (row.input, row.probability))
            .collect();
        let mut want = res.policy.clone();
        let key = |c: &SearchChoice| format!("{c:?}");
        got.sort_by_key(|(c, _)| key(c));
        want.sort_by_key(|(c, _)| key(c));
        assert_eq!(got.len(), want.len(), "{name}: policy support changed: {got:?} vs {want:?}");
        for ((gc, gp), (wc, wp)) in got.iter().zip(want.iter()) {
            assert_eq!(gc, wc, "{name}: policy action changed");
            assert!((gp - wp).abs() < 1e-12, "{name}: policy probability changed: {gp} vs {wp}");
        }
    }
}

/// Attack: the one-shot `run_root_double_oracle` and the stepped driver must agree,
/// since the refactor made the one-shot delegate to the same `SteppedRootDo`.
#[test]
fn one_shot_api_matches_the_stepped_driver() {
    for root in [contested_root(), contested_root_b()] {
        let mut one = root.search(31337);
        let one_res = one.run_root_double_oracle(
            &root.dex,
            &root.belief,
            &root.obs,
            RootDoConfig::for_budget(BATTLE_CAP),
        );
        let (stepped, driver) = drive_direct(&root, 31337, &[u32::MAX]);
        let stepped_res = driver.result().expect("stepped result");
        assert_eq!(one_res.choice, stepped_res.choice);
        assert_eq!(one_res.total_iters, stepped_res.total_iters);
        assert_eq!(one_res.phase_reached, stepped_res.phase_reached);
        assert_eq!(one_res.is_mix, stepped_res.is_mix);
        assert_eq!(one_res.support_a, stepped_res.support_a);
        assert_eq!(one_res.max_support_b, stepped_res.max_support_b);
        assert_eq!(one_res.do_rounds, stepped_res.do_rounds);
        assert_eq!(one_res.converged, stepped_res.converged);
        assert_eq!(one_res.policy.len(), stepped_res.policy.len());
        for ((a, pa), (b, pb)) in one_res.policy.iter().zip(stepped_res.policy.iter()) {
            assert_eq!(a, b);
            assert!((pa - pb).abs() < 1e-15);
        }
        assert_eq!(stepped.iterations(), one_res.total_iters);
    }
}

// ---------------------------------------------------------------------------
// 3. Eligibility / legality
// ---------------------------------------------------------------------------

/// Attack: `a1` comes from `eligible_flags`, but the loop phases can extend
/// `active_a` and the sampled mixture. Nothing may escape the eligible set.
#[test]
fn root_do_never_returns_an_ineligible_action() {
    let root = contested_root();
    let mut search = root.search(7);
    search.mask_actions(&[true, false]);
    let mut budget = AdaptiveBattleBudget::default();
    budget.step(&mut search, &root.dex, &root.belief, &root.obs, u32::MAX);
    let res = search.root_do_result().expect("result");
    let blocked = search.actions()[1];
    assert_ne!(res.choice, blocked, "root-DO returned a masked action");
    for (c, _) in &res.policy {
        assert_ne!(*c, blocked, "root-DO policy contains a masked action");
    }
    assert_eq!(search.best(), Some(res.choice));
}

/// Attack: with exactly one eligible action the driver short-circuits at
/// `elig_idxs.len() <= 1` and must not touch the tree at all.
#[test]
fn single_eligible_action_short_circuits_without_search() {
    let root = contested_root();
    let mut search = root.search(11);
    search.mask_actions(&[false, true]);
    let mut budget = AdaptiveBattleBudget::default();
    let done = budget.step(&mut search, &root.dex, &root.belief, &root.obs, u32::MAX);
    assert_eq!(done, 0, "single-eligible root must not burn iterations");
    assert_eq!(search.iterations(), 0);
    let res = search.root_do_result().expect("short-circuit result");
    assert_eq!(res.choice, search.actions()[1]);
    assert_eq!(res.policy, vec![(search.actions()[1], 1.0)]);
    assert!(res.converged);
}

// ---------------------------------------------------------------------------
// 4. Legacy hand-off paths
// ---------------------------------------------------------------------------

/// Attack: the legacy hand-off comment claims `search.root_do_result` stays `None`
/// so `best()` keeps legacy endgame selection. A leaked result silently overrides it.
/// The driver's own `result()` must still be populated (callers of `SteppedRootDo`
/// read it), and it must agree with `best()`.
#[test]
fn forced_switch_and_settled_roots_stay_on_the_legacy_path() {
    for (name, root) in [
        ("forced_switch", forced_switch_root()),
    ] {
        // `safewin`/`fastwin`/`comeback` are covered by
        // `settled_regime_handoff_is_slice_invariant` and
        // `legacy_early_stop_tracks_sole_candidate_agreement`.
        let (s, d) = drive_direct(&root, 99, &[u32::MAX]);
        assert!(d.is_done(), "{name}: driver never reported done");
        assert!(
            s.root_do_result().is_none(),
            "{name}: legacy hand-off leaked a root_do_result into BlindSearch"
        );
        let res = d.result().expect("{name}: driver must still finalize a result");
        assert_eq!(res.phase_reached, 1, "{name}: legacy result must report phase 1");
        assert!(!res.is_mix);
        assert_eq!(s.best(), Some(res.choice), "{name}: best() diverged from the legacy result");
        assert!(
            s.iterations() < BATTLE_CAP,
            "{name}: legacy early stop did not fire ({} iters)",
            s.iterations()
        );
    }
}

/// Attack: `AdaptiveBattleBudget::step` on a caller pre-stepped search must stay in
/// legacy mode (`search.iterations() > 0` at Init). If it silently switched to
/// Phase 1a, evidence-installing tests would restart from a dirty tree.
#[test]
fn pre_stepped_search_keeps_legacy_adaptive_mode() {
    let root = contested_root();
    let mut a = root.search(1234);
    let mut b = root.search(1234);
    a.step(&root.dex, &root.belief, &root.obs, 777);
    b.step(&root.dex, &root.belief, &root.obs, 777);
    assert_eq!(a.visits(), b.visits());

    let mut budget = AdaptiveBattleBudget::default();
    let done = budget.step(&mut a, &root.dex, &root.belief, &root.obs, u32::MAX);
    assert_eq!(done % INTERVAL, 0, "pre-stepped root did not stop on a checkpoint (done={done})");
    assert!(done < BATTLE_CAP, "pre-stepped root ran to the cap");
    assert!(a.root_do_result().is_none(), "pre-stepped root must not publish a root-DO result");
}

// ---------------------------------------------------------------------------
// 5. Config totality
// ---------------------------------------------------------------------------

/// Attack: `for_budget` is called with arbitrary caps. It must be total, monotone,
/// and the documented `81k` pure-gate ladder must hold at the shipped cap.
/// (Below `9_000` the documented `max(512)` floors apply, so sub-budgets may
/// legitimately exceed a degenerate cap — that is the contract, not a bug.)
#[test]
fn for_budget_is_total_and_monotone() {
    let caps = [0u32, 1, 511, 512, 8_999, 9_000, 9_001, 27_000, 81_000, BATTLE_CAP, u32::MAX];
    let mut prev_phase1a = 0u32;
    for &cap in &caps {
        let cfg = RootDoConfig::for_budget(cap);
        assert_eq!(cfg.total_cap, cap, "total_cap must round-trip cap={cap}");
        // Every sub-budget is floored at 512 and never exceeds the effective cap.
        let effective = cap.max(9_000).max(512);
        for (name, v) in [
            ("phase1a", cfg.phase1a),
            ("oracle_iters", cfg.oracle_iters),
            ("phase2", cfg.phase2),
            ("polish_unit", cfg.polish_unit),
        ] {
            assert!(v >= 512, "cap={cap}: {name}={v} below the documented 512 floor");
            assert!(v <= effective, "cap={cap}: {name}={v} exceeds the effective cap {effective}");
        }
        assert!(cfg.phase1a >= prev_phase1a, "phase1a not monotone at cap={cap}");
        prev_phase1a = cfg.phase1a;
        if cap >= BATTLE_CAP {
            assert_eq!(
                cfg.phase1a + cfg.oracle_iters + cfg.phase2,
                81_000,
                "documented 81k pure-gate ladder drifted"
            );
            assert_eq!(cfg.phase1a, 40_500);
            assert_eq!(cfg.oracle_iters, 13_500);
            assert_eq!(cfg.phase2, 27_000);
            assert_eq!(cfg.polish_unit, 9_000);
        }
    }
}

/// Attack: a driver built for a tiny cap must terminate and finalize rather than
/// spin or panic.
#[test]
fn tiny_cap_driver_terminates_and_finalizes() {
    for root in [contested_root(), fastwin_root(), comeback_root()] {
        let mut search = root.search(55);
        let cfg = RootDoConfig::for_budget(9_000);
        let mut driver = SteppedRootDo::new(cfg);
        let done = driver.step(&mut search, &root.dex, &root.belief, &root.obs, u32::MAX);
        assert!(done <= 9_000, "tiny-cap driver overshot: {done}");
        assert!(driver.is_done(), "tiny-cap driver must terminate");
        let res = driver.result().expect("tiny-cap driver must finalize");
        assert!(res.total_iters <= 9_000);
        assert_eq!(res.total_iters, search.iterations());
    }
}

// ---------------------------------------------------------------------------
// 6. Legacy budget arithmetic (still shipped for forced/settled roots)
// ---------------------------------------------------------------------------

/// Attack: `LegacyAdaptiveBudget::step` computes
/// `next = target.min(done + INTERVAL - done % INTERVAL)`. From an arbitrary
/// starting iteration it must make progress and never exceed the cap.
#[test]
fn legacy_budget_always_makes_progress_and_respects_the_cap() {
    use crate::adaptive_budget::LegacyAdaptiveBudget;
    let root = forced_switch_root();
    for start in [0u32, 1, 13_499, 13_500, 13_501, 242_999] {
        let mut search = root.search(3);
        if start > 0 {
            search.step(&root.dex, &root.belief, &root.obs, start.min(BATTLE_CAP));
        }
        let before = search.iterations();
        let mut budget = LegacyAdaptiveBudget::default();
        let after = budget.step(&mut search, &root.dex, &root.belief, &root.obs, 1, BATTLE_CAP);
        assert!(after >= before, "start={start}: budget went backwards");
        assert!(after <= BATTLE_CAP, "start={start}: budget overshot ({after})");
        if after == before {
            assert!(
                before >= BATTLE_CAP || before == 0 || budget.stopped,
                "start={start}: budget stalled at {before} without certification"
            );
        }
    }
}

/// Attack: the legacy early stop must land on an exact `INTERVAL` checkpoint.
#[test]
fn legacy_stop_lands_on_an_exact_checkpoint() {
    let root = forced_switch_root();
    let (s, _) = drive(&root, 8080, &[u32::MAX]);
    assert!(s.iterations() < BATTLE_CAP, "forced switch must early-stop");
    assert_eq!(
        s.iterations() % INTERVAL,
        0,
        "legacy stop iteration {} is not on a checkpoint boundary",
        s.iterations()
    );
}

// ---------------------------------------------------------------------------
// 7. Mixture sanity
// ---------------------------------------------------------------------------

/// Attack: a finalized mixture must be a genuine distribution over distinct
/// eligible actions, with `policy_support` matching the nonzero count. Covers every
/// terminal path (pure-gate, loop convergence, legacy hand-off, cap exhaustion).
#[test]
fn finalized_mixtures_are_distributions_over_distinct_eligible_actions() {
    for (name, root) in [
        ("mirror", contested_root()),
        ("zapdos", contested_root_b()),
        ("fastwin", fastwin_root()),
        ("comeback", comeback_root()),
        ("safewin", settled_root()),
        ("forced", forced_switch_root()),
    ] {
        for seed in 0..8u64 {
            let (s, d) = drive_direct(&root, seed, &[u32::MAX]);
            let res = d.result().expect("driver must always finalize a result");
            let sum: f64 = res.policy.iter().map(|(_, p)| p).sum();
            assert!(
                (sum - 1.0).abs() < 1e-9,
                "{name}/seed={seed}: policy sums to {sum}"
            );
            assert!(
                res.policy.iter().all(|(_, p)| *p > 0.0),
                "{name}/seed={seed}: zero-probability entry in policy"
            );
            let mut acts: Vec<String> =
                res.policy.iter().map(|(c, _)| format!("{c:?}")).collect();
            let n = acts.len();
            acts.sort();
            acts.dedup();
            assert_eq!(acts.len(), n, "{name}/seed={seed}: duplicate action in policy");
            if res.is_mix {
                assert!(res.policy.len() >= 2, "{name}/seed={seed}: is_mix with one action");
                assert_eq!(res.policy_support, res.policy.len());
            } else {
                assert_eq!(res.policy.len(), 1, "{name}/seed={seed}: pure result with multi policy");
                assert_eq!(res.policy_support, 1);
            }
            assert!(
                res.policy.iter().any(|(c, _)| *c == res.choice),
                "{name}/seed={seed}: choice is not in the reported policy"
            );
            // Every policy action must be legal at the root.
            for (c, _) in &res.policy {
                assert!(
                    s.actions().contains(c),
                    "{name}/seed={seed}: policy action {c:?} is not a root action"
                );
            }
            assert_eq!(res.total_iters, s.iterations(), "{name}/seed={seed}: total_iters drift");
        }
    }
}
