use super::*;
use crate::adaptive_budget::AdaptiveBattleBudget;
use crate::endgame_root::EndgameRegime;

fn battle_root() -> (Dex, Belief, Observer, BlindSearch) {
    let dex = conformance::load_dex();
    let team: [PokemonSet; 1] = serde_json::from_value(serde_json::json!([{
        "name": "Starmie", "species": "Starmie", "level": 50, "moves": ["Surf", "Return"]
    }]))
    .unwrap();
    let mut battle = Battle::from_fixture(&dex, "1,2,3,4", &team, &team).unwrap();
    for side in 0..2 {
        battle.choose(&dex, side, "team 1").unwrap();
    }
    let observer = Observer::new(&battle, 0);
    let belief = Belief::pinned_from_battle(&battle, &observer);
    let config = RmConfig {
        rule: crate::smmcts::SelRule::Ucb,
        c: 0.4,
        ..Default::default()
    };
    let mut search = BlindSearch::new(&battle, &dex, config, 0, 77);
    search.step(&dex, &belief, &observer, 1);
    assert_eq!(search.eligible_flags(), [true, true]);
    assert_eq!(search.root_types.len(), 1);
    assert_eq!(search.root_types[0].replies, 2);
    (dex, belief, observer, search)
}

// Install accumulated observations in an already initialized two-action root.
// The first 96 samples belong to the world warmup and the rest are mature.
fn install_evidence(search: &mut BlindSearch, counts: [[u32; 2]; 2], means: [[f64; 2]; 2]) {
    let stats = &mut search.root_types[0];
    search.joint.clear();
    search.joint_index.clear();
    search.done = 0;
    for own in 0..2 {
        search.my_n[own] = counts[own].iter().sum();
        search.done += search.my_n[own];
        search.my_w[own] = 0.0;
        search.endgame.w2[own] = 0.0;
        for reply in 0..2 {
            let n = counts[own][reply];
            let mean = means[own][reply];
            let sum = f64::from(n) * mean;
            let late_n = if own == 0 && reply == 0 { n - 96 } else { n };
            let index = own * 2 + reply;
            stats.cells[index] = (n, sum);
            stats.late_cells[index] = (late_n, f64::from(late_n) * mean);
            search.my_w[own] += sum;
            search.endgame.w2[own] += sum * mean;
            let action = stats.reply_acts[reply];
            search.joint_index.insert((own, action), index);
            search.joint.push((own, action, n, sum));
        }
    }
    stats.samples = search.done;
    stats.late_samples = search.done - 96;
}

#[test]
fn observed_counter_keeps_the_safe_visit_leader() {
    let (_, _, _, mut search) = battle_root();
    // The leader returns 0.55 against either reply. The challenger returns 0.70
    // against the common reply and loses every time against the other one.
    for rare in [48, 47] {
        install_evidence(
            &mut search,
            [[40_000 - rare, rare], [3_375 - rare, rare]],
            [[0.55, 0.55], [0.70, 0.0]],
        );
        assert_eq!(
            search.endgame_analysis().unwrap().regime,
            EndgameRegime::Normal
        );
        let eq = search.bayesian_equilibrium().unwrap();
        assert_eq!(
            search.best(),
            Some(search.actions()[0]),
            "{rare} observations per row against the counter, policy {:?}, override value {}",
            eq.policy,
            eq.override_value,
        );
    }
}

#[test]
fn safewin_can_stop_when_only_the_inapplicable_mixed_override_disagrees() {
    let (dex, belief, observer, mut search) = battle_root();
    let mut budget = AdaptiveBattleBudget::default();
    for (checkpoint, rival_reply_counts, leader_second) in [
        (40_500, [1_700, 1_675], 2_000),
        (54_000, [1_800, 1_775], 2_500),
    ] {
        // Advance from the last guidance refresh to each checkpoint through the real driver.
        // The alternative is refuted by the common reply but helps in the normal-regime LP.
        let remaining = checkpoint % 256;
        let leader_first =
            checkpoint - remaining - leader_second - rival_reply_counts.iter().sum::<u32>();
        install_evidence(
            &mut search,
            [[leader_first, leader_second], rival_reply_counts],
            [[0.86, 0.50], [0.15, 0.95]],
        );
        assert_eq!(
            budget.step(&mut search, &dex, &belief, &observer, remaining),
            checkpoint
        );
        assert_eq!(
            search.endgame_analysis().unwrap().regime,
            EndgameRegime::SafeWin
        );
        assert_eq!(search.best(), Some(search.actions()[0]));
        let q = search.root_search_q();
        assert!(q[0] - q[1] > 0.01);
    }
    assert_eq!(
        budget.step(&mut search, &dex, &belief, &observer, 1),
        54_000,
        "two consecutive SafeWin checkpoints selected the same clear leader",
    );
}

#[test]
fn checkpoint_uses_the_current_value_gap_when_the_rival_catches_up() {
    let (dex, belief, observer, mut search) = battle_root();
    let mut budget = AdaptiveBattleBudget::default();
    install_evidence(
        &mut search,
        [[12_899, 200], [200, 200]],
        [[0.55, 0.55], [0.53, 0.53]],
    );
    assert_eq!(
        budget.step(&mut search, &dex, &belief, &observer, 1),
        13_500
    );

    // From the last guidance refresh before 27k, give the exploring rival
    // improved evaluations. Its current value closes the gap before readout.
    install_evidence(
        &mut search,
        [[26_080, 300], [250, 250]],
        [[0.55, 0.55], [0.53, 0.53]],
    );
    search.step_with_leaf(&dex, &belief, &observer, 119, &mut |_, _, _| 0.62);
    assert_eq!(
        budget.step(&mut search, &dex, &belief, &observer, 1),
        27_000
    );
    let current = search.bayesian_equilibrium().unwrap().action_values;
    assert!(
        (current[0] - current[1]).abs() < 0.01,
        "current {current:?}"
    );
    assert_eq!(search.best(), Some(search.actions()[0]));
    assert_eq!(
        budget.step(&mut search, &dex, &belief, &observer, 1),
        27_001,
        "checkpoint certified a lead using cached {:?} despite current {current:?}",
        search.root_search_q(),
    );
}
