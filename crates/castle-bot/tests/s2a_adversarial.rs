//! Adversarial S2a checks. Use the public protocol boundary or a small explicit
//! posterior so the expected worlds can be counted independently.
use gen2_castle_bot::{
    belief::{gen2_hp_from_dvs, mon_canonical_key},
    observer::SUBSETS_6_3,
    *,
};
use gen2_castle_engine::{
    dex_data::*, legal_actions, state::vol_flag, step::exact_single_hit_bounds, Action,
    BattleState, BattleStatic, MonStatic, Phase, Winner,
};
use serde_json::json;

fn mv(name: &str) -> u8 {
    move_from_name(name).unwrap()
}

fn mon(name: &str, gender: u8, moves: &[&str]) -> MonStatic {
    let mut ids = [MOVE_NONE; 4];
    for (id, name) in ids.iter_mut().zip(moves) {
        *id = mv(name);
    }
    synthesize_mon_static(
        species_from_name(name).unwrap(),
        50,
        gender,
        ITEM_NONE,
        ids,
        None,
        u16::MAX,
        None,
    )
}

fn roster() -> [MonStatic; 6] {
    [
        mon(
            "Snorlax",
            1,
            &["Body Slam", "Rest", "Sleep Talk", "Rollout"],
        ),
        mon("Zapdos", 0, &["Thunderbolt", "Rest"]),
        mon("Gengar", 1, &["Perish Song", "Spite"]),
        mon("Raikou", 0, &["Thunderbolt"]),
        mon("Starmie", 0, &["Surf"]),
        mon("Marowak", 1, &["Earthquake"]),
    ]
}

fn details(m: MonStatic) -> String {
    let gender = ["", ", M", ", F"][m.gender() as usize];
    format!(
        "{}, L{}{gender}",
        SPECIES_KEYS[m.species as usize],
        m.level()
    )
}

fn send_out(obs: &mut Observer, side: usize, m: MonStatic) {
    let hp = m.max_hp();
    obs.push_line(&format!(
        "|switch|p{side}a: {}|{}|{hp}/{hp}",
        SPECIES_KEYS[m.species as usize],
        details(m)
    ));
}

fn setup(ours: [MonStatic; 6], theirs: [MonStatic; 6]) -> (Observer, OwnTeamState) {
    let mut obs = Observer::new(0);
    for (side, team) in [(1, ours), (2, theirs)] {
        for m in team {
            let item = if m.item == ITEM_NONE { "" } else { "|item" };
            obs.push_line(&format!("|poke|p{side}|{}{item}", details(m)));
        }
    }
    send_out(&mut obs, 1, ours[0]);
    send_out(&mut obs, 2, theirs[0]);
    obs.push_line("|turn|1");
    assert_eq!(obs.deduction_conflicts, 0);
    assert!(!obs.out_of_scope);
    (obs, OwnTeamState::from_roster_and_pick(ours, [0, 1, 2]))
}

fn reconstruct(
    obs: &Observer,
    own: &OwnTeamState,
    opp: [MonStatic; 6],
) -> (BattleState, BattleStatic) {
    assert_eq!(obs.deduction_conflicts, 0);
    assert!(!obs.out_of_scope);
    materialize_world(obs, own, [0, 1, 2], [opp[0], opp[1], opp[2]])
}

fn posterior(obs: &Observer, own: &OwnTeamState, pool: &BeliefPool) -> OpponentBelief {
    compute_opponent_belief(obs, pool, &own.roster, None, &BeliefEvalConfig::default())
}

#[test]
fn raw_pick_odds_use_unit_temperature() {
    let (obs, _) = setup(roster(), roster());
    let mut ev = [0.; 60];
    ev[0] = 1.;
    let p = compute_pick_posterior(
        &obs,
        Some(&ev),
        &WorldBuilderConfig::raw_unhedged(6).belief_cfg,
    );
    assert!(
        (p[0] / p[1] - 1f64.exp()).abs() < 1e-12,
        "odds = {}",
        p[0] / p[1]
    );
}

#[test]
fn switching_does_not_change_the_observed_lead() {
    let (mut obs, _) = setup(roster(), roster());
    send_out(&mut obs, 2, roster()[1]);
    assert_eq!(obs.opp().legal_pick_count(), 4);
    let mut ev = [0.; 60];
    // Only [0,1,2] with Zapdos LEADING has a premium. Snorlax led.
    ev[1] = 1.;
    let p = compute_pick_posterior(&obs, Some(&ev), &BeliefEvalConfig::default());
    assert_eq!(p[0], p[1], "impossible lead changed the odds: {p:?}");
}

#[test]
fn legal_pick_floor_survives_normalization() {
    let (obs, _) = setup(roster(), roster());
    let mut ev = [0.; 60];
    ev[0] = 12.;
    let cfg = BeliefEvalConfig::default();
    let p = compute_pick_posterior(&obs, Some(&ev), &cfg);
    let floor = cfg.pick_floor_ratio / obs.opp().legal_pick_count() as f64;
    assert!(p[1] >= floor - 1e-12, "{} < {floor}", p[1]);
}

#[test]
fn switch_only_feed_does_not_index_missing_bench() {
    // Observer explicitly accepts logs without |poke|. There is no complete
    // three-mon world yet, so returning no worlds is also acceptable here.
    let mut obs = Observer::new(0);
    send_out(&mut obs, 2, roster()[0]);
    let own = OwnTeamState::from_roster_and_pick(roster(), [0, 1, 2]);
    let _ = build_worlds_from_obs(
        &obs,
        &BeliefPool::empty(),
        &own,
        None,
        &WorldBuilderConfig::default(),
    );
}

#[test]
fn audit_support_distinguishes_deductive_legality_and_recovers_ood_move_on_reveal() {
    let (mut obs, own) = setup(roster(), roster());
    let mut train = roster();
    train[0] = mon("Snorlax", 1, &["Body Slam", "Rest", "Sleep Talk", "Curse"]);
    train[5] = mon("Machamp", 1, &["Cross Chop"]);
    let pool = BeliefPool::from_components(
        vec![PoolTeam {
            id: "train".into(),
            weight: 1.,
            sets: train,
        }],
        vec![],
        vec![],
    );
    let bel = posterior(&obs, &own, &pool);
    assert_eq!(bel.matching_shells, 0);
    assert!(obs.verify_against_truth(&roster(), &[0, 1, 2]).is_empty());
    let truth = roster()[0];
    // Before an unseen out-of-pool move (`Rollout`) is revealed, deductive legality holds (100%)
    // even though finite-prior `slot_cands` cannot enumerate all C(80,4) unseen movesets.
    assert!(bel.pick_probs[0] > 0.);
    for (i, m) in roster().iter().enumerate() {
        assert!(is_candidate_legal(m, &obs.opp().roster[i]));
        assert!(!bel.slot_cands[i].is_empty());
    }
    // The moment the unseen OOD move (`Rollout`) is revealed, Tier-3 co-occurrence synthesis
    // immediately recovers the exact true moveset `[Body Slam, Rest, Sleep Talk, Rollout]` with >0 mass!
    obs.push_line("|move|p2a: snorlax|Rollout|p1a: snorlax");
    let bel_after = posterior(&obs, &own, &pool);
    assert!(
        bel_after.slot_cands[0]
            .iter()
            .any(|c| c.spec.moves == truth.moves && c.weight > 0.),
        "failed to recover OOD moves {:?} after reveal from {:?}",
        truth.moves,
        bel_after.slot_cands[0]
    );
}

#[test]
fn empty_pool_does_not_teach_magikarp_surf() {
    let mut team = roster();
    team[0] = mon("Magikarp", 1, &["Splash", "Tackle", "Flail"]);
    let (obs, own) = setup(roster(), team);
    let bel = posterior(&obs, &own, &BeliefPool::empty());
    assert!(bel.slot_cands[0]
        .iter()
        .all(|c| !c.spec.moves.contains(&mv("Surf"))));
}

#[test]
fn level_transfer_respects_raikou_reflect_gate() {
    // ARCHITECTURE §3.1 explicitly excludes Reflect on level 50 Raikou.
    let (obs, own) = setup(roster(), roster());
    let high = synthesize_mon_static(
        roster()[3].species,
        55,
        0,
        ITEM_NONE,
        [mv("Reflect"), mv("Thunderbolt"), 0, 0],
        None,
        u16::MAX,
        None,
    );
    let pool = BeliefPool::from_components(vec![], vec![(high, 1.)], vec![]);
    let bel = posterior(&obs, &own, &pool);
    assert!(bel.slot_cands[3]
        .iter()
        .all(|c| !c.spec.moves.contains(&mv("Reflect"))));
}

#[test]
fn itemless_cooccurrences_reach_tier_two() {
    let (obs, own) = setup(roster(), roster());
    let data = json!({"observed_cooccurrences":[{"species":"Snorlax","level":50,"gender":"M",
        "has_item":false,"moves":["Body Slam","Rest"]}]});
    let (sets, partials) = parse_observed_meta_json(&data.to_string()).unwrap();
    assert_eq!(partials.len(), 1);
    let pool = BeliefPool::from_components(vec![], sets, partials);
    let bel = posterior(&obs, &own, &pool);
    assert!(
        bel.slot_cands[0].iter().any(|c| c.tier == 2),
        "{:?}",
        bel.slot_cands[0]
    );
}

#[test]
fn female_snorlax_cannot_inherit_male_hidden_power_strength() {
    let mut team = roster();
    let make = |gender| {
        synthesize_mon_static(
            team[0].species,
            50,
            gender,
            ITEM_NONE,
            [MOVE_HIDDENPOWER, MOVE_REST, 0, 0],
            Some(TYPE_FIGHTING),
            u16::MAX,
            None,
        )
    };
    let male = make(1);
    team[0] = make(2);
    let (mut obs, own) = setup(roster(), team);
    obs.push_line("|move|p2a: snorlax|Hidden Power Fighting|p1a: snorlax");
    assert_eq!(obs.deduction_conflicts, 0);
    let pool = BeliefPool::from_components(vec![], vec![(male, 1.)], vec![]);
    let bel = posterior(&obs, &own, &pool);
    // Female requires Atk DV 0 or 1. Either clears the high attack bit.
    let max_power = gen2_hp_from_dvs(1, 15, 15, 15).1;
    for c in &bel.slot_cands[0] {
        assert!(
            c.spec.hp_power <= max_power,
            "female power {} > {max_power}",
            c.spec.hp_power
        );
    }
}

#[test]
fn duplicate_shell_mass_is_order_invariant() {
    let shell = |weight| PoolTeam {
        id: "same".into(),
        sets: roster(),
        weight,
    };
    let mass = |weights: [f64; 3]| {
        BeliefPool::from_components(weights.map(shell).to_vec(), vec![], vec![]).tier1_teams[0]
            .weight
    };
    assert_eq!(
        mass([0.1, 0.2, 0.3]).to_bits(),
        mass([0.3, 0.2, 0.1]).to_bits()
    );
}

// Restrict to a single fully revealed bring so Item Clause is the only
// dependence and the number of legal joints is known exactly.
fn worlds_for(choices: Vec<(MonStatic, f64)>, item1: u8, cfg: WorldBuilderConfig) -> WorldSet {
    let mut team = roster();
    team[0] = choices[0].0;
    team[1].item = item1;
    let (mut obs, own) = setup(roster(), team);
    send_out(&mut obs, 2, team[1]);
    send_out(&mut obs, 2, team[2]);
    assert_eq!(obs.opp().legal_pick_count(), 1);
    let candidate = |spec, weight| MonCandidate {
        spec,
        weight,
        tier: 2,
        log_lik: 0.,
        threat_mask: classify_threats(&spec, None),
    };
    let mut slot_cands: Vec<_> = team.into_iter().map(|m| vec![candidate(m, 1.)]).collect();
    slot_cands[0] = choices.into_iter().map(|(m, w)| candidate(m, w)).collect();
    let mut pick_probs = [0.; 20];
    assert_eq!(SUBSETS_6_3[0], [0, 1, 2]);
    pick_probs[0] = 1.;
    build_worlds(
        &obs,
        &OpponentBelief {
            slot_cands,
            pick_probs,
            matching_shells: 0,
        },
        &own,
        &cfg,
    )
}

fn variants(n: usize) -> Vec<MonStatic> {
    [
        "Curse",
        "Rest",
        "Earthquake",
        "Fire Blast",
        "Thunder",
        "Surf",
        "Double-Edge",
        "Toxic",
        "Protect",
        "Substitute",
    ]
    .into_iter()
    .take(n)
    .map(|name| mon("Snorlax", 1, &["Body Slam", name]))
    .collect()
}

#[test]
fn particle_floor_survives_normalization() {
    let cfg = WorldBuilderConfig {
        k_worlds: 4,
        ..Default::default()
    };
    let choices = variants(4)
        .into_iter()
        .zip([0.997, 0.001, 0.001, 0.001])
        .collect();
    let ws = worlds_for(choices, ITEM_NONE, cfg);
    assert_eq!(ws.particles.len(), 4);
    for p in ws.particles {
        assert!(
            p.weight >= cfg.threat_floor / 4. - 1e-12,
            "weight = {}",
            p.weight
        );
    }
}

#[test]
fn exact_cartesian_counts_after_item_clause() {
    let choices = variants(10)
        .into_iter()
        .enumerate()
        .map(|(i, mut m)| {
            m.item = if i < 8 {
                ITEM_LEFTOVERS
            } else {
                ITEM_QUICKCLAW
            };
            (m, if i < 8 { 0.12 } else { 0.02 })
        })
        .collect();
    let ws = worlds_for(choices, ITEM_LEFTOVERS, WorldBuilderConfig::raw_unhedged(4));
    assert_eq!(
        ws.particles.len(),
        2,
        "the two noncolliding tail choices both fit in K"
    );
    assert!(ws.exact_cartesian);
    assert!(ws.particles.iter().all(|p| (p.weight - 0.5).abs() < 1e-12));
}

#[test]
fn item_clause_repair_recomputes_threats() {
    let mut m = roster()[0];
    m.item = ITEM_LEFTOVERS;
    let ws = worlds_for(vec![(m, 1.)], ITEM_LEFTOVERS, WorldBuilderConfig::default());
    let p = &ws.particles[0];
    assert!(satisfies_item_clause(p.info.teams[1].map(|s| s.item)));
    let expected = p.info.teams[1]
        .iter()
        .fold(0, |mask, s| mask | classify_threats(s, None));
    assert_eq!(p.threat_mask, expected);
}

struct MidRoll;
impl gen2_castle_engine::BattleRng for MidRoll {
    fn random(&mut self, n: u32) -> u32 {
        n / 2
    }
}

fn action(m: MonStatic, name: &str) -> Action {
    Action::move_slot(m.moves.iter().position(|&x| x == mv(name)).unwrap())
}

fn opening(own: &OwnTeamState, opp: [MonStatic; 6], actions: [Action; 2]) -> BattleState {
    let info = BattleStatic::new(own.picked.map(|r| own.roster[r]), [opp[0], opp[1], opp[2]]);
    let mut st = BattleState::new(&info);
    gen2_castle_engine::step_noop(&mut st, &info, actions, &mut MidRoll);
    st
}

#[test]
fn baton_pass_pause_only_allows_replacement() {
    let mut team = roster();
    team[0] = mon("Jolteon", 1, &["Baton Pass", "Thunderbolt"]);
    let (mut obs, own) = setup(team, roster());
    let expected = opening(
        &own,
        roster(),
        [
            action(team[0], "Baton Pass"),
            action(roster()[0], "Body Slam"),
        ],
    );
    assert_eq!(expected.phase(), Phase::BatonPassP1);
    obs.push_line("|move|p1a: jolteon|Baton Pass|p1a: jolteon");
    let (st, info) = reconstruct(&obs, &own, roster());
    assert_eq!(st.phase(), expected.phase());
    assert_eq!(
        legal_actions(&st, &info, 0),
        legal_actions(&expected, &info, 0)
    );
    assert_eq!(legal_actions(&st, &info, 1).count(), 0);
}

#[test]
fn rollout_continuation_has_only_fight() {
    let (mut obs, own) = setup(roster(), roster());
    let expected = opening(
        &own,
        roster(),
        [action(roster()[0], "Rollout"), action(roster()[0], "Rest")],
    );
    assert_eq!(expected.rollout_cnt(0), 1);
    obs.push_line("|move|p2a: snorlax|Rest|p2a: snorlax");
    obs.push_line("|-fail|p2a: snorlax");
    obs.push_line("|move|p1a: snorlax|Rollout|p2a: snorlax");
    obs.push_line(&format!(
        "|-damage|p2a: snorlax|{}/266",
        expected.active_mon(1).hp()
    ));
    obs.push_line("|turn|2");
    let (st, info) = reconstruct(&obs, &own, roster());
    let mask = legal_actions(&st, &info, 0);
    assert_eq!(mask, legal_actions(&expected, &info, 0));
    assert!(mask.contains(Action::FIGHT));
    assert!(st.locked_first_hit_recv(1));
}

#[test]
fn residual_faint_does_not_damage_the_replacement_twice() {
    let (mut obs, own) = setup(roster(), roster());
    // Start this end-of-turn fragment with the lead in range of sand.
    obs.push_line("|-damage|p1a: snorlax|25/266|[from] residual");
    obs.push_line("|-weather|Sandstorm");
    obs.push_line("|-damage|p1a: snorlax|0 fnt|[from] Sandstorm");
    obs.push_line("|faint|p1a: snorlax");
    obs.push_line("|-damage|p2a: snorlax|233/266|[from] Sandstorm");
    let (mut st, info) = reconstruct(&obs, &own, roster());
    assert_eq!(st.phase(), Phase::ForceSwitchP1);
    gen2_castle_engine::step_noop(
        &mut st,
        &info,
        [Action::switch_slot(1), Action::PASS],
        &mut MidRoll,
    );
    assert_eq!(
        st.active_mon(0).hp(),
        own.roster[1].max_hp(),
        "sandstorm ran again on the incoming Zapdos"
    );
}

#[test]
fn perish_song_preserves_the_caster() {
    let mut team = roster();
    team.swap(0, 2);
    let (mut obs, own) = setup(team, roster());
    let expected = opening(
        &own,
        roster(),
        [action(team[0], "Perish Song"), action(roster()[0], "Rest")],
    );
    assert!(expected.perish_caster(0));
    obs.push_line("|move|p1a: gengar|Perish Song|p1a: gengar");
    obs.push_line("|-start|p1a: gengar|perish3");
    obs.push_line("|-start|p2a: snorlax|perish3");
    obs.push_line("|turn|2");
    let (st, _) = reconstruct(&obs, &own, roster());
    assert_eq!(st.perish_turns(0), expected.perish_turns(0));
    assert_eq!(st.perish_caster(0), expected.perish_caster(0));
}

#[test]
fn sleep_talk_child_is_not_a_spite_target() {
    let (mut obs, own) = setup(roster(), roster());
    obs.push_line("|-status|p1a: snorlax|slp|[from] move: Rest");
    obs.push_line("|turn|2");
    obs.push_line("|cant|p1a: snorlax|slp");
    obs.push_line("|move|p1a: snorlax|Sleep Talk|p1a: snorlax");
    obs.push_line("|move|p1a: snorlax|Body Slam|p2a: snorlax|[from] move: Sleep Talk");
    obs.push_line("|turn|3");
    let (st, _) = reconstruct(&obs, &own, roster());
    // exec_move explicitly clears last_move for Sleep Talk.
    assert_eq!(st.last_move_slot(0), 4);
}

#[test]
fn force_replacement_clears_spite_target() {
    let mut opp = roster();
    opp.swap(1, 2);
    let (mut obs, own) = setup(roster(), opp);
    obs.push_line("|-damage|p2a: snorlax|25/266|[from] residual");
    obs.push_line("|move|p1a: snorlax|Body Slam|p2a: snorlax");
    obs.push_line("|-damage|p2a: snorlax|0 fnt");
    obs.push_line("|faint|p2a: snorlax");
    send_out(&mut obs, 2, opp[1]);
    obs.push_line("|turn|2");
    let (st, _) = reconstruct(&obs, &own, opp);
    assert!(st.has_vol(0, vol_flag::SPITE_CLEARED) || st.last_move_slot(0) == 4);
}

#[test]
fn tie_with_survivors_is_terminal() {
    let (mut obs, own) = setup(roster(), roster());
    obs.push_line("|tie|");
    assert!(obs.finished);
    let (st, _) = reconstruct(&obs, &own, roster());
    assert_eq!(st.winner(), Winner::Tie);
    assert_eq!(st.phase(), Phase::Done);
}

#[test]
fn thief_uses_victims_source_when_both_teams_have_leftovers() {
    let mut team = roster();
    team[0] = mon("Umbreon", 1, &["Thief"]);
    team[1].item = ITEM_LEFTOVERS;
    let mut opp = roster();
    opp[0].item = ITEM_LEFTOVERS;
    let (mut obs, own) = setup(team, opp);
    let expected = opening(
        &own,
        opp,
        [action(team[0], "Thief"), action(opp[0], "Rest")],
    );
    assert_eq!(expected.item_src(0, 0), 4);
    obs.push_line("|move|p1a: umbreon|Thief|p2a: snorlax");
    obs.push_line("|-item|p1a: umbreon|Leftovers|[from] move: Thief|[of] p2a: snorlax");
    let (st, _) = reconstruct(&obs, &own, opp);
    assert_eq!(st.item_src(1, 0), 0);
    assert_eq!(
        st.item_src(0, 0),
        expected.item_src(0, 0),
        "aliased teammate's item source"
    );
}

// A damage value produced by step() must have at least one matching roll
// (or be neutral if the event is intentionally excluded from scoring).
fn assert_supported(obs: &Observer, a: MonStatic, d: MonStatic) {
    assert_eq!(obs.damage_events.len(), 1);
    let ev = &obs.damage_events[0];
    let ll = damage_event_log_lik(ev, &a, &d, a.item, d.item);
    assert!(
        ll >= (1f64 / 39.).ln() - 1e-12,
        "engine damage {} scored {ll}",
        ev.dmg_lo
    );
}

fn check_fixed_power(name: &str, happiness: u8) {
    let mut team = roster();
    team[0] = mon("Snorlax", 1, &[name]);
    team[0].happiness = happiness;
    let (mut obs, own) = setup(team, roster());
    let expected = opening(
        &own,
        roster(),
        [Action::move_slot(0), action(roster()[0], "Body Slam")],
    );
    let hp = expected.active_mon(1).hp();
    obs.push_line(&format!("|move|p1a: snorlax|{name}|p2a: snorlax"));
    obs.push_line(&format!("|-damage|p2a: snorlax|{hp}/266"));
    assert_supported(&obs, team[0], roster()[0]);
}

#[test]
fn castle_return_has_fixed_power() {
    check_fixed_power("Return", 0);
}

#[test]
fn castle_frustration_has_fixed_power() {
    check_fixed_power("Frustration", 255);
}

#[test]
fn pursuit_intercept_scores_engine_damage() {
    let mut team = roster();
    team[0] = mon("Umbreon", 1, &["Pursuit"]);
    let (mut obs, own) = setup(team, roster());
    let expected = opening(
        &own,
        roster(),
        [Action::move_slot(0), Action::switch_slot(1)],
    );
    assert_eq!(expected.active_idx(1), 1);
    let hp = expected.mons[1][0].hp();
    obs.push_line("|move|p1a: umbreon|Pursuit|p2a: snorlax");
    obs.push_line(&format!("|-damage|p2a: snorlax|{hp}/266"));
    send_out(&mut obs, 2, roster()[1]);
    assert_supported(&obs, team[0], roster()[0]);
}

#[test]
fn struggle_uses_physical_normal_stab() {
    let (mut obs, own) = setup(roster(), roster());
    let (mut st, info) = reconstruct(&obs, &own, roster());
    st.mons[0][0].pp = [0; 4];
    gen2_castle_engine::step_noop(
        &mut st,
        &info,
        [Action::FIGHT, action(roster()[0], "Body Slam")],
        &mut MidRoll,
    );
    obs.push_line("|move|p1a: snorlax|Struggle|p2a: snorlax");
    obs.push_line(&format!(
        "|-damage|p2a: snorlax|{}/266",
        st.active_mon(1).hp()
    ));
    assert_supported(&obs, roster()[0], roster()[0]);
}

#[test]
fn later_theft_does_not_reprice_an_earlier_hit() {
    let mut team = roster();
    team[0].item = item_from_name("Twisted Spoon").unwrap();
    let mut opp = roster();
    opp.swap(0, 2);
    opp[0] = mon("Gengar", 1, &["Psychic", "Thief"]);
    let (mut obs, own) = setup(team, opp);
    let (st, info) = reconstruct(&obs, &own, opp);
    let (lo, _, _) = exact_single_hit_bounds(&st, &info, 1, mv("Psychic"), false, None).unwrap();
    obs.push_line("|move|p2a: gengar|Psychic|p1a: snorlax");
    obs.push_line(&format!("|-damage|p1a: snorlax|{}/266", 266 - lo));
    assert_supported(&obs, opp[0], team[0]);
    let pool = BeliefPool::from_components(vec![], vec![(opp[0], 1.)], vec![]);
    let score = |o: &Observer| {
        posterior(o, &own, &pool).slot_cands[0]
            .iter()
            .find(|c| mon_canonical_key(&c.spec) == mon_canonical_key(&opp[0]))
            .unwrap()
            .log_lik
    };
    let before = score(&obs);
    obs.push_line("|turn|2");
    obs.push_line("|move|p2a: gengar|Thief|p1a: snorlax");
    let (d, _, _) = exact_single_hit_bounds(&st, &info, 1, mv("Thief"), false, None).unwrap();
    obs.push_line(&format!("|-damage|p1a: snorlax|{}/266", 266 - lo - d));
    obs.push_line("|-item|p2a: gengar|Twisted Spoon|[from] move: Thief|[of] p1a: snorlax");
    assert_eq!(obs.damage_events.len(), 2);
    let theft_ll = damage_event_log_lik(
        &obs.damage_events[1],
        &opp[0],
        &team[0],
        ITEM_NONE,
        team[0].item,
    );
    assert!(
        (score(&obs) - (before + theft_ll)).abs() < 1e-12,
        "joint score {} vs hit-time sum {}",
        score(&obs),
        before + theft_ll
    );
}

#[test]
fn endure_survival_censors_damage_at_one_hp() {
    let mut opp = roster();
    opp[0] = mon("Snorlax", 1, &["Endure"]);
    let (mut obs, own) = setup(roster(), opp);
    let (mut st, info) = reconstruct(&obs, &own, opp);
    st.mons[1][0].set_hp(15);
    obs.push_line("|-damage|p2a: snorlax|15/266|[from] residual");
    gen2_castle_engine::step_noop(
        &mut st,
        &info,
        [action(own.roster[0], "Body Slam"), Action::move_slot(0)],
        &mut MidRoll,
    );
    assert_eq!(st.active_mon(1).hp(), 1);
    obs.push_line("|move|p2a: snorlax|Endure|p2a: snorlax");
    obs.push_line("|-singleturn|p2a: snorlax|Endure");
    obs.push_line("|move|p1a: snorlax|Body Slam|p2a: snorlax");
    obs.push_line("|-damage|p2a: snorlax|1/266");
    assert_supported(&obs, own.roster[0], opp[0]);
}

#[test]
fn observed_meta_honors_explicit_hidden_power_type() {
    let data = json!({"verified_sets":[{"species":"Zapdos","level":50,"has_item":false,
        "moves":["Thunderbolt","Hidden Power Ice","Rest","Sleep Talk"]}]});
    let (sets, _) = parse_observed_meta_json(&data.to_string()).unwrap();
    assert_eq!(sets.len(), 1);
    assert_eq!(sets[0].0.hp_type(), TYPE_ICE);
}

#[test]
fn minimum_hp_and_maximum_attack_require_incompatible_dvs() {
    let mut opp = roster();
    let prior = opp[0];
    // Level 50 Snorlax at 220 max HP forces HP DV 0, so Atk DV
    // must be even. Castle effort 63 thus gives at most 160 Atk.
    opp[0] = synthesize_mon_static(
        prior.species,
        50,
        1,
        ITEM_NONE,
        prior.moves,
        None,
        1,
        Some(220),
    );
    let (obs, own) = setup(roster(), opp);
    assert_eq!(obs.opp().roster[0].hp_dv_mask, 1);
    let pool = BeliefPool::from_components(vec![], vec![(prior, 1.)], vec![]);
    let bel = posterior(&obs, &own, &pool);
    for c in &bel.slot_cands[0] {
        assert!(
            c.spec.stat(0) <= 160,
            "impossible attack {} at 220 HP",
            c.spec.stat(0)
        );
    }
}

#[test]
fn destiny_bond_used_second_survives_turn_boundary() {
    let mut team = roster();
    team.swap(0, 2);
    team[0] = mon("Gengar", 1, &["Destiny Bond"]);
    let mut opp = roster();
    opp.swap(0, 3);
    let (mut obs, own) = setup(team, opp);
    let expected = opening(&own, opp, [Action::move_slot(0), Action::move_slot(0)]);
    assert!(expected.has_vol(0, vol_flag::DESTINY_BOND));
    obs.push_line("|move|p2a: raikou|Thunderbolt|p1a: gengar");
    obs.push_line(&format!(
        "|-damage|p1a: gengar|{}/{}",
        expected.active_mon(0).hp(),
        team[0].max_hp()
    ));
    obs.push_line("|move|p1a: gengar|Destiny Bond|p1a: gengar");
    obs.push_line("|-singlemove|p1a: gengar|Destiny Bond");
    obs.push_line("|turn|2");
    let (st, _) = reconstruct(&obs, &own, opp);
    assert!(st.has_vol(0, vol_flag::DESTINY_BOND));
}

#[test]
fn baton_pass_does_not_resize_substitute() {
    let mut team = roster();
    team[0] = mon("Jolteon", 1, &["Substitute", "Baton Pass"]);
    let (mut obs, own) = setup(team, roster());
    obs.push_line("|move|p1a: jolteon|Substitute|p1a: jolteon");
    obs.push_line("|-start|p1a: jolteon|Substitute");
    let hp = team[0].max_hp();
    obs.push_line(&format!(
        "|-damage|p1a: jolteon|{}/{}|[from] move: Substitute",
        hp - hp / 4,
        hp
    ));
    obs.push_line("|turn|2");
    obs.push_line("|move|p1a: jolteon|Baton Pass|p1a: jolteon");
    send_out(&mut obs, 1, team[1]);
    obs.push_line("|turn|3");
    assert!(obs.own().sub_active);
    let (st, _) = reconstruct(&obs, &own, roster());
    assert_eq!(st.sub_hp[0] as u16, hp / 4);
}

#[test]
fn special_hidden_power_uses_special_stages_and_light_screen() {
    let mut team = roster();
    team[0] = synthesize_mon_static(
        team[0].species,
        50,
        1,
        ITEM_NONE,
        [MOVE_HIDDENPOWER, 0, 0, 0],
        Some(TYPE_ICE),
        u16::MAX,
        None,
    );
    let (mut obs, own) = setup(team, roster());
    obs.push_line("|-boost|p1a: snorlax|spa|1");
    obs.push_line("|-sidestart|p2|Light Screen");
    let (st, info) = reconstruct(&obs, &own, roster());
    assert_eq!(st.boost(0, 2), 1);
    assert!(st.lightscreen_turns(1) > 0);
    let (lo, _, _) = exact_single_hit_bounds(&st, &info, 0, MOVE_HIDDENPOWER, false, None).unwrap();
    obs.push_line("|move|p1a: snorlax|Hidden Power|p2a: snorlax");
    obs.push_line(&format!("|-damage|p2a: snorlax|{}/266", 266 - lo));
    assert_supported(&obs, team[0], roster()[0]);
}

#[test]
fn normal_switch_releases_mean_look() {
    let mut opp = roster();
    opp[0] = mon("Umbreon", 1, &["Mean Look"]);
    let (mut obs, own) = setup(roster(), opp);
    obs.push_line("|move|p2a: umbreon|Mean Look|p1a: snorlax");
    obs.push_line("|-activate|p1a: snorlax|trapped");
    obs.push_line("|turn|2");
    let (mut st, info) = reconstruct(&obs, &own, opp);
    assert!(st.has_vol(0, vol_flag::TRAPPED));
    gen2_castle_engine::step_noop(
        &mut st,
        &info,
        [action(own.roster[0], "Rest"), Action::switch_slot(1)],
        &mut MidRoll,
    );
    assert!(legal_actions(&st, &info, 0).contains(Action::switch_slot(1)));
    send_out(&mut obs, 2, opp[1]);
    obs.push_line("|move|p1a: snorlax|Rest|p1a: snorlax");
    obs.push_line("|-fail|p1a: snorlax");
    obs.push_line("|turn|3");
    let (after, _) = reconstruct(&obs, &own, opp);
    assert!(legal_actions(&after, &info, 0).contains(Action::switch_slot(1)));
}

#[test]
fn rollout_followup_is_free_of_pp_cost() {
    let (mut obs, own) = setup(roster(), roster());
    let act = action(own.roster[0], "Rollout");
    let (mut st, info) = reconstruct(&obs, &own, roster());
    for (turn, choice) in [(1, act), (2, Action::FIGHT)] {
        gen2_castle_engine::step_noop(
            &mut st,
            &info,
            [choice, action(roster()[0], "Body Slam")],
            &mut MidRoll,
        );
        assert_eq!(st.rollout_cnt(0), turn);
        for (s, name) in [(2, "Body Slam"), (1, "Rollout")] {
            let target = 3 - s;
            obs.push_line(&format!("|move|p{s}a: snorlax|{name}|p{target}a: snorlax"));
            obs.push_line(&format!(
                "|-damage|p{target}a: snorlax|{}/266",
                st.active_mon(target - 1).hp()
            ));
        }
        obs.push_line(&format!("|turn|{}", turn + 1));
    }
    let (after, _) = reconstruct(&obs, &own, roster());
    assert_eq!(after.active_mon(0).pp, st.active_mon(0).pp);
}

#[test]
fn untriggered_berserk_gene_cannot_be_held_on_turn_one() {
    let mut opp = roster();
    opp[0].item = ITEM_BERSERKGENE;
    let pool = BeliefPool::from_components(vec![], vec![(opp[0], 1.)], vec![]);
    // Identical has-item preview, but no activation on entry.
    opp[0].item = ITEM_LEFTOVERS;
    let (obs, own) = setup(roster(), opp);
    let (_, ws) = build_worlds_from_obs(&obs, &pool, &own, None, &WorldBuilderConfig::default());
    assert!(!ws.particles.is_empty());
    for p in ws.particles {
        assert_ne!(p.state.mon_item(&p.info, 1, 0), ITEM_BERSERKGENE);
    }
}
