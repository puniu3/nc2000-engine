//! Search, Hidden Power and cached leaf evaluation regressions.

use gen2_castle_bot::belief::{
    compute_opponent_belief, is_candidate_legal, is_dmg_boost_item_for_mon, BeliefEvalConfig,
    BeliefPool,
};
use gen2_castle_bot::belief_dag::{BeliefDagConfig, LeafKind};
use gen2_castle_bot::is_duct::{search_worlds_is_duct, IsDuctConfig};
use gen2_castle_bot::leaf_net::{
    eval_vnet_with_weights, eval_vnet_with_weights_lut, extract_vnet_features,
    extract_vnet_features_with_lut, VnetWeights, VnetWorldLut, FIELD_FEATS, LEGACY_FIELD_FEATS_V4,
    MON_FEATS,
};
use gen2_castle_bot::observer::Observer;
use gen2_castle_bot::physics::{
    eval_physics_detailed, eval_physics_detailed_with_lut, swap_battle_sides, swap_bench_slots,
    PhysicsWorldLut,
};
use gen2_castle_bot::protocol::BeliefDagBot;
use gen2_castle_bot::world_builder::{WorldBuilderConfig, WorldParticle, WorldSet};
use gen2_castle_engine::dex_data::{
    item_from_name, move_from_name, species_from_name, ITEM_NONE, MOVE_HIDDENPOWER, TYPE_BUG,
    TYPE_DARK, TYPE_DRAGON, TYPE_ELECTRIC, TYPE_FIGHTING, TYPE_FIRE, TYPE_FLYING, TYPE_GRASS,
    TYPE_GROUND, TYPE_ICE, TYPE_POISON, TYPE_PSYCHIC, TYPE_WATER,
};
use gen2_castle_engine::state::{
    stat_idx, vol_flag, BattleState, BattleStatic, MonStatic, Phase, Status, Weather, Winner,
};
use gen2_castle_engine::step::exact_single_hit_bounds;
use gen2_castle_engine::{Action, BattleRng, Gen5Rng};
use serde_json::json;
use std::sync::{Mutex, MutexGuard};

static THREADS_LOCK: Mutex<()> = Mutex::new(());

struct ThreadCountGuard {
    _lock: MutexGuard<'static, ()>,
}

impl ThreadCountGuard {
    fn lock_with(threads: usize) -> Self {
        let lock = THREADS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gen2_castle_bot::threads::set_default_threads(threads);
        Self { _lock: lock }
    }
}

impl Drop for ThreadCountGuard {
    fn drop(&mut self) {
        gen2_castle_bot::threads::set_default_threads(1);
    }
}

fn mv(name: &str) -> u8 {
    move_from_name(name).unwrap_or_else(|| panic!("unknown move {name}"))
}

fn mon(
    species: &str,
    max_hp: u16,
    stats: [u16; 5],
    moves: &[&str],
    item: &str,
    hp_type: u8,
    hp_power: u8,
) -> MonStatic {
    let mut mvs = [0u8; 4];
    for (i, &name) in moves.iter().take(4).enumerate() {
        mvs[i] = mv(name);
    }
    MonStatic::new(
        species_from_name(species).unwrap_or_else(|| panic!("unknown species {species}")),
        50,
        max_hp,
        stats,
        mvs,
        if item.is_empty() {
            ITEM_NONE
        } else {
            item_from_name(item).unwrap_or_else(|| panic!("unknown item {item}"))
        },
        1,
        hp_type,
        hp_power,
        255,
    )
}

fn duel(a: MonStatic, b: MonStatic, hp: [u16; 2]) -> (BattleState, BattleStatic) {
    let info = BattleStatic::new(
        [a, MonStatic::default(), MonStatic::default()],
        [b, MonStatic::default(), MonStatic::default()],
    );
    let mut st = BattleState::new(&info);
    st.mons[0][0].set_hp(hp[0]);
    st.mons[1][0].set_hp(hp[1]);
    (st, info)
}

fn world_set_2(
    (s0, i0): (BattleState, BattleStatic),
    (s1, i1): (BattleState, BattleStatic),
) -> WorldSet {
    WorldSet {
        particles: vec![
            WorldParticle {
                state: s0,
                info: i0,
                weight: 0.5,
                raw_weight: 0.5,
                opp_picked: [0, 1, 2],
                own_picked: [0, 1, 2],
                threat_mask: 0,
            },
            WorldParticle {
                state: s1,
                info: i1,
                weight: 0.5,
                raw_weight: 0.5,
                opp_picked: [0, 1, 2],
                own_picked: [0, 1, 2],
                threat_mask: 0,
            },
        ],
        exact_cartesian: true,
        legal_picks: 2,
    }
}

fn make_weights(d_mon: usize, h1: usize, h2: usize, fld_f: usize, seed: u64) -> VnetWeights {
    let mut rng = Gen5Rng::new(seed);
    let side_dim = 3 * d_mon + fld_f;
    let mut next_f = || -> f32 { ((rng.random(10_000) as f32 / 10_000.0) * 2.0 - 1.0) * 0.25 };
    let w_mon: Vec<f32> = (0..d_mon * MON_FEATS).map(|_| next_f()).collect();
    let b_mon: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
    let u_emb: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
    let w1_self: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
    let w1_opp: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
    let b1: Vec<f32> = (0..h1).map(|_| next_f()).collect();
    let w2: Vec<f32> = (0..h2 * h1).map(|_| next_f()).collect();
    let b2: Vec<f32> = (0..h2).map(|_| next_f()).collect();
    let w_out: Vec<f32> = (0..h2).map(|_| next_f()).collect();
    let w_lin: Vec<f32> = (0..side_dim).map(|_| next_f()).collect();
    VnetWeights::from_raw_with_dims(
        d_mon, h1, h2, MON_FEATS, fld_f, 0.5, 3.0, w_mon, b_mon, u_emb, &w1_self, &w1_opp, b1, w2,
        b2, w_out, w_lin,
    )
    .expect("valid VnetWeights dimensions")
}

#[test]
fn is_duct_prefers_a_shared_1v1_win_to_incompatible_followups() {
    // The foe must use Splash once. After a delay, a slow bulky foe and a
    // fast frail foe need different replies. Seismic Toss wins now in both.
    let own = mon(
        "Scyther",
        176,
        [161, 131, 106, 131, 145],
        &["Splash", "Seismic Toss", "Quick Attack", "Return"],
        "",
        TYPE_DARK,
        70,
    );
    let make_foe = |def: u16, spe: u16| {
        let foe = mon(
            "Scyther",
            176,
            [161, def, 106, 131, spe],
            &["Splash", "Return"],
            "",
            TYPE_DARK,
            70,
        );
        let (mut st, info) = duel(own, foe, [1, 26]);
        st.mons[1][0].pp[0] = 1;
        st.set_encore_slot(1, 0);
        st.set_encore_turns(1, 2);
        (st, info)
    };
    let ws = world_set_2(make_foe(86, 156), make_foe(131, 120));

    let cfg = IsDuctConfig {
        iterations: 2_000,
        leaf_kind: LeafKind::PhysicsFast,
        ..IsDuctConfig::default()
    };
    let res = search_worlds_is_duct(&ws, 0, &cfg, 1);

    assert_ne!(
        res.chosen_action,
        Action::move_slot(0),
        "delayed a certain win, policy={:?}, action_q={:?}",
        res.policy,
        res.action_q
    );
    assert_eq!(
        res.chosen_action,
        Action::move_slot(1),
        "IS-DUCT must choose guaranteed Turn-1 Seismic Toss (slot 1), got {:?} (policy={:?})",
        res.chosen_action,
        res.policy
    );
}

#[test]
fn is_duct_d1_infoset_eliminates_indistinguishable_depth1_strategy_fusion() {
    // Both worlds emit a 100% identical Turn-1 public observation after `Splash`
    // (same speed order, same foe move `Splash`, same Leftovers heal 50 -> 61).
    // On Turn 2, `Seismic Toss` (50 dmg < 61) no longer KOs, World 0 requires `Return`
    // (low def, high spd), and World 1 requires `Surf` (high def, low spd).
    // Without `use_d1_infoset`, PIMC cheats at Depth 1 (`Splash` Q ~ 1.0).
    // With `use_d1_infoset`, Depth-1 InfoSet folding deflates `Splash` Q to ~0.50
    // and selects guaranteed Turn-1 `Seismic Toss` (`Q = 1.0`).
    let own = mon(
        "Scyther",
        176,
        [165, 131, 165, 131, 145],
        &["Splash", "Seismic Toss", "Return", "Surf"],
        "",
        TYPE_DARK,
        70,
    );
    let make_foe = |def: u16, spd: u16| {
        let foe = mon(
            "Scyther",
            176,
            [161, def, 106, spd, 120],
            &["Splash", "Return"],
            "Leftovers",
            TYPE_DARK,
            70,
        );
        let (mut st, info) = duel(own, foe, [1, 50]);
        st.mons[1][0].pp[0] = 1;
        st.set_encore_slot(1, 0);
        st.set_encore_turns(1, 2);
        (st, info)
    };
    let ws = world_set_2(make_foe(50, 250), make_foe(250, 50));

    let base_cfg = IsDuctConfig {
        iterations: 4_000,
        leaf_kind: LeafKind::PhysicsFast,
        bound_work_budget: 0,
        delegate_1v1_to_dag: false,
        use_d1_infoset: false,
        ..IsDuctConfig::default()
    };
    let pimc_res = search_worlds_is_duct(&ws, 0, &base_cfg, 1);
    assert!(
        pimc_res.action_q[0] > 0.90,
        "sanity check: PIMC without d1_infoset should overestimate Splash Q near 1.0, got {:?}",
        pimc_res.action_q
    );

    let d1_cfg = IsDuctConfig {
        use_d1_infoset: true,
        ..base_cfg
    };
    let d1_res = search_worlds_is_duct(&ws, 0, &d1_cfg, 1);
    assert_eq!(
        d1_res.chosen_action,
        Action::move_slot(1),
        "IS-DUCT with use_d1_infoset must choose Seismic Toss (slot 1), got {:?} (q={:?})",
        d1_res.chosen_action,
        d1_res.action_q
    );
    assert!(
        d1_res.action_q[0] < 0.65,
        "Depth-1 InfoSet folding must deflate Splash Q near 0.50 (got {:?})",
        d1_res.action_q
    );

    // Same Depth-1 strategy-fusion puzzle must also pass under Multi-World Root-Parallel
    // mode (`T = 2`) with `0-ULP` repeatability across repeated runs.
    let (par_a, par_b) = {
        let _tg = ThreadCountGuard::lock_with(2);
        let a = search_worlds_is_duct(&ws, 0, &d1_cfg, 1);
        let b = search_worlds_is_duct(&ws, 0, &d1_cfg, 1);
        (a, b)
    };

    assert_eq!(par_a.chosen_action, Action::move_slot(1));
    assert!(
        par_a.action_q[0] < 0.65,
        "parallel d1_infoset must deflate Splash Q below 0.65, got {:?}",
        par_a.action_q
    );
    assert_eq!(par_a.chosen_action, par_b.chosen_action);
    assert_eq!(par_a.value.to_bits(), par_b.value.to_bits());
    assert_eq!(par_a.leaf_evals, par_b.leaf_evals);
    assert_eq!(par_a.waves, 2);
    for (a, b) in par_a.action_q.iter().zip(par_b.action_q.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "0-ULP parallel action_q mismatch");
    }
}

#[test]
fn is_duct_early_stopping_cuts_dominant_turns_and_preserves_contested_turns() {
    let _tg = ThreadCountGuard::lock_with(1);
    // 1. Dominant position: Seismic Toss (slot 1) wins Turn 1 (1.0), all other moves lose (0.0).
    let own = mon(
        "Scyther",
        176,
        [100, 100, 100, 100, 145],
        &["Splash", "Seismic Toss", "Tail Whip", "Growl"],
        "",
        TYPE_DARK,
        70,
    );
    let foe = mon(
        "Scyther",
        176,
        [180, 130, 100, 130, 120],
        &["Return"],
        "",
        TYPE_DARK,
        70,
    );
    let (st_dom, info_dom) = duel(own, foe, [1, 50]);
    let cfg_full = IsDuctConfig {
        iterations: 30_000,
        leaf_kind: LeafKind::PhysicsFast,
        bound_work_budget: 0,
        early_stop_interval: 0,
        ..IsDuctConfig::default()
    };
    let res_full = gen2_castle_bot::search_open_is_duct(&st_dom, &info_dom, 0, &cfg_full, 42);

    // 1a. With Bayesian Root LP enabled (`!root_lp_v1`), safe early stop waits until
    //     `best_n > 0.92 * 30_000` (27_600 -> checkpoint 28_000 or 29_000) and matches full chosen_action.
    let cfg_es_lp = IsDuctConfig {
        early_stop_interval: 1_000,
        ..cfg_full
    };
    let res_dom_lp = gen2_castle_bot::search_open_is_duct(&st_dom, &info_dom, 0, &cfg_es_lp, 42);
    assert_eq!(res_dom_lp.chosen_action, res_full.chosen_action);
    assert_eq!(res_dom_lp.chosen_action, Action::move_slot(1));
    assert!(
        res_dom_lp.nodes_expanded >= 27_600 && res_dom_lp.nodes_expanded < 30_000,
        "LP-safe early stop must trigger strictly after 92% budget, got {}",
        res_dom_lp.nodes_expanded
    );
    let pol_sum: f64 = res_dom_lp.policy.iter().sum();
    assert!((pol_sum - 1.0).abs() < 1e-9, "policy sum must be 1.0, got {pol_sum}");

    // 1b. With pure visit-argmax (`use_root_bayes_lp: false`), safe early stop triggers once
    //     `best_n > second_n + rem` (~16_000 / 30_000) and matches full chosen_action.
    let cfg_es_nolp = IsDuctConfig {
        use_root_bayes_lp: false,
        ..cfg_es_lp
    };
    let res_dom_nolp =
        gen2_castle_bot::search_open_is_duct(&st_dom, &info_dom, 0, &cfg_es_nolp, 42);
    assert_eq!(res_dom_nolp.chosen_action, Action::move_slot(1));
    assert!(
        res_dom_nolp.nodes_expanded > 15_000 && res_dom_nolp.nodes_expanded <= 20_000,
        "visit-unovertakable early stop expected in (15k, 20k], got {}",
        res_dom_nolp.nodes_expanded
    );

    // 1c. With `mix_margin > 0`, safe early stop must NOT trigger early.
    let cfg_es_mix = IsDuctConfig {
        mix_margin: 0.02,
        ..cfg_es_nolp
    };
    let res_dom_mix = gen2_castle_bot::search_open_is_duct(&st_dom, &info_dom, 0, &cfg_es_mix, 42);
    assert_eq!(res_dom_mix.nodes_expanded, 30_000);

    // 2. Contested/tied position: two identical winning moves (Seismic Toss & Night Shade -> 50 dmg)
    // must NOT stop early because rival visits stay close (`best_n <= second_n + rem`).
    let own_tied = mon(
        "Scyther",
        176,
        [100, 100, 100, 100, 145],
        &["Seismic Toss", "Night Shade"],
        "",
        TYPE_DARK,
        70,
    );
    let (st_tied, info_tied) = duel(own_tied, foe, [1, 50]);
    let cfg_tied = IsDuctConfig {
        iterations: 8_000,
        ..cfg_es_nolp
    };
    let res_tied = gen2_castle_bot::search_open_is_duct(&st_tied, &info_tied, 0, &cfg_tied, 42);
    assert_eq!(
        res_tied.nodes_expanded, 8_000,
        "tied moves must not stop early, got {}",
        res_tied.nodes_expanded
    );
}

#[test]
fn is_duct_mixed_terminal_and_ongoing_worlds_must_not_return_illegal_pass() {
    let own = mon(
        "Snorlax",
        266,
        [161, 116, 116, 161, 81],
        &["Body Slam", "Earthquake"],
        "",
        TYPE_DARK,
        70,
    );
    let foe = mon("Blissey", 362, [61, 61, 126, 186, 106], &["Seismic Toss"], "", TYPE_DARK, 70);
    let (mut term_st, info) = duel(own, foe, [266, 0]);
    term_st.mons[1][0].set_status(Status::Fnt);
    term_st.set_winner(Winner::P1);
    assert_eq!(term_st.phase(), Phase::Done);

    let (live_st, info2) = duel(own, foe, [266, 362]);
    assert_eq!(live_st.phase(), Phase::Normal);

    let ws = world_set_2((term_st, info), (live_st, info2));
    let cfg = IsDuctConfig {
        iterations: 128,
        bound_work_budget: 0,
        leaf_kind: LeafKind::PhysicsFast,
        ..IsDuctConfig::default()
    };
    let res = search_worlds_is_duct(&ws, 0, &cfg, 1);
    assert_ne!(
        res.chosen_action,
        Action::PASS,
        "IS-DUCT extracted root actions only from terminal particle 0 and returned illegal Action::PASS"
    );
}

#[test]
fn protocol_uses_hidden_power_strength_with_fainted_bench_on_join() {
    // At the observed HP, the supplied 50 BP cannot KO without a
    // critical hit, while assuming 70 BP would make the KO certain.
    // The first request also omits max HP for both fainted teammates.
    let own_f_zard_50 = MonStatic::new(
        species_from_name("Charizard").unwrap(),
        50,
        184,
        [123, 130, 161, 137, 152],
        [mv("Hidden Power"), mv("Fire Blast"), 0, 0],
        ITEM_NONE,
        2, // Female
        TYPE_FIGHTING,
        50,
        255,
    );
    let own_f_zard_70 = MonStatic::new(
        species_from_name("Charizard").unwrap(),
        50,
        184,
        [123, 130, 161, 137, 152],
        [mv("Hidden Power"), mv("Fire Blast"), 0, 0],
        ITEM_NONE,
        2,
        TYPE_FIGHTING,
        70,
        255,
    );
    let foe_snorlax = mon("Snorlax", 266, [162, 117, 117, 162, 82], &["Tackle"], "", TYPE_DARK, 70);
    let (st50, info50) = duel(own_f_zard_50, foe_snorlax, [1, 52]);
    let (st70, info70) = duel(own_f_zard_70, foe_snorlax, [1, 52]);
    let (lo50, hi50, cr50) =
        exact_single_hit_bounds(&st50, &info50, 0, MOVE_HIDDENPOWER, false, None).unwrap();
    let (lo70, hi70, _) =
        exact_single_hit_bounds(&st70, &info70, 0, MOVE_HIDDENPOWER, false, None).unwrap();
    assert!(
        hi50 < 52 && lo70 >= 52,
        "setup sanity: 50 BP ({lo50}..={hi50}, cr={cr50}) must fail to non-crit KO 52 HP while hardcoded 70 BP ({lo70}..={hi70}) guarantees KO"
    );

    let dag_cfg = BeliefDagConfig {
        node_budget: 64,
        leaf_kind: LeafKind::PhysicsFast,
        ..BeliefDagConfig::default()
    };
    let wb_cfg = WorldBuilderConfig { k_worlds: 4, ..WorldBuilderConfig::default() };
    let mut bot = BeliefDagBot::with_configs(0, 1, BeliefPool::empty(), dag_cfg, wb_cfg);

    for line in [
        "|player|p1|P1",
        "|player|p2|P2",
        "|poke|p1|Charizard, L50, F",
        "|poke|p1|Magikarp, L50, M",
        "|poke|p1|Caterpie, L50, M",
        "|poke|p2|Snorlax, L50, M",
        "|poke|p2|Magikarp, L50, M",
        "|poke|p2|Caterpie, L50, M",
        "|start",
        "|switch|p1a: Charizard|Charizard, L50, F|1/184",
        "|switch|p2a: Magikarp|Magikarp, L50, M|0 fnt",
        "|faint|p2a: Magikarp",
        "|switch|p2a: Caterpie|Caterpie, L50, M|0 fnt",
        "|faint|p2a: Caterpie",
        "|switch|p2a: Snorlax|Snorlax, L50, M|52/266",
        "|turn|1",
        "|move|p2a: Snorlax|Tackle|p1a: Charizard",
    ] {
        bot.push_line(line);
    }

    let req = json!({
        "active": [{
            "moves": [
                {"move": "Hidden Power Fighting", "id": "hiddenpowerfighting50", "pp": 24, "maxpp": 24, "disabled": false},
                {"move": "Fire Blast", "id": "fireblast", "pp": 8, "maxpp": 8, "disabled": false}
            ]
        }],
        "side": {
            "name": "P1",
            "id": "p1",
            "pokemon": [
                {
                    "ident": "p1: Charizard",
                    "details": "Charizard, L50, F",
                    "condition": "1/184",
                    "active": true,
                    "stats": {"atk": 123, "def": 130, "spa": 161, "spd": 137, "spe": 152},
                    "moves": ["hiddenpowerfighting50", "fireblast"],
                    "item": ""
                },
                {
                    "ident": "p1: Magikarp",
                    "details": "Magikarp, L50, M",
                    "condition": "0 fnt",
                    "active": false,
                    "stats": {"atk": 60, "def": 105, "spa": 65, "spd": 70, "spe": 130},
                    "moves": ["splash"],
                    "item": ""
                },
                {
                    "ident": "p1: Caterpie",
                    "details": "Caterpie, L50, M",
                    "condition": "0 fnt",
                    "active": false,
                    "stats": {"atk": 80, "def": 85, "spa": 70, "spd": 70, "spe": 95},
                    "moves": ["tackle"],
                    "item": ""
                }
            ]
        }
    });

    let legal = vec!["move hiddenpowerfighting50".to_string(), "move fireblast".to_string()];
    let decision = bot.choose(&req, &legal, true).expect("bot choice");
    assert_eq!(decision.fallbacks, 0, "search should run without fallback");
    assert_eq!(decision.choice.as_deref(), Some("move fireblast"));
}

#[test]
fn foresight_preserves_fighting_hidden_power_against_ghost() {
    // After the resistance message, damage against a Ghost under Foresight
    // must remain compatible with the actual Fighting Hidden Power.
    let gengar = mon("Gengar", 166, [116, 111, 181, 126, 161], &["Night Shade"], "", TYPE_DARK, 70);
    let alakazam = mon(
        "Alakazam",
        161,
        [99, 94, 186, 136, 171],
        &["Hidden Power", "Foresight"],
        "",
        TYPE_FIGHTING,
        70,
    );

    let (mut st, info) = duel(gengar, alakazam, [166, 161]);
    st.set_foresight(0, true);
    let (d_lo, d_hi, _) =
        exact_single_hit_bounds(&st, &info, 1, MOVE_HIDDENPOWER, false, None).unwrap();
    assert!(d_hi >= d_lo && d_lo > 0);
    let actual_dmg = d_hi;
    let rem_hp = 166 - actual_dmg;

    let mut obs = Observer::new(0);
    obs.own_exact_stats[0] = Some([166, 116, 111, 181, 126, 161]);
    obs.own_exact_items[0] = Some(ITEM_NONE);
    obs.own_exact_stats[1] = Some([176, 116, 111, 141, 126, 141]);
    obs.own_exact_items[1] = Some(ITEM_NONE);

    let lines = [
        "|player|p1|P1",
        "|player|p2|P2",
        "|poke|p1|Gengar, L50, M",
        "|poke|p1|Venomoth, L50, M",
        "|poke|p1|Snorlax, L50, M",
        "|poke|p2|Alakazam, L50, M",
        "|poke|p2|Snorlax, L50, M",
        "|poke|p2|Zapdos, L50, M",
        "|start",
        "|switch|p1a: Venomoth|Venomoth, L50, M|176/176",
        "|switch|p2a: Alakazam|Alakazam, L50, M|100/100",
        "|turn|1",
        "|move|p2a: Alakazam|Hidden Power|p1a: Venomoth",
        "|-resisted|p1a: Venomoth",
        "|switch|p1a: Gengar|Gengar, L50, M|166/166",
        "|turn|2",
        "|move|p2a: Alakazam|Foresight|p1a: Gengar",
        "|-start|p1a: Gengar|Foresight",
        "|turn|3",
        "|move|p2a: Alakazam|Hidden Power|p1a: Gengar",
    ];
    for line in lines {
        obs.push_line(line);
    }
    obs.push_line(&format!("|-damage|p1a: Gengar|{rem_hp}/166"));

    let fighting_bit = 1u16;
    let mask = obs.opp().roster[0].hp_type_mask;
    assert_ne!(
        mask & fighting_bit,
        0,
        "Observer erased true TYPE_FIGHTING from hp_type_mask (0x{mask:04X}) after Foresight + exact damage ({actual_dmg}) against Ghost!"
    );
}

#[test]
fn proven_boost_items_match_the_chosen_hidden_power_type() {
    // The first four boosting items and the first four candidate types
    // are disjoint. Truncating both lists independently loses every match.
    let own_mon = mon("Snorlax", 266, [161, 116, 116, 161, 81], &["Body Slam"], "", TYPE_DARK, 70);
    let own_roster = [own_mon; 6];

    let mut obs = Observer::new(0);
    for line in [
        "|player|p1|P1",
        "|player|p2|P2",
        "|poke|p1|Snorlax, L50, M",
        "|poke|p1|Snorlax, L50, M",
        "|poke|p1|Snorlax, L50, M",
        "|poke|p2|Zapdos, L50|item",
        "|poke|p2|Snorlax, L50, M|item",
        "|poke|p2|Raikou, L50|item",
        "|start",
        "|switch|p1a: Snorlax|Snorlax, L50, M|266/266",
        "|switch|p2a: Zapdos|Zapdos, L50|100/100",
        "|turn|1",
        "|move|p2a: Zapdos|Hidden Power|p1a: Snorlax",
    ] {
        obs.push_line(line);
    }
    let mut hp_mask = 0u16;
    for t in [
        TYPE_FLYING,
        TYPE_POISON,
        TYPE_GROUND,
        TYPE_BUG,
        TYPE_FIRE,
        TYPE_WATER,
        TYPE_GRASS,
        TYPE_ELECTRIC,
        TYPE_PSYCHIC,
        TYPE_ICE,
        TYPE_DRAGON,
        TYPE_DARK,
    ] {
        hp_mask |= 1u16 << (t - TYPE_FIGHTING);
    }
    obs.sides[1].roster[0].proven_dmg_boost_item = true;
    obs.sides[1].roster[0].hp_type_mask = hp_mask;

    let belief = compute_opponent_belief(
        &obs,
        &BeliefPool::empty(),
        &own_roster,
        None,
        &BeliefEvalConfig::default(),
    );
    let zapdos_cands = &belief.slot_cands[0];
    assert!(!zapdos_cands.is_empty());
    for c in zapdos_cands {
        assert!(
            is_dmg_boost_item_for_mon(&c.spec),
            "Belief emitted mismatched TypeBoost item={} with hp_type={} (fails is_dmg_boost_item_for_mon!)",
            c.spec.item,
            c.spec.hp_type()
        );
        assert!(
            is_candidate_legal(&c.spec, &obs.opp().roster[0]),
            "Belief emitted deductively illegal candidate (item={}, hp_type={})",
            c.spec.item,
            c.spec.hp_type()
        );
    }
}

#[test]
fn vnet_and_physics_lut_parity_across_shapes_and_edge_states() {
    let p1 = [
        mon(
            "Marowak",
            166,
            [131, 161, 101, 131, 96],
            &["Bonemerang", "Hidden Power", "Belly Drum", "Substitute"],
            "Thick Club",
            TYPE_BUG,
            70,
        ),
        mon(
            "Pikachu",
            141,
            [106, 81, 101, 91, 141],
            &["Thunder", "Hidden Power", "Surf", "Quick Attack"],
            "Light Ball",
            TYPE_ICE,
            70,
        ),
        mon(
            "Snorlax",
            266,
            [161, 116, 116, 161, 81],
            &["Self-Destruct", "Super Fang", "Rest", "Sleep Talk"],
            "Leftovers",
            TYPE_FIRE,
            70,
        ),
    ];
    let p2 = [
        mon(
            "Ditto",
            154,
            [99, 99, 99, 99, 99],
            &["Pursuit", "Stomp", "Moonlight", "Pain Split"],
            "Metal Powder",
            TYPE_DARK,
            70,
        ),
        mon(
            "Gengar",
            166,
            [116, 111, 181, 126, 161],
            &["Giga Drain", "Dream Eater", "Destiny Bond", "Explosion"],
            "Bright Powder",
            TYPE_FIGHTING,
            70,
        ),
        mon(
            "Forretress",
            181,
            [141, 191, 111, 111, 91],
            &["Spikes", "Rapid Spin", "Pin Missile", "Counter"],
            "Gold Berry",
            TYPE_ELECTRIC,
            70,
        ),
    ];
    let info = BattleStatic::new(p1, p2);
    let base = BattleState::new(&info);

    let weights_list = [
        make_weights(28, 48, 24, FIELD_FEATS, 101),
        make_weights(16, 32, 16, FIELD_FEATS, 102),
        make_weights(28, 32, 16, FIELD_FEATS, 103),
        make_weights(16, 48, 24, FIELD_FEATS, 104),
        make_weights(28, 48, 24, LEGACY_FIELD_FEATS_V4, 105),
        make_weights(16, 32, 16, LEGACY_FIELD_FEATS_V4, 106),
        make_weights(17, 23, 11, FIELD_FEATS, 107),
    ];
    let luts: Vec<VnetWorldLut> =
        weights_list.iter().map(|w| VnetWorldLut::new_with_weights(&info, w)).collect();
    let phys_lut = PhysicsWorldLut::new(&info);

    let mut rng = Gen5Rng::new(0x5EED_CAFE);
    let weathers = [Weather::None, Weather::Rain, Weather::Sun, Weather::Sandstorm];
    let statuses = [
        Status::None,
        Status::Brn,
        Status::Par,
        Status::Slp,
        Status::Frz,
        Status::Psn,
        Status::Tox,
    ];
    let masks = [[0b111, 0b111], [0b111, 0b001], [0b011, 0b101], [0b001, 0b001]];

    for case in 0..80usize {
        let mut st = base;
        st.set_active_idx(0, (rng.random(3)) as usize);
        st.set_active_idx(1, (rng.random(3)) as usize);
        let w = weathers[rng.random(4) as usize];
        st.set_weather(w, if w == Weather::None { 0 } else { 3 });
        st.set_spikes(0, rng.random(2) == 1);
        st.set_spikes(1, rng.random(2) == 1);
        st.set_reflect_turns(0, rng.random(4) as u8);
        st.set_reflect_turns(1, rng.random(4) as u8);
        st.set_lightscreen_turns(0, rng.random(4) as u8);
        st.set_lightscreen_turns(1, rng.random(4) as u8);
        st.set_foresight(0, rng.random(4) == 0);
        st.set_foresight(1, rng.random(4) == 0);
        if rng.random(4) == 0 {
            st.set_vol(0, vol_flag::MINIMIZE);
        }
        if rng.random(4) == 0 {
            st.set_vol(1, vol_flag::MINIMIZE);
        }
        if rng.random(4) == 0 {
            st.set_vol(0, vol_flag::FOCUS_ENERGY);
        }
        if rng.random(3) == 0 {
            st.sub_hp[0] = (rng.random(40) + 1) as u8;
        }
        if rng.random(3) == 0 {
            st.sub_hp[1] = (rng.random(40) + 1) as u8;
        }
        for side in 0..2 {
            for stat in [
                stat_idx::ATK,
                stat_idx::DEF,
                stat_idx::SPA,
                stat_idx::SPD,
                stat_idx::SPE,
                stat_idx::ACC,
                stat_idx::EVA,
            ] {
                if rng.random(5) == 0 {
                    st.set_boost(side, stat, (rng.random(7) as i8) - 3);
                }
            }
            for slot in 0..3 {
                let mhp = info.mon(side, slot).max_hp();
                if rng.random(5) == 0 && slot != st.active_idx(side) {
                    st.mons[side][slot].set_hp(0);
                    st.mons[side][slot].set_status(Status::Fnt);
                } else {
                    let hp = match rng.random(4) {
                        0 => mhp,
                        1 => 1,
                        _ => (rng.random(mhp as u32) as u16).max(1),
                    };
                    st.mons[side][slot].set_hp(hp);
                    let status = statuses[rng.random(statuses.len() as u32) as usize];
                    st.mons[side][slot].set_status(status);
                    if status == Status::Slp {
                        st.mons[side][slot].set_sleep_turns((rng.random(3) + 1) as u8);
                    }
                }
                // Mutate PP (full, partial, or 0 for Struggle)
                match rng.random(4) {
                    0 => {}
                    1 => st.mons[side][slot].pp = [0; 4],
                    _ => {
                        for mi in 0..4 {
                            if rng.random(3) == 0 {
                                st.mons[side][slot].pp[mi] = 0;
                            } else if st.mons[side][slot].pp[mi] > 1 {
                                st.mons[side][slot].pp[mi] -= 1;
                            }
                        }
                    }
                }
                // Mutate item_src (consumed, stolen, unchanged)
                if rng.random(4) == 0 {
                    st.set_item_src(side, slot, rng.random(7) as u8);
                }
            }
        }
        let mask = masks[case % masks.len()];
        // Ensure active slots are always revealed
        let mask = [mask[0] | (1u8 << st.active_idx(0)), mask[1] | (1u8 << st.active_idx(1))];

        // Physics LUT parity (fast & bellman)
        for bellman in [false, true] {
            let p_no = eval_physics_detailed(&st, &info, mask, bellman);
            let p_lu = eval_physics_detailed_with_lut(&st, &info, mask, bellman, Some(&phys_lut));
            assert_eq!(
                p_no.value.to_bits(),
                p_lu.value.to_bits(),
                "case {case} bellman={bellman}: PhysicsWorldLut value mismatch no={} lut={}",
                p_no.value,
                p_lu.value
            );
            assert_eq!(
                p_no.logit.to_bits(),
                p_lu.logit.to_bits(),
                "case {case} bellman={bellman}: PhysicsWorldLut logit mismatch"
            );
        }

        // Feature extraction LUT parity
        let f_no = extract_vnet_features(&st, &info, mask);
        let f_lu = extract_vnet_features_with_lut(&st, &info, mask, Some(&luts[0]));
        assert_eq!(
            f_no.s0_logit.to_bits(),
            f_lu.s0_logit.to_bits(),
            "case {case}: s0_logit LUT mismatch"
        );
        for s in 0..2 {
            for sl in 0..3 {
                for k in 0..MON_FEATS {
                    assert_eq!(
                        f_no.mon[s][sl][k].to_bits(),
                        f_lu.mon[s][sl][k].to_bits(),
                        "case {case}: mon[{s}][{sl}][{k}] LUT mismatch: no={} lut={}",
                        f_no.mon[s][sl][k],
                        f_lu.mon[s][sl][k]
                    );
                }
            }
            for k in 0..FIELD_FEATS {
                assert_eq!(
                    f_no.field[s][k].to_bits(),
                    f_lu.field[s][k].to_bits(),
                    "case {case}: field[{s}][{k}] LUT mismatch: no={} lut={}",
                    f_no.field[s][k],
                    f_lu.field[s][k]
                );
            }
        }

        // Full VnetWeights LUT parity across all shapes + antisymmetry + bench-perm
        for (wi, (w, lut)) in weights_list.iter().zip(&luts).enumerate() {
            let v_no = eval_vnet_with_weights(&st, &info, mask, w);
            let v_lu = eval_vnet_with_weights_lut(&st, &info, mask, w, Some(lut));
            assert_eq!(
                v_no.to_bits(),
                v_lu.to_bits(),
                "case {case} weights#{wi} ({},{},{},fld={}): VnetWeights LUT mismatch no={v_no} lut={v_lu}",
                w.d_mon,
                w.h1,
                w.h2,
                w.fld_f
            );
            let (sw_s, sw_i) = swap_battle_sides(&st, &info);
            let v_sw = eval_vnet_with_weights(&sw_s, &sw_i, [mask[1], mask[0]], w);
            assert_eq!(
                v_sw.to_bits(),
                (1.0 - v_no).to_bits(),
                "case {case} weights#{wi}: side-swap antisymmetry broken"
            );
            let (bp_s, bp_i) = swap_bench_slots(&st, &info, 0);
            let bp_mask = {
                let mut m0 = 0u8;
                let act = st.active_idx(0);
                let mut bs = [0usize; 2];
                let mut n = 0;
                for sl in 0..3 {
                    if sl != act {
                        bs[n] = sl;
                        n += 1;
                    }
                }
                if (mask[0] & (1 << act)) != 0 {
                    m0 |= 1 << act;
                }
                if (mask[0] & (1 << bs[0])) != 0 {
                    m0 |= 1 << bs[1];
                }
                if (mask[0] & (1 << bs[1])) != 0 {
                    m0 |= 1 << bs[0];
                }
                [m0, mask[1]]
            };
            let v_bp = eval_vnet_with_weights(&bp_s, &bp_i, bp_mask, w);
            assert_eq!(
                v_bp.to_bits(),
                v_no.to_bits(),
                "case {case} weights#{wi}: bench-permutation invariance broken"
            );
        }
    }

    // Also test ForceSwitch and BatonPass phases with VnetWorldLut parity
    for phase in [
        Phase::ForceSwitchP1,
        Phase::ForceSwitchP2,
        Phase::ForceSwitchBoth,
        Phase::BatonPassP1,
        Phase::BatonPassP2,
    ] {
        let mut st = base;
        st.set_phase(phase);
        if matches!(phase, Phase::ForceSwitchP1 | Phase::ForceSwitchBoth) {
            st.mons[0][0].set_hp(0);
            st.mons[0][0].set_status(Status::Fnt);
        }
        if matches!(phase, Phase::ForceSwitchP2 | Phase::ForceSwitchBoth) {
            st.mons[1][0].set_hp(0);
            st.mons[1][0].set_status(Status::Fnt);
        }
        for (wi, (w, lut)) in weights_list.iter().zip(&luts).enumerate() {
            for mask in [[0b111, 0b111], [0b111, 0b011]] {
                let v_no = eval_vnet_with_weights(&st, &info, mask, w);
                let v_lu = eval_vnet_with_weights_lut(&st, &info, mask, w, Some(lut));
                assert_eq!(
                    v_no.to_bits(),
                    v_lu.to_bits(),
                    "phase={phase:?} mask={mask:?} weights#{wi}: VnetWeights LUT mismatch no={v_no} lut={v_lu}"
                );
            }
        }
    }
}
