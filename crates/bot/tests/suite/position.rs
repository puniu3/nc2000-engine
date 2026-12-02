//! Hand-entered positions: the spec's own contract.
//!
//! The heavy gate — that a position round-trips a real decision point
//! byte-for-byte — lives in `tests/import.rs`, where the corpus replay
//! already has real trackers to export. What is left here is what that gate
//! cannot see, because it only ever feeds itself specs the exporter wrote:
//! whether a position a HUMAN types is accepted, rejected for the right
//! reason, and analyzed as the thing they described.

use conformance::fixture::repo_root;
use nc2000_bot::import::ProtocolAgent;
use nc2000_bot::position::{synthesize_spec, PositionSpec};
use nc2000_bot::preview::{load_meta_pool, MetaPool};
use nc2000_bot::smmcts::{RmConfig, SelRule};
use nc2000_engine::state::Status;
use serde_json::{json, Value};

fn pool() -> MetaPool {
    load_meta_pool(&repo_root().join("data/meta-pool-v0/meta-pool.json"))
}

fn pool_sets(id: &str) -> Vec<Value> {
    let text =
        std::fs::read_to_string(repo_root().join("data/meta-pool-v0/meta-pool.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["teams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == id)
        .unwrap_or_else(|| panic!("pool team {id}"))["sets"]
        .as_array()
        .unwrap()
        .clone()
}

fn mon(species: &str, level: u64) -> Value {
    json!({"species": species, "level": level})
}

/// Turn 9: our chipped Snorlax is out against their paralysed Zapdos, which
/// has shown Thunderbolt and Drill Peck; their Cloyster is down and Spikes
/// are on their side. Written the way the screen will write it — public
/// facts only for them, exact sets for us.
fn demo_position() -> Value {
    let mine = pool_sets("sample-07"); // Electrode/Tauros/Cloyster/Marowak/Snorlax/Zapdos
    json!({
        "schema": "nc2000-position-v1",
        "side": 0,
        "turn": 9,
        "own_sets": mine,
        "sides": [
            {
                "active": 4,
                "party": [4, 5, 1],
                "mons": [
                    mon("Electrode", 50),
                    json!({"species": "Tauros", "level": 55, "gender": "M", "appeared": true}),
                    mon("Cloyster", 50),
                    mon("Marowak", 55),
                    json!({"species": "Snorlax", "level": 50, "appeared": true, "active": true,
                           "hp_num": 62, "hp_den": 100,
                           "uses": [{"move": "bodyslam", "n": 3}]}),
                    json!({"species": "Zapdos", "level": 55, "appeared": true}),
                ],
            },
            {
                "active": 5,
                "mons": [
                    mon("Exeggutor", 50),
                    mon("Machamp", 50),
                    mon("Miltank", 55),
                    json!({"species": "Cloyster", "level": 50, "appeared": true,
                           "fainted": true, "hp_num": 0, "status": "fnt"}),
                    mon("Snorlax", 50),
                    json!({"species": "Zapdos", "level": 55, "appeared": true, "active": true,
                           "hp_num": 71, "hp_den": 100, "status": "par",
                           "revealed_moves": ["thunderbolt", "drillpeck"],
                           "uses": [{"move": "thunderbolt", "n": 2},
                                    {"move": "drillpeck", "n": 1}]}),
                ],
                "conditions": [{"key": "spikes", "start_turn": 4}],
            },
        ],
    })
}

#[test]
fn restoring_foe_sleep_and_rest_sleep_does_not_forfeit_in_either_order() {
    let dex = super::common::dex();
    let pool = pool();
    for side in [0, 1] {
        for reverse in [false, true] {
            let mut value = demo_position();
            value["sides"][1]["mons"][3] = mon("Cloyster", 50);
            let slots = if side == 0 { [1, 5] } else { [0, 4] };
            for (i, slot) in slots.into_iter().enumerate() {
                let p = &mut value["sides"][side]["mons"][slot];
                p["appeared"] = json!(true);
                p["hp_num"] = json!(100);
                p["status"] = json!("slp");
                p["rest"] = json!((i == 0) == reverse);
            }
            let spec = PositionSpec::parse(&value.to_string()).unwrap();
            let mut b = synthesize_spec(&dex, &spec, &pool, None, 7).unwrap();
            assert_eq!(b.outcome(), None);
            assert_eq!(b.needs_choice(), [true, true]);
            let sleepers = b.sides[side].party.iter().filter(|&&slot| b.sides[side].roster[slot as usize].status == Status::Slp).count();
            assert_eq!(sleepers, 2);
            let target = b.active_id(side).unwrap();
            let source = b.active_id(1 - side).unwrap();
            b.cure_status(&dex, target, false);
            b.try_set_status(&dex, target, "slp", Some(source), nc2000_engine::battle::EffectHandle::None);
            assert_eq!(b.outcome(), Some(if side == 0 { nc2000_engine::battle::Outcome::P1Win } else { nc2000_engine::battle::Outcome::P2Win }));
        }
    }
}

#[test]
fn a_hand_written_position_becomes_the_battle_it_describes() {
    let dex = super::common::dex();
    let spec = PositionSpec::parse(&demo_position().to_string()).unwrap();
    let b = synthesize_spec(&dex, &spec, &pool(), None, 7).unwrap();

    assert_eq!(b.turn, 9);
    // us: exact, because our sets are ours
    let me = b.active_id(0).unwrap();
    assert_eq!(dex.species.key(b.poke(me).species), "snorlax");
    let (hp, maxhp) = (b.poke(me).hp, b.poke(me).maxhp);
    assert!(
        (hp as f64 / maxhp as f64 - 0.62).abs() < 0.01,
        "own HP {hp}/{maxhp} should sit at the stated 62%"
    );
    // Body Slam has been used three times and PP must show it
    let bs = dex.moves.id("bodyslam").unwrap();
    let slot = b.poke(me).move_slots.iter().find(|m| m.id == bs).unwrap();
    assert_eq!(slot.maxpp - slot.pp, 3, "three public uses of Body Slam");

    // them: public facts exact, HP inside the announced bucket
    let foe = b.active_id(1).unwrap();
    assert_eq!(dex.species.key(b.poke(foe).species), "zapdos");
    assert_eq!(b.poke(foe).status, Status::Par);
    let (fhp, fmax) = (b.poke(foe).hp, b.poke(foe).maxhp);
    assert!(
        (fhp as f64 / fmax as f64 - 0.71).abs() < 0.02,
        "foe HP {fhp}/{fmax} should sit in the announced 71% bucket"
    );
    // revealed moves must be in the imputed set — that is what a reveal MEANS
    for key in ["thunderbolt", "drillpeck"] {
        let id = dex.moves.id(key).unwrap();
        assert!(
            b.poke(foe).base_move_slots.iter().any(|m| m.id == id),
            "revealed move {key} missing from the imputed set"
        );
    }
    assert!(b.poke(foe).fainted.eq(&false));
    assert_eq!(b.sides[1].pokemon_left, 2, "their Cloyster is down");
    assert!(
        b.sides[1].side_conditions.iter().any(|(c, _)| dex.conds_key(*c) == "spikes"),
        "Spikes are on their side"
    );
}

#[test]
fn a_position_is_analyzed_and_every_legal_action_is_scored() {
    let dex = super::common::dex();
    let spec = PositionSpec::parse(&demo_position().to_string()).unwrap();
    let cfg = RmConfig { rule: SelRule::Ucb, ..RmConfig::default() };
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), cfg, 11);
    agent.set_position(&dex, &spec).unwrap();
    agent.step(&dex, 600).unwrap();
    let r: Value = serde_json::from_str(&agent.root_policy(&dex)).unwrap();

    let actions = r["actions"].as_array().unwrap();
    // four moves + two live benched mons
    assert_eq!(actions.len(), 6, "actions: {actions:#?}");
    let inputs: Vec<&str> = actions.iter().map(|a| a["input"].as_str().unwrap()).collect();
    for want in ["move bodyslam", "move selfdestruct", "switch 2", "switch 3"] {
        assert!(inputs.contains(&want), "missing {want} in {inputs:?}");
    }
    let total: f64 = actions.iter().map(|a| a["frac"].as_f64().unwrap()).sum();
    assert!((total - 1.0).abs() < 1e-6, "visit shares must sum to 1, got {total}");
    for a in actions {
        let v = a["mean"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&v), "mean out of range: {a}");
    }
    // sorted by visits, descending
    let visits: Vec<u64> = actions.iter().map(|a| a["visits"].as_u64().unwrap()).collect();
    assert!(visits.windows(2).all(|w| w[0] >= w[1]), "not sorted by visits: {visits:?}");
    assert!(!agent.search().unwrap().root_replies().is_empty(), "no opponent replies were sampled");
}

#[test]
fn a_position_that_cannot_be_true_is_refused_by_name() {
    let dex = super::common::dex();
    let bad = |edit: &dyn Fn(&mut Value)| -> String {
        let mut v = demo_position();
        edit(&mut v);
        PositionSpec::parse(&v.to_string())
            .err()
            .unwrap_or_else(|| panic!("expected a rejection"))
    };

    assert!(bad(&|v| v["schema"] = json!("nc2000-position-v99")).contains("schema"));
    assert!(bad(&|v| v["sides"][0]["mons"][4]["hp_num"] = json!(0)).contains("not fainted"));
    assert!(bad(&|v| v["sides"][0]["mons"][4]["hp_num"] = json!(140)).contains("out of"));
    assert!(bad(&|v| v["sides"][0]["mons"][0]["active"] = json!(true)).contains("active"));
    assert!(bad(&|v| v["sides"][1]["active"] = json!(9)).contains("out of range"));
    // an unknown field is a typo, not a fact to ignore
    assert!(bad(&|v| v["sides"][0]["mons"][0]["hp_percent"] = json!(50)).contains("hp_percent"));
    // and a species the dex never heard of fails at build time, not silently
    let mut v = demo_position();
    v["sides"][1]["mons"][0]["species"] = json!("Missingno");
    let spec = PositionSpec::parse(&v.to_string()).unwrap();
    assert!(synthesize_spec(&dex, &spec, &pool(), None, 3)
        .unwrap_err()
        .contains("Missingno"));
}

#[test]
fn a_forced_switch_position_offers_only_switches() {
    let dex = super::common::dex();
    let mut v = demo_position();
    v["force_switch"] = json!(true);
    v["sides"][0]["mons"][4]["hp_num"] = json!(0);
    v["sides"][0]["mons"][4]["fainted"] = json!(true);
    v["sides"][0]["mons"][4]["status"] = json!("fnt");
    let spec = PositionSpec::parse(&v.to_string()).unwrap();
    let cfg = RmConfig { rule: SelRule::Ucb, ..RmConfig::default() };
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), cfg, 5);
    agent.set_position(&dex, &spec).unwrap();
    agent.step(&dex, 200).unwrap();
    let r: Value = serde_json::from_str(&agent.root_policy(&dex)).unwrap();
    let inputs: Vec<&str> =
        r["actions"].as_array().unwrap().iter().map(|a| a["input"].as_str().unwrap()).collect();
    assert!(!inputs.is_empty());
    assert!(inputs.iter().all(|i| i.starts_with("switch")), "{inputs:?}");
}

#[test]
fn team_preview_is_a_position_too() {
    let dex = super::common::dex();
    let mine = pool_sets("sample-07");
    let mons: Vec<Value> = mine
        .iter()
        .map(|s| json!({"species": s["species"], "level": s["level"]}))
        .collect();
    let foe: Vec<Value> = pool_sets("sample-08")
        .iter()
        .map(|s| json!({"species": s["species"], "level": s["level"]}))
        .collect();
    let spec = PositionSpec::parse(
        &json!({
            "schema": "nc2000-position-v1",
            "side": 0,
            "turn": 0,
            "team_preview": true,
            "own_sets": mine,
            "sides": [{"mons": mons}, {"mons": foe}],
        })
        .to_string(),
    )
    .unwrap();
    let cfg = RmConfig { rule: SelRule::Ucb, ..RmConfig::default() };
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), cfg, 3);
    agent.set_position(&dex, &spec).unwrap();
    agent.step(&dex, 200).unwrap();
    let r: Value = serde_json::from_str(&agent.root_policy(&dex)).unwrap();
    let actions = r["actions"].as_array().unwrap();
    assert!(!actions.is_empty(), "team preview must offer picks");
    assert!(
        actions.iter().all(|a| a["input"].as_str().unwrap().starts_with("team ")),
        "preview actions are picks: {actions:#?}"
    );
    assert!(agent.search().unwrap().is_preview());
}


/// The bug this exists for: `appeared` and "has switched in at least once"
/// are the same statement, and `Belief::determinize` reads the second to
/// decide which party slots still hold unseen picks. A hand-written position
/// states only the first — so a `from_spec` that did not restore the other
/// let the determinizer shuffle a live bench mon into the slot where the
/// user had just watched something faint, and the search answered a question
/// about a team the opponent did not have.
#[test]
fn a_dead_opponent_bench_stays_dead() {
    let dex = super::common::dex();
    let mut v = demo_position();
    // their Zapdos is out; their other two picks are down
    for slot in [0, 1] {
        v["sides"][1]["mons"][slot] = json!({
            "species": v["sides"][1]["mons"][slot]["species"],
            "level": v["sides"][1]["mons"][slot]["level"],
            "appeared": true, "fainted": true, "hp_num": 0, "status": "fnt",
        });
    }
    let spec = PositionSpec::parse(&v.to_string()).unwrap();
    let b = synthesize_spec(&dex, &spec, &pool(), None, 7).unwrap();
    assert_eq!(b.sides[1].pokemon_left, 1, "they are down to their last mon");

    let cfg = RmConfig { rule: SelRule::Ucb, ..RmConfig::default() };
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), cfg, 9);
    agent.set_position(&dex, &spec).unwrap();
    agent.step(&dex, 800).unwrap();
    let replies: Vec<String> = agent
        .search()
        .unwrap()
        .root_replies()
        .iter()
        .map(|(c, _)| c.to_input(&dex))
        .collect();
    assert!(
        replies.iter().all(|i| !i.starts_with("switch")),
        "an opponent on its last Pokémon cannot switch: {replies:?}"
    );
}

#[test]
fn a_pokemon_cannot_faint_without_appearing() {
    let mut v = demo_position();
    v["sides"][1]["mons"][0] = json!({
        "species": "Exeggutor", "level": 50,
        "fainted": true, "hp_num": 0, "status": "fnt",
    });
    let err = PositionSpec::parse(&v.to_string()).unwrap_err();
    assert!(err.contains("without ever appearing"), "{err}");
}

#[test]
fn hidden_power_type_evidence_survives_position_round_trip() {
    let dex = super::common::dex();
    let mut value = demo_position();
    let mask = (1u16 << 3) | (1u16 << 10);
    value["sides"][1]["mons"][5]["revealed_moves"] = json!(["thunderbolt", "drillpeck", "hiddenpower"]);
    value["sides"][1]["mons"][5]["hp_type_mask"] = json!(mask);
    let spec = PositionSpec::parse(&value.to_string()).unwrap();
    let mut first = ProtocolAgent::new(&dex, 0, pool(), RmConfig::default(), 77);
    first.set_position(&dex, &spec).unwrap();
    let saved = first.to_position_spec(&dex).unwrap();
    assert_eq!(saved.sides[1].mons[5].hp_type_mask, mask);
    let encoded = serde_json::to_string(&saved).unwrap();
    let parsed = PositionSpec::parse(&encoded).unwrap();
    let mut restored = ProtocolAgent::new(&dex, 0, pool(), RmConfig::default(), 77);
    restored.set_position(&dex, &parsed).unwrap();
    assert_eq!(first.battle().unwrap().state_key128(), restored.battle().unwrap().state_key128());
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..32 {
        let sample = |agent: &ProtocolAgent| agent.belief().unwrap().determinize(&dex,
            agent.battle().unwrap(), agent.observer().unwrap(), &mut nc2000_bot::SplitMix64::new(seed));
        let a = sample(&first);
        let b = sample(&restored);
        assert_eq!(a.state_key128(), b.state_key128());
        let foe = a.poke(a.active_id(1).unwrap());
        let ty = dex.type_name(foe.hp_type);
        assert!(matches!(ty, "Ground" | "Grass"));
        seen.insert(ty.to_string());
    }
    assert_eq!(seen.len(), 2);
}

#[test]
fn impossible_hidden_power_evidence_is_rejected() {
    let dex = super::common::dex();
    let mut value = demo_position();
    value["sides"][1]["mons"][5]["hp_type_mask"] = json!(0);
    let spec = PositionSpec::parse(&value.to_string()).unwrap();
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), RmConfig::default(), 77);
    assert!(agent.set_position(&dex, &spec).unwrap_err().contains("constraint is empty"));
    value["sides"][1]["mons"][5]["hp_type_mask"] = json!(1);
    let spec = PositionSpec::parse(&value.to_string()).unwrap();
    assert!(agent.set_position(&dex, &spec).unwrap_err().contains("requires a revealed move"));
    value["sides"][1]["mons"][5]["revealed_moves"] = json!(["hiddenpowerice"]);
    let spec = PositionSpec::parse(&value.to_string()).unwrap();
    assert!(agent.set_position(&dex, &spec).unwrap_err().contains("contradicts a revealed move"));
    let mut value = demo_position();
    value["sides"][1]["mons"][4]["revealed_moves"] = json!(["hiddenpower"]);
    value["sides"][1]["mons"][4]["gender"] = json!("F");
    value["sides"][1]["mons"][4]["hp_type_mask"] = json!(1 << 15);
    let spec = PositionSpec::parse(&value.to_string()).unwrap();
    assert!(agent.set_position(&dex, &spec).unwrap_err().contains("contradicts public gender"));
}

#[test]
fn hand_entered_recharge_and_struggle_positions_analyze_without_drift() {
    let dex = super::common::dex();
    let cfg = RmConfig { rule: SelRule::Ucb, ..RmConfig::default() };

    // 1. Hand-entered recharge turn (no explicit `pp` array): only `move recharge` is legal.
    let mut rech = demo_position();
    rech["sides"][0]["mons"][4]["must_recharge"] = json!(true);
    let spec = PositionSpec::parse(&rech.to_string()).unwrap();
    let mut agent = ProtocolAgent::new(&dex, 0, pool(), cfg.clone(), 21);
    agent.set_position(&dex, &spec).unwrap();
    agent.step(&dex, 60).unwrap();
    assert_eq!(agent.legality_drift, 0);
    let r: Value = serde_json::from_str(&agent.root_policy(&dex)).unwrap();
    let inputs: Vec<&str> =
        r["actions"].as_array().unwrap().iter().map(|a| a["input"].as_str().unwrap()).collect();
    assert_eq!(inputs, vec!["move recharge"]);

    // 2. Hand-entered Struggle turn (all 4 moves exhausted via `uses`): `move struggle` + bench switches.
    let mut strug = demo_position();
    strug["sides"][0]["mons"][4]["uses"] = json!([
        {"move": "bodyslam", "n": 24},
        {"move": "earthquake", "n": 16},
        {"move": "selfdestruct", "n": 8},
        {"move": "curse", "n": 16}
    ]);
    let s_spec = PositionSpec::parse(&strug.to_string()).unwrap();
    let mut s_agent = ProtocolAgent::new(&dex, 0, pool(), cfg, 22);
    s_agent.set_position(&dex, &s_spec).unwrap();
    s_agent.step(&dex, 60).unwrap();
    assert_eq!(s_agent.legality_drift, 0);
    let s_r: Value = serde_json::from_str(&s_agent.root_policy(&dex)).unwrap();
    let s_inputs: Vec<&str> =
        s_r["actions"].as_array().unwrap().iter().map(|a| a["input"].as_str().unwrap()).collect();
    assert!(s_inputs.contains(&"move struggle"), "{s_inputs:?}");
    assert!(s_inputs.contains(&"switch 2"), "{s_inputs:?}");
    assert!(s_inputs.contains(&"switch 3"), "{s_inputs:?}");
}
