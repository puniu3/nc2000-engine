//! Evidence must survive disk -> cached carrier -> sampled battle. Use the real dex,
//! preview planner, and determinizer so that checking a JSON field alone cannot pass.
use super::*;
use crate::belief::{TeamPlanPick, MAX_META_PROB_IN_POOL_VARIANT, MAX_META_PROB_OFFPOOL};
use crate::preview::{MetaPool, MetaTeam};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::{json, Value};
use std::sync::{Arc, OnceLock};

fn dex() -> &'static Dex {
    static DEX: OnceLock<Dex> = OnceLock::new();
    DEX.get_or_init(conformance::load_dex)
}

fn pool(teams: Value, sets: Value) -> Arc<ObservedMetaPool> {
    Arc::new(
        ObservedMetaPool::from_json(
            &json!({
                "format": "nc2000-observed-meta", "version": 1,
                "observed_teams": teams, "verified_sets": sets,
            })
            .to_string(),
        )
        .unwrap(),
    )
}

fn team(mon: Value) -> Value {
    json!({"id": "variant", "games": 12, "mons": [mon]})
}

fn zapdos(moves: &[&str]) -> Value {
    json!({"species":"zapdos", "level":50, "has_item":true, "revealed_moves":moves})
}

fn battle(sets: &[PokemonSet], rules: Ruleset) -> Battle {
    Battle::from_fixture_with_ruleset(dex(), "1,2,3,4", sets, sets, rules).unwrap()
}

fn zapdos_set() -> PokemonSet {
    serde_json::from_value(json!({
        "name":"Zapdos", "species":"Zapdos", "level":50, "item":"Leftovers",
        "moves":["Thunderbolt","Rest","Thunder Wave","Drill Peck"]
    }))
    .unwrap()
}

fn with_meta(obs: &Observer, meta: Arc<ObservedMetaPool>) -> Belief {
    let mut b = Belief::new(dex(), &MetaPool { teams: vec![] }, obs);
    b.set_observed_meta(Some(meta));
    b.sync(dex(), obs);
    b
}

fn is_meta_pick(p: TeamPlanPick) -> bool {
    matches!(
        p,
        TeamPlanPick::MetaFallbackCand(..) | TeamPlanPick::MetaFallbackDefault(_)
    )
}

#[test]
fn all_shipped_teams_materialize_under_a_source_ruleset() {
    let disk: Value = serde_json::from_str(observed_meta::EMBEDDED_OBSERVED_META_JSON).unwrap();
    let mut dropped = Vec::new();
    for (team, row) in ObservedMetaPool::embedded()
        .observed_teams()
        .iter()
        .zip(disk["observed_teams"].as_array().unwrap())
    {
        let usable = row["sources"].as_array().unwrap().iter().any(|source| {
            let rules = if source == "ps" {
                Ruleset::PsStadium2
            } else {
                Ruleset::castle_free()
            };
            team.to_observer(dex(), 0, rules).is_some()
        });
        if !usable {
            dropped.push(team.id.clone());
        }
    }
    assert!(
        dropped.is_empty(),
        "shipped hypotheses dropped: {dropped:?}"
    );
}

fn verified_zapdos(mask: u16, maxhp: Option<i32>) -> Value {
    json!({"species":"zapdos", "level":50, "moves":["hiddenpower","reflect","rest","thunder"],
           "item":"miracleberry","hp_type_mask":mask,"observed_maxhp":maxhp})
}

fn check_carrier(record: Value, check: impl Fn(&nc2000_engine::state::Pokemon)) {
    let meta = pool(json!([]), json!([record]));
    let carriers = meta.verified_carriers_for(dex(), Ruleset::castle_free());
    assert!(!carriers.is_empty(), "valid observed loadout was discarded");
    for carrier in carriers {
        let built = battle(std::slice::from_ref(&carrier.set), Ruleset::castle_free());
        check(&built.sides[0].roster[0]);
    }
}

#[test]
fn verified_singleton_hidden_power_is_the_proven_type_in_engine_stats() {
    // A record actually shipped in observed-meta-v1 (Zapdos, HP Ice, 196 HP).
    check_carrier(verified_zapdos(1 << 13, Some(196)), |p| {
        assert_eq!(dex().type_name(p.base_hp_type), "Ice");
    });
}

#[test]
fn verified_partial_hidden_power_excludes_proven_impossible_types() {
    check_carrier(verified_zapdos((1 << 9) | (1 << 13), None), |p| {
        let ty = dex().type_name(p.base_hp_type);
        assert!(matches!(ty, "Water" | "Ice"), "carrier uses HP {ty}");
    });
}

#[test]
fn verified_set_preserves_feasible_exact_maxhp() {
    // Obtain a realizable maximum from the engine using a non-maximal HP spread.
    let mut set = zapdos_set();
    set.evs = Some([("hp".into(), 127)].into());
    let target = battle(&[set], Ruleset::castle_free()).sides[0].roster[0].base_maxhp;
    check_carrier(verified_zapdos(u16::MAX, Some(target)), |p| {
        assert_eq!(p.base_maxhp, target);
    });
}

#[test]
fn verified_four_moves_means_four_distinct_base_moves() {
    let mut accepted = Vec::new();
    for moves in [
        ["Rest", "rest", "Reflect", "Thunder"],
        ["Hidden Power", "Hidden Power Ice", "Reflect", "Thunder"],
    ] {
        let mut set = verified_zapdos(u16::MAX, None);
        set["moves"] = json!(moves);
        let meta = pool(json!([]), json!([set]));
        if !meta
            .verified_carriers_for(dex(), Ruleset::castle_free())
            .is_empty()
        {
            accepted.push(moves);
        }
    }
    assert!(accepted.is_empty(), "verified aliases: {accepted:?}");
}

#[test]
fn unusable_held_item_and_hp_facts_cannot_activate_a_team_hypothesis() {
    let mut invalid = Vec::new();
    for (label, evidence) in [
        (
            "itemless preview with a known held item",
            json!({"has_item":false,"item":"leftovers"}),
        ),
        ("impossible maximum HP", json!({"observed_maxhp":9999})),
        (
            "typed HP outside the evidence mask",
            json!({"revealed_moves":["hiddenpowerice"],"hp_type_mask":1 << 9}),
        ),
        (
            "four non-HP moves plus an HP damage observation",
            json!({"revealed_moves":["reflect","rest","thunder","detect"],"hp_type_mask":1 << 9}),
        ),
    ] {
        let mut mon = zapdos(&["rest"]);
        mon.as_object_mut()
            .unwrap()
            .extend(evidence.as_object().unwrap().clone());
        let mut set = zapdos_set();
        if mon["has_item"] == false {
            set.item.clear();
        }
        let b = battle(&[set], Ruleset::castle_free());
        let obs = Observer::new(&b, 0);
        if with_meta(&obs, pool(json!([team(mon)]), json!([]))).observed_meta_active() {
            invalid.push(label);
        }
    }
    assert!(
        invalid.is_empty(),
        "positive weight on impossible hypotheses: {invalid:?}"
    );
}

#[test]
fn a_successful_live_sketch_refutes_a_team_that_already_knew_the_copied_move() {
    let mut obs = ProtocolTracker::observe_protocol_lines(
        dex(),
        0,
        Ruleset::castle_free(),
        &[
            "|poke|p2|Smeargle, L50, M|item",
            "|switch|p2a: Smeargle|Smeargle, L50, M|",
        ],
    )
    .unwrap();
    let meta = pool(
        json!([team(json!({
            "species":"smeargle", "level":50,"gender":"M","revealed_moves":["spore"]
        }))]),
        json!([]),
    );
    let mut b = with_meta(&obs, meta);
    assert!(b.observed_meta_active());
    obs.ingest_line("|move|p2a: Smeargle|Sketch|p1a: Foe", dex());
    obs.ingest_line("|-activate|p2a: Smeargle|move: Sketch|Spore", dex());
    assert_eq!(obs.mons()[0].sketch_overlay, dex().moves.id("spore"));
    b.sync(dex(), &obs);
    assert_eq!(b.observed_meta_prob(), 0.0);
}

fn in_pool_variant() -> (Battle, Observer, Belief) {
    let mut sets = vec![zapdos_set()];
    let mut variant = team(zapdos(&["detect"]));
    for species in ["Snorlax", "Cloyster", "Marowak", "Gengar", "Machamp"] {
        sets.push(
            serde_json::from_value(json!({"species":species,"name":species,"level":50,
            "gender":"M","moves":["rest"]}))
            .unwrap(),
        );
        variant["mons"]
            .as_array_mut()
            .unwrap()
            .push(json!({"species":species,"level":50,
            "gender":"M","has_item":false}));
    }
    let b = battle(&sets, Ruleset::PsStadium2);
    let obs = Observer::new(&b, 0);
    let bp = MetaPool {
        teams: vec![MetaTeam {
            id: "bp".into(),
            weight: None,
            sets,
        }],
    };
    let mut belief = Belief::new(dex(), &bp, &obs);
    assert_eq!(belief.candidate_count(), 1);
    variant["matches_pool_shell"] = json!(true);
    variant["contradicts_pool"] = json!(true);
    belief.set_observed_meta(Some(pool(json!([variant]), json!([]))));
    belief.sync(dex(), &obs);
    // Tier-1 monotonicity: while canonical pool candidate is alive, Tier-2 variant stays 0.0.
    assert_eq!(belief.observed_meta_prob(), 0.0);
    (b, obs, belief)
}

#[test]
fn in_pool_shell_keeps_its_variant_cap_after_the_canonical_moves_are_refuted() {
    let (_, mut obs, mut belief) = in_pool_variant();
    obs.ingest_line("|move|p2a: Zapdos|Detect|p2a: Zapdos", dex());
    belief.sync(dex(), &obs);
    assert!(belief.is_fallback() && belief.observed_meta_active());
    assert!(
        belief.observed_meta_prob() > 0.0
            && belief.observed_meta_prob() <= MAX_META_PROB_IN_POOL_VARIANT,
        "same preview shell now gets {}",
        belief.observed_meta_prob()
    );
}

#[test]
fn every_meta_world_respects_a_non_singleton_hp_mask_even_before_a_live_reveal() {
    let b = battle(&[zapdos_set()], Ruleset::castle_free());
    let obs = Observer::new(&b, 0);
    let mut mon = zapdos(&["hiddenpower", "rest", "reflect", "thunder"]);
    mon["hp_type_mask"] = json!((1 << 9) | (1 << 13));
    let belief = with_meta(&obs, pool(json!([team(mon)]), json!([])));
    let mut rng = SplitMix64::new(123);
    let plans = belief.preview_world_distribution(usize::MAX, &mut rng);
    let meta_mass: f64 = plans
        .iter()
        .filter(|(p, _)| is_meta_pick(*p))
        .map(|p| p.1)
        .sum();
    assert!((meta_mass - MAX_META_PROB_OFFPOOL).abs() < 1e-10);
    for (plan, _) in plans.into_iter().filter(|(p, _)| is_meta_pick(*p)) {
        let mut world = b.clone();
        belief.determinize_in_place_planned(dex(), &mut world, &obs, plan, &mut rng);
        let p = &world.sides[1].roster[0];
        let ty = dex().type_name(p.base_hp_type);
        assert!(
            matches!(ty, "Ice" | "Water"),
            "{plan:?} materialized HP {ty}"
        );
    }
}

#[test]
fn fifth_move_refutes_meta_and_pinned_mode_preserves_rng_and_world() {
    let b = battle(&[zapdos_set()], Ruleset::PsStadium2);
    let mut obs = Observer::new(&b, 0);
    let meta = pool(
        json!([team(zapdos(&["thunder", "rest", "reflect", "detect"]))]),
        json!([]),
    );
    let mut belief = with_meta(&obs, meta.clone());
    assert!(belief.observed_meta_active());

    let pinned = Belief::pinned_from_battle(&b, &obs);
    let mut candidate = Belief::pinned_from_battle(&b, &obs);
    candidate.set_observed_meta(Some(meta));
    candidate.sync(dex(), &obs);
    let mut rng = SplitMix64::new(19);
    let mut other = rng.clone();
    let left = pinned.determinize(dex(), &b, &obs, &mut rng);
    let right = candidate.determinize(dex(), &b, &obs, &mut other);
    assert_eq!(
        (left.state_key128(), rng.next()),
        (right.state_key128(), other.next())
    );

    obs.ingest_line("|move|p2a: Zapdos|Drill Peck|p1a: Foe", dex());
    belief.sync(dex(), &obs);
    assert_eq!(belief.observed_meta_prob(), 0.0);
}

#[test]
fn disable_after_sync_restores_the_same_baseline_world_and_rng() {
    let b = battle(&[zapdos_set()], Ruleset::PsStadium2);
    let obs = Observer::new(&b, 0);
    let mut belief = with_meta(&obs, pool(json!([team(zapdos(&["detect"]))]), json!([])));
    assert!(belief.observed_meta_active());
    belief.set_observed_meta(None);
    belief.sync(dex(), &obs);
    let baseline = Belief::new(dex(), &MetaPool { teams: vec![] }, &obs);
    let mut rng = SplitMix64::new(14);
    let mut other = rng.clone();
    let left = baseline.determinize(dex(), &b, &obs, &mut rng);
    let right = belief.determinize(dex(), &b, &obs, &mut other);
    assert_eq!(
        (left.state_key128(), rng.next()),
        (right.state_key128(), other.next())
    );
}

#[test]
fn explicitly_incompatible_file_formats_and_versions_are_rejected() {
    let mut accepted = Vec::new();
    for (format, version) in [("nc2000-observed-meta", 2), ("nc2000-belief-pool", 1)] {
        let text = json!({"format":format, "version":version,
                          "observed_teams":[team(zapdos(&["rest"]))]})
        .to_string();
        if ObservedMetaPool::from_json(&text).is_ok() {
            accepted.push((format, version));
        }
    }
    assert!(accepted.is_empty(), "unsupported envelopes: {accepted:?}");
}

#[test]
fn a_partial_team_can_still_complete_its_missing_move_from_verified_sets() {
    let moves = ["splash", "sweetscent", "absorb", "cut"];
    let sets: Vec<PokemonSet> = serde_json::from_value(json!([{
        "name":"Sunkern","species":"Sunkern","gender":"M","level":50,
        "item":"Leftovers","moves":moves
    }]))
    .unwrap();
    let b = battle(&sets, Ruleset::PsStadium2);
    let mut obs = Observer::new(&b, 0);
    for mv in &moves[..3] {
        obs.ingest_line(&format!("|move|p2a: Sunkern|{mv}|p1a: Foe"), dex());
    }
    assert_eq!(obs.mons()[0].revealed_moves.len(), 3);
    let partial = team(json!({"species":"sunkern", "level":50, "gender":"M",
                              "has_item":true, "item":"leftovers", "revealed_moves":moves[..3]}));
    let verified = json!({"species":"sunkern", "level":50, "gender":"M", "moves":moves});
    let belief = with_meta(&obs, pool(json!([partial]), json!([verified])));
    let mut support = [false; 2];
    let mut rng = SplitMix64::new(4);
    for (p, _) in belief.preview_world_distribution(usize::MAX, &mut rng) {
        let mut world = b.clone();
        belief.determinize_in_place_planned(dex(), &mut world, &obs, p, &mut rng);
        let sunkern = &world.sides[1].roster[0];
        let learned = sunkern
            .base_move_slots
            .iter()
            .any(|s| dex().moves.key(s.id) == "cut");
        if learned {
            assert!(sunkern.item.is_some(), "preview guarantees a held item");
            support[usize::from(is_meta_pick(p))] = true;
        }
    }
    assert!(
        support[0],
        "fixture must surface verified Cut on the ordinary branch"
    );
    assert!(
        support[1],
        "verified Cut disappeared from every partial-team world"
    );
}

#[test]
fn two_variants_and_a_rematch_keep_normalized_mass_and_live_item_state() {
    let mut set = zapdos_set();
    set.item = "Miracle Berry".into();
    let mut b = battle(&[set], Ruleset::PsStadium2);
    let mut obs = Observer::new(&b, 0);
    let mut a = team(zapdos(&["detect"]));
    a["id"] = json!("detect");
    a["games"] = json!(1);
    let mut b_team = team(zapdos(&["reflect"]));
    b_team["id"] = json!("reflect");
    b_team["games"] = json!(4);
    for variant in [&mut a, &mut b_team] {
        variant["mons"][0]["item"] = json!("miracleberry");
    }
    let mut belief = with_meta(&obs, pool(json!([a, b_team]), json!([])));
    let mut previous = obs.clone();
    previous.ingest_line("|move|p2a: Zapdos|Rest|p2a: Zapdos", dex());
    assert!(previous.has_set_evidence());
    belief.set_rematch_observer(Arc::new(previous), 0.75);
    let opponent = nc2000_engine::state::PokeId { side: 1, slot: 0 };
    assert_eq!(
        b.take_item(dex(), opponent, None),
        dex().items.id("miracleberry")
    );
    obs.ingest_line("|-enditem|p2a: Zapdos|Miracle Berry", dex());
    belief.sync(dex(), &obs);
    assert_eq!(belief.observed_meta_ids().len(), 2);
    assert_eq!(obs.mons()[0].item.current, Some(None));
    let mut mass = [[0.0; 3]; 2]; // branch (ordinary/rematch), then baseline/detect/reflect
    let mut rng = SplitMix64::new(101);
    for (p, w) in belief.preview_world_distribution(usize::MAX, &mut rng) {
        use TeamPlanPick::*;
        let (rematch, h) = match p {
            MetaFallbackCand(h, _) | MetaFallbackDefault(h) => (false, usize::from(h) + 1),
            RematchMetaFallbackCand(h, _) | RematchMetaFallbackDefault(h) => {
                (true, usize::from(h) + 1)
            }
            RematchPool(_) | RematchFallbackCand(_) | RematchFallbackDefault => (true, 0),
            Pool(_) | FallbackCand(_) | FallbackDefault => (false, 0),
        };
        mass[usize::from(rematch)][h] += w;
        let mut world = b.clone();
        belief.determinize_in_place_planned(dex(), &mut world, &obs, p, &mut rng);
        let mon = &world.sides[1].roster[0];
        assert!(mon.item.is_none(), "{p:?} restored a removed berry");
        let has = |mv: &str| {
            mon.base_move_slots
                .iter()
                .any(|s| dex().moves.key(s.id) == mv)
        };
        if rematch {
            assert!(has("rest"), "{p:?} forgot the rematch reveal");
        }
        if h > 0 {
            assert!(
                has(["detect", "reflect"][h - 1]),
                "{p:?} forgot its own reveal"
            );
        }
    }
    let total = belief.observed_meta_prob();
    for (actual, branch) in mass.iter().zip([0.25, 0.75]) {
        for (actual, expected) in actual
            .iter()
            .zip([1.0 - total, total / 3.0, 2.0 * total / 3.0])
        {
            assert!((actual - branch * expected).abs() < 1e-10, "{mass:?}");
        }
    }
}

#[test]
fn shipped_verified_carriers_are_physically_consistent_with_their_own_evidence() {
    let disk: Value = serde_json::from_str(observed_meta::EMBEDDED_OBSERVED_META_JSON).unwrap();
    let mut wrong_type = Vec::new();
    let mut wrong_hp = Vec::new();
    let mut wrong_gender = Vec::new();
    for row in disk["verified_sets"].as_array().unwrap() {
        let meta = pool(json!([]), json!([row]));
        let record = &meta.verified_sets()[0];
        let rules = if row["sources"].as_array().unwrap().iter().all(|s| s == "ps") {
            Ruleset::PsStadium2
        } else {
            Ruleset::castle_free()
        };
        let carriers = meta.verified_carriers_for(dex(), rules);
        assert!(
            !carriers.is_empty(),
            "lost {} {:?}",
            record.species,
            record.moves
        );
        for carrier in carriers {
            let b = battle(std::slice::from_ref(&carrier.set), rules);
            let p = &b.sides[0].roster[0];
            let label = format!("{} L{}", record.species, record.level);
            let ty = dex().type_name(p.base_hp_type);
            let idx = hp_evidence::TYPES.iter().position(|t| *t == ty).unwrap();
            if record.hp_type_mask & (1 << idx) == 0 {
                wrong_type.push(format!("{label} {ty} outside {:#06x}", record.hp_type_mask));
            }
            if let Some(expected_hp) = record.observed_maxhp {
                if p.base_maxhp != expected_hp {
                    wrong_hp.push(format!("{label} {} vs {expected_hp}", p.base_maxhp));
                }
            }
            if p.gender.as_str() != record.gender {
                wrong_gender.push(format!("{label} {:?} vs {}", p.gender, record.gender));
            }
        }
    }
    assert!(wrong_type.is_empty() && wrong_hp.is_empty() && wrong_gender.is_empty(),
            "type mismatches {} {wrong_type:?}; max HP mismatches {} {wrong_hp:?}; gender mismatches {} {wrong_gender:?}",
            wrong_type.len(), wrong_hp.len(), wrong_gender.len());
}

#[test]
fn an_explicit_live_hidden_power_type_refutes_an_incompatible_historical_mask() {
    let b = battle(&[zapdos_set()], Ruleset::PsStadium2);
    let mut obs = Observer::new(&b, 0);
    let mut mon = zapdos(&["hiddenpower"]);
    mon["hp_type_mask"] = json!(1 << 13); // Ice
    let mut belief = with_meta(&obs, pool(json!([team(mon)]), json!([])));
    assert!(belief.observed_meta_active());
    obs.ingest_line("|move|p2a: Zapdos|Hidden Power Water|p1a: Foe", dex());
    assert_eq!(
        obs.mons()[0].revealed_moves,
        [dex().moves.id("hiddenpowerwater").unwrap()]
    );
    belief.sync(dex(), &obs);
    assert_eq!(belief.observed_meta_prob(), 0.0);
}

#[test]
fn verified_hidden_power_can_reach_an_off_shell_battle_as_its_observed_type() {
    // Three unusual reveals isolate this verified loadout from the stock priors.
    let moves = ["flash", "sweetscent", "absorb", "hiddenpower"];
    let set: PokemonSet = serde_json::from_value(json!({
        "name":"Sunkern", "species":"Sunkern", "gender":"M", "level":50,
        "item":"Leftovers", "moves":moves
    }))
    .unwrap();
    let b = battle(&[set], Ruleset::castle_free());
    let mut obs = Observer::new(&b, 0);
    for mv in &moves[..3] {
        obs.ingest_line(&format!("|move|p2a: Sunkern|{mv}|p1a: Foe"), dex());
    }
    assert_eq!(obs.mons()[0].revealed_moves.len(), 3);
    let verified = json!({"species":"sunkern","level":50,"gender":"M","moves":moves,
                          "item":"leftovers","hp_type_mask":1 << 13});
    let meta = pool(json!([]), json!([verified]));
    assert!(
        !meta.verified_carriers_for(dex(), b.ruleset).is_empty(),
        "fixture must be ruleset-legal"
    );
    let belief = with_meta(&obs, meta);
    let mut types = std::collections::BTreeSet::new();
    let mut rng = SplitMix64::new(51);
    for (plan, _) in belief.preview_world_distribution(usize::MAX, &mut rng) {
        let mut world = b.clone();
        belief.determinize_in_place_planned(dex(), &mut world, &obs, plan, &mut rng);
        let p = &world.sides[1].roster[0];
        if p.base_move_slots
            .iter()
            .any(|s| dex().moves.key(s.id).starts_with("hiddenpower"))
        {
            types.insert(dex().type_name(p.base_hp_type));
        }
    }
    assert!(
        types.contains("Ice"),
        "the verified Ice loadout produced only {types:?}"
    );
}

#[test]
fn legacy_preview_search_samples_the_active_team_variant() {
    // Off-pool observed team is active at Team Preview (Tier 2).
    let mut sets = vec![zapdos_set()];
    let mut variant = team(zapdos(&["detect"]));
    for species in ["Snorlax", "Cloyster", "Marowak", "Gengar", "Machamp"] {
        sets.push(
            serde_json::from_value(json!({"species":species,"name":species,"level":50,
            "gender":"M","moves":["rest"]}))
            .unwrap(),
        );
        variant["mons"]
            .as_array_mut()
            .unwrap()
            .push(json!({"species":species,"level":50,
            "gender":"M","has_item":false}));
    }
    let b = battle(&sets, Ruleset::PsStadium2);
    let obs = Observer::new(&b, 0);
    let belief = with_meta(&obs, pool(json!([variant]), json!([])));
    assert!(belief.observed_meta_active());
    let cfg = RmConfig {
        horizon: 1,
        settlement: LeafSettlementMode::LegacyRollout,
        ..Default::default()
    };
    let mut search = BlindSearch::new(&b, dex(), cfg, 0, 743);
    assert!(search.is_preview());
    let mut samples = 0;
    let mut variant_samples = 0;
    search.step_with_leaf(dex(), &belief, &obs, 64, &mut |world, _, _| {
        let has_detect = world.sides[1].roster.iter().any(|p| {
            dex().species.key(p.species) == "zapdos"
                && p.base_move_slots
                    .iter()
                    .any(|s| dex().moves.key(s.id) == "detect")
        });
        variant_samples += usize::from(has_detect);
        samples += 1;
        0.5
    });
    assert!(
        samples >= 32,
        "fixture needs enough sampled leaves, got {samples}"
    );
    assert!(
        variant_samples > 0,
        "sampled {variant_samples}/{samples} Detect worlds at active off-pool mass"
    );
}

#[test]
fn explicit_verified_pool_is_used_with_a_small_unweighted_candidate_pool() {
    let moves = ["splash", "sweetscent", "absorb", "cut"];
    let set: PokemonSet = serde_json::from_value(json!({
        "name":"Sunkern", "species":"Sunkern", "gender":"M", "level":50,
        "item":"Leftovers", "moves":["rest","sunnyday","gigadrain","growth"]
    }))
    .unwrap();
    let b = battle(std::slice::from_ref(&set), Ruleset::PsStadium2);
    let mut obs = Observer::new(&b, 0);
    for mv in &moves[..3] {
        obs.ingest_line(&format!("|move|p2a: Sunkern|{mv}|p1a: Foe"), dex());
    }
    let verified = json!({"species":"sunkern","level":50,"gender":"M","moves":moves});
    let meta = pool(json!([]), json!([verified]));
    let empty = with_meta(&obs, meta.clone());
    let bp = MetaPool {
        teams: vec![MetaTeam {
            id: "conventional".into(),
            weight: None,
            sets: vec![set],
        }],
    };
    let mut small = Belief::new(dex(), &bp, &obs);
    small.set_observed_meta(Some(meta));
    small.sync(dex(), &obs);
    assert!(small.is_fallback());
    let offers_cut = |belief: &Belief| {
        let mut rng = SplitMix64::new(51);
        belief
            .preview_world_distribution(usize::MAX, &mut rng)
            .into_iter()
            .any(|(plan, _)| {
                let mut world = b.clone();
                belief.determinize_in_place_planned(dex(), &mut world, &obs, plan, &mut rng);
                world.sides[1].roster[0]
                    .base_move_slots
                    .iter()
                    .any(|s| dex().moves.key(s.id) == "cut")
            })
    };
    assert!(
        offers_cut(&empty),
        "fixture must surface verified Cut with an empty candidate pool"
    );
    assert!(
        offers_cut(&small),
        "one refuted team suppressed the explicit verified loadout"
    );
}
