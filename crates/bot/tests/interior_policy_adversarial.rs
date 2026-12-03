use nc2000_bot::compact_az::policy_priors_both;
use nc2000_bot::tempo::TempoMatchCache;
use nc2000_engine::{battle::PokemonSet, compact::CompactBattle, dex::Dex, state::Battle};
use serde_json::json;

fn mon(species: &str, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(json!({"name":species,"species":species,"item":"Leftovers","ability":"No Ability","moves":moves,"level":50,"evs":{"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255},"ivs":{"hp":30,"atk":30,"def":30,"spa":30,"spd":30,"spe":30},"happiness":255,"gender":"M"})).unwrap()
}
fn battle(dex: &Dex, a: &[PokemonSet], b: &[PokemonSet]) -> Battle {
    let mut battle = Battle::from_fixture(dex, "1,2,3,4", a, b).unwrap();
    let select = |n| match n { 1 => "team 1", 2 => "team 1,2", _ => "team 1,2,3" };
    battle.choose(dex, 0, select(a.len())).unwrap();
    battle.choose(dex, 1, select(b.len())).unwrap();
    battle
}

#[test]
fn action_permutation_keeps_same_priors_when_switch_hp_ties() {
    let dex = conformance::load_dex();
    let a = [mon("Snorlax", &["Body Slam", "Curse"]), mon("Zapdos", &["Thunderbolt", "Rest"]), mon("Cloyster", &["Surf", "Spikes"])];
    let b = [mon("Raikou", &["Thunderbolt", "Rest"]), mon("Gengar", &["Hypnosis", "Explosion"]), mon("Skarmory", &["Drill Peck", "Rest"])];
    let (table, cb) = CompactBattle::from_battle(&battle(&dex, &a, &b), &dex);
    let cache = TempoMatchCache::build(&cb, &table);
    let mut acts = [0; 7];
    let n = cb.legal_actions(&table, 0, &mut acts);
    let mut opp = [0; 7];
    let no = cb.legal_actions(&table, 1, &mut opp);
    let (base, _) = policy_priors_both(&cb, &table, Some(&cache), &acts, n, &opp, no, 0.02);
    let mut reversed = acts;
    reversed[..n].reverse();
    let (permuted, _) = policy_priors_both(&cb, &table, Some(&cache), &reversed, n, &opp, no, 0.02);
    eprintln!("actions {:?}, base {:?}, reversed {:?}", &acts[..n], &base.0[..n], &permuted.0[..n]);
    for i in 0..n {
        assert_eq!((base.1 >> i) & 1, (permuted.1 >> (n - 1 - i)) & 1);
        assert!((base.0[i] - permuted.0[n - 1 - i]).abs() < 1e-6, "action {}: original {}, reversed {}", acts[i], base.0[i], permuted.0[n-1-i]);
    }
}

#[test]
fn masked_moves_still_return_normalized_priors() {
    let dex = conformance::load_dex();
    let a = [mon("Snorlax", &["Rest", "Sleep Talk"])];
    let b = [mon("Raikou", &["Thunderbolt", "Rest"])];
    let (table, cb) = CompactBattle::from_battle(&battle(&dex, &a, &b), &dex);
    let mut acts = [0; 7];
    let n = cb.legal_actions(&table, 0, &mut acts);
    let mut opp = [0; 7];
    let no = cb.legal_actions(&table, 1, &mut opp);
    for cache in [None, Some(TempoMatchCache::build(&cb, &table))] {
        let (result, _) = policy_priors_both(&cb, &table, cache.as_ref(), &acts, n, &opp, no, 0.02);
        assert_ne!(result.1, 0);
        for i in 0..n {
            if result.1 & (1 << i) != 0 { assert_eq!(result.0[i], 0.0); }
        }
        assert!(result.0[..n].iter().all(|x| x.is_finite() && *x >= 0.0));
        assert!((result.0.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn bench_roster_permutation_preserves_move_priors() {
    let dex = conformance::load_dex();
    let lead = mon("Snorlax", &["Body Slam", "Curse"]);
    let zap = mon("Zapdos", &["Thunderbolt", "Rest"]);
    let cloyster = mon("Cloyster", &["Surf", "Spikes"]);
    let b = [mon("Raikou", &["Thunderbolt", "Rest"]), mon("Gengar", &["Hypnosis", "Explosion"]), mon("Skarmory", &["Drill Peck", "Rest"])];
    let run = |a: &[PokemonSet]| {
        let (table, cb) = CompactBattle::from_battle(&battle(&dex, a, &b), &dex);
        let cache = TempoMatchCache::build(&cb, &table);
        let mut acts = [0; 7];
        let n = cb.legal_actions(&table, 0, &mut acts);
        let mut opp = [0; 7];
        let no = cb.legal_actions(&table, 1, &mut opp);
        let (p, _) = policy_priors_both(&cb, &table, Some(&cache), &acts, n, &opp, no, 0.02);
        (acts, n, p)
    };
    let (acts_a, n_a, p_a) = run(&[lead.clone(), zap.clone(), cloyster.clone()]);
    let (acts_b, n_b, p_b) = run(&[lead, cloyster, zap]);
    assert_eq!(n_a, n_b);
    for i in 0..n_a {
        let mapped = match acts_a[i] { 5 => 6, 6 => 5, x => x };
        let j = acts_b[..n_b].iter().position(|&x| x == mapped).unwrap();
        assert!((p_a.0[i] - p_b.0[j]).abs() < 1e-6, "action {}: original {}, bench-swapped {}", acts_a[i], p_a.0[i], p_b.0[j]);
    }
}
