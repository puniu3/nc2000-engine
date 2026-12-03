use nc2000_engine::battle::PokemonSet;
use nc2000_engine::compact::{
    get_castle_speed_x3360, vol_bit, CompactBattle, CompactPreviewRoster, CompactWeather,
    CASTLE_SPEED_DENOM,
};
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::{stat_idx, Battle, Status};
use serde_json::json;
use std::collections::BTreeMap;

fn dex() -> Dex {
    Dex::from_json(include_str!("../../../data/gen2stadium2.json")).unwrap()
}

fn mon(species: &str, item: &str, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(json!({
        "species": species, "name": species, "item": item, "level": 50, "moves": moves
    }))
    .unwrap()
}

fn start(dex: &Dex, rules: Ruleset, teams: [&[PokemonSet]; 2]) -> Battle {
    let mut battle =
        Battle::from_fixture_with_ruleset(dex, "1,2,3,4", teams[0], teams[1], rules).unwrap();
    for (side, team) in teams.iter().enumerate() {
        let pick = ["team 1", "team 1,2", "team 1,2,3"][team.len() - 1];
        battle.choose(dex, side, pick).unwrap();
    }
    battle
}

#[test]
fn castle_speed_clamps_before_the_scaled_product_overflows() {
    // The unscaled numerator (8 * 319_567) is representable in the old implementation.
    // The scaled product is just past u32::MAX and wraps below the speed cap.
    let stored = 319_567;
    assert_eq!(
        get_castle_speed_x3360(stored, 6, false),
        999 * CASTLE_SPEED_DENOM
    );
    assert_eq!(
        get_castle_speed_x3360(stored, 6, true),
        999 * CASTLE_SPEED_DENOM / 4
    );
}

#[test]
fn castle_speed_matches_rational_staging_at_and_around_the_cap() {
    for stage in -6i8..=6 {
        let stage32 = i32::from(stage);
        let (num, den) = if stage >= 0 {
            (2 + stage32, 2)
        } else {
            (2, 2 - stage32)
        };
        let cap = 999 * den / num;
        for stored in [0, 1, 53, 137, cap - 1, cap, cap + 1, i16::MAX as i32] {
            let scaled = (stored.max(1) * num * CASTLE_SPEED_DENOM as i32 / den) as u32;
            let expected = scaled.min(999 * CASTLE_SPEED_DENOM);
            assert_eq!(get_castle_speed_x3360(stored, stage, false), expected);
            assert_eq!(get_castle_speed_x3360(stored, stage, true), expected / 4);
        }
    }
}

#[test]
fn future_sight_breaks_substitute_before_sand_forces_a_switch() {
    let dex = dex();
    let a = [
        mon("Umbreon", "", &["Splash"]),
        mon("Snorlax", "", &["Splash"]),
        mon("Starmie", "", &["Splash"]),
    ];
    let b = [mon("Mew", "", &["Splash"])];
    for rules in [Ruleset::PsStadium2, Ruleset::castle_raw_cgi(false)] {
        let (table, mut cb) = CompactBattle::from_battle(&start(&dex, rules, [&a, &b]), &dex);
        cb.mons[0].hp_pool = [1, 1];
        cb.mons[0].vol_flags |= vol_bit::SUBSTITUTE;
        cb.mons[3].boosts[stat_idx::ACC] = 6;
        cb.future_sight_turns[0] = 1;
        cb.future_sight_dmg[0] = 100;
        cb.weather_kind = CompactWeather::Sandstorm;
        cb.weather_turns = 3;

        cb.step_turn(&table, [0, 0]);
        assert_eq!(cb.mons[0].hp_pool, [0, 0], "{rules:?}");
        assert_eq!(cb.mons[0].status_raw(), Status::Fnt as u8, "{rules:?}");
        assert_eq!(cb.sides[0].alive_mask, 0b110, "{rules:?}");
        assert_eq!(
            [cb.sides[0].request, cb.sides[1].request],
            [2, 0],
            "{rules:?}"
        );
        assert_eq!(cb.future_sight_turns, [0, 0], "{rules:?}");
        let foe_after_sand = cb.mons[3].hp();

        cb.step_switch(&table, [5, 7]);
        assert_eq!(cb.sides[0].active_idx, 1, "{rules:?}");
        assert_eq!(cb.mons[1].hp(), table.mons[1].maxhp, "{rules:?}");
        assert_eq!(
            cb.mons[3].hp(),
            foe_after_sand,
            "no double sand tick under {rules:?}"
        );
        assert_eq!(cb.turn, 2, "{rules:?}");
        assert_eq!(
            [cb.sides[0].request, cb.sides[1].request],
            [1, 1],
            "{rules:?}"
        );
    }
}

#[test]
fn preview_pick_keeps_a_transferable_status_berry_live_after_thief() {
    let dex = dex();
    let a = [mon("Persian", "", &["Thief", "Rest"])];
    let b = [
        mon("Mew", "", &["Splash"]),
        mon("Snorlax", "Mint Berry", &["Splash"]),
    ];
    for rules in [Ruleset::PsStadium2, Ruleset::castle_raw_cgi(false)] {
        let preview = Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", &a, &b, rules).unwrap();
        let roster = CompactPreviewRoster::from_battle(&preview, &dex, None);
        let (table, mut cb) = roster.build_turn1([[1, 0, 0], [2, 0, 0]], 17);
        let mint = cb.mons[3].item;
        assert!(table.item_spec(mint).is_mintberry, "{rules:?}");
        cb.mons[0].hp_pool[0] /= 2;
        cb.step_turn(&table, [0, 0]);
        assert_eq!(cb.mons[0].item, mint, "{rules:?}");
        assert_eq!(cb.mons[3].item, 0, "{rules:?}");
        cb.step_turn(&table, [1, 0]);
        assert_eq!(cb.mons[0].hp(), table.mons[0].maxhp, "{rules:?}");
        assert_eq!(cb.mons[0].item, 0, "{rules:?}");
        assert_eq!(cb.mons[0].status_raw(), Status::None as u8, "{rules:?}");
    }
}

#[test]
fn four_move_fast_path_preserves_sparse_pp_and_switch_action_order() {
    let dex = dex();
    let a = [
        mon("Snorlax", "", &["Body Slam", "Rest", "Curse", "Earthquake"]),
        mon("Starmie", "", &["Surf"]),
        mon("Mew", "", &["Splash"]),
    ];
    let b = [mon("Skarmory", "", &["Splash"])];
    let (table, root) =
        CompactBattle::from_battle(&start(&dex, Ruleset::PsStadium2, [&a, &b]), &dex);
    for pp_mask in 0..16u8 {
        let mut cb = root;
        let mut expected = Vec::new();
        for m in 0..4u8 {
            let available = pp_mask & (1 << m) != 0;
            cb.mons[0].pp[m as usize] = u8::from(available);
            if available {
                expected.push(m);
            }
        }
        if expected.is_empty() {
            expected.push(0);
        }
        expected.extend([5, 6]);
        let mut got = [u8::MAX; 7];
        let n = cb.legal_actions(&table, 0, &mut got);
        assert_eq!(&got[..n], expected, "PP mask {pp_mask:04b}");
    }
}

#[test]
fn compact_search_key_matches_integer_hp_and_substitute_bucket_partitions() {
    let dex = dex();
    let a = [mon("Chansey", "", &["Substitute", "Soft-Boiled"])];
    let b = [mon("Mew", "", &["Splash"])];
    let (table, root) =
        CompactBattle::from_battle(&start(&dex, Ruleset::PsStadium2, [&a, &b]), &dex);
    let maxhp = table.mons[0].maxhp;
    for buckets in [1i64, 7, 16, 63, 255, 256, 257] {
        for pool in 0..2 {
            let mut by_bucket = BTreeMap::new();
            let mut by_key = BTreeMap::new();
            let top = if pool == 0 { maxhp } else { maxhp / 4 };
            for hp in 0..=top {
                let mut cb = root;
                cb.mons[0].hp_pool[pool] = hp;
                let quotient = i64::from(hp) * buckets / i64::from(maxhp);
                let expected = if pool == 1 && hp > 0 {
                    quotient.max(1)
                } else {
                    quotient
                };
                let key = cb.search_key(&table, buckets, true);
                let label = (buckets, pool, hp);
                assert_eq!(*by_bucket.entry(expected).or_insert(key), key, "{label:?}");
                assert_eq!(
                    *by_key.entry(key).or_insert(expected),
                    expected,
                    "{label:?}"
                );
            }
        }
    }
}
