//! Adversarial regression tests for `BattleState` hashing (`state_key`, `canonical_key`,
//! `search_key`) and Hidden Power name parsing in `gen2-castle-engine`.

use gen2_castle_engine::dex_data::{
    hidden_power_type_from_name, move_from_name, species_from_name, ITEM_NONE, MOVE_HIDDENPOWER,
    TYPE_DARK, TYPE_FIGHTING, TYPE_FIRE, TYPE_GRASS, TYPE_ICE,
};
use gen2_castle_engine::state::{BattleState, BattleStatic, MonStatic, Status};

fn mon(species: &str, max_hp: u16, stats: [u16; 5], moves: &[&str], hp_type: u8) -> MonStatic {
    let mut mv = [0u8; 4];
    for (i, m) in moves.iter().take(4).enumerate() {
        mv[i] = move_from_name(m).unwrap();
    }
    MonStatic::new(
        species_from_name(species).unwrap(),
        50,
        max_hp,
        stats,
        mv,
        ITEM_NONE,
        1,
        hp_type,
        70,
        255,
    )
}

fn sample_battle() -> (BattleStatic, BattleState, [[u16; 3]; 2], [[u32; 3]; 2]) {
    let p1 = [
        mon(
            "Snorlax",
            266,
            [161, 116, 116, 161, 81],
            &["Body Slam", "Earthquake", "Curse", "Rest"],
            TYPE_DARK,
        ),
        mon(
            "Zapdos",
            196,
            [141, 136, 176, 141, 151],
            &["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"],
            TYPE_ICE,
        ),
        mon(
            "Raikou",
            196,
            [136, 126, 166, 151, 166],
            &["Thunderbolt", "Crunch", "Rest", "Sleep Talk"],
            TYPE_ICE,
        ),
    ];
    let p2 = [
        mon(
            "Gengar",
            166,
            [116, 111, 181, 126, 161],
            &["Thunderbolt", "Ice Punch", "Explosion", "Destiny Bond"],
            TYPE_DARK,
        ),
        mon(
            "Skarmory",
            171,
            [131, 191, 91, 121, 121],
            &["Drill Peck", "Whirlwind", "Rest", "Curse"],
            TYPE_DARK,
        ),
        mon(
            "Blissey",
            362,
            [61, 61, 126, 186, 106],
            &["Seismic Toss", "Soft-Boiled", "Heal Bell", "Thunder Wave"],
            TYPE_DARK,
        ),
    ];
    let info = BattleStatic::new(p1, p2);
    let st = BattleState::new(&info);
    let mut max_hp = [[1u16; 3]; 2];
    let mut recip = [[1u32; 3]; 2];
    for s in 0..2 {
        for sl in 0..3 {
            let mhp = info.mon(s, sl).max_hp().max(1);
            max_hp[s][sl] = mhp;
            recip[s][sl] = (1u64 << 32).div_ceil(mhp as u64) as u32;
        }
    }
    (info, st, max_hp, recip)
}

#[test]
fn state_hash_fold_must_not_annihilate_p2_slot0_when_m6_matches_salt() {
    // Synthetic packed fields make one factor zero. P2 slot 0 must
    // still affect all three keys.
    let (_info, base, max_hp, recip) = sample_battle();

    let mut alive = base;
    alive.active_vol[1] = 0x1E98_DF25;
    alive.side_ctrl[0] = 0x1C65; // active_idx(0) = 1
    alive.side_ctrl[1] = 0x9FB2; // active_idx(1) = 2
    alive.mons[1][0].set_hp(166);
    alive.mons[1][0].set_status(Status::None);
    alive.mons[1][0].pp = [24, 24, 8, 8];

    let mut fainted = alive;
    fainted.mons[1][0].set_hp(0);
    fainted.mons[1][0].set_status(Status::Fnt);
    fainted.mons[1][0].pp = [0, 0, 0, 0];

    assert_ne!(alive, fainted);
    assert_ne!(
        alive.state_key(),
        fainted.state_key(),
        "state_key annihilated all 64 bits of m2 (P2 slot 0 alive vs fainted!) when m6 matched its XOR salt"
    );
    assert_ne!(
        alive.canonical_key(),
        fainted.canonical_key(),
        "canonical_key annihilated all 64 bits of m2 when m6 matched its XOR salt"
    );
    assert_ne!(
        alive.search_key(&max_hp, &recip, 16),
        fainted.search_key(&max_hp, &recip, 16),
        "search_key annihilated all 64 bits of m2 when m6 matched its XOR salt"
    );
}

#[test]
fn state_hash_fold_must_not_annihilate_p2_bench_when_m7_matches_salt() {
    // Exercise the same zero-product case for the word storing bench HP.
    let (_info, base, _max_hp, _recip) = sample_battle();

    let mut full = base;
    full.turn_phase_win = 0x2165;
    full.sub_hp = [0xAE, 0x75];
    full.items_field = 0xDB4F_0B91;
    full.mons[1][1].set_hp(171);
    full.mons[1][1].set_status(Status::None);
    full.mons[1][2].set_hp(362);
    full.mons[1][2].set_status(Status::None);

    let mut both_fainted = full;
    both_fainted.mons[1][1].set_hp(0);
    both_fainted.mons[1][1].set_status(Status::Fnt);
    both_fainted.mons[1][1].pp = [0, 0, 0, 0];
    both_fainted.mons[1][2].set_hp(0);
    both_fainted.mons[1][2].set_status(Status::Fnt);

    assert_ne!(full, both_fainted);
    assert_ne!(
        full.state_key(),
        both_fainted.state_key(),
        "state_key annihilated all 64 bits of m3 (both P2 bench mons alive vs fainted!) when m7 matched its XOR salt"
    );
}

#[test]
fn state_hash_must_not_collide_on_active_slot_and_last_move_slot() {
    let (_info, base, max_hp, recip) = sample_battle();

    let mut a = base;
    a.set_active_idx(0, 0);
    a.set_last_move_slot(0, 0);

    let mut b = base;
    b.set_active_idx(0, 1);
    b.set_last_move_slot(0, 2);

    assert_ne!(a, b);
    assert_ne!(a.state_key(), b.state_key());
    assert_ne!(a.canonical_key(), b.canonical_key());
    assert_ne!(a.search_key(&max_hp, &recip, 16), b.search_key(&max_hp, &recip, 16));
}

#[test]
fn state_hash_must_not_collide_on_active_slot_and_substitute_hp() {
    let (_info, base, max_hp, recip) = sample_battle();

    let mut a = base;
    a.set_active_idx(0, 0);
    a.sub_hp[0] = 0;

    let mut b = base;
    b.set_active_idx(0, 1);
    b.sub_hp[0] = 1;

    assert_ne!(a, b);
    assert_ne!(a.state_key(), b.state_key());
    assert_ne!(a.canonical_key(), b.canonical_key());
    assert_ne!(a.search_key(&max_hp, &recip, 16), b.search_key(&max_hp, &recip, 16));
}

#[test]
fn search_key_preserves_zero_and_full_hp_bucket_boundaries() {
    let (_info, base, max_hp, recip) = sample_battle();

    let mut zero_hp = base;
    zero_hp.mons[0][0].set_hp(0);

    let mut alive_1hp = base;
    alive_1hp.mons[0][0].set_hp(1);

    assert_ne!(zero_hp.search_key(&max_hp, &recip, 16), alive_1hp.search_key(&max_hp, &recip, 16),);

    let mut full_hp = base;
    full_hp.mons[0][0].set_hp(max_hp[0][0]);
    assert_ne!(
        zero_hp.search_key(&max_hp, &recip, 1024),
        full_hp.search_key(&max_hp, &recip, 1024),
    );
}

#[test]
fn hidden_power_type_from_name_parses_showdown_power_suffixed_ids() {
    let cases = [
        ("hiddenpowerice70", TYPE_ICE),
        ("hiddenpowerfire70", TYPE_FIRE),
        ("hiddenpowergrass68", TYPE_GRASS),
        ("hiddenpowerfighting50", TYPE_FIGHTING),
        ("Hidden Power Ice 70", TYPE_ICE),
        ("Hidden Power [Fire] 68", TYPE_FIRE),
    ];
    for (raw, expected) in cases {
        assert_eq!(move_from_name(raw), Some(MOVE_HIDDENPOWER));
        assert_eq!(hidden_power_type_from_name(raw), Some(expected));
    }
}
