//! `gen2-castle-engine`: cache-line (`64 B`) pure-ADT battle engine for Gen 2 Gym Leader's Castle.

pub mod dex_data;
pub mod obs;
pub mod rng;
pub mod state;
pub mod step;

pub use obs::{
    CantReason, HealSource, IndirectDmgSource, NoopObs, ObsSink, PubSideCond, PubVol,
};
pub use rng::{BattleRng, FastRng, Gen5Rng};
pub use state::{
    Action, ActionMask, BattleState, BattleStatic, MonDyn, MonStatic, Phase, RosterStatic, Status,
    TeamStatic, Weather, Winner,
};
pub use step::{init_battle, init_battle_obs, legal_actions, step, step_noop};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dex_data::{
        item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK,
    };

    fn mk_mon(sp: &str, lvl: u8, hp: u16, stats: [u16; 5], moves: &[&str], item: &str) -> MonStatic {
        let mut mv = [0u8; 4];
        for (i, m) in moves.iter().take(4).enumerate() {
            mv[i] = move_from_name(m).expect("valid move");
        }
        MonStatic::new(
            species_from_name(sp).expect("valid species"),
            lvl,
            hp,
            stats,
            mv,
            if item.is_empty() {
                ITEM_NONE
            } else {
                item_from_name(item).expect("valid item")
            },
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    #[test]
    fn layout_invariants() {
        assert_eq!(core::mem::size_of::<MonDyn>(), 6);
        assert_eq!(core::mem::align_of::<MonDyn>(), 2);
        assert_eq!(core::mem::size_of::<BattleState>(), 64);
        assert_eq!(core::mem::align_of::<BattleState>(), 64);
        assert_eq!(core::mem::size_of::<MonStatic>(), 16);
        assert_eq!(core::mem::align_of::<MonStatic>(), 16);
        assert_eq!(core::mem::size_of::<BattleStatic>(), 96);
        assert_eq!(core::mem::align_of::<BattleStatic>(), 16);
        assert_eq!(core::mem::size_of::<Action>(), 1);
        assert_eq!(core::mem::size_of::<ActionMask>(), 1);
    }

    #[test]
    fn state_key_and_action_mask() {
        let m1 = mk_mon("Snorlax", 55, 292, [178, 128, 128, 178, 90], &["Body Slam", "Rest"], "Leftovers");
        let m2 = mk_mon("Zapdos", 50, 196, [141, 136, 176, 141, 151], &["Thunderbolt", "Rest"], "Leftovers");
        let info = BattleStatic::new([m1, m2, MonStatic::default()], [m2, m1, MonStatic::default()]);
        let mut rng = Gen5Rng::new(42);
        let s0 = init_battle(&info, &mut rng);
        let mut s1 = s0;
        assert_eq!(s0.state_key(), s1.state_key());
        s1.mons[0][0].set_hp(291);
        assert_ne!(s0.state_key(), s1.state_key());

        let mask = legal_actions(&s0, &info, 0);
        assert_eq!(mask.count(), 3); // 2 moves + 1 bench switch
        assert!(mask.contains(Action::move_slot(0)));
        assert!(mask.contains(Action::move_slot(1)));
        assert!(mask.contains(Action::switch_slot(1)));
        assert!(!mask.contains(Action::switch_slot(2)));
    }

    #[test]
    fn thief_steals_item_and_triggers_berserk_gene() {
        let umb = mk_mon("Umbreon", 50, 201, [116, 161, 111, 181, 116], &["Thief", "Splash"], "");
        let lax = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "Leftovers");
        let info = BattleStatic::new([umb, MonStatic::default(), MonStatic::default()], [lax, MonStatic::default(), MonStatic::default()]);
        let mut rng = Gen5Rng::new(123);
        let mut st = init_battle(&info, &mut rng);
        assert_eq!(st.mon_item(&info, 0, 0), ITEM_NONE);
        assert_eq!(st.mon_item(&info, 1, 0), item_from_name("Leftovers").unwrap());
        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st.mon_item(&info, 0, 0), item_from_name("Leftovers").unwrap());
        assert_eq!(st.mon_item(&info, 1, 0), ITEM_NONE);
    }

    #[test]
    fn baton_pass_pause_and_castle_pass_volatiles() {
        let clef = mk_mon("Clefable", 50, 201, [121, 124, 136, 141, 111], &["Minimize", "Defense Curl", "Baton Pass"], "");
        let lax = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "");
        let zap = mk_mon("Zapdos", 50, 196, [141, 136, 176, 141, 151], &["Splash"], "");
        let info = BattleStatic::new([clef, lax, zap], [lax, MonStatic::default(), MonStatic::default()]);
        let mut rng = Gen5Rng::new(77);
        let mut st = init_battle(&info, &mut rng);
        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng); // Minimize
        step_noop(&mut st, &info, [Action::move_slot(1), Action::move_slot(0)], &mut rng); // Defense Curl
        step_noop(&mut st, &info, [Action::move_slot(2), Action::move_slot(0)], &mut rng); // Baton Pass -> pause!
        assert_eq!(st.phase(), Phase::BatonPassP1);
        step_noop(&mut st, &info, [Action::switch_slot(1), Action::PASS], &mut rng);
        assert_eq!(st.phase(), Phase::Normal);
        assert_eq!(st.active_idx(0), 1);
        assert_eq!(st.boost(0, state::stat_idx::EVA), 1);
        assert_eq!(st.boost(0, state::stat_idx::DEF), 1);
        assert!(st.has_vol(0, state::vol_flag::MINIMIZE));
        assert!(st.has_vol(0, state::vol_flag::DEFENSE_CURL));
    }

    #[test]
    fn castle_ice_berry_cures_confusion_and_bitter_berry_is_inert() {
        let fast = mk_mon("Gengar", 50, 166, [116, 111, 181, 126, 161], &["Confuse Ray"], "");
        let ice_m = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "Ice Berry");
        let bit_m = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "Bitter Berry");

        let info1 = BattleStatic::new([fast, MonStatic::default(), MonStatic::default()], [ice_m, MonStatic::default(), MonStatic::default()]);
        let mut rng = Gen5Rng::new(9);
        let mut st1 = init_battle(&info1, &mut rng);
        step_noop(&mut st1, &info1, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st1.confusion_turns(1), 0);
        assert_eq!(st1.mon_item(&info1, 1, 0), ITEM_NONE);

        let info2 = BattleStatic::new([fast, MonStatic::default(), MonStatic::default()], [bit_m, MonStatic::default(), MonStatic::default()]);
        let mut rng2 = Gen5Rng::new(9);
        let mut st2 = init_battle(&info2, &mut rng2);
        step_noop(&mut st2, &info2, [Action::move_slot(0), Action::move_slot(0)], &mut rng2);
        assert!(st2.confusion_turns(1) > 0);
        assert_eq!(st2.mon_item(&info2, 1, 0), item_from_name("Bitter Berry").unwrap());
    }

    #[test]
    fn beat_up_castle_active_statused_still_hits() {
        let h = mk_mon("Houndoom", 50, 181, [141, 101, 161, 131, 146], &["Beat Up"], "");
        let lax = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "");
        let info = BattleStatic::new([h, MonStatic::default(), MonStatic::default()], [lax, MonStatic::default(), MonStatic::default()]);
        let mut rng = Gen5Rng::new(55);
        let mut st = init_battle(&info, &mut rng);
        st.mons[0][0].set_status(Status::Brn);
        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert!(st.mons[1][0].hp() < 266);
    }

    #[test]
    fn boost_mul_32_exact_all_stats_and_stages() {
        for stored in 1..=999i32 {
            for b in -6..=6i8 {
                let exact = if b == 0 {
                    stored
                } else if b > 0 {
                    (stored * (2 + b as i32)) >> 1
                } else {
                    (stored * 2) / (2 - b as i32)
                };
                assert_eq!(
                    step::apply_boost_stage(stored, b),
                    exact,
                    "mismatch at stored={stored}, boost={b}"
                );
            }
        }
    }

    #[test]
    fn action_mask_select8_exact_all_256() {
        for raw in 0u8..=255 {
            let mask = ActionMask(raw);
            let mut expected = Vec::new();
            for bit in 0..8u8 {
                if (raw & (1 << bit)) != 0 {
                    expected.push(Action(bit));
                }
            }
            assert_eq!(mask.count(), expected.len());
            for (i, &act) in expected.iter().enumerate() {
                assert_eq!(mask.nth(i), act, "mask={raw:#04x} idx={i}");
            }
        }
    }

    #[test]
    fn dual_faint_asymmetric_1v2_enters_force_switch_both() {
        let boom = mk_mon("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Explosion"], "");
        let target = mk_mon("Snorlax", 50, 10, [161, 116, 116, 161, 81], &["Splash"], "");
        let bench = mk_mon("Zapdos", 50, 196, [141, 136, 176, 141, 151], &["Splash"], "");
        // P1 has 1 bench mon alive, P2 has 2 bench mons alive.
        let info = BattleStatic::new(
            [boom, bench, MonStatic::default()],
            [target, bench, bench],
        );
        let mut rng = Gen5Rng::new(11);
        let mut st = init_battle(&info, &mut rng);
        st.mons[0][2].set_hp(0);
        st.mons[0][2].set_status(Status::Fnt);

        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st.phase(), Phase::ForceSwitchBoth);
        assert_eq!(st.active_idx(0), 0); // P1 sole bench must NOT land before P2 chooses!
        assert_eq!(st.active_idx(1), 0);

        step_noop(&mut st, &info, [Action::switch_slot(1), Action::switch_slot(2)], &mut rng);
        assert_eq!(st.phase(), Phase::Normal);
        assert_eq!(st.active_idx(0), 1);
        assert_eq!(st.active_idx(1), 2);
        assert_eq!(st.turn(), 2);
    }

    #[test]
    fn baton_pass_receiver_psn_faint_cancels_pending_move_even_with_sole_bench() {
        let bp_user = mk_mon("Jolteon", 50, 171, [116, 111, 161, 146, 181], &["Baton Pass"], "");
        let psn_mon = mk_mon("Marowak", 50, 166, [131, 161, 101, 131, 96], &["Splash"], "");
        let last_mon = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "");
        let foe = mk_mon("Starmie", 50, 166, [126, 136, 151, 136, 166], &["Recover"], "");
        let info = BattleStatic::new(
            [bp_user, psn_mon, last_mon],
            [foe, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(22);
        let mut st = init_battle(&info, &mut rng);
        st.mons[0][1].set_hp(1);
        st.mons[0][1].set_status(Status::Psn);
        st.mons[1][0].set_hp(22);

        // Turn 1: Jolteon outspeeds and Baton Passes (2 bench -> BatonPassP1); Starmie queued Recover.
        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st.phase(), Phase::BatonPassP1);

        // Pass to 1-HP poisoned Marowak -> faints on switch-in -> Turn-Cut MUST cancel Starmie's Recover!
        step_noop(&mut st, &info, [Action::switch_slot(1), Action::PASS], &mut rng);
        assert_eq!(st.mons[1][0].hp(), 22, "pending Recover must be cancelled by Baton Pass receiver faint");
    }

    #[test]
    fn high_jump_kick_crash_uses_variance_and_focus_band() {
        let lee = mk_mon("Hitmonlee", 50, 156, [171, 104, 86, 161, 138], &["High Jump Kick"], "Focus Band");
        let wob = mk_mon("Wobbuffet", 50, 296, [84, 109, 84, 109, 84], &["Protect"], "");
        let info = BattleStatic::new(
            [lee, MonStatic::default(), MonStatic::default()],
            [wob, MonStatic::default(), MonStatic::default()],
        );
        // 1. Variance: crash damage against Protect varies across seeds (not fixed max roll).
        let mut seen_hps = std::collections::BTreeSet::new();
        for seed in 1u64..128 {
            let mut rng = Gen5Rng::new(seed);
            let mut st = init_battle(&info, &mut rng);
            step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
            seen_hps.insert(st.mons[0][0].hp());
        }
        assert!(seen_hps.len() >= 3, "expected crash recoil damage variance, got {seen_hps:?}");

        // 2. Focus Band (30/256): lethal crash recoil can leave Hitmonlee at 1 HP!
        let mut survived_at_1 = false;
        for seed in 1u64..512 {
            let mut rng = Gen5Rng::new(seed);
            let mut st = init_battle(&info, &mut rng);
            st.mons[0][0].set_hp(5);
            step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
            if st.mons[0][0].hp() == 1 {
                survived_at_1 = true;
                break;
            }
        }
        assert!(survived_at_1, "Focus Band must be able to survive lethal High Jump Kick crash");
    }

    #[test]
    fn destiny_bond_preserved_on_baton_pass_pause_and_failure() {
        let gengar = mk_mon("Gengar", 50, 166, [116, 111, 181, 126, 161], &["Destiny Bond"], "");
        let bp = mk_mon("Umbreon", 50, 201, [116, 161, 111, 181, 116], &["Baton Pass"], "");
        let filler = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "");

        // Case 1: Baton Pass failure (0 bench on P2; P1 has bench so Destiny Bond succeeds) preserves foe's Destiny Bond.
        let info_fail = BattleStatic::new(
            [gengar, filler, MonStatic::default()],
            [bp, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(33);
        let mut st = init_battle(&info_fail, &mut rng);
        step_noop(&mut st, &info_fail, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert!(st.has_vol(0, state::vol_flag::DESTINY_BOND));

        // Case 2: Baton Pass pause (2 bench -> BatonPassP2) preserves foe's Destiny Bond until switch resolves.
        let info_pause = BattleStatic::new(
            [gengar, filler, MonStatic::default()],
            [bp, filler, filler],
        );
        let mut st2 = init_battle(&info_pause, &mut rng);
        step_noop(&mut st2, &info_pause, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st2.phase(), Phase::BatonPassP2);
        assert!(st2.has_vol(0, state::vol_flag::DESTINY_BOND));
        step_noop(&mut st2, &info_pause, [Action::PASS, Action::switch_slot(1)], &mut rng);
        assert!(!st2.has_vol(0, state::vol_flag::DESTINY_BOND));
    }

    #[test]
    fn rollout_and_must_recharge_expire_on_turn_cut() {
        let boom = mk_mon("Electrode", 50, 166, [101, 121, 131, 131, 191], &["Splash", "Explosion"], "");
        let bench = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "");
        let tank = mk_mon("Steelix", 50, 181, [136, 251, 106, 116, 81], &["Rollout", "Hyper Beam"], "");

        // Case 1: Rollout Turn-Cut expiry across ForceSwitch (2 bench -> explicit switch -> EOT clears rollout_cnt).
        let info = BattleStatic::new(
            [boom, bench, bench],
            [tank, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(44);
        let mut st = init_battle(&info, &mut rng);
        st.set_rollout_cnt(1, 2);
        st.set_rollout_slot(1, 0);
        // Electrode uses Explosion -> faints -> Steelix Rollout is Turn-Cut skipped!
        step_noop(&mut st, &info, [Action::move_slot(1), Action::FIGHT], &mut rng);
        assert_eq!(st.phase(), Phase::ForceSwitchP1);
        assert_eq!(st.rollout_cnt(1), 2);
        step_noop(&mut st, &info, [Action::switch_slot(1), Action::PASS], &mut rng);
        assert_eq!(st.phase(), Phase::Normal);
        assert_eq!(st.rollout_cnt(1), 0, "Turn-Cut skipped Rollout must expire at EOT");

        // Case 2: must_recharge Turn-Cut expiry across ForceSwitch.
        let mut st2 = init_battle(&info, &mut rng);
        st2.set_must_recharge(1, true);
        step_noop(&mut st2, &info, [Action::move_slot(1), Action::FIGHT], &mut rng);
        assert_eq!(st2.phase(), Phase::ForceSwitchP1);
        step_noop(&mut st2, &info, [Action::switch_slot(1), Action::PASS], &mut rng);
        assert_eq!(st2.phase(), Phase::Normal);
        assert!(!st2.must_recharge(1), "Turn-Cut skipped must_recharge must expire at EOT");
    }

    #[test]
    fn phaze_spikes_runs_after_phazer_leech_seed_heal() {
        let venu = mk_mon("Venusaur", 50, 186, [133, 134, 151, 151, 131], &["Leech Seed", "Splash"], "");
        let vap = mk_mon("Vaporeon", 55, 259, [127, 121, 176, 160, 127], &["Splash"], "");
        let kou = mk_mon("Raikou", 50, 200, [136, 126, 166, 151, 166], &["Roar"], "");
        let info = BattleStatic::new(
            [venu, vap, MonStatic::default()],
            [kou, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(55);
        let mut st = init_battle(&info, &mut rng);
        st.set_spikes(0, true);
        st.set_vol(1, state::vol_flag::LEECH_SEED);
        // Raikou Roars Venusaur -> Vaporeon (259/259) dragged in -> Raikou Leech Seed heals full Vaporeon (+0)
        // -> Spikes deals floor(259/8)=32 -> Vaporeon ends at 227/259 (NOT 252)!
        step_noop(&mut st, &info, [Action::move_slot(1), Action::move_slot(0)], &mut rng);
        assert_eq!(st.active_idx(0), 1);
        assert_eq!(st.mons[0][1].hp(), 259 - 32);
    }

    #[test]
    fn sleep_talk_clears_last_move_for_spite_and_rest_preserves_nightmare() {
        let king = mk_mon("Kingdra", 50, 181, [146, 146, 146, 146, 136], &["Sleep Talk", "Rest"], "");
        let p2 = mk_mon("Porygon2", 50, 191, [131, 141, 156, 146, 111], &["Spite", "Splash"], "");
        let info = BattleStatic::new(
            [king, MonStatic::default(), MonStatic::default()],
            [p2, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(66);
        let mut st = init_battle(&info, &mut rng);
        // Awake Sleep Talk fails AND clears last_move so Spite fails (PP only drops by 1 for Sleep Talk use).
        let pp0 = st.mons[0][0].pp[0];
        step_noop(&mut st, &info, [Action::move_slot(0), Action::move_slot(0)], &mut rng);
        assert_eq!(st.mons[0][0].pp[0], pp0 - 1, "Spite must fail after Sleep Talk");

        // Asleep + Nightmare: Sleep Talk -> Rest heals to 181, preserves Nightmare, takes 181/4=45 dmg -> 136!
        let mut st2 = init_battle(&info, &mut rng);
        st2.mons[0][0].set_hp(100);
        st2.mons[0][0].set_status(Status::Slp);
        st2.mons[0][0].set_sleep_turns(2);
        st2.set_vol(0, state::vol_flag::NIGHTMARE);
        step_noop(&mut st2, &info, [Action::move_slot(0), Action::move_slot(1)], &mut rng);
        assert!(st2.has_vol(0, state::vol_flag::NIGHTMARE));
        assert_eq!(st2.mons[0][0].hp(), 181 - (181 / 4));
    }

    #[test]
    fn init_battle_berserk_gene_respects_speed_order() {
        let slow = mk_mon("Snorlax", 50, 266, [161, 116, 116, 161, 81], &["Splash"], "Berserk Gene");
        let fast = mk_mon("Tauros", 55, 198, [165, 160, 100, 132, 176], &["Splash"], "Berserk Gene");
        let info = BattleStatic::new(
            [slow, MonStatic::default(), MonStatic::default()],
            [fast, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(98765);
        let st = init_battle(&info, &mut rng);
        let mut ref_rng = Gen5Rng::new(98765);
        let first_conf = (2 + ref_rng.random(4)) as u8;
        let second_conf = (2 + ref_rng.random(4)) as u8;
        assert_eq!(st.confusion_turns(1), first_conf, "faster P2 must consume Berserk Gene roll first");
        assert_eq!(st.confusion_turns(0), second_conf);
    }
}
