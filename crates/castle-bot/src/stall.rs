//! Conservative `64 B`-native monotone resource ranks for `L_TURN = 0` last-mon heal endings.
//!
//! Reuses the mathematical proof structure of legacy `stall.rs` (`OneSidedHeal` & `TwoSidedHeal`)
//! specialized to `gen2-castle` (`64 B` `BattleState`, `L_TURN = 0`, zero heap allocations):
//! - Admits only quiescent `Phase::Normal`, `1v1` last-mon endings without `MysteryBerry`
//!   (the only PP-restoring mechanism in `64 B` Castle scope).
//! - Provides sound `check_edge(parent, child)` proof-obligation verification on every nonterminal
//!   child before prioritizing lower resource generations for bottom-up DAG closure.

use gen2_castle_engine::dex_data::{
    ItemKind, MoveEffect, ITEM_TABLE, MF_DRAIN_HALF, MOVE_NONE, MOVE_TABLE,
};
use gen2_castle_engine::state::{vol_flag, Phase, Winner};
use gen2_castle_engine::{BattleState, BattleStatic};

/// Classified `1v1` last-mon heal regime (zero-allocation `Copy` certificate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallClass {
    OneSided(OneSidedHeal),
    TwoSided(TwoSidedHeal),
}

/// Narrowly certified `1v1` ending in which only `healer` can regain HP.
///
/// Well-founded monotone rank under `L_TURN = 0`: `(pp_total, non_healer_hp)` (neither can ever
/// increase on any non-terminal transition when `MysteryBerry` and non-healer healing berries
/// are absent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneSidedHeal {
    pub healer: usize,
    pub non_healer: usize,
    pub active: [usize; 2],
}

/// Fixed-roster `1v1` ending in which both sides have repeatable healing.
///
/// Makes no HP-monotonicity claim; prioritizes `(healing_pp, pp_total)` while checking that
/// `pp_total` never increases on any nonterminal transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwoSidedHeal {
    pub active: [usize; 2],
    /// Bitmask of move slots (`0..4`) per side that can heal.
    pub healing_slot_mask: [u8; 2],
}

/// Compact `Copy` scheduling rank attached to graph nodes for resource-closure ordering.
/// Smaller key => closer to PP/HP exhaustion => close first so subgraphs fold permanently!
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StallRank {
    /// Primary ordering key: `pp_total + non_healer_hp` (`OneSided`) or `healing_pp` (`TwoSided`).
    pub primary: u32,
    /// Secondary ordering key: `pp_total`.
    pub pp_total: u16,
    /// Tertiary key: `non_healer_hp` (0 for `TwoSided`).
    pub non_healer_hp: u16,
}

#[inline]
fn move_can_heal(mv_id: u8) -> bool {
    if mv_id == MOVE_NONE {
        return false;
    }
    let md = &MOVE_TABLE[mv_id as usize];
    (md.flags & MF_DRAIN_HALF) != 0
        || matches!(
            md.effect,
            MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest | MoveEffect::PainSplit
        )
}

#[inline]
fn is_hp_healing_item(kind: ItemKind) -> bool {
    matches!(
        kind,
        ItemKind::Leftovers | ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice
    )
}

#[inline]
fn active_pp_total(state: &BattleState, active: [usize; 2]) -> u16 {
    let mut sum = 0u16;
    for side in 0..2 {
        let pp = state.mons[side][active[side]].pp;
        sum += pp[0] as u16 + pp[1] as u16 + pp[2] as u16 + pp[3] as u16;
    }
    sum
}

/// Attempt to classify a quiescent `1v1` root state into `OneSidedHeal` or `TwoSidedHeal`.
pub fn classify_stall(state: &BattleState, info: &BattleStatic) -> Option<StallClass> {
    if state.winner() != Winner::Ongoing || state.phase() != Phase::Normal {
        return None;
    }
    if state.alive_count(0) != 1 || state.alive_count(1) != 1 {
        return None;
    }
    let active = [state.active_idx(0), state.active_idx(1)];
    let mut repeatable_heal = [false; 2];
    let mut healing_slot_mask = [0u8; 2];
    let mut any_pain_split = false;

    for side in 0..2 {
        let slot = active[side];
        let mon = state.mons[side][slot];
        if !mon.is_alive() {
            return None;
        }
        let spec = info.mon(side, slot);
        let item_kind = ITEM_TABLE[state.mon_item(info, side, slot) as usize].kind;
        // MysteryBerry restores PP -> breaks PP non-increase invariant!
        if item_kind == ItemKind::MysteryBerry {
            return None;
        }
        if item_kind == ItemKind::Leftovers {
            repeatable_heal[side] = true;
        }

        let mut has_sleep_talk = false;
        for m in 0..4 {
            let mv = spec.moves[m];
            if mv != MOVE_NONE
                && mon.pp[m] > 0
                && MOVE_TABLE[mv as usize].effect == MoveEffect::SleepTalk
            {
                has_sleep_talk = true;
                break;
            }
        }
        for m in 0..4 {
            let mv = spec.moves[m];
            if mv == MOVE_NONE {
                continue;
            }
            if (mon.pp[m] > 0 || has_sleep_talk) && move_can_heal(mv) {
                repeatable_heal[side] = true;
                healing_slot_mask[side] |= 1 << m;
                if MOVE_TABLE[mv as usize].effect == MoveEffect::PainSplit {
                    any_pain_split = true;
                }
            }
        }
        // Leech Seed on `foe` heals `side` every turn!
        if state.has_vol(side ^ 1, vol_flag::LEECH_SEED) {
            repeatable_heal[side] = true;
        }
    }

    match repeatable_heal {
        [true, false] if !any_pain_split => {
            let non_healer = 1;
            let nh_item =
                ITEM_TABLE[state.mon_item(info, non_healer, active[non_healer]) as usize].kind;
            if is_hp_healing_item(nh_item) {
                return None;
            }
            Some(StallClass::OneSided(OneSidedHeal {
                healer: 0,
                non_healer,
                active,
            }))
        }
        [false, true] if !any_pain_split => {
            let non_healer = 0;
            let nh_item =
                ITEM_TABLE[state.mon_item(info, non_healer, active[non_healer]) as usize].kind;
            if is_hp_healing_item(nh_item) {
                return None;
            }
            Some(StallClass::OneSided(OneSidedHeal {
                healer: 1,
                non_healer,
                active,
            }))
        }
        [true, true] => Some(StallClass::TwoSided(TwoSidedHeal {
            active,
            healing_slot_mask,
        })),
        _ => None,
    }
}

impl StallClass {
    /// Compute the scheduling rank of `state`, returning `None` if fixed-roster identity fails.
    #[inline]
    pub fn rank(&self, state: &BattleState) -> Option<StallRank> {
        if state.winner() != Winner::Ongoing || state.phase() != Phase::Normal {
            return None;
        }
        if state.alive_count(0) != 1 || state.alive_count(1) != 1 {
            return None;
        }
        match *self {
            StallClass::OneSided(c) => {
                if state.active_idx(0) != c.active[0] || state.active_idx(1) != c.active[1] {
                    return None;
                }
                let pp_total = active_pp_total(state, c.active);
                let nh_hp = state.mons[c.non_healer][c.active[c.non_healer]].hp();
                Some(StallRank {
                    primary: (pp_total as u32) + (nh_hp as u32),
                    pp_total,
                    non_healer_hp: nh_hp,
                })
            }
            StallClass::TwoSided(c) => {
                if state.active_idx(0) != c.active[0] || state.active_idx(1) != c.active[1] {
                    return None;
                }
                let pp_total = active_pp_total(state, c.active);
                let mut heal_pp = 0u32;
                for side in 0..2 {
                    let mask = c.healing_slot_mask[side];
                    let pp = state.mons[side][c.active[side]].pp;
                    for m in 0..4 {
                        if (mask & (1 << m)) != 0 {
                            heal_pp += pp[m] as u32;
                        }
                    }
                }
                Some(StallRank {
                    primary: heal_pp,
                    pp_total,
                    non_healer_hp: 0,
                })
            }
        }
    }

    /// Verify proof obligation on a nonterminal transition `parent -> child`.
    /// Returns `true` iff all monotone non-increase invariants hold (PP never increases,
    /// and for `OneSidedHeal`, `non_healer_hp` never increases).
    #[inline]
    pub fn check_edge(&self, parent: &BattleState, child: &BattleState) -> bool {
        let Some(pr) = self.rank(parent) else {
            return false;
        };
        let Some(cr) = self.rank(child) else {
            return false;
        };
        let active = match *self {
            StallClass::OneSided(c) => c.active,
            StallClass::TwoSided(c) => c.active,
        };
        for side in 0..2 {
            let p_pp = parent.mons[side][active[side]].pp;
            let c_pp = child.mons[side][active[side]].pp;
            for m in 0..4 {
                if c_pp[m] > p_pp[m] {
                    return false;
                }
            }
        }
        match *self {
            StallClass::OneSided(_) => cr.non_healer_hp <= pr.non_healer_hp && cr.pp_total <= pr.pp_total,
            StallClass::TwoSided(_) => cr.pp_total <= pr.pp_total,
        }
    }
}

/// Bitmask of sides whose `last_move_slot` & `SPITE_CLEARED` can be safely erased (`quotiented`)
/// because the opposing roster contains neither `Encore` nor `Spite` (100% exact bisimulation!).
///
/// Bit 0 = side 0's `last_move_slot`/`SPITE_CLEARED` is unobservable (side 1 has no Encore/Spite).
/// Bit 1 = side 1's `last_move_slot`/`SPITE_CLEARED` is unobservable (side 0 has no Encore/Spite).
#[inline]
pub fn compute_last_move_quotient_mask(info: &BattleStatic) -> u8 {
    let mut mask = 0u8;
    for side in 0..2 {
        let foe = side ^ 1;
        let mut foe_observes_last_move = false;
        for slot in 0..3 {
            let sp = info.mon(foe, slot);
            if sp.species == 0 {
                continue;
            }
            for m in 0..4 {
                let mv = sp.moves[m];
                if mv != MOVE_NONE
                    && matches!(MOVE_TABLE[mv as usize].effect, MoveEffect::Encore | MoveEffect::Spite)
                {
                    foe_observes_last_move = true;
                    break;
                }
            }
            if foe_observes_last_move {
                break;
            }
        }
        if !foe_observes_last_move {
            mask |= 1 << side;
        }
    }
    mask
}

/// Canonicalize `state` for `L_TURN = 0` graph interning: strips `turn` AND erases unobservable
/// `last_move_slot` / `SPITE_CLEARED` bits for every side in `quotient_mask`.
#[inline(always)]
pub fn canonicalize_for_graph(mut state: BattleState, quotient_mask: u8) -> BattleState {
    state = state.canonical_without_turn();
    if (quotient_mask & 1) != 0 {
        state.set_last_move_slot(0, 4);
        state.clear_vol(0, vol_flag::SPITE_CLEARED);
    }
    if (quotient_mask & 2) != 0 {
        state.set_last_move_slot(1, 4);
        state.clear_vol(1, vol_flag::SPITE_CLEARED);
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::dex_data::{
        item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK,
    };
    use gen2_castle_engine::{init_battle, step_noop, Action, Gen5Rng, MonStatic};

    fn mk(sp: &str, lv: u8, hp: u16, st: [u16; 5], mvs: &[&str], it: &str) -> MonStatic {
        let mut mv = [0u8; 4];
        for (i, s) in mvs.iter().take(4).enumerate() {
            mv[i] = move_from_name(s).unwrap();
        }
        MonStatic::new(
            species_from_name(sp).unwrap(),
            lv,
            hp,
            st,
            mv,
            if it.is_empty() {
                ITEM_NONE
            } else {
                item_from_name(it).unwrap()
            },
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    #[test]
    fn classifies_one_sided_and_two_sided_heal_and_rejects_mystery_berry() {
        let blis = mk(
            "Blissey",
            55,
            397,
            [70, 70, 145, 205, 115],
            &["Softboiled", "Seismic Toss"],
            "Leftovers",
        );
        let clo = mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf"], "");
        let info = BattleStatic::new(
            [blis, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let st = init_battle(&info, &mut Gen5Rng::new(1));
        let cls = classify_stall(&st, &info).expect("should classify OneSidedHeal");
        assert!(matches!(cls, StallClass::OneSided(c) if c.healer == 0 && c.non_healer == 1));

        let mut next = st;
        step_noop(
            &mut next,
            &info,
            [Action::move_slot(1), Action::move_slot(0)],
            &mut Gen5Rng::new(2),
        );
        assert!(cls.check_edge(&st, &next));
        assert!(cls.rank(&next).unwrap() < cls.rank(&st).unwrap());

        // Give Cloyster Leftovers -> TwoSidedHeal
        let clo_l = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf"],
            "Leftovers",
        );
        let info2 = BattleStatic::new(
            [blis, MonStatic::default(), MonStatic::default()],
            [clo_l, MonStatic::default(), MonStatic::default()],
        );
        let st2 = init_battle(&info2, &mut Gen5Rng::new(1));
        assert!(matches!(classify_stall(&st2, &info2), Some(StallClass::TwoSided(_))));

        // Give Cloyster Mystery Berry -> must reject (None)
        let clo_mb = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf"],
            "Mystery Berry",
        );
        let info3 = BattleStatic::new(
            [blis, MonStatic::default(), MonStatic::default()],
            [clo_mb, MonStatic::default(), MonStatic::default()],
        );
        let st3 = init_battle(&info3, &mut Gen5Rng::new(1));
        assert!(classify_stall(&st3, &info3).is_none());
    }

    #[test]
    fn last_move_quotient_erases_only_when_foe_lacks_encore_and_spite() {
        let zap = mk("Zapdos", 55, 215, [150, 145, 190, 150, 165], &["Thunderbolt"], "");
        let clo = mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf"], "");
        let info_clean = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        assert_eq!(compute_last_move_quotient_mask(&info_clean), 0b11);

        let shuck = mk("Shuckle", 50, 126, [61, 281, 61, 281, 56], &["Encore"], "");
        let info_enc = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [shuck, MonStatic::default(), MonStatic::default()],
        );
        // Side 1 has Encore -> side 0's last_move_slot MUST be preserved (bit 0 = 0), side 1 can be erased (bit 1 = 1)
        assert_eq!(compute_last_move_quotient_mask(&info_enc), 0b10);
    }
}
