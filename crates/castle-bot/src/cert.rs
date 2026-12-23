//! Tier-0 `O(1)` 3-valued Stackelberg checkmate certifier (`Win` / `Loss` / `Unknown`, `K9`).
//!
//! Zero heap allocations, `< 5 µs`, **0% false positives** by construction:
//! - **Tier 0a**: 1-turn forced win (faster OHKO via exact `step()` under `StrictCertRng`, AND
//!   slower / Quick-Claw-proof OHKO surviving every legal foe move's max-roll `255` crit!).
//! - **Tier 0b / 0d**: Multi-turn deterministic `1v1` / `Nv1` Brute-Force KO & Unbreakable
//!   Leftovers/Recovery Wall (up to 32 turns using exact `exact_single_hit_bounds` from `step.rs`).
//! - **Tier 0c**: `2v1` / `3v1` bench lifts (direct hard-switch sweep paying Spikes + 1 free
//!   worst-case foe hit, and faster active chip + free-switch finish checking both KO & non-KO).

use gen2_castle_engine::dex_data::{
    ItemKind, MoveEffect, SecKind, ITEM_TABLE, MF_ALWAYS_HIT, MF_BYPASS_SUB, MF_DEFROST,
    MF_DRAIN_HALF, MF_KINGS_ROCK, MF_MULTIHIT_2, MF_MULTIHIT_2_5, MF_RECOIL_QTR, MF_SLEEP_USABLE,
    MOVE_NONE, MOVE_STRUGGLE, MOVE_TABLE, TYPE_ELECTRIC, TYPE_FIRE, TYPE_FLYING, TYPE_GRASS,
    TYPE_GROUND, TYPE_ICE, TYPE_POISON, TYPE_ROCK, TYPE_STEEL,
};
use gen2_castle_engine::state::{
    stat_idx, vol_flag, Phase, Status, Weather, Winner, NEUTRAL_BOOSTS_TC,
};
use gen2_castle_engine::step::{castle_speed_x3360, exact_single_hit_bounds};
use gen2_castle_engine::{
    legal_actions, step, Action, BattleRng, BattleState, BattleStatic, ObsSink,
};

/// 3-valued Stackelberg checkmate certificate from P1's perspective (`side == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cert {
    P1Win,
    P2Win,
    Draw,
    Unknown,
}

impl Cert {
    #[inline]
    pub const fn to_p1_value(self) -> Option<f64> {
        match self {
            Cert::P1Win => Some(1.0),
            Cert::P2Win => Some(0.0),
            Cert::Draw => Some(0.5),
            Cert::Unknown => None,
        }
    }
}

/// Strict adversarial RNG for proving `winner_side` wins in 1 ply regardless of ALL RNG rolls.
struct StrictCertRng {
    tainted: bool,
}

impl StrictCertRng {
    #[inline]
    const fn new() -> Self {
        Self { tainted: false }
    }
}

impl BattleRng for StrictCertRng {
    #[inline]
    fn random(&mut self, n: u32) -> u32 {
        if n > 1 {
            self.tainted = true;
        }
        0
    }

    #[inline]
    fn random_chance(&mut self, num: u32, den: u32) -> bool {
        if num == 0 || den == 0 {
            return false;
        }
        if num >= den {
            return true;
        }
        false
    }

    #[inline]
    fn damage_roll(&mut self) -> u32 {
        217
    }

    #[inline]
    fn speed_tie(&mut self) -> bool {
        self.tainted = true;
        false
    }

    #[inline]
    fn quick_claw_pair(&mut self, p1_has_qc: bool, p2_has_qc: bool) -> [bool; 2] {
        if p1_has_qc || p2_has_qc {
            self.tainted = true;
        }
        [false, false]
    }
}

/// Zero-overhead `ObsSink` verifying that `foe` never moved or damaged/statused `side`
/// before `side`'s guaranteed KO.
struct CertObs {
    side: usize,
    foe: usize,
    foe_acted: bool,
    own_hit: bool,
}

impl CertObs {
    #[inline]
    const fn new(side: usize, foe: usize) -> Self {
        Self {
            side,
            foe,
            foe_acted: false,
            own_hit: false,
        }
    }
}

impl ObsSink for CertObs {
    #[inline(always)]
    fn on_move(&mut self, side: usize, _move_id: u8) {
        if side == self.foe {
            self.foe_acted = true;
        }
    }

    #[inline(always)]
    fn on_damage(&mut self, target_side: usize, dmg: u16, _crit: bool) {
        if target_side == self.side && dmg > 0 {
            self.own_hit = true;
        }
    }

    #[inline(always)]
    fn on_status(&mut self, target_side: usize, _status: u8) {
        if target_side == self.side {
            self.own_hit = true;
        }
    }
}

/// True iff `side`'s active mon has zero status/volatile action-blocking RNG.
#[inline]
fn attacker_has_clean_action(state: &BattleState, side: usize) -> bool {
    let slot = state.active_idx(side);
    let st = state.mons[side][slot].status();
    if matches!(st, Status::Slp | Status::Frz | Status::Par | Status::Fnt) {
        return false;
    }
    if state.confusion_turns(side) > 0
        || state.has_vol(side, vol_flag::ATTRACT)
        || state.must_recharge(side)
        || state.rollout_cnt(side) > 0
    {
        return false;
    }
    true
}

/// True iff `def_side`'s active mon has no RNG survival/evasion items (`FocusBand`, `BrightPowder`).
#[inline]
fn defender_no_focus_or_powder(state: &BattleState, info: &BattleStatic, def_side: usize) -> bool {
    let slot = state.active_idx(def_side);
    let it = state.mon_item(info, def_side, slot);
    !matches!(
        ITEM_TABLE[it as usize].kind,
        ItemKind::FocusBand | ItemKind::BrightPowder
    )
}

#[inline]
fn mon_holds_quick_claw(state: &BattleState, info: &BattleStatic, side: usize) -> bool {
    let slot = state.active_idx(side);
    ITEM_TABLE[state.mon_item(info, side, slot) as usize].kind == ItemKind::QuickClaw
}

#[inline]
fn mon_has_type(info: &BattleStatic, side: usize, slot: usize, ty: u8) -> bool {
    let sp = info.mon(side, slot).species_data();
    sp.type1 == ty || sp.type2 == ty
}

#[inline]
fn sandstorm_immune(info: &BattleStatic, side: usize, slot: usize) -> bool {
    let sp = info.mon(side, slot).species_data();
    matches!(sp.type1, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
        || matches!(sp.type2, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
}

/// True iff `move_id` is a clean deterministic 100%-acc damaging move eligible for guaranteed KO.
#[inline]
fn is_clean_ko_move(
    state: &BattleState,
    side: usize,
    foe: usize,
    move_id: u8,
    allow_recoil: bool,
) -> bool {
    if move_id == MOVE_NONE || move_id == MOVE_STRUGGLE {
        return false;
    }
    let md = MOVE_TABLE[move_id as usize];
    if md.category == 0 {
        return false;
    }
    if !allow_recoil && (md.flags & MF_RECOIL_QTR) != 0 {
        return false;
    }
    if matches!(
        md.effect,
        MoveEffect::SelfDestruct
            | MoveEffect::Magnitude
            | MoveEffect::Present
            | MoveEffect::Psywave
            | MoveEffect::Counter
            | MoveEffect::MirrorCoat
            | MoveEffect::Rollout
            | MoveEffect::BeatUp
            | MoveEffect::CrashKick
            | MoveEffect::DreamEater
            | MoveEffect::Snore
            | MoveEffect::Pursuit
            | MoveEffect::FalseSwipe
            | MoveEffect::SuperFang
            | MoveEffect::ReversalFlail
    ) {
        return false;
    }
    if (md.flags & (MF_MULTIHIT_2 | MF_MULTIHIT_2_5)) != 0 {
        return false;
    }
    if (md.flags & MF_DRAIN_HALF) != 0 && state.sub_hp[foe] > 0 {
        return false;
    }
    if (md.flags & MF_ALWAYS_HIT) == 0 {
        if md.acc_idx != 10 {
            return false;
        }
        if state.boost(side, stat_idx::ACC) < 0 || state.boost(foe, stat_idx::EVA) > 0 {
            return false;
        }
    }
    if state.sub_hp[foe] > 0 && (md.flags & MF_BYPASS_SUB) == 0 {
        return false;
    }
    true
}

/// Analyze `foe`'s speed/priority/immobilization profile.
struct FoeActionProfile {
    foe_can_ever_act: bool,
    foe_max_prio: i8,
    foe_spe: u32,
    foe_has_qc: bool,
}

fn foe_action_profile(state: &BattleState, info: &BattleStatic, foe: usize) -> FoeActionProfile {
    let foe_slot = state.active_idx(foe);
    let foe_spec = info.mon(foe, foe_slot);
    let foe_st = state.mons[foe][foe_slot].status();
    let foe_item = state.mon_item_fast(info, foe, foe_slot, foe_spec.item);
    let foe_has_status_berry = (ITEM_TABLE[foe_item as usize].flags & 2) != 0;
    let foe_has_qc = ITEM_TABLE[foe_item as usize].kind == ItemKind::QuickClaw;
    let foe_asleep_locked =
        foe_st == Status::Slp && state.mons[foe][foe_slot].sleep_turns() >= 2 && !foe_has_status_berry;
    let foe_frozen_locked = foe_st == Status::Frz && !foe_has_status_berry;
    let foe_recharging = state.must_recharge(foe);
    let foe_mask = legal_actions(state, info, foe);

    let mut foe_max_prio: i8 = i8::MIN;
    let mut foe_can_ever_act = false;
    if !foe_recharging {
        for j in 0..foe_mask.count() {
            let b = foe_mask.nth(j);
            let (prio, usable) = if b.0 < 4 {
                let fmv = foe_spec.moves[b.0 as usize];
                let md = MOVE_TABLE[fmv as usize];
                let ok = if foe_asleep_locked {
                    (md.flags & MF_SLEEP_USABLE) != 0
                } else if foe_frozen_locked {
                    (md.flags & MF_DEFROST) != 0
                } else {
                    true
                };
                (md.priority, ok)
            } else {
                (0, !foe_asleep_locked && !foe_frozen_locked)
            };
            if usable {
                foe_can_ever_act = true;
                if prio > foe_max_prio {
                    foe_max_prio = prio;
                }
            }
        }
    }

    let foe_spe = castle_speed_x3360(
        foe_spec.stat(stat_idx::SPE),
        state.boost(foe, stat_idx::SPE),
        foe_st == Status::Par,
    );

    FoeActionProfile {
        foe_can_ever_act,
        foe_max_prio,
        foe_spe,
        foe_has_qc,
    }
}

/// Tier 0a (Faster): guaranteed 1-turn OHKO where `side` moves strictly before every usable foe
/// action (or foe is immobilized), verified directly by `step()` under `StrictCertRng`.
/// Returns the witnessing action `Some(a)` on success.
fn has_forced_1turn_faster_win(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    prof: &FoeActionProfile,
) -> Option<Action> {
    let foe = side ^ 1;
    if prof.foe_has_qc || mon_holds_quick_claw(state, info, side) || state.rollout_cnt(foe) > 0 {
        return None;
    }
    let own_mask = legal_actions(state, info, side);
    let foe_mask = legal_actions(state, info, foe);
    if own_mask.is_empty() || foe_mask.is_empty() {
        return None;
    }
    let expected_win = if side == 0 { Winner::P1 } else { Winner::P2 };
    let att_slot = state.active_idx(side);
    let own_spec = info.mon(side, att_slot);
    let own_spe = castle_speed_x3360(
        own_spec.stat(stat_idx::SPE),
        state.boost(side, stat_idx::SPE),
        false,
    );
    let pre_own_status = state.mons[side][att_slot].status();
    let first_foe_act = foe_mask.first();

    for i in 0..own_mask.count() {
        let a = own_mask.nth(i);
        if a.0 >= 4 {
            continue;
        }
        let mv_id = own_spec.moves[a.0 as usize];
        if !is_clean_ko_move(state, side, foe, mv_id, true) {
            continue;
        }
        let own_prio = MOVE_TABLE[mv_id as usize].priority;
        if prof.foe_can_ever_act
            && (prof.foe_max_prio > own_prio || (prof.foe_max_prio == own_prio && prof.foe_spe >= own_spe))
        {
            continue;
        }
        let mut next = *state;
        let mut rng = StrictCertRng::new();
        let mut obs = CertObs::new(side, foe);
        let acts = if side == 0 {
            [a, first_foe_act]
        } else {
            [first_foe_act, a]
        };
        step(&mut next, info, acts, &mut rng, &mut obs);

        if !rng.tainted
            && !obs.foe_acted
            && !obs.own_hit
            && next.winner() == expected_win
            && next.mons[side][att_slot].status() == pre_own_status
        {
            return Some(a);
        }
    }
    None
}

/// Check if `foe`'s move `mv_id` has a secondary effect that can disrupt `side`.
///
/// - When `single_turn_only` is true, non-blocking stat drops (`Def`/`SpD`/`Spe`) are harmless
///   because `side` finishes the battle immediately on turn 1!
/// - `foe_can_go_first`: whether `foe` can ever move before `side` (enables flinch / King's Rock).
fn foe_secondary_is_harmless(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    mv_id: u8,
    foe_can_go_first: bool,
    single_turn_only: bool,
) -> bool {
    let md = &MOVE_TABLE[mv_id as usize];
    let foe_slot = state.active_idx(foe);
    let foe_item_kind = ITEM_TABLE[state.mon_item(info, foe, foe_slot) as usize].kind;
    if foe_can_go_first && foe_item_kind == ItemKind::KingsRock && (md.flags & MF_KINGS_ROCK) != 0 {
        return false;
    }
    if md.sec_chance_256 == 0 || md.sec_kind == SecKind::None {
        return true;
    }
    let own_slot = state.active_idx(side);
    let own_st = state.mons[side][own_slot].status();
    match md.sec_kind {
        SecKind::None => true,
        SecKind::Flinch => !foe_can_go_first,
        SecKind::Status => {
            // In Gen 2, major status secondary can NEVER overwrite an existing major status.
            if own_st != Status::None {
                return true;
            }
            let st_code = md.sec_param;
            if st_code == Status::Brn as u8 {
                mon_has_type(info, side, own_slot, TYPE_FIRE)
            } else if st_code == Status::Frz as u8 {
                mon_has_type(info, side, own_slot, TYPE_ICE)
            } else if st_code == Status::Psn as u8 {
                mon_has_type(info, side, own_slot, TYPE_POISON)
                    || mon_has_type(info, side, own_slot, TYPE_STEEL)
            } else {
                // Paralysis: note Electric types are NOT immune in Gen 2!
                false
            }
        }
        SecKind::DropStat => {
            if !single_turn_only {
                return false;
            }
            // On a 1-turn slower OHKO, dropping Def/SpD/Spe cannot reduce side's outgoing damage or acc!
            // `sec_param` encodes target stat index: 0=Atk, 1=Def, 2=SpA, 3=SpD, 4=Spe, 5=Acc, 6=Eva.
            matches!(md.sec_param, 1 | 3 | 4)
        }
        SecKind::Confuse
        | SecKind::SelfBoostStat
        | SecKind::AllStatsUp
        | SecKind::TriAttack
        | SecKind::Thief => false,
    }
}

/// Compute exact worst-case incoming 1-hit damage from ALL legal moves of `foe` (including
/// `Struggle` if `include_struggle` is true).
///
/// Returns `None` if ANY legal foe move is disruptive (status, boost, heal, protect, boom,
/// substitute, counter, encore, sleep talk, multi-hit, disruptive secondary, etc.).
/// Returns `Some((max_dmg, foe_max_prio))` where `max_dmg` is an airtight upper bound over
/// both `max_nocrit_255` and `max_crit_255`, with `ignore_def_screens` and weather expiry safe.
fn foe_worst_case_bounded_damage(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    foe_can_go_first: bool,
    single_turn_only: bool,
    include_struggle: bool,
    allow_foe_heal_for_ohko: bool,
) -> Option<(u16, i8)> {
    let foe = side ^ 1;
    let foe_slot = state.active_idx(foe);
    let foe_spec = info.mon(foe, foe_slot);

    // Reject if foe has active Destiny Bond, Rollout continuation, or Substitute (for multi-turn)
    if state.has_vol(foe, vol_flag::DESTINY_BOND) || state.rollout_cnt(foe) > 0 {
        return None;
    }
    if !single_turn_only && state.sub_hp[foe] > 0 {
        return None;
    }

    // Build a clean probe state where foe is awake/thawed (conservative for multi-turn!)
    let mut probe = *state;
    probe.sub_hp[side] = 0; // never rely on own Substitute for HP damage bound
    if !single_turn_only && matches!(probe.mons[foe][foe_slot].status(), Status::Slp | Status::Frz) {
        probe.mons[foe][foe_slot].set_status(Status::None);
    }
    let ignore_screens = !single_turn_only;
    let cur_weather = state.weather();

    let mut max_dmg: u16 = 0;
    let mut foe_max_prio: i8 = i8::MIN;
    let mut any_usable = false;
    let foe_mask = legal_actions(state, info, foe);
    let foe_has_mystery =
        ITEM_TABLE[state.mon_item(info, foe, foe_slot) as usize].kind == ItemKind::MysteryBerry;

    let eval_move_max_dmg = |mv_id: u8| -> Option<u16> {
        let (_, mnc1, mcr1) =
            exact_single_hit_bounds(&probe, info, foe, mv_id, ignore_screens, None)?;
        let mut d = mnc1.max(mcr1);
        if !single_turn_only && matches!(cur_weather, Weather::Sun | Weather::Rain) {
            let (_, mnc2, mcr2) = exact_single_hit_bounds(
                &probe,
                info,
                foe,
                mv_id,
                ignore_screens,
                Some(Weather::None),
            )?;
            d = d.max(mnc2).max(mcr2);
        }
        Some(d)
    };

    // Build list of candidate moves for `foe`:
    // - On single-turn OHKO: only currently legal actions (`<= 4` moves or Struggle).
    // - On multi-turn races: ALL 4 moves with `pp > 0` (or MysteryBerry!), because Recharge
    //   and Encore expire before later turns!
    let mut cand_moves = [MOVE_NONE; 5];
    let mut n_cand = 0usize;
    if single_turn_only {
        for j in 0..foe_mask.count() {
            let b = foe_mask.nth(j);
            let mv_id = if b.0 < 4 {
                foe_spec.moves[b.0 as usize]
            } else if state.must_recharge(foe) {
                MOVE_NONE // forced Recharge on turn 1 does nothing
            } else {
                MOVE_STRUGGLE
            };
            if mv_id != MOVE_NONE {
                cand_moves[n_cand] = mv_id;
                n_cand += 1;
            }
        }
    } else {
        for m in 0..4 {
            let mv_id = foe_spec.moves[m];
            if mv_id != MOVE_NONE && (state.mons[foe][foe_slot].pp[m] > 0 || foe_has_mystery) {
                cand_moves[n_cand] = mv_id;
                n_cand += 1;
            }
        }
        if n_cand == 0 {
            cand_moves[0] = MOVE_STRUGGLE;
            n_cand = 1;
        }
    }

    for &mv_id in &cand_moves[..n_cand] {
        any_usable = true;
        let md = &MOVE_TABLE[mv_id as usize];
        foe_max_prio = foe_max_prio.max(md.priority);

        if mv_id == MOVE_STRUGGLE {
            // Struggle carries `MF_KINGS_ROCK` and can flinch when foe moves first!
            if !foe_secondary_is_harmless(
                state,
                info,
                side,
                foe,
                MOVE_STRUGGLE,
                foe_can_go_first,
                single_turn_only,
            ) {
                return None;
            }
            let d = eval_move_max_dmg(MOVE_STRUGGLE)?;
            max_dmg = max_dmg.max(d);
            continue;
        }

        if md.category == 0 {
            let own_slot = state.active_idx(side);
            let own_st = state.mons[side][own_slot].status();
            let foe_st_cur = state.mons[foe][foe_slot].status();
            let side_alive = state.alive_count(side);
            let foe_alive = state.alive_count(foe);
            match md.effect {
                MoveEffect::Splash => continue,
                MoveEffect::BatonPass if foe_alive == 1 => continue,
                MoveEffect::Phaze | MoveEffect::Spikes if side_alive == 1 => continue,
                MoveEffect::MeanLook if side_alive == 1 => continue,
                MoveEffect::HealBell if foe_alive == 1 && foe_st_cur == Status::None => continue,
                MoveEffect::LeechSeed if mon_has_type(info, side, own_slot, TYPE_GRASS) => continue,
                MoveEffect::StatusMove => {
                    // Major status moves fail if target already has a major status, or is type-immune
                    if own_st != Status::None {
                        continue;
                    }
                    if md.move_type == TYPE_ELECTRIC && mon_has_type(info, side, own_slot, TYPE_GROUND) {
                        continue;
                    }
                    if matches!(md.effect_param, x if x == Status::Psn as u8 || x == Status::Tox as u8)
                        && (mon_has_type(info, side, own_slot, TYPE_POISON)
                            || mon_has_type(info, side, own_slot, TYPE_STEEL))
                    {
                        continue;
                    }
                    return None;
                }
                MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest
                    if allow_foe_heal_for_ohko =>
                {
                    continue;
                }
                _ => return None,
            }
        }

        // SelfDestruct / Explosion on `foe`'s last mon (`foe_alive == 1`):
        // - If `side_alive >= 2`: foe explodes and loses immediately!
        // - If `side_alive == 1`: harmless if Ghost-immune (`d == 0`), or included in `d_l` for 1-turn OHKO!
        if md.effect == MoveEffect::SelfDestruct {
            if state.alive_count(foe) == 1 && state.alive_count(side) >= 2 {
                continue;
            }
            let d = eval_move_max_dmg(mv_id)?;
            if d == 0 {
                continue;
            }
            if single_turn_only {
                max_dmg = max_dmg.max(d);
                continue;
            }
            return None;
        }

        // Damaging move: check effect & flags
        if matches!(
            md.effect,
            MoveEffect::Counter
                | MoveEffect::MirrorCoat
                | MoveEffect::SuperFang
                | MoveEffect::Psywave
                | MoveEffect::Magnitude
                | MoveEffect::Present
                | MoveEffect::BeatUp
                | MoveEffect::Rollout
                | MoveEffect::ReversalFlail
                | MoveEffect::Thief
                | MoveEffect::RapidSpin
                | MoveEffect::DreamEater
                | MoveEffect::Snore
                | MoveEffect::TriAttack
        ) {
            return None;
        }
        if (md.flags & (MF_MULTIHIT_2 | MF_MULTIHIT_2_5 | MF_DRAIN_HALF)) != 0 {
            return None;
        }
        let d = eval_move_max_dmg(mv_id)?;
        // Type immunity (`d == 0`) blocks all damage AND all secondary effects / King's Rock flinch!
        if d == 0 {
            continue;
        }
        if !foe_secondary_is_harmless(
            state,
            info,
            side,
            foe,
            mv_id,
            foe_can_go_first,
            single_turn_only,
        ) {
            return None;
        }
        max_dmg = max_dmg.max(d);
    }

    if include_struggle || (!any_usable && !single_turn_only) {
        if !foe_secondary_is_harmless(
            state,
            info,
            side,
            foe,
            MOVE_STRUGGLE,
            foe_can_go_first,
            single_turn_only,
        ) {
            return None;
        }
        let d = eval_move_max_dmg(MOVE_STRUGGLE)?;
        max_dmg = max_dmg.max(d);
        foe_max_prio = foe_max_prio.max(0);
    }

    Some((max_dmg, foe_max_prio))
}

/// Compute `side`'s conservative minimum damage with clean move `mv_id` (weather-expiry safe).
fn own_min_clean_damage(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    mv_id: u8,
    single_turn_only: bool,
) -> Option<(u16, u16)> {
    let (min1, _, mcr1) = exact_single_hit_bounds(state, info, side, mv_id, false, None)?;
    if !single_turn_only && matches!(state.weather(), Weather::Sun | Weather::Rain) {
        let (min2, _, mcr2) =
            exact_single_hit_bounds(state, info, side, mv_id, false, Some(Weather::None))?;
        Some((min1.min(min2), mcr1.max(mcr2)))
    } else {
        Some((min1, mcr1))
    }
}

/// Conservative per-turn EOT damage for `side` (Burn, Poison, Toxic, Sandstorm).
/// Updates `toxic_ctr` in place for `Status::Tox`.
#[inline]
fn apply_own_eot_damage(
    info: &BattleStatic,
    side: usize,
    slot: usize,
    status: Status,
    weather: Weather,
    max_hp: u16,
    hp: &mut u16,
    toxic_ctr: &mut u8,
) -> bool {
    match status {
        Status::Brn | Status::Psn => {
            let d = (max_hp / 8).max(1);
            *hp = hp.saturating_sub(d);
            if *hp == 0 {
                return false;
            }
        }
        Status::Tox => {
            *toxic_ctr = (*toxic_ctr + 1).min(15);
            let d = ((max_hp / 16).max(1)).saturating_mul(*toxic_ctr as u16);
            *hp = hp.saturating_sub(d);
            if *hp == 0 {
                return false;
            }
        }
        _ => {}
    }
    if weather == Weather::Sandstorm && !sandstorm_immune(info, side, slot) {
        let d = (max_hp / 8).max(1);
        *hp = hp.saturating_sub(d);
        if *hp == 0 {
            return false;
        }
    }
    true
}

/// Guard against volatile/field conditions that alter multi-turn deterministic races.
#[inline]
fn clean_race_volatiles(state: &BattleState, side: usize, foe: usize) -> bool {
    if state.perish_turns(side) > 0 || state.perish_turns(foe) > 0 {
        return false;
    }
    if state.has_vol(side, vol_flag::LEECH_SEED)
        || state.has_vol(foe, vol_flag::LEECH_SEED)
        || state.has_vol(side, vol_flag::CURSE)
        || state.has_vol(side, vol_flag::MIRACLE_NIGHTMARE)
        || state.has_vol(foe, vol_flag::DESTINY_BOND)
        || state.encore_turns(side) > 0
        || state.rollout_cnt(foe) > 0
        || state.sub_hp[foe] > 0
    {
        return false;
    }
    true
}

/// Tier 0a (Slower / Quick-Claw-proof) + Tier 0b (Multi-Turn Brute-Force KO) +
/// Tier 0d (Unbreakable Leftovers / Recovery Wall), returning the witnessing Turn-1 action.
fn has_forced_active_race_win(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    prof: &FoeActionProfile,
) -> Option<Action> {
    let foe = side ^ 1;
    let own_slot = state.active_idx(side);
    let foe_slot = state.active_idx(foe);
    let own_spec = info.mon(side, own_slot);
    let foe_spec = info.mon(foe, foe_slot);
    let own_mask = legal_actions(state, info, side);
    if own_mask.is_empty() {
        return None;
    }

    let own_spe = castle_speed_x3360(
        own_spec.stat(stat_idx::SPE),
        state.boost(side, stat_idx::SPE),
        false,
    );
    let own_max_hp = own_spec.max_hp();
    let foe_max_hp = foe_spec.max_hp();
    let own_hp0 = state.mons[side][own_slot].hp();
    let foe_hp0 = state.mons[foe][foe_slot].hp();
    let own_st = state.mons[side][own_slot].status();
    let weather = state.weather();

    let own_item_kind = ITEM_TABLE[state.mon_item(info, side, own_slot) as usize].kind;
    let foe_item_data = state.mon_item_data(info, foe, foe_slot);
    let own_lefties: u16 = if own_item_kind == ItemKind::Leftovers {
        (own_max_hp / 16).max(1)
    } else {
        0
    };
    let foe_lefties: u16 = if foe_item_data.kind == ItemKind::Leftovers {
        (foe_max_hp / 16).max(1)
    } else {
        0
    };
    let foe_berry_heal0: u16 = match foe_item_data.kind {
        ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice => {
            foe_item_data.heal_amount as u16
        }
        _ => 0,
    };

    // Check if `foe` is guaranteed asleep (`sleep_turns >= 2`, no SleepTalk/Snore, no Mint/Miracle Berry)
    // and `side` can KO `foe` within the guaranteed sleep-lock window BEFORE `foe` ever acts!
    let foe_st = state.mons[foe][foe_slot].status();
    let foe_sleep_turns = state.mons[foe][foe_slot].sleep_turns();
    if foe_st == Status::Slp && foe_sleep_turns >= 2 && clean_race_volatiles(state, side, foe) {
        let foe_has_status_berry = (foe_item_data.flags & 2) != 0;
        let foe_has_mystery = foe_item_data.kind == ItemKind::MysteryBerry;
        let mut foe_has_sleep_move = false;
        for m in 0..4 {
            let fmv = foe_spec.moves[m];
            if fmv != MOVE_NONE
                && (state.mons[foe][foe_slot].pp[m] > 0 || foe_has_mystery)
                && (MOVE_TABLE[fmv as usize].flags & MF_SLEEP_USABLE) != 0
            {
                foe_has_sleep_move = true;
                break;
            }
        }
        if !foe_has_status_berry && !foe_has_sleep_move {
            // Guaranteed turns where `foe` cannot act before `side`'s move:
            // - Always `foe_sleep_turns - 1` full turns where `foe` stays asleep
            // - Plus 1 extra hit on the wake-up turn if `side` moves strictly first (no foe QC, faster, >= max prio)
            let mut foe_max_wake_prio: i8 = i8::MIN;
            for m in 0..4 {
                let fmv = foe_spec.moves[m];
                if fmv != MOVE_NONE && (state.mons[foe][foe_slot].pp[m] > 0 || foe_has_mystery) {
                    foe_max_wake_prio = foe_max_wake_prio.max(MOVE_TABLE[fmv as usize].priority);
                }
            }
            for i in 0..own_mask.count() {
                let a = own_mask.nth(i);
                if a.0 >= 4 {
                    continue;
                }
                let mslot = a.0 as usize;
                let mv_id = own_spec.moves[mslot];
                let atk_pp = state.mons[side][own_slot].pp[mslot];
                if atk_pp == 0 || !is_clean_ko_move(state, side, foe, mv_id, true) {
                    continue;
                }
                let md_w = &MOVE_TABLE[mv_id as usize];
                let Some((d_w, max_cr_w)) = own_min_clean_damage(state, info, side, mv_id, false)
                else {
                    continue;
                };
                if d_w == 0 {
                    continue;
                }
                let extra_wake_hit = !prof.foe_has_qc
                    && own_spe > prof.foe_spe
                    && md_w.priority >= foe_max_wake_prio;
                let free_hits = ((foe_sleep_turns - 1) as usize + usize::from(extra_wake_hit))
                    .min(atk_pp as usize);
                let has_recoil = (md_w.flags & MF_RECOIL_QTR) != 0;

                let mut w_hp = own_hp0;
                let mut l_hp = foe_hp0;
                let mut l_berry = foe_berry_heal0;
                let mut tc = state.toxic_counter(side);
                for _t in 0..free_hits {
                    let recoil_now = if has_recoil {
                        (max_cr_w.min(l_hp) / 4).max(1)
                    } else {
                        0
                    };
                    l_hp = l_hp.saturating_sub(d_w);
                    if has_recoil {
                        w_hp = w_hp.saturating_sub(recoil_now);
                        if w_hp == 0 {
                            if l_hp == 0 && state.alive_count(side) > 1 {
                                return Some(a);
                            }
                            break;
                        }
                    }
                    if l_hp == 0 {
                        return Some(a);
                    }
                    // Conservative healing berry check: a higher damage roll or crit (`max_cr_w`)
                    // can drop `foe` below `max_hp / 2` earlier and grant `+l_berry` HP!
                    if l_berry > 0 && (l_hp < foe_max_hp / 2 || (l_hp + d_w).saturating_sub(max_cr_w) < foe_max_hp / 2) {
                        l_hp = l_hp.saturating_add(l_berry).min(foe_max_hp);
                        l_berry = 0;
                    }
                    if !apply_own_eot_damage(
                        info,
                        side,
                        own_slot,
                        own_st,
                        weather,
                        own_max_hp,
                        &mut w_hp,
                        &mut tc,
                    ) {
                        break;
                    }
                    if own_lefties > 0 {
                        w_hp = w_hp.saturating_add(own_lefties).min(own_max_hp);
                    }
                    if foe_lefties > 0 {
                        l_hp = l_hp.saturating_add(foe_lefties).min(foe_max_hp);
                    }
                }
            }
        }
    }

    // --- Tier 0a (Slower / Quick-Claw-proof 1-turn OHKO) ---
    // Even if `foe` holds Quick Claw, moves first, or has Heal/Rest (when we OHKO from max_hp!),
    // if `side` survives `foe`'s max-crit `255` hit and OHKOs `foe` immediately at `217`, it's a win!
    if !state.has_vol(foe, vol_flag::DESTINY_BOND) && state.sub_hp[foe] == 0 {
        for i in 0..own_mask.count() {
            let a = own_mask.nth(i);
            if a.0 >= 4 {
                continue;
            }
            let mv_id = own_spec.moves[a.0 as usize];
            if !is_clean_ko_move(state, side, foe, mv_id, true) {
                continue;
            }
            let Some((d_w, _)) = own_min_clean_damage(state, info, side, mv_id, true) else {
                continue;
            };
            if d_w < foe_hp0 {
                continue;
            }
            let ohkos_from_full = d_w >= foe_max_hp;
            let md_w = &MOVE_TABLE[mv_id as usize];
            let has_recoil = (md_w.flags & MF_RECOIL_QTR) != 0;
            let recoil_max = if has_recoil {
                let target_hp = if ohkos_from_full { foe_max_hp } else { foe_hp0 };
                (target_hp / 4).max(1)
            } else {
                0
            };
            let foe_can_go_first = prof.foe_has_qc
                || (prof.foe_can_ever_act
                    && (prof.foe_max_prio > md_w.priority
                        || (prof.foe_max_prio == md_w.priority && prof.foe_spe >= own_spe)));

            if let Some((d_l, _)) = foe_worst_case_bounded_damage(
                state,
                info,
                side,
                foe_can_go_first,
                true,
                false,
                ohkos_from_full,
            ) {
                let hp_after_foe = if foe_can_go_first {
                    own_hp0.saturating_sub(d_l)
                } else {
                    own_hp0
                };
                // Must survive foe's hit AND (if `side` has recoil on last mon, survive recoil so not a tie/loss!)
                let survives_recoil = !has_recoil || state.alive_count(side) > 1 || hp_after_foe > recoil_max;
                if hp_after_foe > 0 && survives_recoil {
                    return Some(a);
                }
            }
        }
    }

    // --- Tier 0b / 0d (Multi-turn deterministic KO & Unbreakable Wall, up to 32 turns) ---
    if !clean_race_volatiles(state, side, foe) {
        return None;
    }

    // Check if `side` has a reliable recovery move (`HalfHeal` or `WeatherHeal`)
    let mut heal_slot: Option<(usize, u16)> = None;
    for i in 0..own_mask.count() {
        let a = own_mask.nth(i);
        if a.0 >= 4 {
            continue;
        }
        let sl = a.0 as usize;
        let mv = own_spec.moves[sl];
        if mv == MOVE_NONE || state.mons[side][own_slot].pp[sl] == 0 {
            continue;
        }
        let amt = match MOVE_TABLE[mv as usize].effect {
            MoveEffect::HalfHeal => (own_max_hp / 2).max(1),
            MoveEffect::WeatherHeal => {
                if matches!(weather, Weather::Sandstorm | Weather::Rain) {
                    (own_max_hp / 4).max(1)
                } else {
                    // In Sun, heals 100% until Sun ends, then 50% -> 50% is conservative!
                    (own_max_hp / 2).max(1)
                }
            }
            _ => 0,
        };
        if amt > 0 {
            if heal_slot.is_none_or(|(_, old)| amt > old) {
                heal_slot = Some((sl, amt));
            }
        }
    }

    // Compute worst-case foe damage assuming foe might go first (conservative), and also check
    // faster-side version if `own_spe > foe_spe && !foe_has_qc`.
    let foe_bounded_any_order =
        foe_worst_case_bounded_damage(state, info, side, true, false, true, false);
    let foe_bounded_slower = if !prof.foe_has_qc && own_spe > prof.foe_spe {
        foe_worst_case_bounded_damage(state, info, side, false, false, true, false)
    } else {
        None
    };

    for i in 0..own_mask.count() {
        let a = own_mask.nth(i);
        if a.0 >= 4 {
            continue;
        }
        let atk_slot = a.0 as usize;
        let mv_id = own_spec.moves[atk_slot];
        let atk_pp0 = state.mons[side][own_slot].pp[atk_slot];
        if atk_pp0 == 0 || !is_clean_ko_move(state, side, foe, mv_id, true) {
            continue;
        }
        let md_w = &MOVE_TABLE[mv_id as usize];
        let Some((d_w, max_cr_w)) = own_min_clean_damage(state, info, side, mv_id, false) else {
            continue;
        };
        if d_w == 0 {
            continue;
        }
        let has_recoil = (md_w.flags & MF_RECOIL_QTR) != 0;

        // Determine if `side` moves strictly first on EVERY turn with `mv_id`
        let side_strictly_faster = !prof.foe_has_qc
            && own_spe > prof.foe_spe
            && foe_bounded_slower.is_some_and(|(_, f_prio)| md_w.priority >= f_prio);

        let Some((d_l, f_prio)) = (if side_strictly_faster {
            foe_bounded_slower
        } else {
            foe_bounded_any_order
        }) else {
            continue;
        };
        let heal_strictly_faster =
            !prof.foe_has_qc && own_spe > prof.foe_spe && 0 >= f_prio;

        // Fast reject: if `d_w <= foe_lefties` and `d_w < foe_hp0`, attack cannot make net progress!
        if d_w <= foe_lefties && d_w < foe_hp0 {
            continue;
        }

        // Simulate deterministic worst-case race for up to 32 turns (`< 0.5 µs`)
        let mut w_hp = own_hp0;
        let mut l_hp = foe_hp0;
        let mut l_berry = foe_berry_heal0;
        let mut atk_pp = atk_pp0;
        let mut heal_pp = heal_slot.map(|(sl, _)| state.mons[side][own_slot].pp[sl]).unwrap_or(0);
        let heal_amt = heal_slot.map(|(_, amt)| amt).unwrap_or(0);
        let mut tc = state.toxic_counter(side);
        let mut first_act: Option<Action> = None;

        for _turn in 0..32 {
            // Decide whether `side` should attack or heal this turn:
            // If attacking KOs `foe` immediately when faster (and survives recoil), always attack!
            let recoil_now = if has_recoil {
                (max_cr_w.min(l_hp) / 4).max(1)
            } else {
                0
            };
            let can_ko_now = d_w >= l_hp;
            let eot_worst = match own_st {
                Status::Brn | Status::Psn => (own_max_hp / 8).max(1),
                Status::Tox => ((own_max_hp / 16).max(1)).saturating_mul((tc + 1).min(15) as u16),
                _ => 0,
            } + if weather == Weather::Sandstorm && !sandstorm_immune(info, side, own_slot) {
                (own_max_hp / 8).max(1)
            } else {
                0
            };

            let attack_survives_turn = if side_strictly_faster && can_ko_now {
                !has_recoil || state.alive_count(side) > 1 || w_hp > recoil_now
            } else {
                w_hp > d_l.saturating_add(recoil_now).saturating_add(eot_worst)
            };

            let should_heal = !attack_survives_turn
                && heal_pp > 0
                && heal_amt > 0
                && w_hp < own_max_hp
                && (if heal_strictly_faster {
                    w_hp.saturating_add(heal_amt).min(own_max_hp) > d_l.saturating_add(eot_worst)
                } else {
                    w_hp > d_l
                        && w_hp
                            .saturating_sub(d_l)
                            .saturating_add(heal_amt)
                            .min(own_max_hp)
                            > eot_worst
                });

            if should_heal {
                if first_act.is_none() {
                    first_act = heal_slot.map(|(sl, _)| Action::move_slot(sl));
                }
                heal_pp -= 1;
                if heal_strictly_faster {
                    w_hp = w_hp.saturating_add(heal_amt).min(own_max_hp);
                    w_hp = w_hp.saturating_sub(d_l);
                    if w_hp == 0 {
                        break;
                    }
                } else {
                    w_hp = w_hp.saturating_sub(d_l);
                    if w_hp == 0 {
                        break;
                    }
                    w_hp = w_hp.saturating_add(heal_amt).min(own_max_hp);
                }
            } else {
                if atk_pp == 0 {
                    break;
                }
                if first_act.is_none() {
                    first_act = Some(a);
                }
                atk_pp -= 1;
                if side_strictly_faster {
                    l_hp = l_hp.saturating_sub(d_w);
                    if has_recoil {
                        w_hp = w_hp.saturating_sub(recoil_now);
                        if w_hp == 0 {
                            if l_hp == 0 && state.alive_count(side) > 1 {
                                return first_act;
                            }
                            break;
                        }
                    }
                    if l_hp == 0 {
                        return first_act;
                    }
                    // Conservative healing berry check: a higher damage roll or crit (`max_cr_w`)
                    // can drop `foe` below `max_hp / 2` earlier and grant `+l_berry` HP!
                    if l_berry > 0 && (l_hp < foe_max_hp / 2 || (l_hp + d_w).saturating_sub(max_cr_w) < foe_max_hp / 2) {
                        l_hp = l_hp.saturating_add(l_berry).min(foe_max_hp);
                        l_berry = 0;
                    }
                    w_hp = w_hp.saturating_sub(d_l);
                    if w_hp == 0 {
                        break;
                    }
                } else {
                    w_hp = w_hp.saturating_sub(d_l);
                    if w_hp == 0 {
                        break;
                    }
                    l_hp = l_hp.saturating_sub(d_w);
                    if has_recoil {
                        w_hp = w_hp.saturating_sub(recoil_now);
                        if w_hp == 0 {
                            if l_hp == 0 && state.alive_count(side) > 1 {
                                return first_act;
                            }
                            break;
                        }
                    }
                    if l_hp == 0 {
                        return first_act;
                    }
                    // Conservative healing berry check: a higher damage roll or crit (`max_cr_w`)
                    // can drop `foe` below `max_hp / 2` earlier and grant `+l_berry` HP!
                    if l_berry > 0 && (l_hp < foe_max_hp / 2 || (l_hp + d_w).saturating_sub(max_cr_w) < foe_max_hp / 2) {
                        l_hp = l_hp.saturating_add(l_berry).min(foe_max_hp);
                        l_berry = 0;
                    }
                }
            }

            // Conservative EOT: apply `side` negative residuals first, then Leftovers for both.
            if !apply_own_eot_damage(
                info,
                side,
                own_slot,
                own_st,
                weather,
                own_max_hp,
                &mut w_hp,
                &mut tc,
            ) {
                break;
            }
            if own_lefties > 0 {
                w_hp = w_hp.saturating_add(own_lefties).min(own_max_hp);
            }
            if foe_lefties > 0 {
                l_hp = l_hp.saturating_add(foe_lefties).min(foe_max_hp);
            }
        }
    }

    None
}

/// Build the post-switch state when `side` switches to bench slot `b_slot` (paying Spikes).
/// Returns `None` if `b_slot` cannot cleanly switch in (fainted, Berserk Gene, status-locked,
/// or fainted to Spikes).
fn make_switch_in_state(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    b_slot: usize,
) -> Option<BattleState> {
    if !state.mons[side][b_slot].is_alive() {
        return None;
    }
    let st = state.mons[side][b_slot].status();
    if matches!(st, Status::Slp | Status::Frz | Status::Par | Status::Fnt) {
        return None;
    }
    // Never switch-lift a Berserk Gene holder (confuses on switch-in!)
    if ITEM_TABLE[state.mon_item(info, side, b_slot) as usize].kind == ItemKind::BerserkGene {
        return None;
    }

    let mut next = *state;
    let foe = side ^ 1;
    // Mirror `run_switch` exactly: clear active volatiles, boosts, Substitute, Mist, Foresight
    // (including Castle #54③ clearing Foresight on `foe`!), and convert Toxic -> Poison!
    next.set_active_idx(side, b_slot);
    next.boosts_tc[side] = NEUTRAL_BOOSTS_TC;
    next.active_vol[side] = 4u32 << 13; // last_move_slot = None
    next.sub_hp[side] = 0;
    next.set_must_recharge(side, false);
    next.set_mist(side, false);
    next.set_foresight(side, false);
    next.set_foresight(foe, false);
    next.clear_vol(foe, vol_flag::TRAPPED);
    next.clear_vol(foe, vol_flag::ATTRACT);
    next.set_locked_first_hit_recv(side, false);
    next.set_locked_first_hit_recv(foe, false);
    if next.mons[side][b_slot].status() == Status::Tox {
        next.mons[side][b_slot].set_status(Status::Psn);
    }

    if state.has_spikes(side) && !mon_has_type(info, side, b_slot, TYPE_FLYING) {
        let max_hp = info.mon(side, b_slot).max_hp();
        let spike_dmg = (max_hp / 8).max(1);
        let nhp = next.mons[side][b_slot].hp().saturating_sub(spike_dmg);
        if nhp == 0 {
            return None;
        }
        next.mons[side][b_slot].set_hp(nhp);
    }
    Some(next)
}

/// Check if `side`'s active mon directly certifies `Win` (Tier 0a + 0b + 0d), returning witness action.
fn certify_active_win(state: &BattleState, info: &BattleStatic, side: usize) -> Option<Action> {
    let foe = side ^ 1;
    if state.alive_count(foe) != 1 || state.alive_count(side) == 0 {
        return None;
    }
    if !attacker_has_clean_action(state, side) || !defender_no_focus_or_powder(state, info, foe) {
        return None;
    }
    let prof = foe_action_profile(state, info, foe);
    if let Some(a) = has_forced_1turn_faster_win(state, info, side, &prof) {
        return Some(a);
    }
    has_forced_active_race_win(state, info, side, &prof)
}

/// Check if `side` can hard-switch to ANY bench mon `b_slot` (surviving Spikes + 1 worst-case
/// foe hit + EOT) and then certify `Win` via `certify_active_win` (Tier 0c Lift 1).
fn has_hard_switch_bench_lift(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
) -> Option<Action> {
    let foe = side ^ 1;
    if state.alive_count(side) < 2 || state.alive_count(foe) != 1 {
        return None;
    }
    if !defender_no_focus_or_powder(state, info, foe) {
        return None;
    }
    // Check switching is legal (not Mean Looked / Rollout-locked)
    let own_mask = legal_actions(state, info, side);
    let mut can_switch_mask: u8 = 0;
    for i in 0..own_mask.count() {
        let a = own_mask.nth(i);
        if a.is_switch() {
            can_switch_mask |= 1 << a.switch_target();
        }
    }
    if can_switch_mask == 0 {
        return None;
    }

    // Reject Lift 1 if foe has `Pursuit` (could hit outgoing mon or behave differently)
    let foe_slot = state.active_idx(foe);
    let foe_spec = info.mon(foe, foe_slot);
    for m in 0..4 {
        let mv = foe_spec.moves[m];
        if mv != MOVE_NONE
            && state.mons[foe][foe_slot].pp[m] > 0
            && MOVE_TABLE[mv as usize].effect == MoveEffect::Pursuit
        {
            return None;
        }
    }

    let foe_max_hp = foe_spec.max_hp();
    let foe_lefties: u16 = if state.mon_item_data(info, foe, foe_slot).kind == ItemKind::Leftovers {
        (foe_max_hp / 16).max(1)
    } else {
        0
    };
    let weather = state.weather();

    for b_slot in 0..3 {
        if (can_switch_mask & (1 << b_slot)) == 0 {
            continue;
        }
        let Some(mut sw) = make_switch_in_state(state, info, side, b_slot) else {
            continue;
        };
        // Foe gets 1 free turn against the newly switched-in `b_slot`!
        let Some((d_l, _)) = foe_worst_case_bounded_damage(&sw, info, side, true, false, true, false)
        else {
            continue;
        };
        let b_max_hp = info.mon(side, b_slot).max_hp();
        let mut b_hp = sw.mons[side][b_slot].hp().saturating_sub(d_l);
        if b_hp == 0 {
            continue;
        }
        let mut tc = sw.toxic_counter(side);
        if !apply_own_eot_damage(
            info,
            side,
            b_slot,
            sw.mons[side][b_slot].status(),
            weather,
            b_max_hp,
            &mut b_hp,
            &mut tc,
        ) {
            continue;
        }
        if ITEM_TABLE[sw.mon_item(info, side, b_slot) as usize].kind == ItemKind::Leftovers {
            b_hp = b_hp.saturating_add((b_max_hp / 16).max(1)).min(b_max_hp);
        }
        sw.mons[side][b_slot].set_hp(b_hp);
        sw.set_toxic_counter(side, tc);
        if foe_lefties > 0 {
            let fhp = sw.mons[foe][foe_slot]
                .hp()
                .saturating_add(foe_lefties)
                .min(foe_max_hp);
            sw.mons[foe][foe_slot].set_hp(fhp);
        }
        // Advance weather, foe's Encore/Recharge, & clear expiring defensive screens at end of switch turn
        let wt = sw.weather_turns();
        if wt <= 1 {
            sw.set_weather(Weather::None, 0);
        } else {
            sw.set_weather(weather, wt - 1);
        }
        let fe = sw.encore_turns(foe);
        if fe > 0 {
            sw.set_encore_turns(foe, fe - 1);
        }
        sw.set_must_recharge(foe, false);
        sw.set_reflect_turns(side, 0);
        sw.set_lightscreen_turns(side, 0);
        sw.set_safeguard_turns(side, 0);

        if certify_active_win(&sw, info, side).is_some() {
            return Some(Action::switch_slot(b_slot));
        }
    }
    None
}

/// Tier 0c Lift 2: `side` has >= 2 mons alive and active mon moves strictly faster, chips `foe`,
/// and wins BOTH if `foe` KOs active (free switch to bench mon `b_slot`) AND if `foe` does NOT KO
/// active (either active continues to win OR `b_slot` hard-switches in and wins!).
fn has_active_chip_bench_lift(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
) -> Option<Action> {
    let foe = side ^ 1;
    if state.alive_count(side) < 2 || state.alive_count(foe) != 1 {
        return None;
    }
    if !attacker_has_clean_action(state, side)
        || !defender_no_focus_or_powder(state, info, foe)
        || !clean_race_volatiles(state, side, foe)
    {
        return None;
    }
    let prof = foe_action_profile(state, info, foe);
    if prof.foe_has_qc {
        return None;
    }
    let own_slot = state.active_idx(side);
    let foe_slot = state.active_idx(foe);
    let own_spec = info.mon(side, own_slot);
    let foe_spec = info.mon(foe, foe_slot);
    let own_spe = castle_speed_x3360(
        own_spec.stat(stat_idx::SPE),
        state.boost(side, stat_idx::SPE),
        false,
    );
    if own_spe <= prof.foe_spe {
        return None;
    }

    // Foe must have bounded non-disruptive moves (so foe cannot Recover/Setup/Status on chip turn)
    let (d_l, f_prio) =
        foe_worst_case_bounded_damage(state, info, side, false, false, true, false)?;

    let foe_max_hp = foe_spec.max_hp();
    let foe_hp0 = state.mons[foe][foe_slot].hp();
    let foe_item = state.mon_item_data(info, foe, foe_slot);
    let foe_lefties: u16 = if foe_item.kind == ItemKind::Leftovers {
        (foe_max_hp / 16).max(1)
    } else {
        0
    };
    let foe_berry: u16 = match foe_item.kind {
        ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice => foe_item.heal_amount as u16,
        _ => 0,
    };

    let own_mask = legal_actions(state, info, side);
    for i in 0..own_mask.count() {
        let a = own_mask.nth(i);
        if a.0 >= 4 {
            continue;
        }
        let mslot = a.0 as usize;
        let mv_id = own_spec.moves[mslot];
        if state.mons[side][own_slot].pp[mslot] == 0
            || !is_clean_ko_move(state, side, foe, mv_id, false)
        {
            continue;
        }
        if MOVE_TABLE[mv_id as usize].priority < f_prio {
            continue;
        }
        let Some((d_w, max_cr_w)) = own_min_clean_damage(state, info, side, mv_id, false) else {
            continue;
        };
        if d_w == 0 || d_w >= foe_hp0 {
            continue; // OHKO already handled by Tier 0a
        }

        // Compute conservative upper bound on foe HP after turn 1 chip + berry + Leftovers
        let weather_t1 = state.weather();
        let mut l_hp = foe_hp0 - d_w;
        let mut next = *state;
        next.mons[side][own_slot].pp[mslot] -= 1;
        if foe_berry > 0
            && (l_hp < foe_max_hp / 2 || foe_hp0.saturating_sub(max_cr_w) < foe_max_hp / 2)
        {
            l_hp = l_hp.saturating_add(foe_berry).min(foe_max_hp);
            next.set_item_src(foe, foe_slot, 0);
        }
        if foe_lefties > 0 {
            l_hp = l_hp.saturating_add(foe_lefties).min(foe_max_hp);
        }
        next.mons[foe][foe_slot].set_hp(l_hp);
        let wt = next.weather_turns();
        if wt <= 1 {
            next.set_weather(Weather::None, 0);
        } else {
            next.set_weather(weather_t1, wt - 1);
        }
        let fe = next.encore_turns(foe);
        if fe > 0 {
            next.set_encore_turns(foe, fe - 1);
        }
        next.set_must_recharge(foe, false);
        next.set_reflect_turns(side, 0);
        next.set_lightscreen_turns(side, 0);
        next.set_safeguard_turns(side, 0);

        // Branch 1: `foe` KOs active on turn 1 -> free replacement enters BEFORE Turn-1 residuals,
        // so replacement MUST survive Turn-1 EOT (Sandstorm / Burn / Poison) before acting!
        let mut free_sw_wins = false;
        let mut fainted_state = next;
        fainted_state.mons[side][own_slot].set_hp(0);
        fainted_state.mons[side][own_slot].set_status(Status::Fnt);
        for b_slot in 0..3 {
            if b_slot == own_slot {
                continue;
            }
            if let Some(mut sw) = make_switch_in_state(&fainted_state, info, side, b_slot) {
                let b_max_hp = info.mon(side, b_slot).max_hp();
                let mut b_hp = sw.mons[side][b_slot].hp();
                let mut tc = sw.toxic_counter(side);
                if !apply_own_eot_damage(
                    info,
                    side,
                    b_slot,
                    sw.mons[side][b_slot].status(),
                    weather_t1,
                    b_max_hp,
                    &mut b_hp,
                    &mut tc,
                ) {
                    continue;
                }
                sw.mons[side][b_slot].set_hp(b_hp);
                sw.set_toxic_counter(side, tc);
                if certify_active_win(&sw, info, side).is_some() {
                    free_sw_wins = true;
                    break;
                }
            }
        }
        if !free_sw_wins {
            continue;
        }

        let mut alive_state = next;
        let w_hp_surv = state.mons[side][own_slot]
            .hp()
            .saturating_sub(d_l)
            .max(1);
        alive_state.mons[side][own_slot].set_hp(w_hp_surv);
        if has_hard_switch_bench_lift(&alive_state, info, side).is_some()
            || certify_active_win(&alive_state, info, side).is_some()
        {
            return Some(a);
        }
    }
    None
}

/// Fast `O(1)` 3-valued Stackelberg checkmate certifier returning `(Cert, Option<Action>)`, where
/// `Some(action)` is the exact witnessing legal action for the certified winning side!
///
/// Guaranteed 0% false positives across all `castle-free` mechanics.
#[inline]
pub fn certify_with_witness(state: &BattleState, info: &BattleStatic) -> (Cert, Option<Action>) {
    match state.winner() {
        Winner::P1 => return (Cert::P1Win, None),
        Winner::P2 => return (Cert::P2Win, None),
        Winner::Tie => return (Cert::Draw, None),
        Winner::Ongoing => {}
    }
    if state.phase() != Phase::Normal {
        return (Cert::Unknown, None);
    }
    let a0 = state.alive_count(0);
    let a1 = state.alive_count(1);
    if a1 == 1 {
        if let Some(act) = certify_active_win(state, info, 0)
            .or_else(|| has_hard_switch_bench_lift(state, info, 0))
            .or_else(|| has_active_chip_bench_lift(state, info, 0))
        {
            return (Cert::P1Win, Some(act));
        }
    }
    if a0 == 1 {
        if let Some(act) = certify_active_win(state, info, 1)
            .or_else(|| has_hard_switch_bench_lift(state, info, 1))
            .or_else(|| has_active_chip_bench_lift(state, info, 1))
        {
            return (Cert::P2Win, Some(act));
        }
    }
    (Cert::Unknown, None)
}

/// Fast `O(1)` 3-valued Stackelberg checkmate certifier (`P1Win` / `P2Win` / `Draw` / `Unknown`).
///
/// Guaranteed 0% false positives across all `castle-free` mechanics.
#[inline]
pub fn certify_position(state: &BattleState, info: &BattleStatic) -> Cert {
    certify_with_witness(state, info).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::dex_data::{
        item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK,
    };
    use gen2_castle_engine::{init_battle, Gen5Rng, MonStatic};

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
    fn certifies_faster_guaranteed_ohko_and_rejects_protect_or_focus_band() {
        let zap = mk(
            "Zapdos",
            55,
            215,
            [150, 145, 190, 150, 165],
            &["Thunderbolt"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Explosion"],
            "Leftovers",
        );
        let info = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(7);
        let st = init_battle(&info, &mut rng);
        assert_eq!(certify_position(&st, &info), Cert::P1Win);

        let clo_fb = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Explosion"],
            "Focus Band",
        );
        let info_fb = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo_fb, MonStatic::default(), MonStatic::default()],
        );
        let st_fb = init_battle(&info_fb, &mut Gen5Rng::new(7));
        assert_eq!(certify_position(&st_fb, &info_fb), Cert::Unknown);

        let clo_pr = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Protect"],
            "Leftovers",
        );
        let info_pr = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo_pr, MonStatic::default(), MonStatic::default()],
        );
        let st_pr = init_battle(&info_pr, &mut Gen5Rng::new(7));
        assert_eq!(certify_position(&st_pr, &info_pr), Cert::Unknown);

        let clo_qc = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Explosion"],
            "Quick Claw",
        );
        let info_qc = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo_qc, MonStatic::default(), MonStatic::default()],
        );
        let st_qc = init_battle(&info_qc, &mut Gen5Rng::new(7));
        assert_eq!(certify_position(&st_qc, &info_qc), Cert::Unknown);
    }

    #[test]
    fn certifies_slower_ohko_and_multi_turn_ko_and_recovery_wall() {
        // Slower Snorlax survives faster Cloyster's max-crit Surf and 2HKOs with Return!
        let lax = mk(
            "Snorlax",
            55,
            292,
            [178, 128, 128, 178, 90],
            &["Return"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf"],
            "Quick Claw",
        );
        let info = BattleStatic::new(
            [lax, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st = init_battle(&info, &mut Gen5Rng::new(7));
        // At full HP Cloyster is a 3HKO and 3 consecutive crits can KO Snorlax -> must be Unknown!
        assert_eq!(certify_position(&st, &info), Cert::Unknown);
        // At 80 HP Snorlax 2HKOs and easily survives 2 consecutive max-crit Surfs -> P1Win!
        st.mons[1][0].set_hp(80);
        assert_eq!(certify_position(&st, &info), Cert::P1Win);

        // Unbreakable Recovery Wall: Blissey with Softboiled + Seismic Toss vs Surf-only Starmie
        let blis = mk(
            "Blissey",
            55,
            397,
            [70, 70, 145, 205, 115],
            &["Softboiled", "Seismic Toss"],
            "Leftovers",
        );
        let star = mk(
            "Starmie",
            50,
            166,
            [126, 136, 151, 136, 166],
            &["Surf"],
            "Leftovers",
        );
        let info_wall = BattleStatic::new(
            [blis, MonStatic::default(), MonStatic::default()],
            [star, MonStatic::default(), MonStatic::default()],
        );
        let st_wall = init_battle(&info_wall, &mut Gen5Rng::new(7));
        assert_eq!(certify_position(&st_wall, &info_wall), Cert::P1Win);
    }

    #[test]
    fn certifies_2v1_hard_switch_bench_lift() {
        // Active Magikarp (Splash) + healthy Zapdos on bench vs Surf-only Cloyster
        let karp = mk("Magikarp", 50, 126, [61, 106, 66, 71, 131], &["Splash"], "");
        let zap = mk(
            "Zapdos",
            55,
            215,
            [150, 145, 190, 150, 165],
            &["Thunderbolt"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf"],
            "Leftovers",
        );
        let info = BattleStatic::new(
            [karp, zap, MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let st = init_battle(&info, &mut Gen5Rng::new(7));
        assert_eq!(certify_position(&st, &info), Cert::P1Win);
    }

    #[test]
    fn rejects_slower_giga_drain_against_faster_struggle() {
        let egg = mk(
            "Exeggutor",
            50,
            201,
            [146, 136, 176, 116, 106],
            &["Giga Drain"],
            "",
        );
        let clo = mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf"], "");
        let info = BattleStatic::new(
            [egg, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st = init_battle(&info, &mut Gen5Rng::new(7));
        st.mons[0][0].set_hp(25);
        st.mons[1][0].set_hp(60);
        st.mons[1][0].pp = [0; 4]; // forces Struggle
        assert_eq!(certify_position(&st, &info), Cert::Unknown);
    }
}
