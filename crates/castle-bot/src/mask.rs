//! Sound Castle-exact (`64 B`, `castle-free`, `L_TURN = 0`) action masking.
//!
//! Two strict soundness tiers (zero heap allocation, O(1) per decision):
//! 1. **Concrete-world interior/open mask** ([`interior_noop_mask`], [`extract_interior_actions`]):
//!    Assumes the concrete `(&BattleState, &BattleStatic)` particle (moves, items, stats,
//!    sleep counter). Used at all interior search nodes, open-info roots, and per-world
//!    opponent root responses.
//! 2. **Public blind root mask** ([`extract_public_root_actions`]):
//!    Intersects strictly public / own-certain rules across all `K` particles without assuming
//!    unobserved opponent moves or items (safe against OOD opponent sets).
//!
//! Both tiers enforce [`is_certain_self_loss`] (last-mon awake `SelfDestruct`/`Explosion`)
//! even when [`is_wait_exempt`] is active, and guarantee at least one legal action survives.

use gen2_castle_engine::dex_data::{
    ItemKind, MoveEffect, SecKind, ITEM_TABLE, MF_CAN_SLEEP_TALK, MF_FAIL_ENCORE,
    MF_IGNORE_IMMUNITY, MF_KINGS_ROCK, MF_RECOIL_QTR, MF_SLEEP_USABLE, MOVE_NONE, MOVE_TABLE,
    TYPE_FIRE, TYPE_GHOST, TYPE_GRASS, TYPE_GROUND, TYPE_NONE, TYPE_POISON, TYPE_ROCK, TYPE_STEEL,
};
use gen2_castle_engine::state::{stat_idx, vol_flag, Phase, Status, Weather};
use gen2_castle_engine::step::{castle_speed_x3360, type_effectiveness};
use gen2_castle_engine::{Action, BattleState, BattleStatic};

use crate::belief_dag::extract_actions;
use crate::nash::MAX_MAT;

#[inline(always)]
fn is_heal_berry(kind: ItemKind) -> bool {
    matches!(kind, ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice)
}

#[inline(always)]
fn opposite_gender(g0: u8, g1: u8) -> bool {
    (g0 == 1 && g1 == 2) || (g0 == 2 && g1 == 1)
}

/// Castle #41: `Belly Drum` succeeds at `hp >= max_hp / 2` and fails strictly at `hp < max_hp / 2`.
#[inline(always)]
pub const fn belly_drum_hp_too_low(hp: u16, max_hp: u16) -> bool {
    hp < max_hp / 2
}

/// Castle `Rapid Spin` clears own Spikes and Leech Seed even on miss or Ghost immunity.
#[inline(always)]
pub const fn castle_rapid_spin_has_utility(st: &BattleState, side: usize) -> bool {
    st.has_spikes(side) || st.has_vol(side, vol_flag::LEECH_SEED)
}

/// Conservative wait-exempt guard: returns `true` if passing/stalling a turn can have real
/// strategic value (EOT residual damage on foe, Encore lock preserving Sub/boosts/trap,
/// `Destiny Bond`, `Perish == 1`, or `Leftovers` while hurt vs sleeping/frozen/Counter/MirrorCoat).
#[inline]
pub fn is_wait_exempt(st: &BattleState, info: &BattleStatic, side: usize) -> bool {
    let own = side & 1;
    let opp = own ^ 1;
    let act_s = st.active_idx(own);
    let act_o = st.active_idx(opp);
    let me = st.mons[own][act_s];
    let foe = st.mons[opp][act_o];
    let foe_alive = foe.is_alive();

    if st.encore_turns(own) > 0
        && (st.sub_hp[own] > 0
            || (0..5).any(|k| st.boost(own, k) > 0)
            || (foe_alive && st.has_vol(opp, vol_flag::TRAPPED)))
    {
        return true;
    }
    if foe_alive {
        if st.has_vol(opp, vol_flag::DESTINY_BOND) || st.perish_turns(opp) == 1 {
            return true;
        }
        let fst = foe.status();
        if matches!(fst, Status::Psn | Status::Tox | Status::Brn) {
            return true;
        }
        if st.has_vol(opp, vol_flag::CURSE)
            || st.has_vol(opp, vol_flag::LEECH_SEED)
            || st.has_vol(opp, vol_flag::TRAPPED)
            || (st.has_vol(opp, vol_flag::NIGHTMARE)
                && (fst == Status::Slp || st.has_vol(opp, vol_flag::MIRACLE_NIGHTMARE)))
        {
            return true;
        }
        if st.weather() == Weather::Sandstorm {
            let sp = info.mon(opp, act_o).species_data();
            let immune = matches!(sp.type1, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
                || matches!(sp.type2, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL);
            if !immune {
                return true;
            }
        }
    }
    if me.is_alive()
        && me.hp() < info.mon(own, act_s).max_hp()
        && ITEM_TABLE[st.mon_item(info, own, act_s) as usize].kind == ItemKind::Leftovers
        && foe_alive
    {
        if matches!(foe.status(), Status::Slp | Status::Frz) {
            return true;
        }
        let fspec = info.mon(opp, act_o);
        for mi in 0..4 {
            let mid = fspec.moves[mi];
            if mid != MOVE_NONE && foe.pp[mi] > 0 {
                if matches!(
                    MOVE_TABLE[mid as usize].effect,
                    MoveEffect::Counter | MoveEffect::MirrorCoat
                ) {
                    return true;
                }
            }
        }
    }
    false
}

/// Strictly public wait-exempt guard (used at blind roots so hidden opponent moves are never read):
/// treats any hurt `Leftovers` active mon as potentially facing `Counter`/`MirrorCoat` if the
/// active foe is alive, in addition to all public residual / `Encore` / `DestinyBond` / `Perish=1` guards.
#[inline]
fn is_public_wait_exempt(st: &BattleState, info: &BattleStatic, side: usize) -> bool {
    let own = side & 1;
    let opp = own ^ 1;
    let act_s = st.active_idx(own);
    let act_o = st.active_idx(opp);
    let me = st.mons[own][act_s];
    let foe = st.mons[opp][act_o];
    if is_wait_exempt(st, info, own) {
        return true;
    }
    // In blind play, an unobserved opponent could hold Counter/MirrorCoat; if we are hurt with
    // Leftovers, waiting may be safer than attacking into an unrevealed retaliation move.
    me.is_alive()
        && foe.is_alive()
        && me.hp() < info.mon(own, act_s).max_hp()
        && ITEM_TABLE[st.mon_item(info, own, act_s) as usize].kind == ItemKind::Leftovers
}

/// Returns `true` if `opp` has a move/item capable of interrupting `own`'s move before it commits
/// (faster/QuickClaw sleep, flinch/King's Rock, or Encore redirect).
fn foe_can_interrupt_self_ko(st: &BattleState, info: &BattleStatic, own: usize) -> bool {
    let opp = own ^ 1;
    let act_s = st.active_idx(own);
    let act_o = st.active_idx(opp);
    let me = st.mons[own][act_s];
    let foe = st.mons[opp][act_o];
    if !foe.is_alive() {
        return false;
    }
    let mspec = info.mon(own, act_s);
    let fspec = info.mon(opp, act_o);
    let me_spe = castle_speed_x3360(
        mspec.stat(stat_idx::SPE),
        st.boost(own, stat_idx::SPE),
        me.status() == Status::Par,
    );
    let foe_spe = castle_speed_x3360(
        fspec.stat(stat_idx::SPE),
        st.boost(opp, stat_idx::SPE),
        foe.status() == Status::Par,
    );
    let foe_item = ITEM_TABLE[st.mon_item(info, opp, act_o) as usize].kind;
    let foe_qc = foe_item == ItemKind::QuickClaw;
    let foe_kr = foe_item == ItemKind::KingsRock;
    let foe_may_move_first_p0 = foe_qc || foe_spe >= me_spe;

    let foe_has_st = (0..4).any(|mi| {
        let mid = fspec.moves[mi];
        mid != MOVE_NONE && foe.pp[mi] > 0 && MOVE_TABLE[mid as usize].effect == MoveEffect::SleepTalk
    });

    let own_can_be_slept = me.status() == Status::None
        && st.sub_hp[own] == 0
        && st.safeguard_turns(own) == 0
        && !(0..3).any(|sl| sl != act_s && st.mons[own][sl].is_alive() && st.mons[own][sl].status() == Status::Slp);
    let own_encorable = st.encore_turns(own) == 0
        && (st.last_move_slot(own) as usize) < mspec.num_moves()
        && {
            let lm = st.last_move_slot(own) as usize;
            let lmid = mspec.moves[lm];
            let lmd = &MOVE_TABLE[lmid as usize];
            me.pp[lm] > 0
                && (lmd.flags & MF_FAIL_ENCORE) == 0
                && !matches!(lmd.effect, MoveEffect::Encore | MoveEffect::Phaze | MoveEffect::SleepTalk)
        };

    for mi in 0..4 {
        let mid = fspec.moves[mi];
        if mid == MOVE_NONE {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];
        let usable = foe.pp[mi] > 0 || (foe_has_st && (md.flags & MF_CAN_SLEEP_TALK) != 0);
        if !usable {
            continue;
        }
        let preempts = foe_may_move_first_p0 || md.priority > 0;
        if !preempts {
            continue;
        }
        if own_can_be_slept && md.effect == MoveEffect::StatusMove && md.effect_param == Status::Slp as u8 {
            return true;
        }
        if own_encorable && md.effect == MoveEffect::Encore {
            return true;
        }
        if md.category != 0
            && ((md.sec_kind == SecKind::Flinch && md.sec_chance_256 > 0)
                || (foe_kr && (md.flags & MF_KINGS_ROCK) != 0))
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `act` is a guaranteed self-KO loss in Castle (`SelfDestruct`/`Explosion`
/// with the last living mon, while nothing can prevent or redirect its execution).
///
/// In Gen 2 Castle (`step.rs`), `SelfDestruct`/`Explosion` sets `self_ko_side` before Protect/miss
/// checks, so even if both sides faint on the last mon, the exploder unconditionally loses.
#[inline]
pub fn is_certain_self_loss(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
    act: Action,
    concrete_sleep: bool,
) -> bool {
    let own = side & 1;
    if st.phase() != Phase::Normal || st.alive_count(own) != 1 || act.0 >= 4 {
        return false;
    }
    let act_s = st.active_idx(own);
    let me = st.mons[own][act_s];
    if !me.is_alive() {
        return false;
    }
    let mid = info.mon(own, act_s).moves[act.0 as usize];
    if mid == MOVE_NONE || MOVE_TABLE[mid as usize].effect != MoveEffect::SelfDestruct {
        return false;
    }
    match me.status() {
        Status::Frz | Status::Par => return false,
        Status::Slp => {
            if !(concrete_sleep && me.sleep_turns() <= 1) {
                return false;
            }
        }
        _ => {}
    }
    if st.confusion_turns(own) > 0 || st.has_vol(own, vol_flag::ATTRACT) {
        return false;
    }
    if foe_can_interrupt_self_ko(st, info, own) {
        return false;
    }
    true
}

/// Returns `true` if `act` is a provably ineffective / dominated move in a concrete world
/// (`!wait_exempt` already verified by caller, except `is_certain_self_loss` which always applies).
#[inline]
fn is_concrete_noop(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
    act: Action,
    ctx: &ConcreteMaskCtx,
) -> bool {
    if act.0 >= 4 {
        return false;
    }
    let own = side & 1;
    let opp = own ^ 1;
    let mid = ctx.mspec_moves[act.0 as usize];
    if mid == MOVE_NONE {
        return false;
    }
    let md = &MOVE_TABLE[mid as usize];

    if is_certain_self_loss(st, info, own, act, true) {
        return true;
    }
    if ctx.wait_exempt {
        return false;
    }

    let me = ctx.me;
    let foe = ctx.foe;
    let max_hp = ctx.max_hp;
    let move_faster_dmg = ctx.faster_base && !ctx.foe_has_prio_dmg_above(md.priority);
    let move_faster_any = ctx.faster_base && !ctx.foe_has_prio_any_above(md.priority);

    match md.effect {
        MoveEffect::Splash => return true,
        MoveEffect::SleepTalk | MoveEffect::Snore => {
            if md.effect == MoveEffect::SleepTalk && st.encore_turns(own) > 0 {
                return true;
            }
            // Failed Sleep Talk still clears `last_move_slot` (blocking Encore/Spite).
            if md.effect == MoveEffect::SleepTalk && ctx.foe_has_encore_or_spite {
                return false;
            }
            if me.status() == Status::Slp {
                // On the concrete wake turn (`sleep_turns <= 1`), `step.rs` wakes the mon before
                // executing SleepTalk/Snore; foe cannot re-sleep us while we are still asleep.
                if me.sleep_turns() <= 1 {
                    return true;
                }
            } else {
                // Awake: only works if foe moves first and puts us to sleep this turn.
                if ctx.own_other_asleep
                    || !ctx.foe_has_sleep_mv
                    || st.sub_hp[own] > 0
                    || me.status() != Status::None
                    || st.safeguard_turns(own) > 0
                    || move_faster_any
                {
                    return true;
                }
            }
        }
        MoveEffect::Reflect => {
            if st.reflect_turns(own) > 0 {
                return true;
            }
        }
        MoveEffect::LightScreen => {
            if st.lightscreen_turns(own) > 0 {
                return true;
            }
        }
        MoveEffect::Safeguard => {
            if st.safeguard_turns(own) > 0 {
                return true;
            }
        }
        MoveEffect::Mist => {
            if st.has_mist(own) {
                return true;
            }
        }
        MoveEffect::FocusEnergy => {
            if st.has_vol(own, vol_flag::FOCUS_ENERGY) {
                return true;
            }
        }
        MoveEffect::Spikes => {
            if st.has_spikes(opp) && (move_faster_any || !ctx.foe_has_rapid_spin) {
                return true;
            }
        }
        MoveEffect::Phaze => {
            if ctx.opp_alive <= 1 {
                return true;
            }
        }
        MoveEffect::BatonPass => {
            if ctx.own_alive <= 1 {
                return true;
            }
        }
        MoveEffect::PerishSong => {
            if ctx.own_alive <= 1
                || (st.perish_turns(own) > 0 && st.perish_turns(opp) > 0 && !ctx.foe_can_switch)
            {
                return true;
            }
        }
        MoveEffect::DestinyBond => {
            if ctx.own_alive <= 1 {
                return true;
            }
        }
        MoveEffect::Substitute => {
            let cost = (max_hp / 4).max(1);
            let no_hp = me.hp() <= cost
                && (move_faster_any || (!ctx.me_has_heal_berry && !ctx.foe_has_hp_raise));
            let already_up = st.sub_hp[own] > 0 && move_faster_dmg;
            if no_hp || already_up {
                return true;
            }
        }
        MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest => {
            if me.hp() >= max_hp && move_faster_dmg {
                return true;
            }
        }
        MoveEffect::BellyDrum => {
            let hp_low = belly_drum_hp_too_low(me.hp(), max_hp)
                && (move_faster_any
                    || (!ctx.me_has_heal_berry
                        && !ctx.foe_has_hp_raise
                        && belly_drum_hp_too_low(me.hp() + ctx.me_leftovers_gain, max_hp)));
            let atk_cap = st.boost(own, stat_idx::ATK) >= 6
                && (move_faster_any || !ctx.foe_has_haze_or_debuff);
            if hp_low || atk_cap {
                return true;
            }
        }
        MoveEffect::HealBell => {
            if !ctx.own_any_status
                && !st.has_vol(own, vol_flag::NIGHTMARE | vol_flag::MIRACLE_NIGHTMARE)
                && (move_faster_any || !ctx.foe_has_status_mv)
            {
                return true;
            }
        }
        MoveEffect::Haze => {
            if ctx.all_boosts_zero
                && !ctx.foe_bench_has_berserk_gene
                && (move_faster_any || (!ctx.foe_has_boost_mv && !ctx.foe_has_haze_or_debuff))
            {
                return true;
            }
        }
        MoveEffect::PsychUp => {
            if ctx.opp_boosts_zero
                && !ctx.foe_bench_has_berserk_gene
                && (move_faster_any || (!ctx.foe_can_switch && !ctx.foe_has_boost_mv))
            {
                return true;
            }
        }
        MoveEffect::Weather => {
            // In Gen 2 Castle, Rain Dance and Sunny Day refresh duration; Sandstorm fails if active.
            if Weather::from_u8(md.effect_param) == Weather::Sandstorm
                && st.weather() == Weather::Sandstorm
                && (move_faster_any || !ctx.foe_has_weather_mv)
            {
                return true;
            }
        }
        MoveEffect::Curse => {
            if ctx.me_is_ghost {
                if !ctx.foe_can_switch
                    && (st.sub_hp[opp] > 0 || st.has_vol(opp, vol_flag::CURSE))
                {
                    return true;
                }
            } else if st.boost(own, stat_idx::ATK) >= 6
                && st.boost(own, stat_idx::DEF) >= 6
                && st.boost(own, stat_idx::SPE) <= -6
                && (move_faster_any || !ctx.foe_has_haze_or_debuff)
            {
                return true;
            }
        }
        MoveEffect::DefenseCurl => {
            if st.has_vol(own, vol_flag::DEFENSE_CURL)
                && st.boost(own, stat_idx::DEF) >= 6
                && (move_faster_any || !ctx.foe_has_haze_or_debuff)
            {
                return true;
            }
        }
        MoveEffect::Minimize => {
            if st.has_vol(own, vol_flag::MINIMIZE)
                && st.boost(own, stat_idx::EVA) >= 6
                && (move_faster_any || !ctx.foe_has_haze_or_debuff)
            {
                return true;
            }
        }
        MoveEffect::BoostSelf => {
            let st_i = (md.effect_param & 7) as usize;
            let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
            let capped = (delta > 0 && st.boost(own, st_i) >= 6)
                || (delta < 0 && st.boost(own, st_i) <= -6);
            if capped && (move_faster_any || !ctx.foe_has_haze_or_debuff) {
                return true;
            }
        }
        MoveEffect::StatusMove => {
            if st.safeguard_turns(opp) > 0 {
                return true;
            }
            let target_st = Status::from_u8(md.effect_param);
            if target_st == Status::Slp {
                if (ctx.opp_bench_asleep && !ctx.foe_has_heal_bell)
                    || (foe.status() == Status::Slp && move_faster_any)
                {
                    return true;
                }
            }
            if !ctx.foe_can_switch {
                if st.sub_hp[opp] > 0 {
                    return true;
                }
                if foe.status() != Status::None && move_faster_any {
                    return true;
                }
                if (md.flags & MF_IGNORE_IMMUNITY) == 0 && md.move_type != TYPE_NONE {
                    let (_, immune) = type_effectiveness(
                        md.move_type,
                        ctx.fsp_type1,
                        ctx.fsp_type2,
                        st.has_foresight(opp),
                    );
                    if immune {
                        return true;
                    }
                }
                match target_st {
                    Status::Psn | Status::Tox => {
                        if ctx.foe_has_type(TYPE_POISON) || ctx.foe_has_type(TYPE_STEEL) {
                            return true;
                        }
                    }
                    Status::Brn => {
                        if ctx.foe_has_type(TYPE_FIRE) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        MoveEffect::ConfusionMove => {
            if st.safeguard_turns(opp) > 0 {
                return true;
            }
            if !ctx.foe_can_switch
                && (st.sub_hp[opp] > 0 || (st.confusion_turns(opp) > 0 && move_faster_any))
            {
                return true;
            }
        }
        MoveEffect::BoostFoe => {
            if !ctx.foe_can_switch {
                if st.sub_hp[opp] > 0 || st.has_mist(opp) {
                    return true;
                }
                let st_i = (md.effect_param & 7) as usize;
                let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                if delta < 0 && st.boost(opp, st_i) <= -6 && move_faster_any {
                    return true;
                }
            }
        }
        MoveEffect::LeechSeed => {
            if !ctx.foe_can_switch
                && (st.sub_hp[opp] > 0
                    || ctx.foe_has_type(TYPE_GRASS)
                    || st.has_vol(opp, vol_flag::LEECH_SEED))
            {
                return true;
            }
        }
        MoveEffect::Attract => {
            if !ctx.foe_can_switch
                && (!opposite_gender(ctx.me_gender, ctx.foe_gender)
                    || st.has_vol(opp, vol_flag::ATTRACT))
            {
                return true;
            }
        }
        MoveEffect::Nightmare => {
            if !ctx.foe_can_switch
                && (st.sub_hp[opp] > 0
                    || st.has_vol(opp, vol_flag::NIGHTMARE)
                    || (foe.status() != Status::Slp && move_faster_any))
            {
                return true;
            }
        }
        MoveEffect::Foresight => {
            if !ctx.foe_can_switch && st.has_foresight(opp) {
                return true;
            }
        }
        MoveEffect::DreamEater => {
            if !ctx.foe_can_switch
                && (st.sub_hp[opp] > 0 || (foe.status() != Status::Slp && move_faster_any))
            {
                return true;
            }
        }
        MoveEffect::Encore => {
            if !ctx.foe_can_switch
                && move_faster_any
                && (st.encore_turns(opp) > 0 || st.last_move_slot(opp) >= 4)
            {
                return true;
            }
        }
        MoveEffect::Spite => {
            if !ctx.foe_can_switch
                && move_faster_any
                && (st.has_vol(opp, vol_flag::SPITE_CLEARED) || st.last_move_slot(opp) >= 4)
            {
                return true;
            }
        }
        MoveEffect::MeanLook => {
            if !ctx.foe_can_switch && st.has_vol(opp, vol_flag::TRAPPED) {
                return true;
            }
        }
        _ => {}
    }

    // Damaging move type immunity across all targetable living foe mons.
    if md.category != 0
        && (md.flags & MF_IGNORE_IMMUNITY) == 0
        && !matches!(md.effect, MoveEffect::SelfDestruct | MoveEffect::BeatUp)
        && !(md.effect == MoveEffect::RapidSpin && castle_rapid_spin_has_utility(st, own))
    {
        let move_type = info.mon(own, ctx.act_s).move_type(md);
        if move_type != TYPE_NONE {
            let (_, active_immune) = type_effectiveness(
                move_type,
                ctx.fsp_type1,
                ctx.fsp_type2,
                st.has_foresight(opp),
            );
            if active_immune {
                if !ctx.foe_can_switch {
                    return true;
                }
                let mut all_bench_immune = true;
                for sl in 0..3 {
                    if sl != ctx.act_o && st.mons[opp][sl].is_alive() {
                        let bsp = info.mon(opp, sl).species_data();
                        let (_, bi) = type_effectiveness(move_type, bsp.type1, bsp.type2, false);
                        if !bi {
                            all_bench_immune = false;
                            break;
                        }
                    }
                }
                if all_bench_immune {
                    return true;
                }
            }
        }
    }

    false
}

struct ConcreteMaskCtx {
    act_s: usize,
    act_o: usize,
    me: gen2_castle_engine::state::MonDyn,
    foe: gen2_castle_engine::state::MonDyn,
    mspec_moves: [u8; 4],
    max_hp: u16,
    own_alive: u8,
    opp_alive: u8,
    me_gender: u8,
    foe_gender: u8,
    fsp_type1: u8,
    fsp_type2: u8,
    me_is_ghost: bool,
    me_has_heal_berry: bool,
    me_leftovers_gain: u16,
    wait_exempt: bool,
    faster_base: bool,
    foe_can_switch: bool,
    foe_max_prio_dmg: i8,
    foe_max_prio_any: i8,
    foe_has_sleep_mv: bool,
    foe_has_status_mv: bool,
    foe_has_rapid_spin: bool,
    foe_has_heal_bell: bool,
    foe_has_hp_raise: bool,
    foe_has_haze_or_debuff: bool,
    foe_has_boost_mv: bool,
    foe_has_weather_mv: bool,
    foe_has_encore_or_spite: bool,
    foe_bench_has_berserk_gene: bool,
    own_other_asleep: bool,
    own_any_status: bool,
    opp_bench_asleep: bool,
    all_boosts_zero: bool,
    opp_boosts_zero: bool,
}

impl ConcreteMaskCtx {
    fn build(st: &BattleState, info: &BattleStatic, side: usize) -> Option<Self> {
        let own = side & 1;
        let opp = own ^ 1;
        let act_s = st.active_idx(own);
        let act_o = st.active_idx(opp);
        let me = st.mons[own][act_s];
        let foe = st.mons[opp][act_o];
        if !me.is_alive() || !foe.is_alive() {
            return None;
        }
        let mspec = info.mon(own, act_s);
        let fspec = info.mon(opp, act_o);
        let max_hp = mspec.max_hp();
        let own_alive = st.alive_count(own);
        let opp_alive = st.alive_count(opp);

        let me_spe = castle_speed_x3360(
            mspec.stat(stat_idx::SPE),
            st.boost(own, stat_idx::SPE),
            me.status() == Status::Par,
        );
        let foe_spe = castle_speed_x3360(
            fspec.stat(stat_idx::SPE),
            st.boost(opp, stat_idx::SPE),
            foe.status() == Status::Par,
        );
        let foe_qc = ITEM_TABLE[st.mon_item(info, opp, act_o) as usize].kind == ItemKind::QuickClaw;
        let me_item_kind = ITEM_TABLE[st.mon_item(info, own, act_s) as usize].kind;
        let me_has_heal_berry = is_heal_berry(me_item_kind);
        let me_leftovers_gain = if me_item_kind == ItemKind::Leftovers {
            (max_hp / 16).max(1)
        } else {
            0
        };

        let mut foe_max_prio_dmg = i8::MIN;
        let mut foe_max_prio_any = i8::MIN;
        let mut foe_has_sleep_mv = false;
        let mut foe_has_status_mv = false;
        let mut foe_has_rapid_spin = false;
        let mut foe_has_heal_bell = false;
        let mut foe_has_hp_raise = false;
        let mut foe_has_haze_or_debuff = false;
        let mut foe_has_boost_mv = false;
        let mut foe_has_weather_mv = false;
        let mut foe_has_encore_or_spite = false;

        // Sleep Talk can call 0-PP moves with MF_CAN_SLEEP_TALK.
        let foe_has_sleeptalk = (0..4).any(|mi| {
            let mid = fspec.moves[mi];
            mid != MOVE_NONE
                && foe.pp[mi] > 0
                && MOVE_TABLE[mid as usize].effect == MoveEffect::SleepTalk
        });

        for mi in 0..4 {
            let mid = fspec.moves[mi];
            if mid == MOVE_NONE {
                continue;
            }
            let md = &MOVE_TABLE[mid as usize];
            if foe.pp[mi] == 0 && !(foe_has_sleeptalk && (md.flags & MF_CAN_SLEEP_TALK) != 0) {
                continue;
            }
            if md.priority > foe_max_prio_any {
                foe_max_prio_any = md.priority;
            }
            if md.category != 0 && md.priority > foe_max_prio_dmg {
                foe_max_prio_dmg = md.priority;
            }
            if md.sec_chance_256 > 0 {
                match md.sec_kind {
                    SecKind::Status | SecKind::TriAttack => foe_has_status_mv = true,
                    SecKind::DropStat => foe_has_haze_or_debuff = true,
                    SecKind::SelfBoostStat | SecKind::AllStatsUp => foe_has_boost_mv = true,
                    _ => {}
                }
            }
            match md.effect {
                MoveEffect::StatusMove => {
                    foe_has_status_mv = true;
                    if md.effect_param == Status::Slp as u8 {
                        foe_has_sleep_mv = true;
                    }
                }
                MoveEffect::RapidSpin => foe_has_rapid_spin = true,
                MoveEffect::HealBell => foe_has_heal_bell = true,
                MoveEffect::PainSplit | MoveEffect::Present => foe_has_hp_raise = true,
                MoveEffect::Haze | MoveEffect::Phaze | MoveEffect::BoostFoe => {
                    foe_has_haze_or_debuff = true;
                }
                MoveEffect::Encore | MoveEffect::Spite => {
                    foe_has_encore_or_spite = true;
                }
                MoveEffect::BoostSelf
                | MoveEffect::Curse
                | MoveEffect::BellyDrum
                | MoveEffect::DefenseCurl
                | MoveEffect::Minimize
                | MoveEffect::PsychUp
                | MoveEffect::Swagger => {
                    foe_has_boost_mv = true;
                }
                MoveEffect::Weather => foe_has_weather_mv = true,
                _ => {}
            }
        }

        let foe_can_switch = opp_alive >= 2 && !st.has_vol(opp, vol_flag::TRAPPED);
        let mut foe_bench_has_berserk_gene = false;
        if foe_can_switch {
            for sl in 0..3 {
                if sl != act_o
                    && st.mons[opp][sl].is_alive()
                    && ITEM_TABLE[st.mon_item(info, opp, sl) as usize].kind == ItemKind::BerserkGene
                {
                    foe_bench_has_berserk_gene = true;
                    break;
                }
            }
        }

        let mut own_other_asleep = false;
        let mut own_any_status = false;
        let mut opp_bench_asleep = false;
        for sl in 0..3 {
            if st.mons[own][sl].is_alive() {
                let stk = st.mons[own][sl].status();
                if stk != Status::None {
                    own_any_status = true;
                }
                if sl != act_s && stk == Status::Slp {
                    own_other_asleep = true;
                }
            }
            if sl != act_o
                && st.mons[opp][sl].is_alive()
                && st.mons[opp][sl].status() == Status::Slp
            {
                opp_bench_asleep = true;
            }
        }

        let msp = mspec.species_data();
        let fsp = fspec.species_data();
        let opp_boosts_zero = (0..7).all(|k| st.boost(opp, k) == 0);
        let all_boosts_zero = opp_boosts_zero && (0..7).all(|k| st.boost(own, k) == 0);

        Some(Self {
            act_s,
            act_o,
            me,
            foe,
            mspec_moves: mspec.moves,
            max_hp,
            own_alive,
            opp_alive,
            me_gender: mspec.gender(),
            foe_gender: fspec.gender(),
            fsp_type1: fsp.type1,
            fsp_type2: fsp.type2,
            me_is_ghost: msp.type1 == TYPE_GHOST || msp.type2 == TYPE_GHOST,
            me_has_heal_berry,
            me_leftovers_gain,
            wait_exempt: is_wait_exempt(st, info, own),
            faster_base: me_spe > foe_spe && !foe_qc,
            foe_can_switch,
            foe_max_prio_dmg,
            foe_max_prio_any,
            foe_has_sleep_mv,
            foe_has_status_mv,
            foe_has_rapid_spin,
            foe_has_heal_bell,
            foe_has_hp_raise,
            foe_has_haze_or_debuff,
            foe_has_boost_mv,
            foe_has_weather_mv,
            foe_has_encore_or_spite,
            foe_bench_has_berserk_gene,
            own_other_asleep,
            own_any_status,
            opp_bench_asleep,
            all_boosts_zero,
            opp_boosts_zero,
        })
    }

    #[inline(always)]
    fn foe_has_prio_dmg_above(&self, my_prio: i8) -> bool {
        self.foe_max_prio_dmg > my_prio
    }

    #[inline(always)]
    fn foe_has_prio_any_above(&self, my_prio: i8) -> bool {
        self.foe_max_prio_any > my_prio
    }

    #[inline(always)]
    fn foe_has_type(&self, t: u8) -> bool {
        self.fsp_type1 == t || (self.fsp_type2 != TYPE_NONE && self.fsp_type2 == t)
    }
}

/// Returns a bitmask of dominated/no-op action indices (`bit i == 1` means `acts[i]` is masked)
/// for a concrete world `(&BattleState, &BattleStatic)`.
///
/// Guarantees that at least one action remains unmasked (`mask != (1 << n) - 1`).
#[inline]
pub fn interior_noop_mask(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
    acts: &[Action],
    n: usize,
) -> u8 {
    if n <= 1 || st.phase() != Phase::Normal {
        return 0;
    }
    let Some(ctx) = ConcreteMaskCtx::build(st, info, side) else {
        return 0;
    };
    let mut self_loss_mask = 0u8;
    let mut noop_mask = 0u8;
    let lim = n.min(MAX_MAT);
    for i in 0..lim {
        if is_certain_self_loss(st, info, side, acts[i], true) {
            self_loss_mask |= 1u8 << i;
        } else if is_concrete_noop(st, info, side, acts[i], &ctx) {
            noop_mask |= 1u8 << i;
        }
    }
    let all = (1u8 << lim) - 1;
    let combined = self_loss_mask | noop_mask;
    if combined == all {
        // Never reinstate a guaranteed self-loss when safe waiting moves exist.
        if self_loss_mask != all {
            self_loss_mask
        } else {
            0
        }
    } else {
        combined
    }
}

/// Filter ineffective actions in a single concrete world (interior nodes, open roots, per-world opp).
/// Preserves at least one legal action.
#[inline]
pub fn extract_interior_actions(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
) -> ([Action; MAX_MAT], usize) {
    let (raw_acts, raw_cnt) = extract_actions(st, info, side);
    if raw_cnt <= 1 || st.phase() != Phase::Normal {
        return (raw_acts, raw_cnt);
    }
    let drop_mask = interior_noop_mask(st, info, side, &raw_acts, raw_cnt);
    if drop_mask == 0 {
        return (raw_acts, raw_cnt);
    }
    let mut out = [Action::PASS; MAX_MAT];
    let mut out_cnt = 0usize;
    for i in 0..raw_cnt {
        if (drop_mask & (1u8 << i)) == 0 {
            out[out_cnt] = raw_acts[i];
            out_cnt += 1;
        }
    }
    if out_cnt == 0 {
        (raw_acts, raw_cnt)
    } else {
        (out, out_cnt)
    }
}

/// Guard for blind public self-noop masking on the last mon: returns `true` if there is another
/// legal action that is not a self-KO, not a public self-noop, and (on the last mon) neither
/// self-recoil nor risky against hidden retaliation moves.
fn has_safe_public_alternative(
    st: &BattleState,
    info: &BattleStatic,
    own: usize,
    raw_acts: &[Action],
    raw_cnt: usize,
    excluded: Action,
    all_worlds_wake: bool,
) -> bool {
    let own_alive = st.alive_count(own);
    let act_s = st.active_idx(own);
    let me = st.mons[own][act_s];
    let mspec = info.mon(own, act_s);
    let max_hp = mspec.max_hp();
    let me_is_ghost = mspec.has_type(TYPE_GHOST);

    for i in 0..raw_cnt {
        let other = raw_acts[i];
        if other == excluded {
            continue;
        }
        if other.is_switch() {
            if own_alive >= 2 {
                return true;
            }
            continue;
        }
        if other.0 >= 4 {
            // Forced Struggle / Recharge (only possible when raw_cnt == 1 anyway).
            return own_alive >= 2;
        }
        if is_certain_self_loss(st, info, own, other, false) {
            continue;
        }
        let oid = mspec.moves[other.0 as usize];
        if oid == MOVE_NONE {
            continue;
        }
        let omd = &MOVE_TABLE[oid as usize];
        if omd.effect == MoveEffect::SelfDestruct && own_alive <= 1 {
            continue;
        }
        // Do not let another unconditionally public self-failing move mutually justify masking.
        if omd.effect == MoveEffect::Splash {
            continue;
        }
        if (omd.flags & MF_SLEEP_USABLE) != 0
            && (me.status() != Status::Slp || all_worlds_wake)
        {
            continue;
        }
        if omd.effect == MoveEffect::Substitute
            && (st.sub_hp[own] > 0 || me.hp() <= (max_hp / 4).max(1))
        {
            continue;
        }
        if omd.effect == MoveEffect::BellyDrum
            && (belly_drum_hp_too_low(me.hp(), max_hp) || st.boost(own, stat_idx::ATK) >= 6)
        {
            continue;
        }
        if omd.effect == MoveEffect::Reflect && st.reflect_turns(own) > 0 {
            continue;
        }
        if omd.effect == MoveEffect::LightScreen && st.lightscreen_turns(own) > 0 {
            continue;
        }
        if omd.effect == MoveEffect::Safeguard && st.safeguard_turns(own) > 0 {
            continue;
        }
        if omd.effect == MoveEffect::Mist && st.has_mist(own) {
            continue;
        }
        if omd.effect == MoveEffect::BatonPass && own_alive <= 1 {
            continue;
        }
        if matches!(omd.effect, MoveEffect::PerishSong | MoveEffect::DestinyBond)
            && own_alive <= 1
        {
            continue;
        }
        if own_alive >= 2 {
            return true;
        }
        // Last mon: avoid treating recoil/self-harming/risky moves as safe wait replacements.
        if (omd.flags & MF_RECOIL_QTR) != 0
            || matches!(
                omd.effect,
                MoveEffect::CrashKick
                    | MoveEffect::BellyDrum
                    | MoveEffect::Substitute
                    | MoveEffect::Swagger
                    | MoveEffect::PainSplit
                    | MoveEffect::Present
            )
            || (omd.effect == MoveEffect::Curse && me_is_ghost)
        {
            continue;
        }
        if omd.category == 0 {
            return true;
        }
    }
    false
}

/// Publicly sound root action filter across a `K`-world belief set (`states`, `infos`).
///
/// Never relies on unobserved opponent move slots or items (safe against OOD opponents),
/// intersects strictly public / own-certain rules across every particle `0..K`, and enforces
/// last-mon `SelfDestruct`/`Explosion` masking even under `wait_exempt`.
pub fn extract_public_root_actions(
    states: &[BattleState],
    infos: &[BattleStatic],
    own_side: usize,
) -> ([Action; MAX_MAT], usize) {
    debug_assert!(!states.is_empty() && states.len() == infos.len());
    let own = own_side & 1;
    let opp = own ^ 1;
    let st0 = &states[0];
    let info0 = &infos[0];
    let (raw_acts, raw_cnt) = extract_actions(st0, info0, own);
    if raw_cnt <= 1 || st0.phase() != Phase::Normal {
        return (raw_acts, raw_cnt);
    }
    let act_s = st0.active_idx(own);
    let me0 = st0.mons[own][act_s];
    if !me0.is_alive() {
        return (raw_acts, raw_cnt);
    }
    let mspec = info0.mon(own, act_s);
    let max_hp = mspec.max_hp();
    let own_alive = st0.alive_count(own);
    let opp_alive = st0.alive_count(opp);

    // Wait-exempt if ANY particle warrants waiting.
    let any_wait_exempt = states
        .iter()
        .zip(infos.iter())
        .any(|(s, inf)| is_public_wait_exempt(s, inf, own));

    // All particles agree we are waking up on this exact turn (public Rest turn 3 or max sleep).
    let all_worlds_wake = me0.status() == Status::Slp
        && states
            .iter()
            .all(|s| s.mons[own][s.active_idx(own)].status() == Status::Slp
                && s.mons[own][s.active_idx(own)].sleep_turns() <= 1);

    // Public own-party sleep check (for Castle blocking Sleep Clause on our own side).
    let mut own_other_asleep = false;
    for sl in 0..3 {
        if sl != act_s && st0.mons[own][sl].is_alive() && st0.mons[own][sl].status() == Status::Slp
        {
            own_other_asleep = true;
        }
    }

    // Check whether all opponent party species are revealed & identical across all K worlds
    // (safe to check team-wide type immunity only when opp has 1 mon left or all picks are fixed).
    let opp_species_public_set = if opp_alive <= 1 {
        true
    } else {
        let mut ref_sp = [0u8; 3];
        for sl in 0..3 {
            ref_sp[sl] = if st0.mons[opp][sl].is_alive() {
                info0.mon(opp, sl).species
            } else {
                0
            };
        }
        ref_sp.sort_unstable();
        states.iter().zip(infos.iter()).skip(1).all(|(s, inf)| {
            let mut sp = [0u8; 3];
            for sl in 0..3 {
                sp[sl] = if s.mons[opp][sl].is_alive() {
                    inf.mon(opp, sl).species
                } else {
                    0
                };
            }
            sp.sort_unstable();
            sp == ref_sp
        })
    };

    let mut self_loss_mask = 0u8;
    let mut noop_mask = 0u8;
    for i in 0..raw_cnt {
        let act = raw_acts[i];
        if act.0 >= 4 {
            continue;
        }
        let mid = mspec.moves[act.0 as usize];
        if mid == MOVE_NONE {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];

        // 1. Certain self-KO loss (last-mon awake Explosion/SelfDestruct) — applies even if wait_exempt!
        if states
            .iter()
            .zip(infos.iter())
            .all(|(s, inf)| is_certain_self_loss(s, inf, own, act, all_worlds_wake))
        {
            self_loss_mask |= 1u8 << i;
            continue;
        }

        if any_wait_exempt {
            continue;
        }

        let mut drop = false;
        let mut needs_safe_alt = false;
        match md.effect {
            MoveEffect::Splash => {
                drop = true;
                needs_safe_alt = true;
            }
            MoveEffect::Reflect => {
                if st0.reflect_turns(own) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::LightScreen => {
                if st0.lightscreen_turns(own) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::Safeguard => {
                if st0.safeguard_turns(own) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::Mist => {
                if st0.has_mist(own) {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::FocusEnergy => {
                if st0.has_vol(own, vol_flag::FOCUS_ENERGY) {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::Phaze => {
                if opp_alive <= 1 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::BatonPass => {
                if own_alive <= 1 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::PerishSong | MoveEffect::DestinyBond => {
                if own_alive <= 1 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::StatusMove => {
                if st0.safeguard_turns(opp) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::ConfusionMove => {
                if st0.safeguard_turns(opp) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::SleepTalk | MoveEffect::Snore => {
                // Failed awake Sleep Talk still clears `last_move_slot` (blocking Encore/Spite).
                let foe_encore_spite_risk = md.effect == MoveEffect::SleepTalk
                    && states
                        .iter()
                        .zip(infos.iter())
                        .any(|(s, inf)| foe_species_can_encore_or_spite(inf.mon(opp, s.active_idx(opp)).species));
                if md.effect == MoveEffect::SleepTalk && st0.encore_turns(own) > 0 {
                    drop = true;
                    needs_safe_alt = true;
                } else if foe_encore_spite_risk {
                    drop = false;
                } else if all_worlds_wake {
                    drop = true;
                    needs_safe_alt = true;
                } else if me0.status() != Status::Slp
                    && (own_other_asleep
                        || st0.sub_hp[own] > 0
                        || me0.status() != Status::None
                        || st0.safeguard_turns(own) > 0)
                {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::Substitute => {
                // Only drop without reading foe moves if max_hp == 1 (impossible in Castle Lv50)
                // or own HP <= cost and no heal berry AND active foe species cannot heal us.
                let cost = (max_hp / 4).max(1);
                let me_item_kind = ITEM_TABLE[st0.mon_item(info0, own, act_s) as usize].kind;
                if me0.hp() <= cost
                    && !is_heal_berry(me_item_kind)
                    && states
                        .iter()
                        .zip(infos.iter())
                        .all(|(s, inf)| !foe_species_can_raise_hp(inf.mon(opp, s.active_idx(opp)).species))
                {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            MoveEffect::BellyDrum => {
                let me_item_kind = ITEM_TABLE[st0.mon_item(info0, own, act_s) as usize].kind;
                let lefties = if me_item_kind == ItemKind::Leftovers {
                    (max_hp / 16).max(1)
                } else {
                    0
                };
                if belly_drum_hp_too_low(me0.hp() + lefties, max_hp)
                    && !is_heal_berry(me_item_kind)
                    && states
                        .iter()
                        .zip(infos.iter())
                        .all(|(s, inf)| !foe_species_can_raise_hp(inf.mon(opp, s.active_idx(opp)).species))
                {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
            _ => {}
        }

        // Public type-immunity check (active foe is always public; bench checked only when
        // opp has 1 mon left or all living opp species are revealed/identical across worlds).
        if !drop
            && opp_species_public_set
            && md.category != 0
            && (md.flags & MF_IGNORE_IMMUNITY) == 0
            && !matches!(md.effect, MoveEffect::SelfDestruct | MoveEffect::BeatUp)
            && !(md.effect == MoveEffect::RapidSpin && castle_rapid_spin_has_utility(st0, own))
        {
            let move_type = mspec.move_type(md);
            if move_type != TYPE_NONE {
                let all_immune = states.iter().zip(infos.iter()).all(|(s, inf)| {
                    let ao = s.active_idx(opp);
                    let fsp = inf.mon(opp, ao).species_data();
                    let (_, act_imm) =
                        type_effectiveness(move_type, fsp.type1, fsp.type2, s.has_foresight(opp));
                    if !act_imm {
                        return false;
                    }
                    if opp_alive <= 1 || s.has_vol(opp, vol_flag::TRAPPED) {
                        return true;
                    }
                    for sl in 0..3 {
                        if sl != ao && s.mons[opp][sl].is_alive() {
                            let bsp = inf.mon(opp, sl).species_data();
                            let (_, bi) = type_effectiveness(move_type, bsp.type1, bsp.type2, false);
                            if !bi {
                                return false;
                            }
                        }
                    }
                    true
                });
                if all_immune {
                    drop = true;
                    needs_safe_alt = true;
                }
            }
        }

        if drop
            && (!needs_safe_alt
                || has_safe_public_alternative(
                    st0,
                    info0,
                    own,
                    &raw_acts,
                    raw_cnt,
                    act,
                    all_worlds_wake,
                ))
        {
            noop_mask |= 1u8 << i;
        }
    }

    let all = (1u8 << raw_cnt) - 1;
    let combined = self_loss_mask | noop_mask;
    let drop_mask = if combined == all {
        if self_loss_mask != all {
            self_loss_mask
        } else {
            0
        }
    } else {
        combined
    };
    if drop_mask == 0 || drop_mask == all {
        return (raw_acts, raw_cnt);
    }
    let mut out = [Action::PASS; MAX_MAT];
    let mut out_cnt = 0usize;
    for i in 0..raw_cnt {
        if (drop_mask & (1u8 << i)) == 0 {
            out[out_cnt] = raw_acts[i];
            out_cnt += 1;
        }
    }
    if out_cnt == 0 {
        (raw_acts, raw_cnt)
    } else {
        (out, out_cnt)
    }
}

/// Conservative superset of Gen 2 species that can learn `Pain Split`, `Present`, `Metronome`,
/// `Mirror Move`, `Sketch`, or `Transform` (anything that could raise the opponent's HP mid-turn).
#[inline]
fn foe_species_can_raise_hp(species: u8) -> bool {
    matches!(
        species,
        16 | 17 | 18       // Pidgey line (Mirror Move)
            | 21 | 22      // Spearow line (Mirror Move)
            | 25 | 26      // Pikachu line (Present)
            | 35 | 36      // Clefairy line (Metronome)
            | 39 | 40      // Jigglypuff line (Present)
            | 56 | 57      // Mankey line (Metronome)
            | 60 | 61 | 62 // Poliwag line (Metronome)
            | 63 | 64 | 65 // Abra line (Metronome)
            | 66 | 67 | 68 // Machop line (Metronome)
            | 74 | 75 | 76 // Geodude line (Metronome)
            | 83           // Farfetch'd (Mirror Move)
            | 84 | 85      // Doduo line (Mirror Move)
            | 92 | 93 | 94 // Gastly line (Metronome)
            | 96 | 97      // Drowzee line (Metronome)
            | 106 | 107    // Hitmonlee/chan (Metronome)
            | 109 | 110    // Koffing/Weezing (Pain Split)
            | 113          // Chansey (Metronome / Present)
            | 122          // Mr. Mime (Metronome)
            | 124          // Jynx (Metronome)
            | 125          // Electabuzz (Metronome)
            | 126          // Magmar (Metronome)
            | 132          // Ditto (Transform)
            | 143          // Snorlax (Metronome)
            | 150 | 151    // Mewtwo / Mew (Metronome / Transform)
            | 163 | 164    // Hoothoot line (Mirror Move)
            | 172          // Pichu (Present)
            | 173          // Cleffa (Metronome / Present)
            | 174          // Igglybuff (Present)
            | 175 | 176    // Togepi line (Metronome / Present / Mirror Move)
            | 177 | 178    // Natu line (Mirror Move)
            | 183 | 184    // Marill line (Present)
            | 198          // Murkrow (Mirror Move)
            | 200          // Misdreavus (Pain Split)
            | 204 | 205    // Pineco/Forretress (Pain Split)
            | 209 | 210    // Snubbull/Granbull (Metronome / Present)
            | 211          // Qwilfish (Pain Split)
            | 216 | 217    // Teddiursa/Ursaring (Metronome)
            | 225          // Delibird (Present)
            | 235          // Smeargle (Sketch)
            | 238          // Smoochum (Metronome)
            | 239          // Elekid (Metronome)
            | 240          // Magby (Metronome)
            | 241          // Miltank (Present)
            | 242          // Blissey (Metronome / Present)
            | 251          // Celebi (Metronome)
    )
}

/// Conservative superset of Gen 2 species that can learn `Encore`, `Spite`, `Metronome`,
/// `Sketch`, or `Transform` (anything that makes clearing `last_move_slot` via awake Sleep Talk matter).
#[inline]
fn foe_species_can_encore_or_spite(species: u8) -> bool {
    matches!(
        species,
        25 | 26            // Pikachu/Raichu (Encore)
            | 35 | 36      // Clefairy/Clefable (Encore / Metronome)
            | 54 | 55      // Psyduck/Golduck (Encore)
            | 56 | 57      // Mankey/Primeape (Encore / Metronome)
            | 60 | 61 | 62 // Poliwag line (Encore / Metronome)
            | 63 | 64 | 65 // Abra line (Encore / Metronome)
            | 66 | 67 | 68 // Machop line (Encore / Metronome)
            | 74 | 75 | 76 // Geodude line (Metronome)
            | 86 | 87      // Seel/Dewgong (Encore)
            | 92 | 93 | 94 // Gastly/Haunter/Gengar (Spite / Metronome)
            | 96 | 97      // Drowzee/Hypno (Metronome)
            | 106 | 107    // Hitmonlee/chan (Metronome)
            | 113          // Chansey (Metronome)
            | 122          // Mr. Mime (Encore / Metronome)
            | 124          // Jynx (Metronome)
            | 125          // Electabuzz (Metronome)
            | 126          // Magmar (Metronome)
            | 132          // Ditto (Transform)
            | 143          // Snorlax (Metronome)
            | 150 | 151    // Mewtwo / Mew (Metronome / Transform / Encore / Spite)
            | 172          // Pichu (Encore)
            | 173          // Cleffa (Encore / Metronome)
            | 175 | 176    // Togepi/Togetic (Encore / Metronome)
            | 183 | 184    // Marill/Azumarill (Encore)
            | 186          // Politoed (Encore)
            | 187 | 188 | 189 // Hoppip/Skiploom/Jumpluff (Encore)
            | 200          // Misdreavus (Spite)
            | 202          // Wobbuffet (Encore)
            | 206          // Dunsparce (Spite)
            | 209 | 210    // Snubbull/Granbull (Metronome)
            | 213          // Shuckle (Encore)
            | 216 | 217    // Teddiursa/Ursaring (Metronome)
            | 223 | 224    // Remoraid/Octillery (Encore)
            | 225          // Delibird (Encore)
            | 235          // Smeargle (Sketch)
            | 238          // Smoochum (Metronome)
            | 239          // Elekid (Metronome)
            | 240          // Magby (Metronome)
            | 242          // Blissey (Metronome)
            | 251          // Celebi (Metronome)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::swap_battle_sides;
    use gen2_castle_engine::dex_data::{
        item_from_name, move_from_name, species_from_name, TYPE_DARK,
    };
    use gen2_castle_engine::{
        legal_actions, step, BattleRng, CantReason, MonStatic, ObsSink, Winner,
    };

    const FIRST: Action = Action::move_slot(0);
    const SECOND: Action = Action::move_slot(1);
    const THIRD: Action = Action::move_slot(2);
    const SWITCH: Action = Action::switch_slot(1);

    // Choose legal RNG outcomes deterministically, including Quick Claw, accuracy,
    // full paralysis and Sleep Talk's first candidate.
    struct Roll(u32);
    impl BattleRng for Roll {
        fn random(&mut self, n: u32) -> u32 {
            self.0.min(n - 1)
        }
    }

    #[derive(Default)]
    struct Events {
        failed: [bool; 2],
        cant: [Option<CantReason>; 2],
        called: [Option<u8>; 2],
        missed: [bool; 2],
        hit_hp: [Option<u16>; 2],
    }
    impl ObsSink for Events {
        fn on_direct_hit(&mut self, side: usize, hp: u16, _: bool) {
            self.hit_hp[side] = Some(hp);
        }
        fn on_fail(&mut self, side: usize) {
            self.failed[side] = true;
        }
        fn on_cant(&mut self, side: usize, reason: CantReason) {
            self.cant[side] = Some(reason);
        }
        fn on_move_ex(&mut self, side: usize, mid: u8, called: bool) {
            if called {
                self.called[side] = Some(mid);
            }
        }
        fn on_miss(&mut self, side: usize) {
            self.missed[side] = true;
        }
    }

    // Synthetic stats keep HP costs and turn order explicit.
    fn mon(name: &str, speed: u16, moves: &[&str], item: &str) -> MonStatic {
        mon_with_hp(name, speed, moves, item, 201)
    }

    fn mon_with_hp(name: &str, speed: u16, moves: &[&str], item: &str, hp: u16) -> MonStatic {
        let mut ids = [MOVE_NONE; 4];
        for (i, name) in moves.iter().enumerate() {
            ids[i] = move_from_name(name).unwrap();
        }
        MonStatic::new(
            species_from_name(name).unwrap(),
            50,
            hp,
            [100, 100, 100, 100, speed],
            ids,
            item_from_name(item).unwrap(),
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    fn team(lead: MonStatic) -> [MonStatic; 3] {
        [lead, MonStatic::default(), MonStatic::default()]
    }

    fn duel(me: MonStatic, foe: MonStatic) -> BattleStatic {
        BattleStatic::new(team(me), team(foe))
    }

    fn idle() -> MonStatic {
        mon("Rhydon", 60, &["Splash"], "")
    }

    fn play(
        mut s: BattleState,
        info: &BattleStatic,
        actions: [Action; 2],
        roll: u32,
    ) -> (BattleState, Events) {
        for (side, act) in actions.iter().enumerate() {
            let legal = legal_actions(&s, info, side);
            assert!(
                legal.contains(*act) || (legal.is_empty() && *act == Action::PASS),
                "{side} {act:?}"
            );
        }
        let mut events = Events::default();
        step(&mut s, info, actions, &mut Roll(roll), &mut events);
        (s, events)
    }

    // Bits index the compact legal list, not move slots. Require exact order,
    // survival of every unmasked action (including switches), and a nonempty result.
    #[track_caller]
    fn check(s: &BattleState, info: &BattleStatic, interior: u8, public: u8) {
        let (other, swapped) = swap_battle_sides(s, info);
        for (s, info, side) in [(s, info, 0), (&other, &swapped, 1)] {
            let (raw, n) = extract_actions(s, info, side);
            let mask = interior_noop_mask(s, info, side, &raw, n);
            let kept = |bits: u8| {
                assert!(bits < (1 << n) - 1);
                (0..n)
                    .filter(|i| bits & (1 << i) == 0)
                    .map(|i| raw[i])
                    .collect::<Vec<_>>()
            };
            let (inside, ni) = extract_interior_actions(s, info, side);
            let (root, nr) = extract_public_root_actions(&[*s], &[*info], side);
            assert_eq!(
                (mask, &inside[..ni], &root[..nr]),
                (interior, kept(interior).as_slice(), kept(public).as_slice()),
                "side {side}, raw {:?}",
                &raw[..n]
            );
        }
    }

    #[test]
    fn castle_41_belly_drum_floor_and_one_hp_survival() {
        for max_hp in [200, 201] {
            let info = duel(
                mon_with_hp("Snorlax", 80, &["Belly Drum", "Protect"], "", max_hp),
                idle(),
            );
            let half = info.mon(0, 0).max_hp() / 2;
            for hp in [half - 1, half, half + 1, half + 2] {
                let mut s = BattleState::new(&info);
                s.active_mon_mut(0).set_hp(hp);
                let (after, e) = play(s, &info, [FIRST, FIRST], 0);
                let fails = hp < half;
                assert_eq!(e.failed[0], fails);
                assert_eq!(after.boost(0, stat_idx::ATK), if fails { 0 } else { 6 });
                assert_eq!(
                    after.active_mon(0).hp(),
                    if fails { hp } else { (hp - half).max(1) }
                );
                check(&s, &info, fails as u8, fails as u8);
            }
        }
    }

    #[test]
    fn faster_pain_split_enables_low_hp_drum_and_substitute() {
        let info = duel(
            mon("Snorlax", 80, &["Belly Drum", "Substitute", "Protect"], ""),
            mon("Misdreavus", 120, &["Pain Split"], ""),
        );
        let mut s = BattleState::new(&info);
        s.active_mon_mut(0).set_hp(49);
        let (drum, _) = play(s, &info, [FIRST, FIRST], 0);
        assert_eq!(drum.boost(0, stat_idx::ATK), 6);
        assert_eq!(drum.active_mon(0).hp(), 25);
        let (sub, _) = play(s, &info, [SECOND, FIRST], 0);
        assert_eq!(sub.sub_hp[0], 50);
        check(&s, &info, 0, 0);
    }

    #[test]
    fn ghost_spin_clears_each_hazard_even_on_miss_and_beat_up_hits() {
        let info = duel(
            mon("Smeargle", 120, &["Rapid Spin", "Beat Up", "Protect"], ""),
            mon("Gengar", 100, &["Splash"], ""),
        );
        let clean = BattleState::new(&info);
        let (beat, _) = play(clean, &info, [SECOND, FIRST], 0);
        assert!(beat.active_mon(1).hp() < clean.active_mon(1).hp());
        for spikes in [false, true] {
            for seed in [false, true] {
                let mut s = BattleState::new(&info);
                s.set_spikes(0, spikes);
                if seed {
                    s.set_vol(0, vol_flag::LEECH_SEED);
                }
                s.set_boost(0, stat_idx::ACC, -6);
                for roll in [0, 255] {
                    let (spin, e) = play(s, &info, [FIRST, FIRST], roll);
                    assert_eq!(e.missed[0], roll == 255);
                    assert_eq!(spin.active_mon(1).hp(), s.active_mon(1).hp());
                    assert!(!spin.has_spikes(0));
                    assert!(!spin.has_vol(0, vol_flag::LEECH_SEED));
                    assert_eq!(spin.active_mon(0).hp(), s.active_mon(0).hp());
                }
                let (_, events) = play(s, &info, [SECOND, FIRST], 0);
                assert!(events.hit_hp[1].unwrap() < s.active_mon(1).hp());
                let drop = u8::from(!seed && !spikes);
                check(&s, &info, drop, drop);
            }
        }
    }

    #[test]
    fn immunity_depends_on_foresight_and_every_switch_target_in_every_world() {
        let me = mon("Snorlax", 80, &["Return", "Protect"], "");
        let ghost = mon("Gengar", 150, &["Splash"], "");
        let mut foes = team(ghost);
        foes[1] = mon("Misdreavus", 120, &["Splash"], "");
        let immune = BattleStatic::new(team(me), foes);
        foes[1] = idle();
        let vulnerable = BattleStatic::new(team(me), foes);
        let s = BattleState::new(&immune);
        let t = BattleState::new(&vulnerable);
        let (hit, _) = play(t, &vulnerable, [FIRST, SWITCH], 0);
        assert_eq!(hit.active_idx(1), 1);
        assert!(hit.active_mon(1).hp() < t.mons[1][1].hp());
        check(&s, &immune, 1, 1);
        check(&t, &vulnerable, 0, 0);
        for (states, infos) in [
            ([s, t], [immune, vulnerable]),
            ([t, s], [vulnerable, immune]),
        ] {
            let (acts, n) = extract_public_root_actions(&states, &infos, 0);
            assert_eq!(&acts[..n], &[FIRST, SECOND]);
        }
        let mut seen = s;
        seen.set_foresight(1, true);
        assert!(play(seen, &immune, [FIRST, FIRST], 0).0.active_mon(1).hp() < s.active_mon(1).hp());
        check(&seen, &immune, 0, 0);
    }

    #[test]
    fn quick_claw_preempts_full_hp_recover_and_awake_snore() {
        for item in ["", "Quick Claw"] {
            let info = duel(
                mon("Smeargle", 120, &["Recover", "Snore", "Protect"], ""),
                mon("Parasect", 70, &["Scratch", "Spore"], item),
            );
            let s = BattleState::new(&info);
            let (heal, e) = play(s, &info, [FIRST, FIRST], 0);
            let (snore, f) = play(s, &info, [SECOND, SECOND], 0);
            let preempt = !item.is_empty();
            assert_eq!(e.failed[0], !preempt);
            assert_eq!(heal.active_mon(0).hp() == s.active_mon(0).hp(), preempt);
            assert_eq!(f.failed[0], !preempt);
            assert_eq!(snore.active_mon(1).hp() < s.active_mon(1).hp(), preempt);
            check(&s, &info, if preempt { 0 } else { 3 }, 0);
        }
    }

    #[test]
    fn priority_or_quick_claw_can_break_sub_before_replacement() {
        for (attack, item) in [
            ("Quick Attack", ""),
            ("Scratch", "Quick Claw"),
            ("Scratch", ""),
        ] {
            let info = duel(
                mon("Jolteon", 150, &["Substitute", "Thunderbolt"], ""),
                mon("Raticate", 120, &[attack], item),
            );
            let mut s = BattleState::new(&info);
            s.sub_hp[0] = 1;
            let (after, e) = play(s, &info, [FIRST, FIRST], 0);
            let fails = attack == "Scratch" && item.is_empty();
            assert_eq!(e.failed[0], fails);
            assert_eq!(after.sub_hp[0], if fails { 0 } else { 50 });
            check(&s, &info, fails as u8, 0);
        }
    }

    #[test]
    fn rest_wakes_before_sleep_talk_and_snore_on_third_turn() {
        let info = duel(
            mon(
                "Snorlax",
                80,
                &["Sleep Talk", "Snore", "Rest", "Protect"],
                "",
            ),
            idle(),
        );
        let mut s = BattleState::new(&info);
        s.active_mon_mut(0).set_hp(100);
        let (mut s, _) = play(s, &info, [THIRD, FIRST], 0);
        for remaining in [3, 2, 1] {
            assert_eq!(s.active_mon(0).sleep_turns(), remaining);
            let (talk, e) = play(s, &info, [FIRST, FIRST], 0);
            let (snore, f) = play(s, &info, [SECOND, FIRST], 0);
            let wake = remaining == 1;
            assert_eq!(e.called[0].is_some(), !wake);
            assert_eq!(f.failed[0], wake);
            assert_eq!(snore.active_mon(1).hp() < s.active_mon(1).hp(), !wake);
            assert_eq!(talk.active_mon(0).status() == Status::None, wake);
            let sleep_mask = if wake { 3 } else { 0 };
            check(&s, &info, sleep_mask | 4, sleep_mask);
            s = play(s, &info, [Action::move_slot(3), FIRST], 0).0;
        }
    }

    #[test]
    fn spore_sleep_requires_unanimous_wake_across_particles() {
        let info = duel(
            mon(
                "Smeargle",
                80,
                &["Sleep Talk", "Snore", "Self-Destruct", "Protect"],
                "",
            ),
            mon("Parasect", 90, &["Spore", "Splash"], ""),
        );
        let s = BattleState::new(&info);
        // Spore acts first, so the first skipped turn already consumes one tick.
        let world = |roll| play(s, &info, [THIRD, FIRST], roll).0;
        let wake = world(0);
        let sleep = world(1);
        assert_eq!(wake.active_mon(0).sleep_turns(), 1);
        assert_eq!(sleep.active_mon(0).sleep_turns(), 2);
        for (state, wakes) in [(wake, true), (sleep, false)] {
            let (boom, e) = play(state, &info, [THIRD, SECOND], 0);
            assert_eq!(boom.winner() == Winner::P2, wakes);
            assert_eq!(e.cant[0] == Some(CantReason::Slp), !wakes);
            assert_eq!(
                play(state, &info, [FIRST, SECOND], 0).1.called[0].is_some(),
                !wakes
            );
            assert_eq!(play(state, &info, [SECOND, SECOND], 0).1.failed[0], wakes);
            assert_eq!(is_certain_self_loss(&state, &info, 0, THIRD, true), wakes);
            assert!(!is_certain_self_loss(&state, &info, 0, THIRD, false));
            let drop = if wakes { 7 } else { 0 };
            check(&state, &info, drop, drop);
        }
        let (only, n) = extract_public_root_actions(&[wake; 2], &[info; 2], 0);
        assert_eq!(&only[..n], &[Action::move_slot(3)]);
        for worlds in [[wake, sleep], [sleep, wake]] {
            let (acts, n) = extract_public_root_actions(&worlds, &[info; 2], 0);
            assert_eq!(&acts[..n], &[FIRST, SECOND, THIRD, Action::move_slot(3)]);
        }
    }

    #[test]
    fn heal_bell_cures_awake_miracle_nightmare_and_stops_residual_damage() {
        let info = duel(
            mon(
                "Miltank",
                130,
                &["Rest", "Heal Bell", "Growl"],
                "Miracle Berry",
            ),
            mon("Gengar", 110, &["Nightmare", "Splash"], ""),
        );
        let mut s = BattleState::new(&info);
        s.active_mon_mut(0).set_hp(99);
        // Fast Rest defers Miracle Berry until after Nightmare lands.
        let (s, _) = play(s, &info, [FIRST, FIRST], 0);
        assert_eq!(s.active_mon(0).status(), Status::None);
        assert!(s.has_vol(0, vol_flag::NIGHTMARE));
        assert!(s.has_vol(0, vol_flag::MIRACLE_NIGHTMARE));
        assert!(is_wait_exempt(&s, &info, 1));
        assert!(!is_wait_exempt(&s, &info, 0));
        let (cured, _) = play(s, &info, [SECOND, SECOND], 0);
        let (uncured, _) = play(s, &info, [THIRD, SECOND], 0);
        assert!(!cured.has_vol(0, vol_flag::NIGHTMARE | vol_flag::MIRACLE_NIGHTMARE));
        assert_eq!(cured.active_mon(0).hp(), s.active_mon(0).hp());
        assert_eq!(uncured.active_mon(0).hp() + 50, cured.active_mon(0).hp());
        check(&s, &info, 1, 0);
        check(&cured, &info, 3, 0);
    }

    #[test]
    fn rain_and_sun_refresh_but_active_sandstorm_fails() {
        // Rock typing keeps the opponent out of the sand damage wait exemption.
        for (name, weather) in [
            ("Rain Dance", Weather::Rain),
            ("Sunny Day", Weather::Sun),
            ("Sandstorm", Weather::Sandstorm),
        ] {
            let info = duel(mon("Golem", 90, &[name, "Protect"], ""), idle());
            let mut s = BattleState::new(&info);
            s.set_weather(weather, 2);
            assert!(!is_wait_exempt(&s, &info, 0));
            let (after, e) = play(s, &info, [FIRST, FIRST], 0);
            let fails = weather == Weather::Sandstorm;
            assert_eq!(e.failed[0], fails);
            assert_eq!(after.weather(), weather);
            assert_eq!(after.weather_turns(), if fails { 1 } else { 4 });
            check(&s, &info, fails as u8, 0);
        }
    }

    #[test]
    fn quick_claw_can_replace_sand_before_recast() {
        let info = duel(
            mon("Golem", 90, &["Sandstorm", "Protect"], ""),
            mon("Rhydon", 60, &["Rain Dance"], "Quick Claw"),
        );
        let mut s = BattleState::new(&info);
        s.set_weather(Weather::Sandstorm, 2);
        let (after, e) = play(s, &info, [FIRST, FIRST], 0);
        assert!(!e.failed[0]);
        assert_eq!(after.weather(), Weather::Sandstorm);
        assert_eq!(after.weather_turns(), 4);
        check(&s, &info, 0, 0);
    }

    #[test]
    fn residual_damage_makes_waiting_a_winning_move() {
        let info = duel(mon("Smeargle", 100, &["Splash", "Protect"], ""), idle());
        let base = BattleState::new(&info);
        assert!(!is_wait_exempt(&base, &info, 0));
        check(&base, &info, 1, 1);
        for status in [Status::Psn, Status::Brn, Status::Tox] {
            let mut s = base;
            s.active_mon_mut(1).set_hp(1);
            s.active_mon_mut(1).set_status(status);
            assert_eq!(play(s, &info, [FIRST, FIRST], 0).0.winner(), Winner::P1);
            assert!(is_wait_exempt(&s, &info, 0));
            check(&s, &info, 0, 0);
        }
        let mut s = base;
        s.set_perish_turns(1, 1);
        assert_eq!(play(s, &info, [FIRST, FIRST], 0).0.winner(), Winner::P1);
        assert!(is_wait_exempt(&s, &info, 0));
        check(&s, &info, 0, 0);
    }

    #[test]
    fn public_leftovers_wait_cannot_depend_on_hidden_counter_or_pp() {
        let me = mon("Smeargle", 120, &["Splash", "Protect"], "Leftovers");
        for reply in ["Counter", "Mirror Coat", "Tackle"] {
            let info = duel(me, mon("Smeargle", 80, &[reply, "Splash"], ""));
            let mut s = BattleState::new(&info);
            assert!(!is_wait_exempt(&s, &info, 0));
            s.active_mon_mut(0).set_hp(150);
            assert_eq!(play(s, &info, [FIRST, SECOND], 0).0.active_mon(0).hp(), 162);
            assert_eq!(is_wait_exempt(&s, &info, 0), reply != "Tackle");
            check(&s, &info, u8::from(reply == "Tackle"), 0);
            s.active_mon_mut(1).pp[0] = 0;
            assert!(!is_wait_exempt(&s, &info, 0));
            check(&s, &info, 1, 0);
            s.active_mon_mut(1).set_status(Status::Frz);
            assert!(is_wait_exempt(&s, &info, 0));
            check(&s, &info, 0, 0);
        }
    }

    #[test]
    fn last_mon_boom_loses_even_on_double_ko_or_protect_despite_wait_exemption() {
        for name in ["Self-Destruct", "Explosion"] {
            let me = mon("Snorlax", 80, &[name, "Splash", "Protect"], "");
            let info = duel(me, mon("Clefable", 70, &["Splash", "Protect"], ""));
            let mut s = BattleState::new(&info);
            s.active_mon_mut(1).set_hp(1);
            s.set_perish_turns(1, 1);
            assert!(is_wait_exempt(&s, &info, 0));
            for reply in [FIRST, SECOND] {
                let (after, _) = play(s, &info, [FIRST, reply], 0);
                assert_eq!(after.winner(), Winner::P2);
                assert_eq!(after.active_mon(0).hp(), 0);
                assert_eq!(after.active_mon(1).is_alive(), reply == SECOND);
            }
            assert_eq!(play(s, &info, [SECOND, FIRST], 0).0.winner(), Winner::P1);
            assert!(is_certain_self_loss(&s, &info, 0, FIRST, true));
            assert!(!is_certain_self_loss(&s, &info, 0, SECOND, true));
            check(&s, &info, 1, 1);
            let mut own = team(me);
            own[1] = idle();
            let reserve = BattleStatic::new(own, info.teams[1]);
            let mut t = BattleState::new(&reserve);
            t.active_mon_mut(1).set_hp(1);
            assert_eq!(play(t, &reserve, [FIRST, FIRST], 0).0.winner(), Winner::P1);
            assert!(!is_certain_self_loss(&t, &reserve, 0, FIRST, true));
            check(&t, &reserve, 2, 2);
        }
    }

    #[test]
    fn sleep_or_freeze_prevents_last_mon_boom_even_if_thawing_at_end_of_turn() {
        let info = duel(
            mon("Snorlax", 80, &["Self-Destruct", "Protect"], ""),
            idle(),
        );
        for (status, reason) in [
            (Status::Slp, CantReason::Slp),
            (Status::Frz, CantReason::Frz),
        ] {
            let mut s = BattleState::new(&info);
            s.active_mon_mut(0).set_status(status);
            if status == Status::Slp {
                s.active_mon_mut(0).set_sleep_turns(2);
            }
            for perish in [0, 1] {
                s.set_perish_turns(1, perish);
                let (after, e) = play(s, &info, [FIRST, FIRST], 0);
                assert_eq!(e.cant[0], Some(reason));
                assert_eq!(after.active_mon(0).hp(), s.active_mon(0).hp());
                assert_eq!(
                    after.winner(),
                    if perish == 1 {
                        Winner::P1
                    } else {
                        Winner::Ongoing
                    }
                );
                assert!(!is_certain_self_loss(&s, &info, 0, FIRST, true));
                assert!(!is_certain_self_loss(&s, &info, 0, FIRST, false));
                check(&s, &info, 0, 0);
            }
        }
    }

    #[test]
    fn switch_in_berserk_gene_makes_haze_effective_on_a_neutral_board() {
        let mut foes = team(idle());
        foes[1] = mon("Tauros", 145, &["Return"], "Berserk Gene");
        let info = BattleStatic::new(team(mon("Crobat", 160, &["Haze", "Protect"], "")), foes);
        let s = BattleState::new(&info);
        let (control, _) = play(s, &info, [SECOND, SWITCH], 0);
        let (hazed, _) = play(s, &info, [FIRST, SWITCH], 0);
        assert_eq!(hazed.active_idx(1), 1);
        assert_eq!(control.boost(1, stat_idx::ATK), 2);
        assert_eq!(hazed.boost(1, stat_idx::ATK), 0);
        check(&s, &info, 0, 0);
    }

    #[test]
    fn faster_sleep_talk_calls_zero_pp_haze_before_capped_drum() {
        let info = duel(
            mon("Snorlax", 80, &["Belly Drum", "Protect"], ""),
            mon("Crobat", 150, &["Sleep Talk", "Haze"], ""),
        );
        let mut s = BattleState::new(&info);
        s.set_boost(0, stat_idx::ATK, 6);
        s.active_mon_mut(1).set_status(Status::Slp);
        s.active_mon_mut(1).set_sleep_turns(2);
        s.active_mon_mut(1).pp[1] = 0;
        let (after, e) = play(s, &info, [FIRST, FIRST], 0);
        assert_eq!(e.called[1], move_from_name("Haze"));
        assert!(!e.failed[0]);
        assert_eq!(after.active_mon(0).hp(), 101);
        assert_eq!(after.boost(0, stat_idx::ATK), 6);
        check(&s, &info, 0, 0);
    }

    #[test]
    fn mean_look_sets_trap_even_on_last_target() {
        let info = duel(mon("Gengar", 130, &["Mean Look", "Protect"], ""), idle());
        let s = BattleState::new(&info);
        let (after, _) = play(s, &info, [FIRST, FIRST], 0);
        assert!(!s.has_vol(1, vol_flag::TRAPPED));
        assert!(after.has_vol(1, vol_flag::TRAPPED));
        assert!(is_wait_exempt(&after, &info, 0));
        check(&s, &info, 0, 0);
    }

    // A winning trace disproves certain loss even when the selected move
    // would lose if it actually committed. Report both filters in the same failure.
    #[track_caller]
    fn check_interrupted_boom(s: &BattleState, info: &BattleStatic, reason: CantReason) {
        let (after, e) = play(*s, info, [FIRST, FIRST], 0);
        assert_eq!(e.cant[0], Some(reason));
        assert_eq!(after.winner(), Winner::P1);
        assert!(after.active_mon(0).is_alive());
        assert!(is_wait_exempt(s, info, 0));
        let (raw, n) = extract_actions(s, info, 0);
        let (inside, ni) = extract_interior_actions(s, info, 0);
        let (root, nr) = extract_public_root_actions(&[*s], &[*info], 0);
        assert_eq!(
            (
                is_certain_self_loss(s, info, 0, FIRST, true),
                is_certain_self_loss(s, info, 0, FIRST, false),
                interior_noop_mask(s, info, 0, &raw, n),
                &inside[..ni],
                &root[..nr]
            ),
            (false, false, 0, &raw[..n], &raw[..n])
        );
    }

    #[test]
    fn full_paralysis_can_prevent_a_last_mon_self_ko() {
        let info = duel(
            mon("Snorlax", 80, &["Self-Destruct", "Protect"], ""),
            idle(),
        );
        let mut s = BattleState::new(&info);
        s.active_mon_mut(0).set_status(Status::Par);
        s.set_perish_turns(1, 1);
        check_interrupted_boom(&s, &info, CantReason::Par);
    }

    #[test]
    fn faster_spore_can_prevent_an_awake_last_mon_self_ko() {
        let info = duel(
            mon("Snorlax", 60, &["Self-Destruct", "Protect"], ""),
            mon("Smeargle", 110, &["Spore"], ""),
        );
        let mut s = BattleState::new(&info);
        s.set_perish_turns(1, 1);
        check_interrupted_boom(&s, &info, CantReason::Slp);
    }

    #[test]
    fn quick_claw_flinch_can_prevent_an_awake_last_mon_self_ko() {
        let info = duel(
            mon("Electrode", 180, &["Explosion", "Protect"], ""),
            mon("Snorlax", 60, &["Headbutt"], "Quick Claw"),
        );
        let mut s = BattleState::new(&info);
        s.set_perish_turns(1, 1);
        check_interrupted_boom(&s, &info, CantReason::Flinch);
    }

    #[test]
    fn all_noops_fallback_must_not_reinstate_certain_loss_with_safe_waits() {
        let info = duel(
            mon("Smeargle", 120, &["Explosion", "Roar", "Focus Energy"], ""),
            idle(),
        );
        let s = play(BattleState::new(&info), &info, [THIRD, FIRST], 0).0;
        assert!(s.has_vol(0, vol_flag::FOCUS_ENERGY));
        assert_eq!(play(s, &info, [FIRST, FIRST], 0).0.winner(), Winner::P2);
        for wait in [SECOND, THIRD] {
            assert_eq!(play(s, &info, [wait, FIRST], 0).0.winner(), Winner::Ongoing);
        }
        assert!(is_certain_self_loss(&s, &info, 0, FIRST, true));
        let (raw, n) = extract_actions(&s, &info, 0);
        let mask = interior_noop_mask(&s, &info, 0, &raw, n);
        let (inside, ni) = extract_interior_actions(&s, &info, 0);
        let (root, nr) = extract_public_root_actions(&[s], &[info], 0);
        assert!(ni > 0 && nr > 0);
        assert_eq!(
            (
                mask & 1,
                inside[..ni].contains(&FIRST),
                root[..nr].contains(&FIRST)
            ),
            (1, false, false)
        );
    }

    #[test]
    fn exact_side_swap_on_sparse_legal_lists_with_distinct_active_slots() {
        let mut a = team(idle());
        a[1] = mon(
            "Starmie",
            160,
            &["Surf", "Recover", "Rapid Spin", "Reflect"],
            "",
        );
        let b = team(mon(
            "Gengar",
            120,
            &["Shadow Ball", "Explosion", "Splash", "Rain Dance"],
            "Quick Claw",
        ));

        let info = BattleStatic::new(a, b);
        let mut s = BattleState::new(&info);
        s = play(s, &info, [SWITCH, Action::move_slot(3)], 0).0;
        assert_eq!(s.active_idx(0), 1);
        s.active_mon_mut(0).pp[0] = 0;
        s.set_reflect_turns(0, 2);

        for spikes in [false, true] {
            s.set_spikes(0, spikes);
            let (t, rev) = swap_battle_sides(&s, &info);
            for side in 0..2 {
                let (raw, n) = extract_actions(&s, &info, side);
                assert_eq!((raw, n), extract_actions(&t, &rev, side ^ 1));
                let mask = interior_noop_mask(&s, &info, side, &raw, n);
                let swapped = interior_noop_mask(&t, &rev, side ^ 1, &raw, n);
                assert_eq!(mask, swapped);
                assert_eq!(
                    mask,
                    match (side, spikes) {
                        (0, true) => 0b0100, // Reflect only, Quick Claw can enable Recover
                        _ => 0b0110,         // Spin + Reflect or Explosion + Splash
                    }
                );
                assert_eq!(
                    extract_interior_actions(&s, &info, side),
                    extract_interior_actions(&t, &rev, side ^ 1)
                );
            }
        }
    }

    #[test]
    fn preserve_sole_action_all_noops_and_forced_switch_choices() {
        let info = duel(mon("Smeargle", 100, &["Splash", "Snore"], ""), idle());
        let mut s = BattleState::new(&info);
        check(&s, &info, 0, 0);
        s.active_mon_mut(0).pp[0] = 0;
        assert!(play(s, &info, [SECOND, FIRST], 0).1.failed[0]);
        check(&s, &info, 0, 0);
        let own = [
            mon("Golem", 100, &["Explosion"], ""),
            idle(),
            mon("Tauros", 110, &["Return"], ""),
        ];
        let info = BattleStatic::new(own, team(mon("Gengar", 120, &["Splash"], "")));
        let (forced, _) = play(BattleState::new(&info), &info, [FIRST, FIRST], 0);
        assert_eq!(forced.phase(), Phase::ForceSwitchP1);
        let (acts, n) = extract_actions(&forced, &info, 0);
        assert_eq!(&acts[..n], &[SWITCH, Action::switch_slot(2)]);
        check(&forced, &info, 0, 0);
        let (next, _) = play(forced, &info, [SWITCH, Action::PASS], 0);
        assert_eq!(next.active_idx(0), 1);
    }

    #[test]
    fn failed_awake_sleep_talk_clears_last_move_and_prevents_encore() {
        let info = duel(
            mon("Smeargle", 120, &["Sleep Talk", "Reflect"], ""),
            mon("Clefable", 90, &["Encore"], ""),
        );
        let mut s = BattleState::new(&info);
        s.sub_hp[0] = 50;
        let (free, e) = play(s, &info, [FIRST, FIRST], 0);
        let (locked, _) = play(s, &info, [SECOND, FIRST], 0);
        assert!(e.failed[0]);
        assert_eq!(free.last_move_slot(0), 4);
        assert_eq!(free.encore_turns(0), 0);
        assert_eq!(legal_actions(&free, &info, 0).count(), 2);
        assert!(locked.encore_turns(0) > 0);
        assert_eq!(legal_actions(&locked, &info, 0).count(), 1);
        check(&s, &info, 0, 0);
    }

    #[test]
    fn faster_encore_redirects_selected_explosion_into_winning_attack() {
        let info = duel(
            mon("Golem", 70, &["Explosion", "Earthquake"], ""),
            mon("Clefable", 100, &["Encore"], ""),
        );
        let mut s = BattleState::new(&info);
        s.set_last_move_slot(0, 1);
        s.active_mon_mut(1).set_hp(1);
        let (after, _) = play(s, &info, [FIRST, FIRST], 0);
        assert_eq!(after.winner(), Winner::P1);
        assert_eq!(after.active_mon(0).pp[0], s.active_mon(0).pp[0]);
        assert_eq!(after.active_mon(0).pp[1] + 1, s.active_mon(0).pp[1]);
        check(&s, &info, 0, 0);
        assert!(!is_certain_self_loss(&s, &info, 0, FIRST, true));
    }

    #[test]
    fn encore_wait_preserves_substitute_instead_of_forcing_switch() {
        let mut own = team(mon("Smeargle", 120, &["Splash", "Substitute"], ""));
        own[1] = idle();
        let info = BattleStatic::new(own, team(mon("Clefable", 90, &["Encore"], "")));
        let mut s = BattleState::new(&info);
        s.sub_hp[0] = 50;
        let locked = play(s, &info, [FIRST, FIRST], 0).0;
        assert!(locked.encore_turns(0) > 0);
        assert!(is_wait_exempt(&locked, &info, 0));
        assert_eq!(play(locked, &info, [FIRST, FIRST], 0).0.sub_hp[0], 50);
        assert_eq!(play(locked, &info, [SWITCH, FIRST], 0).0.sub_hp[0], 0);
        check(&locked, &info, 0, 0);
    }

    #[test]
    fn quick_claw_rapid_spin_allows_spikes_to_be_set_again() {
        for item in ["", "Quick Claw"] {
            let info = duel(
                mon("Cloyster", 110, &["Spikes", "Protect"], ""),
                mon("Forretress", 80, &["Rapid Spin"], item),
            );
            let mut s = BattleState::new(&info);
            s.set_spikes(1, true);
            let (after, e) = play(s, &info, [FIRST, FIRST], 0);
            assert_eq!(after.has_spikes(1), !item.is_empty());
            assert_eq!(e.failed[0], item.is_empty());
            check(&s, &info, u8::from(item.is_empty()), 0);
        }
    }
}
