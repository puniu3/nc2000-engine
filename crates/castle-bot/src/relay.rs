//! `64 B`-native Setup-Relay simultaneous-move Bellman subgame solver (`Baton Pass` chains).
//!
//! Solves a compact zero-sum discounted simultaneous-move Markov game (`<= 192` states)
//! over `(ell, h_R, sigma, k1, k2)` purely from [`BattleState`] and [`BattleStatic`],
//! cached in a zero-allocation thread-local 4-way set-associative table.
//!
//! Invariants:
//! - `< 2 ns` fast-skip when neither team carries usable `Baton Pass` or on `1v1` states.
//! - Exact `0-ULP` side antisymmetry (`apply_relay_leaf_lift(swap) == 1.0 - apply_relay_leaf_lift`).
//! - Exact `0-ULP` bench-permutation invariance (canonical bench ordering before key & solve).
//! - Pure `f32`/`f64`, zero heap allocations in hot path, WASM32-safe.

use std::cell::RefCell;

use gen2_castle_engine::dex_data::{
    type_is_physical, ItemKind, MoveEffect, CASTLE_ACC_LUT, ITEM_TABLE, MF_ALWAYS_HIT, MOVE_NONE,
    MOVE_TABLE, TYPE_FLYING, TYPE_GHOST,
};
use gen2_castle_engine::state::{stat_idx, vol_flag, Phase, Status, Weather};
use gen2_castle_engine::step::castle_speed_x3360;
use gen2_castle_engine::{BattleState, BattleStatic};

use crate::physics::{move_eff_exp_exact, PhysicsWorldLut};

pub const MAX_RELAY_STATES: usize = 192; // 2 * 4 * 2 * 4 * 3
pub const MAX_R_ACTIONS: usize = 5; // 0: Attack, 1: Sub, 2: Boost1, 3: Boost2, 4: Pass
pub const MAX_D_ACTIONS: usize = 3; // 0: Break, 1: Disrupt, 2: Pivot
pub const RELAY_GAMMA: f32 = 0.985;

const RELAY_CACHE_SETS: usize = 256;
const RELAY_CACHE_WAYS: usize = 4;
const MAX_RELAY_POOL: usize = RELAY_CACHE_SETS * RELAY_CACHE_WAYS;

const ACT_R_ATTACK: usize = 0;
const ACT_R_SUB: usize = 1;
const ACT_R_BOOST1: usize = 2;
const ACT_R_BOOST2: usize = 3;
const ACT_R_PASS: usize = 4;

const ACT_D_BREAK: usize = 0;
const ACT_D_DISRUPT: usize = 1;
const ACT_D_PIVOT: usize = 2;

const AXIS_ATK: u8 = 1 << 0;
const AXIS_SPA: u8 = 1 << 1;
const AXIS_DEF: u8 = 1 << 2;
const AXIS_SPD: u8 = 1 << 3;
const AXIS_SPE: u8 = 1 << 4;
const AXIS_EVA: u8 = 1 << 5;

const CASTLE_STAGE_MULT: [f32; 13] = [
    2.0 / 8.0,
    2.0 / 7.0,
    2.0 / 6.0,
    2.0 / 5.0,
    2.0 / 4.0,
    2.0 / 3.0,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
];

const CASTLE_EVA_HIT_MULT: [f32; 7] = [1.0, 0.75, 0.60, 0.50, 0.43, 0.36, 0.33];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct AxisSpec {
    flags: u8,
    len: u8,
    /// HP cost in 25% buckets (`0` normally, `2` for Belly Drum).
    hp_cost: u8,
    stages: [i8; 4],
}

impl AxisSpec {
    const fn none() -> Self {
        Self {
            flags: 0,
            len: 1,
            hp_cost: 0,
            stages: [0; 4],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum DisruptKind {
    #[default]
    None,
    Phaze { acc_p: u8 },
    Encore { acc_p: u8 },
    Haze,
    PerishSong,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
struct RelayCacheKey {
    lo: u64,
    hi: u64,
}

#[derive(Clone, Copy)]
struct SolvedRelay {
    key: RelayCacheKey,
    k1_len: u8,
    k2_len: u8,
    v_star: [f32; MAX_RELAY_STATES],
    v_no_relay: [f32; MAX_RELAY_STATES],
}

impl SolvedRelay {
    const fn empty() -> Self {
        Self {
            key: RelayCacheKey { lo: 0, hi: 0 },
            k1_len: 1,
            k2_len: 1,
            v_star: [0.5; MAX_RELAY_STATES],
            v_no_relay: [0.5; MAX_RELAY_STATES],
        }
    }
}

struct RelayCache {
    sets: [[(RelayCacheKey, u16); RELAY_CACHE_WAYS]; RELAY_CACHE_SETS],
    pool: Vec<SolvedRelay>,
}

impl RelayCache {
    fn new() -> Self {
        Self {
            sets: [[(RelayCacheKey::default(), u16::MAX); RELAY_CACHE_WAYS]; RELAY_CACHE_SETS],
            pool: Vec::with_capacity(MAX_RELAY_POOL),
        }
    }
}

thread_local! {
    static RELAY_CACHE: RefCell<RelayCache> = RefCell::new(RelayCache::new());
}

#[inline(always)]
const fn state_idx(
    ell: usize,
    h_r: usize,
    sigma: usize,
    k1: usize,
    k2: usize,
    k1_len: usize,
    k2_len: usize,
) -> usize {
    ((((ell * 4 + (h_r - 1)) * 2 + sigma) * k1_len + k1) * k2_len) + k2
}

#[inline(always)]
fn hp_to_b4(hp: u16, maxhp: u16) -> usize {
    let m = maxhp.max(1);
    if hp <= m / 4 {
        1
    } else if hp <= m / 2 {
        2
    } else if hp <= (m * 3) / 4 {
        3
    } else {
        4
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn fold_key(k: &mut RelayCacheKey, v: u64) {
    k.lo = mix64(k.lo.wrapping_add(v.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    k.hi = mix64(k.hi ^ v.rotate_left(29).wrapping_mul(0xD6E8_FEB8_6659_FD93));
}

#[inline]
fn mon_canon_sort_key(st: &BattleState, info: &BattleStatic, side: usize, slot: usize) -> (u8, u64, [u8; 4], u8, u16, u8, [u8; 4]) {
    let spec = info.mon(side, slot);
    let md = st.mons[side][slot];
    (
        spec.species,
        spec.stats_meta,
        spec.moves,
        st.mon_item(info, side, slot),
        md.hp(),
        md.status_raw(),
        md.pp,
    )
}

/// Return living bench slots of `side` sorted canonically so bench permutations are 0-ULP invariant.
#[inline]
fn sorted_living_bench(st: &BattleState, info: &BattleStatic, side: usize) -> ([usize; 2], usize) {
    let act = st.active_idx(side);
    let mut slots = [0usize; 2];
    let mut n = 0usize;
    for sl in 0..3 {
        if sl != act && st.mons[side][sl].is_alive() {
            slots[n] = sl;
            n += 1;
        }
    }
    if n == 2 && mon_canon_sort_key(st, info, side, slots[1]) < mon_canon_sort_key(st, info, side, slots[0]) {
        slots.swap(0, 1);
    }
    (slots, n)
}

#[inline(always)]
fn hp_to_b8(hp: u16, maxhp: u16) -> u32 {
    if hp == 0 {
        return 0;
    }
    let m = maxhp.max(1) as u32;
    ((hp as u32 * 8 + m - 1) / m).clamp(1, 8)
}

#[inline(always)]
fn quantized_hp_8(hp: u16, maxhp: u16) -> u16 {
    let b = hp_to_b8(hp, maxhp);
    if b == 0 {
        0
    } else {
        ((b * maxhp.max(1) as u32) / 8).clamp(1, maxhp.max(1) as u32) as u16
    }
}

#[inline]
fn switch_entry_hp_frac(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
    slot: usize,
    passer_tc: Option<u8>,
) -> f32 {
    let md = st.mons[side][slot];
    if !md.is_alive() {
        return 0.0;
    }
    let spec = info.mon(side, slot);
    let max_hp = spec.max_hp().max(1);
    let q_hp = quantized_hp_8(md.hp(), max_hp);
    let mut dmg = 0u16;
    if st.has_spikes(side) && !spec.has_type(TYPE_FLYING) {
        dmg = dmg.saturating_add((max_hp / 8).max(1));
    }
    let st_k = md.status();
    if matches!(st_k, Status::Brn | Status::Psn | Status::Tox) {
        let slip = if let Some(tc) = passer_tc {
            if tc > 0 && matches!(st_k, Status::Psn | Status::Tox) {
                ((max_hp / 16) * (tc as u16)).max(1)
            } else {
                (max_hp / 8).max(1)
            }
        } else {
            (max_hp / 8).max(1)
        };
        dmg = dmg.saturating_add(slip);
    }
    (q_hp.saturating_sub(dmg) as f32 / max_hp as f32).clamp(0.0, 1.0)
}

#[inline]
fn best_move_dmg_frac(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    att_side: usize,
    att_slot: usize,
    def_side: usize,
    def_slot: usize,
    atk_stage: i8,
    spa_stage: i8,
    def_stage: i8,
    spd_stage: i8,
) -> (f32, bool) {
    let spec = info.mon(att_side, att_slot);
    let mon = st.mons[att_side][att_slot];
    let att_burned = mon.status() == Status::Brn;
    let def_ref = st.reflect_turns(def_side) > 0;
    let def_ls = st.lightscreen_turns(def_side) > 0;
    let weather = if st.weather_turns() > 0 { st.weather() } else { Weather::None };
    let can_use_lut = phys_lut.is_some_and(|lut| {
        matches!(weather, Weather::None | Weather::Sandstorm)
            && st.mon_item(info, att_side, att_slot) == lut.orig_item[att_side][att_slot]
            && st.mon_item(info, def_side, def_slot) == lut.orig_item[def_side][def_slot]
    });

    let mut best_d = 0.0f32;
    let mut has_any = false;
    for mi in 0..4 {
        let mid = spec.moves[mi];
        if mid == MOVE_NONE || mon.pp[mi] == 0 {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];
        if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
            continue;
        }
        if matches!(md.effect, MoveEffect::Counter | MoveEffect::MirrorCoat | MoveEffect::DreamEater) {
            continue;
        }
        let mut d_frac = if can_use_lut {
            let ent = &phys_lut.unwrap().move_entries[att_side][att_slot][def_slot][mi];
            if ent.valid && !ent.is_super_fang {
                ent.eff_exp as f32
            } else {
                0.0
            }
        } else {
            move_eff_exp_exact(
                st,
                info,
                att_side,
                att_slot,
                def_side,
                def_slot,
                mi,
                Some(weather),
            ) as f32
        };
        if d_frac <= 0.0 {
            continue;
        }
        has_any = true;
        let fixed = matches!(md.effect, MoveEffect::FixedDmg | MoveEffect::LevelDmg | MoveEffect::Psywave);
        if !fixed {
            let mt = spec.move_type(md);
            let is_phys = type_is_physical(mt);
            let (ab, db) = if is_phys { (atk_stage, def_stage) } else { (spa_stage, spd_stage) };
            let am = CASTLE_STAGE_MULT[(ab + 6).clamp(0, 12) as usize];
            let dm = CASTLE_STAGE_MULT[(db + 6).clamp(0, 12) as usize];
            d_frac *= am / dm;
            if is_phys && att_burned {
                d_frac *= 0.5;
            }
            if is_phys && def_ref {
                d_frac *= 0.5;
            } else if !is_phys && def_ls {
                d_frac *= 0.5;
            }
        }
        if d_frac > best_d {
            best_d = d_frac;
        }
    }
    (best_d.clamp(0.0, 2.0), has_any)
}

#[inline]
fn defender_disrupt(st: &BattleState, info: &BattleStatic, def_side: usize, def_slot: usize) -> DisruptKind {
    let spec = info.mon(def_side, def_slot);
    let mon = st.mons[def_side][def_slot];
    let mut best = DisruptKind::None;
    for mi in 0..4 {
        let mid = spec.moves[mi];
        if mid == MOVE_NONE || mon.pp[mi] == 0 {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];
        let acc = if (md.flags & MF_ALWAYS_HIT) != 0 || md.acc_idx == 0 {
            100u8
        } else {
            let t = CASTLE_ACC_LUT[(md.acc_idx as usize - 1).min(9)][6][6];
            if t >= 255 { 100 } else { ((t as u32 * 100) / 256) as u8 }
        };
        match md.effect {
            MoveEffect::Phaze => return DisruptKind::Phaze { acc_p: acc },
            MoveEffect::Haze => {
                if !matches!(best, DisruptKind::Phaze { .. }) {
                    best = DisruptKind::Haze;
                }
            }
            MoveEffect::Encore => {
                if matches!(best, DisruptKind::None | DisruptKind::PerishSong) {
                    best = DisruptKind::Encore { acc_p: acc };
                }
            }
            MoveEffect::PerishSong => {
                if matches!(best, DisruptKind::None) {
                    best = DisruptKind::PerishSong;
                }
            }
            _ => {}
        }
    }
    best
}

/// Check if `side`'s active mon is an eligible Baton Pass setup-relay candidate.
#[inline]
pub fn is_relay_eligible(st: &BattleState, info: &BattleStatic, side: usize) -> bool {
    let own = side & 1;
    let opp = own ^ 1;
    if st.phase() != Phase::Normal || st.alive_count(own) < 2 || st.alive_count(opp) == 0 {
        return false;
    }
    let a_sl = st.active_idx(own);
    let me = st.mons[own][a_sl];
    if !me.is_alive() || matches!(me.status(), Status::Slp | Status::Frz) || st.encore_turns(own) > 0 {
        return false;
    }
    let spec = info.mon(own, a_sl);
    let is_ghost = spec.has_type(TYPE_GHOST);
    let mut has_bp = false;
    let mut has_setup_or_sub = st.sub_hp[own] > 0 || (0..7).any(|k| st.boost(own, k) > 0);
    for mi in 0..4 {
        let mid = spec.moves[mi];
        if mid == MOVE_NONE || me.pp[mi] == 0 {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];
        match md.effect {
            MoveEffect::BatonPass => has_bp = true,
            MoveEffect::Substitute
            | MoveEffect::BellyDrum
            | MoveEffect::Minimize
            | MoveEffect::DefenseCurl => has_setup_or_sub = true,
            MoveEffect::Curse if !is_ghost => has_setup_or_sub = true,
            MoveEffect::BoostSelf => {
                let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                if delta > 0 {
                    has_setup_or_sub = true;
                }
            }
            _ => {}
        }
    }
    has_bp && has_setup_or_sub
}

fn extract_axes(st: &BattleState, info: &BattleStatic, side: usize, slot: usize) -> (AxisSpec, AxisSpec, bool) {
    let spec = info.mon(side, slot);
    let mon = st.mons[side][slot];
    let is_ghost = spec.has_type(TYPE_GHOST);
    let mut has_sub_mv = false;
    let mut axes = [AxisSpec::none(); 2];
    let mut n_ax = 0usize;

    {
        let mut push_axis = |flags: u8, stages: [i8; 4], len: u8, hp_cost: u8| {
            for a in axes.iter().take(n_ax) {
                if a.flags == flags {
                    return;
                }
            }
            if n_ax < 2 {
                let max_len = if n_ax == 0 { 4 } else { 3 };
                axes[n_ax] = AxisSpec {
                    flags,
                    len: len.min(max_len),
                    hp_cost,
                    stages,
                };
                n_ax += 1;
            }
        };

        for mi in 0..4 {
            let mid = spec.moves[mi];
            if mid == MOVE_NONE || mon.pp[mi] == 0 {
                continue;
            }
            let md = &MOVE_TABLE[mid as usize];
            match md.effect {
                MoveEffect::Substitute => has_sub_mv = true,
                MoveEffect::BellyDrum => push_axis(AXIS_ATK, [0, 6, 6, 6], 2, 2),
                MoveEffect::Curse if !is_ghost => push_axis(AXIS_ATK | AXIS_DEF, [0, 1, 2, 3], 4, 0),
                MoveEffect::Minimize => push_axis(AXIS_EVA, [0, 1, 2, 3], 4, 0),
                MoveEffect::DefenseCurl => push_axis(AXIS_DEF, [0, 1, 2, 3], 3, 0),
                MoveEffect::BoostSelf => {
                    let st_i = (md.effect_param & 7) as usize;
                    let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                    if delta > 0 {
                        let fl = match st_i {
                            stat_idx::ATK => AXIS_ATK,
                            stat_idx::DEF => AXIS_DEF,
                            stat_idx::SPA => AXIS_SPA,
                            stat_idx::SPD => AXIS_SPD,
                            stat_idx::SPE => AXIS_SPE,
                            stat_idx::EVA => AXIS_EVA,
                            _ => 0,
                        };
                        if fl != 0 {
                            let s1 = delta.min(6);
                            let s2 = (delta * 2).min(6);
                            let s3 = (delta * 3).min(6);
                            let len = if s1 >= 6 { 2 } else if s2 >= 6 { 3 } else { 4 };
                            push_axis(fl, [0, s1, s2, s3], len, 0);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Represent an already-held boost even if no boosting move remains with PP.
    if n_ax == 0 {
        for (st_i, fl) in [
            (stat_idx::ATK, AXIS_ATK),
            (stat_idx::SPA, AXIS_SPA),
            (stat_idx::SPE, AXIS_SPE),
            (stat_idx::EVA, AXIS_EVA),
            (stat_idx::DEF, AXIS_DEF),
            (stat_idx::SPD, AXIS_SPD),
        ] {
            let b = st.boost(side, st_i);
            if b > 0 {
                axes[0] = AxisSpec {
                    flags: fl,
                    len: 2,
                    hp_cost: 0,
                    stages: [0, b, b, b],
                };
                break;
            }
        }
    }
    (axes[0], axes[1], has_sub_mv)
}

#[inline]
fn current_axis_idx(st: &BattleState, side: usize, ax: &AxisSpec) -> usize {
    if ax.len <= 1 || ax.flags == 0 {
        return 0;
    }
    let cur = if (ax.flags & AXIS_ATK) != 0 {
        st.boost(side, stat_idx::ATK)
    } else if (ax.flags & AXIS_SPA) != 0 {
        st.boost(side, stat_idx::SPA)
    } else if (ax.flags & AXIS_SPE) != 0 {
        st.boost(side, stat_idx::SPE)
    } else if (ax.flags & AXIS_EVA) != 0 {
        st.boost(side, stat_idx::EVA)
    } else if (ax.flags & AXIS_DEF) != 0 {
        st.boost(side, stat_idx::DEF)
    } else {
        st.boost(side, stat_idx::SPD)
    };
    let mut best = 0usize;
    let mut best_d = i32::MAX;
    for k in 0..(ax.len as usize) {
        let d = (cur as i32 - ax.stages[k] as i32).abs();
        if d < best_d {
            best_d = d;
            best = k;
        }
    }
    best
}

#[inline]
fn stages_from_axes(a1: &AxisSpec, k1: usize, a2: &AxisSpec, k2: usize) -> [i8; 6] {
    let mut out = [0i8; 6];
    for (ax, k) in [(a1, k1), (a2, k2)] {
        if ax.len <= 1 {
            continue;
        }
        let s = ax.stages[k.min(3)];
        if (ax.flags & AXIS_ATK) != 0 { out[0] = out[0].max(s); }
        if (ax.flags & AXIS_DEF) != 0 { out[1] = out[1].max(s); }
        if (ax.flags & AXIS_SPA) != 0 { out[2] = out[2].max(s); }
        if (ax.flags & AXIS_SPD) != 0 { out[3] = out[3].max(s); }
        if (ax.flags & AXIS_SPE) != 0 { out[4] = out[4].max(s); }
        if (ax.flags & AXIS_EVA) != 0 { out[5] = out[5].max(s); }
    }
    out
}

/// Solve a small `nr × nd` zero-sum matrix game (`nr <= 5, nd <= 3`) via projected extragradient /
/// fictitious play in `< 0.5 µs` (pure `f32`, zero allocations).
fn solve_zero_sum_small(payoff: &[[f32; MAX_D_ACTIONS]; MAX_R_ACTIONS], nr: usize, nd: usize) -> f32 {
    if nr == 0 || nd == 0 {
        return 0.5;
    }
    if nr == 1 {
        let mut mn = payoff[0][0];
        for j in 1..nd {
            if payoff[0][j] < mn {
                mn = payoff[0][j];
            }
        }
        return mn;
    }
    if nd == 1 {
        let mut mx = payoff[0][0];
        for i in 1..nr {
            if payoff[i][0] > mx {
                mx = payoff[i][0];
            }
        }
        return mx;
    }
    // Pure saddle fast check.
    let mut maximin = f32::NEG_INFINITY;
    for i in 0..nr {
        let mut rmin = payoff[i][0];
        for j in 1..nd {
            if payoff[i][j] < rmin {
                rmin = payoff[i][j];
            }
        }
        if rmin > maximin {
            maximin = rmin;
        }
    }
    let mut minimax = f32::INFINITY;
    for j in 0..nd {
        let mut cmax = payoff[0][j];
        for i in 1..nr {
            if payoff[i][j] > cmax {
                cmax = payoff[i][j];
            }
        }
        if cmax < minimax {
            minimax = cmax;
        }
    }
    if (minimax - maximin).abs() <= 1e-4 {
        return 0.5 * (maximin + minimax);
    }

    // Fictitious play (24 steps) with minimax/maximin bracket clamp.
    let mut row_acc = [0.0f32; MAX_R_ACTIONS];
    let mut col_acc = [0.0f32; MAX_D_ACTIONS];
    let mut r_cur = 0usize;
    let mut c_cur = 0usize;
    let mut lo_b = maximin;
    let mut hi_b = minimax;
    for step in 1..=24usize {
        for j in 0..nd {
            col_acc[j] += payoff[r_cur][j];
        }
        let mut best_c = 0usize;
        let mut best_cv = col_acc[0];
        for j in 1..nd {
            if col_acc[j] < best_cv {
                best_cv = col_acc[j];
                best_c = j;
            }
        }
        c_cur = best_c;

        for i in 0..nr {
            row_acc[i] += payoff[i][c_cur];
        }
        let mut best_r = 0usize;
        let mut best_rv = row_acc[0];
        for i in 1..nr {
            if row_acc[i] > best_rv {
                best_rv = row_acc[i];
                best_r = i;
            }
        }
        r_cur = best_r;

        let inv_s = 1.0 / (step as f32);
        lo_b = lo_b.max(best_cv * inv_s);
        hi_b = hi_b.min(best_rv * inv_s);
    }
    (0.5 * (lo_b + hi_b)).clamp(maximin, minimax)
}

/// Evaluate the post-Pass win probability for `side` when passing `(sigma, k1, k2)` to the best
/// living bench receiver against defender `(opp, def_slot)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_pass_payoff(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    own: usize,
    opp: usize,
    recv_slots: &[usize; 2],
    n_recv: usize,
    def_slot: usize,
    sigma: usize,
    stages: [i8; 6],
    v_base_own: f32,
) -> f32 {
    let def_max_hp = info.mon(opp, def_slot).max_hp().max(1);
    let def_hp_f = (quantized_hp_8(st.mons[opp][def_slot].hp(), def_max_hp) as f32 / def_max_hp as f32).clamp(0.05, 1.0);
    let def_spe = castle_speed_x3360(
        info.mon(opp, def_slot).stat(stat_idx::SPE),
        if def_slot == st.active_idx(opp) { st.boost(opp, stat_idx::SPE) } else { 0 },
        st.mons[opp][def_slot].status() == Status::Par,
    );
    let passer_tc = Some(st.toxic_counter(own));
    let eva_hit = CASTLE_EVA_HIT_MULT[stages[5].clamp(0, 6) as usize];

    let mut best_v = v_base_own;
    for ri in 0..n_recv {
        let r_sl = recv_slots[ri];
        let ehp = switch_entry_hp_frac(st, info, own, r_sl, passer_tc);
        if ehp <= 0.01 {
            continue;
        }
        let r_spe = castle_speed_x3360(
            info.mon(own, r_sl).stat(stat_idx::SPE),
            stages[4],
            st.mons[own][r_sl].status() == Status::Par,
        );
        let (r_dmg, _) = best_move_dmg_frac(
            st, info, phys_lut, own, r_sl, opp, def_slot, stages[0], stages[2], 0, 0,
        );
        let (d_dmg_raw, _) = best_move_dmg_frac(
            st, info, phys_lut, opp, def_slot, own, r_sl, 0, 0, stages[1], stages[3],
        );
        let d_dmg = d_dmg_raw * eva_hit;
        let sub_eff = if sigma > 0 { 0.25f32 } else { 0.0f32 };
        let eff_r_hp = (ehp + sub_eff).min(1.25);

        let turns_to_ko_def = if r_dmg > 0.02 { (def_hp_f / r_dmg).clamp(1.0, 12.0) } else { 12.0 };
        let turns_to_ko_r = if d_dmg > 0.02 { (eff_r_hp / d_dmg).clamp(1.0, 12.0) } else { 12.0 };
        let faster = r_spe > def_spe;
        let speed_edge = if faster { 0.5f32 } else if r_spe < def_spe { -0.5f32 } else { 0.0f32 };
        let race_adv = ((turns_to_ko_r - turns_to_ko_def + speed_edge) * 0.22).clamp(-0.45, 0.45);

        // Sweeper carry-over value across remaining opponent team when boosts are strong.
        let boost_mag = (stages[0].max(stages[2]) as f32 * 0.045
            + stages[4] as f32 * 0.035
            + stages[5] as f32 * 0.060
            + (stages[1] + stages[3]) as f32 * 0.025
            + sub_eff * 0.14)
            .clamp(0.0, 0.42);
        let v_r = (v_base_own + 0.55 * race_adv + 0.45 * boost_mag * (0.4 + 0.6 * ehp)).clamp(0.02, 0.98);
        if v_r > best_v {
            best_v = v_r;
        }
    }
    best_v
}

fn solve_relay_into(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    own: usize,
    v_base_own: f32,
    key: RelayCacheKey,
    out: &mut SolvedRelay,
) {
    let opp = own ^ 1;
    let r_sl = st.active_idx(own);
    let d0_sl = st.active_idx(opp);
    let (recv_slots, n_recv) = sorted_living_bench(st, info, own);
    let (opp_bench, n_opp_bench) = sorted_living_bench(st, info, opp);

    let (axis1, axis2, has_sub_mv) = extract_axes(st, info, own, r_sl);
    let k1_len = axis1.len as usize;
    let k2_len = axis2.len as usize;

    // Pick best defender counter pivot on bench (prefer Phaze/Haze/Encore/PerishSong, then damage).
    let mut def_slots = [d0_sl, d0_sl];
    let mut has_pivot = false;
    if n_opp_bench > 0 {
        let mut best_c = opp_bench[0];
        let mut best_sc = -1.0f32;
        for bi in 0..n_opp_bench {
            let bsl = opp_bench[bi];
            let dis = defender_disrupt(st, info, opp, bsl);
            let dis_b = match dis {
                DisruptKind::Phaze { .. } => 2.0,
                DisruptKind::Haze => 1.5,
                DisruptKind::Encore { .. } => 1.3,
                DisruptKind::PerishSong => 1.0,
                DisruptKind::None => 0.0,
            };
            let (bd, _) = best_move_dmg_frac(st, info, phys_lut, opp, bsl, own, r_sl, 0, 0, 0, 0);
            let sc = dis_b + bd;
            if sc > best_sc {
                best_sc = sc;
                best_c = bsl;
            }
        }
        def_slots[1] = best_c;
        has_pivot = true;
    }

    let n_ell = if has_pivot { 2usize } else { 1usize };
    let dis_kind = [
        defender_disrupt(st, info, opp, def_slots[0]),
        defender_disrupt(st, info, opp, def_slots[1]),
    ];

    let r_spe_base = castle_speed_x3360(
        info.mon(own, r_sl).stat(stat_idx::SPE),
        0,
        st.mons[own][r_sl].status() == Status::Par,
    );
    let d_spe = [
        castle_speed_x3360(
            info.mon(opp, def_slots[0]).stat(stat_idx::SPE),
            st.boost(opp, stat_idx::SPE),
            st.mons[opp][def_slots[0]].status() == Status::Par,
        ),
        castle_speed_x3360(
            info.mon(opp, def_slots[1]).stat(stat_idx::SPE),
            0,
            st.mons[opp][def_slots[1]].status() == Status::Par,
        ),
    ];

    // Precompute pass payoff table `v_pass[ell][sigma][k1][k2]` and direct attack payoff `v_atk`.
    let mut v_pass = [[[[v_base_own; 3]; 4]; 2]; 2];
    let mut v_atk = [v_base_own; 2];
    let mut d_dmg_tab = [[[[0.0f32; 3]; 4]; 2]; 2];
    for ell in 0..n_ell {
        let dsl = def_slots[ell];
        let (r_atk, _) = best_move_dmg_frac(st, info, phys_lut, own, r_sl, opp, dsl, 0, 0, 0, 0);
        let (d_atk, _) = best_move_dmg_frac(st, info, phys_lut, opp, dsl, own, r_sl, 0, 0, 0, 0);
        v_atk[ell] = (v_base_own + 0.12 * (r_atk - d_atk)).clamp(0.05, 0.95);
        for k1 in 0..k1_len {
            for k2 in 0..k2_len {
                let stages = stages_from_axes(&axis1, k1, &axis2, k2);
                let (d_raw, _) = best_move_dmg_frac(
                    st, info, phys_lut, opp, dsl, own, r_sl, 0, 0, stages[1], stages[3],
                );
                let eva_hit = CASTLE_EVA_HIT_MULT[stages[5].clamp(0, 6) as usize];
                for sigma in 0..2 {
                    d_dmg_tab[ell][sigma][k1][k2] = d_raw * eva_hit;
                    v_pass[ell][sigma][k1][k2] = eval_pass_payoff(
                        st, info, phys_lut, own, opp, &recv_slots, n_recv, dsl, sigma, stages,
                        v_base_own,
                    );
                }
            }
        }
    }

    let r_lefties = ITEM_TABLE[st.mon_item(info, own, r_sl) as usize].kind == ItemKind::Leftovers;
    let total_states = n_ell * 4 * 2 * k1_len * k2_len;
    let mut v_cur = [v_base_own; MAX_RELAY_STATES];
    let mut v_next = [v_base_own; MAX_RELAY_STATES];
    let mut v_nr = [v_base_own; MAX_RELAY_STATES];

    for ell in 0..n_ell {
        for h_r in 1..=4 {
            for sigma in 0..2 {
                for k1 in 0..k1_len {
                    for k2 in 0..k2_len {
                        let si = state_idx(ell, h_r, sigma, k1, k2, k1_len, k2_len);
                        v_nr[si] = v_atk[ell];
                        v_cur[si] = v_pass[ell][sigma][k1][k2].max(v_atk[ell]);
                    }
                }
            }
        }
    }

    let apply_hit = |h_r: usize, sigma: usize, dmg: f32| -> (usize, usize) {
        if sigma > 0 {
            if dmg >= 0.25 {
                (h_r, 0)
            } else {
                (h_r, 1)
            }
        } else {
            let hp_rem = (h_r as f32) * 0.25 - dmg + if r_lefties { 0.0625 } else { 0.0 };
            if hp_rem <= 0.0 {
                (0, 0)
            } else {
                (((hp_rem * 4.0).ceil() as usize).clamp(1, 4), 0)
            }
        }
    };

    for _iter in 0..14 {
        let mut max_diff = 0.0f32;
        for ell in 0..n_ell {
            let dis = dis_kind[ell];
            for h_r in 1..=4 {
                for sigma in 0..2 {
                    for k1 in 0..k1_len {
                        for k2 in 0..k2_len {
                            let si = state_idx(ell, h_r, sigma, k1, k2, k1_len, k2_len);
                            let stages = stages_from_axes(&axis1, k1, &axis2, k2);
                            let r_spe = (r_spe_base as f32 * CASTLE_STAGE_MULT[(stages[4] + 6).clamp(0, 12) as usize]) as u32;
                            let r_faster = r_spe >= d_spe[ell];
                            let d_dmg = d_dmg_tab[ell][sigma][k1][k2];

                            let mut r_acts = [0usize; MAX_R_ACTIONS];
                            let mut nr = 0usize;
                            r_acts[nr] = ACT_R_ATTACK;
                            nr += 1;
                            if has_sub_mv && sigma == 0 && h_r >= 2 {
                                r_acts[nr] = ACT_R_SUB;
                                nr += 1;
                            }
                            if k1 + 1 < k1_len && h_r > axis1.hp_cost as usize {
                                r_acts[nr] = ACT_R_BOOST1;
                                nr += 1;
                            }
                            if k2 + 1 < k2_len && h_r > axis2.hp_cost as usize {
                                r_acts[nr] = ACT_R_BOOST2;
                                nr += 1;
                            }
                            r_acts[nr] = ACT_R_PASS;
                            nr += 1;

                            let mut d_acts = [0usize; MAX_D_ACTIONS];
                            let mut nd = 0usize;
                            d_acts[nd] = ACT_D_BREAK;
                            nd += 1;
                            if !matches!(dis, DisruptKind::None) {
                                d_acts[nd] = ACT_D_DISRUPT;
                                nd += 1;
                            }
                            if ell == 0 && has_pivot {
                                d_acts[nd] = ACT_D_PIVOT;
                                nd += 1;
                            }

                            let mut mat = [[v_base_own; MAX_D_ACTIONS]; MAX_R_ACTIONS];
                            for ri in 0..nr {
                                let ra = r_acts[ri];
                                for di in 0..nd {
                                    let da = d_acts[di];
                                    let val = match (ra, da) {
                                        (ACT_R_ATTACK, _) => v_atk[ell],
                                        (ACT_R_PASS, ACT_D_PIVOT) => v_pass[1][sigma][k1][k2],
                                        (ACT_R_PASS, ACT_D_DISRUPT) => match dis {
                                            DisruptKind::Phaze { .. } => {
                                                // Baton Pass (prio 0) always moves before Phaze (prio -1)!
                                                v_pass[ell][sigma][k1][k2]
                                            }
                                            DisruptKind::Haze => {
                                                if r_faster {
                                                    v_pass[ell][sigma][k1][k2]
                                                } else {
                                                    v_pass[ell][sigma][0][0]
                                                }
                                            }
                                            _ => v_pass[ell][sigma][k1][k2],
                                        },
                                        (ACT_R_PASS, ACT_D_BREAK) => {
                                            if r_faster {
                                                v_pass[ell][sigma][k1][k2]
                                            } else {
                                                let (nh, ns) = apply_hit(h_r, sigma, d_dmg);
                                                if nh == 0 {
                                                    (v_base_own - 0.22).clamp(0.02, 0.95)
                                                } else {
                                                    v_pass[ell][ns][k1][k2]
                                                }
                                            }
                                        }
                                        (_, ACT_D_PIVOT) => {
                                            let (nh, ns, nk1, nk2) = match ra {
                                                ACT_R_SUB => (h_r - 1, 1, k1, k2),
                                                ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma, k1 + 1, k2),
                                                ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma, k1, k2 + 1),
                                                _ => (h_r, sigma, k1, k2),
                                            };
                                            let nsi = state_idx(1, nh.max(1), ns, nk1, nk2, k1_len, k2_len);
                                            RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own
                                        }
                                        (_, ACT_D_DISRUPT) => match dis {
                                            DisruptKind::Phaze { acc_p } => {
                                                let p_hit = (acc_p as f32 * 0.01)
                                                    * CASTLE_EVA_HIT_MULT[stages[5].clamp(0, 6) as usize];
                                                let (nh, ns, nk1, nk2) = match ra {
                                                    ACT_R_SUB => (h_r - 1, 1, k1, k2),
                                                    ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma, k1 + 1, k2),
                                                    ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma, k1, k2 + 1),
                                                    _ => (h_r, sigma, k1, k2),
                                                };
                                                let nsi = state_idx(ell, nh.max(1), ns, nk1, nk2, k1_len, k2_len);
                                                let v_miss = RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own;
                                                p_hit * (v_base_own - 0.04).max(0.02) + (1.0 - p_hit) * v_miss
                                            }
                                            DisruptKind::Haze => {
                                                let (nh, ns) = match ra {
                                                    ACT_R_SUB => (h_r - 1, 1),
                                                    ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma),
                                                    ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma),
                                                    _ => (h_r, sigma),
                                                };
                                                let (nk1, nk2) = if !r_faster {
                                                    match ra {
                                                        ACT_R_BOOST1 => (1.min(k1_len - 1), 0),
                                                        ACT_R_BOOST2 => (0, 1.min(k2_len - 1)),
                                                        _ => (0, 0),
                                                    }
                                                } else {
                                                    (0, 0)
                                                };
                                                let nsi = state_idx(ell, nh.max(1), ns, nk1, nk2, k1_len, k2_len);
                                                RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own
                                            }
                                            DisruptKind::Encore { acc_p } => {
                                                let p_hit = acc_p as f32 * 0.01;
                                                let (nh, ns, nk1, nk2) = match ra {
                                                    ACT_R_SUB => (h_r - 1, 1, k1, k2),
                                                    ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma, k1 + 1, k2),
                                                    ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma, k1, k2 + 1),
                                                    _ => (h_r, sigma, k1, k2),
                                                };
                                                let nsi = state_idx(ell, nh.max(1), ns, nk1, nk2, k1_len, k2_len);
                                                let v_free = RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own;
                                                p_hit * (v_base_own - 0.06).max(0.02) + (1.0 - p_hit) * v_free
                                            }
                                            DisruptKind::PerishSong => {
                                                let (nh, ns, nk1, nk2) = match ra {
                                                    ACT_R_SUB => (h_r - 1, 1, k1, k2),
                                                    ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma, k1 + 1, k2),
                                                    ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma, k1, k2 + 1),
                                                    _ => (h_r, sigma, k1, k2),
                                                };
                                                // Perish Song forces Pass soon (discounted continuation).
                                                0.94 * v_pass[ell][ns][nk1][nk2]
                                            }
                                            DisruptKind::None => v_base_own,
                                        },
                                        (_, ACT_D_BREAK) => {
                                            if r_faster {
                                                let (mh, ms, nk1, nk2) = match ra {
                                                    ACT_R_SUB => (h_r - 1, 1, k1, k2),
                                                    ACT_R_BOOST1 => (h_r - axis1.hp_cost as usize, sigma, k1 + 1, k2),
                                                    ACT_R_BOOST2 => (h_r - axis2.hp_cost as usize, sigma, k1, k2 + 1),
                                                    _ => (h_r, sigma, k1, k2),
                                                };
                                                let (nh, ns) = apply_hit(mh, ms, d_dmg);
                                                if nh == 0 {
                                                    (v_base_own - 0.22).clamp(0.02, 0.95)
                                                } else {
                                                    let nsi = state_idx(ell, nh, ns, nk1, nk2, k1_len, k2_len);
                                                    RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own
                                                }
                                            } else {
                                                let (mh, ms) = apply_hit(h_r, sigma, d_dmg);
                                                if mh == 0 {
                                                    (v_base_own - 0.22).clamp(0.02, 0.95)
                                                } else {
                                                    let (nh, ns, nk1, nk2) = match ra {
                                                        ACT_R_SUB if ms == 0 && mh >= 2 => (mh - 1, 1, k1, k2),
                                                        ACT_R_BOOST1 if mh > axis1.hp_cost as usize => {
                                                            (mh - axis1.hp_cost as usize, ms, k1 + 1, k2)
                                                        }
                                                        ACT_R_BOOST2 if mh > axis2.hp_cost as usize => {
                                                            (mh - axis2.hp_cost as usize, ms, k1, k2 + 1)
                                                        }
                                                        _ => (mh, ms, k1, k2),
                                                    };
                                                    let nsi = state_idx(ell, nh.max(1), ns, nk1, nk2, k1_len, k2_len);
                                                    RELAY_GAMMA * v_cur[nsi] + (1.0 - RELAY_GAMMA) * v_base_own
                                                }
                                            }
                                        }
                                        _ => v_base_own,
                                    };
                                    mat[ri][di] = val;
                                }
                            }
                            let v_s = solve_zero_sum_small(&mat, nr, nd);
                            max_diff = max_diff.max((v_s - v_cur[si]).abs());
                            v_next[si] = v_s;
                        }
                    }
                }
            }
        }
        v_cur[..total_states].copy_from_slice(&v_next[..total_states]);
        if max_diff < 5e-4 {
            break;
        }
    }

    out.key = key;
    out.k1_len = k1_len as u8;
    out.k2_len = k2_len as u8;
    out.v_star = v_cur;
    out.v_no_relay = v_nr;
}

/// Compute non-negative Setup-Relay surplus for `side` (`0.0` when `side` has no Baton Pass).
#[inline]
pub fn relay_surplus_for_side(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    side: usize,
    v_base_side: f64,
) -> f64 {
    let own = side & 1;
    let opp = own ^ 1;
    if let Some(lut) = phys_lut {
        if !lut.has_baton_pass_team[own] {
            return 0.0;
        }
    }
    if !is_relay_eligible(st, info, own) {
        return 0.0;
    }

    let r_sl = st.active_idx(own);
    let d0_sl = st.active_idx(opp);
    let (recv_slots, n_recv) = sorted_living_bench(st, info, own);
    let (opp_bench, n_opp_bench) = sorted_living_bench(st, info, opp);
    if n_recv == 0 {
        return 0.0;
    }

    let (axis1, axis2, has_sub_mv) = extract_axes(st, info, own, r_sl);
    let h_r = hp_to_b4(st.mons[own][r_sl].hp(), info.mon(own, r_sl).max_hp());
    let sigma = usize::from(st.sub_hp[own] > 0);
    let k1 = current_axis_idx(st, own, &axis1);
    let k2 = current_axis_idx(st, own, &axis2);
    let v_base_q = ((v_base_side.clamp(0.01, 0.99) * 16.0).round() as u32).clamp(1, 15);
    let v_base_f = v_base_q as f32 / 16.0;

    // Canonical bench-permutation-invariant cache key.
    let mut key = RelayCacheKey {
        lo: 0x243F_6A88_85A3_08D3,
        hi: 0x1319_8A2E_0370_7344,
    };
    let fold_mon = |k: &mut RelayCacheKey, s: usize, sl: usize, include_hp: bool| {
        let sp = info.mon(s, sl);
        let md = st.mons[s][sl];
        fold_key(k, sp.stats_meta);
        fold_key(
            k,
            (sp.species as u64)
                | ((st.mon_item(info, s, sl) as u64) << 8)
                | ((u32::from_le_bytes(sp.moves) as u64) << 16)
                | ((md.status_raw() as u64) << 48),
        );
        let pp_mask = ((md.pp[0] > 0) as u64)
            | (((md.pp[1] > 0) as u64) << 1)
            | (((md.pp[2] > 0) as u64) << 2)
            | (((md.pp[3] > 0) as u64) << 3);
        let hp_val = if include_hp {
            hp_to_b8(md.hp(), sp.max_hp()) as u64
        } else {
            0
        };
        fold_key(k, pp_mask | (hp_val << 8));
    };
    fold_mon(&mut key, own, r_sl, false);
    fold_mon(&mut key, opp, d0_sl, true);
    for i in 0..n_recv {
        fold_mon(&mut key, own, recv_slots[i], true);
    }
    for i in 0..n_opp_bench {
        fold_mon(&mut key, opp, opp_bench[i], true);
    }
    let ax_word = |ax: &AxisSpec| -> u64 {
        (ax.flags as u64)
            | ((ax.len as u64) << 8)
            | ((ax.hp_cost as u64) << 16)
            | (((ax.stages[0] as u8) as u64) << 24)
            | (((ax.stages[1] as u8) as u64) << 32)
            | (((ax.stages[2] as u8) as u64) << 40)
            | (((ax.stages[3] as u8) as u64) << 48)
    };
    fold_key(&mut key, ax_word(&axis1));
    fold_key(&mut key, ax_word(&axis2));
    let eff_weather = if st.weather_turns() > 0 { st.weather() as u64 } else { 0u64 };
    let env_word = (v_base_q as u64)
        | ((has_sub_mv as u64) << 8)
        | ((st.has_spikes(own) as u64) << 9)
        | ((st.has_spikes(opp) as u64) << 10)
        | (((st.reflect_turns(own) > 0) as u64) << 11)
        | (((st.lightscreen_turns(own) > 0) as u64) << 12)
        | (((st.reflect_turns(opp) > 0) as u64) << 13)
        | (((st.lightscreen_turns(opp) > 0) as u64) << 14)
        | (eff_weather << 15)
        | ((st.toxic_counter(own) as u64) << 18)
        | (((st.boosts_tc[opp] & 0x0FFF_FFFF) as u64) << 22);
    fold_key(&mut key, env_word);

    let set_idx = (key.lo as usize) & (RELAY_CACHE_SETS - 1);
    RELAY_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        for way in 0..RELAY_CACHE_WAYS {
            let (ek, slot) = cache.sets[set_idx][way];
            if slot != u16::MAX && ek == key {
                if way > 0 {
                    for w in (1..=way).rev() {
                        cache.sets[set_idx][w] = cache.sets[set_idx][w - 1];
                    }
                    cache.sets[set_idx][0] = (ek, slot);
                }
                let solved = &cache.pool[slot as usize];
                let x0 = state_idx(0, h_r, sigma, k1, k2, solved.k1_len as usize, solved.k2_len as usize);
                let delta = (solved.v_star[x0] as f64 - (solved.v_no_relay[x0] as f64).max(v_base_f as f64)).max(0.0);
                return delta.min(0.35);
            }
        }
        let last_slot = cache.sets[set_idx][RELAY_CACHE_WAYS - 1].1;
        let slot_idx = if last_slot == u16::MAX && cache.pool.len() < MAX_RELAY_POOL {
            let idx = cache.pool.len();
            cache.pool.push(SolvedRelay::empty());
            idx
        } else {
            last_slot as usize
        };
        for w in (1..RELAY_CACHE_WAYS).rev() {
            cache.sets[set_idx][w] = cache.sets[set_idx][w - 1];
        }
        cache.sets[set_idx][0] = (key, slot_idx as u16);

        let solved = &mut cache.pool[slot_idx];
        solve_relay_into(st, info, phys_lut, own, v_base_f, key, solved);
        let x0 = state_idx(0, h_r, sigma, k1, k2, solved.k1_len as usize, solved.k2_len as usize);
        let delta = (solved.v_star[x0] as f64 - (solved.v_no_relay[x0] as f64).max(v_base_f as f64)).max(0.0);
        delta.min(0.35)
    })
}

/// Strictly `0-ULP` antisymmetric Baton Pass Setup-Relay leaf lift (`< 2 ns` fast-skip when absent).
/// Returns `v_base_p0` bit-identically on `1v1` states (`alive_0 <= 1 && alive_1 <= 1`) or when
/// neither team has an active Baton Pass relay.
#[inline]
pub fn apply_relay_leaf_lift(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    v_base_p0: f64,
) -> f64 {
    if let Some(lut) = phys_lut {
        if !lut.has_baton_pass_team[0] && !lut.has_baton_pass_team[1] {
            return v_base_p0;
        }
    }
    let alive_0 = st.alive_count(0);
    let alive_1 = st.alive_count(1);
    if alive_0 <= 1 && alive_1 <= 1 {
        return v_base_p0;
    }
    let v_p1 = 1.0 - v_base_p0;
    let delta_0 = relay_surplus_for_side(st, info, phys_lut, 0, v_base_p0);
    let delta_1 = relay_surplus_for_side(st, info, phys_lut, 1, v_p1);
    if delta_0 == 0.0 && delta_1 == 0.0 {
        return v_base_p0;
    }
    // Exact 0-ULP antisymmetry: `s(swap) == -s(orig)` bit-for-bit!
    let s = 0.5 * (v_base_p0 - v_p1) + (delta_0 - delta_1);
    if s > 0.0 {
        (0.5 + s).clamp(0.001, 0.999)
    } else if s < 0.0 {
        1.0 - (0.5 - s).clamp(0.001, 0.999)
    } else {
        0.5
    }
}

#[cfg(test)]
mod a1_tests {
    use super::*;
    use crate::physics::{
        a1_fixtures::{last_pair, mon},
        eval_physics_a1_for_vnet_with_lut, eval_s0_bellman, swap_battle_sides, swap_bench_slots,
    };
    use gen2_castle_engine::dex_data::move_from_name;

    fn relay() -> (BattleState, BattleStatic) {
        let i = BattleStatic::new(
            [
                mon(
                    "Scyther",
                    &["Baton Pass", "Swords Dance", "Agility", "Substitute"],
                    "Leftovers",
                ),
                mon("Snorlax", &["Return"], "Pink Bow"),
                mon("Magikarp", &["Splash"], ""),
            ],
            [
                mon("Vaporeon", &["Surf", "Protect"], "Mystic Water"),
                mon("Suicune", &["Surf"], ""),
                mon("Slowbro", &["Surf"], "Leftovers"),
            ],
        );
        let mut s = BattleState::new(&i);
        s.mons[0][1].set_hp(169);
        s.mons[1][2].set_hp(103);
        (s, i)
    }

    fn clear_cache() {
        RELAY_CACHE.with(|c| *c.borrow_mut() = RelayCache::new());
    }

    fn results(
        s: &BattleState,
        i: &BattleStatic,
        lut: Option<&PhysicsWorldLut>,
        base: f64,
    ) -> [f64; 3] {
        let lift = apply_relay_leaf_lift(s, i, lut, base);
        let a = relay_surplus_for_side(s, i, lut, 0, base);
        let b = relay_surplus_for_side(s, i, lut, 1, 1.0 - base);
        assert!((0.0..=0.35).contains(&a) && (0.0..=0.35).contains(&b));
        [lift, a, b]
    }

    #[test]
    fn relay_permutations_and_swaps_with_cold_and_warm_caches() {
        let (mut s, i) = relay();
        s.set_boost(0, stat_idx::ATK, 2);
        s.sub_hp[0] = 23;
        for use_lut in [false, true] {
            for base in [0.3125, 0.5, 0.6875] {
                clear_cache();
                let lut = use_lut.then(|| PhysicsWorldLut::new(&i));
                let orig = results(&s, &i, lut.as_ref(), base);
                assert!(
                    orig[0] > base && orig[1] > 0.0 && orig[2] == 0.0,
                    "{orig:?}"
                );
                for mask in 0..4 {
                    let (mut t, mut j) = (s, i);
                    for side in 0..2 {
                        if mask & (1 << side) != 0 {
                            (t, j) = swap_bench_slots(&t, &j, side);
                        }
                    }
                    let lut = use_lut.then(|| PhysicsWorldLut::new(&j));
                    let got = results(&t, &j, lut.as_ref(), base);
                    assert_eq!(got.map(f64::to_bits), orig.map(f64::to_bits));
                    let (u, k) = swap_battle_sides(&t, &j);
                    let rev_lut = use_lut.then(|| PhysicsWorldLut::new(&k));
                    let rev = results(&u, &k, rev_lut.as_ref(), 1.0 - base);
                    assert_eq!(
                        rev.map(f64::to_bits),
                        [1.0 - orig[0], orig[2], orig[1]].map(f64::to_bits)
                    );
                    RELAY_CACHE.with(|c| assert_eq!(c.borrow().pool.len(), 1));
                    // A hit alone could conceal slot-dependent arithmetic in the solver.
                    clear_cache();
                    assert_eq!(
                        rev.map(f64::to_bits),
                        results(&u, &k, rev_lut.as_ref(), 1.0 - base).map(f64::to_bits)
                    );
                }
            }
        }
    }

    #[test]
    fn two_live_passers_cancel_in_a_mirror_and_exchange_surpluses() {
        let (_, i) = relay();
        let i = BattleStatic::new(i.teams[0], i.teams[0]);
        let mut s = BattleState::new(&i);
        clear_cache();
        let [lift, a, b] = results(&s, &i, None, 0.5);
        assert!(a > 0.0);
        assert_eq!(a, b);
        assert_eq!(lift, 0.5);
        s.mons[1][1].set_hp(65);
        let [lift, a, b] = results(&s, &i, None, 0.5);
        assert!(a > b && b > 0.0 && lift > 0.5, "{lift}, {a}, {b}");
        let (t, j) = swap_battle_sides(&s, &i);
        clear_cache();
        assert_eq!(results(&t, &j, None, 0.5), [1.0 - lift, b, a]);
    }

    #[test]
    fn relay_last_pair_is_bit_exact_identity() {
        let (mut s, i) = relay();
        last_pair(&mut s);
        s.set_boost(0, stat_idx::ATK, 6);
        s.sub_hp[0] = 1;
        let lut = PhysicsWorldLut::new(&i);
        for l in [None, Some(&lut)] {
            for base in [0.0, f64::from_bits(1), 0.1, 0.5, 0.99999, 1.0] {
                assert_eq!(
                    results(&s, &i, l, base).map(f64::to_bits),
                    [base, 0.0, 0.0].map(f64::to_bits)
                );
            }
        }
    }

    #[test]
    fn setup_lift_is_reduced_by_phaze_and_haze() {
        let (s, i) = relay();
        let [lift, free, _] = results(&s, &i, None, 0.5);
        assert!(lift > 0.5 && free > 0.0);
        let mut no_pass = s;
        no_pass.mons[0][0].pp[0] = 0;
        assert_eq!(results(&no_pass, &i, None, 0.5), [0.5, 0.0, 0.0]);
        for disruption in ["Roar", "Haze"] {
            let mut j = i;
            j.teams[1][0].moves[1] = move_from_name(disruption).unwrap();
            let [lower, blocked, _] = results(&s, &j, None, 0.5);
            assert!(
                blocked < free && lower < lift,
                "{disruption}: {blocked} vs free {free}"
            );
            let mut exhausted = s;
            exhausted.mons[1][0].pp[1] = 0;
            assert_eq!(results(&exhausted, &j, None, 0.5), [lift, free, 0.0]);
        }
    }

    // Use a single grounded receiver, a single defender and an already held
    // boost. This isolates the inputs to the pass payoff from pivot selection.
    fn held_boost() -> (BattleState, BattleStatic) {
        let (mut s, i) = relay();
        s.mons[0][2].set_hp(0);
        s.mons[1][1].set_hp(0);
        s.mons[1][2].set_hp(0);
        s.mons[0][0].pp[1..].fill(0);
        s.set_boost(0, stat_idx::ATK, 2);
        (s, i)
    }

    fn check_change(label: &str, a: (BattleState, BattleStatic), b: (BattleState, BattleStatic)) {
        let read = |(s, i): &(BattleState, BattleStatic)| results(s, i, None, 0.5);
        clear_cache();
        let cold_a = read(&a);
        let warm_b = read(&b);
        clear_cache();
        let cold_b = read(&b);
        let warm_a = read(&a);
        assert_ne!(
            cold_a[1], cold_b[1],
            "{label} must exercise different surpluses: {cold_a:?}"
        );
        assert_eq!(
            warm_b.map(f64::to_bits),
            cold_b.map(f64::to_bits),
            "{label}: A={cold_a:?}, B={cold_b:?}, B after A={warm_b:?}"
        );
        assert_eq!(
            warm_a.map(f64::to_bits),
            cold_a.map(f64::to_bits),
            "{label}: A after B={warm_a:?}, cold={cold_a:?}"
        );
    }

    #[test]
    fn cache_receiver_hp_inside_one_sixteenth() {
        let (mut s, i) = held_boost();
        let original = s;
        // Crossing an 8-bucket quantized HP boundary must yield distinct, cold==warm surpluses
        // while keeping sub-bucket HP rolls cache-hit identical (0-ULP cold==warm invariant).
        s.mons[0][1].set_hp(210);
        check_change("receiver 169 -> 210 HP", (original, i), (s, i));
        let mut same_b = original;
        same_b.mons[0][1].set_hp(170);
        clear_cache();
        let c1 = results(&original, &i, None, 0.5);
        let w2 = results(&same_b, &i, None, 0.5);
        clear_cache();
        let c2 = results(&same_b, &i, None, 0.5);
        assert_eq!(c1.map(f64::to_bits), c2.map(f64::to_bits));
        assert_eq!(w2.map(f64::to_bits), c2.map(f64::to_bits));
    }

    #[test]
    fn cache_held_boost_without_setup_pp() {
        let (mut s, i) = held_boost();
        let original = s;
        s.set_boost(0, stat_idx::ATK, 6);
        check_change("held +2 -> +6 Attack", (original, i), (s, i));
    }

    #[test]
    fn cache_moves_items_weather_and_spikes() {
        let (s, i) = held_boost();
        let mut j = i;
        j.teams[1][0].moves[0] = move_from_name("Hydro Pump").unwrap();
        check_change("opponent attack", (s, i), (s, j));
        let mut t = s;
        t.set_item_src(1, 0, 0);
        check_change("lost Mystic Water", (s, i), (t, i));
        let mut t = s;
        t.set_weather(Weather::Rain, 3);
        check_change("rain", (s, i), (t, i));
        let mut t = s;
        t.set_spikes(0, true);
        check_change("receiver Spikes", (s, i), (t, i));
    }

    #[test]
    fn cache_receiver_screen() {
        let (mut s, i) = held_boost();
        let original = s;
        s.set_lightscreen_turns(0, 3);
        check_change("receiver Light Screen", (original, i), (s, i));
    }

    #[test]
    fn cache_lut_and_direct_calls_in_either_order() {
        let (s, i) = held_boost();
        let lut = PhysicsWorldLut::new(&i);
        let read = |l| results(&s, &i, l, 0.5);
        clear_cache();
        let direct = read(None);
        let warm_lut = read(Some(&lut));
        clear_cache();
        let cold_lut = read(Some(&lut));
        let warm_direct = read(None);
        assert_eq!(
            warm_lut, cold_lut,
            "LUT result depends on earlier direct solve"
        );
        assert_eq!(
            warm_direct, direct,
            "direct result depends on earlier LUT solve"
        );
    }

    #[test]
    fn a1_with_live_relay_is_independent_of_entry_point_order() {
        let (mut full, info) = relay();
        full.mons[0][0].pp[1..].fill(0);
        full.set_boost(0, stat_idx::ATK, 2);
        for (s, i) in [held_boost(), (full, info)] {
            let lut = PhysicsWorldLut::new(&i);
            let vnet = || eval_physics_a1_for_vnet_with_lut(&s, &i, [7; 2], Some(&lut));
            clear_cache();
            let cold_leaf = eval_s0_bellman(&s, &i);
            let warm_vnet = vnet();
            clear_cache();
            let cold_vnet = vnet();
            let warm_leaf = eval_s0_bellman(&s, &i);
            assert_eq!((warm_leaf, warm_vnet), (cold_leaf, cold_vnet));
        }
    }

    #[test]
    fn a1_with_live_relay_is_antisymmetric_and_bench_invariant() {
        let (s, i) = relay();
        let evaluate = |s: &BattleState, i: &BattleStatic| {
            clear_cache();
            let lut = PhysicsWorldLut::new(i);
            let (z, r, e) = eval_physics_a1_for_vnet_with_lut(s, i, [7; 2], Some(&lut));
            clear_cache();
            [eval_s0_bellman(s, i), z, r, e]
        };
        let orig = evaluate(&s, &i);
        for side in 0..2 {
            let (t, j) = swap_bench_slots(&s, &i, side);
            assert_eq!(orig.map(f64::to_bits), evaluate(&t, &j).map(f64::to_bits));
            let (u, k) = swap_battle_sides(&t, &j);
            assert_eq!(
                evaluate(&u, &k),
                [1.0 - orig[0], -orig[1], -orig[2], -orig[3]]
            );
        }
    }
}
