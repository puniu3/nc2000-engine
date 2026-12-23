//! Castle-exact (`castle-free`, `L_TURN = 0`) single-ruleset battle transition engine.
//!
//! Pure `step()` operating on `64 B` [`BattleState`] + `96 B` [`BattleStatic`] with external
//! [`BattleRng`] and ZST [`ObsSink`] hooks (`P1`/`K1`–`K3`).

use crate::dex_data::{
    type_is_physical, ItemData, ItemKind, MoveData, MoveEffect, SecKind, CASTLE_ACC_LUT,
    ITEM_BERSERKGENE, ITEM_FOCUSBAND, ITEM_LEFTOVERS, ITEM_NONE, ITEM_QUICKCLAW, ITEM_TABLE,
    MF_ALWAYS_HIT, MF_BYPASS_SUB, MF_CAN_SLEEP_TALK, MF_DEFROST, MF_DRAIN_HALF, MF_FAIL_ENCORE,
    MF_HIGH_CRIT, MF_IGNORE_IMMUNITY, MF_KINGS_ROCK, MF_MULTIHIT_2, MF_MULTIHIT_2_5,
    MF_PROTECTABLE, MF_RECOIL_QTR, MF_SLEEP_USABLE, MF_STOMP_2X, MOVE_NONE, MOVE_STRUGGLE,
    MOVE_TABLE, STAT_ITEM_LIGHT_BALL, STAT_ITEM_LUCKY_PUNCH, STAT_ITEM_METAL_POWDER,
    STAT_ITEM_STICK, STAT_ITEM_THICK_CLUB, TYPE_CHART, TYPE_FIGHTING, TYPE_FIRE, TYPE_FLYING,
    TYPE_GHOST, TYPE_GRASS, TYPE_GROUND, TYPE_ICE, TYPE_NONE, TYPE_NORMAL, TYPE_POISON, TYPE_ROCK,
    TYPE_STEEL, TYPE_WATER,
};
use crate::obs::{
    CantReason, HealSource, IndirectDmgSource, NoopObs, ObsSink, PubSideCond, PubVol,
};
use crate::rng::BattleRng;
use crate::state::{
    stat_idx, vol_flag, Action, ActionMask, BattleState, BattleStatic, Phase, Status, Weather,
    Winner, NEUTRAL_BOOSTS_TC,
};

/// Exact common denominator for Castle non-truncated speed (`LCM(1..=8) * 4 = 3360`).
const CASTLE_SPEED_DENOM: u32 = 3360;

/// Move execution flags passed together in a single word.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct MoveArgs(u32);

impl MoveArgs {
    #[inline(always)]
    const fn new(
        side: usize,
        move_slot: usize,
        moved_second: bool,
        is_struggle: bool,
        is_pursuit_switch: bool,
        called_by_sleeptalk: bool,
    ) -> Self {
        Self(
            ((side & 1) as u32)
                | (((move_slot & 3) as u32) << 1)
                | ((moved_second as u32) << 3)
                | ((is_struggle as u32) << 4)
                | ((is_pursuit_switch as u32) << 5)
                | ((called_by_sleeptalk as u32) << 6),
        )
    }

    #[inline(always)]
    const fn side(self) -> usize {
        (self.0 & 1) as usize
    }

    #[inline(always)]
    const fn move_slot(self) -> usize {
        ((self.0 >> 1) & 3) as usize
    }

    #[inline(always)]
    const fn moved_second(self) -> bool {
        (self.0 & (1 << 3)) != 0
    }

    #[inline(always)]
    const fn is_struggle(self) -> bool {
        (self.0 & (1 << 4)) != 0
    }

    #[inline(always)]
    const fn is_pursuit_switch(self) -> bool {
        (self.0 & (1 << 5)) != 0
    }

    #[inline(always)]
    const fn called_by_sleeptalk(self) -> bool {
        (self.0 & (1 << 6)) != 0
    }
}

/// Transient effects that do not need to survive a call to `step`.
#[derive(Default)]
struct TurnCtx {
    hurt_dmg: [u16; 2],
    hurt_cat: [u8; 2], // 0 = None, 1 = Physical, 2 = Special
    /// Bits: `0..=1` protect[s], `2..=3` endure[s], `4..=5` flinch[s], `6..=7` dbond_ko[s].
    flags: u8,
    /// `0` = None, `1` = side 0, `2` = side 1.
    self_ko_side: u8,
    recoil_ko_side: u8,
    rest_deferred_side: u8,
    /// `0` = None, `1` = side 0 dragged by Roar/Whirlwind, `2` = side 1 dragged (Spikes/BerserkGene run after `AfterMoveSelf`).
    phazed_side: u8,
    /// Bitmask (`bit 0` = side 0, `bit 1` = side 1) of Turn-Cut skipped active Rollout / Recharge locks (expire at EOT).
    turn_cut_skipped_mask: u8,
}

impl TurnCtx {
    const PROTECT: u8 = 1 << 0;
    const ENDURE: u8 = 1 << 2;
    const FLINCH: u8 = 1 << 4;
    const DBOND: u8 = 1 << 6;

    #[inline(always)]
    const fn has(&self, base: u8, side: usize) -> bool {
        (self.flags & (base << (side & 1))) != 0
    }

    #[inline(always)]
    fn set(&mut self, base: u8, side: usize) {
        self.flags |= base << (side & 1);
    }

    #[inline(always)]
    const fn dbond_mask(&self) -> u8 {
        self.flags >> 6
    }
}

/// Exact 32-bit fixed-point multipliers for Gen 2 stat boost stages `-6..=+6` (`2/8` .. `8/2`).
/// Verified exhaustively to match `(stored * (2+b)) >> 1` and `(stored * 2) / (2-b)` for all `stored in 1..=999`.
pub const BOOST_MUL_32: [u64; 13] = [
    0x0000_0000_4000_0000, // -6: 2/8 = 1/4
    0x0000_0000_4924_924A, // -5: ceil(2 * 2^32 / 7)
    0x0000_0000_5555_5556, // -4: ceil(2 * 2^32 / 6)
    0x0000_0000_6666_6667, // -3: ceil(2 * 2^32 / 5)
    0x0000_0000_8000_0000, // -2: 2/4 = 1/2
    0x0000_0000_AAAA_AAAB, // -1: ceil(2 * 2^32 / 3)
    0x0000_0001_0000_0000, //  0: 2/2 = 1
    0x0000_0001_8000_0000, // +1: 3/2
    0x0000_0002_0000_0000, // +2: 4/2
    0x0000_0002_8000_0000, // +3: 5/2
    0x0000_0003_0000_0000, // +4: 6/2
    0x0000_0003_8000_0000, // +5: 7/2
    0x0000_0004_0000_0000, // +6: 8/2
];

/// Branchless, division-free exact Gen 2 stat boost multiplier (`stored in 1..=999`, `boost in -6..=+6`).
#[inline(always)]
pub const fn apply_boost_stage(stored: i32, boost: i8) -> i32 {
    (((stored as u64) * BOOST_MUL_32[((boost + 6) as usize) & 15]) >> 32) as i32
}

/// Initialize a fresh Turn-1 battle from `&BattleStatic`, triggering Turn-0 lead Berserk Gene
/// in exact speed order (faster lead first, 50/50 speed tie via `rng.speed_tie()`).
pub fn init_battle<R: BattleRng>(info: &BattleStatic, rng: &mut R) -> BattleState {
    init_battle_obs(info, rng, &mut NoopObs)
}

/// Initialize battle state while emitting Turn-0 lead entry events (e.g. Berserk Gene) to `obs`.
pub fn init_battle_obs<R: BattleRng, O: ObsSink>(
    info: &BattleStatic,
    rng: &mut R,
    obs: &mut O,
) -> BattleState {
    let mut s = BattleState::new(info);
    if info.has_any_berserk_gene() {
        let spe0 = info.mon(0, 0).stat(stat_idx::SPE);
        let spe1 = info.mon(1, 0).stat(stat_idx::SPE);
        let bg0 = ITEM_TABLE[info.mon(0, 0).item as usize].kind == ItemKind::BerserkGene;
        let bg1 = ITEM_TABLE[info.mon(1, 0).item as usize].kind == ItemKind::BerserkGene;
        if bg0 && bg1 {
            let first = if spe0 != spe1 {
                (spe1 > spe0) as usize
            } else {
                rng.speed_tie() as usize
            };
            trigger_berserk_gene(&mut s, info, first, rng, obs);
            trigger_berserk_gene(&mut s, info, first ^ 1, rng, obs);
        } else if bg0 {
            trigger_berserk_gene(&mut s, info, 0, rng, obs);
        } else if bg1 {
            trigger_berserk_gene(&mut s, info, 1, rng, obs);
        }
    }
    s
}

/// Convenience wrapper for search rollouts with `NoopObs`.
#[inline(always)]
pub fn step_noop<R: BattleRng>(
    state: &mut BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    rng: &mut R,
) {
    let mut obs = NoopObs;
    step(state, info, actions, rng, &mut obs);
}

// =========================================================================
// Legal Actions (`ActionMask(u8)`, O(1))
// =========================================================================

#[inline(always)]
fn is_forced_struggle(state: &BattleState, side: usize) -> bool {
    let slot = state.active_idx(side);
    let mon = &state.mons[side][slot];
    if state.encore_turns(side) == 0 {
        // Unused move slots have `pp == 0`, so any non-zero PP byte guarantees a legal move!
        return u32::from_le_bytes(mon.pp) == 0;
    }
    mon.pp[state.encore_slot(side)] == 0
}

/// Legal actions for `side`. Waiting sides have an empty mask.
#[inline(always)]
pub fn legal_actions(state: &BattleState, _info: &BattleStatic, side: usize) -> ActionMask {
    let s = side & 1;
    let phase = state.phase();
    if phase != Phase::Normal {
        return legal_actions_switch_phase(state, s, phase);
    }

    if state.must_recharge(s) || state.rollout_cnt(s) > 0 {
        return ActionMask(1u8 << 4); // Action::FIGHT
    }

    let act_slot = state.active_idx(s);
    let mon = &state.mons[s][act_slot];
    let mut bits = if state.encore_turns(s) == 0 {
        let mb = ((mon.pp[0] != 0) as u8)
            | (((mon.pp[1] != 0) as u8) << 1)
            | (((mon.pp[2] != 0) as u8) << 2)
            | (((mon.pp[3] != 0) as u8) << 3);
        if mb == 0 { 1u8 << 4 } else { mb }
    } else {
        let es = state.encore_slot(s);
        if mon.pp[es & 3] > 0 {
            1u8 << (es & 3)
        } else {
            1u8 << 4
        }
    };

    if !state.has_vol(s, vol_flag::TRAPPED) {
        let alive = ((state.mons[s][0].is_alive() as u8) << 5)
            | ((state.mons[s][1].is_alive() as u8) << 6)
            | ((state.mons[s][2].is_alive() as u8) << 7);
        bits |= alive & !(1u8 << (5 + act_slot));
    }
    ActionMask(bits)
}

#[cold]
#[inline(never)]
fn legal_actions_switch_phase(state: &BattleState, s: usize, phase: Phase) -> ActionMask {
    let owes = match phase {
        Phase::ForceSwitchP1 | Phase::BatonPassP1 => s == 0,
        Phase::ForceSwitchP2 | Phase::BatonPassP2 => s == 1,
        Phase::ForceSwitchBoth => true,
        Phase::Done | Phase::Normal => false,
    };
    if !owes {
        return ActionMask::empty();
    }
    let act_slot = state.active_idx(s);
    let alive = ((state.mons[s][0].is_alive() as u8) << 5)
        | ((state.mons[s][1].is_alive() as u8) << 6)
        | ((state.mons[s][2].is_alive() as u8) << 7);
    ActionMask(alive & !(1u8 << (5 + act_slot)))
}

// =========================================================================
// Castle Math Primitives (Exact Speed x3360, Stats, Accuracy, Damage)
// =========================================================================

#[inline(always)]
pub const fn castle_speed_x3360(stored_spe: i32, boost: i8, is_paralyzed: bool) -> u32 {
    const CASTLE_SPE_MULT: [u32; 13] = [
        840, 960, 1120, 1344, 1680, 2240, 3360, 5040, 6720, 8400, 10080, 11760, 13440,
    ];
    let b = if boost < -6 {
        -6
    } else if boost > 6 {
        6
    } else {
        boost
    };
    let spe = if stored_spe < 1 { 1u64 } else { stored_spe as u64 };
    let raw = spe * (CASTLE_SPE_MULT[(b + 6) as usize] as u64);
    let max_val = (999 * CASTLE_SPEED_DENOM) as u64;
    let capped = if raw >= max_val {
        max_val as u32
    } else {
        raw as u32
    };
    if is_paralyzed {
        capped >> 2
    } else {
        capped
    }
}

#[inline(always)]
fn active_speed_x3360_hoisted(
    state: &BattleState,
    spec: &crate::state::MonStatic,
    side: usize,
    slot: usize,
) -> u32 {
    const CASTLE_SPE_MULT: [u32; 16] = [
        840, 960, 1120, 1344, 1680, 2240, 3360, 5040, 6720, 8400, 10080, 11760, 13440, 13440,
        13440, 13440,
    ];
    let stored = spec.stat(stat_idx::SPE).max(1) as u64;
    let b_raw = ((state.boosts_tc[side] >> 16) & 0xF) as usize;
    let raw = stored * (CASTLE_SPE_MULT[b_raw] as u64);
    let max_val = (999 * CASTLE_SPEED_DENOM) as u64;
    let capped = if raw >= max_val { max_val as u32 } else { raw as u32 };
    let is_par = (state.mons[side][slot].hp_status & (7 << 10)) == ((Status::Par as u16) << 10);
    capped >> ((is_par as u32) << 1)
}

#[inline(always)]
fn active_speed_x3360(state: &BattleState, info: &BattleStatic, side: usize) -> u32 {
    let slot = state.active_idx(side);
    active_speed_x3360_hoisted(state, info.mon(side, slot), side, slot)
}

/// Specialized offensive stat (`Atk` if `is_phys`, else `SpA`) — zero Screen/MetalPowder/Par checks
/// and reuses already-loaded `spec`, `att_item_kind`, and `sp_item_kind`!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn castle_atk_stat(
    state: &BattleState,
    side: usize,
    slot: usize,
    spec: &crate::state::MonStatic,
    is_phys: bool,
    ignore_boosts: bool,
    sp_item_kind: u8,
    item_kind: ItemKind,
) -> i32 {
    let stat = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
    let stored = spec.stat(stat);
    let eff_boost = if ignore_boosts { 0 } else { state.boost(side, stat) };
    let mut val = apply_boost_stage(stored, eff_boost);
    if sp_item_kind != 0 {
        if (is_phys && sp_item_kind == STAT_ITEM_THICK_CLUB && item_kind == ItemKind::ThickClub)
            || (!is_phys
                && sp_item_kind == STAT_ITEM_LIGHT_BALL
                && item_kind == ItemKind::LightBall)
        {
            val <<= 1;
        }
    }
    if val > 999 {
        val = 999;
    } else if val < 1 {
        val = 1;
    }
    if is_phys && !ignore_boosts && state.mons[side][slot].status() == Status::Brn {
        val >>= 1;
        if val < 1 {
            val = 1;
        }
    }
    val
}

/// Specialized defensive stat (`Def` if `is_phys`, else `SpD`) — zero ThickClub/LightBall/Burn/Par checks
/// and reuses already-loaded `spec` and `sp_item_kind`!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn castle_def_stat(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    slot: usize,
    spec: &crate::state::MonStatic,
    is_phys: bool,
    ignore_boosts: bool,
    sp_item_kind: u8,
) -> i32 {
    let stat = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
    let stored = spec.stat(stat);
    let eff_boost = if ignore_boosts { 0 } else { state.boost(side, stat) };
    let mut val = apply_boost_stage(stored, eff_boost);
    if sp_item_kind == STAT_ITEM_METAL_POWDER
        && ITEM_TABLE[state.mon_item_fast(info, side, slot, spec.item) as usize].kind
            == ItemKind::MetalPowder
    {
        val += val >> 1;
    }
    if !ignore_boosts {
        let screen = if is_phys {
            state.reflect_turns(side) > 0
        } else {
            state.lightscreen_turns(side) > 0
        };
        val <<= screen as u32;
    }
    if val > 999 {
        999
    } else if val < 1 {
        1
    } else {
        val
    }
}

#[inline(always)]
fn castle_stat(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    stat: usize,
    unboosted: bool,
    unmodified: bool,
    allow_species_item: bool,
) -> i32 {
    let slot = state.active_idx(side);
    let spec = info.mon(side, slot);
    let stored = spec.stat(stat);
    let eff_boost = if unboosted { 0 } else { state.boost(side, stat) };

    let mut val = apply_boost_stage(stored, eff_boost);

    if allow_species_item {
        let sp_item = spec.species_data().stat_item_kind;
        if sp_item != 0 {
            let item_kind = state.mon_item_data(info, side, slot).kind;
            if (sp_item == STAT_ITEM_THICK_CLUB
                && item_kind == ItemKind::ThickClub
                && stat == stat_idx::ATK)
                || (sp_item == STAT_ITEM_LIGHT_BALL
                    && item_kind == ItemKind::LightBall
                    && stat == stat_idx::SPA)
            {
                val <<= 1;
            } else if sp_item == STAT_ITEM_METAL_POWDER
                && item_kind == ItemKind::MetalPowder
                && (stat == stat_idx::DEF || stat == stat_idx::SPD)
            {
                val += val >> 1;
            }
        }
    }

    if !unboosted {
        if (stat == stat_idx::DEF && state.reflect_turns(side) > 0)
            || (stat == stat_idx::SPD && state.lightscreen_turns(side) > 0)
        {
            val <<= 1;
        }
    }

    if val > 999 {
        val = 999;
    } else if val < 1 {
        val = 1;
    }

    // Castle #20: Burn/Par penalties always apply regardless of boosts/Haze.
    let st = state.mons[side][slot].status();
    if stat == stat_idx::SPE && st == Status::Par {
        val >>= 2;
    }
    if stat == stat_idx::ATK && !unmodified && st == Status::Brn {
        val >>= 1;
    }

    if val < 1 {
        1
    } else {
        val
    }
}

#[inline(always)]
pub fn type_effectiveness(move_type: u8, def_t1: u8, def_t2: u8, foresight: bool) -> (i8, bool) {
    // `TYPE_CHART[TYPE_NONE][*]` and `TYPE_CHART[*][TYPE_NONE]` are all `0` -> 100% branchless!
    let row = &TYPE_CHART[(move_type & 31) as usize];
    let mut e1 = row[(def_t1 & 31) as usize];
    let mut e2 = row[(def_t2 & 31) as usize];
    if foresight && (move_type == TYPE_NORMAL || move_type == TYPE_FIGHTING) {
        if def_t1 == TYPE_GHOST {
            e1 = 0;
        }
        if def_t2 == TYPE_GHOST {
            e2 = 0;
        }
    }
    if e1 == -128 || e2 == -128 {
        return (0, true);
    }
    (e1 + e2, false)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn castle_damage_base(
    level: i32,
    base_power: i32,
    mut atk: i32,
    mut def: i32,
    is_physical: bool,
    is_selfdestruct: bool,
    is_crit: bool,
    has_type_boost_item: bool,
    weather: Weather,
    move_type: u8,
    is_stab: bool,
    type_mod: i8,
    is_immune: bool,
    rollout_mult: i32,
    extra_mult: i32,
) -> i32 {
    if is_immune || base_power <= 0 {
        return 0;
    }
    // Castle #19 (`Probe 12E2`): Explosion / Self-Destruct halves Defense BEFORE >= 256 / 4.
    if is_selfdestruct && is_physical {
        def = (def >> 1).max(1);
    }
    let big_sh = (((atk | def) >= 256) as u32) << 1;
    atk = (atk >> big_sh).max(1);
    def = (def >> big_sh).max(1);

    let lvl_factor = ((level * 2) / 5 + 2) as u32;
    let mut dmg = (((lvl_factor * (base_power as u32) * (atk as u32)) / (def as u32)) / 50) as i32;
    dmg <<= is_crit as u32;
    if has_type_boost_item {
        dmg += dmg / 10;
    }
    if extra_mult > 1 {
        dmg *= extra_mult;
    }
    dmg = dmg.clamp(0, 997) + 2;
    // Castle #26 (`Probe 12E2`): Rollout multiplier applied AFTER +2.
    if rollout_mult > 1 {
        dmg *= rollout_mult;
    }
    if weather != Weather::None {
        match weather {
            Weather::Rain => {
                if move_type == TYPE_WATER {
                    dmg += dmg >> 1;
                } else if move_type == TYPE_FIRE {
                    dmg >>= 1;
                }
            }
            Weather::Sun => {
                if move_type == TYPE_FIRE {
                    dmg += dmg >> 1;
                } else if move_type == TYPE_WATER {
                    dmg >>= 1;
                }
            }
            _ => {}
        }
    }
    dmg += (dmg >> 1) & -(is_stab as i32);
    let sh_l = type_mod.max(0) as u32;
    let sh_r = (-type_mod.min(0)) as u32;
    (dmg << sh_l) >> sh_r
}

#[inline(always)]
pub fn apply_castle_roll(base_dmg: i32, roll: u32) -> i32 {
    if base_dmg <= 0 {
        return 0;
    }
    // Exact division by 255: `(base_dmg * roll) / 255` via reciprocal multiply.
    let num = (base_dmg as u64) * (roll as u64);
    ((num * 0x808081) >> 31) as i32
}

/// Exact single-hit damage bounds `(min_nocrit_217, max_nocrit_255, max_crit_255)` for clean
/// damaging moves using the exact `step()` damage pipeline (`0`-ULP parity).
///
/// Returns `None` for variable-hit/dynamic/status moves (`SuperFang`, `Psywave`, `Counter`,
/// `MirrorCoat`, `Magnitude`, `Present`, `BeatUp`, `Rollout`, `ReversalFlail`, multi-hit, etc.).
/// When `ignore_def_screens` is true, defender Reflect/Light Screen are treated as expired
/// (conservative upper bound for multi-turn worst-case incoming damage).
pub fn exact_single_hit_bounds(
    state: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    move_id: u8,
    ignore_def_screens: bool,
    weather_override: Option<Weather>,
) -> Option<(u16, u16, u16)> {
    let foe = att_side ^ 1;
    let att_slot = state.active_idx(att_side);
    let def_slot = state.active_idx(foe);
    let att_spec = info.mon(att_side, att_slot);
    let def_spec = info.mon(foe, def_slot);
    if move_id == MOVE_NONE {
        return None;
    }
    let mdata = &MOVE_TABLE[move_id as usize];
    if mdata.category == 0 {
        return None;
    }
    if (mdata.flags & (MF_MULTIHIT_2 | MF_MULTIHIT_2_5)) != 0 {
        return None;
    }
    if matches!(
        mdata.effect,
        MoveEffect::SuperFang
            | MoveEffect::Psywave
            | MoveEffect::Counter
            | MoveEffect::MirrorCoat
            | MoveEffect::Magnitude
            | MoveEffect::Present
            | MoveEffect::BeatUp
            | MoveEffect::Rollout
            | MoveEffect::ReversalFlail
            | MoveEffect::Pursuit
    ) {
        return None;
    }

    let is_struggle = move_id == MOVE_STRUGGLE;
    let move_type = if is_struggle {
        // Castle #42: Struggle gets Normal STAB & Pink/Polkadot Bow while hitting neutrally!
        TYPE_NORMAL
    } else {
        att_spec.move_type(mdata)
    };
    let is_phys = if is_struggle {
        true
    } else {
        type_is_physical(move_type)
    };
    let def_sp = def_spec.species_data();
    let (type_mod, is_immune) = if is_struggle || (mdata.flags & MF_IGNORE_IMMUNITY) != 0 {
        (0, false)
    } else {
        type_effectiveness(move_type, def_sp.type1, def_sp.type2, state.has_foresight(foe))
    };
    if is_immune {
        return Some((0, 0, 0));
    }

    if mdata.effect == MoveEffect::FixedDmg {
        let d = mdata.effect_param as u16;
        return Some((d, d, d));
    }
    if mdata.effect == MoveEffect::LevelDmg {
        let d = att_spec.level() as u16;
        return Some((d, d, d));
    }

    let bp_val: i32 = match mdata.effect {
        MoveEffect::HiddenPower => att_spec.hp_power as i32,
        MoveEffect::Return | MoveEffect::Frustration => 102,
        _ => mdata.power as i32,
    };
    if bp_val <= 0 {
        return Some((0, 0, 0));
    }

    let att_item = state.mon_item_data(info, att_side, att_slot);
    let att_sp = att_spec.species_data();
    let has_type_item = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == move_type;
    let is_stab = move_type != TYPE_NONE && (att_sp.type1 == move_type || att_sp.type2 == move_type);
    let extra_mult =
        if (mdata.flags & MF_STOMP_2X) != 0 && state.has_vol(foe, vol_flag::MINIMIZE) {
            2
        } else {
            1
        };
    let weather = weather_override.unwrap_or_else(|| state.weather());
    let is_boom = mdata.effect == MoveEffect::SelfDestruct;

    let atk_stat_i = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
    let def_stat_i = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
    let def_b = state.boost(foe, def_stat_i);
    let atk_b = state.boost(att_side, atk_stat_i);

    let eval_base = |is_crit: bool| -> i32 {
        let ignore_boosts = is_crit && def_b >= atk_b;
        let atk = castle_atk_stat(
            state,
            att_side,
            att_slot,
            att_spec,
            is_phys,
            ignore_boosts,
            att_sp.stat_item_kind,
            att_item.kind,
        );
        let mut def = castle_def_stat(
            state,
            info,
            foe,
            def_slot,
            def_spec,
            is_phys,
            ignore_boosts || ignore_def_screens,
            def_sp.stat_item_kind,
        );
        // When `ignore_def_screens && !ignore_boosts`, keep defender's stat boosts & Metal Powder
        // while dropping Reflect/LightScreen.
        if ignore_def_screens && !ignore_boosts {
            let mut val = apply_boost_stage(def_spec.stat(def_stat_i), def_b);
            if def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER
                && ITEM_TABLE[state.mon_item_fast(info, foe, def_slot, def_spec.item) as usize]
                    .kind
                    == ItemKind::MetalPowder
            {
                val += val >> 1;
            }
            def = val.clamp(1, 999);
        }
        castle_damage_base(
            att_spec.level() as i32,
            bp_val,
            atk,
            def,
            is_phys,
            is_boom,
            is_crit,
            has_type_item,
            weather,
            move_type,
            is_stab,
            type_mod,
            false,
            1,
            extra_mult,
        )
    };

    let base_nc = eval_base(false);
    let base_cr = eval_base(true);
    let min_nc = apply_castle_roll(base_nc, 217).clamp(0, 9999) as u16;
    let max_nc = apply_castle_roll(base_nc, 255).clamp(0, 9999) as u16;
    let max_cr = apply_castle_roll(base_cr, 255).clamp(0, 9999) as u16;
    Some((min_nc, max_nc, max_cr))
}

#[inline(always)]
fn castle_accuracy_threshold(
    acc_idx: u8,
    mut acc_boost: i8,
    mut eva_boost: i8,
    foresight: bool,
    brightpowder: bool,
) -> u8 {
    if acc_idx == 0 {
        return 255;
    }
    if acc_idx == 10 && acc_boost == 0 && eva_boost == 0 && !brightpowder {
        return 255;
    }
    if foresight {
        if acc_boost < eva_boost {
            acc_boost = 0;
            eva_boost = 0;
        } else if eva_boost > 0 {
            eva_boost = 0;
        }
    }
    let mut t = CASTLE_ACC_LUT[(acc_idx.wrapping_sub(1) & 15) as usize]
        [((acc_boost + 6) & 15) as usize][((eva_boost + 6) & 15) as usize];
    if brightpowder {
        t = t.saturating_sub(20).max(1);
    }
    t
}

#[inline(always)]
fn crit_stage_num_den(stage: u8) -> (u32, u32) {
    match stage {
        0 => (17, 256),
        1 => (32, 256),
        2 => (64, 256),
        3 => (85, 256),
        _ => (128, 256),
    }
}

// =========================================================================
// Main Turn Step (`step`)
// =========================================================================

#[inline]
pub fn step<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    rng: &mut R,
    obs: &mut O,
) {
    let phase = state.phase();
    if phase != Phase::Normal {
        if phase != Phase::Done {
            step_switch_phase(state, info, actions, rng, obs);
        }
        return;
    }

    let mut ctx = TurnCtx::default();
    // Skip RMW on `items_field` when mid-turn bits are already clean (~95% of turns!).
    if (state.items_field & (0xFF << 23)) != (6u32 << 23) {
        state.items_field = (state.items_field & !(0xFF << 23)) | (6u32 << 23);
    }

    // Clear stale perish_caster bits only if set and neither active has Perish Song.
    if ((state.side_ctrl[0] | state.side_ctrl[1]) & (1 << 15)) != 0
        && ((state.active_vol[0] | state.active_vol[1]) & (7 << 8)) == 0
    {
        state.side_ctrl[0] &= !(1 << 15);
        state.side_ctrl[1] &= !(1 << 15);
    }

    // Branchless switch detection (zero unpredictable `&&` branches, zero stack arrays!).
    let sw0 = (actions[0].0.wrapping_sub(5) < 3)
        & ((state.side_ctrl[0] & (1 << 14)) == 0)
        & ((state.active_vol[0] & (7 << 16)) == 0);
    let sw1 = (actions[1].0.wrapping_sub(5) < 3)
        & ((state.side_ctrl[1] & (1 << 14)) == 0)
        & ((state.active_vol[1] & (7 << 16)) == 0);

    let has_qc = if info.has_any_quick_claw() {
        let s0 = state.active_idx(0);
        let s1 = state.active_idx(1);
        [
            ITEM_TABLE[state.mon_item_fast(info, 0, s0, info.mon(0, s0).item) as usize].kind
                == ItemKind::QuickClaw,
            ITEM_TABLE[state.mon_item_fast(info, 1, s1, info.mon(1, s1).item) as usize].kind
                == ItemKind::QuickClaw,
        ]
    } else {
        [false, false]
    };
    let qc = rng.quick_claw_pair(has_qc[0], has_qc[1]);

    if !sw0 && !sw1 {
        // Move-vs-Move fast path (~65% of all Castle turns): hoist active slots/specs once!
        let act0 = state.active_idx(0);
        let act1 = state.active_idx(1);
        let spec0 = info.mon(0, act0);
        let spec1 = info.mon(1, act1);
        let normal_ctrl = ((state.side_ctrl[0] | state.side_ctrl[1]) & (1 << 14)) == 0
            && ((state.active_vol[0] | state.active_vol[1]) & ((7 << 3) | (7 << 16))) == 0;
        let (fstr0, fstr1, slot0, slot1, p0, p1) = if normal_ctrl {
            let f0 = u32::from_le_bytes(state.mons[0][act0].pp) == 0;
            let f1 = u32::from_le_bytes(state.mons[1][act1].pp) == 0;
            let s0 = (actions[0].0 & 3) as usize;
            let s1 = (actions[1].0 & 3) as usize;
            let pr0 = if f0 { 0 } else { MOVE_TABLE[spec0.moves[s0] as usize].priority };
            let pr1 = if f1 { 0 } else { MOVE_TABLE[spec1.moves[s1] as usize].priority };
            (f0, f1, s0, s1, pr0, pr1)
        } else {
            let f0 = is_forced_struggle(state, 0);
            let f1 = is_forced_struggle(state, 1);
            let s0 = if state.rollout_cnt(0) > 0 {
                state.rollout_slot(0)
            } else if actions[0].0 < 4 {
                actions[0].0 as usize
            } else {
                0
            };
            let s1 = if state.rollout_cnt(1) > 0 {
                state.rollout_slot(1)
            } else if actions[1].0 < 4 {
                actions[1].0 as usize
            } else {
                0
            };
            let pr0 = move_priority(state, info, 0, actions[0], f0);
            let pr1 = move_priority(state, info, 1, actions[1], f1);
            (f0, f1, s0, s1, pr0, pr1)
        };
        let first = if p0 != p1 {
            (p1 > p0) as usize
        } else if qc[0] != qc[1] {
            qc[1] as usize
        } else if qc[0] {
            rng.speed_tie() as usize
        } else {
            let sp0 = active_speed_x3360_hoisted(state, spec0, 0, act0);
            let sp1 = active_speed_x3360_hoisted(state, spec1, 1, act1);
            if sp0 == sp1 {
                rng.speed_tie() as usize
            } else {
                (sp1 > sp0) as usize
            }
        };
        let second = first ^ 1;
        let slot_f = if first == 0 { slot0 } else { slot1 };
        let slot_s = if first == 0 { slot1 } else { slot0 };
        let fstr_f = if first == 0 { fstr0 } else { fstr1 };
        let fstr_s = if first == 0 { fstr1 } else { fstr0 };

        // Step 1: first mover.
        if p0 == p1 && qc[first] {
            obs.on_activate_item(first, ITEM_QUICKCLAW);
        }
        exec_move(
            state,
            info,
            &mut ctx,
            MoveArgs::new(first, slot_f, false, fstr_f, false, false),
            rng,
            obs,
        );

        let p_after1 = state.phase();
        if p_after1 != Phase::Normal {
            if matches!(p_after1, Phase::BatonPassP1 | Phase::BatonPassP2) {
                let act_s = if first == 0 { actions[1] } else { actions[0] };
                let pm = if state.rollout_cnt(second) > 0 {
                    state.rollout_slot(second) as u8
                } else if fstr_s {
                    4u8
                } else if state.must_recharge(second) {
                    5u8
                } else if act_s.0 < 4 {
                    act_s.0
                } else {
                    4u8
                };
                state.set_pending_move(pm);
                state.set_bp_pursuit(true);
                if ctx.rest_deferred_side != 0 {
                    state.set_rest_deferred(true);
                }
                return;
            }
        } else if state.active_mon(0).is_alive() && state.active_mon(1).is_alive() {
            // Step 2: second mover (Castle #3 Turn-Cut skips if either active fainted!).
            if p0 == p1 && qc[second] {
                obs.on_activate_item(second, ITEM_QUICKCLAW);
            }
            exec_move(
                state,
                info,
                &mut ctx,
                MoveArgs::new(second, slot_s, true, fstr_s, false, false),
                rng,
                obs,
            );
            if ctx.rest_deferred_side != 0 {
                let rs = (ctx.rest_deferred_side - 1) as usize;
                ctx.rest_deferred_side = 0;
                check_status_berry_castle(state, info, rs, obs);
            }
            if matches!(state.phase(), Phase::BatonPassP1 | Phase::BatonPassP2) {
                return;
            }
        } else {
            // Turn-Cut skipped second mover: any active Rollout or Hyper Beam Recharge lock
            // expires at EOT instead of persisting to the next turn.
            if state.active_mon(second).is_alive()
                && (state.rollout_cnt(second) > 0 || state.must_recharge(second))
            {
                ctx.turn_cut_skipped_mask |= 1u8 << second;
            }
        }
    } else if step_with_switch(state, info, actions, sw0, sw1, qc, &mut ctx, rng, obs) {
        return;
    }

    // Flush deferred first-mover Rest berry if second mover didn't execute.
    if ctx.rest_deferred_side != 0 {
        let rs = (ctx.rest_deferred_side - 1) as usize;
        ctx.rest_deferred_side = 0;
        check_status_berry_castle(state, info, rs, obs);
    }

    if !state.active_mon(0).is_alive() || !state.active_mon(1).is_alive() {
        check_faints(state, info, &ctx, rng, obs);
    }

    if state.phase() == Phase::Normal {
        exec_residuals_castle(state, info, &ctx, rng, obs);
        if state.phase() == Phase::Normal {
            obs.on_upkeep();
            state.inc_turn();
            obs.on_turn(state.turn());
        } else if !state.is_done() {
            state.set_residuals_done(true);
        }
    } else if !state.is_done() && ctx.turn_cut_skipped_mask != 0 {
        // Stash Turn-Cut Rollout/Recharge expiry across ForceSwitch in the unused `pending_move` bits (0..=3).
        state.set_pending_move(ctx.turn_cut_skipped_mask);
    }
}

/// Out-of-line handler for turns where at least one side is manually switching (~35% of turns).
/// Returns `true` if Baton Pass paused the turn mid-way.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_with_switch<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    sw0: bool,
    sw1: bool,
    qc: [bool; 2],
    ctx: &mut TurnCtx,
    rng: &mut R,
    obs: &mut O,
) -> bool {
    let fstr0 = !sw0 && is_forced_struggle(state, 0);
    let fstr1 = !sw1 && is_forced_struggle(state, 1);
    let first = if sw0 != sw1 {
        sw1 as usize
    } else if qc[0] != qc[1] {
        qc[1] as usize
    } else if qc[0] {
        rng.speed_tie() as usize
    } else {
        let s0 = active_speed_x3360(state, info, 0);
        let s1 = active_speed_x3360(state, info, 1);
        if s0 == s1 {
            rng.speed_tie() as usize
        } else {
            (s1 > s0) as usize
        }
    };
    let second = first ^ 1;
    let sw_mask = (sw0 as u8) | ((sw1 as u8) << 1);
    let fstr_mask = (fstr0 as u8) | ((fstr1 as u8) << 1);
    let mut consumed_mask = 0u8;

    for step_i in 0..2 {
        let actor = if step_i == 0 { first } else { second };
        if state.is_done() {
            break;
        }
        if (consumed_mask & (1 << actor)) != 0 {
            continue;
        }
        if step_i == 1 && (!state.active_mon(0).is_alive() || !state.active_mon(1).is_alive()) {
            if state.active_mon(actor).is_alive()
                && (state.rollout_cnt(actor) > 0 || state.must_recharge(actor))
            {
                ctx.turn_cut_skipped_mask |= 1u8 << actor;
            }
            break;
        }
        let act = if actor == 0 { actions[0] } else { actions[1] };
        if (sw_mask & (1 << actor)) != 0 {
            let foe = actor ^ 1;
            let foe_act = if foe == 0 { actions[0] } else { actions[1] };
            let foe_can_pursuit = (consumed_mask & (1 << foe)) == 0
                && (sw_mask & (1 << foe)) == 0
                && (fstr_mask & (1 << foe)) == 0
                && state.active_mon(foe).is_alive()
                && !state.must_recharge(foe)
                && state.rollout_cnt(foe) == 0
                && {
                    let f_slot = resolve_move_slot(state, info, foe, foe_act);
                    let f_mon = info.mon(foe, state.active_idx(foe));
                    MOVE_TABLE[f_mon.moves[f_slot & 3] as usize].effect == MoveEffect::Pursuit
                };
            if foe_can_pursuit {
                consumed_mask |= 1 << foe;
                if exec_pursuit_intercept(state, info, actor, foe, foe_act, ctx, rng, obs) {
                    break;
                }
            }
            let target = act.switch_target().min(2);
            exec_switch(state, info, actor, target, SwitchKind::Manual, rng, obs);
        } else {
            let eff_slot = if state.rollout_cnt(actor) > 0 {
                state.rollout_slot(actor)
            } else if act.0 < 4 {
                act.0 as usize
            } else {
                0
            };
            exec_move(
                state,
                info,
                ctx,
                MoveArgs::new(
                    actor,
                    eff_slot,
                    step_i == 1,
                    (fstr_mask & (1 << actor)) != 0,
                    false,
                    false,
                ),
                rng,
                obs,
            );
            if step_i == 1 && ctx.rest_deferred_side != 0 {
                let rs = (ctx.rest_deferred_side - 1) as usize;
                ctx.rest_deferred_side = 0;
                check_status_berry_castle(state, info, rs, obs);
            }
            if matches!(state.phase(), Phase::BatonPassP1 | Phase::BatonPassP2) {
                return true;
            }
        }
    }
    false
}

#[cold]
#[inline(never)]
fn step_switch_phase<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    rng: &mut R,
    obs: &mut O,
) {
    let phase = state.phase();
    let mut ctx = TurnCtx::default();
    let is_bp_p1 = phase == Phase::BatonPassP1;
    let is_bp_p2 = phase == Phase::BatonPassP2;
    let both_forced = phase == Phase::ForceSwitchBoth;
    if !is_bp_p1 && !is_bp_p2 {
        let stashed = state.pending_move();
        if stashed < 4 {
            ctx.turn_cut_skipped_mask = stashed;
            state.set_pending_move(6);
        }
    }

    let owes = [
        matches!(phase, Phase::ForceSwitchP1 | Phase::ForceSwitchBoth | Phase::BatonPassP1),
        matches!(phase, Phase::ForceSwitchP2 | Phase::ForceSwitchBoth | Phase::BatonPassP2),
    ];

    state.set_phase(Phase::Normal);
    for side in 0..2 {
        if owes[side] {
            let act = actions[side];
            let target = if act.is_switch() {
                act.switch_target().min(2)
            } else {
                first_alive_bench(state, side).unwrap_or(state.active_idx(side))
            };
            let kind = if (side == 0 && is_bp_p1) || (side == 1 && is_bp_p2) {
                SwitchKind::BatonPass
            } else {
                SwitchKind::FaintReplace
            };
            if state.mons[side][target].is_alive() && target != state.active_idx(side) {
                exec_switch(state, info, side, target, kind, rng, obs);
            }
        }
    }

    // Track whether a Baton Pass receiver fainted on switch-in (Spikes / psn / brn):
    // Castle Turn-Cut ALWAYS cancels the pending second mover even if sole-bench auto-switch
    // immediately replaces the fainted receiver and returns phase to `Normal`!
    let bp_receiver_fainted = (is_bp_p1 && !state.active_mon(0).is_alive())
        || (is_bp_p2 && !state.active_mon(1).is_alive());

    if both_forced && !state.active_mon(0).is_alive() && !state.active_mon(1).is_alive() {
        if state.alive_count(0) == 0 && state.alive_count(1) == 0 {
            state.set_winner(Winner::Tie);
            obs.on_winner(Winner::Tie);
            return;
        }
    }

    check_faints(state, info, &ctx, rng, obs);

    // If Baton Pass receiver fainted on switch-in, Turn-Cut cancels the pending 2nd mover!
    if bp_receiver_fainted {
        let second = if is_bp_p1 { 1 } else { 0 };
        if state.active_mon(second).is_alive()
            && (state.rollout_cnt(second) > 0 || state.must_recharge(second))
        {
            ctx.turn_cut_skipped_mask |= 1u8 << second;
        }
        state.set_pending_move(6);
        state.set_bp_pursuit(false);
    }
    if state.phase() != Phase::Normal {
        if !is_bp_p1 && !is_bp_p2 {
            if ctx.turn_cut_skipped_mask != 0 {
                state.set_pending_move(ctx.turn_cut_skipped_mask);
            }
        } else {
            state.set_pending_move(6);
            state.set_bp_pursuit(false);
            if ctx.turn_cut_skipped_mask != 0 {
                state.set_pending_move(ctx.turn_cut_skipped_mask);
            }
        }
        return;
    }

    // Resume second mover's pending move after mid-turn `BATONN` switch!
    let pm = state.pending_move();
    if (is_bp_p1 || is_bp_p2) && !bp_receiver_fainted && !state.is_done() && state.phase() == Phase::Normal && pm < 6 {
        let bp_side = if is_bp_p1 { 0 } else { 1 };
        let second = bp_side ^ 1;
        state.set_pending_move(6);
        let forced_str = pm == 4 || is_forced_struggle(state, second);
        let m_slot = if state.rollout_cnt(second) > 0 {
            state.rollout_slot(second)
        } else if pm < 4 {
            pm as usize
        } else {
            0
        };
        exec_move(
            state,
            info,
            &mut ctx,
            MoveArgs::new(second, m_slot, true, forced_str, false, false),
            rng,
            obs,
        );
        state.set_bp_pursuit(false);
        if state.rest_deferred() {
            state.set_rest_deferred(false);
            check_status_berry_castle(state, info, bp_side, obs);
        }
        if matches!(state.phase(), Phase::BatonPassP1 | Phase::BatonPassP2) {
            return;
        }
        check_faints(state, info, &ctx, rng, obs);
    }

    if !state.is_done() && state.phase() == Phase::Normal {
        if !state.residuals_done() {
            state.set_residuals_done(true);
            exec_residuals_castle(state, info, &ctx, rng, obs);
        }
        if !state.is_done() && state.phase() == Phase::Normal {
            state.set_residuals_done(false);
            obs.on_upkeep();
            state.inc_turn();
            obs.on_turn(state.turn());
        }
    }
}

#[inline(always)]
fn first_alive_bench(state: &BattleState, side: usize) -> Option<usize> {
    let act = state.active_idx(side);
    for s in 0..3 {
        if s != act && state.mons[side][s].is_alive() {
            return Some(s);
        }
    }
    None
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_pursuit_intercept<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    actor: usize,
    foe: usize,
    foe_act: Action,
    ctx: &mut TurnCtx,
    rng: &mut R,
    obs: &mut O,
) -> bool {
    let p_slot = resolve_move_slot(state, info, foe, foe_act);
    // Slower Pursuit clears switching target's Destiny Bond before striking.
    if state.has_vol(actor, vol_flag::DESTINY_BOND) {
        let s_foe = active_speed_x3360(state, info, foe);
        let s_act = active_speed_x3360(state, info, actor);
        let foe_slower = s_foe < s_act || (s_foe == s_act && rng.speed_tie());
        if foe_slower {
            state.clear_vol(actor, vol_flag::DESTINY_BOND);
        }
    }
    exec_move(
        state,
        info,
        ctx,
        MoveArgs::new(foe, p_slot, false, false, true, false),
        rng,
        obs,
    );
    !state.active_mon(actor).is_alive()
}

// =========================================================================
// Turn Order Sorting (Exact Castle x3360 Speed + Priority + Quick Claw)
// =========================================================================

#[inline(always)]
fn move_priority(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    act: Action,
    forced_str: bool,
) -> i8 {
    if forced_str || state.must_recharge(side) || state.rollout_cnt(side) > 0 {
        return 0;
    }
    let slot = resolve_move_slot(state, info, side, act);
    let mon = info.mon(side, state.active_idx(side));
    MOVE_TABLE[mon.moves[slot & 3] as usize].priority
}

#[inline(always)]
fn resolve_move_slot(state: &BattleState, _info: &BattleStatic, side: usize, act: Action) -> usize {
    if state.rollout_cnt(side) > 0 {
        return state.rollout_slot(side);
    }
    if state.encore_turns(side) > 0 {
        return state.encore_slot(side);
    }
    (act.0 & 3) as usize
}

// =========================================================================
// Switching & Entry Hazards
// =========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwitchKind {
    Manual,
    BatonPass,
    FaintReplace,
    Phaze,
}

fn exec_switch<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    target_slot: usize,
    kind: SwitchKind,
    rng: &mut R,
    obs: &mut O,
) {
    let bp = kind == SwitchKind::BatonPass;
    let foe = side ^ 1;

    if bp {
        // Preserve boosts & Castle #14 toxic residualdmg counter (clear if receiver is Slp/Fnt),
        // sub_hp, BATON_PASS_MASK volatiles, mist, foresight.
        let kept_tc = state.toxic_counter(side);
        let kept_vol = (state.active_vol[side] & vol_flag::BATON_PASS_MASK) | (4u32 << 13);
        state.active_vol[side] = kept_vol;
        state.set_must_recharge(side, false);
        let target_st = state.mons[side][target_slot].status();
        if matches!(target_st, Status::Slp | Status::Fnt) {
            state.set_toxic_counter(side, 0);
        } else {
            state.set_toxic_counter(side, kept_tc);
        }
    } else {
        state.boosts_tc[side] = NEUTRAL_BOOSTS_TC;
        state.sub_hp[side] = 0;
        state.active_vol[side] = 4u32 << 13; // last_move_slot = 4 (None)
        state.set_must_recharge(side, false);
        state.set_mist(side, false);
        state.set_foresight(side, false);
        // Non-BP switch releases foe's Mean Look / Spider Web trap and Castle Foresight.
        state.clear_vol(foe, vol_flag::TRAPPED);
        state.set_foresight(foe, false);
    }

    if kind != SwitchKind::FaintReplace {
        state.clear_vol(foe, vol_flag::DESTINY_BOND);
    }
    // Castle #54③: switching out (including Baton Pass) clears Foresight cast on foe.
    state.set_foresight(foe, false);
    state.clear_vol(foe, vol_flag::ATTRACT);
    state.set_locked_first_hit_recv(foe, false);
    state.set_locked_first_hit_recv(side, false);
    // Gen 2 `run_switch`: any switch clears `last_move` (Spite) on BOTH actives while preserving `Encore`.
    state.set_vol(foe, vol_flag::SPITE_CLEARED);
    state.clear_vol(side, vol_flag::SPITE_CLEARED);

    state.set_active_idx(side, target_slot);

    // Gen 2: Toxic converts to regular Poison on switch-in.
    if state.mons[side][target_slot].status() == Status::Tox {
        state.mons[side][target_slot].set_status(Status::Psn);
    }
    obs.on_switch_ex(
        side,
        target_slot,
        kind == SwitchKind::Phaze,
        state.mons[side][target_slot].hp(),
        state.mons[side][target_slot].status() as u8,
    );

    // Roar / Whirlwind (`SwitchKind::Phaze`): in Gen 2 Castle, the phazer's `AfterMoveSelf`
    // (e.g. Leech Seed healing the dragged-in mon) runs BEFORE `RunSwitch` (Spikes + Berserk Gene).
    if kind == SwitchKind::Phaze {
        return;
    }

    // Spikes entry hazard (1/8 maxhp on grounded incoming mons; 1 layer max in Gen 2).
    if state.has_spikes(side) {
        let spec = info.mon(side, target_slot);
        if !spec.has_type(TYPE_FLYING) && state.mons[side][target_slot].is_alive() {
            let dmg = (spec.max_hp() / 8).max(1);
            let cur = state.mons[side][target_slot].hp();
            let nhp = cur.saturating_sub(dmg);
            state.mons[side][target_slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Spikes);
            if nhp == 0 {
                mark_fainted(state, side, target_slot, obs);
                return;
            }
        }
    }

    // Gen 2 `onAfterSwitchInSelf`: Manual switches and Baton Pass incur Burn/Poison slip damage!
    if matches!(kind, SwitchKind::Manual | SwitchKind::BatonPass)
        && state.mons[side][target_slot].is_alive()
    {
        let st = state.mons[side][target_slot].status();
        if matches!(st, Status::Brn | Status::Psn) {
            let max_hp = info.mon(side, target_slot).max_hp();
            let tc = state.toxic_counter(side);
            let use_res = tc > 0 && st == Status::Psn;
            let slip = if use_res {
                let c = (tc - 1) as u16;
                state.set_toxic_counter(side, (tc + 1).min(15));
                let q16 = (max_hp / 16).max(1);
                (q16.saturating_mul(c)).max(1)
            } else {
                (max_hp / 8).max(1)
            };
            let nhp = state.mons[side][target_slot].hp().saturating_sub(slip);
            state.mons[side][target_slot].set_hp(nhp);
            obs.on_indirect_damage(
                side,
                nhp,
                if st == Status::Brn {
                    IndirectDmgSource::Brn
                } else {
                    IndirectDmgSource::Psn
                },
            );
            if nhp == 0 {
                mark_fainted(state, side, target_slot, obs);
                return;
            }
        }
    }

    // Berserk Gene triggers on switch-in!
    trigger_berserk_gene(state, info, side, rng, obs);
}

/// Complete `RunSwitch` entry hazards & Berserk Gene for a mon dragged in by Roar / Whirlwind
/// AFTER the phazer's `AfterMoveSelf` has resolved.
#[cold]
#[inline(never)]
fn finish_phaze_entry<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    rng: &mut R,
    obs: &mut O,
) {
    let target_slot = state.active_idx(side);
    if !state.mons[side][target_slot].is_alive() {
        return;
    }
    if state.has_spikes(side) {
        let spec = info.mon(side, target_slot);
        if !spec.has_type(TYPE_FLYING) {
            let dmg = (spec.max_hp() / 8).max(1);
            let cur = state.mons[side][target_slot].hp();
            let nhp = cur.saturating_sub(dmg);
            state.mons[side][target_slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Spikes);
            if nhp == 0 {
                mark_fainted(state, side, target_slot, obs);
                return;
            }
        }
    }
    trigger_berserk_gene(state, info, side, rng, obs);
}

#[inline(always)]
fn trigger_berserk_gene<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    rng: &mut R,
    obs: &mut O,
) {
    if !info.has_any_berserk_gene() {
        return;
    }
    let slot = state.active_idx(side);
    if !state.mons[side][slot].is_alive() {
        return;
    }
    if state.mon_item_data(info, side, slot).kind != ItemKind::BerserkGene {
        return;
    }
    state.set_item_src(side, slot, 0);
    obs.on_end_item(side, ITEM_BERSERKGENE);
    apply_boost(state, info, side, stat_idx::ATK, 2, obs);
    if state.confusion_turns(side) == 0 {
        state.set_confusion_turns(side, (2 + rng.random(4)) as u8);
        obs.on_start_vol(side, PubVol::Confusion);
    }
}

#[inline]
fn apply_boost<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    stat: usize,
    delta: i8,
    obs: &mut O,
) -> i8 {
    let side = side & 1;
    if stat >= 7 {
        return 0;
    }
    let before = state.boost(side, stat);
    let after = (before + delta).clamp(-6, 6);
    if after == before {
        return 0;
    }
    // Lv.50–55 stored stat <= 274 (Shuckle); even with 2x Screen/ThickClub, stat < 999 whenever `before < 2`.
    if delta > 0 && stat < 5 && before >= 2 {
        if castle_stat(state, info, side, stat, false, true, true) == 999 {
            return 0;
        }
    }
    state.set_boost(side, stat, after);
    let actual = after - before;
    obs.on_boost(side, stat as u8, actual);
    actual
}

// =========================================================================
// Move Execution
// =========================================================================

fn exec_move<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    args: MoveArgs,
    rng: &mut R,
    obs: &mut O,
) {
    let side = args.side();
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    let att_hp_st = state.mons[side][att_slot].hp_status;
    if (att_hp_st & 0x3FF) == 0 {
        return;
    }

    // Combined 1-branch fast path for standard 1-hit damaging moves (`fast_kind == 1`) from a
    // healthy, unobstructed attacker (~70% of all moves in Castle, zero `pp` stack spill!).
    let pre_mask = ((state.side_ctrl[side] as u32) & (1 << 14))
        | (state.active_vol[side]
            & (7
                | (7 << 3)
                | (7 << 16)
                | vol_flag::ATTRACT
                | vol_flag::DESTINY_BOND
                | vol_flag::SPITE_CLEARED))
        | ((att_hp_st >> 10) as u32)
        | ((ctx.flags as u32) & (((TurnCtx::FLINCH << side) | (TurnCtx::PROTECT << foe)) as u32))
        | (args.0 & (1 << 4));
    let move_slot = args.move_slot();
    if pre_mask == 0 {
        let att_spec = info.mon(side, att_slot);
        let move_id = att_spec.moves[move_slot];
        let cur_pp = state.mons[side][att_slot].pp[move_slot];
        if cur_pp > 0 && move_id != MOVE_NONE {
            let mdata = &MOVE_TABLE[move_id as usize];
            if mdata.fast_kind == 1 {
                obs.on_move_ex(side, move_id, false);
                state.mons[side][att_slot].pp[move_slot] = cur_pp - 1;
                state.set_last_move_slot(side, move_slot as u8);
                if state.mons[foe][def_slot].is_alive() {
                    exec_simple_damaging_move(
                        state, info, ctx, side, foe, att_slot, def_slot, att_spec, mdata, rng, obs,
                    );
                    check_status_berry_castle(state, info, foe, obs);
                }
                exec_after_move_self_healthy(state, info, side, foe, att_slot, def_slot, obs);
                return;
            }
            if mdata.category == 0 {
                if !matches!(
                    mdata.effect,
                    MoveEffect::SleepTalk | MoveEffect::Snore | MoveEffect::BatonPass | MoveEffect::Phaze
                ) {
                    obs.on_move_ex(side, move_id, false);
                    state.mons[side][att_slot].pp[move_slot] = cur_pp - 1;
                    state.set_last_move_slot(side, move_slot as u8);
                    exec_status_move(state, info, ctx, args, mdata, rng, obs);
                    check_status_berry_castle(state, info, foe, obs);
                    exec_after_move_self_healthy(state, info, side, foe, att_slot, def_slot, obs);
                    return;
                }
            } else if mdata.fast_kind == 2 && mdata.effect != MoveEffect::SelfDestruct {
                obs.on_move_ex(side, move_id, false);
                state.mons[side][att_slot].pp[move_slot] = cur_pp - 1;
                state.set_last_move_slot(side, move_slot as u8);
                exec_damaging_move(state, info, ctx, args, mdata, rng, obs);
                check_status_berry_castle(state, info, foe, obs);
                exec_after_move_self_healthy(state, info, side, foe, att_slot, def_slot, obs);
                return;
            }
        }
    }

    exec_move_slow(state, info, ctx, args, rng, obs);
}

#[inline(always)]
fn exec_after_move_self_healthy<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    att_slot: usize,
    def_slot: usize,
    obs: &mut O,
) {
    if (state.active_vol[foe] & vol_flag::DESTINY_BOND) != 0 && state.mons[foe][def_slot].is_alive()
    {
        state.clear_vol(foe, vol_flag::DESTINY_BOND);
    }
    if (state.active_vol[side] & (vol_flag::LEECH_SEED | vol_flag::NIGHTMARE | vol_flag::CURSE))
        != 0
        && state.mons[side][att_slot].is_alive()
        && state.mons[foe][def_slot].is_alive()
    {
        exec_after_move_self_slow(
            state,
            info,
            side,
            foe,
            att_slot,
            def_slot,
            Status::None,
            obs,
        );
    }
}

/// Out-of-line slow path for status moves, statused/confused/encored/rollout attackers,
/// `fast_kind != 1` attacks, Protect, Sleep Talk, and Struggle.
#[inline(never)]
fn exec_move_slow<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    args: MoveArgs,
    rng: &mut R,
    obs: &mut O,
) {
    let side = args.side();
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    let att_spec = info.mon(side, att_slot);
    let mut move_slot = args.move_slot();

    // Hyper Beam recharge turn.
    if state.must_recharge(side) {
        state.set_must_recharge(side, false);
        state.clear_vol(side, vol_flag::DESTINY_BOND);
        obs.on_cant(side, CantReason::Recharge);
        exec_after_move_self(state, info, side, obs);
        return;
    }

    let moved_second = args.moved_second();
    let is_pursuit_switch = args.is_pursuit_switch();
    let mut is_rollout_cont = false;
    if (state.active_vol[side] & ((7 << 3) | (7 << 16))) != 0 {
        if state.rollout_cnt(side) > 0 {
            is_rollout_cont = true;
            move_slot = state.rollout_slot(side);
        } else if !args.is_struggle() && state.encore_turns(side) > 0 {
            let es = state.encore_slot(side);
            if att_spec.moves[es & 3] != MOVE_NONE {
                move_slot = es;
            }
        }
    }

    let move_id = if args.is_struggle() {
        MOVE_STRUGGLE
    } else {
        let mid = att_spec.moves[move_slot & 3];
        if mid == MOVE_NONE {
            state.clear_vol(side, vol_flag::DESTINY_BOND);
            exec_after_move_self(state, info, side, obs);
            return;
        }
        mid
    };
    let is_struggle = args.is_struggle() || move_id == MOVE_STRUGGLE;
    let mut mdata: &MoveData = &MOVE_TABLE[move_id as usize];

    // Castle #36②: Mystery Berry triggers before BeforeMove / PP check if chosen slot is at 0 PP.
    if !is_struggle
        && !is_rollout_cont
        && state.mons[side][att_slot].pp[move_slot & 3] == 0
    {
        let item_id = state.mon_item_fast(info, side, att_slot, att_spec.item);
        if ITEM_TABLE[item_id as usize].kind == ItemKind::MysteryBerry {
            state.mons[side][att_slot].pp[move_slot & 3] = 5;
            state.set_item_src(side, att_slot, 0);
            obs.on_end_item(side, item_id);
        }
    }

    // Status Berry before move.
    check_status_berry_castle(state, info, side, obs);

    let st = state.mons[side][att_slot].status();
    let mut sleeping = false;
    if st != Status::None {
        // Freeze check (Flame Wheel / Sacred Fire defrost).
        if st == Status::Frz && (mdata.flags & MF_DEFROST) == 0 {
            obs.on_cant(side, CantReason::Frz);
            abort_move(state, info, side, obs);
            return;
        }
        // Sleep check.
        if st == Status::Slp {
            let rem = state.mons[side][att_slot].sleep_turns().saturating_sub(1);
            if rem == 0 {
                state.mons[side][att_slot].set_status(Status::None);
                obs.on_cure_status(side, Status::Slp as u8);
                if !state.has_vol(side, vol_flag::MIRACLE_NIGHTMARE) {
                    if state.has_vol(side, vol_flag::NIGHTMARE) {
                        state.clear_vol(side, vol_flag::NIGHTMARE);
                        obs.on_end_vol(side, PubVol::Nightmare);
                    }
                }
            } else {
                state.mons[side][att_slot].set_sleep_turns(rem);
                if (mdata.flags & MF_SLEEP_USABLE) == 0 {
                    obs.on_cant(side, CantReason::Slp);
                    abort_move(state, info, side, obs);
                    return;
                }
                sleeping = true;
            }
        }
    }

    // Flinch check.
    if ctx.has(TurnCtx::FLINCH, side) {
        obs.on_cant(side, CantReason::Flinch);
        abort_move(state, info, side, obs);
        return;
    }

    // Confusion & Attract checks (single bitmask fast-skip when neither active).
    if (state.active_vol[side] & (7 | vol_flag::ATTRACT)) != 0 {
        let conf = state.confusion_turns(side);
        if conf > 0 {
            let rem = conf - 1;
            state.set_confusion_turns(side, rem);
            if rem == 0 {
                obs.on_end_vol(side, PubVol::Confusion);
            } else if rng.random_chance(1, 2) {
                exec_confusion_self_hit(
                    state,
                    info,
                    side,
                    mdata.effect == MoveEffect::SelfDestruct,
                    rng,
                    obs,
                );
                return;
            }
        }
        if state.has_vol(side, vol_flag::ATTRACT) && rng.random_chance(1, 2) {
            obs.on_cant(side, CantReason::Attract);
            abort_move(state, info, side, obs);
            return;
        }
    }

    // Paralysis check (25% full para).
    if st == Status::Par && rng.random_chance(1, 4) {
        obs.on_cant(side, CantReason::Par);
        abort_move(state, info, side, obs);
        return;
    }

    // Move actually commits! Clear Destiny Bond & Spite-cleared only if set (avoids RMW on 95% of moves).
    if (state.active_vol[side] & (vol_flag::DESTINY_BOND | vol_flag::SPITE_CLEARED)) != 0 {
        state.clear_vol(side, vol_flag::DESTINY_BOND | vol_flag::SPITE_CLEARED);
    }
    // Castle #39: choosing Sleep Talk resets Protect/Endure stall counter.
    if mdata.effect == MoveEffect::SleepTalk {
        state.set_stall_counter(side, 0);
    }
    obs.on_move_ex(side, move_id, false);

    // Deduct PP (not on Struggle or Rollout turns 2..5).
    if !is_struggle && !is_rollout_cont {
        let cur_pp = state.mons[side][att_slot].pp[move_slot & 3];
        if cur_pp == 0 {
            return;
        }
        state.mons[side][att_slot].pp[move_slot & 3] = cur_pp - 1;
        // Gen 2 `calls_other_move` (Sleep Talk) clears `last_move` / `last_move_encore` so Spite fails!
        if mdata.effect == MoveEffect::SleepTalk {
            state.set_last_move_slot(side, 4);
        } else {
            state.set_last_move_slot(side, move_slot as u8);
        }
    }

    // Sleep Talk / Snore dispatch (outlined cold helper keeps `exec_move` tiny).
    let mut called_by_sleeptalk = false;
    if mdata.effect == MoveEffect::SleepTalk {
        // Fails if not sleeping OR locked into Encore (`SleepTalkTryHit`).
        if !sleeping || state.encore_turns(side) > 0 {
            obs.on_fail(side);
            exec_after_move_self(state, info, side, obs);
            return;
        }
        match exec_sleeptalk_pick(att_spec, move_slot, rng) {
            Some(picked) => {
                mdata = &MOVE_TABLE[picked as usize];
                called_by_sleeptalk = true;
                obs.on_move_ex(side, picked, true);
            }
            None => {
                obs.on_fail(side);
                exec_after_move_self(state, info, side, obs);
                return;
            }
        }
    } else if mdata.effect == MoveEffect::Snore && !sleeping {
        obs.on_fail(side);
        exec_after_move_self(state, info, side, obs);
        return;
    }

    // Defrost self on Flame Wheel / Sacred Fire.
    if st == Status::Frz && (mdata.flags & MF_DEFROST) != 0 {
        state.mons[side][att_slot].set_status(Status::None);
        obs.on_cure_status(side, Status::Frz as u8);
    }

    // Self-Destruct / Explosion immediately drops user HP to 0 before Protect/miss checks,
    // while deferring `mark_fainted` (which clears boosts) until after damage computation!
    let is_selfdestruct = mdata.effect == MoveEffect::SelfDestruct;
    if is_selfdestruct {
        ctx.self_ko_side = (side + 1) as u8;
        state.mons[side][att_slot].set_hp(0);
    }

    // Protect check on defender (fast-skip 97% of turns when `!ctx.has(PROTECT, foe)`).
    if ctx.has(TurnCtx::PROTECT, foe) && (mdata.flags & MF_PROTECTABLE) != 0 {
        if exec_protect_blocked(state, info, side, att_slot, def_slot, mdata, is_selfdestruct, rng, obs) {
            return;
        }
    }

    // Execute status/special or damaging move (all args fit in ARM64 x0..x7, zero stack spills!).
    let sub_args = MoveArgs::new(
        side,
        move_slot,
        moved_second,
        is_struggle,
        is_pursuit_switch,
        called_by_sleeptalk,
    );
    if mdata.category == 0 {
        exec_status_move(state, info, ctx, sub_args, mdata, rng, obs);
        // Castle #32①: status move inflicting status/confusion triggers target's berry immediately!
        check_status_berry_castle(state, info, foe, obs);
    } else {
        exec_damaging_move(state, info, ctx, sub_args, mdata, rng, obs);
        // Castle #32①: damaging move secondary status/confusion triggers target's berry immediately!
        check_status_berry_castle(state, info, foe, obs);
    }

    if is_selfdestruct {
        mark_fainted(state, side, att_slot, obs);
    }

    if !is_selfdestruct && mdata.effect != MoveEffect::BatonPass {
        exec_after_move_self(state, info, side, obs);
    } else if is_selfdestruct && state.active_mon(foe).is_alive() {
        // Self-Destruct / Explosion still triggers `DestinyBondFoeAfterMoveSelf` on a surviving foe;
        // Baton Pass clears foe's Destiny Bond only upon actual `exec_switch` (NOT on pause or failure!).
        state.clear_vol(foe, vol_flag::DESTINY_BOND);
    }

    if ctx.phazed_side != 0 {
        let ps = (ctx.phazed_side - 1) as usize;
        ctx.phazed_side = 0;
        finish_phaze_entry(state, info, ps, rng, obs);
    }
}

#[cold]
#[inline(never)]
fn exec_confusion_self_hit<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    is_selfdestruct: bool,
    rng: &mut R,
    obs: &mut O,
) {
    let side = side & 1;
    let att_slot = state.active_idx(side);
    let lvl = info.mon(side, att_slot).level() as i32;
    let atk = castle_stat(state, info, side, stat_idx::ATK, false, false, false);
    let def = castle_stat(state, info, side, stat_idx::DEF, false, false, true);
    let base = castle_damage_base(
        lvl,
        40,
        atk,
        def,
        true,
        is_selfdestruct,
        false,
        false,
        Weather::None,
        TYPE_NONE,
        false,
        0,
        false,
        1,
        1,
    );
    let roll = rng.damage_roll();
    let d = apply_castle_roll(base, roll).clamp(0, 9999) as u16;
    let had_sub = state.sub_hp[side] > 0;
    let _dealt = apply_damage_to_side(state, info, side, d, false, true, rng, obs);
    if !had_sub {
        let nhp = state.mons[side][att_slot].hp();
        obs.on_indirect_damage(side, nhp, IndirectDmgSource::Confusion);
        if nhp == 0 {
            mark_fainted(state, side, att_slot, obs);
        }
    } else if state.sub_hp[side] == 0 {
        obs.on_end_vol(side, PubVol::Substitute);
    }
    abort_move(state, info, side, obs);
}

#[cold]
#[inline(never)]
fn exec_sleeptalk_pick<R: BattleRng>(
    att_spec: &crate::state::MonStatic,
    move_slot: usize,
    rng: &mut R,
) -> Option<u8> {
    let mut cands = [0u8; 4];
    let mut nc = 0usize;
    for m in 0..4 {
        if m == move_slot {
            continue;
        }
        let mid = att_spec.moves[m];
        if mid == MOVE_NONE {
            break;
        }
        if (MOVE_TABLE[mid as usize].flags & MF_CAN_SLEEP_TALK) != 0 {
            cands[nc] = mid;
            nc += 1;
        }
    }
    if nc == 0 {
        None
    } else {
        Some(cands[rng.random(nc as u32) as usize])
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_protect_blocked<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    att_slot: usize,
    def_slot: usize,
    mdata: &MoveData,
    is_selfdestruct: bool,
    rng: &mut R,
    obs: &mut O,
) -> bool {
    let side = side & 1;
    let foe = side ^ 1;
    let self_target = (mdata.flags & crate::dex_data::MF_SELF_TARGET) != 0
        || matches!(
            mdata.effect,
            MoveEffect::Protect
                | MoveEffect::Endure
                | MoveEffect::Substitute
                | MoveEffect::BatonPass
                | MoveEffect::Rest
                | MoveEffect::HalfHeal
                | MoveEffect::WeatherHeal
                | MoveEffect::HealBell
                | MoveEffect::BellyDrum
                | MoveEffect::BoostSelf
                | MoveEffect::Reflect
                | MoveEffect::LightScreen
                | MoveEffect::Safeguard
                | MoveEffect::Spikes
                | MoveEffect::Weather
                | MoveEffect::Haze
                | MoveEffect::PerishSong
                | MoveEffect::DestinyBond
                | MoveEffect::DefenseCurl
                | MoveEffect::Minimize
                | MoveEffect::FocusEnergy
                | MoveEffect::Mist
                | MoveEffect::Splash
        );
    if self_target {
        return false;
    }
    obs.on_protect(foe);
    if is_selfdestruct {
        mark_fainted(state, side, att_slot, obs);
    }
    if mdata.effect == MoveEffect::Rollout {
        state.set_rollout_cnt(side, 0);
    }
    if mdata.effect == MoveEffect::CrashKick {
        apply_crash_kick_recoil(state, info, side, foe, att_slot, def_slot, mdata, rng, obs);
    }
    exec_after_move_self(state, info, side, obs);
    true
}

#[inline]
fn abort_move<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    obs: &mut O,
) {
    state.set_rollout_cnt(side, 0);
    state.clear_vol(side, vol_flag::DESTINY_BOND);
    exec_after_move_self(state, info, side, obs);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_crash_kick_recoil<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    att_slot: usize,
    def_slot: usize,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) {
    if !state.mons[side][att_slot].is_alive() {
        return;
    }
    let att_spec = *info.mon(side, att_slot);
    let att_sp = att_spec.species_data();
    let def_sp = info.mon(foe, def_slot).species_data();
    let (type_mod, is_immune) =
        type_effectiveness(mdata.move_type, def_sp.type1, def_sp.type2, state.has_foresight(foe));
    if is_immune {
        return;
    }
    let att_item = state.mon_item_data(info, side, att_slot);
    // Castle `HighJumpKickMoveFail` calls `get_damage(..., suppress_messages=true)`:
    // includes crit roll, boost/Reflect ignore-on-crit, and 217..=255 damage variance!
    let mut stage = 0u8;
    if (mdata.flags & MF_HIGH_CRIT) != 0 {
        stage += 2;
    }
    if state.has_vol(side, vol_flag::FOCUS_ENERGY) {
        stage += 1;
    }
    let ik = att_item.kind;
    let sik = att_sp.stat_item_kind;
    if ik == ItemKind::ScopeLens {
        stage += 1;
    } else if (ik == ItemKind::Stick && sik == STAT_ITEM_STICK)
        || (ik == ItemKind::LuckyPunch && sik == STAT_ITEM_LUCKY_PUNCH)
    {
        stage = stage.max(2);
    }
    let (num, den) = crit_stage_num_den(stage);
    let is_crit = rng.random_chance(num, den);
    let ignore_boosts = is_crit && state.boost(foe, stat_idx::DEF) >= state.boost(side, stat_idx::ATK);

    let atk = castle_stat(state, info, side, stat_idx::ATK, ignore_boosts, ignore_boosts, true);
    let def = castle_stat(state, info, foe, stat_idx::DEF, ignore_boosts, false, true);
    let has_type_item = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == mdata.move_type;
    let is_stab = mdata.move_type != TYPE_NONE && att_spec.has_type(mdata.move_type);
    let base = castle_damage_base(
        att_spec.level() as i32,
        mdata.power as i32,
        atk,
        def,
        true,
        false,
        is_crit,
        has_type_item,
        state.weather(),
        mdata.move_type,
        is_stab,
        type_mod,
        false,
        1,
        1,
    );
    let roll = rng.damage_roll();
    let intended = apply_castle_roll(base, roll).clamp(0, 9999);
    let mut crash = (intended / 4).max(1).min(9999) as u16;
    let cur_hp = state.mons[side][att_slot].hp();
    // Castle `HighJumpKickMoveFail` deals `EffectHandle::MoveEff` damage -> Focus Band (30/256) applies!
    if crash >= cur_hp
        && info.has_any_focus_band()
        && att_item.kind == ItemKind::FocusBand
        && rng.random_chance(30, 256)
    {
        obs.on_activate_item(side, ITEM_FOCUSBAND);
        crash = cur_hp.saturating_sub(1);
    }
    let nhp = cur_hp.saturating_sub(crash);
    state.mons[side][att_slot].set_hp(nhp);
    obs.on_indirect_damage(side, nhp, IndirectDmgSource::Crash);
    if nhp == 0 {
        mark_fainted(state, side, att_slot, obs);
    }
}

// =========================================================================
// Status & Utility Moves
// =========================================================================

fn exec_status_move<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    args: MoveArgs,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) {
    let side = args.side();
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    let moved_second = args.moved_second();
    let att_spec = info.mon(side, att_slot);
    let def_spec = info.mon(foe, def_slot);

    match mdata.effect {
        MoveEffect::Splash => return,
        MoveEffect::Protect | MoveEffect::Endure => {
            // Castle #39 & #40: fails if moved 2nd; Protect fails behind Sub, Endure succeeds behind Sub;
            // exact table [255, 127, 63, 31] / 256.
            if !moved_second && (mdata.effect == MoveEffect::Endure || state.sub_hp[side] == 0) {
                const CASTLE_STALL_NUM: [u32; 4] = [255, 127, 63, 31];
                let sc = state.stall_counter(side).min(3);
                let ok = rng.random_chance(CASTLE_STALL_NUM[sc as usize], 256);
                if ok {
                    state.set_stall_counter(side, (sc + 1).min(3));
                    state.set_stalled_this_turn(side, true);
                    if mdata.effect == MoveEffect::Protect {
                        ctx.set(TurnCtx::PROTECT, side);
                        obs.on_single_turn(side, true);
                    } else {
                        ctx.set(TurnCtx::ENDURE, side);
                        obs.on_single_turn(side, false);
                    }
                    return;
                }
            }
            obs.on_fail(side);
            return;
        }
        MoveEffect::Substitute => {
            let cost = (att_spec.max_hp() / 4).max(1);
            let cur = state.mons[side][att_slot].hp();
            if state.sub_hp[side] == 0 && cur > cost {
                let nhp = cur - cost;
                state.mons[side][att_slot].set_hp(nhp);
                state.sub_hp[side] = cost as u8;
                obs.on_start_vol(side, PubVol::Substitute);
                obs.on_indirect_damage(side, nhp, IndirectDmgSource::Substitute);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::HalfHeal => {
            let max_hp = att_spec.max_hp();
            let cur = state.mons[side][att_slot].hp();
            if cur < max_hp {
                let heal = (max_hp / 2).max(1);
                let nhp = (cur + heal).min(max_hp);
                state.mons[side][att_slot].set_hp(nhp);
                obs.on_heal(side, nhp, HealSource::Move, att_spec.moves[args.move_slot() & 3]);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::WeatherHeal => {
            let max_hp = att_spec.max_hp();
            let cur = state.mons[side][att_slot].hp();
            if cur < max_hp {
                let heal = match state.weather() {
                    Weather::Sun => max_hp,
                    Weather::Rain | Weather::Sandstorm => (max_hp / 4).max(1),
                    Weather::None => (max_hp / 2).max(1),
                };
                let nhp = (cur + heal).min(max_hp);
                state.mons[side][att_slot].set_hp(nhp);
                obs.on_heal(side, nhp, HealSource::Move, att_spec.moves[args.move_slot() & 3]);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Rest => {
            // In Gen 2, Sleep Talk calling Rest succeeds even while already asleep!
            let max_hp = att_spec.max_hp();
            let cur = state.mons[side][att_slot].hp();
            if cur < max_hp {
                state.mons[side][att_slot].set_hp(max_hp);
                state.mons[side][att_slot].set_status(Status::Slp);
                state.mons[side][att_slot].set_sleep_turns(3); // 2 skipped turns -> wake on 3rd
                state.set_toxic_counter(side, 0);
                // Rest refreshes sleep without removing an existing Nightmare (e.g. Sleep Talk -> Rest);
                // only clear the Castle #13 awake-Nightmare marker since the user is now asleep again.
                state.clear_vol(side, vol_flag::MIRACLE_NIGHTMARE);
                obs.on_status_rest(side);
                obs.on_heal(side, max_hp, HealSource::Rest, 0);
                // Castle #32②: if first mover used Rest, defer Mint/Miracle Berry until after 2nd mover!
                if !moved_second {
                    ctx.rest_deferred_side = (side + 1) as u8;
                } else {
                    check_status_berry_castle(state, info, side, obs);
                }
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::HealBell => {
            // Castle #14: Heal Bell cures party & completely resets toxic counter!
            state.set_toxic_counter(side, 0);
            if state.has_vol(side, vol_flag::NIGHTMARE) {
                obs.on_end_vol(side, PubVol::Nightmare);
            }
            state.clear_vol(side, vol_flag::NIGHTMARE | vol_flag::MIRACLE_NIGHTMARE);
            for s in 0..3 {
                if state.mons[side][s].is_alive() {
                    state.mons[side][s].set_status(Status::None);
                }
            }
            obs.on_cure_team(side);
            return;
        }
        MoveEffect::BellyDrum => {
            // Castle #41: succeeds at `hp >= floor(maxhp / 2)` leaving `(hp - cost).max(1)`, else fails.
            let cost = att_spec.max_hp() / 2;
            let cur = state.mons[side][att_slot].hp();
            if cur >= cost && state.boost(side, stat_idx::ATK) < 6 {
                let nhp = cur.saturating_sub(cost).max(1);
                state.mons[side][att_slot].set_hp(nhp);
                state.set_boost(side, stat_idx::ATK, 6);
                obs.on_indirect_damage(side, nhp, IndirectDmgSource::BellyDrum);
                obs.on_set_boost(side, stat_idx::ATK as u8, 6);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Reflect => {
            if state.reflect_turns(side) == 0 {
                state.set_reflect_turns(side, 5);
                obs.on_side_cond(side, PubSideCond::Reflect, true);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::LightScreen => {
            if state.lightscreen_turns(side) == 0 {
                state.set_lightscreen_turns(side, 5);
                obs.on_side_cond(side, PubSideCond::LightScreen, true);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Safeguard => {
            if state.safeguard_turns(side) == 0 {
                state.set_safeguard_turns(side, 5);
                obs.on_side_cond(side, PubSideCond::Safeguard, true);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Spikes => {
            if !state.has_spikes(foe) {
                state.set_spikes(foe, true);
                obs.on_side_cond(foe, PubSideCond::Spikes, true);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Weather => {
            let w = Weather::from_u8(mdata.effect_param);
            if w != Weather::Sandstorm || state.weather() != Weather::Sandstorm {
                state.set_weather(w, 5);
                obs.on_weather(w as u8);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Haze => {
            // Castle #20: resets boosts only, preserves Burn/Par penalties.
            let tc0 = state.toxic_counter(0);
            let tc1 = state.toxic_counter(1);
            state.boosts_tc = [NEUTRAL_BOOSTS_TC; 2];
            state.set_toxic_counter(0, tc0);
            state.set_toxic_counter(1, tc1);
            obs.on_clear_all_boost();
            return;
        }
        MoveEffect::PsychUp => {
            // Castle #46: fails if all 7 target boosts are 0.
            let def_b = state.boosts_tc[foe] & 0x0FFF_FFFF;
            if def_b != (NEUTRAL_BOOSTS_TC & 0x0FFF_FFFF) {
                let my_tc = state.toxic_counter(side);
                state.boosts_tc[side] = def_b | ((my_tc as u32) << 28);
                obs.on_copy_boost(side, foe);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::PerishSong => {
            if state.alive_count(side) > 1 {
                let mut any_new = false;
                for s in 0..2 {
                    if state.active_mon(s).is_alive() && state.perish_turns(s) == 0 {
                        state.set_perish_turns(s, 4);
                        obs.on_start_vol(s, PubVol::Perish3);
                        any_new = true;
                    }
                }
                if any_new {
                    state.set_perish_caster(side, true);
                } else {
                    obs.on_fail(side);
                }
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::DestinyBond => {
            if state.alive_count(side) > 1 {
                state.set_vol(side, vol_flag::DESTINY_BOND);
                obs.on_single_move(side, true);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::BatonPass => {
            let mut bench_cnt = 0u8;
            let mut sole = 0usize;
            for s in 0..3 {
                if s != att_slot && state.mons[side][s].is_alive() {
                    bench_cnt += 1;
                    sole = s;
                }
            }
            if bench_cnt >= 2 {
                state.set_phase(if side == 0 {
                    Phase::BatonPassP1
                } else {
                    Phase::BatonPassP2
                });
            } else if bench_cnt == 1 {
                if !moved_second {
                    state.set_bp_pursuit(true);
                }
                exec_switch(state, info, side, sole, SwitchKind::BatonPass, rng, obs);
            } else {
                obs.on_fail(side);
            }
            return;
        }
        MoveEffect::Mist => {
            state.set_mist(side, true);
            obs.on_start_vol(side, PubVol::Mist);
            return;
        }
        MoveEffect::FocusEnergy => {
            state.set_vol(side, vol_flag::FOCUS_ENERGY);
            obs.on_start_vol(side, PubVol::FocusEnergy);
            return;
        }
        MoveEffect::DefenseCurl => {
            state.set_vol(side, vol_flag::DEFENSE_CURL);
            apply_boost(state, info, side, stat_idx::DEF, 1, obs);
            return;
        }
        MoveEffect::Minimize => {
            state.set_vol(side, vol_flag::MINIMIZE);
            obs.on_start_vol(side, PubVol::Minimize);
            apply_boost(state, info, side, stat_idx::EVA, 1, obs);
            return;
        }
        MoveEffect::BoostSelf => {
            let st_i = (mdata.effect_param & 7) as usize;
            let delta = ((mdata.effect_param >> 3) & 15) as i8 - 6;
            apply_boost(state, info, side, st_i, delta, obs);
            return;
        }
        MoveEffect::Curse => {
            if att_spec.has_type(TYPE_GHOST) {
                if state.sub_hp[foe] == 0 && !state.has_vol(foe, vol_flag::CURSE) {
                    let cost = (att_spec.max_hp() / 2).max(1);
                    let cur = state.mons[side][att_slot].hp();
                    let nhp = cur.saturating_sub(cost);
                    state.mons[side][att_slot].set_hp(nhp);
                    state.set_vol(foe, vol_flag::CURSE);
                    obs.on_start_vol(foe, PubVol::Curse);
                    obs.on_indirect_damage(side, nhp, IndirectDmgSource::CurseGhost);
                    if nhp == 0 {
                        mark_fainted(state, side, att_slot, obs);
                    }
                } else {
                    obs.on_fail(side);
                }
            } else {
                apply_boost(state, info, side, stat_idx::SPE, -1, obs);
                apply_boost(state, info, side, stat_idx::ATK, 1, obs);
                apply_boost(state, info, side, stat_idx::DEF, 1, obs);
            }
            return;
        }
        _ => {}
    }

    // Target-directed status moves: type immunity BEFORE accuracy (matches compact.rs:6910)!
    if !state.mons[foe][def_slot].is_alive() {
        return;
    }

    if mdata.effect == MoveEffect::StatusMove
        && (mdata.flags & MF_IGNORE_IMMUNITY) == 0
        && mdata.move_type != TYPE_NONE
    {
        let sp = def_spec.species_data();
        let (_, immune) =
            type_effectiveness(mdata.move_type, sp.type1, sp.type2, state.has_foresight(foe));
        if immune {
            obs.on_type_eff(foe, 0, true);
            return;
        }
    }

    if (mdata.flags & MF_ALWAYS_HIT) == 0 && mdata.acc_idx > 0 {
        let bp = info.has_any_brightpowder()
            && state.mon_item_data(info, foe, def_slot).kind == ItemKind::BrightPowder;
        let thresh = castle_accuracy_threshold(
            mdata.acc_idx,
            state.boost(side, stat_idx::ACC),
            state.boost(foe, stat_idx::EVA),
            state.has_foresight(foe),
            bp,
        );
        if thresh < 255 && !rng.random_chance(thresh as u32, 256) {
            obs.on_miss(side);
            return;
        }
    }

    match mdata.effect {
        MoveEffect::StatusMove => {
            try_inflict_status(state, info, foe, mdata.effect_param, false, rng, obs);
        }
        MoveEffect::ConfusionMove => {
            if state.sub_hp[foe] == 0
                && state.safeguard_turns(foe) == 0
                && state.confusion_turns(foe) == 0
            {
                state.set_confusion_turns(foe, (2 + rng.random(4)) as u8);
                obs.on_start_vol(foe, PubVol::Confusion);
            }
        }
        MoveEffect::Swagger => {
            if state.boost(foe, stat_idx::ATK) < 6
                && castle_stat(state, info, foe, stat_idx::ATK, false, true, true) != 999
            {
                apply_boost(state, info, foe, stat_idx::ATK, 2, obs);
                if state.sub_hp[foe] == 0
                    && state.safeguard_turns(foe) == 0
                    && state.confusion_turns(foe) == 0
                {
                    state.set_confusion_turns(foe, (2 + rng.random(4)) as u8);
                    obs.on_start_vol(foe, PubVol::Confusion);
                }
            }
        }
        MoveEffect::BoostFoe => {
            if state.sub_hp[foe] == 0 && !state.has_mist(foe) {
                let st_i = (mdata.effect_param & 7) as usize;
                let delta = ((mdata.effect_param >> 3) & 15) as i8 - 6;
                apply_boost(state, info, foe, st_i, delta, obs);
            }
        }
        MoveEffect::LeechSeed => {
            if state.sub_hp[foe] == 0
                && !def_spec.has_type(TYPE_GRASS)
                && !state.has_vol(foe, vol_flag::LEECH_SEED)
            {
                state.set_vol(foe, vol_flag::LEECH_SEED);
                obs.on_start_vol(foe, PubVol::LeechSeed);
            }
        }
        MoveEffect::MeanLook => {
            state.set_vol(foe, vol_flag::TRAPPED);
            obs.on_start_vol(foe, PubVol::Trapped);
        }
        MoveEffect::Attract => {
            let ga = att_spec.gender();
            let gd = def_spec.gender();
            if ((ga == 1 && gd == 2) || (ga == 2 && gd == 1))
                && !state.has_vol(foe, vol_flag::ATTRACT)
            {
                state.set_vol(foe, vol_flag::ATTRACT);
                obs.on_start_vol(foe, PubVol::Attract);
            }
        }
        MoveEffect::Nightmare => {
            if state.sub_hp[foe] == 0
                && state.mons[foe][def_slot].status() == Status::Slp
                && !state.has_vol(foe, vol_flag::NIGHTMARE)
            {
                state.set_vol(foe, vol_flag::NIGHTMARE);
                obs.on_start_vol(foe, PubVol::Nightmare);
            }
        }
        MoveEffect::Foresight => {
            if !state.has_foresight(foe) {
                state.set_foresight(foe, true);
                obs.on_start_vol(foe, PubVol::Foresight);
            }
        }
        MoveEffect::PainSplit => {
            if state.sub_hp[foe] == 0 {
                let h0 = state.mons[side][att_slot].hp();
                let h1 = state.mons[foe][def_slot].hp();
                let avg = ((h0 + h1) / 2).max(1);
                let n0 = avg.min(att_spec.max_hp());
                let n1 = avg.min(def_spec.max_hp());
                state.mons[side][att_slot].set_hp(n0);
                state.mons[foe][def_slot].set_hp(n1);
                obs.on_sethp(side, n0);
                obs.on_sethp(foe, n1);
            }
        }
        MoveEffect::Encore => {
            // Castle #54②: fails unconditionally vs Roar, Whirlwind, Sleep Talk, Encore.
            let lm = state.last_move_slot(foe) as usize;
            if state.encore_turns(foe) == 0 && lm < def_spec.num_moves() {
                let mid = def_spec.moves[lm];
                let lm_data = &MOVE_TABLE[mid as usize];
                let blocked = (lm_data.flags & MF_FAIL_ENCORE) != 0
                    || matches!(
                        lm_data.effect,
                        MoveEffect::Encore | MoveEffect::Phaze | MoveEffect::SleepTalk
                    );
                if state.mons[foe][def_slot].pp[lm] > 0 && !blocked {
                    let dur = (3 + rng.random(4)) as u8; // 3..=6 turns
                    state.set_encore_slot(foe, lm);
                    state.set_encore_turns(foe, dur);
                    obs.on_start_vol(foe, PubVol::Encore);
                }
            }
        }
        MoveEffect::Spite => {
            let lm = state.last_move_slot(foe) as usize;
            if !state.has_vol(foe, vol_flag::SPITE_CLEARED)
                && lm < def_spec.num_moves()
                && state.mons[foe][def_slot].pp[lm] > 0
            {
                let cut = (2 + rng.random(4)) as u8;
                let cur = state.mons[foe][def_slot].pp[lm];
                state.mons[foe][def_slot].pp[lm] = cur.saturating_sub(cut);
                obs.on_spite(foe, def_spec.moves[lm], cut);
            }
        }
        MoveEffect::Phaze => {
            // Roar / Whirlwind: fails if moved first, or no alive bench on foe.
            if moved_second {
                let mut bench = [0usize; 2];
                let mut nb = 0usize;
                for s in 0..3 {
                    if s != def_slot && state.mons[foe][s].is_alive() {
                        bench[nb] = s;
                        nb += 1;
                    }
                }
                if nb > 0 {
                    let pick = bench[if nb == 1 { 0 } else { rng.random(2) as usize }];
                    exec_switch(state, info, foe, pick, SwitchKind::Phaze, rng, obs);
                    ctx.phazed_side = (foe + 1) as u8;
                }
            }
        }
        _ => {}
    }
}

// =========================================================================
// Damaging Moves
// =========================================================================

/// Ultra-lean inlined fast path for `fast_kind == 1` pure 1-hit standard attacks
/// from a healthy (`Status::None`), unobstructed attacker (`~65%` of all Castle moves).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn exec_simple_damaging_move<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    side: usize,
    foe: usize,
    att_slot: usize,
    def_slot: usize,
    att_spec: &crate::state::MonStatic,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) {
    const LVL_FACTOR: [u32; 8] = [22, 22, 22, 23, 23, 24, 22, 22];

    let def_spec = info.mon(foe, def_slot);
    let def_sp = def_spec.species_data();
    let move_type = mdata.move_type;
    let is_phys = mdata.category == 1;

    // 1. Type immunity & effectiveness (branchless).
    let (type_mod, is_immune) =
        type_effectiveness(move_type, def_sp.type1, def_sp.type2, state.has_foresight(foe));
    if is_immune {
        obs.on_type_eff(foe, type_mod, true);
        return;
    }

    // 2. Accuracy check (single-branch fast-skip when acc=100%, neutral acc/eva, no BrightPowder).
    if mdata.acc_idx != 0 {
        let neutral_100 = mdata.acc_idx == 10
            && ((state.boosts_tc[side] >> 20) & 0xF) == 6
            && ((state.boosts_tc[foe] >> 24) & 0xF) == 6
            && !info.has_any_brightpowder();
        if !neutral_100 {
            let acc_b = state.boost(side, stat_idx::ACC);
            let eva_b = state.boost(foe, stat_idx::EVA);
            let bp = info.has_any_brightpowder()
                && ITEM_TABLE[state.mon_item_fast(info, foe, def_slot, def_spec.item) as usize]
                    .kind
                    == ItemKind::BrightPowder;
            let thresh =
                castle_accuracy_threshold(mdata.acc_idx, acc_b, eva_b, state.has_foresight(foe), bp);
            if thresh < 255 && !rng.random_chance(thresh as u32, 256) {
                obs.on_miss(side);
                return;
            }
        }
    }

    // 3. Attacker item & crit roll (fast-skip Leftovers / None).
    let att_item_id = state.mon_item_fast(info, side, att_slot, att_spec.item);
    let att_sp = att_spec.species_data();
    let (att_item_kind, has_type_item, att_had_kings_rock, crit_item_stage) =
        if att_item_id == ITEM_NONE || att_item_id == ITEM_LEFTOVERS {
            (ItemKind::None, false, false, 0u8)
        } else {
            let att_item = &ITEM_TABLE[att_item_id as usize];
            let ik = att_item.kind;
            let hti = ik == ItemKind::TypeBoost && att_item.boost_type == move_type;
            let kr = ik == ItemKind::KingsRock;
            let cs = if ik == ItemKind::ScopeLens {
                1u8
            } else if (ik == ItemKind::Stick && att_sp.stat_item_kind == STAT_ITEM_STICK)
                || (ik == ItemKind::LuckyPunch && att_sp.stat_item_kind == STAT_ITEM_LUCKY_PUNCH)
            {
                2u8
            } else {
                0u8
            };
            (ik, hti, kr, cs)
        };

    let is_crit = if crit_item_stage == 0
        && (mdata.flags & MF_HIGH_CRIT) == 0
        && !state.has_vol(side, vol_flag::FOCUS_ENERGY)
    {
        rng.random_chance(17, 256)
    } else {
        let mut stage = ((mdata.flags & MF_HIGH_CRIT) != 0) as u8 * 2
            + state.has_vol(side, vol_flag::FOCUS_ENERGY) as u8;
        if crit_item_stage == 1 {
            stage += 1;
        } else if crit_item_stage == 2 {
            stage = stage.max(2);
        }
        let (num, den) = crit_stage_num_den(stage);
        rng.random_chance(num, den)
    };

    // 4. Branchless Atk/Def (attacker is healthy -> no Burn check!) & branchless damage base.
    let atk_stat_i = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
    let def_stat_i = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
    let atk_b = state.boost(side, atk_stat_i);
    let def_b = state.boost(foe, def_stat_i);
    let ignore_boosts = is_crit && def_b >= atk_b;

    let mut atk = apply_boost_stage(att_spec.stat(atk_stat_i), if ignore_boosts { 0 } else { atk_b });
    if att_sp.stat_item_kind != 0
        && ((is_phys
            && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB
            && att_item_kind == ItemKind::ThickClub)
            || (!is_phys
                && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL
                && att_item_kind == ItemKind::LightBall))
    {
        atk <<= 1;
    }
    atk = atk.clamp(1, 999);

    let mut def = apply_boost_stage(def_spec.stat(def_stat_i), if ignore_boosts { 0 } else { def_b });
    if def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER
        && ITEM_TABLE[state.mon_item_fast(info, foe, def_slot, def_spec.item) as usize].kind
            == ItemKind::MetalPowder
    {
        def += def >> 1;
    }
    if !ignore_boosts {
        let screen = if is_phys {
            state.reflect_turns(foe) > 0
        } else {
            state.lightscreen_turns(foe) > 0
        };
        def <<= screen as u32;
    }
    def = def.clamp(1, 999);

    let big_sh = (((atk | def) >= 256) as u32) << 1;
    atk = (atk >> big_sh).max(1);
    def = (def >> big_sh).max(1);

    let lvl_factor = LVL_FACTOR[((att_spec.stats_meta >> 54) & 7) as usize];
    let mut dmg = (((lvl_factor * (mdata.power as u32) * (atk as u32)) / (def as u32)) / 50) as i32;
    dmg <<= is_crit as u32;
    if has_type_item {
        dmg += dmg / 10;
    }
    dmg = dmg.clamp(0, 997) + 2;
    if (state.items_field & (3 << 18)) != 0 {
        match state.weather() {
            Weather::Rain => {
                if move_type == TYPE_WATER {
                    dmg += dmg >> 1;
                } else if move_type == TYPE_FIRE {
                    dmg >>= 1;
                }
            }
            Weather::Sun => {
                if move_type == TYPE_FIRE {
                    dmg += dmg >> 1;
                } else if move_type == TYPE_WATER {
                    dmg >>= 1;
                }
            }
            _ => {}
        }
    }
    let is_stab = att_sp.type1 == move_type || att_sp.type2 == move_type;
    dmg += (dmg >> 1) & -(is_stab as i32);
    let sh_l = type_mod.max(0) as u32;
    let sh_r = (-type_mod.min(0)) as u32;
    let base = (dmg << sh_l) >> sh_r;

    let roll = rng.damage_roll();
    let mut eff_dmg = apply_castle_roll(base, roll).clamp(0, 9999) as u16;
    obs.on_type_eff(foe, type_mod, false);
    obs.on_damage(foe, eff_dmg, is_crit);

    // 5. Apply damage (85% non-KO direct HP fast path skips Endure, FocusBand, DBond, faint!).
    let def_sub = state.sub_hp[foe];
    if def_sub == 0 {
        let def_hp = state.mons[foe][def_slot].hp();
        if eff_dmg < def_hp {
            let nhp = def_hp - eff_dmg;
            state.mons[foe][def_slot].set_hp(nhp);
            obs.on_direct_hit(foe, nhp, is_crit);
            if eff_dmg > 0 {
                ctx.hurt_dmg[foe] = eff_dmg;
                ctx.hurt_cat[foe] = mdata.category;
            }
        } else {
            let def_had_dbond = state.has_vol(foe, vol_flag::DESTINY_BOND);
            if ctx.has(TurnCtx::ENDURE, foe) {
                eff_dmg = def_hp.saturating_sub(1);
            }
            if info.has_any_focus_band()
                && eff_dmg >= def_hp
                && ITEM_TABLE[state.mon_item_fast(info, foe, def_slot, def_spec.item) as usize]
                    .kind
                    == ItemKind::FocusBand
                && rng.random_chance(30, 256)
            {
                obs.on_activate_item(foe, ITEM_FOCUSBAND);
                eff_dmg = def_hp.saturating_sub(1);
            }
            let dealt = eff_dmg.min(def_hp);
            let nhp = def_hp - dealt;
            state.mons[foe][def_slot].set_hp(nhp);
            obs.on_direct_hit(foe, nhp, is_crit);
            if dealt > 0 {
                ctx.hurt_dmg[foe] = dealt;
                ctx.hurt_cat[foe] = mdata.category;
            }
            if nhp == 0 {
                mark_fainted(state, foe, def_slot, obs);
                if def_had_dbond && state.mons[side][att_slot].is_alive() {
                    state.mons[side][att_slot].set_hp(0);
                    obs.on_indirect_damage(side, 0, IndirectDmgSource::DestinyBond);
                    mark_fainted(state, side, att_slot, obs);
                    ctx.set(TurnCtx::DBOND, foe);
                }
                return;
            }
        }
    } else {
        let dealt = eff_dmg.min(def_sub as u16);
        let new_sub = def_sub - dealt as u8;
        state.sub_hp[foe] = new_sub;
        obs.on_sub_hit(foe, is_crit, new_sub == 0);
        return;
    }

    // 6. Secondary effects, Fire defrost, and King's Rock (only when target survived main-HP hit).
    if mdata.sec_kind != SecKind::None {
        let _ = exec_secondary_effect(state, info, ctx, side, mdata, rng, obs);
        if state.mons[foe][def_slot].status() == Status::Frz
            && mdata.sec_kind == SecKind::Status
            && mdata.sec_param == Status::Brn as u8
        {
            state.mons[foe][def_slot].set_status(Status::None);
            obs.on_cure_status(foe, Status::Frz as u8);
        }
    }
    if info.has_any_kings_rock()
        && att_had_kings_rock
        && !ctx.has(TurnCtx::FLINCH, foe)
        && (mdata.flags & MF_KINGS_ROCK) != 0
        && rng.random_chance(30, 256)
    {
        ctx.set(TurnCtx::FLINCH, foe);
    }
}

/// Hot-path damaging move dispatcher (`fast_kind == 1 | 2` when attacker has status/volatiles,
/// or `HiddenPower`/`Return`/`Frustration`/`Pursuit`/`SelfDestruct`/`Thunder`/`Drain`/`Recoil`).
fn exec_damaging_move<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    args: MoveArgs,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) {
    let side = args.side();
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    if !state.mons[foe][def_slot].is_alive() {
        return;
    }

    if mdata.fast_kind == 0 || args.is_struggle() {
        exec_special_damaging_move(state, info, ctx, args, mdata, rng, obs);
        return;
    }

    let att_spec = *info.mon(side, att_slot);
    let def_spec = *info.mon(foe, def_slot);
    let def_sp = def_spec.species_data();
    let move_type = att_spec.move_type(mdata);
    let is_phys = type_is_physical(move_type);

    // 1. Type immunity check.
    let (type_mod, is_immune) =
        type_effectiveness(move_type, def_sp.type1, def_sp.type2, state.has_foresight(foe));
    if is_immune {
        obs.on_type_eff(foe, type_mod, true);
        return;
    }

    // 2. Accuracy check (Thunder in Rain = always hit, Thunder in Sun = 50%, fast-skip neutral 100%).
    let always_hit = (mdata.flags & MF_ALWAYS_HIT) != 0
        || (mdata.effect == MoveEffect::Thunder && state.weather() == Weather::Rain);
    if !always_hit {
        let acc_idx = if mdata.effect == MoveEffect::Thunder && state.weather() == Weather::Sun {
            1 // 50%
        } else {
            mdata.acc_idx
        };
        let acc_b = state.boost(side, stat_idx::ACC);
        let eva_b = state.boost(foe, stat_idx::EVA);
        let bp = info.has_any_brightpowder()
            && state.mon_item_data(info, foe, def_slot).kind == ItemKind::BrightPowder;
        if acc_idx != 10 || acc_b != 0 || eva_b != 0 || bp {
            let thresh = castle_accuracy_threshold(
                acc_idx,
                acc_b,
                eva_b,
                state.has_foresight(foe),
                bp,
            );
            if thresh < 255 && !rng.random_chance(thresh as u32, 256) {
                obs.on_miss(side);
                return;
            }
        }
    }

    // Drain moves always fail against Substitute (checked AFTER accuracy).
    let def_sub = state.sub_hp[foe];
    if (mdata.flags & MF_DRAIN_HALF) != 0 && def_sub > 0 {
        obs.on_fail(side);
        return;
    }

    // 3. Dynamic BP for HiddenPower / Return / Frustration / Pursuit (2 cycles).
    let bp_val: i32 = match mdata.effect {
        MoveEffect::HiddenPower => att_spec.hp_power as i32,
        MoveEffect::Return | MoveEffect::Frustration => 102,
        MoveEffect::Pursuit if args.is_pursuit_switch() || state.bp_pursuit() => 80,
        _ => mdata.power as i32,
    };

    // 4. Snapshot attacker item/species once & roll crit (fast-skip Leftovers/None!).
    let att_item_id = state.mon_item_fast(info, side, att_slot, att_spec.item);
    let att_sp = att_spec.species_data();
    let (att_item_kind, has_type_item, att_had_kings_rock, crit_item_stage) =
        if att_item_id == ITEM_NONE || att_item_id == ITEM_LEFTOVERS {
            (ItemKind::None, false, false, 0u8)
        } else {
            let att_item = &ITEM_TABLE[att_item_id as usize];
            let ik = att_item.kind;
            let hti = ik == ItemKind::TypeBoost && att_item.boost_type == move_type;
            let kr = ik == ItemKind::KingsRock;
            let cs = if ik == ItemKind::ScopeLens {
                1u8
            } else if (ik == ItemKind::Stick && att_sp.stat_item_kind == STAT_ITEM_STICK)
                || (ik == ItemKind::LuckyPunch && att_sp.stat_item_kind == STAT_ITEM_LUCKY_PUNCH)
            {
                2u8
            } else {
                0u8
            };
            (ik, hti, kr, cs)
        };
    let is_crit = {
        let mut stage = ((mdata.flags & MF_HIGH_CRIT) != 0) as u8 * 2
            + state.has_vol(side, vol_flag::FOCUS_ENERGY) as u8;
        if crit_item_stage == 1 {
            stage += 1;
        } else if crit_item_stage == 2 {
            stage = stage.max(2);
        }
        if stage == 0 {
            rng.random_chance(17, 256)
        } else {
            let (num, den) = crit_stage_num_den(stage);
            rng.random_chance(num, den)
        }
    };

    // 5. Specialized offensive/defensive stats + Castle damage base + roll.
    let atk_stat_i = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
    let def_stat_i = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
    let ignore_boosts = is_crit && state.boost(foe, def_stat_i) >= state.boost(side, atk_stat_i);
    let atk = castle_atk_stat(
        state,
        side,
        att_slot,
        &att_spec,
        is_phys,
        ignore_boosts,
        att_sp.stat_item_kind,
        att_item_kind,
    );
    let def = castle_def_stat(
        state,
        info,
        foe,
        def_slot,
        &def_spec,
        is_phys,
        ignore_boosts,
        def_sp.stat_item_kind,
    );

    let is_stab = att_sp.type1 == move_type || att_sp.type2 == move_type;
    let extra_mult =
        if (mdata.flags & MF_STOMP_2X) != 0 && state.has_vol(foe, vol_flag::MINIMIZE) {
            2
        } else {
            1
        };

    let base = castle_damage_base(
        att_spec.level() as i32,
        bp_val,
        atk,
        def,
        is_phys,
        mdata.effect == MoveEffect::SelfDestruct,
        is_crit,
        has_type_item,
        state.weather(),
        move_type,
        is_stab,
        type_mod,
        false,
        1,
        extra_mult,
    );
    let roll = rng.damage_roll();
    let mut eff_dmg = apply_castle_roll(base, roll).clamp(0, 9999) as u16;
    obs.on_type_eff(foe, type_mod, false);
    obs.on_damage(foe, eff_dmg, is_crit);

    // 6. Apply damage (inline fast path when hitting main HP directly).
    let def_had_dbond = state.has_vol(foe, vol_flag::DESTINY_BOND);
    let bypass_sub = (mdata.flags & MF_BYPASS_SUB) != 0;
    let hit_main_hp: bool;
    let dealt: u16;
    let target_fainted: bool;

    if def_sub == 0 || bypass_sub {
        hit_main_hp = true;
        let def_hp = state.mons[foe][def_slot].hp();
        if eff_dmg < def_hp {
            dealt = eff_dmg;
            let nhp = def_hp - dealt;
            state.mons[foe][def_slot].set_hp(nhp);
            obs.on_direct_hit(foe, nhp, is_crit);
            target_fainted = false;
        } else {
            if ctx.has(TurnCtx::ENDURE, foe) {
                eff_dmg = def_hp.saturating_sub(1);
            }
            if info.has_any_focus_band()
                && eff_dmg >= def_hp
                && ITEM_TABLE[state.mon_item_fast(info, foe, def_slot, def_spec.item) as usize]
                    .kind
                    == ItemKind::FocusBand
                && rng.random_chance(30, 256)
            {
                obs.on_activate_item(foe, ITEM_FOCUSBAND);
                eff_dmg = def_hp.saturating_sub(1);
            }
            dealt = eff_dmg.min(def_hp);
            let nhp = def_hp - dealt;
            state.mons[foe][def_slot].set_hp(nhp);
            obs.on_direct_hit(foe, nhp, is_crit);
            if nhp == 0 {
                mark_fainted(state, foe, def_slot, obs);
                target_fainted = true;
            } else {
                target_fainted = false;
            }
        }
    } else {
        hit_main_hp = false;
        dealt = eff_dmg.min(def_sub as u16);
        let new_sub = def_sub - dealt as u8;
        state.sub_hp[foe] = new_sub;
        obs.on_sub_hit(foe, is_crit, new_sub == 0);
        target_fainted = false;
    }

    // 7. Counter / Mirror Coat damage record (Hidden Power is always Physical in Gen 2!).
    if dealt > 0 && hit_main_hp && !args.called_by_sleeptalk() {
        ctx.hurt_dmg[foe] = dealt;
        let counter_phys = is_phys || mdata.effect == MoveEffect::HiddenPower;
        ctx.hurt_cat[foe] = if counter_phys { 1 } else { 2 };
    }

    // 7. Destiny Bond / Drain / Recoil.
    if target_fainted && def_had_dbond && state.mons[side][att_slot].is_alive() {
        state.mons[side][att_slot].set_hp(0);
        obs.on_indirect_damage(side, 0, IndirectDmgSource::DestinyBond);
        mark_fainted(state, side, att_slot, obs);
        ctx.set(TurnCtx::DBOND, foe);
    }
    if (mdata.flags & (MF_DRAIN_HALF | MF_RECOIL_QTR)) != 0
        && dealt > 0
        && state.mons[side][att_slot].is_alive()
    {
        if (mdata.flags & MF_DRAIN_HALF) != 0 {
            let heal = (dealt / 2).max(1);
            let cur = state.mons[side][att_slot].hp();
            let nhp = (cur + heal).min(att_spec.max_hp());
            state.mons[side][att_slot].set_hp(nhp);
            obs.on_heal(side, nhp, HealSource::Drain, 0);
        }
        if (mdata.flags & MF_RECOIL_QTR) != 0 && def_sub == 0 {
            let rec = (dealt / 4).max(1);
            let nhp = state.mons[side][att_slot].hp().saturating_sub(rec);
            state.mons[side][att_slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Recoil);
            if nhp == 0 {
                ctx.recoil_ko_side = (side + 1) as u8;
                mark_fainted(state, side, att_slot, obs);
            }
        }
    }

    // 8. Secondary effects, King's Rock, and Fire defrost (only when target survived main-HP hit).
    if !target_fainted && hit_main_hp {
        if mdata.sec_kind != SecKind::None {
            let tri_pick = exec_secondary_effect(state, info, ctx, side, mdata, rng, obs);
            if state.mons[foe][def_slot].status() == Status::Frz
                && ((mdata.sec_kind == SecKind::Status && mdata.sec_param == Status::Brn as u8)
                    || (mdata.sec_kind == SecKind::TriAttack && tri_pick == Some(1)))
            {
                state.mons[foe][def_slot].set_status(Status::None);
                obs.on_cure_status(foe, Status::Frz as u8);
            }
        }
        if info.has_any_kings_rock()
            && att_had_kings_rock
            && !ctx.has(TurnCtx::FLINCH, foe)
            && (mdata.flags & MF_KINGS_ROCK) != 0
            && rng.random_chance(30, 256)
        {
            ctx.set(TurnCtx::FLINCH, foe);
        }
    }
}

#[inline]
fn exec_secondary_effect<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    side: usize,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) -> Option<u32> {
    let tri_pick = if mdata.sec_kind == SecKind::TriAttack {
        Some(rng.random(3))
    } else {
        None
    };
    let sec_ok = mdata.sec_chance_256 > 0
        && (mdata.sec_chance_256 == 255
            || rng.random_chance(mdata.sec_chance_256 as u32, 256));
    if !sec_ok {
        return tri_pick;
    }
    exec_secondary_effect_apply(state, info, ctx, side, mdata, tri_pick, rng, obs);
    tri_pick
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_secondary_effect_apply<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    side: usize,
    mdata: &MoveData,
    tri_pick: Option<u32>,
    rng: &mut R,
    obs: &mut O,
) {
    let side = side & 1;
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    match mdata.sec_kind {
        SecKind::SelfBoostStat => {
            if state.mons[side][att_slot].is_alive() {
                let st_i = (mdata.sec_param & 7) as usize;
                let delta = ((mdata.sec_param >> 3) & 15) as i8 - 6;
                apply_boost(state, info, side, st_i, delta, obs);
            }
        }
        SecKind::AllStatsUp => {
            if state.mons[side][att_slot].is_alive() {
                for st_i in 0..5 {
                    apply_boost(state, info, side, st_i, 1, obs);
                }
            }
        }
        SecKind::Status => {
            try_inflict_status(state, info, foe, mdata.sec_param, false, rng, obs);
        }
        SecKind::Flinch => {
            ctx.set(TurnCtx::FLINCH, foe);
        }
        SecKind::Confuse => {
            if state.safeguard_turns(foe) == 0 && state.confusion_turns(foe) == 0 {
                state.set_confusion_turns(foe, (2 + rng.random(4)) as u8);
                obs.on_start_vol(foe, PubVol::Confusion);
            }
        }
        SecKind::DropStat => {
            if !state.has_mist(foe) {
                let st_i = (mdata.sec_param & 7) as usize;
                let delta = ((mdata.sec_param >> 3) & 15) as i8 - 6;
                apply_boost(state, info, foe, st_i, delta, obs);
            }
        }
        SecKind::TriAttack => {
            let sc = match tri_pick.unwrap_or(0) {
                0 => Status::Par as u8,
                1 => Status::Brn as u8,
                _ => Status::Frz as u8,
            };
            try_inflict_status(state, info, foe, sc, true, rng, obs);
        }
        SecKind::Thief => {
            if state.mons[side][att_slot].is_alive() && state.item_src(side, att_slot) == 0 {
                let foe_src = state.item_src(foe, def_slot);
                if foe_src != 0 {
                    let stolen_id = state.mon_item(info, foe, def_slot);
                    state.set_item_src(side, att_slot, foe_src);
                    state.set_item_src(foe, def_slot, 0);
                    obs.on_thief(side, foe, stolen_id);
                    trigger_berserk_gene(state, info, side, rng, obs);
                }
            }
        }
        SecKind::None => {}
    }
}

#[cold]
#[inline(never)]
fn exec_special_damaging_move<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &mut TurnCtx,
    args: MoveArgs,
    mdata: &MoveData,
    rng: &mut R,
    obs: &mut O,
) {
    let side = args.side();
    let foe = side ^ 1;
    let att_slot = state.active_idx(side);
    let def_slot = state.active_idx(foe);
    let move_slot = args.move_slot();
    let is_struggle = args.is_struggle();
    let is_pursuit_switch = args.is_pursuit_switch();
    let moved_second = args.moved_second();
    let called_by_sleeptalk = args.called_by_sleeptalk();
    if !state.mons[foe][def_slot].is_alive() {
        return;
    }

    let att_spec = *info.mon(side, att_slot);
    let def_spec = *info.mon(foe, def_slot);
    let def_sp = def_spec.species_data();

    // Dream Eater requires sleeping target (checked BEFORE accuracy in Gen 2).
    if mdata.effect == MoveEffect::DreamEater && state.mons[foe][def_slot].status() != Status::Slp {
        obs.on_fail(side);
        return;
    }

    // Resolve dynamic move type & base power.
    let move_type = if is_struggle {
        // Castle #42: Struggle gets Normal STAB & Pink Bow while hitting neutrally!
        TYPE_NORMAL
    } else {
        att_spec.move_type(mdata)
    };
    let is_phys = if is_struggle {
        true
    } else {
        type_is_physical(move_type)
    };

    // Type immunity check (Struggle hits neutrally; HyperBeam & RapidSpin check accuracy before
    // immunity to stay bit-exact with `CompactBattle` LCG stream — gameplay outcome is identical).
    let (type_mod, is_immune) = if is_struggle {
        (0, false)
    } else {
        type_effectiveness(move_type, def_sp.type1, def_sp.type2, state.has_foresight(foe))
    };
    if is_immune
        && !matches!(
            mdata.effect,
            MoveEffect::BeatUp | MoveEffect::HyperBeam | MoveEffect::RapidSpin
        )
    {
        if mdata.effect == MoveEffect::Rollout {
            state.set_rollout_cnt(side, 0);
        }
        obs.on_type_eff(foe, type_mod, true);
        return;
    }

    // Accuracy check (Thunder in Rain = always hit, Thunder in Sun = 50%; in Gen 2 Stomp vs Minimize still checks accuracy!).
    let always_hit = (mdata.flags & MF_ALWAYS_HIT) != 0
        || (mdata.effect == MoveEffect::Thunder && state.weather() == Weather::Rain);
    if !always_hit {
        let acc_idx = if mdata.effect == MoveEffect::Thunder && state.weather() == Weather::Sun {
            1 // 50%
        } else {
            mdata.acc_idx
        };
        let bp = info.has_any_brightpowder()
            && state.mon_item_data(info, foe, def_slot).kind == ItemKind::BrightPowder;
        let thresh = castle_accuracy_threshold(
            acc_idx,
            state.boost(side, stat_idx::ACC),
            state.boost(foe, stat_idx::EVA),
            state.has_foresight(foe),
            bp,
        );
        if thresh < 255 && !rng.random_chance(thresh as u32, 256) {
            obs.on_miss(side);
            if mdata.effect == MoveEffect::RapidSpin && state.mons[side][att_slot].is_alive() {
                if state.has_spikes(side) {
                    state.set_spikes(side, false);
                    obs.on_side_cond(side, PubSideCond::Spikes, false);
                }
                if state.has_vol(side, vol_flag::LEECH_SEED) {
                    state.clear_vol(side, vol_flag::LEECH_SEED);
                    obs.on_end_vol(side, PubVol::LeechSeed);
                }
            }
            if mdata.effect == MoveEffect::Rollout {
                state.set_rollout_cnt(side, 0);
            }
            if mdata.effect == MoveEffect::CrashKick {
                apply_crash_kick_recoil(state, info, side, foe, att_slot, def_slot, mdata, rng, obs);
            }
            return;
        }
    }

    if is_immune && matches!(mdata.effect, MoveEffect::HyperBeam | MoveEffect::RapidSpin) {
        obs.on_type_eff(foe, type_mod, true);
        if mdata.effect == MoveEffect::RapidSpin && state.mons[side][att_slot].is_alive() {
            if state.has_spikes(side) {
                state.set_spikes(side, false);
                obs.on_side_cond(side, PubSideCond::Spikes, false);
            }
            if state.has_vol(side, vol_flag::LEECH_SEED) {
                state.clear_vol(side, vol_flag::LEECH_SEED);
                obs.on_end_vol(side, PubVol::LeechSeed);
            }
        }
        return;
    }

    // Drain moves (including Dream Eater) always fail against Substitute (checked AFTER accuracy).
    if (mdata.flags & MF_DRAIN_HALF) != 0 && state.sub_hp[foe] > 0 {
        obs.on_fail(side);
        return;
    }

    // Counter / Mirror Coat require taking same-category damage earlier this turn (checked AFTER accuracy).
    if mdata.effect == MoveEffect::Counter {
        if !moved_second || ctx.hurt_cat[side] != 1 || ctx.hurt_dmg[side] == 0 {
            obs.on_fail(side);
            return;
        }
    } else if mdata.effect == MoveEffect::MirrorCoat {
        if !moved_second || ctx.hurt_cat[side] != 2 || ctx.hurt_dmg[side] == 0 {
            obs.on_fail(side);
            return;
        }
    }

    // Beat Up special multi-hit loop.
    if mdata.effect == MoveEffect::BeatUp {
        exec_beat_up(state, info, side, foe, att_slot, def_slot, ctx, rng, obs);
        return;
    }

    // Present special RNG move (40/80/120 BP or heal 25%).
    let mut bp_val: i32 = mdata.power as i32;
    if mdata.effect != MoveEffect::Normal {
        match mdata.effect {
            MoveEffect::HiddenPower => bp_val = att_spec.hp_power as i32,
            // Castle ruleset always fixes Return & Frustration to 102 BP (`compact.rs:3025`).
            MoveEffect::Return | MoveEffect::Frustration => bp_val = 102,
            MoveEffect::Pursuit => {
                if is_pursuit_switch || state.bp_pursuit() {
                    bp_val = 80;
                }
            }
            MoveEffect::ReversalFlail => {
                let cur = state.mons[side][att_slot].hp() as i32;
                let mh = att_spec.max_hp().max(1) as i32;
                let p = (cur * 48) / mh;
                bp_val = if p <= 1 {
                    200
                } else if p <= 4 {
                    150
                } else if p <= 9 {
                    100
                } else if p <= 16 {
                    80
                } else if cur * 1000 < mh * 775 {
                    40
                } else {
                    20
                };
            }
            MoveEffect::Magnitude => {
                const MAG_BP: [i32; 7] = [10, 30, 50, 70, 90, 110, 150];
                let r = rng.random(20);
                let idx = if r < 1 {
                    0
                } else if r < 3 {
                    1
                } else if r < 7 {
                    2
                } else if r < 13 {
                    3
                } else if r < 17 {
                    4
                } else if r < 19 {
                    5
                } else {
                    6
                };
                bp_val = MAG_BP[idx];
            }
            MoveEffect::Present => {
                // Castle spec #25: behind Sub -> 40 BP (no RNG); else r = random(10): 40/80/120 or heal 80 HP.
                if state.sub_hp[foe] > 0 {
                    bp_val = 40;
                } else {
                    let r = rng.random(10);
                    if r < 4 {
                        bp_val = 40;
                    } else if r < 7 {
                        bp_val = 80;
                    } else if r < 8 {
                        bp_val = 120;
                    } else {
                        let max_h = def_spec.max_hp();
                        let cur = state.mons[foe][def_slot].hp();
                        let nhp = (cur + 80).min(max_h);
                        state.mons[foe][def_slot].set_hp(nhp);
                        obs.on_heal(foe, nhp, HealSource::Present, 0);
                        return;
                    }
                }
            }
            _ => {}
        }
    }

    // Rollout lock progression.
    let mut rollout_mult = 1i32;
    let is_rollout_cont = mdata.effect == MoveEffect::Rollout && state.rollout_cnt(side) > 0;
    let prev_rollout_cnt = state.rollout_cnt(side);
    if mdata.effect == MoveEffect::Rollout {
        let stage = prev_rollout_cnt.min(4);
        rollout_mult = 1 << stage;
        if state.has_vol(side, vol_flag::DEFENSE_CURL) {
            rollout_mult <<= 1;
        }
    }

    // Number of hits.
    let n_hits = if (mdata.flags & MF_MULTIHIT_2) != 0 {
        2
    } else if (mdata.flags & MF_MULTIHIT_2_5) != 0 {
        let r = rng.random(8);
        if r < 3 {
            2
        } else if r < 6 {
            3
        } else if r == 6 {
            4
        } else {
            5
        }
    } else {
        1
    };

    let is_twineedle = (mdata.flags & MF_MULTIHIT_2) != 0
        && mdata.sec_kind == SecKind::Status
        && mdata.sec_param == Status::Psn as u8;
    // Snapshot attacker item & species once (also ensures Thief stealing King's Rock doesn't trigger same-turn flinch).
    let att_item = state.mon_item_data(info, side, att_slot);
    let att_had_kings_rock = att_item.kind == ItemKind::KingsRock;
    let att_sp = att_spec.species_data();
    let has_type_item = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == move_type;
    let is_stab = move_type != TYPE_NONE && (att_sp.type1 == move_type || att_sp.type2 == move_type);
    let extra_mult =
        if (mdata.flags & MF_STOMP_2X) != 0 && state.has_vol(foe, vol_flag::MINIMIZE) {
            2
        } else {
            1
        };
    let def_had_dbond = state.has_vol(foe, vol_flag::DESTINY_BOND);
    let def_had_sub = state.sub_hp[foe] > 0;
    let mut total_dealt: u16 = 0;
    let mut main_dealt: u16 = 0;
    let mut false_swipe_counter_override: u16 = 0;
    let mut hit_main_hp = false;
    let mut target_fainted = false;

    if !matches!(
        mdata.effect,
        MoveEffect::FixedDmg
            | MoveEffect::LevelDmg
            | MoveEffect::SuperFang
            | MoveEffect::Psywave
            | MoveEffect::Counter
            | MoveEffect::MirrorCoat
    ) {
        obs.on_type_eff(foe, type_mod, false);
    }

    for hit_i in 0..n_hits {
        if !state.mons[foe][def_slot].is_alive() {
            break;
        }
        let (dmg, is_crit): (u16, bool) = match mdata.effect {
            MoveEffect::FixedDmg => (mdata.effect_param as u16, false),
            MoveEffect::LevelDmg => (att_spec.level() as u16, false),
            MoveEffect::SuperFang => ((state.mons[foe][def_slot].hp() / 2).max(1), false),
            MoveEffect::Psywave => {
                let hi = ((att_spec.level() as u32 * 3) / 2).max(2);
                ((1 + rng.random(hi - 1)) as u16, false)
            }
            MoveEffect::Counter | MoveEffect::MirrorCoat => {
                (ctx.hurt_dmg[side].saturating_mul(2), false)
            }
            _ => {
                // Critical hit check (Reversal/Flail never crit in Gen 2).
                let can_crit = mdata.effect != MoveEffect::ReversalFlail;
                let is_crit = if can_crit {
                    let mut stage = 0u8;
                    if (mdata.flags & MF_HIGH_CRIT) != 0 {
                        stage += 2;
                    }
                    if state.has_vol(side, vol_flag::FOCUS_ENERGY) {
                        stage += 1;
                    }
                    let ik = att_item.kind;
                    let sik = att_sp.stat_item_kind;
                    if ik == ItemKind::ScopeLens {
                        stage += 1;
                    } else if (ik == ItemKind::Stick && sik == STAT_ITEM_STICK)
                        || (ik == ItemKind::LuckyPunch && sik == STAT_ITEM_LUCKY_PUNCH)
                    {
                        stage = stage.max(2);
                    }
                    let (num, den) = crit_stage_num_den(stage);
                    rng.random_chance(num, den)
                } else {
                    false
                };

                let atk_stat_i = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
                let def_stat_i = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
                let ignore_boosts = is_crit && state.boost(foe, def_stat_i) >= state.boost(side, atk_stat_i);

                let base = if mdata.effect == MoveEffect::Present {
                    calc_present_damage(
                        state,
                        info,
                        side,
                        foe,
                        att_slot,
                        def_slot,
                        att_item,
                        att_sp.stat_item_kind,
                        att_sp.present_type_num,
                        def_sp.stat_item_kind,
                        def_sp.present_type_num,
                        bp_val,
                        type_mod,
                        ignore_boosts,
                        is_crit,
                        has_type_item,
                        is_stab,
                    )
                } else {
                    let atk = castle_stat(state, info, side, atk_stat_i, ignore_boosts, ignore_boosts, true);
                    let def = castle_stat(state, info, foe, def_stat_i, ignore_boosts, false, true);
                    castle_damage_base(
                        att_spec.level() as i32,
                        bp_val,
                        atk,
                        def,
                        is_phys,
                        mdata.effect == MoveEffect::SelfDestruct,
                        is_crit,
                        has_type_item,
                        state.weather(),
                        move_type,
                        is_stab,
                        type_mod,
                        false,
                        rollout_mult,
                        extra_mult,
                    )
                };
                let no_var = mdata.effect == MoveEffect::ReversalFlail;
                let roll = if no_var { 255 } else { rng.damage_roll() };
                let d = if no_var {
                    base.clamp(0, 9999) as u16
                } else {
                    apply_castle_roll(base, roll).clamp(0, 9999) as u16
                };
                obs.on_damage(foe, d, is_crit);
                (d, is_crit)
            }
        };

        let sub_before = state.sub_hp[foe];
        let bypass_sub = (mdata.flags & MF_BYPASS_SUB) != 0;
        let mut eff_dmg = dmg;

        if sub_before == 0 || bypass_sub {
            hit_main_hp = true;
            let def_hp = state.mons[foe][def_slot].hp();
            if mdata.effect == MoveEffect::FalseSwipe && eff_dmg >= def_hp {
                // Castle #53: False Swipe surviving at 1 HP reflects `2 * old_hp` on Counter!
                false_swipe_counter_override = def_hp;
                eff_dmg = def_hp.saturating_sub(1);
            } else if ctx.has(TurnCtx::ENDURE, foe) && eff_dmg >= def_hp {
                eff_dmg = def_hp.saturating_sub(1);
            }
            let dealt = apply_damage_to_side(state, info, foe, eff_dmg, bypass_sub, true, rng, obs);
            let nhp = state.mons[foe][def_slot].hp();
            obs.on_direct_hit(foe, nhp, is_crit);
            total_dealt = total_dealt.saturating_add(dealt);
            main_dealt = dealt;
            if nhp == 0 {
                mark_fainted(state, foe, def_slot, obs);
                target_fainted = true;
                break;
            }
            // Castle Spec #51②: Twineedle rolls its 20% Poison secondary right after Hit 1 only.
            if is_twineedle
                && hit_i == 0
                && state.mons[foe][def_slot].status() == Status::None
                && state.safeguard_turns(foe) == 0
                && rng.random_chance(mdata.sec_chance_256 as u32, 256)
            {
                try_inflict_status(state, info, foe, Status::Psn as u8, false, rng, obs);
            }
        } else {
            let dealt = eff_dmg.min(sub_before as u16);
            let new_sub = sub_before.saturating_sub(dealt as u8);
            state.sub_hp[foe] = new_sub;
            obs.on_sub_hit(foe, is_crit, new_sub == 0);
            total_dealt = total_dealt.saturating_add(dealt);
        }
    }

    // Record Counter / Mirror Coat hurt damage (last main-HP hit, including Struggle, not Sleep Talk; HP is Physical!).
    // Castle #53: Counter against Rollout 2nd+ hits ONLY works if defender received Hit 1!
    let counter_allowed =
        !is_rollout_cont || state.locked_first_hit_recv(foe);
    let counter_dmg = if false_swipe_counter_override > 0 {
        false_swipe_counter_override
    } else {
        main_dealt
    };
    if counter_dmg > 0 && hit_main_hp && !called_by_sleeptalk && counter_allowed {
        ctx.hurt_dmg[foe] = counter_dmg;
        let counter_phys = is_phys || mdata.effect == MoveEffect::HiddenPower;
        ctx.hurt_cat[foe] = if counter_phys { 1 } else { 2 };
    }

    // Rollout lock update after hit (`compact.rs:8020`).
    if mdata.effect == MoveEffect::Rollout && !called_by_sleeptalk && state.mons[side][att_slot].is_alive() {
        if prev_rollout_cnt == 0 && hit_main_hp && !target_fainted {
            state.set_locked_first_hit_recv(foe, true);
        }
        if prev_rollout_cnt >= 4 {
            // Mark 5th hit complete (`5`): matches Battle's `HitCount == 5` across any ForceSwitch
            // and is cleared to `0` at EOT in `exec_residuals_castle`.
            state.set_rollout_cnt(side, 5);
        } else {
            state.set_rollout_slot(side, move_slot);
            state.set_rollout_cnt(side, prev_rollout_cnt + 1);
        }
    }

    // Destiny Bond trigger when target faints from direct hit!
    if target_fainted && def_had_dbond && state.mons[side][att_slot].is_alive() {
        state.mons[side][att_slot].set_hp(0);
        obs.on_indirect_damage(side, 0, IndirectDmgSource::DestinyBond);
        mark_fainted(state, side, att_slot, obs);
        ctx.set(TurnCtx::DBOND, foe);
    }

    // Drain (1/2 dealt).
    if (mdata.flags & MF_DRAIN_HALF) != 0 && total_dealt > 0 && state.mons[side][att_slot].is_alive()
    {
        let heal = (total_dealt / 2).max(1);
        let cur = state.mons[side][att_slot].hp();
        let nhp = (cur + heal).min(att_spec.max_hp());
        state.mons[side][att_slot].set_hp(nhp);
        obs.on_heal(side, nhp, HealSource::Drain, 0);
    }

    // Recoil (1/4 dealt); Gen 2 skips recoil when hitting a Substitute (or Struggle vs Ghost).
    if (mdata.flags & MF_RECOIL_QTR) != 0
        && total_dealt > 0
        && !def_had_sub
        && !(is_struggle && def_spec.has_type(TYPE_GHOST))
        && state.mons[side][att_slot].is_alive()
    {
        let rec = (total_dealt / 4).max(1);
        let nhp = state.mons[side][att_slot].hp().saturating_sub(rec);
        state.mons[side][att_slot].set_hp(nhp);
        obs.on_indirect_damage(side, nhp, IndirectDmgSource::Recoil);
        if nhp == 0 {
            ctx.recoil_ko_side = (side + 1) as u8;
            mark_fainted(state, side, att_slot, obs);
        }
    }

    // Hyper Beam always recharges on hit in Gen 2 (even if it KO'd the target!).
    if mdata.effect == MoveEffect::HyperBeam && state.mons[side][att_slot].is_alive() {
        state.set_must_recharge(side, true);
    }

    // Rapid Spin clears user's Spikes & Leech Seed (on hit, even vs Sub).
    if mdata.effect == MoveEffect::RapidSpin && state.mons[side][att_slot].is_alive() {
        if state.has_spikes(side) {
            state.set_spikes(side, false);
            obs.on_side_cond(side, PubSideCond::Spikes, false);
        }
        if state.has_vol(side, vol_flag::LEECH_SEED) {
            state.clear_vol(side, vol_flag::LEECH_SEED);
            obs.on_end_vol(side, PubVol::LeechSeed);
        }
    }

    // Secondary effects via shared helper.
    let mut tri_pick: Option<u32> = None;
    if mdata.sec_kind != SecKind::None
        && !is_twineedle
        && !target_fainted
        && hit_main_hp
        && state.mons[foe][def_slot].is_alive()
    {
        tri_pick = exec_secondary_effect(state, info, ctx, side, mdata, rng, obs);
    }

    // King's Rock flinch (30/256) on eligible moves if target didn't faint and hit main HP.
    if info.has_any_kings_rock()
        && att_had_kings_rock
        && !target_fainted
        && hit_main_hp
        && !ctx.has(TurnCtx::FLINCH, foe)
        && (mdata.flags & MF_KINGS_ROCK) != 0
        && rng.random_chance(30, 256)
    {
        ctx.set(TurnCtx::FLINCH, foe);
    }

    // Defrost defender AFTER secondaries (`FrzAfterMoveSecondary`): burn-capable moves or Tri Attack Burn roll!
    if !target_fainted
        && hit_main_hp
        && state.mons[foe][def_slot].is_alive()
        && state.mons[foe][def_slot].status() == Status::Frz
        && ((mdata.sec_kind == SecKind::Status && mdata.sec_param == Status::Brn as u8)
            || (mdata.sec_kind == SecKind::TriAttack && tri_pick == Some(1)))
    {
        state.mons[foe][def_slot].set_status(Status::None);
        obs.on_cure_status(foe, Status::Frz as u8);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn calc_present_damage(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    att_slot: usize,
    def_slot: usize,
    att_item: &ItemData,
    att_stat_item_kind: u8,
    att_present_type_num: u8,
    def_stat_item_kind: u8,
    def_present_type_num: u8,
    bp_val: i32,
    type_mod: i8,
    ignore_boosts: bool,
    is_crit: bool,
    has_type_item: bool,
    is_stab: bool,
) -> i32 {
    let eff_pct = match type_mod {
        -1 => 50.0,
        -2 => 25.0,
        _ => 100.0,
    };
    let stage_mult = |b: i8| -> f64 {
        let c = b.clamp(-6, 6);
        if c >= 0 { (2 + c) as f64 / 2.0 } else { 2.0 / (2 - c) as f64 }
    };
    let mut p_atk = 100.0 / (200.0 - eff_pct);
    if !ignore_boosts {
        p_atk *= stage_mult(state.boost(side, stat_idx::ATK));
    }
    if att_item.kind == ItemKind::ThickClub && att_stat_item_kind == STAT_ITEM_THICK_CLUB {
        p_atk *= 2.0;
    }
    if p_atk > 999.0 {
        p_atk = 999.0;
    }
    if !ignore_boosts && state.mons[side][att_slot].status() == Status::Brn {
        p_atk /= 2.0;
    }
    let mut p_def = (att_present_type_num as f64).max(1.0);
    if !ignore_boosts {
        p_def *= stage_mult(state.boost(foe, stat_idx::DEF));
    }
    let def_item = state.mon_item_data(info, foe, def_slot);
    if def_item.kind == ItemKind::MetalPowder && def_stat_item_kind == STAT_ITEM_METAL_POWDER {
        p_def *= 1.5;
    }
    if !ignore_boosts && state.reflect_turns(foe) > 0 {
        p_def *= 2.0;
    }
    if p_def > 999.0 {
        p_def = 999.0;
    }
    if p_atk >= 256.0 || p_def >= 256.0 {
        p_atk /= 4.0;
        p_def /= 4.0;
    }
    if p_def <= 0.0 {
        p_def = 1.0;
    }
    let def_t = def_present_type_num as f64;
    let mut d = ((def_t * 6.0 * (bp_val as f64) * p_atk / p_def) / 50.0).floor() as i32;
    if is_crit {
        d <<= 1;
    }
    if has_type_item {
        d += d / 10;
    }
    d = d.clamp(0, 997) + 2;
    if is_stab {
        d += d >> 1;
    }
    if type_mod < 0 {
        d >>= if type_mod <= -2 { 2 } else { 1 };
    }
    d
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_beat_up<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    att_slot: usize,
    def_slot: usize,
    ctx: &mut TurnCtx,
    rng: &mut R,
    obs: &mut O,
) {
    let att_spec = *info.mon(side, att_slot);
    let def_spec = *info.mon(foe, def_slot);
    let def_base = def_spec.species_data().base_def.max(1) as i32;
    let def_had_dbond = state.has_vol(foe, vol_flag::DESTINY_BOND);
    let mut order = [att_slot, 0, 0];
    let mut k = 1;
    for s in 0..3 {
        if s != att_slot {
            order[k] = s;
            k += 1;
        }
    }
    let mut hit_main_hp = false;
    let mut main_dealt = 0u16;
    let mut target_fainted = false;
    for &s in &order {
        if !state.mons[foe][def_slot].is_alive() {
            break;
        }
        let m = &state.mons[side][s];
        // Castle `Probe 11D`/`12D2`: active user hits even if statused; bench excluded if statused!
        if !m.is_alive() || (s != att_slot && m.status() != Status::None) {
            continue;
        }
        // Crit roll per Beat Up hit (uses attacker's Focus Energy / Scope Lens / Stick / Lucky Punch).
        let mut stage = 0u8;
        if state.has_vol(side, vol_flag::FOCUS_ENERGY) {
            stage += 1;
        }
        let ik = state.mon_item_data(info, side, att_slot).kind;
        let sik = att_spec.species_data().stat_item_kind;
        if ik == ItemKind::ScopeLens {
            stage += 1;
        } else if (ik == ItemKind::Stick && sik == STAT_ITEM_STICK)
            || (ik == ItemKind::LuckyPunch && sik == STAT_ITEM_LUCKY_PUNCH)
        {
            stage = stage.max(2);
        }
        let (num, den) = crit_stage_num_den(stage);
        let is_crit = rng.random_chance(num, den);

        let sp = info.mon(side, s);
        let atk_base = sp.species_data().base_atk.max(1) as i32;
        let lvl = sp.level() as i32;
        let base = castle_damage_base(
            lvl,
            10,
            atk_base,
            def_base,
            false,
            false,
            is_crit,
            false,
            Weather::None,
            TYPE_NONE,
            false,
            0,
            false,
            1,
            1,
        );
        let roll = rng.damage_roll();
        let mut d = apply_castle_roll(base, roll).clamp(0, 9999) as u16;
        let hitting_sub = state.sub_hp[foe] > 0;
        if !hitting_sub && ctx.has(TurnCtx::ENDURE, foe) && d >= state.mons[foe][def_slot].hp() {
            d = state.mons[foe][def_slot].hp().saturating_sub(1);
        }
        let dealt = apply_damage_to_side(state, info, foe, d, false, true, rng, obs);
        if !hitting_sub {
            hit_main_hp = true;
            main_dealt = dealt;
            let nhp = state.mons[foe][def_slot].hp();
            obs.on_direct_hit(foe, nhp, is_crit);
            if nhp == 0 {
                mark_fainted(state, foe, def_slot, obs);
                target_fainted = true;
                break;
            }
        } else {
            obs.on_sub_hit(foe, is_crit, state.sub_hp[foe] == 0);
        }
    }
    if target_fainted && def_had_dbond && state.mons[side][att_slot].is_alive() {
        state.mons[side][att_slot].set_hp(0);
        obs.on_indirect_damage(side, 0, IndirectDmgSource::DestinyBond);
        mark_fainted(state, side, att_slot, obs);
        ctx.set(TurnCtx::DBOND, foe);
    }
    if main_dealt > 0 && hit_main_hp {
        ctx.hurt_dmg[foe] = main_dealt;
        ctx.hurt_cat[foe] = 2;
    }
    if !target_fainted
        && hit_main_hp
        && !ctx.has(TurnCtx::FLINCH, foe)
        && state.mon_item_data(info, side, att_slot).kind == ItemKind::KingsRock
        && rng.random_chance(30, 256)
    {
        ctx.set(TurnCtx::FLINCH, foe);
    }
}

// =========================================================================
// Damage, Status Infliction, Berries, AfterMoveSelf & EOT Residuals
// =========================================================================

#[inline]
fn apply_damage_to_side<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    mut dmg: u16,
    bypass_sub: bool,
    allow_focus_band: bool,
    rng: &mut R,
    obs: &mut O,
) -> u16 {
    let slot = state.active_idx(side);
    if !bypass_sub && state.sub_hp[side] > 0 {
        let dealt = dmg.min(state.sub_hp[side] as u16);
        state.sub_hp[side] -= dealt as u8;
        return dealt;
    }
    let cur = state.mons[side][slot].hp();
    if cur == 0 {
        return 0;
    }
    if allow_focus_band
        && info.has_any_focus_band()
        && dmg >= cur
        && state.mon_item_data(info, side, slot).kind == ItemKind::FocusBand
        && rng.random_chance(30, 256)
    {
        obs.on_activate_item(side, ITEM_FOCUSBAND);
        dmg = cur.saturating_sub(1);
    }
    let dealt = dmg.min(cur);
    let nhp = cur - dealt;
    state.mons[side][slot].set_hp(nhp);
    dealt
}

#[inline]
fn mark_fainted<O: ObsSink>(state: &mut BattleState, side: usize, slot: usize, obs: &mut O) {
    state.mons[side][slot].set_hp(0);
    state.mons[side][slot].set_status(Status::Fnt);
    state.boosts_tc[side] = NEUTRAL_BOOSTS_TC;
    state.sub_hp[side] = 0;
    state.active_vol[side] = 4u32 << 13;
    state.set_must_recharge(side, false);
    state.set_mist(side, false);
    state.set_foresight(side, false);
    let foe = side ^ 1;
    state.clear_vol(foe, vol_flag::TRAPPED | vol_flag::ATTRACT);
    state.set_locked_first_hit_recv(foe, false);
    state.set_locked_first_hit_recv(side, false);
    state.set_foresight(foe, false);
    obs.on_faint(side, slot);
}

fn try_inflict_status<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    target_side: usize,
    status_code: u8,
    from_tri_attack: bool,
    rng: &mut R,
    obs: &mut O,
) {
    let slot = state.active_idx(target_side);
    if !state.mons[target_side][slot].is_alive()
        || state.mons[target_side][slot].status() != Status::None
        || state.sub_hp[target_side] > 0
        || state.safeguard_turns(target_side) > 0
    {
        return;
    }
    let spec = info.mon(target_side, slot);
    let st = Status::from_u8(status_code);
    match st {
        Status::Slp => {
            // Castle #9: Blocking Sleep Clause (including Rest), NO forfeit!
            for s in 0..3 {
                if s != slot
                    && state.mons[target_side][s].is_alive()
                    && state.mons[target_side][s].status() == Status::Slp
                {
                    return;
                }
            }
            // Castle #10: non-Rest sleep 1..=4 skipped turns (`counter = 2..=5`).
            let turns = (2 + rng.random(4)) as u8;
            state.mons[target_side][slot].set_status(Status::Slp);
            state.mons[target_side][slot].set_sleep_turns(turns);
        }
        Status::Frz => {
            if !from_tri_attack
                && (spec.has_type(TYPE_ICE) || state.weather() == Weather::Sun)
            {
                return;
            }
            // Castle #11: Tri Attack bypasses Freeze Clause.
            if !from_tri_attack {
                for s in 0..3 {
                    if state.mons[target_side][s].is_alive()
                        && state.mons[target_side][s].status() == Status::Frz
                    {
                        return;
                    }
                }
            }
            state.mons[target_side][slot].set_status(Status::Frz);
        }
        Status::Brn => {
            if !from_tri_attack && spec.has_type(TYPE_FIRE) {
                return;
            }
            state.mons[target_side][slot].set_status(Status::Brn);
        }
        Status::Psn | Status::Tox => {
            if spec.has_type(TYPE_POISON) || spec.has_type(TYPE_STEEL) {
                return;
            }
            state.mons[target_side][slot].set_status(st);
            if st == Status::Tox {
                // `tc = 1` encodes `residualdmg` active with `c = 0`.
                state.set_toxic_counter(target_side, 1);
            }
        }
        Status::Par => {
            state.mons[target_side][slot].set_status(Status::Par);
        }
        _ => return,
    }
    obs.on_status(target_side, status_code);
}

/// Castle status berry check (`Miracle`, `Mint`, `PRZCure`, `PSNCure`, `Burnt`, `Ice`).
#[inline(always)]
fn check_status_berry_castle<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    obs: &mut O,
) {
    if !info.has_any_status_berry() {
        return;
    }
    let s = side & 1;
    let slot = state.active_idx(s);
    let st = state.mons[s][slot].status();
    let conf = state.confusion_turns(s) > 0;
    if (st == Status::None && !conf) || st == Status::Fnt {
        return;
    }
    let item_id = state.mon_item(info, s, slot);
    // Bit 1 of `ItemData.flags` is `is_status_berry`: skip cold call for Leftovers/Thick Club/etc.!
    if (ITEM_TABLE[item_id as usize].flags & 2) == 0 {
        return;
    }
    check_status_berry_castle_slow(state, info, s, slot, item_id, st, conf, obs);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_status_berry_castle_slow<O: ObsSink>(
    state: &mut BattleState,
    _info: &BattleStatic,
    side: usize,
    slot: usize,
    item_id: u8,
    st: Status,
    conf: bool,
    obs: &mut O,
) {
    let side = side & 1;
    let slot = if slot < 3 { slot } else { return };
    let kind = ITEM_TABLE[item_id as usize].kind;

    let triggered = match kind {
        ItemKind::MiracleBerry => st != Status::None || conf,
        ItemKind::MintBerry => st == Status::Slp,
        ItemKind::PrzCureBerry => st == Status::Par,
        ItemKind::PsnCureBerry => st == Status::Psn || st == Status::Tox,
        ItemKind::BurntBerry => st == Status::Frz,
        // Castle #33 (`Probe 6`): Ice Berry cures BOTH Burn AND Confusion; Bitter Berry is inert in Castle PBS!
        ItemKind::IceBerry => st == Status::Brn || conf,
        _ => false,
    };
    if !triggered {
        return;
    }

    // Castle #13 (`Probe 11B`): Miracle Berry curing Sleep while Nightmare is active leaves MIRACLE_NIGHTMARE!
    if kind == ItemKind::MiracleBerry
        && st == Status::Slp
        && state.has_vol(side, vol_flag::NIGHTMARE)
    {
        state.set_vol(side, vol_flag::MIRACLE_NIGHTMARE);
    } else if st == Status::Slp {
        state.clear_vol(side, vol_flag::NIGHTMARE);
    }

    if kind == ItemKind::MiracleBerry {
        state.mons[side][slot].set_status(Status::None);
        state.set_confusion_turns(side, 0);
        state.set_toxic_counter(side, 0);
    } else if kind == ItemKind::IceBerry {
        if st == Status::Brn {
            state.mons[side][slot].set_status(Status::None);
        }
        if conf {
            state.set_confusion_turns(side, 0);
        }
    } else {
        state.mons[side][slot].set_status(Status::None);
        if st == Status::Tox {
            state.set_toxic_counter(side, 0);
        }
    }
    state.set_item_src(side, slot, 0);
    obs.on_end_item(side, item_id);
    if kind == ItemKind::MiracleBerry {
        if st != Status::None {
            obs.on_cure_status(side, st as u8);
        }
        if conf {
            obs.on_end_vol(side, PubVol::Confusion);
        }
    } else if kind == ItemKind::IceBerry {
        if st == Status::Brn {
            obs.on_cure_status(side, Status::Brn as u8);
        }
        if conf {
            obs.on_end_vol(side, PubVol::Confusion);
        }
    } else if st != Status::None {
        obs.on_cure_status(side, st as u8);
    }
    if st == Status::Slp && kind != ItemKind::MiracleBerry {
        // Nightmare cleared with non-Miracle sleep cure
        obs.on_end_vol(side, PubVol::Nightmare);
    }
}

/// Gen 2 `onAfterMoveSelf` slip damage (Burn/Poison/Toxic -> Leech Seed -> Nightmare -> Curse).
#[inline(always)]
fn exec_after_move_self<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    obs: &mut O,
) {
    let foe = side ^ 1;
    let slot = state.active_idx(side);
    let foe_slot = state.active_idx(foe);
    if (state.active_vol[foe] & vol_flag::DESTINY_BOND) != 0 && state.mons[foe][foe_slot].is_alive() {
        state.clear_vol(foe, vol_flag::DESTINY_BOND);
    }
    if !state.mons[side][slot].is_alive() || !state.mons[foe][foe_slot].is_alive() {
        return;
    }
    let st = state.mons[side][slot].status();
    let has_slip_st = matches!(st, Status::Brn | Status::Psn | Status::Tox);
    let has_slip_vol =
        (state.active_vol[side] & (vol_flag::LEECH_SEED | vol_flag::NIGHTMARE | vol_flag::CURSE)) != 0;
    if !has_slip_st && !has_slip_vol {
        return;
    }
    exec_after_move_self_slow(state, info, side, foe, slot, foe_slot, st, obs);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn exec_after_move_self_slow<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    foe: usize,
    slot: usize,
    foe_slot: usize,
    st: Status,
    obs: &mut O,
) {
    let max_hp = info.mon(side, slot).max_hp();
    let q8 = (max_hp / 8).max(1);
    let q16 = (max_hp / 16).max(1);

    match st {
        Status::Brn => {
            let nhp = state.mons[side][slot].hp().saturating_sub(q8);
            state.mons[side][slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Brn);
            if nhp == 0 {
                mark_fainted(state, side, slot, obs);
                return;
            }
        }
        Status::Psn => {
            let tc = state.toxic_counter(side);
            let slip = if tc > 0 {
                let c_new = (tc.saturating_sub(1) + 1).min(15);
                state.set_toxic_counter(side, (c_new + 1).min(15));
                q16.saturating_mul(c_new as u16)
            } else {
                q8
            };
            let nhp = state.mons[side][slot].hp().saturating_sub(slip);
            state.mons[side][slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Psn);
            if nhp == 0 {
                mark_fainted(state, side, slot, obs);
                return;
            }
        }
        Status::Tox => {
            let tc = state.toxic_counter(side);
            let c_new = (tc.saturating_sub(1) + 1).min(15);
            state.set_toxic_counter(side, (c_new + 1).min(15));
            let slip = q16.saturating_mul(c_new as u16);
            let nhp = state.mons[side][slot].hp().saturating_sub(slip);
            state.mons[side][slot].set_hp(nhp);
            obs.on_indirect_damage(side, nhp, IndirectDmgSource::Tox);
            if nhp == 0 {
                mark_fainted(state, side, slot, obs);
                return;
            }
        }
        _ => {}
    }

    if state.has_vol(side, vol_flag::LEECH_SEED) {
        let cur = state.mons[side][slot].hp();
        let dealt = q8.min(cur);
        let nhp = cur - dealt;
        state.mons[side][slot].set_hp(nhp);
        obs.on_indirect_damage(side, nhp, IndirectDmgSource::LeechSeed);
        if state.mons[foe][foe_slot].is_alive() {
            let foe_max = info.mon(foe, foe_slot).max_hp();
            let fhp = state.mons[foe][foe_slot].hp();
            let f_nhp = (fhp + dealt).min(foe_max);
            state.mons[foe][foe_slot].set_hp(f_nhp);
            if f_nhp > fhp {
                obs.on_heal(foe, f_nhp, HealSource::LeechSeed, 0);
            }
        }
        if nhp == 0 {
            mark_fainted(state, side, slot, obs);
            return;
        }
    }

    if state.has_vol(side, vol_flag::NIGHTMARE)
        && (state.mons[side][slot].status() == Status::Slp
            || state.has_vol(side, vol_flag::MIRACLE_NIGHTMARE))
    {
        let slip = (max_hp / 4).max(1);
        let nhp = state.mons[side][slot].hp().saturating_sub(slip);
        state.mons[side][slot].set_hp(nhp);
        obs.on_indirect_damage(side, nhp, IndirectDmgSource::Nightmare);
        if nhp == 0 {
            mark_fainted(state, side, slot, obs);
            return;
        }
    }

    if state.has_vol(side, vol_flag::CURSE) {
        let slip = (max_hp / 4).max(1);
        let nhp = state.mons[side][slot].hp().saturating_sub(slip);
        state.mons[side][slot].set_hp(nhp);
        obs.on_indirect_damage(side, nhp, IndirectDmgSource::Curse);
        if nhp == 0 {
            mark_fainted(state, side, slot, obs);
        }
    }
}

/// Castle PBS strict `1P -> 2P` end-of-turn `Residual`.
#[inline(always)]
fn exec_residuals_castle<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &TurnCtx,
    rng: &mut R,
    obs: &mut O,
) {
    let mut any_ko = false;

    // 1. Screens & Safeguard expiry (1P -> 2P) — fast-skip when none active.
    if ((state.side_ctrl[0] | state.side_ctrl[1]) & 0x0FF8) != 0 {
        exec_eot_screens(state, obs);
    }

    // 2. Weather countdown & Sandstorm 1/8 (1P -> 2P; 1v1 mutual KO = Tie).
    if (state.items_field & (3 << 18)) != 0 {
        if exec_eot_weather(state, info, &mut any_ko, obs) {
            return;
        }
    }

    // 3. Perish Song countdown (1P -> 2P).
    if ((state.active_vol[0] | state.active_vol[1]) & (7 << 8)) != 0 {
        if exec_eot_perish(state, &mut any_ko, obs) {
            return;
        }
    }

    // 4. Per-side Items -> Freeze Thaw -> Encore countdown & Stall reset (1P then 2P).
    for side in 0..2 {
        let slot = state.active_idx(side);
        let mon_hp_st = state.mons[side][slot].hp_status;
        let cur = mon_hp_st & 0x3FF;
        if cur == 0 {
            continue;
        }
        let spec = info.mon(side, slot);
        let item_id = state.mon_item_fast(info, side, slot, spec.item);
        if item_id != ITEM_NONE {
            if item_id == ITEM_LEFTOVERS {
                let max_hp = spec.max_hp();
                if cur < max_hp {
                    let heal = (max_hp / 16).max(1);
                    let nhp = (cur + heal).min(max_hp);
                    state.mons[side][slot].set_hp(nhp);
                    obs.on_item_trigger(side, ITEM_LEFTOVERS);
                    obs.on_heal(side, nhp, HealSource::Leftovers, ITEM_LEFTOVERS);
                }
            } else {
                let idata = &ITEM_TABLE[item_id as usize];
                if (idata.flags & 1) != 0 {
                    // Pre-filter berries inline so healthy/high-HP mons never hit the cold EOT helper!
                    let need_eot = if (idata.flags & 2) != 0 {
                        (mon_hp_st & (7 << 10)) != 0 || state.confusion_turns(side) > 0
                    } else if idata.heal_amount != 0 {
                        cur < spec.max_hp() / 2
                    } else {
                        idata.kind == ItemKind::MysteryBerry
                    };
                    if need_eot {
                        exec_eot_rare_item(state, info, side, slot, item_id, idata, obs);
                    }
                }
            }
        }

        // Freeze natural thaw (25/256; Leftovers/GoldBerry never change status, rare status berry might!).
        if (mon_hp_st & (7 << 10)) == ((Status::Frz as u16) << 10)
            && state.mons[side][slot].status() == Status::Frz
            && rng.random_chance(25, 256)
        {
            state.mons[side][slot].set_status(Status::None);
            obs.on_cure_status(side, Status::Frz as u8);
        }

        // Combined fast-skip for Encore, Stall counter, and Rollout/Recharge expiry (all 0 on ~96% of turns!).
        if (state.active_vol[side] & ((7 << 3) | (3 << 11) | (7 << 16))) != 0
            || (ctx.turn_cut_skipped_mask & (1u8 << side)) != 0
        {
            let et = state.encore_turns(side);
            if et > 0 {
                let rem = et - 1;
                let es = state.encore_slot(side);
                if rem == 0 || state.mons[side][slot].pp[es & 3] == 0 {
                    state.set_encore_turns(side, 0);
                    state.set_encore_slot(side, 0);
                    obs.on_end_vol(side, PubVol::Encore);
                } else {
                    state.set_encore_turns(side, rem);
                }
            }
            if !state.stalled_this_turn(side) && state.stall_counter(side) != 0 {
                state.set_stall_counter(side, 0);
            }
            let rc = state.rollout_cnt(side);
            if (ctx.turn_cut_skipped_mask & (1u8 << side)) != 0 {
                if rc > 0 {
                    state.set_rollout_cnt(side, 0);
                }
                if state.must_recharge(side) {
                    state.set_must_recharge(side, false);
                }
            } else if rc == 5 {
                state.set_rollout_cnt(side, 0);
            }
        }
    }
    if (state.items_field & (0b11 << 29)) != 0 {
        state.clear_stalled_this_turn();
    }

    if any_ko {
        check_faints(state, info, ctx, rng, obs);
    }
}

#[cold]
#[inline(never)]
fn exec_eot_screens<O: ObsSink>(state: &mut BattleState, obs: &mut O) {
    for side in 0..2 {
        let r = state.reflect_turns(side);
        if r > 0 {
            state.set_reflect_turns(side, r - 1);
            if r == 1 {
                obs.on_side_cond(side, PubSideCond::Reflect, false);
            }
        }
        let l = state.lightscreen_turns(side);
        if l > 0 {
            state.set_lightscreen_turns(side, l - 1);
            if l == 1 {
                obs.on_side_cond(side, PubSideCond::LightScreen, false);
            }
        }
        let sg = state.safeguard_turns(side);
        if sg > 0 {
            state.set_safeguard_turns(side, sg - 1);
            if sg == 1 {
                obs.on_side_cond(side, PubSideCond::Safeguard, false);
            }
        }
    }
}

#[cold]
#[inline(never)]
fn exec_eot_weather<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    any_ko: &mut bool,
    obs: &mut O,
) -> bool {
    let w = state.weather();
    let wt = state.weather_turns().saturating_sub(1);
    if wt == 0 {
        state.set_weather(Weather::None, 0);
        obs.on_weather(Weather::None as u8);
    } else {
        state.set_weather(w, wt);
        if w == Weather::Sandstorm {
            for side in 0..2 {
                let slot = state.active_idx(side);
                if !state.mons[side][slot].is_alive() {
                    continue;
                }
                let spec = info.mon(side, slot);
                if !spec.has_type(TYPE_ROCK)
                    && !spec.has_type(TYPE_GROUND)
                    && !spec.has_type(TYPE_STEEL)
                {
                    let dmg = (spec.max_hp() / 8).max(1);
                    let nhp = state.mons[side][slot].hp().saturating_sub(dmg);
                    state.mons[side][slot].set_hp(nhp);
                    obs.on_indirect_damage(side, nhp, IndirectDmgSource::Sandstorm);
                    if nhp == 0 {
                        *any_ko = true;
                        mark_fainted(state, side, slot, obs);
                    }
                }
            }
            let a0 = state.alive_count(0);
            let a1 = state.alive_count(1);
            if a0 == 0 && a1 == 0 {
                state.set_winner(Winner::Tie);
                obs.on_winner(Winner::Tie);
                return true;
            } else if a0 == 0 {
                state.set_winner(Winner::P2);
                obs.on_winner(Winner::P2);
                return true;
            } else if a1 == 0 {
                state.set_winner(Winner::P1);
                obs.on_winner(Winner::P1);
                return true;
            }
        }
    }
    false
}

#[cold]
#[inline(never)]
fn exec_eot_perish<O: ObsSink>(
    state: &mut BattleState,
    any_ko: &mut bool,
    obs: &mut O,
) -> bool {
    for side in 0..2 {
        let pt = state.perish_turns(side);
        let slot = state.active_idx(side);
        if pt > 0 && state.mons[side][slot].is_alive() {
            let rem = pt - 1;
            state.set_perish_turns(side, rem);
            let pv = match rem {
                3 => PubVol::Perish3,
                2 => PubVol::Perish2,
                1 => PubVol::Perish1,
                _ => PubVol::Perish0,
            };
            obs.on_start_vol(side, pv);
            if rem == 0 {
                *any_ko = true;
                mark_fainted(state, side, slot, obs);
            }
        }
    }
    let a0 = state.alive_count(0);
    let a1 = state.alive_count(1);
    if a0 == 0 && a1 == 0 {
        let p1_cast = state.perish_caster(0);
        let p2_cast = state.perish_caster(1);
        let win = if p1_cast ^ p2_cast {
            if p1_cast { Winner::P2 } else { Winner::P1 }
        } else {
            Winner::Tie
        };
        state.set_winner(win);
        obs.on_winner(win);
        return true;
    } else if a0 == 0 {
        state.set_winner(Winner::P2);
        obs.on_winner(Winner::P2);
        return true;
    } else if a1 == 0 {
        state.set_winner(Winner::P1);
        obs.on_winner(Winner::P1);
        return true;
    }
    false
}

#[cold]
#[inline(never)]
fn exec_eot_rare_item<O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    side: usize,
    slot: usize,
    item_id: u8,
    idata: &ItemData,
    obs: &mut O,
) {
    let spec = info.mon(side, slot);
    let max_hp = spec.max_hp();
    match idata.kind {
        ItemKind::GoldBerry | ItemKind::Berry | ItemKind::BerryJuice => {
            // Castle #31: strict `hp < floor(max_hp / 2)`.
            let cur = state.mons[side][slot].hp();
            if cur < max_hp / 2 {
                let nhp = (cur + idata.heal_amount as u16).min(max_hp);
                state.mons[side][slot].set_hp(nhp);
                state.set_item_src(side, slot, 0);
                obs.on_end_item(side, item_id);
                obs.on_heal(side, nhp, HealSource::Item, item_id);
            }
        }
        ItemKind::MiracleBerry
        | ItemKind::MintBerry
        | ItemKind::PrzCureBerry
        | ItemKind::PsnCureBerry
        | ItemKind::BurntBerry
        | ItemKind::IceBerry => {
            check_status_berry_castle(state, info, side, obs);
        }
        ItemKind::MysteryBerry => {
            // Castle #36: +5 PP with NO maxpp clamp!
            let nm = spec.num_moves();
            for m in 0..nm {
                if state.mons[side][slot].pp[m] == 0 {
                    state.mons[side][slot].pp[m] = 5;
                    state.set_item_src(side, slot, 0);
                    obs.on_end_item(side, item_id);
                    break;
                }
            }
        }
        _ => {}
    }
}

#[cold]
#[inline(never)]
fn check_faints<R: BattleRng, O: ObsSink>(
    state: &mut BattleState,
    info: &BattleStatic,
    ctx: &TurnCtx,
    rng: &mut R,
    obs: &mut O,
) {
    let a0 = state.alive_count(0);
    let a1 = state.alive_count(1);
    if a0 == 0 && a1 == 0 {
        let win = if ctx.self_ko_side != 0 {
            if ctx.self_ko_side == 1 { Winner::P2 } else { Winner::P1 }
        } else if ctx.dbond_mask() == 1 {
            Winner::P2
        } else if ctx.dbond_mask() == 2 {
            Winner::P1
        } else if ctx.recoil_ko_side != 0 {
            // Castle `recoil_1v1_attacker_wins`: attacker wins mutual recoil KO!
            if ctx.recoil_ko_side == 1 { Winner::P1 } else { Winner::P2 }
        } else {
            Winner::Tie
        };
        state.set_winner(win);
        obs.on_winner(win);
        return;
    } else if a0 == 0 {
        state.set_winner(Winner::P2);
        obs.on_winner(Winner::P2);
        return;
    } else if a1 == 0 {
        state.set_winner(Winner::P1);
        obs.on_winner(Winner::P1);
        return;
    }

    // Auto-switch sole remaining bench mon ONLY when every fainted side has exactly 1 bench mon
    // (single faint with 1 bench, or dual faint where BOTH sides have 1 bench).
    // On dual faint where one side has 1 bench and the other has 2 bench, enter `ForceSwitchBoth`
    // so both replacements land simultaneously (exact Castle PBS / `Battle` parity!).
    let f0_pre = !state.active_mon(0).is_alive();
    let f1_pre = !state.active_mon(1).is_alive();
    let can_auto0 = !f0_pre || a0 == 1;
    let can_auto1 = !f1_pre || a1 == 1;
    let mut any_auto = false;
    if (f0_pre || f1_pre) && can_auto0 && can_auto1 {
        for side in 0..2 {
            if !state.active_mon(side).is_alive() && state.alive_count(side) == 1 {
                if let Some(sole) = first_alive_bench(state, side) {
                    exec_switch(state, info, side, sole, SwitchKind::FaintReplace, rng, obs);
                    any_auto = true;
                }
            }
        }
    }
    if any_auto {
        let a0 = state.alive_count(0);
        let a1 = state.alive_count(1);
        if a0 == 0 && a1 == 0 {
            state.set_winner(Winner::Tie);
            obs.on_winner(Winner::Tie);
            return;
        } else if a0 == 0 {
            state.set_winner(Winner::P2);
            obs.on_winner(Winner::P2);
            return;
        } else if a1 == 0 {
            state.set_winner(Winner::P1);
            obs.on_winner(Winner::P1);
            return;
        }
    }

    let f0 = !state.active_mon(0).is_alive();
    let f1 = !state.active_mon(1).is_alive();
    if !f0 && !f1 {
        return;
    }

    let next_phase = match (f0, f1) {
        (true, true) => Phase::ForceSwitchBoth,
        (true, false) => Phase::ForceSwitchP1,
        (false, true) => Phase::ForceSwitchP2,
        (false, false) => Phase::Normal,
    };
    state.set_phase(next_phase);
}
