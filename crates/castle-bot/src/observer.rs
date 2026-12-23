//! Single 100%-sound deductive `Observer` (`AGENTS.md` P2, `ARCHITECTURE.md §3.1`)
//! for Gen 2 Gym Leader's Castle (`castle-free`, 3-of-6, `Lv.50–55`, `sum <= 155`, `L_TURN = 0`).
//!
//! Consumes the unified Showdown/Castle protocol stream (`push_line`, including `Wait` and
//! `Terminal` frames) plus our own private request (`ingest_own_request`). Zero probabilistic
//! guesses live here; every bound and exclusion is mathematically sound (`deduction_conflicts == 0`).

use gen2_castle_engine::dex_data::{
    hidden_power_type_from_name, is_excluded_move, item_from_name, move_from_name,
    normalize_id, species_from_name, type_is_physical, ItemKind, MoveEffect, SecKind,
    ITEM_BERSERKGENE, ITEM_BERRY, ITEM_BERRYJUICE, ITEM_BRIGHTPOWDER,
    ITEM_BURNTBERRY, ITEM_COUNT, ITEM_FOCUSBAND, ITEM_GOLDBERRY, ITEM_ICEBERRY, ITEM_KINGSROCK,
    ITEM_LEFTOVERS, ITEM_LIGHTBALL, ITEM_METALPOWDER, ITEM_MINTBERRY, ITEM_MIRACLEBERRY,
    ITEM_MYSTERYBERRY, ITEM_NONE, ITEM_PRZCUREBERRY, ITEM_PSNCUREBERRY, ITEM_QUICKCLAW,
    ITEM_TABLE, ITEM_THICKCLUB, MF_ALWAYS_HIT, MF_DRAIN_HALF, MF_KINGS_ROCK, MOVE_BATONPASS,
    MOVE_DEFENSECURL, MOVE_ENCORE, MOVE_EXPLOSION, MOVE_HIDDENPOWER, MOVE_HYPERBEAM, MOVE_MINIMIZE,
    MOVE_NONE, MOVE_PERISHSONG, MOVE_PURSUIT, MOVE_ROLLOUT, MOVE_SELFDESTRUCT, MOVE_SLEEPTALK,
    MOVE_STRUGGLE, MOVE_TABLE, SPECIES_OBS_META,
    SPECIES_TABLE, STAT_ITEM_LIGHT_BALL, STAT_ITEM_METAL_POWDER, STAT_ITEM_THICK_CLUB,
    TYPE_DARK, TYPE_FIGHTING,
};
use gen2_castle_engine::step::{
    apply_boost_stage, apply_castle_roll, castle_damage_base, castle_speed_x3360, type_effectiveness,
};
use gen2_castle_engine::{MonStatic, Status, Weather};
use serde_json::Value;

/// All 20 unordered 3-mon subsets of a 6-mon roster (`0..6`).
pub const SUBSETS_6_3: [[u8; 3]; 20] = [
    [0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 1, 5], [0, 2, 3],
    [0, 2, 4], [0, 2, 5], [0, 3, 4], [0, 3, 5], [0, 4, 5],
    [1, 2, 3], [1, 2, 4], [1, 2, 5], [1, 3, 4], [1, 3, 5],
    [1, 4, 5], [2, 3, 4], [2, 3, 5], [2, 4, 5], [3, 4, 5],
];

/// Gen 2 Castle exact stat formula for HP (`effort_lvl ∈ 0..=63`, `dv ∈ 0..=15`).
/// Note: cartridge max stat-exp (65535) yields effort term 64; Castle PBS uses 0..=63.
/// We allow `effort_lvl ∈ 0..=64` for upper bounds so both Castle PBS and PS Stadium 2
/// feeds remain 100% sound.
#[inline]
pub const fn calc_hp_stat(base_hp: u8, level: u8, dv: u8, effort_lvl: u8) -> u16 {
    ((2 * base_hp as u32 + 2 * dv as u32 + effort_lvl as u32) * level as u32 / 100
        + level as u32
        + 10) as u16
}

/// Gen 2 Castle exact stat formula for non-HP stats (`effort_lvl ∈ 0..=64`, `dv ∈ 0..=15`).
#[inline]
pub const fn calc_other_stat(base: u8, level: u8, dv: u8, effort_lvl: u8) -> u16 {
    ((2 * base as u32 + 2 * dv as u32 + effort_lvl as u32) * level as u32 / 100 + 5) as u16
}

/// Castle rational stage multiplier `(num, den)` for `stage ∈ -6..=6`.
#[inline]
pub const fn stage_num_den(stage: i8) -> (u32, u32) {
    match stage {
        -6 => (25, 100),
        -5 => (28, 100),
        -4 => (33, 100),
        -3 => (40, 100),
        -2 => (50, 100),
        -1 => (66, 100),
        0 => (100, 100),
        1 => (150, 100),
        2 => (200, 100),
        3 => (250, 100),
        4 => (300, 100),
        5 => (350, 100),
        _ => (400, 100),
    }
}

/// PS Stadium 2 integer effective speed (`(raw * num) / den` truncation, for non-Castle feeds).
#[inline]
pub fn castle_eff_speed(raw_spe: u16, stage: i8, paralyzed: bool) -> u16 {
    let (num, den) = stage_num_den(stage);
    let mut s = ((raw_spe as u32 * num) / den).clamp(1, 999);
    if paralyzed {
        s = (s / 4).max(1);
    }
    s as u16
}

/// Feed-aware effective speed key: exact `castle_speed_x3360` for Castle PBS (`castle_exact_acc`),
/// or integer `stage_num_den` for PS Stadium 2 / Refuge feeds.
#[inline]
fn effective_speed_key(raw_spe: u16, stage: i8, paralyzed: bool, is_castle: bool) -> u32 {
    if is_castle {
        castle_speed_x3360(raw_spe as i32, stage, paralyzed)
    } else {
        castle_eff_speed(raw_spe, stage, paralyzed) as u32
    }
}

/// 16-bit mask of legal `Hidden Power` types (bit `t - 1` for `t ∈ TYPE_FIGHTING..=TYPE_DARK`)
/// allowed by `(species, gender)`.
pub fn hp_types_for_gender(species: u8, gender: u8) -> u16 {
    let meta = SPECIES_OBS_META[species as usize];
    if meta.fixed_gender != 0 || gender == 0 {
        return u16::MAX;
    }
    let thresh = meta.female_thresh_16;
    let mut mask = 0u16;
    for atk_dv in 0..16u8 {
        let is_f = atk_dv < thresh;
        let matches = if gender == 2 { is_f } else { !is_f };
        if matches {
            // `hp_type_idx = ((atk_dv & 3) << 2) | (def_dv & 3)` in `0..=15` -> `TYPE_FIGHTING + idx`.
            mask |= 0x000F << (4 * (atk_dv & 3));
        }
    }
    if mask == 0 { u16::MAX } else { mask }
}

/// Inclusive `(atk_dv_lo, atk_dv_hi)` range allowed by `(species, gender)`.
pub fn atk_dv_range_for_gender(species: u8, gender: u8) -> (u8, u8) {
    let meta = SPECIES_OBS_META[species as usize];
    if meta.fixed_gender != 0 || gender == 0 {
        return (0, 15);
    }
    let thresh = meta.female_thresh_16;
    if gender == 2 {
        (0, thresh.saturating_sub(1).min(15))
    } else {
        (thresh.min(15), 15)
    }
}

/// 16-bit mask of `HP_DV ∈ 0..=15` capable of realizing exact `obs_maxhp` for `(species, level)`
/// with some legal `effort_hp ∈ 0..=64`.
pub fn hp_dv_mask_for_maxhp(species: u8, level: u8, obs_maxhp: u16) -> u16 {
    let base_hp = SPECIES_TABLE[species as usize].base_hp;
    let mut mask = 0u16;
    for dv in 0..16u8 {
        let lo = calc_hp_stat(base_hp, level, dv, 0);
        let hi = calc_hp_stat(base_hp, level, dv, 64);
        if obs_maxhp >= lo && obs_maxhp <= hi {
            mask |= 1u16 << dv;
        }
    }
    mask
}

/// Convert a 16-bit `hp_dv_mask` into the implied 16-bit `hp_type_mask`
/// (`HP_DV` bits 3 and 2 equal `Atk_DV & 1` and `Def_DV & 1`!).
pub fn hp_type_mask_from_hp_dv_mask(hp_dv_mask: u16) -> u16 {
    let mut tmask = 0u16;
    for hp_dv in 0..16u8 {
        if (hp_dv_mask & (1u16 << hp_dv)) == 0 {
            continue;
        }
        let atk_lsb = (hp_dv >> 3) & 1;
        let def_lsb = (hp_dv >> 2) & 1;
        // Legal `(atk_mod4, def_mod4)` matching `(atk_lsb, def_lsb)`:
        for a2 in [atk_lsb, atk_lsb | 2] {
            for d2 in [def_lsb, def_lsb | 2] {
                let idx = (a2 << 2) | d2;
                tmask |= 1u16 << idx;
            }
        }
    }
    tmask
}

/// Convert a 16-bit `hp_type_mask` into the implied 16-bit `hp_dv_mask`.
pub fn hp_dv_mask_from_hp_type_mask(hp_type_mask: u16) -> u16 {
    let mut dmask = 0u16;
    for idx in 0..16u8 {
        if (hp_type_mask & (1u16 << idx)) == 0 {
            continue;
        }
        let atk_lsb = (idx >> 2) & 1;
        let def_lsb = idx & 1;
        let hi_bits = (atk_lsb << 3) | (def_lsb << 2);
        // Any `(spe_lsb, spc_lsb)` in `0..=3` is valid:
        dmask |= 0x000F << hi_bits;
    }
    dmask
}

/// Gen 2 type effectiveness classification against `(def_t1, def_t2)` with optional `foresight`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EffKind {
    Immune,
    Resisted,
    #[default]
    Neutral,
    SuperEffective,
}

pub fn hp_types_with_effectiveness(def_t1: u8, def_t2: u8, foresight: bool, eff: EffKind) -> u16 {
    let mut mask = 0u16;
    for idx in 0..16u8 {
        let att_t = TYPE_FIGHTING + idx;
        let (modifier, immune) = type_effectiveness(att_t, def_t1, def_t2, foresight);
        let actual = if immune {
            EffKind::Immune
        } else if modifier > 0 {
            EffKind::SuperEffective
        } else if modifier < 0 {
            EffKind::Resisted
        } else {
            EffKind::Neutral
        };
        if actual == eff {
            mask |= 1u16 << idx;
        }
    }
    mask
}

/// Bit mask of all 8 Physical Hidden Power types (`TYPE_FIGHTING..=TYPE_STEEL`, indices `0..=7`).
pub const HP_MASK_PHYSICAL: u16 = 0x00FF;
/// Bit mask of all 8 Special Hidden Power types (`TYPE_FIRE..=TYPE_DARK`, indices `8..=15`).
pub const HP_MASK_SPECIAL: u16 = 0xFF00;

/// Bit helper for 64-bit `excluded_items` mask (`ItemId ∈ 1..=62`).
#[inline(always)]
pub const fn item_bit(item_id: u8) -> u64 {
    if item_id == 0 || item_id >= 64 {
        0
    } else {
        1u64 << (item_id as u32)
    }
}

/// Hit-time snapshot of a damage event for Soft `Belief` likelihoods & deductive bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsDamageEvent {
    pub turn: u16,
    pub att_side: u8,
    pub att_slot: u8,
    pub def_side: u8,
    pub def_slot: u8,
    pub move_id: u8,
    pub dmg_lo: u16,
    pub dmg_hi: u16,
    pub crit: bool,
    pub att_stage: i8,
    pub def_stage: i8,
    pub att_stage_spec: i8,
    pub def_stage_spec: i8,
    pub att_burned: bool,
    pub screen_up: bool,
    pub lightscreen_up: bool,
    pub foresight: bool,
    pub def_minimize: bool,
    pub weather: Weather,
    pub exact_hp: bool,
    pub eff: EffKind,
    /// Hit-time snapshot of known live items (prevents later `Thief` from repricing earlier hits).
    pub att_live_item: Option<Option<u8>>,
    pub def_live_item: Option<Option<u8>>,
    /// True iff defender switched out immediately after a `Pursuit` hit (80 BP intercept).
    pub pursuit_doubled: bool,
}

/// Complete sound deductive state for one roster slot (`0..6`) of one side.
#[derive(Clone, Debug)]
pub struct MonObs {
    // Preview-public facts
    pub species: u8,
    pub level: u8,
    pub gender: u8, // 0=N, 1=M, 2=F
    pub has_item: bool,
    pub nickname: String,

    // Battle public state
    pub appeared: bool,
    pub fainted: bool,
    pub status: Status,
    pub sleep_turns: u8,
    pub is_rest_sleep: bool,
    pub observed_maxhp: Option<u16>,
    pub hp_num: u16,
    pub hp_den: u16,
    pub hp_exact: Option<u16>,
    pub hp_ever_damaged: bool,

    // Moves & PP
    pub revealed_moves: [u8; 4],
    pub n_revealed_moves: u8,
    pub move_pp_used: [u8; 4],
    pub struggled: bool,

    // Gen 2 DV coupling
    pub hp_dv_mask: u16,
    pub hp_type_mask: u16,

    // Items (`original_item` strictly separated from `live_item`!)
    pub original_item: Option<Option<u8>>,
    pub live_item: Option<Option<u8>>,
    pub gained_item: bool,
    /// If `gained_item` via `Thief`, the victim `(side, roster_slot)` whose original item was stolen.
    pub stolen_from: Option<(u8, u8)>,
    pub excluded_items: u64,
    pub proven_dmg_boost_item: bool,

    // Sound raw stat bounds `[lb, ub]`
    pub spe_lb: u16,
    pub spe_ub: u16,
    pub atk_lb: u16,
    pub atk_ub: u16,
    pub def_lb: u16,
    pub def_ub: u16,
    pub spa_lb: u16,
    pub spa_ub: u16,
    pub spd_lb: u16,
    pub spd_ub: u16,
}

impl MonObs {
    pub fn new(species: u8, level: u8, gender: u8, has_item: bool, nickname: String) -> Self {
        let sp = SPECIES_TABLE[species as usize];
        let meta = SPECIES_OBS_META[species as usize];
        let (atk_dv_lo, atk_dv_hi) = atk_dv_range_for_gender(species, gender);
        let hp_type_mask = hp_types_for_gender(species, gender);
        let hp_dv_mask = hp_dv_mask_from_hp_type_mask(hp_type_mask);

        let orig = if has_item { None } else { Some(None) };
        let excl = if has_item { 0 } else { u64::MAX ^ 1 };

        Self {
            species,
            level,
            gender,
            has_item,
            nickname,
            appeared: false,
            fainted: false,
            status: Status::None,
            sleep_turns: 0,
            is_rest_sleep: false,
            observed_maxhp: None,
            hp_num: 100,
            hp_den: 0,
            hp_exact: None,
            hp_ever_damaged: false,
            revealed_moves: [MOVE_NONE; 4],
            n_revealed_moves: 0,
            move_pp_used: [0; 4],
            struggled: false,
            hp_dv_mask,
            hp_type_mask,
            original_item: orig,
            live_item: orig,
            gained_item: false,
            stolen_from: None,
            excluded_items: excl,
            proven_dmg_boost_item: false,
            spe_lb: calc_other_stat(sp.base_spe, level, 0, 0),
            spe_ub: calc_other_stat(sp.base_spe, level, 15, 64),
            atk_lb: calc_other_stat(sp.base_atk, level, atk_dv_lo, 0),
            atk_ub: calc_other_stat(sp.base_atk, level, atk_dv_hi, 64),
            def_lb: calc_other_stat(sp.base_def, level, 0, 0),
            def_ub: calc_other_stat(sp.base_def, level, 15, 64),
            spa_lb: calc_other_stat(meta.base_spa, level, 0, 0),
            spa_ub: calc_other_stat(meta.base_spa, level, 15, 64),
            spd_lb: calc_other_stat(meta.base_spd, level, 0, 0),
            spd_ub: calc_other_stat(meta.base_spd, level, 15, 64),
        }
    }

    #[inline]
    pub fn has_revealed_move(&self, move_id: u8) -> bool {
        self.revealed_moves[..self.n_revealed_moves as usize].contains(&move_id)
    }

    #[inline]
    pub fn is_item_excluded(&self, item_id: u8) -> bool {
        (self.excluded_items & item_bit(item_id)) != 0
    }

    /// True iff this mon could still currently hold `item_id`.
    #[inline]
    pub fn can_currently_hold(&self, item_id: u8) -> bool {
        if item_id == ITEM_NONE {
            return !self.has_item || self.live_item == Some(None);
        }
        match self.live_item {
            Some(Some(cur)) => cur == item_id,
            Some(None) => false,
            None => self.has_item && !self.is_item_excluded(item_id),
        }
    }

    /// Sound `[lo, hi]` HP interval given a candidate `max_hp`.
    pub fn hp_interval(&self, max_hp: u16) -> (u16, u16) {
        if self.fainted {
            return (0, 0);
        }
        if let Some(ex) = self.hp_exact {
            return (ex.min(max_hp), ex.min(max_hp));
        }
        if self.hp_den == 0 {
            return (max_hp, max_hp);
        }
        if self.hp_num == 0 {
            return (0, 0);
        }
        if self.hp_num >= self.hp_den {
            return (max_hp, max_hp);
        }
        // Conservative Showdown rounding inversion (`round` / `ceil` / `floor` safe):
        let d = self.hp_den as u32;
        let n = self.hp_num as u32;
        let m = max_hp as u32;
        let lo = ((n.saturating_sub(1) * m) / d).max(1) as u16;
        let hi = (((n + 1) * m + d - 1) / d).min(m) as u16;
        (lo.min(hi), hi)
    }

    /// Intersect `hp_dv_mask` & `hp_type_mask` to fixed point. Returns false on conflict.
    fn propagate_dv_masks(&mut self) -> bool {
        let new_t = self.hp_type_mask & hp_type_mask_from_hp_dv_mask(self.hp_dv_mask);
        let new_d = self.hp_dv_mask & hp_dv_mask_from_hp_type_mask(new_t);
        self.hp_type_mask = new_t;
        self.hp_dv_mask = new_d;
        self.hp_type_mask != 0 && self.hp_dv_mask != 0
    }
}

/// Complete public side state tracked by `Observer`.
#[derive(Clone, Debug)]
pub struct SideObs {
    pub roster: Vec<MonObs>,
    /// Bitmask over `SUBSETS_6_3` (`0..20`) of legal 3-mon subsets consistent with
    /// `appeared` and `sum(level) <= 155`.
    pub legal_pick_mask: u32,
    /// True iff `appeared` mons exceeded `sum(level) <= 155` (can happen in unvalidated
    /// free-play `PS.cgi` rooms when a human mis-picks two Lv55s); when set, `legal_pick_mask`
    /// relaxes the level-sum cap so Belief never starves to 0 worlds.
    pub lv_sum_violated: bool,
    /// Very first active slot sent out by this side (lead; never overwritten by later switches).
    pub lead_slot: Option<usize>,
    pub active_slot: Option<usize>,
    pub boosts: [i8; 7],
    pub toxic_counter: u8,
    pub spikes: bool,
    pub reflect: u8,
    pub lightscreen: u8,
    pub safeguard: u8,
    pub mist: bool,
    pub foresight: bool,
    pub must_recharge: bool,
    pub sub_active: bool,
    pub sub_hp: u16,
    pub confusion: bool,
    pub encore: bool,
    pub perish_turns: u8,
    pub perish_caster: bool,
    pub curse: bool,
    pub leech_seed: bool,
    pub trapped: bool,
    pub destiny_bond: bool,
    pub attract: bool,
    pub defense_curl: bool,
    pub minimize: bool,
    pub nightmare: bool,
    pub focus_energy: bool,
    pub stall_counter: u8,
    pub last_move: u8,
    pub spite_cleared: bool,
    pub rollout_cnt: u8,
    pub rollout_move: u8,
    pub locked_first_hit_recv: bool,
    pub transformed: bool,
    /// Active 2-turn charging move key (e.g. `"fly"`, `"dig"`, `"solarbeam"`) for `OwnTrackerView`.
    pub charging_move: Option<String>,
    /// Active multi-turn locked move key (e.g. `"outrage"`, `"thrash"`, `"petaldance"`) for `OwnTrackerView`.
    pub locked_move: Option<String>,
    /// Active Encored move key for `OwnTrackerView`.
    pub encore_move: Option<String>,
    /// Most recently attempted move key (including excluded moves) for Encore/lockedmove tracking.
    pub last_move_key: Option<String>,
    /// True while active mon is locked in `Bide`.
    pub biding: bool,
}

impl Default for SideObs {
    fn default() -> Self {
        Self {
            roster: Vec::with_capacity(6),
            legal_pick_mask: 0,
            lv_sum_violated: false,
            lead_slot: None,
            active_slot: None,
            boosts: [0; 7],
            toxic_counter: 0,
            spikes: false,
            reflect: 0,
            lightscreen: 0,
            safeguard: 0,
            mist: false,
            foresight: false,
            must_recharge: false,
            sub_active: false,
            sub_hp: 0,
            confusion: false,
            encore: false,
            perish_turns: 0,
            perish_caster: false,
            curse: false,
            leech_seed: false,
            trapped: false,
            destiny_bond: false,
            attract: false,
            defense_curl: false,
            minimize: false,
            nightmare: false,
            focus_energy: false,
            stall_counter: 0,
            last_move: MOVE_NONE,
            spite_cleared: false,
            rollout_cnt: 0,
            rollout_move: MOVE_NONE,
            locked_first_hit_recv: false,
            transformed: false,
            charging_move: None,
            locked_move: None,
            encore_move: None,
            last_move_key: None,
            biding: false,
        }
    }
}

impl SideObs {
    pub fn clear_volatiles(&mut self, baton_pass: bool) {
        if !baton_pass {
            self.boosts = [0; 7];
            self.curse = false;
            self.leech_seed = false;
            self.trapped = false;
            self.defense_curl = false;
            self.minimize = false;
            self.focus_energy = false;
            self.confusion = false;
            self.sub_active = false;
            self.sub_hp = 0;
            self.perish_turns = 0;
            self.perish_caster = false;
            self.transformed = false;
        }
        self.toxic_counter = 0;
        self.encore = false;
        self.destiny_bond = false;
        self.attract = false;
        self.nightmare = false;
        self.mist = false;
        self.foresight = false;
        self.must_recharge = false;
        self.stall_counter = 0;
        self.last_move = MOVE_NONE;
        self.spite_cleared = false;
        self.rollout_cnt = 0;
        self.rollout_move = MOVE_NONE;
        self.locked_first_hit_recv = false;
        self.charging_move = None;
        self.locked_move = None;
        self.encore_move = None;
        self.last_move_key = None;
        self.biding = false;
    }

    pub fn recompute_legal_pick_mask(&mut self) -> bool {
        let n = self.roster.len();
        if !(3..=6).contains(&n) {
            return true;
        }
        let mut appeared_bits = 0u8;
        for (i, m) in self.roster.iter().enumerate() {
            if m.appeared {
                appeared_bits |= 1u8 << i;
            }
        }
        if appeared_bits.count_ones() > 3 {
            self.legal_pick_mask = 0;
            return false;
        }
        let mut mask = 0u32;
        let mut relaxed_mask = 0u32;
        for (idx, sub) in SUBSETS_6_3.iter().enumerate() {
            if sub.iter().any(|&r| (r as usize) >= n) {
                continue;
            }
            let sub_bits = (1u8 << sub[0]) | (1u8 << sub[1]) | (1u8 << sub[2]);
            if (appeared_bits & !sub_bits) != 0 {
                continue;
            }
            relaxed_mask |= 1u32 << idx;
            let lv_sum = self.roster[sub[0] as usize].level as u16
                + self.roster[sub[1] as usize].level as u16
                + self.roster[sub[2] as usize].level as u16;
            if lv_sum <= 155 {
                mask |= 1u32 << idx;
            }
        }
        if mask == 0 && relaxed_mask != 0 {
            // Opponent mis-picked `sum(level) > 155` in an unvalidated free-play room:
            // record the rule violation explicitly and relax the mask so Belief never starves.
            self.lv_sum_violated = true;
            self.legal_pick_mask = relaxed_mask;
            return true;
        }
        self.legal_pick_mask = mask;
        mask != 0
    }

    #[inline]
    pub fn legal_pick_count(&self) -> u32 {
        self.legal_pick_mask.count_ones()
    }

    #[inline]
    pub fn revealed_count(&self) -> usize {
        self.roster.iter().filter(|m| m.appeared).count()
    }

    #[inline]
    pub fn fainted_count(&self) -> usize {
        self.roster.iter().filter(|m| m.fainted).count()
    }

    #[inline]
    pub fn alive_count(&self) -> usize {
        3usize.saturating_sub(self.fainted_count())
    }

    pub fn find_slot(&self, ident_name: &str, details_species: Option<&str>) -> Option<usize> {
        if let Some(sp_str) = details_species {
            if let Some(sp) = species_from_name(sp_str) {
                if let Some(idx) = self.roster.iter().position(|m| m.species == sp) {
                    return Some(idx);
                }
            }
        }
        if let Some(idx) = self.roster.iter().position(|m| m.nickname == ident_name) {
            return Some(idx);
        }
        if let Some(sp) = species_from_name(ident_name) {
            if let Some(idx) = self.roster.iter().position(|m| m.species == sp) {
                return Some(idx);
            }
        }
        None
    }
}

/// Per-turn ephemeral action context used to derive sound speed, accuracy, flinch, and damage bounds.
#[derive(Clone, Debug, Default)]
struct TurnTrace {
    /// Snapshot of speed stages & paralysis at TURN START (before Move 1 mutates them via
    /// Curse, Agility, Icy Wind, Body Slam / Thunder Wave paralysis, etc.!).
    turn_start_spe_stage: [i8; 2],
    turn_start_par: [bool; 2],
    /// First side that attempted a normal move (`priority == 0`, not switch/BP/Pursuit) this turn.
    first_normal_actor: Option<(usize, u8)>,
    second_normal_actor: Option<(usize, u8)>,
    quick_claw_procced: [bool; 2],
    leftovers_healed: [bool; 2],
    pending_bp_side: Option<usize>,
    /// Current active move being resolved for attaching `-supereffective`/`-resisted`/`-immune`/`-crit`/`-damage`/`-miss`.
    cur_actor: Option<usize>,
    cur_move: u8,
    cur_from_sleeptalk: bool,
    cur_crit: bool,
    cur_eff: EffKind,
    cur_hit_sub: bool,
    cur_protected: bool,
    cur_failed: bool,
    /// Snapshot of attacker's/defender's pre-damage stages at move declaration time.
    cur_att_stage_phys: i8,
    cur_att_stage_spec: i8,
    cur_def_stage_phys: i8,
    cur_def_stage_spec: i8,
    cur_acc_boost: i8,
    cur_eva_boost: i8,
    /// Sides that suffered a faint during this turn (guards EOT Leftovers exclusion on turn-cut).
    any_faint: bool,
    /// Sides that activated Protect/Detect/Endure/FocusBand this turn (persists across attacker's `|move|`).
    protected_this_turn: [bool; 2],
    endured_this_turn: [bool; 2],
    focus_band_procced: [bool; 2],
    stalled_this_turn: [bool; 2],
    /// Sides that attempted a move or were blocked by `|cant|` this turn (Turn-Cut tracking).
    acted_this_turn: [bool; 2],
    /// Sides that switched during this turn (guards speed deduction).
    switched_this_turn: [bool; 2],
    /// `(target_side, damage_events_idx)` if `Pursuit` just dealt damage this turn.
    cur_pursuit_ev: Option<(usize, usize)>,
}

/// Configuration flags governing feed-specific Castle vs. Showdown protocol exactness.
#[derive(Clone, Copy, Debug)]
pub struct ObserverConfig {
    /// True for `castle-free` (`PS.cgi` / `gen2-castle-referee`): `100%` accuracy moves have
    /// `thresh == 255` (never miss without `BrightPowder`). Set `false` for `PsStadium2` logs
    /// which carry the `1/256` miss bug.
    pub castle_exact_acc: bool,
    /// True if the protocol feed explicitly prints `Quick Claw` activations (Castle HTML).
    /// False for feeds where `Quick Claw` can be silent (`nc2000-engine` / `gen2-castle-referee`).
    pub quick_claw_announced: bool,
    /// True if the protocol feed always emits exact integer HP (`PS.cgi` Castle HTML).
    pub exact_hp_feed: bool,
}

impl Default for ObserverConfig {
    fn default() -> Self {
        Self {
            castle_exact_acc: true,
            quick_claw_announced: false,
            exact_hp_feed: false,
        }
    }
}

/// Voluntary Normal-phase turn action observed for a side (strictly public protocol events).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ObservedTurnAction {
    #[default]
    None,
    /// Voluntary Normal-phase move (`move_id`), excluding Sleep Talk children, Struggle, and forced locks.
    Move(u8),
    /// Voluntary Normal-phase switch into roster slot `0..6` (excluding lead send-out, drag, faint replacement, BP).
    Switch(usize),
    /// Involuntary / locked action (`cant`, Encore, Rollout continuation, Struggle) — skip Bayesian action update.
    Involuntary,
}

/// Single information-symmetric deductive `Observer` for `gen2-castle`.
#[derive(Clone, Debug)]
pub struct Observer {
    pub side: usize,
    pub cfg: ObserverConfig,
    pub sides: [SideObs; 2],
    pub own_exact_stats: [Option<[u16; 6]>; 6], // [max_hp, atk, def, spa, spd, spe] per own roster slot
    pub own_exact_items: [Option<u8>; 6],
    pub turn: u16,
    pub weather: Weather,
    pub weather_turns: u8,
    pub finished: bool,
    pub winner: Option<usize>,
    pub out_of_scope: bool,
    pub deduction_conflicts: u32,
    pub pending_bp_side: Option<usize>,
    pub residuals_done: bool,
    pub damage_events: Vec<ObsDamageEvent>,
    pub cur_turn_action: [ObservedTurnAction; 2],
    pub last_completed_turn: u16,
    pub last_turn_action: [ObservedTurnAction; 2],
    trace: TurnTrace,
}

impl Observer {
    pub fn new(side: usize) -> Self {
        Self::with_config(side, ObserverConfig::default())
    }

    pub fn with_config(side: usize, cfg: ObserverConfig) -> Self {
        Self {
            side: side & 1,
            cfg,
            sides: [SideObs::default(), SideObs::default()],
            own_exact_stats: [None; 6],
            own_exact_items: [None; 6],
            turn: 0,
            weather: Weather::None,
            weather_turns: 0,
            finished: false,
            winner: None,
            out_of_scope: false,
            deduction_conflicts: 0,
            pending_bp_side: None,
            residuals_done: false,
            damage_events: Vec::new(),
            cur_turn_action: [ObservedTurnAction::None; 2],
            last_completed_turn: 0,
            last_turn_action: [ObservedTurnAction::None; 2],
            trace: TurnTrace::default(),
        }
    }

    #[inline]
    pub fn opp_side(&self) -> usize {
        self.side ^ 1
    }

    /// True iff `side`'s roster slot `slot` is fainted.
    #[inline]
    pub fn mon_fainted(&self, side: usize, slot: usize) -> bool {
        self.sides[side & 1]
            .roster
            .get(slot)
            .is_some_and(|m| m.fainted)
    }

    /// Active roster slot index on `side`, if any.
    #[inline]
    pub fn side_active_slot(&self, side: usize) -> Option<usize> {
        self.sides[side & 1].active_slot
    }

    /// Canonical Showdown status code for `(side, slot)` (`""`, `"slp"`, `"par"`, `"frz"`,
    /// `"brn"`, `"psn"`, `"tox"`, `"fnt"`).
    #[inline]
    pub fn mon_status_str(&self, side: usize, slot: usize) -> &'static str {
        let Some(m) = self.sides[side & 1].roster.get(slot) else {
            return "";
        };
        if m.fainted {
            return "fnt";
        }
        match m.status {
            Status::None => "",
            Status::Slp => "slp",
            Status::Par => "par",
            Status::Frz => "frz",
            Status::Brn => "brn",
            Status::Psn => "psn",
            Status::Tox => "tox",
            Status::Fnt => "fnt",
        }
    }

    /// True iff `side`'s active mon is currently transformed and matches `slot`.
    #[inline]
    pub fn mon_is_transformed(&self, side: usize, slot: usize) -> bool {
        let s = &self.sides[side & 1];
        s.transformed && s.active_slot == Some(slot)
    }

    /// Enable or disable exact integer HP feed parsing (true for Castle `PS.cgi` and Refuge).
    #[inline]
    pub fn set_exact_hp_feed(&mut self, exact: bool) {
        self.cfg.exact_hp_feed = exact;
    }

    /// True iff the opponent revealed any non-preview set information (moves, item, exclusions,
    /// max HP, or narrowed Hidden Power DV/type bounds).
    pub fn has_opp_set_evidence(&self) -> bool {
        self.opp().roster.iter().any(|m| {
            m.n_revealed_moves > 0
                || m.original_item.is_some()
                || m.excluded_items != 0
                || m.observed_maxhp.is_some()
                || m.hp_type_mask != hp_types_for_gender(m.species, m.gender)
        })
    }

    /// Bijective multiset match of opponent preview rosters by `(species, level, gender, has_item)`
    /// independent of slot order. Returns `perm[cur_slot] = prev_slot` when matched.
    pub fn match_preview_shell(cur: &[MonObs], prev: &[MonObs]) -> Option<Vec<usize>> {
        if cur.is_empty() || cur.len() != prev.len() {
            return None;
        }
        let mut used = vec![false; prev.len()];
        let mut perm = Vec::with_capacity(cur.len());
        for cm in cur {
            let pos = prev.iter().enumerate().position(|(j, pm)| {
                !used[j]
                    && pm.species == cm.species
                    && pm.level == cm.level
                    && pm.gender == cm.gender
                    && pm.has_item == cm.has_item
            })?;
            used[pos] = true;
            perm.push(pos);
        }
        Some(perm)
    }

    /// Attempt to merge prior-match opponent set evidence (`prev`, from an earlier game against
    /// the same public shell) onto a clone of `self` for hypothesis `S` (same team).
    ///
    /// Returns `None` if `prev` has no set evidence, the public preview shell does not match,
    /// OR any current-match deduction contradicts `prev` (e.g. Leftovers skipped after being
    /// revealed in `prev`, conflicting item, >4 distinct moves, conflicting max HP or HP type).
    pub fn try_merge_rematch(&self, prev: &Observer) -> Option<Observer> {
        if !prev.has_opp_set_evidence() {
            return None;
        }
        let cur_opp = self.opp();
        let prev_opp = prev.opp();
        let perm = Self::match_preview_shell(&cur_opp.roster, &prev_opp.roster)?;
        let mut merged = self.clone();
        let opp_side = self.opp_side();

        for (cur_slot, &prev_slot) in perm.iter().enumerate() {
            let pm = &prev_opp.roster[prev_slot];
            let cm = &mut merged.sides[opp_side].roster[cur_slot];

            // 1. Original item consistency & exclusion check
            if let Some(prev_orig) = pm.original_item {
                if let Some(cur_orig) = cm.original_item {
                    if cur_orig != prev_orig {
                        return None;
                    }
                }
                if let Some(pit) = prev_orig {
                    if !cm.has_item || cm.is_item_excluded(pit) {
                        return None;
                    }
                }
            }
            if let Some(Some(cit)) = cm.original_item {
                if pm.is_item_excluded(cit) {
                    return None;
                }
            }
            let combined_excl = cm.excluded_items | pm.excluded_items;
            if let Some(Some(orig_it)) = cm.original_item.or(pm.original_item) {
                if (combined_excl & item_bit(orig_it)) != 0 {
                    return None;
                }
            }

            // 2. Revealed moves union must fit in <= 4 slots
            let mut moves = cm.revealed_moves;
            let mut n_moves = cm.n_revealed_moves as usize;
            let mut pp_used = cm.move_pp_used;
            for k in 0..pm.n_revealed_moves as usize {
                let mv = pm.revealed_moves[k];
                if mv == MOVE_NONE || moves[..n_moves].contains(&mv) {
                    continue;
                }
                if n_moves >= 4 {
                    return None;
                }
                moves[n_moves] = mv;
                pp_used[n_moves] = 0;
                n_moves += 1;
            }

            // 3. Max HP & coupled DV / Hidden Power masks
            if let (Some(cmh), Some(pmh)) = (cm.observed_maxhp, pm.observed_maxhp) {
                if cmh != pmh {
                    return None;
                }
            }
            let dv_mask = cm.hp_dv_mask & pm.hp_dv_mask;
            let type_mask = cm.hp_type_mask & pm.hp_type_mask;
            if dv_mask == 0 || type_mask == 0 {
                return None;
            }

            // 4. Stat bounds intersection (refute on empty interval)
            let intersect = |a_lo: u16, a_hi: u16, b_lo: u16, b_hi: u16| -> Option<(u16, u16)> {
                let lo = a_lo.max(b_lo);
                let hi = a_hi.min(b_hi);
                (lo <= hi).then_some((lo, hi))
            };
            let (spe_lb, spe_ub) = intersect(cm.spe_lb, cm.spe_ub, pm.spe_lb, pm.spe_ub)?;
            let (atk_lb, atk_ub) = intersect(cm.atk_lb, cm.atk_ub, pm.atk_lb, pm.atk_ub)?;
            let (def_lb, def_ub) = intersect(cm.def_lb, cm.def_ub, pm.def_lb, pm.def_ub)?;
            let (spa_lb, spa_ub) = intersect(cm.spa_lb, cm.spa_ub, pm.spa_lb, pm.spa_ub)?;
            let (spd_lb, spd_ub) = intersect(cm.spd_lb, cm.spd_ub, pm.spd_lb, pm.spd_ub)?;

            // Apply merged facts onto `cm`
            if cm.original_item.is_none() {
                cm.original_item = pm.original_item;
            }
            cm.excluded_items = combined_excl;
            cm.proven_dmg_boost_item |= pm.proven_dmg_boost_item;
            cm.revealed_moves = moves;
            cm.n_revealed_moves = n_moves as u8;
            cm.move_pp_used = pp_used;
            if cm.observed_maxhp.is_none() {
                cm.observed_maxhp = pm.observed_maxhp;
            }
            cm.hp_dv_mask = dv_mask;
            cm.hp_type_mask = type_mask;
            if !cm.propagate_dv_masks() {
                return None;
            }
            cm.spe_lb = spe_lb;
            cm.spe_ub = spe_ub;
            cm.atk_lb = atk_lb;
            cm.atk_ub = atk_ub;
            cm.def_lb = def_lb;
            cm.def_ub = def_ub;
            cm.spa_lb = spa_lb;
            cm.spa_ub = spa_ub;
            cm.spd_lb = spd_lb;
            cm.spd_ub = spd_ub;
        }

        // Propagate Item Clause exclusions only onto teammates without a proven duplicate item
        // (free-room Castle teams can legally carry multiple copies of the same item).
        for i in 0..merged.sides[opp_side].roster.len() {
            if let Some(Some(it)) = merged.sides[opp_side].roster[i].original_item {
                let bit = item_bit(it);
                for j in 0..merged.sides[opp_side].roster.len() {
                    if j != i && merged.sides[opp_side].roster[j].original_item != Some(Some(it)) {
                        merged.sides[opp_side].roster[j].excluded_items |= bit;
                    }
                }
            }
        }

        Some(merged)
    }

    /// Forced auto-move ID for our own active mon (Hyper Beam recharge, 2-turn charge,
    /// Rollout/Outrage/Thrash/Petal Dance lock, Encore, or Bide), if any.
    pub fn own_active_auto_move(&self) -> Option<String> {
        let s = self.own();
        if s.must_recharge {
            return Some("recharge".to_string());
        }
        if let Some(ref ch) = s.charging_move {
            return Some(ch.clone());
        }
        if s.rollout_cnt > 0 && s.rollout_move != MOVE_NONE {
            let key = gen2_castle_engine::dex_data::MOVE_KEYS
                .get(s.rollout_move as usize)
                .copied()
                .unwrap_or("");
            if !key.is_empty() {
                return Some(key.to_string());
            }
        }
        if let Some(ref lk) = s.locked_move {
            return Some(lk.clone());
        }
        if let Some(ref enc) = s.encore_move {
            return Some(enc.clone());
        }
        if s.biding {
            return Some("bide".to_string());
        }
        None
    }

    #[inline]
    pub fn own(&self) -> &SideObs {
        &self.sides[self.side]
    }

    #[inline]
    pub fn opp(&self) -> &SideObs {
        &self.sides[self.opp_side()]
    }

    /// True iff `min_alive == 1` (`3v1 / 2v1 / 1v1` Second-Half boundary in `ARCHITECTURE.md §1`).
    #[inline]
    pub fn is_second_half(&self) -> bool {
        let a0 = self.sides[0].alive_count();
        let a1 = self.sides[1].alive_count();
        a0 > 0 && a1 > 0 && a0.min(a1) == 1
    }

    /// Bitmask of sides skipped by Castle Turn-Cut whose Rollout/Recharge lock will expire at EOT.
    #[inline]
    pub fn turn_cut_skipped_mask(&self) -> u8 {
        if !self.trace.any_faint || self.pending_bp_side.is_some() {
            return 0;
        }
        let mut mask = 0u8;
        for s in 0..2 {
            let alive = self.sides[s]
                .active_slot
                .map(|sl| !self.sides[s].roster[sl].fainted)
                .unwrap_or(false);
            if alive
                && !self.trace.acted_this_turn[s]
                && !self.trace.switched_this_turn[s]
                && (self.sides[s].must_recharge || self.sides[s].rollout_cnt > 0)
            {
                mask |= 1u8 << s;
            }
        }
        mask
    }

    /// Populate own side's exact stats & starting items directly from a 6-mon [`MonStatic`]
    /// roster (used by pure-Rust self-play / probes to mirror `ingest_own_request` without JSON).
    pub fn ingest_own_roster(&mut self, roster: &[MonStatic; 6]) {
        let own = self.side;
        for (slot, m) in roster.iter().enumerate() {
            if m.species == 0 {
                continue;
            }
            self.own_exact_stats[slot] = Some([
                m.max_hp(),
                m.stat(0) as u16,
                m.stat(1) as u16,
                m.stat(2) as u16,
                m.stat(3) as u16,
                m.stat(4) as u16,
            ]);
            self.own_exact_items[slot] = if m.item != ITEM_NONE {
                Some(m.item)
            } else {
                None
            };
            if slot < self.sides[own].roster.len() {
                self.sides[own].roster[slot].observed_maxhp = Some(m.max_hp());
            }
        }
    }

    /// Ingest our own private request (`ps_request` / `raw_request` JSON) so we know our own
    /// exact stats (`spe`, `atk`, `def`, `spa`, `spd`, `max_hp`) and items for sound speed/damage bounds.
    /// Never reads any opponent data.
    pub fn ingest_own_request(&mut self, req: &Value) {
        let Some(pokes) = req.pointer("/side/pokemon").and_then(Value::as_array) else {
            return;
        };
        let own_side = self.side;
        for p in pokes {
            let Some(details) = p.get("details").and_then(Value::as_str) else {
                continue;
            };
            let (sp_str, _lv, _g) = parse_details(details);
            let ident_name = p
                .get("ident")
                .and_then(Value::as_str)
                .and_then(|s| s.split_once(": ").map(|x| x.1))
                .unwrap_or(sp_str);
            let Some(slot) = self.sides[own_side].find_slot(ident_name, Some(sp_str)) else {
                continue;
            };
            if slot >= 6 {
                continue;
            }
            let max_hp = p
                .get("condition")
                .and_then(Value::as_str)
                .and_then(|c| parse_condition(c).1)
                .unwrap_or(0);
            if let Some(st) = p.get("stats").and_then(Value::as_object) {
                let atk = st.get("atk").and_then(Value::as_u64).unwrap_or(0) as u16;
                let def = st.get("def").and_then(Value::as_u64).unwrap_or(0) as u16;
                let spa = st.get("spa").and_then(Value::as_u64).unwrap_or(0) as u16;
                let spd = st.get("spd").and_then(Value::as_u64).unwrap_or(0) as u16;
                let spe = st.get("spe").and_then(Value::as_u64).unwrap_or(0) as u16;
                if max_hp > 0 && spe > 0 {
                    self.own_exact_stats[slot] = Some([max_hp, atk, def, spa, spd, spe]);
                    let m = &mut self.sides[own_side].roster[slot];
                    m.observed_maxhp = Some(max_hp);
                    m.spe_lb = spe;
                    m.spe_ub = spe;
                    m.atk_lb = atk;
                    m.atk_ub = atk;
                    m.def_lb = def;
                    m.def_ub = def;
                    m.spa_lb = spa;
                    m.spa_ub = spa;
                    m.spd_lb = spd;
                    m.spd_ub = spd;
                }
            }
            if let Some(it_str) = p.get("item").and_then(Value::as_str) {
                if let Some(it_id) = item_from_name(it_str) {
                    self.own_exact_items[slot] = Some(it_id);
                }
            }
        }
    }

    /// Process a batch of public protocol lines (must be called on EVERY frame, including Wait/Terminal).
    pub fn push_lines(&mut self, lines: &[String]) {
        for ln in lines {
            self.push_line(ln);
        }
    }

    /// Process a single public protocol line (zero heap allocation for token splitting).
    pub fn push_line(&mut self, line: &str) {
        let trimmed = line.trim();
        if !trimmed.starts_with('|') {
            return;
        }
        let mut buf = [""; 12];
        let mut len = 0usize;
        for part in trimmed.split('|') {
            if len < buf.len() {
                buf[len] = part;
                len += 1;
            } else {
                break;
            }
        }
        if len < 2 {
            return;
        }
        let parts = &buf[..len];
        let cmd = parts[1];
        match cmd {
            "poke" if parts.len() >= 4 => self.handle_poke(&parts),
            "turn" if parts.len() >= 3 => self.handle_turn(&parts),
            "upkeep" => self.handle_upkeep(),
            "switch" | "drag" if parts.len() >= 4 => self.handle_switch(&parts, cmd == "drag"),
            "move" if parts.len() >= 4 => self.handle_move(&parts),
            "-damage" if parts.len() >= 4 => self.handle_damage(&parts),
            "-heal" if parts.len() >= 4 => self.handle_heal(&parts),
            "-sethp" if parts.len() >= 4 => self.handle_sethp(&parts),
            "-status" if parts.len() >= 4 => self.handle_status(&parts),
            "-curestatus" if parts.len() >= 4 => self.handle_curestatus(&parts),
            "-cureteam" if parts.len() >= 3 => self.handle_cureteam(&parts),
            "faint" if parts.len() >= 3 => self.handle_faint(&parts),
            "-boost" | "-unboost" if parts.len() >= 5 => self.handle_boost(&parts, cmd == "-unboost"),
            "-setboost" if parts.len() >= 5 => self.handle_setboost(&parts),
            "-copyboost" if parts.len() >= 4 => self.handle_copyboost(&parts),
            "-clearallboost" => {
                self.sides[0].boosts = [0; 7];
                self.sides[1].boosts = [0; 7];
            }
            "-start" if parts.len() >= 4 => self.handle_start(&parts),
            "-end" if parts.len() >= 4 => self.handle_end(&parts),
            "-prepare" if parts.len() >= 4 => self.handle_prepare(&parts),
            "-sidestart" if parts.len() >= 4 => self.handle_sidestart(&parts),
            "-sideend" if parts.len() >= 4 => self.handle_sideend(&parts),
            "-weather" if parts.len() >= 3 => self.handle_weather(&parts),
            "-item" if parts.len() >= 4 => self.handle_item_gain(&parts),
            "-enditem" if parts.len() >= 4 => self.handle_enditem(&parts),
            "-activate" if parts.len() >= 4 => self.handle_activate(&parts),
            "-transform" if parts.len() >= 3 => {
                if let Some((s, _)) = parse_ident(parts[2]) {
                    self.sides[s].transformed = true;
                }
                self.out_of_scope = true;
            }
            "-singlemove" if parts.len() >= 4 => self.handle_singlemove(&parts),
            "-singleturn" if parts.len() >= 4 => self.handle_singleturn(&parts),
            "-supereffective" => {
                self.trace.cur_eff = EffKind::SuperEffective;
                self.apply_hp_eff_if_hidden_power(EffKind::SuperEffective);
            }
            "-resisted" => {
                self.trace.cur_eff = EffKind::Resisted;
                self.apply_hp_eff_if_hidden_power(EffKind::Resisted);
            }
            "-immune" => {
                self.trace.cur_eff = EffKind::Immune;
                self.apply_hp_eff_if_hidden_power(EffKind::Immune);
                if let Some(att_s) = self.trace.cur_actor {
                    if self.trace.cur_move == MOVE_ROLLOUT && !self.trace.cur_from_sleeptalk {
                        self.sides[att_s].rollout_cnt = 0;
                        self.sides[att_s].rollout_move = MOVE_NONE;
                        self.sides[att_s ^ 1].locked_first_hit_recv = false;
                    }
                }
            }
            "-notarget" => {
                self.trace.cur_failed = true;
                if let Some(att_s) = self.trace.cur_actor {
                    if self.trace.cur_move == MOVE_ROLLOUT && !self.trace.cur_from_sleeptalk {
                        self.sides[att_s].rollout_cnt = 0;
                        self.sides[att_s].rollout_move = MOVE_NONE;
                        self.sides[att_s ^ 1].locked_first_hit_recv = false;
                    }
                }
            }
            "-crit" => {
                self.trace.cur_crit = true;
            }
            "-fail" => {
                self.trace.cur_failed = true;
                if let Some(att_s) = self.trace.cur_actor {
                    if self.trace.cur_move == MOVE_ROLLOUT && !self.trace.cur_from_sleeptalk {
                        self.sides[att_s].rollout_cnt = 0;
                        self.sides[att_s].rollout_move = MOVE_NONE;
                        self.sides[att_s ^ 1].locked_first_hit_recv = false;
                    } else if self.trace.cur_move == MOVE_BATONPASS
                        && self.pending_bp_side == Some(att_s)
                    {
                        self.pending_bp_side = None;
                        self.trace.pending_bp_side = None;
                    }
                }
            }
            "-miss" if parts.len() >= 3 => self.handle_miss(&parts),
            "cant" if parts.len() >= 4 => self.handle_cant(&parts),
            "win" if parts.len() >= 3 => {
                self.finished = true;
                let w = parts[2].trim();
                self.winner = if w.eq_ignore_ascii_case("p1") {
                    Some(0)
                } else if w.eq_ignore_ascii_case("p2") {
                    Some(1)
                } else {
                    None
                };
            }
            "tie" => {
                self.finished = true;
                self.winner = None;
            }
            _ => {}
        }
    }

    // -------------------------------------------------------------------------
    // Item deduction helpers (with Item Clause cross-mon propagation)
    // -------------------------------------------------------------------------

    fn record_original_item(&mut self, s: usize, slot: usize, item_id: u8) {
        let m = &mut self.sides[s].roster[slot];
        if m.gained_item {
            return;
        }
        if item_id != ITEM_NONE {
            if !m.has_item {
                self.deduction_conflicts += 1;
                return;
            }
            if m.is_item_excluded(item_id) {
                // Free-room Castle teams can legally hold duplicate items across slots; clear
                // any stale Item-Clause exclusion bit on direct reveal so `original_item` stays
                // self-consistent for rematch evidence.
                m.excluded_items &= !item_bit(item_id);
                self.deduction_conflicts += 1;
            }
            if let Some(prev) = m.original_item {
                if prev != Some(item_id) {
                    self.deduction_conflicts += 1;
                    return;
                }
            }
            m.original_item = Some(Some(item_id));
            // Propagate Item Clause to teammates that have not already revealed this item:
            let bit = item_bit(item_id);
            for (j, other) in self.sides[s].roster.iter_mut().enumerate() {
                if j != slot && other.original_item != Some(Some(item_id)) {
                    other.excluded_items |= bit;
                }
            }
        } else {
            if let Some(Some(_)) = m.original_item {
                self.deduction_conflicts += 1;
                return;
            }
            m.original_item = Some(None);
        }
    }

    fn exclude_item(&mut self, s: usize, slot: usize, item_id: u8) {
        let m = &mut self.sides[s].roster[slot];
        if m.gained_item || m.live_item == Some(None) {
            // Current item was already consumed/stolen (or replaced via Thief) —
            // a non-trigger now says nothing about `original_item`!
            return;
        }
        let bit = item_bit(item_id);
        m.excluded_items |= bit;
        if m.original_item == Some(Some(item_id)) {
            self.deduction_conflicts += 1;
        }
    }

    fn record_revealed_held_item(&mut self, s: usize, slot: usize, item_id: u8) {
        if item_id == ITEM_NONE {
            return;
        }
        let m = &mut self.sides[s].roster[slot];
        if m.live_item.is_none() {
            m.live_item = Some(Some(item_id));
        }
        self.record_original_item(s, slot, item_id);
    }

    fn record_lost_item(&mut self, s: usize, slot: usize, item_id: u8) {
        self.sides[s].roster[slot].live_item = Some(None);
        if item_id != ITEM_NONE {
            self.record_original_item(s, slot, item_id);
        }
    }

    fn record_gained_item(&mut self, s: usize, slot: usize, item_id: u8) {
        let m = &mut self.sides[s].roster[slot];
        if m.original_item.is_none() && !m.gained_item {
            // Thief only steals into an empty hand -> original_item was None (unless previously consumed!).
            if m.live_item != Some(None) {
                m.original_item = Some(None);
            }
        }
        m.live_item = Some(Some(item_id));
        m.gained_item = true;
    }

    fn record_revealed_move(&mut self, s: usize, slot: usize, move_id: u8, deduct_pp: u8) {
        if move_id == MOVE_NONE || move_id == MOVE_STRUGGLE {
            if move_id == MOVE_STRUGGLE {
                self.sides[s].roster[slot].struggled = true;
            }
            return;
        }
        let m = &mut self.sides[s].roster[slot];
        let max_pp = MOVE_TABLE[move_id as usize].max_pp;
        if let Some(pos) = m.revealed_moves[..m.n_revealed_moves as usize]
            .iter()
            .position(|&id| id == move_id)
        {
            m.move_pp_used[pos] = m.move_pp_used[pos].saturating_add(deduct_pp).min(max_pp);
        } else if (m.n_revealed_moves as usize) < 4 {
            let idx = m.n_revealed_moves as usize;
            m.revealed_moves[idx] = move_id;
            m.move_pp_used[idx] = deduct_pp.min(max_pp);
            m.n_revealed_moves += 1;
        } else {
            // 5th distinct move revealed -> conflict (e.g. missed Transform/Mimic out-of-scope).
            self.deduction_conflicts += 1;
        }
    }

    // -------------------------------------------------------------------------
    // Protocol line handlers
    // -------------------------------------------------------------------------

    fn handle_poke(&mut self, parts: &[&str]) {
        let Some(s) = parse_side(parts[2]) else {
            return;
        };
        if self.sides[s].roster.len() >= 6 {
            return;
        }
        let (sp_str, lv, gender) = parse_details(parts[3]);
        let Some(sp) = species_from_name(sp_str) else {
            self.out_of_scope = true;
            return;
        };
        let has_item = parts.get(4).is_some_and(|x| x.contains("item"));
        let mon = MonObs::new(sp, lv, gender, has_item, sp_str.to_string());
        self.sides[s].roster.push(mon);
        if self.sides[s].roster.len() >= 3 && !self.sides[s].recompute_legal_pick_mask() {
            self.deduction_conflicts += 1;
        }
    }

    fn handle_turn(&mut self, parts: &[&str]) {
        if self.turn > 0 {
            self.last_completed_turn = self.turn;
            self.last_turn_action = self.cur_turn_action;
        }
        self.cur_turn_action = [ObservedTurnAction::None; 2];
        if let Ok(t) = parts[2].trim().parse::<u16>() {
            self.turn = t;
        }
        let prev_any_faint = self.trace.any_faint;
        let prev_acted = self.trace.acted_this_turn;
        self.trace = TurnTrace::default();
        self.pending_bp_side = None;
        self.residuals_done = false;
        for s in 0..2 {
            // Castle Turn-Cut clears Rollout, Charge, LockedMove & Hyper Beam Recharge locks on a surviving skipped mover.
            if prev_any_faint && !prev_acted[s] {
                self.sides[s].must_recharge = false;
                self.sides[s].rollout_cnt = 0;
                self.sides[s].rollout_move = MOVE_NONE;
                self.sides[s].charging_move = None;
                self.sides[s].locked_move = None;
            }
            // Entry-triggered Berserk Gene fires before `|turn|1` and on every switch-in;
            // surviving to `|turn|` without activating excludes Berserk Gene!
            if let Some(sl) = self.sides[s].active_slot {
                self.exclude_item(s, sl, ITEM_BERSERKGENE);
            }
            self.trace.turn_start_spe_stage[s] = self.sides[s].boosts[4];
            self.trace.turn_start_par[s] = self.sides[s]
                .active_slot
                .map(|sl| self.sides[s].roster[sl].status == Status::Par)
                .unwrap_or(false);
            // In Gen 2 Castle, EOT screen & weather countdowns run at the end of every completed turn
            // (including turns that paused for a mid-turn ForceSwitch replacement); keep active screens
            // at `>= 1` until `|-sideend|` signals expiry.
            if self.turn > 1 {
                if self.sides[s].reflect > 1 {
                    self.sides[s].reflect -= 1;
                }
                if self.sides[s].lightscreen > 1 {
                    self.sides[s].lightscreen -= 1;
                }
                if self.sides[s].safeguard > 1 {
                    self.sides[s].safeguard -= 1;
                }
            }
            if self.sides[s ^ 1].rollout_cnt == 0 {
                self.sides[s].locked_first_hit_recv = false;
            }
        }
        if self.turn > 1 && self.weather_turns > 1 {
            self.weather_turns -= 1;
        }
    }

    fn handle_upkeep(&mut self) {
        // Sound EOT non-trigger item exclusions (only when no faint cut EOT short):
        if !self.trace.any_faint {
            for s in 0..2 {
                let Some(slot) = self.sides[s].active_slot else {
                    continue;
                };
                let m = &self.sides[s].roster[slot];
                if m.fainted {
                    continue;
                }
                let is_damaged = match (m.hp_exact, m.observed_maxhp) {
                    (Some(cur), Some(max)) => cur < max,
                    _ => m.hp_den > 0 && m.hp_num < m.hp_den,
                };
                if is_damaged && !self.trace.leftovers_healed[s] {
                    self.exclude_item(s, slot, ITEM_LEFTOVERS);
                }
                // Status berries at EOT (safe past Castle Rest-deferral timing!):
                let st = self.sides[s].roster[slot].status;
                match st {
                    Status::Slp => {
                        self.exclude_item(s, slot, ITEM_MINTBERRY);
                        self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                    }
                    Status::Par => {
                        self.exclude_item(s, slot, ITEM_PRZCUREBERRY);
                        self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                    }
                    Status::Psn | Status::Tox => {
                        self.exclude_item(s, slot, ITEM_PSNCUREBERRY);
                        self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                    }
                    Status::Brn => {
                        // Castle #33 (`Probe 6`): Ice Berry cures Burn (+ Confusion)!
                        self.exclude_item(s, slot, ITEM_ICEBERRY);
                        self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                    }
                    Status::Frz => {
                        // Gen 2: Burnt Berry cures Freeze!
                        self.exclude_item(s, slot, ITEM_BURNTBERRY);
                        self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                    }
                    _ => {}
                }
                if self.sides[s].confusion {
                    // Castle #33 (`Probe 6`): Ice Berry cures Confusion; Bitter Berry is inert in Castle PBS!
                    self.exclude_item(s, slot, ITEM_ICEBERRY);
                    self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
                }
                // Healing berries (Castle #31: strict `cur < floor(max_hp / 2)`):
                let below_half = match (
                    self.sides[s].roster[slot].hp_exact,
                    self.sides[s].roster[slot].observed_maxhp,
                ) {
                    (Some(cur), Some(max)) => cur > 0 && cur < max / 2,
                    _ => {
                        let m = &self.sides[s].roster[slot];
                        m.hp_den > 0 && m.hp_num > 0 && (m.hp_num as u32 * 2 + 2) < m.hp_den as u32
                    }
                };
                if below_half {
                    self.exclude_item(s, slot, ITEM_BERRY);
                    self.exclude_item(s, slot, ITEM_GOLDBERRY);
                    self.exclude_item(s, slot, ITEM_BERRYJUICE);
                }
                // Mystery Berry check: if any revealed move reached max_pp without proc
                let mut hit_zero_pp = false;
                let m = &self.sides[s].roster[slot];
                for i in 0..m.n_revealed_moves as usize {
                    let mid = m.revealed_moves[i];
                    if mid != MOVE_NONE && m.move_pp_used[i] >= MOVE_TABLE[mid as usize].max_pp {
                        hit_zero_pp = true;
                        break;
                    }
                }
                if hit_zero_pp {
                    self.exclude_item(s, slot, ITEM_MYSTERYBERRY);
                }
                if !self.trace.stalled_this_turn[s] {
                    self.sides[s].stall_counter = 0;
                }
            }
        }
    }

    fn handle_switch(&mut self, parts: &[&str], is_drag: bool) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let (sp_str, lv, gender) = parse_details(parts[3]);
        let slot = match self.sides[s].find_slot(nick, Some(sp_str)) {
            Some(idx) => idx,
            None => {
                // Roster was not announced via `|poke|` (fallback construction):
                let Some(sp) = species_from_name(sp_str) else {
                    self.out_of_scope = true;
                    return;
                };
                let idx = self.sides[s].roster.len();
                if idx >= 6 {
                    return;
                }
                self.sides[s]
                    .roster
                    .push(MonObs::new(sp, lv, gender, true, nick.to_string()));
                idx
            }
        };

        let is_bp = self.pending_bp_side == Some(s) || self.trace.pending_bp_side == Some(s);
        if is_bp {
            self.pending_bp_side = None;
            self.trace.pending_bp_side = None;
        }
        let prev_active = self.sides[s].active_slot;
        let had_active = prev_active.is_some();
        let was_fainted = prev_active
            .map(|ps| self.sides[s].roster[ps].fainted)
            .unwrap_or(false);
        if prev_active != Some(slot) {
            self.sides[s].clear_volatiles(is_bp);
            if had_active {
                // Gen 2 `run_switch`: clears Spite target, Foresight, and Attract on foe;
                // non-faint switch clears foe's Destiny Bond; non-BP switch releases Mean Look.
                self.sides[s ^ 1].spite_cleared = true;
                self.sides[s ^ 1].foresight = false;
                self.sides[s ^ 1].attract = false;
                self.sides[s ^ 1].locked_first_hit_recv = false;
                if !was_fainted {
                    self.sides[s ^ 1].destiny_bond = false;
                }
                if !is_bp {
                    self.sides[s ^ 1].trapped = false;
                }
            }
        }
        if let Some((ps, ev_idx)) = self.trace.cur_pursuit_ev {
            if ps == s {
                if let Some(ev) = self.damage_events.get_mut(ev_idx) {
                    ev.pursuit_doubled = true;
                }
                self.trace.cur_pursuit_ev = None;
            }
        }
        if self.sides[s].lead_slot.is_none() {
            self.sides[s].lead_slot = Some(slot);
        }
        self.sides[s].active_slot = Some(slot);
        self.trace.switched_this_turn[s] = true;
        if self.turn > 0
            && self.cur_turn_action[s] == ObservedTurnAction::None
            && !is_drag
            && had_active
            && !was_fainted
            && !is_bp
        {
            self.cur_turn_action[s] = ObservedTurnAction::Switch(slot);
        }

        let first_appearance = !self.sides[s].roster[slot].appeared;
        {
            let m = &mut self.sides[s].roster[slot];
            m.appeared = true;
            if !nick.is_empty() {
                m.nickname = nick.to_string();
            }
            if gender != 0 && m.gender == 0 {
                m.gender = gender;
                let gmask = hp_types_for_gender(m.species, gender);
                m.hp_type_mask &= gmask;
                if !m.propagate_dv_masks() {
                    self.deduction_conflicts += 1;
                }
            }
        }
        if first_appearance && !self.sides[s].recompute_legal_pick_mask() {
            self.deduction_conflicts += 1;
        }
        if let Some(cond) = parts.get(4) {
            self.apply_condition(s, slot, cond);
        }
    }

    fn handle_move(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let slot = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None));
        let Some(slot) = slot else {
            return;
        };
        let mv_str = parts[3].trim();
        let mv_key = normalize_id(mv_str);
        self.sides[s].charging_move = None;
        if !mv_key.is_empty() && mv_key != "sleeptalk" {
            self.sides[s].last_move_key = Some(mv_key);
        }

        // Scope-exit check (`ENGINE-SCOPE.md §2.3`)
        if is_excluded_move(mv_str) {
            self.out_of_scope = true;
            return;
        }
        let Some(mv_id) = move_from_name(mv_str) else {
            self.out_of_scope = true;
            return;
        };

        // Check if this move was called by Sleep Talk (doesn't deduct PP on called move)
        // or is a free Rollout continuation (`rollout_cnt > 0`).
        let from_st = parts
            .iter()
            .skip(4)
            .any(|p| p.contains("[from]") && normalize_id(p).contains("sleeptalk"));
        let is_rollout_followup = mv_id == MOVE_ROLLOUT && self.sides[s].rollout_cnt > 0;
        let pp_cost = if from_st || is_rollout_followup { 0 } else { 1 };
        if self.turn > 0 && self.cur_turn_action[s] == ObservedTurnAction::None {
            if from_st || is_rollout_followup || mv_id == MOVE_STRUGGLE || self.sides[s].encore {
                self.cur_turn_action[s] = ObservedTurnAction::Involuntary;
            } else {
                self.cur_turn_action[s] = ObservedTurnAction::Move(mv_id);
            }
        }
        self.record_revealed_move(s, slot, mv_id, pp_cost);

        // Switching in without Berserk Gene having procced excludes Berserk Gene once mon acts
        self.exclude_item(s, slot, ITEM_BERSERKGENE);

        // Destiny Bond ends when the user attempts its next move
        self.sides[s].destiny_bond = false;
        if mv_id != MOVE_ROLLOUT {
            self.sides[s].rollout_cnt = 0;
            self.sides[s ^ 1].locked_first_hit_recv = false;
        }

        // If the move name explicitly names a Hidden Power type (e.g., own side or special feed)
        if mv_id == MOVE_HIDDENPOWER {
            if let Some(hp_t) = hidden_power_type_from_name(mv_str) {
                let bit = 1u16 << (hp_t - TYPE_FIGHTING);
                let m = &mut self.sides[s].roster[slot];
                m.hp_type_mask &= bit;
                if !m.propagate_dv_masks() {
                    self.deduction_conflicts += 1;
                }
            }
        }

        // Snapshot pre-hit state for damage/accuracy/speed deductions
        let foe = s ^ 1;
        self.trace.acted_this_turn[s] = true;
        self.sides[s].must_recharge = false;
        // Castle `DestinyBondFoeAfterMoveSelf`: foe's Destiny Bond clears after any non-BatonPass move.
        if mv_id != MOVE_BATONPASS {
            self.sides[foe].destiny_bond = false;
        }
        self.trace.cur_actor = Some(s);
        self.trace.cur_move = mv_id;
        self.trace.cur_from_sleeptalk = from_st;
        self.trace.cur_crit = false;
        self.trace.cur_eff = EffKind::Neutral;
        self.trace.cur_hit_sub = false;
        self.trace.cur_protected = false;
        self.trace.cur_failed = false;
        self.trace.cur_att_stage_phys = self.sides[s].boosts[0];
        self.trace.cur_att_stage_spec = self.sides[s].boosts[2];
        self.trace.cur_def_stage_phys = self.sides[foe].boosts[1];
        self.trace.cur_def_stage_spec = self.sides[foe].boosts[3];
        self.trace.cur_acc_boost = self.sides[s].boosts[5];
        self.trace.cur_eva_boost = self.sides[foe].boosts[6];

        if mv_id == MOVE_SLEEPTALK || from_st {
            // Gen 2 `exec_move` clears `last_move` for Sleep Talk and its called move (not Spiteable).
            self.sides[s].last_move = MOVE_NONE;
            self.sides[s].spite_cleared = true;
        } else {
            self.sides[s].last_move = mv_id;
            self.sides[s].spite_cleared = false;
        }
        if mv_id == MOVE_BATONPASS {
            self.pending_bp_side = Some(s);
            self.trace.pending_bp_side = Some(s);
        }
        if mv_id == MOVE_DEFENSECURL {
            self.sides[s].defense_curl = true;
        }
        if mv_id == MOVE_MINIMIZE {
            self.sides[s].minimize = true;
        }
        if mv_id == MOVE_SLEEPTALK {
            self.sides[s].stall_counter = 0;
        }

        // Sound turn-order speed deduction for normal priority-0 moves (excluding Sleep Talk child)
        if !from_st {
            let mdata = MOVE_TABLE[mv_id as usize];
            let is_normal_prio = mdata.priority == 0 && mv_id != MOVE_SLEEPTALK;
            if is_normal_prio && !self.trace.switched_this_turn[s] {
                if self.trace.first_normal_actor.is_none() {
                    self.trace.first_normal_actor = Some((s, mv_id));
                } else if self.trace.second_normal_actor.is_none() {
                    let (first_s, first_mv) = self.trace.first_normal_actor.unwrap();
                    // Guard: if `first_s` used Encore, `s` may have submitted a negative-priority move
                    // (e.g. Mirror Coat / Counter / Roar) that Encore overwrote into a priority-0 move!
                    if first_s != s
                        && !self.trace.switched_this_turn[first_s]
                        && first_mv != MOVE_ENCORE
                    {
                        self.trace.second_normal_actor = Some((s, mv_id));
                        self.deduce_speed_from_order(first_s, s);
                    }
                }
            }
        }
    }

    fn deduce_speed_from_order(&mut self, first_s: usize, second_s: usize) {
        // Only deduce when one side is our own (exact speed known) and the other is opponent.
        // Always use TURN-START speed stages & paralysis (before Move 1 mutates them via Curse/Par!).
        let own_s = self.side;
        let opp_s = self.opp_side();
        let (Some(own_slot), Some(opp_slot)) =
            (self.sides[own_s].active_slot, self.sides[opp_s].active_slot)
        else {
            return;
        };
        let Some(own_st) = self.own_exact_stats[own_slot] else {
            return;
        };
        let own_par = self.trace.turn_start_par[own_s];
        let opp_par = self.trace.turn_start_par[opp_s];
        let is_castle = self.cfg.castle_exact_acc;
        let own_eff = effective_speed_key(
            own_st[5],
            self.trace.turn_start_spe_stage[own_s],
            own_par,
            is_castle,
        );
        let opp_stage = self.trace.turn_start_spe_stage[opp_s];

        if first_s == own_s && second_s == opp_s {
            // We moved first. If our own Quick Claw did NOT proc (we know our own item!),
            // then `opp_eff_spe <= own_eff` is 100% sound!
            let own_has_qc = self.own_exact_items[own_slot] == Some(ITEM_QUICKCLAW);
            if own_has_qc && !self.cfg.quick_claw_announced {
                return; // our own silent Quick Claw might have procced
            }
            if self.trace.quick_claw_procced[own_s] {
                return;
            }
            // Find largest raw `spe` such that `effective_speed_key(spe, opp_stage, opp_par) <= own_eff`
            let cur_lb = self.sides[opp_s].roster[opp_slot].spe_lb;
            let cur_ub = self.sides[opp_s].roster[opp_slot].spe_ub;
            let mut new_ub = cur_lb;
            let mut found = false;
            for raw in (cur_lb..=cur_ub).rev() {
                if effective_speed_key(raw, opp_stage, opp_par, is_castle) <= own_eff {
                    new_ub = raw;
                    found = true;
                    break;
                }
            }
            if found {
                self.sides[opp_s].roster[opp_slot].spe_ub = new_ub;
            } else {
                self.deduction_conflicts += 1;
            }
        } else if first_s == opp_s && second_s == own_s {
            // Opponent moved first!
            let opp_max_eff = effective_speed_key(
                self.sides[opp_s].roster[opp_slot].spe_ub,
                opp_stage,
                opp_par,
                is_castle,
            );
            // Case 1: Impossible without Quick Claw -> 100% PROVES Quick Claw!
            if opp_max_eff < own_eff {
                self.record_revealed_held_item(opp_s, opp_slot, ITEM_QUICKCLAW);
                return;
            }
            // Case 2: Update `spe_lb` ONLY when opponent cannot have procced Quick Claw!
            let qc_ruled_out = !self.sides[opp_s].roster[opp_slot].can_currently_hold(ITEM_QUICKCLAW)
                || (self.cfg.quick_claw_announced && !self.trace.quick_claw_procced[opp_s]);
            if !qc_ruled_out {
                return;
            }
            let cur_lb = self.sides[opp_s].roster[opp_slot].spe_lb;
            let cur_ub = self.sides[opp_s].roster[opp_slot].spe_ub;
            let mut new_lb = cur_ub;
            let mut found = false;
            for raw in cur_lb..=cur_ub {
                if effective_speed_key(raw, opp_stage, opp_par, is_castle) >= own_eff {
                    new_lb = raw;
                    found = true;
                    break;
                }
            }
            if found {
                self.sides[opp_s].roster[opp_slot].spe_lb = new_lb;
            } else {
                self.deduction_conflicts += 1;
            }
        }
    }

    fn apply_hp_eff_if_hidden_power(&mut self, eff: EffKind) {
        let Some(att_s) = self.trace.cur_actor else {
            return;
        };
        if self.trace.cur_move != MOVE_HIDDENPOWER {
            return;
        }
        let def_s = att_s ^ 1;
        let (Some(att_slot), Some(def_slot)) =
            (self.sides[att_s].active_slot, self.sides[def_s].active_slot)
        else {
            return;
        };
        let def_sp = SPECIES_TABLE[self.sides[def_s].roster[def_slot].species as usize];
        let foresight = self.sides[def_s].foresight;
        let emask = hp_types_with_effectiveness(def_sp.type1, def_sp.type2, foresight, eff);
        let m = &mut self.sides[att_s].roster[att_slot];
        m.hp_type_mask &= emask;
        if !m.propagate_dv_masks() {
            self.deduction_conflicts += 1;
        }
    }

    fn handle_damage(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let slot = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None));
        let Some(slot) = slot else {
            return;
        };
        let pre_hp = self.sides[s].roster[slot].hp_exact;
        let is_from_indirect = parts.iter().skip(4).any(|p| p.starts_with("[from]"));

        self.apply_condition(s, slot, parts[3]);
        self.sides[s].roster[slot].hp_ever_damaged = true;

        // Direct move hit -> record ObsDamageEvent and run wide-envelope deductions
        if is_from_indirect {
            let from_norm: Vec<String> = parts
                .iter()
                .skip(4)
                .filter(|p| p.starts_with("[from]"))
                .map(|p| normalize_id(p))
                .collect();
            if from_norm.iter().any(|p| p.contains("confusion")) {
                // Confusion self-hit interrupts Rollout without emitting `|cant|`!
                self.sides[s].rollout_cnt = 0;
                self.sides[s].rollout_move = MOVE_NONE;
                self.sides[s ^ 1].locked_first_hit_recv = false;
            }
            if from_norm.iter().any(|p| p.contains("substitute")) {
                if let (Some(pre), Some(post)) = (pre_hp, self.sides[s].roster[slot].hp_exact) {
                    if pre > post {
                        self.sides[s].sub_hp = pre - post;
                    }
                }
            }
            if from_norm.iter().any(|p| {
                p.contains("sandstorm")
                    || p.contains("brn")
                    || p.contains("psn")
                    || p.contains("tox")
                    || p.contains("leechseed")
                    || p.contains("curse")
                    || p.contains("nightmare")
            }) {
                self.residuals_done = true;
            }
            if self.sides[s].roster[slot].status == Status::Tox
                && parts.iter().skip(4).any(|p| p.contains("psn"))
            {
                self.sides[s].toxic_counter = self.sides[s].toxic_counter.saturating_add(1).min(15);
            }
        } else {
            if let Some(att_s) = self.trace.cur_actor {
                if att_s != s && self.trace.cur_move != MOVE_NONE && !self.trace.cur_hit_sub {
                    let post_hp = self.sides[s].roster[slot].hp_exact;
                    // If target hit 0 HP (KO) or survived at 1 HP via Endure or Focus Band, damage is right-censored!
                    let ko = self.sides[s].roster[slot].fainted || post_hp == Some(0);
                    let endured = self.trace.endured_this_turn[s] && post_hp == Some(1);
                    let focus_banded = post_hp == Some(1)
                        && (self.trace.focus_band_procced[s]
                            || (s == self.side
                                && self.own_exact_items[slot] == Some(ITEM_FOCUSBAND)));
                    let censored = ko || endured || focus_banded;
                    if self.trace.cur_move == MOVE_HYPERBEAM {
                        self.sides[att_s].must_recharge = true;
                    }
                    if self.trace.cur_move == MOVE_ROLLOUT && !self.trace.cur_from_sleeptalk {
                        let next_cnt = self.sides[att_s].rollout_cnt.saturating_add(1);
                        if next_cnt >= 5 {
                            self.sides[att_s].rollout_cnt = 0;
                            self.sides[att_s].rollout_move = MOVE_NONE;
                            self.sides[s].locked_first_hit_recv = false;
                        } else {
                            if next_cnt == 1 {
                                self.sides[s].locked_first_hit_recv = true;
                            }
                            self.sides[att_s].rollout_cnt = next_cnt;
                            self.sides[att_s].rollout_move = MOVE_ROLLOUT;
                        }
                    }
                    if let (Some(att_slot), Some(pre), Some(post)) =
                        (self.sides[att_s].active_slot, pre_hp, post_hp)
                    {
                        if pre > post {
                            let d_obs = pre - post;
                            let mv = self.trace.cur_move;
                            let mdata = MOVE_TABLE[mv as usize];
                            let is_phys = type_is_physical(mdata.move_type);
                            let screen = if is_phys {
                                self.sides[s].reflect > 0
                            } else {
                                self.sides[s].lightscreen > 0
                            };
                            let att_live = self.sides[att_s].roster[att_slot].live_item;
                            let def_live = self.sides[s].roster[slot].live_item;
                            let ev = ObsDamageEvent {
                                turn: self.turn,
                                att_side: att_s as u8,
                                att_slot: att_slot as u8,
                                def_side: s as u8,
                                def_slot: slot as u8,
                                move_id: mv,
                                dmg_lo: d_obs,
                                dmg_hi: if censored { u16::MAX } else { d_obs },
                                crit: self.trace.cur_crit,
                                att_stage: if is_phys {
                                    self.trace.cur_att_stage_phys
                                } else {
                                    self.trace.cur_att_stage_spec
                                },
                                def_stage: if is_phys {
                                    self.trace.cur_def_stage_phys
                                } else {
                                    self.trace.cur_def_stage_spec
                                },
                                att_stage_spec: self.trace.cur_att_stage_spec,
                                def_stage_spec: self.trace.cur_def_stage_spec,
                                att_burned: self.sides[att_s].roster[att_slot].status == Status::Brn,
                                screen_up: screen,
                                lightscreen_up: self.sides[s].lightscreen > 0,
                                foresight: self.sides[s].foresight,
                                def_minimize: self.sides[s].minimize,
                                weather: self.weather,
                                exact_hp: true,
                                eff: self.trace.cur_eff,
                                att_live_item: att_live,
                                def_live_item: def_live,
                                pursuit_doubled: false,
                            };
                            self.damage_events.push(ev);
                            if mv == MOVE_PURSUIT {
                                self.trace.cur_pursuit_ev = Some((s, self.damage_events.len() - 1));
                            }
                            if !censored {
                                self.deduce_from_exact_damage(ev);
                            }
                        }
                    }
                    // Note: in Gen 2, Counter checks Hidden Power's *static* Normal type and counters
                    // BOTH Physical and Special Hidden Power, so Counter/Mirror Coat reveals NOTHING
                    // about Hidden Power's dynamic type!
                }
            }
        }
    }

    /// Wide-envelope 100%-sound Castle damage deductions (`Thick Club`/`Light Ball`,
    /// damage-boost item detection, and `Hidden Power` Physical/Special separation).
    fn deduce_from_exact_damage(&mut self, ev: ObsDamageEvent) {
        let att_s = ev.att_side as usize;
        let att_slot = ev.att_slot as usize;
        let def_s = ev.def_side as usize;
        let def_slot = ev.def_slot as usize;
        // Only apply when defender is our own side (we know exact Def/SpD) and attacker is opponent
        if def_s != self.side || att_s != self.opp_side() {
            return;
        }
        let Some(own_st) = self.own_exact_stats[def_slot] else {
            return;
        };
        let mdata = MOVE_TABLE[ev.move_id as usize];
        let att_m = &self.sides[att_s].roster[att_slot];
        // If attacker's item was already consumed/stolen or gained via Thief, original-item damage
        // bounds no longer apply!
        if att_m.live_item == Some(None) || att_m.gained_item {
            return;
        }
        let att_sp = SPECIES_TABLE[att_m.species as usize];
        let def_sp = SPECIES_TABLE[self.sides[def_s].roster[def_slot].species as usize];
        let def_metal_powder = def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER
            && self.own_exact_items[def_slot] == Some(ITEM_METALPOWDER);
        let att_lv = att_m.level as u32;

        // Hidden Power Physical vs Special separation via wide-envelope feasibility
        if ev.move_id == MOVE_HIDDENPOWER {
            let mut phys_ok = false;
            let mut spec_ok = false;
            for idx in 0..16u8 {
                if (att_m.hp_type_mask & (1u16 << idx)) == 0 {
                    continue;
                }
                let t = TYPE_FIGHTING + idx;
                let is_phys = type_is_physical(t);
                let (a_lo, a_hi, d_val, a_stg, d_stg, scr) = if is_phys {
                    (
                        att_m.atk_lb,
                        att_m.atk_ub,
                        own_st[2],
                        self.trace.cur_att_stage_phys,
                        self.trace.cur_def_stage_phys,
                        self.sides[def_s].reflect > 0,
                    )
                } else {
                    (
                        att_m.spa_lb,
                        att_m.spa_ub,
                        own_st[4],
                        self.trace.cur_att_stage_spec,
                        self.trace.cur_def_stage_spec,
                        self.sides[def_s].lightscreen > 0,
                    )
                };
                let (d_min, d_max) = wide_castle_dmg_range(
                    att_lv,
                    att_sp,
                    def_sp,
                    t,
                    31,
                    70,
                    is_phys,
                    a_lo,
                    a_hi,
                    d_val,
                    a_stg,
                    d_stg,
                    ev.crit,
                    ev.att_burned && is_phys,
                    scr,
                    ev.weather,
                    ev.foresight,
                    false,
                    true,  // allow 1.1x type boost & ThickClub/LightBall
                    false, // do not force 2x item
                    def_metal_powder,
                );
                if ev.dmg_lo >= d_min && ev.dmg_lo <= d_max {
                    if is_phys {
                        phys_ok = true;
                    } else {
                        spec_ok = true;
                    }
                }
            }
            if phys_ok && !spec_ok {
                let m = &mut self.sides[att_s].roster[att_slot];
                m.hp_type_mask &= HP_MASK_PHYSICAL;
                if !m.propagate_dv_masks() {
                    self.deduction_conflicts += 1;
                }
            } else if spec_ok && !phys_ok {
                let m = &mut self.sides[att_s].roster[att_slot];
                m.hp_type_mask &= HP_MASK_SPECIAL;
                if !m.propagate_dv_masks() {
                    self.deduction_conflicts += 1;
                }
            }
            return;
        }

        // Standard fixed-BP attacking moves only (skip variable-power moves like Reversal/Rollout/Magnitude/Present/BeatUp/Stomp2x)
        if mdata.fast_kind != 1 && mdata.effect != MoveEffect::SelfDestruct {
            return;
        }
        let is_phys = type_is_physical(mdata.move_type);
        let is_boom = ev.move_id == MOVE_EXPLOSION || ev.move_id == MOVE_SELFDESTRUCT;
        let (a_lo, a_hi, d_val) = if is_phys {
            (att_m.atk_lb, att_m.atk_ub, own_st[2])
        } else {
            (att_m.spa_lb, att_m.spa_ub, own_st[4])
        };
        let bp = mdata.power as u32;
        if bp == 0 {
            return;
        }
        let (_dmin_no, dmax_no) = wide_castle_dmg_range(
            att_lv,
            att_sp,
            def_sp,
            mdata.move_type,
            bp,
            bp,
            is_phys,
            a_lo,
            a_hi,
            d_val,
            ev.att_stage,
            ev.def_stage,
            ev.crit,
            ev.att_burned && is_phys,
            ev.screen_up,
            ev.weather,
            ev.foresight,
            is_boom,
            false, // NO item boost!
            false,
            def_metal_powder,
        );
        if ev.dmg_lo > dmax_no {
            // 100% PROVES a damage-boosting item (Thick Club / Light Ball / Type-Boost)!
            // Immediately exclude all non-damage-boost items (Leftovers, Berries, Quick Claw, Focus Band, etc.)!
            self.sides[att_s].roster[att_slot].proven_dmg_boost_item = true;
            for it in 1..=(ITEM_COUNT as u8) {
                let idata = ITEM_TABLE[it as usize];
                let can_boost_this = match idata.kind {
                    ItemKind::ThickClub => is_phys && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB,
                    ItemKind::LightBall => !is_phys && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL,
                    ItemKind::TypeBoost => idata.boost_type == mdata.move_type,
                    _ => false,
                };
                if !can_boost_this {
                    self.exclude_item(att_s, att_slot, it);
                }
            }
        }

        // Thick Club (2x Atk for Marowak/Cubone) & Light Ball (2x SpA for Pikachu) exclusion check:
        if is_phys && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB {
            let (dmin_tc, _) = wide_castle_dmg_range(
                att_lv,
                att_sp,
                def_sp,
                mdata.move_type,
                bp,
                bp,
                true,
                a_lo,
                a_hi,
                d_val,
                ev.att_stage,
                ev.def_stage,
                ev.crit,
                ev.att_burned,
                ev.screen_up,
                ev.weather,
                ev.foresight,
                is_boom,
                false,
                true, // force 2x post-stage Thick Club matching `castle_atk_stat`
                def_metal_powder,
            );
            if ev.dmg_lo < dmin_tc {
                self.exclude_item(att_s, att_slot, ITEM_THICKCLUB);
            }
        } else if !is_phys && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL {
            let (dmin_lb, _) = wide_castle_dmg_range(
                att_lv,
                att_sp,
                def_sp,
                mdata.move_type,
                bp,
                bp,
                false,
                a_lo,
                a_hi,
                d_val,
                ev.att_stage,
                ev.def_stage,
                ev.crit,
                false,
                ev.screen_up,
                ev.weather,
                ev.foresight,
                false,
                false,
                true, // force 2x post-stage Light Ball matching `castle_atk_stat`
                def_metal_powder,
            );
            if ev.dmg_lo < dmin_lb {
                self.exclude_item(att_s, att_slot, ITEM_LIGHTBALL);
            }
        }
    }

    fn handle_heal(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let slot = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None));
        let Some(slot) = slot else {
            return;
        };
        self.apply_condition(s, slot, parts[3]);
        for tag in parts.iter().skip(4) {
            if let Some(it_str) = tag.strip_prefix("[from] item: ") {
                if let Some(it_id) = item_from_name(it_str) {
                    if it_id == ITEM_LEFTOVERS {
                        self.trace.leftovers_healed[s] = true;
                        self.residuals_done = true;
                        self.record_revealed_held_item(s, slot, ITEM_LEFTOVERS);
                    } else if (ITEM_TABLE[it_id as usize].flags & 1) != 0 {
                        self.record_lost_item(s, slot, it_id);
                    } else {
                        self.record_revealed_held_item(s, slot, it_id);
                    }
                }
            }
        }
    }

    fn handle_sethp(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        if let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        {
            self.apply_condition(s, slot, parts[3]);
        }
    }

    fn handle_status(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        let st = parse_status_code(parts[3]);
        self.sides[s].roster[slot].status = st;
        if st == Status::Slp {
            self.sides[s].roster[slot].sleep_turns = 0;
            self.sides[s].roster[slot].is_rest_sleep = parts
                .iter()
                .skip(4)
                .any(|p| normalize_id(p).contains("rest"));
        } else if st == Status::Tox {
            self.sides[s].toxic_counter = 1;
        }
    }

    fn handle_curestatus(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        self.sides[s].roster[slot].status = Status::None;
        self.sides[s].roster[slot].sleep_turns = 0;
        self.sides[s].roster[slot].is_rest_sleep = false;
    }

    fn handle_cureteam(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        for m in &mut self.sides[s].roster {
            if !m.fainted {
                m.status = Status::None;
                m.sleep_turns = 0;
                m.is_rest_sleep = false;
            }
        }
    }

    fn handle_faint(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        self.sides[s].roster[slot].fainted = true;
        self.sides[s].roster[slot].status = Status::Fnt;
        self.sides[s].roster[slot].hp_num = 0;
        self.sides[s].roster[slot].hp_exact = Some(0);
        self.sides[s].destiny_bond = false;
        self.sides[s].rollout_cnt = 0;
        self.sides[s].rollout_move = MOVE_NONE;
        self.sides[s].charging_move = None;
        self.sides[s].locked_move = None;
        self.sides[s].encore_move = None;
        self.sides[s].biding = false;
        self.sides[s].locked_first_hit_recv = false;
        self.sides[s ^ 1].trapped = false;
        self.sides[s ^ 1].attract = false;
        self.sides[s ^ 1].foresight = false;
        self.sides[s ^ 1].locked_first_hit_recv = false;
        self.trace.any_faint = true;
    }

    fn handle_boost(&mut self, parts: &[&str], neg: bool) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(idx) = parse_stat_idx(parts[3]) else {
            return;
        };
        let Ok(amt) = parts[4].trim().parse::<i8>() else {
            return;
        };
        let delta = if neg { -amt } else { amt };
        self.sides[s].boosts[idx] = (self.sides[s].boosts[idx] + delta).clamp(-6, 6);
    }

    fn handle_setboost(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(idx) = parse_stat_idx(parts[3]) else {
            return;
        };
        if let Ok(val) = parts[4].trim().parse::<i8>() {
            self.sides[s].boosts[idx] = val.clamp(-6, 6);
        }
    }

    fn handle_copyboost(&mut self, parts: &[&str]) {
        let (Some((dst, _)), Some((src, _))) = (parse_ident(parts[2]), parse_ident(parts[3])) else {
            return;
        };
        self.sides[dst].boosts = self.sides[src].boosts;
    }

    fn handle_start(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3].trim_start_matches("move:"));
        match eff.as_str() {
            "confusion" => self.sides[s].confusion = true,
            "substitute" => {
                self.sides[s].sub_active = true;
                if self.sides[s].sub_hp == 0 {
                    if let Some(sl) = self.sides[s].active_slot {
                        if let Some(mh) = self.sides[s].roster[sl].observed_maxhp {
                            self.sides[s].sub_hp = (mh / 4).max(1);
                        } else if s == self.side {
                            if let Some(st) = self.own_exact_stats[sl] {
                                self.sides[s].sub_hp = (st[0] / 4).max(1);
                            }
                        }
                    }
                }
            }
            "encore" => {
                self.sides[s].encore = true;
                self.sides[s].encore_move = self.sides[s].last_move_key.clone().or_else(|| {
                    let lm = self.sides[s].last_move;
                    (lm != MOVE_NONE)
                        .then(|| {
                            gen2_castle_engine::dex_data::MOVE_KEYS
                                .get(lm as usize)
                                .copied()
                                .unwrap_or("")
                                .to_string()
                        })
                        .filter(|k| !k.is_empty())
                });
            }
            "lockedmove" => {
                self.sides[s].locked_move = self.sides[s].last_move_key.clone();
            }
            "bide" => {
                self.sides[s].biding = true;
                self.out_of_scope = true;
            }
            "curse" => self.sides[s].curse = true,
            "leechseed" => self.sides[s].leech_seed = true,
            "attract" => self.sides[s].attract = true,
            "foresight" => self.sides[s].foresight = true,
            "focusenergy" => self.sides[s].focus_energy = true,
            "nightmare" => self.sides[s].nightmare = true,
            "mist" => self.sides[s].mist = true,
            "minimize" => self.sides[s].minimize = true,
            "perish3" => {
                let was_zero = self.sides[s].perish_turns == 0;
                self.sides[s].perish_turns = 3;
                if was_zero && self.trace.cur_move == MOVE_PERISHSONG {
                    if let Some(att_s) = self.trace.cur_actor {
                        self.sides[att_s].perish_caster = true;
                        self.sides[att_s ^ 1].perish_caster = false;
                    }
                }
            }
            "perish2" => {
                self.sides[s].perish_turns = 2;
                self.residuals_done = true;
            }
            "perish1" => {
                self.sides[s].perish_turns = 1;
                self.residuals_done = true;
            }
            "perish0" => {
                self.sides[s].perish_turns = 0;
                self.sides[s].perish_caster = false;
                self.residuals_done = true;
            }
            "futuresight" | "disable" | "mimic" | "typechange" => {
                self.out_of_scope = true;
            }
            _ => {}
        }
    }

    fn handle_end(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3].trim_start_matches("move:"));
        match eff.as_str() {
            "confusion" => self.sides[s].confusion = false,
            "substitute" => {
                self.sides[s].sub_active = false;
                self.sides[s].sub_hp = 0;
                // Breaking a Substitute on Showdown can emit `|-end|...|Substitute` without a
                // prior `|-activate|...|Substitute`: advance Rollout / Hyper Beam recharge!
                if let Some(att_s) = self.trace.cur_actor {
                    if att_s != s && !self.trace.cur_hit_sub {
                        self.trace.cur_hit_sub = true;
                        if self.trace.cur_move == MOVE_HYPERBEAM {
                            self.sides[att_s].must_recharge = true;
                        } else if self.trace.cur_move == MOVE_ROLLOUT
                            && !self.trace.cur_from_sleeptalk
                        {
                            let next_cnt = self.sides[att_s].rollout_cnt.saturating_add(1);
                            if next_cnt >= 5 {
                                self.sides[att_s].rollout_cnt = 0;
                                self.sides[att_s].rollout_move = MOVE_NONE;
                                self.sides[s].locked_first_hit_recv = false;
                            } else {
                                self.sides[att_s].rollout_cnt = next_cnt;
                                self.sides[att_s].rollout_move = MOVE_ROLLOUT;
                            }
                        }
                    }
                }
            }
            "encore" => {
                self.sides[s].encore = false;
                self.sides[s].encore_move = None;
            }
            "lockedmove" => {
                self.sides[s].locked_move = None;
            }
            "bide" => {
                self.sides[s].biding = false;
            }
            "leechseed" => self.sides[s].leech_seed = false,
            "attract" => self.sides[s].attract = false,
            "nightmare" => self.sides[s].nightmare = false,
            "mist" => self.sides[s].mist = false,
            _ => {}
        }
    }

    fn handle_prepare(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let mv_key = normalize_id(parts[3]);
        if !mv_key.is_empty() {
            self.sides[s].charging_move = Some(mv_key);
        }
    }

    fn handle_sidestart(&mut self, parts: &[&str]) {
        let Some(s) = parse_side(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3].trim_start_matches("move:"));
        match eff.as_str() {
            "spikes" => self.sides[s].spikes = true,
            "reflect" => self.sides[s].reflect = 5,
            "lightscreen" => self.sides[s].lightscreen = 5,
            "safeguard" => self.sides[s].safeguard = 5,
            "mist" => self.sides[s].mist = true,
            _ => {}
        }
    }

    fn handle_sideend(&mut self, parts: &[&str]) {
        let Some(s) = parse_side(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3].trim_start_matches("move:"));
        match eff.as_str() {
            "spikes" => self.sides[s].spikes = false,
            "reflect" => self.sides[s].reflect = 0,
            "lightscreen" => self.sides[s].lightscreen = 0,
            "safeguard" => self.sides[s].safeguard = 0,
            "mist" => self.sides[s].mist = false,
            _ => {}
        }
    }

    fn handle_weather(&mut self, parts: &[&str]) {
        let w = normalize_id(parts[2]);
        let is_upkeep = parts.get(3).is_some_and(|x| x.contains("[upkeep]"));
        if is_upkeep {
            return;
        }
        match w.as_str() {
            "sunnyday" | "sun" => {
                self.weather = Weather::Sun;
                self.weather_turns = 5;
            }
            "raindance" | "rain" => {
                self.weather = Weather::Rain;
                self.weather_turns = 5;
            }
            "sandstorm" => {
                self.weather = Weather::Sandstorm;
                self.weather_turns = 5;
            }
            "none" | "" => {
                self.weather = Weather::None;
                self.weather_turns = 0;
            }
            _ => {}
        }
    }

    fn handle_item_gain(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        if let Some(it_id) = item_from_name(parts[3]) {
            let from_thief = parts
                .iter()
                .skip(4)
                .any(|p| normalize_id(p).contains("thief"));
            if from_thief {
                self.record_gained_item(s, slot, it_id);
                // Also record original item lost on the victim (`[of] pXa: ...`) and source identity
                for p in parts.iter().skip(4) {
                    if let Some(of_str) = p.strip_prefix("[of] ") {
                        if let Some((vs, vnick)) = parse_ident(of_str) {
                            if let Some(vslot) = self.sides[vs]
                                .active_slot
                                .or_else(|| self.sides[vs].find_slot(vnick, None))
                            {
                                self.sides[s].roster[slot].stolen_from = Some((vs as u8, vslot as u8));
                                self.record_lost_item(vs, vslot, it_id);
                            }
                        }
                    }
                }
            } else {
                self.record_revealed_held_item(s, slot, it_id);
            }
        }
    }

    fn handle_enditem(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        if let Some(it_id) = item_from_name(parts[3]) {
            self.record_lost_item(s, slot, it_id);
            if it_id == ITEM_MYSTERYBERRY {
                // Restore 5 PP to the last zeroed move conservatively
                let m = &mut self.sides[s].roster[slot];
                for i in 0..m.n_revealed_moves as usize {
                    let mid = m.revealed_moves[i];
                    if mid != MOVE_NONE && m.move_pp_used[i] >= MOVE_TABLE[mid as usize].max_pp {
                        m.move_pp_used[i] = MOVE_TABLE[mid as usize].max_pp.saturating_sub(5);
                        break;
                    }
                }
            }
        }
    }

    fn handle_activate(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        let raw_eff = parts[3].trim();
        let eff = normalize_id(raw_eff);
        if let Some(it_str) = raw_eff.strip_prefix("item: ") {
            if let Some(it_id) = item_from_name(it_str) {
                self.record_revealed_held_item(s, slot, it_id);
                if it_id == ITEM_QUICKCLAW {
                    self.trace.quick_claw_procced[s] = true;
                } else if it_id == ITEM_FOCUSBAND {
                    self.trace.focus_band_procced[s] = true;
                }
            }
        } else if eff == "substitute" {
            self.trace.cur_hit_sub = true;
            if let Some(att_s) = self.trace.cur_actor {
                if self.trace.cur_move == MOVE_HYPERBEAM {
                    self.sides[att_s].must_recharge = true;
                } else if self.trace.cur_move == MOVE_ROLLOUT && !self.trace.cur_from_sleeptalk {
                    let next_cnt = self.sides[att_s].rollout_cnt.saturating_add(1);
                    if next_cnt >= 5 {
                        self.sides[att_s].rollout_cnt = 0;
                        self.sides[att_s].rollout_move = MOVE_NONE;
                        self.sides[att_s ^ 1].locked_first_hit_recv = false;
                    } else {
                        self.sides[att_s].rollout_cnt = next_cnt;
                        self.sides[att_s].rollout_move = MOVE_ROLLOUT;
                    }
                }
            }
        } else if eff == "protect" {
            self.trace.cur_protected = true;
            if let Some(att_s) = self.trace.cur_actor {
                if self.trace.cur_move == MOVE_ROLLOUT {
                    self.sides[att_s].rollout_cnt = 0;
                    self.sides[att_s].rollout_move = MOVE_NONE;
                    self.sides[att_s ^ 1].locked_first_hit_recv = false;
                }
            }
        } else if eff == "trapped" {
            self.sides[s].trapped = true;
        } else if eff == "movespite" || eff == "spite" {
            if let Some(mv_str) = parts.get(4) {
                if let Some(mv_id) = move_from_name(mv_str) {
                    let amt = parts
                        .get(5)
                        .and_then(|x| x.trim().parse::<u8>().ok())
                        .unwrap_or(2);
                    self.record_revealed_move(s, slot, mv_id, amt);
                }
            }
        }
    }

    fn handle_singlemove(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3]);
        if eff == "destinybond" {
            self.sides[s].destiny_bond = true;
        }
    }

    fn handle_singleturn(&mut self, parts: &[&str]) {
        let Some((s, _)) = parse_ident(parts[2]) else {
            return;
        };
        let eff = normalize_id(parts[3]);
        if eff == "protect" {
            self.trace.protected_this_turn[s] = true;
            self.trace.stalled_this_turn[s] = true;
            self.sides[s].stall_counter = self.sides[s].stall_counter.saturating_add(1).min(3);
        } else if eff == "endure" {
            self.trace.endured_this_turn[s] = true;
            self.trace.stalled_this_turn[s] = true;
            self.sides[s].stall_counter = self.sides[s].stall_counter.saturating_add(1).min(3);
        }
    }

    fn handle_miss(&mut self, parts: &[&str]) {
        if let Some((att_s, _)) = parse_ident(parts[2]) {
            if self.trace.cur_actor == Some(att_s) && self.trace.cur_move == MOVE_ROLLOUT {
                self.sides[att_s].rollout_cnt = 0;
                self.sides[att_s].rollout_move = MOVE_NONE;
                self.sides[att_s ^ 1].locked_first_hit_recv = false;
            }
        }
        // Castle exact accuracy inverse proof (`step.rs:587-589`):
        // When `acc_idx == 10` (100% acc) misses with `acc_boost >= 0 && eva_boost <= 0`
        // under `castle_exact_acc == true` -> 100% PROVES target holds `BrightPowder`!
        if !self.cfg.castle_exact_acc {
            return;
        }
        let Some((att_s, _)) = parse_ident(parts[2]) else {
            return;
        };
        if self.trace.cur_actor != Some(att_s) || self.trace.cur_move == MOVE_NONE {
            return;
        }
        let mdata = MOVE_TABLE[self.trace.cur_move as usize];
        // Exclude `Phaze` (Roar/Whirlwind fail when going first), `Counter`/`MirrorCoat` (no-hit fail),
        // `DreamEater` / `MF_DRAIN_HALF` against Substitute (Gen 2 draining moves always miss Sub!),
        // `MF_ALWAYS_HIT`, and non-damaging status moves where failure can be logged as `-miss`.
        let def_s = att_s ^ 1;
        let drain_into_sub = (mdata.flags & MF_DRAIN_HALF) != 0 && self.sides[def_s].sub_active;
        if mdata.category != 0
            && (mdata.flags & MF_ALWAYS_HIT) == 0
            && !matches!(
                mdata.effect,
                MoveEffect::DreamEater | MoveEffect::Counter | MoveEffect::MirrorCoat | MoveEffect::Phaze
            )
            && !drain_into_sub
            && mdata.acc_idx == 10
            && self.trace.cur_acc_boost >= 0
            && self.trace.cur_eva_boost <= 0
            && !self.trace.cur_protected
            && !self.trace.protected_this_turn[def_s]
            && !self.trace.cur_failed
        {
            if let Some(def_slot) = self.sides[def_s].active_slot {
                self.record_revealed_held_item(def_s, def_slot, ITEM_BRIGHTPOWDER);
            }
        }
    }

    fn handle_cant(&mut self, parts: &[&str]) {
        let Some((s, nick)) = parse_ident(parts[2]) else {
            return;
        };
        let Some(slot) = self.sides[s]
            .active_slot
            .or_else(|| self.sides[s].find_slot(nick, None))
        else {
            return;
        };
        let reason = normalize_id(parts[3]);
        self.trace.acted_this_turn[s] = true;
        if self.turn > 0 && self.cur_turn_action[s] == ObservedTurnAction::None {
            self.cur_turn_action[s] = ObservedTurnAction::Involuntary;
        }
        self.sides[s].destiny_bond = false;
        self.sides[s ^ 1].destiny_bond = false;
        self.sides[s].rollout_cnt = 0;
        self.sides[s].rollout_move = MOVE_NONE;
        self.sides[s].charging_move = None;
        self.sides[s].locked_move = None;
        self.sides[s ^ 1].locked_first_hit_recv = false;
        match reason.as_str() {
            "slp" => {
                self.sides[s].roster[slot].status = Status::Slp;
                self.sides[s].roster[slot].sleep_turns =
                    self.sides[s].roster[slot].sleep_turns.saturating_add(1);
                self.exclude_item(s, slot, ITEM_MINTBERRY);
                self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
            }
            "par" => {
                self.sides[s].roster[slot].status = Status::Par;
                self.exclude_item(s, slot, ITEM_PRZCUREBERRY);
                self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
            }
            "frz" => {
                self.sides[s].roster[slot].status = Status::Frz;
                // Gen 2: Burnt Berry cures Freeze!
                self.exclude_item(s, slot, ITEM_BURNTBERRY);
                self.exclude_item(s, slot, ITEM_MIRACLEBERRY);
            }
            "flinch" => {
                // King's Rock inverse proof: if the attacker's move has `MF_KINGS_ROCK`
                // AND no native flinch (`SecKind::Flinch`), flinching 100% PROVES King's Rock!
                if let Some(att_s) = self.trace.cur_actor {
                    if att_s != s && self.trace.cur_move != MOVE_NONE {
                        let mdata = MOVE_TABLE[self.trace.cur_move as usize];
                        if (mdata.flags & MF_KINGS_ROCK) != 0 && mdata.sec_kind != SecKind::Flinch {
                            if let Some(att_slot) = self.sides[att_s].active_slot {
                                self.record_revealed_held_item(att_s, att_slot, ITEM_KINGSROCK);
                            }
                        }
                    }
                }
            }
            "recharge" => {
                self.sides[s].must_recharge = false;
            }
            "disable" => {
                self.out_of_scope = true;
            }
            _ => {}
        }
    }

    fn apply_condition(&mut self, s: usize, slot: usize, cond: &str) {
        let (num_opt, den_opt, st_opt) = parse_condition_full(cond);
        let m = &mut self.sides[s].roster[slot];
        if let Some(st) = st_opt {
            if st == Status::Fnt {
                m.fainted = true;
                m.status = Status::Fnt;
                m.hp_num = 0;
                m.hp_exact = Some(0);
            } else {
                m.status = st;
            }
        }
        let (Some(num), Some(den)) = (num_opt, den_opt) else {
            return;
        };
        m.hp_num = num;
        m.hp_den = den;
        if den == 0 {
            return;
        }
        let base_hp = SPECIES_TABLE[m.species as usize].base_hp;
        let min_legal = calc_hp_stat(base_hp, m.level, 0, 0);
        let max_legal = calc_hp_stat(base_hp, m.level, 15, 64);
        let is_exact = den >= min_legal
            && den <= max_legal
            && (self.cfg.exact_hp_feed || (den != 100 && den != 48));
        if is_exact {
            m.hp_exact = Some(num);
            if m.observed_maxhp != Some(den) {
                if let Some(prev) = m.observed_maxhp {
                    if prev != den {
                        self.deduction_conflicts += 1;
                    }
                }
                m.observed_maxhp = Some(den);
                let dv_mask = hp_dv_mask_for_maxhp(m.species, m.level, den);
                m.hp_dv_mask &= dv_mask;
                if !m.propagate_dv_masks() {
                    self.deduction_conflicts += 1;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Ground-truth soundness auditor (for automated fuzz & replay verification)
    // -------------------------------------------------------------------------

    /// Verify EVERY deductive bound on `opp_side()` against the true hidden opponent roster
    /// and picked 3-mon indices. Returns a list of soundness violations (empty == 100% sound!).
    pub fn verify_against_truth(
        &self,
        truth_roster: &[MonStatic; 6],
        truth_picked: &[usize; 3],
    ) -> Vec<String> {
        let mut errs = Vec::new();
        let opp = self.opp();
        if self.out_of_scope {
            return errs;
        }
        if self.deduction_conflicts > 0 {
            errs.push(format!("deduction_conflicts={}", self.deduction_conflicts));
        }

        // 1. Pick mask soundness
        if opp.roster.len() == 6 {
            let mut p = *truth_picked;
            p.sort_unstable();
            let sub_idx = SUBSETS_6_3
                .iter()
                .position(|s| [s[0] as usize, s[1] as usize, s[2] as usize] == p);
            if let Some(idx) = sub_idx {
                if (opp.legal_pick_mask & (1u32 << idx)) == 0 {
                    errs.push(format!("truth pick {:?} excluded from legal_pick_mask", p));
                }
            }
        }

        // 2. Per-mon bounds soundness
        for (i, m) in opp.roster.iter().enumerate() {
            let t = truth_roster[i];
            if t.species == 0 {
                continue;
            }
            if m.species != t.species || m.level != t.level() {
                errs.push(format!("slot {i}: species/level mismatch"));
                continue;
            }
            if let Some(om) = m.observed_maxhp {
                if om != t.max_hp() {
                    errs.push(format!("slot {i}: observed_maxhp={om} != truth {}", t.max_hp()));
                }
            }
            let t_spe = t.stat(4) as u16;
            if t_spe < m.spe_lb || t_spe > m.spe_ub {
                errs.push(format!(
                    "slot {i}: truth spe={t_spe} outside [{}, {}]",
                    m.spe_lb, m.spe_ub
                ));
            }
            let t_atk = t.stat(0) as u16;
            if t_atk < m.atk_lb || t_atk > m.atk_ub {
                errs.push(format!(
                    "slot {i}: truth atk={t_atk} outside [{}, {}]",
                    m.atk_lb, m.atk_ub
                ));
            }
            // Moves
            for k in 0..m.n_revealed_moves as usize {
                let rm = m.revealed_moves[k];
                if !t.moves.contains(&rm) {
                    errs.push(format!("slot {i}: revealed move {rm} not in truth {:?}", t.moves));
                }
            }
            // Hidden Power type
            if t.moves.contains(&MOVE_HIDDENPOWER) && t.hp_type() >= TYPE_FIGHTING && t.hp_type() <= TYPE_DARK {
                let bit = 1u16 << (t.hp_type() - TYPE_FIGHTING);
                if (m.hp_type_mask & bit) == 0 {
                    errs.push(format!(
                        "slot {i}: truth hp_type={} excluded from mask=0x{:04X}",
                        t.hp_type(),
                        m.hp_type_mask
                    ));
                }
            }
            // Original item
            if let Some(orig) = m.original_item {
                let truth_it = if t.item == ITEM_NONE { None } else { Some(t.item) };
                if orig != truth_it {
                    errs.push(format!("slot {i}: original_item={orig:?} != truth {truth_it:?}"));
                }
            }
            if t.item != ITEM_NONE && m.is_item_excluded(t.item) {
                errs.push(format!(
                    "slot {i}: truth item={} falsely excluded (mask=0x{:016X})",
                    t.item, m.excluded_items
                ));
            }
        }
        errs
    }
}

// -----------------------------------------------------------------------------
// Wide-envelope Castle damage formula bounds (100% conservative over roll 217..=255)
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn wide_castle_dmg_range(
    att_lv: u32,
    att_sp: gen2_castle_engine::dex_data::SpeciesData,
    def_sp: gen2_castle_engine::dex_data::SpeciesData,
    mv_type: u8,
    bp_lo: u32,
    bp_hi: u32,
    is_phys: bool,
    a_lo: u16,
    a_hi: u16,
    def_raw: u16,
    att_stage: i8,
    def_stage: i8,
    crit: bool,
    burned: bool,
    screen: bool,
    weather: Weather,
    foresight: bool,
    is_boom: bool,
    allow_item_boost: bool,
    force_2x_item: bool,
    def_metal_powder: bool,
) -> (u16, u16) {
    let (modifier, immune) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, foresight);
    if immune {
        return (0, 0);
    }

    let ignore = crit && att_stage <= def_stage;
    let eff_a = |raw: u16, extra_2x: bool| -> u32 {
        let stg = if ignore { 0 } else { att_stage };
        let mut v = apply_boost_stage(raw as i32, stg).max(1) as u32;
        if extra_2x {
            v <<= 1;
        }
        v = v.clamp(1, 999);
        if burned && !ignore {
            v = (v >> 1).max(1);
        }
        v
    };
    let eff_d = |raw: u16| -> u32 {
        let stg = if ignore { 0 } else { def_stage };
        let mut v = apply_boost_stage(raw as i32, stg).max(1) as u32;
        if def_metal_powder {
            v += v >> 1;
        }
        if screen && !ignore {
            v <<= 1;
        }
        v.clamp(1, 999)
    };

    let has_2x_item = force_2x_item
        || (allow_item_boost
            && ((is_phys && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB)
                || (!is_phys && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL)));
    let atk_min = eff_a(a_lo, force_2x_item);
    let atk_max = eff_a(a_hi, has_2x_item);
    let def_v = eff_d(def_raw);

    let stab = att_sp.type1 == mv_type || att_sp.type2 == mv_type;
    let eval_dmg = |atk: u32, power: u32, roll: u32, type_boost: bool| -> u16 {
        let base = castle_damage_base(
            att_lv as i32, power as i32, atk as i32, def_v as i32,
            is_phys, is_boom, crit, type_boost, weather, mv_type, stab, modifier, false, 1, 1,
        );
        apply_castle_roll(base, roll) as u16
    };

    // Damage is monotone in attack on either side of the stat rescaling
    // at 256. Rounding both stats down can move damage in either direction.
    let mut lo = eval_dmg(atk_min, bp_lo, 217, false);
    let mut hi = eval_dmg(atk_max, bp_hi, 255, allow_item_boost);
    if atk_min < 256 && atk_max >= 256 {
        lo = lo.min(eval_dmg(256, bp_lo, 217, false));
        hi = hi.max(eval_dmg(255, bp_hi, 255, allow_item_boost));
    }
    (lo.saturating_sub(2), hi.saturating_add(2))
}

// -----------------------------------------------------------------------------
// Protocol string parsing helpers
// -----------------------------------------------------------------------------

fn parse_side(s: &str) -> Option<usize> {
    let t = s.trim();
    if t.starts_with("p1") {
        Some(0)
    } else if t.starts_with("p2") {
        Some(1)
    } else {
        None
    }
}

fn parse_ident(s: &str) -> Option<(usize, &str)> {
    let t = s.trim();
    let side = parse_side(t)?;
    let name = t.split_once(": ").map(|x| x.1).unwrap_or("");
    Some((side, name))
}

pub(crate) fn parse_details(details: &str) -> (&str, u8, u8) {
    let mut parts = details.split(',').map(str::trim);
    let sp = parts.next().unwrap_or("");
    let mut lv = 50u8;
    let mut gender = 0u8;
    for tok in parts {
        if let Some(rest) = tok.strip_prefix('L') {
            if let Ok(v) = rest.parse::<u8>() {
                lv = v;
            }
        } else if tok == "M" {
            gender = 1;
        } else if tok == "F" {
            gender = 2;
        }
    }
    (sp, lv, gender)
}

fn parse_status_code(s: &str) -> Status {
    match s.trim().to_ascii_lowercase().as_str() {
        "brn" => Status::Brn,
        "par" => Status::Par,
        "slp" => Status::Slp,
        "frz" => Status::Frz,
        "psn" => Status::Psn,
        "tox" => Status::Tox,
        "fnt" => Status::Fnt,
        _ => Status::None,
    }
}

pub(crate) fn parse_condition(cond: &str) -> (Option<u16>, Option<u16>) {
    let (n, d, _) = parse_condition_full(cond);
    (n, d)
}

fn parse_condition_full(cond: &str) -> (Option<u16>, Option<u16>, Option<Status>) {
    let t = cond.trim();
    if t.is_empty() {
        return (None, None, None);
    }
    let mut it = t.split_whitespace();
    let hp_part = it.next().unwrap_or("");
    let st_part = it.next().map(parse_status_code);
    if hp_part == "0" || st_part == Some(Status::Fnt) {
        if let Some((n_s, d_s)) = hp_part.split_once('/') {
            return (n_s.parse().ok(), d_s.parse().ok(), Some(Status::Fnt));
        }
        return (Some(0), None, Some(Status::Fnt));
    }
    if let Some((n_s, d_s)) = hp_part.split_once('/') {
        (n_s.parse().ok(), d_s.parse().ok(), st_part)
    } else {
        (None, None, st_part)
    }
}

fn parse_stat_idx(s: &str) -> Option<usize> {
    match s.trim().to_ascii_lowercase().as_str() {
        "atk" => Some(0),
        "def" => Some(1),
        "spa" => Some(2),
        "spd" => Some(3),
        "spe" => Some(4),
        "accuracy" | "acc" => Some(5),
        "evasion" | "eva" => Some(6),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::dex_data::{TYPE_GROUND, TYPE_ICE};

    #[test]
    fn gender_and_exact_maxhp_dv_coupling() {
        // Female Snorlax (1:7 gender ratio -> Atk_DV in {0, 1}) eliminates 8 HP types at Turn 0!
        let snorlax_id = species_from_name("Snorlax").unwrap();
        let f_mask = hp_types_for_gender(snorlax_id, 2);
        assert_eq!(f_mask.count_ones(), 8);
        assert_eq!(atk_dv_range_for_gender(snorlax_id, 2), (0, 1));
        assert_eq!(atk_dv_range_for_gender(snorlax_id, 1), (2, 15));

        // Exact max HP == theoretical maximum (DV=15, effort=64) => HP_DV=15 => HP Dark uniquely!
        let zapdos_id = species_from_name("Zapdos").unwrap();
        let max_hp = calc_hp_stat(SPECIES_TABLE[zapdos_id as usize].base_hp, 55, 15, 64);
        let dmask = hp_dv_mask_for_maxhp(zapdos_id, 55, max_hp);
        assert_eq!(dmask, 1u16 << 15);
        let tmask = hp_type_mask_from_hp_dv_mask(dmask);
        // HP_DV=15 => atk_lsb=1, def_lsb=1 => 4 types ({1,3}×{1,3} -> Bug, Steel, Ice, Dark)
        assert_eq!(tmask.count_ones(), 4);
        assert_ne!(tmask & (1u16 << (TYPE_DARK - TYPE_FIGHTING)), 0);
        assert_ne!(tmask & (1u16 << (TYPE_ICE - TYPE_FIGHTING)), 0);
        assert_eq!(tmask & (1u16 << (gen2_castle_engine::dex_data::TYPE_FIRE - TYPE_FIGHTING)), 0);
    }

    #[test]
    fn item_clause_and_thief_separation() {
        let mut obs = Observer::new(0);
        for line in [
            "|poke|p1|Snorlax, L55, M|item",
            "|poke|p1|Zapdos, L50|item",
            "|poke|p1|Cloyster, L50, M|item",
            "|poke|p1|Marowak, L50, M|item",
            "|poke|p1|Gengar, L50, F|item",
            "|poke|p1|Starmie, L50|item",
            "|poke|p2|Snorlax, L55, M|item",
            "|poke|p2|Skarmory, L50, M|",
            "|poke|p2|Raikou, L50|item",
            "|poke|p2|Cloyster, L50, M|item",
            "|poke|p2|Exeggutor, L50, M|item",
            "|poke|p2|Tyranitar, L55, M|item",
            "|switch|p1a: Snorlax|Snorlax, L55, M|292/292",
            "|switch|p2a: Snorlax|Snorlax, L55, M|292/292",
            "|turn|1",
            "|-damage|p2a: Snorlax|250/292",
            "|-heal|p2a: Snorlax|268/292|[from] item: Leftovers",
            "|upkeep",
        ] {
            obs.push_line(line);
        }
        assert_eq!(obs.deduction_conflicts, 0);
        // p2 Snorlax confirmed Leftovers; all other 5 p2 mons exclude Leftovers via Item Clause!
        assert_eq!(obs.opp().roster[0].original_item, Some(Some(ITEM_LEFTOVERS)));
        for j in 1..6 {
            assert!(obs.opp().roster[j].is_item_excluded(ITEM_LEFTOVERS));
        }
        // p2 Skarmory had no `item` flag -> original_item = Some(None)
        assert_eq!(obs.opp().roster[1].original_item, Some(None));
        // Legal pick mask: Lv55 Snorlax appeared -> Tyranitar (Lv55) CANNOT be picked with it!
        // Remaining 4 Lv50 mons -> C(4,2) = 6 legal 3-mon subsets!
        assert_eq!(obs.opp().legal_pick_count(), 6);
    }

    #[test]
    fn castle_brightpowder_and_kingsrock_inverse_proofs() {
        let mut obs = Observer::new(0);
        for line in [
            "|poke|p1|Zapdos, L55|item",
            "|poke|p1|Snorlax, L50, M|item",
            "|poke|p1|Cloyster, L50, M|item",
            "|poke|p1|Gengar, L50, F|item",
            "|poke|p1|Starmie, L50|item",
            "|poke|p1|Marowak, L50, M|item",
            "|poke|p2|Snorlax, L55, M|item",
            "|poke|p2|Raikou, L50|item",
            "|poke|p2|Cloyster, L50, M|item",
            "|poke|p2|Exeggutor, L50, M|item",
            "|poke|p2|Skarmory, L50, M|item",
            "|poke|p2|Starmie, L50|item",
            "|switch|p1a: Zapdos|Zapdos, L55|212/212",
            "|switch|p2a: Snorlax|Snorlax, L55, M|292/292",
            "|turn|1",
            "|move|p1a: Zapdos|Thunderbolt|p2a: Snorlax",
            "|-miss|p1a: Zapdos|p2a: Snorlax",
            "|upkeep",
        ] {
            obs.push_line(line);
        }
        assert_eq!(obs.deduction_conflicts, 0);
        assert_eq!(obs.opp().roster[0].original_item, Some(Some(ITEM_BRIGHTPOWDER)));

        // King's Rock proof on Surf (MF_KINGS_ROCK, no native flinch)
        let mut obs2 = Observer::new(0);
        for line in [
            "|poke|p1|Snorlax, L55, M|item",
            "|poke|p2|Starmie, L55|item",
            "|switch|p1a: Snorlax|Snorlax, L55, M|292/292",
            "|switch|p2a: Starmie|Starmie, L55|171/171",
            "|turn|1",
            "|move|p2a: Starmie|Surf|p1a: Snorlax",
            "|-damage|p1a: Snorlax|230/292",
            "|cant|p1a: Snorlax|flinch",
            "|upkeep",
        ] {
            obs2.push_line(line);
        }
        assert_eq!(obs2.deduction_conflicts, 0);
        assert_eq!(obs2.opp().roster[0].original_item, Some(Some(ITEM_KINGSROCK)));
    }

    #[test]
    fn hidden_power_effectiveness_and_excluded_move_scope_exit() {
        let mut obs = Observer::new(0);
        for line in [
            "|poke|p1|Zapdos, L55|item",
            "|poke|p2|Raikou, L55|item",
            "|switch|p1a: Zapdos|Zapdos, L55|212/212",
            "|switch|p2a: Raikou|Raikou, L55|212/212",
            "|turn|1",
            "|move|p2a: Raikou|Hidden Power|p1a: Zapdos",
            "|-supereffective|p1a: Zapdos",
            "|-damage|p1a: Zapdos|150/212",
            "|upkeep",
        ] {
            obs.push_line(line);
        }
        assert_eq!(obs.deduction_conflicts, 0);
        // Rock (max HP_DV=11 -> max_hp=211) is impossible at observed 212 HP!
        // Intersecting exact MaxHP=212 with SE on Zapdos uniquely proves HP Ice!
        let mask = obs.opp().roster[0].hp_type_mask;
        assert_eq!(mask.count_ones(), 1);
        assert_ne!(mask & (1u16 << (TYPE_ICE - TYPE_FIGHTING)), 0);
        assert_eq!(mask & (1u16 << (TYPE_GROUND - TYPE_FIGHTING)), 0);

        // Excluded move latches out_of_scope cleanly
        obs.push_line("|move|p2a: Raikou|Future Sight|p1a: Zapdos");
        assert!(obs.out_of_scope);
    }

    #[test]
    fn castle_x3360_speed_stage_minus1_does_not_falsely_prove_quick_claw() {
        // Castle exact rational speed at -1 stage is 2/3 (2240/3360), NOT 66/100!
        // Lv50 Zapdos (max Spe = 152) at -1 has x3360 = 152 * 2240 = 340,480 > 101 * 3360 = 339,360.
        // Old `stage_num_den` gave `(152 * 66) / 100 = 100 < 101`, falsely proving Quick Claw!
        let mut obs = Observer::new(0);
        for line in [
            "|poke|p1|Snorlax, L55, M|item",
            "|poke|p2|Zapdos, L50|item",
            "|switch|p1a: Snorlax|Snorlax, L55, M|292/292",
            "|switch|p2a: Zapdos|Zapdos, L50|196/196",
        ] {
            obs.push_line(line);
        }
        obs.own_exact_stats[0] = Some([292, 178, 128, 128, 178, 101]);
        obs.own_exact_items[0] = Some(ITEM_LEFTOVERS);
        for line in [
            "|turn|1",
            "|-unboost|p2a: Zapdos|spe|1",
            "|turn|2",
            "|move|p2a: Zapdos|Thunderbolt|p1a: Snorlax",
            "|-damage|p1a: Snorlax|220/292",
            "|move|p1a: Snorlax|Body Slam|p2a: Zapdos",
            "|-damage|p2a: Zapdos|120/196",
            "|upkeep",
        ] {
            obs.push_line(line);
        }
        assert_eq!(obs.deduction_conflicts, 0);
        assert_eq!(obs.opp().roster[0].original_item, None, "must NOT falsely prove Quick Claw");
        assert!(obs.opp().roster[0].spe_lb <= 152);
    }
}
