//! Cache-line (`64 B`) pure-ADT `BattleState` and `96 B` `BattleStatic` for Gen 2 Castle (`castle-free`).
//!
//! Layout invariants (enforced at compile time):
//! - `size_of::<MonDyn>() == 6`, `align_of::<MonDyn>() == 2` (0 padding)
//! - `size_of::<BattleState>() == 64`, `align_of::<BattleState>() == 64` (0 padding, 1 x86 CL / 0.5 Apple CL)
//! - `size_of::<MonStatic>() == 16`, `align_of::<MonStatic>() == 16` (0 padding)
//! - `size_of::<BattleStatic>() == 96`, `align_of::<BattleStatic>() == 16` (0 padding)
//! - Zero heap allocations, zero PRNG bytes, zero derived caches.

use crate::dex_data::{MoveData, MoveEffect, ITEM_NONE, ITEM_TABLE, MOVE_TABLE, SPECIES_TABLE, TYPE_NONE};

// =========================================================================
// Core Enums & Constants
// =========================================================================

pub mod stat_idx {
    pub const ATK: usize = 0;
    pub const DEF: usize = 1;
    pub const SPA: usize = 2;
    pub const SPD: usize = 3;
    pub const SPE: usize = 4;
    pub const ACC: usize = 5;
    pub const EVA: usize = 6;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    None = 0,
    Brn = 1,
    Par = 2,
    Slp = 3,
    Frz = 4,
    Psn = 5,
    Tox = 6,
    Fnt = 7,
}

impl Status {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => Status::None,
            1 => Status::Brn,
            2 => Status::Par,
            3 => Status::Slp,
            4 => Status::Frz,
            5 => Status::Psn,
            6 => Status::Tox,
            _ => Status::Fnt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Weather {
    None = 0,
    Rain = 1,
    Sun = 2,
    Sandstorm = 3,
}

impl Weather {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v & 3 {
            1 => Weather::Rain,
            2 => Weather::Sun,
            3 => Weather::Sandstorm,
            _ => Weather::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Normal = 0,
    ForceSwitchP1 = 1,
    ForceSwitchP2 = 2,
    ForceSwitchBoth = 3,
    BatonPassP1 = 4,
    BatonPassP2 = 5,
    Done = 6,
}

impl Phase {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => Phase::Normal,
            1 => Phase::ForceSwitchP1,
            2 => Phase::ForceSwitchP2,
            3 => Phase::ForceSwitchBoth,
            4 => Phase::BatonPassP1,
            5 => Phase::BatonPassP2,
            _ => Phase::Done,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Winner {
    Ongoing = 0,
    P1 = 1,
    P2 = 2,
    Tie = 3,
}

impl Winner {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v & 3 {
            1 => Winner::P1,
            2 => Winner::P2,
            3 => Winner::Tie,
            _ => Winner::Ongoing,
        }
    }
}

/// Neutral 7-stat boosts (`+6` bias on bits `0..=27`, `toxic_counter = 0` on bits `28..=31`).
pub const NEUTRAL_BOOSTS_TC: u32 =
    6 | (6 << 4) | (6 << 8) | (6 << 12) | (6 << 16) | (6 << 20) | (6 << 24);

/// `active_vol: [u32; 2]` flag bits (`21..=31`).
pub mod vol_flag {
    pub const CURSE: u32 = 1 << 21;
    pub const LEECH_SEED: u32 = 1 << 22;
    pub const TRAPPED: u32 = 1 << 23;
    pub const DESTINY_BOND: u32 = 1 << 24;
    pub const ATTRACT: u32 = 1 << 25;
    pub const DEFENSE_CURL: u32 = 1 << 26;
    pub const MINIMIZE: u32 = 1 << 27;
    pub const NIGHTMARE: u32 = 1 << 28;
    pub const MIRACLE_NIGHTMARE: u32 = 1 << 29;
    pub const FOCUS_ENERGY: u32 = 1 << 30;
    /// Gen 2 `run_switch` clears `last_move` for `Spite` on both actives while preserving `Encore`.
    pub const SPITE_CLEARED: u32 = 1 << 31;

    /// Bits preserved across `Baton Pass` in Gen 2 Castle (incl. Castle #50① Defense Curl & Minimize):
    /// `confusion_turns (0..=2)`, `perish_turns (8..=10)`, `CURSE`, `LEECH_SEED`, `TRAPPED`,
    /// `DEFENSE_CURL`, `MINIMIZE`, `FOCUS_ENERGY`.
    pub const BATON_PASS_MASK: u32 =
        0x0000_0007 | (0x7 << 8) | CURSE | LEECH_SEED | TRAPPED | DEFENSE_CURL | MINIMIZE | FOCUS_ENERGY;
}

// =========================================================================
// Actions (`Action(u8)` / `ActionMask(u8)`, 1 byte!)
// =========================================================================

/// Compact 3v3 action code (`0..=7`):
/// - `0..=3`: Use move slot `0..=3`
/// - `4`: Forced Struggle / Recharge / Rollout continuation (`Fight`)
/// - `5..=7`: Switch to party slot `0..=2` (`5 + slot`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Action(pub u8);

impl Action {
    pub const FIGHT: Self = Self(4);
    pub const PASS: Self = Self(255);

    #[inline(always)]
    pub const fn move_slot(slot: usize) -> Self {
        Self((slot & 3) as u8)
    }

    #[inline(always)]
    pub const fn switch_slot(slot: usize) -> Self {
        Self(5 + (slot as u8))
    }

    #[inline(always)]
    pub const fn is_switch(self) -> bool {
        self.0 >= 5 && self.0 <= 7
    }

    #[inline(always)]
    pub const fn switch_target(self) -> usize {
        (self.0 - 5) as usize
    }
}

/// 1-byte legal action bitmask (`bits 0..=7` correspond to `Action(0..=7)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct ActionMask(pub u8);

impl ActionMask {
    /// Branchless O(1) rank-to-action nibble LUT for all 256 8-bit masks (1 KB, L1d-resident).
    const SELECT8: [u32; 256] = {
        let mut lut = [0u32; 256];
        let mut mask = 0u32;
        while mask < 256 {
            let mut bits = mask;
            let mut rank = 0u32;
            let mut packed = 0u32;
            while bits != 0 {
                packed |= bits.trailing_zeros() << (rank * 4);
                bits &= bits - 1;
                rank += 1;
            }
            lut[mask as usize] = packed;
            mask += 1;
        }
        lut
    };

    #[inline(always)]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline(always)]
    pub fn set(&mut self, act: Action) {
        if act.0 < 8 {
            self.0 |= 1u8 << act.0;
        }
    }

    #[inline(always)]
    pub const fn contains(self, act: Action) -> bool {
        act.0 < 8 && (self.0 & (1u8 << act.0)) != 0
    }

    #[inline(always)]
    pub const fn count(self) -> usize {
        self.0.count_ones() as usize
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn first(self) -> Action {
        if self.0 == 0 {
            Action::PASS
        } else {
            Action(self.0.trailing_zeros() as u8)
        }
    }

    /// Return the `idx`-th set action (`0 <= idx < count()`) in 1 branchless table lookup.
    #[inline(always)]
    pub const fn nth(self, idx: usize) -> Action {
        Action(((Self::SELECT8[self.0 as usize] >> ((idx & 7) * 4)) & 0xF) as u8)
    }
}

// =========================================================================
// Immutable Static Battle Spec (`MonStatic = 16 B`, `BattleStatic = 96 B`)
// =========================================================================

/// Immutable per-Pokémon spec (`16 B`, `align(16)`, 0 padding).
///
/// Packs all 6 precomputed Lv.50–55 stats (`<= 396 < 512`, `9b` each = `54b`)
/// plus `level`, `hp_type`, and `gender` into a single `u64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct MonStatic {
    /// - `0..=53` (`6 × 9b`): `[max_hp, atk, def, spa, spd, spe]` (`0..=511`)
    /// - `54..=56` (`3b`): `level - 50` (`0..=5` -> Lv.50..=55)
    /// - `57..=60` (`4b`): `hp_type - 1` (`0..=15` -> non-Normal TypeId `1..=16`)
    /// - `61..=62` (`2b`): `gender` (`0=N, 1=M, 2=F`)
    /// - `63` (`1b`): spare (`0`)
    pub stats_meta: u64,
    pub moves: [u8; 4],
    pub species: u8,
    pub item: u8,
    pub hp_power: u8,
    pub happiness: u8,
}

const _: () = assert!(core::mem::size_of::<MonStatic>() == 16);
const _: () = assert!(core::mem::align_of::<MonStatic>() == 16);

impl MonStatic {
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub const fn new(
        species: u8,
        level: u8,
        max_hp: u16,
        stats: [u16; 5],
        moves: [u8; 4],
        item: u8,
        gender: u8,
        hp_type: u8,
        hp_power: u8,
        happiness: u8,
    ) -> Self {
        let lvl_off = if level >= 50 && level <= 55 {
            (level - 50) as u64
        } else {
            0
        };
        let hp_t = if hp_type >= 1 && hp_type <= 16 {
            (hp_type - 1) as u64
        } else {
            0
        };
        let meta = ((max_hp as u64) & 0x1FF)
            | (((stats[0] as u64) & 0x1FF) << 9)
            | (((stats[1] as u64) & 0x1FF) << 18)
            | (((stats[2] as u64) & 0x1FF) << 27)
            | (((stats[3] as u64) & 0x1FF) << 36)
            | (((stats[4] as u64) & 0x1FF) << 45)
            | ((lvl_off & 7) << 54)
            | ((hp_t & 15) << 57)
            | (((gender as u64) & 3) << 61);
        Self {
            stats_meta: meta,
            moves,
            species,
            item,
            hp_power,
            happiness,
        }
    }

    #[inline(always)]
    pub const fn is_present(self) -> bool {
        self.species != 0
    }

    #[inline(always)]
    pub const fn max_hp(self) -> u16 {
        (self.stats_meta & 0x1FF) as u16
    }

    /// Precomputed stored stat `idx` (`0=Atk, 1=Def, 2=SpA, 3=SpD, 4=Spe`).
    #[inline(always)]
    pub const fn stat(self, idx: usize) -> i32 {
        ((self.stats_meta >> (9 * (idx + 1))) & 0x1FF) as i32
    }

    #[inline(always)]
    pub const fn level(self) -> u8 {
        50 + (((self.stats_meta >> 54) & 7) as u8)
    }

    /// Hidden Power `TypeId` (`1..=16`).
    #[inline(always)]
    pub const fn hp_type(self) -> u8 {
        1 + (((self.stats_meta >> 57) & 15) as u8)
    }

    /// Type of a learned move for damage, immunity and screen checks.
    /// Struggle has separate neutral-hit rules in the battle engine.
    #[inline(always)]
    pub fn move_type(self, data: &MoveData) -> u8 {
        if data.effect == MoveEffect::HiddenPower {
            self.hp_type()
        } else {
            data.move_type
        }
    }

    /// `0 = Genderless (N)`, `1 = Male (M)`, `2 = Female (F)`.
    #[inline(always)]
    pub const fn gender(self) -> u8 {
        ((self.stats_meta >> 61) & 3) as u8
    }

    #[inline(always)]
    pub const fn num_moves(self) -> usize {
        let mut n = 0;
        while n < 4 && self.moves[n] != 0 {
            n += 1;
        }
        n
    }

    #[inline(always)]
    pub const fn species_data(self) -> &'static crate::dex_data::SpeciesData {
        &SPECIES_TABLE[self.species as usize]
    }

    #[inline(always)]
    pub const fn has_type(self, t: u8) -> bool {
        let sp = self.species_data();
        sp.type1 == t || (sp.type2 != TYPE_NONE && sp.type2 == t)
    }

    /// Lossless canonical 16-byte little-endian encoding (zero `unsafe`).
    pub const fn to_le_bytes(self) -> [u8; 16] {
        let Self {
            stats_meta,
            moves,
            species,
            item,
            hp_power,
            happiness,
        } = self;
        let sm = stats_meta.to_le_bytes();
        [
            sm[0], sm[1], sm[2], sm[3], sm[4], sm[5], sm[6], sm[7],
            moves[0], moves[1], moves[2], moves[3],
            species, item, hp_power, happiness,
        ]
    }

    /// Decode canonical 16-byte little-endian representation.
    pub const fn from_le_bytes(b: [u8; 16]) -> Self {
        let stats_meta = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        Self {
            stats_meta,
            moves: [b[8], b[9], b[10], b[11]],
            species: b[12],
            item: b[13],
            hp_power: b[14],
            happiness: b[15],
        }
    }
}

pub type TeamStatic = [MonStatic; 3];
pub type RosterStatic = [MonStatic; 6];

/// Complete immutable 3v3 battle specification (`96 B`, `align(16)`, 0 padding).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct BattleStatic {
    pub teams: [TeamStatic; 2],
}

const _: () = assert!(core::mem::size_of::<BattleStatic>() == 96);
const _: () = assert!(core::mem::align_of::<BattleStatic>() == 16);

impl BattleStatic {
    #[inline]
    pub const fn new(p1: TeamStatic, p2: TeamStatic) -> Self {
        Self::with_match_flags([p1, p2])
    }

    #[inline]
    pub const fn from_rosters(
        r1: &RosterStatic,
        p1: [usize; 3],
        r2: &RosterStatic,
        p2: [usize; 3],
    ) -> Self {
        Self::with_match_flags([
            [r1[p1[0]], r1[p1[1]], r1[p1[2]]],
            [r2[p2[0]], r2[p2[1]], r2[p2[2]]],
        ])
    }

    /// Stamp 6 match-level rare-item presence bits into bit 63 of the 6 `MonStatic.stats_meta`
    /// fields (`0` extra bytes: `BattleStatic` remains `96 B`).
    #[inline]
    const fn with_match_flags(mut teams: [TeamStatic; 2]) -> Self {
        use crate::dex_data::ItemKind;
        let mut qc = false;
        let mut sberry = false;
        let mut bp = false;
        let mut fband = false;
        let mut krock = false;
        let mut bgene = false;
        let mut s = 0usize;
        while s < 2 {
            let mut m = 0usize;
            while m < 3 {
                teams[s][m].stats_meta &= !(1u64 << 63);
                let item = teams[s][m].item;
                if item != ITEM_NONE {
                    match ITEM_TABLE[item as usize].kind {
                        ItemKind::QuickClaw => qc = true,
                        ItemKind::MiracleBerry
                        | ItemKind::MintBerry
                        | ItemKind::PrzCureBerry
                        | ItemKind::PsnCureBerry
                        | ItemKind::BurntBerry
                        | ItemKind::IceBerry => sberry = true,
                        ItemKind::BrightPowder => bp = true,
                        ItemKind::FocusBand => fband = true,
                        ItemKind::KingsRock => krock = true,
                        ItemKind::BerserkGene => bgene = true,
                        _ => {}
                    }
                }
                m += 1;
            }
            s += 1;
        }
        if qc {
            teams[0][0].stats_meta |= 1u64 << 63;
        }
        if sberry {
            teams[0][1].stats_meta |= 1u64 << 63;
        }
        if bp {
            teams[0][2].stats_meta |= 1u64 << 63;
        }
        if fband {
            teams[1][0].stats_meta |= 1u64 << 63;
        }
        if krock {
            teams[1][1].stats_meta |= 1u64 << 63;
        }
        if bgene {
            teams[1][2].stats_meta |= 1u64 << 63;
        }
        Self { teams }
    }

    #[inline(always)]
    pub const fn has_any_quick_claw(&self) -> bool {
        (self.teams[0][0].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn has_any_status_berry(&self) -> bool {
        (self.teams[0][1].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn has_any_brightpowder(&self) -> bool {
        (self.teams[0][2].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn has_any_focus_band(&self) -> bool {
        (self.teams[1][0].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn has_any_kings_rock(&self) -> bool {
        (self.teams[1][1].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn has_any_berserk_gene(&self) -> bool {
        (self.teams[1][2].stats_meta >> 63) != 0
    }

    #[inline(always)]
    pub const fn mon(&self, side: usize, slot: usize) -> &MonStatic {
        let s = side & 1;
        let sl = if slot < 3 { slot } else { 0 };
        &self.teams[s][sl]
    }

    /// Resolve `item_src` (`0 = None`, `1..=6 = initial item of mon 0..5`), zero bounds checks.
    #[inline(always)]
    pub const fn item_by_src(&self, item_src: u8) -> u8 {
        if item_src == 0 || item_src > 6 {
            ITEM_NONE
        } else {
            let idx = (item_src - 1) as usize;
            if idx < 3 {
                self.teams[0][idx].item
            } else {
                let sl = idx - 3;
                self.teams[1][if sl < 3 { sl } else { 0 }].item
            }
        }
    }

    /// Lossless canonical 96-byte little-endian encoding (zero `unsafe`).
    pub fn to_le_bytes(&self) -> [u8; 96] {
        let Self { teams } = *self;
        let mut out = [0u8; 96];
        let mut off = 0usize;
        for s in 0..2 {
            for sl in 0..3 {
                out[off..off + 16].copy_from_slice(&teams[s][sl].to_le_bytes());
                off += 16;
            }
        }
        out
    }

    /// Decode canonical 96-byte little-endian representation.
    pub fn from_le_bytes(b: [u8; 96]) -> Self {
        let mut teams = [[MonStatic::default(); 3]; 2];
        let mut off = 0usize;
        for s in 0..2 {
            for sl in 0..3 {
                let mut chunk = [0u8; 16];
                chunk.copy_from_slice(&b[off..off + 16]);
                teams[s][sl] = MonStatic::from_le_bytes(chunk);
                off += 16;
            }
        }
        Self { teams }
    }
}

// =========================================================================
// Mutable Battle State (`MonDyn = 6 B`, `BattleState = 64 B`, `align(64)`)
// =========================================================================

/// Mutable per-Pokémon state (`6 B`, `align(2)`, 0 padding).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MonDyn {
    /// - `0..=9` (`10b`): `hp` (`0..=1023`)
    /// - `10..=12` (`3b`): `status` (`0..=7`)
    /// - `13..=15` (`3b`): `sleep_turns` (`0..=6`)
    pub hp_status: u16,
    /// Untouched raw `u8` PP for slots `0..=3` (`0..=64`).
    pub pp: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<MonDyn>() == 6);
const _: () = assert!(core::mem::align_of::<MonDyn>() == 2);

impl MonDyn {
    #[inline]
    pub const fn from_static(m: MonStatic) -> Self {
        if m.species == 0 {
            return Self {
                hp_status: (Status::Fnt as u16) << 10,
                pp: [0; 4],
            };
        }
        let pp = [
            MOVE_TABLE[m.moves[0] as usize].max_pp,
            MOVE_TABLE[m.moves[1] as usize].max_pp,
            MOVE_TABLE[m.moves[2] as usize].max_pp,
            MOVE_TABLE[m.moves[3] as usize].max_pp,
        ];
        Self {
            hp_status: m.max_hp() & 0x3FF,
            pp,
        }
    }

    #[inline(always)]
    pub const fn hp(self) -> u16 {
        self.hp_status & 0x3FF
    }

    #[inline(always)]
    pub fn set_hp(&mut self, hp: u16) {
        self.hp_status = (self.hp_status & !0x3FF) | (hp & 0x3FF);
    }

    #[inline(always)]
    pub const fn status(self) -> Status {
        Status::from_u8(((self.hp_status >> 10) & 7) as u8)
    }

    #[inline(always)]
    pub const fn status_raw(self) -> u8 {
        ((self.hp_status >> 10) & 7) as u8
    }

    #[inline(always)]
    pub fn set_status(&mut self, st: Status) {
        self.hp_status = (self.hp_status & !(7 << 10)) | ((st as u16) << 10);
        if !matches!(st, Status::Slp) {
            self.hp_status &= !(7 << 13);
        }
    }

    #[inline(always)]
    pub const fn sleep_turns(self) -> u8 {
        ((self.hp_status >> 13) & 7) as u8
    }

    #[inline(always)]
    pub fn set_sleep_turns(&mut self, t: u8) {
        self.hp_status = (self.hp_status & !(7 << 13)) | (((t & 7) as u16) << 13);
    }

    #[inline(always)]
    pub const fn is_alive(self) -> bool {
        self.hp() != 0
    }
}

/// Complete mutable 3v3 Castle battle state: EXACTLY `64 B` (`align(64)`, 0 padding, `8 × u64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct BattleState {
    /// 6 picked Pokémon (`0..36`, `36 B`, `align(2)`).
    pub mons: [[MonDyn; 3]; 2],
    /// Active 7×4b boosts (`+6` bias) | 4b `toxic_counter` (`36..44`, `8 B`, `align(4)`).
    pub boosts_tc: [u32; 2],
    /// Active timers & 12 volatile flags (`44..52`, `8 B`, `align(4)`).
    pub active_vol: [u32; 2],
    /// Per-side active slot, spikes, screens, mist, foresight, perish_caster (`52..56`, `4 B`, `align(2)`).
    pub side_ctrl: [u16; 2],
    /// `turn (10b)` | `P1 Rollout hit (1b)` | `phase (3b)` | `winner (2b)` (`56..58`, `2 B`, `align(2)`).
    pub turn_phase_win: u16,
    /// Direct `u8` active Substitute HP (`58..60`, `2 B`, `align(1)`).
    pub sub_hp: [u8; 2],
    /// `item_src[0..6] (18b)` | `weather (5b)` | `mid_turn (6b)` | `stall (2b)` | `P2 Rollout hit (1b)` (`60..64`, `4 B`, `align(4)`).
    pub items_field: u32,
}

const _: () = assert!(core::mem::size_of::<BattleState>() == 64);
const _: () = assert!(core::mem::align_of::<BattleState>() == 64);

impl BattleState {
    /// Initialize a fresh Turn-1 battle from `&BattleStatic` with slot `0` active on both sides.
    /// Note: caller should run `init_battle()` for Turn-0 Berserk Gene procs via `BattleRng`.
    pub const fn new(info: &BattleStatic) -> Self {
        let mons = [
            [
                MonDyn::from_static(info.teams[0][0]),
                MonDyn::from_static(info.teams[0][1]),
                MonDyn::from_static(info.teams[0][2]),
            ],
            [
                MonDyn::from_static(info.teams[1][0]),
                MonDyn::from_static(info.teams[1][1]),
                MonDyn::from_static(info.teams[1][2]),
            ],
        ];
        let mut items_field = 0u32;
        let mut idx = 0usize;
        while idx < 6 {
            let m = info.teams[idx / 3][idx % 3];
            if m.species != 0 && m.item != ITEM_NONE {
                items_field |= ((idx as u32) + 1) << (idx * 3);
            }
            idx += 1;
        }
        // `last_move_slot = 4` (None) in bits 13..=15 of active_vol
        let init_vol = 4u32 << 13;
        // `pending_move = 6` (None) in bits 23..=25 of items_field
        items_field |= 6u32 << 23;
        Self {
            mons,
            boosts_tc: [NEUTRAL_BOOSTS_TC; 2],
            active_vol: [init_vol; 2],
            side_ctrl: [0; 2],
            turn_phase_win: 1, // turn = 1, Phase::Normal, Winner::Ongoing
            sub_hp: [0; 2],
            items_field,
        }
    }

    // ---- Turn / Phase / Winner ----

    #[inline(always)]
    pub const fn turn(&self) -> u16 {
        self.turn_phase_win & 0x3FF
    }

    #[inline(always)]
    pub fn set_turn(&mut self, t: u16) {
        let clamped = if t > 1023 { 1023 } else { t };
        self.turn_phase_win = (self.turn_phase_win & !0x3FF) | clamped;
    }

    #[inline(always)]
    pub fn inc_turn(&mut self) {
        let t = self.turn();
        if t < 1023 {
            self.set_turn(t + 1);
        }
    }

    /// Castle #53: whether `side`'s active mon received Hit 1 of foe's locked `Rollout`
    /// (enabling Counter on Hits 2..5). Packed in `turn_phase_win` bit 10 (P1) and `items_field` bit 31 (P2).
    #[inline(always)]
    pub const fn locked_first_hit_recv(&self, side: usize) -> bool {
        if side == 0 {
            (self.turn_phase_win & (1 << 10)) != 0
        } else {
            (self.items_field & (1 << 31)) != 0
        }
    }

    #[inline(always)]
    pub fn set_locked_first_hit_recv(&mut self, side: usize, on: bool) {
        if side == 0 {
            if on {
                self.turn_phase_win |= 1 << 10;
            } else {
                self.turn_phase_win &= !(1 << 10);
            }
        } else if on {
            self.items_field |= 1 << 31;
        } else {
            self.items_field &= !(1 << 31);
        }
    }

    #[inline(always)]
    pub const fn phase(&self) -> Phase {
        Phase::from_u8(((self.turn_phase_win >> 11) & 7) as u8)
    }

    #[inline(always)]
    pub fn set_phase(&mut self, p: Phase) {
        self.turn_phase_win = (self.turn_phase_win & !(7 << 11)) | ((p as u16) << 11);
    }

    #[inline(always)]
    pub const fn winner(&self) -> Winner {
        Winner::from_u8(((self.turn_phase_win >> 14) & 3) as u8)
    }

    #[inline(always)]
    pub fn set_winner(&mut self, w: Winner) {
        self.turn_phase_win = (self.turn_phase_win & !(3 << 14)) | ((w as u16) << 14);
        if !matches!(w, Winner::Ongoing) {
            self.set_phase(Phase::Done);
        }
    }

    #[inline(always)]
    pub const fn is_done(&self) -> bool {
        !matches!(self.winner(), Winner::Ongoing)
    }

    // ---- Side control (`side_ctrl: [u16; 2]`) ----

    #[inline(always)]
    pub const fn active_idx(&self, side: usize) -> usize {
        let idx = (self.side_ctrl[side & 1] & 3) as usize;
        if idx < 3 { idx } else { 0 }
    }

    #[inline(always)]
    pub fn set_active_idx(&mut self, side: usize, slot: usize) {
        self.side_ctrl[side] = (self.side_ctrl[side] & !3) | ((slot as u16) & 3);
    }

    #[inline(always)]
    pub const fn has_spikes(&self, side: usize) -> bool {
        (self.side_ctrl[side] & (1 << 2)) != 0
    }

    #[inline(always)]
    pub fn set_spikes(&mut self, side: usize, on: bool) {
        if on {
            self.side_ctrl[side] |= 1 << 2;
        } else {
            self.side_ctrl[side] &= !(1 << 2);
        }
    }

    #[inline(always)]
    pub const fn reflect_turns(&self, side: usize) -> u8 {
        ((self.side_ctrl[side] >> 3) & 7) as u8
    }

    #[inline(always)]
    pub fn set_reflect_turns(&mut self, side: usize, t: u8) {
        self.side_ctrl[side] = (self.side_ctrl[side] & !(7 << 3)) | (((t & 7) as u16) << 3);
    }

    #[inline(always)]
    pub const fn lightscreen_turns(&self, side: usize) -> u8 {
        ((self.side_ctrl[side] >> 6) & 7) as u8
    }

    #[inline(always)]
    pub fn set_lightscreen_turns(&mut self, side: usize, t: u8) {
        self.side_ctrl[side] = (self.side_ctrl[side] & !(7 << 6)) | (((t & 7) as u16) << 6);
    }

    #[inline(always)]
    pub const fn safeguard_turns(&self, side: usize) -> u8 {
        ((self.side_ctrl[side] >> 9) & 7) as u8
    }

    #[inline(always)]
    pub fn set_safeguard_turns(&mut self, side: usize, t: u8) {
        self.side_ctrl[side] = (self.side_ctrl[side] & !(7 << 9)) | (((t & 7) as u16) << 9);
    }

    #[inline(always)]
    pub const fn has_mist(&self, side: usize) -> bool {
        (self.side_ctrl[side] & (1 << 12)) != 0
    }

    #[inline(always)]
    pub fn set_mist(&mut self, side: usize, on: bool) {
        if on {
            self.side_ctrl[side] |= 1 << 12;
        } else {
            self.side_ctrl[side] &= !(1 << 12);
        }
    }

    #[inline(always)]
    pub const fn has_foresight(&self, side: usize) -> bool {
        (self.side_ctrl[side] & (1 << 13)) != 0
    }

    #[inline(always)]
    pub fn set_foresight(&mut self, side: usize, on: bool) {
        if on {
            self.side_ctrl[side] |= 1 << 13;
        } else {
            self.side_ctrl[side] &= !(1 << 13);
        }
    }

    #[inline(always)]
    pub const fn must_recharge(&self, side: usize) -> bool {
        (self.side_ctrl[side] & (1 << 14)) != 0
    }

    #[inline(always)]
    pub fn set_must_recharge(&mut self, side: usize, on: bool) {
        if on {
            self.side_ctrl[side] |= 1 << 14;
        } else {
            self.side_ctrl[side] &= !(1 << 14);
        }
    }

    #[inline(always)]
    pub const fn perish_caster(&self, side: usize) -> bool {
        (self.side_ctrl[side] & (1 << 15)) != 0
    }

    #[inline(always)]
    pub fn set_perish_caster(&mut self, side: usize, on: bool) {
        if on {
            self.side_ctrl[side] |= 1 << 15;
        } else {
            self.side_ctrl[side] &= !(1 << 15);
        }
    }

    // ---- Boosts & Toxic counter (`boosts_tc: [u32; 2]`) ----

    #[inline(always)]
    pub const fn boost(&self, side: usize, stat: usize) -> i8 {
        (((self.boosts_tc[side] >> (stat * 4)) & 0xF) as i8) - 6
    }

    #[inline(always)]
    pub fn set_boost(&mut self, side: usize, stat: usize, val: i8) {
        let c = if val < -6 {
            0
        } else if val > 6 {
            12
        } else {
            (val + 6) as u32
        };
        let shift = stat * 4;
        self.boosts_tc[side] = (self.boosts_tc[side] & !(0xF << shift)) | (c << shift);
    }

    #[inline(always)]
    pub const fn toxic_counter(&self, side: usize) -> u8 {
        ((self.boosts_tc[side] >> 28) & 0xF) as u8
    }

    #[inline(always)]
    pub fn set_toxic_counter(&mut self, side: usize, tc: u8) {
        let c = (tc.min(15)) as u32;
        self.boosts_tc[side] = (self.boosts_tc[side] & !(0xF << 28)) | (c << 28);
    }

    // ---- Active volatiles & timers (`active_vol: [u32; 2]`) ----

    #[inline(always)]
    pub const fn confusion_turns(&self, side: usize) -> u8 {
        (self.active_vol[side] & 7) as u8
    }

    #[inline(always)]
    pub fn set_confusion_turns(&mut self, side: usize, t: u8) {
        self.active_vol[side] = (self.active_vol[side] & !7) | ((t & 7) as u32);
    }

    #[inline(always)]
    pub const fn encore_turns(&self, side: usize) -> u8 {
        ((self.active_vol[side] >> 3) & 7) as u8
    }

    #[inline(always)]
    pub fn set_encore_turns(&mut self, side: usize, t: u8) {
        self.active_vol[side] = (self.active_vol[side] & !(7 << 3)) | (((t & 7) as u32) << 3);
    }

    #[inline(always)]
    pub const fn encore_slot(&self, side: usize) -> usize {
        ((self.active_vol[side] >> 6) & 3) as usize
    }

    #[inline(always)]
    pub fn set_encore_slot(&mut self, side: usize, slot: usize) {
        self.active_vol[side] = (self.active_vol[side] & !(3 << 6)) | (((slot & 3) as u32) << 6);
    }

    #[inline(always)]
    pub const fn perish_turns(&self, side: usize) -> u8 {
        ((self.active_vol[side] >> 8) & 7) as u8
    }

    #[inline(always)]
    pub fn set_perish_turns(&mut self, side: usize, t: u8) {
        self.active_vol[side] = (self.active_vol[side] & !(7 << 8)) | (((t & 7) as u32) << 8);
    }

    #[inline(always)]
    pub const fn stall_counter(&self, side: usize) -> u8 {
        ((self.active_vol[side] >> 11) & 3) as u8
    }

    #[inline(always)]
    pub fn set_stall_counter(&mut self, side: usize, c: u8) {
        self.active_vol[side] =
            (self.active_vol[side] & !(3 << 11)) | (((c.min(3)) as u32) << 11);
    }

    /// `0..=3` = last used move slot, `4` = none.
    #[inline(always)]
    pub const fn last_move_slot(&self, side: usize) -> u8 {
        ((self.active_vol[side] >> 13) & 7) as u8
    }

    #[inline(always)]
    pub fn set_last_move_slot(&mut self, side: usize, slot: u8) {
        self.active_vol[side] = (self.active_vol[side] & !(7 << 13)) | (((slot & 7) as u32) << 13);
    }

    #[inline(always)]
    pub const fn rollout_cnt(&self, side: usize) -> u8 {
        ((self.active_vol[side] >> 16) & 7) as u8
    }

    #[inline(always)]
    pub fn set_rollout_cnt(&mut self, side: usize, c: u8) {
        self.active_vol[side] = (self.active_vol[side] & !(7 << 16)) | (((c & 7) as u32) << 16);
    }

    #[inline(always)]
    pub const fn rollout_slot(&self, side: usize) -> usize {
        ((self.active_vol[side] >> 19) & 3) as usize
    }

    #[inline(always)]
    pub fn set_rollout_slot(&mut self, side: usize, slot: usize) {
        self.active_vol[side] =
            (self.active_vol[side] & !(3 << 19)) | (((slot & 3) as u32) << 19);
    }

    #[inline(always)]
    pub const fn has_vol(&self, side: usize, flag: u32) -> bool {
        (self.active_vol[side] & flag) != 0
    }

    #[inline(always)]
    pub fn set_vol(&mut self, side: usize, flag: u32) {
        self.active_vol[side] |= flag;
    }

    #[inline(always)]
    pub fn clear_vol(&mut self, side: usize, flag: u32) {
        self.active_vol[side] &= !flag;
    }

    // ---- Items, Weather, Mid-Turn BP, Mist, Foresight (`items_field: u32`) ----

    #[inline(always)]
    pub const fn item_src(&self, side: usize, slot: usize) -> u8 {
        let shift = (side * 3 + slot) * 3;
        ((self.items_field >> shift) & 7) as u8
    }

    #[inline(always)]
    pub fn set_item_src(&mut self, side: usize, slot: usize, src: u8) {
        let shift = (side * 3 + slot) * 3;
        self.items_field = (self.items_field & !(7 << shift)) | (((src & 7) as u32) << shift);
    }

    #[inline(always)]
    pub const fn mon_item(&self, info: &BattleStatic, side: usize, slot: usize) -> u8 {
        info.item_by_src(self.item_src(side, slot))
    }

    /// Zero-extra-load item lookup using already-loaded `own_item = info.mon(side, slot).item`.
    /// Hits the fast path on >99.9% of turns (whenever `Thief` hasn't transferred an item).
    #[inline(always)]
    pub const fn mon_item_fast(
        &self,
        info: &BattleStatic,
        side: usize,
        slot: usize,
        own_item: u8,
    ) -> u8 {
        let own_idx = side * 3 + slot;
        let src = ((self.items_field >> (own_idx * 3)) & 7) as u8;
        if src == (own_idx as u8) + 1 {
            own_item
        } else if src == 0 {
            ITEM_NONE
        } else {
            info.item_by_src(src)
        }
    }

    #[inline(always)]
    pub const fn mon_item_data(
        &self,
        info: &BattleStatic,
        side: usize,
        slot: usize,
    ) -> &'static crate::dex_data::ItemData {
        &ITEM_TABLE[self.mon_item(info, side, slot) as usize]
    }

    #[inline(always)]
    pub const fn weather(&self) -> Weather {
        Weather::from_u8(((self.items_field >> 18) & 3) as u8)
    }

    #[inline(always)]
    pub const fn weather_turns(&self) -> u8 {
        ((self.items_field >> 20) & 7) as u8
    }

    #[inline(always)]
    pub fn set_weather(&mut self, w: Weather, turns: u8) {
        let (wk, wt) = if turns == 0 || matches!(w, Weather::None) {
            (0u32, 0u32)
        } else {
            (w as u32, (turns & 7) as u32)
        };
        self.items_field = (self.items_field & !(0x1F << 18)) | (wk << 18) | (wt << 20);
    }

    /// Pending move during mid-turn `BATONN` switch (`0..=3` slot, `4=Struggle`, `5=Recharge`, `6=None`).
    #[inline(always)]
    pub const fn pending_move(&self) -> u8 {
        ((self.items_field >> 23) & 7) as u8
    }

    #[inline(always)]
    pub fn set_pending_move(&mut self, m: u8) {
        self.items_field = (self.items_field & !(7 << 23)) | (((m & 7) as u32) << 23);
    }

    #[inline(always)]
    pub const fn rest_deferred(&self) -> bool {
        (self.items_field & (1 << 26)) != 0
    }

    #[inline(always)]
    pub fn set_rest_deferred(&mut self, on: bool) {
        if on {
            self.items_field |= 1 << 26;
        } else {
            self.items_field &= !(1 << 26);
        }
    }

    #[inline(always)]
    pub const fn bp_pursuit(&self) -> bool {
        (self.items_field & (1 << 27)) != 0
    }

    #[inline(always)]
    pub fn set_bp_pursuit(&mut self, on: bool) {
        if on {
            self.items_field |= 1 << 27;
        } else {
            self.items_field &= !(1 << 27);
        }
    }

    #[inline(always)]
    pub const fn residuals_done(&self) -> bool {
        (self.items_field & (1 << 28)) != 0
    }

    #[inline(always)]
    pub fn set_residuals_done(&mut self, on: bool) {
        if on {
            self.items_field |= 1 << 28;
        } else {
            self.items_field &= !(1 << 28);
        }
    }

    #[inline(always)]
    pub const fn stalled_this_turn(&self, side: usize) -> bool {
        (self.items_field & (1 << (29 + side))) != 0
    }

    #[inline(always)]
    pub fn set_stalled_this_turn(&mut self, side: usize, on: bool) {
        let bit = 1u32 << (29 + side);
        if on {
            self.items_field |= bit;
        } else {
            self.items_field &= !bit;
        }
    }

    #[inline(always)]
    pub fn clear_stalled_this_turn(&mut self) {
        self.items_field &= !(0b11 << 29);
    }

    // ---- Helpers ----

    #[inline(always)]
    pub const fn active_mon(&self, side: usize) -> &MonDyn {
        &self.mons[side][self.active_idx(side)]
    }

    #[inline(always)]
    pub fn active_mon_mut(&mut self, side: usize) -> &mut MonDyn {
        let idx = self.active_idx(side);
        &mut self.mons[side][idx]
    }

    #[inline(always)]
    pub const fn alive_count(&self, side: usize) -> u8 {
        (self.mons[side][0].is_alive() as u8)
            + (self.mons[side][1].is_alive() as u8)
            + (self.mons[side][2].is_alive() as u8)
    }

    /// Turn-stripped canonical state for `L_TURN = 0` Castle transposition tables & cycle detection
    /// (zeroes `turn` bits `0..=9` of `turn_phase_win`; `step()` never reads `turn`).
    #[inline(always)]
    pub const fn canonical_without_turn(mut self) -> Self {
        self.turn_phase_win &= !0x3FF;
        self
    }

    /// Exhaustive 64-bit state hash (`K3`, zero `..` wildcards — adding a field fails compilation).
    #[inline]
    pub fn state_key(&self) -> u64 {
        self.hash_with_tpw(self.turn_phase_win)
    }

    /// Approximate key for search statistics. Keep fainted, full, Substitute
    /// and Belly Drum eligibility distinct even in very coarse HP buckets.
    /// Use `state_key` for proofs requiring exact damage or Substitute HP.
    #[inline]
    pub fn search_key(
        &self,
        max_hp: &[[u16; 3]; 2],
        max_hp_recip32: &[[u32; 3]; 2],
        hp_buckets: u16,
    ) -> u64 {
        // Max HP fits in nine bits. Finer resolutions cannot merge any HP values.
        if hp_buckets == 0 || hp_buckets >= 512 {
            return self.state_key();
        }
        let mut key = *self;
        for side in 0..2 {
            for slot in 0..3 {
                let mon = &mut key.mons[side][slot];
                let hp = mon.hp();
                let max = max_hp[side][slot].max(1);
                let scale = max_hp_recip32[side][slot] as u64 * hp_buckets as u64;
                let bucket = if hp >= max {
                    hp_buckets
                } else {
                    ((hp as u64 * scale) >> 32) as u16
                };
                // Split the intervals that cross an action-mask threshold.
                let band = (hp != 0) as u16 + (hp > max / 4) as u16 + (hp > max / 2) as u16;
                mon.set_hp(bucket + band);
            }
            let sub = self.sub_hp[side];
            if sub != 0 {
                let slot = self.active_idx(side);
                if hp_buckets < max_hp[side][slot] {
                    let scale = max_hp_recip32[side][slot] as u64 * hp_buckets as u64;
                    key.sub_hp[side] = ((sub as u64 * scale) >> 32).max(1) as u8;
                }
            }
        }
        key.state_key()
    }

    /// Exhaustive 64-bit turn-agnostic state hash for `L_TURN = 0` transposition tables.
    #[inline]
    pub fn canonical_key(&self) -> u64 {
        self.hash_with_tpw(self.turn_phase_win & !0x3FF)
    }

    #[inline(always)]
    fn hash_with_tpw(&self, tpw: u16) -> u64 {
        let Self {
            mons,
            boosts_tc,
            active_vol,
            side_ctrl,
            turn_phase_win: _,
            sub_hp,
            items_field,
        } = *self;

        let m0 = (mons[0][0].hp_status as u64)
            | ((u32::from_le_bytes(mons[0][0].pp) as u64) << 16)
            | ((mons[0][1].hp_status as u64) << 48);
        let m1 = (u32::from_le_bytes(mons[0][1].pp) as u64)
            | ((mons[0][2].hp_status as u64) << 32)
            | ((u16::from_le_bytes([mons[0][2].pp[0], mons[0][2].pp[1]]) as u64) << 48);
        let m2 = (u16::from_le_bytes([mons[0][2].pp[2], mons[0][2].pp[3]]) as u64)
            | ((mons[1][0].hp_status as u64) << 16)
            | ((u32::from_le_bytes(mons[1][0].pp) as u64) << 32);
        let m3 = (mons[1][1].hp_status as u64)
            | ((u32::from_le_bytes(mons[1][1].pp) as u64) << 16)
            | ((mons[1][2].hp_status as u64) << 48);
        let m4 = (u32::from_le_bytes(mons[1][2].pp) as u64)
            | ((boosts_tc[0] as u64) << 32);
        let m5 = (boosts_tc[1] as u64) | ((active_vol[0] as u64) << 32);
        let m6 = (active_vol[1] as u64)
            | ((side_ctrl[0] as u64) << 32)
            | ((side_ctrl[1] as u64) << 48);
        let m7 = (tpw as u64)
            | ((sub_hp[0] as u64) << 16)
            | ((sub_hp[1] as u64) << 24)
            | ((items_field as u64) << 32);

        // Mix both words of each pair before combining lanes. XORing a
        // raw control word into a truncated product let changes in unrelated
        // fields (e.g. active slot and Substitute HP) cancel deterministically.
        #[inline(always)]
        fn fold(x: u64, y: u64) -> u64 {
            let product = u128::from(x) * u128::from(y);
            // Keep both inputs even if either salted word is zero.
            let lo = product as u64 ^ x.rotate_left(19);
            let hi = (product >> 64) as u64 ^ y.rotate_left(37);
            lo.wrapping_add(hi)
        }
        let a = fold(m0 ^ 0x9E37_79B9_7F4A_7C15, m4 ^ 0xBF58_476D_1CE4_E5B9);
        let b = fold(m1 ^ 0x94D0_49BB_1331_11EB, m5 ^ 0xD6E8_FEB8_6659_FD93);
        let c = fold(m2 ^ 0xA24B_AED4_963E_E407, m6 ^ 0x9FB2_1C65_1E98_DF25);
        let d = fold(m3 ^ 0xD1B5_4A32_D192_ED03, m7 ^ 0xDB4F_0B91_75AE_2165);

        let mut h = a
            .wrapping_add(b.rotate_left(17))
            ^ c.rotate_left(31).wrapping_add(d.rotate_left(47));
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (h >> 31)
    }

    /// Lossless canonical 64-byte little-endian encoding (exhaustive destructuring, zero `unsafe`).
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let Self {
            mons,
            boosts_tc,
            active_vol,
            side_ctrl,
            turn_phase_win,
            sub_hp,
            items_field,
        } = *self;
        let mut out = [0u8; 64];
        let mut off = 0usize;
        for s in 0..2 {
            for sl in 0..3 {
                let MonDyn { hp_status, pp } = mons[s][sl];
                out[off..off + 2].copy_from_slice(&hp_status.to_le_bytes());
                out[off + 2..off + 6].copy_from_slice(&pp);
                off += 6;
            }
        }
        out[36..40].copy_from_slice(&boosts_tc[0].to_le_bytes());
        out[40..44].copy_from_slice(&boosts_tc[1].to_le_bytes());
        out[44..48].copy_from_slice(&active_vol[0].to_le_bytes());
        out[48..52].copy_from_slice(&active_vol[1].to_le_bytes());
        out[52..54].copy_from_slice(&side_ctrl[0].to_le_bytes());
        out[54..56].copy_from_slice(&side_ctrl[1].to_le_bytes());
        out[56..58].copy_from_slice(&turn_phase_win.to_le_bytes());
        out[58] = sub_hp[0];
        out[59] = sub_hp[1];
        out[60..64].copy_from_slice(&items_field.to_le_bytes());
        out
    }

    /// Decode canonical 64-byte little-endian representation.
    pub fn from_le_bytes(b: [u8; 64]) -> Self {
        let mut mons = [[MonDyn::default(); 3]; 2];
        let mut off = 0usize;
        for s in 0..2 {
            for sl in 0..3 {
                let hp_status = u16::from_le_bytes([b[off], b[off + 1]]);
                let pp = [b[off + 2], b[off + 3], b[off + 4], b[off + 5]];
                mons[s][sl] = MonDyn { hp_status, pp };
                off += 6;
            }
        }
        Self {
            mons,
            boosts_tc: [
                u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
                u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            ],
            active_vol: [
                u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
                u32::from_le_bytes([b[48], b[49], b[50], b[51]]),
            ],
            side_ctrl: [
                u16::from_le_bytes([b[52], b[53]]),
                u16::from_le_bytes([b[54], b[55]]),
            ],
            turn_phase_win: u16::from_le_bytes([b[56], b[57]]),
            sub_hp: [b[58], b[59]],
            items_field: u32::from_le_bytes([b[60], b[61], b[62], b[63]]),
        }
    }
}
