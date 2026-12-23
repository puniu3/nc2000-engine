//! Zero-cost observation hooks (`K3`): `NoopObs` is a ZST compiling to zero instructions
//! on the search hot path while enabling exact protocol/event recording when needed.

use crate::state::{Status, Winner};

/// Public reason a side could not execute its selected move (`|cant|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CantReason {
    Slp = 0,
    Par = 1,
    Frz = 2,
    Flinch = 3,
    Recharge = 4,
    Attract = 5,
}

/// Public source of indirect HP loss (`|-damage|...|[from] ...`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IndirectDmgSource {
    Spikes = 0,
    Brn = 1,
    Psn = 2,
    Tox = 3,
    LeechSeed = 4,
    Nightmare = 5,
    Curse = 6,
    Sandstorm = 7,
    Recoil = 8,
    Crash = 9,
    Substitute = 10,
    BellyDrum = 11,
    Confusion = 12,
    CurseGhost = 13,
    DestinyBond = 14,
}

/// Public source of HP restoration (`|-heal|...|[from] ...`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HealSource {
    Leftovers = 0,
    Item = 1,
    Rest = 2,
    Move = 3,
    LeechSeed = 4,
    Drain = 5,
    Present = 6,
}

/// Publicly observable volatile condition (`|-start|` / `|-end|` / `|-activate|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PubVol {
    Confusion = 0,
    Substitute = 1,
    Encore = 2,
    Curse = 3,
    LeechSeed = 4,
    Attract = 5,
    Foresight = 6,
    FocusEnergy = 7,
    Nightmare = 8,
    Mist = 9,
    Minimize = 10,
    Perish3 = 11,
    Perish2 = 12,
    Perish1 = 13,
    Perish0 = 14,
    Trapped = 15,
}

/// Publicly observable side condition (`|-sidestart|` / `|-sideend|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PubSideCond {
    Spikes = 0,
    Reflect = 1,
    LightScreen = 2,
    Safeguard = 3,
    Mist = 4,
}

pub trait ObsSink {
    #[inline(always)]
    fn on_switch(&mut self, _side: usize, _slot: usize) {}
    #[inline(always)]
    fn on_move(&mut self, _side: usize, _move_id: u8) {}
    #[inline(always)]
    fn on_damage(&mut self, _target_side: usize, _dmg: u16, _crit: bool) {}
    #[inline(always)]
    fn on_status(&mut self, _target_side: usize, _status: u8) {}
    #[inline(always)]
    fn on_item_trigger(&mut self, _side: usize, _item_id: u8) {}
    #[inline(always)]
    fn on_faint(&mut self, _side: usize, _slot: usize) {}

    // Extended canonical protocol hooks (zero-cost defaults for `NoopObs` and lightweight sinks).
    #[inline(always)]
    fn on_switch_ex(&mut self, side: usize, slot: usize, _is_drag: bool, _hp: u16, _status: u8) {
        self.on_switch(side, slot);
    }
    #[inline(always)]
    fn on_move_ex(&mut self, side: usize, move_id: u8, _from_sleeptalk: bool) {
        self.on_move(side, move_id);
    }
    #[inline(always)]
    fn on_cant(&mut self, _side: usize, _reason: CantReason) {}
    #[inline(always)]
    fn on_type_eff(&mut self, _target_side: usize, _type_mod: i8, _is_immune: bool) {}
    #[inline(always)]
    fn on_miss(&mut self, _att_side: usize) {}
    #[inline(always)]
    fn on_fail(&mut self, _att_side: usize) {}
    #[inline(always)]
    fn on_protect(&mut self, _def_side: usize) {}
    #[inline(always)]
    fn on_sub_hit(&mut self, _def_side: usize, _is_crit: bool, _broke: bool) {}
    #[inline(always)]
    fn on_direct_hit(&mut self, _target_side: usize, _new_hp: u16, _is_crit: bool) {}
    #[inline(always)]
    fn on_indirect_damage(
        &mut self,
        _target_side: usize,
        _new_hp: u16,
        _source: IndirectDmgSource,
    ) {
    }
    #[inline(always)]
    fn on_heal(&mut self, _side: usize, _new_hp: u16, _source: HealSource, _src_id: u8) {}
    #[inline(always)]
    fn on_sethp(&mut self, _side: usize, _new_hp: u16) {}
    #[inline(always)]
    fn on_status_rest(&mut self, target_side: usize) {
        self.on_status(target_side, Status::Slp as u8);
    }
    #[inline(always)]
    fn on_cure_status(&mut self, _side: usize, _old_status: u8) {}
    #[inline(always)]
    fn on_cure_team(&mut self, _side: usize) {}
    #[inline(always)]
    fn on_boost(&mut self, _side: usize, _stat: u8, _delta: i8) {}
    #[inline(always)]
    fn on_set_boost(&mut self, _side: usize, _stat: u8, _val: i8) {}
    #[inline(always)]
    fn on_copy_boost(&mut self, _dst: usize, _src: usize) {}
    #[inline(always)]
    fn on_clear_all_boost(&mut self) {}
    #[inline(always)]
    fn on_start_vol(&mut self, _side: usize, _vol: PubVol) {}
    #[inline(always)]
    fn on_end_vol(&mut self, _side: usize, _vol: PubVol) {}
    #[inline(always)]
    fn on_side_cond(&mut self, _side: usize, _cond: PubSideCond, _active: bool) {}
    #[inline(always)]
    fn on_weather(&mut self, _weather: u8) {}
    #[inline(always)]
    fn on_single_move(&mut self, _side: usize, _is_dbond: bool) {}
    #[inline(always)]
    fn on_single_turn(&mut self, _side: usize, _is_protect: bool) {}
    #[inline(always)]
    fn on_end_item(&mut self, side: usize, item_id: u8) {
        self.on_item_trigger(side, item_id);
    }
    #[inline(always)]
    fn on_activate_item(&mut self, side: usize, item_id: u8) {
        self.on_item_trigger(side, item_id);
    }
    #[inline(always)]
    fn on_thief(&mut self, _thief_side: usize, _victim_side: usize, _item_id: u8) {}
    #[inline(always)]
    fn on_spite(&mut self, _target_side: usize, _move_id: u8, _cut: u8) {}
    #[inline(always)]
    fn on_upkeep(&mut self) {}
    #[inline(always)]
    fn on_turn(&mut self, _turn: u16) {}
    #[inline(always)]
    fn on_winner(&mut self, _winner: Winner) {}
}

/// Zero-sized no-op observer for search rollouts & benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopObs;

impl ObsSink for NoopObs {}
