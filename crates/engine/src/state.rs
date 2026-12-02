//! Battle state — a flat, cheaply clonable object graph (no Rc, no back
//! references). Cloning a `Battle` is a plain deep copy suitable for search.
//!
//! Layout mirrors what PS mutates (sim/pokemon.ts, side.ts, field.ts) but only
//! the parts reachable in gen2stadium2 NC2000: singles, 6 registered / 3
//! picked, no abilities, no mega/z/dynamax/tera.
//!
//! Pokemon identity: `PokeId { side, slot }` where `slot` indexes the side's
//! `roster` (construction order, never reordered). PS's mutable
//! `side.pokemon` array is mirrored by `Side::party` (display order); PS's
//! `pokemon.position` is kept in sync exactly like PS does.

use crate::dex::{
    Accuracy, Category, CondId, FixedDamage, HitEffect, ItemId, MoveId, Multihit, SparseBoosts,
    SpeciesId, TypeId, TypeList,
};
use crate::prng::BattleRng;
use std::collections::BTreeMap;

macro_rules! clone_reusing_fields {
    ($name:ident { $($field:ident),* $(,)? }) => {
        impl Clone for $name {
            #[inline]
            fn clone(&self) -> Self {
                let Self { $($field),* } = self;
                Self { $($field: $field.clone()),* }
            }

            #[inline]
            fn clone_from(&mut self, source: &Self) {
                let Self { $($field),* } = source;
                $(self.$field.clone_from($field);)*
            }
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PokeId {
    pub side: u8,
    pub slot: u8,
}

/// Sentinel action speed when Quick Claw activates (`gen2stadium2` `getActionSpeed`).
pub const QUICK_CLAW_ACTION_SPEED: i32 = 65_535;

/// Indices into [`Boosts`] (`[atk, def, spa, spd, spe, acc, eva]`).
pub mod stat_idx {
    pub const ATK: usize = 0;
    pub const DEF: usize = 1;
    pub const SPA: usize = 2;
    pub const SPD: usize = 3;
    pub const SPE: usize = 4;
    pub const ACC: usize = 5;
    pub const EVA: usize = 6;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Status {
    None,
    Brn,
    Par,
    Slp,
    Frz,
    Psn,
    Tox,
    /// PS sets `status = 'fnt'` on fainted actives at forced-switch time.
    Fnt,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::None => "",
            Status::Brn => "brn",
            Status::Par => "par",
            Status::Slp => "slp",
            Status::Frz => "frz",
            Status::Psn => "psn",
            Status::Tox => "tox",
            Status::Fnt => "fnt",
        }
    }

    pub fn from_str(s: &str) -> Status {
        match s {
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
}

/// Scalar value inside an effect-state bag (PS `EffectState` holds arbitrary
/// scalars; these are exactly what the fixture essence serializes). String
/// values are stored as interned ids and rendered back at essence time
/// (`MoveK` → move key, `CondK` → condition key, `Slot` → "p1a").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Int(i64),
    Float(f64),
    Bool(bool),
    MoveK(MoveId),
    CondK(CondId),
    Slot(u8, u8),
}

// Manual Hash (f64 payload hashed as bits); used by `Battle::state_key`.
impl std::hash::Hash for Scalar {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match self {
            Scalar::Int(v) => (0u8, v).hash(h),
            Scalar::Float(v) => (1u8, v.to_bits()).hash(h),
            Scalar::Bool(b) => (2u8, b).hash(h),
            Scalar::MoveK(m) => (3u8, m).hash(h),
            Scalar::CondK(c) => (4u8, c).hash(h),
            Scalar::Slot(a, b) => (5u8, a, b).hash(h),
        }
    }
}

impl Scalar {
    pub fn as_int(&self) -> i64 {
        match self {
            Scalar::Int(v) => *v,
            Scalar::Float(v) => *v as i64,
            Scalar::Bool(b) => *b as i64,
            _ => 0,
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Scalar::Int(v) => *v as f64,
            Scalar::Float(v) => *v,
            Scalar::Bool(b) => *b as i64 as f64,
            _ => 0.0,
        }
    }

    pub fn as_move(&self) -> Option<MoveId> {
        match self {
            Scalar::MoveK(m) => Some(*m),
            _ => None,
        }
    }
}

/// The identity an `EffectState` belongs to (PS stores the effect's string
/// id; we store the interned handle and render the string at essence time).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EffId {
    #[default]
    None,
    Cond(CondId),
    Item(ItemId),
    Format,
}

impl EffId {
    pub fn is_empty(self) -> bool {
        self == EffId::None
    }

    pub fn cond(self) -> Option<CondId> {
        match self {
            EffId::Cond(c) => Some(c),
            _ => None,
        }
    }
}

/// Keys of scalar data PS effects store on their state (fixed universe for
/// this format; `as_str` must render the exact PS key for the essence).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DK {
    BoundDivisor,
    ContactHitCount,
    Counter,
    EndingTurn,
    HitCount,
    Hp,
    Layers,
    LinkedStatus,
    Move,
    Multiplier,
    StartTime,
    TargetLoc,
    TargetSlot,
    Time,
    TotalDamage,
}

impl DK {
    pub fn as_str(self) -> &'static str {
        match self {
            DK::BoundDivisor => "boundDivisor",
            DK::ContactHitCount => "contactHitCount",
            DK::Counter => "counter",
            DK::EndingTurn => "endingTurn",
            DK::HitCount => "hitCount",
            DK::Hp => "hp",
            DK::Layers => "layers",
            DK::LinkedStatus => "linkedStatus",
            DK::Move => "move",
            DK::Multiplier => "multiplier",
            DK::StartTime => "startTime",
            DK::TargetLoc => "targetLoc",
            DK::TargetSlot => "targetSlot",
            DK::Time => "time",
            DK::TotalDamage => "totalDamage",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(u8)]
enum ScalarTag {
    #[default]
    Int,
    Float,
    Bool,
    Move,
    Cond,
    Slot,
}

#[derive(Clone, Copy, Debug, Default)]
struct PackedScalar {
    bits: [u8; 4],
    tag: ScalarTag,
}

impl std::hash::Hash for PackedScalar {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let bits = u32::from_le_bytes(self.bits);
        match self.tag {
            ScalarTag::Int => (0u8, bits as i32 as i64).hash(h),
            ScalarTag::Float => (1u8, (f32::from_bits(bits) as f64).to_bits()).hash(h),
            ScalarTag::Bool => (2u8, bits != 0).hash(h),
            ScalarTag::Move => (3u8, bits as u16).hash(h),
            ScalarTag::Cond => (4u8, bits as u16).hash(h),
            ScalarTag::Slot => (5u8, bits as u8, (bits >> 8) as u8).hash(h),
        }
    }
}

impl PackedScalar {
    fn new(value: Scalar) -> Self {
        let (tag, bits) = match value {
            Scalar::Int(v) => (ScalarTag::Int, v as i32 as u32),
            Scalar::Float(v) => (ScalarTag::Float, (v as f32).to_bits()),
            Scalar::Bool(v) => (ScalarTag::Bool, v as u32),
            Scalar::MoveK(v) => (ScalarTag::Move, v.0 as u32),
            Scalar::CondK(v) => (ScalarTag::Cond, v.0 as u32),
            Scalar::Slot(a, b) => (ScalarTag::Slot, (a as u32) | ((b as u32) << 8)),
        };
        Self { bits: bits.to_le_bytes(), tag }
    }

    fn value(self) -> Scalar {
        let bits = u32::from_le_bytes(self.bits);
        match self.tag {
            ScalarTag::Int => Scalar::Int(bits as i32 as i64),
            ScalarTag::Float => Scalar::Float(f32::from_bits(bits) as f64),
            ScalarTag::Bool => Scalar::Bool(bits != 0),
            ScalarTag::Move => Scalar::MoveK(crate::dex::MoveId(bits as u16)),
            ScalarTag::Cond => Scalar::CondK(crate::dex::CondId(bits as u16)),
            ScalarTag::Slot => Scalar::Slot(bits as u8, (bits >> 8) as u8),
        }
    }
}

/// What PS stores in `EffectState`: scalar keys (serialized into the fixture
/// essence) plus non-scalar references (dropped from the essence but needed
/// at runtime: source Pokemon, sourceEffect).
/// Fixed-capacity scalar bag (Copy — the whole EffectState memcpy-clones).
/// Capacity 4 covers every condition in this format (rollout: hitCount +
/// contactHitCount + multiplier is the widest); overflow asserts loudly.
#[derive(Clone, Copy)]
pub struct DataBag {
    values: [PackedScalar; 4],
    keys: [DK; 4],
    n: u8,
}

impl Default for DataBag {
    fn default() -> Self {
        Self { values: [PackedScalar::default(); 4], keys: [DK::BoundDivisor; 4], n: 0 }
    }
}

impl PartialEq for DataBag {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl std::fmt::Debug for DataBag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let entries: [_; 4] = std::array::from_fn(|i| self.entry(i));
        f.debug_struct("DataBag").field("entries", &entries).field("n", &self.n).finish()
    }
}

impl std::hash::Hash for DataBag {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        4usize.hash(h);
        match self.n {
            0 => {
                None::<()>.hash(h);
                None::<()>.hash(h);
                None::<()>.hash(h);
                None::<()>.hash(h);
                0u8.hash(h);
            }
            1 => {
                Some(()).hash(h);
                self.keys[0].hash(h);
                self.values[0].hash(h);
                None::<()>.hash(h);
                None::<()>.hash(h);
                None::<()>.hash(h);
                1u8.hash(h);
            }
            2 => {
                Some(()).hash(h);
                self.keys[0].hash(h);
                self.values[0].hash(h);
                Some(()).hash(h);
                self.keys[1].hash(h);
                self.values[1].hash(h);
                None::<()>.hash(h);
                None::<()>.hash(h);
                2u8.hash(h);
            }
            _ => {
                for i in 0..self.n as usize {
                    Some(()).hash(h);
                    self.keys[i].hash(h);
                    self.values[i].hash(h);
                }
                for _ in self.n as usize..self.values.len() {
                    None::<()>.hash(h);
                }
                self.n.hash(h);
            }
        }
    }
}

impl DataBag {
    fn entry(&self, index: usize) -> Option<(DK, Scalar)> {
        (index < self.n as usize).then(|| (self.keys[index], self.values[index].value()))
    }

    pub fn iter(&self) -> impl Iterator<Item = (DK, Scalar)> + '_ {
        (0..self.n as usize).map(|i| (self.keys[i], self.values[i].value()))
    }

    pub fn push(&mut self, key: DK, value: Scalar) {
        let index = self.n as usize;
        assert!(index < self.values.len(), "DataBag overflow at {key:?}");
        self.keys[index] = key;
        self.values[index] = PackedScalar::new(value);
        self.n += 1;
    }

    pub fn retain(&mut self, mut keep: impl FnMut(DK) -> bool) {
        let mut n = 0;
        for i in 0..self.n as usize {
            if keep(self.keys[i]) {
                self.keys[n] = self.keys[i];
                self.values[n] = self.values[i];
                n += 1;
            }
        }
        self.n = n as u8;
    }
}

/// Fixed-capacity linked-pokemon list (singles: one link; capacity 2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Hash)]
pub struct LinkedPokes {
    p: [Option<PokeId>; 2],
    n: u8,
}

impl LinkedPokes {
    pub fn one(id: PokeId) -> LinkedPokes {
        LinkedPokes {
            p: [Some(id), None],
            n: 1,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn push(&mut self, id: PokeId) {
        assert!((self.n as usize) < self.p.len(), "LinkedPokes overflow");
        self.p[self.n as usize] = Some(id);
        self.n += 1;
    }

    pub fn iter(&self) -> impl Iterator<Item = PokeId> + '_ {
        self.p[..self.n as usize].iter().map(|e| e.unwrap())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut PokeId> {
        self.p[..self.n as usize]
            .iter_mut()
            .map(|e| e.as_mut().unwrap())
    }

    pub fn retain(&mut self, mut keep: impl FnMut(PokeId) -> bool) {
        let mut out: [Option<PokeId>; 2] = [None, None];
        let mut m = 0u8;
        for e in self.p[..self.n as usize].iter().flatten() {
            if keep(*e) {
                out[m as usize] = Some(*e);
                m += 1;
            }
        }
        self.p = out;
        self.n = m;
    }

    pub fn clear(&mut self) {
        *self = LinkedPokes::default();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectState {
    pub id: EffId,
    /// Volatiles carry `name` (addVolatile sets the condition's display name)
    /// — rendered from `id` at essence time when set.
    pub has_name: bool,
    pub duration: Option<i32>,
    /// `sourceSlot` — (side, position), rendered "p1a" in essence.
    pub source_slot: Option<(u8, u8)>,
    /// `source` — a Pokemon reference, not in essence.
    pub source: Option<PokeId>,
    /// `sourceEffect` — an Effect reference, not in essence.
    pub source_effect: Option<crate::battle::EffectHandle>,
    /// `linkedPokemon` — Pokemon references, not in essence (trapped/trapper).
    pub linked_pokemon: LinkedPokes,
    /// The paired condition id for linked volatiles. On the *target* side PS
    /// stores the string form (also mirrored into `data` for essence); on the
    /// *source* side it stores the Condition object (essence-invisible).
    pub linked_status: Option<CondId>,
    /// bide `lastDamageSource` (object in PS — essence-invisible).
    pub last_damage_source: Option<PokeId>,
    /// leppaberry `moveSlot` (object reference in PS): move slot index (`0..=3`).
    pub slot_ref: Option<u8>,
    /// futuremove `moveData.damage` (nested object — essence-invisible).
    pub future_damage: Option<i16>,
    /// Everything else scalar: time, startTime, counter, boundDivisor, move...
    /// Insertion-ordered like a JS object (affects nothing in essence compare,
    /// which is key-based, but keep order for faithful iteration anyway).
    pub data: DataBag,
    /// PS initEffectState effectOrder (handler ordering for SwitchIn events).
    pub effect_order: u32,
}

// Manual Hash (future_damage is hashed as f64 bits for state_key parity); used by `Battle::state_key`.
impl std::hash::Hash for EffectState {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.id.hash(h);
        if self.is_empty_payload() {
            self.hash_payload(h);
            return;
        }
        self.hash_payload(h);
    }
}

impl EffectState {
    #[inline(always)]
    pub(crate) fn is_empty_payload(&self) -> bool {
        !self.has_name
            && self.duration.is_none()
            && self.source_slot.is_none()
            && self.source.is_none()
            && self.source_effect.is_none()
            && self.linked_pokemon.p[0].is_none()
            && self.linked_pokemon.p[1].is_none()
            && self.linked_pokemon.n == 0
            && self.linked_status.is_none()
            && self.last_damage_source.is_none()
            && self.slot_ref.is_none()
            && self.future_damage.is_none()
            && self.data.n == 0
    }

    #[inline(always)]
    fn hash_payload<H: std::hash::Hasher>(&self, h: &mut H) {
        use std::hash::Hash;
        self.has_name.hash(h);
        self.duration.hash(h);
        self.source_slot.hash(h);
        self.source.hash(h);
        self.source_effect.hash(h);
        self.linked_pokemon.hash(h);
        self.linked_status.hash(h);
        self.last_damage_source.hash(h);
        self.slot_ref.map(usize::from).hash(h);
        self.future_damage.map(|d| (d as f64).to_bits()).hash(h);
        self.data.hash(h);
        self.effect_order.hash(h);
    }

    #[inline(always)]
    pub(crate) fn hash_empty_payload<H: std::hash::Hasher>(effect_order: u32, h: &mut H) {
        use std::hash::Hash;
        false.hash(h);
        None::<i32>.hash(h);
        None::<(u8, u8)>.hash(h);
        None::<PokeId>.hash(h);
        None::<crate::battle::EffectHandle>.hash(h);
        LinkedPokes { p: [None, None], n: 0 }.hash(h);
        None::<CondId>.hash(h);
        None::<PokeId>.hash(h);
        None::<usize>.hash(h);
        None::<u64>.hash(h);
        4usize.hash(h);
        None::<()>.hash(h);
        None::<()>.hash(h);
        None::<()>.hash(h);
        None::<()>.hash(h);
        0u8.hash(h);
        effect_order.hash(h);
    }

    #[inline(always)]
    pub(crate) fn hash_state<H: crate::fxhash::StateHasher>(&self, h: &mut H) {
        use std::hash::Hash;
        self.id.hash(h);
        if self.is_empty_payload() {
            let eo = self.effect_order;
            h.hash_batch::<24>(|b| Self::hash_empty_payload(eo, b), |h| Self::hash_empty_payload(eo, h));
            return;
        }
        self.hash_payload(h);
    }

    pub fn get(&self, key: DK) -> Option<Scalar> {
        self.data.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
    }

    pub fn get_int(&self, key: DK) -> i64 {
        self.get(key).map(|v| v.as_int()).unwrap_or(0)
    }

    pub fn set(&mut self, key: DK, value: Scalar) {
        for i in 0..self.data.n as usize {
            if self.data.keys[i] == key {
                self.data.values[i] = PackedScalar::new(value);
                return;
            }
        }
        self.data.push(key, value);
    }

    pub fn set_int(&mut self, key: DK, value: i64) {
        self.set(key, Scalar::Int(value));
    }

    /// The stored move id under `DK::Move` (lockedmove/encore/futuremove).
    pub fn get_move(&self) -> Option<MoveId> {
        self.get(DK::Move).and_then(|v| v.as_move())
    }

    pub fn remove(&mut self, key: DK) {
        self.data.retain(|k| k != key);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct MoveSlot {
    pub id: MoveId,
    pub pp: i32,
    pub maxpp: i32,
    pub disabled: bool,
    pub used: bool,
    /// PS shares MoveSlot OBJECTS between `moveSlots` and `baseMoveSlots`
    /// (`moveSlots = baseMoveSlots.slice()`), so pp/disabled/used mutations
    /// persist through clearVolatile. `shared` marks slots that mirror writes
    /// into `base_move_slots` (false only for transform/mimic slots — M2).
    pub shared: bool,
}

/// Inline move-slot list (gen 2: at most 4 moves) — Copy, so cloning a
/// pokemon never touches the heap for moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct MoveSlots {
    slots: [MoveSlot; 4],
    n: u8,
}

impl MoveSlots {
    #[inline(always)]
    pub(crate) fn hash_state<H: crate::fxhash::StateHasher>(&self, h: &mut H) {
        use std::hash::Hash;
        h.hash_batch::<32>(|b| self.hash(b), |h| self.hash(h));
    }

    pub fn len(&self) -> usize {
        self.n as usize
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn push(&mut self, slot: MoveSlot) {
        assert!(self.n < 4, "more than 4 move slots");
        self.slots[self.n as usize] = slot;
        self.n += 1;
    }

    pub fn iter(&self) -> std::slice::Iter<'_, MoveSlot> {
        self.slots[..self.n as usize].iter()
    }

    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, MoveSlot> {
        self.slots[..self.n as usize].iter_mut()
    }
}

impl std::ops::Index<usize> for MoveSlots {
    type Output = MoveSlot;
    fn index(&self, i: usize) -> &MoveSlot {
        &self.slots[..self.n as usize][i]
    }
}

impl std::ops::IndexMut<usize> for MoveSlots {
    fn index_mut(&mut self, i: usize) -> &mut MoveSlot {
        &mut self.slots[..self.n as usize][i]
    }
}

impl IntoIterator for MoveSlots {
    type Item = MoveSlot;
    type IntoIter = std::iter::Take<std::array::IntoIter<MoveSlot, 4>>;
    fn into_iter(self) -> Self::IntoIter {
        self.slots.into_iter().take(self.n as usize)
    }
}

impl<'a> IntoIterator for &'a MoveSlots {
    type Item = &'a MoveSlot;
    type IntoIter = std::slice::Iter<'a, MoveSlot>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut MoveSlots {
    type Item = &'a mut MoveSlot;
    type IntoIter = std::slice::IterMut<'a, MoveSlot>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// Inline pokemon nickname (PS truncates to 20 chars at construction).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PokeName {
    buf: [u8; 24],
    len: u8,
}

pub(crate) fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

impl PokeName {
    pub fn new(name: &str) -> PokeName {
        let sliced = truncate_utf8_bytes(name, 24);
        let bytes = sliced.as_bytes();
        let mut buf = [0u8; 24];
        buf[..bytes.len()].copy_from_slice(bytes);
        PokeName {
            buf,
            len: bytes.len() as u8,
        }
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).unwrap()
    }
}

impl std::fmt::Display for PokeName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Debug for PokeName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

/// PS gender: "M" / "F" / "" (genderless).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gender {
    M,
    F,
    N,
}

impl Gender {
    pub fn as_str(self) -> &'static str {
        match self {
            Gender::M => "M",
            Gender::F => "F",
            Gender::N => "",
        }
    }
}

/// Boost table indices: atk, def, spa, spd, spe, accuracy, evasion.
pub type Boosts = [i8; 7];

/// PS `pokemon.switchFlag`: false | true | move id (selfSwitch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwitchFlag {
    No,
    Yes,
    Move(MoveId),
}

impl SwitchFlag {
    pub fn is_set(&self) -> bool {
        !matches!(self, SwitchFlag::No)
    }
}

/// PS `moveThisTurnResult`: undefined | null | false | true.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MoveResult {
    #[default]
    Undef,
    Null,
    False,
    True,
}

/// Entry in `pokemon.attackedBy` (Counter/Mirror Coat bookkeeping).
#[derive(Clone, Copy, Debug)]
pub struct Attacker {
    pub source: PokeId,
    pub damage: i16,
    pub move_id: MoveId,
    pub this_turn: bool,
    /// PS damageValue: number | false | undefined.
    pub damage_value: Option<i16>,
}

impl std::hash::Hash for Attacker {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.source.hash(h);
        (self.damage as i64).hash(h);
        self.move_id.hash(h);
        self.this_turn.hash(h);
        self.damage_value.map(i64::from).hash(h);
    }
}

#[derive(Debug)]
pub struct Pokemon {
    // ----- set-derived, fixed for the battle
    pub species: SpeciesId,
    pub base_species: SpeciesId,
    pub name: PokeName,
    pub level: u8,
    pub gender: Gender,
    pub happiness: u8,
    pub set_ivs: [i32; 6],
    pub set_evs: [i32; 6],
    pub base_move_slots: MoveSlots,
    /// Gen 2 hidden power (from DVs).
    pub hp_type: TypeId,
    pub hp_power: i32,
    pub base_hp_type: TypeId,
    pub base_hp_power: i32,
    /// Stats before transform (transform copies stored stats).
    pub base_stored_stats: [i32; 5],

    // ----- computed stats
    /// Stored stats (atk, def, spa, spd, spe) after level/DV/stat-exp math.
    pub stored_stats: [i32; 5],
    pub base_maxhp: i32,
    pub maxhp: i32,

    // ----- mutable battle state
    pub hp: i32,
    pub status: Status,
    pub status_state: EffectState,
    pub boosts: Boosts,
    pub move_slots: MoveSlots,
    pub item: Option<ItemId>,
    pub last_item: Option<ItemId>,
    pub item_state: EffectState,
    pub types: TypeList,
    /// Insertion-ordered (PS object key order drives handler collection).
    /// Heap-backed: an inline pair costs ~400B per Pokemon copy (measured
    /// slower than the one allocation when volatiles exist).
    pub volatiles: Vec<(CondId, EffectState)>,
    /// Union of status/volatile/item callback masks (slot conditions
    /// excluded) — collection fast path. Maintained by refresh_poke_mask at
    /// every status/volatile/item mutation; debug builds assert freshness.
    pub handler_mask: crate::dex::CbMask,
    pub transformed: bool,
    pub fainted: bool,
    pub faint_queued: bool,

    pub is_active: bool,
    pub is_started: bool,
    pub position: u8,
    pub active_turns: i32,
    pub active_move_actions: i32,
    pub newly_switched: bool,
    pub being_called_back: bool,
    pub dragged_in: Option<u16>,
    pub previously_switched_in: i32,

    pub switch_flag: SwitchFlag,
    pub force_switch_flag: bool,
    pub skip_before_switch_out: bool,

    pub trapped: bool,
    pub maybe_trapped: bool,

    pub last_move: Option<MoveId>,
    pub last_move_encore: Option<MoveId>,
    pub last_move_used: Option<MoveId>,
    pub last_move_target_loc: Option<i8>,
    pub move_this_turn: Option<MoveId>,
    pub move_this_turn_result: MoveResult,
    pub move_last_turn_result: MoveResult,
    pub hurt_this_turn: Option<i32>,
    pub stats_raised_this_turn: bool,
    pub stats_lowered_this_turn: bool,
    pub used_item_this_turn: bool,
    pub last_damage: i64,
    pub attacked_by: smallvec::SmallVec<[Attacker; 2]>,
    pub times_attacked: i32,

    pub speed: i32,
}

clone_reusing_fields!(Pokemon {
    species, base_species, name, level, gender, happiness,
    set_ivs, set_evs, base_move_slots, hp_type, hp_power, base_hp_type,
    base_hp_power, base_stored_stats, stored_stats, base_maxhp, maxhp, hp,
    status, status_state, boosts, move_slots, item, last_item,
    item_state, types, volatiles, handler_mask, transformed, fainted,
    faint_queued, is_active, is_started, position, active_turns, active_move_actions,
    newly_switched, being_called_back, dragged_in, previously_switched_in, switch_flag, force_switch_flag,
    skip_before_switch_out, trapped, maybe_trapped, last_move, last_move_encore, last_move_used,
    last_move_target_loc, move_this_turn, move_this_turn_result, move_last_turn_result, hurt_this_turn, stats_raised_this_turn,
    stats_lowered_this_turn, used_item_this_turn, last_damage, attacked_by, times_attacked, speed,
});

impl std::hash::Hash for Pokemon {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.hash_with(h, None);
    }
}

impl Pokemon {
    /// State-key hashing walk. With `hp_buckets: Some(b)`, HP and pure
    /// roll-magnitude bookkeeping are quantized so that chance outcomes
    /// differing only in damage-roll detail share a search node (search-tree
    /// abstraction); `None` hashes them exactly. Destructuring is total on
    /// purpose: adding a `Pokemon` field breaks this fn until it is placed.
    pub fn hash_with<H: std::hash::Hasher>(&self, h: &mut H, hp_buckets: Option<i64>) {
        self.hash_with_options(h, hp_buckets, false);
    }

    /// Solver-key variant. `omit_damage_bookkeeping` may only be enabled
    /// after proving that no reachable move can observe `attacked_by`
    /// (currently Counter/Mirror Coat). The other omitted fields are written
    /// by the engine but never read by future battle behavior.
    pub(crate) fn hash_with_options<H: std::hash::Hasher>(
        &self,
        h: &mut H,
        hp_buckets: Option<i64>,
        omit_damage_bookkeeping: bool,
    ) {
        use std::hash::Hash;
        let Pokemon {
            species,
            base_species,
            name,
            level,
            gender,
            happiness,
            set_ivs,
            set_evs,
            base_move_slots,
            hp_type,
            hp_power,
            base_hp_type,
            base_hp_power,
            base_stored_stats,
            stored_stats,
            base_maxhp,
            maxhp,
            hp,
            status,
            status_state,
            boosts,
            move_slots,
            item,
            last_item,
            item_state,
            types,
            volatiles,
            handler_mask,
            transformed,
            fainted,
            faint_queued,
            is_active,
            is_started,
            position,
            active_turns,
            active_move_actions,
            newly_switched,
            being_called_back,
            dragged_in,
            previously_switched_in,
            switch_flag,
            force_switch_flag,
            skip_before_switch_out,
            trapped,
            maybe_trapped,
            last_move,
            last_move_encore,
            last_move_used,
            last_move_target_loc,
            move_this_turn,
            move_this_turn_result,
            move_last_turn_result,
            hurt_this_turn,
            stats_raised_this_turn,
            stats_lowered_this_turn,
            used_item_this_turn,
            last_damage,
            attacked_by,
            times_attacked,
            speed,
        } = self;
        (species, base_species, name, level, gender, happiness).hash(h);
        (set_ivs, set_evs, base_move_slots).hash(h);
        (hp_type, hp_power, base_hp_type, base_hp_power).hash(h);
        (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(h);
        match (hp_buckets, omit_damage_bookkeeping) {
            (None, false) => {
                hp.hash(h);
                hurt_this_turn.hash(h);
                last_damage.hash(h);
                attacked_by.as_slice().hash(h);
            }
            (Some(b), false) => {
                ((*hp as i64) * b / (*maxhp).max(1) as i64).hash(h);
                hurt_this_turn.map(|v| v as i64 / 16).hash(h);
                (last_damage / 16).hash(h);
                for a in attacked_by.iter() {
                    (a.source, a.move_id, a.this_turn).hash(h);
                    (a.damage as i64 / 16).hash(h);
                    a.damage_value.map(|v| v as i64 / 16).hash(h);
                }
            }
            (None, true) => hp.hash(h),
            (Some(b), true) => ((*hp as i64) * b / (*maxhp).max(1) as i64).hash(h),
        }
        (status, status_state, boosts, move_slots).hash(h);
        (item, last_item, item_state, types).hash(h);
        (volatiles, handler_mask).hash(h);
        (transformed, fainted, faint_queued).hash(h);
        (
            is_active,
            is_started,
            position,
            active_turns,
            active_move_actions,
        )
            .hash(h);
        (
            newly_switched,
            being_called_back,
            dragged_in,
            previously_switched_in,
        )
            .hash(h);
        (switch_flag, force_switch_flag, skip_before_switch_out).hash(h);
        (trapped, maybe_trapped).hash(h);
        (
            last_move,
            last_move_encore,
            last_move_used,
            last_move_target_loc,
        )
            .hash(h);
        (move_this_turn, move_this_turn_result, move_last_turn_result).hash(h);
        (
            stats_raised_this_turn,
            stats_lowered_this_turn,
            used_item_this_turn,
        )
            .hash(h);
        if !omit_damage_bookkeeping {
            times_attacked.hash(h);
        }
        speed.hash(h);
    }

    #[inline(always)]
    pub(crate) fn hash_static_prefix_a<H: crate::fxhash::StateHasher>(&self, h: &mut H) {
        use std::hash::Hash;
        let (species, base_species, name, level, gender, happiness, set_ivs, set_evs) = (
            &self.species,
            &self.base_species,
            &self.name,
            &self.level,
            &self.gender,
            &self.happiness,
            &self.set_ivs,
            &self.set_evs,
        );
        h.hash_batch::<32>(
            |b| {
                (species, base_species, name, level, gender, happiness).hash(b);
                (set_ivs, set_evs).hash(b);
            },
            |h| {
                (species, base_species, name, level, gender, happiness).hash(h);
                (set_ivs, set_evs).hash(h);
            },
        );
    }

    #[inline(always)]
    pub(crate) fn hash_static_prefix_b<H: crate::fxhash::StateHasher>(&self, h: &mut H) {
        use std::hash::Hash;
        let (
            hp_type,
            hp_power,
            base_hp_type,
            base_hp_power,
            base_stored_stats,
            stored_stats,
            base_maxhp,
            maxhp,
        ) = (
            &self.hp_type,
            &self.hp_power,
            &self.base_hp_type,
            &self.base_hp_power,
            &self.base_stored_stats,
            &self.stored_stats,
            &self.base_maxhp,
            &self.maxhp,
        );
        h.hash_batch::<24>(
            |b| {
                (hp_type, hp_power, base_hp_type, base_hp_power).hash(b);
                (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(b);
            },
            |h| {
                (hp_type, hp_power, base_hp_type, base_hp_power).hash(h);
                (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(h);
            },
        );
    }

    #[inline(always)]
    pub(crate) fn hash_static_prefix_full<H: crate::fxhash::StateHasher>(&self, h: &mut H) {
        use std::hash::Hash;
        let (
            species,
            base_species,
            name,
            level,
            gender,
            happiness,
            set_ivs,
            set_evs,
            base_move_slots,
            hp_type,
            hp_power,
            base_hp_type,
            base_hp_power,
            base_stored_stats,
            stored_stats,
            base_maxhp,
            maxhp,
        ) = (
            &self.species,
            &self.base_species,
            &self.name,
            &self.level,
            &self.gender,
            &self.happiness,
            &self.set_ivs,
            &self.set_evs,
            &self.base_move_slots,
            &self.hp_type,
            &self.hp_power,
            &self.base_hp_type,
            &self.base_hp_power,
            &self.base_stored_stats,
            &self.stored_stats,
            &self.base_maxhp,
            &self.maxhp,
        );
        h.hash_batch::<64>(
            |b| {
                (species, base_species, name, level, gender, happiness).hash(b);
                (set_ivs, set_evs, base_move_slots).hash(b);
                (hp_type, hp_power, base_hp_type, base_hp_power).hash(b);
                (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(b);
            },
            |h| {
                (species, base_species, name, level, gender, happiness).hash(h);
                (set_ivs, set_evs, base_move_slots).hash(h);
                (hp_type, hp_power, base_hp_type, base_hp_power).hash(h);
                (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(h);
            },
        );
    }

    #[inline]
    pub(crate) fn hash_state_with_options<H: crate::fxhash::StateHasher>(
        &self,
        h: &mut H,
        hp_buckets: Option<i64>,
        omit_damage_bookkeeping: bool,
    ) {
        self.hash_state_impl::<H, true>(h, hp_buckets, omit_damage_bookkeeping);
    }

    #[inline(never)]
    pub(crate) fn hash_dynamic_body<H: crate::fxhash::StateHasher>(
        &self,
        h: &mut H,
        hp_buckets: Option<i64>,
        omit_damage_bookkeeping: bool,
    ) {
        self.hash_state_impl::<H, false>(h, hp_buckets, omit_damage_bookkeeping);
    }

    #[inline(always)]
    fn hash_state_impl<H: crate::fxhash::StateHasher, const INCLUDE_STATIC_PREFIX: bool>(
        &self,
        h: &mut H,
        hp_buckets: Option<i64>,
        omit_damage_bookkeeping: bool,
    ) {
        use std::hash::Hash;
        let Pokemon {
            species,
            base_species,
            name,
            level,
            gender,
            happiness,
            set_ivs,
            set_evs,
            base_move_slots,
            hp_type,
            hp_power,
            base_hp_type,
            base_hp_power,
            base_stored_stats,
            stored_stats,
            base_maxhp,
            maxhp,
            hp,
            status,
            status_state,
            boosts,
            move_slots,
            item,
            last_item,
            item_state,
            types,
            volatiles,
            handler_mask,
            transformed,
            fainted,
            faint_queued,
            is_active,
            is_started,
            position,
            active_turns,
            active_move_actions,
            newly_switched,
            being_called_back,
            dragged_in,
            previously_switched_in,
            switch_flag,
            force_switch_flag,
            skip_before_switch_out,
            trapped,
            maybe_trapped,
            last_move,
            last_move_encore,
            last_move_used,
            last_move_target_loc,
            move_this_turn,
            move_this_turn_result,
            move_last_turn_result,
            hurt_this_turn,
            stats_raised_this_turn,
            stats_lowered_this_turn,
            used_item_this_turn,
            last_damage,
            attacked_by,
            times_attacked,
            speed,
        } = self;
        if INCLUDE_STATIC_PREFIX {
            h.hash_batch::<64>(
                |b| {
                    (species, base_species, name, level, gender, happiness).hash(b);
                    (set_ivs, set_evs, base_move_slots).hash(b);
                    (hp_type, hp_power, base_hp_type, base_hp_power).hash(b);
                    (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(b);
                },
                |h| {
                    (species, base_species, name, level, gender, happiness).hash(h);
                    (set_ivs, set_evs, base_move_slots).hash(h);
                    (hp_type, hp_power, base_hp_type, base_hp_power).hash(h);
                    (base_stored_stats, stored_stats, base_maxhp, maxhp).hash(h);
                },
            );
        }
        match (hp_buckets, omit_damage_bookkeeping) {
            (None, false) => {
                hp.hash(h);
                hurt_this_turn.hash(h);
                last_damage.hash(h);
                attacked_by.as_slice().hash(h);
            }
            (Some(b), false) => {
                // quantized: hp as a maxhp-relative bucket, roll-magnitude
                // bookkeeping in coarse absolute steps
                ((*hp as i64) * b / (*maxhp).max(1) as i64).hash(h);
                hurt_this_turn.map(|v| v as i64 / 16).hash(h);
                (last_damage / 16).hash(h);
                for a in attacked_by.iter() {
                    (a.source, a.move_id, a.this_turn).hash(h);
                    (a.damage as i64 / 16).hash(h);
                    a.damage_value.map(|v| v as i64 / 16).hash(h);
                }
            }
            (None, true) => hp.hash(h),
            (Some(b), true) => ((*hp as i64) * b / (*maxhp).max(1) as i64).hash(h),
        }
        if status_state.id == EffId::None && status_state.is_empty_payload() {
            let eo = status_state.effect_order;
            h.hash_batch::<52>(
                |b| {
                    status.hash(b);
                    EffId::None.hash(b);
                    EffectState::hash_empty_payload(eo, b);
                    boosts.hash(b);
                    move_slots.hash(b);
                },
                |h| {
                    status.hash(h);
                    EffId::None.hash(h);
                    EffectState::hash_empty_payload(eo, h);
                    boosts.hash(h);
                    move_slots.hash(h);
                },
            );
        } else {
            status.hash(h);
            status_state.hash_state(h);
            boosts.hash(h);
            move_slots.hash_state(h);
        }
        item.hash(h);
        last_item.hash(h);
        macro_rules! fast_tail {
            ($h:expr, $with_times:literal) => {{
                handler_mask.hash($h);
                (false, fainted, false).hash($h);
                (
                    is_active,
                    is_started,
                    position,
                    active_turns,
                    active_move_actions,
                )
                    .hash($h);
                (
                    newly_switched,
                    false,
                    None::<u16>,
                    previously_switched_in,
                )
                    .hash($h);
                (SwitchFlag::No, false, false).hash($h);
                (false, false).hash($h);
                (
                    None::<MoveId>,
                    None::<MoveId>,
                    None::<MoveId>,
                    None::<i8>,
                )
                    .hash($h);
                (None::<MoveId>, move_this_turn_result, move_last_turn_result).hash($h);
                (
                    stats_raised_this_turn,
                    stats_lowered_this_turn,
                    used_item_this_turn,
                )
                    .hash($h);
                if $with_times {
                    times_attacked.hash($h);
                }
                speed.hash($h);
            }};
        }
        let fast_flags = !*transformed
            && !*faint_queued
            && !*being_called_back
            && dragged_in.is_none()
            && matches!(switch_flag, SwitchFlag::No)
            && !*force_switch_flag
            && !*skip_before_switch_out
            && !*trapped
            && !*maybe_trapped
            && last_move.is_none()
            && last_move_encore.is_none()
            && last_move_used.is_none()
            && last_move_target_loc.is_none()
            && move_this_turn.is_none();
        if fast_flags && item_state.is_empty_payload() && volatiles.is_empty() {
            item_state.id.hash(h);
            let ieo = item_state.effect_order;
            if omit_damage_bookkeeping {
                h.hash_batch::<60>(
                    |b| {
                        EffectState::hash_empty_payload(ieo, b);
                        types.hash(b);
                        0usize.hash(b);
                        fast_tail!(b, false);
                    },
                    |h| {
                        EffectState::hash_empty_payload(ieo, h);
                        types.hash(h);
                        0usize.hash(h);
                        fast_tail!(h, false);
                    },
                );
            } else {
                h.hash_batch::<60>(
                    |b| {
                        EffectState::hash_empty_payload(ieo, b);
                        types.hash(b);
                        0usize.hash(b);
                        fast_tail!(b, true);
                    },
                    |h| {
                        EffectState::hash_empty_payload(ieo, h);
                        types.hash(h);
                        0usize.hash(h);
                        fast_tail!(h, true);
                    },
                );
            }
            return;
        }
        item_state.hash_state(h);
        types.hash(h);
        volatiles.hash(h);
        if fast_flags {
            if omit_damage_bookkeeping {
                h.hash_batch::<40>(|b| fast_tail!(b, false), |h| fast_tail!(h, false));
            } else {
                h.hash_batch::<40>(|b| fast_tail!(b, true), |h| fast_tail!(h, true));
            }
            return;
        }
        handler_mask.hash(h);
        (transformed, fainted, faint_queued).hash(h);
        (
            is_active,
            is_started,
            position,
            active_turns,
            active_move_actions,
        )
            .hash(h);
        (
            newly_switched,
            being_called_back,
            dragged_in,
            previously_switched_in,
        )
            .hash(h);
        (switch_flag, force_switch_flag, skip_before_switch_out).hash(h);
        (trapped, maybe_trapped).hash(h);
        (
            last_move,
            last_move_encore,
            last_move_used,
            last_move_target_loc,
        )
            .hash(h);
        (move_this_turn, move_this_turn_result, move_last_turn_result).hash(h);
        (
            stats_raised_this_turn,
            stats_lowered_this_turn,
            used_item_this_turn,
        )
            .hash(h);
        if !omit_damage_bookkeeping {
            times_attacked.hash(h);
        }
        speed.hash(h);
    }

    pub fn volatile(&self, id: CondId) -> Option<&EffectState> {
        self.volatiles
            .iter()
            .find(|(k, _)| *k == id)
            .map(|(_, v)| v)
    }

    pub fn volatile_mut(&mut self, id: CondId) -> Option<&mut EffectState> {
        self.volatiles
            .iter_mut()
            .find(|(k, _)| *k == id)
            .map(|(_, v)| v)
    }

    pub fn has_volatile(&self, id: CondId) -> bool {
        self.volatiles.iter().any(|(k, _)| *k == id)
    }

    pub fn has_type(&self, ty: TypeId) -> bool {
        self.types.has(ty)
    }

    pub fn get_move_slot(&self, id: MoveId) -> Option<&MoveSlot> {
        self.move_slots.iter().find(|m| m.id == id)
    }

    pub fn get_move_slot_mut(&mut self, id: MoveId) -> Option<&mut MoveSlot> {
        self.move_slots.iter_mut().find(|m| m.id == id)
    }

    #[inline]
    pub(crate) fn reset_search_mon(&mut self, source: &Self, same_set: bool) {
        let Pokemon {
            species,
            base_species,
            name,
            level,
            gender,
            happiness,
            set_ivs,
            set_evs,
            base_move_slots,
            hp_type,
            hp_power,
            base_hp_type,
            base_hp_power,
            base_stored_stats,
            stored_stats,
            base_maxhp,
            maxhp,
            hp,
            status,
            status_state,
            boosts,
            move_slots,
            item,
            last_item,
            item_state,
            types,
            volatiles,
            handler_mask,
            transformed,
            fainted,
            faint_queued,
            is_active,
            is_started,
            position,
            active_turns,
            active_move_actions,
            newly_switched,
            being_called_back,
            dragged_in,
            previously_switched_in,
            switch_flag,
            force_switch_flag,
            skip_before_switch_out,
            trapped,
            maybe_trapped,
            last_move,
            last_move_encore,
            last_move_used,
            last_move_target_loc,
            move_this_turn,
            move_this_turn_result,
            move_last_turn_result,
            hurt_this_turn,
            stats_raised_this_turn,
            stats_lowered_this_turn,
            used_item_this_turn,
            last_damage,
            attacked_by,
            times_attacked,
            speed,
        } = source;

        if !(same_set && !self.transformed && !*transformed && self.species == *species) {
            self.species = *species;
            self.base_species = *base_species;
            self.name = *name;
            self.level = *level;
            self.gender = *gender;
            self.happiness = *happiness;
            self.set_ivs = *set_ivs;
            self.set_evs = *set_evs;
            self.hp_type = *hp_type;
            self.hp_power = *hp_power;
            self.base_hp_type = *base_hp_type;
            self.base_hp_power = *base_hp_power;
            self.base_stored_stats = *base_stored_stats;
            self.stored_stats = *stored_stats;
            self.base_maxhp = *base_maxhp;
            self.maxhp = *maxhp;
        }
        self.base_move_slots = *base_move_slots;
        self.hp = *hp;
        self.status = *status;
        self.status_state = *status_state;
        self.boosts = *boosts;
        self.move_slots = *move_slots;
        self.item = *item;
        self.last_item = *last_item;
        self.item_state = *item_state;
        self.types = *types;
        if volatiles.is_empty() {
            self.volatiles.clear();
        } else {
            self.volatiles.clone_from(volatiles);
        }
        self.handler_mask = *handler_mask;
        self.transformed = *transformed;
        self.fainted = *fainted;
        self.faint_queued = *faint_queued;
        self.is_active = *is_active;
        self.is_started = *is_started;
        self.position = *position;
        self.active_turns = *active_turns;
        self.active_move_actions = *active_move_actions;
        self.newly_switched = *newly_switched;
        self.being_called_back = *being_called_back;
        self.dragged_in = *dragged_in;
        self.previously_switched_in = *previously_switched_in;
        self.switch_flag = *switch_flag;
        self.force_switch_flag = *force_switch_flag;
        self.skip_before_switch_out = *skip_before_switch_out;
        self.trapped = *trapped;
        self.maybe_trapped = *maybe_trapped;
        self.last_move = *last_move;
        self.last_move_encore = *last_move_encore;
        self.last_move_used = *last_move_used;
        self.last_move_target_loc = *last_move_target_loc;
        self.move_this_turn = *move_this_turn;
        self.move_this_turn_result = *move_this_turn_result;
        self.move_last_turn_result = *move_last_turn_result;
        self.hurt_this_turn = *hurt_this_turn;
        self.stats_raised_this_turn = *stats_raised_this_turn;
        self.stats_lowered_this_turn = *stats_lowered_this_turn;
        self.used_item_this_turn = *used_item_this_turn;
        self.last_damage = *last_damage;
        if attacked_by.is_empty() {
            self.attacked_by.clear();
        } else {
            self.attacked_by.clone_from(attacked_by);
        }
        self.times_attacked = *times_attacked;
        self.speed = *speed;
    }
}

#[derive(Clone, Debug, Hash)]
pub struct Choice {
    pub cant_undo: bool,
    pub error: bool,
    pub actions: smallvec::SmallVec<[ChosenAction; 3]>,
    pub forced_switches_left: u32,
    pub forced_passes_left: u32,
    pub switch_ins: smallvec::SmallVec<[u8; 3]>, // display positions already chosen to switch in
}

impl Default for Choice {
    fn default() -> Self {
        Choice {
            cant_undo: false,
            error: false,
            actions: smallvec::SmallVec::new(),
            forced_switches_left: 0,
            forced_passes_left: 0,
            switch_ins: smallvec::SmallVec::new(),
        }
    }
}

/// side.ts ChosenAction (gen2 singles slice).
#[derive(Clone, Copy, Debug, Hash)]
pub enum ChosenAction {
    Move {
        pokemon: PokeId,
        target_loc: i8,
        move_id: MoveId,
        move_slot: Option<usize>,
    },
    Switch {
        insta: bool,
        pokemon: PokeId,
        target: PokeId,
    },
    Team {
        pokemon: PokeId,
        index: u8,
        priority: i32,
    },
    Pass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequestKind {
    TeamPreview,
    Move,
    Switch,
    Wait,
}

#[derive(Debug)]
pub struct Side {
    pub name: &'static str,
    /// All constructed pokemon in construction order — never reordered.
    /// Heap-backed on purpose: keeping 6 inline Pokemon would put ~15KB on
    /// the stack per clone/move of Battle (measured 2x slower).
    pub roster: Vec<Pokemon>,
    /// PS `side.pokemon`: display order, mutated by team choice + switches.
    /// Values are roster slots.
    pub party: smallvec::SmallVec<[u8; 6]>,
    /// Roster slot of the active pokemon (singles: one slot).
    pub active: Option<u8>,
    pub pokemon_left: i32,
    pub total_fainted: i32,
    /// Insertion-ordered.
    pub side_conditions: smallvec::SmallVec<[(CondId, EffectState); 2]>,
    pub slot_conditions: smallvec::SmallVec<[(CondId, EffectState); 1]>,
    /// Union of side-condition callback masks (collection fast path).
    pub handler_mask: crate::dex::CbMask,
    /// Stadium 2 self-KO clause bookkeeping (side.lastMove).
    pub last_move: Option<MoveId>,
    pub fainted_this_turn: Option<u8>,
    pub fainted_last_turn: Option<u8>,
    pub request: Option<RequestKind>,
    pub choice: Choice,
}

clone_reusing_fields!(Side {
    name, roster, party, active, pokemon_left, total_fainted,
    side_conditions, slot_conditions, handler_mask, last_move, fainted_this_turn, fainted_last_turn,
    request, choice,
});

impl std::hash::Hash for Side {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.hash_with(h, None);
    }
}

impl Side {
    /// See `Pokemon::hash_with`. Total destructuring on purpose.
    pub fn hash_with<H: std::hash::Hasher>(&self, h: &mut H, hp_buckets: Option<i64>) {
        let mut ph = crate::fxhash::PlainHasher(h);
        self.hash_with_options(&mut ph, hp_buckets, false);
    }

    pub(crate) fn hash_with_options<H: crate::fxhash::StateHasher>(
        &self,
        h: &mut H,
        hp_buckets: Option<i64>,
        omit_damage_bookkeeping: bool,
    ) {
        use std::hash::Hash;
        let Side {
            name,
            roster,
            party,
            active,
            pokemon_left,
            total_fainted,
            side_conditions,
            slot_conditions,
            handler_mask,
            last_move,
            fainted_this_turn,
            fainted_last_turn,
            request,
            choice,
        } = self;
        name.hash(h);
        roster.len().hash(h);
        for p in roster.iter() {
            p.hash_state_with_options(h, hp_buckets, omit_damage_bookkeeping);
        }
        (party, active, pokemon_left, total_fainted).hash(h);
        (side_conditions, slot_conditions, handler_mask).hash(h);
        (last_move, fainted_this_turn, fainted_last_turn).hash(h);
        (request, choice).hash(h);
    }

    pub fn side_condition(&self, id: CondId) -> Option<&EffectState> {
        self.side_conditions
            .iter()
            .find(|(k, _)| *k == id)
            .map(|(_, v)| v)
    }

    pub fn has_side_condition(&self, id: CondId) -> bool {
        self.side_conditions.iter().any(|(k, _)| *k == id)
    }

    /// PS side.requestState (derived from activeRequest).
    pub fn request_state(&self) -> Option<RequestKind> {
        match self.request {
            Some(RequestKind::Wait) | None => None,
            other => other,
        }
    }
}

#[derive(Clone, Debug, Default, Hash)]
pub struct Field {
    pub weather: Option<CondId>,
    pub weather_state: EffectState,
    /// Insertion-ordered. Keys are interned runtime cond ids (rule
    /// pseudo-weathers are interned too).
    pub pseudo_weather: smallvec::SmallVec<[(CondId, EffectState); 4]>,
}

impl Field {
    pub fn has_pseudo_weather(&self, id: CondId) -> bool {
        self.pseudo_weather.iter().any(|(k, _)| *k == id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RequestState {
    None,
    TeamPreview,
    Move,
    Switch,
}

impl RequestState {
    pub fn as_str(self) -> &'static str {
        match self {
            RequestState::None => "",
            RequestState::TeamPreview => "teampreview",
            RequestState::Move => "move",
            RequestState::Switch => "switch",
        }
    }
}

/// battle-queue.ts Action, resolved (gen2 singles slice).
#[derive(Clone, Copy, Debug)]
pub struct Action {
    pub choice: ActionKind,
    pub order: i64,
    pub priority: f64,
    pub fractional_priority: f64,
    pub speed: f64,
    pub pokemon: Option<PokeId>,
}

// Manual Hash (f64 ordering keys hashed as bits); used by `Battle::state_key`.
impl std::hash::Hash for Action {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.choice.hash(h);
        self.order.hash(h);
        self.priority.to_bits().hash(h);
        self.fractional_priority.to_bits().hash(h);
        self.speed.to_bits().hash(h);
        self.pokemon.hash(h);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Hash)]
pub enum ActionKind {
    Start,
    BeforeTurn,
    Residual,
    Team {
        index: u8,
    },
    Move {
        move_id: MoveId,
        target_loc: i8,
        original_target: Option<PokeId>,
        source_effect: Option<MoveId>,
    },
    /// beforeTurnCallback carrier (pursuit).
    BeforeTurnMove {
        move_id: MoveId,
        target_loc: i8,
    },
    Switch {
        insta: bool,
        target: PokeId,
        source_effect: Option<MoveId>,
    },
    RunSwitch,
}

#[derive(Clone, Debug, Hash)]
pub struct FaintEntry {
    pub target: PokeId,
    pub source: Option<PokeId>,
    pub effect: Option<crate::battle::EffectHandle>,
}

/// Where an `EffectState` lives (PS holds object references; we hold paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateLoc {
    Status(PokeId),
    Volatile(PokeId, CondId),
    SideCond(u8, CondId),
    SlotCond(u8, u8, CondId),
    Weather,
    PseudoWeather(CondId),
    Format,
    None,
}

/// Who holds a handler (PS effectHolder).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    Poke(PokeId),
    Side(u8),
    Field,
    Battle,
}

/// PS `this.event` frame (drives default args of damage/boost/heal).
#[derive(Clone, Debug)]
pub struct EventFrame {
    pub id: &'static str,
    pub target: Option<PokeId>,
    pub source: Option<PokeId>,
    pub effect: crate::battle::EffectHandle,
    pub modifier: f64,
}

/// PS `this.effect`/`this.effectState` frame.
#[derive(Clone, Debug)]
pub struct EffectFrame {
    pub effect: crate::battle::EffectHandle,
    pub state: StateLoc,
}

/// PS ActiveMove: static move data snapshot + per-use mutable state.
#[derive(Clone, Debug)]
pub struct ActiveMove {
    /// None for synthetic moves (confusion self-hit).
    pub id: Option<MoveId>,
    pub move_type: TypeId,
    pub base_move_type: TypeId,
    pub category: Category,
    pub base_power: i32,
    pub accuracy: Accuracy,
    pub priority: i8,
    pub target: &'static str,
    pub crit_ratio: i32,
    pub will_crit: Option<bool>,
    pub status: Option<&'static str>,
    pub volatile_status: Option<&'static str>,
    pub side_condition: Option<&'static str>,
    pub weather: Option<&'static str>,
    pub pseudo_weather: Option<&'static str>,
    pub boosts: SparseBoosts,
    pub has_boosts: bool,
    pub heal: Option<(i32, i32)>,
    pub drain: Option<(i32, i32)>,
    pub recoil: Option<(i32, i32)>,
    pub struggle_recoil: bool,
    pub multihit: Option<Multihit>,
    pub secondaries: smallvec::SmallVec<[HitEffect; 2]>,
    pub self_effect: Option<HitEffect>,
    pub damage: Option<FixedDamage>,
    pub ohko: bool,
    pub selfdestruct: bool,
    pub self_switch: Option<&'static str>,
    pub force_switch: bool,
    pub ignore_immunity: bool,
    pub ignore_accuracy: bool,
    pub ignore_evasion: bool,
    pub ignore_positive_evasion: bool,
    pub ignore_offensive: bool,
    pub ignore_defensive: bool,
    pub sleep_usable: bool,
    pub no_damage_variance: bool,
    pub always_hit: bool,
    pub thaws_target: bool,
    pub stalling_move: bool,
    pub non_ghost_target: Option<&'static str>,
    pub flags: u64,
    pub cb_mask: crate::dex::CbMask,
    // ---- per-use mutable
    pub hit: i32,
    pub last_hit: bool,
    pub total_damage: Option<i64>,
    pub source_effect: Option<MoveId>,
    pub is_confusion_self_hit: bool,
    pub spread_hit: bool,
    /// magnitude's rolled value (onUseMoveMessage).
    pub magnitude: Option<i64>,
    /// beatup ally roster (mutated by getDamage).
    pub allies: Option<Vec<PokeId>>,
    /// triattack move.statusRoll.
    pub status_roll: Option<&'static str>,
    /// curse's `delete move.onHit`.
    pub on_hit_suppressed: bool,
    /// present's `move.infiltrates = true`.
    pub infiltrates: bool,
    /// Per-target-slot hit data (indexed by target side 0/1 → (crit, typeMod)).
    pub move_hit_data: [(bool, i32); 2],
}

impl ActiveMove {
    pub fn has_flag(&self, dex: &crate::dex::Dex, flag: &str) -> bool {
        self.flags & dex.flag_bit(flag) != 0
    }

    #[inline]
    pub fn hit_data_mut_side(&mut self, side: u8) -> &mut (bool, i32) {
        &mut self.move_hit_data[(side & 1) as usize]
    }

    pub fn hit_data(&self, slot: &str) -> (bool, i32) {
        let idx = usize::from(slot.as_bytes().get(1).copied() == Some(b'2'));
        self.move_hit_data[idx]
    }
}

#[derive(Debug)]
pub struct Battle {
    pub ruleset: crate::rules::Ruleset,
    pub preview_level_caps: [Option<u32>; 2],
    pub prng: BattleRng,
    pub turn: u16,
    pub request_state: RequestState,
    pub mid_turn: bool,
    pub started: bool,
    pub ended: bool,
    /// Winner side name ("P1"/"P2"), "" = tie, None = undecided.
    pub winner: Option<String>,
    pub field: Field,
    pub sides: [Side; 2],
    pub queue: smallvec::SmallVec<[Action; 8]>,
    pub faint_queue: Vec<FaintEntry>,
    pub log: Vec<String>,
    /// Protocol-log recording. Disabling it (search mode) skips all log
    /// pushes; battle STATE and PRNG consumption are unaffected — the log is
    /// write-only except for `hint(once)`'s dedup scan and
    /// `attr_last_move`/`retarget_last_move`, which only rewrite log lines.
    pub log_enabled: bool,
    pub effect_order: u32,
    pub event_depth: u32,
    pub last_move_line: i64,
    pub last_successful_move_this_turn: Option<MoveId>,
    pub last_damage: i64,
    /// Per-side Quick Claw rolls `[p1, p2]`. In `PsStadium2` both entries share
    /// a single 60/256 coin; in `CastlePbs` each side rolls 60/256 independently.
    pub quick_claw_rolls: [bool; 2],
    /// Castle PBS Triple Kick multiplier leak (`0` = none, `1..=3` = leaked hit multiplier
    /// applied to same-turn second actor's damage). Always `0` on `PsStadium2`.
    pub triple_kick_mult: u8,
    /// Tracks side (`0` or `1`) that self-KO'd via move recoil this turn (for Castle 1v1 recoil rule).
    pub recoil_ko_side: Option<u8>,
    /// Tracks whether each side switched in via Baton Pass earlier this turn (for Castle 2x Pursuit).
    pub bp_switched_this_turn: [bool; 2],
    /// Field-position values sorted by speed at last runSwitch (resolvePriority).
    pub speed_order: [usize; 2],
    /// Format data effect state (unused scalars, kept for parity).
    pub format_data: EffectState,
    /// Log length threshold bookkeeping (PS sentLogPos, used only by the
    /// singleEvent infinite-loop guard; we track it for parity of behavior).
    pub sent_log_pos: usize,
    // ---- event machinery (empty between turns; PS this.event/this.effect)
    pub event_stack: Vec<EventFrame>,
    pub effect_stack: Vec<EffectFrame>,
    pub active_move: Option<ActiveMove>,
    pub active_pokemon: Option<PokeId>,
    pub active_target: Option<PokeId>,
    pub last_move_id: Option<MoveId>,
    /// The boost table flowing through a TryBoost event (mist mutates it).
    pub pending_boosts: Option<SparseBoosts>,
    /// Reusable listener buffers (never state; clones start empty).
    pub listener_pool: crate::battle::events::ScratchPool,
    /// Union of every handler mask in the battle (all roster pokemon, side +
    /// slot conditions, weather, pseudo-weathers). runEvent skips handler
    /// collection when the event's callbacks miss this mask entirely.
    pub battle_mask: crate::dex::CbMask,
}

clone_reusing_fields!(Battle {
    ruleset, preview_level_caps, prng, turn, request_state, mid_turn, started,
    ended, winner, field, sides, queue, faint_queue,
    log, log_enabled, effect_order, event_depth, last_move_line, last_successful_move_this_turn,
    last_damage, quick_claw_rolls, triple_kick_mult, recoil_ko_side, bp_switched_this_turn,
    speed_order, format_data, sent_log_pos, event_stack,
    effect_stack, active_move, active_pokemon, active_target, last_move_id, pending_boosts,
    listener_pool, battle_mask,
});

impl Side {
    #[inline]
    pub(crate) fn reset_search_side(
        &mut self,
        source: &Self,
        same_roster_sets: bool,
    ) {
        let Side {
            name,
            ref roster,
            ref party,
            active,
            pokemon_left,
            total_fainted,
            ref side_conditions,
            ref slot_conditions,
            handler_mask,
            last_move,
            fainted_this_turn,
            fainted_last_turn,
            request,
            ref choice,
        } = *source;

        self.name = name;
        if self.roster.len() != roster.len() {
            self.roster.clone_from(roster);
        } else {
            for (dst, src) in self.roster.iter_mut().zip(roster.iter()) {
                if same_roster_sets
                    && !dst.is_started
                    && !src.is_started
                    && !dst.is_active
                    && !src.is_active
                    && dst.previously_switched_in == 0
                    && src.previously_switched_in == 0
                    && !dst.fainted
                    && !src.fainted
                    && !dst.transformed
                    && !src.transformed
                    && dst.status == Status::None
                    && src.status == Status::None
                    && dst.species == src.species
                    && dst.hp == src.hp
                    && dst.item == src.item
                    && dst.last_item == src.last_item
                    && dst.position == src.position
                    && dst.volatiles.is_empty()
                    && src.volatiles.is_empty()
                {
                    continue;
                }
                dst.reset_search_mon(src, same_roster_sets);
            }
        }
        self.party.clone_from(party);
        self.active = active;
        self.pokemon_left = pokemon_left;
        self.total_fainted = total_fainted;
        if side_conditions.is_empty() {
            self.side_conditions.clear();
        } else {
            self.side_conditions.clone_from(side_conditions);
        }
        if slot_conditions.is_empty() {
            self.slot_conditions.clear();
        } else {
            self.slot_conditions.clone_from(slot_conditions);
        }
        self.handler_mask = handler_mask;
        self.last_move = last_move;
        self.fainted_this_turn = fainted_this_turn;
        self.fainted_last_turn = fainted_last_turn;
        self.request = request;
        self.choice.cant_undo = choice.cant_undo;
        self.choice.error = choice.error;
        if choice.actions.is_empty() {
            self.choice.actions.clear();
        } else {
            self.choice.actions.clone_from(&choice.actions);
        }
        self.choice.forced_switches_left = choice.forced_switches_left;
        self.choice.forced_passes_left = choice.forced_passes_left;
        if choice.switch_ins.is_empty() {
            self.choice.switch_ins.clear();
        } else {
            self.choice.switch_ins.clone_from(&choice.switch_ins);
        }
    }
}

impl Battle {
    #[inline]
    pub const fn is_castle(&self) -> bool {
        self.ruleset.is_castle()
    }

    #[inline]
    pub const fn quick_claw_for(&self, side: usize) -> bool {
        self.quick_claw_rolls[side]
    }

    #[inline]
    pub const fn any_quick_claw_roll(&self) -> bool {
        self.quick_claw_rolls[0] || self.quick_claw_rolls[1]
    }

    #[inline]
    pub fn set_quick_claw_roll(&mut self, roll: bool) {
        self.quick_claw_rolls = [roll, roll];
    }

    /// Roll this turn's Quick Claw coin(s) according to `self.ruleset`.
    /// - `PsStadium2`: single shared 60/256 coin mirrored to both sides (bit-exact PS RNG).
    /// - `CastlePbs`: two independent 60/256 coins `[p1, p2]`.
    #[inline]
    pub fn roll_quick_claw(&mut self) {
        if self.ruleset.independent_quick_claw() {
            let p1 = self.prng.random_chance(60, 256);
            let p2 = self.prng.random_chance(60, 256);
            self.quick_claw_rolls = [p1, p2];
        } else {
            let shared = self.prng.random_chance(60, 256);
            self.quick_claw_rolls = [shared, shared];
        }
    }

    /// Roll Quick Claw coin(s) from a standalone `Prng` using `ruleset`.
    #[inline]
    pub fn roll_quick_claw_with(
        ruleset: crate::rules::Ruleset,
        prng: &mut crate::prng::Prng,
    ) -> [bool; 2] {
        if ruleset.independent_quick_claw() {
            let p1 = prng.random_chance(60, 256);
            let p2 = prng.random_chance(60, 256);
            [p1, p2]
        } else {
            let shared = prng.random_chance(60, 256);
            [shared, shared]
        }
    }

    /// Fast search-simulation state reset equivalent to `self.clone_from(source)`.
    /// When `same_roster_sets[s]` is `true` (e.g. own team across all determinizations,
    /// or both sides when resetting from the same world), skips copying untouched
    /// unpicked roster Pokemon and immutable set/stat headers on picked Pokemon.
    #[inline]
    pub fn reset_search_sim(
        &mut self,
        source: &Self,
        same_roster_sets: [bool; 2],
    ) {
        let Battle {
            ruleset,
            preview_level_caps,
            ref prng,
            turn,
            request_state,
            mid_turn,
            started,
            ended,
            ref winner,
            ref field,
            ref sides,
            ref queue,
            ref faint_queue,
            ref log,
            log_enabled,
            effect_order,
            event_depth,
            last_move_line,
            last_successful_move_this_turn,
            last_damage,
            quick_claw_rolls,
            triple_kick_mult,
            recoil_ko_side,
            bp_switched_this_turn,
            speed_order,
            format_data,
            sent_log_pos,
            ref event_stack,
            ref effect_stack,
            ref active_move,
            active_pokemon,
            active_target,
            last_move_id,
            ref pending_boosts,
            ref listener_pool,
            battle_mask,
        } = *source;

        self.ruleset = ruleset;
        self.preview_level_caps = preview_level_caps;
        self.prng.clone_from(prng);
        self.turn = turn;
        self.request_state = request_state;
        self.mid_turn = mid_turn;
        self.started = started;
        self.ended = ended;
        if winner.is_none() {
            self.winner = None;
        } else {
            self.winner.clone_from(winner);
        }
        self.field.weather = field.weather;
        self.field.weather_state = field.weather_state;
        self.field.pseudo_weather.clone_from(&field.pseudo_weather);
        self.sides[0].reset_search_side(&sides[0], same_roster_sets[0]);
        self.sides[1].reset_search_side(&sides[1], same_roster_sets[1]);
        if queue.is_empty() {
            self.queue.clear();
        } else {
            self.queue.clone_from(queue);
        }
        if faint_queue.is_empty() {
            self.faint_queue.clear();
        } else {
            self.faint_queue.clone_from(faint_queue);
        }
        if log.is_empty() {
            self.log.clear();
        } else {
            self.log.clone_from(log);
        }
        self.log_enabled = log_enabled;
        self.effect_order = effect_order;
        self.event_depth = event_depth;
        self.last_move_line = last_move_line;
        self.last_successful_move_this_turn = last_successful_move_this_turn;
        self.last_damage = last_damage;
        self.quick_claw_rolls = quick_claw_rolls;
        self.triple_kick_mult = triple_kick_mult;
        self.recoil_ko_side = recoil_ko_side;
        self.bp_switched_this_turn = bp_switched_this_turn;
        self.speed_order = speed_order;
        self.format_data = format_data;
        self.sent_log_pos = sent_log_pos;
        if event_stack.is_empty() {
            self.event_stack.clear();
        } else {
            self.event_stack.clone_from(event_stack);
        }
        if effect_stack.is_empty() {
            self.effect_stack.clear();
        } else {
            self.effect_stack.clone_from(effect_stack);
        }
        if active_move.is_none() {
            self.active_move = None;
        } else {
            self.active_move.clone_from(active_move);
        }
        self.active_pokemon = active_pokemon;
        self.active_target = active_target;
        self.last_move_id = last_move_id;
        if pending_boosts.is_none() {
            self.pending_boosts = None;
        } else {
            self.pending_boosts.clone_from(pending_boosts);
        }
        self.listener_pool.clone_from(listener_pool);
        self.battle_mask = battle_mask;

        debug_assert_eq!(self.state_key128(), source.state_key128());
        debug_assert_eq!(self.battle_mask, source.battle_mask);
        debug_assert_eq!(self.prng.lcg.seed(), source.prng.lcg.seed());
    }
}

/// Convenience: full 7-slot boost names.
pub const BOOST_NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"];
