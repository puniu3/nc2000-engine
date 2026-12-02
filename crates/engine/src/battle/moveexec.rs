//! The move pipeline: gen2 `runMove` → base `useMove` → gen3 `useMoveInner`
//! → gen2stadium2 `tryMoveHit` → gen2 `moveHit` → gen2stadium2 `getDamage`.

use crate::dex::{
    Accuracy, BasePowerCbKind, BeforeMoveCbKind, Category, Cb, DamageCbKind, Dex, HitEffect,
    MoveCbOp, MoveId, Multihit, SparseBoosts,
};
use crate::prng::{DamageExactReason, DamageRollContext, DamageRollMode};
use crate::state::*;

use super::conditions::DamageEffect;
use super::events::{ev, EvTarget};
use super::{clamp_int_range, EffectHandle, RV};

pub fn move_has_callback(dex: &Dex, m: MoveId, cb: Cb) -> bool {
    dex.move_static(m).cb_mask.has(cb)
}

/// Active-move-aware callback check: synthetic/modified ActiveMoves carry
/// their own callback list (curse deletes onHit; bide/futuresight synthetics
/// have none), which overrides the dex static list.
pub fn active_move_has_callback(b: &Battle, dex: &Dex, m: MoveId, cb: Cb) -> bool {
    if let Some(am) = &b.active_move {
        if am.id == Some(m) {
            return am.cb_mask.has(cb);
        }
    }
    move_has_callback(dex, m, cb)
}

/// Build an ActiveMove from the dex (PS getActiveMove).
pub fn get_active_move(dex: &Dex, id: MoveId) -> ActiveMove {
    let ms = dex.move_static(id);
    ActiveMove {
        id: Some(id),
        move_type: ms.move_type,
        base_move_type: ms.move_type,
        category: ms.category,
        base_power: ms.base_power,
        accuracy: ms.accuracy,
        priority: ms.priority,
        target: ms.target,
        crit_ratio: ms.crit_ratio,
        will_crit: ms.will_crit,
        status: ms.status.clone(),
        volatile_status: ms.volatile_status.clone(),
        side_condition: ms.side_condition.clone(),
        weather: ms.weather.clone(),
        pseudo_weather: ms.pseudo_weather.clone(),
        boosts: ms.boosts.clone(),
        has_boosts: ms.has_boosts,
        heal: ms.heal,
        drain: ms.drain,
        recoil: ms.recoil,
        struggle_recoil: ms.struggle_recoil,
        multihit: ms.multihit.clone(),
        secondaries: ms.secondaries.clone(),
        self_effect: ms.self_effect.clone(),
        damage: ms.damage.clone(),
        ohko: ms.ohko,
        selfdestruct: ms.selfdestruct,
        self_switch: ms.self_switch.clone(),
        force_switch: ms.force_switch,
        ignore_immunity: ms.ignore_immunity,
        ignore_accuracy: ms.ignore_accuracy,
        ignore_evasion: ms.ignore_evasion,
        ignore_positive_evasion: ms.ignore_positive_evasion,
        ignore_offensive: ms.ignore_offensive,
        ignore_defensive: ms.ignore_defensive,
        sleep_usable: ms.sleep_usable,
        no_damage_variance: ms.no_damage_variance,
        always_hit: ms.always_hit,
        thaws_target: ms.thaws_target,
        stalling_move: ms.stalling_move,
        non_ghost_target: ms.non_ghost_target.clone(),
        flags: ms.flags.clone(),
        cb_mask: ms.cb_mask,
        hit: 0,
        last_hit: false,
        total_damage: None,
        source_effect: None,
        is_confusion_self_hit: false,
        spread_hit: false,
        magnitude: None,
        allies: None,
        status_roll: None,
        on_hit_suppressed: false,
        infiltrates: false,
        move_hit_data: [(false, 0); 2],
    }
}

/// The confusion self-hit fake move.
pub fn synthetic_move(dex: &Dex, base_power: i32) -> ActiveMove {
    ActiveMove {
        id: None,
        move_type: dex.known_types.unknown,
        base_move_type: dex.known_types.unknown,
        category: Category::Physical,
        base_power,
        accuracy: Accuracy::AlwaysHits,
        priority: 0,
        target: "normal".into(),
        crit_ratio: 0,
        will_crit: Some(false),
        status: None,
        volatile_status: None,
        side_condition: None,
        weather: None,
        pseudo_weather: None,
        boosts: SparseBoosts::EMPTY,
        has_boosts: false,
        heal: None,
        drain: None,
        recoil: None,
        struggle_recoil: false,
        multihit: None,
        secondaries: smallvec::SmallVec::new(),
        self_effect: None,
        damage: None,
        ohko: false,
        selfdestruct: false,
        self_switch: None,
        force_switch: false,
        ignore_immunity: false,
        ignore_accuracy: false,
        ignore_evasion: false,
        ignore_positive_evasion: false,
        ignore_offensive: false,
        ignore_defensive: false,
        sleep_usable: false,
        no_damage_variance: true,
        always_hit: false,
        thaws_target: false,
        stalling_move: false,
        non_ghost_target: None,
        flags: 0,
        cb_mask: crate::dex::CbMask::EMPTY,
        hit: 0,
        last_hit: false,
        total_damage: None,
        source_effect: None,
        is_confusion_self_hit: true,
        spread_hit: false,
        magnitude: None,
        allies: None,
        status_roll: None,
        on_hit_suppressed: false,
        infiltrates: false,
        move_hit_data: [(false, 0); 2],
    }
}

/// gen2stadium2 dex type iteration order (dex.types.names()).
const TYPE_NAMES: [&str; 17] = [
    "Fire", "Ice", "Steel", "Electric", "Ghost", "Grass", "Dark", "Bug", "Dragon", "Fighting",
    "Flying", "Ground", "Normal", "Poison", "Psychic", "Rock", "Water",
];

#[cold]
fn unported_damage_cb(dex: &Dex, m: MoveId) -> ! {
    panic!("unported damageCallback: {}", dex.moves.key(m));
}

#[cold]
fn unported_base_power_cb(dex: &Dex, m: MoveId) -> ! {
    panic!("unported basePowerCallback: {}", dex.moves.key(m));
}

#[cold]
fn unported_before_move_cb(dex: &Dex, m: MoveId) -> ! {
    panic!("unported beforeMoveCallback: {}", dex.moves.key(m));
}

#[cold]
fn unported_move_cb(dex: &Dex, m: MoveId, cb_name: &str) -> ! {
    panic!("unported move callback: {} {cb_name}", dex.moves.key(m));
}

/// damageCallback dispatch (counter/mirrorcoat/psywave/superfang).
fn damage_callback(b: &mut Battle, dex: &Dex, m: MoveId, source: PokeId, target: PokeId) -> DamageResult {
    let kind = dex.move_static(m).damage_cb;
    match kind {
        DamageCbKind::Counter | DamageCbKind::MirrorCoat => {
            let want_physical = kind == DamageCbKind::Counter;
            let Some(last) = b.get_last_attacked_by(source).cloned() else {
                return DamageResult::False;
            };
            if last.move_id == MoveId(u16::MAX) || !last.this_turn {
                return DamageResult::False;
            }
            let Some(last_move_of_source) = b.poke(last.source).last_move else {
                return DamageResult::False;
            };
            if last.move_id != last_move_of_source {
                return DamageResult::False;
            }
            // #18 Castle PBS ovfl=1: missed Fissure / Horn Drill reflected by Counter deals target.maxhp OHKO.
            if b.is_castle()
                && b.ruleset.overflow_mode()
                && want_physical
                && last.damage == -1
            {
                return DamageResult::Damage(b.poke(target).maxhp as f64);
            }
            if last.damage < 0 {
                return DamageResult::False;
            }
            let cat = dex.move_static(last.move_id).category;
            let is_physical = cat == Category::Physical;
            if is_physical == want_physical && cat != Category::Status {
                return DamageResult::Damage(2.0 * last.damage as f64);
            }
            DamageResult::False
        }
        DamageCbKind::Psywave => {
            let level = b.poke(source).level as u32;
            let hi = (level + level / 2).max(2);
            DamageResult::Damage(b.prng.random_range(1, hi) as f64)
        }
        DamageCbKind::SuperFang => {
            let d = clamp_int_range(b.poke(target).hp as f64 / 2.0, Some(1.0), None);
            DamageResult::Damage(d)
        }
        DamageCbKind::None => unported_damage_cb(dex, m),
    }
}

/// basePowerCallback dispatch. None = JS null (move fails).
fn base_power_callback(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    source: PokeId,
    target: PokeId,
    base_power: i32,
) -> Option<i32> {
    match dex.move_static(m).base_power_cb {
        BasePowerCbKind::FlailReversal => {
            let p = b.poke(source);
            let ratio = ((p.hp as f64 * 48.0 / p.maxhp as f64).floor() as i32).max(1);
            if b.is_castle() {
                // #48 Castle PBS: keep PS 48-bucket thresholds for 200/150/100/80,
                // and use strict `< 0.775` for the 40 vs 20 threshold (Probe 12E1).
                Some(match ratio {
                    r if r < 2 => 200,
                    r if r < 5 => 150,
                    r if r < 10 => 100,
                    r if r < 17 => 80,
                    _ if (p.hp as f64) / (p.maxhp as f64) < 0.775 => 40,
                    _ => 20,
                })
            } else {
                Some(match ratio {
                    r if r < 2 => 200,
                    r if r < 5 => 150,
                    r if r < 10 => 100,
                    r if r < 17 => 80,
                    r if r < 33 => 40,
                    _ => 20,
                })
            }
        }
        BasePowerCbKind::Frustration => {
            // #47① Castle PBS: no happiness mechanic; Frustration is fixed 102 BP.
            if b.is_castle() {
                return Some(102);
            }
            let bp = (255 - b.poke(source).happiness as i32) * 10 / 25;
            if bp == 0 { None } else { Some(bp) }
        }
        BasePowerCbKind::Return => {
            // #47① Castle PBS: no happiness mechanic; Return is fixed 102 BP.
            if b.is_castle() {
                return Some(102);
            }
            let bp = b.poke(source).happiness as i32 * 10 / 25;
            if bp == 0 { None } else { Some(bp) }
        }
        BasePowerCbKind::TripleKick => {
            if b.is_castle() {
                // #51 Castle PBS (`MoveCalc.java:8238-8283`): keep BP 10 and multiply
                // post-type-compat damage by `hit_k` before random roll.
                Some(10)
            } else {
                let hit = b.active_move.as_ref().map(|am| am.hit).unwrap_or(0);
                Some(10 * hit)
            }
        }
        BasePowerCbKind::Pursuit => {
            let t = b.poke(target);
            // #50② Castle PBS: first-mover Baton Pass hit by second-mover Pursuit takes 2x (BP 80).
            let bp_switched = b.is_castle() && b.bp_switched_this_turn[target.side as usize];
            if t.being_called_back || t.switch_flag.is_set() || bp_switched {
                Some(base_power * 2)
            } else {
                Some(base_power)
            }
        }
        BasePowerCbKind::BeatUp => {
            let allies_len = b
                .active_move
                .as_ref()
                .and_then(|am| am.allies.as_ref())
                .map(|a| a.len())
                .unwrap_or(0);
            if allies_len == 0 { None } else { Some(10) }
        }
        BasePowerCbKind::HiddenPower => Some(b.poke(source).hp_power),
        BasePowerCbKind::FuryCutter => {
            let fc = crate::cond_id!(dex, "furycutter").unwrap();
            let hit = b.active_move.as_ref().map(|am| am.hit).unwrap_or(0);
            if !b.poke(source).has_volatile(fc) || hit == 1 {
                b.add_volatile(dex, source, "furycutter", None, EffectHandle::None);
            }
            let mult = b.poke(source).volatile(fc).map(|v| v.get_int(crate::state::DK::Multiplier)).unwrap_or(1);
            if b.is_castle() {
                // #52 Castle PBS: Fury Cutter doubles without the 160 BP cap until miss.
                Some((base_power as i64 * mult).min(1_000_000) as i32)
            } else {
                Some(clamp_int_range(base_power as f64 * mult as f64, Some(1.0), Some(160.0)) as i32)
            }
        }
        BasePowerCbKind::Rollout => {
            let ro = crate::cond_id!(dex, "rollout").unwrap();
            let dc = crate::cond_id!(dex, "defensecurl").unwrap();
            let mut bp = base_power as i64;
            let has_rollout = b.poke(source).has_volatile(ro);
            let mut castle_mult = 1i64;
            if has_rollout {
                let (hit_count, contact) = {
                    let v = b.poke(source).volatile(ro).unwrap();
                    (v.get_int(crate::state::DK::HitCount), v.get_int(crate::state::DK::ContactHitCount))
                };
                if hit_count != 0 {
                    castle_mult = 1i64 << contact;
                    bp *= castle_mult;
                }
                if b.poke(source).status != Status::Slp {
                    let v = b.poke_mut(source).volatile_mut(ro).unwrap();
                    v.set_int(crate::state::DK::HitCount, hit_count + 1);
                    v.set_int(crate::state::DK::ContactHitCount, contact + 1);
                    if hit_count + 1 < 5 {
                        v.duration = Some(2);
                    }
                }
            }
            if b.poke(source).has_volatile(dc) {
                castle_mult *= 2;
                bp *= 2;
            }
            if b.is_castle() {
                // #26 Castle PBS: compute base damage at BP 30, add +2, then multiply by
                // `2^(k-1) * (2 if defensecurl)` BEFORE weather/STAB/effectiveness/random!
                if let Some(am) = b.active_move.as_mut() {
                    am.magnitude = Some(castle_mult);
                }
                Some(base_power)
            } else {
                Some(bp as i32)
            }
        }
        BasePowerCbKind::None => unported_base_power_cb(dex, m),
    }
}

/// beforeMoveCallback dispatch (bide). Returns true → abort runMove silently.
fn before_move_callback(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    pokemon: PokeId,
    _target: Option<PokeId>,
) -> bool {
    match dex.move_static(m).before_move_cb {
        BeforeMoveCbKind::Bide => {
            let bide = crate::cond_id!(dex, "bide").unwrap();
            b.poke(pokemon).has_volatile(bide)
        }
        BeforeMoveCbKind::None => unported_before_move_cb(dex, m),
    }
}

fn charge_try_move(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    target: EvTarget,
    source: Option<PokeId>,
    is_skullbash: bool,
    is_solarbeam: bool,
) -> RV {
    let attacker = target.poke().unwrap();
    if b.remove_volatile(dex, attacker, dex.moves.key(m)) {
        return RV::Undef;
    }
    let ps = b.poke_str(attacker);
    let move_name = dex.move_static(m).name.clone();
    let move_eff = EffectHandle::MoveEff(m);
    b.add(&["-prepare", &ps, &move_name]);
    if is_skullbash {
        b.boost(dex, &[(1, 1)], Some(attacker), Some(attacker), move_eff);
    }
    if is_solarbeam {
        let w = b.effective_weather(attacker);
        if w.is_some() && w == crate::cond_id!(dex, "sunnyday") {
            b.attr_last_move(&["[still]"]);
            let ps = b.poke_str(attacker);
            let defender_str = source.map(|d| b.poke_str(d)).unwrap_or_default();
            b.add_move(&["-anim", &ps, &move_name, &defender_str]);
            return RV::Undef;
        }
    }
    if !b
        .run_event(dex, &ev::ChargeMove, EvTarget::Poke(attacker), source, move_eff, None, false, false)
        .truthy()
    {
        return RV::Undef;
    }
    b.add_volatile(dex, attacker, "twoturnmove", source, EffectHandle::None);
    RV::Null
}

/// Dispatch sub-block callbacks (`secondary.onHit` / `self.onHit`) via dense opcode.
pub fn dispatch_sub_move_callback(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    is_self: bool,
    target: EvTarget,
    source: Option<PokeId>,
    relay: RV,
) -> RV {
    let md = dex.move_static(m);
    let op = if is_self { md.self_on_hit_op } else { md.secondary_on_hit_op };
    if op == MoveCbOp::Unported {
        let name = if is_self { "self.onHit" } else { "secondary.onHit" };
        unported_move_cb(dex, m, name);
    }
    exec_move_cb_op(b, dex, m, op, target, source, relay)
}

/// Dispatch a move's own callbacks used as effect handlers.
pub fn dispatch_move_callback(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    cb: Cb,
    target: EvTarget,
    source: Option<PokeId>,
    relay: RV,
) -> RV {
    let op = dex.move_static(m).cb_ops[cb.0 as usize];
    if op == MoveCbOp::Unported {
        unported_move_cb(dex, m, dex.cb_key(cb));
    }
    exec_move_cb_op(b, dex, m, op, target, source, relay)
}

fn exec_move_cb_op(
    b: &mut Battle,
    dex: &Dex,
    m: MoveId,
    op: MoveCbOp,
    target: EvTarget,
    source: Option<PokeId>,
    relay: RV,
) -> RV {
    let move_eff = EffectHandle::MoveEff(m);
    let tpoke = target.poke();
    match op {
        // ---------------------------------------------------- onModifyMove
        MoveCbOp::StruggleModifyMove => {
            if let Some(am) = b.active_move.as_mut() {
                am.move_type = dex.known_types.unknown;
            }
            RV::Undef
        }
        MoveCbOp::ThunderModifyMove => {
            // target?.effectiveWeather() — the foe (= the event's source)
            let weather = source.and_then(|t| b.effective_weather(t));
            let rain = weather.is_some() && weather == crate::cond_id!(dex, "raindance");
            let sun = weather.is_some() && weather == crate::cond_id!(dex, "sunnyday");
            if let Some(am) = b.active_move.as_mut() {
                if rain {
                    am.accuracy = Accuracy::AlwaysHits;
                } else if sun {
                    am.accuracy = Accuracy::Pct(50);
                }
            }
            RV::Undef
        }
        MoveCbOp::HiddenPowerModifyMove => {
            let user = tpoke.unwrap();
            let hp_type = b.poke(user).hp_type;
            let special = (hp_type.0 as u32) < 32 && (dex.special_type_mask & (1u32 << hp_type.0)) != 0;
            if let Some(am) = b.active_move.as_mut() {
                am.move_type = hp_type;
                am.category = if special { Category::Special } else { Category::Physical };
            }
            RV::Undef
        }
        MoveCbOp::CurseModifyMove => {
            let user = tpoke.unwrap();
            if !b.poke(user).has_type(dex.known_types.ghost) {
                let non_ghost = b
                    .active_move
                    .as_ref()
                    .and_then(|am| am.non_ghost_target.clone())
                    .unwrap_or("self");
                if let Some(am) = b.active_move.as_mut() {
                    am.volatile_status = None;
                    am.cb_mask.clear(dex.known.on_hit);
                    am.self_effect = Some(HitEffect {
                        boosts: SparseBoosts::from_slice(&[(0, 1), (1, 1), (4, -1)]),
                        ..Default::default()
                    });
                    am.target = non_ghost;
                }
            } else {
                let sub_blocked = source
                    .map(|t| {
                        crate::cond_id!(dex, "substitute")
                            .map(|c| b.poke(t).has_volatile(c))
                            .unwrap_or(false)
                    })
                    .unwrap_or(false);
                if sub_blocked {
                    if let Some(am) = b.active_move.as_mut() {
                        am.volatile_status = None;
                        am.cb_mask.clear(dex.known.on_hit);
                    }
                }
            }
            RV::Undef
        }
        MoveCbOp::MagnitudeModifyMove => {
            const MAGS: [(i64, i32); 7] =
                [(4, 10), (5, 30), (6, 50), (7, 70), (8, 90), (9, 110), (10, 150)];
            let (mag, bp) = MAGS[b.prng.random_bucketed(100, &[5, 15, 35, 65, 85, 95, 100])];
            if let Some(am) = b.active_move.as_mut() {
                am.magnitude = Some(mag);
                am.base_power = bp;
            }
            RV::Undef
        }
        MoveCbOp::PresentModifyMove => {
            // #25⑤ Castle PBS: Present against Substitute always uses BP 40 (no heal/80/120 roll).
            let target_has_sub = b.is_castle()
                && source.is_some_and(|t| {
                    crate::cond_id!(dex, "substitute").is_some_and(|c| b.poke(t).has_volatile(c))
                });
            if target_has_sub {
                if let Some(am) = b.active_move.as_mut() {
                    am.base_power = 40;
                }
                return RV::Undef;
            }
            let bucket = b.prng.random_bucketed(10, &[2, 6, 9, 10]);
            if let Some(am) = b.active_move.as_mut() {
                match bucket {
                    0 => {
                        am.heal = Some((1, 4));
                        am.infiltrates = true;
                    }
                    1 => am.base_power = 40,
                    2 => am.base_power = 80,
                    _ => am.base_power = 120,
                }
            }
            RV::Undef
        }
        MoveCbOp::BeatUpModifyMove => {
            let user = tpoke.unwrap();
            let side = &b.sides[user.side as usize];
            let is_castle = b.is_castle();
            let allies: Vec<PokeId> = side
                .party
                .iter()
                .map(|&slot| PokeId { side: user.side, slot })
                // #53③ Castle PBS: statused user still participates (`status == None || id == user`),
                // while statused bench allies are excluded (Probe 11D + Probe 12D2).
                .filter(|&id| !b.poke(id).fainted && (b.poke(id).status == Status::None || (is_castle && id == user)))
                .collect();
            if let Some(am) = b.active_move.as_mut() {
                am.move_type = dex.known_types.unknown;
                am.category = Category::Special;
                am.multihit = Some(Multihit::Fixed(allies.len() as i32));
                am.allies = Some(allies);
            }
            RV::Undef
        }
        MoveCbOp::RolloutModifyMove => {
            let user = tpoke.unwrap();
            let ro = crate::cond_id!(dex, "rollout").unwrap();
            if b.poke(user).has_volatile(ro) || b.poke(user).status == Status::Slp || source.is_none()
            {
                return RV::Undef;
            }
            b.add_volatile(dex, user, "rollout", None, EffectHandle::None);
            // #53① Castle PBS: remember hit-1 target for Counter eligibility on hits 2..5.
            if b.is_castle() {
                if let (Some(t), Some(vs)) = (source, b.poke_mut(user).volatile_mut(ro)) {
                    vs.set(crate::state::DK::TargetSlot, crate::state::Scalar::Slot(t.side, t.slot));
                }
            }
            let src_eff = b.active_move.as_ref().and_then(|am| am.source_effect);
            if src_eff.is_some() {
                if let Some(t) = source {
                    let loc = if t.side == user.side { -1 } else { 1 };
                    b.poke_mut(user).last_move_target_loc = Some(loc);
                }
            }
            RV::Undef
        }
        // ------------------------------------------------ onUseMoveMessage
        MoveCbOp::MagnitudeUseMoveMessage => {
            let user = tpoke.unwrap();
            let ps = b.poke_str(user);
            let mag = b.active_move.as_ref().and_then(|am| am.magnitude).unwrap_or(0);
            let mag_str = mag.to_string();
            b.add(&["-activate", &ps, "move: Magnitude", &mag_str]);
            RV::Undef
        }
        // ------------------------------------------------------ onTryMove (charge)
        MoveCbOp::ChargeTryMove => charge_try_move(b, dex, m, target, source, false, false),
        MoveCbOp::SkullBashTryMove => charge_try_move(b, dex, m, target, source, true, false),
        MoveCbOp::SolarBeamTryMove => charge_try_move(b, dex, m, target, source, false, true),
        // ---------------------------------------------------- onPrepareHit
        MoveCbOp::ChargePrepareHit => {
            // (target, source): source = the attacker
            let attacker = source.unwrap();
            RV::from_bool(b.poke(attacker).status != Status::Slp)
        }
        MoveCbOp::ProtectDetectEndurePrepareHit => {
            let user = tpoke.unwrap();
            if !b.queue_will_act() {
                return RV::False;
            }
            // #39 Castle PBS: first turn Protect/Detect/Endure also rolls 255/256.
            if b.is_castle() {
                let st = crate::cond_id!(dex, "stall").unwrap();
                if !b.poke(user).has_volatile(st) {
                    return RV::from_bool(b.prng.random_chance(255, 256));
                }
            }
            b.run_event(dex, &ev::StallMove, EvTarget::Poke(user), None, EffectHandle::None, None, false, false)
        }
        MoveCbOp::DestinyPerishPrepareHit => {
            let user = tpoke.unwrap();
            if b.sides[user.side as usize].pokemon_left == 1 {
                let name = dex.move_static(m).name.clone();
                b.hint(
                    &format!("In Pokemon Stadium 2, {name} fails if it is being used by your last Pokemon."),
                    false,
                );
                return RV::False;
            }
            RV::Undef
        }
        // ----------------------------------------------------------- onTry
        MoveCbOp::RestTry => {
            let user = tpoke.unwrap();
            if b.poke(user).hp < b.poke(user).maxhp {
                return RV::Undef;
            }
            let ps = b.poke_str(user);
            b.add(&["-fail", &ps]);
            RV::Null
        }
        MoveCbOp::SleepTalkSnoreTry => {
            let user = tpoke.unwrap();
            RV::from_bool(b.poke(user).status == Status::Slp)
        }
        MoveCbOp::NoopTry => RV::Undef, // gravity: no such pseudo-weather in gen2
        MoveCbOp::FalseTry => RV::False, // data constant `onTry: false`
        MoveCbOp::FutureSightTry => {
            let user = tpoke.unwrap();
            let foe = source.unwrap();
            if !b.add_slot_condition(dex, foe, "futuremove", Some(user), move_eff).truthy() {
                return RV::False;
            }
            // damage precompute on a synthetic 80 BP special '???' move
            let mut fake = get_active_move(dex, m);
            fake.base_power = 80;
            fake.category = Category::Special;
            fake.move_type = dex.known_types.unknown;
            fake.will_crit = Some(false);
            fake.damage = None;
            fake.cb_mask = crate::dex::CbMask::EMPTY;
            let damage = get_damage_synthetic(b, dex, user, foe, fake);
            let fm = crate::cond_id!(dex, "futuremove").unwrap();
            let loc = StateLoc::SlotCond(foe.side, 0, fm);
            if let Some(st) = b.state_at_mut(loc) {
                st.duration = Some(3);
                st.set(
                    crate::state::DK::Move,
                    crate::state::Scalar::MoveK(dex.moves.id("futuresight").unwrap()),
                );
                st.source = Some(user);
                st.future_damage = damage.map(|d| d as i16);
            }
            let ps = b.poke_str(user);
            b.add(&["-start", &ps, "Future Sight"]);
            RV::Null
        }
        // -------------------------------------------------------- onTryHit
        MoveCbOp::SubstituteTryHit => {
            let user = tpoke.unwrap();
            let sub = crate::cond_id!(dex, "substitute").unwrap();
            if b.poke(user).has_volatile(sub) {
                let ps = b.poke_str(user);
                b.add(&["-fail", &ps, "move: Substitute"]);
                return RV::Str(""); // NOT_FAIL
            }
            if b.poke(user).hp as f64 <= b.poke(user).maxhp as f64 / 4.0 || b.poke(user).maxhp == 1 {
                let ps = b.poke_str(user);
                b.add(&["-fail", &ps, "move: Substitute", "[weak]"]);
                return RV::Str(""); // NOT_FAIL
            }
            RV::Undef
        }
        MoveCbOp::CurseTryHit => {
            let user = source.unwrap();
            let t = tpoke.unwrap();
            if !b.poke(user).has_type(dex.known_types.ghost) {
                if let Some(am) = b.active_move.as_mut() {
                    am.volatile_status = None;
                    am.cb_mask.clear(dex.known.on_hit);
                    am.self_effect = Some(HitEffect {
                        boosts: SparseBoosts::from_slice(&[(4, -1), (0, 1), (1, 1)]),
                        ..Default::default()
                    });
                }
            } else {
                let has_vs = b.active_move.as_ref().map(|am| am.volatile_status.is_some()).unwrap_or(false);
                let curse = crate::cond_id!(dex, "curse").unwrap();
                if has_vs && b.poke(t).has_volatile(curse) {
                    return RV::False;
                }
            }
            RV::Undef
        }
        MoveCbOp::DisableTryHit => {
            let t = tpoke.unwrap();
            match b.poke(t).last_move {
                None => RV::False,
                Some(lm) if dex.moves.key(lm) == "struggle" => RV::False,
                _ => RV::Undef,
            }
        }
        MoveCbOp::ForesightTryHit => {
            let t = tpoke.unwrap();
            let fs = crate::cond_id!(dex, "foresight").unwrap();
            if b.poke(t).has_volatile(fs) {
                return RV::False;
            }
            RV::Undef
        }
        MoveCbOp::LockOnTryHit => {
            let t = tpoke.unwrap();
            let fs = crate::cond_id!(dex, "foresight").unwrap();
            let lo = crate::cond_id!(dex, "lockon").unwrap();
            if b.is_castle() {
                // #45 / §7-A.3 Castle PBS: check `user` (source) for existing `lockon`
                // anchored to target `t`, so re-Lock-On fails properly while a stale lock doesn't.
                if source.is_some_and(|u| {
                    b.poke(u)
                        .volatile(lo)
                        .is_some_and(|v| v.source == Some(t))
                }) {
                    return RV::False;
                }
                return RV::Undef;
            }
            if b.poke(t).has_volatile(fs) || b.poke(t).has_volatile(lo) {
                return RV::False;
            }
            RV::Undef
        }
        MoveCbOp::RoarTryHit => {
            for action in &b.queue {
                match &action.choice {
                    ActionKind::Move { .. } => return RV::False,
                    ActionKind::Switch { insta: false, .. } => return RV::False,
                    _ => {}
                }
            }
            RV::Undef
        }
        MoveCbOp::SplashTryHit => {
            b.add(&["-nothing"]);
            RV::Undef
        }
        MoveCbOp::SwaggerTryHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            if b.poke(t).boosts[stat_idx::ATK] >= 6
                || b.get_stat(dex, t, stat_idx::ATK, false, true, false) == 999
            {
                let ps = b.poke_str(user);
                b.add(&["-miss", &ps]);
                return RV::Null;
            }
            RV::Undef
        }
        MoveCbOp::SleepTalkTryHit => {
            let user = tpoke.unwrap();
            let cl = crate::cond_id!(dex, "choicelock");
            let en = crate::cond_id!(dex, "encore").unwrap();
            let locked = cl.map(|c| b.poke(user).has_volatile(c)).unwrap_or(false)
                || b.poke(user).has_volatile(en);
            RV::from_bool(!locked)
        }
        // --------------------------------------------------- onTryImmunity
        MoveCbOp::AttractTryImmunity => {
            let t = tpoke.unwrap();
            let s = source.unwrap();
            let tg = b.poke(t).gender;
            let sg = b.poke(s).gender;
            RV::from_bool((tg == Gender::M && sg == Gender::F) || (tg == Gender::F && sg == Gender::M))
        }
        MoveCbOp::DreamEaterTryImmunity => {
            let t = tpoke.unwrap();
            let sub = crate::cond_id!(dex, "substitute").unwrap();
            RV::from_bool(b.poke(t).status == Status::Slp && !b.poke(t).has_volatile(sub))
        }
        MoveCbOp::LeechSeedTryImmunity => {
            let t = tpoke.unwrap();
            RV::from_bool(!b.poke(t).has_type(dex.known_types.grass))
        }
        // ------------------------------------------------------ onMoveFail
        MoveCbOp::HighJumpKickMoveFail => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            if b.run_type_immunity(dex, t, dex.known_types.fighting) {
                let damage = {
                    let saved = b.active_move.clone();
                    let d = b.get_damage(dex, user, t, true);
                    b.active_move = saved;
                    d
                };
                let d = match damage {
                    DamageResult::Damage(d) => d,
                    DamageResult::Zero => 0.0,
                    _ => panic!("Couldn't get {} recoil", dex.moves.key(m)),
                };
                // #29 Castle PBS: Hi Jump Kick / Jump Kick miss recoil is floor(intended / 4)
                // ignoring target maxhp (PS is 1/8).
                let amount = if b.is_castle() {
                    clamp_int_range((d / 4.0).floor(), Some(1.0), None)
                } else {
                    clamp_int_range(d / 8.0, Some(1.0), None)
                };
                b.damage(dex, amount, Some(user), Some(user), DamageEffect::Effect(move_eff), false);
            }
            RV::Undef
        }
        MoveCbOp::OutrageMoveFail => {
            let user = source.unwrap();
            // #44 Castle PBS: Outrage/Thrash/Petal Dance called by Sleep Talk does not attach lockedmove.
            if b.is_castle()
                && b.active_move.as_ref().and_then(|am| am.source_effect)
                    == dex.known_moves.sleeptalk
            {
                return RV::Undef;
            }
            b.add_volatile(dex, user, "lockedmove", None, EffectHandle::None);
            if b.is_castle() {
                // Mark hit-1 as not having landed on any defender so hits 2..3 cannot be Countered.
                let lm = crate::cond_id!(dex, "lockedmove").unwrap();
                if let Some(vs) = b.poke_mut(user).volatile_mut(lm) {
                    if vs.get(crate::state::DK::TargetSlot).is_none() {
                        vs.set(crate::state::DK::TargetSlot, crate::state::Scalar::Slot(255, 255));
                    }
                }
            }
            RV::Undef
        }
        // ---------------------------------------------------------- onDamage
        MoveCbOp::FalseSwipeDamage => {
            let t = tpoke.unwrap();
            let damage = relay.as_num();
            let hp = b.poke(t).hp;
            if damage >= hp as f64 {
                if b.is_castle() {
                    // #53② Castle PBS: record pre-hit HP so Counter reflects `2 * old_hp = 2 * (dealt + 1)`.
                    if let Some(am) = b.active_move.as_mut() {
                        am.magnitude = Some(hp as i64);
                    }
                }
                return RV::Num(hp as f64 - 1.0);
            }
            RV::Undef
        }
        // ------------------------------------------------------ onHitField
        MoveCbOp::HazeHitField => {
            b.add(&["-clearallboost"]);
            for id in b.get_all_active(false) {
                b.poke_mut(id).boosts = [0; 7];
                // #20 / §7-A.3 Castle PBS: Haze does NOT clear Burn Atk halving or Paralysis Spe quartering.
                if !b.is_castle() {
                    b.remove_volatile(dex, id, "brnattackdrop");
                    b.remove_volatile(dex, id, "parspeeddrop");
                }
            }
            RV::Undef
        }
        MoveCbOp::PerishSongHitField => {
            let user = source.unwrap();
            let mut result = false;
            let mut message = false;
            for id in b.get_all_active(false) {
                let invuln = b.run_event(dex, &ev::Invulnerability, EvTarget::Poke(id), Some(user), move_eff, None, false, false);
                if invuln == RV::False {
                    let ss = b.poke_str(user);
                    let ts = b.poke_str(id);
                    b.add(&["-miss", &ss, &ts]);
                    result = true;
                } else if b.run_event(dex, &ev::TryHit, EvTarget::Poke(id), Some(user), move_eff, None, false, false) == RV::Null {
                    result = true;
                } else {
                    let ps_cond = crate::cond_id!(dex, "perishsong").unwrap();
                    if !b.poke(id).has_volatile(ps_cond) {
                        let ps_src = if b.is_castle() { Some(user) } else { None };
                        b.add_volatile(dex, id, "perishsong", ps_src, EffectHandle::None);
                        let ts = b.poke_str(id);
                        b.add(&["-start", &ts, "perish3", "[silent]"]);
                        result = true;
                        message = true;
                    }
                }
            }
            if !result {
                return RV::False;
            }
            if message {
                b.add(&["-fieldactivate", "move: Perish Song"]);
            }
            RV::Undef
        }
        // ------------------------------------------------------------ onHit
        MoveCbOp::SubstituteHit => {
            // base onHit: directDamage(target.maxhp / 4) — the sub's HP cost.
            let t = tpoke.unwrap();
            let maxhp = b.poke(t).maxhp as f64;
            b.direct_damage(dex, maxhp / 4.0, Some(t), None, EffectHandle::None);
            RV::Undef
        }
        MoveCbOp::BellyDrumHit => {
            let t = tpoke.unwrap();
            if b.is_castle() {
                // #41 Castle PBS: Belly Drum succeeds at `hp == floor(maxhp / 2)`, leaving 1 HP.
                let half = b.poke(t).maxhp / 2;
                let hp = b.poke(t).hp;
                if b.poke(t).boosts[stat_idx::ATK] >= 6 || hp < half || half <= 0 {
                    return RV::False;
                }
                let cost = if hp == half { (hp - 1).max(0) as f64 } else { half as f64 };
                if cost > 0.0 {
                    b.direct_damage(dex, cost, Some(t), None, EffectHandle::None);
                }
            } else {
                if b.poke(t).boosts[stat_idx::ATK] >= 6
                    || b.poke(t).hp as f64 <= b.poke(t).maxhp as f64 / 2.0
                {
                    return RV::False;
                }
                let maxhp = b.poke(t).maxhp as f64;
                b.direct_damage(dex, maxhp / 2.0, Some(t), None, EffectHandle::None);
            }
            // max-out atk in +2 steps, stopping when 999 is reached
            let original = b.poke(t).boosts[stat_idx::ATK];
            let mut current = original as i32;
            let mut loop_stage;
            while current < 6 {
                loop_stage = current;
                current += 1;
                if current < 6 {
                    current += 1;
                }
                b.poke_mut(t).boosts[stat_idx::ATK] = loop_stage as i8;
                if b.get_stat(dex, t, stat_idx::ATK, false, true, false) < 999 {
                    b.poke_mut(t).boosts[stat_idx::ATK] = current as i8;
                    continue;
                }
                b.poke_mut(t).boosts[stat_idx::ATK] = (current - 1) as i8;
                break;
            }
            let boosts = b.poke(t).boosts[stat_idx::ATK] - original;
            b.poke_mut(t).boosts[stat_idx::ATK] = original;
            b.boost(dex, &[(stat_idx::ATK, boosts)], None, None, EffectHandle::None);
            RV::Undef
        }
        MoveCbOp::ConversionHit => {
            let t = tpoke.unwrap();
            let mut possible: Vec<crate::dex::TypeId> = Vec::new();
            for slot in b.poke(t).move_slots {
                let ms = dex.move_static(slot.id);
                if dex.moves.key(slot.id) != "curse" && !b.poke(t).has_type(ms.move_type) {
                    possible.push(ms.move_type);
                }
            }
            if possible.is_empty() {
                return RV::False;
            }
            let ty = possible[b.prng.sample_index(possible.len())];
            b.set_type(t, crate::dex::TypeList::one(ty));
            let ts = b.poke_str(t);
            b.add(&["-start", &ts, "typechange", dex.type_name(ty)]);
            RV::Undef
        }
        MoveCbOp::Conversion2Hit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            let Some(last) = b.poke(t).last_move else { return RV::False };
            if b.is_castle() && Some(last) == dex.known_moves.curse {
                return RV::False;
            }
            let attack_type = if dex.moves.key(last) == "struggle" {
                dex.known_types.normal
            } else {
                dex.move_static(last).move_type
            };
            let mut possible: Vec<crate::dex::TypeId> = Vec::new();
            for ty in TYPE_NAMES {
                let Some(def) = dex.type_id(ty) else { continue };
                // damageTaken 2 (resist) or 3 (immune)
                if dex.eff(attack_type, def) == -1 || dex.type_immune(attack_type, def) {
                    possible.push(def);
                }
            }
            if possible.is_empty() {
                return RV::False;
            }
            let ty = possible[b.prng.sample_index(possible.len())];
            b.set_type(user, crate::dex::TypeList::one(ty));
            let us = b.poke_str(user);
            b.add(&["-start", &us, "typechange", dex.type_name(ty)]);
            RV::Undef
        }
        MoveCbOp::ProtectDetectEndureHit => {
            let t = tpoke.unwrap();
            b.add_volatile(dex, t, "stall", None, EffectHandle::None);
            RV::Undef
        }
        MoveCbOp::HealBellHit => {
            let user = source.unwrap();
            let us = b.poke_str(user);
            b.add(&["-cureteam", &us, "[from] move: Heal Bell"]);
            let side_n = user.side as usize;
            let party = b.sides[side_n].party.clone();
            for slot in party {
                let id = PokeId { side: user.side, slot };
                b.pokemon_clear_status(dex, id);
                // #14 Castle PBS: Heal Bell resets Toxic counter (`residualdmg`) completely (Probe 12B).
                if b.is_castle() {
                    b.remove_volatile(dex, id, "residualdmg");
                }
            }
            RV::Undef
        }
        MoveCbOp::LockOnHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            b.add_volatile(dex, user, "lockon", Some(t), EffectHandle::None);
            if b.is_castle() {
                // #45② Castle PBS: Lock-On / Mind Reader persists across non-attack turns (no EOT expiry).
                let lo = crate::cond_id!(dex, "lockon").unwrap();
                if let Some(vs) = b.poke_mut(user).volatile_mut(lo) {
                    vs.duration = None;
                }
            }
            let us = b.poke_str(user);
            let of = format!("[of] {}", b.poke_str(t));
            let name = format!("move: {}", dex.move_static(m).name);
            b.add(&["-activate", &us, &name, &of]);
            RV::Undef
        }
        MoveCbOp::MeanLookHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            b.add_volatile_linked(dex, t, "trapped", Some(user), move_eff, "trapper")
        }
        MoveCbOp::MetronomeHit => {
            let user = tpoke.unwrap();
            // #47② Castle PBS: 240 choices with 1/240 `???????` miss.
            if b.is_castle() && b.prng.random_chance(1, 240) {
                let us = b.poke_str(user);
                b.add(&["-miss", &us]);
                return RV::Undef;
            }
            let own: Vec<MoveId> = b.poke(user).move_slots.iter().map(|s| s.id).collect();
            let mut pool: Vec<(i32, MoveId)> = Vec::new();
            for i in 0..dex.moves.len() {
                let mid = MoveId(i as u16);
                let md = dex.moves.get(mid);
                if md.flags.contains_key("metronome") && !own.contains(&mid) {
                    pool.push((md.num, mid));
                }
            }
            pool.sort_by_key(|(num, _)| *num);
            if pool.is_empty() {
                return RV::False;
            }
            let pick = pool[b.prng.sample_index(pool.len())].1;
            let saved = (b.active_move.take(), b.active_pokemon, b.active_target);
            b.use_move(dex, pick, user, None, None);
            b.active_move = saved.0;
            b.active_pokemon = saved.1;
            b.active_target = saved.2;
            RV::Undef
        }
        MoveCbOp::MimicHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            let sub = crate::cond_id!(dex, "substitute").unwrap();
            if b.poke(user).transformed || b.poke(t).last_move.is_none() || b.poke(t).has_volatile(sub)
            {
                return RV::False;
            }
            let last = b.poke(t).last_move.unwrap();
            let user_moves: Vec<MoveId> = b.poke(user).move_slots.iter().map(|s| s.id).collect();
            if dex.move_static(last).has_flag(dex, "failmimic") || user_moves.contains(&last) {
                return RV::False;
            }
            let mimic_id = dex.moves.id("mimic").unwrap();
            let Some(idx) = b.poke(user).move_slots.iter().position(|s| s.id == mimic_id) else {
                return RV::False;
            };
            let ms = dex.move_static(last);
            let pp_ups = if ms.no_pp_boosts { 0 } else { 3 };
            let mut maxpp = ms.pp * (5 + pp_ups) / 5;
            if ms.pp == 40 && !b.is_castle() {
                maxpp -= pp_ups;
            }
            // #54④ Castle PBS: Mimic copied move PP = `5 + mimic_pp_ups` (`8` at max PP Up, Probe 10E).
            let copied_pp = if b.is_castle() {
                let mimic_base_pp = dex.move_static(mimic_id).pp;
                let mimic_maxpp = b.poke(user).move_slots[idx].maxpp;
                let mimic_pp_ups = if mimic_base_pp > 0 {
                    ((mimic_maxpp * 5) / mimic_base_pp - 5).clamp(0, 3)
                } else {
                    0
                };
                (5 + mimic_pp_ups).min(maxpp)
            } else {
                ms.pp.min(5)
            };
            b.poke_mut(user).move_slots[idx] = MoveSlot {
                id: last,
                pp: copied_pp,
                maxpp,
                disabled: false,
                used: false,
                shared: false,
            };
            let us = b.poke_str(user);
            let name = ms.name.clone();
            b.add(&["-activate", &us, "move: Mimic", &name]);
            RV::Undef
        }
        MoveCbOp::MirrorMoveHit => {
            let user = tpoke.unwrap();
            const NO_MIRROR: [&str; 6] =
                ["metronome", "mimic", "mirrormove", "sketch", "sleeptalk", "transform"];
            let Some(foe) = b.active_id(1 - user.side as usize) else { return RV::False };
            let Some(last) = b.poke(foe).last_move else { return RV::False };
            let last_key = dex.moves.key(last);
            let own: Vec<MoveId> = b.poke(user).move_slots.iter().map(|s| s.id).collect();
            if NO_MIRROR.contains(&last_key) || own.contains(&last) {
                return RV::False;
            }
            let saved = (b.active_move.take(), b.active_pokemon, b.active_target);
            b.use_move(dex, last, user, None, None);
            b.active_move = saved.0;
            b.active_pokemon = saved.1;
            b.active_target = saved.2;
            RV::Undef
        }
        MoveCbOp::MoonlightHit => {
            let t = tpoke.unwrap();
            let w = b.effective_weather(t);
            let amount = if w.is_some() && w == crate::cond_id!(dex, "sunnyday") {
                b.poke(t).maxhp as f64
            } else if w.is_some()
                && (w == crate::cond_id!(dex, "raindance") || w == crate::cond_id!(dex, "sandstorm"))
            {
                b.poke(t).base_maxhp as f64 / 4.0
            } else {
                b.poke(t).base_maxhp as f64 / 2.0
            };
            b.heal(dex, amount, None, None, super::dmg::HealEffect::Effect(EffectHandle::None));
            RV::Undef
        }
        MoveCbOp::PainSplitHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            let target_hp = b.poke(t).hp;
            let average = ((target_hp + b.poke(user).hp) / 2).max(1);
            let target_change = target_hp - average;
            b.set_hp(t, (b.poke(t).hp - target_change) as f64);
            let ts = b.poke_str(t);
            let (secret, shared) = b.get_health(t);
            let side_id = format!("p{}", t.side + 1);
            b.add_split(
                &side_id,
                &["-sethp", &ts, &secret, "[from] move: Pain Split", "[silent]"],
                &["-sethp", &ts, &shared, "[from] move: Pain Split", "[silent]"],
            );
            b.set_hp(user, average as f64);
            let us = b.poke_str(user);
            let (secret, shared) = b.get_health(user);
            let side_id = format!("p{}", user.side + 1);
            b.add_split(
                &side_id,
                &["-sethp", &us, &secret, "[from] move: Pain Split"],
                &["-sethp", &us, &shared, "[from] move: Pain Split"],
            );
            RV::Undef
        }
        MoveCbOp::PayDayHit => {
            b.add(&["-fieldactivate", "move: Pay Day"]);
            RV::Undef
        }
        MoveCbOp::PsychUpHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            let boosts = b.poke(t).boosts;
            // #46 Castle PBS: Psych Up fails if target has all 0 boosts (Probe 8C).
            if b.is_castle() && boosts == [0; 7] {
                return RV::False;
            }
            b.poke_mut(user).boosts = boosts;
            let us = b.poke_str(user);
            let ts = b.poke_str(t);
            b.add(&["-copyboost", &us, &ts, "[from] move: Psych Up"]);
            RV::Undef
        }
        MoveCbOp::RestHit => {
            let t = tpoke.unwrap();
            if b.poke(t).status != Status::Slp {
                if !b.set_status(dex, t, "slp", source, move_eff, false).truthy() {
                    return RV::Undef;
                }
            } else {
                let ts = b.poke_str(t);
                b.add(&["-status", &ts, "slp", "[from] move: Rest"]);
            }
            {
                let p = b.poke_mut(t);
                p.status_state.set_int(crate::state::DK::Time, 3);
                p.status_state.set_int(crate::state::DK::StartTime, 3);
                p.status_state.source = Some(t);
            }
            let maxhp = b.poke(t).maxhp as f64;
            b.heal(dex, maxhp, None, None, super::dmg::HealEffect::Effect(EffectHandle::None));
            RV::Undef
        }
        MoveCbOp::SketchHit => {
            if !b.is_castle() {
                b.add(&["-nothing"]);
                return RV::Undef;
            }
            // #54④ Castle PBS: Sketch succeeds in PvP (and bypasses Substitute, Probe 12D1),
            // failing if either user or target is transformed.
            let t = tpoke.unwrap();
            let user = source.unwrap();
            if b.poke(user).transformed || b.poke(t).transformed {
                return RV::False;
            }
            let Some(last) = b.poke(t).last_move else { return RV::False };
            let last_key = dex.moves.key(last);
            if dex.move_static(last).has_flag(dex, "nosketch")
                || matches!(
                    last_key,
                    "struggle"
                        | "selfdestruct"
                        | "explosion"
                        | "metronome"
                        | "mimic"
                        | "mirrormove"
                        | "sleeptalk"
                        | "transform"
                        | "sketch"
                )
            {
                return RV::False;
            }
            if b.poke(user).move_slots.iter().any(|s| s.id == last) {
                return RV::False;
            }
            let sketch_id = dex.known_moves.sketch.unwrap();
            let Some(idx) = b.poke(user).move_slots.iter().position(|s| s.id == sketch_id) else {
                return RV::False;
            };
            let ms = dex.move_static(last);
            let pp_ups = if ms.no_pp_boosts { 0 } else { 3 };
            let maxpp = ms.pp * (5 + pp_ups) / 5; // Castle PP40+3 = 64
            let new_slot = MoveSlot {
                id: last,
                pp: maxpp,
                maxpp,
                disabled: false,
                used: false,
                shared: true,
            };
            b.poke_mut(user).move_slots[idx] = new_slot;
            if let Some(base) = b.poke_mut(user).base_move_slots.iter_mut().find(|s| s.id == sketch_id) {
                *base = new_slot;
            }
            let us = b.poke_str(user);
            let name = ms.name.clone();
            b.add(&["-activate", &us, "move: Sketch", &name]);
            RV::Undef
        }
        MoveCbOp::SleepTalkHit => {
            let user = tpoke.unwrap();
            // #39 Castle PBS: Sleep Talk resets Protect/Detect/Endure stall counter.
            if b.is_castle() {
                b.remove_volatile(dex, user, "stall");
            }
            let mut moves: Vec<MoveId> = Vec::new();
            for slot in &b.poke(user).move_slots {
                let ms = dex.move_static(slot.id);
                if !ms.has_flag(dex, "nosleeptalk") && !ms.has_flag(dex, "charge") {
                    moves.push(slot.id);
                }
            }
            if moves.is_empty() {
                return RV::False;
            }
            let pick = moves[b.prng.sample_index(moves.len())];
            let saved = (b.active_move.take(), b.active_pokemon, b.active_target);
            b.use_move(dex, pick, user, None, None);
            b.active_move = saved.0;
            b.active_pokemon = saved.1;
            b.active_target = saved.2;
            RV::Undef
        }
        MoveCbOp::SpiteHit => {
            let t = tpoke.unwrap();
            let roll = b.prng.random_range(2, 6) as i32;
            if let Some(last) = b.poke(t).last_move {
                if b.deduct_pp(t, last, roll) != 0 {
                    let ts = b.poke_str(t);
                    let move_key = dex.moves.key(last).to_string();
                    let roll_str = roll.to_string();
                    b.add(&["-activate", &ts, "move: Spite", &move_key, &roll_str]);
                    return RV::Undef;
                }
            }
            RV::False
        }
        MoveCbOp::TransformHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            RV::from_bool(b.transform_into(dex, user, t))
        }
        MoveCbOp::TriAttackHit => {
            const STATUSES: [&str; 3] = ["par", "frz", "brn"];
            let pick = STATUSES[b.prng.sample_index(3)];
            if let Some(am) = b.active_move.as_mut() {
                am.status_roll = Some(pick);
            }
            RV::Undef
        }
        MoveCbOp::BatonPassHit => {
            let t = tpoke.unwrap();
            if !b.can_switch(t.side) {
                b.attr_last_move(&["[still]"]);
                let ts = b.poke_str(t);
                b.add(&["-fail", &ts]);
                return RV::Str(""); // NOT_FAIL
            }
            RV::Undef
        }
        MoveCbOp::FuryCutterHit => {
            let user = source.unwrap();
            b.add_volatile(dex, user, "furycutter", None, EffectHandle::None);
            RV::Undef
        }
        MoveCbOp::CurseHit => {
            let user = source.unwrap();
            let maxhp = b.poke(user).maxhp as f64;
            b.direct_damage(dex, maxhp / 2.0, Some(user), Some(user), EffectHandle::None);
            RV::Undef
        }
        // ----------------------------------------------- sub-block onHit
        MoveCbOp::ThiefSecondaryOnHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            if b.poke(user).item.is_some() {
                return RV::Undef;
            }
            let Some(item) = b.take_item(dex, t, Some(user)) else { return RV::Undef };
            if !b.set_item(dex, user, item) {
                b.poke_mut(t).item = Some(item);
                b.refresh_poke_mask(dex, t);
                return RV::Undef;
            }
            let us = b.poke_str(user);
            let item_name = dex.items.get(item).name.clone();
            let of = format!("[of] {}", b.poke_str(t));
            b.add(&["-item", &us, &item_name, "[from] move: Thief", &of]);
            RV::Undef
        }
        MoveCbOp::TriAttackSecondaryOnHit => {
            let t = tpoke.unwrap();
            let user = source.unwrap();
            let roll = b.active_move.as_ref().and_then(|am| am.status_roll);
            if let Some(status) = roll {
                b.try_set_status(dex, t, status, Some(user), EffectHandle::None);
            }
            RV::Undef
        }
        MoveCbOp::RapidSpinSelfOnHit => {
            let user = tpoke.unwrap();
            rapid_spin_cleanup(b, dex, user);
            RV::Undef
        }
        MoveCbOp::BatonPassSelfOnHit => {
            let user = tpoke.unwrap();
            b.poke_mut(user).skip_before_switch_out = true;
            RV::Undef
        }
        MoveCbOp::RapidSpinAfterHit => {
            let user = source.unwrap();
            rapid_spin_cleanup(b, dex, user);
            RV::Undef
        }
        MoveCbOp::RolloutAfterMove => {
            // rolloutstorage transfer: hitCount==5 && contactHitCount<5 is
            // unreachable in gen2 (both counters increment together).
            RV::Undef
        }
        MoveCbOp::Unported => unreachable!("unported move callback checked by caller"),
    }
}

/// futuremove.onEnd — Future Sight's delayed hit. Runs the MODERN
/// trySpreadMoveHit pipeline (gen4 hitStep overrides) against the stored
/// fixed damage; see reference/merged-conditions.txt futuremove + PS
/// sim/battle-actions.ts.
pub fn resolve_future_move(b: &mut Battle, dex: &Dex, state: StateLoc, target: PokeId) {
    let (source, damage) = {
        let Some(st) = b.state_at(state) else { return };
        (st.source, st.future_damage)
    };
    let Some(source) = source else { return };
    if b.poke(target).fainted || target == source {
        let what = if b.poke(target).fainted { "fainted" } else { "the user" };
        b.hint(&format!("Future Sight did not hit because the target is {what}."), false);
        return;
    }
    let ts = b.poke_str(target);
    b.add(&["-end", &ts, "move: Future Sight"]);
    b.remove_volatile(dex, target, "protect");
    b.remove_volatile(dex, target, "endure");

    let fs_id = dex.moves.id("futuresight").unwrap();
    let mut mv = get_active_move(dex, fs_id);
    mv.accuracy = Accuracy::Pct(90);
    mv.base_power = 0;
    mv.damage = Some(crate::dex::FixedDamage::Amount(damage.unwrap_or(0) as i32));
    mv.category = Category::Special;
    mv.move_type = dex.known_types.unknown;
    mv.will_crit = None;
    mv.crit_ratio = 0;
    mv.secondaries = smallvec::SmallVec::new();
    mv.self_effect = None;
    mv.volatile_status = None;
    mv.flags = dex.flag_bit("metronome") | dex.flag_bit("futuremove");
    mv.cb_mask = crate::dex::CbMask::EMPTY;
    mv.ignore_immunity = false;
    let move_eff = EffectHandle::MoveEff(fs_id);

    b.set_active_move(mv, Some(source), Some(target));
    // singleEvent Try / PrepareHit: no callbacks on the hit move.
    let prep = b.run_event(dex, &ev::PrepareHit, EvTarget::Poke(source), Some(target), move_eff, None, false, false);
    if !prep.truthy() {
        if prep == RV::False {
            let ss = b.poke_str(source);
            b.add(&["-fail", &ss]);
            b.attr_last_move(&["[still]"]);
        }
        b.clear_active_move(true);
        return;
    }
    'steps: {
        // 0. Invulnerability (gen4 override)
        let invuln = b.run_event(dex, &ev::Invulnerability, EvTarget::Poke(target), Some(source), move_eff, None, false, false);
        if invuln == RV::False {
            b.attr_last_move(&["[miss]"]);
            let ss = b.poke_str(source);
            let ts = b.poke_str(target);
            b.add(&["-miss", &ss, &ts]);
            break 'steps;
        }
        // 1. type immunity: '???' — always passes.
        // 2. TryHit event
        let tryhit = b.run_event(dex, &ev::TryHit, EvTarget::Poke(target), Some(source), move_eff, None, false, false);
        if !tryhit.truthy() {
            if tryhit == RV::False {
                let ss = b.poke_str(source);
                b.add(&["-fail", &ss]);
                b.attr_last_move(&["[still]"]);
            }
            break 'steps;
        }
        // 3. TryImmunity single: none.
        // 4. accuracy: Castle PBS uses 256-denom rational accuracy + Foresight acc < eva +
        // BrightPowder -20/256 (#54③); PS uses the gen4 override (boost tables, modern d100 roll).
        let hit = if b.is_castle() {
            let fs_cond = crate::cond_id!(dex, "foresight");
            let has_foresight = fs_cond.is_some_and(|c| b.poke(target).has_volatile(c));
            let has_bp = b.poke(target).item.is_some()
                && b.poke(target).item == dex.known_items.brightpowder;
            let acc = crate::compact::lookup_accuracy_threshold_castle(
                90,
                b.poke(source).boosts[stat_idx::ACC],
                b.poke(target).boosts[stat_idx::EVA],
                false,
                false,
                has_foresight,
                has_bp,
            );
            let acc_rv = b.run_event(
                dex,
                &ev::Accuracy,
                EvTarget::Poke(target),
                Some(source),
                move_eff,
                Some(RV::Num(acc as f64)),
                false,
                false,
            );
            match acc_rv {
                RV::True => true,
                RV::Num(a) => a >= 255.0 || b.prng.random_chance(a.max(0.0) as u32, 256),
                _ => false,
            }
        } else {
            const BOOST_TABLE: [f64; 7] = [1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0, 7.0 / 3.0, 8.0 / 3.0, 3.0];
            let mut accuracy = 90.0f64;
            {
                let acc_boost = b.poke(source).boosts[stat_idx::ACC].clamp(-6, 6);
                if acc_boost > 0 {
                    accuracy *= BOOST_TABLE[acc_boost as usize];
                } else {
                    accuracy /= BOOST_TABLE[(-acc_boost) as usize];
                }
                // evasion (foresight zeroes positive evasion)
                let mut eva = b.poke(target).boosts[stat_idx::EVA].clamp(-6, 6);
                let fs_cond = crate::cond_id!(dex, "foresight").unwrap();
                if eva > 0 && b.poke(target).has_volatile(fs_cond) {
                    eva = 0;
                }
                if eva > 0 {
                    accuracy /= BOOST_TABLE[eva as usize];
                } else if eva < 0 {
                    accuracy *= BOOST_TABLE[(-eva) as usize];
                }
            }
            let rv = b.run_event(
                dex,
                &ev::ModifyAccuracy,
                EvTarget::Poke(target),
                Some(source),
                move_eff,
                Some(RV::Num(accuracy)),
                false,
                false,
            );
            accuracy = rv.as_num();
            let acc_rv = b.run_event(
                dex,
                &ev::Accuracy,
                EvTarget::Poke(target),
                Some(source),
                move_eff,
                Some(RV::Num(accuracy)),
                false,
                false,
            );
            match acc_rv {
                RV::True => true,
                RV::Num(a) => b.prng.chance_percent(a),
                _ => false,
            }
        };
        if !hit {
            b.attr_last_move(&["[miss]"]);
            let ss = b.poke_str(source);
            let ts = b.poke_str(target);
            b.add(&["-miss", &ss, &ts]);
            break 'steps;
        }
        // 7. move hit loop (single hit)
        b.active_move.as_mut().unwrap().total_damage = Some(0);
        b.poke_mut(source).last_damage = 0;
        b.active_move.as_mut().unwrap().hit = 1;
        b.active_move.as_mut().unwrap().last_hit = true;
        // spreadMoveHit: TryPrimaryHit (substitute), getDamage, spreadDamage,
        // Hit event; no self/secondaries/forceSwitch.
        let mut cur_target = Some(target);
        let rv = b.run_event(dex, &ev::TryPrimaryHit, EvTarget::Poke(target), Some(source), move_eff, None, false, false);
        if !rv.truthy() {
            cur_target = None;
        }
        let mut dealt: Option<f64> = None;
        if let Some(t) = cur_target {
            let calc = b.get_damage(dex, source, t, false);
            if let DamageResult::Damage(d) = calc {
                dealt = b.damage(dex, d, Some(t), Some(source), DamageEffect::Effect(move_eff), false);
            }
            b.run_event(dex, &ev::Hit, EvTarget::Poke(t), Some(source), move_eff, None, false, false);
            if let Some(d) = dealt {
                let am = b.active_move.as_mut().unwrap();
                am.total_damage = Some(am.total_damage.unwrap_or(0) + d as i64);
                // gen < 5 DamagingHit: no handlers in this format.
            }
        }
        b.each_event(dex, &ev::Update, None);
        b.faint_messages(dex, false);
        if b.ended {
            b.clear_active_move(true);
            return;
        }
        if cur_target.is_some() {
            b.got_attacked(target, Some(fs_id), dealt, source);
        }
        if dealt.is_some() {
            b.each_event(dex, &ev::Update, None);
            b.single_event(dex, &ev::AfterMoveSecondary, move_eff, StateLoc::None, EvTarget::Poke(target), Some(source), move_eff, None);
            b.run_event(dex, &ev::AfterMoveSecondary, EvTarget::Poke(target), Some(source), move_eff, None, false, false);
        }
    }
    b.clear_active_move(true);
    // checkWin()
    if !b.ended {
        if b.sides[0].pokemon_left == 0 {
            b.win(Some(1));
        } else if b.sides[1].pokemon_left == 0 {
            b.win(Some(0));
        }
    }
}

/// Rapid Spin's hazard/leech-seed/trap cleanup (onAfterHit + self.onHit run
/// the same code; the second invocation is a silent no-op).
fn rapid_spin_cleanup(b: &mut Battle, dex: &Dex, pokemon: PokeId) {
    if b.remove_volatile(dex, pokemon, "leechseed") {
        let ps = b.poke_str(pokemon);
        let of = format!("[of] {ps}");
        b.add(&["-end", &ps, "Leech Seed", "[from] move: Rapid Spin", &of]);
    }
    if let Some(spikes) = crate::cond_id!(dex, "spikes") {
        if b.remove_side_condition(dex, pokemon.side, spikes) {
            let side_str = b.side_str(pokemon.side);
            let of = format!("[of] {}", b.poke_str(pokemon));
            b.add(&["-sideend", &side_str, "Spikes", "[from] move: Rapid Spin", &of]);
        }
    }
    let pt = crate::cond_id!(dex, "partiallytrapped").unwrap();
    if b.poke(pokemon).has_volatile(pt) {
        b.remove_volatile(dex, pokemon, "partiallytrapped");
    }
}

impl Battle {
    pub fn set_active_move(&mut self, mv: ActiveMove, pokemon: Option<PokeId>, target: Option<PokeId>) {
        self.active_move = Some(mv);
        self.active_pokemon = pokemon;
        self.active_target = target.or(pokemon);
    }

    pub fn clear_active_move(&mut self, failed: bool) {
        if let Some(am) = &self.active_move {
            if !failed {
                self.last_move_id = am.id;
            }
            self.active_move = None;
            self.active_pokemon = None;
            self.active_target = None;
        }
    }

    // ----------------------------------------------------------- targeting

    /// battle.getRandomTarget (singles).
    pub fn get_random_target(&self, mv_target: &str, pokemon: PokeId) -> Option<PokeId> {
        match mv_target {
            "self" | "all" | "allySide" | "allyTeam" | "adjacentAllyOrSelf" => Some(pokemon),
            "adjacentAlly" => None,
            _ => self.active_id(1 - pokemon.side as usize),
        }
    }

    /// battle.validTargetLoc (singles slice).
    pub fn valid_target_loc(&self, target_loc: i8, _source: PokeId, target_type: &str) -> bool {
        if target_loc == 0 {
            return true;
        }
        if target_loc.abs() > 1 {
            return false;
        }
        let is_self = target_loc == -1;
        let is_foe = target_loc == 1;
        // singles: adjacency = the foe slot only (|loc| == 1, loc != selfLoc);
        // selfLoc is -1, so isAdjacent === (targetLoc == 1).
        let is_adjacent = is_foe;
        match target_type {
            "randomNormal" | "scripted" | "normal" => is_adjacent,
            "adjacentAlly" => is_adjacent && !is_foe,
            "adjacentAllyOrSelf" => (is_adjacent && !is_foe) || is_self,
            "adjacentFoe" => is_adjacent && is_foe,
            "any" => !is_self,
            _ => false,
        }
    }

    /// battle.getTarget.
    pub fn get_target(&self, dex: &Dex, mv: &ActiveMove, pokemon: PokeId, target_loc: i8) -> Option<PokeId> {
        // Fails if the target is the user and the move can't target its own position
        let self_loc = -1i8;
        if matches!(mv.target, "adjacentAlly" | "any" | "normal")
            && target_loc == self_loc
            && !self.has_twoturn_volatile(dex, pokemon)
        {
            if mv.has_flag(dex, "futuremove") {
                return Some(pokemon);
            }
            return self.get_random_target(&mv.target, pokemon);
        }
        if mv.target != "randomNormal" && self.valid_target_loc(target_loc, pokemon, &mv.target) {
            let target = if target_loc == 1 {
                self.active_id(1 - pokemon.side as usize)
            } else {
                self.active_id(pokemon.side as usize)
            };
            if let Some(t) = target {
                if self.poke(t).fainted {
                    if t.side == pokemon.side {
                        // fainted ally: attack shouldn't retarget
                        return Some(t);
                    }
                } else {
                    return Some(t);
                }
            }
        }
        self.get_random_target(&mv.target, pokemon)
    }

    fn has_twoturn_volatile(&self, dex: &Dex, pokemon: PokeId) -> bool {
        // twoturnmove / iceball / rollout volatiles — ids live in the state bag.
        let tt = crate::cond_id!(dex, "twoturnmove");
        let ib = crate::cond_id!(dex, "iceball");
        let ro = crate::cond_id!(dex, "rollout");
        self.poke(pokemon).volatiles.iter().any(|(_, st)| {
            let c = st.id.cond();
            c.is_some() && (c == tt || c == ib || c == ro)
        })
    }

    // ------------------------------------------------------------ runMove

    /// gen2 actions.runMove.
    pub fn run_move(
        &mut self,
        dex: &Dex,
        move_id: MoveId,
        pokemon: PokeId,
        target_loc: i8,
        source_effect: Option<MoveId>,
    ) {
        let mut mv = get_active_move(dex, move_id);
        let mut target = self.get_target(dex, &mv, pokemon, target_loc);
        if source_effect.is_none() && dex.moves.key(move_id) != "struggle" {
            let changed = self.run_event(
                dex,
                &ev::OverrideAction,
                EvTarget::Poke(pokemon),
                target,
                EffectHandle::MoveEff(move_id),
                None,
                false,
                false,
            );
            if let RV::Str(new_id) = changed {
                if let Some(nm) = dex.moves.id(&new_id) {
                    mv = get_active_move(dex, nm);
                    target = self.get_random_target(&mv.target, pokemon);
                }
            }
        }
        // everything below acts on the (possibly overridden) move
        let move_id = mv.id.unwrap();
        if target.is_none() {
            target = self.get_random_target(&mv.target, pokemon);
        }

        let move_eff = EffectHandle::MoveEff(mv.id.unwrap());
        self.set_active_move(mv, Some(pokemon), target);

        if self.poke(pokemon).move_this_turn.is_some() {
            // already moved — sanity path
            self.clear_active_move(true);
            return;
        }
        // #36② Castle PBS: if first-mover Spite zeroed this selected move's PP mid-turn,
        // Mystery Berry triggers right before BeforeMove (even if immobilized afterwards).
        if self.is_castle() && self.poke(pokemon).item == dex.known_items.mysteryberry {
            if let Some(idx) = self
                .poke(pokemon)
                .move_slots
                .iter()
                .position(|s| s.id == move_id && s.pp == 0)
            {
                self.castle_eat_mystery_berry_at(dex, pokemon, idx);
            }
        }
        let before = self.run_event(
            dex,
            &ev::BeforeMove,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
            false,
            false,
        );
        if !before.truthy() {
            self.run_event(dex, &ev::MoveAborted, EvTarget::Poke(pokemon), target, move_eff, None, false, false);
            self.clear_active_move(true);
            if self.is_castle() {
                // #32② Castle PBS: if first-mover used Rest holding Mint/Miracle Berry and
                // second-mover was immobilized, foe eats its berry before AfterMoveSelf.
                if let Some(foe) = self.active_id(1 - pokemon.side as usize) {
                    self.castle_check_immediate_status_berry(dex, foe);
                }
            }
            // This is only run for sleep and fully paralysed.
            self.run_event(dex, &ev::AfterMoveSelf, EvTarget::Poke(pokemon), target, move_eff, None, false, false);
            if self.is_castle() && !self.poke(pokemon).fainted && self.poke(pokemon).hp > 0 {
                self.castle_partially_trapped_after_move_self(dex, pokemon);
            }
            return;
        }
        // beforeMoveCallback (bide)
        if active_move_has_callback(self, dex, move_id, dex.known.before_move_callback)
            && before_move_callback(self, dex, move_id, pokemon, target)
        {
            self.clear_active_move(true);
            if self.is_castle() {
                if let Some(foe) = self.active_id(1 - pokemon.side as usize) {
                    self.castle_check_immediate_status_berry(dex, foe);
                }
            }
            return;
        }
        self.poke_mut(pokemon).last_damage = 0;
        let locked = self.get_locked_move(dex, pokemon).or_else(|| self.get_semi_locked_move(dex, pokemon));
        if locked.is_none() {
            let deducted = self.deduct_pp(pokemon, move_id, 1);
            if deducted == 0 && dex.moves.key(move_id) != "struggle" {
                let ps = self.poke_str(pokemon);
                let move_name = dex.move_static(move_id).name.clone();
                self.add(&["cant", &ps, "nopp", &move_name]);
                self.clear_active_move(true);
                if self.is_castle() {
                    if let Some(foe) = self.active_id(1 - pokemon.side as usize) {
                        self.castle_check_immediate_status_berry(dex, foe);
                    }
                }
                return;
            }
        }
        self.move_used(dex, pokemon, move_id, None);
        self.use_move(dex, move_id, pokemon, target, source_effect);
        if self.ended {
            return;
        }
        self.single_event(
            dex,
            &ev::AfterMove,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
        );
        if self.is_castle() {
            // #44 Castle PBS: Outrage/Thrash/Petal Dance confuses immediately after the
            // final turn's self-action (before opponent moves), blocked by Safeguard;
            // silently strip lockedmove without confusion if sleeping or Struggle was used.
            if !self.poke(pokemon).fainted && self.poke(pokemon).hp > 0 {
                if let Some(lm_cond) = crate::cond_id!(dex, "lockedmove") {
                    if self.poke(pokemon).has_volatile(lm_cond) {
                        let is_struggle = self
                            .poke(pokemon)
                            .last_move
                            .is_some_and(|lm| Some(lm) == dex.known_moves.struggle);
                        if self.poke(pokemon).status == Status::Slp || is_struggle {
                            self.poke_mut(pokemon).volatiles.retain(|(k, _)| *k != lm_cond);
                            self.refresh_poke_mask(dex, pokemon);
                        } else {
                            let expired = if let Some(vs) = self.poke_mut(pokemon).volatile_mut(lm_cond) {
                                if let Some(d) = vs.duration {
                                    if d > 0 {
                                        vs.duration = Some(d - 1);
                                        d - 1 == 0
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if expired {
                                self.remove_volatile_id(dex, pokemon, lm_cond);
                            }
                        }
                    }
                }
            }
            // #32①② Castle PBS: foe eats Mint/Miracle/status berry immediately after move
            // (and before actor's AfterMoveSelf poison/burn).
            if let Some(foe) = self.active_id(1 - pokemon.side as usize) {
                self.castle_check_immediate_status_berry(dex, foe);
            }
        }
        // gen2: if !move.selfSwitch && foe active has hp → AfterMoveSelf
        let move_self_switch = dex.move_static(move_id).self_switch.is_some();
        let foe_hp = self
            .active_id(1 - pokemon.side as usize)
            .map(|f| self.poke(f).hp > 0)
            .unwrap_or(false);
        if !move_self_switch && foe_hp {
            self.run_event(dex, &ev::AfterMoveSelf, EvTarget::Poke(pokemon), target, move_eff, None, false, false);
            // #6 Castle PBS: Wrap/Bind/Fire Spin/Clamp/Whirlpool tick in AfterMoveSelf
            // (right after poison/burn/leech seed, before opponent acts — Probe 6 + 12I).
            if self.is_castle() && !self.poke(pokemon).fainted && self.poke(pokemon).hp > 0 {
                self.castle_partially_trapped_after_move_self(dex, pokemon);
            }
        }
    }

    /// #6 Castle PBS: `partiallytrapped` (Bind/Wrap/Clamp/Fire Spin/Whirlpool) ticks
    /// 1/16 maxhp in `AfterMoveSelf` rather than EOT.
    fn castle_partially_trapped_after_move_self(&mut self, dex: &Dex, pokemon: PokeId) {
        let Some(pt) = crate::cond_id!(dex, "partiallytrapped") else { return };
        if !self.poke(pokemon).has_volatile(pt) {
            return;
        }
        let (trapper, divisor, src_move, dur) = {
            let st = self.poke(pokemon).volatile(pt).unwrap();
            (
                st.source,
                st.get_int(crate::state::DK::BoundDivisor).max(1),
                st.source_effect,
                st.duration,
            )
        };
        let trapper_gone = match trapper {
            Some(tr_id) => {
                let tp = self.poke(tr_id);
                !tp.is_active || tp.hp <= 0
            }
            None => true,
        };
        if trapper_gone {
            self.poke_mut(pokemon).volatiles.retain(|(k, _)| *k != pt);
            self.refresh_poke_mask(dex, pokemon);
            return;
        }
        if let Some(d) = dur {
            if d <= 1 {
                self.remove_volatile_id(dex, pokemon, pt);
                return;
            }
            if let Some(st) = self.poke_mut(pokemon).volatile_mut(pt) {
                st.duration = Some(d - 1);
            }
        }
        let _ = src_move;
        let dmg = self.poke(pokemon).base_maxhp as f64 / divisor as f64;
        self.damage(
            dex,
            dmg,
            Some(pokemon),
            None,
            DamageEffect::Effect(EffectHandle::Cond(pt)),
            false,
        );
    }

    /// pokemon.getSemiLockedMove.
    pub fn get_semi_locked_move(&mut self, dex: &Dex, id: PokeId) -> Option<&'static str> {
        let rv = self.priority_event(dex, &ev::SemiLockMove, EvTarget::Poke(id), None, EffectHandle::None, None);
        match rv {
            RV::Str(s) => Some(s),
            _ => None,
        }
    }

    /// base useMove wrapper (moveThisTurnResult bookkeeping).
    pub fn use_move(
        &mut self,
        dex: &Dex,
        move_id: MoveId,
        pokemon: PokeId,
        target: Option<PokeId>,
        source_effect: Option<MoveId>,
    ) -> bool {
        self.poke_mut(pokemon).move_this_turn_result = MoveResult::Undef;
        let old_result = self.poke(pokemon).move_this_turn_result;
        let move_result = self.use_move_inner(dex, move_id, pokemon, target, source_effect);
        if old_result == self.poke(pokemon).move_this_turn_result {
            self.poke_mut(pokemon).move_this_turn_result =
                if move_result { MoveResult::True } else { MoveResult::False };
        }
        move_result
    }

    /// gen3 useMoveInner.
    fn use_move_inner(
        &mut self,
        dex: &Dex,
        move_id: MoveId,
        pokemon: PokeId,
        target: Option<PokeId>,
        source_effect: Option<MoveId>,
    ) -> bool {
        let mut source_effect_h: EffectHandle = source_effect
            .map(EffectHandle::MoveEff)
            .unwrap_or(EffectHandle::None);
        if source_effect_h.is_none() {
            let cur = self.current_effect();
            if !cur.is_none() {
                source_effect_h = cur;
            }
        }

        let mut mv = get_active_move(dex, move_id);
        self.poke_mut(pokemon).last_move_used = Some(move_id);
        if let Some(am) = &self.active_move {
            mv.priority = am.priority;
        }
        let base_target = mv.target;
        let mut target = target;
        if target.is_none() {
            target = self.get_random_target(&mv.target, pokemon);
        }
        if mv.target == "self" || mv.target == "allies" {
            target = Some(pokemon);
        }
        if !source_effect_h.is_none() {
            if let EffectHandle::MoveEff(se) = source_effect_h {
                mv.source_effect = Some(se);
            }
        }
        let move_eff = EffectHandle::MoveEff(move_id);
        self.set_active_move(mv, Some(pokemon), target);

        // ModifyMove single + run events
        self.single_event(
            dex,
            &ev::ModifyMove,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
        );
        if self.active_move.as_ref().map(|m| m.target).unwrap_or("") != base_target {
            target = self.get_random_target(
                self.active_move.as_ref().unwrap().target,
                pokemon,
            );
        }
        self.run_event(dex, &ev::ModifyMove, EvTarget::Poke(pokemon), target, move_eff, None, false, false);
        if self.poke(pokemon).fainted {
            return false;
        }

        // |move| line
        if self.log_enabled {
            let ps = self.poke_str(pokemon);
            let move_name = self.active_move_name(dex);
            let target_str = match target {
                Some(t) => self.poke_str(t),
                None => "null".to_string(),
            };
            let mut last_part = target_str;
            if let EffectHandle::MoveEff(se) = source_effect_h {
                last_part = format!("{last_part}|[from] {}", dex.move_static(se).name);
            }
            self.add_move(&["move", &ps, &move_name, &last_part]);
        }

        if target.is_none() {
            self.attr_last_move(&["[notarget]"]);
            let ps = self.poke_str(pokemon);
            self.add(&["-notarget", &ps]);
            return false;
        }

        // getMoveTargets (singles single-target path + field/side path)
        let mv_target_kind = self.active_move.as_ref().unwrap().target;
        let is_field_move = matches!(
            mv_target_kind,
            "all" | "foeSide" | "allySide" | "allyTeam"
        );

        // TryMove events
        if !self
            .single_event(dex, &ev::TryMove, move_eff, StateLoc::None, EvTarget::Poke(pokemon), target, move_eff, None)
            .truthy()
            || !self
                .run_event(dex, &ev::TryMove, EvTarget::Poke(pokemon), target, move_eff, None, false, false)
                .truthy()
        {
            return false;
        }

        self.single_event(
            dex,
            &ev::UseMoveMessage,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
        );

        // gen3: selfdestruct === 'always' faints the user up front (the
        // stadium2 tryMoveHit faint below is then a no-op; side.lastMove
        // bookkeeping still happens there).
        if self.active_move.as_ref().unwrap().selfdestruct {
            self.pokemon_faint(pokemon, Some(pokemon), move_eff);
        }

        let mut move_result = false;
        let damage: MoveOutcome;
        if is_field_move {
            damage = self.try_move_hit(dex, target.unwrap(), pokemon);
            if !matches!(damage, MoveOutcome::Fail) {
                move_result = true;
            }
        } else {
            // single-target: getMoveTargets
            let selected = target.unwrap();
            let mut t = selected;
            if self.poke(t).fainted && t.side != pokemon.side {
                // retarget
                match self.get_random_target(&mv_target_kind, pokemon) {
                    Some(nt) => t = nt,
                    None => {
                        self.attr_last_move(&["[notarget]"]);
                        let ps = self.poke_str(pokemon);
                        self.add(&["-notarget", &ps]);
                        return false;
                    }
                }
            }
            let futuremove = self.active_move.as_ref().unwrap().has_flag(dex, "futuremove");
            if self.poke(t).fainted && !futuremove {
                self.attr_last_move(&["[notarget]"]);
                let ps = self.poke_str(pokemon);
                self.add(&["-notarget", &ps]);
                return false;
            }
            if t != selected {
                let tstr = self.poke_str(t);
                self.retarget_last_move(&tstr);
            }
            target = Some(t);
            damage = self.try_move_hit(dex, t, pokemon);
            if !matches!(damage, MoveOutcome::Fail) {
                move_result = true;
            }
        }
        if self.ended {
            return move_result;
        }
        if !self.poke(pokemon).hp.is_positive() {
            self.pokemon_faint(pokemon, Some(pokemon), EffectHandle::MoveEff(move_id));
        }
        let _ = damage;

        if !move_result {
            self.single_event(
                dex,
                &ev::MoveFail,
                move_eff,
                StateLoc::None,
                target.map(EvTarget::Poke).unwrap_or(EvTarget::Battle),
                Some(pokemon),
                move_eff,
                None,
            );
            return false;
        }

        self.single_event(
            dex,
            &ev::AfterMoveSecondarySelf,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
        );
        self.run_event(
            dex,
            &ev::AfterMoveSecondarySelf,
            EvTarget::Poke(pokemon),
            target,
            move_eff,
            None,
            false,
            false,
        );
        true
    }

    // --------------------------------------------------------- tryMoveHit

    /// gen2stadium2 tryMoveHit. Returns the PS damage value collapsed to an
    /// outcome + number.
    pub fn try_move_hit(&mut self, dex: &Dex, target: PokeId, pokemon: PokeId) -> MoveOutcome {
        const POS_BOOST: [f64; 7] = [1.0, 1.33, 1.66, 2.0, 2.33, 2.66, 3.0];
        const NEG_BOOST: [f64; 7] = [1.0, 0.75, 0.6, 0.5, 0.43, 0.36, 0.33];

        let move_id = self.active_move.as_ref().unwrap().id.unwrap();
        let move_eff = EffectHandle::MoveEff(move_id);

        if self.active_move.as_ref().unwrap().selfdestruct {
            self.pokemon_faint(pokemon, Some(pokemon), move_eff);
            // self-KO clause bookkeeping
            self.sides[target.side as usize].last_move = None;
            self.sides[pokemon.side as usize].last_move = Some(move_id);
        }

        let hit = self.single_event(
            dex,
            &ev::PrepareHit,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(target),
            Some(pokemon),
            move_eff,
            None,
        );
        if !hit.truthy() {
            if hit == RV::False {
                let ts = self.poke_str(target);
                self.add(&["-fail", &ts]);
            }
            return MoveOutcome::Fail;
        }
        self.run_event(dex, &ev::PrepareHit, EvTarget::Poke(pokemon), Some(target), move_eff, None, false, false);

        if !self
            .single_event(dex, &ev::Try, move_eff, StateLoc::None, EvTarget::Poke(pokemon), Some(target), move_eff, None)
            .truthy()
        {
            return MoveOutcome::Fail;
        }

        let mv_target = self.active_move.as_ref().unwrap().target;
        if matches!(mv_target, "all" | "foeSide" | "allySide" | "allyTeam") {
            let hit_result = if mv_target == "all" {
                self.run_event(dex, &ev::TryHitField, EvTarget::Poke(target), Some(pokemon), move_eff, None, false, false)
            } else {
                self.run_event(dex, &ev::TryHitSide, EvTarget::Side(target.side), Some(pokemon), move_eff, None, false, false)
            };
            if !hit_result.truthy() {
                if hit_result == RV::False {
                    let ps = self.poke_str(pokemon);
                    self.add(&["-fail", &ps]);
                    self.attr_last_move(&["[still]"]);
                }
                return MoveOutcome::Fail;
            }
            return self.move_hit(dex, Some(target), pokemon, MoveHitData::Primary, false, false);
        }

        let invuln = self.run_event(dex, &ev::Invulnerability, EvTarget::Poke(target), Some(pokemon), move_eff, None, false, false);
        if invuln == RV::False {
            // #43 Castle PBS: Rapid Spin clears Spikes/Leech Seed/Bind even on miss/invuln.
            if self.is_castle() && Some(move_id) == dex.known_moves.rapidspin {
                rapid_spin_cleanup(self, dex, pokemon);
            }
            // #45 Castle PBS: targeting attack with an accuracy check missing due to invuln consumes Lock-On.
            if self.is_castle() && target != pokemon {
                let had_acc_check = self
                    .active_move
                    .as_ref()
                    .is_some_and(|am| !am.always_hit && matches!(am.accuracy, Accuracy::Pct(_)));
                if had_acc_check {
                    let lo = crate::cond_id!(dex, "lockon").unwrap();
                    if self.poke(pokemon).volatile(lo).and_then(|v| v.source) == Some(target) {
                        self.remove_volatile_id(dex, pokemon, lo);
                    }
                }
            }
            self.attr_last_move(&["[miss]"]);
            let ps = self.poke_str(pokemon);
            self.add(&["-miss", &ps]);
            return MoveOutcome::Fail;
        }

        if !self.run_move_immunity_of(dex, target, true) {
            // #43 Castle PBS: Rapid Spin vs Ghost still clears Spikes/Leech Seed/Bind (Probe 12D2).
            if self.is_castle() && Some(move_id) == dex.known_moves.rapidspin {
                rapid_spin_cleanup(self, dex, pokemon);
            }
            return MoveOutcome::Fail;
        }

        let try_immunity = self.single_event(
            dex,
            &ev::TryImmunity,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(target),
            Some(pokemon),
            move_eff,
            None,
        );
        if try_immunity == RV::False {
            let ts = self.poke_str(target);
            self.add(&["-immune", &ts]);
            return MoveOutcome::Fail;
        }

        let try_hit = self.run_event(dex, &ev::TryHit, EvTarget::Poke(target), Some(pokemon), move_eff, None, false, false);
        if !try_hit.truthy() {
            // #43 Castle PBS: Rapid Spin clears Spikes/Leech Seed/Bind even when blocked by Protect (`MoveCalc.java:6094`).
            if self.is_castle() && Some(move_id) == dex.known_moves.rapidspin {
                rapid_spin_cleanup(self, dex, pokemon);
            }
            if try_hit == RV::False {
                let ts = self.poke_str(target);
                self.add(&["-fail", &ts]);
            }
            return MoveOutcome::Fail;
        }

        // accuracy
        let (mut accuracy, ohko, ignore_accuracy, ignore_evasion, ignore_positive_evasion, always_hit) = {
            let am = self.active_move.as_ref().unwrap();
            (
                am.accuracy,
                am.ohko,
                am.ignore_accuracy,
                am.ignore_evasion,
                am.ignore_positive_evasion,
                am.always_hit,
            )
        };
        let had_acc_check = !always_hit && matches!(accuracy, Accuracy::Pct(_));
        if always_hit {
            accuracy = Accuracy::AlwaysHits;
        } else {
            accuracy = self.run_accuracy_event(dex, target, pokemon, accuracy);
        }
        let mut acc_num: Option<f64> = match accuracy {
            Accuracy::AlwaysHits => None,
            Accuracy::Pct(a) => Some(a as f64),
        };
        if let Some(a) = acc_num {
            if self.is_castle() {
                // #21 & #54③ Castle PBS: exact rational 3/9..9/3 accuracy/evasion table
                // and Foresight ignoring own accuracy drops when `acc < eva`.
                let mut acc = (a * 255.0 / 100.0).floor();
                if ohko {
                    let plevel = self.poke(pokemon).level as f64;
                    let tlevel = self.poke(target).level as f64;
                    if plevel >= tlevel {
                        acc += (plevel - tlevel) * 2.0;
                        acc = acc.min(255.0);
                    } else {
                        let ts = self.poke_str(target);
                        self.add(&["-immune", &ts, "[ohko]"]);
                        return MoveOutcome::Fail;
                    }
                }
                let mut acc_boost = if ignore_accuracy {
                    0
                } else {
                    self.poke(pokemon).boosts[stat_idx::ACC].clamp(-6, 6)
                };
                let mut eva_boost = if ignore_evasion {
                    0
                } else {
                    self.poke(target).boosts[stat_idx::EVA].clamp(-6, 6)
                };
                if ignore_positive_evasion && eva_boost > 0 {
                    eva_boost = 0;
                }
                let has_foresight = crate::cond_id!(dex, "foresight")
                    .is_some_and(|c| self.poke(target).has_volatile(c));
                if has_foresight {
                    if acc_boost < eva_boost {
                        acc_boost = 0;
                        eva_boost = 0;
                    } else if eva_boost > 0 {
                        eva_boost = 0;
                    }
                }
                if acc_boost > 0 {
                    acc *= (3 + acc_boost as i32) as f64 / 3.0;
                } else if acc_boost < 0 {
                    acc *= 3.0 / (3 - acc_boost as i32) as f64;
                }
                if eva_boost > 0 {
                    acc *= 3.0 / (3 + eva_boost as i32) as f64;
                } else if eva_boost < 0 {
                    acc *= (3 - eva_boost as i32) as f64 / 3.0;
                }
                acc = acc.floor().clamp(1.0, 255.0);
                acc_num = Some(acc);
            } else if !ohko && (0.0..=100.0).contains(&a) {
                let acc = crate::compact::lookup_accuracy_threshold(
                    a as u8,
                    self.poke(pokemon).boosts[stat_idx::ACC],
                    self.poke(target).boosts[stat_idx::EVA],
                    ignore_accuracy,
                    ignore_evasion,
                    ignore_positive_evasion,
                    false,
                ) as f64;
                acc_num = Some(acc);
            } else {
                let mut acc = (a * 255.0 / 100.0).floor();
                if ohko {
                    let plevel = self.poke(pokemon).level as f64;
                    let tlevel = self.poke(target).level as f64;
                    if plevel >= tlevel {
                        acc += (plevel - tlevel) * 2.0;
                        acc = acc.min(255.0);
                    } else {
                        let ts = self.poke_str(target);
                        self.add(&["-immune", &ts, "[ohko]"]);
                        return MoveOutcome::Fail;
                    }
                }
                if !ignore_accuracy {
                    let boost = self.poke(pokemon).boosts[stat_idx::ACC].clamp(-6, 6);
                    if boost > 0 {
                        acc *= POS_BOOST[boost as usize];
                    } else {
                        acc *= NEG_BOOST[(-boost) as usize];
                    }
                }
                if !ignore_evasion {
                    let boost = self.poke(target).boosts[stat_idx::EVA].clamp(-6, 6);
                    if boost > 0 && !ignore_positive_evasion {
                        acc *= NEG_BOOST[boost as usize];
                    } else if boost < 0 {
                        acc *= POS_BOOST[(-boost) as usize];
                    }
                }
                acc = acc.floor().min(255.0);
                acc = acc.max(1.0);
                acc_num = Some(acc);
            }
        } else {
            // accuracy true: run Accuracy event again (PS quirk)
            let _ = self.run_accuracy_event(dex, target, pokemon, Accuracy::AlwaysHits);
        }
        // ModifyAccuracy
        if let Some(a) = acc_num {
            let rv = self.run_event(
                dex,
                &ev::ModifyAccuracy,
                EvTarget::Poke(target),
                Some(pokemon),
                move_eff,
                Some(RV::Num(a)),
                false,
                false,
            );
            acc_num = Some(rv.as_num().max(0.0));
        }
        if always_hit {
            acc_num = None;
        } else if let Some(a) = acc_num {
            let rv = self.run_accuracy_event(dex, target, pokemon, Accuracy::Pct(a as i32));
            acc_num = match rv {
                Accuracy::AlwaysHits => None,
                Accuracy::Pct(v) => Some(v as f64),
            };
        }
        // #45 Castle PBS: consume Lock-On ONLY when the move had an accuracy check
        // (before Lock-On forced AlwaysHits, including OHKO moves).
        if self.is_castle() && had_acc_check && target != pokemon {
            let lo = crate::cond_id!(dex, "lockon").unwrap();
            if self.poke(pokemon).volatile(lo).and_then(|v| v.source) == Some(target) {
                self.remove_volatile_id(dex, pokemon, lo);
            }
        }
        if let Some(a) = acc_num {
            if a != 255.0 && !self.prng.random_chance(a as u32, 256) {
                // #43 Castle PBS: Rapid Spin clears Spikes/Leech Seed/Bind even on miss.
                if self.is_castle() && Some(move_id) == dex.known_moves.rapidspin {
                    rapid_spin_cleanup(self, dex, pokemon);
                }
                // #18 Castle PBS ovfl=1: missed Fissure / Horn Drill is Counter-reflectable for OHKO.
                if self.is_castle()
                    && self.ruleset.overflow_mode()
                    && (Some(move_id) == dex.known_moves.fissure
                        || Some(move_id) == dex.known_moves.horndrill)
                {
                    self.got_attacked(target, Some(move_id), Some(-1.0), pokemon);
                }
                self.attr_last_move(&["[miss]"]);
                let ps = self.poke_str(pokemon);
                self.add(&["-miss", &ps]);
                return MoveOutcome::Fail;
            }
        }

        self.active_move.as_mut().unwrap().total_damage = Some(0);
        self.poke_mut(pokemon).last_damage = 0;

        let multihit = self.active_move.as_ref().unwrap().multihit.clone();
        let damage: MoveOutcome;
        if let Some(mh) = multihit {
            let mut hits = match mh {
                Multihit::Fixed(n) => n,
                Multihit::Range(2, 5) => {
                    // PS's 8-entry table [2,2,2,3,3,3,4,5], consumed by bucket.
                    [2, 3, 4, 5][self.prng.random_bucketed(8, &[3, 6, 7, 8])]
                }
                Multihit::Range(lo, hi) => self.prng.random_range(lo as u32, hi as u32 + 1) as i32,
            };
            hits = hits.max(0);
            let mut null_damage = true;
            let mut mh_damage = MoveOutcome::Fail;
            let is_sleep_usable = {
                let am = self.active_move.as_ref().unwrap();
                am.sleep_usable
                    || am
                        .source_effect
                        .map(|se| dex.move_static(se).sleep_usable)
                        .unwrap_or(false)
            };
            let mut i = 0;
            while i < hits && self.poke(target).hp > 0 && self.poke(pokemon).hp > 0 {
                if self.poke(pokemon).status == Status::Slp && !is_sleep_usable {
                    break;
                }
                {
                    let am = self.active_move.as_mut().unwrap();
                    am.hit = i + 1;
                    am.last_hit = am.hit == hits;
                }
                let move_damage = self.move_hit(dex, Some(target), pokemon, MoveHitData::Primary, false, false);
                if matches!(move_damage, MoveOutcome::Fail) {
                    break;
                }
                // #51① Castle PBS: Triple Kick 2nd/3rd hit multiplier leaks to same-turn 2nd actor.
                if self.is_castle() && Some(move_id) == dex.known_moves.triplekick {
                    self.triple_kick_mult = (i + 1) as u8;
                }
                null_damage = false;
                let dmg_num = move_damage.num().unwrap_or(0.0);
                mh_damage = MoveOutcome::Damage(dmg_num);
                let am = self.active_move.as_mut().unwrap();
                am.total_damage = Some(am.total_damage.unwrap_or(0) + dmg_num as i64);
                self.each_event(dex, &ev::Update, None);
                i += 1;
            }
            if i == 0 {
                return MoveOutcome::Damage(1.0);
            }
            if null_damage {
                mh_damage = MoveOutcome::Fail;
            }
            damage = mh_damage;
            let ts = self.poke_str(target);
            let hits_str = i.to_string();
            self.add(&["-hitcount", &ts, &hits_str]);
        } else {
            damage = self.move_hit(dex, Some(target), pokemon, MoveHitData::Primary, false, false);
            self.active_move.as_mut().unwrap().total_damage = damage.num().map(|n| n as i64);
        }

        if self.ended {
            return damage;
        }
        if self.active_move.as_ref().unwrap().category != Category::Status {
            let mut record_attack = true;
            let mut recorded_dmg = damage.num();
            if self.is_castle() {
                // #53① Castle PBS: multi-turn Outrage/Thrash/Petal Dance/Rollout are only
                // Counter/MirrorCoat-reflectable if target took hit 1.
                let is_locked_rampage = Some(move_id) == dex.known_moves.outrage
                    || Some(move_id) == dex.known_moves.thrash
                    || Some(move_id) == dex.known_moves.petaldance;
                if is_locked_rampage {
                    if let Some(lm) = crate::cond_id!(dex, "lockedmove") {
                        if let Some(vs) = self.poke_mut(pokemon).volatile_mut(lm) {
                            match vs.get(crate::state::DK::TargetSlot) {
                                None => {
                                    vs.set(
                                        crate::state::DK::TargetSlot,
                                        crate::state::Scalar::Slot(target.side, target.slot),
                                    );
                                }
                                Some(crate::state::Scalar::Slot(s, sl))
                                    if (s, sl) != (target.side, target.slot) =>
                                {
                                    record_attack = false;
                                }
                                _ => {}
                            }
                        }
                    }
                } else if Some(move_id) == dex.known_moves.rollout {
                    if let Some(ro) = crate::cond_id!(dex, "rollout") {
                        if let Some(crate::state::Scalar::Slot(s, sl)) = self
                            .poke(pokemon)
                            .volatile(ro)
                            .and_then(|v| v.get(crate::state::DK::TargetSlot))
                        {
                            if (s, sl) != (target.side, target.slot) {
                                record_attack = false;
                            }
                        }
                    }
                }
                // #53② Castle PBS: False Swipe lethal clamp leaves 1 HP but Counter reflects 2 * old_hp.
                if Some(move_id) == dex.known_moves.falseswipe {
                    if let Some(old_hp) = self.active_move.as_ref().and_then(|am| am.magnitude) {
                        recorded_dmg = Some(old_hp as f64);
                    }
                }
            }
            if record_attack {
                self.got_attacked(target, Some(move_id), recorded_dmg, pokemon);
            }
        }
        if self.active_move.as_ref().unwrap().ohko {
            self.add(&["-ohko"]);
        }

        self.single_event(
            dex,
            &ev::AfterMoveSecondary,
            move_eff,
            StateLoc::None,
            EvTarget::Poke(target),
            Some(pokemon),
            move_eff,
            None,
        );
        self.run_event(dex, &ev::AfterMoveSecondary, EvTarget::Poke(target), Some(pokemon), move_eff, None, false, false);

        let (recoil, total_damage) = {
            let am = self.active_move.as_ref().unwrap();
            (am.recoil, am.total_damage.unwrap_or(0))
        };
        if let Some((num, den)) = recoil {
            // #42 Castle PBS: Struggle vs Ghost deals 0 recoil.
            let struggle_vs_ghost = self.is_castle()
                && Some(move_id) == dex.known_moves.struggle
                && self.poke(target).has_type(dex.known_types.ghost);
            // #1 Castle PBS: NEVER skip recoil on 1v1 KO (always apply recoil; mutual KO adjudicated in faint_messages).
            let allow_recoil = if self.is_castle() {
                total_damage > 0 && !struggle_vs_ghost
            } else {
                total_damage > 0
                    && (self.sides[pokemon.side as usize].pokemon_left > 1
                        || self.sides[target.side as usize].pokemon_left > 1
                        || self.poke(target).hp > 0)
            };
            if allow_recoil {
                // post-#11704: gen4's applyRecoilDamage override (mod chain
                // gen2stadium2→gen2→gen3→gen4) — Math.floor, and the damage
                // source is the recoiler itself (no [of] attribution)
                let amount = clamp_int_range(
                    (total_damage as f64 * num as f64 / den as f64).floor(),
                    Some(1.0),
                    None,
                );
                self.damage(dex, amount, Some(pokemon), Some(pokemon), DamageEffect::Recoil, false);
                if self.is_castle() && self.poke(pokemon).hp <= 0 && self.poke(target).hp <= 0 {
                    self.recoil_ko_side = Some(pokemon.side);
                }
            }
        }
        damage
    }

    fn run_accuracy_event(
        &mut self,
        dex: &Dex,
        target: PokeId,
        pokemon: PokeId,
        accuracy: Accuracy,
    ) -> Accuracy {
        let move_eff = self
            .active_move
            .as_ref()
            .and_then(|m| m.id)
            .map(EffectHandle::MoveEff)
            .unwrap_or(EffectHandle::None);
        let relay = match accuracy {
            Accuracy::AlwaysHits => RV::True,
            Accuracy::Pct(a) => RV::Num(a as f64),
        };
        let rv = self.run_event(
            dex,
            &ev::Accuracy,
            EvTarget::Poke(target),
            Some(pokemon),
            move_eff,
            Some(relay),
            false,
            false,
        );
        match rv {
            RV::True => Accuracy::AlwaysHits,
            RV::Num(n) => Accuracy::Pct(n as i32),
            _ => Accuracy::Pct(0),
        }
    }

    /// pokemon.runImmunity on the current active move.
    fn run_move_immunity_of(&mut self, dex: &Dex, target: PokeId, message: bool) -> bool {
        // gen2 tryMoveHit sets ignoreImmunity default for Status moves; our
        // data already carries explicit values.
        self.run_move_immunity(dex, target, message)
    }

    // ------------------------------------------------------------ moveHit

    /// gen2 moveHit. `hit_data` selects primary move data vs secondary/self
    /// sub-blocks.
    pub fn move_hit(
        &mut self,
        dex: &Dex,
        target: Option<PokeId>,
        pokemon: PokeId,
        hit_data: MoveHitData,
        is_secondary: bool,
        is_self: bool,
    ) -> MoveOutcome {
        let move_id = self.active_move.as_ref().unwrap().id;
        let move_eff = move_id.map(EffectHandle::MoveEff).unwrap_or(EffectHandle::None);
        let mut target = target;

        let mv_target_kind = self.active_move.as_ref().unwrap().target;

        // TryHit single events
        let mut hit_result = RV::True;
        if mv_target_kind == "all" && !is_self {
            hit_result = self.single_event(dex, &ev::TryHitField, move_eff, StateLoc::None, EvTarget::Battle, Some(pokemon), move_eff, None);
        } else if (mv_target_kind == "foeSide" || mv_target_kind == "allySide") && !is_self {
            hit_result = self.single_event(
                dex,
                &ev::TryHitSide,
                move_eff,
                StateLoc::None,
                target.map(|t| EvTarget::Side(t.side)).unwrap_or(EvTarget::Battle),
                Some(pokemon),
                move_eff,
                None,
            );
        } else if let Some(t) = target {
            // only the PRIMARY moveData TryHit runs as a singleEvent on the
            // move; secondary/self blocks have no onTryHit in M1.
            if matches!(hit_data, MoveHitData::Primary) {
                hit_result = self.single_event(dex, &ev::TryHit, move_eff, StateLoc::None, EvTarget::Poke(t), Some(pokemon), move_eff, None);
            }
        }
        if !hit_result.truthy() {
            if hit_result == RV::False {
                let ts = target.map(|t| self.poke_str(t)).unwrap_or_default();
                self.add(&["-fail", &ts]);
            }
            return MoveOutcome::Fail;
        }

        if target.is_some() && !is_secondary && !is_self {
            let rv = self.run_event(dex, &ev::TryPrimaryHit, EvTarget::Poke(target.unwrap()), Some(pokemon), move_eff, None, false, false);
            if rv == RV::Num(0.0) {
                // special Substitute flag
                target = None;
            } else if !rv.truthy() {
                return MoveOutcome::Fail;
            }
        }
        // (isSecondary && !moveData.self → hitResult forced true — no-op here)

        // Extract the effective move data AFTER the TryHit events (curse's
        // onTryHit mutates the active move's self/volatileStatus).
        let md = self.hit_effect_data(hit_data.clone());

        let mut damage: MoveOutcome = MoveOutcome::Undefined;
        if let Some(t) = target {
            // PS `didSomething: boolean | number | null` with `||` chaining.
            let mut did_something = Tri::False;

            // getDamage only computes for the primary move data (sub-blocks
            // have no base power / category of their own in gen2 M1).
            if matches!(hit_data, MoveHitData::Primary) {
                let calc = self.get_damage(dex, pokemon, t, false);
                match calc {
                    DamageResult::Damage(_) | DamageResult::Zero => {
                        let d = match calc {
                            DamageResult::Damage(d) => d,
                            _ => 0.0,
                        };
                        if !self.poke(t).fainted {
                            let dealt = self.damage(dex, d, Some(t), Some(pokemon), DamageEffect::Effect(move_eff), false);
                            match dealt {
                                Some(v) => {
                                    damage = MoveOutcome::Damage(v);
                                    did_something = Tri::True;
                                }
                                None => {
                                    return MoveOutcome::Fail;
                                }
                            }
                        } else {
                            damage = MoveOutcome::Damage(d);
                            did_something = Tri::True;
                        }
                    }
                    DamageResult::Undefined => {
                        damage = MoveOutcome::Undefined;
                    }
                    DamageResult::False | DamageResult::Null => {
                        if calc == DamageResult::False && !is_secondary && !is_self {
                            let ts = self.poke_str(t);
                            self.add(&["-fail", &ts]);
                        }
                        return MoveOutcome::Fail;
                    }
                }
            }

            // boosts
            if md.has_boosts && !self.poke(t).fainted {
                let r = match self.boost(dex, &md.boosts, Some(t), Some(pokemon), move_eff) {
                    Some(true) => Tri::True,
                    Some(false) => Tri::False,
                    None => Tri::Null,
                };
                did_something = did_something.or(r);
            }
            // heal
            if let Some((hn, hd)) = md.heal {
                if !self.poke(t).fainted {
                    let maxhp = self.poke(t).maxhp as f64;
                    let amount = if self.is_castle() && move_id == dex.known_moves.present {
                        // #25④ Castle PBS: Present heal bucket restores 80 fixed HP.
                        80.0
                    } else if self.is_castle() {
                        // #27 Castle PBS: Recover/Softboiled/Milk Drink use floor(maxhp / 2).
                        (maxhp * hn as f64 / hd as f64).floor()
                    } else {
                        (maxhp * hn as f64 / hd as f64).round()
                    };
                    let healed = self.pokemon_heal(t, amount);
                    match healed {
                        None => {
                            let ts = self.poke_str(t);
                            self.add(&["-fail", &ts]);
                            return MoveOutcome::Fail;
                        }
                        Some(_) => {
                            let ts = self.poke_str(t);
                            let (secret, shared) = self.get_health(t);
                            let side_id = format!("p{}", t.side + 1);
                            self.add_split(&side_id, &["-heal", &ts, &secret], &["-heal", &ts, &shared]);
                            did_something = Tri::True;
                        }
                    }
                }
            }
            // status
            if let Some(st) = &md.status {
                let r = self.try_set_status(dex, t, st, Some(pokemon), move_eff);
                if self.ended {
                    return damage;
                }
                let move_status = self.active_move.as_ref().unwrap().status.is_some();
                if !r.truthy() && move_status {
                    // return hitResult (false/null) — no further processing
                    return MoveOutcome::Fail;
                }
                did_something = did_something.or(Tri::from_rv(&r));
            }
            // volatileStatus
            if let Some(vs) = &md.volatile_status {
                // #44 Castle PBS: Sleep Talk calling Outrage/Thrash/Petal Dance does not attach lockedmove.
                let skip_sleeptalk_lock = self.is_castle()
                    && *vs == "lockedmove"
                    && self.active_move.as_ref().and_then(|am| am.source_effect)
                        == dex.known_moves.sleeptalk;
                if !skip_sleeptalk_lock {
                    let r = self.add_volatile(dex, t, vs, Some(pokemon), move_eff);
                    did_something = did_something.or(Tri::from_rv(&r));
                }
            }
            // sideCondition
            if let Some(sc) = &md.side_condition {
                let r = self.add_side_condition(dex, t.side, sc, Some(pokemon), move_eff);
                did_something = did_something.or(Tri::from_rv(&r));
            }
            // weather
            if let Some(w) = &md.weather {
                let key = crate::dex::toid(w);
                let r = self.set_weather(dex, &key, Some(pokemon), move_eff);
                did_something = did_something.or(Tri::from_rv(&r));
            }
            // forceSwitch / selfSwitch presence defers the fail message
            if md.force_switch && self.can_switch(t.side) {
                did_something = Tri::True;
            }
            if md.self_switch && self.can_switch(pokemon.side) {
                did_something = Tri::True;
            }

            // Hit events (hitResult = null before them)
            let mut hit_event = Tri::Null;
            if mv_target_kind == "all" && !is_self {
                if move_id.map(|m| move_has_callback(dex, m, dex.known.on_hit_field)).unwrap_or(false) {
                    let r = self.single_event(dex, &ev::HitField, move_eff, StateLoc::None, EvTarget::Poke(t), Some(pokemon), move_eff, None);
                    hit_event = Tri::from_rv(&r);
                }
            } else if (mv_target_kind == "foeSide" || mv_target_kind == "allySide") && !is_self {
                if move_id.map(|m| move_has_callback(dex, m, dex.known.on_hit_side)).unwrap_or(false) {
                    let r = self.single_event(dex, &ev::HitSide, move_eff, StateLoc::None, EvTarget::Side(t.side), Some(pokemon), move_eff, None);
                    hit_event = Tri::from_rv(&r);
                }
            } else {
                match &hit_data {
                    MoveHitData::Primary => {
                        if move_id
                            .map(|m| active_move_has_callback(self, dex, m, dex.known.on_hit))
                            .unwrap_or(false)
                        {
                            let r = self.single_event(dex, &ev::Hit, move_eff, StateLoc::None, EvTarget::Poke(t), Some(pokemon), move_eff, None);
                            hit_event = Tri::from_rv(&r);
                        }
                    }
                    MoveHitData::Sub(h) if h.has_on_hit => {
                        // singleEvent('Hit', subBlock, ...) — dispatch by the
                        // owning move + block kind.
                        self.effect_stack.push(EffectFrame { effect: move_eff, state: StateLoc::None });
                        self.event_stack.push(EventFrame {
                            id: "Hit",
                            target: Some(t),
                            source: Some(pokemon),
                            effect: move_eff,
                            modifier: 1.0,
                        });
                        self.event_depth += 1;
                        let r = dispatch_sub_move_callback(
                            self,
                            dex,
                            move_id.unwrap(),
                            is_self,
                            EvTarget::Poke(t),
                            Some(pokemon),
                            RV::True,
                        );
                        self.event_depth -= 1;
                        self.event_stack.pop();
                        self.effect_stack.pop();
                        if r != RV::Undef {
                            hit_event = Tri::from_rv(&r);
                        } else {
                            hit_event = Tri::True;
                        }
                    }
                    _ => {}
                }
                if !is_self && !is_secondary {
                    self.run_event(dex, &ev::Hit, EvTarget::Poke(t), Some(pokemon), move_eff, None, false, false);
                }
                if matches!(hit_data, MoveHitData::Primary)
                    && move_id
                        .map(|m| active_move_has_callback(self, dex, m, dex.known.on_after_hit))
                        .unwrap_or(false)
                {
                    let r = self.single_event(dex, &ev::AfterHit, move_eff, StateLoc::None, EvTarget::Poke(t), Some(pokemon), move_eff, None);
                    hit_event = Tri::from_rv(&r);
                }
            }

            let has_self = md.self_effect.is_some();
            let move_selfdestruct = self.active_move.as_ref().unwrap().selfdestruct;
            if hit_event != Tri::True
                && did_something != Tri::True
                && !has_self
                && !move_selfdestruct
            {
                if !is_self && !is_secondary && (hit_event == Tri::False || did_something == Tri::False) {
                    let ts = self.poke_str(t);
                    self.add(&["-fail", &ts]);
                }
                return MoveOutcome::Fail;
            }
        }

        // moveData.self
        if let Some(self_block) = md.self_effect.clone() {
            // All self drops grab a random number (in-game RNG behavior)
            if !is_secondary && !self_block.boosts.is_empty() {
                self.prng.burn(100);
            }
            self.move_hit(
                dex,
                Some(pokemon),
                pokemon,
                MoveHitData::Sub(self_block),
                is_secondary,
                true,
            );
        }
        // secondaries
        if let Some(t) = target {
            if self.poke(t).hp > 0 && !md.secondaries.is_empty() {
                let try_sec = self.run_event(dex, &ev::TrySecondaryHit, EvTarget::Poke(t), Some(pokemon), move_eff, None, false, false);
                if try_sec.truthy() {
                    for secondary in md.secondaries.clone() {
                        // brn/frz immunity if target shares the move's type
                        let move_type = self.active_move.as_ref().unwrap().move_type;
                        if let Some(st) = secondary.status {
                            if (st == "brn" || st == "frz") && self.poke(t).has_type(move_type) {
                                continue;
                            }
                            // #51② Castle PBS: Twineedle cannot poison Steel-types.
                            if self.is_castle()
                                && move_id == dex.known_moves.twineedle
                                && st == "psn"
                                && self.poke(t).has_type(dex.known_types.steel)
                            {
                                continue;
                            }
                        }
                        // #12 Castle PBS: flinch applies even to sleeping/frozen targets (Probe 8E).
                        if !self.is_castle()
                            && secondary.volatile_status.as_deref() == Some("flinch")
                            && matches!(self.poke(t).status, Status::Slp | Status::Frz)
                            && !secondary.kingsrock
                        {
                            continue;
                        }
                        let (is_multi, hit_num, last_hit) = {
                            let am = self.active_move.as_ref().unwrap();
                            (am.multihit.is_some(), am.hit, am.last_hit)
                        };
                        // #51② Castle PBS: Twineedle poison rolls ONLY on hit 1 (King's Rock still on last_hit).
                        let allow_hit = if self.is_castle()
                            && move_id == dex.known_moves.twineedle
                            && !secondary.kingsrock
                        {
                            hit_num == 1
                        } else {
                            !is_multi || last_hit
                        };
                        if allow_hit {
                            match secondary.chance {
                                None => {
                                    self.move_hit(dex, Some(t), pokemon, MoveHitData::Sub(secondary.clone()), true, is_self);
                                }
                                Some(chance) => {
                                    // #22 Castle PBS: 100% secondary effects trigger 100.0% (no 1/256 fail).
                                    if self.is_castle() && chance >= 100 {
                                        self.move_hit(dex, Some(t), pokemon, MoveHitData::Sub(secondary.clone()), true, is_self);
                                    } else {
                                        let effect_chance = ((chance as f64) * 255.0 / 100.0).floor();
                                        if self.prng.random_chance(effect_chance as u32, 256) {
                                            self.move_hit(dex, Some(t), pokemon, MoveHitData::Sub(secondary.clone()), true, is_self);
                                        } else if effect_chance == 255.0 {
                                            self.hint("In Gen 2, moves with a 100% secondary effect chance will not trigger in 1/256 uses.", false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // forceSwitch drag
        if let Some(t) = target {
            if self.poke(t).hp > 0 && self.poke(pokemon).hp > 0 && md.force_switch && self.can_switch(t.side) {
                let rv = self.run_event(dex, &ev::DragOut, EvTarget::Poke(t), Some(pokemon), move_eff, None, false, false);
                if rv.truthy() {
                    let pos = self.poke(t).position;
                    self.drag_in(dex, t.side, pos);
                } else if rv == RV::False {
                    let ts = self.poke_str(t);
                    self.add(&["-fail", &ts]);
                }
            }
        }
        // selfSwitch flag
        if md.self_switch && self.poke(pokemon).hp > 0 {
            self.poke_mut(pokemon).switch_flag = SwitchFlag::Move(move_id.unwrap());
        }
        damage
    }

    /// Effective move data of a hit (primary move fields or sub-block).
    fn hit_effect_data(&self, hit: MoveHitData) -> EffectiveMoveData {
        match hit {
            MoveHitData::Primary => {
                let am = self.active_move.as_ref().unwrap();
                EffectiveMoveData {
                    has_boosts: am.has_boosts,
                    boosts: am.boosts.clone(),
                    status: am.status.clone(),
                    volatile_status: am.volatile_status.clone(),
                    side_condition: am.side_condition.clone(),
                    weather: am.weather.clone(),
                    heal: am.heal,
                    self_effect: am.self_effect.clone(),
                    secondaries: am.secondaries.clone(),
                    force_switch: am.force_switch,
                    self_switch: am.self_switch.is_some(),
                }
            }
            MoveHitData::Sub(h) => EffectiveMoveData {
                has_boosts: !h.boosts.is_empty(),
                boosts: h.boosts,
                status: h.status,
                volatile_status: h.volatile_status,
                side_condition: None,
                weather: None,
                heal: None,
                self_effect: h.self_effect.as_deref().cloned(),
                secondaries: smallvec::SmallVec::new(),
                force_switch: false,
                self_switch: false,
            },
        }
    }

    // ---------------------------------------------------------- getDamage

    /// Semantic information used by the experimental damage-roll quotient.
    /// Mechanics which can later observe numeric damage retain exact rolls
    /// even when `DamageRollMode::Mean` merges remaining rolls.
    fn damage_roll_context(&self, dex: &Dex, target: PokeId) -> DamageRollContext {
        let p = self.poke(target);
        let active_exact_reason = self.active_move.as_ref().and_then(|mv| {
            if mv.multihit.is_some() {
                Some(DamageExactReason::MultiHit)
            } else if mv.drain.is_some() || mv.recoil.is_some() || mv.struggle_recoil {
                Some(DamageExactReason::DrainRecoil)
            } else {
                None
            }
        });
        let has_substitute = crate::cond_id!(dex, "substitute").is_some_and(|id| p.has_volatile(id));
        let has_damage_callback = p.move_slots.iter().any(|slot| {
            slot.pp > 0 && matches!(dex.moves.key(slot.id), "counter" | "mirrorcoat" | "bide")
        }) || crate::cond_id!(dex, "bide").is_some_and(|id| p.has_volatile(id));

        let exact_reason = active_exact_reason
            .or_else(|| has_substitute.then_some(DamageExactReason::Substitute))
            .or_else(|| has_damage_callback.then_some(DamageExactReason::CounterBide))
            .unwrap_or_default();

        DamageRollContext { exact_reason }
    }

    /// gen2stadium2 getDamage on the current active move.
    pub fn get_damage(
        &mut self,
        dex: &Dex,
        source: PokeId,
        target: PokeId,
        suppress_messages: bool,
    ) -> DamageResult {
        let move_eff = self
            .active_move
            .as_ref()
            .and_then(|m| m.id)
            .map(EffectHandle::MoveEff)
            .unwrap_or(EffectHandle::None);

        // immunity
        if !self.run_move_immunity(dex, target, true) {
            return DamageResult::False;
        }
        let (ohko, damage_kind, category, mut base_power, will_crit, crit_ratio_data, selfdestruct, is_confusion, no_damage_variance, ignore_offensive, ignore_defensive, mv_type) = {
            let am = self.active_move.as_ref().unwrap();
            (
                am.ohko,
                am.damage.clone(),
                am.category,
                am.base_power,
                am.will_crit,
                am.crit_ratio,
                am.selfdestruct,
                am.is_confusion_self_hit,
                am.no_damage_variance,
                am.ignore_offensive,
                am.ignore_defensive,
                am.move_type.clone(),
            )
        };
        if ohko {
            return DamageResult::Damage(self.poke(target).maxhp as f64);
        }
        // damageCallback (counter/mirrorcoat/psywave/superfang)
        if let Some(m) = self.active_move.as_ref().and_then(|m| m.id) {
            if active_move_has_callback(self, dex, m, dex.known.damage_callback) {
                return damage_callback(self, dex, m, source, target);
            }
        }
        if let Some(dk) = damage_kind {
            return match dk {
                crate::dex::FixedDamage::Level => DamageResult::Damage(self.poke(source).level as f64),
                crate::dex::FixedDamage::Amount(n) => DamageResult::Damage(n as f64),
            };
        }
        // basePowerCallback
        if let Some(m) = self.active_move.as_ref().and_then(|m| m.id) {
            if active_move_has_callback(self, dex, m, dex.known.base_power_callback) {
                match base_power_callback(self, dex, m, source, target, base_power) {
                    Some(bp) => base_power = bp,
                    // JS `null`/false base power propagates like 0-but-not-0
                    None => return DamageResult::Null,
                }
            }
        }
        if base_power == 0 {
            return DamageResult::Undefined;
        }
        // #52 Castle PBS: Rage multiplies BP by max(1, counter) (`1x, 1x, 2x, 3x...`).
        let move_id_opt = self.active_move.as_ref().and_then(|m| m.id);
        if self.is_castle() && move_id_opt == dex.known_moves.rage {
            if let Some(rc) = crate::cond_id!(dex, "rage") {
                if let Some(vs) = self.poke(source).volatile(rc) {
                    let mult = vs.get_int(crate::state::DK::Counter).max(1) as i32;
                    base_power = base_power.saturating_mul(mult);
                }
            }
        }
        base_power = clamp_int_range(base_power as f64, Some(1.0), None) as i32;

        // crit
        let crit_ratio = self
            .run_event(
                dex,
                &ev::ModifyCritRatio,
                EvTarget::Poke(source),
                Some(target),
                move_eff,
                Some(RV::Num(crit_ratio_data as f64)),
                false,
                false,
            )
            .as_num();
        let crit_ratio = clamp_int_range(crit_ratio, Some(0.0), Some(5.0)) as usize;
        const CRIT_MULT: [u32; 6] = [0, 16, 8, 4, 3, 2];
        let mut is_crit = will_crit.unwrap_or(false);
        if will_crit.is_none() && crit_ratio > 0 {
            // #23 Castle PBS: base crit stage 0 = 17/256 (PS: 1/16).
            is_crit = if self.is_castle() && crit_ratio == 1 {
                self.prng.random_chance(17, 256)
            } else {
                self.prng.random_chance(1, CRIT_MULT[crit_ratio])
            };
        }
        if is_crit
            && self
                .run_event(dex, &ev::CriticalHit, EvTarget::Poke(target), None, move_eff, None, false, false)
                .truthy()
        {
            self.active_move.as_mut().unwrap().hit_data_mut_side(target.side).0 = true;
        }

        // BasePower event (after crit calc)
        let bp_rv = if is_confusion {
            // temporarily restore base move type
            let base_type = self.active_move.as_ref().unwrap().base_move_type.clone();
            self.active_move.as_mut().unwrap().move_type = base_type;
            let rv = self.run_event(
                dex,
                &ev::BasePower,
                EvTarget::Poke(source),
                Some(target),
                move_eff,
                Some(RV::Num(base_power as f64)),
                true,
                false,
            );
            self.active_move.as_mut().unwrap().move_type = dex.known_types.unknown;
            rv
        } else {
            self.run_event(
                dex,
                &ev::BasePower,
                EvTarget::Poke(source),
                Some(target),
                move_eff,
                Some(RV::Num(base_power as f64)),
                true,
                false,
            )
        };
        let base_power = bp_rv.as_num();
        if base_power == 0.0 {
            return DamageResult::Zero;
        }
        let base_power = clamp_int_range(base_power, Some(1.0), None);

        let mut level = self.poke(source).level as f64;
        // Beat Up: level + '-activate' (stat overrides follow the stat fetch)
        let beatup_first = self
            .active_move
            .as_ref()
            .and_then(|m| m.allies.as_ref())
            .and_then(|a| a.first().copied());
        if let Some(first) = beatup_first {
            let ss = self.poke_str(source);
            let of = format!("[of] {}", self.poke(first).name);
            self.add(&["-activate", &ss, "move: Beat Up", &of]);
            level = self.poke(first).level as f64;
        }
        let is_physical = category == Category::Physical;
        let atk_stat = if is_physical { 0 } else { 2 };
        let def_stat = if is_physical { 1 } else { 3 };

        let mut unboosted = false;
        let mut noburndrop = false;
        if is_crit {
            if !suppress_messages {
                let ts = self.poke_str(target);
                self.add(&["-crit", &ts]);
            }
            if self.poke(source).boosts[atk_stat] <= self.poke(target).boosts[def_stat] {
                unboosted = true;
                noburndrop = true;
            }
        }

        let mut attack = self.get_stat(dex, source, atk_stat, unboosted, noburndrop, false) as f64;
        let mut defense = self.get_stat(dex, target, def_stat, unboosted, false, false) as f64;

        // Beat Up: base-stat overrides, then allies.shift()
        if let Some(first) = beatup_first {
            attack = dex.species.get(self.poke(first).species).base_stats.atk as f64;
            defense = dex.species.get(self.poke(target).species).base_stats.def as f64;
            if let Some(allies) = self.active_move.as_mut().and_then(|m| m.allies.as_mut()) {
                allies.remove(0);
            }
        }

        if ignore_offensive {
            attack = self.get_stat(dex, source, atk_stat, true, true, false) as f64;
        }
        if ignore_defensive {
            defense = self.get_stat(dex, target, def_stat, true, true, false) as f64;
        }

        // gen2stadium2nc2000: Gen 2 Present glitch — attack fixed at 10,
        // defense = type index of the attacker's LAST type, level = type
        // index of the defender's LAST type (JS `|| 1` maps Normal's 0 and
        // unlisted types to 1).
        let is_present = self
            .active_move
            .as_ref()
            .and_then(|m| m.id)
            .map(|m| dex.moves.key(m) == "present")
            .unwrap_or(false);
        if is_present {
            let type_index = |name: &str| -> f64 {
                let i = match name {
                    "Fighting" => 1,
                    "Flying" => 2,
                    "Poison" => 3,
                    "Ground" => 4,
                    "Rock" => 5,
                    "Bug" => 7,
                    "Ghost" => 8,
                    "Steel" => 9,
                    "Fire" => 20,
                    "Water" => 21,
                    "Grass" => 22,
                    "Electric" => 23,
                    "Psychic" => 24,
                    "Ice" => 25,
                    "Dragon" => 26,
                    "Dark" => 27,
                    _ => 1, // Normal (0) and unlisted types fall back to 1
                };
                i as f64
            };
            let att = self.poke(source).types;
            let def = self.poke(target).types;
            let att_last = att.t[(att.n.max(1) - 1) as usize];
            let def_last = def.t[(def.n.max(1) - 1) as usize];
            if self.is_castle() {
                // #25 Castle PBS Present v0.3 formula (majin_damagepzt.js + present_bug.txt):
                // - level_term = def_type2 * 6 (instead of floor(lv*2/5)+2)
                // - atk = 1 / (2 - normal_aishou) scaled by Atk stage, Thick Club, Burn
                // - def = att_type2 (Normal 0 -> 1) scaled by Def stage, Metal Powder, Reflect
                let total_mod = self.run_effectiveness(dex, target);
                let aishou: f64 = match total_mod {
                    m if m <= -2 => 0.25,
                    -1 => 0.5,
                    0 => 1.0,
                    1 => 2.0,
                    _ => 4.0,
                };
                let mut p_att = 1.0 / (2.0 - aishou);
                let mut p_def = type_index(dex.type_name(att_last));
                let p_lvl = type_index(dex.type_name(def_last));
                if !unboosted {
                    let ab = self.poke(source).boosts[stat_idx::ATK].clamp(-6, 6);
                    if ab > 0 {
                        p_att *= (2 + ab as i32) as f64 / 2.0;
                    } else if ab < 0 {
                        p_att *= 2.0 / (2 - ab as i32) as f64;
                    }
                    let db = self.poke(target).boosts[stat_idx::DEF].clamp(-6, 6);
                    if db > 0 {
                        p_def *= (2 + db as i32) as f64 / 2.0;
                    } else if db < 0 {
                        p_def *= 2.0 / (2 - db as i32) as f64;
                    }
                }
                let ki = &dex.known_items;
                let ks = &dex.known_species;
                if self.poke(source).item == ki.thickclub
                    && (Some(self.poke(source).species) == ks.cubone
                        || Some(self.poke(source).species) == ks.marowak)
                {
                    p_att *= 2.0;
                }
                if self.poke(target).item == ki.metalpowder
                    && Some(self.poke(target).base_species) == ks.ditto
                {
                    // DamageCalc.java:444 — leave unfloored.
                    p_def *= 1.5;
                }
                if !unboosted {
                    let dt = crate::compact::dex_tables(dex);
                    if dt
                        .refl_cond
                        .is_some_and(|c| self.sides[target.side as usize].has_side_condition(c))
                    {
                        p_def *= 2.0;
                    }
                }
                if p_att > 999.0 {
                    p_att = 999.0;
                }
                if p_def > 999.0 {
                    p_def = 999.0;
                }
                if !noburndrop && self.poke(source).status == Status::Brn {
                    // DamageCalc.java:204-217, 416 — unfloored halving (no 0 -> 1 clamp).
                    p_att *= 0.5;
                }
                if p_def <= 0.0 {
                    p_def = 1.0;
                }
                let mut damage = (p_lvl * 6.0 * base_power * p_att / p_def / 50.0).floor();
                if is_crit {
                    damage *= 2.0;
                }
                let rv = self.run_event(
                    dex,
                    &ev::ModifyDamage,
                    EvTarget::Poke(source),
                    Some(target),
                    move_eff,
                    Some(RV::Num(damage)),
                    false,
                    false,
                );
                damage = rv.as_num().floor();
                damage = damage.clamp(0.0, 997.0) + 2.0;
                if self.poke(source).has_type(dex.known_types.normal) {
                    damage += (damage / 2.0).floor();
                }
                if total_mod < 0 {
                    if !suppress_messages {
                        let ts = self.poke_str(target);
                        self.add(&["-resisted", &ts]);
                    }
                    damage = (damage * aishou).floor();
                }
                if self.triple_kick_mult >= 2 {
                    damage *= self.triple_kick_mult as f64;
                }
                if !no_damage_variance && damage > 0.0 {
                    let mode = self.prng.damage_roll_mode();
                    if mode == DamageRollMode::Exact {
                        damage = self.prng.apply_damage_variance(damage);
                    } else {
                        let context = self.damage_roll_context(dex, target);
                        damage = self.prng.apply_damage_variance_with_context(damage, Some(&context));
                    }
                }
                return DamageResult::Damage(damage);
            }
            attack = 10.0;
            defense = type_index(dex.type_name(att_last));
            level = type_index(dex.type_name(def_last));
            self.hint("Gen 2 Present has a glitched damage calculation using the secondary types of the Pokemon for the Attacker's Level and Defender's Defense.", true);
        }

        if self.is_castle() {
            // #19 Castle PBS: apply Explosion/Selfdestruct Def/2 AFTER 999/ovfl and BEFORE >=256 /4 check!
            if selfdestruct && def_stat == 1 {
                defense = clamp_int_range((defense / 2.0).floor(), Some(1.0), None);
            }
            if attack >= 256.0 || defense >= 256.0 {
                attack = clamp_int_range((attack / 4.0).floor(), Some(1.0), None);
                defense = clamp_int_range((defense / 4.0).floor(), Some(1.0), None);
            }
        } else {
            // stadium2 rollover fix
            if attack >= 256.0 || defense >= 256.0 {
                attack = clamp_int_range(
                    (clamp_int_range(attack, Some(1.0), Some(999.0)) / 4.0).floor(),
                    Some(1.0),
                    None,
                );
                defense = clamp_int_range(
                    (clamp_int_range(defense, Some(1.0), Some(999.0)) / 4.0).floor(),
                    Some(1.0),
                    None,
                );
            }

            if selfdestruct && def_stat == 1 {
                defense = clamp_int_range((defense / 2.0).floor(), Some(1.0), None);
            }
        }

        let mut damage = level * 2.0;
        damage = (damage / 5.0).floor();
        damage += 2.0;
        damage *= base_power;
        damage *= attack;
        damage = (damage / defense).floor();
        damage = (damage / 50.0).floor();
        if is_crit {
            damage *= 2.0;
        }
        let rv = self.run_event(
            dex,
            &ev::ModifyDamage,
            EvTarget::Poke(source),
            Some(target),
            move_eff,
            Some(RV::Num(damage)),
            false,
            false,
        );
        damage = rv.as_num().floor();
        let kt = &dex.known_types;
        if self.is_castle() {
            // #34 Castle PBS: Dragon Scale boosts Dragon 1.1x (Dragon Fang is inert in items.rs).
            if mv_type == kt.dragon
                && self.poke(source).item.is_some()
                && self.poke(source).item == dex.known_items.dragonscale
            {
                damage = (damage * 1.1).floor();
            }
            // #42 Castle PBS: Struggle benefits from Pink Bow / Polkadot Bow 1.1x.
            if move_id_opt == dex.known_moves.struggle {
                let it = self.poke(source).item;
                if it.is_some()
                    && (it == dex.known_items.pinkbow || it == dex.known_items.polkadotbow)
                {
                    damage = (damage * 1.1).floor();
                }
            }
            damage = damage.clamp(0.0, 997.0);
        } else {
            damage = clamp_int_range(damage, Some(1.0), Some(997.0));
        }
        damage += 2.0;

        if self.is_castle() {
            // #26 Castle PBS: Rollout + Defense Curl multiplier applies AFTER +2 and BEFORE weather/STAB/eff/random!
            if move_id_opt == dex.known_moves.rollout {
                if let Some(mult) = self.active_move.as_ref().and_then(|am| am.magnitude) {
                    if mult > 1 {
                        damage *= mult as f64;
                    }
                }
            }
        }

        // weather modifiers
        let rain = self.field.weather.is_some() && self.field.weather == crate::cond_id!(dex, "raindance");
        let sun = self.field.weather.is_some() && self.field.weather == crate::cond_id!(dex, "sunnyday");
        let is_solarbeam = self.active_move.as_ref().unwrap().id.map(|m| dex.move_static(m).is_solarbeam).unwrap_or(false);
        if (mv_type == kt.water && rain) || (mv_type == kt.fire && sun) {
            damage = (damage * 1.5).floor();
        } else if ((mv_type == kt.fire || is_solarbeam) && rain) || (mv_type == kt.water && sun) {
            damage = (damage / 2.0).floor();
        }

        // STAB (#42 Castle PBS: Struggle gets Normal 1.5x STAB even though effectiveness is typeless).
        let stab_type = if self.is_castle() && move_id_opt == dex.known_moves.struggle {
            kt.normal
        } else {
            mv_type
        };
        if stab_type != kt.unknown && self.poke(source).has_type(stab_type) {
            damage += (damage / 2.0).floor();
        }

        // type effectiveness
        let total_type_mod = self.run_effectiveness(dex, target);
        if total_type_mod > 0 {
            if !suppress_messages {
                let ts = self.poke_str(target);
                self.add(&["-supereffective", &ts]);
            }
            damage *= 2.0;
            if total_type_mod >= 2 {
                damage *= 2.0;
            }
        }
        if total_type_mod < 0 {
            if !suppress_messages {
                let ts = self.poke_str(target);
                self.add(&["-resisted", &ts]);
            }
            damage = (damage / 2.0).floor();
            if total_type_mod <= -2 {
                damage = (damage / 2.0).floor();
            }
        }

        if self.is_castle() {
            // #51 Castle PBS (`MoveCalc.java:8238-8283`, `DamageCalc.java:1195`):
            // Triple Kick keeps BP 10 and multiplies post-type-compat damage by `hit_k`
            // before random roll, leaking its 2nd/3rd hit multiplier to the same-turn
            // second actor (excluding Rollout, Fury Cutter, fixed damage, and confusion self-hit).
            if move_id_opt == dex.known_moves.triplekick {
                let hit = self.active_move.as_ref().map(|am| am.hit).unwrap_or(1).max(1);
                if hit > 1 {
                    damage *= hit as f64;
                }
            } else if self.triple_kick_mult >= 2
                && !is_confusion
                && move_id_opt != dex.known_moves.rollout
                && move_id_opt != dex.known_moves.furycutter
            {
                damage *= self.triple_kick_mult as f64;
            }
        }

        // random factor (#30 Castle PBS: always roll variance even at damage == 1, `DamageCalc.java:1208-1211`).
        if !no_damage_variance && (damage > 1.0 || (self.is_castle() && damage > 0.0)) {
            let mode = self.prng.damage_roll_mode();
            if mode == DamageRollMode::Exact {
                damage = self.prng.apply_damage_variance(damage);
            } else {
                let context = self.damage_roll_context(dex, target);
                damage = self.prng.apply_damage_variance_with_context(damage, Some(&context));
            }
        }

        // #30 Castle PBS: final damage 0 is allowed (no min-1 clamp).
        if !self.is_castle() && base_power != 0.0 && damage.floor() == 0.0 {
            return DamageResult::Damage(1.0);
        }
        DamageResult::Damage(damage)
    }
}

/// The confusion self-hit entry point (getDamage on a synthetic move without
/// disturbing the current active move… PS passes the fake move object into
/// actions.getDamage, which reads only the move argument — but our getDamage
/// reads battle.active_move, so swap it in and out).
pub fn get_damage_synthetic(
    b: &mut Battle,
    dex: &Dex,
    source: PokeId,
    target: PokeId,
    fake: ActiveMove,
) -> Option<f64> {
    let saved = b.active_move.take();
    let saved_pokemon = b.active_pokemon;
    let saved_target = b.active_target;
    b.active_move = Some(fake);
    let result = b.get_damage(dex, source, target, false);
    b.active_move = saved;
    b.active_pokemon = saved_pokemon;
    b.active_target = saved_target;
    match result {
        DamageResult::Damage(d) => Some(d),
        DamageResult::Zero => Some(0.0),
        _ => None,
    }
}

/// PS getDamage return: number | 0 | undefined | false | null.
#[derive(Clone, Debug, PartialEq)]
pub enum DamageResult {
    Damage(f64),
    Zero,
    Undefined,
    False,
    Null,
}

/// PS moveHit/tryMoveHit outcome: number | undefined (success, no damage) |
/// false (fail).
#[derive(Clone, Debug, PartialEq)]
pub enum MoveOutcome {
    Damage(f64),
    Undefined,
    Fail,
}

impl MoveOutcome {
    pub fn num(&self) -> Option<f64> {
        match self {
            MoveOutcome::Damage(d) => Some(*d),
            _ => None,
        }
    }
}

/// Which move data block a moveHit call applies.
#[derive(Clone, Debug)]
pub enum MoveHitData {
    Primary,
    Sub(HitEffect),
}

/// JS truthiness tri-state (false | null | true) with `||` chaining.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tri {
    False,
    Null,
    True,
}

impl Tri {
    /// JS `a || b`: a if truthy else b.
    fn or(self, b: Tri) -> Tri {
        if self == Tri::True {
            self
        } else {
            b
        }
    }

    fn from_rv(rv: &RV) -> Tri {
        match rv {
            RV::Null | RV::Undef => Tri::Null,
            RV::False => Tri::False,
            _ => Tri::True,
        }
    }
}

/// Flattened view of the effective move data for a hit.
struct EffectiveMoveData {
    has_boosts: bool,
    boosts: SparseBoosts,
    status: Option<&'static str>,
    volatile_status: Option<&'static str>,
    side_condition: Option<&'static str>,
    weather: Option<&'static str>,
    heal: Option<(i32, i32)>,
    self_effect: Option<HitEffect>,
    secondaries: smallvec::SmallVec<[HitEffect; 2]>,
    force_switch: bool,
    self_switch: bool,
}

#[cfg(test)]
mod tests {
    use crate::battle::PokemonSet;
    use crate::dex::Dex;
    use crate::state::{Battle, Status};

    fn load_dex() -> Dex {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/gen2stadium2.json");
        Dex::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn mk(species: &str, moves: &[&str]) -> PokemonSet {
        serde_json::from_value(serde_json::json!({
            "name": species, "species": species, "item": "", "ability": "No Ability",
            "moves": moves, "level": 50,
            "evs": {"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255},
            "ivs": {"hp":30,"atk":30,"def":30,"spa":30,"spd":30,"spe":30},
            "happiness": 255
        }))
        .unwrap()
    }

    #[test]
    fn nested_sleep_talk_does_not_clobber_active_move_or_emit_ohko() {
        let dex = load_dex();
        let p1 = vec![
            mk("Aerodactyl", &["Horn Drill", "Slash"]),
            mk("Snorlax", &["Double-Edge", "Sleep Talk"]),
        ];
        let p2 = vec![
            mk("Snorlax", &["Sleep Talk", "Horn Drill"]),
            mk("Jynx", &["Lovely Kiss", "Psychic"]),
        ];
        let mut b = Battle::from_fixture(&dex, "1,2,3,4", &p1, &p2).unwrap();
        b.choose(&dex, 0, "team 1,2").unwrap();
        b.choose(&dex, 1, "team 1,2").unwrap();
        b.log.clear();

        // Force P2 Snorlax asleep so Sleep Talk actually executes Horn Drill.
        let p2_act = b.active_id(1).unwrap();
        b.try_set_status(&dex, p2_act, "slp", None, super::EffectHandle::None);
        b.poke_mut(p2_act).status_state.set_int(crate::state::DK::Time, 3);
        b.poke_mut(p2_act).status_state.set_int(crate::state::DK::StartTime, 3);

        // Faster Aerodactyl hits sleeping P2 Snorlax with Slash, then Snorlax uses Sleep Talk (only Horn Drill is pickable).
        b.choose(&dex, 0, "move slash").unwrap();
        b.choose(&dex, 1, "move sleeptalk").unwrap();

        let p2_after = b.poke(p2_act);
        assert_eq!(p2_after.times_attacked, 1, "nested Sleep Talk must not self-credit times_attacked");
        let attackers: Vec<_> = p2_after.attacked_by.iter().map(|a| a.source).collect();
        assert_eq!(attackers, vec![b.active_id(0).unwrap()], "get_last_attacked_by must still point to foe, not self");
        assert!(
            !b.log.iter().any(|l| l.starts_with("|-ohko|")),
            "missed inner OHKO must not emit |-ohko| on outer Sleep Talk: {:?}",
            b.log
        );
    }

    #[test]
    fn nested_metronome_does_not_self_credit_attacked_by() {
        let dex = load_dex();
        // Put Togetic (Metronome) slower than Jolteon so Jolteon hits first and Togetic retaliates with Metronome.
        let p1 = vec![mk("Jolteon", &["Quick Attack", "Thunderbolt"])];
        let p2 = vec![mk("Togetic", &["Metronome", "Tackle"])];
        // Sweep a few seeds until Metronome picks a move without killing Jolteon or itself.
        let mut checked = 0;
        for seed in 1..20u64 {
            let mut b = Battle::from_fixture(&dex, &format!("{seed},2,3,4"), &p1, &p2).unwrap();
            b.choose(&dex, 0, "team 1").unwrap();
            b.choose(&dex, 1, "team 1").unwrap();
            b.choose(&dex, 0, "move quickattack").unwrap();
            b.choose(&dex, 1, "move metronome").unwrap();
            let p2_act = b.active_id(1).unwrap();
            if b.poke(p2_act).hp > 0 {
                let p2_after = b.poke(p2_act);
                assert!(
                    p2_after.attacked_by.iter().all(|a| a.source != p2_act),
                    "nested Metronome must never attribute attack to user: {:?}",
                    p2_after.attacked_by
                );
                assert_eq!(p2_after.times_attacked, 1);
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}
