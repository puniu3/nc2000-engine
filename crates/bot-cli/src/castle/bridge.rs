//! Thin bridge from pure `castle-wire` decoded states (`TurnForm`, `PdatState`, `LlogState`,
//! `PreviewMon`) to engine-agnostic `|request|` JSON and bidirectional `ActionTable`.
//!
//! Contains ZERO HTML parsing, ZERO `nc2000-bot` dependency, and ZERO Gen 2 / Castle
//! battle simulation rules.

use std::collections::BTreeMap;

use castle_wire::{
    LlogState, MoveOption, OptionKind, OptionStatus, PdatState, PreviewMon, TurnForm, TurnPhase,
};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use serde_json::{json, Value};

use crate::castle::brain::OwnTrackerView;

/// Bidirectional map between `ProtocolAgent` choice strings (`"move thunderbolt"`,
/// `"switch 2"`) and actual Castle `<select Name="MOVE">` form values (`"W1"`, `"C2"`, `"A"`).
#[derive(Clone, Debug, Default)]
pub struct ActionTable {
    /// `"move <id>"` / `"switch <1-based-pos>"` -> Castle form `<option value=...>`
    pub bindings: BTreeMap<String, String>,
    /// Castle `Value="A"` option if present (locked / recharge / charge / Struggle).
    pub auto_value: Option<String>,
}

impl ActionTable {
    pub fn resolve(&self, agent_choice: &str) -> Option<(String, &'static str)> {
        let trimmed = agent_choice.trim();
        if let Some(v) = self.bindings.get(trimmed) {
            return Some((v.clone(), "exact-binding"));
        }
        if let Some(mv) = trimmed.strip_prefix("move ") {
            let norm_key = if toid(mv).starts_with("hiddenpower") {
                "move hiddenpower".to_string()
            } else {
                format!("move {}", toid(mv))
            };
            if let Some(v) = self.bindings.get(&norm_key) {
                return Some((v.clone(), "norm-move-binding"));
            }
            if let Some(auto) = &self.auto_value {
                return Some((auto.clone(), "auto-move"));
            }
        }
        None
    }
}

/// Build the Team Preview `|request|` JSON for `ProtocolAgent::on_request`.
pub fn build_preview_request_json(
    dex: &Dex,
    my_side: usize,
    own_sets: &[PokemonSet],
    preview_own: &[PreviewMon],
) -> String {
    let side_id = if my_side == 0 { "p1" } else { "p2" };
    let pokemon: Vec<Value> = own_sets
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let sp = preview_own
                .get(i)
                .map(|p| p.species.as_str())
                .unwrap_or(&s.species);
            let lv = preview_own.get(i).map(|p| p.level).unwrap_or(s.level);
            let g = preview_own
                .get(i)
                .map(|p| p.gender.as_str())
                .or(s.gender.as_deref())
                .unwrap_or("");
            let details = if g.is_empty() {
                format!("{sp}, L{lv}")
            } else {
                format!("{sp}, L{lv}, {g}")
            };
            let moves: Vec<String> = s.moves.iter().map(|m| toid(m)).collect();
            let [max_hp, atk, def, spa, spd, spe] = estimate_set_stats(dex, s, lv);
            json!({
                "ident": format!("{side_id}: {sp}"),
                "details": details,
                "condition": format!("{max_hp}/{max_hp}"),
                "active": false,
                "stats": {
                    "atk": atk,
                    "def": def,
                    "spa": spa,
                    "spd": spd,
                    "spe": spe,
                },
                "moves": moves,
                "item": toid(&s.item),
            })
        })
        .collect();
    json!({
        "teamPreview": true,
        "maxChosenTeamSize": 3,
        "side": {
            "id": side_id,
            "pokemon": pokemon,
        }
    })
    .to_string()
}

/// Build the authoritative Castle battle / forced-switch `|request|` JSON AND `ActionTable`
/// directly from `TurnForm`, `PdatState`, `LlogState`, and an [`OwnTrackerView`].
#[allow(clippy::too_many_arguments)]
pub fn build_battle_request<V: OwnTrackerView + ?Sized>(
    dex: &Dex,
    my_side: usize,
    own_sets: &[PokemonSet],
    preview_own: &[PreviewMon],
    picked: &[usize; 3],
    form: &TurnForm,
    pdat: Option<&PdatState>,
    llog: Option<&LlogState>,
    tracker: &V,
) -> Result<(String, ActionTable), String> {
    let phase = form.phase;
    let side_id = if my_side == 0 { "p1" } else { "p2" };
    let mut table = ActionTable::default();

    // 1. Determine active roster slot (must be one of `picked`).
    //    On `ACTION=CHANGE`, the active mon is fainted and therefore CANNOT be a
    //    living bench switch option (`hp > 0`) when distinct species exist.
    let living_switch_sps: Vec<&str> = if phase == TurnPhase::Change {
        form.options
            .iter()
            .filter(|o| o.kind == OptionKind::Switch && o.hp.is_none_or(|h| h > 0))
            .filter_map(|o| o.species_id.as_deref())
            .collect()
    } else {
        Vec::new()
    };
    let slot_ok_for_change = |slot: usize| -> bool {
        if phase != TurnPhase::Change || living_switch_sps.is_empty() {
            return true;
        }
        let sp = preview_own.get(slot).map(|p| p.species_id.as_str());
        // Reject a candidate whose species is uniquely claimed by a living switch option.
        let Some(sp) = sp else {
            return true;
        };
        let picked_same_sp = picked
            .iter()
            .filter(|&&s| preview_own.get(s).is_some_and(|p| p.species_id == sp))
            .count();
        let living_same_sp = living_switch_sps.iter().filter(|&&x| x == sp).count();
        living_same_sp < picked_same_sp
    };

    let top_sp = form.active_sides[my_side].species_id.as_deref();
    let active_slot = top_sp
        .and_then(|sp| {
            picked.iter().copied().find(|&slot| {
                preview_own.get(slot).is_some_and(|p| p.species_id == sp)
                    && slot_ok_for_change(slot)
            })
        })
        .or_else(|| {
            tracker
                .side_active_slot(my_side)
                .filter(|&s| picked.contains(&s) && slot_ok_for_change(s))
        })
        .or_else(|| {
            llog.and_then(|t| t.active_slot[my_side])
                .filter(|&s| picked.contains(&s) && slot_ok_for_change(s))
        })
        .or_else(|| {
            if phase.is_force_switch() {
                picked.iter().copied().find(|&slot| slot_ok_for_change(slot))
            } else {
                None
            }
        })
        .unwrap_or(picked[0]);

    // 2. Party order: active mon FIRST (position 0 -> `switch 1`), then the other 2 picked mons.
    let mut party_slots = vec![active_slot];
    for &slot in picked {
        if slot != active_slot {
            party_slots.push(slot);
        }
    }

    // 3. Validate PDAT freshness against confirmed faints, live form HP/status/PP, and
    //    synced tracker state before trusting it.
    let pdat = pdat.filter(|pd| {
        !pdat_contradicts_live_state(
            pd,
            my_side,
            preview_own,
            &party_slots,
            picked,
            form,
            llog,
            tracker,
        )
    });

    // 4. Build `side.pokemon` with authoritative HP/status/item from PDAT + top table + `<select>` + LLOG + tracker.
    let mut side_pokemon = Vec::with_capacity(party_slots.len());
    let mut pdat_used = vec![false; pdat.map_or(0, |p| p.mons.len())];
    let mut active_pdat_moves: Option<Vec<(String, i32)>> = None;

    for (pos_idx, &slot) in party_slots.iter().enumerate() {
        let is_active = pos_idx == 0;
        let set = own_sets
            .get(slot)
            .ok_or_else(|| format!("own_sets missing slot {slot}"))?;
        let pm = preview_own.get(slot);
        let sp_id = pm
            .map(|p| p.species_id.as_str())
            .unwrap_or_else(|| set.species.as_str());
        let sp_name = pm.map(|p| p.species.as_str()).unwrap_or(&set.species);
        let lv = pm.map(|p| p.level).unwrap_or(set.level);
        let gender = pm
            .map(|p| p.gender.as_str())
            .or(set.gender.as_deref())
            .unwrap_or("");
        let details = if gender.is_empty() {
            format!("{sp_name}, L{lv}")
        } else {
            format!("{sp_name}, L{lv}, {gender}")
        };

        // Match PDAT row uniquely (supports duplicate species on own team).
        let pdat_mon = pdat.and_then(|pd| {
            pd.mons.iter().enumerate().find_map(|(pi, m)| {
                if !pdat_used[pi] && m.species_id.as_deref() == Some(sp_id) && m.level == lv {
                    pdat_used[pi] = true;
                    Some(m)
                } else {
                    None
                }
            })
        });
        if is_active {
            if let Some(pm_row) = pdat_mon {
                active_pdat_moves = Some(
                    pm_row
                        .moves
                        .iter()
                        .map(|m| (m.move_id.clone(), m.pp))
                        .collect(),
                );
            }
        }

        // Match `<option value="C...">` for bench mons.
        let sw_opt = if !is_active {
            find_switch_option(&form.options, picked, slot, sp_id)
        } else {
            None
        };

        let tracked_fainted = llog
            .and_then(|t| t.fainted[my_side].get(slot).copied())
            .unwrap_or(false)
            || tracker.mon_fainted(my_side, slot);
        let tracked_hp_pair = llog
            .and_then(|t| t.last_hp[my_side].get(slot).copied())
            .flatten();
        let tracked_cur_hp = llog
            .and_then(|t| t.last_cur_hp[my_side].get(slot).copied())
            .flatten();

        let [fallback_max, atk, def, spa, spd, spe] = estimate_set_stats(dex, set, lv);
        let is_known_fainted = (is_active && phase == TurnPhase::Change)
            || tracked_fainted
            || sw_opt.is_some_and(|o| o.hp == Some(0));
        let (hp, max_hp) = if is_known_fainted {
            let mhp = pdat_mon
                .map(|m| m.max_hp.max(1))
                .or_else(|| {
                    is_active
                        .then_some(form.active_sides[my_side].max_hp)
                        .flatten()
                        .map(|m| m.max(1))
                })
                .or_else(|| sw_opt.and_then(|o| o.max_hp).map(|m| m.max(1)))
                .or_else(|| tracked_hp_pair.map(|(_, m)| m.max(1)))
                .unwrap_or(fallback_max);
            (0, mhp)
        } else if let Some(m) = pdat_mon {
            (m.hp, m.max_hp.max(1))
        } else if let (true, Some(cur_hp), Some(cur_max)) = (
            is_active,
            form.active_sides[my_side].hp,
            form.active_sides[my_side].max_hp,
        ) {
            (cur_hp, cur_max.max(1))
        } else if let Some(o) = sw_opt {
            (
                o.hp.unwrap_or(fallback_max),
                o.max_hp.unwrap_or(fallback_max).max(1),
            )
        } else if let Some((c, m)) = tracked_hp_pair {
            (c, m.max(1))
        } else if let Some(c) = tracked_cur_hp {
            (c.min(fallback_max), fallback_max)
        } else {
            (fallback_max, fallback_max)
        };

        let tracked_st = tracker.mon_status_str(my_side, slot);
        let raw_st = if hp <= 0 {
            "fnt".to_string()
        } else if let Some(m) = pdat_mon {
            m.status.clone()
        } else if is_active && form.active_sides[my_side].status_parsed {
            form.active_sides[my_side].status.clone()
        } else if let Some(o) = sw_opt {
            match &o.status {
                OptionStatus::Explicit(s) => s.clone(),
                OptionStatus::MaskedDot => {
                    // Castle `INPUT` bench options mask any status as `●`; recover exact ailment from tracker.
                    tracked_st.to_string()
                }
                OptionStatus::None => String::new(),
            }
        } else {
            tracked_st.to_string()
        };

        // Preserve `tox` from tracker when Castle top table / PDAT shows generic `毒` (`psn`).
        let status = if hp <= 0 {
            "fnt".to_string()
        } else if raw_st == "psn" && is_active && tracked_st == "tox" {
            "tox".to_string()
        } else {
            raw_st
        };

        let condition = if hp <= 0 {
            "0 fnt".to_string()
        } else if status.is_empty() {
            format!("{hp}/{max_hp}")
        } else {
            format!("{hp}/{max_hp} {status}")
        };

        let item = pdat_mon
            .map(|m| m.item.clone())
            .or_else(|| {
                llog.and_then(|t| t.item_override[my_side].get(slot))
                    .and_then(|o| o.clone())
            })
            .unwrap_or_else(|| toid(&set.item));

        let moves: Vec<String> = set.moves.iter().map(|m| toid(m)).collect();
        side_pokemon.push(json!({
            "ident": format!("{side_id}: {sp_name}"),
            "details": details,
            "condition": condition,
            "active": is_active,
            "stats": {
                "atk": atk,
                "def": def,
                "spa": spa,
                "spd": spd,
                "spe": spe,
            },
            "moves": moves,
            "item": item,
        }));

        // Bind legal switch option in `ActionTable` (1-based index into `party_slots`).
        if !is_active {
            if let Some(opt) = sw_opt {
                if opt.hp.is_none_or(|h| h > 0) {
                    table
                        .bindings
                        .insert(format!("switch {}", pos_idx + 1), opt.value.clone());
                }
            }
        }
    }

    let side_obj = json!({
        "id": side_id,
        "pokemon": side_pokemon,
    });

    if phase.is_force_switch() {
        return Ok((
            json!({
                "forceSwitch": [true],
                "side": side_obj,
            })
            .to_string(),
            table,
        ));
    }

    // 4. Build `active[0].moves` and `ActionTable` move bindings from `<select Name="MOVE">`.
    let move_opts: Vec<&MoveOption> = form
        .options
        .iter()
        .filter(|o| o.kind == OptionKind::Move)
        .collect();
    let auto_opt = form.options.iter().find(|o| o.kind == OptionKind::Auto);
    if let Some(a) = auto_opt {
        table.auto_value = Some(a.value.clone());
    }

    let active_set = &own_sets[active_slot];
    let set_move_keys: Vec<String> = active_set
        .moves
        .iter()
        .map(|m| {
            let k = toid(m);
            if k.starts_with("hiddenpower") {
                "hiddenpower".to_string()
            } else {
                k
            }
        })
        .collect();

    let mut req_moves: Vec<Value> = Vec::new();
    let is_transformed = tracker.mon_is_transformed(my_side, active_slot);
    let has_foreign_move_opt = move_opts.iter().any(|o| {
        o.move_id
            .as_deref()
            .is_some_and(|mid| !set_move_keys.iter().any(|k| k == mid))
    });

    if !move_opts.is_empty() && !has_foreign_move_opt && !is_transformed {
        for (m_idx, key) in set_move_keys.iter().enumerate() {
            let opt = move_opts
                .iter()
                .copied()
                .find(|o| o.move_id.as_deref() == Some(key.as_str()))
                .or_else(|| {
                    move_opts
                        .iter()
                        .copied()
                        .find(|o| o.move_id.is_none() && o.slot_index == m_idx + 1)
                });
            let pdat_pp = active_pdat_moves.as_ref().and_then(|ms| {
                ms.iter()
                    .find(|(id, _)| id == key)
                    .map(|(_, pp)| *pp)
            });
            let maxpp = canonical_move_maxpp(dex, key);
            if let Some(o) = opt {
                let pp = o.pp.or(pdat_pp);
                let disabled = pp == Some(0);
                if !disabled {
                    table
                        .bindings
                        .insert(format!("move {key}"), o.value.clone());
                }
                req_moves.push(json!({
                    "id": key,
                    "pp": pp,
                    "maxpp": maxpp,
                    "disabled": disabled,
                }));
            } else {
                req_moves.push(json!({
                    "id": key,
                    "pp": pdat_pp,
                    "maxpp": maxpp,
                    "disabled": true,
                }));
            }
        }
    } else if !move_opts.is_empty() {
        // Transform / Mimic / Sketch: follow `<select>` `W1..W4` directly.
        for o in &move_opts {
            if let Some(mid) = &o.move_id {
                let disabled = o.pp == Some(0);
                if !disabled {
                    table
                        .bindings
                        .insert(format!("move {mid}"), o.value.clone());
                }
                let canonical_maxpp = canonical_move_maxpp(dex, mid);
                let maxpp = if is_transformed {
                    canonical_maxpp.map(|m| m.min(5)).or(Some(5))
                } else {
                    canonical_maxpp
                };
                req_moves.push(json!({
                    "id": mid,
                    "pp": o.pp,
                    "maxpp": maxpp,
                    "disabled": disabled,
                }));
            }
        }
    } else if let Some(a) = auto_opt {
        // Castle `Value="A"` (no W options): Recharge / 2-turn Charge / Thrash-Rollout lock / Encore / Bide / Struggle.
        let auto_key = tracker
            .own_active_auto_move()
            .unwrap_or_else(|| "struggle".to_string());
        let pdat_pp = active_pdat_moves.as_ref().and_then(|ms| {
            ms.iter()
                .find(|(id, _)| id == &auto_key)
                .map(|(_, pp)| *pp)
        });
        let maxpp = canonical_move_maxpp(dex, &auto_key);
        table
            .bindings
            .insert(format!("move {auto_key}"), a.value.clone());
        let mut entry = json!({
            "id": auto_key,
            "disabled": false,
        });
        if let Some(pp) = pdat_pp {
            entry["pp"] = json!(pp);
        }
        if let Some(mp) = maxpp {
            entry["maxpp"] = json!(mp);
        }
        req_moves.push(entry);
    }

    let trapped = !form
        .options
        .iter()
        .any(|o| o.kind == OptionKind::Switch && o.hp.is_none_or(|h| h > 0));

    Ok((
        json!({
            "active": [{
                "moves": req_moves,
                "trapped": trapped,
            }],
            "side": side_obj,
        })
        .to_string(),
        table,
    ))
}

fn castle_status_compatible(a: &str, b: &str) -> bool {
    fn norm(s: &str) -> &str {
        if s == "tox" { "psn" } else { s }
    }
    norm(a) == norm(b)
}

#[allow(clippy::too_many_arguments)]
fn pdat_contradicts_live_state<V: OwnTrackerView + ?Sized>(
    pdat: &PdatState,
    my_side: usize,
    preview_own: &[PreviewMon],
    party_slots: &[usize],
    picked: &[usize; 3],
    form: &TurnForm,
    llog: Option<&LlogState>,
    tracker: &V,
) -> bool {
    let mut used = vec![false; pdat.mons.len()];
    for (pos_idx, &slot) in party_slots.iter().enumerate() {
        let is_active = pos_idx == 0;
        let Some(pm) = preview_own.get(slot) else {
            continue;
        };
        let sp_id = pm.species_id.as_str();
        let lv = pm.level;
        let Some(pdat_mon) = pdat.mons.iter().enumerate().find_map(|(pi, m)| {
            if !used[pi] && m.species_id.as_deref() == Some(sp_id) && m.level == lv {
                used[pi] = true;
                Some(m)
            } else {
                None
            }
        }) else {
            continue;
        };
        let sw_opt = if !is_active {
            find_switch_option(&form.options, picked, slot, sp_id)
        } else {
            None
        };
        let tracked_fainted = llog
            .and_then(|t| t.fainted[my_side].get(slot).copied())
            .unwrap_or(false)
            || tracker.mon_fainted(my_side, slot);
        let is_known_fainted = (is_active && form.phase == TurnPhase::Change)
            || tracked_fainted
            || sw_opt.is_some_and(|o| o.hp == Some(0));
        if is_known_fainted && pdat_mon.hp > 0 {
            return true;
        }
        if is_active {
            if let Some(live_hp) = form.active_sides[my_side].hp {
                if pdat_mon.hp != live_hp {
                    return true;
                }
            } else if let Some(llog_hp) = llog
                .and_then(|t| t.last_cur_hp[my_side].get(slot).copied())
                .flatten()
            {
                if !is_known_fainted && pdat_mon.hp != llog_hp {
                    return true;
                }
            }
            if form.active_sides[my_side].status_parsed
                && !is_known_fainted
                && !castle_status_compatible(&pdat_mon.status, &form.active_sides[my_side].status)
            {
                return true;
            }
            if form.phase.is_force_switch() && !is_known_fainted && llog.is_some() {
                let tracked_st = tracker.mon_status_str(my_side, slot);
                if !castle_status_compatible(&pdat_mon.status, tracked_st) {
                    return true;
                }
            }
            // Verify live `<select>` W1..W4 PP agrees with PDAT move PP.
            for o in form.options.iter().filter(|o| o.kind == OptionKind::Move) {
                if let (Some(mid), Some(live_pp)) = (o.move_id.as_deref(), o.pp) {
                    if let Some(pmv) = pdat_mon.moves.iter().find(|m| m.move_id == mid) {
                        if pmv.pp != live_pp {
                            return true;
                        }
                    }
                }
            }
        } else if let Some(o) = sw_opt {
            if let Some(live_hp) = o.hp {
                if pdat_mon.hp != live_hp {
                    return true;
                }
            }
            if !is_known_fainted {
                match &o.status {
                    OptionStatus::None if !pdat_mon.status.is_empty() => return true,
                    OptionStatus::MaskedDot if pdat_mon.status.is_empty() => return true,
                    OptionStatus::Explicit(s)
                        if !castle_status_compatible(&pdat_mon.status, s) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn canonical_move_maxpp(dex: &Dex, move_id: &str) -> Option<i32> {
    dex.moves.id(move_id).map(|id| {
        let ms = dex.move_static(id);
        let pp_ups = if ms.no_pp_boosts { 0 } else { 3 };
        ms.pp + (ms.pp / 5) * pp_ups
    })
}

fn find_switch_option<'a>(
    options: &'a [MoveOption],
    picked: &[usize; 3],
    target_slot: usize,
    target_sp_id: &str,
) -> Option<&'a MoveOption> {
    // 1. Prefer exact `C{c_idx + 1}` matching BOTH picked index and species.
    if let Some(c_idx) = picked.iter().position(|&s| s == target_slot) {
        let want = format!("C{}", c_idx + 1);
        if let Some(opt) = options.iter().find(|o| {
            o.kind == OptionKind::Switch
                && o.value == want
                && o.species_id.as_deref() == Some(target_sp_id)
        }) {
            return Some(opt);
        }
    }
    // 2. Match by species_id (handles Castle reordered C1..C3 slots).
    if let Some(opt) = options
        .iter()
        .find(|o| o.kind == OptionKind::Switch && o.species_id.as_deref() == Some(target_sp_id))
    {
        return Some(opt);
    }
    // 3. Only if species parsing failed on the option label, fall back to `C{c_idx + 1}`.
    if let Some(c_idx) = picked.iter().position(|&s| s == target_slot) {
        let want = format!("C{}", c_idx + 1);
        return options
            .iter()
            .find(|o| o.kind == OptionKind::Switch && o.value == want && o.species_id.is_none());
    }
    None
}

fn estimate_set_stats(dex: &Dex, set: &PokemonSet, level: u8) -> [i32; 6] {
    let base = dex
        .species
        .id(&toid(&set.species))
        .map(|sid| {
            let bs = &dex.species.get(sid).base_stats;
            [
                bs.hp as i32,
                bs.atk as i32,
                bs.def as i32,
                bs.spa as i32,
                bs.spd as i32,
                bs.spe as i32,
            ]
        })
        .unwrap_or([100; 6]);
    let iv_val = |k: &str, fallback: Option<&str>| -> i32 {
        set.ivs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fallback.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(31) as i32
    };
    let ev_val = |k: &str, fallback: Option<&str>| -> i32 {
        let raw = set
            .evs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fallback.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(255) as i32;
        (raw / 4).min(63)
    };
    let atk_dv = (iv_val("atk", None) / 2).min(15);
    let def_dv = (iv_val("def", None) / 2).min(15);
    let spe_dv = (iv_val("spe", None) / 2).min(15);
    let spc_dv = (iv_val("spa", Some("spd")) / 2).min(15);
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);
    let lv = level.max(1) as i32;
    let calc_other = |b: i32, dv: i32, eff: i32| (((b + dv) * 2 + eff) * lv) / 100 + 5;
    let max_hp = (((base[0] + hp_dv) * 2 + ev_val("hp", None)) * lv) / 100 + lv + 10;
    [
        max_hp,
        calc_other(base[1], atk_dv, ev_val("atk", None)),
        calc_other(base[2], def_dv, ev_val("def", None)),
        calc_other(base[3], spc_dv, ev_val("spa", Some("spd"))),
        calc_other(base[4], spc_dv, ev_val("spd", Some("spa"))),
        calc_other(base[5], spe_dv, ev_val("spe", None)),
    ]
}
