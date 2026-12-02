//! Castle observation fusion, `PositionSpec` construction, action projection,
//! and pseudonymized opponent DB + dynamic belief pool reweighting.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use nc2000_bot::observe::{
    ITEM_BERSERK_GENE, ITEM_BERRY, ITEM_BERRY_JUICE, ITEM_BURNT_BERRY, ITEM_GOLD_BERRY,
    ITEM_ICE_BERRY, ITEM_LEFTOVERS, ITEM_MINT_BERRY, ITEM_MIRACLE_BERRY, ITEM_PRZCUREBERRY,
    ITEM_PSNCUREBERRY,
};
use nc2000_bot::position::{
    CondSpec, ItemKnowledge, MonSpec, PositionSpec, PpSpec, SideSpec, UseSpec, VolSpec,
    WeatherSpec, SCHEMA as POSITION_SCHEMA,
};
use nc2000_bot::preview::MetaPool;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::toid;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::assets::{utc_now_iso, EMBEDDED_BELIEF_POOL_V3_JSON};
use crate::castle::html::{
    parse_status_text, OptionKind, ParsedBattleTurn, ParsedPdat, PbsOption, PreviewMonInfo,
};
use crate::castle::llog::{infer_hp_type_mask_from_max_hp, LlogState};
use crate::logger::write_json_atomic;
use crate::teams::SmallRng;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeenFoeMon {
    pub species: String,
    pub species_id: String,
    pub level: u8,
    pub gender: String,
    pub item_flag: bool,
    pub appeared: bool,
    pub fainted: bool,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: String,
    pub item_original: Option<String>,
    pub item_current: Option<Option<String>>,
    pub no_leftovers: bool,
    #[serde(default)]
    pub excluded_items: u16,
    pub damaged_turns_count: u32,
    pub revealed_moves: BTreeSet<String>,
    pub uses: BTreeMap<String, i32>,
}

impl SeenFoeMon {
    pub fn from_preview(pm: &PreviewMonInfo) -> Self {
        Self {
            species: pm.species.clone(),
            species_id: pm.species_id.clone(),
            level: pm.level,
            gender: pm.gender.clone(),
            item_flag: pm.item_flag,
            appeared: false,
            fainted: false,
            hp: None,
            max_hp: None,
            status: String::new(),
            item_original: None,
            item_current: None,
            no_leftovers: false,
            excluded_items: 0,
            damaged_turns_count: 0,
            revealed_moves: BTreeSet::new(),
            uses: BTreeMap::new(),
        }
    }
}

/// Merge LLOG observations and top-table active HP/status into persistent `seen_foe`.
pub fn update_seen_foe(
    seen_foe: &mut [SeenFoeMon],
    llog: &LlogState,
    foe_side: usize,
    battle_turn: Option<&ParsedBattleTurn>,
    turn_num: u16,
    is_force_switch: bool,
) {
    // 1. Merge LLOG facts for all 6 opponent slots
    for (i, lm) in llog.sides[foe_side].mons.iter().enumerate() {
        let Some(sf) = seen_foe.get_mut(i) else {
            continue;
        };
        if lm.appeared {
            sf.appeared = true;
            if !lm.saw_berserk_gene && sf.item_original.as_deref() != Some("berserkgene") {
                sf.excluded_items |= ITEM_BERSERK_GENE;
            }
        }
        if lm.fainted {
            sf.fainted = true;
            sf.hp = Some(0);
            sf.status = "fnt".to_string();
        } else if !lm.status.is_empty() {
            sf.status = lm.status.clone();
        }
        if let Some(orig) = &lm.item_original {
            sf.item_original = Some(orig.clone());
            if orig == "leftovers" {
                sf.no_leftovers = false;
                sf.excluded_items &= !ITEM_LEFTOVERS;
            }
        }
        if let Some(cur) = &lm.item_current {
            sf.item_current = Some(cur.clone());
        }
        for mv in &lm.revealed_moves {
            sf.revealed_moves.insert(mv.clone());
        }
        for (mv, &cnt) in &lm.uses {
            let entry = sf.uses.entry(mv.clone()).or_insert(0);
            if cnt > *entry {
                *entry = cnt;
            }
        }
    }

    // 2. Merge exact active HP/maxHp/status from the top status table of PS.cgi
    if let Some(bt) = battle_turn {
        let foe_top = &bt.sides[foe_side];
        let active_slot = foe_top
            .species_id
            .as_deref()
            .and_then(|sp| seen_foe.iter().position(|m| m.species_id == sp))
            .or(llog.sides[foe_side].active_slot);

        if let Some(slot) = active_slot {
            if let Some(sf) = seen_foe.get_mut(slot) {
                sf.appeared = true;
                if let Some(mhp) = foe_top.max_hp {
                    if mhp > 0 {
                        sf.max_hp = Some(mhp);
                    }
                }
                if let Some(hp) = foe_top.hp {
                    sf.hp = Some(hp);
                    if hp <= 0 {
                        sf.fainted = true;
                        sf.status = "fnt".to_string();
                    } else {
                        sf.fainted = false;
                        // Castle top table renders both `psn` and `tox` as `毒`; preserve `tox` if known.
                        if foe_top.status == "psn" && sf.status == "tox" {
                            // keep sf.status == "tox"
                        } else {
                            sf.status = foe_top.status.clone();
                        }
                    }
                    // Castle EOT deductive item exclusions (mirrors `crates/bot/src/observe.rs:811-860`):
                    // Only run after a completed normal turn that did NOT trigger Castle Turn-Cut
                    // (`!llog.prev_turn_had_faint`) and only while original item is still unknown.
                    if !is_force_switch
                        && turn_num > 1
                        && !llog.prev_turn_had_faint
                        && hp > 0
                        && sf.item_original.is_none()
                    {
                        if let Some(mhp) = sf.max_hp.filter(|&m| m > 0) {
                            let llog_mon = llog.sides[foe_side].mons.get(slot);
                            let healed_prev_turn = llog_mon
                                .map(|m| {
                                    m.saw_leftovers_heal
                                        && m.saw_leftovers_heal_turn + 1 >= turn_num
                                })
                                .unwrap_or(false);
                            if hp < mhp {
                                sf.damaged_turns_count += 1;
                                if !healed_prev_turn {
                                    sf.no_leftovers = true;
                                    sf.excluded_items |= ITEM_LEFTOVERS;
                                }
                            }
                            // Castle exact-HP healing berries trigger strictly at hp < floor(maxhp / 2).
                            if hp < mhp / 2 {
                                sf.excluded_items |=
                                    ITEM_BERRY | ITEM_GOLD_BERRY | ITEM_BERRY_JUICE;
                            }
                            let confused = llog_mon
                                .map(|m| m.volatiles.contains_key("confusion"))
                                .unwrap_or(false);
                            match sf.status.as_str() {
                                "slp" => {
                                    sf.excluded_items |= ITEM_MINT_BERRY | ITEM_MIRACLE_BERRY;
                                }
                                "par" => {
                                    sf.excluded_items |= ITEM_PRZCUREBERRY | ITEM_MIRACLE_BERRY;
                                }
                                "psn" | "tox" => {
                                    sf.excluded_items |= ITEM_PSNCUREBERRY | ITEM_MIRACLE_BERRY;
                                }
                                "brn" => {
                                    // Castle ID 81 (Ice Berry) cures Burn & Confusion; ID 84 Bitter Berry is inert.
                                    sf.excluded_items |= ITEM_ICE_BERRY | ITEM_MIRACLE_BERRY;
                                }
                                "frz" => {
                                    sf.excluded_items |= ITEM_BURNT_BERRY | ITEM_MIRACLE_BERRY;
                                }
                                _ => {}
                            }
                            if confused {
                                sf.excluded_items |= ITEM_ICE_BERRY | ITEM_MIRACLE_BERRY;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Build a canonical `PositionSpec` for Team Preview (`turn == 0`) or active battle.
#[allow(clippy::too_many_arguments)]
pub fn build_position_spec(
    my_side: usize,
    turn: u16,
    ruleset_id: &str,
    own_sets: &[PokemonSet],
    preview_sides: &[Vec<PreviewMonInfo>; 2],
    picked_roster_slots: Option<&[usize; 3]>,
    battle_turn: Option<&ParsedBattleTurn>,
    pdat: Option<&ParsedPdat>,
    llog: Option<&LlogState>,
    seen_foe: &[SeenFoeMon],
    is_force_switch: bool,
    is_baton_pass: bool,
) -> PositionSpec {
    let foe_side = 1 - my_side;
    let is_preview = turn == 0 && battle_turn.is_none();

    let mut sides: [SideSpec; 2] = [SideSpec::default(), SideSpec::default()];

    // --- Own side ---
    let remap_own_slot = |raw_slot: usize| -> usize {
        let Some(picked) = picked_roster_slots else {
            return raw_slot;
        };
        if picked.contains(&raw_slot) {
            return raw_slot;
        }
        own_sets
            .get(raw_slot)
            .map(|s| toid(&s.species))
            .and_then(|sp| {
                picked
                    .iter()
                    .copied()
                    .find(|&p| own_sets.get(p).is_some_and(|s| toid(&s.species) == sp))
            })
            .unwrap_or(raw_slot)
    };

    let mut own_mons: Vec<MonSpec> = Vec::with_capacity(own_sets.len());
    let inferred_change_active = if !is_preview && is_force_switch && !is_baton_pass {
        picked_roster_slots.and_then(|picked| {
            let bt = battle_turn?;
            let switch_opts: Vec<&PbsOption> = bt
                .options
                .iter()
                .filter(|o| o.kind == OptionKind::Switch)
                .collect();
            if switch_opts.is_empty() {
                return None;
            }
            let living_opts: Vec<&PbsOption> = switch_opts
                .iter()
                .copied()
                .filter(|o| o.hp.map(|h| h > 0).unwrap_or(true))
                .collect();
            let mut candidates: Vec<usize> = picked
                .iter()
                .enumerate()
                .filter_map(|(c_idx, &slot)| {
                    let sp_id = own_sets.get(slot).map(|s| toid(&s.species));
                    let offered_living = living_opts.iter().any(|o| match (o.species_id.as_deref(), sp_id.as_deref()) {
                        (Some(opt_sp), Some(want_sp)) => opt_sp == want_sp && (o.slot_index == c_idx + 1 || picked.iter().filter(|&&ps| own_sets.get(ps).is_some_and(|s| toid(&s.species) == want_sp)).count() == 1),
                        _ => o.slot_index == c_idx + 1,
                    });
                    (!offered_living).then_some(slot)
                })
                .collect();
            if candidates.len() == 1 {
                return candidates.pop();
            }
            // If >1 slots are absent from living options (e.g. 2 fainted), prefer one explicitly marked 0 HP
            candidates.into_iter().find(|&slot| {
                let sp_id = own_sets.get(slot).map(|s| toid(&s.species));
                switch_opts.iter().any(|o| {
                    o.hp == Some(0) && o.species_id.as_deref() == sp_id.as_deref()
                })
            })
        })
    } else {
        None
    };

    let own_active_slot = if is_preview {
        None
    } else {
        battle_turn
            .and_then(|bt| bt.sides[my_side].species_id.as_deref())
            .and_then(|sp| {
                picked_roster_slots
                    .and_then(|picked| {
                        picked
                            .iter()
                            .copied()
                            .find(|&s| own_sets.get(s).is_some_and(|set| toid(&set.species) == sp))
                    })
                    .or_else(|| own_sets.iter().position(|s| toid(&s.species) == sp))
            })
            .or_else(|| llog.and_then(|l| l.sides[my_side].active_slot).map(&remap_own_slot))
            .or(inferred_change_active)
            .or_else(|| picked_roster_slots.map(|p| p[0]))
    };

    for (slot, set) in own_sets.iter().enumerate() {
        let sp_id = toid(&set.species);
        let is_unpicked = !is_preview
            && picked_roster_slots.is_some_and(|picked| !picked.contains(&slot));
        let unique_picked_species = picked_roster_slots.is_none_or(|picked| {
            picked
                .iter()
                .filter(|&&s| own_sets.get(s).is_some_and(|set| toid(&set.species) == sp_id))
                .count()
                <= 1
        });
        let pdat_mon = if is_unpicked {
            None
        } else {
            pdat.and_then(|pd| {
                pd.mons
                    .iter()
                    .find(|m| m.species_id.as_deref() == Some(sp_id.as_str()))
            })
        };
        let llog_mon = if is_unpicked {
            None
        } else {
            llog.and_then(|l| {
                let direct = l.sides[my_side].mons.get(slot);
                if direct.is_some_and(|m| m.appeared || m.fainted) {
                    return direct;
                }
                if let Some(picked) = picked_roster_slots {
                    if let Some(remapped) = l
                        .sides[my_side]
                        .mons
                        .iter()
                        .enumerate()
                        .find(|(u, m)| {
                            !picked.contains(u)
                                && remap_own_slot(*u) == slot
                                && (m.appeared || m.fainted)
                                && own_sets.get(*u).is_some_and(|s| toid(&s.species) == sp_id)
                        })
                        .map(|(_, m)| m)
                    {
                        return Some(remapped);
                    }
                }
                direct
            })
        };
        let is_active = own_active_slot == Some(slot);
        let switch_opt_info = if is_unpicked {
            None
        } else {
            battle_turn.and_then(|bt| {
                let c_slot = picked_roster_slots
                    .and_then(|picked| picked.iter().position(|&s| s == slot))
                    .map(|idx| idx + 1);
                bt.options
                    .iter()
                    .find(|o| {
                        o.kind == OptionKind::Switch
                            && o.species_id.as_deref() == Some(sp_id.as_str())
                            && c_slot.map(|cs| o.slot_index == cs).unwrap_or(true)
                    })
                    .or_else(|| {
                        unique_picked_species.then(|| {
                            bt.options.iter().find(|o| {
                                o.kind == OptionKind::Switch
                                    && o.species_id.as_deref() == Some(sp_id.as_str())
                            })
                        })?
                    })
                    .and_then(|o| {
                        let opt_status = o
                            .label
                            .split_once(']')
                            .map(|(_, tail)| parse_status_text(tail))
                            .filter(|s| !s.is_empty() && s != "fnt");
                        Some((o.hp?, o.max_hp?, opt_status))
                    })
            })
        };

        let mut hp_exact: Option<i32> = None;
        let mut hp_num = 100;
        let mut hp_den = 100;
        let mut status = String::new();
        let mut fainted = false;
        let mut pp_rows: Vec<PpSpec> = Vec::new();
        let mut item_now: Option<String> = None;

        if let Some(pm) = pdat_mon {
            let max_hp = pm.max_hp.max(1);
            hp_exact = Some(pm.hp);
            hp_num = pm.hp.clamp(0, max_hp);
            hp_den = max_hp;
            status = pm.status.clone();
            fainted = pm.hp <= 0 || pm.status == "fnt";
            item_now = Some(pm.item.clone());
            for mv in &pm.moves {
                pp_rows.push(PpSpec {
                    move_key: mv.move_key_id(),
                    pp: Some(mv.pp),
                    maxpp: None,
                    disabled: false,
                });
            }
        } else if let Some((hp, mhp)) = is_active
            .then(|| {
                battle_turn.and_then(|bt| {
                    let top = &bt.sides[my_side];
                    Some((top.hp?, top.max_hp?))
                })
            })
            .flatten()
        {
            let max_hp = mhp.max(1);
            hp_exact = Some(hp);
            hp_num = hp.clamp(0, max_hp);
            hp_den = max_hp;
            fainted = hp <= 0;
            status = if fainted {
                "fnt".to_string()
            } else {
                battle_turn
                    .map(|bt| bt.sides[my_side].status.clone())
                    .unwrap_or_default()
            };
        } else if let Some((hp, mhp, opt_status)) = switch_opt_info {
            let max_hp = mhp.max(1);
            hp_exact = Some(hp);
            hp_num = hp.clamp(0, max_hp);
            hp_den = max_hp;
            fainted = hp <= 0;
            status = if fainted {
                "fnt".to_string()
            } else {
                opt_status
                    .or_else(|| {
                        llog_mon
                            .map(|lm| lm.status.clone())
                            .filter(|s| !s.is_empty() && s != "fnt")
                    })
                    .unwrap_or_default()
            };
        } else if let Some(lm) = llog_mon.filter(|m| m.appeared || m.fainted) {
            fainted = lm.fainted;
            status = lm.status.clone();
        } else if is_active && is_force_switch && !is_baton_pass {
            fainted = true;
            hp_num = 0;
            hp_exact = Some(0);
            status = "fnt".to_string();
        }

        // Reconcile own active PP & disabled/locked moves directly with `<select Name="MOVE">`
        if is_active && !is_force_switch {
            if let Some(bt) = battle_turn {
                let move_opts: Vec<&PbsOption> = bt
                    .options
                    .iter()
                    .filter(|o| o.kind == OptionKind::Move)
                    .collect();
                let has_auto = bt.options.iter().any(|o| o.kind == OptionKind::Auto);
                let has_llog_lock = llog_mon.is_some_and(|lm| {
                    lm.must_recharge
                        || lm.charging.is_some()
                        || lm.locked.is_some()
                        || lm.volatiles.contains_key("bide")
                });
                let plain_id = |k: &str| {
                    let id = toid(k);
                    if id.starts_with("hiddenpower") {
                        "hiddenpower".to_string()
                    } else {
                        id
                    }
                };
                let form_has_unseen_move = move_opts.iter().any(|opt| {
                    opt.move_id.as_deref().is_some_and(|mid| {
                        let p = plain_id(mid);
                        !pp_rows.iter().any(|r| plain_id(&r.move_key) == p)
                    })
                });

                if move_opts.is_empty() && has_auto {
                    if has_llog_lock {
                        // Let PositionSpec::own_move_rows() emit the locked/charging/recharge move
                        // and activate `inferred_lock_trap`.
                        pp_rows.clear();
                    } else {
                        let encored_move = llog_mon.and_then(|lm| {
                            lm.volatiles
                                .get("encore")
                                .and_then(|v| v.move_key.as_deref())
                                .map(toid)
                        });
                        let disabled_move = llog_mon.and_then(|lm| {
                            lm.volatiles
                                .get("disable")
                                .and_then(|v| v.move_key.as_deref())
                                .map(toid)
                        });
                        let encore_not_disabled = encored_move
                            .as_deref()
                            .is_some_and(|em| disabled_move.as_deref() != Some(em));
                        if encore_not_disabled && pp_rows.is_empty() {
                            // Leave `pp_rows` empty so PositionSpec::own_move_rows() applies
                            // Encore + LLOG use counts from `own_sets` (and falls back to Struggle at 0 PP).
                        } else if let (true, Some(em)) = (
                            encore_not_disabled
                                && encored_move.as_deref().is_some_and(|em| {
                                    pp_rows
                                        .iter()
                                        .any(|r| toid(&r.move_key) == em && r.pp != Some(0))
                                }),
                            encored_move.as_deref(),
                        ) {
                            for row in &mut pp_rows {
                                if toid(&row.move_key) != em {
                                    row.disabled = true;
                                }
                            }
                        } else {
                            // Castle omitted all W1..W4 options and offered only `Value="A"`
                            // with no active lock/encore (e.g., 0 PP or last move Disabled) -> Struggle.
                            pp_rows = vec![PpSpec {
                                move_key: "struggle".to_string(),
                                pp: None,
                                maxpp: None,
                                disabled: false,
                            }];
                        }
                    }
                } else if !move_opts.is_empty() {
                    if pp_rows.is_empty() || form_has_unseen_move {
                        // Adopt live `<select Name="MOVE">` options directly when PDAT is missing
                        // or differs from the active moveset (Transform / Mimic / Sketch).
                        pp_rows = move_opts
                            .iter()
                            .filter_map(|opt| {
                                opt.move_id.as_ref().map(|mid| PpSpec {
                                    move_key: mid.clone(),
                                    pp: opt.pp,
                                    maxpp: None,
                                    disabled: opt.pp == Some(0),
                                })
                            })
                            .collect();
                    } else {
                        for (idx, row) in pp_rows.iter_mut().enumerate() {
                            let row_plain = plain_id(&row.move_key);
                            let matched = move_opts
                                .iter()
                                .copied()
                                .find(|o| {
                                    o.slot_index == idx + 1
                                        && o.move_id
                                            .as_deref()
                                            .is_none_or(|m| plain_id(m) == row_plain)
                                })
                                .or_else(|| {
                                    move_opts.iter().copied().find(|o| {
                                        o.move_id
                                            .as_deref()
                                            .is_some_and(|m| plain_id(m) == row_plain)
                                    })
                                });
                            if let Some(opt) = matched {
                                if opt.pp.is_some() {
                                    row.pp = opt.pp;
                                }
                                row.disabled = opt.pp == Some(0);
                            } else {
                                // Castle omitted this move from `<select Name="MOVE">` (Encore/Disable)
                                row.disabled = true;
                            }
                        }
                        if has_auto && pp_rows.iter().all(|r| r.disabled || r.pp == Some(0)) {
                            pp_rows = vec![PpSpec {
                                move_key: "struggle".to_string(),
                                pp: None,
                                maxpp: None,
                                disabled: false,
                            }];
                        }
                    }
                }
            }
        }

        let mut ms = MonSpec {
            species: set.species.clone(),
            level: set.level,
            gender: set.gender.clone().unwrap_or_default(),
            name: set.species.clone(),
            item_flag: !set.item.is_empty(),
            appeared: !is_preview
                && (is_active
                    || fainted
                    || llog_mon.map(|m| m.appeared).unwrap_or(false)),
            appear_count: llog_mon.map(|m| m.appear_count).unwrap_or(if is_active { 1 } else { 0 }),
            switch_in_turn: llog_mon.map(|m| m.switch_in_turn).unwrap_or(0),
            active: is_active,
            fainted,
            hp_num,
            hp_den,
            hp_exact,
            status,
            pp: pp_rows,
            item_now,
            ..Default::default()
        };
        if let Some(lm) = llog_mon {
            apply_llog_mon_fields(&mut ms, lm);
            for v in &mut ms.volatiles {
                if let Some([s, src_slot]) = v.source {
                    if s == my_side {
                        v.source = Some([s, remap_own_slot(src_slot)]);
                    }
                }
            }
            if let Some([s, t_slot]) = ms.transformed_into {
                if s == my_side {
                    ms.transformed_into = Some([s, remap_own_slot(t_slot)]);
                }
            }
        }
        if ms.fainted {
            ms.hp_num = 0;
            ms.hp_exact = Some(0);
            ms.status = "fnt".to_string();
        } else if !ms.active && ms.status == "tox" {
            ms.status = "psn".to_string();
        }
        own_mons.push(ms);
    }

    let own_party: Vec<usize> = if is_preview {
        Vec::new()
    } else if let Some(picked) = picked_roster_slots {
        let mut order: Vec<usize> = Vec::with_capacity(3);
        if let Some(a) = own_active_slot {
            if picked.contains(&a) {
                order.push(a);
            }
        }
        for &s in picked {
            if !order.contains(&s) {
                order.push(s);
            }
        }
        order
    } else {
        Vec::new()
    };

    let own_fainted_this_turn = llog
        .and_then(|l| l.sides[my_side].fainted_this_turn)
        .map(&remap_own_slot)
        .filter(|&s| own_mons.get(s).is_some_and(|m| m.fainted))
        .or_else(|| {
            if is_force_switch {
                own_active_slot.filter(|&a| own_mons.get(a).is_some_and(|m| m.fainted))
            } else {
                None
            }
        });
    let own_fainted_last_turn = llog
        .and_then(|l| l.sides[my_side].fainted_last_turn)
        .map(&remap_own_slot);

    sides[my_side] = SideSpec {
        mons: own_mons,
        active: if is_preview { None } else { own_active_slot },
        party: own_party,
        teamsize: if is_preview { None } else { Some(3) },
        conditions: llog
            .map(|l| {
                l.sides[my_side]
                    .conditions
                    .iter()
                    .map(|(k, &st)| CondSpec {
                        key: k.clone(),
                        start_turn: st,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        pending_bp: is_baton_pass || llog.map(|l| l.sides[my_side].pending_bp).unwrap_or(false),
        acted_this_turn: llog.map(|l| l.sides[my_side].acted_this_turn).unwrap_or(false),
        fainted_this_turn: own_fainted_this_turn,
        fainted_last_turn: own_fainted_last_turn,
        last_move: llog.and_then(|l| l.sides[my_side].last_move.clone()),
    };

    // --- Foe side ---
    let foe_active_slot = if is_preview {
        None
    } else {
        battle_turn
            .and_then(|bt| bt.sides[foe_side].species_id.as_deref())
            .and_then(|sp| preview_sides[foe_side].iter().position(|m| m.species_id == sp))
            .or_else(|| llog.and_then(|l| l.sides[foe_side].active_slot))
    };

    let mut foe_mons: Vec<MonSpec> = Vec::with_capacity(preview_sides[foe_side].len());
    for (slot, pm) in preview_sides[foe_side].iter().enumerate() {
        let sf = seen_foe.get(slot);
        let lm = llog.and_then(|l| l.sides[foe_side].mons.get(slot));
        let is_active = foe_active_slot == Some(slot);

        let top_shows_living_active = is_active
            && battle_turn.is_some_and(|bt| {
                let top = &bt.sides[foe_side];
                top.species_id.as_deref() == Some(pm.species_id.as_str())
                    && top.hp.is_some_and(|h| h > 0)
            });
        let fainted = if top_shows_living_active {
            false
        } else {
            sf.map(|s| s.fainted).unwrap_or(false) || lm.map(|m| m.fainted).unwrap_or(false)
        };
        let (hp_num, hp_den) = if fainted {
            (0, sf.and_then(|s| s.max_hp).unwrap_or(100).max(1))
        } else if top_shows_living_active {
            let top = &battle_turn.expect("checked in top_shows_living_active").sides[foe_side];
            let mhp = top
                .max_hp
                .filter(|&m| m > 0)
                .or_else(|| sf.and_then(|s| s.max_hp).filter(|&m| m > 0))
                .unwrap_or(100);
            let hp = top.hp.unwrap_or(mhp).clamp(1, mhp);
            (hp, mhp)
        } else if let (Some(hp), Some(mhp)) = (
            sf.and_then(|s| s.hp),
            sf.and_then(|s| s.max_hp).filter(|&m| m > 0),
        ) {
            (hp.clamp(1, mhp), mhp)
        } else {
            (100, 100)
        };

        let status = if fainted {
            "fnt".to_string()
        } else if top_shows_living_active {
            // The live top status table is authoritative for the active mon's current status
            // (including `通常` / healthy after waking up or Berry cure); only preserve `tox`
            // when the table displays generic `毒` (`psn`).
            let top_st = battle_turn
                .map(|bt| bt.sides[foe_side].status.as_str())
                .unwrap_or("");
            if top_st == "psn"
                && (sf.is_some_and(|s| s.status == "tox")
                    || lm.is_some_and(|m| m.status == "tox"))
            {
                "tox".to_string()
            } else if top_st == "fnt" {
                String::new()
            } else {
                top_st.to_string()
            }
        } else {
            sf.map(|s| s.status.clone())
                .filter(|s| !s.is_empty() && s != "fnt")
                .or_else(|| lm.map(|m| m.status.clone()).filter(|s| s != "fnt"))
                .unwrap_or_default()
        };

        let mut revealed: BTreeSet<String> = BTreeSet::new();
        if let Some(s) = sf {
            revealed.extend(s.revealed_moves.iter().cloned());
        }
        if let Some(m) = lm {
            revealed.extend(m.revealed_moves.iter().cloned());
        }

        let hp_type_mask = if revealed.contains("hiddenpower") {
            sf.and_then(|s| s.max_hp)
                .map(|mhp| infer_hp_type_mask_from_max_hp(&pm.species_id, pm.level, &pm.gender, mhp))
                .unwrap_or(u16::MAX)
        } else {
            u16::MAX
        };

        let item_original = match sf.and_then(|s| s.item_original.as_deref()) {
            Some(k) => ItemKnowledge {
                known: true,
                item: Some(k.to_string()),
            },
            None if !pm.item_flag => ItemKnowledge {
                known: true,
                item: None,
            },
            None => ItemKnowledge::unknown(),
        };
        let item_current = match sf.and_then(|s| s.item_current.as_ref()) {
            Some(Some(k)) => ItemKnowledge {
                known: true,
                item: Some(k.clone()),
            },
            Some(None) => ItemKnowledge {
                known: true,
                item: None,
            },
            None if !pm.item_flag => ItemKnowledge {
                known: true,
                item: None,
            },
            None => ItemKnowledge::unknown(),
        };

        let mut ms = MonSpec {
            species: pm.species.clone(),
            level: pm.level,
            gender: pm.gender.clone(),
            name: pm.species.clone(),
            item_flag: pm.item_flag,
            appeared: !is_preview
                && (is_active
                    || fainted
                    || sf.map(|s| s.appeared).unwrap_or(false)
                    || lm.map(|m| m.appeared).unwrap_or(false)),
            appear_count: lm.map(|m| m.appear_count).unwrap_or(if is_active { 1 } else { 0 }),
            switch_in_turn: lm.map(|m| m.switch_in_turn).unwrap_or(0),
            active: is_active,
            fainted,
            hp_num,
            hp_den,
            hp_exact: None,
            status,
            revealed_moves: revealed.into_iter().collect(),
            hp_type_mask,
            item_original,
            item_current,
            item_gained: lm.map(|m| m.item_gained).unwrap_or(false),
            excluded_items: sf.map(|s| s.excluded_items).unwrap_or(0),
            ..Default::default()
        };
        if let Some(m) = lm {
            apply_llog_mon_fields(&mut ms, m);
            for v in &mut ms.volatiles {
                if let Some([s, src_slot]) = v.source {
                    if s == my_side {
                        v.source = Some([s, remap_own_slot(src_slot)]);
                    }
                }
            }
            if let Some([s, t_slot]) = ms.transformed_into {
                if s == my_side {
                    ms.transformed_into = Some([s, remap_own_slot(t_slot)]);
                }
            }
        }
        // Preserve persistent move-use counts from `seen_foe` even if LLOG fetch failed/truncated.
        if let Some(s) = sf {
            if !s.uses.is_empty() {
                let mut merged_uses: BTreeMap<String, i32> = ms
                    .uses
                    .iter()
                    .map(|u| (u.move_key.clone(), u.n))
                    .collect();
                for (mv, &cnt) in &s.uses {
                    let entry = merged_uses.entry(mv.clone()).or_insert(0);
                    if cnt > *entry {
                        *entry = cnt;
                    }
                }
                ms.uses = merged_uses
                    .into_iter()
                    .map(|(move_key, n)| UseSpec { move_key, n })
                    .collect();
            }
        }
        if ms.fainted {
            ms.hp_num = 0;
            ms.status = "fnt".to_string();
        } else if !ms.active && ms.status == "tox" {
            ms.status = "psn".to_string();
        }
        foe_mons.push(ms);
    }

    // Clamp revealed foe appeared count to <= 3 (NC2000 3-of-6 invariant)
    let appeared_foes: Vec<usize> = foe_mons
        .iter()
        .enumerate()
        .filter(|(_, m)| m.appeared)
        .map(|(i, _)| i)
        .collect();
    if appeared_foes.len() > 3 {
        let mut excess = appeared_foes.len() - 3;
        for &idx in appeared_foes.iter().rev() {
            if excess == 0 {
                break;
            }
            if !foe_mons[idx].active && !foe_mons[idx].fainted {
                foe_mons[idx].appeared = false;
                foe_mons[idx].appear_count = 0;
                excess -= 1;
            }
        }
    }

    let foe_fainted_this_turn = llog
        .and_then(|l| l.sides[foe_side].fainted_this_turn)
        .filter(|&s| foe_mons.get(s).is_some_and(|m| m.fainted))
        .or_else(|| {
            if is_force_switch {
                foe_active_slot.filter(|&a| foe_mons.get(a).is_some_and(|m| m.fainted))
            } else {
                None
            }
        });

    sides[foe_side] = SideSpec {
        mons: foe_mons,
        active: if is_preview { None } else { foe_active_slot },
        party: Vec::new(),
        teamsize: if is_preview { None } else { Some(3) },
        conditions: llog
            .map(|l| {
                l.sides[foe_side]
                    .conditions
                    .iter()
                    .map(|(k, &st)| CondSpec {
                        key: k.clone(),
                        start_turn: st,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        pending_bp: llog.map(|l| l.sides[foe_side].pending_bp).unwrap_or(false),
        acted_this_turn: llog.map(|l| l.sides[foe_side].acted_this_turn).unwrap_or(false),
        fainted_this_turn: foe_fainted_this_turn,
        fainted_last_turn: llog.and_then(|l| l.sides[foe_side].fainted_last_turn),
        last_move: llog.and_then(|l| l.sides[foe_side].last_move.clone()),
    };

    // Detect trapped directly from Castle `<select Name="MOVE">` (no C1..C3 switch option while living bench exists)
    let trapped = if !is_preview && !is_force_switch {
        if let Some(bt) = battle_turn {
            let has_switch_opt = bt.options.iter().any(|o| o.kind == OptionKind::Switch);
            let living_bench = sides[my_side]
                .party
                .iter()
                .any(|&slot| Some(slot) != own_active_slot && !sides[my_side].mons[slot].fainted);
            !has_switch_opt && living_bench
        } else {
            false
        }
    } else {
        false
    };

    PositionSpec {
        schema: POSITION_SCHEMA.to_string(),
        side: my_side,
        turn,
        upkeep_this_turn: llog.map(|l| l.upkeep_this_turn).unwrap_or(false),
        own_sets: own_sets.to_vec(),
        sides,
        weather: llog.and_then(|l| {
            l.weather.as_ref().map(|w| WeatherSpec {
                key: w.key.clone(),
                upkeeps: w.upkeeps,
            })
        }),
        team_preview: is_preview,
        force_switch: is_force_switch,
        trapped,
        maybe_trapped: false,
        preview_level_caps: None,
        ruleset: Some(ruleset_id.to_string()),
    }
}

trait PdatMoveExt {
    fn move_key_id(&self) -> String;
}
impl PdatMoveExt for crate::castle::html::PdatMove {
    fn move_key_id(&self) -> String {
        self.move_id.clone()
    }
}

fn apply_llog_mon_fields(ms: &mut MonSpec, lm: &crate::castle::llog::LlogMon) {
    // Move usage persists across switches and faints.
    ms.uses = lm
        .uses
        .iter()
        .map(|(k, &n)| UseSpec {
            move_key: k.clone(),
            n,
        })
        .collect();
    if ms.status == "slp" && !ms.fainted {
        ms.rest = lm.rest;
        ms.slept = lm.slept;
    } else {
        ms.rest = false;
        ms.slept = 0;
    }
    // Field-only state (boosts, volatiles, locks, transform, toxic counter, companion flags)
    // can only exist on a living active Pokémon. Guard here so any LLOG vs HTML active mismatch
    // can never leak stale field state onto a benched or fainted Pokémon.
    if !ms.active || ms.fainted {
        ms.tox_counter = None;
        ms.comp_brn = false;
        ms.comp_par = false;
        ms.boosts = [0; 7];
        ms.volatiles.clear();
        ms.locked = None;
        ms.charging = None;
        ms.must_recharge = false;
        ms.transformed_into = None;
        ms.mimic_overlay = None;
        ms.last_move = None;
        ms.stall_streak = 0;
        ms.last_protect_turn = 0;
        ms.protected_this_turn = false;
        return;
    }
    ms.tox_counter = lm.tox_counter;
    ms.comp_brn = lm.comp_brn;
    ms.comp_par = lm.comp_par;
    ms.boosts = lm.boosts;
    ms.volatiles = lm
        .volatiles
        .values()
        .map(|v| VolSpec {
            key: v.key.clone(),
            start_turn: v.start_turn,
            move_key: v.move_key.clone(),
            source: v.source,
            counter: v.counter,
        })
        .collect();
    ms.locked = lm
        .locked
        .as_ref()
        .map(|(m, n)| UseSpec {
            move_key: m.clone(),
            n: *n,
        });
    ms.charging = lm.charging.clone();
    ms.must_recharge = lm.must_recharge;
    ms.transformed_into = lm.transformed_into;
    ms.mimic_overlay = lm.mimic_overlay.clone();
    ms.last_move = lm.last_move.clone();
    ms.stall_streak = lm.stall_streak;
    ms.last_protect_turn = lm.last_protect_turn;
    ms.protected_this_turn = lm.protected_this_turn;
}

/// Choose a guaranteed-legal 3-mon pick `[lead, bench1, bench2]` (0-indexed, level sum <= 155).
pub fn parse_or_fallback_preview_pick(
    choice_str: Option<&str>,
    own_sets: &[PokemonSet],
    is_random: bool,
    rng: &mut SmallRng,
) -> [usize; 3] {
    let levels: Vec<u32> = own_sets.iter().map(|s| s.level as u32).collect();
    let mut valid_triples: Vec<[usize; 3]> = Vec::new();
    let n = own_sets.len();
    for a in 0..n {
        for b in 0..n {
            if b == a {
                continue;
            }
            for c in (b + 1)..n {
                if c == a {
                    continue;
                }
                if levels[a] + levels[b] + levels[c] <= 155 {
                    valid_triples.push([a, b, c]);
                }
            }
        }
    }

    if !is_random {
        if let Some(ch) = choice_str {
            let digits: Vec<usize> = ch
                .chars()
                .filter(|c| c.is_ascii_digit())
                .filter_map(|c| c.to_digit(10).map(|d| d as usize))
                .collect();
            if digits.len() >= 3 {
                let a = digits[0].saturating_sub(1);
                let mut b = digits[1].saturating_sub(1);
                let mut c = digits[2].saturating_sub(1);
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                if a < n
                    && b < n
                    && c < n
                    && a != b
                    && a != c
                    && b != c
                    && levels[a] + levels[b] + levels[c] <= 155
                {
                    return [a, b, c];
                }
            }
        }
    }

    if !valid_triples.is_empty() {
        return valid_triples[rng.next_usize(valid_triples.len())];
    }
    [0, 1, 2]
}

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedOption {
    pub value: String,
    pub mapping_path: String,
    pub matched_action: Option<String>,
}

fn map_choice_to_option(
    choice: &str,
    spec: &PositionSpec,
    picked: &[usize; 3],
    options: &[&PbsOption],
    own_sets: &[PokemonSet],
) -> Option<(String, &'static str)> {
    let mut parts = choice.split_whitespace();
    let verb = parts.next()?;
    let arg = parts.next()?;
    let my_side = spec.side;
    let active_slot = spec.sides[my_side].active.unwrap_or(picked[0]);
    let party_order: Vec<usize> = if spec.sides[my_side].party.is_empty() {
        picked.to_vec()
    } else {
        spec.sides[my_side].party.clone()
    };

    if verb == "move" {
        let move_arg = toid(arg);
        let base_arg = if move_arg.starts_with("hiddenpower") {
            "hiddenpower"
        } else {
            move_arg.as_str()
        };
        if let Some(own_set) = own_sets.get(active_slot) {
            if let Some(m_idx) = own_set.moves.iter().position(|m| {
                let id = toid(m);
                id == move_arg || (id.starts_with("hiddenpower") && base_arg == "hiddenpower")
            }) {
                let want = format!("W{}", m_idx + 1);
                if let Some(opt) = options.iter().find(|o| {
                    o.value == want
                        && o.pp.map(|p| p > 0).unwrap_or(true)
                        && o.move_id
                            .as_deref()
                            .is_none_or(|m| m == move_arg || m == base_arg)
                }) {
                    return Some((opt.value.clone(), "move-slot"));
                }
            }
        }
        if let Some(opt) = options.iter().find(|o| {
            o.kind == OptionKind::Move
                && o.move_id
                    .as_deref()
                    .map(|m| m == move_arg || m == base_arg)
                    .unwrap_or(false)
                && o.pp.map(|p| p > 0).unwrap_or(true)
        }) {
            return Some((opt.value.clone(), "move-id"));
        }
        // Automatic locked/forced move (`Value="A"`: Hyper Beam recharge, Outrage, Encore, Struggle)
        if let Some(opt) = options.iter().find(|o| o.kind == OptionKind::Auto) {
            return Some((opt.value.clone(), "auto-a"));
        }
    } else if verb == "switch" {
        if let Ok(pos) = arg.parse::<usize>() {
            if let Some(&target_slot) = pos.checked_sub(1).and_then(|idx| party_order.get(idx)) {
                let target_sp = own_sets.get(target_slot).map(|s| toid(&s.species));
                if let Some(c_idx) = picked.iter().position(|&s| s == target_slot) {
                    let want = format!("C{}", c_idx + 1);
                    if let Some(opt) = options.iter().find(|o| {
                        o.value == want
                            && o.hp.map(|h| h > 0).unwrap_or(true)
                            && match (o.species_id.as_deref(), target_sp.as_deref()) {
                                (Some(opt_sp), Some(want_sp)) => opt_sp == want_sp,
                                _ => true,
                            }
                    }) {
                        return Some((opt.value.clone(), "switch-slot"));
                    }
                }
                if let Some(sp_id) = target_sp {
                    if let Some(opt) = options.iter().find(|o| {
                        o.kind == OptionKind::Switch
                            && o.species_id.as_deref() == Some(sp_id.as_str())
                            && o.hp.map(|h| h > 0).unwrap_or(true)
                    }) {
                        return Some((opt.value.clone(), "switch-species"));
                    }
                }
            }
        }
    }
    None
}

/// Resolve a guaranteed-legal `<option Value="...">` from Castle's `<select Name="MOVE">`.
pub fn resolve_legal_pbs_option(
    best_choice: Option<&str>,
    root_policy: Option<&Value>,
    spec: &PositionSpec,
    picked: &[usize; 3],
    options: &[PbsOption],
    own_sets: &[PokemonSet],
    is_random: bool,
    rng: &mut SmallRng,
) -> ResolvedOption {
    if options.is_empty() {
        return ResolvedOption {
            value: "W1".to_string(),
            mapping_path: "empty-default-w1".to_string(),
            matched_action: None,
        };
    }
    let playable: Vec<&PbsOption> = options
        .iter()
        .filter(|o| match o.kind {
            OptionKind::Move => o.pp.map(|p| p > 0).unwrap_or(true),
            OptionKind::Switch => o.hp.map(|h| h > 0).unwrap_or(true),
            OptionKind::Auto | OptionKind::Other => true,
        })
        .collect();
    let pool: Vec<&PbsOption> = if playable.is_empty() {
        options.iter().collect()
    } else {
        playable
    };
    if pool.len() == 1 && pool[0].kind == OptionKind::Auto {
        return ResolvedOption {
            value: pool[0].value.clone(),
            mapping_path: "direct:auto-a".to_string(),
            matched_action: best_choice.map(str::to_string),
        };
    }

    if is_random {
        let opt = pool[rng.next_usize(pool.len())];
        return ResolvedOption {
            value: opt.value.clone(),
            mapping_path: "random".to_string(),
            matched_action: None,
        };
    }

    if let Some(best) = best_choice {
        if let Some((val, path)) = map_choice_to_option(best, spec, picked, &pool, own_sets) {
            return ResolvedOption {
                value: val,
                mapping_path: format!("direct:{path}"),
                matched_action: Some(best.to_string()),
            };
        }
    }

    if let Some(actions) = root_policy
        .and_then(|v| v.get("actions"))
        .and_then(Value::as_array)
    {
        for act in actions {
            if let Some(inp) = act.get("input").and_then(Value::as_str) {
                if let Some((val, path)) = map_choice_to_option(inp, spec, picked, &pool, own_sets)
                {
                    return ResolvedOption {
                        value: val,
                        mapping_path: format!("policy-fallback:{path}"),
                        matched_action: Some(inp.to_string()),
                    };
                }
            }
        }
    }

    ResolvedOption {
        value: pool[0].value.clone(),
        mapping_path: "first-playable-fallback".to_string(),
        matched_action: None,
    }
}

// ------------------------------------------------ Pseudonymized Opponent DB & Dynamic Belief

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OpponentMonRecord {
    pub species: String,
    pub species_id: String,
    pub level: u8,
    pub gender: String,
    pub item_flag: bool,
    pub picked_count: u32,
    pub max_hps: BTreeMap<String, u32>,
    pub items: BTreeMap<String, u32>,
    pub no_leftovers_count: u32,
    pub moves: BTreeMap<String, u32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShellRecord {
    pub games: u32,
    pub last_seen: String,
    pub mons: BTreeMap<String, OpponentMonRecord>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlayerRecord {
    pub token: String,
    pub games: u32,
    pub wins_against: u32,
    pub losses_against: u32,
    pub shells: BTreeMap<String, ShellRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpponentDb {
    pub schema: String,
    pub updated_at: String,
    /// Keyed strictly by pseudonymized `p_<12hex>` tokens — safe to git push!
    pub players: BTreeMap<String, PlayerRecord>,
    pub shells: BTreeMap<String, ShellRecord>,
}

impl Default for OpponentDb {
    fn default() -> Self {
        Self {
            schema: "pbs-opponent-db-v2-pseudonymized".to_string(),
            updated_at: utc_now_iso(),
            players: BTreeMap::new(),
            shells: BTreeMap::new(),
        }
    }
}

pub fn compute_shell_key(roster: &[PreviewMonInfo]) -> String {
    let mut keys: Vec<String> = roster
        .iter()
        .map(|m| format!("{}:{}", m.species_id, m.level))
        .collect();
    keys.sort();
    keys.join("/")
}

pub fn load_opponent_db(path: &Path) -> OpponentDb {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_opponent_db(db: &mut OpponentDb, path: &Path) -> Result<(), String> {
    db.updated_at = utc_now_iso();
    let val = serde_json::to_value(&*db).map_err(|e| format!("serialize opponent-db: {e}"))?;
    write_json_atomic(path, &val)
}

pub fn record_opponent_observation(
    db: &mut OpponentDb,
    foe_token: &str,
    foe_preview: &[PreviewMonInfo],
    seen_foe: &[SeenFoeMon],
    outcome: &str,
) {
    if foe_preview.len() != 6 {
        return;
    }
    let shell_key = compute_shell_key(foe_preview);
    let now = utc_now_iso();

    let update_shell = |bucket: &mut ShellRecord| {
        bucket.games += 1;
        bucket.last_seen = now.clone();
        for (i, pm) in foe_preview.iter().enumerate() {
            let mon_key = format!("{}:{}", pm.species_id, pm.level);
            let rec = bucket
                .mons
                .entry(mon_key)
                .or_insert_with(|| OpponentMonRecord {
                    species: pm.species.clone(),
                    species_id: pm.species_id.clone(),
                    level: pm.level,
                    gender: pm.gender.clone(),
                    item_flag: pm.item_flag,
                    ..Default::default()
                });
            if let Some(sf) = seen_foe.get(i) {
                if sf.appeared {
                    rec.picked_count += 1;
                }
                if let Some(mhp) = sf.max_hp.filter(|&x| x > 0) {
                    *rec.max_hps.entry(mhp.to_string()).or_insert(0) += 1;
                }
                if let Some(orig) = &sf.item_original {
                    *rec.items.entry(orig.clone()).or_insert(0) += 1;
                } else if sf.no_leftovers {
                    rec.no_leftovers_count += 1;
                }
                for mv in &sf.revealed_moves {
                    *rec.moves.entry(mv.clone()).or_insert(0) += 1;
                }
            }
        }
    };

    if !foe_token.is_empty() && foe_token != "p_unknown" {
        let p = db
            .players
            .entry(foe_token.to_string())
            .or_insert_with(|| PlayerRecord {
                token: foe_token.to_string(),
                ..Default::default()
            });
        p.games += 1;
        if outcome == "WIN" {
            p.wins_against += 1;
        } else if outcome == "LOSE" {
            p.losses_against += 1;
        }
        let sh = p.shells.entry(shell_key.clone()).or_default();
        update_shell(sh);
    }

    let gsh = db.shells.entry(shell_key).or_default();
    update_shell(gsh);
}

/// Load the clean embedded `belief-pool-v3` `MetaPool`.
/// Exact Castle `maxHp`, `hp_type_mask`, and deductive `excluded_items` are passed
/// natively via `PositionSpec` so Rust `Belief::consistent` and upstream's off-pool
/// fallback sampler operate without synthetic single-team collapse (fixes fork CRITICAL-1).
pub fn base_meta_pool() -> MetaPool {
    serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON).expect("embedded belief-pool-v3")
}
