//! The solver report: everything a study screen shows about one position.
//!
//! Assembled here rather than in the wasm bridge so the browser and the CLI
//! (`examples/solve_position.rs`) read the same numbers — the parity twin
//! rule this repo already applies to the benchmarks.
//!
//! Three things are reported beyond the score, because a score alone teaches
//! nothing about *why*:
//!
//! - the **root matrix**: the search's estimate per (our action, their
//!   action) pair, plus the two summaries a single number cannot carry —
//!   what an action is worth against an opponent playing the matrix's
//!   equilibrium mixture, and what it is worth against their best reply.
//!   The raw per-action mean is neither: it averages over the opponent
//!   actions UCB happened to explore, so it sits ABOVE the worst case and
//!   flatters every option that a rare reply punishes;
//! - the **damage table**: engine-truth damage, computed through
//!   `get_damage_synthetic`, so screens, boosts, items and type effects are
//!   the real ones rather than a calculator's re-derivation;
//! - a **searched line**: one continuation the tree actually visited.
//!
//! Every number that depends on a hidden field is labelled as such. The
//! opponent's damage output, its switch targets and the assumed line all
//! rest on an imputed set; presenting them as facts would teach the user to
//! trust a guess.

use nc2000_engine::battle::moveexec::{get_active_move, get_damage_synthetic};
use nc2000_engine::battle::SearchChoice;
use nc2000_engine::dex::{Category, Dex, MoveId, Multihit};
use nc2000_engine::state::{Battle, PokeId};
use serde_json::{json, Value};

use crate::blind::BlindSearch;
use crate::exact::solve_matrix_full;
use crate::import::ProtocolAgent;
use crate::observe::Observer;

pub const SCHEMA: &str = "nc2000-analysis-v1";

/// A cell sampled fewer times than this is not evidence about a worst case:
/// the minimum of six noisy estimates is biased low, and one thin cell would
/// own the answer. Such cells still show in the matrix (with their count) —
/// they are just not allowed to define `worst`.
const MIN_CELL: u32 = 20;

/// Playouts per ply of the searched line, as a share of the analysis that
/// asked for it and a ceiling on that share. Each ply is a full-information
/// search of one determinized state — far cheaper than the root's blind
/// search — so a tenth of the budget buys a continuation whose every step
/// was actually chosen. Tying it to the budget matters at both ends: a quick
/// look should not spend ten times its own cost on the story underneath it,
/// and a deep one should not illustrate itself with a shallow guess.
const LINE_ITERS_MAX: u32 = 3000;
const LINE_ITERS_MIN: u32 = 200;

/// Gen 2 damage variance: the top roll times 217/255, floored.
const MIN_ROLL_NUM: f64 = 217.0;
const MIN_ROLL_DEN: f64 = 255.0;

/// How an action reads to a UI, without any dex lookup on the other side.
fn action_json(b: &Battle, dex: &Dex, side: usize, obs: Option<&Observer>, c: SearchChoice) -> Value {
    match c {
        SearchChoice::Move(id) => json!({
            "input": c.to_input(dex),
            "kind": "move",
            "move": dex.moves.key(id),
        }),
        SearchChoice::Switch(pos) => {
            let slot = b.sides[side].party.get(pos as usize - 1).copied();
            // A never-appeared opponent mon's identity is imputed, not known:
            // naming it here would hand the user a guess in the shape of a
            // fact. Its own side always knows.
            let known = match (slot, obs) {
                (Some(sl), Some(o)) => o.mons().get(sl as usize).map(|m| m.appeared).unwrap_or(false),
                (Some(_), None) => true,
                _ => false,
            };
            let species = slot
                .filter(|_| known)
                .map(|sl| dex.species.key(b.sides[side].roster[sl as usize].species).to_string());
            json!({
                "input": c.to_input(dex),
                "kind": "switch",
                "pos": pos,
                "species": species,
            })
        }
        SearchChoice::Team(slots) => json!({
            "input": c.to_input(dex),
            "kind": "team",
            "slots": slots,
        }),
        SearchChoice::Pass => json!({"input": c.to_input(dex), "kind": "pass"}),
    }
}

/// One attacker move against the current defender.
fn damage_row(
    b: &mut Battle,
    dex: &Dex,
    att: PokeId,
    def: PokeId,
    mid: MoveId,
    revealed: bool,
) -> Value {
    let ms = dex.move_static(mid);
    let move_key = dex.moves.key(mid);
    let a_level = b.poke(att).level;
    let (hp, maxhp, def_level) = {
        let d = b.poke(def);
        (d.hp, d.maxhp, d.level)
    };
    let mut fake = get_active_move(dex, mid);
    fake.no_damage_variance = true;
    fake.will_crit = Some(false);
    // Hidden Power's type and power come from callbacks `get_damage` never
    // runs; plant them from the attacker's rolled DVs, exactly as the ad-hoc
    // damage harness does.
    if move_key == "hiddenpower" {
        let a = b.poke(att);
        fake.move_type = a.hp_type;
        fake.base_move_type = a.hp_type;
        let special = matches!(
            dex.type_name(a.hp_type),
            "Fire" | "Water" | "Grass" | "Electric" | "Psychic" | "Ice" | "Dragon" | "Dark"
        );
        fake.category = if special { Category::Special } else { Category::Physical };
    }

    let (min, max, crit, hits_guaranteed, hits_best) = if ms.ohko {
        // Gen 2 OHKO moves fail against higher-level targets even when they would connect.
        let hit_dmg = if a_level < def_level {
            0
        } else {
            get_damage_synthetic(b, dex, att, def, fake.clone()).unwrap_or(0.0) as i32
        };
        let hits = if hit_dmg > 0 && hp > 0 { Some(1) } else { None };
        (hit_dmg, hit_dmg, hit_dmg, hits, hits)
    } else if move_key == "psywave" {
        // Engine draws uniform integer in [1, max(2, level + level/2)) without crits.
        let check = get_damage_synthetic(b, dex, att, def, fake.clone());
        let (lo, hi) = if check.is_some() {
            let lv = a_level as i32;
            let upper = (lv + lv / 2).max(2) - 1;
            (1, upper.max(1))
        } else {
            (0, 0)
        };
        let hg = if lo > 0 && hp > 0 { Some((hp + lo - 1) / lo) } else { None };
        let hb = if hi > 0 && hp > 0 { Some((hp + hi - 1) / hi) } else { None };
        (lo, hi, hi, hg, hb)
    } else if move_key == "superfang" {
        let dmg = get_damage_synthetic(b, dex, att, def, fake.clone()).unwrap_or(0.0) as i32;
        let hits = if dmg > 0 && hp > 0 {
            let mut rem = hp;
            let mut count = 0i32;
            while rem > 0 {
                rem -= (rem / 2).max(1);
                count += 1;
            }
            Some(count)
        } else {
            None
        };
        (dmg, dmg, dmg, hits, hits)
    } else {
        let single_max = get_damage_synthetic(b, dex, att, def, fake.clone()).unwrap_or(0.0) as i32;
        let fixed = ms.damage.is_some()
            || ms.no_damage_variance
            || matches!(move_key, "counter" | "mirrorcoat" | "bide");
        let single_min = if fixed {
            single_max
        } else if single_max >= 1 {
            (((single_max as f64) * MIN_ROLL_NUM / MIN_ROLL_DEN).floor() as i32).max(1)
        } else {
            0
        };
        fake.will_crit = Some(true);
        let single_crit = if fixed {
            single_max
        } else {
            get_damage_synthetic(b, dex, att, def, fake).unwrap_or(0.0) as i32
        };
        let (min_hits, max_hits) = match ms.multihit {
            Some(Multihit::Fixed(n)) if n > 1 => (n, n),
            Some(Multihit::Range(lo, hi)) if hi > 1 => (lo.max(1), hi),
            _ => (1, 1),
        };
        let min_tot = single_min.saturating_mul(min_hits);
        let max_tot = single_max.saturating_mul(max_hits);
        let crit_tot = single_crit.saturating_mul(max_hits);
        let hg = if min_tot > 0 && hp > 0 {
            Some((hp + min_tot - 1) / min_tot)
        } else {
            None
        };
        let hb = if max_tot > 0 && hp > 0 {
            Some((hp + max_tot - 1) / max_tot)
        } else {
            None
        };
        (min_tot, max_tot, crit_tot, hg, hb)
    };

    let ko = if max <= 0 || hp <= 0 {
        "never"
    } else if min >= hp {
        "always"
    } else if max >= hp {
        "possible"
    } else {
        "never"
    };
    json!({
        "move": move_key,
        "revealed": revealed,
        "min": min,
        "max": max,
        "crit": crit,
        // `null` = never misses (PS `accuracy: true`), which is a different
        // statement from 100%.
        "accuracy": match ms.accuracy {
            nc2000_engine::dex::Accuracy::AlwaysHits => None,
            nc2000_engine::dex::Accuracy::Pct(p) => Some(p),
        },
        "hp": hp,
        "maxhp": maxhp,
        // Hits to KO: the guaranteed count (every roll minimum) and the
        // luckiest one. Equal ⇒ the count is not a roll at all.
        "hitsGuaranteed": hits_guaranteed,
        "hitsBest": hits_best,
        "ko": ko,
    })
}

/// Both actives' damage in both directions. `theirs` rests on the imputed
/// opponent set the searcher is currently holding, so each row says whether
/// the move was publicly revealed or assumed.
pub fn damage_table(battle: &Battle, dex: &Dex, side: usize, obs: Option<&Observer>) -> Value {
    let mut b = battle.clone();
    b.set_log_enabled(false);
    let (Some(mine), Some(theirs)) = (b.active_id(side), b.active_id(1 - side)) else {
        return json!({"mine": [], "theirs": []});
    };
    let mine_alive = !b.poke(mine).fainted && b.poke(mine).hp > 0;
    let theirs_alive = !b.poke(theirs).fainted && b.poke(theirs).hp > 0;
    if !mine_alive || !theirs_alive {
        return json!({"mine": [], "theirs": []});
    }
    let my_moves: Vec<MoveId> = b.poke(mine).move_slots.iter().map(|m| m.id).collect();
    let their_moves: Vec<MoveId> = b.poke(theirs).move_slots.iter().map(|m| m.id).collect();
    let their_slot = theirs.slot as usize;
    let revealed: Vec<MoveId> = obs
        .and_then(|o| o.mons().get(their_slot))
        .map(|m| m.revealed_moves.clone())
        .unwrap_or_default();
    let attack: Vec<Value> =
        my_moves.iter().map(|&m| damage_row(&mut b, dex, mine, theirs, m, true)).collect();
    let defend: Vec<Value> = their_moves
        .iter()
        .map(|&m| {
            let known = revealed.iter().any(|&r| crate::observe::move_matches(dex, m, r));
            damage_row(&mut b, dex, theirs, mine, m, known)
        })
        .collect();
    json!({"mine": attack, "theirs": defend})
}

/// The full report for a decision point the agent has already installed.
/// `line_plies` = 0 skips the searched line (it costs one determinization
/// and a few engine steps, which is nothing next to the search, but a caller
/// stepping the search in slices does not want it on every tick).
pub fn report(agent: &ProtocolAgent, dex: &Dex, line_plies: usize, line_seed: u64) -> Value {
    let Some(search) = agent.search() else {
        return json!({"schema": SCHEMA, "error": "no position installed"});
    };
    let side = agent.side();
    let battle = agent.battle();
    let obs = agent.observer();

    let acts = search.actions();
    let visits = search.visits();
    let means = search.means();
    let dominated = search.dominated();
    let reasons = search.dominated_reasons();
    let total: u32 = visits.iter().sum();

    let mut order: Vec<usize> = (0..acts.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(visits[i]));

    let m = MatrixSummary::build(search, &means, visits, &order);

    let actions: Vec<Value> = order
        .iter()
        .enumerate()
        .map(|(rank, &i)| {
            let mut row = battle
                .map(|b| action_json(b, dex, side, None, acts[i]))
                .unwrap_or_else(|| json!({"input": acts[i].to_input(dex)}));
            row["visits"] = json!(visits[i]);
            row["mean"] = json!(if visits[i] > 0 { Some(means[i]) } else { None::<f64> });
            row["frac"] = json!(if total > 0 {
                visits[i] as f64 / total as f64
            } else if acts.is_empty() {
                0.0
            } else {
                1.0 / acts.len() as f64
            });
            // What the action is worth if they answer it with the mixture
            // the matrix says they should, and if they answer it with the
            // single reply that hurts it most. The first is the value of
            // choosing it in a simultaneous game; the second is the floor.
            row["equity"] = json!(m.equity.get(rank).copied().flatten());
            row["worst"] = json!(m.worst.get(rank).copied().flatten());
            row["mix"] = json!(m.mix_mine.get(rank).copied());
            row["dominated"] = json!(dominated.get(i).copied().unwrap_or(false));
            row["reason"] = json!(reasons.get(i).copied().flatten());
            row
        })
        .collect();

    json!({
        "schema": SCHEMA,
        "side": side,
        "turn": battle.map(|b| b.turn).unwrap_or(0),
        "iterations": search.iterations(),
        "preview": search.is_preview(),
        "belief": serde_json::from_str::<Value>(&agent.belief_info()).unwrap_or(Value::Null),
        "actions": actions,
        // The position's own value, and the mixture each side should play to
        // hold it. In a simultaneous game a single best move is the special
        // case, not the rule — this is where that becomes visible.
        "equilibrium": {
            "value": m.value,
            "theirs": m.mix_theirs,
        },
        "matrix": matrix_json(search, battle, dex, side, obs, &m),
        "damage": battle
            .map(|b| damage_table(b, dex, side, obs))
            .unwrap_or_else(|| json!({"mine": [], "theirs": []})),
        "line": if line_plies > 0 {
            line_json(agent, dex, line_seed, line_plies)
        } else {
            Value::Null
        },
    })
}

/// The sampled root matrix, summarized once and read by everything that
/// needs it: the grid the screen draws, the per-action equity and floor, and
/// the equilibrium mixture.
struct MatrixSummary {
    /// Opponent replies, busiest first.
    cols: Vec<SearchChoice>,
    /// `cells[row][col]` — `None` where the pair was never sampled. Rows
    /// follow the display order handed in, not the action order.
    cells: Vec<Vec<Option<(u32, f64)>>>,
    /// Per row, value against the opponent's equilibrium mixture (`None` when unsearched).
    equity: Vec<Option<f64>>,
    /// Per row, the worst sampled reply (`None` when every cell in the row
    /// is too thin to be evidence).
    worst: Vec<Option<f64>>,
    /// Equilibrium mixtures, ours and theirs (`None` when no opponent reply column had evidence).
    mix_mine: Vec<f64>,
    mix_theirs: Option<Vec<f64>>,
    /// The game value of the sampled matrix (`None` when zero search iterations ran).
    value: Option<f64>,
}

impl MatrixSummary {
    fn build(
        search: &BlindSearch,
        means: &[f64],
        visits: &[u32],
        order: &[usize],
    ) -> MatrixSummary {
        let sampled = search.root_matrix();
        let eligible = search.eligible_flags();
        let total: u32 = visits.iter().sum();
        let mut cols: Vec<SearchChoice> = Vec::new();
        for &(_, c, _, _) in &sampled {
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        let weight = |c: SearchChoice| -> u32 {
            sampled.iter().filter(|(_, cc, _, _)| *cc == c).map(|(_, _, n, _)| *n).sum()
        };
        cols.sort_by_key(|&c| std::cmp::Reverse(weight(c)));

        let cells: Vec<Vec<Option<(u32, f64)>>> = order
            .iter()
            .map(|&row| {
                cols.iter()
                    .map(|&c| {
                        sampled
                            .iter()
                            .find(|(a, cc, _, _)| *a == row && *cc == c)
                            .map(|&(_, _, n, mean)| (n, mean))
                    })
                    .collect()
            })
            .collect();

        let rows = order.len();
        if rows == 0 {
            return MatrixSummary {
                cols,
                cells,
                equity: vec![],
                worst: vec![],
                mix_mine: vec![],
                mix_theirs: None,
                value: None,
            };
        }

        // Restrict player equilibrium support to eligible (undominated / allowed)
        // rows that actually received search visits, so a 0-visit dominated row's
        // default `0.5` mean can never capture equilibrium mass when losing.
        let mut active_rows: Vec<usize> = (0..rows)
            .filter(|&r| {
                let i = order[r];
                eligible[i] && (visits[i] > 0 || total == 0)
            })
            .collect();
        if active_rows.is_empty() {
            active_rows = (0..rows).filter(|&r| eligible[order[r]]).collect();
        }
        if active_rows.is_empty() {
            active_rows = (0..rows).collect();
        }

        let row_fallback = |r: usize| -> f64 {
            let i = order[r];
            if total > 0 && visits[i] == 0 {
                0.0
            } else {
                means[i].clamp(0.0, 1.0)
            }
        };

        // Only cells the search actually sampled enough times are evidence.
        // Everything thinner is replaced by the row's own average — the one
        // stand-in that adds no claim about the reply it stands for — and a
        // column with no evidence anywhere is dropped rather than handed to
        // the solver as a reply the opponent might have.
        let thick = |c: Option<(u32, f64)>| c.filter(|(n, _)| *n >= MIN_CELL).map(|(_, m)| m);
        let mut keep: Vec<usize> = (0..cols.len())
            .filter(|&c| active_rows.iter().any(|&r| thick(cells[r][c]).is_some()))
            .collect();
        if keep.is_empty() {
            keep = (0..cols.len())
                .filter(|&c| cells.iter().any(|row| thick(row[c]).is_some()))
                .collect();
        }
        let ncols = keep.len();
        if ncols == 0 {
            if total == 0 {
                let mut mix_mine = vec![0.0; rows];
                let p = 1.0 / active_rows.len() as f64;
                for &r in &active_rows {
                    mix_mine[r] = p;
                }
                return MatrixSummary {
                    cols,
                    cells,
                    equity: vec![None; rows],
                    worst: vec![None; rows],
                    mix_mine,
                    mix_theirs: None,
                    value: None,
                };
            }
            let equity: Vec<Option<f64>> = (0..rows).map(|r| Some(row_fallback(r))).collect();
            let mut mix_mine = vec![0.0; rows];
            mix_mine[active_rows[0]] = 1.0;
            let value = (0..rows)
                .map(|r| equity[r].unwrap_or(0.0) * mix_mine[r])
                .sum::<f64>()
                .clamp(0.0, 1.0);
            return MatrixSummary {
                cols,
                cells,
                equity,
                worst: vec![None; rows],
                mix_mine,
                mix_theirs: None,
                value: Some(value),
            };
        }

        let mut flat = vec![0.0f64; rows * ncols];
        for r in 0..rows {
            let fb = row_fallback(r);
            for (c, &col) in keep.iter().enumerate() {
                flat[r * ncols + c] = thick(cells[r][col]).unwrap_or(fb);
            }
        }

        let n_act = active_rows.len();
        let mut sub_flat = vec![0.0f64; n_act * ncols];
        for (sr, &r) in active_rows.iter().enumerate() {
            sub_flat[sr * ncols..(sr + 1) * ncols]
                .copy_from_slice(&flat[r * ncols..(r + 1) * ncols]);
        }
        let sol = solve_matrix_full(&sub_flat, n_act, ncols);
        let normalize = |v: &[f64]| -> Vec<f64> {
            let clamped: Vec<f64> = v
                .iter()
                .map(|&p| if p.is_finite() && p > 0.0 { p } else { 0.0 })
                .collect();
            let sum: f64 = clamped.iter().sum();
            if sum > 0.0 {
                clamped.into_iter().map(|p| p / sum).collect()
            } else {
                vec![1.0 / v.len().max(1) as f64; v.len()]
            }
        };
        let x_act = normalize(&sol.x);
        let mix_kept = normalize(&sol.y);
        let mut mix_mine = vec![0.0; rows];
        for (sr, &r) in active_rows.iter().enumerate() {
            mix_mine[r] = x_act[sr];
        }

        let equity: Vec<Option<f64>> = (0..rows)
            .map(|r| {
                Some(
                    (0..ncols)
                        .map(|c| flat[r * ncols + c] * mix_kept[c])
                        .sum::<f64>()
                        .clamp(0.0, 1.0),
                )
            })
            .collect();
        let value: f64 = (0..rows)
            .map(|r| equity[r].unwrap_or(0.0) * mix_mine[r])
            .sum::<f64>()
            .clamp(0.0, 1.0);
        // The floor is the minimum of the SAME row the equity averages over,
        // so it can never sit above it — and it is reported only for a row
        // that has some evidence to floor.
        let worst: Vec<Option<f64>> = (0..rows)
            .map(|r| {
                keep.iter().any(|&c| thick(cells[r][c]).is_some()).then(|| {
                    (0..ncols).map(|c| flat[r * ncols + c]).fold(f64::INFINITY, f64::min)
                })
            })
            .collect();
        // The mixture is reported over the columns as displayed, so a dropped
        // column reads as the zero it is.
        let mut mix_theirs = vec![0.0; cols.len()];
        for (c, &col) in keep.iter().enumerate() {
            mix_theirs[col] = mix_kept[c];
        }
        MatrixSummary {
            cols,
            cells,
            equity,
            worst,
            mix_mine,
            mix_theirs: Some(mix_theirs),
            value: Some(value),
        }
    }
}

/// The grid the screen draws. Unsampled cells are `null`: UCB concentrates,
/// so most of a wide matrix is genuinely unmeasured, and a zero there would
/// read as a verdict. Each column also carries how often the reply was even
/// LEGAL — in blind play a move exists only in the candidate teams that
/// carry it, and a column sampled rarely because it is rarely available says
/// something quite different from one the search kept declining.
fn matrix_json(
    search: &BlindSearch,
    battle: Option<&Battle>,
    dex: &Dex,
    side: usize,
    obs: Option<&Observer>,
    m: &MatrixSummary,
) -> Value {
    let iters = search.iterations().max(1) as f64;
    let avail = search.root_replies();
    let is_preview = search.is_preview();
    json!({
        "cols": m
            .cols
            .iter()
            .map(|&c| {
                let mut col = match battle {
                    Some(b) => action_json(b, dex, 1 - side, obs, c),
                    None => json!({"input": c.to_input(dex)}),
                };
                if is_preview {
                    // At team preview, the opponent's legal picks depend only on their
                    // public preview species/levels and level cap (identical across all
                    // determinizations), so every displayed reply triple is 100% legal.
                    col["available"] = json!(1.0);
                } else {
                    let n = avail.iter().find(|(x, _)| *x == c).map(|(_, n)| *n).unwrap_or(0);
                    col["available"] = json!(n as f64 / iters);
                }
                col
            })
            .collect::<Vec<Value>>(),
        "cells": m
            .cells
            .iter()
            .map(|row| {
                Value::Array(
                    row.iter()
                        .map(|c| match c {
                            Some((n, mean)) => json!({"n": n, "mean": mean}),
                            None => Value::Null,
                        })
                        .collect(),
                )
            })
            .collect::<Vec<Value>>(),
    })
}

fn line_json(agent: &ProtocolAgent, dex: &Dex, seed: u64, plies: usize) -> Value {
    let (Some(search), Some(belief), Some(obs)) =
        (agent.search(), agent.belief(), agent.observer())
    else {
        return Value::Null;
    };
    let iters = (search.iterations() / 10).clamp(LINE_ITERS_MIN, LINE_ITERS_MAX);
    let line = search.principal_line(dex, belief, obs, seed, plies, iters, search.best());
    json!({
        "assumed": line
            .assumed
            .iter()
            .enumerate()
            .map(|(slot, (species, moves))| json!({
                "slot": slot,
                "species": dex.species.key(*species),
                "moves": moves.iter().map(|&m| dex.moves.key(m)).collect::<Vec<_>>(),
                // A mon that has appeared has a public species; its moves may
                // still be assumed. One that has not is assumed entirely.
                "appeared": obs.mons().get(slot).map(|m| m.appeared).unwrap_or(false),
            }))
            .collect::<Vec<Value>>(),
        "steps": line
            .steps
            .iter()
            .map(|s| json!({
                "mine": s.mine.map(|c| c.to_input(dex)),
                "theirs": s.theirs.map(|c| c.to_input(dex)),
                "mineTarget": s.mine_target.map(|sp| dex.species.key(sp)),
                "theirsTarget": s.theirs_target.map(|sp| dex.species.key(sp)),
                "iterations": s.iterations,
                // How likely the shown outcome was, among this step's chance
                // events. A line that keeps taking 30% branches is a story;
                // this is how the reader tells the two apart.
                "prob": s.prob,
                "effects": s
                    .effects
                    .iter()
                    .map(|e| json!({
                        "side": e.side,
                        "mine": e.side == agent.side(),
                        "species": dex.species.key(e.species),
                        "hpBefore": e.hp_before,
                        "hpAfter": e.hp_after,
                        "maxhp": e.maxhp,
                        "statusBefore": e.status_before.as_str(),
                        "statusAfter": e.status_after.as_str(),
                        "active": e.active,
                        "switchedIn": e.switched_in,
                    }))
                    .collect::<Vec<Value>>(),
                "outcome": s.outcome.map(|o| match o {
                    nc2000_engine::battle::Outcome::P1Win => "p1",
                    nc2000_engine::battle::Outcome::P2Win => "p2",
                    nc2000_engine::battle::Outcome::Tie => "tie",
                }),
            }))
            .collect::<Vec<Value>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::damage_row;
    use nc2000_engine::battle::PokemonSet;
    use nc2000_engine::state::Battle;

    #[test]
    fn damage_row_preserves_fixed_damage_and_floors_chip_to_one() {
        let dex = conformance::load_dex();
        let p1: Vec<PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Chansey", "species": "Chansey", "item": "", "level": 10,
                "moves": ["Seismic Toss", "Ember"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "ivs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
            }
        ]))
        .unwrap();
        let p2: Vec<PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Omastar", "species": "Omastar", "item": "", "level": 55,
                "moves": ["Tackle"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 255, "atk": 255, "def": 255, "spa": 255, "spd": 255, "spe": 255},
                "ivs": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30, "spe": 30}
            }
        ]))
        .unwrap();
        let mut b = Battle::from_fixture(&dex, "1,2,3,4", &p1, &p2).unwrap();
        b.choose(&dex, 0, "team 1").unwrap();
        b.choose(&dex, 1, "team 1").unwrap();
        let att = b.active_id(0).unwrap();
        let def = b.active_id(1).unwrap();

        let toss_id = dex.moves.id("seismictoss").unwrap();
        let toss = damage_row(&mut b, &dex, att, def, toss_id, true);
        assert_eq!(toss["min"], 10);
        assert_eq!(toss["max"], 10);
        assert_eq!(toss["crit"], 10);

        let chip_id = dex.moves.id("ember").unwrap();
        let chip = damage_row(&mut b, &dex, att, def, chip_id, true);
        assert_eq!(chip["max"], 1);
        assert_eq!(chip["min"], 1);
    }
}
