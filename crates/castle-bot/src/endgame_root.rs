//! Post-search root regime classification (`FastWin` / `SafeWin` / `ComebackLoss`)
//! and endgame-aware root decision selection on `64 B` `BattleState`.
//!
//! Ported natively from `nc2000-bot::endgame_root` (`Stage C2`):
//! - Tracks per-root-action second moments (`w2`), terminal win/loss counts,
//!   expected turns-to-win / turns-to-survive, and static tactical desperation
//!   without perturbing tree RNG or exploration.
//! - Prevents horizon-cutoff stalling in `FastWin`/`SafeWin` and preserves
//!   comeback outs / mistake-EV pressure in `ComebackLoss`.

use gen2_castle_engine::dex_data::{
    MoveEffect, SecKind, MF_DEFROST, MOVE_NONE, MOVE_TABLE, TYPE_FLYING,
};
use gen2_castle_engine::state::{Phase, Status, Winner};
use gen2_castle_engine::{Action, BattleState, BattleStatic};

use crate::nash::MAX_MAT;
use crate::physics::{move_eff_exp_exact, PhysicsWorldLut};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndgameRegime {
    Normal,
    FastWin,
    SafeWin,
    ComebackLoss,
}

/// Terminal summary of one `IS-DUCT` rollout for `EndgameRootStats::record`.
#[derive(Clone, Copy, Debug)]
pub struct SimEndSummary {
    pub winner: Winner,
    pub turn: u16,
    pub alive: [u8; 2],
}

/// Compare two root actions by visits first, breaking ties by empirical mean reward
/// (`rewards / visits`) and lower index.
#[inline]
pub(crate) fn cmp_visits_then_mean(
    visits: &[u32],
    rewards: &[f64],
    a: usize,
    b: usize,
) -> std::cmp::Ordering {
    let mean = |i: usize| {
        let n = visits[i];
        if n > 0 {
            rewards[i] / f64::from(n)
        } else {
            f64::NEG_INFINITY
        }
    };
    visits[a]
        .cmp(&visits[b])
        .then_with(|| mean(a).total_cmp(&mean(b)))
        .then_with(|| b.cmp(&a))
}

#[derive(Clone, Debug)]
pub struct EndgameActionMetrics {
    pub action: Action,
    pub visits: u32,
    pub mean: f64,
    pub downside: f64,
    pub win_rate: f64,
    pub loss_rate: f64,
    pub win_turns: f64,
    pub survive_turns: f64,
    pub trap_risk: f64,
    pub mistake_ev: f64,
    pub desperation: f64,
    pub score: f64,
}

#[derive(Clone, Debug)]
pub struct EndgameDecisionInfo {
    pub regime: EndgameRegime,
    pub mu_star: f64,
    pub legacy_idx: usize,
    pub chosen_idx: usize,
    pub actions: Vec<EndgameActionMetrics>,
}

/// Per-root-action auxiliary statistics accumulated alongside `root_own_w` without
/// altering RNG draws or tree exploration.
#[derive(Clone, Debug)]
pub struct EndgameRootStats {
    pub m: usize,
    pub root_turn: u16,
    pub base_turn_offset: u16,
    pub w2: [f64; MAX_MAT],
    pub win_n: [u32; MAX_MAT],
    pub loss_n: [u32; MAX_MAT],
    pub win_turns: [f64; MAX_MAT],
    pub survive_turns: [f64; MAX_MAT],
    pub desperation: [f64; MAX_MAT],
}

impl EndgameRootStats {
    /// Zero-cost accumulator-only instance for worker shard `record()` deltas (skips
    /// `tactical_desperation_bonus`, which is computed once on the coordinator).
    #[inline]
    pub fn empty_for_record(m: usize, root_turn: u16, base_turn_offset: u16) -> Self {
        Self {
            m: m.min(MAX_MAT),
            root_turn,
            base_turn_offset,
            w2: [0.0; MAX_MAT],
            win_n: [0; MAX_MAT],
            loss_n: [0; MAX_MAT],
            win_turns: [0.0; MAX_MAT],
            survive_turns: [0.0; MAX_MAT],
            desperation: [0.0; MAX_MAT],
        }
    }

    pub fn new(
        states: &[BattleState],
        infos: &[BattleStatic],
        weights: &[f64],
        phys_luts: &[Option<&PhysicsWorldLut>],
        own_side: usize,
        acts: &[Action],
    ) -> Self {
        let m = acts.len().min(MAX_MAT);
        let root_turn = states.first().map_or(1, |s| s.turn());
        let base_turn_offset = states.first().map_or(0, |s| {
            u16::from(matches!(
                s.phase(),
                Phase::ForceSwitchP1
                    | Phase::ForceSwitchP2
                    | Phase::ForceSwitchBoth
                    | Phase::BatonPassP1
                    | Phase::BatonPassP2
            ))
        });
        let mut desperation = [0.0f64; MAX_MAT];
        let mut w_tot = 0.0f64;
        for (k, (st, info)) in states.iter().zip(infos.iter()).enumerate() {
            let wk = weights.get(k).copied().unwrap_or(1.0).max(0.0);
            if wk <= 0.0 {
                continue;
            }
            w_tot += wk;
            let plut = phys_luts.get(k).copied().flatten();
            for i in 0..m {
                desperation[i] +=
                    wk * tactical_desperation_bonus(st, info, plut, own_side, acts[i]);
            }
        }
        if w_tot > 0.0 {
            for d in &mut desperation[..m] {
                *d /= w_tot;
            }
        }
        Self {
            m,
            root_turn,
            base_turn_offset,
            w2: [0.0; MAX_MAT],
            win_n: [0; MAX_MAT],
            loss_n: [0; MAX_MAT],
            win_turns: [0.0; MAX_MAT],
            survive_turns: [0.0; MAX_MAT],
            desperation,
        }
    }

    #[inline]
    pub fn record(&mut self, own_side: usize, act_idx: usize, my_reward: f64, end: SimEndSummary) {
        if act_idx >= self.m {
            return;
        }
        let mine = my_reward;
        self.w2[act_idx] += mine * mine;
        let my_win = if (own_side & 1) == 0 {
            Winner::P1
        } else {
            Winner::P2
        };
        let my_loss = if (own_side & 1) == 0 {
            Winner::P2
        } else {
            Winner::P1
        };
        let is_win = end.winner == my_win || mine >= 0.999_999;
        let is_loss = end.winner == my_loss || mine <= 0.000_001;
        let base_turn = self.root_turn.saturating_add(self.base_turn_offset);
        let completed_turns = end.turn.saturating_sub(base_turn) as f64;
        let opp_alive = end.alive[1 - (own_side & 1)] as f64;
        let my_alive = end.alive[own_side & 1] as f64;
        let win_t = if is_win {
            if end.winner == Winner::Ongoing {
                completed_turns + 1.0 + opp_alive
            } else {
                completed_turns + 1.0
            }
        } else {
            completed_turns + 2.0 + 3.0 * opp_alive + 6.0 * (1.0 - mine)
        };
        let survive_t = if is_loss {
            completed_turns + 1.0
        } else {
            completed_turns + 2.0 + 3.0 * my_alive + 6.0 * mine
        };
        if is_win {
            self.win_n[act_idx] = self.win_n[act_idx].saturating_add(1);
        }
        if is_loss {
            self.loss_n[act_idx] = self.loss_n[act_idx].saturating_add(1);
        }
        self.win_turns[act_idx] += win_t;
        self.survive_turns[act_idx] += survive_t;
    }

    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        let m = self.m.min(other.m);
        for i in 0..m {
            self.w2[i] += other.w2[i];
            self.win_n[i] = self.win_n[i].saturating_add(other.win_n[i]);
            self.loss_n[i] = self.loss_n[i].saturating_add(other.loss_n[i]);
            self.win_turns[i] += other.win_turns[i];
            self.survive_turns[i] += other.survive_turns[i];
        }
    }

    pub fn analyze(
        &self,
        acts: &[Action],
        total_visits: &[u32],
        rewards: &[f64],
        reply_metrics: impl Fn(usize, u32, f64) -> (f64, f64),
    ) -> Option<EndgameDecisionInfo> {
        let k = acts.len().min(self.m);
        if k == 0 {
            return None;
        }
        let legacy_idx = (0..k).max_by(|&a, &b| cmp_visits_then_mean(total_visits, rewards, a, b))?;
        let n_max = (0..k).map(|i| total_visits[i]).max().unwrap_or(0);
        let mut metrics: Vec<EndgameActionMetrics> = (0..k)
            .map(|i| {
                let n = total_visits[i];
                let mean = if n > 0 { rewards[i] / n as f64 } else { 0.5 };
                let w2_i = self.w2[i];
                let win_n_i = self.win_n[i];
                let loss_n_i = self.loss_n[i];
                let win_t_i = self.win_turns[i];
                let surv_t_i = self.survive_turns[i];
                let m2 = if n > 0 { w2_i / n as f64 } else { 0.25 };
                let downside = (1.0 - 2.0 * mean + m2).max(0.0);
                let win_rate = if n > 0 { win_n_i as f64 / n as f64 } else { 0.0 };
                let loss_rate = if n > 0 { loss_n_i as f64 / n as f64 } else { 0.0 };
                let win_turns = if n > 0 { win_t_i / n as f64 } else { 20.0 };
                let survive_turns = if n > 0 { surv_t_i / n as f64 } else { 1.0 };
                let (trap_risk, mistake_ev) = if n > 0 {
                    reply_metrics(i, n, mean)
                } else {
                    (0.0, mean)
                };
                EndgameActionMetrics {
                    action: acts[i],
                    visits: n,
                    mean,
                    downside,
                    win_rate,
                    loss_rate,
                    win_turns,
                    survive_turns,
                    trap_risk,
                    mistake_ev,
                    desperation: self.desperation[i],
                    score: mean,
                }
            })
            .collect();

        if k <= 1 || n_max == 0 {
            return Some(EndgameDecisionInfo {
                regime: EndgameRegime::Normal,
                mu_star: metrics[legacy_idx].mean,
                legacy_idx,
                chosen_idx: legacy_idx,
                actions: metrics,
            });
        }

        let min_v = (n_max / 8).clamp(8, 256).min(n_max);
        let well_sampled: Vec<usize> = (0..k).filter(|&i| total_visits[i] >= min_v).collect();
        let mu_star = well_sampled
            .iter()
            .map(|&i| metrics[i].mean)
            .fold(f64::NEG_INFINITY, f64::max);
        let mu_legacy = metrics[legacy_idx].mean;
        let emp_var = |i: usize| -> f64 {
            let n = total_visits[i];
            if n == 0 {
                return 0.25;
            }
            let m = rewards[i] / n as f64;
            let m2 = self.w2[i] / n as f64;
            (m2 - m * m).max(1e-4)
        };
        let se_vs_legacy = |i: usize| -> f64 {
            let n_i = total_visits[i].max(1) as f64;
            let n_l = total_visits[legacy_idx].max(1) as f64;
            (emp_var(i) / n_i + emp_var(legacy_idx) / n_l).sqrt()
        };

        // ---- Regime 1: Completely Winning (`FastWin`)
        let max_win_rate = well_sampled
            .iter()
            .map(|&i| metrics[i].win_rate)
            .fold(0.0_f64, f64::max);
        let min_loss_rate = well_sampled
            .iter()
            .map(|&i| metrics[i].loss_rate)
            .fold(1.0_f64, f64::min);
        let is_fast_win_regime = (mu_star >= 0.985 && mu_legacy >= 0.970)
            || (mu_star >= 0.93
                && mu_legacy >= 0.91
                && max_win_rate >= 0.85
                && min_loss_rate <= 0.002);
        if is_fast_win_regime {
            let top_win: Vec<usize> = well_sampled
                .iter()
                .copied()
                .filter(|&i| {
                    let slack = (1.5 * se_vs_legacy(i)).clamp(0.0025, 0.012);
                    metrics[i].mean + slack >= mu_star
                })
                .collect();
            let min_loss = top_win
                .iter()
                .map(|&i| metrics[i].loss_rate)
                .fold(f64::INFINITY, f64::min);
            let min_down = top_win
                .iter()
                .map(|&i| metrics[i].downside)
                .fold(f64::INFINITY, f64::min);
            let min_trap = top_win
                .iter()
                .map(|&i| metrics[i].trap_risk)
                .fold(f64::INFINITY, f64::min);

            for i in 0..k {
                let m = &metrics[i];
                let switch_turn_pen =
                    if !acts[legacy_idx].is_switch() && m.action.is_switch() {
                        0.45
                    } else {
                        0.0
                    };
                metrics[i].score = m.mean + 0.08 * m.win_rate
                    - 0.50 * m.downside
                    - 0.80 * m.loss_rate
                    - 0.015 * (m.win_turns + switch_turn_pen);
            }
            let leg_win = metrics[legacy_idx].win_rate;
            let leg_wt = metrics[legacy_idx].win_turns;
            let safe_winners: Vec<usize> = top_win
                .into_iter()
                .filter(|&i| {
                    metrics[i].win_rate + 0.005 >= leg_win
                        && metrics[i].loss_rate <= min_loss + 0.003
                        && metrics[i].downside <= min_down + 0.006
                        && metrics[i].trap_risk <= min_trap + 0.020
                })
                .collect();
            if let Some(&best_idx) = safe_winners.iter().max_by(|&&a, &&b| {
                metrics[a]
                    .score
                    .total_cmp(&metrics[b].score)
                    .then_with(|| b.cmp(&a))
            }) {
                let min_wt_gain = if !acts[legacy_idx].is_switch() && acts[best_idx].is_switch() {
                    0.80
                } else {
                    0.45
                };
                let chosen_idx = if metrics[best_idx].score > metrics[legacy_idx].score + 0.003
                    && metrics[best_idx].win_turns + min_wt_gain <= leg_wt
                {
                    best_idx
                } else {
                    legacy_idx
                };
                return Some(EndgameDecisionInfo {
                    regime: EndgameRegime::FastWin,
                    mu_star,
                    legacy_idx,
                    chosen_idx,
                    actions: metrics,
                });
            }
        }

        // ---- Regime 2: Almost Winning (`SafeWin`)
        if mu_star >= 0.75 && mu_legacy >= 0.72 {
            let turn_w = if mu_star >= 0.90 { 0.004 } else { 0.0 };
            for i in 0..k {
                let m = &metrics[i];
                metrics[i].score = m.mean + 0.18 * m.win_rate
                    - 1.15 * m.loss_rate
                    - 0.30 * m.trap_risk
                    - turn_w * m.win_turns;
            }
            let min_safe_v = (n_max / 4).clamp(16, 160).min(n_max);
            let leg = &metrics[legacy_idx];
            let leg_score = leg.score;
            let leg_loss = leg.loss_rate;
            let leg_win = leg.win_rate;
            let leg_trap = leg.trap_risk;
            let candidates: Vec<usize> = (0..k)
                .filter(|&i| {
                    if i == legacy_idx {
                        return true;
                    }
                    let slack = (1.25 * se_vs_legacy(i)).clamp(0.0020, 0.008);
                    total_visits[i] >= min_safe_v
                        && metrics[i].mean + slack >= mu_legacy
                        && metrics[i].win_rate + 0.015 >= leg_win
                        && metrics[i].loss_rate <= leg_loss
                        && (metrics[i].loss_rate + 0.004 <= leg_loss
                            || (metrics[i].trap_risk + 0.035 <= leg_trap
                                && metrics[i].win_rate >= leg_win + 0.005)
                            || (metrics[i].win_rate >= leg_win + 0.020
                                && metrics[i].mean >= mu_legacy))
                })
                .collect();
            if let Some(&best_idx) = candidates.iter().max_by(|&&a, &&b| {
                metrics[a]
                    .score
                    .total_cmp(&metrics[b].score)
                    .then_with(|| b.cmp(&a))
            }) {
                let chosen_idx = if metrics[best_idx].score > leg_score + 0.004 {
                    best_idx
                } else {
                    legacy_idx
                };
                return Some(EndgameDecisionInfo {
                    regime: EndgameRegime::SafeWin,
                    mu_star,
                    legacy_idx,
                    chosen_idx,
                    actions: metrics,
                });
            }
        }

        // ---- Regime 3: Losing (`ComebackLoss`)
        let is_comeback_regime =
            mu_star <= 0.08 || (mu_star <= 0.12 && max_win_rate <= 0.015 && min_loss_rate >= 0.85);
        if is_comeback_regime {
            let all_guaranteed_loss =
                (0..k).all(|i| self.win_n[i] == 0 && self.loss_n[i] == total_visits[i]);
            let alpha = ((0.10 - mu_star.min(0.10)) / 0.10).clamp(0.25, 1.00);
            let desp_scale = if all_guaranteed_loss { 1.0 } else { 0.0 };
            for i in 0..k {
                let m = &metrics[i];
                let m2 = if m.visits > 0 {
                    (m.downside - 1.0 + 2.0 * m.mean).max(0.0)
                } else {
                    0.0
                };
                let upside = m2.sqrt();
                let survive_norm = (m.survive_turns / 10.0).min(1.5);
                metrics[i].score = m.mean
                    + alpha
                        * (0.22 * m.mistake_ev + 0.20 * upside + 0.25 * m.win_rate
                            - 0.20 * m.loss_rate
                            + 0.030 * survive_norm
                            + 0.025 * desp_scale * m.desperation);
            }
            let min_loss_v = (n_max / 6).clamp(10, 128).min(n_max);
            let leg_win = metrics[legacy_idx].win_rate;
            let leg_loss = metrics[legacy_idx].loss_rate;
            let leg_mev = metrics[legacy_idx].mistake_ev;
            let leg_surv = metrics[legacy_idx].survive_turns;
            let candidates: Vec<usize> = (0..k)
                .filter(|&i| {
                    if i == legacy_idx {
                        return true;
                    }
                    let slack = (1.25 * se_vs_legacy(i)).clamp(0.0015, 0.005);
                    let leg_win_n = self.win_n[legacy_idx];
                    let i_win_n = self.win_n[i];
                    let i_loss_n = self.loss_n[i];
                    let never_lose_all_wins =
                        leg_win_n == 0 || (i_win_n > 0 && i_loss_n < total_visits[i]);
                    let se_win = ((leg_win * (1.0 - leg_win))
                        / (total_visits[legacy_idx].max(1) as f64))
                        .sqrt();
                    let no_terminal_regression = never_lose_all_wins
                        && metrics[i].win_rate + se_win >= leg_win
                        && metrics[i].loss_rate <= leg_loss + 0.0015;
                    let has_gain = if !all_guaranteed_loss {
                        metrics[i].mistake_ev >= leg_mev + 0.075
                            || (metrics[i].win_rate >= leg_win + 0.003
                                && metrics[i].mean + 0.0002 >= mu_legacy
                                && metrics[i].mistake_ev + 0.020 >= leg_mev)
                            || (metrics[i].loss_rate + 0.005 <= leg_loss
                                && metrics[i].survive_turns >= leg_surv + 1.0)
                    } else {
                        metrics[i].mistake_ev >= leg_mev + 0.040
                            || metrics[i].survive_turns >= leg_surv + 1.0
                            || (metrics[i].mistake_ev + 0.005 >= leg_mev
                                && metrics[i].desperation >= metrics[legacy_idx].desperation + 0.15)
                    };
                    total_visits[i] >= min_loss_v
                        && metrics[i].mean + slack >= mu_legacy
                        && no_terminal_regression
                        && has_gain
                })
                .collect();
            if let Some(&best_idx) = candidates.iter().max_by(|&&a, &&b| {
                metrics[a]
                    .score
                    .total_cmp(&metrics[b].score)
                    .then_with(|| b.cmp(&a))
            }) {
                let chosen_idx = if metrics[best_idx].score > metrics[legacy_idx].score + 0.001 {
                    best_idx
                } else {
                    legacy_idx
                };
                return Some(EndgameDecisionInfo {
                    regime: EndgameRegime::ComebackLoss,
                    mu_star,
                    legacy_idx,
                    chosen_idx,
                    actions: metrics,
                });
            }
        }

        Some(EndgameDecisionInfo {
            regime: EndgameRegime::Normal,
            mu_star,
            legacy_idx,
            chosen_idx: legacy_idx,
            actions: metrics,
        })
    }
}

/// Compute `(worst_drop_trap_risk, mistake_ev)` across opponent replies `(count, sum_reward)`.
pub fn reply_risk_and_mistake_ev(
    n_i: u32,
    mean_i: f64,
    cells: impl Iterator<Item = (u32, f64)>,
) -> (f64, f64) {
    let min_cell_n = (n_i / 25).clamp(5, 32);
    let mut worst_drop = 0.0_f64;
    let mut smoothed_replies: Vec<(u32, f64)> = Vec::new();
    for (cn, cw) in cells {
        if cn == 0 {
            continue;
        }
        if cn >= min_cell_n {
            let shrunk_low = (cw + 4.0 * mean_i) / (cn as f64 + 4.0);
            worst_drop = worst_drop.max((mean_i - shrunk_low).max(0.0));
        }
        let shrunk_up = (cw + 2.5 * mean_i) / (cn as f64 + 2.5);
        smoothed_replies.push((cn, shrunk_up));
    }
    let mistake_ev = if smoothed_replies.len() >= 2 {
        let min_idx = smoothed_replies
            .iter()
            .enumerate()
            .filter(|(_, (cn, _))| *cn >= 3)
            .min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
            .or_else(|| {
                smoothed_replies
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
            })
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let mut sum_v = 0.0;
        let mut sum_w = 0.0;
        let mut max_v = mean_i;
        for (idx, &(cn, val)) in smoothed_replies.iter().enumerate() {
            if idx == min_idx {
                continue;
            }
            let w = (cn as f64).clamp(1.0, 25.0).powf(0.25);
            sum_v += w * val;
            sum_w += w;
            if val > max_v {
                max_v = val;
            }
        }
        if sum_w > 0.0 {
            0.70 * (sum_v / sum_w) + 0.30 * max_v
        } else {
            mean_i
        }
    } else {
        mean_i
    };
    (worst_drop, mistake_ev)
}

/// Static desperation tie-breaker in `[0, 1]` used when a losing root is flat zero.
pub fn tactical_desperation_bonus(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    own_side: usize,
    act: Action,
) -> f64 {
    let own = own_side & 1;
    let opp = own ^ 1;
    let a_own = st.active_idx(own);
    let a_opp = st.active_idx(opp);
    let me = st.mons[own][a_own];
    let foe = st.mons[opp][a_opp];
    if !me.is_alive() || !foe.is_alive() {
        return 0.0;
    }
    if act.is_switch() {
        let target = act.switch_target();
        if target >= 3 {
            return 0.0;
        }
        let sub = st.mons[own][target];
        if !sub.is_alive() {
            return 0.0;
        }
        let sub_spec = info.mon(own, target);
        let mhp = sub_spec.max_hp().max(1);
        let spikes_dmg = if st.has_spikes(own) && !sub_spec.has_type(TYPE_FLYING) {
            (mhp / 8).max(1)
        } else {
            0
        };
        if sub.hp() <= spikes_dmg {
            return 0.0;
        }
        let hp_frac = ((sub.hp() - spikes_dmg) as f64 / mhp as f64).clamp(0.0, 1.0);
        return (0.10 + 0.15 * hp_frac).clamp(0.0, 0.25);
    }
    if act.0 >= 4 {
        return 0.0;
    }
    let mslot = act.0 as usize;
    let me_spec = info.mon(own, a_own);
    let mid = me_spec.moves[mslot];
    if mid == MOVE_NONE {
        return 0.0;
    }
    let md = MOVE_TABLE[mid as usize];
    if me.status() == Status::Slp {
        return if matches!(md.effect, MoveEffect::SleepTalk | MoveEffect::Snore) {
            0.90
        } else {
            0.10
        };
    }
    let _ = phys_lut;
    let mut bonus = 0.0_f64;
    if me.status() == Status::Frz && (md.flags & MF_DEFROST) != 0 {
        bonus += 0.70;
    }
    let dmg = move_eff_exp_exact(st, info, own, a_own, opp, a_opp, mslot, None).clamp(0.0, 1.5);
    bonus += 0.45 * dmg.min(1.0);
    if md.priority > 0 && dmg > 0.0 {
        bonus += 0.25;
    }
    if matches!(md.effect, MoveEffect::Protect | MoveEffect::Endure) {
        bonus += 0.20;
    }
    if matches!(
        md.effect,
        MoveEffect::StatusMove
            | MoveEffect::LeechSeed
            | MoveEffect::ConfusionMove
            | MoveEffect::Swagger
            | MoveEffect::Encore
            | MoveEffect::Attract
            | MoveEffect::PerishSong
            | MoveEffect::DestinyBond
    ) && st.sub_hp[opp] == 0
    {
        bonus += 0.25;
    }
    if matches!(
        md.effect,
        MoveEffect::BoostSelf | MoveEffect::Curse | MoveEffect::BellyDrum
    ) {
        bonus += 0.20;
    }
    if md.sec_kind != SecKind::None && dmg > 0.0 {
        bonus += 0.10;
    }
    bonus.clamp(0.0, 1.0)
}
