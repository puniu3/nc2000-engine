//! Exact Harsanyi Bayesian Zero-Sum Simultaneous-Move LP Solver (`S2b`: `ARCHITECTURE.md §1–2`).
//!
//! Solves the one-sided imperfect-information simultaneous-move zero-sum game where the acting
//! player (`row`, `<= 7` actions) commits to ONE shared mixed strategy `p` across `K <= 16`
//! hidden worlds `{(w_k, M_k)}` while the informed opponent (`col`) responds independently with
//! `q_k` in each world `k`:
//!
//!   max_{p in Delta(m)} sum_{k=0..K-1} w_k * min_{j < n_k} sum_{i < m} p_i * M_k[i][j]
//!
//! Uses a Phase-1-free positive-shift Simplex LP (`(m + K)` rows × `(1 + sum n_k + m + K + 1)`
//! cols) with Bland's anti-cycling rule + exact primal-dual `[v_lo, v_hi]` certification,
//! delegating `K == 1` directly to `nash::solve_matrix_game`.

use crate::nash::{solve_matrix_game, MAX_MAT};

/// Maximum worlds supported in a single Bayesian InfoSet LP.
pub const MAX_BAYES_WORLDS: usize = 32;

/// One world's payoff slice inside a Bayesian InfoSet game.
#[derive(Clone, Copy, Debug)]
pub struct WorldPayoff {
    /// Positive world probability weight (sum across active worlds == 1.0 after normalization).
    pub weight: f64,
    /// Number of legal opponent actions in this world (`1 <= n <= MAX_MAT`).
    pub n: usize,
    /// Payoff matrix `payoff[own_i][opp_j]` from the acting (maximizing) player's POV.
    pub payoff: [[f64; MAX_MAT]; MAX_MAT],
}

/// Certified primal-dual solution of a Harsanyi Bayesian simultaneous-move zero-sum game.
#[derive(Clone, Debug)]
pub struct BayesianSolution {
    /// Certified expected value floor of `row_strat` (`sum_k w_k * world_vals[k]`).
    pub v_lo: f64,
    /// Certified expected value ceiling of `col_strats` (`max_i sum_k w_k * (M_k q_k)_i`).
    pub v_hi: f64,
    /// Midpoint equilibrium value `0.5 * (v_lo + v_hi)`.
    pub value: f64,
    /// Shared mixed strategy `p*` for the uninformed acting player (`sum == 1.0`).
    pub row_strat: [f64; MAX_MAT],
    /// Expected payoff of each pure own action `i` against the opponent's equilibrium
    /// strategies `{q_k*}`: `sum_k w_k * (M_k q_k*)_i`.
    pub row_ev: [f64; MAX_MAT],
    /// Weighted security value of each pure own action `i`: `sum_k w_k * min_j M_k[i][j]`.
    pub row_security: [f64; MAX_MAT],
    /// Per-world equilibrium opponent strategies `q_k*` (`len == K`).
    pub col_strats: Vec<[f64; MAX_MAT]>,
    /// Per-world true continuation values `V_k = min_j sum_i p*_i M_k[i][j]` under shared `p*`.
    pub world_vals: Vec<f64>,
    pub m: usize,
}

impl BayesianSolution {
    #[inline]
    pub fn gap(&self) -> f64 {
        (self.v_hi - self.v_lo).max(0.0)
    }
}

/// Normalize nonnegative particle masses without losing their ratios when
/// the sum of individually finite weights overflows.
pub(crate) fn normalize_weights(weights: &mut [f64]) {
    let mut sum: f64 = weights.iter().sum();
    if sum.is_infinite() {
        let peak = weights.iter().copied().fold(0.0, f64::max);
        for w in weights.iter_mut() {
            *w = if peak.is_finite() {
                *w / peak
            } else {
                f64::from(w.is_infinite())
            };
        }
        sum = weights.iter().sum();
    }
    if sum > 0.0 {
        for w in weights {
            *w /= sum;
        }
    } else {
        weights.fill(1.0 / weights.len() as f64);
    }
}

/// Solve an exact one-sided Bayesian simultaneous-move game with `m` shared own actions
/// (`1 <= m <= MAX_MAT`) across `worlds` (`1 <= K <= MAX_BAYES_WORLDS`).
pub fn solve_bayesian_game(worlds: &[WorldPayoff], m: usize) -> BayesianSolution {
    assert!(!worlds.is_empty() && worlds.len() <= MAX_BAYES_WORLDS);
    assert!((1..=MAX_MAT).contains(&m));
    let k_cnt = worlds.len();

    // Normalize world weights cleanly
    let mut ws = [0.0f64; MAX_BAYES_WORLDS];
    for (k, wp) in worlds.iter().enumerate() {
        assert!((1..=MAX_MAT).contains(&wp.n));
        ws[k] = wp.weight.max(0.0);
    }
    normalize_weights(&mut ws[..k_cnt]);

    // Fast path 1: `K == 1` delegates directly to stack-allocated `nash::solve_matrix_game`
    if k_cnt == 1 {
        let sol = solve_matrix_game(&worlds[0].payoff, m, worlds[0].n);
        return certify_bayesian(worlds, &ws[..1], m, sol.row_strat, vec![sol.col_strat]);
    }

    // Fast path 2: `m == 1` (single legal own action -> pure optimal response per world)
    if m == 1 {
        let mut p = [0.0f64; MAX_MAT];
        p[0] = 1.0;
        let mut qs = vec![[0.0f64; MAX_MAT]; k_cnt];
        for k in 0..k_cnt {
            let mut best_j = 0usize;
            let mut best_v = worlds[k].payoff[0][0];
            for j in 1..worlds[k].n {
                if worlds[k].payoff[0][j] < best_v {
                    best_v = worlds[k].payoff[0][j];
                    best_j = j;
                }
            }
            qs[k][best_j] = 1.0;
        }
        return certify_bayesian(worlds, &ws[..k_cnt], m, p, qs);
    }

    // Fast path 3: Pure saddle point check (`max_i sum_k w_k min_j M_k[i][j]` vs pure column best-responses)
    let mut best_r = 0usize;
    let mut best_r_sec = f64::NEG_INFINITY;
    for i in 0..m {
        let mut sec = 0.0f64;
        for k in 0..k_cnt {
            let mut rmin = f64::INFINITY;
            for j in 0..worlds[k].n {
                rmin = rmin.min(worlds[k].payoff[i][j]);
            }
            sec += ws[k] * rmin;
        }
        if sec > best_r_sec {
            best_r_sec = sec;
            best_r = i;
        }
    }
    let mut pure_qs = vec![[0.0f64; MAX_MAT]; k_cnt];
    for k in 0..k_cnt {
        let mut bj = 0usize;
        let mut bv = worlds[k].payoff[best_r][0];
        for j in 1..worlds[k].n {
            if worlds[k].payoff[best_r][j] < bv {
                bv = worlds[k].payoff[best_r][j];
                bj = j;
            }
        }
        pure_qs[k][bj] = 1.0;
    }
    let mut pure_p = [0.0f64; MAX_MAT];
    pure_p[best_r] = 1.0;
    let pure_sol = certify_bayesian(worlds, &ws[..k_cnt], m, pure_p, pure_qs);
    if pure_sol.gap() <= 1e-12 {
        return pure_sol;
    }

    let pure_qs = pure_sol.col_strats;

    // Layer 4: Exact Phase-1-free positive-shift Harsanyi Simplex LP (Bland's anti-cycling rule)
    //
    // Active worlds with `ws[k] > 0` only (0-weight worlds do not constrain the LP):
    let active_worlds: Vec<usize> = (0..k_cnt).filter(|&k| ws[k] > 1e-15).collect();
    let ka = active_worlds.len();
    if ka == 1 {
        let k0 = active_worlds[0];
        let sol = solve_matrix_game(&worlds[k0].payoff, m, worlds[k0].n);
        let mut qs = pure_qs;
        qs[k0] = sol.col_strat;
        return certify_bayesian(worlds, &ws[..k_cnt], m, sol.row_strat, qs);
    }

    let mut min_entry = f64::INFINITY;
    let mut col_offsets = [0usize; MAX_BAYES_WORLDS + 1];
    col_offsets[0] = 1; // col 0 is `z`
    for (idx, &k) in active_worlds.iter().enumerate() {
        let wp = &worlds[k];
        for i in 0..m {
            for j in 0..wp.n {
                if wp.payoff[i][j] < min_entry {
                    min_entry = wp.payoff[i][j];
                }
            }
        }
        col_offsets[idx + 1] = col_offsets[idx] + wp.n;
    }
    let shift = 1.0 - min_entry;

    let n_y = col_offsets[ka] - 1;
    let n_rows = m + ka;
    let slack_s_off = 1 + n_y; // m slacks `s_0..s_{m-1}`
    let slack_t_off = slack_s_off + m; // ka slacks `t_0..t_{ka-1}`
    let rhs = slack_t_off + ka;
    let stride = rhs + 1;

    // Flat contiguous tableau `(n_rows + 1) × (rhs + 1)`
    let mut tab = vec![0.0f64; (n_rows + 1) * stride];
    let mut basis = vec![0usize; n_rows];

    // Rows `0..m`: sum_{k, j} (M_k[i][j] + shift) * y_{k, j} + s_i = 1.0
    for i in 0..m {
        let row_off = i * stride;
        for (idx, &k) in active_worlds.iter().enumerate() {
            let wp = &worlds[k];
            let c0 = col_offsets[idx];
            for j in 0..wp.n {
                tab[row_off + c0 + j] = wp.payoff[i][j] + shift;
            }
        }
        tab[row_off + slack_s_off + i] = 1.0;
        tab[row_off + rhs] = 1.0;
        basis[i] = slack_s_off + i;
    }

    // Rows `m..m+ka`: w_k * z - sum_j y_{k, j} + t_k = 0.0
    for (idx, &k) in active_worlds.iter().enumerate() {
        let row = m + idx;
        let row_off = row * stride;
        tab[row_off] = ws[k]; // col 0 is `z`
        let c0 = col_offsets[idx];
        for j in 0..worlds[k].n {
            tab[row_off + c0 + j] = -1.0;
        }
        tab[row_off + slack_t_off + idx] = 1.0;
        tab[row_off + rhs] = 0.0;
        basis[row] = slack_t_off + idx;
    }

    // Objective row (`n_rows`): maximize `z` <=> minimize `-z`
    let obj_off = n_rows * stride;
    tab[obj_off] = -1.0;

    // Simplex iterations with Bland's anti-cycling rule
    let max_iters = (n_rows + n_y) * 16 + 128;
    for _iter in 0..max_iters {
        // Entering column: smallest column index with reduced cost < -1e-12
        let mut enter = None;
        for col in 0..rhs {
            if tab[obj_off + col] < -1e-12 {
                enter = Some(col);
                break;
            }
        }
        let Some(ec) = enter else {
            break;
        };

        // Leaving row: minimum ratio `rhs / a_{r, ec}` over `a_{r, ec} > 1e-12` (Bland's tie-break)
        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for row in 0..n_rows {
            let a = tab[row * stride + ec];
            if a > 1e-12 {
                let ratio = tab[row * stride + rhs].max(0.0) / a;
                let better = match leave {
                    None => true,
                    Some(prev) => {
                        ratio < best_ratio - 1e-13
                            || ((ratio - best_ratio).abs() <= 1e-13 && basis[row] < basis[prev])
                    }
                };
                if better {
                    best_ratio = ratio;
                    leave = Some(row);
                }
            }
        }
        let Some(lr) = leave else {
            break;
        };

        // Pivot on `(lr, ec)`
        let lr_off = lr * stride;
        let inv_piv = 1.0 / tab[lr_off + ec];
        for col in 0..=rhs {
            tab[lr_off + col] *= inv_piv;
        }
        for row in 0..=n_rows {
            if row == lr {
                continue;
            }
            let r_off = row * stride;
            let factor = tab[r_off + ec];
            if factor != 0.0 {
                for col in 0..=rhs {
                    tab[r_off + col] -= factor * tab[lr_off + col];
                }
            }
        }
        basis[lr] = ec;
    }

    // Extract dual `p` from slack `s_i` reduced costs
    let mut p = [0.0f64; MAX_MAT];
    let mut sum_x = 0.0f64;
    for i in 0..m {
        let v = tab[obj_off + slack_s_off + i].max(0.0);
        p[i] = v;
        sum_x += v;
    }
    if sum_x > 1e-15 {
        for i in 0..m {
            p[i] /= sum_x;
        }
    } else {
        p[best_r] = 1.0;
    }

    // Extract primal `y_{k, j}` and normalize per-world `q_k`
    let mut qs = pure_qs;
    for (idx, &k) in active_worlds.iter().enumerate() {
        let c0 = col_offsets[idx];
        let c1 = col_offsets[idx + 1];
        let mut qk = [0.0f64; MAX_MAT];
        let mut q_sum = 0.0f64;
        for row in 0..n_rows {
            let bc = basis[row];
            if bc >= c0 && bc < c1 {
                let v = tab[row * stride + rhs].max(0.0);
                qk[bc - c0] = v;
                q_sum += v;
            }
        }
        if q_sum > 1e-15 {
            for j in 0..worlds[k].n {
                qk[j] /= q_sum;
            }
            qs[k] = qk;
        }
    }

    let sol = certify_bayesian(worlds, &ws[..k_cnt], m, p, qs);
    if sol.gap() <= 1e-6 {
        return sol;
    }

    // Degenerate numerical fallback: linear-weighted alternating Bayesian RM+
    let rm_sol = solve_bayesian_rm_plus(worlds, &ws[..k_cnt], m, 800);
    if rm_sol.gap() < sol.gap() {
        rm_sol
    } else {
        sol
    }
}

fn certify_bayesian(
    worlds: &[WorldPayoff],
    ws: &[f64],
    m: usize,
    p: [f64; MAX_MAT],
    col_strats: Vec<[f64; MAX_MAT]>,
) -> BayesianSolution {
    let k_cnt = worlds.len();
    let mut world_vals = vec![0.0f64; k_cnt];
    let mut v_lo = 0.0f64;
    for k in 0..k_cnt {
        let wp = &worlds[k];
        let mut min_j = f64::INFINITY;
        for j in 0..wp.n {
            let mut ev = 0.0;
            for i in 0..m {
                ev += p[i] * wp.payoff[i][j];
            }
            if ev < min_j {
                min_j = ev;
            }
        }
        world_vals[k] = min_j;
        v_lo += ws[k] * min_j;
    }

    let mut v_hi = f64::NEG_INFINITY;
    let mut row_ev = [0.0f64; MAX_MAT];
    let mut row_security = [0.0f64; MAX_MAT];
    for i in 0..m {
        let mut ev_i = 0.0;
        let mut sec_i = 0.0;
        for k in 0..k_cnt {
            let wp = &worlds[k];
            let mut wk_ev = 0.0;
            let mut wk_min = f64::INFINITY;
            for j in 0..wp.n {
                wk_ev += wp.payoff[i][j] * col_strats[k][j];
                if wp.payoff[i][j] < wk_min {
                    wk_min = wp.payoff[i][j];
                }
            }
            ev_i += ws[k] * wk_ev;
            sec_i += ws[k] * wk_min;
        }
        row_ev[i] = ev_i;
        row_security[i] = sec_i;
        if ev_i > v_hi {
            v_hi = ev_i;
        }
    }

    if v_lo > v_hi {
        let mid = 0.5 * (v_lo + v_hi);
        v_lo = mid;
        v_hi = mid;
    }

    BayesianSolution {
        v_lo,
        v_hi,
        value: 0.5 * (v_lo + v_hi),
        row_strat: p,
        row_ev,
        row_security,
        col_strats,
        world_vals,
        m,
    }
}

fn solve_bayesian_rm_plus(
    worlds: &[WorldPayoff],
    ws: &[f64],
    m: usize,
    iters: usize,
) -> BayesianSolution {
    let k_cnt = worlds.len();
    let mut reg_r = [0.0f64; MAX_MAT];
    let mut avg_p = [0.0f64; MAX_MAT];
    let mut p = [0.0f64; MAX_MAT];
    for i in 0..m {
        p[i] = 1.0 / (m as f64);
    }
    let mut reg_c = vec![[0.0f64; MAX_MAT]; k_cnt];
    let mut avg_q = vec![[0.0f64; MAX_MAT]; k_cnt];
    let mut q = vec![[0.0f64; MAX_MAT]; k_cnt];
    for k in 0..k_cnt {
        for j in 0..worlds[k].n {
            q[k][j] = 1.0 / (worlds[k].n as f64);
        }
    }

    let mut w_tot = 0.0f64;
    for t in 1..=iters {
        let wt = t as f64;
        w_tot += wt;

        // Row regret vs current `{q_k}`
        let mut r_ev = [0.0f64; MAX_MAT];
        let mut cur_v = 0.0;
        for i in 0..m {
            let mut s = 0.0;
            for k in 0..k_cnt {
                let mut e = 0.0;
                for j in 0..worlds[k].n {
                    e += worlds[k].payoff[i][j] * q[k][j];
                }
                s += ws[k] * e;
            }
            r_ev[i] = s;
            cur_v += p[i] * s;
        }
        let mut rs = 0.0;
        for i in 0..m {
            reg_r[i] = (reg_r[i] + (r_ev[i] - cur_v)).max(0.0);
            rs += reg_r[i];
        }
        for i in 0..m {
            p[i] = if rs > 1e-15 {
                reg_r[i] / rs
            } else {
                1.0 / (m as f64)
            };
            avg_p[i] += wt * p[i];
        }

        // Per-world column regret vs updated `p`
        for k in 0..k_cnt {
            let n = worlds[k].n;
            let mut c_ev = [0.0f64; MAX_MAT];
            let mut cur_vk = 0.0;
            for j in 0..n {
                let mut e = 0.0;
                for i in 0..m {
                    e += p[i] * worlds[k].payoff[i][j];
                }
                c_ev[j] = e;
                cur_vk += q[k][j] * e;
            }
            let mut cs = 0.0;
            for j in 0..n {
                reg_c[k][j] = (reg_c[k][j] + (cur_vk - c_ev[j])).max(0.0);
                cs += reg_c[k][j];
            }
            for j in 0..n {
                q[k][j] = if cs > 1e-15 {
                    reg_c[k][j] / cs
                } else {
                    1.0 / (n as f64)
                };
                avg_q[k][j] += wt * q[k][j];
            }
        }
    }

    for i in 0..m {
        avg_p[i] /= w_tot;
    }
    for k in 0..k_cnt {
        for j in 0..worlds[k].n {
            avg_q[k][j] /= w_tot;
        }
    }
    certify_bayesian(worlds, ws, m, avg_p, avg_q)
}
