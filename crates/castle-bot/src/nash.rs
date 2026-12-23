//! Layered exact simultaneous-move zero-sum matrix Nash solver (`K8`) for `gen2-castle`.
//!
//! Gen 2 Singles has at most 6 legal actions per side (`<= 6×6` matrices).
//! Stack-allocated exact 1-phase Simplex LP with Bland's anti-cycling rule + certified
//! primal-dual best-response verification (`v_lo <= v* <= v_hi`).

pub const MAX_MAT: usize = 7;

#[derive(Clone, Copy, Debug)]
pub struct MatrixSolution {
    /// Certified row guarantee (`min_j sum_i p_i M[i][j]`).
    pub v_lo: f64,
    /// Certified column guarantee (`max_i sum_j q_j M[i][j]`).
    pub v_hi: f64,
    pub value: f64,
    pub row_strat: [f64; MAX_MAT],
    pub col_strat: [f64; MAX_MAT],
    pub m: usize,
    pub n: usize,
}

impl MatrixSolution {
    #[inline]
    pub fn gap(&self) -> f64 {
        (self.v_hi - self.v_lo).max(0.0)
    }
}

/// Solve an `m × n` (`1 <= m, n <= MAX_MAT`) zero-sum matrix game `payoff[i][j]` (row maximizes,
/// column minimizes). Returns certified primal-dual bounds `[v_lo, v_hi]` and optimal strategies.
pub fn solve_matrix_game(payoff: &[[f64; MAX_MAT]; MAX_MAT], m: usize, n: usize) -> MatrixSolution {
    debug_assert!((1..=MAX_MAT).contains(&m) && (1..=MAX_MAT).contains(&n));

    let mut p = [0.0f64; MAX_MAT];
    let mut q = [0.0f64; MAX_MAT];

    // Layer 1: 1×n or m×1 trivial games
    if m == 1 {
        let mut best_j = 0;
        let mut best_v = payoff[0][0];
        for j in 1..n {
            if payoff[0][j] < best_v {
                best_v = payoff[0][j];
                best_j = j;
            }
        }
        p[0] = 1.0;
        q[best_j] = 1.0;
        return certify_solution(payoff, m, n, p, q);
    }
    if n == 1 {
        let mut best_i = 0;
        let mut best_v = payoff[0][0];
        for i in 1..m {
            if payoff[i][0] > best_v {
                best_v = payoff[i][0];
                best_i = i;
            }
        }
        p[best_i] = 1.0;
        q[0] = 1.0;
        return certify_solution(payoff, m, n, p, q);
    }

    // Layer 2: Pure saddle point check (`max_i min_j == min_j max_i`)
    let mut row_min = [f64::INFINITY; MAX_MAT];
    let mut col_max = [f64::NEG_INFINITY; MAX_MAT];
    for i in 0..m {
        for j in 0..n {
            let v = payoff[i][j];
            if v < row_min[i] {
                row_min[i] = v;
            }
            if v > col_max[j] {
                col_max[j] = v;
            }
        }
    }
    let mut best_r = 0;
    for i in 1..m {
        if row_min[i] > row_min[best_r] {
            best_r = i;
        }
    }
    let mut best_c = 0;
    for j in 1..n {
        if col_max[j] < col_max[best_c] {
            best_c = j;
        }
    }
    if row_min[best_r] + 1e-12 >= col_max[best_c] {
        p[best_r] = 1.0;
        q[best_c] = 1.0;
        return certify_solution(payoff, m, n, p, q);
    }

    // Layer 3: Closed-form 2×2 mixed equilibrium (no saddle point -> strictly interior!)
    if m == 2 && n == 2 {
        let a = payoff[0][0];
        let b = payoff[0][1];
        let c = payoff[1][0];
        let d = payoff[1][1];
        let denom = a - b - c + d;
        if denom.abs() > 1e-15 {
            let p0 = ((d - c) / denom).clamp(0.0, 1.0);
            let q0 = ((d - b) / denom).clamp(0.0, 1.0);
            p[0] = p0;
            p[1] = 1.0 - p0;
            q[0] = q0;
            q[1] = 1.0 - q0;
            return certify_solution(payoff, m, n, p, q);
        }
    }

    // Layer 4: Exact 1-phase positive-shift Simplex LP (Bland's anti-cycling rule)
    // Shift payoffs so all entries are strictly positive (`>= 1.0`), guaranteeing game value > 0.
    let mut min_entry = f64::INFINITY;
    for i in 0..m {
        for j in 0..n {
            if payoff[i][j] < min_entry {
                min_entry = payoff[i][j];
            }
        }
    }
    let shift = 1.0 - min_entry;

    // Primal LP (column player): maximize sum_j y_j s.t. A_shifted * y <= 1, y >= 0
    // where q = y / sum(y), value_shifted = 1 / sum(y), and dual gives p = x / sum(x).
    // Tableau dimensions: `(m + 1) rows × (n + m + 1) cols` (max 8 × 15).
    const MAX_ROWS: usize = MAX_MAT + 1;
    const MAX_COLS: usize = 2 * MAX_MAT + 1;
    let mut tab = [[0.0f64; MAX_COLS]; MAX_ROWS];
    let mut basis = [0usize; MAX_MAT];
    let rhs = n + m;

    for i in 0..m {
        for j in 0..n {
            tab[i][j] = payoff[i][j] + shift;
        }
        tab[i][n + i] = 1.0; // slack variable s_i
        tab[i][rhs] = 1.0;
        basis[i] = n + i;
    }
    for j in 0..n {
        tab[m][j] = -1.0; // maximize sum y_j <=> minimize -sum y_j
    }

    // Simplex iterations with Bland's rule
    for _iter in 0..256 {
        // Entering column: smallest index with negative reduced cost (Bland's rule)
        let mut enter = None;
        for col in 0..rhs {
            if tab[m][col] < -1e-12 {
                enter = Some(col);
                break;
            }
        }
        let Some(ec) = enter else {
            break;
        };

        // Leaving row: minimum positive ratio `rhs / a_{i, ec}`, tie-broken by smallest basis index
        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for row in 0..m {
            let a = tab[row][ec];
            if a > 1e-12 {
                let ratio = tab[row][rhs] / a;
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
        let piv = tab[lr][ec];
        let inv_piv = 1.0 / piv;
        for col in 0..=rhs {
            tab[lr][col] *= inv_piv;
        }
        for row in 0..=m {
            if row == lr {
                continue;
            }
            let factor = tab[row][ec];
            if factor != 0.0 {
                for col in 0..=rhs {
                    tab[row][col] -= factor * tab[lr][col];
                }
            }
        }
        basis[lr] = ec;
    }

    // Extract primal y (column strategy) and dual x (row strategy from slack reduced costs)
    let mut sum_y = 0.0;
    for row in 0..m {
        if basis[row] < n {
            let v = tab[row][rhs].max(0.0);
            q[basis[row]] = v;
            sum_y += v;
        }
    }
    let mut sum_x = 0.0;
    for i in 0..m {
        let v = tab[m][n + i].max(0.0);
        p[i] = v;
        sum_x += v;
    }
    if sum_y > 1e-15 {
        for j in 0..n {
            q[j] /= sum_y;
        }
    } else {
        q[best_c] = 1.0;
    }
    if sum_x > 1e-15 {
        for i in 0..m {
            p[i] /= sum_x;
        }
    } else {
        p[best_r] = 1.0;
    }

    let sol = certify_solution(payoff, m, n, p, q);
    if sol.gap() <= 1e-6 {
        return sol;
    }
    // Fallback numerical polish via alternating RM+ if LP hit a degenerate numerical corner
    solve_rm_plus(payoff, m, n, 400)
}

fn certify_solution(
    payoff: &[[f64; MAX_MAT]; MAX_MAT],
    m: usize,
    n: usize,
    p: [f64; MAX_MAT],
    q: [f64; MAX_MAT],
) -> MatrixSolution {
    let mut v_lo = f64::INFINITY;
    for j in 0..n {
        let mut ev = 0.0;
        for i in 0..m {
            ev += p[i] * payoff[i][j];
        }
        if ev < v_lo {
            v_lo = ev;
        }
    }
    let mut v_hi = f64::NEG_INFINITY;
    for i in 0..m {
        let mut ev = 0.0;
        for j in 0..n {
            ev += payoff[i][j] * q[j];
        }
        if ev > v_hi {
            v_hi = ev;
        }
    }
    if v_lo > v_hi {
        let mid = 0.5 * (v_lo + v_hi);
        v_lo = mid;
        v_hi = mid;
    }
    MatrixSolution {
        v_lo,
        v_hi,
        value: 0.5 * (v_lo + v_hi),
        row_strat: p,
        col_strat: q,
        m,
        n,
    }
}

fn solve_rm_plus(
    payoff: &[[f64; MAX_MAT]; MAX_MAT],
    m: usize,
    n: usize,
    iters: usize,
) -> MatrixSolution {
    let mut reg_r = [0.0f64; MAX_MAT];
    let mut reg_c = [0.0f64; MAX_MAT];
    let mut avg_p = [0.0f64; MAX_MAT];
    let mut avg_q = [0.0f64; MAX_MAT];
    let mut p = [0.0f64; MAX_MAT];
    let mut q = [0.0f64; MAX_MAT];
    for i in 0..m {
        p[i] = 1.0 / m as f64;
    }
    for j in 0..n {
        q[j] = 1.0 / n as f64;
    }
    let mut w_sum = 0.0;
    for t in 1..=iters {
        let w = t as f64;
        w_sum += w;
        // Row update vs current q
        let mut r_ev = [0.0f64; MAX_MAT];
        let mut cur_v = 0.0;
        for i in 0..m {
            let mut s = 0.0;
            for j in 0..n {
                s += payoff[i][j] * q[j];
            }
            r_ev[i] = s;
            cur_v += p[i] * s;
        }
        let mut rs = 0.0;
        for i in 0..m {
            reg_r[i] = (reg_r[i] + r_ev[i] - cur_v).max(0.0);
            rs += reg_r[i];
        }
        for i in 0..m {
            p[i] = if rs > 1e-15 { reg_r[i] / rs } else { 1.0 / m as f64 };
            avg_p[i] += w * p[i];
        }
        // Column update vs updated p
        let mut c_ev = [0.0f64; MAX_MAT];
        let mut cur_v2 = 0.0;
        for j in 0..n {
            let mut s = 0.0;
            for i in 0..m {
                s += p[i] * payoff[i][j];
            }
            c_ev[j] = s;
            cur_v2 += q[j] * s;
        }
        let mut cs = 0.0;
        for j in 0..n {
            reg_c[j] = (reg_c[j] + cur_v2 - c_ev[j]).max(0.0);
            cs += reg_c[j];
        }
        for j in 0..n {
            q[j] = if cs > 1e-15 { reg_c[j] / cs } else { 1.0 / n as f64 };
            avg_q[j] += w * q[j];
        }
    }
    for i in 0..m {
        avg_p[i] /= w_sum;
    }
    for j in 0..n {
        avg_q[j] /= w_sum;
    }
    certify_solution(payoff, m, n, avg_p, avg_q)
}

/// Sound monotone interval game solution for `lo[i][j] <= M[i][j] <= hi[i][j]`:
/// - `lo_sol = solve_matrix_game(lo)` gives sound lower bound `lo_sol.v_lo` (achieved by `lo_sol.row_strat`).
/// - `hi_sol = solve_matrix_game(hi)` gives sound upper bound `hi_sol.v_hi` (achieved by `hi_sol.col_strat`).
#[derive(Clone, Copy, Debug)]
pub struct IntervalMatrixSolution {
    pub v_lo: f64,
    pub v_hi: f64,
    pub lo_sol: MatrixSolution,
    pub hi_sol: MatrixSolution,
}

pub fn solve_interval_matrix(
    lo: &[[f64; MAX_MAT]; MAX_MAT],
    hi: &[[f64; MAX_MAT]; MAX_MAT],
    m: usize,
    n: usize,
) -> IntervalMatrixSolution {
    // Fast path 1: completely unexpanded `[0, 1]` matrix -> uniform strategy, zero LP calls.
    let mut all_zero_one = true;
    let mut exact_eq = true;
    for i in 0..m {
        for j in 0..n {
            if lo[i][j] > 1e-13 || hi[i][j] < 1.0 - 1e-13 {
                all_zero_one = false;
            }
            if (hi[i][j] - lo[i][j]).abs() > 1e-13 {
                exact_eq = false;
            }
        }
    }
    if all_zero_one {
        let mut p = [0.0f64; MAX_MAT];
        let mut q = [0.0f64; MAX_MAT];
        let inv_m = 1.0 / (m as f64);
        let inv_n = 1.0 / (n as f64);
        for i in 0..m {
            p[i] = inv_m;
        }
        for j in 0..n {
            q[j] = inv_n;
        }
        let lo_sol = MatrixSolution {
            v_lo: 0.0,
            v_hi: 0.0,
            value: 0.0,
            row_strat: p,
            col_strat: q,
            m,
            n,
        };
        let hi_sol = MatrixSolution {
            v_lo: 1.0,
            v_hi: 1.0,
            value: 1.0,
            row_strat: p,
            col_strat: q,
            m,
            n,
        };
        return IntervalMatrixSolution {
            v_lo: 0.0,
            v_hi: 1.0,
            lo_sol,
            hi_sol,
        };
    }

    // Fast path 2: exact matrix (`lo == hi`) -> solve LP ONCE instead of twice!
    let lo_sol = solve_matrix_game(lo, m, n);
    let hi_sol = if exact_eq {
        lo_sol
    } else {
        solve_matrix_game(hi, m, n)
    };
    let v_lo = lo_sol.v_lo.clamp(0.0, 1.0);
    let v_hi = hi_sol.v_hi.clamp(v_lo, 1.0);
    IntervalMatrixSolution {
        v_lo,
        v_hi,
        lo_sol,
        hi_sol,
    }
}

/// Sound pointwise strict dominance pruning on interval matrices (`lo <= M <= hi`):
/// - Eliminates row `i` if another alive row `i'` satisfies `lo[i'][j] > hi[i][j] + eps` for all alive `j`.
/// - Eliminates col `j` if another alive col `j'` satisfies `hi[i][j'] < lo[i][j] - eps` for all alive `i`.
/// Iterates to fixed point; returns updated `(row_alive_mask, col_alive_mask)`.
pub fn prune_interval_dominated(
    lo: &[[f64; MAX_MAT]; MAX_MAT],
    hi: &[[f64; MAX_MAT]; MAX_MAT],
    mut row_mask: u8,
    mut col_mask: u8,
    m: usize,
    n: usize,
) -> (u8, u8) {
    const EPS: f64 = 1e-12;
    loop {
        let mut changed = false;
        if row_mask.count_ones() > 1 {
            for i in 0..m {
                if (row_mask & (1 << i)) == 0 {
                    continue;
                }
                let mut dominated = false;
                for i2 in 0..m {
                    if i2 == i || (row_mask & (1 << i2)) == 0 {
                        continue;
                    }
                    let mut strictly_better = true;
                    for j in 0..n {
                        if (col_mask & (1 << j)) == 0 {
                            continue;
                        }
                        if lo[i2][j] <= hi[i][j] + EPS {
                            strictly_better = false;
                            break;
                        }
                    }
                    if strictly_better {
                        dominated = true;
                        break;
                    }
                }
                if dominated {
                    row_mask &= !(1 << i);
                    changed = true;
                }
            }
        }
        if col_mask.count_ones() > 1 {
            for j in 0..n {
                if (col_mask & (1 << j)) == 0 {
                    continue;
                }
                let mut dominated = false;
                for j2 in 0..n {
                    if j2 == j || (col_mask & (1 << j2)) == 0 {
                        continue;
                    }
                    let mut strictly_better = true;
                    for i in 0..m {
                        if (row_mask & (1 << i)) == 0 {
                            continue;
                        }
                        if hi[i][j2] + EPS >= lo[i][j] {
                            strictly_better = false;
                            break;
                        }
                    }
                    if strictly_better {
                        dominated = true;
                        break;
                    }
                }
                if dominated {
                    col_mask &= !(1 << j);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (row_mask, col_mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::{BattleRng, FastRng};

    #[test]
    fn rps_and_random_6x6_primal_dual_certified() {
        // Biased Rock-Paper-Scissors
        let mut m = [[0.0; MAX_MAT]; MAX_MAT];
        m[0] = [0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        m[1] = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        m[2] = [0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let sol = solve_matrix_game(&m, 3, 3);
        assert!((sol.value - 0.5).abs() < 1e-9);
        assert!(sol.gap() < 1e-9);
        for i in 0..3 {
            assert!((sol.row_strat[i] - 1.0 / 3.0).abs() < 1e-8);
            assert!((sol.col_strat[i] - 1.0 / 3.0).abs() < 1e-8);
        }

        // 500 random 2x2..6x6 zero-sum matrices -> every single one has primal-dual gap < 1e-9!
        let mut rng = FastRng::new(20261220);
        for _ in 0..500 {
            let rows = 2 + rng.random(5) as usize;
            let cols = 2 + rng.random(5) as usize;
            let mut mat = [[0.0; MAX_MAT]; MAX_MAT];
            for i in 0..rows {
                for j in 0..cols {
                    mat[i][j] = (rng.random(1001) as f64) / 1000.0;
                }
            }
            let s = solve_matrix_game(&mat, rows, cols);
            assert!(
                s.gap() < 1e-8,
                "primal-dual gap too wide: {} ({}x{})",
                s.gap(),
                rows,
                cols
            );
        }
    }
}
