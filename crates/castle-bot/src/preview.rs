//! 2-Stage `<= 60×60` Team Preview Solver (`S6`: `ARCHITECTURE.md §1.5 & §5`, `DEFAULTS.md K6/K7`).
//!
//! Solves Gen 2 Gym Leader's Castle 3-of-6 Team Preview (`Lv.50–55`, `sum <= 155`):
//! 1. **Stage-1 `PreviewLut6x6` (`0-ULP` slicing)**: builds 4 `3×3` `VnetWorldLut` blocks per
//!    opponent 6-mon belief world (`~32 µs/world`), slices any `(own3, opp3)` into an exact
//!    `0-ULP` `VnetWorldLut` (`~80 ns`), evaluates the full `<= 60×60` Turn-1 `V_net` matrix
//!    (`~3 ms/world`), and solves the exact zero-sum LP.
//! 2. **Stage-2 Coupled Double Oracle (`DO`)**: refines a shortlisted submatrix (`top_rows × top_cols`,
//!    preserving at least one config per legal lead) with live `IS-DUCT`, runs DO guard rounds to
//!    verify top unscreened refutations, and re-solves the final equilibrium LP.
//! 3. **Consistent Battle Belief Handoff (`opp_ev60: [f64; 60]`)**: exports the opponent's exact
//!    game-theoretic equilibrium expected value `1.0 - E_{i ~ own_strat}[M[i][j]]` indexed as
//!    `sub_idx * 3 + lead_pos` directly into [`crate::belief::compute_pick_posterior`] so battle
//!    search downweights game-theoretically dominated opponent benches without any habit-reading.

#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use gen2_castle_engine::dex_data::ITEM_NONE;
use gen2_castle_engine::state::NEUTRAL_BOOSTS_TC;
use gen2_castle_engine::{init_battle, BattleRng, BattleState, BattleStatic, FastRng, MonStatic};
use serde::{Deserialize, Serialize};

use crate::belief::{compute_opponent_belief, BeliefEvalConfig, BeliefPool};
use crate::belief_dag::LeafKind;
use crate::cf_v8::CfV8WorldLut;
use crate::is_duct::{search_open_is_duct_with_luts, IsDuctConfig};
use crate::leaf_net::{
    eval_vnet_static_with_weights_lut_phys, eval_vnet_with_weights_lut, get_global_vnet_alt_arc,
    get_global_vnet_arc, VnetWeights, VnetWorldLut,
};
use crate::observer::{Observer, SUBSETS_6_3};
use crate::physics::{
    antisym_sigmoid, clean_lead_combat_terms, eval_s0, PhysicsWorldLut,
};
use crate::threads;

/// Maximum number of ordered `(lead, bench2)` 3-of-6 preview configs (`20 subsets × 3 leads`).
pub const MAX_PREVIEW_CONFIGS: usize = 60;

/// One ordered 3-of-6 preview pick (`cfg_idx = sub_idx * 3 + lead_pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewPick {
    /// Canonical index in `0..60` matching `belief::compute_pick_posterior` (`sub_idx * 3 + lead_pos`).
    pub cfg_idx: usize,
    /// Unordered 3-of-6 subset index in `0..20` (`SUBSETS_6_3[sub_idx]`).
    pub sub_idx: usize,
    /// Lead position within `SUBSETS_6_3[sub_idx]` (`0..3`).
    pub lead_pos: usize,
    /// Ordered roster slot indices `[lead, bench0, bench1]` (`bench0 < bench1`).
    pub picked: [usize; 3],
}

impl PreviewPick {
    /// Build canonical `PreviewPick` for `(sub_idx, lead_pos)`.
    #[inline]
    pub const fn from_sub_lead(sub_idx: usize, lead_pos: usize) -> Self {
        let sub = SUBSETS_6_3[sub_idx];
        let lead = sub[lead_pos] as usize;
        let (b0, b1) = match lead_pos {
            0 => (sub[1] as usize, sub[2] as usize),
            1 => (sub[0] as usize, sub[2] as usize),
            _ => (sub[0] as usize, sub[1] as usize),
        };
        Self {
            cfg_idx: sub_idx * 3 + lead_pos,
            sub_idx,
            lead_pos,
            picked: [lead, b0, b1],
        }
    }

    /// Format as Showdown team preview choice (`"team <1-based lead><b0><b1>"`, e.g. `"team 316"`).
    pub fn format_ps_choice(&self) -> String {
        format!(
            "team {}{}{}",
            self.picked[0] + 1,
            self.picked[1] + 1,
            self.picked[2] + 1
        )
    }
}

/// Enumerate all legal ordered `(lead, bench2)` 3-of-6 picks obeying Castle `Lv sum <= 155`.
pub fn legal_preview_configs(roster: &[MonStatic; 6]) -> Vec<PreviewPick> {
    let mut out = Vec::with_capacity(MAX_PREVIEW_CONFIGS);
    for sub_idx in 0..20 {
        let sub = SUBSETS_6_3[sub_idx];
        let lv_sum: u16 = roster[sub[0] as usize].level() as u16
            + roster[sub[1] as usize].level() as u16
            + roster[sub[2] as usize].level() as u16;
        if lv_sum > 155 {
            continue;
        }
        for lead_pos in 0..3 {
            out.push(PreviewPick::from_sub_lead(sub_idx, lead_pos));
        }
    }
    if out.is_empty() {
        // Fallback if malformed fixture exceeds Lv 155 on every subset
        for lead_pos in 0..3 {
            out.push(PreviewPick::from_sub_lead(0, lead_pos));
        }
    }
    out
}

/// Exact `0-ULP` `6×6` preview lookup table backed by 4 disjoint `3×3` `VnetWorldLut` blocks
/// plus precomputed 36-lead-pair Turn-0 combat terms (`(race, dps, eot)`) and `CfV8WorldLut` blocks.
pub struct PreviewLut6x6 {
    blocks: [[VnetWorldLut; 2]; 2],
    cf_blocks: Box<[[CfV8WorldLut; 2]; 2]>,
    /// Clean Turn-0 per-mon intrinsic scores (`phys_lut.full_mon_val_clean`) indexed by `[side][roster_slot]`.
    mon_val_clean: [[f64; 6]; 2],
    /// Clean Turn-0 `(race_margin, dps_diff, eot_diff)` for all `6 × 6` lead pairs (0-ULP exact!).
    lead_combat: [[(f64, f64, f64); 6]; 6],
    /// Optional `0-ULP` `6×6` clean Turn-0 edge/ally activation cache for `V10.5` (`self_only_mon`).
    v105_preview: Option<Box<crate::leaf_v10::V105PreviewCache>>,
}

impl PreviewLut6x6 {
    /// Build all `6 × 6` pairwise and per-mon tables from 4 `3×3` blocks.
    pub fn build(own: &[MonStatic; 6], opp: &[MonStatic; 6], weights: Option<&VnetWeights>) -> Self {
        let mk = |b0: usize, b1: usize| {
            let t0 = [own[b0 * 3], own[b0 * 3 + 1], own[b0 * 3 + 2]];
            let t1 = [opp[b1 * 3], opp[b1 * 3 + 1], opp[b1 * 3 + 2]];
            let info = BattleStatic::new(t0, t1);
            let vnet = if let Some(w) = weights {
                VnetWorldLut::new_with_weights(&info, w)
            } else {
                VnetWorldLut::new(&info)
            };
            let cf = CfV8WorldLut::new(&info);
            (vnet, cf)
        };
        let (v00, c00) = mk(0, 0);
        let (v01, c01) = mk(0, 1);
        let (v10, c10) = mk(1, 0);
        let (v11, c11) = mk(1, 1);
        let blocks = [[v00, v01], [v10, v11]];
        let cf_blocks = Box::new([[c00, c01], [c10, c11]]);

        let mut mon_val_clean = [[0.0f64; 6]; 2];
        for r in 0..6 {
            let b = r / 3;
            let s = r % 3;
            mon_val_clean[0][r] = blocks[b][0].phys_lut.full_mon_val_clean[0][s];
            mon_val_clean[1][r] = blocks[0][b].phys_lut.full_mon_val_clean[1][s];
        }

        let mut lead_combat = [[(0.0f64, 0.0f64, 0.0f64); 6]; 6];
        for b0 in 0..2 {
            let t0 = [own[b0 * 3], own[b0 * 3 + 1], own[b0 * 3 + 2]];
            for b1 in 0..2 {
                let t1 = [opp[b1 * 3], opp[b1 * 3 + 1], opp[b1 * 3 + 2]];
                let info = BattleStatic::new(t0, t1);
                let mut st = BattleState::new(&info);
                let phys_lut = &blocks[b0][b1].phys_lut;
                for s0 in 0..3 {
                    st.set_active_idx(0, s0);
                    for s1 in 0..3 {
                        st.set_active_idx(1, s1);
                        lead_combat[b0 * 3 + s0][b1 * 3 + s1] =
                            clean_lead_combat_terms(&st, &info, phys_lut);
                    }
                }
            }
        }

        let v105_preview = weights.and_then(|w| {
            w.v10
                .as_deref()
                .filter(|v10| v10.self_only_mon)
                .map(|v10| Box::new(crate::leaf_v10::V105PreviewCache::build(&blocks, v10)))
        });

        Self {
            blocks,
            cf_blocks,
            mon_val_clean,
            lead_combat,
            v105_preview,
        }
    }

    /// Compute exact `0-ULP` Turn-0 `(logit, race_margin, eot_diff)` for clean `3v3` picks `(p0, p1)`.
    #[inline(always)]
    pub(crate) fn clean_t0_phys_terms(&self, p0: [usize; 3], p1: [usize; 3]) -> (f64, f64, f64) {
        let a0 = self.mon_val_clean[0][p0[0]].max(0.25);
        let (b0_lo, b0_hi) = {
            let x = self.mon_val_clean[0][p0[1]];
            let y = self.mon_val_clean[0][p0[2]];
            if x <= y { (x, y) } else { (y, x) }
        };
        let s0 = 1.50 + a0 + (b0_lo + b0_hi);

        let a1 = self.mon_val_clean[1][p1[0]].max(0.25);
        let (b1_lo, b1_hi) = {
            let x = self.mon_val_clean[1][p1[1]];
            let y = self.mon_val_clean[1][p1[2]];
            if x <= y { (x, y) } else { (y, x) }
        };
        let s1 = 1.50 + a1 + (b1_lo + b1_hi);

        let (race, dps, eot) = self.lead_combat[p0[0]][p1[0]];
        let logit = 1.45 * (s0 - s1) + 0.55 * race + 0.15 * dps + 0.25 * eot;
        (logit, race, eot)
    }

    /// Allocate one reusable `VnetWorldLut` scratch buffer for zero-alloc Stage-1 slicing.
    #[inline]
    pub fn alloc_scratch_lut(&self) -> VnetWorldLut {
        self.blocks[0][0].clone()
    }

    /// Copy side-0 per-mon fields for `p0` once per row `i` in `Preview Stage 1` (zero alloc!).
    #[inline]
    pub fn slice_side0_into(&self, p0: [usize; 3], clean_only: bool, out: &mut VnetWorldLut) {
        let has_v10 = out.v10_lut.is_some();
        for sl in 0..3 {
            let r0 = p0[sl];
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            let src0 = &self.blocks[b0][0];
            copy_mon_vnet_fields(out, src0, 0, sl, s0, !has_v10);
            if !clean_only {
                copy_mon_phys_fields(&mut out.phys_lut, &src0.phys_lut, 0, sl, s0);
            }
            if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), src0.v10_lut.as_deref()) {
                if clean_only {
                    if self.v105_preview.is_none() {
                        crate::leaf_v10::copy_mon_v10_clean_fields(dv, sv, 0, sl, s0);
                    }
                } else {
                    crate::leaf_v10::copy_mon_v10_fields(dv, sv, 0, sl, s0);
                }
            }
        }
    }

    /// Zero-alloc minimal clean-Turn-0 copy for side 1 (`p1`) and `3×3` pairs (skips > 30 KB of dead arrays!).
    #[inline]
    pub fn slice_col1_and_pairs_clean_into(
        &self,
        p0: [usize; 3],
        p1: [usize; 3],
        out: &mut VnetWorldLut,
    ) {
        let has_v10 = out.v10_lut.is_some();
        let copy_v10 = self.v105_preview.is_none();
        for sl in 0..3 {
            let r1 = p1[sl];
            let b1 = r1 / 3;
            let s1 = r1 % 3;
            let src1 = &self.blocks[0][b1];
            copy_mon_vnet_fields(out, src1, 1, sl, s1, !has_v10);
            if copy_v10 {
                if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), src1.v10_lut.as_deref()) {
                    crate::leaf_v10::copy_mon_v10_clean_fields(dv, sv, 1, sl, s1);
                }
            }
        }
        for i in 0..3 {
            let r0 = p0[i];
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            for j in 0..3 {
                let r1 = p1[j];
                let b1 = r1 / 3;
                let s1 = r1 % 3;
                let blk = &self.blocks[b0][b1];

                out.full_dmg_norm[0][i][j] = blk.full_dmg_norm[0][s0][s1];
                out.full_dmg_norm[1][j][i] = blk.full_dmg_norm[1][s1][s0];
                out.full_dmg_boom[0][i][j] = blk.full_dmg_boom[0][s0][s1];
                out.full_dmg_boom[1][j][i] = blk.full_dmg_boom[1][s1][s0];
                out.full_wall_mat[0][i][j] = blk.full_wall_mat[0][s0][s1];
                out.full_wall_mat[1][j][i] = blk.full_wall_mat[1][s1][s0];
                out.full_beat_mat[0][i][j] = blk.full_beat_mat[0][s0][s1];
                out.full_beat_mat[1][j][i] = blk.full_beat_mat[1][s1][s0];
                if copy_v10 {
                    if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), blk.v10_lut.as_deref()) {
                        crate::leaf_v10::copy_pair_v10_clean_fields(dv, sv, i, j, s0, s1);
                    }
                }
            }
        }
    }

    /// Zero-alloc full copy into a reusable `VnetWorldLut` (used when Turn-0 triggers Berserk Gene).
    #[inline]
    pub fn slice_full_into(&self, p0: [usize; 3], p1: [usize; 3], out: &mut VnetWorldLut) {
        let has_v10 = out.v10_lut.is_some();
        for sl in 0..3 {
            let r0 = p0[sl];
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            let src0 = &self.blocks[b0][0];
            copy_mon_vnet_fields(out, src0, 0, sl, s0, !has_v10);
            copy_mon_phys_fields(&mut out.phys_lut, &src0.phys_lut, 0, sl, s0);
            if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), src0.v10_lut.as_deref()) {
                crate::leaf_v10::copy_mon_v10_fields(dv, sv, 0, sl, s0);
            }

            let r1 = p1[sl];
            let b1 = r1 / 3;
            let s1 = r1 % 3;
            let src1 = &self.blocks[0][b1];
            copy_mon_vnet_fields(out, src1, 1, sl, s1, !has_v10);
            copy_mon_phys_fields(&mut out.phys_lut, &src1.phys_lut, 1, sl, s1);
            if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), src1.v10_lut.as_deref()) {
                crate::leaf_v10::copy_mon_v10_fields(dv, sv, 1, sl, s1);
            }
        }

        for i in 0..3 {
            let r0 = p0[i];
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            for j in 0..3 {
                let r1 = p1[j];
                let b1 = r1 / 3;
                let s1 = r1 % 3;
                let blk = &self.blocks[b0][b1];

                out.base_dmg[0][i][j] = blk.base_dmg[0][s0][s1];
                out.base_dmg[1][j][i] = blk.base_dmg[1][s1][s0];
                out.full_dmg_norm[0][i][j] = blk.full_dmg_norm[0][s0][s1];
                out.full_dmg_norm[1][j][i] = blk.full_dmg_norm[1][s1][s0];
                out.full_dmg_boom[0][i][j] = blk.full_dmg_boom[0][s0][s1];
                out.full_dmg_boom[1][j][i] = blk.full_dmg_boom[1][s1][s0];
                out.full_wall_mat[0][i][j] = blk.full_wall_mat[0][s0][s1];
                out.full_wall_mat[1][j][i] = blk.full_wall_mat[1][s1][s0];
                out.full_beat_mat[0][i][j] = blk.full_beat_mat[0][s0][s1];
                out.full_beat_mat[1][j][i] = blk.full_beat_mat[1][s1][s0];
                out.struggle_dmg[0][i][j] = blk.struggle_dmg[0][s0][s1];
                out.struggle_dmg[1][j][i] = blk.struggle_dmg[1][s1][s0];

                out.phys_lut.bounds[0][i][j] = blk.phys_lut.bounds[0][s0][s1];
                out.phys_lut.bounds[1][j][i] = blk.phys_lut.bounds[1][s1][s0];
                out.phys_lut.move_entries[0][i][j] = blk.phys_lut.move_entries[0][s0][s1];
                out.phys_lut.move_entries[1][j][i] = blk.phys_lut.move_entries[1][s1][s0];
                out.phys_lut.full_active_clean[0][i][j] = blk.phys_lut.full_active_clean[0][s0][s1];
                out.phys_lut.full_active_clean[1][j][i] = blk.phys_lut.full_active_clean[1][s1][s0];
                out.phys_lut.struggle_bounds[0][i][j] = blk.phys_lut.struggle_bounds[0][s0][s1];
                out.phys_lut.struggle_bounds[1][j][i] = blk.phys_lut.struggle_bounds[1][s1][s0];
                if let (Some(dv), Some(sv)) = (out.v10_lut.as_deref_mut(), blk.v10_lut.as_deref()) {
                    crate::leaf_v10::copy_pair_v10_fields(dv, sv, i, j, s0, s1);
                }
            }
        }
    }

    /// Slice a `3v3` `(p0, p1)` sub-matchup into an exact `0-ULP` `VnetWorldLut`.
    pub fn slice(&self, p0: [usize; 3], p1: [usize; 3]) -> VnetWorldLut {
        let mut out = self.blocks[0][0].clone();
        self.slice_full_into(p0, p1, &mut out);
        out
    }

    /// Slice a `3v3` `(p0, p1)` sub-matchup into an exact `0-ULP` `CfV8WorldLut` (~40 ns, zero damage recalc).
    #[inline]
    pub fn slice_cf(&self, p0: [usize; 3], p1: [usize; 3]) -> CfV8WorldLut {
        let mut out = self.cf_blocks[0][0];
        for sl in 0..3 {
            let r0 = p0[sl];
            let mut m0 = self.cf_blocks[r0 / 3][0].mons[0][r0 % 3];
            m0.orig_item_src = if m0.orig_item_src != 0 {
                (sl + 1) as u8
            } else {
                0
            };
            out.mons[0][sl] = m0;

            let r1 = p1[sl];
            let mut m1 = self.cf_blocks[0][r1 / 3].mons[1][r1 % 3];
            m1.orig_item_src = if m1.orig_item_src != 0 {
                (3 + sl + 1) as u8
            } else {
                0
            };
            out.mons[1][sl] = m1;
        }
        for i in 0..3 {
            let r0 = p0[i];
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            for j in 0..3 {
                let r1 = p1[j];
                let b1 = r1 / 3;
                let s1 = r1 % 3;
                let blk = &self.cf_blocks[b0][b1];
                out.pairs[0][i][j] = blk.pairs[0][s0][s1];
                out.pairs[1][j][i] = blk.pairs[1][s1][s0];
            }
        }
        out
    }
}

#[inline]
fn copy_mon_vnet_fields(
    dst: &mut VnetWorldLut,
    src: &VnetWorldLut,
    side: usize,
    dsl: usize,
    ssl: usize,
    copy_v9_static: bool,
) {
    dst.is_boom_mask[side][dsl] = src.is_boom_mask[side][ssl];
    dst.has_super_fang[side][dsl] = src.has_super_fang[side][ssl];
    dst.has_phys_dmg[side][dsl] = src.has_phys_dmg[side][ssl];
    dst.has_spec_dmg[side][dsl] = src.has_spec_dmg[side][ssl];
    dst.orig_item[side][dsl] = src.orig_item[side][ssl];
    dst.orig_item_affects_att[side][dsl] = src.orig_item_affects_att[side][ssl];
    dst.orig_item_affects_def[side][dsl] = src.orig_item_affects_def[side][ssl];
    dst.orig_has_lefties[side][dsl] = src.orig_has_lefties[side][ssl];
    dst.orig_berry_heal[side][dsl] = src.orig_berry_heal[side][ssl];
    dst.orig_has_status_berry[side][dsl] = src.orig_has_status_berry[side][ssl];
    dst.orig_has_survive_item[side][dsl] = src.orig_has_survive_item[side][ssl];
    dst.max_hp_u16[side][dsl] = src.max_hp_u16[side][ssl];
    dst.max_hp_f[side][dsl] = src.max_hp_f[side][ssl];
    dst.max_hp_norm[side][dsl] = src.max_hp_norm[side][ssl];
    dst.level_norm[side][dsl] = src.level_norm[side][ssl];
    dst.base_spe_x3360[side][dsl] = src.base_spe_x3360[side][ssl];
    dst.grounded[side][dsl] = src.grounded[side][ssl];
    dst.move_present_mask[side][dsl] = src.move_present_mask[side][ssl];
    dst.move_max_pp_u8[side][dsl] = src.move_max_pp_u8[side][ssl];
    dst.move_max_pp_u32[side][dsl] = src.move_max_pp_u32[side][ssl];
    dst.move_max_pp[side][dsl] = src.move_max_pp[side][ssl];
    dst.move_cnt[side][dsl] = src.move_cnt[side][ssl];
    dst.heal_move_cnt[side][dsl] = src.heal_move_cnt[side][ssl];
    dst.pp_max_sum[side][dsl] = src.pp_max_sum[side][ssl];
    dst.full_rec_pp_sum[side][dsl] = src.full_rec_pp_sum[side][ssl];
    dst.full_pp_frac[side][dsl] = src.full_pp_frac[side][ssl];
    dst.full_heal_pp_frac[side][dsl] = src.full_heal_pp_frac[side][ssl];
    dst.m_half_or_w_heal[side][dsl] = src.m_half_or_w_heal[side][ssl];
    dst.m_recover[side][dsl] = src.m_recover[side][ssl];
    dst.m_rest[side][dsl] = src.m_rest[side][ssl];
    dst.m_heal_pp[side][dsl] = src.m_heal_pp[side][ssl];
    dst.m_sleep_talk[side][dsl] = src.m_sleep_talk[side][ssl];
    dst.m_heal_bell[side][dsl] = src.m_heal_bell[side][ssl];
    dst.m_setup[side][dsl] = src.m_setup[side][ssl];
    dst.m_disrupt[side][dsl] = src.m_disrupt[side][ssl];
    dst.m_priority[side][dsl] = src.m_priority[side][ssl];
    dst.m_slp_mv[side][dsl] = src.m_slp_mv[side][ssl];
    dst.m_para_mv[side][dsl] = src.m_para_mv[side][ssl];
    dst.m_phaze_haze[side][dsl] = src.m_phaze_haze[side][ssl];
    dst.m_trap[side][dsl] = src.m_trap[side][ssl];
    dst.m_counter[side][dsl] = src.m_counter[side][ssl];
    dst.m_baton_pass[side][dsl] = src.m_baton_pass[side][ssl];
    dst.m_spikes[side][dsl] = src.m_spikes[side][ssl];
    dst.m_rapid_spin[side][dsl] = src.m_rapid_spin[side][ssl];
    dst.m_dbond[side][dsl] = src.m_dbond[side][ssl];
    dst.static_stats[side][dsl] = src.static_stats[side][ssl];
    dst.orig_item_bucket[side][dsl] = src.orig_item_bucket[side][ssl];
    dst.full_fine_move_mask[side][dsl] = src.full_fine_move_mask[side][ssl];
    dst.full_tot_pp_norm[side][dsl] = src.full_tot_pp_norm[side][ssl];
    dst.full_min_nz_pp_norm[side][dsl] = src.full_min_nz_pp_norm[side][ssl];
    if copy_v9_static {
        dst.mon_static_acc[side][dsl] = src.mon_static_acc[side][ssl];
        dst.mon_static_acc_h[side][dsl] = src.mon_static_acc_h[side][ssl];
        dst.mon_static_acc_h16[side][dsl] = src.mon_static_acc_h16[side][ssl];
    }
}

#[inline]
fn copy_mon_phys_fields(
    dst: &mut PhysicsWorldLut,
    src: &PhysicsWorldLut,
    side: usize,
    dsl: usize,
    ssl: usize,
) {
    dst.orig_item[side][dsl] = src.orig_item[side][ssl];
    dst.orig_item_affects_att[side][dsl] = src.orig_item_affects_att[side][ssl];
    dst.orig_item_affects_def[side][dsl] = src.orig_item_affects_def[side][ssl];
    dst.has_weather_heal[side][dsl] = src.has_weather_heal[side][ssl];
    dst.has_phys_dmg[side][dsl] = src.has_phys_dmg[side][ssl];
    dst.has_spec_dmg[side][dsl] = src.has_spec_dmg[side][ssl];
    dst.max_hp_u16[side][dsl] = src.max_hp_u16[side][ssl];
    dst.max_hp_f[side][dsl] = src.max_hp_f[side][ssl];
    dst.grounded[side][dsl] = src.grounded[side][ssl];
    dst.move_present_mask[side][dsl] = src.move_present_mask[side][ssl];
    dst.m_sleep_talk[side][dsl] = src.m_sleep_talk[side][ssl];
    dst.m_heal[side][dsl] = src.m_heal[side][ssl];
    dst.full_mon_val_clean[side][dsl] = src.full_mon_val_clean[side][ssl];
    dst.full_mon_val_spikes[side][dsl] = src.full_mon_val_spikes[side][ssl];
}

// =========================================================================
// Dynamic `m × n` (`<= 60×60`) Exact Zero-Sum Matrix LP Solver
// =========================================================================

#[derive(Clone, Debug)]
pub struct LargeMatrixSolution {
    pub v_lo: f64,
    pub v_hi: f64,
    pub value: f64,
    pub row_strat: Vec<f64>,
    pub col_strat: Vec<f64>,
    /// Row player's expected payoff `sum_j q_j M[i][j]` for each row `i`.
    pub row_ev: Vec<f64>,
    /// Row player's worst-case security `min_j M[i][j]` for each row `i`.
    pub row_security: Vec<f64>,
    /// Column player's (opponent's) expected winrate `1.0 - sum_i p_i M[i][j]` for each col `j`.
    pub opp_ev: Vec<f64>,
}

fn certify_large(payoff: &[f64], m: usize, n: usize, mut p: Vec<f64>, mut q: Vec<f64>) -> LargeMatrixSolution {
    let ps: f64 = p.iter().map(|&x| x.max(0.0)).sum();
    if ps > 1e-15 {
        for x in &mut p {
            *x = x.max(0.0) / ps;
        }
    } else {
        p.fill(1.0 / m as f64);
    }
    let qs: f64 = q.iter().map(|&x| x.max(0.0)).sum();
    if qs > 1e-15 {
        for x in &mut q {
            *x = x.max(0.0) / qs;
        }
    } else {
        q.fill(1.0 / n as f64);
    }

    let mut v_lo = f64::INFINITY;
    let mut opp_ev = vec![0.0; n];
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..m {
            s += p[i] * payoff[i * n + j];
        }
        if s < v_lo {
            v_lo = s;
        }
        opp_ev[j] = (1.0 - s).clamp(0.0, 1.0);
    }
    let mut v_hi = f64::NEG_INFINITY;
    let mut row_ev = vec![0.0; m];
    let mut row_security = vec![f64::INFINITY; m];
    for i in 0..m {
        let mut s = 0.0;
        let mut rmin = f64::INFINITY;
        for j in 0..n {
            let v = payoff[i * n + j];
            s += q[j] * v;
            if v < rmin {
                rmin = v;
            }
        }
        row_ev[i] = s;
        row_security[i] = rmin;
        if s > v_hi {
            v_hi = s;
        }
    }
    let value = 0.5 * (v_lo + v_hi);
    LargeMatrixSolution {
        v_lo,
        v_hi,
        value,
        row_strat: p,
        col_strat: q,
        row_ev,
        row_security,
        opp_ev,
    }
}

/// Exact 1-phase Simplex LP (Bland's anti-cycling rule) with RM+ fallback for `m × n` games (`<= 60×60`).
pub fn solve_large_matrix_game(payoff: &[f64], m: usize, n: usize) -> LargeMatrixSolution {
    assert!(m >= 1 && n >= 1 && payoff.len() == m * n);
    let mut p = vec![0.0; m];
    let mut q = vec![0.0; n];

    if m == 1 {
        let mut best_j = 0;
        for j in 1..n {
            if payoff[j] < payoff[best_j] {
                best_j = j;
            }
        }
        p[0] = 1.0;
        q[best_j] = 1.0;
        return certify_large(payoff, m, n, p, q);
    }
    if n == 1 {
        let mut best_i = 0;
        for i in 1..m {
            if payoff[i] > payoff[best_i] {
                best_i = i;
            }
        }
        p[best_i] = 1.0;
        q[0] = 1.0;
        return certify_large(payoff, m, n, p, q);
    }

    // Fast pure saddle check
    let mut best_r = 0;
    let mut best_rmin = f64::NEG_INFINITY;
    for i in 0..m {
        let mut rmin = f64::INFINITY;
        for j in 0..n {
            let v = payoff[i * n + j];
            if v < rmin {
                rmin = v;
            }
        }
        if rmin > best_rmin {
            best_rmin = rmin;
            best_r = i;
        }
    }
    let mut best_c = 0;
    let mut best_cmax = f64::INFINITY;
    for j in 0..n {
        let mut cmax = f64::NEG_INFINITY;
        for i in 0..m {
            let v = payoff[i * n + j];
            if v > cmax {
                cmax = v;
            }
        }
        if cmax < best_cmax {
            best_cmax = cmax;
            best_c = j;
        }
    }
    if best_rmin + 1e-12 >= best_cmax {
        p[best_r] = 1.0;
        q[best_c] = 1.0;
        return certify_large(payoff, m, n, p, q);
    }

    // 1-phase positive-shift Simplex LP (`(m+1) × (n+m+1)` flat tableau)
    let min_entry = payoff.iter().copied().fold(f64::INFINITY, f64::min);
    let shift = 1.0 - min_entry;
    let cols = n + m + 1;
    let rhs = n + m;
    let mut tab = vec![0.0f64; (m + 1) * cols];
    let mut basis: Vec<usize> = (n..n + m).collect();
    for i in 0..m {
        let row_off = i * cols;
        for j in 0..n {
            tab[row_off + j] = payoff[i * n + j] + shift;
        }
        tab[row_off + n + i] = 1.0;
        tab[row_off + rhs] = 1.0;
    }
    let obj_off = m * cols;
    for j in 0..n {
        tab[obj_off + j] = -1.0;
    }

    let max_pivots = (m + n).saturating_mul(16).max(512);
    for _ in 0..max_pivots {
        let mut enter = None;
        for c in 0..rhs {
            if tab[obj_off + c] < -1e-11 {
                enter = Some(c);
                break;
            }
        }
        let Some(ec) = enter else {
            break;
        };
        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for r in 0..m {
            let a = tab[r * cols + ec];
            if a > 1e-12 {
                let ratio = tab[r * cols + rhs] / a;
                let better = match leave {
                    None => true,
                    Some(prev) => {
                        ratio < best_ratio - 1e-13
                            || ((ratio - best_ratio).abs() <= 1e-13 && basis[r] < basis[prev])
                    }
                };
                if better {
                    best_ratio = ratio;
                    leave = Some(r);
                }
            }
        }
        let Some(lr) = leave else {
            break;
        };
        let piv_off = lr * cols;
        let piv = tab[piv_off + ec];
        let inv_piv = 1.0 / piv;
        for c in 0..cols {
            tab[piv_off + c] *= inv_piv;
        }
        for r in 0..=m {
            if r == lr {
                continue;
            }
            let r_off = r * cols;
            let f = tab[r_off + ec];
            if f.abs() <= 1e-15 {
                continue;
            }
            for c in 0..cols {
                tab[r_off + c] -= f * tab[piv_off + c];
            }
            tab[r_off + ec] = 0.0;
        }
        basis[lr] = ec;
    }

    for r in 0..m {
        if basis[r] < n {
            q[basis[r]] = tab[r * cols + rhs].max(0.0);
        }
    }
    for i in 0..m {
        p[i] = tab[obj_off + n + i].max(0.0);
    }
    let sol = certify_large(payoff, m, n, p, q);
    if (sol.v_hi - sol.v_lo) <= 1e-5 {
        return sol;
    }

    // Fallback: alternating linear-weighted RM+ (guarantees convergence even on near-degenerate LPs)
    let mut reg_r = vec![0.0f64; m];
    let mut reg_c = vec![0.0f64; n];
    let mut sum_p = vec![0.0f64; m];
    let mut sum_q = vec![0.0f64; n];
    let mut cur_p = vec![1.0 / m as f64; m];
    let mut cur_q = vec![1.0 / n as f64; n];
    let mut util_r = vec![0.0f64; m];
    let mut util_c = vec![0.0f64; n];
    for t in 1..=2000usize {
        let w = t as f64;
        let mut ev = 0.0;
        for i in 0..m {
            let mut u = 0.0;
            for j in 0..n {
                u += payoff[i * n + j] * cur_q[j];
            }
            util_r[i] = u;
            ev += cur_p[i] * u;
        }
        let mut sp = 0.0;
        for i in 0..m {
            reg_r[i] = (reg_r[i] + util_r[i] - ev).max(0.0);
            sp += reg_r[i];
        }
        for i in 0..m {
            cur_p[i] = if sp > 1e-15 { reg_r[i] / sp } else { 1.0 / m as f64 };
            sum_p[i] += w * cur_p[i];
        }
        let mut ev_c = 0.0;
        for j in 0..n {
            let mut u = 0.0;
            for i in 0..m {
                u += payoff[i * n + j] * cur_p[i];
            }
            util_c[j] = u;
            ev_c += cur_q[j] * u;
        }
        let mut sq = 0.0;
        for j in 0..n {
            reg_c[j] = (reg_c[j] + ev_c - util_c[j]).max(0.0);
            sq += reg_c[j];
        }
        for j in 0..n {
            cur_q[j] = if sq > 1e-15 { reg_c[j] / sq } else { 1.0 / n as f64 };
            sum_q[j] += w * cur_q[j];
        }
    }
    let rm_sol = certify_large(payoff, m, n, sum_p, sum_q);
    if (rm_sol.v_hi - rm_sol.v_lo) < (sol.v_hi - sol.v_lo) {
        rm_sol
    } else {
        sol
    }
}

// =========================================================================
// Opponent 6-Mon Preview Belief Worlds (Turn 0, Zero Hidden-Info Leakage)
// =========================================================================

/// Build `<= k_worlds` complete 6-mon opponent roster particles `(roster6, weight)` at Team Preview
/// strictly from `&Observer` + `&BeliefPool` + `own_roster`.
/// Build opponent 6-mon rosters for Team Preview with optional rematch two-hypothesis mixture.
pub fn build_preview_opp_rosters_with_rematch(
    obs: &Observer,
    rematch: Option<(&Observer, f64)>,
    pool: &BeliefPool,
    own_roster: &[MonStatic; 6],
    k_worlds: usize,
    belief_cfg: &BeliefEvalConfig,
) -> Vec<([MonStatic; 6], f64)> {
    let k_max = k_worlds.max(1);
    let Some((prev_obs, same_prob)) = rematch else {
        return build_preview_opp_rosters(obs, pool, own_roster, k_max, belief_cfg);
    };
    if !same_prob.is_finite() || same_prob <= 0.0 {
        return build_preview_opp_rosters(obs, pool, own_roster, k_max, belief_cfg);
    }
    let Some(merged) = obs.try_merge_rematch(prev_obs) else {
        return build_preview_opp_rosters(obs, pool, own_roster, k_max, belief_cfg);
    };
    let p_same = same_prob.clamp(0.0, 1.0);
    let rem_ws = build_preview_opp_rosters(&merged, pool, own_roster, k_max, belief_cfg);
    let base_ws = build_preview_opp_rosters(obs, pool, own_roster, k_max, belief_cfg);
    let mut combined: Vec<([MonStatic; 6], f64)> = Vec::new();
    for (r, w) in rem_ws {
        let sw = w * p_same;
        if let Some(existing) = combined.iter_mut().find(|(er, _)| er == &r) {
            existing.1 += sw;
        } else {
            combined.push((r, sw));
        }
    }
    for (r, w) in base_ws {
        let bw = w * (1.0 - p_same);
        if let Some(existing) = combined.iter_mut().find(|(er, _)| er == &r) {
            existing.1 += bw;
        } else {
            combined.push((r, bw));
        }
    }
    combined.sort_by(|a, b| b.1.total_cmp(&a.1));
    combined.truncate(k_max);
    let sum: f64 = combined.iter().map(|x| x.1).sum();
    if sum > 0.0 {
        for x in &mut combined {
            x.1 /= sum;
        }
    }
    combined
}

/// Build up to `k_worlds` opponent 6-mon belief rosters for Team Preview.
pub fn build_preview_opp_rosters(
    obs: &Observer,
    pool: &BeliefPool,
    own_roster: &[MonStatic; 6],
    k_worlds: usize,
    belief_cfg: &BeliefEvalConfig,
) -> Vec<([MonStatic; 6], f64)> {
    let k_max = k_worlds.max(1);
    let opp = obs.opp();
    if opp.roster.len() < 6 {
        return Vec::new();
    }

    // 1. Check matching Tier-1 complete 6-mon shells first (preserves joint item/move correlation!)
    let mut shell_worlds: Vec<([MonStatic; 6], f64)> = Vec::new();
    for team in &pool.tier1_teams {
        let mut perm = [0usize; 6];
        let mut used = [false; 6];
        let mut matched = true;
        for (o_i, o_mon) in opp.roster.iter().take(6).enumerate() {
            let mut found = None;
            for (t_i, t_mon) in team.sets.iter().enumerate() {
                if !used[t_i]
                    && t_mon.species == o_mon.species
                    && t_mon.level() == o_mon.level
                    && (o_mon.gender == 0 || t_mon.gender() == o_mon.gender)
                    && (o_mon.has_item == (t_mon.item != ITEM_NONE))
                {
                    found = Some(t_i);
                    break;
                }
            }
            if let Some(ti) = found {
                perm[o_i] = ti;
                used[ti] = true;
            } else {
                matched = false;
                break;
            }
        }
        if matched {
            let aligned = [
                team.sets[perm[0]],
                team.sets[perm[1]],
                team.sets[perm[2]],
                team.sets[perm[3]],
                team.sets[perm[4]],
                team.sets[perm[5]],
            ];
            shell_worlds.push((aligned, team.weight.max(1e-6)));
        }
    }

    // 2. Also synthesize marginal per-slot MAP & diverse rosters from `compute_opponent_belief`
    //    (used exclusively when off-pool, or as hedged OOD tail when in-pool!)
    let bel = compute_opponent_belief(obs, pool, own_roster, None, belief_cfg);
    if bel.slot_cands.len() < 6 || bel.slot_cands.iter().any(|c| c.is_empty()) {
        return shell_worlds;
    }

    let make_marginal = |rank_shift: usize| -> ([MonStatic; 6], f64) {
        let mut r = [bel.slot_cands[0][0].spec; 6];
        let mut used_items = Vec::with_capacity(6);
        let mut w_prod = 1.0f64;
        for sl in 0..6 {
            let cands = &bel.slot_cands[sl];
            let start = rank_shift % cands.len();
            let mut chosen = &cands[start];
            // Prefer Item-Clause-consistent realization across the 6-mon roster when possible
            for off in 0..cands.len() {
                let c = &cands[(start + off) % cands.len()];
                if c.spec.item == ITEM_NONE || !used_items.contains(&c.spec.item) {
                    chosen = c;
                    break;
                }
            }
            if chosen.spec.item != ITEM_NONE {
                used_items.push(chosen.spec.item);
            }
            r[sl] = chosen.spec;
            w_prod *= chosen.weight.max(1e-4);
        }
        (r, w_prod)
    };

    let mut out: Vec<([MonStatic; 6], f64)> = Vec::new();
    if !shell_worlds.is_empty() {
        shell_worlds.sort_by(|a, b| b.1.total_cmp(&a.1));
        let take_s = shell_worlds.len().min(k_max);
        let s_sum: f64 = shell_worlds[..take_s].iter().map(|x| x.1).sum();
        let shell_share = if k_max >= 2 {
            belief_cfg.tier1_shell_share.clamp(0.5, 0.90)
        } else {
            1.0
        };
        for (r, w) in shell_worlds.into_iter().take(take_s) {
            out.push((r, shell_share * (w / s_sum.max(1e-15))));
        }
        if out.len() < k_max {
            let rem = k_max - out.len();
            let mut marg = Vec::with_capacity(rem);
            for idx in 0..rem {
                let (r, w) = make_marginal(idx);
                if !out.iter().any(|(er, _)| er == &r) && !marg.iter().any(|(er, _)| er == &r) {
                    marg.push((r, w));
                }
            }
            let m_sum: f64 = marg.iter().map(|x| x.1).sum();
            let m_share = 1.0 - shell_share;
            for (r, w) in marg {
                out.push((r, m_share * (w / m_sum.max(1e-15))));
            }
        }
    } else {
        for idx in 0..k_max {
            let (r, w) = make_marginal(idx);
            if !out.iter().any(|(er, _)| er == &r) {
                out.push((r, w));
            }
        }
    }

    let tot: f64 = out.iter().map(|x| x.1).sum();
    if tot > 0.0 {
        for (_, w) in &mut out {
            *w /= tot;
        }
    }
    out
}

// =========================================================================
// 2-Stage Team Preview Solver (`Stage-1 PreviewLut6x6 LP` + `Stage-2 DO`)
// =========================================================================

#[derive(Clone, Copy, Debug)]
pub struct PreviewConfig {
    /// Leaf evaluator used in Stage-1 and Stage-2.
    pub leaf_kind: LeafKind,
    /// Number of opponent 6-mon belief worlds evaluated in Preview (`1..=6`, default `4`).
    pub k_worlds: usize,
    /// Stage-2 `IS-DUCT` iterations per evaluated `(own_pick, opp_pick, world)` cell (`0` = Stage-1 only).
    pub stage2_iters: u32,
    /// Initial Stage-2 shortlist size per side (`<= 60`, always includes every legal lead's best pick).
    pub stage2_top_k: usize,
    /// Number of Stage-2 Double Oracle refutation guard rounds (`0..=2`).
    pub do_guard_rounds: usize,
    /// Minimum Nash gain over best pure security pick to sample a mixed preview strategy.
    pub mix_margin: f64,
    /// Minimum probability floor for a config to stay in the sampled preview support.
    pub mix_prob_floor: f64,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            leaf_kind: LeafKind::Vnet,
            k_worlds: 4,
            stage2_iters: 600,
            stage2_top_k: 12,
            do_guard_rounds: 1,
            mix_margin: 0.015,
            mix_prob_floor: 0.05,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreviewSolution {
    pub own_configs: Vec<PreviewPick>,
    pub opp_configs: Vec<PreviewPick>,
    pub own_strat: Vec<f64>,
    pub play_strat: Vec<f64>,
    pub opp_strat: Vec<f64>,
    pub chosen_pick: PreviewPick,
    pub value: f64,
    pub v_lo: f64,
    pub v_hi: f64,
    /// Opponent equilibrium expected winrate indexed by `cfg_idx = sub_idx * 3 + lead_pos` (`0..60`),
    /// ready to pass directly into [`crate::belief::compute_pick_posterior`]!
    pub opp_ev60: [f64; MAX_PREVIEW_CONFIGS],
    /// Total Stage-2 `IS-DUCT` simulations executed.
    pub stage2_sims: u64,
}

/// Evaluate one `(own_pick, opp_pick)` Turn-1 static leaf across one opponent world using a
/// reusable zero-alloc `lut_buf` (with side-0 already sliced for row `p0`!).
#[inline]
fn eval_stage1_cell_reuse(
    own_roster: &[MonStatic; 6],
    opp_roster: &[MonStatic; 6],
    p0: [usize; 3],
    p1: [usize; 3],
    plut: &PreviewLut6x6,
    lut_buf: &mut VnetWorldLut,
    side0_clean_only: bool,
    leaf_kind: LeafKind,
    vnet_w: Option<&VnetWeights>,
) -> f64 {
    let t0 = [own_roster[p0[0]], own_roster[p0[1]], own_roster[p0[2]]];
    let t1 = [opp_roster[p1[0]], opp_roster[p1[1]], opp_roster[p1[2]]];
    let info = BattleStatic::new(t0, t1);
    let mut rng = FastRng::new(0);
    let st = init_battle(&info, &mut rng);
    let clean_t0 = st.boosts_tc[0] == NEUTRAL_BOOSTS_TC
        && st.boosts_tc[1] == NEUTRAL_BOOSTS_TC
        && st.active_vol[0] == (4u32 << 13)
        && st.active_vol[1] == (4u32 << 13)
        && st.mon_item(&info, 0, 0) == t0[0].item
        && st.mon_item(&info, 1, 0) == t1[0].item;
    match leaf_kind {
        LeafKind::Vnet | LeafKind::VnetAlt | LeafKind::CfV8 => {
            if let Some(w) = vnet_w {
                if clean_t0 {
                    plut.slice_col1_and_pairs_clean_into(p0, p1, lut_buf);
                    let phys = plut.clean_t0_phys_terms(p0, p1);
                    if let (Some(v10), Some(pc)) = (w.v10.as_deref(), plut.v105_preview.as_deref()) {
                        if pc.weights_tag == v10.weights_tag {
                            return crate::leaf_v10::eval_v105_preview_clean(
                                &st, &info, v10, lut_buf, phys, pc, p0, p1,
                            );
                        }
                    }
                    eval_vnet_static_with_weights_lut_phys(
                        &st,
                        &info,
                        [0b111, 0b111],
                        w,
                        Some(lut_buf),
                        if w.use_a1_base { None } else { Some(phys) },
                    )
                } else {
                    plut.slice_full_into(p0, p1, lut_buf);
                    let v = eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], w, Some(lut_buf));
                    if side0_clean_only {
                        plut.slice_side0_into(p0, true, lut_buf);
                    }
                    v
                }
            } else if clean_t0 {
                let (logit, _, _) = plut.clean_t0_phys_terms(p0, p1);
                antisym_sigmoid(logit)
            } else {
                eval_s0(&st, &info)
            }
        }
        _ => {
            if clean_t0 {
                let (logit, _, _) = plut.clean_t0_phys_terms(p0, p1);
                antisym_sigmoid(logit)
            } else {
                eval_s0(&st, &info)
            }
        }
    }
}

/// Multi-world Bayesian Preview equilibrium solution (`max_p sum_w pi_w min_{q_w} p^T M_w q_w`).
struct BayesianPreviewSolution {
    v_lo: f64,
    v_hi: f64,
    value: f64,
    row_strat: Vec<f64>,
    col_strats: Vec<Vec<f64>>,
    col_strat_avg: Vec<f64>,
    row_ev: Vec<f64>,
    row_security: Vec<f64>,
    opp_ev: Vec<f64>,
    world_values: Vec<f64>,
}

/// Solve the exact Multi-World Bayesian Zero-Sum Preview game:
/// `max_{p in Delta(m)} sum_w pi_w min_{q_w in Delta(n)} p^T M_w q_w`.
/// Delegates to exact 1-phase Simplex LP when `W == 1` (`0-ULP` identical).
fn solve_bayesian_preview_rm(
    m: usize,
    n: usize,
    weights: &[f64],
    mats: &[Vec<f64>],
    sweeps: u32,
) -> BayesianPreviewSolution {
    let nw = mats.len();
    assert!(nw >= 1 && weights.len() == nw && m >= 1 && n >= 1);
    if nw == 1 {
        let s = solve_large_matrix_game(&mats[0], m, n);
        return BayesianPreviewSolution {
            v_lo: s.v_lo,
            v_hi: s.v_hi,
            value: s.value,
            row_strat: s.row_strat,
            col_strat_avg: s.col_strat.clone(),
            col_strats: vec![s.col_strat],
            row_ev: s.row_ev,
            row_security: s.row_security,
            opp_ev: s.opp_ev,
            world_values: vec![s.value],
        };
    }

    let inv_m = 1.0 / (m as f64);
    let inv_n = 1.0 / (n as f64);
    let mut r_own = vec![0.0f64; m];
    let mut avg_own = vec![0.0f64; m];
    let mut p_cur = vec![inv_m; m];

    let mut r_opp = vec![0.0f64; nw * n];
    let mut avg_opp = vec![0.0f64; nw * n];
    let mut q_cur = vec![inv_n; nw * n];

    let mut row_ev = vec![0.0f64; m];
    let mut col_ev = vec![0.0f64; n];
    let mut w_sum = 0.0f64;

    let steps = sweeps.max(1);
    for t in 1..=steps {
        let tw = f64::from(t);
        w_sum += tw;

        let mut rs = 0.0f64;
        for &x in &r_own {
            rs += x;
        }
        if rs > 1e-15 {
            let inv = 1.0 / rs;
            for i in 0..m {
                p_cur[i] = r_own[i] * inv;
            }
        } else {
            p_cur.fill(inv_m);
        }
        for i in 0..m {
            avg_own[i] += tw * p_cur[i];
        }

        for w in 0..nw {
            let mat = &mats[w];
            let off = w * n;
            col_ev.fill(0.0);
            for i in 0..m {
                let pi = p_cur[i];
                if pi > 0.0 {
                    let row = &mat[i * n..(i + 1) * n];
                    for j in 0..n {
                        col_ev[j] += pi * row[j];
                    }
                }
            }
            let q = &mut q_cur[off..off + n];
            let mut val_w = 0.0;
            for j in 0..n {
                val_w += q[j] * col_ev[j];
            }
            let ro = &mut r_opp[off..off + n];
            let mut ro_sum = 0.0;
            for j in 0..n {
                let nr = (ro[j] + (val_w - col_ev[j])).max(0.0);
                ro[j] = nr;
                ro_sum += nr;
            }
            if ro_sum > 1e-15 {
                let inv = 1.0 / ro_sum;
                for j in 0..n {
                    q[j] = ro[j] * inv;
                }
            } else {
                q.fill(inv_n);
            }
            let ao = &mut avg_opp[off..off + n];
            for j in 0..n {
                ao[j] += tw * q[j];
            }
        }

        row_ev.fill(0.0);
        for w in 0..nw {
            let pi_w = weights[w];
            if pi_w <= 0.0 {
                continue;
            }
            let mat = &mats[w];
            let q = &q_cur[w * n..(w + 1) * n];
            for i in 0..m {
                let row = &mat[i * n..(i + 1) * n];
                let mut acc = 0.0;
                for j in 0..n {
                    acc += row[j] * q[j];
                }
                row_ev[i] += pi_w * acc;
            }
        }
        let mut val_cur = 0.0;
        for i in 0..m {
            val_cur += p_cur[i] * row_ev[i];
        }
        for i in 0..m {
            r_own[i] = (r_own[i] + (row_ev[i] - val_cur)).max(0.0);
        }
    }

    let inv_w = 1.0 / w_sum.max(1.0);
    let mut p = vec![0.0f64; m];
    let mut ps = 0.0;
    for i in 0..m {
        p[i] = (avg_own[i] * inv_w).max(0.0);
        ps += p[i];
    }
    if ps > 1e-15 {
        for x in &mut p {
            *x /= ps;
        }
    } else {
        p.fill(inv_m);
    }

    let mut col_strats = Vec::with_capacity(nw);
    let mut col_strat_avg = vec![0.0f64; n];
    let mut opp_ev = vec![0.0f64; n];
    let mut world_values = vec![0.0f64; nw];
    let mut v_lo = 0.0f64;
    let mut row_ev_final = vec![0.0f64; m];
    let mut row_sec = vec![0.0f64; m];

    for w in 0..nw {
        let pi_w = weights[w];
        let mat = &mats[w];
        let off = w * n;
        let mut qw = vec![0.0f64; n];
        let mut qs = 0.0;
        for j in 0..n {
            qw[j] = (avg_opp[off + j] * inv_w).max(0.0);
            qs += qw[j];
        }
        if qs > 1e-15 {
            for x in &mut qw {
                *x /= qs;
            }
        } else {
            qw.fill(inv_n);
        }
        for j in 0..n {
            col_strat_avg[j] += pi_w * qw[j];
        }
        let mut min_col_w = f64::INFINITY;
        let mut vw = 0.0;
        for j in 0..n {
            let mut s = 0.0;
            for i in 0..m {
                s += p[i] * mat[i * n + j];
            }
            if s < min_col_w {
                min_col_w = s;
            }
            vw += qw[j] * s;
            opp_ev[j] += pi_w * (1.0 - s).clamp(0.0, 1.0);
        }
        v_lo += pi_w * min_col_w;
        world_values[w] = vw;
        for i in 0..m {
            let row = &mat[i * n..(i + 1) * n];
            let mut ev_iw = 0.0;
            let mut min_iw = f64::INFINITY;
            for j in 0..n {
                let v = row[j];
                ev_iw += qw[j] * v;
                if v < min_iw {
                    min_iw = v;
                }
            }
            row_ev_final[i] += pi_w * ev_iw;
            row_sec[i] += pi_w * min_iw;
        }
        col_strats.push(qw);
    }

    let v_hi = row_ev_final
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let value = 0.5 * (v_lo + v_hi);
    BayesianPreviewSolution {
        v_lo,
        v_hi,
        value,
        row_strat: p,
        col_strats,
        col_strat_avg,
        row_ev: row_ev_final,
        row_security: row_sec,
        opp_ev,
        world_values,
    }
}

/// Evaluate a single `(own_pick, opp_pick, world_idx)` cell using pre-sliced `0-ULP` `PreviewLut6x6`.
#[allow(clippy::too_many_arguments)]
fn eval_stage2_cell_world_with_lut(
    own_roster: &[MonStatic; 6],
    opp_r: &[MonStatic; 6],
    plut: &PreviewLut6x6,
    w_idx: usize,
    p0: [usize; 3],
    p1: [usize; 3],
    duct_cfg: &IsDuctConfig,
    cell_seed: u64,
) -> f64 {
    let t0 = [own_roster[p0[0]], own_roster[p0[1]], own_roster[p0[2]]];
    let t1 = [opp_r[p1[0]], opp_r[p1[1]], opp_r[p1[2]]];
    let info = BattleStatic::new(t0, t1);
    let mut init_rng =
        FastRng::new(cell_seed ^ (w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let st = init_battle(&info, &mut init_rng);
    let (pre_cf, pre_vnet, pre_phys) = match duct_cfg.leaf_kind {
        LeafKind::CfV8 => {
            let cf = plut.slice_cf(p0, p1);
            let vl = plut.slice(p0, p1);
            (Some(cf), Some(vl), None)
        }
        LeafKind::Vnet | LeafKind::VnetAlt => (None, Some(plut.slice(p0, p1)), None),
        _ => (None, None, Some(plut.slice(p0, p1).phys_lut)),
    };
    let res = search_open_is_duct_with_luts(
        &st,
        &info,
        0,
        duct_cfg,
        cell_seed ^ ((w_idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        pre_cf,
        pre_vnet,
        pre_phys,
    );
    res.value.clamp(0.0, 1.0)
}

/// Evaluate one `(own_pick, opp_pick)` cell across all opponent worlds using pre-sliced `PreviewLut6x6`.
fn eval_stage2_cell_worlds_with_luts(
    own_roster: &[MonStatic; 6],
    opp_worlds: &[([MonStatic; 6], f64)],
    pluts: &[PreviewLut6x6],
    p0: [usize; 3],
    p1: [usize; 3],
    duct_cfg: &IsDuctConfig,
    cell_seed: u64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(opp_worlds.len());
    for (k, (opp_r, _)) in opp_worlds.iter().enumerate() {
        out.push(eval_stage2_cell_world_with_lut(
            own_roster, opp_r, &pluts[k], k, p0, p1, duct_cfg, cell_seed,
        ));
    }
    out
}

/// Select `top_k` candidate indices for a side, guaranteeing the best config for **every legal lead**
/// (`0..6`) plus top Stage-1 Nash support and top expected-value / security configs.
fn shortlist_configs(
    configs: &[PreviewPick],
    strat: &[f64],
    ev: &[f64],
    top_k: usize,
) -> Vec<usize> {
    let n = configs.len();
    let cap = top_k.min(n).max(1);
    let mut picked = vec![false; n];
    let mut out = Vec::with_capacity(cap);

    // 1. Every legal lead gets its highest-EV config (anti-pruning lead coverage!)
    for lead in 0..6 {
        let mut best = None;
        let mut best_v = f64::NEG_INFINITY;
        for (idx, c) in configs.iter().enumerate() {
            if c.picked[0] == lead && ev[idx] > best_v {
                best_v = ev[idx];
                best = Some(idx);
            }
        }
        if let Some(i) = best {
            if !picked[i] && out.len() < cap {
                picked[i] = true;
                out.push(i);
            }
        }
    }

    // 2. Remaining slots sorted by Stage-1 Nash weight, then EV
    let mut order: Vec<usize> = (0..n).filter(|&i| !picked[i]).collect();
    order.sort_by(|&a, &b| {
        let sa = if strat[a] >= 1e-4 { strat[a] } else { 0.0 };
        let sb = if strat[b] >= 1e-4 { strat[b] } else { 0.0 };
        sb.total_cmp(&sa)
            .then_with(|| ev[b].total_cmp(&ev[a]))
            .then_with(|| a.cmp(&b))
    });
    for i in order {
        if out.len() >= cap {
            break;
        }
        picked[i] = true;
        out.push(i);
    }
    out.sort_unstable();
    out
}

/// Solve 2-Stage `<= 60×60` Team Preview equilibrium against weighted opponent 6-mon belief worlds
/// using exact Multi-World Bayesian RM+ (`max_p sum_w pi_w min_{q_w} p^T M_w q_w`) and two-phase
/// Coarse + Active-Support Stage-2 refinement.
pub fn solve_preview(
    own_roster: &[MonStatic; 6],
    opp_worlds: &[([MonStatic; 6], f64)],
    cfg: &PreviewConfig,
    seed: u64,
) -> PreviewSolution {
    assert!(!opp_worlds.is_empty(), "solve_preview requires >= 1 opponent world");
    threads::poll_threads_now();

    let own_configs = legal_preview_configs(own_roster);
    // All opponent worlds share the exact same 6-mon `(species, level)` roster, hence same legal picks!
    let opp_configs = legal_preview_configs(&opp_worlds[0].0);
    let m = own_configs.len();
    let n = opp_configs.len();
    let nw = opp_worlds.len();
    let world_weights: Vec<f64> = {
        let mut ws: Vec<f64> = opp_worlds.iter().map(|&(_, w)| w.max(0.0)).collect();
        let s: f64 = ws.iter().sum();
        if s > 0.0 {
            for w in &mut ws {
                *w /= s;
            }
        } else {
            ws.fill(1.0 / (nw as f64));
        }
        ws
    };

    let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
        LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };

    // Stage 1: Exact `0-ULP` zero-alloc `PreviewLut6x6` per-world `m × n` matrices (parallel across worlds)
    let n_th_s1 = threads::current_threads();
    let s1_jobs: Vec<[MonStatic; 6]> = opp_worlds.iter().map(|&(opp_r, _)| opp_r).collect();
    let own_r_s1 = *own_roster;
    let own_cfgs_s1 = own_configs.clone();
    let opp_cfgs_s1 = opp_configs.clone();
    let leaf_kind_s1 = cfg.leaf_kind;
    let vnet_w_s1 = vnet_w.clone();
    let s1_out: Vec<(PreviewLut6x6, Vec<f64>)> =
        threads::run_parallel_ordered(n_th_s1, s1_jobs, move |opp_r| {
            let vref = vnet_w_s1.as_deref();
            let plut = PreviewLut6x6::build(&own_r_s1, &opp_r, vref);
            let mut lut_buf = plut.alloc_scratch_lut();
            let mut mat_w = vec![0.0f64; m * n];
            for i in 0..m {
                let p0 = own_cfgs_s1[i].picked;
                plut.slice_side0_into(p0, true, &mut lut_buf);
                for j in 0..n {
                    let p1 = opp_cfgs_s1[j].picked;
                    mat_w[i * n + j] = eval_stage1_cell_reuse(
                        &own_r_s1,
                        &opp_r,
                        p0,
                        p1,
                        &plut,
                        &mut lut_buf,
                        true,
                        leaf_kind_s1,
                        vref,
                    );
                }
            }
            (plut, mat_w)
        });
    let mut pluts_vec = Vec::with_capacity(nw);
    let mut mats = Vec::with_capacity(nw);
    for (plut, mat_w) in s1_out {
        pluts_vec.push(plut);
        mats.push(mat_w);
    }
    let pluts_arc = Arc::new(pluts_vec);

    let s1_sol = solve_bayesian_preview_rm(m, n, &world_weights, &mats, 400);
    let s1_mats = mats.clone();
    let mut stage2_sims = 0u64;

    let (own_strat, opp_strat, value, v_lo, v_hi, opp_ev_vec, chosen_i, play_strat) = if cfg.stage2_iters > 0 && m > 1 && n > 1 {
        let coarse_iters = if cfg.stage2_iters >= 400 {
            (cfg.stage2_iters / 4).clamp(128, 240)
        } else {
            cfg.stage2_iters
        };
        let make_duct_cfg = |iters: u32| IsDuctConfig {
            iterations: iters,
            max_tt_nodes: (iters as usize * 2).max(4096),
            leaf_kind: cfg.leaf_kind,
            bound_work_budget: 0,
            use_root_bayes_lp: false,
            ..IsDuctConfig::default()
        };

        let mut active_rows = shortlist_configs(&own_configs, &s1_sol.row_strat, &s1_sol.row_ev, cfg.stage2_top_k);
        let mut active_cols = shortlist_configs(&opp_configs, &s1_sol.col_strat_avg, &s1_sol.opp_ev, cfg.stage2_top_k);
        let mut eval_iters = vec![0u32; m * n];

        let run_cells = |pairs: &[(usize, usize)],
                         target_iters: u32,
                         seed_salt: u64,
                         mats_ref: &mut [Vec<f64>],
                         ev_ref: &mut [u32]|
         -> u64 {
            let mut todo_cells: Vec<(usize, usize, [usize; 3], [usize; 3], u64)> = Vec::new();
            for &(i, j) in pairs {
                if ev_ref[i * n + j] < target_iters {
                    let cseed = seed
                        ^ seed_salt
                        ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    todo_cells.push((i, j, own_configs[i].picked, opp_configs[j].picked, cseed));
                }
            }
            if todo_cells.is_empty() {
                return 0;
            }
            let sims = (todo_cells.len() as u64) * (target_iters as u64) * (nw as u64);
            let n_th = threads::current_threads();
            let own_r = *own_roster;
            let opp_ws: Arc<Vec<[MonStatic; 6]>> =
                Arc::new(opp_worlds.iter().map(|&(r, _)| r).collect());
            let pluts_cl = Arc::clone(&pluts_arc);
            let dcfg = make_duct_cfg(target_iters);
            // Fan out at `(cell, world)` granularity so even small Polish waves (e.g. 16 cells × 6 worlds = 96 tasks)
            // keep all cores 100% saturated with zero straggler tail.
            let mut todo_cw: Vec<(usize, usize, usize, [usize; 3], [usize; 3], u64)> =
                Vec::with_capacity(todo_cells.len() * nw);
            for &(i, j, p0, p1, cseed) in &todo_cells {
                for w_idx in 0..nw {
                    todo_cw.push((i, j, w_idx, p0, p1, cseed));
                }
            }
            let results = threads::run_parallel_ordered(
                n_th,
                todo_cw,
                move |(i, j, w_idx, p0, p1, cseed)| {
                    let v = eval_stage2_cell_world_with_lut(
                        &own_r,
                        &opp_ws[w_idx],
                        &pluts_cl[w_idx],
                        w_idx,
                        p0,
                        p1,
                        &dcfg,
                        cseed,
                    );
                    (i, j, w_idx, v)
                },
            );
            for (i, j, w_idx, v) in results {
                mats_ref[w_idx][i * n + j] = v;
                ev_ref[i * n + j] = target_iters;
            }
            sims
        };

        let solve_sub = |ar: &[usize], ac: &[usize], mats_ref: &[Vec<f64>], sweeps: u32| -> (BayesianPreviewSolution, Vec<f64>) {
            let sub_m = ar.len();
            let sub_n = ac.len();
            let mut sub_mats = vec![vec![0.0f64; sub_m * sub_n]; nw];
            let mut biases = vec![0.0f64; nw];
            for w in 0..nw {
                let mut diff_sum = 0.0;
                let mut diff_cnt = 0usize;
                for (ri, &i) in ar.iter().enumerate() {
                    for (cj, &j) in ac.iter().enumerate() {
                        let v2 = mats_ref[w][i * n + j];
                        sub_mats[w][ri * sub_n + cj] = v2;
                        diff_sum += v2 - s1_mats[w][i * n + j];
                        diff_cnt += 1;
                    }
                }
                biases[w] = if diff_cnt > 0 { diff_sum / diff_cnt as f64 } else { 0.0 };
            }
            let sol = solve_bayesian_preview_rm(sub_m, sub_n, &world_weights, &sub_mats, sweeps);
            (sol, biases)
        };

        let mut init_pairs = Vec::with_capacity(active_rows.len() * active_cols.len());
        for &i in &active_rows {
            for &j in &active_cols {
                init_pairs.push((i, j));
            }
        }
        stage2_sims += run_cells(&init_pairs, coarse_iters, 0, &mut mats, &mut eval_iters);

        // Bayesian Double Oracle guard rounds on per-world bias-aligned Stage-1 values
        for _round in 0..cfg.do_guard_rounds {
            let (sub_sol, biases) = solve_sub(&active_rows, &active_cols, &mats, 600);

            let mut best_new_r = None;
            let mut best_new_rv = sub_sol.value + 0.005;
            for i in 0..m {
                if active_rows.contains(&i) {
                    continue;
                }
                let mut ev = 0.0;
                for w in 0..nw {
                    let mut ev_w = 0.0;
                    for (cj, &j) in active_cols.iter().enumerate() {
                        ev_w += sub_sol.col_strats[w][cj] * (s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                    }
                    ev += world_weights[w] * ev_w;
                }
                if ev > best_new_rv {
                    best_new_rv = ev;
                    best_new_r = Some(i);
                }
            }
            let mut best_new_c = None;
            let mut best_new_c_viol = 0.005f64;
            for j in 0..n {
                if active_cols.contains(&j) {
                    continue;
                }
                let mut viol = 0.0;
                for w in 0..nw {
                    let mut ev_w = 0.0;
                    for (ri, &i) in active_rows.iter().enumerate() {
                        ev_w += sub_sol.row_strat[ri] * (s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                    }
                    viol += world_weights[w] * (sub_sol.world_values[w] - ev_w).max(0.0);
                }
                if viol > best_new_c_viol {
                    best_new_c_viol = viol;
                    best_new_c = Some(j);
                }
            }

            if best_new_r.is_none() && best_new_c.is_none() {
                break;
            }
            let mut extra_pairs = Vec::new();
            if let Some(nr) = best_new_r {
                active_rows.push(nr);
                active_rows.sort_unstable();
                for &j in &active_cols {
                    extra_pairs.push((nr, j));
                }
            }
            if let Some(nc) = best_new_c {
                active_cols.push(nc);
                active_cols.sort_unstable();
                for &i in &active_rows {
                    extra_pairs.push((i, nc));
                }
            }
            stage2_sims += run_cells(&extra_pairs, coarse_iters, 0, &mut mats, &mut eval_iters);
        }

        // Phase 2b: Active-Support Deep Polish (refines only near-binding `<= 6 × 6` equilibrium cells!)
        if coarse_iters < cfg.stage2_iters {
            let (coarse_sol, _) = solve_sub(&active_rows, &active_cols, &mats, 800);
            let best_sec = coarse_sol
                .row_security
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut r_ord: Vec<usize> = (0..active_rows.len()).collect();
            r_ord.sort_by(|&a, &b| {
                coarse_sol.row_strat[b]
                    .total_cmp(&coarse_sol.row_strat[a])
                    .then_with(|| coarse_sol.row_ev[b].total_cmp(&coarse_sol.row_ev[a]))
            });
            let polish_rows: Vec<usize> = r_ord
                .into_iter()
                .filter(|&ri| {
                    coarse_sol.row_strat[ri] >= 0.01
                        || coarse_sol.row_ev[ri] >= coarse_sol.value - 0.035
                        || coarse_sol.row_security[ri] >= best_sec - 0.025
                })
                .take(6)
                .map(|ri| active_rows[ri])
                .collect();
            let mut c_ord: Vec<usize> = (0..active_cols.len()).collect();
            c_ord.sort_by(|&a, &b| {
                coarse_sol.col_strat_avg[b]
                    .total_cmp(&coarse_sol.col_strat_avg[a])
                    .then_with(|| coarse_sol.opp_ev[b].total_cmp(&coarse_sol.opp_ev[a]))
            });
            let best_opp_ev = coarse_sol
                .opp_ev
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let polish_cols: Vec<usize> = c_ord
                .into_iter()
                .filter(|&cj| {
                    coarse_sol.col_strat_avg[cj] >= 0.01
                        || coarse_sol.opp_ev[cj] >= best_opp_ev - 0.035
                })
                .take(6)
                .map(|cj| active_cols[cj])
                .collect();
            let mut polish_pairs = Vec::with_capacity(polish_rows.len() * polish_cols.len());
            for &i in &polish_rows {
                for &j in &polish_cols {
                    polish_pairs.push((i, j));
                }
            }
            stage2_sims += run_cells(
                &polish_pairs,
                cfg.stage2_iters,
                0xA5A5_5A5A_1234_5678,
                &mut mats,
                &mut eval_iters,
            );
        }

        // Solve the final Multi-World Bayesian subgame on uniform `IS-DUCT` payoffs
        let sub_m = active_rows.len();
        let (sub_sol, biases) = solve_sub(&active_rows, &active_cols, &mats, 1200);

        let mut full_p = vec![0.0; m];
        for (ri, &i) in active_rows.iter().enumerate() {
            full_p[i] = sub_sol.row_strat[ri];
        }
        let mut full_q = vec![0.0; n];
        for (cj, &j) in active_cols.iter().enumerate() {
            full_q[j] = sub_sol.col_strat_avg[cj];
        }

        // Compute scale-consistent `opp_ev[j]` for ALL `n` opponent configs across worlds
        let mut opp_ev_vec = vec![0.0; n];
        let eq_opp_val = (1.0 - sub_sol.value).clamp(0.0, 1.0);
        for j in 0..n {
            if let Some(cj) = active_cols.iter().position(|&c| c == j) {
                opp_ev_vec[j] = sub_sol.opp_ev[cj];
            } else {
                let mut s = 0.0;
                for w in 0..nw {
                    let mut sw = 0.0;
                    for (ri, &i) in active_rows.iter().enumerate() {
                        sw += sub_sol.row_strat[ri] * (s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                    }
                    s += world_weights[w] * sw;
                }
                opp_ev_vec[j] = (1.0 - s).clamp(0.0, eq_opp_val);
            }
        }

        // Select pure best-security or mixed play strictly within `sub_sol` (`active_rows`)
        let mut best_ri = 0usize;
        for ri in 1..sub_m {
            if sub_sol.row_security[ri] > sub_sol.row_security[best_ri] + 1e-12
                || ((sub_sol.row_security[ri] - sub_sol.row_security[best_ri]).abs() <= 1e-12
                    && sub_sol.row_strat[ri] > sub_sol.row_strat[best_ri])
            {
                best_ri = ri;
            }
        }
        let mut play_strat = vec![0.0; m];
        let mut chosen_i = active_rows[best_ri];
        if sub_sol.value > sub_sol.row_security[best_ri] + cfg.mix_margin {
            let floor = cfg.mix_prob_floor.clamp(0.0, 0.5);
            let mut p_sum = 0.0;
            for (ri, &i) in active_rows.iter().enumerate() {
                if sub_sol.row_strat[ri] >= floor {
                    play_strat[i] = sub_sol.row_strat[ri];
                    p_sum += sub_sol.row_strat[ri];
                }
            }
            if p_sum > 1e-12 {
                for x in &mut play_strat {
                    *x /= p_sum;
                }
                let mut rng = FastRng::new(seed ^ 0x517C_C1B7_2722_0A95);
                let u = (rng.random(1_000_000) as f64) * 1e-6;
                let mut acc = 0.0;
                chosen_i = active_rows[best_ri];
                for (i, &p) in play_strat.iter().enumerate() {
                    acc += p;
                    if u < acc && p > 0.0 {
                        chosen_i = i;
                        break;
                    }
                }
                if play_strat[chosen_i] <= 0.0 {
                    chosen_i = active_rows[best_ri];
                }
            } else {
                play_strat[chosen_i] = 1.0;
            }
        } else {
            play_strat[chosen_i] = 1.0;
        }
        (
            full_p,
            full_q,
            sub_sol.value,
            sub_sol.v_lo,
            sub_sol.v_hi,
            opp_ev_vec,
            chosen_i,
            play_strat,
        )
    } else {
        let mut best_i = 0usize;
        for i in 1..m {
            if s1_sol.row_security[i] > s1_sol.row_security[best_i] + 1e-12
                || ((s1_sol.row_security[i] - s1_sol.row_security[best_i]).abs() <= 1e-12
                    && s1_sol.row_strat[i] > s1_sol.row_strat[best_i])
            {
                best_i = i;
            }
        }
        let mut play_strat = vec![0.0; m];
        let mut chosen_i = best_i;
        if s1_sol.value > s1_sol.row_security[best_i] + cfg.mix_margin {
            let floor = cfg.mix_prob_floor.clamp(0.0, 0.5);
            let mut p_sum = 0.0;
            for i in 0..m {
                if s1_sol.row_strat[i] >= floor {
                    play_strat[i] = s1_sol.row_strat[i];
                    p_sum += s1_sol.row_strat[i];
                }
            }
            if p_sum > 1e-12 {
                for x in &mut play_strat {
                    *x /= p_sum;
                }
                let mut rng = FastRng::new(seed ^ 0x517C_C1B7_2722_0A95);
                let u = (rng.random(1_000_000) as f64) * 1e-6;
                let mut acc = 0.0;
                chosen_i = best_i;
                for (i, &p) in play_strat.iter().enumerate() {
                    acc += p;
                    if u < acc && p > 0.0 {
                        chosen_i = i;
                        break;
                    }
                }
                if play_strat[chosen_i] <= 0.0 {
                    chosen_i = best_i;
                }
            } else {
                play_strat[best_i] = 1.0;
            }
        } else {
            play_strat[best_i] = 1.0;
        }
        (
            s1_sol.row_strat,
            s1_sol.col_strat_avg,
            s1_sol.value,
            s1_sol.v_lo,
            s1_sol.v_hi,
            s1_sol.opp_ev,
            chosen_i,
            play_strat,
        )
    };

    // Export opponent equilibrium EV indexed by `cfg_idx = sub_idx * 3 + lead_pos` (`0..60`).
    // Illegal configs stay at `0.0` (never read by `compute_pick_posterior`, which filters `legal_pick_mask`).
    let mut opp_ev60 = [0.0f64; MAX_PREVIEW_CONFIGS];
    for (j, oc) in opp_configs.iter().enumerate() {
        opp_ev60[oc.cfg_idx] = opp_ev_vec[j];
    }

    PreviewSolution {
        own_configs: own_configs.clone(),
        opp_configs,
        own_strat,
        play_strat,
        opp_strat,
        chosen_pick: own_configs[chosen_i],
        value: value.clamp(0.0, 1.0),
        v_lo: v_lo.clamp(0.0, 1.0),
        v_hi: v_hi.clamp(0.0, 1.0),
        opp_ev60,
        stage2_sims,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreviewSliceStage {
    CoarseInit,
    DoGuard(usize),
    Polish,
    Done,
}

/// Chunked, slice-invariant Team Preview solver (`Stage 1 -> Stage 2 Coarse -> DO Guard -> Polish`)
/// for non-blocking WASM Web Worker pondering and progress UIs.
///
/// Produces the exact 0-ULP bit-identical [`PreviewSolution`] as [`solve_preview`] regardless of
/// slice sizes.
pub struct PreviewSliceSession {
    own_roster: [MonStatic; 6],
    opp_worlds: Vec<([MonStatic; 6], f64)>,
    pluts: Vec<PreviewLut6x6>,
    world_weights: Vec<f64>,
    cfg: PreviewConfig,
    seed: u64,
    own_configs: Vec<PreviewPick>,
    opp_configs: Vec<PreviewPick>,
    s1_mats: Vec<Vec<f64>>,
    mats: Vec<Vec<f64>>,
    s1_sol: BayesianPreviewSolution,
    active_rows: Vec<usize>,
    active_cols: Vec<usize>,
    eval_iters: Vec<u32>,
    coarse_iters: u32,
    stage: PreviewSliceStage,
    pending_cells: Vec<(usize, usize, u32, u64)>,
    pending_idx: usize,
    stage2_sims: u64,
    estimated_total_sims: u64,
    final_solution: Option<PreviewSolution>,
}

impl PreviewSliceSession {
    pub fn new(
        own_roster: &[MonStatic; 6],
        opp_worlds: &[([MonStatic; 6], f64)],
        cfg: &PreviewConfig,
        seed: u64,
    ) -> Self {
        assert!(
            !opp_worlds.is_empty(),
            "PreviewSliceSession requires >= 1 opponent world"
        );
        threads::poll_threads_now();

        let own_configs = legal_preview_configs(own_roster);
        let opp_configs = legal_preview_configs(&opp_worlds[0].0);
        let m = own_configs.len();
        let n = opp_configs.len();
        let nw = opp_worlds.len();
        let world_weights: Vec<f64> = {
            let mut ws: Vec<f64> = opp_worlds.iter().map(|&(_, w)| w.max(0.0)).collect();
            let s: f64 = ws.iter().sum();
            if s > 0.0 {
                for w in &mut ws {
                    *w /= s;
                }
            } else {
                ws.fill(1.0 / (nw as f64));
            }
            ws
        };

        let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
            LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
            LeafKind::VnetAlt => get_global_vnet_alt_arc(),
            _ => None,
        };
        let vnet_ref = vnet_w.as_deref();

        // Stage 1: fast `0-ULP` zero-alloc `PreviewLut6x6` per-world `m × n` matrices.
        let mut pluts = Vec::with_capacity(nw);
        let mut mats = vec![vec![0.0f64; m * n]; nw];
        for (w_idx, (opp_r, _)) in opp_worlds.iter().enumerate() {
            let plut = PreviewLut6x6::build(own_roster, opp_r, vnet_ref);
            let mut lut_buf = plut.alloc_scratch_lut();
            let mat_w = &mut mats[w_idx];
            for i in 0..m {
                let p0 = own_configs[i].picked;
                plut.slice_side0_into(p0, true, &mut lut_buf);
                for j in 0..n {
                    let p1 = opp_configs[j].picked;
                    mat_w[i * n + j] = eval_stage1_cell_reuse(
                        own_roster,
                        opp_r,
                        p0,
                        p1,
                        &plut,
                        &mut lut_buf,
                        true,
                        cfg.leaf_kind,
                        vnet_ref,
                    );
                }
            }
            pluts.push(plut);
        }
        let s1_sol = solve_bayesian_preview_rm(m, n, &world_weights, &mats, 400);
        let s1_mats = mats.clone();

        let mut sess = Self {
            own_roster: *own_roster,
            opp_worlds: opp_worlds.to_vec(),
            pluts,
            world_weights,
            cfg: *cfg,
            seed,
            own_configs,
            opp_configs,
            s1_mats,
            mats,
            s1_sol,
            active_rows: Vec::new(),
            active_cols: Vec::new(),
            eval_iters: vec![0u32; m * n],
            coarse_iters: 0,
            stage: PreviewSliceStage::Done,
            pending_cells: Vec::new(),
            pending_idx: 0,
            stage2_sims: 0,
            estimated_total_sims: 1,
            final_solution: None,
        };

        if cfg.stage2_iters > 0 && m > 1 && n > 1 {
            sess.coarse_iters = if cfg.stage2_iters >= 400 {
                (cfg.stage2_iters / 4).clamp(128, 240)
            } else {
                cfg.stage2_iters
            };
            sess.active_rows = shortlist_configs(
                &sess.own_configs,
                &sess.s1_sol.row_strat,
                &sess.s1_sol.row_ev,
                cfg.stage2_top_k,
            );
            sess.active_cols = shortlist_configs(
                &sess.opp_configs,
                &sess.s1_sol.col_strat_avg,
                &sess.s1_sol.opp_ev,
                cfg.stage2_top_k,
            );
            let mut init_cells =
                Vec::with_capacity(sess.active_rows.len() * sess.active_cols.len());
            for &i in &sess.active_rows {
                for &j in &sess.active_cols {
                    init_cells.push((i, j, sess.coarse_iters, 0u64));
                }
            }
            let init_est =
                (init_cells.len() as u64) * (sess.coarse_iters as u64) * (nw as u64);
            let polish_est = if sess.coarse_iters < cfg.stage2_iters {
                (16u64) * (cfg.stage2_iters as u64) * (nw as u64)
            } else {
                0
            };
            sess.estimated_total_sims = (init_est + polish_est).max(1);
            sess.pending_cells = init_cells;
            sess.pending_idx = 0;
            sess.stage = PreviewSliceStage::CoarseInit;
        } else {
            sess.finalize_stage1_only();
        }
        sess
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.final_solution.is_some()
    }

    #[inline]
    pub fn sims_done(&self) -> u32 {
        self.stage2_sims.min(u32::MAX as u64) as u32
    }

    #[inline]
    pub fn target_sims(&self) -> u32 {
        self.estimated_total_sims
            .max(self.stage2_sims)
            .min(u32::MAX as u64) as u32
    }

    #[inline]
    pub fn solution(&self) -> Option<&PreviewSolution> {
        self.final_solution.as_ref()
    }

    /// World-weighted average payoff matrix (`m × n`, row-major `[own_i * n + opp_j]`).
    pub fn weighted_payoff_matrix(&self) -> Vec<f64> {
        let m = self.own_configs.len();
        let n = self.opp_configs.len();
        let mut out = vec![0.0f64; m * n];
        for (w, &ww) in self.world_weights.iter().enumerate() {
            let mat = &self.mats[w];
            for idx in 0..(m * n) {
                out[idx] += ww * mat[idx];
            }
        }
        out
    }

    fn solve_sub(&self, sweeps: u32) -> (BayesianPreviewSolution, Vec<f64>) {
        let n = self.opp_configs.len();
        let nw = self.opp_worlds.len();
        let sub_m = self.active_rows.len();
        let sub_n = self.active_cols.len();
        let mut sub_mats = vec![vec![0.0f64; sub_m * sub_n]; nw];
        let mut biases = vec![0.0f64; nw];
        for w in 0..nw {
            let mut diff_sum = 0.0;
            let mut diff_cnt = 0usize;
            for (ri, &i) in self.active_rows.iter().enumerate() {
                for (cj, &j) in self.active_cols.iter().enumerate() {
                    let v2 = self.mats[w][i * n + j];
                    sub_mats[w][ri * sub_n + cj] = v2;
                    diff_sum += v2 - self.s1_mats[w][i * n + j];
                    diff_cnt += 1;
                }
            }
            biases[w] = if diff_cnt > 0 {
                diff_sum / diff_cnt as f64
            } else {
                0.0
            };
        }
        let sol = solve_bayesian_preview_rm(sub_m, sub_n, &self.world_weights, &sub_mats, sweeps);
        (sol, biases)
    }

    fn make_duct_cfg(&self, iters: u32) -> IsDuctConfig {
        IsDuctConfig {
            iterations: iters,
            max_tt_nodes: (iters as usize * 2).max(4096),
            leaf_kind: self.cfg.leaf_kind,
            bound_work_budget: 0,
            use_root_bayes_lp: false,
            ..IsDuctConfig::default()
        }
    }

    fn queue_next_stage(&mut self) {
        let m = self.own_configs.len();
        let n = self.opp_configs.len();
        let nw = self.opp_worlds.len();
        loop {
            match self.stage {
                PreviewSliceStage::CoarseInit => {
                    self.stage = PreviewSliceStage::DoGuard(0);
                }
                PreviewSliceStage::DoGuard(round) => {
                    if round >= self.cfg.do_guard_rounds {
                        self.stage = PreviewSliceStage::Polish;
                        continue;
                    }
                    let (sub_sol, biases) = self.solve_sub(600);
                    let mut best_new_r = None;
                    let mut best_new_rv = sub_sol.value + 0.005;
                    for i in 0..m {
                        if self.active_rows.contains(&i) {
                            continue;
                        }
                        let mut ev = 0.0;
                        for w in 0..nw {
                            let mut ev_w = 0.0;
                            for (cj, &j) in self.active_cols.iter().enumerate() {
                                ev_w += sub_sol.col_strats[w][cj]
                                    * (self.s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                            }
                            ev += self.world_weights[w] * ev_w;
                        }
                        if ev > best_new_rv {
                            best_new_rv = ev;
                            best_new_r = Some(i);
                        }
                    }
                    let mut best_new_c = None;
                    let mut best_new_c_viol = 0.005f64;
                    for j in 0..n {
                        if self.active_cols.contains(&j) {
                            continue;
                        }
                        let mut viol = 0.0;
                        for w in 0..nw {
                            let mut ev_w = 0.0;
                            for (ri, &i) in self.active_rows.iter().enumerate() {
                                ev_w += sub_sol.row_strat[ri]
                                    * (self.s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                            }
                            viol += self.world_weights[w] * (sub_sol.world_values[w] - ev_w).max(0.0);
                        }
                        if viol > best_new_c_viol {
                            best_new_c_viol = viol;
                            best_new_c = Some(j);
                        }
                    }
                    if best_new_r.is_none() && best_new_c.is_none() {
                        self.stage = PreviewSliceStage::Polish;
                        continue;
                    }
                    let mut extra = Vec::new();
                    if let Some(nr) = best_new_r {
                        self.active_rows.push(nr);
                        self.active_rows.sort_unstable();
                        for &j in &self.active_cols {
                            if self.eval_iters[nr * n + j] < self.coarse_iters {
                                extra.push((nr, j, self.coarse_iters, 0u64));
                            }
                        }
                    }
                    if let Some(nc) = best_new_c {
                        self.active_cols.push(nc);
                        self.active_cols.sort_unstable();
                        for &i in &self.active_rows {
                            if self.eval_iters[i * n + nc] < self.coarse_iters
                                && !extra.iter().any(|&(ei, ej, _, _)| ei == i && ej == nc)
                            {
                                extra.push((i, nc, self.coarse_iters, 0u64));
                            }
                        }
                    }
                    self.stage = PreviewSliceStage::DoGuard(round + 1);
                    if !extra.is_empty() {
                        self.estimated_total_sims = self.estimated_total_sims.saturating_add(
                            (extra.len() as u64) * (self.coarse_iters as u64) * (nw as u64),
                        );
                        self.pending_cells = extra;
                        self.pending_idx = 0;
                        return;
                    }
                }
                PreviewSliceStage::Polish => {
                    self.stage = PreviewSliceStage::Done;
                    if self.coarse_iters < self.cfg.stage2_iters {
                        let (coarse_sol, _) = self.solve_sub(800);
                        let best_sec = coarse_sol
                            .row_security
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max);
                        let mut r_ord: Vec<usize> = (0..self.active_rows.len()).collect();
                        r_ord.sort_by(|&a, &b| {
                            coarse_sol.row_strat[b]
                                .total_cmp(&coarse_sol.row_strat[a])
                                .then_with(|| coarse_sol.row_ev[b].total_cmp(&coarse_sol.row_ev[a]))
                        });
                        let polish_rows: Vec<usize> = r_ord
                            .into_iter()
                            .filter(|&ri| {
                                coarse_sol.row_strat[ri] >= 0.01
                                    || coarse_sol.row_ev[ri] >= coarse_sol.value - 0.035
                                    || coarse_sol.row_security[ri] >= best_sec - 0.025
                            })
                            .take(6)
                            .map(|ri| self.active_rows[ri])
                            .collect();
                        let mut c_ord: Vec<usize> = (0..self.active_cols.len()).collect();
                        c_ord.sort_by(|&a, &b| {
                            coarse_sol.col_strat_avg[b]
                                .total_cmp(&coarse_sol.col_strat_avg[a])
                                .then_with(|| coarse_sol.opp_ev[b].total_cmp(&coarse_sol.opp_ev[a]))
                        });
                        let best_opp_ev = coarse_sol
                            .opp_ev
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max);
                        let polish_cols: Vec<usize> = c_ord
                            .into_iter()
                            .filter(|&cj| {
                                coarse_sol.col_strat_avg[cj] >= 0.01
                                    || coarse_sol.opp_ev[cj] >= best_opp_ev - 0.035
                            })
                            .take(6)
                            .map(|cj| self.active_cols[cj])
                            .collect();
                        let mut polish = Vec::with_capacity(polish_rows.len() * polish_cols.len());
                        for &i in &polish_rows {
                            for &j in &polish_cols {
                                if self.eval_iters[i * n + j] < self.cfg.stage2_iters {
                                    polish.push((
                                        i,
                                        j,
                                        self.cfg.stage2_iters,
                                        0xA5A5_5A5A_1234_5678u64,
                                    ));
                                }
                            }
                        }
                        if !polish.is_empty() {
                            let polish_sims = (polish.len() as u64)
                                * (self.cfg.stage2_iters as u64)
                                * (nw as u64);
                            self.estimated_total_sims = self.stage2_sims.saturating_add(polish_sims);
                            self.pending_cells = polish;
                            self.pending_idx = 0;
                            return;
                        }
                    }
                    self.finalize_stage2();
                    return;
                }
                PreviewSliceStage::Done => {
                    self.finalize_stage2();
                    return;
                }
            }
        }
    }

    fn finalize_stage1_only(&mut self) {
        let m = self.own_configs.len();
        let mut best_i = 0usize;
        for i in 1..m {
            if self.s1_sol.row_security[i] > self.s1_sol.row_security[best_i] + 1e-12
                || ((self.s1_sol.row_security[i] - self.s1_sol.row_security[best_i]).abs() <= 1e-12
                    && self.s1_sol.row_strat[i] > self.s1_sol.row_strat[best_i])
            {
                best_i = i;
            }
        }
        let mut play_strat = vec![0.0; m];
        let mut chosen_i = best_i;
        if self.s1_sol.value > self.s1_sol.row_security[best_i] + self.cfg.mix_margin {
            let floor = self.cfg.mix_prob_floor.clamp(0.0, 0.5);
            let mut p_sum = 0.0;
            for i in 0..m {
                if self.s1_sol.row_strat[i] >= floor {
                    play_strat[i] = self.s1_sol.row_strat[i];
                    p_sum += self.s1_sol.row_strat[i];
                }
            }
            if p_sum > 1e-12 {
                for x in &mut play_strat {
                    *x /= p_sum;
                }
                let mut rng = FastRng::new(self.seed ^ 0x517C_C1B7_2722_0A95);
                let u = (rng.random(1_000_000) as f64) * 1e-6;
                let mut acc = 0.0;
                chosen_i = best_i;
                for (i, &p) in play_strat.iter().enumerate() {
                    acc += p;
                    if u < acc && p > 0.0 {
                        chosen_i = i;
                        break;
                    }
                }
                if play_strat[chosen_i] <= 0.0 {
                    chosen_i = best_i;
                }
            } else {
                play_strat[best_i] = 1.0;
            }
        } else {
            play_strat[best_i] = 1.0;
        }
        let mut opp_ev60 = [0.0f64; MAX_PREVIEW_CONFIGS];
        for (j, oc) in self.opp_configs.iter().enumerate() {
            opp_ev60[oc.cfg_idx] = self.s1_sol.opp_ev[j];
        }
        self.final_solution = Some(PreviewSolution {
            own_configs: self.own_configs.clone(),
            opp_configs: self.opp_configs.clone(),
            own_strat: self.s1_sol.row_strat.clone(),
            play_strat,
            opp_strat: self.s1_sol.col_strat_avg.clone(),
            chosen_pick: self.own_configs[chosen_i],
            value: self.s1_sol.value.clamp(0.0, 1.0),
            v_lo: self.s1_sol.v_lo.clamp(0.0, 1.0),
            v_hi: self.s1_sol.v_hi.clamp(0.0, 1.0),
            opp_ev60,
            stage2_sims: self.stage2_sims,
        });
    }

    fn finalize_stage2(&mut self) {
        let m = self.own_configs.len();
        let n = self.opp_configs.len();
        let nw = self.opp_worlds.len();
        let sub_m = self.active_rows.len();
        let (sub_sol, biases) = self.solve_sub(1200);

        let mut full_p = vec![0.0; m];
        for (ri, &i) in self.active_rows.iter().enumerate() {
            full_p[i] = sub_sol.row_strat[ri];
        }
        let mut full_q = vec![0.0; n];
        for (cj, &j) in self.active_cols.iter().enumerate() {
            full_q[j] = sub_sol.col_strat_avg[cj];
        }

        let mut opp_ev_vec = vec![0.0; n];
        let eq_opp_val = (1.0 - sub_sol.value).clamp(0.0, 1.0);
        for j in 0..n {
            if let Some(cj) = self.active_cols.iter().position(|&c| c == j) {
                opp_ev_vec[j] = sub_sol.opp_ev[cj];
            } else {
                let mut s = 0.0;
                for w in 0..nw {
                    let mut sw = 0.0;
                    for (ri, &i) in self.active_rows.iter().enumerate() {
                        sw += sub_sol.row_strat[ri]
                            * (self.s1_mats[w][i * n + j] + biases[w]).clamp(0.0, 1.0);
                    }
                    s += self.world_weights[w] * sw;
                }
                opp_ev_vec[j] = (1.0 - s).clamp(0.0, eq_opp_val);
            }
        }

        let mut best_ri = 0usize;
        for ri in 1..sub_m {
            if sub_sol.row_security[ri] > sub_sol.row_security[best_ri] + 1e-12
                || ((sub_sol.row_security[ri] - sub_sol.row_security[best_ri]).abs() <= 1e-12
                    && sub_sol.row_strat[ri] > sub_sol.row_strat[best_ri])
            {
                best_ri = ri;
            }
        }
        let mut play_strat = vec![0.0; m];
        let mut chosen_i = self.active_rows[best_ri];
        if sub_sol.value > sub_sol.row_security[best_ri] + self.cfg.mix_margin {
            let floor = self.cfg.mix_prob_floor.clamp(0.0, 0.5);
            let mut p_sum = 0.0;
            for (ri, &i) in self.active_rows.iter().enumerate() {
                if sub_sol.row_strat[ri] >= floor {
                    play_strat[i] = sub_sol.row_strat[ri];
                    p_sum += sub_sol.row_strat[ri];
                }
            }
            if p_sum > 1e-12 {
                for x in &mut play_strat {
                    *x /= p_sum;
                }
                let mut rng = FastRng::new(self.seed ^ 0x517C_C1B7_2722_0A95);
                let u = (rng.random(1_000_000) as f64) * 1e-6;
                let mut acc = 0.0;
                chosen_i = self.active_rows[best_ri];
                for (i, &p) in play_strat.iter().enumerate() {
                    acc += p;
                    if u < acc && p > 0.0 {
                        chosen_i = i;
                        break;
                    }
                }
                if play_strat[chosen_i] <= 0.0 {
                    chosen_i = self.active_rows[best_ri];
                }
            } else {
                play_strat[chosen_i] = 1.0;
            }
        } else {
            play_strat[chosen_i] = 1.0;
        }

        let mut opp_ev60 = [0.0f64; MAX_PREVIEW_CONFIGS];
        for (j, oc) in self.opp_configs.iter().enumerate() {
            opp_ev60[oc.cfg_idx] = opp_ev_vec[j];
        }
        self.estimated_total_sims = self.stage2_sims.max(1);
        self.final_solution = Some(PreviewSolution {
            own_configs: self.own_configs.clone(),
            opp_configs: self.opp_configs.clone(),
            own_strat: full_p,
            play_strat,
            opp_strat: full_q,
            chosen_pick: self.own_configs[chosen_i],
            value: sub_sol.value.clamp(0.0, 1.0),
            v_lo: sub_sol.v_lo.clamp(0.0, 1.0),
            v_hi: sub_sol.v_hi.clamp(0.0, 1.0),
            opp_ev60,
            stage2_sims: self.stage2_sims,
        });
    }

    /// Advance Stage-2 cell evaluations by at least one cell (up to `slice_sims` simulations).
    /// Returns `true` once [`Self::solution`] is ready.
    pub fn step(&mut self, slice_sims: u32) -> bool {
        if self.final_solution.is_some() {
            return true;
        }
        if slice_sims == 0 {
            return false;
        }
        let n = self.opp_configs.len();
        let nw = self.opp_worlds.len() as u64;
        let budget = u64::from(slice_sims);
        let mut spent = 0u64;

        while self.final_solution.is_none() {
            while self.pending_idx < self.pending_cells.len() {
                let (i, j, target_iters, seed_salt) = self.pending_cells[self.pending_idx];
                self.pending_idx += 1;
                if self.eval_iters[i * n + j] >= target_iters {
                    continue;
                }
                let cseed = self.seed
                    ^ seed_salt
                    ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let dcfg = self.make_duct_cfg(target_iters);
                let vs = eval_stage2_cell_worlds_with_luts(
                    &self.own_roster,
                    &self.opp_worlds,
                    &self.pluts,
                    self.own_configs[i].picked,
                    self.opp_configs[j].picked,
                    &dcfg,
                    cseed,
                );
                for (w_idx, v) in vs.into_iter().enumerate() {
                    self.mats[w_idx][i * n + j] = v;
                }
                self.eval_iters[i * n + j] = target_iters;
                let cell_sims = u64::from(target_iters) * nw;
                self.stage2_sims = self.stage2_sims.saturating_add(cell_sims);
                spent = spent.saturating_add(cell_sims);
                if spent >= budget {
                    return false;
                }
            }
            self.queue_next_stage();
            if self.final_solution.is_some() {
                return true;
            }
            if spent >= budget {
                return false;
            }
        }
        true
    }

    /// Export compact portable init bytes (`< 1 KB`) for external parallel preview workers (WASM).
    pub fn export_parallel_init(&self) -> Vec<u8> {
        encode_preview_init_bytes(&self.own_roster, &self.opp_worlds, &self.cfg)
    }

    /// Export the next batch of independent `(i, j, w_idx)` Stage-2 cell-world tasks up to `max_sims`
    /// simulations across all worlds. Returns `None` once the preview search is complete.
    pub fn next_parallel_batch(&mut self, max_sims: u32) -> Option<Vec<PreviewCellTask>> {
        if self.final_solution.is_some() {
            return None;
        }
        let n = self.opp_configs.len();
        let nw = self.opp_worlds.len();
        let budget = u64::from(max_sims.max(1));
        let mut tasks = Vec::new();
        let mut batch_sims = 0u64;

        while self.final_solution.is_none() {
            while self.pending_idx < self.pending_cells.len() {
                let (i, j, target_iters, seed_salt) = self.pending_cells[self.pending_idx];
                self.pending_idx += 1;
                if self.eval_iters[i * n + j] >= target_iters {
                    continue;
                }
                let cseed = self.seed
                    ^ seed_salt
                    ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let p0 = self.own_configs[i].picked;
                let p1 = self.opp_configs[j].picked;
                for w_idx in 0..nw {
                    tasks.push(PreviewCellTask {
                        i,
                        j,
                        w_idx,
                        p0,
                        p1,
                        target_iters,
                        cseed,
                    });
                }
                batch_sims = batch_sims.saturating_add(u64::from(target_iters) * (nw as u64));
                if batch_sims >= budget {
                    return Some(tasks);
                }
            }
            if !tasks.is_empty() {
                return Some(tasks);
            }
            self.queue_next_stage();
        }
        None
    }

    /// Ingest completed `(i, j, w_idx, val)` cell-world results from external parallel workers.
    /// Returns `true` once [`Self::solution`] is ready.
    pub fn ingest_parallel_batch(&mut self, results: &[PreviewCellResult]) -> bool {
        if self.final_solution.is_some() {
            return true;
        }
        let n = self.opp_configs.len();
        for r in results {
            if r.w_idx < self.mats.len() && r.i * n + r.j < self.mats[r.w_idx].len() {
                self.mats[r.w_idx][r.i * n + r.j] = r.val;
                if self.eval_iters[r.i * n + r.j] < r.target_iters {
                    self.eval_iters[r.i * n + r.j] = r.target_iters;
                }
                self.stage2_sims = self.stage2_sims.saturating_add(u64::from(r.target_iters));
            }
        }
        if self.pending_idx >= self.pending_cells.len() {
            self.queue_next_stage();
        }
        self.final_solution.is_some()
    }
}

/// One independent Stage-2 `(i, j, w_idx)` task dispatched to an external preview worker.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PreviewCellTask {
    pub i: usize,
    pub j: usize,
    pub w_idx: usize,
    pub p0: [usize; 3],
    pub p1: [usize; 3],
    pub target_iters: u32,
    pub cseed: u64,
}

/// Result for one Stage-2 `(i, j, w_idx)` task returned by an external preview worker.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PreviewCellResult {
    pub i: usize,
    pub j: usize,
    pub w_idx: usize,
    pub target_iters: u32,
    pub val: f64,
}

/// Stateful per-worker Stage-2 preview evaluator holding pre-built `PreviewLut6x6` per world.
pub struct PreviewCellWorker {
    own_roster: [MonStatic; 6],
    opp_worlds: Vec<[MonStatic; 6]>,
    pluts: Vec<PreviewLut6x6>,
    leaf_kind: LeafKind,
}

impl PreviewCellWorker {
    pub fn from_init_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (own_roster, opp_worlds, leaf_kind) = decode_preview_init_bytes(bytes)?;
        let vnet_w: Option<Arc<VnetWeights>> = match leaf_kind {
            LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
            LeafKind::VnetAlt => get_global_vnet_alt_arc(),
            _ => None,
        };
        let vref = vnet_w.as_deref();
        let pluts: Vec<PreviewLut6x6> = opp_worlds
            .iter()
            .map(|opp_r| PreviewLut6x6::build(&own_roster, opp_r, vref))
            .collect();
        Ok(Self {
            own_roster,
            opp_worlds,
            pluts,
            leaf_kind,
        })
    }

    pub fn eval_batch(&self, tasks: &[PreviewCellTask]) -> Vec<PreviewCellResult> {
        let mut out = Vec::with_capacity(tasks.len());
        for t in tasks {
            let dcfg = IsDuctConfig {
                iterations: t.target_iters,
                max_tt_nodes: (t.target_iters as usize * 2).max(4096),
                leaf_kind: self.leaf_kind,
                bound_work_budget: 0,
                use_root_bayes_lp: false,
                ..IsDuctConfig::default()
            };
            let val = eval_stage2_cell_world_with_lut(
                &self.own_roster,
                &self.opp_worlds[t.w_idx],
                &self.pluts[t.w_idx],
                t.w_idx,
                t.p0,
                t.p1,
                &dcfg,
                t.cseed,
            );
            out.push(PreviewCellResult {
                i: t.i,
                j: t.j,
                w_idx: t.w_idx,
                target_iters: t.target_iters,
                val,
            });
        }
        out
    }
}

fn encode_preview_mon(b: &mut Vec<u8>, m: &MonStatic) {
    b.extend_from_slice(&m.stats_meta.to_le_bytes());
    b.extend_from_slice(&m.moves);
    b.push(m.species);
    b.push(m.item);
    b.push(m.hp_power);
    b.push(m.happiness);
}

fn decode_preview_mon(buf: &[u8], pos: &mut usize) -> Result<MonStatic, String> {
    if *pos + 16 > buf.len() {
        return Err("unexpected EOF decoding preview mon".to_string());
    }
    let stats_meta = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
    let moves = [buf[*pos + 8], buf[*pos + 9], buf[*pos + 10], buf[*pos + 11]];
    let species = buf[*pos + 12];
    let item = buf[*pos + 13];
    let hp_power = buf[*pos + 14];
    let happiness = buf[*pos + 15];
    *pos += 16;
    Ok(MonStatic {
        stats_meta,
        moves,
        species,
        item,
        hp_power,
        happiness,
    })
}

fn encode_preview_init_bytes(
    own_roster: &[MonStatic; 6],
    opp_worlds: &[([MonStatic; 6], f64)],
    cfg: &PreviewConfig,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(128 + opp_worlds.len() * 96);
    b.extend_from_slice(&0x4732_4350u32.to_le_bytes()); // magic "G2CP"
    let lk: u8 = match cfg.leaf_kind {
        LeafKind::PhysicsFast => 0,
        LeafKind::PhysicsBellman => 1,
        LeafKind::PhysicsAuto => 2,
        LeafKind::Vnet => 3,
        LeafKind::VnetAlt => 4,
        LeafKind::CfV8 => 5,
    };
    b.push(lk);
    b.extend_from_slice(&(opp_worlds.len() as u32).to_le_bytes());
    for m in own_roster {
        encode_preview_mon(&mut b, m);
    }
    for (opp_r, _) in opp_worlds {
        for m in opp_r {
            encode_preview_mon(&mut b, m);
        }
    }
    b
}

fn decode_preview_init_bytes(bytes: &[u8]) -> Result<([MonStatic; 6], Vec<[MonStatic; 6]>, LeafKind), String> {
    if bytes.len() < 9 {
        return Err("preview init blob too short".to_string());
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != 0x4732_4350 {
        return Err(format!("invalid preview init magic: {magic:#x}"));
    }
    let leaf_kind = match bytes[4] {
        0 => LeafKind::PhysicsFast,
        1 => LeafKind::PhysicsBellman,
        2 => LeafKind::PhysicsAuto,
        3 => LeafKind::Vnet,
        4 => LeafKind::VnetAlt,
        _ => LeafKind::CfV8,
    };
    let nw = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
    let mut pos = 9usize;
    let mut own_roster = [MonStatic::default(); 6];
    for m in &mut own_roster {
        *m = decode_preview_mon(bytes, &mut pos)?;
    }
    let mut opp_worlds = Vec::with_capacity(nw);
    for _ in 0..nw {
        let mut r = [MonStatic::default(); 6];
        for m in &mut r {
            *m = decode_preview_mon(bytes, &mut pos)?;
        }
        opp_worlds.push(r);
    }
    Ok((own_roster, opp_worlds, leaf_kind))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::synthesize_mon_static;
    use crate::leaf_net::{FIELD_FEATS, MON_FEATS};
    use gen2_castle_engine::dex_data::{
        move_from_name, species_from_name, ITEM_BERRYJUICE, ITEM_GOLDBERRY, ITEM_LEFTOVERS,
        ITEM_MIRACLEBERRY, ITEM_QUICKCLAW, ITEM_THICKCLUB,
    };

    fn sample_roster(seed_shift: usize) -> [MonStatic; 6] {
        let mk = |sp: &str, lv: u8, g: u8, it: u8, mvs: [&str; 4]| {
            synthesize_mon_static(
                species_from_name(sp).unwrap(),
                lv,
                g,
                it,
                [
                    move_from_name(mvs[0]).unwrap(),
                    move_from_name(mvs[1]).unwrap(),
                    move_from_name(mvs[2]).unwrap(),
                    move_from_name(mvs[3]).unwrap(),
                ],
                None,
                0xFFFF,
                None,
            )
        };
        let mut r = [
            mk("snorlax", 55, 1, ITEM_LEFTOVERS, ["bodyslam", "curse", "rest", "earthquake"]),
            mk("zapdos", 50, 0, ITEM_MIRACLEBERRY, ["thunder", "drillpeck", "rest", "sleeptalk"]),
            mk("marowak", 50, 1, ITEM_THICKCLUB, ["earthquake", "rockslide", "swordsdance", "bodyslam"]),
            mk("gengar", 50, 2, ITEM_BERRYJUICE, ["thunderbolt", "icepunch", "explosion", "destinybond"]),
            mk("starmie", 50, 0, ITEM_GOLDBERRY, ["surf", "psychic", "recover", "thunderwave"]),
            mk("raikou", 55, 0, ITEM_QUICKCLAW, ["thunderbolt", "crunch", "rest", "sleeptalk"]),
        ];
        r.rotate_left(seed_shift % 6);
        r
    }

    #[test]
    fn preview_lut_6x6_slice_is_0ulp_identical_to_direct_lut() {
        let own = sample_roster(0);
        let opp = sample_roster(2);
        let mut rng = FastRng::new(42);
        let d_mon = 28;
        let h1 = 48;
        let h2 = 24;
        let side_dim = 3 * d_mon + FIELD_FEATS;
        let mut nf = || ((rng.random(10_000) as f32 / 10_000.0) * 2.0 - 1.0) * 0.1;
        let w = VnetWeights::from_raw_with_dims(
            d_mon,
            h1,
            h2,
            MON_FEATS,
            FIELD_FEATS,
            0.8,
            3.0,
            (0..d_mon * MON_FEATS).map(|_| nf()).collect(),
            (0..d_mon).map(|_| nf()).collect(),
            (0..d_mon).map(|_| nf()).collect(),
            &(0..h1 * side_dim).map(|_| nf()).collect::<Vec<_>>(),
            &(0..h1 * side_dim).map(|_| nf()).collect::<Vec<_>>(),
            (0..h1).map(|_| nf()).collect(),
            (0..h2 * h1).map(|_| nf()).collect(),
            (0..h2).map(|_| nf()).collect(),
            (0..h2).map(|_| nf()).collect(),
            (0..side_dim).map(|_| nf()).collect(),
        )
        .unwrap();

        let plut = PreviewLut6x6::build(&own, &opp, Some(&w));
        let own_cfgs = legal_preview_configs(&own);
        let opp_cfgs = legal_preview_configs(&opp);
        // Snorlax (55) + Raikou (55) = 110 + 50 = 160 > 155 -> 4 illegal subsets (12 illegal configs)
        assert_eq!(own_cfgs.len(), 48);
        assert_eq!(opp_cfgs.len(), 48);

        for &i in &[0, 5, 17, 31, 47] {
            for &j in &[0, 9, 22, 38, 47] {
                let p0 = own_cfgs[i].picked;
                let p1 = opp_cfgs[j].picked;
                let t0 = [own[p0[0]], own[p0[1]], own[p0[2]]];
                let t1 = [opp[p1[0]], opp[p1[1]], opp[p1[2]]];
                let info = BattleStatic::new(t0, t1);
                let st = init_battle(&info, &mut FastRng::new(0));
                let direct_lut = VnetWorldLut::new_with_weights(&info, &w);
                let sliced_lut = plut.slice(p0, p1);
                let v_direct = eval_vnet_with_weights_lut(&st, &info, [7, 7], &w, Some(&direct_lut));
                let v_sliced = eval_vnet_with_weights_lut(&st, &info, [7, 7], &w, Some(&sliced_lut));
                assert_eq!(
                    v_direct.to_bits(),
                    v_sliced.to_bits(),
                    "0-ULP PreviewLut6x6 mismatch at ({i}, {j})"
                );
                let mut lut_buf = plut.alloc_scratch_lut();
                plut.slice_side0_into(p0, true, &mut lut_buf);
                let v_reuse = eval_stage1_cell_reuse(
                    &own,
                    &opp,
                    p0,
                    p1,
                    &plut,
                    &mut lut_buf,
                    true,
                    LeafKind::Vnet,
                    Some(&w),
                );
                assert_eq!(
                    v_direct.to_bits(),
                    v_reuse.to_bits(),
                    "0-ULP Stage-1 reuse mismatch at ({i}, {j})"
                );
                let v_s0_dir = eval_s0(&st, &info);
                let v_s0_reuse = eval_stage1_cell_reuse(
                    &own,
                    &opp,
                    p0,
                    p1,
                    &plut,
                    &mut lut_buf,
                    true,
                    LeafKind::PhysicsFast,
                    None,
                );
                assert_eq!(
                    v_s0_dir.to_bits(),
                    v_s0_reuse.to_bits(),
                    "0-ULP Stage-1 physics reuse mismatch at ({i}, {j})"
                );
            }
        }

        // Berserk Gene lead fallback 0-ULP check (triggers init_battle boost/confusion/item consume!)
        let mut own_bg = own;
        own_bg[0].item = gen2_castle_engine::dex_data::item_from_name("Berserk Gene").unwrap();
        let plut_bg = PreviewLut6x6::build(&own_bg, &opp, Some(&w));
        let mut lut_bg = plut_bg.alloc_scratch_lut();
        let p0_bg = own_cfgs[0].picked;
        plut_bg.slice_side0_into(p0_bg, true, &mut lut_bg);
        for &j in &[0, 9, 22] {
            let p1 = opp_cfgs[j].picked;
            let t0 = [own_bg[p0_bg[0]], own_bg[p0_bg[1]], own_bg[p0_bg[2]]];
            let t1 = [opp[p1[0]], opp[p1[1]], opp[p1[2]]];
            let info = BattleStatic::new(t0, t1);
            let st = init_battle(&info, &mut FastRng::new(0));
            let dir_lut = VnetWorldLut::new_with_weights(&info, &w);
            let v_dir = eval_vnet_with_weights_lut(&st, &info, [7, 7], &w, Some(&dir_lut));
            let v_reuse = eval_stage1_cell_reuse(
                &own_bg,
                &opp,
                p0_bg,
                p1,
                &plut_bg,
                &mut lut_bg,
                true,
                LeafKind::Vnet,
                Some(&w),
            );
            assert_eq!(
                v_dir.to_bits(),
                v_reuse.to_bits(),
                "0-ULP Berserk Gene Stage-1 reuse mismatch at j={j}"
            );
        }
    }

    #[test]
    fn large_matrix_lp_solves_rps_and_random_60x60() {
        let rps = [0.5, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.5];
        let sol = solve_large_matrix_game(&rps, 3, 3);
        assert!((sol.value - 0.5).abs() < 1e-9);
        assert!((sol.v_hi - sol.v_lo) < 1e-9);
        for &p in &sol.row_strat {
            assert!((p - 1.0 / 3.0).abs() < 1e-6);
        }

        let mut rng = FastRng::new(7777);
        let m = 48;
        let n = 48;
        let mat: Vec<f64> = (0..m * n).map(|_| rng.random(1000) as f64 / 1000.0).collect();
        let s60 = solve_large_matrix_game(&mat, m, n);
        assert!(
            s60.v_hi - s60.v_lo < 1e-6,
            "48x48 LP duality gap too wide: {}",
            s60.v_hi - s60.v_lo
        );
    }

    #[test]
    fn solve_preview_stage1_and_stage2_produce_valid_opp_ev60() {
        let own = sample_roster(0);
        let opp = sample_roster(1);
        let cfg = PreviewConfig {
            leaf_kind: LeafKind::PhysicsFast,
            k_worlds: 1,
            stage2_iters: 64,
            stage2_top_k: 6,
            do_guard_rounds: 1,
            ..PreviewConfig::default()
        };
        let sol = solve_preview(&own, &[(opp, 1.0)], &cfg, 12345);
        assert!(sol.stage2_sims > 0);
        assert!(sol.v_lo <= sol.v_hi + 1e-9);
        let lv_sum: u16 = sol.chosen_pick.picked.iter().map(|&s| own[s].level() as u16).sum();
        assert!(lv_sum <= 155);
        for oc in &sol.opp_configs {
            let ev = sol.opp_ev60[oc.cfg_idx];
            assert!((0.0..=1.0).contains(&ev), "opp_ev60 out of range: {ev}");
        }
    }
}
