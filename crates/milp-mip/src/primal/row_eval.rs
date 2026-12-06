//! Incremental `i128` row-activity and weighted-penalty evaluator for LP-free walks.

use milp_core::domain;
use milp_core::model::{column, problem};

use crate::primal;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightCapAction {
    Retained,
    Halved,
}

#[derive(Clone, Copy)]
pub(crate) struct WeightBumpOutcome {
    pub(crate) cap_action: WeightCapAction,
    pub(crate) reads: u64,
}

struct RowMatrixTables {
    bounds: Vec<(Option<i128>, Option<i128>)>,
    col_rows: Vec<Vec<(usize, i64)>>,
    row_cols: Vec<Vec<(usize, i64)>>,
}

struct RowViolationState {
    activities: Vec<i128>,
    weights: Vec<u64>,
    viol_count: usize,
    penalty: u128,
}

struct BrokenRowTracker {
    rows: Vec<usize>,
    pos: Vec<Option<usize>>,
}

/// Incremental `i128` row-activity and weighted-penalty evaluator shared across LP-free rounding
/// and local-search walks.
pub(crate) struct IncrementalRows {
    matrix: RowMatrixTables,
    state: RowViolationState,
    broken: BrokenRowTracker,
    setup_nnz: u64,
}

impl IncrementalRows {
    pub(crate) fn new(
        problem: &problem::MipProblem,
        values: &[i64],
        cutoff_row: Option<(&[(column::Id, i64)], i128)>,
    ) -> Self {
        Self::with_mode(
            problem,
            values,
            cutoff_row,
            primal::JumpRowMode::WidenedContinuous,
        )
    }

    pub(crate) fn with_mode(
        problem: &problem::MipProblem,
        values: &[i64],
        cutoff_row: Option<(&[(column::Id, i64)], i128)>,
        row_mode: primal::JumpRowMode,
    ) -> Self {
        let num_cols = problem.columns().len();
        let num_model_rows = problem.rows().len();
        let total_rows = num_model_rows.saturating_add(usize::from(cutoff_row.is_some()));
        let mut activities = Vec::with_capacity(total_rows);
        let mut bounds = Vec::with_capacity(total_rows);
        let mut col_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
        let mut row_cols: Vec<Vec<(usize, i64)>> = Vec::with_capacity(total_rows);
        let mut setup_nnz = 0_u64;

        for (r_idx, (_, r_def)) in problem.rows().iter().enumerate() {
            if row_mode == primal::JumpRowMode::PureIntegerRows
                && r_def.terms().iter().any(|(col, coeff)| {
                    *coeff != 0
                        && problem
                            .columns()
                            .get(*col)
                            .is_some_and(|c| c.integrality() != column::Integrality::Integer)
                })
            {
                activities.push(0);
                bounds.push((None, None));
                row_cols.push(Vec::new());
                continue;
            }
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            let mut r_terms = Vec::new();
            for &(col, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let track_col = row_mode == primal::JumpRowMode::UnwidenedAllColumns
                    || problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if track_col {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                    r_terms.push((col.slot(), coeff));
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, term_hi) = primal::continuous_term_range(
                        i128::from(coeff),
                        col_def.lower(),
                        col_def.upper(),
                    );
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, term_hi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let (lo, hi) = r_def.bounds();
            let (eff_lo, eff_hi) = match row_mode {
                primal::JumpRowMode::WidenedContinuous => {
                    let e_lo = match (lo, cont_max) {
                        (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
                        _ => None,
                    };
                    let e_hi = match (hi, cont_min) {
                        (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
                        _ => None,
                    };
                    (e_lo, e_hi)
                }
                primal::JumpRowMode::UnwidenedAllColumns | primal::JumpRowMode::PureIntegerRows => {
                    (lo.map(i128::from), hi.map(i128::from))
                }
            };
            activities.push(act);
            bounds.push((eff_lo, eff_hi));
            row_cols.push(r_terms);
        }

        if let Some((terms, rhs)) = cutoff_row {
            let r_idx = num_model_rows;
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut r_terms = Vec::new();
            for &(col, coeff) in terms {
                if coeff == 0 {
                    continue;
                }
                let track_col = row_mode == primal::JumpRowMode::UnwidenedAllColumns
                    || problem
                        .columns()
                        .get(col)
                        .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if track_col {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                    r_terms.push((col.slot(), coeff));
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, _) = primal::continuous_term_range(
                        i128::from(coeff),
                        col_def.lower(),
                        col_def.upper(),
                    );
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let eff_hi = match row_mode {
                primal::JumpRowMode::WidenedContinuous => cont_min.map(|cm| rhs.saturating_sub(cm)),
                primal::JumpRowMode::UnwidenedAllColumns | primal::JumpRowMode::PureIntegerRows => {
                    Some(rhs)
                }
            };
            activities.push(act);
            bounds.push((None, eff_hi));
            row_cols.push(r_terms);
        }

        let weights = vec![1_u64; total_rows];
        let mut viol_count = 0_usize;
        let mut penalty = 0_u128;
        let mut broken_rows = Vec::new();
        let mut broken_pos = vec![None; total_rows];
        for (idx, (&act, &b)) in activities.iter().zip(bounds.iter()).enumerate() {
            let v = Self::viol_for(act, b);
            if v > 0 {
                if let Some(bp) = broken_pos.get_mut(idx) {
                    *bp = Some(broken_rows.len());
                }
                broken_rows.push(idx);
                viol_count = viol_count.saturating_add(1);
                let w = weights.get(idx).copied().unwrap_or(1);
                let capped = v.min(primal::JUMP_LARGEST_VIOL);
                penalty = penalty.saturating_add(
                    u128::try_from(capped)
                        .unwrap_or(0)
                        .saturating_mul(u128::from(w)),
                );
            }
        }

        Self {
            matrix: RowMatrixTables {
                bounds,
                col_rows,
                row_cols,
            },
            state: RowViolationState {
                activities,
                weights,
                viol_count,
                penalty,
            },
            broken: BrokenRowTracker {
                rows: broken_rows,
                pos: broken_pos,
            },
            setup_nnz,
        }
    }

    pub(crate) fn viol_for(act: i128, b: (Option<i128>, Option<i128>)) -> i128 {
        let mut viol = 0_i128;
        if let Some(lo) = b.0
            && act < lo
        {
            viol = viol.saturating_add(lo - act);
        }
        if let Some(hi) = b.1
            && act > hi
        {
            viol = viol.saturating_add(act - hi);
        }

        viol
    }

    pub(crate) const fn setup_nnz(&self) -> u64 {
        self.setup_nnz
    }

    pub(crate) const fn viol_count(&self) -> usize {
        self.state.viol_count
    }

    pub(crate) const fn penalty(&self) -> u128 {
        self.state.penalty
    }

    pub(crate) fn broken_rows(&self) -> &[usize] {
        &self.broken.rows
    }

    pub(crate) fn col_rows(&self, col_slot: usize) -> Option<&[(usize, i64)]> {
        self.matrix.col_rows.get(col_slot).map(Vec::as_slice)
    }

    pub(crate) fn row_cols(&self, row_idx: usize) -> Option<&[(usize, i64)]> {
        self.matrix.row_cols.get(row_idx).map(Vec::as_slice)
    }

    pub(crate) fn bounds_at(&self, row_idx: usize) -> (Option<i128>, Option<i128>) {
        self.matrix
            .bounds
            .get(row_idx)
            .copied()
            .unwrap_or((None, None))
    }

    pub(crate) fn weight_at(&self, row_idx: usize) -> u64 {
        self.state.weights.get(row_idx).copied().unwrap_or(1)
    }

    pub(crate) fn activity_at(&self, idx: usize) -> i128 {
        self.state.activities.get(idx).copied().unwrap_or(0)
    }

    pub(crate) fn lower_at(&self, idx: usize) -> Option<i128> {
        self.matrix.bounds.get(idx).and_then(|b| b.0)
    }

    pub(crate) fn row_violation_at(&self, idx: usize) -> i128 {
        let act = self.state.activities.get(idx).copied().unwrap_or(0);
        let b = self.matrix.bounds.get(idx).copied().unwrap_or((None, None));
        Self::viol_for(act, b)
    }

    pub(crate) fn eval_move(&self, col_slot: usize, cur: i64, cand: i64) -> (usize, u128, u64) {
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return (self.state.viol_count, self.state.penalty, 0);
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut next_viols = self.state.viol_count;
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let old_act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                next_viols = next_viols.saturating_sub(1);
            } else if old_v == 0 && new_v > 0 {
                next_viols = next_viols.saturating_add(1);
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(primal::JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(primal::JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        let next_p = self
            .state
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
        let deg = u64::try_from(adj.len()).unwrap_or(1);

        (next_viols, next_p, deg)
    }

    pub(crate) fn apply_move(&mut self, values: &mut [i64], col_slot: usize, cand: i64) {
        let cur = values.get(col_slot).copied().unwrap_or(0);
        if cur == cand {
            return;
        }
        if let Some(slot) = values.get_mut(col_slot) {
            *slot = cand;
        }
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return;
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let Some(act_slot) = self.state.activities.get_mut(r_idx) else {
                continue;
            };
            let old_act = *act_slot;
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            *act_slot = new_act;
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                self.state.viol_count = self.state.viol_count.saturating_sub(1);
                if let Some(pos) = self.broken.pos.get_mut(r_idx).and_then(Option::take) {
                    let last_idx = self.broken.rows.len().saturating_sub(1);
                    let swapped = self.broken.rows.get(last_idx).copied();
                    self.broken.rows.swap_remove(pos);
                    if pos != last_idx
                        && let Some(moved_r) = swapped
                        && let Some(mp) = self.broken.pos.get_mut(moved_r)
                    {
                        *mp = Some(pos);
                    }
                }
            } else if old_v == 0 && new_v > 0 {
                self.state.viol_count = self.state.viol_count.saturating_add(1);
                if self.broken.pos.get(r_idx).copied().flatten().is_none() {
                    if let Some(bp) = self.broken.pos.get_mut(r_idx) {
                        *bp = Some(self.broken.rows.len());
                    }
                    self.broken.rows.push(r_idx);
                }
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(primal::JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(primal::JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.state.penalty = self
            .state
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
    }

    pub(crate) fn bump_broken_weights(&mut self, weight_cap: u64) -> WeightBumpOutcome {
        let mut hit_cap = WeightCapAction::Retained;
        let mut reads = 0_u64;
        for &r_idx in &self.broken.rows {
            let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let b = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let v = Self::viol_for(act, b);
            if v == 0 || v > primal::JUMP_LARGEST_VIOL {
                continue;
            }
            if let Some(w) = self.state.weights.get_mut(r_idx) {
                *w = w.saturating_add(1);
                if *w >= weight_cap {
                    hit_cap = WeightCapAction::Halved;
                }
            }
            self.state.penalty = self
                .state
                .penalty
                .saturating_add(u128::try_from(v).unwrap_or(0));
            reads = reads.saturating_add(
                u64::try_from(self.matrix.row_cols.get(r_idx).map_or(0, Vec::len)).unwrap_or(1),
            );
        }
        if hit_cap == WeightCapAction::Halved {
            for w in &mut self.state.weights {
                *w = w.div_ceil(2).max(1);
            }
            let mut penalty = 0_u128;
            for &r_idx in &self.broken.rows {
                let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
                let b = self
                    .matrix
                    .bounds
                    .get(r_idx)
                    .copied()
                    .unwrap_or((None, None));
                let v = Self::viol_for(act, b);
                if v > 0 {
                    let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
                    let capped = v.min(primal::JUMP_LARGEST_VIOL);
                    penalty = penalty
                        .saturating_add(u128::try_from(capped).unwrap_or(0).saturating_mul(w));
                }
            }
            self.state.penalty = penalty;
            reads = reads.saturating_add(u64::try_from(self.state.activities.len()).unwrap_or(1));
        }

        WeightBumpOutcome {
            cap_action: hit_cap,
            reads: reads.max(1),
        }
    }

    pub(crate) fn bump_violated_weights(&mut self, weight_cap: u64) -> u64 {
        let mut hit_cap = WeightCapAction::Retained;
        for (r_idx, (&act, &b)) in self
            .state
            .activities
            .iter()
            .zip(self.matrix.bounds.iter())
            .enumerate()
        {
            if Self::viol_for(act, b) > 0
                && let Some(w) = self.state.weights.get_mut(r_idx)
            {
                *w = w.saturating_add(1);
                if *w >= weight_cap {
                    hit_cap = WeightCapAction::Halved;
                }
            }
        }
        if hit_cap == WeightCapAction::Halved {
            for w in &mut self.state.weights {
                *w = w.div_ceil(2).max(1);
            }
        }
        let mut penalty = 0_u128;
        for (r_idx, (&act, &b)) in self
            .state
            .activities
            .iter()
            .zip(self.matrix.bounds.iter())
            .enumerate()
        {
            let v = Self::viol_for(act, b);
            if v > 0 {
                let w = u128::from(self.state.weights.get(r_idx).copied().unwrap_or(1));
                penalty = penalty.saturating_add(
                    u128::try_from(v.min(primal::JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.state.penalty = penalty;

        u64::try_from(self.state.activities.len()).unwrap_or(1)
    }

    pub(crate) fn push_critical_trials(
        &self,
        col_slot: usize,
        cur: i64,
        box_b: domain::Bounds,
        trials: &mut Vec<i64>,
        max_trials: usize,
    ) {
        let Some(adj) = self.matrix.col_rows.get(col_slot) else {
            return;
        };
        for &(r_idx, coeff) in adj {
            if trials.len() >= max_trials {
                break;
            }
            if coeff == 0 {
                continue;
            }
            let act = self.state.activities.get(r_idx).copied().unwrap_or(0);
            let (lo, hi) = self
                .matrix
                .bounds
                .get(r_idx)
                .copied()
                .unwrap_or((None, None));
            let c128 = i128::from(coeff);
            let abs_c = c128.abs();
            let mut delta_opt: Option<i128> = None;
            if let Some(l) = lo
                && act < l
            {
                let step = (l - act).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { step } else { -step });
            } else if let Some(h) = hi
                && act > h
            {
                let step = (act - h).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { -step } else { step });
            }
            if let Some(delta) = delta_opt
                && let Some(raw) = i128::from(cur).checked_add(delta)
            {
                let clamped = raw.clamp(i128::from(box_b.lower()), i128::from(box_b.upper()));
                if let Ok(cand) = i64::try_from(clamped)
                    && cand != cur
                    && !trials.contains(&cand)
                {
                    trials.push(cand);
                }
            }
        }
    }
}
