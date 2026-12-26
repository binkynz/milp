//! General multi-term LP equality aggregation (`k >= 2`).
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::clock;

use crate::model::column;
use crate::presolve::{self, singletons, working};
use crate::session;

mod pivot;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PivotFreedom {
    ImpliedFree,
    BoundedDoubleton,
}

#[derive(Clone, Copy)]
struct PivotCandidate {
    is_non_unit: bool,
    not_doubly_free: bool,
    worst_fill: usize,
    abs_coeff: u64,
    col: u32,
    coeff: i64,
    freedom: PivotFreedom,
}

struct EqualityPivot<'a> {
    row_idx: usize,
    rhs: i64,
    row_terms: &'a [(u32, i64)],
    elim: (u32, i64),
    freedom: PivotFreedom,
    config: presolve::PresolveConfig,
    remaining_fill_budget: usize,
    limits: GrowthLimits,
}

/// How far the substitutions of one pass may grow the matrix, from what it held before them.
#[derive(Clone, Copy)]
struct GrowthLimits {
    /// Nonzeros all of them may add together.
    fill: usize,
    /// Largest coefficient magnitude the pass started with.
    max_abs: i128,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PivotOutcome {
    Eliminated { added_nnz: usize, prop_ops: u64 },
    Kept { scanned_ops: u64 },
    Infeasible,
}

struct MergeResult {
    entries: Vec<(u32, i128)>,
    deg_deltas: Vec<(u32, i8)>,
    inserted_cols: Vec<u32>,
    old_live_len: usize,
    old_max_abs: i128,
}

impl working::Working {
    pub(super) fn aggregate_equalities(
        &mut self,
        config: presolve::PresolveConfig,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<working::WorkingStatus, session::InvariantError> {
        let mut cumulative_added_nnz = 0_usize;
        // Read off the matrix once a pivot asks: most models that keep an equality have none.
        let mut limits = None;
        let mut row_terms: Vec<(u32, i64)> = Vec::new();
        let mut candidates: Vec<PivotCandidate> = Vec::new();
        for r_idx in 0..self.rows.len() {
            if let Err(status) = working::tick(cancel, clock) {
                return Ok(status);
            }
            let Some(rhs) = self.load_equality(r_idx, &mut row_terms, clock) else {
                continue;
            };
            self.rank_pivots(&row_terms, rhs, &mut candidates)?;
            if candidates.is_empty() {
                continue;
            }
            let limits = *limits.get_or_insert_with(|| self.growth_limits(clock));
            let remaining_fill_budget = limits.fill.saturating_sub(cumulative_added_nnz);
            for &cand in &candidates {
                let pivot = EqualityPivot {
                    row_idx: r_idx,
                    rhs,
                    row_terms: &row_terms,
                    elim: (cand.col, cand.coeff),
                    freedom: cand.freedom,
                    config,
                    remaining_fill_budget,
                    limits,
                };
                match self.substitute_equality_pivot(pivot)? {
                    PivotOutcome::Eliminated {
                        added_nnz,
                        prop_ops,
                    } => {
                        cumulative_added_nnz = cumulative_added_nnz.saturating_add(added_nnz);
                        if prop_ops > 0 {
                            clock.record(clock::CounterFamily::Propagation, prop_ops);
                        }
                        break;
                    }
                    PivotOutcome::Kept { scanned_ops } => {
                        if scanned_ops > 0 {
                            clock.record(clock::CounterFamily::Scan, scanned_ops);
                        }
                    }
                    PivotOutcome::Infeasible => {
                        return Ok(working::WorkingStatus::Infeasible);
                    }
                }
            }
        }
        Ok(working::WorkingStatus::Ready)
    }

    /// Reads the live terms of row `r_idx` in column order and gives its right-hand side, `None`
    /// where it is not an equality over two or more live columns.
    fn load_equality(
        &self,
        r_idx: usize,
        row_terms: &mut Vec<(u32, i64)>,
        clock: &mut clock::DetClock,
    ) -> Option<i64> {
        let row = self.rows.get(r_idx)?;
        if !row.status.is_alive() {
            return None;
        }
        let rhs = row.lower?;
        if row.upper? != rhs || row.entries.len() < 2 {
            return None;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row.entries.len()).unwrap_or(u64::MAX),
        );
        row_terms.clear();
        row_terms.extend(
            row.entries
                .iter()
                .copied()
                .filter(|&entry| is_live(&self.cols, entry)),
        );
        if row_terms.len() < 2 {
            return None;
        }
        if !row_terms.is_sorted_by(|a, b| a.0 < b.0) {
            row_terms.sort_unstable_by_key(|&(c, _)| c);
        }
        Some(rhs)
    }

    /// Fills `candidates` with the columns an equality may eliminate, the most promising first.
    fn rank_pivots(
        &self,
        row_terms: &[(u32, i64)],
        rhs: i64,
        candidates: &mut Vec<PivotCandidate>,
    ) -> Result<(), session::InvariantError> {
        let activity_summary = singletons::RowActivitySummary::of(row_terms, &self.cols);
        candidates.clear();
        for &(e_u32, a_e) in row_terms {
            let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
                continue;
            };
            if !col_e.status.is_alive() || !self.costs_divide(e_u32 as usize, a_e)? {
                continue;
            }
            let is_doubly_free =
                col_e.steering.lower.is_steering() && col_e.steering.upper.is_steering();
            let is_implied_free = is_doubly_free
                || activity_summary
                    .as_ref()
                    .is_some_and(|sum| sum.is_col_implied_free_in_eq(col_e, a_e, rhs));
            let freedom = if is_implied_free {
                PivotFreedom::ImpliedFree
            } else if row_terms.len() == 2 && self.is_single_objective() {
                PivotFreedom::BoundedDoubleton
            } else {
                continue;
            };
            let c_deg = self.col_deg.get(e_u32 as usize).copied().unwrap_or(0) as usize;
            let worst_fill = (row_terms.len() - 1).saturating_mul(c_deg.saturating_sub(1));
            candidates.push(PivotCandidate {
                is_non_unit: a_e.abs() != 1,
                not_doubly_free: !is_doubly_free,
                worst_fill,
                abs_coeff: a_e.unsigned_abs(),
                col: e_u32,
                coeff: a_e,
                freedom,
            });
        }
        candidates.sort_unstable_by_key(|cand| {
            (
                cand.is_non_unit,
                cand.not_doubly_free,
                cand.worst_fill,
                cand.abs_coeff,
                cand.col,
            )
        });
        Ok(())
    }

    /// Whether `coeff` divides the column's cost in every objective.
    fn costs_divide(&self, col: usize, coeff: i64) -> Result<bool, session::InvariantError> {
        if coeff.unsigned_abs() == 1 {
            return Ok(true);
        }
        for obj_idx in 0..self.num_objectives() {
            let cost = self.col_cost(obj_idx, col)?;
            if cost != 0 && cost % i128::from(coeff) != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn growth_limits(&self, clock: &mut clock::DetClock) -> GrowthLimits {
        let mut nonzeros = 0_usize;
        let mut max_abs = 1_i128;
        for row in self.rows.iter().filter(|row| row.status.is_alive()) {
            nonzeros = nonzeros.saturating_add(row.entries.len());
            for &(_, coeff) in &row.entries {
                max_abs = max_abs.max(i128::from(coeff).abs());
            }
        }
        clock.record_scan(self.rows.len().saturating_add(nonzeros));
        GrowthLimits {
            fill: nonzeros / 4,
            max_abs,
        }
    }
}

impl MergeResult {
    /// An entry the row already had, now `new_val`.
    fn keep(&mut self, col: u32, old: i64, new_val: i128) {
        self.count_old(old);
        if new_val != 0 {
            self.entries.push((col, new_val));
        } else {
            self.deg_deltas.push((col, -1));
        }
    }

    fn insert(&mut self, col: u32, new_val: i128) {
        if new_val != 0 {
            self.entries.push((col, new_val));
            self.deg_deltas.push((col, 1));
            self.inserted_cols.push(col);
        }
    }

    fn count_old(&mut self, old: i64) {
        self.old_live_len = self.old_live_len.saturating_add(1);
        self.old_max_abs = self.old_max_abs.max(i128::from(old).abs());
    }
}

fn is_live(cols: &[working::ColState], (col, coeff): (u32, i64)) -> bool {
    coeff != 0
        && cols
            .get(col as usize)
            .is_some_and(|col| col.status.is_alive())
}

/// `m_e · r2 − mult_r · row_terms` over the live columns but `elim_col`.
fn merge_row_entries(
    r2_entries: &[(u32, i64)],
    row_terms: &[(u32, i64)],
    elim_col: u32,
    (m_e, mult_r): (i128, i128),
    cols: &[working::ColState],
) -> Option<MergeResult> {
    let mut merged = MergeResult {
        entries: Vec::with_capacity(r2_entries.len().saturating_add(row_terms.len())),
        deg_deltas: Vec::new(),
        inserted_cols: Vec::new(),
        old_live_len: 0,
        old_max_abs: 0,
    };
    let mut i = 0_usize;
    let mut j = 0_usize;
    loop {
        while let Some(&(c, a)) = r2_entries.get(i) {
            let live = is_live(cols, (c, a));
            if live && c != elim_col {
                break;
            }
            if live {
                merged.count_old(a);
            }
            i += 1;
        }
        while let Some(&(c, a)) = row_terms.get(j) {
            if c != elim_col && is_live(cols, (c, a)) {
                break;
            }
            j += 1;
        }

        let left = r2_entries.get(i).copied();
        let right = row_terms.get(j).copied();
        let order = match (left, right) {
            (None, None) => return Some(merged),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (Some((c_i, _)), Some((c_j, _))) => c_i.cmp(&c_j),
        };
        let (c_i, b_i) = left.unwrap_or_default();
        let (c_j, a_j) = right.unwrap_or_default();
        match order {
            Ordering::Less => {
                merged.keep(c_i, b_i, m_e.checked_mul(i128::from(b_i))?);
                i += 1;
            }
            Ordering::Greater => {
                let new_val = mult_r.checked_mul(i128::from(a_j))?.checked_neg()?;
                merged.insert(c_j, new_val);
                j += 1;
            }
            Ordering::Equal => {
                let lhs = m_e.checked_mul(i128::from(b_i))?;
                let sub = mult_r.checked_mul(i128::from(a_j))?;
                merged.keep(c_i, b_i, lhs.checked_sub(sub)?);
                i += 1;
                j += 1;
            }
        }
    }
}

fn transfer_doubleton_bounds_scaled(
    col_e: working::ColState,
    mut col_k: working::ColState,
    abs_e: i128,
    c: i128,
    d: i128,
    new_k_cost: i128,
) -> Option<working::ColState> {
    if !col_e.steering.lower.is_steering() {
        let bound = abs_e.checked_mul(i128::from(col_e.lower))?.checked_sub(d)?;
        if c > 0 {
            if col_k.steering.lower.is_steering() || c.checked_mul(i128::from(col_k.lower))? < bound
            {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                col_k.raise_lower(i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.upper.is_steering() || c.checked_mul(i128::from(col_k.upper))? < bound
            {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                col_k.cut_upper(i64::try_from(q).ok()?);
            }
        }
    }
    if !col_e.steering.upper.is_steering() {
        let bound = abs_e.checked_mul(i128::from(col_e.upper))?.checked_sub(d)?;
        if c > 0 {
            if col_k.steering.upper.is_steering() || c.checked_mul(i128::from(col_k.upper))? > bound
            {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                col_k.cut_upper(i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.lower.is_steering() || c.checked_mul(i128::from(col_k.lower))? > bound
            {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                col_k.raise_lower(i64::try_from(q).ok()?);
            }
        }
    }
    if !col_k.steering.lower.is_steering()
        && !col_k.steering.upper.is_steering()
        && col_k.lower > col_k.upper
    {
        col_k.cost = new_k_cost;
        return Some(col_k);
    }
    if keep_steered_strict(&mut col_k) == working::StrictBounds::Infeasible {
        return None;
    }
    col_k.cost = new_k_cost;
    Some(col_k)
}

pub(super) fn keep_steered_strict(col: &mut working::ColState) -> working::StrictBounds {
    if col.steering.lower.is_steering() && col.upper <= col.lower {
        col.lower = col
            .upper
            .saturating_sub(1 << 20)
            .max(-column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return working::StrictBounds::Infeasible;
        }
    }
    if col.steering.upper.is_steering() && col.lower >= col.upper {
        col.upper = col.lower.saturating_add(1 << 20).min(column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return working::StrictBounds::Infeasible;
        }
    }
    working::StrictBounds::Valid
}
