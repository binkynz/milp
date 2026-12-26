//! Equality pivot substitution and row-merge application for LP aggregation.

use milp_exact::integer;

use crate::model::{column, term};
use crate::presolve::{self, singletons, working};
use crate::session;

/// Why a pivot is not applied.
enum Stop {
    /// It would grow the matrix, a value or a bound too far, so the row keeps its column.
    Kept,
    Infeasible,
    Fault(session::InvariantError),
}

impl From<session::InvariantError> for Stop {
    fn from(fault: session::InvariantError) -> Stop {
        Stop::Fault(fault)
    }
}

impl From<working::Rejected> for Stop {
    fn from(_: working::Rejected) -> Stop {
        Stop::Kept
    }
}

/// Everything one substitution changes, worked out before anything is.
struct Plan {
    substitution: singletons::Substitution,
    terms: Vec<(u32, term::Coefficient)>,
    objectives: singletons::ObjectiveShift,
    /// The other column of a bounded doubleton with the bounds it takes over.
    partner: Option<(u32, working::ColState)>,
    edits: Vec<RowEdit>,
    added_nnz: usize,
    prop_ops: u64,
}

struct RowEdit {
    r2_u32: u32,
    lower: Option<i64>,
    upper: Option<i64>,
    entries: Vec<(u32, i64)>,
    deg_deltas: Vec<(u32, i8)>,
    inserted_cols: Vec<u32>,
    old_live_len: usize,
}

impl super::EqualityPivot<'_> {
    fn max_multiplier(&self) -> i128 {
        i128::from(self.config.aggr_max_pivot_mult.max(1))
    }

    /// The multipliers of a row holding `coeff_e` on the eliminated column and of the pivot row
    /// that cancel it, `None` where either is too large.
    fn multipliers(&self, coeff_e: i64, pivot_max_abs: i128) -> Option<(i128, i128)> {
        let (_, a_e) = self.elim;
        let max_mult = self.max_multiplier();
        let g = integer::gcd_u64(a_e.unsigned_abs(), coeff_e.unsigned_abs());
        let m_e = i128::from(a_e.unsigned_abs().checked_div(g)?);
        if m_e > max_mult {
            return None;
        }
        let m_2 = i128::from(coeff_e) / i128::from(g);
        let mult_r = i128::from(a_e.signum()).checked_mul(m_2)?;
        if mult_r.abs() > max_mult && (m_e > 1 || pivot_max_abs > i128::from(a_e).abs()) {
            return None;
        }
        Some((m_e, mult_r))
    }
}

impl working::Working {
    pub(super) fn substitute_equality_pivot(
        &mut self,
        pivot: super::EqualityPivot<'_>,
    ) -> Result<super::PivotOutcome, session::InvariantError> {
        let mut scanned_ops = 0_u64;
        match self.plan_substitution(&pivot, &mut scanned_ops) {
            Ok(plan) => Ok(self.apply_plan(&pivot, plan)),
            Err(Stop::Kept) => Ok(super::PivotOutcome::Kept { scanned_ops }),
            Err(Stop::Infeasible) => Ok(super::PivotOutcome::Infeasible),
            Err(Stop::Fault(fault)) => Err(fault),
        }
    }

    fn plan_substitution(
        &self,
        pivot: &super::EqualityPivot<'_>,
        scanned_ops: &mut u64,
    ) -> Result<Plan, Stop> {
        let row_terms = pivot.row_terms;
        let (e_u32, a_e) = pivot.elim;
        let r_u32 = u32::try_from(pivot.row_idx).map_err(|_| Stop::Kept)?;
        let col_e = *self.cols.get(e_u32 as usize).ok_or(Stop::Kept)?;
        if !col_e.status.is_alive() || a_e == 0 {
            return Err(Stop::Kept);
        }

        let mut terms = Vec::with_capacity(row_terms.len().saturating_sub(1));
        let mut pivot_max_abs = i128::from(a_e).abs();
        for &(k_u32, a_k) in row_terms.iter().filter(|&&(k_u32, _)| k_u32 != e_u32) {
            *scanned_ops = scanned_ops.saturating_add(1);
            let k_col = self.cols.get(k_u32 as usize).ok_or(Stop::Kept)?;
            if !k_col.status.is_alive() {
                return Err(Stop::Kept);
            }
            let coeff_k = term::Coefficient::try_from(a_k).map_err(|_| Stop::Kept)?;
            pivot_max_abs = pivot_max_abs.max(i128::from(a_k).abs());
            terms.push((k_u32, coeff_k));
        }
        let substitution = singletons::Substitution {
            col: e_u32,
            row: r_u32,
            row_side: presolve::RowRestSide::Lower,
            coeff: a_e,
            rhs: pivot.rhs,
        };
        let objectives = self
            .shift_objectives(substitution, &terms, scanned_ops)?
            .ok_or(Stop::Kept)?;
        let partner = match pivot.freedom {
            super::PivotFreedom::ImpliedFree => None,
            super::PivotFreedom::BoundedDoubleton => {
                Some(self.plan_partner(pivot, col_e, &objectives)?)
            }
        };

        let e_rows = self.col_rows.get(e_u32 as usize).ok_or(Stop::Kept)?;
        *scanned_ops = scanned_ops.saturating_add(u64::try_from(e_rows.len()).unwrap_or(u64::MAX));
        let mut edits = Vec::new();
        let mut net_fill = -(isize::try_from(row_terms.len()).unwrap_or(isize::MAX));
        let mut prop_ops = u64::try_from(row_terms.len()).unwrap_or(u64::MAX);
        for &r2_u32 in e_rows.iter().filter(|&&r2_u32| r2_u32 != r_u32) {
            let Some(r2) = self.rows.get(r2_u32 as usize) else {
                continue;
            };
            let coeff_e = match r2.coefficient(e_u32) {
                Some(coeff_e) if coeff_e != 0 && r2.status.is_alive() => coeff_e,
                _ => continue,
            };
            *scanned_ops = scanned_ops.saturating_add(
                u64::try_from(r2.entries.len().saturating_add(row_terms.len())).unwrap_or(u64::MAX),
            );
            let edit = self.plan_row_edit(
                pivot,
                (r2_u32, r2, coeff_e),
                pivot_max_abs,
                partner.as_ref(),
            )?;
            let delta_len = isize::try_from(edit.entries.len()).unwrap_or(isize::MAX)
                - isize::try_from(edit.old_live_len).unwrap_or(isize::MAX);
            net_fill = net_fill.saturating_add(delta_len);
            prop_ops = prop_ops.saturating_add(
                u64::try_from(edit.entries.len().saturating_add(edit.old_live_len))
                    .unwrap_or(u64::MAX),
            );
            edits.push(edit);
        }

        let added_nnz = usize::try_from(net_fill.max(0)).unwrap_or(usize::MAX);
        if net_fill > pivot.config.aggr_max_net_fill || added_nnz > pivot.remaining_fill_budget {
            return Err(Stop::Kept);
        }
        Ok(Plan {
            substitution,
            terms,
            objectives,
            partner,
            edits,
            added_nnz,
            prop_ops,
        })
    }

    /// The other column of a doubleton under the bounds `col_e` leaves it.
    fn plan_partner(
        &self,
        pivot: &super::EqualityPivot<'_>,
        col_e: working::ColState,
        objectives: &singletons::ObjectiveShift,
    ) -> Result<(u32, working::ColState), Stop> {
        let (e_u32, a_e) = pivot.elim;
        if pivot.row_terms.len() != 2 || !self.is_single_objective() {
            return Err(Stop::Kept);
        }
        let &(k_u32, a_k) = pivot
            .row_terms
            .iter()
            .find(|&&(c, _)| c != e_u32)
            .ok_or(Stop::Kept)?;
        let col_k = *self.cols.get(k_u32 as usize).ok_or(Stop::Kept)?;
        if !col_k.status.is_alive() {
            return Err(Stop::Kept);
        }
        let s_e = i128::from(a_e.signum());
        let abs_e = i128::from(a_e.unsigned_abs());
        let d = s_e.checked_mul(i128::from(pivot.rhs)).ok_or(Stop::Kept)?;
        let c = s_e
            .checked_mul(i128::from(a_k))
            .and_then(i128::checked_neg)
            .filter(|&c| c != 0)
            .ok_or(Stop::Kept)?;
        let new_k_cost = objectives.cost_of(0, k_u32 as usize).unwrap_or(col_k.cost);
        let moved = super::transfer_doubleton_bounds_scaled(col_e, col_k, abs_e, c, d, new_k_cost)
            .ok_or(Stop::Kept)?;
        if moved.is_crossed() {
            return Err(Stop::Infeasible);
        }
        if !column::Bounds::admits(i128::from(moved.lower))
            || !column::Bounds::admits(i128::from(moved.upper))
        {
            return Err(Stop::Kept);
        }
        Ok((k_u32, moved))
    }

    /// Row `r2` with its multiple of the pivot row taken off, in lowest terms.
    fn plan_row_edit(
        &self,
        pivot: &super::EqualityPivot<'_>,
        (r2_u32, r2, coeff_e): (u32, &working::RowState, i64),
        pivot_max_abs: i128,
        partner: Option<&(u32, working::ColState)>,
    ) -> Result<RowEdit, Stop> {
        let (e_u32, _) = pivot.elim;
        let (m_e, mult_r) = pivot
            .multipliers(coeff_e, pivot_max_abs)
            .ok_or(Stop::Kept)?;
        let merged = super::merge_row_entries(
            &r2.entries,
            pivot.row_terms,
            e_u32,
            (m_e, mult_r),
            &self.cols,
        )
        .ok_or(Stop::Kept)?;
        let shift_side = |side: Option<i64>| -> Result<Option<i128>, Stop> {
            let shift = |v: i64| {
                m_e.checked_mul(i128::from(v))?
                    .checked_sub(mult_r.checked_mul(i128::from(pivot.rhs))?)
            };
            side.map(|v| shift(v).ok_or(Stop::Kept)).transpose()
        };
        let (new_lo, new_hi) = (shift_side(r2.lower)?, shift_side(r2.upper)?);

        let mut row_g = merged.entries.iter().fold(0_u128, |acc, &(_, v)| {
            integer::gcd_u128(acc, v.unsigned_abs())
        });
        if row_g > 1 {
            for side in [new_lo, new_hi].into_iter().flatten() {
                row_g = integer::gcd_u128(row_g, side.unsigned_abs());
            }
        }
        let div_g = i128::try_from(row_g.max(1)).map_err(|_| Stop::Kept)?;
        let reduce_side = |side: Option<i128>| {
            side.map(|v| working::endpoint(if div_g > 1 { v / div_g } else { v }))
                .transpose()
        };
        let (lower, upper) = (reduce_side(new_lo)?, reduce_side(new_hi)?);
        if let (Some(lo), Some(hi)) = (lower, upper)
            && lo > hi
        {
            return Err(Stop::Infeasible);
        }

        let (entries, new_max_abs) = reduce_entries(merged.entries, div_g)?;
        let ref_max = merged.old_max_abs.max(pivot_max_abs).max(1);
        let max_mult = pivot.max_multiplier();
        if new_max_abs > ref_max.saturating_mul(max_mult)
            || new_max_abs > pivot.limits.max_abs.saturating_mul(max_mult)
        {
            return Err(Stop::Kept);
        }
        self.check_activity(&entries, (lower, upper), partner)?;
        Ok(RowEdit {
            r2_u32,
            lower,
            upper,
            entries,
            deg_deltas: merged.deg_deltas,
            inserted_cols: merged.inserted_cols,
            old_live_len: merged.old_live_len,
        })
    }

    /// Stops where the edited row's activity leaves `i64` or misses the row's sides.
    fn check_activity(
        &self,
        entries: &[(u32, i64)],
        (lower, upper): (Option<i64>, Option<i64>),
        partner: Option<&(u32, working::ColState)>,
    ) -> Result<(), Stop> {
        let act = working::Activity::of(entries, |col| match partner {
            Some((k_u32, moved)) if *k_u32 == col => Some(moved),
            _ => self.cols.get(col as usize),
        })
        .ok_or(Stop::Kept)?;
        if (act.lower_freedom.is_bounded() && i64::try_from(act.min).is_err())
            || (act.upper_freedom.is_bounded() && i64::try_from(act.max).is_err())
        {
            return Err(Stop::Kept);
        }
        if act.misses(lower, upper) {
            return Err(Stop::Infeasible);
        }
        Ok(())
    }

    fn apply_plan(&mut self, pivot: &super::EqualityPivot<'_>, plan: Plan) -> super::PivotOutcome {
        for edit in plan.edits {
            self.apply_row_edit(edit);
        }
        if let Some((k_u32, moved)) = plan.partner {
            self.update_col(k_u32, moved);
            if moved.is_fixed() {
                self.pending_fixes = working::PendingFixes::Needed;
            }
        }
        self.apply_substitution(plan.substitution, plan.objectives, &plan.terms);
        let columns = &mut self.stats.columns;
        if pivot.row_terms.len() == 2 {
            columns.doubletons = columns.doubletons.saturating_add(1);
        } else {
            columns.aggregations = columns.aggregations.saturating_add(1);
        }
        super::PivotOutcome::Eliminated {
            added_nnz: plan.added_nnz,
            prop_ops: plan.prop_ops,
        }
    }

    fn apply_row_edit(&mut self, edit: RowEdit) {
        let r2_u32 = edit.r2_u32;
        if let Some(row) = self.rows.get_mut(r2_u32 as usize) {
            row.lower = edit.lower;
            row.upper = edit.upper;
            row.entries = edit.entries;
            row.seen = working::RowSeen::default();
        }
        for (c_u32, delta) in edit.deg_deltas {
            if let Some(deg) = self.col_deg.get_mut(c_u32 as usize) {
                if delta > 0 {
                    *deg = deg.saturating_add(1);
                } else if delta < 0 {
                    *deg = deg.saturating_sub(1);
                }
            }
            if delta < 0
                && let Some(list) = self.col_rows.get_mut(c_u32 as usize)
            {
                list.retain(|&r| r != r2_u32);
            }
        }
        for c_u32 in edit.inserted_cols {
            if let Some(list) = self.col_rows.get_mut(c_u32 as usize)
                && let Err(at) = list.binary_search(&r2_u32)
            {
                list.insert(at, r2_u32);
            }
        }
    }
}

/// `entries` over their common divisor `div_g` with the largest magnitude left.
fn reduce_entries(
    entries: Vec<(u32, i128)>,
    div_g: i128,
) -> Result<(Vec<(u32, i64)>, i128), working::Rejected> {
    let mut reduced = Vec::with_capacity(entries.len());
    let mut max_abs = 0_i128;
    for (c_u32, val) in entries {
        let norm = if div_g > 1 { val / div_g } else { val };
        reduced.push((c_u32, working::coefficient(norm)?));
        max_abs = max_abs.max(norm.abs());
    }
    Ok((reduced, max_abs))
}
