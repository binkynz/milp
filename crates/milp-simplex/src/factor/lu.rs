//! Sparse Markowitz LU factorization with flat peer-indexed storage, lazy degree
//! buckets, singleton fast paths, threshold partial pivoting, and deterministic
//! tie-breaking.

mod active;

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;

use self::active::{ABSENT, Active, ColEntry, RowEntry};
use super::Factorization;
use crate::error::Error;
use crate::policy::SimplexPolicy;
use crate::slot::{self, Position, Row};
use crate::vector::Table;

struct Factors {
    row_perm: IndexVec<Position, Row>,
    inv_row_perm: IndexVec<Row, Position>,
    col_perm: IndexVec<Position, Position>,
    inv_col_perm: IndexVec<Position, Position>,
    lower_cols: IndexVec<Position, Vec<(Position, f64)>>,
    upper_rows: IndexVec<Position, Vec<(Position, f64)>>,
    upper_cols: IndexVec<Position, Vec<(Position, f64)>>,
    upper_diag: IndexVec<Position, f64>,
    upper_diag_inv: IndexVec<Position, f64>,
    raw_lower: IndexVec<Position, Vec<(Row, f64)>>,
    raw_upper_rows: IndexVec<Position, Vec<(Position, f64)>>,
}

impl Factors {
    fn new(dim: usize) -> Result<Factors, Error> {
        let mut row_perm = IndexVec::with_capacity(dim);
        let mut inv_row_perm = IndexVec::with_capacity(dim);
        let mut col_perm = IndexVec::with_capacity(dim);
        let mut inv_col_perm = IndexVec::with_capacity(dim);
        for idx in 0..dim {
            let row = slot::key_from_usize::<Row>("factor.rows", idx)?;
            let pos = slot::key_from_usize::<Position>("factor.cols", idx)?;
            let _ = row_perm.push(row)?;
            let _ = inv_row_perm.push(pos)?;
            let _ = col_perm.push(pos)?;
            let _ = inv_col_perm.push(pos)?;
        }
        let mut lower_cols = IndexVec::with_capacity(dim);
        lower_cols.fill(dim, Vec::new());
        let mut upper_rows = IndexVec::with_capacity(dim);
        upper_rows.fill(dim, Vec::new());
        let mut upper_cols = IndexVec::with_capacity(dim);
        upper_cols.fill(dim, Vec::new());
        let mut upper_diag = IndexVec::with_capacity(dim);
        upper_diag.fill(dim, 0.0);
        let mut upper_diag_inv = IndexVec::with_capacity(dim);
        upper_diag_inv.fill(dim, 0.0);
        let mut raw_lower = IndexVec::with_capacity(dim);
        raw_lower.fill(dim, Vec::new());
        let mut raw_upper_rows = IndexVec::with_capacity(dim);
        raw_upper_rows.fill(dim, Vec::new());
        Ok(Factors {
            row_perm,
            inv_row_perm,
            col_perm,
            inv_col_perm,
            lower_cols,
            upper_rows,
            upper_cols,
            upper_diag,
            upper_diag_inv,
            raw_lower,
            raw_upper_rows,
        })
    }

    fn finalize_permutations(mut self, dim: usize) -> Result<Factorization, Error> {
        let mut lower_rows: IndexVec<Position, Vec<(Position, f64)>> = IndexVec::with_capacity(dim);
        lower_rows.fill(dim, Vec::new());
        let mut lower_nnz = 0_usize;
        for (step_pos, raw_col_slot) in self.raw_lower.iter_mut() {
            let raw_col = std::mem::take(raw_col_slot);
            let mut mapped: Vec<(Position, f64)> = Vec::with_capacity(raw_col.len());
            for (row, val) in raw_col {
                let row_step = self.inv_row_perm.at(row)?;
                mapped.push((row_step, val));
            }
            mapped.sort_by_key(|&(pos, _)| pos);
            for &(row_step, val) in &mapped {
                if let Some(l_row) = lower_rows.get_mut(row_step) {
                    l_row.push((step_pos, val));
                }
            }
            lower_nnz = lower_nnz.saturating_add(mapped.len());
            if let Some(slot_col) = self.lower_cols.get_mut(step_pos) {
                *slot_col = mapped;
            }
        }

        let mut upper_nnz = dim;
        for (step_pos, raw_row_slot) in self.raw_upper_rows.iter_mut() {
            let raw_row = std::mem::take(raw_row_slot);
            let mut mapped: Vec<(Position, f64)> = Vec::with_capacity(raw_row.len());
            for (orig_col, val) in raw_row {
                let col_step = self.inv_col_perm.at(orig_col)?;
                mapped.push((col_step, val));
                if let Some(u_col) = self.upper_cols.get_mut(col_step) {
                    u_col.push((step_pos, val));
                }
            }
            mapped.sort_by_key(|&(pos, _)| pos);
            upper_nnz = upper_nnz.saturating_add(mapped.len());
            if let Some(slot_row) = self.upper_rows.get_mut(step_pos) {
                *slot_row = mapped;
            }
        }

        for (_, u_col) in self.upper_cols.iter_mut() {
            u_col.sort_by_key(|&(pos, _)| pos);
        }

        let mut order: Vec<Position> = Vec::with_capacity(dim);
        let mut rank: IndexVec<Position, usize> = IndexVec::with_capacity(dim);
        for idx in 0..dim {
            order.push(slot::key_from_usize::<Position>("factor.order", idx)?);
            let _ = rank.push(idx)?;
        }

        let initial_nnz = lower_nnz.saturating_add(upper_nnz);
        Ok(Factorization {
            dim,
            row_perm: self.row_perm,
            inv_row_perm: self.inv_row_perm,
            col_perm: self.col_perm,
            inv_col_perm: self.inv_col_perm,
            lower_cols: self.lower_cols,
            lower_rows,
            upper_rows: self.upper_rows,
            upper_cols: self.upper_cols,
            upper_diag: self.upper_diag,
            upper_diag_inv: self.upper_diag_inv,
            order,
            rank,
            etas: Vec::new(),
            eta_count: 0,
            initial_nnz,
            lower_nnz,
            upper_nnz,
            eta_nnz: 0,
            max_initial_entry: 0.0,
            max_pivot_entry: 0.0,
        })
    }
}

/// Outcome of a Markowitz LU factorization attempt that exposes uncovered rows and
/// dependent column slots on rank deficiency for targeted singular-slot repair.
#[derive(Debug)]
pub(crate) enum FactorAttempt {
    Factored(Box<Factorization>),
    Singular {
        rank: usize,
        missing_rows: Vec<Row>,
        singular_cols: Vec<Position>,
    },
}

pub(super) fn factorize(
    dim: usize,
    columns: &Lines<Row, f64>,
    policy: &SimplexPolicy,
) -> Result<Factorization, Error> {
    match factorize_with_tol(dim, columns, policy, policy.markowitz_tol().get())? {
        FactorAttempt::Factored(factor) => Ok(*factor),
        FactorAttempt::Singular { rank, .. } => Err(Error::SingularBasis { rank, dim }),
    }
}

pub(super) fn factorize_with_tol(
    dim: usize,
    columns: &Lines<Row, f64>,
    policy: &SimplexPolicy,
    markowitz_tol: f64,
) -> Result<FactorAttempt, Error> {
    let _ = slot::checked_len("factor.dim", dim)?;
    let pivot_tol = policy.pivot_tol().get();
    let zero_tol = policy.zero_tol().get();
    let growth_limit = policy.growth_limit().get();

    let mut active = Active::from_columns(dim, columns, zero_tol)?;
    let mut factors = Factors::new(dim)?;
    let growth_cap = active.max_initial * growth_limit;
    let mut touched_rows: Vec<Row> = Vec::new();
    let mut touched_cols: Vec<Position> = Vec::new();

    for step in 0..dim {
        let Some((piv_row, piv_col, piv_val)) = active.select_pivot(markowitz_tol, pivot_tol)?
        else {
            let missing_rows: Vec<Row> = active
                .row_done
                .iter()
                .filter_map(|(r, &done)| (!done).then_some(r))
                .collect();
            let singular_cols: Vec<Position> = active
                .col_done
                .iter()
                .filter_map(|(c, &done)| (!done).then_some(c))
                .collect();
            return Ok(FactorAttempt::Singular {
                rank: step,
                missing_rows,
                singular_cols,
            });
        };
        let step_pos = slot::key_from_usize::<Position>("factor.steps", step)?;
        record_pivot(&mut factors, step_pos, piv_row, piv_col, piv_val)?;

        let row_entries = take_row_entries(&mut active, piv_row, piv_col, &mut touched_cols)?;
        let col_entries = take_col_entries(&mut active, piv_row, piv_col, &mut touched_rows)?;
        let inv_piv = 1.0 / piv_val;
        if !inv_piv.is_finite() {
            return Err(Error::NumericalFailure { stage: "lu_pivot" });
        }

        let mut multipliers: Vec<(Row, f64)> = Vec::with_capacity(col_entries.len());
        if row_entries.is_empty() {
            for (i, a_ik) in col_entries {
                let mult = a_ik * inv_piv;
                if mult.abs().total_cmp(&zero_tol).is_gt() {
                    multipliers.push((i, mult));
                }
            }
        } else {
            for (i, a_ik) in col_entries {
                let mult = a_ik * inv_piv;
                if mult.abs().total_cmp(&zero_tol).is_le() {
                    continue;
                }
                multipliers.push((i, mult));
                apply_schur_update(&mut active, i, mult, &row_entries, zero_tol, growth_cap)?;
            }
        }

        // Re-bucket only rows and columns whose degree actually changed.
        for &row in &touched_rows {
            if !active.row_done.at(row)? {
                let deg = active.rows.get(row).ok_or(Error::DimensionMismatch)?.len();
                active.push_row_bucket(row, deg);
            }
        }
        for &col in &touched_cols {
            if !active.col_done.at(col)? {
                let deg = active.cols.get(col).ok_or(Error::DimensionMismatch)?.len();
                active.push_col_bucket(col, deg);
            }
        }
        active.flush_dirty_col_max()?;

        if let Some(raw_l) = factors.raw_lower.get_mut(step_pos) {
            *raw_l = multipliers;
        }
        if let Some(raw_u) = factors.raw_upper_rows.get_mut(step_pos) {
            *raw_u = row_entries;
        }
    }

    let max_initial = active.max_initial;
    let max_seen = active.max_seen;
    let mut fact = factors.finalize_permutations(dim)?;
    fact.max_initial_entry = max_initial;
    fact.max_pivot_entry = max_seen;
    Ok(FactorAttempt::Factored(Box::new(fact)))
}

fn record_pivot(
    factors: &mut Factors,
    step_pos: Position,
    piv_row: Row,
    piv_col: Position,
    piv_val: f64,
) -> Result<(), Error> {
    let inv_piv = 1.0 / piv_val;
    if !inv_piv.is_finite() {
        return Err(Error::NumericalFailure { stage: "lu_pivot" });
    }
    *factors.row_perm.at_mut(step_pos)? = piv_row;
    *factors.inv_row_perm.at_mut(piv_row)? = step_pos;
    *factors.col_perm.at_mut(step_pos)? = piv_col;
    *factors.inv_col_perm.at_mut(piv_col)? = step_pos;
    *factors.upper_diag.at_mut(step_pos)? = piv_val;
    *factors.upper_diag_inv.at_mut(step_pos)? = inv_piv;
    Ok(())
}

fn take_row_entries(
    active: &mut Active,
    piv_row: Row,
    piv_col: Position,
    touched_cols: &mut Vec<Position>,
) -> Result<Vec<(Position, f64)>, Error> {
    *active.row_done.at_mut(piv_row)? = true;
    touched_cols.clear();
    let row_len = active
        .rows
        .get(piv_row)
        .ok_or(Error::DimensionMismatch)?
        .len();
    let mut entries: Vec<(Position, f64)> = Vec::with_capacity(row_len);
    while !active
        .rows
        .get(piv_row)
        .ok_or(Error::DimensionMismatch)?
        .is_empty()
    {
        let removed = active.remove_at_row(piv_row, 0)?;
        if removed.col != piv_col {
            entries.push((removed.col, removed.val));
            touched_cols.push(removed.col);
            if removed
                .val
                .abs()
                .total_cmp(&active.col_max.at(removed.col)?)
                .is_ge()
            {
                active.mark_col_dirty(removed.col)?;
            }
        }
    }
    Ok(entries)
}

fn take_col_entries(
    active: &mut Active,
    piv_row: Row,
    piv_col: Position,
    touched_rows: &mut Vec<Row>,
) -> Result<Vec<(Row, f64)>, Error> {
    *active.col_done.at_mut(piv_col)? = true;
    touched_rows.clear();
    let col_len = active
        .cols
        .get(piv_col)
        .ok_or(Error::DimensionMismatch)?
        .len();
    let mut entries: Vec<(Row, f64)> = Vec::with_capacity(col_len);
    while let Some(first) = active
        .cols
        .get(piv_col)
        .ok_or(Error::DimensionMismatch)?
        .first()
        .copied()
    {
        let removed = active.remove_at_row(first.row, first.peer)?;
        if first.row != piv_row {
            entries.push((first.row, removed.val));
            touched_rows.push(first.row);
        }
    }
    Ok(entries)
}

fn apply_schur_update(
    active: &mut Active,
    row: Row,
    mult: f64,
    row_entries: &[(Position, f64)],
    zero_tol: f64,
    growth_cap: f64,
) -> Result<(), Error> {
    // Populate O(1) lookup indices for `row`.
    let row_slice = active.rows.get(row).ok_or(Error::DimensionMismatch)?;
    for (idx, entry) in row_slice.iter().enumerate() {
        *active.row_lookup.at_mut(entry.col)? = idx;
    }

    for &(col, u_kj) in row_entries {
        let lookup_idx = active.row_lookup.at(col)?;
        let prev = if lookup_idx == ABSENT {
            0.0
        } else {
            active
                .rows
                .get(row)
                .and_then(|v| v.get(lookup_idx))
                .ok_or(Error::DimensionMismatch)?
                .val
        };
        let next = prev - mult * u_kj;
        if !next.is_finite() {
            return Err(Error::NumericalFailure { stage: "lu_growth" });
        }
        let mag = next.abs();
        if growth_cap.total_cmp(&0.0).is_gt() && mag.total_cmp(&growth_cap).is_gt() {
            return Err(Error::NumericalFailure { stage: "lu_growth" });
        }
        if mag.total_cmp(&active.max_seen).is_gt() {
            active.max_seen = mag;
        }

        if mag.total_cmp(&zero_tol).is_le() {
            if lookup_idx != ABSENT {
                let row_vec = active.rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
                let last_idx = row_vec.len().saturating_sub(1);
                if lookup_idx != last_idx {
                    let moved_col = row_vec.get(last_idx).ok_or(Error::DimensionMismatch)?.col;
                    *active.row_lookup.at_mut(moved_col)? = lookup_idx;
                }
                let _ = active.remove_at_row(row, lookup_idx)?;
                *active.row_lookup.at_mut(col)? = ABSENT;
                if prev.abs().total_cmp(&active.col_max.at(col)?).is_ge() {
                    active.mark_col_dirty(col)?;
                }
            }
        } else if lookup_idx != ABSENT {
            let entry = active
                .rows
                .get_mut(row)
                .and_then(|v| v.get_mut(lookup_idx))
                .ok_or(Error::DimensionMismatch)?;
            let peer = entry.peer;
            entry.val = next;
            let col_entry = active
                .cols
                .get_mut(col)
                .and_then(|v| v.get_mut(peer))
                .ok_or(Error::DimensionMismatch)?;
            col_entry.val = next;
            let cur_max = active.col_max.at(col)?;
            if mag.total_cmp(&cur_max).is_gt() {
                *active.col_max.at_mut(col)? = mag;
            } else if prev.abs().total_cmp(&cur_max).is_ge() && mag.total_cmp(&prev.abs()).is_lt() {
                active.mark_col_dirty(col)?;
            }
        } else {
            let row_vec = active.rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
            let col_vec = active.cols.get_mut(col).ok_or(Error::DimensionMismatch)?;
            let r_idx = row_vec.len();
            let c_idx = col_vec.len();
            row_vec.push(RowEntry {
                col,
                val: next,
                peer: c_idx,
            });
            col_vec.push(ColEntry {
                row,
                val: next,
                peer: r_idx,
            });
            *active.row_lookup.at_mut(col)? = r_idx;
            let cur_max = active.col_max.at(col)?;
            if mag.total_cmp(&cur_max).is_gt() {
                *active.col_max.at_mut(col)? = mag;
            }
        }
    }

    // Clear lookup table entries touched by this row.
    let row_slice = active.rows.get(row).ok_or(Error::DimensionMismatch)?;
    for entry in row_slice {
        *active.row_lookup.at_mut(entry.col)? = ABSENT;
    }
    Ok(())
}
