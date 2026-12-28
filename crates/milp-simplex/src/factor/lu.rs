//! Sparse Markowitz LU factorization with threshold partial pivoting and
//! deterministic tie-breaking.

use std::collections::BTreeMap;

use milp_core::index::IndexVec;
use milp_core::sparse::Lines;
use milp_core::util::u32_to_usize;

use super::Factorization;
use crate::error::Error;
use crate::policy::SimplexPolicy;
use crate::slot::{self, Position, Row};

struct Active {
    dim: usize,
    rows: IndexVec<Row, BTreeMap<Position, f64>>,
    cols: IndexVec<Position, BTreeMap<Row, f64>>,
    row_done: IndexVec<Row, bool>,
    col_done: IndexVec<Position, bool>,
    col_max: IndexVec<Position, f64>,
    max_initial: f64,
    max_seen: f64,
}

impl Active {
    fn from_columns(dim: usize, columns: &Lines<Row, f64>, zero_tol: f64) -> Result<Active, Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut rows: IndexVec<Row, BTreeMap<Position, f64>> = IndexVec::with_capacity(dim);
        rows.fill(dim, BTreeMap::new());
        let mut cols: IndexVec<Position, BTreeMap<Row, f64>> = IndexVec::with_capacity(dim);
        cols.fill(dim, BTreeMap::new());
        let mut row_done: IndexVec<Row, bool> = IndexVec::with_capacity(dim);
        row_done.fill(dim, false);
        let mut col_done: IndexVec<Position, bool> = IndexVec::with_capacity(dim);
        col_done.fill(dim, false);
        let mut col_max: IndexVec<Position, f64> = IndexVec::with_capacity(dim);
        col_max.fill(dim, 0.0);

        let mut max_initial = 0.0_f64;
        for col_u32 in 0..columns.line_count() {
            let Some((row_slice, val_slice)) = columns.line(col_u32) else {
                continue;
            };
            let pos = Position::new(col_u32);
            let mut local_max = 0.0_f64;
            for (&row, &val) in row_slice.iter().zip(val_slice) {
                if row.index() >= dim {
                    return Err(Error::DimensionMismatch);
                }
                if !val.is_finite() {
                    return Err(Error::NumericalFailure { stage: "lu_input" });
                }
                let mag = val.abs();
                if mag.total_cmp(&zero_tol).is_le() {
                    continue;
                }
                if mag.total_cmp(&local_max).is_gt() {
                    local_max = mag;
                }
                if mag.total_cmp(&max_initial).is_gt() {
                    max_initial = mag;
                }
                let row_map = rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
                let col_entries = cols.get_mut(pos).ok_or(Error::DimensionMismatch)?;
                let _ = row_map.insert(pos, val);
                let _ = col_entries.insert(row, val);
            }
            if let Some(slot_max) = col_max.get_mut(pos) {
                *slot_max = local_max;
            }
        }

        Ok(Active {
            dim,
            rows,
            cols,
            row_done,
            col_done,
            col_max,
            max_initial,
            max_seen: max_initial,
        })
    }

    fn refresh_col_max(&mut self, col: Position) {
        let max_mag = self.cols.get(col).map_or(0.0, |entries| {
            entries
                .values()
                .map(|val| val.abs())
                .max_by(f64::total_cmp)
                .unwrap_or(0.0)
        });
        if let Some(slot_max) = self.col_max.get_mut(col) {
            *slot_max = max_mag;
        }
    }

    fn select_pivot(&self, markowitz_tol: f64, pivot_tol: f64) -> Option<(Row, Position, f64)> {
        let mut best: Option<(usize, f64, Row, Position, f64)> = None;
        let mut fallback: Option<(f64, Row, Position, f64)> = None;

        for (col, entries) in self.cols.iter() {
            if self.col_done.get(col).copied().unwrap_or(true) || entries.is_empty() {
                continue;
            }
            let c_len = entries.len();
            let c_max = self.col_max.get(col).copied().unwrap_or(0.0);
            let threshold = milp_core::util::f64_max(markowitz_tol * c_max, pivot_tol);

            for (&row, &val) in entries {
                if self.row_done.get(row).copied().unwrap_or(true) {
                    continue;
                }
                let mag = val.abs();
                if mag.total_cmp(&pivot_tol).is_lt() {
                    continue;
                }
                if Self::is_better_fallback(fallback, mag, row, col) {
                    fallback = Some((mag, row, col, val));
                }
                if mag.total_cmp(&threshold).is_lt() {
                    continue;
                }
                let r_len = self.rows.get(row).map_or(self.dim, BTreeMap::len);
                let cost = r_len
                    .saturating_sub(1)
                    .saturating_mul(c_len.saturating_sub(1));
                if Self::is_better_markowitz(best, cost, mag, row, col) {
                    best = Some((cost, mag, row, col, val));
                }
            }
        }

        if let Some((_, _, row, col, val)) = best {
            Some((row, col, val))
        } else {
            fallback.map(|(_, row, col, val)| (row, col, val))
        }
    }

    fn is_better_fallback(
        current: Option<(f64, Row, Position, f64)>,
        mag: f64,
        row: Row,
        col: Position,
    ) -> bool {
        match current {
            None => true,
            Some((cur_mag, cur_row, cur_col, _)) => mag
                .total_cmp(&cur_mag)
                .then_with(|| cur_row.cmp(&row))
                .then_with(|| cur_col.cmp(&col))
                .is_gt(),
        }
    }

    fn is_better_markowitz(
        current: Option<(usize, f64, Row, Position, f64)>,
        cost: usize,
        mag: f64,
        row: Row,
        col: Position,
    ) -> bool {
        match current {
            None => true,
            Some((cur_cost, cur_mag, cur_row, cur_col, _)) => cur_cost
                .cmp(&cost)
                .then_with(|| mag.total_cmp(&cur_mag))
                .then_with(|| cur_row.cmp(&row))
                .then_with(|| cur_col.cmp(&col))
                .is_gt(),
        }
    }
}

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
                let row_step = self
                    .inv_row_perm
                    .get(row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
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
                let col_step = self
                    .inv_col_perm
                    .get(orig_col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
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

pub(super) fn factorize(
    dim: usize,
    columns: &Lines<Row, f64>,
    policy: &SimplexPolicy,
) -> Result<Factorization, Error> {
    let _ = slot::checked_len("factor.dim", dim)?;
    let markowitz_tol = policy.markowitz_tol().get();
    let pivot_tol = policy.pivot_tol().get();
    let zero_tol = policy.zero_tol().get();
    let growth_limit = policy.growth_limit().get();

    let mut active = Active::from_columns(dim, columns, zero_tol)?;
    let mut factors = Factors::new(dim)?;
    let growth_cap = active.max_initial * growth_limit;
    let mut touched_cols: Vec<Position> = Vec::new();

    for step in 0..dim {
        let Some((piv_row, piv_col, piv_val)) = active.select_pivot(markowitz_tol, pivot_tol)
        else {
            return Err(Error::SingularBasis { rank: step, dim });
        };
        let step_pos = slot::key_from_usize::<Position>("factor.steps", step)?;
        record_pivot(&mut factors, step_pos, piv_row, piv_col, piv_val)?;

        let row_entries = take_row_entries(&mut active, piv_row, piv_col)?;
        let col_entries = take_col_entries(&mut active, piv_row, piv_col)?;
        let inv_piv = 1.0 / piv_val;
        if !inv_piv.is_finite() {
            return Err(Error::NumericalFailure { stage: "lu_pivot" });
        }

        touched_cols.clear();
        for &(j, _) in &row_entries {
            touched_cols.push(j);
        }

        let mut multipliers: Vec<(Row, f64)> = Vec::with_capacity(col_entries.len());
        for (i, a_ik) in col_entries {
            let mult = a_ik * inv_piv;
            if mult.abs().total_cmp(&zero_tol).is_le() {
                continue;
            }
            multipliers.push((i, mult));
            apply_schur_update(&mut active, i, mult, &row_entries, zero_tol, growth_cap)?;
        }

        for &j in &touched_cols {
            active.refresh_col_max(j);
        }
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
    Ok(fact)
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
    *factors
        .row_perm
        .get_mut(step_pos)
        .ok_or(Error::DimensionMismatch)? = piv_row;
    *factors
        .inv_row_perm
        .get_mut(piv_row)
        .ok_or(Error::DimensionMismatch)? = step_pos;
    *factors
        .col_perm
        .get_mut(step_pos)
        .ok_or(Error::DimensionMismatch)? = piv_col;
    *factors
        .inv_col_perm
        .get_mut(piv_col)
        .ok_or(Error::DimensionMismatch)? = step_pos;
    *factors
        .upper_diag
        .get_mut(step_pos)
        .ok_or(Error::DimensionMismatch)? = piv_val;
    *factors
        .upper_diag_inv
        .get_mut(step_pos)
        .ok_or(Error::DimensionMismatch)? = inv_piv;
    Ok(())
}

fn take_row_entries(
    active: &mut Active,
    piv_row: Row,
    piv_col: Position,
) -> Result<Vec<(Position, f64)>, Error> {
    *active
        .row_done
        .get_mut(piv_row)
        .ok_or(Error::DimensionMismatch)? = true;
    let row_map = active
        .rows
        .get_mut(piv_row)
        .ok_or(Error::DimensionMismatch)?;
    let mut entries: Vec<(Position, f64)> = Vec::with_capacity(row_map.len());
    for (col, val) in std::mem::take(row_map) {
        if let Some(col_map) = active.cols.get_mut(col) {
            let _ = col_map.remove(&piv_row);
        }
        if col != piv_col {
            entries.push((col, val));
        }
    }
    Ok(entries)
}

fn take_col_entries(
    active: &mut Active,
    piv_row: Row,
    piv_col: Position,
) -> Result<Vec<(Row, f64)>, Error> {
    *active
        .col_done
        .get_mut(piv_col)
        .ok_or(Error::DimensionMismatch)? = true;
    let col_map = active
        .cols
        .get_mut(piv_col)
        .ok_or(Error::DimensionMismatch)?;
    let mut entries: Vec<(Row, f64)> = Vec::with_capacity(col_map.len());
    for (row, val) in std::mem::take(col_map) {
        if let Some(row_map) = active.rows.get_mut(row) {
            let _ = row_map.remove(&piv_col);
        }
        if row != piv_row {
            entries.push((row, val));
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
    for &(col, u_kj) in row_entries {
        let row_map = active.rows.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let prev = row_map.get(&col).copied().unwrap_or(0.0);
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
            let _ = row_map.remove(&col);
            if let Some(col_map) = active.cols.get_mut(col) {
                let _ = col_map.remove(&row);
            }
        } else {
            let _ = row_map.insert(col, next);
            if let Some(col_map) = active.cols.get_mut(col) {
                let _ = col_map.insert(row, next);
            }
        }
    }
    Ok(())
}
