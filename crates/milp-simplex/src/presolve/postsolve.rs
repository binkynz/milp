//! Exact primal and basis postsolve reconstruction over ordered LP presolve reductions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::num::NonZeroU64;

use milp_exact::value;

use crate::index::Key as _;
use crate::model::{self, column, row, term};
use crate::presolve::working;
use crate::session::snapshot;
use crate::{policy, slot};

/// Ordered log of reductions used to reconstruct original-model primal values and bases.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveStack {
    pub(in crate::presolve) orig_columns: u32,
    pub(in crate::presolve) orig_rows: u32,
    pub(in crate::presolve) col_map: Vec<Option<column::Id>>,
    pub(in crate::presolve) row_map: Vec<Option<row::Id>>,
    pub(in crate::presolve) objective_gcd: i128,
    pub(in crate::presolve) objective_offset: i128,
    pub(in crate::presolve) objective_gcds: Vec<i128>,
    pub(in crate::presolve) objective_offsets: Vec<i128>,
    pub(in crate::presolve) steps: Vec<Reduction>,
}

impl PostsolveStack {
    /// Returns the column count of the original un-presolved model.
    pub fn orig_columns(&self) -> u32 {
        self.orig_columns
    }

    /// Returns the row count of the original un-presolved model.
    pub fn orig_rows(&self) -> u32 {
        self.orig_rows
    }

    /// Maps each original column slot to its reduced column handle, or `None` if eliminated.
    pub fn col_map(&self) -> &[Option<column::Id>] {
        &self.col_map
    }

    /// Maps each original row slot to its reduced row handle, or `None` if eliminated.
    pub fn row_map(&self) -> &[Option<row::Id>] {
        &self.row_map
    }

    /// Returns the positive integer divisor factored out of the reduced objective.
    pub fn objective_gcd(&self) -> i128 {
        self.objective_gcd
    }

    /// Returns the constant objective offset accumulated from eliminated variables.
    pub fn objective_offset(&self) -> i128 {
        self.objective_offset
    }

    /// Returns per-objective positive integer divisors factored out during presolve.
    pub fn objective_gcds(&self) -> &[i128] {
        &self.objective_gcds
    }

    /// Returns per-objective constant offsets accumulated from eliminated variables.
    pub fn objective_offsets(&self) -> &[i128] {
        &self.objective_offsets
    }

    /// Returns the chronological sequence of presolve reductions (reverse to postsolve).
    pub fn steps(&self) -> &[Reduction] {
        &self.steps
    }

    /// Reconstructs exact original-model primal values from a reduced-model solution slice.
    ///
    /// Preserves dyadic values for standard reductions and performs exact integer division where
    /// scaled-parallel column merges introduced integer multipliers. Returns `Err` if
    /// `reduced_primals` length does not match the reduced model's column count or if exact
    /// reconstruction overflows 384-bit arithmetic.
    pub fn restore_dyadic(
        &self,
        reduced_primals: &[value::Value],
    ) -> Result<Vec<value::Value>, PostsolveError> {
        let expected = self.col_map.iter().filter(|m| m.is_some()).count();
        if reduced_primals.len() != expected {
            return Err(PostsolveError::LengthMismatch {
                expected,
                got: reduced_primals.len(),
            });
        }

        let mut primals = vec![value::Value::ZERO; self.orig_columns as usize];
        for (orig_slot, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_col) = mapped
                && let Ok(red_slot) = usize::try_from(red_col.get())
                && let Some(val) = reduced_primals.get(red_slot)
                && let Some(dst) = primals.get_mut(orig_slot)
            {
                *dst = *val;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                Reduction::FixedVar { col, value }
                | Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = value::Value::from_i128(i128::from(*value));
                }
                Reduction::SubstitutedCol {
                    col,
                    coeff,
                    rhs,
                    terms,
                    ..
                } => {
                    let mut acc = value::Value::from_i128(i128::from(*rhs));
                    for &(other, a) in terms {
                        let other_slot = usize::try_from(other.get())
                            .map_err(|_| PostsolveError::InvalidIndex)?;
                        let x_other = *primals
                            .get(other_slot)
                            .ok_or(PostsolveError::InvalidIndex)?;
                        let term = x_other
                            .checked_mul_i128(i128::from(a.get()))
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                        acc = acc
                            .checked_sub(term)
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                    }
                    let recovered = acc
                        .checked_mul_i128(i128::from(coeff.as_i64()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = recovered;
                }
                Reduction::SubstitutedScaledCol {
                    col,
                    coeff,
                    rhs,
                    terms,
                    ..
                } => {
                    let mut acc = value::Value::from_i128(i128::from(*rhs));
                    for &(other, a) in terms {
                        let other_slot = usize::try_from(other.get())
                            .map_err(|_| PostsolveError::InvalidIndex)?;
                        let x_other = *primals
                            .get(other_slot)
                            .ok_or(PostsolveError::InvalidIndex)?;
                        let term = x_other
                            .checked_mul_i128(i128::from(a.get()))
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                        acc = acc
                            .checked_sub(term)
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                    }
                    let divided = working::div_exact_u64(acc, coeff.unsigned_abs())
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let recovered = if *coeff < 0 {
                        divided
                            .checked_mul_i128(-1)
                            .ok_or(PostsolveError::ArithmeticOverflow)?
                    } else {
                        divided
                    };
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = recovered;
                }
                Reduction::ParallelMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = value::Value::from_i128(i128::from(col_bounds.lower()));
                    let part_hi = value::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let x_col = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
                Reduction::ParallelScaledMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                    scale,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = value::Value::from_i128(i128::from(col_bounds.lower()))
                        .checked_mul_i128(i128::from(scale.get()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let part_hi = value::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let rem = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_col = working::div_exact_u64(rem, scale.get())
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
                Reduction::ParallelRowMerged { .. } => {}
            }
        }

        Ok(primals)
    }

    /// Uncrushes a reduced-model basis [`snapshot::Snapshot`] (and optional reduced primal iterate)
    /// back onto `orig_model`.
    ///
    /// Preserves exact basis cardinality (`count(Basic) == orig_model.rows()`): unmapped rows
    /// default to `Basic`, substituted column-singleton/doubleton pairs restore the eliminated
    /// structural as `Basic` and its row logical at the tight `row_side`, fixed columns restore
    /// nonbasic at their fixed bound, and parallel-merged pairs split via `reduced_primals` bound
    /// clamping when the partner is basic. When `reduced` carries steepest-edge weights, surviving
    /// mapped basic variables keep their clamped weights while non-bijective or newly basic
    /// positions are marked stale for selective reweighing.
    pub fn restore_basis(
        &self,
        orig_model: &model::Model,
        reduced: &snapshot::Snapshot,
        reduced_primals: Option<&[f64]>,
    ) -> Result<snapshot::Snapshot, PostsolveError> {
        if orig_model.columns() != self.orig_columns || orig_model.rows() != self.orig_rows {
            return Err(PostsolveError::InvalidIndex);
        }
        let expected_red = self.col_map.iter().filter(|m| m.is_some()).count();
        if let Some(rp) = reduced_primals
            && rp.len() != expected_red
        {
            return Err(PostsolveError::LengthMismatch {
                expected: expected_red,
                got: rp.len(),
            });
        }

        let mut col_statuses = vec![snapshot::Status::Lower; self.orig_columns as usize];
        let mut row_statuses = vec![snapshot::Status::Basic; self.orig_rows as usize];
        let mut primals = reduced_primals.map(|_| vec![0.0_f64; self.orig_columns as usize]);

        for (orig_slot, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_col) = mapped {
                let status = reduced
                    .status(*red_col)
                    .ok_or(PostsolveError::InvalidIndex)?;
                *col_statuses
                    .get_mut(orig_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = status;
                if let (Some(rp), Some(p)) = (reduced_primals, primals.as_mut()) {
                    let red_slot =
                        usize::try_from(red_col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let val = *rp.get(red_slot).ok_or(PostsolveError::InvalidIndex)?;
                    *p.get_mut(orig_slot).ok_or(PostsolveError::InvalidIndex)? = val;
                }
            }
        }
        for (orig_r_slot, mapped) in self.row_map.iter().enumerate() {
            if let Some(red_row) = mapped {
                let status = reduced
                    .row_status(*red_row)
                    .ok_or(PostsolveError::InvalidIndex)?;
                *row_statuses
                    .get_mut(orig_r_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = status;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                Reduction::FixedVar { col, value }
                | Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let var = slot::Var::from_slot(col.get());
                    let (orig_lo, orig_hi) = orig_model
                        .boxes()
                        .get(var)
                        .map_or((0, 0), |b| (b.lower(), b.upper()));
                    let steering = orig_model
                        .column_steering()
                        .get(var)
                        .copied()
                        .unwrap_or(column::Steering::NONE);
                    let status = if !steering.lower.is_steering() && *value == orig_lo {
                        snapshot::Status::Lower
                    } else if !steering.upper.is_steering()
                        && (*value == orig_hi || steering.lower.is_steering())
                    {
                        snapshot::Status::Upper
                    } else {
                        snapshot::Status::Lower
                    };
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = status;
                    if let Some(p) = primals.as_mut() {
                        *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = *value as f64;
                    }
                }
                Reduction::SubstitutedCol {
                    col,
                    row,
                    row_side,
                    coeff,
                    rhs,
                    terms,
                } => {
                    restore_substituted_basis_col(
                        SubstitutedColSpec {
                            col: *col,
                            row: *row,
                            row_side: *row_side,
                            divisor: coeff.as_i64(),
                            rhs: *rhs,
                            terms,
                        },
                        &mut col_statuses,
                        &mut row_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::SubstitutedScaledCol {
                    col,
                    row,
                    row_side,
                    coeff,
                    rhs,
                    terms,
                } => {
                    restore_substituted_basis_col(
                        SubstitutedColSpec {
                            col: *col,
                            row: *row,
                            row_side: *row_side,
                            divisor: *coeff,
                            rhs: *rhs,
                            terms,
                        },
                        &mut col_statuses,
                        &mut row_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                } => {
                    restore_parallel_basis_pair(
                        *col,
                        *partner,
                        *partner_bounds,
                        *col_bounds,
                        1.0,
                        &mut col_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelScaledMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                    scale,
                } => {
                    restore_parallel_basis_pair(
                        *col,
                        *partner,
                        *partner_bounds,
                        *col_bounds,
                        scale.get() as f64,
                        &mut col_statuses,
                        primals.as_deref_mut(),
                    )?;
                }
                Reduction::ParallelRowMerged {
                    keeper,
                    absorbed,
                    same_sign,
                    keeper_owns_lower,
                    keeper_owns_upper,
                } => {
                    let keeper_slot =
                        usize::try_from(keeper.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let absorbed_slot = usize::try_from(absorbed.get())
                        .map_err(|_| PostsolveError::InvalidIndex)?;
                    let keeper_status = *row_statuses
                        .get(keeper_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    match keeper_status {
                        snapshot::Status::Lower if !*keeper_owns_lower => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = if *same_sign {
                                snapshot::Status::Lower
                            } else {
                                snapshot::Status::Upper
                            };
                        }
                        snapshot::Status::Upper if !*keeper_owns_upper => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(PostsolveError::InvalidIndex)? = if *same_sign {
                                snapshot::Status::Upper
                            } else {
                                snapshot::Status::Lower
                            };
                        }
                        _ => {}
                    }
                }
            }
        }

        let adapted = build_adapted_weights(self, reduced, &col_statuses, &row_statuses)?;
        let mut all = Vec::with_capacity(col_statuses.len().saturating_add(row_statuses.len()));
        all.extend(col_statuses);
        all.extend(row_statuses);
        match adapted {
            Some(adapted) => snapshot::Snapshot::from_statuses_and_adapted_weights(
                orig_model,
                &all,
                &adapted.weights,
                &adapted.stale_positions,
                Some(reduced),
            )
            .map_err(|_| PostsolveError::InvalidIndex),
            None => snapshot::Snapshot::from_statuses(orig_model, &all)
                .map_err(|_| PostsolveError::InvalidIndex),
        }
    }
}

struct AdaptedWeights {
    weights: Vec<f64>,
    stale_positions: Vec<u32>,
}

fn build_adapted_weights(
    stack: &PostsolveStack,
    reduced: &snapshot::Snapshot,
    col_statuses: &[snapshot::Status],
    row_statuses: &[snapshot::Status],
) -> Result<Option<AdaptedWeights>, PostsolveError> {
    let Some(red_weights) = reduced.carried_weights() else {
        return Ok(None);
    };
    let red_cols = usize::try_from(reduced.columns()).map_err(|_| PostsolveError::InvalidIndex)?;
    let red_rows = usize::try_from(reduced.rows()).map_err(|_| PostsolveError::InvalidIndex)?;
    if red_weights.len() != red_rows {
        return Err(PostsolveError::InvalidIndex);
    }

    let mut red_col_weights = vec![None; red_cols];
    let mut red_row_weights = vec![None; red_rows];
    let mut red_basic_idx = 0_usize;

    for (c_slot, dst) in red_col_weights.iter_mut().enumerate() {
        let col_slot = u32::try_from(c_slot).map_err(|_| PostsolveError::InvalidIndex)?;
        if reduced.column_status_at(col_slot) == Some(snapshot::Status::Basic) {
            *dst = red_weights.get(red_basic_idx).copied();
            red_basic_idx = red_basic_idx.saturating_add(1);
        }
    }
    for (r_slot, dst) in red_row_weights.iter_mut().enumerate() {
        let row_slot = u32::try_from(r_slot).map_err(|_| PostsolveError::InvalidIndex)?;
        if reduced.row_status_at(row_slot) == Some(snapshot::Status::Basic) {
            *dst = red_weights.get(red_basic_idx).copied();
            red_basic_idx = red_basic_idx.saturating_add(1);
        }
    }
    if red_basic_idx != red_weights.len() {
        return Err(PostsolveError::InvalidIndex);
    }

    let mut adapted = Vec::with_capacity(row_statuses.len());
    let mut stale_positions = Vec::new();

    for (orig_c_slot, &status) in col_statuses.iter().enumerate() {
        if status != snapshot::Status::Basic {
            continue;
        }
        let pos = u32::try_from(adapted.len()).map_err(|_| PostsolveError::InvalidIndex)?;
        let mapped = stack
            .col_map
            .get(orig_c_slot)
            .and_then(|entry| *entry)
            .and_then(|red_col| usize::try_from(red_col.get()).ok())
            .and_then(|red_c_slot| red_col_weights.get(red_c_slot).copied().flatten());
        push_adapted_weight(mapped, pos, &mut adapted, &mut stale_positions);
    }

    for (orig_r_slot, &status) in row_statuses.iter().enumerate() {
        if status != snapshot::Status::Basic {
            continue;
        }
        let pos = u32::try_from(adapted.len()).map_err(|_| PostsolveError::InvalidIndex)?;
        let mapped = stack
            .row_map
            .get(orig_r_slot)
            .and_then(|entry| *entry)
            .and_then(|red_row| usize::try_from(red_row.get()).ok())
            .and_then(|red_r_slot| red_row_weights.get(red_r_slot).copied().flatten());
        push_adapted_weight(mapped, pos, &mut adapted, &mut stale_positions);
    }

    Ok(Some(AdaptedWeights {
        weights: adapted,
        stale_positions,
    }))
}

fn push_adapted_weight(
    mapped: Option<f64>,
    pos: u32,
    adapted: &mut Vec<f64>,
    stale_positions: &mut Vec<u32>,
) {
    if let Some(weight) = mapped
        && weight.is_finite()
    {
        adapted.push(weight.clamp(policy::DSE_WEIGHT_FLOOR, policy::WEIGHT_CEILING));
    } else {
        stale_positions.push(pos);
        adapted.push(1.0);
    }
}

struct SubstitutedColSpec<'a> {
    col: column::Id,
    row: row::Id,
    row_side: RowRestSide,
    divisor: i64,
    rhs: i64,
    terms: &'a [(column::Id, term::Coefficient)],
}

fn restore_substituted_basis_col(
    spec: SubstitutedColSpec<'_>,
    col_statuses: &mut [snapshot::Status],
    row_statuses: &mut [snapshot::Status],
    primals: Option<&mut [f64]>,
) -> Result<(), PostsolveError> {
    if spec.divisor == 0 {
        return Err(PostsolveError::ArithmeticOverflow);
    }
    let col_slot = usize::try_from(spec.col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let row_slot = usize::try_from(spec.row.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    *col_statuses
        .get_mut(col_slot)
        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
    *row_statuses
        .get_mut(row_slot)
        .ok_or(PostsolveError::InvalidIndex)? = match spec.row_side {
        RowRestSide::Lower => snapshot::Status::Lower,
        RowRestSide::Upper => snapshot::Status::Upper,
    };
    if let Some(p) = primals {
        let mut acc = spec.rhs as f64;
        for &(other, a) in spec.terms {
            let other_slot =
                usize::try_from(other.get()).map_err(|_| PostsolveError::InvalidIndex)?;
            let x_other = *p.get(other_slot).ok_or(PostsolveError::InvalidIndex)?;
            acc -= x_other * (a.get() as f64);
        }
        *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = acc / (spec.divisor as f64);
    }
    Ok(())
}

fn restore_parallel_basis_pair(
    col: column::Id,
    partner: column::Id,
    partner_bounds: column::Bounds,
    col_bounds: column::Bounds,
    scale_f: f64,
    col_statuses: &mut [snapshot::Status],
    primals: Option<&mut [f64]>,
) -> Result<(), PostsolveError> {
    let partner_slot = usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let col_slot = usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
    let partner_status = *col_statuses
        .get(partner_slot)
        .ok_or(PostsolveError::InvalidIndex)?;
    match partner_status {
        snapshot::Status::Lower | snapshot::Status::Upper => {
            *col_statuses
                .get_mut(col_slot)
                .ok_or(PostsolveError::InvalidIndex)? = partner_status;
            if let Some(p) = primals {
                let (x_part, x_col) = if partner_status == snapshot::Status::Lower {
                    (partner_bounds.lower() as f64, col_bounds.lower() as f64)
                } else {
                    (partner_bounds.upper() as f64, col_bounds.upper() as f64)
                };
                *p.get_mut(partner_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = x_part;
                *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = x_col;
            }
        }
        snapshot::Status::Basic => {
            if let Some(p) = primals {
                let sum_val = *p.get(partner_slot).ok_or(PostsolveError::InvalidIndex)?;
                let col_lo = col_bounds.lower() as f64;
                let part_lo = partner_bounds.lower() as f64;
                let part_hi = partner_bounds.upper() as f64;
                let cand_partner = sum_val - scale_f * col_lo;
                if cand_partner <= part_hi + 1e-9 {
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
                    *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? = col_lo;
                    *p.get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = cand_partner.max(part_lo);
                } else {
                    *col_statuses
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Upper;
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                    *p.get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = part_hi;
                    *p.get_mut(col_slot).ok_or(PostsolveError::InvalidIndex)? =
                        (sum_val - part_hi) / scale_f;
                }
            } else {
                *col_statuses
                    .get_mut(col_slot)
                    .ok_or(PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
            }
        }
    }
    Ok(())
}

/// Errors returned when reconstructing original-model values via [`PostsolveStack::restore_dyadic`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PostsolveError {
    /// Reduced primal vector length did not match the reduced model column count.
    #[error("reduced primal length mismatch: expected {expected}, got {got}")]
    LengthMismatch {
        /// Expected reduced column count.
        expected: usize,
        /// Supplied vector length.
        got: usize,
    },
    /// Internal reduction referenced an out-of-range column index.
    #[error("invalid column index in postsolve stack")]
    InvalidIndex,
    /// Exact 384-bit dyadic arithmetic overflowed during back-substitution.
    #[error("exact arithmetic overflow during postsolve")]
    ArithmeticOverflow,
}

/// Unit sign (`+1` or `-1`) of a substituted equality pivot coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitSign {
    /// Coefficient `+1`.
    Plus,
    /// Coefficient `-1`.
    Minus,
}

impl UnitSign {
    /// Returns `+1` for [`UnitSign::Plus`] and `-1` for [`UnitSign::Minus`].
    pub fn as_i64(self) -> i64 {
        match self {
            UnitSign::Plus => 1,
            UnitSign::Minus => -1,
        }
    }
}

/// Row bound side made tight when substituting a column singleton or equality row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRestSide {
    /// Row logical rests at its lower bound.
    Lower,
    /// Row logical rests at its upper bound.
    Upper,
}

/// Relationship between two parallel columns (`Exact` when identical, `Scaled(k)` when
/// `col = k * partner`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelKind {
    /// Identical constraint column (`col = partner`).
    Exact,
    /// Positive integer-scaled constraint column (`col = scale * partner`).
    Scaled(NonZeroU64),
}

/// Individual exact variable elimination recorded for postsolve reconstruction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Variable fixed at an exact integer value (`l == u`, forcing row, or optimal empty column).
    FixedVar {
        /// Original column handle.
        col: column::Id,
        /// Fixed integer value.
        value: i64,
    },
    /// Unit column singleton substituted out of an exact equation or tight inequality.
    SubstitutedCol {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original eliminated row handle.
        row: row::Id,
        /// Row bound side made tight by the substitution.
        row_side: RowRestSide,
        /// Sign of the coefficient on `col` (`+1` or `-1`).
        coeff: UnitSign,
        /// Right-hand side of the equation when eliminated.
        rhs: i64,
        /// Remaining `(col, coeff)` terms of the equation when eliminated.
        terms: Vec<(column::Id, term::Coefficient)>,
    },
    /// Column singleton substituted out with non-unit nonzero integer coefficient `coeff`.
    SubstitutedScaledCol {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original eliminated row handle.
        row: row::Id,
        /// Row bound side made tight by the substitution.
        row_side: RowRestSide,
        /// Nonzero integer coefficient on `col`.
        coeff: i64,
        /// Right-hand side of the equation when eliminated.
        rhs: i64,
        /// Remaining `(col, coeff)` terms of the equation when eliminated.
        terms: Vec<(column::Id, term::Coefficient)>,
    },
    /// Column fixed at a finite bound because a parallel partner dominates it.
    ParallelFixed {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original dominating partner column handle.
        partner: column::Id,
        /// Fixed integer value of `col`.
        value: i64,
    },
    /// Two equal-cost finite parallel columns merged into `partner`.
    ParallelMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
    },
    /// Two rationally aligned finite parallel columns (`col = scale * partner`) merged into
    /// `partner`.
    ParallelScaledMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
        /// Positive integer column multiplier (`A_col = scale * A_partner`).
        scale: NonZeroU64,
    },
    /// Proportional constraint row `absorbed` merged into `keeper` with tight-side ownership.
    ParallelRowMerged {
        /// Original surviving row handle.
        keeper: row::Id,
        /// Original absorbed/eliminated row handle.
        absorbed: row::Id,
        /// Whether `keeper` and `absorbed` share the same coefficient sign (`sigma_1 == sigma_2`).
        same_sign: bool,
        /// Whether `keeper` owned the active lower bound after merging.
        keeper_owns_lower: bool,
        /// Whether `keeper` owned the active upper bound after merging.
        keeper_owns_upper: bool,
    },
}
