//! Basis snapshot reconstruction and steepest-edge weight adaptation for postsolve.

use milp_core::index::Key as _;

use crate::model::{self, column, row, term};
use crate::session::snapshot;
use crate::{policy, slot};

impl super::PostsolveStack {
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
    ) -> Result<snapshot::Snapshot, super::PostsolveError> {
        if orig_model.columns() != self.orig_columns || orig_model.rows() != self.orig_rows {
            return Err(super::PostsolveError::InvalidIndex);
        }
        let expected_red = self.col_map.iter().filter(|m| m.is_some()).count();
        if let Some(rp) = reduced_primals
            && rp.len() != expected_red
        {
            return Err(super::PostsolveError::LengthMismatch {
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
                    .ok_or(super::PostsolveError::InvalidIndex)?;
                *col_statuses
                    .get_mut(orig_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)? = status;
                if let (Some(rp), Some(p)) = (reduced_primals, primals.as_mut()) {
                    let red_slot = usize::try_from(red_col.get())
                        .map_err(|_| super::PostsolveError::InvalidIndex)?;
                    let val = *rp
                        .get(red_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)?;
                    *p.get_mut(orig_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = val;
                }
            }
        }
        for (orig_r_slot, mapped) in self.row_map.iter().enumerate() {
            if let Some(red_row) = mapped {
                let status = reduced
                    .row_status(*red_row)
                    .ok_or(super::PostsolveError::InvalidIndex)?;
                *row_statuses
                    .get_mut(orig_r_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)? = status;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                super::Reduction::FixedVar { col, value }
                | super::Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot = usize::try_from(col.get())
                        .map_err(|_| super::PostsolveError::InvalidIndex)?;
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
                        .ok_or(super::PostsolveError::InvalidIndex)? = status;
                    if let Some(p) = primals.as_mut() {
                        *p.get_mut(col_slot)
                            .ok_or(super::PostsolveError::InvalidIndex)? = *value as f64;
                    }
                }
                super::Reduction::SubstitutedCol {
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
                super::Reduction::SubstitutedScaledCol {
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
                super::Reduction::ParallelMerged {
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
                super::Reduction::ParallelScaledMerged {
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
                super::Reduction::ParallelRowMerged {
                    keeper,
                    absorbed,
                    same_sign,
                    keeper_owns_lower,
                    keeper_owns_upper,
                } => {
                    let keeper_slot = usize::try_from(keeper.get())
                        .map_err(|_| super::PostsolveError::InvalidIndex)?;
                    let absorbed_slot = usize::try_from(absorbed.get())
                        .map_err(|_| super::PostsolveError::InvalidIndex)?;
                    let keeper_status = *row_statuses
                        .get(keeper_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)?;
                    match keeper_status {
                        snapshot::Status::Lower if !*keeper_owns_lower => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(super::PostsolveError::InvalidIndex)? =
                                snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(super::PostsolveError::InvalidIndex)? = if *same_sign {
                                snapshot::Status::Lower
                            } else {
                                snapshot::Status::Upper
                            };
                        }
                        snapshot::Status::Upper if !*keeper_owns_upper => {
                            *row_statuses
                                .get_mut(keeper_slot)
                                .ok_or(super::PostsolveError::InvalidIndex)? =
                                snapshot::Status::Basic;
                            *row_statuses
                                .get_mut(absorbed_slot)
                                .ok_or(super::PostsolveError::InvalidIndex)? = if *same_sign {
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
            .map_err(|_| super::PostsolveError::InvalidIndex),
            None => snapshot::Snapshot::from_statuses(orig_model, &all)
                .map_err(|_| super::PostsolveError::InvalidIndex),
        }
    }
}

struct AdaptedWeights {
    weights: Vec<f64>,
    stale_positions: Vec<u32>,
}

fn build_adapted_weights(
    stack: &super::PostsolveStack,
    reduced: &snapshot::Snapshot,
    col_statuses: &[snapshot::Status],
    row_statuses: &[snapshot::Status],
) -> Result<Option<AdaptedWeights>, super::PostsolveError> {
    let Some(red_weights) = reduced.carried_weights() else {
        return Ok(None);
    };
    let red_cols =
        usize::try_from(reduced.columns()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    let red_rows =
        usize::try_from(reduced.rows()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    if red_weights.len() != red_rows {
        return Err(super::PostsolveError::InvalidIndex);
    }

    let mut red_col_weights = vec![None; red_cols];
    let mut red_row_weights = vec![None; red_rows];
    let mut red_basic_idx = 0_usize;

    for (c_slot, dst) in red_col_weights.iter_mut().enumerate() {
        let col_slot = u32::try_from(c_slot).map_err(|_| super::PostsolveError::InvalidIndex)?;
        if reduced.column_status_at(col_slot) == Some(snapshot::Status::Basic) {
            *dst = red_weights.get(red_basic_idx).copied();
            red_basic_idx = red_basic_idx.saturating_add(1);
        }
    }
    for (r_slot, dst) in red_row_weights.iter_mut().enumerate() {
        let row_slot = u32::try_from(r_slot).map_err(|_| super::PostsolveError::InvalidIndex)?;
        if reduced.row_status_at(row_slot) == Some(snapshot::Status::Basic) {
            *dst = red_weights.get(red_basic_idx).copied();
            red_basic_idx = red_basic_idx.saturating_add(1);
        }
    }
    if red_basic_idx != red_weights.len() {
        return Err(super::PostsolveError::InvalidIndex);
    }

    let mut adapted = Vec::with_capacity(row_statuses.len());
    let mut stale_positions = Vec::new();

    for (orig_c_slot, &status) in col_statuses.iter().enumerate() {
        if status != snapshot::Status::Basic {
            continue;
        }
        let pos = u32::try_from(adapted.len()).map_err(|_| super::PostsolveError::InvalidIndex)?;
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
        let pos = u32::try_from(adapted.len()).map_err(|_| super::PostsolveError::InvalidIndex)?;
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
    row_side: super::RowRestSide,
    divisor: i64,
    rhs: i64,
    terms: &'a [(column::Id, term::Coefficient)],
}

fn restore_substituted_basis_col(
    spec: SubstitutedColSpec<'_>,
    col_statuses: &mut [snapshot::Status],
    row_statuses: &mut [snapshot::Status],
    primals: Option<&mut [f64]>,
) -> Result<(), super::PostsolveError> {
    if spec.divisor == 0 {
        return Err(super::PostsolveError::ArithmeticOverflow);
    }
    let col_slot =
        usize::try_from(spec.col.get()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    let row_slot =
        usize::try_from(spec.row.get()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    *col_statuses
        .get_mut(col_slot)
        .ok_or(super::PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
    *row_statuses
        .get_mut(row_slot)
        .ok_or(super::PostsolveError::InvalidIndex)? = match spec.row_side {
        super::RowRestSide::Lower => snapshot::Status::Lower,
        super::RowRestSide::Upper => snapshot::Status::Upper,
    };
    if let Some(p) = primals {
        let mut acc = spec.rhs as f64;
        for &(other, a) in spec.terms {
            let other_slot =
                usize::try_from(other.get()).map_err(|_| super::PostsolveError::InvalidIndex)?;
            let x_other = *p
                .get(other_slot)
                .ok_or(super::PostsolveError::InvalidIndex)?;
            acc -= x_other * (a.get() as f64);
        }
        *p.get_mut(col_slot)
            .ok_or(super::PostsolveError::InvalidIndex)? = acc / (spec.divisor as f64);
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
) -> Result<(), super::PostsolveError> {
    let partner_slot =
        usize::try_from(partner.get()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    let col_slot = usize::try_from(col.get()).map_err(|_| super::PostsolveError::InvalidIndex)?;
    let partner_status = *col_statuses
        .get(partner_slot)
        .ok_or(super::PostsolveError::InvalidIndex)?;
    match partner_status {
        snapshot::Status::Lower | snapshot::Status::Upper => {
            *col_statuses
                .get_mut(col_slot)
                .ok_or(super::PostsolveError::InvalidIndex)? = partner_status;
            if let Some(p) = primals {
                let (x_part, x_col) = if partner_status == snapshot::Status::Lower {
                    (partner_bounds.lower() as f64, col_bounds.lower() as f64)
                } else {
                    (partner_bounds.upper() as f64, col_bounds.upper() as f64)
                };
                *p.get_mut(partner_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)? = x_part;
                *p.get_mut(col_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)? = x_col;
            }
        }
        snapshot::Status::Basic => {
            if let Some(p) = primals {
                let sum_val = *p
                    .get(partner_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)?;
                let col_lo = col_bounds.lower() as f64;
                let part_lo = partner_bounds.lower() as f64;
                let part_hi = partner_bounds.upper() as f64;
                let cand_partner = sum_val - scale_f * col_lo;
                if cand_partner <= part_hi + 1e-9 {
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
                    *p.get_mut(col_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = col_lo;
                    *p.get_mut(partner_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = cand_partner.max(part_lo);
                } else {
                    *col_statuses
                        .get_mut(partner_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = snapshot::Status::Upper;
                    *col_statuses
                        .get_mut(col_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = snapshot::Status::Basic;
                    *p.get_mut(partner_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? = part_hi;
                    *p.get_mut(col_slot)
                        .ok_or(super::PostsolveError::InvalidIndex)? =
                        (sum_val - part_hi) / scale_f;
                }
            } else {
                *col_statuses
                    .get_mut(col_slot)
                    .ok_or(super::PostsolveError::InvalidIndex)? = snapshot::Status::Lower;
            }
        }
    }
    Ok(())
}
