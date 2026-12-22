//! Uncrushing paused reduced presolve LP iterates back to original-model steering primals.

use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{model as simplex_model, presolve as simplex_presolve};

use crate::lp_bridge::session;

/// Reconstructs original-model steering primals in `col_map` order directly from a paused
/// reduced LP session iterate without mutating or loading `self.simplex`.
pub(super) fn uncrush_pending_iterate_primals(
    pending: &session::PendingPresolveWarm,
    col_map: &[simplex_model::column::Id],
) -> Option<Vec<f64>> {
    let red_iter = pending.red_sess.iterate()?;
    let stack = pending.presolved.stack();
    let orig_cols = usize::try_from(stack.orig_columns()).ok()?;
    let stack_col_map = stack.col_map();
    if stack_col_map.len() > orig_cols {
        return None;
    }

    let has_parallel = stack.steps().iter().any(|step| {
        matches!(
            step,
            simplex_presolve::Reduction::ParallelMerged { .. }
                | simplex_presolve::Reduction::ParallelScaledMerged { .. }
        )
    });

    let mut primals = vec![0.0_f64; orig_cols];
    let mut statuses = if has_parallel {
        vec![simplex_snapshot::Status::Lower; orig_cols]
    } else {
        Vec::new()
    };

    if has_parallel {
        for ((mapped, primal_slot), status_slot) in stack_col_map
            .iter()
            .zip(primals.iter_mut())
            .zip(statuses.iter_mut())
        {
            if let Some(red_col) = mapped {
                *primal_slot = red_iter.value(*red_col).unwrap_or(0.0);
                *status_slot = red_iter
                    .status(*red_col)
                    .unwrap_or(simplex_snapshot::Status::Lower);
            }
        }
    } else {
        for (mapped, primal_slot) in stack_col_map.iter().zip(primals.iter_mut()) {
            if let Some(red_col) = mapped {
                *primal_slot = red_iter.value(*red_col).unwrap_or(0.0);
            }
        }
    }

    for step in stack.steps().iter().rev() {
        match step {
            simplex_presolve::Reduction::FixedVar { col, value }
            | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => {
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = *value as f64;
            }
            simplex_presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                uncrush_substituted_primal(
                    *col,
                    coeff.as_i64() as f64,
                    *rhs,
                    terms,
                    &mut primals,
                    if has_parallel {
                        Some(&mut statuses)
                    } else {
                        None
                    },
                )?;
            }
            simplex_presolve::Reduction::SubstitutedScaledCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                uncrush_substituted_primal(
                    *col,
                    *coeff as f64,
                    *rhs,
                    terms,
                    &mut primals,
                    if has_parallel {
                        Some(&mut statuses)
                    } else {
                        None
                    },
                )?;
            }
            simplex_presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                uncrush_parallel_primal(
                    *col,
                    *partner,
                    *partner_bounds,
                    *col_bounds,
                    1.0,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::ParallelScaledMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
                scale,
            } => {
                uncrush_parallel_primal(
                    *col,
                    *partner,
                    *partner_bounds,
                    *col_bounds,
                    scale.get() as f64,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::ParallelRowMerged { .. } | _ => {}
        }
    }

    let is_identity = col_map.len() == orig_cols
        && col_map
            .iter()
            .enumerate()
            .all(|(i, cid)| usize::try_from(cid.get()).ok() == Some(i));
    if is_identity {
        return Some(primals);
    }

    let mut out = Vec::with_capacity(col_map.len());
    for &cid in col_map {
        let slot = usize::try_from(cid.get()).ok()?;
        out.push(*primals.get(slot)?);
    }
    Some(out)
}

fn uncrush_substituted_primal(
    col: simplex_model::column::Id,
    divisor: f64,
    rhs: i64,
    terms: &[(simplex_model::column::Id, simplex_model::term::Coefficient)],
    primals: &mut [f64],
    statuses: Option<&mut [simplex_snapshot::Status]>,
) -> Option<()> {
    if divisor == 0.0 {
        return None;
    }
    let col_slot = usize::try_from(col.get()).ok()?;
    let mut acc = rhs as f64;
    for &(other, coeff) in terms {
        let other_slot = usize::try_from(other.get()).ok()?;
        acc -= (*primals.get(other_slot)?) * (coeff.get() as f64);
    }
    *primals.get_mut(col_slot)? = acc / divisor;
    if let Some(statuses) = statuses {
        *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Basic;
    }
    Some(())
}

fn uncrush_parallel_primal(
    col: simplex_model::column::Id,
    partner: simplex_model::column::Id,
    partner_bounds: simplex_model::column::Bounds,
    col_bounds: simplex_model::column::Bounds,
    scale_f: f64,
    primals: &mut [f64],
    statuses: &mut [simplex_snapshot::Status],
) -> Option<()> {
    let partner_slot = usize::try_from(partner.get()).ok()?;
    let col_slot = usize::try_from(col.get()).ok()?;
    let partner_status = *statuses.get(partner_slot)?;
    match partner_status {
        simplex_snapshot::Status::Lower | simplex_snapshot::Status::Upper => {
            *statuses.get_mut(col_slot)? = partner_status;
            let (x_part, x_col) = if partner_status == simplex_snapshot::Status::Lower {
                (partner_bounds.lower() as f64, col_bounds.lower() as f64)
            } else {
                (partner_bounds.upper() as f64, col_bounds.upper() as f64)
            };
            *primals.get_mut(partner_slot)? = x_part;
            *primals.get_mut(col_slot)? = x_col;
        }
        simplex_snapshot::Status::Basic => {
            let sum_val = *primals.get(partner_slot)?;
            let col_lo = col_bounds.lower() as f64;
            let part_lo = partner_bounds.lower() as f64;
            let part_hi = partner_bounds.upper() as f64;
            let cand_partner = sum_val - scale_f * col_lo;
            if cand_partner <= part_hi + 1e-9 {
                *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Lower;
                *primals.get_mut(col_slot)? = col_lo;
                *primals.get_mut(partner_slot)? = cand_partner.max(part_lo);
            } else {
                *statuses.get_mut(partner_slot)? = simplex_snapshot::Status::Upper;
                *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Basic;
                *primals.get_mut(partner_slot)? = part_hi;
                *primals.get_mut(col_slot)? = (sum_val - part_hi) / scale_f;
            }
        }
    }
    Some(())
}
