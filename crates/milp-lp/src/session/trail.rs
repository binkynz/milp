//! Incremental bound tightening and undo-trail restoration for [`super::ExactLpSession`].

use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_exact::number;
use milp_simplex::{bound as simplex_bound, policy as simplex_policy, session as simplex_session};

use super::model::{SessionModel, rebuild_simplex_session};
use crate::{LpError, Mark, MirrorObjective, MirrorRow, Side, Tightened, Var, scale};

#[derive(Clone)]
pub(super) struct TrailEntry {
    scale_gen: u64,
    var_idx: usize,
    prev_scaled_bounds: (Option<i64>, Option<i64>),
    prev_col_scale: number::Rational,
    prev_rescaled: Option<RescaledSnapshot>,
}

#[derive(Clone)]
struct RescaledSnapshot {
    full_bounds: Vec<(Option<i64>, Option<i64>)>,
    rows: Vec<MirrorRow>,
    obj: MirrorObjective,
    col_scales: Vec<number::Rational>,
}

pub(super) struct TrailState<'a> {
    pub(super) model: &'a mut SessionModel,
    pub(super) session: &'a mut simplex_session::Session,
    pub(super) policy: simplex_policy::SimplexPolicy,
    pub(super) trail: &'a mut Vec<TrailEntry>,
    pub(super) pivots_offset: &'a mut u64,
}

pub(super) fn tighten_bound(
    state: TrailState<'_>,
    var: Var,
    side: Side,
    value: &number::Rational,
) -> Result<Tightened, LpError> {
    let TrailState {
        model,
        session,
        policy,
        trail,
        pivots_offset,
    } = state;
    let idx = var.index();
    let cur_pair = model
        .prime_bounds()
        .get(idx)
        .copied()
        .ok_or(LpError::UnknownVar(var))?;
    let col_scale = model
        .col_scales()
        .get(idx)
        .cloned()
        .ok_or(LpError::UnknownVar(var))?;

    let scaled = value * &col_scale;
    if let Some(scaled_i64) = scaled.as_i128().and_then(|v| i64::try_from(v).ok())
        && domain::Bounds::admits(i128::from(scaled_i64))
    {
        let sid = *model.col_ids().get(idx).ok_or(LpError::UnknownVar(var))?;
        let res = session
            .tighten(sid, side.to_core(), scaled_i64)
            .map_err(|err| match err {
                simplex_bound::Error::Widens { .. } => LpError::WidensBound {
                    reason: "bound does not tighten active side",
                },
                other => LpError::Simplex {
                    detail: other.to_string(),
                },
            })?;

        return match res {
            simplex_bound::Tightened::Applied => {
                trail.push(TrailEntry {
                    scale_gen: model.scale_gen(),
                    var_idx: idx,
                    prev_scaled_bounds: cur_pair,
                    prev_col_scale: col_scale,
                    prev_rescaled: None,
                });
                let next_pair = match side {
                    Side::Lower => (Some(scaled_i64), cur_pair.1),
                    Side::Upper => (cur_pair.0, Some(scaled_i64)),
                };
                model.set_prime_bounds(idx, next_pair);
                Ok(Tightened::Applied)
            }
            simplex_bound::Tightened::Unchanged => Ok(Tightened::Unchanged),
            simplex_bound::Tightened::Empty => Ok(Tightened::Empty),
        };
    }

    let (cur_lo, cur_hi) = model.unscaled_bounds(var).ok_or(LpError::UnknownVar(var))?;
    match side {
        Side::Lower => {
            if let Some(ref lo) = cur_lo
                && value < lo
            {
                return Err(LpError::WidensBound {
                    reason: "lower bound is smaller than current lower bound",
                });
            }
            if cur_lo.as_ref() == Some(value) {
                return Ok(Tightened::Unchanged);
            }
            if let Some(ref hi) = cur_hi
                && value > hi
            {
                return Ok(Tightened::Empty);
            }
        }
        Side::Upper => {
            if let Some(ref hi) = cur_hi
                && value > hi
            {
                return Err(LpError::WidensBound {
                    reason: "upper bound is larger than current upper bound",
                });
            }
            if cur_hi.as_ref() == Some(value) {
                return Ok(Tightened::Unchanged);
            }
            if let Some(ref lo) = cur_lo
                && value < lo
            {
                return Ok(Tightened::Empty);
            }
        }
    }

    // Fractional bound relative to active column scale: rescale column `idx` by denominator `d`.
    let target_big = scaled.to_big_rational();
    let mult_rat =
        number::Rational::from_big(BigRational::from_integer(target_big.denom().clone()));
    let new_scale = &col_scale * &mult_rat;

    let new_lo = if side == Side::Lower {
        target_big
            .numer()
            .to_i64()
            .ok_or(LpError::Overflow)
            .map(Some)?
    } else {
        scale_existing_ep(cur_pair.0, &mult_rat)?
    };
    let new_hi = if side == Side::Upper {
        target_big
            .numer()
            .to_i64()
            .ok_or(LpError::Overflow)
            .map(Some)?
    } else {
        scale_existing_ep(cur_pair.1, &mult_rat)?
    };

    let mut next_bounds = model.prime_bounds().to_vec();
    if let Some(slot) = next_bounds.get_mut(idx) {
        *slot = (new_lo, new_hi);
    }
    let mut next_scales = model.col_scales().to_vec();
    if let Some(cs) = next_scales.get_mut(idx) {
        *cs = new_scale;
    }

    let next_rows = scale::rescale_rows_for_col(model.rows(), idx, &mult_rat)?;
    let next_obj = scale::rescale_objective_for_col(model.objective(), idx, &mult_rat)?;
    // Fresh model lineage after column rescaling starts from the rebuilt session's initial basis.
    let (rebuilt, col_ids, row_ids) =
        rebuild_simplex_session(&next_bounds, &next_rows, &next_obj, policy)?;

    let prev = model.swap_rescaled(next_bounds, next_rows, next_obj, next_scales);
    trail.push(TrailEntry {
        scale_gen: model.scale_gen(),
        var_idx: idx,
        prev_scaled_bounds: cur_pair,
        prev_col_scale: col_scale,
        prev_rescaled: Some(RescaledSnapshot {
            full_bounds: prev.full_bounds,
            rows: prev.rows,
            obj: prev.obj,
            col_scales: prev.col_scales,
        }),
    });
    model.bump_scale_gen();
    model.set_ids(col_ids, row_ids);
    *pivots_offset = pivots_offset.saturating_add(session.counters().pivots);
    *session = rebuilt;

    Ok(Tightened::Applied)
}

pub(super) fn restore(
    solver_id: u64,
    model: &mut SessionModel,
    session: &mut simplex_session::Session,
    policy: simplex_policy::SimplexPolicy,
    trail: &mut Vec<TrailEntry>,
    pivots_offset: &mut u64,
    mark: Mark,
) -> Result<(), LpError> {
    if mark.solver_id() != solver_id || mark.top_len() > trail.len() {
        return Err(LpError::StaleMark);
    }
    let target_len = mark.top_len();
    let same_scale = mark.scale_gen() == model.scale_gen()
        && trail
            .get(target_len..)
            .is_some_and(|slice| slice.iter().all(|e| e.prev_rescaled.is_none()));

    if same_scale {
        session
            .undo(mark.simplex_mark())
            .map_err(|_| LpError::StaleMark)?;
        while trail.len() > target_len {
            if let Some(entry) = trail.pop() {
                model.set_prime_bounds(entry.var_idx, entry.prev_scaled_bounds);
            }
        }
        return Ok(());
    }

    while trail.len() > target_len {
        let Some(entry) = trail.pop() else {
            break;
        };
        if let Some(rs) = entry.prev_rescaled {
            model.restore_rescaled(
                rs.full_bounds,
                rs.rows,
                rs.obj,
                rs.col_scales,
                entry.scale_gen,
            );
        } else {
            model.set_prime_bounds(entry.var_idx, entry.prev_scaled_bounds);
            model.set_col_scale(entry.var_idx, entry.prev_col_scale);
        }
    }

    // Fresh model lineage after column rescaling starts from the rebuilt session's initial basis.
    let (rebuilt, col_ids, row_ids) = rebuild_simplex_session(
        model.prime_bounds(),
        model.rows(),
        model.objective(),
        policy,
    )?;
    *pivots_offset = pivots_offset.saturating_add(session.counters().pivots);
    *session = rebuilt;
    model.set_ids(col_ids, row_ids);

    Ok(())
}

fn scale_existing_ep(ep: Option<i64>, mult: &number::Rational) -> Result<Option<i64>, LpError> {
    ep.map(|v| {
        (number::Rational::from(i128::from(v)) * mult)
            .as_i128()
            .and_then(|x| i64::try_from(x).ok())
            .ok_or(LpError::Overflow)
    })
    .transpose()
}
