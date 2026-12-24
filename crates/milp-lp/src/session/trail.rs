//! Incremental bound tightening and undo-trail restoration for [`super::ExactLpSession`].

use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_exact::number;
use milp_simplex::{bound as simplex_bound, policy as simplex_policy, session as simplex_session};

use super::model;
use crate::scale;

#[derive(Clone)]
pub(super) struct TrailEntry {
    stamp: u64,
    var_idx: usize,
    prev_scaled_bounds: (Option<i64>, Option<i64>),
    prev_col_scale: number::Rational,
    prev_rescaled: Option<RescaledSnapshot>,
}

impl TrailEntry {
    pub(super) const fn stamp(&self) -> u64 {
        self.stamp
    }
}

#[derive(Clone)]
struct RescaledSnapshot {
    full_bounds: Vec<(Option<i64>, Option<i64>)>,
    col_scales: Vec<number::Rational>,
}

pub(super) struct TrailState<'a> {
    pub(super) model: &'a mut model::SessionModel,
    pub(super) session: &'a mut simplex_session::Session,
    pub(super) policy: simplex_policy::SimplexPolicy,
    pub(super) trail: &'a mut Vec<TrailEntry>,
    pub(super) next_trail_stamp: &'a mut u64,
    pub(super) pivots_offset: &'a mut u64,
}

fn alloc_stamp(next_trail_stamp: &mut u64) -> Result<u64, crate::LpError> {
    let stamp = *next_trail_stamp;
    *next_trail_stamp = next_trail_stamp
        .checked_add(1)
        .ok_or(crate::LpError::Overflow)?;
    Ok(stamp)
}

pub(super) fn tighten_bound(
    state: TrailState<'_>,
    var: crate::Var,
    side: crate::Side,
    value: &number::Rational,
) -> Result<crate::Tightened, crate::LpError> {
    let TrailState {
        model,
        session,
        policy,
        trail,
        next_trail_stamp,
        pivots_offset,
    } = state;
    let idx = var.index();
    let cur_pair = model
        .prime_bounds()
        .get(idx)
        .copied()
        .ok_or(crate::LpError::UnknownVar(var))?;
    let col_scale = model
        .col_scales()
        .get(idx)
        .cloned()
        .ok_or(crate::LpError::UnknownVar(var))?;

    let scaled = value * &col_scale;
    if let Some(scaled_i64) = scaled.as_i128().and_then(|v| i64::try_from(v).ok())
        && domain::Bounds::admits(i128::from(scaled_i64))
    {
        let sid = *model
            .col_ids()
            .get(idx)
            .ok_or(crate::LpError::UnknownVar(var))?;
        let res = session
            .tighten(sid, side.to_core(), scaled_i64)
            .map_err(|err| match err {
                simplex_bound::Error::Widens { .. } => crate::LpError::WidensBound {
                    reason: "bound does not tighten active side",
                },
                simplex_bound::Error::Invariant(fault) => crate::map_simplex_invariant_err(fault),
                other => crate::LpError::Simplex {
                    detail: other.to_string(),
                },
            })?;

        return match res {
            simplex_bound::Tightened::Applied => {
                let stamp = alloc_stamp(next_trail_stamp)?;
                trail.push(TrailEntry {
                    stamp,
                    var_idx: idx,
                    prev_scaled_bounds: cur_pair,
                    prev_col_scale: col_scale,
                    prev_rescaled: None,
                });
                let next_pair = match side {
                    crate::Side::Lower => (Some(scaled_i64), cur_pair.1),
                    crate::Side::Upper => (cur_pair.0, Some(scaled_i64)),
                };
                model.set_prime_bounds(idx, next_pair);
                Ok(crate::Tightened::Applied)
            }
            simplex_bound::Tightened::Unchanged => Ok(crate::Tightened::Unchanged),
            simplex_bound::Tightened::Empty => Ok(crate::Tightened::Empty),
        };
    }

    let crate::scale::EndpointPair {
        lower: cur_lo,
        upper: cur_hi,
    } = model
        .unscaled_bounds(var)
        .ok_or(crate::LpError::UnknownVar(var))?;
    match side {
        crate::Side::Lower => {
            if let Some(ref lo) = cur_lo
                && value < lo
            {
                return Err(crate::LpError::WidensBound {
                    reason: "lower bound is smaller than current lower bound",
                });
            }
            if cur_lo.as_ref() == Some(value) {
                return Ok(crate::Tightened::Unchanged);
            }
            if let Some(ref hi) = cur_hi
                && value > hi
            {
                return Ok(crate::Tightened::Empty);
            }
        }
        crate::Side::Upper => {
            if let Some(ref hi) = cur_hi
                && value > hi
            {
                return Err(crate::LpError::WidensBound {
                    reason: "upper bound is larger than current upper bound",
                });
            }
            if cur_hi.as_ref() == Some(value) {
                return Ok(crate::Tightened::Unchanged);
            }
            if let Some(ref lo) = cur_lo
                && value < lo
            {
                return Ok(crate::Tightened::Empty);
            }
        }
    }

    // Fractional bound relative to active column scale: rescale column `idx` by denominator `d`.
    let target_big = scaled.to_big_rational();
    let mult_rat = number::Rational::from_big(num_rational::BigRational::from_integer(
        target_big.denom().clone(),
    ));
    let new_scale = &col_scale * &mult_rat;

    let new_lo = if side == crate::Side::Lower {
        target_big
            .numer()
            .to_i64()
            .ok_or(crate::LpError::Overflow)
            .map(Some)?
    } else {
        scale_existing_ep(cur_pair.0, &mult_rat)?
    };
    let new_hi = if side == crate::Side::Upper {
        target_big
            .numer()
            .to_i64()
            .ok_or(crate::LpError::Overflow)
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
    let stamp = alloc_stamp(next_trail_stamp)?;
    let (rebuilt, col_ids, row_ids) =
        model::rebuild_simplex_session(&next_bounds, &next_rows, &next_obj, policy)?;

    let prev = model.swap_rescaled(next_bounds, next_rows, next_obj, next_scales);
    trail.push(TrailEntry {
        stamp,
        var_idx: idx,
        prev_scaled_bounds: cur_pair,
        prev_col_scale: col_scale,
        prev_rescaled: Some(RescaledSnapshot {
            full_bounds: prev.full_bounds,
            col_scales: prev.col_scales,
        }),
    });
    model.bump_scale_gen();
    model.set_ids(col_ids, row_ids);
    *pivots_offset = pivots_offset.saturating_add(session.counters().pivots);
    *session = rebuilt;

    Ok(crate::Tightened::Applied)
}

pub(super) fn restore(
    solver_id: u64,
    model: &mut model::SessionModel,
    session: &mut simplex_session::Session,
    policy: simplex_policy::SimplexPolicy,
    trail: &mut Vec<TrailEntry>,
    pivots_offset: &mut u64,
    mark: crate::Mark,
) -> Result<(), crate::LpError> {
    if mark.solver_id() != solver_id || mark.top_len() > trail.len() {
        return Err(crate::LpError::StaleMark);
    }
    let stamp_ok = match (mark.top_len().checked_sub(1), mark.top_stamp()) {
        (None, None) => true,
        (Some(idx), Some(stamp)) => trail.get(idx).is_some_and(|e| e.stamp == stamp),
        _ => false,
    };
    if !stamp_ok {
        return Err(crate::LpError::StaleMark);
    }
    let target_len = mark.top_len();
    let same_scale = mark.scale_gen() == model.scale_gen()
        && trail
            .get(target_len..)
            .is_some_and(|slice| slice.iter().all(|e| e.prev_rescaled.is_none()));

    if same_scale {
        session
            .undo(mark.simplex_mark())
            .map_err(|_| crate::LpError::StaleMark)?;
        while trail.len() > target_len {
            if let Some(entry) = trail.pop() {
                model.set_prime_bounds(entry.var_idx, entry.prev_scaled_bounds);
            }
        }
        return Ok(());
    }

    let cur_scales = model.col_scales();
    let mut next_bounds = model.prime_bounds().to_vec();
    let mut next_scales = cur_scales.to_vec();
    if let Some(entries) = trail.get(target_len..) {
        for entry in entries.iter().rev() {
            if let Some(rs) = &entry.prev_rescaled {
                next_bounds.clone_from(&rs.full_bounds);
                next_scales.clone_from(&rs.col_scales);
            } else {
                if let Some(slot) = next_bounds.get_mut(entry.var_idx) {
                    *slot = entry.prev_scaled_bounds;
                }
                if let Some(cs) = next_scales.get_mut(entry.var_idx) {
                    cs.clone_from(&entry.prev_col_scale);
                }
            }
        }
    }

    // Preserve non-trailed global mutations (appended rows and replaced objectives) by rescaling
    // the current model rows and objective back into the restored column-scale coordinates.
    let mut next_rows = model.rows().to_vec();
    let mut next_obj = model.objective().clone();
    for (col_idx, (cur_s, tgt_s)) in cur_scales.iter().zip(next_scales.iter()).enumerate() {
        if cur_s != tgt_s {
            let ratio = tgt_s.checked_div(cur_s).ok_or(crate::LpError::Overflow)?;
            next_rows = scale::rescale_rows_for_col(&next_rows, col_idx, &ratio)?;
            next_obj = scale::rescale_objective_for_col(&next_obj, col_idx, &ratio)?;
        }
    }

    // Keep scale_gen strictly monotonic across rebuilds so marks from earlier lineages never alias.
    let next_scale_gen = model
        .scale_gen()
        .checked_add(1)
        .ok_or(crate::LpError::Overflow)?;
    // Fresh model lineage after column rescaling starts from the rebuilt session's initial basis.
    let (rebuilt, col_ids, row_ids) =
        model::rebuild_simplex_session(&next_bounds, &next_rows, &next_obj, policy)?;
    trail.truncate(target_len);
    model.restore_rescaled(
        next_bounds,
        next_rows,
        next_obj,
        next_scales,
        next_scale_gen,
    );
    *pivots_offset = pivots_offset.saturating_add(session.counters().pivots);
    *session = rebuilt;
    model.set_ids(col_ids, row_ids);

    Ok(())
}

fn scale_existing_ep(
    ep: Option<i64>,
    mult: &number::Rational,
) -> Result<Option<i64>, crate::LpError> {
    ep.map(|v| {
        (number::Rational::from(i128::from(v)) * mult)
            .as_i128()
            .and_then(|x| i64::try_from(x).ok())
            .ok_or(crate::LpError::Overflow)
    })
    .transpose()
}
