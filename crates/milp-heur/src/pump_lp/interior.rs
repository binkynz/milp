//! Auxiliary interior L1-distance projection simplex session builder.

use std::sync::Arc;

use milp_core::{clock, domain};
use milp_model::kernel::model;
use milp_model::lp_bridge::direct;
use milp_model::policy;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, model as simplex_model, session as simplex_session};

use crate as heur;

#[derive(Clone, Copy, Debug)]
pub(super) struct InteriorPair {
    pub(super) target_col: simplex_model::column::Id,
    pub(super) dist_col: simplex_model::column::Id,
}

pub(super) struct InteriorSession {
    pub(super) orig_col_map: Vec<simplex_model::column::Id>,
    pub(super) pairs: Vec<Option<InteriorPair>>,
    pub(super) simplex: Box<simplex_session::Session>,
    pub(super) dispatch: super::dispatch::ProjectionDispatch,
    pub(super) built_at_epoch: u64,
}

#[derive(Clone, Copy)]
pub(super) struct BaseSimplexView<'a> {
    pub(super) simplex: &'a simplex_session::Session,
    pub(super) col_map: &'a [simplex_model::column::Id],
    pub(super) bound_epoch: u64,
}

fn side_role(ep: domain::Endpoint) -> simplex_model::column::SideRole {
    match ep {
        domain::Endpoint::Finite(_) => simplex_model::column::SideRole::Owned,
        domain::Endpoint::Free => simplex_model::column::SideRole::Steering,
    }
}

#[inline(never)]
pub(super) fn build_interior_session(
    km: &model::Model,
    lp_policy: policy::LpBridgePolicy,
    base: BaseSimplexView<'_>,
    target: &[i64],
    prev_lp: &[f64],
    clock: &mut clock::DetClock,
) -> Result<Option<Box<InteriorSession>>, heur::HeurError> {
    let base_simplex = base.simplex;
    if clock.is_frame_expired() {
        return Ok(None);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut pb = simplex_model::builder::Builder::new();
    let mut orig_col_map = Vec::with_capacity(km.num_cols());
    for (col_slot, col_spec) in km.columns().iter().enumerate() {
        let base_bounds = base
            .col_map
            .get(col_slot)
            .copied()
            .and_then(|base_sid| base_simplex.bounds(bound::Target::Column(base_sid)));
        let (live_lo, live_hi) = super::objective::live_endpoint_bounds(col_spec, base_bounds);
        let bounds =
            domain::Bounds::steered(live_lo, live_hi).map_err(direct::DirectError::from)?;
        let steering = simplex_model::column::Steering::of(side_role(live_lo), side_role(live_hi));
        let sid = pb
            .steered(bounds, steering)
            .map_err(direct::DirectError::from)?;
        orig_col_map.push(sid);
    }

    let mut pairs: Vec<Option<InteriorPair>> = vec![None; km.num_cols()];
    let mut active_pairs: Vec<(usize, InteriorPair)> = Vec::new();
    for (col_slot, col_spec) in km.columns().iter().enumerate() {
        if !super::objective::is_wide_int(col_spec) {
            continue;
        }
        let base_bounds = base
            .col_map
            .get(col_slot)
            .copied()
            .and_then(|base_sid| base_simplex.bounds(bound::Target::Column(base_sid)));
        let (live_lo, live_hi) = super::objective::live_endpoint_bounds(col_spec, base_bounds);
        // The target takes the column's own box, the distance `0..=span` (open with either side).
        // Skip unit boxes (binary) and spans wider than half `BOUND_LIMIT` so `0..=span` stays
        // in range and matches `objective::is_wide_int`.
        let span = match (live_lo.finite(), live_hi.finite()) {
            (Some(lo), Some(hi)) => match hi.checked_sub(lo) {
                Some(span) if span > 1 && span <= domain::BOUND_LIMIT / 2 => {
                    domain::Endpoint::Finite(span)
                }
                _ => continue,
            },
            _ => domain::Endpoint::Free,
        };
        let t_bounds =
            domain::Bounds::steered(live_lo, live_hi).map_err(direct::DirectError::from)?;
        let t_steering =
            simplex_model::column::Steering::of(side_role(live_lo), side_role(live_hi));
        let d_bounds = domain::Bounds::steered(domain::Endpoint::Finite(0), span)
            .map_err(direct::DirectError::from)?;
        let d_steering = simplex_model::column::Steering::of(
            simplex_model::column::SideRole::Owned,
            side_role(span),
        );
        let Ok(target_col) = pb.steered(t_bounds, t_steering) else {
            return Ok(None);
        };
        let Ok(dist_col) = pb.steered(d_bounds, d_steering) else {
            return Ok(None);
        };
        let pair = InteriorPair {
            target_col,
            dist_col,
        };
        if let Some(slot_ref) = pairs.get_mut(col_slot) {
            *slot_ref = Some(pair);
        }
        active_pairs.push((col_slot, pair));
    }

    if active_pairs.is_empty() {
        return Ok(None);
    }

    let empty_terms =
        simplex_model::term::Terms::new(std::iter::empty()).map_err(direct::DirectError::from)?;
    let (mut ob, _) = pb
        .objective(empty_terms)
        .map_err(|rej| direct::DirectError::Builder { error: rej.error() })?;

    let mut row_scan_ops = 0_usize;
    let mut base_rows = 0_usize;
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms_slice = km.linear_terms(row_slot);
        if terms_slice.is_empty() {
            continue;
        }
        row_scan_ops = row_scan_ops.saturating_add(terms_slice.len().max(1));
        if row_scan_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_scan_ops.div_ceil(8)).unwrap_or(1),
            );
            row_scan_ops = 0;
            if clock.is_frame_expired() {
                return Ok(None);
            }
        }
        let mapped = terms_slice.iter().filter_map(|term| {
            orig_col_map
                .get(term.column.slot())
                .copied()
                .map(|sid| (sid, term.coeff))
        });
        let terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, row_spec.range)
            .map_err(direct::DirectError::from)?;
        base_rows = base_rows.saturating_add(1);
    }

    for (card_slot, card_spec) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(card_slot);
        if cols_slice.is_empty() {
            continue;
        }
        row_scan_ops = row_scan_ops.saturating_add(cols_slice.len().max(1));
        if row_scan_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_scan_ops.div_ceil(8)).unwrap_or(1),
            );
            row_scan_ops = 0;
            if clock.is_frame_expired() {
                return Ok(None);
            }
        }
        let mapped = cols_slice.iter().filter_map(|col| {
            orig_col_map
                .get(col.slot())
                .copied()
                .map(|sid| (sid, 1_i64))
        });
        let terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, card_spec.sense.to_domain_range(card_spec.rhs))
            .map_err(direct::DirectError::from)?;
        base_rows = base_rows.saturating_add(1);
    }

    for &(col_slot, pair) in &active_pairs {
        let Some(&x_col) = orig_col_map.get(col_slot) else {
            continue;
        };
        let pos_terms = simplex_model::term::Terms::from_values([
            (pair.dist_col, 1_i64),
            (x_col, -1_i64),
            (pair.target_col, 1_i64),
        ])
        .map_err(direct::DirectError::from)?;
        if ob.row(pos_terms, domain::Range::AtLeast(0)).is_err() {
            return Ok(None);
        }
        let neg_terms = simplex_model::term::Terms::from_values([
            (pair.dist_col, 1_i64),
            (x_col, 1_i64),
            (pair.target_col, -1_i64),
        ])
        .map_err(direct::DirectError::from)?;
        if ob.row(neg_terms, domain::Range::AtLeast(0)).is_err() {
            return Ok(None);
        }
    }
    let rem_ops = row_scan_ops.saturating_add(active_pairs.len().saturating_mul(2));
    if rem_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(rem_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if clock.is_frame_expired() {
        return Ok(None);
    }

    let interior_model = Arc::new(ob.build());
    let mut int_simplex = simplex_session::Session::new(
        Arc::clone(&interior_model),
        super::objective::projection_simplex_policy(lp_policy, false),
    );

    let base_snap = base_simplex.basis(simplex_snapshot::Weights::Drop);
    if usize::try_from(base_snap.columns()) == Ok(orig_col_map.len())
        && usize::try_from(base_snap.rows()) == Ok(base_rows)
    {
        let total = usize::try_from(interior_model.columns())
            .unwrap_or(0)
            .saturating_add(usize::try_from(interior_model.rows()).unwrap_or(0));
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(total.div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut statuses = Vec::with_capacity(total);
        for c_idx in 0..orig_col_map.len() {
            let st = u32::try_from(c_idx)
                .ok()
                .and_then(|u| base_snap.column_status_at(u))
                .unwrap_or(simplex_snapshot::Status::Lower);
            statuses.push(st);
        }
        for _ in &active_pairs {
            statuses.push(simplex_snapshot::Status::Lower);
            statuses.push(simplex_snapshot::Status::Basic);
        }
        for r_idx in 0..base_rows {
            let st = u32::try_from(r_idx)
                .ok()
                .and_then(|u| base_snap.row_status_at(u))
                .unwrap_or(simplex_snapshot::Status::Basic);
            statuses.push(st);
        }
        for &(col_slot, _) in &active_pairs {
            let t_v = target.get(col_slot).copied().unwrap_or(0) as f64;
            let lp_v = prev_lp.get(col_slot).copied().unwrap_or(t_v);
            if lp_v >= t_v {
                statuses.push(simplex_snapshot::Status::Lower);
                statuses.push(simplex_snapshot::Status::Basic);
            } else {
                statuses.push(simplex_snapshot::Status::Basic);
                statuses.push(simplex_snapshot::Status::Lower);
            }
        }
        if let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(&interior_model, &statuses)
            && int_simplex.load(&snap).is_err()
        {
            // The synthesized basis snapshot is only an optional warm-start hint;
            // rebuild a fresh session so a rejected restore never leaves partial state.
            int_simplex = simplex_session::Session::new(
                Arc::clone(&interior_model),
                super::objective::projection_simplex_policy(lp_policy, false),
            );
        }
    }

    Ok(Some(Box::new(InteriorSession {
        orig_col_map,
        pairs,
        simplex: Box::new(int_simplex),
        dispatch: super::dispatch::ProjectionDispatch::default(),
        built_at_epoch: base.bound_epoch,
    })))
}

/// Runs `f` against `interior_slot`, always rewinding `interior.simplex` back to its entry mark.
///
/// If rewinding fails, `interior_slot` is cleared so leaked per-call target bounds cannot persist.
pub(super) fn run_with_interior_mark<T, F>(
    interior_slot: &mut Option<Box<InteriorSession>>,
    f: F,
) -> Result<Option<T>, heur::HeurError>
where
    F: FnOnce(&mut InteriorSession) -> Result<T, direct::DirectError>,
{
    let Some(interior) = interior_slot.as_mut() else {
        return Ok(None);
    };
    let mark = interior.simplex.mark();
    let run = f(interior);
    let undo_res = super::undo_simplex(&mut interior.simplex, mark);
    if undo_res.is_err() {
        *interior_slot = None;
    }
    match run {
        Ok(res) => {
            undo_res?;
            Ok(Some(res))
        }
        Err(err) => Err(super::resolve_interior_unwind(err, undo_res)),
    }
}
