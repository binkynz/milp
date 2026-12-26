//! Auxiliary interior L1-distance projection simplex session builder.

use std::sync::Arc;

use milp_core::{clock, domain};
use milp_model::kernel::model;
use milp_model::lp_bridge::direct;
use milp_model::policy;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{model as simplex_model, session as simplex_session};

use crate as heur;
use crate::adapter_budget;

#[derive(Clone, Copy, Debug)]
pub(super) struct InteriorPair {
    pub(super) target_col: simplex_model::column::Id,
    pub(super) dist_col: simplex_model::column::Id,
}

pub(super) struct InteriorSession {
    pub(super) orig_col_map: Vec<simplex_model::column::Id>,
    pub(super) pairs: Vec<Option<InteriorPair>>,
    pub(super) simplex: Box<simplex_session::Session>,
    pub(super) dispatch: super::ProjectionDispatch,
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

/// Bounds and steering of one steered column.
fn steered(
    lo: domain::Endpoint,
    hi: domain::Endpoint,
) -> Result<(domain::Bounds, simplex_model::column::Steering), direct::DirectError> {
    let bounds = domain::Bounds::steered(lo, hi)?;

    Ok((
        bounds,
        simplex_model::column::Steering::of(side_role(lo), side_role(hi)),
    ))
}

impl BaseSimplexView<'_> {
    /// Box of a model column as the base session has tightened it.
    fn live_box(
        &self,
        col_slot: usize,
        spec: &model::ColumnSpec,
    ) -> (domain::Endpoint, domain::Endpoint) {
        super::objective::live_col_bounds(self.simplex, self.col_map, col_slot, spec)
    }
}

/// Columns of the interior LP: the model's own, then a target and a distance per wide integer.
struct InteriorColumns {
    orig_col_map: Vec<simplex_model::column::Id>,
    pairs: Vec<Option<InteriorPair>>,
    active_pairs: Vec<(usize, InteriorPair)>,
}

/// Adds the columns to `pb`; `None` when no integer needs a pair or the builder rejects one.
fn add_columns(
    km: &model::Model,
    base: BaseSimplexView<'_>,
    pb: &mut simplex_model::builder::Builder<simplex_model::builder::Pending>,
) -> Result<Option<InteriorColumns>, direct::DirectError> {
    let mut orig_col_map = Vec::with_capacity(km.num_cols());
    for (col_slot, col_spec) in km.columns().iter().enumerate() {
        let (live_lo, live_hi) = base.live_box(col_slot, col_spec);
        let (bounds, steering) = steered(live_lo, live_hi)?;
        orig_col_map.push(pb.steered(bounds, steering)?);
    }

    let mut pairs: Vec<Option<InteriorPair>> = vec![None; km.num_cols()];
    let mut active_pairs: Vec<(usize, InteriorPair)> = Vec::new();
    for (col_slot, col_spec) in km.columns().iter().enumerate() {
        if !super::objective::is_wide_int(col_spec) {
            continue;
        }
        let (live_lo, live_hi) = base.live_box(col_slot, col_spec);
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
        let (t_bounds, t_steering) = steered(live_lo, live_hi)?;
        let (d_bounds, d_steering) = steered(domain::Endpoint::Finite(0), span)?;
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

    Ok((!active_pairs.is_empty()).then_some(InteriorColumns {
        orig_col_map,
        pairs,
        active_pairs,
    }))
}

/// Copies the nonempty linear and cardinality rows and returns how many there are; `None` when the
/// frame expires.
fn copy_rows(
    km: &model::Model,
    orig_col_map: &[simplex_model::column::Id],
    ob: &mut simplex_model::builder::Builder<simplex_model::builder::Objectives>,
    scan: &mut adapter_budget::BatchedScan,
    clock: &mut clock::DetClock,
) -> Result<Option<usize>, direct::DirectError> {
    let mut base_rows = 0_usize;
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms_slice = km.linear_terms(row_slot);
        if terms_slice.is_empty() {
            continue;
        }
        if scan.add(terms_slice.len(), clock) && clock.is_frame_expired() {
            return Ok(None);
        }
        let mapped = terms_slice.iter().filter_map(|term| {
            orig_col_map
                .get(term.column.slot())
                .map(|&sid| (sid, term.coeff))
        });
        let terms = simplex_model::term::Terms::from_values(mapped)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, row_spec.range)?;
        base_rows = base_rows.saturating_add(1);
    }

    for (card_slot, card_spec) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(card_slot);
        if cols_slice.is_empty() {
            continue;
        }
        if scan.add(cols_slice.len(), clock) && clock.is_frame_expired() {
            return Ok(None);
        }
        let mapped = cols_slice
            .iter()
            .filter_map(|col| orig_col_map.get(col.slot()).map(|&sid| (sid, 1_i64)));
        let terms = simplex_model::term::Terms::from_values(mapped)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, card_spec.sense.to_domain_range(card_spec.rhs))?;
        base_rows = base_rows.saturating_add(1);
    }

    Ok(Some(base_rows))
}

/// Adds `dist >= |x - target|` as two rows per pair; returns `false` when the builder rejects one.
fn add_distance_rows(
    cols: &InteriorColumns,
    ob: &mut simplex_model::builder::Builder<simplex_model::builder::Objectives>,
) -> Result<bool, direct::DirectError> {
    for &(col_slot, pair) in &cols.active_pairs {
        let Some(&x_col) = cols.orig_col_map.get(col_slot) else {
            continue;
        };
        for (x_coeff, target_coeff) in [(-1_i64, 1_i64), (1_i64, -1_i64)] {
            let terms = simplex_model::term::Terms::from_values([
                (pair.dist_col, 1_i64),
                (x_col, x_coeff),
                (pair.target_col, target_coeff),
            ])?;
            if ob.row(terms, domain::Range::AtLeast(0)).is_err() {
                return Ok(false);
            }
        }
    }

    Ok(true)
}

/// Extends the base basis to the interior LP: every target starts at its lower bound with the
/// distance basic, and the distance row on the side of `prev_lp` is basic.
fn extended_statuses(
    base_snap: &simplex_snapshot::Snapshot,
    cols: &InteriorColumns,
    base_rows: usize,
    target: &[i64],
    prev_lp: &[f64],
) -> Vec<simplex_snapshot::Status> {
    use simplex_snapshot::Status::{Basic, Lower};

    let pairs = cols.active_pairs.len();
    let mut statuses = Vec::with_capacity(
        cols.orig_col_map
            .len()
            .saturating_add(base_rows)
            .saturating_add(pairs.saturating_mul(4)),
    );
    statuses.extend((0..cols.orig_col_map.len()).map(|c_idx| {
        u32::try_from(c_idx)
            .ok()
            .and_then(|u| base_snap.column_status_at(u))
            .unwrap_or(Lower)
    }));
    statuses.extend((0..pairs).flat_map(|_| [Lower, Basic]));
    statuses.extend((0..base_rows).map(|r_idx| {
        u32::try_from(r_idx)
            .ok()
            .and_then(|u| base_snap.row_status_at(u))
            .unwrap_or(Basic)
    }));
    statuses.extend(cols.active_pairs.iter().flat_map(|&(col_slot, _)| {
        let t_v = target.get(col_slot).copied().unwrap_or(0) as f64;
        let lp_v = prev_lp.get(col_slot).copied().unwrap_or(t_v);
        if lp_v >= t_v {
            [Lower, Basic]
        } else {
            [Basic, Lower]
        }
    }));

    statuses
}

/// Builds the projection LP with explicit L1 distances for wide integers, warm-started from the
/// base basis. `None` when no column needs one or the frame expires.
#[inline(never)]
pub(super) fn build_interior_session(
    km: &model::Model,
    lp_policy: policy::LpBridgePolicy,
    base: BaseSimplexView<'_>,
    target: &[i64],
    prev_lp: &[f64],
    clock: &mut clock::DetClock,
) -> Result<Option<Box<InteriorSession>>, heur::HeurError> {
    if clock.is_frame_expired() {
        return Ok(None);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut pb = simplex_model::builder::Builder::new();
    let Some(cols) = add_columns(km, base, &mut pb)? else {
        return Ok(None);
    };

    let empty_terms =
        simplex_model::term::Terms::new(std::iter::empty()).map_err(direct::DirectError::from)?;
    let (mut ob, _) = pb
        .objective(empty_terms)
        .map_err(|rej| direct::DirectError::Builder { error: rej.error() })?;
    let mut scan = adapter_budget::BatchedScan::new(8);
    let Some(base_rows) = copy_rows(km, &cols.orig_col_map, &mut ob, &mut scan, clock)? else {
        return Ok(None);
    };
    if !add_distance_rows(&cols, &mut ob)? {
        return Ok(None);
    }
    // The distance rows join the last partial batch, however long it gets.
    scan.add(cols.active_pairs.len().saturating_mul(2), clock);
    scan.flush(clock);
    if clock.is_frame_expired() {
        return Ok(None);
    }

    let interior_model = Arc::new(ob.build());
    let new_session = || {
        simplex_session::Session::new(
            Arc::clone(&interior_model),
            super::objective::projection_simplex_policy(lp_policy, false),
        )
    };
    let mut int_simplex = new_session();
    let base_snap = base.simplex.basis(simplex_snapshot::Weights::Drop);
    if usize::try_from(base_snap.columns()) == Ok(cols.orig_col_map.len())
        && usize::try_from(base_snap.rows()) == Ok(base_rows)
    {
        let total = usize::try_from(interior_model.columns())
            .unwrap_or(0)
            .saturating_add(usize::try_from(interior_model.rows()).unwrap_or(0));
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(total.div_ceil(8).max(1)).unwrap_or(1),
        );
        let statuses = extended_statuses(&base_snap, &cols, base_rows, target, prev_lp);
        if let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(&interior_model, &statuses)
            && int_simplex.load(&snap).is_err()
        {
            // The synthesized basis snapshot is only an optional warm-start hint;
            // rebuild a fresh session so a rejected restore never leaves partial state.
            int_simplex = new_session();
        }
    }

    Ok(Some(Box::new(InteriorSession {
        orig_col_map: cols.orig_col_map,
        pairs: cols.pairs,
        simplex: Box::new(int_simplex),
        dispatch: super::ProjectionDispatch::default(),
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
