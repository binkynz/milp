//! Deterministic basis adaptation, excess/deficit balancing, and steepest-edge weight transfer
//! when restoring basis snapshots across divergent dynamic cut sets.

use std::cmp;

use milp_core::{domain, row_origin};
use milp_simplex::bound;
use milp_simplex::model as simplex_model;
use milp_simplex::session::{self as simplex_session, snapshot as simplex_snapshot};

use crate::lp_bridge::direct;

mod weights;

const UNMATCHED_ROW: u32 = u32::MAX;

/// Applies `state` directly onto `session`, or adapts its column and base row statuses
/// when row lineage or dynamic cut counts differ across solves of the same lowered model.
pub fn apply_or_adapt(
    state: &super::BasisState,
    lowered: &direct::LoweredModel,
    session: &mut simplex_session::Session,
) -> Result<(), super::BridgeBasisError> {
    let _ = apply_or_adapt_tracked(state, lowered, session, &[])?;

    Ok(())
}

/// Applies `state` directly onto `session` (`Ok(true)`) or adapts column/row statuses
/// (`Ok(false)`) when row lineage or dynamic cut counts differ, matching dynamic cut rows
/// by [`row_origin::RowRef`] when `dst_cut_refs` is supplied.
pub(super) fn apply_or_adapt_tracked(
    state: &super::BasisState,
    lowered: &direct::LoweredModel,
    session: &mut simplex_session::Session,
    dst_cut_refs: &[Option<row_origin::RowRef>],
) -> Result<bool, super::BridgeBasisError> {
    match state.apply(session) {
        Ok(()) => return Ok(true),
        Err(err) if err.is_incompatible() => {}
        Err(other) => return Err(other),
    }

    let model = session.model();
    let Ok(ncols) = usize::try_from(model.columns()) else {
        return Err(super::BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    };
    let Ok(nrows) = usize::try_from(model.rows()) else {
        return Err(super::BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    };
    if usize::try_from(state.snapshot.columns()).ok() != Some(ncols)
        || lowered.col_map.len() != ncols
    {
        return Err(super::BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    }

    let total = ncols.saturating_add(nrows);
    let mut statuses = vec![simplex_snapshot::Status::Basic; total];
    let mut basic_count = nrows;
    for (slot, (entry, &sid)) in statuses
        .iter_mut()
        .take(ncols)
        .zip(lowered.col_map.iter())
        .enumerate()
    {
        let st = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            .unwrap_or_else(|| {
                session
                    .bounds(bound::Target::Column(sid))
                    .map_or(simplex_snapshot::Status::Lower, |b| {
                        default_status_for_bounds(b, None)
                    })
            });
        if st == simplex_snapshot::Status::Basic {
            basic_count = basic_count.saturating_add(1);
        }
        *entry = st;
    }

    let src_rows = usize::try_from(state.snapshot.rows()).unwrap_or(0);
    let lowered_base_rows = usize::try_from(lowered.simplex_model.rows()).unwrap_or(nrows);
    let dst_base_rows = if dst_cut_refs.is_empty() {
        nrows.min(lowered_base_rows)
    } else {
        nrows.saturating_sub(dst_cut_refs.len())
    };
    let src_base_rows = if state.cut_refs.is_empty() {
        usize::try_from(state.snapshot.base_rows())
            .unwrap_or(src_rows)
            .min(src_rows)
    } else {
        src_rows.saturating_sub(state.cut_refs.len())
    };
    let copy_rows = dst_base_rows.min(src_base_rows);

    let has_weights = state.snapshot.carried_weights().is_some();
    let mut matched_src_row = if has_weights {
        vec![UNMATCHED_ROW; nrows]
    } else {
        Vec::new()
    };
    if has_weights {
        for (r_slot, (entry, matched)) in statuses
            .iter_mut()
            .skip(ncols)
            .take(copy_rows)
            .zip(matched_src_row.iter_mut().take(copy_rows))
            .enumerate()
        {
            if let Ok(r_u32) = u32::try_from(r_slot)
                && let Some(st) = state.snapshot.row_status_at(r_u32)
            {
                if st != simplex_snapshot::Status::Basic {
                    basic_count = basic_count.saturating_sub(1);
                }
                *entry = st;
                if r_u32 != UNMATCHED_ROW {
                    *matched = r_u32;
                }
            }
        }
    } else {
        for (r_slot, entry) in statuses.iter_mut().skip(ncols).take(copy_rows).enumerate() {
            if let Ok(r_u32) = u32::try_from(r_slot)
                && let Some(st) = state.snapshot.row_status_at(r_u32)
            {
                if st != simplex_snapshot::Status::Basic {
                    basic_count = basic_count.saturating_sub(1);
                }
                *entry = st;
            }
        }
    }

    if !state.cut_refs.is_empty() && !dst_cut_refs.is_empty() {
        basic_count = match_dynamic_cut_rows(
            &CutMatchLayout {
                state,
                dst_cut_refs,
                src_base_rows,
                dst_base_rows,
                ncols,
                nrows,
            },
            &mut statuses,
            &mut matched_src_row,
            basic_count,
        );
    }

    let balanced = basic_count == nrows;
    if basic_count > nrows {
        balance_excess_basics(
            model,
            session,
            &mut statuses,
            &lowered.col_map,
            basic_count.saturating_sub(nrows),
        );
    } else if basic_count < nrows {
        balance_deficit_basics(&mut statuses, ncols, nrows.saturating_sub(basic_count));
    }

    let adapted = if has_weights {
        match weights::adapt_dse_weights(state, &statuses, ncols, nrows, &matched_src_row) {
            Some(weights::AdaptedDseWeights {
                weights,
                stale_positions,
            }) => {
                let built = if balanced {
                    simplex_snapshot::Snapshot::from_statuses_and_adapted_weights(
                        model,
                        &statuses,
                        &weights,
                        &stale_positions,
                        Some(&state.snapshot),
                    )
                } else {
                    simplex_snapshot::Snapshot::from_statuses_and_weights(
                        model, &statuses, &weights,
                    )
                };
                match built {
                    Ok(snapshot) => snapshot,
                    Err(_) => simplex_snapshot::Snapshot::from_statuses(model, &statuses)?,
                }
            }
            None => simplex_snapshot::Snapshot::from_statuses(model, &statuses)?,
        }
    } else {
        simplex_snapshot::Snapshot::from_statuses(model, &statuses)?
    };
    session.load(&adapted)?;
    if let Some(cross) = &state.crossover {
        session.restore_crossover(cross);
    }

    Ok(false)
}

struct CutMatchLayout<'a> {
    state: &'a super::BasisState,
    dst_cut_refs: &'a [Option<row_origin::RowRef>],
    src_base_rows: usize,
    dst_base_rows: usize,
    ncols: usize,
    nrows: usize,
}

fn match_dynamic_cut_rows(
    layout: &CutMatchLayout<'_>,
    statuses: &mut [simplex_snapshot::Status],
    matched_src_row: &mut [u32],
    mut basic_count: usize,
) -> usize {
    let CutMatchLayout {
        state,
        dst_cut_refs,
        src_base_rows,
        dst_base_rows,
        ncols,
        nrows,
    } = *layout;
    let mut src_entries: Vec<(row_origin::RowRef, u32)> = Vec::with_capacity(state.cut_refs.len());
    for (idx, &maybe_src) in state.cut_refs.iter().enumerate() {
        if let Some(src_ref) = maybe_src
            && let Ok(idx_u32) = u32::try_from(idx)
        {
            src_entries.push((src_ref, idx_u32));
        }
    }
    if src_entries.is_empty() {
        return basic_count;
    }

    let max_dst = nrows.saturating_sub(dst_base_rows);
    let mut dst_entries: Vec<(row_origin::RowRef, u32)> =
        Vec::with_capacity(max_dst.min(dst_cut_refs.len()));
    for (dst_idx, &maybe_ref) in dst_cut_refs.iter().take(max_dst).enumerate() {
        if let Some(dst_ref) = maybe_ref
            && let Ok(dst_u32) = u32::try_from(dst_idx)
        {
            dst_entries.push((dst_ref, dst_u32));
        }
    }
    if dst_entries.is_empty() {
        return basic_count;
    }

    // Sorting both lists ascending by `(RowRef, index)` preserves ascending FIFO pairing
    // within duplicate origin references using two contiguous buffers.
    src_entries.sort_unstable();
    dst_entries.sort_unstable();
    let mut si = 0_usize;
    let mut di = 0_usize;
    while let (Some(&(src_ref, src_idx)), Some(&(dst_ref, dst_idx))) =
        (src_entries.get(si), dst_entries.get(di))
    {
        match src_ref.cmp(&dst_ref) {
            cmp::Ordering::Less => si = si.saturating_add(1),
            cmp::Ordering::Greater => di = di.saturating_add(1),
            cmp::Ordering::Equal => {
                let dst_r_slot = dst_base_rows.saturating_add(dst_idx as usize);
                let src_r_slot = src_base_rows.saturating_add(src_idx as usize);
                if let Ok(src_r_u32) = u32::try_from(src_r_slot)
                    && let Some(st) = state.snapshot.row_status_at(src_r_u32)
                    && let Some(entry) = statuses.get_mut(ncols.saturating_add(dst_r_slot))
                {
                    if *entry == simplex_snapshot::Status::Basic
                        && st != simplex_snapshot::Status::Basic
                    {
                        basic_count = basic_count.saturating_sub(1);
                    } else if *entry != simplex_snapshot::Status::Basic
                        && st == simplex_snapshot::Status::Basic
                    {
                        basic_count = basic_count.saturating_add(1);
                    }
                    *entry = st;
                    if src_r_u32 != UNMATCHED_ROW
                        && let Some(m) = matched_src_row.get_mut(dst_r_slot)
                    {
                        *m = src_r_u32;
                    }
                }
                si = si.saturating_add(1);
                di = di.saturating_add(1);
            }
        }
    }

    basic_count
}

fn default_status_for_bounds(
    bounds: simplex_model::column::Bounds,
    steering: Option<simplex_model::column::Steering>,
) -> simplex_snapshot::Status {
    if let Some(st) = steering {
        if st.lower.is_steering() && !st.upper.is_steering() {
            return simplex_snapshot::Status::Upper;
        }
        if st.upper.is_steering() && !st.lower.is_steering() {
            return simplex_snapshot::Status::Lower;
        }
    }
    if bounds.lower() > -domain::BOUND_LIMIT || bounds.upper() >= domain::BOUND_LIMIT {
        simplex_snapshot::Status::Lower
    } else {
        simplex_snapshot::Status::Upper
    }
}

fn balance_excess_basics(
    model: &simplex_model::Model,
    session: &simplex_session::Session,
    statuses: &mut [simplex_snapshot::Status],
    col_map: &[simplex_model::column::Id],
    mut excess: usize,
) {
    let ncols = col_map.len();

    for (entry, &sid) in statuses.iter_mut().take(ncols).zip(col_map) {
        if excess == 0 {
            return;
        }
        if *entry == simplex_snapshot::Status::Basic
            && let Some(b) = session.bounds(bound::Target::Column(sid))
            && b.lower() == b.upper()
        {
            *entry = default_status_for_bounds(b, None);
            excess = excess.saturating_sub(1);
        }
    }

    let mut deferred_eq: Vec<(usize, simplex_model::row::Id, simplex_model::column::Bounds)> =
        Vec::new();
    for (r_slot, entry) in statuses.iter_mut().skip(ncols).enumerate() {
        if excess == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            continue;
        }
        let Ok(r_u32) = u32::try_from(r_slot) else {
            continue;
        };
        let Some(rid) = model.row_id(r_u32) else {
            continue;
        };
        if session.row_deactivated(rid) {
            continue;
        }
        let Some(b) = session.bounds(bound::Target::Row(rid)) else {
            continue;
        };
        if b.lower() == b.upper() {
            deferred_eq.push((r_slot, rid, b));
            continue;
        }
        *entry = default_status_for_bounds(b, model.steering(bound::Target::Row(rid)));
        excess = excess.saturating_sub(1);
    }

    for (r_slot, rid, b) in deferred_eq {
        if excess == 0 {
            return;
        }
        if let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot)) {
            *entry = default_status_for_bounds(b, model.steering(bound::Target::Row(rid)));
            excess = excess.saturating_sub(1);
        }
    }

    for (entry, &sid) in statuses.iter_mut().take(ncols).zip(col_map) {
        if excess == 0 {
            return;
        }
        if *entry == simplex_snapshot::Status::Basic {
            *entry = session
                .bounds(bound::Target::Column(sid))
                .map_or(simplex_snapshot::Status::Lower, |b| {
                    default_status_for_bounds(b, None)
                });
            excess = excess.saturating_sub(1);
        }
    }

    for (r_slot, entry) in statuses.iter_mut().skip(ncols).enumerate() {
        if excess == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            continue;
        }
        let is_deactivated = u32::try_from(r_slot)
            .ok()
            .and_then(|r_u32| model.row_id(r_u32))
            .is_some_and(|rid| session.row_deactivated(rid));
        if is_deactivated {
            continue;
        }
        *entry = simplex_snapshot::Status::Lower;
        excess = excess.saturating_sub(1);
    }
}

fn balance_deficit_basics(
    statuses: &mut [simplex_snapshot::Status],
    ncols: usize,
    mut deficit: usize,
) {
    for entry in statuses.iter_mut().skip(ncols) {
        if deficit == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            *entry = simplex_snapshot::Status::Basic;
            deficit = deficit.saturating_sub(1);
        }
    }
    for entry in statuses.iter_mut().take(ncols) {
        if deficit == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            *entry = simplex_snapshot::Status::Basic;
            deficit = deficit.saturating_sub(1);
        }
    }
}
