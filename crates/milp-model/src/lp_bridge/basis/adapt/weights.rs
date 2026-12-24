//! Steepest-edge (DSE) weight transfer across adapted basis snapshots.

use milp_simplex::session::snapshot as simplex_snapshot;

use crate::lp_bridge::basis;

// Minimum and maximum finite DSE weights accepted by `Snapshot::from_statuses_and_weights`.
const DSE_WEIGHT_FLOOR: f64 = 1e-4;
const DSE_WEIGHT_CEILING: f64 = f64::from_bits(0x7E70_0000_0000_0000);

fn sanitize_dse_weight(weight: f64) -> f64 {
    if weight.is_finite() {
        weight.clamp(DSE_WEIGHT_FLOOR, DSE_WEIGHT_CEILING)
    } else {
        1.0
    }
}

pub(super) struct AdaptedDseWeights {
    pub(super) weights: Vec<f64>,
    pub(super) stale_positions: Vec<u32>,
}

/// Carries the source weights of surviving basics onto `statuses`, listing the positions whose
/// weight must be recomputed.
///
/// Returns `None` when there is nothing to carry: without a basic structural the basis is the
/// identity, so a load without weights starts from its exact unit norms with no BTRAN.
pub(super) fn adapt_dse_weights(
    state: &basis::BasisState,
    statuses: &[simplex_snapshot::Status],
    ncols: usize,
    nrows: usize,
    matched_src_row: &[u32],
) -> Option<AdaptedDseWeights> {
    if !statuses
        .iter()
        .take(ncols)
        .any(|&status| status == simplex_snapshot::Status::Basic)
    {
        return None;
    }
    let src_weights = state.snapshot.carried_weights()?;
    let src_rows = usize::try_from(state.snapshot.rows()).ok()?;
    if src_weights.len() != src_rows {
        return None;
    }

    let mut adapted = Vec::with_capacity(nrows);
    let mut stale_positions = Vec::new();
    let mut src_basic_idx = 0_usize;

    for (slot, &status) in statuses.iter().take(ncols).enumerate() {
        let was_basic = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            == Some(simplex_snapshot::Status::Basic);
        let src_weight = if was_basic {
            let weight = src_weights.get(src_basic_idx).copied();
            src_basic_idx = src_basic_idx.saturating_add(1);
            weight
        } else {
            None
        };
        if status == simplex_snapshot::Status::Basic {
            adapted.push(sanitize_dse_weight(src_weight.unwrap_or(1.0)));
        }
    }

    // `f64::NAN` acts as a sentinel for unmatched/missing source weights since
    // `sanitize_dse_weight` maps every non-finite value to `1.0`.
    let mut src_row_weights = vec![f64::NAN; src_rows];
    for (r_slot, dst) in src_row_weights.iter_mut().enumerate() {
        let was_basic = u32::try_from(r_slot)
            .ok()
            .and_then(|r| state.snapshot.row_status_at(r))
            == Some(simplex_snapshot::Status::Basic);
        if was_basic {
            if let Some(&w) = src_weights.get(src_basic_idx) {
                *dst = w;
            }
            src_basic_idx = src_basic_idx.saturating_add(1);
        }
    }

    for (&status, &src_r) in statuses
        .iter()
        .skip(ncols)
        .take(nrows)
        .zip(matched_src_row.iter())
    {
        if status == simplex_snapshot::Status::Basic {
            let src_weight = if src_r == super::UNMATCHED_ROW {
                if let Ok(pos) = u32::try_from(adapted.len()) {
                    stale_positions.push(pos);
                }
                1.0
            } else {
                src_row_weights
                    .get(src_r as usize)
                    .copied()
                    .unwrap_or(f64::NAN)
            };
            adapted.push(sanitize_dse_weight(src_weight));
        }
    }

    (adapted.len() == nrows).then_some(AdaptedDseWeights {
        weights: adapted,
        stale_positions,
    })
}
