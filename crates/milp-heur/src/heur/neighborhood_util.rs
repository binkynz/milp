//! Shared cost-extraction and metered sort helpers for LNS neighborhood builders.

use milp_core::clock;
use milp_model::kernel::model;

use crate::heur::verify;

pub(super) fn compute_abs_costs(
    km: &model::Model,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> Vec<u64> {
    let mut abs_costs = vec![0_u64; km.num_cols()];
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, active_slot),
    );
    if km.levels().get(active_slot).is_some() {
        for term in km.level_terms(active_slot) {
            if let Some(cell) = abs_costs.get_mut(term.column.slot()) {
                *cell = (*cell).max(term.coeff.unsigned_abs());
            }
        }
    }

    abs_costs
}

pub(super) fn record_sort_ops(len: usize, clock: &mut clock::DetClock) {
    if len > 1 {
        let log_n = usize::try_from(len.ilog2().max(1)).unwrap_or(1);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(len.saturating_mul(log_n).div_ceil(8).max(1)).unwrap_or(1),
        );
    }
}
