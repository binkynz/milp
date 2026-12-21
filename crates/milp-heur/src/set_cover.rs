//! Balas-Carrera dynamic Lagrangian primal heuristic for set-covering,
//! set-partitioning, and VUB-projected binary subproblems.
//!
//! Detects pure-binary covering/partitioning/packing rows, native cardinality
//! constraints, 2-variable VUB projections, and single-binary capacitated row
//! surrogates (`sum w_k x_k <= C u + offset` coupled with demand rows), builds
//! covers via `O(nnz log n)` heap-accelerated greedy selection with packing-aware
//! lookahead, applies two-phase 1-drop set-partitioning and cost-weighted
//! redundancy elimination, and refines multipliers via subgradient optimization
//! and core-cost perturbations.
//!
//! Follows Balas and Carrera (1996), *A Dynamic Subgradient-Based Branch-and-Bound
//! Procedure for Set Covering*, Operations Research 44(6):875-890, Caprara,
//! Fischetti, and Toth (1999), *A Heuristic Method for the Set Covering Problem*,
//! Operations Research 47(5):730-743, and Berthold (2014), *Primal Heuristics in
//! Mixed Integer Programming*, Springer.

use std::sync::Arc;

use milp_core::{clock, space};
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::verify;

mod cover_model;
mod extract;
mod finalize;
mod greedy;
mod lagrangian;

#[cfg(test)]
mod tests;

pub(crate) struct SetCoverSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) row_duals: Option<&'a [f64]>,
}

pub(crate) fn run_set_cover_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: SetCoverSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        Some(heur::RuleFamily::SetCover),
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::completion_stage::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let cover = {
        let mut setup_frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let extracted = cover_model::CoverModel::extract(
            km,
            st,
            opts.local_boxes,
            opts.active_slot,
            opts.row_duals,
            &mut setup_frame,
            cancel,
        );
        let _ = setup_frame.finish();
        let Some(c) = extracted else {
            return Ok(verify::completion_stage::RuleOutcome::None);
        };
        c
    };

    if cover.cover_rows.is_empty() {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(u64::try_from(ncols).unwrap_or(u64::MAX))
            .div_ceil(8)
            .max(1),
    );
    let mut rng = clock::DeterministicRng::new(
        0x5E7C_07E2_u64 ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        clock.worker(),
    );

    let solutions = {
        let mut search_frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let sols =
            lagrangian::run_lagrangian_cover_search(&cover, &mut rng, &mut search_frame, cancel);
        let _ = search_frame.finish();
        sols
    };

    let fctx = finalize::FinalizeCoverContext {
        km,
        shared_model: opts.shared_model,
        st,
        cover: &cover,
        obj_coeffs: &obj_coeffs,
        relaxed: &relaxed,
        has_relaxation: relaxation.is_some(),
        local_boxes: opts.local_boxes,
        lp_policy,
        target,
        cancel,
    };
    finalize::finalize_ranked_solutions(&fctx, solutions, opts.active_slot, cancel, clock)
}
