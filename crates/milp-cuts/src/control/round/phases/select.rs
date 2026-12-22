//! Pool selection, in-place tightening, insertion, and NNZ-cap purging for
//! [`super::super::CutRound`].

use milp_core::clock;
use milp_core::problem;
use milp_model::kernel::cut;
use milp_model::policy;

use super::super::prep;
use crate::control as scheduler;
use crate::env as separate;
use crate::pool;
use crate::pool::select as pool_select;
use crate::separator;

pub(in crate::control::round) struct SelectedCutsOutcome {
    pub(in crate::control::round) accepted: Vec<cut::Cut>,
    pub(in crate::control::round) pool_refs: Vec<pool::StampedRowRef>,
    pub(in crate::control::round) error: Option<separator::CutError>,
}

pub(in crate::control::round) struct SelectionContext<'a> {
    pub(in crate::control::round) active_cuts: &'a [separate::ActiveCutSnapshot<'a>],
    pub(in crate::control::round) round_budget_work_cap: u64,
}

pub(in crate::control::round) fn select_and_insert_cuts(
    input: &super::super::CutRoundInput<'_>,
    ctx: SelectionContext<'_>,
    raw_candidates: Vec<cut::Cut>,
    round_clock: &mut clock::DetClock,
    cut_pool: &mut pool::CutPool,
    controller: &scheduler::CutLoopController,
    work_spent: &mut u64,
) -> SelectedCutsOutcome {
    let SelectionContext {
        active_cuts,
        round_budget_work_cap,
    } = ctx;
    let round_budget = separator::CutPassBudget::new(
        input.budget.cuts_remaining,
        input.budget.nnz_remaining,
        round_budget_work_cap,
    );
    let mut round_error: Option<separator::CutError> = None;
    let density = controller.density_control();
    let mut sel_settings = input.settings;
    if density.min_efficacy() > sel_settings.knapsack.min_efficacy.approximate() {
        let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
        if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
            sel_settings.knapsack.min_efficacy = val;
        }
    }
    if density.min_efficacy() > sel_settings.structural.min_efficacy.approximate() {
        let eff_ppm = (density.min_efficacy() * 1_000_000.0).round() as i128;
        if let Some(val) = problem::value::Value::ratio(eff_ppm.max(1), 1_000_000) {
            sel_settings.structural.min_efficacy = val;
        }
    }
    if density.max_cosine_scale() < 1.0 {
        let base_ortho = f64::from(sel_settings.policy.min_ortho_per_mille.get()) / 1_000.0;
        let base_sim = 1.0 - base_ortho;
        let min_sim = base_sim.min(0.75);
        let scaled_sim = (base_sim * density.max_cosine_scale()).max(min_sim);
        let new_ortho_pm = ((1.0 - scaled_sim) * 1_000.0).round().clamp(0.0, 1_000.0) as u32;
        sel_settings.policy.min_ortho_per_mille = policy::PerMille::const_clamped(new_ortho_pm);
    }
    let cuts_budget = if input.budget.cuts_remaining == 0 {
        0
    } else {
        let scaled = u64::try_from(input.budget.cuts_remaining)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(density.round_cap_scale_milli()))
            / 1_000;
        usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
    };

    let cand_nnz_ops = raw_candidates
        .iter()
        .map(|c| u64::try_from(c.support()).unwrap_or(1).div_ceil(4).max(1))
        .fold(0_u64, u64::saturating_add);
    let mut sel_req = pool_select::SelectionRequest::new(
        input.model.problem,
        input.relaxation.col_sides,
        input.relaxation.point,
        input.relaxation.incumbent_point,
        &sel_settings,
        cuts_budget,
        input.budget.nnz_remaining,
    )
    .with_level(input.scope.level)
    .with_active_cuts(active_cuts)
    .with_cut_pool(Some(cut_pool))
    .with_pool_dedup_scope(pool_select::PoolDedupScope::ActiveOnly)
    .with_certified(input.certified)
    .with_lineage(input.scope.lineage)
    .with_node_validity(Some(input.scope.validity));
    if input.orig_nnz > 0 || input.active_lp_nnz > 0 {
        sel_req = sel_req.with_active_lp_footprint(input.orig_nnz, input.active_lp_nnz);
    }
    let selected = pool_select::select_cuts(&sel_req, raw_candidates);
    let select_ops = cand_nnz_ops.saturating_add(selected.work_ops);
    prep::charge_round_work(
        round_clock,
        clock::CounterFamily::Scan,
        select_ops,
        work_spent,
    );

    for (old_rref, new_cut) in selected.replaced_pool_refs {
        if cut_pool.update_in_place(old_rref, new_cut).is_none() {
            round_error = Some(separator::CutError::SinkRejected(
                "in-place pool update missed superseded handle",
            ));
            break;
        }
    }

    let mut pool_budget = separator::CutPassBudget::new(
        input.budget.cuts_remaining,
        input.budget.nnz_remaining,
        round_budget.work_cap(),
    );
    let mut pool_sink =
        separator::PoolCutSink::new(cut_pool, &mut pool_budget, selected.accepted.len());
    if round_error.is_none() {
        for c in selected.accepted {
            if let Err(err) =
                <separator::PoolCutSink<'_> as separator::CutSink>::push_cut(&mut pool_sink, c)
            {
                round_error = Some(err);
                break;
            }
        }
    }
    let (accepted, pool_refs, accepted_rrefs) = pool_sink.finish();
    if round_error.is_none() {
        for c in selected.unselected_valid {
            if cut_pool.len() >= cut_pool.capacity() {
                break;
            }
            if cut_pool.insert_dormant(c).is_none() {
                // Pool capacity is exhausted or slot index space is saturated; stop caching unselected cuts.
                break;
            }
        }
    }
    let nnz_cap = pool_select::pool_nnz_cap(input.orig_nnz);
    if cut_pool.total_nnz() > nnz_cap {
        let purge_ops = cut_pool.purge_dormant_to_nnz_cap(
            nnz_cap,
            Some(input.relaxation.point),
            &accepted_rrefs,
        );
        if purge_ops > 0 {
            prep::charge_round_work(
                round_clock,
                clock::CounterFamily::Scan,
                purge_ops,
                work_spent,
            );
        }
    }

    SelectedCutsOutcome {
        accepted,
        pool_refs,
        error: round_error,
    }
}
