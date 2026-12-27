//! Round execution driver for [`super::CutRound`].

use milp_core::{clock, row_origin};
use milp_model::kernel::cut;
use milp_model::policy;

use super::{phases, prep};
use crate::control as scheduler;
use crate::env as separate;
use crate::families::mir::cycle;
use crate::pool;

impl super::CutRound {
    /// Runs active families in [`super::SEPARATION_ORDER`] with persistent cross-round
    /// `controller` yields and updates `controller` with per-family observations from the round.
    pub fn run_with_controller(
        &self,
        mut input: super::CutRoundInput<'_>,
        active_cuts: &[separate::ActiveCutSnapshot<'_>],
        tableau: Option<super::TableauInput<'_, '_>>,
        cut_pool: &mut pool::CutPool,
        controller: &mut scheduler::CutLoopController,
        clock: &mut clock::DetClock,
    ) -> super::CutRoundOutcome {
        let is_cancelled = clock::CancelToken::any_cancelled(input.cancel);
        if self.policy.enabled.is_off()
            || input.settings.policy.enabled.is_off()
            || input.budget.exhausted()
            || is_cancelled
        {
            return idle_outcome(is_cancelled);
        }

        let round_cap = controller.tableau_support_cap(input.orig_nnz);
        input.settings.gomory.support_cap = match (input.settings.gomory.support_cap, round_cap) {
            (Some(user), Some(cap)) => Some(user.min(cap)),
            (user, cap) => user.or(cap),
        };

        separate_round(&input, active_cuts, tableau, cut_pool, controller, clock)
    }
}

/// Outcome of a round that does not separate.
const fn idle_outcome(is_cancelled: bool) -> super::CutRoundOutcome {
    super::CutRoundOutcome {
        accepted: Vec::new(),
        pool_refs: Vec::new(),
        pool_hits: Vec::new(),
        work_spent: 0,
        generated_by_family: [None; cut::SeparatorSlot::ALL.len()],
        work_by_family: [None; cut::SeparatorSlot::ALL.len()],
        structural_skipped_mask: 0,
        status: if is_cancelled {
            separate::SeparationStatus::Cancelled
        } else {
            separate::SeparationStatus::Completed
        },
        error: None,
    }
}

/// Probes the pool, prepares the bases, runs the eligible families, and inserts the selected cuts.
fn separate_round(
    input: &super::CutRoundInput<'_>,
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    tableau: Option<super::TableauInput<'_, '_>>,
    cut_pool: &mut pool::CutPool,
    controller: &mut scheduler::CutLoopController,
    clock: &mut clock::DetClock,
) -> super::CutRoundOutcome {
    let mut work_spent = 0_u64;
    let violated = probe_pool(input, cut_pool, clock, &mut work_spent);
    let prep_config = phases::BasePrepConfig::new(input, clock);
    let prepared = phases::prepare_round_bases(
        input,
        active_cuts,
        prep_config,
        controller,
        clock,
        &mut work_spent,
    );
    let bases = prepared.bases(&controller.round_cache.combined_bases);
    let derived_vubs = prepared.derived_vubs(controller.round_cache.derived_vubs.as_ref());
    let classified = phases::classify::classify_round_families(
        input,
        bases,
        derived_vubs,
        tableau.as_ref(),
        controller,
        clock,
        &mut work_spent,
    );
    let conservation_bases = phases::classify::collect_conservation_bases(
        input,
        bases,
        derived_vubs,
        &classified,
        &mut controller.round_cache.cons_presence,
        clock,
        &mut work_spent,
    );
    let families = classified.eff_families;
    let cut_bases = if families.contains(cut::SeparatorSlot::ZeroHalf) {
        collect_cut_bases(input, active_cuts, bases, clock, &mut work_spent)
    } else {
        Vec::new()
    };

    let selection = phases::select::RoundSelection::new(input, active_cuts, &violated, controller);
    let family_pass = phases::families::FamilyPass {
        input,
        controller: &*controller,
        bases: phases::families::FamilyBases {
            shared: bases,
            cuts: &cut_bases,
            conservation: &conservation_bases,
            derived_vubs,
            twins: controller
                .round_cache
                .twins
                .as_ref()
                .map(|held| &held.index),
            cycles: controller.round_cache.cycles.as_ref().map(|index| {
                cycle::RoundCycles::new(
                    index,
                    controller.state().rounds_completed(),
                    controller.state().stagnant_rounds(),
                )
            }),
        },
        tableau,
        cut_rate: u64::from(clock.weights().rate(clock::CounterFamily::Cut)).max(1),
        selection: &selection,
        cut_pool: &*cut_pool,
    };
    let schedule = phases::families::FamilySchedule {
        families,
        int_ratio_ppm: classified.int_ratio_ppm,
    };
    let (pass, picked) = family_pass.run_and_select(schedule, clock, &mut work_spent);
    let selected =
        phases::select::select_and_insert_cuts(input, picked, clock, cut_pool, &mut work_spent);

    controller.set_starved_families(pass.starved);
    controller.note_escalated_families(pass.escalated);
    controller.observe_round_families(&pass.generated, &selected.accepted, &pass.work);

    super::CutRoundOutcome {
        accepted: selected.accepted,
        pool_refs: selected.pool_refs,
        pool_hits: selected.pool_hits,
        work_spent,
        generated_by_family: pass.generated,
        work_by_family: pass.work,
        structural_skipped_mask: input.settings.families.bits() & !families.bits(),
        status: pass.status,
        error: selected.error.or(pass.error),
    }
}

/// Returns the pool cuts violated at the current point, within a small slice of the round's work.
fn probe_pool(
    input: &super::CutRoundInput<'_>,
    cut_pool: &mut pool::CutPool,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Vec<row_origin::StampedPoolRef> {
    let work_remaining = input.budget.work_remaining;
    let probe_budget = if input.scope.lineage.is_some() {
        (work_remaining / 16).min(clock::DetClock::work_units_to_sub_ticks(16))
    } else {
        (work_remaining / 8).min(clock::DetClock::work_units_to_sub_ticks(128))
    };
    let (violated, scan_ops) = cut_pool.probe_violated_budgeted(
        input.relaxation.point,
        input.scope.level,
        input.scope.lineage,
        input.settings.structural.min_violation.approximate(),
        input.budget.cuts_remaining,
        (probe_budget / prep::scan_rate(clock)).max(1),
    );
    prep::charge_scan(clock, scan_ops, work_spent);

    violated
}

/// Collects active rank-1 cuts of a root round as bases for the mod-2 family.
///
/// They go to that family alone, so cut rows never flood the row-based families or invalidate the
/// variable-bound index cached across rounds.
fn collect_cut_bases(
    input: &super::CutRoundInput<'_>,
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    shared: &[separate::BaseInequality],
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Vec<separate::BaseInequality> {
    if input.scope.lineage.is_some()
        || matches!(input.certified, policy::CertifiedMode::Vipr)
        || active_cuts.is_empty()
        || clock::CancelToken::any_cancelled(input.cancel)
        || clock.is_frame_expired()
    {
        return Vec::new();
    }
    let mut collect_work = 0_u64;
    let cut_bases = prep::collect_cut_bases_metered(
        active_cuts,
        input.scope,
        input.relaxation.point,
        input.budget.work_remaining / 4,
        input.cancel,
        clock,
        &mut collect_work,
    );
    *work_spent = work_spent.saturating_add(collect_work);
    if !cut_bases.is_empty() {
        // The mod-2 family walks every shared base again ahead of the cut rows.
        prep::charge_scan(clock, prep::base_copy_ops(shared).max(1), work_spent);
    }

    cut_bases
}
