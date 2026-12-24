//! Round execution driver for [`super::CutRound`].

use milp_core::clock;
use milp_model::kernel::cut;
use milp_model::policy;

use super::{phases, prep};
use crate::control as scheduler;
use crate::env as separate;
use crate::pool;
use crate::separator;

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
        if self.policy.enabled.is_off()
            || input.settings.policy.enabled.is_off()
            || input.budget.exhausted()
            || clock::CancelToken::any_cancelled(input.cancel)
        {
            let status = if clock::CancelToken::any_cancelled(input.cancel) {
                separate::SeparationStatus::Cancelled
            } else {
                separate::SeparationStatus::Completed
            };
            return super::CutRoundOutcome {
                accepted: Vec::new(),
                pool_refs: Vec::new(),
                pool_hits: Vec::new(),
                work_spent: 0,
                generated_by_family: [None; cut::SeparatorSlot::ALL.len()],
                work_by_family: [None; cut::SeparatorSlot::ALL.len()],
                structural_skipped_mask: 0,
                status,
                error: None,
            };
        }

        let round_cap = controller.tableau_support_cap(input.orig_nnz);
        input.settings.gomory.support_cap = match (input.settings.gomory.support_cap, round_cap) {
            (Some(user), Some(cap)) => Some(user.min(cap)),
            (user, cap) => user.or(cap),
        };
        let mut work_spent = 0_u64;
        let scan_rate = u64::from(clock.weights().rate(clock::CounterFamily::Scan)).max(1);
        let probe_sub_budget = if input.scope.lineage.is_some() {
            (input.budget.work_remaining / 16).min(clock::DetClock::work_units_to_sub_ticks(16))
        } else {
            (input.budget.work_remaining / 8).min(clock::DetClock::work_units_to_sub_ticks(128))
        };
        let max_dormant_ops = (probe_sub_budget / scan_rate).max(1);
        let min_pool_viol = input.settings.structural.min_violation.approximate();
        let (pool_hits, pool_scan_ops) = cut_pool.probe_violated_budgeted(
            input.relaxation.point,
            input.scope.level,
            input.scope.lineage,
            min_pool_viol,
            input.budget.cuts_remaining,
            max_dormant_ops,
        );
        prep::charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            pool_scan_ops,
            &mut work_spent,
        );

        let can_cache = input.scope.lineage.is_none();
        let cut_rate = u64::from(clock.weights().rate(clock::CounterFamily::Cut)).max(1);
        let proj_op_limit = (input.budget.work_remaining / scan_rate / 4).max(64);
        let proj_needed = input
            .settings
            .families
            .contains(cut::SeparatorSlot::Knapsack)
            || input.settings.families.contains(cut::SeparatorSlot::Mir)
            || input.settings.families.contains(cut::SeparatorSlot::Flow);

        let prepared = phases::prepare_round_bases(
            &input,
            active_cuts,
            phases::BasePrepConfig {
                can_cache,
                scan_rate,
                proj_op_limit,
                proj_needed,
            },
            controller,
            clock,
            &mut work_spent,
        );
        let bases: &[separate::BaseInequality] = if can_cache {
            controller.round_cache.combined_bases.as_slice()
        } else {
            prepared.local_bases.as_slice()
        };
        let derived_vubs_ref: Option<&crate::vub::DerivedVubIndex> = if can_cache {
            controller
                .round_cache
                .derived_vubs
                .as_ref()
                .map(|c| &c.index)
        } else {
            prepared.local_derived_vubs.as_ref()
        };

        let classified = phases::classify::classify_round_families(
            &input,
            bases,
            derived_vubs_ref,
            tableau.as_ref(),
            controller,
            clock,
            &mut work_spent,
        );
        let eff_families = classified.eff_families;
        let has_non_binary_unfixed = classified.has_non_binary_unfixed;
        let int_ratio_ppm = classified.int_ratio_ppm;
        let bases_with_conservation = phases::classify::collect_conservation_bases(
            &input,
            bases,
            derived_vubs_ref,
            phases::classify::ConservationConfig {
                eff_families,
                has_non_binary_unfixed,
                can_cache,
                scan_rate,
            },
            &mut controller.round_cache.cons_presence,
            clock,
            &mut work_spent,
        );
        let mut sep_work_spent = 0_u64;
        let pass_budget = separator::CutPassBudget::new(
            input
                .budget
                .cuts_remaining
                .saturating_mul(super::CANDIDATE_SURPLUS),
            input
                .budget
                .nnz_remaining
                .saturating_mul(super::CANDIDATE_SURPLUS),
            input.budget.work_remaining,
        );
        let mut cand_sink = separator::CandidateSink::new(input.certified)
            .with_limits(pass_budget.remaining_cuts(), pass_budget.remaining_nnz());

        // Active rank-1 cuts are fed only to ZeroHalf so cut rows never flood MIR/Flow/Implied/Cglp
        // or invalidate the static derived-VUB cache across rounds.
        let bases_with_cuts = if input.scope.lineage.is_none()
            && !matches!(input.certified, policy::CertifiedMode::Vipr)
            && eff_families.contains(cut::SeparatorSlot::ZeroHalf)
            && !active_cuts.is_empty()
            && !clock::CancelToken::any_cancelled(input.cancel)
            && !clock.is_frame_expired()
        {
            let cut_base_budget = input.budget.work_remaining.saturating_sub(sep_work_spent) / 4;
            let cut_bases = prep::collect_cut_bases_metered(
                active_cuts,
                input.scope,
                input.relaxation.point,
                cut_base_budget,
                input.cancel,
                clock,
                &mut sep_work_spent,
            );
            work_spent = work_spent.saturating_add(sep_work_spent);
            (!cut_bases.is_empty()).then(|| {
                // Deep copy of every base (terms and row premises) ahead of the cut-row bases.
                let copy_ops = prep::base_copy_ops(bases).max(1);
                let mut copy_sub = 0_u64;
                prep::charge_round_work(clock, clock::CounterFamily::Scan, copy_ops, &mut copy_sub);
                sep_work_spent = sep_work_spent.saturating_add(copy_sub);
                work_spent = work_spent.saturating_add(copy_sub);
                let mut combined = Vec::with_capacity(bases.len().saturating_add(cut_bases.len()));
                combined.extend_from_slice(bases);
                combined.extend(cut_bases);
                combined
            })
        } else {
            None
        };

        let selection = phases::select::RoundSelection::new(&input, active_cuts, controller);
        let structural_skipped_mask = input.settings.families.bits() & !eff_families.bits();
        let mut family_pass = phases::families::FamilyPass {
            input: &input,
            controller: &*controller,
            bases: phases::families::FamilyBases {
                shared: bases,
                with_cuts: bases_with_cuts.as_deref(),
                with_conservation: bases_with_conservation.as_deref(),
                derived_vubs: derived_vubs_ref,
            },
            tableau,
            cut_rate,
            selection: &selection,
            cut_pool: &*cut_pool,
        };
        let pass = family_pass.run(
            phases::families::FamilySchedule {
                families: eff_families,
                int_ratio_ppm,
            },
            pass_budget,
            work_spent,
            &mut cand_sink,
            clock,
        );
        work_spent = work_spent.saturating_add(pass.work_spent);
        let picked = match pass.selected {
            Some(picked) => picked,
            None => selection.select(cand_sink.into_cuts(), cut_pool, clock, &mut work_spent),
        };

        let selected = phases::select::select_and_insert_cuts(
            &input,
            picked,
            clock,
            cut_pool,
            &mut work_spent,
        );
        let accepted = selected.accepted;
        let pool_refs = selected.pool_refs;

        controller.set_starved_families(pass.starved);
        controller.note_escalated_families(pass.escalated);
        controller.observe_round_families(&pass.generated, &accepted, &pass.work);

        super::CutRoundOutcome {
            accepted,
            pool_refs,
            pool_hits,
            work_spent,
            generated_by_family: pass.generated,
            work_by_family: pass.work,
            structural_skipped_mask,
            status: pass.status,
            error: selected.error.or(pass.error),
        }
    }
}
