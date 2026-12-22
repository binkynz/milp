//! Round execution driver for [`super::CutRound`].

use milp_core::clock;
use milp_model::ablation;
use milp_model::kernel::cut;
use milp_model::policy;

use super::{phases, prep};
use crate::control as scheduler;
use crate::env as separate;
use crate::pool;
use crate::separator;
use crate::settings;

impl super::CutRound {
    /// Runs active families in [`super::SEPARATION_ORDER`] with persistent cross-round
    /// `controller` yields and updates `controller` with per-family observations from the round.
    pub fn run_with_controller(
        &self,
        input: super::CutRoundInput<'_>,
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

        let mut generated_by_family = [None; cut::SeparatorSlot::ALL.len()];
        let mut work_by_family = [None; cut::SeparatorSlot::ALL.len()];
        let mut status = separate::SeparationStatus::Completed;
        let mut tableau_opt = tableau;
        let classified = phases::classify::classify_round_families(
            &input,
            bases,
            derived_vubs_ref,
            tableau_opt.as_ref(),
            controller,
            clock,
            &mut work_spent,
        );
        let eff_families = classified.eff_families;
        let has_non_binary_unfixed = classified.has_non_binary_unfixed;
        let int_ratio_ppm = classified.int_ratio_ppm;
        let initial_budgets = controller.allocate_family_budgets_in_round(
            eff_families,
            eff_families,
            input.budget.work_remaining,
            int_ratio_ppm,
        );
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
        let mut remaining_families = eff_families;
        let mut starved_families = settings::FamilyMask::new(0);
        let mut sep_work_spent = 0_u64;
        let mut round_budget = separator::CutPassBudget::new(
            input.budget.cuts_remaining,
            input.budget.nnz_remaining,
            input.budget.work_remaining,
        );
        let mut round_error: Option<separator::CutError> = None;
        let sep_table = separator::builtin_separators();
        let mut cand_sink = separator::CandidateSink::new(input.certified)
            .with_limits(input.budget.cuts_remaining, input.budget.nnz_remaining);
        let mut round_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
        let round_clock = round_frame.clock_mut();

        // Active rank-1 cuts are fed only to ZeroHalf so cut rows never flood MIR/Flow/Implied/Cglp
        // or invalidate the static derived-VUB cache across rounds.
        let bases_with_cuts = if input.scope.lineage.is_none()
            && !matches!(input.certified, policy::CertifiedMode::Vipr)
            && eff_families.contains(cut::SeparatorSlot::ZeroHalf)
            && !active_cuts.is_empty()
            && !clock::CancelToken::any_cancelled(input.cancel)
            && !round_clock.is_frame_expired()
        {
            let cut_base_budget = input.budget.work_remaining.saturating_sub(sep_work_spent) / 4;
            let cut_bases = prep::collect_cut_bases_metered(
                active_cuts,
                input.scope,
                input.relaxation.point,
                cut_base_budget,
                input.cancel,
                round_clock,
                &mut sep_work_spent,
            );
            work_spent = work_spent.saturating_add(sep_work_spent);
            (!cut_bases.is_empty()).then(|| {
                // Deep copy of every base (terms and row premises) ahead of the cut-row bases.
                let copy_ops = prep::base_copy_ops(bases).max(1);
                let mut copy_sub = 0_u64;
                prep::charge_round_work(
                    round_clock,
                    clock::CounterFamily::Scan,
                    copy_ops,
                    &mut copy_sub,
                );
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

        let structural_skipped_mask = input.settings.families.bits() & !eff_families.bits();
        for slot in controller.separation_order() {
            if clock::CancelToken::any_cancelled(input.cancel) {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
            if round_clock.is_frame_expired() {
                break;
            }
            if !eff_families.contains(slot) {
                continue;
            }
            let remaining_global = round_budget.work_cap();
            if remaining_global == 0
                || round_budget.remaining_cuts() == 0
                || round_budget.remaining_nnz() == 0
            {
                break;
            }
            let budgets = if remaining_families == eff_families
                && remaining_global == input.budget.work_remaining
            {
                initial_budgets
            } else {
                controller.allocate_family_budgets_in_round(
                    remaining_families,
                    eff_families,
                    remaining_global,
                    int_ratio_ppm,
                )
            };
            remaining_families = remaining_families.without(slot);
            let slot_idx = slot.bit() as usize;
            let initial_share = initial_budgets
                .get(slot_idx)
                .copied()
                .flatten()
                .unwrap_or(0);
            let redist_cap = match slot {
                cut::SeparatorSlot::Cglp | cut::SeparatorSlot::Implied => initial_share,
                _ => initial_share.saturating_add(initial_share / 4),
            }
            .max(controller.funding_floor(slot));
            let base_fam_sub_budget = budgets
                .get(slot_idx)
                .copied()
                .flatten()
                .unwrap_or(0)
                .min(redist_cap)
                .min(remaining_global);
            let family = separator::slot_to_family(slot);
            let fam_sub_budget = match input.ablation {
                Some(overrides) => overrides
                    .apply_to_budget(ablation::ComponentId::Cut(family), base_fam_sub_budget)
                    .min(remaining_global),
                None => base_fam_sub_budget,
            };
            if fam_sub_budget == 0 {
                continue;
            }
            let fam_budget = if fam_sub_budget >= cut_rate {
                fam_sub_budget / cut_rate
            } else if remaining_global >= cut_rate {
                1
            } else {
                0
            };
            if fam_budget == 0 {
                continue;
            }
            let mut env = separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
                .with_control(separate::PassControl::new(
                    input.settings,
                    fam_budget,
                    input.cancel,
                ))
                .with_certified(input.certified);
            if let Some(derived) = derived_vubs_ref {
                env = env.with_derived_vubs(derived);
            }
            let sep_bases = match slot {
                cut::SeparatorSlot::ZeroHalf => bases_with_cuts.as_deref().unwrap_or(bases),
                cut::SeparatorSlot::Knapsack
                | cut::SeparatorSlot::Mir
                | cut::SeparatorSlot::StrongCg => {
                    bases_with_conservation.as_deref().unwrap_or(bases)
                }
                _ => bases,
            };

            let sep = match sep_table.get(family) {
                Ok(entry) => *entry,
                Err(_) => {
                    round_error = Some(separator::CutError::UnknownFamily {
                        index: family.index(),
                    });
                    break;
                }
            };
            let mut fam_pass_budget = separator::CutPassBudget::new(
                round_budget.remaining_cuts(),
                round_budget.remaining_nnz(),
                fam_sub_budget,
            );
            let mut view =
                separator::SeparatorView::new(&env, sep_bases).with_tableau(tableau_opt.as_mut());
            let sep_out =
                match sep.separate(&mut view, &mut fam_pass_budget, &mut cand_sink, round_clock) {
                    Ok(out) => out,
                    Err(err) => {
                        round_error = Some(err);
                        break;
                    }
                };

            round_budget.consume_work(sep_out.work_sub_ticks);
            round_budget.consume_cuts(sep_out.emitted_cuts, sep_out.emitted_nnz);
            sep_work_spent = sep_work_spent.saturating_add(sep_out.work_sub_ticks);
            work_spent = work_spent.saturating_add(sep_out.work_sub_ticks);
            if let Some(cell) = work_by_family.get_mut(slot_idx) {
                *cell = Some(sep_out.work_sub_ticks);
            }
            if sep_out.emitted_cuts == 0 && sep_out.raw_work >= fam_budget {
                starved_families = starved_families.with(slot);
            }
            if let Some(cell) = generated_by_family.get_mut(slot_idx) {
                *cell = Some(sep_out.emitted_cuts);
            }
            if sep_out.status == separate::SeparationStatus::Cancelled {
                status = separate::SeparationStatus::Cancelled;
                break;
            }
        }
        let raw_candidates = cand_sink.into_cuts();

        let selected = phases::select::select_and_insert_cuts(
            &input,
            phases::select::SelectionContext {
                active_cuts,
                round_budget_work_cap: round_budget.work_cap(),
            },
            raw_candidates,
            round_clock,
            cut_pool,
            controller,
            &mut work_spent,
        );
        let _ = round_frame.finish();
        let accepted = selected.accepted;
        let pool_refs = selected.pool_refs;
        if selected.error.is_some() {
            round_error = selected.error;
        }

        controller.set_starved_families(starved_families);
        controller.observe_round_families(&generated_by_family, &accepted, &work_by_family);

        super::CutRoundOutcome {
            accepted,
            pool_refs,
            pool_hits,
            work_spent,
            generated_by_family,
            work_by_family,
            structural_skipped_mask,
            status,
            error: round_error,
        }
    }
}
