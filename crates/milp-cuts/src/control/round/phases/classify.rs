//! Family eligibility classification and conservation-chain base collection for
//! [`super::super::CutRound`].

use milp_core::clock;
use milp_core::problem::column;
use milp_core::util;
use milp_model::ablation;
use milp_model::kernel::cut;

use super::super::prep;
use crate::control as scheduler;
use crate::env as separate;
use crate::families::mir::aggr as mir_aggr;
use crate::separator;
use crate::settings;

pub(in crate::control::round) struct FamilyClassification {
    pub(in crate::control::round) eff_families: settings::FamilyMask,
    pub(in crate::control::round) has_non_binary_unfixed: bool,
    pub(in crate::control::round) int_ratio_ppm: u64,
}

pub(in crate::control::round) fn classify_round_families(
    input: &super::super::CutRoundInput<'_>,
    bases: &[separate::BaseInequality],
    derived_vubs_ref: Option<&crate::vub::DerivedVubIndex>,
    tableau_opt: Option<&super::super::TableauInput<'_, '_>>,
    controller: &scheduler::CutLoopController,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> FamilyClassification {
    let mut eff_families = if tableau_opt.is_some() && controller.allows_gomory() {
        input.settings.families
    } else {
        input.settings.families.without(cut::SeparatorSlot::Gomory)
    };
    let total_cols = input.model.problem.columns().len();
    let mut int_cols = 0_usize;
    let mut has_unfixed_int = false;
    let mut has_unfixed_binary = false;
    let mut has_non_binary_unfixed = false;
    for (cid, col) in input.model.problem.columns().iter() {
        let is_int = col.integrality() == column::Integrality::Integer;
        if is_int {
            int_cols = int_cols.saturating_add(1);
        }
        let is_fixed = input
            .relaxation
            .col_sides
            .get(cid.slot())
            .and_then(|s| s.exact_lower().zip(s.exact_upper()))
            .is_some_and(|(lo, hi)| lo == hi);
        if is_fixed {
            continue;
        }
        if is_int {
            has_unfixed_int = true;
        }
        if prep::is_unfixed_binary(input.model.problem, input.relaxation.col_sides, cid) {
            has_unfixed_binary = true;
        } else {
            has_non_binary_unfixed = true;
        }
    }
    let has_vubs = crate::vub::iter_all_vubs(input.model.problem, &input.model.structure.vubs)
        .next()
        .is_some()
        || derived_vubs_ref.is_some_and(|d| d.has_any(input.model.problem));
    let has_implications_or_cliques = !input.model.structure.implications.edges().is_empty()
        || !input.model.structure.cliques.records().is_empty()
        || !input.model.structure.gubs.links().is_empty();
    let mut nonunit_scanned = 0_usize;
    let has_nonunit_int_base = bases.iter().any(|base| {
        nonunit_scanned = nonunit_scanned.saturating_add(base.derivation.len());
        base.derivation.terms().any(|(c, a)| {
            a.abs() >= 2
                && input
                    .model
                    .problem
                    .columns()
                    .get(c)
                    .is_some_and(|col| col.integrality() == column::Integrality::Integer)
        })
    });

    if int_cols == 0 || !has_unfixed_int {
        eff_families = settings::FamilyMask::new(0);
    } else {
        if !has_unfixed_binary {
            eff_families = eff_families
                .without(cut::SeparatorSlot::Knapsack)
                .without(cut::SeparatorSlot::Clique)
                .without(cut::SeparatorSlot::Flow)
                .without(cut::SeparatorSlot::Implied);
        } else if !has_non_binary_unfixed && !has_vubs {
            eff_families = eff_families.without(cut::SeparatorSlot::Flow);
        }
        if !has_nonunit_int_base {
            eff_families = eff_families.without(cut::SeparatorSlot::StrongCg);
        }
        if !has_vubs && !has_implications_or_cliques {
            eff_families = eff_families.without(cut::SeparatorSlot::Implied);
        }
    }
    if let Some(overrides) = input.ablation {
        for slot in cut::SeparatorSlot::ALL {
            let comp_id = ablation::ComponentId::Cut(separator::slot_to_family(slot));
            if !overrides.is_enabled(comp_id) {
                eff_families = eff_families.without(slot);
            }
        }
    }
    // Column classification sweep plus the base-term sweep for a non-unit integer coefficient.
    let col_scan_ops = u64::try_from(total_cols)
        .unwrap_or(0)
        .div_ceil(8)
        .saturating_add(util::sat_u64(nonunit_scanned.div_ceil(4)));
    prep::charge_round_work(clock, clock::CounterFamily::Scan, col_scan_ops, work_spent);
    let int_ratio_ppm = int_cols
        .saturating_mul(1_000_000)
        .checked_div(total_cols)
        .and_then(|v| u64::try_from(v).ok())
        .map_or(0, |v| v.min(1_000_000));

    FamilyClassification {
        eff_families,
        has_non_binary_unfixed,
        int_ratio_ppm,
    }
}

pub(in crate::control::round) struct ConservationConfig {
    pub(in crate::control::round) eff_families: settings::FamilyMask,
    pub(in crate::control::round) has_non_binary_unfixed: bool,
    pub(in crate::control::round) can_cache: bool,
    pub(in crate::control::round) scan_rate: u64,
}

pub(in crate::control::round) fn collect_conservation_bases(
    input: &super::super::CutRoundInput<'_>,
    bases: &[separate::BaseInequality],
    derived_vubs_ref: Option<&crate::vub::DerivedVubIndex>,
    cfg: ConservationConfig,
    cons_presence: &mut Option<scheduler::ConservationPresence>,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> super::families::ConservationBases {
    let ConservationConfig {
        eff_families,
        has_non_binary_unfixed,
        can_cache,
        scan_rate,
    } = cfg;
    let cons_needed = input.scope.lineage.is_none()
        && has_non_binary_unfixed
        && *cons_presence != Some(scheduler::ConservationPresence::Absent)
        && (eff_families.contains(cut::SeparatorSlot::Knapsack)
            || eff_families.contains(cut::SeparatorSlot::Mir)
            || eff_families.contains(cut::SeparatorSlot::StrongCg))
        && !clock::CancelToken::any_cancelled(input.cancel)
        && !clock.is_frame_expired();
    if cons_needed {
        let cons_sub_budget = input.budget.work_remaining / 8;
        let cons_op_budget = cons_sub_budget / scan_rate;
        if cons_op_budget > 0 {
            let mut cons_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
            let mut cons_env =
                separate::SeparationEnv::new(input.model, input.relaxation, input.scope)
                    .with_control(separate::PassControl::new(
                        input.settings,
                        cons_op_budget,
                        input.cancel,
                    ))
                    .with_certified(input.certified);
            if let Some(derived) = derived_vubs_ref {
                cons_env = cons_env.with_derived_vubs(derived);
            }
            let mut cons_ops = 0_u64;
            let cons_res = mir_aggr::chain::collect_conservation_chain_bases(
                &cons_env,
                separate::BaseSlices::new(bases),
                &mut cons_ops,
                cons_op_budget,
            );
            if can_cache && cons_res.presence.is_some() {
                *cons_presence = cons_res.presence;
            }
            prep::charge_round_work(
                cons_frame.clock_mut(),
                clock::CounterFamily::Scan,
                cons_ops,
                work_spent,
            );
            if !cons_res.bases.is_empty() {
                // Row-based families walk every shared base again behind the chains.
                let sweep_ops = prep::base_copy_ops(bases).max(1);
                prep::charge_round_work(
                    cons_frame.clock_mut(),
                    clock::CounterFamily::Scan,
                    sweep_ops,
                    work_spent,
                );
            }
            let _ = cons_frame.finish();
            super::families::ConservationBases {
                rows: cons_res.bases,
                placement: cons_res.placement,
            }
        } else {
            super::families::ConservationBases::EMPTY
        }
    } else {
        super::families::ConservationBases::EMPTY
    }
}
