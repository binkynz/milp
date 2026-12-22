//! Base preparation, family eligibility classification, conservation-chain collection, and
//! pool selection phases for [`super::CutRound`].

use milp_core::clock;
use milp_core::problem::{self, column};
use milp_model::ablation;
use milp_model::kernel::cut;
use milp_model::policy;

use super::prep;
use crate::control as scheduler;
use crate::env as separate;
use crate::exact;
use crate::families::mir::aggr as mir_aggr;
use crate::pool;
use crate::pool::select as pool_select;
use crate::separator;
use crate::settings;

pub(super) struct PreparedBases {
    pub(super) local_bases: Vec<separate::BaseInequality>,
    pub(super) local_derived_vubs: Option<crate::vub::DerivedVubIndex>,
}

pub(super) struct BasePrepConfig {
    pub(super) can_cache: bool,
    pub(super) scan_rate: u64,
    pub(super) proj_op_limit: u64,
    pub(super) proj_needed: bool,
}

pub(super) fn prepare_round_bases(
    input: &super::CutRoundInput<'_>,
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    cfg: BasePrepConfig,
    controller: &mut scheduler::CutLoopController,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> PreparedBases {
    let BasePrepConfig {
        can_cache,
        scan_rate,
        proj_op_limit,
        proj_needed,
    } = cfg;
    let prob_validity = input.model.problem.validity();
    let mut local_bases: Vec<separate::BaseInequality> = Vec::new();
    let mut local_derived_vubs: Option<crate::vub::DerivedVubIndex> = None;

    let len2_sig = if can_cache {
        let static_hit = controller.round_cache.problem_validity == Some(prob_validity)
            && controller.round_cache.row_sides.as_slice() == input.relaxation.row_sides;
        prep::charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            prep::side_sweep_ops(input.relaxation.row_sides.len()),
            work_spent,
        );
        if !static_hit {
            let collected = separate::collect_base_inequalities(
                input.model.problem,
                input.relaxation.row_sides,
                prob_validity,
            );
            prep::charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                prep::base_collect_ops(&collected, input.model.problem.constraints().len()),
                work_spent,
            );
            controller.round_cache.row_sides = input.relaxation.row_sides.to_vec();
            prep::charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                prep::side_sweep_ops(input.relaxation.row_sides.len()),
                work_spent,
            );
            controller.round_cache.problem_validity = Some(prob_validity);
            controller.round_cache.static_bases = collected;
            controller.round_cache.proj_ran = false;
            controller.round_cache.projected_bases.clear();
            controller.round_cache.combined_bases.clear();
            controller.round_cache.combined_sig = (0, 0);
            controller.round_cache.derived_vubs = None;
            controller.round_cache.cons_presence = None;
        }

        if proj_needed && !clock.is_frame_expired() {
            let proj_hit = controller.round_cache.proj_ran
                && controller.round_cache.col_sides.as_slice() == input.relaxation.col_sides
                && controller.round_cache.scope_validity == Some(input.scope.validity);
            prep::charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                prep::side_sweep_ops(input.relaxation.col_sides.len()),
                work_spent,
            );
            if !proj_hit {
                let proj_sub_budget = input.budget.work_remaining / 4;
                let mut proj_frame = clock.push_frame_sub_ticks(proj_sub_budget);
                let (projected, proj_ops) = prep::project_facility_bases(
                    input.model.problem,
                    input.relaxation.col_sides,
                    &controller.round_cache.static_bases,
                    input.scope,
                    proj_op_limit,
                    input.cancel,
                );
                prep::charge_round_work(
                    proj_frame.clock_mut(),
                    clock::CounterFamily::Scan,
                    proj_ops,
                    work_spent,
                );
                let _ = proj_frame.finish();
                if !clock::CancelToken::any_cancelled(input.cancel) {
                    controller.round_cache.col_sides = input.relaxation.col_sides.to_vec();
                    prep::charge_round_work(
                        clock,
                        clock::CounterFamily::Scan,
                        prep::side_sweep_ops(input.relaxation.col_sides.len()),
                        work_spent,
                    );
                    controller.round_cache.scope_validity = Some(input.scope.validity);
                    controller.round_cache.projected_bases = projected;
                    controller.round_cache.proj_ran = true;
                    controller.round_cache.combined_bases.clear();
                    controller.round_cache.combined_sig = (0, 0);
                    controller.round_cache.derived_vubs = None;
                }
            }
        } else if controller.round_cache.proj_ran {
            let proj_stale = controller.round_cache.col_sides.as_slice()
                != input.relaxation.col_sides
                || controller.round_cache.scope_validity != Some(input.scope.validity);
            prep::charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                prep::side_sweep_ops(input.relaxation.col_sides.len()),
                work_spent,
            );
            if proj_stale {
                controller.round_cache.proj_ran = false;
                controller.round_cache.projected_bases.clear();
                controller.round_cache.combined_bases.clear();
                controller.round_cache.combined_sig = (0, 0);
                controller.round_cache.derived_vubs = None;
            }
        }

        if controller.round_cache.combined_bases.is_empty()
            && (!controller.round_cache.static_bases.is_empty()
                || !controller.round_cache.projected_bases.is_empty())
        {
            let mut combined = Vec::with_capacity(
                controller
                    .round_cache
                    .static_bases
                    .len()
                    .saturating_add(controller.round_cache.projected_bases.len()),
            );
            combined.extend(controller.round_cache.static_bases.iter().cloned());
            combined.extend(controller.round_cache.projected_bases.iter().cloned());
            controller.round_cache.combined_sig = prep::len2_cut_signature(&combined);
            // Deep copy of every base plus the signature sweep over the two-term bases.
            prep::charge_round_work(
                clock,
                clock::CounterFamily::Scan,
                prep::base_copy_ops(&combined),
                work_spent,
            );
            controller.round_cache.combined_bases = combined;
        }
        controller.round_cache.combined_sig
    } else {
        let collected = separate::collect_base_inequalities(
            input.model.problem,
            input.relaxation.row_sides,
            prob_validity,
        );
        prep::charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            prep::base_collect_ops(&collected, input.model.problem.constraints().len()),
            work_spent,
        );
        local_bases = collected;
        if proj_needed && !clock.is_frame_expired() {
            let proj_sub_budget = input.budget.work_remaining / 4;
            let mut proj_frame = clock.push_frame_sub_ticks(proj_sub_budget);
            let (projected, proj_ops) = prep::project_facility_bases(
                input.model.problem,
                input.relaxation.col_sides,
                &local_bases,
                input.scope,
                proj_op_limit,
                input.cancel,
            );
            prep::charge_round_work(
                proj_frame.clock_mut(),
                clock::CounterFamily::Scan,
                proj_ops,
                work_spent,
            );
            let _ = proj_frame.finish();
            local_bases.extend(projected);
        }
        prep::len2_cut_signature(&local_bases)
    };

    let bases_mut: &mut [separate::BaseInequality] = if can_cache {
        controller.round_cache.combined_bases.as_mut_slice()
    } else {
        local_bases.as_mut_slice()
    };
    prep::prioritize_bases_by_slack(bases_mut, input.relaxation.point);
    // Activity sweep over every base term, the comparison sort of the ranked bases, and the
    // in-place permutation; the active-cut list is swept once alongside.
    let slack_scan_ops = prep::base_copy_ops(bases_mut)
        .saturating_add(exact::merge_ops(bases_mut.len()))
        .saturating_add(u64::try_from(active_cuts.len()).unwrap_or(0).div_ceil(4));
    prep::charge_round_work(
        clock,
        clock::CounterFamily::Scan,
        slack_scan_ops,
        work_spent,
    );

    let bases: &[separate::BaseInequality] = if can_cache {
        controller.round_cache.combined_bases.as_slice()
    } else {
        local_bases.as_slice()
    };

    let derived_vub_hit = can_cache
        && controller
            .round_cache
            .derived_vubs
            .as_ref()
            .is_some_and(|c| c.sig == len2_sig && c.certified == input.certified)
        && controller.round_cache.row_sides.as_slice() == input.relaxation.row_sides
        && controller.round_cache.col_sides.as_slice() == input.relaxation.col_sides
        && controller.round_cache.scope_validity == Some(input.scope.validity);
    if derived_vub_hit {
        prep::charge_round_work(
            clock,
            clock::CounterFamily::Scan,
            prep::side_sweep_ops(
                input
                    .relaxation
                    .row_sides
                    .len()
                    .saturating_add(input.relaxation.col_sides.len()),
            )
            .max(1),
            work_spent,
        );
    } else {
        if can_cache {
            controller.round_cache.derived_vubs = None;
        }
        if !clock.is_frame_expired() {
            let mut vub_frame = clock.push_frame_sub_ticks(input.budget.work_remaining);
            let built_opt = prep::build_derived_vub_index(
                input,
                bases,
                scan_rate,
                vub_frame.clock_mut(),
                work_spent,
            );
            let _ = vub_frame.finish();
            if let Some(built) = built_opt {
                if can_cache {
                    controller.round_cache.row_sides = input.relaxation.row_sides.to_vec();
                    controller.round_cache.col_sides = input.relaxation.col_sides.to_vec();
                    prep::charge_round_work(
                        clock,
                        clock::CounterFamily::Scan,
                        prep::side_sweep_ops(
                            input
                                .relaxation
                                .row_sides
                                .len()
                                .saturating_add(input.relaxation.col_sides.len()),
                        ),
                        work_spent,
                    );
                    controller.round_cache.scope_validity = Some(input.scope.validity);
                    controller.round_cache.derived_vubs = Some(super::super::CachedDerivedVubs {
                        sig: len2_sig,
                        certified: input.certified,
                        index: built,
                    });
                } else {
                    local_derived_vubs = Some(built);
                }
            }
        }
    }
    PreparedBases {
        local_bases,
        local_derived_vubs,
    }
}

pub(super) struct FamilyClassification {
    pub(super) eff_families: settings::FamilyMask,
    pub(super) has_non_binary_unfixed: bool,
    pub(super) int_ratio_ppm: u64,
}

pub(super) fn classify_round_families(
    input: &super::CutRoundInput<'_>,
    bases: &[separate::BaseInequality],
    derived_vubs_ref: Option<&crate::vub::DerivedVubIndex>,
    tableau_opt: Option<&super::TableauInput<'_, '_>>,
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
        let is_int = col.integrality() == problem::column::Integrality::Integer;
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
        .saturating_add(u64::try_from(nonunit_scanned.div_ceil(4)).unwrap_or(u64::MAX));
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

pub(super) struct ConservationConfig {
    pub(super) eff_families: settings::FamilyMask,
    pub(super) has_non_binary_unfixed: bool,
    pub(super) can_cache: bool,
    pub(super) scan_rate: u64,
}

pub(super) fn collect_conservation_bases(
    input: &super::CutRoundInput<'_>,
    bases: &[separate::BaseInequality],
    derived_vubs_ref: Option<&crate::vub::DerivedVubIndex>,
    cfg: ConservationConfig,
    cons_presence: &mut Option<scheduler::ConservationPresence>,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Option<Vec<separate::BaseInequality>> {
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
                bases,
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
            let out = (!cons_res.bases.is_empty()).then(|| {
                let copy_ops = prep::base_copy_ops(bases).max(1);
                prep::charge_round_work(
                    cons_frame.clock_mut(),
                    clock::CounterFamily::Scan,
                    copy_ops,
                    work_spent,
                );
                let mut combined =
                    Vec::with_capacity(cons_res.bases.len().saturating_add(bases.len()));
                combined.extend(cons_res.bases);
                combined.extend(bases.iter().cloned());
                combined
            });
            let _ = cons_frame.finish();
            out
        } else {
            None
        }
    } else {
        None
    }
}

pub(super) struct SelectedCutsOutcome {
    pub(super) accepted: Vec<cut::Cut>,
    pub(super) pool_refs: Vec<pool::StampedRowRef>,
    pub(super) error: Option<separator::CutError>,
}

pub(super) struct SelectionContext<'a> {
    pub(super) active_cuts: &'a [separate::ActiveCutSnapshot<'a>],
    pub(super) round_budget_work_cap: u64,
}

pub(super) fn select_and_insert_cuts(
    input: &super::CutRoundInput<'_>,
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

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::exact;
    use crate::settings;

    #[test]
    fn derived_vub_cache_keys_on_certified_mode_and_clears_stale_projected_bases() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(vec![(x, 1), (y, -50)], domain::Range::AtMost(0), tag(0))
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut st = structure::Structure::extract_from_model(&km, &mut clk);
        // Add an implication edge without support so only non-VIPR seeding records it.
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y, domain::Side::Upper, 0),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 25.0_f64];
        let scope = separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0));
        let budget = scheduler::RoundBudget::new(16, 1024, 1_000_000);
        let cfg = settings::CutSettings::default();
        let mut controller = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            1,
            2,
            1_000_000,
            None,
        );

        let input_std = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Off);
        let mut work = 0_u64;
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: true,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        let cached_std = controller
            .round_cache
            .derived_vubs
            .as_ref()
            .expect("cached std vubs");
        assert_eq!(cached_std.certified, policy::CertifiedMode::Off);
        assert!(cached_std.index.has_any(&prob));

        // Reuse controller in VIPR mode with identical sides/validity: must miss cache and rebuild.
        let input_vipr = input_std.with_certified(policy::CertifiedMode::Vipr);
        let _ = super::prepare_round_bases(
            &input_vipr,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: true,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        let cached_vipr = controller
            .round_cache
            .derived_vubs
            .as_ref()
            .expect("cached vipr vubs");
        assert_eq!(cached_vipr.certified, policy::CertifiedMode::Vipr);

        // Seed a synthetic projected base so proj_ran == true, then flip proj_needed -> false
        // with unchanged row_sides/problem_validity and changed scope_validity.
        let dummy_base = controller
            .round_cache
            .static_bases
            .first()
            .cloned()
            .expect("static base");
        controller.round_cache.proj_ran = true;
        controller.round_cache.projected_bases = vec![dummy_base];
        controller.round_cache.combined_bases = vec![
            controller
                .round_cache
                .static_bases
                .first()
                .cloned()
                .expect("s"),
            controller
                .round_cache
                .projected_bases
                .first()
                .cloned()
                .expect("p"),
        ];
        let static_len = controller.round_cache.static_bases.len();
        let alt_val = validity::Validity::below(milp_core::space::node::NodeId::new(0, 1));
        let other_scope = separate::SeparationScope::root(alt_val, objective::LevelId::new(1));
        let mut alt_col_sides = col_sides.clone();
        if let Some(slot) = alt_col_sides.get_mut(x.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(0, 80).expect("x bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let input_no_proj = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&alt_col_sides, &row_sides, &point),
            other_scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let _ = super::prepare_round_bases(
            &input_no_proj,
            &[],
            super::BasePrepConfig {
                can_cache: true,
                scan_rate: 1,
                proj_op_limit: 64,
                proj_needed: false,
            },
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert!(!controller.round_cache.proj_ran);
        assert!(controller.round_cache.projected_bases.is_empty());
        assert_eq!(controller.round_cache.combined_bases.len(), static_len);
    }

    #[test]
    fn derived_vub_cache_cleared_on_miss_when_frame_expired_or_cancelled() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(vec![(x, 1), (y, -50)], domain::Range::AtMost(0), tag(0))
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut st = structure::Structure::extract_from_model(&km, &mut clk);
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y, domain::Side::Upper, 0),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 25.0_f64];
        let scope = separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0));
        let budget = scheduler::RoundBudget::new(16, 1024, 1_000_000);
        let cfg = settings::CutSettings::default();
        let mut controller = scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            scheduler::ContextMode::Root,
            1,
            2,
            1_000_000,
            None,
        );
        let prep_cfg = |proj_needed| super::BasePrepConfig {
            can_cache: true,
            scan_rate: 1,
            proj_op_limit: 64,
            proj_needed,
        };
        let input_std = round::CutRoundInput::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
            budget,
            cfg,
        )
        .with_certified(policy::CertifiedMode::Off);
        let mut work = 0_u64;

        // Populate cache in CertifiedMode::Off with proj_needed = false so static_hit stays true
        // and proj_ran stays false across the mode switch.
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert_eq!(
            controller
                .round_cache
                .derived_vubs
                .as_ref()
                .map(|c| c.certified),
            Some(policy::CertifiedMode::Off)
        );

        // Switching Off -> Vipr with an expired frame must clear the stale Off cache entry.
        let input_vipr = input_std.with_certified(policy::CertifiedMode::Vipr);
        let mut expired = clk.push_frame_sub_ticks(0);
        let _ = super::prepare_round_bases(
            &input_vipr,
            &[],
            prep_cfg(false),
            &mut controller,
            expired.clock_mut(),
            &mut work,
        );
        let _ = expired.finish();
        assert!(
            controller.round_cache.derived_vubs.is_none(),
            "stale Off derived_vubs must be cleared when Vipr rebuild is skipped on expired frame"
        );

        // Re-populate in CertifiedMode::Off, then switch to Vipr with a cancelled token.
        let _ = super::prepare_round_bases(
            &input_std,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert_eq!(
            controller
                .round_cache
                .derived_vubs
                .as_ref()
                .map(|c| c.certified),
            Some(policy::CertifiedMode::Off)
        );
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let input_vipr_cancelled = input_vipr.with_cancel(Some(&cancel));
        let _ = super::prepare_round_bases(
            &input_vipr_cancelled,
            &[],
            prep_cfg(false),
            &mut controller,
            &mut clk,
            &mut work,
        );
        assert!(
            controller.round_cache.derived_vubs.is_none(),
            "stale Off derived_vubs must be cleared when Vipr rebuild returns None on cancellation"
        );
    }
}
