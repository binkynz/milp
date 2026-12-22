//! Base preparation, family eligibility classification, conservation-chain collection, and
//! pool selection phases for [`super::CutRound`].

pub(super) mod classify;
pub(super) mod families;
pub(super) mod select;

use milp_core::clock;

use super::prep;
use crate::control as scheduler;
use crate::env as separate;
use crate::exact;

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
