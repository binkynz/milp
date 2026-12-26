//! Multi-level lexicographic orchestrator with component analysis, optimal-face fixings,
//! dynamic inter-level decomposition, and fail-closed cancel reassembly.

use std::sync::Arc;

use milp_core::space::coord;
use milp_core::{clock, exec, index, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::{ablation, policy};
use milp_presolve::postsolve;

use crate as search;
use crate::branch::{close_reason, reduced_costs};
use crate::{coordinator, holds, holds_apply, level_events, vipr_bridge};

mod decompose;
mod finalize;
mod gain_carry;
mod loop_step;
mod project;
mod reassemble;
mod transition;

/// Column of the whole problem that each column of a block stands for.
type BlockColumns = index::Vec<coord::BlockCol, coord::OrigCol>;

/// Decomposed or full-problem block tracked across all objective levels.
pub(super) struct ActiveBlock {
    /// Column of the whole problem per block column, or `None` when the block is the whole problem.
    orig_col_map: Option<BlockColumns>,
    working: holds::LexWorkingClone,
    warm_starts: Vec<Vec<number::Rational>>,
    local_exact_holds: Vec<(problem::objective::LevelId, number::Rational)>,
    last_postsolve: Option<Arc<postsolve::Postsolve>>,
    last_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    last_reading: Option<number::Rational>,
    cached_reduced: Option<coordinator::CachedReducedState>,
    resumable: Option<coordinator::ResumableBlockState>,
    settled_optimal: bool,
}

pub(super) enum InitialBlocks {
    Infeasible,
    Ready {
        blocks: Vec<ActiveBlock>,
        fixed_parent_cols: Vec<Option<i64>>,
        all_fixed_obj_offsets: Vec<i128>,
        prep_sub_ticks: u64,
        prep_stats: clock::UnweightedStats,
    },
}

/// Bundled request inputs for [`solve_all_levels_with_ablation`].
pub(crate) struct LevelsSolveRequest<'a> {
    pub(crate) problem: &'a problem::Problem,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) level_overrides: &'a [(problem::objective::LevelId, policy::MipPolicy)],
    pub(crate) ablation: &'a ablation::AblationOverrides,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) warm_starts: &'a [Vec<number::Rational>],
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Orchestrates all declared lexicographic objective levels honoring per-component
/// [`ablation::AblationOverrides`].
pub(crate) fn solve_all_levels_with_ablation(
    req: LevelsSolveRequest<'_>,
    observer: &mut dyn search::SearchObserver,
) -> Result<search::SolveOutcome, search::SearchError> {
    let LevelsSolveRequest {
        problem,
        mip_policy: mip_policy_in,
        level_overrides: level_overrides_in,
        ablation: ablation_ov,
        execution,
        warm_starts,
        cancel,
    } = req;
    let (base_policy, eff_overrides) =
        vipr_bridge::apply_symmetry_ablation(mip_policy_in, level_overrides_in, ablation_ov);
    let mip_policy = &base_policy;
    let level_overrides = eff_overrides.as_slice();
    let level_defs: Vec<(problem::objective::LevelId, problem::objective::Level)> = problem
        .objectives()
        .levels()
        .map(|(id, lvl)| (id, *lvl))
        .collect();
    if level_defs.is_empty() {
        return Err(search::SearchError::Model {
            detail: "problem contains zero objective levels".to_owned(),
        });
    }

    let first_id = level_defs
        .first()
        .map_or_else(|| problem::objective::LevelId::new(0), |(id, _)| *id);
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(level_events::cancelled_early_outcome(first_id));
    }

    let num_levels = level_defs.len();
    let first_policy = decompose::policy_for_level(mip_policy, level_overrides, first_id);

    let (
        mut blocks,
        mut fixed_parent_cols,
        mut all_fixed_obj_offsets,
        cumulative_sub_ticks,
        cumulative_stats,
    ) = match decompose::build_initial_blocks(problem, &level_defs, first_policy, warm_starts)? {
        InitialBlocks::Infeasible => {
            return Ok(level_events::infeasible_outcome(first_id, 0, 0));
        }
        InitialBlocks::Ready {
            blocks,
            fixed_parent_cols,
            all_fixed_obj_offsets,
            prep_sub_ticks,
            prep_stats,
        } => (
            blocks,
            fixed_parent_cols,
            all_fixed_obj_offsets,
            prep_sub_ticks,
            prep_stats,
        ),
    };

    let initial_prep_sub_ticks = cumulative_sub_ticks;
    let mut hold_table = holds::HoldTable::new(num_levels, 1);
    let mut level_outcomes = Vec::with_capacity(num_levels);
    let mut total_metrics = metrics::Metrics::new();
    if initial_prep_sub_ticks > 0 {
        total_metrics.record_phase(metrics::Phase::Presolve, initial_prep_sub_ticks);
    }
    let mut total_heur = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    total_heur.set_ablation_overrides(ablation_ov.clone());
    let mut lex_coordinator = holds::LexLevelCoordinator::new(first_id);

    let mut acc = loop_step::LevelAccumulators {
        cumulative_sub_ticks,
        cumulative_stats,
        total_metrics,
        total_closes: close_reason::CloseCounts::default(),
        total_heur,
        final_ray: None,
        final_opt: None,
        final_vipr_status: crate::ViprStatus::NotRequested,
        #[cfg(feature = "vipr")]
        final_vipr_proof: None,
        #[cfg(feature = "vipr")]
        level_vipr_proofs: Vec::with_capacity(num_levels),
    };
    let mut final_status = search::SolveStatus::Optimal;
    let mut first_unsettled_reason: Option<clock::StopReason> = None;
    let mut next_level = holds_apply::HoldStatus::Consistent;

    for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
        let is_last = lvl_idx + 1 == num_levels;
        let level_policy = decompose::policy_for_level(mip_policy, level_overrides, lvl_id);
        let lex_pol = &level_policy.search.lex_hold;
        if lvl_idx > 0 && !lex_pol.quiet_sublevel_logs.is_on() {
            observer.on_event(&search::SearchEvent::StageEntered {
                stage: search::DriverStage::LexHoldTransition,
                level: lvl_id,
            });
        }

        if next_level == holds_apply::HoldStatus::Infeasible {
            let lo = search::LevelOutcome {
                level: lvl_id,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: 0,
                work_spent_sub_ticks: 0,
                incumbent_trail: search::IncumbentTrail::default(),
            };
            observer.on_event(&search::SearchEvent::LexLevelSettled {
                outcome: lo.clone(),
            });
            level_outcomes.push(lo);
            final_status = search::SolveStatus::Infeasible;
            break;
        }

        if lvl_idx > 0 {
            // Telemetry only: the carried point is this level's first incumbent.
            for b in &mut blocks {
                b.working.carried_incumbent = b
                    .working
                    .carried_incumbent
                    .take()
                    .map(search::IncumbentRecord::with_fresh_lineage);
            }
        }

        blocks.sort_by_key(|b| {
            let p = &b.working.current_problem;
            let first_col = b
                .orig_col_map
                .as_ref()
                .and_then(|m| m.values().first().map(|c| c.slot()))
                .unwrap_or(0);
            (p.constraints().len(), p.columns().len(), first_col)
        });

        let num_blocks = blocks.len();
        let fixed_offset_here = project::level_offset(&all_fixed_obj_offsets, lvl_idx)?;
        let single_unmapped_parent = num_blocks == 1
            && blocks.first().is_some_and(|b| b.orig_col_map.is_none())
            && fixed_parent_cols.iter().all(Option::is_none);

        let pass_res = loop_step::run_level_block_passes(
            &loop_step::LevelRunContext {
                mip_policy,
                level_policy,
                execution,
                cancel,
                lvl_idx,
                lvl_id,
                fixed_offset_here,
                initial_prep_sub_ticks,
                single_unmapped_parent,
            },
            &mut blocks,
            &mut acc,
            observer,
        )?;
        let mut level_work = pass_res.level_work;

        let comb_inc = reassemble::combine_with_fixed_offset(
            fixed_offset_here,
            &pass_res.block_readings,
            blocks.is_empty(),
        );
        let comb_dual = reassemble::combine_with_fixed_offset(
            fixed_offset_here,
            &pass_res.block_duals,
            blocks.is_empty(),
        );
        let level_trail = reassemble::level_incumbent_trail(
            &blocks,
            level_outcomes
                .last()
                .and_then(|l: &search::LevelOutcome| l.incumbent_trail.last),
        );

        let level_status = match pass_res.status {
            loop_step::LevelPassStatus::Infeasible => {
                let lo = search::LevelOutcome {
                    level: lvl_id,
                    status: search::SolveStatus::Infeasible,
                    best_dual_bound: None,
                    best_incumbent: None,
                    hold_state: search::HoldState::None,
                    nodes_explored: pass_res.level_nodes,
                    work_spent_sub_ticks: level_work,
                    incumbent_trail: search::IncumbentTrail::default(),
                };
                observer.on_event(&search::SearchEvent::LexLevelSettled {
                    outcome: lo.clone(),
                });
                level_outcomes.push(lo);
                final_status = search::SolveStatus::Infeasible;
                break;
            }
            loop_step::LevelPassStatus::Unbounded { stop_reason }
            | loop_step::LevelPassStatus::InfeasibleOrUnbounded { stop_reason } => {
                let is_unbounded = matches!(
                    pass_res.status,
                    loop_step::LevelPassStatus::Unbounded { .. }
                );
                let all_blocks_known_feasible = (0..num_blocks).all(|i| {
                    blocks
                        .get(i)
                        .is_some_and(|b| b.settled_optimal || b.working.carried_incumbent.is_some())
                        || pass_res.block_unbounded.get(i).copied().unwrap_or(false)
                        || pass_res.block_readings.get(i).is_some_and(Option::is_some)
                });
                let st = if is_unbounded && all_blocks_known_feasible {
                    search::SolveStatus::Unbounded
                } else if let Some(reason) = stop_reason
                    && (acc.final_ray.is_none()
                        || blocks.iter().any(|b| {
                            search::recession::has_unfixed_indicators_or_families(
                                &b.working.current_problem,
                            )
                        }))
                {
                    search::SolveStatus::UnsettledStopped { reason }
                } else {
                    search::SolveStatus::InfeasibleOrUnbounded
                };
                let lo = search::LevelOutcome {
                    level: lvl_id,
                    status: st,
                    best_dual_bound: comb_dual,
                    best_incumbent: comb_inc,
                    hold_state: search::HoldState::None,
                    nodes_explored: pass_res.level_nodes,
                    work_spent_sub_ticks: level_work,
                    incumbent_trail: level_trail,
                };
                observer.on_event(&search::SearchEvent::LexLevelSettled {
                    outcome: lo.clone(),
                });
                level_outcomes.push(lo);
                final_status = st;
                break;
            }
            loop_step::LevelPassStatus::AllOptimal => search::SolveStatus::Optimal,
            loop_step::LevelPassStatus::Stopped { reason } => {
                if first_unsettled_reason.is_none() {
                    first_unsettled_reason = Some(reason);
                }
                let all_have_inc = blocks.iter().all(|b| b.working.carried_incumbent.is_some());
                if all_have_inc {
                    search::SolveStatus::FeasibleStopped { reason }
                } else {
                    search::SolveStatus::UnsettledStopped { reason }
                }
            }
        };

        let level_all_optimal = pass_res.status.is_all_optimal();
        let global_stopped = search::execution_limit_reached(mip_policy, acc.cumulative_sub_ticks)
            || search::execution_limit_reached(level_policy, acc.cumulative_sub_ticks)
            || matches!(
                pass_res.status.stop_reason(),
                Some(clock::StopReason::Cancelled | clock::StopReason::MemoryLimit)
            );
        let mut hold_state_reported = search::HoldState::None;
        let advance_to_next = !is_last
            && !global_stopped
            && (level_all_optimal
                || lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold);
        if advance_to_next {
            let kind = hold_table.install_level(
                lvl_idx,
                lvl_def.rule(),
                holds::Combination::Sum,
                level_all_optimal,
                std::slice::from_ref(&comb_inc),
                lex_pol,
            )?;
            let installed_bound = hold_table
                .exact_holds_for_component(0, lvl_idx + 1)
                .into_iter()
                .find(|(id, _)| *id == lvl_id)
                .map(|(_, lim)| lim);
            hold_state_reported = match kind {
                holds::HoldKind::None => search::HoldState::None,
                holds::HoldKind::Exact | holds::HoldKind::Relative => match installed_bound {
                    Some(b) => search::HoldState::Enforced {
                        level: lvl_id,
                        bound: b,
                    },
                    None => search::HoldState::None,
                },
                holds::HoldKind::Dropped => search::HoldState::DroppedUnsettled { level: lvl_id },
            };

            let transition = transition::advance_blocks_to_next_level(
                &transition::TransitionContext {
                    problem,
                    level_defs: &level_defs,
                    mip_policy,
                    level_overrides,
                    lvl_idx,
                    lvl_id,
                    lvl_def,
                    fixed_offset_here,
                    level_all_optimal,
                    kind,
                    comb_inc: comb_inc.as_ref(),
                },
                transition::TransitionTables {
                    blocks,
                    fixed_parent_cols: &mut fixed_parent_cols,
                    all_fixed_obj_offsets: &mut all_fixed_obj_offsets,
                    hold_table: &hold_table,
                },
                &mut acc,
            )?;
            blocks = transition.blocks;
            next_level = transition.next_level;
            if next_level == holds_apply::HoldStatus::Unrepresentable {
                hold_state_reported = search::HoldState::None;
            }
            level_work = level_work.saturating_add(transition.trans_sub);
        }

        let lo = search::LevelOutcome {
            level: lvl_id,
            status: level_status,
            best_dual_bound: comb_dual,
            best_incumbent: comb_inc,
            hold_state: hold_state_reported,
            nodes_explored: pass_res.level_nodes,
            work_spent_sub_ticks: level_work,
            incumbent_trail: level_trail,
        };
        if level_all_optimal || lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold {
            search::LevelCoordinator::advance_level(&mut lex_coordinator, lo.clone(), lex_pol)?;
        }
        observer.on_event(&search::SearchEvent::LexLevelSettled {
            outcome: lo.clone(),
        });
        level_outcomes.push(lo);

        if !level_all_optimal
            && (lex_pol.unsettled_exact == policy::UnsettledExactMode::Stop || global_stopped)
        {
            final_status = level_status;
            break;
        }
        if next_level == holds_apply::HoldStatus::Unrepresentable {
            // Relaxing the hold could trade this level's proven value away, so later levels stay
            // unsolved and the point found so far is returned unproven.
            final_status = search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::Fault,
            };
            acc.final_opt = None;
            break;
        }
    }

    finalize::finalize_levels_outcome(
        finalize::FinalizeContext {
            problem,
            level_defs: &level_defs,
            mip_policy,
            execution,
            cancel,
            final_status,
            first_unsettled_reason,
        },
        &blocks,
        &fixed_parent_cols,
        &hold_table,
        level_outcomes,
        acc,
    )
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::{domain, exec};
    use milp_exact::number;
    use milp_model::policy;

    use crate as search;

    fn solve_all_levels_with_overrides(
        problem: &milp_core::problem::Problem,
        mip_policy: &policy::MipPolicy,
        level_overrides: &[(milp_core::problem::objective::LevelId, policy::MipPolicy)],
        execution: &exec::Execution,
        warm_starts: &[Vec<number::Rational>],
        cancel: Option<&milp_core::clock::CancelToken>,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<search::SolveOutcome, search::SearchError> {
        let default_ablation = milp_model::ablation::AblationOverrides::default();
        super::solve_all_levels_with_ablation(
            super::LevelsSolveRequest {
                problem,
                mip_policy,
                level_overrides,
                ablation: &default_ablation,
                execution,
                warm_starts,
                cancel,
            },
            observer,
        )
    }

    fn solve_all_levels(
        problem: &milp_core::problem::Problem,
        mip_policy: &policy::MipPolicy,
        execution: &exec::Execution,
        warm_starts: &[Vec<number::Rational>],
        cancel: Option<&milp_core::clock::CancelToken>,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<search::SolveOutcome, search::SearchError> {
        solve_all_levels_with_overrides(
            problem,
            mip_policy,
            &[],
            execution,
            warm_starts,
            cancel,
            observer,
        )
    }

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    #[test]
    fn root_and_inter_level_component_decomposition_solve_decoupled_blocks_exact() {
        let mut mb = builder::Builder::new();
        let u = mb.add_binary().unwrap();
        let x_a = mb.add_binary().unwrap();
        let x_b = mb.add_binary().unwrap();

        let tag = milp_core::problem::constraint::Tag::new(0);
        // u >= x_a and u >= x_b couple both blocks ONLY while u is unfixed.
        let _ = mb
            .add_linear_domain(
                vec![(x_a, 1), (u, -1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x_b, 1), (u, -1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        // Level 0 minimizes u -> forces u = 0, then x_a and x_b decouple on Level 1.
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(u, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_a, -1), (x_b, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mip_policy = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("lex solve succeeds");

        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("optimal incumbent");
        assert_eq!(
            inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.rank_objectives.get(1).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(u.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(x_a.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
        assert_eq!(
            inc.point.values.get(x_b.slot()).cloned(),
            Some(number::Rational::from(0_i64))
        );
    }

    #[test]
    fn folded_unconstrained_offset_preserves_single_block_next_level_hold() {
        let mut mb = builder::Builder::new();
        let x_free = mb.add_binary().unwrap();
        let x_a = mb.add_binary().unwrap();
        let x_b = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        // Couple x_a + x_b == 1 while leaving x_free unconstrained with non-zero Level 0 coeff.
        let _ = mb
            .add_linear_domain(
                vec![(x_a, 1), (x_b, 1)],
                domain::Range::Equal(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_free, -10), (x_a, -5), (x_b, -5)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x_free, 3), (x_a, 1), (x_b, 7)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let mip_policy = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("lex solve succeeds");

        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("optimal incumbent");
        assert_eq!(
            inc.point.values,
            vec![
                number::Rational::from(1_i64),
                number::Rational::from(1_i64),
                number::Rational::from(0_i64),
            ]
        );
        let orig_objs = milp_core::check::check_problem_original(
            &prob,
            &inc.point.values,
            milp_core::check::CheckMode::Integral,
        )
        .expect("feasible");
        assert_eq!(
            orig_objs,
            vec![
                number::Rational::from(-15_i64),
                number::Rational::from(4_i64)
            ]
        );
    }

    #[test]
    fn component_decomposition_off_solves_decoupled_blocks_and_respects_restart_rule_off() {
        let mut mb = builder::Builder::new();
        let a0 = mb.add_binary().unwrap();
        let a1 = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(a0, 1), (a1, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(b0, 1), (b1, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(a0, 2), (a1, 5), (b0, 3), (b1, 4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.epoch.component_decomposition = policy::Switch::Off;
        mip_policy.execution.restart_rule = policy::RestartRule::Off;
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("solve with component_decomposition=Off succeeds");
        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let inc = outcome.incumbent.expect("incumbent");
        assert_eq!(
            inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(5_i64))
        );
    }

    #[test]
    fn unconstrained_later_level_folding_preserves_prior_exact_hold() {
        // Reproduce a 3-level problem where the main coupled block has unconstrained later-level
        // columns that fold away after level 0, leaving only 1 surviving block:
        // Level 0 must keep exact hold -10 through level 2 (must NOT relax to -5!).
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 2).unwrap();
        let y = mb.add_integer(0, 2).unwrap();
        let z0 = mb.add_binary().unwrap();
        let z1 = mb.add_binary().unwrap();
        let tag = milp_core::problem::constraint::Tag::new(0);
        // Coupling constraint: x + y <= 2
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(2),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0: min -5*x - 5*y => min is -10 when x+y=2 (either (2,0) or (1,1) or (0,2))
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -5), (y, -5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        // Level 1: min -10*z0 + x + y => z0=1 optimal (-8), x+y=2 fixed after hold
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 1), (z0, -10)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        // Level 2: min x - 20*y + z1 => prefers y=2, x=0 (not x=0, y=0!) and z1=0 -> -40
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, -20), (z1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mip_on = policy::MipPolicy::default();
        let mut mip_off = policy::MipPolicy::default();
        mip_off.search.epoch.component_decomposition = policy::Switch::Off;
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;

        let out_on = solve_all_levels(&prob, &mip_on, &execution, &[], None, &mut obs)
            .expect("decomp on succeeds");
        let out_off = solve_all_levels(&prob, &mip_off, &execution, &[], None, &mut obs)
            .expect("decomp off succeeds");
        assert_eq!(out_on.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        assert_eq!(
            out_on.incumbent.as_ref().unwrap().rank_objectives,
            out_off.incumbent.as_ref().unwrap().rank_objectives
        );
        let inc = out_on.incumbent.as_ref().unwrap();
        let orig_objs = milp_core::check::check_problem_original(
            &prob,
            &inc.point.values,
            milp_core::check::CheckMode::Integral,
        )
        .expect("feasible");
        assert_eq!(
            orig_objs,
            vec![
                number::Rational::from(-10_i64),
                number::Rational::from(-8_i64),
                number::Rational::from(-40_i64),
            ]
        );
    }

    struct RecordingObserver {
        events: Vec<search::SearchEvent>,
    }

    impl RecordingObserver {
        fn new() -> Self {
            Self { events: Vec::new() }
        }
    }

    impl search::SearchObserver for RecordingObserver {
        fn on_event(&mut self, event: &search::SearchEvent) {
            self.events.push(event.clone());
        }
    }

    fn build_disjoint_odd_cycle_blocks(
        num_blocks: usize,
        cycle_len: usize,
        num_levels: usize,
    ) -> milp_core::problem::Problem {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let mut obj0_terms = Vec::new();
        let mut obj1_terms = Vec::new();

        for b in 0..num_blocks {
            let mut vars = Vec::with_capacity(cycle_len);
            for _ in 0..cycle_len {
                vars.push(mb.add_binary().unwrap());
            }
            let fixed_aux = mb.add_binary().unwrap();
            // Force non-identity presolve reduction per block (`fixed_aux == 0`).
            mb.add_linear_domain(
                vec![(fixed_aux, 1)],
                domain::Range::AtMost(0),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();

            for i in 0..cycle_len {
                let u = vars.get(i).copied().unwrap();
                let v = vars.get((i + 1) % cycle_len).copied().unwrap();
                let terms = if i == 0 {
                    vec![(u, 1), (v, 1), (fixed_aux, 1)]
                } else {
                    vec![(u, 1), (v, 1)]
                };
                mb.add_linear_domain(
                    terms,
                    domain::Range::AtLeast(1),
                    milp_core::problem::constraint::Origin::Model(tag),
                )
                .unwrap();
            }

            for (i, &v) in vars.iter().enumerate() {
                obj0_terms.push((v, 2));
                let tie_w = if i % 2 == 0 { 1 } else { 3 };
                obj1_terms.push((v, tie_w + i64::try_from(b % 2).unwrap_or(0)));
            }
            obj0_terms.push((fixed_aux, 1));
        }

        mb.add_level(
            objective::Sense::Minimize,
            obj0_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        if num_levels > 1 {
            mb.add_level(
                objective::Sense::Minimize,
                obj1_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        mb.build().unwrap()
    }

    #[test]
    fn multi_block_root_init_evaluates_all_blocks_without_starvation() {
        for num_blocks in [12_usize, 16_usize] {
            let prob = build_disjoint_odd_cycle_blocks(num_blocks, 5, 1);
            let mut mip_policy = policy::MipPolicy::default();
            // Tight budget that would starve later blocks under large Pass-0 quanta, yet lets
            // RootInit evaluate root bounds and incumbents across every disjoint block.
            mip_policy.execution.work_limit = Some(policy::DetBudget::from_ticks(16));
            let execution = exec::Execution::Inline;
            let mut obs = NoopObserver;

            let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
                .expect("tight multi-block solve succeeds");

            let lvl0 = outcome.levels.first().expect("level 0 outcome");
            assert!(
                lvl0.best_dual_bound.is_some(),
                "all {num_blocks} blocks must produce root dual bounds without starving later blocks"
            );
            assert!(
                outcome.incumbent.is_some() && lvl0.best_incumbent.is_some(),
                "all {num_blocks} blocks must produce initial incumbents for fail-closed reassembly"
            );
        }
    }

    #[test]
    fn multi_block_root_init_runs_the_pre_lp_gate_across_a_block_ladder() {
        // The root-init slice resumes past the gate, so its stage-4 sentinel cap must not starve
        // the gate: the first incumbent comes from the pre-LP pipeline.
        for num_blocks in [2_usize, 3, 4] {
            for cycle_len in [5_usize, 1_001, 3_001] {
                let prob = build_disjoint_odd_cycle_blocks(num_blocks, cycle_len, 1);
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = Some(policy::DetBudget::from_ticks(2_048));
                let mut obs = NoopObserver;
                let outcome = solve_all_levels(
                    &prob,
                    &mip_policy,
                    &exec::Execution::Inline,
                    &[],
                    None,
                    &mut obs,
                )
                .expect("multi-block solve succeeds");
                let inc = outcome.incumbent.unwrap_or_else(|| {
                    panic!("no incumbent: blocks={num_blocks} cycle={cycle_len}")
                });
                assert_eq!(
                    inc.first_found().discovery.stage,
                    milp_heur::ExecutionStage::PreLp,
                    "blocks={num_blocks} cycle={cycle_len}"
                );
            }
        }
    }

    #[test]
    fn multi_block_quantum_passes_preserve_strict_prefix_determinism() {
        let prob = build_disjoint_odd_cycle_blocks(12, 7, 1);
        let mut base_policy = policy::MipPolicy::default();
        // Force branching across quantum slices with non-identity presolve reductions active.
        base_policy.cuts.enabled = policy::Switch::Off;
        base_policy.execution.restart_rule = policy::RestartRule::Off;

        let mut pol_l = base_policy;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(12));
        let mut pol_2l = base_policy;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(24));
        let pol_unlim = base_policy;

        let execution = exec::Execution::Inline;
        let mut obs_l = RecordingObserver::new();
        let mut obs_2l = RecordingObserver::new();
        let mut obs_unlim = RecordingObserver::new();

        let out_l = solve_all_levels(&prob, &pol_l, &execution, &[], None, &mut obs_l)
            .expect("L solve succeeds");
        let out_2l = solve_all_levels(&prob, &pol_2l, &execution, &[], None, &mut obs_2l)
            .expect("2L solve succeeds");
        let out_unlim = solve_all_levels(&prob, &pol_unlim, &execution, &[], None, &mut obs_unlim)
            .expect("unlimited solve succeeds");

        let prefix_len = obs_l
            .events
            .iter()
            .position(|e| matches!(e, search::SearchEvent::LexLevelSettled { .. }))
            .unwrap_or(obs_l.events.len());
        assert!(prefix_len > 0, "expected pre-stop search events under L");
        assert!(
            obs_2l.events.len() >= prefix_len && obs_unlim.events.len() >= prefix_len,
            "2L and unlimited must cover L prefix"
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_2l.events.get(..prefix_len),
            "2L diverged from L prefix"
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_unlim.events.get(..prefix_len),
            "Unlimited diverged from L prefix"
        );
        assert_eq!(out_unlim.status, search::SolveStatus::Optimal);
        let opt_inc = out_unlim.incumbent.expect("optimal incumbent");
        // Each 7-cycle block has IP vertex cover size 4 with coeff 2 -> 8 per block -> 96 total.
        assert_eq!(
            opt_inc.rank_objectives.first().cloned(),
            Some(number::Rational::from(96_i64))
        );
        let _ = out_l;
        let _ = out_2l;
    }

    #[test]
    fn multi_block_suspend_resume_avoids_root_thrashing_and_quantum_polish() {
        let num_blocks = 12_usize;
        let prob = build_disjoint_odd_cycle_blocks(num_blocks, 7, 1);
        let mut base_policy = policy::MipPolicy::default();
        // Enable PolishMode::On to prove quantum slice timeouts never invoke maybe_run_polish.
        base_policy.search.epoch.polish = policy::PolishPolicy::On {
            budget: policy::PolishPolicy::DEFAULT_BUDGET,
        };
        base_policy.execution.restart_rule = policy::RestartRule::Off;

        let mut pol_l = base_policy;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(6));
        let mut pol_2l = base_policy;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(12));
        let pol_unlim = base_policy;

        let execution = exec::Execution::Inline;
        let mut obs_l = RecordingObserver::new();
        let mut obs_2l = RecordingObserver::new();
        let mut obs_unlim = RecordingObserver::new();

        let out_l = solve_all_levels(&prob, &pol_l, &execution, &[], None, &mut obs_l)
            .expect("L solve succeeds");
        let out_2l = solve_all_levels(&prob, &pol_2l, &execution, &[], None, &mut obs_2l)
            .expect("2L solve succeeds");
        let out_unlim = solve_all_levels(&prob, &pol_unlim, &execution, &[], None, &mut obs_unlim)
            .expect("unlimited solve succeeds");

        let prefix_len = obs_l
            .events
            .iter()
            .position(|e| matches!(e, search::SearchEvent::LexLevelSettled { .. }))
            .unwrap_or(obs_l.events.len());
        assert!(prefix_len > 0);
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_2l.events.get(..prefix_len)
        );
        assert_eq!(
            obs_l.events.get(..prefix_len),
            obs_unlim.events.get(..prefix_len)
        );

        let par_root_count = obs_unlim
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        ..
                    }
                )
            })
            .count();
        assert!(
            par_root_count <= num_blocks,
            "ParRoot re-entered across quantum slices: {par_root_count} > {num_blocks}"
        );

        let polish_in_l = obs_l
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::Polish,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            polish_in_l, 0,
            "TreeQuantum slice timeout must never run maybe_run_polish"
        );
        assert_eq!(out_unlim.status, search::SolveStatus::Optimal);
        let _ = out_l;
        let _ = out_2l;
    }

    #[test]
    fn multi_block_level_work_limit_does_not_reset_per_slice() {
        let prob = build_disjoint_odd_cycle_blocks(12, 7, 2);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.cuts.enabled = policy::Switch::Off;
        mip_policy.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(16));
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;

        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("level_work_limit multi-block solve succeeds");
        let lvl0 = outcome.levels.first().expect("level 0");
        // Level 0 must stop near level_work_limit rather than multiplying it by 12+ slices.
        let max_expected_sub = policy::DetBudget::from_ticks(32).sub_ticks();
        assert!(
            lvl0.work_spent_sub_ticks <= max_expected_sub,
            "level_work_limit leaked across block slices: spent {} sub-ticks (limit {})",
            lvl0.work_spent_sub_ticks,
            max_expected_sub
        );
    }

    #[test]
    fn multi_block_root_cuts_execute_on_resumed_tree_quantum_and_close_at_node_zero() {
        let num_blocks = 4_usize;
        let prob = build_disjoint_odd_cycle_blocks(num_blocks, 5, 2);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.execution.restart_rule = policy::RestartRule::Off;
        let execution = exec::Execution::Inline;
        let mut obs = RecordingObserver::new();

        let outcome = solve_all_levels(&prob, &mip_policy, &execution, &[], None, &mut obs)
            .expect("multi-block solve succeeds");
        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        assert!(
            outcome
                .metrics
                .phase_sub_ticks(milp_model::kernel::metrics::Phase::RootCuts)
                > 0,
            "RootCuts must execute on resumed TreeQuantum slices instead of being skipped by RootInit"
        );
        let par_root_count = obs
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        ..
                    }
                )
            })
            .count();
        assert!(
            par_root_count <= num_blocks * 2,
            "ParRoot re-entered across quantum slices: {par_root_count}"
        );
        let tree_entries = obs
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::EpochTreeSearch,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            tree_entries, 0,
            "expected resumed RootCuts to close all 5-cycle blocks at Node 0 without entering tree search"
        );
    }

    #[test]
    fn inter_level_split_projects_exact_holds_after_face_fixings_across_eight_levels() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let a0 = mb.add_binary().unwrap();
        let a1 = mb.add_binary().unwrap();
        let a2 = mb.add_binary().unwrap();
        let a3 = mb.add_binary().unwrap();
        let a4 = mb.add_binary().unwrap();
        let a5 = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let b2 = mb.add_binary().unwrap();
        let b3 = mb.add_binary().unwrap();
        let b4 = mb.add_binary().unwrap();
        let b5 = mb.add_binary().unwrap();
        let u = mb.add_binary().unwrap();

        // Couple block A and block B via u (with both positive and negative locks so presolve
        // cannot dual-fix u; u + a1 + b1 <= 5 always has positive slack so rc(u) > 0 fixes u = 0
        // after level 0, decoupling 5-cycle blocks A and B across levels 1..=7).
        mb.add_linear_domain(
            vec![(a0, 1), (u, -1)],
            domain::Range::AtMost(0),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(b0, 1), (u, -1)],
            domain::Range::AtMost(0),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(u, 1), (a1, 1), (b1, 1)],
            domain::Range::AtMost(5),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Block A: 5-cycle on (a1..=a5) + a0 + a5 >= 1.
        for &(x, y) in &[(a1, a2), (a2, a3), (a3, a4), (a4, a5), (a5, a1)] {
            mb.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_linear_domain(
            vec![(a0, 1), (a5, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Block B: 5-cycle on (b1..=b5) + b0 + b5 >= 1.
        for &(x, y) in &[(b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b1)] {
            mb.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_linear_domain(
            vec![(b0, 1), (b5, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();

        // Level 0 has dense terms across u, block A, and block B.
        mb.add_level(
            objective::Sense::Minimize,
            vec![
                (u, 20),
                (a0, 1),
                (a1, 2),
                (a2, 2),
                (a3, 2),
                (a4, 2),
                (a5, 2),
                (b0, 1),
                (b1, 3),
                (b2, 3),
                (b3, 3),
                (b4, 3),
                (b5, 3),
            ],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        for lvl_idx in 1..8_i64 {
            let s = if lvl_idx % 2 == 0 { 1 } else { -1 };
            mb.add_level(
                objective::Sense::Minimize,
                vec![
                    (a1, s * lvl_idx),
                    (a2, -s),
                    (a3, s),
                    (a4, -s),
                    (b1, -s * lvl_idx),
                    (b2, s),
                    (b3, -s),
                    (b4, s),
                ],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        let prob = mb.build().unwrap();

        let mip_on = policy::MipPolicy::default();
        let mut mip_off = policy::MipPolicy::default();
        mip_off.search.epoch.component_decomposition = policy::Switch::Off;
        let execution = exec::Execution::Inline;
        let mut obs_on = RecordingObserver::new();
        let mut obs_off = NoopObserver;

        let out_on = solve_all_levels(&prob, &mip_on, &execution, &[], None, &mut obs_on)
            .expect("split solve succeeds");
        let out_off = solve_all_levels(&prob, &mip_off, &execution, &[], None, &mut obs_off)
            .expect("unsplit solve succeeds");

        assert_eq!(out_on.status, search::SolveStatus::Optimal);
        assert_eq!(out_off.status, search::SolveStatus::Optimal);
        let inc_on = out_on.incumbent.expect("inc on");
        let inc_off = out_off.incumbent.expect("inc off");
        assert_eq!(inc_on.rank_objectives, inc_off.rank_objectives);

        let lvl1_id = milp_core::problem::objective::LevelId::new(1);
        let lvl1_roots = obs_on
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    search::SearchEvent::StageEntered {
                        stage: search::DriverStage::ParRoot,
                        level,
                    } if *level == lvl1_id
                )
            })
            .count();
        assert!(
            lvl1_roots >= 2,
            "expected block to split into >= 2 components by level 1, got {lvl1_roots} ParRoot entries"
        );
    }

    #[test]
    fn build_initial_blocks_always_decomposes_independent_components_without_dimension_cutoff() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let mut obj_terms = Vec::new();
        // Block A: 130 binary columns and 130 constraints (no arbitrary 128x128 cutoff).
        let mut block_a = Vec::with_capacity(130);
        for _ in 0..130 {
            let v = mb.add_binary().unwrap();
            obj_terms.push((v, 1));
            block_a.push(v);
        }
        for i in 0..130 {
            let u = block_a.get(i).copied().unwrap();
            let v = block_a.get((i + 1) % 130).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        // Block B: small 5-cycle component.
        let mut block_b = Vec::with_capacity(5);
        for _ in 0..5 {
            let v = mb.add_binary().unwrap();
            obj_terms.push((v, 1));
            block_b.push(v);
        }
        for i in 0..5 {
            let u = block_b.get(i).copied().unwrap();
            let v = block_b.get((i + 1) % 5).copied().unwrap();
            mb.add_linear_domain(
                vec![(u, 1), (v, 1)],
                domain::Range::AtLeast(1),
                milp_core::problem::constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mip_policy = policy::MipPolicy::default();
        let level_defs: Vec<_> = prob.objectives().levels().map(|(id, l)| (id, *l)).collect();

        let super::InitialBlocks::Ready { blocks, .. } =
            super::decompose::build_initial_blocks(&prob, &level_defs, &mip_policy, &[]).unwrap()
        else {
            panic!("expected Ready initial blocks");
        };
        assert_eq!(
            blocks.len(),
            2,
            "independent components must decompose regardless of row/column dimensions"
        );
    }

    #[test]
    fn solve_all_levels_with_overrides_applies_independent_per_level_policies() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let x0 = mb.add_binary().unwrap();
        let mut clique_vars = Vec::with_capacity(8);
        for _ in 0..8 {
            clique_vars.push(mb.add_binary().unwrap());
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let u = clique_vars.get(i).copied().unwrap();
                let v = clique_vars.get(j).copied().unwrap();
                mb.add_linear_domain(
                    vec![(u, 1), (v, 1)],
                    domain::Range::AtMost(1),
                    milp_core::problem::constraint::Origin::Model(tag),
                )
                .unwrap();
            }
        }
        let y2 = mb.add_binary().unwrap();

        let l0 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let l1 = mb
            .add_level(
                objective::Sense::Minimize,
                clique_vars
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v, -10_i64 - i64::try_from(i).unwrap_or(0))),
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let l2 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(y2, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        // Level 0 settles Optimal and requests DropHold; Level 1 has tight node/work cap and
        // Stop mode: Level 0's DropHold must NOT leak into Level 1 and force advancing to Level 2.
        let mut base = policy::MipPolicy::default();
        base.cuts.enabled = policy::Switch::Off;
        base.search.par_root.enabled = policy::Switch::Off;
        base.heur.enabled = policy::Switch::Off;
        base.presolve.enabled = policy::Switch::Off;

        let mut pol_l0 = base;
        pol_l0.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        pol_l0.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(16));

        let mut pol_l1 = base;
        pol_l1.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::Stop;
        pol_l1.search.budgets.level_work_limit = Some(policy::DetBudget::from_ticks(1));
        pol_l1.search.budgets.node_limit =
            Some(policy::PositiveU64::new(1, "node_limit").expect("positive"));

        let pol_l2 = base;
        let overrides = vec![(l0, pol_l0), (l1, pol_l1), (l2, pol_l2)];
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let out = solve_all_levels_with_overrides(
            &prob,
            &base,
            &overrides,
            &execution,
            &[],
            None,
            &mut obs,
        )
        .expect("lex solve with overrides succeeds");
        assert_eq!(
            out.levels.len(),
            2,
            "Stop on unsettled level 1 must halt before level 2: {:?}",
            out.levels
        );
        assert_eq!(
            out.levels.first().map(|l| l.status),
            Some(search::SolveStatus::Optimal)
        );
        assert!(
            matches!(
                out.levels.get(1).map(|l| l.status),
                Some(
                    search::SolveStatus::FeasibleStopped { .. }
                        | search::SolveStatus::UnsettledStopped { .. }
                )
            ),
            "level 1 should hit its independent tight budget, got {:?}",
            out.levels.get(1).map(|l| l.status)
        );
    }

    #[test]
    fn drop_hold_unsettled_level_allows_unbounded_later_mip_level_in_par_root() {
        let mut mb = builder::Builder::new();
        let tag = milp_core::problem::constraint::Tag::new(0);
        let y0 = mb.add_binary().unwrap();
        let y1 = mb.add_binary().unwrap();
        let y2 = mb.add_binary().unwrap();
        let c = mb
            .add_column(
                milp_core::problem::column::Column::sided(
                    milp_core::problem::column::Side::Finite(0),
                    milp_core::problem::column::Side::Free,
                    milp_core::problem::column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        mb.add_linear_domain(
            vec![(y0, 2), (y1, 2), (y2, 2)],
            domain::Range::AtLeast(3),
            milp_core::problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0 minimizes `5*y0 + 7*y1 + 9*y2 + c`, which would bound `c` if held.
        let l0 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(y0, 5), (y1, 7), (y2, 9), (c, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        // Level 1 maximizes `c` (`Minimize -c`); once Level 0 drops unsettled, ParRoot sees `c`
        // unbounded along `+e_c` using `HeldLevels::Only(&[])`.
        let l1 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(c, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();

        let base = policy::MipPolicy::default();
        let mut pol_l0 = base;
        pol_l0.presolve.enabled = policy::Switch::Off;
        pol_l0.cuts.enabled = policy::Switch::Off;
        pol_l0.heur.enabled = policy::Switch::Off;
        pol_l0.search.before_lp_gate.enabled = policy::Switch::Off;
        pol_l0.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        pol_l0.search.budgets.level_work_limit = Some(policy::DetBudget::from_sub_ticks(1));

        let mut pol_l1 = base;
        pol_l1.presolve.enabled = policy::Switch::Off;
        pol_l1.search.par_root.enabled = policy::Switch::On;

        let overrides = vec![(l0, pol_l0), (l1, pol_l1)];
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let out = solve_all_levels_with_overrides(
            &prob,
            &base,
            &overrides,
            &execution,
            &[],
            None,
            &mut obs,
        )
        .expect("lex solve with dropped hold succeeds");
        assert!(matches!(
            out.levels.first().map(|l| &l.hold_state),
            Some(search::HoldState::DroppedUnsettled { .. })
        ));
        assert_eq!(
            out.levels.get(1).map(|l| l.status),
            Some(search::SolveStatus::Unbounded),
            "level 1 must detect unboundedness when unsettled level 0 hold was dropped: {:?}",
            out.levels
        );
    }

    #[test]
    fn lex_coordinator_advance_level_propagates_error_on_unsettled_stop() {
        let l0 = milp_core::problem::objective::LevelId::new(0);
        let mut coord = crate::holds::LexLevelCoordinator::new(l0);
        let outcome = search::LevelOutcome {
            level: l0,
            status: search::SolveStatus::UnsettledStopped {
                reason: milp_core::clock::StopReason::WorkLimit,
            },
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks: 10,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        let mut pol = policy::LexHoldPolicy::default();
        pol.unsettled_exact = policy::UnsettledExactMode::Stop;
        let err = search::LevelCoordinator::advance_level(&mut coord, outcome.clone(), &pol)
            .expect_err("advance_level must return Err on unsettled stop");
        assert!(matches!(err, search::SearchError::Verify { .. }));

        pol.unsettled_exact = policy::UnsettledExactMode::DropHold;
        assert!(search::LevelCoordinator::advance_level(&mut coord, outcome, &pol).is_ok());
    }

    #[test]
    fn finalize_levels_outcome_never_reports_infeasible_on_missing_incumbent() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().expect("x");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let level_defs: Vec<_> = prob.objectives().levels().map(|(id, l)| (id, *l)).collect();
        let mip = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let hold_table = crate::holds::HoldTable::new(1, 1);
        let acc = super::loop_step::LevelAccumulators {
            cumulative_sub_ticks: 0,
            cumulative_stats: milp_core::clock::UnweightedStats::new(
                [0; milp_core::clock::CounterFamily::COUNT],
            ),
            total_metrics: milp_model::kernel::metrics::Metrics::new(),
            total_closes: crate::branch::close_reason::CloseCounts::default(),
            total_heur: milp_heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur),
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        };
        let out = super::finalize::finalize_levels_outcome(
            super::finalize::FinalizeContext {
                problem: &prob,
                level_defs: &level_defs,
                mip_policy: &mip,
                execution: &execution,
                cancel: None,
                final_status: search::SolveStatus::Optimal,
                first_unsettled_reason: None,
            },
            &[],
            &[None],
            &hold_table,
            Vec::new(),
            acc,
        )
        .expect("finalize");
        assert_eq!(
            out.status,
            search::SolveStatus::UnsettledStopped {
                reason: milp_core::clock::StopReason::Fault,
            }
        );
        assert!(out.witnesses.optimality.is_none());
    }

    /// Mixed-integer model whose first level settles at `-20828396657311749 / 32`: its exact hold
    /// `1024 x0 + 160 x2 + 1024 x3 <= -20828396657311749` has a side past the `2^53` row limit.
    fn unrepresentable_fractional_hold_model() -> milp_core::problem::Problem {
        const EDGE: i64 = 1_i64 << 44;
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 7).unwrap();
        let x1 = mb.add_continuous(4_294_967_296, 4_299_227_136).unwrap();
        let x2 = mb.add_continuous(-EDGE, EDGE).unwrap();
        let x3 = mb.add_continuous(-EDGE, 699_050).unwrap();
        let origin = |slot| {
            milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(
                slot,
            ))
        };
        mb.add_linear_domain(
            vec![(x0, 32), (x1, -32), (x2, -1), (x3, 32)],
            domain::Range::AtMost(12_884_901_888),
            origin(0),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 32), (x1, -32), (x2, 32), (x3, -32)],
            domain::Range::between(12_884_901_887, 893_370_327_579).unwrap(),
            origin(1),
        )
        .unwrap();
        for terms in [
            vec![(x0, 32), (x2, 5), (x3, 32)],
            vec![(x0, 1), (x1, 32), (x2, 32), (x3, -32)],
        ] {
            mb.add_level(
                objective::Sense::Minimize,
                terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        mb.build().unwrap()
    }

    // Shrunk fuzz counterexample: an exact hold no row can express stops the walk after the level
    // it belongs to, keeping that level's proven optimum, instead of failing the whole solve.
    #[test]
    fn unrepresentable_fractional_hold_stops_after_the_settled_level() {
        let prob = unrepresentable_fractional_hold_model();
        let optimum = number::Rational::from_big(num_rational::BigRational::new(
            num_bigint::BigInt::from(-20_828_396_657_311_749_i64),
            num_bigint::BigInt::from(32_i64),
        ));
        let mut drop_hold = policy::MipPolicy::default();
        drop_hold.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        for mip in [policy::MipPolicy::default(), drop_hold] {
            let outcome = solve_all_levels(
                &prob,
                &mip,
                &exec::Execution::Inline,
                &[],
                None,
                &mut NoopObserver,
            )
            .expect("an unrepresentable hold is a stop, not a failure");

            assert_eq!(
                outcome.status,
                search::SolveStatus::FeasibleStopped {
                    reason: milp_core::clock::StopReason::Fault,
                }
            );
            assert!(outcome.witnesses.optimality.is_none());
            assert_eq!(outcome.levels.len(), 1);
            let first = outcome.levels.first().unwrap();
            assert_eq!(first.status, search::SolveStatus::Optimal);
            assert_eq!(first.best_incumbent.as_ref(), Some(&optimum));
            assert_eq!(first.best_dual_bound.as_ref(), Some(&optimum));
            assert_eq!(first.hold_state, search::HoldState::None);
            let inc = outcome.incumbent.expect("the first level's optimum");
            assert_eq!(inc.rank_objectives.first(), Some(&optimum));
        }
    }

    #[test]
    fn level_outcome_hold_state_reports_loosened_absolute_and_relative_bound() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(10, 20).unwrap();
        let l0 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::absolute(
                    milp_core::problem::value::Value::ratio(2, 1).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        let _l1 = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, -1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = mb.build().unwrap();
        let mip = policy::MipPolicy::default();
        let execution = exec::Execution::Inline;
        let mut obs = NoopObserver;
        let outcome =
            solve_all_levels(&prob, &mip, &execution, &[], None, &mut obs).expect("solve succeeds");

        assert_eq!(outcome.status, search::SolveStatus::Optimal);
        let lvl0 = outcome.levels.first().unwrap();
        assert_eq!(lvl0.best_incumbent, Some(number::Rational::from(10_i64)));
        assert_eq!(
            lvl0.hold_state,
            search::HoldState::Enforced {
                level: l0,
                bound: number::Rational::from(12_i64),
            }
        );
        let inc = outcome.incumbent.unwrap();
        assert_eq!(inc.point.values, vec![number::Rational::from(12_i64)]);
    }
}
