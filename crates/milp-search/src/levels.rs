//! Multi-level lexicographic orchestrator with component analysis, optimal-face fixings,
//! dynamic inter-level decomposition, and fail-closed cancel reassembly.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::space::coord;
use milp_core::{clock, exec, index, problem};
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::{ablation, policy};
use milp_presolve::postsolve;

use crate as search;
use crate::branch::reduced_costs;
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

impl ActiveBlock {
    /// Creates a block no level has solved yet.
    fn new(
        orig_col_map: Option<BlockColumns>,
        working: holds::LexWorkingClone,
        warm_starts: Vec<Vec<number::Rational>>,
        local_exact_holds: Vec<(problem::objective::LevelId, number::Rational)>,
    ) -> Self {
        Self {
            orig_col_map,
            working,
            warm_starts,
            local_exact_holds,
            last_postsolve: None,
            last_reduced_costs: None,
            last_reading: None,
            cached_reduced: None,
            resumable: None,
            settled_optimal: false,
        }
    }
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

/// Adds the work and event counters of `src` to `dst`, leaving LP cost and tree progress alone.
pub(crate) fn merge_counters(dst: &mut metrics::Metrics, src: &metrics::Metrics) {
    dst.merge_delta(&metrics::MetricsDelta {
        phase_sub_ticks: *src.all_phase_sub_ticks(),
        heur_lp_sub_ticks: src.heur_lp_sub_ticks(),
        node_lp_sub_ticks: src.node_lp_sub_ticks(),
        nodes_processed: src.nodes_processed(),
        lp_solves: src.lp_solves(),
        simplex_pivots: src.simplex_pivots(),
        cuts_applied: src.cuts_applied(),
        clauses_learned: src.clauses_learned(),
        tightenings: src.tightenings(),
        restarts: src.restarts(),
    });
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
    let Some(&(first_id, _)) = level_defs.first() else {
        return Err(search::SearchError::Model {
            detail: "problem contains zero objective levels".to_owned(),
        });
    };
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok(level_events::cancelled_early_outcome(first_id));
    }

    let first_policy = decompose::policy_for_level(mip_policy, level_overrides, first_id);
    let InitialBlocks::Ready {
        blocks,
        fixed_parent_cols,
        all_fixed_obj_offsets,
        prep_sub_ticks,
        prep_stats,
    } = decompose::build_initial_blocks(problem, &level_defs, first_policy, warm_starts)?
    else {
        return Ok(level_events::infeasible_outcome(first_id, 0, 0));
    };

    let env = LevelsEnv {
        problem,
        level_defs: &level_defs,
        mip_policy,
        level_overrides,
        execution,
        cancel,
        initial_prep_sub_ticks: prep_sub_ticks,
    };
    let mut state = LevelsState {
        blocks,
        fixed_parent_cols,
        all_fixed_obj_offsets,
        hold_table: holds::HoldTable::new(level_defs.len(), 1),
        lex_coordinator: holds::LexLevelCoordinator::new(first_id),
        level_outcomes: Vec::with_capacity(level_defs.len()),
        acc: loop_step::LevelAccumulators::new(&env, prep_stats, ablation_ov),
        final_status: search::SolveStatus::Optimal,
        first_unsettled_reason: None,
        next_level: holds_apply::HoldStatus::Consistent,
    };
    for (lvl_idx, &level_def) in level_defs.iter().enumerate() {
        let flow = state.run_level(&env, lvl_idx, level_def, observer)?;
        if flow.is_break() {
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
            final_status: state.final_status,
            first_unsettled_reason: state.first_unsettled_reason,
        },
        &state.blocks,
        &state.fixed_parent_cols,
        &state.hold_table,
        state.level_outcomes,
        state.acc,
    )
}

/// Inputs every level of one solve shares.
struct LevelsEnv<'a> {
    problem: &'a problem::Problem,
    level_defs: &'a [(problem::objective::LevelId, problem::objective::Level)],
    mip_policy: &'a policy::MipPolicy,
    level_overrides: &'a [(problem::objective::LevelId, policy::MipPolicy)],
    execution: &'a exec::Execution,
    cancel: Option<&'a clock::CancelToken>,
    initial_prep_sub_ticks: u64,
}

/// One objective level as the driver runs it.
#[derive(Clone, Copy)]
struct CurrentLevel<'a> {
    idx: usize,
    id: problem::objective::LevelId,
    def: problem::objective::Level,
    policy: &'a policy::MipPolicy,
    fixed_offset: i128,
}

/// State carried from one level to the next.
struct LevelsState {
    blocks: Vec<ActiveBlock>,
    fixed_parent_cols: Vec<Option<i64>>,
    all_fixed_obj_offsets: Vec<i128>,
    hold_table: holds::HoldTable,
    lex_coordinator: holds::LexLevelCoordinator,
    level_outcomes: Vec<search::LevelOutcome>,
    acc: loop_step::LevelAccumulators,
    final_status: search::SolveStatus,
    first_unsettled_reason: Option<clock::StopReason>,
    /// Whether the holds of the settled levels fit the blocks of the next one.
    next_level: holds_apply::HoldStatus,
}

impl LevelsState {
    /// Solves the level at `lvl_idx` on every block, breaking when no later level may run.
    fn run_level(
        &mut self,
        env: &LevelsEnv<'_>,
        lvl_idx: usize,
        (lvl_id, lvl_def): (problem::objective::LevelId, problem::objective::Level),
        observer: &mut dyn search::SearchObserver,
    ) -> Result<ControlFlow<()>, search::SearchError> {
        let level_policy = decompose::policy_for_level(env.mip_policy, env.level_overrides, lvl_id);
        if lvl_idx > 0 && !level_policy.search.lex_hold.quiet_sublevel_logs.is_on() {
            observer.on_event(&search::SearchEvent::StageEntered {
                stage: search::DriverStage::LexHoldTransition,
                level: lvl_id,
            });
        }

        if self.next_level == holds_apply::HoldStatus::Infeasible {
            self.close_solve(infeasible_level(lvl_id, 0, 0), observer);
            return Ok(ControlFlow::Break(()));
        }
        self.prepare_blocks(lvl_idx);

        let level = CurrentLevel {
            idx: lvl_idx,
            id: lvl_id,
            def: lvl_def,
            policy: level_policy,
            fixed_offset: project::level_offset(&self.all_fixed_obj_offsets, lvl_idx)?,
        };
        let single_unmapped_parent = self.blocks.len() == 1
            && self
                .blocks
                .first()
                .is_some_and(|b| b.orig_col_map.is_none())
            && self.fixed_parent_cols.iter().all(Option::is_none);

        let pass_res = loop_step::run_level_block_passes(
            &loop_step::LevelRunContext {
                mip_policy: env.mip_policy,
                level_policy,
                execution: env.execution,
                cancel: env.cancel,
                lvl_idx,
                lvl_id,
                fixed_offset_here: level.fixed_offset,
                initial_prep_sub_ticks: env.initial_prep_sub_ticks,
                single_unmapped_parent,
            },
            &mut self.blocks,
            &mut self.acc,
            observer,
        )?;
        let status = match pass_res.status {
            loop_step::LevelPassStatus::Infeasible => {
                let outcome = infeasible_level(lvl_id, pass_res.level_nodes, pass_res.level_work);
                self.close_solve(outcome, observer);
                return Ok(ControlFlow::Break(()));
            }
            loop_step::LevelPassStatus::Unbounded { stop_reason }
            | loop_step::LevelPassStatus::InfeasibleOrUnbounded { stop_reason } => {
                let status = self.unbounded_status(&pass_res, stop_reason);
                let outcome = self.level_outcome(&level, &pass_res, status);
                self.close_solve(outcome, observer);
                return Ok(ControlFlow::Break(()));
            }
            loop_step::LevelPassStatus::AllOptimal => search::SolveStatus::Optimal,
            loop_step::LevelPassStatus::Stopped { reason } => self.stopped_status(reason),
        };
        let outcome = self.level_outcome(&level, &pass_res, status);

        self.finish_level(env, &level, &pass_res.status, outcome, observer)
    }

    /// Restarts incumbent lineage past the first level and orders the blocks smallest first.
    fn prepare_blocks(&mut self, lvl_idx: usize) {
        if lvl_idx > 0 {
            // Telemetry only: the carried point is this level's first incumbent.
            for b in &mut self.blocks {
                b.working.carried_incumbent = b
                    .working
                    .carried_incumbent
                    .take()
                    .map(search::IncumbentRecord::with_fresh_lineage);
            }
        }

        self.blocks.sort_by_key(|b| {
            let p = &b.working.current_problem;
            let first_col = b
                .orig_col_map
                .as_ref()
                .and_then(|m| m.values().first().map(|c| c.slot()))
                .unwrap_or(0);
            (p.constraints().len(), p.columns().len(), first_col)
        });
    }

    /// Combines the block results of a level into its outcome, before any hold is installed.
    fn level_outcome(
        &self,
        level: &CurrentLevel<'_>,
        pass_res: &loop_step::LevelPassResult,
        status: search::SolveStatus,
    ) -> search::LevelOutcome {
        let combine = |block_values: &[Option<number::Rational>]| {
            reassemble::combine_with_fixed_offset(
                level.fixed_offset,
                block_values,
                self.blocks.is_empty(),
            )
        };
        search::LevelOutcome {
            level: level.id,
            status,
            best_dual_bound: combine(&pass_res.block_duals),
            best_incumbent: combine(&pass_res.block_readings),
            hold_state: search::HoldState::None,
            nodes_explored: pass_res.level_nodes,
            work_spent_sub_ticks: pass_res.level_work,
            incumbent_trail: reassemble::level_incumbent_trail(
                &self.blocks,
                self.level_outcomes
                    .last()
                    .and_then(|l| l.incumbent_trail.last),
            ),
        }
    }

    /// Status of a level on which some block had an unbounded relaxation.
    fn unbounded_status(
        &self,
        pass_res: &loop_step::LevelPassResult,
        stop_reason: Option<clock::StopReason>,
    ) -> search::SolveStatus {
        let is_unbounded = matches!(
            pass_res.status,
            loop_step::LevelPassStatus::Unbounded { .. }
        );
        let all_blocks_known_feasible = self.blocks.iter().enumerate().all(|(i, b)| {
            b.settled_optimal
                || b.working.carried_incumbent.is_some()
                || pass_res.block_unbounded.get(i).copied().unwrap_or(false)
                || pass_res.block_readings.get(i).is_some_and(Option::is_some)
        });
        if is_unbounded && all_blocks_known_feasible {
            search::SolveStatus::Unbounded
        } else if let Some(reason) = stop_reason
            && (self.acc.final_ray.is_none()
                || self.blocks.iter().any(|b| {
                    search::recession::has_unfixed_indicators_or_families(
                        &b.working.current_problem,
                    )
                }))
        {
            search::SolveStatus::UnsettledStopped { reason }
        } else {
            search::SolveStatus::InfeasibleOrUnbounded
        }
    }

    /// Status of a level stopped for `reason`, remembering the first such reason.
    fn stopped_status(&mut self, reason: clock::StopReason) -> search::SolveStatus {
        if self.first_unsettled_reason.is_none() {
            self.first_unsettled_reason = Some(reason);
        }
        let all_have_inc = self
            .blocks
            .iter()
            .all(|b| b.working.carried_incumbent.is_some());
        if all_have_inc {
            search::SolveStatus::FeasibleStopped { reason }
        } else {
            search::SolveStatus::UnsettledStopped { reason }
        }
    }

    /// Reports `outcome` as settled and records it.
    fn record_outcome(
        &mut self,
        outcome: search::LevelOutcome,
        observer: &mut dyn search::SearchObserver,
    ) {
        observer.on_event(&search::SearchEvent::LexLevelSettled {
            outcome: outcome.clone(),
        });
        self.level_outcomes.push(outcome);
    }

    /// Records `outcome` as the last level's, whose status is the whole solve's.
    fn close_solve(
        &mut self,
        outcome: search::LevelOutcome,
        observer: &mut dyn search::SearchObserver,
    ) {
        self.final_status = outcome.status;
        self.record_outcome(outcome, observer);
    }

    /// Hands a settled or stopped level over to the next one when its policy allows, records its
    /// `outcome`, and breaks when no later level may run.
    fn finish_level(
        &mut self,
        env: &LevelsEnv<'_>,
        level: &CurrentLevel<'_>,
        pass_status: &loop_step::LevelPassStatus,
        mut outcome: search::LevelOutcome,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<ControlFlow<()>, search::SearchError> {
        let lex_pol = &level.policy.search.lex_hold;
        let is_last = level.idx + 1 == env.level_defs.len();
        let all_optimal = pass_status.is_all_optimal();
        let level_status = outcome.status;
        let drop_unsettled = lex_pol.unsettled_exact == policy::UnsettledExactMode::DropHold;
        let global_stopped =
            search::execution_limit_reached(env.mip_policy, self.acc.cumulative_sub_ticks)
                || search::execution_limit_reached(level.policy, self.acc.cumulative_sub_ticks)
                || matches!(
                    pass_status.stop_reason(),
                    Some(clock::StopReason::Cancelled | clock::StopReason::MemoryLimit)
                );
        if !is_last && !global_stopped && (all_optimal || drop_unsettled) {
            self.advance_blocks(env, level, all_optimal, &mut outcome)?;
        }

        if all_optimal || drop_unsettled {
            search::LevelCoordinator::advance_level(
                &mut self.lex_coordinator,
                outcome.clone(),
                lex_pol,
            )?;
        }
        self.record_outcome(outcome, observer);

        if !all_optimal
            && (lex_pol.unsettled_exact == policy::UnsettledExactMode::Stop || global_stopped)
        {
            self.final_status = level_status;
            return Ok(ControlFlow::Break(()));
        }
        if self.next_level == holds_apply::HoldStatus::Unrepresentable {
            // Relaxing the hold could trade this level's proven value away, so later levels stay
            // unsolved and the point found so far is returned unproven.
            self.final_status = search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::Fault,
            };
            self.acc.final_opt = None;
            return Ok(ControlFlow::Break(()));
        }

        Ok(ControlFlow::Continue(()))
    }

    /// Installs the hold of `level` on the blocks of the next one, adding the hold state and the
    /// transition work to `outcome`.
    fn advance_blocks(
        &mut self,
        env: &LevelsEnv<'_>,
        level: &CurrentLevel<'_>,
        level_all_optimal: bool,
        outcome: &mut search::LevelOutcome,
    ) -> Result<(), search::SearchError> {
        let kind = self.hold_table.install_level(
            level.idx,
            level.def.rule(),
            holds::Combination::Sum,
            level_all_optimal,
            std::slice::from_ref(&outcome.best_incumbent),
            &level.policy.search.lex_hold,
        )?;
        let installed_bound = self
            .hold_table
            .exact_holds_for_component(0, level.idx + 1)
            .into_iter()
            .find(|(id, _)| *id == level.id)
            .map(|(_, lim)| lim);
        let hold_state = match (kind, installed_bound) {
            (holds::HoldKind::Exact | holds::HoldKind::Relative, Some(bound)) => {
                search::HoldState::Enforced {
                    level: level.id,
                    bound,
                }
            }
            (holds::HoldKind::Dropped, _) => {
                search::HoldState::DroppedUnsettled { level: level.id }
            }
            (holds::HoldKind::None | holds::HoldKind::Exact | holds::HoldKind::Relative, _) => {
                search::HoldState::None
            }
        };

        let transition = transition::advance_blocks_to_next_level(
            &transition::TransitionContext {
                problem: env.problem,
                level_defs: env.level_defs,
                mip_policy: env.mip_policy,
                level_overrides: env.level_overrides,
                lvl_idx: level.idx,
                lvl_id: level.id,
                lvl_def: level.def,
                fixed_offset_here: level.fixed_offset,
                level_all_optimal,
                kind,
                comb_inc: outcome.best_incumbent.as_ref(),
            },
            transition::TransitionTables {
                blocks: std::mem::take(&mut self.blocks),
                fixed_parent_cols: &mut self.fixed_parent_cols,
                all_fixed_obj_offsets: &mut self.all_fixed_obj_offsets,
                hold_table: &self.hold_table,
            },
            &mut self.acc,
        )?;
        self.blocks = transition.blocks;
        self.next_level = transition.next_level;
        if self.next_level != holds_apply::HoldStatus::Unrepresentable {
            outcome.hold_state = hold_state;
        }
        outcome.work_spent_sub_ticks = outcome
            .work_spent_sub_ticks
            .saturating_add(transition.trans_sub);

        Ok(())
    }
}

/// Outcome of a level proven infeasible after `nodes_explored` nodes.
fn infeasible_level(
    level: problem::objective::LevelId,
    nodes_explored: u64,
    work_spent_sub_ticks: u64,
) -> search::LevelOutcome {
    search::LevelOutcome {
        level,
        status: search::SolveStatus::Infeasible,
        best_dual_bound: None,
        best_incumbent: None,
        hold_state: search::HoldState::None,
        nodes_explored,
        work_spent_sub_ticks,
        incumbent_trail: search::IncumbentTrail::default(),
    }
}

#[cfg(test)]
mod tests;
