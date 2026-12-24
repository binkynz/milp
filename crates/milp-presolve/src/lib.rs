//! Exact deterministic primal presolve coordinator.
//!
//! Coordinates primal fixpoint cleaning, six-phase native indicator handling,
//! clique/implication graph extraction, ranked probing and generalized `O(k log k)`
//! cardinality covering refutation, equality substitution, parallel row/column merging,
//! dual lock fixing, connected component decomposition, LP-free trivial block solving,
//! lossless bidirectional [`postsolve::Postsolve`] emission, and replay verification.
//!
//! All execution is strictly deterministic and metered via [`milp_core::clock::DetClock`]
//! governed by [`milp_model::policy::PresolvePolicy`] without any simplex LP solver dependency.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

pub(crate) mod aggregate;
pub(crate) mod clean;
pub(crate) mod clique;
pub mod component;
pub(crate) mod cover;
pub(crate) mod disjunctive;
pub(crate) mod disjunctive_eval;
pub(crate) mod emit;
mod emit_structure;
pub(crate) mod indicator;
mod indicator_shadow;
pub(crate) mod math;
pub(crate) mod pacer;
pub mod postsolve;
pub(crate) mod probing;
mod probing_rank;
pub mod record;
pub(crate) mod reduce;
pub mod replay;
pub(crate) mod rule;
pub(crate) mod trivial;
pub(crate) mod working;

use milp_core::{clock, problem, space};
use milp_model::{ablation, kernel, policy};

pub use clique::CliqueAnalysis;
pub use rule::{
    CostClass, PresolveRule, PresolveRuleRegistry, ReductionYield, RuleContext, RuleStatus,
};

/// Primal presolve execution driver governed by [`policy::PresolvePolicy`].
pub struct Presolve;

impl Presolve {
    /// Executes multi-round primal presolve with smooth effort decay and partial-crush safety.
    pub fn run(
        problem: &problem::Problem,
        policy: policy::PresolvePolicy,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        Self::run_with_ablation(
            problem,
            policy,
            acceptance,
            hold_lowering,
            cancel,
            &ablation::AblationOverrides::default(),
            clock,
        )
    }

    /// Executes multi-round primal presolve dispatching every live pass through
    /// [`PresolveRuleRegistry`] and honoring per-rule [`ablation::AblationOverrides`].
    pub fn run_with_ablation(
        problem: &problem::Problem,
        policy: policy::PresolvePolicy,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        ablation: &ablation::AblationOverrides,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        if policy.enabled.is_off() {
            return unchanged_outcome(
                problem,
                record::Counts {
                    work_sub_ticks: clock.spent_sub_ticks(),
                    ..record::Counts::default()
                },
                clock,
            );
        }

        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return unchanged_outcome(problem, record::Counts::default(), clock);
        }

        let registry = PresolveRuleRegistry::standard();
        let mut ws = working::Working::from_problem(problem, hold_lowering, clock)?;
        let init_nnz = ws.total_live_nnz().max(1);
        let max_rounds = policy.budget.rounds.as_usize();
        let effort_base = math::presolve_work_base(init_nnz);
        // Scale default `effort_factor = 16` to `16 * effort_base` WorkUnits (`16,384 WU` floor)
        // for round 0, decaying smoothly toward a `4,096 WU` floor on subsequent rounds.
        let mut round_budget_sub_ticks = effort_base
            .saturating_mul(u64::from(policy.budget.effort_factor.get()))
            .saturating_mul(1_024)
            .max(16_777_216);

        let mut last_cliques: Option<clique::CliqueAnalysis> = None;
        let mut stopped_reason: Option<clock::StopReason> = None;
        let mut any_modification = false;
        let mut gates = RoundPassGates::default();
        let mut pace =
            pacer::PresolvePacer::new(pacer::PacerConfig::from_policy(policy, effort_base));
        let effort = policy.budget.effort_factor.get();

        for round_idx in 0..max_rounds {
            if clock::CancelToken::any_cancelled(cancel) {
                stopped_reason = Some(clock::StopReason::Cancelled);
                break;
            }
            if round_idx > 0 {
                let decay = u64::from(policy.budget.effort_decay_per_mille.get());
                round_budget_sub_ticks = round_budget_sub_ticks
                    .saturating_mul(decay)
                    .saturating_div(1_000)
                    .max(4_194_304);
            }
            let mut frame = clock.push_frame_sub_ticks(round_budget_sub_ticks);
            let round_before =
                pacer::RoundSnapshot::capture(&ws, last_cliques.as_ref(), frame.view());
            let mut ctx = RuleContext {
                problem,
                policy,
                acceptance,
                cancel,
                clique_state: &mut last_cliques,
                decomposition: None,
            };

            // 1. Clean + activity + cardinality fixpoint.
            if let Some(yld) = registry.run_rule(
                ablation::PresolveRuleId::Clean,
                &mut ws,
                &mut ctx,
                ablation,
                round_budget_sub_ticks,
                frame.clock_mut(),
            )? {
                match yld.status {
                    RuleStatus::Completed { .. } => {}
                    RuleStatus::Stopped => {
                        stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                        break;
                    }
                    RuleStatus::Infeasible(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }

            let cur_nnz = ws.total_live_nnz().max(1);

            // 2. Native six-phase indicator pass (gated by yield/triggers after round 0).
            if let Some(c) = run_gated_rule(
                RulePassArgs {
                    registry: &registry,
                    ablation,
                    round_idx,
                    cap: presolve_pass_sub_ticks(cur_nnz, 6, effort),
                },
                ablation::PresolveRuleId::Indicator,
                &mut ws,
                &mut ctx,
                &mut gates.indicator,
                frame.clock_mut(),
            )? {
                return Ok(infeasible_outcome(
                    &ws,
                    c,
                    frame.clock_mut().spent_sub_ticks(),
                ));
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 3. Linear matrix reductions: coefficient tightening, parallel rows, and fast columns.
            if policy.strengthen.is_on()
                && let Some(c) = run_gated_rule(
                    RulePassArgs {
                        registry: &registry,
                        ablation,
                        round_idx,
                        cap: presolve_pass_sub_ticks(cur_nnz, 5, effort),
                    },
                    ablation::PresolveRuleId::TightenCoeff,
                    &mut ws,
                    &mut ctx,
                    &mut gates.tighten_coeff,
                    frame.clock_mut(),
                )?
            {
                return Ok(infeasible_outcome(
                    &ws,
                    c,
                    frame.clock_mut().spent_sub_ticks(),
                ));
            }
            if let Some(c) = run_gated_rule(
                RulePassArgs {
                    registry: &registry,
                    ablation,
                    round_idx,
                    cap: presolve_pass_sub_ticks(cur_nnz, 5, effort),
                },
                ablation::PresolveRuleId::ParallelRows,
                &mut ws,
                &mut ctx,
                &mut gates.parallel_rows,
                frame.clock_mut(),
            )? {
                return Ok(infeasible_outcome(
                    &ws,
                    c,
                    frame.clock_mut().spent_sub_ticks(),
                ));
            }
            let fast_cap = presolve_pass_sub_ticks(cur_nnz, 5, effort);
            if let Some(c) = run_fast_column_reductions(
                RulePassArgs {
                    registry: &registry,
                    ablation,
                    round_idx,
                    cap: fast_cap,
                },
                &mut ws,
                &mut ctx,
                &mut gates,
                frame.clock_mut(),
            )? {
                return Ok(infeasible_outcome(
                    &ws,
                    c,
                    frame.clock_mut().spent_sub_ticks(),
                ));
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 4. Clique/GUB/implication graph -> probing -> Tarjan SCC equivalence harvesting.
            let mut rerun_fast = false;
            if policy.structure.is_on()
                && pace.expensive_passes_enabled()
                && (round_idx == 0 || ws.dirty.binary_dirty)
                && !clock::CancelToken::any_cancelled(cancel)
                && !frame.is_expired()
            {
                let (prog, conflict) = rule::run_structure_phase(
                    &registry,
                    &mut ws,
                    &mut ctx,
                    ablation,
                    (round_idx, effort),
                    &mut gates.probing,
                    frame.clock_mut(),
                )?;
                if let Some(c) = conflict {
                    return Ok(infeasible_outcome(
                        &ws,
                        c,
                        frame.clock_mut().spent_sub_ticks(),
                    ));
                }
                rerun_fast = prog;
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 5. Re-run fast column reductions so probing and SCC equivalences substitute same-round.
            if rerun_fast {
                let post_cap = presolve_pass_sub_ticks(ws.total_live_nnz().max(1), 5, effort);
                if let Some(c) = run_fast_column_reductions(
                    RulePassArgs {
                        registry: &registry,
                        ablation,
                        round_idx,
                        cap: post_cap,
                    },
                    &mut ws,
                    &mut ctx,
                    &mut gates,
                    frame.clock_mut(),
                )? {
                    return Ok(infeasible_outcome(
                        &ws,
                        c,
                        frame.clock_mut().spent_sub_ticks(),
                    ));
                }
            }

            // Post-round cleanup to fold any newly fixed values/rows cleanly.
            if let Some(status) = registry.run_step(
                ablation::PresolveRuleId::Clean,
                &mut ws,
                &mut ctx,
                ablation,
                round_budget_sub_ticks,
                frame.clock_mut(),
            )? {
                match status {
                    RuleStatus::Completed { .. } => {}
                    RuleStatus::Stopped => {
                        stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                        break;
                    }
                    RuleStatus::Infeasible(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }

            ws.log.counts.rounds = ws.log.counts.rounds.saturating_add(1);
            let round_after =
                pacer::RoundSnapshot::capture(&ws, last_cliques.as_ref(), frame.view());
            let progress = pace.finish_round(ws.log.counts.rounds, round_before, round_after);
            if progress.modified_model() {
                any_modification = true;
            }
            if matches!(progress.decision, pacer::PaceDecision::Stop(_)) {
                break;
            }
        }

        // 5. O(N+M+nnz) connected-component decomposition + LP-free trivial block solving.
        let decomp = component::decompose(&ws, clock);
        if stopped_reason.is_none()
            && policy.trivial_block_solve.is_on()
            && !clock::CancelToken::any_cancelled(cancel)
            && !clock.is_frame_expired()
        {
            let trivial_cap = effort_base
                .saturating_mul(u64::from(effort.max(1)))
                .saturating_mul(1_024)
                .max(16_777_216);
            let mut ctx = RuleContext {
                problem,
                policy,
                acceptance,
                cancel,
                clique_state: &mut last_cliques,
                decomposition: Some(&decomp),
            };
            if let Some(yld) = registry.run_rule(
                ablation::PresolveRuleId::TrivialComponents,
                &mut ws,
                &mut ctx,
                ablation,
                trivial_cap,
                clock,
            )? {
                match yld.status {
                    RuleStatus::Completed { progressed } => {
                        if progressed {
                            any_modification = true;
                        }
                    }
                    RuleStatus::Stopped => {}
                    RuleStatus::Infeasible(c) => {
                        return Ok(infeasible_outcome(&ws, c, clock.spent_sub_ticks()));
                    }
                }
            }
        }

        let comp_report = record::ComponentReport {
            total_components: decomp.components.len(),
            solved_trivial: ws.log.counts.trivial_blocks_solved,
        };

        ws.log.counts.work_sub_ticks = clock.spent_sub_ticks();

        if let Some(reason) = stopped_reason {
            if let Some(contradiction) = emit::fold::first_empty_row_contradiction(&ws)? {
                return Ok(infeasible_outcome(
                    &ws,
                    contradiction,
                    clock.spent_sub_ticks(),
                ));
            }
            if policy.partial_crush_no_rollback.is_off() && !any_modification {
                return unchanged_outcome(problem, ws.log.counts, clock);
            }
            let emitted = emit::emit_reduced(&ws, problem, last_cliques.as_ref(), clock)?;
            let partial = record::Reduced {
                problem: emitted.problem,
                postsolve: emitted.postsolve,
                structure: emitted.structure,
                probe_observations: emitted.probe_observations,
                records: ws.log.records,
                counts: ws.log.counts,
                components: comp_report,
            };
            return Ok(record::Outcome::Stopped(Box::new(record::Stopped {
                reason,
                partial,
            })));
        }

        if let Some(contradiction) = emit::fold::first_empty_row_contradiction(&ws)? {
            return Ok(infeasible_outcome(
                &ws,
                contradiction,
                clock.spent_sub_ticks(),
            ));
        }

        if !any_modification && ws.log.records.is_empty() && !ws.xform.has_transforms() {
            return unchanged_outcome(problem, ws.log.counts, clock);
        }

        let emitted = emit::emit_reduced(&ws, problem, last_cliques.as_ref(), clock)?;

        Ok(record::Outcome::Reduced(Box::new(record::Reduced {
            problem: emitted.problem,
            postsolve: emitted.postsolve,
            structure: emitted.structure,
            probe_observations: emitted.probe_observations,
            records: ws.log.records,
            counts: ws.log.counts,
            components: comp_report,
        })))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum PassYield {
    #[default]
    Unchanged,
    Progressed,
}

impl PassYield {
    const fn from_progress(progressed: bool) -> Self {
        if progressed {
            Self::Progressed
        } else {
            Self::Unchanged
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PassGate {
    last_yield: PassYield,
    rev_after_run: usize,
}

impl PassGate {
    /// A deterministic pass re-run on unchanged input repeats its last outcome, so it runs
    /// again only after it yielded or the working model changed since it finished.
    const fn should_run(self, round_idx: usize, cur_rev: usize) -> bool {
        round_idx == 0
            || matches!(self.last_yield, PassYield::Progressed)
            || cur_rev != self.rev_after_run
    }

    const fn record(&mut self, last_yield: PassYield, rev_after_run: usize) {
        self.last_yield = last_yield;
        self.rev_after_run = rev_after_run;
    }
}

#[derive(Clone, Copy, Default)]
struct RoundPassGates {
    indicator: PassGate,
    tighten_coeff: PassGate,
    parallel_rows: PassGate,
    subst_eq: PassGate,
    parallel_cols: PassGate,
    dual_fix: PassGate,
    probing: PassGate,
}

fn ws_revision(ws: &working::Working) -> usize {
    ws.log
        .records
        .len()
        .saturating_add(ws.xform.transforms.len())
        .saturating_add(ws.log.counts.cols_removed)
        .saturating_add(ws.log.counts.rows_removed)
        .saturating_add(ws.log.counts.bounds_tightened)
        .saturating_add(ws.log.counts.coeffs_tightened)
        .saturating_add(ws.log.counts.special.indicators_reduced)
        .saturating_add(ws.log.counts.special.cardinalities_reduced)
        .saturating_add(ws.log.counts.probing_fixings)
        .saturating_add(ws.xform.dominated.len())
        .saturating_add(ws.cliques.weakened_rows.len())
}

#[derive(Clone, Copy)]
struct RulePassArgs<'a> {
    registry: &'a PresolveRuleRegistry,
    ablation: &'a ablation::AblationOverrides,
    round_idx: usize,
    cap: u64,
}

fn run_gated_rule(
    args: RulePassArgs<'_>,
    id: ablation::PresolveRuleId,
    ws: &mut working::Working,
    ctx: &mut RuleContext<'_>,
    gate: &mut PassGate,
    clock: &mut clock::DetClock,
) -> Result<Option<record::Contradiction>, record::PresolveError> {
    if !gate.should_run(args.round_idx, ws_revision(ws)) {
        return Ok(None);
    }
    let Some(yld) = args
        .registry
        .run_rule(id, ws, ctx, args.ablation, args.cap, clock)?
    else {
        return Ok(None);
    };
    match yld.status {
        RuleStatus::Completed { progressed } => {
            gate.record(PassYield::from_progress(progressed), ws_revision(ws));
            Ok(None)
        }
        RuleStatus::Stopped => Ok(None),
        RuleStatus::Infeasible(c) => Ok(Some(c)),
    }
}

fn run_fast_column_reductions(
    args: RulePassArgs<'_>,
    ws: &mut working::Working,
    ctx: &mut RuleContext<'_>,
    gates: &mut RoundPassGates,
    clock: &mut clock::DetClock,
) -> Result<Option<record::Contradiction>, record::PresolveError> {
    if let Some(c) = run_gated_rule(
        args,
        ablation::PresolveRuleId::SubstEq,
        ws,
        ctx,
        &mut gates.subst_eq,
        clock,
    )? {
        return Ok(Some(c));
    }
    if clock::CancelToken::any_cancelled(ctx.cancel) || clock.is_frame_expired() {
        return Ok(None);
    }
    if let Some(c) = run_gated_rule(
        args,
        ablation::PresolveRuleId::ParallelCols,
        ws,
        ctx,
        &mut gates.parallel_cols,
        clock,
    )? {
        return Ok(Some(c));
    }
    if clock::CancelToken::any_cancelled(ctx.cancel) || clock.is_frame_expired() {
        return Ok(None);
    }
    run_gated_rule(
        args,
        ablation::PresolveRuleId::DualFix,
        ws,
        ctx,
        &mut gates.dual_fix,
        clock,
    )
}

fn unchanged_outcome(
    problem: &problem::Problem,
    counts: record::Counts,
    clock: &mut clock::DetClock,
) -> Result<record::Outcome, record::PresolveError> {
    let initial_km = kernel::model::Model::from_problem(problem)
        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
    let initial_struct = kernel::structure::Structure::extract_from_model(&initial_km, clock);
    Ok(record::Outcome::Unchanged {
        postsolve: Box::new(postsolve::Postsolve::identity().with_reduced(problem)),
        structure: Box::new(initial_struct),
        counts,
    })
}

fn presolve_pass_sub_ticks(nnz: usize, mult: u64, effort_factor: u32) -> u64 {
    math::presolve_work_base(nnz)
        .saturating_mul(mult)
        .saturating_mul(u64::from(effort_factor.max(1)))
        .saturating_mul(64)
        .max(mult.saturating_mul(1_048_576))
}

fn stop_reason_now(
    cancel: Option<&clock::CancelToken>,
    clock: &clock::DetClock,
) -> clock::StopReason {
    if clock::CancelToken::any_cancelled(cancel) {
        clock::StopReason::Cancelled
    } else if clock.is_frame_expired() {
        clock::StopReason::WorkLimit
    } else {
        clock::StopReason::Cancelled
    }
}

fn infeasible_outcome(
    ws: &working::Working,
    contradiction: record::Contradiction,
    sub_ticks: u64,
) -> record::Outcome {
    let mut counts = ws.log.counts;
    counts.work_sub_ticks = sub_ticks;
    record::Outcome::Infeasible {
        contradiction,
        records: ws.log.records.clone(),
        counts,
    }
}

#[cfg(test)]
mod tests;
