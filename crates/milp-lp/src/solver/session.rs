//! Solve execution and exact outcome construction on [`solver::LpSolver`].

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::{clock, domain, invariant as core_invariant, raw, scale};
use milp_exact::number;
use milp_simplex::{engine as simplex_engine, outcome as simplex_outcome, solve as simplex_solve};

use crate::solver;
use crate::solver::{direct, outcome, polish, rebuild, verify};

const DEFAULT_PIVOT_MULTIPLIER: u64 = 64;
const MIN_DEFAULT_PIVOTS: u64 = 100_000;

impl fmt::Debug for solver::LpSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LpSolver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("sense", &self.objective.sense)
            .field("pivots", &self.pivots())
            .finish()
    }
}

impl solver::LpSolver {
    /// Solves a scaled exact specification [`scale::ScaledSpec`] directly with optional presolve,
    /// basis polishing, steering verification, deterministic work-clock updates, and cooperative
    /// cancellation.
    pub fn solve_scaled(
        spec: &scale::ScaledSpec,
        options: &solver::LpOptions,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<solver::LpOutcome, solver::LpError> {
        direct::solve_scaled_impl(spec, options, clock, cancel)
    }

    /// Constructs a stateful [`solver::LpSolver`] initialized directly from a [`scale::ScaledSpec`].
    pub fn from_scaled(
        spec: &scale::ScaledSpec,
        options: &solver::LpOptions,
    ) -> Result<Self, solver::LpError> {
        let lowered = direct::lower_scaled_spec(spec)?;
        let num_rows = usize::try_from(lowered.model.rows()).unwrap_or(usize::MAX);
        let eng_settings = polish::build_engine_settings(options, num_rows);
        let simplex = simplex_engine::Engine::new(Arc::clone(&lowered.model), eng_settings);
        let user_bounds = spec
            .columns
            .iter()
            .map(|c| (c.lower_side, c.upper_side))
            .collect();
        let cols = lowered
            .cols
            .into_iter()
            .map(|c| rebuild::ColMeta {
                id: c.id,
                initially_free_lower: c.free_lower,
                initially_free_upper: c.free_upper,
            })
            .collect();
        let sense = spec
            .objectives
            .first()
            .map_or(raw::RawSense::Minimize, |o| o.original_sense);

        Ok(Self {
            config: rebuild::SolverConfig {
                solver_id: rebuild::next_solver_id(),
                options: *options,
                rescale: Some(spec.rescale.clone()),
            },
            objective: rebuild::ObjectiveSpec {
                sense,
                costs_min: lowered.costs_min,
                offset_min: 0,
            },
            engine: rebuild::EngineRuntime::new(simplex, cols, lowered.rows),
            trail: rebuild::BoundTrail::new(user_bounds),
        })
    }

    /// Solves the current LP warm-started from the active basis with default pivot limit.
    pub fn solve(&mut self) -> Result<solver::LpOutcome, solver::LpError> {
        let cap = self.config.options.pivot_limit.map_or_else(
            || {
                let size = u64::try_from(self.engine.cols.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::try_from(self.engine.rows.len()).unwrap_or(u64::MAX));
                u32::try_from(
                    size.saturating_mul(DEFAULT_PIVOT_MULTIPLIER)
                        .clamp(MIN_DEFAULT_PIVOTS, u64::from(u32::MAX)),
                )
                .unwrap_or(u32::MAX)
            },
            solver::PivotLimit::get,
        );

        self.solve_with_pivots(cap)
    }

    /// Solves the current LP warm-started from the active basis with a cap of `max_pivots`.
    pub fn solve_with_pivots(
        &mut self,
        max_pivots: u32,
    ) -> Result<solver::LpOutcome, solver::LpError> {
        let mut clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        self.solve_with_cancel(max_pivots, &mut clock, None)
    }

    /// Solves the current LP warm-started from the active basis strictly for steering primal
    /// `f64` values (skipping exact certificate construction and basis verification), returning
    /// `None` if proven infeasible or cancelled without a primal iterate.
    pub fn solve_steered_primals(
        &mut self,
        max_pivots: u32,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f64>>, solver::LpError> {
        let before = self.engine.simplex.counters();
        let req = simplex_solve::Request::new(simplex_solve::Budget::new(
            simplex_solve::Pivots::new(max_pivots),
        ))
        .with_bound(simplex_solve::Bound::Asked);
        let primals_res: Result<Option<Vec<f64>>, solver::LpError> =
            match self.engine.simplex.solve_with_cancel(req, cancel) {
                Err(_) => Err(solver::LpError::Invariant(core_invariant::Error::new(
                    &"milp_lp::solver::solve_steered",
                ))),
                Ok(simplex_outcome::Outcome::Infeasible(_)) => Ok(None),
                Ok(simplex_outcome::Outcome::Optimal(view)) => {
                    let mut primals = Vec::with_capacity(self.engine.cols.len());
                    for meta in &self.engine.cols {
                        primals.push(view.value(meta.id).unwrap_or(0.0));
                    }

                    Ok(Some(primals))
                }
                Ok(_) => {
                    if let Some(iter) = self.engine.simplex.iterate() {
                        let mut primals = Vec::with_capacity(self.engine.cols.len());
                        for meta in &self.engine.cols {
                            primals.push(iter.value(meta.id).unwrap_or(0.0));
                        }

                        Ok(Some(primals))
                    } else {
                        Ok(None)
                    }
                }
            };
        let after = self.engine.simplex.counters();
        polish::record_counters(clock, before, after);

        primals_res
    }

    /// Solves the current LP warm-started from the active basis while updating `clock` and
    /// polling `cancel`.
    pub fn solve_with_cancel(
        &mut self,
        max_pivots: u32,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<solver::LpOutcome, solver::LpError> {
        let total_pivots_before = self.pivots();
        let mut pivots_remaining = max_pivots;

        enum UnsolvedCause {
            Other,
            CertificateTrouble,
        }

        enum SolveStep {
            Infeasible(solver::FarkasProof),
            Optimal(verify::BasisCheck),
            Unsolved {
                verdict: solver::LpVerdict,
                scaled_bound: Option<number::Rational>,
                cause: UnsolvedCause,
            },
            Cutoff,
        }

        let need_duals = if self
            .config
            .rescale
            .as_ref()
            .is_none_or(scale::Rescale::is_identity)
        {
            verify::NeedDuals::Yes
        } else {
            verify::NeedDuals::No
        };

        for attempt in 0..2 {
            let active_cols = self.snapshot_active_columns()?;
            let before = self.engine.simplex.counters();
            let req = simplex_solve::Request::new(simplex_solve::Budget::new(
                simplex_solve::Pivots::new(pivots_remaining),
            ));
            let step = match self.engine.simplex.solve_with_cancel(req, cancel) {
                Err(_) => {
                    let after = self.engine.simplex.counters();
                    polish::record_counters(clock, before, after);
                    return Err(solver::LpError::Invariant(core_invariant::Error::new(
                        &"milp_lp::solver::solve",
                    )));
                }
                Ok(simplex_outcome::Outcome::Infeasible(farkas)) => {
                    SolveStep::Infeasible(polish::farkas_from_simplex(&farkas))
                }
                Ok(simplex_outcome::Outcome::Optimal(view)) => {
                    let row_views = self
                        .engine
                        .rows
                        .iter()
                        .map(|r| r.as_view(&active_cols))
                        .collect::<Option<Vec<_>>>()
                        .ok_or(solver::LpError::Overflow)?;
                    SolveStep::Optimal(verify::evaluate_basis(
                        &view,
                        &active_cols,
                        &row_views,
                        &self.objective.costs_min,
                        self.objective.offset_min,
                        need_duals,
                        cancel,
                    ))
                }
                Ok(simplex_outcome::Outcome::Unsolved(u)) => {
                    let verdict = match u.cause {
                        simplex_outcome::Cause::Cancelled => solver::LpVerdict::Cancelled,
                        simplex_outcome::Cause::Budget => solver::LpVerdict::PivotLimit,
                        simplex_outcome::Cause::Numerical(_) | _ => solver::LpVerdict::Unsolved,
                    };
                    let cause = if u.cause
                        == simplex_outcome::Cause::Numerical(simplex_outcome::Trouble::Certificate)
                    {
                        UnsolvedCause::CertificateTrouble
                    } else {
                        UnsolvedCause::Other
                    };
                    let scaled_bound = u.bound.map(|b| number::Rational::from_value(b.value()));
                    SolveStep::Unsolved {
                        verdict,
                        scaled_bound,
                        cause,
                    }
                }
                Ok(simplex_outcome::Outcome::Cutoff(_)) => SolveStep::Cutoff,
                Ok(_) => SolveStep::Unsolved {
                    verdict: solver::LpVerdict::Unsolved,
                    scaled_bound: None,
                    cause: UnsolvedCause::Other,
                },
            };
            let after = self.engine.simplex.counters();
            polish::record_counters(clock, before, after);

            let retry_wider = attempt == 0
                && matches!(
                    step,
                    SolveStep::Unsolved {
                        cause: UnsolvedCause::CertificateTrouble,
                        ..
                    }
                )
                && self
                    .trail
                    .bounds
                    .iter()
                    .any(|b| b.0.is_free() || b.1.is_free());

            let spent =
                u32::try_from(after.pivots.saturating_sub(before.pivots)).unwrap_or(u32::MAX);
            pivots_remaining = pivots_remaining.saturating_sub(spent);

            if retry_wider && pivots_remaining > 0 {
                let pending_rows = self.engine.pending_rows();
                if let Ok((rebuilt_engine, rebuilt_cols, rebuilt_rows)) =
                    rebuild::build_engine_from_state(
                        &self.trail.bounds,
                        &pending_rows,
                        &self.objective.costs_min,
                        domain::BOUND_LIMIT,
                        self.config.options,
                    )
                {
                    self.engine
                        .replace(rebuilt_engine, rebuilt_cols, rebuilt_rows);
                    continue;
                }
            }

            let row_views = self
                .engine
                .rows
                .iter()
                .map(|r| r.as_view(&active_cols))
                .collect::<Option<Vec<_>>>()
                .ok_or(solver::LpError::Overflow)?;
            let mut outcome = match step {
                SolveStep::Infeasible(farkas) => solver::LpOutcome {
                    proof: solver::FeasibilityProof {
                        farkas: Some(farkas),
                        ray: None,
                    },
                    ..solver::LpOutcome::simple(solver::LpVerdict::Infeasible, 0)
                },
                SolveStep::Optimal(mut check) => {
                    if matches!(check, verify::BasisCheck::InvalidBasis)
                        && cancel
                            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
                    {
                        let mut cancelled =
                            solver::LpOutcome::simple(solver::LpVerdict::Cancelled, 0);
                        cancelled.pivots = self.pivots().saturating_sub(total_pivots_before);
                        return Ok(cancelled);
                    }
                    if matches!(check, verify::BasisCheck::InvalidBasis)
                        && self.config.options.polish == solver::PolishMode::Auto
                    {
                        let model_arc = Arc::new(self.engine.simplex.model().clone());
                        let num_rows = usize::try_from(model_arc.rows()).unwrap_or(usize::MAX);
                        let base_settings =
                            polish::build_engine_settings(&self.config.options, num_rows);
                        let polished = polish::polish_basis(
                            polish::PolishContext {
                                model: &model_arc,
                                base_settings,
                                cols: &active_cols,
                                rows: &row_views,
                                costs_min: &self.objective.costs_min,
                                offset_min: self.objective.offset_min,
                                need_duals,
                            },
                            &self.engine.simplex,
                            clock,
                            cancel,
                        );
                        if polished.cancel_state == polish::PolishCancel::Cancelled {
                            let mut cancelled =
                                solver::LpOutcome::simple(solver::LpVerdict::Cancelled, 0);
                            cancelled.pivots = self.pivots().saturating_sub(total_pivots_before);
                            return Ok(cancelled);
                        }
                        check = polished.check;
                    }
                    match check {
                        verify::BasisCheck::Optimal(opt) => self.build_optimal(*opt, need_duals)?,
                        verify::BasisCheck::UnboundedRay { ray, primals } => {
                            self.build_ray(&active_cols, &row_views, ray, primals, clock, cancel)?
                        }
                        verify::BasisCheck::InvalidBasis => {
                            let verdict = if clock::CancelToken::flag_cancelled(cancel) {
                                solver::LpVerdict::Cancelled
                            } else {
                                solver::LpVerdict::Unsolved
                            };
                            solver::LpOutcome::simple(verdict, 0)
                        }
                    }
                }
                SolveStep::Unsolved {
                    verdict,
                    scaled_bound,
                    ..
                } => {
                    let bound = scaled_bound
                        .as_ref()
                        .map(|sb| self.unscale_or_orient(sb))
                        .transpose()?;
                    solver::LpOutcome {
                        exact: solver::ExactOutcome {
                            bound,
                            ..solver::ExactOutcome::default()
                        },
                        scaled: solver::ScaledOutcome {
                            bound: scaled_bound,
                            ..solver::ScaledOutcome::default()
                        },
                        ..solver::LpOutcome::simple(verdict, 0)
                    }
                }
                SolveStep::Cutoff => solver::LpOutcome::simple(solver::LpVerdict::Unsolved, 0),
            };
            outcome.pivots = self.pivots().saturating_sub(total_pivots_before);
            return Ok(outcome);
        }

        Ok(solver::LpOutcome::simple(
            solver::LpVerdict::Unsolved,
            self.pivots().saturating_sub(total_pivots_before),
        ))
    }

    fn unscale_or_orient(
        &self,
        val_min: &number::Rational,
    ) -> Result<number::Rational, solver::LpError> {
        match &self.config.rescale {
            Some(rescale) if !rescale.objectives().is_empty() => {
                Ok(rescale.unscale_objective(0, val_min)?)
            }
            Some(_) => Ok(val_min.clone()),
            None => Ok(verify::orient_rational(
                val_min.clone(),
                self.objective.sense,
            )),
        }
    }

    fn build_optimal(
        &self,
        opt: verify::VerifiedOptimal,
        need_duals: verify::NeedDuals,
    ) -> Result<solver::LpOutcome, solver::LpError> {
        let objective = self.unscale_or_orient(&opt.objective_min)?;
        let primals = match &self.config.rescale {
            Some(rescale) => rescale.unscale_primal(&opt.primals)?,
            None => opt.primals.clone(),
        };
        let (duals, reduced_costs) = if need_duals == verify::NeedDuals::Yes {
            (
                Some(
                    opt.duals_min
                        .into_iter()
                        .map(|d| verify::orient_rational(d, self.objective.sense))
                        .collect(),
                ),
                Some(
                    opt.reduced_costs_min
                        .into_iter()
                        .map(|r| verify::orient_rational(r, self.objective.sense))
                        .collect(),
                ),
            )
        } else {
            (None, None)
        };

        Ok(solver::LpOutcome {
            verdict: solver::LpVerdict::Optimal,
            exact: solver::ExactOutcome {
                objective: Some(objective.clone()),
                bound: Some(objective),
                primals: Some(primals),
                duals,
                reduced_costs,
            },
            scaled: solver::ScaledOutcome {
                objective: Some(opt.objective_min.clone()),
                bound: Some(opt.objective_min),
                primals: Some(opt.primals),
            },
            proof: solver::FeasibilityProof::default(),
            pivots: 0,
        })
    }

    fn build_ray(
        &self,
        active_cols: &[verify::ActiveCol],
        row_views: &[verify::RowView<'_>],
        ray: Vec<(u32, i128)>,
        primals: Option<Vec<number::Rational>>,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> Result<solver::LpOutcome, solver::LpError> {
        let eng_settings =
            polish::build_engine_settings(&self.config.options, self.engine.rows.len());
        outcome::resolve_ray_outcome(
            outcome::RayOutcomeInput {
                model: outcome::ActiveModel {
                    active_cols,
                    row_views,
                    col_count: self.engine.cols.len(),
                    costs_min: Some(&self.objective.costs_min),
                },
                eng_settings,
                candidate: outcome::RayCandidate {
                    rescale: self.config.rescale.as_ref(),
                    ray,
                    primals,
                    pivots: 0,
                },
            },
            clock,
            cancel,
        )
    }
}
