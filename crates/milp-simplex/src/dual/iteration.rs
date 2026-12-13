//! One iteration of the dual simplex method. The float objective only schedules exact bound checks because only an exact bound may stop a solve on cutoff, and work units charged by size with carried budget and debt make every stop point reproducible.
//!
//! Leaving-row BTRAN with bounded DSE weight-drift re-selection (`DSE_MAX_REPICKS = 2` on severe underestimation), certificate retries, typed rebuild reasons and the work charged per pivot.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::acceptance::perturbation;
use crate::dual::acceptance::recovery;
use crate::dual::acceptance::unscaled;
use crate::dual::basis;
use crate::dual::basis::inverse;
use crate::dual::devex::weight;
use crate::dual::ratio;
use crate::dual::trace;
use crate::factor::policy as factor_policy;
use crate::state::{self, domain};
use crate::{policy, session};
use crate::{scale, slot, solve};

// Mutable per-iteration stepping state owned by `Dual`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepState {
    pub(crate) ratio: ratio::Ratio,
    pub(crate) perturbation: perturbation::Perturbation,
    pub(crate) recovery: recovery::Recovery,
    pub(crate) budget: Budget,
    pub(crate) progress: Progress,
}

// Accumulated measurements and trace state owned by `Dual`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Telemetry {
    pub(crate) tally: perturbation::Tally,
    pub(crate) trace: trace::Trace,
    pub(crate) sample: trace::Sample,
    pub(crate) unscaled: unscaled::Unscaled,
    pub(crate) retried: counter_diag::Retried,
}

// One pivot of the dual simplex from a chosen leaving row: the ratio test, the FTRAN that must
// agree with it, the basis change, and whatever rebuild or recovery that calls for.
pub(crate) struct Iteration<'d> {
    basis: &'d mut basis::Basis,
    step: &'d mut StepState,
    telemetry: &'d mut Telemetry,
    relaxation: ratio::Relaxation,
    allowance: domain::Allowance,
}

impl<'d> Iteration<'d> {
    pub(crate) fn new(
        basis: &'d mut basis::Basis,
        step: &'d mut StepState,
        telemetry: &'d mut Telemetry,
        relaxation: ratio::Relaxation,
        allowance: domain::Allowance,
    ) -> Iteration<'d> {
        Iteration {
            basis,
            step,
            telemetry,
            relaxation,
            allowance,
        }
    }

    pub(crate) fn run(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        leaving: pivot::Leaving,
        attempt: recovery::Attempt,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let leaving = self.btran_with_repick(state, leaving, attempt)?;
        if !leaving.infeasibility.is_finite() {
            return Ok(Some(Exit::Trouble(solve::Trouble::Residual)));
        }
        let position = leaving.position;
        self.basis
            .pivoting()
            .price_for_ratio(scaling, state, position)?;

        let limits = ratio::Limits::of(
            attempt,
            self.basis.inverse().pivot_tolerance(),
            &self.basis.tolerances().numerical.feasibility,
            self.relaxation,
        );
        let recovery = &self.step.recovery;
        let choice = self.step.ratio.choose_mut(
            self.basis.workspace_mut().row_mut(),
            ratio::Params {
                direction: leaving.direction(),
                slope: leaving.infeasibility.abs(),
                limits,
            },
            state,
            scaling,
            |var| recovery.tabu(pivot::Change::new(position, var)),
        )?;

        match choice {
            ratio::Choice::Enter { var, alpha, step } => {
                let pivot = pivot::Pivot::new(leaving, var, step, alpha);
                self.enter(state, scaling, counters, pivot, cancel)
            }
            ratio::Choice::Ray => {
                counters.found_ray();
                Ok(Some(leaving.ray()))
            }
            ratio::Choice::Blocked => {
                self.step.recovery.block(position);
                Ok(None)
            }
            ratio::Choice::Hidden => self.hidden(state, scaling, counters, position, cancel),
        }
    }

    // Solves Bᵀρ_r = e_r and refreshes the leaving row's DSE weight. When carried weight was
    // severely underestimated, re-selects the leaving row (bounded by `DSE_MAX_REPICKS`) so
    // cancellation drift cannot force a poor pivot.
    fn btran_with_repick(
        &mut self,
        state: &state::State,
        mut leaving: pivot::Leaving,
        attempt: recovery::Attempt,
    ) -> Result<pivot::Leaving, session::InvariantError> {
        for repick in 0..=policy::DSE_MAX_REPICKS {
            let refresh = self.basis.pivoting().btran(leaving.position)?;
            if attempt != recovery::Attempt::First
                || refresh != weight::Refresh::Repick
                || repick == policy::DSE_MAX_REPICKS
            {
                break;
            }
            let Some(repicked) = self
                .step
                .recovery
                .choose(self.basis, state, self.allowance)?
            else {
                break;
            };
            if repicked.position == leaving.position {
                break;
            }
            leaving = repicked;
            if !leaving.infeasibility.is_finite() {
                break;
            }
        }
        Ok(leaving)
    }

    // The FTRAN must agree with the pivot row's α_rq before the basis changes.
    pub(crate) fn enter(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pivot: pivot::Pivot,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let position = pivot.position();
        let alpha = self
            .basis
            .pivoting()
            .column(scaling, position, pivot.entering())?;
        let tolerances = self.basis.tolerances();
        let drift = match self.basis.inverse().agreement(pivot.priced(), alpha) {
            policy::Agreement::Reject => {
                return self.reject(state, scaling, counters, position, pivot.entering(), cancel);
            }
            policy::Agreement::Agree => None,
            policy::Agreement::Drifting => Some(factor_policy::Reason::PivotMismatch),
        };

        let reason = pivot.apply(state, scaling, self.basis, &self.step.ratio, counters)?;
        let workspace = self.basis.workspace();
        self.telemetry.trace.updated(
            workspace.column().count() + workspace.flip().count(),
            workspace.row().count() + workspace.rho().count(),
        );
        self.step.budget.charge(Work::PIVOT);
        let was_blocked = self.step.recovery.blocked();
        let visit = self
            .step
            .recovery
            .pivoted(position, pivot.entering(), state.partition());
        if was_blocked {
            self.basis.clear_shortlist();
        }
        counters.pivoted();
        if visit == recovery::Visit::Repeated {
            counters.cycled();
        }
        self.telemetry.trace.pivoted(
            state,
            (position, pivot.leaving(), pivot.entering()),
            pivot.step(),
            self.step.ratio.gain(),
        )?;

        let reason = reason.or(drift);
        if let Some(reason) = reason {
            let verified = self.basis.rebuild(
                state,
                scaling,
                counters,
                &mut self.step.budget,
                reason,
                cancel,
            )?;
            if let Some(exit) = self.step.recovery.rebuilt(verified, state.partition()) {
                return Ok(Some(exit));
            }
        }
        self.basis
            .sample(&mut self.telemetry.sample, counters.pivots)?;

        let perturbed = (
            counters.search.deferred_perturbations,
            counters.search.perturbation_raises,
        );
        let gain = self.step.ratio.gain();
        let ref_abs = self.telemetry.trace.reference_abs();
        let is_harris_degenerate = gain <= policy::DEGENERATE_GAIN * (1.0 + ref_abs)
            && pivot.step() <= tolerances.numerical.feasibility.primal;
        let step_progressed = pivot.step() > policy::ZERO && !is_harris_degenerate;
        let (watched, engine_ops) = self.step.progress.watch(
            (&mut self.step.perturbation, &mut self.telemetry.tally),
            state,
            scaling,
            counters,
            tolerances,
            step_progressed,
        )?;
        if engine_ops > 0 {
            self.step.budget.charge_engine_ops(engine_ops);
        }
        if (
            counters.search.deferred_perturbations,
            counters.search.perturbation_raises,
        ) != perturbed
        {
            self.telemetry.trace.rebase();
        }
        Ok(watched)
    }

    // Only entries too small to enter could absorb the row's slope. A refactorisation drops the
    // pivot tolerance to its first step, which may let them; on a factor that fresh already, the
    // row waits for the next basis change.
    fn hidden(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        position: slot::Position,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        if !self.basis.inverse().stale() {
            self.step.recovery.block(position);
            return Ok(None);
        }

        let reason = factor_policy::Reason::HiddenSlope;
        let verified = self.basis.rebuild(
            state,
            scaling,
            counters,
            &mut self.step.budget,
            reason,
            cancel,
        )?;
        Ok(self.step.recovery.rebuilt(verified, state.partition()))
    }

    // The pair is made tabu so the deterministic replay after the refactorisation cannot choose
    // it again.
    fn reject(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        position: slot::Position,
        entering: slot::Var,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let reason = factor_policy::Reason::PivotMismatch;
        counters.rejected();
        self.step.budget.charge(Work::PIVOT);
        self.step
            .recovery
            .forbid(pivot::Change::new(position, entering));

        if self.basis.mismatched() == inverse::Escalation::Exhausted {
            return Ok(Some(Exit::Trouble(solve::Trouble::PivotInstability)));
        }

        let verified = self.basis.rebuild(
            state,
            scaling,
            counters,
            &mut self.step.budget,
            reason,
            cancel,
        )?;
        Ok(self.step.recovery.rebuilt(verified, state.partition()))
    }
}

// Watches the working dual objective: whether it has stalled, and when a cutoff check is due.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Progress {
    cutoff: Option<f64>,
    since_check: u32,
    best: f64,
    stalled: u32,
    deferred_degenerate: u32,
}

impl Progress {
    pub(crate) fn new() -> Progress {
        Progress {
            cutoff: None,
            since_check: 0,
            best: f64::NEG_INFINITY,
            stalled: 0,
            deferred_degenerate: 0,
        }
    }

    // `cutoff` is in the scaled units of the active objective.
    pub(crate) fn begin(&mut self, cutoff: Option<f64>) {
        *self = Progress {
            cutoff,
            ..Progress::new()
        };
    }

    // A continued solve keeps its stall watch and its count towards the next cutoff check.
    pub(crate) fn retarget(&mut self, cutoff: Option<f64>) {
        self.cutoff = cutoff;
    }

    // The working objective now reads `factor` times what it read, a power of two: the best one
    // seen so far is scaled with it, so the stall watch goes on as it was.
    pub(crate) fn rescale(&mut self, factor: f64) {
        self.best *= factor;
    }

    // The f64 objective only decides when the exact bound is worth computing; the exact bound
    // alone decides the cutoff. The objective is computed only when a check is due.
    pub(crate) fn cutoff_due(
        &mut self,
        objective: impl FnOnce() -> Result<f64, session::InvariantError>,
    ) -> Result<bool, session::InvariantError> {
        let Some(cutoff) = self.cutoff else {
            return Ok(false);
        };

        self.since_check += 1;
        if self.since_check < policy::CUTOFF_CHECK_INTERVAL {
            return Ok(false);
        }
        self.since_check = 0;
        Ok(objective()? > cutoff)
    }

    // True once the objective has failed to strictly increase for `limit` pivots in a row.
    pub(crate) fn stalled(&mut self, objective: f64, limit: u32) -> bool {
        if objective > self.best {
            self.best = objective;
            self.stalled = 0;
            return false;
        }

        self.stalled += 1;
        self.stalled >= limit
    }

    // After each pivot, with its dual step: a stall applies or raises the perturbation, and a due
    // cutoff check ends the iterations. In a debug build every change of spread is followed by a
    // check that it left no non-fixed nonbasic's d_j with the wrong sign beyond the dual
    // tolerance; it only reads, and its pass goes to the tally. A release build has no such exit:
    // the d_j it reads are carried by the pivots' updates, and rounding there only steers until
    // acceptance recomputes them.
    pub(crate) fn watch(
        &mut self,
        (perturbation, tally): (&mut perturbation::Perturbation, &mut perturbation::Tally),
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        tolerances: policy::SimplexPolicy,
        step_progressed: bool,
    ) -> Result<(Option<Exit>, u64), session::InvariantError> {
        let spread = tolerances.perturbation;
        let stalled = match perturbation.stall(spread) {
            perturbation::Stall::Deferred(limit) => {
                self.degenerate_deferred(step_progressed, limit)
            }
            perturbation::Stall::Steps(limit) => self.degenerate(step_progressed, limit),
            perturbation::Stall::Objective(limit) => {
                self.stalled(Progress::objective(state, counters)?, limit)
            }
            perturbation::Stall::Never => false,
        };

        let mut engine_ops = 0_u64;
        if stalled {
            let pass = match perturbation.respond(state, scaling, spread)? {
                perturbation::Response::Applied(pass) => {
                    counters.deferred_perturbation();
                    Some(pass)
                }
                perturbation::Response::Raised(pass) => {
                    counters.raised_perturbation();
                    Some(pass)
                }
                perturbation::Response::Unchanged => None,
            };
            if let Some(pass) = pass {
                counters.passed(pass);
                tally.check(state, tolerances.numerical.feasibility.dual)?;
                self.rebase(Progress::objective(state, counters)?);
                engine_ops = pass.count();
            }
        }

        if self.cutoff_due(|| Progress::objective(state, counters))? {
            counters.checked_cutoff();
            return Ok((Some(Exit::Cutoff), engine_ops));
        }
        Ok((None, engine_ops))
    }

    pub(crate) fn rebase(&mut self, objective: f64) {
        self.best = objective;
        self.stalled = 0;
        self.deferred_degenerate = 0;
    }

    fn degenerate_deferred(&mut self, progressed: bool, limit: u32) -> bool {
        if progressed {
            self.stalled = 0;
            return false;
        }

        self.stalled += 1;
        self.deferred_degenerate = self.deferred_degenerate.saturating_add(1);
        self.stalled >= limit || self.deferred_degenerate >= limit.saturating_mul(4)
    }

    // True once `limit` pivots in a row made no dual step.
    fn degenerate(&mut self, progressed: bool, limit: u32) -> bool {
        if progressed {
            self.stalled = 0;
            return false;
        }

        self.stalled += 1;
        self.stalled >= limit
    }

    // The working objective, whose pass is counted.
    fn objective(
        state: &state::State,
        counters: &mut counter::Counters,
    ) -> Result<f64, session::InvariantError> {
        let (objective, pass) = state.working_objective()?;

        counters.passed_objective(pass);
        Ok(objective)
    }
}

// A solve's pivot budget and the work spent against it, so the same inputs stop at the same
// point on every run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClockOps {
    engine: u64,
    factorisation: u64,
    update: u64,
    setup: u64,
}

impl ClockOps {
    const ZERO: ClockOps = ClockOps {
        engine: 0,
        factorisation: 0,
        update: 0,
        setup: 0,
    };

    const fn plus(self, other: ClockOps) -> ClockOps {
        ClockOps {
            engine: self.engine.saturating_add(other.engine),
            factorisation: self.factorisation.saturating_add(other.factorisation),
            update: self.update.saturating_add(other.update),
            setup: self.setup.saturating_add(other.setup),
        }
    }

    fn flush(&mut self, clock: &mut clock::DetClock) {
        if self.engine > 0 {
            clock.record(
                clock::CounterFamily::Engine,
                std::mem::take(&mut self.engine),
            );
        }
        if self.factorisation > 0 {
            clock.record(
                clock::CounterFamily::Factorisation,
                std::mem::take(&mut self.factorisation),
            );
        }
        if self.update > 0 {
            clock.record(
                clock::CounterFamily::Update,
                std::mem::take(&mut self.update),
            );
        }
        if self.setup > 0 {
            clock.record(clock::CounterFamily::Setup, std::mem::take(&mut self.setup));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budget {
    limit: solve::Pivots,
    spent: Work,
    pending: ClockOps,
}

impl Budget {
    // `owed` is work done since the last solve on its behalf, such as loading a snapshot.
    pub(crate) fn new(limit: solve::Pivots, owed: Work) -> Budget {
        Budget {
            limit,
            spent: owed,
            pending: owed.ops,
        }
    }

    pub(crate) fn charge(&mut self, work: Work) {
        self.spent = self.spent.plus(work);
        self.pending = self.pending.plus(work.ops);
    }

    pub(crate) fn charge_engine_ops(&mut self, ops: u64) {
        self.pending.engine = self.pending.engine.saturating_add(ops);
    }

    #[cfg(test)]
    pub(crate) fn exhausted(&self) -> bool {
        self.spent.reaches(self.limit)
    }

    pub(crate) fn poll_clock(&mut self, clock: &mut clock::DetClock) -> bool {
        self.pending.flush(clock);
        self.spent.reaches(self.limit) || clock.is_frame_expired()
    }
}

// Work done between solves, such as loading a snapshot or appending a row, that the next solve
// pays for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Debt(Work);

impl Debt {
    pub(crate) fn owe(&mut self, work: Work) {
        self.0 = self.0.plus(work);
    }

    pub(crate) fn settle(&mut self) -> Work {
        std::mem::take(&mut self.0)
    }
}

// Deterministic work in pivots: a pivot or a rejected pivot is one, a refactorisation and a
// batch of steepest-edge recomputations or of appended rows cost what their size makes them
// worth. Each increment also records exact operation counts onto `DetClock`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    units: u32,
    ops: ClockOps,
}

impl Work {
    pub(crate) const NONE: Work = Work {
        units: 0,
        ops: ClockOps::ZERO,
    };
    pub(crate) const PIVOT: Work = Work {
        units: 1,
        ops: ClockOps {
            engine: clock::SIMPLEX_PIVOT_OPS,
            ..ClockOps::ZERO
        },
    };

    pub(crate) fn refactor(rows: u32) -> Work {
        Work {
            units: rows.div_ceil(policy::REFACTOR_PIVOT_CHARGE),
            ops: ClockOps {
                factorisation: u64::from(rows),
                ..ClockOps::ZERO
            },
        }
    }

    pub(crate) fn reweigh(positions: u32) -> Work {
        Work {
            units: positions.div_ceil(policy::DSE_RECOMPUTE_CHARGE),
            ops: ClockOps {
                update: u64::from(positions),
                ..ClockOps::ZERO
            },
        }
    }

    // A batch of appended rows' own passes over their entries, charged by how many there are.
    pub(crate) fn entries(nonzeros: u64) -> Work {
        let charge = u64::from(policy::APPEND_ENTRY_CHARGE);
        Work {
            units: u32::try_from(nonzeros.div_ceil(charge)).unwrap_or(u32::MAX),
            ops: if nonzeros == 0 {
                ClockOps::ZERO
            } else {
                ClockOps {
                    setup: nonzeros,
                    ..ClockOps::ZERO
                }
            },
        }
    }

    pub(crate) fn plus(self, other: Work) -> Work {
        Work {
            units: self.units.saturating_add(other.units),
            ops: self.ops.plus(other.ops),
        }
    }

    pub(crate) fn reaches(self, pivots: solve::Pivots) -> bool {
        self.units >= pivots.get()
    }
}

// How the iterations of one solve ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Exit {
    Optimal,
    Ray {
        position: slot::Position,
        direction: f64,
    },
    Cutoff,
    Budget,
    Cancelled,
    Trouble(solve::Trouble),
}

/// Basis change of the dual simplex method with bound flips.
///
/// Uses the FTRAN pivot value after the agreement check, as Koberstein advises.
///
/// # References
///
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
/// - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
pub(crate) mod pivot {
    use crate::dual::basis;
    use crate::dual::iteration;
    use crate::dual::ratio;
    use crate::dual::workspace;
    use crate::factor::policy as factor_policy;
    use crate::state::{self, partition};
    use crate::{counter, scale, slot};
    use crate::{policy, session};

    // One basis change as the ratio test chose it: the leaving row, the entering variable, the dual
    // step length and the pivot element α_rq as the pivot row priced it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Pivot {
        leaving: Leaving,
        entering: slot::Var,
        step: f64,
        priced: f64,
    }

    impl Pivot {
        pub(crate) fn new(leaving: Leaving, entering: slot::Var, step: f64, priced: f64) -> Pivot {
            Pivot {
                leaving,
                entering,
                step,
                priced,
            }
        }

        pub(crate) fn position(&self) -> slot::Position {
            self.leaving.position
        }

        // The dual step's length t ≥ 0; zero for a degenerate pivot.
        pub(crate) fn step(&self) -> f64 {
            self.step
        }

        pub(crate) fn leaving(&self) -> slot::Var {
            self.leaving.var
        }

        pub(crate) fn entering(&self) -> slot::Var {
            self.entering
        }

        pub(crate) fn priced(&self) -> f64 {
            self.priced
        }

        // Applies the change once its column has been solved: the dual and primal steps on the
        // state, then the weights and the factor. Returns the factor's reason to rebuild, if any.
        pub(crate) fn apply(
            &self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            basis: &mut basis::Basis,
            ratio: &ratio::Ratio,
            counters: &mut counter::Counters,
        ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
            basis
                .pivoting()
                .update_columns(scaling, state, ratio.flips())?;
            let tolerance = basis.tolerances().numerical.feasibility.dual;
            self.step_duals(
                state,
                (basis.workspace(), tolerance),
                ratio.group(),
                counters,
            )?;
            self.step_primals(state, basis.workspace(), ratio.flips(), counters)?;
            state.settle_crossed(tolerance)?;

            basis.pivoting().exchange(
                self.leaving.position,
                self.leaving.var,
                (self.entering, ratio.gain()),
            )
        }

        // y and d after the step θ = s·t, with s = +1 when the leaving variable is above its upper
        // bound. Members of the final ratio-test group other than the entering variable can end up
        // to the Harris tolerance on the wrong side of zero; their working cost is shifted so d_j is
        // exactly zero instead of carrying the infeasibility, and the entering variable's cost is
        // shifted the same way when its breakpoint was clipped at zero.
        fn step_duals(
            &self,
            state: &mut state::State,
            (workspace, tolerance): (&workspace::Workspace, f64),
            group: &[slot::Var],
            counters: &mut counter::Counters,
        ) -> Result<(), session::InvariantError> {
            let theta = self.leaving.direction() * self.step;

            state.step_duals(
                theta,
                workspace.rho(),
                workspace.row(),
                (self.leaving.var, tolerance),
            )?;

            for &var in group {
                if var != self.entering && state.wrong_signed(var)? {
                    state.shift_to_zero(var)?;
                    counters.shifted();
                }
            }

            if state.shift_to_zero(self.entering)?.abs() > policy::ZERO {
                counters.shifted();
            }
            Ok(())
        }

        // x after the flips and the primal step; the leaving variable ends exactly on the bound it
        // violated, nonbasic on that side.
        fn step_primals(
            &self,
            state: &mut state::State,
            workspace: &workspace::Workspace,
            flips: &[slot::Var],
            counters: &mut counter::Counters,
        ) -> Result<(), session::InvariantError> {
            let side = if self.leaving.direction() > 0.0 {
                partition::Status::Upper
            } else {
                partition::Status::Lower
            };

            let flipped = state.placement().flip(flips, workspace.flip())?;
            counters.flipped(flipped);

            state.placement().pivot(
                self.leaving.position,
                self.entering,
                workspace.column(),
                side,
            )
        }
    }

    // The row chosen to leave, with its signed bound violation: positive above the upper bound.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Leaving {
        pub(crate) position: slot::Position,
        pub(crate) var: slot::Var,
        pub(crate) infeasibility: f64,
    }

    impl Leaving {
        pub(crate) fn direction(&self) -> f64 {
            if self.infeasibility > 0.0 { 1.0 } else { -1.0 }
        }

        // No entering variable can repair the violation: the row is a candidate ray.
        pub(crate) fn ray(&self) -> iteration::Exit {
            iteration::Exit::Ray {
                position: self.position,
                direction: self.direction(),
            }
        }
    }

    // A basis change: `entering` takes the basic position `position`. Ordered by position, then by
    // variable, so a sorted list of them is searched by binary search.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) struct Change {
        position: slot::Position,
        entering: slot::Var,
    }

    impl Change {
        pub(crate) fn new(position: slot::Position, entering: slot::Var) -> Change {
            Change { position, entering }
        }
    }

    // Whether a pricing choice met another candidate of equal key, so that the tie-break decided it.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Tie {
        #[default]
        Alone,
        Tied,
    }

    impl Tie {
        // Tied if either side was.
        pub(crate) fn or(self, other: Tie) -> Tie {
            if self == Tie::Tied || other == Tie::Tied {
                Tie::Tied
            } else {
                Tie::Alone
            }
        }

        pub(crate) fn count(self) -> u64 {
            match self {
                Tie::Alone => 0,
                Tie::Tied => 1,
            }
        }
    }
}

#[cfg(test)]
mod tests_cycle {
    use milp_core::clock;

    use super::pivot;
    use crate::dual;
    use crate::dual::acceptance::recovery;
    use crate::dual::basis;
    use crate::dual::iteration;
    use crate::dual::ratio;
    use crate::index::Key as _;
    use crate::model::{builder, fixture};
    use crate::policy;
    use crate::state::{self, partition};
    use crate::{counter, scale, slot, solve};

    // One row x1 + … + x11 in [0, 11] over unit boxes at zero cost, on the slack basis: every basis
    // that holds one of the twelve variables at the row's position is optimal at x = 0, so a pivot
    // between them moves nothing and a ring of them is a degenerate cycle of twelve bases.
    fn ring() -> (state::State, scale::Scaling) {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..11)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                fixture::between(0, 11),
            )
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let state = state::State::slack(&model, &scaling);
        (state, scaling)
    }

    const RING: usize = 12;

    // The variable at the row's position after `step` pivots around the ring: the logical, then
    // x1 to x11, then the logical again.
    fn member(step: usize) -> slot::Var {
        match u32::try_from(step % RING).unwrap() {
            0 => slot::Var::from_slot(11),
            column => slot::Var::from_slot(column - 1),
        }
    }

    fn recovery_around_the_ring(rule: policy::Window) -> (bool, bool) {
        let (state, _) = ring();
        let position = slot::Position::from_slot(0);
        let mut recovery = recovery::Recovery::new(rule);
        let mut partition = state.partition().clone();
        recovery.begin(&partition);
        let mut repeated = false;

        for step in 1..=RING {
            let entering = member(step);
            partition
                .exchange(position, entering, partition::Status::Lower)
                .unwrap();
            repeated |=
                recovery.pivoted(position, entering, &partition) == recovery::Visit::Repeated;
            if step % 10 == 0 {
                assert_eq!(recovery.rebuilt(basis::Verified::Carried, &partition), None);
            }
        }
        (
            repeated,
            recovery.tabu(pivot::Change::new(position, member(0))),
        )
    }

    // A cycle of twelve bases with a refactorisation of the same basis every ten pivots: the kept
    // window sees the return and forbids the pair that made it; a window reset at every
    // refactorisation never holds the whole cycle.
    #[test]
    fn the_kept_window_sees_a_cycle_across_refactorisations() {
        assert_eq!(recovery_around_the_ring(policy::Window::Kept), (true, true));
        assert_eq!(
            recovery_around_the_ring(policy::Window::Reset),
            (false, false)
        );
    }

    // A repair or a backtrack changed the basis, so the window starts afresh under either rule.
    #[test]
    fn a_rebuild_that_changed_the_basis_starts_the_window_afresh() {
        let (state, _) = ring();
        let position = slot::Position::from_slot(0);
        for moved in [
            basis::Moved::Repaired,
            basis::Moved::Backtracked(pivot::Change::new(position, member(1))),
        ] {
            let mut recovery = recovery::Recovery::new(policy::Window::Kept);
            let mut partition = state.partition().clone();
            recovery.begin(&partition);
            partition
                .exchange(position, member(1), partition::Status::Lower)
                .unwrap();
            let _ = recovery.pivoted(position, member(1), &partition);
            assert_eq!(
                recovery.rebuilt(basis::Verified::Trusted(moved), &partition),
                None
            );
            partition
                .exchange(position, member(0), partition::Status::Lower)
                .unwrap();
            assert_eq!(
                recovery.pivoted(position, member(0), &partition),
                recovery::Visit::New
            );
        }
        assert_eq!(
            basis::Moved::Refactored.then(basis::Moved::Repaired),
            basis::Moved::Repaired
        );
        assert_eq!(
            basis::Moved::Repaired.then(basis::Moved::Backtracked(pivot::Change::new(
                position,
                member(1)
            ))),
            basis::Moved::Backtracked(pivot::Change::new(position, member(1)))
        );
    }

    // What the ring's pivots left: the cycles the guard counted, the refactorisations before the
    // first one, whether the pivot that made it became a tabu pair, whether a pair was entered after
    // it became tabu, and the pivots taken.
    #[derive(Debug, PartialEq)]
    struct Caught {
        cycles: u64,
        refactorisations_before: Option<u64>,
        tabu: bool,
        reentered_tabu: bool,
        pivots: u64,
        amortised: u64,
    }

    // Who picks the entering variable: the script, around the ring, or the ratio test on the priced
    // row, with the tabu pairs excluded.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Entering {
        Ring,
        Chosen,
    }

    // The ring driven through the real pivots, each one taken through `Iteration::enter` with its
    // own BTRAN, PRICE and FTRAN, the factor rebuilt every `limit` updates by the update limit, for a
    // fixed two laps whatever the guard does, or until the ratio test finds nothing to enter. The
    // ring's leaving rows are feasible at x = 0, so CHUZR would never choose them: the script names
    // each leaving row itself, and so shows that the guard catches the cycle and forbids the pair
    // that closed it. The solve then goes on from the basis the ring left, with its window and tabu
    // pairs, and ends optimal; since every basis on the ring is optimal, that shows the guard leaves
    // the solve able to end, not that it broke a cycle CHUZR chose.
    fn scripted(rules: policy::SimplexPolicy, entering: Entering, limit: u32) -> Caught {
        let (mut state, scaling) = ring();
        let settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: policy::Perturbation::Off,
                ..policy::PerturbationPolicy::default()
            },
            ..rules
        };
        let mut dual = dual::Dual::new(&scaling, settings);
        dual.basis.inverse_mut().force_update_limit(limit);
        if rules.refactor.trigger == policy::RefactorTrigger::Amortised {
            dual.basis.inverse_mut().force_amortised();
        }
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        dual.start(&mut state, &scaling, &mut counters, None, &mut clk)
            .unwrap();
        let position = slot::Position::from_slot(0);
        let mut caught = Caught {
            cycles: 0,
            refactorisations_before: None,
            tabu: false,
            reentered_tabu: false,
            pivots: 0,
            amortised: 0,
        };

        for step in 1..=2 * RING {
            let var = state.partition().basic_at(position).unwrap();
            dual.basis.pivoting().btran(position).unwrap();
            dual.basis
                .pivoting()
                .price(&scaling, &state, position)
                .unwrap();
            let leaving = pivot::Leaving {
                position,
                var,
                infeasibility: -f64::MIN_POSITIVE,
            };
            let entering = match entering {
                Entering::Ring => member(step),
                Entering::Chosen => {
                    let limits = ratio::Limits::of(
                        recovery::Attempt::First,
                        dual.basis.inverse().pivot_tolerance(),
                        &dual.basis.tolerances().numerical.feasibility,
                        ratio::Relaxation::Harris,
                    );
                    let recovery = &dual.step.recovery;
                    let choice = dual
                        .step
                        .ratio
                        .choose(
                            ratio::Request {
                                row: dual.basis.workspace().row(),
                                direction: leaving.direction(),
                                slope: leaving.infeasibility.abs(),
                                limits,
                            },
                            &state,
                            &scaling,
                            |var| recovery.tabu(pivot::Change::new(position, var)),
                        )
                        .unwrap();
                    let ratio::Choice::Enter { var, .. } = choice else {
                        break;
                    };
                    var
                }
            };
            caught.reentered_tabu |= dual
                .step
                .recovery
                .tabu(pivot::Change::new(position, entering));
            let priced = dual.basis.workspace().row().value(entering).unwrap();
            let pivot = pivot::Pivot::new(leaving, entering, 0.0, priced);
            let refactorisations =
                counters.rebuilds.routine.update_limit + counters.rebuilds.routine.amortised;
            let exit = dual
                .iteration()
                .enter(&mut state, &scaling, &mut counters, pivot, None)
                .unwrap();
            assert_eq!(exit, None);
            if counters.search.cycles > 0 && caught.refactorisations_before.is_none() {
                caught.refactorisations_before = Some(refactorisations);
                caught.tabu = dual
                    .step
                    .recovery
                    .tabu(pivot::Change::new(position, entering));
            }
        }
        caught.cycles = counters.search.cycles;
        caught.pivots = counters.pivots;
        caught.amortised = counters.rebuilds.routine.amortised;
        assert_eq!(
            dual.iterate(&mut state, &scaling, &mut counters, None, &mut clk)
                .unwrap(),
            iteration::Exit::Optimal
        );
        if entering == Entering::Ring {
            assert!(
                counters.rebuilds.routine.update_limit + counters.rebuilds.routine.amortised >= 2
            );
        }
        caught
    }

    fn rules(cycle: policy::Window) -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            refactor: policy::RefactorPolicy {
                cycle,
                ..policy::RefactorPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    // The cycle is longer than the refactorisation interval. Kept across the refactorisations, the
    // window holds the basis the ring returns to, so the return is counted and the pivot that made
    // it becomes a tabu pair, with a refactorisation between the two visits; reset at each one, the
    // window never holds the whole cycle and nothing is caught.
    #[test]
    fn the_kept_window_catches_a_degenerate_cycle_across_refactorisations() {
        let kept = scripted(rules(policy::Window::Kept), Entering::Ring, 10);
        assert!(kept.cycles > 0);
        assert!(kept.refactorisations_before.unwrap() >= 1);
        assert!(kept.tabu);

        let reset = scripted(rules(policy::Window::Reset), Entering::Ring, 10);
        assert_eq!(
            (reset.cycles, reset.refactorisations_before, reset.tabu),
            (0, None, false)
        );
    }

    // The same guard with the ratio test choosing each entering variable on the ring. The ratio
    // test closes a cycle within a few pivots, so the factor is rebuilt after every update to put a
    // refactorisation inside it. Kept, the window counts the return, the pair that made it becomes
    // tabu and is never entered again, and the ring runs out of pivots long before its two laps;
    // reset at each refactorisation, nothing is caught and the pivots go round to the end, as a solve
    // would to its budget.
    #[test]
    fn the_kept_window_catches_the_cycle_the_ratio_test_pivots_around() {
        let kept = scripted(rules(policy::Window::Kept), Entering::Chosen, 1);
        assert!(kept.cycles > 0);
        assert!(kept.refactorisations_before.unwrap() >= 1);
        assert!(kept.tabu && !kept.reentered_tabu);
        assert!(kept.pivots < 2 * RING as u64);

        let reset = scripted(rules(policy::Window::Reset), Entering::Chosen, 1);
        assert_eq!(
            (reset.cycles, reset.tabu, reset.pivots),
            (0, false, 2 * RING as u64)
        );
    }

    // The amortised trigger may rebuild the factor as often as the update floor allows, inside a
    // cycle of twelve bases. Forced to fire at the floor, it rebuilds the factor on its own reason
    // every ten updates; with the update limit forced to the floor as well, the limit fires first.
    // Either way the kept window holds the whole ring, the return is counted and becomes a tabu
    // pair, and the solve ends optimal, the same way with every CHUZR read off the heap of its rows.
    #[test]
    fn the_kept_window_catches_a_degenerate_cycle_across_amortised_refactorisations() {
        let base = rules(policy::Window::Kept);
        let amortised = policy::SimplexPolicy {
            refactor: policy::RefactorPolicy {
                trigger: policy::RefactorTrigger::Amortised,
                ..base.refactor
            },
            ..base
        };
        for limit in [10 * policy::UPDATE_LIMIT_MIN, policy::UPDATE_LIMIT_MIN] {
            let kept = scripted(amortised, Entering::Ring, limit);
            let ranked = policy::SimplexPolicy {
                pricing: policy::PricingPolicy {
                    chuzr: policy::Chuzr::Ranked,
                    ..amortised.pricing
                },
                ..amortised
            };
            assert_eq!(scripted(ranked, Entering::Ring, limit), kept, "{limit}");
            assert!(kept.cycles > 0, "{limit}");
            assert!(kept.refactorisations_before.unwrap() >= 1, "{limit}");
            assert!(kept.tabu, "{limit}");
            assert_eq!(
                kept.amortised > 0,
                limit > policy::UPDATE_LIMIT_MIN,
                "{limit}"
            );
        }
    }
}
