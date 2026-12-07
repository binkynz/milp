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

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{
    basis, inverse, perturbation, pivot, pricing_weight as weight, ratio, recovery, trace, unscaled,
};
use crate::engine::{self, tolerance};
use crate::factor::policy;
use crate::state::{self, domain};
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
    ) -> Result<Option<Exit>, engine::InvariantError> {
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
            &self.basis.tolerances().feasibility,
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
    ) -> Result<pivot::Leaving, engine::InvariantError> {
        for repick in 0..=tolerance::DSE_MAX_REPICKS {
            let refresh = self.basis.pivoting().btran(leaving.position)?;
            if attempt != recovery::Attempt::First
                || refresh != weight::Refresh::Repick
                || repick == tolerance::DSE_MAX_REPICKS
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
    ) -> Result<Option<Exit>, engine::InvariantError> {
        let position = pivot.position();
        let alpha = self
            .basis
            .pivoting()
            .column(scaling, position, pivot.entering())?;
        let tolerances = self.basis.tolerances();
        let drift = match self.basis.inverse().agreement(pivot.priced(), alpha) {
            tolerance::Agreement::Reject => {
                return self.reject(state, scaling, counters, position, pivot.entering(), cancel);
            }
            tolerance::Agreement::Agree => None,
            tolerance::Agreement::Drifting => Some(policy::Reason::PivotMismatch),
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
        let watched = self.step.progress.watch(
            (&mut self.step.perturbation, &mut self.telemetry.tally),
            state,
            scaling,
            counters,
            tolerances,
            pivot.step(),
        );
        if (
            counters.search.deferred_perturbations,
            counters.search.perturbation_raises,
        ) != perturbed
        {
            self.telemetry.trace.rebase();
        }
        watched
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
    ) -> Result<Option<Exit>, engine::InvariantError> {
        if !self.basis.inverse().stale() {
            self.step.recovery.block(position);
            return Ok(None);
        }

        let reason = policy::Reason::HiddenSlope;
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
    ) -> Result<Option<Exit>, engine::InvariantError> {
        let reason = policy::Reason::PivotMismatch;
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
}

impl Progress {
    pub(crate) fn new() -> Progress {
        Progress {
            cutoff: None,
            since_check: 0,
            best: f64::NEG_INFINITY,
            stalled: 0,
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
        objective: impl FnOnce() -> Result<f64, engine::InvariantError>,
    ) -> Result<bool, engine::InvariantError> {
        let Some(cutoff) = self.cutoff else {
            return Ok(false);
        };

        self.since_check += 1;
        if self.since_check < tolerance::CUTOFF_CHECK_INTERVAL {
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
        tolerances: tolerance::Tolerances,
        step: f64,
    ) -> Result<Option<Exit>, engine::InvariantError> {
        let spread = tolerances.perturbation;
        let stalled = match perturbation.stall(spread) {
            perturbation::Stall::Steps(limit) => self.degenerate(step > 0.0, limit),
            perturbation::Stall::Objective(limit) => {
                self.stalled(Progress::objective(state, counters)?, limit)
            }
            perturbation::Stall::Never => false,
        };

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
                tally.check(state, tolerances.feasibility.dual)?;
                self.rebase(Progress::objective(state, counters)?);
            }
        }

        if self.cutoff_due(|| Progress::objective(state, counters))? {
            counters.checked_cutoff();
            return Ok(Some(Exit::Cutoff));
        }
        Ok(None)
    }

    pub(crate) fn rebase(&mut self, objective: f64) {
        self.best = objective;
        self.stalled = 0;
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
    ) -> Result<f64, engine::InvariantError> {
        let (objective, pass) = state.working_objective()?;

        counters.passed_objective(pass);
        Ok(objective)
    }
}

// A solve's pivot budget and the work spent against it, so the same inputs stop at the same
// point on every run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budget {
    limit: solve::Pivots,
    spent: Work,
}

impl Budget {
    // `owed` is work done since the last solve on its behalf, such as loading a snapshot.
    pub(crate) fn new(limit: solve::Pivots, owed: Work) -> Budget {
        Budget { limit, spent: owed }
    }

    pub(crate) fn charge(&mut self, work: Work) {
        self.spent = self.spent.plus(work);
    }

    pub(crate) fn exhausted(&self) -> bool {
        self.spent.reaches(self.limit)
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
// worth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work(u32);

impl Work {
    pub(crate) const NONE: Work = Work(0);
    pub(crate) const PIVOT: Work = Work(1);

    pub(crate) fn refactor(rows: u32) -> Work {
        Work(rows.div_ceil(tolerance::REFACTOR_PIVOT_CHARGE))
    }

    pub(crate) fn reweigh(positions: u32) -> Work {
        Work(positions.div_ceil(tolerance::DSE_RECOMPUTE_CHARGE))
    }

    // A batch of appended rows' own passes over their entries, charged by how many there are.
    pub(crate) fn entries(nonzeros: u64) -> Work {
        let charge = u64::from(tolerance::APPEND_ENTRY_CHARGE);
        Work(u32::try_from(nonzeros.div_ceil(charge)).unwrap_or(u32::MAX))
    }

    pub(crate) fn plus(self, other: Work) -> Work {
        Work(self.0.saturating_add(other.0))
    }

    pub(crate) fn reaches(self, pivots: solve::Pivots) -> bool {
        self.0 >= pivots.get()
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
