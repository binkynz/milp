//! One iteration of the dual simplex method. The float objective only schedules exact bound checks because only an exact bound may stop a solve on cutoff, and work units charged by size with carried budget and debt make every stop point reproducible.
//!
//! Leaving-row BTRAN with bounded DSE weight-drift re-selection (`DSE_MAX_REPICKS = 2` on severe underestimation), certificate retries, typed rebuild reasons and the work charged per pivot.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.

use milp_core::clock;

use crate::basis::{self, inverse, recovery, unscaled};
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{basis as dual_basis, devex_weight as weight, perturbation, pivot, ratio, trace};
use crate::factor::policy as factor_policy;
use crate::state::{self, domain};
use crate::{policy, session};
use crate::{scale, slot, solve};

// Mutable per-iteration stepping state owned by `Dual`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepState {
    pub(crate) ratio: ratio::Ratio,
    pub(crate) perturbation: perturbation::Perturbation,
    pub(crate) budget: crate::basis::work::Budget,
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
    basis: dual_basis::DualBasis<'d>,
    step: &'d mut StepState,
    telemetry: &'d mut Telemetry,
    relaxation: ratio::Relaxation,
    allowance: domain::Allowance,
}

impl<'d> Iteration<'d> {
    pub(crate) fn new(
        basis: dual_basis::DualBasis<'d>,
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
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let leaving = self.btran_with_repick(state, leaving, attempt)?;
        if !leaving.infeasibility.is_finite() {
            return Ok(Some(Exit::Trouble(solve::Trouble::Residual)));
        }
        let position = leaving.position;
        self.basis
            .pivoting()
            .price_for_ratio(scaling, state, position)?;

        if self.basis.shared.keeps_free() {
            let row = self.basis.shared.workspace.row();
            state.placement().turn_free(row, leaving.direction())?;
        }

        let limits = ratio::Limits::of(
            attempt,
            self.basis.inverse().pivot_tolerance(),
            &self.basis.tolerances().numerical.feasibility,
            self.relaxation,
        );
        let choice = {
            let recovery = &self.basis.shared.recovery;
            self.step.ratio.choose_mut(
                self.basis.shared.workspace.row_mut(),
                ratio::Params {
                    direction: leaving.direction(),
                    slope: leaving.infeasibility.abs(),
                    limits,
                },
                state,
                scaling,
                |var| recovery.tabu(recovery::Change::new(position, var)),
            )?
        };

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
                self.basis.recovery_mut().block(position);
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
            let Some(repicked) = self.basis.choose_filtered(state, self.allowance)? else {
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
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let position = pivot.position();
        let alpha = self
            .basis
            .pivoting()
            .column(scaling, position, pivot.entering())?;
        let tolerances = self.basis.tolerances();
        let drift = match self.basis.inverse().agreement(pivot.priced(), alpha) {
            policy::numerical::Agreement::Reject => {
                return self.reject(state, scaling, counters, position, pivot.entering(), cancel);
            }
            policy::numerical::Agreement::Agree => None,
            policy::numerical::Agreement::Drifting => Some(factor_policy::Reason::PivotMismatch),
        };

        let reason = pivot.apply(state, scaling, &mut self.basis, &self.step.ratio, counters)?;
        let workspace = self.basis.workspace();
        self.telemetry.trace.updated(
            workspace.column().count() + workspace.flip().count(),
            workspace.row().count() + workspace.rho().count(),
        );
        self.step.budget.charge(crate::basis::work::Work::PIVOT);
        let was_blocked = self.basis.recovery().blocked();
        let visit =
            self.basis
                .recovery_mut()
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
                basis::verify::VerifyEnv {
                    state,
                    scaling,
                    counters,
                    cancel,
                },
                &mut self.step.budget,
                reason,
            )?;
            if let Some(stop) = self
                .basis
                .recovery_mut()
                .rebuilt(verified, state.partition())
            {
                return Ok(Some(Exit::from_stop(stop)));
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
        self.step.progress.gained(gain);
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
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        if !self.basis.inverse().stale() {
            self.basis.recovery_mut().block(position);
            return Ok(None);
        }

        let reason = factor_policy::Reason::HiddenSlope;
        let verified = self.basis.rebuild(
            basis::verify::VerifyEnv {
                state,
                scaling,
                counters,
                cancel,
            },
            &mut self.step.budget,
            reason,
        )?;
        Ok(self
            .basis
            .recovery_mut()
            .rebuilt(verified, state.partition())
            .map(Exit::from_stop))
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
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<Exit>, session::InvariantError> {
        let reason = factor_policy::Reason::PivotMismatch;
        counters.rejected();
        self.step.budget.charge(crate::basis::work::Work::PIVOT);
        self.basis
            .recovery_mut()
            .forbid(recovery::Change::new(position, entering));

        if self.basis.mismatched() == inverse::Escalation::Exhausted {
            return Ok(Some(Exit::Trouble(solve::Trouble::PivotInstability)));
        }

        let verified = self.basis.rebuild(
            basis::verify::VerifyEnv {
                state,
                scaling,
                counters,
                cancel,
            },
            &mut self.step.budget,
            reason,
        )?;
        Ok(self
            .basis
            .recovery_mut()
            .rebuilt(verified, state.partition())
            .map(Exit::from_stop))
    }
}

// Watches the working dual objective: whether it has stalled, and when a cutoff check is due.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Progress {
    cutoff: Option<f64>,
    since_check: u32,
    // The objective when it was last computed and the gain of every pivot since.
    running: Option<f64>,
    crossed: bool,
    best: f64,
    stalled: u32,
    deferred_degenerate: u32,
}

impl Progress {
    pub(crate) fn new() -> Progress {
        Progress {
            cutoff: None,
            since_check: 0,
            running: None,
            crossed: false,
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
        self.crossed &= self.cutoff == cutoff;
        self.cutoff = cutoff;
    }

    // The working objective now reads `factor` times what it read, a power of two: the best one
    // seen so far is scaled with it, so the stall watch goes on as it was.
    pub(crate) fn rescale(&mut self, factor: f64) {
        self.best *= factor;
        self.running = self.running.map(|running| running * factor);
    }

    // A pivot raised the working dual objective by `gain`.
    pub(crate) fn gained(&mut self, gain: f64) {
        self.running = self.running.map(|running| running + gain);
    }

    // The f64 objective only decides when the exact bound is worth computing; the exact bound
    // alone decides the cutoff. A check is due at the pivot that crosses the cutoff, once, and
    // otherwise every few pivots. The pivots' gains say when to compute the objective.
    pub(crate) fn cutoff_due(
        &mut self,
        objective: impl FnOnce() -> Result<f64, session::InvariantError>,
    ) -> Result<bool, session::InvariantError> {
        let Some(cutoff) = self.cutoff else {
            return Ok(false);
        };

        self.since_check += 1;
        let scheduled = self.since_check >= policy::CUTOFF_CHECK_INTERVAL;
        let crossing = !self.crossed && self.running.is_none_or(|running| running > cutoff);
        if !scheduled && !crossing {
            return Ok(false);
        }
        if scheduled {
            self.since_check = 0;
        }

        let objective = objective()?;
        self.running = Some(objective);
        let above = objective > cutoff;
        self.crossed |= above;
        Ok(above)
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
        self.running = Some(objective);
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

impl Exit {
    pub(crate) fn from_stop(stop: recovery::RebuildStop) -> Exit {
        match stop {
            recovery::RebuildStop::Cancelled => Exit::Cancelled,
            recovery::RebuildStop::Trouble(trouble) => Exit::Trouble(trouble),
        }
    }
}

#[cfg(test)]
mod tests_cycle {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::basis::{self, recovery};
    use crate::dual;
    use crate::dual::{iteration, pivot, ratio};
    use crate::model::{builder, fixture};
    use crate::policy;
    use crate::state::{self, partition};
    use crate::{counter, scale, slot, solve};

    // One row x1 + … + x11 in [0, 11] over unit boxes at zero cost, on the slack basis: every basis
    // that holds one of the twelve variables at the row's position is optimal at x = 0, so a pivot
    // between them moves nothing and a ring of them is a degenerate cycle of twelve bases.
    fn ring() -> (state::State, scale::Scaling) {
        ring_of(RING)
    }

    fn ring_of(ring_len: usize) -> (state::State, scale::Scaling) {
        let mut builder = builder::Builder::new();
        let cols = ring_len.saturating_sub(1);
        let columns: Vec<_> = (0..cols)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                fixture::between(0, i64::try_from(cols).unwrap()),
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
    // x1 to x_{ring_len-1}, then the logical again.
    fn member_of(step: usize, ring_len: usize) -> slot::Var {
        let cols = u32::try_from(ring_len.saturating_sub(1)).unwrap();
        match u32::try_from(step % ring_len).unwrap() {
            0 => slot::Var::from_slot(cols),
            column => slot::Var::from_slot(column - 1),
        }
    }

    fn member(step: usize) -> slot::Var {
        member_of(step, RING)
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
                assert_eq!(
                    recovery.rebuilt(basis::verify::Verified::Carried, &partition),
                    None
                );
            }
        }
        (
            repeated,
            recovery.tabu(recovery::Change::new(position, member(0))),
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
            basis::verify::Moved::Repaired,
            basis::verify::Moved::Backtracked(recovery::Change::new(position, member(1))),
        ] {
            let mut recovery = recovery::Recovery::new(policy::Window::Kept);
            let mut partition = state.partition().clone();
            recovery.begin(&partition);
            partition
                .exchange(position, member(1), partition::Status::Lower)
                .unwrap();
            let _ = recovery.pivoted(position, member(1), &partition);
            assert_eq!(
                recovery.rebuilt(basis::verify::Verified::Trusted(moved), &partition),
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
            basis::verify::Moved::Refactored.then(basis::verify::Moved::Repaired),
            basis::verify::Moved::Repaired
        );
        assert_eq!(
            basis::verify::Moved::Repaired.then(basis::verify::Moved::Backtracked(
                recovery::Change::new(position, member(1))
            )),
            basis::verify::Moved::Backtracked(recovery::Change::new(position, member(1)))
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
    fn scripted(
        rules: policy::SimplexPolicy,
        entering: Entering,
        limit: u32,
        laps: usize,
    ) -> Caught {
        scripted_ring(rules, entering, limit, RING, laps)
    }

    fn scripted_ring(
        rules: policy::SimplexPolicy,
        entering: Entering,
        limit: u32,
        ring_len: usize,
        laps: usize,
    ) -> Caught {
        let (mut state, scaling) = ring_of(ring_len);
        let settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: policy::Perturbation::Off,
                ..policy::PerturbationPolicy::default()
            },
            ..rules
        };
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(&mut basis, solve::Pivots::new(1_000), None);
        basis.inverse_mut().set_update_limit(limit);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clk,
        )
        .unwrap();
        if rules.refactor.trigger == policy::RefactorTrigger::Amortised {
            basis.inverse_mut().clear_amortised_cost();
        }
        let position = slot::Position::from_slot(0);
        let mut caught = Caught {
            cycles: 0,
            refactorisations_before: None,
            tabu: false,
            reentered_tabu: false,
            pivots: 0,
            amortised: 0,
        };

        for step in 1..=laps * ring_len {
            let var = state.partition().basic_at(position).unwrap();
            dual.dual_basis(&mut basis)
                .pivoting()
                .btran(position)
                .unwrap();
            dual.dual_basis(&mut basis)
                .pivoting()
                .price(&scaling, &state, position)
                .unwrap();
            let leaving = pivot::Leaving {
                position,
                var,
                infeasibility: -f64::MIN_POSITIVE,
            };
            let entering = match entering {
                Entering::Ring => member_of(step, ring_len),
                Entering::Chosen => {
                    let limits = ratio::Limits::of(
                        recovery::Attempt::First,
                        basis.inverse().pivot_tolerance(),
                        &basis.tolerances().numerical.feasibility,
                        ratio::Relaxation::Harris,
                    );
                    let recovery = basis.recovery();
                    let choice = dual
                        .step
                        .ratio
                        .choose(
                            ratio::tests::Request {
                                row: basis.workspace().row(),
                                direction: leaving.direction(),
                                slope: leaving.infeasibility.abs(),
                                limits,
                            },
                            &state,
                            &scaling,
                            |var| recovery.tabu(recovery::Change::new(position, var)),
                        )
                        .unwrap();
                    let ratio::Choice::Enter { var, .. } = choice else {
                        break;
                    };
                    var
                }
            };
            caught.reentered_tabu |= basis
                .recovery()
                .tabu(recovery::Change::new(position, entering));
            let priced = basis.workspace().row().value(entering).unwrap();
            let pivot = pivot::Pivot::new(leaving, entering, 0.0, priced);
            let refactorisations =
                counters.rebuilds.routine.update_limit + counters.rebuilds.routine.amortised;
            basis.inverse_mut().set_update_limit(limit);
            if rules.refactor.trigger == policy::RefactorTrigger::Amortised {
                basis.inverse_mut().clear_amortised_cost();
            }
            let exit = dual
                .iteration(&mut basis)
                .enter(&mut state, &scaling, &mut counters, pivot, None)
                .unwrap();
            assert_eq!(exit, None);
            if counters.search.cycles > 0 && caught.refactorisations_before.is_none() {
                caught.refactorisations_before = Some(refactorisations);
                caught.tabu = basis
                    .recovery()
                    .tabu(recovery::Change::new(position, entering));
            }
        }
        caught.cycles = counters.search.cycles;
        caught.pivots = counters.pivots;
        caught.amortised = counters.rebuilds.routine.amortised;
        assert_eq!(
            dual.iterate(
                &mut basis,
                &mut state,
                &scaling,
                &mut counters,
                None,
                &mut clk
            )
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
        let kept = scripted(rules(policy::Window::Kept), Entering::Ring, 10, 2);
        assert!(kept.cycles > 0);
        assert!(kept.refactorisations_before.unwrap() >= 1);
        assert!(kept.tabu);

        let reset = scripted(rules(policy::Window::Reset), Entering::Ring, 10, 2);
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
        let kept = scripted(rules(policy::Window::Kept), Entering::Chosen, 1, 2);
        assert!(kept.cycles > 0);
        assert!(kept.refactorisations_before.unwrap() >= 1);
        assert!(kept.tabu && !kept.reentered_tabu);
        assert!(kept.pivots < 2 * RING as u64);

        let reset = scripted(rules(policy::Window::Reset), Entering::Chosen, 1, 2);
        assert_eq!(
            (reset.cycles, reset.tabu, reset.pivots),
            (0, false, 2 * RING as u64)
        );
    }

    // The amortised trigger may rebuild the factor as often as the update floor allows, inside a
    // cycle of twelve bases (< CYCLE_WINDOW = 64). Forced to fire at the floor, it rebuilds the factor
    // on its own reason every `UPDATE_LIMIT_MIN` updates; with the update limit forced to the
    // floor as well, the limit fires first.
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
        let ring_len = usize::try_from(policy::UPDATE_LIMIT_MIN)
            .unwrap()
            .saturating_add(2);
        let laps = 2;
        for limit in [10 * policy::UPDATE_LIMIT_MIN, policy::UPDATE_LIMIT_MIN] {
            let kept = scripted_ring(amortised, Entering::Ring, limit, ring_len, laps);
            let ranked = policy::SimplexPolicy {
                pricing: policy::PricingPolicy {
                    chuzr: policy::Chuzr::Ranked,
                    ..amortised.pricing
                },
                ..amortised
            };
            assert_eq!(
                scripted_ring(ranked, Entering::Ring, limit, ring_len, laps),
                kept,
                "{limit}"
            );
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
