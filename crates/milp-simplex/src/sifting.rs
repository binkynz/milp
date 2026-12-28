//! Column-generation sifting solver for wide linear programs.
//!
//! Reads working variable and row bounds strictly from `core.state()`. Invariant:
//! `core` remains synchronized to full `model` dimensions on every exit path,
//! including [`PhaseOutcome::Stopped`] and [`PhaseOutcome::NumericalLimit`].
//!
//! Each round solves a restricted model over a small working set of columns, with every
//! other column pinned at a bound and folded into the row bounds exactly. Pricing the
//! pinned columns against the restricted duals, or against a restricted Farkas ray,
//! either supplies the next columns or proves the claim for the whole model. Rounds
//! after the first start from the previous basis. Whenever sifting cannot finish cleanly,
//! the full dual simplex takes over from the best basis known.
//!
//! # References
//!
//! - R. E. Bixby, J. W. Gregory, I. J. Lustig, R. E. Marsten, and D. F. Shanno (1992),
//!   "Very large-scale linear programming: a case study in combining interior point and
//!   simplex methods", *Operations Research*.

mod pricing;
mod warm;
mod working;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec, Key};
use milp_core::util::usize_to_u64;

use self::pricing::{Candidate, Objective};
use self::warm::WarmBasis;
use self::working::Restriction;
use crate::basis::SimplexCore;
use crate::counter::{RunControl, StopKind};
use crate::dual;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::slot::{self, Row, Var};
use crate::state::Status;

/// Columns per row above which a model counts as wide.
const WIDE_RATIO: usize = 2;
/// Rounds allowed before the full dual simplex finishes from the current basis.
const MAX_ROUNDS: u32 = 200;
/// Scan operations batched between two stop checks.
const POLL_OPS: usize = 4096;
/// Roundoff allowance on primal feasibility relative to the magnitude of a bound.
const BOUND_ROUNDOFF: f64 = 1e-13;

/// Solves a wide LP via column-generation sifting while keeping `core` in full dimensions.
pub(crate) fn solve_sifting(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    let wide = model.var_count() > model.row_count().saturating_mul(WIDE_RATIO);
    if !wide || SiftingEngine::seed_target(model) >= model.var_count() {
        return dual::solve_dual(model, core, control);
    }
    SiftingEngine::new(model, core, control)?.run()
}

/// Result of one sifting round.
enum Step {
    /// The working set changed; solve it again.
    Continue,
    /// Sifting cannot conclude; the full dual simplex must.
    Delegate,
    /// The solve is over.
    Finish(PhaseOutcome),
}

/// Single-owner sifting solve over a borrowed full-dimension [`SimplexCore`].
///
/// `core` is only written when a basis is lifted into it, so it never leaves the
/// dimensions of `model`.
struct SiftingEngine<'a, 'clock> {
    model: &'a Model,
    core: &'a mut SimplexCore,
    control: &'a mut RunControl<'clock>,
    /// Columns in the working set.
    active: BitSet<Var>,
    /// Full column behind each restricted column, in ascending order.
    columns: IndexVec<Var, Var>,
    /// Nonbasic status of every column; it pins the ones outside the working set.
    resting: IndexVec<Var, Status>,
    /// Columns added by the latest pricing pass.
    recent: BitSet<Var>,
    /// Columns purged once already. They are never purged again, so rounds are finite.
    purged: BitSet<Var>,
    /// Basis of the latest restricted solve.
    warm: Option<WarmBasis>,
    rounds: u32,
    /// Row multipliers being priced, in the scaled space of `core`.
    multipliers: IndexVec<Row, f64>,
    /// Attractive columns found by the latest pricing pass.
    priced: Vec<Candidate>,
    /// Scan operations not yet charged.
    pending_ops: usize,
}

impl<'a, 'clock> SiftingEngine<'a, 'clock> {
    fn new(
        model: &'a Model,
        core: &'a mut SimplexCore,
        control: &'a mut RunControl<'clock>,
    ) -> Result<SiftingEngine<'a, 'clock>, Error> {
        let var_count = slot::checked_len("sifting.vars", model.var_count())?;
        let mut multipliers = IndexVec::with_capacity(model.row_count());
        multipliers.fill(model.row_count(), 0.0);
        let identity: IndexVec<Var, Var> = model.bounds().keys().collect();
        let mut resting = IndexVec::with_capacity(model.var_count());
        resting.fill(model.var_count(), Status::SuperBasic);
        let incoming = WarmBasis::capture(core, &identity, var_count, &mut resting)?;
        let mut engine = SiftingEngine {
            model,
            core,
            control,
            active: BitSet::new(var_count),
            columns: IndexVec::new(),
            resting,
            recent: BitSet::new(var_count),
            purged: BitSet::new(var_count),
            warm: (incoming.structural_count() > 0).then_some(incoming),
            rounds: 0,
            multipliers,
            priced: Vec::new(),
            pending_ops: 0,
        };
        engine.seed()?;
        Ok(engine)
    }

    fn run(mut self) -> Result<PhaseOutcome, Error> {
        loop {
            match self.round() {
                Ok(Step::Continue) => {}
                Ok(Step::Finish(outcome)) => return Ok(outcome),
                Ok(Step::Delegate) => return self.delegate(),
                Err(err) if Self::is_recoverable(err) => return self.delegate(),
                Err(err) => return Err(err),
            }
        }
    }

    /// Returns `true` for basis and floating-point failures a new basis can cure.
    const fn is_recoverable(err: Error) -> bool {
        matches!(
            err,
            Error::NumericalFailure { .. } | Error::SingularBasis { .. }
        )
    }

    /// Solves the restricted model once and prices the columns outside it.
    fn round(&mut self) -> Result<Step, Error> {
        if self.rounds >= MAX_ROUNDS {
            return Ok(Step::Delegate);
        }
        self.rounds += 1;
        let restricted = match self.restrict()? {
            Restriction::Ready(restricted) => restricted,
            Restriction::Overflow => return Ok(Step::Delegate),
            Restriction::Stopped(stop) => return self.stop(stop),
        };
        let mut sub_core = self.start_core(&restricted)?;
        let outcome = dual::solve_dual(&restricted, &mut sub_core, self.control)?;
        if matches!(outcome, PhaseOutcome::NumericalLimit) {
            return Ok(Step::Delegate);
        }
        self.warm = Some(WarmBasis::capture(
            &sub_core,
            &self.columns,
            self.active.len(),
            &mut self.resting,
        )?);
        match outcome {
            PhaseOutcome::Optimal => {
                self.load_duals(&sub_core)?;
                if let Some(stop) = self.price(Objective::Cost)? {
                    return self.stop(stop);
                }
                if self.priced.is_empty() {
                    return self.finalize_or_polish().map(Step::Finish);
                }
                self.purge()?;
                self.add_vars();
                Ok(Step::Continue)
            }
            PhaseOutcome::PrimalInfeasible { farkas } => {
                self.load_farkas(&farkas)?;
                if let Some(stop) = self.price(Objective::Farkas)? {
                    return self.stop(stop);
                }
                if !self.priced.is_empty() {
                    self.add_vars();
                    return Ok(Step::Continue);
                }
                if !self.is_farkas_proof()? {
                    return Ok(Step::Delegate);
                }
                let _ = self.lift_basis()?;
                Ok(Step::Finish(PhaseOutcome::PrimalInfeasible { farkas }))
            }
            PhaseOutcome::DualInfeasible { ray } => {
                let ray = self.lift_ray(&ray)?;
                let _ = self.lift_basis()?;
                Ok(Step::Finish(PhaseOutcome::DualInfeasible { ray }))
            }
            PhaseOutcome::Stopped(stop) => self.stop(stop),
            PhaseOutcome::NumericalLimit => Ok(Step::Delegate),
        }
    }

    /// Builds the restricted core on the previous basis, or on the logical one when there
    /// is none or it no longer factorizes.
    fn start_core(&mut self, restricted: &Model) -> Result<SimplexCore, Error> {
        let policy = *self.core.policy();
        let mut sub_core = SimplexCore::new(restricted, policy)?;
        let Some(warm) = &self.warm else {
            return Ok(sub_core);
        };
        let partition = warm.partition(&self.resting, &self.columns, sub_core.state().bounds())?;
        match WarmBasis::install(partition, restricted, &mut sub_core, self.control) {
            Ok(()) => Ok(sub_core),
            Err(err) if Self::is_recoverable(err) => SimplexCore::new(restricted, policy),
            Err(err) => Err(err),
        }
    }

    /// Ends the solve on a cooperative limit, keeping the progress made so far in `core`.
    fn stop(&mut self, stop: StopKind) -> Result<Step, Error> {
        let _ = self.lift_basis()?;
        Ok(Step::Finish(PhaseOutcome::Stopped(stop)))
    }

    /// Finishes with the full dual simplex from the latest basis.
    fn delegate(mut self) -> Result<PhaseOutcome, Error> {
        let _ = self.lift_basis()?;
        dual::solve_dual(self.model, self.core, self.control)
    }

    /// Claims optimality for the lifted basis if it holds in the full model, and otherwise
    /// lets the full dual simplex repair it.
    fn finalize_or_polish(&mut self) -> Result<PhaseOutcome, Error> {
        if self.lift_basis()? && self.is_primal_feasible()? && self.is_dual_feasible()? {
            return Ok(PhaseOutcome::Optimal);
        }
        dual::solve_dual(self.model, self.core, self.control)
    }

    /// Loads the latest basis into the full core with consistent primals and duals.
    ///
    /// Returns `false` when there is no such basis, leaving `core` untouched, or when it
    /// does not factorize, leaving `core` on the logical basis.
    fn lift_basis(&mut self) -> Result<bool, Error> {
        let Some(warm) = &self.warm else {
            return Ok(false);
        };
        let identity: IndexVec<Var, Var> = self.model.bounds().keys().collect();
        let partition = warm.partition(&self.resting, &identity, self.core.state().bounds())?;
        let lifted = WarmBasis::install(partition, self.model, self.core, self.control)
            .and_then(|()| self.refresh_core());
        match lifted {
            Ok(()) => Ok(true),
            Err(err) if Self::is_recoverable(err) => {
                self.core.reset_to_logical(self.model, self.control)?;
                self.refresh_core()?;
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    fn refresh_core(&mut self) -> Result<(), Error> {
        self.core.recompute_duals(self.model, self.control)?;
        self.core.recompute_primal_basic(self.model, self.control)
    }

    /// Extends a ray of the restricted model by zeros on the pinned columns.
    fn lift_ray(&self, restricted: &IndexVec<Var, f64>) -> Result<IndexVec<Var, f64>, Error> {
        let mut ray = IndexVec::with_capacity(self.model.var_count());
        ray.fill(self.model.var_count(), 0.0);
        for (sub_var, &value) in restricted.iter() {
            let var = Self::entry(&self.columns, sub_var)?;
            *ray.get_mut(var).ok_or(Error::DimensionMismatch)? = value;
        }
        Ok(ray)
    }

    /// Checks `A x = s` and every working bound at the lifted primal point.
    fn is_primal_feasible(&self) -> Result<bool, Error> {
        let residual = self.core.max_primal_residual(self.model);
        if !residual.is_finite() || residual > self.core.trigger().drift_limit().get() {
            return Ok(false);
        }
        let state = self.core.state();
        let primal_tol = self.core.policy().primal_tol().get();
        for (col, &val) in state.primal().iter() {
            if !val.is_finite() {
                return Ok(false);
            }
            let (lower, upper) = state.scaled_col_bounds(col, self.core.scaling())?;
            let below = lower.is_some_and(|lo| lo - val > primal_tol + BOUND_ROUNDOFF * lo.abs());
            let above = upper.is_some_and(|hi| val - hi > primal_tol + BOUND_ROUNDOFF * hi.abs());
            if below || above {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Checks every nonbasic reduced cost against its own tolerance.
    fn is_dual_feasible(&self) -> Result<bool, Error> {
        let state = self.core.state();
        for (col, &status) in state.partition().col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let rc = Self::entry(state.reduced_costs(), col)?;
            let tol = self.dual_tol(state.col_cost(col)?);
            if !rc.is_finite() || status.dual_violation(rc, tol) > 0.0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns the dual tolerance of a column, relative to its own cost only.
    fn dual_tol(&self, cost: f64) -> f64 {
        self.core.policy().dual_tol().get() * (1.0 + cost.abs())
    }

    /// Accrues `ops` scan operations, charging them and polling for a stop once enough
    /// have gathered.
    fn tick(&mut self, ops: usize) -> Option<StopKind> {
        self.pending_ops = self.pending_ops.saturating_add(ops);
        if self.pending_ops < POLL_OPS {
            return None;
        }
        self.flush_ops()
    }

    /// Charges all accrued scan operations and polls for a stop.
    fn flush_ops(&mut self) -> Option<StopKind> {
        let ops = Ops::new(usize_to_u64(std::mem::take(&mut self.pending_ops)));
        let _ = self.control.record(CounterFamily::Scan, ops);
        self.control.stop_reason()
    }

    fn entry<K: Key, V: Copy>(table: &IndexVec<K, V>, key: K) -> Result<V, Error> {
        table.get(key).copied().ok_or(Error::DimensionMismatch)
    }
}

#[cfg(test)]
mod tests;
