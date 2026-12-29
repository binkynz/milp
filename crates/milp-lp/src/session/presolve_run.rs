//! Presolve-then-solve orchestration via [`PresolveRunner`] with strict certification against the
//! original unpresolved [`Model`] and warm/cold fallback on recoverable failures.
//!
//! Structural and invariant errors are always propagated; only certificate rejections, exact
//! overflow, and recoverable numerical failures fall back to solving the original model.

use milp_core::clock::{BudgetCap, RunControl, StopKind, Work};
use milp_core::exec::Execution;

use super::{LpOutcome, Session};
use crate::basis::BasisSnapshot;
use crate::cert::{
    DualFarkasCertificate, FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate,
};
use crate::error::Error;
use crate::lp::{Model, WorkingView};
use crate::policy::Policy;
use crate::presolve::{
    Orientation, Postsolve, PresolveResult, PresolvedLp, RawFarkas, RawRay, RawSolution,
};

/// Whether warm uncrush fallback requires at least one structural variable in the reduced basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FallbackPolicy {
    /// Proceed with uncrush fallback even if the reduced basis is all-logical.
    Always,
    /// Skip uncrush fallback when no structural variable entered the reduced basis.
    RequireProgress,
}

/// Orchestrates presolve orientation selection, work-sliced reduction, reduced solving, exact
/// postsolve certification, and warm fallback against the original unpresolved [`Model`].
#[derive(Clone, Copy)]
pub(super) struct PresolveRunner<'a, 'e> {
    model: &'a Model,
    policy: &'a Policy,
    exec: &'e Execution,
}

impl<'a, 'e> PresolveRunner<'a, 'e> {
    #[must_use]
    pub(super) const fn new(model: &'a Model, policy: &'a Policy, exec: &'e Execution) -> Self {
        Self {
            model,
            policy,
            exec,
        }
    }

    /// Runs presolve, solves any reduced model, postsolves, and certifies against `self.model`.
    /// Returns `Ok(None)` whenever presolve or postsolve certification cannot produce a verified
    /// certificate so the caller falls back cleanly to solving the original model directly.
    pub(super) fn run(self, control: &mut RunControl<'_>) -> Result<Option<LpOutcome>, Error> {
        let chosen = match PresolveResult::select_orientation(self.model, self.policy, control) {
            Ok(o) => o,
            Err(Error::LimitReached(kind)) => {
                return Ok(Some(LpOutcome::stopped(kind, None, None)));
            }
            Err(err) => return Err(err),
        };
        if let Some(outcome) = self.run_orientation(chosen, control)? {
            return Ok(Some(outcome));
        }
        if chosen == Orientation::Dualized && control.check_stop().is_none() {
            return self.run_orientation(Orientation::Primal, control);
        }
        Ok(None)
    }

    fn run_presolve_sliced(
        self,
        orientation: Orientation,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PresolveResult>, Error> {
        let now = control.clock().now();
        let rem_budget = control.remaining_budget();
        let rem_stop = control.limits().stop_deadline().remaining(now);
        let frame_stop = control
            .clock()
            .stack()
            .current_stop_deadline()
            .map(|d| d.saturating_since(now));
        let rem_stop = match (rem_stop, frame_stop) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let parent_rem = match (rem_budget, rem_stop) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let slice_cap = parent_rem.map(|rem| {
            let frac = rem.get() / 7;
            let floor = if rem.get() >= 1_000_000 { 250_000 } else { 0 };
            BudgetCap::new(Work::new(frac.max(floor).min(rem.get())))
        });
        let res = match slice_cap {
            Some(cap) => control.with_budget_slice(cap, |sub_ctrl| {
                PresolveResult::run(self.model, orientation, sub_ctrl)
            }),
            None => PresolveResult::run(self.model, orientation, control),
        };
        let Some(presolve_res) = Self::opt_cert(res)? else {
            return Ok(None);
        };
        if let PresolveResult::Stopped(kind) = presolve_res {
            if let Some(parent_stop) = control.check_stop() {
                return Ok(Some(PresolveResult::Stopped(parent_stop)));
            }
            if matches!(kind, StopKind::WorkBudget | StopKind::WorkStop) {
                return Ok(None);
            }
            return Ok(Some(PresolveResult::Stopped(kind)));
        }
        Ok(Some(presolve_res))
    }

    fn run_orientation(
        self,
        orientation: Orientation,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let Some(presolve_res) = self.run_presolve_sliced(orientation, control)? else {
            return Ok(None);
        };
        let presolved = match presolve_res {
            PresolveResult::Stopped(kind) => return Ok(Some(LpOutcome::stopped(kind, None, None))),
            PresolveResult::Solved(raw) => return self.certify_raw_solution(raw),
            PresolveResult::Infeasible(raw) => return self.certify_raw_farkas(raw),
            PresolveResult::Unbounded(raw) => return self.certify_raw_ray(raw),
            PresolveResult::Reduced(lp) => *lp,
        };

        if presolved.orientation() == Orientation::Primal
            && presolved.model.row_count() >= self.model.row_count()
            && presolved.model.var_count() >= self.model.var_count()
        {
            return Ok(None);
        }

        self.solve_reduced_and_certify(presolved, control)
    }

    pub(super) fn warm_fallback_or_stop(
        self,
        post: &Postsolve,
        child_snap: &BasisSnapshot,
        fallback: FallbackPolicy,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        if let Some(kind) = control.check_stop() {
            return Ok(Some(LpOutcome::stopped(kind, None, None)));
        }
        let red_var_count = child_snap
            .col_status()
            .len()
            .saturating_sub(child_snap.row_count());
        if fallback == FallbackPolicy::RequireProgress
            && !Self::has_basis_progress(child_snap, red_var_count)
        {
            return Ok(None);
        }
        self.uncrush_warm_fallback(post, child_snap, control)
    }

    fn solve_reduced_and_certify(
        self,
        presolved: PresolvedLp,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let is_dualized = presolved.orientation() == Orientation::Dualized;
        let mut child = match Session::new_metered(presolved.model, *self.policy, control) {
            Ok(s) => s,
            Err(Error::LimitReached(kind)) => {
                return Ok(Some(LpOutcome::stopped(kind, None, None)));
            }
            Err(err) => return Err(err),
        };
        let post = &presolved.postsolve;
        let orig_view = WorkingView::from_model(self.model);

        let red_outcome = match child.solve_unpresolved(self.exec, control) {
            Ok(outcome) => outcome,
            Err(ref err)
                if matches!(err, Error::NumericalFailure { .. } | Error::SingularBasis) =>
            {
                if is_dualized {
                    return Ok(None);
                }
                let child_snap = child.basis_snapshot()?;
                return self.warm_fallback_or_stop(
                    post,
                    &child_snap,
                    FallbackPolicy::RequireProgress,
                    control,
                );
            }
            Err(ref err) if Self::is_recoverable_fallback(err) => return Ok(None),
            Err(err) => return Err(err),
        };

        match red_outcome {
            LpOutcome::Optimal(cert) => {
                if let Some(orig_cert) = Self::postsolve_and_verify_optimal(orig_view, post, &cert)?
                {
                    return Ok(Some(LpOutcome::Optimal(orig_cert)));
                }
                if is_dualized {
                    return Ok(None);
                }
                let child_snap = child.basis_snapshot()?;
                self.warm_fallback_or_stop(post, &child_snap, FallbackPolicy::Always, control)
            }
            LpOutcome::Infeasible(cert) => {
                if is_dualized {
                    // Dual infeasibility permits primal unboundedness or infeasibility; solve primal.
                    return Ok(None);
                }
                Ok(Self::postsolve_and_verify_farkas(orig_view, post, &cert)?
                    .map(LpOutcome::Infeasible))
            }
            LpOutcome::Unbounded(cert) => {
                if is_dualized {
                    return Ok(
                        Self::postsolve_and_verify_dual_unbounded(orig_view, post, &cert)?
                            .map(LpOutcome::Infeasible),
                    );
                }
                Ok(
                    Self::postsolve_and_verify_unbounded(orig_view, post, &cert)?
                        .map(LpOutcome::Unbounded),
                )
            }
            LpOutcome::DualInfeasible(cert) => {
                if is_dualized {
                    return Ok(None);
                }
                if let Some(orig_cert) =
                    Self::postsolve_and_verify_dual_farkas(orig_view, post, &cert)?
                {
                    return Ok(Some(LpOutcome::DualInfeasible(orig_cert)));
                }
                let child_snap = child.basis_snapshot()?;
                self.warm_fallback_or_stop(
                    post,
                    &child_snap,
                    FallbackPolicy::RequireProgress,
                    control,
                )
            }
            LpOutcome::Stopped {
                kind,
                dual_bound: _,
                primal,
            } => {
                let orig_primal = match post {
                    Postsolve::Primal(p) => match primal {
                        Some(hint) => Self::opt_cert(p.postsolve_f64_primal(&hint))?,
                        None => None,
                    },
                    Postsolve::Dualized(_) => None,
                };
                Ok(Some(LpOutcome::stopped(kind, None, orig_primal)))
            }
        }
    }

    fn uncrush_warm_fallback(
        self,
        post: &Postsolve,
        red_snap: &BasisSnapshot,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let orig_snap = post.basis_map().uncrush_basis(red_snap, self.model)?;
        let mut warm_session = match Session::new_metered(self.model.clone(), *self.policy, control)
        {
            Ok(s) => s,
            Err(Error::LimitReached(kind)) => {
                return Ok(Some(LpOutcome::stopped(kind, None, None)));
            }
            Err(err) => return Err(err),
        };
        if Self::opt_cert(warm_session.restore_basis(&orig_snap))?.is_none() {
            return Ok(None);
        }
        Self::opt_cert(warm_session.solve_unpresolved(self.exec, control))
    }

    fn certify_raw_solution(self, raw: RawSolution) -> Result<Option<LpOutcome>, Error> {
        Ok(Self::opt_cert(OptimalityCertificate::verify(
            self.model, raw.primal, raw.dual,
        ))?
        .map(LpOutcome::Optimal))
    }

    fn certify_raw_farkas(self, raw: RawFarkas) -> Result<Option<LpOutcome>, Error> {
        Ok(
            Self::opt_cert(FarkasCertificate::verify(self.model, raw.dual_ray))?
                .map(LpOutcome::Infeasible),
        )
    }

    fn certify_raw_ray(self, raw: RawRay) -> Result<Option<LpOutcome>, Error> {
        Ok(Self::opt_cert(UnboundedRayCertificate::verify(
            self.model,
            raw.base_point,
            raw.ray,
        ))?
        .map(LpOutcome::Unbounded))
    }

    fn is_recoverable_fallback(err: &Error) -> bool {
        matches!(
            err,
            Error::ExactOverflow
                | Error::InvalidCertificate(_)
                | Error::NumericalFailure { .. }
                | Error::SingularBasis
        )
    }

    fn opt_cert<T>(res: Result<T, Error>) -> Result<Option<T>, Error> {
        match res {
            Ok(val) => Ok(Some(val)),
            Err(ref err) if Self::is_recoverable_fallback(err) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn has_basis_progress(snap: &BasisSnapshot, var_count: usize) -> bool {
        snap.basic_cols()
            .iter()
            .any(|(_, &col)| col.index() < var_count)
    }

    fn postsolve_and_verify_optimal(
        orig_view: WorkingView<'_>,
        post: &Postsolve,
        cert: &OptimalityCertificate,
    ) -> Result<Option<OptimalityCertificate>, Error> {
        let Some((op, od)) =
            Self::opt_cert(post.postsolve_cert_primal_dual(cert.primal(), cert.dual()))?
        else {
            return Ok(None);
        };
        Self::opt_cert(OptimalityCertificate::verify_view(orig_view, op, od))
    }

    fn postsolve_and_verify_farkas(
        orig_view: WorkingView<'_>,
        post: &Postsolve,
        cert: &FarkasCertificate,
    ) -> Result<Option<FarkasCertificate>, Error> {
        let Some(orig_ray) = Self::opt_cert(post.postsolve_cert_farkas(cert.dual_ray()))?.flatten()
        else {
            return Ok(None);
        };
        Self::opt_cert(FarkasCertificate::verify_view(orig_view, orig_ray))
    }

    fn postsolve_and_verify_unbounded(
        orig_view: WorkingView<'_>,
        post: &Postsolve,
        cert: &UnboundedRayCertificate,
    ) -> Result<Option<UnboundedRayCertificate>, Error> {
        let Some((orig_base, orig_ray)) =
            Self::opt_cert(post.postsolve_cert_unbounded_ray(cert.base_point(), cert.ray()))?
                .flatten()
        else {
            return Ok(None);
        };
        Self::opt_cert(UnboundedRayCertificate::verify_view(
            orig_view, orig_base, orig_ray,
        ))
    }

    fn postsolve_and_verify_dual_farkas(
        orig_view: WorkingView<'_>,
        post: &Postsolve,
        cert: &DualFarkasCertificate,
    ) -> Result<Option<DualFarkasCertificate>, Error> {
        let Some(orig_ray) = Self::opt_cert(post.postsolve_cert_dual_farkas(cert.ray()))?.flatten()
        else {
            return Ok(None);
        };
        Self::opt_cert(DualFarkasCertificate::verify_view(orig_view, orig_ray))
    }

    fn postsolve_and_verify_dual_unbounded(
        orig_view: WorkingView<'_>,
        post: &Postsolve,
        cert: &UnboundedRayCertificate,
    ) -> Result<Option<FarkasCertificate>, Error> {
        let Some(orig_ray) =
            Self::opt_cert(post.postsolve_cert_unbounded_to_farkas(cert.base_point(), cert.ray()))?
                .flatten()
        else {
            return Ok(None);
        };
        Self::opt_cert(FarkasCertificate::verify_view(orig_view, orig_ray))
    }
}
