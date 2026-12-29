//! Rank-7 one-shot LP solver entrypoint [`solve`] with presolve-then-solve orchestration and
//! strict certification against the original unpresolved [`Model`].
//!
//! Runs directly over `Arc<SharedLpCore>`, [`WarmEngine`], [`SimplexWorkspace`], and
//! [`Driver::solve`] with zero throwaway `Session`, `BoundOverlay`, or `CutRows` allocations,
//! and caches the original model's [`SharedLpCore`] so warm uncrush fallback and cold fallback
//! never equilibrate `model` twice.

use std::sync::Arc;

use milp_core::clock::{BudgetCap, RunControl, StopKind, Work};
use milp_core::exec::Execution;

use crate::basis::BasisSnapshot;
use crate::cert::{
    DualFarkasCertificate, FarkasCertificate, LpOutcome, OptimalityCertificate,
    UnboundedRayCertificate,
};
use crate::engine::{ActiveRefs, Driver, FrozenProblem, SolveEnv, WarmEngine};
use crate::error::Error;
use crate::lp::{Model, SharedLpCore, WorkingView};
use crate::policy::{Policy, PresolveMode};
use crate::presolve::{
    Orientation, Postsolve, PresolveResult, PresolvedLp, RawFarkas, RawRay, RawSolution,
};
use crate::simplex::SimplexWorkspace;

/// Convenience one-shot LP solver running presolve when enabled by [`Policy::presolve`] and
/// falling back cleanly to solving the original model when postsolve certification fails.
/// # Errors
/// Returns [`Error`] on invalid model, overflow, or unrecoverable solver failure.
pub fn solve(
    model: &Model,
    policy: &Policy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let mut orig_core: Option<Arc<SharedLpCore>> = None;
    let mut ws = SimplexWorkspace::new();
    if matches!(policy.presolve(), PresolveMode::Standard)
        && let Some(outcome) =
            PresolveRunner::new(model, policy, exec).run(&mut orig_core, &mut ws, control)?
    {
        return Ok(outcome);
    }
    let core = match orig_core {
        Some(c) => c,
        None => match SharedLpCore::new_metered(model.clone(), policy, control) {
            Ok(c) => c,
            Err(Error::LimitReached(kind)) => return Ok(LpOutcome::stopped(kind, None, None)),
            Err(err) => return Err(err),
        },
    };
    let mut warm = WarmEngine::logical(WorkingView::from_model(core.model()), policy)?;
    let solved = Driver::solve(
        ActiveRefs::from_core(&core),
        || FrozenProblem::from_core(Arc::clone(&core)),
        &mut warm,
        &mut ws,
        SolveEnv { policy, exec },
        control,
    )?;
    Ok(solved.outcome)
}

/// Whether warm uncrush fallback requires at least one structural variable in the reduced basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FallbackPolicy {
    /// Proceed with uncrush fallback even if the reduced basis is all-logical.
    Always,
    /// Skip uncrush fallback when no structural variable entered the reduced basis.
    RequireProgress,
}

/// Orchestrates presolve orientation selection, work-sliced reduction, reduced solving, exact
/// postsolve certification, and warm fallback against the original unpresolved [`Model`].
#[derive(Clone, Copy)]
pub(crate) struct PresolveRunner<'a, 'e> {
    model: &'a Model,
    policy: &'a Policy,
    exec: &'e Execution,
}

impl<'a, 'e> PresolveRunner<'a, 'e> {
    #[must_use]
    pub(crate) const fn new(model: &'a Model, policy: &'a Policy, exec: &'e Execution) -> Self {
        Self {
            model,
            policy,
            exec,
        }
    }

    /// Runs presolve, solves any reduced model, postsolves, and certifies against `self.model`.
    /// Returns `Ok(None)` whenever presolve or postsolve certification cannot produce a verified
    /// certificate so the caller falls back cleanly to solving the original model directly.
    pub(crate) fn run(
        self,
        orig_core: &mut Option<Arc<SharedLpCore>>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let chosen = match PresolveResult::select_orientation(self.model, self.policy, control) {
            Ok(o) => o,
            Err(Error::LimitReached(kind)) => {
                return Ok(Some(LpOutcome::stopped(kind, None, None)));
            }
            Err(err) => return Err(err),
        };
        if let Some(outcome) = self.run_orientation(chosen, orig_core, ws, control)? {
            return Ok(Some(outcome));
        }
        if chosen == Orientation::Dualized && control.check_stop().is_none() {
            return self.run_orientation(Orientation::Primal, orig_core, ws, control);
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
        orig_core: &mut Option<Arc<SharedLpCore>>,
        ws: &mut SimplexWorkspace,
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

        self.solve_reduced_and_certify(presolved, orig_core, ws, control)
    }

    pub(crate) fn warm_fallback_or_stop(
        self,
        post: &Postsolve,
        child_snap: &BasisSnapshot,
        fallback: FallbackPolicy,
        state: &mut (&mut Option<Arc<SharedLpCore>>, &mut SimplexWorkspace),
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
        self.uncrush_warm_fallback(post, child_snap, state.0, state.1, control)
    }

    fn solve_reduced_and_certify(
        self,
        presolved: PresolvedLp,
        orig_core: &mut Option<Arc<SharedLpCore>>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let is_dualized = presolved.orientation() == Orientation::Dualized;
        let child_core = match SharedLpCore::new_metered(presolved.model, self.policy, control) {
            Ok(c) => c,
            Err(Error::LimitReached(kind)) => {
                return Ok(Some(LpOutcome::stopped(kind, None, None)));
            }
            Err(err) => return Err(err),
        };
        let mut child_warm =
            WarmEngine::logical(WorkingView::from_model(child_core.model()), self.policy)?;
        let post = &presolved.postsolve;
        let orig_view = WorkingView::from_model(self.model);

        let red_outcome = match Driver::solve(
            ActiveRefs::from_core(&child_core),
            || FrozenProblem::from_core(Arc::clone(&child_core)),
            &mut child_warm,
            ws,
            SolveEnv {
                policy: self.policy,
                exec: self.exec,
            },
            control,
        ) {
            Ok(solved) => solved.outcome,
            Err(ref err)
                if matches!(err, Error::NumericalFailure { .. } | Error::SingularBasis) =>
            {
                if is_dualized {
                    return Ok(None);
                }
                let child_snap = child_warm.basis_snapshot();
                return self.warm_fallback_or_stop(
                    post,
                    &child_snap,
                    FallbackPolicy::RequireProgress,
                    &mut (orig_core, ws),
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
                let child_snap = child_warm.basis_snapshot();
                self.warm_fallback_or_stop(
                    post,
                    &child_snap,
                    FallbackPolicy::Always,
                    &mut (orig_core, ws),
                    control,
                )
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
                let child_snap = child_warm.basis_snapshot();
                self.warm_fallback_or_stop(
                    post,
                    &child_snap,
                    FallbackPolicy::RequireProgress,
                    &mut (orig_core, ws),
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
        orig_core: &mut Option<Arc<SharedLpCore>>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<LpOutcome>, Error> {
        let orig_snap = post.basis_map().uncrush_basis(red_snap, self.model)?;
        let core = match orig_core.as_ref() {
            Some(c) => Arc::clone(c),
            None => match SharedLpCore::new_metered(self.model.clone(), self.policy, control) {
                Ok(c) => {
                    *orig_core = Some(Arc::clone(&c));
                    c
                }
                Err(Error::LimitReached(kind)) => {
                    return Ok(Some(LpOutcome::stopped(kind, None, None)));
                }
                Err(err) => return Err(err),
            },
        };
        let mut warm = WarmEngine::logical(WorkingView::from_model(core.model()), self.policy)?;
        if Self::opt_cert(warm.restore_basis(core.scaled(), &orig_snap))?.is_none() {
            return Ok(None);
        }
        Self::opt_cert(
            Driver::solve(
                ActiveRefs::from_core(&core),
                || FrozenProblem::from_core(Arc::clone(&core)),
                &mut warm,
                ws,
                SolveEnv {
                    policy: self.policy,
                    exec: self.exec,
                },
                control,
            )
            .map(|s| s.outcome),
        )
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

#[cfg(test)]
mod tests {
    use milp_core::clock::{Deadline, DetClock, FamilyWeights, RunControl, RunLimits, WorkMark};
    use milp_core::coord::WorkerId;
    use milp_core::domain::{Endpoint, Interval, ObjSense};
    use milp_core::exec::Execution;

    use super::{FallbackPolicy, PresolveRunner, solve};
    use crate::cert::{CertValue, LpOutcome};
    use crate::engine::{ActiveRefs, Driver, FrozenProblem, SolveEnv, WarmEngine};
    use crate::lp::{Model, SharedLpCore, WorkingView};
    use crate::policy::{Method, Policy, PresolveMode};
    use crate::presolve::{Orientation, PresolveResult};
    use crate::simplex::SimplexWorkspace;

    fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
        let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
        let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
        Interval::new(l, h).expect("valid interval")
    }

    fn run_control_unbounded(clock: &mut DetClock) -> RunControl<'_> {
        RunControl::new(clock, RunLimits::unbounded())
    }

    #[test]
    fn presolve_warm_fallback_respects_stop_and_basis_progress() {
        let mut b = Model::builder();
        let fx = b.add_var(iv(Some(2), Some(2)), 3).expect("fx");
        let x = b.add_var(iv(Some(0), Some(10)), 1).expect("x");
        let y = b.add_var(iv(Some(0), Some(10)), 2).expect("y");
        let _ = b
            .add_row_with_entries(iv(None, Some(12)), &[(fx, 1), (x, 1), (y, 1)])
            .expect("r0");
        let _ = b
            .add_row_with_entries(iv(Some(3), None), &[(x, 1), (y, 2)])
            .expect("r1");
        let model = b.build().expect("model");
        let policy = Policy::new();
        let exec = Execution::Inline;

        let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clk);
        let PresolveResult::Reduced(red) =
            PresolveResult::run(&model, Orientation::Primal, &mut ctrl).expect("presolve")
        else {
            panic!("expected reduced LP");
        };
        let child_core = SharedLpCore::new(red.model.clone(), &policy).expect("child core");
        let mut child_warm =
            WarmEngine::logical(WorkingView::from_model(child_core.model()), &policy)
                .expect("child warm");
        let logical_snap = child_warm.basis_snapshot();

        let runner = PresolveRunner::new(&model, &policy, &exec);
        let mut orig_core = None;
        let mut ws = SimplexWorkspace::new();

        // Stop deadline triggers Stopped immediately without building orig_core.
        let mut c_stop = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl_stop = RunControl::new(
            &mut c_stop,
            RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(0))),
        );
        assert!(matches!(
            runner
                .warm_fallback_or_stop(
                    &red.postsolve,
                    &logical_snap,
                    FallbackPolicy::RequireProgress,
                    &mut (&mut orig_core, &mut ws),
                    &mut ctrl_stop,
                )
                .expect("stopped fallback"),
            Some(LpOutcome::Stopped { .. })
        ));
        assert!(orig_core.is_none());

        // Logical basis has no basic structural columns: require_progress skips fallback.
        let mut c_skip = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl_skip = run_control_unbounded(&mut c_skip);
        assert!(
            runner
                .warm_fallback_or_stop(
                    &red.postsolve,
                    &logical_snap,
                    FallbackPolicy::RequireProgress,
                    &mut (&mut orig_core, &mut ws),
                    &mut ctrl_skip,
                )
                .expect("skip fallback")
                .is_none()
        );
        assert!(orig_core.is_none());

        // Without require_progress, even the logical basis proceeds and caches orig_core.
        let mut c_force = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl_force = run_control_unbounded(&mut c_force);
        assert!(matches!(
            runner
                .warm_fallback_or_stop(
                    &red.postsolve,
                    &logical_snap,
                    FallbackPolicy::Always,
                    &mut (&mut orig_core, &mut ws),
                    &mut ctrl_force,
                )
                .expect("forced fallback"),
            Some(LpOutcome::Optimal(_))
        ));
        let cached_ptr = std::sync::Arc::as_ptr(orig_core.as_ref().expect("orig_core cached"));

        // After solving child, its snapshot has basic structural progress and reuses orig_core.
        let mut c_solve = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl_solve = run_control_unbounded(&mut c_solve);
        let _ = Driver::solve(
            ActiveRefs::from_core(&child_core),
            || FrozenProblem::from_core(std::sync::Arc::clone(&child_core)),
            &mut child_warm,
            &mut ws,
            SolveEnv {
                policy: &policy,
                exec: &exec,
            },
            &mut ctrl_solve,
        )
        .expect("child solve");
        let solved_snap = child_warm.basis_snapshot();
        let mut c_warm = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl_warm = run_control_unbounded(&mut c_warm);
        assert!(matches!(
            runner
                .warm_fallback_or_stop(
                    &red.postsolve,
                    &solved_snap,
                    FallbackPolicy::RequireProgress,
                    &mut (&mut orig_core, &mut ws),
                    &mut ctrl_warm,
                )
                .expect("progressed fallback"),
            Some(LpOutcome::Optimal(_))
        ));
        assert_eq!(
            std::sync::Arc::as_ptr(orig_core.as_ref().expect("orig_core reused")),
            cached_ptr
        );
    }

    #[test]
    fn auto_dualize_selects_and_certifies_tall_optimal_and_infeasible_lps() {
        let mut b_opt = Model::builder().with_sense(ObjSense::Minimize);
        let x0 = b_opt.add_var(iv(Some(0), None), 3).expect("x0");
        let x1 = b_opt.add_var(iv(Some(0), None), 2).expect("x1");
        for k in 0..12_i64 {
            let _ = b_opt
                .add_row_with_entries(iv(Some(k + 1), None), &[(x0, 1), (x1, 1)])
                .expect("r");
        }
        let m_opt = b_opt.build().expect("m_opt");
        let p_simp = Policy::new().with_presolve(PresolveMode::Standard);
        let mut oc = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut oct = run_control_unbounded(&mut oc);
        assert_eq!(
            PresolveResult::select_orientation(&m_opt, &p_simp, &mut oct).unwrap(),
            Orientation::Dualized
        );

        let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ct1 = run_control_unbounded(&mut c1);
        let out_opt = solve(&m_opt, &p_simp, &Execution::Inline, &mut ct1).expect("opt");
        let LpOutcome::Optimal(cert) = out_opt else {
            panic!("expected optimal, got {out_opt:?}");
        };
        cert.verify_against(&m_opt).expect("cert verify");
        assert_eq!(cert.objective(), &CertValue::from_i64(24));

        let mut b_inf = Model::builder().with_sense(ObjSense::Minimize);
        let y0 = b_inf.add_var(iv(Some(0), None), 1).expect("y0");
        let y1 = b_inf.add_var(iv(Some(0), None), 1).expect("y1");
        let _ = b_inf
            .add_row_with_entries(iv(Some(10), None), &[(y0, 1), (y1, 1)])
            .expect("r0");
        let _ = b_inf
            .add_row_with_entries(iv(None, Some(2)), &[(y0, 1), (y1, 1)])
            .expect("r1");
        for k in 0..10_i64 {
            let _ = b_inf
                .add_row_with_entries(iv(Some(0), None), &[(y0, 1), (y1, k + 1)])
                .expect("rk");
        }
        let m_inf = b_inf.build().expect("m_inf");
        let mut ic = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ict = run_control_unbounded(&mut ic);
        assert_eq!(
            PresolveResult::select_orientation(&m_inf, &p_simp, &mut ict).unwrap(),
            Orientation::Dualized
        );
        let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ct2 = run_control_unbounded(&mut c2);
        let out_inf = solve(&m_inf, &p_simp, &Execution::Inline, &mut ct2).expect("inf");
        let LpOutcome::Infeasible(farkas) = out_inf else {
            panic!("expected infeasible, got {out_inf:?}");
        };
        farkas.verify_against(&m_inf).expect("farkas verify");

        let mut b_bar = Model::builder().with_sense(ObjSense::Minimize);
        let mut cols = Vec::new();
        for _ in 0..5 {
            cols.push(b_bar.add_var(iv(Some(0), None), 1).expect("col"));
        }
        let hub = *cols.first().expect("hub");
        for &c in cols.iter().skip(1) {
            let _ = b_bar
                .add_row_with_entries(iv(Some(1), None), &[(hub, 1), (c, 1)])
                .expect("r");
        }
        let m_bar = b_bar.build().expect("m_bar");
        let p_bar = Policy::new()
            .with_method(Method::Barrier)
            .with_presolve(PresolveMode::Standard);
        let mut bc = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut bct = run_control_unbounded(&mut bc);
        assert_eq!(
            PresolveResult::select_orientation(&m_bar, &p_bar, &mut bct).unwrap(),
            Orientation::Dualized
        );
        assert_eq!(
            PresolveResult::select_orientation(&m_bar, &p_simp, &mut bct).unwrap(),
            Orientation::Primal
        );
    }
}
