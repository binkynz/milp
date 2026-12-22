//! Thin incremental [`LpSolver`] adapter delegating to [`milp_lp::ExactLpRelaxation`].

use std::fmt;

use milp_core::{clock, scale};
use milp_exact::number;
use milp_lp::ExactLpRelaxation;

use crate::{exact, exec, lp, model};

/// Incremental warm-started exact LP solver backed by [`milp_lp::ExactLpSession`].
pub struct LpSolver {
    session: milp_lp::ExactLpSession,
    model_vars: usize,
    model_rows: usize,
}

impl fmt::Debug for LpSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LpSolver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .field("work_units", &self.work_units())
            .finish()
    }
}

impl LpSolver {
    pub(super) const fn from_session(
        session: milp_lp::ExactLpSession,
        model_vars: usize,
        model_rows: usize,
    ) -> Self {
        Self {
            session,
            model_vars,
            model_rows,
        }
    }

    /// Lowers a pre-scaled [`scale::ScaledSpec`] into an incremental [`LpSolver`].
    ///
    /// Coordinates remain **scaled** (callers must unscale primals, objectives, dual bounds, and
    /// recession rays via `spec.rescale`), integrality is relaxed to continuous bounds, and
    /// duplicate or out-of-range column indices and infeasible empty rows are rejected.
    pub fn from_scaled_spec(spec: &scale::ScaledSpec) -> Result<Self, lp::LpError> {
        super::build::build_from_scaled_spec(spec)
    }

    /// Lowers a pure single-level continuous [`model::BuiltModel`] into an incremental
    /// [`LpSolver`].
    pub fn from_built(built: &model::BuiltModel) -> Result<Self, lp::LpError> {
        super::build::build_from_built(built)
    }

    /// Maps a [`model::Var`] from the source [`model::BuiltModel`] into an [`lp::Var`] handle.
    #[must_use]
    pub fn var_for(&self, var: model::Var) -> Option<lp::Var> {
        (var.index() < self.model_vars)
            .then(|| u32::try_from(var.index()).ok().map(lp::Var::from_slot))
            .flatten()
    }

    /// Maps a [`model::Constraint`] from the source [`model::BuiltModel`] into an [`lp::Row`].
    #[must_use]
    pub fn row_for(&self, constraint: model::Constraint) -> Option<lp::Row> {
        (constraint.index() < self.model_rows)
            .then(|| {
                u32::try_from(constraint.index())
                    .ok()
                    .map(lp::Row::from_slot)
            })
            .flatten()
    }

    /// Returns the number of structural LP variables.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.session.num_vars()
    }

    /// Returns the number of user-declared and appended rows.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.session.num_rows()
    }

    /// Returns cumulative simplex pivots performed across solves.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.session.pivots()
    }

    /// Returns cumulative deterministic work units expended across solves
    /// (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        self.session.work_units()
    }

    /// Returns the active unscaled exact variable box of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: lp::Var) -> Option<model::Bounds<exact::Rational>> {
        let pair = self.session.bounds(var.to_lp())?;
        model::Bounds::new(
            pair.lower.map(exact::Rational::from_number),
            pair.upper.map(exact::Rational::from_number),
        )
        .ok()
    }

    /// Sets how the two engines racing on a cold solve run: side by side given two or more
    /// workers, otherwise in turn (default). Solutions, work and pivots are the same either way.
    pub fn set_execution(&mut self, execution: &exec::Execution) {
        self.session.set_execution(execution.to_core());
    }

    /// Solves the active LP from the current basis in exact arithmetic.
    pub fn solve(&mut self) -> Result<lp::LpSolution, lp::LpError> {
        self.solve_with(&lp::LpOptions::default())
    }

    /// Solves the active LP with optional pivot limit, deterministic work-unit limit,
    /// objective cutoff, scaling mode, method, presolve mode, and cancellation token.
    pub fn solve_with(&mut self, opts: &lp::LpOptions) -> Result<lp::LpSolution, lp::LpError> {
        let lp_opts = opts.to_lp();
        let mut work_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let sol = dispatch_solve(&mut self.session, &lp_opts, &mut work_clock)
            .map_err(lp::LpError::from_lp)?;
        Ok(lp::LpSolution::from_lp(sol))
    }

    /// Captures a reversible checkpoint for subsequent [`LpSolver::tighten`] calls.
    #[must_use]
    pub fn mark(&mut self) -> lp::Mark {
        dispatch_mark(&mut self.session)
    }

    /// Unwinds bound tightenings performed since `mark`, preserving warm basis state when possible.
    pub fn undo(&mut self, mark: lp::Mark) -> Result<(), lp::LpError> {
        dispatch_restore(&mut self.session, mark).map_err(lp::LpError::from_lp)
    }

    /// Tightens `side` bound of `var` to `value`, returning whether the box changed.
    pub fn tighten<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        side: lp::Side,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        let exact_val = exact::into_scalar_value(value).into_rational();
        dispatch_tighten(&mut self.session, var.to_lp(), side, exact_val.as_number())
            .map_err(lp::LpError::from_lp)
    }

    /// Tightens the lower bound `var >= value`.
    pub fn tighten_lower<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        self.tighten(var, lp::Side::Lower, value)
    }

    /// Tightens the upper bound `var <= value`.
    pub fn tighten_upper<T: exact::Scalar>(
        &mut self,
        var: lp::Var,
        value: T,
    ) -> Result<lp::Tightened, lp::LpError> {
        self.tighten(var, lp::Side::Upper, value)
    }

    /// Appends a validated linear row specification in place, preserving warm basis state.
    pub fn add_row(&mut self, row: lp::LpRowSpec) -> Result<lp::Row, lp::LpError> {
        let (terms, lower, upper) = row.into_parts()?;
        let mapped: Vec<(milp_lp::Var, number::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v.to_lp(), c.into_number()))
            .collect();
        self.session
            .add_rational_row(
                &mapped,
                lower.map(exact::Rational::into_number),
                upper.map(exact::Rational::into_number),
            )
            .map(lp::Row::from_lp)
            .map_err(lp::LpError::from_lp)
    }

    /// Appends `terms <= rhs` in place.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, None, Some(rhs))
    }

    /// Appends `terms >= rhs` in place.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs), None)
    }

    /// Appends `terms == rhs` in place.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Replaces the active objective in place while retaining the warm basis.
    pub fn replace_objective(
        &mut self,
        sense: model::Sense,
        expr: impl Into<lp::LpExpr>,
    ) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        let mapped: Vec<(milp_lp::Var, number::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v.to_lp(), c.into_number()))
            .collect();
        self.session
            .replace_objective(lp::sense_to_lp(sense), &mapped, constant.as_number())
            .map_err(lp::LpError::from_lp)
    }

    fn add_raw_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::LpError> {
        let mapped: Vec<(milp_lp::Var, number::Rational)> = terms
            .into_iter()
            .map(|(v, c)| {
                (
                    v.to_lp(),
                    exact::into_scalar_value(c).into_rational().into_number(),
                )
            })
            .collect();
        let lo = lower.map(|v| exact::into_scalar_value(v).into_rational().into_number());
        let hi = upper.map(|v| exact::into_scalar_value(v).into_rational().into_number());
        self.session
            .add_rational_row(&mapped, lo, hi)
            .map(lp::Row::from_lp)
            .map_err(lp::LpError::from_lp)
    }
}

fn dispatch_solve<L: ExactLpRelaxation>(
    engine: &mut L,
    opts: &milp_lp::LpOptions,
    work_clock: &mut clock::DetClock,
) -> Result<milp_lp::LpSolution, milp_lp::LpError> {
    engine.solve(opts, work_clock)
}

fn dispatch_tighten<L: ExactLpRelaxation>(
    engine: &mut L,
    var: milp_lp::Var,
    side: lp::Side,
    value: &number::Rational,
) -> Result<lp::Tightened, milp_lp::LpError> {
    engine.tighten_bound(var, side, value)
}

fn dispatch_mark<L: ExactLpRelaxation>(engine: &mut L) -> lp::Mark {
    engine.mark()
}

fn dispatch_restore<L: ExactLpRelaxation>(
    engine: &mut L,
    mark: lp::Mark,
) -> Result<(), milp_lp::LpError> {
    engine.restore(mark)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_exact::number;
    use milp_simplex::policy as simplex_policy;

    use crate::{exact, exec, lp, model};

    #[test]
    fn facade_dispatches_both_scaling_modes_and_preserves_exact_optimum() {
        for scaling in [lp::LpScaling::Equilibrated, lp::LpScaling::None] {
            let mut lm = lp::LpModel::new();
            let x = lm.real_var(0.0..=10.0).expect("x var");
            let y = lm.real_var(0.0..=10.0).expect("y var");
            lm.constrain((3 * x + 2 * y).le(12)).expect("row 1");
            lm.constrain((x + 3 * y).le(9)).expect("row 2");
            lm.maximize(4 * x + 5 * y).expect("obj");
            let mut solver = lm.build().expect("build");

            let opts = lp::LpOptions::new().with_scaling(scaling);
            assert_eq!(opts.scaling, scaling);
            let sol = solver.solve_with(&opts).expect("solve");
            assert_eq!(sol.status(), lp::Status::Optimal);
            assert_eq!(sol.objective(), Some(&exact::Rational::from(21)));
            assert_eq!(
                sol.primal(x),
                Some(&exact::Rational::new(18, 7).expect("18/7"))
            );
            assert_eq!(
                sol.primal(y),
                Some(&exact::Rational::new(15, 7).expect("15/7"))
            );
        }
    }

    #[test]
    fn facade_trail_mark_undo_and_replace_objective() {
        let mut lm = lp::LpModel::new();
        let x = lm.real_var(0.0..=10.0).expect("x");
        let y = lm.nonneg_var().expect("y");
        lm.constrain((x + y).le(6)).expect("row");
        lm.maximize(3 * x + 2 * y).expect("obj");
        let mut solver = lm.build().expect("build");

        let mk = solver.mark();
        assert_eq!(
            solver.tighten_upper(x, 2).expect("tighten"),
            lp::Tightened::Applied
        );
        let sol = solver.solve().expect("solve");
        assert_eq!(sol.objective(), Some(&exact::Rational::from(14)));

        solver.undo(mk).expect("undo");
        solver
            .replace_objective(model::Sense::Minimize, 2 * x + y)
            .expect("replace obj");
        let sol2 = solver.solve().expect("solve 2");
        assert_eq!(sol2.objective(), Some(&exact::Rational::from(0)));
    }

    #[test]
    fn lp_expr_zero_scale_clears_terms_and_duplicate_terms_sum() {
        let mut lm = lp::LpModel::new();
        let x = lm.real_var(0.0..=10.0).expect("x");
        let y = lm.real_var(0.0..=10.0).expect("y");
        let zero = 0_i64;
        let zeroed = zero * (3 * x + 2 * y);
        let (terms, constant) = zeroed.into_parts().expect("parts");
        assert!(terms.is_empty());
        assert!(constant.is_zero());

        // Duplicate variable terms in add_le and set_objective must sum, not overwrite.
        lm.add_le([(x, 1_i64), (x, 2_i64)], 6_i64).expect("dup row");
        lm.add_le([(y, 1_i64)], 4_i64).expect("y row");
        lm.set_objective(model::Sense::Maximize, [(x, 2_i64), (x, 3_i64)])
            .expect("dup obj");
        let mut solver = lm.build().expect("build");
        let sol = solver.solve().expect("solve");
        assert_eq!(sol.status(), lp::Status::Optimal);
        assert_eq!(sol.primal(x), Some(&exact::Rational::from(2)));
        assert_eq!(sol.objective(), Some(&exact::Rational::from(10)));

        // Crossed bounds rejected.
        let mut bad = lp::LpModel::new();
        assert!(bad.real_var(5.0..=1.0).is_err());
    }

    // Equality rows over a sliding window of columns, met by a planted point, under a policy that
    // has both engines of the race at work from the start.
    fn racing_solver() -> lp::LpSolver {
        let mut state = 12_345_u64;
        let mut draw = move |below: u32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32 % below
        };
        let int = |value: u32| number::Rational::from(i128::from(value));
        let point: Vec<u32> = (0..100).map(|_| draw(21)).collect();
        let rows: Vec<milp_lp::session::RationalRowSpec> = (0..60)
            .map(|row| {
                let picked: BTreeMap<u32, u32> = (0..12)
                    .map(|_| ((row * 100 / 60 + draw(40)) % 100, 1 + draw(9)))
                    .collect();
                let sum = picked
                    .iter()
                    .map(|(&at, &c)| c * point.get(at as usize).expect("planted"))
                    .sum();
                let terms = picked
                    .iter()
                    .map(|(&at, &c)| (milp_lp::Var::from_slot(at), int(c)));
                (terms.collect(), Some(int(sum)), Some(int(sum)))
            })
            .collect();
        let cost: Vec<_> = (0..100)
            .map(|at| (milp_lp::Var::from_slot(at), int(10 + draw(90))))
            .collect();
        let policy = simplex_policy::SimplexPolicy {
            race: simplex_policy::RacePolicy::Auto(simplex_policy::RaceBudget {
                solo_work: 4_000,
                solo_passes: 0,
                analysis_share: 1.0,
                steps: 1,
                ..simplex_policy::RaceBudget::default()
            }),
            ..simplex_policy::SimplexPolicy::default()
        };
        let session = milp_lp::ExactLpSession::from_rational(
            &vec![(Some(int(0)), Some(int(20))); 100],
            &rows,
            milp_lp::LpSense::Minimize,
            &cost,
            &int(0),
            policy,
        )
        .expect("session");
        lp::LpSolver::from_session(session, 100, 60)
    }

    #[test]
    fn a_race_runs_on_the_callers_execution_with_the_same_result() {
        let workers = |count| exec::WorkerCount::new(count).expect("workers");
        let solve = |execution: &exec::Execution| {
            let mut solver = racing_solver();
            solver.set_execution(execution);
            solver
                .solve_with(&lp::LpOptions::new().with_method(lp::LpMethod::Auto))
                .expect("solve")
        };
        let inline = solve(&exec::Execution::Inline);
        assert_eq!(inline.status(), lp::Status::Optimal);
        assert_eq!(solve(&exec::Execution::Dedicated(workers(2))), inline);

        let pool = exec::ThreadPool::new(workers(2)).expect("pool");
        let unused = pool.as_core().next_solve_id().get() + 1;
        let shared = exec::Execution::Pool {
            pool: pool.clone(),
            workers: workers(2),
        };
        assert_eq!(solve(&shared), inline);
        // Every epoch that advances both engines at once draws one id.
        assert!(pool.as_core().next_solve_id().get() > unused);
    }
}
