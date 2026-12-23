//! LP solve options, certificates (`FarkasProof`, `LpRay`), and result bundle (`LpSolution`).

use milp_core::clock;
use milp_exact::number;
use milp_simplex::policy as simplex_policy;

/// Exact Farkas proof certifying LP primal infeasibility with strictly positive margin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(crate::Row, number::Rational)>,
    margin: number::Rational,
}

impl FarkasProof {
    /// Constructs a [`FarkasProof`] from unscaled multipliers and contradiction margin.
    #[must_use]
    pub const fn new(
        multipliers: Vec<(crate::Row, number::Rational)>,
        margin: number::Rational,
    ) -> Self {
        Self {
            multipliers,
            margin,
        }
    }

    /// Returns non-zero `(Row, multiplier)` dual weights in ascending row order, positive on a
    /// declared lower side and negative on a declared upper side.
    #[must_use]
    pub fn multipliers(&self) -> &[(crate::Row, number::Rational)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin.
    #[must_use]
    pub const fn margin(&self) -> &number::Rational {
        &self.margin
    }
}

/// Exact integer recession ray proving LP unboundedness in original variable coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpRay {
    entries: Vec<(crate::Var, i128)>,
}

impl LpRay {
    /// Constructs an [`LpRay`] from sorted non-zero `(Var, direction)` entries.
    #[must_use]
    pub const fn new(entries: Vec<(crate::Var, i128)>) -> Self {
        Self { entries }
    }

    /// Non-zero `(Var, direction)` components sorted in ascending variable order.
    #[must_use]
    pub fn entries(&self) -> &[(crate::Var, i128)] {
        &self.entries
    }

    /// Returns the step direction along `var` (`0` if stationary).
    #[must_use]
    pub fn step(&self, var: crate::Var) -> i128 {
        self.entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|idx| self.entries.get(idx).map(|(_, s)| *s))
            .unwrap_or(0)
    }
}

/// Matrix scaling policy for [`LpOptions`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpScaling {
    /// Adaptive power-of-two Ruiz equilibration over `BoxRow` scaling (default).
    #[default]
    Equilibrated,
    /// Disable Ruiz equilibration, using minimal power-of-two `BoxRow` scaling only.
    None,
}

impl LpScaling {
    /// Maps this scaling selector to [`simplex_policy::Scaling`].
    #[must_use]
    pub const fn to_simplex(self) -> simplex_policy::Scaling {
        match self {
            Self::Equilibrated => simplex_policy::Scaling::Equilibrated,
            Self::None => simplex_policy::Scaling::BoxRow,
        }
    }
}

/// Exact `i128` LP presolve policy during [`crate::ExactLpRelaxation::solve`] calls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpPresolve {
    /// Solve directly on the active simplex session, preserving dual multipliers, reduced costs,
    /// and basis statuses.
    #[default]
    Off,
    /// Run exact `i128` LP presolve on clean solves, with exact postsolve verification and
    /// direct unpresolved fallback.
    Auto,
    /// Attempt exact `i128` LP presolve even when reductions are small, still failing closed to
    /// direct solve if postsolve verification does not pass.
    Force,
}

/// Simplex algorithm family selector for [`LpOptions`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpMethod {
    /// Automatic feasibility- and cost-model-aware switching between Dual, Primal, and Sifting.
    Auto,
    /// Dual simplex engine (default).
    #[default]
    Dual,
    /// Primal simplex engine.
    Primal,
    /// Column sifting engine.
    Sifting,
}

impl LpMethod {
    /// Maps this method selector to [`simplex_policy::Method`].
    #[must_use]
    pub const fn to_simplex(self) -> simplex_policy::Method {
        match self {
            Self::Auto => simplex_policy::Method::Auto,
            Self::Dual => simplex_policy::Method::Dual,
            Self::Primal => simplex_policy::Method::Primal,
            Self::Sifting => simplex_policy::Method::Sifting,
        }
    }
}

/// Whether an optimal [`LpSolution`] reports dual multipliers and reduced costs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpDuals {
    /// Report exact dual multipliers and reduced costs whenever the direct solve proves them
    /// (default).
    #[default]
    Report,
    /// Still verify dual feasibility exactly, but leave both vectors empty, saving their reduction
    /// to lowest terms.
    Skip,
}

/// Deterministic controls passed to [`crate::ExactLpRelaxation::solve`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct LpOptions {
    /// Optional simplex pivot cap per solve call.
    pub pivot_limit: Option<u32>,
    /// Optional deterministic work-unit cap per solve call (`1` work unit = `1,024` sub-ticks).
    pub work_limit: Option<u64>,
    /// Optional exact original-space objective cutoff bound.
    pub cutoff: Option<number::Rational>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<clock::CancelToken>,
    /// Exact `i128` LP presolve mode.
    pub presolve: LpPresolve,
    /// Simplex algorithm family selector.
    pub method: LpMethod,
    /// Simplex matrix scaling selector.
    pub scaling: LpScaling,
    /// Perturbation seed override (`0` keeps default seed).
    pub seed: u64,
    /// Whether to report dual multipliers and reduced costs.
    pub duals: LpDuals,
}

impl LpOptions {
    /// Creates default exact LP solve options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the simplex pivot cap.
    #[must_use]
    pub const fn with_pivot_limit(mut self, pivots: u32) -> Self {
        self.pivot_limit = Some(pivots);
        self
    }

    /// Sets the deterministic work-unit cap (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn with_work_limit(mut self, work_units: u64) -> Self {
        self.work_limit = Some(work_units);
        self
    }

    /// Sets an objective cutoff bound in original objective units and sense.
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: number::Rational) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// Attaches a cooperative [`clock::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, token: clock::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Configures exact `i128` LP presolve mode.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: LpPresolve) -> Self {
        self.presolve = presolve;
        self
    }

    /// Selects the simplex algorithm family.
    #[must_use]
    pub const fn with_method(mut self, method: LpMethod) -> Self {
        self.method = method;
        self
    }

    /// Selects the simplex matrix scaling mode.
    #[must_use]
    pub const fn with_scaling(mut self, scaling: LpScaling) -> Self {
        self.scaling = scaling;
        self
    }

    /// Selects whether to report dual multipliers and reduced costs.
    #[must_use]
    pub const fn with_duals(mut self, duals: LpDuals) -> Self {
        self.duals = duals;
        self
    }

    /// Sets the deterministic perturbation seed override.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Exact result bundle produced by [`crate::ExactLpRelaxation::solve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpSolution {
    status: crate::Status,
    stop_reason: Option<crate::StopReason>,
    objective: Option<number::Rational>,
    safe_dual_bound: Option<number::Rational>,
    primals: Vec<number::Rational>,
    duals: Vec<number::Rational>,
    reduced_costs: Vec<number::Rational>,
    basis: Vec<crate::BasisStatus>,
    farkas: Option<FarkasProof>,
    ray: Option<LpRay>,
    pivots: u64,
    work_units: u64,
}

/// Optional payloads and counters bundled when constructing an [`LpSolution`].
#[derive(Default)]
pub(crate) struct LpSolutionParts {
    pub(crate) objective: Option<number::Rational>,
    pub(crate) safe_dual_bound: Option<number::Rational>,
    pub(crate) primals: Vec<number::Rational>,
    pub(crate) duals: Vec<number::Rational>,
    pub(crate) reduced_costs: Vec<number::Rational>,
    pub(crate) basis: Vec<crate::BasisStatus>,
    pub(crate) farkas: Option<FarkasProof>,
    pub(crate) ray: Option<LpRay>,
    pub(crate) pivots: u64,
    pub(crate) work_units: u64,
}

impl LpSolution {
    /// Constructs a full [`LpSolution`] bundle.
    #[must_use]
    pub(crate) fn new(
        status: crate::Status,
        stop_reason: Option<crate::StopReason>,
        parts: LpSolutionParts,
    ) -> Self {
        Self {
            status,
            stop_reason,
            objective: parts.objective,
            safe_dual_bound: parts.safe_dual_bound,
            primals: parts.primals,
            duals: parts.duals,
            reduced_costs: parts.reduced_costs,
            basis: parts.basis,
            farkas: parts.farkas,
            ray: parts.ray,
            pivots: parts.pivots,
            work_units: parts.work_units,
        }
    }

    /// Constructs a presolved optimal solution with exact primals and objective.
    #[must_use]
    pub fn optimal_primals_only(
        objective: number::Rational,
        primals: Vec<number::Rational>,
        pivots: u64,
        work_units: u64,
    ) -> Self {
        Self::new(
            crate::Status::Optimal,
            Some(crate::StopReason::Completed),
            LpSolutionParts {
                objective: Some(objective.clone()),
                safe_dual_bound: Some(objective),
                primals,
                pivots,
                work_units,
                ..Default::default()
            },
        )
    }

    /// Constructs an infeasible solution without an explicit Farkas vector.
    #[must_use]
    pub fn infeasible_without_farkas(pivots: u64, work_units: u64) -> Self {
        Self::new(
            crate::Status::Infeasible,
            Some(crate::StopReason::Completed),
            LpSolutionParts {
                pivots,
                work_units,
                ..Default::default()
            },
        )
    }

    /// Constructs an unsolved outcome with the given [`crate::StopReason`].
    #[must_use]
    pub fn unsolved_with_stop(
        stop_reason: crate::StopReason,
        safe_dual_bound: Option<number::Rational>,
        pivots: u64,
        work_units: u64,
    ) -> Self {
        Self::new(
            crate::Status::Unsolved,
            Some(stop_reason),
            LpSolutionParts {
                safe_dual_bound,
                pivots,
                work_units,
                ..Default::default()
            },
        )
    }

    /// Returns the terminal LP [`crate::Status`].
    #[must_use]
    pub const fn status(&self) -> crate::Status {
        self.status
    }

    /// Returns why the solve stopped if [`crate::Status::Unsolved`].
    #[must_use]
    pub const fn stop_reason(&self) -> Option<crate::StopReason> {
        self.stop_reason
    }

    /// Returns exact original-space objective value when [`crate::Status::Optimal`].
    #[must_use]
    pub const fn objective(&self) -> Option<&number::Rational> {
        self.objective.as_ref()
    }

    /// Returns exact original-space safe dual bound when available (`Optimal` or `Cutoff`).
    #[must_use]
    pub const fn safe_dual_bound(&self) -> Option<&number::Rational> {
        self.safe_dual_bound.as_ref()
    }

    /// Returns the exact primal rational value of `var` when solved to optimality.
    #[must_use]
    pub fn primal(&self, var: crate::Var) -> Option<&number::Rational> {
        self.primals.get(var.index())
    }

    /// Returns all exact primal values in canonical variable order (empty unless `Optimal`).
    #[must_use]
    pub fn primals(&self) -> &[number::Rational] {
        &self.primals
    }

    /// Returns the exact unscaled dual multiplier of `row` when solved to optimality.
    ///
    /// Non-zero only where the row is tight on the declared side it prices: the lower side when
    /// positive under minimization, the upper side when negative (reversed under maximization).
    #[must_use]
    pub fn dual(&self, row: crate::Row) -> Option<&number::Rational> {
        self.duals.get(row.index())
    }

    /// Returns all exact unscaled dual multipliers in row order.
    #[must_use]
    pub fn duals(&self) -> &[number::Rational] {
        &self.duals
    }

    /// Returns the exact unscaled reduced cost `c_j - sum_i a_ij * y_i` of `var` when solved to
    /// optimality.
    ///
    /// Signed like [`Self::dual`] against the bound `var` rests on. A degenerate
    /// [`crate::BasisStatus::Basic`] variable resting on a bound may carry a non-zero value.
    #[must_use]
    pub fn reduced_cost(&self, var: crate::Var) -> Option<&number::Rational> {
        self.reduced_costs.get(var.index())
    }

    /// Returns all exact unscaled reduced costs in variable order.
    #[must_use]
    pub fn reduced_costs(&self) -> &[number::Rational] {
        &self.reduced_costs
    }

    /// Returns the simplex [`crate::BasisStatus`] of `var` when solved to optimality.
    #[must_use]
    pub fn basis_status(&self, var: crate::Var) -> Option<crate::BasisStatus> {
        self.basis.get(var.index()).copied()
    }

    /// Returns all simplex basis statuses in variable order.
    #[must_use]
    pub fn basis(&self) -> &[crate::BasisStatus] {
        &self.basis
    }

    /// Returns the exact Farkas certificate when [`crate::Status::Infeasible`].
    #[must_use]
    pub const fn farkas(&self) -> Option<&FarkasProof> {
        self.farkas.as_ref()
    }

    /// Returns the exact improving recession ray when [`crate::Status::Unbounded`].
    #[must_use]
    pub const fn ray(&self) -> Option<&LpRay> {
        self.ray.as_ref()
    }

    /// Returns cumulative simplex pivots performed by the session.
    #[must_use]
    pub const fn pivots(&self) -> u64 {
        self.pivots
    }

    /// Returns cumulative deterministic work units expended by the session
    /// (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        self.work_units
    }

    pub(crate) const fn set_work_units(&mut self, work_units: u64) {
        self.work_units = work_units;
    }
}
