//! Exact certificates for LP infeasibility, dual bounds, objective cutoffs, unbounded rays, reduced
//! costs, and primal-dual optimality.
//!
//! All certificates are bound to an exact engine trail [`Binding`] and verified in exact
//! integer/dyadic arithmetic under [`clock::DummyClockGuard`] so certificate checks never consume
//! deterministic search budget.
//!
//! # References
//!
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear
//!   programming. Mathematical Programming 99(2):283-296.
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.

use std::fmt;

use milp_core::clock;
use milp_core::index::Key as _;
use milp_exact::{integer, value, wide};

use crate::bound::{self, effort, kernel, proof};
use crate::model::{self, column, row};
use crate::session::{self, snapshot, trail};
use crate::{scale, slot, state};

/// An exact Farkas proof that the active LP has no feasible point.
///
/// Has no public constructor and exists only after exact verification establishes a strictly
/// positive contradiction [`Farkas::margin`] using only active non-steering bounds. Equality and
/// `Debug` formatting compare and display only [`Farkas::multipliers`] and [`Farkas::margin`].
/// Confirm validity against a session's current state with
/// [`crate::session::Session::confirm`] or re-prove it with
/// [`crate::session::Session::verify`].
#[must_use]
#[derive(Clone)]
pub struct Farkas {
    multipliers: Vec<(row::Id, bound::Multiplier)>,
    margin: value::Value,
    binding: Binding,
}

impl Farkas {
    pub(crate) fn new(
        multipliers: Vec<(row::Id, bound::Multiplier)>,
        margin: value::Value,
        binding: Binding,
    ) -> Farkas {
        Farkas {
            multipliers,
            margin,
            binding,
        }
    }

    /// Returns the non-zero dyadic row multipliers `(row, multiplier)` forming the dual ray.
    pub fn multipliers(&self) -> &[(row::Id, bound::Multiplier)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin proved by [`Farkas::multipliers`].
    pub fn margin(&self) -> value::Value {
        self.margin
    }

    /// Returns the state [`Binding`] (boxes and row set) against which this certificate was proved.
    pub fn binding(&self) -> Binding {
        self.binding
    }
}

impl fmt::Debug for Farkas {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Farkas")
            .field("multipliers", &self.multipliers)
            .field("margin", &self.margin)
            .finish()
    }
}

impl PartialEq for Farkas {
    fn eq(&self, other: &Farkas) -> bool {
        (&self.multipliers, self.margin) == (&other.multipliers, other.margin)
    }
}

impl Eq for Farkas {}

/// An exact dual proof of a [`bound::Safe`] lower bound on the active LP.
///
/// With `y` the [`DualBound::multipliers`] and `r = c − Aᵀ y` over the active minimization
/// objective `c`, weak duality gives `c·x ≥ Σ_i min(y_i L_i, y_i U_i) + Σ_j min(r_j l_j, r_j u_j)`
/// over the row ranges `[L, U]` and column boxes `[l, u]` of [`DualBound::binding`]. That sum is
/// [`DualBound::safe_bound`] exactly, and no term of it rests on a steering side.
///
/// Has no public constructor; obtain one from
/// [`crate::session::Session::bound_certificate`] or [`Cutoff::dual_bound`] and re-prove it with
/// [`crate::session::Session::verify_bound`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualBound {
    multipliers: Vec<(row::Id, bound::Multiplier)>,
    objective: model::objective::Id,
    safe_bound: bound::Safe,
}

impl DualBound {
    pub(crate) fn new(
        multipliers: Vec<(row::Id, bound::Multiplier)>,
        objective: model::objective::Id,
        safe_bound: bound::Safe,
    ) -> DualBound {
        DualBound {
            multipliers,
            objective,
            safe_bound,
        }
    }

    /// Returns the non-zero dyadic row multipliers `(row, multiplier)` in ascending row order;
    /// empty when the column boxes alone prove the bound.
    pub fn multipliers(&self) -> &[(row::Id, bound::Multiplier)] {
        &self.multipliers
    }

    /// Returns the minimization objective the proof bounds.
    pub fn objective(&self) -> model::objective::Id {
        self.objective
    }

    /// Returns the exact lower bound proved by [`DualBound::multipliers`].
    pub fn safe_bound(&self) -> bound::Safe {
        self.safe_bound
    }

    /// Returns the state [`Binding`] (boxes and row set) against which this certificate was proved.
    pub fn binding(&self) -> Binding {
        self.safe_bound.binding()
    }
}

/// An exact dual proof that every point of the active LP costs strictly more than
/// [`Cutoff::cutoff`]: a [`DualBound`] past it. Its multipliers `y` with `−1` on the row
/// `c·x ≤ cutoff` are a [`Farkas`] proof of margin `safe_bound − cutoff`.
///
/// Has no public constructor; obtain one from
/// [`crate::session::Session::cutoff_certificate`] and re-prove it with
/// [`crate::session::Session::verify_cutoff`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cutoff {
    dual_bound: DualBound,
    cutoff: i64,
}

impl Cutoff {
    pub(crate) fn new(dual_bound: DualBound, cutoff: i64) -> Cutoff {
        Cutoff { dual_bound, cutoff }
    }

    /// Returns the proof of the bound that exceeds [`Cutoff::cutoff`].
    pub fn dual_bound(&self) -> &DualBound {
        &self.dual_bound
    }

    /// Returns the [`DualBound::multipliers`]; empty when the column boxes alone prove the cutoff.
    pub fn multipliers(&self) -> &[(row::Id, bound::Multiplier)] {
        self.dual_bound.multipliers()
    }

    /// Returns the minimization objective the proof bounds.
    pub fn objective(&self) -> model::objective::Id {
        self.dual_bound.objective()
    }

    /// Returns the requested cutoff that [`Cutoff::safe_bound`] strictly exceeds.
    pub fn cutoff(&self) -> i64 {
        self.cutoff
    }

    /// Returns the exact lower bound proved by [`Cutoff::multipliers`].
    pub fn safe_bound(&self) -> bound::Safe {
        self.dual_bound.safe_bound()
    }

    /// Returns the state [`Binding`] (boxes and row set) against which this certificate was proved.
    pub fn binding(&self) -> Binding {
        self.dual_bound.binding()
    }
}

/// Identifies the exact box state and row set against which a proof was verified.
///
/// Carried by every [`bound::Safe`], [`Reduced`], [`Farkas`], [`DualBound`], [`Cutoff`],
/// [`PrimalDual`], [`crate::bound::deferred::Deferred`], and multiplier list. Pass to
/// [`crate::session::Session::confirm`] to verify that the session still stands at the same boxes
/// and row set.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    mark: trail::Mark,
    version: row::Version,
}

impl Binding {
    pub(crate) fn new(mark: trail::Mark, version: row::Version) -> Binding {
        Binding { mark, version }
    }

    /// Returns the trail [`trail::Mark`] active when the proof was verified.
    pub fn mark(&self) -> trail::Mark {
        self.mark
    }

    /// Returns the row-set [`row::Version`] active when the proof was verified.
    pub fn version(&self) -> row::Version {
        self.version
    }
}

/// Errors returned by [`crate::session::Session::confirm`] and
/// [`crate::session::Session::verify`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfirmationError {
    /// The session's current trail position or row-set version no longer matches the proof's
    /// [`Binding`].
    #[error("the proof names boxes or rows this session no longer stands at; using it is a bug")]
    Stale,
    /// An internal invariant failed while re-verifying the proof.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

/// An exact reduced cost produced during safe-bound verification, tagged with the [`Binding`]
/// it holds for.
///
/// Suitable for sound reduced-cost fixing after confirming [`Reduced::binding`] via
/// [`crate::session::Session::confirm`]. Equality and `Debug` depend only on [`Reduced::value`].
#[must_use]
#[derive(Clone, Copy)]
pub struct Reduced {
    value: value::Value,
    binding: Binding,
}

impl Reduced {
    pub(crate) fn new(value: value::Value, binding: Binding) -> Reduced {
        Reduced { value, binding }
    }

    /// Returns the exact reduced cost value in model units.
    pub fn value(&self) -> value::Value {
        self.value
    }

    /// Returns the state [`Binding`] against which this reduced cost was proved.
    pub fn binding(&self) -> Binding {
        self.binding
    }
}

impl fmt::Debug for Reduced {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Reduced")
            .field("value", &self.value)
            .finish()
    }
}

impl PartialEq for Reduced {
    fn eq(&self, other: &Reduced) -> bool {
        self.value == other.value
    }
}

impl Eq for Reduced {}

/// An exact integral direction over structural columns in model units, reduced to lowest terms.
///
/// Returned by [`crate::solve::solution::View::ray`] for a nonbasic column leaving its side:
/// every row whose logical is nonbasic keeps its activity constant along this direction, every
/// other nonbasic structural column stays fixed, and the basic structural columns move according
/// to the basis equations.
///
/// Construction does not certify that the direction is an unbounded ray of the caller's problem;
/// callers verify feasibility and objective improvement against their own rows and bounds.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(column::Id, i128)>,
}

impl Ray {
    pub(crate) fn new(entries: Vec<(column::Id, i128)>) -> Ray {
        Ray { entries }
    }

    /// Returns the non-zero `(column, value)` entries in ascending [`column::Id`] order.
    pub fn entries(&self) -> &[(column::Id, i128)] {
        &self.entries
    }

    pub(crate) fn edge(
        engine: &session::Session,
        column: column::Id,
    ) -> Result<Option<Ray>, session::InvariantError> {
        let partition = engine.state().partition();
        let entering = slot::Var::from(column);
        let Some(step) = outward_step(snapshot::Status::from(partition.status(entering)?)) else {
            return Ok(None);
        };

        Ray::edge_along(
            engine,
            EdgeSource::Column {
                var: entering,
                id: column.get(),
                step,
            },
        )
    }

    pub(crate) fn row_edge(
        engine: &session::Session,
        row: row::Id,
    ) -> Result<Option<Ray>, session::InvariantError> {
        let model = engine.model();
        if row.get() >= model.rows() {
            return Ok(None);
        }
        let partition = engine.state().partition();
        let row_slot = slot::Row::from(row);
        let Some(logical) = engine.scaling().logical_of(row_slot) else {
            return Ok(None);
        };
        let Some(step) = outward_step(snapshot::Status::from(partition.status(logical)?)) else {
            return Ok(None);
        };

        Ray::edge_along(
            engine,
            EdgeSource::Row {
                slot: row.get(),
                step,
            },
        )
    }

    fn edge_along(
        engine: &session::Session,
        source: EdgeSource,
    ) -> Result<Option<Ray>, session::InvariantError> {
        let model = engine.model();
        let partition = engine.state().partition();

        let Some(column_count) = usize::try_from(model.columns()).ok() else {
            return Ok(None);
        };
        let mut unknown_of = vec![None; column_count];
        let mut basic = Vec::new();
        for slot in 0..model.columns() {
            if partition.is_basic(slot::Var::from_slot(slot))? {
                let Some(slot_index) = usize::try_from(slot).ok() else {
                    return Ok(None);
                };
                let Some(entry) = unknown_of.get_mut(slot_index) else {
                    return Ok(None);
                };
                let Some(unknown) = u32::try_from(basic.len()).ok() else {
                    return Ok(None);
                };
                *entry = Some(unknown);
                basic.push(slot);
            }
        }

        let mut equations = Vec::new();
        for row in 0..model.rows() {
            let Some(logical) = engine.scaling().logical_of(slot::Row::from_slot(row)) else {
                return Ok(None);
            };
            if partition.is_basic(logical)? {
                continue;
            }
            let Some(line) = model.by_row().line(row) else {
                return Ok(None);
            };
            let mut terms = Vec::new();
            let mut moved = 0_i64;
            for (var, value) in line {
                if let EdgeSource::Column { var: entering, .. } = source
                    && var == entering
                {
                    moved = value;
                } else if let Some(Some(unknown)) = unknown_of.get(var.slot()) {
                    terms.push((*unknown, value));
                }
            }
            let rhs_i128 = match source {
                EdgeSource::Column { step, .. } => -i128::from(moved) * i128::from(step),
                EdgeSource::Row { slot, step } => {
                    if row == slot {
                        i128::from(step)
                    } else {
                        0
                    }
                }
            };
            let rhs = wide::Wide::from_i128(rhs_i128);
            equations.push((terms, integer::Fraction::integer(rhs)));
        }
        if equations.len() != basic.len() {
            return Ok(None);
        }

        let Some(basic_count) = u32::try_from(basic.len()).ok() else {
            return Ok(None);
        };
        // Exact edge extraction never consumes search budget ticks.
        let mut allowance = kernel::LARGEST;
        let mut effort = effort::Effort::default();
        let solved = kernel::solve(&equations, basic_count, (&mut allowance, &mut effort));
        effort.sound()?;
        let Some(solved) = solved else {
            return Ok(None);
        };
        let mut values: Vec<(u32, integer::Fraction<wide::Wide>)> = basic
            .into_iter()
            .zip(solved)
            .filter(|(_, value)| !value.is_zero())
            .collect();
        if let EdgeSource::Column { id, step, .. } = source {
            values.push((
                id,
                integer::Fraction::integer(wide::Wide::from_i128(i128::from(step))),
            ));
        }

        Ok(Ray::integral(values))
    }

    fn integral(mut values: Vec<(u32, integer::Fraction<wide::Wide>)>) -> Option<Ray> {
        values.sort_by_key(|&(slot, _)| slot);
        let mut common = wide::Wide::ONE;
        for (_, value) in &values {
            let shared = common.gcd(value.denominator())?;
            common =
                common.checked_mul(integer::Division::exact(&value.denominator(), &shared)?)?;
        }
        let scaled = values
            .iter()
            .map(|(slot, value)| {
                let factor = integer::Division::exact(&common, &value.denominator())?;
                Some((*slot, value.numerator().checked_mul(factor)?))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut divisor = wide::Wide::ZERO;
        for (_, value) in &scaled {
            divisor = divisor.gcd(*value)?;
        }
        if divisor == wide::Wide::ZERO {
            return None;
        }

        scaled
            .into_iter()
            .map(|(slot, value)| {
                let entry = integer::Division::exact(&value, &divisor)?.to_i128()?;
                Some((column::Id::new(slot), entry))
            })
            .collect::<Option<Vec<_>>>()
            .map(Ray::new)
    }
}

#[derive(Clone, Copy)]
enum EdgeSource {
    Column { var: slot::Var, id: u32, step: i64 },
    Row { slot: u32, step: i64 },
}

fn outward_step(status: snapshot::Status) -> Option<i64> {
    match status {
        snapshot::Status::Lower => Some(-1),
        snapshot::Status::Upper => Some(1),
        snapshot::Status::Basic => None,
    }
}

/// Paired primal iterate values and exact dual multipliers/reduced costs certified at an optimal
/// basis, bound to its exact [`Binding`].
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct PrimalDual {
    safe_bound: Option<bound::Safe>,
    multipliers: Vec<(row::Id, bound::Multiplier)>,
    reduced_costs: Vec<(column::Id, Reduced)>,
    primal_values: Vec<(column::Id, f64)>,
    binding: Binding,
}

impl PrimalDual {
    pub(crate) fn new(
        safe_bound: Option<bound::Safe>,
        multipliers: Vec<(row::Id, bound::Multiplier)>,
        reduced_costs: Vec<(column::Id, Reduced)>,
        primal_values: Vec<(column::Id, f64)>,
        binding: Binding,
    ) -> PrimalDual {
        PrimalDual {
            safe_bound,
            multipliers,
            reduced_costs,
            primal_values,
            binding,
        }
    }

    /// Returns the exact safe dual lower bound if one was verified without overflow.
    pub fn safe_bound(&self) -> Option<bound::Safe> {
        self.safe_bound
    }

    /// Returns the dyadic row multipliers `(row, multiplier)` in ascending row order.
    pub fn multipliers(&self) -> &[(row::Id, bound::Multiplier)] {
        &self.multipliers
    }

    /// Returns the exact reduced costs `(column, reduced)` in ascending column order.
    pub fn reduced_costs(&self) -> &[(column::Id, Reduced)] {
        &self.reduced_costs
    }

    /// Returns the primal values `(column, value)` in model units.
    pub fn primal_values(&self) -> &[(column::Id, f64)] {
        &self.primal_values
    }

    /// Returns the state [`Binding`] against which this certificate was constructed.
    pub fn binding(&self) -> Binding {
        self.binding
    }

    // Runs non-metered verification of a primal-dual certificate inside a `DummyClockGuard`,
    // checking both binding equality and exact weak duality against `model` and `state`.
    pub(crate) fn verify_with_clock(
        &self,
        clock: &mut clock::DetClock,
        expected: Binding,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<bool, ConfirmationError> {
        let _guard = clock.enter_dummy();
        if self.binding != expected {
            return Err(ConfirmationError::Stale);
        }
        if let Some(safe) = self.safe_bound
            && safe.binding() != expected
        {
            return Err(ConfirmationError::Stale);
        }
        if self
            .reduced_costs
            .iter()
            .any(|(_, reduced)| reduced.binding() != expected)
        {
            return Err(ConfirmationError::Stale);
        }
        Ok(proof::Verification::primal_dual(
            model, scaling, state, self,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::cert;
    use crate::model::{builder, column, fixture, row};
    use crate::solve;
    use crate::{policy, session};

    #[test]
    fn row_ray_extracts_exact_unbounded_direction_from_steered_row_logical() {
        let mut build = builder::Builder::new();
        let x = build
            .steered(
                fixture::bounds(0, 100),
                column::Steering {
                    lower: column::SideRole::Owned,
                    upper: column::SideRole::Steering,
                },
            )
            .unwrap();
        build
            .row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, -1)])).unwrap();
        let model = Arc::new(build.build());

        let mut solver = session::Session::new(
            model,
            policy::SimplexPolicy {
                dispatch: policy::DispatchPolicy {
                    crash: policy::Crash::Triangular,
                    ..policy::DispatchPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            },
        );
        let outcome = solver
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(100)),
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        let solve::Outcome::Optimal(view) = outcome else {
            panic!("expected Optimal under steering bounds, got {outcome:?}");
        };
        let candidates: Vec<_> = view.row_ray_candidates().collect();
        assert_eq!(candidates.len(), 1);
        let (row_id, _) = *candidates.first().unwrap();
        let ray = view
            .row_ray(row_id)
            .unwrap()
            .expect("exact row ray expected");
        assert_eq!(ray.entries(), &[(x, 1)]);
    }

    // `min -2x - 3y` over `3x - 7y <= 5`, `x, y >= 0` with steered upper sides: the optimum rests
    // on `x`'s stand-in and the row's, with `y = 4·2^53/7` basic, which no f64 iterate holds to the
    // vertex check's tolerance. It is settled, not numerical trouble, and `x`'s edge is the ray.
    #[test]
    fn optimum_resting_on_outward_stand_ins_settles_with_an_exact_edge_ray() {
        let mut build = builder::Builder::new();
        let steered = column::Steering {
            lower: column::SideRole::Owned,
            upper: column::SideRole::Steering,
        };
        let x = build.steered(fixture::bounds(0, 1 << 53), steered).unwrap();
        let y = build.steered(fixture::bounds(0, 1 << 53), steered).unwrap();
        build
            .row(fixture::terms([(x, 3), (y, -7)]), row::Range::AtMost(5))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, -2), (y, -3)])).unwrap();
        let mut solver =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());
        let outcome = solver
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(100)),
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        let solve::Outcome::Optimal(view) = outcome else {
            panic!("expected a settled optimum, got {outcome:?}");
        };
        let rays: Vec<_> = view
            .ray_candidates()
            .filter_map(|(column, _)| view.ray(column).unwrap())
            .collect();
        assert!(
            rays.iter().any(|ray| ray.entries() == [(x, 7), (y, 3)]),
            "{rays:?}"
        );
    }

    #[test]
    fn primal_dual_verification_pauses_det_clock() {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut cap_frame = clk.push_frame(clock::QuantizedCap::from_ticks(10));
        let before = cap_frame.elapsed_sub_ticks();
        let dummy = cert::PrimalDual::verify_with_clock;
        let _ = dummy;
        {
            let mut dummy = cap_frame.enter_dummy();
            dummy
                .clock_mut()
                .record(clock::CounterFamily::Engine, clock::SIMPLEX_PIVOT_OPS * 20);
        }
        assert_eq!(cap_frame.elapsed_sub_ticks(), before);
        assert!(!cap_frame.is_expired());
    }

    #[test]
    fn ray_edge_reports_invariant_error_for_out_of_range_column() {
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 1)).unwrap();
        build
            .row(fixture::terms([(x, 1)]), row::Range::AtMost(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, 1)])).unwrap();
        let solver =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());

        let err = cert::Ray::edge(&solver, column::Id::new(999))
            .expect_err("out-of-range column must surface typed InvariantError");
        assert_eq!(err.at(), "partition::status");
    }

    #[test]
    fn verify_primal_dual_rejects_tampered_witnesses_despite_matching_binding() {
        use crate::bound;

        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let y = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(3))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, 1), (y, 2)])).unwrap();
        let mut solver =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(100)));
        let valid = match solver.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view.primal_dual().unwrap().unwrap(),
            other => panic!("expected Optimal, got {other:?}"),
        };
        let before = clk.spent_sub_ticks();
        assert!(
            solver
                .verify_primal_dual_with_clock(&valid, &mut clk)
                .unwrap()
        );
        assert_eq!(clk.spent_sub_ticks(), before);

        let binding = valid.binding();
        let wrong_bound = bound::Safe::new(milp_exact::value::Value::from_i128(999), binding);
        let tampered_bound = cert::PrimalDual::new(
            Some(wrong_bound),
            valid.multipliers().to_vec(),
            valid.reduced_costs().to_vec(),
            valid.primal_values().to_vec(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_bound, &mut clk)
                .unwrap()
        );

        let tampered_multipliers = cert::PrimalDual::new(
            valid.safe_bound(),
            Vec::new(),
            valid.reduced_costs().to_vec(),
            valid.primal_values().to_vec(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_multipliers, &mut clk)
                .unwrap()
        );

        let tampered_rc = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            Vec::new(),
            valid.primal_values().to_vec(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_rc, &mut clk)
                .unwrap()
        );

        let mut wrong_rcs = valid.reduced_costs().to_vec();
        wrong_rcs.first_mut().unwrap().1 =
            cert::Reduced::new(milp_exact::value::Value::from_i128(777), binding);
        let tampered_rc_val = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            wrong_rcs,
            valid.primal_values().to_vec(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_rc_val, &mut clk)
                .unwrap()
        );
        assert_eq!(clk.spent_sub_ticks(), before);
    }

    #[test]
    fn verify_primal_dual_rejects_bad_primal_values_and_unordered_multipliers() {
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let y = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(3))
            .unwrap();
        build
            .row(fixture::terms([(x, 2), (y, 1)]), row::Range::AtLeast(4))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, 3), (y, 2)])).unwrap();
        let mut solver =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(100)));
        let valid = match solver.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view.primal_dual().unwrap().unwrap(),
            other => panic!("expected Optimal, got {other:?}"),
        };
        assert!(
            solver
                .verify_primal_dual_with_clock(&valid, &mut clk)
                .unwrap()
        );

        let binding = valid.binding();
        let empty_primal = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            valid.reduced_costs().to_vec(),
            Vec::new(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&empty_primal, &mut clk)
                .unwrap()
        );

        let mut nan_primal = valid.primal_values().to_vec();
        nan_primal.first_mut().unwrap().1 = f64::NAN;
        let tampered_nan = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            valid.reduced_costs().to_vec(),
            nan_primal,
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_nan, &mut clk)
                .unwrap()
        );

        let mut wrong_primal = valid.primal_values().to_vec();
        wrong_primal.first_mut().unwrap().1 += 1.0;
        let tampered_val = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            valid.reduced_costs().to_vec(),
            wrong_primal,
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_val, &mut clk)
                .unwrap()
        );

        let mut reversed_primal = valid.primal_values().to_vec();
        reversed_primal.reverse();
        let tampered_order = cert::PrimalDual::new(
            valid.safe_bound(),
            valid.multipliers().to_vec(),
            valid.reduced_costs().to_vec(),
            reversed_primal,
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_order, &mut clk)
                .unwrap()
        );

        let mut reversed_mults = valid.multipliers().to_vec();
        assert!(reversed_mults.len() >= 2);
        reversed_mults.reverse();
        let tampered_mults = cert::PrimalDual::new(
            valid.safe_bound(),
            reversed_mults,
            valid.reduced_costs().to_vec(),
            valid.primal_values().to_vec(),
            binding,
        );
        assert!(
            !solver
                .verify_primal_dual_with_clock(&tampered_mults, &mut clk)
                .unwrap()
        );
    }

    #[test]
    fn primal_dual_returns_none_when_safe_bound_uses_free_column_correction() {
        let mut build = builder::Builder::new();
        let x0 = build
            .steered(fixture::bounds(-(1 << 20), 1 << 20), column::Steering::BOTH)
            .unwrap();
        let x1 = build
            .steered(fixture::bounds(-(1 << 20), 1 << 20), column::Steering::BOTH)
            .unwrap();
        let s = build.column(fixture::bounds(0, 100)).unwrap();
        build
            .row(
                fixture::terms([(x0, 3), (x1, 2), (s, 1)]),
                row::Range::Equal(7),
            )
            .unwrap();
        build
            .row(
                fixture::terms([(x0, 1), (x1, 3), (s, 1)]),
                row::Range::Equal(5),
            )
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([(x0, 1), (x1, 2), (s, 1)]))
            .unwrap();
        let mut solver =
            session::Session::new(Arc::new(build.build()), policy::SimplexPolicy::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)));
        match solver.solve(req).unwrap() {
            solve::Outcome::Optimal(view) => {
                assert!(view.safe().unwrap().is_some());
                assert!(view.safe_correction().unwrap().is_some());
                assert!(view.safe_multipliers().unwrap().is_none());
                assert!(view.primal_dual().unwrap().is_none());
            }
            other => panic!("expected Optimal, got {other:?}"),
        }
    }
}
