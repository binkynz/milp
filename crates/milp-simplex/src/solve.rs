//! Solve request parameters, deterministic pivot budgets, solve outcomes, and solution views.

pub mod solution;

use std::fmt;

use milp_core::clock;

use crate::bound;
use crate::cert as certificate;
use crate::policy;
use crate::session;

/// Parameters controlling a single call to [`session::Session::solve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// Deterministic pivot budget for this solve call.
    pub budget: Budget,
    /// Optional integer objective cutoff; if the exact safe dual bound proves the objective
    /// strictly exceeds this value, the solve terminates early with [`Outcome::Cutoff`].
    pub cutoff: Option<i64>,
    /// Policy controlling whether an exact dual bound is evaluated automatically when a solve
    /// ends as [`Outcome::Unsolved`].
    pub bound: Bound,
}

impl Request {
    /// Creates a solve request with `budget`, no integer cutoff, and [`Bound::Each`].
    pub const fn new(budget: Budget) -> Request {
        Request {
            budget,
            cutoff: None,
            bound: Bound::Each,
        }
    }

    /// Returns a copy of this request with an optional integer objective `cutoff`.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: Option<i64>) -> Request {
        self.cutoff = cutoff;
        self
    }

    /// Returns a copy of this request with automatic stopped-bound policy `bound`.
    #[must_use]
    pub const fn with_bound(mut self, bound: Bound) -> Request {
        self.bound = bound;
        self
    }
}

/// Deterministic work budget for a solve request.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Maximum number of dual simplex pivots allowed in one solve call.
    pub pivots: Pivots,
    /// Optional quantized deterministic work-tick budget polled through [`clock::DetClock`].
    pub work: clock::QuantizedCap,
}

impl Budget {
    /// Creates a deterministic pivot budget capping solves at `pivots` with unbounded clock
    /// ticks.
    pub const fn new(pivots: Pivots) -> Budget {
        Budget {
            pivots,
            work: clock::QuantizedCap::UNBOUNDED,
        }
    }

    /// Creates an unbounded-pivot budget capped strictly at `work` deterministic ticks.
    pub const fn from_work(work: clock::QuantizedCap) -> Budget {
        Budget {
            pivots: Pivots::new(u32::MAX),
            work,
        }
    }

    /// Attaches a quantized deterministic work-tick cap to this budget.
    #[must_use]
    pub const fn with_work(mut self, work: clock::QuantizedCap) -> Budget {
        self.work = work;
        self
    }
}

/// Maximum number of dual simplex pivots permitted in a single [`session::Session::solve`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pivots(u32);

impl Pivots {
    /// Creates a pivot cap from a raw pivot count.
    pub const fn new(value: u32) -> Pivots {
        Pivots(value)
    }

    /// Returns the pivot cap as a `u32`.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Pivots {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} pivots", self.0)
    }
}

impl From<Pivots> for u32 {
    fn from(pivots: Pivots) -> u32 {
        pivots.0
    }
}

/// Policy controlling automatic exact safe dual bound evaluation for a solve request.
pub type Bound = policy::BoundEvaluationPolicy;

/// Result of a single [`session::Session::solve`] call.
///
/// Every pruning claim (`Infeasible`, `Cutoff`) and every safe bound attached to `Optimal` or
/// `Unsolved` is verified in exact arithmetic. Numerical issues appear as [`Outcome::Unsolved`],
/// never as an `Err`.
#[non_exhaustive]
#[must_use]
#[derive(Debug)]
pub enum Outcome<'e> {
    /// The active LP solved to optimality under true costs; borrow [`solution::View`] to inspect
    /// the primal/dual iterate and obtain its exact safe dual bound.
    Optimal(solution::View<'e>),
    /// The active LP is proven infeasible by an exact [`certificate::Farkas`] certificate.
    Infeasible(certificate::Farkas),
    /// The exact safe dual bound proved the active LP's objective strictly exceeds the requested
    /// [`Request::cutoff`].
    Cutoff(bound::Safe),
    /// The solve stopped before proving optimality, infeasibility, or cutoff.
    Unsolved(Unsolved),
}

/// Details of a solve that stopped before reaching optimality, infeasibility, or cutoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsolved {
    /// Why the solve stopped.
    pub cause: Cause,
    /// Exact safe dual bound at the stopped iterate when [`Bound::Each`]
    /// was requested and a finite exact bound could be proved; otherwise `None`.
    pub bound: Option<bound::Safe>,
}

/// Reason a solve ended as [`Outcome::Unsolved`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The requested pivot budget was exhausted; calling [`session::Session::solve`] again
    /// with no intervening state mutations continues from where the solve stopped.
    Budget,
    /// Cooperative cancellation was requested via the caller-supplied flag passed to
    /// [`session::Session::solve_with_cancel`]; calling [`session::Session::solve`]
    /// afterwards starts fresh from the engine's current basis without corrupting state.
    Cancelled,
    /// Numerical difficulty prevented certifying an optimum or infeasibility certificate.
    Numerical(Trouble),
}

/// Specific numerical condition that caused [`Cause::Numerical`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// Basis refactorization could not recover a non-singular basis.
    Singular,
    /// Repeated pivot instability prevented further reliable updates.
    PivotInstability,
    /// Primal or dual residuals remained above acceptance thresholds after refactorization.
    Residual,
    /// Post-perturbation cleanup could not restore a verified optimal iterate.
    Cleanup,
    /// Dual ray failed exact Farkas certificate verification (for example, when infeasibility
    /// depended on a steering stand-in side).
    Certificate,
    /// Exact vertex verification (on scaled/wide-box LPs or after a lowered-exponent retry)
    /// rejected the candidate optimum twice.
    Vertex,
    /// Candidate optimum failed the model-unit reduced-cost check and retrying at lower objective
    /// exponents exhausted its retry allowance or available exponents.
    Dual,
}

/// Errors returned by [`session::Session::solve`].
///
/// Numerical issues are reported as [`Outcome::Unsolved`], never as `Err`.
/// Receiving `Err(Error::Invariant(_))` means an internal invariant broke and the engine's
/// iterate is unspecified until restored via [`session::Session::renew`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An internal engine invariant was violated during the solve.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

#[cfg(test)]
mod tests {
    use crate::solve;

    #[test]
    fn pivots_get_is_const_and_converts_to_u32() {
        const ZERO_CAP: solve::Pivots = solve::Pivots::new(0);
        const CAP: solve::Pivots = solve::Pivots::new(250);
        const MAX_CAP: solve::Pivots = solve::Pivots::new(u32::MAX);
        const ZERO_RAW: u32 = ZERO_CAP.get();
        const RAW: u32 = CAP.get();
        const MAX_RAW: u32 = MAX_CAP.get();
        assert_eq!(ZERO_RAW, 0);
        assert_eq!(u32::from(ZERO_CAP), 0);
        assert_eq!(RAW, 250);
        assert_eq!(u32::from(CAP), 250);
        assert_eq!(MAX_RAW, u32::MAX);
        assert_eq!(u32::from(MAX_CAP), u32::MAX);
    }
}

/// Read-only optimal simplex tableau view for cut generation.
///
/// Expose a read-only tableau view tied to the optimum's state and engine identity, so cut separation can never read a moved basis or another engine's positions.
pub mod tableau {
    use std::marker::PhantomData;

    use crate::index::Key as _;
    use crate::model::{column, row};
    use crate::session::{self, snapshot};
    use crate::solve::solution;
    use crate::{counter, scale, slot};

    /// Read-only view of the optimal basis, factor inverse rows, and priced tableau rows.
    ///
    /// Obtained from [`session::Session::tableau`] while the engine remains at its last verified
    /// optimum. All numeric entries are floating-point and for steering cut separation only; reading
    /// counts deterministic work into the engine's counters without altering solver state.
    #[must_use]
    #[derive(Debug)]
    pub struct Tableau<'e> {
        engine: &'e mut session::Session,
        identity: slot::Identity,
    }

    /// Identifies whether a basis position is occupied by a structural column or a row's logical.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Basic {
        /// A structural column is basic at this position.
        Column(column::Id),
        /// A row's logical (slack/surplus) variable is basic at this position.
        Logical(row::Id),
    }

    /// Handle to a basis position issued by [`Tableau::header`].
    ///
    /// Bound by lifetime `'e` to the borrowed engine and tagged with the engine's identity so it
    /// cannot outlive the optimal basis or be accepted by a different engine's tableau view.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Position<'e> {
        slot: u32,
        engine: slot::Identity,
        borrow: PhantomData<&'e ()>,
    }

    impl<'e> Tableau<'e> {
        pub(crate) fn new(
            identity: slot::Identity,
            engine: &'e mut session::Session,
        ) -> Tableau<'e> {
            engine.prepare_tableau_workspace();

            Tableau { engine, identity }
        }

        /// Returns the basis header as `(position, basic_variable)` pairs in basis-position order.
        pub fn header(&self) -> Vec<(Position<'e>, Basic)> {
            let (scaling, identity) = (self.engine.scaling(), self.identity);

            self.engine
                .state()
                .partition()
                .positions()
                .filter_map(|(position, var)| {
                    let slot = u32::try_from(position.slot()).ok()?;
                    Some((Position::new(slot, identity), Tableau::basic(scaling, var)?))
                })
                .collect()
        }

        /// Returns the basis [`snapshot::Status`] of structural `column`, or `None` if unknown.
        pub fn status(&self, column: column::Id) -> Option<snapshot::Status> {
            self.view().status(column)
        }

        /// Returns the basis [`snapshot::Status`] of `row`'s logical variable, or `None` if unknown.
        pub fn row_status(&self, row: row::Id) -> Option<snapshot::Status> {
            self.view().row_status(row)
        }

        /// Returns the floating-point reduced cost of `column` in model units, or `None` if unknown.
        pub fn reduced_cost(&self, column: column::Id) -> Option<f64> {
            self.view().reduced_cost(column)
        }

        /// Returns the floating-point dual multiplier of `row` in model units, or `None` if unknown.
        pub fn dual(&self, row: row::Id) -> Option<f64> {
            self.view().dual(row)
        }

        /// Returns the dual steepest-edge weight of `position` in scaled units (steering only).
        ///
        /// Returns `None` if `position` belongs to another engine's view, or while weights are not
        /// steepest-edge norm estimates (for example, unit weights on large loaded bases or Devex
        /// reference weights).
        pub fn edge_weight(&self, position: &Position<'e>) -> Option<f64> {
            if position.engine() != self.identity {
                return None;
            }
            let slot = usize::try_from(position.get()).ok()?;

            self.engine.dual().pricing().weights().edge_weight(slot)
        }

        /// Writes row `position` of `B^{-1}` in model units into `out`, sorted by [`row::Id`] with
        /// exact zeros omitted.
        ///
        /// Charges the BTRAN work to the engine's counters. Fails with [`session::InvariantError`] if
        /// `position` came from a different engine's view or an internal invariant fails.
        pub fn inverse_row(
            &mut self,
            position: &Position<'e>,
            out: &mut Vec<(row::Id, f64)>,
        ) -> Result<(), session::InvariantError> {
            out.clear();
            let factor = self.solve(position)?;
            let scaling = self.engine.scaling();
            let missing = session::InvariantError {
                at: "tableau::inverse_row",
            };
            let workspace = self.engine.tableau_workspace().ok_or(missing)?;

            for (row, value) in workspace.rho().entries() {
                let exponent = scaling.exponent(row).ok_or(missing)?;
                let value = factor * value * scale::Scaling::power(-exponent);
                if value != 0.0 {
                    let id = row::Id::new(u32::try_from(row.slot()).map_err(|_| missing)?);
                    out.push((id, value));
                }
            }
            Ok(())
        }

        /// Writes row `position` of `B^{-1} A` over nonbasic structural columns in model units into
        /// `out`, sorted by [`column::Id`] with exact zeros omitted.
        ///
        /// Logical entries are the negation of [`Tableau::inverse_row`] and are omitted here. Charges
        /// BTRAN and pricing work to the engine's counters. Fails with [`session::InvariantError`] if
        /// `position` came from a different engine's view or an internal invariant fails.
        pub fn priced_row(
            &mut self,
            position: &Position<'e>,
            out: &mut Vec<(column::Id, f64)>,
        ) -> Result<(), session::InvariantError> {
            out.clear();
            let factor = self.solve(position)?;
            let (scaling, state, _, counters, workspace) = self.engine.tableau_parts()?;
            let missing = session::InvariantError {
                at: "tableau::priced_row",
            };

            workspace.price_indexed(scaling, state)?;
            let mut priced_touched = counter::Touched::default();
            priced_touched.linear.price = workspace.take_priced();
            counters.touched.absorb(priced_touched);
            for (var, value) in workspace.row().entries() {
                if scaling.logical(var).is_some() {
                    continue;
                }
                let value = factor * value / scaling.column_factor(var);
                if value != 0.0 {
                    let id = column::Id::new(u32::try_from(var.slot()).map_err(|_| missing)?);
                    out.push((id, value));
                }
            }
            Ok(())
        }

        // ρ̃_p = B̃⁻ᵀe_p into the engine's reusable tableau workspace, and the factor that takes
        // position p back to model units. The scaled basis is R·B·D with R the row scales and D the
        // basic variables' scales, so row p of B⁻¹ is d_p times row p of B̃⁻¹ times R.
        fn solve(&mut self, position: &Position<'e>) -> Result<f64, session::InvariantError> {
            if position.engine() != self.identity {
                return Err(session::InvariantError {
                    at: "tableau::solve: a position of another engine's view",
                });
            }
            let (scaling, state, basis, counters, workspace) = self.engine.tableau_parts()?;
            let position = slot::Position::from_slot(position.get());
            let var = state.partition().basic_at(position)?;

            workspace.btran_tableau(basis.inverse_mut(), position)?;
            counters.touched.absorb(basis.take_touched());
            match scaling.logical(var) {
                Some(row) => scaling.exponent(row).map(scale::Scaling::power).ok_or(
                    session::InvariantError {
                        at: "tableau::solve",
                    },
                ),
                None => Ok(scaling.column_factor(var)),
            }
        }

        fn view(&self) -> solution::View<'_> {
            solution::View::new(self.engine)
        }

        fn basic(scaling: &scale::Scaling, var: slot::Var) -> Option<Basic> {
            Some(match scaling.logical(var) {
                Some(row) => Basic::Logical(row::Id::new(u32::try_from(row.slot()).ok()?)),
                None => Basic::Column(column::Id::new(u32::try_from(var.slot()).ok()?)),
            })
        }
    }

    impl<'e> Position<'e> {
        pub(crate) fn new(slot: u32, engine: slot::Identity) -> Position<'e> {
            Position {
                slot,
                engine,
                borrow: PhantomData,
            }
        }

        /// Returns the zero-based basis position index.
        pub fn get(self) -> u32 {
            self.slot
        }

        pub(crate) fn engine(self) -> slot::Identity {
            self.engine
        }
    }

    #[cfg(test)]
    mod tests {
        use std::hash::{DefaultHasher, Hash, Hasher};
        use std::sync::Arc;

        use crate::index::Key as _;
        use crate::model::{
            column, objective, row, {builder, fixture},
        };
        use crate::policy;
        use crate::session::{self, snapshot};
        use crate::solve::{self, tableau};
        use crate::{bound, slot};

        const TOLERANCE: f64 = 1e-9;

        fn request(pivots: u32) -> solve::Request {
            solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(pivots)),
                cutoff: None,
                bound: solve::Bound::Each,
            }
        }

        // Coefficients from 1 to 1000 in one row, so the row and column scales are far from 1, and an
        // optimum with both columns and logicals basic. A second objective lets a level switch be tested.
        fn mixed() -> session::Session {
            let mut builder = builder::Builder::new();
            let [a, b, c, d]: [column::Id; 4] =
                std::array::from_fn(|_| builder.column(fixture::bounds(0, 10)).unwrap());
            builder
                .row(
                    fixture::terms([(a, 1000), (b, 3), (c, 2)]),
                    row::Range::AtLeast(2500),
                )
                .unwrap();
            builder
                .row(
                    fixture::terms([(a, 1), (b, 64), (d, 1)]),
                    row::Range::AtMost(300),
                )
                .unwrap();
            builder
                .row(
                    fixture::terms([(b, 7), (c, 5), (d, -3)]),
                    row::Range::AtLeast(10),
                )
                .unwrap();
            builder
                .row(
                    fixture::terms([(a, 1), (b, 1), (c, 1), (d, 1)]),
                    row::Range::AtMost(25),
                )
                .unwrap();
            let (mut builder, _) = builder
                .objective(fixture::terms([(a, 3), (b, 2), (c, 4), (d, 1)]))
                .unwrap();
            builder
                .objective(fixture::terms([(a, 1), (b, 5), (c, 1)]))
                .unwrap();

            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
        }

        fn optimal(engine: &mut session::Session) {
            match engine.solve(request(1_000)).unwrap() {
                solve::Outcome::Optimal(_) => {}
                other => panic!("{other:?}"),
            }
        }

        fn header(engine: &mut session::Session) -> Vec<(u32, tableau::Basic)> {
            let tableau = engine.tableau().unwrap();

            tableau
                .header()
                .into_iter()
                .map(|(position, basic)| (position.get(), basic))
                .collect()
        }

        // B's column at each position, densely: a model column, or −e_i for the logical of row i, in
        // model units or in the scaled units the factor holds.
        fn basis_columns(engine: &session::Session, scaled: bool) -> Vec<Vec<f64>> {
            let rows = engine.model().rows() as usize;
            let scaling = engine.scaling();

            engine
                .state()
                .partition()
                .positions()
                .map(|(_, var)| {
                    let mut column = vec![0.0; rows];
                    if scaled {
                        for (row, value) in scaling.entries(var).unwrap() {
                            *column.get_mut(row.slot()).unwrap() = value;
                        }
                    } else if let Some(row) = scaling.logical(var) {
                        *column.get_mut(row.slot()).unwrap() = -1.0;
                    } else {
                        let line = engine.model().by_column().line(var.slot() as u32).unwrap();
                        for (row, value) in line {
                            *column.get_mut(row.slot()).unwrap() = value as f64;
                        }
                    }
                    column
                })
                .collect()
        }

        fn unit_error(rho: &[f64], columns: &[Vec<f64>], position: usize) -> f64 {
            columns
                .iter()
                .enumerate()
                .map(|(other, column)| {
                    let dot: f64 = rho.iter().zip(column).map(|(r, b)| r * b).sum();
                    let scale: f64 = rho.iter().zip(column).map(|(r, b)| (r * b).abs()).sum();
                    let expected = if other == position { 1.0 } else { 0.0 };
                    (dot - expected).abs() / scale.max(1.0)
                })
                .fold(0.0, f64::max)
        }

        #[test]
        fn inverse_rows_reproduce_unit_vectors_before_and_after_scaling() {
            let mut engine = mixed();
            optimal(&mut engine);
            let rows = engine.model().rows() as usize;
            let unscaled = basis_columns(&engine, false);
            let scaled = basis_columns(&engine, true);
            assert!(
                (0..rows as u32)
                    .any(|row| engine.scaling().exponent(slot::Row::from_slot(row)) != Some(0))
            );

            let mut tableau = engine.tableau().unwrap();
            let header = tableau.header();
            assert!(
                header
                    .iter()
                    .any(|(_, basic)| matches!(basic, tableau::Basic::Column(_)))
            );
            assert!(
                header
                    .iter()
                    .any(|(_, basic)| matches!(basic, tableau::Basic::Logical(_)))
            );
            let mut out = Vec::new();
            for (at, (position, _)) in header.iter().enumerate() {
                assert_eq!(position.get() as usize, at);
                tableau.inverse_row(position, &mut out).unwrap();
                assert!(out.iter().zip(out.iter().skip(1)).all(|(a, b)| a.0 < b.0));
                assert!(out.iter().all(|&(_, value)| value != 0.0));

                let mut rho = vec![0.0; rows];
                for &(row, value) in &out {
                    *rho.get_mut(row.get() as usize).unwrap() = value;
                }
                let mut scaled_rho = vec![0.0; rows];
                for (row, value) in tableau.engine.tableau_workspace().unwrap().rho().entries() {
                    *scaled_rho.get_mut(row.slot()).unwrap() = value;
                }
                assert!(unit_error(&rho, &unscaled, at) < TOLERANCE, "{at}: {rho:?}");
                assert!(unit_error(&scaled_rho, &scaled, at) < TOLERANCE, "{at}");
            }
        }

        #[test]
        fn priced_rows_are_the_inverse_rows_times_the_nonbasic_columns() {
            let mut engine = mixed();
            optimal(&mut engine);
            let model = engine.model().clone();

            let mut tableau = engine.tableau().unwrap();
            let (mut rho, mut priced) = (Vec::new(), Vec::new());
            for (position, _) in tableau.header() {
                tableau.inverse_row(&position, &mut rho).unwrap();
                tableau.priced_row(&position, &mut priced).unwrap();
                assert!(
                    priced
                        .iter()
                        .zip(priced.iter().skip(1))
                        .all(|(a, b)| a.0 < b.0)
                );

                for column in 0..model.columns() {
                    let id = column::Id::new(column);
                    let got = priced.iter().find(|&&(c, _)| c == id).map(|&(_, v)| v);
                    if tableau.status(id) == Some(snapshot::Status::Basic) {
                        assert_eq!(got, None);
                        continue;
                    }
                    let expected: f64 = model
                        .by_column()
                        .line(column)
                        .unwrap()
                        .map(|(row, value)| {
                            let r = rho.iter().find(|&&(r, _)| r.get() as usize == row.slot());
                            r.map_or(0.0, |&(_, r)| r * value as f64)
                        })
                        .sum();
                    assert!(
                        (got.unwrap_or(0.0) - expected).abs()
                            <= TOLERANCE * expected.abs().max(1.0),
                        "{column}: {got:?} {expected}"
                    );
                }
            }
        }

        #[test]
        fn the_view_is_offered_only_while_the_last_optimum_stands() {
            let mut engine = mixed();
            assert!(engine.tableau().is_none());

            assert!(matches!(
                engine.solve(request(0)).unwrap(),
                solve::Outcome::Unsolved(_)
            ));
            assert!(engine.tableau().is_none());
            optimal(&mut engine);
            assert!(engine.tableau().is_some());

            let mark = engine.mark();
            engine.undo(mark).unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);

            let _ = engine
                .tighten(column::Id::new(0), bound::Side::Upper, 10)
                .unwrap();
            assert!(engine.tableau().is_some());
            let _ = engine
                .tighten(column::Id::new(2), bound::Side::Upper, 5)
                .unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);
            let _ = engine
                .restrict(row::Id::new(3), bound::Side::Upper, 24)
                .unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);
            let _ = engine
                .relax(
                    crate::bound::Target::Column(column::Id::new(2)),
                    bound::Side::Upper,
                    10,
                )
                .unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);

            engine.activate(objective::Id::new(1)).unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);

            let snapshot = engine.basis(snapshot::Weights::Keep);
            engine.load(&snapshot).unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);

            engine
                .append_row(
                    fixture::terms([(column::Id::new(1), 1), (column::Id::new(3), 1)]),
                    row::Range::AtMost(19),
                )
                .unwrap();
            assert!(engine.tableau().is_none());
            optimal(&mut engine);
            assert!(engine.tableau().is_some());
        }

        #[test]
        fn a_hold_dive_and_resume_brings_back_the_view_and_its_header() {
            let mut engine = mixed();
            optimal(&mut engine);
            let root = header(&mut engine);
            let mark = engine.mark();
            let hold = engine.hold();

            let _ = engine
                .tighten(column::Id::new(2), bound::Side::Upper, 3)
                .unwrap();
            optimal(&mut engine);
            let _ = engine
                .tighten(column::Id::new(3), bound::Side::Upper, 1)
                .unwrap();
            let _ = engine.solve(request(1_000)).unwrap();
            engine.undo(mark).unwrap();
            assert!(engine.tableau().is_none());
            engine.resume(&hold).unwrap();

            assert_eq!(header(&mut engine), root);
        }

        #[test]
        fn the_edge_weights_are_the_pricing_weights_of_each_position() {
            let mut engine = mixed();
            optimal(&mut engine);
            let weights = engine.dual().pricing().weights().values().to_vec();

            let tableau = engine.tableau().unwrap();
            let read: Vec<f64> = tableau
                .header()
                .iter()
                .map(|(position, _)| tableau.edge_weight(position).unwrap())
                .collect();
            assert_eq!(read, weights);
        }

        #[test]
        fn reading_the_view_charges_its_solves_and_pricing_and_nothing_else() {
            let mut engine = mixed();
            optimal(&mut engine);
            let before = engine.counters();

            let mut tableau = engine.tableau().unwrap();
            let (mut rho, mut priced) = (Vec::new(), Vec::new());
            for (position, _) in tableau.header() {
                tableau.inverse_row(&position, &mut rho).unwrap();
                tableau.priced_row(&position, &mut priced).unwrap();
            }
            let after = engine.counters();

            assert!(after.touched.linear.btran > before.touched.linear.btran);
            assert!(after.touched.linear.price > before.touched.linear.price);
            assert_eq!(
                after.touched.linear.btran - before.touched.linear.btran,
                after.touched.linear.by_purpose.btran.tableau
                    - before.touched.linear.by_purpose.btran.tableau
            );
            let mut charged = after;
            charged.touched.linear.btran = before.touched.linear.btran;
            charged.touched.linear.price = before.touched.linear.price;
            charged.touched.linear.by_purpose = before.touched.linear.by_purpose;
            assert_eq!(charged, before);
        }

        #[test]
        fn the_header_names_each_basic_column_and_logical_once_and_each_reads_back() {
            let mut engine = mixed();
            optimal(&mut engine);
            let (rows, columns) = (engine.model().rows(), engine.model().columns());

            let mut tableau = engine.tableau().unwrap();
            let header = tableau.header();
            let mut named: Vec<tableau::Basic> = header.iter().map(|&(_, basic)| basic).collect();
            named.sort_by_key(|basic| match *basic {
                tableau::Basic::Column(column) => (0, column.get()),
                tableau::Basic::Logical(row) => (1, row.get()),
            });
            let expected: Vec<tableau::Basic> = (0..columns)
                .map(column::Id::new)
                .filter(|&id| tableau.status(id) == Some(snapshot::Status::Basic))
                .map(tableau::Basic::Column)
                .chain(
                    (0..rows)
                        .map(row::Id::new)
                        .filter(|&id| tableau.row_status(id) == Some(snapshot::Status::Basic))
                        .map(tableau::Basic::Logical),
                )
                .collect();
            assert_eq!(named, expected);
            assert_eq!(header.len(), rows as usize);

            let (mut rho, mut priced) = (Vec::new(), Vec::new());
            for (position, basic) in &header {
                tableau.inverse_row(position, &mut rho).unwrap();
                tableau.priced_row(position, &mut priced).unwrap();
                assert!(tableau.edge_weight(position).is_some());
                match *basic {
                    tableau::Basic::Column(id) => {
                        assert_eq!(tableau.status(id), Some(snapshot::Status::Basic))
                    }
                    tableau::Basic::Logical(id) => {
                        assert_eq!(tableau.row_status(id), Some(snapshot::Status::Basic));
                    }
                }
            }
        }

        #[test]
        fn a_position_from_another_engines_view_is_refused() {
            let (mut first, mut second) = (mixed(), mixed());
            optimal(&mut first);
            optimal(&mut second);

            let ours = first.tableau().unwrap();
            let mut theirs = second.tableau().unwrap();
            let header = ours.header();
            assert!(!header.is_empty());
            let mut out = vec![(row::Id::new(0), 1.0)];
            for (position, _) in &header {
                assert_eq!(theirs.edge_weight(position), None);
                assert!(theirs.inverse_row(position, &mut out).is_err());
                assert!(out.is_empty());
                let mut priced = Vec::new();
                assert!(theirs.priced_row(position, &mut priced).is_err());
            }
            assert!(
                theirs
                    .edge_weight(&theirs.header().first().unwrap().0)
                    .is_some()
            );
        }

        #[test]
        fn tableau_positions_hash_consistently() {
            let (mut engine, mut other) = (mixed(), mixed());
            optimal(&mut engine);
            optimal(&mut other);

            fn hash_value<T: Hash>(value: &T) -> u64 {
                let mut hasher = DefaultHasher::new();
                value.hash(&mut hasher);
                hasher.finish()
            }

            let tableau = engine.tableau().unwrap();
            let header = tableau.header();
            assert!(header.len() >= 2);
            let first = header.first().unwrap().0;
            let second = header.get(1).unwrap().0;
            assert_eq!(hash_value(&first), hash_value(&first));
            assert_ne!(hash_value(&first), hash_value(&second));

            let basic_column = tableau::Basic::Column(column::Id::new(0));
            let basic_logical = tableau::Basic::Logical(row::Id::new(0));
            assert_eq!(hash_value(&basic_column), hash_value(&basic_column));
            assert_ne!(hash_value(&basic_column), hash_value(&basic_logical));

            drop(tableau);
            let other_tableau = other.tableau().unwrap();
            let other_first = other_tableau.header().first().unwrap().0;
            assert_eq!(first.get(), other_first.get());
            assert_ne!(hash_value(&first), hash_value(&other_first));
        }

        #[test]
        fn repeated_tableau_views_reuse_workspace_across_cut_rounds() {
            let mut engine = mixed();
            optimal(&mut engine);

            let (mut rho_first, mut priced_first) = (Vec::new(), Vec::new());
            {
                let mut tableau = engine.tableau().unwrap();
                let pos = tableau.header().first().unwrap().0;
                tableau.inverse_row(&pos, &mut rho_first).unwrap();
                tableau.priced_row(&pos, &mut priced_first).unwrap();
            }
            {
                let mut tableau = engine.tableau().unwrap();
                let pos = tableau.header().first().unwrap().0;
                let (mut rho_second, mut priced_second) = (Vec::new(), Vec::new());
                tableau.inverse_row(&pos, &mut rho_second).unwrap();
                tableau.priced_row(&pos, &mut priced_second).unwrap();
                assert_eq!(rho_second, rho_first);
                assert_eq!(priced_second, priced_first);
            }

            // Grow the model via append_row and verify the reused workspace resizes cleanly.
            engine
                .append_row(
                    fixture::terms([(column::Id::new(0), 1), (column::Id::new(2), 1)]),
                    row::Range::AtMost(15),
                )
                .unwrap();
            optimal(&mut engine);
            let rows = engine.model().rows() as usize;
            let unscaled = basis_columns(&engine, false);
            let mut tableau = engine.tableau().unwrap();
            let mut rho = Vec::new();
            let mut priced = Vec::new();
            for (at, (pos, _)) in tableau.header().iter().enumerate() {
                tableau.inverse_row(pos, &mut rho).unwrap();
                tableau.priced_row(pos, &mut priced).unwrap();
                let mut dense = vec![0.0; rows];
                for &(r, v) in &rho {
                    *dense.get_mut(r.get() as usize).unwrap() = v;
                }
                assert!(unit_error(&dense, &unscaled, at) < TOLERANCE);
            }
        }
    }
}
