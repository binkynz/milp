//! Exact LP Farkas infeasibility refutation over a problem's rows and bounds.
//!
//! # References
//!
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::{column, problem, row};
use milp_simplex::{bound, column as engine_column, engine, solve};

use crate::node::start;
use crate::tree::settings;

/// Solves a problem's root LP without cuts, fixings, or cutoffs to extract an exact Farkas ray
/// when the LP relaxation is infeasible.
#[derive(Clone, Copy, Debug)]
pub struct Refute<'a> {
    problem: &'a problem::MipProblem,
    settings: settings::Settings,
}

impl<'a> Refute<'a> {
    /// Creates a refutation runner over `problem` using the root pivot cap from `settings`.
    pub fn new(problem: &'a problem::MipProblem, settings: settings::Settings) -> Refute<'a> {
        Refute { problem, settings }
    }

    /// Runs the root LP refutation, returning [`Outcome::Refuted`] with exact row weights and
    /// column bounds if the LP is proved infeasible.
    pub fn run(&self) -> Result<Outcome, Error> {
        let (built, ids) = match self.problem.engine() {
            Ok(built) => built,
            Err(problem::Error::Unreachable) => return Ok(Outcome::Unreachable),
            Err(_) => return Err(Error::Engine),
        };
        let mut engine =
            engine::Engine::new(Arc::new(built), engine::settings::Settings::default());
        let size = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);
        let pivots = self.settings.cap(start::Start::Root {
            size: size(self.problem.columns().len())
                .saturating_add(size(self.problem.rows().len())),
        });

        let solved = engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: pivots.into(),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .map_err(|_| Error::Solve)?;
        let milp_simplex::outcome::Outcome::Infeasible(ray) = solved else {
            return Ok(Outcome::Open);
        };

        let rows: BTreeMap<milp_simplex::row::Id, row::Id> = self
            .problem
            .rows()
            .iter()
            .filter_map(|(id, _)| Some((ids.row(id)?, id)))
            .collect();
        let weights = ray
            .multipliers()
            .iter()
            .map(|(id, multiplier)| {
                Some(Weight::new(
                    *rows.get(id)?,
                    multiplier.numerator(),
                    multiplier.exponent(),
                ))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Row)?;
        let boxes = self
            .problem
            .columns()
            .iter()
            .map(|(id, listed)| {
                listed.finite()?;
                engine.bounds(bound::Target::Column(ids.column(id)?))
            })
            .collect();

        Ok(Outcome::Refuted(Refuted::new(weights, boxes)))
    }
}

/// Exact Farkas ray proving LP infeasibility: row multipliers and the column bounds used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refuted {
    rows: Vec<Weight>,
    boxes: Vec<Option<engine_column::Bounds>>,
}

impl Refuted {
    /// Returns the non-zero row multipliers in ray order.
    pub fn rows(&self) -> &[Weight] {
        &self.rows
    }

    /// Returns the finite bounds the engine verified for `column`, or `None` if unbounded or absent.
    pub fn bounds(&self, column: column::Id) -> Option<engine_column::Bounds> {
        self.boxes.get(column.slot()).copied().flatten()
    }

    pub(crate) fn new(rows: Vec<Weight>, boxes: Vec<Option<engine_column::Bounds>>) -> Refuted {
        Refuted { rows, boxes }
    }
}

/// Exact dyadic row multiplier (`numerator × 2^-exponent`) in a Farkas ray.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Weight {
    row: row::Id,
    numerator: i64,
    exponent: i16,
}

impl Weight {
    /// Returns the problem row identifier.
    pub fn row(&self) -> row::Id {
        self.row
    }

    /// Returns the signed multiplier numerator.
    pub fn numerator(&self) -> i64 {
        self.numerator
    }

    /// Returns the power-of-two denominator exponent.
    pub fn exponent(&self) -> i16 {
        self.exponent
    }

    pub(crate) fn new(row: row::Id, numerator: i64, exponent: i16) -> Weight {
        Weight {
            row,
            numerator,
            exponent,
        }
    }
}

/// Result of attempting to refute a problem via its root LP relaxation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A row was already unreachable from column bounds before solving the LP.
    Unreachable,
    /// The LP was feasible or did not prove infeasibility within the pivot cap.
    Open,
    /// The LP was proved infeasible with the attached exact Farkas ray.
    Refuted(Refuted),
}

/// Error returned when the LP engine fails during refutation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The LP engine rejected the problem construction.
    #[error("the engine refused the problem")]
    Engine,
    /// The LP solve returned an internal failure.
    #[error("the engine's solve failed")]
    Solve,
    /// The returned Farkas ray named a row not present in the problem.
    #[error("the ray names a row the problem does not hold")]
    Row,
}
