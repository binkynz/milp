//! Auxiliary continuous LP builder and subproblem execution types.

use std::sync::Arc;

use milp_core::{clock, domain};
use milp_simplex::{model as simplex_model, policy as simplex_policy, session, solve};

/// Maximum absolute integer coefficient magnitude accepted by auxiliary continuous LP builders.
pub const AUX_COEFF_LIMIT: i64 = simplex_model::term::Coefficient::LIMIT;

/// Opaque auxiliary LP column handle paired with its dense slot index.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuxColId {
    simplex: simplex_model::column::Id,
    slot: usize,
}

impl AuxColId {
    /// Returns the dense zero-based column index assigned during [`AuxLpBuilder::column`].
    #[must_use]
    pub const fn slot(self) -> usize {
        self.slot
    }
}

/// Staged column-and-objective builder for continuous auxiliary LP subproblems.
pub struct AuxLpBuilder {
    inner: simplex_model::builder::Builder<simplex_model::builder::Pending>,
    cols: Vec<simplex_model::column::Id>,
}

impl Default for AuxLpBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AuxLpBuilder {
    /// Creates an empty auxiliary LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: simplex_model::builder::Builder::new(),
            cols: Vec::new(),
        }
    }

    /// Appends a bounded or steered auxiliary variable returning its [`AuxColId`].
    pub fn column(&mut self, bounds: domain::Bounds) -> Result<AuxColId, super::DirectError> {
        let sid = self.inner.column(bounds)?;
        let slot = self.cols.len();
        self.cols.push(sid);

        Ok(AuxColId { simplex: sid, slot })
    }

    /// Commits minimization objective `terms` and advances into row construction.
    pub fn objective(
        self,
        terms: Vec<(AuxColId, i64)>,
    ) -> Result<AuxLpRowBuilder, super::DirectError> {
        let mapped = terms.into_iter().map(|(c, v)| (c.simplex, v));
        let st = simplex_model::term::Terms::from_values(mapped)?;
        let (rows, _) = self
            .inner
            .objective(st)
            .map_err(|rej| super::DirectError::Builder { error: rej.error() })?;

        Ok(AuxLpRowBuilder {
            inner: rows,
            cols: self.cols,
        })
    }
}

/// Staged row builder for continuous auxiliary LP subproblems.
pub struct AuxLpRowBuilder {
    inner: simplex_model::builder::Builder<simplex_model::builder::Objectives>,
    cols: Vec<simplex_model::column::Id>,
}

impl AuxLpRowBuilder {
    /// Appends one linear constraint row `terms in range`.
    pub fn row(
        &mut self,
        terms: Vec<(AuxColId, i64)>,
        range: domain::Range,
    ) -> Result<(), super::DirectError> {
        let mapped = terms.into_iter().map(|(c, v)| (c.simplex, v));
        let st = simplex_model::term::Terms::from_values(mapped)?;
        let _ = self.inner.row(st, range)?;

        Ok(())
    }

    /// Finalizes the immutable [`AuxLpModel`].
    #[must_use]
    pub fn build(self) -> AuxLpModel {
        AuxLpModel {
            model: Arc::new(self.inner.build()),
            cols: self.cols,
        }
    }
}

/// Compiled auxiliary LP subproblem executed with pivot/cancellation metering.
#[derive(Clone, Debug)]
pub struct AuxLpModel {
    model: Arc<simplex_model::Model>,
    cols: Vec<simplex_model::column::Id>,
}

/// Outcome returned by [`AuxLpModel::solve`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct AuxLpOutcome {
    /// Column primal values in [`AuxColId::slot`] order when solved to optimality.
    pub values: Option<Vec<f64>>,
    /// `true` when stopped due to cooperative cancellation.
    pub cancelled: bool,
    /// Simplex pivot count spent.
    pub pivots: u64,
    /// Linear FTRAN touches accumulated.
    pub ftran: u64,
    /// Linear BTRAN touches accumulated.
    pub btran: u64,
    /// Basis update touches accumulated.
    pub update: u64,
}

impl AuxLpModel {
    /// Solves this auxiliary LP up to `max_pivots` honoring `cancel`.
    #[must_use]
    pub fn solve(&self, max_pivots: u32, cancel: Option<&clock::CancelToken>) -> AuxLpOutcome {
        let mut sub_sess = session::Session::new(
            Arc::clone(&self.model),
            simplex_policy::SimplexPolicy::default(),
        );
        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let mut cancelled = false;
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(max_pivots.max(1))))
            .with_bound(solve::Bound::Asked);

        let values = match sub_sess.solve_with_cancel(req, cancel_flag) {
            Ok(solve::Outcome::Optimal(view)) => Some(
                self.cols
                    .iter()
                    .map(|&sid| view.value(sid).unwrap_or(0.0))
                    .collect(),
            ),
            Ok(solve::Outcome::Unsolved(u)) if u.cause == solve::Cause::Cancelled => {
                cancelled = true;
                None
            }
            _ => None,
        };

        let counters = sub_sess.counters();

        AuxLpOutcome {
            values,
            cancelled,
            pivots: counters.pivots,
            ftran: counters.touched.linear.ftran,
            btran: counters.touched.linear.btran,
            update: counters.touched.linear.update,
        }
    }
}
