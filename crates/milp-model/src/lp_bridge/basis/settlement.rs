//! Settled auxiliary LP outcomes paired with basis snapshots for warm synchronization.

use milp_exact::value;
use milp_simplex::bound;

/// Terminal dual outcome carried by a settled auxiliary LP solve.
#[derive(Clone, Debug, PartialEq)]
pub enum SettledOutcome {
    /// Auxiliary LP reached an exact primal/dual optimum.
    Optimal {
        /// Exact safe dual lower bound, when reconstructed.
        safe_bound: Option<bound::Safe>,
        /// Floating-point primal objective summary for steering comparisons.
        objective_approx: f64,
        /// Column primal values in canonical index order `(slot, value)`.
        primal_values: Vec<(u32, f64)>,
    },
    /// Auxiliary LP proved exact dual infeasibility via verified Farkas margin.
    Infeasible {
        /// Exact positive infeasibility margin.
        margin: value::Value,
    },
    /// Auxiliary LP proved an exact cutoff exceedence.
    Cutoff {
        /// Exact safe cutoff lower bound.
        bound: bound::Safe,
    },
}

/// Settled auxiliary LP outcome paired with its basis snapshot so primary
/// synchronization never drops a proved auxiliary LP settlement.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct AuxSettlement {
    /// Proven terminal outcome from the auxiliary relaxation solve.
    pub outcome: SettledOutcome,
    /// Captured basis state enabling warm synchronization on primary workers.
    pub basis: super::BasisState,
    /// Deterministic sub-ticks expended settling the auxiliary worker.
    pub work_sub_ticks: u64,
}

impl AuxSettlement {
    /// Creates an [`AuxSettlement`] binding a settled outcome and basis state.
    #[must_use]
    pub const fn new(
        outcome: SettledOutcome,
        basis: super::BasisState,
        work_sub_ticks: u64,
    ) -> Self {
        Self {
            outcome,
            basis,
            work_sub_ticks,
        }
    }

    /// Always returns `true`, confirming this settlement carries a definitive
    /// proven relaxation result (`Optimal`, `Infeasible`, or `Cutoff`).
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        true
    }
}
