//! Touched-entry accounts, solve-purpose splits, and per-pivot clock work deltas.

use std::fmt;

use crate::bound::effort;
use crate::counter::diagnostics as counter_diag;
use crate::factor::route;

/// BTRAN touched-entry counts split by solve purpose; parts sum to
/// [`LinearTouched::btran`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Btran {
    /// Leaving-row solves (`B^{-T} e_r`) and exact steepest-edge reweighing solves.
    pub unit: u64,
    /// Rows computed through [`crate::solve::tableau::Tableau`].
    pub tableau: u64,
    /// From-scratch dual vector `y` computations.
    pub dual: u64,
}

impl Btran {
    fn absorb(&mut self, other: Btran) {
        self.unit = self.unit.saturating_add(other.unit);
        self.tableau = self.tableau.saturating_add(other.tableau);
        self.dual = self.dual.saturating_add(other.dual);
    }
}

/// FTRAN touched-entry counts split by solve purpose; parts sum to
/// [`LinearTouched::ftran`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ftran {
    /// Entering-column solves (`B^{-1} a_q`).
    pub entering: u64,
    /// Steepest-edge update solves (`B^{-1} rho_r`).
    pub edge: u64,
    /// Updates for bound flips and moved nonbasic bounds between solves.
    pub moved: u64,
    /// From-scratch primal vector `x_B` computations and solve-error checks.
    pub primal: u64,
}

impl Ftran {
    fn absorb(&mut self, other: Ftran) {
        self.entering = self.entering.saturating_add(other.entering);
        self.edge = self.edge.saturating_add(other.edge);
        self.moved = self.moved.saturating_add(other.moved);
        self.primal = self.primal.saturating_add(other.primal);
    }
}

/// Splits of [`LinearTouched::ftran`] and [`LinearTouched::btran`] by solve purpose.
///
/// Each component is already included in its parent total.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Purposes {
    /// Breakdown of FTRAN solves by purpose.
    pub ftran: Ftran,
    /// Breakdown of BTRAN solves by purpose.
    pub btran: Btran,
}

impl Purposes {
    pub(crate) fn absorb(&mut self, other: Purposes) {
        self.ftran.absorb(other.ftran);
        self.btran.absorb(other.btran);
    }

    // A solve's work under the part its purpose names. A sampled measurement is no part of any
    // total and is never charged here.
    pub(crate) fn charge(&mut self, purpose: route::Purpose, work: u64) {
        let part = match purpose {
            route::Purpose::Entering => &mut self.ftran.entering,
            route::Purpose::Edge => &mut self.ftran.edge,
            route::Purpose::Moved => &mut self.ftran.moved,
            route::Purpose::Primal => &mut self.ftran.primal,
            route::Purpose::Unit => &mut self.btran.unit,
            route::Purpose::Tableau => &mut self.btran.tableau,
            route::Purpose::Dual => &mut self.btran.dual,
            route::Purpose::Sample => return,
        };
        *part = part.saturating_add(work);
    }
}

/// Deterministic work counters measuring entries, lines, and exact arithmetic operations touched
/// by solver operations without consulting a wall clock.
#[non_exhaustive]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Touched {
    /// Linear-algebra solves, pricing, CHUZR, Markowitz search, LU builds, and updates.
    pub linear: LinearTouched,
    /// From-scratch passes and LU elimination/replacement entry counts.
    pub passes: PassTouched,
    /// Exact arithmetic operation counts in 384-bit free-column corrections.
    pub correction: WidthTouched,
    /// Exact arithmetic operation counts in 3,584-bit widened free-column corrections.
    pub widened: WidthTouched,
    /// Exact operation counts spent in [`crate::session::Session::root_bound`] shifts.
    pub root: RootTouched,
}

/// Linear-algebra, pricing, selection, factorization, and pivot-update entry counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearTouched {
    /// Total entries touched in FTRAN solves (`B^{-1} a`); broken down in `by_purpose.ftran`.
    pub ftran: u64,
    /// Total entries touched in BTRAN solves (`B^{-T} r`); broken down in `by_purpose.btran`.
    pub btran: u64,
    /// Total nonzeros touched while pricing pivot rows and tableau rows.
    pub price: u64,
    /// Total entries scanned or heap operations performed during leaving-row selection (CHUZR).
    pub chuzr: u64,
    /// Entries and lines inspected by Markowitz pivot searches during LU factorization.
    pub kernel: u64,
    /// Rows plus nonzeros of `L` and `U` built during LU factorizations.
    pub factor: u64,
    /// Entries read or written by per-pivot updates (ratio test, steepest-edge weights, primal
    /// and dual updates, leaving-row refresh, and Devex framework upkeep).
    pub update: u64,
    /// Breakdown of `ftran` and `btran` by solve purpose (already included in the totals above).
    pub by_purpose: Purposes,
}

/// From-scratch pass and LU elimination/replacement counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassTouched {
    /// Variables and nonzeros swept by from-scratch passes (recomputation, checks, flips,
    /// feasibility, perturbation, exact bound passes, and correction bookkeeping).
    pub recomputed: u64,
    /// Subset of `recomputed` spent sweeping the working objective.
    pub objective: u64,
    /// Subset of `recomputed` spent sweeping rows, columns, and nonzeros for exact bound
    /// evaluation.
    pub bound: u64,
    /// Entries read or written by LU Gaussian elimination steps beyond what was built into `L`/`U`.
    pub eliminated: u64,
    /// Entries read or written during Forrest–Tomlin row-eta replacements.
    pub replaced: u64,
}

/// Exact arithmetic operation counts for one integer width in free-column corrections.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WidthTouched {
    /// Dense kernel elimination steps executed in free-column corrections.
    pub kernel: u64,
    /// Exact fraction reductions/divisions executed in free-column corrections.
    pub fraction: u64,
    /// Exact integer entry operations executed in free-column corrections.
    pub integer: u64,
}

/// Root-bound interior-verification, projection, and shift operation counts in [`Touched`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootTouched {
    /// Exact operations spent verifying an interior dual point for [`crate::session::Session::root_bound`].
    pub verified: u64,
    /// Exact operations spent projecting free columns during [`crate::session::Session::root_bound`].
    pub projected: u64,
    /// Exact operations spent shifting multipliers and summing the bound in
    /// [`crate::session::Session::root_bound`].
    pub shifted: u64,
}

impl WidthTouched {
    pub(super) fn add(&mut self, ops: effort::WidthOps) {
        self.kernel = self.kernel.saturating_add(ops.kernel);
        self.fraction = self.fraction.saturating_add(ops.fraction);
        self.integer = self.integer.saturating_add(ops.integer);
    }

    fn absorb(&mut self, other: WidthTouched) {
        self.kernel = self.kernel.saturating_add(other.kernel);
        self.fraction = self.fraction.saturating_add(other.fraction);
        self.integer = self.integer.saturating_add(other.integer);
    }
}

impl LinearTouched {
    /// Returns the saturating sum `ftran + btran + price` covering linear-algebra solve work.
    pub fn solves(&self) -> u64 {
        self.ftran
            .saturating_add(self.btran)
            .saturating_add(self.price)
    }

    fn absorb(&mut self, other: LinearTouched) {
        self.ftran = self.ftran.saturating_add(other.ftran);
        self.btran = self.btran.saturating_add(other.btran);
        self.price = self.price.saturating_add(other.price);
        self.chuzr = self.chuzr.saturating_add(other.chuzr);
        self.kernel = self.kernel.saturating_add(other.kernel);
        self.factor = self.factor.saturating_add(other.factor);
        self.update = self.update.saturating_add(other.update);
        self.by_purpose.absorb(other.by_purpose);
    }
}

impl PassTouched {
    fn absorb(&mut self, other: PassTouched) {
        self.recomputed = self.recomputed.saturating_add(other.recomputed);
        self.objective = self.objective.saturating_add(other.objective);
        self.bound = self.bound.saturating_add(other.bound);
        self.eliminated = self.eliminated.saturating_add(other.eliminated);
        self.replaced = self.replaced.saturating_add(other.replaced);
    }
}

impl RootTouched {
    fn absorb(&mut self, other: RootTouched) {
        self.verified = self.verified.saturating_add(other.verified);
        self.projected = self.projected.saturating_add(other.projected);
        self.shifted = self.shifted.saturating_add(other.shifted);
    }
}

impl Touched {
    // The factorisations', the eliminations', the replacements' and the updates' entries among
    // what the solves measured of themselves, read from the same drain, so the counts are the
    // measurements' own.
    pub(crate) fn diagnosed(diagnostics: &counter_diag::Diagnostics) -> Touched {
        Touched {
            linear: LinearTouched {
                factor: diagnostics.algebra.factor,
                update: [
                    diagnostics.algebra.chuzc,
                    diagnostics.pricing.dse_update,
                    diagnostics.algebra.primal_update,
                    diagnostics.algebra.dual_update,
                    diagnostics.pricing.refresh,
                    diagnostics.devex.devex,
                ]
                .into_iter()
                .fold(0, u64::saturating_add),
                ..LinearTouched::default()
            },
            passes: PassTouched {
                eliminated: diagnostics.algebra.eliminated,
                replaced: diagnostics.algebra.replaced,
                ..PassTouched::default()
            },
            ..Touched::default()
        }
    }

    pub(crate) fn absorb(&mut self, other: Touched) {
        self.linear.absorb(other.linear);
        self.passes.absorb(other.passes);
        self.correction.absorb(other.correction);
        self.widened.absorb(other.widened);
        self.root.absorb(other.root);
    }

    /// Returns the saturating sum `ftran + btran + price` covering linear-algebra solve work.
    pub fn solves(&self) -> u64 {
        self.linear.solves()
    }
}

/// Scalar work deltas extracted per pivot for [`milp_core::clock::DetClock`] metering without
/// allocating or absorbing observational histograms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClockWorkDeltas {
    pub(crate) factor: u64,
    pub(crate) eliminated: u64,
    pub(crate) replaced: u64,
    pub(crate) chuzc: u64,
    pub(crate) dse_update: u64,
    pub(crate) primal_update: u64,
    pub(crate) dual_update: u64,
    pub(crate) refresh: u64,
    pub(crate) devex: u64,
}

impl ClockWorkDeltas {
    pub(crate) fn absorb(&mut self, other: ClockWorkDeltas) {
        self.factor = self.factor.saturating_add(other.factor);
        self.eliminated = self.eliminated.saturating_add(other.eliminated);
        self.replaced = self.replaced.saturating_add(other.replaced);
        self.chuzc = self.chuzc.saturating_add(other.chuzc);
        self.dse_update = self.dse_update.saturating_add(other.dse_update);
        self.primal_update = self.primal_update.saturating_add(other.primal_update);
        self.dual_update = self.dual_update.saturating_add(other.dual_update);
        self.refresh = self.refresh.saturating_add(other.refresh);
        self.devex = self.devex.saturating_add(other.devex);
    }

    pub(crate) fn factor_ops(&self) -> u64 {
        self.factor
            .saturating_add(self.eliminated)
            .saturating_add(self.replaced)
    }

    pub(crate) fn update_ops(&self) -> u64 {
        self.chuzc
            .saturating_add(self.dse_update)
            .saturating_add(self.primal_update)
            .saturating_add(self.dual_update)
            .saturating_add(self.refresh)
            .saturating_add(self.devex)
    }

    /// The entries under the session counters that total them.
    pub(crate) fn counted(&self) -> Touched {
        Touched {
            linear: LinearTouched {
                factor: self.factor,
                update: self.update_ops(),
                ..LinearTouched::default()
            },
            passes: PassTouched {
                eliminated: self.eliminated,
                replaced: self.replaced,
                ..PassTouched::default()
            },
            ..Touched::default()
        }
    }

    pub(crate) fn apply_to_diagnostics(&self, diagnostics: &mut counter_diag::Diagnostics) {
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut diagnostics.algebra.factor, self.factor);
        add(&mut diagnostics.algebra.eliminated, self.eliminated);
        add(&mut diagnostics.algebra.replaced, self.replaced);
        add(&mut diagnostics.algebra.chuzc, self.chuzc);
        add(&mut diagnostics.pricing.dse_update, self.dse_update);
        add(&mut diagnostics.algebra.primal_update, self.primal_update);
        add(&mut diagnostics.algebra.dual_update, self.dual_update);
        add(&mut diagnostics.pricing.refresh, self.refresh);
        add(&mut diagnostics.devex.devex, self.devex);
    }
}

// Preserves the canonical printed order and layout across root and snapshot digests.
impl fmt::Debug for Touched {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = formatter.debug_struct("Touched");
        shown
            .field("ftran", &self.linear.ftran)
            .field("btran", &self.linear.btran)
            .field("price", &self.linear.price)
            .field("chuzr", &self.linear.chuzr)
            .field("kernel", &self.linear.kernel)
            .field("recomputed", &self.passes.recomputed)
            .field("objective", &self.passes.objective)
            .field("bound", &self.passes.bound)
            .field("factor", &self.linear.factor)
            .field("update", &self.linear.update)
            .field("eliminated", &self.passes.eliminated)
            .field("replaced", &self.passes.replaced)
            .field("corrected_kernel", &self.correction.kernel)
            .field("corrected_fraction", &self.correction.fraction)
            .field("corrected_integer", &self.correction.integer)
            .field("widened_kernel", &self.widened.kernel)
            .field("widened_fraction", &self.widened.fraction)
            .field("widened_integer", &self.widened.integer);
        if [self.root.verified, self.root.projected, self.root.shifted]
            .iter()
            .any(|&count| count != 0)
        {
            shown
                .field("verified", &self.root.verified)
                .field("projected", &self.root.projected)
                .field("shifted", &self.root.shifted);
        }
        shown.field("by_purpose", &self.linear.by_purpose).finish()
    }
}
