//! Solve route chosen by prefix-deterministic empirical crossover and leading-row extent.
//!
//! Separate FTRAN and BTRAN [`crossover::Crossover`] controllers select among `Reach`, `Walk`, and
//! `Sweep`, seeded by factor fill density and steered solely by measured `(touched +
//! scanned_entries)` work on steering solves so diagnostic and tableau reads never alter future
//! pivot routes.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and
//!   how to exploit it. Computational Optimization and Applications 32(3):259-283.

use crate::crossover;
use crate::engine::settings;
use crate::sparse::scattered;

const PIVOT_ROUTE_SPEC: crossover::Spec = crossover::Spec {
    probe_steps: 4,
    hold_steps: 64,
    max_hold_steps: 16_384,
    ewma_shift: 2,
    margin_num: 85,
    margin_den: 100,
};

const RECOMPUTE_ROUTE_SPEC: crossover::Spec = crossover::Spec {
    probe_steps: 2,
    hold_steps: 4,
    max_hold_steps: 32,
    ewma_shift: 1,
    margin_num: 85,
    margin_den: 100,
};

/// Candidate factor solve traversal arm selected by [`crossover::Crossover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RouteArm {
    Reach,
    Walk,
    Sweep,
}

impl crossover::Arm for RouteArm {
    const ALL: &'static [Self] = &[RouteArm::Reach, RouteArm::Walk, RouteArm::Sweep];

    fn slot(self) -> usize {
        match self {
            RouteArm::Reach => 0,
            RouteArm::Walk => 1,
            RouteArm::Sweep => 2,
        }
    }
}

/// Whether the latest solve for a route group filled enough rows to prefer dense scattered scans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FillDensity {
    #[default]
    Sparse,
    Dense,
}

impl FillDensity {
    fn from_count(count: usize, rows: u32) -> FillDensity {
        let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
        if rows > 0 && count_u64.saturating_mul(2) >= u64::from(rows) {
            FillDensity::Dense
        } else {
            FillDensity::Sparse
        }
    }

    fn mode(self) -> scattered::Mode {
        match self {
            FillDensity::Sparse => scattered::Mode::Sparse,
            FillDensity::Dense => scattered::Mode::Dense,
        }
    }
}

/// FTRAN and BTRAN empirical route controllers separated by solve kind (pivot vs. from-scratch).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Density {
    rows: u32,
    hypersparsity: settings::Hypersparsity,
    ftran: crossover::Crossover<RouteArm>,
    btran: crossover::Crossover<RouteArm>,
    recompute_ftran: crossover::Crossover<RouteArm>,
    recompute_btran: crossover::Crossover<RouteArm>,
    ftran_fill: FillDensity,
    btran_fill: FillDensity,
    recompute_ftran_fill: FillDensity,
    recompute_btran_fill: FillDensity,
    seeded: Seeded,
    #[cfg(test)]
    forced: Option<ForcedRoute>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Seeded {
    #[default]
    Initial,
    ByFactor,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForcedRoute {
    Reach,
    Walk,
    DenseSweep,
}

impl Density {
    pub(crate) fn new(rows: u32, hypersparsity: settings::Hypersparsity) -> Density {
        Density {
            rows,
            hypersparsity,
            ftran: crossover::Crossover::new(PIVOT_ROUTE_SPEC, RouteArm::Walk),
            btran: crossover::Crossover::new(PIVOT_ROUTE_SPEC, RouteArm::Walk),
            recompute_ftran: crossover::Crossover::new(RECOMPUTE_ROUTE_SPEC, RouteArm::Sweep),
            recompute_btran: crossover::Crossover::new(RECOMPUTE_ROUTE_SPEC, RouteArm::Sweep),
            ftran_fill: FillDensity::Sparse,
            btran_fill: FillDensity::Sparse,
            recompute_ftran_fill: FillDensity::Dense,
            recompute_btran_fill: FillDensity::Dense,
            seeded: Seeded::Initial,
            #[cfg(test)]
            forced: None,
        }
    }

    pub(crate) fn resize(&mut self, rows: u32) {
        self.rows = rows;
    }

    pub(crate) fn carry(&mut self, old: &Density) {
        self.ftran = old.ftran;
        self.btran = old.btran;
        self.recompute_ftran = old.recompute_ftran;
        self.recompute_btran = old.recompute_btran;
        self.ftran_fill = old.ftran_fill;
        self.btran_fill = old.btran_fill;
        self.recompute_ftran_fill = old.recompute_ftran_fill;
        self.recompute_btran_fill = old.recompute_btran_fill;
        self.seeded = old.seeded;
    }

    /// Seeds step-0 arms from the initial factor fill density before any solves run.
    pub(crate) fn seed_from_factor(&mut self, factor_nonzeros: usize, rows: u32) {
        if self.seeded == Seeded::ByFactor || rows == 0 {
            return;
        }
        self.seeded = Seeded::ByFactor;
        let nnz = u128::from(u64::try_from(factor_nonzeros).unwrap_or(u64::MAX));
        let rows_u128 = u128::from(rows);
        let rows_sq = rows_u128.saturating_mul(rows_u128);
        if nnz.saturating_mul(4) >= rows_sq {
            self.ftran.reseed(RouteArm::Sweep);
            self.btran.reseed(RouteArm::Sweep);
            self.recompute_ftran.reseed(RouteArm::Sweep);
            self.recompute_btran.reseed(RouteArm::Sweep);
        } else {
            self.ftran.reseed(RouteArm::Walk);
            self.btran.reseed(RouteArm::Walk);
            if nnz < rows_u128.saturating_mul(8) {
                self.recompute_ftran.reseed(RouteArm::Walk);
                self.recompute_btran.reseed(RouteArm::Walk);
                self.recompute_ftran_fill = FillDensity::Sparse;
                self.recompute_btran_fill = FillDensity::Sparse;
            }
        }
    }

    pub(crate) fn route(&self, purpose: Purpose) -> Route {
        #[cfg(test)]
        if let Some(forced) = self.forced {
            return match (forced, self.hypersparsity) {
                (ForcedRoute::Reach, settings::Hypersparsity::On) => Route::Reach,
                (ForcedRoute::Walk, settings::Hypersparsity::On) => Route::Walk,
                (ForcedRoute::Reach | ForcedRoute::Walk, settings::Hypersparsity::Off) => {
                    Route::Sweep(scattered::Mode::Sparse)
                }
                (ForcedRoute::DenseSweep, _) => Route::Sweep(scattered::Mode::Dense),
            };
        }

        let (arm, fill) = match purpose {
            Purpose::Entering | Purpose::Edge | Purpose::Moved => {
                (self.ftran.active(), self.ftran_fill)
            }
            Purpose::Unit | Purpose::Tableau | Purpose::Sample => {
                (self.btran.active(), self.btran_fill)
            }
            Purpose::Primal => (self.recompute_ftran.active(), self.recompute_ftran_fill),
            Purpose::Dual => (self.recompute_btran.active(), self.recompute_btran_fill),
        };
        if self.hypersparsity == settings::Hypersparsity::Off {
            return Route::Sweep(fill.mode());
        }
        match arm {
            RouteArm::Reach => Route::Reach,
            RouteArm::Walk => Route::Walk,
            RouteArm::Sweep => Route::Sweep(scattered::Mode::Dense),
        }
    }

    pub(crate) fn solved(
        &mut self,
        purpose: Purpose,
        count: usize,
        touched: u64,
        exact_input: bool,
    ) {
        self.solved_on(purpose, count, touched, self.rows, exact_input);
    }

    pub(crate) fn solved_on(
        &mut self,
        purpose: Purpose,
        count: usize,
        touched: u64,
        rows: u32,
        exact_input: bool,
    ) {
        if !purpose.steers() {
            return;
        }
        let fill = FillDensity::from_count(count, rows);
        let (ctrl, fill_slot) = match purpose {
            Purpose::Entering | Purpose::Edge | Purpose::Moved => {
                (&mut self.ftran, &mut self.ftran_fill)
            }
            Purpose::Unit => (&mut self.btran, &mut self.btran_fill),
            Purpose::Primal => (&mut self.recompute_ftran, &mut self.recompute_ftran_fill),
            Purpose::Dual => (&mut self.recompute_btran, &mut self.recompute_btran_fill),
            Purpose::Tableau | Purpose::Sample => return,
        };
        *fill_slot = fill;
        if self.hypersparsity == settings::Hypersparsity::Off {
            return;
        }
        let executed = match ctrl.active() {
            RouteArm::Walk if !exact_input => RouteArm::Sweep,
            active => active,
        };
        // Link-chasing (`Walk`) and reach DFS (`Reach`) carry ~2x and ~3x per-entry
        // overhead vs contiguous `Sweep`, so scale work to compare true solve cost.
        let scaled_work = match executed {
            RouteArm::Sweep => touched,
            RouteArm::Walk => touched.saturating_mul(2),
            RouteArm::Reach => touched.saturating_mul(3),
        };
        let obs = crossover::Observation {
            work: scaled_work,
            steps: 1,
        };
        let next = ctrl.observe_arm(executed, obs);
        let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
        let rows_u64 = u64::from(rows.max(1));
        match next {
            RouteArm::Reach if count_u64.saturating_mul(64) >= rows_u64 => {
                ctrl.defer_probe();
            }
            RouteArm::Sweep if count_u64.saturating_mul(8) < rows_u64 => {
                ctrl.defer_probe();
            }
            _ => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn force(&mut self, density: f64) {
        self.forced = Some(if density < 0.05 {
            ForcedRoute::Reach
        } else if density < 0.50 {
            ForcedRoute::Walk
        } else {
            ForcedRoute::DenseSweep
        });
    }

    #[cfg(test)]
    pub(crate) fn force_hypersparsity(&mut self, hypersparsity: settings::Hypersparsity) {
        self.hypersparsity = hypersparsity;
    }
}

/// Traversal strategy for one stage of a factor solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Sweep(scattered::Mode),
    Walk,
    Reach,
}

impl Route {
    pub(crate) fn mode(self) -> scattered::Mode {
        match self {
            Route::Sweep(mode) => mode,
            Route::Walk | Route::Reach => scattered::Mode::Sparse,
        }
    }
}

/// Purpose of a factor solve; diagnostic/tableau purposes never steer future routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    /// `alpha_q = B^-1 a_q`, keeping the partially transformed spike for Forrest-Tomlin update.
    Entering,
    /// `tau = B^-1 rho_r` for the steepest-edge weight update.
    Edge,
    /// `B^-1 sum a_j dx_j` over moved nonbasics.
    Moved,
    /// `rho_r = B^-T e_r`.
    Unit,
    /// `rho_p = B^-T e_p` read through the tableau view (non-steering).
    Tableau,
    /// From-scratch primal recomputation and solve-error test.
    Primal,
    /// From-scratch dual recomputation.
    Dual,
    /// Diagnostic weight-error sample solve (non-steering).
    Sample,
}

impl Purpose {
    /// Whether the solve belongs to the solver path and steers route/amortisation accounts.
    pub(crate) fn steers(self) -> bool {
        match self {
            Purpose::Entering
            | Purpose::Edge
            | Purpose::Moved
            | Purpose::Unit
            | Purpose::Primal
            | Purpose::Dual => true,
            Purpose::Tableau | Purpose::Sample => false,
        }
    }
}

/// Row extent over which a factor counts its solves (`Whole` or `Leading(rows)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    Whole,
    Leading(u32),
}

impl Extent {
    /// Clamped row count covered by this extent.
    pub(crate) fn rows(self, rows: u32) -> u32 {
        match self {
            Extent::Whole => rows,
            Extent::Leading(leading) => leading.min(rows),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::settings;
    use crate::factor::route::{Density, Purpose, Route};
    use crate::sparse::scattered;

    #[test]
    fn ftran_and_btran_crossover_arms_adapt_independently_and_defer() {
        let rows = 10_000_u32;
        let mut density = Density::new(rows, settings::Hypersparsity::On);
        assert_eq!(density.route(Purpose::Entering), Route::Walk);
        assert_eq!(density.route(Purpose::Unit), Route::Walk);

        // Ultra-hypersparse BTRAN (`count * 64 < rows`, tiny work under `Reach`) switches BTRAN
        // to `Reach` after `Walk` probes both `Sweep` (expensive full scan) and `Reach` (cheaper
        // DFS), while leaving FTRAN on `Walk`.
        for _ in 0..300 {
            let btran_work = match density.route(Purpose::Unit) {
                Route::Sweep(_) => 10_000,
                Route::Walk => 40,
                Route::Reach => 10,
            };
            density.solved(Purpose::Unit, 10, btran_work, true);
        }
        assert_eq!(density.route(Purpose::Unit), Route::Reach);
        assert_eq!(density.route(Purpose::Entering), Route::Walk);

        // Dense FTRAN (`count * 8 >= rows`) transitions FTRAN to `Sweep(Dense)` while BTRAN
        // independently keeps `Reach`.
        for _ in 0..300 {
            let ftran_work = match density.route(Purpose::Entering) {
                Route::Sweep(_) => 8_000,
                Route::Walk | Route::Reach => 12_000,
            };
            density.solved(Purpose::Entering, 6_000, ftran_work, true);
        }
        assert_eq!(
            density.route(Purpose::Entering),
            Route::Sweep(scattered::Mode::Dense)
        );
        assert_eq!(density.route(Purpose::Unit), Route::Reach);

        // `count * 64 >= rows` defers switching away from `Walk` to `Reach`.
        let mut deferred = Density::new(rows, settings::Hypersparsity::On);
        for _ in 0..160 {
            deferred.solved(Purpose::Unit, 500, 500, true);
        }
        assert_ne!(deferred.route(Purpose::Unit), Route::Reach);

        // `Hypersparsity::Off` always sweeps directly without using `Reach`/`Walk`.
        let off = Density::new(rows, settings::Hypersparsity::Off);
        assert_eq!(
            off.route(Purpose::Entering),
            Route::Sweep(scattered::Mode::Sparse)
        );
        assert_eq!(
            off.route(Purpose::Unit),
            Route::Sweep(scattered::Mode::Sparse)
        );
    }
}
