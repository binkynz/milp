//! Solve route chosen by running density and leading-row extent.
//!
//! Densities kept per solve purpose, so dense recomputations never push hypersparse pivots to the sweep; every route gives the same bits; `Extent::Leading` lets a batch-appended factor count solves on its leading rows.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.

use crate::engine::settings;
use crate::sparse::scattered;
use crate::tolerance;

// Running averages of how dense recent solve results were, one per purpose, which pick the next
// solve's mode among the routes the settings allow. A purpose's first solve takes the hypersparse
// route, and its result alone is the average it starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Density {
    rows: u32,
    averages: Averages,
    hypersparsity: settings::Hypersparsity,
}

impl Density {
    pub(crate) fn new(rows: u32, hypersparsity: settings::Hypersparsity) -> Density {
        Density {
            rows,
            averages: Averages::default(),
            hypersparsity,
        }
    }

    // The averages stay: a row more barely changes how dense the solves are.
    pub(crate) fn resize(&mut self, rows: u32) {
        self.rows = rows;
    }

    // An engine rebuilt on fewer rows: the averages stay, as they do when rows are added.
    pub(crate) fn carry(&mut self, old: &Density) {
        self.averages = old.averages;
    }

    pub(crate) fn route(&self, purpose: Purpose) -> Route {
        let density = self.averages.of(purpose).unwrap_or(0.0);

        const WALK_CROSSOVER_ROWS: u32 = 8_192;
        let on = self.hypersparsity == settings::Hypersparsity::On;
        if density < tolerance::HYPERSPARSE_DENSITY && on && self.rows > WALK_CROSSOVER_ROWS {
            Route::Reach
        } else if density < tolerance::SPARSE_DENSITY && on {
            Route::Walk
        } else if density < tolerance::SPARSE_DENSITY {
            Route::Sweep(scattered::Mode::Sparse)
        } else {
            Route::Sweep(scattered::Mode::Dense)
        }
    }

    pub(crate) fn solved(&mut self, purpose: Purpose, count: usize) {
        self.solved_on(purpose, count, self.rows);
    }

    // A solve's result of `count` entries on a factor counted as `rows` rows.
    pub(crate) fn solved_on(&mut self, purpose: Purpose, count: usize, rows: u32) {
        let latest = count as f64 / f64::from(rows.max(1));

        let memory = purpose.memory();

        let average = self.averages.of_mut(purpose);
        *average =
            Some(average.map_or(latest, |average| memory * average + (1.0 - memory) * latest));
    }

    #[cfg(test)]
    pub(crate) fn force(&mut self, density: f64) {
        self.averages = Averages::all(density);
    }

    #[cfg(test)]
    pub(crate) fn force_hypersparsity(&mut self, hypersparsity: settings::Hypersparsity) {
        self.hypersparsity = hypersparsity;
    }
}

// How one stage of a solve visits the factor: every pivot in order, recording its writes as the
// mode says; in the same order but only the pivots the tracked pattern holds as it grows, which
// skips the rows a sweep would only read zeros from; or only the pivots the right-hand side
// reaches, found before any arithmetic.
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

// What a solve is for. Each purpose keeps its own running density: the from-scratch
// recomputations solve dense right-hand sides, and folding them into the average the pivots'
// solves read would send hypersparse pivots down the sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    // α_q = B⁻¹a_q, whose partially transformed spike the update takes.
    Entering,
    // τ = B⁻¹ρ_r for the steepest-edge update.
    Edge,
    // B⁻¹ Σ a_j Δx_j over nonbasics that moved: a pivot's flips, or bounds changed between solves.
    Moved,
    // ρ_r = B⁻ᵀe_r.
    Unit,
    // ρ_p = B⁻ᵀe_p read through the tableau view. Folding these into the leaving row's average
    // would move the routes, and so the work, of every later pivot.
    Tableau,
    // x_B, and the solve-error test, from scratch.
    Primal,
    // y from scratch.
    Dual,
    // ρ_p = B⁻ᵀe_p for a position the weight-error sample picked. A measurement: its work is
    // diagnostic, and its own average keeps it from moving any other solve's route.
    Sample,
}

impl Purpose {
    // Whether the solve is one of the path's own, which the amortised trigger counts. The
    // tableau view's reads and the sample are not, so that reading them changes no later pivot.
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

    // How much of its running density a solve keeps from before its latest result. Pivots
    // solve thousands of times a node and average over many; a recomputation runs a few times a
    // solve, so its last result says most about its next.
    fn memory(self) -> f64 {
        match self {
            Purpose::Entering
            | Purpose::Edge
            | Purpose::Moved
            | Purpose::Unit
            | Purpose::Tableau
            | Purpose::Sample => 0.9,
            Purpose::Primal | Purpose::Dual => 0.5,
        }
    }
}

// The rows a factor's solves count themselves on. `Whole` is every row it has. `Leading(rows)`
// is its first `rows` rows only, for a factor whose later rows are logicals pivoted on
// themselves that no solve reads: a sweep over U skips them, a walk's queue and L's walk are
// sized by `rows`, and the running densities divide by `rows`, so the work counted and the
// routes chosen after are those of the factor of the leading rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    Whole,
    Leading(u32),
}

impl Extent {
    // The rows counted on, of a factor of `rows` rows.
    pub(crate) fn rows(self, rows: u32) -> u32 {
        match self {
            Extent::Whole => rows,
            Extent::Leading(leading) => leading.min(rows),
        }
    }
}

// One running density per purpose, none until that purpose's first solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Averages {
    entering: Option<f64>,
    edge: Option<f64>,
    moved: Option<f64>,
    unit: Option<f64>,
    tableau: Option<f64>,
    primal: Option<f64>,
    dual: Option<f64>,
    sample: Option<f64>,
}

impl Averages {
    fn of(&self, purpose: Purpose) -> Option<f64> {
        match purpose {
            Purpose::Entering => self.entering,
            Purpose::Edge => self.edge,
            Purpose::Moved => self.moved,
            Purpose::Unit => self.unit,
            Purpose::Tableau => self.tableau,
            Purpose::Primal => self.primal,
            Purpose::Dual => self.dual,
            Purpose::Sample => self.sample,
        }
    }

    fn of_mut(&mut self, purpose: Purpose) -> &mut Option<f64> {
        match purpose {
            Purpose::Entering => &mut self.entering,
            Purpose::Edge => &mut self.edge,
            Purpose::Moved => &mut self.moved,
            Purpose::Unit => &mut self.unit,
            Purpose::Tableau => &mut self.tableau,
            Purpose::Primal => &mut self.primal,
            Purpose::Dual => &mut self.dual,
            Purpose::Sample => &mut self.sample,
        }
    }

    #[cfg(test)]
    fn all(density: f64) -> Averages {
        Averages {
            entering: Some(density),
            edge: Some(density),
            moved: Some(density),
            unit: Some(density),
            tableau: Some(density),
            primal: Some(density),
            dual: Some(density),
            sample: Some(density),
        }
    }
}
