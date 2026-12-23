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

pub(crate) mod queue;

use crate::crossover;
use crate::policy;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Channel {
    arm: crossover::Crossover<RouteArm>,
    fill: FillDensity,
}

impl Channel {
    fn new(spec: crossover::Spec, arm: RouteArm, fill: FillDensity) -> Channel {
        Channel {
            arm: crossover::Crossover::new(spec, arm),
            fill,
        }
    }

    fn route(self, hypersparsity: policy::Hypersparsity) -> Route {
        if hypersparsity == policy::Hypersparsity::Off {
            return Route::Sweep(self.fill.mode());
        }
        match self.arm.active() {
            RouteArm::Reach => Route::Reach,
            RouteArm::Walk => Route::Walk,
            RouteArm::Sweep => Route::Sweep(self.fill.mode()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Channels {
    ftran_entering: Channel,
    ftran_edge: Channel,
    ftran_moved: Channel,
    btran: Channel,
    recompute_ftran: Channel,
    recompute_btran: Channel,
}

impl Channels {
    fn of(&self, purpose: Purpose) -> &Channel {
        match purpose {
            Purpose::Entering => &self.ftran_entering,
            Purpose::Edge => &self.ftran_edge,
            Purpose::Moved => &self.ftran_moved,
            Purpose::Unit | Purpose::Tableau | Purpose::Sample => &self.btran,
            Purpose::Primal => &self.recompute_ftran,
            Purpose::Dual => &self.recompute_btran,
        }
    }

    fn steering_mut(&mut self, purpose: Purpose) -> Option<&mut Channel> {
        match purpose {
            Purpose::Entering => Some(&mut self.ftran_entering),
            Purpose::Edge => Some(&mut self.ftran_edge),
            Purpose::Moved => Some(&mut self.ftran_moved),
            Purpose::Unit => Some(&mut self.btran),
            Purpose::Primal => Some(&mut self.recompute_ftran),
            Purpose::Dual => Some(&mut self.recompute_btran),
            Purpose::Tableau | Purpose::Sample => None,
        }
    }
}

/// FTRAN and BTRAN empirical route controllers separated by solve kind (pivot vs. from-scratch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Density {
    rows: u32,
    hypersparsity: policy::Hypersparsity,
    channels: Channels,
    seeded: Seeded,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Seeded {
    #[default]
    Initial,
    ByFactor,
}

impl Density {
    pub(crate) fn new(rows: u32, hypersparsity: policy::Hypersparsity) -> Density {
        Density {
            rows,
            hypersparsity,
            channels: Channels {
                ftran_entering: Channel::new(PIVOT_ROUTE_SPEC, RouteArm::Walk, FillDensity::Sparse),
                ftran_edge: Channel::new(PIVOT_ROUTE_SPEC, RouteArm::Walk, FillDensity::Sparse),
                ftran_moved: Channel::new(PIVOT_ROUTE_SPEC, RouteArm::Walk, FillDensity::Sparse),
                btran: Channel::new(PIVOT_ROUTE_SPEC, RouteArm::Walk, FillDensity::Sparse),
                recompute_ftran: Channel::new(
                    RECOMPUTE_ROUTE_SPEC,
                    RouteArm::Sweep,
                    FillDensity::Dense,
                ),
                recompute_btran: Channel::new(
                    RECOMPUTE_ROUTE_SPEC,
                    RouteArm::Sweep,
                    FillDensity::Dense,
                ),
            },
            seeded: Seeded::Initial,
        }
    }

    pub(crate) fn resize(&mut self, rows: u32) {
        self.rows = rows;
    }

    pub(crate) fn carry(&mut self, old: &Density) {
        self.channels = old.channels;
        self.seeded = old.seeded;
    }

    /// Captures the empirical route crossover arms, fill densities, and initial seeding state.
    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            channels: self.channels,
            seeded: self.seeded,
        }
    }

    /// Restores the empirical route crossover arms, fill densities, and initial seeding state.
    pub(crate) fn restore(&mut self, snapshot: &Snapshot) {
        if self.hypersparsity == policy::Hypersparsity::Off {
            return;
        }
        self.channels = snapshot.channels;
        self.seeded = snapshot.seeded;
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
            self.channels.ftran_entering.arm.reseed(RouteArm::Sweep);
            self.channels.ftran_edge.arm.reseed(RouteArm::Sweep);
            self.channels.ftran_moved.arm.reseed(RouteArm::Sweep);
            self.channels.btran.arm.reseed(RouteArm::Sweep);
            self.channels.recompute_ftran.arm.reseed(RouteArm::Sweep);
            self.channels.recompute_btran.arm.reseed(RouteArm::Sweep);
        } else {
            self.channels.ftran_entering.arm.reseed(RouteArm::Walk);
            self.channels.ftran_edge.arm.reseed(RouteArm::Walk);
            self.channels.ftran_moved.arm.reseed(RouteArm::Walk);
            self.channels.btran.arm.reseed(RouteArm::Walk);
            if nnz < rows_u128.saturating_mul(8) {
                self.channels.recompute_ftran.arm.reseed(RouteArm::Walk);
                self.channels.recompute_btran.arm.reseed(RouteArm::Walk);
                self.channels.recompute_ftran.fill = FillDensity::Sparse;
                self.channels.recompute_btran.fill = FillDensity::Sparse;
            }
        }
    }

    pub(crate) fn route(&self, purpose: Purpose) -> Route {
        self.channels.of(purpose).route(self.hypersparsity)
    }

    pub(crate) fn solved(
        &mut self,
        purpose: Purpose,
        count: usize,
        touched: u64,
        input_index: scattered::Index,
    ) {
        self.solved_on(purpose, count, touched, self.rows, input_index);
    }

    pub(crate) fn solved_on(
        &mut self,
        purpose: Purpose,
        count: usize,
        touched: u64,
        rows: u32,
        input_index: scattered::Index,
    ) {
        if !purpose.steers() {
            return;
        }
        let fill = FillDensity::from_count(count, rows);
        let Some(channel) = self.channels.steering_mut(purpose) else {
            return;
        };
        channel.fill = fill;
        if self.hypersparsity == policy::Hypersparsity::Off {
            return;
        }
        let executed = match channel.arm.active() {
            RouteArm::Walk if input_index == scattered::Index::Lost => RouteArm::Sweep,
            active => active,
        };
        let obs = crossover::Observation {
            work: touched,
            steps: 1,
        };
        let next = channel.arm.observe_arm(executed, obs);
        let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
        let rows_u64 = u64::from(rows.max(1));
        match next {
            RouteArm::Reach if count_u64.saturating_mul(8) >= rows_u64 => {
                channel.arm.defer_probe();
            }
            RouteArm::Sweep if count_u64.saturating_mul(8) < rows_u64 => {
                channel.arm.defer_probe();
            }
            _ => {}
        }
    }
}

/// Traversal strategy for one stage of a factor solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Sweep(scattered::Mode),
    Walk,
    Reach,
}

/// Opaque snapshot of the FTRAN and BTRAN empirical route crossover controllers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    channels: Channels,
    seeded: Seeded,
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
    use crate::factor::route;
    use crate::policy;
    use crate::sparse::scattered;

    #[test]
    fn ftran_and_btran_crossover_arms_adapt_independently_and_defer() {
        let rows = 10_000_u32;
        let mut density = route::Density::new(rows, policy::Hypersparsity::On);
        assert_eq!(density.route(route::Purpose::Entering), route::Route::Walk);
        assert_eq!(density.route(route::Purpose::Unit), route::Route::Walk);

        // Ultra-hypersparse BTRAN (`count * 64 < rows`, tiny work under `Reach`) switches BTRAN
        // to `Reach` after `Walk` probes both `Sweep` (expensive full scan) and `Reach` (cheaper
        // DFS), while leaving FTRAN on `Walk`.
        for _ in 0..300 {
            let btran_work = match density.route(route::Purpose::Unit) {
                route::Route::Sweep(_) => 10_000,
                route::Route::Walk => 40,
                route::Route::Reach => 10,
            };
            density.solved(
                route::Purpose::Unit,
                10,
                btran_work,
                scattered::Index::Exact,
            );
        }
        assert_eq!(density.route(route::Purpose::Unit), route::Route::Reach);
        assert_eq!(density.route(route::Purpose::Entering), route::Route::Walk);

        // Dense FTRAN (`count * 8 >= rows`) transitions FTRAN to `Sweep(Dense)` while BTRAN
        // independently keeps `Reach`.
        for _ in 0..300 {
            let ftran_work = match density.route(route::Purpose::Entering) {
                route::Route::Sweep(_) => 8_000,
                route::Route::Walk | route::Route::Reach => 12_000,
            };
            density.solved(
                route::Purpose::Entering,
                6_000,
                ftran_work,
                scattered::Index::Exact,
            );
        }
        assert_eq!(
            density.route(route::Purpose::Entering),
            route::Route::Sweep(scattered::Mode::Dense)
        );
        assert_eq!(density.route(route::Purpose::Unit), route::Route::Reach);

        // Hyper-sparse ~3.6% fill (`count * 8 < rows`) still allows switching to `Reach`,
        // while denser vectors (`count * 8 >= rows`) defer switching away from `Walk` to `Reach`.
        let mut reachable = route::Density::new(rows, policy::Hypersparsity::On);
        for _ in 0..300 {
            let btran_work = match reachable.route(route::Purpose::Unit) {
                route::Route::Sweep(_) => 10_000,
                route::Route::Walk => 400,
                route::Route::Reach => 250,
            };
            reachable.solved(
                route::Purpose::Unit,
                360,
                btran_work,
                scattered::Index::Exact,
            );
        }
        assert_eq!(reachable.route(route::Purpose::Unit), route::Route::Reach);

        let mut deferred = route::Density::new(rows, policy::Hypersparsity::On);
        for _ in 0..160 {
            deferred.solved(route::Purpose::Unit, 1_500, 1_500, scattered::Index::Exact);
        }
        assert_ne!(deferred.route(route::Purpose::Unit), route::Route::Reach);

        // `Purpose::Edge` and `Purpose::Entering` keep independent channels so dense `Edge`
        // solves do not push sparse `Entering` solves into `Sweep`.
        let mut split = route::Density::new(rows, policy::Hypersparsity::On);
        for _ in 0..300 {
            let edge_work = match split.route(route::Purpose::Edge) {
                route::Route::Sweep(_) => 8_000,
                route::Route::Walk | route::Route::Reach => 12_000,
            };
            split.solved(
                route::Purpose::Edge,
                6_000,
                edge_work,
                scattered::Index::Exact,
            );
        }
        assert_eq!(
            split.route(route::Purpose::Edge),
            route::Route::Sweep(scattered::Mode::Dense)
        );
        assert_eq!(split.route(route::Purpose::Entering), route::Route::Walk);

        // `Hypersparsity::Off` always sweeps directly without using `Reach`/`Walk`.
        let off = route::Density::new(rows, policy::Hypersparsity::Off);
        assert_eq!(
            off.route(route::Purpose::Entering),
            route::Route::Sweep(scattered::Mode::Sparse)
        );
        assert_eq!(
            off.route(route::Purpose::Unit),
            route::Route::Sweep(scattered::Mode::Sparse)
        );
    }
}
