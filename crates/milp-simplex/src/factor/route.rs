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
use crate::index::{self, Key as _};
use crate::sparse::{bitmap, scattered};
use crate::{policy, session, slot};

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
            #[cfg(test)]
            forced: None,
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
        #[cfg(test)]
        if let Some(forced) = self.forced {
            return match (forced, self.hypersparsity) {
                (ForcedRoute::Reach, policy::Hypersparsity::On) => Route::Reach,
                (ForcedRoute::Walk, policy::Hypersparsity::On) => Route::Walk,
                (ForcedRoute::Reach | ForcedRoute::Walk, policy::Hypersparsity::Off) => {
                    Route::Sweep(scattered::Mode::Sparse)
                }
                (ForcedRoute::DenseSweep, _) => Route::Sweep(scattered::Mode::Dense),
            };
        }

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
    pub(crate) fn force_hypersparsity(&mut self, hypersparsity: policy::Hypersparsity) {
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

// The pivots a sparse right-hand side reaches through a factor's dependency graph, found by a
// breadth-first search, then put in the order the solve must visit them, each by its
// place in the factor's order. Sorting by that place, rather than taking the search's
// topological order, makes every value come out bit for bit as a full sweep would compute it.
// A reached row with no place pivots nothing the solve applies, so it is searched through but
// not listed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Reach {
    mark: index::Vec<slot::Row, u32>,
    generation: u32,
    #[cfg(test)]
    stack: Vec<(slot::Row, usize)>,
    bfs: Vec<slot::Row>,
    bfs_head: usize,
    found: Vec<u32>,
    order: bitmap::HierBitmap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueIndex {
    Flat,
    Summary,
}

// Slots waiting to be taken in one direction, one bit each, optionally indexed by a 2-level
// 64-ary summary bitmap once `active_len >= SUMMARY_MIN_WORDS` so popping across large sparse
// intervals skips up to 4,096 empty slots per step without burdening small L1-resident queues.
// A slot may only be added beyond the last one taken, which is where a triangular solve's writes
// land. A solve opens it and closes it again, keeping `words` and `summary` zeroed between solves.
#[derive(Clone, Debug, Eq)]
pub(crate) struct Queue {
    words: Vec<u64>,
    summary: Vec<u64>,
    index: QueueIndex,
    active_len: usize,
    #[cfg(test)]
    direction: Direction,
    // Window `[min_word..=max_word]` of words that may hold set bits; `min_word > max_word` when
    // empty, and `cursor` tracks the current word once popping begins.
    min_word: usize,
    max_word: usize,
    cursor: usize,
    started: bool,
    last: Option<u32>,
}

impl PartialEq for Queue {
    fn eq(&self, other: &Queue) -> bool {
        self.active_len == other.active_len
            && self.last == other.last
            && self.words.get(..self.active_len) == other.words.get(..other.active_len)
    }
}

// The order a reached set of pivots is worked through, by their place in the factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    Forward,
    Backward,
}

impl Reach {
    const MIN_HIER_PLACES: usize = 64;
    const SUMMARY_WORDS_PER_PLACE: usize = 2;

    pub(crate) fn new() -> Reach {
        Reach {
            mark: index::Vec::new(),
            generation: 0,
            #[cfg(test)]
            stack: Vec::new(),
            bfs: Vec::new(),
            bfs_head: 0,
            found: Vec::new(),
            order: bitmap::HierBitmap::default(),
        }
    }

    // As new, with a mark for each of `rows` rows.
    pub(crate) fn reset(&mut self, rows: u32) {
        self.mark.fill(rows, 0);
        self.generation = 0;
        self.bfs.clear();
        self.bfs_head = 0;
        self.found.clear();
        self.order.clear();
    }

    // Every mark cleared, as `reset` leaves them for the rows there are.
    pub(crate) fn rewind(&mut self) {
        self.reset(self.mark.count());
    }

    // Begins a slice-driven breadth-first exploration, clearing the previous result set.
    #[inline]
    pub(crate) fn start_explore(&mut self) {
        self.begin();
        self.found.clear();
        self.bfs.clear();
        self.bfs_head = 0;
    }

    // Marks `row` in the current exploration without enqueuing; false if already marked.
    #[inline]
    pub(crate) fn mark_row(&mut self, row: slot::Row) -> Result<bool, session::InvariantError> {
        let mark = self
            .mark
            .get_mut(row)
            .ok_or(session::InvariantError { at: "reach::visit" })?;
        if *mark == self.generation {
            return Ok(false);
        }
        *mark = self.generation;
        Ok(true)
    }

    // Marks `row` in the current exploration and enqueues it if not yet seen.
    #[inline]
    pub(crate) fn try_mark(&mut self, row: slot::Row) -> Result<bool, session::InvariantError> {
        if !self.mark_row(row)? {
            return Ok(false);
        }
        self.bfs.push(row);
        Ok(true)
    }

    // Enqueues a raw slot key into the breadth-first queue.
    #[inline]
    pub(crate) fn push_bfs_slot(&mut self, slot: usize) {
        self.bfs.push(slot::Row::from_slot(
            u32::try_from(slot).unwrap_or(u32::MAX),
        ));
    }

    // Records a reached factor-order slot for the row just marked.
    #[inline]
    pub(crate) fn record_place(&mut self, place: u32) {
        self.found.push(place);
    }

    // Next row to expand in the breadth-first exploration.
    #[inline]
    pub(crate) fn pop_row(&mut self) -> Option<slot::Row> {
        let Some(&row) = self.bfs.get(self.bfs_head) else {
            self.bfs.clear();
            self.bfs_head = 0;
            return None;
        };
        self.bfs_head += 1;
        Some(row)
    }

    // Next raw slot key from the breadth-first queue.
    #[inline]
    pub(crate) fn pop_bfs_slot(&mut self) -> Option<u32> {
        self.pop_row()
            .map(|row| u32::try_from(row.slot()).unwrap_or(u32::MAX))
    }

    // Returns the rows and edges visited. `neighbour(row, i)` is the row's i-th successor, None
    // past the last; `place` puts a row in the factor's order, None for a row that pivots nothing
    // the solve applies.
    #[cfg(test)]
    pub(crate) fn explore(
        &mut self,
        starts: impl Iterator<Item = slot::Row>,
        neighbour: impl Fn(slot::Row, usize) -> Result<Option<slot::Row>, session::InvariantError>,
        place: impl Fn(slot::Row) -> Result<Option<u32>, session::InvariantError>,
    ) -> Result<u64, session::InvariantError> {
        self.begin();
        self.found.clear();
        let mut visited: u64 = 0;

        for start in starts {
            if !self.visit(start, &place)? {
                continue;
            }
            self.stack.push((start, 0));

            while let Some(&(row, next)) = self.stack.last() {
                visited = visited.saturating_add(1);
                let Some(successor) = neighbour(row, next)? else {
                    self.stack.pop();
                    continue;
                };

                if let Some(top) = self.stack.last_mut() {
                    top.1 = next + 1;
                }
                if self.visit(successor, &place)? {
                    self.stack.push((successor, 0));
                }
            }
        }
        Ok(visited)
    }

    // Puts the places found in the direction's order. Each row has a place of its own, so the
    // order is the same however it is made: by a pass over a 2-level summary bitmap when enough
    // places exist relative to summary words, else by an unstable sort. A place beyond `places`,
    // or one found twice, is an invariant error.
    pub(crate) fn sort(
        &mut self,
        direction: Direction,
        places: u32,
    ) -> Result<(), session::InvariantError> {
        if self.found.is_empty() {
            return Ok(());
        }
        let k = self.found.len();
        let summary_words = bitmap::HierBitmap::summary_words_for(places);
        if k <= Reach::MIN_HIER_PLACES
            || summary_words > k.saturating_mul(Reach::SUMMARY_WORDS_PER_PLACE)
        {
            match direction {
                Direction::Forward => self.found.sort_unstable(),
                Direction::Backward => self.found.sort_unstable_by(|a, b| b.cmp(a)),
            }
            let max_place = match direction {
                Direction::Forward => self.found.last().copied(),
                Direction::Backward => self.found.first().copied(),
            };
            if max_place.is_some_and(|p| p >= places)
                || self
                    .found
                    .iter()
                    .zip(self.found.iter().skip(1))
                    .any(|(a, b)| a == b)
            {
                return Err(session::InvariantError { at: "reach::sort" });
            }
            return Ok(());
        }

        self.order.reserve(places);
        let mut placed = true;
        for &place in &self.found {
            placed &= place < places && self.order.insert(place);
        }
        self.found.clear();
        let found = &mut self.found;
        self.order.drain(direction, |place| found.push(place));
        if placed {
            Ok(())
        } else {
            Err(session::InvariantError { at: "reach::sort" })
        }
    }

    pub(crate) fn places(&self) -> impl Iterator<Item = u32> + '_ {
        self.found.iter().copied()
    }

    // Marks the row; false when it already was.
    #[cfg(test)]
    fn visit(
        &mut self,
        row: slot::Row,
        place: &impl Fn(slot::Row) -> Result<Option<u32>, session::InvariantError>,
    ) -> Result<bool, session::InvariantError> {
        let mark = self
            .mark
            .get_mut(row)
            .ok_or(session::InvariantError { at: "reach::visit" })?;
        if *mark == self.generation {
            return Ok(false);
        }

        *mark = self.generation;
        if let Some(place) = place(row)? {
            self.found.push(place);
        }
        Ok(true)
    }

    fn begin(&mut self) {
        match self.generation.checked_add(1) {
            Some(generation) => self.generation = generation,
            None => {
                self.mark.values_mut().fill(0);
                self.generation = 1;
            }
        }
    }
}

// Field by field, so that copying into an existing value reuses its buffers. The bitmap is
// empty between solves.
impl Clone for Reach {
    fn clone(&self) -> Reach {
        Reach {
            mark: self.mark.clone(),
            generation: self.generation,
            #[cfg(test)]
            stack: self.stack.clone(),
            bfs: self.bfs.clone(),
            bfs_head: self.bfs_head,
            found: self.found.clone(),
            order: self.order.clone(),
        }
    }

    fn clone_from(&mut self, source: &Reach) {
        self.mark.clone_from(&source.mark);
        self.generation = source.generation;
        #[cfg(test)]
        self.stack.clone_from(&source.stack);
        self.bfs.clone_from(&source.bfs);
        self.bfs_head = source.bfs_head;
        self.found.clone_from(&source.found);
        self.order.clone_from(&source.order);
    }
}

impl Queue {
    const BITS: u32 = u64::BITS;
    // Engage the 2-level summary only once the flat bitset reaches 8 KiB (65,536 slots).
    const SUMMARY_MIN_WORDS: usize = 1024;

    pub(crate) fn new() -> Queue {
        Queue {
            words: Vec::new(),
            summary: Vec::new(),
            index: QueueIndex::Flat,
            active_len: 0,
            #[cfg(test)]
            direction: Direction::Forward,
            min_word: usize::MAX,
            max_word: 0,
            cursor: 0,
            started: false,
            last: None,
        }
    }

    // The words a queue of `slots` slots reads in a full pass.
    pub(crate) fn words(slots: u32) -> u64 {
        u64::from(slots.div_ceil(Queue::BITS))
    }

    pub(crate) fn open(
        &mut self,
        slots: u32,
        #[cfg_attr(
            not(test),
            expect(unused_variables, reason = "direction is checked in unit tests")
        )]
        direction: Direction,
    ) {
        if self.min_word <= self.max_word {
            let _ = self.close();
        }
        let needed = slots.div_ceil(Queue::BITS) as usize;
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        self.index = if needed >= Queue::SUMMARY_MIN_WORDS {
            let needed_summary = needed.div_ceil(Queue::BITS as usize);
            if self.summary.len() < needed_summary {
                self.summary.resize(needed_summary, 0);
            }
            QueueIndex::Summary
        } else {
            QueueIndex::Flat
        };
        self.active_len = needed;
        #[cfg(test)]
        {
            self.direction = direction;
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
    }

    #[inline]
    pub(crate) fn is_flat(&self) -> bool {
        self.index == QueueIndex::Flat
    }

    #[inline]
    fn set_slot_flat(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        let misplaced = session::InvariantError {
            at: "queue::insert",
        };
        let w = (slot / Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1_u64 << (slot % Queue::BITS);
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn insert_forward_flat(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot <= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot_flat(slot)
    }

    #[inline]
    pub(crate) fn insert_backward_flat(
        &mut self,
        slot: u32,
    ) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot >= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot_flat(slot)
    }

    #[inline]
    pub(crate) fn pop_forward_flat(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.min_word;
            self.started = true;
        }
        while self.cursor <= self.max_word {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                self.cursor += 1;
                continue;
            }
            let bit = bits.trailing_zeros();
            *word = bits & (bits - 1);
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    #[inline]
    pub(crate) fn pop_backward_flat(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.max_word;
            self.started = true;
        }
        loop {
            let word = self.words.get_mut(self.cursor)?;
            let bits = *word;
            if bits == 0 {
                if self.cursor <= self.min_word {
                    self.min_word = usize::MAX;
                    self.max_word = 0;
                    self.started = false;
                    return None;
                }
                self.cursor -= 1;
                continue;
            }
            let bit = Queue::BITS - 1 - bits.leading_zeros();
            *word = bits & !(1_u64 << bit);
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
    }

    #[inline]
    fn set_slot(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        let misplaced = session::InvariantError {
            at: "queue::insert",
        };
        let w = (slot / Queue::BITS) as usize;
        if w >= self.active_len {
            return Err(misplaced);
        }
        let word = self.words.get_mut(w).ok_or(misplaced)?;
        *word |= 1_u64 << (slot % Queue::BITS);
        if self.index == QueueIndex::Summary {
            let s = w >> 6;
            let s_word = self.summary.get_mut(s).ok_or(misplaced)?;
            *s_word |= 1_u64 << (w & 63);
        }
        if w < self.min_word {
            self.min_word = w;
        }
        if w > self.max_word {
            self.max_word = w;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn insert_forward(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot <= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot(slot)
    }

    #[inline]
    pub(crate) fn insert_backward(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        if self.last.is_some_and(|last| slot >= last) {
            return Err(session::InvariantError {
                at: "queue::insert",
            });
        }
        self.set_slot(slot)
    }

    #[inline]
    pub(crate) fn pop_forward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.min_word;
            self.started = true;
        }
        if self.index == QueueIndex::Flat {
            while self.cursor <= self.max_word {
                let word = self.words.get_mut(self.cursor)?;
                let bits = *word;
                if bits == 0 {
                    self.cursor += 1;
                    continue;
                }
                let bit = bits.trailing_zeros();
                *word = bits & (bits - 1);
                let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
                self.last = Some(slot);
                return Some(slot);
            }
            self.min_word = usize::MAX;
            self.max_word = 0;
            self.started = false;
            return None;
        }
        if let Some(word) = self.words.get_mut(self.cursor)
            && *word != 0
        {
            let bits = *word;
            let bit = bits.trailing_zeros();
            let rem = bits & (bits - 1);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(self.cursor >> 6)
            {
                *s_word &= !(1_u64 << (self.cursor & 63));
            }
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        let max_s = self.max_word >> 6;
        let mut s = self.cursor >> 6;
        while s <= max_s {
            let sm = *self.summary.get(s)?;
            if sm == 0 {
                s += 1;
                continue;
            }
            let sw_bit = sm.trailing_zeros() as usize;
            let w_idx = (s << 6) + sw_bit;
            self.cursor = w_idx;
            let word = self.words.get_mut(w_idx)?;
            let bits = *word;
            if bits == 0 {
                if let Some(s_word) = self.summary.get_mut(s) {
                    *s_word &= !(1_u64 << sw_bit);
                }
                continue;
            }
            let bit = bits.trailing_zeros();
            let rem = bits & (bits - 1);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(s)
            {
                *s_word &= !(1_u64 << sw_bit);
            }
            let slot = u32::try_from(w_idx).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    #[inline]
    pub(crate) fn pop_backward(&mut self) -> Option<u32> {
        if self.min_word > self.max_word {
            return None;
        }
        if !self.started {
            self.cursor = self.max_word;
            self.started = true;
        }
        if self.index == QueueIndex::Flat {
            loop {
                let word = self.words.get_mut(self.cursor)?;
                let bits = *word;
                if bits == 0 {
                    if self.cursor <= self.min_word {
                        self.min_word = usize::MAX;
                        self.max_word = 0;
                        self.started = false;
                        return None;
                    }
                    self.cursor -= 1;
                    continue;
                }
                let bit = Queue::BITS - 1 - bits.leading_zeros();
                *word = bits & !(1_u64 << bit);
                let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
                self.last = Some(slot);
                return Some(slot);
            }
        }
        if let Some(word) = self.words.get_mut(self.cursor)
            && *word != 0
        {
            let bits = *word;
            let bit = Queue::BITS - 1 - bits.leading_zeros();
            let rem = bits & !(1_u64 << bit);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(self.cursor >> 6)
            {
                *s_word &= !(1_u64 << (self.cursor & 63));
            }
            let slot = u32::try_from(self.cursor).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        let min_s = self.min_word >> 6;
        let mut s = self.cursor >> 6;
        loop {
            let sm = *self.summary.get(s)?;
            if sm == 0 {
                if s <= min_s {
                    break;
                }
                s -= 1;
                continue;
            }
            let sw_bit = 63 - sm.leading_zeros() as usize;
            let w_idx = (s << 6) + sw_bit;
            self.cursor = w_idx;
            let word = self.words.get_mut(w_idx)?;
            let bits = *word;
            if bits == 0 {
                if let Some(s_word) = self.summary.get_mut(s) {
                    *s_word &= !(1_u64 << sw_bit);
                }
                continue;
            }
            let bit = Queue::BITS - 1 - bits.leading_zeros();
            let rem = bits & !(1_u64 << bit);
            *word = rem;
            if rem == 0
                && let Some(s_word) = self.summary.get_mut(s)
            {
                *s_word &= !(1_u64 << sw_bit);
            }
            let slot = u32::try_from(w_idx).ok()?.checked_mul(Queue::BITS)? + bit;
            self.last = Some(slot);
            return Some(slot);
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.started = false;
        None
    }

    #[cfg(test)]
    pub(crate) fn insert(&mut self, slot: u32) -> Result<(), session::InvariantError> {
        match self.direction {
            Direction::Forward => self.insert_forward(slot),
            Direction::Backward => self.insert_backward(slot),
        }
    }

    // The next slot in the queue's direction, None once every word is passed.
    #[cfg(test)]
    pub(crate) fn pop(&mut self) -> Option<u32> {
        match self.direction {
            Direction::Forward => self.pop_forward(),
            Direction::Backward => self.pop_backward(),
        }
    }

    // Empties the queue, as it was new, and returns the words its pass read.
    pub(crate) fn close(&mut self) -> u64 {
        let words = self.active_len as u64;
        if self.min_word <= self.max_word {
            match self.index {
                QueueIndex::Flat => {
                    let end = self.max_word.saturating_add(1).min(self.words.len());
                    if let Some(slice) = self.words.get_mut(self.min_word..end) {
                        slice.fill(0);
                    }
                }
                QueueIndex::Summary => {
                    let min_s = self.min_word >> 6;
                    let max_s = (self.max_word >> 6).min(self.summary.len().saturating_sub(1));
                    if let Some(summary_slice) = self.summary.get_mut(min_s..=max_s) {
                        for (offset, s_slot) in summary_slice.iter_mut().enumerate() {
                            let mut sm = *s_slot;
                            if sm == 0 {
                                continue;
                            }
                            *s_slot = 0;
                            let s_base = (min_s + offset) << 6;
                            while sm != 0 {
                                let sw_bit = sm.trailing_zeros() as usize;
                                sm &= sm - 1;
                                if let Some(w_slot) = self.words.get_mut(s_base + sw_bit) {
                                    *w_slot = 0;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.index = QueueIndex::Flat;
        self.active_len = 0;
        #[cfg(test)]
        {
            self.direction = Direction::Forward;
        }
        self.min_word = usize::MAX;
        self.max_word = 0;
        self.cursor = 0;
        self.started = false;
        self.last = None;
        words
    }
}

#[cfg(test)]
mod reach_tests {
    use crate::index::Key as _;
    use crate::{session, slot};

    // A chain of rows, each reaching the next, and every row placed at its slot reversed but
    // those `unplaced` holds.
    fn explored(reach: &mut super::Reach, rows: u32, starts: &[u32], unplaced: &[u32]) {
        reach.reset(rows);
        reach
            .explore(
                starts.iter().map(|&slot| slot::Row::from_slot(slot)),
                |row, next| {
                    let slot = u32::try_from(row.slot()).unwrap();
                    Ok::<_, session::InvariantError>(
                        (next == 0 && slot % 3 == 0 && slot + 1 < rows)
                            .then(|| slot::Row::from_slot(slot + 1)),
                    )
                },
                |row| {
                    let slot = u32::try_from(row.slot()).unwrap();
                    Ok((!unplaced.contains(&slot)).then_some(rows - 1 - slot))
                },
            )
            .unwrap();
    }

    // The bitmap's order is the sort's whatever the share of places found, in either direction,
    // and a row without a place is passed over.
    #[test]
    fn the_bitmap_puts_the_places_in_the_order_the_sort_does() {
        let rows = 1000;
        let starts: Vec<u32> = (0..rows)
            .filter(|slot| slot % 7 == 0 || slot % 11 == 3)
            .collect();
        for direction in [super::Direction::Forward, super::Direction::Backward] {
            let mut listed = Vec::new();
            // Three starts among many places sort, every start passes over the bitmap of 1,000
            // places, and sorts again among a million.
            for (count, places) in [(3, 40_000), (starts.len(), rows), (starts.len(), 1_000_000)] {
                let mut reach = super::Reach::new();
                explored(&mut reach, rows, starts.get(..count).unwrap(), &[0, 21]);
                reach.sort(direction, places).unwrap();
                let got: Vec<u32> = reach.places().collect();

                let mut expected = got.clone();
                expected.sort_unstable();
                if direction == super::Direction::Backward {
                    expected.reverse();
                }
                assert_eq!(got, expected);
                assert!(!got.contains(&(rows - 1)) && !got.contains(&(rows - 1 - 21)));
                listed.push(got);
            }
            assert_eq!(listed.get(1), listed.get(2));
        }
    }

    #[test]
    fn a_place_beyond_the_factor_is_an_invariant_error() {
        let mut reach = super::Reach::new();
        explored(&mut reach, 1000, &(0..1000).collect::<Vec<_>>(), &[]);
        assert!(reach.sort(super::Direction::Forward, 10).is_err());
    }

    fn drain(queue: &mut super::Queue) -> Vec<u32> {
        std::iter::from_fn(|| queue.pop()).collect()
    }

    #[test]
    fn slots_come_out_in_the_queue_direction() {
        let mut queue = super::Queue::new();
        queue.open(200, super::Direction::Forward);
        for slot in [130, 3, 64, 63, 199, 0] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![0, 3, 63, 64, 130, 199]);
        assert_eq!(queue.close(), 4);

        queue.open(200, super::Direction::Backward);
        for slot in [130, 3, 64, 63, 199, 0, 3] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![199, 130, 64, 63, 3, 0]);
        queue.close();
        assert_eq!(queue, super::Queue::new());
    }

    #[test]
    fn a_slot_added_while_taking_is_taken_in_turn() {
        let mut queue = super::Queue::new();
        queue.open(300, super::Direction::Backward);
        queue.insert(290).unwrap();
        assert_eq!(queue.pop(), Some(290));
        queue.insert(5).unwrap();
        queue.insert(289).unwrap();
        assert_eq!(queue.pop(), Some(289));
        queue.insert(70).unwrap();
        assert_eq!(drain(&mut queue), vec![70, 5]);
    }

    #[test]
    fn a_slot_behind_the_last_taken_or_outside_is_an_invariant_error() {
        let mut queue = super::Queue::new();
        queue.open(100, super::Direction::Forward);
        queue.insert(10).unwrap();
        assert_eq!(queue.pop(), Some(10));
        assert!(queue.insert(10).is_err());
        assert!(queue.insert(9).is_err());
        assert!(queue.insert(128).is_err());
        assert!(queue.insert(11).is_ok());
    }

    #[test]
    fn queue_windowed_close_clears_unpopped_words_across_reuses() {
        let mut queue = super::Queue::new();
        queue.open(512, super::Direction::Forward);
        for slot in [65_u32, 130, 320, 450] {
            queue.insert(slot).unwrap();
        }
        assert_eq!(queue.pop(), Some(65));
        // Close with unpopped bits remaining across multiple high words.
        let words = queue.close();
        assert_eq!(words, super::Queue::words(512));

        // Reopen in backward direction and ensure no stale bits remain.
        queue.open(512, super::Direction::Backward);
        queue.insert(200).unwrap();
        queue.insert(10).unwrap();
        assert_eq!(drain(&mut queue), vec![200, 10]);
        queue.close();

        // Empty open/close must leave the queue clean and return word count.
        queue.open(128, super::Direction::Forward);
        assert_eq!(queue.pop(), None);
        assert_eq!(queue.close(), super::Queue::words(128));
    }

    #[test]
    fn reach_sort_matches_unstable_across_parametric_scaling_ladder() {
        for rows in [128_u32, 4_096, 200_000] {
            for k in [0_usize, 1, 63, 64, 65, 512, 4_096] {
                if k > rows as usize {
                    continue;
                }
                let stride = (rows as usize / k.max(1)).max(1);
                let mut input = Vec::with_capacity(k);
                for i in 0..k {
                    // Scramble order deterministically so both sort and HierBitmap must reorder.
                    let slot = ((i * stride + (i & 7) * 13) % rows as usize) as u32;
                    if !input.contains(&slot) {
                        input.push(slot);
                    }
                }
                for direction in [super::Direction::Forward, super::Direction::Backward] {
                    let mut reach = super::Reach::new();
                    reach.reset(rows);
                    reach.start_explore();
                    for &p in input.iter().rev() {
                        reach.record_place(p);
                    }
                    reach.sort(direction, rows).unwrap();
                    let got: Vec<u32> = reach.places().collect();
                    let mut expected = input.clone();
                    expected.sort_unstable();
                    if direction == super::Direction::Backward {
                        expected.reverse();
                    }
                    assert_eq!(got, expected, "rows={rows} k={k} dir={direction:?}");
                }
            }
        }
    }

    #[test]
    fn queue_hierarchical_summary_handles_200k_sparse_walks_reinsertion_and_close() {
        let slots = 200_000_u32;
        let mut queue = super::Queue::new();

        // Forward sparse walk crossing multiple 4096-slot summary words + same-word reinsertion.
        queue.open(slots, super::Direction::Forward);
        queue.insert(2).unwrap();
        queue.insert(190_005).unwrap();
        assert_eq!(queue.pop(), Some(2));
        // Re-insert into word 0 after word 0 was emptied on pop(2).
        queue.insert(10).unwrap();
        queue.insert(4_100).unwrap();
        queue.insert(80_000).unwrap();
        assert_eq!(drain(&mut queue), vec![10, 4_100, 80_000, 190_005]);
        assert!(queue.summary.iter().all(|&s| s == 0));
        assert!(queue.words.iter().all(|&w| w == 0));
        assert_eq!(queue.close(), super::Queue::words(slots));

        // Backward sparse walk + early close across disparate summary words.
        queue.open(slots, super::Direction::Backward);
        queue.insert(195_000).unwrap();
        queue.insert(130_000).unwrap();
        queue.insert(5_000).unwrap();
        queue.insert(7).unwrap();
        assert_eq!(queue.pop(), Some(195_000));
        // Re-insert into high word and lower word dynamically.
        queue.insert(194_999).unwrap();
        queue.insert(60_000).unwrap();
        assert_eq!(queue.pop(), Some(194_999));
        assert_eq!(queue.pop(), Some(130_000));
        assert_eq!(queue.close(), super::Queue::words(slots));
        assert!(queue.summary.iter().all(|&s| s == 0));
        assert!(queue.words.iter().all(|&w| w == 0));

        // Subsequent reuse must see none of the closed remaining slots.
        queue.open(slots, super::Direction::Forward);
        queue.insert(4_096).unwrap();
        assert_eq!(drain(&mut queue), vec![4_096]);
        queue.close();
    }

    #[test]
    fn reach_sort_validates_bounds_duplicates_and_large_sort_fallback() {
        // k > 64 with large `places` where summary_words > 2 * k exercises the sort fallback.
        let big_places = 600_000_u32;
        let k = 65_usize;
        let mut reach = super::Reach::new();
        reach.reset(128);
        reach.start_explore();
        for i in (0..k).rev() {
            reach.record_place((i as u32) * 7_000);
        }
        reach.sort(super::Direction::Forward, big_places).unwrap();
        let expected: Vec<u32> = (0..k).map(|i| (i as u32) * 7_000).collect();
        assert_eq!(reach.places().collect::<Vec<_>>(), expected);

        // Sort path rejects out-of-range place and duplicate place.
        reach.start_explore();
        reach.record_place(1);
        reach.record_place(10);
        assert!(reach.sort(super::Direction::Forward, 10).is_err());

        reach.start_explore();
        for p in [4_u32, 9, 4, 2] {
            reach.record_place(p);
        }
        assert!(reach.sort(super::Direction::Backward, 20).is_err());

        // HierBitmap path rejects duplicate place and still leaves `order` clean for reuse.
        reach.start_explore();
        for p in 0_u32..70 {
            reach.record_place(p);
        }
        reach.record_place(17);
        assert!(reach.sort(super::Direction::Forward, 200).is_err());
        assert!(reach.order.is_clean_empty());

        // Reuse after error must succeed with clean state.
        reach.start_explore();
        for p in (0_u32..80).rev() {
            reach.record_place(p);
        }
        reach.sort(super::Direction::Forward, 200).unwrap();
        assert_eq!(
            reach.places().collect::<Vec<_>>(),
            (0_u32..80).collect::<Vec<_>>()
        );
    }

    #[test]
    fn queue_summary_threshold_backward_exhaustion_and_unclosed_reopen() {
        let mut queue = super::Queue::new();

        // Exact SUMMARY_MIN_WORDS = 1024 boundary: 65_472 slots = 1023 words -> Flat, 65_536 -> Summary.
        queue.open(65_472, super::Direction::Forward);
        assert_eq!(queue.index, super::QueueIndex::Flat);
        queue.insert(65_471).unwrap();
        assert_eq!(drain(&mut queue), vec![65_471]);
        assert_eq!(queue.close(), 1023);

        queue.open(65_536, super::Direction::Backward);
        assert_eq!(queue.index, super::QueueIndex::Summary);
        // Full backward exhaustion down to min_s == 0 (slot 5) returning None and resetting `started`.
        for s in [5_u32, 4_100, 65_535] {
            queue.insert(s).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![65_535, 4_100, 5]);
        assert_eq!(queue.pop(), None);
        assert!(!queue.started);
        // Post-exhaustion reinsertion in Summary mode after exhausting to None.
        queue.open(200_000, super::Direction::Forward);
        queue.insert(10).unwrap();
        assert_eq!(queue.pop(), Some(10));
        assert_eq!(queue.pop(), None);
        assert!(!queue.started);
        queue.insert(5_000).unwrap();
        assert_eq!(drain(&mut queue), vec![5_000]);
        queue.close();

        // Transition Summary -> Flat without closing first (simulating an aborted walk recovery).
        queue.open(200_000, super::Direction::Forward);
        queue.insert(150_000).unwrap();
        queue.insert(10).unwrap();
        queue.open(128, super::Direction::Forward);
        assert_eq!(queue.index, super::QueueIndex::Flat);
        assert_eq!(queue.pop(), None);
        assert!(queue.summary.iter().all(|&s| s == 0));
        assert!(queue.words.iter().all(|&w| w == 0));
        queue.close();
    }
}
