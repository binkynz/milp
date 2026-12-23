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

mod queue;
mod reach;

use milp_core::index;

use crate::crossover;
use crate::sparse::{bitmap, scattered};
use crate::{policy, slot};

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

// The pivots a sparse right-hand side reaches through a factor's dependency graph, found by a
// breadth-first search, then put in the order the solve must visit them, each by its
// place in the factor's order. Sorting by that place, rather than taking the search's
// topological order, makes every value come out bit for bit as a full sweep would compute it.
// A reached row with no place pivots nothing the solve applies, so it is searched through but
// not listed.
#[derive(Debug)]
pub(crate) struct Reach {
    mark: index::Vec<slot::Row, u32>,
    generation: u32,
    // Scratch for `explore`, its contents meaningless between searches.
    frontier: Vec<Visit>,
    found: Vec<u32>,
    order: bitmap::HierBitmap,
}

// A row entering the search: the row it is marked by, the node whose successors it leads to, and
// its place in the factor's order, or `NO_PLACE` where it pivots nothing the solve applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Visit {
    pub(crate) row: slot::Row,
    pub(crate) node: u32,
    pub(crate) place: u32,
}

pub(crate) const NO_PLACE: u32 = u32::MAX;

// A node's successors: `length` of the pool's keys from `begin`. An empty line may start anywhere,
// as long as every key of the pool is one the search can look up.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Line<'a, K> {
    pub(crate) pool: &'a [K],
    pub(crate) begin: usize,
    pub(crate) length: usize,
}

impl<K> Line<'_, K> {
    pub(crate) const EMPTY: Self = Line {
        pool: &[],
        begin: 0,
        length: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueIndex {
    Flat,
    Summary,
}

// The words of a flat queue, one bit a slot, and the lowest and highest that may be nonzero.
pub(crate) struct Waiting<'a> {
    pub(crate) words: &'a mut [u64],
    pub(crate) low: usize,
    pub(crate) high: usize,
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

#[cfg(test)]
mod reach_tests {
    use milp_core::index::Key as _;

    use crate::{session, slot};

    // A chain of rows, each reaching the next, and every row placed at its slot reversed but
    // those `unplaced` holds.
    fn explored(reach: &mut super::Reach, rows: u32, starts: &[u32], unplaced: &[u32]) {
        reach.reset(rows);
        let every: Vec<slot::Row> = (0..rows).map(slot::Row::from_slot).collect();
        let enter = |row: slot::Row| {
            let node = u32::try_from(row.slot()).ok()?;
            Some(super::Visit {
                row,
                node,
                place: if unplaced.contains(&node) {
                    super::NO_PLACE
                } else {
                    rows - 1 - node
                },
            })
        };
        reach
            .explore(
                starts
                    .iter()
                    .map(|&start| enter(slot::Row::from_slot(start))),
                // An empty line starts past the pool's end, as a last one may.
                |node| {
                    let leads = node % 3 == 0 && node + 1 < rows;
                    Some(super::Line {
                        pool: &every,
                        begin: if leads {
                            node as usize + 1
                        } else {
                            every.len()
                        },
                        length: usize::from(leads),
                    })
                },
                enter,
            )
            .unwrap();
    }

    struct TestQueue {
        inner: super::Queue,
        direction: super::Direction,
    }

    impl TestQueue {
        fn new() -> TestQueue {
            TestQueue {
                inner: super::Queue::new(),
                direction: super::Direction::Forward,
            }
        }

        fn open(&mut self, slots: u32, direction: super::Direction) {
            self.direction = direction;
            self.inner.open(slots);
        }

        fn insert(&mut self, slot: u32) -> Result<(), session::InvariantError> {
            match self.direction {
                super::Direction::Forward => self.inner.insert_forward(slot),
                super::Direction::Backward => self.inner.insert_backward(slot),
            }
        }

        fn pop(&mut self) -> Option<u32> {
            match self.direction {
                super::Direction::Forward => self.inner.pop_forward(),
                super::Direction::Backward => self.inner.pop_backward(),
            }
        }

        fn close(&mut self) -> u64 {
            self.direction = super::Direction::Forward;
            self.inner.close()
        }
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

    fn drain(queue: &mut TestQueue) -> Vec<u32> {
        std::iter::from_fn(|| queue.pop()).collect()
    }

    #[test]
    fn slots_come_out_in_the_queue_direction() {
        let mut queue = TestQueue::new();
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
        assert_eq!(queue.inner, super::Queue::new());
    }

    #[test]
    fn a_slot_added_while_taking_is_taken_in_turn() {
        let mut queue = TestQueue::new();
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
        let mut queue = TestQueue::new();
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
        let mut queue = TestQueue::new();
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
                        reach.found.push(p);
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
        let mut queue = TestQueue::new();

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
        assert!(queue.inner.summary.iter().all(|&s| s == 0));
        assert!(queue.inner.words.iter().all(|&w| w == 0));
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
        assert!(queue.inner.summary.iter().all(|&s| s == 0));
        assert!(queue.inner.words.iter().all(|&w| w == 0));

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
            reach.found.push((i as u32) * 7_000);
        }
        reach.sort(super::Direction::Forward, big_places).unwrap();
        let expected: Vec<u32> = (0..k).map(|i| (i as u32) * 7_000).collect();
        assert_eq!(reach.places().collect::<Vec<_>>(), expected);

        // Sort path rejects out-of-range place and duplicate place.
        reach.start_explore();
        reach.found.push(1);
        reach.found.push(10);
        assert!(reach.sort(super::Direction::Forward, 10).is_err());

        reach.start_explore();
        for p in [4_u32, 9, 4, 2] {
            reach.found.push(p);
        }
        assert!(reach.sort(super::Direction::Backward, 20).is_err());

        // The flat pass and the summary path reject a duplicate and a misplaced place and still
        // leave `order` clean for reuse.
        for places in [200_u32, 20_000] {
            for wrong in [17, places] {
                for direction in [super::Direction::Forward, super::Direction::Backward] {
                    reach.start_explore();
                    for p in 0_u32..70 {
                        reach.found.push(p);
                    }
                    reach.found.push(wrong);
                    assert!(reach.sort(direction, places).is_err());
                    assert!(reach.order.is_clean_empty());
                }
            }
        }

        // Reuse after error must succeed with clean state.
        reach.start_explore();
        for p in (0_u32..80).rev() {
            reach.found.push(p);
        }
        reach.sort(super::Direction::Forward, 200).unwrap();
        assert_eq!(
            reach.places().collect::<Vec<_>>(),
            (0_u32..80).collect::<Vec<_>>()
        );
    }

    #[test]
    fn queue_summary_threshold_backward_exhaustion_and_unclosed_reopen() {
        let mut queue = TestQueue::new();

        // Exact SUMMARY_MIN_WORDS = 1024 boundary: 65_472 slots = 1023 words -> Flat, 65_536 -> Summary.
        queue.open(65_472, super::Direction::Forward);
        assert_eq!(queue.inner.index, super::QueueIndex::Flat);
        queue.insert(65_471).unwrap();
        assert_eq!(drain(&mut queue), vec![65_471]);
        assert_eq!(queue.close(), 1023);

        queue.open(65_536, super::Direction::Backward);
        assert_eq!(queue.inner.index, super::QueueIndex::Summary);
        // Full backward exhaustion down to min_s == 0 (slot 5) returning None and resetting `started`.
        for s in [5_u32, 4_100, 65_535] {
            queue.insert(s).unwrap();
        }
        assert_eq!(drain(&mut queue), vec![65_535, 4_100, 5]);
        assert_eq!(queue.pop(), None);
        assert!(!queue.inner.started);
        // Post-exhaustion reinsertion in Summary mode after exhausting to None.
        queue.open(200_000, super::Direction::Forward);
        queue.insert(10).unwrap();
        assert_eq!(queue.pop(), Some(10));
        assert_eq!(queue.pop(), None);
        assert!(!queue.inner.started);
        queue.insert(5_000).unwrap();
        assert_eq!(drain(&mut queue), vec![5_000]);
        queue.close();

        // Transition Summary -> Flat without closing first (simulating an aborted walk recovery).
        queue.open(200_000, super::Direction::Forward);
        queue.insert(150_000).unwrap();
        queue.insert(10).unwrap();
        queue.open(128, super::Direction::Forward);
        assert_eq!(queue.inner.index, super::QueueIndex::Flat);
        assert_eq!(queue.pop(), None);
        assert!(queue.inner.summary.iter().all(|&s| s == 0));
        assert!(queue.inner.words.iter().all(|&w| w == 0));
        queue.close();
    }
}
