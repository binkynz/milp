//! Named solver control points where work limits are checked and traced.

pub mod budget;
pub mod clock;
pub mod job;
pub mod measure;
pub mod schedule;
pub mod tally;
pub mod work;

/// A place in a solve where a stage begins and work is checked against a limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Point {
    /// Entry point of a solve request.
    Entry,
    /// One presolve pass or rule step.
    PresolveRule,
    /// One structure-detection pass.
    StructurePass,
    /// One root LP chunk.
    RootChunk,
    /// One root cutting-plane round.
    RootRound,
    /// One branch-and-bound node action.
    NodeAction,
    /// A search tree restart.
    Restart,
    /// A lexicographic level boundary.
    Level,
    /// A post-level polishing pass.
    Polish,
    /// A primal heuristic action.
    Heuristic,
    /// Method or level setup.
    Setup,
    /// Method or level closing work.
    Close,
}

impl Point {
    /// All control points in canonical order.
    pub const ALL: [Point; 12] = [
        Point::Entry,
        Point::PresolveRule,
        Point::StructurePass,
        Point::RootChunk,
        Point::RootRound,
        Point::NodeAction,
        Point::Restart,
        Point::Level,
        Point::Polish,
        Point::Heuristic,
        Point::Setup,
        Point::Close,
    ];

    /// Canonical lowercase name used in trace spans.
    pub fn name(self) -> &'static str {
        match self {
            Point::Entry => "entry",
            Point::PresolveRule => "presolve_rule",
            Point::StructurePass => "structure_pass",
            Point::RootChunk => "root_chunk",
            Point::RootRound => "root_round",
            Point::NodeAction => "node_action",
            Point::Restart => "restart",
            Point::Level => "level",
            Point::Polish => "polish",
            Point::Heuristic => "heuristic",
            Point::Setup => "setup",
            Point::Close => "close",
        }
    }

    /// Parses a canonical trace name back into its control point.
    pub fn named(name: &str) -> Option<Point> {
        Point::ALL.into_iter().find(|point| point.name() == name)
    }
}

pub mod memory {
    //! Deterministic tree memory accounting from declared record sizes.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::cell::Cell;
    use std::fmt;
    use std::rc::Rc;

    /// A deterministic count of bytes computed from declared record sizes, never from the allocator.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Bytes(u64);

    impl Bytes {
        /// Creates a byte count from a raw `u64`.
        pub const fn new(value: u64) -> Bytes {
            Bytes(value)
        }

        /// Returns the raw byte count.
        pub fn get(self) -> u64 {
            self.0
        }
    }

    impl fmt::Display for Bytes {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "{} bytes", self.0)
        }
    }

    /// Shared memory account for a solve or sub-search's search trees.
    ///
    /// Tracks live bytes, peak bytes, optional hard budget, and measurement diagnostics (peak shape,
    /// plunges, and first switch to depth-first search).
    #[derive(Debug)]
    pub struct Frame {
        hard: Option<Bytes>,
        live: Cell<u64>,
        peak: Cell<u64>,
        shape: Cell<Shape>,
        peak_shape: Cell<Shape>,
        plunges: Cell<Plunges>,
        switched: Cell<Option<Switched>>,
    }

    impl Frame {
        /// Creates an empty memory frame with an optional hard byte budget.
        pub fn new(hard: Option<Bytes>) -> Frame {
            Frame {
                hard,
                live: Cell::new(0),
                peak: Cell::new(0),
                shape: Cell::new(Shape::default()),
                peak_shape: Cell::new(Shape::default()),
                plunges: Cell::new(Plunges::default()),
                switched: Cell::new(None),
            }
        }

        /// Returns the hard byte budget, if any.
        pub fn hard(&self) -> Option<Bytes> {
            self.hard
        }

        /// Returns the currently held bytes across all active shares in this frame.
        pub fn live(&self) -> Bytes {
            Bytes::new(self.live.get())
        }

        /// Returns the maximum live bytes observed in this frame.
        pub fn peak(&self) -> Bytes {
            Bytes::new(self.peak.get())
        }

        /// Returns the byte breakdown recorded when `peak()` was reached.
        pub fn peak_shape(&self) -> Shape {
            self.peak_shape.get()
        }

        /// Returns cumulative plunge statistics reported into this frame.
        pub fn plunges(&self) -> Plunges {
            self.plunges.get()
        }

        /// Returns the first depth-first switch recorded in this frame, if any.
        pub fn switched(&self) -> Option<Switched> {
            self.switched.get()
        }

        /// Returns `true` when live bytes strictly exceed the hard budget.
        pub fn over(&self) -> bool {
            self.hard.is_some_and(|hard| self.live.get() > hard.get())
        }

        /// Returns half of the remaining hard budget for a sub-search, or `None` when unbounded.
        pub fn half(&self) -> Option<Bytes> {
            self.hard
                .map(|hard| Bytes::new(hard.get().saturating_sub(self.live.get()) / 2))
        }

        pub(crate) fn moved(&self, from: u64, to: u64, shapes: (Shape, Shape)) {
            let live = self.live.get().saturating_sub(from).saturating_add(to);
            let shape = self.shape.get().minus(shapes.0).plus(shapes.1);
            self.live.set(live);
            self.shape.set(shape);
            if live > self.peak.get() {
                self.peak.set(live);
                self.peak_shape.set(shape);
            }
        }

        pub(crate) fn plunged(&self, added: Plunges) {
            self.plunges.set(self.plunges.get().plus(added));
        }

        // Keeps the first switch only.
        pub(crate) fn switch(&self, switched: Switched) {
            if self.switched.get().is_none() {
                self.switched.set(Some(switched));
            }
        }
    }

    /// Cumulative plunging statistics reported by trees in a [`Frame`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Plunges {
        /// Number of plunges started.
        pub count: u64,
        /// Total nodes processed during plunges.
        pub nodes: u64,
        /// Maximum length in nodes of any single plunge.
        pub longest: u64,
        /// Number of plunges started without an incumbent.
        pub unheld: u64,
    }

    impl Plunges {
        /// Returns the delta added by `later` relative to `self`, keeping `later.longest`.
        pub fn since(self, later: Plunges) -> Plunges {
            Plunges {
                count: later.count.saturating_sub(self.count),
                nodes: later.nodes.saturating_sub(self.nodes),
                longest: later.longest,
                unheld: later.unheld.saturating_sub(self.unheld),
            }
        }

        /// Combines two plunge summaries with saturating addition and maximum `longest`.
        pub fn plus(self, other: Plunges) -> Plunges {
            Plunges {
                count: self.count.saturating_add(other.count),
                nodes: self.nodes.saturating_add(other.nodes),
                longest: self.longest.max(other.longest),
                unheld: self.unheld.saturating_add(other.unheld),
            }
        }
    }

    /// Measurement breakdown of declared tree bytes by structural component.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Shape {
        /// Number of open node records.
        pub records: u64,
        /// Bytes held by fixed node headers.
        pub header: u64,
        /// Bytes held by narrow path entries.
        pub narrow: u64,
        /// Bytes held by wide path entries.
        pub wide: u64,
        /// Bytes held by shared lineage links.
        pub links: u64,
        /// Bytes held by warm-start basis statuses.
        pub statuses: u64,
        /// Bytes held by warm-start pricing weights.
        pub weights: u64,
        /// Count of narrow path entries.
        pub narrow_entries: u64,
        /// Count of wide path entries.
        pub wide_entries: u64,
        /// Bytes held by pinned bounds.
        pub stuck: u64,
        /// Sum of depths across open node records.
        pub depth: u64,
        /// Number of trees reporting an incumbent held.
        pub held: u64,
    }

    impl Shape {
        /// Adds two shapes component-wise with saturation.
        pub fn plus(self, other: Shape) -> Shape {
            Shape {
                records: self.records.saturating_add(other.records),
                header: self.header.saturating_add(other.header),
                narrow: self.narrow.saturating_add(other.narrow),
                wide: self.wide.saturating_add(other.wide),
                links: self.links.saturating_add(other.links),
                statuses: self.statuses.saturating_add(other.statuses),
                weights: self.weights.saturating_add(other.weights),
                narrow_entries: self.narrow_entries.saturating_add(other.narrow_entries),
                wide_entries: self.wide_entries.saturating_add(other.wide_entries),
                stuck: self.stuck.saturating_add(other.stuck),
                depth: self.depth.saturating_add(other.depth),
                held: self.held.saturating_add(other.held),
            }
        }

        /// Subtracts `other` from `self` component-wise with saturation.
        pub fn minus(self, other: Shape) -> Shape {
            Shape {
                records: self.records.saturating_sub(other.records),
                header: self.header.saturating_sub(other.header),
                narrow: self.narrow.saturating_sub(other.narrow),
                wide: self.wide.saturating_sub(other.wide),
                links: self.links.saturating_sub(other.links),
                statuses: self.statuses.saturating_sub(other.statuses),
                weights: self.weights.saturating_sub(other.weights),
                narrow_entries: self.narrow_entries.saturating_sub(other.narrow_entries),
                wide_entries: self.wide_entries.saturating_sub(other.wide_entries),
                stuck: self.stuck.saturating_sub(other.stuck),
                depth: self.depth.saturating_sub(other.depth),
                held: self.held.saturating_sub(other.held),
            }
        }

        /// Returns the saturating sum of the byte-valued fields in this shape.
        pub fn bytes(&self) -> u64 {
            self.header
                .saturating_add(self.narrow)
                .saturating_add(self.wide)
                .saturating_add(self.links)
                .saturating_add(self.statuses)
                .saturating_add(self.weights)
                .saturating_add(self.stuck)
        }
    }

    /// One tree's live handle into a [`Frame`].
    ///
    /// Dropping a `Share` automatically releases its last reported bytes and shape from the frame.
    #[derive(Debug)]
    pub struct Share {
        frame: Rc<Frame>,
        own: u64,
        shape: Shape,
        plunges: Plunges,
    }

    impl Share {
        /// Updates this tree's live byte count and structural breakdown in the frame.
        pub fn set(&mut self, bytes: Bytes, shape: Shape) {
            self.frame.moved(self.own, bytes.get(), (self.shape, shape));
            self.own = bytes.get();
            self.shape = shape;
        }

        /// Reports this tree's monotonically growing plunge totals into the frame.
        pub fn plunged(&mut self, plunges: Plunges) {
            self.frame.plunged(self.plunges.since(plunges));
            self.plunges = plunges;
        }

        /// Records the first depth-first switch observed by this tree.
        pub fn switch(&self, switched: Switched) {
            self.frame.switch(switched);
        }

        /// Returns the underlying memory frame.
        pub fn frame(&self) -> &Frame {
            &self.frame
        }

        pub(crate) fn new(frame: Rc<Frame>) -> Share {
            Share {
                frame,
                own: 0,
                shape: Shape::default(),
                plunges: Plunges::default(),
            }
        }
    }

    impl Drop for Share {
        fn drop(&mut self) {
            self.frame
                .moved(self.own, 0, (self.shape, Shape::default()));
        }
    }

    /// Snapshot of tree state recorded at the first switch to depth-first node selection.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Switched {
        /// Nodes processed before the switch.
        pub nodes: u64,
        /// Declared tree bytes at the switch.
        pub bytes: u64,
        /// Open node records at the switch.
        pub records: u64,
        /// Lowest open dual bound at the switch, if known.
        pub bound: Option<i128>,
    }
}

pub mod net {
    //! Wall-clock safety nets and deterministic read-count countdowns.

    use std::hash::{Hash, Hasher};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// The resolved safety net checked during a solve.
    ///
    /// When a safety net fires, the solve stops and marks its result cut; it never alters validity,
    /// acceptance, or pruning decisions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum SafetyNet {
        /// No safety net is active.
        Off,
        /// Fires once [`Instant::now`] reaches the given deadline.
        Until(Instant),
        /// Fires deterministically after a fixed number of safety-net reads.
        Checks(Countdown),
    }

    impl SafetyNet {
        /// Returns whether the safety net has fired.
        pub fn fired(self) -> bool {
            match self {
                SafetyNet::Off => false,
                SafetyNet::Until(deadline) => Instant::now() >= deadline,
                SafetyNet::Checks(countdown) => countdown.fired(),
            }
        }
    }

    /// A deterministic safety net that fires on a fixed read count rather than wall-clock time.
    ///
    /// Two countdowns compare equal only when they share the same atomic counter pointer and
    /// threshold.
    #[derive(Clone, Copy, Debug)]
    pub struct Countdown {
        reads: &'static AtomicU64,
        at: u64,
    }

    impl Countdown {
        /// Creates a countdown that fires on the `at`-th read of `reads` and every read thereafter.
        ///
        /// Passing `u64::MAX` counts reads without firing in practice.
        pub fn new(reads: &'static AtomicU64, at: u64) -> Countdown {
            Countdown { reads, at }
        }

        /// Increments the read counter and returns whether the firing threshold has been reached.
        pub fn fired(self) -> bool {
            let before =
                match self
                    .reads
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |reads| {
                        Some(reads.saturating_add(1))
                    }) {
                    Ok(before) | Err(before) => before,
                };
            before.saturating_add(1) >= self.at
        }
    }

    impl PartialEq for Countdown {
        fn eq(&self, other: &Countdown) -> bool {
            ptr::eq(self.reads, other.reads) && self.at == other.at
        }
    }

    impl Eq for Countdown {}

    impl Hash for Countdown {
        fn hash<H: Hasher>(&self, state: &mut H) {
            ptr::hash(self.reads, state);
            self.at.hash(state);
        }
    }

    /// The unresolved safety-net specification carried on a solve request.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Deadline {
        /// No safety net.
        Off,
        /// Stop once wall-clock time reaches this instant.
        Until(Instant),
        /// Stop once this duration has elapsed from solve start.
        After(Duration),
        /// Stop deterministically on a read-count countdown.
        Checks(Countdown),
    }

    impl Deadline {
        /// Resolves this deadline relative to `now` into a [`SafetyNet`].
        ///
        /// A `Duration` that overflows [`Instant`] resolves to [`SafetyNet::Off`].
        pub fn resolve(self, now: Instant) -> SafetyNet {
            match self {
                Deadline::Off => SafetyNet::Off,
                Deadline::Until(deadline) => SafetyNet::Until(deadline),
                Deadline::After(span) => now
                    .checked_add(span)
                    .map_or(SafetyNet::Off, SafetyNet::Until),
                Deadline::Checks(countdown) => SafetyNet::Checks(countdown),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::control::net;

        fn leaked() -> &'static AtomicU64 {
            Box::leak(Box::new(AtomicU64::new(0)))
        }

        #[test]
        fn a_countdown_fires_on_its_read_and_stays_fired_counting_every_read() {
            let reads = |at| {
                let counter = leaked();
                let net = net::SafetyNet::Checks(net::Countdown::new(counter, at));
                let fired = (0..6).map(|_| net.fired()).collect::<Vec<_>>();
                (fired, counter.load(Ordering::Relaxed))
            };

            assert_eq!(reads(0), (vec![true; 6], 6));
            assert_eq!(reads(1), (vec![true; 6], 6));
            assert_eq!(reads(3), (vec![false, false, true, true, true, true], 6));
            assert_eq!(reads(u64::MAX), (vec![false; 6], 6));
        }

        #[test]
        fn countdowns_are_equal_only_on_one_counter_and_read() {
            let first = leaked();
            let second = leaked();
            let countdowns = [(first, 4), (first, 4), (second, 4), (first, 5)]
                .map(|(counter, at)| net::Countdown::new(counter, at));

            assert_eq!(countdowns[0], countdowns[1]);
            assert_ne!(countdowns[0], countdowns[2]);
            assert_ne!(countdowns[0], countdowns[3]);
            assert!(!countdowns[1].fired());
            assert!(!countdowns[0].fired());
            assert!(!countdowns[0].fired());
            assert!(countdowns[1].fired());
            assert!(!countdowns[2].fired());
            assert_eq!(first.load(Ordering::Relaxed), 4);
        }
    }
}

pub mod stop {
    //! Stop causes reported when a method or sub-phase halts with work remaining.

    /// Why a method or sub-phase stopped with work left.
    ///
    /// `Clock`, `Memory`, `Limit`, and `Abort` end the enclosing job; `Frame` ends only the
    /// innermost hard deadline frame pushed for a sub-phase and is never recorded as the job's stop.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Cause {
        /// The wall-clock safety net fired.
        Clock,
        /// The job's tree memory budget was exceeded.
        Memory,
        /// The job's hard work limit was reached.
        Limit,
        /// The caller aborted the solve.
        Abort,
        /// A sub-phase's hard deadline frame was reached.
        Frame,
    }
}
