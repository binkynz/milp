//! Cutting-plane loop configuration, gain tests, caps, holds, and replayable presets.

pub mod implied {
    //! Implied-bound cut family thresholds and binary probing settings.

    use crate::cut::gomory::settings as gomory_settings;
    use crate::lp::structure::implied_bound;
    use crate::model::ratio;

    /// Configuration for the implied-bound cut family and optional root binary probing.
    ///
    /// The family only runs when [`crate::cut::Family::Implied`] is enabled in
    /// [`crate::cut::families::Families`]. None of these fields affect cut validity.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Implied {
        /// How many violated cuts each column side offers in one round.
        pub per_side: PerSide,
        /// Minimum Euclidean efficacy required for an implied-bound cut to be kept.
        pub min_efficacy: ratio::Ratio,
        /// Maximum implied-bound cuts kept per round (most efficacious first).
        pub per_round: gomory_settings::Count,
        /// Maximum implied-bound records extracted from one row side.
        pub pairs: gomory_settings::Count,
        /// Whether the root probes binaries for multi-row implied bounds.
        pub probe: Probe,
        /// Base probing entries allowed per problem column.
        pub effort: gomory_settings::Count,
        /// Additive column offset applied when scaling probing effort.
        pub offset: gomory_settings::Count,
        /// Adaptive yield-scaling band applied to probing effort.
        pub band: implied_bound::Band,
        /// Entry cap for probing one value of one binary variable.
        pub per_probe: gomory_settings::Count,
        /// Optional hard work cap in limit units replacing the effort base.
        pub hard: Option<gomory_settings::Count>,
    }

    impl Default for Implied {
        fn default() -> Implied {
            Implied {
                per_side: PerSide::Tightest,
                min_efficacy: ratio::Ratio::new(1, 10_000).unwrap_or(ratio::Ratio::ZERO),
                per_round: gomory_settings::Count::new(200),
                pairs: gomory_settings::Count::new(64),
                probe: Probe::Off,
                effort: gomory_settings::Count::new(3_333),
                offset: gomory_settings::Count::new(10_000),
                band: implied_bound::Band::SUCCESS,
                per_probe: gomory_settings::Count::new(4_096),
                hard: None,
            }
        }
    }

    /// Which violated implied-bound cuts a single column side offers in a round.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum PerSide {
        /// Offer only the single cut with the tightest right-hand side at the LP point.
        Tightest,
        /// Offer every implied-bound cut violated at the LP point.
        All,
    }

    /// Whether the level's root probes binary variables for multi-row implied bounds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Probe {
        /// Extract implied bounds only from single rows.
        Off,
        /// Also run bounded binary probing over the problem's rows.
        On,
    }
}
pub mod node {
    //! Node-level cut separation, pool scanning, and local-store limit settings.

    use crate::cut::settings;

    /// Configuration for cutting-plane rounds and pool scans executed at search tree nodes.
    ///
    /// Defaults to node separation and pool scanning disabled.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Node {
        /// Whether node-level cut rounds run at tree nodes.
        pub separation: Separation,
        /// Consecutive stalled rounds that terminate a node cut loop.
        pub stall_rounds: u64,
        /// Maximum local-store rows as a share of the problem's row count.
        pub max_rows: settings::Share,
        /// Whether node rounds re-offer deactivated pool cuts.
        pub pool_scan: Scan,
        /// Depth stride between node pool scans when [`Node::pool_scan`] is [`Scan::On`].
        pub pool_freq: u32,
        /// Whether node rounds also run Gomory tableau separation and over which boxes.
        pub gomory: Gomory,
        /// Whether node-round Gomory tableau work follows root aside accounting or is charged directly.
        pub aside: Aside,
        /// Optional cap on node-round work as a share of total tree node-action work.
        pub work: Option<settings::Share>,
        /// Minimum tree nodes processed before node-level cut rounds run.
        pub min_nodes: u64,
        /// Optional maximum node depth (`0` = root) at which node-level cut rounds run.
        pub max_depth: Option<u32>,
    }

    impl Default for Node {
        fn default() -> Node {
            Node {
                separation: Separation::Off,
                stall_rounds: 1,
                max_rows: settings::Share::new(1, 10).unwrap_or_default(),
                pool_scan: Scan::Off,
                pool_freq: 10,
                gomory: Gomory::Off,
                aside: Aside::Root,
                work: None,
                min_nodes: 0,
                max_depth: None,
            }
        }
    }

    impl Node {
        /// Returns a conservative tree-node cut separation and pool-scanning preset.
        pub const fn tree_least() -> Node {
            Node {
                separation: Separation::On,
                stall_rounds: 1,
                max_rows: settings::Share::ONE_TENTH,
                pool_scan: Scan::On,
                pool_freq: 4,
                gomory: Gomory::Local,
                aside: Aside::Root,
                work: Some(settings::Share::ONE_FIFTH),
                min_nodes: 0,
                max_depth: None,
            }
        }

        /// Computes the maximum number of local cut rows kept in the engine for `rows` problem rows.
        ///
        /// Always returns at least `1`.
        pub fn limit(&self, rows: u64) -> u64 {
            let share = u128::from(rows) * u128::from(self.max_rows.numerator())
                / u128::from(self.max_rows.denominator().max(1));

            u64::try_from(share).unwrap_or(u64::MAX).max(1)
        }

        /// Returns whether a tree node at `depth` scans the pool for re-offered cuts.
        pub fn scans(&self, depth: u32) -> bool {
            self.pool_scan == Scan::On && depth.checked_rem(self.pool_freq).unwrap_or(1) == 0
        }
    }

    /// Work-accounting mode for Gomory tableau passes executed inside node rounds.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Aside {
        /// Follow the root Gomory settings' aside policy.
        #[default]
        Root,
        /// Charge every unit of node-round Gomory work directly to the node's slice.
        Charged,
    }

    /// Gomory tableau separation mode inside node cut rounds.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Gomory {
        /// Never run Gomory cuts at tree nodes.
        #[default]
        Off,
        /// Measure from level-entry boxes so derived cuts hold globally and enter the shared pool.
        Global,
        /// Measure from the node's narrowed boxes so derived cuts enter the level's local store.
        Local,
    }

    /// Whether a node round re-offers deactivated pool cuts.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Scan {
        /// Do not scan the cut pool at nodes.
        #[default]
        Off,
        /// Re-offer violated pool cuts at nodes matching [`Node::pool_freq`].
        On,
    }

    /// Whether branch-and-bound runs cutting-plane rounds at tree nodes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Separation {
        /// Run cutting planes at the root only.
        #[default]
        Off,
        /// Run cutting-plane rounds at eligible tree nodes.
        On,
    }
}
pub mod purge {
    //! Cut-row deactivation, aging, re-offering, and retirement settings.

    /// Configuration controlling when active cut rows are deactivated from the LP and re-offered.
    ///
    /// Deactivating rows only relaxes the LP and never affects cut validity. All triggers default to
    /// off.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Purge {
        /// Whether basic cut rows are deactivated when the root loop ends.
        pub root: Root,
        /// Whether freshly appended cut rows that are basic after their round are deactivated.
        pub cleanup: Cleanup,
        /// Optional consecutive-basic optimum count after which an active cut row is deactivated.
        pub lp_age: Option<Age>,
        /// Whether basic cut rows are deactivated after a new incumbent is found.
        pub incumbent: Incumbent,
        /// Whether cut rows beaten by a tighter parallel cut are deactivated.
        pub dominated: Dominated,
        /// Whether deactivated/pooled cut rows compete again when violated.
        pub reoffer: Reoffer,
        /// Optional pool-scan age limit after which an unused pooled cut is retired.
        pub pool_age: Option<Age>,
        /// Starting pool age assigned when a cut row leaves the LP or ages are reset.
        pub start: Age,
        /// Which pool scans increment a pooled row's age.
        pub age_on: AgeOn,
    }

    impl Purge {
        /// Returns a standard root-cleanup, LP-aging, dominance, and re-offering preset.
        pub const fn standard() -> Purge {
            Purge {
                root: Root::Basic,
                cleanup: Cleanup::Off,
                lp_age: Some(Age::new(4)),
                incumbent: Incumbent::Off,
                dominated: Dominated::Deactivated,
                reoffer: Reoffer::On,
                pool_age: Some(Age::new(8)),
                start: Age::new(0),
                age_on: AgeOn::NotViolated,
            }
        }

        /// Returns whether any setting requires inspecting basis statuses at each round's optimum.
        pub fn reads(&self) -> bool {
            self.cleanup == Cleanup::New
                || self.lp_age.is_some()
                || self.incumbent == Incumbent::Basic
                || self.dominated == Dominated::Deactivated
        }
    }

    /// Count of consecutive LP optima or pool scans used to age cut rows.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Age(u16);

    impl Age {
        /// Creates an age counter with initial value `count`.
        pub const fn new(count: u16) -> Age {
            Age(count)
        }

        /// Returns the underlying count.
        pub fn get(self) -> u16 {
            self.0
        }

        pub(crate) fn older(self) -> Age {
            Age(self.0.saturating_add(1))
        }
    }

    /// Which pool scans increment a deactivated row's pool age.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum AgeOn {
        /// Age only when a scan finds the row satisfied.
        #[default]
        NotViolated,
        /// Age whenever a scan does not select the row (whether satisfied or violated).
        NotSelected,
    }

    /// Whether newly appended cuts that are basic at their round's optimum are deactivated.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Cleanup {
        /// Keep newly appended basic cuts active.
        #[default]
        Off,
        /// Queue newly appended basic cuts for deactivation before the next round.
        New,
    }

    /// Whether cut rows dominated by a tighter row in the same direction remain active or leave the LP.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Dominated {
        /// Keep dominated cut rows active in the LP.
        #[default]
        Kept,
        /// Queue dominated cut rows for deactivation.
        Deactivated,
    }

    /// Whether all basic cut rows are deactivated at the first optimum after a new incumbent.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Incumbent {
        /// Leave basic cut rows active after incumbent updates.
        #[default]
        Off,
        /// Queue all basic cut rows for deactivation after a new incumbent.
        Basic,
    }

    /// Whether deactivated cut rows compete again in selection when violated.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Reoffer {
        /// Do not re-offer deactivated rows.
        #[default]
        Off,
        /// Re-offer violated rows out of the LP alongside freshly separated cuts.
        On,
    }

    /// Whether basic cut rows are deactivated at the end of the root cutting-plane loop.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Root {
        /// Keep basic cut rows active when handing the LP to branch-and-bound.
        #[default]
        Off,
        /// Deactivate basic cut rows when the root loop terminates at an optimum.
        Basic,
    }
}
pub mod selection {
    //! Cut candidate scoring, parallelism filtering, persistence, and selection rules.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.
    //! - Giuseppe Andreello, Alberto Caprara, Matteo Fischetti (2007). Embedding {0,½}-cuts in a branch-and-cut framework: a computational study. INFORMS Journal on Computing 19(2):229-238.

    use std::cmp::Ordering;

    /// Configuration for ranking and filtering separated cut candidates in each round.
    ///
    /// None of these fields affect cut validity; default values reproduce standard greedy efficacy
    /// selection with loose parallelism filtering.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Selection {
        /// Maximum normal-cosine parallelism permitted against previously kept cuts.
        pub parallel: Parallel,
        /// Ranking score applied to efficacious candidates.
        pub score: Score,
        /// Whether lower-scoring candidates must persist across consecutive rounds to enter.
        pub persistence: Persistence,
        /// Whether to select the best cut per fractional integer column instead of greedy parallelism.
        pub per_column: PerColumn,
    }

    impl Selection {
        /// Returns an orthogonality-filtered integral-weighted selection preset.
        pub const fn orthogonal() -> Selection {
            Selection {
                parallel: Parallel::Tight,
                score: Score::Integral,
                persistence: Persistence::On,
                per_column: PerColumn::Off,
            }
        }
    }

    /// Maximum cosine similarity between normals of a candidate cut and an already-kept cut.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Parallel {
        /// Reject candidates with cosine `>= 0.99` against a kept cut.
        #[default]
        Loose,
        /// Reject candidates with cosine `>= 0.50` against a kept cut.
        Half,
        /// Reject candidates with cosine `>= 0.10`, or `>= 0.90` for near-best candidates.
        Tight,
    }

    impl Parallel {
        /// Fraction of the round's best score required to qualify as near-best.
        pub const NEAR_BEST: f64 = 0.5;
        const LOOSE: f64 = 0.99;
        const HALF: f64 = 0.5;
        const TIGHT: f64 = 0.1;
        const TIGHT_NEAR: f64 = 0.9;

        /// Returns whether a candidate of `score` (with round maximum `best`) is too close to a kept
        /// cut at normal cosine `cosine`.
        ///
        /// Returns `true` for non-comparable (`NaN`) cosines.
        pub fn too_close(self, cosine: f64, score: f64, best: f64) -> bool {
            self.too_close_scaled(cosine, score, best, 1.0)
        }

        pub(crate) fn too_close_scaled(
            self,
            cosine: f64,
            score: f64,
            best: f64,
            max_cosine_scale: f64,
        ) -> bool {
            let bound = match self {
                Parallel::Loose => Parallel::LOOSE,
                Parallel::Half => Parallel::HALF,
                Parallel::Tight if score >= Parallel::NEAR_BEST * best => Parallel::TIGHT_NEAR,
                Parallel::Tight => Parallel::TIGHT,
            } * max_cosine_scale.clamp(0.1, 1.0);

            cosine.partial_cmp(&bound) != Some(Ordering::Less)
        }
    }

    /// Whether to pick the top-ranked cut per fractional integer column instead of greedy parallelism.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum PerColumn {
        /// Use the standard greedy pass with parallelism filtering.
        #[default]
        Off,
        /// Keep the best-ranked cut touching each fractional integer column before applying caps.
        On,
    }

    /// Whether mid-ranked candidates must have been violated in the previous round as well.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Persistence {
        /// Allow candidates based solely on the current round.
        #[default]
        Off,
        /// Require candidates scoring below [`Parallel::NEAR_BEST`] of the best to have persisted from
        /// the prior round.
        On,
    }

    /// Ranking metric used to order efficacious cut candidates within a round.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Score {
        /// Rank purely by Euclidean efficacy.
        #[default]
        Efficacy,
        /// Rank by violation divided by the norm of terms whose columns are off their minimizing bound.
        Movable,
        /// Rank by efficacy scaled by `1.0 + 0.25 * integral_fraction`.
        Integral,
    }
}

#[cfg(any(test, feature = "testing"))]
use std::cell::Cell;

use crate::control::work;

/// Top-level cutting-plane loop settings controlling stopping, caps, purging, holds, selection,
/// node rounds, implied-bound separation, and append batching.
///
/// None of these fields affect cut validity; every derived cut is rebuilt exactly from problem
/// rows and column boxes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Gain test used to classify rounds as making progress or stalling.
    pub gain: Gain,
    /// Per-round and total cut count and nonzero caps.
    pub caps: Caps,
    /// Cut-row deactivation and re-offering policy.
    pub purge: purge::Purge,
    /// Level-hold rebuild and age-reset behavior.
    pub hold: Hold,
    /// Candidate scoring, parallelism filtering, persistence, and per-column selection rules.
    pub selection: selection::Selection,
    /// Minimum share of the gap a round must close to count as progress.
    pub share: Share,
    /// Gap reference used when no incumbent solution is available.
    pub reference: Reference,
    /// Node-level cut separation and pool scanning settings.
    pub node: node::Node,
    /// Implied-bound cut family thresholds and binary probing controls.
    pub implied: implied::Implied,
    /// Whether a round's cuts are appended row-by-row or as a single batch.
    pub append: Append,
    /// Deterministic cap on root cutting-plane work relative to the initial LP solve.
    pub work_cap: WorkCap,
    /// Whether the root cut loop applies reduced-cost fixing, implied-bound promotion, and propagation.
    pub root_fixing: RootFixing,
}

impl Settings {
    /// Returns a balanced cutting-plane loop preset with purging, orthogonal selection, and node cuts.
    pub fn balanced() -> Settings {
        Settings {
            gain: Gain::Float,
            caps: Caps::EngineNonzeros,
            purge: purge::Purge::standard(),
            hold: Hold {
                rebuild: Rebuild::Needed,
                reset_ages: ResetAges::Off,
            },
            selection: selection::Selection::orthogonal(),
            share: Share::ONE_THOUSANDTH,
            reference: Reference::Size,
            node: node::Node::tree_least(),
            implied: implied::Implied::default(),
            append: Append::Batch,
            work_cap: WorkCap::Off,
            root_fixing: RootFixing::On,
        }
    }
}

/// Whether the root cutting-plane loop tightens bounds from reduced costs and implied-bound probing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RootFixing {
    /// Disabled (legacy behavior).
    #[default]
    Off,
    /// Promote root unconditional implied-bound tightenings and apply exact reduced-cost fixing
    /// with constraint propagation inside the root cut loop.
    On,
}

/// Deterministic cap halting the root cutting-plane loop after initial LP budget exhaustion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WorkCap {
    /// Do not cap root cut-loop work relative to the initial root LP solve.
    #[default]
    Off,
    /// Stop the root cut loop once cut-loop work spent exceeds `max(floor, multiple * rooted)`.
    Multiple {
        /// Multiplier applied to initial root LP solve work.
        multiple: u32,
        /// Minimum work allowance before the multiple cap engages.
        floor: work::Units,
    },
}

impl WorkCap {
    /// Returns `true` when `spent` exceeds the configured root cut-loop cap for `rooted`.
    pub fn exceeded(self, spent: work::Units, rooted: work::Units) -> bool {
        match self {
            WorkCap::Off => false,
            WorkCap::Multiple { multiple, floor } => {
                let limit = rooted
                    .get()
                    .saturating_mul(u64::from(multiple))
                    .max(floor.get());
                spent.get() > limit
            }
        }
    }
}

/// Strategy for appending a round's selected cuts into the node LP engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Append {
    /// Append cuts one row at a time, refactorizing per row.
    #[default]
    Rows,
    /// Append the round's cuts as a single batch with one refactorization.
    Batch,
}

/// Cap policy limiting how many cuts and nonzeros enter the LP engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Caps {
    /// Per-round count sized from all engine rows (including prior cut rows).
    #[default]
    Engine,
    /// Per-round count sized from engine rows plus a per-round nonzero cap from the problem.
    EngineNonzeros,
    /// Per-round and total row and nonzero caps sized strictly from problem rows and nonzeros.
    Problem,
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static PROPOSED: Cell<Cutoff> = const { Cell::new(Cutoff::Off) };
    static DROPPED: Cell<u64> = const { Cell::new(0) };
}

/// Thread-local test switch enabling a synthetic level-scoped cutoff cut at the root.
///
/// Compiled only under `cfg(any(test, feature = "testing"))`.
#[cfg(any(test, feature = "testing"))]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cutoff {
    /// Do not propose synthetic level-cutoff rows.
    #[default]
    Off,
    /// Propose the level's objective row at the incumbent cutoff once an incumbent exists.
    Proposed,
}

#[cfg(any(test, feature = "testing"))]
impl Cutoff {
    /// Replaces the current thread's cutoff-proposal switch and returns its previous value.
    pub fn set(cutoff: Cutoff) -> Cutoff {
        PROPOSED.with(|proposed| proposed.replace(cutoff))
    }

    /// Returns the current thread's cutoff-proposal switch.
    pub fn current() -> Cutoff {
        PROPOSED.with(Cell::get)
    }

    /// Returns and resets the number of pool records dropped by level holds on this thread.
    pub fn take_dropped() -> u64 {
        DROPPED.with(|dropped| dropped.replace(0))
    }

    pub(crate) fn dropped(count: usize) {
        DROPPED.with(|dropped| dropped.set(dropped.get().saturating_add(count as u64)));
    }
}

/// Gain test determining whether a re-solved cut round made enough progress to reset stalls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Gain {
    /// Floating-point dual-bound rise against the configured share of the gap or reference.
    #[default]
    Float,
    /// Exact integer rise on the level's grid against the configured share.
    Grid,
    /// Exact rise on a binary grid `Shift` halvings finer than integers.
    Scaled(Shift),
    /// Floating-point stalls combined with a limit on consecutive rounds without a grid step.
    Stepped(Stepped),
}

/// Binary scaling shift specifying how many halvings finer than integers [`Gain::Scaled`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Shift(u32);

impl From<u32> for Shift {
    fn from(halvings: u32) -> Shift {
        Shift(halvings)
    }
}

impl Shift {
    /// Returns the number of binary halvings.
    pub fn get(&self) -> u32 {
        self.0
    }
}

/// Limit and reach parameters for [`Gain::Stepped`].
///
/// Ends the root loop after `rounds` consecutive re-solved rounds that fail to advance the
/// proven grid bound by a full step while the incumbent stays at least `wide` steps away and
/// [`Stepped::AHEAD`] more rounds at the same rate would also not reach a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Stepped {
    rounds: u64,
    wide: u64,
}

impl Stepped {
    /// Lookahead horizon in rounds used to check whether the current rise rate is closing on a step.
    pub const AHEAD: f64 = 2.0;

    /// Constructs a stepped-gain rule, clamping `rounds` to at least `1`.
    pub fn new(rounds: u64, wide: u64) -> Stepped {
        Stepped {
            rounds: rounds.max(1),
            wide,
        }
    }

    /// Returns the maximum consecutive unstepped rounds allowed before ending the loop.
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Returns the minimum grid-step gap to the incumbent for an unstepped round to count.
    pub fn wide(&self) -> u64 {
        self.wide
    }

    pub(crate) fn counts(&self, gap: Option<i128>) -> bool {
        gap.is_none_or(|gap| gap >= i128::from(self.wide))
    }
}

/// Engine rebuild and age-reset settings applied when holding a lexicographic level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Hold {
    /// Whether holding a level rebuilds the LP engine only when needed or unconditionally.
    pub rebuild: Rebuild,
    /// Whether holding a level resets cut row LP and pool ages.
    pub reset_ages: ResetAges,
}

/// When a level hold triggers a fresh LP engine rebuild.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Rebuild {
    /// Rebuild only when at least one dropped pool record still has a row in the engine.
    #[default]
    Needed,
    /// Rebuild on every level hold, clearing deactivated rows as well.
    Always,
}

/// Whether a level hold resets every cut row's LP and pool ages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResetAges {
    /// Carry ages across lexicographic levels.
    #[default]
    Off,
    /// Reset LP ages to zero and pool ages to the purge start age on each hold.
    On,
}

/// Reference denominator used by gain tests when no incumbent solution stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Reference {
    /// Magnitude of the current bound (at least `1`).
    #[default]
    Size,
    /// Cumulative bound gain since the root loop's first optimum (at least `1`).
    Cumulative,
    /// Gap up to the shared state's proven level bound when higher, falling back to [`Reference::Size`].
    Proven,
}

/// Exact non-zero-denominator rational share `numerator / denominator`.
///
/// Defaults to `1 / 1000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Share {
    numerator: u32,
    denominator: u32,
}

impl Default for Share {
    fn default() -> Share {
        Share {
            numerator: 1,
            denominator: 1_000,
        }
    }
}

impl Share {
    pub(crate) const ONE_TENTH: Share = Share {
        numerator: 1,
        denominator: 10,
    };
    pub(crate) const ONE_FIFTH: Share = Share {
        numerator: 1,
        denominator: 5,
    };
    pub(crate) const ONE_THOUSANDTH: Share = Share {
        numerator: 1,
        denominator: 1_000,
    };

    /// Creates `numerator / denominator`, returning `None` if `denominator == 0`.
    pub fn new(numerator: u32, denominator: u32) -> Option<Share> {
        (denominator != 0).then_some(Share {
            numerator,
            denominator,
        })
    }

    /// Returns the numerator.
    pub fn numerator(&self) -> u32 {
        self.numerator
    }

    /// Returns the non-zero denominator.
    pub fn denominator(&self) -> u32 {
        self.denominator
    }

    /// Returns the floating-point approximation `numerator / denominator`.
    pub fn ratio(&self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator)
    }

    /// Tests exactly in `i128` whether `rise >= gap * (numerator / denominator)`.
    ///
    /// Returns `None` if either cross-multiplication overflows `i128`.
    pub fn reached(&self, rise: i128, gap: i128) -> Option<bool> {
        Some(
            rise.checked_mul(i128::from(self.denominator))?
                >= gap.checked_mul(i128::from(self.numerator))?,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::control::work;
    use crate::cut::settings;

    #[test]
    fn work_cap_exceeded_uses_floor_and_multiple() {
        assert!(!settings::WorkCap::Off.exceeded(work::Units::new(u64::MAX), work::Units::new(1)));

        let cap = settings::WorkCap::Multiple {
            multiple: 2,
            floor: work::Units::new(65_536),
        };
        assert!(!cap.exceeded(work::Units::new(65_536), work::Units::new(1_000)));
        assert!(cap.exceeded(work::Units::new(65_537), work::Units::new(1_000)));
        assert!(!cap.exceeded(work::Units::new(200_000), work::Units::new(100_000)));
        assert!(cap.exceeded(work::Units::new(200_001), work::Units::new(100_000)));
    }
}
