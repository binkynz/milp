//! Per-kind wall-time reference measure and family calibration fits over raw tally counts.

mod kind {
    use crate::control::{measure, tally};

    impl measure::Kind {
        /// All 46 work kinds in canonical order.
        pub const ALL: [measure::Kind; 46] = [
            measure::Kind::Touched,
            measure::Kind::Objective,
            measure::Kind::Bound,
            measure::Kind::Factored,
            measure::Kind::Eliminated,
            measure::Kind::Replaced,
            measure::Kind::Updated,
            measure::Kind::Pivots,
            measure::Kind::Refactored,
            measure::Kind::Nodes,
            measure::Kind::Undone,
            measure::Kind::Copied,
            measure::Kind::Keyed,
            measure::Kind::Scanned,
            measure::Kind::Decomposed,
            measure::Kind::Propagated,
            measure::Kind::Separated,
            measure::Kind::Classified,
            measure::Kind::Formed,
            measure::Kind::Structured,
            measure::Kind::Walked,
            measure::Kind::Derived,
            measure::Kind::Repaired,
            measure::Kind::Read,
            measure::Kind::Screen,
            measure::Kind::Hashed,
            measure::Kind::Polished,
            measure::Kind::Trailed,
            measure::Kind::Given,
            measure::Kind::Queued,
            measure::Kind::Completions,
            measure::Kind::Reuses,
            measure::Kind::Prepared,
            measure::Kind::CorrectedKernel,
            measure::Kind::CorrectedFraction,
            measure::Kind::CorrectedInteger,
            measure::Kind::WidenedKernel,
            measure::Kind::WidenedFraction,
            measure::Kind::WidenedInteger,
            measure::Kind::Verified,
            measure::Kind::Projected,
            measure::Kind::Shifted,
            measure::Kind::Fixed,
            measure::Kind::Narrowed,
            measure::Kind::Kept,
            measure::Kind::Accepted,
        ];

        /// Extracts the pooled raw count for this kind from `tally`.
        pub fn count(self, tally: &tally::Tally) -> u64 {
            let priced = tally.priced_apart();
            let apart = tally.counted_apart();
            let (completing, pumping) = (apart.completing_engine(), apart.pumping_engine());
            let engine = |own: u64, completing: u64, pumping: u64| {
                own.saturating_add(completing).saturating_add(pumping)
            };

            match self {
                measure::Kind::Touched => engine(
                    tally
                        .touched()
                        .saturating_sub(priced.objective())
                        .saturating_sub(priced.bound()),
                    apart.completing_touched(),
                    apart.pumping_touched(),
                ),
                measure::Kind::Objective => priced.objective(),
                measure::Kind::Bound => priced.bound(),
                measure::Kind::Factored => {
                    engine(apart.factored(), completing.factored(), pumping.factored())
                }
                measure::Kind::Eliminated => engine(
                    apart.eliminated(),
                    completing.eliminated(),
                    pumping.eliminated(),
                ),
                measure::Kind::Replaced => {
                    engine(apart.replaced(), completing.replaced(), pumping.replaced())
                }
                measure::Kind::Updated => {
                    engine(apart.updated(), completing.updated(), pumping.updated())
                }
                measure::Kind::Pivots => engine(
                    tally.pivots(),
                    apart.completing_pivots(),
                    apart.pumping_pivots(),
                ),
                measure::Kind::Refactored => tally.refactored(),
                measure::Kind::Nodes => tally.nodes(),
                measure::Kind::Undone => apart.undone(),
                measure::Kind::Copied => apart.copied(),
                measure::Kind::Keyed => apart.keyed(),
                measure::Kind::Scanned => tally.scanned().saturating_add(tally.removed()),
                measure::Kind::Decomposed => apart.decomposed(),
                measure::Kind::Propagated => tally
                    .propagated()
                    .saturating_add(tally.analysed())
                    .saturating_add(tally.conflicted())
                    .saturating_add(tally.objective_read())
                    .saturating_add(tally.stored()),
                measure::Kind::Separated => tally.separated(),
                measure::Kind::Classified => priced.classified(),
                measure::Kind::Formed => apart.formed(),
                measure::Kind::Structured => apart.structured(),
                measure::Kind::Walked => apart.walked(),
                measure::Kind::Derived => apart.derived(),
                measure::Kind::Repaired => tally.repaired(),
                measure::Kind::Read => tally
                    .entries()
                    .saturating_sub(priced.screened())
                    .saturating_add(tally.screened()),
                measure::Kind::Screen => priced.screened(),
                measure::Kind::Hashed => apart.hashed(),
                measure::Kind::Polished => tally.polished_entries(),
                measure::Kind::Trailed => tally.trailed(),
                measure::Kind::Given => tally.given(),
                measure::Kind::Queued => tally.queued(),
                measure::Kind::Completions => priced.completions(),
                measure::Kind::Reuses => priced.reuses(),
                measure::Kind::Prepared => apart.prepared(),
                measure::Kind::CorrectedKernel => tally.correction().kernel,
                measure::Kind::CorrectedFraction => tally.correction().fraction,
                measure::Kind::CorrectedInteger => tally.correction().integer,
                measure::Kind::WidenedKernel => tally.correction().wide_kernel,
                measure::Kind::WidenedFraction => tally.correction().wide_fraction,
                measure::Kind::WidenedInteger => tally.correction().wide_integer,
                measure::Kind::Verified => tally.correction().verified,
                measure::Kind::Projected => tally.correction().projected,
                measure::Kind::Shifted => tally.correction().shifted,
                measure::Kind::Fixed => tally.fixed(),
                measure::Kind::Narrowed => tally.narrowed(),
                measure::Kind::Kept => tally.kept(),
                measure::Kind::Accepted => tally.accepted(),
            }
        }

        /// Relative array-access prior per 64 elements, or `None` for per-event kinds.
        pub fn prior_per_64(self) -> Option<u32> {
            match self {
                measure::Kind::Pivots
                | measure::Kind::Refactored
                | measure::Kind::Nodes
                | measure::Kind::Completions
                | measure::Kind::Reuses => None,
                measure::Kind::Touched
                | measure::Kind::Objective
                | measure::Kind::Walked
                | measure::Kind::Trailed
                | measure::Kind::Given
                | measure::Kind::Narrowed
                | measure::Kind::Kept => Some(1),
                measure::Kind::Propagated | measure::Kind::Repaired | measure::Kind::Polished => {
                    Some(3)
                }
                measure::Kind::Bound
                | measure::Kind::Factored
                | measure::Kind::Eliminated
                | measure::Kind::Replaced
                | measure::Kind::Updated
                | measure::Kind::Undone
                | measure::Kind::Copied
                | measure::Kind::Keyed
                | measure::Kind::Scanned
                | measure::Kind::Decomposed
                | measure::Kind::Separated
                | measure::Kind::Classified
                | measure::Kind::Formed
                | measure::Kind::Structured
                | measure::Kind::Derived
                | measure::Kind::Read
                | measure::Kind::Screen
                | measure::Kind::Hashed
                | measure::Kind::Queued
                | measure::Kind::Prepared
                | measure::Kind::Fixed
                | measure::Kind::Accepted => Some(2),
                measure::Kind::CorrectedInteger => Some(12),
                measure::Kind::CorrectedKernel => Some(18),
                measure::Kind::WidenedInteger | measure::Kind::Shifted => Some(112),
                measure::Kind::Verified => Some(4),
                measure::Kind::Projected => Some(56),
                measure::Kind::WidenedKernel => Some(168),
                measure::Kind::CorrectedFraction | measure::Kind::WidenedFraction => Some(256),
            }
        }

        /// Returns the calibration [`measure::Family`] this kind belongs to, or `None` for per-event
        /// kinds.
        pub fn family(self) -> Option<measure::Family> {
            match self {
                measure::Kind::Pivots
                | measure::Kind::Refactored
                | measure::Kind::Nodes
                | measure::Kind::Completions
                | measure::Kind::Reuses => None,
                measure::Kind::Touched | measure::Kind::Objective | measure::Kind::Bound => {
                    Some(measure::Family::Engine)
                }
                measure::Kind::Factored | measure::Kind::Eliminated | measure::Kind::Replaced => {
                    Some(measure::Family::Factorisation)
                }
                measure::Kind::Updated => Some(measure::Family::Update),
                measure::Kind::Undone
                | measure::Kind::Copied
                | measure::Kind::Keyed
                | measure::Kind::Trailed
                | measure::Kind::Given
                | measure::Kind::Queued
                | measure::Kind::Fixed
                | measure::Kind::Narrowed
                | measure::Kind::Kept
                | measure::Kind::Accepted => Some(measure::Family::Node),
                measure::Kind::Scanned => Some(measure::Family::Scan),
                measure::Kind::Decomposed => Some(measure::Family::Detection),
                measure::Kind::Propagated => Some(measure::Family::Propagation),
                measure::Kind::Separated
                | measure::Kind::Classified
                | measure::Kind::Formed
                | measure::Kind::Structured
                | measure::Kind::Walked
                | measure::Kind::Derived => Some(measure::Family::Cut),
                measure::Kind::Repaired => Some(measure::Family::Repair),
                measure::Kind::Read
                | measure::Kind::Screen
                | measure::Kind::Hashed
                | measure::Kind::Prepared => Some(measure::Family::Setup),
                measure::Kind::Polished => Some(measure::Family::Polish),
                measure::Kind::CorrectedKernel
                | measure::Kind::CorrectedFraction
                | measure::Kind::CorrectedInteger
                | measure::Kind::WidenedKernel
                | measure::Kind::WidenedFraction
                | measure::Kind::WidenedInteger
                | measure::Kind::Verified
                | measure::Kind::Projected
                | measure::Kind::Shifted => Some(measure::Family::Correction),
            }
        }
    }
}

use crate::control::{clock, tally, work};

/// Per-kind reference wall-time pricing weights over raw [`tally::Tally`] counts.
///
/// Used for measurement and calibration reference; schedule charges stay in [`work::Weights`]
/// units while live job limits are backed by [`clock::TickClock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Measure {
    /// Engine touched entries per 64.
    pub touched_per_64: u32,
    /// Engine working-objective entries per 1,024.
    pub objective_per_1024: u32,
    /// Engine exact-bound entries per 64.
    pub bound_per_64: u32,
    /// Factorisation fill entries per 1,024.
    pub factored_per_1024: u32,
    /// Factorisation elimination entries per 1,024.
    pub eliminated_per_1024: u32,
    /// Basis-factor replacement entries per 1,024.
    pub replaced_per_1024: u32,
    /// Basis update entries per 1,024.
    pub updated_per_1024: u32,
    /// Flat weight per simplex pivot.
    pub pivot: u32,
    /// Refactorised rows per 64.
    pub refactored_per_64: u32,
    /// Flat weight per search node visited.
    pub node: u32,
    /// Trail undo entries per 1,024.
    pub undone_per_1024: u32,
    /// Node path copy entries per 1,024.
    pub copied_per_1024: u32,
    /// Open-node queue keying entries per 1,024.
    pub keyed_per_1024: u32,
    /// Scanned and removed entries per 64.
    pub scanned_per_64: u32,
    /// Decomposition tree-build entries per 1,024.
    pub decomposed_per_1024: u32,
    /// Propagated entries per 64.
    pub propagated_per_64: u32,
    /// Cut-separation entries per 64.
    pub separated_per_64: u32,
    /// Row-classification entries per 64.
    pub classified_per_64: u32,
    /// Excess-form formation entries per 1,024.
    pub formed_per_1024: u32,
    /// Cut-loop structure entries per 64.
    pub structured_per_64: u32,
    /// Clique-walk entries per 1,024.
    pub walked_per_1024: u32,
    /// Exact cut-derivation entries per 1,024.
    pub derived_per_1024: u32,
    /// Repair move entries per 64.
    pub repaired_per_64: u32,
    /// Problem-formation read entries per 64.
    pub read_per_64: u32,
    /// Column-stage screen entries per 64.
    pub screen_per_64: u32,
    /// Column-stage hash/sort entries per 1,024.
    pub hashed_per_1024: u32,
    /// Post-member polish entries per 64.
    pub polished_per_64: u32,
    /// Trail entries recorded per 1,024.
    pub trailed_per_1024: u32,
    /// Store-implied bound entries per 1,024.
    pub given_per_1024: u32,
    /// Queued entries per 1,024.
    pub queued_per_1024: u32,
    /// Flat weight per fresh completion run.
    pub completion: u32,
    /// Flat weight per kept completion reuse.
    pub reuse: u32,
    /// Completion preparation entries per 1,024.
    pub prepared_per_1024: u32,
    /// 384-bit correction kernel eliminations per 64.
    pub corrected_kernel_per_64: u32,
    /// 384-bit correction fraction operations per 64.
    pub corrected_fraction_per_64: u32,
    /// 384-bit correction integer operations per 64.
    pub corrected_integer_per_64: u32,
    /// Wide correction kernel eliminations per 64.
    pub widened_kernel_per_64: u32,
    /// Wide correction fraction operations per 64.
    pub widened_fraction_per_64: u32,
    /// Wide correction integer operations per 64.
    pub widened_integer_per_64: u32,
    /// Root shift interior-point checks per 64.
    pub verified_per_64: u32,
    /// Root shift projections per 64.
    pub projected_per_64: u32,
    /// Root shift multiplications per 64.
    pub shifted_per_64: u32,
    /// Reduced-cost fixing entries per 1,024.
    pub fixed_per_1024: u32,
    /// Domain narrowing entries per 1,024.
    pub narrowed_per_1024: u32,
    /// Kept basis/optimum entries per 1,024.
    pub kept_per_1024: u32,
    /// Reported acceptance entries per 1,024.
    pub accepted_per_1024: u32,
    /// Per-family calibration multipliers against kind priors.
    pub fit: Fit,
}

impl Measure {
    /// Calibrated reference unit shared with [`clock::TickClock::CALIBRATED`].
    pub const CALIBRATED: work::Units = clock::TickClock::CALIBRATED;

    /// Returns the pricing [`Rate`] for `kind`.
    pub fn rate(&self, kind: Kind) -> Rate {
        match kind {
            Kind::Touched => Rate::Per64(self.touched_per_64),
            Kind::Objective => Rate::Per1024(self.objective_per_1024),
            Kind::Bound => Rate::Per64(self.bound_per_64),
            Kind::Factored => Rate::Per1024(self.factored_per_1024),
            Kind::Eliminated => Rate::Per1024(self.eliminated_per_1024),
            Kind::Replaced => Rate::Per1024(self.replaced_per_1024),
            Kind::Updated => Rate::Per1024(self.updated_per_1024),
            Kind::Pivots => Rate::PerEvent(self.pivot),
            Kind::Refactored => Rate::Per64(self.refactored_per_64),
            Kind::Nodes => Rate::PerEvent(self.node),
            Kind::Undone => Rate::Per1024(self.undone_per_1024),
            Kind::Copied => Rate::Per1024(self.copied_per_1024),
            Kind::Keyed => Rate::Per1024(self.keyed_per_1024),
            Kind::Scanned => Rate::Per64(self.scanned_per_64),
            Kind::Decomposed => Rate::Per1024(self.decomposed_per_1024),
            Kind::Propagated => Rate::Per64(self.propagated_per_64),
            Kind::Separated => Rate::Per64(self.separated_per_64),
            Kind::Classified => Rate::Per64(self.classified_per_64),
            Kind::Formed => Rate::Per1024(self.formed_per_1024),
            Kind::Structured => Rate::Per64(self.structured_per_64),
            Kind::Walked => Rate::Per1024(self.walked_per_1024),
            Kind::Derived => Rate::Per1024(self.derived_per_1024),
            Kind::Repaired => Rate::Per64(self.repaired_per_64),
            Kind::Read => Rate::Per64(self.read_per_64),
            Kind::Screen => Rate::Per64(self.screen_per_64),
            Kind::Hashed => Rate::Per1024(self.hashed_per_1024),
            Kind::Polished => Rate::Per64(self.polished_per_64),
            Kind::Trailed => Rate::Per1024(self.trailed_per_1024),
            Kind::Given => Rate::Per1024(self.given_per_1024),
            Kind::Queued => Rate::Per1024(self.queued_per_1024),
            Kind::Completions => Rate::PerEvent(self.completion),
            Kind::Reuses => Rate::PerEvent(self.reuse),
            Kind::Prepared => Rate::Per1024(self.prepared_per_1024),
            Kind::CorrectedKernel => Rate::Per64(self.corrected_kernel_per_64),
            Kind::CorrectedFraction => Rate::Per64(self.corrected_fraction_per_64),
            Kind::CorrectedInteger => Rate::Per64(self.corrected_integer_per_64),
            Kind::WidenedKernel => Rate::Per64(self.widened_kernel_per_64),
            Kind::WidenedFraction => Rate::Per64(self.widened_fraction_per_64),
            Kind::WidenedInteger => Rate::Per64(self.widened_integer_per_64),
            Kind::Verified => Rate::Per64(self.verified_per_64),
            Kind::Projected => Rate::Per64(self.projected_per_64),
            Kind::Shifted => Rate::Per64(self.shifted_per_64),
            Kind::Fixed => Rate::Per1024(self.fixed_per_1024),
            Kind::Narrowed => Rate::Per1024(self.narrowed_per_1024),
            Kind::Kept => Rate::Per1024(self.kept_per_1024),
            Kind::Accepted => Rate::Per1024(self.accepted_per_1024),
        }
    }

    /// Prices all raw counts in `tally`, rounding each kind up independently; ignores charged-only
    /// unit fields.
    pub fn units(&self, tally: &tally::Tally) -> work::Units {
        let counts = tally.counts();

        Kind::ALL.iter().fold(work::Units::new(0), |units, kind| {
            units.add(self.rate(*kind).price(kind.count(&counts)))
        })
    }

    /// Returns every [`Kind`] whose configured rate falls outside `[0.5x, 2.0x]` of its family's
    /// multiplier times its prior.
    pub fn outside_band(&self) -> Vec<Kind> {
        Kind::ALL
            .iter()
            .copied()
            .filter(|kind| {
                let (Some(family), Some(prior), Some(weight)) = (
                    kind.family(),
                    kind.prior_per_64(),
                    self.rate(*kind).per_1024(),
                ) else {
                    return false;
                };
                let scaled = u64::from(self.fit.multiplier_per_1024(family))
                    .saturating_mul(u64::from(prior));

                scaled < weight.saturating_mul(32) || scaled > weight.saturating_mul(128)
            })
            .collect()
    }
}

impl Default for Measure {
    fn default() -> Measure {
        Measure {
            touched_per_64: 1,
            objective_per_1024: 16,
            bound_per_64: 2,
            factored_per_1024: 8,
            eliminated_per_1024: 8,
            replaced_per_1024: 8,
            updated_per_1024: 27,
            pivot: 89,
            refactored_per_64: 0,
            node: 47,
            undone_per_1024: 341,
            copied_per_1024: 341,
            keyed_per_1024: 341,
            scanned_per_64: 2,
            decomposed_per_1024: 41,
            propagated_per_64: 12,
            separated_per_64: 20,
            classified_per_64: 20,
            formed_per_1024: 318,
            structured_per_64: 20,
            walked_per_1024: 159,
            derived_per_1024: 318,
            repaired_per_64: 19,
            read_per_64: 24,
            screen_per_64: 24,
            hashed_per_1024: 383,
            polished_per_64: 5,
            trailed_per_1024: 170,
            given_per_1024: 170,
            queued_per_1024: 341,
            completion: 0,
            reuse: 800,
            prepared_per_1024: 383,
            corrected_kernel_per_64: 37,
            corrected_fraction_per_64: 251,
            corrected_integer_per_64: 9,
            widened_kernel_per_64: 225,
            widened_fraction_per_64: 347,
            widened_integer_per_64: 85,
            verified_per_64: 6,
            projected_per_64: 42,
            shifted_per_64: 77,
            fixed_per_1024: 341,
            narrowed_per_1024: 86,
            kept_per_1024: 170,
            accepted_per_1024: 341,
            fit: Fit {
                engine: 1_024,
                factorisation: 243,
                update: 866,
                node: 10_906,
                scan: 870,
                detection: 1_326,
                propagation: 3_988,
                cut: 10_163,
                repair: 6_589,
                setup: 12_254,
                polish: 1_606,
                correction: 1_157,
            },
        }
    }
}

/// A family of solver loops sharing one calibration multiplier over their per-kind priors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    /// LP engine solves (reference unit `1,024`).
    Engine,
    /// LU basis factorisations.
    Factorisation,
    /// Basis updates.
    Update,
    /// Branch-and-bound node bookkeeping.
    Node,
    /// Linear scans.
    Scan,
    /// Structure and decomposition detection.
    Detection,
    /// Bound and conflict propagation.
    Propagation,
    /// Cutting-plane preparation and separation.
    Cut,
    /// Guided breakout repair heuristics.
    Repair,
    /// Problem formation and screening setup.
    Setup,
    /// Post-member primal polish.
    Polish,
    /// Exact dual-bound multiplier corrections and root shifts.
    Correction,
}

/// Per-family calibration multipliers (per 1,024) relative to [`Family::Engine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fit {
    /// Multiplier for [`Family::Engine`].
    pub engine: u32,
    /// Multiplier for [`Family::Factorisation`].
    pub factorisation: u32,
    /// Multiplier for [`Family::Update`].
    pub update: u32,
    /// Multiplier for [`Family::Node`].
    pub node: u32,
    /// Multiplier for [`Family::Scan`].
    pub scan: u32,
    /// Multiplier for [`Family::Detection`].
    pub detection: u32,
    /// Multiplier for [`Family::Propagation`].
    pub propagation: u32,
    /// Multiplier for [`Family::Cut`].
    pub cut: u32,
    /// Multiplier for [`Family::Repair`].
    pub repair: u32,
    /// Multiplier for [`Family::Setup`].
    pub setup: u32,
    /// Multiplier for [`Family::Polish`].
    pub polish: u32,
    /// Multiplier for [`Family::Correction`].
    pub correction: u32,
}

impl Fit {
    /// Returns the multiplier per 1,024 for `family`.
    pub fn multiplier_per_1024(&self, family: Family) -> u32 {
        match family {
            Family::Engine => self.engine,
            Family::Factorisation => self.factorisation,
            Family::Update => self.update,
            Family::Node => self.node,
            Family::Scan => self.scan,
            Family::Detection => self.detection,
            Family::Propagation => self.propagation,
            Family::Cut => self.cut,
            Family::Repair => self.repair,
            Family::Setup => self.setup,
            Family::Polish => self.polish,
            Family::Correction => self.correction,
        }
    }
}

/// Pricing scale for one [`Kind`] in [`Measure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rate {
    /// Units per single event.
    PerEvent(u32),
    /// Units per 64 elements, rounded up.
    Per64(u32),
    /// Units per 1,024 elements, rounded up.
    Per1024(u32),
}

impl Rate {
    /// Prices `count` elements at this rate with ceiling division.
    pub fn price(self, count: u64) -> work::Units {
        let (weight, per) = match self {
            Rate::PerEvent(weight) => (weight, 1),
            Rate::Per64(weight) => (weight, 64),
            Rate::Per1024(weight) => (weight, 1_024),
        };

        work::Units::new(count.saturating_mul(u64::from(weight)).div_ceil(per))
    }

    /// Returns the equivalent weight per 1,024 elements, or `None` for [`Rate::PerEvent`].
    pub fn per_1024(self) -> Option<u64> {
        match self {
            Rate::PerEvent(_) => None,
            Rate::Per64(weight) => Some(u64::from(weight).saturating_mul(16)),
            Rate::Per1024(weight) => Some(u64::from(weight)),
        }
    }
}

/// Individual raw work kind priced by [`Measure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// Engine touched entries excluding objective and bound passes.
    Touched,
    /// Engine working-objective pass entries.
    Objective,
    /// Engine exact-bound pass entries.
    Bound,
    /// Factorisation fill entries.
    Factored,
    /// Factorisation elimination entries.
    Eliminated,
    /// Basis-factor replacement entries.
    Replaced,
    /// Basis update entries.
    Updated,
    /// Simplex pivots across search, completion, and pump engines.
    Pivots,
    /// Rows refactorised.
    Refactored,
    /// Branch-and-bound nodes visited.
    Nodes,
    /// Trail undo entries.
    Undone,
    /// Child path copy entries.
    Copied,
    /// Open-node queue keying entries.
    Keyed,
    /// Scanned and removed entries.
    Scanned,
    /// Decomposition tree-build entries.
    Decomposed,
    /// Pooled propagation, conflict, objective-cutoff, and store entries.
    Propagated,
    /// Cut-separation entries.
    Separated,
    /// Row-classification entries.
    Classified,
    /// Excess-form formation entries.
    Formed,
    /// Cut-loop structure entries.
    Structured,
    /// Clique-separator walk entries.
    Walked,
    /// Exact cut-derivation entries.
    Derived,
    /// Repair move entries.
    Repaired,
    /// Problem-formation read entries excluding column screen.
    Read,
    /// Column-stage screening entries.
    Screen,
    /// Column-stage hashing and sorting entries.
    Hashed,
    /// Post-member polish entries.
    Polished,
    /// Trail entries recorded.
    Trailed,
    /// Store-implied bound entries.
    Given,
    /// Queued entries.
    Queued,
    /// Fresh completion runs.
    Completions,
    /// Reused kept completions.
    Reuses,
    /// Completion preparation entries.
    Prepared,
    /// 384-bit correction kernel elimination steps.
    CorrectedKernel,
    /// 384-bit correction fraction operations.
    CorrectedFraction,
    /// 384-bit correction integer operations.
    CorrectedInteger,
    /// Wide correction kernel elimination steps.
    WidenedKernel,
    /// Wide correction fraction operations.
    WidenedFraction,
    /// Wide correction integer operations.
    WidenedInteger,
    /// Root shift interior-point checks.
    Verified,
    /// Root shift projections.
    Projected,
    /// Root shift multiplications.
    Shifted,
    /// Reduced-cost fixing entries.
    Fixed,
    /// Domain narrowing entries.
    Narrowed,
    /// Kept basis/optimum entries.
    Kept,
    /// Reported acceptance entries.
    Accepted,
}
