//! Deterministic work units, hard work limits, meters, action grains, and charge weights.

mod weights {
    //! Fit work-unit weights per kind to wall time by non-negative least squares, so work units track time without the search reading a clock.

    use crate::control::{tally, work};

    impl work::Weights {
        /// Prices cut-separation nonzeros read.
        pub fn separation(self, touched: u64) -> work::Units {
            work::Weights::per_64(self.separation_per_64, touched)
        }

        /// Prices bound-propagation nonzeros read.
        pub fn propagation(self, touched: u64) -> work::Units {
            work::Weights::per_64(self.propagation_per_64, touched)
        }

        /// Prices node-visit propagation nonzeros read.
        pub fn visit(self, touched: u64) -> work::Units {
            work::Weights::per_64(
                self.visit_propagation_per_64
                    .unwrap_or(self.propagation_per_64),
                touched,
            )
        }

        /// Prices reduced-cost fixing entries walked.
        pub fn fixed(self, walked: u64) -> work::Units {
            work::Weights::per_1024(self.fixed_per_1024, walked)
        }

        /// Prices domain narrowing entries read.
        pub fn narrowed(self, entries: u64) -> work::Units {
            work::Weights::per_1024(self.narrowed_per_1024, entries)
        }

        /// Prices basis and optimum entries kept at node decision.
        pub fn kept(self, entries: u64) -> work::Units {
            work::Weights::per_1024(self.kept_per_1024, entries)
        }

        /// Prices caller-reported acceptance entries at a node.
        pub fn accepted(self, entries: u64) -> work::Units {
            work::Weights::per_1024(self.accepted_per_1024, entries)
        }

        /// Prices repair heuristic entries read.
        pub fn repair(self, touched: u64) -> work::Units {
            work::Weights::per_64(self.repair_per_64, touched)
        }

        /// Prices problem-formation or reduction entries read.
        pub fn read(self, entries: u64) -> work::Units {
            work::Weights::per_64(self.read_per_64, entries)
        }

        /// Prices post-member polish entries.
        pub fn polish(self, entries: u64) -> work::Units {
            work::Weights::per_64(self.polish_per_64, entries)
        }

        /// Returns `(entries_to_add, fixed_units)` for a completion pass with `source` and `entries`.
        pub fn completion(self, source: work::Source, entries: u64) -> (u64, work::Units) {
            match (source, self.completion_kept) {
                (work::Source::Ran, _) => {
                    (entries, work::Units::new(u64::from(self.completion_run)))
                }
                (work::Source::Kept, None) | (work::Source::Unread, _) => {
                    (entries, work::Units::new(0))
                }
                (work::Source::Kept, Some(kept)) => (0, work::Units::new(u64::from(kept))),
            }
        }

        /// Returns the entries charged for checking a completed point with `source`.
        pub fn checked(self, source: work::Source, entries: u64) -> u64 {
            match (source, self.completion_kept) {
                (work::Source::Kept, Some(_)) => 0,
                (work::Source::Kept, None) | (work::Source::Ran | work::Source::Unread, _) => {
                    entries
                }
            }
        }

        /// Prices column-stage screening entries.
        pub fn screen(self, entries: u64) -> work::Units {
            work::Weights::per_64(self.screen_per_64, entries)
        }

        /// Prices cut-loop structure preparation entries.
        pub fn structure(self, entries: u64) -> work::Units {
            work::Weights::per_64(self.structure_per_64, entries)
        }

        /// Prices cut-loop classification and excess-form entries.
        pub fn classification(self, entries: u64) -> work::Units {
            work::Weights::per_64(self.classification_per_64, entries)
        }

        /// Prices engine touched entries, pricing working-objective and exact-bound passes separately
        /// when configured.
        pub fn engine(self, touched: u64, objective: u64, bound: u64) -> work::Units {
            let objective = self.objective_per_1024.map(|weight| (weight, objective));
            let bound = self.bound_per_64.map(|weight| (weight, bound));
            let apart = objective
                .map_or(0, |(_, entries)| entries)
                .saturating_add(bound.map_or(0, |(_, entries)| entries));
            let objective = objective.map_or(work::Units::new(0), |(weight, entries)| {
                work::Units::new(entries.saturating_mul(u64::from(weight)).div_ceil(1_024))
            });
            let bound = bound.map_or(work::Units::new(0), |(weight, entries)| {
                work::Weights::per_64(weight, entries)
            });

            self.touched(touched.saturating_sub(apart))
                .add(objective)
                .add(bound)
        }

        /// Prices exact dual-bound multiplier corrections and root shifts.
        pub fn correction(self, corrected: tally::Corrected) -> work::Units {
            [
                (self.corrected_kernel_per_64, corrected.kernel),
                (self.corrected_fraction_per_64, corrected.fraction),
                (self.corrected_integer_per_64, corrected.integer),
                (self.widened_kernel_per_64, corrected.wide_kernel),
                (self.widened_fraction_per_64, corrected.wide_fraction),
                (self.widened_integer_per_64, corrected.wide_integer),
                (self.verified_per_64, corrected.verified),
                (self.projected_per_64, corrected.projected),
                (self.shifted_per_64, corrected.shifted),
            ]
            .into_iter()
            .fold(work::Units::new(0), |units, (weight, count)| {
                weight.map_or(units, |weight| {
                    units.add(work::Weights::per_64(weight, count))
                })
            })
        }

        /// Returns a copy substituting `search_scan_per_64` (when set) as the line-scan weight.
        pub fn search_setup(self) -> work::Weights {
            work::Weights {
                line_scan_per_64: self.search_scan_per_64.unwrap_or(self.line_scan_per_64),
                ..self
            }
        }

        /// Prices a scan over `lines` lines or nonzeros, returning at least 1 unit.
        pub fn scan(self, lines: u64) -> work::Units {
            work::Units::new(
                work::Weights::per_64(self.line_scan_per_64, lines)
                    .get()
                    .max(1),
            )
        }

        /// Prices `rows` refactorised rows.
        pub fn refactor(self, rows: u64) -> work::Units {
            work::Weights::per_64(self.refactor_per_64_rows, rows)
        }

        /// Prices `touched` engine linear-algebra entries.
        pub fn touched(self, touched: u64) -> work::Units {
            work::Units::new(u64::from(self.touched_per_64).saturating_mul(touched.div_ceil(64)))
        }

        fn per_64(weight: u32, count: u64) -> work::Units {
            work::Units::new(count.saturating_mul(u64::from(weight)).div_ceil(64))
        }

        fn per_1024(weight: Option<u32>, count: u64) -> work::Units {
            weight.map_or(work::Units::new(0), |weight| {
                work::Units::new(count.saturating_mul(u64::from(weight)).div_ceil(1_024))
            })
        }
    }

    impl Default for work::Weights {
        fn default() -> work::Weights {
            work::Weights {
                pivot: 27,
                refactor_per_64_rows: 45,
                touched_per_64: 1,
                node: 50,
                line_scan_per_64: 162,
                propagation_per_64: 17,
                separation_per_64: 37,
                repair_per_64: 42,
                read_per_64: 0,
                polish_per_64: 11,
                search_scan_per_64: None,
                completion_run: 2_000,
                completion_kept: Some(800),
                screen_per_64: 16,
                structure_per_64: 0,
                classification_per_64: 60,
                objective_per_1024: None,
                bound_per_64: Some(2),
                corrected_kernel_per_64: Some(29),
                corrected_fraction_per_64: Some(194),
                corrected_integer_per_64: Some(7),
                widened_kernel_per_64: Some(174),
                widened_fraction_per_64: Some(268),
                widened_integer_per_64: Some(66),
                verified_per_64: Some(5),
                projected_per_64: Some(32),
                shifted_per_64: Some(59),
                visit_propagation_per_64: Some(6),
                fixed_per_1024: Some(1_500),
                narrowed_per_1024: Some(4),
                kept_per_1024: Some(73),
                accepted_per_1024: Some(787),
            }
        }
    }
}

use std::fmt;

use crate::control::{budget, clock, tally};

/// A saturating count of deterministic work units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Units(u64);

impl Units {
    /// Creates a work-unit count from a raw `u64`.
    pub const fn new(value: u64) -> Units {
        Units(value)
    }

    /// Returns the underlying `u64` unit count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Saturating addition of two unit counts.
    #[expect(
        clippy::should_implement_trait,
        reason = "saturating, which the operator would not be"
    )]
    pub fn add(self, other: Units) -> Units {
        Units(self.0.saturating_add(other.0))
    }

    /// Saturating subtraction `self - other`.
    pub fn less(self, other: Units) -> Units {
        Units(self.0.saturating_sub(other.0))
    }

    /// Computes `floor(self * part / whole.max(1))` without overflow.
    pub fn portion(self, part: u64, whole: u64) -> Units {
        let portion = u128::from(self.0) * u128::from(part) / u128::from(whole.max(1));

        Units(u64::try_from(portion).unwrap_or(u64::MAX))
    }
}

impl fmt::Display for Units {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} units", self.0)
    }
}

/// Hard work limit on a job's deterministic clock, independent of its scheduling budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Limit {
    /// No hard work limit.
    Off,
    /// Stop once the work clock reaches this many units.
    At(Units),
}

impl Limit {
    /// Returns whether `clock` has reached this limit (always `false` under [`Limit::Off`]).
    pub fn reached(self, clock: Units) -> bool {
        match self {
            Limit::Off => false,
            Limit::At(deadline) => clock >= deadline,
        }
    }

    /// Returns remaining units before the limit, or `None` under [`Limit::Off`].
    pub fn left(self, clock: Units) -> Option<Units> {
        match self {
            Limit::Off => None,
            Limit::At(deadline) => Some(deadline.less(clock)),
        }
    }
}

/// Work charged to an operation: units spent, raw work tally, and caller-reported entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Meter {
    spent: Units,
    tally: tally::Tally,
    reported: u64,
}

impl Meter {
    /// Adds `units` and `tally` to this meter.
    pub fn charge(&mut self, units: Units, tally: tally::Tally) {
        self.spent = self.spent.add(units);
        self.tally = self.tally.add(tally);
    }

    /// Saturatingly adds `entries` reported by a caller check, kept apart from `tally`.
    pub fn report(&mut self, entries: u64) {
        self.reported = self.reported.saturating_add(entries);
    }

    /// Returns total work units charged.
    pub fn spent(&self) -> Units {
        self.spent
    }

    /// Returns the accumulated raw work tally.
    pub fn tally(&self) -> tally::Tally {
        self.tally
    }

    /// Returns total entries reported via [`Meter::report`].
    pub fn reported(&self) -> u64 {
        self.reported
    }
}

/// Cumulative setup pricer that ensures piecemeal setup charges sum to the whole-setup charge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Cumulative {
    scanned: u64,
    read: u64,
    charged: Units,
}

impl Cumulative {
    /// Starts a cumulative pricer already accounting for `removed` nonzeros dropped before setup.
    pub fn removed(weights: Weights, removed: u64) -> (Cumulative, tally::Tally) {
        let whole = weights.scan(removed);

        (
            Cumulative {
                scanned: removed,
                read: 0,
                charged: whole,
            },
            tally::Tally::charged(whole).add(tally::Tally::removal(removed)),
        )
    }

    /// Advances the cumulative pricer by one piece scanning `scanned` and reading `read` entries,
    /// returning the updated state and the piece's incremental tally.
    pub fn take(self, weights: Weights, scanned: u64, read: u64) -> (Cumulative, tally::Tally) {
        let (scanned_so_far, read_so_far) = (
            self.scanned.saturating_add(scanned),
            self.read.saturating_add(read),
        );
        let whole = weights.scan(scanned_so_far).add(weights.read(read_so_far));
        let tally = tally::Tally::charged(whole.less(self.charged))
            .add(tally::Tally::scan(scanned))
            .add(tally::Tally::read(read));

        (
            Cumulative {
                scanned: scanned_so_far,
                read: read_so_far,
                charged: whole.max(self.charged),
            },
            tally,
        )
    }

    /// Returns total units charged across all pieces so far.
    pub fn charged(&self) -> Units {
        self.charged
    }
}

/// Maximum work target for one uninterruptible action piece before returning to the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grain(Units);

impl Grain {
    /// Creates a grain capped by `slice.min(grain)`.
    pub fn new(slice: Units, grain: Units) -> Grain {
        Grain(slice.min(grain))
    }

    /// Returns the grain in scheduling work units.
    pub fn units(self) -> Units {
        self.0
    }

    /// Converts the grain into [`clock::TickClock`] raw units (rounded up) for limit check spacing.
    pub fn measured(self) -> Units {
        let whole = budget::Budget::CALIBRATED.units().get();
        let scaled = u128::from(self.0.get()) * u128::from(clock::TickClock::CALIBRATED.get());

        Units::new(u64::try_from(scaled.div_ceil(u128::from(whole))).unwrap_or(u64::MAX))
    }
}

/// Provenance of a pass's completion step for pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// Completion was run fresh for this pass.
    Ran,
    /// Completion was reused from a cached run over the same layout.
    Kept,
    /// Point was not read because it did not belong to the pass's problem.
    Unread,
}

/// Schedule charge weights per work kind, constructed as a named struct literal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Weights {
    /// Units per simplex pivot.
    pub pivot: u32,
    /// Units per 64 refactorised rows.
    pub refactor_per_64_rows: u32,
    /// Units per 64 engine touched entries.
    pub touched_per_64: u32,
    /// Units per search node.
    pub node: u32,
    /// Units per 64 scanned lines or nonzeros.
    pub line_scan_per_64: u32,
    /// Units per 64 propagated entries.
    pub propagation_per_64: u32,
    /// Units per 64 cut-separation entries.
    pub separation_per_64: u32,
    /// Units per 64 repair entries.
    pub repair_per_64: u32,
    /// Units per 64 problem-formation read entries.
    pub read_per_64: u32,
    /// Units per 64 post-member polish entries.
    pub polish_per_64: u32,
    /// Optional units per 64 lines scanned during search setup (falls back to `line_scan_per_64`).
    pub search_scan_per_64: Option<u32>,
    /// Fixed units per fresh completion run.
    pub completion_run: u32,
    /// Optional flat units for reusing a kept completion.
    pub completion_kept: Option<u32>,
    /// Units per 64 column-stage screen entries.
    pub screen_per_64: u32,
    /// Units per 64 cut-loop structure entries.
    pub structure_per_64: u32,
    /// Units per 64 cut-loop classification entries.
    pub classification_per_64: u32,
    /// Optional units per 1,024 engine working-objective pass entries.
    pub objective_per_1024: Option<u32>,
    /// Optional units per 64 engine exact-bound pass entries.
    pub bound_per_64: Option<u32>,
    /// Optional units per 64 384-bit correction kernel elimination steps.
    pub corrected_kernel_per_64: Option<u32>,
    /// Optional units per 64 384-bit correction fraction operations.
    pub corrected_fraction_per_64: Option<u32>,
    /// Optional units per 64 384-bit correction integer operations.
    pub corrected_integer_per_64: Option<u32>,
    /// Optional units per 64 wide correction kernel elimination steps.
    pub widened_kernel_per_64: Option<u32>,
    /// Optional units per 64 wide correction fraction operations.
    pub widened_fraction_per_64: Option<u32>,
    /// Optional units per 64 wide correction integer operations.
    pub widened_integer_per_64: Option<u32>,
    /// Optional units per 64 root shift interior-point checks.
    pub verified_per_64: Option<u32>,
    /// Optional units per 64 root shift projections.
    pub projected_per_64: Option<u32>,
    /// Optional units per 64 root shift multiplications.
    pub shifted_per_64: Option<u32>,
    /// Optional units per 64 node-visit propagation entries (falls back to `propagation_per_64`).
    pub visit_propagation_per_64: Option<u32>,
    /// Optional units per 1,024 reduced-cost fixing entries.
    pub fixed_per_1024: Option<u32>,
    /// Optional units per 1,024 domain narrowing entries.
    pub narrowed_per_1024: Option<u32>,
    /// Optional units per 1,024 kept basis/optimum entries.
    pub kept_per_1024: Option<u32>,
    /// Optional units per 1,024 caller-reported acceptance entries.
    pub accepted_per_1024: Option<u32>,
}

#[cfg(test)]
mod tests {
    use crate::control::{measure, tally, work};

    #[test]
    fn a_meter_s_reports_sum_apart_from_its_tally() {
        let mut reported = work::Meter::default();
        reported.charge(work::Units::new(7), tally::Tally::scan(64));
        reported.report(40);
        reported.report(2);
        let mut plain = work::Meter::default();
        plain.charge(work::Units::new(7), tally::Tally::scan(64));

        assert_eq!(reported.reported(), 42);
        assert_eq!(plain.reported(), 0);
        assert_eq!(reported.tally(), plain.tally());
        assert_eq!(reported.spent(), plain.spent());
    }

    #[test]
    fn every_fitted_weight_lies_within_its_family_s_band() {
        assert_eq!(measure::Measure::default().outside_band(), Vec::new());
    }

    #[test]
    fn a_kind_outside_its_family_s_band_is_reported() {
        let measured = measure::Measure {
            factored_per_1024: 40,
            read_per_64: 5,
            ..measure::Measure::default()
        };

        assert_eq!(
            measured.outside_band(),
            vec![measure::Kind::Factored, measure::Kind::Read]
        );
        let edge = measure::Measure {
            factored_per_1024: 15,
            read_per_64: 12,
            ..measure::Measure::default()
        };
        assert_eq!(edge.outside_band(), Vec::new());
    }

    #[test]
    fn each_kind_is_priced_once_and_rounded_up() {
        let measured = measure::Measure::default();
        let counted = tally::Tally::engine(2, 1, 9, 100)
            .add(tally::Tally::scan(64))
            .add(tally::Tally::read(10))
            .add(tally::Tally::priced(tally::Priced::screen(4)))
            .add(tally::Tally::apart(tally::Apart::completing(
                1,
                28,
                tally::Apart::engine(64, 0, 0, 0),
            )));

        let units = 2 + 267 + 2 + 3 + 2 + 1;
        assert_eq!(measured.units(&counted), work::Units::new(units));
        assert_eq!(
            measured.units(&counted.add(tally::Tally::charged(work::Units::new(1_000)))),
            work::Units::new(units)
        );
        assert_eq!(
            measured.units(&tally::Tally::default()),
            work::Units::new(0)
        );
    }

    #[test]
    fn pooled_kinds_price_as_one() {
        let measured = measure::Measure::default();
        let engine = tally::Tally::engine(0, 0, 0, 100)
            .add(tally::Tally::priced(tally::Priced::engine(30, 10)));
        let propagated = tally::Tally::propagation(10)
            .add(tally::Tally::conflict(10, 10))
            .add(tally::Tally::objective(10))
            .add(tally::Tally::store(10, 5));

        assert_eq!(measure::Kind::Touched.count(&engine), 60);
        assert_eq!(measured.units(&engine), work::Units::new(3));
        assert_eq!(measure::Kind::Propagated.count(&propagated), 50);
        assert_eq!(measured.units(&propagated), work::Units::new(11));
    }

    #[test]
    fn a_correction_prices_as_kinds_of_its_own() {
        let measured = measure::Measure::default();
        let counted =
            tally::Tally::engine(0, 0, 0, 64).add(tally::Tally::corrected(tally::Corrected {
                kernel: 64,
                fraction: 64,
                integer: 64,
                wide_kernel: 64,
                wide_fraction: 64,
                wide_integer: 1,
                verified: 0,
                projected: 0,
                shifted: 0,
            }));

        assert_eq!(measure::Kind::Touched.count(&counted), 64);
        assert_eq!(measure::Kind::WidenedKernel.count(&counted), 64);
        assert_eq!(
            measured.units(&counted),
            work::Units::new(1 + 37 + 251 + 9 + 225 + 347 + 2)
        );
    }

    #[test]
    fn a_root_shift_prices_as_kinds_of_its_own() {
        let measured = measure::Measure::default();
        let counted =
            tally::Tally::engine(0, 0, 0, 64).add(tally::Tally::corrected(tally::Corrected {
                verified: 64,
                projected: 128,
                shifted: 1,
                ..tally::Corrected::default()
            }));

        assert_eq!(measure::Kind::Touched.count(&counted), 64);
        assert_eq!(measure::Kind::Projected.count(&counted), 128);
        assert_eq!(measure::Kind::WidenedKernel.count(&counted), 0);
        assert_eq!(
            measure::Kind::Shifted.family(),
            Some(measure::Family::Correction)
        );
        assert_eq!(
            measured.units(&counted),
            work::Units::new(
                1 + u64::from(measured.verified_per_64)
                    + 2 * u64::from(measured.projected_per_64)
                    + u64::from(measured.shifted_per_64).div_ceil(64)
            )
        );
    }

    #[test]
    fn a_node_s_bookkeeping_prices_as_kinds_of_its_own() {
        let measured = measure::Measure::default();
        let counted = tally::Tally::propagation(64)
            .add(tally::Tally::priced(tally::Priced::visit(64)))
            .add(tally::Tally::fixing(1_024))
            .add(tally::Tally::narrowing(2_048))
            .add(tally::Tally::keeping(1))
            .add(tally::Tally::acceptance(1_024));

        assert_eq!(measure::Kind::Propagated.count(&counted), 64);
        assert_eq!(measure::Kind::Fixed.count(&counted), 1_024);
        assert_eq!(measure::Kind::Narrowed.count(&counted), 2_048);
        assert_eq!(measure::Kind::Kept.count(&counted), 1);
        assert_eq!(measure::Kind::Accepted.count(&counted), 1_024);
        for node in [
            measure::Kind::Fixed,
            measure::Kind::Narrowed,
            measure::Kind::Kept,
            measure::Kind::Accepted,
        ] {
            assert_eq!(node.family(), Some(measure::Family::Node));
        }
        assert_eq!(
            measured.units(&counted),
            work::Units::new(
                u64::from(measured.propagated_per_64)
                    + u64::from(measured.fixed_per_1024)
                    + 2 * u64::from(measured.narrowed_per_1024)
                    + 1
                    + u64::from(measured.accepted_per_1024)
            )
        );
    }

    #[test]
    fn every_new_kind_at_nothing_charges_as_before_it_had_a_weight() {
        let priced = work::Weights {
            completion_run: 0,
            completion_kept: None,
            screen_per_64: 0,
            structure_per_64: 0,
            classification_per_64: 0,
            objective_per_1024: None,
            bound_per_64: None,
            ..work::Weights::default()
        };

        for origin in [work::Source::Ran, work::Source::Kept, work::Source::Unread] {
            assert_eq!(priced.completion(origin, 130), (130, work::Units::new(0)));
            assert_eq!(priced.checked(origin, 130), 130);
        }
        assert_eq!(priced.screen(1_000), work::Units::new(0));
        assert_eq!(priced.structure(1_000), work::Units::new(0));
        assert_eq!(priced.classification(1_000), work::Units::new(0));
        for (touched, objective, bound) in
            [(0, 0, 0), (63, 10, 10), (64, 64, 0), (6_400, 640, 1_280)]
        {
            assert_eq!(
                priced.engine(touched, objective, bound),
                priced.touched(touched)
            );
        }
    }

    #[test]
    fn each_new_kind_priced_apart_charges_its_own_weight() {
        let priced = work::Weights {
            completion_run: 7,
            completion_kept: Some(2),
            screen_per_64: 32,
            structure_per_64: 96,
            classification_per_64: 48,
            objective_per_1024: Some(3),
            bound_per_64: Some(5),
            ..work::Weights::default()
        };

        assert_eq!(
            priced.completion(work::Source::Ran, 130),
            (130, work::Units::new(7))
        );
        assert_eq!(
            priced.completion(work::Source::Kept, 130),
            (0, work::Units::new(2))
        );
        assert_eq!(
            priced.completion(work::Source::Unread, 0),
            (0, work::Units::new(0))
        );
        assert_eq!(priced.checked(work::Source::Ran, 130), 130);
        assert_eq!(priced.checked(work::Source::Kept, 130), 0);
        assert_eq!(priced.screen(100), work::Units::new(50));
        assert_eq!(priced.structure(100), work::Units::new(150));
        assert_eq!(priced.classification(100), work::Units::new(75));
        assert_eq!(
            priced.engine(6_400, 2_048, 640),
            work::Units::new(58 + 6 + 50)
        );
    }

    #[test]
    fn search_setup_charges_as_before_until_priced_apart() {
        let plain = work::Weights::default();
        assert_eq!(plain.search_setup(), plain);

        let apart = work::Weights {
            search_scan_per_64: Some(45),
            ..plain
        };
        assert_eq!(apart.search_setup().scan(640), work::Units::new(450));
        assert_eq!(apart.scan(640), work::Units::new(1_620));
        assert_eq!(
            apart.search_setup(),
            work::Weights {
                line_scan_per_64: 45,
                ..apart
            }
        );
    }

    #[test]
    fn a_correction_charges_each_operation_at_its_own_weight() {
        let counts = tally::Corrected {
            kernel: 64,
            fraction: 1,
            integer: 128,
            wide_kernel: 32,
            wide_fraction: 0,
            wide_integer: 64,
            ..tally::Corrected::default()
        };
        let priced = work::Weights::default();
        assert_eq!(priced.correction(counts), work::Units::new(200));
        assert_eq!(
            priced.correction(tally::Corrected::default()),
            work::Units::new(0)
        );

        let unpriced = work::Weights {
            corrected_kernel_per_64: None,
            widened_integer_per_64: None,
            ..priced
        };
        assert_eq!(unpriced.correction(counts), work::Units::new(105));
    }

    #[test]
    fn a_root_shift_charges_each_stage_at_its_own_weight() {
        let counts = tally::Corrected {
            verified: 64,
            projected: 1,
            shifted: 128,
            ..tally::Corrected::default()
        };
        let priced = work::Weights::default();
        let per = |weight: Option<u32>, count: u64| {
            weight.map_or(0, |weight| (u64::from(weight) * count).div_ceil(64))
        };
        assert_eq!(
            priced.correction(counts),
            work::Units::new(
                per(priced.verified_per_64, 64)
                    + per(priced.projected_per_64, 1)
                    + per(priced.shifted_per_64, 128)
            )
        );
        let unpriced = work::Weights {
            verified_per_64: None,
            projected_per_64: None,
            shifted_per_64: None,
            ..priced
        };
        assert_eq!(unpriced.correction(counts), work::Units::new(0));
    }

    #[test]
    fn the_visit_s_propagation_charges_as_before_until_priced_apart() {
        let shared = work::Weights {
            visit_propagation_per_64: None,
            ..work::Weights::default()
        };
        assert_eq!(shared.visit(640), shared.propagation(640));
        assert_eq!(shared.visit(640), work::Units::new(170));

        let apart = work::Weights {
            visit_propagation_per_64: Some(6),
            ..shared
        };
        assert_eq!(apart.visit(640), work::Units::new(60));
        assert_eq!(apart.visit(1), work::Units::new(1));
        assert_eq!(apart.propagation(640), work::Units::new(170));
    }

    #[test]
    fn a_node_s_bookkeeping_charges_its_own_weight_per_1024() {
        let unpriced = work::Weights {
            fixed_per_1024: None,
            narrowed_per_1024: None,
            kept_per_1024: None,
            accepted_per_1024: None,
            ..work::Weights::default()
        };
        for count in [0, 1, 1_024, 1_000_000] {
            assert_eq!(unpriced.fixed(count), work::Units::new(0));
            assert_eq!(unpriced.narrowed(count), work::Units::new(0));
            assert_eq!(unpriced.kept(count), work::Units::new(0));
            assert_eq!(unpriced.accepted(count), work::Units::new(0));
        }

        let priced = work::Weights {
            fixed_per_1024: Some(1_024),
            narrowed_per_1024: Some(1),
            kept_per_1024: Some(76),
            accepted_per_1024: Some(681),
            ..unpriced
        };
        assert_eq!(priced.fixed(300), work::Units::new(300));
        assert_eq!(priced.narrowed(1), work::Units::new(1));
        assert_eq!(priced.narrowed(2_048), work::Units::new(2));
        assert_eq!(priced.narrowed(2_049), work::Units::new(3));
        assert_eq!(priced.kept(100), work::Units::new(8));
        assert_eq!(priced.accepted(1_000), work::Units::new(666));
        assert_eq!(priced.accepted(0), work::Units::new(0));
    }
}
