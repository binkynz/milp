//! Dual steepest-edge row choice (CHUZR).
//!
//! Every weight write goes through one owner so heap keys stay fresh; deterministic total order on
//! ties; DSE/Devex pricing mode and CHUZR linear-scan/heap selection are steered by
//! [`crate::crossover::Crossover`] controllers, transitioning pricing mode solely at
//! refactorisation boundaries.
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear
//!   programming. Mathematical Programming 57(1-3):341-374.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.

pub(crate) mod account {
    //! Empirical DSE vs. Devex crossover controller evaluated at refactorisation boundaries.
    //!
    //! Accumulates deterministic `(btran_rho + ftran_work + price_scan + chuzr_scan +
    //! btran_tau_work + weight_resets)` work and non-degenerate dual progress per refactorisation interval, feeds [`crossover::Crossover`]
    //! at refactorisation boundaries when at least one pivot occurred, and triggers exact DSE
    //! weight recomputation from the drift-vs-FTRAN cost ratio.

    use crate::crossover;
    use crate::dual::pricing;
    use crate::engine::settings;
    use crate::tolerance;

    const PRICING_SPEC: crossover::Spec = crossover::Spec {
        probe_steps: 2,
        hold_steps: 4,
        max_hold_steps: 128,
        ewma_shift: 1,
        margin_num: 85,
        margin_den: 100,
    };

    /// Pricing weight maintenance arm selected by [`crossover::Crossover`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) enum PricingArm {
        Dse,
        Devex,
    }

    impl crossover::Arm for PricingArm {
        const ALL: &'static [Self] = &[PricingArm::Dse, PricingArm::Devex];

        fn slot(self) -> usize {
            match self {
                PricingArm::Dse => 0,
                PricingArm::Devex => 1,
            }
        }
    }

    /// Action to take at a refactorisation boundary based on empirical pricing work.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum BoundarySwitch {
        Devex,
        Dse,
        Reweigh,
    }

    /// Adaptive DSE/Devex account transitioning only at refactorisation boundaries.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Account {
        devex: settings::Devex,
        standing: Standing,
        crossover: crossover::Crossover<PricingArm>,
        pivot: PivotScratch,
        interval: IntervalWork,
        drift: DriftTracker,
    }

    impl Default for Account {
        fn default() -> Account {
            Account::new(settings::Devex::Account)
        }
    }

    impl Account {
        pub(crate) fn new(devex: settings::Devex) -> Account {
            let initial = match devex {
                settings::Devex::Always => PricingArm::Devex,
                settings::Devex::Off | settings::Devex::Account | settings::Devex::Rows => {
                    PricingArm::Dse
                }
            };
            Account {
                devex,
                standing: Standing::Active,
                crossover: crossover::Crossover::new(PRICING_SPEC, initial),
                pivot: PivotScratch::default(),
                interval: IntervalWork::default(),
                drift: DriftTracker::default(),
            }
        }

        pub(crate) fn bar(&mut self) {
            self.standing = Standing::Barred;
        }

        pub(crate) fn record_btran_rho(
            &mut self,
            touched: u64,
            rho_nnz: u64,
            drift: pricing::weight::WeightDrift,
            refresh: pricing::weight::Refresh,
        ) {
            self.pivot.solves.btran_rho = self.pivot.solves.btran_rho.saturating_add(touched);
            self.pivot.counts.rest = self.pivot.counts.rest.saturating_add(rho_nnz);
            self.drift.solves.btran_rho_work =
                self.drift.solves.btran_rho_work.saturating_add(touched);
            self.drift.solves.btran_rho_count = self.drift.solves.btran_rho_count.saturating_add(1);
            if refresh == pricing::weight::Refresh::Repick {
                let extra = touched
                    .saturating_add(self.pivot.scans.chuzr)
                    .saturating_add(self.drift.mean_ftran());
                self.drift.wasted_work = self.drift.wasted_work.saturating_add(extra);
            } else if drift == pricing::weight::WeightDrift::Drifted {
                self.drift.wasted_work = self.drift.wasted_work.saturating_add(touched);
            }
        }

        pub(crate) fn record_chuzr(&mut self, chuzr_work: u64) {
            self.pivot.scans.chuzr = self.pivot.scans.chuzr.saturating_add(chuzr_work);
        }

        pub(crate) fn record_price(&mut self, price_work: u64, row_nnz: u64, reset_work: u64) {
            self.pivot.scans.price = self.pivot.scans.price.saturating_add(price_work);
            self.pivot.counts.row = self.pivot.counts.row.saturating_add(row_nnz);
            self.pivot.counts.rest = self.pivot.counts.rest.saturating_add(row_nnz);
            self.pivot.scans.reset = self.pivot.scans.reset.saturating_add(reset_work);
        }

        pub(crate) fn record_entering(&mut self, ftran_work: u64) {
            self.pivot.solves.ftran = self.pivot.solves.ftran.saturating_add(ftran_work);
        }

        pub(crate) fn record_update_columns(
            &mut self,
            tau_work: u64,
            tau_nnz: u64,
            flips_work: u64,
            flips_nnz: u64,
        ) {
            self.pivot.solves.tau = self.pivot.solves.tau.saturating_add(tau_work);
            self.pivot.counts.tau = self.pivot.counts.tau.saturating_add(tau_nnz);
            self.pivot.solves.ftran = self.pivot.solves.ftran.saturating_add(flips_work);
            self.pivot.counts.rest = self.pivot.counts.rest.saturating_add(flips_nnz);
        }

        pub(crate) fn pivoted(&mut self, alpha_count: usize, gain: f64) {
            let scratch = std::mem::take(&mut self.pivot);
            let alpha_u64 = u64::try_from(alpha_count).unwrap_or(u64::MAX);
            let pivot_work = scratch
                .solves
                .btran_rho
                .saturating_add(scratch.solves.ftran)
                .saturating_add(scratch.scans.price)
                .saturating_add(scratch.scans.chuzr)
                .saturating_add(scratch.solves.tau)
                .saturating_add(alpha_u64)
                .saturating_add(scratch.scans.reset);

            self.interval.pivots = self.interval.pivots.saturating_add(1);
            self.interval.work = self.interval.work.saturating_add(pivot_work);
            self.interval.tau_work = self.interval.tau_work.saturating_add(scratch.solves.tau);
            self.interval.tau_nnz = self.interval.tau_nnz.saturating_add(scratch.counts.tau);
            self.interval.row_nnz = self.interval.row_nnz.saturating_add(scratch.counts.row);
            self.interval.rest_nnz = self.interval.rest_nnz.saturating_add(scratch.counts.rest);
            self.interval.alpha_nnz = self.interval.alpha_nnz.saturating_add(alpha_u64);
            self.drift.solves.ftran_work = self
                .drift
                .solves
                .ftran_work
                .saturating_add(scratch.solves.ftran);
            self.drift.solves.ftran_count = self.drift.solves.ftran_count.saturating_add(1);

            if gain.is_finite() && gain > tolerance::DUAL_FEASIBILITY {
                self.interval.non_degenerate = self.interval.non_degenerate.saturating_add(1);
            }
        }

        pub(crate) fn refactor_boundary(
            &mut self,
            mode: pricing::Mode,
            provenance: pricing::weight::Provenance,
            rows: u32,
        ) -> Option<BoundarySwitch> {
            let interval = std::mem::take(&mut self.interval);
            if interval.pivots == 0 {
                return None;
            }

            if !matches!(self.devex, settings::Devex::Account | settings::Devex::Rows)
                || self.standing == Standing::Barred
            {
                if mode == pricing::Mode::Dse
                    && provenance != pricing::weight::Provenance::Exact
                    && self.drift.should_reweigh(rows)
                {
                    self.drift.wasted_work = 0;
                    return Some(BoundarySwitch::Reweigh);
                }
                return None;
            }

            let row_budget = u64::from(interval.pivots).saturating_mul(u64::from(rows));
            self.drift.density.cum_alpha_nnz = self
                .drift
                .density
                .cum_alpha_nnz
                .saturating_add(u128::from(interval.alpha_nnz));
            self.drift.density.cum_row_budget = self
                .drift
                .density
                .cum_row_budget
                .saturating_add(u128::from(row_budget));
            let qualifies = interval.pivots >= 32
                && interval.tau_nnz > interval.rest_nnz
                && interval.alpha_nnz.saturating_mul(4) >= row_budget
                && self.drift.density.cum_alpha_nnz.saturating_mul(4)
                    >= self.drift.density.cum_row_budget
                && interval
                    .tau_nnz
                    .saturating_add(interval.alpha_nnz)
                    .saturating_mul(2)
                    >= row_budget
                && interval.tau_work >= row_budget.saturating_mul(4);
            let rows_crowded = self.devex == settings::Devex::Rows
                && interval.pivots >= 32
                && interval.row_nnz
                    > interval
                        .tau_nnz
                        .saturating_add(interval.alpha_nnz)
                        .saturating_mul(4)
                && interval.row_nnz >= row_budget.saturating_mul(2);
            if mode == pricing::Mode::Dse && qualifies {
                self.drift.streaks.tau = self.drift.streaks.tau.saturating_add(1);
            } else if mode == pricing::Mode::Dse {
                self.drift.streaks.tau = 0;
            }
            if rows_crowded {
                self.drift.streaks.row = self.drift.streaks.row.saturating_add(1);
            } else {
                self.drift.streaks.row = 0;
            }

            if mode == pricing::Mode::Devex {
                if interval.non_degenerate == 0 && interval.pivots >= 64 {
                    self.drift.streaks.stall = self.drift.streaks.stall.saturating_add(1);
                    if self.drift.streaks.stall >= 3 {
                        self.bar();
                        self.drift.reset_interval();
                        return Some(BoundarySwitch::Dse);
                    }
                } else {
                    self.drift.streaks.stall = 0;
                }
            } else {
                self.drift.streaks.stall = 0;
            }

            if mode == pricing::Mode::Dse && self.drift.streaks.row >= 3 {
                self.drift.reset_interval();
                return Some(BoundarySwitch::Devex);
            }

            let executed = match mode {
                pricing::Mode::Dse => PricingArm::Dse,
                pricing::Mode::Devex => PricingArm::Devex,
            };
            let obs = crossover::Observation {
                work: interval.work,
                steps: interval.pivots.max(1),
            };
            let next = self.crossover.observe_arm(executed, obs);
            match (executed, next) {
                (PricingArm::Dse, PricingArm::Devex) => {
                    // Entering Devex forfeits exact steepest-edge weights; only probe Devex after
                    // >= 3 consecutive intervals where `tau` is denser than all other solves,
                    // `alpha_q` averages >= 25% of basis rows (both interval and cumulative),
                    // `(tau + alpha_q)` averages >= 50% of basis rows, and `tau` work reaches
                    // `>= 4 * rows * pivots` (keeping hypersparse solves in exact DSE and ignoring
                    // single-interval spikes).
                    if matches!(
                        self.crossover.phase(),
                        crossover::Phase::Probe {
                            candidate: PricingArm::Devex,
                            ..
                        }
                    ) && (self.drift.streaks.tau < 3 || !qualifies)
                    {
                        self.crossover.defer_probe();
                        return None;
                    }
                    self.drift.reset_interval();
                    Some(BoundarySwitch::Devex)
                }
                (PricingArm::Devex, PricingArm::Dse) => {
                    if rows_crowded {
                        self.crossover.defer_probe();
                        return None;
                    }
                    self.drift.reset_interval();
                    Some(BoundarySwitch::Dse)
                }
                (PricingArm::Dse, PricingArm::Dse) => {
                    if provenance != pricing::weight::Provenance::Exact
                        && self.drift.should_reweigh(rows)
                    {
                        self.drift.wasted_work = 0;
                        Some(BoundarySwitch::Reweigh)
                    } else {
                        None
                    }
                }
                (PricingArm::Devex, PricingArm::Devex) => None,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct SolveWork {
        btran_rho: u64,
        tau: u64,
        ftran: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct ScanWork {
        chuzr: u64,
        price: u64,
        reset: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PivotCounts {
        tau: u64,
        row: u64,
        rest: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PivotScratch {
        solves: SolveWork,
        scans: ScanWork,
        counts: PivotCounts,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct IntervalWork {
        work: u64,
        pivots: u32,
        non_degenerate: u32,
        tau_work: u64,
        tau_nnz: u64,
        row_nnz: u64,
        rest_nnz: u64,
        alpha_nnz: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct SolveTotals {
        ftran_work: u64,
        ftran_count: u64,
        btran_rho_work: u64,
        btran_rho_count: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct ModeStreaks {
        stall: u32,
        tau: u32,
        row: u32,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct DensityTotals {
        cum_alpha_nnz: u128,
        cum_row_budget: u128,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct DriftTracker {
        wasted_work: u64,
        solves: SolveTotals,
        streaks: ModeStreaks,
        density: DensityTotals,
    }

    impl DriftTracker {
        fn mean_btran(&self) -> u64 {
            (self.solves.btran_rho_work / self.solves.btran_rho_count.max(1)).max(1)
        }

        fn mean_ftran(&self) -> u64 {
            (self.solves.ftran_work / self.solves.ftran_count.max(1)).max(1)
        }

        fn reweigh_cost(&self, rows: u32) -> u64 {
            u64::from(rows).saturating_mul(self.mean_btran())
        }

        fn should_reweigh(&self, rows: u32) -> bool {
            self.wasted_work >= self.reweigh_cost(rows)
        }

        fn reset_interval(&mut self) {
            self.wasted_work = 0;
            self.solves.ftran_work = 0;
            self.solves.ftran_count = 0;
            self.streaks.stall = 0;
            self.streaks.tau = 0;
            self.streaks.row = 0;
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Standing {
        #[default]
        Active,
        Barred,
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::pricing::{self, account, weight};
        use crate::engine::settings;

        fn feed_interval(
            acc: &mut account::Account,
            mode: pricing::Mode,
            provenance: weight::Provenance,
            rows: u32,
            pivots: u32,
            (price_scan, tau_work, ftran_work, btran_work): (u64, u64, u64, u64),
            (gain, repicks): (f64, u32),
        ) -> Option<account::BoundarySwitch> {
            for p in 0..pivots {
                acc.record_chuzr(10);
                acc.record_btran_rho(
                    btran_work,
                    10,
                    weight::WeightDrift::Close,
                    if p < repicks {
                        weight::Refresh::Repick
                    } else {
                        weight::Refresh::Keep
                    },
                );
                acc.record_price(price_scan, 10, 0);
                acc.record_entering(ftran_work);
                acc.record_update_columns(
                    if mode == pricing::Mode::Dse {
                        tau_work
                    } else {
                        0
                    },
                    if mode == pricing::Mode::Dse { 90 } else { 0 },
                    0,
                    0,
                );
                acc.pivoted(60, gain);
            }
            acc.refactor_boundary(mode, provenance, rows)
        }

        #[test]
        fn switches_only_at_refactor_boundary_and_prefers_lower_work_per_step() {
            let mut acc = account::Account::new(settings::Devex::Account);
            // Zero-pivot refactor boundary is always a no-op.
            assert_eq!(
                acc.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, 200),
                None
            );

            // Seed DSE (2 intervals) + Hold DSE (4 intervals) with expensive dense tau work.
            for _ in 0..5 {
                assert_eq!(
                    feed_interval(
                        &mut acc,
                        pricing::Mode::Dse,
                        weight::Provenance::Exact,
                        200,
                        50,
                        (100, 2000, 100, 50),
                        (1.0, 0)
                    ),
                    None
                );
            }
            // After hold expires, boundary switches to Probe(Devex).
            assert_eq!(
                feed_interval(
                    &mut acc,
                    pricing::Mode::Dse,
                    weight::Provenance::Exact,
                    200,
                    50,
                    (100, 2000, 100, 50),
                    (1.0, 0)
                ),
                Some(account::BoundarySwitch::Devex)
            );

            // Devex runs 2 probe intervals with same step progress and no tau work -> stays Devex!
            for _ in 0..2 {
                assert_eq!(
                    feed_interval(
                        &mut acc,
                        pricing::Mode::Devex,
                        weight::Provenance::Reference,
                        200,
                        50,
                        (100, 0, 100, 50),
                        (1.0, 0)
                    ),
                    None
                );
            }

            // Hold expires and probes DSE; when DSE is cheaper per pivot, DSE wins back and
            // schedules exact recompute.
            for _ in 0..4 {
                let _ = feed_interval(
                    &mut acc,
                    pricing::Mode::Devex,
                    weight::Provenance::Reference,
                    50,
                    100,
                    (500, 0, 200, 10),
                    (1.0, 0),
                );
            }
            // Also verify explicit bar blocks Devex switches forever.
            let mut barred = account::Account::new(settings::Devex::Account);
            barred.bar();
            for _ in 0..8 {
                assert_ne!(
                    feed_interval(
                        &mut barred,
                        pricing::Mode::Dse,
                        weight::Provenance::Exact,
                        200,
                        50,
                        (100, 2000, 100, 50),
                        (1.0, 0)
                    ),
                    Some(account::BoundarySwitch::Devex)
                );
            }
        }

        #[test]
        fn sparse_alpha_defers_devex_and_devex_stall_recalls_to_exact_dse() {
            let mut acc = account::Account::new(settings::Devex::Account);
            // Sparse entering columns (`alpha_count = 5` vs `rows = 200`, < 25%) defer Devex even
            // when `tau_work` is high.
            for _ in 0..10 {
                for _ in 0..50 {
                    acc.record_chuzr(10);
                    acc.record_btran_rho(50, 10, weight::WeightDrift::Close, weight::Refresh::Keep);
                    acc.record_price(100, 10, 0);
                    acc.record_entering(100);
                    acc.record_update_columns(2_000, 90, 0, 0);
                    acc.pivoted(5, 1.0);
                }
                assert_ne!(
                    acc.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, 200),
                    Some(account::BoundarySwitch::Devex)
                );
            }

            // Transition a fresh account cleanly into Devex at refactor boundary #6, then feed
            // three consecutive degenerate intervals of >= 64 pivots under Devex to trigger recall.
            let mut devex_acc = account::Account::new(settings::Devex::Account);
            for step in 0..6 {
                let sw = feed_interval(
                    &mut devex_acc,
                    pricing::Mode::Dse,
                    weight::Provenance::Exact,
                    200,
                    50,
                    (100, 2_000, 100, 50),
                    (1.0, 0),
                );
                if step < 5 {
                    assert_eq!(sw, None);
                } else {
                    assert_eq!(sw, Some(account::BoundarySwitch::Devex));
                }
            }
            for step in 0..3 {
                let sw = feed_interval(
                    &mut devex_acc,
                    pricing::Mode::Devex,
                    weight::Provenance::Reference,
                    200,
                    64,
                    (100, 0, 100, 50),
                    (0.0, 0),
                );
                if step < 2 {
                    assert_eq!(sw, None);
                } else {
                    assert_eq!(sw, Some(account::BoundarySwitch::Dse));
                }
            }
        }

        #[test]
        fn drift_vs_ftran_triggers_reweigh_only_when_cost_justified() {
            // Large rows (10_000) with mean_btran = 20 => reweigh_cost = 200_000.
            // Without enough drift or FTRAN work, DSE skips full reweigh, and triggers
            // Reweigh once repick drift exceeds reweigh_cost.
            let mut acc = account::Account::new(settings::Devex::Off);
            assert_eq!(
                feed_interval(
                    &mut acc,
                    pricing::Mode::Dse,
                    weight::Provenance::Unweighed,
                    10_000,
                    10,
                    (100, 100, 100, 20),
                    (1.0, 1)
                ),
                None
            );
            // Accumulate heavy repick drift until >= 200_000.
            let mut triggered = false;
            for _ in 0..200 {
                if feed_interval(
                    &mut acc,
                    pricing::Mode::Dse,
                    weight::Provenance::Unweighed,
                    10_000,
                    20,
                    (100, 100, 500, 20),
                    (1.0, 20),
                ) == Some(account::BoundarySwitch::Reweigh)
                {
                    triggered = true;
                    break;
                }
            }
            assert!(triggered);
        }

        #[test]
        fn rows_account_switches_to_devex_while_pivot_rows_stay_dense() {
            let mut plain = account::Account::new(settings::Devex::Account);
            let mut rows_acc = account::Account::new(settings::Devex::Rows);
            let rows = 50_u32;

            for _ in 0..3 {
                for _ in 0..32 {
                    for acc in [&mut plain, &mut rows_acc] {
                        acc.record_chuzr(10);
                        acc.record_btran_rho(
                            10,
                            5,
                            weight::WeightDrift::Close,
                            weight::Refresh::Keep,
                        );
                        acc.record_price(150, 150, 0);
                        acc.record_entering(10);
                        acc.record_update_columns(10, 5, 0, 0);
                        acc.pivoted(5, 1.0);
                    }
                }
                assert_ne!(
                    plain.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, rows),
                    Some(account::BoundarySwitch::Devex)
                );
                let sw =
                    rows_acc.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, rows);
                if rows_acc.drift.streaks.row == 0 {
                    assert_eq!(sw, Some(account::BoundarySwitch::Devex));
                }
            }
        }
    }
}
mod candidate {
    //! Vector of primal infeasibilities for CHUZR.
    //!
    //! Staleness rules force a full look after any x_B move outside a pivot; rows found feasible are dropped; debug audit of the invariant.
    //!
    //! # References
    //!
    //! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

    use crate::dual::pivot;
    use crate::dual::pricing::ranking;
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::{index, invariant};

    // The basis positions that may be primal infeasible: every infeasible one is listed. A pivot
    // moves x_B only where α_q and the flips' column have entries, so those positions are listed
    // after it; anything else that moves x_B makes the list stale, and the next CHUZR looks at every
    // position again. CHUZR drops the positions it finds feasible. The list keeps the order rows were
    // listed in; a position taken off it leaves its slot behind until the list is compacted. While
    // CHUZR ranks them, the ranking keeps the listed rows in a heap by score as well.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Candidates {
        listing: index::Vec<index::Position, Listing>,
        list: Vec<index::Position>,
        listed: u32,
        freshness: Freshness,
        ranking: ranking::Ranking,
    }

    impl Candidates {
        pub(crate) fn new(rows: u32) -> Candidates {
            let mut listing = index::Vec::new();
            listing.fill(rows, Listing::Unlisted);

            Candidates {
                listing,
                list: Vec::new(),
                listed: 0,
                freshness: Freshness::Stale,
                ranking: ranking::Ranking::new(rows),
            }
        }

        pub(crate) fn append(&mut self) {
            self.listing.push(Listing::Unlisted);
            self.ranking.append();
            self.freshness = Freshness::Stale;
        }

        pub(crate) fn invalidate(&mut self) {
            self.freshness = Freshness::Stale;
        }

        // Every listed row's weight changed, or the tolerance its δ is measured by: the next ranked
        // CHUZR keys every listed row again, and the list stays as it is.
        pub(crate) fn rekey(&mut self) {
            self.ranking.forget();
        }

        // The weight of `position` changed.
        pub(crate) fn mark(&mut self, position: index::Position) -> Result<(), invariant::Error> {
            self.ranking.mark(position)
        }

        // Returns the positions listed or listed again.
        pub(crate) fn touch(
            &mut self,
            moved: &[&scattered::Scattered<index::Position>],
        ) -> Result<u64, invariant::Error> {
            if self.freshness == Freshness::Stale {
                return Ok(0);
            }

            let mut touched: u64 = 0;
            for &vector in moved {
                for &position in vector.keys_slice() {
                    self.list(position)?;
                    touched = touched.saturating_add(1);
                }
            }
            Ok(touched)
        }

        // Returns the positions listed or listed again.
        pub(crate) fn touch_position(
            &mut self,
            position: index::Position,
        ) -> Result<u64, invariant::Error> {
            if self.freshness == Freshness::Stale {
                return Ok(0);
            }

            self.list(position)?;
            Ok(1)
        }

        // Ready for a CHUZR: a stale list becomes every position, in position order, with the heap to
        // be built again. Returns whether it was made afresh.
        pub(crate) fn prepare(&mut self) -> bool {
            if self.freshness == Freshness::Fresh {
                return false;
            }
            self.ranking.forget();
            self.list.clear();
            for (slot, listing) in (0..).zip(self.listing.values_mut()) {
                *listing = Listing::Listed(slot);
                self.list.push(index::Position::from_slot(slot));
            }
            self.listed = self.listing.count();
            self.freshness = Freshness::Fresh;
            true
        }

        pub(crate) fn rows(&self) -> u32 {
            self.listing.count()
        }

        pub(crate) fn listed(&self) -> u64 {
            u64::from(self.listed)
        }

        // Keeps the listed positions `keep` returns true for, in the order they were listed, and
        // stops asking once it fails.
        pub(crate) fn retain(
            &mut self,
            mut keep: impl FnMut(index::Position) -> Result<bool, invariant::Error>,
        ) -> Result<(), invariant::Error> {
            self.compact(|_, position| keep(position))
        }

        // Keys the listed rows whose δ or weight changed, or every listed row when the heap is to be
        // rebuilt, and drops those `evaluate` finds feasible; returns the work, and the part of it
        // that ordered a rebuilt heap.
        pub(crate) fn rank(
            &mut self,
            evaluate: impl FnMut(index::Position) -> Result<Option<ranking::Entry>, invariant::Error>,
        ) -> Result<(u64, u64), invariant::Error> {
            let ranked = self.keyed(evaluate);
            // A heap left part built or part keyed would steer a later CHUZR as if it held every
            // listed row's key: on a failure it is built again at the next.
            if ranked.is_err() {
                self.ranking.forget();
            }
            ranked
        }

        // Whether a listed row's score is not a number, so that only the list's order decides.
        pub(crate) fn is_unordered(&self) -> bool {
            self.ranking.is_unordered()
        }

        // The best listed entry `excluded` allows, by score and then rank, tied when another allowed
        // entry has its score; returns the work as well.
        pub(crate) fn top(
            &mut self,
            excluded: impl Fn(index::Position) -> bool,
        ) -> (Option<(ranking::Entry, pivot::Tie)>, u64) {
            self.ranking.top(excluded)
        }

        // One pass over the list in its order that asks `keep` of every listed position, takes off
        // the ones it returns false for and moves the rest up into the slots left behind. Once `keep`
        // or a removal fails, the rest are kept without asking, and the first failure is returned.
        fn compact(
            &mut self,
            mut keep: impl FnMut(&mut Candidates, index::Position) -> Result<bool, invariant::Error>,
        ) -> Result<(), invariant::Error> {
            let mut list = std::mem::take(&mut self.list);
            let mut failure = Ok(());
            let mut kept: u32 = 0;
            for read in 0..list.len() {
                let Some(&position) = list.get(read) else {
                    break;
                };
                if !self.is_listed_at(position, read) {
                    continue;
                }
                if failure.is_ok() {
                    match keep(self, position) {
                        Ok(true) => {}
                        Ok(false) => {
                            failure = self.unlist(position).map(|_| ());
                            continue;
                        }
                        Err(error) => failure = Err(error),
                    }
                }
                if let (Some(slot), Some(listing)) =
                    (list.get_mut(kept as usize), self.listing.get_mut(position))
                {
                    *slot = position;
                    *listing = Listing::Listed(kept);
                }
                kept = kept.saturating_add(1);
            }
            list.truncate(kept as usize);
            self.list = list;
            failure
        }

        fn keyed(
            &mut self,
            mut evaluate: impl FnMut(
                index::Position,
            ) -> Result<Option<ranking::Entry>, invariant::Error>,
        ) -> Result<(u64, u64), invariant::Error> {
            let mut work: u64 = 0;
            let mut built: u64 = 0;
            if self.ranking.is_kept() {
                while let Some(position) = self.ranking.next_dirty() {
                    if self.listing.get(position) == Some(&Listing::Unlisted) {
                        continue;
                    }
                    work = work.saturating_add(1);
                    let keyed = match evaluate(position)? {
                        Some(entry) => self.ranking.key(entry)?,
                        None => self.unlist(position)?,
                    };
                    work = work.saturating_add(keyed);
                }
            } else {
                work = self.restage(evaluate)?;
                built = self.ranking.heapify()?;
                work = work.saturating_add(built);
            }

            let slots = self.list.len() as u64;
            if slots > self.listed().saturating_mul(2).saturating_add(64) {
                self.retain(|_| Ok(true))?;
                work = work.saturating_add(slots);
            }
            Ok((work, built))
        }

        // The heap built afresh from every listed row, in one pass that compacts the list as `retain`
        // does; returns the rows looked at.
        fn restage(
            &mut self,
            mut evaluate: impl FnMut(
                index::Position,
            ) -> Result<Option<ranking::Entry>, invariant::Error>,
        ) -> Result<u64, invariant::Error> {
            self.ranking.clear();
            let mut looked: u64 = 0;
            self.compact(|candidates, position| {
                looked = looked.saturating_add(1);
                match evaluate(position)? {
                    Some(entry) => candidates.ranking.stage(entry).map(|()| true),
                    None => Ok(false),
                }
            })?;
            Ok(looked)
        }

        fn is_listed_at(&self, position: index::Position, slot: usize) -> bool {
            self.listing.get(position).is_some_and(|&listing| {
                listing == Listing::Listed(u32::try_from(slot).unwrap_or(u32::MAX))
            })
        }

        fn list(&mut self, position: index::Position) -> Result<(), invariant::Error> {
            let listing = self.listing.get_mut(position).ok_or(invariant::Error {
                at: "candidates::list",
            })?;

            if *listing == Listing::Unlisted {
                *listing = Listing::Listed(u32::try_from(self.list.len()).map_err(|_| {
                    invariant::Error {
                        at: "candidates::list",
                    }
                })?);
                self.list.push(position);
                self.listed = self.listed.saturating_add(1);
            }
            self.ranking.mark(position)
        }

        // Returns the work of taking its entry out of the heap.
        fn unlist(&mut self, position: index::Position) -> Result<u64, invariant::Error> {
            let listing = self.listing.get_mut(position).ok_or(invariant::Error {
                at: "candidates::unlist",
            })?;
            if *listing != Listing::Unlisted {
                *listing = Listing::Unlisted;
                self.listed = self.listed.saturating_sub(1);
            }
            self.ranking.unlist(position)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Candidates {
        fn clone(&self) -> Candidates {
            Candidates {
                listing: self.listing.clone(),
                list: self.list.clone(),
                listed: self.listed,
                freshness: self.freshness,
                ranking: self.ranking.clone(),
            }
        }

        fn clone_from(&mut self, source: &Candidates) {
            self.listing.clone_from(&source.listing);
            self.list.clone_from(&source.list);
            self.listed = source.listed;
            self.freshness = source.freshness;
            self.ranking.clone_from(&source.ranking);
        }
    }

    // Whether a basis position is on the list of rows that may be primal infeasible, and where in
    // the list it stands.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Listing {
        Listed(u32),
        Unlisted,
    }

    // Whether the candidate list covers every infeasible row, or x_B changed outside a pivot and
    // every row must be looked at again.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Freshness {
        Fresh,
        Stale,
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::pivot;
        use crate::dual::pricing::{candidate, ranking, selection};
        use crate::hash;
        use crate::index::{self, Key as _};

        const ROWS: u32 = 40;

        // A deterministic stream of draws.
        struct Draws(u64);

        impl Draws {
            fn next(&mut self, below: u64) -> u64 {
                self.0 = self.0.wrapping_add(1);
                hash::SplitMix::mix(self.0) % below
            }

            fn pick<T: Copy>(&mut self, from: &[T]) -> T {
                *from.get(self.next(from.len() as u64) as usize).unwrap()
            }
        }

        fn position(slot: u32) -> index::Position {
            index::Position::from_slot(slot)
        }

        // The row a scan of every infeasible, allowed position chooses, and whether the second key
        // decided it.
        fn scanned(rows: &[(f64, f64)], excluded: &[bool]) -> Option<(pivot::Leaving, pivot::Tie)> {
            let mut best = None;
            for (slot, &(infeasibility, weight)) in rows.iter().enumerate() {
                let slot = u32::try_from(slot).unwrap();
                if infeasibility != 0.0 && !excluded.get(slot as usize).unwrap() {
                    let var = index::Var::from_slot(slot);
                    best = selection::Choice::better(
                        best,
                        position(slot),
                        var,
                        (infeasibility, weight),
                    );
                }
            }
            best.map(|best| (best.leaving(), best.tie()))
        }

        // The heap's entry for a position, or none where it is feasible.
        fn entry(rows: &[(f64, f64)], position: index::Position) -> Option<ranking::Entry> {
            let slot = position.slot();
            let (infeasibility, weight) = *rows.get(slot).unwrap();
            let var = index::Var::from_slot(u32::try_from(slot).unwrap());
            (infeasibility != 0.0).then(|| {
                ranking::Entry::new(
                    pivot::Leaving {
                        position,
                        var,
                        infeasibility,
                    },
                    selection::Choice::score(infeasibility, weight),
                )
            })
        }

        // Rows whose δ or weight change one at a time, all weights at once, or none, and exclusions
        // that differ at every choice: the heap's top and its tie are the scan's every time, with ties
        // common, infinite scores and zero ones among them.
        #[test]
        fn the_ranked_choice_is_the_scan_of_every_row() {
            let infeasibilities = [0.0, 0.0, 1.0, -1.0, 2.0, 0.5, -0.5, f64::INFINITY, 1e-200];
            let weights = [1.0, 2.0, 4.0, 0.25, f64::INFINITY];
            for seed in 1..=3_u64 {
                let mut draws = Draws(seed);
                let mut rows: Vec<(f64, f64)> = (0..ROWS)
                    .map(|_| (draws.pick(&infeasibilities), draws.pick(&weights[..4])))
                    .collect();
                let mut candidates = candidate::Candidates::new(ROWS);
                let mut chosen = 0;

                for _ in 0..2_000 {
                    match draws.next(6) {
                        0 | 1 => {
                            let slot = draws.next(u64::from(ROWS)) as u32;
                            let row = rows.get_mut(slot as usize).unwrap();
                            row.0 = draws.pick(&infeasibilities);
                            if row.1.is_infinite() && row.0.is_infinite() {
                                row.1 = 1.0;
                            }
                            candidates.touch_position(position(slot)).unwrap();
                        }
                        2 => {
                            let slot = draws.next(u64::from(ROWS)) as u32;
                            let row = rows.get_mut(slot as usize).unwrap();
                            row.1 = draws.pick(&weights);
                            if row.1.is_infinite() && row.0.is_infinite() {
                                row.1 = 1.0;
                            }
                            candidates.mark(position(slot)).unwrap();
                        }
                        3 if draws.next(10) == 0 => {
                            for row in &mut rows {
                                row.1 = draws.pick(&weights[..4]);
                            }
                            candidates.rekey();
                        }
                        _ => {
                            let excluded: Vec<bool> =
                                (0..ROWS).map(|_| draws.next(8) == 0).collect();
                            let _ = candidates.prepare();
                            let _ = candidates
                                .rank(|position| Ok(entry(&rows, position)))
                                .unwrap();
                            assert!(!candidates.is_unordered());
                            let infeasible = rows.iter().filter(|row| row.0 != 0.0).count() as u64;
                            assert_eq!(candidates.listed(), infeasible);

                            let (top, _) =
                                candidates.top(|position| *excluded.get(position.slot()).unwrap());
                            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
                            assert_eq!(top, scanned(&rows, &excluded));
                            chosen += usize::from(top.is_some());
                        }
                    }
                }
                assert!(chosen > 100);
            }
        }

        // The list keeps the order rows were listed in through removals and its compaction.
        #[test]
        fn the_list_keeps_its_order() {
            let mut candidates = candidate::Candidates::new(ROWS);
            let _ = candidates.prepare();
            let mut order = Vec::new();
            candidates
                .retain(|position| {
                    order.push(position.slot());
                    Ok(position.slot() % 3 == 0)
                })
                .unwrap();
            assert_eq!(order, (0..ROWS as usize).collect::<Vec<_>>());

            for slot in [7, 2, 5] {
                candidates.touch_position(position(slot)).unwrap();
            }
            let mut seen = Vec::new();
            candidates
                .retain(|position| {
                    seen.push(position.slot());
                    Ok(true)
                })
                .unwrap();
            let mut expected: Vec<usize> =
                (0..ROWS as usize).filter(|slot| slot % 3 == 0).collect();
            expected.extend([7, 2, 5]);
            assert_eq!(seen, expected);
            assert_eq!(candidates.listed(), expected.len() as u64);
        }

        // A keying that fails partway, while the heap is built or while marked rows are keyed again,
        // leaves no heap that a later CHUZR trusts: the next keying builds it again, and its top is the
        // scan's.
        #[test]
        fn a_failed_keying_builds_the_heap_again() {
            let mut draws = Draws(5);
            let mut rows: Vec<(f64, f64)> = (0..ROWS)
                .map(|_| {
                    (
                        draws.pick(&[0.0, 1.0, -2.0, 0.5]),
                        draws.pick(&[1.0, 2.0, 4.0]),
                    )
                })
                .collect();
            let mut candidates = candidate::Candidates::new(ROWS);
            let _ = candidates.prepare();
            let failing = |at: usize, rows: &[(f64, f64)]| {
                let rows = rows.to_vec();
                move |position: index::Position| {
                    if position.slot() == at {
                        return Err(crate::invariant::Error { at: "test" });
                    }
                    Ok(entry(&rows, position))
                }
            };
            let none = |_: index::Position| false;

            assert!(candidates.rank(failing(ROWS as usize / 2, &rows)).is_err());
            candidates
                .rank(|position| Ok(entry(&rows, position)))
                .unwrap();
            let (top, _) = candidates.top(none);
            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
            assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));

            let best = top.unwrap().0.position.slot();
            for slot in [best, 3, 11, 29] {
                let row = rows.get_mut(slot).unwrap();
                *row = (row.0 + 8.0 * (slot as f64 + 1.0), 1.0);
                candidates
                    .touch_position(position(u32::try_from(slot).unwrap()))
                    .unwrap();
            }
            assert!(candidates.rank(failing(29, &rows)).is_err());
            candidates
                .rank(|position| Ok(entry(&rows, position)))
                .unwrap();
            let (top, _) = candidates.top(none);
            let top = top.map(|(entry, tie)| (entry.leaving(), tie));
            assert_eq!(top, scanned(&rows, &[false; ROWS as usize]));
            assert_eq!(top.unwrap().0.position.slot(), 29);
        }
    }
}
mod devex {
    //! Dual Devex reference weights and reference framework.
    //!
    //! Exact DSE weights reinterpreted as Devex weights over the logicals framework when switching; a framework restart writes only variables that changed places; reset factor 16 by measurement.
    //!
    //! # References
    //!
    //! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
    //! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
    //! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.

    use crate::dual::pricing::{self, weight};
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::state::partition;
    use crate::{index, invariant};

    // Which kind of weight pivots keep, and, for Devex weights, the framework they are measured in.
    // Exact steepest-edge weights are Devex weights over the logicals; any others are measured in a
    // framework started afresh at the next check.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Devex {
        mode: pricing::Mode,
        framework: Framework,
        structurals: u32,
    }

    impl Devex {
        pub(crate) fn new(mode: pricing::Mode, structurals: u32) -> Devex {
            Devex {
                mode,
                framework: Framework::new(),
                structurals,
            }
        }

        pub(crate) fn mode(&self) -> pricing::Mode {
            self.mode
        }

        pub(crate) fn switch(
            &mut self,
            mode: pricing::Mode,
            provenance: weight::Provenance,
            rows: u32,
        ) {
            self.mode = mode;
            self.adopt(provenance, rows);
        }

        // Weights loaded or switched to: exact ones are measured in the logicals, any others in no
        // framework until the next check starts one.
        pub(crate) fn adopt(&mut self, provenance: weight::Provenance, rows: u32) {
            if self.mode != pricing::Mode::Devex {
                return;
            }
            match provenance {
                weight::Provenance::Exact => self.framework.logicals(self.structurals, rows),
                weight::Provenance::Unweighed | weight::Provenance::Reference => {
                    self.framework.lose();
                }
            }
        }

        // The leaving row's weight against the value its framework gives it from the priced row.
        // One off by more than `factor` either way, or a stale framework, starts a framework from
        // the basis of the moment, in which every weight is 1.
        pub(crate) fn check(
            &mut self,
            (weight, leaving): (f64, index::Var),
            partition: &partition::Partition,
            row: &scattered::Scattered<index::Var>,
            (factor, rows): (f64, u32),
        ) -> Result<Check, invariant::Error> {
            let read = if self.framework.is_stale() {
                0
            } else {
                let (reference, read) = self.framework.reference(leaving, row)?;
                let read = u64::try_from(read).unwrap_or(u64::MAX);
                if weight <= factor * reference && reference <= factor * weight {
                    return Ok(Check::Fits { read });
                }
                read
            };
            let written = self
                .framework
                .start(partition, self.structurals.saturating_add(rows))?;
            Ok(Check::Restarted { read, written })
        }

        // `leaving` gave its place to `entering` at a pivot.
        pub(crate) fn exchanged(
            &mut self,
            leaving: index::Var,
            entering: index::Var,
        ) -> Result<(), invariant::Error> {
            if self.mode != pricing::Mode::Devex {
                return Ok(());
            }
            self.framework.exchange(leaving, entering)
        }

        // The basis changed other than by a pivot.
        pub(crate) fn lose(&mut self) {
            self.framework.lose();
        }

        pub(crate) fn append(&mut self) {
            self.framework.append();
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Devex {
        fn clone(&self) -> Devex {
            Devex {
                mode: self.mode,
                framework: self.framework.clone(),
                structurals: self.structurals,
            }
        }

        fn clone_from(&mut self, source: &Devex) {
            self.mode = source.mode;
            self.framework.clone_from(&source.framework);
            self.structurals = source.structurals;
        }
    }

    // What checking the leaving row's weight against its framework found, and the entries read: a
    // weight within the set factor, or a framework started afresh, which the weights follow by
    // starting every weight at 1, with the entries that start wrote.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Check {
        Fits { read: u64 },
        Restarted { read: u64, written: u64 },
    }

    impl Check {
        pub(crate) fn read(self) -> u64 {
            match self {
                Check::Fits { read } | Check::Restarted { read, .. } => read,
            }
        }
    }

    // The reference framework Devex weights are measured in: a set of variables. The weight of a
    // basic position estimates the squared norm of its tableau row over the framework's members, so
    // a framework started from the basis of the moment makes every weight 1. Steepest-edge weights
    // are the same estimate over the logicals, since ρ_i is the tableau row over the logical columns
    // and a basic logical's entry in it is 0 or ±1; exact ones make that framework the right one.
    // The members that may be nonbasic are listed, so that a check reads the shorter of that list
    // and the pivot row, and so are the variables that entered the basis from outside, so that a new
    // framework started after one started from a basis rewrites only those two lists. The set is
    // kept only while Devex weights are in use, and a stale one is replaced at the next check by one
    // written whole.
    #[derive(Debug, PartialEq)]
    struct Framework {
        members: index::Vec<index::Var, Membership>,
        departed: Vec<index::Var>,
        entered: Vec<index::Var>,
        state: State,
    }

    impl Framework {
        fn new() -> Framework {
            Framework {
                members: index::Vec::new(),
                departed: Vec::new(),
                entered: Vec::new(),
                state: State::Stale,
            }
        }

        fn is_stale(&self) -> bool {
            self.state == State::Stale
        }

        // The weights no longer fit the set they were measured in, or the basis changed other than
        // by a pivot.
        fn lose(&mut self) {
            self.state = State::Stale;
        }

        // Every logical, the framework exact steepest-edge weights are measured in; each is listed,
        // basic or not. The basic structurals are outside it and unlisted, so the next start writes
        // the whole set.
        fn logicals(&mut self, structurals: u32, rows: u32) {
            let variables = structurals.saturating_add(rows);
            self.members.fill(variables, Membership::Outside);
            self.departed.clear();
            self.entered.clear();
            for (slot, member) in (0_u32..).zip(self.members.values_mut()) {
                if slot >= structurals {
                    *member = Membership::Departed;
                    self.departed.push(index::Var::from_slot(slot));
                }
            }
            self.state = State::Logicals;
        }

        // The basic variables of the moment, in which every weight is 1. Returns the entries
        // written. Since a start from a basis only the listed variables can have changed places, so
        // a framework started that way rewrites those alone.
        fn start(
            &mut self,
            partition: &partition::Partition,
            variables: u32,
        ) -> Result<u64, invariant::Error> {
            if self.state == State::Started && self.members.count() == variables {
                let written = self.restart(partition)?;
                #[cfg(debug_assertions)]
                for (var, &member) in self.members.iter() {
                    let basic = partition.is_basic(var)?;
                    if (member == Membership::Basic) != basic || (member == Membership::Departed) {
                        return Err(invariant::Error {
                            at: "framework::start restarted",
                        });
                    }
                }
                return Ok(written);
            }
            self.members.fill(variables, Membership::Outside);
            self.departed.clear();
            self.entered.clear();
            let mut written = u64::from(variables);
            for (_, var) in partition.positions() {
                *self.members.get_mut(var).ok_or(invariant::Error {
                    at: "framework::start",
                })? = Membership::Basic;
                written = written.saturating_add(1);
            }
            self.state = State::Started;
            Ok(written)
        }

        fn restart(&mut self, partition: &partition::Partition) -> Result<u64, invariant::Error> {
            let missing = invariant::Error {
                at: "framework::restart",
            };
            let written = self.departed.len().saturating_add(self.entered.len());
            for var in self.departed.drain(..).chain(self.entered.drain(..)) {
                *self.members.get_mut(var).ok_or(missing)? = if partition.is_basic(var)? {
                    Membership::Basic
                } else {
                    Membership::Outside
                };
            }
            Ok(u64::try_from(written).unwrap_or(u64::MAX))
        }

        // `leaving` left the basis at a pivot and `entering` took its place.
        fn exchange(
            &mut self,
            leaving: index::Var,
            entering: index::Var,
        ) -> Result<(), invariant::Error> {
            if self.state == State::Stale {
                return Ok(());
            }
            let missing = invariant::Error {
                at: "framework::exchange",
            };
            let member = self.members.get_mut(leaving).ok_or(missing)?;
            if *member == Membership::Basic {
                *member = Membership::Departed;
                self.departed.push(leaving);
            }
            if *self.members.get(entering).ok_or(missing)? == Membership::Outside {
                self.entered.push(entering);
            }
            Ok(())
        }

        // A new logical, basic in a new position: a member, as it would be in a framework started
        // now.
        fn append(&mut self) {
            if self.members.count() > 0 {
                let _ = self.members.push(Membership::Basic);
            }
        }

        // The leaving row's weight as the framework defines it, and the entries read: the squares
        // of the pivot row's entries at the members, and 1 if the leaving variable is a member. The
        // pivot row holds the nonbasics alone, each of which is outside or listed, so either the
        // list or the row is read, whichever is shorter; a listed variable that is basic again
        // reads as zero.
        fn reference(
            &self,
            leaving: index::Var,
            row: &scattered::Scattered<index::Var>,
        ) -> Result<(f64, usize), invariant::Error> {
            let missing = invariant::Error {
                at: "framework::reference",
            };
            let outside = |var| -> Result<bool, invariant::Error> {
                Ok(*self.members.get(var).ok_or(missing)? == Membership::Outside)
            };
            let mut reference = if outside(leaving)? { 0.0 } else { 1.0 };

            if self.departed.len() < row.count() {
                for &var in &self.departed {
                    let alpha = row.value(var).ok_or(missing)?;
                    reference += alpha * alpha;
                }
                return Ok((reference, self.departed.len()));
            }
            if row.tracking() == scattered::Index::Lost {
                for (slot, &alpha) in (0_u32..).zip(row.values()) {
                    if alpha != 0.0 && !outside(index::Var::from_slot(slot))? {
                        reference += alpha * alpha;
                    }
                }
                return Ok((reference, row.count()));
            }
            for (var, alpha) in row.entries() {
                if !outside(var)? {
                    reference += alpha * alpha;
                }
            }
            Ok((reference, row.count()))
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Framework {
        fn clone(&self) -> Framework {
            Framework {
                members: self.members.clone(),
                departed: self.departed.clone(),
                entered: self.entered.clone(),
                state: self.state,
            }
        }

        fn clone_from(&mut self, source: &Framework) {
            self.members.clone_from(&source.members);
            self.departed.clone_from(&source.departed);
            self.entered.clone_from(&source.entered);
            self.state = source.state;
        }
    }

    // A variable's place in a Devex framework: outside it, a member basic since the framework
    // started, or a member that may have left the basis since, which the framework lists.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Membership {
        #[default]
        Outside,
        Basic,
        Departed,
    }

    // How a framework was last written, which decides how the next start writes it. A stale one no
    // longer fits the weights. The logicals framework leaves the structurals basic at the time
    // outside and unlisted, so a start after it writes the whole set. A framework started from a
    // basis lists every variable that changed places since, so a start after it rewrites those
    // alone.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum State {
        #[default]
        Stale,
        Logicals,
        Started,
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::pricing::devex;
        use crate::index::{self, Key as _};
        use crate::sparse::scattered;
        use crate::state::partition;

        // Two structurals and two logicals; ρ_r over the logicals is what exact weights measure.
        fn row(entries: &[(u32, f64)]) -> scattered::Scattered<index::Var> {
            let mut row = scattered::Scattered::new(4);
            for &(slot, value) in entries {
                row.add(index::Var::from_slot(slot), value, scattered::Mode::Sparse)
                    .unwrap();
            }
            row
        }

        // Over the logicals the framework's value is ‖ρ_r‖²: the logicals' entries of the pivot row
        // squared, and 1 for a logical leaving. Read through the list of members or through the row,
        // whichever is shorter, it is the same.
        #[test]
        fn the_logicals_framework_gives_the_steepest_edge_norm_by_list_or_by_row() {
            let mut framework = devex::Framework::new();
            framework.logicals(2, 2);
            assert!(!framework.is_stale());

            let long = row(&[(0, 3.0), (1, 5.0), (2, 2.0)]);
            let (reference, read) = framework
                .reference(index::Var::from_slot(1), &long)
                .unwrap();
            assert_eq!((reference, read), (4.0, 2));

            let short = row(&[(3, 2.0)]);
            let (reference, read) = framework
                .reference(index::Var::from_slot(2), &short)
                .unwrap();
            assert_eq!((reference, read), (5.0, 1));
        }

        #[test]
        fn a_lost_framework_is_stale_and_ignores_exchanges() {
            let mut framework = devex::Framework::new();
            assert!(framework.is_stale());
            framework
                .exchange(index::Var::from_slot(0), index::Var::from_slot(1))
                .unwrap();
            framework.logicals(2, 2);
            framework.lose();
            assert!(framework.is_stale());
        }

        // The logicals framework leaves a basic structural outside and unlisted, so the start after it
        // writes the whole set: every basic variable, the structural among them, is a member.
        #[test]
        fn a_start_after_the_logicals_framework_makes_every_basic_variable_a_member() {
            let mut partition = partition::Partition::slack(2, 2);
            partition
                .exchange(
                    index::Position::from_slot(0),
                    index::Var::from_slot(0),
                    partition::Status::Lower,
                )
                .unwrap();
            let mut framework = devex::Framework::new();
            framework.logicals(2, 2);
            let written = framework.start(&partition, 4).unwrap();

            assert_eq!(written, 6);
            for (var, &member) in framework.members.iter() {
                let basic = partition.is_basic(var).unwrap();
                assert_eq!(member == devex::Membership::Basic, basic, "{var:?}");
            }
            let (reference, _) = framework
                .reference(index::Var::from_slot(0), &row(&[(2, 3.0)]))
                .unwrap();
            assert_eq!(reference, 1.0);
        }
    }
}
mod ranking {
    //! Indexed binary heap for CHUZR.
    //!
    //! Key δ²/w with −0 normalised and the smaller basic variable winning a tie, so the heap top equals the scan's choice; work returned per operation.
    //!
    //! # References
    //!
    //! - J. W. J. Williams (1964). Algorithm 232: Heapsort. Communications of the ACM 7(6):347-348.

    use std::cmp::Ordering;

    use crate::dual::pivot;
    use crate::{index, invariant};

    // The listed rows in a heap by score, for CHUZR on a large basis: the positions whose δ or
    // weight changed since they were keyed, to key again at the next CHUZR, and the listed positions
    // whose score is not a number, which have no place in the heap.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Ranking {
        heap: Heap,
        pending: index::Vec<index::Position, bool>,
        dirty: Vec<index::Position>,
        unordered: index::Vec<index::Position, bool>,
        nans: u32,
        upkeep: Upkeep,
        frontier: Vec<usize>,
    }

    impl Ranking {
        pub(crate) fn new(rows: u32) -> Ranking {
            let mut flags = index::Vec::new();
            flags.fill(rows, false);
            Ranking {
                heap: Heap::new(rows),
                pending: flags.clone(),
                dirty: Vec::new(),
                unordered: flags,
                nans: 0,
                upkeep: Upkeep::Rebuild,
                frontier: Vec::new(),
            }
        }

        pub(crate) fn append(&mut self) {
            self.heap.append();
            self.pending.push(false);
            self.unordered.push(false);
            self.upkeep = Upkeep::Rebuild;
        }

        // Every listed row is to be keyed again at the next CHUZR.
        pub(crate) fn forget(&mut self) {
            self.upkeep = Upkeep::Rebuild;
        }

        pub(crate) fn is_kept(&self) -> bool {
            self.upkeep == Upkeep::Kept
        }

        // Whether a listed row's score is not a number, so that only the list's order decides.
        pub(crate) fn is_unordered(&self) -> bool {
            self.nans > 0
        }

        // The δ or the weight of `position` changed.
        pub(crate) fn mark(&mut self, position: index::Position) -> Result<(), invariant::Error> {
            if !self.is_kept() {
                return Ok(());
            }
            let pending = self.pending.get_mut(position).ok_or(invariant::Error {
                at: "ranking::mark",
            })?;
            if !*pending {
                *pending = true;
                self.dirty.push(position);
            }
            Ok(())
        }

        pub(crate) fn next_dirty(&mut self) -> Option<index::Position> {
            let position = self.dirty.pop()?;
            if let Some(pending) = self.pending.get_mut(position) {
                *pending = false;
            }
            Some(position)
        }

        // An empty heap, to be staged from the whole list.
        pub(crate) fn clear(&mut self) {
            self.heap.clear();
            while self.next_dirty().is_some() {}
            self.unordered.values_mut().fill(false);
            self.nans = 0;
            self.upkeep = Upkeep::Kept;
        }

        // A listed row keyed afresh; returns the work.
        pub(crate) fn key(&mut self, entry: Entry) -> Result<u64, invariant::Error> {
            let position = entry.position();
            self.order(position, entry.is_ordered())?;
            if entry.is_ordered() {
                self.heap.set(entry)
            } else {
                self.heap.remove(position)
            }
        }

        // A listed row keyed afresh while the heap is rebuilt, ordered by the next `heapify`.
        pub(crate) fn stage(&mut self, entry: Entry) -> Result<(), invariant::Error> {
            self.order(entry.position(), entry.is_ordered())?;
            if entry.is_ordered() {
                self.heap.stage(entry)?;
            }
            Ok(())
        }

        pub(crate) fn heapify(&mut self) -> Result<u64, invariant::Error> {
            self.heap.heapify()
        }

        // A row taken off the list; returns the work.
        pub(crate) fn unlist(
            &mut self,
            position: index::Position,
        ) -> Result<u64, invariant::Error> {
            self.order(position, true)?;
            self.heap.remove(position)
        }

        // The best entry `excluded` allows, found from the top through the excluded ones, and
        // whether another such entry has its score: those sit where every entry above them scores at
        // least as much. Returns the entries looked at as the work.
        pub(crate) fn top(
            &mut self,
            excluded: impl Fn(index::Position) -> bool,
        ) -> (Option<(Entry, pivot::Tie)>, u64) {
            let mut work: u64 = 0;
            self.frontier.clear();
            if self.heap.get(0).is_some() {
                self.frontier.push(0);
            }
            let mut best = None;
            while let Some(at) = self.frontier_best() {
                let slot = self.frontier.swap_remove(at);
                work = work.saturating_add(1);
                let Some(&entry) = self.heap.get(slot) else {
                    continue;
                };
                if !excluded(entry.position()) {
                    best = Some((slot, entry));
                    break;
                }
                self.children(slot);
            }
            let Some((chosen, best)) = best else {
                self.frontier.clear();
                return (None, work);
            };

            let mut tie = pivot::Tie::Alone;
            self.frontier.clear();
            if chosen == 0 {
                for child in [1_usize, 2_usize] {
                    let Some(&entry) = self.heap.get(child) else {
                        continue;
                    };
                    work = work.saturating_add(1);
                    match entry.compare(&best) {
                        Ordering::Less => {}
                        Ordering::Equal if !excluded(entry.position()) => {
                            tie = pivot::Tie::Tied;
                            self.frontier.clear();
                            return (Some((best, tie)), work);
                        }
                        _ => self.frontier.push(child),
                    }
                }
            } else {
                self.frontier.push(0);
            }
            while let Some(slot) = self.frontier.pop() {
                let Some(&entry) = self.heap.get(slot) else {
                    continue;
                };
                work = work.saturating_add(1);
                match entry.compare(&best) {
                    Ordering::Less => continue,
                    Ordering::Equal if slot != chosen && !excluded(entry.position()) => {
                        tie = pivot::Tie::Tied;
                        break;
                    }
                    _ => self.children(slot),
                }
            }
            self.frontier.clear();
            (Some((best, tie)), work)
        }

        // The frontier's place holding the entry that belongs highest.
        fn frontier_best(&self) -> Option<usize> {
            let mut best: Option<(usize, &Entry)> = None;
            for (at, &slot) in self.frontier.iter().enumerate() {
                let Some(entry) = self.heap.get(slot) else {
                    continue;
                };
                if best.is_none_or(|(_, top)| entry.above(top)) {
                    best = Some((at, entry));
                }
            }
            best.map(|(at, _)| at)
        }

        fn children(&mut self, slot: usize) {
            let left = slot.saturating_mul(2).saturating_add(1);
            for child in [left, left.saturating_add(1)] {
                if self.heap.get(child).is_some() {
                    self.frontier.push(child);
                }
            }
        }

        // Records whether the score of `position` is a number.
        fn order(
            &mut self,
            position: index::Position,
            ordered: bool,
        ) -> Result<(), invariant::Error> {
            let unordered = self.unordered.get_mut(position).ok_or(invariant::Error {
                at: "ranking::order",
            })?;
            match (*unordered, ordered) {
                (true, true) => self.nans = self.nans.saturating_sub(1),
                (false, false) => self.nans = self.nans.saturating_add(1),
                _ => {}
            }
            *unordered = !ordered;
            Ok(())
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Ranking {
        fn clone(&self) -> Ranking {
            Ranking {
                heap: self.heap.clone(),
                pending: self.pending.clone(),
                dirty: self.dirty.clone(),
                unordered: self.unordered.clone(),
                nans: self.nans,
                upkeep: self.upkeep,
                frontier: Vec::new(),
            }
        }

        fn clone_from(&mut self, source: &Ranking) {
            self.heap.clone_from(&source.heap);
            self.pending.clone_from(&source.pending);
            self.dirty.clone_from(&source.dirty);
            self.unordered.clone_from(&source.unordered);
            self.nans = source.nans;
            self.upkeep = source.upkeep;
            self.frontier.clear();
        }
    }

    // One listed row as CHUZR's heap orders it: its steepest-edge score δ²/w, its basic variable,
    // which wins a tie when smaller, and the row as CHUZR returns it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Entry {
        score: f64,
        var: index::Var,
        leaving: pivot::Leaving,
    }

    impl Entry {
        // Adding zero turns a score of −0 into +0, which `==` already holds equal to it, so the total
        // order below agrees with `>` and `==` on every score that is a number.
        pub(crate) fn new(leaving: pivot::Leaving, score: f64) -> Entry {
            Entry {
                score: score + 0.0,
                var: leaving.var,
                leaving,
            }
        }

        pub(crate) fn leaving(self) -> pivot::Leaving {
            self.leaving
        }

        // The larger score, ties to the smaller variable: the row `Choice::better` prefers.
        fn above(&self, other: &Entry) -> bool {
            match self.compare(other) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => self.var < other.var,
            }
        }

        // How the scores compare, in the total order `above` uses.
        fn compare(&self, other: &Entry) -> Ordering {
            self.score.total_cmp(&other.score)
        }

        // A score that is not a number has no place in the order.
        fn is_ordered(&self) -> bool {
            !self.score.is_nan()
        }

        fn position(&self) -> index::Position {
            self.leaving.position
        }
    }

    // A binary heap of entries, at most one per basis position, with the one `Entry::above` puts
    // first on top, and each position's place in it, so that a position's entry is keyed again or
    // taken out where it stands. Every operation returns its work: one unit, and one for each level
    // an entry moves.
    #[derive(Debug, PartialEq)]
    struct Heap {
        entries: Vec<Entry>,
        slots: index::Vec<index::Position, Option<u32>>,
    }

    impl Heap {
        fn new(rows: u32) -> Heap {
            let mut slots = index::Vec::new();
            slots.fill(rows, None);
            Heap {
                entries: Vec::new(),
                slots,
            }
        }

        fn append(&mut self) {
            self.slots.push(None);
        }

        fn get(&self, slot: usize) -> Option<&Entry> {
            self.entries.get(slot)
        }

        fn clear(&mut self) {
            for entry in &self.entries {
                if let Some(slot) = self.slots.get_mut(entry.position()) {
                    *slot = None;
                }
            }
            self.entries.clear();
        }

        // The entry of a position, in place of any it had.
        fn set(&mut self, entry: Entry) -> Result<u64, invariant::Error> {
            let missing = invariant::Error { at: "heap::set" };
            let position = entry.position();
            let slot = match *self.slots.get(position).ok_or(missing)? {
                Some(slot) => {
                    let slot = slot as usize;
                    *self.entries.get_mut(slot).ok_or(missing)? = entry;
                    slot
                }
                None => {
                    self.entries.push(entry);
                    let slot = self.entries.len().saturating_sub(1);
                    *self.slots.get_mut(position).ok_or(missing)? = Some(Heap::index(slot)?);
                    slot
                }
            };
            let (slot, up) = self.sift_up(slot)?;
            let down = if up == 0 { self.sift_down(slot)?.1 } else { 0 };
            Ok(up.saturating_add(down).saturating_add(1))
        }

        // Takes a position's entry out, if it has one.
        fn remove(&mut self, position: index::Position) -> Result<u64, invariant::Error> {
            let missing = invariant::Error { at: "heap::remove" };
            let Some(slot) = self.slots.get_mut(position).ok_or(missing)?.take() else {
                return Ok(0);
            };
            let slot = slot as usize;
            let last = self.entries.len().saturating_sub(1);
            if slot > last {
                return Err(missing);
            }
            self.entries.swap_remove(slot);
            if slot == last {
                return Ok(1);
            }
            let moved = self.entries.get(slot).ok_or(missing)?.position();
            *self.slots.get_mut(moved).ok_or(missing)? = Some(Heap::index(slot)?);
            let (slot, up) = self.sift_up(slot)?;
            let down = if up == 0 { self.sift_down(slot)?.1 } else { 0 };
            Ok(up.saturating_add(down).saturating_add(1))
        }

        // An entry put in place by the next `heapify`, in any order until then.
        fn stage(&mut self, entry: Entry) -> Result<(), invariant::Error> {
            let slot = Heap::index(self.entries.len())?;
            *self
                .slots
                .get_mut(entry.position())
                .ok_or(invariant::Error { at: "heap::stage" })? = Some(slot);
            self.entries.push(entry);
            Ok(())
        }

        fn heapify(&mut self) -> Result<u64, invariant::Error> {
            let mut steps: u64 = 0;
            for slot in (0..self.entries.len() / 2).rev() {
                let (_, down) = self.sift_down(slot)?;
                steps = steps.saturating_add(down).saturating_add(1);
            }
            Ok(steps)
        }

        fn index(slot: usize) -> Result<u32, invariant::Error> {
            u32::try_from(slot).map_err(|_| invariant::Error { at: "heap::index" })
        }

        fn sift_up(&mut self, mut slot: usize) -> Result<(usize, u64), invariant::Error> {
            let missing = invariant::Error {
                at: "heap::sift_up",
            };
            let moved = *self.entries.get(slot).ok_or(missing)?;
            let mut steps: u64 = 0;
            while slot > 0 {
                let parent = (slot - 1) / 2;
                let parent_entry = *self.entries.get(parent).ok_or(missing)?;
                if !moved.above(&parent_entry) {
                    break;
                }
                *self.entries.get_mut(slot).ok_or(missing)? = parent_entry;
                *self.slots.get_mut(parent_entry.position()).ok_or(missing)? =
                    Some(Heap::index(slot)?);
                slot = parent;
                steps = steps.saturating_add(1);
            }
            if steps > 0 {
                *self.entries.get_mut(slot).ok_or(missing)? = moved;
                *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(Heap::index(slot)?);
            }
            Ok((slot, steps))
        }

        fn sift_down(&mut self, mut slot: usize) -> Result<(usize, u64), invariant::Error> {
            let missing = invariant::Error {
                at: "heap::sift_down",
            };
            let len = self.entries.len();
            let moved = *self.entries.get(slot).ok_or(missing)?;
            let mut steps: u64 = 0;
            loop {
                let left = 2 * slot + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let left_entry = *self.entries.get(left).ok_or(missing)?;
                let (child, child_entry) = match self.entries.get(right) {
                    Some(&right_entry) if right_entry.above(&left_entry) => (right, right_entry),
                    _ => (left, left_entry),
                };
                if !child_entry.above(&moved) {
                    break;
                }
                *self.entries.get_mut(slot).ok_or(missing)? = child_entry;
                *self.slots.get_mut(child_entry.position()).ok_or(missing)? =
                    Some(Heap::index(slot)?);
                slot = child;
                steps = steps.saturating_add(1);
            }
            if steps > 0 {
                *self.entries.get_mut(slot).ok_or(missing)? = moved;
                *self.slots.get_mut(moved.position()).ok_or(missing)? = Some(Heap::index(slot)?);
            }
            Ok((slot, steps))
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Heap {
        fn clone(&self) -> Heap {
            Heap {
                entries: self.entries.clone(),
                slots: self.slots.clone(),
            }
        }

        fn clone_from(&mut self, source: &Heap) {
            self.entries.clone_from(&source.entries);
            self.slots.clone_from(&source.slots);
        }
    }

    // Whether the heap holds the current key of every listed row whose score is a number, or is to be
    // built again from the list at the next CHUZR.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Upkeep {
        Kept,
        Rebuild,
    }

    #[cfg(test)]
    mod tests {
        use std::cmp::Ordering;

        use crate::dual::pivot;
        use crate::dual::pricing::ranking;
        use crate::hash;
        use crate::index::{self, Key as _};

        fn entry(slot: u32, score: f64) -> ranking::Entry {
            let var = index::Var::from_slot(slot);
            ranking::Entry::new(
                pivot::Leaving {
                    position: index::Position::from_slot(slot),
                    var,
                    infeasibility: 1.0,
                },
                score,
            )
        }

        fn drained(mut heap: ranking::Heap) -> Vec<ranking::Entry> {
            let mut out = Vec::new();
            while let Some(&entry) = heap.get(0) {
                out.push(entry);
                assert!(heap.remove(entry.position()).unwrap() >= 1);
            }
            out
        }

        // Pushed one by one or staged and heapified, entries come off in the order `above` gives, which
        // is a sort by score descending and then by variable, with ties among equal scores, −0 and +∞
        // included.
        #[test]
        fn entries_come_off_in_the_order_above_gives() {
            let scores = [0.0, -0.0, 1.0, f64::INFINITY, 2.5, 1.0, 1e-300, 7.0];
            for seed in 0..20_u64 {
                let entries: Vec<ranking::Entry> = (0..60_u32)
                    .map(|slot| {
                        let draw = hash::SplitMix::mix(seed ^ u64::from(slot));
                        entry(
                            slot,
                            *scores.get((draw % scores.len() as u64) as usize).unwrap(),
                        )
                    })
                    .collect();

                let mut expected = entries.clone();
                expected.sort_by(|a, b| {
                    if a.above(b) {
                        Ordering::Less
                    } else if b.above(a) {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                });

                let mut pushed = ranking::Heap::new(60);
                let mut staged = ranking::Heap::new(60);
                for &entry in &entries {
                    assert!(pushed.set(entry).unwrap() >= 1);
                    staged.stage(entry).unwrap();
                }
                let _ = staged.heapify().unwrap();
                assert_eq!(drained(pushed), expected);
                assert_eq!(drained(staged), expected);
            }
        }

        // −0 is +0 to the order, as `==` holds them, so the variable decides between them.
        #[test]
        fn a_negative_zero_score_ties_with_zero() {
            let (low, high) = (entry(4, -0.0), entry(3, 0.0));
            assert_eq!(low.compare(&high), Ordering::Equal);
            assert!(high.above(&low));
            assert!(!low.above(&high));
        }

        // Keyed again or taken out where they stand, entries keep the order.
        #[test]
        fn entries_keyed_again_or_taken_out_keep_the_order() {
            let mut heap = ranking::Heap::new(30);
            for slot in 0..30_u32 {
                let _ = heap.set(entry(slot, f64::from(slot % 7))).unwrap();
            }
            for slot in 0..30_u32 {
                let draw = hash::SplitMix::mix(u64::from(slot));
                match draw % 3 {
                    0 => {
                        let _ = heap.remove(index::Position::from_slot(slot)).unwrap();
                    }
                    1 => {
                        let _ = heap.set(entry(slot, (draw % 11) as f64)).unwrap();
                    }
                    _ => {}
                }
            }
            let _ = heap.remove(index::Position::from_slot(3)).unwrap();
            let left = drained(heap);
            assert!(
                left.windows(2)
                    .all(|pair| !pair.get(1).unwrap().above(pair.first().unwrap()))
            );
            let mut slots: Vec<usize> = left.iter().map(|entry| entry.position().slot()).collect();
            slots.sort_unstable();
            slots.dedup();
            assert_eq!(slots.len(), left.len());
        }
    }
}
mod selection {
    //! CHUZR by scan or heap under one deterministic order and choose between them by measured work with exponential backoff, so the method chosen never changes the row picked.

    mod regime {
        //! CHUZR linear-scan vs. candidate-heap crossover controller.
        //!
        //! Uses [`crate::crossover::Crossover`] over exact comparison and heap work units without
        //! changing the row picked.

        use crate::crossover;
        use crate::engine::settings;

        const CHUZR_SPEC: crossover::Spec = crossover::Spec {
            probe_steps: 8,
            hold_steps: 128,
            max_hold_steps: 16_384,
            ewma_shift: 2,
            margin_num: 80,
            margin_den: 100,
        };

        /// CHUZR selection arm selected by [`crossover::Crossover`].
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub(super) enum ChuzrArm {
            LinearScan,
            CandidateHeap,
        }

        impl crossover::Arm for ChuzrArm {
            const ALL: &'static [Self] = &[ChuzrArm::LinearScan, ChuzrArm::CandidateHeap];

            fn slot(self) -> usize {
                match self {
                    ChuzrArm::LinearScan => 0,
                    ChuzrArm::CandidateHeap => 1,
                }
            }
        }

        /// Whether switching away from the heap requires rekeying on next heap use.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Transition {
            Kept,
            LeftHeap,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) struct Regime {
            chuzr: settings::Chuzr,
            crossover: crossover::Crossover<ChuzrArm>,
        }

        impl Regime {
            pub(super) fn new(chuzr: settings::Chuzr) -> Regime {
                let initial = match chuzr {
                    settings::Chuzr::Ranked => ChuzrArm::CandidateHeap,
                    settings::Chuzr::Gauged => ChuzrArm::LinearScan,
                };
                Regime {
                    chuzr,
                    crossover: crossover::Crossover::new(CHUZR_SPEC, initial),
                }
            }

            pub(super) fn is_ranked(&self) -> bool {
                match self.chuzr {
                    settings::Chuzr::Ranked => true,
                    settings::Chuzr::Gauged => self.crossover.active() == ChuzrArm::CandidateHeap,
                }
            }

            pub(super) fn observe(
                &mut self,
                executed: ChuzrArm,
                listed: u64,
                work: u64,
            ) -> Transition {
                if self.chuzr == settings::Chuzr::Ranked {
                    return Transition::Kept;
                }
                let was_heap = self.crossover.active() == ChuzrArm::CandidateHeap;
                let next = self
                    .crossover
                    .observe_arm(executed, crossover::Observation { work, steps: 1 });
                if next == ChuzrArm::CandidateHeap && !was_heap && listed <= 1024 {
                    self.crossover.defer_probe();
                    return Transition::Kept;
                }
                if was_heap && next == ChuzrArm::LinearScan {
                    Transition::LeftHeap
                } else {
                    Transition::Kept
                }
            }
        }
    }

    use std::cmp::Ordering;

    use crate::counter;
    use crate::dual::pivot;
    use crate::dual::pricing::{candidate, ranking, weight};
    use crate::engine::settings;
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::state::{domain, partition, primal};
    use crate::{index, invariant, state};

    #[derive(Clone, Debug, PartialEq)]
    struct Shortlist {
        entries: Vec<index::Position>,
        in_entries: index::Vec<index::Position, bool>,
        dirty: Vec<index::Position>,
        in_dirty: index::Vec<index::Position, bool>,
        floor: Option<f64>,
    }

    impl Shortlist {
        const LIMIT: usize = 64;
        const MAX_ENTRIES: usize = 256;
        const MIN_MAX_DIRTY: usize = 1024;
        const MIN_LISTED: u64 = 256;

        fn new(_rows: u32) -> Shortlist {
            Shortlist {
                entries: Vec::new(),
                in_entries: index::Vec::new(),
                dirty: Vec::new(),
                in_dirty: index::Vec::new(),
                floor: None,
            }
        }

        fn ensure_allocated(&mut self, rows: u32) {
            if self.in_entries.count() < rows {
                self.in_entries.fill(rows, false);
            }
            if self.in_dirty.count() < rows {
                self.in_dirty.fill(rows, false);
            }
        }

        fn clone_from(&mut self, source: &Shortlist) {
            self.entries.clone_from(&source.entries);
            self.in_entries.clone_from(&source.in_entries);
            self.dirty.clone_from(&source.dirty);
            self.in_dirty.clone_from(&source.in_dirty);
            self.floor = source.floor;
        }

        fn append(&mut self) {
            if self.in_entries.count() > 0 {
                self.in_entries.push(false);
            }
            if self.in_dirty.count() > 0 {
                self.in_dirty.push(false);
            }
            self.clear();
        }

        fn clear(&mut self) {
            for pos in self.entries.drain(..) {
                if let Some(flag) = self.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            for pos in self.dirty.drain(..) {
                if let Some(flag) = self.in_dirty.get_mut(pos) {
                    *flag = false;
                }
            }
            self.floor = None;
        }

        fn is_active(&self, listed: u64) -> bool {
            let max_dirty = Shortlist::MIN_MAX_DIRTY.max((listed as usize) / 2);
            self.floor.is_some()
                && self.entries.len() <= Shortlist::MAX_ENTRIES
                && self.dirty.len() <= max_dirty
        }

        #[inline]
        fn mark(&mut self, position: index::Position) {
            if self.floor.is_none() {
                return;
            }
            if let Some(flag) = self.in_dirty.get_mut(position)
                && !*flag
            {
                *flag = true;
                self.dirty.push(position);
            }
        }

        fn touch(&mut self, moved: &[&scattered::Scattered<index::Position>]) {
            if self.floor.is_none() {
                return;
            }
            for &vector in moved {
                for &position in vector.keys_slice() {
                    self.mark(position);
                }
            }
        }
    }

    // CHUZR's choice among the rows that may be primal infeasible, the work it has done since the
    // count was last taken and what it measured about itself. The regime says whether the rows are
    // ranked in a heap; the tolerance of the last choice tells when every row is to be keyed again.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Selection {
        candidates: candidate::Candidates,
        shortlist: Shortlist,
        examined: u64,
        tally: Tally,
        regime: regime::Regime,
        allowance: Option<domain::Allowance>,
    }

    impl Selection {
        pub(crate) fn new(rows: u32, chuzr: settings::Chuzr) -> Selection {
            Selection {
                candidates: candidate::Candidates::new(rows),
                shortlist: Shortlist::new(rows),
                examined: 0,
                tally: Tally::default(),
                regime: regime::Regime::new(chuzr),
                allowance: None,
            }
        }

        pub(crate) fn examined_total(&self) -> u64 {
            self.examined
        }

        pub(crate) fn append(&mut self) {
            self.candidates.append();
            self.shortlist.append();
        }

        // x_B moved outside a pivot.
        pub(crate) fn invalidate(&mut self) {
            self.candidates.invalidate();
            self.shortlist.clear();
        }

        // Every weight was written.
        pub(crate) fn rekey(&mut self) {
            self.candidates.rekey();
            self.shortlist.clear();
        }

        // The weight of `position` was written.
        pub(crate) fn mark(&mut self, position: index::Position) -> Result<(), invariant::Error> {
            self.shortlist.mark(position);
            self.candidates.mark(position)
        }

        // After a pivot, x_B moved where α_q and the flips' column have entries.
        pub(crate) fn touch(
            &mut self,
            moved: &[&scattered::Scattered<index::Position>],
        ) -> Result<(), invariant::Error> {
            self.shortlist.touch(moved);
            let _ = self.candidates.touch(moved)?;
            Ok(())
        }

        // Between solves x_B moved where the moved columns' solve has entries, which `touch` lists;
        // a basic whose box changed may be infeasible without having moved.
        pub(crate) fn touch_moved(&mut self, state: &state::State) -> Result<(), invariant::Error> {
            if state.moved().tracking() != primal::Tracking::Tracked {
                return Ok(());
            }

            for var in state.moved().basics() {
                if let partition::Status::Basic(position) = state.partition().status(var)? {
                    self.shortlist.mark(position);
                    let _ = self.candidates.touch_position(position)?;
                }
            }
            Ok(())
        }

        pub(crate) fn take_examined(&mut self) -> u64 {
            std::mem::take(&mut self.examined)
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
            self.tally.drain_into(diagnostics);
        }

        pub(crate) fn clear_shortlist(&mut self) {
            self.shortlist.clear();
        }

        // The listed row with the largest δ²/w, ties to the smaller basic variable. A
        // non-finite violation makes the choice depend on the order rows are looked at, so the list
        // then defers to a scan in position order. The heap gives the same row while every listed
        // score is a number, and the list in its order decides otherwise.
        pub(crate) fn choose(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(index::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, invariant::Error> {
            if self.allowance != Some(allowance) {
                self.allowance = Some(allowance);
                self.candidates.rekey();
                self.shortlist.clear();
            }
            if self.candidates.prepare() {
                self.shortlist.clear();
            }
            let listed = self.candidates.listed();
            self.tally.listed(listed);

            let before = self.examined;
            let ranked = self.regime.is_ranked();
            let chosen = if ranked {
                self.shortlist.clear();
                self.ranked(state, weights, allowance, &excluded)?
            } else {
                self.listed(state, weights, allowance, &excluded)?
            };
            let work = self.examined.saturating_sub(before);
            let executed = if ranked && !self.candidates.is_unordered() {
                regime::ChuzrArm::CandidateHeap
            } else {
                regime::ChuzrArm::LinearScan
            };
            if self.regime.observe(executed, listed, work) == regime::Transition::LeftHeap {
                self.candidates.rekey();
            }

            #[cfg(debug_assertions)]
            if (self.candidates.rows() <= 2048 || self.tally.listed.total().is_multiple_of(64))
                && chosen
                    != self
                        .best_choice(state, weights, allowance, &excluded)?
                        .map(Choice::leaving)
            {
                return Err(invariant::Error {
                    at: "pricing::choose list",
                });
            }
            Ok(chosen)
        }

        fn listed_from_shortlist(
            &mut self,
            rows: &Rows<'_>,
            excluded: &impl Fn(index::Position) -> bool,
        ) -> Result<Option<Choice>, invariant::Error> {
            let Some(floor) = self.shortlist.floor else {
                return Ok(None);
            };
            let mut entries = std::mem::take(&mut self.shortlist.entries);
            let mut dirty = std::mem::take(&mut self.shortlist.dirty);
            let mut best: Option<Choice> = None;
            let mut kept = Vec::with_capacity(entries.len().min(Shortlist::MAX_ENTRIES));
            let mut checked = 0_u64;
            let mut failed = false;

            for &pos in &entries {
                if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            for &pos in &dirty {
                if let Some(flag) = self.shortlist.in_dirty.get_mut(pos) {
                    *flag = false;
                }
            }

            for &position in &entries {
                checked = checked.saturating_add(1);
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility.is_nan() {
                    failed = true;
                    break;
                }
                if infeasibility == 0.0 {
                    continue;
                }
                let weight = rows.weight(position)?;
                let score = Choice::score(infeasibility, weight);
                if score > floor {
                    if let Some(flag) = self.shortlist.in_entries.get_mut(position)
                        && !*flag
                    {
                        *flag = true;
                        kept.push(position);
                    }
                    if !excluded(position) {
                        best = Choice::better(best, position, var, (infeasibility, weight));
                    }
                }
            }

            if !failed {
                for &position in &dirty {
                    checked = checked.saturating_add(1);
                    let (var, infeasibility) = rows.row_infeasibility(position)?;
                    if infeasibility.is_nan() {
                        failed = true;
                        break;
                    }
                    if infeasibility == 0.0 {
                        continue;
                    }
                    let weight = rows.weight(position)?;
                    let score = Choice::score(infeasibility, weight);
                    if score > floor {
                        let mut fresh = true;
                        if let Some(flag) = self.shortlist.in_entries.get_mut(position) {
                            fresh = !*flag;
                            if fresh {
                                *flag = true;
                                kept.push(position);
                            }
                        }
                        if fresh && !excluded(position) {
                            best = Choice::better(best, position, var, (infeasibility, weight));
                        }
                    }
                }
            }

            entries.clear();
            dirty.clear();
            self.examined = self.examined.saturating_add(checked);

            if failed || kept.len() > Shortlist::MAX_ENTRIES {
                for pos in kept {
                    if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                        *flag = false;
                    }
                }
                self.shortlist.floor = None;
                return Ok(None);
            }

            self.shortlist.entries = kept;
            match best {
                Some(top) if top.score > floor => Ok(Some(top)),
                _ => {
                    self.shortlist.clear();
                    Ok(None)
                }
            }
        }

        // Every listed row looked at in list order, the feasible ones dropped.
        fn listed(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(index::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, invariant::Error> {
            let rows = Rows::new(state, weights, allowance, "pricing::listed");
            let examined = self.candidates.listed();
            if self.shortlist.is_active(examined)
                && let Some(top) = self.listed_from_shortlist(&rows, &excluded)?
            {
                self.tally.chose(top.tie());
                return Ok(Some(top.leaving()));
            }

            self.shortlist.clear();
            let mut best: Option<Choice> = None;
            let mut best_threshold = 0.0_f64;
            let mut ordered = Order::Free;
            let collect_shortlist = examined >= Shortlist::MIN_LISTED;
            let mut top_k: Vec<(f64, index::Position)> = if collect_shortlist {
                Vec::with_capacity(Shortlist::LIMIT + 1)
            } else {
                Vec::new()
            };
            let mut kth_floor = 0.0_f64;
            let mut dropped_floor = 0.0_f64;

            self.candidates.retain(|position| {
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility == 0.0 {
                    return Ok(false);
                }
                if excluded(position) {
                    return Ok(true);
                }
                if infeasibility.is_nan() {
                    ordered = Order::Positions;
                }
                let weight = rows.weight(position)?;
                let sq = infeasibility * infeasibility;

                if collect_shortlist {
                    let skip_bound = if top_k.len() == Shortlist::LIMIT
                        && kth_floor.is_finite()
                        && kth_floor >= 1.0e-290
                    {
                        0.5 * kth_floor
                    } else {
                        0.0
                    };
                    if skip_bound > 0.0 && sq < skip_bound * weight {
                        dropped_floor = dropped_floor.max(0.55 * kth_floor);
                    } else {
                        let score = Choice::score(infeasibility, weight);
                        if score.is_finite() {
                            if top_k.len() < Shortlist::LIMIT {
                                let at = top_k.partition_point(|&(s, _)| {
                                    s.total_cmp(&score) == Ordering::Greater
                                });
                                top_k.insert(at, (score, position));
                                if top_k.len() == Shortlist::LIMIT {
                                    kth_floor = top_k.last().map_or(0.0, |&(s, _)| s);
                                }
                            } else if score > kth_floor {
                                let evicted = top_k.pop().map_or(0.0, |v| v.0);
                                dropped_floor = dropped_floor.max(evicted);
                                let at = top_k.partition_point(|&(s, _)| {
                                    s.total_cmp(&score) == Ordering::Greater
                                });
                                top_k.insert(at, (score, position));
                                kth_floor = top_k.last().map_or(0.0, |&(s, _)| s);
                            } else {
                                dropped_floor = dropped_floor.max(score);
                            }
                        } else {
                            dropped_floor = f64::INFINITY;
                        }
                        best = Choice::better(best, position, var, (infeasibility, weight));
                        if let Some(top) = best {
                            best_threshold = if top.score.is_finite() && top.score >= 1.0e-290 {
                                top.score * (1.0 - 1e-12)
                            } else {
                                0.0
                            };
                        }
                    }
                    return Ok(true);
                }

                // Guard the threshold check against subnormal scores or products where `1 - 1e-12`
                // or `best_threshold * weight` can round back onto or above a tying candidate.
                let bound = best_threshold * weight;
                let below = best.is_some() && bound >= f64::MIN_POSITIVE && sq < bound;
                if !below {
                    best = Choice::better(best, position, var, (infeasibility, weight));
                    if let Some(top) = best {
                        best_threshold = if top.score.is_finite() && top.score >= 1.0e-290 {
                            top.score * (1.0 - 1e-12)
                        } else {
                            0.0
                        };
                    }
                }
                Ok(true)
            })?;
            self.examined = self.examined.saturating_add(examined);

            Ok(match ordered {
                Order::Free => {
                    if collect_shortlist && dropped_floor.is_finite() && !top_k.is_empty() {
                        self.shortlist.ensure_allocated(self.candidates.rows());
                        for (score, pos) in top_k {
                            if score > dropped_floor
                                && let Some(flag) = self.shortlist.in_entries.get_mut(pos)
                                && !*flag
                            {
                                *flag = true;
                                self.shortlist.entries.push(pos);
                            }
                        }
                        if !self.shortlist.entries.is_empty() {
                            self.shortlist.floor = Some(dropped_floor);
                        }
                    }
                    self.tally
                        .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
                    best.map(Choice::leaving)
                }
                Order::Positions => {
                    self.shortlist.clear();
                    self.scan(state, weights, allowance, &excluded)?
                }
            })
        }

        // The rows whose δ or weight changed keyed again, then the heap's top.
        fn ranked(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(index::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, invariant::Error> {
            let rows = Rows::new(state, weights, allowance, "pricing::ranked");
            let (work, _built) = self.candidates.rank(|position| {
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility == 0.0 {
                    return Ok(None);
                }
                let weight = rows.weight(position)?;
                let score = Choice::score(infeasibility, weight);
                let leaving = pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                };
                Ok(Some(ranking::Entry::new(leaving, score)))
            })?;
            self.examined = self.examined.saturating_add(work);
            if self.candidates.is_unordered() {
                self.candidates.rekey();
                return self.listed(state, weights, allowance, excluded);
            }

            let (top, chosen) = self.candidates.top(excluded);
            self.examined = self.examined.saturating_add(chosen);
            self.tally
                .chose(top.map_or(pivot::Tie::Alone, |(_, tie)| tie));
            Ok(top.map(|(entry, _)| entry.leaving()))
        }

        fn scan(
            &mut self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(index::Position) -> bool,
        ) -> Result<Option<pivot::Leaving>, invariant::Error> {
            self.examined = self.examined.saturating_add(u64::from(weights.count()));

            let best = self.best_choice(state, weights, allowance, excluded)?;
            self.tally
                .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
            Ok(best.map(Choice::leaving))
        }

        fn best_choice(
            &self,
            state: &state::State,
            weights: &weight::Weights,
            allowance: domain::Allowance,
            excluded: impl Fn(index::Position) -> bool,
        ) -> Result<Option<Choice>, invariant::Error> {
            let mut best: Option<Choice> = None;
            let rows = Rows::new(state, weights, allowance, "pricing::best_choice");

            for ((position, var), &weight) in state.partition().positions().zip(weights.values()) {
                if excluded(position) {
                    continue;
                }

                let infeasibility = rows.var_infeasibility(var)?;
                if infeasibility != 0.0 {
                    best = Choice::better(best, position, var, (infeasibility, weight));
                }
            }
            Ok(best)
        }
    }

    #[derive(Clone, Copy)]
    struct Rows<'a> {
        basics: &'a [index::Var],
        primal: &'a [f64],
        scaled: &'a [domain::Scaled],
        strict: &'a [f64],
        weights: &'a [f64],
        allowance: domain::Allowance,
        missing: invariant::Error,
    }

    impl<'a> Rows<'a> {
        fn new(
            state: &'a state::State,
            weights: &'a weight::Weights,
            allowance: domain::Allowance,
            at: &'static str,
        ) -> Rows<'a> {
            Rows {
                basics: state.partition().basic_slice(),
                primal: state.primal().values(),
                scaled: state.domain().scaled_slice(),
                strict: state.domain().strict_slice(),
                weights: weights.values(),
                allowance,
                missing: invariant::Error { at },
            }
        }

        #[inline]
        fn row_infeasibility(
            &self,
            position: index::Position,
        ) -> Result<(index::Var, f64), invariant::Error> {
            let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
            let infeasibility = self.var_infeasibility(var)?;
            Ok((var, infeasibility))
        }

        #[inline]
        fn var_infeasibility(&self, var: index::Var) -> Result<f64, invariant::Error> {
            let slot = var.slot();
            let value = *self.primal.get(slot).ok_or(self.missing)?;
            let bounds = *self.scaled.get(slot).ok_or(self.missing)?;
            let tolerance = match self.allowance {
                domain::Allowance::Loose(tolerance) => tolerance,
                domain::Allowance::Strict(tolerance) => {
                    tolerance * *self.strict.get(slot).ok_or(self.missing)?
                }
            };
            Ok(domain::Domain::violation_with(bounds, value, tolerance))
        }

        #[inline]
        fn weight(&self, position: index::Position) -> Result<f64, invariant::Error> {
            self.weights
                .get(position.slot())
                .copied()
                .ok_or(self.missing)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Selection {
        fn clone(&self) -> Selection {
            Selection {
                candidates: self.candidates.clone(),
                shortlist: self.shortlist.clone(),
                examined: self.examined,
                tally: self.tally,
                regime: self.regime,
                allowance: self.allowance,
            }
        }

        fn clone_from(&mut self, source: &Selection) {
            self.candidates.clone_from(&source.candidates);
            self.shortlist.clone_from(&source.shortlist);
            self.examined = source.examined;
            self.tally = source.tally;
            self.regime = source.regime;
            self.allowance = source.allowance;
        }
    }

    // The best leaving row so far, its steepest-edge score δ²/w, and whether another row met that
    // score, so that the second key decided between them.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Choice {
        score: f64,
        leaving: pivot::Leaving,
        tie: pivot::Tie,
    }

    impl Choice {
        // The larger score, ties to the smaller basic variable.
        pub(crate) fn better(
            current: Option<Choice>,
            position: index::Position,
            var: index::Var,
            (infeasibility, weight): (f64, f64),
        ) -> Option<Choice> {
            let score = Choice::score(infeasibility, weight);
            let replaces = match &current {
                None => true,
                Some(top) => score > top.score || (score == top.score && var < top.leaving.var),
            };
            let tie = match &current {
                Some(top) if score == top.score => pivot::Tie::Tied,
                _ => pivot::Tie::Alone,
            };
            if !replaces {
                return current.map(|top| Choice {
                    tie: top.tie.or(tie),
                    ..top
                });
            }

            Some(Choice {
                score,
                leaving: pivot::Leaving {
                    position,
                    var,
                    infeasibility,
                },
                tie,
            })
        }

        // The steepest-edge score δ²/w a row is chosen by.
        pub(crate) fn score(infeasibility: f64, weight: f64) -> f64 {
            infeasibility * infeasibility / weight
        }

        pub(crate) fn tie(&self) -> pivot::Tie {
            self.tie
        }

        pub(crate) fn leaving(self) -> pivot::Leaving {
            self.leaving
        }
    }

    // How CHUZR's choice was ordered: whatever order rows are looked at in, or only a scan in
    // position order gives it, as when a violation is not a number.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Order {
        Free,
        Positions,
    }

    // What CHUZR measured about itself since it was last taken: the ties it broke and the list
    // lengths it scanned. Only the counted scans add to it, never a debug check's.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Tally {
        ties: u64,
        listed: counter::Histogram,
    }

    impl Tally {
        // The infeasibility list's length at one CHUZR.
        fn listed(&mut self, listed: u64) {
            self.listed.record(listed as f64);
        }

        // How one CHUZR decision was made: counted once per decision, by whichever scan made it.
        fn chose(&mut self, tie: pivot::Tie) {
            self.ties = self.ties.saturating_add(tie.count());
        }

        fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
            let tally = std::mem::take(self);
            diagnostics.chuzr_ties = diagnostics.chuzr_ties.saturating_add(tally.ties);
            diagnostics.infeasible.absorb(&tally.listed);
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::pivot;
        use crate::dual::pricing::selection;
        use crate::index::{self, Key as _};

        fn chosen(candidates: &[(u32, f64)]) -> selection::Choice {
            candidates
                .iter()
                .fold(None, |best, &(slot, infeasibility)| {
                    selection::Choice::better(
                        best,
                        index::Position::from_slot(slot),
                        index::Var::from_slot(slot),
                        (infeasibility, 1.0),
                    )
                })
                .unwrap()
        }

        // The tie says whether the second key decided: an equal score met the winner, whichever of
        // the two won; a strictly larger score that took over afterwards clears it.
        #[test]
        fn a_choice_knows_whether_the_second_key_decided_it() {
            assert_eq!(chosen(&[(3, 1.0), (1, 2.0)]).tie(), pivot::Tie::Alone);
            assert_eq!(chosen(&[(3, 2.0), (1, 2.0)]).tie(), pivot::Tie::Tied);
            assert_eq!(chosen(&[(1, 2.0), (3, 2.0)]).tie(), pivot::Tie::Tied);
            assert_eq!(
                chosen(&[(1, 2.0), (3, 2.0), (4, 3.0)]).tie(),
                pivot::Tie::Alone
            );
            assert_eq!(
                chosen(&[(1, 2.0), (3, 2.0), (4, 1.0)]).tie(),
                pivot::Tie::Tied
            );
            assert_eq!(
                chosen(&[(3, 2.0), (1, 2.0)]).leaving().var,
                index::Var::from_slot(1)
            );
        }

        #[test]
        fn subnormal_score_never_skips_tying_smaller_var() {
            let weight = crate::tolerance::WEIGHT_CEILING;
            // Choose tiny infeasibility (~2^-18) so score = sq / weight < 2^-1034 (subnormal f64).
            let infeas = f64::from_bits(0x3ED0_0000_0000_0001);
            let sq = infeas * infeas;
            let top = selection::Choice::better(
                None,
                index::Position::from_slot(1),
                index::Var::from_slot(10),
                (infeas, weight),
            )
            .unwrap();
            let top_score = selection::Choice::score(infeas, weight);
            assert!(top_score < 2.0_f64.powi(-1034));
            assert_eq!(top_score * (1.0 - 1e-12), top_score);

            // A smaller canonical var with identical (infeas, weight) must never be skipped by
            // the listed threshold filter.
            let best_threshold = if top_score.is_finite() && top_score >= 1.0e-290 {
                top_score * (1.0 - 1e-12)
            } else {
                0.0
            };
            let bound = best_threshold * weight;
            let below = bound >= f64::MIN_POSITIVE && sq < bound;
            assert!(!below);
            let next = selection::Choice::better(
                Some(top),
                index::Position::from_slot(0),
                index::Var::from_slot(2),
                (infeas, weight),
            )
            .unwrap();
            assert_eq!(next.leaving().var, index::Var::from_slot(2));
        }
        #[test]
        fn chuzr_crossover_defers_small_lists_and_switches_on_measured_work() {
            let mut gauged = selection::regime::Regime::new(crate::engine::settings::Chuzr::Gauged);
            assert!(!gauged.is_ranked());

            // Small `listed <= 1024` defers probing `CandidateHeap` even past hold expiry.
            for _ in 0..140 {
                assert_eq!(
                    gauged.observe(selection::regime::ChuzrArm::LinearScan, 512, 512),
                    selection::regime::Transition::Kept
                );
                assert!(!gauged.is_ranked());
            }

            // Large `listed > 1024` with expensive scan lets `Probe(CandidateHeap)` run and win.
            for _ in 0..270 {
                let arm = if gauged.is_ranked() {
                    selection::regime::ChuzrArm::CandidateHeap
                } else {
                    selection::regime::ChuzrArm::LinearScan
                };
                let work = if gauged.is_ranked() { 100 } else { 4_000 };
                let _ = gauged.observe(arm, 4_000, work);
            }
            assert!(gauged.is_ranked());

            // When scan work beats heap work cleanly on later probes, transitioning back signals
            // `Transition::LeftHeap`.
            let mut left_heap = false;
            for _ in 0..300 {
                let arm = if gauged.is_ranked() {
                    selection::regime::ChuzrArm::CandidateHeap
                } else {
                    selection::regime::ChuzrArm::LinearScan
                };
                let work = if gauged.is_ranked() { 5_000 } else { 50 };
                if gauged.observe(arm, 4_000, work) == selection::regime::Transition::LeftHeap {
                    left_heap = true;
                    break;
                }
            }
            assert!(left_heap);

            // `Chuzr::Ranked` stays unconditionally ranked.
            let mut ranked = selection::regime::Regime::new(crate::engine::settings::Chuzr::Ranked);
            assert!(ranked.is_ranked());
            assert_eq!(
                ranked.observe(selection::regime::ChuzrArm::CandidateHeap, 10, 10_000),
                selection::regime::Transition::Kept
            );
            assert!(ranked.is_ranked());
        }
    }
}
pub(crate) mod weight {
    //! Dual steepest-edge weights and updates and dual Devex updates.
    //!
    //! Refreshes the leaving row's steepest-edge weight to ‖ρ_r‖² between BTRAN and PRICE (leaving Devex reference weights alone) and signals a CHUZR repick when carried weight was below `0.25 · ‖ρ_r‖²`; provenance so reference weights never pass as exact; divides before squaring in both updates (`w_i + κ_i(κ_i w_r − 2τ_i)`, `(w_r/α_rq)/α_rq`, and `κ_i(κ_i w_r)` under Devex) to avoid spurious overflow/underflow and cancellation; writes every weight through the one finite clamp so non-finite values reset to 1 instead of reaching the floor; load-time recompute only within REWEIGH_FACTOR_NNZ_BUDGET, charged to the next solve.
    //!
    //! # References
    //!
    //! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
    //! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
    //! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

    mod tally {
        //! Clamp every pricing weight to one finite range (resetting non-finite weights to 1) and tally weight accuracy and Devex events for diagnostics, because no numerical update may poison row selection and every weight event must remain observable.

        use crate::counter;
        use crate::dual::pricing;
        use crate::tolerance;

        // The one range every weight write writes its weights in, from the floor to 2^1000. A finite
        // value outside it is moved to its nearer end; a non-finite one becomes 1, the slack basis's
        // weight, which leaves its row neither the most attractive nor hidden. A NaN must not reach the
        // floor, as a bare max would take it there and make its row the most attractive of all.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub(super) struct Clamp {
            floor: f64,
        }

        impl Clamp {
            pub(super) fn new(floor: f64) -> Clamp {
                let floor = if floor.is_finite() && floor > 0.0 {
                    floor.min(tolerance::WEIGHT_CEILING)
                } else {
                    tolerance::DSE_WEIGHT_FLOOR
                };

                Clamp { floor }
            }

            pub(super) fn floor(self) -> f64 {
                self.floor
            }

            pub(super) fn weight(self, value: f64, tally: &mut Tally) -> f64 {
                if !value.is_finite() {
                    tally.reset_non_finite();
                    return 1.0_f64.max(self.floor).min(tolerance::WEIGHT_CEILING);
                }
                if value < self.floor {
                    tally.clamped();
                    return self.floor;
                }
                if value > tolerance::WEIGHT_CEILING {
                    tally.clamped();
                    return tolerance::WEIGHT_CEILING;
                }
                value
            }
        }

        // What the weights measured about themselves since they were last taken: the values the update
        // computed and where they hit the floor, the leaving row's weight error and its direction, what
        // the clamp did, and what the Devex weights read, how often they were used, restarted and
        // switched to and from.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(super) struct Tally {
            updated: u64,
            floor_binds: u64,
            nan: u64,
            infinite: u64,
            above_ceiling: u64,
            refresh: u64,
            clamped: u64,
            non_finite_reset: u64,
            leaving_low: u64,
            leaving_high: u64,
            devex: u64,
            devex_pivots: u64,
            framework_starts: u64,
            devex_switches: u64,
            dse_switches: u64,
            recalls: u64,
            leaving_error: counter::Histogram,
        }

        impl Tally {
            // One weight the update computed, before the floor or any bound.
            pub(super) fn updated(&mut self, weight: f64, floor: f64) {
                self.updated = self.updated.saturating_add(1);
                if weight.is_nan() {
                    self.nan = self.nan.saturating_add(1);
                } else if weight.is_infinite() {
                    self.infinite = self.infinite.saturating_add(1);
                } else if weight < floor {
                    self.floor_binds = self.floor_binds.saturating_add(1);
                } else if weight > tolerance::WEIGHT_CEILING {
                    self.above_ceiling = self.above_ceiling.saturating_add(1);
                }
            }

            // The carried weight against the exact one, from a sum over `entries` entries.
            pub(super) fn refreshed(
                &mut self,
                carried: f64,
                exact: f64,
                entries: usize,
                estimate: Estimate,
            ) {
                self.refresh = self
                    .refresh
                    .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
                self.leaving_error.record((carried - exact).abs() / exact);
                match estimate {
                    Estimate::Low => self.leaving_low = self.leaving_low.saturating_add(1),
                    Estimate::Close => {}
                    Estimate::High => self.leaving_high = self.leaving_high.saturating_add(1),
                }
            }

            // Entries of the priced row a framework check read.
            pub(super) fn referenced(&mut self, entries: u64) {
                self.devex = self.devex.saturating_add(entries);
            }

            // A framework started afresh, writing `entries` weights and members.
            pub(super) fn restarted(&mut self, entries: u64) {
                self.devex = self.devex.saturating_add(entries);
                self.framework_starts = self.framework_starts.saturating_add(1);
            }

            pub(super) fn devex_pivot(&mut self) {
                self.devex_pivots = self.devex_pivots.saturating_add(1);
            }

            pub(super) fn switched(&mut self, mode: pricing::Mode) {
                match mode {
                    pricing::Mode::Devex => {
                        self.devex_switches = self.devex_switches.saturating_add(1)
                    }
                    pricing::Mode::Dse => self.dse_switches = self.dse_switches.saturating_add(1),
                }
            }

            pub(super) fn recalled(&mut self) {
                self.recalls = self.recalls.saturating_add(1);
            }

            pub(super) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
                let tally = std::mem::take(self);
                let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
                add(&mut diagnostics.dse_update, tally.updated);
                add(&mut diagnostics.floor_binds, tally.floor_binds);
                add(&mut diagnostics.nan_weights, tally.nan);
                add(&mut diagnostics.infinite_weights, tally.infinite);
                add(&mut diagnostics.above_ceiling, tally.above_ceiling);
                add(&mut diagnostics.refresh, tally.refresh);
                add(&mut diagnostics.clamped, tally.clamped);
                add(&mut diagnostics.non_finite_reset, tally.non_finite_reset);
                add(&mut diagnostics.leaving_low, tally.leaving_low);
                add(&mut diagnostics.leaving_high, tally.leaving_high);
                add(&mut diagnostics.devex, tally.devex);
                add(&mut diagnostics.devex_pivots, tally.devex_pivots);
                add(&mut diagnostics.framework_starts, tally.framework_starts);
                add(&mut diagnostics.devex_switches, tally.devex_switches);
                add(&mut diagnostics.dse_switches, tally.dse_switches);
                add(&mut diagnostics.devex_recalls, tally.recalls);
                diagnostics.leaving_error.absorb(&tally.leaving_error);
            }

            // A finite weight the clamp moved to the floor or the ceiling.
            fn clamped(&mut self) {
                self.clamped = self.clamped.saturating_add(1);
            }

            // A non-finite weight the clamp wrote as 1.
            fn reset_non_finite(&mut self) {
                self.non_finite_reset = self.non_finite_reset.saturating_add(1);
            }
        }

        // How a leaving row's carried weight compared with the exact ‖ρ_r‖² its BTRAN gave.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Estimate {
            // At most `weight_low` (by default half) times the exact weight: the row looked better than
            // it is.
            Low,
            Close,
            // At least `weight_high` (by default seventeen) times the exact weight: the row was hidden.
            High,
        }

        impl Estimate {
            pub(super) fn of(carried: f64, exact: f64, tolerances: tolerance::Pricing) -> Estimate {
                if carried <= tolerances.weight_low * exact {
                    Estimate::Low
                } else if carried >= tolerances.weight_high * exact {
                    Estimate::High
                } else {
                    Estimate::Close
                }
            }
        }
    }

    use std::ops::Range;

    use crate::counter;
    use crate::dual::pricing::{self, devex};
    use crate::dual::{inverse, iteration, workspace};
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::state::partition;
    use crate::{basis, index, invariant, tolerance};

    // Dual steepest-edge weights per basis position, which depend on B alone, so bound changes
    // leave them exact; whether pivots update them as steepest-edge or Devex weights and the
    // framework the latter are measured in, where they came from, and whether a recall has left
    // them due to be weighed afresh. Every Devex pivot makes them reference weights. They only steer
    // CHUZR: no bound or certificate reads them, and `edge_weight` shows them only while they are
    // exact.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Weights {
        values: index::Vec<index::Position, f64>,
        devex: devex::Devex,
        provenance: Provenance,
        pending: Pending,
        keys: Keys,
        tally: tally::Tally,
    }

    impl Weights {
        pub(crate) fn new((rows, structurals): (u32, u32), mode: pricing::Mode) -> Weights {
            let mut values = index::Vec::new();
            values.fill(rows, 1.0);

            Weights {
                values,
                devex: devex::Devex::new(mode, structurals),
                provenance: Provenance::Exact,
                pending: Pending::Nothing,
                keys: Keys::Outdated,
                tally: tally::Tally::default(),
            }
        }

        pub(crate) fn values(&self) -> &[f64] {
            self.values.values()
        }

        pub(crate) fn get(&self, position: index::Position) -> Result<f64, invariant::Error> {
            self.values
                .get(position)
                .copied()
                .ok_or(invariant::Error { at: "weights::get" })
        }

        pub(crate) fn count(&self) -> u32 {
            self.values.count()
        }

        pub(crate) fn provenance(&self) -> Provenance {
            self.provenance
        }

        pub(crate) fn pending(&self) -> Pending {
            self.pending
        }

        pub(crate) fn mode(&self) -> pricing::Mode {
            self.devex.mode()
        }

        pub(crate) fn mark_unweighed(&mut self) {
            self.provenance = Provenance::Unweighed;
            self.devex.adopt(Provenance::Unweighed, self.count());
        }

        // Whether every weight was written since the last call.
        pub(crate) fn take_rewritten(&mut self) -> bool {
            std::mem::take(&mut self.keys) == Keys::Outdated
        }

        pub(crate) fn switch(&mut self, mode: pricing::Mode) {
            self.tally.switched(mode);
            self.devex.switch(mode, self.provenance, self.count());
        }

        // Steepest edge recalled from Devex weights, which the next pivot weighs afresh.
        pub(crate) fn recall(&mut self) {
            self.tally.recalled();
            self.switch(pricing::Mode::Dse);
            self.pending = Pending::Reweigh;
        }

        pub(crate) fn mark_exact(&mut self) {
            self.provenance = Provenance::Exact;
            self.devex.adopt(Provenance::Exact, self.count());
        }

        // Schedules exact steepest-edge reweighing when weights are already in DSE mode with
        // non-exact provenance, without recording another mode switch.
        pub(crate) fn schedule_reweigh(&mut self) {
            self.pending = Pending::Reweigh;
        }

        // Under Devex weights, the leaving row's weight against its framework; a new framework
        // starts every weight at 1. Returns the reset work if a framework restart occurred.
        pub(crate) fn check(
            &mut self,
            position: index::Position,
            partition: &partition::Partition,
            row: &scattered::Scattered<index::Var>,
            factor: f64,
        ) -> Result<u64, invariant::Error> {
            if self.mode() != pricing::Mode::Devex {
                return Ok(0);
            }
            let leaving = (self.get(position)?, partition.basic_at(position)?);
            let check = self
                .devex
                .check(leaving, partition, row, (factor, self.count()))?;
            self.tally.referenced(check.read());
            if let devex::Check::Restarted { written, .. } = check {
                self.values.values_mut().fill(1.0);
                self.provenance = Provenance::Reference;
                self.keys = Keys::Outdated;
                let reset_work = written.saturating_add(u64::from(self.count()));
                self.tally.restarted(reset_work);
                return Ok(reset_work);
            }
            Ok(0)
        }

        // The weight of a position, while the weights estimate the steepest-edge norms.
        pub(crate) fn edge_weight(&self, slot: usize) -> Option<f64> {
            match self.provenance {
                Provenance::Exact => self.values().get(slot).copied(),
                Provenance::Unweighed | Provenance::Reference => None,
            }
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
            self.tally.drain_into(diagnostics);
        }

        // The leaving row's carried weight against ‖ρ_r‖², summed as `reweigh` sums it, so the two
        // give the same bits. Under steepest edge the exact weight replaces the carried one at once,
        // through the clamp, so a row that fails to pivot keeps it too and the update spreads it to
        // every other weight; severe underestimation (`carried < 0.25 * exact`) returns
        // `Refresh::Repick` so CHUZR can re-select a better leaving row. Under Devex the carried
        // weight is a reference weight and stays.
        pub(crate) fn refresh(
            &mut self,
            position: index::Position,
            rho: &scattered::Scattered<index::Row>,
            tolerances: tolerance::Pricing,
        ) -> Result<(Refresh, WeightDrift), invariant::Error> {
            let carried = self.values.get(position).copied().ok_or(invariant::Error {
                at: "weights::refresh",
            })?;
            let exact = Weights::norm_squared(rho);
            let estimate = tally::Estimate::of(carried, exact, tolerances);
            self.tally.refreshed(carried, exact, rho.count(), estimate);
            let drift = match estimate {
                tally::Estimate::Close => WeightDrift::Close,
                tally::Estimate::Low | tally::Estimate::High => WeightDrift::Drifted,
            };
            if self.mode() == pricing::Mode::Dse {
                let refreshed =
                    tally::Clamp::new(tolerances.dse_weight_floor).weight(exact, &mut self.tally);
                *self.values.get_mut(position).ok_or(invariant::Error {
                    at: "weights::refresh",
                })? = refreshed;
                if exact.is_finite()
                    && carried < tolerance::WEIGHT_REPICK_RATIO * exact
                    && refreshed > carried
                {
                    return Ok((Refresh::Repick, drift));
                }
            }
            Ok((Refresh::Keep, drift))
        }

        // Weighs every position exactly where steepest edge was recalled from Devex weights, whose
        // guard has weighed the cost.
        pub(crate) fn renew(
            &mut self,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            tolerances: tolerance::Pricing,
        ) -> Result<iteration::Work, invariant::Error> {
            if std::mem::take(&mut self.pending) == Pending::Reweigh {
                return self.reweigh(
                    0..self.count(),
                    inverse,
                    workspace,
                    tolerances.dse_weight_floor,
                );
            }
            Ok(iteration::Work::NONE)
        }

        // `leaving` gave its place to `entering` at a pivot under Devex weights.
        pub(crate) fn exchanged(
            &mut self,
            leaving: index::Var,
            entering: index::Var,
        ) -> Result<(), invariant::Error> {
            self.devex.exchanged(leaving, entering)
        }

        // A repaired factor's position; the basis changed other than by a pivot.
        pub(crate) fn reset(&mut self, position: index::Position) -> Result<(), invariant::Error> {
            self.devex.lose();
            *self.values.get_mut(position).ok_or(invariant::Error {
                at: "weights::reset",
            })? = 1.0;
            Ok(())
        }

        // A new position, after every other.
        pub(crate) fn append(&mut self, weight: f64) -> index::Position {
            self.devex.append();
            self.values.push(weight)
        }

        // A snapshot taken before rows were appended carries fewer weights than there are positions,
        // and those it carries are still exact: the appended rows' logicals are basic, so B⁻¹ keeps
        // every old row.
        pub(crate) fn load(&mut self, carried: Option<&basis::Carried>) -> pricing::Coverage {
            let weights = carried.map_or(&[][..], basis::Carried::weights);
            let mut count: u32 = 0;
            for (slot, &weight) in self.values.values_mut().iter_mut().zip(weights) {
                *slot = weight;
                count = count.saturating_add(1);
            }
            self.provenance = match carried {
                Some(carried) if count > 0 => carried.provenance(),
                _ => Provenance::Unweighed,
            };

            let coverage = match count {
                0 => {
                    self.values.values_mut().fill(1.0);
                    pricing::Coverage::None
                }
                count if count == self.count() => pricing::Coverage::All,
                count => pricing::Coverage::Prefix(count),
            };
            self.devex.adopt(self.provenance, self.count());
            // A reweigh recalled for the weights the load replaced is no longer due.
            self.pending = Pending::Nothing;
            self.keys = Keys::Outdated;
            coverage
        }

        // w_i = ‖e_iᵀB⁻¹‖², one BTRAN per position. Every position weighed makes them exact again.
        pub(crate) fn reweigh(
            &mut self,
            slots: Range<u32>,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<iteration::Work, invariant::Error> {
            let work = iteration::Work::reweigh(slots.end.saturating_sub(slots.start));
            self.keys = Keys::Outdated;
            if slots.start == 0 && slots.end == self.count() {
                self.provenance = Provenance::Exact;
                self.devex.adopt(self.provenance, self.count());
            }

            for slot in slots {
                self.weigh(index::Position::from_slot(slot), inverse, workspace, floor)?;
            }
            Ok(work)
        }

        // The listed positions only, one BTRAN each, leaving where the weights came from as it was:
        // the positions a load's carried weights name as no longer estimating their norms.
        pub(crate) fn reweigh_listed(
            &mut self,
            positions: &[index::Position],
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<iteration::Work, invariant::Error> {
            let work = iteration::Work::reweigh(u32::try_from(positions.len()).unwrap_or(u32::MAX));
            self.keys = Keys::Outdated;

            for &position in positions {
                self.weigh(position, inverse, workspace, floor)?;
            }
            Ok(work)
        }

        // Weights saved at a clean factorisation, with where they came from then: the values in
        // use since may be of another kind. Exact ones end a reweigh a recall left due.
        pub(crate) fn restore(
            &mut self,
            (weights, provenance): (&[f64], Provenance),
        ) -> Result<(), invariant::Error> {
            if weights.len() != self.values().len() {
                return Err(invariant::Error {
                    at: "weights::restore",
                });
            }

            self.values.values_mut().copy_from_slice(weights);
            self.provenance = provenance;
            self.keys = Keys::Outdated;
            if provenance == Provenance::Exact {
                self.pending = Pending::Nothing;
            }
            self.devex.lose();
            Ok(())
        }

        // Carried across the basis change as steepest-edge weights, or as Devex weights, which read
        // no τ.
        pub(crate) fn update(
            &mut self,
            update: Update,
            column: &scattered::Scattered<index::Position>,
            tau: &scattered::Scattered<index::Position>,
            tolerances: tolerance::Pricing,
        ) -> Result<(), invariant::Error> {
            let clamp = tally::Clamp::new(tolerances.dse_weight_floor);
            if self.mode() == pricing::Mode::Devex {
                self.provenance = Provenance::Reference;
                self.tally.devex_pivot();
                return update.devex(&mut self.values, column, clamp, &mut self.tally);
            }
            update.carried(&mut self.values, column, tau, clamp, &mut self.tally)
        }

        fn norm_squared(rho: &scattered::Scattered<index::Row>) -> f64 {
            rho.entries().map(|(_, value)| value * value).sum::<f64>()
        }

        fn weigh(
            &mut self,
            position: index::Position,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<(), invariant::Error> {
            workspace.btran_unit(inverse, position)?;

            let weight = Weights::norm_squared(workspace.rho());
            let clamped = tally::Clamp::new(floor).weight(weight, &mut self.tally);
            *self.values.get_mut(position).ok_or(invariant::Error {
                at: "weights::reweigh",
            })? = clamped;
            Ok(())
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Weights {
        fn clone(&self) -> Weights {
            Weights {
                values: self.values.clone(),
                devex: self.devex.clone(),
                provenance: self.provenance,
                pending: self.pending,
                keys: self.keys,
                tally: self.tally,
            }
        }

        fn clone_from(&mut self, source: &Weights) {
            self.values.clone_from(&source.values);
            self.devex.clone_from(&source.devex);
            self.provenance = source.provenance;
            self.pending = source.pending;
            self.keys = source.keys;
            self.tally = source.tally;
        }
    }

    // One basis change as the steepest-edge update sees it: the leaving position and the pivot α_rq
    // from the FTRAN. With κ_i = α_iq / α_rq and τ = B⁻¹ρ_r, each weight w_i of a position in α_q's
    // pattern is carried to the new basis, and the leaving position's to the entering variable.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Update {
        leaving: index::Position,
        pivot: f64,
    }

    impl Update {
        pub(crate) fn new(leaving: index::Position, pivot: f64) -> Update {
            Update { leaving, pivot }
        }

        // w_i + κ_i(κ_i·w_r − 2τ_i) and (w_r/α_rq)/α_rq, dividing before squaring so extreme
        // magnitudes do not overflow or underflow spuriously and cancelling the two update terms
        // before adding w_i. Each write goes through the clamp so every weight stays finite and in
        // range and a NaN never reaches the floor.
        fn carried(
            &self,
            weights: &mut index::Vec<index::Position, f64>,
            column: &scattered::Scattered<index::Position>,
            tau: &scattered::Scattered<index::Position>,
            clamp: tally::Clamp,
            tally: &mut tally::Tally,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error {
                at: "update::carried",
            };
            let row = *weights.get(self.leaving).ok_or(missing)?;

            for (position, alpha) in column.entries() {
                if position == self.leaving {
                    continue;
                }

                let kappa = alpha / self.pivot;
                let tau = tau.value(position).ok_or(missing)?;
                let weight = weights.get_mut(position).ok_or(missing)?;
                let updated = *weight + kappa * (kappa * row - 2.0 * tau);
                tally.updated(updated, clamp.floor());
                *weight = clamp.weight(updated, tally);
            }

            let updated = (row / self.pivot) / self.pivot;
            tally.updated(updated, clamp.floor());
            *weights.get_mut(self.leaving).ok_or(missing)? = clamp.weight(updated, tally);
            Ok(())
        }

        // The Devex reference weights: max(w_i, κ_i(κ_i·w_r)) and max((w_r/α_rq)/α_rq, 1), the bound
        // the carried form's last term sets with the weight in place of the norm, so no τ is read.
        // Each goes through the clamp, so a weight stays finite and a NaN cannot reach the floor.
        fn devex(
            &self,
            weights: &mut index::Vec<index::Position, f64>,
            column: &scattered::Scattered<index::Position>,
            clamp: tally::Clamp,
            tally: &mut tally::Tally,
        ) -> Result<(), invariant::Error> {
            let missing = invariant::Error {
                at: "update::devex",
            };
            let row = *weights.get(self.leaving).ok_or(missing)?;

            for (position, alpha) in column.entries() {
                if position == self.leaving {
                    continue;
                }

                let kappa = alpha / self.pivot;
                let weight = weights.get_mut(position).ok_or(missing)?;
                let candidate = kappa * (kappa * row);
                let updated = if candidate.is_finite() {
                    weight.max(candidate)
                } else {
                    candidate
                };
                tally.updated(updated, clamp.floor());
                *weight = clamp.weight(updated, tally);
            }

            let leaving = (row / self.pivot) / self.pivot;
            let updated = if leaving.is_finite() {
                leaving.max(1.0)
            } else {
                leaving
            };
            tally.updated(updated, clamp.floor());
            *weights.get_mut(self.leaving).ok_or(missing)? = clamp.weight(updated, tally);
            Ok(())
        }
    }

    // Whether refreshing a leaving row's DSE weight revealed severe underestimation that warrants
    // re-running CHUZR.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Refresh {
        Keep,
        Repick,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum WeightDrift {
        Close,
        Drifted,
    }

    // Where the weights came from. Exact weights were derived from the basis, by recomputation or
    // by updates carried from a recomputation or the slack basis, and estimate the steepest-edge
    // norms. Unweighed and reference weights still steer CHUZR, but say nothing about the norms
    // until every position is weighed again. Unweighed weights are the 1s a load leaves on a basis
    // too large to weigh exactly, which a snapshot keeps as it always has; reference weights are
    // whatever a Devex pivot or framework start leaves, which a snapshot drops.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Provenance {
        #[default]
        Exact,
        Unweighed,
        Reference,
    }

    // Whether the weights are due to be weighed afresh at the top of the next pivot, before CHUZR
    // reads them: steepest edge recalled from Devex weights needs norms, not reference weights.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Pending {
        #[default]
        Nothing,
        Reweigh,
    }

    // Whether the weights were written wholesale since CHUZR last ranked its rows by them, so that
    // every listed row is to be keyed again.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Keys {
        #[default]
        Current,
        Outdated,
    }

    #[cfg(test)]
    mod tests {
        mod update {
            use crate::counter;
            use crate::dual::pricing::{self, weight};
            use crate::index::{self, Key as _};
            use crate::sparse::scattered;
            use crate::tolerance;

            fn column(entries: &[(u32, f64)]) -> scattered::Scattered<index::Position> {
                let mut column = scattered::Scattered::new(4);
                for &(slot, value) in entries {
                    column
                        .add(
                            index::Position::from_slot(slot),
                            value,
                            scattered::Mode::Sparse,
                        )
                        .unwrap();
                }
                column
            }

            // A Devex pivot raises each weight in α_q's pattern to κ_i²w_r where that is larger, gives the
            // entering variable max(w_r/α_rq², 1), reads no τ, and leaves reference weights behind.
            #[test]
            fn a_devex_pivot_takes_the_larger_weight_and_never_reads_tau() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
                let pivot = index::Position::from_slot(0);
                let alpha = column(&[(0, 0.5), (1, 4.0), (2, 0.25), (3, 1e300)]);
                let stale = column(&[(1, f64::NAN), (2, f64::NAN)]);

                weights
                    .update(weight::Update::new(pivot, 0.5), &alpha, &stale, tolerances)
                    .unwrap();

                // w_r = 1 and α_rq = 0.5: κ = 8, 0.5 and 2e300, the last of which overflows and is written
                // as the clamp writes a non-finite weight.
                assert_eq!(weights.values(), &[4.0, 64.0, 1.0, 1.0]);
                assert_eq!(weights.provenance(), weight::Provenance::Reference);
                assert_eq!(weights.edge_weight(0), None);
            }

            #[test]
            fn under_steepest_edge_the_mode_leaves_the_update_as_it_was() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                let pivot = index::Position::from_slot(0);
                let alpha = column(&[(0, 0.5), (1, 4.0)]);
                let tau = column(&[(0, 1.0), (1, 2.0)]);

                weights
                    .update(weight::Update::new(pivot, 0.5), &alpha, &tau, tolerances)
                    .unwrap();

                // 1 − 2·8·2 + 64·1 = 33, and 1/0.25 = 4.
                assert_eq!(weights.values(), &[4.0, 33.0, 1.0, 1.0]);
                assert_eq!(weights.provenance(), weight::Provenance::Exact);
            }

            // Weights saved at a clean factorisation come back with where they came from: Devex weights
            // restored over exact ones are no norms, and exact ones restored over Devex weights are.
            #[test]
            fn restored_weights_keep_the_provenance_they_were_saved_with() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
                let exact = (weights.values().to_vec(), weights.provenance());
                weights
                    .update(
                        weight::Update::new(index::Position::from_slot(0), 0.5),
                        &column(&[(0, 0.5), (1, 4.0)]),
                        &column(&[]),
                        tolerances,
                    )
                    .unwrap();
                let devex = (weights.values().to_vec(), weights.provenance());

                weights.restore((&exact.0, exact.1)).unwrap();
                assert_eq!(weights.edge_weight(1), Some(1.0));
                weights.restore((&devex.0, devex.1)).unwrap();
                assert_eq!(weights.edge_weight(1), None);
            }

            fn diagnostics(weights: &mut weight::Weights) -> counter::Diagnostics {
                let mut diagnostics = counter::Diagnostics::default();
                weights.drain_into(&mut diagnostics);
                diagnostics
            }

            // Dividing before squaring and factoring κ_i avoids spurious overflow and underflow when alpha,
            // pivot, row weight and tau carry extreme magnitudes that cancel or balance.
            #[test]
            fn carried_update_divides_before_squaring_and_avoids_spurious_overflow_or_underflow() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let pivot = index::Position::from_slot(0);

                // Matching extreme scales: κ_i = 1 regardless of whether |alpha| = |pivot| is 1e200, 1e-200 or
                // f64::MAX.
                for scale in [1e200, 1e-200, f64::MAX] {
                    let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                    let alpha = column(&[(0, scale), (1, scale)]);
                    let tau = column(&[(0, 0.0), (1, 0.0)]);
                    weights
                        .update(weight::Update::new(pivot, scale), &alpha, &tau, tolerances)
                        .unwrap();
                    assert_eq!(weights.values().get(1).copied(), Some(2.0));
                    assert!(weights.values().iter().all(|w| w.is_finite() && *w > 0.0));
                }

                // κ_i = 1e200 with w_r = 1e-200: κ_i² would overflow to +Inf, whereas κ_i * (κ_i * w_r) =
                // 1e200 * 1.0 = 1e200 stays exact and finite. At the leaving position, (w_r / pivot) / pivot
                // with w_r = 1e-200 and pivot = 1e-200 gives 1e200 instead of dividing by underflowed 0.0.
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                weights
                    .restore((&[1e-200, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                    .unwrap();
                let alpha = column(&[(0, 1e-200), (1, 1.0), (2, 1e-200)]);
                let tau = column(&[(0, 0.0), (1, 0.0), (2, 0.0)]);
                weights
                    .update(weight::Update::new(pivot, 1e-200), &alpha, &tau, tolerances)
                    .unwrap();
                assert_eq!(weights.values().first().copied(), Some(1e200));
                assert_eq!(weights.values().get(1).copied(), Some(1e200));
                assert_eq!(weights.values().get(2).copied(), Some(1.0));

                // Leaving position with w_r = f64::MAX and pivot = 1e155: pivot² overflows to +Inf, whereas
                // (w_r / pivot) / pivot stays finite and accurate instead of collapsing to the floor.
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                weights
                    .restore((&[f64::MAX, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                    .unwrap();
                let alpha = column(&[(0, 1e155)]);
                let tau = column(&[(0, 0.0)]);
                weights
                    .update(weight::Update::new(pivot, 1e155), &alpha, &tau, tolerances)
                    .unwrap();
                let expected = (f64::MAX / 1e155) / 1e155;
                assert_eq!(weights.values().first().copied(), Some(expected));
                assert!(expected > tolerances.dse_weight_floor);

                // Near-cancelling huge terms: κ = 1e200, w_r = 1.0, τ = 0.5e200. The naive form computes
                // -Inf + Inf = NaN (which `.max(floor)` turned into 1e-4); the factored form cancels κ*w_r - 2τ
                // to 0.0 before multiplying by κ, keeping w_i = 1.0 exact.
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                let alpha = column(&[(0, 1.0), (1, 1e200)]);
                let tau = column(&[(0, 0.0), (1, 0.5e200)]);
                weights
                    .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                    .unwrap();
                assert_eq!(weights.values().get(1).copied(), Some(1.0));
            }

            // Overflowing ratios, non-finite intermediates and near-zero pivots never leave a NaN, an infinity
            // or a bogus floor weight: non-finite values reset to 1, finite values above the ceiling clamp to
            // WEIGHT_CEILING and finite values below the floor clamp to the floor.
            #[test]
            fn carried_update_clamps_overflow_and_resets_non_finite_without_hitting_floor() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let floor = tolerances.dse_weight_floor;
                let pivot = index::Position::from_slot(0);

                // Position 1: huge product (1e200 * 2e200 = +Inf) -> non-finite reset to 1.0.
                // Position 2: finite above ceiling (2 * 1e152² = 2e304 > 2^1000) -> clamped to WEIGHT_CEILING.
                // Position 3: NaN from +Inf - +Inf (w_r = 2.0, alpha = f64::MAX, tau = f64::MAX) -> reset to 1.0, NOT floor.
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                weights
                    .restore((&[2.0, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                    .unwrap();
                let alpha = column(&[(0, 1.0), (1, 1e200), (2, 1e152), (3, f64::MAX)]);
                let tau = column(&[(0, 0.0), (1, 0.0), (2, 0.0), (3, f64::MAX)]);
                weights
                    .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                    .unwrap();
                assert_eq!(
                    weights.values(),
                    &[2.0, 1.0, tolerance::WEIGHT_CEILING, 1.0]
                );
                let diag = diagnostics(&mut weights);
                assert_eq!(
                    (
                        diag.nan_weights,
                        diag.infinite_weights,
                        diag.above_ceiling,
                        diag.non_finite_reset,
                        diag.clamped,
                    ),
                    (1, 1, 1, 2, 1)
                );

                // Near-zero pivot (f64::MIN_POSITIVE and 1e-200) and degenerate zero pivot: every weight stays
                // finite and in [floor, WEIGHT_CEILING].
                for tiny in [1e-200, f64::MIN_POSITIVE, 0.0] {
                    let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                    let alpha = column(&[(0, tiny), (1, 1e200), (2, -1e200), (3, f64::MAX)]);
                    let tau = column(&[(0, 0.0), (1, 1e200), (2, -1e200), (3, f64::MAX)]);
                    weights
                        .update(weight::Update::new(pivot, tiny), &alpha, &tau, tolerances)
                        .unwrap();
                    for &w in weights.values() {
                        assert!(
                            w.is_finite() && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                            "tiny pivot {tiny:e} left out-of-range weight {w}"
                        );
                    }
                }

                // Large positive tau driving the finite update negative clamps to the floor, not 1.0.
                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
                let alpha = column(&[(0, 1.0), (1, 1.0)]);
                let tau = column(&[(0, 0.0), (1, 100.0)]);
                weights
                    .update(weight::Update::new(pivot, 1.0), &alpha, &tau, tolerances)
                    .unwrap();
                assert_eq!(weights.values().get(1).copied(), Some(floor));
                let diag = diagnostics(&mut weights);
                assert_eq!(
                    (diag.floor_binds, diag.clamped, diag.non_finite_reset),
                    (1, 1, 0)
                );
            }

            // Devex updates divide before squaring as well and never leave a non-finite weight.
            #[test]
            fn devex_update_divides_before_squaring_and_stays_finite_on_extremes() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let floor = tolerances.dse_weight_floor;
                let pivot = index::Position::from_slot(0);

                let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
                weights
                    .restore((&[1e-200, 1.0, 1.0, 1.0], weight::Provenance::Reference))
                    .unwrap();
                let alpha = column(&[(0, 1e-200), (1, 1.0)]);
                let empty = column(&[]);
                weights
                    .update(
                        weight::Update::new(pivot, 1e-200),
                        &alpha,
                        &empty,
                        tolerances,
                    )
                    .unwrap();
                assert_eq!(weights.values().first().copied(), Some(1e200));
                assert_eq!(weights.values().get(1).copied(), Some(1e200));

                for tiny in [f64::MIN_POSITIVE, 0.0] {
                    let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
                    let alpha = column(&[(0, tiny), (1, 1e200), (2, f64::MAX), (3, 0.0)]);
                    weights
                        .update(weight::Update::new(pivot, tiny), &alpha, &empty, tolerances)
                        .unwrap();
                    for &w in weights.values() {
                        assert!(
                            w.is_finite() && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                            "devex tiny pivot {tiny:e} left out-of-range weight {w}"
                        );
                    }
                }
            }

            // Exhaustive deterministic sweep over extreme magnitudes for both DSE and Devex updates: every
            // resulting weight is finite and within [floor, WEIGHT_CEILING].
            #[test]
            fn carried_and_devex_updates_always_produce_finite_in_range_weights() {
                let tolerances = tolerance::Tolerances::default().pricing;
                let floor = tolerances.dse_weight_floor;
                let pivot = index::Position::from_slot(0);
                let extremes = [
                    0.0,
                    -0.0,
                    f64::from_bits(1),
                    1e-308,
                    f64::MIN_POSITIVE,
                    1e-200,
                    1e-155,
                    1e-4,
                    1.0,
                    1e152,
                    1e155,
                    1e200,
                    f64::MAX,
                ];
                let pivots = [
                    0.0,
                    -0.0,
                    f64::from_bits(1),
                    1e-308,
                    f64::MIN_POSITIVE,
                    -f64::MIN_POSITIVE,
                    1e-200,
                    -1e-200,
                    1e-155,
                    1e-4,
                    1.0,
                    1e152,
                    1e155,
                    1e200,
                    f64::MAX,
                    -f64::MAX,
                ];

                for mode in [pricing::Mode::Dse, pricing::Mode::Devex] {
                    for &row in &extremes {
                        for &piv in &pivots {
                            for &a in &[
                                -0.0,
                                f64::from_bits(1),
                                1e-308,
                                1e-200,
                                1.0,
                                1e152,
                                1e200,
                                f64::MAX,
                                -1e200,
                            ] {
                                for &t in &[0.0, 1e-200, 0.5e200, 1e200, f64::MAX, -f64::MAX] {
                                    let mut weights = weight::Weights::new((4, 0), mode);
                                    weights
                                        .restore((
                                            &[row, 1.0, f64::MAX, floor],
                                            weight::Provenance::Exact,
                                        ))
                                        .unwrap();
                                    let alpha = column(&[(0, piv), (1, a), (2, a), (3, -a)]);
                                    let tau = column(&[(0, t), (1, t), (2, -t), (3, t)]);
                                    weights
                                        .update(
                                            weight::Update::new(pivot, piv),
                                            &alpha,
                                            &tau,
                                            tolerances,
                                        )
                                        .unwrap();
                                    for &w in weights.values() {
                                        assert!(
                                            w.is_finite()
                                                && w > 0.0
                                                && !w.is_sign_negative()
                                                && (floor..=tolerance::WEIGHT_CEILING).contains(&w),
                                            "mode={mode:?} row={row:e} piv={piv:e} a={a:e} t={t:e} -> {w}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        use crate::counter;
        use crate::dual::pricing::{self, weight};
        use crate::index::{self, Key as _};
        use crate::sparse::scattered;
        use crate::{basis, tolerance};

        // The default pricing tolerances with another weight floor.
        fn floored(floor: f64) -> tolerance::Pricing {
            tolerance::Pricing {
                dse_weight_floor: floor,
                ..tolerance::Tolerances::default().pricing
            }
        }

        #[test]
        fn the_clamp_sends_non_finite_values_to_one_and_finite_ones_to_its_range() {
            let clamp = weight::tally::Clamp::new(1e-4);
            let mut tally = weight::tally::Tally::default();

            assert_eq!(clamp.weight(f64::NAN, &mut tally), 1.0);
            assert_eq!(clamp.weight(f64::NEG_INFINITY, &mut tally), 1.0);
            assert_eq!(clamp.weight(0.0, &mut tally), 1e-4);
            assert_eq!(
                clamp.weight(f64::MAX, &mut tally),
                tolerance::WEIGHT_CEILING
            );
            assert_eq!(clamp.weight(3.5, &mut tally), 3.5);

            let mut diagnostics = counter::Diagnostics::default();
            tally.drain_into(&mut diagnostics);
            assert_eq!((diagnostics.non_finite_reset, diagnostics.clamped), (2, 2));

            for bad in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
                let sanitized = weight::tally::Clamp::new(bad);
                assert_eq!(sanitized.floor(), tolerance::DSE_WEIGHT_FLOOR);
                assert_eq!(
                    sanitized.weight(0.0, &mut tally),
                    tolerance::DSE_WEIGHT_FLOOR
                );
                assert_eq!(sanitized.weight(f64::NAN, &mut tally), 1.0);
            }
            let capped = weight::tally::Clamp::new(f64::MAX);
            assert_eq!(capped.floor(), tolerance::WEIGHT_CEILING);
            assert_eq!(capped.weight(0.0, &mut tally), tolerance::WEIGHT_CEILING);
            assert_eq!(
                capped.weight(f64::NAN, &mut tally),
                tolerance::WEIGHT_CEILING
            );
        }

        #[test]
        fn an_estimate_names_the_direction_of_a_large_error() {
            assert_eq!(
                weight::tally::Estimate::of(0.5, 1.0, floored(1e-4)),
                weight::tally::Estimate::Low
            );
            assert_eq!(
                weight::tally::Estimate::of(0.51, 1.0, floored(1e-4)),
                weight::tally::Estimate::Close
            );
            assert_eq!(
                weight::tally::Estimate::of(16.9, 1.0, floored(1e-4)),
                weight::tally::Estimate::Close
            );
            assert_eq!(
                weight::tally::Estimate::of(17.0, 1.0, floored(1e-4)),
                weight::tally::Estimate::High
            );
        }

        #[test]
        fn reference_weights_have_no_edge_weight() {
            let mut weights = weight::Weights::new((2, 0), pricing::Mode::Dse);
            assert_eq!(weights.edge_weight(0), Some(1.0));
            let _ = weights.load(None);
            weights.mark_exact();
            assert_eq!(weights.provenance(), weight::Provenance::Exact);

            weights
                .restore((&[1.0, 1.0], weight::Provenance::Reference))
                .unwrap();
            assert_eq!(weights.edge_weight(0), None);
        }

        // The unit weights a load leaves on an unweighed basis are hidden, and a snapshot of
        // them stays unweighed when it is loaded.
        #[test]
        fn unweighed_loads_have_no_edge_weight() {
            let large = 64_u32;
            let units = || vec![1.0; usize::try_from(large).unwrap()].into_boxed_slice();
            let mut weights = weight::Weights::new((large, 0), pricing::Mode::Dse);
            let _ = weights.load(None);
            assert_eq!(weights.provenance(), weight::Provenance::Unweighed);
            assert_eq!(weights.edge_weight(0), None);
            assert_eq!(weights.values(), &units()[..]);

            let unweighed = basis::Carried::new(units(), weight::Provenance::Unweighed);
            let _ = weights.load(Some(&unweighed));
            assert_eq!(weights.edge_weight(0), None);
            let exact = basis::Carried::new(units(), weight::Provenance::Exact);
            let _ = weights.load(Some(&exact));
            assert_eq!(weights.edge_weight(0), Some(1.0));
        }

        fn rho(entries: &[(u32, f64)]) -> scattered::Scattered<index::Row> {
            let mut vector = scattered::Scattered::new(4);
            for &(slot, value) in entries {
                vector
                    .add(index::Row::from_slot(slot), value, scattered::Mode::Sparse)
                    .unwrap();
            }
            vector
        }

        // Under steepest edge, refresh writes the clamped exact ‖ρ_r‖² back over a drifted carried weight
        // and guards extreme or non-finite norms; under Devex, the weight is a reference weight and stays.
        #[test]
        fn refresh_writes_back_clamped_exact_norm_under_dse_and_leaves_devex_alone() {
            let tolerances = floored(1e-4);
            let pos0 = index::Position::from_slot(0);
            let pos1 = index::Position::from_slot(1);

            let mut dse = weight::Weights::new((4, 0), pricing::Mode::Dse);
            dse.restore((&[100.0, 0.01, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            let exact = rho(&[(0, 1.0), (1, 2.0)]);
            let _ = dse.refresh(pos0, &exact, tolerances).unwrap();
            let _ = dse.refresh(pos1, &exact, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 5.0);
            assert_eq!(dse.get(pos1).unwrap(), 5.0);
            let mut diagnostics = counter::Diagnostics::default();
            dse.drain_into(&mut diagnostics);
            assert_eq!(diagnostics.leaving_high, 1);
            assert_eq!(diagnostics.leaving_low, 1);
            assert_eq!((diagnostics.clamped, diagnostics.non_finite_reset), (0, 0));

            // Extreme norms clamp cleanly to [floor, WEIGHT_CEILING] and reset overflow/NaN to 1.0.
            let tiny = rho(&[(0, 1e-200)]);
            let _ = dse.refresh(pos0, &tiny, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), tolerances.dse_weight_floor);

            let above_ceiling = rho(&[(0, 1e152)]);
            let _ = dse.refresh(pos0, &above_ceiling, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), tolerance::WEIGHT_CEILING);

            let overflow = rho(&[(0, 1e200)]);
            let _ = dse.refresh(pos0, &overflow, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 1.0);

            let nan = rho(&[(0, f64::NAN)]);
            let _ = dse.refresh(pos0, &nan, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 1.0);

            let mut extremes = counter::Diagnostics::default();
            dse.drain_into(&mut extremes);
            assert_eq!(extremes.clamped, 2);
            assert_eq!(extremes.non_finite_reset, 2);

            // Under Devex, refresh measures diagnostics only and never overwrites the reference weight.
            let mut devex = weight::Weights::new((4, 0), pricing::Mode::Devex);
            devex
                .restore((&[7.0, 9.0, 1.0, 1.0], weight::Provenance::Reference))
                .unwrap();
            assert_eq!(
                devex.refresh(pos0, &exact, tolerances).unwrap().0,
                weight::Refresh::Keep
            );
            assert_eq!(devex.get(pos0).unwrap(), 7.0);
        }

        // Severe underestimation (carried < 0.25 * exact) under DSE requests a CHUZR repick after writing
        // back the exact norm, while milder underestimation, exact matches, non-finite norms, and Devex
        // mode keep the current leaving row.
        #[test]
        fn refresh_requests_repick_only_on_severe_dse_underestimation() {
            let tolerances = floored(1e-4);
            let pos0 = index::Position::from_slot(0);
            let pos1 = index::Position::from_slot(1);
            let pos2 = index::Position::from_slot(2);
            let exact = rho(&[(0, 2.0)]); // ||rho||^2 = 4.0

            let mut dse = weight::Weights::new((4, 0), pricing::Mode::Dse);
            dse.restore((&[0.99, 1.0, 4.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            assert_eq!(
                dse.refresh(pos0, &exact, tolerances).unwrap().0,
                weight::Refresh::Repick
            );
            assert_eq!(dse.get(pos0).unwrap(), 4.0);
            // Boundary carried == 0.25 * exact stays Keep.
            assert_eq!(
                dse.refresh(pos1, &exact, tolerances).unwrap().0,
                weight::Refresh::Keep
            );
            assert_eq!(dse.get(pos1).unwrap(), 4.0);
            assert_eq!(
                dse.refresh(pos2, &exact, tolerances).unwrap().0,
                weight::Refresh::Keep
            );

            // Non-finite norms reset to 1.0 and do not trigger a repick.
            let nan = rho(&[(0, f64::NAN)]);
            dse.restore((&[0.01, 1.0, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            assert_eq!(
                dse.refresh(pos0, &nan, tolerances).unwrap().0,
                weight::Refresh::Keep
            );
            assert_eq!(dse.get(pos0).unwrap(), 1.0);

            // Under Devex, even a tiny carried weight never triggers a DSE repick.
            let mut devex = weight::Weights::new((4, 0), pricing::Mode::Devex);
            devex
                .restore((&[0.01, 1.0, 1.0, 1.0], weight::Provenance::Reference))
                .unwrap();
            assert_eq!(
                devex.refresh(pos0, &exact, tolerances).unwrap().0,
                weight::Refresh::Keep
            );
            assert_eq!(devex.get(pos0).unwrap(), 0.01);
        }
    }
}

use std::ops::Range;

use crate::counter;
use crate::dual::{inverse, iteration, pivot, workspace};
use crate::engine::settings;
use crate::sparse::scattered;
use crate::state::{domain, partition};
use crate::{basis, index, invariant, state, tolerance};

// CHUZR: the dual steepest-edge or Devex weights per basis position, the choice among the rows
// it may choose from, and, under the work account, the account that switches between the two
// kinds of weight. The choice may rank rows by their weights, so every weight is written here,
// where the rows a write changes are marked to be keyed again.
#[derive(Debug, PartialEq)]
pub(crate) struct Pricing {
    weights: weight::Weights,
    selection: selection::Selection,
    devex: settings::Devex,
    account: account::Account,
}

impl Pricing {
    pub(crate) fn new(
        shape: (u32, u32),
        devex: settings::Devex,
        chuzr: settings::Chuzr,
    ) -> Pricing {
        let mode = match devex {
            settings::Devex::Always => Mode::Devex,
            settings::Devex::Off | settings::Devex::Account | settings::Devex::Rows => Mode::Dse,
        };
        Pricing {
            weights: weight::Weights::new(shape, mode),
            selection: selection::Selection::new(shape.0, chuzr),
            devex,
            account: account::Account::new(devex),
        }
    }

    pub(crate) fn mode(&self) -> Mode {
        self.weights.mode()
    }

    // Recalls steepest edge and bars further adaptive Devex switches when entering strict vertex
    // recovery so borderline scaled models finish with exact steepest-edge weights.
    pub(crate) fn recall_for_recovery(&mut self) {
        if !matches!(self.devex, settings::Devex::Account | settings::Devex::Rows) {
            return;
        }
        self.account.bar();
        if self.weights.mode() == Mode::Devex {
            self.weights.recall();
            self.rewritten();
        } else if self.weights.provenance() == weight::Provenance::Reference {
            self.weights.schedule_reweigh();
        }
    }

    pub(crate) fn record_price(&mut self, price_work: u64, row_nnz: u64, reset_work: u64) {
        self.account.record_price(price_work, row_nnz, reset_work);
    }

    pub(crate) fn record_entering(&mut self, ftran_work: u64) {
        self.account.record_entering(ftran_work);
    }

    pub(crate) fn record_update_columns(
        &mut self,
        tau_work: u64,
        tau_nnz: u64,
        flips_work: u64,
        flips_nnz: u64,
    ) {
        self.account
            .record_update_columns(tau_work, tau_nnz, flips_work, flips_nnz);
    }

    // Records one applied pivot's work and dual gain into the refactorisation-interval account.
    pub(crate) fn pivoted(&mut self, alpha_count: usize, gain: f64) {
        self.account.pivoted(alpha_count, gain);
    }

    // Evaluates pricing-mode crossover and drift-vs-FTRAN DSE recompute at a refactorisation
    // boundary, keeping mode transitions strictly aligned with fresh LU factorisations.
    pub(crate) fn refactor_boundary(&mut self) {
        let rows = self.weights.count();
        let provenance = self.weights.provenance();
        let mode = self.weights.mode();
        match self.account.refactor_boundary(mode, provenance, rows) {
            Some(account::BoundarySwitch::Devex) => self.weights.switch(Mode::Devex),
            Some(account::BoundarySwitch::Dse) => {
                self.weights.switch(Mode::Dse);
                self.weights.schedule_reweigh();
            }
            Some(account::BoundarySwitch::Reweigh) => {
                self.weights.schedule_reweigh();
            }
            None => {}
        }
        self.rewritten();
    }

    // x_B moved outside a pivot.
    pub(crate) fn invalidate(&mut self) {
        self.selection.invalidate();
    }

    // After a pivot, x_B moved where α_q and the flips' column have entries.
    pub(crate) fn touch(
        &mut self,
        moved: &[&scattered::Scattered<index::Position>],
    ) -> Result<(), invariant::Error> {
        self.selection.touch(moved)
    }

    pub(crate) fn touch_moved(&mut self, state: &state::State) -> Result<(), invariant::Error> {
        self.selection.touch_moved(state)
    }

    pub(crate) fn take_examined(&mut self) -> u64 {
        self.selection.take_examined()
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
        self.selection.drain_into(diagnostics);
        self.weights.drain_into(diagnostics);
    }

    pub(crate) fn weights(&self) -> &weight::Weights {
        &self.weights
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.weights.mark_unweighed();
        self.rewritten();
    }

    // A new position, after every other.
    pub(crate) fn append(&mut self, weight: f64) -> index::Position {
        self.selection.append();
        self.weights.append(weight)
    }

    // The leaving row's carried weight against ‖ρ_r‖², written back under steepest edge. The row
    // is marked so a ranked CHUZR keys it again, which the regime counts as work.
    pub(crate) fn refresh(
        &mut self,
        position: index::Position,
        rho: &scattered::Scattered<index::Row>,
        btran_touched: u64,
        tolerances: tolerance::Pricing,
    ) -> Result<weight::Refresh, invariant::Error> {
        let (refresh, drift) = self.weights.refresh(position, rho, tolerances)?;
        let drift = if self.weights.provenance() == weight::Provenance::Exact {
            weight::WeightDrift::Close
        } else {
            drift
        };
        let rho_nnz = u64::try_from(rho.count()).unwrap_or(u64::MAX);
        self.account
            .record_btran_rho(btran_touched, rho_nnz, drift, refresh);
        self.selection.mark(position)?;
        Ok(refresh)
    }

    // The Devex check of the leaving row, which may start every weight afresh. Returns reset work.
    pub(crate) fn check(
        &mut self,
        position: index::Position,
        partition: &partition::Partition,
        row: &scattered::Scattered<index::Var>,
        factor: f64,
    ) -> Result<u64, invariant::Error> {
        let reset_work = self.weights.check(position, partition, row, factor)?;
        self.rewritten();
        Ok(reset_work)
    }

    pub(crate) fn renew(
        &mut self,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        tolerances: tolerance::Pricing,
    ) -> Result<iteration::Work, invariant::Error> {
        let work = self.weights.renew(inverse, workspace, tolerances)?;
        self.rewritten();
        Ok(work)
    }

    // The weights carried across a pivot change only where α_q has entries, which the pivot
    // lists afterwards.
    pub(crate) fn update(
        &mut self,
        update: weight::Update,
        column: &scattered::Scattered<index::Position>,
        tau: &scattered::Scattered<index::Position>,
        tolerances: tolerance::Pricing,
    ) -> Result<(), invariant::Error> {
        self.weights.update(update, column, tau, tolerances)
    }

    pub(crate) fn exchanged(
        &mut self,
        leaving: index::Var,
        entering: index::Var,
    ) -> Result<(), invariant::Error> {
        self.weights.exchanged(leaving, entering)
    }

    pub(crate) fn reset(&mut self, position: index::Position) -> Result<(), invariant::Error> {
        self.weights.reset(position)?;
        self.selection.mark(position)
    }

    pub(crate) fn mark_exact(&mut self) {
        self.weights.mark_exact();
    }

    pub(crate) fn load(&mut self, carried: Option<&basis::Carried>) -> Coverage {
        let coverage = self.weights.load(carried);
        self.rewritten();
        coverage
    }

    pub(crate) fn reweigh(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, invariant::Error> {
        let work = self.weights.reweigh(slots, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn reweigh_listed(
        &mut self,
        positions: &[index::Position],
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<iteration::Work, invariant::Error> {
        let work = self
            .weights
            .reweigh_listed(positions, inverse, workspace, floor)?;
        self.rewritten();
        Ok(work)
    }

    pub(crate) fn restore(
        &mut self,
        saved: (&[f64], weight::Provenance),
    ) -> Result<(), invariant::Error> {
        self.weights.restore(saved)?;
        self.rewritten();
        Ok(())
    }

    pub(crate) fn at(
        &self,
        state: &state::State,
        position: index::Position,
        allowance: domain::Allowance,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        let var = state.partition().basic_at(position)?;
        let infeasibility = state.infeasibility(var, allowance)?;

        Ok((infeasibility != 0.0).then_some(pivot::Leaving {
            position,
            var,
            infeasibility,
        }))
    }

    pub(crate) fn clear_shortlist(&mut self) {
        self.selection.clear_shortlist();
    }

    pub(crate) fn choose(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        let before = self.selection.examined_total();
        let chosen = self
            .selection
            .choose(state, &self.weights, allowance, excluded)?;
        let chuzr_work = self.selection.examined_total().saturating_sub(before);
        self.account.record_chuzr(chuzr_work);
        Ok(chosen)
    }

    #[cfg(test)]
    pub(crate) fn switch(&mut self, mode: Mode) {
        self.weights.switch(mode);
        self.rewritten();
    }

    #[cfg(test)]
    pub(crate) fn recall(&mut self) {
        self.weights.recall();
        self.rewritten();
    }

    // Weights rewritten wholesale: every listed row is keyed again.
    fn rewritten(&mut self) {
        if self.weights.take_rewritten() {
            self.selection.rekey();
        }
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Pricing {
    fn clone(&self) -> Pricing {
        Pricing {
            weights: self.weights.clone(),
            selection: self.selection.clone(),
            devex: self.devex,
            account: self.account,
        }
    }

    fn clone_from(&mut self, source: &Pricing) {
        self.weights.clone_from(&source.weights);
        self.selection.clone_from(&source.selection);
        self.devex = source.devex;
        self.account = source.account;
    }
}

// The weights a pivot keeps: steepest-edge weights, updated through τ = B⁻¹ρ_r, or Devex
// reference weights, updated from α_q alone, so that τ is not solved for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Dse,
    Devex,
}

// Whether a basis holds any structural variables (vs. pure slacks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructuralPresence {
    Absent,
    Present,
}

// How many basis positions a snapshot's weights covered when loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coverage {
    // The snapshot dropped its weights: every position starts from the slack basis's.
    None,
    // Taken before rows were appended: the positions after the carried ones are new rows'.
    Prefix(u32),
    All,
}

impl Coverage {
    // The positions to weigh exactly from the loaded factor. Without carried weights that is
    // every position when initial factor nonzeros fit inside the work budget, and none otherwise.
    pub(crate) fn stale(
        self,
        rows: u32,
        factor_nonzeros: usize,
        structurals: StructuralPresence,
    ) -> Range<u32> {
        match self {
            Coverage::None
                if structurals == StructuralPresence::Present
                    && factor_nonzeros <= tolerance::REWEIGH_FACTOR_NNZ_BUDGET =>
            {
                0..rows
            }
            Coverage::None | Coverage::All => rows..rows,
            Coverage::Prefix(carried) => carried..rows,
        }
    }
}
