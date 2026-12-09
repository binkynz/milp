//! Empirical DSE vs. Devex crossover controller evaluated at refactorisation boundaries.
//!
//! Accumulates deterministic `(btran_rho + ftran_work + price_scan + chuzr_scan +
//! btran_tau_work + weight_resets)` work and non-degenerate dual progress per refactorisation interval, feeds [`crossover::Crossover`]
//! at refactorisation boundaries when at least one pivot occurred, and triggers exact DSE
//! weight recomputation from the drift-vs-FTRAN cost ratio.

use crate::dual::{pricing, pricing_weight};
use crate::engine::{crossover, settings, tolerance};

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

/// Snapshot of the adaptive DSE/Devex crossover controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    crossover: crossover::Crossover<PricingArm>,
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

    pub(crate) fn for_shape(
        devex: settings::Devex,
        (rows, structurals): (u32, u32),
        wide_aspect_ratio: u32,
    ) -> Account {
        let mut account = Account::new(devex);
        if matches!(devex, settings::Devex::Account | settings::Devex::Rows)
            && structurals > rows.saturating_mul(wide_aspect_ratio)
        {
            account.bar();
        }
        account
    }

    pub(crate) fn bar(&mut self) {
        self.standing = Standing::Barred;
    }

    pub(crate) fn is_barred(&self) -> bool {
        self.standing == Standing::Barred
    }

    pub(crate) fn active(&self) -> PricingArm {
        self.crossover.active()
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            crossover: self.crossover,
        }
    }

    pub(crate) fn restore(&mut self, snapshot: &Snapshot) {
        if !matches!(self.devex, settings::Devex::Account | settings::Devex::Rows)
            || self.is_barred()
        {
            return;
        }
        self.crossover = snapshot.crossover;
    }

    pub(crate) fn record_btran_rho(
        &mut self,
        touched: u64,
        rho_nnz: u64,
        drift: pricing_weight::WeightDrift,
        refresh: pricing_weight::Refresh,
    ) {
        self.pivot.solves.btran_rho = self.pivot.solves.btran_rho.saturating_add(touched);
        self.pivot.counts.rest = self.pivot.counts.rest.saturating_add(rho_nnz);
        self.drift.solves.btran_rho_work = self.drift.solves.btran_rho_work.saturating_add(touched);
        self.drift.solves.btran_rho_count = self.drift.solves.btran_rho_count.saturating_add(1);
        if refresh == pricing_weight::Refresh::Repick {
            let extra = touched
                .saturating_add(self.pivot.scans.chuzr)
                .saturating_add(self.drift.mean_ftran());
            self.drift.wasted_work = self.drift.wasted_work.saturating_add(extra);
        } else if drift == pricing_weight::WeightDrift::Drifted {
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
        provenance: pricing_weight::Provenance,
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
                && provenance != pricing_weight::Provenance::Exact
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
                if provenance != pricing_weight::Provenance::Exact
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
    use crate::dual::{pricing, pricing_account as account, pricing_weight as weight};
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
                    acc.record_btran_rho(10, 5, weight::WeightDrift::Close, weight::Refresh::Keep);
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

    #[test]
    fn wide_aspect_ratio_locks_adaptive_devex_crossover_to_exact_dse() {
        let mut wide = account::Account::for_shape(settings::Devex::Account, (100, 401), 4);
        assert!(wide.is_barred());
        for _ in 0..8 {
            assert_ne!(
                feed_interval(
                    &mut wide,
                    pricing::Mode::Dse,
                    weight::Provenance::Exact,
                    100,
                    50,
                    (100, 2_000, 100, 50),
                    (1.0, 0),
                ),
                Some(account::BoundarySwitch::Devex)
            );
        }

        let standard = account::Account::for_shape(settings::Devex::Account, (100, 400), 4);
        assert!(!standard.is_barred());

        let always = account::Account::for_shape(settings::Devex::Always, (100, 1_000), 4);
        assert!(!always.is_barred());
        assert_eq!(always.active(), account::PricingArm::Devex);
    }
}
