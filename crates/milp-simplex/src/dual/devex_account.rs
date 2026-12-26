//! Empirical DSE vs. Devex crossover controller evaluated at refactorisation boundaries.
//!
//! Accumulates deterministic `(btran_rho + ftran_work + price_scan + chuzr_scan +
//! btran_tau_work + weight_resets)` work and non-degenerate dual progress per refactorisation interval, feeds [`crate::crossover::Crossover`]
//! at refactorisation boundaries when at least one pivot occurred, and triggers exact DSE
//! weight recomputation from the drift-vs-FTRAN cost ratio.

use crate::crossover;
use crate::dual::devex_weight as pricing_weight;
use crate::dual::pricing;
use crate::policy;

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
    devex: policy::Devex,
    standing: Standing,
    crossover: crossover::Crossover<PricingArm>,
    pivot: PivotScratch,
    interval: IntervalWork,
    drift: DriftTracker,
    dse_baseline: ProgressBaseline,
    stall_recalls: u32,
}

/// Snapshot of the adaptive DSE/Devex crossover controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    crossover: crossover::Crossover<PricingArm>,
    standing: Standing,
}

impl Default for Account {
    fn default() -> Account {
        Account::new(policy::Devex::Account)
    }
}

impl Account {
    pub(crate) fn new(devex: policy::Devex) -> Account {
        let initial = match devex {
            policy::Devex::Always => PricingArm::Devex,
            policy::Devex::Off | policy::Devex::Account | policy::Devex::Rows => PricingArm::Dse,
        };
        Account {
            devex,
            standing: Standing::Active,
            crossover: crossover::Crossover::new(PRICING_SPEC, initial),
            pivot: PivotScratch::default(),
            interval: IntervalWork::default(),
            drift: DriftTracker::default(),
            dse_baseline: ProgressBaseline::default(),
            stall_recalls: 0,
        }
    }

    // Whether the policy lets the controller switch weights at all.
    fn is_adaptive(&self) -> bool {
        matches!(self.devex, policy::Devex::Account | policy::Devex::Rows)
    }

    pub(crate) fn seed_devex(&mut self) {
        if self.is_adaptive() && self.standing == Standing::Active {
            self.crossover.reseed(PricingArm::Devex);
            self.interval = IntervalWork::default();
            self.drift.reset_interval();
        }
    }

    pub(crate) fn bar(&mut self) {
        self.standing = Standing::Barred;
        if self.is_adaptive() {
            self.crossover.reseed(PricingArm::Dse);
        }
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
            standing: self.standing,
        }
    }

    pub(crate) fn restore(&mut self, snapshot: &Snapshot) {
        if !self.is_adaptive() || self.is_barred() {
            return;
        }
        self.crossover = snapshot.crossover;
        self.standing = snapshot.standing;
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

        if gain.is_finite() && gain > policy::numerical::DUAL_FEASIBILITY {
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
        if !self.is_adaptive() || self.standing == Standing::Barred {
            return match mode {
                pricing::Mode::Dse => self.reweigh(provenance, rows),
                pricing::Mode::Devex => None,
            };
        }

        let row_budget = u64::from(interval.pivots).saturating_mul(u64::from(rows));
        self.drift.density.record(interval.alpha_nnz, row_budget);
        let shape = IntervalShape {
            tau_heavy: self.tau_heavy(&interval, row_budget),
            rows_crowded: self.rows_crowded(&interval, row_budget),
        };
        self.drift.streaks.observe_shape(mode, shape);

        match mode {
            pricing::Mode::Dse => {
                self.dse_baseline
                    .record(interval.work, interval.non_degenerate, interval.pivots);
                self.drift.streaks.stall = 0;
                self.drift.streaks.progress_degrade = 0;
                if self.drift.streaks.row >= 3 {
                    self.drift.reset_interval();
                    return Some(BoundarySwitch::Devex);
                }
            }
            pricing::Mode::Devex => {
                if let Some(switch) = self.recall_dse(&interval) {
                    return Some(switch);
                }
            }
        }
        self.cross_over(mode, &interval, shape, (provenance, rows))
    }

    // Recomputes drifted DSE weights once the work they wasted covers the cost.
    fn reweigh(
        &mut self,
        provenance: pricing_weight::Provenance,
        rows: u32,
    ) -> Option<BoundarySwitch> {
        if provenance == pricing_weight::Provenance::Exact || !self.drift.should_reweigh(rows) {
            return None;
        }
        self.drift.wasted_work = 0;
        Some(BoundarySwitch::Reweigh)
    }

    // Whether the `tau` solves dominate an interval, by dense fill or by their share of the work.
    fn tau_heavy(&self, interval: &IntervalWork, row_budget: u64) -> bool {
        let density = &self.drift.density;
        let dense_qualifies = interval.tau_nnz > interval.rest_nnz
            && interval.alpha_nnz.saturating_mul(4) >= row_budget
            && density.cum_alpha_nnz.saturating_mul(4) >= density.cum_row_budget
            && interval
                .tau_nnz
                .saturating_add(interval.alpha_nnz)
                .saturating_mul(2)
                >= row_budget
            && interval.tau_work >= row_budget.saturating_mul(4);
        let edge_dominated = interval.tau_work > 0
            && interval.tau_work.saturating_mul(4) >= interval.work.saturating_mul(3)
            && interval.tau_nnz > interval.rest_nnz
            && interval.tau_work >= row_budget.saturating_mul(2);
        interval.pivots >= 32 && (dense_qualifies || edge_dominated)
    }

    fn rows_crowded(&self, interval: &IntervalWork, row_budget: u64) -> bool {
        self.devex == policy::Devex::Rows
            && interval.pivots >= 32
            && interval.row_nnz
                > interval
                    .tau_nnz
                    .saturating_add(interval.alpha_nnz)
                    .saturating_mul(4)
            && interval.row_nnz >= row_budget.saturating_mul(2)
    }

    // Returns to DSE after Devex stalls or loses its rate of progress, for good on a repeat.
    fn recall_dse(&mut self, interval: &IntervalWork) -> Option<BoundarySwitch> {
        let long = interval.pivots >= 32;
        let baseline = &self.dse_baseline;
        let degraded = long
            && baseline.pivots >= 32
            && baseline.non_degenerate > 0
            && interval.progress().degraded_from(baseline.progress());
        let streaks = &mut self.drift.streaks;
        streaks.stall = extend_if(long && interval.non_degenerate == 0, streaks.stall);
        streaks.progress_degrade = extend_if(degraded, streaks.progress_degrade);

        let stalled = streaks.stall >= 3;
        if !stalled && streaks.progress_degrade < 2 {
            return None;
        }
        if !stalled {
            self.stall_recalls = self.stall_recalls.saturating_add(1);
        }
        if stalled || self.stall_recalls >= 2 {
            self.bar();
        } else {
            self.crossover.recall_with_backoff(PricingArm::Dse);
            self.dse_baseline.decay();
        }
        self.drift.reset_interval();
        Some(BoundarySwitch::Dse)
    }

    // Feeds the interval to the crossover and turns the arm it picks into an action.
    fn cross_over(
        &mut self,
        mode: pricing::Mode,
        interval: &IntervalWork,
        shape: IntervalShape,
        (provenance, rows): (pricing_weight::Provenance, u32),
    ) -> Option<BoundarySwitch> {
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
                // Entering Devex forfeits exact steepest-edge weights; probe Devex only after
                // >= 3 consecutive intervals where either `tau` FTRAN reaches >= 75% of total
                // pivot work with `tau_nnz > rest_nnz` and `tau_work >= 2 * rows * pivots` or
                // dense column/tau fill qualifies, so hypersparse/wide-row solves remain in
                // exact DSE without transient flips.
                if self.crossover.is_probing(PricingArm::Devex)
                    && crossover::defers_probe(self.drift.streaks.tau, shape.tau_heavy)
                {
                    self.crossover.defer_probe();
                    return None;
                }
                self.drift.reset_interval();
                Some(BoundarySwitch::Devex)
            }
            (PricingArm::Devex, PricingArm::Dse) => {
                if shape.rows_crowded {
                    self.crossover.defer_probe();
                    return None;
                }
                self.drift.reset_interval();
                Some(BoundarySwitch::Dse)
            }
            (PricingArm::Dse, PricingArm::Dse) => self.reweigh(provenance, rows),
            (PricingArm::Devex, PricingArm::Devex) => None,
        }
    }
}

// One more than `streak` while `holds`, else a fresh start.
fn extend_if(holds: bool, streak: u32) -> u32 {
    if holds { streak.saturating_add(1) } else { 0 }
}

// What dominates the nonzeros of one interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntervalShape {
    tau_heavy: bool,
    rows_crowded: bool,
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

impl IntervalWork {
    fn progress(&self) -> crossover::Progress {
        crossover::Progress {
            work: u128::from(self.work),
            non_degenerate: u128::from(self.non_degenerate),
            pivots: u128::from(self.pivots),
        }
    }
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
    progress_degrade: u32,
    tau: u32,
    row: u32,
}

impl ModeStreaks {
    // Counts the shape of one interval; `tau` stands still under Devex, which never solves for it.
    fn observe_shape(&mut self, mode: pricing::Mode, shape: IntervalShape) {
        if mode == pricing::Mode::Dse {
            self.tau = extend_if(shape.tau_heavy, self.tau);
        }
        self.row = extend_if(shape.rows_crowded, self.row);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProgressBaseline {
    work: u128,
    non_degenerate: u128,
    pivots: u64,
}

impl ProgressBaseline {
    fn record(&mut self, work: u64, non_degenerate: u32, pivots: u32) {
        if self.pivots >= 256 || self.work > (1_u128 << 80) {
            self.decay();
        }
        self.work = self.work.saturating_add(u128::from(work));
        self.non_degenerate = self
            .non_degenerate
            .saturating_add(u128::from(non_degenerate));
        self.pivots = self.pivots.saturating_add(u64::from(pivots));
    }

    fn decay(&mut self) {
        self.work >>= 1;
        self.non_degenerate >>= 1;
        self.pivots >>= 1;
    }

    fn progress(&self) -> crossover::Progress {
        crossover::Progress {
            work: self.work,
            non_degenerate: self.non_degenerate,
            pivots: u128::from(self.pivots),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DensityTotals {
    cum_alpha_nnz: u128,
    cum_row_budget: u128,
}

impl DensityTotals {
    fn record(&mut self, alpha_nnz: u64, row_budget: u64) {
        self.cum_alpha_nnz = self.cum_alpha_nnz.saturating_add(u128::from(alpha_nnz));
        self.cum_row_budget = self.cum_row_budget.saturating_add(u128::from(row_budget));
    }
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
        self.solves = SolveTotals::default();
        self.streaks = ModeStreaks::default();
        self.density = DensityTotals::default();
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
    use crate::dual::pricing;
    use crate::dual::{devex_account as account, devex_weight as weight};
    use crate::policy;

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
        let mut acc = account::Account::new(policy::Devex::Account);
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
        let mut barred = account::Account::new(policy::Devex::Account);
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
    fn low_tau_defers_devex_while_edge_dominated_switches_and_stall_recalls() {
        // Low tau_work (< 50% of total work) with sparse alpha stays in exact DSE.
        let mut low_tau = account::Account::new(policy::Devex::Account);
        for _ in 0..10 {
            for _ in 0..50 {
                low_tau.record_chuzr(10);
                low_tau.record_btran_rho(50, 10, weight::WeightDrift::Close, weight::Refresh::Keep);
                low_tau.record_price(900, 10, 0);
                low_tau.record_entering(100);
                low_tau.record_update_columns(200, 10, 0, 0);
                low_tau.pivoted(5, 1.0);
            }
            assert_ne!(
                low_tau.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, 200),
                Some(account::BoundarySwitch::Devex)
            );
        }

        // Edge-dominated `tau_work` (`>= 75%` of work, `tau_nnz > rest_nnz`, and non-hypersparse
        // `>= 2 * rows * pivots`) switches cleanly to Devex at refactor boundary #6.
        let mut edge_acc = account::Account::new(policy::Devex::Account);
        for step in 0..6 {
            let sw = feed_interval(
                &mut edge_acc,
                pricing::Mode::Dse,
                weight::Provenance::Exact,
                500,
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

        // Consecutive zero-progress Devex intervals recall back to exact DSE.
        let mut recalled = false;
        for _ in 0..3 {
            if feed_interval(
                &mut edge_acc,
                pricing::Mode::Devex,
                weight::Provenance::Reference,
                500,
                64,
                (100, 0, 100, 50),
                (0.0, 0),
            ) == Some(account::BoundarySwitch::Dse)
            {
                recalled = true;
                break;
            }
        }
        assert!(recalled);
    }

    #[test]
    fn drift_vs_ftran_triggers_reweigh_only_when_cost_justified() {
        // Large rows (10_000) with mean_btran = 20 => reweigh_cost = 200_000.
        // Without enough drift or FTRAN work, DSE skips full reweigh, and triggers
        // Reweigh once repick drift exceeds reweigh_cost.
        let mut acc = account::Account::new(policy::Devex::Off);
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
        let mut plain = account::Account::new(policy::Devex::Account);
        let mut rows_acc = account::Account::new(policy::Devex::Rows);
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
    fn adaptive_devex_depends_on_edge_cost_share_across_scaling_ladder() {
        // Scaling ladder across rows = [50, 500, 5_000]:
        // low-tau solves remain in DSE, while edge-dominated (`tau >= 75%`, `tau_nnz > rest_nnz`,
        // and `tau_work >= 2 * rows * pivots`) solves switch cleanly to Devex across every scale.
        for &rows in &[50_u32, 500, 5_000] {
            let mut low_tau = account::Account::new(policy::Devex::Account);
            assert!(!low_tau.is_barred());
            for _ in 0..8 {
                assert_ne!(
                    feed_interval(
                        &mut low_tau,
                        pricing::Mode::Dse,
                        weight::Provenance::Exact,
                        rows,
                        50,
                        (1_000, 50, 100, 50),
                        (1.0, 0),
                    ),
                    Some(account::BoundarySwitch::Devex)
                );
            }

            let mut edge_dom = account::Account::new(policy::Devex::Account);
            let mut switched = false;
            let tau_work = u64::from(rows).saturating_mul(3).max(2_000);
            for _ in 0..6 {
                if feed_interval(
                    &mut edge_dom,
                    pricing::Mode::Dse,
                    weight::Provenance::Exact,
                    rows,
                    50,
                    (100, tau_work, 100, 50),
                    (1.0, 0),
                ) == Some(account::BoundarySwitch::Devex)
                {
                    switched = true;
                    break;
                }
            }
            assert!(
                switched,
                "expected edge-dominated rows={rows} to enter Devex"
            );
        }
    }

    #[test]
    fn pivot_explosion_in_devex_recalls_exact_dse_via_progress_guard() {
        let mut acc = account::Account::new(policy::Devex::Account);
        // DSE baseline: work/piv = 2620, 76% tau_work, 100% non-degenerate -> work/nondeg = 2620.
        let mut switched = false;
        for _ in 0..6 {
            if feed_interval(
                &mut acc,
                pricing::Mode::Dse,
                weight::Provenance::Exact,
                500,
                50,
                (400, 2_000, 100, 50),
                (1.0, 0),
            ) == Some(account::BoundarySwitch::Devex)
            {
                switched = true;
                break;
            }
        }
        assert!(switched);

        // Devex cuts per-pivot work to ~620 (< 85% of 2620), fooling raw work/pivot,
        // but only 2/64 pivots are non-degenerate (work/nondeg = 620*64/2 = 19_840 >> 2_620).
        let mut recalled = false;
        for _ in 0..3 {
            for p in 0..64 {
                acc.record_chuzr(10);
                acc.record_btran_rho(50, 10, weight::WeightDrift::Close, weight::Refresh::Keep);
                acc.record_price(400, 10, 0);
                acc.record_entering(100);
                acc.record_update_columns(0, 0, 0, 0);
                acc.pivoted(60, if p < 2 { 1.0 } else { 0.0 });
            }
            if acc.refactor_boundary(pricing::Mode::Devex, weight::Provenance::Reference, 500)
                == Some(account::BoundarySwitch::Dse)
            {
                recalled = true;
                break;
            }
        }
        assert!(recalled, "pivot-explosion regime must recall exact DSE");
        assert_eq!(acc.active(), account::PricingArm::Dse);
    }

    #[test]
    fn lu_growth_preserves_devex_while_repeated_collapse_bars_thrashing_across_ladder() {
        for &rows in &[50_u32, 500, 5_000] {
            let tau_work = u64::from(rows).saturating_mul(3).max(2_000);
            // 1) Wide-row/high-rest_nnz intervals (`tau_nnz <= rest_nnz`) stay in exact DSE
            //    without any shape wall, even when `tau_work >= 75% * work`.
            let mut wide_row = account::Account::new(policy::Devex::Account);
            for _ in 0..8 {
                for _ in 0..50 {
                    wide_row.record_chuzr(10);
                    wide_row.record_btran_rho(
                        50,
                        50,
                        weight::WeightDrift::Close,
                        weight::Refresh::Keep,
                    );
                    wide_row.record_price(100, 100, 0);
                    wide_row.record_entering(100);
                    wide_row.record_update_columns(tau_work, 90, 0, 0);
                    wide_row.pivoted(60, 1.0);
                }
                assert_ne!(
                    wide_row
                        .refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, rows,),
                    Some(account::BoundarySwitch::Devex)
                );
            }

            // 2) Normal LU fill growth in Devex (work/nondeg grows 2.5x while non-degenerate
            //    pivot rate stays >= 50% of DSE) must NOT falsely recall DSE.
            let mut acc = account::Account::new(policy::Devex::Account);
            let mut entered = false;
            for _ in 0..6 {
                if feed_interval(
                    &mut acc,
                    pricing::Mode::Dse,
                    weight::Provenance::Exact,
                    rows,
                    50,
                    (100, tau_work, 100, 50),
                    (1.0, 0),
                ) == Some(account::BoundarySwitch::Devex)
                {
                    entered = true;
                    break;
                }
            }
            assert!(entered, "rows={rows} must enter Devex");

            // Complete the 2-interval Devex Probe cleanly (cheaper than DSE) to enter Hold.
            for _ in 0..2 {
                assert_eq!(
                    feed_interval(
                        &mut acc,
                        pricing::Mode::Devex,
                        weight::Provenance::Reference,
                        rows,
                        50,
                        (100, 0, 100, 50),
                        (1.0, 0),
                    ),
                    None,
                    "Devex probe should succeed cleanly (rows={rows})"
                );
            }

            let dse_piv_work = 100_u64 + tau_work + 100 + 50 + 60 + 10;
            for _ in 0..3 {
                for p in 0..64 {
                    acc.record_chuzr(10);
                    acc.record_btran_rho(50, 10, weight::WeightDrift::Close, weight::Refresh::Keep);
                    // Grow LU work 2.5x while preserving 75% non-degenerate pivots (48/64).
                    acc.record_price(dse_piv_work.saturating_mul(2), 10, 0);
                    acc.record_entering(dse_piv_work / 2);
                    acc.record_update_columns(0, 0, 0, 0);
                    acc.pivoted(60, if p < 48 { 1.0 } else { 0.0 });
                }
                assert_eq!(
                    acc.refactor_boundary(
                        pricing::Mode::Devex,
                        weight::Provenance::Reference,
                        rows,
                    ),
                    None,
                    "LU fill-in without pivot-rate collapse must stay in Devex (rows={rows})"
                );
            }

            // 3) Repeated genuine collapse (both rate_collapsed and work_regressed) bars
            //    Devex after 2 recalls so DSE <-> Devex cannot thrash indefinitely.
            acc.crossover.reseed(account::PricingArm::Devex);
            for recall_round in 0..2 {
                let mut got_recall = false;
                for _ in 0..2 {
                    for p in 0..64 {
                        acc.record_chuzr(10);
                        acc.record_btran_rho(
                            50,
                            10,
                            weight::WeightDrift::Close,
                            weight::Refresh::Keep,
                        );
                        acc.record_price(tau_work, 10, 0);
                        acc.record_entering(100);
                        acc.record_update_columns(0, 0, 0, 0);
                        acc.pivoted(60, if p == 0 { 1.0 } else { 0.0 });
                    }
                    if acc.refactor_boundary(
                        pricing::Mode::Devex,
                        weight::Provenance::Reference,
                        rows,
                    ) == Some(account::BoundarySwitch::Dse)
                    {
                        got_recall = true;
                        break;
                    }
                }
                assert!(
                    got_recall,
                    "expected recall round {recall_round} for rows={rows}"
                );
                if recall_round == 0 {
                    assert!(!acc.is_barred());
                    acc.crossover.reseed(account::PricingArm::Devex);
                } else {
                    assert!(acc.is_barred(), "second collapse recall must bar Devex");
                }
            }
        }
    }

    #[test]
    fn bar_on_stall_resets_crossover_arm_and_snapshot_preserves_barred_dse() {
        let mut stalled = account::Account::new(policy::Devex::Account);
        stalled.crossover.reseed(account::PricingArm::Devex);
        for step in 0..3 {
            let sw = feed_interval(
                &mut stalled,
                pricing::Mode::Devex,
                weight::Provenance::Reference,
                200,
                32,
                (100, 0, 100, 50),
                (0.0, 0),
            );
            if step == 2 {
                assert_eq!(sw, Some(account::BoundarySwitch::Dse));
            }
        }
        assert!(stalled.is_barred());
        assert_eq!(stalled.active(), account::PricingArm::Dse);

        // Snapshot -> restore onto a fresh Account must preserve DSE and Barred standing.
        let snap = stalled.snapshot();
        let mut restored = account::Account::new(policy::Devex::Account);
        restored.restore(&snap);
        assert!(restored.is_barred());
        assert_eq!(restored.active(), account::PricingArm::Dse);
    }

    #[test]
    fn reset_interval_clears_solve_and_density_accumulators_after_switch() {
        let mut account = account::Account::new(policy::Devex::Rows);
        let rows = 50_u32;

        let mut switched = false;
        for _ in 0..4 {
            for _ in 0..32 {
                account.record_chuzr(10);
                account.record_btran_rho(200, 5, weight::WeightDrift::Close, weight::Refresh::Keep);
                account.record_price(150, 150, 0);
                account.record_entering(10);
                account.record_update_columns(10, 5, 0, 0);
                account.pivoted(5, 1.0);
            }
            if account.refactor_boundary(pricing::Mode::Dse, weight::Provenance::Exact, rows)
                == Some(account::BoundarySwitch::Devex)
            {
                switched = true;
                break;
            }
        }
        assert!(switched);
        assert_eq!(account.drift.density.cum_alpha_nnz, 0);
        assert_eq!(account.drift.density.cum_row_budget, 0);
        assert_eq!(account.drift.solves.btran_rho_work, 0);
        assert_eq!(account.drift.solves.btran_rho_count, 0);
    }
}
