//! Dual Devex reference weights, reference framework, and adaptive DSE/Devex switching.
//!
//! Exact DSE weights are reinterpreted as Devex weights over the logicals framework when switching;
//! a framework restart writes only variables that changed places (reset factor 16 by measurement).
//! Adaptive switching uses empirical `tau` FTRAN cost share (`tau_work >= 75% * work` with
//! `tau_nnz > rest_nnz` and `tau_work >= 2 * rows * pivots`) alongside dense-fill qualification
//! without matrix shape walls, and recalls exact DSE only when both Devex non-degenerate pivot
//! rate and progress per work unit collapse.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Achim Koberstein (2008). Progress in the dual simplex algorithm for solving large scale LP problems. Computational Optimization and Applications 41(2):185-204.

use crate::dual::pricing;
use crate::index::{self, Key as _};
use crate::sparse::scattered;
use crate::state::partition;
use crate::{session, slot};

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
        (weight, leaving): (f64, slot::Var),
        partition: &partition::Partition,
        row: &scattered::Scattered<slot::Var>,
        (factor, rows): (f64, u32),
    ) -> Result<Check, session::InvariantError> {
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
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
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
    members: index::Vec<slot::Var, Membership>,
    departed: Vec<slot::Var>,
    entered: Vec<slot::Var>,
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
                self.departed.push(slot::Var::from_slot(slot));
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
    ) -> Result<u64, session::InvariantError> {
        if self.state == State::Started && self.members.count() == variables {
            let written = self.restart(partition)?;
            #[cfg(debug_assertions)]
            for (var, &member) in self.members.iter() {
                let basic = partition.is_basic(var)?;
                if (member == Membership::Basic) != basic || (member == Membership::Departed) {
                    return Err(session::InvariantError {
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
            *self.members.get_mut(var).ok_or(session::InvariantError {
                at: "framework::start",
            })? = Membership::Basic;
            written = written.saturating_add(1);
        }
        self.state = State::Started;
        Ok(written)
    }

    fn restart(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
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
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        if self.state == State::Stale {
            return Ok(());
        }
        let missing = session::InvariantError {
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
        leaving: slot::Var,
        row: &scattered::Scattered<slot::Var>,
    ) -> Result<(f64, usize), session::InvariantError> {
        let missing = session::InvariantError {
            at: "framework::reference",
        };
        let outside = |var| -> Result<bool, session::InvariantError> {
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
                if alpha != 0.0 && !outside(slot::Var::from_slot(slot))? {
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
    use super as devex;
    use crate::index::Key as _;
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::partition;

    // Two structurals and two logicals; ρ_r over the logicals is what exact weights measure.
    fn row(entries: &[(u32, f64)]) -> scattered::Scattered<slot::Var> {
        let mut row = scattered::Scattered::new(4);
        for &(slot, value) in entries {
            row.add(slot::Var::from_slot(slot), value, scattered::Mode::Sparse)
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
        let (reference, read) = framework.reference(slot::Var::from_slot(1), &long).unwrap();
        assert_eq!((reference, read), (4.0, 2));

        let short = row(&[(3, 2.0)]);
        let (reference, read) = framework
            .reference(slot::Var::from_slot(2), &short)
            .unwrap();
        assert_eq!((reference, read), (5.0, 1));
    }

    #[test]
    fn a_lost_framework_is_stale_and_ignores_exchanges() {
        let mut framework = devex::Framework::new();
        assert!(framework.is_stale());
        framework
            .exchange(slot::Var::from_slot(0), slot::Var::from_slot(1))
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
                slot::Position::from_slot(0),
                slot::Var::from_slot(0),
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
            .reference(slot::Var::from_slot(0), &row(&[(2, 3.0)]))
            .unwrap();
        assert_eq!(reference, 1.0);
    }
}

/// Empirical DSE vs. Devex crossover controller evaluated at refactorisation boundaries.
///
/// Accumulates deterministic `(btran_rho + ftran_work + price_scan + chuzr_scan +
/// btran_tau_work + weight_resets)` work and non-degenerate dual progress per refactorisation interval, feeds [`crate::session::basis::crossover::Crossover`]
/// at refactorisation boundaries when at least one pivot occurred, and triggers exact DSE
/// weight recomputation from the drift-vs-FTRAN cost ratio.
pub(crate) mod account {
    use crate::dual::devex::weight as pricing_weight;
    use crate::dual::pricing;
    use crate::policy;
    use crate::session::basis::crossover;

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
                policy::Devex::Off | policy::Devex::Account | policy::Devex::Rows => {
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
                dse_baseline: ProgressBaseline::default(),
                stall_recalls: 0,
            }
        }

        pub(crate) fn seed_devex(&mut self) {
            if matches!(self.devex, policy::Devex::Account | policy::Devex::Rows)
                && self.standing == Standing::Active
            {
                self.crossover.reseed(PricingArm::Devex);
                self.interval = IntervalWork::default();
                self.drift.reset_interval();
            }
        }

        pub(crate) fn bar(&mut self) {
            self.standing = Standing::Barred;
            if matches!(self.devex, policy::Devex::Account | policy::Devex::Rows) {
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
            if !matches!(self.devex, policy::Devex::Account | policy::Devex::Rows)
                || self.is_barred()
            {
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
            self.drift.solves.btran_rho_work =
                self.drift.solves.btran_rho_work.saturating_add(touched);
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

            if gain.is_finite() && gain > policy::DUAL_FEASIBILITY {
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

            if !matches!(self.devex, policy::Devex::Account | policy::Devex::Rows)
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

            if mode == pricing::Mode::Dse {
                self.dse_baseline
                    .record(interval.work, interval.non_degenerate, interval.pivots);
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
            let dense_qualifies = interval.tau_nnz > interval.rest_nnz
                && interval.alpha_nnz.saturating_mul(4) >= row_budget
                && self.drift.density.cum_alpha_nnz.saturating_mul(4)
                    >= self.drift.density.cum_row_budget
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
            let qualifies = interval.pivots >= 32 && (dense_qualifies || edge_dominated);
            let rows_crowded = self.devex == policy::Devex::Rows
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
                if interval.non_degenerate == 0 && interval.pivots >= 32 {
                    self.drift.streaks.stall = self.drift.streaks.stall.saturating_add(1);
                } else {
                    self.drift.streaks.stall = 0;
                }

                let progress_degraded = interval.pivots >= 32
                    && self.dse_baseline.pivots >= 32
                    && self.dse_baseline.non_degenerate > 0
                    && {
                        let devex_work = u128::from(interval.work);
                        let devex_nondeg = u128::from(interval.non_degenerate);
                        let devex_pivots = u128::from(interval.pivots);
                        let dse_pivots = u128::from(self.dse_baseline.pivots);
                        let rate_collapsed =
                            devex_nondeg.saturating_mul(dse_pivots).saturating_mul(2)
                                < self
                                    .dse_baseline
                                    .non_degenerate
                                    .saturating_mul(devex_pivots);
                        let work_regressed = devex_work
                            .saturating_mul(self.dse_baseline.non_degenerate)
                            > self
                                .dse_baseline
                                .work
                                .saturating_mul(devex_nondeg.max(1))
                                .saturating_mul(2);
                        rate_collapsed && work_regressed
                    };
                if progress_degraded {
                    self.drift.streaks.progress_degrade =
                        self.drift.streaks.progress_degrade.saturating_add(1);
                } else {
                    self.drift.streaks.progress_degrade = 0;
                }

                if self.drift.streaks.stall >= 3 {
                    self.bar();
                    self.drift.reset_interval();
                    return Some(BoundarySwitch::Dse);
                }
                if self.drift.streaks.progress_degrade >= 2 {
                    self.stall_recalls = self.stall_recalls.saturating_add(1);
                    if self.stall_recalls >= 2 {
                        self.bar();
                        self.drift.reset_interval();
                        return Some(BoundarySwitch::Dse);
                    }
                    self.crossover.recall_with_backoff(PricingArm::Dse);
                    self.dse_baseline.decay();
                    self.drift.reset_interval();
                    return Some(BoundarySwitch::Dse);
                }
            } else {
                self.drift.streaks.stall = 0;
                self.drift.streaks.progress_degrade = 0;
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
                    // Entering Devex forfeits exact steepest-edge weights; probe Devex only after
                    // >= 3 consecutive intervals where either `tau` FTRAN reaches >= 75% of total
                    // pivot work with `tau_nnz > rest_nnz` and `tau_work >= 2 * rows * pivots` or
                    // dense column/tau fill qualifies, so hypersparse/wide-row solves remain in
                    // exact DSE without transient flips.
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
        progress_degrade: u32,
        tau: u32,
        row: u32,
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
        use crate::dual::devex::{account, weight};
        use crate::dual::pricing;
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
                    low_tau.record_btran_rho(
                        50,
                        10,
                        weight::WeightDrift::Close,
                        weight::Refresh::Keep,
                    );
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
                        wide_row.refactor_boundary(
                            pricing::Mode::Dse,
                            weight::Provenance::Exact,
                            rows,
                        ),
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
                        acc.record_btran_rho(
                            50,
                            10,
                            weight::WeightDrift::Close,
                            weight::Refresh::Keep,
                        );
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
                    account.record_btran_rho(
                        200,
                        5,
                        weight::WeightDrift::Close,
                        weight::Refresh::Keep,
                    );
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
}

/// Dual steepest-edge weights and updates and dual Devex updates.
///
/// Refreshes the leaving row's steepest-edge weight to ‖ρ_r‖² between BTRAN and PRICE (leaving Devex reference weights alone) and signals a CHUZR repick when carried weight was below `0.25 · ‖ρ_r‖²`; provenance so reference weights never pass as exact; divides before squaring in both updates (`w_i + κ_i(κ_i w_r − 2τ_i)`, `(w_r/α_rq)/α_rq`, and `κ_i(κ_i w_r)` under Devex) to avoid spurious overflow/underflow and cancellation; writes every weight through the one finite clamp so non-finite values reset to 1 instead of reaching the floor; initial recompute bounded by `DSE_INIT_WORK_BUDGET`, retaining any already-computed prefix norms on budget exhaustion.
///
/// # References
///
/// - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
/// - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
pub(crate) mod weight {
    use std::ops::Range;

    use super as devex;
    use crate::basis::{inverse, maintenance, workspace};
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::dual::pricing::tally;
    use crate::index::{self, Key as _};
    use crate::policy;
    use crate::session::{self, basis};
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::partition;

    // Dual steepest-edge weights per basis position, which depend on B alone, so bound changes
    // leave them exact; whether pivots update them as steepest-edge or Devex weights and the
    // framework the latter are measured in, where they came from, and whether a recall has left
    // them due to be weighed afresh. Every Devex pivot makes them reference weights. They only steer
    // CHUZR: no bound or certificate reads them, and `edge_weight` shows them only while they are
    // exact.
    /// Outcome of work-budgeted exact steepest-edge initialization (`Weights::reweigh_within_budget`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum ReweighOutcome {
        Complete(iteration::Work),
        BudgetExhausted(iteration::Work),
    }

    #[derive(Debug, PartialEq)]
    pub(crate) struct Weights {
        values: index::Vec<slot::Position, f64>,
        devex: devex::Devex,
        provenance: Provenance,
        pending: Pending,
        keys: Keys,
        tally: tally::Tally,
    }

    impl Weights {
        // The entries a copy of the weights writes: one per row position.
        pub(crate) fn footprint(&self) -> u64 {
            counter::copied([self.values.len()])
        }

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

        pub(crate) fn get(&self, position: slot::Position) -> Result<f64, session::InvariantError> {
            self.values
                .get(position)
                .copied()
                .ok_or(session::InvariantError { at: "weights::get" })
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
            position: slot::Position,
            partition: &partition::Partition,
            row: &scattered::Scattered<slot::Var>,
            factor: f64,
        ) -> Result<u64, session::InvariantError> {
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

        pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64, u64) {
            self.tally.take_clock_work_deltas()
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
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
            position: slot::Position,
            rho: &scattered::Scattered<slot::Row>,
            tolerances: policy::PricingPolicy,
        ) -> Result<(Refresh, WeightDrift), session::InvariantError> {
            let carried = self
                .values
                .get(position)
                .copied()
                .ok_or(session::InvariantError {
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
                *self
                    .values
                    .get_mut(position)
                    .ok_or(session::InvariantError {
                        at: "weights::refresh",
                    })? = refreshed;
                if exact.is_finite()
                    && carried < policy::WEIGHT_REPICK_RATIO * exact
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
            tolerances: policy::PricingPolicy,
        ) -> Result<iteration::Work, session::InvariantError> {
            if std::mem::take(&mut self.pending) == Pending::Reweigh {
                return match self.reweigh_within_budget(
                    0..self.count(),
                    inverse,
                    workspace,
                    tolerances.dse_weight_floor,
                    None,
                )? {
                    ReweighOutcome::Complete(work) | ReweighOutcome::BudgetExhausted(work) => {
                        Ok(work)
                    }
                };
            }
            Ok(iteration::Work::NONE)
        }

        // `leaving` gave its place to `entering` at a pivot under Devex weights.
        pub(crate) fn exchanged(
            &mut self,
            leaving: slot::Var,
            entering: slot::Var,
        ) -> Result<(), session::InvariantError> {
            self.devex.exchanged(leaving, entering)
        }

        // A repaired factor's position; the basis changed other than by a pivot.
        pub(crate) fn reset(
            &mut self,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            self.devex.lose();
            *self
                .values
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "weights::reset",
                })? = 1.0;
            Ok(())
        }

        // A new position, after every other.
        pub(crate) fn append(&mut self, weight: f64) -> slot::Position {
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

        pub(crate) fn reweigh(
            &mut self,
            slots: Range<u32>,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<iteration::Work, session::InvariantError> {
            match self.reweigh_within_budget(slots, inverse, workspace, floor, None)? {
                ReweighOutcome::Complete(work) | ReweighOutcome::BudgetExhausted(work) => Ok(work),
            }
        }

        // w_i = ‖e_iᵀB⁻¹‖², one BTRAN per position within an optional BTRAN work budget.
        pub(crate) fn reweigh_within_budget(
            &mut self,
            slots: Range<u32>,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
            work_budget: Option<u64>,
        ) -> Result<ReweighOutcome, session::InvariantError> {
            let total_rows = slots.end.saturating_sub(slots.start);
            if total_rows == 0 {
                return Ok(ReweighOutcome::Complete(iteration::Work::NONE));
            }
            if let Some(budget) = work_budget
                && policy::estimated_dse_init_work(total_rows, inverse.factor_nonzeros()) > budget
            {
                return Ok(ReweighOutcome::BudgetExhausted(iteration::Work::NONE));
            }

            let is_full = slots.start == 0 && slots.end == self.count();
            let mut spent = 0_u64;
            let mut done = 0_u32;
            for slot in slots.clone() {
                if let Some(budget) = work_budget
                    && spent >= budget
                {
                    self.provenance = Provenance::Unweighed;
                    self.pending = Pending::Nothing;
                    self.keys = Keys::Outdated;
                    self.devex.adopt(Provenance::Unweighed, self.count());
                    return Ok(ReweighOutcome::BudgetExhausted(iteration::Work::reweigh(
                        done,
                    )));
                }
                self.weigh(slot::Position::from_slot(slot), inverse, workspace, floor)?;
                done = done.saturating_add(1);
                spent = spent.saturating_add(
                    inverse
                        .last_touched()
                        .saturating_add(policy::DSE_INIT_CALL_OVERHEAD),
                );
            }

            self.keys = Keys::Outdated;
            if is_full {
                self.provenance = Provenance::Exact;
                self.devex.adopt(self.provenance, self.count());
            }
            Ok(ReweighOutcome::Complete(iteration::Work::reweigh(done)))
        }

        // The listed positions only, one BTRAN each, leaving where the weights came from as it was:
        // the positions a load's carried weights name as no longer estimating their norms.
        pub(crate) fn reweigh_listed(
            &mut self,
            positions: &[slot::Position],
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<iteration::Work, session::InvariantError> {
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
        ) -> Result<(), session::InvariantError> {
            if weights.len() != self.values().len() {
                return Err(session::InvariantError {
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
            column: &scattered::Scattered<slot::Position>,
            tau: &scattered::Scattered<slot::Position>,
            tolerances: policy::PricingPolicy,
        ) -> Result<(), session::InvariantError> {
            let clamp = tally::Clamp::new(tolerances.dse_weight_floor);
            if self.mode() == pricing::Mode::Devex {
                self.provenance = Provenance::Reference;
                self.tally.devex_pivot();
                return update.devex(&mut self.values, column, clamp, &mut self.tally);
            }
            update.carried(&mut self.values, column, tau, clamp, &mut self.tally)
        }

        fn norm_squared(rho: &scattered::Scattered<slot::Row>) -> f64 {
            rho.entries().map(|(_, value)| value * value).sum::<f64>()
        }

        fn weigh(
            &mut self,
            position: slot::Position,
            inverse: &mut inverse::Inverse,
            workspace: &mut workspace::Workspace,
            floor: f64,
        ) -> Result<(), session::InvariantError> {
            workspace.btran_unit(inverse, position)?;

            let weight = Weights::norm_squared(workspace.rho());
            let clamped = tally::Clamp::new(floor).weight(weight, &mut self.tally);
            *self
                .values
                .get_mut(position)
                .ok_or(session::InvariantError {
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
        leaving: slot::Position,
        pivot: f64,
    }

    impl Update {
        pub(crate) fn new(leaving: slot::Position, pivot: f64) -> Update {
            Update { leaving, pivot }
        }

        // w_i + κ_i(κ_i·w_r − 2τ_i) and (w_r/α_rq)/α_rq, dividing before squaring so extreme
        // magnitudes do not overflow or underflow spuriously and cancelling the two update terms
        // before adding w_i. Each write goes through the clamp so every weight stays finite and in
        // range and a NaN never reaches the floor.
        fn use_dense_path(column: &scattered::Scattered<slot::Position>, rows: usize) -> bool {
            column.pattern() == scattered::Pattern::Tidy
                && (column.tracking() == scattered::Index::Lost
                    || column.count().saturating_mul(2) > rows)
        }

        #[inline]
        fn carried_entry(&self, row: f64, weight: f64, alpha: f64, tau: f64) -> f64 {
            let kappa = alpha / self.pivot;
            weight + kappa * (kappa * row - 2.0 * tau)
        }

        #[inline]
        fn devex_entry(&self, row: f64, weight: f64, alpha: f64) -> f64 {
            let kappa = alpha / self.pivot;
            let candidate = kappa * (kappa * row);
            if candidate.is_finite() {
                weight.max(candidate)
            } else {
                candidate
            }
        }

        #[inline]
        fn write_entry(
            weight: &mut f64,
            updated: f64,
            clamp: tally::Clamp,
            tally: &mut tally::Tally,
        ) {
            tally.updated(updated, clamp.floor());
            *weight = clamp.weight(updated, tally);
        }

        fn carried(
            &self,
            weights: &mut index::Vec<slot::Position, f64>,
            column: &scattered::Scattered<slot::Position>,
            tau: &scattered::Scattered<slot::Position>,
            clamp: tally::Clamp,
            tally: &mut tally::Tally,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "update::carried",
            };
            let row = *weights.get(self.leaving).ok_or(missing)?;
            let rows = weights.values().len();

            if Self::use_dense_path(column, rows) {
                let leaving_slot = self.leaving.slot();
                let col_values = column.values().get(..rows).ok_or(missing)?;
                let tau_values = tau.values().get(..rows).ok_or(missing)?;
                let weight_values = weights.values_mut();
                for (slot, ((weight, &alpha), &tau_value)) in weight_values
                    .iter_mut()
                    .zip(col_values)
                    .zip(tau_values)
                    .enumerate()
                {
                    if alpha != 0.0 && slot != leaving_slot {
                        let updated = self.carried_entry(row, *weight, alpha, tau_value);
                        Self::write_entry(weight, updated, clamp, tally);
                    }
                }
            } else {
                for (position, alpha) in column.entries() {
                    if position == self.leaving {
                        continue;
                    }

                    let tau_value = tau.value(position).ok_or(missing)?;
                    let weight = weights.get_mut(position).ok_or(missing)?;
                    let updated = self.carried_entry(row, *weight, alpha, tau_value);
                    Self::write_entry(weight, updated, clamp, tally);
                }
            }

            let updated = (row / self.pivot) / self.pivot;
            Self::write_entry(
                weights.get_mut(self.leaving).ok_or(missing)?,
                updated,
                clamp,
                tally,
            );
            Ok(())
        }

        // The Devex reference weights: max(w_i, κ_i(κ_i·w_r)) and max((w_r/α_rq)/α_rq, 1), the bound
        // the carried form's last term sets with the weight in place of the norm, so no τ is read.
        // Each goes through the clamp, so a weight stays finite and a NaN cannot reach the floor.
        fn devex(
            &self,
            weights: &mut index::Vec<slot::Position, f64>,
            column: &scattered::Scattered<slot::Position>,
            clamp: tally::Clamp,
            tally: &mut tally::Tally,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "update::devex",
            };
            let row = *weights.get(self.leaving).ok_or(missing)?;
            let rows = weights.values().len();

            if Self::use_dense_path(column, rows) {
                let leaving_slot = self.leaving.slot();
                let col_values = column.values().get(..rows).ok_or(missing)?;
                let weight_values = weights.values_mut();
                for (slot, (weight, &alpha)) in weight_values.iter_mut().zip(col_values).enumerate()
                {
                    if alpha != 0.0 && slot != leaving_slot {
                        let updated = self.devex_entry(row, *weight, alpha);
                        Self::write_entry(weight, updated, clamp, tally);
                    }
                }
            } else {
                for (position, alpha) in column.entries() {
                    if position == self.leaving {
                        continue;
                    }

                    let weight = weights.get_mut(position).ok_or(missing)?;
                    let updated = self.devex_entry(row, *weight, alpha);
                    Self::write_entry(weight, updated, clamp, tally);
                }
            }

            let leaving = (row / self.pivot) / self.pivot;
            let updated = if leaving.is_finite() {
                leaving.max(1.0)
            } else {
                leaving
            };
            Self::write_entry(
                weights.get_mut(self.leaving).ok_or(missing)?,
                updated,
                clamp,
                tally,
            );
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

    impl From<Provenance> for maintenance::WeightTag {
        fn from(provenance: Provenance) -> maintenance::WeightTag {
            match provenance {
                Provenance::Exact => maintenance::WeightTag::Exact,
                Provenance::Unweighed => maintenance::WeightTag::Unweighed,
                Provenance::Reference => maintenance::WeightTag::Reference,
            }
        }
    }

    impl From<maintenance::WeightTag> for Provenance {
        fn from(tag: maintenance::WeightTag) -> Provenance {
            match tag {
                maintenance::WeightTag::Exact => Provenance::Exact,
                maintenance::WeightTag::Unweighed => Provenance::Unweighed,
                maintenance::WeightTag::Reference => Provenance::Reference,
            }
        }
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
        use crate::counter::diagnostics as counter_diag;
        use crate::dual::devex::weight;
        use crate::dual::pricing::{self, tally};
        use crate::index::Key as _;
        use crate::policy;
        use crate::session::basis;
        use crate::slot;
        use crate::sparse::scattered;

        fn column(entries: &[(u32, f64)]) -> scattered::Scattered<slot::Position> {
            let mut column = scattered::Scattered::new(4);
            for &(slot, value) in entries {
                column
                    .add(
                        slot::Position::from_slot(slot),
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
            let tolerances = policy::PricingPolicy::default();
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
            let pivot = slot::Position::from_slot(0);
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
            let tolerances = policy::PricingPolicy::default();
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Dse);
            let pivot = slot::Position::from_slot(0);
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
            let tolerances = policy::PricingPolicy::default();
            let mut weights = weight::Weights::new((4, 0), pricing::Mode::Devex);
            let exact = (weights.values().to_vec(), weights.provenance());
            weights
                .update(
                    weight::Update::new(slot::Position::from_slot(0), 0.5),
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

        fn diagnostics(weights: &mut weight::Weights) -> counter_diag::Diagnostics {
            let mut diagnostics = counter_diag::Diagnostics::default();
            weights.drain_into(&mut diagnostics);
            diagnostics
        }

        // Dividing before squaring and factoring κ_i avoids spurious overflow and underflow when alpha,
        // pivot, row weight and tau carry extreme magnitudes that cancel or balance.
        #[test]
        fn carried_update_divides_before_squaring_and_avoids_spurious_overflow_or_underflow() {
            let tolerances = policy::PricingPolicy::default();
            let pivot = slot::Position::from_slot(0);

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
            let tolerances = policy::PricingPolicy::default();
            let floor = tolerances.dse_weight_floor;
            let pivot = slot::Position::from_slot(0);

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
            assert_eq!(weights.values(), &[2.0, 1.0, policy::WEIGHT_CEILING, 1.0]);
            let diag = diagnostics(&mut weights);
            assert_eq!(
                (
                    diag.pricing.nan_weights,
                    diag.pricing.infinite_weights,
                    diag.pricing.above_ceiling,
                    diag.pricing.non_finite_reset,
                    diag.pricing.clamped,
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
                        w.is_finite() && (floor..=policy::WEIGHT_CEILING).contains(&w),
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
                (
                    diag.pricing.floor_binds,
                    diag.pricing.clamped,
                    diag.pricing.non_finite_reset
                ),
                (1, 1, 0)
            );
        }

        // Devex updates divide before squaring as well and never leave a non-finite weight.
        #[test]
        fn devex_update_divides_before_squaring_and_stays_finite_on_extremes() {
            let tolerances = policy::PricingPolicy::default();
            let floor = tolerances.dse_weight_floor;
            let pivot = slot::Position::from_slot(0);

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
                        w.is_finite() && (floor..=policy::WEIGHT_CEILING).contains(&w),
                        "devex tiny pivot {tiny:e} left out-of-range weight {w}"
                    );
                }
            }
        }

        // Exhaustive deterministic sweep over extreme magnitudes for both DSE and Devex updates: every
        // resulting weight is finite and within [floor, WEIGHT_CEILING].
        #[test]
        fn carried_and_devex_updates_always_produce_finite_in_range_weights() {
            let tolerances = policy::PricingPolicy::default();
            let floor = tolerances.dse_weight_floor;
            let pivot = slot::Position::from_slot(0);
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
                                            && (floor..=policy::WEIGHT_CEILING).contains(&w),
                                        "mode={mode:?} row={row:e} piv={piv:e} a={a:e} t={t:e} -> {w}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // The default pricing tolerances with another weight floor.
        fn floored(floor: f64) -> policy::PricingPolicy {
            policy::PricingPolicy {
                dse_weight_floor: floor,
                ..policy::PricingPolicy::default()
            }
        }

        #[test]
        fn the_clamp_sends_non_finite_values_to_one_and_finite_ones_to_its_range() {
            let clamp = tally::Clamp::new(1e-4);
            let mut tally = tally::Tally::default();

            assert_eq!(clamp.weight(f64::NAN, &mut tally), 1.0);
            assert_eq!(clamp.weight(f64::NEG_INFINITY, &mut tally), 1.0);
            assert_eq!(clamp.weight(0.0, &mut tally), 1e-4);
            assert_eq!(clamp.weight(f64::MAX, &mut tally), policy::WEIGHT_CEILING);
            assert_eq!(clamp.weight(3.5, &mut tally), 3.5);

            let mut diagnostics = counter_diag::Diagnostics::default();
            tally.drain_into(&mut diagnostics);
            assert_eq!(
                (
                    diagnostics.pricing.non_finite_reset,
                    diagnostics.pricing.clamped
                ),
                (2, 2)
            );

            for bad in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
                let sanitized = tally::Clamp::new(bad);
                assert_eq!(sanitized.floor(), policy::DSE_WEIGHT_FLOOR);
                assert_eq!(sanitized.weight(0.0, &mut tally), policy::DSE_WEIGHT_FLOOR);
                assert_eq!(sanitized.weight(f64::NAN, &mut tally), 1.0);
            }
            let capped = tally::Clamp::new(f64::MAX);
            assert_eq!(capped.floor(), policy::WEIGHT_CEILING);
            assert_eq!(capped.weight(0.0, &mut tally), policy::WEIGHT_CEILING);
            assert_eq!(capped.weight(f64::NAN, &mut tally), policy::WEIGHT_CEILING);
        }

        #[test]
        fn an_estimate_names_the_direction_of_a_large_error() {
            assert_eq!(
                tally::Estimate::of(0.5, 1.0, floored(1e-4)),
                tally::Estimate::Low
            );
            assert_eq!(
                tally::Estimate::of(0.51, 1.0, floored(1e-4)),
                tally::Estimate::Close
            );
            assert_eq!(
                tally::Estimate::of(16.9, 1.0, floored(1e-4)),
                tally::Estimate::Close
            );
            assert_eq!(
                tally::Estimate::of(17.0, 1.0, floored(1e-4)),
                tally::Estimate::High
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

        fn rho(entries: &[(u32, f64)]) -> scattered::Scattered<slot::Row> {
            let mut vector = scattered::Scattered::new(4);
            for &(slot, value) in entries {
                vector
                    .add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
                    .unwrap();
            }
            vector
        }

        // Under steepest edge, refresh writes the clamped exact ‖ρ_r‖² back over a drifted carried weight
        // and guards extreme or non-finite norms; under Devex, the weight is a reference weight and stays.
        #[test]
        fn refresh_writes_back_clamped_exact_norm_under_dse_and_leaves_devex_alone() {
            let tolerances = floored(1e-4);
            let pos0 = slot::Position::from_slot(0);
            let pos1 = slot::Position::from_slot(1);

            let mut dse = weight::Weights::new((4, 0), pricing::Mode::Dse);
            dse.restore((&[100.0, 0.01, 1.0, 1.0], weight::Provenance::Exact))
                .unwrap();
            let exact = rho(&[(0, 1.0), (1, 2.0)]);
            let _ = dse.refresh(pos0, &exact, tolerances).unwrap();
            let _ = dse.refresh(pos1, &exact, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 5.0);
            assert_eq!(dse.get(pos1).unwrap(), 5.0);
            let mut diagnostics = counter_diag::Diagnostics::default();
            dse.drain_into(&mut diagnostics);
            assert_eq!(diagnostics.devex.leaving_high, 1);
            assert_eq!(diagnostics.devex.leaving_low, 1);
            assert_eq!(
                (
                    diagnostics.pricing.clamped,
                    diagnostics.pricing.non_finite_reset
                ),
                (0, 0)
            );

            // Extreme norms clamp cleanly to [floor, WEIGHT_CEILING] and reset overflow/NaN to 1.0.
            let tiny = rho(&[(0, 1e-200)]);
            let _ = dse.refresh(pos0, &tiny, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), tolerances.dse_weight_floor);

            let above_ceiling = rho(&[(0, 1e152)]);
            let _ = dse.refresh(pos0, &above_ceiling, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), policy::WEIGHT_CEILING);

            let overflow = rho(&[(0, 1e200)]);
            let _ = dse.refresh(pos0, &overflow, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 1.0);

            let nan = rho(&[(0, f64::NAN)]);
            let _ = dse.refresh(pos0, &nan, tolerances).unwrap();
            assert_eq!(dse.get(pos0).unwrap(), 1.0);

            let mut extremes = counter_diag::Diagnostics::default();
            dse.drain_into(&mut extremes);
            assert_eq!(extremes.pricing.clamped, 2);
            assert_eq!(extremes.pricing.non_finite_reset, 2);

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
            let pos0 = slot::Position::from_slot(0);
            let pos1 = slot::Position::from_slot(1);
            let pos2 = slot::Position::from_slot(2);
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

        #[test]
        fn dense_dse_and_devex_updates_match_sparse_entries_bit_for_bit() {
            let tolerances = policy::PricingPolicy::default();
            let rows = 16_u32;
            let initial = [
                2.5, 0.75, 4.0, 1.25, 9.0, 0.5, 3.5, 1.0, 6.25, 2.0, 1e-4, 8.0, 1e-12, 5.5, 0.25,
                7.0,
            ];
            let alpha_entries = [
                (0_u32, 1.5_f64),
                (1, -2.0),
                (3, 0.5),
                (4, 3.25),
                (6, -1.75),
                (7, 4.0),
                (9, 1e155),
                (11, 0.125),
                (12, -3.5),
                (14, 2.25),
            ];
            let tau_entries = [
                (0_u32, 0.5_f64),
                (1, 1.25),
                (3, -0.75),
                (4, 2.0),
                (6, 0.125),
                (7, -1.5),
                (9, 0.25),
                (12, 3.0),
            ];
            assert!(alpha_entries.len().saturating_mul(2) > rows as usize);

            let build = |entries: &[(u32, f64)], tidy: bool| {
                let mut vec = scattered::Scattered::new(rows);
                for &(slot, value) in entries {
                    vec.add(
                        slot::Position::from_slot(slot),
                        value,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
                }
                if tidy {
                    vec.tidy();
                }
                vec
            };

            let alpha_sparse = build(&alpha_entries, false);
            let alpha_dense = build(&alpha_entries, true);
            let mut alpha_lost = scattered::Scattered::new(rows);
            {
                let values = alpha_lost.begin_dense_only_tidy();
                for &(slot, value) in &alpha_entries {
                    *values.get_mut(slot as usize).unwrap() = value;
                }
            }
            alpha_lost.finish_dense_only_tidy(alpha_entries.len());

            let tau_dense = build(&tau_entries, true);
            let pivot = slot::Position::from_slot(3);
            let update = weight::Update::new(pivot, -0.5);

            for mode in [pricing::Mode::Dse, pricing::Mode::Devex] {
                let mut w_sparse = weight::Weights::new((rows, 0), mode);
                let mut w_dense = weight::Weights::new((rows, 0), mode);
                let mut w_lost = weight::Weights::new((rows, 0), mode);
                let prov = match mode {
                    pricing::Mode::Dse => weight::Provenance::Exact,
                    pricing::Mode::Devex => weight::Provenance::Reference,
                };
                w_sparse.restore((&initial, prov)).unwrap();
                w_dense.restore((&initial, prov)).unwrap();
                w_lost.restore((&initial, prov)).unwrap();

                w_sparse
                    .update(update, &alpha_sparse, &tau_dense, tolerances)
                    .unwrap();
                w_dense
                    .update(update, &alpha_dense, &tau_dense, tolerances)
                    .unwrap();
                w_lost
                    .update(update, &alpha_lost, &tau_dense, tolerances)
                    .unwrap();

                let bits = |w: &weight::Weights| {
                    w.values()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    bits(&w_dense),
                    bits(&w_sparse),
                    "mode={mode:?} listed dense"
                );
                assert_eq!(bits(&w_lost), bits(&w_sparse), "mode={mode:?} lost dense");
            }
        }
    }
}
