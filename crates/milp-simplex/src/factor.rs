//! Basis LU factorisation with Forrest-Tomlin updates.
//!
//! Logical pivot order instead of permuting storage; typed rebuild reasons; single-use spike handoff; skips output tidying on `Purpose::Edge` solves; a product-form test oracle.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

mod active;
mod arena;
mod elimination;
mod elimination_dense;
mod eta;
pub(crate) mod lower;
pub(crate) mod policy;
pub(crate) mod route;
mod scratch;
mod solve;
mod submatrix;
mod upper;
mod upper_table;

use crate::counter::{self, delta, diagnostics as counter_diag, touched};
use crate::factor::route::queue;
use crate::policy as simplex_policy;
use crate::slot;

// B = L·U with Forrest-Tomlin row etas R carried between factorisations, and the work its
// solves and factorisations have done since the last time it was taken.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Factor {
    factors: Factors,
    workspace: Workspace,
    schedule: Schedule,
    stats: Stats,
}

// Snapshot of the factor's observed routing, policy, and counters for debug-check isolation.
#[cfg(any(test, debug_assertions))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Observed {
    density: route::Density,
    touched: counter::Touched,
    tally: Tally,
    policy: policy::Policy,
    last_touched: u64,
}

// The factor's own diagnostic work since it was last taken: what factorising built, the entries
// its elimination steps read or wrote, the entries its Forrest-Tomlin replacements read or wrote,
// and the sampled solves, which are a measurement and never part of the counters' work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    factor: u64,
    eliminated: u64,
    replaced: u64,
    sample: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Factorised {
    Complete,
    Repaired {
        replacements: Vec<(slot::Position, slot::Var)>,
    },
    Cancelled,
}

// Entering variable's scaled column before basis transformation: `-e_row` for a logical, or
// sorted `(rows, values)` slices for a structural variable.
#[derive(Clone, Copy, Debug)]
pub(crate) enum EnteringColumn<'a> {
    Logical(slot::Row),
    Structural(&'a [slot::Row], &'a [f64]),
}

impl Factor {
    pub(crate) fn new(
        rows: u32,
        structurals: u32,
        hypersparsity: simplex_policy::Hypersparsity,
        trigger: simplex_policy::RefactorTrigger,
        dense_bump: simplex_policy::DenseBump,
    ) -> Factor {
        Factor {
            factors: Factors {
                lower: lower::Lower::new(),
                update: eta::Etas::new(),
                upper: upper::Upper::new(),
                eliminated: slot::Identity::fresh(),
                updated: slot::Identity::fresh(),
            },
            workspace: Workspace {
                elimination: elimination::Elimination::new(rows, structurals, dense_bump),
                scratch: scratch::Scratch::new(rows),
                queue: queue::Queue::new(),
            },
            schedule: Schedule {
                policy: policy::Policy::new(trigger, rows),
                density: route::Density::new(rows, hypersparsity),
                extent: route::Extent::Whole,
            },
            stats: Stats::default(),
        }
    }

    // Room for more rows. The LU threshold and update limit stay; the factors themselves are
    // rebuilt by the next factorisation, which must come before any solve.
    pub(crate) fn grow(&mut self, rows: u32) {
        self.workspace.elimination = elimination::Elimination::new(
            rows,
            self.workspace.elimination.structurals(),
            self.workspace.elimination.dense_bump(),
        );
        self.workspace.scratch = scratch::Scratch::new(rows);
        self.schedule.density.resize(rows);
    }

    // The refactorisation schedule and the running densities of an engine this one was rebuilt
    // from on fewer rows. The factors are not carried; this one's own factorisation follows.
    pub(crate) fn carry(&mut self, old: &Factor) {
        self.schedule.policy.carry(&old.schedule.policy);
        self.schedule.density.carry(&old.schedule.density);
    }

    pub(crate) fn route_snapshot(&self) -> route::Snapshot {
        self.schedule.density.snapshot()
    }

    pub(crate) fn restore_route(&mut self, snapshot: &route::Snapshot) {
        self.schedule.density.restore(snapshot);
    }

    // From here on the solves count their work on `extent`'s rows.
    pub(crate) fn count_as(&mut self, extent: route::Extent) {
        self.schedule.extent = extent;
    }

    // The kernel's scans counted since the touched work was last taken.
    pub(crate) fn scanned(&self) -> u64 {
        self.stats.touched.linear.kernel
    }

    // Scans counted for factorisations this one stands for.
    pub(crate) fn rescan(&mut self, scanned: u64) {
        self.stats.touched.linear.kernel = self.stats.touched.linear.kernel.saturating_add(scanned);
    }

    // Back to a held factor, into the buffers already here and past what still matches it. The
    // elimination's and the solves' work vectors are scratch, and no update is pending between
    // solves.
    pub(crate) fn resume(&mut self, held: &Factor) {
        self.factors.clone_from(&held.factors);
        self.workspace.scratch.discard_spike();
        self.schedule.policy = held.schedule.policy;
        self.schedule.density = held.schedule.density;
        self.stats = held.stats;
    }

    pub(crate) fn record_cut_refactors(&mut self, count: u32) {
        self.schedule.policy.record_cut_refactors(count);
    }

    pub(crate) fn last_touched(&self) -> u64 {
        self.stats.last_touched
    }

    // The entries a copy of the factor writes: a row per pivot, L's and U's entries and the
    // row etas since the last factorisation, everything `resume` copies when nothing matches.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.factor_nonzeros(), self.factors.update.nonzeros()])
    }

    pub(crate) fn factor_nonzeros(&self) -> usize {
        (self.workspace.elimination.rows() as usize)
            .saturating_add(self.factors.upper.nonzeros())
            .saturating_add(self.factors.lower.nonzeros())
    }

    /// The solves' and factorisations' work since the last drain.
    pub(crate) fn take_delta(&mut self) -> delta::WorkDelta {
        delta::WorkDelta {
            touched: std::mem::take(&mut self.stats.touched),
            steps: touched::ClockWorkDeltas {
                factor: std::mem::take(&mut self.stats.tally.factor),
                eliminated: std::mem::take(&mut self.stats.tally.eliminated),
                replaced: std::mem::take(&mut self.stats.tally.replaced),
                ..touched::ClockWorkDeltas::default()
            },
            ..delta::WorkDelta::default()
        }
    }

    /// A copy that starts with no work of its own; this factor still owes what it has done.
    pub(crate) fn fork(&self) -> Factor {
        let mut copy = self.clone();
        copy.stats.touched = counter::Touched::default();
        copy.stats.tally = Tally::default();
        copy
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.stats.tally.drain_into(diagnostics);
    }

    // What the solves have recorded about themselves, so that a debug check's solves can leave
    // the work counters, the diagnostics, the route averages and the amortised trigger's account
    // as they were.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn observed(&self) -> Observed {
        Observed {
            density: self.schedule.density,
            touched: self.stats.touched,
            tally: self.stats.tally,
            policy: self.schedule.policy,
            last_touched: self.stats.last_touched,
        }
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn restore(&mut self, observed: Observed) {
        self.schedule.density = observed.density;
        self.stats.touched = observed.touched;
        self.stats.tally = observed.tally;
        self.schedule.policy = observed.policy;
        self.stats.last_touched = observed.last_touched;
    }

    pub(crate) fn set_verify_cost(&mut self, verify_cost: u64) {
        self.schedule.policy.set_verify_cost(verify_cost);
    }

    pub(crate) fn updates(&self) -> u32 {
        self.schedule.policy.updates()
    }

    pub(crate) fn raise_threshold(&mut self) -> policy::Threshold {
        self.schedule.policy.raise()
    }

    pub(crate) fn raise_threshold_once(&mut self) -> policy::Threshold {
        self.schedule.policy.raise_once()
    }

    pub(crate) fn settle_threshold(&mut self) {
        self.schedule.policy.settle();
    }

    pub(crate) fn begin(&mut self) {
        self.schedule
            .policy
            .begin(self.workspace.elimination.rows());
    }

    pub(crate) fn halve_limit(&mut self) -> policy::Limit {
        self.schedule.policy.halve()
    }

    pub(crate) fn record_clean_refactor(&mut self) {
        self.schedule
            .policy
            .record_clean_refactor(self.workspace.elimination.rows());
    }

    pub(crate) fn reset_clean_streak(&mut self) {
        self.schedule.policy.reset_clean_streak();
    }

    // The size `restart` measures the factor by, now: U with its diagonal and the row etas.
    fn solved(&mut self, purpose: route::Purpose) {
        if purpose.steers() {
            let nonzeros = (self.workspace.elimination.rows() as usize)
                .saturating_add(self.factors.upper.nonzeros())
                .saturating_add(self.factors.update.nonzeros());

            self.schedule.policy.solved(nonzeros);
        }
    }
}

impl Tally {
    fn factorised(&mut self, built: u64) {
        self.factor = self.factor.saturating_add(built);
    }

    fn eliminated(&mut self, entries: u64) {
        self.eliminated = self.eliminated.saturating_add(entries);
    }

    fn replaced(&mut self, entries: u64) {
        self.replaced = self.replaced.saturating_add(entries);
    }

    fn sampled(&mut self, work: u64) {
        self.sample = self.sample.saturating_add(work);
    }

    fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        let tally = std::mem::take(self);
        diagnostics.algebra.factor = diagnostics.algebra.factor.saturating_add(tally.factor);
        diagnostics.algebra.eliminated = diagnostics
            .algebra
            .eliminated
            .saturating_add(tally.eliminated);
        diagnostics.algebra.replaced = diagnostics.algebra.replaced.saturating_add(tally.replaced);
        diagnostics.search.sample = diagnostics.search.sample.saturating_add(tally.sample);
    }
}

// Triangular LU factors and Forrest-Tomlin row etas. `eliminated` names the state of L, which only
// a factorisation changes, and `updated` that of U and the row etas, which updates change too.
// Copies share the names until one changes, so parts under the same name are equal.
#[derive(Debug)]
struct Factors {
    lower: lower::Lower,
    update: eta::Etas,
    upper: upper::Upper,
    eliminated: slot::Identity,
    updated: slot::Identity,
}

impl Factors {
    // To be called before a factorisation changes anything.
    fn refactoring(&mut self) {
        self.eliminated = slot::Identity::fresh();
        self.updated = slot::Identity::fresh();
    }

    // To be called before an update changes U or the row etas.
    fn updating(&mut self) {
        self.updated = slot::Identity::fresh();
    }

    fn holds_lower_of(&self, other: &Factors) -> bool {
        self.eliminated == other.eliminated
    }

    // Solves may lay U out anew under an unchanged name, so its layout has to match as well.
    fn holds_upper_of(&self, other: &Factors) -> bool {
        self.updated == other.updated && self.upper.laid_out_as(&other.upper)
    }
}

impl PartialEq for Factors {
    fn eq(&self, other: &Factors) -> bool {
        self.lower == other.lower && self.update == other.update && self.upper == other.upper
    }
}

// Copying into an existing value reuses its buffers, and leaves alone what already matches.
impl Clone for Factors {
    fn clone(&self) -> Factors {
        Factors {
            lower: self.lower.clone(),
            update: self.update.clone(),
            upper: self.upper.clone(),
            eliminated: self.eliminated,
            updated: self.updated,
        }
    }

    fn clone_from(&mut self, source: &Factors) {
        if !self.holds_lower_of(source) {
            self.lower.clone_from(&source.lower);
            self.eliminated = source.eliminated;
        }
        if !self.holds_upper_of(source) {
            self.update.clone_from(&source.update);
            self.upper.clone_from(&source.upper);
            self.updated = source.updated;
        }
        debug_assert!(self == source, "a name outlived the factor it named");
    }
}

// Reusable scratch buffers for elimination and FTRAN/BTRAN solves.
#[derive(Clone, Debug, PartialEq)]
struct Workspace {
    elimination: elimination::Elimination,
    scratch: scratch::Scratch,
    queue: queue::Queue,
}

// Refactorisation policy, hypersparse routing density, and row extent.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Schedule {
    policy: policy::Policy,
    density: route::Density,
    extent: route::Extent,
}

// Deterministic work counters and diagnostic tallies accumulated by the factor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stats {
    touched: counter::Touched,
    tally: Tally,
    last_touched: u64,
}

#[cfg(test)]
mod tests;
