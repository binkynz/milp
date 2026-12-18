//! Basis LU factorisation with Forrest-Tomlin updates.
//!
//! Logical pivot order instead of permuting storage; typed rebuild reasons; single-use spike handoff; skips output tidying on `Purpose::Edge` solves; a product-form test oracle.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

mod active;
pub(in crate::factor) mod arena;
mod elimination;
mod elimination_dense;
mod eta;
pub(crate) mod lower;
pub(crate) mod policy;
pub(crate) mod route;
pub(in crate::factor) mod submatrix;
mod upper;
pub(in crate::factor) mod upper_table;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::counter::{self, diagnostics as counter_diag};
use crate::factor::route as reach;
use crate::policy as simplex_policy;
use crate::session;
use crate::sparse::{self, scattered};
use crate::{index, slot};

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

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
            },
            workspace: Workspace {
                elimination: elimination::Elimination::new(rows, structurals, dense_bump),
                scratch: Scratch::new(rows),
                queue: reach::Queue::new(),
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
        self.workspace.scratch = Scratch::new(rows);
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

    #[cfg(test)]
    pub(crate) fn factorise(
        &mut self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
    ) -> Result<Factorised, session::InvariantError> {
        self.factorise_with_cancel(basic, matrix, None)
    }

    pub(crate) fn factorise_with_cancel(
        &mut self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Factorised, session::InvariantError> {
        if !self.workspace.elimination.fits(basic, matrix) {
            return Err(session::InvariantError {
                at: "factor::factorise",
            });
        }
        if cancelled(cancel) {
            return Ok(Factorised::Cancelled);
        }

        self.schedule.policy.rebuilding();
        let mut replacements = Vec::new();
        for _ in 0..=self.workspace.elimination.rows() {
            if cancelled(cancel) {
                Factor::rollback(basic, &replacements)?;
                self.factors.upper.reset(0);
                self.factors.lower.clear()?;
                return Ok(Factorised::Cancelled);
            }
            match self.attempt(basic, matrix, cancel)? {
                elimination::Completion::Complete => {
                    return Ok(if replacements.is_empty() {
                        Factorised::Complete
                    } else {
                        Factorised::Repaired { replacements }
                    });
                }
                elimination::Completion::Cancelled => {
                    Factor::rollback(basic, &replacements)?;
                    self.factors.upper.reset(0);
                    self.factors.lower.clear()?;
                    return Ok(Factorised::Cancelled);
                }
                elimination::Completion::Stuck => {}
            }

            self.workspace
                .elimination
                .repair(basic, &mut replacements)?;
        }

        Err(session::InvariantError {
            at: "factor::factorise repeated repair",
        })
    }

    fn rollback(
        basic: &mut index::Vec<slot::Position, slot::Var>,
        replacements: &[(slot::Position, slot::Var)],
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "factor::rollback",
        };
        for &(position, displaced) in replacements.iter().rev() {
            *basic.get_mut(position).ok_or(missing)? = displaced;
        }
        Ok(())
    }

    pub(crate) fn ftran(
        &mut self,
        rhs: &scattered::Scattered<slot::Row>,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        let route = self.schedule.density.route(purpose);

        self.workspace
            .scratch
            .rows()
            .load_for_mode(rhs, route.mode())?;
        self.ftran_with_loaded(result, purpose, route)
    }

    pub(crate) fn ftran_entering(
        &mut self,
        entering: EnteringColumn<'_>,
        result: &mut scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        let purpose = route::Purpose::Entering;
        let route = self.schedule.density.route(purpose);
        let column = match entering {
            EnteringColumn::Logical(row) => scattered::SortedColumn::Single(row, -1.0),
            EnteringColumn::Structural(rows, values) => {
                scattered::SortedColumn::Slice(rows, values)
            }
        };
        self.workspace
            .scratch
            .rows()
            .load_sorted_column_for_mode(column, route.mode())?;
        self.ftran_with_loaded(result, purpose, route)
    }

    fn ftran_with_loaded(
        &mut self,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: route::Purpose,
        route: route::Route,
    ) -> Result<(), session::InvariantError> {
        let input_index = self.workspace.scratch.rows().tracking();
        let mut touched = self.factors.lower.ftran(
            self.workspace.scratch.rows(),
            route,
            &mut self.workspace.queue,
        )?;
        touched += self
            .factors
            .update
            .ftran_row(self.workspace.scratch.rows(), route.mode())?;

        if purpose == route::Purpose::Entering {
            self.workspace.scratch.keep_spike_for(route)?;
        }

        result.clear();
        touched += self.factors.upper.ftran(
            self.workspace.scratch.rows(),
            result,
            route,
            &mut self.workspace.queue,
        )?;
        // `Purpose::Edge` (τ = B⁻¹ρ_r) only reads `value(pos)` and `count()`, which `upper.ftran`
        // leaves exact; all other callers read sorted keys without the membership bitmap.
        if purpose != route::Purpose::Edge {
            if result.tracking() == scattered::Index::Lost {
                result.rebuild_listed_from_tidy_dense();
            } else {
                result.sort_listed();
            }
        }
        self.workspace.scratch.rows().clear();
        self.schedule
            .density
            .solved(purpose, result.count(), touched, input_index);
        self.solved(purpose);
        if purpose.steers() {
            self.stats.last_touched = touched;
        }
        self.stats.touched.linear.ftran = self.stats.touched.linear.ftran.saturating_add(touched);
        self.stats
            .touched
            .linear
            .by_purpose
            .charge(purpose, touched);
        Ok(())
    }

    pub(crate) fn btran(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        result: &mut scattered::Scattered<slot::Row>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        let route = self.schedule.density.route(purpose);
        let all = self.workspace.elimination.rows();
        let rows = self.schedule.extent.rows(all);

        self.workspace
            .scratch
            .positions()
            .load_for_mode(rhs, route.mode())?;
        let input_index = self.workspace.scratch.positions().tracking();
        let walked = route == route::Route::Walk && input_index == scattered::Index::Exact;
        result.clear();
        let mut touched = self.factors.upper.btran(
            self.workspace.scratch.positions(),
            result,
            route,
            &mut self.workspace.queue,
            rows,
        )?;
        self.workspace.scratch.positions().clear();
        // Rows past the leading ones hold zero in every solve, so only a sweep (plus an
        // optional dense sparse-recovery scan) reads them, and a walk's queue has words for them.
        let padding = u64::from(all - rows);
        touched = touched.saturating_sub(match route {
            route::Route::Reach => 0,
            route::Route::Walk if walked => {
                reach::Queue::words(all).saturating_sub(reach::Queue::words(rows))
            }
            route::Route::Sweep(scattered::Mode::Dense)
                if result.tracking() != scattered::Index::Lost =>
            {
                padding.saturating_mul(2)
            }
            route::Route::Walk | route::Route::Sweep(_) => padding,
        });
        touched += self.factors.update.btran_row(result, route.mode())?;
        touched += self
            .factors
            .lower
            .btran(result, route, &mut self.workspace.queue)?;
        if result.tracking() == scattered::Index::Lost {
            result.tidy_listed_from_dense();
        } else {
            result.tidy();
        }

        self.schedule
            .density
            .solved_on(purpose, result.count(), touched, rows, input_index);
        self.solved(purpose);
        if purpose.steers() {
            self.stats.last_touched = touched;
        }
        if purpose == route::Purpose::Sample {
            self.stats.tally.sampled(touched);
        } else {
            self.stats.touched.linear.btran =
                self.stats.touched.linear.btran.saturating_add(touched);
            self.stats
                .touched
                .linear
                .by_purpose
                .charge(purpose, touched);
        }
        Ok(())
    }

    // From here on the solves count their work on `extent`'s rows. Solves on leading rows stand
    // for solves on a factor just built, so their searches start afresh.
    pub(crate) fn count_as(&mut self, extent: route::Extent) {
        if let route::Extent::Leading(_) = extent {
            self.factors.upper.rewind();
            self.factors.lower.rewind();
        }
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

    // Back to a held factor, into the buffers already here. The elimination's and the solves'
    // work vectors are scratch, and no update is pending between solves.
    pub(crate) fn resume(&mut self, held: &Factor) {
        self.factors.lower.clone_from(&held.factors.lower);
        self.factors.update.clone_from(&held.factors.update);
        self.factors.upper.clone_from(&held.factors.upper);
        self.workspace.scratch.discard_spike();
        self.schedule.policy = held.schedule.policy;
        self.schedule.density = held.schedule.density;
        self.stats = held.stats;
    }

    // Whether everything `resume` copies is equal.
    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Factor) -> bool {
        (
            &self.factors,
            self.schedule.policy,
            self.schedule.density,
            self.stats,
        ) == (
            &other.factors,
            other.schedule.policy,
            other.schedule.density,
            other.stats,
        )
    }

    pub(crate) fn record_cut_refactors(&mut self, count: u32) {
        self.schedule.policy.record_cut_refactors(count);
    }

    pub(crate) fn last_touched(&self) -> u64 {
        self.stats.last_touched
    }

    // The entries a copy of the factor writes: a row per pivot, L's and U's entries and the
    // row etas since the last factorisation, everything `resume` copies.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([self.factor_nonzeros(), self.factors.update.nonzeros()])
    }

    pub(crate) fn factor_nonzeros(&self) -> usize {
        (self.workspace.elimination.rows() as usize)
            .saturating_add(self.factors.upper.nonzeros())
            .saturating_add(self.factors.lower.nonzeros())
    }

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        std::mem::take(&mut self.stats.touched)
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64, u64) {
        (
            std::mem::take(&mut self.stats.tally.factor),
            std::mem::take(&mut self.stats.tally.eliminated),
            std::mem::take(&mut self.stats.tally.replaced),
        )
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

    pub(crate) fn update(
        &mut self,
        position: slot::Position,
    ) -> Result<Option<policy::Reason>, session::InvariantError> {
        let spike = self.workspace.scratch.take_spike()?;
        let replaced = self.factors.upper.replace(
            position,
            spike.entries,
            spike.positions,
            &mut self.factors.update,
        )?;
        self.stats.tally.replaced(replaced.entries);

        let nonzeros = self
            .factors
            .upper
            .nonzeros()
            .saturating_add(self.factors.update.nonzeros());
        Ok(self
            .schedule
            .policy
            .updated(replaced.diagonal, replaced.spike, nonzeros))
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

    #[cfg(test)]
    pub(crate) fn threshold(&self) -> f64 {
        self.schedule.policy.threshold()
    }

    #[cfg(test)]
    pub(crate) fn update_limit(&self) -> u32 {
        self.schedule.policy.limit()
    }

    #[cfg(test)]
    pub(crate) fn clean_streak(&self) -> u32 {
        self.schedule.policy.clean_streak()
    }

    #[cfg(test)]
    pub(crate) fn base_threshold(&self) -> f64 {
        self.schedule.policy.base_threshold()
    }

    #[cfg(test)]
    pub(crate) fn force_update_limit(&mut self, limit: u32) {
        self.schedule.policy.force_limit(limit);
    }

    #[cfg(test)]
    pub(crate) fn force_amortised(&mut self) {
        self.schedule.policy.force_amortised();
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

    // Scales one pivot of U, so solves with the factor go wrong until the next refactorisation.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
        self.factors.upper.corrupt(times)
    }

    #[cfg(test)]
    pub(crate) fn upper_nonzeros(&self) -> usize {
        self.factors.upper.nonzeros()
    }

    #[cfg(test)]
    pub(crate) fn lower_nonzeros(&self) -> usize {
        self.factors.lower.nonzeros()
    }

    #[cfg(test)]
    pub(crate) fn trip_cancel_after(&mut self, polls: u32) {
        self.workspace.elimination.trip_cancel_after(polls);
    }

    fn attempt(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<elimination::Completion, session::InvariantError> {
        self.factors.update.clear();
        self.workspace.scratch.discard_spike();

        let (elimination, upper) = (&mut self.workspace.elimination, &mut self.factors.upper);
        let threshold = self.schedule.policy.threshold();
        let completion = self.factors.lower.rebuild(elimination.rows(), |etas| {
            let completion = elimination.run(basic, matrix, threshold, (upper, etas), cancel)?;
            if completion == elimination::Completion::Cancelled {
                etas.clear();
            }
            Ok(completion)
        })?;
        let scanned = self.workspace.elimination.take_scanned();
        self.stats.touched.linear.kernel = self.stats.touched.linear.kernel.saturating_add(scanned);
        let eliminated = self.workspace.elimination.take_eliminated();
        if completion == elimination::Completion::Cancelled {
            return Ok(elimination::Completion::Cancelled);
        }

        let rows = self.workspace.elimination.rows() as usize;
        let built = u64::try_from(
            rows.saturating_add(self.factors.upper.nonzeros())
                .saturating_add(self.factors.lower.nonzeros()),
        )
        .unwrap_or(u64::MAX);
        self.schedule.density.seed_from_factor(
            usize::try_from(built).unwrap_or(usize::MAX),
            self.workspace.elimination.rows(),
        );
        let solve_nnz =
            u64::try_from(rows.saturating_add(self.factors.upper.nonzeros())).unwrap_or(u64::MAX);
        let rebuild_cost = built
            .saturating_add(scanned)
            .saturating_add(solve_nnz.saturating_mul(2));
        self.schedule.policy.restart(
            self.factors.upper.nonzeros().saturating_add(rows),
            rebuild_cost,
        );
        self.stats.tally.factorised(built, eliminated);
        Ok(completion)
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
    fn factorised(&mut self, built: u64, eliminated: u64) {
        self.factor = self.factor.saturating_add(built);
        self.eliminated = self.eliminated.saturating_add(eliminated);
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

// Triangular LU factors and Forrest-Tomlin row etas.
#[derive(Clone, Debug, PartialEq)]
struct Factors {
    lower: lower::Lower,
    update: eta::Etas,
    upper: upper::Upper,
}

// Reusable scratch buffers for elimination and FTRAN/BTRAN solves.
#[derive(Clone, Debug, PartialEq)]
struct Workspace {
    elimination: elimination::Elimination,
    scratch: Scratch,
    queue: reach::Queue,
}

// Reusable FTRAN/BTRAN work vectors and single-use spike handoff.
#[derive(Clone, Debug, PartialEq)]
struct Scratch {
    rows: scattered::Scattered<slot::Row>,
    positions: scattered::Scattered<slot::Position>,
    spike: Vec<(slot::Row, f64)>,
    held: Held,
}

impl Scratch {
    fn new(rows: u32) -> Scratch {
        Scratch {
            rows: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            spike: Vec::new(),
            held: Held::Nothing,
        }
    }

    fn rows(&mut self) -> &mut scattered::Scattered<slot::Row> {
        &mut self.rows
    }

    fn positions(&mut self) -> &mut scattered::Scattered<slot::Position> {
        &mut self.positions
    }

    // Only the latest FTRAN's spike may be used, and only once.
    fn keep_spike_for(&mut self, route: route::Route) -> Result<(), session::InvariantError> {
        if matches!(route, route::Route::Sweep(_)) && self.rows.tracking() == scattered::Index::Lost
        {
            self.rows.extract_tidy_entries_into(&mut self.spike);
        } else {
            self.rows.tidy();
            self.rows.copy_entries_into(&mut self.spike)?;
        }
        self.held = Held::Spike;
        Ok(())
    }

    fn discard_spike(&mut self) {
        self.held = Held::Nothing;
    }

    fn take_spike(&mut self) -> Result<Spike<'_>, session::InvariantError> {
        if self.held != Held::Spike {
            return Err(session::InvariantError {
                at: "scratch::take_spike without a kept spike",
            });
        }

        self.held = Held::Nothing;
        Ok(Spike {
            entries: &self.spike,
            positions: &mut self.positions,
        })
    }
}

struct Spike<'a> {
    entries: &'a [(slot::Row, f64)],
    positions: &'a mut scattered::Scattered<slot::Position>,
}

// Whether the scratch holds a spike the next update may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Spike,
    Nothing,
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
