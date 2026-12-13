//! Basis LU factorisation with Forrest-Tomlin updates.
//!
//! Logical pivot order instead of permuting storage; typed rebuild reasons; single-use spike handoff; skips output tidying on `Purpose::Edge` solves; a product-form test oracle.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

mod active;
mod elimination;
mod elimination_dense;
mod eta;
pub(crate) mod route;
mod upper;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::counter::{self, diagnostics as counter_diag};
use crate::factor::eta::lower;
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
            self.workspace.scratch.keep_spike()?;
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
    fn keep_spike(&mut self) -> Result<(), session::InvariantError> {
        self.rows.tidy();
        self.rows.copy_entries_into(&mut self.spike)?;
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

/// Refactorisation frequency policy.
///
/// Amortised trigger from factor sizes, compared in integers so every route agrees; limit halved after singularity; threshold reset per solve.
///
/// # References
///
/// - Vašek Chvátal (1983). Linear Programming. W. H. Freeman, New York.
pub(crate) mod policy {
    use crate::policy as simplex_policy;

    // When the factor should be rebuilt and how strictly it pivots: the LU threshold of the next
    // factorisation and the one the solve's routine refactorisations return to, the update count
    // against its limit, the nonzeros right after factorisation that fill is measured by, and the
    // work the amortised trigger weighs: the latest factorisation's, and the solves' since.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Policy {
        thresholds: Thresholds,
        window: UpdateWindow,
        amortised: AmortisedWork,
        #[cfg(test)]
        overrides: TestOverrides,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Reason {
        UpdateLimit,
        FillGrowth,
        Amortised,
        PivotMismatch,
        SmallDiagonal,
        Load,
        Cut,
        Backtrack,
        SolveError,
        HiddenSlope,
        PossiblyOptimal,
        PossiblyInfeasible,
    }

    // The result of asking for a lower update limit.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Limit {
        Halved,
        Minimum,
    }

    // The result of asking for a stricter LU threshold.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Threshold {
        Raised,
        Strictest,
    }

    impl Policy {
        pub(crate) fn new(trigger: simplex_policy::RefactorTrigger, rows: u32) -> Policy {
            Policy {
                thresholds: Thresholds {
                    current: simplex_policy::LU_THRESHOLDS[0],
                    base: simplex_policy::LU_THRESHOLDS[0],
                    solve_errors: 0,
                    factorisations: 0,
                },
                window: UpdateWindow {
                    updates: 0,
                    limit: trigger.limit(rows),
                    factorised: 0,
                    trigger,
                },
                amortised: AmortisedWork {
                    cost: 0,
                    verify_cost: 0,
                    solves: 0,
                    previous: 0,
                },
                #[cfg(test)]
                overrides: TestOverrides::default(),
            }
        }

        pub(crate) fn threshold(&self) -> f64 {
            self.thresholds.current
        }

        pub(crate) fn updates(&self) -> u32 {
            self.window.updates
        }

        #[cfg(test)]
        pub(crate) fn limit(&self) -> u32 {
            self.window.limit
        }

        #[cfg(test)]
        pub(crate) fn factorised(&self) -> usize {
            self.window.factorised
        }

        // Each solve climbs the LU thresholds and halves the update limit from the start: the
        // trouble that raised them belonged to the solve that met it. The limit follows the rows the
        // basis has now, which a cut may have added to.
        pub(crate) fn begin(&mut self, rows: u32) {
            self.thresholds = Thresholds {
                current: simplex_policy::LU_THRESHOLDS[0],
                base: simplex_policy::LU_THRESHOLDS[0],
                solve_errors: 0,
                factorisations: 0,
            };
            self.window.limit = self.window.trigger.limit(rows);
            #[cfg(test)]
            if let Some(forced) = self.overrides.forced {
                self.window.limit = forced;
            }
        }

        #[cfg(test)]
        pub(crate) fn force_limit(&mut self, limit: u32) {
            self.overrides.forced = Some(limit);
            self.window.limit = limit;
        }

        #[cfg(test)]
        pub(crate) fn force_amortised(&mut self) {
            self.overrides.eager = true;
        }

        // An engine rebuilt on fewer rows goes on with the old one's thresholds and update limit,
        // and a test's forced limit and trigger. Its count of updates and its account start with
        // the factorisation it is loaded with.
        pub(crate) fn carry(&mut self, old: &Policy) {
            self.thresholds = old.thresholds;
            self.window.limit = old.window.limit;
            #[cfg(test)]
            {
                self.overrides = old.overrides;
            }
        }

        // A routine refactorisation goes back to the solve's base threshold, dropping a raise that
        // was meant for one factorisation only.
        pub(crate) fn settle(&mut self) {
            self.thresholds.current = self.thresholds.base;
        }

        // After a singular refactorisation the factor is rebuilt twice as often, down to the floor.
        pub(crate) fn halve(&mut self) -> Limit {
            if self.window.limit <= simplex_policy::UPDATE_LIMIT_MIN {
                return Limit::Minimum;
            }

            self.window.limit = (self.window.limit / 2).max(simplex_policy::UPDATE_LIMIT_MIN);
            Limit::Halved
        }

        // A factorisation begins, and its cost is summed over the attempts its repairs take.
        pub(crate) fn rebuilding(&mut self) {
            self.amortised.cost = 0;
            self.amortised.verify_cost = 0;
        }

        pub(crate) fn set_verify_cost(&mut self, verify_cost: u64) {
            self.amortised.verify_cost = verify_cost;
        }

        pub(crate) fn restart(&mut self, nonzeros: usize, work: u64) {
            self.restart_with_verify(nonzeros, work, 0);
        }

        pub(crate) fn restart_with_verify(
            &mut self,
            nonzeros: usize,
            lu_work: u64,
            verify_work: u64,
        ) {
            self.thresholds.factorisations = self.thresholds.factorisations.saturating_add(1);
            self.window.updates = 0;
            self.window.factorised = nonzeros;
            self.amortised.cost = self.amortised.cost.saturating_add(lu_work);
            self.amortised.verify_cost = verify_work;
            self.amortised.solves = 0;
            self.amortised.previous = 0;
        }

        // One of the pivots' solves ran with the factor at `nonzeros`, counted as `restart`'s were.
        // What the factor has grown by since is what an earlier factorisation would have saved it.
        pub(crate) fn solved(&mut self, nonzeros: usize) {
            let grown =
                u64::try_from(nonzeros.saturating_sub(self.window.factorised)).unwrap_or(u64::MAX);

            self.amortised.solves = self.amortised.solves.saturating_add(grown);
        }

        // `spike` is ‖ŝ‖∞, the scale the new diagonal is judged against.
        pub(crate) fn updated(
            &mut self,
            diagonal: f64,
            spike: f64,
            nonzeros: usize,
        ) -> Option<Reason> {
            self.window.updates = self.window.updates.saturating_add(1);
            let amortised = self.amortised();

            if diagonal.is_nan() || diagonal.abs() < simplex_policy::FT_DIAGONAL_MIN * spike {
                Some(Reason::SmallDiagonal)
            } else if self.window.updates >= self.window.limit {
                Some(Reason::UpdateLimit)
            } else if nonzeros as f64 > simplex_policy::FILL_GROWTH * self.window.factorised as f64
            {
                Some(Reason::FillGrowth)
            } else if amortised {
                Some(Reason::Amortised)
            } else {
                None
            }
        }

        // Moves to the next of `LU_THRESHOLDS` for the rest of the solve: the pivots or the iterate
        // showed the factor was not stable enough.
        pub(crate) fn raise(&mut self) -> Threshold {
            let raised = self.raise_once();

            self.thresholds.base = self.thresholds.current;
            raised
        }

        pub(crate) fn record_cut_refactors(&mut self, count: u32) {
            self.thresholds.factorisations = self.thresholds.factorisations.saturating_add(count);
        }

        // Moves to the next of `LU_THRESHOLDS` until the next routine refactorisation: a fresh
        // factor's test solve missed, which says how conditioned this basis is, not that the solve's
        // later bases need stricter pivots. Kept for the solve, a raise taken on one bad basis made
        // every later factorisation pay for it.
        pub(crate) fn raise_once(&mut self) -> Threshold {
            self.thresholds.solve_errors = self.thresholds.solve_errors.saturating_add(1);
            let next = simplex_policy::LU_THRESHOLDS
                .iter()
                .copied()
                .find(|&threshold| threshold > self.thresholds.current);

            let result = match next {
                Some(threshold) => {
                    self.thresholds.current = threshold;
                    Threshold::Raised
                }
                None => Threshold::Strictest,
            };
            if self.thresholds.factorisations >= simplex_policy::SOLVE_ERROR_MIN_COUNT
                && self.thresholds.solve_errors >= simplex_policy::SOLVE_ERROR_MIN_COUNT
                && u64::from(self.thresholds.solve_errors)
                    .saturating_mul(simplex_policy::SOLVE_ERROR_RATE_DEN)
                    >= u64::from(self.thresholds.factorisations)
                        .saturating_mul(simplex_policy::SOLVE_ERROR_RATE_NUM)
            {
                self.thresholds.base = self.thresholds.current;
            }
            result
        }

        // Whether the work per update, the factorisation's and the solves' since over the updates,
        // has stopped falling: it rose with this update, so the factor is rebuilt where it was
        // lowest. In integers, (cost + solves) / k ≥ (cost + previous) / (k − 1).
        fn amortised(&mut self) -> bool {
            let (solves, previous) = (
                self.amortised.solves,
                std::mem::replace(&mut self.amortised.previous, self.amortised.solves),
            );

            if self.window.trigger != simplex_policy::RefactorTrigger::Amortised
                || self.window.updates < simplex_policy::UPDATE_LIMIT_MIN
            {
                return false;
            }
            #[cfg(test)]
            if self.overrides.eager {
                return true;
            }

            let updates = u128::from(self.window.updates);
            let cost = u128::from(self.amortised.cost)
                .saturating_mul(u128::from(simplex_policy::AMORTISED_COST))
                .saturating_add(u128::from(self.amortised.verify_cost));
            let (now, before) = (cost + u128::from(solves), cost + u128::from(previous));
            now * (updates - 1) >= before * updates
        }
    }

    // Current and solve-baseline LU pivot thresholds.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Thresholds {
        current: f64,
        base: f64,
        solve_errors: u32,
        factorisations: u32,
    }

    // Update count, limit, baseline fill, and trigger rule since the latest refactorisation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct UpdateWindow {
        updates: u32,
        limit: u32,
        factorised: usize,
        trigger: simplex_policy::RefactorTrigger,
    }

    // Factorisation, verification, and solve growth work tracked by the amortised refactorisation trigger.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct AmortisedWork {
        // What the latest factorisation built and its pivot searches read, over every repair.
        cost: u64,
        // Deterministic from-scratch verification cost paid per routine refactor when `Check::Every`
        // is active (`0` under `Check::Guarded`).
        verify_cost: u64,
        // The factor's growth since it was factorised, summed over the pivots' solves since then,
        // and that sum at the latest update.
        solves: u64,
        previous: u64,
    }

    // Test-only overrides for forcing refactorisation limits or eager amortised triggers.
    #[cfg(test)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct TestOverrides {
        forced: Option<u32>,
        eager: bool,
    }
}

#[cfg(test)]
mod tests;
