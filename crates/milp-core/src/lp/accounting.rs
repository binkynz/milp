//! Engine counter deltas, deterministic work pricing, and cross-rebuild work accounting.

use milp_simplex::counter;

use crate::control::{tally, work};
use crate::lp;

/// Engine counter deltas accumulated between two counter snapshots.
///
/// Holds raw pivots, refactorisations, touched entries, pivoting entries, working-objective
/// and exact-bound passes, unpriced factor/elimination/replacement/update counts, and exact
/// bound correction counts. Counts combine additively before rounding into work units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counted {
    pivots: u64,
    refactors: u64,
    touched: u64,
    pivoting: u64,
    objective: u64,
    bound: u64,
    factored: u64,
    eliminated: u64,
    replaced: u64,
    updated: u64,
    corrected: tally::Corrected,
}

impl Counted {
    /// Computes the saturating counter delta from `before` to `after`.
    pub fn between(before: counter::Counters, after: counter::Counters) -> Counted {
        Counted {
            pivots: after.pivots.saturating_sub(before.pivots),
            refactors: after
                .rebuilds
                .refactors
                .saturating_sub(before.rebuilds.refactors),
            touched: Counted::touched_in(after.touched)
                .saturating_sub(Counted::touched_in(before.touched)),
            pivoting: Counted::pivoting_in(after.touched)
                .saturating_sub(Counted::pivoting_in(before.touched)),
            objective: after
                .touched
                .objective
                .saturating_sub(before.touched.objective),
            bound: after.touched.bound.saturating_sub(before.touched.bound),
            factored: after.touched.factor.saturating_sub(before.touched.factor),
            eliminated: after
                .touched
                .eliminated
                .saturating_sub(before.touched.eliminated),
            replaced: after
                .touched
                .replaced
                .saturating_sub(before.touched.replaced),
            updated: after.touched.update.saturating_sub(before.touched.update),
            corrected: Counted::corrected_in(after.touched)
                .less(Counted::corrected_in(before.touched)),
        }
    }

    /// Returns the saturating sum of `self` and `other`.
    #[expect(
        clippy::should_implement_trait,
        reason = "saturating, which the operator would not be"
    )]
    pub fn add(self, other: Counted) -> Counted {
        Counted {
            pivots: self.pivots.saturating_add(other.pivots),
            refactors: self.refactors.saturating_add(other.refactors),
            touched: self.touched.saturating_add(other.touched),
            pivoting: self.pivoting.saturating_add(other.pivoting),
            objective: self.objective.saturating_add(other.objective),
            bound: self.bound.saturating_add(other.bound),
            factored: self.factored.saturating_add(other.factored),
            eliminated: self.eliminated.saturating_add(other.eliminated),
            replaced: self.replaced.saturating_add(other.replaced),
            updated: self.updated.saturating_add(other.updated),
            corrected: self.corrected.add(other.corrected),
        }
    }

    /// Returns the saturating difference `self - other`.
    pub fn less(self, other: Counted) -> Counted {
        Counted {
            pivots: self.pivots.saturating_sub(other.pivots),
            refactors: self.refactors.saturating_sub(other.refactors),
            touched: self.touched.saturating_sub(other.touched),
            pivoting: self.pivoting.saturating_sub(other.pivoting),
            objective: self.objective.saturating_sub(other.objective),
            bound: self.bound.saturating_sub(other.bound),
            factored: self.factored.saturating_sub(other.factored),
            eliminated: self.eliminated.saturating_sub(other.eliminated),
            replaced: self.replaced.saturating_sub(other.replaced),
            updated: self.updated.saturating_sub(other.updated),
            corrected: self.corrected.less(other.corrected),
        }
    }

    /// Returns the pivot count.
    pub fn pivots(&self) -> u64 {
        self.pivots
    }

    /// Returns the basis refactorisation count.
    pub fn refactors(&self) -> u64 {
        self.refactors
    }

    /// Returns total touched entries across engine linear-algebra passes.
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// Returns entries touched specifically during pivot solves and ratio tests.
    pub fn pivoting(&self) -> u64 {
        self.pivoting
    }

    /// Returns entries touched by working-objective passes.
    pub fn objective(&self) -> u64 {
        self.objective
    }

    /// Returns entries touched by exact dual-bound passes.
    pub fn bound(&self) -> u64 {
        self.bound
    }

    /// Returns entries built during basis factorisations.
    pub fn factored(&self) -> u64 {
        self.factored
    }

    /// Returns entries touched during elimination passes beyond factor builds.
    pub fn eliminated(&self) -> u64 {
        self.eliminated
    }

    /// Returns entries touched by Forrest-Tomlin column replacements.
    pub fn replaced(&self) -> u64 {
        self.replaced
    }

    /// Returns entries touched by pivot basis updates.
    pub fn updated(&self) -> u64 {
        self.updated
    }

    /// Returns exact dual-bound correction and verification counts.
    pub fn corrected(&self) -> tally::Corrected {
        self.corrected
    }

    // What the counters record of the exact bounds' corrections and of the root request's shifts.
    fn corrected_in(touched: counter::Touched) -> tally::Corrected {
        tally::Corrected {
            kernel: touched.corrected_kernel,
            fraction: touched.corrected_fraction,
            integer: touched.corrected_integer,
            wide_kernel: touched.widened_kernel,
            wide_fraction: touched.widened_fraction,
            wide_integer: touched.widened_integer,
            verified: touched.verified,
            projected: touched.projected,
            shifted: touched.shifted,
        }
    }

    // Every entry the counters record as touched, over all kinds.
    fn touched_in(touched: counter::Touched) -> u64 {
        [
            touched.ftran,
            touched.btran,
            touched.price,
            touched.chuzr,
            touched.kernel,
            touched.recomputed,
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    // The entries a pivot's solves, pricing and row choice touched.
    fn pivoting_in(touched: counter::Touched) -> u64 {
        touched.solves().saturating_add(touched.chuzr)
    }
}

/// Priced LP engine work accumulated across one or more engine intervals.
///
/// Combines pivot counts, basis refactorisations scaled by row count, touched entries,
/// unpriced diagnostic counters, exact bound correction counts, total work units, and
/// pivot-only work units (excluding prologue refactorisations and from-scratch passes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Spent {
    pivots: u64,
    refactors: u64,
    refactored: u64,
    touched: u64,
    objective: u64,
    bound: u64,
    factored: u64,
    eliminated: u64,
    replaced: u64,
    updated: u64,
    corrected: tally::Corrected,
    stepped: u64,
    work: work::Units,
    pivoting: work::Units,
}

impl Spent {
    /// Prices the engine activity between `before` and `after` using `weights` and `rows`.
    pub fn between(
        before: counter::Counters,
        after: counter::Counters,
        weights: work::Weights,
        rows: u64,
    ) -> Spent {
        Spent::of(Counted::between(before, after), weights, rows)
    }

    /// Returns the number of simplex pivots performed.
    pub fn pivots(&self) -> u64 {
        self.pivots
    }

    /// Returns the number of basis refactorisations performed.
    pub fn refactors(&self) -> u64 {
        self.refactors
    }

    /// Returns the total rows refactorised across all refactorisations.
    pub fn refactored(&self) -> u64 {
        self.refactored
    }

    /// Returns the total touched matrix entries across engine passes.
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// Returns the total deterministic work units charged.
    pub fn work(&self) -> work::Units {
        self.work
    }

    /// Returns the work units attributable strictly to pivoting (excluding prologue passes).
    pub fn pivoting(&self) -> work::Units {
        self.pivoting
    }

    /// Returns a [`tally::Tally`] containing only the pivot and pivot-step counts.
    pub fn stepping(&self) -> tally::Tally {
        tally::Tally::engine(self.pivots, 0, 0, self.stepped)
    }

    /// Returns the full [`tally::Tally`] including priced, apart, and corrected sub-tallies.
    pub fn tally(&self) -> tally::Tally {
        tally::Tally::engine(
            self.pivots(),
            self.refactors(),
            self.refactored(),
            self.touched(),
        )
        .add(tally::Tally::priced(tally::Priced::engine(
            self.objective,
            self.bound,
        )))
        .add(tally::Tally::apart(tally::Apart::engine(
            self.factored,
            self.updated,
            self.eliminated,
            self.replaced,
        )))
        .add(tally::Tally::corrected(self.corrected))
    }

    // What the counts come to, refactorisations over `rows` rows each.
    pub(crate) fn of(counted: Counted, weights: work::Weights, rows: u64) -> Spent {
        let pivots = counted.pivots();
        let refactors = counted.refactors();
        let touched = counted.touched();
        let refactored = refactors.saturating_mul(rows);
        let work = work::Units::new(pivots.saturating_mul(u64::from(weights.pivot)))
            .add(weights.refactor(refactored))
            .add(weights.engine(touched, counted.objective(), counted.bound()))
            .add(weights.correction(counted.corrected()));
        let pivoting = work::Units::new(pivots.saturating_mul(u64::from(weights.pivot)))
            .add(weights.touched(counted.pivoting()));

        Spent {
            pivots,
            refactors,
            refactored,
            touched,
            objective: counted.objective(),
            bound: counted.bound(),
            factored: counted.factored(),
            eliminated: counted.eliminated(),
            replaced: counted.replaced(),
            updated: counted.updated(),
            corrected: counted.corrected(),
            stepped: counted.pivoting(),
            work,
            pivoting,
        }
    }

    // Two spans of work one after the other, each priced at its own rows.
    pub(crate) fn add(self, other: Spent) -> Spent {
        Spent {
            pivots: self.pivots.saturating_add(other.pivots),
            refactors: self.refactors.saturating_add(other.refactors),
            refactored: self.refactored.saturating_add(other.refactored),
            touched: self.touched.saturating_add(other.touched),
            objective: self.objective.saturating_add(other.objective),
            bound: self.bound.saturating_add(other.bound),
            factored: self.factored.saturating_add(other.factored),
            eliminated: self.eliminated.saturating_add(other.eliminated),
            replaced: self.replaced.saturating_add(other.replaced),
            updated: self.updated.saturating_add(other.updated),
            corrected: self.corrected.add(other.corrected),
            stepped: self.stepped.saturating_add(other.stepped),
            work: self.work.add(other.work),
            pivoting: self.pivoting.add(other.pivoting),
        }
    }
}

impl lp::NodeLp {
    /// Returns counter and diagnostic records for all engines retired by earlier rebuilds,
    /// oldest first.
    pub fn retired(&self) -> &[lp::Retired] {
        &self.retired
    }

    /// Returns aggregated diagnostics across all retired engines and the active engine.
    pub fn diagnostics(&self) -> counter::Diagnostics {
        self.retired
            .iter()
            .map(lp::Retired::diagnostics)
            .chain(std::iter::once(self.engine.diagnostics()))
            .fold(counter::Diagnostics::default(), |mut total, diagnostics| {
                total.absorb(&diagnostics);
                total
            })
    }

    /// Captures the current engine counter [`lp::Reading`].
    pub fn counters(&self) -> lp::Reading {
        lp::Reading::new(
            u32::try_from(self.retired.len()).unwrap_or(u32::MAX),
            self.engine.counters(),
        )
    }

    /// Prices all engine activity since `before`, spanning any intermediate engine rebuilds.
    pub fn spent(&self, weights: work::Weights, before: lp::Reading) -> Spent {
        if let Some((_, spent)) = Reckoning::new(self).across(weights, before) {
            return spent;
        }

        Spent::between(
            before.counters(),
            self.engine.counters(),
            weights,
            u64::from(self.engine.model().rows()),
        )
    }

    /// Prices engine activity since `before` and marks its work as already charged in the
    /// current slice.
    pub fn charge(&mut self, weights: work::Weights, before: lp::Reading) -> Spent {
        let spent = self.spent(weights, before);
        self.paid = self.paid.add(spent.work());

        spent
    }

    /// Settles all engine activity since `before`, returning total [`Spent`] and the
    /// remaining unpaid work units, and resets per-slice accumulators.
    pub fn settle(&mut self, weights: work::Weights, before: lp::Reading) -> (Spent, work::Units) {
        let rows = u64::from(self.engine.model().rows());
        if let Some((_, spent)) = Reckoning::new(self).across(weights, before) {
            let aside = Spent::of(std::mem::take(&mut self.aside), weights, rows);
            let unpaid = spent
                .work()
                .less(aside.work())
                .less(std::mem::replace(&mut self.paid, work::Units::new(0)));

            return (spent, unpaid);
        }
        let spent = self.spent(weights, before);
        let rest = Counted::between(before.counters(), self.engine.counters())
            .less(std::mem::take(&mut self.aside));
        let unpaid = Spent::of(rest, weights, rows)
            .work()
            .less(std::mem::replace(&mut self.paid, work::Units::new(0)));

        (spent, unpaid)
    }

    /// Computes unpaid engine work since `before` without resetting per-slice accumulators.
    pub fn unpaid(&self, weights: work::Weights, before: lp::Reading) -> work::Units {
        let rows = u64::from(self.engine.model().rows());
        if let Some((_, spent)) = Reckoning::new(self).across(weights, before) {
            let aside = Spent::of(self.aside, weights, rows);

            return spent.work().less(aside.work()).less(self.paid);
        }
        let rest = Counted::between(before.counters(), self.engine.counters()).less(self.aside);

        Spent::of(rest, weights, rows).work().less(self.paid)
    }

    /// Prices engine activity since `before` and sets its counts aside so slice settlement does
    /// not double-charge them.
    pub fn set_aside(&mut self, weights: work::Weights, before: lp::Reading) -> Spent {
        let counted = match Reckoning::new(self).across(weights, before) {
            Some((counted, _)) => counted,
            None => Counted::between(before.counters(), self.engine.counters()),
        };
        self.aside = self.aside.add(counted);

        Spent::of(counted, weights, u64::from(self.engine.model().rows()))
    }

    /// Returns the setup [`tally::Tally`] priced from the formulation's loaded nonzeros.
    pub fn setup(&self, weights: work::Weights) -> tally::Tally {
        let nonzeros = self.formulation.nonzeros();

        tally::Tally::charged(weights.scan(nonzeros)).add(tally::Tally::scan(nonzeros))
    }
}

// The engine work since a reading across every engine the node LP replaced since: each engine's
// part priced at its own rows.
struct Reckoning<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Reckoning<'a> {
    fn new(lp: &'a lp::NodeLp) -> Reckoning<'a> {
        Reckoning { lp }
    }

    fn across(&self, weights: work::Weights, before: lp::Reading) -> Option<(Counted, Spent)> {
        let now = self.lp.retired.len();
        let from = usize::try_from(before.engine()).unwrap_or(usize::MAX);
        if from >= now {
            return None;
        }
        let rows = u64::from(self.lp.engine.model().rows());
        let parts = self
            .lp
            .retired
            .iter()
            .enumerate()
            .skip(from)
            .map(|(at, retired)| {
                let start = match at == from {
                    true => before.counters(),
                    false => counter::Counters::default(),
                };

                (start, retired.counters(), retired.rows())
            })
            .chain(std::iter::once((
                counter::Counters::default(),
                self.lp.engine.counters(),
                rows,
            )));

        Some(parts.fold(
            (Counted::default(), Spent::default()),
            |(counted, spent), (start, end, rows)| {
                (
                    counted.add(Counted::between(start, end)),
                    spent.add(Spent::between(start, end, weights, rows)),
                )
            },
        ))
    }
}
