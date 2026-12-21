//! Deterministic segmented partial pricing (`CHUZC`), shortlist cache, and O(1) tabu filtering.
//!
//! Coordinates cyclic column selection with an O(1) bitmap tabu filter, bounded candidate
//! shortlist cache, Bland anti-cycling fallback, optional column active-set masking
//! (`partition::ColumnScope`), and delegation to [`weights::EdgeWeights`] for Steepest Edge / Devex scaling.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1):341-374.

mod score;

use milp_core::clock;

use self::score::{
    ScoreTable, insert_ranked, scan_contiguous_chunk8, score_candidate, update_best,
};
use crate::basis::{self, verification};
use crate::index::Key as _;
use crate::primal::{ratio, weights};
use crate::sparse::bitmap;
use crate::state::{self, partition};
use crate::{policy, scale, session, slot};

pub(crate) use super::weights::StepBoundary;

/// Bounded shortlist cache size kept warm across cyclic partial pricing slices.
const SHORTLIST_CAP: usize = 32;

/// Maximum shortlist pivots served between consecutive cyclic partial-pricing slice refreshes.
const SHORTLIST_AGE_CAP: u32 = 8;

/// Minimum cyclic pricing slice length (smoothly switches to full single-pass below `256` vars).
const MIN_SLICE_LEN: u32 = 256;

/// Target number of segments (`n / 16`) per cyclic step on large models.
const SLICE_DIVISOR: u32 = 16;

/// Selected entering nonbasic variable with directional sign.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entering {
    pub(crate) var: slot::Var,
    pub(crate) side: partition::Status,
    pub(crate) sign: ratio::MovementSign,
    pub(crate) reduced: f64,
}

/// Outcome of one segmented pricing slice or sweep.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PickOutcome {
    /// Selected an improving entering variable.
    Found(Entering),
    /// Completed a full cyclic revolution without finding any improving candidate.
    Optimal,
    /// Deterministic clock budget expired mid-sweep (exact `(cursor, sweep_remaining)` saved).
    Budget,
}

/// Environment passed into [`Pricing::pick_entering`].
pub(crate) struct PickEnv<'a> {
    pub(crate) state: &'a state::State,
    pub(crate) structurals: u32,
    pub(crate) dual_tol: f64,
    pub(crate) polish: ratio::PolishMode,
    pub(crate) retry_guard: Option<verification::RetryDualGuard<'a>>,
}

/// Drained pricing operation counters broken down for `DetClock` vs `Touched.linear.chuzr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkOps {
    /// Column scan ops not yet recorded on `DetClock`.
    pub(crate) unclocked_scans: u64,
    /// Total column scan ops accumulated since the last drain for `Touched.linear.chuzr`.
    pub(crate) chuzr_scans: u64,
    /// Edge-weight update operations consumed.
    pub(crate) updates: u64,
    /// Devex rectification count consumed.
    pub(crate) devex_resets: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScanLedger {
    unclocked: u64,
    chuzr: u64,
}

impl ScanLedger {
    #[inline]
    fn record(&mut self, ops: u64) {
        self.unclocked = self.unclocked.saturating_add(ops);
        self.chuzr = self.chuzr.saturating_add(ops);
    }

    #[inline]
    fn flush_to_clock(&mut self, clock: &mut clock::DetClock) {
        let ops = std::mem::take(&mut self.unclocked);
        if ops > 0 {
            clock.record(clock::CounterFamily::Engine, ops);
            clock.record(clock::CounterFamily::Scan, ops);
        }
    }
}

/// Primal partial pricing table, shortlist cache, O(1) tabu bitmap, and deterministic cyclic cursor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pricing {
    weights: weights::EdgeWeights,
    shortlist: Vec<slot::Var>,
    tabu_bitmap: bitmap::Bitmap,
    tabu_list: Vec<u32>,
    shortlist_age: u32,
    cursor: u32,
    sweep_remaining: u32,
    scans: ScanLedger,
}

impl Pricing {
    pub(crate) fn new(vars: u32, mode: policy::PrimalPricing) -> Pricing {
        Pricing {
            weights: weights::EdgeWeights::new(vars, mode),
            shortlist: Vec::with_capacity(SHORTLIST_CAP),
            tabu_bitmap: bitmap::Bitmap::new(vars),
            tabu_list: Vec::new(),
            shortlist_age: 0,
            cursor: 0,
            sweep_remaining: vars,
            scans: ScanLedger::default(),
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.weights
            .footprint()
            .saturating_add(self.shortlist.len() as u64)
            .saturating_add(self.tabu_list.len() as u64)
    }

    pub(crate) fn grow(&mut self, vars: u32) {
        self.weights.grow(vars);
        self.tabu_bitmap.resize(vars);
        self.reset_sweep(vars);
        self.shortlist.clear();
    }

    pub(crate) fn invalidate_shortlist(&mut self, vars: u32) {
        self.shortlist.clear();
        self.shortlist_age = 0;
        self.reset_sweep(vars);
    }

    pub(crate) fn mark_tabu_col(&mut self, var: slot::Var) {
        if let Ok(bit) = u32::try_from(var.slot())
            && self.tabu_bitmap.insert(bit)
        {
            self.tabu_list.push(bit);
        }
    }

    pub(crate) fn clear_tabu_cols(&mut self) {
        for bit in self.tabu_list.drain(..) {
            self.tabu_bitmap.remove(bit);
        }
    }

    pub(crate) fn has_tabu_cols(&self) -> bool {
        !self.tabu_list.is_empty()
    }

    #[inline]
    fn is_tabu_col(&self, var: slot::Var) -> bool {
        !self.tabu_list.is_empty()
            && u32::try_from(var.slot()).is_ok_and(|bit| self.tabu_bitmap.contains(bit))
    }

    pub(crate) fn reset_sweep(&mut self, vars: u32) {
        self.sweep_remaining = vars;
        if vars > 0 {
            self.cursor %= vars;
        } else {
            self.cursor = 0;
        }
    }

    pub(crate) fn mark_weights_for_reset(&mut self) {
        self.weights.mark_weights_for_reset();
    }

    pub(crate) fn has_pending_weight_reset(&self) -> bool {
        self.weights.has_pending_reset()
    }

    pub(crate) fn vars_len(&self) -> usize {
        self.weights.values().len()
    }

    fn clear_search_state(&mut self, vars: u32) {
        self.clear_tabu_cols();
        self.cursor = 0;
        self.invalidate_shortlist(vars);
    }

    pub(crate) fn reset_for_objective_replace(&mut self, vars: u32) {
        self.clear_search_state(vars);
    }

    pub(crate) fn reset_after_mutation(&mut self, vars: u32) {
        self.clear_search_state(vars);
        self.mark_weights_for_reset();
    }

    /// Records an external variable or row scan onto `DetClock` (`Engine` + `Scan`) and
    /// `Touched.linear.chuzr`.
    #[inline]
    pub(crate) fn record_external_scans(&mut self, ops: u64, clock: &mut clock::DetClock) {
        self.scans.record(ops);
        self.scans.flush_to_clock(clock);
    }

    pub(crate) fn take_work_ops(&mut self) -> WorkOps {
        let (updates, devex_resets) = self.weights.take_work_ops();
        WorkOps {
            unclocked_scans: std::mem::take(&mut self.scans.unclocked),
            chuzr_scans: std::mem::take(&mut self.scans.chuzr),
            updates,
            devex_resets,
        }
    }

    /// Seeds one deterministic chunk of column edge weights starting at `*next_idx`, returning `true`
    /// once the active `scope` is completely initialized.
    pub(crate) fn seed_weights_chunk_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
        next_idx: &mut u32,
    ) -> Result<bool, session::InvariantError> {
        if *next_idx == 0 {
            let vars = state.partition().vars();
            self.shortlist.clear();
            self.shortlist_age = 0;
            self.clear_tabu_cols();
            self.reset_sweep(vars);
        }
        let (ops, done) = self
            .weights
            .seed_weights_chunk_scoped(scaling, state, scope, next_idx)?;
        self.scans.record(ops);
        Ok(done)
    }

    pub(crate) fn admit_column(&mut self, var: slot::Var, norm_sq: f64) {
        self.weights.admit_column(var, norm_sq);
    }

    /// Selects an improving entering nonbasic candidate using deterministic segmented cyclic
    /// pricing + shortlist cache under [`ratio::PolishMode::Standard`], or smallest-index rule
    /// under [`ratio::PolishMode::BlandStrict`].
    pub(crate) fn pick_entering(
        &mut self,
        env: PickEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
        mut poll_budget: impl FnMut(&mut clock::DetClock) -> bool,
    ) -> Result<PickOutcome, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::pick_entering",
        };
        let total_vars = env.state.partition().vars();
        let scope_len = scope.candidate_len(total_vars, env.structurals);
        if total_vars == 0 || scope_len == 0 {
            return Ok(PickOutcome::Optimal);
        }

        if env.polish == ratio::PolishMode::BlandStrict {
            return self.pick_bland(env, scope, clock, &mut poll_budget);
        }

        let domain = env.state.domain();
        let table = ScoreTable {
            state: env.state,
            sides: env.state.partition().side_slice(),
            reduced: env.state.price().reduced_slice(),
            weights: self.weights.values(),
            primals: env.state.primal().values(),
            domain,
            fixed: domain.fixed_bitmap(),
            retry_guard: env.retry_guard,
        };
        if table.sides.len() < total_vars as usize
            || table.reduced.len() < total_vars as usize
            || table.weights.len() < total_vars as usize
            || table.primals.len() < total_vars as usize
        {
            return Err(missing);
        }

        let mut best: Option<(Entering, f64)> = None;
        let mut refreshed = [slot::Var::from_slot(0); SHORTLIST_CAP];
        let mut refreshed_scores = [0.0_f64; SHORTLIST_CAP];
        let mut refreshed_len = 0_usize;

        for &var in &self.shortlist {
            self.scans.record(1);
            if !scope.allows(var, env.structurals) || self.is_tabu_col(var) {
                continue;
            }
            if let Some((cand, score)) = score_candidate(var, &table, env.dual_tol)? {
                update_best(&mut best, cand, score);
                insert_ranked(
                    &mut refreshed,
                    &mut refreshed_scores,
                    &mut refreshed_len,
                    var,
                    score,
                );
            }
        }

        if self.shortlist_age < SHORTLIST_AGE_CAP
            && let Some((winner, _)) = best
        {
            self.scans.flush_to_clock(clock);
            self.shortlist_age = self.shortlist_age.saturating_add(1);
            self.sync_shortlist(&refreshed, refreshed_len);
            return Ok(PickOutcome::Found(winner));
        }
        self.shortlist_age = 0;

        if self.sweep_remaining > scope_len {
            self.sweep_remaining = scope_len;
        }
        if self.cursor >= scope_len {
            self.cursor %= scope_len;
        }

        let slice_len = ((scope_len.saturating_add(SLICE_DIVISOR - 1)) / SLICE_DIVISOR)
            .max(MIN_SLICE_LEN)
            .min(scope_len);

        while self.sweep_remaining > 0 {
            let chunk = self.sweep_remaining.min(slice_len);
            let next_cursor = self.cursor.checked_add(chunk);
            let fast_contiguous = matches!(scope, partition::ColumnScope::All)
                && table.retry_guard.is_none()
                && table.fixed.1 == 0
                && !self.has_tabu_cols()
                && !table.domain.has_free_steered()
                && next_cursor.is_some_and(|end_u32| end_u32 <= scope_len);
            if fast_contiguous && let Some(end_u32) = next_cursor {
                let start = usize::try_from(self.cursor).map_err(|_| missing)?;
                let end = usize::try_from(end_u32).map_err(|_| missing)?;
                self.cursor = if end_u32 >= scope_len { 0 } else { end_u32 };
                self.sweep_remaining = self.sweep_remaining.saturating_sub(chunk);
                self.scans.record(u64::from(chunk));
                scan_contiguous_chunk8(
                    start,
                    (
                        table.sides.get(start..end).ok_or(missing)?,
                        table.reduced.get(start..end).ok_or(missing)?,
                        table.weights.get(start..end).ok_or(missing)?,
                    ),
                    env.dual_tol,
                    &mut best,
                    (&mut refreshed, &mut refreshed_scores, &mut refreshed_len),
                )?;
            } else {
                for _ in 0..chunk {
                    let slot = self.cursor;
                    self.cursor = if slot + 1 >= scope_len { 0 } else { slot + 1 };
                    self.sweep_remaining = self.sweep_remaining.saturating_sub(1);
                    self.scans.record(1);

                    let var = scope.candidate_var(slot, env.structurals).ok_or(missing)?;
                    if !scope.allows(var, env.structurals) || self.is_tabu_col(var) {
                        continue;
                    }
                    if let Some((cand, score)) = score_candidate(var, &table, env.dual_tol)? {
                        update_best(&mut best, cand, score);
                        insert_ranked(
                            &mut refreshed,
                            &mut refreshed_scores,
                            &mut refreshed_len,
                            var,
                            score,
                        );
                    }
                }
            }

            // Record completed slice scans onto DetClock before checking budget so QuantizedCap
            // triggers mid-sweep rather than after scanning all `0..scope_len`.
            self.scans.flush_to_clock(clock);
            if let Some((winner, _)) = best {
                self.sync_shortlist(&refreshed, refreshed_len);
                return Ok(PickOutcome::Found(winner));
            }
            if poll_budget(clock) {
                self.sync_shortlist(&refreshed, refreshed_len);
                return Ok(PickOutcome::Budget);
            }
        }

        self.scans.flush_to_clock(clock);
        self.sync_shortlist(&refreshed, refreshed_len);
        match best {
            Some((winner, _)) => Ok(PickOutcome::Found(winner)),
            None => Ok(PickOutcome::Optimal),
        }
    }

    fn pick_bland(
        &mut self,
        env: PickEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
        poll_budget: &mut impl FnMut(&mut clock::DetClock) -> bool,
    ) -> Result<PickOutcome, session::InvariantError> {
        let missing = session::InvariantError {
            at: "primal_pricing::pick_bland",
        };
        let total_vars = env.state.partition().vars();
        let scope_len = scope.candidate_len(total_vars, env.structurals);
        let domain = env.state.domain();
        let table = ScoreTable {
            state: env.state,
            sides: env.state.partition().side_slice(),
            reduced: env.state.price().reduced_slice(),
            weights: self.weights.values(),
            primals: env.state.primal().values(),
            domain,
            fixed: domain.fixed_bitmap(),
            retry_guard: env.retry_guard,
        };
        if table.sides.len() < total_vars as usize
            || table.reduced.len() < total_vars as usize
            || table.primals.len() < total_vars as usize
        {
            return Err(missing);
        }

        let mut scanned_slice = 0_u32;
        for pos in 0..scope_len {
            self.scans.record(1);
            scanned_slice = scanned_slice.saturating_add(1);
            let var = scope.candidate_var(pos, env.structurals).ok_or(missing)?;
            if !scope.allows(var, env.structurals) || self.is_tabu_col(var) {
                if scanned_slice >= MIN_SLICE_LEN {
                    scanned_slice = 0;
                    self.scans.flush_to_clock(clock);
                    if poll_budget(clock) {
                        return Ok(PickOutcome::Budget);
                    }
                }
                continue;
            }
            if let Some((cand, _)) = score_candidate(var, &table, env.dual_tol)? {
                self.scans.flush_to_clock(clock);
                return Ok(PickOutcome::Found(cand));
            }
            if scanned_slice >= MIN_SLICE_LEN {
                scanned_slice = 0;
                self.scans.flush_to_clock(clock);
                if poll_budget(clock) {
                    return Ok(PickOutcome::Budget);
                }
            }
        }
        self.scans.flush_to_clock(clock);
        Ok(PickOutcome::Optimal)
    }

    /// Updates PSE or Devex column weights immediately BEFORE LU eta update while `basis`
    /// still holds `B_old` (`workspace.column()` = `alpha`, `workspace.row()` = `v_N`), confined
    /// to `scope`.
    pub(crate) fn update_after_pivot_scoped(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &state::State,
        entering: slot::Var,
        leaving: (slot::Position, slot::Var, f64),
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let scans = self
            .weights
            .update_after_pivot_scoped(basis, scaling, state, entering, leaving, scope)?;
        self.scans.record(scans);
        self.reset_sweep(state.partition().vars());
        Ok(())
    }

    /// Evaluates adaptive crossover switching between Steepest Edge and Devex across interval
    /// boundaries, keeping Devex resets restricted to `scope`.
    pub(crate) fn observe_crossover_step_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        step_class: ratio::StepClass,
        boundary: StepBoundary,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        let scans = self
            .weights
            .observe_crossover_step_scoped(scaling, state, step_class, boundary, scope)?;
        self.scans.record(scans);
        Ok(())
    }

    fn sync_shortlist(&mut self, items: &[slot::Var; SHORTLIST_CAP], len: usize) {
        self.shortlist.clear();
        for &v in items.iter().take(len) {
            self.shortlist.push(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pricing;
    use crate::primal::weights;
    use crate::state::partition;
    use crate::{scale, session, state};

    impl Pricing {
        pub(crate) fn weights_ref(&self) -> &weights::EdgeWeights {
            &self.weights
        }

        pub(crate) fn weights_mut(&mut self) -> &mut weights::EdgeWeights {
            &mut self.weights
        }

        pub(crate) fn sweep_remaining(&self) -> u32 {
            self.sweep_remaining
        }

        pub(crate) fn seed_weights_scoped(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            scope: partition::ColumnScope<'_>,
        ) -> Result<(), session::InvariantError> {
            let mut next_idx = 0_u32;
            while !self.seed_weights_chunk_scoped(scaling, state, scope, &mut next_idx)? {}
            Ok(())
        }
    }
}
