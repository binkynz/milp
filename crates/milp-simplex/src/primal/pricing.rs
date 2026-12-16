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

use milp_core::clock;

use crate::basis::{self, verification, workspace};
use crate::index::Key as _;
use crate::primal::{ratio, weights};
use crate::sparse::bitmap;
use crate::state::{self, domain, partition};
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

    #[cfg(test)]
    pub(crate) fn weights_ref(&self) -> &weights::EdgeWeights {
        &self.weights
    }

    #[cfg(test)]
    pub(crate) fn weights_mut(&mut self) -> &mut weights::EdgeWeights {
        &mut self.weights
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

    pub(crate) fn reset_after_mutation(&mut self, vars: u32) {
        self.clear_tabu_cols();
        self.cursor = 0;
        self.invalidate_shortlist(vars);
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

    /// Seeds initial column edge weights from scaling column norms or unit Devex reference weights
    /// restricted to `scope`.
    #[cfg(test)]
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
            let fast_contiguous = matches!(scope, partition::ColumnScope::All)
                && table.retry_guard.is_none()
                && table.fixed.1 == 0
                && !self.has_tabu_cols()
                && !table.domain.has_free_steered()
                && self.cursor + chunk <= scope_len;
            if fast_contiguous {
                let start = self.cursor as usize;
                let end = start + chunk as usize;
                self.cursor = if self.cursor + chunk >= scope_len {
                    0
                } else {
                    self.cursor + chunk
                };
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

struct ScoreTable<'a> {
    state: &'a state::State,
    sides: &'a [i8],
    reduced: &'a [f64],
    weights: &'a [f64],
    primals: &'a [f64],
    domain: &'a domain::Domain,
    fixed: (&'a bitmap::Bitmap, u32),
    retry_guard: Option<verification::RetryDualGuard<'a>>,
}

fn score_candidate(
    var: slot::Var,
    table: &ScoreTable<'_>,
    dual_tol: f64,
) -> Result<Option<(Entering, f64)>, session::InvariantError> {
    let missing = session::InvariantError {
        at: "primal_pricing::score_candidate",
    };
    let slot = var.slot();
    let side_tag = *table.sides.get(slot).ok_or(missing)?;
    if side_tag == 0 {
        return Ok(None);
    }
    let (fixed, fixed_count) = table.fixed;
    if fixed_count > 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
        return Ok(None);
    }
    let d = *table.reduced.get(slot).ok_or(missing)?;
    if !d.is_finite() {
        return Err(missing);
    }
    let x = *table.primals.get(slot).ok_or(missing)?;
    let (status, sign, viol) = if table.domain.is_free_interior(var, x) {
        if d < 0.0 {
            (partition::Status::Lower, ratio::MovementSign::Increase, -d)
        } else if d > 0.0 {
            (partition::Status::Upper, ratio::MovementSign::Decrease, d)
        } else {
            return Ok(None);
        }
    } else {
        let (status, sign) = if side_tag > 0 {
            (partition::Status::Lower, ratio::MovementSign::Increase)
        } else {
            (partition::Status::Upper, ratio::MovementSign::Decrease)
        };
        (status, sign, -f64::from(side_tag) * d)
    };
    if viol <= dual_tol {
        let Some(guard) = table.retry_guard else {
            return Ok(None);
        };
        let col_tol = guard.effective_tolerance(var, dual_tol);
        if viol <= col_tol || !guard.is_acting(table.state, var, viol)? {
            return Ok(None);
        }
    }
    let weight = table
        .weights
        .get(slot)
        .copied()
        .unwrap_or(weights::WEIGHT_FLOOR)
        .max(weights::WEIGHT_FLOOR);
    let score = (viol * viol) / weight;
    Ok(Some((
        Entering {
            var,
            side: status,
            sign,
            reduced: d,
        },
        score,
    )))
}

fn update_best(best: &mut Option<(Entering, f64)>, cand: Entering, score: f64) {
    let replace = match best {
        None => true,
        Some((prev, prev_score)) => score
            .total_cmp(prev_score)
            .then_with(|| prev.var.cmp(&cand.var))
            .is_gt(),
    };
    if replace {
        *best = Some((cand, score));
    }
}

fn scan_contiguous_chunk8(
    start: usize,
    (sides, reduced, weights): (&[i8], &[f64], &[f64]),
    dual_tol: f64,
    best: &mut Option<(Entering, f64)>,
    (refreshed, refreshed_scores, refreshed_len): (
        &mut [slot::Var; SHORTLIST_CAP],
        &mut [f64; SHORTLIST_CAP],
        &mut usize,
    ),
) -> Result<(), session::InvariantError> {
    let missing = session::InvariantError {
        at: "primal_pricing::scan_contiguous_chunk8",
    };
    let (side_chunks, side_rem) = sides.as_chunks::<8>();
    let (d_chunks, d_rem) = reduced.as_chunks::<8>();
    let (w_chunks, w_rem) = weights.as_chunks::<8>();
    let mut base = u32::try_from(start).map_err(|_| missing)?;

    let make_entering = |slot_u32: u32, side_tag: i8, d: f64| {
        let var = slot::Var::from_slot(slot_u32);
        let (status, sign) = if side_tag > 0 {
            (partition::Status::Lower, ratio::MovementSign::Increase)
        } else {
            (partition::Status::Upper, ratio::MovementSign::Decrease)
        };
        Entering {
            var,
            side: status,
            sign,
            reduced: d,
        }
    };

    let mut chunk_scores = [0.0_f64; 8];
    let mut chunk_vars = [slot::Var::from_slot(0); 8];
    for ((sc, dc), wc) in side_chunks.iter().zip(d_chunks).zip(w_chunks) {
        let mut active_mask = 0_u8;
        for (lane, ((&s, &d), &w)) in sc.iter().zip(dc).zip(wc).enumerate() {
            if !d.is_finite() {
                return Err(missing);
            }
            let viol = if s == 0 { 0.0 } else { -f64::from(s) * d };
            let active = s != 0 && viol > dual_tol;
            active_mask |= u8::from(active) << lane;
            if let (Some(dst_s), Some(dst_v)) =
                (chunk_scores.get_mut(lane), chunk_vars.get_mut(lane))
            {
                *dst_s = if active {
                    (viol * viol) / w.max(weights::WEIGHT_FLOOR)
                } else {
                    f64::NEG_INFINITY
                };
                *dst_v =
                    slot::Var::from_slot(base.saturating_add(u32::try_from(lane).unwrap_or(0)));
            }
        }
        if active_mask != 0 {
            let mut m = active_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let s = *chunk_scores.get(lane).ok_or(missing)?;
                let v = *chunk_vars.get(lane).ok_or(missing)?;
                insert_ranked(refreshed, refreshed_scores, refreshed_len, v, s);
            }
            if let Some((win_score, win_var)) =
                workspace::select_best_chunked8(&chunk_scores, &chunk_vars)
                && win_score > f64::NEG_INFINITY
            {
                let lane = win_var.slot().saturating_sub(base as usize);
                if (active_mask & (1_u8 << lane)) != 0 {
                    let s = *sc.get(lane).ok_or(missing)?;
                    let d = *dc.get(lane).ok_or(missing)?;
                    update_best(
                        best,
                        make_entering(u32::try_from(win_var.slot()).map_err(|_| missing)?, s, d),
                        win_score,
                    );
                }
            }
        }
        base = base.saturating_add(8);
    }
    for (offset, ((&s, &d), &w)) in (0_u32..).zip(side_rem.iter().zip(d_rem).zip(w_rem)) {
        if !d.is_finite() {
            return Err(missing);
        }
        let viol = if s == 0 { 0.0 } else { -f64::from(s) * d };
        if s != 0 && viol > dual_tol {
            let slot_u32 = base.saturating_add(offset);
            let score = (viol * viol) / w.max(weights::WEIGHT_FLOOR);
            let cand = make_entering(slot_u32, s, d);
            update_best(best, cand, score);
            insert_ranked(refreshed, refreshed_scores, refreshed_len, cand.var, score);
        }
    }
    Ok(())
}

fn insert_ranked(
    items: &mut [slot::Var; SHORTLIST_CAP],
    scores: &mut [f64; SHORTLIST_CAP],
    len: &mut usize,
    var: slot::Var,
    score: f64,
) {
    if items.iter().take(*len).any(|&v| v == var) {
        return;
    }
    if *len < SHORTLIST_CAP {
        if let (Some(dst_v), Some(dst_s)) = (items.get_mut(*len), scores.get_mut(*len)) {
            *dst_v = var;
            *dst_s = score;
            *len += 1;
        }
    } else if let Some((worst_idx, _)) =
        scores
            .iter()
            .take(*len)
            .enumerate()
            .min_by(|(ia, a), (ib, b)| {
                a.total_cmp(b).then_with(|| {
                    let va = items.get(*ib).copied().unwrap_or(var);
                    let vb = items.get(*ia).copied().unwrap_or(var);
                    va.cmp(&vb)
                })
            })
    {
        let worst_s = scores.get(worst_idx).copied().unwrap_or(0.0);
        let worst_v = items.get(worst_idx).copied().unwrap_or(var);
        if score
            .total_cmp(&worst_s)
            .then_with(|| worst_v.cmp(&var))
            .is_gt()
            && let (Some(dst_v), Some(dst_s)) =
                (items.get_mut(worst_idx), scores.get_mut(worst_idx))
        {
            *dst_v = var;
            *dst_s = score;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::primal::{acceptance, pricing, ratio};
    use crate::state::partition;
    use crate::{basis, counter, policy, scale, slot, state};

    #[test]
    fn pse_updates_match_direct_recomputation_and_active_mask_excludes_columns() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        let x2 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 2), (x2, 3)]),
            row::Range::AtMost(10),
        )
        .unwrap();
        b.row(
            fixture::terms([(x0, 2), (x1, 1), (x2, 4)]),
            row::Range::AtMost(10),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x0, -3), (x1, -10), (x2, -20)]))
            .unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let vars = st.partition().vars();
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::SteepestEdge);
        let mut adapter = acceptance::PricingAdapter::new(&mut pr, vars);
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        let flips: Vec<slot::Var> = [x0, x1, x2]
            .into_iter()
            .map(slot::Var::from)
            .filter(|&v| st.partition().status(v).ok() == Some(partition::Status::Upper))
            .collect();
        if !flips.is_empty() {
            bs.ftran_flip(&scaling, &st, &flips).unwrap();
            let _ = st.placement().flip(&flips, bs.workspace().flip()).unwrap();
        }
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

        pr.seed_weights_scoped(&scaling, &st, partition::ColumnScope::All)
            .unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Mask out x2 so only x0 or x1 can be chosen.
        let mask = [true, true, false];
        let pick = pr
            .pick_entering(
                pricing::PickEnv {
                    state: &st,
                    structurals: scaling.structurals(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                partition::ColumnScope::Mask(&mask),
                &mut clk,
                |_| false,
            )
            .unwrap();
        let pricing::PickOutcome::Found(entering) = pick else {
            panic!("expected Found candidate, got {pick:?}");
        };
        assert_ne!(entering.var, slot::Var::from(x2));

        let pos0 = slot::Position::from_slot(0);
        let leaving = st.partition().basic_at(pos0).unwrap();
        bs.ftran_column(&scaling, entering.var).unwrap();
        let alpha_p = bs.workspace().column().value(pos0).unwrap();
        bs.btran_unit(pos0).unwrap();
        bs.price_indexed(&scaling, &st).unwrap();
        st.placement()
            .pivot(
                pos0,
                entering.var,
                bs.workspace().column(),
                partition::Status::Upper,
            )
            .unwrap();
        let theta_d = entering.reduced / alpha_p;
        {
            let ws = bs.workspace();
            st.step_duals_primal(theta_d, ws.rho(), ws.row(), (entering.var, leaving))
                .unwrap();
        }
        pr.update_after_pivot_scoped(
            &mut bs,
            &scaling,
            &st,
            entering.var,
            (pos0, leaving, alpha_p),
            partition::ColumnScope::All,
        )
        .unwrap();
        let _ = bs.primal_exchange(pos0, entering.var).unwrap();

        for slot in 0..vars {
            let var = slot::Var::from_slot(slot);
            if st.partition().status(var).unwrap() == partition::Status::Basic(pos0)
                || st.partition().status(var).unwrap()
                    == partition::Status::Basic(slot::Position::from_slot(1))
            {
                continue;
            }
            bs.ftran_column(&scaling, var).unwrap();
            let norm_sq: f64 = bs.workspace().column().entries().map(|(_, a)| a * a).sum();
            let expected = (1.0 + norm_sq).max(1.0);
            let stored = *pr.weights_ref().values().get(var.slot()).unwrap();
            assert!(
                (stored - expected).abs() <= 1e-9 * expected,
                "weight mismatch on {var:?}: stored={stored}, expected={expected}"
            );
        }
    }

    #[test]
    fn pick_entering_flushes_scans_and_honors_mid_sweep_det_clock_budget() {
        // Construct >256 columns so cyclic pricing scans slice-by-slice.
        // Only the last column has negative reduced cost; slice 0 scans non-improving columns
        // and must flush to DetClock and stop with `PickOutcome::Budget` mid-sweep.
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..1024)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        b.row(
            fixture::terms(cols.iter().map(|&c| (c, 1))),
            row::Range::AtMost(100),
        )
        .unwrap();
        let last = *cols.last().unwrap();
        let mut terms: Vec<_> = cols
            .iter()
            .take(cols.len().saturating_sub(1))
            .map(|&c| (c, 1_i64))
            .collect();
        terms.push((last, -1));
        let (b, _) = b.objective(fixture::terms(terms)).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let vars = st.partition().vars();
        for slot in 0..cols.len() {
            let var = slot::Var::from_slot(u32::try_from(slot).unwrap());
            st.set_reduced(var, if slot + 1 == cols.len() { -1.0 } else { 1.0 })
                .unwrap();
        }
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        let weights = clock::FamilyWeights::default()
            .with(clock::CounterFamily::Engine, 4096)
            .with(clock::CounterFamily::Scan, 4096);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1));

        let pick = pr
            .pick_entering(
                pricing::PickEnv {
                    state: &st,
                    structurals: scaling.structurals(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                partition::ColumnScope::All,
                frame.clock_mut(),
                |c| c.is_frame_expired(),
            )
            .unwrap();
        assert!(matches!(pick, pricing::PickOutcome::Budget));
        assert!(frame.clock_mut().is_frame_expired());
        assert!(pr.sweep_remaining > 0 && pr.sweep_remaining < vars);
    }

    #[test]
    fn tabu_cols_bitmap_filters_and_resets_cleanly() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(10))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -10), (x1, -2)])).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let x0_var = slot::Var::from(x0);
        let x1_var = slot::Var::from(x1);
        st.set_reduced(x0_var, -10.0).unwrap();
        st.set_reduced(x1_var, -2.0).unwrap();

        let vars = st.partition().vars();
        let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        pr.mark_tabu_col(x0_var);
        assert!(pr.has_tabu_cols());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let first = pr
            .pick_entering(
                pricing::PickEnv {
                    state: &st,
                    structurals: scaling.structurals(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                partition::ColumnScope::All,
                &mut clk,
                |_| false,
            )
            .unwrap();
        let pricing::PickOutcome::Found(cand1) = first else {
            panic!("expected x1 candidate");
        };
        assert_eq!(cand1.var, x1_var);

        pr.clear_tabu_cols();
        assert!(!pr.has_tabu_cols());
        pr.invalidate_shortlist(vars);
        let second = pr
            .pick_entering(
                pricing::PickEnv {
                    state: &st,
                    structurals: scaling.structurals(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                partition::ColumnScope::All,
                &mut clk,
                |_| false,
            )
            .unwrap();
        let pricing::PickOutcome::Found(cand2) = second else {
            panic!("expected x0 candidate after clearing tabu");
        };
        assert_eq!(cand2.var, x0_var);
    }
}
