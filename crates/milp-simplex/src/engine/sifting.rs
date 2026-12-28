//! Active-column-mask sifting over one live [`EngineState`] and [`SolveEnv`].
//!
//! Zero sub-model rebuilding (`Model::builder()`) and zero warm-basis lifting occur:
//! [`ColumnView`] tracks an active subset [`BitSet<LpCol>`] and passes it straight to
//! [`dual::solve_dual_masked`]. Pricing and cooldown purging read `iterate.reduced_costs`
//! directly, `tick(ops)` stops propagate immediately, and terminal verification always
//! delegates to [`dual::solve_dual`] on the full model.

mod pricing;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::util::{sort_by_score_desc, usize_to_u64};

use self::pricing::Candidate;
use crate::counter::{RunControl, StopKind};
use crate::engine::dual;
use crate::engine::kernel::SolveEnv;
use crate::engine::phase::PhaseOutcome;
use crate::engine::state::{EngineState, SimplexWorkspace, Status};
use crate::error::{Error, TableKind};
use crate::slot::{LpCol, LpRow, SubCol, structural_col};

/// Columns per row above which sifting runs before full dual simplex.
const WIDE_RATIO: usize = 2;
/// Maximum sifting rounds before delegating to full dual simplex.
const MAX_ROUNDS: u32 = 200;
/// Scan operations batched between cooperative stop polls.
const POLL_OPS: usize = 4_096;
/// Smallest seed and pricing batch.
const MIN_BATCH: usize = 8;
/// Seed columns per row.
const SEED_PER_ROW: usize = 2;
/// Working-set size below which nothing is purged.
const MIN_PURGE_SIZE: usize = 64;
/// Working-set columns per row above which inactive columns are purged.
const PURGE_PER_ROW: usize = 4;
/// Cooldown rounds before a newly added column may be purged again.
const PURGE_COOLDOWN: u32 = 2;
/// Reduced cost relative to column cost below which a column stays active.
const KEEP_REDUCED_COST: f64 = 1e-3;

/// Active-column purge round and capacity threshold.
#[derive(Clone, Copy, Debug)]
struct PurgeLimits {
    round: u32,
    incoming: usize,
    limit: usize,
}

/// Active-column mask over an immutable full model and live basis/iterate.
#[derive(Clone, Debug)]
struct ColumnView {
    active: BitSet<LpCol>,
    sub_cols: IndexVec<SubCol, LpCol>,
    added_round: IndexVec<LpCol, u32>,
    purged: BitSet<LpCol>,
}

impl ColumnView {
    fn new(var_count_u32: u32, var_count: usize) -> ColumnView {
        ColumnView {
            active: BitSet::new(var_count_u32),
            sub_cols: IndexVec::new(),
            added_round: IndexVec::constant(var_count, 0),
            purged: BitSet::new(var_count_u32),
        }
    }

    fn rebuild_list(&mut self) -> Result<(), Error> {
        self.sub_cols = IndexVec::try_from_iter(self.active.iter())?;
        Ok(())
    }

    fn insert(&mut self, col: LpCol, round: u32) {
        let _ = self.active.insert(col);
        if let Some(slot) = self.added_round.get_mut(col) {
            *slot = round;
        }
    }

    fn len(&self) -> usize {
        self.sub_cols.len()
    }

    fn admit_candidates(&mut self, priced: &mut Vec<Candidate>, round: u32) -> Result<(), Error> {
        for cand in priced.drain(..) {
            self.insert(cand.col, round);
        }
        self.rebuild_list()
    }

    fn seed(
        &mut self,
        env: SolveEnv<'_>,
        state: &EngineState,
        seed_target: usize,
        pending_ops: &mut ScanMeter,
    ) -> Result<(), Error> {
        let var_count = env.lp.var_count();
        let mut ranked = Vec::with_capacity(var_count);
        for col_idx in 0..var_count {
            let lp_col = TableKind::SiftingVars.key_from_usize::<LpCol>(col_idx)?;
            let col = structural_col(lp_col);
            let status = state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let cost = env.lp.var_cost(lp_col).ok_or(Error::DimensionMismatch)?;
            let score = match status {
                Status::Basic { .. } => f64::INFINITY,
                Status::SuperBasic => f64::MAX,
                Status::AtLower => -cost,
                Status::AtUpper => cost,
                Status::Fixed => f64::NEG_INFINITY,
            };
            ranked.push(Candidate { col: lp_col, score });
        }
        sort_by_score_desc(&mut ranked, |c| c.score, |c| c.col);
        for cand in ranked.iter().take(seed_target) {
            self.insert(cand.col, 0);
        }
        self.rebuild_list()?;
        pending_ops.0 = pending_ops.0.saturating_add(ranked.len());
        Ok(())
    }

    /// Drops idle nonbasic columns past cooldown reading `iterate.reduced_costs` directly.
    fn purge_inactive(
        &mut self,
        env: SolveEnv<'_>,
        state: &EngineState,
        limits: PurgeLimits,
        pending_ops: &mut ScanMeter,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let size = self.len().saturating_add(limits.incoming);
        if size <= limits.limit {
            return Ok(None);
        }
        let mut idle: Vec<Candidate> = Vec::new();
        for &lp_col in self.sub_cols.as_slice() {
            let ext = structural_col(lp_col);
            if state.basis.partition().is_basic(ext) || self.purged.contains(lp_col) {
                continue;
            }
            let added_at = self.added_round.get(lp_col).copied().unwrap_or(0);
            if limits.round.saturating_sub(added_at) < PURGE_COOLDOWN {
                continue;
            }
            let rc = state
                .iterate
                .reduced_costs
                .get(ext)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let cost = env.lp.var_cost(lp_col).ok_or(Error::DimensionMismatch)?;
            let score = rc.abs();
            if score
                .total_cmp(&(KEEP_REDUCED_COST * (1.0 + cost.abs())))
                .is_gt()
            {
                idle.push(Candidate { col: lp_col, score });
            }
            if let Some(stop) = pending_ops.tick(1, control) {
                return Ok(Some(stop));
            }
        }
        if let Some(stop) = pending_ops.flush(control) {
            return Ok(Some(stop));
        }
        sort_by_score_desc(&mut idle, |c| c.score, |c| c.col);
        for cand in idle.iter().take(size.saturating_sub(limits.limit / 2)) {
            let _ = self.active.remove(cand.col);
            let _ = self.purged.insert(cand.col);
        }
        self.rebuild_list()?;
        Ok(None)
    }

    fn price_inactive(
        &self,
        env: SolveEnv<'_>,
        state: &EngineState,
        batch: &mut pricing::PriceBatch<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        pricing::price_inactive(env, state, &self.active, batch, control)
    }

    fn price_farkas_inactive(
        &self,
        env: SolveEnv<'_>,
        state: &EngineState,
        farkas: &IndexVec<LpRow, f64>,
        batch: &mut pricing::PriceBatch<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        pricing::price_farkas_inactive(env, state, farkas, &self.active, batch, control)
    }
}

/// Solves a wide LP via active-column-mask sifting over a single live basis and iterate.
pub(crate) fn solve_sifting(
    env: SolveEnv<'_>,
    state: &mut EngineState,
    workspace: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    let var_count = env.lp.var_count();
    let row_count = env.lp.row_count();
    let wide = var_count > row_count.saturating_mul(WIDE_RATIO);
    let seed_target = row_count.saturating_mul(SEED_PER_ROW).max(MIN_BATCH);
    if !wide || seed_target >= var_count {
        return dual::solve_dual(env, state, workspace, control);
    }
    let var_count_u32 = TableKind::SiftingVars.checked_len(var_count)?;
    let mut col_view = ColumnView::new(var_count_u32, var_count);
    let mut pending_ops = ScanMeter(0);

    col_view.seed(env, state, seed_target, &mut pending_ops)?;
    if let Some(stop) = pending_ops.flush(control) {
        return Ok(PhaseOutcome::Stopped(stop));
    }

    let mut priced: Vec<Candidate> = Vec::new();
    let batch_limit = row_count.max(MIN_BATCH);
    let purge_limit = row_count.saturating_mul(PURGE_PER_ROW).max(MIN_PURGE_SIZE);

    for round in 1..=MAX_ROUNDS {
        let outcome =
            dual::solve_dual_masked(env, state, workspace, Some(&col_view.active), control)?;
        match outcome {
            PhaseOutcome::Optimal => {
                let mut batch = pricing::PriceBatch {
                    limit: batch_limit,
                    out: &mut priced,
                    pending_ops: &mut pending_ops,
                };
                if let Some(stop) = col_view.price_inactive(env, state, &mut batch, control)? {
                    return Ok(PhaseOutcome::Stopped(stop));
                }
                if priced.is_empty() {
                    break;
                }
                let limits = PurgeLimits {
                    round,
                    incoming: priced.len(),
                    limit: purge_limit,
                };
                if let Some(stop) =
                    col_view.purge_inactive(env, state, limits, &mut pending_ops, control)?
                {
                    return Ok(PhaseOutcome::Stopped(stop));
                }
                col_view.admit_candidates(&mut priced, round)?;
            }
            PhaseOutcome::PrimalInfeasible { farkas } => {
                let mut batch = pricing::PriceBatch {
                    limit: batch_limit,
                    out: &mut priced,
                    pending_ops: &mut pending_ops,
                };
                if let Some(stop) =
                    col_view.price_farkas_inactive(env, state, &farkas, &mut batch, control)?
                {
                    return Ok(PhaseOutcome::Stopped(stop));
                }
                if priced.is_empty() {
                    break;
                }
                col_view.admit_candidates(&mut priced, round)?;
            }
            PhaseOutcome::Stopped(stop) => return Ok(PhaseOutcome::Stopped(stop)),
            PhaseOutcome::DualInfeasible { .. } | PhaseOutcome::NumericalLimit => break,
        }
    }

    dual::solve_dual(env, state, workspace, control)
}

pub(super) struct ScanMeter(usize);

impl ScanMeter {
    pub(super) fn tick(&mut self, ops: usize, control: &mut RunControl<'_>) -> Option<StopKind> {
        self.0 = self.0.saturating_add(ops);
        if self.0 < POLL_OPS {
            return None;
        }
        self.flush(control)
    }

    pub(super) fn flush(&mut self, control: &mut RunControl<'_>) -> Option<StopKind> {
        let ops = std::mem::take(&mut self.0);
        if ops > 0 {
            let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(ops)));
        }
        control.stop_reason()
    }
}

#[cfg(test)]
mod tests;
