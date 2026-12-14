//! Working-set maintenance, scaled column-norm caching, and tenure purging for column sifting.
//!
//! Tracks the active structural column mask and ascending column index list `W_k` beside
//! precomputed scaled Euclidean column norms and per-column aging counters, enabling incremental
//! seed selection (`O(nnz)` metered in fixed batches) and stale-nonbasic purging with hysteresis
//! while never evicting basic variables or modified iterates.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::index::Key as _;
use crate::state::{self, partition};
use crate::{model, policy, scale, session, slot};

/// Deterministic column batch size for incremental L2 norm initialization.
pub(crate) const NORM_BATCH: u32 = 256;

/// Deterministic column batch size for incremental seed scoring.
pub(crate) const SEED_BATCH: u32 = 512;

/// Minimum nonbasic reduced-cost violation ratio required to trigger tenure aging (`* dual_tol`).
const PURGE_SLACK_MULTIPLIER: f64 = 1_000.0;

#[derive(Clone, Debug, PartialEq)]
struct SeedCandidate {
    score: f64,
    var: slot::Var,
}

impl Eq for SeedCandidate {}

impl Ord for SeedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.var.cmp(&self.var))
    }
}

impl PartialOrd for SeedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Incremental state for selecting the initial working set `W_0` deterministically across chunks.
#[derive(Clone, Debug)]
pub(crate) struct SeedBuilder {
    next_col: u32,
    target: usize,
    best_row_col: Vec<Option<(f64, slot::Var)>>,
    heap: BinaryHeap<Reverse<SeedCandidate>>,
}

impl SeedBuilder {
    pub(crate) fn new(rows: u32, structurals: u32, multiplier: u32) -> SeedBuilder {
        let m = rows as usize;
        let n = structurals as usize;
        let scaled_target = m.saturating_mul(multiplier.max(1) as usize);
        let target = scaled_target.max(m.min(n)).min(n);

        SeedBuilder {
            next_col: 0,
            target,
            best_row_col: vec![None; m],
            heap: BinaryHeap::with_capacity(target.saturating_add(1)),
        }
    }

    pub(crate) fn target(&self) -> usize {
        self.target
    }

    pub(crate) fn is_finished(&self, structurals: u32) -> bool {
        self.next_col >= structurals
    }
}

/// Active column working set `W_k`, precomputed scaled norms, and aging state.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WorkingSet {
    structurals: u32,
    rows: u32,
    vars: u32,
    mask: Vec<bool>,
    active_struct: Vec<slot::Var>,
    col_norms: Vec<f64>,
    stale_rounds: Vec<u16>,
    admitted_round: Vec<u32>,
    round_snapshot: Vec<(slot::Var, partition::Status)>,
}

impl WorkingSet {
    pub(crate) fn new(structurals: u32, rows: u32) -> WorkingSet {
        let vars = structurals.saturating_add(rows);
        let mut mask = vec![false; vars as usize];
        if let Some(logicals) = mask.get_mut(structurals as usize..) {
            logicals.fill(true);
        }
        WorkingSet {
            structurals,
            rows,
            vars,
            mask,
            active_struct: Vec::new(),
            col_norms: vec![1.0; structurals as usize],
            stale_rounds: vec![0; structurals as usize],
            admitted_round: vec![0; structurals as usize],
            round_snapshot: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn structurals(&self) -> u32 {
        self.structurals
    }

    #[inline]
    pub(crate) fn active_len(&self) -> usize {
        self.active_struct.len()
    }

    #[inline]
    pub(crate) fn active_structurals(&self) -> &[slot::Var] {
        &self.active_struct
    }

    #[inline]
    pub(crate) fn is_active(&self, var: slot::Var) -> bool {
        self.mask.get(var.slot()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn norm_of(&self, var: slot::Var) -> f64 {
        self.col_norms.get(var.slot()).copied().unwrap_or(1.0)
    }

    #[inline]
    pub(crate) fn scope(&self) -> partition::ColumnScope<'_> {
        partition::ColumnScope::WorkingSet {
            mask: &self.mask,
            structurals: &self.active_struct,
        }
    }

    /// Computes scaled Euclidean norms `||a_tilde_j||_2` for one batch starting at `*next_col`,
    /// returning `(scan_ops, finished)`.
    pub(crate) fn init_norms_step(
        &mut self,
        scaling: &scale::Scaling,
        next_col: &mut u32,
    ) -> Result<(u64, bool), session::InvariantError> {
        let missing = session::InvariantError {
            at: "sifting_working_set::init_norms",
        };
        let end = next_col.saturating_add(NORM_BATCH).min(self.structurals);
        let by_col = scaling.by_column();
        let mut ops = 0_u64;

        for col in *next_col..end {
            let (_, vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(vals.len() as u64 + 1);
            let norm = stable_l2_norm(vals);
            let slot_dst = self.col_norms.get_mut(col as usize).ok_or(missing)?;
            *slot_dst = norm;
        }
        *next_col = end;
        Ok((ops, *next_col >= self.structurals))
    }

    /// Advances initial `W_0` scoring by one deterministic column batch, returning `scan_ops`.
    pub(crate) fn seed_step(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        seed: &mut SeedBuilder,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "sifting_working_set::seed_step",
        };
        let end = seed
            .next_col
            .saturating_add(SEED_BATCH)
            .min(self.structurals);
        let sides = state.partition().side_slice();
        let costs = state.costs().working_values();
        let primals = state.primal().values();
        let domain = state.domain();
        let (fixed, fixed_count) = domain.fixed_bitmap();
        let by_col = scaling.by_column();
        let mut ops = 0_u64;

        for col in seed.next_col..end {
            ops = ops.saturating_add(1);
            let var = slot::Var::from_slot(col);
            let side = *sides.get(col as usize).ok_or(missing)?;
            if side == 0 {
                continue;
            }
            if fixed_count > 0 && fixed.contains(col) {
                continue;
            }
            let cost = *costs.get(col as usize).ok_or(missing)?;
            let x = *primals.get(col as usize).ok_or(missing)?;
            let norm = self.norm_of(var).max(1.0);
            let is_free = domain.is_free_interior(var, x);
            let desire = if is_free {
                cost.abs() / norm
            } else {
                -f64::from(side) * cost / norm
            };
            if !desire.is_finite() {
                continue;
            }

            if seed.target > 0 {
                let cand = SeedCandidate { score: desire, var };
                if seed.heap.len() < seed.target {
                    seed.heap.push(Reverse(cand));
                } else if let Some(Reverse(worst)) = seed.heap.peek()
                    && cand > *worst
                {
                    let _ = seed.heap.pop();
                    seed.heap.push(Reverse(cand));
                }
            }

            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64);
            let row_cost = cost / norm;
            let prefer = if is_free {
                -cost.abs() / norm
            } else {
                row_cost
            };
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                if val == 0.0 || model.ranges().get(row).is_none() {
                    continue;
                }
                let r_slot = row.slot();
                if let Some(cell) = seed.best_row_col.get_mut(r_slot) {
                    let replace = match *cell {
                        None => true,
                        Some((best_s, best_v)) => {
                            prefer.total_cmp(&best_s) == Ordering::Less
                                || (prefer.total_cmp(&best_s) == Ordering::Equal && var < best_v)
                        }
                    };
                    if replace {
                        *cell = Some((prefer, var));
                    }
                }
            }
        }
        seed.next_col = end;
        Ok(ops)
    }

    /// Materializes `W_0` from completed `seed` alongside every currently basic structural variable.
    pub(crate) fn finalize_seed(
        &mut self,
        partition: &partition::Partition,
        seed: &mut SeedBuilder,
    ) {
        self.mask.fill(false);
        if let Some(logicals) = self.mask.get_mut(self.structurals as usize..) {
            logicals.fill(true);
        }
        self.stale_rounds.fill(0);
        self.admitted_round.fill(0);
        self.active_struct.clear();

        let struct_usize = self.structurals as usize;
        for &basic in partition.basic_slice() {
            if basic.slot() < struct_usize {
                self.mark_active(basic, 0);
            }
        }
        for slot in seed.best_row_col.iter().flatten() {
            let var = slot.1;
            if var.slot() < struct_usize {
                self.mark_active(var, 0);
            }
        }
        let max_size = seed.target.max(self.active_struct.len());
        let mut ranked: Vec<SeedCandidate> = seed.heap.drain().map(|Reverse(c)| c).collect();
        ranked.sort_by(|a, b| b.cmp(a));
        for cand in ranked {
            if self.active_struct.len() >= max_size {
                break;
            }
            if cand.var.slot() < struct_usize {
                self.mark_active(cand.var, 0);
            }
        }
        self.active_struct.sort_unstable();
        self.active_struct.dedup();
    }

    /// Synchronizes all currently basic structural columns into `W_k` cleanly (`O(|B| + |W_k|)`).
    pub(crate) fn sync_basics(&mut self, partition: &partition::Partition, round: u32) {
        let struct_usize = self.structurals as usize;
        let mut added = false;
        for &basic in partition.basic_slice() {
            if basic.slot() < struct_usize && !self.is_active(basic) {
                self.mark_active(basic, round);
                added = true;
            }
        }
        if added {
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
    }

    /// Captures pre-round statuses for active structural columns (`O(|W_k|)`).
    pub(crate) fn capture_round_snapshot(&mut self, partition: &partition::Partition) {
        self.round_snapshot.clear();
        self.round_snapshot.reserve(self.active_struct.len());
        for &var in &self.active_struct {
            if let Ok(status) = partition.status(var) {
                self.round_snapshot.push((var, status));
            }
        }
    }

    /// Ages inactive unpromising nonbasic columns and evicts stale ones cleanly with hysteresis,
    /// returning the count of purged columns. Never evicts basics, moved interiors, or columns
    /// with small reduced costs.
    pub(crate) fn purge_stale(
        &mut self,
        state: &state::State,
        policy: &policy::SiftingPolicy,
        (primal_tol, dual_tol): (f64, f64),
        round: u32,
    ) -> u32 {
        let min_keep = (self.rows as usize)
            .saturating_mul(policy.seed_multiplier.max(1) as usize)
            .min(self.structurals as usize);
        let tenure = u16::try_from(policy.purge_tenure.max(1)).unwrap_or(u16::MAX);
        let partition = state.partition();
        let domain = state.domain();
        let sides = partition.side_slice();
        let reduced = state.price().reduced_slice();
        let primals = state.primal().values();

        let slack_threshold = -(dual_tol * PURGE_SLACK_MULTIPLIER).max(1e-5);
        let mut purged = 0_u32;
        let mut remaining = self.active_struct.len();
        let mut kept = Vec::with_capacity(self.active_struct.len());

        let mut snap_idx = 0_usize;
        for &var in &self.active_struct {
            let slot = var.slot();
            while snap_idx < self.round_snapshot.len()
                && self
                    .round_snapshot
                    .get(snap_idx)
                    .is_some_and(|&(sv, _)| sv < var)
            {
                snap_idx = snap_idx.saturating_add(1);
            }
            let prev_status = self
                .round_snapshot
                .get(snap_idx)
                .filter(|&&(sv, _)| sv == var)
                .map(|&(_, st)| st);

            let cur_status = partition.status(var).ok();
            let side = sides.get(slot).copied().unwrap_or(0);
            let admitted_recently = self
                .admitted_round
                .get(slot)
                .copied()
                .is_some_and(|r| r >= round.saturating_sub(1));
            let moved = cur_status != prev_status;
            let x = primals.get(slot).copied().unwrap_or(0.0);
            let is_interior = domain.is_free_interior(var, x);
            let tol = primal_tol.max(1e-12);
            let at_rest = cur_status
                .and_then(|st| domain.rest(var, st).ok().flatten())
                .is_some_and(|rest| (x - rest).abs() <= tol * (1.0 + rest.abs()))
                || (is_interior && x == 0.0);

            if side == 0 || admitted_recently || moved || !at_rest || is_interior {
                if let Some(age) = self.stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                kept.push(var);
                continue;
            }

            let d = reduced.get(slot).copied().unwrap_or(0.0);
            let signed_slack = -f64::from(side) * d;
            if signed_slack >= slack_threshold {
                if let Some(age) = self.stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                kept.push(var);
                continue;
            }

            let next_age = if let Some(age) = self.stale_rounds.get_mut(slot) {
                *age = age.saturating_add(1);
                *age
            } else {
                0
            };
            if next_age >= tenure && remaining > min_keep {
                if let Some(bit) = self.mask.get_mut(slot) {
                    *bit = false;
                }
                if let Some(age) = self.stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                remaining = remaining.saturating_sub(1);
                purged = purged.saturating_add(1);
            } else {
                kept.push(var);
            }
        }

        self.active_struct = kept;
        self.round_snapshot.clear();
        purged
    }

    /// Admits `vars` into `W_k`, recording `round` hysteresis and maintaining ascending `active_struct`.
    pub(crate) fn admit(&mut self, vars: &[slot::Var], round: u32) -> u32 {
        let mut admitted = 0_u32;
        for &var in vars {
            if var.slot() < self.structurals as usize && !self.is_active(var) {
                self.mark_active(var, round);
                admitted = admitted.saturating_add(1);
            }
        }
        if admitted > 0 {
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
        admitted
    }

    fn mark_active(&mut self, var: slot::Var, round: u32) {
        let slot = var.slot();
        if let Some(bit) = self.mask.get_mut(slot)
            && !*bit
        {
            *bit = true;
            self.active_struct.push(var);
        }
        if let Some(age) = self.stale_rounds.get_mut(slot) {
            *age = 0;
        }
        if let Some(r) = self.admitted_round.get_mut(slot) {
            *r = round;
        }
    }
}

fn stable_l2_norm(vals: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in vals {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;
    for &v in vals {
        let ratio = v * inv;
        sum_sq += ratio * ratio;
    }
    let norm = max_abs * sum_sq.sqrt();
    if norm.is_finite() { norm } else { max_abs }
}
