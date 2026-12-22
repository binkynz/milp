//! Working-set maintenance, scaled column-norm caching, and tenure purging for column sifting.
//!
//! Tracks the active structural column mask and ascending column index list `W_k` beside
//! precomputed scaled Euclidean column norms and per-column aging counters, enabling incremental
//! seed selection (`O(nnz)` metered in fixed batches) and stale-nonbasic purging with hysteresis
//! while never evicting basic variables or modified iterates.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use milp_core::index::Key as _;

use crate::session::snapshot;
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
    col_nnz: Vec<u32>,
    active_nnz: u64,
    stale_rounds: Vec<u16>,
    admitted_round: Vec<u32>,
    round_snapshot: Vec<(slot::Var, snapshot::Status)>,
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
            col_nnz: vec![0; structurals as usize],
            active_nnz: 0,
            stale_rounds: vec![0; structurals as usize],
            admitted_round: vec![0; structurals as usize],
            round_snapshot: Vec::new(),
        }
    }

    /// Resizes tables in place only when model dimensions changed, returning exact entry count
    /// touched when resizing (0 when already sized).
    pub(crate) fn ensure_dimensions(&mut self, structurals: u32, rows: u32) -> u64 {
        let vars = structurals.saturating_add(rows);
        if self.structurals == structurals && self.rows == rows && self.vars == vars {
            self.active_struct.clear();
            self.round_snapshot.clear();
            self.active_nnz = 0;
            return 0;
        }
        self.structurals = structurals;
        self.rows = rows;
        self.vars = vars;
        self.mask.resize(vars as usize, false);
        if let Some(logicals) = self.mask.get_mut(structurals as usize..) {
            logicals.fill(true);
        }
        self.active_struct.clear();
        self.col_norms.resize(structurals as usize, 1.0);
        self.col_nnz.resize(structurals as usize, 0);
        self.active_nnz = 0;
        self.stale_rounds.resize(structurals as usize, 0);
        self.admitted_round.resize(structurals as usize, 0);
        self.round_snapshot.clear();
        u64::from(structurals).saturating_add(u64::from(rows))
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
    pub(crate) fn scope(&self) -> partition::scope::ColumnScope<'_> {
        partition::scope::ColumnScope::WorkingSet {
            mask: &self.mask,
            structurals: &self.active_struct,
            nonzeros: self.active_nnz,
        }
    }

    /// Computes scaled Euclidean norms `||a_tilde_j||_2`, records column nonzeros, and resets
    /// per-column masks and tenure counters for one batch starting at `*next_col`, returning
    /// `(scan_ops, finished)`.
    pub(crate) fn init_norms_step(
        &mut self,
        scaling: &scale::Scaling,
        next_col: &mut u32,
    ) -> Result<(u64, bool), session::InvariantError> {
        let missing = session::InvariantError {
            at: "sifting_working_set::init_norms",
        };
        let mut ops = 0_u64;
        if *next_col == 0 {
            self.active_struct.clear();
            self.round_snapshot.clear();
            self.active_nnz = 0;
            if let Some(logicals) = self.mask.get_mut(self.structurals as usize..) {
                logicals.fill(true);
            }
            ops = ops.saturating_add(u64::from(self.rows));
        }

        let start = *next_col;
        let end = start.saturating_add(NORM_BATCH).min(self.structurals);
        let start_idx = start as usize;
        let end_idx = end as usize;
        let by_col = scaling.by_column();

        let norms_win = self.col_norms.get_mut(start_idx..end_idx).ok_or(missing)?;
        let nnz_win = self.col_nnz.get_mut(start_idx..end_idx).ok_or(missing)?;
        if let Some(mask_win) = self.mask.get_mut(start_idx..end_idx) {
            mask_win.fill(false);
        }
        if let Some(stale_win) = self.stale_rounds.get_mut(start_idx..end_idx) {
            stale_win.fill(0);
        }
        if let Some(round_win) = self.admitted_round.get_mut(start_idx..end_idx) {
            round_win.fill(0);
        }
        for (col, (norm_dst, nnz_dst)) in (start..end).zip(norms_win.iter_mut().zip(nnz_win)) {
            let (_, vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(vals.len() as u64 + 2);
            *norm_dst = stable_l2_norm(vals);
            *nnz_dst = u32::try_from(vals.len()).unwrap_or(u32::MAX);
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
        let start = seed.next_col;
        let end = start.saturating_add(SEED_BATCH).min(self.structurals);
        let start_idx = start as usize;
        let end_idx = end as usize;
        let sides = state.partition().side_slice();
        let costs = state.costs().working_values();
        let primals = state.primal().values();
        let domain = state.domain();
        let (fixed, fixed_count) = domain.fixed_bitmap();
        let by_col = scaling.by_column();
        let sides_win = sides.get(start_idx..end_idx).ok_or(missing)?;
        let costs_win = costs.get(start_idx..end_idx).ok_or(missing)?;
        let primals_win = primals.get(start_idx..end_idx).ok_or(missing)?;
        let norms_win = self.col_norms.get(start_idx..end_idx).ok_or(missing)?;
        let mut ops = 0_u64;

        for (col, (((&side, &cost), &x), &raw_norm)) in (start..end).zip(
            sides_win
                .iter()
                .zip(costs_win)
                .zip(primals_win)
                .zip(norms_win),
        ) {
            ops = ops.saturating_add(1);
            if side == 0 {
                continue;
            }
            if fixed_count > 0 && fixed.contains(col) {
                continue;
            }
            let var = slot::Var::from_slot(col);
            let norm = raw_norm.max(1.0);
            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64);
            let col_scale = (col_rows.len().max(1) as f64).sqrt();
            let denom = norm * col_scale;
            let is_free = domain.is_free_interior(var, x);
            let desire = if is_free {
                cost.abs() / denom
            } else {
                -f64::from(side) * cost / denom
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

            let row_cost = cost / denom;
            let prefer = if is_free {
                -cost.abs() / denom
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

    /// Materializes `W_0` from completed `seed` alongside every currently basic structural variable,
    /// returning deterministic work units consumed.
    pub(crate) fn finalize_seed(
        &mut self,
        partition: &partition::Partition,
        seed: &mut SeedBuilder,
    ) -> u64 {
        self.active_struct.clear();
        self.active_nnz = 0;

        let struct_usize = self.structurals as usize;
        let basic_slice = partition.basic_slice();
        let mut ops = u64::try_from(basic_slice.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(seed.best_row_col.len()).unwrap_or(u64::MAX));
        for &basic in basic_slice {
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
        ops = ops.saturating_add(
            u64::try_from(ranked.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2),
        );
        ranked.sort_by(|a, b| b.cmp(a));
        for cand in ranked {
            if self.active_struct.len() >= max_size {
                break;
            }
            if cand.var.slot() < struct_usize {
                self.mark_active(cand.var, 0);
            }
        }
        ops = ops.saturating_add(
            u64::try_from(self.active_struct.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2),
        );
        self.active_struct.sort_unstable();
        self.active_struct.dedup();
        ops
    }

    /// Synchronizes all currently basic structural columns into `W_k` cleanly (`O(|B| + |W_k|)`),
    /// returning work units consumed.
    pub(crate) fn sync_basics(&mut self, partition: &partition::Partition, round: u32) -> u64 {
        let struct_usize = self.structurals as usize;
        let basic_slice = partition.basic_slice();
        let mut ops = u64::try_from(basic_slice.len()).unwrap_or(u64::MAX);
        let mut added = false;
        for &basic in basic_slice {
            if basic.slot() < struct_usize && !self.is_active(basic) {
                self.mark_active(basic, round);
                added = true;
            }
        }
        if added {
            ops = ops.saturating_add(
                u64::try_from(self.active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(2),
            );
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
        ops
    }

    /// Captures pre-round statuses for active structural columns (`O(|W_k|)`), returning work
    /// units consumed.
    pub(crate) fn capture_round_snapshot(&mut self, partition: &partition::Partition) -> u64 {
        self.round_snapshot.clear();
        self.round_snapshot.reserve(self.active_struct.len());
        for &var in &self.active_struct {
            if let Ok(status) = partition.status(var) {
                self.round_snapshot
                    .push((var, snapshot::Status::from(status)));
            }
        }
        u64::try_from(self.active_struct.len()).unwrap_or(u64::MAX)
    }

    /// Captures pre-round statuses for active structural columns from Dual subproblem status tracking,
    /// returning work units consumed.
    pub(crate) fn capture_dual_sub_snapshot(
        &mut self,
        parent_statuses: &[snapshot::Status],
    ) -> u64 {
        self.round_snapshot.clear();
        self.round_snapshot.reserve(self.active_struct.len());
        for &var in &self.active_struct {
            if let Some(&status) = parent_statuses.get(var.slot()) {
                self.round_snapshot.push((var, status));
            }
        }
        u64::try_from(self.active_struct.len()).unwrap_or(u64::MAX)
    }

    /// Ages inactive unpromising nonbasic columns and evicts stale ones cleanly with hysteresis,
    /// returning `(purged_count, scan_ops)`. Never evicts basics, moved interiors, or columns with
    /// small reduced costs.
    pub(crate) fn purge_stale(
        &mut self,
        state: &state::State,
        policy: &policy::SiftingPolicy,
        (primal_tol, dual_tol): (f64, f64),
        round: u32,
    ) -> (u32, u64) {
        let partition = state.partition();
        let domain = state.domain();
        let sides = partition.side_slice();
        let reduced = state.price().reduced_slice();
        let primals = state.primal().values();
        let tol = primal_tol.max(1e-12);

        self.purge_with_probe(policy, dual_tol, round, None, |var, prev_status| {
            let slot = var.slot();
            let cur_p_status = partition.status(var).ok();
            let cur_status = cur_p_status.map(snapshot::Status::from);
            let side = sides.get(slot).copied().unwrap_or(0);
            let moved = cur_status != prev_status;
            let x = primals.get(slot).copied().unwrap_or(0.0);
            let is_interior = domain.is_free_interior(var, x);
            let at_rest = cur_p_status
                .and_then(|st| domain.rest(var, st).ok().flatten())
                .is_some_and(|rest| (x - rest).abs() <= tol * (1.0 + rest.abs()))
                || (is_interior && x == 0.0);
            PurgeProbe {
                side,
                protect: moved || !at_rest || is_interior,
                reduced: reduced.get(slot).copied().unwrap_or(0.0),
            }
        })
    }

    /// Dual-subproblem variant of [`WorkingSet::purge_stale`] reading converged subproblem statuses
    /// from `parent_statuses` and collecting purged structural columns directly into `purged_out`,
    /// returning `(purged_count, scan_ops)`.
    pub(crate) fn purge_stale_dual_sub(
        &mut self,
        state: &state::State,
        parent_statuses: &[snapshot::Status],
        policy: &policy::SiftingPolicy,
        dual_tol: f64,
        round: u32,
        purged_out: &mut Vec<slot::Var>,
    ) -> (u32, u64) {
        purged_out.clear();
        let reduced = state.price().reduced_slice();

        self.purge_with_probe(
            policy,
            dual_tol,
            round,
            Some(purged_out),
            |var, prev_status| {
                let slot = var.slot();
                let cur_status = parent_statuses.get(slot).copied();
                let side = match cur_status {
                    Some(snapshot::Status::Lower) => 1_i8,
                    Some(snapshot::Status::Upper) => -1_i8,
                    Some(snapshot::Status::Basic) | None => 0_i8,
                };
                PurgeProbe {
                    side,
                    protect: cur_status != prev_status,
                    reduced: reduced.get(slot).copied().unwrap_or(0.0),
                }
            },
        )
    }

    fn purge_with_probe(
        &mut self,
        policy: &policy::SiftingPolicy,
        dual_tol: f64,
        round: u32,
        mut purged_out: Option<&mut Vec<slot::Var>>,
        probe: impl Fn(slot::Var, Option<snapshot::Status>) -> PurgeProbe,
    ) -> (u32, u64) {
        let min_keep = (self.rows as usize)
            .saturating_mul(policy.seed_multiplier.max(1) as usize)
            .min(self.structurals as usize);
        let tenure = u16::try_from(policy.purge_tenure.max(1)).unwrap_or(u16::MAX);
        let slack_threshold = -(dual_tol * PURGE_SLACK_MULTIPLIER).max(1e-5);
        let mut purged = 0_u32;
        let mut remaining = self.active_struct.len();
        let ops = u64::try_from(remaining).unwrap_or(u64::MAX);
        let mut active = std::mem::take(&mut self.active_struct);
        let round_snapshot = &self.round_snapshot;
        let admitted_round = &self.admitted_round;
        let stale_rounds = &mut self.stale_rounds;
        let mask = &mut self.mask;
        let col_nnz = &self.col_nnz;
        let active_nnz = &mut self.active_nnz;
        let prev_round = round.saturating_sub(1);

        let mut snap_idx = 0_usize;
        active.retain(|&var| {
            let slot = var.slot();
            while snap_idx < round_snapshot.len()
                && round_snapshot
                    .get(snap_idx)
                    .is_some_and(|&(sv, _)| sv < var)
            {
                snap_idx = snap_idx.saturating_add(1);
            }
            let prev_status = round_snapshot
                .get(snap_idx)
                .filter(|&&(sv, _)| sv == var)
                .map(|&(_, st)| st);
            let admitted_recently = admitted_round
                .get(slot)
                .copied()
                .is_some_and(|r| r >= prev_round);
            let cand = probe(var, prev_status);
            let keep_active = if cand.side == 0 || admitted_recently || cand.protect {
                true
            } else {
                -f64::from(cand.side) * cand.reduced >= slack_threshold
            };
            if keep_active {
                if let Some(age) = stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                return true;
            }

            let next_age = if let Some(age) = stale_rounds.get_mut(slot) {
                *age = age.saturating_add(1);
                *age
            } else {
                0
            };
            if next_age >= tenure && remaining > min_keep {
                if let Some(bit) = mask.get_mut(slot)
                    && *bit
                {
                    *bit = false;
                    let nnz = u64::from(col_nnz.get(slot).copied().unwrap_or(0));
                    *active_nnz = active_nnz.saturating_sub(nnz);
                }
                if let Some(age) = stale_rounds.get_mut(slot) {
                    *age = 0;
                }
                remaining = remaining.saturating_sub(1);
                purged = purged.saturating_add(1);
                if let Some(out) = purged_out.as_deref_mut() {
                    out.push(var);
                }
                false
            } else {
                true
            }
        });

        self.active_struct = active;
        self.round_snapshot.clear();
        (purged, ops)
    }

    /// Admits `vars` into `W_k`, recording `round` hysteresis and maintaining ascending `active_struct`,
    /// returning `(admitted_count, scan_ops)`.
    pub(crate) fn admit(&mut self, vars: &[slot::Var], round: u32) -> (u32, u64) {
        let mut admitted = 0_u32;
        let mut ops = u64::try_from(vars.len()).unwrap_or(u64::MAX);
        for &var in vars {
            if var.slot() < self.structurals as usize && !self.is_active(var) {
                self.mark_active(var, round);
                admitted = admitted.saturating_add(1);
            }
        }
        if admitted > 0 {
            ops = ops.saturating_add(
                u64::try_from(self.active_struct.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(2),
            );
            self.active_struct.sort_unstable();
            self.active_struct.dedup();
        }
        (admitted, ops)
    }

    fn mark_active(&mut self, var: slot::Var, round: u32) {
        let slot = var.slot();
        if let Some(bit) = self.mask.get_mut(slot)
            && !*bit
        {
            *bit = true;
            self.active_struct.push(var);
            let nnz = u64::from(self.col_nnz.get(slot).copied().unwrap_or(0));
            self.active_nnz = self.active_nnz.saturating_add(nnz);
        }
        if let Some(age) = self.stale_rounds.get_mut(slot) {
            *age = 0;
        }
        if let Some(r) = self.admitted_round.get_mut(slot) {
            *r = round;
        }
    }
}

struct PurgeProbe {
    side: i8,
    protect: bool,
    reduced: f64,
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
