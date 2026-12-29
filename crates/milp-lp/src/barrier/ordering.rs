//! Deterministic approximate minimum-degree (AMD) fill-reducing ordering, shared priority
//! queue, and dense-column splitting (`DenseSplit`) for the barrier normal equations `A D A^T`.

pub(super) mod cost;
mod graph;
pub(super) mod nd;

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::index::{BitSet, IndexVec, TableKind, define_index_id};
use milp_core::util::usize_to_u64;

use self::graph::{QuotientGraph, QuotientScratch};
use super::standard::{StandardForm, StdCol};
use crate::error::Error;
use crate::lp::FACTOR_BLOCK_FLOPS;

define_index_id! {
    /// Permuted elimination-order row index inside the barrier normal equations.
    pub(super) struct PermRow;
}

define_index_id! {
    /// Index into the dense Sherman-Morrison-Woodbury column complement.
    pub(super) struct DenseColIdx;
}

const DEFAULT_MIN_ROWS_FOR_SPLIT: usize = 32;
const DEFAULT_MIN_COL_NNZ_FLOOR: usize = 20;
const SMW_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Reusable generation-stamp tracker avoiding `O(dim)` mark clears between steps.
pub(super) struct StampMask {
    mark: Vec<usize>,
    stamp: usize,
}

impl StampMask {
    pub(super) fn new(dim: usize) -> Self {
        Self {
            mark: vec![0_usize; dim],
            stamp: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.mark.len()
    }

    pub(super) fn next_stamp(&mut self) -> usize {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    pub(super) fn is_marked(&self, idx: usize, stamp: usize) -> Result<bool, Error> {
        Ok(*self.mark.get(idx).ok_or(Error::DimensionMismatch)? == stamp)
    }

    pub(super) fn mark_if_unmarked(&mut self, idx: usize, stamp: usize) -> Result<bool, Error> {
        let slot = self.mark.get_mut(idx).ok_or(Error::DimensionMismatch)?;
        if *slot == stamp {
            Ok(false)
        } else {
            *slot = stamp;
            Ok(true)
        }
    }
}

/// Cooperative work accumulator flushing block-calibrated counts to [`RunControl`].
pub(super) struct OpsMeter {
    ops_acc: u64,
    family: CounterFamily,
}

impl OpsMeter {
    pub(super) const fn new(family: CounterFamily) -> Self {
        Self { ops_acc: 0, family }
    }

    pub(super) fn add(&mut self, delta: u64) {
        self.ops_acc = self.ops_acc.saturating_add(delta);
    }

    pub(super) const fn take(&mut self) -> u64 {
        let out = self.ops_acc;
        self.ops_acc = 0;
        out
    }

    pub(super) fn charge_if_large(
        &mut self,
        threshold: u64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if self.ops_acc >= threshold {
            self.flush(control)?;
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        if self.ops_acc == 0 {
            return Ok(());
        }
        let charge = self.ops_acc;
        self.ops_acc = 0;
        let scaled = if matches!(self.family, CounterFamily::Factorisation) {
            charge.div_ceil(FACTOR_BLOCK_FLOPS).max(1)
        } else {
            charge
        };
        control
            .charge_ops_or_stop(self.family, Ops::new(scaled))
            .map_err(Into::into)
    }
}

/// Permutation pair mapping between original row indices and elimination order.
///
/// `perm[new] = old` and `inv_perm[old] = new`, validated as a bijection on construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Ordering {
    perm: IndexVec<PermRow, LpRow>,
    inv_perm: IndexVec<LpRow, PermRow>,
}

impl Ordering {
    /// Deterministic dense-hub postponement threshold shared by quotient-graph AMD/AMF and Nested
    /// Dissection (`max(64, 6 * floor(sqrt(dim)))`).
    #[must_use]
    pub(super) const fn dense_hub_threshold(dim: usize) -> usize {
        let scaled = dim.isqrt().saturating_mul(6);
        if scaled > 64 { scaled } else { 64 }
    }

    /// Constructs a validated bijection `perm` / `inv_perm` on `0..perm.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if lengths differ or indices do not form a bijection.
    pub(super) fn new(
        perm: IndexVec<PermRow, LpRow>,
        inv_perm: IndexVec<LpRow, PermRow>,
    ) -> Result<Self, Error> {
        let dim = perm.len();
        if inv_perm.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        for (new_row, &old_row) in perm.iter() {
            if inv_perm.get(old_row).copied() != Some(new_row) {
                return Err(Error::DimensionMismatch);
            }
        }
        Ok(Self { perm, inv_perm })
    }

    /// Identity permutation on `0..dim`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `dim` exceeds `u32::MAX`.
    pub(super) fn identity(dim: usize) -> Result<Self, Error> {
        let dim_u32 = TableKind::Rows.check_u32(dim)?;
        let mut perm = IndexVec::with_capacity(dim);
        let mut inv_perm = IndexVec::with_capacity(dim);
        for i in 0..dim_u32 {
            let _ = perm.push(LpRow::new(i))?;
            let _ = inv_perm.push(PermRow::new(i))?;
        }
        Ok(Self { perm, inv_perm })
    }

    /// Forward permutation `perm[new] = old`.
    #[must_use]
    pub(super) const fn perm(&self) -> &IndexVec<PermRow, LpRow> {
        &self.perm
    }

    /// Inverse permutation `inv_perm[old] = new`.
    #[must_use]
    pub(super) const fn inv_perm(&self) -> &IndexVec<LpRow, PermRow> {
        &self.inv_perm
    }

    /// Runs the shared flat-arena quotient-graph ordering driver with caller-supplied initial and
    /// dynamic pivot scoring functions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
    /// when `control` stops.
    pub(super) fn run_quotient(
        adj: &Adjacency,
        init_score: impl Fn(usize) -> u64,
        score_fn: impl Fn(&ElemStats, usize) -> u64,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let dim = adj.dim();
        if dim <= 2 {
            return Self::identity(dim);
        }
        let mut scratch = QuotientScratch::new(dim);
        let (mut graph, postponed) = QuotientGraph::from_adjacency(
            adj,
            Self::dense_hub_threshold(dim),
            &mut scratch,
            control,
        )?;
        let mut queue = ScoreQueue::new(dim);
        for u in 0..dim {
            if graph.is_alive(u)? {
                queue.push_initial(u, init_score(graph.degree(u)?))?;
            }
        }

        let mut perm: IndexVec<PermRow, LpRow> = IndexVec::with_capacity(dim);
        let mut inv_perm: IndexVec<LpRow, PermRow> = IndexVec::try_constant(dim, PermRow::new(0))?;
        let mut ops_acc = 0_u64;
        let mut step = 0_usize;

        while let Some(pivot) = queue.pop_min()? {
            let old_row = LpRow::new(TableKind::Rows.check_u32(pivot)?);
            let new_row = perm.push(old_row)?;
            *inv_perm.get_mut(old_row).ok_or(Error::DimensionMismatch)? = new_row;
            let ops = graph.eliminate_pivot(pivot, &mut scratch, &mut queue, &score_fn, control)?;
            ops_acc = ops_acc.saturating_add(ops);
            step = step.saturating_add(1);
            if ops_acc >= 4096 || step.trailing_zeros() >= 5 {
                let charge = ops_acc.div_ceil(FACTOR_BLOCK_FLOPS).max(1);
                ops_acc = 0;
                control.charge_ops_or_stop(CounterFamily::Factorisation, Ops::new(charge))?;
            }
        }
        for &(_, hub) in &postponed {
            let old_row = LpRow::new(TableKind::Rows.check_u32(hub)?);
            let new_row = perm.push(old_row)?;
            *inv_perm.get_mut(old_row).ok_or(Error::DimensionMismatch)? = new_row;
        }
        let mut meter = OpsMeter::new(CounterFamily::Factorisation);
        meter.add(ops_acc);
        meter.flush(control)?;

        Self::new(perm, inv_perm)
    }

    /// Computes a deterministic approximate minimum-degree ordering on a flat-arena quotient graph,
    /// breaking ties by lowest original vertex index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
    /// when `control` stops.
    pub(super) fn compute_amd(
        adj: &Adjacency,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        Self::run_quotient(
            adj,
            usize_to_u64,
            |s, max_deg| {
                let deg = s
                    .lp_ext
                    .saturating_add(s.vlen_ext)
                    .saturating_add(s.sum_elem_ext)
                    .min(max_deg);
                usize_to_u64(deg)
            },
            control,
        )
    }

    /// Computes the initial fill-in score for an uneliminated vertex of degree `deg`.
    #[must_use]
    const fn amf_init_score(deg: usize) -> u64 {
        let d = usize_to_u64(deg);
        d.saturating_mul(d.saturating_sub(1)) / 2
    }

    /// Computes an approximate minimum-deficiency score from disjoint element groups without
    /// subtraction underflow.
    #[must_use]
    const fn amf_score(stats: &ElemStats, _max_deg: usize) -> u64 {
        let v = usize_to_u64(stats.vlen_ext);
        let var_pairs = v.saturating_mul(v.saturating_sub(1)) / 2;
        stats
            .cross_fill
            .saturating_add(var_pairs)
            .saturating_add(stats.seen_fill.saturating_mul(v))
    }

    /// Computes a deterministic approximate minimum-fill ordering for symmetric adjacency graph `adj`,
    /// breaking ties by lowest original vertex index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed adjacency indices or [`Error::LimitReached`]
    /// when `control` stops.
    pub(super) fn compute_amf(
        adj: &Adjacency,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        Self::run_quotient(adj, Self::amf_init_score, Self::amf_score, control)
    }
}

/// Flat CSR symmetric adjacency graph with zero per-row heap allocations.
#[derive(Clone, Debug)]
pub(super) struct Adjacency {
    ptr: Vec<usize>,
    idx: Vec<usize>,
}

impl Adjacency {
    /// Constructs an adjacency graph from CSR arrays, validating pointer monotonicity and bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on malformed CSR offsets or out-of-range neighbors.
    pub(super) fn new(ptr: Vec<usize>, idx: Vec<usize>) -> Result<Self, Error> {
        let Some(&last) = ptr.last() else {
            return Err(Error::DimensionMismatch);
        };
        if ptr.first().copied() != Some(0) || last != idx.len() {
            return Err(Error::DimensionMismatch);
        }
        let dim = ptr.len().saturating_sub(1);
        for pair in ptr.windows(2) {
            let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) else {
                return Err(Error::DimensionMismatch);
            };
            if a > b {
                return Err(Error::DimensionMismatch);
            }
        }
        if idx.iter().any(|&v| v >= dim) {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self { ptr, idx })
    }

    /// Number of vertices in the graph.
    #[must_use]
    pub(super) fn dim(&self) -> usize {
        self.ptr.len().saturating_sub(1)
    }

    /// Neighbor slice for vertex `u`.
    pub(super) fn neighbors(&self, u: usize) -> Result<&[usize], Error> {
        let start = *self.ptr.get(u).ok_or(Error::DimensionMismatch)?;
        let end = *self
            .ptr
            .get(u.saturating_add(1))
            .ok_or(Error::DimensionMismatch)?;
        self.idx.get(start..end).ok_or(Error::DimensionMismatch)
    }
}

/// Partition separating dense columns from the sparse normal-equations graph so dense columns
/// are handled via Sherman-Morrison-Woodbury instead of blowing up Cholesky fill-in.
#[derive(Clone, Debug)]
pub(super) struct DenseSplit {
    /// Standard-form columns routed through the dense SMW update (sorted ascending).
    cols: Vec<StdCol>,
    mask: BitSet<StdCol>,
}

impl DenseSplit {
    /// Standard-form columns routed through the dense SMW update (sorted ascending).
    #[must_use]
    pub(super) fn cols(&self) -> &[StdCol] {
        &self.cols
    }

    /// Returns the standard-form column at dense position `idx`.
    #[must_use]
    pub(super) fn col(&self, idx: DenseColIdx) -> Option<StdCol> {
        self.cols.get(idx.index()).copied()
    }

    /// Empty split (all columns treated as sparse).
    #[must_use]
    pub(super) fn empty(col_count: u32) -> Self {
        Self {
            cols: Vec::new(),
            mask: BitSet::new(col_count),
        }
    }

    /// Returns `true` when standard-form column `col` belongs to the dense SMW block.
    #[must_use]
    pub(super) fn is_dense(&self, col: StdCol) -> bool {
        self.mask.contains(col)
    }

    /// Detects dense columns via a continuous clique-fill vs incremental Schur flop cost test
    /// bounded only by an explicit memory budget (no fixed dense-column ceiling).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on overflow or [`Error::LimitReached`] on stop.
    pub(super) fn detect(
        std_lp: &StandardForm,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        let col_u32 = TableKind::Columns.check_u32(std_lp.col_count())?;
        let rows_m = std_lp.row_count;
        if rows_m < DEFAULT_MIN_ROWS_FOR_SPLIT {
            return Ok(Self::empty(col_u32));
        }
        let mut cands = Vec::new();
        let mut ops_acc = 0_u64;
        for idx in 0..col_u32 {
            let col = StdCol::new(idx);
            let deg = std_lp.col(col)?.0.len();
            if deg >= DEFAULT_MIN_COL_NNZ_FLOOR {
                cands.push((deg, col));
            }
            ops_acc = ops_acc.saturating_add(1);
            if ops_acc >= 4096 {
                let charge = ops_acc.div_ceil(16);
                ops_acc = 0;
                control.charge_ops_or_stop(CounterFamily::Detection, Ops::new(charge))?;
            }
        }
        if ops_acc > 0 {
            control.charge_ops_or_stop(CounterFamily::Detection, Ops::new(ops_acc.div_ceil(16)))?;
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let (max_by_dim, m_u) = (rows_m / 2, u128::from(usize_to_u64(rows_m)));
        let mut cols = Vec::new();
        for (deg, col) in cands {
            let k = cols.len();
            let next_k = k.saturating_add(1);
            let bytes = next_k
                .saturating_mul(rows_m)
                .saturating_add(next_k.saturating_mul(next_k))
                .saturating_mul(size_of::<f64>());
            if k >= max_by_dim || bytes > SMW_MAX_BYTES {
                break;
            }
            let (d_u, k_u, n_u) = (
                u128::from(usize_to_u64(deg)),
                u128::from(usize_to_u64(k)),
                u128::from(usize_to_u64(next_k)),
            );
            let fill = d_u.saturating_mul(d_u.saturating_sub(1)) / 2;
            let schur = m_u
                .saturating_add(k_u.saturating_mul(d_u).saturating_mul(2))
                .saturating_add(n_u.saturating_mul(n_u));
            if fill > schur {
                cols.push(col);
            } else {
                break;
            }
        }
        Self::from_cols(col_u32, cols)
    }

    /// Constructs a [`DenseSplit`] from an explicit list of standard-form columns.
    pub(super) fn from_cols(col_count: u32, mut cols: Vec<StdCol>) -> Result<Self, Error> {
        cols.sort_unstable();
        cols.dedup();
        let mut mask = BitSet::new(col_count);
        for &col in &cols {
            if col.get() >= col_count {
                return Err(Error::DimensionMismatch);
            }
            let _ = mask.insert(col);
        }
        Ok(Self { cols, mask })
    }
}

/// Deterministic min-priority queue over `(score, node)` with lazy invalidation and bounded
/// compaction, breaking score ties by lowest original vertex index in `O(log n)`.
pub(super) struct ScoreQueue {
    scores: Vec<Option<u64>>,
    heap: BinaryHeap<Reverse<(u64, usize)>>,
}

impl ScoreQueue {
    fn new(dim: usize) -> Self {
        Self {
            scores: vec![None; dim],
            heap: BinaryHeap::with_capacity(dim),
        }
    }

    fn push_initial(&mut self, node: usize, score: u64) -> Result<(), Error> {
        *self.scores.get_mut(node).ok_or(Error::DimensionMismatch)? = Some(score);
        self.heap.push(Reverse((score, node)));
        Ok(())
    }

    /// Updates `node`'s priority score, compacting stale entries when bloat exceeds 4x alive.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `node` is out of bounds or [`Error::LimitReached`]
    /// when `control` stops during compaction.
    pub(super) fn update(
        &mut self,
        node: usize,
        score: u64,
        alive_count: usize,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let slot = self.scores.get_mut(node).ok_or(Error::DimensionMismatch)?;
        if *slot == Some(score) {
            return Ok(());
        }
        *slot = Some(score);
        self.heap.push(Reverse((score, node)));
        if self.heap.len() > alive_count.saturating_mul(4).saturating_add(1024) {
            self.compact(control)?;
        }
        Ok(())
    }

    fn pop_min(&mut self) -> Result<Option<usize>, Error> {
        while let Some(Reverse((score, node))) = self.heap.pop() {
            let cur = self
                .scores
                .get(node)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if cur == Some(score) {
                *self.scores.get_mut(node).ok_or(Error::DimensionMismatch)? = None;
                return Ok(Some(node));
            }
        }
        Ok(None)
    }

    fn compact(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.heap.clear();
        let mut meter = OpsMeter::new(CounterFamily::Factorisation);
        for (node, &score) in self.scores.iter().enumerate() {
            meter.add(1);
            if let Some(s) = score {
                self.heap.push(Reverse((s, node)));
            }
            meter.charge_if_large(4096, control)?;
        }
        meter.flush(control)
    }
}

/// External adjacency summary passed to quotient-graph scoring functions (AMD / AMF).
#[derive(Clone, Copy, Debug)]
pub(super) struct ElemStats {
    /// Size of the newly formed clique excluding the vertex being scored.
    pub(super) lp_ext: usize,
    /// Number of surviving direct variable neighbors outside the new clique.
    pub(super) vlen_ext: usize,
    /// Sum of external cardinalities across surviving older elements.
    pub(super) sum_elem_ext: usize,
    /// Cross-pair fill edges between the new clique and surviving older elements.
    pub(super) cross_fill: u64,
    /// Total cardinality accumulated across the new clique and surviving older elements.
    pub(super) seen_fill: u64,
}
