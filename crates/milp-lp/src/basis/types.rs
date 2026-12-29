//! Pure leaf types, typed factor coordinates, raw elimination buffers, and scratch structs shared
//! across `basis` submodules without introducing peer-to-peer dependency cycles.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, TableKind, define_index_id};
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use crate::error::{Error, Stage};
use crate::lp::Position;

define_index_id! {
    /// Permuted LU elimination step index, distinct from basis slot [`Position`].
    pub(super) struct LuStep;
}

define_index_id! {
    /// Typed rank position in `UpperCore::order` during Forrest-Tomlin row elimination.
    pub(super) struct ElimRank;
}

define_index_id! {
    /// Compact dense trailing-block column coordinate used during sparse-to-dense extraction.
    pub(super) struct DenseCol;
}

/// Floating-point precision tier used by basis factorization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum FactorPrecision {
    /// Standard IEEE-754 double-precision LU factorization.
    #[default]
    F64,
    /// Double-precision LU factorization paired with portable double-double iterative refinement.
    Dd,
}

/// Monotonic generation tag distinguishing loaded factorizations and eta updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct FactorGen(u64);

impl FactorGen {
    #[must_use]
    pub(super) const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// Sparsity classification of a post-`L`/eta spike vector produced by `ftran_lower_and_etas`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpikeSparsity {
    Sparse,
    Dense,
}

/// Disposition of structural columns ejected during [`super::Basis::refactorize_or_repair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RepairMode {
    /// Place each ejected column at its canonical resting bound status.
    RestingBound,
    /// Mark each ejected column [`super::NonbasicStatus::SuperBasic`] (used by crossover).
    EjectToSuperBasic,
}

/// Reason a basis refactorization is requested or recommended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RefactorReason {
    /// No factorization has been computed yet.
    Initial,
    /// Eta update count reached [`crate::policy::Policy::refactor_max_updates`].
    UpdateLimit,
    /// Factor fill or pivot magnitude exceeded the configured growth threshold.
    Growth,
    /// Observed pivot residual drifted beyond tolerance.
    ResidualDrift,
    /// An eta update encountered a singular or unstable pivot.
    SingularUpdate,
    /// Basis partition was replaced or reset.
    BasisReset,
    /// Singular basis slots were repaired and must be kept fresh.
    Repair,
}

/// Source policy for the post-`L`/eta spike vector consumed by `Basis::pivot_with_floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SpikeSource {
    /// Always extract the entering column and recompute `L^-1`/eta updates.
    Fresh,
    /// Reuse `scratch.cached_spike` when its column and factor generation match.
    CachedIfMatching,
}

/// Diagonal pivot entry paired with its precomputed finite reciprocal.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PivotDiag {
    val: f64,
    inv: f64,
}

impl PivotDiag {
    pub(super) fn new(val: f64) -> Result<Self, Error> {
        let inv = 1.0 / val;
        if !inv.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        Ok(Self { val, inv })
    }

    #[must_use]
    pub(super) const fn val(self) -> f64 {
        self.val
    }

    #[must_use]
    pub(super) const fn inv(self) -> f64 {
        self.inv
    }
}

/// Reusable compressed-line scratch buffer (`milp_core::sparse::Lines` is immutable once built).
#[derive(Clone, Debug)]
pub(crate) struct RawLines<I> {
    starts: Vec<u32>,
    indices: Vec<I>,
    values: Vec<f64>,
}

impl<I> Default for RawLines<I> {
    fn default() -> Self {
        Self {
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<I> RawLines<I> {
    pub(crate) fn reset(&mut self, line_cap: usize, nnz_cap: usize) {
        self.starts.clear();
        self.starts.reserve(line_cap.saturating_add(1));
        self.starts.push(0);
        self.indices.clear();
        self.indices.reserve(nnz_cap);
        self.values.clear();
        self.values.reserve(nnz_cap);
    }

    #[must_use]
    pub(crate) fn line_count(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "push_line validates line count <= u32::MAX"
        )]
        {
            self.starts.len().saturating_sub(1) as u32
        }
    }

    #[must_use]
    pub(crate) fn nnz(&self) -> usize {
        self.indices.len()
    }

    pub(crate) fn push_line(&mut self, entries: &[(I, f64)]) -> Result<(), Error>
    where
        I: Copy,
    {
        let _ = u32::try_from(self.starts.len())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Lines, self.starts.len()))?;
        let new_nnz = u32::try_from(self.indices.len().saturating_add(entries.len()))
            .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        for &(idx, val) in entries {
            self.indices.push(idx);
            self.values.push(val);
        }
        self.starts.push(new_nnz);
        Ok(())
    }

    #[must_use]
    pub(crate) fn line(&self, idx: u32) -> Option<(&[I], &[f64])> {
        let i = u32_to_usize(idx);
        let begin = u32_to_usize(*self.starts.get(i)?);
        let end = u32_to_usize(*self.starts.get(i.checked_add(1)?)?);
        Some((self.indices.get(begin..end)?, self.values.get(begin..end)?))
    }
}

/// Reusable Forrest-Tomlin leaving-row elimination buffers.
#[derive(Clone, Debug)]
pub(crate) struct EtaElimScratch {
    work: Scattered<ElimRank, f64>,
    heap: BinaryHeap<Reverse<ElimRank>>,
    entries: Vec<(LuStep, f64)>,
}

impl Default for EtaElimScratch {
    fn default() -> Self {
        Self {
            work: Scattered::new(0),
            heap: BinaryHeap::new(),
            entries: Vec::new(),
        }
    }
}

impl EtaElimScratch {
    pub(crate) fn begin(&mut self, rank_cap: usize) -> Result<(), Error> {
        let cap_u32 = u32::try_from(rank_cap)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, rank_cap))?;
        self.work.ensure_len(cap_u32);
        self.work.clear();
        self.heap.clear();
        Ok(())
    }

    pub(crate) fn add(&mut self, rank: ElimRank, delta: f64) -> Result<(), Error> {
        let was_marked = self.work.is_marked(rank);
        self.work.accumulate(rank, delta, |acc, d| acc + d)?;
        if !was_marked {
            self.heap.push(Reverse(rank));
        }
        Ok(())
    }

    pub(crate) fn pop_next(&mut self) -> Result<Option<(ElimRank, f64)>, Error> {
        let Some(Reverse(key)) = self.heap.pop() else {
            return Ok(None);
        };
        let val = self.work.get(key).ok_or(Error::DimensionMismatch)?;
        Ok(Some((key, val)))
    }

    pub(crate) fn reserve_heap(&mut self, additional: usize) {
        self.heap.reserve(additional);
    }

    pub(crate) fn clear(&mut self) {
        self.work.clear();
        self.heap.clear();
    }

    pub(crate) fn entries(&self) -> &[(LuStep, f64)] {
        &self.entries
    }

    pub(crate) fn clear_entries(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn push_entry(&mut self, slot: LuStep, mult: f64) {
        self.entries.push((slot, mult));
    }
}

/// Portable IEEE-754 double-double number representing `hi + lo`.
///
/// [`Dd::two_prod`] relies on IEEE-754 [`f64::mul_add`], which uses exact software/libm `fma` when
/// hardware FMA is absent and therefore avoids Veltkamp/Dekker splitting overflow.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    pub(super) const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[must_use]
    pub(super) const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[must_use]
    pub(super) const fn hi(self) -> f64 {
        self.hi
    }

    #[must_use]
    pub(super) const fn lo(self) -> f64 {
        self.lo
    }

    #[must_use]
    pub(super) fn to_f64(self) -> f64 {
        self.hi() + self.lo()
    }

    #[must_use]
    pub(super) const fn is_finite(self) -> bool {
        self.hi().is_finite() && self.lo().is_finite()
    }

    #[must_use]
    pub(super) fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    /// Exact Knuth 6-flop error-free transformation for `a + b`.
    #[must_use]
    pub(super) fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Self {
            hi: s,
            lo: (a - (s - v)) + (b - v),
        }
    }

    /// Fast 3-flop error-free transformation for `a + b` when `|a| >= |b|`.
    #[must_use]
    pub(super) fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    /// Exact error-free transformation for `a * b` using IEEE-754 [`f64::mul_add`].
    #[must_use]
    pub(super) fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    #[must_use]
    pub(super) fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.hi, rhs.hi);
        let t = Self::two_sum(self.lo, rhs.lo);
        let v = Self::two_sum(s.hi, s.lo + t.hi);
        Self::two_sum(v.hi, v.lo + t.lo)
    }

    #[must_use]
    pub(super) fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            hi: -rhs.hi,
            lo: -rhs.lo,
        })
    }

    #[must_use]
    pub(super) fn mul_f64(self, rhs: f64) -> Self {
        let p = Self::two_prod(self.hi, rhs);
        Self::quick_two_sum(p.hi, p.lo + self.lo * rhs)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct RefineVecs {
    pub(super) cur: Vec<Dd>,
    pub(super) cand: Vec<Dd>,
    pub(super) res: Vec<Dd>,
    pub(super) res_cand: Vec<Dd>,
}

/// Reusable double-double refinement scratch buffers owned by [`super::solve::SolveScratch`].
#[derive(Clone, Debug)]
pub(super) struct DdRefineScratch {
    pub(super) vecs: RefineVecs,
    pub(super) res_row: Scattered<LpRow, f64>,
    pub(super) res_pos: Scattered<Position, f64>,
    pub(super) delta_pos: Scattered<Position, f64>,
    pub(super) delta_row: Scattered<LpRow, f64>,
}

impl Default for DdRefineScratch {
    fn default() -> Self {
        Self {
            vecs: RefineVecs::default(),
            res_row: Scattered::new(0),
            res_pos: Scattered::new(0),
            delta_pos: Scattered::new(0),
            delta_row: Scattered::new(0),
        }
    }
}
