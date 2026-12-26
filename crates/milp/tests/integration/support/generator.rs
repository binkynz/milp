//! Deterministic LP/MILP/indicator/cardinality/multi-objective generators, exact binary
//! `Arbitrary`-compatible fuzz codecs, and 8 structure-aware verification harnesses (shared with
//! `fuzz/src/`, which also hosts `lp_budget` and `pool_ops`).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;
use thiserror::Error;

#[cfg(feature = "vipr")]
use milp::certificate;
#[cfg(feature = "mps")]
use milp::mps;
use milp::{check, exec, lp, model, options, outcome};
use milp_core::problem::{column as core_column, objective as core_objective};
use milp_core::{clock, domain, space};
use milp_cuts::control as scheduler;
use milp_cuts::control::round;
use milp_cuts::env as separate;
use milp_cuts::{pool, settings};
#[cfg(feature = "mps")]
use milp_format::mps as format_mps;
use milp_model::kernel::{model as kernel_model, structure};
use milp_model::lp_bridge::session as mip_lp_session;
use milp_model::policy;
use milp_presolve as presolve;

use super::oracle;

/// Maximum variable count in structure-aware fuzz specifications.
pub const MAX_VARS: usize = 6;
/// Maximum row count in structure-aware fuzz specifications.
pub const MAX_ROWS: usize = 6;
const MAX_MILP_CARDINALITY: u64 = 2_048;
const MAX_SMALL_CARDINALITY: u64 = 1_024;
/// Near-minimum base coordinate (`-2^44`) exercising extreme negative finite bounds safely.
pub const NEAR_MIN_BASE: i64 = -(1_i64 << 44);
const MILP_BOUND_LIMIT: i64 = 1_i64 << 44;
const LP_BOUND_MIN: i64 = -(1_i64 << 52);
const LP_BOUND_MAX: i64 = 1_i64 << 52;

/// Optimization direction used by structure-aware fuzz specs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuzzSense {
    Minimize,
    Maximize,
}

impl FuzzSense {
    const fn from_bit(bit: bool) -> Self {
        if bit { Self::Maximize } else { Self::Minimize }
    }

    const fn to_byte(self) -> u8 {
        match self {
            Self::Minimize => 0,
            Self::Maximize => 1,
        }
    }

    const fn to_model(self) -> model::Sense {
        match self {
            Self::Minimize => model::Sense::Minimize,
            Self::Maximize => model::Sense::Maximize,
        }
    }

    /// Whether `bound`, in original units, leaves the optimum `opt` attainable.
    pub(crate) fn admits(self, bound: &BigRational, opt: &BigRational) -> bool {
        match self {
            Self::Minimize => bound <= opt,
            Self::Maximize => bound >= opt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoeffScale {
    Narrow,
    Wide,
}

/// Invariant violation detected by one of the structure-aware fuzz harnesses.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FuzzFailure {
    #[error("lp_exact failure: {0}")]
    Lp(String),
    #[error("milp_exact failure: {0}")]
    Milp(String),
    #[error("cut_validity failure: {0}")]
    Cut(String),
    #[error("vipr_verify failure: {0}")]
    Vipr(String),
    #[error("presolve_replay failure: {0}")]
    Presolve(String),
    #[error("parallel_determinism failure: {0}")]
    Parallel(String),
    #[error("anytime_contract failure: {0}")]
    Anytime(String),
    #[error("lp_partial_budget failure: {0}")]
    LpBudget(String),
    #[error("cut_pool_ops failure: {0}")]
    Pool(String),
}

/// Column bound mode used by [`FuzzLp`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuzzLpBound {
    Bounded { lower: i64, upper: i64 },
    AtLeast(i64),
    AtMost(i64),
    Free,
}

/// Linear row specification shared across fuzz harnesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzRow {
    pub terms: Vec<(usize, i64)>,
    pub range: domain::Range,
}

/// Structure-aware LP input for [`check_lp_exact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzLp {
    pub sense: FuzzSense,
    pub bounds: Vec<FuzzLpBound>,
    pub rows: Vec<FuzzRow>,
    pub costs: Vec<i64>,
}

/// Column specification used by [`FuzzMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuzzMilpCol {
    pub lower: i64,
    pub upper: i64,
    pub kind: core_column::Integrality,
}

/// Structure-aware small MILP input for MILP, cut, VIPR, presolve, parallel, and anytime targets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzMilp {
    pub sense: FuzzSense,
    pub offset: i64,
    pub columns: Vec<FuzzMilpCol>,
    pub rows: Vec<FuzzRow>,
    pub objectives: Vec<Vec<i64>>,
}

/// Byte cursor matching `arbitrary::Unstructured` integer decoding semantics (`fill_buffer` pads
/// trailing missing bytes with zeros, never panicking on arbitrary byte slices).
pub(crate) struct ByteUnstructured<'a> {
    pub(crate) data: &'a [u8],
}

impl<'a> ByteUnstructured<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    fn fill_buffer(&mut self, buffer: &mut [u8]) {
        let n = buffer.len().min(self.data.len());
        if let (Some(dst), Some(src)) = (buffer.get_mut(..n), self.data.get(..n)) {
            dst.copy_from_slice(src);
        }
        if let Some(tail) = buffer.get_mut(n..) {
            tail.fill(0);
        }
        self.data = self.data.get(n..).unwrap_or(&[]);
    }

    pub(crate) fn next_u8(&mut self) -> u8 {
        let mut buf = [0_u8; 1];
        self.fill_buffer(&mut buf);
        u8::from_le_bytes(buf)
    }

    pub(crate) fn next_i8(&mut self) -> i8 {
        i8::from_le_bytes([self.next_u8()])
    }

    fn next_i64(&mut self) -> i64 {
        let mut buf = [0_u8; 8];
        self.fill_buffer(&mut buf);
        i64::from_le_bytes(buf)
    }
}

impl FuzzLp {
    /// Decodes a [`FuzzLp`] from raw bytes identically to `arbitrary::Arbitrary`.
    pub fn decode(data: &[u8]) -> Option<Self> {
        let mut u = ByteUnstructured::new(data);
        let sense = FuzzSense::from_bit((u.next_u8() & 1) == 1);
        let ncols = usize::from(u.next_u8() % 6) + 1;
        let nrows = usize::from(u.next_u8() % 6) + 1;

        let mut bounds = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            let tag = u.next_u8() % 6;
            let bound = match tag {
                0 => {
                    let lo = clamp_lp_bound(u.next_i64());
                    let hi = clamp_lp_bound(u.next_i64());
                    FuzzLpBound::Bounded {
                        lower: lo.min(hi),
                        upper: lo.max(hi),
                    }
                }
                1 => FuzzLpBound::AtLeast(clamp_lp_bound(u.next_i64())),
                2 => FuzzLpBound::AtMost(clamp_lp_bound(u.next_i64())),
                3 => FuzzLpBound::Free,
                4 => {
                    let lo = i64::from(u.next_i8() % 13);
                    let span = i64::from(u.next_u8() % 13);
                    FuzzLpBound::Bounded {
                        lower: lo,
                        upper: lo + span,
                    }
                }
                _ => {
                    let off = i64::from(u.next_u8());
                    let span = i64::from(u.next_u8() % 16);
                    FuzzLpBound::Bounded {
                        lower: NEAR_MIN_BASE + off,
                        upper: NEAR_MIN_BASE + off + span,
                    }
                }
            };
            bounds.push(bound);
        }

        let mut rows = Vec::with_capacity(nrows);
        for _ in 0..nrows {
            rows.push(decode_row(&mut u, ncols, CoeffScale::Wide)?);
        }

        let mut costs = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            costs.push(clamp_cost(u.next_i64()));
        }

        Some(Self {
            sense,
            bounds,
            rows,
            costs,
        })
    }

    /// Serializes this LP into the exact byte stream consumed by `Arbitrary`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.sense.to_byte());
        let ncols = self.bounds.len().clamp(1, MAX_VARS);
        let nrows = self.rows.len().clamp(1, MAX_ROWS);
        out.push(u8::try_from(ncols.saturating_sub(1)).unwrap_or(0));
        out.push(u8::try_from(nrows.saturating_sub(1)).unwrap_or(0));

        for &b in self.bounds.iter().take(ncols) {
            match b {
                FuzzLpBound::Bounded { lower, upper } => {
                    out.push(0);
                    out.extend_from_slice(&lower.to_le_bytes());
                    out.extend_from_slice(&upper.to_le_bytes());
                }
                FuzzLpBound::AtLeast(lo) => {
                    out.push(1);
                    out.extend_from_slice(&lo.to_le_bytes());
                }
                FuzzLpBound::AtMost(hi) => {
                    out.push(2);
                    out.extend_from_slice(&hi.to_le_bytes());
                }
                FuzzLpBound::Free => out.push(3),
            }
        }
        for r in self.rows.iter().take(nrows) {
            encode_row(&mut out, r, ncols);
        }
        for c in 0..ncols {
            let cost = self.costs.get(c).copied().unwrap_or(0);
            out.extend_from_slice(&cost.to_le_bytes());
        }

        out
    }
}

impl FuzzMilp {
    /// Decodes a [`FuzzMilp`] from raw bytes identically to `arbitrary::Arbitrary`.
    pub fn decode(data: &[u8]) -> Option<Self> {
        let mut u = ByteUnstructured::new(data);
        let sense = FuzzSense::from_bit((u.next_u8() & 1) == 1);
        let offset = u.next_i64().clamp(-1_000, 1_000);
        let ncols = usize::from(u.next_u8() % 6) + 1;
        let nrows = usize::from(u.next_u8() % 6) + 1;
        let nobjs = usize::from(u.next_u8() % 2) + 1;

        let mut columns = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            let tag = u.next_u8();
            let kind = if (tag & 1) == 1 {
                core_column::Integrality::Integer
            } else {
                core_column::Integrality::Continuous
            };
            let raw_lo = clamp_milp_bound(u.next_i64());
            let raw_hi = clamp_milp_bound(u.next_i64());
            let (lo, hi) = if kind == core_column::Integrality::Integer {
                let base = if (tag & 2) == 0 {
                    raw_lo
                } else {
                    raw_lo.clamp(-4, 4)
                };
                let span = if raw_hi >= base {
                    i64::try_from((i128::from(raw_hi) - i128::from(base)).min(7)).unwrap_or(7)
                } else {
                    0
                };
                let hi_clamped = base.saturating_add(span).min(MILP_BOUND_LIMIT);
                (base.min(hi_clamped), hi_clamped)
            } else {
                (raw_lo.min(raw_hi), raw_lo.max(raw_hi))
            };
            columns.push(FuzzMilpCol {
                lower: lo,
                upper: hi,
                kind,
            });
        }

        let mut rows = Vec::with_capacity(nrows);
        for _ in 0..nrows {
            rows.push(decode_row(&mut u, ncols, CoeffScale::Narrow)?);
        }

        let mut objectives = Vec::with_capacity(nobjs);
        for _ in 0..nobjs {
            let mut obj = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                obj.push(clamp_small_coeff(u.next_i64()));
            }
            objectives.push(obj);
        }

        Some(Self {
            sense,
            offset,
            columns,
            rows,
            objectives,
        })
    }

    /// Serializes this MILP into the exact byte stream consumed by `Arbitrary`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.sense.to_byte());
        out.extend_from_slice(&self.offset.to_le_bytes());
        let ncols = self.columns.len().clamp(1, MAX_VARS);
        let nrows = self.rows.len().clamp(1, MAX_ROWS);
        let nobjs = self.objectives.len().clamp(1, 2);
        out.push(u8::try_from(ncols.saturating_sub(1)).unwrap_or(0));
        out.push(u8::try_from(nrows.saturating_sub(1)).unwrap_or(0));
        out.push(u8::try_from(nobjs.saturating_sub(1)).unwrap_or(0));

        for &col in self.columns.iter().take(ncols) {
            out.push(u8::from(col.kind == core_column::Integrality::Integer));
            out.extend_from_slice(&col.lower.to_le_bytes());
            out.extend_from_slice(&col.upper.to_le_bytes());
        }
        for r in self.rows.iter().take(nrows) {
            encode_row(&mut out, r, ncols);
        }
        for obj in self.objectives.iter().take(nobjs) {
            for c in 0..ncols {
                let coeff = obj.get(c).copied().unwrap_or(0);
                out.extend_from_slice(&coeff.to_le_bytes());
            }
        }

        out
    }

    /// Converts this model into [`oracle::SmallMilp`].
    pub fn to_small_milp(&self, name: &str, include_offset: bool) -> oracle::SmallMilp {
        let single_sense = if self.objectives.len() == 1 {
            self.sense.to_model()
        } else {
            model::Sense::Minimize
        };
        let columns = self
            .columns
            .iter()
            .map(|c| oracle::ColumnSpec {
                lower: c.lower,
                upper: c.upper,
                kind: c.kind,
            })
            .collect();
        let rows = self
            .rows
            .iter()
            .map(|r| oracle::RowSpec {
                terms: r.terms.clone(),
                range: r.range,
            })
            .collect();
        let objectives = self
            .objectives
            .iter()
            .enumerate()
            .map(|(idx, obj)| oracle::ObjectiveSpec {
                sense: if self.objectives.len() == 1 {
                    single_sense
                } else {
                    model::Sense::Minimize
                },
                terms: obj
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v != 0)
                    .map(|(c, &v)| (c, v))
                    .collect(),
                offset: if include_offset && idx == 0 {
                    self.offset
                } else {
                    0
                },
                hold: oracle::HoldSpec::Exact,
            })
            .collect();

        oracle::SmallMilp {
            name: name.to_owned(),
            columns,
            rows,
            indicators: Vec::new(),
            cardinalities: Vec::new(),
            objectives,
            ties: Vec::new(),
        }
    }
}

fn encode_row(out: &mut Vec<u8>, row: &FuzzRow, ncols: usize) {
    let mut dense = vec![0_i64; ncols];
    for &(col, coeff) in &row.terms {
        if let Some(slot) = dense.get_mut(col) {
            *slot = coeff;
        }
    }
    for coeff in dense {
        out.extend_from_slice(&coeff.to_le_bytes());
    }
    match row.range {
        domain::Range::AtMost(v) => {
            out.push(0);
            out.extend_from_slice(&v.to_le_bytes());
        }
        domain::Range::AtLeast(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        domain::Range::Equal(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        domain::Range::Between(b) => {
            out.push(3);
            out.extend_from_slice(&b.lower().to_le_bytes());
            out.extend_from_slice(&b.upper().to_le_bytes());
        }
    }
}

fn decode_row(u: &mut ByteUnstructured<'_>, ncols: usize, scale: CoeffScale) -> Option<FuzzRow> {
    let mut terms = Vec::with_capacity(ncols);
    for col in 0..ncols {
        let raw = u.next_i64();
        let coeff = if scale == CoeffScale::Wide {
            clamp_lp_coeff(raw)
        } else {
            clamp_small_coeff(raw)
        };
        if coeff != 0 {
            terms.push((col, coeff));
        }
    }
    if terms.is_empty() {
        terms.push((0, 1));
    }

    let kind = u.next_u8() % 4;
    let clamp_side = |v: i64| {
        if scale == CoeffScale::Wide {
            clamp_lp_bound(v)
        } else {
            clamp_milp_side(v)
        }
    };
    let range = match kind {
        0 => domain::Range::AtMost(clamp_side(u.next_i64())),
        1 => domain::Range::AtLeast(clamp_side(u.next_i64())),
        2 => domain::Range::Equal(clamp_side(u.next_i64())),
        _ => {
            let a = clamp_side(u.next_i64());
            let b = clamp_side(u.next_i64());
            domain::Range::between(a.min(b), a.max(b)).ok()?
        }
    };

    Some(FuzzRow { terms, range })
}

fn clamp_lp_bound(v: i64) -> i64 {
    v.clamp(LP_BOUND_MIN, LP_BOUND_MAX)
}

fn clamp_milp_bound(v: i64) -> i64 {
    v.clamp(-MILP_BOUND_LIMIT, MILP_BOUND_LIMIT)
}

fn clamp_milp_side(v: i64) -> i64 {
    v.clamp(-(1_i64 << 50), 1_i64 << 50)
}

fn clamp_cost(v: i64) -> i64 {
    v.clamp(-1_000_000, 1_000_000)
}

fn clamp_lp_coeff(v: i64) -> i64 {
    v.clamp(-128, 128)
}

fn clamp_small_coeff(v: i64) -> i64 {
    v.clamp(-32, 32)
}

/// Canonical deterministic row helper.
pub fn canonical_row(
    terms: impl IntoIterator<Item = (usize, i64)>,
    range: domain::Range,
) -> FuzzRow {
    let mut map = BTreeMap::new();
    for (col, coeff) in terms {
        if coeff != 0 {
            *map.entry(col).or_insert(0_i64) += coeff;
        }
    }
    let terms = map.into_iter().filter(|&(_, v)| v != 0).collect();

    FuzzRow { terms, range }
}

/// Fuzz target 1 (`mps_parse`): parses arbitrary bytes via `milp_format::mps` + `milp::mps`.
pub fn check_mps_parse(data: &[u8]) -> Result<(), FuzzFailure> {
    let text_owned;
    let text = match std::str::from_utf8(data) {
        Ok(valid) => valid,
        Err(_) => {
            text_owned = String::from_utf8_lossy(data).into_owned();
            text_owned.as_str()
        }
    };

    #[cfg(feature = "mps")]
    {
        if let Ok(parsed) = format_mps::Mps::parse(text) {
            if let Ok(formatted) = parsed.text() {
                let _ = format_mps::Mps::parse(&formatted);
            }
            if parsed.columns().len() <= 32 && parsed.rows().len() <= 32 {
                let _ = mps::load_str(text);
            }
        }
    }
    #[cfg(not(feature = "mps"))]
    {
        let _ = text;
    }

    Ok(())
}

/// Fuzz target 2 (`lp_exact`): solves arbitrary bounded/unbounded LPs through [`lp::LpModel`].
pub fn check_lp_exact(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(spec) = FuzzLp::decode(data) else {
        return Ok(());
    };
    verify_lp_spec(&spec)
}

/// Runs exact LP verification directly on [`FuzzLp`].
pub fn verify_lp_spec(spec: &FuzzLp) -> Result<(), FuzzFailure> {
    let Some(mut fixture) = LpFixture::build(spec)? else {
        return Ok(());
    };
    let sol = fixture
        .solver
        .solve_with(&lp::LpOptions::new().with_pivot_limit(10_000))
        .map_err(|e| FuzzFailure::Lp(format!("lp solve error: {e}")))?;

    fixture.verify(&sol).map_err(FuzzFailure::Lp)
}

/// Facade solver for one [`FuzzLp`], with everything the independent verifiers read.
pub(crate) struct LpFixture {
    pub(crate) solver: lp::LpSolver,
    sense: model::Sense,
    vars: Vec<lp::Var>,
    bounds: Vec<oracle::LpBoundCheck>,
    row_handles: Vec<lp::Row>,
    rows: Vec<oracle::RowSpec>,
    costs: Vec<i64>,
}

impl LpFixture {
    /// Builds the solver, or `None` when the specification is outside the supported range.
    pub(crate) fn build(spec: &FuzzLp) -> Result<Option<Self>, FuzzFailure> {
        let mut lm = lp::LpModel::new();
        let mut vars = Vec::with_capacity(spec.bounds.len());
        let mut bound_checks = Vec::with_capacity(spec.bounds.len());
        for &b in &spec.bounds {
            let (v_res, chk) = match b {
                FuzzLpBound::Bounded { lower, upper } => (
                    lm.real_var(lower..=upper),
                    oracle::LpBoundCheck::Bounded { lower, upper },
                ),
                FuzzLpBound::AtLeast(lo) => (lm.real_var(lo..), oracle::LpBoundCheck::AtLeast(lo)),
                FuzzLpBound::AtMost(hi) => (lm.real_var(..=hi), oracle::LpBoundCheck::AtMost(hi)),
                FuzzLpBound::Free => (lm.free_var(), oracle::LpBoundCheck::Free),
            };
            let v = v_res.map_err(|e| FuzzFailure::Lp(format!("real_var failed: {e}")))?;
            vars.push(v);
            bound_checks.push(chk);
        }

        let mut row_handles = Vec::with_capacity(spec.rows.len());
        let mut row_specs = Vec::with_capacity(spec.rows.len());
        for row in &spec.rows {
            let terms: Vec<(lp::Var, i64)> = row
                .terms
                .iter()
                .filter_map(|&(c, coeff)| vars.get(c).map(|&v| (v, coeff)))
                .collect();
            if terms.is_empty() {
                continue;
            }
            let rh = match row.range {
                domain::Range::AtMost(hi) => lm.add_le(terms, hi),
                domain::Range::AtLeast(lo) => lm.add_ge(terms, lo),
                domain::Range::Equal(v) => lm.add_eq(terms, v),
                domain::Range::Between(b) => lm.add_range(terms, b.lower(), b.upper()),
            }
            .map_err(|e| FuzzFailure::Lp(format!("add row failed: {e}")))?;
            row_handles.push(rh);
            row_specs.push(oracle::RowSpec {
                terms: row.terms.clone(),
                range: row.range,
            });
        }

        let sense = spec.sense.to_model();
        let obj_terms: Vec<(lp::Var, i64)> = vars
            .iter()
            .copied()
            .zip(spec.costs.iter().copied())
            .filter(|&(_, c)| c != 0)
            .collect();
        lm.set_objective(sense, obj_terms)
            .map_err(|e| FuzzFailure::Lp(format!("set_objective failed: {e}")))?;

        let solver = match lm.build() {
            Ok(s) => s,
            Err(lp::LpError::Build(model::BuildError::UnreachableRow) | lp::LpError::Overflow) => {
                return Ok(None);
            }
            Err(e) => return Err(FuzzFailure::Lp(format!("lp build error: {e}"))),
        };

        Ok(Some(Self {
            solver,
            sense,
            vars,
            bounds: bound_checks,
            row_handles,
            rows: row_specs,
            costs: spec.costs.clone(),
        }))
    }

    /// Checks the certificate behind a settled status; unsettled ones claim nothing here.
    pub(crate) fn verify(&self, sol: &lp::LpSolution) -> Result<(), String> {
        match sol.status() {
            lp::Status::Optimal => oracle::verify_lp_optimal(
                self.sense,
                &self.bounds,
                &self.rows,
                &self.costs,
                &self.vars,
                &self.row_handles,
                sol,
            ),
            lp::Status::Infeasible => {
                oracle::verify_lp_infeasible(&self.bounds, &self.rows, &self.row_handles, sol)
            }
            lp::Status::Unbounded => oracle::verify_lp_ray(
                self.sense,
                &self.bounds,
                &self.rows,
                &self.costs,
                &self.vars,
                sol,
            ),
            lp::Status::Cutoff | lp::Status::Unsolved | _ => Ok(()),
        }
    }
}

fn rational_to_big(obj: &milp::exact::Rational) -> Result<BigRational, String> {
    #[cfg(feature = "num-rational-interop")]
    {
        Ok(obj.to_big())
    }
    #[cfg(not(feature = "num-rational-interop"))]
    {
        std::str::FromStr::from_str(&obj.to_string())
            .map_err(|e| format!("invalid rational {obj}: {e}"))
    }
}

/// Fuzz target 3 (`milp_exact`): differential check against [`oracle::BruteForce`] and
/// [`check::check_outcome`].
pub fn check_milp_exact(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(mut spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    if spec
        .columns
        .iter()
        .any(|c| c.kind != core_column::Integrality::Integer)
        && spec.objectives.len() > 1
    {
        spec.objectives.truncate(1);
    }
    verify_milp_spec(&spec)
}

/// Runs exact MILP differential check directly on [`FuzzMilp`].
pub fn verify_milp_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_milp", false);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_MILP_CARDINALITY {
        return Ok(());
    }
    let expected = oracle::BruteForce::with_limit(MAX_MILP_CARDINALITY).solve(&small);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return Ok(());
    }

    let built = match small.to_built_model() {
        Ok(b) => b,
        Err(model::BuildError::UnreachableRow | model::BuildError::EmptyBounds) => {
            return match expected {
                oracle::OracleOutcome::Infeasible => Ok(()),
                oracle::OracleOutcome::Optimal { .. } => Err(FuzzFailure::Milp(
                    "model builder rejected feasible MILP".to_owned(),
                )),
                oracle::OracleOutcome::Incomplete => Ok(()),
            };
        }
        Err(e) => return Err(FuzzFailure::Milp(format!("build error: {e}"))),
    };

    let out = built
        .solve(&options::Options::default())
        .map_err(|e| FuzzFailure::Milp(format!("solve failed: {e}")))?;
    check::check_outcome(&built, &out)
        .map_err(|e| FuzzFailure::Milp(format!("check_outcome failed: {e}")))?;

    match expected {
        oracle::OracleOutcome::Infeasible => {
            if !out.is_infeasible() {
                return Err(FuzzFailure::Milp(format!(
                    "oracle Infeasible but solver returned {out:?}"
                )));
            }
        }
        oracle::OracleOutcome::Optimal { objectives, .. } => {
            let outcome::Outcome::Optimal(ref opt) = out else {
                return Err(FuzzFailure::Milp(format!(
                    "oracle Optimal ({objectives:?}) but solver returned {out:?}"
                )));
            };
            let mut got: Vec<BigRational> = Vec::with_capacity(opt.objectives().len());
            for obj in opt.objectives() {
                got.push(rational_to_big(obj).map_err(FuzzFailure::Milp)?);
            }
            if got != objectives {
                return Err(FuzzFailure::Milp(format!(
                    "objective mismatch: solver {got:?} != oracle {objectives:?}"
                )));
            }
        }
        oracle::OracleOutcome::Incomplete => {}
    }

    Ok(())
}

/// Fuzz target 4 (`cut_validity`): runs root `CutRound` across all 9 cut families and verifies
/// every generated cut holds across all brute-force feasible points.
pub fn check_cut_validity(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(mut spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    spec.objectives.truncate(1);
    spec.sense = FuzzSense::Minimize;
    spec.offset = 0;
    if !spec
        .columns
        .iter()
        .any(|c| c.kind == core_column::Integrality::Integer)
        && let Some(first) = spec.columns.first_mut()
    {
        first.kind = core_column::Integrality::Integer;
        first.lower = first.lower.clamp(-2, 2);
        first.upper = first.lower + (first.upper - first.lower).clamp(0, 3);
    }
    verify_cut_spec(&spec)
}

/// Runs cutting-plane validity verification directly on [`FuzzMilp`].
pub fn verify_cut_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_cut", false);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_SMALL_CARDINALITY {
        return Ok(());
    }
    let Some(problem) = small.to_problem() else {
        return Ok(());
    };
    let Ok(km) = kernel_model::Model::from_problem(&problem) else {
        return Ok(());
    };
    let lp_pol = policy::LpBridgePolicy::default();
    let Ok(mut lp_sess) = mip_lp_session::LpSession::from_kernel_model(&km, lp_pol) else {
        return Ok(());
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = mip_lp_session::LpRequest::from_policy(&lp_pol)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let mut lp_point = match lp_sess.solve(req, None, &mut clk) {
        Ok(mip_lp_session::LpOutcome::Optimal { primal, .. }) => primal,
        Ok(_) | Err(_) => return Ok(()),
    };

    let mut cut_pol = policy::CutsPolicy::default();
    cut_pol.enabled = policy::Switch::On;
    cut_pol.strategy = policy::CutStrategy::Aggressive;
    let st = structure::Structure::extract_from_model(&km, &mut clk);
    let col_sides = milp_cuts::exact::read_col_bound_sides(&problem);
    let row_sides = milp_cuts::exact::read_row_bound_sides(&problem);
    let lvl = core_objective::LevelId::new(0);
    let val = structure::global_validity();
    let mut cut_pool = pool::CutPool::with_capacity(128);
    let driver = round::CutRound::new(cut_pol);
    let cut_settings = settings::CutSettings::from_policy(cut_pol);

    let unscale_bound = |raw: &milp_exact::number::Rational| -> Result<BigRational, FuzzFailure> {
        let orig = match problem.rescale() {
            Some(rescale) => rescale
                .unscale_objective(0, raw)
                .map_err(|err| FuzzFailure::Cut(format!("failed to unscale safe bound: {err}")))?,
            None => raw.clone(),
        };
        Ok(orig.into_big_rational())
    };
    // Only a single objective keeps its declared sense.
    let sense = if spec.objectives.len() == 1 {
        spec.sense
    } else {
        FuzzSense::Minimize
    };
    let mut generated_cuts = Vec::new();
    let mut safe_bound_after: Option<BigRational> = None;

    for _ in 0..3 {
        let model_ctx = separate::ModelContext::new(&problem, &st);
        let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, &lp_point);
        let scope = separate::SeparationScope::root(val, lvl);
        let budget = scheduler::RoundBudget::new(64, 2_048, 1_000_000);
        let input = round::CutRoundInput::new(model_ctx, relax_state, scope, budget, cut_settings);
        let mapping = milp_cuts::TableauRowMapping::empty();
        let tab = round::TableauInput {
            session: &mut lp_sess,
            mapping: &mapping,
        };
        let round_out = driver.run(input, &[], Some(tab), &mut cut_pool, &mut clk);
        if round_out.accepted.is_empty() {
            break;
        }
        for c in &round_out.accepted {
            generated_cuts.push(c.clone());
            if lp_sess
                .append_integer_row(c.terms(), domain::Range::AtMost(c.upper()))
                .is_err()
            {
                return Ok(());
            }
        }
        match lp_sess.solve(req, None, &mut clk) {
            Ok(mip_lp_session::LpOutcome::Optimal {
                primal, safe_bound, ..
            }) => {
                lp_point = primal;
                safe_bound_after = safe_bound
                    .map(|sb| unscale_bound(&milp_exact::number::Rational::from_value(sb.value())))
                    .transpose()?;
            }
            Ok(mip_lp_session::LpOutcome::Cutoff { safe_bound }) => {
                safe_bound_after = Some(unscale_bound(&milp_exact::number::Rational::from_value(
                    safe_bound.value(),
                ))?);
                break;
            }
            Ok(mip_lp_session::LpOutcome::Infeasible { .. }) => {
                if matches!(
                    oracle::BruteForce::with_limit(MAX_SMALL_CARDINALITY).solve(&small),
                    oracle::OracleOutcome::Optimal { .. }
                ) {
                    return Err(FuzzFailure::Cut(
                        "cuts rendered a feasible MILP LP-infeasible".to_owned(),
                    ));
                }
                break;
            }
            Ok(_) | Err(_) => break,
        }
    }

    if generated_cuts.is_empty() && safe_bound_after.is_none() {
        return Ok(());
    }

    let has_continuous = small
        .columns
        .iter()
        .any(|c| c.kind == core_column::Integrality::Continuous);
    if !has_continuous {
        if let Some(feasible) = small.enumerate_feasible_integer_points(MAX_SMALL_CARDINALITY) {
            for (cut_idx, cut_obj) in generated_cuts.iter().enumerate() {
                for pt in &feasible {
                    let act: i128 = cut_obj
                        .terms()
                        .iter()
                        .map(|&(col_id, coeff)| {
                            let v = pt.get(col_id.slot()).copied().unwrap_or(0);
                            i128::from(coeff) * i128::from(v)
                        })
                        .sum();
                    if act > i128::from(cut_obj.upper()) {
                        return Err(FuzzFailure::Cut(format!(
                            "cut #{cut_idx} ({:?} <= {}) violated feasible point {pt:?} (lhs={act})",
                            cut_obj.terms(),
                            cut_obj.upper()
                        )));
                    }
                }
            }
        }
        if let Some(sb) = &safe_bound_after
            && let oracle::OracleOutcome::Optimal { objectives, .. } =
                oracle::BruteForce::with_limit(MAX_SMALL_CARDINALITY).solve(&small)
            && let Some(opt) = objectives.first()
            && !sense.admits(sb, opt)
        {
            return Err(FuzzFailure::Cut(format!(
                "post-cut {sense:?} safe bound {sb} contradicts exact optimum {opt}"
            )));
        }
    } else if let oracle::OracleOutcome::Optimal { values, objectives } =
        oracle::BruteForce::with_limit(MAX_SMALL_CARDINALITY).solve(&small)
    {
        for (cut_idx, cut_obj) in generated_cuts.iter().enumerate() {
            let mut act = BigRational::zero();
            for &(col_id, coeff) in cut_obj.terms() {
                if let Some(val) = values.get(col_id.slot()) {
                    act += val * BigRational::from_integer(BigInt::from(coeff));
                }
            }
            if act > BigRational::from_integer(BigInt::from(cut_obj.upper())) {
                return Err(FuzzFailure::Cut(format!(
                    "cut #{cut_idx} ({:?} <= {}) violated optimal mixed point {values:?} (lhs={act})",
                    cut_obj.terms(),
                    cut_obj.upper()
                )));
            }
        }
        if let (Some(sb), Some(opt)) = (&safe_bound_after, objectives.first())
            && !sense.admits(sb, opt)
        {
            return Err(FuzzFailure::Cut(format!(
                "post-cut {sense:?} safe bound {sb} contradicts exact optimum {opt}"
            )));
        }
    }

    Ok(())
}

/// Fuzz target 5 (`vipr_verify`): runs `solve_certified` + verifies VIPR 1.0 certificate.
pub fn check_vipr_verify(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(mut spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    spec.objectives.truncate(1);
    verify_vipr_spec(&spec)
}

/// Runs certified solve + VIPR verification directly on [`FuzzMilp`].
pub fn verify_vipr_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_vipr", true);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_SMALL_CARDINALITY {
        return Ok(());
    }
    let expected = oracle::BruteForce::with_limit(MAX_SMALL_CARDINALITY).solve(&small);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return Ok(());
    }

    let built = match small.to_built_model() {
        Ok(b) => b,
        Err(model::BuildError::UnreachableRow | model::BuildError::EmptyBounds) => {
            return match expected {
                oracle::OracleOutcome::Infeasible => Ok(()),
                oracle::OracleOutcome::Optimal { .. } => Err(FuzzFailure::Vipr(
                    "model builder rejected feasible model".to_owned(),
                )),
                oracle::OracleOutcome::Incomplete => Ok(()),
            };
        }
        Err(e) => return Err(FuzzFailure::Vipr(format!("build error: {e}"))),
    };

    let cert_opts = options::Options::new().with_certification(
        options::Certification::new().with_proof_memory(options::proof_memory!(16 MiB)),
    );
    let out = match built.solve_certified(&cert_opts) {
        Ok(o) => o,
        Err(outcome::SolveError::UnsupportedForCertification { .. }) => return Ok(()),
        Err(e) => return Err(FuzzFailure::Vipr(format!("solve_certified failed: {e}"))),
    };
    check::check_outcome(&built, &out)
        .map_err(|e| FuzzFailure::Vipr(format!("check_outcome failed: {e}")))?;

    match (&expected, &out) {
        (oracle::OracleOutcome::Infeasible, outcome::Outcome::Infeasible(_)) => {}
        (oracle::OracleOutcome::Optimal { objectives, .. }, outcome::Outcome::Optimal(opt)) => {
            let got: BigRational = rational_to_big(opt.objective()).map_err(FuzzFailure::Vipr)?;
            if Some(&got) != objectives.first() {
                return Err(FuzzFailure::Vipr(format!(
                    "certified objective {got} != oracle {:?}",
                    objectives.first()
                )));
            }
        }
        (oracle::OracleOutcome::Incomplete, _) => return Ok(()),
        _ => {
            return Err(FuzzFailure::Vipr(format!(
                "oracle {expected:?} disagreed with certified outcome {out:?}"
            )));
        }
    }

    let cert = out
        .certificate()
        .ok_or_else(|| FuzzFailure::Vipr("certified solve returned no certificate".to_owned()))?;
    #[cfg(feature = "vipr")]
    {
        if !cert.is_certified() {
            return Err(FuzzFailure::Vipr(format!(
                "certificate is not certified: {:?}",
                cert.uncertified_reason()
            )));
        }
        cert.verify()
            .map_err(|e| FuzzFailure::Vipr(format!("certificate.verify rejected proof: {e}")))?;
        let text = std::str::from_utf8(
            cert.vipr_bytes()
                .map_err(|e| FuzzFailure::Vipr(format!("vipr_bytes failed: {e}")))?,
        )
        .map_err(|e| FuzzFailure::Vipr(format!("non-utf8 vipr: {e}")))?;
        certificate::verify_vipr_str(text)
            .map_err(|e| FuzzFailure::Vipr(format!("verify_vipr_str failed: {e}")))?;
    }
    #[cfg(not(feature = "vipr"))]
    {
        let _ = cert;
    }

    Ok(())
}

/// Fuzz target 6 (`presolve_replay`): runs presolve reductions + independent replay verification +
/// postsolve uncrushing soundness.
pub fn check_presolve_replay(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(mut spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    spec.objectives.truncate(1);
    spec.sense = FuzzSense::Minimize;
    verify_presolve_replay_spec(&spec)
}

/// Runs presolve + replay verification directly on [`FuzzMilp`].
pub fn verify_presolve_replay_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_presolve", false);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_SMALL_CARDINALITY {
        return Ok(());
    }
    let Some(problem) = small.to_problem() else {
        return Ok(());
    };
    let expected = oracle::BruteForce::with_limit(MAX_SMALL_CARDINALITY).solve(&small);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return Ok(());
    }

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut pol = policy::PresolvePolicy::default();
    pol.enabled = policy::Switch::On;
    let out = presolve::Presolve::run(
        &problem,
        pol,
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .map_err(|e| FuzzFailure::Presolve(format!("Presolve::run error: {e}")))?;

    let mut rclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    match out {
        presolve::record::Outcome::Infeasible {
            contradiction,
            records,
            ..
        } => {
            let report = presolve::replay::verify_replay(
                &problem,
                &records,
                Some(&contradiction),
                &mut rclk,
            )
            .map_err(|e| FuzzFailure::Presolve(format!("verify_replay failed: {e}")))?;
            if !report.contradiction_confirmed {
                return Err(FuzzFailure::Presolve(
                    "contradiction was not confirmed by replay".to_owned(),
                ));
            }
            if !matches!(expected, oracle::OracleOutcome::Infeasible) {
                return Err(FuzzFailure::Presolve(format!(
                    "presolve proved Infeasible on oracle {expected:?}"
                )));
            }
        }
        presolve::record::Outcome::Reduced(red) => {
            presolve::replay::verify_replay(&problem, &red.records, None, &mut rclk)
                .map_err(|e| FuzzFailure::Presolve(format!("verify_replay failed: {e}")))?;
            if let Ok(built) = small.to_built_model() {
                let off_opts = options::Options::new().with_emphasis(options::Emphasis::custom(
                    options::Presolve::Off,
                    options::Cuts::Standard,
                    options::Heuristics::Standard,
                ));
                let on_opts = options::Options::new().with_emphasis(options::Emphasis::Thorough);
                let out_off = built
                    .solve(&off_opts)
                    .map_err(|e| FuzzFailure::Presolve(format!("solve(Presolve::Off): {e}")))?;
                let out_on = built
                    .solve(&on_opts)
                    .map_err(|e| FuzzFailure::Presolve(format!("solve(Thorough): {e}")))?;
                if out_off.is_infeasible() != out_on.is_infeasible()
                    || out_off.objective() != out_on.objective()
                {
                    return Err(FuzzFailure::Presolve(format!(
                        "presolve changed outcome: off={out_off:?} vs on={out_on:?}"
                    )));
                }
            }
        }
        presolve::record::Outcome::Unchanged { .. } | presolve::record::Outcome::Stopped(_) => {}
    }

    Ok(())
}

/// Fuzz target 7 (`parallel_determinism`): compares sequential vs multi-worker & `ThreadPool` runs.
pub fn check_parallel_determinism(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    verify_parallel_determinism_spec(&spec)
}

/// Runs parallel determinism verification directly on [`FuzzMilp`].
pub fn verify_parallel_determinism_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_par", false);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_SMALL_CARDINALITY {
        return Ok(());
    }
    let built = match small.to_built_model() {
        Ok(b) => b,
        Err(model::BuildError::UnreachableRow | model::BuildError::EmptyBounds) => return Ok(()),
        Err(e) => return Err(FuzzFailure::Parallel(format!("build error: {e}"))),
    };

    let w2 = exec::WorkerCount::new(2)
        .map_err(|e| FuzzFailure::Parallel(format!("invalid WorkerCount: {e}")))?;
    let seq_opts = options::Options::new()
        .with_execution(exec::Execution::Inline)
        .with_seed(0x5EED_u64);
    let par_opts = options::Options::new()
        .with_execution(exec::Execution::Dedicated(w2))
        .with_seed(0x5EED_u64);

    let out_seq = built
        .solve(&seq_opts)
        .map_err(|e| FuzzFailure::Parallel(format!("seq solve failed: {e}")))?;
    let out_par_1 = built
        .solve(&par_opts)
        .map_err(|e| FuzzFailure::Parallel(format!("par solve 1 failed: {e}")))?;
    let out_par_2 = built
        .solve(&par_opts)
        .map_err(|e| FuzzFailure::Parallel(format!("par solve 2 failed: {e}")))?;

    check::check_outcome(&built, &out_seq)
        .map_err(|e| FuzzFailure::Parallel(format!("seq check_outcome: {e}")))?;
    check::check_outcome(&built, &out_par_1)
        .map_err(|e| FuzzFailure::Parallel(format!("par check_outcome: {e}")))?;

    if out_par_1 != out_par_2 {
        return Err(FuzzFailure::Parallel(
            "parallel solves with identical options were not bit-identical".to_owned(),
        ));
    }
    if out_seq.is_optimal() != out_par_1.is_optimal()
        || out_seq.is_infeasible() != out_par_1.is_infeasible()
        || out_seq.objective() != out_par_1.objective()
    {
        return Err(FuzzFailure::Parallel(format!(
            "parallel disagreed with sequential: seq={out_seq:?} par={out_par_1:?}"
        )));
    }

    Ok(())
}

/// Fuzz target 8 (`anytime_contract`): verifies tight budgets and cancellation never violate
/// exact primal/dual soundness.
pub fn check_anytime_contract(data: &[u8]) -> Result<(), FuzzFailure> {
    let Some(spec) = FuzzMilp::decode(data) else {
        return Ok(());
    };
    verify_anytime_contract_spec(&spec)
}

/// Runs anytime contract verification directly on [`FuzzMilp`].
pub fn verify_anytime_contract_spec(spec: &FuzzMilp) -> Result<(), FuzzFailure> {
    let small = spec.to_small_milp("fuzz_anytime", false);
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > MAX_MILP_CARDINALITY {
        return Ok(());
    }
    let built = match small.to_built_model() {
        Ok(b) => b,
        Err(model::BuildError::UnreachableRow | model::BuildError::EmptyBounds) => return Ok(()),
        Err(e) => return Err(FuzzFailure::Anytime(format!("build error: {e}"))),
    };

    let regimes = [
        options::Options::new().with_limits(options::Limits::work(options::work_units!(1))),
        options::Options::new()
            .with_limits(options::Limits::nodes(NonZeroU64::MIN))
            .with_unsettled(options::UnsettledPolicy::DropHold),
        options::Options::new().with_limits(options::Limits::solutions(NonZeroU32::MIN)),
    ];
    for opts in &regimes {
        let out = built
            .solve(opts)
            .map_err(|e| FuzzFailure::Anytime(format!("solve failed: {e}")))?;
        verify_anytime_outcome(
            &built,
            &out,
            opts.unsettled == options::UnsettledPolicy::DropHold,
        )?;
    }

    let token = exec::CancelToken::new();
    token.cancel();
    let cancel_out = built
        .solve_with(&options::Options::default(), &[], Some(&token), None)
        .map_err(|e| FuzzFailure::Anytime(format!("cancelled solve failed: {e}")))?;
    if cancel_out.is_feasible() {
        return Err(FuzzFailure::Anytime(
            "pre-cancelled solve without warm start returned Outcome::Feasible".to_owned(),
        ));
    }
    verify_anytime_outcome(&built, &cancel_out, false)?;

    const OBS_CAP_WU: u64 = 64;
    let opts_64 =
        options::Options::new().with_limits(options::Limits::work(options::work_units!(64)));
    let opts_128 =
        options::Options::new().with_limits(options::Limits::work(options::work_units!(128)));
    let (out_64, ev_64) = record_progress_trace(&built, &opts_64)?;
    let (out_128, ev_128) = record_progress_trace(&built, &opts_128)?;
    verify_anytime_outcome(&built, &out_64, false)?;
    verify_anytime_outcome(&built, &out_128, false)?;
    if !is_work_limit_stop(&out_64) && out_64.stats().work_units < OBS_CAP_WU {
        if ev_64 != ev_128 {
            return Err(FuzzFailure::Anytime(format!(
                "settled strictly below work_units!({OBS_CAP_WU}) but traces differed: \
                 ev64={ev_64:?} ev128={ev_128:?}"
            )));
        }
    } else {
        let pre_64 = prefix_before_work_cap(&ev_64, OBS_CAP_WU);
        if !ev_128.starts_with(pre_64) {
            return Err(FuzzFailure::Anytime(format!(
                "observer events at work_units!(128) did not extend pre-{OBS_CAP_WU} prefix: \
                 pre64={pre_64:?} ev128={ev_128:?}"
            )));
        }
    }

    let mix = spec
        .offset
        .unsigned_abs()
        .wrapping_add(
            u64::try_from(spec.columns.len())
                .unwrap_or(0)
                .wrapping_mul(17),
        )
        .wrapping_add(u64::try_from(spec.rows.len()).unwrap_or(0).wrapping_mul(31))
        .wrapping_add(
            spec.objectives
                .first()
                .and_then(|o| o.first())
                .map_or(0, |v| v.unsigned_abs()),
        );
    let half = i64::try_from(mix % 16_255).unwrap_or(0);
    let p = 257_i64 + 2_i64 * half;
    verify_unrepresentable_hold_spec(p)?;

    Ok(())
}

fn record_progress_trace(
    built: &model::BuiltModel,
    opts: &options::Options,
) -> Result<(outcome::Outcome, Vec<outcome::ProgressEvent>), FuzzFailure> {
    let mut events = Vec::new();
    let mut obs = outcome::FnObserver::new(|ev: &outcome::ProgressEvent| events.push(ev.clone()));
    let out = built
        .solve_with(opts, &[], None, Some(&mut obs))
        .map_err(|e| FuzzFailure::Anytime(format!("observed solve failed: {e}")))?;
    Ok((out, events))
}

fn is_work_limit_stop(out: &outcome::Outcome) -> bool {
    matches!(
        out,
        outcome::Outcome::Feasible(f) if f.reason() == outcome::StopReason::WorkLimit
    ) || matches!(
        out,
        outcome::Outcome::Unknown(u) if u.reason() == outcome::StopReason::WorkLimit
    )
}

/// Returns the maximal prefix strictly before `LevelSettled` or the first timed event whose
/// `work_units` reached `cap_wu` (an epoch crossing `cap_wu` reflects the truncated frame length).
fn prefix_before_work_cap(
    events: &[outcome::ProgressEvent],
    cap_wu: u64,
) -> &[outcome::ProgressEvent] {
    let end = events
        .iter()
        .position(|ev| match ev {
            outcome::ProgressEvent::LevelSettled { .. } => true,
            outcome::ProgressEvent::EpochCommitted { work_units, .. }
            | outcome::ProgressEvent::IncumbentAccepted { work_units, .. }
            | outcome::ProgressEvent::DualBoundImproved { work_units, .. } => *work_units >= cap_wu,
            outcome::ProgressEvent::StageEntered { .. } | _ => false,
        })
        .unwrap_or(events.len());
    events.get(..end).unwrap_or(events)
}

/// Builds a 2-level mixed-integer [`oracle::SmallMilp`] whose exact level-0 hold cannot be
/// represented within `domain::COEFFICIENT_LIMIT` (`coeff = 1 << 40`).
///
/// `p` must be odd (in practice `2^8 < p < 2^16`): row coefficients `p` and `p + 2` are then
/// coprime odd integers, `p` does not divide `2^41`, and `p + 2` does not divide `p`. This
/// prevents rational cancellation (such as Fermat divisor `257 | 2^40 + 1`) so the exact hold
/// denominator is always `p * (p + 2) > 2^16` with `gcd = 1`.
#[must_use]
pub fn unrepresentable_hold_small_milp(p: i64) -> oracle::SmallMilp {
    const HIGH_COEFF: i64 = 1_i64 << 40;
    oracle::SmallMilp {
        name: format!("fuzz_unrepresentable_hold_{p}"),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Continuous,
            },
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: core_column::Integrality::Integer,
            },
        ],
        rows: vec![
            oracle::RowSpec {
                terms: vec![(0, p)],
                range: domain::Range::AtLeast(1),
            },
            oracle::RowSpec {
                terms: vec![(1, p + 2)],
                range: domain::Range::AtLeast(1),
            },
        ],
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![
            oracle::ObjectiveSpec {
                sense: model::Sense::Minimize,
                terms: vec![(0, HIGH_COEFF), (1, 1)],
                offset: 0,
                hold: oracle::HoldSpec::Exact,
            },
            oracle::ObjectiveSpec {
                sense: model::Sense::Minimize,
                terms: vec![(2, 1)],
                offset: 0,
                hold: oracle::HoldSpec::Exact,
            },
        ],
        ties: Vec::new(),
    }
}

/// Verifies that an unrepresentable exact hold stops cleanly with `Outcome::Feasible` and
/// `StopReason::Aborted` under both default and `DropHold` policies.
pub fn verify_unrepresentable_hold_spec(p: i64) -> Result<(), FuzzFailure> {
    let small = unrepresentable_hold_small_milp(p);
    let built = small
        .to_built_model()
        .map_err(|e| FuzzFailure::Anytime(format!("unrepresentable hold build error: {e}")))?;

    for (label, opts, drop_hold_active) in [
        ("default", options::Options::new(), false),
        (
            "drop_hold",
            options::Options::new().with_unsettled(options::UnsettledPolicy::DropHold),
            true,
        ),
    ] {
        let out = built.solve(&opts).map_err(|e| {
            FuzzFailure::Anytime(format!("unrepresentable hold ({label}) failed: {e}"))
        })?;
        verify_anytime_outcome(&built, &out, drop_hold_active)?;
        let Some(feas) = out.as_feasible() else {
            return Err(FuzzFailure::Anytime(format!(
                "unrepresentable hold (p={p}, {label}) did not stop as Outcome::Feasible: {out:?}"
            )));
        };
        if feas.reason() != outcome::StopReason::Aborted {
            return Err(FuzzFailure::Anytime(format!(
                "unrepresentable hold (p={p}, {label}) expected StopReason::Aborted, got {:?}",
                feas.reason()
            )));
        }
        if feas.levels().len() != 1 {
            return Err(FuzzFailure::Anytime(format!(
                "unrepresentable hold (p={p}, {label}) expected 1 settled level, got {}",
                feas.levels().len()
            )));
        }
        let Some(first) = feas.levels().first() else {
            return Err(FuzzFailure::Anytime(
                "unrepresentable hold missing level 0 summary".to_owned(),
            ));
        };
        if first.status != outcome::LevelStatus::Optimal || first.hold != outcome::LevelHold::None {
            return Err(FuzzFailure::Anytime(format!(
                "unrepresentable hold (p={p}, {label}) unexpected level 0 summary: {first:?}"
            )));
        }
    }

    Ok(())
}

fn verify_anytime_outcome(
    built: &model::BuiltModel,
    out: &outcome::Outcome,
    drop_hold_active: bool,
) -> Result<(), FuzzFailure> {
    check::check_outcome(built, out)
        .map_err(|e| FuzzFailure::Anytime(format!("check_outcome rejected anytime output: {e}")))?;
    if let outcome::Outcome::Feasible(feas) = out
        && check::check_model(built, feas.solution()).is_err()
    {
        return Err(FuzzFailure::Anytime(
            "Outcome::Feasible carried invalid primal solution".to_owned(),
        ));
    }
    if drop_hold_active
        && out.is_optimal()
        && out
            .levels()
            .iter()
            .any(|l| matches!(l.hold, outcome::LevelHold::DroppedUnsettled))
    {
        return Err(FuzzFailure::Anytime(
            "DropHold with DroppedUnsettled level returned Outcome::Optimal".to_owned(),
        ));
    }

    Ok(())
}

/// Deterministic small MILP generator for differential suites.
pub fn random_small_milp(
    seed: u64,
    int_cols: usize,
    cont_cols: usize,
    rows: usize,
    levels: usize,
) -> oracle::SmallMilp {
    let mut rng = milp_testkit::SplitMix64::new(seed);
    let total_cols = int_cols + cont_cols;
    let mut columns = Vec::with_capacity(total_cols);

    for _ in 0..int_cols {
        let lower = rng.range_i64(-1, 0);
        let upper = lower + rng.range_i64(1, 3);
        columns.push(oracle::ColumnSpec {
            lower,
            upper,
            kind: core_column::Integrality::Integer,
        });
    }
    for _ in 0..cont_cols {
        let lower = rng.range_i64(0, 1);
        let upper = lower + rng.range_i64(2, 8);
        columns.push(oracle::ColumnSpec {
            lower,
            upper,
            kind: core_column::Integrality::Continuous,
        });
    }

    let mut row_specs = Vec::with_capacity(rows);
    for _ in 0..rows {
        let mut terms = Vec::new();
        for c in 0..total_cols {
            if rng.coin(3, 5) || (terms.is_empty() && c + 1 == total_cols) {
                let mag = rng.range_i64(1, 4);
                let coeff = if rng.coin(1, 2) { mag } else { -mag };
                terms.push((c, coeff));
            }
        }
        let rhs = rng.range_i64(-4, 8);
        let range = match rng.range_usize(0, 3) {
            0 => domain::Range::AtMost(rhs),
            1 => domain::Range::AtLeast(rhs),
            2 => domain::Range::between(rhs - rng.range_i64(1, 4), rhs + rng.range_i64(1, 4))
                .unwrap_or(domain::Range::Equal(rhs)),
            _ => domain::Range::Equal(rhs),
        };
        row_specs.push(oracle::RowSpec { terms, range });
    }

    let level_count = levels.max(1);
    let mut objectives = Vec::with_capacity(level_count);
    for lvl in 0..level_count {
        let priced_cols = if lvl == 0 {
            total_cols
        } else {
            int_cols.max(1)
        };
        let terms: Vec<(usize, i64)> = (0..priced_cols)
            .filter_map(|c| {
                let coeff = rng.range_i64(-5, 5);
                (coeff != 0).then_some((c, coeff))
            })
            .collect();
        let sense = if rng.coin(1, 2) {
            model::Sense::Minimize
        } else {
            model::Sense::Maximize
        };
        objectives.push(oracle::ObjectiveSpec {
            sense,
            terms,
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        });
    }

    oracle::SmallMilp {
        name: format!("rand_milp_{seed}"),
        columns,
        rows: row_specs,
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives,
        ties: Vec::new(),
    }
}

/// Curated deterministic seed cases for `presolve_replay`, `parallel_determinism`, and
/// `anytime_contract`.
pub fn curated_v3_milp_seeds() -> Vec<(&'static str, FuzzMilp)> {
    vec![
        (
            "01_indicator_knapsack.bin",
            FuzzMilp {
                sense: FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    canonical_row([(0, 3), (1, 4), (2, 5), (3, 2)], domain::Range::AtLeast(7)),
                    canonical_row([(0, 1), (1, 1), (2, 1)], domain::Range::AtMost(2)),
                ],
                objectives: vec![vec![6, 7, 9, 5]],
            },
        ),
        (
            "02_infeasible_cover.bin",
            FuzzMilp {
                sense: FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    3
                ],
                rows: vec![canonical_row(
                    [(0, 2), (1, 2), (2, 2)],
                    domain::Range::Equal(3),
                )],
                objectives: vec![vec![1, 2, 3]],
            },
        ),
        (
            "03_mixed_flow.bin",
            FuzzMilp {
                sense: FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    },
                    FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                    FuzzMilpCol {
                        lower: 0,
                        upper: 6,
                        kind: core_column::Integrality::Continuous,
                    },
                ],
                rows: vec![
                    canonical_row([(0, -4), (2, 1)], domain::Range::AtMost(0)),
                    canonical_row([(1, -4), (3, 1)], domain::Range::AtMost(0)),
                    canonical_row([(2, 2), (3, 3)], domain::Range::AtLeast(7)),
                ],
                objectives: vec![vec![5, 6, 2, 1]],
            },
        ),
        (
            "04_multilevel_exact.bin",
            FuzzMilp {
                sense: FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    canonical_row([(0, 1), (1, 1), (2, 1), (3, 1)], domain::Range::AtLeast(2)),
                    canonical_row([(0, 2), (1, 2), (2, 3), (3, 3)], domain::Range::AtMost(5)),
                ],
                objectives: vec![vec![2, 2, 3, 3], vec![5, 1, 4, 2]],
            },
        ),
        (
            "05_symmetric_clique.bin",
            FuzzMilp {
                sense: FuzzSense::Maximize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: 0,
                        upper: 1,
                        kind: core_column::Integrality::Integer,
                    };
                    4
                ],
                rows: vec![
                    canonical_row([(0, 1), (1, 1)], domain::Range::AtMost(1)),
                    canonical_row([(1, 1), (2, 1)], domain::Range::AtMost(1)),
                    canonical_row([(2, 1), (3, 1)], domain::Range::AtMost(1)),
                    canonical_row([(0, 1), (3, 1)], domain::Range::AtMost(1)),
                ],
                objectives: vec![vec![3, 3, 3, 3]],
            },
        ),
        (
            "06_near_min_box.bin",
            FuzzMilp {
                sense: FuzzSense::Minimize,
                offset: 0,
                columns: vec![
                    FuzzMilpCol {
                        lower: NEAR_MIN_BASE,
                        upper: NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                    FuzzMilpCol {
                        lower: NEAR_MIN_BASE,
                        upper: NEAR_MIN_BASE + 3,
                        kind: core_column::Integrality::Integer,
                    },
                ],
                rows: vec![canonical_row(
                    [(0, 1), (1, 1)],
                    domain::Range::AtLeast(NEAR_MIN_BASE.saturating_mul(2) + 3),
                )],
                objectives: vec![vec![2, 3]],
            },
        ),
    ]
}

#[cfg(test)]
mod tests {
    use milp_core::{domain, problem::column};

    #[test]
    fn cut_bounds_are_checked_in_the_direction_of_the_objective() {
        // The cut relaxation keeps a fractional optimum, so its bound stays strictly beyond 16.
        let spec = super::FuzzMilp {
            sense: super::FuzzSense::Maximize,
            offset: 0,
            columns: vec![
                super::FuzzMilpCol {
                    lower: 0,
                    upper: 3,
                    kind: column::Integrality::Integer,
                };
                3
            ],
            rows: vec![
                super::canonical_row([(0, 7), (1, 5), (2, 3)], domain::Range::AtMost(16)),
                super::canonical_row([(0, 2), (1, 5), (2, 6)], domain::Range::AtMost(13)),
            ],
            objectives: vec![vec![5, 7, 4]],
        };
        assert_eq!(super::verify_cut_spec(&spec), Ok(()));
    }

    #[test]
    fn anytime_contract_checks_observer_prefix_and_unrepresentable_holds() {
        for (name, spec) in super::curated_v3_milp_seeds() {
            assert_eq!(
                super::verify_anytime_contract_spec(&spec),
                Ok(()),
                "curated seed {name}"
            );
        }

        let mut rng = milp_testkit::SplitMix64::new(0xA171_0E00_5EED_0001);
        let mut non_empty_prefixes = 0_usize;
        let mut full_settled_eq = 0_usize;
        let opts_64 = super::options::Options::new().with_limits(super::options::Limits::work(
            super::options::work_units!(64),
        ));
        let opts_128 = super::options::Options::new().with_limits(super::options::Limits::work(
            super::options::work_units!(128),
        ));
        for case in 0..128 {
            let mut bytes = vec![0_u8; rng.range_usize(16, 256)];
            rng.fill_bytes(&mut bytes);
            let Some(spec) = super::FuzzMilp::decode(&bytes) else {
                continue;
            };
            assert_eq!(
                super::verify_anytime_contract_spec(&spec),
                Ok(()),
                "random case {case}: {spec:?}"
            );
            let small = spec.to_small_milp("fuzz_prefix_cov", false);
            if small
                .integer_cardinality()
                .is_none_or(|c| c > super::MAX_MILP_CARDINALITY)
            {
                continue;
            }
            let Ok(built) = small.to_built_model() else {
                continue;
            };
            let res_64 = super::record_progress_trace(&built, &opts_64);
            assert_eq!(
                res_64.as_ref().err(),
                None,
                "64-unit observed solve failed on random case {case}"
            );
            let Ok((out_64, ev_64)) = res_64 else {
                continue;
            };
            let res_128 = super::record_progress_trace(&built, &opts_128);
            assert_eq!(
                res_128.as_ref().err(),
                None,
                "128-unit observed solve failed on random case {case}"
            );
            let Ok((_, ev_128)) = res_128 else {
                continue;
            };
            if !super::is_work_limit_stop(&out_64) && out_64.stats().work_units < 64 {
                assert_eq!(ev_64, ev_128);
                full_settled_eq += 1;
            }
            let pre_64 = super::prefix_before_work_cap(&ev_64, 64);
            if !pre_64.is_empty() {
                assert!(ev_128.starts_with(pre_64));
                non_empty_prefixes += 1;
            }
        }
        assert!(
            non_empty_prefixes > 0,
            "expected at least one non-empty observer prefix under work_units!(64)"
        );
        assert!(
            full_settled_eq > 0,
            "expected at least one case settled strictly below work_units!(64)"
        );

        for p in [257_i64, 509, 1_021, 8_191, 32_749, 65_521] {
            assert_eq!(
                super::verify_unrepresentable_hold_spec(p),
                Ok(()),
                "unrepresentable hold p={p}"
            );
        }
    }
}
