//! Validated integer cutting planes, exact derivation proof metadata, and cut errors.
//!
//! Every [`Cut`] represents a validated linear inequality `sum(a_j * x_j) <= upper` in canonical
//! column order with coefficients bounded by [`domain::COEFFICIENT_LIMIT`], an exact integer
//! right-hand side `upper`, an originating [`row_origin::CutFamily`] and [`SeparatorSlot`], and
//! self-contained [`CutProof`] derivation metadata so proof certificates can reference a cut even
//! after eviction from the cut pool.

use std::cmp::Ordering;

use num_bigint::BigInt;
use thiserror::Error;

use milp_core::model::{column as model_col, row as model_row};
use milp_core::space::validity;
use milp_core::{domain, invariant as core_invariant, row_origin};
use milp_exact::number;
use milp_lp::node as lp_node;

/// Total number of cutting-plane separator families tracked by `milp-cuts`.
pub const SEPARATOR_COUNT: usize = 9;

/// Canonical cutting-plane separator family slot across all nine exact separators.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeparatorSlot {
    /// Lifted 0-1 knapsack cover cuts.
    Knapsack,
    /// Complemented mixed-integer rounding cuts.
    Mir,
    /// Conflict-graph clique and odd-cycle cuts.
    Clique,
    /// `{0, 1/2}`-Chvátal-Gomory cuts.
    ZeroHalf,
    /// Lifted simple generalized flow cover cuts.
    Flow,
    /// Strong Chvátal-Gomory cuts.
    StrongCg,
    /// Gomory mixed-integer tableau cuts.
    Gomory,
    /// Implied-bound and variable-upper-bound cuts.
    Implied,
    /// Disjunctive lift-and-project split cuts.
    Cglp,
}

impl SeparatorSlot {
    /// All nine separator slots in canonical execution order.
    pub const ALL: [Self; SEPARATOR_COUNT] = [
        Self::Knapsack,
        Self::Mir,
        Self::Clique,
        Self::ZeroHalf,
        Self::Flow,
        Self::StrongCg,
        Self::Gomory,
        Self::Implied,
        Self::Cglp,
    ];

    /// The four default standard row-based separator slots.
    pub const STANDARD: [Self; 4] = [Self::Knapsack, Self::Mir, Self::Clique, Self::ZeroHalf];

    /// Returns the zero-based dense index in `0..SEPARATOR_COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Knapsack => 0,
            Self::Mir => 1,
            Self::Clique => 2,
            Self::ZeroHalf => 3,
            Self::Flow => 4,
            Self::StrongCg => 5,
            Self::Gomory => 6,
            Self::Implied => 7,
            Self::Cglp => 8,
        }
    }

    /// Resolves a dense index back into a [`SeparatorSlot`], or `None` if out of bounds.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Knapsack),
            1 => Some(Self::Mir),
            2 => Some(Self::Clique),
            3 => Some(Self::ZeroHalf),
            4 => Some(Self::Flow),
            5 => Some(Self::StrongCg),
            6 => Some(Self::Gomory),
            7 => Some(Self::Implied),
            8 => Some(Self::Cglp),
            _ => None,
        }
    }

    /// Returns the canonical lowercase identifier of this separator slot.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Knapsack => "knapsack",
            Self::Mir => "mir",
            Self::Clique => "clique",
            Self::ZeroHalf => "zerohalf",
            Self::Flow => "flow",
            Self::StrongCg => "strong_cg",
            Self::Gomory => "gomory",
            Self::Implied => "implied",
            Self::Cglp => "cglp",
        }
    }

    /// Maps this slot to its [`row_origin::CutFamily`] tag for node LP and certificate attribution.
    #[must_use]
    pub const fn cut_family(self) -> row_origin::CutFamily {
        match self {
            Self::Knapsack => row_origin::CutFamily::Knapsack,
            Self::Mir => row_origin::CutFamily::Mir,
            Self::Clique => row_origin::CutFamily::Clique,
            Self::ZeroHalf => row_origin::CutFamily::ZeroHalf,
            Self::Flow => row_origin::CutFamily::Flow,
            Self::StrongCg => row_origin::CutFamily::StrongCg,
            Self::Gomory | Self::Cglp => row_origin::CutFamily::Gomory,
            Self::Implied => row_origin::CutFamily::Implied,
        }
    }

    /// Maps a [`row_origin::CutFamily`] to its corresponding [`SeparatorSlot`].
    #[must_use]
    pub const fn from_cut_family(family: row_origin::CutFamily) -> Self {
        match family {
            row_origin::CutFamily::Knapsack => Self::Knapsack,
            row_origin::CutFamily::Mir => Self::Mir,
            row_origin::CutFamily::Clique => Self::Clique,
            row_origin::CutFamily::ZeroHalf => Self::ZeroHalf,
            row_origin::CutFamily::Flow => Self::Flow,
            row_origin::CutFamily::StrongCg => Self::StrongCg,
            row_origin::CutFamily::Gomory => Self::Gomory,
            row_origin::CutFamily::Implied => Self::Implied,
        }
    }
}

impl From<row_origin::CutFamily> for SeparatorSlot {
    fn from(family: row_origin::CutFamily) -> Self {
        Self::from_cut_family(family)
    }
}

/// Rounding rule applied at the final integer division of a combined derivation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundMode {
    /// All variables in the combined inequality are integer; the RHS was floored by the divisor.
    IntegerRounded,
    /// Continuous terms are present or division was exact without rounding the RHS.
    Exact,
}

/// A problem or cut row premise weighed in a cut derivation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowPremise {
    /// Problem constraint row side scaled by `divisor` with right-hand side `value`.
    Problem {
        /// Problem row identifier.
        row: model_row::Id,
        /// Lower (`>=`) or upper (`<=`) side of the row.
        side: domain::Side,
        /// Positive divisor applied when reading an all-integer row's scaled activity.
        divisor: i64,
        /// Exact right-hand side value on the chosen side.
        value: i64,
    },
    /// Previously appended cutting-plane row `row_ref` (`<= value`).
    Cut {
        /// Cut pool or local cut reference.
        row_ref: row_origin::RowRef,
        /// Right-hand side upper bound of the cut row.
        value: i64,
    },
}

impl RowPremise {
    /// Constructs a problem-row premise.
    #[must_use]
    pub const fn problem(row: model_row::Id, side: domain::Side, divisor: i64, value: i64) -> Self {
        Self::Problem {
            row,
            side,
            divisor,
            value,
        }
    }

    /// Constructs a cut-row premise.
    #[must_use]
    pub const fn cut(row_ref: row_origin::RowRef, value: i64) -> Self {
        Self::Cut { row_ref, value }
    }
}

/// A column bound premise (`x <= value` or `x >= value`) used in a cut derivation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnPremise {
    /// Problem column identifier.
    pub column: model_col::Id,
    /// Bound side (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Exact integer bound value.
    pub value: i64,
}

impl ColumnPremise {
    /// Creates a [`ColumnPremise`].
    #[must_use]
    pub const fn new(column: model_col::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Exact bound-substitution relaxation record applied when scaling a cut to engine limits.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelaxedProof {
    /// Positive relaxation divisor applied after rounding.
    pub divisor: i128,
    /// Exact column bounds used to absorb non-zero coefficient remainders.
    pub bounds: Vec<ColumnPremise>,
}

impl RelaxedProof {
    /// Creates a [`RelaxedProof`].
    #[must_use]
    pub fn new(divisor: i128, bounds: Vec<ColumnPremise>) -> Self {
        Self { divisor, bounds }
    }
}

/// Weighted linear-combination and integer-rounding derivation metadata for a [`Cut`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinedProof {
    /// Weighted `(RowPremise, multiplier)` entries combined to form the base inequality.
    pub rows: Vec<(RowPremise, i128)>,
    /// Weighted `(ColumnPremise, multiplier)` bound substitutions added to the combination.
    pub columns: Vec<(ColumnPremise, i128)>,
    /// Positive integer divisor used to normalize or round the inequality (`>= 1`).
    pub divisor: i128,
    /// Whether integer RHS floor rounding was applied.
    pub round_mode: RoundMode,
    /// Optional relaxation step applied to keep coefficients within engine limits.
    pub relaxed: Option<RelaxedProof>,
}

impl CombinedProof {
    /// Creates a [`CombinedProof`] with no relaxation step.
    #[must_use]
    pub fn new(
        rows: Vec<(RowPremise, i128)>,
        columns: Vec<(ColumnPremise, i128)>,
        divisor: i128,
        round_mode: RoundMode,
    ) -> Self {
        Self {
            rows,
            columns,
            divisor: divisor.max(1),
            round_mode,
            relaxed: None,
        }
    }

    /// Attaches a [`RelaxedProof`] step.
    #[must_use]
    pub fn with_relaxed(mut self, relaxed: Option<RelaxedProof>) -> Self {
        self.relaxed = relaxed;
        self
    }
}

/// One inequality premise weighed inside a disjunctive [`SplitArm`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitPremise {
    /// Assumed branch of the integral disjunction (`p^T x <= beta` or `p^T x >= beta + 1`).
    Assumed,
    /// Row inequality premise.
    Row(RowPremise),
    /// Active column bound premise.
    Column(ColumnPremise),
}

/// One arm of a two-term disjunctive split proof.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitArm {
    /// Positive scaling denominator for this arm's multiplier combination.
    pub scale: i128,
    /// Non-negative integer weights assigned to premises in this arm.
    pub weights: Vec<(SplitPremise, i128)>,
}

impl SplitArm {
    /// Creates a [`SplitArm`].
    #[must_use]
    pub fn new(scale: i128, weights: Vec<(SplitPremise, i128)>) -> Self {
        Self {
            scale: scale.max(1),
            weights,
        }
    }
}

/// Two-arm integral split derivation `p^T x <= beta \/ p^T x >= beta + 1`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitProof {
    /// Integral disjunction vector `p` in canonical column order.
    pub disjunction_terms: Vec<(model_col::Id, i128)>,
    /// Floor disjunction bound `beta` (`p^T x <= beta` on arm 0, `>= beta + 1` on arm 1).
    pub disjunction_rhs: i128,
    /// Exact Farkas/LP proof arms for the two sides of the disjunction.
    pub arms: [SplitArm; 2],
    /// Optional relaxation step applied to keep coefficients within engine limits.
    pub relaxed: Option<RelaxedProof>,
}

impl SplitProof {
    /// Creates a [`SplitProof`].
    #[must_use]
    pub fn new(
        disjunction_terms: Vec<(model_col::Id, i128)>,
        disjunction_rhs: i128,
        arms: [SplitArm; 2],
    ) -> Self {
        Self {
            disjunction_terms,
            disjunction_rhs,
            arms,
            relaxed: None,
        }
    }

    /// Attaches a [`RelaxedProof`] step.
    #[must_use]
    pub fn with_relaxed(mut self, relaxed: Option<RelaxedProof>) -> Self {
        self.relaxed = relaxed;
        self
    }
}

/// Exact derivation origin stored inside [`CutProof`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofOrigin {
    /// Derived from a weighted combination and integer/MIR rounding of rows and bounds.
    Combined(CombinedProof),
    /// Derived from a two-arm integral split disjunction.
    Split(SplitProof),
}

/// Complete exact derivation and validity metadata attached to every [`Cut`].
///
/// Self-contained and `Send + Sync` so exact proof certificates can reference a cut's derivation
/// cleanly even after the cut is evicted from `CutPool`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutProof {
    /// Level and search-tree validity scope over which this cut holds.
    pub validity: validity::Validity,
    /// Exact combined or disjunctive split derivation trace.
    pub origin: ProofOrigin,
}

impl CutProof {
    /// Creates a [`CutProof`] from `validity` and `origin`.
    #[must_use]
    pub const fn new(validity: validity::Validity, origin: ProofOrigin) -> Self {
        Self { validity, origin }
    }

    /// Creates a [`CutProof`] backed by a [`CombinedProof`].
    #[must_use]
    pub const fn combined(validity: validity::Validity, combined: CombinedProof) -> Self {
        Self {
            validity,
            origin: ProofOrigin::Combined(combined),
        }
    }

    /// Creates a [`CutProof`] backed by a [`SplitProof`].
    #[must_use]
    pub const fn split(validity: validity::Validity, split: SplitProof) -> Self {
        Self {
            validity,
            origin: ProofOrigin::Split(split),
        }
    }

    /// Returns the validity scope of this proof.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Returns the combined-multiplier derivation if this proof is [`ProofOrigin::Combined`].
    #[must_use]
    pub const fn as_combined(&self) -> Option<&CombinedProof> {
        match &self.origin {
            ProofOrigin::Combined(combined) => Some(combined),
            ProofOrigin::Split(_) => None,
        }
    }

    /// Returns the split derivation if this proof is [`ProofOrigin::Split`].
    #[must_use]
    pub const fn as_split(&self) -> Option<&SplitProof> {
        match &self.origin {
            ProofOrigin::Split(split) => Some(split),
            ProofOrigin::Combined(_) => None,
        }
    }

    /// Returns a copy with `validity` tightened via [`validity::Validity::join`].
    #[must_use]
    pub fn joined_with(&self, other: validity::Validity) -> Option<Self> {
        let validity = self.validity.join(other)?;

        Some(Self {
            validity,
            origin: self.origin.clone(),
        })
    }
}

/// Validated integer cutting plane `sum(a_j * x_j) <= upper` over problem columns.
///
/// Guarantees sorted strictly-increasing column identifiers, non-zero coefficients within
/// [`domain::COEFFICIENT_LIMIT`], exact `i64` right-hand side, [`row_origin::CutFamily`] and
/// [`SeparatorSlot`] attribution, and full [`CutProof`] metadata.
#[derive(Clone, Debug)]
pub struct Cut {
    terms: Vec<(model_col::Id, i64)>,
    upper: i64,
    norm: f64,
    sig_mask: u64,
    family: row_origin::CutFamily,
    slot: SeparatorSlot,
    proof: CutProof,
}

impl PartialEq for Cut {
    fn eq(&self, other: &Self) -> bool {
        self.terms == other.terms
            && self.upper == other.upper
            && self.family == other.family
            && self.slot == other.slot
            && self.proof == other.proof
    }
}

impl Eq for Cut {}

impl Cut {
    /// Constructs a validated [`Cut`] from canonical `terms`, `upper`, `slot`, and `proof`.
    ///
    /// Fails with [`CutError`] if `terms` is empty, unsorted, contains duplicate columns, contains
    /// a zero coefficient, or exceeds [`domain::COEFFICIENT_LIMIT`].
    pub fn new(
        terms: Vec<(model_col::Id, i64)>,
        upper: i64,
        slot: SeparatorSlot,
        proof: CutProof,
    ) -> Result<Self, CutError> {
        if terms.is_empty() {
            return Err(CutError::EmptyCut);
        }
        let mut prev: Option<model_col::Id> = None;
        let mut sq_sum = 0.0_f64;
        let mut sig_mask = 0_u64;
        for &(col, coeff) in &terms {
            if coeff == 0 {
                return Err(CutError::ZeroCoefficient);
            }
            if !domain::Coefficient::admits(i128::from(coeff)) {
                return Err(CutError::CoefficientOutOfRange {
                    coefficient: i128::from(coeff),
                });
            }
            if let Some(last) = prev
                && col <= last
            {
                return Err(CutError::UnsortedTerms);
            }
            prev = Some(col);
            sq_sum += (coeff as f64).powi(2);
            sig_mask |= 1_u64 << (col.slot() & 63);
        }
        let norm = sq_sum.sqrt().max(f64::MIN_POSITIVE);

        Ok(Self {
            terms,
            upper,
            norm,
            sig_mask,
            family: slot.cut_family(),
            slot,
            proof,
        })
    }

    /// Returns the non-zero `(column, coefficient)` terms in strictly ascending column order.
    #[must_use]
    pub fn terms(&self) -> &[(model_col::Id, i64)] {
        &self.terms
    }

    /// Returns the exact integer right-hand side `upper` of `sum(a_j * x_j) <= upper`.
    #[must_use]
    pub const fn upper(&self) -> i64 {
        self.upper
    }

    /// Returns the [`row_origin::CutFamily`] tag recorded in `milp-core`.
    #[must_use]
    pub const fn family(&self) -> row_origin::CutFamily {
        self.family
    }

    /// Returns the originating [`SeparatorSlot`] across all nine exact separators.
    #[must_use]
    pub const fn separator(&self) -> SeparatorSlot {
        self.slot
    }

    /// Returns the derivation proof metadata attached to this cut.
    #[must_use]
    pub const fn proof(&self) -> &CutProof {
        &self.proof
    }

    /// Consumes this cut and returns its derivation proof metadata.
    #[must_use]
    pub fn into_proof(self) -> CutProof {
        self.proof
    }

    /// Returns the cached Euclidean L2 norm `||a||_2` (clamped at `f64::MIN_POSITIVE`).
    #[must_use]
    pub const fn norm(&self) -> f64 {
        self.norm
    }

    /// Returns the 64-bit modulo column bitmask (`1u64 << (col & 63)`) for fast disjointness
    /// filtering during orthogonality selection.
    #[must_use]
    pub(crate) const fn sig_mask(&self) -> u64 {
        self.sig_mask
    }

    /// Returns the level and subtree [`validity::Validity`] scope of this cut.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.proof.validity
    }

    /// Returns the number of non-zero terms in this cut.
    #[must_use]
    pub fn support(&self) -> usize {
        self.terms.len()
    }

    /// Computes coefficient dynamism `max |a_j| / min |a_j|`, or `None` if empty.
    #[must_use]
    pub fn dynamism(&self) -> Option<u128> {
        let mut min_abs = u128::MAX;
        let mut max_abs = 0_u128;
        for &(_, coeff) in &self.terms {
            let abs = u128::from(coeff.unsigned_abs());
            if abs > 0 {
                min_abs = min_abs.min(abs);
                max_abs = max_abs.max(abs);
            }
        }

        (min_abs != u128::MAX && min_abs > 0).then_some(max_abs / min_abs)
    }

    /// Evaluates the floating-point activity `sum(a_j * x_j)` at `point` (steering only).
    #[must_use]
    pub fn activity(&self, point: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|&(col, coeff)| (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0))
            .sum()
    }

    /// Computes the Euclidean efficacy `(activity(point) - upper) / ||a||_2` (steering only).
    #[must_use]
    pub fn efficacy(&self, point: &[f64]) -> f64 {
        (self.activity(point) - (self.upper as f64)) / self.norm()
    }

    /// Computes the cosine parallelism `|a . b| / (||a||_2 * ||b||_2)` with `other`.
    #[must_use]
    pub fn parallelism(&self, other: &Self) -> f64 {
        let mut right = other.terms.iter().peekable();
        let dot: f64 = self
            .terms
            .iter()
            .map(|&(col, val)| {
                while right.next_if(|(other_col, _)| *other_col < col).is_some() {}
                match right.next_if(|(other_col, _)| *other_col == col) {
                    Some(&(_, other_val)) => (val as f64) * (other_val as f64),
                    None => 0.0,
                }
            })
            .sum();

        dot.abs() / (self.norm() * other.norm())
    }

    /// Returns `true` iff exact integer point `point` satisfies `sum(a_j * x_j) <= upper`.
    ///
    /// Promotes to arbitrary-precision `BigInt` automatically if `i128` accumulation overflows.
    #[must_use]
    pub fn satisfies_exact(&self, point: &[i128]) -> bool {
        let mut acc = 0_i128;
        let mut overflow = false;
        for &(col, coeff) in &self.terms {
            let x = point.get(col.slot()).copied().unwrap_or(0);
            if let Some(prod) = i128::from(coeff).checked_mul(x)
                && let Some(next) = acc.checked_add(prod)
            {
                acc = next;
            } else {
                overflow = true;
                break;
            }
        }
        if !overflow {
            return acc <= i128::from(self.upper);
        }

        let big_sum = self
            .terms
            .iter()
            .fold(BigInt::from(0), |sum, &(col, coeff)| {
                let x = point.get(col.slot()).copied().unwrap_or(0);
                sum + BigInt::from(coeff) * BigInt::from(x)
            });
        big_sum <= BigInt::from(self.upper)
    }

    /// Returns `true` iff exact rational point `point` satisfies `sum(a_j * x_j) <= upper`.
    #[must_use]
    pub fn satisfies_rational(&self, point: &[number::Rational]) -> bool {
        let mut acc = number::Rational::from(0_i64);
        for &(col, coeff) in &self.terms {
            if let Some(val) = point.get(col.slot()) {
                let term = val.clone() * number::Rational::from(coeff);
                acc = acc + term;
            }
        }

        acc <= number::Rational::from(self.upper)
    }

    /// Returns a copy with a tightened [`CutProof`] validity if compatible.
    #[must_use]
    pub fn with_validity(&self, validity: validity::Validity) -> Option<Self> {
        let proof = self.proof.joined_with(validity)?;

        Some(Self {
            proof,
            ..self.clone()
        })
    }

    /// Compares two cuts in the same primitive direction (`Ordering::Less` means `self` is
    /// strictly tighter than `other`).
    #[must_use]
    pub fn compare_parallel(&self, other: &Self) -> Option<Ordering> {
        let d_self = terms_gcd(&self.terms);
        let d_other = terms_gcd(&other.terms);
        if d_self <= 0 || d_other <= 0 || self.terms.len() != other.terms.len() {
            return None;
        }
        for ((c1, v1), (c2, v2)) in self.terms.iter().zip(&other.terms) {
            if c1 != c2 || v1 / d_self != v2 / d_other {
                return None;
            }
        }
        let lhs = i128::from(self.upper).checked_mul(i128::from(d_other))?;
        let rhs = i128::from(other.upper).checked_mul(i128::from(d_self))?;

        Some(lhs.cmp(&rhs))
    }
}

fn terms_gcd(terms: &[(model_col::Id, i64)]) -> i64 {
    let g = terms.iter().fold(0_u64, |acc, &(_, v)| {
        milp_exact::integer::gcd_u64(acc, v.unsigned_abs())
    });

    i64::try_from(g).ok().filter(|&v| v > 0).unwrap_or(1)
}

/// Errors returned by cut construction, pool operations, or separation rounds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CutError {
    /// Cut contained no non-zero terms.
    #[error("cutting plane contains no non-zero terms")]
    EmptyCut,
    /// Cut terms were not in strictly ascending column order.
    #[error("cutting plane terms are not strictly ordered by column id")]
    UnsortedTerms,
    /// Cut contained an explicit zero coefficient.
    #[error("cutting plane contains a zero coefficient")]
    ZeroCoefficient,
    /// Coefficient exceeded `domain::COEFFICIENT_LIMIT` (`2^46`).
    #[error("cutting plane coefficient {coefficient} exceeds exact limit")]
    CoefficientOutOfRange {
        /// Out-of-range coefficient value.
        coefficient: i128,
    },
    /// Right-hand side `upper` could not fit into `i64`.
    #[error("cutting plane upper bound {upper} exceeds i64 range")]
    UpperOutOfRange {
        /// Out-of-range upper bound value.
        upper: i128,
    },
    /// Cut premises or pool insertion carried incompatible validity scopes.
    #[error("incompatible lexicographic or subtree validity scopes")]
    IncompatibleValidity,
    /// Node LP query or append failed.
    #[error(transparent)]
    NodeLp(#[from] lp_node::NodeError),
    /// Internal invariant fault.
    #[error(transparent)]
    Invariant(#[from] core_invariant::Error),
}
