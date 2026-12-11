//! Canonical valid-inequality representation, SHA-like structural fingerprints, exact proof
//! witnesses, and VIPR-ready derivation metadata for all emitted cutting planes.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use milp_core::problem::{column, constraint};
use milp_core::space::{node as space_node, validity};
use milp_core::{domain, row_origin};

use crate::kernel::structure;

/// Cutting-plane family identifier tagged on every separated inequality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeparatorSlot {
    /// Lifted 0-1 knapsack cover inequalities.
    Knapsack,
    /// Complemented mixed-integer rounding (c-MIR) inequalities.
    Mir,
    /// Violated binary clique inequalities.
    Clique,
    /// Mod-2 `{0, 1/2}` Chvátal-Gomory cuts.
    ZeroHalf,
    /// Lifted simple generalized flow cover inequalities.
    Flow,
    /// Strong Chvátal-Gomory rank-1 cuts.
    StrongCg,
    /// Numerically safe Gomory mixed-integer cuts from simplex tableau rows.
    Gomory,
    /// Implication and GUB-implied variable-bound cuts.
    Implied,
    /// Localized lift-and-project disjunctive CGLP cuts.
    Cglp,
}

impl SeparatorSlot {
    /// Returns the bit index `(0..9)` inside `family_bits`.
    #[must_use]
    pub const fn bit(self) -> u32 {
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

    /// Maps into [`row_origin::CutFamily`] for solver telemetry and pool tagging, returning
    /// `None` for disjunctive CGLP cuts outside the eight core canonical families.
    #[must_use]
    pub const fn to_core_family(self) -> Option<row_origin::CutFamily> {
        match self {
            Self::Knapsack => Some(row_origin::CutFamily::Knapsack),
            Self::Mir => Some(row_origin::CutFamily::Mir),
            Self::Clique => Some(row_origin::CutFamily::Clique),
            Self::ZeroHalf => Some(row_origin::CutFamily::ZeroHalf),
            Self::Flow => Some(row_origin::CutFamily::Flow),
            Self::StrongCg => Some(row_origin::CutFamily::StrongCg),
            Self::Gomory => Some(row_origin::CutFamily::Gomory),
            Self::Implied => Some(row_origin::CutFamily::Implied),
            Self::Cglp => None,
        }
    }

    /// All 9 canonical separator slots in pipeline execution order.
    pub const ALL: [Self; 9] = [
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
}

/// Exact row inequality consumed as a linear proof premise.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowPremise {
    /// Original linear, cardinality, or fixed-active indicator constraint in `problem`.
    Problem {
        /// Constraint identifier inside [`milp_core::problem::Problem`].
        constraint: constraint::Id,
        /// Consumed constraint bound side (`Lower` multiplies by `-1`, `Upper` by `+1`).
        side: domain::Side,
        /// Exact positive integer divisor applied to the constraint before combination.
        divisor: i64,
        /// Exact right-hand side bound after division.
        value: i64,
    },
    /// Previously emitted cutting plane in the LP or cut pool.
    Cut {
        /// Pool or local row reference.
        row_ref: row_origin::RowRef,
        /// Exact right-hand side upper bound of the referenced cut.
        value: i64,
    },
}

impl RowPremise {
    /// Constructs a problem constraint premise.
    #[must_use]
    pub const fn problem(
        constraint: constraint::Id,
        side: domain::Side,
        divisor: i64,
        value: i64,
    ) -> Self {
        Self::Problem {
            constraint,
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

/// Exact variable bound premise consumed by a cut derivation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnPremise {
    /// Bounded variable column.
    pub column: column::Id,
    /// Bound side (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Exact bound value valid in the cut's scope.
    pub value: i64,
}

impl ColumnPremise {
    /// Constructs a [`ColumnPremise`].
    #[must_use]
    pub const fn new(column: column::Id, side: domain::Side, value: i64) -> Self {
        Self {
            column,
            side,
            value,
        }
    }
}

/// Rounding discipline applied after linear combination of premises.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundMode {
    /// Linear combination holds without post-combination integer rounding.
    Exact,
    /// Floor/Chvátal-Gomory rounding by `divisor` holds when all remaining coefficients are integer.
    IntegerRounded,
}

/// Linear combination and rounding witness for rank-1 or higher-rank cuts.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinedProof {
    /// Non-negative weights multiplying [`RowPremise`] inequalities.
    pub rows: Vec<(RowPremise, i128)>,
    /// Non-negative weights multiplying [`ColumnPremise`] bounds.
    pub columns: Vec<(ColumnPremise, i128)>,
    /// Positive denominator used for integer/MIR rounding (`1` when unrounded).
    pub divisor: i128,
    /// Rounding discipline justifying the final right-hand side.
    pub round: RoundMode,
}

impl CombinedProof {
    /// Constructs a [`CombinedProof`].
    #[must_use]
    pub const fn new(
        rows: Vec<(RowPremise, i128)>,
        columns: Vec<(ColumnPremise, i128)>,
        divisor: i128,
        round: RoundMode,
    ) -> Self {
        Self {
            rows,
            columns,
            divisor,
            round,
        }
    }
}

/// Disjunctive premise entry inside one branch arm of a [`SplitProof`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitPremise {
    /// Disjunctive split assumption (`d^T x <= floor` on arm 0 or `d^T x >= floor + 1` on arm 1).
    Assumed,
    /// Linear problem or cut row premise.
    Row(RowPremise),
    /// Column bound premise.
    Column(ColumnPremise),
}

/// Linear combination proving the valid inequality along one side of a split disjunction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitArm {
    /// Positive scaling divisor on this arm (`1` for pure LP linear combination).
    pub divisor: i128,
    /// Non-negative weights over assumptions, rows, and column bounds.
    pub premises: Vec<(SplitPremise, i128)>,
}

impl SplitArm {
    /// Constructs a [`SplitArm`].
    #[must_use]
    pub const fn new(divisor: i128, premises: Vec<(SplitPremise, i128)>) -> Self {
        Self { divisor, premises }
    }
}

/// Disjunctive split proof uniting arm `d^T x <= floor` and arm `d^T x >= floor + 1`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitProof {
    /// Integer disjunction vector `d`.
    pub disjunction: Vec<(column::Id, i128)>,
    /// Integer split floor (`d^T x <= floor` vs `d^T x >= floor + 1`).
    pub floor: i128,
    /// Proof witnesses for `[arm_down, arm_up]`.
    pub arms: [SplitArm; 2],
}

impl SplitProof {
    /// Constructs a [`SplitProof`].
    #[must_use]
    pub const fn new(
        disjunction: Vec<(column::Id, i128)>,
        floor: i128,
        arms: [SplitArm; 2],
    ) -> Self {
        Self {
            disjunction,
            floor,
            arms,
        }
    }
}

/// Post-derivation coarsening witness wrapping a base [`ProofEvidence`] after remainder
/// substitution and power-of-two scaling.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelaxedProof {
    /// Underlying proof witness prior to coarsening.
    pub base: Box<ProofEvidence>,
    /// Positive coarsening divisor applied after `base`.
    pub divisor: i128,
    /// Additional row premises consumed when substituting unbounded remainders.
    pub extra_rows: Vec<(RowPremise, i128)>,
    /// Column bounds and substitution weights consumed to absorb remainder coefficients.
    pub extra_columns: Vec<(ColumnPremise, i128)>,
    /// Rounding discipline applied after dividing the right-hand side by `divisor`.
    pub round: RoundMode,
}

impl RelaxedProof {
    /// Constructs a [`RelaxedProof`].
    #[must_use]
    pub const fn new(
        base: Box<ProofEvidence>,
        divisor: i128,
        extra_rows: Vec<(RowPremise, i128)>,
        extra_columns: Vec<(ColumnPremise, i128)>,
        round: RoundMode,
    ) -> Self {
        Self {
            base,
            divisor,
            extra_rows,
            extra_columns,
            round,
        }
    }
}

/// Exact derivation evidence backing a emitted cutting plane.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofEvidence {
    /// Direct or rounded linear combination witness.
    Combined(CombinedProof),
    /// Disjunctive split (`Unsplit`) witness.
    Split(SplitProof),
    /// Post-derivation coarsened or mixed-integer relaxed witness.
    Relaxed(Box<RelaxedProof>),
}

impl ProofEvidence {
    /// Returns `true` iff every premise in this evidence references only original problem axioms.
    #[must_use]
    pub fn is_rank_one(&self) -> bool {
        match self {
            Self::Combined(comb) => comb
                .rows
                .iter()
                .all(|(rp, _)| !matches!(rp, RowPremise::Cut { .. })),
            Self::Split(split) => split.arms.iter().all(|arm| {
                arm.premises
                    .iter()
                    .all(|(sp, _)| !matches!(sp, SplitPremise::Row(RowPremise::Cut { .. })))
            }),
            Self::Relaxed(rel) => {
                rel.base.is_rank_one()
                    && rel
                        .extra_rows
                        .iter()
                        .all(|(rp, _)| !matches!(rp, RowPremise::Cut { .. }))
            }
        }
    }
}

/// Complete exact mathematical validity witness and scope attached to every [`Cut`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutProof {
    /// Level and search-tree subtree scope where the cut holds.
    pub validity: validity::Validity,
    /// Underlying exact combination or split witness.
    pub evidence: ProofEvidence,
}

impl CutProof {
    /// Wraps a [`CombinedProof`] with explicit scope `validity`.
    #[must_use]
    pub const fn combined(validity: validity::Validity, proof: CombinedProof) -> Self {
        Self {
            validity,
            evidence: ProofEvidence::Combined(proof),
        }
    }

    /// Wraps a [`SplitProof`] with explicit scope `validity`.
    #[must_use]
    pub const fn split(validity: validity::Validity, proof: SplitProof) -> Self {
        Self {
            validity,
            evidence: ProofEvidence::Split(proof),
        }
    }

    /// Wraps a [`RelaxedProof`] with explicit scope `validity`.
    #[must_use]
    pub fn relaxed(validity: validity::Validity, proof: RelaxedProof) -> Self {
        Self {
            validity,
            evidence: ProofEvidence::Relaxed(Box::new(proof)),
        }
    }

    /// Returns the cut's validity scope.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Borrows [`CombinedProof`] when this is a linear/rounded derivation.
    #[must_use]
    pub const fn as_combined(&self) -> Option<&CombinedProof> {
        match &self.evidence {
            ProofEvidence::Combined(c) => Some(c),
            ProofEvidence::Split(_) | ProofEvidence::Relaxed(_) => None,
        }
    }

    /// Borrows [`SplitProof`] when this is a disjunctive split derivation.
    #[must_use]
    pub const fn as_split(&self) -> Option<&SplitProof> {
        match &self.evidence {
            ProofEvidence::Split(s) => Some(s),
            ProofEvidence::Combined(_) | ProofEvidence::Relaxed(_) => None,
        }
    }

    /// Returns `true` iff every premise in this proof references only original problem axioms
    /// (zero references to earlier pool/local cutting planes).
    #[must_use]
    pub fn is_rank_one(&self) -> bool {
        self.evidence.is_rank_one()
    }

    /// Returns a cloned copy upgraded to target validity when joining scopes.
    #[must_use]
    pub fn with_validity(&self, validity: validity::Validity) -> Self {
        Self {
            validity,
            evidence: self.evidence.clone(),
        }
    }
}

/// Deterministic 64-bit structural column fingerprint used for fast cosine orthogonality checks
/// across pools of cutting planes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CutHash {
    /// Two-bit column support bitmask sampled over `col.slot() & 63`.
    pub mask: u64,
    /// Deterministic Mix64 signature over normalized `(col, sign)` terms.
    pub digest: u64,
}

impl CutHash {
    /// Computes the structural support mask and Mix64 digest for canonical `terms`.
    #[must_use]
    pub fn from_terms(terms: &[(column::Id, i64)]) -> Self {
        let mut mask = 0_u64;
        let mut h = 0x9e37_79b9_7f4a_7c15_u64;
        for &(col, coeff) in terms {
            let bit = u64::from(col.get() & 63);
            mask |= 1_u64 << bit;
            let s = u64::from(coeff < 0);
            h = splitmix64(h ^ ((u64::from(col.get()) << 1) | s));
        }

        Self { mask, digest: h }
    }
}

/// Explicit VIPR-ready derivation step blueprint carried on every emitted [`Cut`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViprDerivationKind {
    /// Single Chvátal-Gomory / MIR derivation (`lin` when `divisor == 1` and exact, else `rnd`).
    LinearOrRounded {
        /// Whether divisor rounding applies (`true` -> `rnd`, `false` -> `lin`).
        rounded: bool,
        /// Exact divisor multiplying `rows` and `columns` before integer rounding.
        divisor: i128,
        /// Consumed problem or cut row premises.
        rows: Vec<(RowPremise, i128)>,
        /// Consumed exact column bound premises.
        columns: Vec<(ColumnPremise, i128)>,
    },
    /// Disjunctive branch-and-unsplit (`asm`, `lin`/`rnd` per arm, terminated by `uns`).
    DisjunctiveUnsplit {
        /// Integer split vector `d`.
        disjunction: Vec<(column::Id, i128)>,
        /// Split floor `b` (`d^T x <= b` vs `d^T x >= b + 1`).
        floor: i128,
        /// Arms `[arm_down, arm_up]` discharging both assumptions into the final inequality.
        arms: [SplitArm; 2],
    },
    /// Post-derivation coarsened or mixed-integer relaxed witness not certifiable as a single step.
    Relaxed,
}

/// Complete self-contained VIPR-ready derivation metadata attached directly to each [`Cut`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViprCutMetadata {
    /// Canonical sparse `(column, coeff)` coefficients of `a^T x <= upper`.
    pub terms: Vec<(column::Id, i64)>,
    /// Exact integer right-hand side `upper`.
    pub upper: i64,
    /// Proof rank indicator (`true` when referencing zero prior cutting planes).
    pub is_rank_one: bool,
    /// Structured VIPR-ready derivation recipe matching the [`CutProof`].
    pub kind: ViprDerivationKind,
}

impl ViprCutMetadata {
    fn from_cut(terms: Vec<(column::Id, i64)>, upper: i64, proof: &CutProof) -> Self {
        let is_rank_one = proof.is_rank_one();
        let kind = match &proof.evidence {
            ProofEvidence::Combined(comb) => ViprDerivationKind::LinearOrRounded {
                rounded: comb.round == RoundMode::IntegerRounded || comb.divisor > 1,
                divisor: comb.divisor.max(1),
                rows: comb.rows.clone(),
                columns: comb.columns.clone(),
            },
            ProofEvidence::Split(split) => ViprDerivationKind::DisjunctiveUnsplit {
                disjunction: split.disjunction.clone(),
                floor: split.floor,
                arms: split.arms.clone(),
            },
            ProofEvidence::Relaxed(_) => ViprDerivationKind::Relaxed,
        };

        Self {
            terms,
            upper,
            is_rank_one,
            kind,
        }
    }
}

/// Exact valid linear cutting plane `sum_j a_j x_j <= upper` emitted by any separator.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    slot: SeparatorSlot,
    terms: Vec<(column::Id, i64)>,
    upper: i64,
    proof: CutProof,
    hash: CutHash,
}

impl Cut {
    /// Constructs a canonicalized [`Cut`] merging duplicate columns and dropping zero terms.
    #[must_use]
    pub fn new(
        slot: SeparatorSlot,
        mut raw_terms: Vec<(column::Id, i64)>,
        upper: i64,
        proof: CutProof,
    ) -> Option<Self> {
        raw_terms.retain(|&(_, coeff)| coeff != 0);
        if raw_terms.is_empty() {
            return None;
        }
        raw_terms.sort_unstable_by_key(|&(col, _)| col);
        let mut terms: Vec<(column::Id, i64)> = Vec::with_capacity(raw_terms.len());
        let mut idx = 0_usize;
        while let Some(&(col, first_coeff)) = raw_terms.get(idx) {
            let mut acc = i128::from(first_coeff);
            idx = idx.saturating_add(1);
            while let Some(&(next_col, next_coeff)) = raw_terms.get(idx) {
                if next_col != col {
                    break;
                }
                acc = acc.checked_add(i128::from(next_coeff))?;
                idx = idx.saturating_add(1);
            }
            if acc != 0 {
                terms.push((col, i64::try_from(acc).ok()?));
            }
        }
        if terms.is_empty() {
            return None;
        }
        let hash = CutHash::from_terms(&terms);

        Some(Self {
            slot,
            terms,
            upper,
            proof,
            hash,
        })
    }

    /// Returns the separator family that produced this inequality.
    #[must_use]
    pub const fn slot(&self) -> SeparatorSlot {
        self.slot
    }

    /// Returns canonical sparse `(column::Id, i64)` pairs sorted ascending by column identifier.
    #[must_use]
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns exact upper right-hand side `upper`.
    #[must_use]
    pub const fn upper(&self) -> i64 {
        self.upper
    }

    /// Returns the exact validity scope carried by the underlying [`CutProof`].
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.proof.validity
    }

    /// Borrows the complete exact derivation witness.
    #[must_use]
    pub const fn proof(&self) -> &CutProof {
        &self.proof
    }

    /// Constructs deterministic VIPR-ready derivation metadata matching this cut's proof.
    #[must_use]
    pub fn vipr_metadata(&self) -> ViprCutMetadata {
        ViprCutMetadata::from_cut(self.terms.clone(), self.upper, &self.proof)
    }

    /// Returns the precomputed structural hash signature.
    #[must_use]
    pub const fn hash(&self) -> CutHash {
        self.hash
    }

    /// Returns the support size (number of non-zero coefficients).
    #[must_use]
    pub fn support(&self) -> usize {
        self.terms.len()
    }

    /// Returns `max |a_j| / min |a_j|` across non-zero coefficients, or `None` when empty.
    #[must_use]
    pub fn dynamism(&self) -> Option<u128> {
        let mut min_abs = u128::MAX;
        let mut max_abs = 0_u128;
        for &(_, c) in &self.terms {
            let a = u128::from(c.unsigned_abs());
            min_abs = min_abs.min(a);
            max_abs = max_abs.max(a);
        }
        (max_abs > 0 && min_abs > 0).then_some(max_abs / min_abs)
    }

    /// Returns maximum absolute integer coefficient `max |a_j|`.
    #[must_use]
    pub fn max_abs_coeff(&self) -> u64 {
        self.terms
            .iter()
            .map(|&(_, c)| c.unsigned_abs())
            .max()
            .unwrap_or(0)
    }

    /// Evaluates floating-point row activity `a^T point` (steering only).
    #[must_use]
    pub fn activity(&self, point: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|&(col, coeff)| (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0))
            .sum()
    }

    /// Evaluates Euclidean norm `||a||_2` (steering only).
    #[must_use]
    pub fn norm(&self) -> f64 {
        self.terms
            .iter()
            .map(|&(_, c)| {
                let v = c as f64;
                v * v
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Evaluates signed normalized violation `(a^T point - upper) / ||a||_2`.
    #[must_use]
    pub fn efficacy(&self, point: &[f64]) -> f64 {
        let norm = self.norm();
        if !norm.is_finite() || norm <= 0.0 {
            return 0.0;
        }
        let viol = self.activity(point) - (self.upper as f64);
        if viol.is_finite() { viol / norm } else { 0.0 }
    }

    /// Evaluates exact integer satisfaction `sum_j a_j x_j <= upper` without floating-point error.
    #[must_use]
    pub fn satisfies_exact(&self, point: &[i128]) -> bool {
        let mut sum = 0_i128;
        for &(col, coeff) in &self.terms {
            let Some(&x) = point.get(col.slot()) else {
                return false;
            };
            let Some(prod) = i128::from(coeff).checked_mul(x) else {
                return false;
            };
            let Some(next) = sum.checked_add(prod) else {
                return false;
            };
            sum = next;
        }

        sum <= i128::from(self.upper)
    }

    /// Evaluates cosine similarity `|a^T b| / (||a|| ||b||)` against another sorted cut using
    /// bitmask pre-filtering.
    #[must_use]
    pub fn parallelism(&self, other: &Self) -> f64 {
        if (self.hash.mask & other.hash.mask) == 0 {
            return 0.0;
        }
        let n1 = self.norm();
        let n2 = other.norm();
        if n1 <= 0.0 || n2 <= 0.0 || !n1.is_finite() || !n2.is_finite() {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut i = 0_usize;
        let mut j = 0_usize;
        while let (Some(&(c1, a1)), Some(&(c2, a2))) = (self.terms.get(i), other.terms.get(j)) {
            if c1 == c2 {
                dot += (a1 as f64) * (a2 as f64);
                i = i.saturating_add(1);
                j = j.saturating_add(1);
            } else if c1 < c2 {
                i = i.saturating_add(1);
            } else {
                j = j.saturating_add(1);
            }
        }

        (dot.abs() / (n1 * n2)).clamp(0.0, 1.0)
    }
}

/// Reconciles scope `a` with scope `b` cleanly along optional tree `lineage`.
#[must_use]
pub fn join_validity(
    a: validity::Validity,
    b: validity::Validity,
    lineage: Option<&space_node::Lineage>,
) -> Option<validity::Validity> {
    if a == b {
        return Some(a);
    }
    match lineage {
        Some(lin) => a.join_along(b, lin),
        None => a.join(b),
    }
}

/// Checks whether a column has binary `{0, 1}` exact bounds at the current relaxation.
#[must_use]
pub fn is_binary_domain(col: &column::Column, sides: crate::cuts::exact::BoundSides) -> bool {
    col.integrality() == column::Integrality::Integer
        && sides.exact_lower() == Some(0)
        && sides.exact_upper() == Some(1)
}

/// Checks whether two binary literals satisfy a clique relation under `sense`.
#[must_use]
pub const fn is_exact_clique_sense(sense: structure::CliqueSense) -> bool {
    matches!(
        sense,
        structure::CliqueSense::AtMostOne | structure::CliqueSense::ExactlyOne
    )
}

const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
