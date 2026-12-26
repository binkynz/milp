//! Canonical valid-inequality representation and structural fingerprints.
//!
//! Lowers [`Cut`], [`CutHash`], [`SeparatorSlot`], and [`join_validity`] into
//! `kernel` alongside [`super::cut_proof`] so cutting-plane separators, pools,
//! and proof certification share one canonical representation.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use milp_core::problem::column;
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};

use super::cut_proof;

/// Cutting-plane family identifier tagged on every separated inequality.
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

/// Exact valid linear cutting plane `sum_j a_j x_j <= upper` emitted by any separator.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    slot: SeparatorSlot,
    terms: Vec<(column::Id, i64)>,
    upper: i64,
    proof: cut_proof::CutProof,
    hash: CutHash,
}

impl Cut {
    /// Constructs a canonicalized [`Cut`] merging duplicate columns and dropping zero terms.
    #[must_use]
    pub fn new(
        slot: SeparatorSlot,
        mut raw_terms: Vec<(column::Id, i64)>,
        upper: i64,
        proof: cut_proof::CutProof,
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

    /// Returns the exact validity scope carried by the underlying [`cut_proof::CutProof`].
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.proof.validity()
    }

    /// Borrows the complete exact derivation witness.
    #[must_use]
    pub const fn proof(&self) -> &cut_proof::CutProof {
        &self.proof
    }

    /// Constructs deterministic VIPR-ready derivation metadata matching this cut's proof.
    #[must_use]
    pub fn vipr_metadata(&self) -> cut_proof::ViprCutMetadata {
        cut_proof::ViprCutMetadata::from_cut(self.terms.clone(), self.upper, &self.proof)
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

const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
