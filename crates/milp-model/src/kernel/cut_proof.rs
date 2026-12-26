//! Exact proof-premise IR and VIPR derivation metadata for cutting planes.
//!
//! Lowers pure proof witness types (`RowPremise`, `ColumnPremise`, `CombinedProof`,
//! `SplitProof`, `RelaxedProof`, `ProofEvidence`, `CutProof`, and
//! `ViprDerivationKind`) into `kernel` so cutting-plane separators and proof
//! certification share one canonical IR with zero cross-leaf coupling.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.

use milp_core::problem::{column, constraint};
use milp_core::space::{node, validity};
use milp_core::{domain, row_origin};

/// Exact row inequality consumed as a linear proof premise.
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
        /// Exact unscaled axiom right-hand side bound before division.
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

/// Exact derivation evidence backing an emitted cutting plane.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofEvidence {
    /// Direct or rounded linear combination witness.
    Combined(CombinedProof),
    /// Disjunctive split (`Unsplit`) witness.
    Split(SplitProof),
    /// Post-derivation coarsened or mixed-integer relaxed witness.
    Relaxed(Box<RelaxedProof>),
    /// Row returned by a user lazy constraint: part of the model, so it has no derivation premises.
    Lazy,
    /// Uncertified cut emitted only outside VIPR mode when no explicit derivation premises are
    /// available.
    Uncertified,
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
            Self::Lazy | Self::Uncertified => false,
        }
    }
}

/// Complete exact mathematical validity witness and scope attached to every cutting plane.
///
/// The scope is private and can only narrow:
///
/// ```compile_fail,E0616
/// use milp_core::space::validity::ValidityGuard;
/// use milp_model::kernel::cut_proof::CutProof;
///
/// let mut proof = CutProof::lazy(ValidityGuard::global());
/// proof.guard = ValidityGuard::global();
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutProof {
    /// Level and search-tree subtree scope where the cut holds.
    guard: validity::ValidityGuard,
    /// Underlying exact combination or split witness.
    pub evidence: ProofEvidence,
}

impl CutProof {
    /// Wraps a [`CombinedProof`] with explicit scope `guard`.
    #[must_use]
    pub const fn combined(guard: validity::ValidityGuard, proof: CombinedProof) -> Self {
        Self {
            guard,
            evidence: ProofEvidence::Combined(proof),
        }
    }

    /// Wraps a [`SplitProof`] with explicit scope `guard`.
    #[must_use]
    pub const fn split(guard: validity::ValidityGuard, proof: SplitProof) -> Self {
        Self {
            guard,
            evidence: ProofEvidence::Split(proof),
        }
    }

    /// Wraps a [`RelaxedProof`] with explicit scope `guard`.
    #[must_use]
    pub fn relaxed(guard: validity::ValidityGuard, proof: RelaxedProof) -> Self {
        Self {
            guard,
            evidence: ProofEvidence::Relaxed(Box::new(proof)),
        }
    }

    /// Constructs an uncertified [`CutProof`] with explicit scope `guard` for cuts emitted
    /// outside VIPR mode when no explicit derivation premises are available.
    #[must_use]
    pub const fn uncertified(guard: validity::ValidityGuard) -> Self {
        Self {
            guard,
            evidence: ProofEvidence::Uncertified,
        }
    }

    /// Constructs the [`CutProof`] of a user lazy row holding under `guard`.
    #[must_use]
    pub const fn lazy(guard: validity::ValidityGuard) -> Self {
        Self {
            guard,
            evidence: ProofEvidence::Lazy,
        }
    }

    /// Returns the cut's validity scope.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.guard.validity()
    }

    /// Returns the cut's scope together with its symmetry taint.
    #[must_use]
    pub const fn guard(&self) -> validity::ValidityGuard {
        self.guard
    }

    /// Borrows [`CombinedProof`] when this is a linear/rounded derivation.
    #[must_use]
    pub const fn as_combined(&self) -> Option<&CombinedProof> {
        match &self.evidence {
            ProofEvidence::Combined(c) => Some(c),
            ProofEvidence::Split(_)
            | ProofEvidence::Relaxed(_)
            | ProofEvidence::Lazy
            | ProofEvidence::Uncertified => None,
        }
    }

    /// Borrows [`SplitProof`] when this is a disjunctive split derivation.
    #[must_use]
    pub const fn as_split(&self) -> Option<&SplitProof> {
        match &self.evidence {
            ProofEvidence::Split(s) => Some(s),
            ProofEvidence::Combined(_)
            | ProofEvidence::Relaxed(_)
            | ProofEvidence::Lazy
            | ProofEvidence::Uncertified => None,
        }
    }

    /// Returns `true` iff every premise in this proof references only original problem axioms
    /// (zero references to earlier pool/local cutting planes).
    #[must_use]
    pub fn is_rank_one(&self) -> bool {
        self.evidence.is_rank_one()
    }

    /// Narrows the scope to its intersection with `guard`, or returns `None` when they are disjoint.
    #[must_use]
    pub fn narrow_validity(
        mut self,
        guard: validity::ValidityGuard,
        lineage: Option<&node::Lineage>,
    ) -> Option<Self> {
        self.guard = self.guard.join(guard, lineage)?;

        Some(self)
    }
}

/// Explicit VIPR-ready derivation step blueprint carried on every emitted cutting plane.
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
    /// Uncertified cut emitted outside VIPR mode without explicit derivation premises.
    Uncertified,
}

/// Complete self-contained VIPR-ready derivation metadata attached directly to each cut.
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
    pub(super) fn from_cut(terms: Vec<(column::Id, i64)>, upper: i64, proof: &CutProof) -> Self {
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
            ProofEvidence::Lazy | ProofEvidence::Uncertified => ViprDerivationKind::Uncertified,
        };

        Self {
            terms,
            upper,
            is_rank_one,
            kind,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::space::{node, validity};

    use crate::kernel::cut_proof;

    #[test]
    fn lazy_evidence_is_neither_rank_one_nor_a_derivation() {
        let proof = cut_proof::CutProof::lazy(validity::ValidityGuard::global());

        assert!(!proof.is_rank_one());
        assert_eq!(proof.as_combined(), None);
        assert_eq!(proof.as_split(), None);
        let meta = cut_proof::ViprCutMetadata::from_cut(Vec::new(), 0, &proof);
        assert_eq!(meta.kind, cut_proof::ViprDerivationKind::Uncertified);
    }

    #[test]
    fn narrowing_a_proof_never_widens_it() {
        let node_id = node::NodeId::new(0, 3);
        let global = validity::ValidityGuard::global();
        let local = global
            .mark_sym_tainted()
            .mark_node_local(node_id, None)
            .unwrap();
        let narrowed = cut_proof::CutProof::uncertified(global)
            .narrow_validity(local, None)
            .unwrap();

        assert_eq!(narrowed.guard(), local);
        let kept = narrowed.narrow_validity(global, None).unwrap();
        assert_eq!(kept.guard(), local);
        let sibling = global
            .mark_node_local(node::NodeId::new(0, 4), None)
            .unwrap();
        assert_eq!(kept.narrow_validity(sibling, None), None);
    }
}
