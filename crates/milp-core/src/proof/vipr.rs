//! Exact VIPR proof DAG types and arithmetic/assumption-discharge verifier.
//!
//! # References
//!
//! - Kevin Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.

mod axiom;
mod verify;

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use milp_exact::number;

use crate::index;
use crate::problem::{self, column, constraint, objective, value};
use crate::space::validity;

/// Monotone topological identifier for a node in a [`ProofDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofStepId(u32);

impl ProofStepId {
    /// Creates a proof step identifier from a zero-based slot index.
    pub const fn new(slot: u32) -> ProofStepId {
        ProofStepId(slot)
    }

    /// Returns the raw zero-based slot index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize`.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl index::Key for ProofStepId {
    fn slot(self) -> usize {
        ProofStepId::slot(self)
    }

    fn from_slot(slot: u32) -> Self {
        ProofStepId::new(slot)
    }
}

/// Inequality sense of a derived or axiom [`ProofConstraint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProofSense {
    /// Greater than or equal (`>= rhs`).
    GreaterEqual,
    /// Exact equality (`== rhs`).
    Equal,
    /// Less than or equal (`<= rhs`).
    LessEqual,
}

/// Canonical sparse exact-rational linear constraint derived at a proof step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofConstraint {
    terms: Vec<(column::Id, number::Rational)>,
    sense: ProofSense,
    rhs: number::Rational,
}

impl ProofConstraint {
    /// Constructs a canonicalized [`ProofConstraint`], merging duplicate columns and dropping zeros.
    pub fn new(
        terms: Vec<(column::Id, number::Rational)>,
        sense: ProofSense,
        rhs: number::Rational,
    ) -> ProofConstraint {
        let mut combined: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
        for (col, coeff) in terms {
            if !coeff.is_zero() {
                let entry = combined.entry(col).or_insert_with(number::Rational::zero);
                *entry += coeff;
            }
        }
        combined.retain(|_, coeff| !coeff.is_zero());

        ProofConstraint {
            terms: combined.into_iter().collect(),
            sense,
            rhs,
        }
    }

    /// Returns canonical `(column::Id, rational)` terms sorted strictly ascending by column id.
    pub fn terms(&self) -> &[(column::Id, number::Rational)] {
        &self.terms
    }

    /// Returns the inequality or equality sense.
    pub const fn sense(&self) -> ProofSense {
        self.sense
    }

    /// Returns the right-hand-side scalar.
    pub fn rhs(&self) -> &number::Rational {
        &self.rhs
    }

    /// Returns `true` when this constraint represents a syntactic contradiction `0 >= c` (`c > 0`),
    /// `0 <= c` (`c < 0`), or `0 == c` (`c != 0`).
    pub fn is_contradiction(&self) -> bool {
        if !self.terms.is_empty() {
            return false;
        }
        match self.sense {
            ProofSense::GreaterEqual => self.rhs.is_positive(),
            ProofSense::LessEqual => self.rhs.is_negative(),
            ProofSense::Equal => !self.rhs.is_zero(),
        }
    }
}

/// Origin or inference rule justifying a [`ProofStep`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofStepKind {
    /// Original problem constraint, variable bound, cardinality row, or fixed-active indicator.
    Axiom(AxiomSource),
    /// Undischarged branching assumption or active-level cutoff assumption.
    Assumption(AssumptionKind),
    /// Conic linear combination of earlier proof steps, optionally Chvatal-Gomory rounded.
    Derived(Derivation),
    /// Disjunction elimination resolving two opposite integer/binary assumptions.
    Unsplit(UnsplitRule),
}

/// Problem source backing a [`ProofStepKind::Axiom`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AxiomSource {
    /// Problem linear, cardinality, or fixed-active indicator constraint.
    Constraint(constraint::Id),
    /// Problem column lower bound `x_j >= lo`.
    ColumnLower(column::Id),
    /// Problem column upper bound `x_j <= hi`.
    ColumnUpper(column::Id),
    /// Held upper cap on a strictly earlier lexicographic level (`obj <= limit`).
    HeldConstraint(constraint::Id),
}

/// Classification of an open branching or cutoff assumption.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssumptionKind {
    /// Branching split assumption introduced during tree search (must be discharged via unsplit).
    Branch,
    /// Cutoff upper bound tied to `level` (constrains validity reach to `Reach::Level(level)`).
    Cutoff(objective::LevelId),
}

/// Linear conic combination rule with optional Chvatal-Gomory integrality rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    multipliers: Vec<(ProofStepId, number::Rational)>,
    round: bool,
}

impl Derivation {
    /// Creates a linear combination rule with optional Chvatal-Gomory rounding.
    pub fn new(multipliers: Vec<(ProofStepId, number::Rational)>, round: bool) -> Derivation {
        Derivation { multipliers, round }
    }

    /// Returns the `(parent, multiplier)` entries in canonical combination order.
    pub fn multipliers(&self) -> &[(ProofStepId, number::Rational)] {
        &self.multipliers
    }

    /// Returns whether integer rounding (ceil/floor) is applied after exact combination.
    pub const fn round(&self) -> bool {
        self.round
    }
}

/// Complementary disjunction elimination rule (`Unsplit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnsplitRule {
    /// Derived consequence under the left branch.
    pub left: ProofStepId,
    /// Left branching assumption discharged (`a^T x <= b`).
    pub left_assumption: ProofStepId,
    /// Derived consequence under the right branch.
    pub right: ProofStepId,
    /// Right branching assumption discharged (`a^T x >= b + 1`).
    pub right_assumption: ProofStepId,
}

/// One node in a VIPR proof DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofStep {
    id: ProofStepId,
    constraint: ProofConstraint,
    kind: ProofStepKind,
}

impl ProofStep {
    /// Creates a proof step with topological `id`, derived `constraint`, and `kind`.
    pub fn new(id: ProofStepId, constraint: ProofConstraint, kind: ProofStepKind) -> ProofStep {
        ProofStep {
            id,
            constraint,
            kind,
        }
    }

    /// Returns this step's identifier.
    pub const fn id(&self) -> ProofStepId {
        self.id
    }

    /// Returns the statement proved at this step.
    pub fn constraint(&self) -> &ProofConstraint {
        &self.constraint
    }

    /// Returns the justification rule for this step.
    pub fn kind(&self) -> &ProofStepKind {
        &self.kind
    }
}

/// Whether any cutoff assumption was consumed in proving a root claim.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutoffUsage {
    /// Proof depends only on global axioms and discharged splits (holds across all levels).
    Global,
    /// Proof consumes a cutoff assumption at `level` (valid only while optimizing `level`).
    AtLevel(objective::LevelId),
}

impl CutoffUsage {
    /// Converts cutoff dependency into a [`validity::Validity`] witness.
    pub fn into_validity(self, level_view: Option<objective::View>) -> Option<validity::Validity> {
        match self {
            CutoffUsage::Global => Some(validity::Validity::new(validity::Reach::AllLevels)),
            CutoffUsage::AtLevel(id) => level_view
                .filter(|view| view.id() == id)
                .map(|view| view.at_cutoff()),
        }
    }
}

/// Claim proved at the root of a [`ProofDag`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofClaim {
    /// Exact optimality proved at `level` with exact `objective` value.
    Optimality {
        /// Lexicographic level proved optimal.
        level: objective::LevelId,
        /// Exact optimal level value.
        objective: value::Value,
        /// Root step proving `objective(level) >= self.objective`.
        proof_step: ProofStepId,
        /// Scope over which this claim holds.
        validity: validity::Validity,
    },
    /// Dual lower bound proved at `level`.
    DualBound {
        /// Bounded lexicographic level.
        level: objective::LevelId,
        /// Claimed exact rational lower bound.
        bound: number::Rational,
        /// Root step proving `objective(level) >= bound`.
        proof_step: ProofStepId,
        /// Scope over which this claim holds.
        validity: validity::Validity,
    },
    /// Complete infeasibility proved via a root contradiction step.
    Infeasible {
        /// Root step deriving `0 >= 1` (or equivalent linear contradiction).
        proof_step: ProofStepId,
        /// Scope over which infeasibility holds.
        validity: validity::Validity,
    },
}

impl ProofClaim {
    /// Returns the root [`ProofStepId`] proving this claim.
    pub const fn proof_step(&self) -> ProofStepId {
        match self {
            ProofClaim::Optimality { proof_step, .. }
            | ProofClaim::DualBound { proof_step, .. }
            | ProofClaim::Infeasible { proof_step, .. } => *proof_step,
        }
    }

    /// Returns the [`validity::Validity`] declared by this claim.
    pub const fn validity(&self) -> validity::Validity {
        match self {
            ProofClaim::Optimality { validity, .. }
            | ProofClaim::DualBound { validity, .. }
            | ProofClaim::Infeasible { validity, .. } => *validity,
        }
    }
}

/// Verified or candidate acyclic VIPR proof DAG.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProofDag {
    steps: Vec<ProofStep>,
}

impl ProofDag {
    /// Creates a proof DAG from steps in declared topological order (`steps[i].id().slot() == i`).
    pub fn new(steps: Vec<ProofStep>) -> ProofDag {
        ProofDag { steps }
    }

    /// Returns the steps in the DAG.
    pub fn steps(&self) -> &[ProofStep] {
        &self.steps
    }

    /// Verifies every step in topological order against `problem`, checks that no undischarged
    /// branching or unbound cutoff assumptions reach `claim.proof_step()`, and checks that the
    /// root step entails `claim`.
    pub fn verify(&self, problem: &problem::Problem, claim: &ProofClaim) -> Result<(), ViprError> {
        self.verify_with_cutoff(problem, claim, None)
    }

    /// Verifies a proof DAG against `problem` and `claim`, optionally binding any
    /// [`AssumptionKind::Cutoff`] assumptions to `(level, cutoff_value)` in original level space
    /// (including level offset).
    pub fn verify_with_cutoff(
        &self,
        problem: &problem::Problem,
        claim: &ProofClaim,
        cutoff: Option<(objective::LevelId, &number::Rational)>,
    ) -> Result<(), ViprError> {
        let mut open_assumptions: Vec<BTreeSet<ProofStepId>> = Vec::with_capacity(self.steps.len());

        for (expected_slot, step) in self.steps.iter().enumerate() {
            if step.id().slot() != expected_slot {
                return Err(ViprError::NonSequentialStep {
                    expected_slot,
                    actual_id: step.id(),
                });
            }

            let assumptions = match step.kind() {
                ProofStepKind::Axiom(source) => {
                    axiom::verify_axiom(problem, *source, step.constraint(), step.id())?;
                    BTreeSet::new()
                }
                ProofStepKind::Assumption(AssumptionKind::Branch) => {
                    let mut set = BTreeSet::new();
                    set.insert(step.id());
                    set
                }
                ProofStepKind::Assumption(AssumptionKind::Cutoff(lvl_id)) => {
                    if !validity::Reach::Level(*lvl_id).covers(claim.validity().reach()) {
                        return Err(ViprError::CutoffValidityMismatch {
                            step: step.id(),
                            level: *lvl_id,
                        });
                    }
                    let Some((expected_lvl, expected_cutoff)) = cutoff else {
                        return Err(ViprError::InvalidCutoff {
                            step: step.id(),
                            level: *lvl_id,
                        });
                    };
                    if expected_lvl != *lvl_id {
                        return Err(ViprError::InvalidCutoff {
                            step: step.id(),
                            level: *lvl_id,
                        });
                    }
                    verify::verify_cutoff_assumption(
                        problem,
                        *lvl_id,
                        step.constraint(),
                        expected_cutoff,
                        step.id(),
                    )?;
                    let mut set = BTreeSet::new();
                    set.insert(step.id());
                    set
                }
                ProofStepKind::Derived(deriv) => verify::verify_derivation(
                    problem,
                    self.steps.as_slice(),
                    &open_assumptions,
                    step,
                    deriv,
                )?,
                ProofStepKind::Unsplit(unsplit) => verify::verify_unsplit(
                    problem,
                    self.steps.as_slice(),
                    &open_assumptions,
                    step,
                    unsplit,
                )?,
            };
            open_assumptions.push(assumptions);
        }

        let root_id = claim.proof_step();
        let Some(root_step) = self.steps.get(root_id.slot()) else {
            return Err(ViprError::UnknownStep(root_id));
        };
        let Some(root_assumptions) = open_assumptions.get(root_id.slot()) else {
            return Err(ViprError::UnknownStep(root_id));
        };

        for &open_id in root_assumptions {
            let Some(open_step) = self.steps.get(open_id.slot()) else {
                return Err(ViprError::UnknownStep(open_id));
            };
            match open_step.kind() {
                ProofStepKind::Assumption(AssumptionKind::Cutoff(lvl_id)) => {
                    let Some((expected_lvl, expected_cutoff)) = cutoff else {
                        return Err(ViprError::InvalidCutoff {
                            step: open_id,
                            level: *lvl_id,
                        });
                    };
                    if expected_lvl != *lvl_id {
                        return Err(ViprError::InvalidCutoff {
                            step: open_id,
                            level: *lvl_id,
                        });
                    }
                    verify::check_claim_under_cutoff(claim, expected_lvl, expected_cutoff)?;
                }
                _ => {
                    return Err(ViprError::UndischargedAssumption {
                        root: root_id,
                        assumption: open_id,
                    });
                }
            }
        }

        verify::verify_claim_entailment(problem, root_step.constraint(), claim)
    }
}

/// Errors reported by [`ProofDag::verify`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ViprError {
    /// Step identifiers must match sequential zero-based slots (`step.id().slot() == index`).
    #[error("proof step slot mismatch: expected {expected_slot}, got {actual_id:?}")]
    NonSequentialStep {
        /// Expected slot index.
        expected_slot: usize,
        /// Actual step id.
        actual_id: ProofStepId,
    },
    /// Referenced parent or root step id does not exist or violates topological order.
    #[error("unknown or non-topological proof step {0:?}")]
    UnknownStep(ProofStepId),
    /// Axiom statement did not match the referenced problem constraint or column bound.
    #[error("axiom step {step:?} does not match problem specification")]
    InvalidAxiom {
        /// Step whose axiom statement failed verification.
        step: ProofStepId,
    },
    /// Multiplier sign was incompatible with parent inequality sense.
    #[error("incompatible multiplier sign at step {step:?} for parent {parent:?}")]
    InvalidMultiplierSign {
        /// Derived step identifier.
        step: ProofStepId,
        /// Parent step identifier.
        parent: ProofStepId,
    },
    /// Combined linear statement did not equal step constraint.
    #[error("derived step {step:?} arithmetic mismatch")]
    DerivationMismatch {
        /// Derived step identifier.
        step: ProofStepId,
    },
    /// Rounded derivation attempted to round a constraint with fractional variable coefficients.
    #[error("rounding at step {step:?} requires integer coefficients on integral columns")]
    NonIntegralRounding {
        /// Derived step identifier.
        step: ProofStepId,
    },
    /// Unsplit branches did not use valid complementary integer split assumptions.
    #[error("invalid complementary unsplit at step {step:?}")]
    InvalidSplit {
        /// Unsplit step identifier.
        step: ProofStepId,
    },
    /// Branch assumption reached the root claim without being discharged via [`ProofStepKind::Unsplit`].
    #[error("branching assumption {assumption:?} undischarged at root step {root:?}")]
    UndischargedAssumption {
        /// Claim root step.
        root: ProofStepId,
        /// Remaining open assumption step.
        assumption: ProofStepId,
    },
    /// Cutoff assumption level disagreed with claim validity reach.
    #[error("cutoff assumption at step {step:?} level {level:?} exceeds claim validity")]
    CutoffValidityMismatch {
        /// Cutoff assumption step.
        step: ProofStepId,
        /// Referenced level identifier.
        level: objective::LevelId,
    },
    /// Cutoff assumption was unbound, mismatched the level objective, or strengthened the claimed cutoff.
    #[error("cutoff assumption at step {step:?} for level {level:?} is invalid or unbound")]
    InvalidCutoff {
        /// Cutoff assumption step.
        step: ProofStepId,
        /// Referenced level identifier.
        level: objective::LevelId,
    },
    /// Root step constraint did not entail the asserted [`ProofClaim`].
    #[error("root step constraint does not entail proof claim")]
    ClaimNotEntailed,
}
