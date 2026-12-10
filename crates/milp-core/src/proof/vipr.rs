//! Exact VIPR proof DAG types and arithmetic/assumption-discharge verifier.
//!
//! # References
//!
//! - Kevin Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying integer programming
//!   results. In IPCO 2017, Springer LNCS 10328, pp. 148-160.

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
                *entry = entry.clone() + coeff;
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

    fn map_terms(&self) -> BTreeMap<column::Id, number::Rational> {
        self.terms.iter().cloned().collect()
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
            CutoffUsage::Global => Some(problem::Problem::default().validity()),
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
    /// branching assumptions reach `claim.proof_step()`, and checks that the root step entails
    /// `claim`.
    pub fn verify(&self, problem: &problem::Problem, claim: &ProofClaim) -> Result<(), ViprError> {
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
                    verify_axiom(problem, *source, step.constraint(), step.id())?;
                    BTreeSet::new()
                }
                ProofStepKind::Assumption(AssumptionKind::Branch) => {
                    let mut set = BTreeSet::new();
                    set.insert(step.id());
                    set
                }
                ProofStepKind::Assumption(AssumptionKind::Cutoff(lvl_id)) => {
                    if !claim.validity().reach().holds_at(*lvl_id) {
                        return Err(ViprError::CutoffValidityMismatch {
                            step: step.id(),
                            level: *lvl_id,
                        });
                    }
                    let mut set = BTreeSet::new();
                    set.insert(step.id());
                    set
                }
                ProofStepKind::Derived(deriv) => verify_derivation(
                    problem,
                    self.steps.as_slice(),
                    &open_assumptions,
                    step,
                    deriv,
                )?,
                ProofStepKind::Unsplit(unsplit) => verify_unsplit(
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
                ProofStepKind::Assumption(AssumptionKind::Cutoff(_)) => {}
                _ => {
                    return Err(ViprError::UndischargedAssumption {
                        root: root_id,
                        assumption: open_id,
                    });
                }
            }
        }

        verify_claim_entailment(problem, root_step.constraint(), claim)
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
    /// Root step constraint did not entail the asserted [`ProofClaim`].
    #[error("root step constraint does not entail proof claim")]
    ClaimNotEntailed,
}

fn verify_axiom(
    problem: &problem::Problem,
    source: AxiomSource,
    constraint: &ProofConstraint,
    step: ProofStepId,
) -> Result<(), ViprError> {
    let expected = match source {
        AxiomSource::Constraint(cid) | AxiomSource::HeldConstraint(cid) => {
            let Some(item) = problem.constraints().get(cid) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match item.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    matches_linear_domain(lin.terms(), lin.range(), constraint)
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    let terms: Vec<_> = card.columns().iter().map(|&c| (c, 1_i64)).collect();
                    matches_linear_domain(&terms, card.range(), constraint)
                }
                constraint::ConstraintKind::Indicator(ind) => {
                    let Some(lit) = problem.columns().get(ind.literal()) else {
                        return Err(ViprError::InvalidAxiom { step });
                    };
                    let target = ind.active_on().value();
                    let active_fixed = lit.lower() == column::Side::Finite(target)
                        && lit.upper() == column::Side::Finite(target);
                    active_fixed
                        && matches!(
                            ind.mode(),
                            constraint::IndicatorMode::If | constraint::IndicatorMode::Iff
                        )
                        && matches_linear_domain(ind.terms(), ind.range(), constraint)
                }
            }
        }
        AxiomSource::ColumnLower(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match col.lower() {
                column::Side::Finite(lo) => {
                    let expected = ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        ProofSense::GreaterEqual,
                        number::Rational::from(lo),
                    );
                    *constraint == expected
                }
                column::Side::Free => false,
            }
        }
        AxiomSource::ColumnUpper(col_id) => {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::InvalidAxiom { step });
            };
            match col.upper() {
                column::Side::Finite(hi) => {
                    let expected = ProofConstraint::new(
                        vec![(col_id, number::Rational::one())],
                        ProofSense::LessEqual,
                        number::Rational::from(hi),
                    );
                    *constraint == expected
                }
                column::Side::Free => false,
            }
        }
    };

    if expected {
        Ok(())
    } else {
        Err(ViprError::InvalidAxiom { step })
    }
}

fn matches_linear_domain(
    raw_terms: &[(column::Id, i64)],
    range: crate::domain::Range,
    candidate: &ProofConstraint,
) -> bool {
    let rat_terms: Vec<_> = raw_terms
        .iter()
        .map(|&(c, v)| (c, number::Rational::from(v)))
        .collect();
    let (lo, hi) = range.bounds();
    match (lo, hi, candidate.sense()) {
        (Some(l), _, ProofSense::GreaterEqual) => {
            *candidate
                == ProofConstraint::new(
                    rat_terms,
                    ProofSense::GreaterEqual,
                    number::Rational::from(l),
                )
        }
        (_, Some(u), ProofSense::LessEqual) => {
            *candidate
                == ProofConstraint::new(rat_terms, ProofSense::LessEqual, number::Rational::from(u))
        }
        (Some(l), Some(u), ProofSense::Equal) if l == u => {
            *candidate
                == ProofConstraint::new(rat_terms, ProofSense::Equal, number::Rational::from(l))
        }
        _ => false,
    }
}

fn verify_derivation(
    problem: &problem::Problem,
    steps: &[ProofStep],
    open_assumptions: &[BTreeSet<ProofStepId>],
    step: &ProofStep,
    deriv: &Derivation,
) -> Result<BTreeSet<ProofStepId>, ViprError> {
    if deriv.multipliers().is_empty() {
        return Err(ViprError::DerivationMismatch { step: step.id() });
    }

    let mut combined_terms: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
    let mut combined_rhs = number::Rational::zero();
    let mut active_sense: Option<ProofSense> = None;
    let mut assumptions = BTreeSet::new();

    for (parent_id, mult) in deriv.multipliers() {
        if *parent_id >= step.id() {
            return Err(ViprError::UnknownStep(*parent_id));
        }
        let Some(parent) = steps.get(parent_id.slot()) else {
            return Err(ViprError::UnknownStep(*parent_id));
        };
        let Some(parent_open) = open_assumptions.get(parent_id.slot()) else {
            return Err(ViprError::UnknownStep(*parent_id));
        };
        if mult.is_zero() {
            return Err(ViprError::InvalidMultiplierSign {
                step: step.id(),
                parent: *parent_id,
            });
        }

        let effective_sense = match parent.constraint().sense() {
            ProofSense::Equal => ProofSense::Equal,
            ProofSense::GreaterEqual if mult.is_positive() => ProofSense::GreaterEqual,
            ProofSense::GreaterEqual => ProofSense::LessEqual,
            ProofSense::LessEqual if mult.is_positive() => ProofSense::LessEqual,
            ProofSense::LessEqual => ProofSense::GreaterEqual,
        };
        active_sense = Some(match (active_sense, effective_sense) {
            (None, s) => s,
            (Some(ProofSense::Equal), s) | (Some(s), ProofSense::Equal) => s,
            (Some(a), b) if a == b => a,
            (Some(_), _) => {
                return Err(ViprError::InvalidMultiplierSign {
                    step: step.id(),
                    parent: *parent_id,
                });
            }
        });

        for (col, coeff) in parent.constraint().terms() {
            let entry = combined_terms
                .entry(*col)
                .or_insert_with(number::Rational::zero);
            *entry = entry.clone() + mult * coeff;
        }
        combined_rhs = combined_rhs + mult * parent.constraint().rhs();
        assumptions.extend(parent_open.iter().copied());
    }

    combined_terms.retain(|_, coeff| !coeff.is_zero());
    let final_sense = active_sense.unwrap_or(ProofSense::Equal);

    if deriv.round() {
        for (&col_id, coeff) in &combined_terms {
            let Some(col) = problem.columns().get(col_id) else {
                return Err(ViprError::NonIntegralRounding { step: step.id() });
            };
            if col.integrality() != column::Integrality::Integer || !coeff.is_integer() {
                return Err(ViprError::NonIntegralRounding { step: step.id() });
            }
        }
        combined_rhs = match final_sense {
            ProofSense::GreaterEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.ceil_bigint()),
            ),
            ProofSense::LessEqual => number::Rational::from_big(
                num_rational::BigRational::from_integer(combined_rhs.floor_bigint()),
            ),
            ProofSense::Equal => {
                if !combined_rhs.is_integer() {
                    return Err(ViprError::NonIntegralRounding { step: step.id() });
                }
                combined_rhs
            }
        };
    }

    let expected = ProofConstraint::new(
        combined_terms.into_iter().collect(),
        final_sense,
        combined_rhs,
    );
    if *step.constraint() != expected {
        return Err(ViprError::DerivationMismatch { step: step.id() });
    }

    Ok(assumptions)
}

fn verify_unsplit(
    problem: &problem::Problem,
    steps: &[ProofStep],
    open_assumptions: &[BTreeSet<ProofStepId>],
    step: &ProofStep,
    unsplit: &UnsplitRule,
) -> Result<BTreeSet<ProofStepId>, ViprError> {
    for dep in [
        unsplit.left,
        unsplit.left_assumption,
        unsplit.right,
        unsplit.right_assumption,
    ] {
        if dep >= step.id() || steps.get(dep.slot()).is_none() {
            return Err(ViprError::UnknownStep(dep));
        }
    }

    let Some(left_step) = steps.get(unsplit.left.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.left));
    };
    let Some(right_step) = steps.get(unsplit.right.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.right));
    };
    let Some(left_assump) = steps.get(unsplit.left_assumption.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.left_assumption));
    };
    let Some(right_assump) = steps.get(unsplit.right_assumption.slot()) else {
        return Err(ViprError::UnknownStep(unsplit.right_assumption));
    };

    if !matches!(left_assump.kind(), ProofStepKind::Assumption(_))
        || !matches!(right_assump.kind(), ProofStepKind::Assumption(_))
    {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    if !are_complementary_integer_splits(
        problem,
        left_assump.constraint(),
        right_assump.constraint(),
    ) {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    if left_step.constraint() != step.constraint() || right_step.constraint() != step.constraint() {
        return Err(ViprError::InvalidSplit { step: step.id() });
    }

    let mut remaining = BTreeSet::new();
    if let Some(left_open) = open_assumptions.get(unsplit.left.slot()) {
        for &id in left_open {
            if id != unsplit.left_assumption {
                remaining.insert(id);
            }
        }
    }
    if let Some(right_open) = open_assumptions.get(unsplit.right.slot()) {
        for &id in right_open {
            if id != unsplit.right_assumption {
                remaining.insert(id);
            }
        }
    }

    Ok(remaining)
}

fn are_complementary_integer_splits(
    problem: &problem::Problem,
    first: &ProofConstraint,
    second: &ProofConstraint,
) -> bool {
    if first.map_terms() != second.map_terms() || first.terms().is_empty() {
        return false;
    }
    for &(col_id, ref coeff) in first.terms() {
        let Some(col) = problem.columns().get(col_id) else {
            return false;
        };
        if col.integrality() != column::Integrality::Integer || !coeff.is_integer() {
            return false;
        }
    }
    let (le, ge) = match (first.sense(), second.sense()) {
        (ProofSense::LessEqual, ProofSense::GreaterEqual) => (first, second),
        (ProofSense::GreaterEqual, ProofSense::LessEqual) => (second, first),
        _ => return false,
    };

    le.rhs().is_integer()
        && ge.rhs().is_integer()
        && le.rhs().clone() + number::Rational::one() == *ge.rhs()
}

fn verify_claim_entailment(
    problem: &problem::Problem,
    root: &ProofConstraint,
    claim: &ProofClaim,
) -> Result<(), ViprError> {
    match claim {
        ProofClaim::Infeasible { .. } => {
            if root.is_contradiction() {
                Ok(())
            } else {
                Err(ViprError::ClaimNotEntailed)
            }
        }
        ProofClaim::DualBound { level, bound, .. } => {
            entails_level_lower_bound(problem, root, *level, bound)
        }
        ProofClaim::Optimality {
            level, objective, ..
        } => {
            let rat_obj =
                match number::Rational::new(objective.numerator(), objective.denominator()) {
                    Ok(rat) => rat,
                    Err(_) => return Err(ViprError::ClaimNotEntailed),
                };
            entails_level_lower_bound(problem, root, *level, &rat_obj)
        }
    }
}

fn entails_level_lower_bound(
    problem: &problem::Problem,
    root: &ProofConstraint,
    level: objective::LevelId,
    bound: &number::Rational,
) -> Result<(), ViprError> {
    if root.is_contradiction() {
        return Ok(());
    }
    let Some(lvl) = problem.objectives().level(level) else {
        return Err(ViprError::ClaimNotEntailed);
    };
    let Some(obj) = problem.objectives().objective(lvl.objective()) else {
        return Err(ViprError::ClaimNotEntailed);
    };
    if !matches!(root.sense(), ProofSense::GreaterEqual | ProofSense::Equal) {
        return Err(ViprError::ClaimNotEntailed);
    }

    let obj_terms: BTreeMap<column::Id, number::Rational> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .map(|&(id, c)| (id, number::Rational::from(c)))
        .collect();
    if root.map_terms() != obj_terms {
        return Err(ViprError::ClaimNotEntailed);
    }

    let min_linear = bound.clone() - number::Rational::from(lvl.offset());
    if *root.rhs() >= min_linear {
        Ok(())
    } else {
        Err(ViprError::ClaimNotEntailed)
    }
}
