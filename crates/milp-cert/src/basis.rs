//! Immutable problem-level VIPR axioms, step identifiers, active bound tables, and proof sinks.

use std::collections::BTreeMap;

use num_traits::{One as _, Signed as _};

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_model::lp_bridge::basis as lp_basis;

use crate::{self as cert, dag};

/// Arena-allocated identifier of an immutable proof step inside [`dag::ProofDag`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProofStepId(u32);

impl ProofStepId {
    /// Creates a [`ProofStepId`] from its raw zero-based arena slot.
    #[must_use]
    pub const fn new(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the raw zero-based slot index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Linear constraint inequality or equality sense for a VIPR step.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViprSense {
    /// Greater-than-or-equal (`G`).
    AtLeast,
    /// Less-than-or-equal (`L`).
    AtMost,
    /// Equality (`E`).
    Equal,
}

impl ViprSense {
    /// Converts into [`format_vipr::writer::Sense`].
    #[must_use]
    pub const fn to_writer(self) -> format_vipr::writer::Sense {
        match self {
            Self::AtLeast => format_vipr::writer::Sense::AtLeast,
            Self::AtMost => format_vipr::writer::Sense::AtMost,
            Self::Equal => format_vipr::writer::Sense::Equal,
        }
    }
}

/// Linear constraint specification attached to a proof step.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViprConstraintSpec {
    /// Inequality or equality relation sense.
    pub sense: ViprSense,
    /// Exact rational right-hand side.
    pub rhs: num_rational::BigRational,
    /// Explicit `(column, coeff)` terms, or `None` to use the VIPR `OBJ` shorthand.
    pub terms: Option<Vec<(column::Id, num_rational::BigRational)>>,
}

impl ViprConstraintSpec {
    /// Creates a new constraint specification.
    #[must_use]
    pub const fn new(
        sense: ViprSense,
        rhs: num_rational::BigRational,
        terms: Option<Vec<(column::Id, num_rational::BigRational)>>,
    ) -> Self {
        Self { sense, rhs, terms }
    }

    /// Creates an absurdity constraint `0 >= 1`.
    #[must_use]
    pub fn absurd() -> Self {
        Self {
            sense: ViprSense::AtLeast,
            rhs: num_rational::BigRational::one(),
            terms: Some(Vec::new()),
        }
    }

    /// Creates an objective lower-bound constraint `c^T x >= bound` using `OBJ` shorthand.
    #[must_use]
    pub const fn objective_at_least(bound: num_rational::BigRational) -> Self {
        Self {
            sense: ViprSense::AtLeast,
            rhs: bound,
            terms: None,
        }
    }
}

/// Justification kind for one immutable step in [`dag::ProofDag`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofNodeKind {
    /// Initial constraint stated in the `CON` section at fixed `line_index`.
    Axiom {
        /// Zero-based line index in the VIPR file.
        line_index: u64,
    },
    /// Local assumption introduced by branching, cutoff, or split-arm premise (`asm`).
    Assumption {
        /// Assumed linear inequality.
        constraint: ViprConstraintSpec,
    },
    /// Non-negative linear combination (`lin`) of earlier proof steps.
    Linear {
        /// Derived linear inequality.
        constraint: ViprConstraintSpec,
        /// `(premise_step, multiplier)` pairs.
        terms: Vec<(ProofStepId, num_rational::BigRational)>,
    },
    /// Chvátal-Gomory rounded linear combination (`rnd`) of earlier proof steps.
    Rounded {
        /// Rounded integer-coefficient inequality.
        constraint: ViprConstraintSpec,
        /// `(premise_step, multiplier)` pairs.
        terms: Vec<(ProofStepId, num_rational::BigRational)>,
    },
    /// Complementary disjunction discharge (`uns`) uniting two branch proofs.
    Unsplit {
        /// Weakest implied inequality valid across both branches.
        constraint: ViprConstraintSpec,
        /// Proof line derived under `first_asm`.
        first_derived: ProofStepId,
        /// First branch assumption step.
        first_asm: ProofStepId,
        /// Proof line derived under `second_asm`.
        second_derived: ProofStepId,
        /// Second branch assumption step.
        second_asm: ProofStepId,
    },
}

/// One node in [`dag::ProofDag`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofNode {
    /// Unique identifier of this step.
    pub id: ProofStepId,
    /// Justification and constraint specification.
    pub kind: ProofNodeKind,
}

impl ProofNode {
    /// Creates a [`ProofNode`].
    #[must_use]
    pub const fn new(id: ProofStepId, kind: ProofNodeKind) -> Self {
        Self { id, kind }
    }
}

/// Terminal proof outcome represented by a [`ProofStepId`] in [`dag::ProofDag`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProvedClaim {
    /// Proved an assumption-free absurdity `0 >= margin` (`margin > 0`).
    Absurd(ProofStepId),
    /// Proved an objective lower bound `c^T x >= bound` (excluding constant offset).
    Bound {
        /// Proof step deriving the objective bound.
        step: ProofStepId,
        /// Exact rational objective lower bound (without constant offset).
        bound: num_rational::BigRational,
    },
}

impl ProvedClaim {
    /// Returns the underlying [`ProofStepId`].
    #[must_use]
    pub const fn step(&self) -> ProofStepId {
        match self {
            Self::Absurd(step) | Self::Bound { step, .. } => *step,
        }
    }
}

/// Active column-bound premise resolved to a concrete [`ProofStepId`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveBound {
    /// Proof step stating the bound.
    pub step: ProofStepId,
    /// Exact rational value of the bound.
    pub value: num_rational::BigRational,
}

impl ActiveBound {
    /// Creates an [`ActiveBound`].
    #[must_use]
    pub const fn new(step: ProofStepId, value: num_rational::BigRational) -> Self {
        Self { step, value }
    }
}

/// Per-column active lower and upper bound steps at a search tree node.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeActiveBounds {
    /// Tightest lower bound `x_j >= L_j` per column, if finite.
    pub lower: Vec<Option<ActiveBound>>,
    /// Tightest upper bound `x_j <= U_j` per column, if finite.
    pub upper: Vec<Option<ActiveBound>>,
}

impl NodeActiveBounds {
    /// Creates initial active bounds from [`dag::ProofDag`] problem axioms.
    #[must_use]
    pub fn from_dag(dag: &dag::ProofDag) -> Self {
        Self::from_basis(dag.basis())
    }

    /// Creates initial active bounds from an immutable [`ProblemBasis`].
    #[must_use]
    pub fn from_basis(basis: &ProblemBasis) -> Self {
        Self {
            lower: basis.axioms.col_lower.clone(),
            upper: basis.axioms.col_upper.clone(),
        }
    }

    /// Tightens column `col` on `side` with assumption step `step` at integer `value`.
    pub fn tighten(&mut self, col: column::Id, side: domain::Side, step: ProofStepId, value: i64) {
        let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(value));
        match side {
            domain::Side::Lower => {
                if let Some(slot) = self.lower.get_mut(col.slot()) {
                    let tighter = slot.as_ref().is_none_or(|cur| rat > cur.value);
                    if tighter {
                        *slot = Some(ActiveBound::new(step, rat));
                    }
                }
            }
            domain::Side::Upper => {
                if let Some(slot) = self.upper.get_mut(col.slot()) {
                    let tighter = slot.as_ref().is_none_or(|cur| rat < cur.value);
                    if tighter {
                        *slot = Some(ActiveBound::new(step, rat));
                    }
                }
            }
        }
    }
}

/// Target proof sink accepting assumptions, linear (`lin`), rounded (`rnd`), and `uns` derivations.
pub trait ProofSink {
    /// Step handle type returned and referenced by this sink.
    type Ref: Clone;

    /// Lifts an already-committed global [`ProofStepId`] into `Self::Ref`.
    fn global_ref(id: ProofStepId) -> Self::Ref;

    /// Introduces a scoped assumption (`asm`) step inside `self`.
    fn push_assumption(
        &mut self,
        constraint: ViprConstraintSpec,
    ) -> Result<Self::Ref, cert::ViprError>;

    /// Appends a non-negative linear combination (`lin`) step.
    fn push_linear(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError>;

    /// Appends a Chvátal-Gomory rounded linear combination (`rnd`) step.
    fn push_rounded(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError>;

    /// Appends an unsplit disjunction elimination (`uns`) step uniting two branch consequences.
    fn push_unsplit(
        &mut self,
        constraint: ViprConstraintSpec,
        first_derived: Self::Ref,
        first_asm: Self::Ref,
        second_derived: Self::Ref,
        second_asm: Self::Ref,
    ) -> Result<Self::Ref, cert::ViprError>;
}

/// Read-only view of active lower and upper column bounds.
pub trait BoundTable<R: Clone> {
    /// Number of columns tracked in this bound table.
    fn col_count(&self) -> usize;

    /// Returns the tightest lower bound `(step, value)` for `col`, if finite.
    fn lower_bound(&self, col: column::Id) -> Option<(R, &num_rational::BigRational)>;

    /// Returns the tightest upper bound `(step, value)` for `col`, if finite.
    fn upper_bound(&self, col: column::Id) -> Option<(R, &num_rational::BigRational)>;
}

impl BoundTable<ProofStepId> for NodeActiveBounds {
    fn col_count(&self) -> usize {
        self.lower.len().min(self.upper.len())
    }

    fn lower_bound(&self, col: column::Id) -> Option<(ProofStepId, &num_rational::BigRational)> {
        self.lower
            .get(col.slot())
            .and_then(|o| o.as_ref())
            .map(|b| (b.step, &b.value))
    }

    fn upper_bound(&self, col: column::Id) -> Option<(ProofStepId, &num_rational::BigRational)> {
        self.upper
            .get(col.slot())
            .and_then(|o| o.as_ref())
            .map(|b| (b.step, &b.value))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ProblemHeader {
    pub vipr_problem: format_vipr::writer::Problem,
    pub initial_con_count: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct ProblemAxioms {
    pub col_lower: Vec<Option<ActiveBound>>,
    pub col_upper: Vec<Option<ActiveBound>>,
    pub row_lower: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
    pub row_upper: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
    pub row_eq: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
    pub axiom_lines: BTreeMap<ProofStepId, u64>,
}

impl ProblemAxioms {
    pub(crate) fn new(
        col_lower: Vec<Option<ActiveBound>>,
        col_upper: Vec<Option<ActiveBound>>,
        row_lower: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
        row_upper: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
        row_eq: Vec<Option<(ProofStepId, num_rational::BigRational)>>,
        nodes: &[ProofNode],
    ) -> Self {
        Self {
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            row_eq,
            axiom_lines: ProblemBasis::axiom_lines_from_nodes(nodes),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ObjectiveBasis {
    pub terms: Vec<(column::Id, num_rational::BigRational)>,
    pub offset: num_rational::BigRational,
    pub grid: Option<i128>,
}

/// Immutable problem-level axioms, objective definition, and grid metadata shared across epoch
/// snapshots (`Arc<ProblemBasis>`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProblemBasis {
    pub(crate) header: ProblemHeader,
    pub(crate) axioms: ProblemAxioms,
    pub(crate) objective: ObjectiveBasis,
}

impl ProblemBasis {
    pub(crate) fn from_parts(
        vipr_problem: format_vipr::writer::Problem,
        initial_con_count: u64,
        axioms: ProblemAxioms,
        terms: Vec<(column::Id, num_rational::BigRational)>,
        offset: i128,
        grid: Option<i128>,
    ) -> Self {
        Self {
            header: ProblemHeader {
                vipr_problem,
                initial_con_count,
            },
            axioms,
            objective: ObjectiveBasis {
                terms,
                offset: num_rational::BigRational::from_integer(num_bigint::BigInt::from(offset)),
                grid,
            },
        }
    }

    /// Returns the VIPR problem header.
    #[must_use]
    pub const fn vipr_problem(&self) -> &format_vipr::writer::Problem {
        &self.header.vipr_problem
    }

    /// Returns the number of initial `CON` constraints.
    #[must_use]
    pub const fn initial_con_count(&self) -> u64 {
        self.header.initial_con_count
    }

    /// Returns the constant objective offset of the certified level.
    #[must_use]
    pub const fn objective_offset(&self) -> &num_rational::BigRational {
        &self.objective.offset
    }

    /// Returns the verified integer grid step if the objective lies strictly on an integer grid.
    #[must_use]
    pub const fn objective_grid(&self) -> Option<i128> {
        self.objective.grid
    }

    /// Returns the objective `(column, coeff)` terms in raw model coordinates.
    #[must_use]
    pub fn objective_terms(&self) -> &[(column::Id, num_rational::BigRational)] {
        &self.objective.terms
    }

    /// Builds the `ProofStepId -> CON line_index` lookup table from [`ProofNodeKind::Axiom`] nodes.
    pub(crate) fn axiom_lines_from_nodes(nodes: &[ProofNode]) -> BTreeMap<ProofStepId, u64> {
        let mut map = BTreeMap::new();
        for node in nodes {
            if let ProofNodeKind::Axiom { line_index } = node.kind {
                map.insert(node.id, line_index);
            }
        }
        map
    }

    /// Returns the terms of the axiom `step`, resolved via its recorded [`ProofNodeKind::Axiom`]
    /// `line_index` rather than assuming `step.index() == line_index`.
    ///
    /// Fails when the axiom uses the `OBJ` shorthand instead of explicit terms.
    pub(crate) fn axiom_terms(
        &self,
        step: ProofStepId,
    ) -> Result<Vec<(column::Id, &num_rational::BigRational)>, cert::ViprError> {
        let line_idx = self
            .axioms
            .axiom_lines
            .get(&step)
            .copied()
            .ok_or(cert::ViprError::UnknownReference)?;
        let idx = usize::try_from(line_idx).map_err(|_| cert::ViprError::CapacityOverflow)?;
        self.header
            .vipr_problem
            .constraints()
            .get(idx)
            .and_then(format_vipr::writer::Constraint::terms)
            .ok_or(cert::ViprError::UnknownReference)?
            .iter()
            .map(|(slot, coeff)| {
                let slot = u32::try_from(*slot).map_err(|_| cert::ViprError::CapacityOverflow)?;
                Ok((column::Id::new(slot), coeff))
            })
            .collect()
    }

    /// Selects the axiom `(step, rhs)` matching `mult`'s sign for constraint slot `c_slot`.
    pub fn pick_row_axiom(
        &self,
        c_slot: usize,
        mult: &num_rational::BigRational,
    ) -> Result<(ProofStepId, &num_rational::BigRational), cert::ViprError> {
        if mult.is_positive() {
            if let Some(Some((step, rhs))) = self.axioms.row_lower.get(c_slot) {
                return Ok((*step, rhs));
            }
            if let Some(Some((step, rhs))) = self.axioms.row_eq.get(c_slot) {
                return Ok((*step, rhs));
            }
        } else {
            if let Some(Some((step, rhs))) = self.axioms.row_upper.get(c_slot) {
                return Ok((*step, rhs));
            }
            if let Some(Some((step, rhs))) = self.axioms.row_eq.get(c_slot) {
                return Ok((*step, rhs));
            }
        }

        Err(cert::ViprError::UnknownReference)
    }

    /// Selects the axiom `(step, rhs)` matching explicit inequality `side` on constraint slot
    /// `c_slot` (used by exact cut proof reconstruction where multipliers are always positive).
    pub fn pick_row_axiom_for_side(
        &self,
        c_slot: usize,
        side: domain::Side,
    ) -> Result<(ProofStepId, &num_rational::BigRational), cert::ViprError> {
        match side {
            domain::Side::Lower => self
                .axioms
                .row_lower
                .get(c_slot)
                .and_then(|o| o.as_ref())
                .or_else(|| self.axioms.row_eq.get(c_slot).and_then(|o| o.as_ref()))
                .map(|(s, r)| (*s, r))
                .ok_or(cert::ViprError::UnknownReference),
            domain::Side::Upper => self
                .axioms
                .row_upper
                .get(c_slot)
                .and_then(|o| o.as_ref())
                .or_else(|| self.axioms.row_eq.get(c_slot).and_then(|o| o.as_ref()))
                .map(|(s, r)| (*s, r))
                .ok_or(cert::ViprError::UnknownReference),
        }
    }
}

/// Recorded gridded integer-objective cutoff assumption waiting for terminal `uns` discharge.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutoffPremise {
    /// Raw assumption step `((1/g) c^T x <= k_rhs)`.
    pub below_asm: ProofStepId,
    /// Step stating `c^T x <= unscaled_rhs` (equal to `below_asm` when `g == 1`).
    pub cutoff_step: ProofStepId,
    /// Scaled right-hand side `k_rhs`.
    pub k_rhs: num_rational::BigRational,
    /// Unscaled right-hand side `k_rhs * g` (`incumbent - offset - g`).
    pub unscaled_rhs: num_rational::BigRational,
}

impl CutoffPremise {
    /// Creates a [`CutoffPremise`] record.
    #[must_use]
    pub const fn new(
        below_asm: ProofStepId,
        cutoff_step: ProofStepId,
        k_rhs: num_rational::BigRational,
        unscaled_rhs: num_rational::BigRational,
    ) -> Self {
        Self {
            below_asm,
            cutoff_step,
            k_rhs,
            unscaled_rhs,
        }
    }
}

/// Active simplex basis partition over original problem columns and constraints.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisPartition {
    /// Basis status per column slot (`0..problem.columns().len()`).
    pub col_statuses: Vec<lp_basis::BasisStatus>,
    /// Basis status per linear constraint in `problem.constraints().linear()` order.
    pub linear_row_statuses: Vec<(constraint::Id, lp_basis::BasisStatus)>,
}

impl BasisPartition {
    /// Creates a [`BasisPartition`] from column and constraint basis statuses.
    #[must_use]
    pub const fn new(
        col_statuses: Vec<lp_basis::BasisStatus>,
        linear_row_statuses: Vec<(constraint::Id, lp_basis::BasisStatus)>,
    ) -> Self {
        Self {
            col_statuses,
            linear_row_statuses,
        }
    }
}

/// Relaxation basis, dual-multiplier, or Farkas-ray hint supplied to leaf derivation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum LeafHint<'a> {
    /// Active simplex basis partition `(B, N)` over problem columns and constraints.
    Basis(&'a BasisPartition),
    /// Pre-extracted exact rational constraint dual multipliers.
    Duals(&'a [(constraint::Id, number::Rational)]),
    /// Pre-extracted exact rational Farkas multipliers.
    Farkas(&'a [(constraint::Id, number::Rational)]),
}

#[derive(Clone, Debug)]
pub(crate) struct CachedLpBasis {
    pub(crate) snapshot: lp_basis::BasisState,
    pub(crate) partition: BasisPartition,
    pub(crate) primals: Option<Vec<number::Rational>>,
}

pub(crate) fn primals_satisfy_bounds<R: Clone, B: BoundTable<R>>(
    primals: &[number::Rational],
    active: &B,
) -> bool {
    if primals.len() < active.col_count() {
        return false;
    }
    for (slot, val) in (0_u32..).zip(primals).take(active.col_count()) {
        let col = column::Id::new(slot);
        let val_big = val.to_big_rational();
        if let Some((_, lo)) = active.lower_bound(col)
            && &val_big < lo
        {
            return false;
        }
        if let Some((_, hi)) = active.upper_bound(col)
            && &val_big > hi
        {
            return false;
        }
    }

    true
}
