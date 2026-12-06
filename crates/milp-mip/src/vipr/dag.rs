//! Immutable proof-step DAG and exact derivation primitives for VIPR 1.0 certification.
//!
//! Records problem axioms, branching assumptions, linear/rounded combinations, and disjunction
//! discharges using arena-allocated [`ProofStepId`] handles that remain completely independent of
//! `CutPool` aging or eviction. Shared [`ProofSink`] and [`BoundTable`] abstractions allow both
//! the global [`ProofDag`] and worker-local proof fragments to execute identical exact rational
//! Farkas, dual-bound, and Chvátal-Gomory derivations.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::domain;
use milp_core::model::{column, level, problem, row};
use milp_exact::number;
use milp_format::vipr as format_vipr;

use crate::search::node_store;
use crate::vipr;

/// Ownership scope of one step committed inside [`ProofDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepScope {
    /// Unconditionally valid across the entire search tree.
    Global,
    /// Valid under an active gridded objective cutoff assumption (never `Global`).
    Cutoff,
    /// Scoped to a specific search-tree node and its descendants.
    Node(node_store::NodeId),
}

/// Arena-allocated identifier of an immutable proof step inside [`ProofDag`].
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
    pub rhs: BigRational,
    /// Explicit `(col_index, coeff)` terms, or `None` to use the VIPR `OBJ` shorthand.
    pub terms: Option<Vec<(usize, BigRational)>>,
}

impl ViprConstraintSpec {
    /// Creates a new constraint specification.
    #[must_use]
    pub const fn new(
        sense: ViprSense,
        rhs: BigRational,
        terms: Option<Vec<(usize, BigRational)>>,
    ) -> Self {
        Self { sense, rhs, terms }
    }

    /// Creates an absurdity constraint `0 >= 1`.
    #[must_use]
    pub fn absurd() -> Self {
        Self {
            sense: ViprSense::AtLeast,
            rhs: BigRational::one(),
            terms: Some(Vec::new()),
        }
    }

    /// Creates an objective lower-bound constraint `c^T x >= bound` using `OBJ` shorthand.
    #[must_use]
    pub const fn objective_at_least(bound: BigRational) -> Self {
        Self {
            sense: ViprSense::AtLeast,
            rhs: bound,
            terms: None,
        }
    }
}

/// Justification kind for one immutable step in [`ProofDag`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofNodeKind {
    /// Initial constraint stated in the `CON` section at fixed `line_index`.
    Axiom {
        /// Zero-based line index in the VIPR file.
        line_index: u64,
    },
    /// Local assumption introduced by branching or cutoff premise (`asm`).
    Assumption {
        /// Assumed linear inequality.
        constraint: ViprConstraintSpec,
    },
    /// Non-negative linear combination (`lin`) of earlier proof steps.
    Linear {
        /// Derived linear inequality.
        constraint: ViprConstraintSpec,
        /// `(premise_step, multiplier)` pairs.
        terms: Vec<(ProofStepId, BigRational)>,
    },
    /// Chvátal-Gomory rounded linear combination (`rnd`) of earlier proof steps.
    Rounded {
        /// Rounded integer-coefficient inequality.
        constraint: ViprConstraintSpec,
        /// `(premise_step, multiplier)` pairs.
        terms: Vec<(ProofStepId, BigRational)>,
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

/// One node in [`ProofDag`].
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

/// Terminal proof outcome represented by a [`ProofStepId`] in [`ProofDag`].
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
        bound: BigRational,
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
    pub value: BigRational,
}

impl ActiveBound {
    /// Creates an [`ActiveBound`].
    #[must_use]
    pub const fn new(step: ProofStepId, value: BigRational) -> Self {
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
    /// Creates initial active bounds from [`ProofDag`] problem axioms.
    #[must_use]
    pub fn from_dag(dag: &ProofDag) -> Self {
        Self::from_basis(&dag.basis)
    }

    /// Creates initial active bounds from an immutable [`ProblemBasis`].
    #[must_use]
    pub fn from_basis(basis: &ProblemBasis) -> Self {
        Self {
            lower: basis.col_lower_axioms.clone(),
            upper: basis.col_upper_axioms.clone(),
        }
    }

    /// Tightens column `col` on `side` with assumption step `step` at integer `value`.
    pub fn tighten(&mut self, col: usize, side: domain::Side, step: ProofStepId, value: i64) {
        let rat = BigRational::from_integer(BigInt::from(value));
        match side {
            domain::Side::Lower => {
                if let Some(slot) = self.lower.get_mut(col) {
                    let tighter = slot.as_ref().is_none_or(|cur| rat > cur.value);
                    if tighter {
                        *slot = Some(ActiveBound::new(step, rat));
                    }
                }
            }
            domain::Side::Upper => {
                if let Some(slot) = self.upper.get_mut(col) {
                    let tighter = slot.as_ref().is_none_or(|cur| rat < cur.value);
                    if tighter {
                        *slot = Some(ActiveBound::new(step, rat));
                    }
                }
            }
        }
    }
}

/// Target proof sink accepting linear (`lin`) and rounded (`rnd`) derivations.
pub trait ProofSink {
    /// Step handle type returned and referenced by this sink.
    type Ref: Clone;

    /// Lifts an already-committed global [`ProofStepId`] into `Self::Ref`.
    fn global_ref(id: ProofStepId) -> Self::Ref;

    /// Appends a non-negative linear combination (`lin`) step.
    fn push_linear(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError>;

    /// Appends a Chvátal-Gomory rounded linear combination (`rnd`) step.
    fn push_rounded(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError>;
}

/// Read-only view of active lower and upper column bounds indexed by column slot.
pub trait BoundTable<R: Clone> {
    /// Number of columns tracked in this bound table.
    fn col_count(&self) -> usize;

    /// Returns the tightest lower bound `(step, value)` for `col_slot`, if finite.
    fn lower_bound(&self, col_slot: usize) -> Option<(R, &BigRational)>;

    /// Returns the tightest upper bound `(step, value)` for `col_slot`, if finite.
    fn upper_bound(&self, col_slot: usize) -> Option<(R, &BigRational)>;
}

impl BoundTable<ProofStepId> for NodeActiveBounds {
    fn col_count(&self) -> usize {
        self.lower.len().min(self.upper.len())
    }

    fn lower_bound(&self, col_slot: usize) -> Option<(ProofStepId, &BigRational)> {
        self.lower
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|b| (b.step, &b.value))
    }

    fn upper_bound(&self, col_slot: usize) -> Option<(ProofStepId, &BigRational)> {
        self.upper
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|b| (b.step, &b.value))
    }
}

/// Immutable problem-level axioms, objective definition, and grid metadata shared across epoch
/// snapshots (`Arc<ProblemBasis>`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProblemBasis {
    vipr_problem: format_vipr::writer::Problem,
    initial_con_count: u64,
    col_lower_axioms: Vec<Option<ActiveBound>>,
    col_upper_axioms: Vec<Option<ActiveBound>>,
    row_lower_axioms: Vec<Option<(ProofStepId, BigRational)>>,
    row_upper_axioms: Vec<Option<(ProofStepId, BigRational)>>,
    row_eq_axioms: Vec<Option<(ProofStepId, BigRational)>>,
    obj_terms: Vec<(usize, BigRational)>,
    obj_offset: BigRational,
    obj_grid: Option<i128>,
}

impl ProblemBasis {
    /// Returns the VIPR problem header.
    #[must_use]
    pub const fn vipr_problem(&self) -> &format_vipr::writer::Problem {
        &self.vipr_problem
    }

    /// Returns the number of initial `CON` constraints.
    #[must_use]
    pub const fn initial_con_count(&self) -> u64 {
        self.initial_con_count
    }

    /// Returns the constant objective offset of the certified level.
    #[must_use]
    pub const fn objective_offset(&self) -> &BigRational {
        &self.obj_offset
    }

    /// Returns the verified integer grid step if the objective lies strictly on an integer grid.
    #[must_use]
    pub const fn objective_grid(&self) -> Option<i128> {
        self.obj_grid
    }

    /// Returns the objective `(col_slot, coeff)` terms in raw model coordinates.
    #[must_use]
    pub fn objective_terms(&self) -> &[(usize, BigRational)] {
        &self.obj_terms
    }

    /// Selects the axiom `(step, rhs)` matching `mult`'s sign for row slot `r_slot`.
    pub fn pick_row_axiom(
        &self,
        r_slot: usize,
        mult: &BigRational,
    ) -> Result<(ProofStepId, &BigRational), vipr::ViprError> {
        if mult.is_positive() {
            if let Some(Some((step, rhs))) = self.row_lower_axioms.get(r_slot) {
                return Ok((*step, rhs));
            }
            if let Some(Some((step, rhs))) = self.row_eq_axioms.get(r_slot) {
                return Ok((*step, rhs));
            }
        } else {
            if let Some(Some((step, rhs))) = self.row_upper_axioms.get(r_slot) {
                return Ok((*step, rhs));
            }
            if let Some(Some((step, rhs))) = self.row_eq_axioms.get(r_slot) {
                return Ok((*step, rhs));
            }
        }

        Err(vipr::ViprError::UnknownReference)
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
    pub k_rhs: BigRational,
    /// Unscaled right-hand side `k_rhs * g` (`incumbent - offset - g`).
    pub unscaled_rhs: BigRational,
}

impl CutoffPremise {
    /// Creates a [`CutoffPremise`] record.
    #[must_use]
    pub const fn new(
        below_asm: ProofStepId,
        cutoff_step: ProofStepId,
        k_rhs: BigRational,
        unscaled_rhs: BigRational,
    ) -> Self {
        Self {
            below_asm,
            cutoff_step,
            k_rhs,
            unscaled_rhs,
        }
    }
}

/// Immutable append-only proof DAG backing single-worker and parallel VIPR proof emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProofDag {
    nodes: Vec<ProofNode>,
    step_scopes: Vec<StepScope>,
    basis: Arc<ProblemBasis>,
    cutoff_premises: Vec<CutoffPremise>,
}

/// Scoped [`ProofSink`] adapter attaching an explicit [`StepScope`] to appended DAG steps.
pub(crate) struct DagScopedSink<'a> {
    dag: &'a mut ProofDag,
    scope: StepScope,
}

impl ProofSink for DagScopedSink<'_> {
    type Ref = ProofStepId;

    fn global_ref(id: ProofStepId) -> Self::Ref {
        id
    }

    fn push_linear(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        self.dag
            .push_with_scope(ProofNodeKind::Linear { constraint, terms }, self.scope)
    }

    fn push_rounded(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        self.dag
            .push_with_scope(ProofNodeKind::Rounded { constraint, terms }, self.scope)
    }
}

impl ProofSink for ProofDag {
    type Ref = ProofStepId;

    fn global_ref(id: ProofStepId) -> Self::Ref {
        id
    }

    fn push_linear(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        self.push(ProofNodeKind::Linear { constraint, terms })
    }

    fn push_rounded(
        &mut self,
        constraint: ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        self.push(ProofNodeKind::Rounded { constraint, terms })
    }
}

impl ProofDag {
    /// Builds a [`ProofDag`] initialized with all column bounds and linear constraints of
    /// `problem` at `active_level`.
    pub fn from_problem(
        problem: &problem::MipProblem,
        active_level: level::Id,
    ) -> Result<Self, vipr::ViprError> {
        let lvl = problem
            .objectives()
            .level(active_level)
            .ok_or(vipr::ViprError::InvalidLevel(active_level))?;
        let obj = problem
            .objectives()
            .objective(lvl.objective())
            .ok_or(vipr::ViprError::InvalidLevel(active_level))?;

        let num_cols = problem.columns().len();
        let mut names = Vec::with_capacity(num_cols);
        let mut integer_indices = Vec::new();
        let mut integer_cols = vec![false; num_cols];
        let mut constraints = Vec::new();

        let mut nodes = Vec::new();
        let mut step_scopes = Vec::new();
        let mut col_lower_axioms = vec![None; num_cols];
        let mut col_upper_axioms = vec![None; num_cols];

        for (col_id, col_def) in problem.columns().iter() {
            let slot = col_id.slot();
            names.push(format!("x{slot}"));
            if col_def.integrality() == column::Integrality::Integer {
                integer_indices.push(slot);
                if let Some(flag) = integer_cols.get_mut(slot) {
                    *flag = true;
                }
            }
            if let column::Side::Finite(lo) = col_def.lower() {
                let line_idx = u64::try_from(constraints.len())
                    .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                let rat = BigRational::from_integer(BigInt::from(lo));
                constraints.push(format_vipr::writer::Constraint::new(
                    format!("B{slot}L"),
                    format_vipr::writer::Sense::AtLeast,
                    rat.clone(),
                    Some(vec![(slot, BigRational::one())]),
                ));
                let step = push_node_raw(
                    &mut nodes,
                    &mut step_scopes,
                    ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
                    StepScope::Global,
                )?;
                if let Some(dst) = col_lower_axioms.get_mut(slot) {
                    *dst = Some(ActiveBound::new(step, rat));
                }
            }
            if let column::Side::Finite(hi) = col_def.upper() {
                let line_idx = u64::try_from(constraints.len())
                    .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                let rat = BigRational::from_integer(BigInt::from(hi));
                constraints.push(format_vipr::writer::Constraint::new(
                    format!("B{slot}U"),
                    format_vipr::writer::Sense::AtMost,
                    rat.clone(),
                    Some(vec![(slot, BigRational::one())]),
                ));
                let step = push_node_raw(
                    &mut nodes,
                    &mut step_scopes,
                    ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
                    StepScope::Global,
                )?;
                if let Some(dst) = col_upper_axioms.get_mut(slot) {
                    *dst = Some(ActiveBound::new(step, rat));
                }
            }
        }
        let bounds_count = constraints.len();

        let num_rows = problem.rows().len();
        let mut row_lower_axioms = vec![None; num_rows];
        let mut row_upper_axioms = vec![None; num_rows];
        let mut row_eq_axioms = vec![None; num_rows];

        for (row_id, row_def) in problem.rows().iter() {
            let r_slot = row_id.slot();
            let terms: Vec<(usize, BigRational)> = row_def
                .terms()
                .iter()
                .map(|&(c, coeff)| (c.slot(), BigRational::from_integer(BigInt::from(coeff))))
                .collect();
            let (lo, hi) = row_def.bounds();
            match (lo, hi) {
                (Some(l), Some(u)) if l == u => {
                    let line_idx = u64::try_from(constraints.len())
                        .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::Equal,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_eq_axioms.get_mut(r_slot) {
                        *dst = Some((step, rat));
                    }
                }
                (Some(l), Some(u)) => {
                    let line_lo = u64::try_from(constraints.len())
                        .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                    let rat_lo = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}L"),
                        format_vipr::writer::Sense::AtLeast,
                        rat_lo.clone(),
                        Some(terms.clone()),
                    ));
                    let step_lo = push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        ProofNodeKind::Axiom {
                            line_index: line_lo,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_lower_axioms.get_mut(r_slot) {
                        *dst = Some((step_lo, rat_lo));
                    }

                    let line_hi = u64::try_from(constraints.len())
                        .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                    let rat_hi = BigRational::from_integer(BigInt::from(u));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}U"),
                        format_vipr::writer::Sense::AtMost,
                        rat_hi.clone(),
                        Some(terms),
                    ));
                    let step_hi = push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        ProofNodeKind::Axiom {
                            line_index: line_hi,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_upper_axioms.get_mut(r_slot) {
                        *dst = Some((step_hi, rat_hi));
                    }
                }
                (Some(l), None) => {
                    let line_idx = u64::try_from(constraints.len())
                        .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::AtLeast,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_lower_axioms.get_mut(r_slot) {
                        *dst = Some((step, rat));
                    }
                }
                (None, Some(u)) => {
                    let line_idx = u64::try_from(constraints.len())
                        .map_err(|_| vipr::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(u));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::AtMost,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_upper_axioms.get_mut(r_slot) {
                        *dst = Some((step, rat));
                    }
                }
                (None, None) => {}
            }
        }

        let obj_terms: Vec<(usize, BigRational)> = obj
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .map(|&(col, coeff)| (col.slot(), BigRational::from_integer(BigInt::from(coeff))))
            .collect();
        let initial_con_count =
            u64::try_from(constraints.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;
        let vipr_problem = format_vipr::writer::Problem::new(
            names,
            integer_indices,
            format_vipr::writer::Direction::Minimise,
            obj_terms.clone(),
            constraints,
            bounds_count,
        );

        let obj_grid = lvl.grid().filter(|&g| {
            g > 0
                && lvl.offset() % g == 0
                && obj_terms.iter().all(|(col, coeff)| {
                    integer_cols.get(*col).copied().unwrap_or(false)
                        && (coeff / BigRational::from_integer(BigInt::from(g))).is_integer()
                })
        });

        let basis = Arc::new(ProblemBasis {
            vipr_problem,
            initial_con_count,
            col_lower_axioms,
            col_upper_axioms,
            row_lower_axioms,
            row_upper_axioms,
            row_eq_axioms,
            obj_terms,
            obj_offset: BigRational::from_integer(BigInt::from(lvl.offset())),
            obj_grid,
        });

        Ok(Self {
            nodes,
            step_scopes,
            basis,
            cutoff_premises: Vec::new(),
        })
    }

    /// Returns the shared immutable [`ProblemBasis`].
    #[must_use]
    pub const fn basis(&self) -> &Arc<ProblemBasis> {
        &self.basis
    }

    /// Returns the VIPR problem header.
    #[must_use]
    pub fn vipr_problem(&self) -> &format_vipr::writer::Problem {
        &self.basis.vipr_problem
    }

    /// Returns the number of initial `CON` constraints.
    #[must_use]
    pub fn initial_con_count(&self) -> u64 {
        self.basis.initial_con_count
    }

    /// Returns the constant objective offset of the certified level.
    #[must_use]
    pub fn objective_offset(&self) -> &BigRational {
        &self.basis.obj_offset
    }

    /// Returns the verified integer grid step if the objective lies strictly on an integer grid.
    #[must_use]
    pub fn objective_grid(&self) -> Option<i128> {
        self.basis.obj_grid
    }

    /// Returns the number of committed steps as `u32`.
    pub fn committed_len(&self) -> Result<u32, vipr::ViprError> {
        u32::try_from(self.nodes.len()).map_err(|_| vipr::ViprError::CapacityOverflow)
    }

    /// Returns the tightest currently active gridded cutoff `(cutoff_step, unscaled_rhs)`, if any.
    #[must_use]
    pub fn active_cutoff(&self) -> Option<(ProofStepId, BigRational)> {
        self.cutoff_premises
            .last()
            .map(|p| (p.cutoff_step, p.unscaled_rhs.clone()))
    }

    /// Returns all active gridded cutoff premises awaiting terminal `uns` discharge.
    #[must_use]
    pub fn cutoff_premises(&self) -> &[CutoffPremise] {
        &self.cutoff_premises
    }

    /// Returns all nodes stored in the DAG.
    #[must_use]
    pub fn nodes(&self) -> &[ProofNode] {
        &self.nodes
    }

    /// Looks up a node by [`ProofStepId`].
    #[must_use]
    pub fn get(&self, id: ProofStepId) -> Option<&ProofNode> {
        self.nodes.get(id.index())
    }

    /// Returns the ownership [`StepScope`] recorded for `id`, if present.
    #[must_use]
    pub(crate) fn step_scope(&self, id: ProofStepId) -> Option<StepScope> {
        self.step_scopes.get(id.index()).copied()
    }

    /// Returns a [`DagScopedSink`] recording steps with `scope`.
    pub(crate) fn scoped_sink(&mut self, scope: StepScope) -> DagScopedSink<'_> {
        DagScopedSink { dag: self, scope }
    }

    /// Appends a raw [`ProofNodeKind`] to the DAG and returns its immutable [`ProofStepId`].
    pub fn push(&mut self, kind: ProofNodeKind) -> Result<ProofStepId, vipr::ViprError> {
        let scope = if matches!(kind, ProofNodeKind::Assumption { .. }) {
            StepScope::Cutoff
        } else {
            StepScope::Global
        };
        self.push_with_scope(kind, scope)
    }

    /// Appends a [`ProofNodeKind`] with an explicit [`StepScope`].
    pub(crate) fn push_with_scope(
        &mut self,
        kind: ProofNodeKind,
        scope: StepScope,
    ) -> Result<ProofStepId, vipr::ViprError> {
        push_node_raw(&mut self.nodes, &mut self.step_scopes, kind, scope)
    }

    /// Introduces a local branching assumption `x_col <= val` or `x_col >= val`.
    pub fn assume_bound(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
    ) -> Result<ProofStepId, vipr::ViprError> {
        self.assume_bound_with_scope(col, side, val, StepScope::Cutoff)
    }

    /// Introduces a local branching assumption `x_col <= val` or `x_col >= val` owned by `owner`.
    pub(crate) fn assume_bound_for(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
        owner: node_store::NodeId,
    ) -> Result<ProofStepId, vipr::ViprError> {
        self.assume_bound_with_scope(col, side, val, StepScope::Node(owner))
    }

    fn assume_bound_with_scope(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
        scope: StepScope,
    ) -> Result<ProofStepId, vipr::ViprError> {
        let sense = match side {
            domain::Side::Lower => ViprSense::AtLeast,
            domain::Side::Upper => ViprSense::AtMost,
        };
        self.push_with_scope(
            ProofNodeKind::Assumption {
                constraint: ViprConstraintSpec::new(
                    sense,
                    BigRational::from_integer(BigInt::from(val)),
                    Some(vec![(col.slot(), BigRational::one())]),
                ),
            },
            scope,
        )
    }

    /// Returns or introduces the tightest `CutoffRef` assumption
    /// `c^T x <= incumbent_without_offset - grid`, strictly gated on gridded integer objectives
    /// (`objective_grid().is_some()`).
    pub fn assume_gridded_cutoff(
        &mut self,
        incumbent_with_offset: &number::Rational,
    ) -> Result<Option<(ProofStepId, BigRational)>, vipr::ViprError> {
        let Some(grid) = self.basis.obj_grid else {
            return Ok(None);
        };
        let inc_no_offset = incumbent_with_offset.to_big_rational() - &self.basis.obj_offset;
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let scaled_inc = &inc_no_offset / &g_rat;
        if !scaled_inc.is_integer() {
            return Ok(None);
        }
        let k_rhs = scaled_inc - BigRational::one();
        let unscaled_rhs = &k_rhs * &g_rat;
        if let Some(existing) = self.cutoff_premises.last()
            && existing.k_rhs <= k_rhs
        {
            return Ok(Some((existing.cutoff_step, existing.unscaled_rhs.clone())));
        }
        let scaled_terms = if grid == 1 {
            None
        } else {
            let inv_g = BigRational::one() / &g_rat;
            Some(
                self.basis
                    .obj_terms
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };
        let below_asm = self.push_with_scope(
            ProofNodeKind::Assumption {
                constraint: ViprConstraintSpec::new(ViprSense::AtMost, k_rhs.clone(), scaled_terms),
            },
            StepScope::Cutoff,
        )?;
        let cutoff_step = if grid == 1 {
            below_asm
        } else {
            self.push_with_scope(
                ProofNodeKind::Linear {
                    constraint: ViprConstraintSpec::new(
                        ViprSense::AtMost,
                        unscaled_rhs.clone(),
                        None,
                    ),
                    terms: vec![(below_asm, g_rat)],
                },
                StepScope::Cutoff,
            )?
        };
        self.cutoff_premises.push(CutoffPremise::new(
            below_asm,
            cutoff_step,
            k_rhs,
            unscaled_rhs.clone(),
        ));

        Ok(Some((cutoff_step, unscaled_rhs)))
    }

    /// Records a Farkas infeasibility proof leaf from `(row_id, multiplier)` pairs and node
    /// active bounds.
    pub fn derive_farkas_leaf(
        &mut self,
        problem: &problem::MipProblem,
        active: &NodeActiveBounds,
        row_multipliers: &[(row::Id, number::Rational)],
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let basis = Arc::clone(&self.basis);
        let step = derive_farkas_with(&basis, problem, active, row_multipliers, self)?;

        Ok(ProvedClaim::Absurd(step))
    }

    /// Records an exact `Absurd` proof leaf from crossed bounds `lo > hi` on column `col_slot`.
    pub fn derive_crossed_bound_leaf(
        &mut self,
        active: &NodeActiveBounds,
        col_slot: usize,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let step = derive_crossed_bound_with(active, col_slot, self)?;

        Ok(ProvedClaim::Absurd(step))
    }

    /// Derives an exact 1-row Farkas `Absurd` proof leaf when column bounds alone make `row_id`
    /// unreachable.
    pub fn derive_unreachable_row_leaf(
        &mut self,
        problem: &problem::MipProblem,
        active: &NodeActiveBounds,
        row_id: row::Id,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let basis = Arc::clone(&self.basis);
        let step = derive_unreachable_row_with(&basis, problem, active, row_id, self)?;

        Ok(ProvedClaim::Absurd(step))
    }

    /// Records a dual lower-bound proof leaf `c^T x >= bound` from exact LP row duals,
    /// cancelling exact residuals `c_j - (A^T y)_j` against `active` bounds and applying
    /// Chvátal-Gomory rounding when the objective lies on an integer grid.
    pub fn derive_dual_bound_leaf(
        &mut self,
        problem: &problem::MipProblem,
        active: &NodeActiveBounds,
        row_duals: &[(row::Id, number::Rational)],
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let basis = Arc::clone(&self.basis);
        let (step, bound) = derive_dual_bound_with(&basis, problem, active, row_duals, self)?;

        Ok(ProvedClaim::Bound { step, bound })
    }

    /// Combines two complementary branch proofs `(below_proof, below_asm)` (`x <= b`) and
    /// `(above_proof, above_asm)` (`x >= b + 1`) via a single `uns` disjunction step.
    pub fn unsplit_branches(
        &mut self,
        below_proof: &ProvedClaim,
        below_asm: ProofStepId,
        above_proof: &ProvedClaim,
        above_asm: ProofStepId,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let (constraint, claim_rhs) = match (below_proof, above_proof) {
            (ProvedClaim::Absurd(_), ProvedClaim::Absurd(_)) => {
                (ViprConstraintSpec::absurd(), None)
            }
            (ProvedClaim::Absurd(_), ProvedClaim::Bound { bound, .. })
            | (ProvedClaim::Bound { bound, .. }, ProvedClaim::Absurd(_)) => (
                ViprConstraintSpec::objective_at_least(bound.clone()),
                Some(bound.clone()),
            ),
            (ProvedClaim::Bound { bound: b1, .. }, ProvedClaim::Bound { bound: b2, .. }) => {
                let weaker = b1.min(b2).clone();
                (
                    ViprConstraintSpec::objective_at_least(weaker.clone()),
                    Some(weaker),
                )
            }
        };

        let step = self.push(ProofNodeKind::Unsplit {
            constraint,
            first_derived: below_proof.step(),
            first_asm: below_asm,
            second_derived: above_proof.step(),
            second_asm: above_asm,
        })?;

        Ok(match claim_rhs {
            Some(bound) => ProvedClaim::Bound { step, bound },
            None => ProvedClaim::Absurd(step),
        })
    }

    /// Discharges every active gridded cutoff premise `c^T x <= U - g` against `c^T x >= U` via
    /// `uns`, yielding an assumption-free objective lower bound cleanly on `Optimal`, `Infeasible`,
    /// `WorkLimit`, `MemoryLimit`, and `Cancelled` outcomes.
    pub fn discharge_cutoff(
        &mut self,
        mut proved: ProvedClaim,
        _incumbent_with_offset: &number::Rational,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        if self.cutoff_premises.is_empty() {
            return Ok(proved);
        }
        let Some(grid) = self.basis.obj_grid else {
            return Ok(proved);
        };
        let premises = self.cutoff_premises.clone();
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let scaled_terms = if grid == 1 {
            None
        } else {
            let inv_g = BigRational::one() / &g_rat;
            Some(
                self.basis
                    .obj_terms
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };

        for premise in premises.into_iter().rev() {
            let above_k = &premise.k_rhs + BigRational::one();
            let above_rhs = &above_k * &g_rat;
            let above_asm = self.push(ProofNodeKind::Assumption {
                constraint: ViprConstraintSpec::new(
                    ViprSense::AtLeast,
                    above_k,
                    scaled_terms.clone(),
                ),
            })?;
            let above_derived = if grid == 1 {
                above_asm
            } else {
                self.push(ProofNodeKind::Linear {
                    constraint: ViprConstraintSpec::objective_at_least(above_rhs.clone()),
                    terms: vec![(above_asm, g_rat.clone())],
                })?
            };

            let final_rhs = match &proved {
                ProvedClaim::Absurd(_) => above_rhs,
                ProvedClaim::Bound { bound, .. } => bound.min(&above_rhs).clone(),
            };

            let step = self.push(ProofNodeKind::Unsplit {
                constraint: ViprConstraintSpec::objective_at_least(final_rhs.clone()),
                first_derived: proved.step(),
                first_asm: premise.below_asm,
                second_derived: above_derived,
                second_asm: above_asm,
            })?;

            proved = ProvedClaim::Bound {
                step,
                bound: final_rhs,
            };
        }

        Ok(proved)
    }
}

/// Derives a Farkas contradiction step into any [`ProofSink`] from exact `(row_id, multiplier)`
/// pairs and an active column-bound table.
pub fn derive_farkas_with<S, B>(
    basis: &ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_multipliers: &[(row::Id, number::Rational)],
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: ProofSink,
    B: BoundTable<S::Ref>,
{
    let mut combined_col_coeffs: BTreeMap<usize, BigRational> = BTreeMap::new();
    let mut terms: Vec<(S::Ref, BigRational)> = Vec::new();
    let mut rhs = BigRational::zero();

    for (row_id, mult_rat) in row_multipliers {
        let mult = mult_rat.to_big_rational();
        if mult.is_zero() {
            continue;
        }
        let r_slot = row_id.slot();
        let row_def = problem
            .rows()
            .get(*row_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        let (step, row_rhs) = basis.pick_row_axiom(r_slot, &mult)?;
        for &(col_id, coeff) in row_def.terms() {
            let c_big = BigRational::from_integer(BigInt::from(coeff));
            *combined_col_coeffs
                .entry(col_id.slot())
                .or_insert_with(BigRational::zero) += &mult * c_big;
        }
        rhs += &mult * row_rhs;
        terms.push((S::global_ref(step), mult));
    }

    for (col_slot, coeff) in combined_col_coeffs {
        if coeff.is_zero() {
            continue;
        }
        let cancel_mult = -coeff;
        if cancel_mult.is_positive() {
            let (bound_step, bound_val) = active
                .lower_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &cancel_mult * bound_val;
            terms.push((bound_step, cancel_mult));
        } else {
            let (bound_step, bound_val) = active
                .upper_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &cancel_mult * bound_val;
            terms.push((bound_step, cancel_mult));
        }
    }

    if !rhs.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        ViprConstraintSpec::new(ViprSense::AtLeast, rhs, Some(Vec::new())),
        terms,
    )
}

/// Derives an exact contradiction step into `sink` from crossed column bounds `lo > hi`.
pub fn derive_crossed_bound_with<S, B>(
    active: &B,
    col_slot: usize,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: ProofSink,
    B: BoundTable<S::Ref>,
{
    let (lo_step, lo_val) = active
        .lower_bound(col_slot)
        .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
    let (hi_step, hi_val) = active
        .upper_bound(col_slot)
        .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
    let rhs = lo_val - hi_val;
    if !rhs.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        ViprConstraintSpec::new(ViprSense::AtLeast, rhs, Some(Vec::new())),
        vec![
            (lo_step, BigRational::one()),
            (hi_step, -BigRational::one()),
        ],
    )
}

/// Scans `active` for any column with crossed bounds `lo > hi` and derives a contradiction step.
pub fn derive_any_crossed_bound_with<S, B>(
    active: &B,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: ProofSink,
    B: BoundTable<S::Ref>,
{
    for col_slot in 0..active.col_count() {
        if let (Some((_, lo_val)), Some((_, hi_val))) =
            (active.lower_bound(col_slot), active.upper_bound(col_slot))
            && lo_val > hi_val
        {
            return derive_crossed_bound_with(active, col_slot, sink);
        }
    }

    Err(vipr::ViprError::NonContradictoryFarkas)
}

/// Derives an exact 1-row Farkas contradiction step into `sink` when column bounds make `row_id`
/// unreachable.
pub fn derive_unreachable_row_with<S, B>(
    basis: &ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_id: row::Id,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError>
where
    S: ProofSink,
    B: BoundTable<S::Ref>,
{
    let row_def = problem
        .rows()
        .get(row_id)
        .ok_or(vipr::ViprError::UnknownReference)?;
    let (lo, hi) = row_def.bounds();

    let mut min_act = Some(BigRational::zero());
    let mut max_act = Some(BigRational::zero());
    for &(col_id, coeff) in row_def.terms() {
        if coeff == 0 {
            continue;
        }
        let c_rat = BigRational::from_integer(BigInt::from(coeff));
        let col_slot = col_id.slot();
        let lo_val = active.lower_bound(col_slot).map(|(_, v)| v);
        let hi_val = active.upper_bound(col_slot).map(|(_, v)| v);
        let (for_min, for_max) = if coeff > 0 {
            (lo_val, hi_val)
        } else {
            (hi_val, lo_val)
        };
        min_act = min_act.zip(for_min).map(|(acc, v)| acc + &c_rat * v);
        max_act = max_act.zip(for_max).map(|(acc, v)| acc + &c_rat * v);
    }

    if let (Some(upper), Some(min_v)) = (hi, min_act)
        && min_v > BigRational::from_integer(BigInt::from(upper))
    {
        return derive_farkas_with(
            basis,
            problem,
            active,
            &[(row_id, number::Rational::from(-1_i64))],
            sink,
        );
    }
    if let (Some(lower), Some(max_v)) = (lo, max_act)
        && max_v < BigRational::from_integer(BigInt::from(lower))
    {
        return derive_farkas_with(
            basis,
            problem,
            active,
            &[(row_id, number::Rational::from(1_i64))],
            sink,
        );
    }

    Err(vipr::ViprError::NonContradictoryFarkas)
}

/// Derives an exact dual lower-bound step `c^T x >= bound` into `sink` from LP row duals,
/// cancelling residuals against `active` bounds and applying Chvátal-Gomory rounding on gridded
/// integer objectives.
pub fn derive_dual_bound_with<S, B>(
    basis: &ProblemBasis,
    problem: &problem::MipProblem,
    active: &B,
    row_duals: &[(row::Id, number::Rational)],
    sink: &mut S,
) -> Result<(S::Ref, BigRational), vipr::ViprError>
where
    S: ProofSink,
    B: BoundTable<S::Ref>,
{
    let mut remaining: BTreeMap<usize, BigRational> = basis
        .obj_terms
        .iter()
        .map(|(col, coeff)| (*col, coeff.clone()))
        .collect();
    let mut terms: Vec<(S::Ref, BigRational)> = Vec::new();
    let mut rhs = BigRational::zero();

    for (row_id, dual_rat) in row_duals {
        let dual = dual_rat.to_big_rational();
        if dual.is_zero() {
            continue;
        }
        let r_slot = row_id.slot();
        let row_def = problem
            .rows()
            .get(*row_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        let (step, row_rhs) = basis.pick_row_axiom(r_slot, &dual)?;
        for &(col_id, coeff) in row_def.terms() {
            let c_big = BigRational::from_integer(BigInt::from(coeff));
            *remaining
                .entry(col_id.slot())
                .or_insert_with(BigRational::zero) -= &dual * c_big;
        }
        rhs += &dual * row_rhs;
        terms.push((S::global_ref(step), dual));
    }

    for (col_slot, residual) in remaining {
        if residual.is_zero() {
            continue;
        }
        if residual.is_positive() {
            let (bound_step, bound_val) = active
                .lower_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &residual * bound_val;
            terms.push((bound_step, residual));
        } else {
            let (bound_step, bound_val) = active
                .upper_bound(col_slot)
                .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
            rhs += &residual * bound_val;
            terms.push((bound_step, residual));
        }
    }

    let lin_step = sink.push_linear(ViprConstraintSpec::objective_at_least(rhs.clone()), terms)?;

    if let Some(grid) = basis.obj_grid {
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let inv_g = BigRational::one() / &g_rat;
        let scaled_terms: Vec<(usize, BigRational)> = basis
            .obj_terms
            .iter()
            .map(|(col, coeff)| (*col, coeff * &inv_g))
            .collect();
        let rounded_scaled_rhs = (&rhs * &inv_g).ceil();
        if &rounded_scaled_rhs * &g_rat > rhs {
            let rnd_step = sink.push_rounded(
                ViprConstraintSpec::new(
                    ViprSense::AtLeast,
                    rounded_scaled_rhs.clone(),
                    Some(scaled_terms),
                ),
                vec![(lin_step, inv_g)],
            )?;
            let lifted_rhs = rounded_scaled_rhs * g_rat;
            let final_step = sink.push_linear(
                ViprConstraintSpec::objective_at_least(lifted_rhs.clone()),
                vec![(rnd_step, BigRational::from_integer(BigInt::from(grid)))],
            )?;

            return Ok((final_step, lifted_rhs));
        }
    }

    Ok((lin_step, rhs))
}

/// Combines a derived lower bound `c^T x >= bound` with an active gridded `CutoffRef` assumption
/// `c^T x <= cutoff_rhs` (`bound > cutoff_rhs`) to emit an `Absurd` contradiction `0 >= margin`.
pub fn derive_cutoff_absurd_with<S: ProofSink>(
    bound_step: S::Ref,
    bound: &BigRational,
    cutoff_step: ProofStepId,
    cutoff_rhs: &BigRational,
    sink: &mut S,
) -> Result<S::Ref, vipr::ViprError> {
    let margin = bound - cutoff_rhs;
    if !margin.is_positive() {
        return Err(vipr::ViprError::NonContradictoryFarkas);
    }

    sink.push_linear(
        ViprConstraintSpec::new(ViprSense::AtLeast, margin, Some(Vec::new())),
        vec![
            (bound_step, BigRational::one()),
            (S::global_ref(cutoff_step), -BigRational::one()),
        ],
    )
}

fn push_node_raw(
    nodes: &mut Vec<ProofNode>,
    step_scopes: &mut Vec<StepScope>,
    kind: ProofNodeKind,
    scope: StepScope,
) -> Result<ProofStepId, vipr::ViprError> {
    let slot = u32::try_from(nodes.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;
    let id = ProofStepId::new(slot);
    nodes.push(ProofNode { id, kind });
    step_scopes.push(scope);

    Ok(id)
}
