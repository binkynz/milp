//! Immutable proof-step DAG for single-worker VIPR 1.0 certification.
//!
//! Records problem axioms, branching assumptions, linear/rounded combinations, and disjunction
//! discharges using arena-allocated [`ProofStepId`] handles that remain completely independent of
//! `CutPool` aging or eviction.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::domain;
use milp_core::model::{column, level, problem, row};
use milp_exact::number;
use milp_format::vipr as format_vipr;

use crate::vipr;

/// Arena-allocated identifier of an immutable proof step inside [`ProofDag`].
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
        Self {
            lower: dag.col_lower_axioms.clone(),
            upper: dag.col_upper_axioms.clone(),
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

/// Immutable append-only proof DAG backing single-worker VIPR proof emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProofDag {
    nodes: Vec<ProofNode>,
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
    cutoff_premise: Option<(ProofStepId, ProofStepId, BigRational)>,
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
                    ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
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
                    ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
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
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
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
                        ProofNodeKind::Axiom {
                            line_index: line_lo,
                        },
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
                        ProofNodeKind::Axiom {
                            line_index: line_hi,
                        },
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
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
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
                        ProofNodeKind::Axiom {
                            line_index: line_idx,
                        },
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

        Ok(Self {
            nodes,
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
            cutoff_premise: None,
        })
    }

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

    /// Appends a raw [`ProofNodeKind`] to the DAG and returns its immutable [`ProofStepId`].
    pub fn push(&mut self, kind: ProofNodeKind) -> Result<ProofStepId, vipr::ViprError> {
        push_node_raw(&mut self.nodes, kind)
    }

    /// Introduces a local branching assumption `x_col <= val` or `x_col >= val`.
    pub fn assume_bound(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
    ) -> Result<ProofStepId, vipr::ViprError> {
        let sense = match side {
            domain::Side::Lower => ViprSense::AtLeast,
            domain::Side::Upper => ViprSense::AtMost,
        };
        self.push(ProofNodeKind::Assumption {
            constraint: ViprConstraintSpec::new(
                sense,
                BigRational::from_integer(BigInt::from(val)),
                Some(vec![(col.slot(), BigRational::one())]),
            ),
        })
    }

    /// Returns or introduces the `CutoffRef` assumption `c^T x <= incumbent_without_offset - grid`,
    /// strictly gated on gridded integer objectives (`obj_grid.is_some()`).
    pub fn assume_gridded_cutoff(
        &mut self,
        incumbent_with_offset: &number::Rational,
    ) -> Result<Option<(ProofStepId, BigRational)>, vipr::ViprError> {
        let Some(grid) = self.obj_grid else {
            return Ok(None);
        };
        let inc_no_offset = incumbent_with_offset.to_big_rational() - &self.obj_offset;
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let scaled_inc = &inc_no_offset / &g_rat;
        if !scaled_inc.is_integer() {
            return Ok(None);
        }
        let k_rhs = scaled_inc - BigRational::one();
        let unscaled_rhs = &k_rhs * &g_rat;
        if let Some((_, scaled_step, existing_k)) = &self.cutoff_premise {
            if *existing_k == k_rhs {
                return Ok(Some((*scaled_step, unscaled_rhs)));
            }
            return Ok(None);
        }
        let scaled_terms = if grid == 1 {
            None
        } else {
            let inv_g = BigRational::one() / &g_rat;
            Some(
                self.obj_terms
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };
        let below_asm = self.push(ProofNodeKind::Assumption {
            constraint: ViprConstraintSpec::new(ViprSense::AtMost, k_rhs.clone(), scaled_terms),
        })?;
        let cutoff_step = if grid == 1 {
            below_asm
        } else {
            self.push(ProofNodeKind::Linear {
                constraint: ViprConstraintSpec::new(ViprSense::AtMost, unscaled_rhs.clone(), None),
                terms: vec![(below_asm, g_rat)],
            })?
        };
        self.cutoff_premise = Some((below_asm, cutoff_step, k_rhs));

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
        let mut combined_col_coeffs: BTreeMap<usize, BigRational> = BTreeMap::new();
        let mut terms: Vec<(ProofStepId, BigRational)> = Vec::new();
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
            let (step, row_rhs) = self.pick_row_axiom(r_slot, &mult)?;
            for &(col_id, coeff) in row_def.terms() {
                let c_big = BigRational::from_integer(BigInt::from(coeff));
                *combined_col_coeffs
                    .entry(col_id.slot())
                    .or_insert_with(BigRational::zero) += &mult * c_big;
            }
            rhs += &mult * row_rhs;
            terms.push((step, mult));
        }

        for (col_slot, coeff) in combined_col_coeffs {
            if coeff.is_zero() {
                continue;
            }
            let cancel_mult = -coeff;
            if cancel_mult.is_positive() {
                let bound = active
                    .lower
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
                rhs += &cancel_mult * &bound.value;
                terms.push((bound.step, cancel_mult));
            } else {
                let bound = active
                    .upper
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
                rhs += &cancel_mult * &bound.value;
                terms.push((bound.step, cancel_mult));
            }
        }

        if !rhs.is_positive() {
            return Err(vipr::ViprError::NonContradictoryFarkas);
        }

        let step = self.push(ProofNodeKind::Linear {
            constraint: ViprConstraintSpec::new(ViprSense::AtLeast, rhs, Some(Vec::new())),
            terms,
        })?;

        Ok(ProvedClaim::Absurd(step))
    }

    /// Records an exact `Absurd` proof leaf from crossed bounds `lo > hi` on column `col_slot`.
    pub fn derive_crossed_bound_leaf(
        &mut self,
        active: &NodeActiveBounds,
        col_slot: usize,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let lower = active
            .lower
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
        let upper = active
            .upper
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
        let rhs = &lower.value - &upper.value;
        if !rhs.is_positive() {
            return Err(vipr::ViprError::NonContradictoryFarkas);
        }
        let step = self.push(ProofNodeKind::Linear {
            constraint: ViprConstraintSpec::new(ViprSense::AtLeast, rhs, Some(Vec::new())),
            terms: vec![
                (lower.step, BigRational::one()),
                (upper.step, -BigRational::one()),
            ],
        })?;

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
            let lo_val = active
                .lower
                .get(col_slot)
                .and_then(|o| o.as_ref())
                .map(|b| &b.value);
            let hi_val = active
                .upper
                .get(col_slot)
                .and_then(|o| o.as_ref())
                .map(|b| &b.value);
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
            return self.derive_farkas_leaf(
                problem,
                active,
                &[(row_id, number::Rational::from(-1_i64))],
            );
        }
        if let (Some(lower), Some(max_v)) = (lo, max_act)
            && max_v < BigRational::from_integer(BigInt::from(lower))
        {
            return self.derive_farkas_leaf(
                problem,
                active,
                &[(row_id, number::Rational::from(1_i64))],
            );
        }

        Err(vipr::ViprError::NonContradictoryFarkas)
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
        let mut remaining: BTreeMap<usize, BigRational> = self
            .obj_terms
            .iter()
            .map(|(col, coeff)| (*col, coeff.clone()))
            .collect();
        let mut terms: Vec<(ProofStepId, BigRational)> = Vec::new();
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
            let (step, row_rhs) = self.pick_row_axiom(r_slot, &dual)?;
            for &(col_id, coeff) in row_def.terms() {
                let c_big = BigRational::from_integer(BigInt::from(coeff));
                *remaining
                    .entry(col_id.slot())
                    .or_insert_with(BigRational::zero) -= &dual * c_big;
            }
            rhs += &dual * row_rhs;
            terms.push((step, dual));
        }

        for (col_slot, residual) in remaining {
            if residual.is_zero() {
                continue;
            }
            if residual.is_positive() {
                let bound = active
                    .lower
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
                rhs += &residual * &bound.value;
                terms.push((bound.step, residual));
            } else {
                let bound = active
                    .upper
                    .get(col_slot)
                    .and_then(|o| o.as_ref())
                    .ok_or(vipr::ViprError::MissingBoundAxiom { col: col_slot })?;
                rhs += &residual * &bound.value;
                terms.push((bound.step, residual));
            }
        }

        let lin_step = self.push(ProofNodeKind::Linear {
            constraint: ViprConstraintSpec::objective_at_least(rhs.clone()),
            terms,
        })?;

        if let Some(grid) = self.obj_grid {
            let g_rat = BigRational::from_integer(BigInt::from(grid));
            let inv_g = BigRational::one() / &g_rat;
            let scaled_terms: Vec<(usize, BigRational)> = self
                .obj_terms
                .iter()
                .map(|(col, coeff)| (*col, coeff * &inv_g))
                .collect();
            let rounded_scaled_rhs = (&rhs * &inv_g).ceil();
            if &rounded_scaled_rhs * &g_rat > rhs {
                let rnd_step = self.push(ProofNodeKind::Rounded {
                    constraint: ViprConstraintSpec::new(
                        ViprSense::AtLeast,
                        rounded_scaled_rhs.clone(),
                        Some(scaled_terms),
                    ),
                    terms: vec![(lin_step, inv_g)],
                })?;
                let lifted_rhs = rounded_scaled_rhs * g_rat;
                let final_step = self.push(ProofNodeKind::Linear {
                    constraint: ViprConstraintSpec::objective_at_least(lifted_rhs.clone()),
                    terms: vec![(rnd_step, BigRational::from_integer(BigInt::from(grid)))],
                })?;
                return Ok(ProvedClaim::Bound {
                    step: final_step,
                    bound: lifted_rhs,
                });
            }
        }

        Ok(ProvedClaim::Bound {
            step: lin_step,
            bound: rhs,
        })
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

    /// Discharges an active gridded cutoff premise `c^T x <= U - g` against `c^T x >= U` via `uns`,
    /// yielding an assumption-free objective lower bound `c^T x >= min(proved, U)` cleanly on
    /// optimal, infeasible, or work-limited stops.
    pub fn discharge_cutoff(
        &mut self,
        proved: ProvedClaim,
        _incumbent_with_offset: &number::Rational,
    ) -> Result<ProvedClaim, vipr::ViprError> {
        let Some((below_asm, _, k_rhs)) = self.cutoff_premise.clone() else {
            return Ok(proved);
        };
        let Some(grid) = self.obj_grid else {
            return Ok(proved);
        };
        let g_rat = BigRational::from_integer(BigInt::from(grid));
        let above_k = &k_rhs + BigRational::one();
        let above_rhs = &above_k * &g_rat;
        let scaled_terms = if grid == 1 {
            None
        } else {
            let inv_g = BigRational::one() / &g_rat;
            Some(
                self.obj_terms
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };

        let above_asm = self.push(ProofNodeKind::Assumption {
            constraint: ViprConstraintSpec::new(ViprSense::AtLeast, above_k, scaled_terms),
        })?;
        let above_derived = if grid == 1 {
            above_asm
        } else {
            self.push(ProofNodeKind::Linear {
                constraint: ViprConstraintSpec::objective_at_least(above_rhs.clone()),
                terms: vec![(above_asm, g_rat)],
            })?
        };

        let final_rhs = match &proved {
            ProvedClaim::Absurd(_) => above_rhs,
            ProvedClaim::Bound { bound, .. } => bound.min(&above_rhs).clone(),
        };

        let step = self.push(ProofNodeKind::Unsplit {
            constraint: ViprConstraintSpec::objective_at_least(final_rhs.clone()),
            first_derived: proved.step(),
            first_asm: below_asm,
            second_derived: above_derived,
            second_asm: above_asm,
        })?;

        Ok(ProvedClaim::Bound {
            step,
            bound: final_rhs,
        })
    }

    fn pick_row_axiom(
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

fn push_node_raw(
    nodes: &mut Vec<ProofNode>,
    kind: ProofNodeKind,
) -> Result<ProofStepId, vipr::ViprError> {
    let slot = u32::try_from(nodes.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;
    let id = ProofStepId::new(slot);
    nodes.push(ProofNode { id, kind });

    Ok(id)
}
