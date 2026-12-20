//! Immutable proof-step DAG and exact derivation entry points for VIPR 1.0 certification.
//!
//! Records problem axioms, branching assumptions, linear/rounded combinations, cutting-plane
//! derivations (independent of `CutPool` eviction), and disjunction discharges using
//! arena-allocated [`basis::ProofStepId`] handles.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;

use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_model::kernel::cut;

use crate::cert::{self, basis, derive};

/// Ownership scope of one step committed inside [`ProofDag`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepScope {
    /// Unconditionally valid across the entire search tree.
    Global,
    /// Valid under an active gridded objective cutoff assumption (never `Global`).
    Cutoff,
    /// Scoped to a specific search-tree node and its descendants.
    Node(space_node::NodeId),
}

/// Immutable append-only proof DAG backing single-worker and parallel VIPR proof emission.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ProofDag {
    nodes: Vec<basis::ProofNode>,
    step_scopes: Vec<StepScope>,
    basis: Arc<basis::ProblemBasis>,
    cutoff_premises: Vec<basis::CutoffPremise>,
    cached_basis: Option<basis::CachedLpBasis>,
}

/// Scoped [`basis::ProofSink`] adapter attaching an explicit [`StepScope`] to appended DAG steps.
pub struct DagScopedSink<'a> {
    dag: &'a mut ProofDag,
    scope: StepScope,
}

impl basis::ProofSink for DagScopedSink<'_> {
    type Ref = basis::ProofStepId;

    fn global_ref(id: basis::ProofStepId) -> Self::Ref {
        id
    }

    fn push_assumption(
        &mut self,
        constraint: basis::ViprConstraintSpec,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.dag
            .push_with_scope(basis::ProofNodeKind::Assumption { constraint }, self.scope)
    }

    fn push_linear(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.dag.push_with_scope(
            basis::ProofNodeKind::Linear { constraint, terms },
            self.scope,
        )
    }

    fn push_rounded(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.dag.push_with_scope(
            basis::ProofNodeKind::Rounded { constraint, terms },
            self.scope,
        )
    }

    fn push_unsplit(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        first_derived: Self::Ref,
        first_asm: Self::Ref,
        second_derived: Self::Ref,
        second_asm: Self::Ref,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.dag.push_with_scope(
            basis::ProofNodeKind::Unsplit {
                constraint,
                first_derived,
                first_asm,
                second_derived,
                second_asm,
            },
            self.scope,
        )
    }
}

impl basis::ProofSink for ProofDag {
    type Ref = basis::ProofStepId;

    fn global_ref(id: basis::ProofStepId) -> Self::Ref {
        id
    }

    fn push_assumption(
        &mut self,
        constraint: basis::ViprConstraintSpec,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.push_with_scope(
            basis::ProofNodeKind::Assumption { constraint },
            StepScope::Cutoff,
        )
    }

    fn push_linear(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.push(basis::ProofNodeKind::Linear { constraint, terms })
    }

    fn push_rounded(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.push(basis::ProofNodeKind::Rounded { constraint, terms })
    }

    fn push_unsplit(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        first_derived: Self::Ref,
        first_asm: Self::Ref,
        second_derived: Self::Ref,
        second_asm: Self::Ref,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.push(basis::ProofNodeKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        })
    }
}

impl ProofDag {
    /// Builds a [`ProofDag`] initialized with all column bounds and linear/cardinality
    /// constraints of `problem` at `active_level`.
    pub fn from_problem(
        problem: &problem::Problem,
        active_level: objective::LevelId,
    ) -> Result<Self, cert::ViprError> {
        let lvl = problem
            .objectives()
            .level(active_level)
            .ok_or(cert::ViprError::InvalidLevel(active_level))?;
        let obj = problem
            .objectives()
            .objective(lvl.objective())
            .ok_or(cert::ViprError::InvalidLevel(active_level))?;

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
                    .map_err(|_| cert::ViprError::CapacityOverflow)?;
                let rat = BigRational::from_integer(BigInt::from(lo));
                constraints.push(format_vipr::writer::Constraint::new(
                    format!("B{slot}L"),
                    format_vipr::writer::Sense::AtLeast,
                    rat.clone(),
                    Some(vec![(slot, BigRational::one())]),
                ));
                let step = derive::push_node_raw(
                    &mut nodes,
                    &mut step_scopes,
                    basis::ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
                    StepScope::Global,
                )?;
                if let Some(dst) = col_lower_axioms.get_mut(slot) {
                    *dst = Some(basis::ActiveBound::new(step, rat));
                }
            }
            if let column::Side::Finite(hi) = col_def.upper() {
                let line_idx = u64::try_from(constraints.len())
                    .map_err(|_| cert::ViprError::CapacityOverflow)?;
                let rat = BigRational::from_integer(BigInt::from(hi));
                constraints.push(format_vipr::writer::Constraint::new(
                    format!("B{slot}U"),
                    format_vipr::writer::Sense::AtMost,
                    rat.clone(),
                    Some(vec![(slot, BigRational::one())]),
                ));
                let step = derive::push_node_raw(
                    &mut nodes,
                    &mut step_scopes,
                    basis::ProofNodeKind::Axiom {
                        line_index: line_idx,
                    },
                    StepScope::Global,
                )?;
                if let Some(dst) = col_upper_axioms.get_mut(slot) {
                    *dst = Some(basis::ActiveBound::new(step, rat));
                }
            }
        }
        let bounds_count = constraints.len();

        let num_cons = problem.constraints().len();
        let mut row_lower_axioms = vec![None; num_cons];
        let mut row_upper_axioms = vec![None; num_cons];
        let mut row_eq_axioms = vec![None; num_cons];

        for (cid, con) in problem.constraints().iter() {
            let r_slot = cid.slot();
            let (terms, lo, hi): (Vec<(usize, BigRational)>, Option<i64>, Option<i64>) =
                match con.kind() {
                    constraint::ConstraintKind::Linear(lin) => {
                        let t = lin
                            .terms()
                            .iter()
                            .map(|&(c, coeff)| {
                                (c.slot(), BigRational::from_integer(BigInt::from(coeff)))
                            })
                            .collect();
                        let (l, h) = lin.range().bounds();
                        (t, l, h)
                    }
                    constraint::ConstraintKind::Cardinality(card) => {
                        let t = card
                            .columns()
                            .iter()
                            .map(|&c| (c.slot(), BigRational::one()))
                            .collect();
                        let (l, h) = card.range().bounds();
                        (t, l, h)
                    }
                    _ => continue,
                };
            match (lo, hi) {
                (Some(l), Some(u)) if l == u => {
                    let line_idx = u64::try_from(constraints.len())
                        .map_err(|_| cert::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::Equal,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = derive::push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        basis::ProofNodeKind::Axiom {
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
                        .map_err(|_| cert::ViprError::CapacityOverflow)?;
                    let rat_lo = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}L"),
                        format_vipr::writer::Sense::AtLeast,
                        rat_lo.clone(),
                        Some(terms.clone()),
                    ));
                    let step_lo = derive::push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        basis::ProofNodeKind::Axiom {
                            line_index: line_lo,
                        },
                        StepScope::Global,
                    )?;
                    if let Some(dst) = row_lower_axioms.get_mut(r_slot) {
                        *dst = Some((step_lo, rat_lo));
                    }

                    let line_hi = u64::try_from(constraints.len())
                        .map_err(|_| cert::ViprError::CapacityOverflow)?;
                    let rat_hi = BigRational::from_integer(BigInt::from(u));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}U"),
                        format_vipr::writer::Sense::AtMost,
                        rat_hi.clone(),
                        Some(terms),
                    ));
                    let step_hi = derive::push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        basis::ProofNodeKind::Axiom {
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
                        .map_err(|_| cert::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(l));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::AtLeast,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = derive::push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        basis::ProofNodeKind::Axiom {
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
                        .map_err(|_| cert::ViprError::CapacityOverflow)?;
                    let rat = BigRational::from_integer(BigInt::from(u));
                    constraints.push(format_vipr::writer::Constraint::new(
                        format!("R{r_slot}"),
                        format_vipr::writer::Sense::AtMost,
                        rat.clone(),
                        Some(terms),
                    ));
                    let step = derive::push_node_raw(
                        &mut nodes,
                        &mut step_scopes,
                        basis::ProofNodeKind::Axiom {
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
            u64::try_from(constraints.len()).map_err(|_| cert::ViprError::CapacityOverflow)?;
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

        let basis = Arc::new(basis::ProblemBasis {
            header: basis::ProblemHeader {
                vipr_problem,
                initial_con_count,
            },
            axioms: basis::ProblemAxioms {
                col_lower: col_lower_axioms,
                col_upper: col_upper_axioms,
                row_lower: row_lower_axioms,
                row_upper: row_upper_axioms,
                row_eq: row_eq_axioms,
            },
            objective: basis::ObjectiveBasis {
                terms: obj_terms,
                offset: BigRational::from_integer(BigInt::from(lvl.offset())),
                grid: obj_grid,
            },
        });

        Ok(Self {
            nodes,
            step_scopes,
            basis,
            cutoff_premises: Vec::new(),
            cached_basis: None,
        })
    }

    /// Returns the shared immutable [`basis::ProblemBasis`].
    #[must_use]
    pub const fn basis(&self) -> &Arc<basis::ProblemBasis> {
        &self.basis
    }

    pub(crate) const fn cached_basis(&self) -> Option<&basis::CachedLpBasis> {
        self.cached_basis.as_ref()
    }

    pub(crate) fn set_cached_basis(&mut self, cached: basis::CachedLpBasis) {
        self.cached_basis = Some(cached);
    }

    /// Returns the VIPR problem header.
    #[must_use]
    pub fn vipr_problem(&self) -> &format_vipr::writer::Problem {
        self.basis.vipr_problem()
    }

    /// Returns the number of initial `CON` constraints.
    #[must_use]
    pub fn initial_con_count(&self) -> u64 {
        self.basis.initial_con_count()
    }

    /// Returns the constant objective offset of the certified level.
    #[must_use]
    pub fn objective_offset(&self) -> &BigRational {
        self.basis.objective_offset()
    }

    /// Returns the verified integer grid step if the objective lies strictly on an integer grid.
    #[must_use]
    pub fn objective_grid(&self) -> Option<i128> {
        self.basis.objective_grid()
    }

    /// Returns the number of committed steps as `u32`.
    pub fn committed_len(&self) -> Result<u32, cert::ViprError> {
        u32::try_from(self.nodes.len()).map_err(|_| cert::ViprError::CapacityOverflow)
    }

    /// Returns the tightest currently active gridded cutoff `(cutoff_step, unscaled_rhs)`, if any.
    #[must_use]
    pub fn active_cutoff(&self) -> Option<(basis::ProofStepId, BigRational)> {
        self.cutoff_premises
            .last()
            .map(|p| (p.cutoff_step, p.unscaled_rhs.clone()))
    }

    /// Returns all active gridded cutoff premises awaiting terminal `uns` discharge.
    #[must_use]
    pub fn cutoff_premises(&self) -> &[basis::CutoffPremise] {
        &self.cutoff_premises
    }

    /// Returns all nodes stored in the DAG.
    #[must_use]
    pub fn nodes(&self) -> &[basis::ProofNode] {
        &self.nodes
    }

    /// Looks up a node by [`basis::ProofStepId`].
    #[must_use]
    pub fn get(&self, id: basis::ProofStepId) -> Option<&basis::ProofNode> {
        self.nodes.get(id.index())
    }

    #[must_use]
    pub(crate) fn step_scope(&self, id: basis::ProofStepId) -> Option<StepScope> {
        self.step_scopes.get(id.index()).copied()
    }

    pub(crate) fn scoped_sink(&mut self, scope: StepScope) -> DagScopedSink<'_> {
        DagScopedSink { dag: self, scope }
    }

    /// Appends a raw [`basis::ProofNodeKind`] to the DAG and returns its immutable [`basis::ProofStepId`].
    pub fn push(
        &mut self,
        kind: basis::ProofNodeKind,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        let scope = if matches!(kind, basis::ProofNodeKind::Assumption { .. }) {
            StepScope::Cutoff
        } else {
            StepScope::Global
        };
        self.push_with_scope(kind, scope)
    }

    pub(crate) fn push_with_scope(
        &mut self,
        kind: basis::ProofNodeKind,
        scope: StepScope,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        derive::push_node_raw(&mut self.nodes, &mut self.step_scopes, kind, scope)
    }

    /// Commits a rank-1 or split [`cut::Cut`] directly into immutable DAG steps independent of
    /// `CutPool` aging or eviction.
    pub fn record_cut(
        &mut self,
        cut_obj: &cut::Cut,
        active: &basis::NodeActiveBounds,
        scope: StepScope,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        let basis = Arc::clone(&self.basis);
        let mut sink = self.scoped_sink(scope);
        derive::derive_cut_with(&basis, active, cut_obj, &mut sink)
    }

    /// Introduces a local branching assumption `x_col <= val` or `x_col >= val`.
    pub fn assume_bound(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        self.assume_bound_with_scope(col, side, val, StepScope::Cutoff)
    }

    pub(crate) fn assume_bound_for(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
        owner: space_node::NodeId,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        self.assume_bound_with_scope(col, side, val, StepScope::Node(owner))
    }

    fn assume_bound_with_scope(
        &mut self,
        col: column::Id,
        side: domain::Side,
        val: i64,
        scope: StepScope,
    ) -> Result<basis::ProofStepId, cert::ViprError> {
        let sense = match side {
            domain::Side::Lower => basis::ViprSense::AtLeast,
            domain::Side::Upper => basis::ViprSense::AtMost,
        };
        self.push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    sense,
                    BigRational::from_integer(BigInt::from(val)),
                    Some(vec![(col.slot(), BigRational::one())]),
                ),
            },
            scope,
        )
    }

    /// Returns or introduces the tightest gridded cutoff assumption
    /// `c^T x <= incumbent_without_offset - grid`, strictly gated on gridded integer objectives
    /// (`objective_grid().is_some()`).
    pub fn assume_gridded_cutoff(
        &mut self,
        incumbent_with_offset: &number::Rational,
    ) -> Result<Option<(basis::ProofStepId, BigRational)>, cert::ViprError> {
        let Some(grid) = self.basis.objective_grid() else {
            return Ok(None);
        };
        let inc_no_offset = incumbent_with_offset.to_big_rational() - self.basis.objective_offset();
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
                    .objective_terms()
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };
        let below_asm = self.push_with_scope(
            basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    k_rhs.clone(),
                    scaled_terms,
                ),
            },
            StepScope::Cutoff,
        )?;
        let cutoff_step = if grid == 1 {
            below_asm
        } else {
            self.push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        unscaled_rhs.clone(),
                        None,
                    ),
                    terms: vec![(below_asm, g_rat)],
                },
                StepScope::Cutoff,
            )?
        };
        self.cutoff_premises.push(basis::CutoffPremise::new(
            below_asm,
            cutoff_step,
            k_rhs,
            unscaled_rhs.clone(),
        ));

        Ok(Some((cutoff_step, unscaled_rhs)))
    }

    /// Records a Farkas infeasibility proof leaf from `(constraint_id, multiplier)` pairs.
    pub fn derive_farkas_leaf(
        &mut self,
        problem: &problem::Problem,
        active: &basis::NodeActiveBounds,
        row_multipliers: &[(constraint::Id, number::Rational)],
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let basis = Arc::clone(&self.basis);
        let step = derive::derive_farkas_with(&basis, problem, active, row_multipliers, self)?;

        Ok(basis::ProvedClaim::Absurd(step))
    }

    /// Records an exact `Absurd` proof leaf from crossed bounds `lo > hi` on column `col_slot`.
    pub fn derive_crossed_bound_leaf(
        &mut self,
        active: &basis::NodeActiveBounds,
        col_slot: usize,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let step = derive::derive_crossed_bound_with(active, col_slot, self)?;

        Ok(basis::ProvedClaim::Absurd(step))
    }

    /// Derives an exact 1-row Farkas `Absurd` proof leaf when column bounds alone make
    /// `constraint_id` unreachable.
    pub fn derive_unreachable_row_leaf(
        &mut self,
        problem: &problem::Problem,
        active: &basis::NodeActiveBounds,
        constraint_id: constraint::Id,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let basis = Arc::clone(&self.basis);
        let step =
            derive::derive_unreachable_row_with(&basis, problem, active, constraint_id, self)?;

        Ok(basis::ProvedClaim::Absurd(step))
    }

    /// Records a dual lower-bound proof leaf `c^T x >= bound` from exact LP constraint duals.
    pub fn derive_dual_bound_leaf(
        &mut self,
        problem: &problem::Problem,
        active: &basis::NodeActiveBounds,
        row_duals: &[(constraint::Id, number::Rational)],
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let basis = Arc::clone(&self.basis);
        let (step, bound) =
            derive::derive_dual_bound_with(&basis, problem, active, row_duals, self)?;

        Ok(basis::ProvedClaim::Bound { step, bound })
    }

    /// Combines two complementary branch proofs `(below_proof, below_asm)` (`x <= b`) and
    /// `(above_proof, above_asm)` (`x >= b + 1`) via a single `uns` disjunction step.
    pub fn unsplit_branches(
        &mut self,
        below_proof: &basis::ProvedClaim,
        below_asm: basis::ProofStepId,
        above_proof: &basis::ProvedClaim,
        above_asm: basis::ProofStepId,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        let (constraint, claim_rhs) = match (below_proof, above_proof) {
            (basis::ProvedClaim::Absurd(_), basis::ProvedClaim::Absurd(_)) => {
                (basis::ViprConstraintSpec::absurd(), None)
            }
            (basis::ProvedClaim::Absurd(_), basis::ProvedClaim::Bound { bound, .. })
            | (basis::ProvedClaim::Bound { bound, .. }, basis::ProvedClaim::Absurd(_)) => (
                basis::ViprConstraintSpec::objective_at_least(bound.clone()),
                Some(bound.clone()),
            ),
            (
                basis::ProvedClaim::Bound { bound: b1, .. },
                basis::ProvedClaim::Bound { bound: b2, .. },
            ) => {
                let weaker = b1.min(b2).clone();
                (
                    basis::ViprConstraintSpec::objective_at_least(weaker.clone()),
                    Some(weaker),
                )
            }
        };

        let step = self.push(basis::ProofNodeKind::Unsplit {
            constraint,
            first_derived: below_proof.step(),
            first_asm: below_asm,
            second_derived: above_proof.step(),
            second_asm: above_asm,
        })?;

        Ok(match claim_rhs {
            Some(bound) => basis::ProvedClaim::Bound { step, bound },
            None => basis::ProvedClaim::Absurd(step),
        })
    }

    /// Discharges every active gridded cutoff premise `c^T x <= U - g` against `c^T x >= U` via
    /// `uns`, yielding an assumption-free objective lower bound cleanly across all stop outcomes.
    pub fn discharge_cutoff(
        &mut self,
        mut proved: basis::ProvedClaim,
        _incumbent_with_offset: &number::Rational,
    ) -> Result<basis::ProvedClaim, cert::ViprError> {
        if self.cutoff_premises.is_empty() {
            return Ok(proved);
        }
        let Some(grid) = self.basis.objective_grid() else {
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
                    .objective_terms()
                    .iter()
                    .map(|(col, coeff)| (*col, coeff * &inv_g))
                    .collect::<Vec<_>>(),
            )
        };

        for premise in premises.into_iter().rev() {
            let above_k = &premise.k_rhs + BigRational::one();
            let above_rhs = &above_k * &g_rat;
            let above_asm = self.push(basis::ProofNodeKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    above_k,
                    scaled_terms.clone(),
                ),
            })?;
            let above_derived = if grid == 1 {
                above_asm
            } else {
                self.push(basis::ProofNodeKind::Linear {
                    constraint: basis::ViprConstraintSpec::objective_at_least(above_rhs.clone()),
                    terms: vec![(above_asm, g_rat.clone())],
                })?
            };

            let final_rhs = match &proved {
                basis::ProvedClaim::Absurd(_) => above_rhs,
                basis::ProvedClaim::Bound { bound, .. } => bound.min(&above_rhs).clone(),
            };

            let step = self.push(basis::ProofNodeKind::Unsplit {
                constraint: basis::ViprConstraintSpec::objective_at_least(final_rhs.clone()),
                first_derived: proved.step(),
                first_asm: premise.below_asm,
                second_derived: above_derived,
                second_asm: above_asm,
            })?;

            proved = basis::ProvedClaim::Bound {
                step,
                bound: final_rhs,
            };
        }

        Ok(proved)
    }
}
