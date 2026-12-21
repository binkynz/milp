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

mod init;

use std::sync::Arc;

use num_traits::{One as _, Zero as _};

use milp_core::domain;
use milp_core::problem::{self, column, constraint};
use milp_core::space::node as space_node;
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_model::kernel::cut;

use crate::{self as cert, basis, derive, remap};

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
pub(crate) struct DagScopedSink<'a> {
    dag: &'a mut ProofDag,
    scope: StepScope,
}

impl DagScopedSink<'_> {
    fn resolve_linear_scope(
        &self,
        terms: &[(basis::ProofStepId, num_rational::BigRational)],
    ) -> Result<StepScope, cert::ViprError> {
        if self.scope != StepScope::Global {
            return Ok(self.scope);
        }
        let mut scope = StepScope::Global;
        for (dep, mult) in terms {
            if mult.is_zero() {
                continue;
            }
            match self
                .dag
                .step_scope(*dep)
                .ok_or(cert::ViprError::UnknownReference)?
            {
                StepScope::Global => {}
                StepScope::Cutoff => scope = StepScope::Cutoff,
                StepScope::Node(_) => {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "global step cannot reference node-scoped step",
                    ));
                }
            }
        }
        Ok(scope)
    }

    fn resolve_unsplit_scope(
        &self,
        first_derived: basis::ProofStepId,
        first_asm: basis::ProofStepId,
        second_derived: basis::ProofStepId,
        second_asm: basis::ProofStepId,
    ) -> Result<StepScope, cert::ViprError> {
        if self.scope != StepScope::Global {
            return Ok(self.scope);
        }
        let mut all_global = true;
        for dep in [first_derived, first_asm, second_derived, second_asm] {
            match self
                .dag
                .step_scope(dep)
                .ok_or(cert::ViprError::UnknownReference)?
            {
                StepScope::Global => {}
                StepScope::Cutoff => all_global = false,
                StepScope::Node(_) => {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "global unsplit cannot reference node-scoped step",
                    ));
                }
            }
        }
        if !all_global {
            remap::verify_global_unsplit_discharge(
                self.dag,
                first_derived,
                first_asm,
                second_derived,
                second_asm,
            )?;
        }
        Ok(StepScope::Global)
    }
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
        let scope = if self.scope == StepScope::Global {
            StepScope::Cutoff
        } else {
            self.scope
        };
        self.dag
            .push_with_scope(basis::ProofNodeKind::Assumption { constraint }, scope)
    }

    fn push_linear(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.resolve_linear_scope(&terms)?;
        self.dag
            .push_with_scope(basis::ProofNodeKind::Linear { constraint, terms }, scope)
    }

    fn push_rounded(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.resolve_linear_scope(&terms)?;
        self.dag
            .push_with_scope(basis::ProofNodeKind::Rounded { constraint, terms }, scope)
    }

    fn push_unsplit(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        first_derived: Self::Ref,
        first_asm: Self::Ref,
        second_derived: Self::Ref,
        second_asm: Self::Ref,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope =
            self.resolve_unsplit_scope(first_derived, first_asm, second_derived, second_asm)?;
        self.dag.push_with_scope(
            basis::ProofNodeKind::Unsplit {
                constraint,
                first_derived,
                first_asm,
                second_derived,
                second_asm,
            },
            scope,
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
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        self.push(basis::ProofNodeKind::Linear { constraint, terms })
    }

    fn push_rounded(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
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
    pub(crate) fn vipr_problem(&self) -> &format_vipr::writer::Problem {
        self.basis.vipr_problem()
    }

    /// Returns the number of initial `CON` constraints.
    #[must_use]
    pub(crate) fn initial_con_count(&self) -> u64 {
        self.basis.initial_con_count()
    }

    /// Returns the constant objective offset of the certified level.
    #[must_use]
    pub fn objective_offset(&self) -> &num_rational::BigRational {
        self.basis.objective_offset()
    }

    /// Returns the verified integer grid step if the objective lies strictly on an integer grid.
    #[must_use]
    pub fn objective_grid(&self) -> Option<i128> {
        self.basis.objective_grid()
    }

    /// Returns the number of committed steps as `u32`.
    pub(crate) fn committed_len(&self) -> Result<u32, cert::ViprError> {
        u32::try_from(self.nodes.len()).map_err(|_| cert::ViprError::CapacityOverflow)
    }

    /// Returns the tightest currently active gridded cutoff `(cutoff_step, unscaled_rhs)`, if any.
    #[must_use]
    pub(crate) fn active_cutoff(&self) -> Option<(basis::ProofStepId, num_rational::BigRational)> {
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
    pub(crate) fn nodes(&self) -> &[basis::ProofNode] {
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
    pub(crate) fn push(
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

    pub(crate) fn truncate(&mut self, len: usize) {
        self.nodes.truncate(len);
        self.step_scopes.truncate(len);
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
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(val)),
                    Some(vec![(col.slot(), num_rational::BigRational::one())]),
                ),
            },
            scope,
        )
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
    pub(crate) fn unsplit_branches(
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
}
