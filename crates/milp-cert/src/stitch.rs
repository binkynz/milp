//! Immutable epoch proof snapshots and worker-local VIPR fragment builders.
//!
//! Each worker records assumptions, local cutting planes, Farkas rays, and dual bounds against its
//! local index space `(0..local_steps)` and the committed epoch prefix `(0..committed_len)`,
//! ensuring complete independence from peer workers and `CutPool` eviction prior to barrier
//! stitching.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::problem::column;
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_model::kernel::cut;

use crate::{self as cert, basis, dag, derive};

/// Dense zero-based step identifier scoped locally to one [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalStepId(pub usize);

impl LocalStepId {
    /// Returns the underlying dense step slot inside the worker fragment.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0
    }
}

/// Step reference valid inside a worker fragment: either an immutable committed global step or a
/// prior step within the same worker fragment.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FragStepRef {
    /// Step already committed in the global DAG prefix (`< committed_len`).
    Global(basis::ProofStepId),
    /// Step locally appended earlier inside this worker's fragment.
    Local(LocalStepId),
}

/// Operation kind stored inside one step of a [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragStepKind {
    /// Local assumption (`asm`) scoped to one branch node or cut split arm.
    Assumption {
        /// Assumed linear constraint.
        constraint: basis::ViprConstraintSpec,
        /// Search scope owning this assumption.
        scope: dag::StepScope,
    },
    /// Non-negative linear combination (`lin`) of global prefix and prior local steps.
    Linear {
        /// Derived constraint.
        constraint: basis::ViprConstraintSpec,
        /// Positive linear combination terms.
        terms: Vec<(FragStepRef, num_rational::BigRational)>,
    },
    /// Chvátal-Gomory rounded linear combination (`rnd`).
    Rounded {
        /// Derived rounded constraint.
        constraint: basis::ViprConstraintSpec,
        /// Linear combination terms prior to rounding.
        terms: Vec<(FragStepRef, num_rational::BigRational)>,
    },
    /// Disjunction elimination (`uns`) uniting two complementary assumption consequences.
    Unsplit {
        /// Discharged consequence constraint.
        constraint: basis::ViprConstraintSpec,
        /// Consequence on arm 0.
        first_derived: FragStepRef,
        /// Assumption discharged on arm 0.
        first_asm: FragStepRef,
        /// Consequence on arm 1.
        second_derived: FragStepRef,
        /// Assumption discharged on arm 1.
        second_asm: FragStepRef,
    },
}

/// Single step recorded in a worker-local VIPR fragment paired with its owning [`dag::StepScope`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragStep {
    /// Justification kind for this step.
    pub kind: FragStepKind,
    /// Step scope preserved upon remapping into [`dag::ProofDag`].
    pub scope: dag::StepScope,
}

/// Terminal leaf claim derived inside a worker fragment prior to barrier remapping.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragProvedClaim {
    /// Leaf proved exact infeasibility (`0 >= positive`).
    Absurd(FragStepRef),
    /// Leaf proved exact objective lower bound `c^T x >= bound`.
    Bound {
        /// Local or global step proving `c^T x >= bound`.
        step: FragStepRef,
        /// Proven exact rational objective lower bound.
        bound: num_rational::BigRational,
    },
}

/// Worker-local copy of active lower and upper column bounds supporting `FragStepRef` steps.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentActiveBounds {
    /// Tightest lower bound per column slot.
    pub lower: Vec<Option<(FragStepRef, num_rational::BigRational)>>,
    /// Tightest upper bound per column slot.
    pub upper: Vec<Option<(FragStepRef, num_rational::BigRational)>>,
}

impl FragmentActiveBounds {
    /// Lifts global [`basis::NodeActiveBounds`] into fragment-compatible bound entries.
    #[must_use]
    pub fn from_node_bounds(node_bounds: &basis::NodeActiveBounds) -> Self {
        Self {
            lower: node_bounds
                .lower
                .iter()
                .map(|o| {
                    o.as_ref()
                        .map(|b| (FragStepRef::Global(b.step), b.value.clone()))
                })
                .collect(),
            upper: node_bounds
                .upper
                .iter()
                .map(|o| {
                    o.as_ref()
                        .map(|b| (FragStepRef::Global(b.step), b.value.clone()))
                })
                .collect(),
        }
    }

    /// Tightens column `col` on `side` with fragment step `step` at integer `value` if stronger.
    pub fn tighten(&mut self, col: column::Id, side: domain::Side, step: FragStepRef, value: i64) {
        let rat = num_rational::BigRational::from_integer(num_bigint::BigInt::from(value));
        match side {
            domain::Side::Lower => {
                if let Some(slot) = self.lower.get_mut(col.slot()) {
                    let tighter = slot.as_ref().is_none_or(|(_, cur)| rat > *cur);
                    if tighter {
                        *slot = Some((step, rat));
                    }
                }
            }
            domain::Side::Upper => {
                if let Some(slot) = self.upper.get_mut(col.slot()) {
                    let tighter = slot.as_ref().is_none_or(|(_, cur)| rat < *cur);
                    if tighter {
                        *slot = Some((step, rat));
                    }
                }
            }
        }
    }
}

impl basis::BoundTable<FragStepRef> for FragmentActiveBounds {
    fn col_count(&self) -> usize {
        self.lower.len().min(self.upper.len())
    }

    fn lower_bound(&self, col: column::Id) -> Option<(FragStepRef, &num_rational::BigRational)> {
        self.lower
            .get(col.slot())
            .and_then(|o| o.as_ref())
            .map(|(r, v)| (*r, v))
    }

    fn upper_bound(&self, col: column::Id) -> Option<(FragStepRef, &num_rational::BigRational)> {
        self.upper
            .get(col.slot())
            .and_then(|o| o.as_ref())
            .map(|(r, v)| (*r, v))
    }
}

/// Tree node structural update produced by a worker inside its epoch fragment.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragBranchRecord {
    /// Immediate parent tree node, or `None` for root updates.
    pub parent: Option<space_node::NodeId>,
    /// Local assumption step binding this branch node to its parent constraint.
    pub asm_step: Option<FragStepRef>,
    /// Binary child nodes opened during this worker's epoch, if branched.
    pub children: Option<[(space_node::NodeId, domain::Side); 2]>,
    /// Exact leaf claim derived at this node, if closed locally.
    pub leaf_claim: Option<FragProvedClaim>,
    /// Column bounds active at this search node.
    pub active_bounds: FragmentActiveBounds,
}

/// Read-only snapshot distributed to workers at the start of each parallel deterministic epoch.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprEpochSnapshot {
    basis: Arc<basis::ProblemBasis>,
    committed_len: u32,
    active_cutoff: Option<(basis::ProofStepId, num_rational::BigRational)>,
    task_bounds: BTreeMap<clock::WorkerId, basis::NodeActiveBounds>,
}

impl ViprEpochSnapshot {
    /// Creates an epoch snapshot carrying committed global prefix bounds for `task_bounds`.
    #[must_use]
    pub const fn new(
        basis: Arc<basis::ProblemBasis>,
        committed_len: u32,
        active_cutoff: Option<(basis::ProofStepId, num_rational::BigRational)>,
        task_bounds: BTreeMap<clock::WorkerId, basis::NodeActiveBounds>,
    ) -> Self {
        Self {
            basis,
            committed_len,
            active_cutoff,
            task_bounds,
        }
    }

    /// Returns the immutable problem axioms and objective metadata.
    #[must_use]
    pub const fn basis(&self) -> &Arc<basis::ProblemBasis> {
        &self.basis
    }

    /// Returns the length of the committed global DAG prefix at snapshot time.
    #[must_use]
    pub const fn committed_len(&self) -> u32 {
        self.committed_len
    }

    /// Returns the active cutoff `(step, unscaled_rhs)` if an incumbent was active at snapshot.
    #[must_use]
    pub fn active_cutoff(&self) -> Option<(basis::ProofStepId, &num_rational::BigRational)> {
        self.active_cutoff.as_ref().map(|(s, r)| (*s, r))
    }

    /// Looks up the initial active column bounds assigned to `worker`, if seeded at snapshot.
    #[must_use]
    pub fn bounds_for_worker(&self, worker: clock::WorkerId) -> Option<&basis::NodeActiveBounds> {
        self.task_bounds.get(&worker)
    }

    /// Spawns a fresh worker-local [`FragmentBuilder`] seeded with `worker`'s root `node_id`.
    #[must_use]
    pub fn start_builder(
        &self,
        worker: clock::WorkerId,
        node_id: Option<space_node::NodeId>,
    ) -> FragmentBuilder {
        let mut tree_nodes = BTreeMap::new();
        if let Some(nid) = node_id {
            let bounds = self
                .task_bounds
                .get(&worker)
                .map(FragmentActiveBounds::from_node_bounds)
                .unwrap_or_else(|| {
                    FragmentActiveBounds::from_node_bounds(&basis::NodeActiveBounds::from_basis(
                        &self.basis,
                    ))
                });
            tree_nodes.insert(
                nid,
                FragBranchRecord {
                    parent: None,
                    asm_step: None,
                    children: None,
                    leaf_claim: None,
                    active_bounds: bounds,
                },
            );
        }

        let initial_scope = match node_id {
            Some(nid) => dag::StepScope::Node(nid),
            None => dag::StepScope::Cutoff,
        };

        FragmentBuilder {
            worker,
            basis: Arc::clone(&self.basis),
            committed_len: self.committed_len,
            active_cutoff: self.active_cutoff.clone(),
            nodes: Vec::new(),
            tree_nodes,
            current_scope: initial_scope,
        }
    }
}

/// Self-contained worker proof output merged deterministically at the epoch barrier.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerProofFragment {
    pub(crate) worker: clock::WorkerId,
    pub(crate) committed_len: u32,
    pub(crate) nodes: Vec<FragStep>,
    pub(crate) tree_nodes: BTreeMap<space_node::NodeId, FragBranchRecord>,
}

impl WorkerProofFragment {
    /// Worker identifier owning this fragment.
    #[must_use]
    pub const fn worker(&self) -> clock::WorkerId {
        self.worker
    }

    /// Committed global DAG prefix length observed by this worker.
    #[must_use]
    pub const fn committed_len(&self) -> u32 {
        self.committed_len
    }

    /// Steps recorded locally inside this fragment.
    #[must_use]
    pub fn nodes(&self) -> &[FragStep] {
        &self.nodes
    }

    /// Search-tree records opened or closed by this worker.
    #[must_use]
    pub const fn tree_nodes(&self) -> &BTreeMap<space_node::NodeId, FragBranchRecord> {
        &self.tree_nodes
    }
}

/// Worker-local builder accumulating VIPR derivations into an isolated [`WorkerProofFragment`].
#[derive(Clone, Debug)]
pub struct FragmentBuilder {
    worker: clock::WorkerId,
    basis: Arc<basis::ProblemBasis>,
    committed_len: u32,
    active_cutoff: Option<(basis::ProofStepId, num_rational::BigRational)>,
    nodes: Vec<FragStep>,
    tree_nodes: BTreeMap<space_node::NodeId, FragBranchRecord>,
    current_scope: dag::StepScope,
}

impl FragmentBuilder {
    /// Returns the worker identity for this builder.
    #[must_use]
    pub const fn worker(&self) -> clock::WorkerId {
        self.worker
    }

    /// Returns the immutable problem basis shared across workers.
    #[must_use]
    pub const fn basis(&self) -> &Arc<basis::ProblemBasis> {
        &self.basis
    }

    /// Returns the active global cutoff step at snapshot time, if present.
    #[must_use]
    pub fn active_cutoff(&self) -> Option<(basis::ProofStepId, &num_rational::BigRational)> {
        self.active_cutoff.as_ref().map(|(s, r)| (*s, r))
    }

    /// Sets the active derivation ownership scope for subsequently pushed steps.
    pub fn set_scope(&mut self, scope: dag::StepScope) {
        self.current_scope = scope;
    }

    /// Borrows the current active column bounds recorded for `node_id`.
    #[must_use]
    pub fn node_bounds(&self, node_id: space_node::NodeId) -> Option<&FragmentActiveBounds> {
        self.tree_nodes.get(&node_id).map(|rec| &rec.active_bounds)
    }

    /// Commits a rank-1 or split [`cut::Cut`] directly into this fragment independent of
    /// `CutPool` aging or eviction.
    pub fn record_cut(
        &mut self,
        node_id: space_node::NodeId,
        cut_obj: &cut::Cut,
    ) -> Result<FragStepRef, cert::ViprError> {
        let active = self
            .tree_nodes
            .get(&node_id)
            .map(|r| r.active_bounds.clone())
            .ok_or(cert::ViprError::UnknownReference)?;
        let basis = Arc::clone(&self.basis);
        let prev = self.current_scope;
        self.current_scope = dag::StepScope::Node(node_id);
        let res = derive::derive_cut_with(&basis, &active, cut_obj, self);
        self.current_scope = prev;

        res
    }

    /// Opens a two-way integer branch `(left <= floor)` vs `(right >= floor + 1)` under `parent`.
    pub fn open_branch(
        &mut self,
        parent: space_node::NodeId,
        col: column::Id,
        floor: i64,
        left_child: space_node::NodeId,
        right_child: space_node::NodeId,
    ) -> Result<(), cert::ViprError> {
        if left_child == right_child || left_child == parent || right_child == parent {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "branch children must be distinct from each other and parent",
            ));
        }
        if self.tree_nodes.contains_key(&left_child) || self.tree_nodes.contains_key(&right_child) {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "branch child node already exists in fragment",
            ));
        }
        let parent_bounds = {
            let parent_rec = self
                .tree_nodes
                .get(&parent)
                .ok_or(cert::ViprError::UnknownReference)?;
            if parent_rec.children.is_some() || parent_rec.leaf_claim.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "cannot branch an already-branched or closed node",
                ));
            }
            parent_rec.active_bounds.clone()
        };

        let ceil_val = floor
            .checked_add(1)
            .ok_or(cert::ViprError::CapacityOverflow)?;

        let left_asm = self.push_raw(
            FragStepKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtMost,
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(floor)),
                    Some(vec![(
                        col,
                        num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)),
                    )]),
                ),
                scope: dag::StepScope::Node(left_child),
            },
            dag::StepScope::Node(left_child),
        )?;
        let mut left_bounds = parent_bounds.clone();
        left_bounds.tighten(col, domain::Side::Upper, left_asm, floor);

        let right_asm = self.push_raw(
            FragStepKind::Assumption {
                constraint: basis::ViprConstraintSpec::new(
                    basis::ViprSense::AtLeast,
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(ceil_val)),
                    Some(vec![(
                        col,
                        num_rational::BigRational::from_integer(num_bigint::BigInt::from(1)),
                    )]),
                ),
                scope: dag::StepScope::Node(right_child),
            },
            dag::StepScope::Node(right_child),
        )?;
        let mut right_bounds = parent_bounds;
        right_bounds.tighten(col, domain::Side::Lower, right_asm, ceil_val);

        if let Some(p_rec) = self.tree_nodes.get_mut(&parent) {
            p_rec.children = Some([
                (left_child, domain::Side::Upper),
                (right_child, domain::Side::Lower),
            ]);
        }

        self.tree_nodes.insert(
            left_child,
            FragBranchRecord {
                parent: Some(parent),
                asm_step: Some(left_asm),
                children: None,
                leaf_claim: None,
                active_bounds: left_bounds,
            },
        );
        self.tree_nodes.insert(
            right_child,
            FragBranchRecord {
                parent: Some(parent),
                asm_step: Some(right_asm),
                children: None,
                leaf_claim: None,
                active_bounds: right_bounds,
            },
        );

        Ok(())
    }

    /// Attaches a derived [`FragProvedClaim`] to closed tree node `node_id`.
    pub fn set_leaf_claim(
        &mut self,
        node_id: space_node::NodeId,
        claim: FragProvedClaim,
    ) -> Result<(), cert::ViprError> {
        let Some(rec) = self.tree_nodes.get_mut(&node_id) else {
            return Err(cert::ViprError::UnknownReference);
        };
        if rec.children.is_some() || rec.leaf_claim.is_some() {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "cannot set leaf claim on an already-branched or closed node",
            ));
        }
        rec.leaf_claim = Some(claim);

        Ok(())
    }

    /// Consumes this builder into a finished immutable [`WorkerProofFragment`].
    #[must_use]
    pub fn finish(self) -> WorkerProofFragment {
        WorkerProofFragment {
            worker: self.worker,
            committed_len: self.committed_len,
            nodes: self.nodes,
            tree_nodes: self.tree_nodes,
        }
    }

    fn push_raw(
        &mut self,
        kind: FragStepKind,
        scope: dag::StepScope,
    ) -> Result<FragStepRef, cert::ViprError> {
        let idx = self.nodes.len();
        self.nodes.push(FragStep { kind, scope });

        Ok(FragStepRef::Local(LocalStepId(idx)))
    }
}

impl basis::ProofSink for FragmentBuilder {
    type Ref = FragStepRef;

    fn global_ref(id: basis::ProofStepId) -> Self::Ref {
        FragStepRef::Global(id)
    }

    fn push_assumption(
        &mut self,
        constraint: basis::ViprConstraintSpec,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.current_scope;
        self.push_raw(FragStepKind::Assumption { constraint, scope }, scope)
    }

    fn push_linear(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.current_scope;
        self.push_raw(FragStepKind::Linear { constraint, terms }, scope)
    }

    fn push_rounded(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        terms: Vec<(Self::Ref, num_rational::BigRational)>,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.current_scope;
        self.push_raw(FragStepKind::Rounded { constraint, terms }, scope)
    }

    fn push_unsplit(
        &mut self,
        constraint: basis::ViprConstraintSpec,
        first_derived: Self::Ref,
        first_asm: Self::Ref,
        second_derived: Self::Ref,
        second_asm: Self::Ref,
    ) -> Result<Self::Ref, cert::ViprError> {
        let scope = self.current_scope;
        self.push_raw(
            FragStepKind::Unsplit {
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
