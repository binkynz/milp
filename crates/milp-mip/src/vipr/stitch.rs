//! Worker-local immutable VIPR 1.0 proof fragments and canonical epoch-barrier stitching.
//!
//! Each parallel worker independently constructs a [`WorkerProofFragment`] referencing only
//! problem axioms, global steps committed prior to the current epoch in [`ViprEpochSnapshot`],
//! active ancestor/cutoff assumptions, and strictly earlier steps inside the same fragment. At
//! the epoch barrier, [`vipr::ViprRecorder::stitch_fragments`] validates acyclicity and ancestor ownership and
//! remaps all fragments in ascending [`milp_core::clock::WorkerId`] order into the global
//! immutable [`dag::ProofDag`], independent of intra-epoch thread scheduling or `CutPool` eviction.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Kevin K. H. Cheung, Ambros Gleixner, Daniel E. Steffy (2017). Verifying integer programming
//!   results. In Integer Programming and Combinatorial Optimization (IPCO 2017), LNCS 10328,
//!   Springer, pp. 148-160.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;

use milp_core::model::column;
use milp_core::{clock, domain};

use crate::search::node_store;
use crate::vipr::{self, dag};

/// Zero-based step handle local to one [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalStepId(u32);

impl LocalStepId {
    /// Creates a [`LocalStepId`] from its zero-based slot within a fragment.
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

/// Proof-step reference used inside a [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepRef {
    /// Step committed into the global [`dag::ProofDag`] before the current epoch began.
    Global(dag::ProofStepId),
    /// Strictly earlier step inside the same [`WorkerProofFragment`].
    Local(LocalStepId),
}

/// Ownership scope recorded on each [`FragmentStep`] for barrier validation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepOwner {
    /// Step applies globally across the search tree.
    Global,
    /// Step is scoped to a specific search-tree node (or its newly spawned branch child).
    Node(node_store::NodeId),
}

/// Justification kind for one worker-local step inside a [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalNodeKind {
    /// Local branching or cutoff assumption (`asm`).
    Assumption {
        /// Assumed linear inequality.
        constraint: dag::ViprConstraintSpec,
    },
    /// Non-negative linear combination (`lin`) of earlier steps.
    Linear {
        /// Derived linear inequality.
        constraint: dag::ViprConstraintSpec,
        /// `(premise_ref, multiplier)` pairs.
        terms: Vec<(StepRef, BigRational)>,
    },
    /// Chvátal-Gomory rounded linear combination (`rnd`) of earlier steps.
    Rounded {
        /// Rounded integer-coefficient inequality.
        constraint: dag::ViprConstraintSpec,
        /// `(premise_ref, multiplier)` pairs.
        terms: Vec<(StepRef, BigRational)>,
    },
    /// Complementary disjunction discharge (`uns`) uniting two branch proofs.
    Unsplit {
        /// Weakest implied inequality valid across both branches.
        constraint: dag::ViprConstraintSpec,
        /// Proof line derived under `first_asm`.
        first_derived: StepRef,
        /// First branch assumption step.
        first_asm: StepRef,
        /// Proof line derived under `second_asm`.
        second_derived: StepRef,
        /// Second branch assumption step.
        second_asm: StepRef,
    },
}

/// One immutable derivation step recorded locally by a worker during an epoch.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentStep {
    /// Local zero-based handle within the owning [`WorkerProofFragment`].
    pub id: LocalStepId,
    /// Ownership scope validated at epoch-barrier stitching.
    pub owner: StepOwner,
    /// Justification and constraint specification.
    pub kind: LocalNodeKind,
}

impl FragmentStep {
    /// Creates a [`FragmentStep`].
    #[must_use]
    pub const fn new(id: LocalStepId, owner: StepOwner, kind: LocalNodeKind) -> Self {
        Self { id, owner, kind }
    }
}

/// Leaf proof outcome recorded inside a [`WorkerProofFragment`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalClaim {
    /// Proved a contradiction `0 >= margin` (`margin > 0`).
    Absurd(StepRef),
    /// Proved an objective lower bound `c^T x >= bound` (without constant offset).
    Bound {
        /// Step deriving the objective bound.
        step: StepRef,
        /// Exact rational objective lower bound (without constant offset).
        bound: BigRational,
    },
}

impl LocalClaim {
    /// Returns the underlying [`StepRef`].
    #[must_use]
    pub const fn step(&self) -> StepRef {
        match self {
            Self::Absurd(step) | Self::Bound { step, .. } => *step,
        }
    }
}

/// Search-tree topology or leaf-claim event recorded by a worker during an epoch.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragmentEvent {
    /// Binary split of `parent_id` into `down_id` (`col <= below`) and `up_id` (`col >= below + 1`).
    Branch {
        /// Parent node that branched.
        parent_id: node_store::NodeId,
        /// Branching column identifier.
        col: column::Id,
        /// Upper bound installed on the downward child.
        below: i64,
        /// Downward child node identifier.
        down_id: node_store::NodeId,
        /// Local assumption step `col <= below`.
        down_asm: LocalStepId,
        /// Upward child node identifier.
        up_id: node_store::NodeId,
        /// Local assumption step `col >= below + 1`.
        up_asm: LocalStepId,
    },
    /// Exact leaf claim attached to `node_id`.
    LeafClaim {
        /// Leaf node identifier.
        node_id: node_store::NodeId,
        /// Proved leaf claim using local or prior global steps.
        claim: LocalClaim,
    },
}

/// Per-column active lower and upper bounds using [`StepRef`] handles inside a worker epoch.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentActiveBounds {
    /// Active lower bounds `(step, value)` per column slot.
    pub lower: Vec<Option<(StepRef, BigRational)>>,
    /// Active upper bounds `(step, value)` per column slot.
    pub upper: Vec<Option<(StepRef, BigRational)>>,
}

impl FragmentActiveBounds {
    /// Lifts committed global [`dag::NodeActiveBounds`] into [`FragmentActiveBounds`].
    #[must_use]
    pub fn from_global(global: &dag::NodeActiveBounds) -> Self {
        Self {
            lower: global
                .lower
                .iter()
                .map(|opt| {
                    opt.as_ref()
                        .map(|b| (StepRef::Global(b.step), b.value.clone()))
                })
                .collect(),
            upper: global
                .upper
                .iter()
                .map(|opt| {
                    opt.as_ref()
                        .map(|b| (StepRef::Global(b.step), b.value.clone()))
                })
                .collect(),
        }
    }

    /// Tightens column `col` on `side` with step `step` at integer `value`.
    pub fn tighten(&mut self, col: usize, side: domain::Side, step: StepRef, value: i64) {
        let rat = BigRational::from_integer(BigInt::from(value));
        match side {
            domain::Side::Lower => {
                if let Some(slot) = self.lower.get_mut(col) {
                    let tighter = slot.as_ref().is_none_or(|(_, cur)| rat > *cur);
                    if tighter {
                        *slot = Some((step, rat));
                    }
                }
            }
            domain::Side::Upper => {
                if let Some(slot) = self.upper.get_mut(col) {
                    let tighter = slot.as_ref().is_none_or(|(_, cur)| rat < *cur);
                    if tighter {
                        *slot = Some((step, rat));
                    }
                }
            }
        }
    }
}

impl dag::BoundTable<StepRef> for FragmentActiveBounds {
    fn col_count(&self) -> usize {
        self.lower.len().min(self.upper.len())
    }

    fn lower_bound(&self, col_slot: usize) -> Option<(StepRef, &BigRational)> {
        self.lower
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|(s, v)| (*s, v))
    }

    fn upper_bound(&self, col_slot: usize) -> Option<(StepRef, &BigRational)> {
        self.upper
            .get(col_slot)
            .and_then(|o| o.as_ref())
            .map(|(s, v)| (*s, v))
    }
}

/// Immutable read-only epoch VIPR snapshot passed into worker tasks (`Send + Sync`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ViprEpochSnapshot {
    basis: Arc<dag::ProblemBasis>,
    committed_len: u32,
    cutoff_premise: Option<(dag::ProofStepId, BigRational)>,
    task_bounds: Vec<Option<dag::NodeActiveBounds>>,
}

impl ViprEpochSnapshot {
    /// Creates an immutable [`ViprEpochSnapshot`] for one epoch barrier.
    #[must_use]
    pub const fn new(
        basis: Arc<dag::ProblemBasis>,
        committed_len: u32,
        cutoff_premise: Option<(dag::ProofStepId, BigRational)>,
        task_bounds: Vec<Option<dag::NodeActiveBounds>>,
    ) -> Self {
        Self {
            basis,
            committed_len,
            cutoff_premise,
            task_bounds,
        }
    }

    /// Returns the shared immutable [`dag::ProblemBasis`].
    #[must_use]
    pub const fn basis(&self) -> &Arc<dag::ProblemBasis> {
        &self.basis
    }

    /// Returns the global [`dag::ProofDag`] length committed before this epoch began.
    #[must_use]
    pub const fn committed_len(&self) -> u32 {
        self.committed_len
    }

    /// Returns the active gridded cutoff `(cutoff_step, unscaled_rhs)` if installed.
    #[must_use]
    pub const fn cutoff(&self) -> Option<&(dag::ProofStepId, BigRational)> {
        self.cutoff_premise.as_ref()
    }

    /// Returns the active column bounds assigned to `worker_id` for this epoch, if any.
    #[must_use]
    pub fn task_bounds(&self, worker_id: clock::WorkerId) -> Option<&dag::NodeActiveBounds> {
        self.task_bounds
            .get(worker_id.index())
            .and_then(|opt| opt.as_ref())
    }
}

/// Worker-local immutable proof fragment recorded independently during one epoch (`Send`).
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct WorkerProofFragment {
    /// Logical worker that recorded this fragment.
    pub worker: clock::WorkerId,
    /// Ordered local proof steps appended during the epoch.
    pub steps: Vec<FragmentStep>,
    /// Ordered tree-branch and leaf-claim events recorded during the epoch.
    pub events: Vec<FragmentEvent>,
}

impl WorkerProofFragment {
    /// Creates an empty [`WorkerProofFragment`] for `worker`.
    #[must_use]
    pub const fn new(worker: clock::WorkerId) -> Self {
        Self {
            worker,
            steps: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Returns `true` when neither steps nor events were recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.events.is_empty()
    }

    /// Appends a [`LocalNodeKind`] step owned by `owner` and returns its [`LocalStepId`].
    pub fn push_step(
        &mut self,
        owner: StepOwner,
        kind: LocalNodeKind,
    ) -> Result<LocalStepId, vipr::ViprError> {
        let slot =
            u32::try_from(self.steps.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;
        let id = LocalStepId::new(slot);
        self.steps.push(FragmentStep::new(id, owner, kind));

        Ok(id)
    }

    /// Records a binary split of `parent_id` into `down_id` (`col <= below`) and
    /// `up_id` (`col >= below + 1`), emitting both local `asm` steps.
    pub fn record_branch(
        &mut self,
        parent_id: node_store::NodeId,
        col: column::Id,
        below: i64,
        down_id: node_store::NodeId,
        up_id: node_store::NodeId,
    ) -> Result<(LocalStepId, LocalStepId), vipr::ViprError> {
        let up_val = below
            .checked_add(1)
            .ok_or(vipr::ViprError::CapacityOverflow)?;
        let down_asm = self.push_step(
            StepOwner::Node(down_id),
            LocalNodeKind::Assumption {
                constraint: dag::ViprConstraintSpec::new(
                    dag::ViprSense::AtMost,
                    BigRational::from_integer(BigInt::from(below)),
                    Some(vec![(col.slot(), BigRational::one())]),
                ),
            },
        )?;
        let up_asm = self.push_step(
            StepOwner::Node(up_id),
            LocalNodeKind::Assumption {
                constraint: dag::ViprConstraintSpec::new(
                    dag::ViprSense::AtLeast,
                    BigRational::from_integer(BigInt::from(up_val)),
                    Some(vec![(col.slot(), BigRational::one())]),
                ),
            },
        )?;
        self.events.push(FragmentEvent::Branch {
            parent_id,
            col,
            below,
            down_id,
            down_asm,
            up_id,
            up_asm,
        });

        Ok((down_asm, up_asm))
    }

    /// Records a binary split and returns tightened [`FragmentActiveBounds`] for both children.
    pub fn record_branch_with_bounds(
        &mut self,
        parent_id: node_store::NodeId,
        col: column::Id,
        below: i64,
        down_id: node_store::NodeId,
        up_id: node_store::NodeId,
        parent_bounds: &FragmentActiveBounds,
    ) -> Result<(FragmentActiveBounds, FragmentActiveBounds), vipr::ViprError> {
        let up_val = below
            .checked_add(1)
            .ok_or(vipr::ViprError::CapacityOverflow)?;
        let (down_asm, up_asm) = self.record_branch(parent_id, col, below, down_id, up_id)?;

        let mut down_bounds = parent_bounds.clone();
        down_bounds.tighten(
            col.slot(),
            domain::Side::Upper,
            StepRef::Local(down_asm),
            below,
        );

        let mut up_bounds = parent_bounds.clone();
        up_bounds.tighten(
            col.slot(),
            domain::Side::Lower,
            StepRef::Local(up_asm),
            up_val,
        );

        Ok((down_bounds, up_bounds))
    }

    /// Records a leaf [`LocalClaim`] attached to `node_id`.
    pub fn record_leaf(&mut self, node_id: node_store::NodeId, claim: LocalClaim) {
        self.events
            .push(FragmentEvent::LeafClaim { node_id, claim });
    }

    /// Returns a [`dag::ProofSink`] adapter writing steps owned by `owner` into this fragment.
    pub fn sink(&mut self, owner: StepOwner) -> FragmentBuilder<'_> {
        FragmentBuilder::new(self, owner)
    }
}

/// [`dag::ProofSink`] adapter appending steps for one [`StepOwner`] into a [`WorkerProofFragment`].
#[non_exhaustive]
pub struct FragmentBuilder<'a> {
    frag: &'a mut WorkerProofFragment,
    owner: StepOwner,
}

impl<'a> FragmentBuilder<'a> {
    /// Creates a [`FragmentBuilder`] writing steps owned by `owner` into `frag`.
    #[must_use]
    pub fn new(frag: &'a mut WorkerProofFragment, owner: StepOwner) -> Self {
        Self { frag, owner }
    }
}

impl dag::ProofSink for FragmentBuilder<'_> {
    type Ref = StepRef;

    fn global_ref(id: dag::ProofStepId) -> Self::Ref {
        StepRef::Global(id)
    }

    fn push_linear(
        &mut self,
        constraint: dag::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        let id = self
            .frag
            .push_step(self.owner, LocalNodeKind::Linear { constraint, terms })?;

        Ok(StepRef::Local(id))
    }

    fn push_rounded(
        &mut self,
        constraint: dag::ViprConstraintSpec,
        terms: Vec<(Self::Ref, BigRational)>,
    ) -> Result<Self::Ref, vipr::ViprError> {
        let id = self
            .frag
            .push_step(self.owner, LocalNodeKind::Rounded { constraint, terms })?;

        Ok(StepRef::Local(id))
    }
}

/// Deterministically stitches worker-local [`WorkerProofFragment`]s into `proof_dag` and
/// `tree_nodes` in ascending [`clock::WorkerId`] order (`0..W`), enforcing
/// `AcyclicAndAncestorOwned`.
pub(crate) fn stitch_epoch_fragments(
    proof_dag: &mut dag::ProofDag,
    tree_nodes: &mut BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    mut fragments: Vec<WorkerProofFragment>,
) -> Result<(), vipr::ViprError> {
    if fragments.is_empty() {
        return Ok(());
    }
    let committed_len = proof_dag.committed_len()?;
    fragments.sort_by_key(|frag| frag.worker);

    for frag in fragments {
        if frag.is_empty() {
            continue;
        }
        let base = proof_dag.committed_len()?;
        let frag_len =
            u32::try_from(frag.steps.len()).map_err(|_| vipr::ViprError::CapacityOverflow)?;

        for (idx, step) in frag.steps.iter().enumerate() {
            let expected_idx = u32::try_from(idx).map_err(|_| vipr::ViprError::CapacityOverflow)?;
            if step.id.get() != expected_idx {
                return Err(vipr::ViprError::UnknownReference);
            }
        }

        let topology = FragTopology::validate_events(
            &frag,
            frag_len,
            committed_len,
            base,
            tree_nodes,
            proof_dag,
        )?;

        let ctx = StitchContext {
            committed_len,
            base,
            frag_len,
            frag_steps: &frag.steps,
            proof_dag,
            tree_nodes,
            topology: &topology,
        };

        let mut remapped_steps = Vec::with_capacity(frag.steps.len());
        for (idx, step) in frag.steps.iter().enumerate() {
            let expected_idx = u32::try_from(idx).map_err(|_| vipr::ViprError::CapacityOverflow)?;
            let global_kind = remap_step_kind(&ctx, step, expected_idx)?;
            let scope = match step.owner {
                StepOwner::Global => dag::StepScope::Global,
                StepOwner::Node(nid) => dag::StepScope::Node(nid),
            };
            remapped_steps.push((global_kind, scope));
        }

        for (global_kind, scope) in remapped_steps {
            let _ = proof_dag.push_with_scope(global_kind, scope)?;
        }

        apply_fragment_events(frag.events, committed_len, base, frag_len, tree_nodes)?;
    }

    Ok(())
}

struct FragTopology {
    parents: BTreeMap<node_store::NodeId, node_store::NodeId>,
    children: BTreeMap<node_store::NodeId, [node_store::NodeId; 2]>,
    asm_steps: BTreeMap<node_store::NodeId, LocalStepId>,
    used_asms: BTreeSet<LocalStepId>,
}

impl FragTopology {
    fn validate_events(
        frag: &WorkerProofFragment,
        frag_len: u32,
        committed_len: u32,
        base: u32,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
        proof_dag: &dag::ProofDag,
    ) -> Result<Self, vipr::ViprError> {
        let mut topo = Self {
            parents: BTreeMap::new(),
            children: BTreeMap::new(),
            asm_steps: BTreeMap::new(),
            used_asms: BTreeSet::new(),
        };
        let mut claimed_nodes: BTreeSet<node_store::NodeId> = BTreeSet::new();

        for event in &frag.events {
            match event {
                FragmentEvent::Branch {
                    parent_id,
                    col,
                    below,
                    down_id,
                    down_asm,
                    up_id,
                    up_asm,
                } => {
                    if down_id == up_id || down_id == parent_id || up_id == parent_id {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    if !topo.node_exists(*parent_id, tree_nodes)
                        || topo.node_has_children(*parent_id, tree_nodes)
                        || topo.node_has_claim(*parent_id, tree_nodes, &claimed_nodes)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    if topo.node_exists(*down_id, tree_nodes)
                        || topo.node_exists(*up_id, tree_nodes)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    let up_val = below
                        .checked_add(1)
                        .ok_or(vipr::ViprError::CapacityOverflow)?;
                    if down_asm.get() >= frag_len
                        || up_asm.get() >= frag_len
                        || down_asm == up_asm
                        || topo.used_asms.contains(down_asm)
                        || topo.used_asms.contains(up_asm)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    validate_branch_asm_step(
                        frag.steps.get(down_asm.index()),
                        *down_id,
                        *col,
                        dag::ViprSense::AtMost,
                        *below,
                    )?;
                    validate_branch_asm_step(
                        frag.steps.get(up_asm.index()),
                        *up_id,
                        *col,
                        dag::ViprSense::AtLeast,
                        up_val,
                    )?;
                    topo.parents.insert(*down_id, *parent_id);
                    topo.parents.insert(*up_id, *parent_id);
                    topo.children.insert(*parent_id, [*down_id, *up_id]);
                    topo.asm_steps.insert(*down_id, *down_asm);
                    topo.asm_steps.insert(*up_id, *up_asm);
                    topo.used_asms.insert(*down_asm);
                    topo.used_asms.insert(*up_asm);
                }
                FragmentEvent::LeafClaim { node_id, claim } => {
                    if !topo.node_exists(*node_id, tree_nodes)
                        || topo.node_has_children(*node_id, tree_nodes)
                        || topo.node_has_claim(*node_id, tree_nodes, &claimed_nodes)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    let ctx = StitchContext {
                        committed_len,
                        base,
                        frag_len,
                        frag_steps: &frag.steps,
                        proof_dag,
                        tree_nodes,
                        topology: &topo,
                    };
                    let _ = validate_claim_ref(&ctx, claim.step(), *node_id)?;
                    claimed_nodes.insert(*node_id);
                }
            }
        }

        Ok(topo)
    }

    fn node_exists(
        &self,
        nid: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> bool {
        tree_nodes.contains_key(&nid) || self.parents.contains_key(&nid)
    }

    fn node_has_children(
        &self,
        nid: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> bool {
        tree_nodes
            .get(&nid)
            .is_some_and(|rec| rec.children.is_some())
            || self.children.contains_key(&nid)
    }

    fn node_has_claim(
        &self,
        nid: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
        claimed_nodes: &BTreeSet<node_store::NodeId>,
    ) -> bool {
        tree_nodes
            .get(&nid)
            .is_some_and(|rec| rec.leaf_claim.is_some())
            || claimed_nodes.contains(&nid)
    }

    fn parent_of(
        &self,
        nid: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> Option<node_store::NodeId> {
        self.parents
            .get(&nid)
            .copied()
            .or_else(|| tree_nodes.get(&nid).and_then(|rec| rec.parent))
    }

    fn is_ancestor(
        &self,
        ancestor: node_store::NodeId,
        descendant: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> bool {
        let max_hops = tree_nodes.len().saturating_add(self.parents.len());
        let mut cur = Some(descendant);
        for _ in 0..=max_hops {
            let Some(node) = cur else {
                return false;
            };
            if node == ancestor {
                return true;
            }
            cur = self.parent_of(node, tree_nodes);
        }

        false
    }

    fn children_of(
        &self,
        nid: node_store::NodeId,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> Option<[node_store::NodeId; 2]> {
        self.children.get(&nid).copied().or_else(|| {
            tree_nodes
                .get(&nid)
                .and_then(|rec| rec.children)
                .map(|[(c1, _), (c2, _)]| [c1, c2])
        })
    }

    fn asm_of(
        &self,
        nid: node_store::NodeId,
        base: u32,
        tree_nodes: &BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    ) -> Option<dag::ProofStepId> {
        self.asm_steps
            .get(&nid)
            .and_then(|lid| base.checked_add(lid.get()).map(dag::ProofStepId::new))
            .or_else(|| tree_nodes.get(&nid).and_then(|rec| rec.asm_step))
    }
}

fn validate_branch_asm_step(
    step_opt: Option<&FragmentStep>,
    child_id: node_store::NodeId,
    col: column::Id,
    expected_sense: dag::ViprSense,
    expected_val: i64,
) -> Result<(), vipr::ViprError> {
    let step = step_opt.ok_or(vipr::ViprError::UnknownReference)?;
    if step.owner != StepOwner::Node(child_id) {
        return Err(vipr::ViprError::UnknownReference);
    }
    let LocalNodeKind::Assumption { ref constraint } = step.kind else {
        return Err(vipr::ViprError::UnknownReference);
    };
    let expected_rhs = BigRational::from_integer(BigInt::from(expected_val));
    if constraint.sense != expected_sense
        || constraint.rhs != expected_rhs
        || constraint.terms.as_deref() != Some(&[(col.slot(), BigRational::one())])
    {
        return Err(vipr::ViprError::UnknownReference);
    }

    Ok(())
}

fn apply_fragment_events(
    events: Vec<FragmentEvent>,
    committed_len: u32,
    base: u32,
    frag_len: u32,
    tree_nodes: &mut BTreeMap<node_store::NodeId, vipr::BranchRecord>,
) -> Result<(), vipr::ViprError> {
    for event in events {
        match event {
            FragmentEvent::Branch {
                parent_id,
                col,
                below,
                down_id,
                down_asm,
                up_id,
                up_asm,
            } => {
                let down_gid = base
                    .checked_add(down_asm.get())
                    .map(dag::ProofStepId::new)
                    .ok_or(vipr::ViprError::CapacityOverflow)?;
                let up_gid = base
                    .checked_add(up_asm.get())
                    .map(dag::ProofStepId::new)
                    .ok_or(vipr::ViprError::CapacityOverflow)?;
                let up_val = below
                    .checked_add(1)
                    .ok_or(vipr::ViprError::CapacityOverflow)?;

                let parent_bounds = tree_nodes
                    .get(&parent_id)
                    .ok_or(vipr::ViprError::UnknownReference)?
                    .active_bounds
                    .clone();

                let mut down_bounds = parent_bounds.clone();
                down_bounds.tighten(col.slot(), domain::Side::Upper, down_gid, below);

                let mut up_bounds = parent_bounds;
                up_bounds.tighten(col.slot(), domain::Side::Lower, up_gid, up_val);

                if let Some(parent_rec) = tree_nodes.get_mut(&parent_id) {
                    parent_rec.children =
                        Some([(down_id, domain::Side::Upper), (up_id, domain::Side::Lower)]);
                }
                tree_nodes.insert(
                    down_id,
                    vipr::BranchRecord {
                        parent: Some(parent_id),
                        asm_step: Some(down_gid),
                        children: None,
                        leaf_claim: None,
                        active_bounds: down_bounds,
                    },
                );
                tree_nodes.insert(
                    up_id,
                    vipr::BranchRecord {
                        parent: Some(parent_id),
                        asm_step: Some(up_gid),
                        children: None,
                        leaf_claim: None,
                        active_bounds: up_bounds,
                    },
                );
            }
            FragmentEvent::LeafClaim { node_id, claim } => {
                let remapped = match claim {
                    LocalClaim::Absurd(step_ref) => dag::ProvedClaim::Absurd(remap_final_ref(
                        step_ref,
                        committed_len,
                        base,
                        frag_len,
                    )?),
                    LocalClaim::Bound { step, bound } => dag::ProvedClaim::Bound {
                        step: remap_final_ref(step, committed_len, base, frag_len)?,
                        bound,
                    },
                };
                let rec = tree_nodes
                    .get_mut(&node_id)
                    .ok_or(vipr::ViprError::UnknownReference)?;
                rec.leaf_claim = Some(remapped);
            }
        }
    }

    Ok(())
}

struct StitchContext<'a> {
    committed_len: u32,
    base: u32,
    frag_len: u32,
    frag_steps: &'a [FragmentStep],
    proof_dag: &'a dag::ProofDag,
    tree_nodes: &'a BTreeMap<node_store::NodeId, vipr::BranchRecord>,
    topology: &'a FragTopology,
}

fn validate_claim_ref(
    ctx: &StitchContext<'_>,
    step_ref: StepRef,
    node_id: node_store::NodeId,
) -> Result<dag::ProofStepId, vipr::ViprError> {
    match step_ref {
        StepRef::Global(gid) => {
            if gid.get() >= ctx.committed_len {
                return Err(vipr::ViprError::UnknownReference);
            }
            let node = ctx
                .proof_dag
                .get(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            if matches!(node.kind, dag::ProofNodeKind::Assumption { .. }) {
                return Err(vipr::ViprError::UnknownReference);
            }
            let scope = ctx
                .proof_dag
                .step_scope(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            match scope {
                dag::StepScope::Global | dag::StepScope::Cutoff => {
                    if matches!(node.kind, dag::ProofNodeKind::Unsplit { .. }) {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
                dag::StepScope::Node(target_nid) => {
                    if !ctx
                        .topology
                        .is_ancestor(target_nid, node_id, ctx.tree_nodes)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
            }

            Ok(gid)
        }
        StepRef::Local(lid) => {
            if lid.get() >= ctx.frag_len {
                return Err(vipr::ViprError::UnknownReference);
            }
            let target = ctx
                .frag_steps
                .get(lid.index())
                .ok_or(vipr::ViprError::UnknownReference)?;
            if matches!(target.kind, LocalNodeKind::Assumption { .. }) {
                return Err(vipr::ViprError::UnknownReference);
            }
            match target.owner {
                StepOwner::Global => {}
                StepOwner::Node(target_nid) => {
                    if !ctx
                        .topology
                        .is_ancestor(target_nid, node_id, ctx.tree_nodes)
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
            }

            ctx.base
                .checked_add(lid.get())
                .map(dag::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn remap_final_ref(
    step_ref: StepRef,
    committed_len: u32,
    base: u32,
    frag_len: u32,
) -> Result<dag::ProofStepId, vipr::ViprError> {
    match step_ref {
        StepRef::Global(gid) => {
            if gid.get() >= committed_len {
                return Err(vipr::ViprError::UnknownReference);
            }

            Ok(gid)
        }
        StepRef::Local(lid) => {
            if lid.get() >= frag_len {
                return Err(vipr::ViprError::UnknownReference);
            }

            base.checked_add(lid.get())
                .map(dag::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn resolve_dep_for_owner(
    ctx: &StitchContext<'_>,
    step_ref: StepRef,
    owner: StepOwner,
    current_idx: u32,
) -> Result<dag::ProofStepId, vipr::ViprError> {
    match step_ref {
        StepRef::Global(gid) => {
            if gid.get() >= ctx.committed_len {
                return Err(vipr::ViprError::UnknownReference);
            }
            let node = ctx
                .proof_dag
                .get(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let scope = ctx
                .proof_dag
                .step_scope(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            match owner {
                StepOwner::Global => {
                    if scope != dag::StepScope::Global
                        || matches!(node.kind, dag::ProofNodeKind::Assumption { .. })
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
                StepOwner::Node(nid) => match scope {
                    dag::StepScope::Global | dag::StepScope::Cutoff => {
                        if matches!(node.kind, dag::ProofNodeKind::Unsplit { .. }) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                    dag::StepScope::Node(target_nid) => {
                        if !ctx.topology.is_ancestor(target_nid, nid, ctx.tree_nodes) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                },
            }

            Ok(gid)
        }
        StepRef::Local(lid) => {
            if lid.get() >= current_idx {
                return Err(vipr::ViprError::CyclicProofDag);
            }
            let target = ctx
                .frag_steps
                .get(lid.index())
                .ok_or(vipr::ViprError::UnknownReference)?;
            match owner {
                StepOwner::Global => {
                    if target.owner != StepOwner::Global
                        || matches!(target.kind, LocalNodeKind::Assumption { .. })
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
                StepOwner::Node(nid) => match target.owner {
                    StepOwner::Global => {
                        if matches!(target.kind, LocalNodeKind::Assumption { .. }) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                    StepOwner::Node(target_nid) => {
                        if !ctx.topology.is_ancestor(target_nid, nid, ctx.tree_nodes) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                },
            }

            ctx.base
                .checked_add(lid.get())
                .map(dag::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn remap_step_kind(
    ctx: &StitchContext<'_>,
    step: &FragmentStep,
    current_idx: u32,
) -> Result<dag::ProofNodeKind, vipr::ViprError> {
    if let StepOwner::Node(nid) = step.owner
        && !ctx.topology.node_exists(nid, ctx.tree_nodes)
    {
        return Err(vipr::ViprError::UnknownReference);
    }

    match &step.kind {
        LocalNodeKind::Assumption { constraint } => {
            if !ctx.topology.used_asms.contains(&step.id) {
                return Err(vipr::ViprError::UnknownReference);
            }
            Ok(dag::ProofNodeKind::Assumption {
                constraint: constraint.clone(),
            })
        }
        LocalNodeKind::Linear { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((
                    resolve_dep_for_owner(ctx, *dep, step.owner, current_idx)?,
                    mult.clone(),
                ));
            }

            Ok(dag::ProofNodeKind::Linear {
                constraint: constraint.clone(),
                terms: resolved,
            })
        }
        LocalNodeKind::Rounded { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((
                    resolve_dep_for_owner(ctx, *dep, step.owner, current_idx)?,
                    mult.clone(),
                ));
            }

            Ok(dag::ProofNodeKind::Rounded {
                constraint: constraint.clone(),
                terms: resolved,
            })
        }
        LocalNodeKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        } => {
            let StepOwner::Node(parent_id) = step.owner else {
                return Err(vipr::ViprError::UnknownReference);
            };
            let [c1, c2] = ctx
                .topology
                .children_of(parent_id, ctx.tree_nodes)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let c1_asm = ctx
                .topology
                .asm_of(c1, ctx.base, ctx.tree_nodes)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let c2_asm = ctx
                .topology
                .asm_of(c2, ctx.base, ctx.tree_nodes)
                .ok_or(vipr::ViprError::UnknownReference)?;

            let a1 = resolve_dep_for_owner(ctx, *first_asm, StepOwner::Node(c1), current_idx)
                .or_else(|_| {
                    resolve_dep_for_owner(ctx, *first_asm, StepOwner::Node(c2), current_idx)
                })?;
            let (child_first, child_second, expected_second_asm) = if a1 == c1_asm {
                (c1, c2, c2_asm)
            } else if a1 == c2_asm {
                (c2, c1, c1_asm)
            } else {
                return Err(vipr::ViprError::UnknownReference);
            };
            let a2 = resolve_dep_for_owner(
                ctx,
                *second_asm,
                StepOwner::Node(child_second),
                current_idx,
            )?;
            if a2 != expected_second_asm {
                return Err(vipr::ViprError::UnknownReference);
            }

            let d1 = resolve_dep_for_owner(
                ctx,
                *first_derived,
                StepOwner::Node(child_first),
                current_idx,
            )?;
            let d2 = resolve_dep_for_owner(
                ctx,
                *second_derived,
                StepOwner::Node(child_second),
                current_idx,
            )?;

            Ok(dag::ProofNodeKind::Unsplit {
                constraint: constraint.clone(),
                first_derived: d1,
                first_asm: a1,
                second_derived: d2,
                second_asm: a2,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::model::{builder, column, level, problem, row};
    use milp_core::{clock, exec};
    use milp_exact::number;

    use crate::config;
    use crate::search::node_store;
    use crate::vipr::{self, dag, stitch};

    fn make_simple_binary_problem() -> (problem::MipProblem, column::Id) {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let _r0 = b
            .add_row(row::Row::at_least(
                vec![(x, 2)],
                1,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        (b.build(), x)
    }

    fn make_recorder(problem: &problem::MipProblem) -> vipr::ViprRecorder {
        let cfg = config::EngineConfig::certified();
        vipr::ViprRecorder::new(
            problem,
            level::Id::new(0),
            &cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap()
    }

    #[test]
    fn stitch_rejects_global_step_referencing_node_local_or_cutoff_step() {
        let (problem, col) = make_simple_binary_problem();
        let mut rec = make_recorder(&problem);
        let cutoff_step = rec
            .assume_gridded_cutoff(&number::Rational::from(1))
            .unwrap()
            .unwrap()
            .0;

        // Global step referencing a prior-epoch Cutoff premise must be rejected.
        let mut frag_cutoff = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let _ = frag_cutoff
            .push_step(
                stitch::StepOwner::Global,
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(BigRational::from(
                        BigInt::from(0),
                    )),
                    terms: vec![(
                        stitch::StepRef::Global(cutoff_step),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        assert!(matches!(
            rec.stitch_fragments(vec![frag_cutoff]),
            Err(vipr::ViprError::UnknownReference)
        ));

        // Global step referencing a same-fragment Node-owned step must be rejected.
        let mut frag_local = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let down_id = node_store::NodeId::new(clock::WorkerId::MAIN, 1);
        let up_id = node_store::NodeId::new(clock::WorkerId::MAIN, 2);
        let (down_asm, _) = frag_local
            .record_branch(node_store::NodeId::ROOT, col, 0, down_id, up_id)
            .unwrap();
        let _ = frag_local
            .push_step(
                stitch::StepOwner::Global,
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::absurd(),
                    terms: vec![(
                        stitch::StepRef::Local(down_asm),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        assert!(matches!(
            rec.stitch_fragments(vec![frag_local]),
            Err(vipr::ViprError::UnknownReference)
        ));
    }

    #[test]
    fn stitch_rejects_cross_sibling_prior_epoch_refs_and_allows_ancestor_refs() {
        let (problem, col) = make_simple_binary_problem();
        let mut rec = make_recorder(&problem);
        let down_id = node_store::NodeId::new(clock::WorkerId::MAIN, 1);
        let up_id = node_store::NodeId::new(clock::WorkerId::MAIN, 2);
        let grand_down = node_store::NodeId::new(clock::WorkerId::MAIN, 3);
        let grand_up = node_store::NodeId::new(clock::WorkerId::MAIN, 4);

        // Epoch 1: branch root -> (down_id, up_id), and derive a step owned by down_id.
        let mut frag1 = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let (down_asm, _) = frag1
            .record_branch(node_store::NodeId::ROOT, col, 0, down_id, up_id)
            .unwrap();
        let down_step_local = frag1
            .push_step(
                stitch::StepOwner::Node(down_id),
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(BigRational::from(
                        BigInt::from(0),
                    )),
                    terms: vec![(
                        stitch::StepRef::Local(down_asm),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        rec.stitch_fragments(vec![frag1]).unwrap();
        let down_step_global = dag::ProofStepId::new(
            rec.dag().committed_len().unwrap() - 1, // step pushed just before epoch end
        );
        let _ = down_step_local;

        // Epoch 2a: sibling up_id referencing down_id's prior-epoch step must be rejected.
        let mut frag_sibling = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let _ = frag_sibling
            .push_step(
                stitch::StepOwner::Node(up_id),
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(BigRational::from(
                        BigInt::from(0),
                    )),
                    terms: vec![(
                        stitch::StepRef::Global(down_step_global),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        assert!(matches!(
            rec.stitch_fragments(vec![frag_sibling]),
            Err(vipr::ViprError::UnknownReference)
        ));

        // Epoch 2b: child of down_id referencing ancestor down_id's prior-epoch step is allowed.
        let mut frag_desc = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let _ = frag_desc
            .record_branch(down_id, col, 0, grand_down, grand_up)
            .unwrap();
        let child_step = frag_desc
            .push_step(
                stitch::StepOwner::Node(grand_down),
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::objective_at_least(BigRational::from(
                        BigInt::from(0),
                    )),
                    terms: vec![(
                        stitch::StepRef::Global(down_step_global),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        frag_desc.record_leaf(
            grand_down,
            stitch::LocalClaim::Bound {
                step: stitch::StepRef::Local(child_step),
                bound: BigRational::from(BigInt::from(0)),
            },
        );
        assert!(rec.stitch_fragments(vec![frag_desc]).is_ok());
    }

    #[test]
    fn stitch_rejects_malformed_branch_and_leaf_claim_events() {
        let (problem, col) = make_simple_binary_problem();
        let mut rec = make_recorder(&problem);
        let down_id = node_store::NodeId::new(clock::WorkerId::MAIN, 1);
        let up_id = node_store::NodeId::new(clock::WorkerId::MAIN, 2);

        // Orphaned assumption without a Branch event must fail.
        let mut frag_orphan_asm = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let _ = frag_orphan_asm
            .push_step(
                stitch::StepOwner::Node(node_store::NodeId::ROOT),
                stitch::LocalNodeKind::Assumption {
                    constraint: dag::ViprConstraintSpec::absurd(),
                },
            )
            .unwrap();
        assert!(matches!(
            rec.stitch_fragments(vec![frag_orphan_asm]),
            Err(vipr::ViprError::UnknownReference)
        ));

        // Branch with swapped assumption owners must fail.
        let mut frag_bad_branch = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let s0 = frag_bad_branch
            .push_step(
                stitch::StepOwner::Node(up_id),
                stitch::LocalNodeKind::Assumption {
                    constraint: dag::ViprConstraintSpec::new(
                        dag::ViprSense::AtMost,
                        BigRational::from(BigInt::from(0)),
                        Some(vec![(col.slot(), BigRational::from(BigInt::from(1)))]),
                    ),
                },
            )
            .unwrap();
        let s1 = frag_bad_branch
            .push_step(
                stitch::StepOwner::Node(down_id),
                stitch::LocalNodeKind::Assumption {
                    constraint: dag::ViprConstraintSpec::new(
                        dag::ViprSense::AtLeast,
                        BigRational::from(BigInt::from(1)),
                        Some(vec![(col.slot(), BigRational::from(BigInt::from(1)))]),
                    ),
                },
            )
            .unwrap();
        frag_bad_branch.events.push(stitch::FragmentEvent::Branch {
            parent_id: node_store::NodeId::ROOT,
            col,
            below: 0,
            down_id,
            down_asm: s0,
            up_id,
            up_asm: s1,
        });
        assert!(matches!(
            rec.stitch_fragments(vec![frag_bad_branch]),
            Err(vipr::ViprError::UnknownReference)
        ));

        // Valid branch followed by LeafClaim referencing sibling's step must fail.
        let mut frag_bad_claim = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);
        let (down_asm, _) = frag_bad_claim
            .record_branch(node_store::NodeId::ROOT, col, 0, down_id, up_id)
            .unwrap();
        let down_derived = frag_bad_claim
            .push_step(
                stitch::StepOwner::Node(down_id),
                stitch::LocalNodeKind::Linear {
                    constraint: dag::ViprConstraintSpec::absurd(),
                    terms: vec![(
                        stitch::StepRef::Local(down_asm),
                        BigRational::from(BigInt::from(1)),
                    )],
                },
            )
            .unwrap();
        frag_bad_claim.record_leaf(
            up_id,
            stitch::LocalClaim::Absurd(stitch::StepRef::Local(down_derived)),
        );
        assert!(matches!(
            rec.stitch_fragments(vec![frag_bad_claim]),
            Err(vipr::ViprError::UnknownReference)
        ));
    }
}
