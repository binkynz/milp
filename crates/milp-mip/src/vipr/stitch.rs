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

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;

use milp_core::model::column;
use milp_core::{clock, domain};

use crate::search::node_store;
use crate::vipr::{self, dag};

/// Zero-based step handle local to one [`WorkerProofFragment`].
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
        FragmentBuilder { frag: self, owner }
    }
}

/// [`dag::ProofSink`] adapter appending steps for one [`StepOwner`] into a [`WorkerProofFragment`].
pub struct FragmentBuilder<'a> {
    frag: &'a mut WorkerProofFragment,
    owner: StepOwner,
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
            let global_kind = remap_step_kind(
                &step.kind,
                step.owner,
                expected_idx,
                committed_len,
                base,
                &frag.steps,
                proof_dag,
            )?;
            let _ = proof_dag.push(global_kind)?;
        }

        for event in frag.events {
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
                    if down_asm.get() >= frag_len || up_asm.get() >= frag_len {
                        return Err(vipr::ViprError::UnknownReference);
                    }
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
                            asm_step: Some(down_gid),
                            children: None,
                            leaf_claim: None,
                            active_bounds: down_bounds,
                        },
                    );
                    tree_nodes.insert(
                        up_id,
                        vipr::BranchRecord {
                            asm_step: Some(up_gid),
                            children: None,
                            leaf_claim: None,
                            active_bounds: up_bounds,
                        },
                    );
                }
                FragmentEvent::LeafClaim { node_id, claim } => {
                    let remapped =
                        match claim {
                            LocalClaim::Absurd(step_ref) => dag::ProvedClaim::Absurd(
                                remap_final_ref(step_ref, committed_len, base, frag_len)?,
                            ),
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
    }

    Ok(())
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

fn remap_step_kind(
    kind: &LocalNodeKind,
    owner: StepOwner,
    current_idx: u32,
    committed_len: u32,
    base: u32,
    frag_steps: &[FragmentStep],
    proof_dag: &dag::ProofDag,
) -> Result<dag::ProofNodeKind, vipr::ViprError> {
    let resolve = |step_ref: StepRef| -> Result<dag::ProofStepId, vipr::ViprError> {
        match step_ref {
            StepRef::Global(gid) => {
                if gid.get() >= committed_len {
                    return Err(vipr::ViprError::UnknownReference);
                }
                let node = proof_dag
                    .get(gid)
                    .ok_or(vipr::ViprError::UnknownReference)?;
                match (&node.kind, owner) {
                    (dag::ProofNodeKind::Unsplit { .. }, StepOwner::Node(_)) => {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    (dag::ProofNodeKind::Assumption { .. }, StepOwner::Global) => {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                    _ => {}
                }

                Ok(gid)
            }
            StepRef::Local(lid) => {
                if lid.get() >= current_idx {
                    return Err(vipr::ViprError::CyclicProofDag);
                }
                let target = frag_steps
                    .get(lid.index())
                    .ok_or(vipr::ViprError::UnknownReference)?;
                if owner != StepOwner::Global
                    && target.owner != StepOwner::Global
                    && target.owner != owner
                {
                    return Err(vipr::ViprError::UnknownReference);
                }

                base.checked_add(lid.get())
                    .map(dag::ProofStepId::new)
                    .ok_or(vipr::ViprError::CapacityOverflow)
            }
        }
    };

    match kind {
        LocalNodeKind::Assumption { constraint } => Ok(dag::ProofNodeKind::Assumption {
            constraint: constraint.clone(),
        }),
        LocalNodeKind::Linear { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((resolve(*dep)?, mult.clone()));
            }

            Ok(dag::ProofNodeKind::Linear {
                constraint: constraint.clone(),
                terms: resolved,
            })
        }
        LocalNodeKind::Rounded { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((resolve(*dep)?, mult.clone()));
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
        } => Ok(dag::ProofNodeKind::Unsplit {
            constraint: constraint.clone(),
            first_derived: resolve(*first_derived)?,
            first_asm: resolve(*first_asm)?,
            second_derived: resolve(*second_derived)?,
            second_asm: resolve(*second_asm)?,
        }),
    }
}
