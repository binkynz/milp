//! Deterministic validation and DAG index remapping for worker-local VIPR fragments.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One as _;

use milp_core::domain;
use milp_core::model::column;

use crate::node::store;
use crate::vipr::{self, basis, dag, stitch};

/// Deterministically stitches worker-local [`stitch::WorkerProofFragment`]s into `proof_dag` and
/// `tree_nodes` in ascending [`milp_core::clock::WorkerId`] order (`0..W`), enforcing
/// `AcyclicAndAncestorOwned`.
pub(crate) fn stitch_epoch_fragments(
    proof_dag: &mut dag::ProofDag,
    tree_nodes: &mut BTreeMap<store::NodeId, vipr::BranchRecord>,
    mut fragments: Vec<stitch::WorkerProofFragment>,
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
                stitch::StepOwner::Global => dag::StepScope::Global,
                stitch::StepOwner::Node(nid) => dag::StepScope::Node(nid),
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
    parents: BTreeMap<store::NodeId, store::NodeId>,
    children: BTreeMap<store::NodeId, [store::NodeId; 2]>,
    asm_steps: BTreeMap<store::NodeId, stitch::LocalStepId>,
    used_asms: BTreeSet<stitch::LocalStepId>,
}

impl FragTopology {
    fn validate_events(
        frag: &stitch::WorkerProofFragment,
        frag_len: u32,
        committed_len: u32,
        base: u32,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
        proof_dag: &dag::ProofDag,
    ) -> Result<Self, vipr::ViprError> {
        let mut topo = Self {
            parents: BTreeMap::new(),
            children: BTreeMap::new(),
            asm_steps: BTreeMap::new(),
            used_asms: BTreeSet::new(),
        };
        let mut claimed_nodes: BTreeSet<store::NodeId> = BTreeSet::new();

        for event in &frag.events {
            match event {
                stitch::FragmentEvent::Branch {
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
                        basis::ViprSense::AtMost,
                        *below,
                    )?;
                    validate_branch_asm_step(
                        frag.steps.get(up_asm.index()),
                        *up_id,
                        *col,
                        basis::ViprSense::AtLeast,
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
                stitch::FragmentEvent::LeafClaim { node_id, claim } => {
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
        nid: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
    ) -> bool {
        tree_nodes.contains_key(&nid) || self.parents.contains_key(&nid)
    }

    fn node_has_children(
        &self,
        nid: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
    ) -> bool {
        tree_nodes
            .get(&nid)
            .is_some_and(|rec| rec.children.is_some())
            || self.children.contains_key(&nid)
    }

    fn node_has_claim(
        &self,
        nid: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
        claimed_nodes: &BTreeSet<store::NodeId>,
    ) -> bool {
        tree_nodes
            .get(&nid)
            .is_some_and(|rec| rec.leaf_claim.is_some())
            || claimed_nodes.contains(&nid)
    }

    fn parent_of(
        &self,
        nid: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
    ) -> Option<store::NodeId> {
        self.parents
            .get(&nid)
            .copied()
            .or_else(|| tree_nodes.get(&nid).and_then(|rec| rec.parent))
    }

    fn is_ancestor(
        &self,
        ancestor: store::NodeId,
        descendant: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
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
        nid: store::NodeId,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
    ) -> Option<[store::NodeId; 2]> {
        self.children.get(&nid).copied().or_else(|| {
            tree_nodes
                .get(&nid)
                .and_then(|rec| rec.children)
                .map(|[(c1, _), (c2, _)]| [c1, c2])
        })
    }

    fn asm_of(
        &self,
        nid: store::NodeId,
        base: u32,
        tree_nodes: &BTreeMap<store::NodeId, vipr::BranchRecord>,
    ) -> Option<basis::ProofStepId> {
        self.asm_steps
            .get(&nid)
            .and_then(|lid| base.checked_add(lid.get()).map(basis::ProofStepId::new))
            .or_else(|| tree_nodes.get(&nid).and_then(|rec| rec.asm_step))
    }
}

fn validate_branch_asm_step(
    step_opt: Option<&stitch::FragmentStep>,
    child_id: store::NodeId,
    col: column::Id,
    expected_sense: basis::ViprSense,
    expected_val: i64,
) -> Result<(), vipr::ViprError> {
    let step = step_opt.ok_or(vipr::ViprError::UnknownReference)?;
    if step.owner != stitch::StepOwner::Node(child_id) {
        return Err(vipr::ViprError::UnknownReference);
    }
    let stitch::LocalNodeKind::Assumption { ref constraint } = step.kind else {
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
    events: Vec<stitch::FragmentEvent>,
    committed_len: u32,
    base: u32,
    frag_len: u32,
    tree_nodes: &mut BTreeMap<store::NodeId, vipr::BranchRecord>,
) -> Result<(), vipr::ViprError> {
    for event in events {
        match event {
            stitch::FragmentEvent::Branch {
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
                    .map(basis::ProofStepId::new)
                    .ok_or(vipr::ViprError::CapacityOverflow)?;
                let up_gid = base
                    .checked_add(up_asm.get())
                    .map(basis::ProofStepId::new)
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
            stitch::FragmentEvent::LeafClaim { node_id, claim } => {
                let remapped = match claim {
                    stitch::LocalClaim::Absurd(step_ref) => basis::ProvedClaim::Absurd(
                        remap_final_ref(step_ref, committed_len, base, frag_len)?,
                    ),
                    stitch::LocalClaim::Bound { step, bound } => basis::ProvedClaim::Bound {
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
    frag_steps: &'a [stitch::FragmentStep],
    proof_dag: &'a dag::ProofDag,
    tree_nodes: &'a BTreeMap<store::NodeId, vipr::BranchRecord>,
    topology: &'a FragTopology,
}

fn validate_claim_ref(
    ctx: &StitchContext<'_>,
    step_ref: stitch::StepRef,
    node_id: store::NodeId,
) -> Result<basis::ProofStepId, vipr::ViprError> {
    match step_ref {
        stitch::StepRef::Global(gid) => {
            if gid.get() >= ctx.committed_len {
                return Err(vipr::ViprError::UnknownReference);
            }
            let node = ctx
                .proof_dag
                .get(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            if matches!(node.kind, basis::ProofNodeKind::Assumption { .. }) {
                return Err(vipr::ViprError::UnknownReference);
            }
            let scope = ctx
                .proof_dag
                .step_scope(gid)
                .ok_or(vipr::ViprError::UnknownReference)?;
            match scope {
                dag::StepScope::Global | dag::StepScope::Cutoff => {
                    if matches!(node.kind, basis::ProofNodeKind::Unsplit { .. }) {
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
        stitch::StepRef::Local(lid) => {
            if lid.get() >= ctx.frag_len {
                return Err(vipr::ViprError::UnknownReference);
            }
            let target = ctx
                .frag_steps
                .get(lid.index())
                .ok_or(vipr::ViprError::UnknownReference)?;
            if matches!(target.kind, stitch::LocalNodeKind::Assumption { .. }) {
                return Err(vipr::ViprError::UnknownReference);
            }
            match target.owner {
                stitch::StepOwner::Global => {}
                stitch::StepOwner::Node(target_nid) => {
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
                .map(basis::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn remap_final_ref(
    step_ref: stitch::StepRef,
    committed_len: u32,
    base: u32,
    frag_len: u32,
) -> Result<basis::ProofStepId, vipr::ViprError> {
    match step_ref {
        stitch::StepRef::Global(gid) => {
            if gid.get() >= committed_len {
                return Err(vipr::ViprError::UnknownReference);
            }

            Ok(gid)
        }
        stitch::StepRef::Local(lid) => {
            if lid.get() >= frag_len {
                return Err(vipr::ViprError::UnknownReference);
            }

            base.checked_add(lid.get())
                .map(basis::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn resolve_dep_for_owner(
    ctx: &StitchContext<'_>,
    step_ref: stitch::StepRef,
    owner: stitch::StepOwner,
    current_idx: u32,
) -> Result<basis::ProofStepId, vipr::ViprError> {
    match step_ref {
        stitch::StepRef::Global(gid) => {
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
                stitch::StepOwner::Global => {
                    if scope != dag::StepScope::Global
                        || matches!(node.kind, basis::ProofNodeKind::Assumption { .. })
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
                stitch::StepOwner::Node(nid) => match scope {
                    dag::StepScope::Global | dag::StepScope::Cutoff => {
                        if matches!(node.kind, basis::ProofNodeKind::Unsplit { .. }) {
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
        stitch::StepRef::Local(lid) => {
            if lid.get() >= current_idx {
                return Err(vipr::ViprError::CyclicProofDag);
            }
            let target = ctx
                .frag_steps
                .get(lid.index())
                .ok_or(vipr::ViprError::UnknownReference)?;
            match owner {
                stitch::StepOwner::Global => {
                    if target.owner != stitch::StepOwner::Global
                        || matches!(target.kind, stitch::LocalNodeKind::Assumption { .. })
                    {
                        return Err(vipr::ViprError::UnknownReference);
                    }
                }
                stitch::StepOwner::Node(nid) => match target.owner {
                    stitch::StepOwner::Global => {
                        if matches!(target.kind, stitch::LocalNodeKind::Assumption { .. }) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                    stitch::StepOwner::Node(target_nid) => {
                        if !ctx.topology.is_ancestor(target_nid, nid, ctx.tree_nodes) {
                            return Err(vipr::ViprError::UnknownReference);
                        }
                    }
                },
            }

            ctx.base
                .checked_add(lid.get())
                .map(basis::ProofStepId::new)
                .ok_or(vipr::ViprError::CapacityOverflow)
        }
    }
}

fn remap_step_kind(
    ctx: &StitchContext<'_>,
    step: &stitch::FragmentStep,
    current_idx: u32,
) -> Result<basis::ProofNodeKind, vipr::ViprError> {
    if let stitch::StepOwner::Node(nid) = step.owner
        && !ctx.topology.node_exists(nid, ctx.tree_nodes)
    {
        return Err(vipr::ViprError::UnknownReference);
    }

    match &step.kind {
        stitch::LocalNodeKind::Assumption { constraint } => {
            if !ctx.topology.used_asms.contains(&step.id) {
                return Err(vipr::ViprError::UnknownReference);
            }
            Ok(basis::ProofNodeKind::Assumption {
                constraint: constraint.clone(),
            })
        }
        stitch::LocalNodeKind::Linear { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((
                    resolve_dep_for_owner(ctx, *dep, step.owner, current_idx)?,
                    mult.clone(),
                ));
            }

            Ok(basis::ProofNodeKind::Linear {
                constraint: constraint.clone(),
                terms: resolved,
            })
        }
        stitch::LocalNodeKind::Rounded { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((
                    resolve_dep_for_owner(ctx, *dep, step.owner, current_idx)?,
                    mult.clone(),
                ));
            }

            Ok(basis::ProofNodeKind::Rounded {
                constraint: constraint.clone(),
                terms: resolved,
            })
        }
        stitch::LocalNodeKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        } => {
            let stitch::StepOwner::Node(parent_id) = step.owner else {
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

            let a1 =
                resolve_dep_for_owner(ctx, *first_asm, stitch::StepOwner::Node(c1), current_idx)
                    .or_else(|_| {
                        resolve_dep_for_owner(
                            ctx,
                            *first_asm,
                            stitch::StepOwner::Node(c2),
                            current_idx,
                        )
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
                stitch::StepOwner::Node(child_second),
                current_idx,
            )?;
            if a2 != expected_second_asm {
                return Err(vipr::ViprError::UnknownReference);
            }

            let d1 = resolve_dep_for_owner(
                ctx,
                *first_derived,
                stitch::StepOwner::Node(child_first),
                current_idx,
            )?;
            let d2 = resolve_dep_for_owner(
                ctx,
                *second_derived,
                stitch::StepOwner::Node(child_second),
                current_idx,
            )?;

            Ok(basis::ProofNodeKind::Unsplit {
                constraint: constraint.clone(),
                first_derived: d1,
                first_asm: a1,
                second_derived: d2,
                second_asm: a2,
            })
        }
    }
}
