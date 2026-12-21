//! Deterministic barrier stitching and topological step remapping for parallel VIPR trees.
//! [`dag::ProofDag`] and branch-and-bound tree.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::node as space_node;

use crate::{self as cert, basis, dag, stitch};

/// Stitches completed [`stitch::WorkerProofFragment`] batches into `dag` and `tree_nodes`
/// in ascending canonical [`milp_core::clock::WorkerId`] order (`0..W`).
///
/// Validates strict acyclicity (`local_dep < step_index`, `global_dep < committed_len`),
/// merges partial open-node children consistently, and forbids conflicting worker ownership
/// across closed leaves or branches.
pub(crate) fn stitch_epoch_fragments(
    dag: &mut dag::ProofDag,
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    mut fragments: Vec<stitch::WorkerProofFragment>,
) -> Result<u64, cert::ViprError> {
    if fragments.is_empty() {
        return Ok(0);
    }

    fragments.sort_by_key(stitch::WorkerProofFragment::worker);
    let mut seen_workers = BTreeSet::new();
    let dag_len = dag.committed_len()?;
    for frag in &fragments {
        if !seen_workers.insert(frag.worker()) {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "duplicate worker fragment in epoch",
            ));
        }
        if frag.committed_len() > dag_len {
            return Err(cert::ViprError::UnknownReference);
        }
    }

    let mut new_node_bytes = 0_u64;
    for frag in fragments {
        let local_to_global = append_fragment_steps(dag, tree_nodes, &frag)?;
        new_node_bytes =
            new_node_bytes.saturating_add(merge_fragment_tree(tree_nodes, frag, &local_to_global)?);
    }

    Ok(new_node_bytes)
}

struct RemapCtx<'a> {
    dag: &'a dag::ProofDag,
    tree_nodes: &'a BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &'a BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
    committed_len: u32,
}

fn is_strict_ancestor(
    ctx: &RemapCtx<'_>,
    ancestor: space_node::NodeId,
    descendant: space_node::NodeId,
) -> bool {
    let mut cur = descendant;
    let max_hops = ctx
        .tree_nodes
        .len()
        .saturating_add(ctx.frag_nodes.len())
        .saturating_add(1);
    for _ in 0..max_hops {
        let parent = ctx
            .tree_nodes
            .get(&cur)
            .and_then(|r| r.parent)
            .or_else(|| ctx.frag_nodes.get(&cur).and_then(|r| r.parent));
        let Some(p) = parent else {
            return false;
        };
        if p == ancestor {
            return true;
        }
        cur = p;
    }
    false
}

fn append_fragment_steps(
    dag: &mut dag::ProofDag,
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag: &stitch::WorkerProofFragment,
) -> Result<Vec<basis::ProofStepId>, cert::ViprError> {
    let committed_len = frag.committed_len();
    let mut local_to_global: Vec<basis::ProofStepId> = Vec::with_capacity(frag.nodes().len());

    for (cur_idx, step) in frag.nodes().iter().enumerate() {
        let kind = {
            let ctx = RemapCtx {
                dag,
                tree_nodes,
                frag_nodes: &frag.tree_nodes,
                committed_len,
            };
            remap_step_kind(&ctx, &step.kind, step.scope, cur_idx, &local_to_global)?
        };
        let global_id = dag.push_with_scope(kind, step.scope)?;
        local_to_global.push(global_id);
    }

    Ok(local_to_global)
}

fn check_scope_access(
    ctx: &RemapCtx<'_>,
    step_scope: dag::StepScope,
    target_scope: dag::StepScope,
) -> Result<(), cert::ViprError> {
    match (step_scope, target_scope) {
        (dag::StepScope::Global, dag::StepScope::Global)
        | (_, dag::StepScope::Global)
        | (dag::StepScope::Cutoff, dag::StepScope::Cutoff)
        | (dag::StepScope::Node(_), dag::StepScope::Cutoff) => Ok(()),
        (dag::StepScope::Global, _) => Err(cert::ViprError::ConflictingTreeUpdate(
            "global step cannot reference scoped assumption",
        )),
        (dag::StepScope::Cutoff, dag::StepScope::Node(_)) => Err(
            cert::ViprError::ConflictingTreeUpdate("cutoff step cannot reference node-scoped step"),
        ),
        (dag::StepScope::Node(a), dag::StepScope::Node(b))
            if a == b || is_strict_ancestor(ctx, b, a) =>
        {
            Ok(())
        }
        (dag::StepScope::Node(_), dag::StepScope::Node(_)) => {
            Err(cert::ViprError::ConflictingTreeUpdate(
                "node step cannot reference unrelated node scope",
            ))
        }
    }
}

fn remap_ref(
    ctx: &RemapCtx<'_>,
    step_ref: stitch::FragStepRef,
    step_scope: dag::StepScope,
    cur_idx: usize,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    let global_id = match step_ref {
        stitch::FragStepRef::Global(id) => {
            if id.get() >= ctx.committed_len {
                return Err(cert::ViprError::UnknownReference);
            }
            id
        }
        stitch::FragStepRef::Local(local) => {
            if local.index() >= cur_idx {
                return Err(cert::ViprError::CyclicProofDag);
            }
            local_to_global
                .get(local.index())
                .copied()
                .ok_or(cert::ViprError::UnknownReference)?
        }
    };
    let target_scope = ctx
        .dag
        .step_scope(global_id)
        .ok_or(cert::ViprError::UnknownReference)?;
    check_scope_access(ctx, step_scope, target_scope)?;
    Ok(global_id)
}

fn remap_completed_ref(
    step_ref: stitch::FragStepRef,
    committed_len: u32,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    match step_ref {
        stitch::FragStepRef::Global(id) => {
            if id.get() >= committed_len {
                return Err(cert::ViprError::UnknownReference);
            }
            Ok(id)
        }
        stitch::FragStepRef::Local(local) => local_to_global
            .get(local.index())
            .copied()
            .ok_or(cert::ViprError::UnknownReference),
    }
}

fn remap_step_kind(
    ctx: &RemapCtx<'_>,
    kind: &stitch::FragStepKind,
    step_scope: dag::StepScope,
    cur_idx: usize,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofNodeKind, cert::ViprError> {
    match kind {
        stitch::FragStepKind::Assumption { constraint, .. } => {
            Ok(basis::ProofNodeKind::Assumption {
                constraint: constraint.clone(),
            })
        }
        stitch::FragStepKind::Linear { constraint, terms } => {
            let mut mapped = Vec::with_capacity(terms.len());
            for (r, mult) in terms {
                let global = remap_ref(ctx, *r, step_scope, cur_idx, local_to_global)?;
                mapped.push((global, mult.clone()));
            }
            Ok(basis::ProofNodeKind::Linear {
                constraint: constraint.clone(),
                terms: mapped,
            })
        }
        stitch::FragStepKind::Rounded { constraint, terms } => {
            let mut mapped = Vec::with_capacity(terms.len());
            for (r, mult) in terms {
                let global = remap_ref(ctx, *r, step_scope, cur_idx, local_to_global)?;
                mapped.push((global, mult.clone()));
            }
            Ok(basis::ProofNodeKind::Rounded {
                constraint: constraint.clone(),
                terms: mapped,
            })
        }
        stitch::FragStepKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        } => {
            let operand_scope = match step_scope {
                dag::StepScope::Global => dag::StepScope::Cutoff,
                other => other,
            };
            Ok(basis::ProofNodeKind::Unsplit {
                constraint: constraint.clone(),
                first_derived: remap_ref(
                    ctx,
                    *first_derived,
                    operand_scope,
                    cur_idx,
                    local_to_global,
                )?,
                first_asm: remap_ref(ctx, *first_asm, operand_scope, cur_idx, local_to_global)?,
                second_derived: remap_ref(
                    ctx,
                    *second_derived,
                    operand_scope,
                    cur_idx,
                    local_to_global,
                )?,
                second_asm: remap_ref(ctx, *second_asm, operand_scope, cur_idx, local_to_global)?,
            })
        }
    }
}

fn merge_fragment_tree(
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag: stitch::WorkerProofFragment,
    local_to_global: &[basis::ProofStepId],
) -> Result<u64, cert::ViprError> {
    let committed_len = frag.committed_len();
    let mut new_node_bytes = 0_u64;

    for (nid, rec) in frag.tree_nodes {
        let mapped_asm = rec
            .asm_step
            .map(|r| remap_completed_ref(r, committed_len, local_to_global))
            .transpose()?;
        let mapped_claim = rec
            .leaf_claim
            .as_ref()
            .map(|c| remap_claim(c, committed_len, local_to_global))
            .transpose()?;
        let mapped_bounds = remap_bounds(&rec.active_bounds, committed_len, local_to_global)?;

        if let Some(children) = rec.children {
            let [(c0, _), (c1, _)] = children;
            if c0 == c1 || c0 == nid || c1 == nid {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "branch children must be distinct from each other and parent",
                ));
            }
            for child in [c0, c1] {
                if let Some(existing_child) = tree_nodes.get(&child)
                    && existing_child.parent != Some(nid)
                {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "branch child already exists under a different parent",
                    ));
                }
            }
        }

        if let Some(existing) = tree_nodes.get_mut(&nid) {
            if rec.parent.is_some() && existing.parent != rec.parent {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting parent node during fragment merge",
                ));
            }
            if mapped_asm.is_some() && existing.asm_step != mapped_asm {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting branch assumption step during fragment merge",
                ));
            }
            if existing.active_bounds != mapped_bounds {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting active column bounds during fragment merge",
                ));
            }
            if rec.children.is_some() && (existing.leaf_claim.is_some() || mapped_claim.is_some()) {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "node cannot have both branch children and a leaf claim",
                ));
            }
            if mapped_claim.is_some() && existing.children.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "node cannot have both branch children and a leaf claim",
                ));
            }
            if let Some(children) = rec.children {
                if existing.children.is_some() {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "duplicate branch children during fragment merge",
                    ));
                }
                existing.children = Some(children);
            }
            if let Some(claim) = mapped_claim {
                if existing.leaf_claim.is_some() {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "duplicate leaf claim during fragment merge",
                    ));
                }
                existing.leaf_claim = Some(claim);
            }
            continue;
        }

        if rec.children.is_some() && mapped_claim.is_some() {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "new node cannot have both branch children and a leaf claim",
            ));
        }

        if let Some(parent_id) = rec.parent
            && let Some(existing_parent) = tree_nodes.get(&parent_id)
        {
            if existing_parent.leaf_claim.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "new node cannot attach to a closed leaf parent",
                ));
            }
            if let Some([(c0, _), (c1, _)]) = existing_parent.children
                && nid != c0
                && nid != c1
            {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "new node parent already has different branch children",
                ));
            }
        }

        let new_rec = cert::BranchRecord {
            parent: rec.parent,
            asm_step: mapped_asm,
            children: rec.children,
            leaf_claim: mapped_claim,
            active_bounds: mapped_bounds,
        };
        new_node_bytes =
            new_node_bytes.saturating_add(cert::estimate_branch_record_bytes(&new_rec));
        tree_nodes.insert(nid, new_rec);
    }

    Ok(new_node_bytes)
}

fn remap_claim(
    claim: &stitch::FragProvedClaim,
    committed_len: u32,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProvedClaim, cert::ViprError> {
    match claim {
        stitch::FragProvedClaim::Absurd(r) => {
            let step = remap_completed_ref(*r, committed_len, local_to_global)?;
            Ok(basis::ProvedClaim::Absurd(step))
        }
        stitch::FragProvedClaim::Bound { step, bound } => {
            let global = remap_completed_ref(*step, committed_len, local_to_global)?;
            Ok(basis::ProvedClaim::Bound {
                step: global,
                bound: bound.clone(),
            })
        }
    }
}

fn remap_bounds(
    bounds: &stitch::FragmentActiveBounds,
    committed_len: u32,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::NodeActiveBounds, cert::ViprError> {
    let mut lower = Vec::with_capacity(bounds.lower.len());
    for entry in &bounds.lower {
        let mapped = entry
            .as_ref()
            .map(|(r, val)| {
                remap_completed_ref(*r, committed_len, local_to_global)
                    .map(|step| basis::ActiveBound::new(step, val.clone()))
            })
            .transpose()?;
        lower.push(mapped);
    }

    let mut upper = Vec::with_capacity(bounds.upper.len());
    for entry in &bounds.upper {
        let mapped = entry
            .as_ref()
            .map(|(r, val)| {
                remap_completed_ref(*r, committed_len, local_to_global)
                    .map(|step| basis::ActiveBound::new(step, val.clone()))
            })
            .transpose()?;
        upper.push(mapped);
    }

    Ok(basis::NodeActiveBounds { lower, upper })
}
