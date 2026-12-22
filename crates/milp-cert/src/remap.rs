//! Deterministic barrier stitching and topological step remapping for parallel VIPR trees.
//! [`dag::ProofDag`] and branch-and-bound tree.

mod unsplit_check;

use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::node as space_node;

use crate::{self as cert, basis, dag, stitch};

/// Verifies that a `Global`-scoped `Unsplit` step discharges complementary integer-split
/// `Assumption` steps and leaks no undischarged non-`Global` assumptions from either branch.
pub(crate) fn verify_global_unsplit_discharge(
    proof_dag: &dag::ProofDag,
    first_derived: basis::ProofStepId,
    first_asm: basis::ProofStepId,
    second_derived: basis::ProofStepId,
    second_asm: basis::ProofStepId,
) -> Result<(), cert::ViprError> {
    unsplit_check::verify_global_unsplit_discharge(
        proof_dag,
        first_derived,
        first_asm,
        second_derived,
        second_asm,
    )
}

/// Returns all undischarged non-`Global` assumption steps reachable from `root`.
pub(crate) fn open_non_global_assumptions(
    proof_dag: &dag::ProofDag,
    root: basis::ProofStepId,
) -> Result<BTreeSet<basis::ProofStepId>, cert::ViprError> {
    let mut memo = BTreeMap::new();
    unsplit_check::open_non_global_assumptions(proof_dag, root, &mut memo)
}

/// Rollback token restoring `dag` and `tree_nodes` if post-stitch cap accounting fails.
pub(crate) struct StitchUndo {
    dag_mark: usize,
    tree_undo: BTreeMap<space_node::NodeId, Option<cert::BranchRecord>>,
}

impl StitchUndo {
    pub(crate) fn rollback(
        self,
        dag: &mut dag::ProofDag,
        tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    ) {
        dag.truncate(self.dag_mark);
        for (nid, prev) in self.tree_undo {
            match prev {
                Some(rec) => {
                    tree_nodes.insert(nid, rec);
                }
                None => {
                    tree_nodes.remove(&nid);
                }
            }
        }
    }
}

/// Stitches completed [`stitch::WorkerProofFragment`] batches into `dag` and `tree_nodes`,
/// in ascending canonical [`milp_core::clock::WorkerId`] order (`0..W`), returning a
/// [`StitchUndo`] token so callers can revert committed mutations if a subsequent `proof_cap`
/// check fails.
///
/// Validates strict acyclicity (`local_dep < step_index`, `global_dep < committed_len`),
/// merges partial open-node children consistently, and forbids conflicting worker ownership
/// across closed leaves or branches.
pub(crate) fn stitch_epoch_fragments_undo(
    dag: &mut dag::ProofDag,
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    mut fragments: Vec<stitch::WorkerProofFragment>,
) -> Result<(u64, StitchUndo), cert::ViprError> {
    if fragments.is_empty() {
        return Ok((
            0,
            StitchUndo {
                dag_mark: dag.nodes().len(),
                tree_undo: BTreeMap::new(),
            },
        ));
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

    let dag_mark = dag.nodes().len();
    let mut tree_undo: BTreeMap<space_node::NodeId, Option<cert::BranchRecord>> = BTreeMap::new();
    let result = (|| -> Result<u64, cert::ViprError> {
        let mut new_node_bytes = 0_u64;
        for frag in fragments {
            validate_fragment_tree_structure(tree_nodes, &frag.tree_nodes)?;
            let local_to_global = append_fragment_steps(dag, tree_nodes, &frag)?;
            new_node_bytes = new_node_bytes.saturating_add(merge_fragment_tree(
                dag,
                tree_nodes,
                &mut tree_undo,
                frag,
                &local_to_global,
            )?);
        }
        Ok(new_node_bytes)
    })();

    let undo = StitchUndo {
        dag_mark,
        tree_undo,
    };
    match result {
        Ok(new_node_bytes) => Ok((new_node_bytes, undo)),
        Err(err) => {
            undo.rollback(dag, tree_nodes);
            Err(err)
        }
    }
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
        let parent = match ctx.tree_nodes.get(&cur) {
            Some(rec) => rec.parent,
            None => ctx.frag_nodes.get(&cur).and_then(|r| r.parent),
        };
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

fn resolve_ref(
    ctx: &RemapCtx<'_>,
    step_ref: stitch::FragStepRef,
    cur_idx: usize,
    local_to_global: &[basis::ProofStepId],
) -> Result<(basis::ProofStepId, dag::StepScope), cert::ViprError> {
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
    Ok((global_id, target_scope))
}

fn remap_ref(
    ctx: &RemapCtx<'_>,
    step_ref: stitch::FragStepRef,
    step_scope: dag::StepScope,
    cur_idx: usize,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    let (global_id, target_scope) = resolve_ref(ctx, step_ref, cur_idx, local_to_global)?;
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

fn remap_completed_ref_scoped(
    ctx: &RemapCtx<'_>,
    step_ref: stitch::FragStepRef,
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    let global_id = remap_completed_ref(step_ref, ctx.committed_len, local_to_global)?;
    let target_scope = ctx
        .dag
        .step_scope(global_id)
        .ok_or(cert::ViprError::UnknownReference)?;
    check_scope_access(ctx, owner_scope, target_scope)?;
    Ok(global_id)
}

fn remap_step_kind(
    ctx: &RemapCtx<'_>,
    kind: &stitch::FragStepKind,
    step_scope: dag::StepScope,
    cur_idx: usize,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofNodeKind, cert::ViprError> {
    match kind {
        stitch::FragStepKind::Assumption { constraint, scope } => {
            if step_scope == dag::StepScope::Global {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "assumption step cannot have global scope",
                ));
            }
            if *scope != step_scope {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "assumption inner scope does not match fragment step scope",
                ));
            }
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
            if step_scope == dag::StepScope::Global {
                let (d1, s_d1) = resolve_ref(ctx, *first_derived, cur_idx, local_to_global)?;
                let (a1, s_a1) = resolve_ref(ctx, *first_asm, cur_idx, local_to_global)?;
                let (d2, s_d2) = resolve_ref(ctx, *second_derived, cur_idx, local_to_global)?;
                let (a2, s_a2) = resolve_ref(ctx, *second_asm, cur_idx, local_to_global)?;
                let all_global = s_d1 == dag::StepScope::Global
                    && s_a1 == dag::StepScope::Global
                    && s_d2 == dag::StepScope::Global
                    && s_a2 == dag::StepScope::Global;
                if !all_global {
                    for target_scope in [s_d1, s_a1, s_d2, s_a2] {
                        check_scope_access(ctx, dag::StepScope::Cutoff, target_scope)?;
                    }
                    unsplit_check::verify_global_unsplit_discharge(ctx.dag, d1, a1, d2, a2)?;
                }
                Ok(basis::ProofNodeKind::Unsplit {
                    constraint: constraint.clone(),
                    first_derived: d1,
                    first_asm: a1,
                    second_derived: d2,
                    second_asm: a2,
                })
            } else {
                Ok(basis::ProofNodeKind::Unsplit {
                    constraint: constraint.clone(),
                    first_derived: remap_ref(
                        ctx,
                        *first_derived,
                        step_scope,
                        cur_idx,
                        local_to_global,
                    )?,
                    first_asm: remap_ref(ctx, *first_asm, step_scope, cur_idx, local_to_global)?,
                    second_derived: remap_ref(
                        ctx,
                        *second_derived,
                        step_scope,
                        cur_idx,
                        local_to_global,
                    )?,
                    second_asm: remap_ref(ctx, *second_asm, step_scope, cur_idx, local_to_global)?,
                })
            }
        }
    }
}

fn validate_fragment_tree_structure(
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
) -> Result<(), cert::ViprError> {
    for (&nid, rec) in frag_nodes {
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
                if let Some(frag_child) = frag_nodes.get(&child)
                    && frag_child.parent != Some(nid)
                {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "branch child has conflicting parent in fragment",
                    ));
                }
            }
        }

        if let Some(existing) = tree_nodes.get(&nid) {
            if rec.parent.is_some() && existing.parent != rec.parent {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting parent node during fragment merge",
                ));
            }
            if rec.children.is_some() && (existing.leaf_claim.is_some() || rec.leaf_claim.is_some())
            {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "node cannot have both branch children and a leaf claim",
                ));
            }
            if rec.leaf_claim.is_some() && existing.children.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "node cannot have both branch children and a leaf claim",
                ));
            }
            if rec.children.is_some() && existing.children.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "duplicate branch children during fragment merge",
                ));
            }
            if rec.leaf_claim.is_some() && existing.leaf_claim.is_some() {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "duplicate leaf claim during fragment merge",
                ));
            }
            continue;
        }

        if rec.children.is_some() && rec.leaf_claim.is_some() {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "new node cannot have both branch children and a leaf claim",
            ));
        }

        if let Some(parent_id) = rec.parent {
            let declared_children = if let Some(existing_parent) = tree_nodes.get(&parent_id) {
                if existing_parent.leaf_claim.is_some() {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "new node cannot attach to a closed leaf parent",
                    ));
                }
                existing_parent
                    .children
                    .or_else(|| frag_nodes.get(&parent_id).and_then(|p| p.children))
            } else if let Some(frag_parent) = frag_nodes.get(&parent_id) {
                if frag_parent.leaf_claim.is_some() {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "new node cannot attach to a closed leaf parent",
                    ));
                }
                frag_parent.children
            } else {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "new node parent does not exist in tree or fragment",
                ));
            };
            match declared_children {
                Some([(c0, _), (c1, _)]) if nid == c0 || nid == c1 => {}
                Some(_) => {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "new node parent already has different branch children",
                    ));
                }
                None => {
                    return Err(cert::ViprError::ConflictingTreeUpdate(
                        "new node cannot attach to an unbranched open parent",
                    ));
                }
            }
        }
    }

    let mut verified: BTreeSet<space_node::NodeId> = BTreeSet::new();
    let mut visiting: BTreeSet<space_node::NodeId> = BTreeSet::new();
    for &nid in frag_nodes.keys() {
        if tree_nodes.contains_key(&nid) || verified.contains(&nid) {
            continue;
        }
        visiting.clear();
        let mut cur = nid;
        loop {
            if tree_nodes.contains_key(&cur) || verified.contains(&cur) {
                break;
            }
            if !visiting.insert(cur) {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "cyclic parent link in fragment",
                ));
            }
            let Some(parent_id) = frag_nodes.get(&cur).and_then(|r| r.parent) else {
                break;
            };
            cur = parent_id;
        }
        verified.extend(visiting.iter().copied());
    }

    Ok(())
}

fn merge_fragment_tree(
    dag: &dag::ProofDag,
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    tree_undo: &mut BTreeMap<space_node::NodeId, Option<cert::BranchRecord>>,
    frag: stitch::WorkerProofFragment,
    local_to_global: &[basis::ProofStepId],
) -> Result<u64, cert::ViprError> {
    let committed_len = frag.committed_len();
    let mut prepared = Vec::with_capacity(frag.tree_nodes.len());
    {
        let ctx = RemapCtx {
            dag,
            tree_nodes,
            frag_nodes: &frag.tree_nodes,
            committed_len,
        };
        for (&nid, rec) in &frag.tree_nodes {
            let owner_scope = dag::StepScope::Node(nid);
            let mapped_asm = rec
                .asm_step
                .map(|r| remap_completed_ref_scoped(&ctx, r, owner_scope, local_to_global))
                .transpose()?;
            let mapped_claim = rec
                .leaf_claim
                .as_ref()
                .map(|c| remap_claim(&ctx, c, owner_scope, local_to_global))
                .transpose()?;
            let mapped_bounds =
                remap_bounds(&ctx, &rec.active_bounds, owner_scope, local_to_global)?;
            prepared.push((
                nid,
                cert::BranchRecord {
                    parent: rec.parent,
                    asm_step: mapped_asm,
                    children: rec.children,
                    leaf_claim: mapped_claim,
                    active_bounds: mapped_bounds,
                },
            ));
        }
    }

    let mut new_node_bytes = 0_u64;
    for (nid, new_rec) in prepared {
        if let Some(existing) = tree_nodes.get_mut(&nid) {
            if new_rec.asm_step.is_some() && existing.asm_step != new_rec.asm_step {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting branch assumption step during fragment merge",
                ));
            }
            if existing.active_bounds != new_rec.active_bounds {
                return Err(cert::ViprError::ConflictingTreeUpdate(
                    "conflicting active column bounds during fragment merge",
                ));
            }
            if let Some(children) = new_rec.children {
                tree_undo
                    .entry(nid)
                    .or_insert_with(|| Some(existing.clone()));
                existing.children = Some(children);
            }
            if let Some(claim) = new_rec.leaf_claim {
                tree_undo
                    .entry(nid)
                    .or_insert_with(|| Some(existing.clone()));
                existing.leaf_claim = Some(claim);
            }
            continue;
        }

        new_node_bytes =
            new_node_bytes.saturating_add(cert::estimate_branch_record_bytes(&new_rec));
        tree_undo.entry(nid).or_insert(None);
        tree_nodes.insert(nid, new_rec);
    }

    Ok(new_node_bytes)
}

fn remap_claim(
    ctx: &RemapCtx<'_>,
    claim: &stitch::FragProvedClaim,
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProvedClaim, cert::ViprError> {
    match claim {
        stitch::FragProvedClaim::Absurd(r) => {
            let step = remap_completed_ref_scoped(ctx, *r, owner_scope, local_to_global)?;
            Ok(basis::ProvedClaim::Absurd(step))
        }
        stitch::FragProvedClaim::Bound { step, bound } => {
            let global = remap_completed_ref_scoped(ctx, *step, owner_scope, local_to_global)?;
            Ok(basis::ProvedClaim::Bound {
                step: global,
                bound: bound.clone(),
            })
        }
    }
}

fn remap_bounds(
    ctx: &RemapCtx<'_>,
    bounds: &stitch::FragmentActiveBounds,
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::NodeActiveBounds, cert::ViprError> {
    let mut lower = Vec::with_capacity(bounds.lower.len());
    for entry in &bounds.lower {
        let mapped = entry
            .as_ref()
            .map(|(r, val)| {
                remap_completed_ref_scoped(ctx, *r, owner_scope, local_to_global)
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
                remap_completed_ref_scoped(ctx, *r, owner_scope, local_to_global)
                    .map(|step| basis::ActiveBound::new(step, val.clone()))
            })
            .transpose()?;
        upper.push(mapped);
    }

    Ok(basis::NodeActiveBounds { lower, upper })
}
