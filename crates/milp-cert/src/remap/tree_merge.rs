//! Search-tree validation and ownership-conflict-free merging for worker proof fragments.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::space::node as space_node;

use crate::{self as cert, basis, dag, stitch};

enum MappedBounds {
    New {
        lower: Vec<Option<basis::ProofStepId>>,
        upper: Vec<Option<basis::ProofStepId>>,
    },
    ExistingMatches(bool),
}

struct MappedNodeRefs {
    asm_step: Option<basis::ProofStepId>,
    claim_step: Option<basis::ProofStepId>,
    bounds: MappedBounds,
}

pub(super) fn validate_fragment_tree_structure(
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
) -> Result<(), cert::ViprError> {
    for (&nid, rec) in frag_nodes {
        if let Some(children) = rec.children {
            validate_node_children(nid, children, tree_nodes, frag_nodes)?;
        }
        if let Some(existing) = tree_nodes.get(&nid) {
            validate_existing_node_merge(existing, rec)?;
            continue;
        }
        if rec.children.is_some() && rec.leaf_claim.is_some() {
            return Err(cert::ViprError::ConflictingTreeUpdate(
                "new node cannot have both branch children and a leaf claim",
            ));
        }
        if let Some(parent_id) = rec.parent {
            validate_new_node_parent(nid, parent_id, tree_nodes, frag_nodes)?;
        }
    }

    validate_no_parent_cycles(tree_nodes, frag_nodes)
}

fn validate_node_children(
    nid: space_node::NodeId,
    children: [(space_node::NodeId, domain::Side); 2],
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
) -> Result<(), cert::ViprError> {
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
    Ok(())
}

fn validate_existing_node_merge(
    existing: &cert::BranchRecord,
    rec: &stitch::FragBranchRecord,
) -> Result<(), cert::ViprError> {
    if rec.parent.is_some() && existing.parent != rec.parent {
        return Err(cert::ViprError::ConflictingTreeUpdate(
            "conflicting parent node during fragment merge",
        ));
    }
    if rec.children.is_some() && (existing.leaf_claim.is_some() || rec.leaf_claim.is_some()) {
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
    Ok(())
}

fn validate_new_node_parent(
    nid: space_node::NodeId,
    parent_id: space_node::NodeId,
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
) -> Result<(), cert::ViprError> {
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
        Some([(c0, _), (c1, _)]) if nid == c0 || nid == c1 => Ok(()),
        Some(_) => Err(cert::ViprError::ConflictingTreeUpdate(
            "new node parent already has different branch children",
        )),
        None => Err(cert::ViprError::ConflictingTreeUpdate(
            "new node cannot attach to an unbranched open parent",
        )),
    }
}

fn validate_no_parent_cycles(
    tree_nodes: &BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
) -> Result<(), cert::ViprError> {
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

fn remap_fragment_nodes(
    ctx: &super::RemapCtx<'_>,
    frag_nodes: &BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
    local_to_global: &[basis::ProofStepId],
) -> Result<Vec<MappedNodeRefs>, cert::ViprError> {
    let mut mapped_refs = Vec::with_capacity(frag_nodes.len());
    for (&nid, rec) in frag_nodes {
        let owner_scope = dag::StepScope::Node(nid);
        let asm_step = rec
            .asm_step
            .map(|r| super::remap_completed_ref_scoped(ctx, r, owner_scope, local_to_global))
            .transpose()?;
        let claim_step = rec
            .leaf_claim
            .as_ref()
            .map(|c| remap_claim_step(ctx, c, owner_scope, local_to_global))
            .transpose()?;
        let bounds = match ctx.tree_nodes.get(&nid) {
            Some(existing) => MappedBounds::ExistingMatches(check_existing_bounds(
                ctx,
                &existing.active_bounds,
                &rec.active_bounds,
                owner_scope,
                local_to_global,
            )?),
            None => MappedBounds::New {
                lower: map_bound_steps(
                    ctx,
                    &rec.active_bounds.lower,
                    owner_scope,
                    local_to_global,
                )?,
                upper: map_bound_steps(
                    ctx,
                    &rec.active_bounds.upper,
                    owner_scope,
                    local_to_global,
                )?,
            },
        };
        mapped_refs.push(MappedNodeRefs {
            asm_step,
            claim_step,
            bounds,
        });
    }
    Ok(mapped_refs)
}

fn merge_existing_node_record(
    nid: space_node::NodeId,
    existing: &mut cert::BranchRecord,
    children: Option<[(space_node::NodeId, domain::Side); 2]>,
    leaf_claim: Option<basis::ProvedClaim>,
    mapped: &MappedNodeRefs,
    tree_undo: &mut BTreeMap<space_node::NodeId, Option<cert::BranchRecord>>,
) -> Result<(), cert::ViprError> {
    if mapped.asm_step.is_some() && existing.asm_step != mapped.asm_step {
        return Err(cert::ViprError::ConflictingTreeUpdate(
            "conflicting branch assumption step during fragment merge",
        ));
    }
    if !matches!(mapped.bounds, MappedBounds::ExistingMatches(true)) {
        return Err(cert::ViprError::ConflictingTreeUpdate(
            "conflicting active column bounds during fragment merge",
        ));
    }
    if let Some(children) = children {
        tree_undo
            .entry(nid)
            .or_insert_with(|| Some(existing.clone()));
        existing.children = Some(children);
    }
    if let Some(claim) = leaf_claim {
        tree_undo
            .entry(nid)
            .or_insert_with(|| Some(existing.clone()));
        existing.leaf_claim = Some(claim);
    }
    Ok(())
}

pub(super) fn merge_fragment_tree(
    dag: &dag::ProofDag,
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    tree_undo: &mut BTreeMap<space_node::NodeId, Option<cert::BranchRecord>>,
    frag_nodes: BTreeMap<space_node::NodeId, stitch::FragBranchRecord>,
    committed_len: u32,
    local_to_global: &[basis::ProofStepId],
) -> Result<u64, cert::ViprError> {
    let mapped_refs = {
        let ctx = super::RemapCtx {
            dag,
            tree_nodes,
            frag_nodes: &frag_nodes,
            committed_len,
        };
        remap_fragment_nodes(&ctx, &frag_nodes, local_to_global)?
    };

    let mut new_node_bytes = 0_u64;
    for ((nid, rec), mapped) in frag_nodes.into_iter().zip(mapped_refs) {
        let leaf_claim = match (rec.leaf_claim, mapped.claim_step) {
            (Some(stitch::FragProvedClaim::Absurd(_)), Some(step)) => {
                Some(basis::ProvedClaim::Absurd(step))
            }
            (Some(stitch::FragProvedClaim::Bound { bound, .. }), Some(step)) => {
                Some(basis::ProvedClaim::Bound { step, bound })
            }
            (None, None) => None,
            _ => return Err(cert::ViprError::UnknownReference),
        };

        if let Some(existing) = tree_nodes.get_mut(&nid) {
            merge_existing_node_record(
                nid,
                existing,
                rec.children,
                leaf_claim,
                &mapped,
                tree_undo,
            )?;
            continue;
        }

        let MappedBounds::New { lower, upper } = mapped.bounds else {
            return Err(cert::ViprError::UnknownReference);
        };
        let active_bounds = basis::NodeActiveBounds {
            lower: zip_bound_vec(rec.active_bounds.lower, lower)?,
            upper: zip_bound_vec(rec.active_bounds.upper, upper)?,
        };
        let new_rec = cert::BranchRecord {
            parent: rec.parent,
            asm_step: mapped.asm_step,
            children: rec.children,
            leaf_claim,
            active_bounds,
        };
        new_node_bytes =
            new_node_bytes.saturating_add(cert::estimate_branch_record_bytes(&new_rec));
        tree_undo.entry(nid).or_insert(None);
        tree_nodes.insert(nid, new_rec);
    }

    Ok(new_node_bytes)
}

fn remap_claim_step(
    ctx: &super::RemapCtx<'_>,
    claim: &stitch::FragProvedClaim,
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    let step_ref = match claim {
        stitch::FragProvedClaim::Absurd(r) => *r,
        stitch::FragProvedClaim::Bound { step, .. } => *step,
    };
    super::remap_completed_ref_scoped(ctx, step_ref, owner_scope, local_to_global)
}

fn check_existing_bounds_side(
    ctx: &super::RemapCtx<'_>,
    existing: &[Option<basis::ActiveBound>],
    frag: &[Option<(stitch::FragStepRef, num_rational::BigRational)>],
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<bool, cert::ViprError> {
    let mut matches = existing.len() == frag.len();
    for (idx, entry) in frag.iter().enumerate() {
        let existing_slot = existing.get(idx).and_then(|o| o.as_ref());
        match entry {
            Some((r, val)) => {
                let step =
                    super::remap_completed_ref_scoped(ctx, *r, owner_scope, local_to_global)?;
                matches &= existing_slot.is_some_and(|e| e.step == step && e.value == *val);
            }
            None => {
                matches &= existing_slot.is_none();
            }
        }
    }
    Ok(matches)
}

fn check_existing_bounds(
    ctx: &super::RemapCtx<'_>,
    existing: &basis::NodeActiveBounds,
    frag: &stitch::FragmentActiveBounds,
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<bool, cert::ViprError> {
    let lo_ok = check_existing_bounds_side(
        ctx,
        &existing.lower,
        &frag.lower,
        owner_scope,
        local_to_global,
    )?;
    let hi_ok = check_existing_bounds_side(
        ctx,
        &existing.upper,
        &frag.upper,
        owner_scope,
        local_to_global,
    )?;
    Ok(lo_ok && hi_ok)
}

fn map_bound_steps(
    ctx: &super::RemapCtx<'_>,
    entries: &[Option<(stitch::FragStepRef, num_rational::BigRational)>],
    owner_scope: dag::StepScope,
    local_to_global: &[basis::ProofStepId],
) -> Result<Vec<Option<basis::ProofStepId>>, cert::ViprError> {
    let mut steps = Vec::with_capacity(entries.len());
    for entry in entries {
        let mapped = entry
            .as_ref()
            .map(|(r, _)| super::remap_completed_ref_scoped(ctx, *r, owner_scope, local_to_global))
            .transpose()?;
        steps.push(mapped);
    }
    Ok(steps)
}

fn zip_bound_vec(
    entries: Vec<Option<(stitch::FragStepRef, num_rational::BigRational)>>,
    steps: Vec<Option<basis::ProofStepId>>,
) -> Result<Vec<Option<basis::ActiveBound>>, cert::ViprError> {
    if entries.len() != steps.len() {
        return Err(cert::ViprError::UnknownReference);
    }
    let mut out = Vec::with_capacity(entries.len());
    for (entry, step) in entries.into_iter().zip(steps) {
        match (entry, step) {
            (Some((_, val)), Some(s)) => out.push(Some(basis::ActiveBound::new(s, val))),
            (None, None) => out.push(None),
            _ => return Err(cert::ViprError::UnknownReference),
        }
    }
    Ok(out)
}
