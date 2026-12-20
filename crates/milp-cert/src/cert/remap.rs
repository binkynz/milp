//! Deterministic barrier stitching and topological step remapping for parallel VIPR trees.
//! [`dag::ProofDag`] and branch-and-bound tree.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::space::node as space_node;

use crate::cert::{self, basis, dag, stitch};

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
) -> Result<(), cert::ViprError> {
    if fragments.is_empty() {
        return Ok(());
    }

    fragments.sort_by_key(stitch::WorkerProofFragment::worker);
    let mut seen_workers = BTreeSet::new();
    let dag_len = dag.committed_len()?;
    for frag in &fragments {
        if !seen_workers.insert(frag.worker()) {
            return Err(cert::ViprError::CyclicProofDag);
        }
        if frag.committed_len() > dag_len {
            return Err(cert::ViprError::UnknownReference);
        }
    }

    for frag in fragments {
        let local_to_global = append_fragment_steps(dag, &frag)?;
        merge_fragment_tree(tree_nodes, frag, &local_to_global)?;
    }

    Ok(())
}

fn append_fragment_steps(
    dag: &mut dag::ProofDag,
    frag: &stitch::WorkerProofFragment,
) -> Result<Vec<basis::ProofStepId>, cert::ViprError> {
    let committed_len = frag.committed_len();
    let mut local_to_global: Vec<basis::ProofStepId> = Vec::with_capacity(frag.nodes().len());

    for (cur_idx, step) in frag.nodes().iter().enumerate() {
        let kind = remap_step_kind(dag, &step.kind, cur_idx, committed_len, &local_to_global)?;
        let global_id = dag.push_with_scope(kind, step.scope)?;
        local_to_global.push(global_id);
    }

    Ok(local_to_global)
}

fn remap_ref(
    dag: &dag::ProofDag,
    step_ref: stitch::FragStepRef,
    cur_idx: usize,
    committed_len: u32,
    local_to_global: &[basis::ProofStepId],
) -> Result<basis::ProofStepId, cert::ViprError> {
    match step_ref {
        stitch::FragStepRef::Global(id) => {
            if id.get() >= committed_len || dag.step_scope(id).is_none() {
                return Err(cert::ViprError::UnknownReference);
            }
            Ok(id)
        }
        stitch::FragStepRef::Local(local) => {
            if local.index() >= cur_idx {
                return Err(cert::ViprError::CyclicProofDag);
            }
            local_to_global
                .get(local.index())
                .copied()
                .ok_or(cert::ViprError::UnknownReference)
        }
    }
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
    dag: &dag::ProofDag,
    kind: &stitch::FragStepKind,
    cur_idx: usize,
    committed_len: u32,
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
                let global = remap_ref(dag, *r, cur_idx, committed_len, local_to_global)?;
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
                let global = remap_ref(dag, *r, cur_idx, committed_len, local_to_global)?;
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
        } => Ok(basis::ProofNodeKind::Unsplit {
            constraint: constraint.clone(),
            first_derived: remap_ref(dag, *first_derived, cur_idx, committed_len, local_to_global)?,
            first_asm: remap_ref(dag, *first_asm, cur_idx, committed_len, local_to_global)?,
            second_derived: remap_ref(
                dag,
                *second_derived,
                cur_idx,
                committed_len,
                local_to_global,
            )?,
            second_asm: remap_ref(dag, *second_asm, cur_idx, committed_len, local_to_global)?,
        }),
    }
}

fn merge_fragment_tree(
    tree_nodes: &mut BTreeMap<space_node::NodeId, cert::BranchRecord>,
    frag: stitch::WorkerProofFragment,
    local_to_global: &[basis::ProofStepId],
) -> Result<(), cert::ViprError> {
    let committed_len = frag.committed_len();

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

        if let Some(existing) = tree_nodes.get_mut(&nid) {
            if rec.parent.is_some() && existing.parent != rec.parent {
                return Err(cert::ViprError::CyclicProofDag);
            }
            if let Some(children) = rec.children {
                if existing.children.is_some() {
                    return Err(cert::ViprError::CyclicProofDag);
                }
                existing.children = Some(children);
            }
            if let Some(claim) = mapped_claim {
                if existing.leaf_claim.is_some() {
                    return Err(cert::ViprError::CyclicProofDag);
                }
                existing.leaf_claim = Some(claim);
            }
            continue;
        }

        tree_nodes.insert(
            nid,
            cert::BranchRecord {
                parent: rec.parent,
                asm_step: mapped_asm,
                children: rec.children,
                leaf_claim: mapped_claim,
                active_bounds: mapped_bounds,
            },
        );
    }

    Ok(())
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
