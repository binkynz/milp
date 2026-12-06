//! Two-pass iterative VIPR 1.0 proof emitter using explicit `Vec` workstacks.
//!
//! Avoids all recursion and requires no oversized OS thread stacks:
//! - Pass 1 executes an iterative `Enter`/`Exit` post-order traversal over [`dag::ProofDag`] to
//!   compute topological emission order and exact `last_use` line lifetimes.
//! - Pass 2 formats each step in post-order into [`format_vipr::writer::Lines`] while enforcing
//!   the configured byte cap and streams the final VIPR 1.0 document through
//!   [`format_vipr::writer::Writer`].

use num_rational::BigRational;
use num_traits::Zero as _;

use milp_format::vipr as format_vipr;

use crate::vipr;
use crate::vipr::{basis, dag};

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitMark {
    Unvisited,
    Visiting,
    Visited,
}

#[derive(Clone, Copy)]
enum DfsFrame {
    Enter(basis::ProofStepId),
    Exit(basis::ProofStepId),
}

/// Serializes the sub-DAG rooted at `claim` into VIPR 1.0 UTF-8 bytes under `proof_cap`.
///
/// Uses an iterative two-pass `Enter`/`Exit` DFS (`Vec` workstack) for both dependency discovery
/// and exact `last_use` lifetime calculation.
pub fn emit_vipr_bytes(
    proof_dag: &dag::ProofDag,
    claim: Option<&basis::ProvedClaim>,
    witness: Option<&[(usize, BigRational)]>,
    proof_cap: u64,
) -> Result<Vec<u8>, vipr::ViprError> {
    let mut derived = format_vipr::writer::Lines::new();
    let writer_claim = match claim {
        None => format_vipr::writer::Claim::Range {
            lower: None,
            upper: witness.map(|pt| eval_objective(proof_dag.vipr_problem().objective(), pt)),
        },
        Some(basis::ProvedClaim::Absurd(root)) => {
            if witness.is_some() {
                return Err(vipr::ViprError::InfeasibleWithWitness);
            }
            emit_subdag(proof_dag, *root, proof_cap, &mut derived)?;
            format_vipr::writer::Claim::Infeasible
        }
        Some(basis::ProvedClaim::Bound { step, bound }) => {
            emit_subdag(proof_dag, *step, proof_cap, &mut derived)?;
            let upper = witness.map(|pt| eval_objective(proof_dag.vipr_problem().objective(), pt));
            format_vipr::writer::Claim::Range {
                lower: Some(bound.clone()),
                upper,
            }
        }
    };

    let writer = format_vipr::writer::Writer::new(
        proof_dag.vipr_problem(),
        &derived,
        &writer_claim,
        witness,
    );
    let total_bytes = writer
        .byte_len()
        .map_err(|err| vipr::ViprError::Serialization(err.to_string()))?;
    if total_bytes > proof_cap {
        return Err(vipr::ViprError::ProofCapExceeded { cap: proof_cap });
    }

    let mut out = Vec::with_capacity(usize::try_from(total_bytes).unwrap_or(0));
    writer
        .write_to(&mut out)
        .map_err(|err| vipr::ViprError::Serialization(err.to_string()))?;

    Ok(out)
}

fn emit_subdag(
    proof_dag: &dag::ProofDag,
    root: basis::ProofStepId,
    proof_cap: u64,
    lines: &mut format_vipr::writer::Lines,
) -> Result<(), vipr::ViprError> {
    let total_nodes = proof_dag.nodes().len();
    if root.index() >= total_nodes {
        return Err(vipr::ViprError::UnknownReference);
    }

    let mut marks = vec![VisitMark::Unvisited; total_nodes];
    let mut line_of: Vec<Option<u64>> = vec![None; total_nodes];
    let mut postorder: Vec<basis::ProofStepId> = Vec::new();
    let mut stack: Vec<DfsFrame> = vec![DfsFrame::Enter(root)];

    // Pass 1: Iterative post-order discovery via explicit Enter/Exit stack.
    while let Some(frame) = stack.pop() {
        match frame {
            DfsFrame::Enter(id) => {
                let idx = id.index();
                let Some(mark) = marks.get(idx).copied() else {
                    return Err(vipr::ViprError::UnknownReference);
                };
                match mark {
                    VisitMark::Visited => continue,
                    VisitMark::Visiting => return Err(vipr::ViprError::CyclicProofDag),
                    VisitMark::Unvisited => {}
                }
                let node = proof_dag.get(id).ok_or(vipr::ViprError::UnknownReference)?;
                if let basis::ProofNodeKind::Axiom { line_index } = node.kind {
                    if let Some(m) = marks.get_mut(idx) {
                        *m = VisitMark::Visited;
                    }
                    if let Some(slot) = line_of.get_mut(idx) {
                        *slot = Some(line_index);
                    }
                    continue;
                }
                if let Some(m) = marks.get_mut(idx) {
                    *m = VisitMark::Visiting;
                }
                stack.push(DfsFrame::Exit(id));
                push_dependencies_reversed(&node.kind, &mut stack);
            }
            DfsFrame::Exit(id) => {
                let idx = id.index();
                if matches!(marks.get(idx), Some(VisitMark::Visiting)) {
                    if let Some(m) = marks.get_mut(idx) {
                        *m = VisitMark::Visited;
                    }
                    let assigned = proof_dag.initial_con_count().saturating_add(
                        u64::try_from(postorder.len())
                            .map_err(|_| vipr::ViprError::CapacityOverflow)?,
                    );
                    if let Some(slot) = line_of.get_mut(idx) {
                        *slot = Some(assigned);
                    }
                    postorder.push(id);
                }
            }
        }
    }

    // Compute exact last_use lifetimes over emitted DER steps.
    let mut last_use: Vec<i64> = vec![-1; total_nodes];
    for &parent_id in &postorder {
        let Some(parent_line_u64) = line_of.get(parent_id.index()).and_then(|o| *o) else {
            return Err(vipr::ViprError::UnknownReference);
        };
        let parent_line =
            i64::try_from(parent_line_u64).map_err(|_| vipr::ViprError::CapacityOverflow)?;
        let node = proof_dag
            .get(parent_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        record_last_use(&node.kind, parent_line, &mut last_use);
    }
    if let Some(root_slot) = last_use.get_mut(root.index()) {
        *root_slot = -1;
    }

    // Pass 2: Format and emit every postorder DER step iteratively.
    for (der_offset, &step_id) in postorder.iter().enumerate() {
        let node = proof_dag
            .get(step_id)
            .ok_or(vipr::ViprError::UnknownReference)?;
        let lifetime = last_use.get(step_id.index()).copied().unwrap_or(-1);
        let name = format!("D{der_offset}");
        let derivation = format_derivation(&name, &node.kind, &line_of, lifetime)?;
        let formatted = format!("{derivation}");
        if !lines.push_line(&formatted, Some(proof_cap)) {
            return Err(vipr::ViprError::ProofCapExceeded { cap: proof_cap });
        }
    }

    Ok(())
}

fn push_dependencies_reversed(kind: &basis::ProofNodeKind, stack: &mut Vec<DfsFrame>) {
    match kind {
        basis::ProofNodeKind::Axiom { .. } | basis::ProofNodeKind::Assumption { .. } => {}
        basis::ProofNodeKind::Linear { terms, .. }
        | basis::ProofNodeKind::Rounded { terms, .. } => {
            for (dep, _) in terms.iter().rev() {
                stack.push(DfsFrame::Enter(*dep));
            }
        }
        basis::ProofNodeKind::Unsplit {
            first_derived,
            first_asm,
            second_derived,
            second_asm,
            ..
        } => {
            stack.push(DfsFrame::Enter(*second_asm));
            stack.push(DfsFrame::Enter(*second_derived));
            stack.push(DfsFrame::Enter(*first_asm));
            stack.push(DfsFrame::Enter(*first_derived));
        }
    }
}

fn record_last_use(kind: &basis::ProofNodeKind, parent_line: i64, last_use: &mut [i64]) {
    let mut touch = |dep: basis::ProofStepId| {
        if let Some(slot) = last_use.get_mut(dep.index())
            && parent_line > *slot
        {
            *slot = parent_line;
        }
    };
    match kind {
        basis::ProofNodeKind::Axiom { .. } | basis::ProofNodeKind::Assumption { .. } => {}
        basis::ProofNodeKind::Linear { terms, .. }
        | basis::ProofNodeKind::Rounded { terms, .. } => {
            for &(dep, _) in terms {
                touch(dep);
            }
        }
        basis::ProofNodeKind::Unsplit {
            first_derived,
            first_asm,
            second_derived,
            second_asm,
            ..
        } => {
            touch(*first_derived);
            touch(*first_asm);
            touch(*second_derived);
            touch(*second_asm);
        }
    }
}

fn format_derivation(
    name: &str,
    kind: &basis::ProofNodeKind,
    line_of: &[Option<u64>],
    lifetime: i64,
) -> Result<format_vipr::writer::Derivation, vipr::ViprError> {
    let resolve = |id: basis::ProofStepId| -> Result<u64, vipr::ViprError> {
        line_of
            .get(id.index())
            .and_then(|o| *o)
            .ok_or(vipr::ViprError::UnknownReference)
    };
    let make_constraint = |spec: &basis::ViprConstraintSpec| {
        format_vipr::writer::Constraint::new(
            name.to_owned(),
            spec.sense.to_writer(),
            spec.rhs.clone(),
            spec.terms.clone(),
        )
    };

    match kind {
        basis::ProofNodeKind::Axiom { .. } => Err(vipr::ViprError::UnknownReference),
        basis::ProofNodeKind::Assumption { constraint } => {
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Asm,
                lifetime,
            ))
        }
        basis::ProofNodeKind::Linear { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((resolve(*dep)?, mult.clone()));
            }
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Lin(resolved),
                lifetime,
            ))
        }
        basis::ProofNodeKind::Rounded { constraint, terms } => {
            let mut resolved = Vec::with_capacity(terms.len());
            for (dep, mult) in terms {
                resolved.push((resolve(*dep)?, mult.clone()));
            }
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Rnd(resolved),
                lifetime,
            ))
        }
        basis::ProofNodeKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        } => Ok(format_vipr::writer::Derivation::with_lifetime(
            make_constraint(constraint),
            format_vipr::writer::Reason::Uns {
                first: (resolve(*first_derived)?, resolve(*first_asm)?),
                second: (resolve(*second_derived)?, resolve(*second_asm)?),
            },
            lifetime,
        )),
    }
}

fn eval_objective(obj: &[(usize, BigRational)], point: &[(usize, BigRational)]) -> BigRational {
    let mut sum = BigRational::zero();
    for (col, coeff) in obj {
        if let Ok(idx) = point.binary_search_by_key(col, |(c, _)| *c)
            && let Some((_, val)) = point.get(idx)
        {
            sum += coeff * val;
        }
    }

    sum
}
