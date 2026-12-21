//! Two-pass iterative VIPR 1.0 proof emitter using explicit `Vec` workstacks.
//!
//! Avoids all recursion and guarantees strictly topological `dep_line < cur_line` emission order
//! with exact `last_use` line lifetimes streamed through [`format_vipr::writer::Writer`].

use std::collections::BTreeMap;
use std::io;

use num_traits::Zero as _;

use milp_format::vipr as format_vipr;

use crate::{self as cert, basis, dag};

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitMark {
    Unvisited,
    Visiting,
    Visited,
}

struct CappedVec {
    buf: Vec<u8>,
    cap: u64,
    exceeded: bool,
}

impl CappedVec {
    const fn new(cap: u64) -> Self {
        Self {
            buf: Vec::new(),
            cap,
            exceeded: false,
        }
    }
}

impl io::Write for CappedVec {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let cur = u64::try_from(self.buf.len()).unwrap_or(u64::MAX);
        let add = u64::try_from(data.len()).unwrap_or(u64::MAX);
        let next = cur.saturating_add(add);
        if next > self.cap {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "VIPR proof cap exceeded",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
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
    witness: Option<&[(usize, num_rational::BigRational)]>,
    proof_cap: u64,
) -> Result<Vec<u8>, cert::ViprError> {
    let mut derived = format_vipr::writer::Lines::new();
    let writer_claim = match claim {
        None => format_vipr::writer::Claim::Range {
            lower: None,
            upper: witness.map(|pt| eval_objective(proof_dag.vipr_problem().objective(), pt)),
        },
        Some(basis::ProvedClaim::Absurd(root)) => {
            if witness.is_some() {
                return Err(cert::ViprError::InfeasibleWithWitness);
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
    let mut capped = CappedVec::new(proof_cap);
    if let Err(err) = writer.write_to(&mut capped) {
        if capped.exceeded {
            return Err(cert::ViprError::ProofCapExceeded { cap: proof_cap });
        }
        return Err(cert::ViprError::Serialization(err.to_string()));
    }

    Ok(capped.buf)
}

fn emit_subdag(
    proof_dag: &dag::ProofDag,
    root: basis::ProofStepId,
    proof_cap: u64,
    lines: &mut format_vipr::writer::Lines,
) -> Result<(), cert::ViprError> {
    let total_nodes = proof_dag.nodes().len();
    if root.index() >= total_nodes {
        return Err(cert::ViprError::UnknownReference);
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
                    return Err(cert::ViprError::UnknownReference);
                };
                match mark {
                    VisitMark::Visited => continue,
                    VisitMark::Visiting => return Err(cert::ViprError::CyclicProofDag),
                    VisitMark::Unvisited => {}
                }
                let node = proof_dag.get(id).ok_or(cert::ViprError::UnknownReference)?;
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
                    let assigned = proof_dag
                        .initial_con_count()
                        .checked_add(
                            u64::try_from(postorder.len())
                                .map_err(|_| cert::ViprError::CapacityOverflow)?,
                        )
                        .ok_or(cert::ViprError::CapacityOverflow)?;
                    if let Some(slot) = line_of.get_mut(idx) {
                        *slot = Some(assigned);
                    }
                    postorder.push(id);
                }
            }
        }
    }

    // Compute exact last_use lifetimes over emitted DER steps.
    let mut last_use: Vec<Option<u64>> = vec![None; total_nodes];
    for &parent_id in &postorder {
        let Some(parent_line) = line_of.get(parent_id.index()).and_then(|o| *o) else {
            return Err(cert::ViprError::UnknownReference);
        };
        let node = proof_dag
            .get(parent_id)
            .ok_or(cert::ViprError::UnknownReference)?;
        record_last_use(&node.kind, parent_line, &mut last_use);
    }
    if let Some(root_slot) = last_use.get_mut(root.index()) {
        *root_slot = None;
    }

    // Pass 2: Format and emit every postorder DER step iteratively.
    for (der_offset, &step_id) in postorder.iter().enumerate() {
        let node = proof_dag
            .get(step_id)
            .ok_or(cert::ViprError::UnknownReference)?;
        let lifetime = last_use.get(step_id.index()).copied().flatten();
        let name = format!("D{der_offset}");
        let derivation = format_derivation(&name, &node.kind, &line_of, lifetime)?;
        let formatted = format!("{derivation}");
        if !lines.push_line(&formatted, Some(proof_cap)) {
            return Err(cert::ViprError::ProofCapExceeded { cap: proof_cap });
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

fn record_last_use(kind: &basis::ProofNodeKind, parent_line: u64, last_use: &mut [Option<u64>]) {
    let mut touch = |dep: basis::ProofStepId| {
        if let Some(slot) = last_use.get_mut(dep.index())
            && slot.is_none_or(|cur| parent_line > cur)
        {
            *slot = Some(parent_line);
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
    lifetime: Option<u64>,
) -> Result<format_vipr::writer::Derivation, cert::ViprError> {
    let writer_lifetime = match lifetime {
        Some(line) => i64::try_from(line).map_err(|_| cert::ViprError::CapacityOverflow)?,
        None => -1,
    };
    let resolve = |id: basis::ProofStepId| -> Result<u64, cert::ViprError> {
        line_of
            .get(id.index())
            .and_then(|o| *o)
            .ok_or(cert::ViprError::UnknownReference)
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
        basis::ProofNodeKind::Axiom { .. } => Err(cert::ViprError::UnknownReference),
        basis::ProofNodeKind::Assumption { constraint } => {
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Asm,
                writer_lifetime,
            ))
        }
        basis::ProofNodeKind::Linear { constraint, terms } => {
            let resolved = merge_resolved_terms(terms, &resolve)?;
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Lin(resolved),
                writer_lifetime,
            ))
        }
        basis::ProofNodeKind::Rounded { constraint, terms } => {
            let resolved = merge_resolved_terms(terms, &resolve)?;
            Ok(format_vipr::writer::Derivation::with_lifetime(
                make_constraint(constraint),
                format_vipr::writer::Reason::Rnd(resolved),
                writer_lifetime,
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
            writer_lifetime,
        )),
    }
}

fn merge_resolved_terms<F>(
    terms: &[(basis::ProofStepId, num_rational::BigRational)],
    resolve: &F,
) -> Result<Vec<(u64, num_rational::BigRational)>, cert::ViprError>
where
    F: Fn(basis::ProofStepId) -> Result<u64, cert::ViprError>,
{
    let mut merged: BTreeMap<u64, num_rational::BigRational> = BTreeMap::new();
    for (dep, mult) in terms {
        let idx = resolve(*dep)?;
        let entry = merged
            .entry(idx)
            .or_insert_with(num_rational::BigRational::zero);
        *entry += mult;
    }

    Ok(merged
        .into_iter()
        .filter(|(_, mult)| !mult.is_zero())
        .collect())
}

fn eval_objective(
    obj: &[(usize, num_rational::BigRational)],
    point: &[(usize, num_rational::BigRational)],
) -> num_rational::BigRational {
    let mut sum = num_rational::BigRational::zero();
    for (col, coeff) in obj {
        if let Ok(idx) = point.binary_search_by_key(col, |(c, _)| *c)
            && let Some((_, val)) = point.get(idx)
        {
            sum += coeff * val;
        }
    }

    sum
}
