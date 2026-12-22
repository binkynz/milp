//! Two-pass iterative VIPR 1.0 proof emitter using explicit `Vec` workstacks.
//!
//! Avoids all recursion and guarantees strictly topological `dep_line < cur_line` emission order
//! with exact `last_use` line lifetimes streamed through [`format_vipr::writer::Writer`].

use std::fmt::Write as _;
use std::io;

use num_traits::{ToPrimitive as _, Zero as _};

use milp_format::vipr as format_vipr;

use crate::{self as cert, basis, dag};

const UNVISITED: u64 = u64::MAX;
const VISITING: u64 = u64::MAX - 1;
const NO_LAST_USE: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct StepSlot {
    line: u64,
    last_use: u64,
}

impl StepSlot {
    const UNVISITED: Self = Self {
        line: UNVISITED,
        last_use: NO_LAST_USE,
    };
}

struct CappedVec {
    buf: Vec<u8>,
    cap: u64,
    exceeded: bool,
}

impl CappedVec {
    fn with_capacity(cap: u64, hint: usize) -> Self {
        Self {
            buf: Vec::with_capacity(hint),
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

struct FormatScratch<'a> {
    line_buf: String,
    terms_buf: String,
    resolved_buf: Vec<(u64, &'a num_rational::BigRational)>,
}

impl FormatScratch<'_> {
    fn new() -> Self {
        Self {
            line_buf: String::new(),
            terms_buf: String::new(),
            resolved_buf: Vec::new(),
        }
    }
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
    let hint = usize::try_from(derived.bytes().min(proof_cap)).unwrap_or(0);
    let mut capped = CappedVec::with_capacity(proof_cap, hint);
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

    let mut slots = vec![StepSlot::UNVISITED; total_nodes];
    let mut postorder: Vec<basis::ProofStepId> = Vec::new();
    let mut stack: Vec<DfsFrame> = vec![DfsFrame::Enter(root)];
    let initial_con = proof_dag.initial_con_count();

    // Pass 1: Iterative post-order discovery via explicit Enter/Exit stack.
    while let Some(frame) = stack.pop() {
        match frame {
            DfsFrame::Enter(id) => {
                let idx = id.index();
                let Some(slot) = slots.get_mut(idx) else {
                    return Err(cert::ViprError::UnknownReference);
                };
                if slot.line < VISITING {
                    continue;
                }
                if slot.line == VISITING {
                    return Err(cert::ViprError::CyclicProofDag);
                }
                let node = proof_dag.get(id).ok_or(cert::ViprError::UnknownReference)?;
                if let basis::ProofNodeKind::Axiom { line_index } = node.kind {
                    if line_index >= VISITING {
                        return Err(cert::ViprError::CapacityOverflow);
                    }
                    slot.line = line_index;
                    continue;
                }
                slot.line = VISITING;
                stack.push(DfsFrame::Exit(id));
                push_dependencies_reversed(&node.kind, &mut stack);
            }
            DfsFrame::Exit(id) => {
                let idx = id.index();
                if let Some(slot) = slots.get_mut(idx)
                    && slot.line == VISITING
                {
                    let assigned = initial_con
                        .checked_add(
                            u64::try_from(postorder.len())
                                .map_err(|_| cert::ViprError::CapacityOverflow)?,
                        )
                        .ok_or(cert::ViprError::CapacityOverflow)?;
                    if assigned >= VISITING {
                        return Err(cert::ViprError::CapacityOverflow);
                    }
                    slot.line = assigned;
                    postorder.push(id);
                }
            }
        }
    }

    // Compute exact last_use lifetimes over emitted DER steps.
    for &parent_id in &postorder {
        let Some(parent_line) = slots
            .get(parent_id.index())
            .map(|s| s.line)
            .filter(|&l| l < VISITING)
        else {
            return Err(cert::ViprError::UnknownReference);
        };
        let node = proof_dag
            .get(parent_id)
            .ok_or(cert::ViprError::UnknownReference)?;
        record_last_use(&node.kind, parent_line, &mut slots);
    }
    if let Some(root_slot) = slots.get_mut(root.index()) {
        root_slot.last_use = NO_LAST_USE;
    }

    // Pass 2: Format and emit every postorder DER step iteratively into a reused scratch buffer.
    let mut scratch = FormatScratch::new();
    for (der_offset, &step_id) in postorder.iter().enumerate() {
        let node = proof_dag
            .get(step_id)
            .ok_or(cert::ViprError::UnknownReference)?;
        let last_use = slots
            .get(step_id.index())
            .map_or(NO_LAST_USE, |s| s.last_use);
        let lifetime = if last_use == NO_LAST_USE {
            -1_i64
        } else {
            i64::try_from(last_use).map_err(|_| cert::ViprError::CapacityOverflow)?
        };
        format_derivation_into(der_offset, &node.kind, &slots, lifetime, &mut scratch)?;
        if !lines.push_line(&scratch.line_buf, Some(proof_cap)) {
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

fn record_last_use(kind: &basis::ProofNodeKind, parent_line: u64, slots: &mut [StepSlot]) {
    let mut touch = |dep: basis::ProofStepId| {
        if let Some(slot) = slots.get_mut(dep.index())
            && (slot.last_use == NO_LAST_USE || parent_line > slot.last_use)
        {
            slot.last_use = parent_line;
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

fn resolve_line(slots: &[StepSlot], id: basis::ProofStepId) -> Result<u64, cert::ViprError> {
    slots
        .get(id.index())
        .map(|s| s.line)
        .filter(|&l| l < VISITING)
        .ok_or(cert::ViprError::UnknownReference)
}

fn fmt_err(err: std::fmt::Error) -> cert::ViprError {
    cert::ViprError::Serialization(err.to_string())
}

fn push_u64(out: &mut String, mut v: u64) {
    if v < 10 {
        if let Some(ch) =
            char::from_u32(u32::from(b'0').saturating_add(u32::try_from(v).unwrap_or(0)))
        {
            out.push(ch);
        }
        return;
    }
    let mut digits = [0_u8; 20];
    let mut len = 0_usize;
    while v > 0 {
        let rem = u8::try_from(v % 10).unwrap_or(0);
        if let Some(slot) = digits.get_mut(len) {
            *slot = b'0'.saturating_add(rem);
            len = len.saturating_add(1);
        }
        v /= 10;
    }
    while len > 0 {
        len = len.saturating_sub(1);
        if let Some(&b) = digits.get(len) {
            out.push(char::from(b));
        }
    }
}

fn push_i64(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_u64(out, v.unsigned_abs());
}

fn push_big_rational(
    out: &mut String,
    q: &num_rational::BigRational,
) -> Result<(), cert::ViprError> {
    if let (Some(n), Some(d)) = (q.numer().to_i64(), q.denom().to_u64()) {
        push_i64(out, n);
        if d != 1 {
            out.push('/');
            push_u64(out, d);
        }
        return Ok(());
    }
    write!(out, "{q}").map_err(fmt_err)
}

fn write_constraint(
    out: &mut String,
    der_offset: usize,
    spec: &basis::ViprConstraintSpec,
) -> Result<(), cert::ViprError> {
    out.push('D');
    push_u64(out, u64::try_from(der_offset).unwrap_or(u64::MAX));
    out.push(' ');
    out.push_str(spec.sense.to_writer().token());
    out.push(' ');
    push_big_rational(out, &spec.rhs)?;
    match &spec.terms {
        None => out.push_str(" OBJ"),
        Some(terms) => {
            out.push(' ');
            push_u64(out, u64::try_from(terms.len()).unwrap_or(u64::MAX));
            for (column, value) in terms {
                out.push(' ');
                push_u64(out, u64::try_from(*column).unwrap_or(u64::MAX));
                out.push(' ');
                push_big_rational(out, value)?;
            }
        }
    }
    Ok(())
}

fn write_term_pair(
    out: &mut String,
    idx: u64,
    mult: &num_rational::BigRational,
) -> Result<(), cert::ViprError> {
    out.push(' ');
    push_u64(out, idx);
    out.push(' ');
    push_big_rational(out, mult)
}

fn write_merged_reason<'a>(
    word: &str,
    terms: &'a [(basis::ProofStepId, num_rational::BigRational)],
    slots: &[StepSlot],
    scratch: &mut FormatScratch<'a>,
) -> Result<(), cert::ViprError> {
    let out = &mut scratch.line_buf;
    if terms.is_empty() {
        return write!(out, " {{ {word} 0 }}").map_err(fmt_err);
    }
    if let [(dep, mult)] = terms {
        let idx = resolve_line(slots, *dep)?;
        out.push_str(" { ");
        out.push_str(word);
        if mult.is_zero() {
            out.push_str(" 0 }");
        } else {
            out.push_str(" 1");
            write_term_pair(out, idx, mult)?;
            out.push_str(" }");
        }
        return Ok(());
    }

    scratch.resolved_buf.clear();
    let mut prev_idx: Option<u64> = None;
    let mut is_sorted = true;
    let mut has_dup = false;
    for (dep, mult) in terms {
        let idx = resolve_line(slots, *dep)?;
        if let Some(prev) = prev_idx {
            if idx < prev {
                is_sorted = false;
            } else if idx == prev {
                has_dup = true;
            }
        }
        prev_idx = Some(idx);
        scratch.resolved_buf.push((idx, mult));
    }
    if !is_sorted {
        scratch.resolved_buf.sort_by_key(|&(idx, _)| idx);
        has_dup = scratch
            .resolved_buf
            .windows(2)
            .any(|pair| matches!(pair, [(a, _), (b, _)] if a == b));
    }

    scratch.terms_buf.clear();
    let mut nonzero_count = 0_usize;
    if !has_dup {
        for &(idx, mult) in &scratch.resolved_buf {
            if !mult.is_zero() {
                nonzero_count = nonzero_count.saturating_add(1);
                write_term_pair(&mut scratch.terms_buf, idx, mult)?;
            }
        }
    } else {
        let mut cursor = 0_usize;
        while let Some(&(idx, first)) = scratch.resolved_buf.get(cursor) {
            let mut end = cursor.saturating_add(1);
            while scratch
                .resolved_buf
                .get(end)
                .is_some_and(|&(n, _)| n == idx)
            {
                end = end.saturating_add(1);
            }
            if end == cursor.saturating_add(1) {
                if !first.is_zero() {
                    nonzero_count = nonzero_count.saturating_add(1);
                    write_term_pair(&mut scratch.terms_buf, idx, first)?;
                }
            } else {
                let mut acc = first.clone();
                for &(_, mult) in scratch
                    .resolved_buf
                    .get(cursor.saturating_add(1)..end)
                    .unwrap_or(&[])
                {
                    acc += mult;
                }
                if !acc.is_zero() {
                    nonzero_count = nonzero_count.saturating_add(1);
                    write_term_pair(&mut scratch.terms_buf, idx, &acc)?;
                }
            }
            cursor = end;
        }
    }

    out.push_str(" { ");
    out.push_str(word);
    out.push(' ');
    push_u64(out, u64::try_from(nonzero_count).unwrap_or(u64::MAX));
    out.push_str(&scratch.terms_buf);
    out.push_str(" }");
    Ok(())
}

fn format_derivation_into<'a>(
    der_offset: usize,
    kind: &'a basis::ProofNodeKind,
    slots: &[StepSlot],
    lifetime: i64,
    scratch: &mut FormatScratch<'a>,
) -> Result<(), cert::ViprError> {
    scratch.line_buf.clear();
    match kind {
        basis::ProofNodeKind::Axiom { .. } => return Err(cert::ViprError::UnknownReference),
        basis::ProofNodeKind::Assumption { constraint } => {
            write_constraint(&mut scratch.line_buf, der_offset, constraint)?;
            scratch.line_buf.push_str(" { asm }");
        }
        basis::ProofNodeKind::Linear { constraint, terms } => {
            write_constraint(&mut scratch.line_buf, der_offset, constraint)?;
            write_merged_reason("lin", terms, slots, scratch)?;
        }
        basis::ProofNodeKind::Rounded { constraint, terms } => {
            write_constraint(&mut scratch.line_buf, der_offset, constraint)?;
            write_merged_reason("rnd", terms, slots, scratch)?;
        }
        basis::ProofNodeKind::Unsplit {
            constraint,
            first_derived,
            first_asm,
            second_derived,
            second_asm,
        } => {
            write_constraint(&mut scratch.line_buf, der_offset, constraint)?;
            let i1 = resolve_line(slots, *first_derived)?;
            let l1 = resolve_line(slots, *first_asm)?;
            let i2 = resolve_line(slots, *second_derived)?;
            let l2 = resolve_line(slots, *second_asm)?;
            scratch.line_buf.push_str(" { uns");
            for v in [i1, l1, i2, l2] {
                scratch.line_buf.push(' ');
                push_u64(&mut scratch.line_buf, v);
            }
            scratch.line_buf.push_str(" }");
        }
    }
    scratch.line_buf.push(' ');
    push_i64(&mut scratch.line_buf, lifetime);
    Ok(())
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
