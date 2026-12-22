//! Assumption-discharge verification for `Global`-scoped `Unsplit` steps referencing `Cutoff`
//! operands during fragment remapping.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::{One as _, Zero as _};

use crate::{self as cert, basis, dag, derive};

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitMark {
    Visiting,
    Visited,
}

#[derive(Clone, Copy)]
enum OpenAsmFrame {
    Enter(basis::ProofStepId),
    Exit(basis::ProofStepId),
}

fn verify_complementary_split_assumptions(
    proof_dag: &dag::ProofDag,
    first_asm: basis::ProofStepId,
    second_asm: basis::ProofStepId,
    non_asm_msg: &'static str,
    non_comp_msg: &'static str,
) -> Result<(), cert::ViprError> {
    let first_asm_node = proof_dag
        .get(first_asm)
        .ok_or(cert::ViprError::UnknownReference)?;
    let second_asm_node = proof_dag
        .get(second_asm)
        .ok_or(cert::ViprError::UnknownReference)?;
    let (
        basis::ProofNodeKind::Assumption {
            constraint: first_constraint,
        },
        basis::ProofNodeKind::Assumption {
            constraint: second_constraint,
        },
    ) = (&first_asm_node.kind, &second_asm_node.kind)
    else {
        return Err(cert::ViprError::ConflictingTreeUpdate(non_asm_msg));
    };

    if !are_complementary_integer_splits(proof_dag.basis(), first_constraint, second_constraint) {
        return Err(cert::ViprError::ConflictingTreeUpdate(non_comp_msg));
    }

    Ok(())
}

/// Verifies that a `Global`-scoped `Unsplit` step discharges complementary integer-split
/// `Assumption` steps and leaks no undischarged non-`Global` assumptions from either branch.
pub(super) fn verify_global_unsplit_discharge(
    proof_dag: &dag::ProofDag,
    first_derived: basis::ProofStepId,
    first_asm: basis::ProofStepId,
    second_derived: basis::ProofStepId,
    second_asm: basis::ProofStepId,
) -> Result<(), cert::ViprError> {
    verify_complementary_split_assumptions(
        proof_dag,
        first_asm,
        second_asm,
        "global unsplit must discharge assumption steps",
        "global unsplit assumptions are not complementary integer splits",
    )?;

    let mut memo = BTreeMap::new();
    let first_open = open_non_global_assumptions(proof_dag, first_derived, &mut memo)?;
    if first_open.iter().any(|&asm| asm != first_asm) {
        return Err(cert::ViprError::ConflictingTreeUpdate(
            "global unsplit leaves undischarged scoped assumption on first branch",
        ));
    }
    let second_open = open_non_global_assumptions(proof_dag, second_derived, &mut memo)?;
    if second_open.iter().any(|&asm| asm != second_asm) {
        return Err(cert::ViprError::ConflictingTreeUpdate(
            "global unsplit leaves undischarged scoped assumption on second branch",
        ));
    }

    Ok(())
}

fn normalized_split_terms(
    problem_basis: &basis::ProblemBasis,
    constraint: &basis::ViprConstraintSpec,
) -> Result<BTreeMap<usize, num_rational::BigRational>, ()> {
    let raw_terms: &[(usize, num_rational::BigRational)] = match constraint.terms.as_deref() {
        Some(terms) => terms,
        None => problem_basis.objective_terms(),
    };
    let mut normalized: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for (col, coeff) in raw_terms {
        if coeff.is_zero() {
            continue;
        }
        normalized
            .entry(*col)
            .and_modify(|acc| *acc += coeff)
            .or_insert_with(|| coeff.clone());
    }
    normalized.retain(|_, coeff| !coeff.is_zero());
    if normalized.is_empty() {
        return Err(());
    }
    Ok(normalized)
}

fn are_complementary_integer_splits(
    problem_basis: &basis::ProblemBasis,
    first: &basis::ViprConstraintSpec,
    second: &basis::ViprConstraintSpec,
) -> bool {
    let (Ok(first_terms), Ok(second_terms)) = (
        normalized_split_terms(problem_basis, first),
        normalized_split_terms(problem_basis, second),
    ) else {
        return false;
    };
    if first_terms != second_terms {
        return false;
    }
    let integer_cols = derive::integer_col_set(problem_basis);
    for (col, coeff) in &first_terms {
        if !integer_cols.get(*col).copied().unwrap_or(false) || !coeff.is_integer() {
            return false;
        }
    }
    let (le, ge) = match (first.sense, second.sense) {
        (basis::ViprSense::AtMost, basis::ViprSense::AtLeast) => (first, second),
        (basis::ViprSense::AtLeast, basis::ViprSense::AtMost) => (second, first),
        _ => return false,
    };
    le.rhs.is_integer()
        && ge.rhs.is_integer()
        && &le.rhs + num_rational::BigRational::one() == ge.rhs
}

pub(super) fn open_non_global_assumptions(
    proof_dag: &dag::ProofDag,
    root: basis::ProofStepId,
    memo: &mut BTreeMap<basis::ProofStepId, BTreeSet<basis::ProofStepId>>,
) -> Result<BTreeSet<basis::ProofStepId>, cert::ViprError> {
    let mut marks: BTreeMap<basis::ProofStepId, VisitMark> = BTreeMap::new();
    let mut stack = vec![OpenAsmFrame::Enter(root)];

    while let Some(frame) = stack.pop() {
        match frame {
            OpenAsmFrame::Enter(id) => {
                if memo.contains_key(&id) {
                    continue;
                }
                match marks.get(&id).copied() {
                    Some(VisitMark::Visited) => continue,
                    Some(VisitMark::Visiting) => return Err(cert::ViprError::CyclicProofDag),
                    None => {}
                }
                let node = proof_dag.get(id).ok_or(cert::ViprError::UnknownReference)?;
                match &node.kind {
                    basis::ProofNodeKind::Axiom { .. } => {
                        marks.insert(id, VisitMark::Visited);
                        memo.insert(id, BTreeSet::new());
                    }
                    basis::ProofNodeKind::Assumption { .. } => {
                        let mut open = BTreeSet::new();
                        if proof_dag.step_scope(id) != Some(dag::StepScope::Global) {
                            open.insert(id);
                        }
                        marks.insert(id, VisitMark::Visited);
                        memo.insert(id, open);
                    }
                    basis::ProofNodeKind::Linear { terms, .. }
                    | basis::ProofNodeKind::Rounded { terms, .. } => {
                        marks.insert(id, VisitMark::Visiting);
                        stack.push(OpenAsmFrame::Exit(id));
                        for (dep, mult) in terms.iter().rev() {
                            if !mult.is_zero() {
                                stack.push(OpenAsmFrame::Enter(*dep));
                            }
                        }
                    }
                    basis::ProofNodeKind::Unsplit {
                        first_derived,
                        second_derived,
                        ..
                    } => {
                        marks.insert(id, VisitMark::Visiting);
                        stack.push(OpenAsmFrame::Exit(id));
                        stack.push(OpenAsmFrame::Enter(*second_derived));
                        stack.push(OpenAsmFrame::Enter(*first_derived));
                    }
                }
            }
            OpenAsmFrame::Exit(id) => {
                if marks.get(&id).copied() != Some(VisitMark::Visiting) {
                    continue;
                }
                let node = proof_dag.get(id).ok_or(cert::ViprError::UnknownReference)?;
                let mut open = BTreeSet::new();
                match &node.kind {
                    basis::ProofNodeKind::Linear { terms, .. }
                    | basis::ProofNodeKind::Rounded { terms, .. } => {
                        for (dep, mult) in terms {
                            if mult.is_zero() {
                                continue;
                            }
                            let dep_open = memo.get(dep).ok_or(cert::ViprError::CyclicProofDag)?;
                            open.extend(dep_open.iter().copied());
                        }
                    }
                    basis::ProofNodeKind::Unsplit {
                        first_derived,
                        first_asm,
                        second_derived,
                        second_asm,
                        ..
                    } => {
                        verify_complementary_split_assumptions(
                            proof_dag,
                            *first_asm,
                            *second_asm,
                            "nested unsplit must discharge assumption steps",
                            "nested unsplit assumptions are not complementary integer splits",
                        )?;
                        let first_open = memo
                            .get(first_derived)
                            .ok_or(cert::ViprError::CyclicProofDag)?;
                        for &asm in first_open {
                            if asm != *first_asm {
                                open.insert(asm);
                            }
                        }
                        let second_open = memo
                            .get(second_derived)
                            .ok_or(cert::ViprError::CyclicProofDag)?;
                        for &asm in second_open {
                            if asm != *second_asm {
                                open.insert(asm);
                            }
                        }
                    }
                    basis::ProofNodeKind::Axiom { .. }
                    | basis::ProofNodeKind::Assumption { .. } => {}
                }
                marks.insert(id, VisitMark::Visited);
                memo.insert(id, open);
            }
        }
    }

    memo.get(&root)
        .cloned()
        .ok_or(cert::ViprError::UnknownReference)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, column, constraint, objective, scalar};

    use crate::{self as cert, basis, dag};

    fn mixed_problem() -> (
        milp_core::problem::Problem,
        column::Id,
        column::Id,
        objective::LevelId,
    ) {
        let mut b = builder::Builder::new();
        let x_int = b
            .add_var(
                scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
                column::Integrality::Integer,
            )
            .expect("x_int");
        let x_cont = b
            .add_var(
                scalar::Bounds::between(0_i64, 1_i64).expect("bounds"),
                column::Integrality::Continuous,
            )
            .expect("x_cont");
        b.add_linear(
            vec![(x_int, 1_i64)],
            scalar::LinearRange::ge(0_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x_int, 1_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .expect("lvl");
        let prob = b.build().expect("build");
        (prob, x_int, x_cont, lvl)
    }

    fn rat(n: i64, d: i64) -> num_rational::BigRational {
        num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
    }

    #[test]
    fn complementary_integer_split_rejects_invalid_pairs_and_normalizes_terms() {
        let (prob, x_int, x_cont, lvl) = mixed_problem();
        let d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
        let pb = d.basis();

        // Valid normalized duplicate terms + reversed sense order (AtLeast first, AtMost second).
        let ge_norm = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(1, 1),
            Some(vec![(x_int.slot(), rat(2, 1))]),
        );
        let le_dup = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rat(0, 1),
            Some(vec![(x_int.slot(), rat(1, 1)), (x_int.slot(), rat(1, 1))]),
        );
        assert!(super::are_complementary_integer_splits(
            pb, &ge_norm, &le_dup
        ));

        // OBJ shorthand (None) matches explicit integer objective terms.
        let obj_le = basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, rat(0, 1), None);
        let obj_ge = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(1, 1),
            Some(vec![(x_int.slot(), rat(1, 1))]),
        );
        assert!(super::are_complementary_integer_splits(
            pb, &obj_le, &obj_ge
        ));

        // Reject continuous column, fractional coeff, fractional RHS, gap != 1, empty terms.
        let cont_le = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rat(0, 1),
            Some(vec![(x_cont.slot(), rat(1, 1))]),
        );
        let cont_ge = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(1, 1),
            Some(vec![(x_cont.slot(), rat(1, 1))]),
        );
        assert!(!super::are_complementary_integer_splits(
            pb, &cont_le, &cont_ge
        ));

        let frac_coeff_le = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rat(0, 1),
            Some(vec![(x_int.slot(), rat(1, 2))]),
        );
        let frac_coeff_ge = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(1, 1),
            Some(vec![(x_int.slot(), rat(1, 2))]),
        );
        assert!(!super::are_complementary_integer_splits(
            pb,
            &frac_coeff_le,
            &frac_coeff_ge
        ));

        let frac_rhs_le = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtMost,
            rat(1, 2),
            Some(vec![(x_int.slot(), rat(1, 1))]),
        );
        let frac_rhs_ge = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(3, 2),
            Some(vec![(x_int.slot(), rat(1, 1))]),
        );
        assert!(!super::are_complementary_integer_splits(
            pb,
            &frac_rhs_le,
            &frac_rhs_ge
        ));

        let gap2_ge = basis::ViprConstraintSpec::new(
            basis::ViprSense::AtLeast,
            rat(2, 1),
            Some(vec![(x_int.slot(), rat(1, 1))]),
        );
        assert!(!super::are_complementary_integer_splits(
            pb, &obj_le, &gap2_ge
        ));

        let empty_le =
            basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, rat(0, 1), Some(Vec::new()));
        let empty_ge =
            basis::ViprConstraintSpec::new(basis::ViprSense::AtLeast, rat(1, 1), Some(Vec::new()));
        assert!(!super::are_complementary_integer_splits(
            pb, &empty_le, &empty_ge
        ));
    }

    #[test]
    fn verify_global_unsplit_handles_nested_discharge_and_rejects_non_assumptions() {
        let (prob, x_int, _x_cont, lvl) = mixed_problem();
        let mut d = dag::ProofDag::from_problem(&prob, lvl).expect("dag");
        let spec =
            basis::ViprConstraintSpec::new(basis::ViprSense::AtMost, rat(1, 1), Some(Vec::new()));

        let outer_le = d
            .push_with_scope(
                basis::ProofNodeKind::Assumption {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        rat(0, 1),
                        Some(vec![(x_int.slot(), rat(1, 1))]),
                    ),
                },
                dag::StepScope::Cutoff,
            )
            .expect("outer le");
        let outer_ge = d
            .push_with_scope(
                basis::ProofNodeKind::Assumption {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtLeast,
                        rat(1, 1),
                        Some(vec![(x_int.slot(), rat(1, 1))]),
                    ),
                },
                dag::StepScope::Cutoff,
            )
            .expect("outer ge");
        let inner_le = d
            .push_with_scope(
                basis::ProofNodeKind::Assumption {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        rat(2, 1),
                        Some(vec![(x_int.slot(), rat(1, 1))]),
                    ),
                },
                dag::StepScope::Cutoff,
            )
            .expect("inner le");
        let inner_ge = d
            .push_with_scope(
                basis::ProofNodeKind::Assumption {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtLeast,
                        rat(3, 1),
                        Some(vec![(x_int.slot(), rat(1, 1))]),
                    ),
                },
                dag::StepScope::Cutoff,
            )
            .expect("inner ge");

        // Inner unsplit discharges inner_le/inner_ge while preserving outer_le dependency.
        let inner_l = d
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: spec.clone(),
                    terms: vec![(outer_le, rat(1, 1)), (inner_le, rat(1, 1))],
                },
                dag::StepScope::Cutoff,
            )
            .expect("inner l");
        let inner_r = d
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: spec.clone(),
                    terms: vec![(outer_le, rat(1, 1)), (inner_ge, rat(1, 1))],
                },
                dag::StepScope::Cutoff,
            )
            .expect("inner r");
        let nested = d
            .push_with_scope(
                basis::ProofNodeKind::Unsplit {
                    constraint: spec.clone(),
                    first_derived: inner_l,
                    first_asm: inner_le,
                    second_derived: inner_r,
                    second_asm: inner_ge,
                },
                dag::StepScope::Cutoff,
            )
            .expect("nested");
        let derived_ge = d
            .push_with_scope(
                basis::ProofNodeKind::Linear {
                    constraint: spec,
                    terms: vec![(outer_ge, rat(1, 1))],
                },
                dag::StepScope::Cutoff,
            )
            .expect("derived ge");

        super::verify_global_unsplit_discharge(&d, nested, outer_le, derived_ge, outer_ge)
            .expect("nested discharge should leave only outer_le on first branch");

        // Non-assumption step passed as first_asm must be rejected.
        assert!(matches!(
            super::verify_global_unsplit_discharge(&d, nested, derived_ge, derived_ge, outer_ge),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));

        // Nested Unsplit with non-complementary or non-assumption discharge steps must be rejected.
        let nested_non_comp = d
            .push_with_scope(
                basis::ProofNodeKind::Unsplit {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        rat(1, 1),
                        Some(Vec::new()),
                    ),
                    first_derived: outer_le,
                    first_asm: outer_le,
                    second_derived: outer_le,
                    second_asm: outer_le,
                },
                dag::StepScope::Cutoff,
            )
            .expect("nested non-comp");
        assert!(matches!(
            super::verify_global_unsplit_discharge(
                &d,
                nested_non_comp,
                outer_le,
                derived_ge,
                outer_ge,
            ),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));

        let nested_non_asm = d
            .push_with_scope(
                basis::ProofNodeKind::Unsplit {
                    constraint: basis::ViprConstraintSpec::new(
                        basis::ViprSense::AtMost,
                        rat(1, 1),
                        Some(Vec::new()),
                    ),
                    first_derived: outer_le,
                    first_asm: derived_ge,
                    second_derived: outer_le,
                    second_asm: outer_ge,
                },
                dag::StepScope::Cutoff,
            )
            .expect("nested non-asm");
        assert!(matches!(
            super::verify_global_unsplit_discharge(
                &d,
                nested_non_asm,
                outer_le,
                derived_ge,
                outer_ge,
            ),
            Err(cert::ViprError::ConflictingTreeUpdate(_))
        ));
    }
}
