//! VIPR 1.0 certificate serialization, SHA-256 digesting, and independent exact verification.
//!
//! Provides both streaming VIPR 1.0 writing ([`writer`]) and an independent line-by-line exact
//! rational checker ([`checker`]) implementing the VIPR specification from Kevin K. H. Cheung,
//! Ambros Gleixner, and Daniel E. Steffy (2017), "Verifying Integer Programming Results", IPCO
//! 2017, LNCS 10328, pp. 148-160.

pub mod checker;
pub mod writer;

use std::fmt::Write as _;

use sha2::Digest as _;

/// Computes the raw 32-byte SHA-256 digest of serialized certificate `bytes`.
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(bytes).into()
}

/// Formats a 32-byte SHA-256 digest as a lowercase 64-character hexadecimal string.
#[must_use]
pub fn hex_digest(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective, scalar, value};
    use milp_core::proof::vipr as core_vipr;
    use milp_core::space;
    use milp_exact::number;

    use crate::vipr::{self, checker, writer};

    fn rat(n: i64, d: i64) -> num_rational::BigRational {
        num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
    }

    fn core_rat(n: i128, d: i128) -> number::Rational {
        number::Rational::new(n, d).unwrap()
    }

    fn step_id(slot: u32) -> core_vipr::ProofStepId {
        core_vipr::ProofStepId::new(slot)
    }

    #[test]
    fn writer_serializes_valid_vipr_certificate_and_matches_checker_and_sha256() {
        // min x s.t. x >= 0 (C0), 2x >= 1 (C1), x integer => optimum is x = 1.
        let problem = writer::Problem::new(
            vec!["x".to_owned()],
            vec![0],
            writer::Direction::Minimise,
            vec![(0, rat(1, 1))],
            vec![
                writer::Constraint::new(
                    "B0L".to_owned(),
                    writer::Sense::AtLeast,
                    rat(0, 1),
                    Some(vec![(0, rat(1, 1))]),
                ),
                writer::Constraint::new(
                    "R0".to_owned(),
                    writer::Sense::AtLeast,
                    rat(1, 1),
                    Some(vec![(0, rat(2, 1))]),
                ),
            ],
            1,
        );
        let derived = writer::Lines::from_derived(&[writer::Derivation::new(
            writer::Constraint::new("D2".to_owned(), writer::Sense::AtLeast, rat(1, 1), None),
            writer::Reason::Rnd(vec![(1, rat(1, 2))]),
        )]);
        let claim = writer::Claim::Range {
            lower: Some(rat(1, 1)),
            upper: Some(rat(1, 1)),
        };
        let solution = [(0, rat(1, 1))];
        let writer = writer::Writer::new(&problem, &derived, &claim, Some(&solution));

        let mut buf = Vec::new();
        writer.write_to(&mut buf).unwrap();
        assert_eq!(writer.byte_len().unwrap(), buf.len() as u64);

        let stream_hash = writer.sha256().unwrap();
        assert_eq!(stream_hash, vipr::sha256(&buf));
        assert_eq!(vipr::hex_digest(&stream_hash).len(), 64);

        let text = String::from_utf8(buf).unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );

        let broken = text.replace("range 1 1", "range 2 2");
        assert!(matches!(
            checker::Checker::new(&broken).check(),
            checker::Verdict::Rejected(_)
        ));
    }

    #[test]
    fn export_proof_cg_rounding_with_offset_and_sanitized_names_verifies() {
        // min 3 + x  s.t.  2x >= 1, x in Z_{>=0} => x* = 1, obj* = 4.
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 10).unwrap();
        let row = b
            .add_linear(
                vec![(x, 2_i64)],
                scalar::LinearRange::ge(1_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1_i64)],
                3_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let problem = b.build().unwrap();

        let s0 = core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(2, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(row)),
        );
        // Unreferenced bound axiom tests reachability pruning too.
        let s1_unused = core_vipr::ProofStep::new(
            step_id(1),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(0, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::ColumnLower(x)),
        );
        let s2 = core_vipr::ProofStep::new(
            step_id(2),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![(step_id(0), core_rat(1, 2))],
                true,
            )),
        );
        let dag = core_vipr::ProofDag::new(vec![s0, s1_unused, s2]);
        let claim = core_vipr::ProofClaim::Optimality {
            level: lvl,
            objective: value::Value::ratio(4, 1).unwrap(),
            proof_step: step_id(2),
            validity: problem.validity(),
        };
        let witness = space::Point::new(vec![1]);
        let names = vec!["var 0".to_owned()];

        let exported =
            writer::export_proof(&problem, &dag, &claim, Some(&witness), Some(&names)).unwrap();
        assert_eq!(exported.problem().constraints().len(), 1);
        let text = exported.to_vipr_string().unwrap();
        assert!(text.contains("VAR 1\nvar_0\n"));
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );
        assert!(matches!(
            writer::export_proof(&problem, &dag, &claim, None, None),
            Err(writer::ProofExportError::MissingOptimalityWitness)
        ));
    }

    #[test]
    fn export_proof_cardinality_branch_unsplit_and_axiom_root_verify() {
        // min x0 + x1  s.t.  cardinality (x0 + x1 <= 1), 2x0 + x1 >= 1, x0,x1 in {0,1}
        // Optimum: x0=1, x1=0 -> obj = 1.
        // Branch on x0 <= 0 -> x1 >= 1 and 0*x0 + x1 >= 1 => x0 + x1 >= 1.
        // Branch on x0 >= 1 -> x1 >= 0 => x0 + x1 >= 1.
        // Unsplit proves x0 + x1 >= 1.
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let card = b
            .add_cardinality(
                vec![x0, x1],
                constraint::CardinalitySense::AtMost,
                1,
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let row = b
            .add_linear(
                vec![(x0, 2_i64), (x1, 1_i64)],
                scalar::LinearRange::ge(1_i64),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1_i64), (x1, 1_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let problem = b.build().unwrap();

        let s0_row = core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(2, 1)), (x1, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(row)),
        );
        let s1_lb1 = core_vipr::ProofStep::new(
            step_id(1),
            core_vipr::ProofConstraint::new(
                vec![(x1, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(0, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::ColumnLower(x1)),
        );
        let s2_card = core_vipr::ProofStep::new(
            step_id(2),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1)), (x1, core_rat(1, 1))],
                core_vipr::ProofSense::LessEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(card)),
        );
        // x0 <= 0 assumption
        let s3_asm_lo = core_vipr::ProofStep::new(
            step_id(3),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1))],
                core_vipr::ProofSense::LessEqual,
                core_rat(0, 1),
            ),
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch),
        );
        // From (2x0 + x1 >= 1) + (-1)*(x0 <= 0) => x0 + x1 >= 1!
        let s4_lo = core_vipr::ProofStep::new(
            step_id(4),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1)), (x1, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![(step_id(0), core_rat(1, 1)), (step_id(3), core_rat(-1, 1))],
                false,
            )),
        );
        // x0 >= 1 assumption
        let s5_asm_hi = core_vipr::ProofStep::new(
            step_id(5),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch),
        );
        // From (x0 >= 1) + (x1 >= 0) => x0 + x1 >= 1!
        let s6_hi = core_vipr::ProofStep::new(
            step_id(6),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1)), (x1, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![(step_id(5), core_rat(1, 1)), (step_id(1), core_rat(1, 1))],
                false,
            )),
        );
        let s7_unsplit = core_vipr::ProofStep::new(
            step_id(7),
            core_vipr::ProofConstraint::new(
                vec![(x0, core_rat(1, 1)), (x1, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Unsplit(core_vipr::UnsplitRule {
                left: step_id(4),
                left_assumption: step_id(3),
                right: step_id(6),
                right_assumption: step_id(5),
            }),
        );
        let dag = core_vipr::ProofDag::new(vec![
            s0_row, s1_lb1, s2_card, s3_asm_lo, s4_lo, s5_asm_hi, s6_hi, s7_unsplit,
        ]);
        let claim = core_vipr::ProofClaim::Optimality {
            level: lvl,
            objective: value::Value::ratio(1, 1).unwrap(),
            proof_step: step_id(7),
            validity: problem.validity(),
        };
        let witness = space::Point::new(vec![1, 0]);
        let exported = writer::export_proof(&problem, &dag, &claim, Some(&witness), None).unwrap();
        let text = exported.to_vipr_string().unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );

        // Also test Axiom root DualBound promotion into DER via trivial linear copy.
        let mut b2 = builder::Builder::new();
        let y = b2.add_binary().unwrap();
        let row2 = b2
            .add_linear(
                vec![(y, 1_i64)],
                scalar::LinearRange::ge(1_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl2 = b2
            .add_level(
                objective::Sense::Minimize,
                vec![(y, 1_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let p2 = b2.build().unwrap();
        let dag2 = core_vipr::ProofDag::new(vec![core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(y, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(row2)),
        )]);
        let claim2 = core_vipr::ProofClaim::DualBound {
            level: lvl2,
            bound: core_rat(1, 1),
            proof_step: step_id(0),
            validity: p2.validity(),
        };
        let exported2 = writer::export_proof(&p2, &dag2, &claim2, None, None).unwrap();
        let text2 = exported2.to_vipr_string().unwrap();
        assert_eq!(
            checker::Checker::new(&text2).check(),
            checker::Verdict::Accepted
        );
    }

    #[test]
    fn export_proof_fixed_indicator_infeasible_and_cutoff_rejection() {
        // Fixed active indicator: z in [1,1], z==1 => x >= 2, together with x <= 1 => infeasible.
        // Duplicate parent multipliers in Derived merge cleanly before VIPR Combined::of.
        let mut b = builder::Builder::new();
        let z = b.add_integer(1, 1).unwrap();
        let x = b.add_integer(0, 1).unwrap();
        let ind = b
            .add_indicator(
                z,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::If,
                vec![(x, 1_i64)],
                scalar::LinearRange::ge(2_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let problem = b.build().unwrap();

        let s0 = core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(2, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(ind)),
        );
        let s1 = core_vipr::ProofStep::new(
            step_id(1),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::LessEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::ColumnUpper(x)),
        );
        // Contradiction 0 >= 1 via (x >= 2) + (-1)*(x <= 1) split across duplicate references.
        let s2 = core_vipr::ProofStep::new(
            step_id(2),
            core_vipr::ProofConstraint::new(
                vec![],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![
                    (step_id(0), core_rat(1, 2)),
                    (step_id(0), core_rat(1, 2)),
                    (step_id(1), core_rat(-1, 1)),
                ],
                false,
            )),
        );
        let dag = core_vipr::ProofDag::new(vec![s0, s1, s2]);
        let claim = core_vipr::ProofClaim::Infeasible {
            proof_step: step_id(2),
            validity: problem.validity(),
        };
        let exported = writer::export_proof(&problem, &dag, &claim, None, None).unwrap();
        let text = exported.to_vipr_string().unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );
        let bad_witness = space::Point::new(vec![1, 0]);
        assert!(matches!(
            writer::export_proof(&problem, &dag, &claim, Some(&bad_witness), None),
            Err(writer::ProofExportError::InfeasibleWithWitness)
        ));

        // Open Cutoff assumption rejected cleanly.
        let lvl_view = objective::View::new(lvl, objective::Position::Last);
        let s_cutoff = core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::LessEqual,
                core_rat(0, 1),
            ),
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Cutoff(lvl)),
        );
        let s_ind = core_vipr::ProofStep::new(
            step_id(1),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(2, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(ind)),
        );
        let s_contra = core_vipr::ProofStep::new(
            step_id(2),
            core_vipr::ProofConstraint::new(
                vec![],
                core_vipr::ProofSense::GreaterEqual,
                core_rat(2, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![(step_id(1), core_rat(1, 1)), (step_id(0), core_rat(-1, 1))],
                false,
            )),
        );
        let open_cut_dag = core_vipr::ProofDag::new(vec![s_cutoff, s_ind, s_contra]);
        let open_cut_claim = core_vipr::ProofClaim::Infeasible {
            proof_step: step_id(2),
            validity: lvl_view.at_cutoff(),
        };
        assert!(matches!(
            writer::export_proof(&problem, &open_cut_dag, &open_cut_claim, None, None),
            Err(writer::ProofExportError::OpenCutoffAssumption { .. })
        ));
    }

    #[test]
    fn exports_equal_step_with_round_true_as_lin_accepted_by_checker() {
        let mut pb = builder::Builder::new();
        let x = pb.add_integer(0, 1).unwrap();
        let eq = pb
            .add_linear(
                vec![(x, 1_i64)],
                scalar::LinearRange::eq(1_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1_i64)],
                0_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
        let problem = pb.build().unwrap();

        let s0 = core_vipr::ProofStep::new(
            step_id(0),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::Equal,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(eq)),
        );
        let s1 = core_vipr::ProofStep::new(
            step_id(1),
            core_vipr::ProofConstraint::new(
                vec![(x, core_rat(1, 1))],
                core_vipr::ProofSense::Equal,
                core_rat(1, 1),
            ),
            core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
                vec![(step_id(0), core_rat(1, 1))],
                true,
            )),
        );
        let dag = core_vipr::ProofDag::new(vec![s0, s1]);
        let claim = core_vipr::ProofClaim::Optimality {
            level: lvl,
            objective: value::Value::ratio(1, 1).unwrap(),
            proof_step: step_id(1),
            validity: problem.validity(),
        };
        dag.verify(&problem, &claim).unwrap();

        let witness = space::Point::new(vec![1]);
        let exported = writer::export_proof(&problem, &dag, &claim, Some(&witness), None).unwrap();
        let text = exported.to_vipr_string().unwrap();
        assert!(
            !text.contains("rnd"),
            "equal step with round=true must export as lin, not rnd:\n{text}"
        );
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );
    }
}
