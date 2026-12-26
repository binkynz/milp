//! Build VIPR 1.0 certificates manually and from a `milp_core::proof::vipr::ProofDag`,
//! compute SHA-256 digests, and verify both with `vipr::checker` in exact rational arithmetic.

use std::error::Error;

use milp_core::problem::{builder, constraint, objective, scalar, value};
use milp_core::proof::vipr as core_vipr;
use milp_core::space;
use milp_exact::number;
use milp_format::vipr;

fn rat(numer: i64, denom: i64) -> num_rational::BigRational {
    num_rational::BigRational::new(
        num_bigint::BigInt::from(numer),
        num_bigint::BigInt::from(denom),
    )
}

fn core_rat(numer: i128, denom: i128) -> Result<number::Rational, Box<dyn Error>> {
    Ok(number::Rational::new(numer, denom)?)
}

fn manual_vipr_example() -> Result<(), Box<dyn Error>> {
    // 1. Manual VIPR 1.0 construction: min x s.t. x >= 0, 2x >= 1, x in Z => x* = 1.
    let problem = vipr::writer::Problem::new(
        vec![String::from("x")],
        vec![0],
        vipr::writer::Direction::Minimise,
        vec![(0, rat(1, 1))],
        vec![
            vipr::writer::Constraint::new(
                String::from("B0L"),
                vipr::writer::Sense::AtLeast,
                rat(0, 1),
                Some(vec![(0, rat(1, 1))]),
            ),
            vipr::writer::Constraint::new(
                String::from("R0"),
                vipr::writer::Sense::AtLeast,
                rat(1, 1),
                Some(vec![(0, rat(2, 1))]),
            ),
        ],
        1,
    );
    let derived = vipr::writer::Lines::from_derived(&[vipr::writer::Derivation::new(
        vipr::writer::Constraint::new(
            String::from("D2"),
            vipr::writer::Sense::AtLeast,
            rat(1, 1),
            None,
        ),
        vipr::writer::Reason::Rnd(vec![(1, rat(1, 2))]),
    )]);
    let claim = vipr::writer::Claim::Range {
        lower: Some(rat(1, 1)),
        upper: Some(rat(1, 1)),
    };
    let solution = [(0, rat(1, 1))];
    let writer = vipr::writer::Writer::new(&problem, &derived, &claim, Some(&solution));

    let mut bytes = Vec::new();
    writer.write_to(&mut bytes)?;
    let digest = vipr::hex_digest(&vipr::sha256(&bytes));
    let text = String::from_utf8(bytes)?;

    let verdict = vipr::checker::Checker::new(&text).check();
    if verdict != vipr::checker::Verdict::Accepted {
        return Err(format!("manual VIPR verification failed: {verdict:?}").into());
    }
    println!("Manual VIPR 1.0 certificate accepted (sha256={digest})");
    Ok(())
}

fn exported_proof_example() -> Result<(), Box<dyn Error>> {
    // 2. Direct export from milp_core::problem::Problem + ProofDag.
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10)?;
    let row = b.add_linear(
        vec![(x, 2_i64)],
        scalar::LinearRange::ge(1_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )?;
    let level = b.add_level(
        objective::Sense::Minimize,
        vec![(x, 1_i64)],
        0_i64,
        objective::HoldRule::Exact,
    )?;
    let core_problem = b.build()?;

    let s0 = core_vipr::ProofStep::new(
        core_vipr::ProofStepId::new(0),
        core_vipr::ProofConstraint::new(
            vec![(x, core_rat(2, 1)?)],
            core_vipr::ProofSense::GreaterEqual,
            core_rat(1, 1)?,
        ),
        core_vipr::ProofStepKind::Axiom(core_vipr::AxiomSource::Constraint(row)),
    );
    let s1 = core_vipr::ProofStep::new(
        core_vipr::ProofStepId::new(1),
        core_vipr::ProofConstraint::new(
            vec![(x, core_rat(1, 1)?)],
            core_vipr::ProofSense::GreaterEqual,
            core_rat(1, 1)?,
        ),
        core_vipr::ProofStepKind::Derived(core_vipr::Derivation::new(
            vec![(core_vipr::ProofStepId::new(0), core_rat(1, 2)?)],
            true,
        )),
    );
    let dag = core_vipr::ProofDag::new(vec![s0, s1]);
    let core_claim = core_vipr::ProofClaim::Optimality {
        level,
        objective: value::Value::ratio(1, 1).ok_or("invalid rational objective value")?,
        proof_step: core_vipr::ProofStepId::new(1),
        validity: core_problem.validity(),
    };
    let witness = space::Point::new(vec![1]);
    let exported = vipr::writer::export_proof(
        &core_problem,
        &dag,
        &core_claim,
        Some(&witness),
        Some(&[String::from("x")]),
    )?;
    let exported_text = exported.to_vipr_string()?;
    let exported_verdict = vipr::checker::Checker::new(&exported_text).check();
    if exported_verdict != vipr::checker::Verdict::Accepted {
        return Err(format!("exported VIPR verification failed: {exported_verdict:?}").into());
    }
    let exported_digest = vipr::hex_digest(&vipr::sha256(exported_text.as_bytes()));
    println!("Exported ProofDag VIPR 1.0 certificate accepted (sha256={exported_digest})");
    print!("{exported_text}");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    manual_vipr_example()?;
    exported_proof_example()?;
    Ok(())
}
