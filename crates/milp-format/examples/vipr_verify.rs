//! Write a minimal valid VIPR 1.0 certificate via `vipr::writer` and verify it via
//! `vipr::checker` in exact rational arithmetic.

use std::error::Error;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_format::vipr;

fn rat(numer: i64, denom: i64) -> BigRational {
    BigRational::new(BigInt::from(numer), BigInt::from(denom))
}

fn main() -> Result<(), Box<dyn Error>> {
    // min x subject to x >= 0 (B0L), 2x >= 1 (R0), x integer => optimum is x = 1.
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
        return Err(format!("VIPR verification failed: {verdict:?}").into());
    }

    println!("VIPR 1.0 certificate accepted (sha256={digest})");
    print!("{text}");
    Ok(())
}
