//! Integration tests for exact primal presolve, native indicators/cardinalities,
//! generalized cardinality covering refutation, postsolve, decomposition, and replay.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod decomposition_roundtrip;
mod equivalence_prop;
mod indicator_simplify;
mod probing_cover;
mod replay_guards;

use milp_core::{check, clock, problem};
use milp_exact::number;

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default())
}

fn model_origin(tag: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
}

fn check_feasible_point(prob: &problem::Problem, vals: &[i64]) {
    let rats: Vec<number::Rational> = vals.iter().map(|&v| number::Rational::from(v)).collect();
    check::check_problem(prob, &rats, check::CheckMode::Integral).unwrap();
}
