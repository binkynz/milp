//! Tests for resuming a held factor past the parts that still match it.

use milp_core::index;

use super::harness;
use crate::factor::{self, route};
use crate::policy;
use crate::slot;
use crate::sparse::scattered;

// A copy that matches nothing, so that resuming to it or from it copies every part.
fn unmatched(factor: &factor::Factor) -> factor::Factor {
    let mut copy = factor.clone();
    copy.factors.refactoring();
    copy
}

fn update(
    problem: &harness::Problem,
    rng: &mut harness::Rng,
    factor: &mut factor::Factor,
    basic: &mut index::Vec<slot::Position, slot::Var>,
) {
    let entering = problem.nonbasic(rng, basic);
    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(entering),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    let entries: Vec<_> = alpha.entries().collect();
    if let Some(leaving) = harness::Problem::leaving(rng, &entries) {
        *basic.get_mut(leaving).unwrap() = entering;
        if factor.update(leaving).unwrap().is_some() {
            factor.factorise(basic, &problem.matrix).unwrap();
        }
    }
}

#[test]
fn a_resume_past_matching_parts_is_a_full_copy() {
    for (seed, problem) in (1_u64..).zip(harness::Problem::generated()) {
        let mut rng = harness::Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows / 2);
        let mut live = problem.factor();
        live.factorise(&mut basic, &problem.matrix).unwrap();
        // The slot a session holds, beside a reference that never shares a name with it.
        let mut held = (live.clone(), basic.clone());
        let mut full = (unmatched(&live), unmatched(&live));

        for step in 0..120 {
            match rng.below(6) {
                0 | 1 => update(&problem, &mut rng, &mut live, &mut basic),
                2 => {
                    live.factorise(&mut basic, &problem.matrix).unwrap();
                }
                3 => {
                    let density = if rng.below(2) == 0 { 0.0 } else { 1.0 };
                    let route = harness::forced_route(density, policy::Hypersparsity::On);
                    let rhs = problem.random_rows(&mut rng);
                    problem.solve_with_route(&mut live, &rhs, route);
                    let rhs = problem.random_positions(&mut rng);
                    problem.solve_transposed_with_route(&mut live, &rhs, route);
                }
                4 => {
                    held.0.resume(&live);
                    held.1.clone_from(&basic);
                    full.0.resume(&unmatched(&live));
                    assert!(held.0.resumes_as(&live), "{}: {step}", problem.name);
                }
                _ => {
                    live.resume(&held.0);
                    basic.clone_from(&held.1);
                    full.1.resume(&unmatched(&held.0));
                    assert!(live.resumes_as(&full.1), "{}: {step}", problem.name);
                }
            }
            assert!(held.0.resumes_as(&full.0), "{}: {step}", problem.name);
        }
    }
}

#[test]
fn an_update_unmatches_u_alone_and_a_refactorisation_both() {
    let problem = harness::Problem::generated().into_iter().last().unwrap();
    let mut rng = harness::Rng(5);
    let mut basic = problem.walk(&mut rng, problem.rows);
    let mut live = problem.factor();
    live.factorise(&mut basic, &problem.matrix).unwrap();
    let held = live.clone();
    let matching = |live: &factor::Factor| {
        (
            live.factors.holds_lower_of(&held.factors),
            live.factors.holds_upper_of(&held.factors),
        )
    };
    assert_eq!(matching(&live), (true, true));

    while live.updates() == 0 {
        update(&problem, &mut rng, &mut live, &mut basic);
    }
    assert_eq!(matching(&live), (true, false));
    live.resume(&held);
    assert_eq!(matching(&live), (true, true));

    live.factorise(&mut basic, &problem.matrix).unwrap();
    assert_eq!(matching(&live), (false, false));
    live.resume(&held);
    assert_eq!(matching(&live), (true, true));
}
