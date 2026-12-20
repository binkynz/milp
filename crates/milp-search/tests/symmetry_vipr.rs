#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Integration tests verifying symmetry detection paired with search and VIPR certification.

use milp_core::{clock, domain, exec, problem};
use milp_exact::number;
use milp_model::policy;
use milp_search::search::{self, SolveDriver as _};
use milp_sym::symmetry::{self, factors, graph};

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

fn build_parallel_arc_problem(k: usize) -> (problem::Problem, Vec<problem::column::Id>) {
    let mut b = problem::builder::Builder::new();
    let mut ys = Vec::with_capacity(k);
    let mut xs = Vec::with_capacity(k);
    for _ in 0..k {
        ys.push(b.add_binary().unwrap());
    }
    for _ in 0..k {
        xs.push(b.add_continuous(0, 10).unwrap());
    }
    for (idx, (&y, &x)) in ys.iter().zip(xs.iter()).enumerate() {
        b.add_linear_domain(
            vec![(x, 1), (y, -10)],
            domain::Range::AtMost(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(idx).unwrap(),
            )),
        )
        .unwrap();
    }
    let demand_terms: Vec<(problem::column::Id, i64)> = xs.iter().map(|&x| (x, 1_i64)).collect();
    b.add_linear_domain(
        demand_terms,
        domain::Range::AtLeast(15),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(k).unwrap(),
        )),
    )
    .unwrap();
    let mut obj_terms = Vec::with_capacity(k * 2);
    for &y in &ys {
        obj_terms.push((y, 3_i64));
    }
    for &x in &xs {
        obj_terms.push((x, 1_i64));
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        obj_terms,
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    (b.build().unwrap(), ys)
}

struct NullObserver;
impl search::SearchObserver for NullObserver {
    fn on_event(&mut self, _event: &search::SearchEvent) {}
}

#[test]
fn extracts_static_pairwise_binary_lex_cuts_for_parallel_arc_components_across_sk() {
    for k in [2_usize, 3, 4] {
        let (prob, ys) = build_parallel_arc_problem(k);
        let mut clk = test_clock();
        let mut det = symmetry::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();
        assert!(det.propagator.orbitopes.is_empty());
        let expected_pairs: Vec<factors::BinaryLexPair> = ys
            .windows(2)
            .filter_map(|w| {
                let (&leader, &follower) = (w.first()?, w.get(1)?);
                Some(factors::BinaryLexPair { leader, follower })
            })
            .collect();
        assert_eq!(det.propagator.static_lex_pairs(), expected_pairs.as_slice());

        // Dynamic orbital fixing must skip generators already broken by static lex pairs so
        // sibling_explored=true on y[0]=1 never falsely forces y[1]=1.
        let y0 = *ys.first().unwrap();
        let y1 = *ys.get(1).unwrap();
        let mut boxes = vec![(0_i64, 1_i64); k];
        boxes.extend(std::iter::repeat_n((0_i64, 10_i64), k));
        if let Some(slot) = boxes.get_mut(y0.slot()) {
            *slot = (1, 1);
        }
        let path = [symmetry::propagate::BranchDecision {
            column: u32::try_from(y0.slot()).unwrap(),
            branched_val: 1,
            sibling_explored: true,
        }];
        let out = det.propagator.propagate_boxes(
            &policy::SymmetryPolicy::default(),
            &mut boxes,
            symmetry::propagate::BoxSearchContext::new(&path, 1, 1),
            None,
            &mut clk,
        );
        assert!(
            !matches!(out, symmetry::propagate::PropagationOutcome::Propagated { ref fixings, .. } if !fixings.is_empty()),
            "k={k}: dynamic orbital must not double-break static-lex-covered generators"
        );
        assert_eq!(boxes.get(y1.slot()).copied(), Some((0, 1)));

        for trigger in [
            policy::SymmetryTrigger::FirstBranch,
            policy::SymmetryTrigger::Root,
        ] {
            let mut mip = policy::MipPolicy::default();
            mip.presolve.enabled = policy::Switch::Off;
            mip.cuts.enabled = policy::Switch::Off;
            mip.heur.enabled = policy::Switch::Off;
            mip.symmetry.trigger = trigger;
            let mut drv = search::KernelSearchDriver::new();
            let res = drv
                .solve(
                    search::SearchRequest::new(&prob, &mip, exec::Execution::Inline),
                    &mut NullObserver,
                )
                .unwrap();
            assert_eq!(res.status, search::SolveStatus::Optimal);
            let obj = res.levels.first().and_then(|l| l.best_incumbent.clone());
            assert_eq!(
                obj,
                Some(number::Rational::from(21_i128)),
                "k={k}, trigger={trigger:?}: optimal objective 2*3 + 15 = 21 must hold"
            );
        }
    }
}

#[test]
fn composes_with_orbitopes_and_skips_symmetry_cuts_under_vipr() {
    let mut b = problem::builder::Builder::new();
    let x00 = b.add_binary().unwrap();
    let x01 = b.add_binary().unwrap();
    let x02 = b.add_binary().unwrap();
    let x10 = b.add_binary().unwrap();
    let x11 = b.add_binary().unwrap();
    let x12 = b.add_binary().unwrap();
    let y0 = b.add_binary().unwrap();
    let y1 = b.add_binary().unwrap();
    let y2 = b.add_binary().unwrap();
    let f0 = b.add_continuous(0, 10).unwrap();
    let f1 = b.add_continuous(0, 10).unwrap();
    let f2 = b.add_continuous(0, 10).unwrap();

    b.add_linear_domain(
        vec![(x00, 1), (x01, 1), (x02, 1)],
        domain::Range::Equal(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x10, 1), (x11, 1), (x12, 1)],
        domain::Range::Equal(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .unwrap();
    for (tag, (a, c)) in [(x00, x10), (x01, x11), (x02, x12)].into_iter().enumerate() {
        b.add_linear_domain(
            vec![(a, 1), (c, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(2 + tag).unwrap(),
            )),
        )
        .unwrap();
    }
    for (idx, (&y, &f)) in [y0, y1, y2].iter().zip([f0, f1, f2].iter()).enumerate() {
        b.add_linear_domain(
            vec![(f, 1), (y, -10)],
            domain::Range::AtMost(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(10 + idx).unwrap(),
            )),
        )
        .unwrap();
    }
    b.add_linear_domain(
        vec![(f0, 1), (f1, 1), (f2, 1)],
        domain::Range::AtLeast(15),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(20)),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        [
            (x00, 1),
            (x01, 1),
            (x02, 1),
            (x10, 2),
            (x11, 2),
            (x12, 2),
            (y0, 3),
            (y1, 3),
            (y2, 3),
            (f0, 1),
            (f1, 1),
            (f2, 1),
        ],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let det = symmetry::detect_symmetries(
        &prob,
        policy::SymmetryPolicy::default(),
        graph::DetectionContext::default(),
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(det.propagator.orbitopes.len(), 1);
    assert_eq!(
        det.propagator.static_lex_pairs(),
        &[
            factors::BinaryLexPair {
                leader: y0,
                follower: y1,
            },
            factors::BinaryLexPair {
                leader: y1,
                follower: y2,
            },
        ]
    );

    let mut mip_std = policy::MipPolicy::default();
    mip_std.presolve.enabled = policy::Switch::Off;
    mip_std.cuts.enabled = policy::Switch::Off;
    mip_std.heur.enabled = policy::Switch::Off;

    let mut mip_vipr = mip_std;
    mip_vipr.cert.mode = policy::CertifiedMode::Vipr;
    mip_vipr.kernel.conflict_clauses = policy::Switch::Off;

    let mut drv = search::KernelSearchDriver::new();
    let res_std = drv
        .solve(
            search::SearchRequest::new(&prob, &mip_std, exec::Execution::Inline),
            &mut NullObserver,
        )
        .unwrap();
    let res_vipr = drv
        .solve(
            search::SearchRequest::new(&prob, &mip_vipr, exec::Execution::Inline),
            &mut NullObserver,
        )
        .unwrap();

    assert_eq!(res_std.status, search::SolveStatus::Optimal);
    assert_eq!(res_vipr.status, search::SolveStatus::Optimal);
    // Optimal = (1 + 2) from orbitope + (6 + 15) from parallel-arc = 24.
    let std_obj = res_std
        .levels
        .first()
        .and_then(|l| l.best_incumbent.clone());
    let vipr_obj = res_vipr
        .levels
        .first()
        .and_then(|l| l.best_incumbent.clone());
    assert_eq!(std_obj, Some(number::Rational::from(24_i128)));
    assert_eq!(vipr_obj, Some(number::Rational::from(24_i128)));
    #[cfg(feature = "vipr")]
    {
        assert_eq!(
            res_vipr.witnesses.vipr_status,
            milp_search::search::ViprStatus::Certified
        );
        assert!(res_vipr.witnesses.vipr_proof.is_some());
    }
}
