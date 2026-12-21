//! Integration tests covering `SearchRequest::with_ablation` wiring and deterministic execution.

use milp_core::domain;
use milp_core::exec;
use milp_core::problem::{builder, constraint, objective};
use milp_model::{ablation, policy};
use milp_search::{self as search, SolveDriver as _};

#[test]
fn search_request_with_ablation_defaults_empty_and_executes_cleanly() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().expect("x0");
    let x1 = mb.add_binary().expect("x1");
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("row");
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 5), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = mb.build().expect("prob");
    let pol = policy::MipPolicy::default();

    let default_req = search::SearchRequest::new(&prob, &pol, exec::Execution::Inline);
    assert!(default_req.ablation.disabled.is_empty());
    assert!(default_req.ablation.effort_per_mille.is_empty());

    let mut ov = ablation::AblationOverrides::default();
    ov.disable(ablation::ComponentId::Presolve(
        ablation::PresolveRuleId::DualFix,
    ));
    ov.disable(ablation::ComponentId::Cut(ablation::CutFamily::Gomory));
    ov.disable(ablation::ComponentId::Symmetry(
        ablation::SymmetryKind::Orbitopal,
    ));
    ov.disable(ablation::ComponentId::Heur(
        ablation::HeurRuleId::FeasibilityPump,
    ));

    let ablated_req =
        search::SearchRequest::new(&prob, &pol, exec::Execution::Inline).with_ablation(ov.clone());
    assert_eq!(ablated_req.ablation, ov);

    let mut driver = search::KernelSearchDriver::new();
    let mut obs = search::NullObserver;
    let out = driver
        .solve(ablated_req, &mut obs)
        .expect("ablated solve succeeds");
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let inc = out.incumbent.expect("incumbent");
    assert_eq!(
        inc.point.objective,
        milp_exact::number::Rational::from(2_i64)
    );
}

#[test]
fn solve_with_ablation_disables_pre_lp_first_incumbent_rule_end_to_end() {
    let mut mb = builder::Builder::new();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    let vars: Vec<_> = (0..6).map(|_| mb.add_binary().expect("bin")).collect();
    mb.add_linear_domain(
        vars.iter().map(|&v| (v, 1_i64)).collect(),
        domain::Range::AtLeast(2),
        origin,
    )
    .expect("cover");
    mb.add_level(
        objective::Sense::Minimize,
        vars.iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(i + 1).unwrap_or(1))),
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = mb.build().expect("prob");

    let mut pol = policy::MipPolicy::default();
    pol.presolve.enabled = policy::Switch::Off;

    let mut driver = search::KernelSearchDriver::new();
    let mut obs = search::NullObserver;
    let base_out = driver
        .solve(
            search::SearchRequest::new(&prob, &pol, exec::Execution::Inline),
            &mut obs,
        )
        .expect("baseline solve succeeds");
    assert_eq!(base_out.status, search::SolveStatus::Optimal);
    let base_inc = base_out.incumbent.expect("baseline incumbent");
    let winner = base_inc
        .first_found()
        .rule
        .expect("baseline first incumbent comes from a heuristic rule");
    assert_eq!(
        base_inc.first_found().discovery.stage,
        milp_heur::ExecutionStage::PreLp,
        "expected pre-LP rule to find the baseline incumbent"
    );

    let mut ov = ablation::AblationOverrides::default();
    ov.disable(winner.component_id());
    let ablated_out = driver
        .solve(
            search::SearchRequest::new(&prob, &pol, exec::Execution::Inline).with_ablation(ov),
            &mut obs,
        )
        .expect("ablated solve succeeds");
    assert_eq!(ablated_out.status, search::SolveStatus::Optimal);
    let ablated_inc = ablated_out.incumbent.expect("ablated incumbent");
    assert_eq!(ablated_inc.point.objective, base_inc.point.objective);
    assert_ne!(
        ablated_inc.first_found().rule,
        Some(winner),
        "disabled pre-LP rule {winner:?} must not produce the first incumbent"
    );
    assert_ne!(
        ablated_inc.found().rule,
        Some(winner),
        "disabled pre-LP rule {winner:?} must not produce the final incumbent"
    );
}
