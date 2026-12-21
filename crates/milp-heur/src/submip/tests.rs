#![allow(clippy::expect_used)]

//! Unit tests for auxiliary sub-MIP projection, lifting, cutoff bounds, and runner dispatch.

use std::sync::atomic::{AtomicUsize, Ordering};

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::model;
use milp_model::policy;

use super::SubSolveRunner;
use super::build;
use crate as heur;

struct CountingMockRunner {
    calls: AtomicUsize,
    saw_nested_runner: AtomicUsize,
}

impl CountingMockRunner {
    const fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            saw_nested_runner: AtomicUsize::new(0),
        }
    }
}

impl SubSolveRunner for CountingMockRunner {
    fn solve_submip(
        &self,
        req: super::SubSolveRequest<'_>,
        _cancel: Option<&clock::CancelToken>,
        _clock: &mut clock::DetClock,
    ) -> Result<super::SubMipOutcome, heur::HeurError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if req.extras.sub_solver.is_some() {
            self.saw_nested_runner.fetch_add(1, Ordering::Relaxed);
        }
        Ok(super::SubMipOutcome {
            candidate: None,
            lp_solves: 3,
            presolve_infeasible: false,
            reach: super::SubMipReach::RootSolved {
                after_root_sub_ticks: 10,
                to_first_leaf_sub_ticks: None,
                expired: false,
            },
        })
    }
}

fn simple_binary_km() -> (model::Model, problem::column::Id, problem::column::Id) {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cover");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 3_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    (km, x0, x1)
}

#[test]
fn run_submip_without_runner_returns_not_run() {
    let (km, x0, _) = simple_binary_km();
    let spec = super::SubMipSpec::from_fixed(
        vec![(x0, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let out = super::run_submip_with_extras(
        &km,
        &spec,
        super::SubMipExtraInput::default(),
        &heur_pol,
        &lp_pol,
        None,
        &mut clk,
    )
    .expect("ok");
    assert!(out.candidate.is_none());
    assert_eq!(out.lp_solves, 0);
    assert!(!out.presolve_infeasible);
    assert_eq!(out.reach, super::SubMipReach::NotRun);

    let cand = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk).expect("ok");
    assert!(cand.is_none());
}

#[test]
fn run_submip_dispatches_to_mock_runner_and_strips_nested_runner() {
    let (km, x0, _) = simple_binary_km();
    let spec = super::SubMipSpec::from_fixed(
        vec![(x0, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    let runner = CountingMockRunner::new();
    let heur_pol = policy::HeurPolicy::default();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let extras = super::SubMipExtraInput::default().with_sub_solver(Some(&runner));
    let out = super::run_submip_with_extras(&km, &spec, extras, &heur_pol, &lp_pol, None, &mut clk)
        .expect("ok");
    assert_eq!(runner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(runner.saw_nested_runner.load(Ordering::Relaxed), 0);
    assert_eq!(out.lp_solves, 3);
    assert!(matches!(
        out.reach,
        super::SubMipReach::RootSolved {
            after_root_sub_ticks: 10,
            ..
        }
    ));

    // Disabled policy short-circuits before calling the runner.
    let mut disabled = heur_pol;
    disabled.submip.enabled = policy::Switch::Off;
    let out_off =
        super::run_submip_with_extras(&km, &spec, extras, &disabled, &lp_pol, None, &mut clk)
            .expect("ok");
    assert_eq!(runner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(out_off.reach, super::SubMipReach::NotRun);

    // Cancelled token short-circuits before calling the runner.
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let out_cancel = super::run_submip_with_extras(
        &km,
        &spec,
        extras,
        &heur_pol,
        &lp_pol,
        Some(&cancel),
        &mut clk,
    )
    .expect("ok");
    assert_eq!(runner.calls.load(Ordering::Relaxed), 1);
    assert_eq!(out_cancel.reach, super::SubMipReach::NotRun);
}

#[test]
fn linear_row_implied_redundancy_detects_always_satisfied_rows() {
    let lower_dense = [domain::Endpoint::Finite(0), domain::Endpoint::Finite(0)];
    let upper_dense = [domain::Endpoint::Finite(1), domain::Endpoint::Finite(1)];
    let new_to_old = [0_usize, 1_usize];
    let sub0 = problem::column::Id::new(0);
    let sub1 = problem::column::Id::new(1);

    assert_eq!(
        build::classify_linear_row(
            &lower_dense,
            &upper_dense,
            &new_to_old,
            &[(sub0, 1), (sub1, 1)],
            domain::Range::AtMost(2),
        ),
        build::RowActivityStatus::Redundant,
    );
    assert_eq!(
        build::classify_linear_row(
            &lower_dense,
            &upper_dense,
            &new_to_old,
            &[(sub0, 1), (sub1, 1)],
            domain::Range::AtMost(1),
        ),
        build::RowActivityStatus::Active,
    );

    let tightened_upper = [domain::Endpoint::Finite(0), domain::Endpoint::Finite(1)];
    assert_eq!(
        build::classify_linear_row(
            &lower_dense,
            &tightened_upper,
            &new_to_old,
            &[(sub0, 1), (sub1, 1)],
            domain::Range::AtMost(1),
        ),
        build::RowActivityStatus::Redundant,
    );

    let open_lower = [domain::Endpoint::Finite(9), domain::Endpoint::Finite(0)];
    let open_upper = [domain::Endpoint::Free, domain::Endpoint::Finite(1)];
    assert_eq!(
        build::classify_linear_row(
            &open_lower,
            &open_upper,
            &new_to_old,
            &[(sub0, 10), (sub1, 1)],
            domain::Range::Equal(0),
        ),
        build::RowActivityStatus::Infeasible,
    );
}

#[test]
fn build_sub_model_returns_none_when_fixed_and_tightened_bounds_leave_row_infeasible() {
    let mut b = problem::builder::Builder::new();
    let x0 = b
        .add_column(
            problem::column::Column::bounded(0_i64, 10_i64, problem::column::Integrality::Integer)
                .expect("x0 col"),
        )
        .expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_binary().expect("z");

    b.add_linear(
        [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("eq0");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64), (z, 10_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let heur_pol = policy::HeurPolicy::default();

    let spec = super::SubMipSpec {
        fixed_integers: vec![(z, 0)],
        tightened_bounds: vec![(x0, domain::Side::Lower, 9)],
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };

    let mut frame = clk.push_frame(heur_pol.submip.submip_work_cap.as_cap());
    let built = build::build_sub_model(&km, &spec, &[], &mut frame).expect("build ok");
    let _ = frame.finish();
    assert!(built.is_none());
}

#[test]
fn build_sub_model_enforces_cutoff_bound_for_pure_int_and_continuous_objectives() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 5_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    // Fixing x0 = 0 leaves 5*x1 >= 5 alongside the injected strict cutoff row 5*x1 <= 4.
    let spec_tie = super::SubMipSpec {
        fixed_integers: vec![(x0, 0)],
        tightened_bounds: Vec::new(),
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: Some(number::Rational::from(5_i64)),
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_tie = super::ProjectedSubModel::build(&km, &spec_tie, &[], &mut frame)
        .expect("ok")
        .expect("single-row activity overlaps until propagation");
    let _ = frame.finish();
    assert!(proj_tie.is_cutoff_exact_strict(&km, &spec_tie));
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj_tie.fixed_dense, &spec_tie),
        Some(4)
    );
    let has_cutoff_row = proj_tie
        .sub_prob()
        .constraints()
        .iter()
        .any(|(_, c)| match c.kind() {
            problem::constraint::ConstraintKind::Linear(lin) => {
                lin.range() == domain::Range::AtMost(4)
            }
            _ => false,
        });
    assert!(has_cutoff_row);

    // Fixing x0 = 0 and tightening x1 >= 1 makes the strict cutoff row 5*x1 <= 4 infeasible at build time.
    let spec_infeas = super::SubMipSpec {
        tightened_bounds: vec![(x1, domain::Side::Lower, 1)],
        ..spec_tie.clone()
    };
    let mut frame_inf = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let built_inf = build::build_sub_model(&km, &spec_infeas, &[], &mut frame_inf).expect("ok");
    let _ = frame_inf.finish();
    assert!(built_inf.is_none());

    // With cutoff 6, x1 <= 1 remains feasible and is marked exact-strict.
    let spec_ok = super::SubMipSpec {
        cutoff_objective_upper: Some(number::Rational::from(6_i64)),
        ..spec_tie
    };
    let mut frame2 = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj = super::ProjectedSubModel::build(&km, &spec_ok, &[], &mut frame2)
        .expect("ok")
        .expect("feasible");
    let _ = frame2.finish();
    assert!(proj.is_cutoff_exact_strict(&km, &spec_ok));
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj.fixed_dense, &spec_ok),
        Some(5)
    );
}

#[test]
fn submip_presolve_budget_scales_with_nnz() {
    let cap_1024 = policy::DetBudget::from_ticks(1_024).sub_ticks();
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(cap_1024, 20),
        clock::DetClock::work_units_to_sub_ticks(32_768)
    );
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(cap_1024, 5_000),
        clock::DetClock::work_units_to_sub_ticks(40_000)
    );
    let cap_64 = policy::DetBudget::from_ticks(64).sub_ticks();
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(cap_64, 20_000),
        cap_64 / 4
    );
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(cap_1024, 20_000),
        clock::DetClock::work_units_to_sub_ticks(160_000)
    );
    let tiny_cap_in = policy::DetBudget::from_ticks(1).sub_ticks();
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(tiny_cap_in, 5_000),
        tiny_cap_in / 4
    );
    assert_eq!(
        super::submip_presolve_cap_sub_ticks(
            policy::DetBudget::from_ticks(10_000).sub_ticks(),
            100_000,
        ),
        clock::DetClock::work_units_to_sub_ticks(524_288)
    );
}

#[test]
fn compute_cutoff_bound_respects_offsets_and_continuous_objectives() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let z = b.add_continuous(0_i64, 10_i64).expect("z");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("cov");
    b.add_linear(
        [(x0, 1_i64), (z, -2_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 3_i64), (x1, 5_i64), (z, 2_i64)],
        4_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let cutoff_val = number::Rational::new(21_i128, 2_i128).expect("rational");
    let spec_cutoff = super::SubMipSpec {
        fixed_integers: vec![(x1, 1)],
        tightened_bounds: Vec::new(),
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: Some(cutoff_val),
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj = super::ProjectedSubModel::build(&km, &spec_cutoff, &[], &mut frame)
        .expect("ok")
        .expect("feasible");
    let _ = frame.finish();
    // 21/2 - (offset 4 + fixed 5*1) = 3/2 -> ceil 2 (non-strict due to continuous z).
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj.fixed_dense, &spec_cutoff),
        Some(2)
    );
    assert!(!proj.is_cutoff_exact_strict(&km, &spec_cutoff));
    let has_cutoff_row = proj.sub_prob().constraints().iter().any(|(_, c)| {
        matches!(
            c.kind(),
            problem::constraint::ConstraintKind::Linear(lin)
                if lin.range() == domain::Range::AtMost(2)
        )
    });
    assert!(has_cutoff_row);

    let spec_override = super::SubMipSpec {
        override_objective: Some(vec![(x0, 1_i64)]),
        ..spec_cutoff
    };
    let mut frame_ovr = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_ovr = super::ProjectedSubModel::build(&km, &spec_override, &[], &mut frame_ovr)
        .expect("ok")
        .expect("feasible");
    let _ = frame_ovr.finish();
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj_ovr.fixed_dense, &spec_override),
        None
    );
    assert!(!proj_ovr.is_cutoff_exact_strict(&km, &spec_override));
    let ovr_has_cutoff_row = proj_ovr.sub_prob().constraints().iter().any(|(_, c)| {
        matches!(
            c.kind(),
            problem::constraint::ConstraintKind::Linear(lin)
                if lin.range() == domain::Range::AtMost(2)
        )
    });
    assert!(!ovr_has_cutoff_row);
}

#[test]
fn compute_cutoff_bound_uses_strict_int_minus_one_only_on_pure_int_last_level() {
    let mut pb = problem::builder::Builder::new();
    let x0 = pb.add_binary().expect("x0");
    let x1 = pb.add_integer(0_i64, 5_i64).expect("x1");
    pb.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 2_i64), (x1, 3_i64)],
        5_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = pb.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

    let mut spec = super::SubMipSpec {
        fixed_integers: vec![(x0, 1)],
        tightened_bounds: Vec::new(),
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: Some(number::Rational::from(14_i64)),
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj = super::ProjectedSubModel::build(&km, &spec, &[], &mut frame)
        .expect("ok")
        .expect("feasible");
    let _ = frame.finish();
    // 14 - (offset 5 + fixed 2*1) = 7 -> strict int minus 1 = 6.
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj.fixed_dense, &spec),
        Some(6)
    );
    assert!(proj.is_cutoff_exact_strict(&km, &spec));
    assert!(proj.sub_prob().constraints().iter().any(|(_, c)| {
        matches!(
            c.kind(),
            problem::constraint::ConstraintKind::Linear(lin)
                if lin.range() == domain::Range::AtMost(6)
        )
    }));

    spec.override_objective = Some(vec![(x1, 1_i64)]);
    assert_eq!(
        build::compute_cutoff_bound_i64(&km, &proj.fixed_dense, &spec),
        None
    );
    assert!(!proj.is_cutoff_exact_strict(&km, &spec));
    spec.override_objective = None;

    let mut eb = problem::builder::Builder::new();
    let e0 = eb.add_binary().expect("e0");
    eb.add_level(
        problem::objective::Sense::Minimize,
        [(e0, 2_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("l0");
    eb.add_level(
        problem::objective::Sense::Minimize,
        [(e0, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("l1");
    let eprob = eb.build().expect("eprob");
    let ekm = model::Model::from_problem(&eprob).expect("ekm");
    let espec = super::SubMipSpec {
        fixed_integers: Vec::new(),
        ..spec.clone()
    };
    let mut eframe = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let eproj = super::ProjectedSubModel::build(&ekm, &espec, &[], &mut eframe)
        .expect("ok")
        .expect("feasible");
    let _ = eframe.finish();
    assert_eq!(
        build::compute_cutoff_bound_i64(&ekm, &eproj.fixed_dense, &espec),
        Some(14)
    );
    assert!(!eproj.is_cutoff_exact_strict(&ekm, &espec));

    let mut cb = problem::builder::Builder::new();
    let cx = cb.add_binary().expect("cx");
    let cz = cb.add_continuous(0_i64, 5_i64).expect("cz");
    cb.add_level(
        problem::objective::Sense::Minimize,
        [(cx, 2_i64), (cz, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("cobj");
    let cprob = cb.build().expect("cprob");
    let ckm = model::Model::from_problem(&cprob).expect("ckm");
    let mut cframe = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let cproj = super::ProjectedSubModel::build(&ckm, &espec, &[], &mut cframe)
        .expect("ok")
        .expect("feasible");
    let _ = cframe.finish();
    assert_eq!(
        build::compute_cutoff_bound_i64(&ckm, &cproj.fixed_dense, &espec),
        Some(14)
    );
    assert!(!cproj.is_cutoff_exact_strict(&ckm, &espec));
}
