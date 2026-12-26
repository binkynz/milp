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
    let b_tiny_nnz = super::submip_presolve_cap_sub_ticks(cap_1024, 1);
    let b_small = super::submip_presolve_cap_sub_ticks(cap_1024, 20);
    let b_mid = super::submip_presolve_cap_sub_ticks(cap_1024, 5_000);
    let b_large = super::submip_presolve_cap_sub_ticks(cap_1024, 20_000);
    assert!(b_small > 0, "expected positive presolve budget floor");
    assert_eq!(
        b_tiny_nnz, b_small,
        "small nnz inputs should clamp to the same floor"
    );
    assert!(b_mid >= b_small, "budget must not decrease with nnz");
    assert!(
        b_large > b_mid,
        "budget must grow with nnz: {b_large} <= {b_mid}"
    );
    assert!(
        b_large <= cap_1024,
        "budget must not exceed outer cap: {b_large} > {cap_1024}"
    );

    let cap_64 = policy::DetBudget::from_ticks(64).sub_ticks();
    let b_clamped = super::submip_presolve_cap_sub_ticks(cap_64, 20_000);
    assert!(b_clamped > 0 && b_clamped < cap_64);
    assert!(b_clamped <= b_large);

    let tiny_cap_in = policy::DetBudget::from_ticks(1).sub_ticks();
    let b_tiny = super::submip_presolve_cap_sub_ticks(tiny_cap_in, 5_000);
    assert!(b_tiny > 0 && b_tiny < tiny_cap_in);

    let cap_10k = policy::DetBudget::from_ticks(10_000).sub_ticks();
    let b_huge = super::submip_presolve_cap_sub_ticks(cap_10k, 100_000);
    let b_huger = super::submip_presolve_cap_sub_ticks(cap_10k, 200_000);
    assert!(b_huge > b_large && b_huge < cap_10k);
    assert_eq!(
        b_huge, b_huger,
        "large nnz inputs should clamp to the same ceiling"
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

#[test]
fn build_sub_model_handles_fixed_inactive_only_if_and_iff_indicators() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mk_spec = |fixed| super::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds: Vec::new(),
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };

    // (a) Fixed-inactive OnlyIf with empty payload satisfying shifted range => infeasible.
    let mut b = problem::builder::Builder::new();
    let z = b.add_binary().expect("z");
    let x = b.add_integer(0_i64, 5_i64).expect("x");
    let y = b.add_binary().expect("y");
    b.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::OnlyIf,
        vec![(x, 1)],
        domain::Range::AtLeast(2),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("ind");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(y, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let res =
        build::build_sub_model(&km, &mk_spec(vec![(z, 0), (x, 3)]), &[], &mut frame).expect("ok");
    let _ = frame.finish();
    assert!(res.is_none());

    let has_single_term_row = |proj: &super::ProjectedSubModel, old_slot: usize, range| {
        proj.sub_prob().constraints().iter().any(|(_, c)| {
            matches!(
                c.kind(),
                problem::constraint::ConstraintKind::Linear(lin)
                    if lin.range() == range
                        && matches!(
                            lin.terms(),
                            &[(col, 1_i64)]
                                if proj.new_to_old.get(col.slot()).copied() == Some(old_slot)
                        )
            )
        })
    };
    let has_no_indicators = |proj: &super::ProjectedSubModel| {
        proj.sub_prob()
            .constraints()
            .iter()
            .all(|(_, c)| !matches!(c.kind(), problem::constraint::ConstraintKind::Indicator(_)))
    };

    // (b) Fixed-inactive OnlyIf with non-empty integer AtLeast(2) emits negated AtMost(1).
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj = build::build_sub_model(&km, &mk_spec(vec![(z, 0)]), &[], &mut frame)
        .expect("ok")
        .expect("feasible negated row");
    let _ = frame.finish();
    assert!(has_no_indicators(&proj));
    assert!(has_single_term_row(
        &proj,
        x.slot(),
        domain::Range::AtMost(1)
    ));

    // (c) Fixed-inactive Iff with non-empty integer AtMost(2) emits negated AtLeast(3).
    let mut b_iff = problem::builder::Builder::new();
    let z = b_iff.add_binary().expect("z");
    let x = b_iff.add_integer(0_i64, 5_i64).expect("x");
    b_iff
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::Iff,
            vec![(x, 1)],
            domain::Range::AtMost(2),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("iff");
    b_iff
        .add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_iff = model::Model::from_problem(&b_iff.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_iff = build::build_sub_model(&km_iff, &mk_spec(vec![(z, 0)]), &[], &mut frame)
        .expect("ok")
        .expect("feasible negated iff row");
    let _ = frame.finish();
    assert!(has_no_indicators(&proj_iff));
    assert!(has_single_term_row(
        &proj_iff,
        x.slot(),
        domain::Range::AtLeast(3)
    ));

    // (d) Fixed-inactive Iff with empty payload violating shifted range is tautological.
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let mut b_taut = problem::builder::Builder::new();
    let z = b_taut.add_binary().expect("z");
    let x = b_taut.add_integer(0_i64, 5_i64).expect("x");
    let y = b_taut.add_binary().expect("y");
    b_taut
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::Iff,
            vec![(x, 1)],
            domain::Range::AtMost(2),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("iff");
    b_taut
        .add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_taut = model::Model::from_problem(&b_taut.build().expect("prob")).expect("km");
    let res_taut =
        build::build_sub_model(&km_taut, &mk_spec(vec![(z, 0), (x, 4)]), &[], &mut frame)
            .expect("ok")
            .expect("tautological fixed-inactive iff");
    let _ = frame.finish();
    assert!(has_no_indicators(&res_taut));
    assert!(res_taut.sub_prob().constraints().is_empty());

    // (e) Fixed-inactive OnlyIf with Equal payload cannot be negated to one linear row => bail.
    let mut b_eq = problem::builder::Builder::new();
    let z = b_eq.add_binary().expect("z");
    let x = b_eq.add_integer(0_i64, 5_i64).expect("x");
    b_eq.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::OnlyIf,
        vec![(x, 1)],
        domain::Range::Equal(2),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("eq ind");
    b_eq.add_level(
        problem::objective::Sense::Minimize,
        [(x, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km_eq = model::Model::from_problem(&b_eq.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let res_eq =
        build::build_sub_model(&km_eq, &mk_spec(vec![(z, 0)]), &[], &mut frame).expect("ok");
    let _ = frame.finish();
    assert!(res_eq.is_none());

    // (f) Fixed-inactive OnlyIf with continuous payload cannot be negated to closed row => bail.
    let mut b_cont = problem::builder::Builder::new();
    let z = b_cont.add_binary().expect("z");
    let c = b_cont.add_continuous(0_i64, 5_i64).expect("c");
    b_cont
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(c, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cont ind");
    b_cont
        .add_level(
            problem::objective::Sense::Minimize,
            [(c, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_cont = model::Model::from_problem(&b_cont.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let res_cont =
        build::build_sub_model(&km_cont, &mk_spec(vec![(z, 0)]), &[], &mut frame).expect("ok");
    let _ = frame.finish();
    assert!(res_cont.is_none());
}

#[test]
fn build_sub_model_enforces_forced_literal_for_empty_payload_indicators() {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mk_spec = |fixed| super::SubMipSpec {
        fixed_integers: fixed,
        tightened_bounds: Vec::new(),
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rins,
        rule: Some(heur::RuleFamily::Rins),
        active_slot: 0,
        stop_mode: super::SubMipStopMode::ContinueImproving,
    };

    let has_forced_lit_row = |proj: &super::ProjectedSubModel, lit_slot: usize, val: i64| {
        proj.sub_prob().constraints().iter().any(|(_, c)| {
            matches!(
                c.kind(),
                problem::constraint::ConstraintKind::Linear(lin)
                    if lin.range() == domain::Range::Equal(val)
                        && matches!(
                            lin.terms(),
                            &[(col, 1_i64)]
                                if proj.new_to_old.get(col.slot()).copied() == Some(lit_slot)
                        )
            )
        })
    };
    let has_no_indicators = |proj: &super::ProjectedSubModel| {
        proj.sub_prob()
            .constraints()
            .iter()
            .all(|(_, c)| !matches!(c.kind(), problem::constraint::ConstraintKind::Indicator(_)))
    };

    // (a) Unfixed If indicator with empty violated payload forces z == 0.
    let mut b_if = problem::builder::Builder::new();
    let z = b_if.add_binary().expect("z");
    let x = b_if.add_integer(0_i64, 5_i64).expect("x");
    b_if.add_indicator_domain(
        z,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1)],
        domain::Range::AtLeast(3),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("if ind");
    b_if.add_level(
        problem::objective::Sense::Minimize,
        [(z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km_if = model::Model::from_problem(&b_if.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_if = build::build_sub_model(&km_if, &mk_spec(vec![(x, 1)]), &[], &mut frame)
        .expect("ok")
        .expect("forced z=0");
    let _ = frame.finish();
    assert!(has_no_indicators(&proj_if));
    assert!(has_forced_lit_row(&proj_if, z.slot(), 0));

    // (b) Unfixed OnlyIf indicator with empty satisfied payload forces z == 1.
    let mut b_only = problem::builder::Builder::new();
    let z = b_only.add_binary().expect("z");
    let x = b_only.add_integer(0_i64, 5_i64).expect("x");
    b_only
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(x, 1)],
            domain::Range::AtLeast(3),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("only_if ind");
    b_only
        .add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_only = model::Model::from_problem(&b_only.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_only = build::build_sub_model(&km_only, &mk_spec(vec![(x, 4)]), &[], &mut frame)
        .expect("ok")
        .expect("forced z=1");
    let _ = frame.finish();
    assert!(has_no_indicators(&proj_only));
    assert!(has_forced_lit_row(&proj_only, z.slot(), 1));

    // (c) Contradictory empty-payload indicators forcing z == 0 and z == 1 => infeasible.
    let mut b_contra = problem::builder::Builder::new();
    let z = b_contra.add_binary().expect("z");
    let x = b_contra.add_integer(0_i64, 5_i64).expect("x");
    b_contra
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1)],
            domain::Range::AtLeast(5),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("force 0");
    b_contra
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::OnlyIf,
            vec![(x, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("force 1");
    b_contra
        .add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_contra = model::Model::from_problem(&b_contra.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let res_contra =
        build::build_sub_model(&km_contra, &mk_spec(vec![(x, 2)]), &[], &mut frame).expect("ok");
    let _ = frame.finish();
    assert!(res_contra.is_none());

    // (d) Unfixed Iff with ActiveOn::Zero and empty violated payload forces z == 1.
    let mut b_iff = problem::builder::Builder::new();
    let z = b_iff.add_binary().expect("z");
    let x = b_iff.add_integer(0_i64, 5_i64).expect("x");
    b_iff
        .add_indicator_domain(
            z,
            problem::constraint::ActiveOn::Zero,
            problem::constraint::IndicatorMode::Iff,
            vec![(x, 1)],
            domain::Range::AtLeast(5),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("iff ind");
    b_iff
        .add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
    let km_iff = model::Model::from_problem(&b_iff.build().expect("prob")).expect("km");
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let proj_iff = build::build_sub_model(&km_iff, &mk_spec(vec![(x, 1)]), &[], &mut frame)
        .expect("ok")
        .expect("forced z=1");
    let _ = frame.finish();
    assert!(has_no_indicators(&proj_iff));
    assert!(has_forced_lit_row(&proj_iff, z.slot(), 1));
}
