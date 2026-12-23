//! Unit and parametric continuity tests for exact and working-LP continuous completion.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, builder, column, constraint, objective, scalar};
use milp_exact::number;

use crate::kernel::model;
use crate::lp_bridge::{basis, completion, completion_working, session};
use crate::policy;

#[test]
fn exact_completion_recovers_fractional_continuous_optimum_and_charges_its_work() {
    let mut mb = builder::Builder::new();
    let x_int = mb.add_binary().unwrap();
    let y_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    // When x_int = 1, 2*y_cont >= 3 - x_int = 2 => y_cont = 1 (actually 3*y_cont >= 2 => y_cont = 2/3)
    mb.add_linear_domain(
        vec![(x_int, 1), (y_cont, 3)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x_int, 1), (y_cont, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = completion::CompletionRequest {
        model: &km,
        fixed: &[(x_int, 1)],
        objective_slot: 0,
        policy: &lp_pol,
    };
    let status = completion::solve_exact_completion(&req, None, &mut clk);
    assert!(clk.spent_sub_ticks() > 0);
    match status {
        completion::CompletionStatus::OptimalExact { values } => {
            // 3 * y_cont >= 2 => y_cont = 2/3
            assert_eq!(values.len(), 2);
            let expected = number::Rational::new(2, 3).unwrap();
            assert_eq!(values.get(1), Some(&expected));
        }
        other => panic!("expected OptimalExact, got {other:?}"),
    }
}

#[test]
fn settle_primary_never_drops_settled_aux_optimal_on_primary_budget_exhaustion() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut aux_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut primary_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    let aux_req = session::LpRequest::from_policy(&lp_pol);
    let aux_out = aux_sess.solve(aux_req, None, &mut clk).unwrap();
    let aux_settlement = aux_sess
        .build_aux_settlement(&aux_out, clk.spent_sub_ticks())
        .unwrap();

    // Force zero work cap (`DetBudget::ZERO`) on primary settle to simulate partial budget stop.
    let decision = completion_working::settle_primary_or_adopt_aux(
        &mut primary_sess,
        policy::PositiveCount::const_new(1),
        policy::DetBudget::ZERO,
        Some(aux_settlement.clone()),
        policy::Switch::On,
        None,
        &mut clk,
    )
    .unwrap();

    match decision {
        completion_working::SettleDecision::AdoptedAux(adopted) => {
            assert_eq!(adopted.outcome, aux_settlement.outcome);
            assert!(matches!(
                adopted.outcome,
                basis::SettledOutcome::Optimal { .. }
            ));
        }
        completion_working::SettleDecision::PrimaryOptimal { .. } => {
            // If warm-started basis immediately solved in 0 work, PrimaryOptimal is also sound.
        }
        other => panic!("expected AdoptedAux (or immediate PrimaryOptimal), got {other:?}"),
    }
}

#[test]
fn metered_completion_charges_clock_and_uses_feasibility_fast_path() {
    let mut mb = builder::Builder::new();
    let x_int = mb.add_binary().unwrap();
    let z_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x_int, 2), (z_cont, -1)],
        domain::Range::AtMost(0),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    // Zero cost on z_cont -> FeasibilityOnly fast path when x_int=0 (z=0 is feasible).
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x_int, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_zero_cost = mb.build().unwrap();
    let km_zero = model::Model::from_problem(&prob_zero_cost).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let fixed_zero = [(x_int, 0)];
    let req_zero = completion::CompletionRequest::new(&km_zero, &fixed_zero, &lp_pol);
    let status_zero = completion::solve_exact_completion_metered(
        &req_zero,
        clock::QuantizedCap::from_ticks(64),
        1_024,
        None,
        &mut clk,
    );
    assert!(matches!(
        status_zero,
        completion::CompletionStatus::OptimalExact { .. }
    ));
    assert!(clk.spent_sub_ticks() > 0);
    assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);

    // Now give continuous column nonzero cost so simplex LP completion runs and charges Engine/Factorisation.
    let mut mb2 = builder::Builder::new();
    let x2 = mb2.add_binary().unwrap();
    let y2 = mb2
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb2.add_linear_domain(
        vec![(x2, 1), (y2, 3)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb2.add_level(
        objective::Sense::Minimize,
        vec![(x2, 1), (y2, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob_priced = mb2.build().unwrap();
    let km_priced = model::Model::from_problem(&prob_priced).unwrap();
    let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let fixed_priced = [(x2, 1)];
    let req_priced = completion::CompletionRequest::new(&km_priced, &fixed_priced, &lp_pol);
    let status_priced = completion::solve_exact_completion_metered(
        &req_priced,
        clock::QuantizedCap::from_ticks(64),
        1_024,
        None,
        &mut clk2,
    );
    let expected = number::Rational::new(2, 3).unwrap();
    match status_priced {
        completion::CompletionStatus::OptimalExact { values } => {
            assert_eq!(values.get(1), Some(&expected));
        }
        other => panic!("expected OptimalExact, got {other:?}"),
    }
    assert!(clk2.spent_sub_ticks() > 0);
    assert!(
        clk2.family_count(clock::CounterFamily::Engine) > 0
            || clk2.family_count(clock::CounterFamily::Factorisation) > 0
    );
}

#[test]
fn feasibility_only_fast_path_falls_through_to_simplex_when_zero_point_is_infeasible() {
    let mut mb = builder::Builder::new();
    let x_int = mb.add_binary().unwrap();
    let z_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    // Zero-cost continuous variable must still solve via simplex when z=0 is infeasible (z >= 3).
    mb.add_linear_domain(
        vec![(x_int, 1), (z_cont, 2)],
        domain::Range::AtLeast(6),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x_int, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();

    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let fixed = [(x_int, 1)];
    let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
    let status = completion::solve_exact_completion_metered(
        &req,
        clock::QuantizedCap::from_ticks(64),
        1_024,
        None,
        &mut clk,
    );
    match status {
        completion::CompletionStatus::OptimalExact { values } => {
            // 2 * z_cont >= 5 => z_cont = 5/2.
            assert_eq!(values.get(1), Some(&number::Rational::new(5, 2).unwrap()));
        }
        other => panic!("expected OptimalExact via simplex fallback, got {other:?}"),
    }
}

#[test]
fn metered_completion_retains_optimal_when_solve_finishes_near_frame_limit() {
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    let y = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x, 1), (y, 3)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1), (y, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();

    // Measure exact work needed to solve, then re-run with a tight frame that expires during
    // upkeep/flush right as Optimal is reached.
    let mut probe_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let fixed = [(x, 1)];
    let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
    let probe_status = completion::solve_exact_completion_metered(
        &req,
        clock::QuantizedCap::from_ticks(64),
        1_024,
        None,
        &mut probe_clk,
    );
    assert!(matches!(
        probe_status,
        completion::CompletionStatus::OptimalExact { .. }
    ));
    let tight_cap = clock::QuantizedCap::from_sub_ticks(probe_clk.spent_sub_ticks());
    let mut tight_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut outer = tight_clk.push_frame(tight_cap);
    let tight_status =
        completion::solve_exact_completion_metered(&req, tight_cap, 1_024, None, outer.clock_mut());
    let _ = outer.finish();
    match tight_status {
        completion::CompletionStatus::OptimalExact { values } => {
            assert_eq!(values.get(1), Some(&number::Rational::new(2, 3).unwrap()));
        }
        other => panic!("expected OptimalExact with exact tight cap, got {other:?}"),
    }
}

#[test]
fn completion_enforces_active_indicator_payloads_on_continuous_columns() {
    let mut mb = builder::Builder::new();
    let z_bin = mb.add_binary().unwrap();
    let y = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_indicator(
        z_bin,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(y, 1_i64)],
        scalar::LinearRange::ge(5_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(z_bin, 1), (y, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();

    // Active indicator forces y >= 5 -> optimal completion is y = 5 (not y = 0).
    let fixed_on = [(z_bin, 1)];
    let req_on = completion::CompletionRequest::new(&km, &fixed_on, &lp_pol);
    let mut clk_on = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    match completion::solve_exact_completion_metered(
        &req_on,
        clock::QuantizedCap::from_ticks(128),
        1_024,
        None,
        &mut clk_on,
    ) {
        completion::CompletionStatus::OptimalExact { values } => {
            assert_eq!(values.get(1), Some(&number::Rational::from(5_i64)));
        }
        other => panic!("expected OptimalExact y=5 when indicator active, got {other:?}"),
    }

    // Inactive indicator leaves y >= 0 -> optimal completion is y = 0.
    let fixed_off = [(z_bin, 0)];
    let req_off = completion::CompletionRequest::new(&km, &fixed_off, &lp_pol);
    let mut clk_off = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    match completion::solve_exact_completion_metered(
        &req_off,
        clock::QuantizedCap::from_ticks(128),
        1_024,
        None,
        &mut clk_off,
    ) {
        completion::CompletionStatus::OptimalExact { values } => {
            assert_eq!(values.get(1), Some(&number::Rational::from(0_i64)));
        }
        other => panic!("expected OptimalExact y=0 when indicator inactive, got {other:?}"),
    }
}

#[test]
fn completion_handles_inactive_iff_indicators_without_invalid_completions() {
    // Inactive Iff with fixed payload that satisfies the range must report Infeasible.
    let mut mb_fixed = builder::Builder::new();
    let z_lit = mb_fixed.add_binary().unwrap();
    let x_int = mb_fixed.add_binary().unwrap();
    let y_cont = mb_fixed
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_fixed
        .add_indicator(
            z_lit,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::Iff,
            vec![(x_int, 1_i64)],
            scalar::LinearRange::le(0_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb_fixed
        .add_level(
            objective::Sense::Minimize,
            vec![(y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let km_fixed = model::Model::from_problem(&mb_fixed.build().unwrap()).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let fixed_bad = [(z_lit, 0), (x_int, 0)];
    let req_bad = completion::CompletionRequest::new(&km_fixed, &fixed_bad, &lp_pol);
    let mut clk_bad = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    assert_eq!(
        completion::solve_exact_completion_metered(
            &req_bad,
            clock::QuantizedCap::from_ticks(64),
            1_024,
            None,
            &mut clk_bad,
        ),
        completion::CompletionStatus::Infeasible
    );

    // Inactive Iff over continuous y >= 5 when LP minimizes y -> y = 0 violates y >= 5
    // (satisfies !payload_holds), whereas y >= 5 when LP maximizes y -> Undecided, never invalid.
    let mut mb_cont = builder::Builder::new();
    let z_c = mb_cont.add_binary().unwrap();
    let y_c = mb_cont
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_cont
        .add_indicator(
            z_c,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::Iff,
            vec![(y_c, 1_i64)],
            scalar::LinearRange::ge(5_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
    mb_cont
        .add_level(
            objective::Sense::Minimize,
            vec![(y_c, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let km_cont = model::Model::from_problem(&mb_cont.build().unwrap()).unwrap();
    let fixed_off = [(z_c, 0)];
    let req_cont = completion::CompletionRequest::new(&km_cont, &fixed_off, &lp_pol);
    let mut clk_cont = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let status = completion::solve_exact_completion_metered(
        &req_cont,
        clock::QuantizedCap::from_ticks(64),
        1_024,
        None,
        &mut clk_cont,
    );
    assert!(
        !matches!(status, completion::CompletionStatus::OptimalExact { .. }),
        "inactive Iff must never return invalid OptimalExact when continuous payload holds: {status:?}"
    );
}

/// `n` blocks with `x_i` binary and `y_i, z_i` continuous: `y_i + 2 x_i - z_i <= 3/2` scaled
/// to integers (`2 y_i + 4 x_i - 2 z_i <= 3`), minimizing `x_i - y_i + 5 z_i`. The LP optimum
/// has `x_i = 0, y_i = 3/2`; fixing `x_i = 1` forces one basis change per block
/// (`y_i` leaves at zero, `z_i = 1/2` enters).
fn fixed_pivot_blocks(n: usize) -> (problem::Problem, Vec<column::Id>) {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    let mut xs = Vec::new();
    for _ in 0..n {
        let x = mb.add_binary().unwrap();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        let z = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_linear_domain(
            vec![(y, 2), (x, 4), (z, -2)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        obj.extend([(x, 1), (y, -1), (z, 5)]);
        xs.push(x);
    }
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();

    (mb.build().unwrap(), xs)
}

fn solved_working_lp(
    prob: &problem::Problem,
    lp_pol: policy::LpBridgePolicy,
    clk: &mut clock::DetClock,
) -> (model::Model, session::LpSession) {
    let km = model::Model::from_problem(prob).unwrap();
    let mut lp = session::LpSession::from_kernel_model(&km, lp_pol).unwrap();
    let req = session::LpRequest::from_policy(&lp_pol).with_budget(
        policy::PositiveCount::const_new(10_000),
        policy::LpBridgePolicy::default().node_work_cap,
    );
    assert!(matches!(
        lp.solve(req, None, clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));

    (km, lp)
}

#[test]
fn working_lp_completion_charges_its_pivots_and_restores_the_node_lp() {
    let (prob, xs) = fixed_pivot_blocks(3);
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let (km, mut lp) = solved_working_lp(&prob, lp_pol, &mut clk);
    let node_basis = lp.capture_basis(basis::CaptureWeights::Omit);

    let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();
    let spent_before = clk.spent_sub_ticks();
    let engine_before = clk.family_count(clock::CounterFamily::Engine);
    let pivots_before = lp.counters().pivots;
    let done = crate::lp_bridge::completion_working::complete_on_working_lp(
        &mut lp,
        &km,
        &fixed,
        lp_pol.node_work_cap,
        None,
        None,
        &mut clk,
    )
    .unwrap();
    let half = number::Rational::new(1, 2).unwrap();
    match done.status {
        completion::CompletionStatus::OptimalExact { values } => {
            for block in values.chunks(3) {
                assert_eq!(block.first(), Some(&number::Rational::from(1_i128)));
                assert_eq!(block.get(1), Some(&number::Rational::from(0_i128)));
                assert_eq!(block.get(2), Some(&half));
            }
        }
        other => panic!("expected exact working-LP completion, got {other:?}"),
    }
    assert!(done.resume_basis.is_none());
    // The fixed-integer re-solve pivots on the working LP and every pivot is charged.
    assert!(lp.counters().pivots > pivots_before);
    assert!(clk.family_count(clock::CounterFamily::Engine) > engine_before);
    assert!(clk.spent_sub_ticks() > spent_before);
    // The node LP's bounds and basis are restored for the caller.
    for &x in &xs {
        let b = lp.column_bounds(x).unwrap();
        assert_eq!((b.lower(), b.upper()), (0, 1));
    }
    assert_eq!(
        lp.capture_basis(basis::CaptureWeights::Omit).snapshot,
        node_basis.snapshot
    );
}

#[test]
fn interrupted_working_lp_completion_resumes_from_its_saved_basis() {
    let blocks = 4_usize;
    let (prob, xs) = fixed_pivot_blocks(blocks);
    let short_slice = policy::LpBridgePolicy {
        max_node_pivots: policy::PositiveCount::const_new(2),
        ..policy::LpBridgePolicy::default()
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let (km, mut lp) = solved_working_lp(&prob, short_slice, &mut clk);
    let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();

    // A two-pivot slice spends its budget re-entering from the node basis, so restarting from
    // the node basis on every attempt never finishes the four basis changes.
    for _ in 0..blocks.saturating_mul(2) {
        let cold = crate::lp_bridge::completion_working::complete_on_working_lp(
            &mut lp,
            &km,
            &fixed,
            short_slice.node_work_cap,
            None,
            None,
            &mut clk,
        )
        .unwrap();
        assert_eq!(cold.status, completion::CompletionStatus::Undecided);
        assert!(cold.resume_basis.is_some());
    }

    // Resuming from the saved completion basis finishes after about one attempt per pivot.
    let mut warm: Option<basis::BasisState> = None;
    let mut attempts = 0_usize;
    let finished = loop {
        attempts = attempts.saturating_add(1);
        assert!(
            attempts <= blocks.saturating_mul(2),
            "resumed completion must finish"
        );
        let done = crate::lp_bridge::completion_working::complete_on_working_lp(
            &mut lp,
            &km,
            &fixed,
            short_slice.node_work_cap,
            warm.as_ref(),
            None,
            &mut clk,
        )
        .unwrap();
        match done.status {
            completion::CompletionStatus::OptimalExact { values } => break values,
            completion::CompletionStatus::Undecided => {
                assert!(done.resume_basis.is_some());
                warm = done.resume_basis;
            }
            completion::CompletionStatus::Infeasible => panic!("completion is feasible"),
        }
    };
    assert!(attempts > 1);
    assert_eq!(finished.get(2), Some(&number::Rational::new(1, 2).unwrap()));
}

#[test]
fn paused_cold_completion_resumes_to_the_uncapped_vertex_across_ladder() {
    for blocks in [2_usize, 4, 8] {
        let (prob, xs) = fixed_pivot_blocks(blocks);
        let km = model::Model::from_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let fixed: Vec<(column::Id, i64)> = xs.iter().map(|&x| (x, 1)).collect();
        let req = completion::CompletionRequest::new(&km, &fixed, &lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let uncapped = completion::solve_exact_completion_resumable(
            &req,
            completion::CompletionBudget {
                work_cap: clock::QuantizedCap::UNBOUNDED,
                pivot_cap: u32::MAX,
            },
            None,
            None,
            &mut clk,
        );
        let completion::CompletionStatus::OptimalExact { values: want } = uncapped.status else {
            panic!("blocks={blocks}: uncapped completion must certify");
        };

        // Two pivots per call (the first re-enters from the loaded basis): every call but
        // the last pauses with a basis to resume from.
        let mut warm = None;
        let mut calls = 0_usize;
        let got = loop {
            calls = calls.saturating_add(1);
            assert!(
                calls <= blocks.saturating_mul(4),
                "blocks={blocks}: no progress"
            );
            let done = completion::solve_exact_completion_resumable(
                &req,
                completion::CompletionBudget {
                    work_cap: clock::QuantizedCap::UNBOUNDED,
                    pivot_cap: 2,
                },
                warm.as_ref(),
                None,
                &mut clk,
            );
            match done.status {
                completion::CompletionStatus::OptimalExact { values } => break values,
                completion::CompletionStatus::Undecided => {
                    assert!(done.resume_basis.is_some(), "blocks={blocks}");
                    warm = done.resume_basis;
                }
                completion::CompletionStatus::Infeasible => panic!("completion is feasible"),
            }
        };
        assert!(calls > 1, "blocks={blocks}: a one-pivot call never paused");
        assert_eq!(got, want, "blocks={blocks}");
    }
}

#[test]
fn all_fixed_completion_verifies_indicators_and_cardinalities() {
    let mut mb = builder::Builder::new();
    let z = mb.add_binary().unwrap();
    let x = mb.add_binary().unwrap();
    let y = mb.add_binary().unwrap();
    // If z = 1 then x + y <= 1; cardinality at least 1 of {x, y}.
    mb.add_indicator(
        z,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(x, 1_i64), (y, 1_i64)],
        scalar::LinearRange::le(1_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_cardinality(
        vec![x, y],
        constraint::CardinalitySense::AtLeast,
        1,
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(z, 1), (x, 2), (y, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

    // Satisfies indicator and cardinality: z=1, x=1, y=0.
    let ok_fixed = [(z, 1), (x, 1), (y, 0)];
    let ok_req = completion::CompletionRequest::new(&km, &ok_fixed, &lp_pol);
    assert!(matches!(
        completion::solve_exact_completion(&ok_req, None, &mut clk),
        completion::CompletionStatus::OptimalExact { .. }
    ));

    // Violates indicator: z=1, x=1, y=1.
    let bad_ind = [(z, 1), (x, 1), (y, 1)];
    let bad_ind_req = completion::CompletionRequest::new(&km, &bad_ind, &lp_pol);
    assert_eq!(
        completion::solve_exact_completion(&bad_ind_req, None, &mut clk),
        completion::CompletionStatus::Infeasible
    );

    // Violates cardinality: z=0, x=0, y=0.
    let bad_card = [(z, 0), (x, 0), (y, 0)];
    let bad_card_req = completion::CompletionRequest::new(&km, &bad_card, &lp_pol);
    assert_eq!(
        completion::solve_exact_completion(&bad_card_req, None, &mut clk),
        completion::CompletionStatus::Infeasible
    );
}

#[test]
fn finish_polish_with_cache_reset_advances_epoch_and_clears_loaded_basis() {
    let mut mb = builder::Builder::new();
    let x = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let y = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1), (y, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);
    assert!(matches!(
        lp.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    let _ = lp.capture_basis(basis::CaptureWeights::Include);
    assert!(lp.has_loaded_basis());
    let hold = lp.hold();
    let epoch_before = lp.basis_epoch();
    let backup = lp.simplex.begin_polish();
    lp.finish_polish_with_cache_reset(backup, None, &mut clk)
        .unwrap();
    assert!(lp.basis_epoch() > epoch_before);
    assert!(!lp.has_loaded_basis());
    // Resuming the prior hold copies `held_basis` back into `loaded_basis`, proving it was cleared too.
    lp.resume(&hold).unwrap();
    assert!(!lp.has_loaded_basis());
}

#[test]
fn complete_on_working_lp_exercises_try_strict_and_invalid_column_paths() {
    let mut mb = builder::Builder::new();
    let z_bin = mb.add_binary().unwrap();
    let y_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_indicator(
        z_bin,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(y_cont, 1_i64)],
        scalar::LinearRange::ge(5_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(z_bin, 1), (y_cont, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol)
        .with_bound_mode(policy::BoundEvalMode::Direct)
        .with_reduced_costs(policy::Switch::On);
    assert!(matches!(
        lp.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    assert!(lp.last_reduced_costs().is_some());

    // Fixing z_bin = 1 gives a linear-optimal vertex (z=1, y=0) that fails the indicator check,
    // driving `try_strict` -> `finish_polish_with_cache_reset` while still restoring the node LP.
    let _ = lp.capture_basis(basis::CaptureWeights::Include);
    assert!(lp.has_loaded_basis());
    let strict_res = completion_working::complete_on_working_lp_with_cutoff(
        &mut lp,
        &km,
        &[(z_bin, 1)],
        completion_working::WorkingCompletionOptions {
            work: lp_pol.node_work_cap,
            warm: None,
            cutoff: None,
        },
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(strict_res.status, completion::CompletionStatus::Undecided);
    // `finish_polish_with_cache_reset` clears both `loaded_basis` and `held_basis`, so after
    // `resume(&hold)` restores the hold the cache remains empty rather than retaining stale data.
    assert!(!lp.has_loaded_basis());
    assert!(lp.last_reduced_costs().is_some());
    let z_bounds = lp.column_bounds(z_bin).unwrap();
    assert_eq!((z_bounds.lower(), z_bounds.upper()), (0, 1));

    // Passing a nonexistent column hits the early undecided exit without losing reduced costs.
    let missing = column::Id::new(99);
    let missing_res = completion_working::complete_on_working_lp_with_cutoff(
        &mut lp,
        &km,
        &[(missing, 0)],
        completion_working::WorkingCompletionOptions {
            work: lp_pol.node_work_cap,
            warm: None,
            cutoff: None,
        },
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(missing_res.status, completion::CompletionStatus::Undecided);
    assert!(lp.last_reduced_costs().is_some());

    // Passing an out-of-range integer fixing returns Infeasible cleanly.
    let oor_res = completion_working::complete_on_working_lp_with_cutoff(
        &mut lp,
        &km,
        &[(z_bin, 2)],
        completion_working::WorkingCompletionOptions {
            work: lp_pol.node_work_cap,
            warm: None,
            cutoff: None,
        },
        None,
        &mut clk,
    )
    .unwrap();
    assert_eq!(oor_res.status, completion::CompletionStatus::Infeasible);
    assert!(lp.last_reduced_costs().is_some());
}

#[test]
fn complete_on_working_lp_with_cutoff_restores_reduced_costs_cleanly() {
    let mut mb = builder::Builder::new();
    let x_int = mb.add_binary().unwrap();
    let y_cont = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x_int, 1), (y_cont, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x_int, 5), (y_cont, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol)
        .with_bound_mode(policy::BoundEvalMode::Direct)
        .with_reduced_costs(policy::Switch::On);
    let _ = lp.solve(req, None, &mut clk).unwrap();
    assert!(lp.last_reduced_costs().is_some());

    let canonical = number::Rational::from(100_i128);
    let cutoff = completion_working::CompletionCutoff {
        lp_cutoff: Some(100),
        canonical_bound: &canonical,
        offset: 0,
        ties_prune: false,
    };
    let res = completion_working::complete_on_working_lp_with_cutoff(
        &mut lp,
        &km,
        &[(x_int, 1)],
        completion_working::WorkingCompletionOptions {
            work: lp_pol.node_work_cap,
            warm: None,
            cutoff: Some(&cutoff),
        },
        None,
        &mut clk,
    )
    .unwrap();
    assert!(matches!(
        res.status,
        completion::CompletionStatus::OptimalExact { .. }
    ));
    assert!(lp.last_reduced_costs().is_some());
}

#[test]
fn reduced_rows_satisfied_rejects_out_of_range_column_index() {
    let rows = vec![completion::ReducedRow {
        terms: vec![(2, 1)],
        range: domain::Range::Equal(0),
    }];
    let err = completion::attempt::reduced_rows_satisfied_by_i64(&rows, &[0, 0]).unwrap_err();
    assert_eq!(err.at(), "completion::cont_val_oob");
    assert_eq!(
        completion::attempt::reduced_rows_satisfied_by_i64(&rows, &[0, 0, 0]),
        Ok(true)
    );
    assert_eq!(
        completion::attempt::reduced_rows_satisfied_by_i64(&rows, &[0, 0, 1]),
        Ok(false)
    );
}
