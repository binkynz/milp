//! Unit tests for the top-level primal simplex engine lifecycle and masking.

use std::sync::Arc;

use milp_core::clock;

use super as primal;
use crate::bound::proof;
use crate::model::{builder, column, fixture, row};
use crate::state;
use crate::{basis, counter, dual, policy, scale, session, solve};

#[test]
fn column_active_mask_restricts_primal_entering_candidates_for_sifting() {
    // Minimize 10*x0 + 8*x1 + x2 + 2*x3 s.t. x0 + x1 + x2 + x3 >= 1, x in [0, 2].
    // With positive costs, `State::slack` starts all x_j at Lower = 0.
    // Masked to [true, true, false, false]: Phase I reaches x1 = 1 (x0 = x2 = x3 = 0),
    // objective = 8.0. Unmasked solve then switches to x2 = 1, objective = 1.0.
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 2)).unwrap();
    let x1 = b.column(fixture::bounds(0, 2)).unwrap();
    let x2 = b.column(fixture::bounds(0, 2)).unwrap();
    let x3 = b.column(fixture::bounds(0, 2)).unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 1), (x2, 1), (x3, 1)]),
        row::Range::AtLeast(1),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x0, 10), (x1, 8), (x2, 1), (x3, 2)]))
        .unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);

    let mut st_masked = state::State::slack(&model, &scaling);
    let mut bs_masked = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
    let mut pr_masked = primal::Primal::new(&scaling, policy::SimplexPolicy::default());
    let mut cnt_masked = counter::Counters::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mask = [true, true, false, false];

    pr_masked.begin(&mut bs_masked, solve::Pivots::new(1_000));
    assert_eq!(
        pr_masked
            .start(
                &mut bs_masked,
                &mut st_masked,
                primal::RunEnv {
                    model: &model,
                    scaling: &scaling,
                    counters: &mut cnt_masked,
                    cancel: None,
                },
                &mut clk,
            )
            .unwrap(),
        dual::StartOutcome::Started
    );
    let exit = pr_masked
        .iterate_filtered(
            &mut bs_masked,
            &mut st_masked,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt_masked,
                cancel: None,
            },
            Some(&mask),
            &mut clk,
        )
        .unwrap();
    assert_eq!(exit, dual::iteration::Exit::Optimal);
    assert_eq!(st_masked.primal().value(x2.into()).unwrap(), 0.0);
    assert_eq!(st_masked.primal().value(x3.into()).unwrap(), 0.0);
    assert!((st_masked.primal().value(x1.into()).unwrap() - 1.0).abs() < 1e-9);

    // Unmasked solve on the full columns reaches x2 = 1, obj = 1.
    let exit_full = pr_masked
        .iterate(
            &mut bs_masked,
            &mut st_masked,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt_masked,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(exit_full, dual::iteration::Exit::Optimal);
    assert!((st_masked.primal().value(x2.into()).unwrap() - 1.0).abs() < 1e-9);
}

#[test]
fn phase1_farkas_certifies_infeasible_system_cleanly() {
    let mut b = builder::Builder::new();
    let x0 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
    let x1 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
    let x2 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(2))
        .unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 1), (x2, -1)]),
        row::Range::AtMost(0),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x0, 1), (x1, 1), (x2, 1)]))
        .unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
    let mut pr = primal::Primal::new(&scaling, policy::SimplexPolicy::default());
    let mut cnt = counter::Counters::default();
    let mut pf = proof::Proof::new(model.rows(), model.columns());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    pr.begin(&mut bs, solve::Pivots::new(1_000));
    assert_eq!(
        pr.start(
            &mut bs,
            &mut st,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap(),
        dual::StartOutcome::Started
    );
    let exit = pr
        .iterate(
            &mut bs,
            &mut st,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap();
    let dual::iteration::Exit::Ray { direction, .. } = exit else {
        panic!("expected Farkas ray exit, got {exit:?}");
    };
    let sess = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let farkas = pf
        .certify(
            &model,
            &scaling,
            &st,
            proof::Ray {
                rho: bs.workspace().rho(),
                direction,
                binding: sess.binding(),
            },
            &mut cnt,
        )
        .unwrap();
    assert!(farkas.is_some());
}

#[test]
fn perturbation_off_degeneracy_triggers_bland_and_stall_exits_trouble_dual() {
    let mut b = builder::Builder::new();
    let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
    b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(10))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let off_policy = policy::SimplexPolicy {
        perturbation: policy::PerturbationPolicy {
            mode: policy::Perturbation::Off,
            ..policy::PerturbationPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut bs = basis::Basis::new(&scaling, off_policy);
    let mut pr = primal::Primal::new(&scaling, off_policy);
    let mut cnt = counter::Counters::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    pr.begin(&mut bs, solve::Pivots::new(1_000));
    assert_eq!(
        pr.start(
            &mut bs,
            &mut st,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap(),
        dual::StartOutcome::Started
    );

    let allowance = crate::state::domain::Allowance::Loose(1e-7);
    for _ in 0..=primal::UNPERTURBED_STALL_LIMIT {
        pr.advance_step_bookkeeping(
            &mut bs,
            &mut st,
            &primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            crate::primal::ratio::StepClass::Degenerate,
            (
                allowance,
                primal::pricing::StepBoundary::InPlace,
                crate::state::partition::ColumnScope::All,
            ),
            &mut clk,
        )
        .unwrap();
    }
    assert!(pr.degen_unperturbed_streak >= primal::UNPERTURBED_BLAND_STREAK);
    let exit = pr
        .iterate(
            &mut bs,
            &mut st,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap();
    assert_eq!(exit, dual::iteration::Exit::Trouble(solve::Trouble::Dual));
}

#[test]
fn flush_touched_to_clock_absorbs_chuzr_and_phase1_finish_preserves_perturbation() {
    let mut b = builder::Builder::new();
    let x0 = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
    b.row(fixture::terms([(x0, 1)]), row::Range::AtLeast(1))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, 1)])).unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let on_policy = policy::SimplexPolicy {
        perturbation: policy::PerturbationPolicy {
            mode: policy::Perturbation::On,
            ..policy::PerturbationPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut bs = basis::Basis::new(&scaling, on_policy);
    let mut pr = primal::Primal::new(&scaling, on_policy);
    let mut cnt = counter::Counters::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    pr.begin(&mut bs, solve::Pivots::new(1_000));
    assert_eq!(
        pr.start(
            &mut bs,
            &mut st,
            primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            &mut clk,
        )
        .unwrap(),
        dual::StartOutcome::Started
    );
    // `start` flushes phase1 + seed_weights scans into `clocked_touched` via `flush_touched_to_clock`.
    pr.flush_touched_to_clock(&mut bs, &mut clk);
    assert!(pr.clocked_touched.linear.chuzr > 0);
    // After a clean Phase I -> Phase II handoff with Perturbation::On, perturbation must NOT be
    // locked in PolishDisabled, so `allows_primal_shift` remains true for Phase II.
    pr.handoff_to_phase2(
        &mut bs,
        &mut st,
        (
            &primal::RunEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut cnt,
                cancel: None,
            },
            crate::state::partition::ColumnScope::All,
        ),
        &mut clk,
    )
    .unwrap();
    assert!(
        pr.perturbation
            .allows_primal_shift(on_policy.numerical.feasibility.primal)
    );
}
