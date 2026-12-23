//! Unit tests for the top-level primal simplex engine lifecycle and masking.

use std::sync::Arc;

use milp_core::index::Key as _;
use milp_core::{clock, domain};

use super as primal;
use crate::bound::proof;
use crate::model::{builder, column, fixture, row};
use crate::primal::{acceptance, pricing, ratio, weights};
use crate::state::{self, partition};
use crate::{basis, counter, dual, policy, scale, session, slot, solve};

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
    let mut pf = proof::Proof::new();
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
                weights::StepBoundary::InPlace,
                crate::state::partition::scope::ColumnScope::All,
            ),
            &mut clk,
        )
        .unwrap();
    }
    assert!(pr.stall.degen_unperturbed_streak >= primal::UNPERTURBED_BLAND_STREAK);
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

// The perturbation may shift this solve, so the unperturbed stall count never runs: idle windows
// alone must turn on Bland's rule and then end it.
#[test]
fn a_stall_under_perturbation_turns_on_bland_and_then_ends_the_solve() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(10))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let settings = policy::SimplexPolicy::default();
    let mut bs = basis::Basis::new(&scaling, settings);
    let mut pr = primal::Primal::new(&scaling, settings);
    let mut cnt = counter::Counters::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut env = primal::RunEnv {
        model: &model,
        scaling: &scaling,
        counters: &mut cnt,
        cancel: None,
    };

    pr.begin(&mut bs, solve::Pivots::new(1_000_000));
    pr.core.phase.set_phase_ii();
    let tolerance = settings.numerical.feasibility.primal;
    assert!(pr.core.perturbation.allows_primal_shift(tolerance));

    let mut bland_at = None;
    let mut pivots = 0_u32;
    let trouble = loop {
        if let Some(trouble) = pr.stuck(st.partition().vars(), tolerance) {
            break trouble;
        }
        pr.advance_step_bookkeeping(
            &mut bs,
            &mut st,
            &env,
            ratio::StepClass::Degenerate,
            (
                state::domain::Allowance::Loose(tolerance),
                weights::StepBoundary::InPlace,
                partition::scope::ColumnScope::All,
            ),
            &mut clk,
        )
        .unwrap();
        pivots += 1;
        if pr.stall.progress.bland(pr.core.phase.mode()) {
            bland_at.get_or_insert(pivots);
        }
        assert!(pivots < 1_000_000, "never stuck");
    };
    assert_eq!(trouble, solve::Trouble::Dual);
    assert!(bland_at.is_some_and(|at| at < pivots / 4));

    let exit = pr.pivots(
        &mut bs,
        &mut st,
        &mut env,
        partition::scope::ColumnScope::All,
        &mut clk,
    );
    assert_eq!(exit, Ok(dual::iteration::Exit::Trouble(trouble)));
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
    assert!(pr.clocked.touched.linear.chuzr > 0);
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
            crate::state::partition::scope::ColumnScope::All,
        ),
        &mut clk,
    )
    .unwrap();
    assert!(
        pr.core
            .perturbation
            .allows_primal_shift(on_policy.numerical.feasibility.primal)
    );
}

#[test]
fn pse_updates_match_direct_recomputation_and_active_mask_excludes_columns() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    let x2 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 2), (x2, 3)]),
        row::Range::AtMost(10),
    )
    .unwrap();
    b.row(
        fixture::terms([(x0, 2), (x1, 1), (x2, 4)]),
        row::Range::AtMost(10),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x0, -3), (x1, -10), (x2, -20)]))
        .unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
    let mut cnt = counter::Counters::default();
    let vars = st.partition().vars();
    let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::SteepestEdge);
    let mut adapter = acceptance::PricingAdapter::new(&mut pr, vars);
    assert!(
        bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
            .unwrap()
            .is_some()
    );
    let flips: Vec<slot::Var> = [x0, x1, x2]
        .into_iter()
        .map(slot::Var::from)
        .filter(|&v| st.partition().status(v).ok() == Some(partition::Status::Upper))
        .collect();
    if !flips.is_empty() {
        bs.ftran_flip(&scaling, &st, &flips).unwrap();
        let _ = st.placement().flip(&flips, bs.workspace().flip()).unwrap();
    }
    bs.recompute_primals(&scaling, &mut st).unwrap();
    let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

    pr.seed_weights_scoped(&scaling, &st, partition::scope::ColumnScope::All)
        .unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Mask out x2 so only x0 or x1 can be chosen.
    let mask = [true, true, false];
    let pick = pr
        .pick_entering(
            pricing::PickEnv {
                state: &st,
                structurals: scaling.structurals(),
                dual_tol: 1e-7,
                polish: ratio::PolishMode::Standard,
                retry_guard: None,
            },
            partition::scope::ColumnScope::Mask(&mask),
            &mut clk,
            |_| false,
        )
        .unwrap();
    let pricing::PickOutcome::Found(entering) = pick else {
        panic!("expected Found candidate, got {pick:?}");
    };
    assert_ne!(entering.var, slot::Var::from(x2));

    let pos0 = slot::Position::from_slot(0);
    let leaving = st.partition().basic_at(pos0).unwrap();
    bs.ftran_column(&scaling, entering.var).unwrap();
    let alpha_p = bs.workspace().column().value(pos0).unwrap();
    bs.btran_unit(pos0).unwrap();
    bs.price_indexed_scoped(&scaling, &st, partition::scope::ColumnScope::All)
        .unwrap();
    st.placement()
        .pivot(
            pos0,
            entering.var,
            bs.workspace().column(),
            partition::Status::Upper,
        )
        .unwrap();
    let theta_d = entering.reduced / alpha_p;
    {
        let ws = bs.workspace();
        st.step_duals_primal(theta_d, ws.rho(), ws.row(), (entering.var, leaving))
            .unwrap();
    }
    pr.update_after_pivot_scoped(
        &mut bs,
        &scaling,
        &st,
        entering.var,
        (pos0, leaving, alpha_p),
        partition::scope::ColumnScope::All,
    )
    .unwrap();
    let _ = bs.primal_exchange(pos0, entering.var).unwrap();

    for slot in 0..vars {
        let var = slot::Var::from_slot(slot);
        if st.partition().status(var).unwrap() == partition::Status::Basic(pos0)
            || st.partition().status(var).unwrap()
                == partition::Status::Basic(slot::Position::from_slot(1))
        {
            continue;
        }
        bs.ftran_column(&scaling, var).unwrap();
        let norm_sq: f64 = bs.workspace().column().entries().map(|(_, a)| a * a).sum();
        let expected = (1.0 + norm_sq).max(1.0);
        let stored = *pr.weights_ref().values().get(var.slot()).unwrap();
        assert!(
            (stored - expected).abs() <= 1e-9 * expected,
            "weight mismatch on {var:?}: stored={stored}, expected={expected}"
        );
    }
}

#[test]
fn pick_entering_flushes_scans_and_honors_mid_sweep_det_clock_budget() {
    let mut b = builder::Builder::new();
    let cols: Vec<_> = (0..1024)
        .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    b.row(
        fixture::terms(cols.iter().map(|&c| (c, 1))),
        row::Range::AtMost(100),
    )
    .unwrap();
    let last = *cols.last().unwrap();
    let mut terms: Vec<_> = cols
        .iter()
        .take(cols.len().saturating_sub(1))
        .map(|&c| (c, 1_i64))
        .collect();
    terms.push((last, -1));
    let (b, _) = b.objective(fixture::terms(terms)).unwrap();
    let model = Arc::new(b.build());
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let vars = st.partition().vars();
    for slot in 0..cols.len() {
        let var = slot::Var::from_slot(u32::try_from(slot).unwrap());
        st.set_reduced(var, if slot + 1 == cols.len() { -1.0 } else { 1.0 })
            .unwrap();
    }
    let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
    let weights = clock::FamilyWeights::default()
        .with(clock::CounterFamily::Engine, 4096)
        .with(clock::CounterFamily::Scan, 4096);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1));

    let pick = pr
        .pick_entering(
            pricing::PickEnv {
                state: &st,
                structurals: scaling.structurals(),
                dual_tol: 1e-7,
                polish: ratio::PolishMode::Standard,
                retry_guard: None,
            },
            partition::scope::ColumnScope::All,
            frame.clock_mut(),
            |c| c.is_frame_expired(),
        )
        .unwrap();
    assert!(matches!(pick, pricing::PickOutcome::Budget));
    assert!(frame.clock_mut().is_frame_expired());
    assert!(pr.sweep_remaining() > 0 && pr.sweep_remaining() < vars);
}

#[test]
fn tabu_cols_bitmap_filters_and_resets_cleanly() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(10))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x0, -10), (x1, -2)])).unwrap();
    let model = b.build();
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let x0_var = slot::Var::from(x0);
    let x1_var = slot::Var::from(x1);
    st.set_reduced(x0_var, -10.0).unwrap();
    st.set_reduced(x1_var, -2.0).unwrap();

    let vars = st.partition().vars();
    let mut pr = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
    pr.mark_tabu_col(x0_var);
    assert!(pr.has_tabu_cols());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let first = pr
        .pick_entering(
            pricing::PickEnv {
                state: &st,
                structurals: scaling.structurals(),
                dual_tol: 1e-7,
                polish: ratio::PolishMode::Standard,
                retry_guard: None,
            },
            partition::scope::ColumnScope::All,
            &mut clk,
            |_| false,
        )
        .unwrap();
    let pricing::PickOutcome::Found(cand1) = first else {
        panic!("expected x1 candidate");
    };
    assert_eq!(cand1.var, x1_var);

    pr.clear_tabu_cols();
    assert!(!pr.has_tabu_cols());
    pr.invalidate_shortlist(vars);
    let second = pr
        .pick_entering(
            pricing::PickEnv {
                state: &st,
                structurals: scaling.structurals(),
                dual_tol: 1e-7,
                polish: ratio::PolishMode::Standard,
                retry_guard: None,
            },
            partition::scope::ColumnScope::All,
            &mut clk,
            |_| false,
        )
        .unwrap();
    let pricing::PickOutcome::Found(cand2) = second else {
        panic!("expected x0 candidate after clearing tabu");
    };
    assert_eq!(cand2.var, x0_var);
}

#[test]
fn scan_contiguous_chunk8_matches_scalar_across_widths_and_guards() {
    let pick_pair = |fast_state: &state::State,
                     guarded_state: &state::State,
                     scope: partition::scope::ColumnScope<'_>,
                     tabu: Option<slot::Var>| {
        let vars = fast_state.partition().vars();
        let mut pr_fast = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        let mut pr_scalar = pricing::Pricing::new(vars, policy::PrimalPricing::Devex);
        if let Some(t) = tabu {
            pr_fast.mark_tabu_col(t);
            pr_scalar.mark_tabu_col(t);
        }
        let mut clk_fast =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut clk_scalar =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fast = pr_fast
            .pick_entering(
                pricing::PickEnv {
                    state: fast_state,
                    structurals: fast_state.partition().vars() - fast_state.partition().rows(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                scope,
                &mut clk_fast,
                |_| false,
            )
            .unwrap();
        // Force scalar fallback on `pr_scalar` via an always-false tabu mark or fixed/mask.
        let scalar = pr_scalar
            .pick_entering(
                pricing::PickEnv {
                    state: guarded_state,
                    structurals: guarded_state.partition().vars()
                        - guarded_state.partition().rows(),
                    dual_tol: 1e-7,
                    polish: ratio::PolishMode::Standard,
                    retry_guard: None,
                },
                partition::scope::ColumnScope::Mask(&[]),
                &mut clk_scalar,
                |_| false,
            )
            .unwrap();
        (fast, scalar)
    };

    for n in [1_usize, 7, 8, 9, 31, 64, 300] {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        b.row(
            fixture::terms(cols.iter().map(|&c| (c, 1))),
            row::Range::AtMost(100),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms(cols.iter().map(|&c| (c, 1))))
            .unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut st_steered = state::State::slack(&model, &scaling);
        for (idx, &c) in cols.iter().enumerate() {
            let v = slot::Var::from(c);
            let d = match idx % 6 {
                0 => -2.5,
                1 => -2.5, // exact tie with earlier index
                2 => 0.0,
                3 => 1.0,
                4 => -1e-9, // below dual_tol
                _ => -1.25,
            };
            st.set_reduced(v, d).unwrap();
            st_steered.set_reduced(v, d).unwrap();
        }
        // Basic row logical has side == 0; give it non-finite reduced cost to confirm `s == 0`
        // skips finiteness checks identically to `score_candidate`.
        let logical = slot::Var::from_slot(u32::try_from(n).unwrap());
        st.set_reduced(logical, f64::NAN).unwrap();
        st_steered.set_reduced(logical, f64::NAN).unwrap();

        let (fast, scalar) = pick_pair(&st, &st_steered, partition::scope::ColumnScope::All, None);
        match (fast, scalar) {
            (pricing::PickOutcome::Found(f), pricing::PickOutcome::Found(s)) => {
                assert_eq!(f.var, s.var, "var mismatch width={n}");
                assert_eq!(f.side, s.side, "side mismatch width={n}");
                assert_eq!(f.sign, s.sign, "sign mismatch width={n}");
                assert_eq!(
                    f.reduced.to_bits(),
                    s.reduced.to_bits(),
                    "reduced bits mismatch width={n}"
                );
            }
            (pricing::PickOutcome::Optimal, pricing::PickOutcome::Optimal) => {}
            other => panic!("outcome mismatch width={n}: {other:?}"),
        }

        // Guard fallback: marking `cols.first()` tabu disables `fast_contiguous` and picks next best.
        if let Some(&first_col) = cols.first()
            && n >= 2
        {
            let v0 = slot::Var::from(first_col);
            let (guarded, _) = pick_pair(&st, &st, partition::scope::ColumnScope::All, Some(v0));
            if let pricing::PickOutcome::Found(g) = guarded {
                assert_ne!(g.var, v0, "tabu guard skipped width={n}");
            }
        }
    }

    // Doubly-steered free variable guard (`Domain::has_free_steered`) falls back to scalar path.
    let mut bf = builder::Builder::new();
    let xf = bf
        .steered(
            column::Bounds::steered(domain::Endpoint::Free, domain::Endpoint::Free).unwrap(),
            column::Steering::BOTH,
        )
        .unwrap();
    let xb = bf.column(fixture::bounds(0, 10)).unwrap();
    bf.row(fixture::terms([(xf, 1), (xb, 1)]), row::Range::AtMost(10))
        .unwrap();
    let (bf, _) = bf.objective(fixture::terms([(xf, -1), (xb, -2)])).unwrap();
    let m_free = bf.build();
    let sc_free = scale::Scaling::new(&m_free);
    let mut st_free = state::State::slack(&m_free, &sc_free);
    assert!(st_free.domain().has_free_steered());
    st_free.set_reduced(slot::Var::from(xf), -5.0).unwrap();
    st_free.set_reduced(slot::Var::from(xb), -2.0).unwrap();
    let mut pr_free =
        pricing::Pricing::new(st_free.partition().vars(), policy::PrimalPricing::Devex);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let picked = pr_free
        .pick_entering(
            pricing::PickEnv {
                state: &st_free,
                structurals: sc_free.structurals(),
                dual_tol: 1e-7,
                polish: ratio::PolishMode::Standard,
                retry_guard: None,
            },
            partition::scope::ColumnScope::All,
            &mut clk,
            |_| false,
        )
        .unwrap();
    assert!(matches!(picked, pricing::PickOutcome::Found(_)));
}

impl primal::Primal {
    pub(crate) fn edge_weights(&self) -> &[f64] {
        self.core.pricing.weights_ref().values()
    }

    pub(crate) fn preserves_weights_next_begin(&self) -> bool {
        matches!(
            self.run.startup_populate,
            super::StartupPopulate::PreserveWeights(_)
        )
    }
}
