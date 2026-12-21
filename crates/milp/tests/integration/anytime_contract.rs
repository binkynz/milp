//! Anytime contract tests verifying that tight deterministic budgets, wall-clock limits, and
//! cooperative cancellations NEVER return [`milp::outcome::Outcome::Feasible`] without a
//! verified primal solution or report [`milp::outcome::Outcome::Optimal`] with unsettled levels.

use std::num::{NonZeroU32, NonZeroU64};

use milp::{check, exact, exec, model, options, outcome};

use crate::support;

fn build_hard_knapsack_pair(n: usize) -> model::BuiltModel {
    let mut m = model::Model::new();
    let xs: Vec<model::Var> = (0..n).map(|_| m.bin_var().unwrap()).collect();

    let w_expr: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(17 + ((i * 11) % 29)).unwrap()))
        .collect();
    m.constrain(w_expr.between(140, 210)).unwrap();

    let c1: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(23 + ((i * 7) % 19)).unwrap()))
        .collect();
    let c2: model::LinearExpr = xs
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i64::try_from(5 + ((i * 13) % 17)).unwrap()))
        .collect();
    m.minimize(c1).unwrap();
    m.add_level(model::Sense::Maximize, c2, model::HoldRule::Exact)
        .unwrap();
    m.build().unwrap()
}

fn verify_anytime_invariants(label: &str, built: &model::BuiltModel, out: &outcome::Outcome) {
    support::assert_outcome_valid(label, built, out);
    match out {
        outcome::Outcome::Optimal(opt) => {
            assert!(check::check_model(built, opt.solution()).is_ok());
            assert!(
                opt.levels()
                    .iter()
                    .all(|l| l.status == outcome::LevelStatus::Optimal)
            );
        }
        outcome::Outcome::Feasible(feas) => {
            // Strictly verify Feasible ALWAYS carries a valid solution checked against BuiltModel.
            check::check_model(built, feas.solution())
                .unwrap_or_else(|e| panic!("{label}: Feasible solution failed check_model: {e}"));
            let sol_vals = feas.solution().values();
            assert_eq!(sol_vals.len(), built.num_vars());
            assert!(!matches!(
                feas.reason(),
                outcome::StopReason::InfeasibleOrUnbounded
            ));
        }
        outcome::Outcome::Unknown(unk) => {
            assert!(out.solution().is_none());
            assert!(!unk.levels().is_empty() || unk.reason() == outcome::StopReason::Cancelled);
        }
        outcome::Outcome::Infeasible(_) | outcome::Outcome::Unbounded(_) => {}
        _ => panic!("{label}: unexpected Outcome variant"),
    }
}

#[test]
fn pre_cancelled_and_mid_solve_cancelled_tokens_honor_anytime_contract() {
    let built = build_hard_knapsack_pair(24);

    // 1. Pre-cancelled token via Options::with_cancel and via solve_with(Some(&token))
    for via_param in [false, true] {
        let tok = exec::CancelToken::new();
        tok.cancel();
        let (opts, param) = if via_param {
            (options::Options::new(), Some(&tok))
        } else {
            (options::Options::new().with_cancel(tok.clone()), None)
        };
        let out = built.solve_with(&opts, &[], param, None).unwrap();
        verify_anytime_invariants("pre_cancel_no_ws", &built, &out);
        let outcome::Outcome::Unknown(ref unk) = out else {
            panic!("pre-cancelled without warm start must be Unknown, got {out:?}");
        };
        assert_eq!(unk.reason(), outcome::StopReason::Cancelled);
    }

    // 2. Pre-cancelled token WITH feasible warm start: accepts verified warm start or stops Unknown
    let feasible_pt = vec![exact::Rational::ONE; 24];
    let ws = outcome::WarmStart::from_vec(feasible_pt);
    let tok_ws = exec::CancelToken::new();
    tok_ws.cancel();
    let out_ws = built
        .solve_with(&options::Options::new(), &[ws], Some(&tok_ws), None)
        .unwrap();
    verify_anytime_invariants("pre_cancel_with_ws", &built, &out_ws);

    // 3. Deterministic mid-solve cancel fired from ProgressEvent observer on shared ThreadPool
    let w2 = exec::WorkerCount::new(2).unwrap();
    let pool = exec::ThreadPool::new(w2).unwrap();
    let tok_cb = exec::CancelToken::new();
    let tok_clone = tok_cb.clone();
    let mut cancelled_on_event = false;
    let mut observer = outcome::FnObserver::new(|event: &outcome::ProgressEvent| {
        if !cancelled_on_event
            && matches!(
                event,
                outcome::ProgressEvent::StageEntered {
                    stage: outcome::DriverStage::EpochTreeSearch | outcome::DriverStage::ParRoot,
                    ..
                } | outcome::ProgressEvent::EpochCommitted { .. }
            )
        {
            cancelled_on_event = true;
            tok_clone.cancel();
        }
    });
    let par_opts = options::Options::new()
        .with_emphasis(options::Emphasis::SearchOnly)
        .with_execution(exec::Execution::Pool { pool, workers: w2 })
        .with_cancel(tok_cb);
    let out_cb = built
        .solve_with(&par_opts, &[], None, Some(&mut observer))
        .unwrap();
    assert!(
        cancelled_on_event,
        "expected progress event to trigger mid-solve cancellation"
    );
    verify_anytime_invariants("mid_solve_cancel", &built, &out_cb);
}

#[test]
fn tight_work_node_solution_and_time_limits_never_emit_unverified_feasible() {
    let built = build_hard_knapsack_pair(22);

    // Single-level projection of same hard model for UnsettledPolicy checks too
    for unsettled in [
        options::UnsettledPolicy::Stop,
        options::UnsettledPolicy::DropHold,
    ] {
        for wu in [1_u64, 5, 25, 100, 500] {
            let opts = options::Options::new()
                .with_emphasis(options::Emphasis::SearchOnly)
                .with_unsettled(unsettled)
                .with_limits(options::Limits::work(options::WorkUnits::new(wu).unwrap()));
            let out = built.solve(&opts).unwrap();
            verify_anytime_invariants(&format!("work_{wu}_{unsettled:?}"), &built, &out);
        }

        for nodes in [1_u64, 2, 5, 15] {
            let opts = options::Options::new()
                .with_emphasis(options::Emphasis::SearchOnly)
                .with_unsettled(unsettled)
                .with_limits(options::Limits::nodes(NonZeroU64::new(nodes).unwrap()));
            let out = built.solve(&opts).unwrap();
            verify_anytime_invariants(&format!("nodes_{nodes}_{unsettled:?}"), &built, &out);
        }

        let sol_opts = options::Options::new()
            .with_unsettled(unsettled)
            .with_limits(options::Limits::solutions(NonZeroU32::new(1).unwrap()));
        let out_sol = built.solve(&sol_opts).unwrap();
        verify_anytime_invariants(&format!("sol1_{unsettled:?}"), &built, &out_sol);

        let tl_opts = options::Options::new()
            .with_unsettled(unsettled)
            .with_limits(options::Limits::time(milp::time_limit!(10 ms)));
        let out_tl = built.solve(&tl_opts).unwrap();
        verify_anytime_invariants(&format!("tl10ms_{unsettled:?}"), &built, &out_tl);
    }
}

#[test]
fn anytime_pure_lp_tight_budget_and_cancel_stay_valid() {
    let mut m = model::Model::new();
    let vars: Vec<model::Var> = (0..16).map(|_| m.real_var(0.0..=10.0).unwrap()).collect();
    for row in 0..8 {
        let lhs: model::LinearExpr = vars
            .iter()
            .enumerate()
            .map(|(j, &v)| (v, i64::try_from(1 + ((row * 3 + j) % 7)).unwrap()))
            .collect();
        m.constrain(lhs.le(45)).unwrap();
    }
    let obj: model::LinearExpr = vars
        .iter()
        .enumerate()
        .map(|(j, &v)| (v, i64::try_from(5 + j).unwrap()))
        .collect();
    m.maximize(obj).unwrap();
    let built = m.build().unwrap();
    assert!(built.is_pure_lp());

    let tok = exec::CancelToken::new();
    tok.cancel();
    let out_can = built
        .solve(&options::Options::new().with_cancel(tok))
        .unwrap();
    verify_anytime_invariants("lp_cancel", &built, &out_can);
    assert!(out_can.is_unknown());

    let out_wu = built
        .solve(&options::Options::new().with_limits(options::Limits::work(milp::work_units!(1))))
        .unwrap();
    verify_anytime_invariants("lp_wu1", &built, &out_wu);
}
