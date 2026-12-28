//! End-to-end integration tests for `milp_search`:
//! pure-LP exact dispatch & ray verification, Pre-LP gate & ring race, parallel root portfolio,
//! auxiliary settlement, wide-gap incumbent conservation, cutting planes & deferred purge,
//! deterministic parallel epoch B&C, strict anytime contracts, lexicographic holds, tie-breaking,
//! scaling continuity, and VIPR proof verification.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::{check, clock, domain, exec, problem};
use milp_exact::number;
use milp_model::policy;
use milp_search as search;
use milp_search::SolveDriver as _;

fn origin(tag: u32) -> problem::constraint::Origin {
    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
}

#[derive(Default)]
struct RecordingObserver {
    events: Vec<search::SearchEvent>,
}

impl search::SearchObserver for RecordingObserver {
    fn on_event(&mut self, event: &search::SearchEvent) {
        self.events.push(event.clone());
    }
}

fn solve_prob(
    prob: &problem::Problem,
    pol: &policy::MipPolicy,
    exec_mode: exec::Execution,
    starts: &[Vec<number::Rational>],
    cancel: Option<&clock::CancelToken>,
) -> (search::SolveOutcome, Vec<search::SearchEvent>) {
    let mut driver = search::KernelSearchDriver::new();
    let mut obs = RecordingObserver::default();
    let req = search::SearchRequest::new(prob, pol, exec_mode)
        .with_cancel(cancel)
        .with_initial_starts(starts);
    let outcome = driver.solve(req, &mut obs).expect("driver.solve ok");

    (outcome, obs.events)
}

#[test]
fn pure_lp_optimal_infeasible_and_unbounded_exact_ray() {
    // 1. Optimal continuous LP: min 3x + 2y s.t. x + y >= 4, x >= 1, y >= 0 => (1, 3), obj = 9.
    let mut b_opt = problem::builder::Builder::new();
    let x = b_opt
        .add_column(
            problem::column::Column::bounded(1, 100, problem::column::Integrality::Continuous)
                .unwrap(),
        )
        .unwrap();
    let y = b_opt
        .add_column(
            problem::column::Column::bounded(0, 100, problem::column::Integrality::Continuous)
                .unwrap(),
        )
        .unwrap();
    b_opt
        .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(4), origin(0))
        .unwrap();
    b_opt
        .add_level(
            problem::objective::Sense::Minimize,
            vec![(x, 3), (y, 2)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
    let p_opt = b_opt.build().unwrap();
    let pol = policy::MipPolicy::default();
    let (out_opt, _) = solve_prob(&p_opt, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out_opt.status, search::SolveStatus::Optimal);
    let inc = out_opt.incumbent.unwrap();
    assert_eq!(inc.point.objective, number::Rational::from(9_i64));
    assert!(check::check_problem(&p_opt, &inc.point.values, check::CheckMode::Integral).is_ok());

    // 2. Primal infeasible continuous LP: x <= 2, x >= 5.
    let mut b_inf = problem::builder::Builder::new();
    let z = b_inf
        .add_column(
            problem::column::Column::bounded(0, 10, problem::column::Integrality::Continuous)
                .unwrap(),
        )
        .unwrap();
    b_inf
        .add_linear_domain(vec![(z, 1)], domain::Range::AtMost(2), origin(0))
        .unwrap();
    b_inf
        .add_linear_domain(vec![(z, 1)], domain::Range::AtLeast(5), origin(1))
        .unwrap();
    b_inf
        .add_level(
            problem::objective::Sense::Minimize,
            vec![(z, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
    let p_inf = b_inf.build().unwrap();
    let (out_inf, _) = solve_prob(&p_inf, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out_inf.status, search::SolveStatus::Infeasible);
    assert!(out_inf.incumbent.is_none());

    // 3. Unbounded continuous LP: min -x s.t. x >= 0 (free upper).
    let mut b_unb = problem::builder::Builder::new();
    let u = b_unb
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
                problem::column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    b_unb
        .add_level(
            problem::objective::Sense::Minimize,
            vec![(u, -1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
    let p_unb = b_unb.build().unwrap();
    let (out_unb, _) = solve_prob(&p_unb, &pol, exec::Execution::Inline, &[], None);
    assert!(matches!(
        out_unb.status,
        search::SolveStatus::Unbounded | search::SolveStatus::InfeasibleOrUnbounded
    ));
    let ray = out_unb
        .witnesses
        .infeasibility_ray
        .expect("exact ray witness");
    assert!(
        ray.check(&p_unb, problem::objective::LevelId::new(0), &[], &[])
            .is_ok()
    );
}

#[test]
fn before_lp_gate_skips_when_incumbent_carried_and_finds_when_absent() {
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..6).map(|_| b.add_binary().unwrap()).collect();
    b.add_linear_domain(
        xs.iter().map(|&c| (c, 1)).collect(),
        domain::Range::AtLeast(2),
        origin(0),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();
    let pol = policy::MipPolicy::default();

    let (_, events_no_start) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert!(events_no_start.iter().any(|e| matches!(
        e,
        search::SearchEvent::StageEntered {
            stage: search::DriverStage::BeforeLpGate,
            ..
        }
    )));

    let warm = vec![vec![
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::one(),
    ]];
    let (out_warm, events_warm) = solve_prob(&prob, &pol, exec::Execution::Inline, &warm, None);
    assert_eq!(out_warm.status, search::SolveStatus::Optimal);
    assert_eq!(
        out_warm.incumbent.unwrap().point.objective,
        number::Rational::from(3_i64)
    );
    assert!(!events_warm.iter().any(|e| matches!(
        e,
        search::SearchEvent::StageEntered {
            stage: search::DriverStage::BeforeLpGate,
            ..
        }
    )));
}

#[test]
fn knapsack_cuts_and_branch_determinism_inline_vs_parallel() {
    // 10-binary knapsack problem inducing fractional LP relaxation and branching/cuts.
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..10).map(|_| b.add_binary().unwrap()).collect();
    let weights = [11_i64, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let values = [18_i64, 21, 27, 30, 36, 44, 47, 55, 60, 62];
    b.add_linear_domain(
        vars.iter().zip(weights).map(|(&v, w)| (v, w)).collect(),
        domain::Range::AtLeast(100),
        origin(0),
    )
    .unwrap();
    // Conflict pair + cardinality constraint for richer propagation & cuts.
    b.add_cardinality(
        vars.iter().take(5).copied(),
        problem::constraint::CardinalitySense::AtMost,
        2,
        origin(1),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter()
            .zip(values)
            .map(|(&v, c)| (v, c))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::MipPolicy::default();
    pol.search.epoch.polish = policy::PolishPolicy::On {
        budget: policy::PolishPolicy::DEFAULT_BUDGET,
    };

    let (out_inline, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out_inline.status, search::SolveStatus::Optimal);
    let inc_inline = out_inline.incumbent.unwrap();
    assert!(
        check::check_problem(&prob, &inc_inline.point.values, check::CheckMode::Integral).is_ok()
    );

    let (out_ded, _) = solve_prob(
        &prob,
        &pol,
        exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap()),
        &[],
        None,
    );
    assert_eq!(out_ded.status, search::SolveStatus::Optimal);
    let inc_ded = out_ded.incumbent.unwrap();
    assert_eq!(inc_inline.point.objective, inc_ded.point.objective);

    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(4).unwrap(),
    ))
    .expect("pool");
    let (out_pool, _) = solve_prob(
        &prob,
        &pol,
        exec::Execution::Pool {
            pool,
            workers: exec::WorkerCount::new(4).unwrap(),
        },
        &[],
        None,
    );
    assert_eq!(out_pool.status, search::SolveStatus::Optimal);
    assert_eq!(
        out_pool.incumbent.unwrap().point.objective,
        inc_inline.point.objective
    );
}

#[test]
fn strict_anytime_contract_and_wide_gap_incumbent_preservation() {
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..12).map(|_| b.add_binary().unwrap()).collect();
    b.add_linear_domain(
        xs.iter().map(|&c| (c, 2)).collect(),
        domain::Range::Between(domain::Between::new(7, 24).unwrap()),
        origin(0),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    // 1. Pre-cancelled token without warm start MUST return UnsettledStopped (NEVER FeasibleStopped).
    let cancel = clock::CancelToken::new();
    cancel.cancel();
    let mut pol = policy::MipPolicy::default();
    pol.heur.enabled = policy::Switch::Off;
    let (out_cancel, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], Some(&cancel));
    assert_eq!(
        out_cancel.status,
        search::SolveStatus::UnsettledStopped {
            reason: clock::StopReason::Cancelled
        }
    );
    assert!(out_cancel.incumbent.is_none());

    // 2. Wide-gap warm start under tight node_limit=1 MUST retain carried incumbent cleanly!
    let mut pol_tight = policy::MipPolicy::default();
    pol_tight.search.budgets.node_limit = Some(policy::PositiveU64::const_new(1));
    pol_tight.heur.enabled = policy::Switch::Off;
    pol_tight.cuts.enabled = policy::Switch::Off;
    // Huge suboptimal wide-gap valid start (x_4..x_11 = 1):
    let wide_start = vec![vec![
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
    ]];
    let (out_wide, _) = solve_prob(
        &prob,
        &pol_tight,
        exec::Execution::Inline,
        &wide_start,
        None,
    );
    assert!(matches!(
        out_wide.status,
        search::SolveStatus::FeasibleStopped { .. } | search::SolveStatus::Optimal
    ));
    let wide_inc = out_wide
        .incumbent
        .expect("carried wide-gap incumbent must never be cleared");
    assert!(
        check::check_problem(&prob, &wide_inc.point.values, check::CheckMode::Integral).is_ok()
    );
}

#[test]
fn lexicographic_holds_and_optimal_face_tie_passes() {
    // Level 0: min x0 + x1 >= 1 (multiple optima: (1,0), (0,1)).
    // Level 1: min x2 (independent, shifted).
    // Tie coordinate 0: prefer larger x1 (positive weight in TieOrder maximize convention), picking (0, 1)!
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), origin(0))
        .unwrap();
    b.add_linear_domain(vec![(x2, 1)], domain::Range::AtLeast(1), origin(1))
        .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 10), (x1, 10)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x2, 5)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    // Larger weighted sum on tie coordinate 0 wins on equal objectives -> selects x0=0, x1=1!
    b.tie(problem::metadata::TieEntry::new(
        problem::metadata::TieCoordinate::new(0),
        x1,
        1,
    ))
    .unwrap();
    let prob = b.build().unwrap();
    let mut pol = policy::MipPolicy::default();
    pol.search.lex_hold.quiet_sublevel_logs = policy::Switch::Off;
    let (out, events) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out.status, search::SolveStatus::Optimal);
    assert_eq!(out.levels.len(), 2);
    assert!(matches!(
        out.levels.first().unwrap().hold_state,
        search::HoldState::Enforced { .. }
    ));
    let inc = out.incumbent.unwrap();
    assert_eq!(
        inc.rank_objectives.first(),
        Some(&number::Rational::from(1_i64))
    );
    assert_eq!(
        inc.rank_objectives.get(1),
        Some(&number::Rational::from(1_i64))
    );
    let orig_vals =
        check::check_problem_original(&prob, &inc.point.values, check::CheckMode::Integral)
            .expect("original-space optimal point");
    assert_eq!(orig_vals.first(), Some(&number::Rational::from(10_i64)));
    assert_eq!(orig_vals.get(1), Some(&number::Rational::from(5_i64)));
    assert_eq!(inc.point.values.first(), Some(&number::Rational::zero()));
    assert_eq!(inc.point.values.get(1), Some(&number::Rational::one()));
    assert_eq!(inc.point.values.get(2), Some(&number::Rational::one()));
    assert!(events.iter().any(|e| matches!(
        e,
        search::SearchEvent::StageEntered {
            stage: search::DriverStage::LexHoldTransition,
            ..
        }
    )));
}

#[test]
fn scaling_continuity_across_dimensions_with_indicators_and_no_cliffs() {
    for n in [4_usize, 14, 28] {
        let mut b = problem::builder::Builder::new();
        let mut sws = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            sws.push(b.add_binary().unwrap());
            ys.push(b.add_integer(0, 10).unwrap());
        }
        for (i, (&sw_col, &y_col)) in sws.iter().zip(&ys).enumerate() {
            b.add_indicator_domain(
                sw_col,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(y_col, 1)],
                domain::Range::AtLeast(2),
                origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
        }
        b.add_cardinality(
            sws.clone(),
            problem::constraint::CardinalitySense::AtLeast,
            u32::try_from(n / 2).unwrap(),
            origin(1000),
        )
        .unwrap();
        let mut obj: Vec<_> = sws.iter().map(|&c| (c, 5_i64)).collect();
        obj.extend(ys.iter().map(|&y| (y, 1_i64)));
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();

        let prob = b.build().unwrap();
        let mut pol = policy::MipPolicy::default();
        pol.search.par_root.aux_lp_enabled = policy::Switch::On;
        pol.search.par_root.nonbin_cut_guard = policy::Switch::On;
        pol.search.cut_loop.defer_purge_to_next_round = policy::Switch::On;
        pol.search.epoch.restart.presolve_escalation = policy::Switch::On;

        let (out, _) = solve_prob(
            &prob,
            &pol,
            exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
            &[],
            None,
        );
        assert_eq!(out.status, search::SolveStatus::Optimal, "failed at n={n}");
        let expected_obj = number::Rational::from(i64::try_from((n / 2) * 7).unwrap());
        assert_eq!(out.incumbent.unwrap().point.objective, expected_obj);
    }
}

#[cfg(feature = "vipr")]
#[test]
fn vipr_mode_emits_independently_verified_proof_for_integer_mip() {
    use milp_format::vipr as format_vipr;

    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x0, 2), (x1, 2)], domain::Range::AtLeast(3), origin(0))
        .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 5), (x1, 7)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::MipPolicy::default();
    pol.cert.mode = policy::CertifiedMode::Vipr;
    pol.kernel.conflict_clauses = policy::Switch::Off;
    pol.cuts.enabled = policy::Switch::Off;
    pol.heur.enabled = policy::Switch::Off;
    pol.symmetry.enabled = policy::Switch::Off;

    let (out, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out.status, search::SolveStatus::Optimal);
    assert_eq!(
        out.incumbent.as_ref().unwrap().point.objective,
        number::Rational::from(12_i64)
    );
    assert_eq!(out.witnesses.vipr_status, search::ViprStatus::Certified);
    let emitted = out.witnesses.vipr_proof.expect("emitted vipr proof");
    assert!(emitted.proven);
    let text = String::from_utf8(emitted.bytes).expect("utf8 vipr");
    assert_eq!(
        format_vipr::checker::Checker::new(&text).check(),
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected search proof:\n{text}"
    );

    // Parallel worker stitching under CertifiedMode::Vipr must also emit a valid proof.
    let (out_par, _) = solve_prob(
        &prob,
        &pol,
        exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
        &[],
        None,
    );
    assert_eq!(out_par.status, search::SolveStatus::Optimal);
    assert_eq!(out_par.witnesses.vipr_status, search::ViprStatus::Certified);
    let emitted_par = out_par.witnesses.vipr_proof.expect("emitted parallel vipr");
    let text_par = String::from_utf8(emitted_par.bytes).expect("utf8 par vipr");
    assert_eq!(
        format_vipr::checker::Checker::new(&text_par).check(),
        format_vipr::checker::Verdict::Accepted,
        "VIPR checker rejected parallel search proof:\n{text_par}"
    );
}

#[test]
fn relative_hold_unsettled_drop_and_immediate_cut_purge_work_cleanly() {
    // 1) HoldRule::Relative allows trading off level-0 objective within 100% relative tolerance
    // while defer_purge_to_next_round = Off exercises immediate cut-pool purging.
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), origin(0))
        .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 6), (x1, 10)],
        0_i64,
        problem::objective::HoldRule::relative(1, 1).unwrap(),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 10), (x1, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::MipPolicy::default();
    pol.search.cut_loop.defer_purge_to_next_round = policy::Switch::Off;

    let (out, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let inc = out.incumbent.unwrap();
    assert_eq!(inc.point.values.first(), Some(&number::Rational::zero()));
    assert_eq!(inc.point.values.get(1), Some(&number::Rational::one()));

    // 2) UnsettledExactMode::DropHold advances past an unsettled exact level with DroppedUnsettled.
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_binary().unwrap();
    let y1 = b2.add_binary().unwrap();
    let y2 = b2.add_binary().unwrap();
    b2.add_linear_domain(
        vec![(y0, 2), (y1, 2), (y2, 2)],
        domain::Range::AtLeast(3),
        origin(0),
    )
    .unwrap();
    b2.add_level(
        problem::objective::Sense::Minimize,
        vec![(y0, 5), (y1, 7), (y2, 9)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    b2.add_level(
        problem::objective::Sense::Minimize,
        vec![(y0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob2 = b2.build().unwrap();

    let mut pol2 = policy::MipPolicy::default();
    pol2.cuts.enabled = policy::Switch::Off;
    pol2.heur.enabled = policy::Switch::Off;
    pol2.search.before_lp_gate.enabled = policy::Switch::Off;
    pol2.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
    pol2.search.budgets.level_work_limit = Some(policy::DetBudget::from_sub_ticks(1));

    let (out2, _) = solve_prob(&prob2, &pol2, exec::Execution::Inline, &[], None);
    assert!(matches!(
        out2.levels.first().map(|l| &l.hold_state),
        Some(search::HoldState::DroppedUnsettled { .. })
    ));
    assert!(
        !matches!(out2.status, search::SolveStatus::Optimal),
        "dropping unsettled exact level must never report global Optimal: {:?}",
        out2.status
    );
}

#[test]
fn finite_det_clock_budget_terminates_cleanly_across_levels_and_symmetry_triggers() {
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..18).map(|_| b.add_binary().unwrap()).collect();
    b.add_linear_domain(
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(3 + (i % 7)).unwrap()))
            .collect(),
        domain::Range::AtLeast(29),
        origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(1 + ((i * 3) % 5)).unwrap()))
            .collect(),
        domain::Range::AtMost(35),
        origin(1),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(10 + ((i * 5) % 13)).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(2 + (i % 4)).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    for trigger in [
        policy::SymmetryTrigger::FirstBranch,
        policy::SymmetryTrigger::Periodic,
    ] {
        let mut pol = policy::MipPolicy::default();
        pol.symmetry.trigger = trigger;
        pol.symmetry.detection_nodes = policy::PositiveCount::const_new(1);
        let limit_sub = 8_000_000_u64;
        pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit_sub));

        let (out, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
        assert!(
            matches!(
                out.status,
                search::SolveStatus::UnsettledStopped {
                    reason: clock::StopReason::WorkLimit
                } | search::SolveStatus::FeasibleStopped {
                    reason: clock::StopReason::WorkLimit
                } | search::SolveStatus::Optimal
            ),
            "unexpected status {:?} for {trigger:?}",
            out.status
        );
        let total_work: u64 = out.levels.iter().map(|l| l.work_spent_sub_ticks).sum();
        // Bounded finite overshoot only; never hangs or wraps.
        assert!(
            total_work <= limit_sub * 4,
            "work {total_work} vastly exceeded cap {limit_sub} for {trigger:?}",
        );
    }
}

#[test]
fn node_local_mir_and_shift_cuts_never_overprune_free_upper_integer_siblings() {
    // General integer variables with Free upper bounds forcing branching + Shift::Upper node MIR cuts.
    let mut b = problem::builder::Builder::new();
    let nonneg_int = || {
        problem::column::Column::sided(
            problem::column::Side::Finite(0),
            problem::column::Side::Free,
            problem::column::Integrality::Integer,
        )
        .unwrap()
    };
    let [x0, x1, x2, x3, x4, x5] = std::array::from_fn(|_| b.add_column(nonneg_int()).unwrap());

    b.add_linear_domain(
        vec![(x0, 2), (x1, 3), (x2, 5), (x3, 2), (x4, 4), (x5, 3)],
        domain::Range::AtLeast(15),
        origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 4), (x1, 2), (x2, 3), (x3, 5), (x4, 1), (x5, 4)],
        domain::Range::AtLeast(14),
        origin(1),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(4),
        origin(2),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x3, 1), (x4, 1), (x5, 1)],
        domain::Range::AtMost(4),
        origin(3),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 7), (x1, 8), (x2, 11), (x3, 6), (x4, 9), (x5, 8)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    // Baseline exact optimum without node cuts:
    let mut pol_ref = policy::MipPolicy::default();
    pol_ref.cuts.enabled = policy::Switch::Off;
    let (ref_out, _) = solve_prob(&prob, &pol_ref, exec::Execution::Inline, &[], None);
    assert_eq!(ref_out.status, search::SolveStatus::Optimal);
    let ref_obj = ref_out.incumbent.unwrap().point.objective;

    // With aggressive root + node cuts across sibling subtrees (`node_rounds = 2`):
    let mut pol_cuts = policy::MipPolicy::default();
    pol_cuts.cuts.node_rounds = policy::BoundCount::const_new(2);
    let (cut_out, _) = solve_prob(&prob, &pol_cuts, exec::Execution::Inline, &[], None);
    assert_eq!(cut_out.status, search::SolveStatus::Optimal);
    let cut_inc = cut_out.incumbent.unwrap();
    assert_eq!(cut_inc.point.objective, ref_obj);
    assert!(check::check_problem(&prob, &cut_inc.point.values, check::CheckMode::Integral).is_ok());
}

#[test]
fn adaptive_tree_cuts_fire_beyond_depth_four_in_end_to_end_search_ladder() {
    use milp_cuts::control::tree_policy;
    use milp_model::kernel::metrics as mip_metrics;

    for blocks in [6_usize, 8, 10] {
        let mut b = problem::builder::Builder::new();
        let mut obj = Vec::with_capacity(blocks * 3 + 24);
        for i in 0..blocks {
            let x0 = b.add_binary().unwrap();
            let x1 = b.add_binary().unwrap();
            let x2 = b.add_binary().unwrap();
            b.add_linear_domain(
                vec![(x0, 2), (x1, 2), (x2, 2)],
                domain::Range::AtLeast(3),
                origin(u32::try_from(i).unwrap()),
            )
            .unwrap();
            obj.push((x0, 3_i64));
            obj.push((x1, 5_i64));
            obj.push((x2, 7_i64));
        }
        // Continuous block solved once at RootLp so warm-started depth 1..=4 NodeLp stays
        // below RootLp / 4, forcing tree cuts to activate only after descending past depth 4.
        let cont: Vec<_> = (0..24)
            .map(|_| {
                b.add_column(
                    problem::column::Column::bounded(
                        0,
                        10,
                        problem::column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        for w in cont.windows(3) {
            let [c0, c1, c2] = *w else { continue };
            b.add_linear_domain(
                vec![(c0, 2), (c1, 3), (c2, 1)],
                domain::Range::AtLeast(6),
                origin(100),
            )
            .unwrap();
        }
        for &c in &cont {
            obj.push((c, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut pol_off = policy::MipPolicy::default();
        pol_off.presolve.enabled = policy::Switch::Off;
        pol_off.heur.enabled = policy::Switch::Off;
        pol_off.cuts.enabled = policy::Switch::Off;
        let (off_out, _) = solve_prob(&prob, &pol_off, exec::Execution::Inline, &[], None);
        assert_eq!(off_out.status, search::SolveStatus::Optimal);
        let expected_obj = off_out.incumbent.unwrap().point.objective;

        // Disable root cuts and presolve/heuristics so tree search descends beyond depth 4
        // and adaptive tree cuts execute under default node_rounds = 1 (no depth cliff).
        let mut pol_tree = policy::MipPolicy::default();
        pol_tree.presolve.enabled = policy::Switch::Off;
        pol_tree.heur.enabled = policy::Switch::Off;
        pol_tree.cuts.root_rounds = policy::BoundCount::const_new(0);
        for exec_mode in [
            exec::Execution::Inline,
            exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap()),
        ] {
            let (out, _) = solve_prob(&prob, &pol_tree, exec_mode.clone(), &[], None);
            assert_eq!(out.status, search::SolveStatus::Optimal);
            let inc = out.incumbent.unwrap();
            assert_eq!(inc.point.objective, expected_obj);
            assert!(
                out.metrics.phase_sub_ticks(mip_metrics::Phase::TreeCuts) > 0
                    && out.metrics.cuts_applied() > 0,
                "blocks={blocks} ({exec_mode:?}): expected active tree cuts & applied inequalities past depth 4"
            );
        }

        // Verify CutStrategy::Aggressive vs Conservative vs custom work_cap_floor end-to-end.
        let mut pol_cons = pol_tree;
        pol_cons.cuts.strategy = policy::CutStrategy::Conservative;
        let mut pol_aggr = pol_tree;
        pol_aggr.cuts.strategy = policy::CutStrategy::Aggressive;
        let mut pol_floor = pol_cons;
        pol_floor.cuts.budget.work_cap_floor = policy::DetBudget::from_ticks(512);

        let tp_cons = tree_policy::TreeCutPolicy::from_policy(pol_cons.cuts);
        let tp_aggr = tree_policy::TreeCutPolicy::from_policy(pol_aggr.cuts);
        let tp_floor = tree_policy::TreeCutPolicy::from_policy(pol_floor.cuts);
        assert!(tp_cons.work_share_ppm < tp_aggr.work_share_ppm);
        assert!(tp_floor.work_share_floor_sub_ticks > tp_cons.work_share_floor_sub_ticks);

        for (label, pol_var) in [
            ("conservative", pol_cons),
            ("aggressive", pol_aggr),
            ("custom_floor", pol_floor),
        ] {
            let (out_var, _) = solve_prob(&prob, &pol_var, exec::Execution::Inline, &[], None);
            assert_eq!(out_var.status, search::SolveStatus::Optimal, "{label}");
            assert_eq!(
                out_var.incumbent.unwrap().point.objective,
                expected_obj,
                "{label}"
            );
            assert!(
                out_var
                    .metrics
                    .phase_sub_ticks(mip_metrics::Phase::TreeCuts)
                    > 0,
                "{label}: expected active tree cuts"
            );
        }
    }
}

#[test]
fn pure_lp_preserves_fractional_optimal_primals() {
    let mut b = problem::builder::Builder::new();
    let cont = || {
        problem::column::Column::sided(
            problem::column::Side::Finite(0),
            problem::column::Side::Finite(10),
            problem::column::Integrality::Continuous,
        )
        .unwrap()
    };
    let x = b.add_column(cont()).unwrap();
    let y = b.add_column(cont()).unwrap();
    b.add_linear_domain(vec![(x, 2)], domain::Range::AtMost(3), origin(0))
        .unwrap();
    b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(3), origin(1))
        .unwrap();
    b.add_level(
        problem::objective::Sense::Maximize,
        vec![(x, 3), (y, 2)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let pol = policy::MipPolicy::default();
    let (out, _) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let inc = out.incumbent.unwrap();
    let expected = number::Rational::new(3, 2).unwrap();
    assert_eq!(inc.point.values, vec![expected.clone(), expected]);
    assert!(check::check_problem(&prob, &inc.point.values, check::CheckMode::Integral).is_ok());
}

#[test]
fn strict_prefix_determinism_under_doubled_work_limit() {
    let mut b = problem::builder::Builder::new();
    let xs: Vec<_> = (0..14).map(|_| b.add_binary().unwrap()).collect();
    b.add_linear_domain(
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(3 + (i % 6)).unwrap()))
            .collect(),
        domain::Range::AtLeast(21),
        origin(0),
    )
    .unwrap();
    b.add_linear_domain(
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(2 + ((i * 3) % 5)).unwrap()))
            .collect(),
        domain::Range::AtMost(28),
        origin(1),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        xs.iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(7 + ((i * 5) % 11)).unwrap()))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();

    let pol_base = policy::MipPolicy::default();
    let (ref_out, ref_ev) = solve_prob(&prob, &pol_base, exec::Execution::Inline, &[], None);
    assert_eq!(ref_out.status, search::SolveStatus::Optimal);
    let spent_ref: u64 = ref_out.levels.iter().map(|l| l.work_spent_sub_ticks).sum();

    // Limit strictly above spent_ref (`L` and `2 * L`) must match unlimited prefix & solution bit-for-bit.
    let mut pol_l = pol_base;
    let l_cap = spent_ref.saturating_mul(2).max(16_000_000);
    pol_l.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(l_cap));
    let mut pol_2l = pol_base;
    pol_2l.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(l_cap * 2));

    let (out_l, ev_l) = solve_prob(&prob, &pol_l, exec::Execution::Inline, &[], None);
    let (out_2l, ev_2l) = solve_prob(&prob, &pol_2l, exec::Execution::Inline, &[], None);
    assert_eq!(out_l.status, search::SolveStatus::Optimal);
    assert_eq!(out_2l.status, search::SolveStatus::Optimal);
    assert_eq!(out_l.metrics, ref_out.metrics);
    assert_eq!(out_2l.metrics, ref_out.metrics);
    assert_eq!(ev_l, ref_ev);
    assert_eq!(ev_2l, ref_ev);

    // Below spent_ref: smaller budget `S` and `2*S` must match on earliest common prefix of SearchEvents
    // up to the point where `S` hits WorkLimit!
    let small_cap = (spent_ref / 3).max(2_000_000);
    let mut pol_s = pol_base;
    pol_s.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(small_cap));
    let mut pol_2s = pol_base;
    pol_2s.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(small_cap * 2));
    let (out_s, ev_s) = solve_prob(&prob, &pol_s, exec::Execution::Inline, &[], None);
    let (out_2s, ev_2s) = solve_prob(&prob, &pol_2s, exec::Execution::Inline, &[], None);
    if !out_s.is_optimal() {
        let common_prefix = ev_s.len().saturating_sub(1);
        assert_eq!(
            ev_s.get(..common_prefix),
            ev_2s.get(..common_prefix),
            "SearchEvent stream under L={small_cap} diverged from 2*L before stopping!"
        );
        assert!(out_s.incumbent.as_ref().is_none_or(|i| {
            check::check_problem(&prob, &i.point.values, check::CheckMode::Integral).is_ok()
        }));
        assert!(out_2s.incumbent.as_ref().is_none_or(|i| {
            check::check_problem(&prob, &i.point.values, check::CheckMode::Integral).is_ok()
        }));
    }
}

/// Two independent covering blocks of 40 bounded integers under one objective.
fn two_block_covering_problem() -> problem::Problem {
    let mut b = problem::builder::Builder::new();
    let mut block_a = Vec::new();
    let mut block_b = Vec::new();
    for _ in 0..40 {
        block_a.push(b.add_integer(0, 7).unwrap());
    }
    for _ in 0..40 {
        block_b.push(b.add_integer(0, 7).unwrap());
    }
    for (block, tag_base) in [(&block_a, 0_u32), (&block_b, 20_u32)] {
        for r in 0..16_u32 {
            let terms: Vec<_> = block
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    (
                        c,
                        i64::try_from(3 + ((i * 7 + r as usize * 5) % 13)).unwrap(),
                    )
                })
                .collect();
            let rhs = 160 + i64::from(r % 5) * 7;
            b.add_linear_domain(terms, domain::Range::AtLeast(rhs), origin(tag_base + r))
                .unwrap();
        }
        let upper_terms: Vec<_> = block
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(2 + ((i * 5) % 9)).unwrap()))
            .collect();
        b.add_linear_domain(
            upper_terms,
            domain::Range::AtMost(320),
            origin(tag_base + 19),
        )
        .unwrap();
    }
    let obj_terms: Vec<_> = block_a
        .iter()
        .chain(block_b.iter())
        .enumerate()
        .map(|(i, &c)| (c, i64::try_from(11 + ((i * 7) % 19)).unwrap()))
        .collect();
    b.add_level(
        problem::objective::Sense::Minimize,
        obj_terms,
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    b.build().unwrap()
}

/// A run that stops inside the root restart at tree entry must not announce the tree stage that
/// a longer run reaches only after another root stage.
#[test]
fn stopped_runs_announce_only_stages_that_longer_runs_enter() {
    let prob = two_block_covering_problem();
    let workers = exec::WorkerCount::new(4).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).expect("pool");
    let par = exec::Execution::Pool { pool, workers };
    let mut pol = policy::MipPolicy::default();
    pol.search.before_lp_gate.enabled = policy::Switch::On;
    pol.execution.workers = policy::WorkerCount::const_clamped(4);
    pol.search.par_root.enabled = policy::Switch::On;
    pol.search.par_root.initial_lp_before_spawn = policy::Switch::Off;

    let stages = |pol: &policy::MipPolicy| -> Vec<search::DriverStage> {
        let (_, events) = solve_prob(&prob, pol, par.clone(), &[], None);
        events
            .iter()
            .filter_map(|ev| match ev {
                search::SearchEvent::StageEntered { stage, .. } => Some(*stage),
                _ => None,
            })
            .collect()
    };
    let full = stages(&pol);
    for limit in (4_000_000_u64..=14_000_000).step_by(100_000) {
        pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit));
        let stopped = stages(&pol);
        assert!(
            full.starts_with(&stopped),
            "limit={limit}: {stopped:?} is no prefix of {full:?}"
        );
    }
}

#[test]
fn strict_prefix_determinism_multiblock_and_parallel_root_budgets() {
    let prob = two_block_covering_problem();

    // Sequential multi-block: test small budgets spanning BeforeLpGate, RootCuts, Stage 4, and
    // block quantum boundaries (including > 64 ticks = 67_108_864 sub-ticks).
    let mut base_pol = policy::MipPolicy::default();
    base_pol.search.before_lp_gate.enabled = policy::Switch::On;

    for small_cap in [2_000_000_u64, 15_000_000_u64, 70_000_000_u64] {
        let mut pol_l = base_pol;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(small_cap));
        let mut pol_2l = base_pol;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(small_cap * 2));

        let (out_l, ev_l) = solve_prob(&prob, &pol_l, exec::Execution::Inline, &[], None);
        let (out_2l, ev_2l) = solve_prob(&prob, &pol_2l, exec::Execution::Inline, &[], None);
        assert!(
            matches!(
                out_l.status,
                search::SolveStatus::FeasibleStopped {
                    reason: clock::StopReason::WorkLimit
                } | search::SolveStatus::UnsettledStopped {
                    reason: clock::StopReason::WorkLimit
                }
            ),
            "expected WorkLimit stop at L={small_cap}, got {:?}",
            out_l.status
        );
        // Events strictly before `small_cap` must match bit-for-bit; any epoch commit whose
        // final tick crossed `small_cap` reflects the stopped frame length under `L` vs `2*L`.
        let common_prefix = ev_l
            .iter()
            .position(|ev| match ev {
                search::SearchEvent::LexLevelSettled { .. } => true,
                search::SearchEvent::EpochCommitted {
                    cumulative_sub_ticks,
                    ..
                }
                | search::SearchEvent::IncumbentAccepted {
                    cumulative_sub_ticks,
                    ..
                }
                | search::SearchEvent::DualBoundImproved {
                    cumulative_sub_ticks,
                    ..
                } => *cumulative_sub_ticks >= small_cap,
                search::SearchEvent::StageEntered { .. } | _ => false,
            })
            .unwrap_or_else(|| ev_l.len().saturating_sub(1));
        assert!(
            common_prefix > 0,
            "expected pre-limit events for L={small_cap}"
        );
        assert_eq!(
            ev_l.get(..common_prefix),
            ev_2l.get(..common_prefix),
            "multi-block prefix diverged between L={small_cap} and 2*L"
        );
        assert!(out_2l.incumbent.as_ref().is_none_or(|i| {
            check::check_problem(&prob, &i.point.values, check::CheckMode::Integral).is_ok()
        }));
    }

    // Parallel ParRoot prefix check (`Workers(2)`): L vs 2*L must preserve exact prefix.
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(2).unwrap(),
    ))
    .expect("pool");
    let par_exec = exec::Execution::Pool {
        pool,
        workers: exec::WorkerCount::new(2).unwrap(),
    };
    let mut par_base = base_pol;
    par_base.execution.workers = policy::WorkerCount::const_clamped(2);
    par_base.search.par_root.enabled = policy::Switch::On;

    let mut pol_p1 = par_base;
    pol_p1.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(4_000_000));
    let mut pol_p2 = par_base;
    pol_p2.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(8_000_000));
    let (out_p1, ev_p1) = solve_prob(&prob, &pol_p1, par_exec.clone(), &[], None);
    let (out_p2, ev_p2) = solve_prob(&prob, &pol_p2, par_exec, &[], None);
    assert!(!out_p1.is_optimal(), "parallel L should hit WorkLimit");
    let p_prefix = ev_p1.len().saturating_sub(1);
    assert_eq!(
        ev_p1.get(..p_prefix),
        ev_p2.get(..p_prefix),
        "parallel root prefix diverged between L and 2*L"
    );
    let _ = (out_p1, out_p2);

    // Full 4-worker parallel ParRoot + PolishMode::Auto check across L, 2*L, and Unlimited:
    // stopping via per-worker stop frames must never trigger post-stop Polish, emit bounds or
    // incumbents past WorkLimit, or adopt an unannounced incumbent.
    let pool4 = exec::ThreadPool::new(exec::ThreadPoolConfig::new(
        exec::WorkerCount::new(4).unwrap(),
    ))
    .expect("pool4");
    let par4_exec = exec::Execution::Pool {
        pool: pool4,
        workers: exec::WorkerCount::new(4).unwrap(),
    };
    let mut par4_base = base_pol;
    par4_base.execution.workers = policy::WorkerCount::const_clamped(4);
    par4_base.search.par_root.enabled = policy::Switch::On;
    par4_base.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
    let mut triggers = policy::PolishTriggers::default();
    triggers.after_work = Some(policy::DetBudget::from_ticks(1));
    par4_base.search.epoch.polish = policy::PolishPolicy::Auto {
        triggers,
        budget: policy::PolishPolicy::DEFAULT_BUDGET,
    };

    for work_limit_ticks in [8_u64, 16, 32] {
        let mut pol_l = par4_base;
        pol_l.execution.work_limit = Some(policy::DetBudget::from_ticks(work_limit_ticks));
        let mut pol_2l = par4_base;
        pol_2l.execution.work_limit = Some(policy::DetBudget::from_ticks(work_limit_ticks * 2));
        let pol_u = par4_base;

        let (out_l, ev_l) = solve_prob(&prob, &pol_l, par4_exec.clone(), &[], None);
        let (out_2l, ev_2l) = solve_prob(&prob, &pol_2l, par4_exec.clone(), &[], None);
        let (_out_u, ev_u) = solve_prob(&prob, &pol_u, par4_exec.clone(), &[], None);

        assert!(
            !ev_l.iter().any(|ev| matches!(
                ev,
                search::SearchEvent::StageEntered {
                    stage: search::DriverStage::Polish,
                    ..
                }
            )),
            "stopped 4-worker solve must not enter Polish under WorkLimit (ticks={work_limit_ticks})"
        );

        let last_inc_event_obj = ev_l.iter().rev().find_map(|ev| match ev {
            search::SearchEvent::IncumbentAccepted { objective, .. } => Some(objective.clone()),
            _ => None,
        });
        assert_eq!(
            last_inc_event_obj,
            out_l.incumbent.as_ref().map(|i| i.point.objective.clone()),
            "adopted incumbent must match last IncumbentAccepted event (ticks={work_limit_ticks})"
        );
        let last_inc_2l = ev_2l.iter().rev().find_map(|ev| match ev {
            search::SearchEvent::IncumbentAccepted { objective, .. } => Some(objective.clone()),
            _ => None,
        });
        assert_eq!(
            last_inc_2l,
            out_2l.incumbent.as_ref().map(|i| i.point.objective.clone()),
            "adopted 2*L incumbent must match last IncumbentAccepted event"
        );

        let pre_limit_prefix =
            |evs: &[search::SearchEvent], limit_sub: u64| -> Vec<search::SearchEvent> {
                let cut = evs
                    .iter()
                    .position(|ev| match ev {
                        search::SearchEvent::LexLevelSettled { .. } => true,
                        search::SearchEvent::EpochCommitted {
                            cumulative_sub_ticks,
                            ..
                        }
                        | search::SearchEvent::IncumbentAccepted {
                            cumulative_sub_ticks,
                            ..
                        }
                        | search::SearchEvent::DualBoundImproved {
                            cumulative_sub_ticks,
                            ..
                        } => *cumulative_sub_ticks >= limit_sub,
                        _ => false,
                    })
                    .unwrap_or(evs.len());
                evs.get(..cut).unwrap_or(evs).to_vec()
            };
        let lim_l_sub = policy::DetBudget::from_ticks(work_limit_ticks).sub_ticks();
        let lim_2l_sub = policy::DetBudget::from_ticks(work_limit_ticks * 2).sub_ticks();
        let strip_settled = |evs: &[search::SearchEvent]| -> Vec<search::SearchEvent> {
            evs.iter()
                .filter(|ev| !matches!(ev, search::SearchEvent::LexLevelSettled { .. }))
                .cloned()
                .collect()
        };
        let p_l = pre_limit_prefix(&strip_settled(&ev_l), lim_l_sub);
        let p_2l_at_l = pre_limit_prefix(&strip_settled(&ev_2l), lim_2l_sub);
        let p_u = strip_settled(&ev_u);
        assert!(
            !p_l.is_empty(),
            "expected pre-limit events for ticks={work_limit_ticks}"
        );
        assert!(
            p_2l_at_l.starts_with(&p_l),
            "4-worker L events diverged from 2*L (ticks={work_limit_ticks}):\nL={p_l:?}\n2L={p_2l_at_l:?}"
        );
        assert!(
            p_u.starts_with(&p_2l_at_l),
            "4-worker 2*L events diverged from Unlimited (ticks={work_limit_ticks}):\n2L={p_2l_at_l:?}\nU={p_u:?}"
        );
        // Additionally, no IncumbentAccepted or DualBoundImproved event may ever appear >= limit.
        assert!(
            !ev_l.iter().any(|ev| match ev {
                search::SearchEvent::IncumbentAccepted {
                    cumulative_sub_ticks,
                    ..
                }
                | search::SearchEvent::DualBoundImproved {
                    cumulative_sub_ticks,
                    ..
                } => *cumulative_sub_ticks >= lim_l_sub,
                _ => false,
            }),
            "no bound or incumbent event may fire at or past WorkLimit (ticks={work_limit_ticks})"
        );
    }
}

/// Tight knapsack inequalities over 30 binaries: a deep tree whose parallel epochs are long next
/// to the limits below.
fn deep_tree_problem() -> problem::Problem {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..30).map(|_| b.add_binary().unwrap()).collect();
    for row in 0..4_i64 {
        let terms: Vec<_> = (0_i64..)
            .zip(&vars)
            .map(|(j, &v)| (v, 20 + (j * j * (7 + 2 * row) + 31 * j + 17 * row) % 80))
            .collect();
        let total: i64 = terms.iter().map(|t| t.1).sum();
        b.add_linear_domain(
            terms.clone(),
            domain::Range::AtLeast(total / 2),
            origin(u32::try_from(row).unwrap()),
        )
        .unwrap();
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        (0_i64..)
            .zip(&vars)
            .map(|(j, &v)| (v, 50 + (j * 37 + j * j * 11) % 61))
            .collect::<Vec<_>>(),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    b.build().unwrap()
}

/// Four workers share the work left in the last epoch: together they stop at the limit, not each
/// of them, and doubling the limit keeps every incumbent and its stamp.
#[test]
fn parallel_tree_epochs_stop_at_the_work_limit_and_keep_incumbent_stamps() {
    let prob = deep_tree_problem();
    let workers = exec::WorkerCount::new(4).unwrap();
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(workers)).unwrap();
    let mut pol = policy::MipPolicy::default();
    pol.execution.workers = policy::WorkerCount::const_clamped(4);
    let run = |ticks: u64| {
        let mut limited = pol;
        limited.execution.work_limit = Some(policy::DetBudget::from_ticks(ticks));
        let execution = exec::Execution::Pool {
            pool: pool.clone(),
            workers,
        };
        solve_prob(&prob, &limited, execution, &[], None).1
    };
    let incumbents = |events: &[search::SearchEvent]| -> Vec<search::SearchEvent> {
        events
            .iter()
            .filter(|ev| matches!(ev, search::SearchEvent::IncumbentAccepted { .. }))
            .cloned()
            .collect()
    };
    let mut tree_stops = 0_usize;
    for ticks in [48_u64, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512] {
        let limit = policy::DetBudget::from_ticks(ticks).sub_ticks();
        let events = run(ticks);
        let last_epoch = events.iter().rev().find_map(|ev| match ev {
            search::SearchEvent::EpochCommitted {
                cumulative_sub_ticks,
                ..
            } => Some(*cumulative_sub_ticks),
            _ => None,
        });
        if let Some(work) = last_epoch.filter(|&work| work >= limit) {
            tree_stops += 1;
            assert!(
                work <= limit + limit / 100,
                "{ticks} ticks: stopped {:.2}% past the limit",
                (work as f64 / limit as f64 - 1.0) * 100.0
            );
        }
        assert!(
            incumbents(&run(ticks * 2)).starts_with(&incumbents(&events)),
            "{ticks} ticks: incumbents changed under a doubled limit"
        );
    }
    assert!(tree_stops >= 3, "only {tree_stops} limits stopped the tree");
}

/// `min y + 2 z` with `B y + B z >= B + 1`, `y >= 1`, and `z` binary: the vertex `y = 1, z = 0`
/// misses its row by `1 / B`, below the simplex tolerance, while the optimum is `1 + 1 / B`.
fn continuous_objective_within_tolerance() -> (problem::Problem, number::Rational) {
    const SCALE: i64 = 1_000_000_000;

    let mut b = problem::builder::Builder::new();
    let y = b.add_continuous(1, 4).unwrap();
    let z = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(y, SCALE), (z, SCALE)],
        domain::Range::AtLeast(SCALE + 1),
        origin(0),
    )
    .unwrap();
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(y, 1), (z, 2)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let scale = i128::from(SCALE);
    let optimum = number::Rational::new(scale + 1, scale).unwrap();

    (b.build().unwrap(), optimum)
}

fn tree_only_policy() -> policy::MipPolicy {
    let mut pol = policy::MipPolicy::default();
    pol.presolve.enabled = policy::Switch::Off;
    pol.cuts.enabled = policy::Switch::Off;
    pol.heur.enabled = policy::Switch::Off;
    pol.search.before_lp_gate.enabled = policy::Switch::Off;

    pol
}

#[test]
fn continuous_objective_leaf_closes_to_exact_optimal() {
    let (prob, optimum) = continuous_objective_within_tolerance();
    let (out, _) = solve_prob(
        &prob,
        &tree_only_policy(),
        exec::Execution::Inline,
        &[],
        None,
    );
    assert_eq!(out.status, search::SolveStatus::Optimal);
    let inc = out.incumbent.as_ref().expect("incumbent");
    assert_eq!(inc.point.objective, optimum);
}

#[test]
fn continuous_objective_leaf_closure_keeps_its_prefix_under_any_work_limit() {
    let (prob, optimum) = continuous_objective_within_tolerance();
    let run = |limit: Option<u64>| {
        let mut pol = tree_only_policy();
        pol.search.budgets.level_work_limit = limit.map(policy::DetBudget::from_sub_ticks);
        let (out, mut events) = solve_prob(&prob, &pol, exec::Execution::Inline, &[], None);
        events.retain(|ev| matches!(ev, search::SearchEvent::IncumbentAccepted { .. }));
        (out, events)
    };
    let (full, full_events) = run(None);
    assert_eq!(full.status, search::SolveStatus::Optimal);
    let total: u64 = full.levels.iter().map(|l| l.work_spent_sub_ticks).sum();

    let mut stopped = 0;
    for share in 1..=32 {
        let limit = (total * share / 32).max(1);
        let (small, small_events) = run(Some(limit));
        let (large, large_events) = run(Some(8 * limit));
        assert!(large_events.starts_with(&small_events), "limit {limit}");
        assert!(full_events.starts_with(&large_events), "limit {limit}");
        for out in [&small, &large] {
            let level = out.levels.first().expect("level");
            assert!(
                level
                    .best_dual_bound
                    .as_ref()
                    .is_none_or(|lb| *lb <= optimum)
            );
            if out.is_optimal() {
                let inc = out.incumbent.as_ref().expect("incumbent");
                assert_eq!(inc.point.objective, optimum);
            } else {
                stopped += 1;
            }
        }
    }
    assert!(stopped > 0, "some limit must stop the solve early");
}
