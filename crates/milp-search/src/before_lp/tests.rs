use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, util};
use milp_heur::scheduler;
use milp_model::kernel::{metrics, model};
use milp_model::policy;

use crate::before_lp;
use crate::branch::state;

fn job_budget_sub_ticks(plan: before_lp::PreLpStagePlan) -> u64 {
    let jobs = u64::try_from(plan.stage.jobs().len()).unwrap_or(1).max(1);

    (plan.limit_sub_ticks / jobs).max(1)
}

fn replay_delta(delta: &scheduler::SchedulerDelta) -> scheduler::HeurScheduler {
    let mut sched = scheduler::HeurScheduler::default();
    sched.merge_delta(delta);
    sched
}

/// Binary covering model with `nrows` three-term cover rows over `nbin` binaries plus
/// `ncont` continuous columns, each linked to one binary by `y_k <= 4 x_k`.
fn cover_model(nrows: usize, nbin: usize, ncont: usize) -> problem::Problem {
    let mut mb = problem::builder::Builder::new();
    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let vars: Vec<_> = (0..nbin).map(|_| mb.add_binary().unwrap()).collect();
    for r in 0..nrows {
        let a = (r * 3) % nbin;
        let terms = vec![
            (vars.get(a).copied().unwrap(), 1),
            (vars.get((a + 1) % nbin).copied().unwrap(), 1),
            (vars.get((a + 2) % nbin).copied().unwrap(), 1),
        ];
        mb.add_linear_domain(terms, domain::Range::AtLeast(1), origin)
            .unwrap();
    }
    for k in 0..ncont {
        let y = mb.add_continuous(0, 4).unwrap();
        let x = vars.get(k % nbin).copied().unwrap();
        mb.add_linear_domain(vec![(y, 1), (x, -4)], domain::Range::AtMost(0), origin)
            .unwrap();
    }
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1)),
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    mb.build().unwrap()
}

fn run_plan(nrows: usize, nbin: usize, ncont: usize, workers: usize) -> before_lp::PreLpPlan {
    let km = model::Model::from_problem(&cover_model(nrows, nbin, ncont)).unwrap();
    match before_lp::BeforeLpGate::decide(
        &policy::BeforeLpGatePolicy::default(),
        &policy::HeurPolicy::default(),
        &km,
        false,
        workers,
    ) {
        before_lp::GateDecision::Run(plan) => plan,
        before_lp::GateDecision::Skip => panic!("expected a pre-LP plan"),
    }
}

fn level_ctx(prob: problem::Problem, mip_policy: &policy::MipPolicy) -> Arc<state::LevelContext> {
    let mut pre_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
    let (pre_out, _) = crate::restart::execute::run_bounded_presolve(
        &prob,
        mip_policy.presolve,
        milp_core::space::Acceptance::Every,
        mip_policy,
        &milp_model::ablation::AblationOverrides::default(),
        (&mut g_clk, &mut pre_clk),
        None,
    )
    .expect("presolve ok");
    let prob_arc = Arc::new(prob);
    match pre_out {
        milp_presolve::record::Outcome::Reduced(red) => Arc::new(
            crate::restart::root_restart::build_level_ctx(
                Arc::new(red.problem),
                prob_arc,
                red.postsolve,
                red.structure,
                0,
            )
            .expect("ctx"),
        ),
        milp_presolve::record::Outcome::Unchanged {
            postsolve,
            structure,
            ..
        } => Arc::new(
            crate::restart::root_restart::build_level_ctx(
                Arc::clone(&prob_arc),
                prob_arc,
                *postsolve,
                *structure,
                0,
            )
            .expect("ctx"),
        ),
        other => panic!("unexpected presolve outcome: {other:?}"),
    }
}

fn pool_execution(workers: u16) -> exec::Execution {
    if workers <= 1 {
        return exec::Execution::Inline;
    }
    let count = exec::WorkerCount::new(workers).expect("workers");
    exec::Execution::Pool {
        pool: exec::ThreadPool::new(exec::ThreadPoolConfig::new(count)).expect("pool"),
        workers: count,
    }
}

fn execute_gate(
    ctx: &Arc<state::LevelContext>,
    mip_policy: &policy::MipPolicy,
    workers: u16,
    has_incumbent: bool,
) -> Option<before_lp::BeforeLpOutcome> {
    execute_gate_capped(ctx, mip_policy, workers, has_incumbent, None)
}

fn execute_gate_capped(
    ctx: &Arc<state::LevelContext>,
    mip_policy: &policy::MipPolicy,
    workers: u16,
    has_incumbent: bool,
    outer_cap_sub_ticks: Option<u64>,
) -> Option<before_lp::BeforeLpOutcome> {
    let execution = pool_execution(workers);
    let decision = before_lp::BeforeLpGate::decide(
        &mip_policy.search.before_lp_gate,
        &mip_policy.heur,
        &ctx.problems.kernel_model,
        has_incumbent,
        usize::from(workers),
    );
    if decision == before_lp::GateDecision::Skip {
        return None;
    }
    let mut g_clk = clock::GlobalClock::new(mip_policy.execution.family_weights());
    Some(
        before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx,
                mip_policy,
                execution: &execution,
                decision,
                exact_held: &[],
                ablation: &milp_model::ablation::AblationOverrides::default(),
                outer_cap_sub_ticks,
                cancel: None,
            },
            before_lp::BeforeLpMode::Full,
            &mut g_clk,
        )
        .expect("gate ok"),
    )
}

#[test]
fn stage_limits_grow_smoothly_with_model_size_without_a_ceiling() {
    let gate = policy::BeforeLpGatePolicy::default();
    for limit in [
        gate.propagation,
        gate.box_repair,
        gate.fix_propagate,
        gate.constructive,
        gate.walk_repair,
    ] {
        let mut prev = 0_u64;
        for nnz in [10_u64, 1_000, 100_000, 10_000_000, 1_000_000_000] {
            let cur = limit.sub_ticks(nnz, nnz / 4);
            assert!(cur > prev, "stage limit must grow strictly with size");
            let expected_wu = u64::from(limit.base_work_units.get())
                + u64::from(limit.work_per_nnz.get()) * nnz
                + u64::from(limit.work_per_integer.get()) * (nnz / 4);
            assert_eq!(cur, clock::DetClock::work_units_to_sub_ticks(expected_wu));
            prev = cur;
        }
    }
}

#[test]
fn plan_ladder_scales_stage_budgets_and_is_identical_for_one_and_four_workers() {
    let mut prev: Option<before_lp::PreLpPlan> = None;
    for (nrows, nbin) in [(10_usize, 40_usize), (40, 400), (200, 1_200), (800, 4_000)] {
        let one = run_plan(nrows, nbin, 0, 1);
        let four = run_plan(nrows, nbin, 0, 4);
        assert_eq!(one.race_workers, 1);
        assert_eq!(four.race_workers, 4);
        assert_eq!(
            one.stages, four.stages,
            "per-job effort must not depend on threads"
        );
        assert_eq!(one.propagation_sub_ticks, four.propagation_sub_ticks);
        for (idx, stage_plan) in one.stages.iter().enumerate() {
            assert_eq!(
                Some(&stage_plan.stage),
                before_lp::PreLpStage::CANONICAL.get(idx)
            );
            assert!(job_budget_sub_ticks(*stage_plan) > 0);
        }
        if let Some(p) = prev {
            for (a, b) in p.stages.iter().zip(one.stages.iter()) {
                assert!(b.limit_sub_ticks > a.limit_sub_ticks);
            }
        }
        prev = Some(one);
    }
}

#[test]
fn gate_skips_with_incumbent_disabled_policy_or_no_integer_columns() {
    let gate = policy::BeforeLpGatePolicy::default();
    let heur = policy::HeurPolicy::default();
    let km = model::Model::from_problem(&cover_model(10, 40, 0)).unwrap();
    assert_eq!(
        before_lp::BeforeLpGate::decide(&gate, &heur, &km, true, 4),
        before_lp::GateDecision::Skip
    );
    let mut off = gate;
    off.enabled = policy::Switch::Off;
    assert_eq!(
        before_lp::BeforeLpGate::decide(&off, &heur, &km, false, 4),
        before_lp::GateDecision::Skip
    );
    let mut heur_off = heur;
    heur_off.enabled = policy::Switch::Off;
    assert_eq!(
        before_lp::BeforeLpGate::decide(&gate, &heur_off, &km, false, 4),
        before_lp::GateDecision::Skip
    );

    let mut mb = problem::builder::Builder::new();
    let y = mb.add_continuous(0, 3).unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vec![(y, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    let lp_only = model::Model::from_problem(&mb.build().unwrap()).unwrap();
    assert_eq!(
        before_lp::BeforeLpGate::decide(&gate, &heur, &lp_only, false, 4),
        before_lp::GateDecision::Skip
    );
}

#[test]
fn pipeline_stops_at_first_incumbent_across_sizes_and_workers() {
    let mip_policy = policy::MipPolicy::default();
    for (nrows, nbin, k_cap) in [(30_usize, 12_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
        let prob = build_cond_card_cover_level0_problem(nrows, nbin, k_cap, 1);
        let ctx = level_ctx(prob, &mip_policy);
        assert!(
            execute_gate(&ctx, &mip_policy, 1, true).is_none(),
            "a carried incumbent skips the pre-LP block"
        );
        let mut objectives = Vec::new();
        for workers in [1_u16, 4] {
            let Some(out) = execute_gate(&ctx, &mip_policy, workers, false) else {
                continue;
            };
            let best = out
                .best_candidate
                .as_ref()
                .unwrap_or_else(|| panic!("no pre-LP incumbent ({nrows}x{nbin}, w={workers})"));
            objectives.push((best.point.objective.clone(), best.point.values.clone()));
            let out_sched = replay_delta(&out.heur_delta);
            let stage_calls: Vec<u64> = before_lp::PreLpStage::CANONICAL
                .iter()
                .map(|stage| {
                    stage
                        .jobs()
                        .iter()
                        .map(|rule| out_sched.account(*rule).calls)
                        .sum()
                })
                .collect();
            let last_run = stage_calls
                .iter()
                .rposition(|&c| c > 0)
                .expect("a stage ran");
            let found_stage = before_lp::PreLpStage::CANONICAL
                .iter()
                .position(|stage| {
                    stage
                        .jobs()
                        .iter()
                        .any(|rule| out_sched.account(*rule).successes > 0)
                })
                .expect("a stage reported the incumbent");
            assert_eq!(
                last_run, found_stage,
                "stages after the first incumbent must not run ({nrows}x{nbin}, w={workers})"
            );
            if workers == 1 {
                let found_jobs =
                    before_lp::PreLpStage::CANONICAL
                        .get(found_stage)
                        .map_or(0, |stage| {
                            stage
                                .jobs()
                                .iter()
                                .filter(|rule| out_sched.account(**rule).successes > 0)
                                .count()
                        });
                assert_eq!(found_jobs, 1, "sequential jobs stop at the first incumbent");
            }
        }
        assert_eq!(
            objectives.len(),
            2,
            "both worker counts must run the pipeline"
        );
        if let [a, b] = objectives.as_slice() {
            assert_eq!(a, b, "1 and 4 workers must accept the same incumbent");
        }
    }
}

#[test]
fn pipeline_spend_stays_within_stage_limits() {
    let mip_policy = policy::MipPolicy::default();
    for (items, groups, k_cap) in [(30_usize, 12_usize, 2_usize), (100, 30, 3)] {
        let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, 0);
        let ctx = level_ctx(prob, &mip_policy);
        let out = execute_gate(&ctx, &mip_policy, 1, false).expect("gate runs");
        let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
            &mip_policy.search.before_lp_gate,
            &mip_policy.heur,
            &ctx.problems.kernel_model,
            false,
            1,
        ) else {
            panic!("expected a plan");
        };
        let total_limit: u64 = plan.stages.iter().map(|s| s.limit_sub_ticks).sum();
        let out_sched = replay_delta(&out.heur_delta);
        let spent: u64 = milp_heur::RuleFamily::ALL
            .iter()
            .map(|r| out_sched.account(*r).work_spent_sub_ticks)
            .sum();
        assert!(
            spent <= total_limit.saturating_mul(2),
            "pre-LP spend {spent} far exceeded stage limits {total_limit}"
        );
    }
}

#[test]
fn few_integer_columns_in_a_large_continuous_model_still_run_the_pipeline() {
    // A handful of integer columns among thousands of continuous ones round the per-mille
    // integer density to zero; the gate must still run on the exact integer count.
    let mut prev_limit = 0_u64;
    for (nbin, ncont) in [(3_usize, 6_000_usize), (4, 8_000), (5, 10_000)] {
        let km = model::Model::from_problem(&cover_model(1, nbin, ncont)).unwrap();
        assert_eq!(km.num_integer_cols(), nbin);
        assert_eq!(
            km.integer_density_per_mille().get(),
            0,
            "density rounds to zero"
        );
        let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
            &policy::BeforeLpGatePolicy::default(),
            &policy::HeurPolicy::default(),
            &km,
            false,
            1,
        ) else {
            panic!("a model with integer columns must run the pre-LP pipeline");
        };
        let limit = plan.stages.first().map_or(0, |s| s.limit_sub_ticks);
        assert!(limit > prev_limit);
        prev_limit = limit;
    }
}

#[test]
fn outer_cap_bounds_the_pipeline_and_keeps_worker_parity() {
    let mip_policy = policy::MipPolicy::default();
    for (items, groups, k_cap) in [(30_usize, 12_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
        let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, 2);
        let ctx = level_ctx(prob, &mip_policy);
        for cap in [
            clock::DetClock::work_units_to_sub_ticks(2_048),
            clock::DetClock::work_units_to_sub_ticks(4_096),
            clock::DetClock::work_units_to_sub_ticks(65_536),
        ] {
            let mut found = Vec::new();
            for workers in [1_u16, 2, 4] {
                let out = execute_gate_capped(&ctx, &mip_policy, workers, false, Some(cap))
                    .expect("gate runs");
                let out_sched = replay_delta(&out.heur_delta);
                let spent: u64 = milp_heur::RuleFamily::ALL
                    .iter()
                    .map(|r| out_sched.account(*r).work_spent_sub_ticks)
                    .sum();
                // Root propagation (its honestly charged setup included) is paid from the
                // same outer cap; jobs run whenever it leaves any of the cap over.
                let propagation = out
                    .delta
                    .phase_sub_ticks
                    .get(metrics::Phase::PropagationConflict.index())
                    .copied()
                    .unwrap_or(0);
                assert!(
                    spent > 0 || propagation >= cap,
                    "the capped pipeline still runs its jobs ({items}x{groups}, cap {cap})"
                );
                assert!(
                    spent <= cap,
                    "pre-LP jobs spent {spent} past the outer cap {cap} (w={workers})"
                );
                found.push(
                    out.best_candidate
                        .as_ref()
                        .map(|b| (b.point.objective.clone(), b.point.values.clone())),
                );
            }
            assert!(
                found.windows(2).all(|w| w.first() == w.get(1)),
                "1, 2 and 4 workers must accept the same incumbent under cap {cap} \
                 ({items}x{groups}, K={k_cap})"
            );
        }
    }
}

fn build_cond_card_cover_level0_problem(
    items: usize,
    groups: usize,
    k_cap: usize,
    perm_idx: u64,
) -> problem::Problem {
    let mut rng = clock::DeterministicRng::new(
        0x636f_6e64_6361_7264_u64 ^ (items as u64),
        0,
        0,
        clock::WorkerId::MAIN,
    );
    let mut group_order: Vec<usize> = (0..groups).collect();
    for i in (1..group_order.len()).rev() {
        let j = usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
        group_order.swap(i, j);
    }
    let mut planted_slot = vec![None; groups];
    for (slot, &g) in group_order.iter().take(k_cap).enumerate() {
        if let Some(dst) = planted_slot.get_mut(g) {
            *dst = Some(slot);
        }
    }

    let miss_lo = (items * 10 / 100).max(2);
    let miss_hi = (items * 15 / 100).max(miss_lo);
    let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
    for slot_opt in planted_slot {
        let span = miss_hi.saturating_sub(miss_lo).saturating_add(1);
        let miss_count = miss_lo
            + usize::try_from(rng.next_bounded(u64::try_from(span).unwrap_or(1))).unwrap_or(0);
        let mut missed = vec![false; items];
        let mut missed_cnt = 0_usize;
        let mut candidates: Vec<usize> = match slot_opt {
            Some(slot) => {
                if k_cap == 3 {
                    for other_slot in 0..k_cap {
                        if other_slot != slot
                            && let Some(flag) = missed.get_mut(other_slot)
                            && !*flag
                        {
                            *flag = true;
                            missed_cnt = missed_cnt.saturating_add(1);
                        }
                    }
                }
                (0..items)
                    .filter(|&p| p % k_cap != slot && !missed.get(p).copied().unwrap_or(false))
                    .collect()
            }
            None => (0..items).collect(),
        };
        for i in (1..candidates.len()).rev() {
            let j =
                usize::try_from(rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            candidates.swap(i, j);
        }
        for p in candidates {
            if missed_cnt >= miss_count {
                break;
            }
            if let Some(flag) = missed.get_mut(p)
                && !*flag
            {
                *flag = true;
                missed_cnt = missed_cnt.saturating_add(1);
            }
        }
        let covered: Vec<usize> = (0..items)
            .filter(|&p| !missed.get(p).copied().unwrap_or(false))
            .collect();
        group_covers.push(covered);
    }

    let mut x_specs = Vec::new();
    for (g, cov) in group_covers.iter().enumerate() {
        for &p in cov {
            x_specs.push((g, p));
        }
    }
    let n_base = groups + 4;
    let total = n_base + x_specs.len();
    let mut col_order: Vec<usize> = (0..total).collect();
    if perm_idx > 0 {
        let mut p_rng = clock::DeterministicRng::new(
            0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(perm_idx) ^ (items as u64),
            0,
            0,
            clock::WorkerId::MAIN,
        );
        for i in (1..col_order.len()).rev() {
            let j =
                usize::try_from(p_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            col_order.swap(i, j);
        }
    }

    let mut mb = problem::builder::Builder::new();
    let mut log_to_col = vec![problem::column::Id::new(0); total];
    for &log_idx in &col_order {
        let cid = if log_idx == groups + 2 {
            mb.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                .unwrap()
        } else if log_idx == groups + 3 {
            mb.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                .unwrap()
        } else {
            mb.add_binary().unwrap()
        };
        if let Some(slot) = log_to_col.get_mut(log_idx) {
            *slot = cid;
        }
    }

    let u_cols: Vec<_> = (0..groups)
        .filter_map(|g| log_to_col.get(g).copied())
        .collect();
    let v_col = log_to_col.get(groups).copied().unwrap();
    let v_off_col = log_to_col.get(groups + 1).copied().unwrap();
    let excess_col = log_to_col.get(groups + 2).copied().unwrap();
    let t_max_col = log_to_col.get(groups + 3).copied().unwrap();
    let tag = problem::constraint::Tag::new(0);
    let origin = problem::constraint::Origin::Model(tag);

    let mut rows: Vec<(Vec<(problem::column::Id, i64)>, domain::Range)> = Vec::new();
    rows.push((vec![(v_col, 1), (v_off_col, 1)], domain::Range::Equal(1)));
    let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1)).collect();
    excess_terms.push((excess_col, -1));
    rows.push((excess_terms, domain::Range::AtMost(1)));
    rows.push((
        u_cols.iter().map(|&u| (u, 1)).collect(),
        domain::Range::AtMost(i64::try_from(k_cap).unwrap_or(2)),
    ));

    let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
    let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![vec![(t_max_col, -1)]; groups];
    for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
        let x_col = log_to_col.get(n_base + x_idx).copied().unwrap();
        let u_g = u_cols.get(g).copied().unwrap();
        rows.push((vec![(x_col, 1), (u_g, -1)], domain::Range::AtMost(0)));
        if let Some(ir) = item_rows.get_mut(p) {
            ir.push((x_col, 1));
        }
        if let Some(er) = epi_rows.get_mut(g) {
            let dur = i64::try_from(((g * 7 + p * 11) % 21) + 4).unwrap_or(5);
            er.push((x_col, dur));
        }
    }
    for er in epi_rows {
        rows.push((er, domain::Range::AtMost(0)));
    }
    for ir in item_rows {
        rows.push((ir, domain::Range::Equal(1)));
    }

    if perm_idx > 0 {
        let mut r_rng = clock::DeterministicRng::new(
            0x517c_c1b7_2722_0a95_u64.wrapping_mul(perm_idx) ^ (groups as u64),
            0,
            0,
            clock::WorkerId::MAIN,
        );
        for i in (1..rows.len()).rev() {
            let j =
                usize::try_from(r_rng.next_bounded(u64::try_from(i + 1).unwrap_or(1))).unwrap_or(0);
            rows.swap(i, j);
        }
    }

    for (terms, range) in rows {
        mb.add_linear_domain(terms, range, origin).unwrap();
    }
    mb.add_indicator(
        v_off_col,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(excess_col, 1)],
        problem::scalar::LinearRange::le(0),
        origin,
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vec![(v_col, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .unwrap();
    mb.build().unwrap()
}

#[test]
fn before_lp_gate_finds_cond_card_cover_feasibility_across_permutations() {
    let mip_policy = policy::MipPolicy::default();
    for &(items, groups, k_cap) in &[(60_usize, 25_usize, 2_usize), (100, 30, 3)] {
        for perm_idx in [0_u64, 1, 2] {
            let prob = build_cond_card_cover_level0_problem(items, groups, k_cap, perm_idx);
            let ctx = level_ctx(prob, &mip_policy);
            for workers in [1_u16, 4] {
                let out = execute_gate(&ctx, &mip_policy, workers, false).expect("gate runs");
                assert!(
                    out.best_candidate.is_some(),
                    "pre-LP pipeline (w={workers}) missed feasibility on ({items}x{groups}, K={k_cap}, perm={perm_idx})"
                );
            }
        }
    }
}

#[test]
fn before_lp_plan_scales_monotonically_with_nnz_and_seeds_search_regime() {
    let mut prev_walk = 0_u64;
    for scale in [16_usize, 64, 256, 1_024, 4_096] {
        let km = model::Model::from_problem(&cover_model(
            scale,
            scale.saturating_mul(2),
            scale.saturating_mul(12),
        ))
        .unwrap();
        let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
            &policy::BeforeLpGatePolicy::default(),
            &policy::HeurPolicy::default(),
            &km,
            false,
            1,
        ) else {
            panic!("expected pre-LP plan");
        };
        let walk_limit = plan
            .stages
            .iter()
            .find(|s| s.stage == before_lp::PreLpStage::WalkRepair)
            .map_or(0, |s| s.limit_sub_ticks);
        assert!(
            walk_limit > prev_walk,
            "scale={scale}: must stay strictly increasing"
        );
        prev_walk = walk_limit;
    }

    let mip_policy = policy::MipPolicy::default();
    let prob = build_cond_card_cover_level0_problem(30, 12, 2, 0);
    let ctx = level_ctx(prob, &mip_policy);
    let out = execute_gate(&ctx, &mip_policy, 1, false).expect("gate runs");
    let mut m = milp_model::kernel::metrics::Metrics::new();
    m.merge_delta(&out.delta);
    let out_sched = replay_delta(&out.heur_delta);
    let reg = milp_model::kernel::regime::SearchRegime::from_bounds_and_metrics(
        out.best_candidate.as_ref().map(|r| &r.point.objective),
        out.best_candidate.as_ref().map(|r| r.found_work_sub_ticks),
        None,
        &m,
        out_sched.global_consecutive_misses(),
        milp_model::kernel::regime::RegimeConfig::default(),
    );
    assert_eq!(
        reg.incumbent_state(),
        if out.best_candidate.is_some() {
            milp_model::kernel::regime::IncumbentState::Present
        } else {
            milp_model::kernel::regime::IncumbentState::Absent
        }
    );
}

#[test]
fn before_lp_gate_policy_independently_gates_before_lp_decide() {
    let km = model::Model::from_problem(&cover_model(12, 24, 60)).unwrap();
    let heur_on = policy::HeurPolicy::default();

    let mut gate_allow_with_incumbent = policy::BeforeLpGatePolicy::default();
    gate_allow_with_incumbent.skip_when_incumbent_present = policy::Switch::Off;
    assert!(matches!(
        before_lp::BeforeLpGate::decide(&gate_allow_with_incumbent, &heur_on, &km, true, 1),
        before_lp::GateDecision::Run(_)
    ));

    let mut gate_skip_with_incumbent = gate_allow_with_incumbent;
    gate_skip_with_incumbent.skip_when_incumbent_present = policy::Switch::On;
    assert!(matches!(
        before_lp::BeforeLpGate::decide(&gate_skip_with_incumbent, &heur_on, &km, true, 1),
        before_lp::GateDecision::Skip
    ));

    let mut gate_off = gate_allow_with_incumbent;
    gate_off.enabled = policy::Switch::Off;
    assert!(matches!(
        before_lp::BeforeLpGate::decide(&gate_off, &heur_on, &km, false, 1),
        before_lp::GateDecision::Skip
    ));
}

#[test]
fn calibrated_before_lp_stages_cover_metered_passes_across_sizes() {
    // Parametric continuity check: calibrated `BeforeLpGatePolicy::default()` job budgets must
    // cover metered core pre-LP passes (`Rounding`, `LockFixing`, `DepGraph`, `RapidClique`,
    // `FeasibilityJump`) across pure-integer and mixed-integer scaling ladders.
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.presolve.enabled = policy::Switch::Off;

    let make_mixed_assign = |groups: usize, width: usize| -> problem::Problem {
        let mut mb = problem::builder::Builder::new();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut bins = Vec::with_capacity(groups.saturating_mul(width));
        for _ in 0..groups.saturating_mul(width) {
            bins.push(mb.add_binary().expect("bin"));
        }
        for g in 0..groups {
            let row: Vec<_> = (0..width)
                .filter_map(|j| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                .collect();
            mb.add_linear_domain(row, domain::Range::Equal(1), origin)
                .expect("assign");
        }
        for j in 0..width {
            let row: Vec<_> = (0..groups)
                .filter_map(|g| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                .collect();
            let rhs = i64::try_from((groups / width).max(1)).unwrap_or(1);
            mb.add_linear_domain(row, domain::Range::AtLeast(rhs), origin)
                .expect("cov");
        }
        let mut obj = Vec::new();
        for (idx, &x) in bins.iter().enumerate() {
            let y = mb.add_continuous(0, 10).expect("cont");
            mb.add_linear_domain(vec![(y, 1), (x, -3)], domain::Range::AtLeast(1), origin)
                .expect("link");
            obj.push((x, i64::try_from(1 + (idx % 7)).unwrap_or(1)));
            obj.push((y, 2));
        }
        mb.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        mb.build().expect("prob")
    };

    let make_pure_assign = |groups: usize, width: usize| -> problem::Problem {
        let mut mb = problem::builder::Builder::new();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut bins = Vec::with_capacity(groups.saturating_mul(width));
        for _ in 0..groups.saturating_mul(width) {
            bins.push(mb.add_binary().expect("bin"));
        }
        for g in 0..groups {
            let row: Vec<_> = (0..width)
                .filter_map(|j| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                .collect();
            mb.add_linear_domain(row, domain::Range::Equal(1), origin)
                .expect("assign");
        }
        for j in 0..width {
            let row: Vec<_> = (0..groups)
                .filter_map(|g| bins.get(g * width + j).copied().map(|c| (c, 1_i64)))
                .collect();
            let rhs = i64::try_from((groups / width).max(1)).unwrap_or(1);
            mb.add_linear_domain(row, domain::Range::AtMost(rhs + 1), origin)
                .expect("cap");
        }
        let obj: Vec<_> = bins
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i64::try_from(1 + ((i * 5) % 11)).unwrap_or(1)))
            .collect();
        mb.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        mb.build().expect("prob")
    };

    for (label, prob, is_mixed) in [
        ("pure_assign_64x16", make_pure_assign(64, 16), false),
        ("pure_assign_256x16", make_pure_assign(256, 16), false),
        ("mixed_assign_40x8", make_mixed_assign(40, 8), true),
        ("mixed_assign_120x8", make_mixed_assign(120, 8), true),
    ] {
        let ctx = level_ctx(prob, &mip_policy);
        let km = &ctx.problems.kernel_model;
        let st = &ctx.problems.structure;
        let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
            &mip_policy.search.before_lp_gate,
            &mip_policy.heur,
            km,
            false,
            1,
        ) else {
            panic!("{label}: gate must run");
        };

        let run_job = |stage: before_lp::PreLpStage, job_index: usize| {
            let stage_plan = plan
                .stages
                .iter()
                .find(|s| s.stage == stage)
                .expect("stage plan");
            let cap = job_budget_sub_ticks(*stage_plan);
            let spec = super::job::JobSpec {
                stage,
                budget_sub_ticks: cap,
                frame_sub_ticks: cap,
            };
            super::stage::run_pre_lp_job(super::job::JobRequest {
                job_index,
                spec,
                frame_cap_sub_ticks: cap,
                stop_sub_ticks: None,
                km,
                structure: st,
                active_slot: 0,
                mip_policy: &mip_policy,
                ablation: &milp_model::ablation::AblationOverrides::default(),
                root_prop: None,
                seed: None,
                cancel: None,
            })
            .expect("job")
        };

        // BoxRepair / Rounding, FixPropagate / LockFixing + DepGraph, Constructive /
        // RapidClique, WalkRepair / FeasibilityJump.
        let round_out = run_job(before_lp::PreLpStage::BoxRepair, 0);
        let lock_out = run_job(before_lp::PreLpStage::FixPropagate, 0);
        let clique_out = run_job(before_lp::PreLpStage::Constructive, 0);
        let walk_out = run_job(before_lp::PreLpStage::WalkRepair, 0);

        assert!(
            !clique_out.candidates.is_empty(),
            "{label}: RapidClique must yield candidate within calibrated Constructive budget"
        );
        assert!(
            !walk_out.candidates.is_empty(),
            "{label}: WalkRepair must yield candidate within calibrated WalkRepair budget"
        );
        if !is_mixed {
            let dep_out = run_job(before_lp::PreLpStage::FixPropagate, 1);
            assert!(
                !lock_out.candidates.is_empty(),
                "{label}: LockFixing must yield candidate within calibrated FixPropagate budget"
            );
            assert!(
                !round_out.candidates.is_empty(),
                "{label}: Rounding must yield candidate within calibrated BoxRepair budget"
            );
            assert!(
                !dep_out.candidates.is_empty(),
                "{label}: DepGraph must yield candidate within calibrated FixPropagate budget"
            );
        } else {
            // On mixed models without direct rounding solutions, verify LockFixing completes
            // its metered scan/order pass (`spent > 0`) and yields a full pipeline incumbent.
            assert!(lock_out.spent_sub_ticks > 0);
            let gate_out = execute_gate(&ctx, &mip_policy, 4, false).expect("gate runs");
            assert!(
                gate_out.best_candidate.is_some(),
                "{label}: 4-worker pre-LP pipeline must find feasible incumbent"
            );
        }
    }
}

#[test]
fn total_work_cap_bounds_stages_and_pipeline_across_size_ladder() {
    // Parametric continuity: across small, medium, large, and huge models,
    // `BeforeLpGate::decide` keeps `total_cap_sub_ticks <= total_work_cap`, keeps
    // `propagation + early stages` within the 88% early share without inflating any stage
    // past its model-local limit or starving any early stage or `WalkRepair` (which retains
    // its >= 12% share), bounds `WalkRepair` by `total_work_cap`, keeps
    // `EarlyStageScope::CoreOnly` uniformly across sizes, and stays strictly
    // invariant to worker count.
    let mut gate = policy::BeforeLpGatePolicy::default();
    gate.total_work_cap = policy::DetBudget::from_ticks(128);
    let heur = policy::HeurPolicy::default();
    let cap_sub = gate.total_work_cap.sub_ticks();
    let early_cap_sub = super::early_stage_cap_sub_ticks(cap_sub);
    let walk_floor_sub = cap_sub.saturating_sub(early_cap_sub);

    let mut prev_total = 0_u64;
    let mut scopes = Vec::new();
    for (nrows, nbin, ncont) in [
        (16_usize, 32_usize, 0_usize),
        (120, 240, 60),
        (600, 1_200, 300),
        (2_400, 4_800, 1_200),
        (9_600, 19_200, 2_400),
    ] {
        let km = model::Model::from_problem(&cover_model(nrows, nbin, ncont)).unwrap();
        let before_lp::GateDecision::Run(p1) =
            before_lp::BeforeLpGate::decide(&gate, &heur, &km, false, 1)
        else {
            panic!("expected plan");
        };
        let before_lp::GateDecision::Run(p4) =
            before_lp::BeforeLpGate::decide(&gate, &heur, &km, false, 4)
        else {
            panic!("expected plan");
        };
        assert!(p1.total_cap_sub_ticks <= cap_sub);
        assert!(p1.total_cap_sub_ticks >= prev_total);
        prev_total = p1.total_cap_sub_ticks;
        assert_eq!(p1.total_cap_sub_ticks, p4.total_cap_sub_ticks);
        assert_eq!(p1.stages, p4.stages);
        assert_eq!(p1.propagation_sub_ticks, p4.propagation_sub_ticks);
        assert!(p1.propagation_sub_ticks <= early_cap_sub);
        assert_eq!(p1.early_scope, p4.early_scope);
        assert_eq!(
            p1.early_scope,
            before_lp::EarlyStageScope::CoreOnly,
            "{nrows}x{nbin}"
        );
        scopes.push(p1.early_scope);

        let early_stage_sum: u64 = p1
            .stages
            .iter()
            .filter(|s| s.stage != before_lp::PreLpStage::WalkRepair)
            .map(|s| s.limit_sub_ticks)
            .sum();
        assert!(
            p1.propagation_sub_ticks.saturating_add(early_stage_sum)
                <= early_cap_sub.saturating_add(4),
            "{nrows}x{nbin}: early pipeline {} exceeded early cap {early_cap_sub}",
            p1.propagation_sub_ticks.saturating_add(early_stage_sum)
        );

        for stage_plan in &p1.stages {
            assert!(stage_plan.limit_sub_ticks > 0);
            if stage_plan.stage == before_lp::PreLpStage::WalkRepair {
                let raw_walk = gate
                    .walk_repair
                    .sub_ticks(
                        util::sat_u64(km.total_nnz()),
                        util::sat_u64(km.num_integer_cols()),
                    )
                    .max(1);
                assert!(stage_plan.limit_sub_ticks <= cap_sub);
                assert!(
                    stage_plan.limit_sub_ticks >= walk_floor_sub.min(raw_walk),
                    "{nrows}x{nbin}: WalkRepair ({}) fell below floor {}",
                    stage_plan.limit_sub_ticks,
                    walk_floor_sub.min(raw_walk)
                );
            } else {
                let raw_early = stage_plan
                    .stage
                    .limit(&gate)
                    .sub_ticks(
                        util::sat_u64(km.total_nnz()),
                        util::sat_u64(km.num_integer_cols()),
                    )
                    .max(1);
                assert!(
                    stage_plan.limit_sub_ticks <= raw_early,
                    "{nrows}x{nbin}: early stage {:?} ({}) was inflated above raw limit ({raw_early})",
                    stage_plan.stage,
                    stage_plan.limit_sub_ticks
                );
                assert!(
                    stage_plan.limit_sub_ticks <= early_cap_sub,
                    "{nrows}x{nbin}: early stage {:?} ({}) exceeded early cap {}",
                    stage_plan.stage,
                    stage_plan.limit_sub_ticks,
                    early_cap_sub
                );
            }
        }
    }
    assert!(
        scopes
            .iter()
            .all(|&scope| scope == before_lp::EarlyStageScope::CoreOnly)
    );
}

#[test]
fn total_work_cap_is_prefix_deterministic_across_global_work_limits() {
    // Strict prefix determinism: varying `search.budgets.level_work_limit` across L, 2*L,
    // and Unlimited (`None`) never alters `BeforeLpGate::decide` or pre-limit execution.
    let mut base_policy = policy::MipPolicy::default();
    base_policy.search.before_lp_gate.total_work_cap = policy::DetBudget::from_ticks(64);
    let prob = build_cond_card_cover_level0_problem(60, 24, 2, 1);
    let ctx = level_ctx(prob, &base_policy);
    let km = &ctx.problems.kernel_model;

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let limit_l = policy::DetBudget::from_sub_ticks(wu(34_816));
    let limit_2l = policy::DetBudget::from_sub_ticks(wu(69_632));

    let mut plans = Vec::new();
    let mut outcomes = Vec::new();
    for budget in [Some(limit_l), Some(limit_2l), None] {
        let mut pol = base_policy;
        pol.search.budgets.level_work_limit = budget;
        let decision =
            before_lp::BeforeLpGate::decide(&pol.search.before_lp_gate, &pol.heur, km, false, 1);
        let before_lp::GateDecision::Run(plan) = decision else {
            panic!("gate must run");
        };
        plans.push(plan);

        let mut g_clk = clock::GlobalClock::new(pol.execution.family_weights());
        let exec = pool_execution(1);
        let out = before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx: &ctx,
                mip_policy: &pol,
                execution: &exec,
                decision,
                exact_held: &[],
                ablation: &milp_model::ablation::AblationOverrides::default(),
                outer_cap_sub_ticks: None,
                cancel: None,
            },
            before_lp::BeforeLpMode::Full,
            &mut g_clk,
        )
        .expect("gate executes");
        let out_sched = replay_delta(&out.heur_delta);
        let spent: u64 = milp_heur::RuleFamily::ALL
            .iter()
            .map(|r| out_sched.account(*r).work_spent_sub_ticks)
            .sum();
        assert!(spent <= plan.total_cap_sub_ticks);
        outcomes.push((
            g_clk.cumulative_sub_ticks(),
            out.best_candidate.as_ref().map(|b| b.point.values.clone()),
        ));
    }

    assert_eq!(plans.first(), plans.get(1));
    assert_eq!(plans.first(), plans.get(2));
    // On the 2*L and Unlimited runs (both above `total_work_cap`), outcomes are identical,
    // and the L run spends at most L without altering the shared decision plan.
    assert_eq!(outcomes.get(1), outcomes.get(2));
    if let Some((spent_l, _)) = outcomes.first() {
        assert!(*spent_l <= limit_l.sub_ticks().saturating_add(wu(4_096)));
    }
}

#[test]
fn walk_repair_retains_guaranteed_share_when_early_stages_saturate_across_ladder() {
    // Parametric continuity: even when `total_work_cap` is tight relative to model size so
    // early stages hit their proportional 88% ceiling without solving, `WalkRepair` retains
    // its guaranteed >= 12% share (`FeasibilityJump` still runs) and total spend stays
    // bounded by `total_work_cap`.
    let mut gate_policy = policy::BeforeLpGatePolicy::default();
    gate_policy.total_work_cap = policy::DetBudget::from_ticks(16);
    for &(nrows, nbin) in &[(40_usize, 80_usize), (120, 240)] {
        // Infeasible-by-pair-conflict covering-style model (forces all pre-LP stages to run).
        let mut mb = problem::builder::Builder::new();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let vars: Vec<_> = (0..nbin).map(|_| mb.add_binary().unwrap()).collect();
        for r in 0..nrows {
            let a = (r * 3) % nbin;
            let b = (a + 1) % nbin;
            let c = (a + 2) % nbin;
            mb.add_linear_domain(
                vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                    (vars.get(c).copied().unwrap(), 1),
                ],
                domain::Range::AtLeast(1),
                origin,
            )
            .unwrap();
        }
        // Conflicting parity on the first two columns undetected by simple root bounds until
        // local search/branching, wait: x0 + x1 >= 2 and x0 + x1 <= 0 would be detected by
        // root prop; use a 3-SAT style contradiction x0+x1<=1, x1+x2<=1, x0+x2<=1, x0+x1+x2>=2.
        let x0 = vars.first().copied().unwrap();
        let x1 = vars.get(1).copied().unwrap();
        let x2 = vars.get(2).copied().unwrap();
        mb.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), origin)
            .unwrap();
        mb.add_linear_domain(vec![(x1, 1), (x2, 1)], domain::Range::AtMost(1), origin)
            .unwrap();
        mb.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(1), origin)
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(2),
            origin,
        )
        .unwrap();
        mb.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1)),
            0,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mut pol = policy::MipPolicy::default();
        pol.search.before_lp_gate = gate_policy;
        pol.presolve.enabled = policy::Switch::Off;
        let ctx = level_ctx(prob, &pol);
        let out = execute_gate(&ctx, &pol, 1, false).expect("gate runs");
        assert!(out.best_candidate.is_none());
        let sched = replay_delta(&out.heur_delta);
        let fj = sched.account(milp_heur::RuleFamily::FeasibilityJump);
        assert!(
            fj.calls > 0 && fj.work_spent_sub_ticks > 0,
            "{nrows}x{nbin}: WalkRepair was starved (calls={}, spent={})",
            fj.calls,
            fj.work_spent_sub_ticks
        );
        let total_spent: u64 = milp_heur::RuleFamily::ALL
            .iter()
            .map(|r| sched.account(*r).work_spent_sub_ticks)
            .sum();
        assert!(
            total_spent
                <= gate_policy
                    .total_work_cap
                    .sub_ticks()
                    .saturating_add(clock::DetClock::SUB_TICKS_PER_TICK.saturating_mul(2))
        );
    }
}

#[test]
fn before_lp_gate_respects_ablation_disable_and_effort_scale() {
    use milp_model::ablation;

    let mut mb = problem::builder::Builder::new();
    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let vars: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
    let x0 = vars.first().copied().unwrap();
    let x1 = vars.get(1).copied().unwrap();
    let x2 = vars.get(2).copied().unwrap();
    mb.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x1, 1), (x2, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(2),
        origin,
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1)),
        0,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let mut pol = policy::MipPolicy::default();
    pol.presolve.enabled = policy::Switch::Off;
    let ctx = level_ctx(prob, &pol);

    let mut disabled = ablation::AblationOverrides::default();
    disabled.disable(ablation::ComponentId::Heur(ablation::HeurRuleId::Rounding));
    disabled.disable(ablation::ComponentId::Heur(
        ablation::HeurRuleId::FeasibilityJump,
    ));
    for workers in [1_u16, 4] {
        let execution = pool_execution(workers);
        let decision = before_lp::BeforeLpGate::decide(
            &pol.search.before_lp_gate,
            &pol.heur,
            &ctx.problems.kernel_model,
            false,
            usize::from(workers),
        );
        let mut g_clk = clock::GlobalClock::new(pol.execution.family_weights());
        let out = before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx: &ctx,
                mip_policy: &pol,
                execution: &execution,
                decision,
                exact_held: &[],
                ablation: &disabled,
                outer_cap_sub_ticks: None,
                cancel: None,
            },
            before_lp::BeforeLpMode::Full,
            &mut g_clk,
        )
        .expect("gate runs with disabled rules");
        let sched = replay_delta(&out.heur_delta);
        assert_eq!(sched.account(milp_heur::RuleFamily::Rounding).calls, 0);
        assert_eq!(
            sched.account(milp_heur::RuleFamily::FeasibilityJump).calls,
            0
        );
        assert!(sched.account(milp_heur::RuleFamily::LockFixing).calls > 0);
        assert_eq!(sched.account(milp_heur::RuleFamily::IntervalSweep).calls, 0);
    }

    let mut scaled = ablation::AblationOverrides::default();
    scaled.set_scale(
        ablation::ComponentId::Heur(ablation::HeurRuleId::FeasibilityJump),
        250,
    );
    let base_ablation = ablation::AblationOverrides::default();
    let decision = before_lp::BeforeLpGate::decide(
        &pol.search.before_lp_gate,
        &pol.heur,
        &ctx.problems.kernel_model,
        false,
        1,
    );
    let before_lp::GateDecision::Run(plan) = decision else {
        panic!("expected pre-LP plan");
    };
    let walk_plan = plan
        .stages
        .iter()
        .find(|s| s.stage == before_lp::PreLpStage::WalkRepair)
        .expect("walk plan");
    let run_walk = |ov: &ablation::AblationOverrides| {
        let mut g_clk = clock::GlobalClock::new(pol.execution.family_weights());
        let out = before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx: &ctx,
                mip_policy: &pol,
                execution: &exec::Execution::Inline,
                decision: before_lp::GateDecision::Run(before_lp::PreLpPlan {
                    stages: [*walk_plan; 4],
                    ..plan
                }),
                exact_held: &[],
                ablation: ov,
                outer_cap_sub_ticks: None,
                cancel: None,
            },
            before_lp::BeforeLpMode::Full,
            &mut g_clk,
        )
        .expect("walk gate ok");
        replay_delta(&out.heur_delta)
            .account(milp_heur::RuleFamily::FeasibilityJump)
            .work_spent_sub_ticks
    };
    let full_spent = run_walk(&base_ablation);
    let scaled_spent = run_walk(&scaled);
    let expected_budget = base_ablation
        .apply_to_budget(
            ablation::ComponentId::Heur(ablation::HeurRuleId::FeasibilityJump),
            walk_plan.job_budget_for_index(),
        )
        .max(1);
    assert!(expected_budget > 0);
    assert!(
        scaled_spent <= full_spent,
        "scaled walk spent ({scaled_spent}) must not exceed unscaled ({full_spent})"
    );
    assert_eq!(
        scaled_spent,
        run_walk(&scaled),
        "effort scaling must be deterministic"
    );
}

#[test]
fn early_only_skips_walk_repair_bounds_deferred_plan_and_is_prefix_deterministic() {
    let mut mb = problem::builder::Builder::new();
    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    let vars: Vec<_> = (0..24).map(|_| mb.add_binary().unwrap()).collect();
    for r in 0..32_usize {
        let a = (r * 3) % 24;
        let b = (a + 1) % 24;
        let c = (a + 2) % 24;
        mb.add_linear_domain(
            vec![
                (vars.get(a).copied().unwrap(), 1),
                (vars.get(b).copied().unwrap(), 1),
                (vars.get(c).copied().unwrap(), 1),
            ],
            domain::Range::AtLeast(1),
            origin,
        )
        .unwrap();
    }
    // Contradiction undetected by root bounds propagation so all early stages run.
    let x0 = vars.first().copied().unwrap();
    let x1 = vars.get(1).copied().unwrap();
    let x2 = vars.get(2).copied().unwrap();
    mb.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x1, 1), (x2, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(vec![(x0, 1), (x2, 1)], domain::Range::AtMost(1), origin)
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(2),
        origin,
    )
    .unwrap();
    mb.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1)),
        0,
        problem::objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let mut base_pol = policy::MipPolicy::default();
    base_pol.presolve.enabled = policy::Switch::Off;
    base_pol.search.before_lp_gate.total_work_cap = policy::DetBudget::from_ticks(64);
    let ctx = level_ctx(prob, &base_pol);
    let km = &ctx.problems.kernel_model;

    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut results = Vec::new();
    let mut walk_results = Vec::new();
    for budget in [
        Some(policy::DetBudget::from_sub_ticks(wu(100_000))),
        Some(policy::DetBudget::from_sub_ticks(wu(200_000))),
        None,
    ] {
        let mut pol = base_pol;
        pol.search.budgets.level_work_limit = budget;
        let decision =
            before_lp::BeforeLpGate::decide(&pol.search.before_lp_gate, &pol.heur, km, false, 1);
        let before_lp::GateDecision::Run(plan) = decision else {
            panic!("expected pre-LP plan");
        };
        let mut g_clk = clock::GlobalClock::new(pol.execution.family_weights());
        let out = before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx: &ctx,
                mip_policy: &pol,
                execution: &exec::Execution::Inline,
                decision,
                exact_held: &[],
                ablation: &milp_model::ablation::AblationOverrides::default(),
                outer_cap_sub_ticks: None,
                cancel: None,
            },
            before_lp::BeforeLpMode::EarlyOnly,
            &mut g_clk,
        )
        .expect("early_only ok");
        let sched = replay_delta(&out.heur_delta);
        assert_eq!(
            sched.account(milp_heur::RuleFamily::FeasibilityJump).calls,
            0,
            "EarlyOnly must defer WalkRepair (FeasibilityJump)"
        );
        assert!(out.best_candidate.is_none());
        let deferred = out.deferred_walk.expect("deferred walk must be returned");
        let spent = g_clk.cumulative_sub_ticks();
        assert!(
            spent.saturating_add(deferred.budget_sub_ticks())
                <= plan.total_cap_sub_ticks.saturating_add(wu(1)),
            "early spend ({spent}) + deferred walk ({}) exceeded plan total_cap ({})",
            deferred.budget_sub_ticks(),
            plan.total_cap_sub_ticks
        );
        results.push((spent, deferred, out.pre_lp_seed.clone()));

        // Verify deferred WalkRepair runs FeasibilityJump deterministically within the
        // model-local plan budget without peeking at remaining global work.
        let mut walk_clk = clock::GlobalClock::new(pol.execution.family_weights());
        let walk_out = before_lp::BeforeLpGate::execute_deferred_walk(
            before_lp::DeferredWalkExecRequest {
                ctx: &ctx,
                mip_policy: &pol,
                execution: &exec::Execution::Inline,
                deferred,
                root_prop: out.root_prop.as_ref(),
                pre_lp_seed: out.pre_lp_seed.as_deref(),
                exact_held: &[],
                ablation: &milp_model::ablation::AblationOverrides::default(),
                outer_cap_sub_ticks: None,
                cancel: None,
            },
            &mut walk_clk,
        )
        .expect("deferred walk ok");
        let walk_sched = replay_delta(&walk_out.heur_delta);
        assert!(
            walk_sched
                .account(milp_heur::RuleFamily::FeasibilityJump)
                .calls
                > 0,
            "deferred walk must invoke FeasibilityJump"
        );
        assert!(
            walk_clk.cumulative_sub_ticks()
                <= deferred.budget_sub_ticks().saturating_add(wu(4_096)),
            "deferred walk exceeded model-local budget"
        );
        assert!(walk_out.best_candidate.is_none());
        walk_results.push((walk_clk.cumulative_sub_ticks(), walk_out.pre_lp_seed));
    }
    assert_eq!(results.first(), results.get(1));
    assert_eq!(results.first(), results.get(2));
    assert_eq!(walk_results.first(), walk_results.get(1));
    assert_eq!(walk_results.first(), walk_results.get(2));

    // Each scope runs exactly its admitted rules, and one and four workers spend the same.
    let mut scope_spend = Vec::new();
    for scope in [
        before_lp::EarlyStageScope::All,
        before_lp::EarlyStageScope::CoreOnly,
    ] {
        for workers in [1_u16, 4] {
            let before_lp::GateDecision::Run(plan) = before_lp::BeforeLpGate::decide(
                &base_pol.search.before_lp_gate,
                &base_pol.heur,
                km,
                false,
                usize::from(workers),
            ) else {
                panic!("expected pre-LP plan");
            };
            let mut clk = clock::GlobalClock::new(base_pol.execution.family_weights());
            let out = before_lp::BeforeLpGate::execute_mode(
                before_lp::BeforeLpExecRequest {
                    ctx: &ctx,
                    mip_policy: &base_pol,
                    execution: &pool_execution(workers),
                    decision: before_lp::GateDecision::Run(before_lp::PreLpPlan {
                        early_scope: scope,
                        ..plan
                    }),
                    exact_held: &[],
                    ablation: &milp_model::ablation::AblationOverrides::default(),
                    outer_cap_sub_ticks: None,
                    cancel: None,
                },
                before_lp::BeforeLpMode::EarlyOnly,
                &mut clk,
            )
            .expect("scoped early_only ok");
            let sched = replay_delta(&out.heur_delta);
            for rule in before_lp::PreLpStage::BoxRepair
                .jobs()
                .iter()
                .chain(before_lp::PreLpStage::FixPropagate.jobs())
                .chain(before_lp::PreLpStage::Constructive.jobs())
            {
                assert_eq!(
                    sched.account(*rule).calls > 0,
                    scope.admits(*rule),
                    "{scope:?} w={workers} {rule:?}"
                );
            }
            scope_spend.push(clk.cumulative_sub_ticks());
        }
    }
    let [all_1, all_4, core_1, core_4] = scope_spend.as_slice() else {
        panic!("expected 4 scope spend entries, got {}", scope_spend.len());
    };
    assert_eq!(all_1, all_4);
    assert_eq!(core_1, core_4);
    assert!(core_1 < all_1, "skipped rules must release their work");

    // Zero outer cap must skip deferred WalkRepair without issuing any FeasibilityJump call.
    let zero_deferred = results.first().expect("result").1;
    let mut zero_clk = clock::GlobalClock::new(base_pol.execution.family_weights());
    let zero_out = before_lp::BeforeLpGate::execute_deferred_walk(
        before_lp::DeferredWalkExecRequest {
            ctx: &ctx,
            mip_policy: &base_pol,
            execution: &exec::Execution::Inline,
            deferred: zero_deferred,
            root_prop: None,
            pre_lp_seed: None,
            exact_held: &[],
            ablation: &milp_model::ablation::AblationOverrides::default(),
            outer_cap_sub_ticks: Some(0),
            cancel: None,
        },
        &mut zero_clk,
    )
    .expect("zero-cap deferred walk ok");
    assert_eq!(zero_clk.cumulative_sub_ticks(), 0);
    assert!(zero_out.best_candidate.is_none());
    assert_eq!(
        replay_delta(&zero_out.heur_delta)
            .account(milp_heur::RuleFamily::FeasibilityJump)
            .calls,
        0
    );

    // When EarlyOnly stops on a global work limit mid-stage, it must return deferred_walk=None
    // so unspent early-stage budget is never leaked to WalkRepair across resume slices.
    let mut tight_pol = base_pol;
    tight_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(wu(1)));
    let tight_decision = before_lp::BeforeLpGate::decide(
        &tight_pol.search.before_lp_gate,
        &tight_pol.heur,
        km,
        false,
        1,
    );
    let mut tight_clk = clock::GlobalClock::new(tight_pol.execution.family_weights());
    let tight_out = before_lp::BeforeLpGate::execute_mode(
        before_lp::BeforeLpExecRequest {
            ctx: &ctx,
            mip_policy: &tight_pol,
            execution: &exec::Execution::Inline,
            decision: tight_decision,
            exact_held: &[],
            ablation: &milp_model::ablation::AblationOverrides::default(),
            outer_cap_sub_ticks: None,
            cancel: None,
        },
        before_lp::BeforeLpMode::EarlyOnly,
        &mut tight_clk,
    )
    .expect("tight early_only ok");
    assert!(
        tight_out.deferred_walk.is_none(),
        "global limit stop during EarlyOnly must not emit deferred_walk"
    );

    // When an early stage finds an incumbent, `deferred_walk` must be None.
    let easy_prob = build_cond_card_cover_level0_problem(60, 24, 2, 1);
    let easy_ctx = level_ctx(easy_prob, &base_pol);
    let easy_decision = before_lp::BeforeLpGate::decide(
        &base_pol.search.before_lp_gate,
        &base_pol.heur,
        &easy_ctx.problems.kernel_model,
        false,
        1,
    );
    let mut g_clk = clock::GlobalClock::new(base_pol.execution.family_weights());
    let easy_out = before_lp::BeforeLpGate::execute_mode(
        before_lp::BeforeLpExecRequest {
            ctx: &easy_ctx,
            mip_policy: &base_pol,
            execution: &exec::Execution::Inline,
            decision: easy_decision,
            exact_held: &[],
            ablation: &milp_model::ablation::AblationOverrides::default(),
            outer_cap_sub_ticks: None,
            cancel: None,
        },
        before_lp::BeforeLpMode::EarlyOnly,
        &mut g_clk,
    )
    .expect("easy early_only ok");
    assert!(
        easy_out.best_candidate.is_some(),
        "expected EarlyOnly to find an incumbent on the easy cover model"
    );
    assert!(
        easy_out.deferred_walk.is_none(),
        "found early incumbent must suppress deferred walk"
    );
}

// A race inside another epoch's worker, or on an inline solve, starts no threads of its own.
#[test]
fn a_race_never_runs_wider_than_the_execution_it_is_part_of() {
    let width = |execution: &exec::Execution, workers| {
        before_lp::stage::race_executor(execution, workers).unwrap()
    };
    let eight = exec::Execution::Dedicated(exec::WorkerCount::new(8).unwrap());

    assert!(matches!(
        width(&exec::Execution::Inline, 4),
        exec::Execution::Inline
    ));
    assert!(matches!(
        width(&eight, 4),
        exec::Execution::Dedicated(count) if count.get() == 4
    ));
    assert!(matches!(width(&eight, 1), exec::Execution::Inline));

    let nested = eight
        .execute_epoch(eight.next_solve_id(), None, |_| {
            let inner = exec::Execution::Dedicated(exec::WorkerCount::new(8).unwrap());
            before_lp::stage::race_executor(&inner, 4)
                .is_ok_and(|race| matches!(race, exec::Execution::Inline))
        })
        .unwrap();
    assert_eq!(nested, vec![true; 8]);
}
