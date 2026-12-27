//! Unit and parametric continuity tests for integral-node evaluation, fast paths, and subtree-closure guards.

use std::sync::Arc;

use milp_core::domain;
use milp_core::problem::{builder, constraint, objective};
use milp_core::space::node as space_node;
use milp_exact::number;

use crate::branch::eval::{self, integral};
use crate::branch::{state, store, trail};

/// Mixed model with `n` independent blocks `x_i + 2 y_i >= 3`, `x_i` binary, `y_i` in
/// `[0, 10]`, minimizing `2 x_i + y_i`: the LP optimum `x_i = 0, y_i = 3/2` is integral on
/// the binaries while every continuous column is fractional.
fn mixed_integral_ladder(n: usize) -> Arc<milp_core::problem::Problem> {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    for _ in 0..n {
        let x = mb.add_binary().unwrap();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        obj.push((x, 2));
        obj.push((y, 1));
    }
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();

    Arc::new(mb.build().unwrap())
}

struct IntegralNodeRun {
    accepted: Option<crate::branch::state::IncumbentState>,
    paused_without_resume: bool,
    charged_sub_ticks: u64,
    engine_ops: u64,
    lp_pivots: u64,
}

fn run_integral_node(n: usize) -> IntegralNodeRun {
    run_integral_node_on(&mixed_integral_ladder(n))
}

fn run_integral_node_on(prob: &Arc<milp_core::problem::Problem>) -> IntegralNodeRun {
    run_integral_node_with(prob, milp_model::policy::LpBridgePolicy::default())
}

/// Runs integral-node evaluation with the node LP under the default policy and the
/// evaluation request (which sizes the reduced exact completion) under `request_policy`.
fn run_integral_node_with(
    prob: &Arc<milp_core::problem::Problem>,
    request_policy: milp_model::policy::LpBridgePolicy,
) -> IntegralNodeRun {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let prob = Arc::clone(prob);
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&ctx.problems.kernel_model, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let primals = match lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap()
    {
        session::LpOutcome::Optimal { primal, .. } => primal,
        other => panic!("expected optimal node LP, got {other:?}"),
    };
    let node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
    let br_trail = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let mut alloc = store::NodeAllocator::new(0, 2);
    let req = eval::IntegralNodeRequest {
        ctx: &ctx,
        node: &node,
        lp_policy: request_policy,
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        node_lower: None,
        own_lower_proven: eval::LeafClosureProof::Proven,
        objective_approx: 0.0,
        cancel: None,
    };

    let spent_before = clk.spent_sub_ticks();
    let engine_before = clk.family_count(clock::CounterFamily::Engine);
    let pivots_before = lp.counters().pivots;
    let disp = eval::evaluate_integral_node(
        req, &primals, &br_trail, &mut lp, None, &mut alloc, &mut clk,
    )
    .unwrap();
    let paused_without_resume = matches!(
        disp,
        eval::IntegralNodeDisposition::Paused {
            cancelled: false,
            resume_basis: None,
        }
    );
    let accepted = match disp {
        eval::IntegralNodeDisposition::Accepted { incumbent, .. } => Some(*incumbent),
        _ => None,
    };

    IntegralNodeRun {
        accepted,
        paused_without_resume,
        charged_sub_ticks: clk.spent_sub_ticks().saturating_sub(spent_before),
        engine_ops: clk
            .family_count(clock::CounterFamily::Engine)
            .saturating_sub(engine_before),
        lp_pivots: lp.counters().pivots.saturating_sub(pivots_before),
    }
}

#[test]
fn integral_node_with_continuous_columns_is_accepted_from_node_lp_without_completion_solve() {
    let run = run_integral_node(6);
    let inc = run
        .accepted
        .expect("LP-integral node must be accepted from its own basis vertex");
    assert!(inc.exact_proven);
    let half_three = number::Rational::new(3, 2).unwrap();
    for (slot, q) in inc.candidate.rational_values.iter().enumerate() {
        if slot % 2 == 0 {
            assert_eq!(q, &number::Rational::from(0_i128));
        } else {
            assert_eq!(q, &half_three);
        }
    }
    // No simplex work: neither engine operations nor pivots happen during acceptance.
    assert_eq!(run.engine_ops, 0);
    assert_eq!(run.lp_pivots, 0);
    // Reconstruction, verification, and postsolve checks are all charged.
    assert!(run.charged_sub_ticks > 0);
}

#[test]
fn integral_node_acceptance_charge_grows_linearly_across_size_ladder() {
    let sizes = [8_usize, 16, 32, 64];
    let mut charges = Vec::new();
    for &n in &sizes {
        let run = run_integral_node(n);
        assert!(run.accepted.is_some(), "size {n} must be accepted");
        assert_eq!(
            run.engine_ops, 0,
            "size {n} must not run a completion solve"
        );
        assert!(run.charged_sub_ticks > 0);
        charges.push(run.charged_sub_ticks);
    }
    // Doubling the model roughly doubles the charge: no cliffs, no quadratic setup.
    for pair in charges.windows(2) {
        let [small, large] = pair else {
            continue;
        };
        // Ratio in [1.6, 2.5], compared in integers to avoid lossy casts.
        let large10 = large.saturating_mul(10);
        assert!(
            large10 >= small.saturating_mul(16) && large10 <= small.saturating_mul(25),
            "charge ratio {large}/{small} out of the linear band for {charges:?}"
        );
    }
    // Repeatable to the sub-tick.
    let again: Vec<u64> = sizes
        .iter()
        .map(|&n| run_integral_node(n).charged_sub_ticks)
        .collect();
    assert_eq!(again, charges);
}

#[test]
fn integral_node_violating_continuous_indicator_payload_completes_through_reduced_rows() {
    // x binary, y in [0, 10], indicator x = 1 => y >= 5, minimize y - x. The LP relaxes the
    // indicator, so its integral optimum x = 1, y = 0 violates the payload; the node must
    // still be accepted with the completed y = 5 rather than rejected.
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    let y = mb.add_continuous(0_i64, 10_i64).unwrap();
    mb.add_indicator(
        x,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(y, 1_i64)],
        milp_core::problem::scalar::LinearRange::ge(5_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, -1), (y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());

    let run = run_integral_node_on(&prob);
    let inc = run
        .accepted
        .expect("indicator payload must be completed, not rejected");
    assert_eq!(
        inc.candidate.rational_values,
        vec![
            number::Rational::from(1_i128),
            number::Rational::from(5_i128)
        ]
    );
    assert!(run.charged_sub_ticks > 0);
}

#[test]
fn integral_node_with_undecided_indicator_completion_pauses_instead_of_rejecting() {
    // Same indicator model as above, but the reduced exact completion only gets a single
    // pivot, so it stays undecided. An undecided completion proves nothing about the
    // subtree: the node must pause (so the worker splits or revisits it), never be rejected,
    // because rejection with no branchable column would close a subtree holding the optimum.
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    let y = mb.add_continuous(0_i64, 10_i64).unwrap();
    mb.add_indicator(
        x,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(y, 1_i64)],
        milp_core::problem::scalar::LinearRange::ge(5_i64),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, -1), (y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let mut starved = milp_model::policy::LpBridgePolicy::default();
    starved.node_work_cap = milp_model::policy::DetBudget::ZERO;

    let run = run_integral_node_with(&prob, starved);
    assert!(run.accepted.is_none());
    assert!(run.paused_without_resume);
    assert!(run.charged_sub_ticks > 0);
}

#[test]
fn integral_node_early_cutoff_and_pure_int_fastpath() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut pure_dom_ticks = Vec::new();
    let mut mixed_dom_ticks = Vec::new();

    for n in [20_usize, 200, 1000] {
        // Part 1: Pure-integer model (`n` integer variables, 0 continuous variables).
        let mut mb_pure = builder::Builder::new();
        let mut pure_cols = Vec::with_capacity(n);
        for _ in 0..n {
            pure_cols.push(
                mb_pure
                    .add_column(
                        column::Column::bounded(0, 1, column::Integrality::Integer).unwrap(),
                    )
                    .unwrap(),
            );
        }
        let sum_terms: Vec<(column::Id, i64)> = pure_cols.iter().map(|&c| (c, 1)).collect();
        mb_pure
            .add_linear_domain(
                sum_terms,
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let obj_terms: Vec<(column::Id, i64)> = pure_cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
            .collect();
        mb_pure
            .add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let pure_prob = Arc::new(mb_pure.build().unwrap());
        let pure_bundle = state::ProblemBundle::unreduced(Arc::clone(&pure_prob)).unwrap();
        let pure_ctx = state::LevelContext::new(pure_bundle, 0, None).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut pure_lp =
            session::LpSession::from_kernel_model(&pure_ctx.problems.kernel_model, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let pure_primals = match pure_lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        {
            session::LpOutcome::Optimal { primal, .. } => primal,
            other => panic!("n={n}: expected optimal pure LP, got {other:?}"),
        };
        let pure_node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        let pure_trail = crate::branch::test_helpers::trail_from_problem(&pure_prob).unwrap();
        let mut alloc = store::NodeAllocator::new(0, 2);

        // Improving pure-int node produces exact proven incumbent with 0 LP resolves.
        let solves_before = pure_lp.counters().solves;
        let disp_acc = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &pure_ctx,
                node: &pure_node,
                lp_policy: lp_pol,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: 1.0,
                cancel: None,
            },
            &pure_primals,
            &pure_trail,
            &mut pure_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        let inc = match disp_acc {
            eval::IntegralNodeDisposition::Accepted { incumbent, .. } => *incumbent,
            other => panic!("n={n}: expected Accepted pure incumbent, got {other:?}"),
        };
        assert!(inc.exact_proven);
        assert_eq!(inc.candidate.active_value, number::Rational::from(1_i128));
        assert_eq!(pure_lp.counters().solves, solves_before);

        // Unfixed dominated pure-int node rejects the point without closing the subtree (0 LP resolves).
        let inc_bound = number::Rational::from(1_i128);
        let solves_dom_before = pure_lp.counters().solves;
        let t0 = clk.spent_sub_ticks();
        let disp_dom = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &pure_ctx,
                node: &pure_node,
                lp_policy: lp_pol,
                incumbent_bound: Some(&inc_bound),
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: 1.0,
                cancel: None,
            },
            &pure_primals,
            &pure_trail,
            &mut pure_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        let dt_pure = clk.spent_sub_ticks().saturating_sub(t0);
        assert!(
            matches!(disp_dom, eval::IntegralNodeDisposition::Rejected),
            "n={n}: unfixed dominated pure-int candidate must return Rejected, got {disp_dom:?}"
        );
        assert_eq!(pure_lp.counters().solves, solves_dom_before);
        pure_dom_ticks.push(dt_pure);

        // Fixing all integer columns on the trail enables safe pure-int CutoffRejected.
        let mut pure_fixed_trail = pure_trail.clone();
        for (idx, &col_id) in pure_cols.iter().enumerate() {
            let val = pure_primals
                .get(idx)
                .copied()
                .and_then(integral::rounded_f64_to_i64)
                .unwrap_or(0);
            pure_fixed_trail
                .tighten(
                    col_id,
                    domain::Side::Lower,
                    val,
                    milp_model::kernel::trail::TrailReason::Decision,
                    trail::BoxOrigin::Exact,
                    false,
                )
                .unwrap();
            pure_fixed_trail
                .tighten(
                    col_id,
                    domain::Side::Upper,
                    val,
                    milp_model::kernel::trail::TrailReason::Decision,
                    trail::BoxOrigin::Exact,
                    false,
                )
                .unwrap();
        }
        let disp_dom_fixed = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &pure_ctx,
                node: &pure_node,
                lp_policy: lp_pol,
                incumbent_bound: Some(&inc_bound),
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: 1.0,
                cancel: None,
            },
            &pure_primals,
            &pure_fixed_trail,
            &mut pure_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        assert!(
            matches!(
                disp_dom_fixed,
                eval::IntegralNodeDisposition::CutoffRejected { .. }
            ),
            "n={n}: fixed dominated pure-int trail must return CutoffRejected, got {disp_dom_fixed:?}"
        );
        assert_eq!(pure_lp.counters().solves, solves_dom_before);

        // Part 2: Mixed-integer model (`half` integer + `half` continuous variables).
        let half = n / 2;
        let mut mb_mix = builder::Builder::new();
        let mut int_cols = Vec::with_capacity(half);
        let mut cont_cols = Vec::with_capacity(half);
        for _ in 0..half {
            int_cols.push(
                mb_mix
                    .add_column(
                        column::Column::bounded(0, 1, column::Integrality::Integer).unwrap(),
                    )
                    .unwrap(),
            );
        }
        for _ in 0..half {
            cont_cols.push(
                mb_mix
                    .add_column(
                        column::Column::bounded(1, 3, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap(),
            );
        }
        let int_sum: Vec<(column::Id, i64)> = int_cols.iter().map(|&c| (c, 1)).collect();
        mb_mix
            .add_linear_domain(
                int_sum,
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let Some(&i0) = int_cols.first() else {
            panic!("missing int col");
        };
        let Some(&c0) = cont_cols.first() else {
            panic!("missing cont col");
        };
        mb_mix
            .add_linear_domain(
                vec![(i0, 1), (c0, 1)],
                domain::Range::AtLeast(2),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
        let mut mix_obj: Vec<(column::Id, i64)> = int_cols.iter().map(|&c| (c, 5_i64)).collect();
        mix_obj.extend(cont_cols.iter().map(|&c| (c, 1_i64)));
        mb_mix
            .add_level(
                objective::Sense::Minimize,
                mix_obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let mix_prob = Arc::new(mb_mix.build().unwrap());
        let mix_bundle = state::ProblemBundle::unreduced(Arc::clone(&mix_prob)).unwrap();
        let mix_ctx = state::LevelContext::new(mix_bundle, 0, None).unwrap();
        let mut mix_lp =
            session::LpSession::from_kernel_model(&mix_ctx.problems.kernel_model, lp_pol).unwrap();
        let mix_primals = match mix_lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        {
            session::LpOutcome::Optimal { primal, .. } => primal,
            other => panic!("n={n}: expected optimal mixed LP, got {other:?}"),
        };
        let mix_node = store::StoredNode::root(space_node::NodeId::new(0, 2), 0);
        let mix_trail = crate::branch::test_helpers::trail_from_problem(&mix_prob).unwrap();

        // Improving mixed-int node accepts exact rational incumbent cleanly.
        let mix_acc = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &mix_ctx,
                node: &mix_node,
                lp_policy: lp_pol,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: (5 + half) as f64,
                cancel: None,
            },
            &mix_primals,
            &mix_trail,
            &mut mix_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        assert!(
            matches!(
                mix_acc,
                eval::IntegralNodeDisposition::Accepted { incumbent, .. }
                    if incumbent.exact_proven
            ),
            "n={n}: expected Accepted mixed incumbent"
        );

        // Unfixed mixed-int partial-bound domination rejects point (0 solves, 0 pivots).
        let mix_bound = number::Rational::from(i128::try_from(4 + half).unwrap_or(0));
        let mix_solves_before = mix_lp.counters().solves;
        let mix_pivots_before = mix_lp.counters().pivots;
        let t_mix = clk.spent_sub_ticks();
        let mix_dom = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &mix_ctx,
                node: &mix_node,
                lp_policy: lp_pol,
                incumbent_bound: Some(&mix_bound),
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: (5 + half) as f64,
                cancel: None,
            },
            &mix_primals,
            &mix_trail,
            &mut mix_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        let dt_mix = clk.spent_sub_ticks().saturating_sub(t_mix);
        assert!(
            matches!(mix_dom, eval::IntegralNodeDisposition::Rejected),
            "n={n}: unfixed partial-bound mixed candidate must return Rejected, got {mix_dom:?}"
        );
        assert_eq!(mix_lp.counters().solves, mix_solves_before);
        assert_eq!(mix_lp.counters().pivots, mix_pivots_before);
        mixed_dom_ticks.push(dt_mix);

        // Fixed mixed-int trail closes cleanly via partial-bound CutoffRejected (0 solves, 0 pivots).
        let mut mix_fixed_trail = mix_trail.clone();
        for &id in &int_cols {
            let val = mix_primals
                .get(id.slot())
                .copied()
                .and_then(integral::rounded_f64_to_i64)
                .unwrap_or(0);
            mix_fixed_trail
                .tighten(
                    id,
                    domain::Side::Lower,
                    val,
                    milp_model::kernel::trail::TrailReason::Decision,
                    trail::BoxOrigin::Exact,
                    false,
                )
                .unwrap();
            mix_fixed_trail
                .tighten(
                    id,
                    domain::Side::Upper,
                    val,
                    milp_model::kernel::trail::TrailReason::Decision,
                    trail::BoxOrigin::Exact,
                    false,
                )
                .unwrap();
        }
        let mix_dom_fixed = eval::evaluate_integral_node(
            eval::IntegralNodeRequest {
                ctx: &mix_ctx,
                node: &mix_node,
                lp_policy: lp_pol,
                incumbent_bound: Some(&mix_bound),
                incumbent_rank: None,
                held_limits: &[],
                node_lower: None,
                own_lower_proven: eval::LeafClosureProof::Unproved,
                objective_approx: (5 + half) as f64,
                cancel: None,
            },
            &mix_primals,
            &mix_fixed_trail,
            &mut mix_lp,
            None,
            &mut alloc,
            &mut clk,
        )
        .unwrap();
        assert!(
            matches!(
                mix_dom_fixed,
                eval::IntegralNodeDisposition::CutoffRejected { .. }
            ),
            "n={n}: fixed partial-bound mixed trail must return CutoffRejected, got {mix_dom_fixed:?}"
        );
        assert_eq!(mix_lp.counters().solves, mix_solves_before);
        assert_eq!(mix_lp.counters().pivots, mix_pivots_before);

        // Direct working completion with `CompletionCutoff` exits early as cutoff-dominated.
        let fixed: Vec<(column::Id, i64)> = int_cols
            .iter()
            .map(|&id| {
                let v = mix_primals
                    .get(id.slot())
                    .copied()
                    .and_then(integral::rounded_f64_to_i64)
                    .unwrap_or(0);
                (id, v)
            })
            .collect();
        let cut = milp_model::lp_bridge::completion_working::CompletionCutoff {
            lp_cutoff: mix_ctx.objective.safe_lp_cutoff(&mix_prob, &mix_bound),
            canonical_bound: &mix_bound,
            offset: mix_ctx.objective.offset,
            ties_prune: true,
        };
        let done = milp_model::lp_bridge::completion_working::complete_on_working_lp_with_cutoff(
            &mut mix_lp,
            &mix_ctx.problems.kernel_model,
            &fixed,
            milp_model::lp_bridge::completion_working::WorkingCompletionOptions {
                work: lp_pol.node_work_cap,
                warm: None,
                cutoff: Some(&cut),
            },
            None,
            &mut clk,
        )
        .unwrap();
        assert!(done.cutoff_dominated, "n={n}: expected cutoff_dominated");
    }

    for pair in pure_dom_ticks.windows(2) {
        if let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) {
            assert!(b >= a, "pure_dom_ticks must grow monotonically: {a} -> {b}");
        }
    }
    for pair in mixed_dom_ticks.windows(2) {
        if let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) {
            assert!(
                b >= a,
                "mixed_dom_ticks must grow monotonically: {a} -> {b}"
            );
        }
    }
}

#[test]
fn integral_node_rounded_unfixed_held_limits_and_rank_ties_guard() {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::problem::{builder, column, objective};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    // 1. Rounded near-integer primal on an unfixed binary [0, 1] must return `Rejected`
    //    (allowing branching to `x = 0`), never `CutoffRejected`.
    let mut mb_round = builder::Builder::new();
    let x = mb_round
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let y = mb_round
        .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_round
        .add_level(
            objective::Sense::Minimize,
            vec![(x, 10), (y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let round_prob = Arc::new(mb_round.build().unwrap());
    let round_bundle = state::ProblemBundle::unreduced(Arc::clone(&round_prob)).unwrap();
    let round_ctx = state::LevelContext::new(round_bundle, 0, None).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut round_lp =
        session::LpSession::from_kernel_model(&round_ctx.problems.kernel_model, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let round_node = store::StoredNode::root(space_node::NodeId::new(0, 10), 0);
    let round_trail = crate::branch::test_helpers::trail_from_problem(&round_prob).unwrap();
    let mut alloc = store::NodeAllocator::new(0, 2);
    let inc_5 = number::Rational::from(5_i128);
    let node_lb_0 = number::Rational::from(0_i128);
    let disp_unfixed = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &round_ctx,
            node: &round_node,
            lp_policy: lp_pol,
            incumbent_bound: Some(&inc_5),
            incumbent_rank: None,
            held_limits: &[],
            node_lower: Some(&node_lb_0),
            own_lower_proven: eval::LeafClosureProof::Unproved,
            objective_approx: 9.999999,
            cancel: None,
        },
        &[0.9999999, 0.0],
        &round_trail,
        &mut round_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(disp_unfixed, eval::IntegralNodeDisposition::Rejected),
        "unfixed binary rounding 0.9999999 -> 1 must not close subtree: got {disp_unfixed:?}"
    );

    // 2. Non-empty `held_limits` on pure-int must bypass the pure-int fast path and run full
    //    multi-level verification.
    let mut mb_multi = builder::Builder::new();
    let z0 = mb_multi
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let z1 = mb_multi
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    mb_multi
        .add_level(
            objective::Sense::Minimize,
            vec![(z0, 10)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    mb_multi
        .add_level(
            objective::Sense::Minimize,
            vec![(z1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let multi_prob = Arc::new(mb_multi.build().unwrap());
    let multi_bundle = state::ProblemBundle::unreduced(Arc::clone(&multi_prob)).unwrap();
    let multi_ctx = state::LevelContext::new(multi_bundle, 1, None).unwrap();
    let mut multi_lp =
        session::LpSession::from_kernel_model(&multi_ctx.problems.kernel_model, lp_pol).unwrap();
    let multi_node = store::StoredNode::root(space_node::NodeId::new(0, 11), 0);
    let mut multi_trail = crate::branch::test_helpers::trail_from_problem(&multi_prob).unwrap();
    for &(cid, val) in &[(z0, 1_i64), (z1, 1_i64)] {
        multi_trail
            .tighten(
                cid,
                domain::Side::Lower,
                val,
                milp_model::kernel::trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
        multi_trail
            .tighten(
                cid,
                domain::Side::Upper,
                val,
                milp_model::kernel::trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                false,
            )
            .unwrap();
    }
    let held_zero = [number::Rational::from(0_i128)];
    let inc_level1 = number::Rational::from(0_i128);
    // z0=1 violates held_limits[0]=0, so CandidateEvaluator must return Rejected (held limit),
    // rather than fast-pathing to CutoffRejected on level-1 objective.
    let disp_held = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &multi_ctx,
            node: &multi_node,
            lp_policy: lp_pol,
            incumbent_bound: Some(&inc_level1),
            incumbent_rank: None,
            held_limits: &held_zero,
            node_lower: None,
            own_lower_proven: eval::LeafClosureProof::Unproved,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 1.0],
        &multi_trail,
        &mut multi_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(disp_held, eval::IntegralNodeDisposition::Rejected),
        "held_limits violation must bypass pure-int cutoff fast path and return Rejected: got {disp_held:?}"
    );

    // 3. When `incumbent_rank.is_some()` on mixed-int LP completion, tie-tightening (`inc - 1`)
    //    must stay disabled so a tying active objective is accepted instead of falsely cutoff.
    let mut mb_tie = builder::Builder::new();
    let bx = mb_tie
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let cy = mb_tie
        .add_column(column::Column::bounded(1, 3, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_tie
        .add_level(
            objective::Sense::Minimize,
            vec![(bx, 5), (cy, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    mb_tie
        .add_level(
            objective::Sense::Minimize,
            vec![(cy, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let tie_prob = Arc::new(mb_tie.build().unwrap());
    let tie_bundle = state::ProblemBundle::unreduced(Arc::clone(&tie_prob)).unwrap();
    let tie_ctx = state::LevelContext::new(tie_bundle, 0, None).unwrap();
    let mut tie_lp =
        session::LpSession::from_kernel_model(&tie_ctx.problems.kernel_model, lp_pol).unwrap();
    assert_eq!(
        tie_lp.tighten_column(bx, domain::Side::Lower, 1).unwrap(),
        milp_simplex::bound::Tightened::Applied,
    );
    let tie_node = store::StoredNode::root(space_node::NodeId::new(0, 12), 0);
    let mut tie_trail = crate::branch::test_helpers::trail_from_problem(&tie_prob).unwrap();
    tie_trail
        .tighten(
            bx,
            domain::Side::Lower,
            1,
            milp_model::kernel::trail::TrailReason::Decision,
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let tie_bound = number::Rational::from(6_i128);
    let tie_rank = milp_core::space::Rank::new(vec![6_i128, 3_i128], Vec::new());
    // Pass slightly inexact continuous component so completion re-solves on the working LP
    // under `CompletionCutoff`; with `incumbent_rank.is_some()`, `lp_cutoff` remains 6
    // rather than 5, allowing the tying completion `(x=1, y=1, obj=6)` to succeed.
    let disp_tie = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &tie_ctx,
            node: &tie_node,
            lp_policy: lp_pol,
            incumbent_bound: Some(&tie_bound),
            incumbent_rank: Some(&tie_rank),
            held_limits: &[],
            node_lower: None,
            own_lower_proven: eval::LeafClosureProof::Unproved,
            objective_approx: 6.0,
            cancel: None,
        },
        &[1.0, 2.0],
        &tie_trail,
        &mut tie_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(disp_tie, eval::IntegralNodeDisposition::Accepted { .. }),
        "incumbent_rank tie must not be pruned by tightened lp_cutoff: got {disp_tie:?}"
    );
}

#[test]
fn fallback_branch_rejected_integral_picks_largest_tiny_fractionality() {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let x0 = mb.add_binary().unwrap();
    let x1 = mb.add_binary().unwrap();
    let x2 = mb.add_binary().unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2), (x2, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&ctx.problems.kernel_model, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let _ = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap();
    let node = store::StoredNode::root(space_node::NodeId::new(0, 20), 0);
    let br_trail = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let mut alloc = store::NodeAllocator::new(0, 2);
    let req = eval::IntegralNodeRequest {
        ctx: &ctx,
        node: &node,
        lp_policy: lp_pol,
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        node_lower: None,
        own_lower_proven: eval::LeafClosureProof::Proven,
        objective_approx: 0.0,
        cancel: None,
    };

    // x0 is exact 0.0, x1 has 1e-8 residual, x2 has larger 5e-7 residual: must branch on x2.
    let (step, children) = eval::fallback_branch_rejected_integral(
        req,
        &[0.0, 1e-8, 5e-7],
        &br_trail,
        &mut lp,
        &mut alloc,
        &mut clk,
    )
    .expect("fallback branch")
    .expect("fallback branch children");
    assert_eq!(children.len(), 2);
    assert_eq!(step.selected_col, x2);
}

#[test]
fn fallback_branch_fails_loudly_when_an_indicator_literal_has_no_column() {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let build = |with_indicator: bool| {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        if with_indicator {
            let lit = mb.add_binary().unwrap();
            mb.add_indicator(
                lit,
                constraint::ActiveOn::One,
                constraint::IndicatorMode::If,
                vec![(x, 1_i64)],
                milp_core::problem::scalar::LinearRange::ge(1_i64),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        state::ProblemBundle::unreduced(Arc::new(mb.build().unwrap())).unwrap()
    };
    // The kernel model carries an indicator on a second column the problem does not have.
    let mut bundle = build(false);
    bundle.kernel_model = build(true).kernel_model;
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&ctx.problems.problem, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let node = store::StoredNode::root(space_node::NodeId::new(0, 21), 0);
    let br_trail = crate::branch::test_helpers::trail_from_problem(&ctx.problems.problem).unwrap();
    let mut alloc = store::NodeAllocator::new(0, 2);
    let req = eval::IntegralNodeRequest {
        ctx: &ctx,
        node: &node,
        lp_policy: lp_pol,
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        node_lower: None,
        own_lower_proven: eval::LeafClosureProof::Proven,
        objective_approx: 0.0,
        cancel: None,
    };

    let err = eval::fallback_branch_rejected_integral(
        req,
        &[0.0],
        &br_trail,
        &mut lp,
        &mut alloc,
        &mut clk,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        crate::branch::BranchError::Invariant(e)
            if e.at() == "eval::integral::fallback::indicator_literal"
    ));
}

#[test]
fn confirm_leaf_closure_requires_strict_bound_when_ties_or_later_levels_remain_open() {
    use milp_core::clock;
    use milp_core::problem::column;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let lp_pol = policy::LpBridgePolicy::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // 1. Accepted path with non-empty `prob.tie()` and `node_lower == inc`: must stay Unproved;
    //    when `node_lower > inc` (strict), confirms `LeafClosureProof::Proven`.
    let mut mb_tie = builder::Builder::new();
    let tx = mb_tie
        .add_column(column::Column::bounded(1, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let ty = mb_tie
        .add_column(column::Column::bounded(0, 2, column::Integrality::Integer).unwrap())
        .unwrap();
    mb_tie
        .add_level(
            objective::Sense::Minimize,
            vec![(tx, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    mb_tie
        .tie(milp_core::problem::metadata::TieEntry::new(
            milp_core::problem::metadata::TieCoordinate::new(0),
            ty,
            1,
        ))
        .unwrap();
    let tie_prob = Arc::new(mb_tie.build().unwrap());
    let tie_bundle = state::ProblemBundle::unreduced(Arc::clone(&tie_prob)).unwrap();
    let tie_ctx = state::LevelContext::new(tie_bundle, 0, None).unwrap();
    let mut tie_lp =
        session::LpSession::from_kernel_model(&tie_ctx.problems.kernel_model, lp_pol).unwrap();
    let tie_node = store::StoredNode::root(space_node::NodeId::new(0, 30), 0);
    let tie_trail = crate::branch::test_helpers::trail_from_problem(&tie_prob).unwrap();
    let mut alloc = store::NodeAllocator::new(0, 2);
    let lb_1 = number::Rational::from(1_i128);
    let lb_2 = number::Rational::from(2_i128);
    let disp_tie = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &tie_ctx,
            node: &tie_node,
            lp_policy: lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: Some(&lb_1),
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 0.0],
        &tie_trail,
        &mut tie_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(
            disp_tie,
            eval::IntegralNodeDisposition::Accepted {
                closure_proof: eval::LeafClosureProof::Unproved,
                ..
            }
        ),
        "non-empty tie() with matching lower bound must leave leaf closure Unproved: got {disp_tie:?}"
    );
    let disp_tie_strict = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &tie_ctx,
            node: &tie_node,
            lp_policy: lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: Some(&lb_2),
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 0.0],
        &tie_trail,
        &mut tie_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(
            disp_tie_strict,
            eval::IntegralNodeDisposition::Accepted {
                closure_proof: eval::LeafClosureProof::Proven,
                ..
            }
        ),
        "non-empty tie() with strictly larger lower bound must be Proven: got {disp_tie_strict:?}"
    );

    // 2. `Position::Earlier` with empty `prob.tie()` and `incumbent_rank: None`:
    //    `node_lower == inc` proves active-level optimality (`LeafClosureProof::Proven`)
    //    because later lex levels run in subsequent passes after installing the hold.
    let mut mb_ctrl = builder::Builder::new();
    let cx = mb_ctrl
        .add_column(column::Column::bounded(1, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let cy = mb_ctrl
        .add_column(column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_ctrl
        .add_level(
            objective::Sense::Minimize,
            vec![(cx, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    mb_ctrl
        .add_level(
            objective::Sense::Minimize,
            vec![(cy, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let ctrl_prob = Arc::new(mb_ctrl.build().unwrap());
    let ctrl_bundle = state::ProblemBundle::unreduced(Arc::clone(&ctrl_prob)).unwrap();
    let ctrl_ctx = state::LevelContext::new(ctrl_bundle, 0, None).unwrap();
    let mut ctrl_lp =
        session::LpSession::from_kernel_model(&ctrl_ctx.problems.kernel_model, lp_pol).unwrap();
    let ctrl_node = store::StoredNode::root(space_node::NodeId::new(0, 32), 0);
    let ctrl_trail = crate::branch::test_helpers::trail_from_problem(&ctrl_prob).unwrap();
    let disp_ctrl = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &ctrl_ctx,
            node: &ctrl_node,
            lp_policy: lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: Some(&lb_1),
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 0.0],
        &ctrl_trail,
        &mut ctrl_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(
            disp_ctrl,
            eval::IntegralNodeDisposition::Accepted {
                closure_proof: eval::LeafClosureProof::Proven,
                ..
            }
        ),
        "Position::Earlier with empty tie() and incumbent_rank: None must be Proven on lb == inc: got {disp_ctrl:?}"
    );

    // 3. CutoffRejected path with `incumbent_rank = Some([1, 3])`, `incumbent_bound = 1`,
    //    continuous completion hitting `[1, 5] > [1, 3]`:
    //    must stay Unproved when `node_lower == 1`, and become Proven when `node_lower == 2`.
    let mut mb_lex = builder::Builder::new();
    let bx = mb_lex
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let cy = mb_lex
        .add_column(column::Column::bounded(1, 5, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb_lex
        .add_level(
            objective::Sense::Minimize,
            vec![(bx, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    mb_lex
        .add_level(
            objective::Sense::Minimize,
            vec![(cy, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let lex_prob = Arc::new(mb_lex.build().unwrap());
    let lex_bundle = state::ProblemBundle::unreduced(Arc::clone(&lex_prob)).unwrap();
    let lex_ctx = state::LevelContext::new(lex_bundle, 0, None).unwrap();
    let mut lex_lp =
        session::LpSession::from_kernel_model(&lex_ctx.problems.kernel_model, lp_pol).unwrap();
    let _ = lex_lp.tighten_column(bx, domain::Side::Lower, 1).unwrap();
    let _ = lex_lp.tighten_column(cy, domain::Side::Lower, 5).unwrap();
    let _ = lex_lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap();
    let lex_node = store::StoredNode::root(space_node::NodeId::new(0, 31), 0);
    let mut lex_trail = crate::branch::test_helpers::trail_from_problem(&lex_prob).unwrap();
    lex_trail
        .tighten(
            bx,
            domain::Side::Lower,
            1,
            milp_model::kernel::trail::TrailReason::Decision,
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();
    let inc_rank = milp_core::space::Rank::new(vec![1_i128, 3_i128], Vec::new());
    let disp_lex = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &lex_ctx,
            node: &lex_node,
            lp_policy: lp_pol,
            incumbent_bound: Some(&lb_1),
            incumbent_rank: Some(&inc_rank),
            held_limits: &[],
            node_lower: Some(&lb_1),
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 5.0],
        &lex_trail,
        &mut lex_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(
            disp_lex,
            eval::IntegralNodeDisposition::CutoffRejected {
                closure_proof: eval::LeafClosureProof::Unproved,
            }
        ),
        "non-strict bound with open lex rank must stay Unproved: got {disp_lex:?}"
    );
    let disp_lex_strict = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &lex_ctx,
            node: &lex_node,
            lp_policy: lp_pol,
            incumbent_bound: Some(&lb_1),
            incumbent_rank: Some(&inc_rank),
            held_limits: &[],
            node_lower: Some(&lb_2),
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 1.0,
            cancel: None,
        },
        &[1.0, 5.0],
        &lex_trail,
        &mut lex_lp,
        None,
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(
            disp_lex_strict,
            eval::IntegralNodeDisposition::CutoffRejected {
                closure_proof: eval::LeafClosureProof::Proven,
            }
        ),
        "strict bound with open lex rank must be Proven: got {disp_lex_strict:?}"
    );
}

struct EmptyInfeasibleLazy {
    x: milp_core::problem::column::Id,
    support: [milp_core::problem::column::Id; 1],
}

impl milp_core::space::lazy::LazyFamily for EmptyInfeasibleLazy {
    fn id(&self) -> milp_core::space::lazy::Id {
        milp_core::space::lazy::Id::new(0)
    }

    fn capabilities(&self) -> milp_core::space::lazy::Capabilities {
        milp_core::space::lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[milp_core::problem::column::Id] {
        &self.support
    }

    fn owned(&self) -> &[milp_core::problem::column::Id] {
        &[]
    }

    fn check(
        &self,
        _pt: &milp_core::space::Point,
        _meter: &mut milp_core::space::lazy::Meter,
    ) -> milp_core::space::lazy::Verdict {
        // Empty-term row 0 <= -1 crushes to CrushLazyOutcome::Infeasible.
        let row = constraint::LinearConstraint::new(Vec::new(), domain::Range::AtMost(-1));
        milp_core::space::lazy::Verdict::Violated { rows: vec![row] }
    }

    fn complete(
        &self,
        pt: &milp_core::space::Point,
        _meter: &mut milp_core::space::lazy::Meter,
    ) -> Option<milp_core::space::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _point: &milp_core::space::Relaxed,
        _out: &mut Vec<constraint::LinearConstraint>,
        _meter: &mut milp_core::space::lazy::Meter,
    ) {
    }

    fn locks(
        &self,
        _column: milp_core::problem::column::Id,
    ) -> Option<milp_core::space::lazy::Locks> {
        let _ = self.x;
        None
    }
}

struct CutAtLeastOneLazy {
    x: milp_core::problem::column::Id,
    support: [milp_core::problem::column::Id; 1],
}

impl milp_core::space::lazy::LazyFamily for CutAtLeastOneLazy {
    fn id(&self) -> milp_core::space::lazy::Id {
        milp_core::space::lazy::Id::new(1)
    }

    fn capabilities(&self) -> milp_core::space::lazy::Capabilities {
        milp_core::space::lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[milp_core::problem::column::Id] {
        &self.support
    }

    fn owned(&self) -> &[milp_core::problem::column::Id] {
        &[]
    }

    fn check(
        &self,
        _pt: &milp_core::space::Point,
        _meter: &mut milp_core::space::lazy::Meter,
    ) -> milp_core::space::lazy::Verdict {
        let row = constraint::LinearConstraint::new(vec![(self.x, 1)], domain::Range::AtLeast(1));
        milp_core::space::lazy::Verdict::Violated { rows: vec![row] }
    }

    fn complete(
        &self,
        pt: &milp_core::space::Point,
        _meter: &mut milp_core::space::lazy::Meter,
    ) -> Option<milp_core::space::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _point: &milp_core::space::Relaxed,
        _out: &mut Vec<constraint::LinearConstraint>,
        _meter: &mut milp_core::space::lazy::Meter,
    ) {
    }

    fn locks(
        &self,
        _column: milp_core::problem::column::Id,
    ) -> Option<milp_core::space::lazy::Locks> {
        None
    }
}

#[test]
fn evaluate_integral_node_propagates_lazy_infeasible_and_handles_full_pool() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 3).unwrap();
    let _ = mb
        .add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    let base = mb.build().unwrap();
    let fam_infeas = Arc::new(EmptyInfeasibleLazy {
        x: x0,
        support: [x0],
    });
    let prob_infeas = Arc::new(
        base.clone()
            .with_families(milp_core::space::lazy::Families::new(vec![fam_infeas]))
            .unwrap(),
    );
    let ctx_infeas = state::LevelContext::new(
        state::ProblemBundle::unreduced(Arc::clone(&prob_infeas)).unwrap(),
        0,
        None,
    )
    .unwrap();
    let lp_pol = milp_model::policy::LpBridgePolicy::default();
    let mut lp = milp_model::lp_bridge::session::LpSession::from_kernel_model(
        &ctx_infeas.problems.kernel_model,
        lp_pol,
    )
    .unwrap();
    let tr = crate::branch::test_helpers::trail_from_problem(&ctx_infeas.problems.problem).unwrap();
    let mut cpool = milp_cuts::pool::CutPool::with_capacity(8);
    let mut alloc = store::NodeAllocator::new(0, 1);
    let mut clk = milp_core::clock::DetClock::new(
        milp_core::clock::WorkerId::MAIN,
        milp_core::clock::FamilyWeights::uniform(),
    );
    let root_id = space_node::NodeId::new(0, 0);
    let root = store::StoredNode::new(
        root_id,
        store::NodeTreeMeta {
            depth: 0,
            generation: 0,
            lineage: space_node::Lineage::root(root_id),
            parent: None,
            last_branch_col: None,
        },
        store::NodeBoundMeta {
            lower: None,
            estimate: number::Rational::zero(),
            parent_lp_obj: None,
        },
        Vec::new(),
    );
    let disp_infeas = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &ctx_infeas,
            node: &root,
            lp_policy: lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: None,
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 0.0,
            cancel: None,
        },
        &[0.0],
        &tr,
        &mut lp,
        Some(&mut cpool),
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(
        matches!(disp_infeas, eval::IntegralNodeDisposition::Infeasible),
        "expected Infeasible from empty infeasible lazy row, got {disp_infeas:?}"
    );

    // Full unpurgeable CutPool: must not append untracked row and must not re-enqueue.
    let fam_cut = Arc::new(CutAtLeastOneLazy {
        x: x0,
        support: [x0],
    });
    let prob_cut = Arc::new(
        base.with_families(milp_core::space::lazy::Families::new(vec![fam_cut]))
            .unwrap(),
    );
    let ctx_cut = state::LevelContext::new(
        state::ProblemBundle::unreduced(Arc::clone(&prob_cut)).unwrap(),
        0,
        None,
    )
    .unwrap();
    let mut full_pool = milp_cuts::pool::CutPool::with_capacity(1);
    let blocker_row = constraint::LinearConstraint::new(vec![(x0, 1)], domain::Range::AtMost(2));
    let blocker = crate::branch::candidate_lazy::lazy_rows_to_cuts(
        &[(milp_core::space::lazy::Id::new(9), blocker_row)],
        &milp_presolve::postsolve::Postsolve::identity(),
        ctx_cut.objective.base_validity,
    )
    .cuts
    .pop()
    .unwrap();
    let blocker_ref = full_pool.insert(blocker).unwrap();
    full_pool.mark_active(blocker_ref.row_ref);
    full_pool.mark_sticky(blocker_ref.row_ref);
    let mut lp2 = milp_model::lp_bridge::session::LpSession::from_kernel_model(
        &ctx_cut.problems.kernel_model,
        lp_pol,
    )
    .unwrap();
    let mark_before = lp2.dynamic_cut_mark();
    let disp_full = eval::evaluate_integral_node(
        eval::IntegralNodeRequest {
            ctx: &ctx_cut,
            node: &root,
            lp_policy: lp_pol,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: None,
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 0.0,
            cancel: None,
        },
        &[0.0],
        &tr,
        &mut lp2,
        Some(&mut full_pool),
        &mut alloc,
        &mut clk,
    )
    .unwrap();
    assert!(matches!(disp_full, eval::IntegralNodeDisposition::Rejected));
    assert_eq!(lp2.dynamic_cut_mark(), mark_before);
}

#[test]
fn confirm_leaf_closure_stop_frame_degrades_polish_to_unproved() {
    use milp_core::{clock, domain, problem};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    // Build a 1-integer, 1-continuous model where the integer variable is unfixed ([0, 1]) so
    // `fixed_singleton` is false; every point with x + y = 1 is LP-optimal (obj = 1).
    let mut mb = builder::Builder::new();
    let x = mb.add_binary().unwrap();
    let y = mb.add_continuous(0, 2).unwrap();
    mb.add_linear_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x, 1), (y, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&ctx.problems.kernel_model, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let lp_out = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
        .unwrap();
    assert!(matches!(lp_out, session::LpOutcome::Optimal { .. }));
    let node = store::StoredNode::root(space_node::NodeId::new(0, 41), 0);
    let tr = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    let target = number::Rational::from(1_i128);
    let req = eval::IntegralNodeRequest {
        ctx: &ctx,
        node: &node,
        lp_policy: lp_pol,
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        node_lower: None,
        own_lower_proven: eval::LeafClosureProof::Unproved,
        objective_approx: 1.0,
        cancel: None,
    };

    // Unstopped closure runs `exact_dual_polish` and certifies `Proven`.
    let unstopped =
        super::lp_candidate::confirm_leaf_closure(&req, Some(&target), &tr, &mut lp, &mut clk)
            .unwrap();
    assert_eq!(unstopped, eval::LeafClosureProof::Proven);

    // Inside an already-expired StopFrame, `exact_dual_polish` aborts and returns `Unproved`.
    // This pins the contract warning callers not to wrap `confirm_leaf_closure` in a StopFrame.
    let mut stop = clk.push_typed_stop_frame_sub_ticks(0);
    let stopped = super::lp_candidate::confirm_leaf_closure(
        &req,
        Some(&target),
        &tr,
        &mut lp,
        stop.clock_mut(),
    )
    .unwrap();
    let _ = stop.finish();
    assert_eq!(stopped, eval::LeafClosureProof::Unproved);
}

/// `min y` over `y >= 1` and `B y + B z >= B + 1` with `z` binary, whose LP stands on the basis
/// of `z = 1` (`y = 1`) after `z` moved to `0`. That basis misses the true optimum `1 + 1 / B`
/// by less than the simplex tolerance, so the engine keeps it as optimal.
struct ToleranceLeaf {
    offset: i64,
    ctx: state::LevelContext,
    lp: milp_model::lp_bridge::session::LpSession,
    trail: trail::BranchTrail,
}

const TOLERANCE_LEAF_SCALE: i64 = 1_000_000_000;

/// Whether the leaf still has a binary column to split.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenBinary {
    Yes,
    No,
}

fn tolerance_leaf() -> (ToleranceLeaf, milp_core::clock::DetClock) {
    tolerance_leaf_at(0, OpenBinary::No)
}

fn tolerance_leaf_at(
    offset: i64,
    open_binary: OpenBinary,
) -> (ToleranceLeaf, milp_core::clock::DetClock) {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    let mut mb = builder::Builder::new();
    let y = mb.add_continuous(0_i64, 4_i64).unwrap();
    let z = mb.add_binary().unwrap();
    if open_binary == OpenBinary::Yes {
        let _ = mb.add_binary().unwrap();
    }
    let rows = [
        (vec![(y, 1)], 1),
        (
            vec![(y, TOLERANCE_LEAF_SCALE), (z, TOLERANCE_LEAF_SCALE)],
            TOLERANCE_LEAF_SCALE + 1,
        ),
    ];
    for (tag, (terms, rhs)) in (0_u32..).zip(rows) {
        mb.add_linear_domain(
            terms,
            domain::Range::AtLeast(rhs),
            constraint::Origin::Model(constraint::Tag::new(tag)),
        )
        .unwrap();
    }
    mb.add_level(
        objective::Sense::Minimize,
        vec![(y, 1)],
        offset,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = Arc::new(mb.build().unwrap());
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
    let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&ctx.problems.kernel_model, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = session::LpRequest::from_policy(&lp_pol);

    let mark = lp.mark();
    let _ = lp.tighten_column(z, domain::Side::Lower, 1).unwrap();
    let up = lp.solve(req, None, &mut clk).unwrap();
    assert!(matches!(up, session::LpOutcome::Optimal { .. }));
    lp.undo(mark).unwrap();
    let _ = lp.tighten_column(z, domain::Side::Upper, 0).unwrap();
    let down = lp.solve(req, None, &mut clk).unwrap();
    assert!(matches!(down, session::LpOutcome::Optimal { .. }));

    let mut br_trail = crate::branch::test_helpers::trail_from_problem(&prob).unwrap();
    br_trail
        .tighten(
            z,
            domain::Side::Upper,
            0,
            milp_model::kernel::trail::TrailReason::Decision,
            trail::BoxOrigin::Exact,
            false,
        )
        .unwrap();

    let leaf = ToleranceLeaf {
        offset,
        ctx,
        lp,
        trail: br_trail,
    };
    (leaf, clk)
}

impl ToleranceLeaf {
    /// `offset + 1 + parts / B`; the leaf optimum is `parts = 1`.
    fn value(&self, parts: i128) -> number::Rational {
        let scale = i128::from(TOLERANCE_LEAF_SCALE);
        let whole = i128::from(self.offset) + 1;

        number::Rational::new(whole * scale + parts, scale).unwrap()
    }
}

fn confirm_tolerance_leaf(
    leaf: &mut ToleranceLeaf,
    target: &number::Rational,
    clock: &mut milp_core::clock::DetClock,
) -> eval::LeafClosureProof {
    let node = store::StoredNode::root(space_node::NodeId::new(0, 43), 0);
    let req = eval::IntegralNodeRequest {
        ctx: &leaf.ctx,
        node: &node,
        lp_policy: milp_model::policy::LpBridgePolicy::default(),
        incumbent_bound: None,
        incumbent_rank: None,
        held_limits: &[],
        node_lower: None,
        own_lower_proven: eval::LeafClosureProof::Unproved,
        objective_approx: 1.0,
        cancel: None,
    };
    super::lp_candidate::confirm_leaf_closure(&req, Some(target), &leaf.trail, &mut leaf.lp, clock)
        .unwrap()
}

#[test]
fn leaf_closure_proves_optimum_the_tolerance_basis_misses() {
    let (mut leaf, mut clk) = tolerance_leaf();
    let optimum = leaf.value(1);
    let loose = leaf
        .lp
        .exact_dual_polish(
            &leaf.ctx.problems.kernel_model,
            leaf.lp.policy().node_work_cap,
            &mut clk,
            None,
        )
        .unwrap();
    assert_eq!(loose, number::Rational::one());

    assert_eq!(
        confirm_tolerance_leaf(&mut leaf, &optimum, &mut clk),
        eval::LeafClosureProof::Proven
    );
}

#[test]
fn leaf_closure_stays_unproved_above_the_exact_optimum() {
    for parts in [2, 50] {
        let (mut leaf, mut clk) = tolerance_leaf();
        let target = leaf.value(parts);
        assert_eq!(
            confirm_tolerance_leaf(&mut leaf, &target, &mut clk),
            eval::LeafClosureProof::Unproved,
            "target 1 + {parts} / B exceeds the leaf optimum"
        );
    }
}

/// A leaf that can still split re-solves strictly when its miss is rounding beside the objective
/// value; a larger miss is left to the split.
#[test]
fn splittable_leaf_closes_on_a_rounding_miss_only() {
    for (offset, parts, expected) in [
        (10_000, 1, eval::LeafClosureProof::Proven),
        (10_000, 2, eval::LeafClosureProof::Unproved),
        (0, 1, eval::LeafClosureProof::Unproved),
    ] {
        let (mut leaf, mut clk) = tolerance_leaf_at(offset, OpenBinary::Yes);
        let target = leaf.value(parts);
        assert_eq!(
            confirm_tolerance_leaf(&mut leaf, &target, &mut clk),
            expected,
            "offset {offset}, target {parts} / B above the loose basis"
        );
    }
}

#[test]
fn strict_leaf_closure_is_prefix_deterministic_across_stop_frames() {
    let run = |stop_sub_ticks: u64| {
        let (mut leaf, mut clk) = tolerance_leaf();
        let target = leaf.value(1);
        let before = clk.spent_sub_ticks();
        let mut stop = clk.push_typed_stop_frame_sub_ticks(stop_sub_ticks);
        let proof = confirm_tolerance_leaf(&mut leaf, &target, stop.clock_mut());
        let _ = stop.finish();

        (proof, clk.spent_sub_ticks() - before)
    };

    let (full_proof, full) = run(u64::MAX / 8);
    assert_eq!(full_proof, eval::LeafClosureProof::Proven);
    for work in [full + 1, 8 * full, 64 * full] {
        assert_eq!(run(work), (full_proof, full), "stop frame of {work}");
    }
    for work in [0, 1, full / 8, full / 2] {
        let (proof, spent) = run(work);
        assert_eq!(proof, eval::LeafClosureProof::Unproved, "stop at {work}");
        assert!(spent <= full);
    }
}
