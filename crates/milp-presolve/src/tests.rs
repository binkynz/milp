//! Unit, contract, and white-box tests for `milp-presolve`.

mod basis_crush;
mod forward_map;
mod presolve_lp;
mod replay_exact;
mod rule_contracts;
mod white_box;

use milp_core::{check, clock, domain, problem, space};
use milp_exact::number;
use milp_model::{ablation, policy};

use crate::record;

pub(super) fn run_probing(
    ws: &mut crate::working::Working,
    implications: &mut milp_model::kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    crate::probing::run_with_policy(
        ws,
        implications,
        acceptance,
        16,
        policy::Switch::On,
        cancel,
        clock,
    )
}

pub(super) fn substitute_equalities(
    ws: &mut crate::working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let pol = policy::PresolvePolicy::default();
    crate::aggregate::substitute_equalities_with_policy(
        ws,
        acceptance,
        pol.aggregate.fill_per_mille,
        pol.aggregate.max_dynamism,
        cancel,
        clock,
    )
}

pub(super) fn fix_dominated_cols(
    ws: &mut crate::working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    crate::reduce::dominance::fix_dominated_cols_with_policy(
        ws,
        acceptance,
        policy::Switch::On,
        false,
        cancel,
        clock,
    )
}

pub(super) fn dual_fix(
    ws: &mut crate::working::Working,
    prob: &problem::Problem,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    crate::reduce::dual::dual_fix_with_policy(
        ws,
        prob,
        acceptance,
        policy::Switch::On,
        cancel,
        clock,
    )
}

fn test_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
}

#[test]
fn presolve_fixes_trivial_and_checks_postsolve() {
    let mut b = problem::builder::Builder::new();
    let x = b.add_integer(0, 5).unwrap();
    let y = b.add_integer(0, 5).unwrap();
    b.add_linear_domain(
        vec![(x, 2), (y, 2)],
        domain::Range::AtLeast(10),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    b.objective(vec![(x, 1), (y, 3)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let out = crate::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .unwrap();

    let record::Outcome::Reduced(red) = out else {
        panic!("expected Reduced");
    };
    assert_eq!(red.problem.columns().len(), 0);
    let orig = red
        .postsolve
        .try_uncrush(&space::Point::new(vec![]))
        .unwrap();
    assert_eq!(orig.values(), &[5, 0]);
    let rats: Vec<number::Rational> = orig
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
}

#[test]
fn parallel_merge_then_substituted_or_fixed_rep_postsolve_and_replay_exact() {
    let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

    // 1. Degenerate tied instance: x0+x1+x2+x3 == 2, x0+x1 >= 1, x2+x3 <= 1, min 3*(x0+x1+x2+x3).
    let mut b1 = problem::builder::Builder::new();
    let x0 = b1.add_binary().unwrap();
    let x1 = b1.add_binary().unwrap();
    let x2 = b1.add_binary().unwrap();
    let x3 = b1.add_binary().unwrap();
    b1.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
        domain::Range::Equal(2),
        tag(0),
    )
    .unwrap();
    b1.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), tag(1))
        .unwrap();
    b1.add_linear_domain(vec![(x2, 1), (x3, 1)], domain::Range::AtMost(1), tag(2))
        .unwrap();
    b1.objective(vec![(x0, 3), (x1, 3), (x2, 3), (x3, 3)])
        .unwrap();
    let p1 = b1.build().unwrap();

    let mut clk1 = test_clock();
    let out1 = crate::Presolve::run(
        &p1,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk1,
    )
    .unwrap();
    let record::Outcome::Reduced(red1) = out1 else {
        panic!("expected Reduced for degenerate tied instance");
    };
    let mut rclk1 = test_clock();
    crate::replay::verify_replay(&p1, &red1.records, None, &mut rclk1).unwrap();
    let red_pt1 = space::Point::new(vec![0; red1.problem.columns().len()]);
    let orig_pt1 = red1.postsolve.try_uncrush(&red_pt1).unwrap();
    let rats1: Vec<number::Rational> = orig_pt1
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    let lvls1 = check::check_problem(&p1, &rats1, check::CheckMode::Integral).unwrap();
    let off1 = red1
        .postsolve
        .objective_offsets()
        .unwrap()
        .first()
        .copied()
        .unwrap_or(0);
    assert_eq!(off1, 6);
    assert_eq!(lvls1.first(), Some(&number::Rational::from(6_i64)));

    // Also check `uncrush_rational`, `uncrush_relaxed`, and `crush` stay consistent.
    let red_rats1: Vec<number::Rational> = red_pt1
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    let orig_rats1 = red1.postsolve.uncrush_rational(&red_rats1).unwrap();
    assert_eq!(orig_rats1, rats1);
    let orig_rel1 = red1
        .postsolve
        .uncrush_relaxed(&space::Relaxed::new(vec![
            0.0;
            red1.problem.columns().len()
        ]))
        .unwrap();
    assert_eq!(orig_rel1.width(), 4);
    assert_eq!(red1.postsolve.crush(&orig_pt1).unwrap(), red_pt1);

    // 2. Merged rep fixed at combined sum `2` splits `(1, 1)` cleanly within `[0, 1]^2`.
    let mut b2 = problem::builder::Builder::new();
    let y0 = b2.add_binary().unwrap();
    let y1 = b2.add_binary().unwrap();
    let y2 = b2.add_binary().unwrap();
    let y3 = b2.add_binary().unwrap();
    b2.add_linear_domain(
        vec![(y0, 1), (y1, 1), (y2, 1), (y3, 1)],
        domain::Range::AtLeast(2),
        tag(0),
    )
    .unwrap();
    b2.add_linear_domain(
        vec![(y0, 2), (y1, 2), (y2, 3), (y3, 3)],
        domain::Range::AtMost(5),
        tag(1),
    )
    .unwrap();
    b2.objective(vec![(y0, 2), (y1, 2), (y2, 3), (y3, 3)])
        .unwrap();
    let p2 = b2.build().unwrap();

    let mut clk2 = test_clock();
    let out2 = crate::Presolve::run(
        &p2,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk2,
    )
    .unwrap();
    let record::Outcome::Reduced(red2) = out2 else {
        panic!("expected Reduced for merged fixed/substituted instance");
    };
    let mut rclk2 = test_clock();
    crate::replay::verify_replay(&p2, &red2.records, None, &mut rclk2).unwrap();
    let red_pt2 = space::Point::new(vec![0; red2.problem.columns().len()]);
    let orig_pt2 = red2.postsolve.try_uncrush(&red_pt2).unwrap();
    assert_eq!(orig_pt2.values(), &[1, 1, 0, 0]);
    let rats2: Vec<number::Rational> = orig_pt2
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    let lvls2 = check::check_problem(&p2, &rats2, check::CheckMode::Integral).unwrap();
    assert_eq!(lvls2.first(), Some(&number::Rational::from(4_i64)));
}

#[test]
fn trivial_block_solve_off_preserves_tiny_component_until_enabled() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    b.add_linear_domain(
        vec![(x0, 2), (x1, 3), (x2, 4)],
        domain::Range::AtLeast(5),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .unwrap();
    b.objective(vec![(x0, 4), (x1, 5), (x2, 6)]).unwrap();
    let prob = b.build().unwrap();

    let mut off_pol = policy::PresolvePolicy::default();
    off_pol.trivial_block_solve = policy::Switch::Off;
    let mut clk_off = test_clock();
    let out_off = crate::Presolve::run(
        &prob,
        off_pol,
        space::Acceptance::Every,
        None,
        None,
        &mut clk_off,
    )
    .unwrap();
    let off_counts = match out_off {
        record::Outcome::Reduced(red) => red.counts,
        record::Outcome::Unchanged { counts, .. } => counts,
        other => panic!("unexpected presolve outcome when trivial_block_solve=Off: {other:?}"),
    };
    assert_eq!(off_counts.trivial_blocks_solved, 0);

    let mut clk_on = test_clock();
    let out_on = crate::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk_on,
    )
    .unwrap();
    let record::Outcome::Reduced(red_on) = out_on else {
        panic!("expected Reduced when trivial_block_solve=On");
    };
    assert_eq!(red_on.counts.trivial_blocks_solved, 1);
    assert!(red_on.problem.columns().is_empty());
}

#[test]
fn free_column_retains_open_sides_across_working_and_emitted_problem() {
    let mut b = problem::builder::Builder::new();
    let x_free = b
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                problem::column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let z_free = b
        .add_column(
            problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                problem::column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let x_bin = b.add_binary().unwrap();
    let y_fix = b.add_integer(1, 1).unwrap();
    let tag = problem::constraint::Tag::new(0);
    // Couple `x_free` to unbounded `z_free` with mixed inequality signs and degree 3
    // so `x_free` keeps open sides while `y_fix` triggers presolve reduction.
    b.add_linear_domain(
        vec![(x_free, 1), (z_free, -1)],
        domain::Range::AtLeast(-5),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x_free, 1), (z_free, 1), (x_bin, -2)],
        domain::Range::AtLeast(-4),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x_free, -1), (z_free, 1)],
        domain::Range::AtLeast(-10),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x_bin, 1), (y_fix, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.objective(vec![(x_free, 1), (x_bin, 1), (y_fix, 3)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let ws = crate::working::Working::from_problem(&prob, None, &mut clk).unwrap();
    assert!(
        ws.cols
            .opens
            .first()
            .is_some_and(|o| o.lower_open && o.upper_open)
    );

    let out = crate::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut clk,
    )
    .unwrap();
    let red = match out {
        record::Outcome::Reduced(r) => r,
        other => panic!("expected Reduced outcome, got {other:?}"),
    };
    let free_cols: Vec<_> = red
        .problem
        .columns()
        .iter()
        .filter(|(_, c)| {
            matches!(c.lower(), problem::column::Side::Free)
                && matches!(c.upper(), problem::column::Side::Free)
        })
        .collect();
    assert_eq!(free_cols.len(), 2);
}

#[test]
fn continuous_pivot_fractional_bound_excursion_blocks_implied_free_elimination() {
    // 2 * x_cont - y_bin == 0 with x_cont <= 0 forbids y_bin = 1 (`x_cont = 0.5 > 0`).
    // Integer floor_div(1, 2) = 0 <= 0 would wrongly deem x_cont implied-free, and
    // exact singleton bound substitution must preserve `y_bin = 0` when `x_cont` has `deg == 1`.
    let mut b = problem::builder::Builder::new();
    let x_cont = b.add_continuous(-10, 0).unwrap();
    let y_bin = b.add_binary().unwrap();
    let z_bin = b.add_binary().unwrap();
    let tag = problem::constraint::Tag::new(0);
    // Second incidence on `x_cont` ensures `deg > 1` so implied-free elimination is tested directly.
    b.add_linear_domain(
        vec![(x_cont, 2), (y_bin, -1)],
        domain::Range::Equal(0),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x_cont, 1), (z_bin, 1)],
        domain::Range::AtLeast(-10),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.objective(vec![(y_bin, -10), (z_bin, 1)]).unwrap();
    let prob = b.build().unwrap();

    let mut clk = test_clock();
    let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).unwrap();
    // Verify implied-free check still rejects fractional bound excursion on `x_cont`,
    // while doubleton box projection preserves `y_bin = 0` cleanly.
    let rest_span = crate::math::Span::over(&[(1, -1)], &ws.cols.boxes, &ws.cols.opens).unwrap();
    let (lo_ok, hi_ok) = crate::reduce::witness::pivot_implied_free_sides_from_rest_span(
        *ws.cols.boxes.first().unwrap(),
        *ws.cols.opens.first().unwrap(),
        2,
        0,
        rest_span,
        crate::reduce::witness::PivotRowIntegrality::HasContinuous,
    );
    assert!(!(lo_ok && hi_ok));
    let _sub =
        crate::tests::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
            .unwrap();
    assert_eq!(ws.fixed_value(1), Some(0));
}

#[test]
fn min_rounds_before_least_runs_two_rounds_and_probing_scc_substitutes_same_round() {
    // Construct two binaries coupled via an integer helper so probing discovers a 3-cycle
    // implication (`x0 -> x1 -> x2 -> x0`), Tarjan SCC collapses them, and same-round
    // substitution eliminates the equivalents before round 1.
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().unwrap();
    let x1 = b.add_binary().unwrap();
    let x2 = b.add_binary().unwrap();
    let aux = b.add_integer(0, 10).unwrap();
    let tag = problem::constraint::Tag::new(0);
    b.add_indicator_domain(
        x0,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x1, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_indicator_domain(
        x1,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x2, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_indicator_domain(
        x2,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x0, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.add_linear_domain(
        vec![(x0, 2), (x1, 3), (aux, 1)],
        domain::Range::AtLeast(4),
        problem::constraint::Origin::Model(tag),
    )
    .unwrap();
    b.objective(vec![(x0, 1), (x1, 2), (x2, 3), (aux, 4)])
        .unwrap();
    let prob = b.build().unwrap();

    let mut pol = policy::PresolvePolicy::default();
    assert_eq!(pol.budget.min_rounds_before_least.get(), 2);
    pol.budget.least_removed_per_mille = policy::PerMille::ONE_THOUSAND;

    // With min_rounds_before_least = 1, a high least_removed threshold stops after 1 round.
    pol.budget.min_rounds_before_least = policy::PositiveCount::const_new(1);
    let mut clk_one = test_clock();
    let out_one = crate::Presolve::run(
        &prob,
        pol,
        space::Acceptance::Every,
        None,
        None,
        &mut clk_one,
    )
    .unwrap();
    let record::Outcome::Reduced(red_one) = out_one else {
        panic!("expected Reduced");
    };
    assert_eq!(red_one.counts.rounds, 1);
    assert!(red_one.records.iter().any(|r| matches!(
        r,
        record::Record::BinaryEquivalent { .. } | record::Record::Substituted { .. }
    )));

    // Setting min_rounds_before_least = 2 forces at least two rounds.
    pol.budget.min_rounds_before_least = policy::PositiveCount::const_new(2);
    let mut clk = test_clock();
    let out =
        crate::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut clk).unwrap();
    let record::Outcome::Reduced(red) = out else {
        panic!("expected Reduced");
    };
    assert!(red.counts.rounds >= 2);
    assert!(red.records.iter().any(|r| matches!(
        r,
        record::Record::BinaryEquivalent { .. } | record::Record::Substituted { .. }
    )));
}

/// Set-partitioning rows of length `len` over columns covering `degree` rows each, plus
/// `dups` parallel copies per column class.
/// The gate of a pass that yielded nothing closes on the unchanged model and reopens once
/// a later pass of the round changes it, here a parallel-column merge, across sizes.
#[test]
fn pass_gate_reruns_an_idle_pass_after_a_later_pass_changes_the_model() {
    for pairs in [2_usize, 16, 128] {
        let mut b = problem::builder::Builder::new();
        let mut row = Vec::new();
        let mut obj = Vec::new();
        for p in 0..pairs {
            // Two identical integer columns per pair: parallel, so they merge.
            let cost = i64::try_from(1 + p % 5).unwrap();
            for _ in 0..2 {
                let x = b.add_integer(0, 3).unwrap();
                row.push((x, i64::try_from(1 + p % 3).unwrap()));
                obj.push((x, cost));
            }
        }
        b.add_linear_domain(
            row,
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let registry = crate::PresolveRuleRegistry::standard();
        let inputs = registry
            .get(ablation::PresolveRuleId::SubstEq)
            .unwrap()
            .input_mask();
        let mut gate = crate::rule::PassGate::default();
        assert!(gate.should_run(0, inputs, &ws.input_revisions()));
        let yielded =
            crate::tests::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap();
        assert!(!yielded, "pairs={pairs}: no equality to substitute");
        gate.record(yielded, ws.input_revisions());
        assert!(
            !gate.should_run(1, inputs, &ws.input_revisions()),
            "pairs={pairs}"
        );
        let merged = crate::reduce::parallel_cols::merge_parallel_cols(
            &mut ws,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .unwrap();
        assert!(merged, "pairs={pairs}: parallel columns did not merge");
        assert!(
            gate.should_run(1, inputs, &ws.input_revisions()),
            "pairs={pairs}"
        );
    }
}

fn set_partition_model(
    rows: usize,
    len: usize,
    degree: usize,
    dups: usize,
) -> (problem::Problem, usize) {
    let mut b = problem::builder::Builder::new();
    let classes = rows * len / degree;
    let mut row_terms: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); rows];
    let mut obj = Vec::new();
    for class in 0..classes {
        // An odd stride is coprime to the power-of-two row count, so the `degree` rows
        // are distinct and every column has exactly that degree.
        let stride = 2 * (class / rows % 5) + 1;
        for copy in 0..=dups {
            let col = b.add_binary().unwrap();
            obj.push((col, i64::try_from(1 + class % 7 + copy).unwrap()));
            for k in 0..degree {
                let r = (class + k * stride) % rows;
                row_terms.get_mut(r).unwrap().push((col, 1));
            }
        }
    }
    // A costly singleton per row keeps every rung feasible.
    for (r, terms) in row_terms.iter_mut().enumerate() {
        let col = b.add_binary().unwrap();
        obj.push((col, i64::try_from(64 + r).unwrap()));
        terms.push((col, 1));
    }
    let nnz = row_terms.iter().map(Vec::len).sum();
    assert_eq!(nnz, classes * (dups + 1) * degree + rows);
    for (r, terms) in row_terms.into_iter().enumerate() {
        b.add_linear_domain(
            terms,
            domain::Range::Equal(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(r).unwrap(),
            )),
        )
        .unwrap();
    }
    b.objective(obj).unwrap();
    (b.build().unwrap(), nnz)
}

/// Long set-partitioning rows: presolve work per nonzero does not grow with row length
/// (4x rungs, each within 2x of the last, so a per-row-length factor fails), row count,
/// exact column degree and duplicate count, the duplicate columns are removed, and the
/// run repeats bit for bit.
#[test]
fn set_partition_presolve_work_per_nonzero_is_flat_across_ladder() {
    for rows in [4_usize, 8] {
        for degree in [1_usize, 3] {
            for dups in [0_usize, 2] {
                let mut per_nnz = Vec::new();
                for len in [128_usize, 512, 2_048] {
                    let (prob, nnz) = set_partition_model(rows, len, degree, dups);
                    let run = || {
                        let mut clk = clock::DetClock::new(
                            clock::WorkerId::MAIN,
                            clock::FamilyWeights::default(),
                        );
                        let out = crate::Presolve::run(
                            &prob,
                            policy::PresolvePolicy::default(),
                            space::Acceptance::Every,
                            None,
                            None,
                            &mut clk,
                        )
                        .unwrap();
                        (out, clk.spent_sub_ticks())
                    };
                    let (first, spent) = run();
                    if len == 128 {
                        let (second, spent_again) = run();
                        assert_eq!(format!("{first:?}"), format!("{second:?}"));
                        assert_eq!(spent, spent_again);
                    }
                    let record::Outcome::Reduced(reduced) = first else {
                        panic!("rows={rows} len={len} degree={degree} dups={dups}");
                    };
                    assert!(!reduced.records.is_empty());
                    let classes = rows * len / degree;
                    assert!(
                        reduced.counts.cols_removed >= classes * dups,
                        "rows={rows} len={len} degree={degree} dups={dups}: {:?}",
                        reduced.counts
                    );
                    per_nnz.push(spent / u64::try_from(nnz).unwrap());
                }
                // Fixed setup amortizes down the ladder; growth would be a length factor.
                for pair in per_nnz.windows(2) {
                    let &[shorter, longer] = pair else { continue };
                    assert!(
                        longer <= 2 * shorter,
                        "rows={rows} degree={degree} dups={dups}: per-nnz {per_nnz:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn presolve_budget_floor_exact_max_across_nnz_ladder() {
    let mut prev_pass = [0_u64; 4];
    for &nnz in &[1_usize, 100, 1_024, 10_000, 24_576, 100_000, 500_000] {
        let eff = crate::math::presolve_work_base(nnz);
        let round_budget = eff.saturating_mul(16).saturating_mul(1_024).max(16_777_216);
        assert!(round_budget >= 16_777_216);
        if nnz <= 1_024 {
            assert_eq!(round_budget, 16_777_216);
        } else {
            assert_eq!(round_budget, eff * 16_384);
        }
        for (idx, &mult) in [2_u64, 4, 5, 6].iter().enumerate() {
            let cap = crate::presolve_pass_sub_ticks(nnz, mult, 16);
            let floor = mult.saturating_mul(1_048_576);
            let scaled = eff.saturating_mul(mult).saturating_mul(1_024);
            assert_eq!(cap, scaled.max(floor), "nnz={nnz} mult={mult}");
            if let Some(prev) = prev_pass.get_mut(idx) {
                assert!(cap >= *prev, "monotone cap at nnz={nnz} mult={mult}");
                *prev = cap;
            }
        }
    }
}
