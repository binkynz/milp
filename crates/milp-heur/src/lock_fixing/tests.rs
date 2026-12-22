#[expect(
    dead_code,
    reason = "payloads are formatted by Debug on assertion failure"
)]
#[derive(Debug)]
enum LockFixingOutcome {
    Candidate(crate::PrimalCandidate),
    Partial(Vec<i64>),
    PartialFixing {
        seed: Vec<i64>,
        fixed: Vec<(milp_core::problem::column::Id, i64)>,
        free_integers: usize,
    },
    Unsolved,
}

fn run_lock_fixing(
    km: &milp_model::kernel::model::Model,
    st_opt: Option<&milp_model::kernel::structure::Structure>,
    lp_policy: &milp_model::policy::LpBridgePolicy,
    cancel: Option<&milp_core::clock::CancelToken>,
    clock: &mut milp_core::clock::DetClock,
) -> Result<LockFixingOutcome, crate::HeurError> {
    run_lock_fixing_in_frame(km, st_opt, lp_policy, None, cancel, clock)
}

fn run_lock_fixing_in_frame(
    km: &milp_model::kernel::model::Model,
    st_opt: Option<&milp_model::kernel::structure::Structure>,
    lp_policy: &milp_model::policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
    cancel: Option<&milp_core::clock::CancelToken>,
    clock: &mut milp_core::clock::DetClock,
) -> Result<LockFixingOutcome, crate::HeurError> {
    let opts = super::LockFixingSuiteOpts {
        shared_model: None,
        root_prop: None,
        local_boxes: None,
        frame_budget_sub_ticks,
        defer_completion: false,
        active_slot: 0,
    };
    let res = super::run_lock_fixing_in_suite(km, st_opt, lp_policy, opts, cancel, clock)?;
    if let Some(cand) = res.candidate {
        return Ok(LockFixingOutcome::Candidate(cand));
    }
    if let Some(seed) = res.partial {
        if res.free_integers > 0 && res.fixed.len().saturating_mul(2) >= res.free_integers {
            return Ok(LockFixingOutcome::PartialFixing {
                seed,
                fixed: res.fixed,
                free_integers: res.free_integers,
            });
        }
        return Ok(LockFixingOutcome::Partial(seed));
    }
    Ok(LockFixingOutcome::Unsolved)
}
use milp_core::{clock, problem};
use milp_model::kernel::{model, trail};
use milp_model::policy;

use crate::verify;

#[test]
fn lock_fixing_finds_feasible_multi_constraint_assignment() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");

    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_linear(
        [(x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("c1");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 5_i64), (x1, 3_i64), (x2, 2_i64), (x3, 4_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let out = run_lock_fixing(
        &km,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(matches!(out, LockFixingOutcome::Candidate(_)));
}

fn pigeonhole_model(pigeons: usize, holes: usize) -> model::Model {
    let mut b = problem::builder::Builder::new();
    let x: Vec<Vec<_>> = (0..pigeons)
        .map(|_| (0..holes).map(|_| b.add_binary().expect("x")).collect())
        .collect();
    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    for row in &x {
        b.add_linear(
            row.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::eq(1_i64),
            origin,
        )
        .expect("assign");
    }
    for h in 0..holes {
        b.add_linear(
            x.iter().filter_map(|row| row.get(h).map(|&c| (c, 1_i64))),
            problem::scalar::LinearRange::le(1_i64),
            origin,
        )
        .expect("capacity");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        x.iter().flatten().map(|&c| (c, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    model::Model::from_problem(&b.build().expect("prob")).expect("km")
}

/// Spend of one lock-fixing run on `km` under an explicit job frame budget.
fn lock_fixing_spend(
    km: &model::Model,
    frame_budget_sub_ticks: u64,
) -> (u64, super::LockFixingSuiteResult) {
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame_sub_ticks(frame_budget_sub_ticks);
    let res = super::run_lock_fixing_in_suite(
        km,
        None,
        &policy::LpBridgePolicy::default(),
        super::LockFixingSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            frame_budget_sub_ticks: Some(frame_budget_sub_ticks),
            defer_completion: false,
            active_slot: 0,
        },
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    (clk.spent_sub_ticks(), res)
}

#[test]
fn backtracked_orders_stop_once_their_fix_rate_cannot_finish() {
    // Ladder over free counts: the stop point scales with `free / fixed`, never a cliff.
    for free in [1_usize, 16, 1_024, 1 << 20] {
        let free_u64 = u64::try_from(free).expect("free");
        let budget = free_u64 << 10;
        for fixed in [1_usize, free / 4, free / 2, free] {
            let fixed = fixed.max(1);
            let at_rate = u64::try_from(fixed).expect("fixed") << 10;
            assert!(!super::ranking::projected_overrun(
                at_rate, fixed, free, budget
            ));
            assert!(super::ranking::projected_overrun(
                at_rate + 1,
                fixed,
                free,
                budget
            ));
        }
        assert!(!super::ranking::projected_overrun(0, 0, free, budget));
        assert!(super::ranking::projected_overrun(1, 0, free, budget));
    }
    assert!(!super::ranking::projected_overrun(
        u64::MAX,
        usize::MAX,
        usize::MAX,
        u64::MAX
    ));
}

#[test]
fn fix_counter_counts_each_newly_fixed_ranked_column_once() {
    let mut b = problem::builder::Builder::new();
    let x = b.add_binary().expect("x");
    let y = b.add_binary().expect("y");
    let w = b.add_integer(0, 10).expect("w");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x, 1_i64), (y, 1), (w, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let mut tr = trail::Trail::from_model(&km);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    // `y` is not ranked, so fixing it is not progress.
    let pos_of_col = vec![Some(0), None, Some(1)];
    let mut counter = super::ranking::FixCounter {
        stamp: vec![0; 3],
        generation: 0,
    };

    let start = tr.len();
    let _ = tr.push_decision(trail::Literal::lower(x, 1)).expect("x");
    let _ = tr.propagate(trail::Literal::upper(y, 0), trail::TrailReason::Decision);
    let _ = tr.propagate(trail::Literal::lower(w, 3), trail::TrailReason::Decision);
    assert_eq!(
        super::ranking::count_new_fixes(&tr, start, &pos_of_col, &mut counter, &mut clk),
        1
    );

    // Two entries fix `w`; it counts once.
    let start = tr.len();
    let _ = tr.propagate(trail::Literal::lower(w, 5), trail::TrailReason::Decision);
    let _ = tr.propagate(trail::Literal::upper(w, 5), trail::TrailReason::Decision);
    assert_eq!(
        super::ranking::count_new_fixes(&tr, start, &pos_of_col, &mut counter, &mut clk),
        1
    );
    assert!(clk.spent_sub_ticks() > 0);
}

#[test]
fn orders_share_the_job_budget_without_an_up_front_split() {
    // Infeasible models try every order; a larger job budget never buys less work.
    for (pigeons, holes) in [(3_usize, 2_usize), (5, 4), (8, 7)] {
        let km = pigeonhole_model(pigeons, holes);
        let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let pass = verify::completion_stage::setup::initial_propagation_cap_sub_ticks(&clk, &km);
        let mut prev = 0_u64;
        for passes in [1_u64, 2, 4, 8] {
            let budget = pass.saturating_mul(passes);
            let (spent, res) = lock_fixing_spend(&km, budget);
            assert!(
                res.candidate.is_none(),
                "pigeonhole instances are infeasible"
            );
            assert!(spent >= prev, "{pigeons}x{holes}: {spent} < {prev}");
            prev = spent;
        }
    }
    assert_eq!(super::ranking::order_budget_cap(Some(10_000), 4_000), 4_000);
    assert_eq!(super::ranking::order_budget_cap(Some(3_000), 4_000), 3_000);
    assert_eq!(super::ranking::order_budget_cap(None, 4_000), 4_000);
    assert_eq!(super::ranking::order_budget_cap(Some(0), 4_000), 1);
}

/// `groups` exactly-one rows of `width` binaries plus one capacity row over all columns.
fn assignment_model(groups: usize, width: usize) -> model::Model {
    let mut b = problem::builder::Builder::new();
    let x: Vec<Vec<_>> = (0..groups)
        .map(|_| (0..width).map(|_| b.add_binary().expect("x")).collect())
        .collect();
    let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    for row in &x {
        b.add_linear(
            row.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::eq(1_i64),
            origin,
        )
        .expect("assign");
    }
    b.add_linear(
        x.iter()
            .flatten()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i % width).unwrap_or(0) + 1)),
        problem::scalar::LinearRange::le(i64::try_from(groups.saturating_mul(width)).unwrap()),
        origin,
    )
    .expect("capacity");
    b.add_level(
        problem::objective::Sense::Minimize,
        x.iter()
            .flatten()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from((i * 7) % 11).unwrap_or(0))),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    model::Model::from_problem(&b.build().expect("prob")).expect("km")
}

#[test]
fn one_order_completes_a_full_pass_within_the_stage_job_budget_across_sizes() {
    // Under the pre-LP job budget, the first order completes a full pass at every size.
    let gate = policy::BeforeLpGatePolicy::default();
    for (groups, width) in [(8_usize, 4_usize), (64, 16), (512, 32), (2_048, 64)] {
        let km = assignment_model(groups, width);
        let nnz = u64::try_from(km.total_nnz()).unwrap();
        let ints = u64::try_from(km.num_integer_cols()).unwrap();
        let job_budget = gate.fix_propagate.sub_ticks(nnz, ints) / 2;
        let clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let pass = verify::completion_stage::setup::initial_propagation_cap_sub_ticks(&clk, &km);
        assert!(
            job_budget > pass,
            "{groups}x{width}: the job must afford one priced pass"
        );
        let (spent, res) = lock_fixing_spend(&km, job_budget);
        let cand = res.candidate.expect("one full fixing pass yields a point");
        assert_eq!(cand.values.len(), km.num_cols());
        assert!(
            spent <= job_budget,
            "{groups}x{width}: {spent} > {job_budget}"
        );
    }
}

#[test]
fn lock_fixing_chronological_backtrack_survives_column_permutations() {
    // Test across multiple column permutations of a coupled binary chain where
    // greedy lock/cost preference on `a` fails downstream (`b = 1` vs `b = 0`)
    // and requires unwinding PropFrame back to `a` and flipping to `a = 1`.
    let permutations: [[usize; 5]; 3] = [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 0, 4, 1, 3]];
    for perm in permutations {
        let mut b = problem::builder::Builder::new();
        let raw_cols: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
        let a = raw_cols
            .get(perm.first().copied().unwrap_or(0))
            .copied()
            .expect("a");
        let b_col = raw_cols
            .get(perm.get(1).copied().unwrap_or(0))
            .copied()
            .expect("b");
        let c = raw_cols
            .get(perm.get(2).copied().unwrap_or(0))
            .copied()
            .expect("c");
        let d = raw_cols
            .get(perm.get(3).copied().unwrap_or(0))
            .copied()
            .expect("d");
        let e = raw_cols
            .get(perm.get(4).copied().unwrap_or(0))
            .copied()
            .expect("e");

        b.add_linear(
            [(a, 1_i64), (b_col, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear(
            [(b_col, 1_i64), (a, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_linear(
            [(a, 1_i64), (c, 1_i64), (e, 1_i64)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("c2");
        b.add_cardinality(
            [b_col, d],
            problem::constraint::CardinalitySense::Equal,
            1,
            problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
        )
        .expect("card");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (a, 5_i64),
                (b_col, 4_i64),
                (c, 3_i64),
                (d, 2_i64),
                (e, 1_i64),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let out = run_lock_fixing(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            matches!(out, LockFixingOutcome::Candidate(_)),
            "expected feasible candidate under perm {perm:?}, got {out:?}"
        );
    }
}

fn build_zero_obj_coupled_cover_model(
    items: usize,
    groups: usize,
    k_cap: usize,
    perm_mode: usize,
) -> model::Model {
    let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
    for g in 0..groups {
        let mut covered = Vec::new();
        for p in 0..items {
            let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
            let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
            let skip = if g < k_cap {
                p % k_cap != g && (p == miss_a || p == miss_b)
            } else {
                p == miss_a || p == miss_b
            };
            if !skip {
                covered.push(p);
            }
        }
        group_covers.push(covered);
    }

    let mut x_specs = Vec::new();
    for (g, cov) in group_covers.iter().enumerate() {
        for &p in cov {
            x_specs.push((g, p));
        }
    }
    let n_base = groups + 1;
    let total = n_base + x_specs.len();
    let mut order: Vec<usize> = (0..total).collect();
    match perm_mode {
        1 => order.reverse(),
        2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
        _ => {}
    }

    let mut b = problem::builder::Builder::new();
    let mut logical_to_col = vec![problem::column::Id::new(0); total];
    for &log_idx in &order {
        let cid = if log_idx == groups {
            b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                .expect("tmax")
        } else {
            b.add_binary().expect("bin")
        };
        if let Some(slot) = logical_to_col.get_mut(log_idx) {
            *slot = cid;
        }
    }

    let u_cols: Vec<_> = (0..groups)
        .filter_map(|g| logical_to_col.get(g).copied())
        .collect();
    let t_max = logical_to_col.get(groups).copied().expect("tmax");
    let tag = problem::constraint::Tag::new(0);

    b.add_linear(
        u_cols.iter().map(|&u| (u, 1_i64)),
        problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
        problem::constraint::Origin::Model(tag),
    )
    .expect("u_cap");

    let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
    let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![vec![(t_max, -1_i64)]; groups];

    for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
        let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
        let u_g = u_cols.get(g).copied().expect("u_g");
        b.add_linear(
            [(x_col, 1_i64), (u_g, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("vub");
        if let Some(ir) = item_rows.get_mut(p) {
            ir.push((x_col, 1_i64));
        }
        if let Some(er) = epi_rows.get_mut(g) {
            let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
            er.push((x_col, dur));
        }
    }

    if perm_mode == 1 {
        item_rows.reverse();
        epi_rows.reverse();
    }
    for er in epi_rows {
        b.add_linear(
            er,
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("epi");
    }
    for ir in item_rows {
        b.add_linear(
            ir,
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("item");
    }

    b.add_level(
        problem::objective::Sense::Minimize,
        Vec::<(problem::column::Id, i64)>::new(),
        1_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("l0");

    let prob = b.build().expect("prob");
    model::Model::from_problem(&prob).expect("km")
}

#[test]
fn lock_fixing_solves_zero_obj_coupled_vub_card_across_permutations() {
    for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
        for perm_mode in [0_usize, 1, 2] {
            let km = build_zero_obj_coupled_cover_model(items, groups, k_cap, perm_mode);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let out = run_lock_fixing(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(
                matches!(out, LockFixingOutcome::Candidate(_)),
                "lock_fixing failed for ({items}x{groups}, K={k_cap}, perm={perm_mode}): got {out:?}"
            );
        }
    }
}

#[test]
fn lock_fixing_reserves_completion_budget_on_mixed_integer_model() {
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
        [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("epi");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(z, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let budget = clock::DetClock::work_units_to_sub_ticks(24_576);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
    let out = run_lock_fixing_in_frame(
        &km,
        None,
        &policy::LpBridgePolicy::default(),
        Some(budget),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(
        matches!(out, LockFixingOutcome::Candidate(_)),
        "lock_fixing with frame budget reserve must complete continuous columns: got {out:?}"
    );
}

#[test]
fn order_configs_cover_five_distinct_orders_without_backtrack_cliff() {
    let orders: Vec<(super::FixingOrder, super::PrefRule)> = super::ORDER_CONFIGS
        .iter()
        .map(|c| (c.order, c.pref))
        .collect();
    assert_eq!(orders.len(), 5);
    assert_eq!(
        orders.first().map(|o| o.0),
        Some(super::FixingOrder::LockScore)
    );
    assert_eq!(
        orders.get(4).map(|o| o.0),
        Some(super::FixingOrder::TightRowDegree)
    );
}

#[test]
fn five_corner_unwidened_sweep_repairs_a_bounded_integer_model() {
    // Two-variable bounded integer model where midpoint (5, 5) is immediately feasible
    // (lower=(0,0), upper=(10,10) both violate x0 + x1 == 10 or x0 - x1 == 0? No:
    // x0 + x1 == 10, x0 <= 6, x1 <= 6, min 0: obj-min=(0,0), lower=(0,0), upper=(6,6),
    // midpoint=(3,3) -> exact sweep repairs (3,3) to feasible (4,6)/(5,5)!).
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_integer(0, 6).expect("x0");
    let x1 = b.add_integer(0, 6).expect("x1");
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::eq(10_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("eq10");
    b.add_linear(
        [(x0, 1_i64), (x1, -1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
    )
    .expect("diff_le");
    b.add_linear(
        [(x1, 1_i64), (x0, -1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
    )
    .expect("diff_ge");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let out = run_lock_fixing(
        &km,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(matches!(out, LockFixingOutcome::Candidate(_)));
}

#[test]
fn order_configs_backtrack_and_repair_coupled_binary_constraints() {
    // Coupled binary system with opposing lock biases where sequential passes and
    // chronological backtracking across `ORDER_CONFIGS` discover a valid solution.
    let mut b = problem::builder::Builder::new();
    let x: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
    let c = |idx: usize| x.get(idx).copied().expect("col");
    // x0 + x1 == 1, x1 + x2 == 1, x2 + x3 == 1, x3 + x4 == 1, x4 + x5 == 1, x5 + x0 <= 1
    for i in 0..5 {
        b.add_linear(
            [(c(i), 1_i64), (c(i + 1), 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(i).unwrap_or(0),
            )),
        )
        .expect("eq1");
    }
    b.add_linear(
        [(c(0), 1_i64), (c(5), 1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(5)),
    )
    .expect("le1");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(c(0), 10_i64), (c(2), 1_i64), (c(4), 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
    let out = run_lock_fixing(
        &km,
        None,
        &policy::LpBridgePolicy::default(),
        None,
        frame.clock_mut(),
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(matches!(out, LockFixingOutcome::Candidate(_)));
}

#[test]
fn chronological_backtrack_budget_stops_thrashing_without_holes_across_ladder() {
    // Parametric continuity: across cluster scales, an infeasible/high-cost prefix decision
    // forces real chronological backtracking and `in_backtrack_revisit` re-propagation until
    // the `DetClock` backtrack budget stops unwinding without leaving trail holes or stalling
    // downstream feasible pairs.
    for &clusters in &[2_usize, 6, 12] {
        let mut b = problem::builder::Builder::new();
        // Coupled anti-1-opt 4-variable block (`total_locks = 3` per col) so all 5 single-var
        // corners stop in `interval_sweep` local minima and active orders must execute.
        let p = b.add_binary().expect("p");
        let q = b.add_binary().expect("q");
        let r = b.add_binary().expect("r");
        let w = b.add_binary().expect("w");
        // Intermediate feasible chain (`m = 20 * clusters`, `total_locks = 6` down via
        // compact 3-variable clauses reusing `t` itself, so `t` exceeds half of all columns
        // before `pigeonhole(4, 3)` (`3` locks) and builds a deep `stack` before conflict).
        let chain_len = clusters * 20;
        let t: Vec<_> = (0..chain_len)
            .map(|_| b.add_binary().expect("chain_t"))
            .collect();
        // Coupled conflict core: 4-pigeon / 3-hole block (`total_locks = 3` per col), ranked
        // after `t`, forcing repeated conflicts and unwinds into the chain.
        let mut ph = Vec::with_capacity(12);
        for _ in 0..12 {
            ph.push(b.add_binary().expect("ph"));
        }
        let suffix_pairs = clusters * 4;
        let u: Vec<_> = (0..suffix_pairs)
            .map(|_| b.add_binary().expect("suf_u"))
            .collect();
        let v: Vec<_> = (0..suffix_pairs)
            .map(|_| b.add_binary().expect("suf_v"))
            .collect();

        let mut tag = 0_u32;
        let mut next_tag = || {
            let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
            tag = tag.saturating_add(1);
            out
        };

        b.add_linear(
            [(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            next_tag(),
        )
        .expect("pqrw_sum");
        b.add_linear(
            [(p, 1_i64), (q, -1_i64), (r, 1_i64), (w, -1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            next_tag(),
        )
        .expect("pqrw_alt1");
        b.add_linear(
            [(p, 1_i64), (q, 1_i64), (r, -1_i64), (w, -1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            next_tag(),
        )
        .expect("pqrw_alt2");

        for idx in 0..chain_len {
            if let (Some(&t0), Some(&t1), Some(&t2)) = (
                t.get(idx),
                t.get((idx + 1) % chain_len),
                t.get((idx + 2) % chain_len),
            ) {
                b.add_linear(
                    [(t0, 1_i64), (t1, 1_i64), (t2, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    next_tag(),
                )
                .expect("t_link3");
            }
            if let (Some(&ta), Some(&tb)) = (t.get(idx), t.get((idx + 3) % chain_len))
                && let Some(&tc) = t.get((idx + 6) % chain_len)
            {
                b.add_linear(
                    [(ta, 1_i64), (tb, 1_i64), (tc, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    next_tag(),
                )
                .expect("t_link6");
            }
        }

        // Pigeonhole(4, 3): 4 rows sum==1 across 3 holes, 3 rows sum<=1 across 4 pigeons.
        for pigeon in 0..4_usize {
            let mut terms = Vec::with_capacity(3);
            for hole in 0..3_usize {
                if let Some(&col) = ph.get(pigeon * 3 + hole) {
                    terms.push((col, 1_i64));
                }
            }
            b.add_linear(terms, problem::scalar::LinearRange::eq(1_i64), next_tag())
                .expect("ph_eq");
        }
        for hole in 0..3_usize {
            let mut terms = Vec::with_capacity(4);
            for pigeon in 0..4_usize {
                if let Some(&col) = ph.get(pigeon * 3 + hole) {
                    terms.push((col, 1_i64));
                }
            }
            b.add_linear(terms, problem::scalar::LinearRange::le(1_i64), next_tag())
                .expect("ph_le");
        }

        for (&u_i, &v_i) in u.iter().zip(v.iter()) {
            b.add_linear(
                [(u_i, 1_i64), (v_i, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                next_tag(),
            )
            .expect("suf_eq");
        }

        let mut obj = vec![(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)];
        for &col in &ph {
            obj.push((col, 1_i64));
        }
        for &u_i in &u {
            obj.push((u_i, 1_i64));
        }
        for &v_i in &v {
            obj.push((v_i, 2_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let pass_cap = clock::DetClock::work_units_to_sub_ticks(
            u64::try_from(km.total_nnz()).unwrap_or(1).saturating_mul(6),
        );
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(pass_cap));
        let mut obs = TestObserver::default();
        let res = super::run_lock_fixing_observed(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            super::LockFixingSuiteOpts {
                shared_model: None,
                root_prop: None,
                local_boxes: None,
                frame_budget_sub_ticks: Some(pass_cap),
                defer_completion: false,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
            &mut obs,
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            obs.orders_run >= 1,
            "clusters={clusters}: active_orders must execute"
        );
        assert!(
            obs.backtracks >= 1,
            "clusters={clusters}: gadget must trigger chronological backtracking"
        );
        assert!(
            obs.backtrack_revisit_steps >= 1,
            "clusters={clusters}: unwind must enter in_backtrack_revisit"
        );
        assert!(
            obs.backtrack_budget_hits >= 1,
            "clusters={clusters}: backtrack budget must engage and bound thrashing"
        );
        assert_eq!(
            obs.holes_in_eval_prefix, 0,
            "clusters={clusters}: backtrack stopping must leave zero skipped holes in eval prefix"
        );
        assert!(res.candidate.is_some() || res.partial.is_some());
    }
}

#[test]
fn small_model_unwind_does_not_saturate_on_one_wu_floor() {
    // Small model whose `pass_cost` produces a per-order backtrack budget under 1 WU
    // (`1_024` sub-ticks): Order 0 (`LockScore`) fixes `s = 1` (`total_locks = 3`,
    // `up=1 < down=2`), then `t = 1` (`total_locks = 3`), then hits a double conflict at
    // `(y0, y1, y2)` (`total_locks = 4`). It must unwind `t` (revisiting `y` under
    // `in_backtrack_revisit`) and then unwind `s` to `s = 0` to find `Candidate`; a
    // synthetic 1-WU per-unwind floor would saturate the `< 1 WU` budget on `t` alone.
    let mut b = problem::builder::Builder::new();
    let p = b.add_binary().expect("p");
    let q = b.add_binary().expect("q");
    let r = b.add_binary().expect("r");
    let w = b.add_binary().expect("w");
    let s = b.add_binary().expect("s");
    let t = b.add_binary().expect("t");
    let y0 = b.add_binary().expect("y0");
    let y1 = b.add_binary().expect("y1");
    let y2 = b.add_binary().expect("y2");

    let mut tag = 0_u32;
    let mut mk = || {
        let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
        tag = tag.saturating_add(1);
        out
    };
    // Anti-1-opt 4-var block (`total_locks = 3`) so corners stall before active orders run.
    b.add_linear(
        [(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
        problem::scalar::LinearRange::eq(2_i64),
        mk(),
    )
    .expect("pqrw0");
    b.add_linear(
        [(p, 1_i64), (q, -1_i64), (r, 1_i64), (w, -1_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        mk(),
    )
    .expect("pqrw1");
    b.add_linear(
        [(p, 1_i64), (q, 1_i64), (r, -1_i64), (w, -1_i64)],
        problem::scalar::LinearRange::eq(0_i64),
        mk(),
    )
    .expect("pqrw2");

    // `LockScore` ranks largest `total_locks * 4 + |down - up|` FIRST:
    // `(p,q,r,w)` = 24, `s` = 23 (`4` down + `1` up => `s=1`), `t` = 20 (`4` down + `0` up =>
    // `t=1`), `(y0,y1,y2)` = 13 (`1` down + `2` up). Keep `(a*,b*,d*)` at `1` lock each (`<= 7`)
    // by distributing distinct slack variables across each clause so `s` precedes `t` precedes `y*`.
    let mut s_slack = Vec::with_capacity(8);
    for _ in 0..8 {
        s_slack.push(b.add_binary().expect("s_slack"));
    }
    for pair in s_slack.chunks_exact(2) {
        if let [x0, x1] = *pair {
            b.add_linear(
                [(s, 1_i64), (x0, 1_i64), (x1, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                mk(),
            )
            .expect("s_down");
        }
    }
    let mut t_slack = Vec::with_capacity(8);
    for _ in 0..8 {
        t_slack.push(b.add_binary().expect("t_slack"));
    }
    for pair in t_slack.chunks_exact(2) {
        if let [x0, x1] = *pair {
            b.add_linear(
                [(t, 1_i64), (x0, 1_i64), (x1, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                mk(),
            )
            .expect("t_down");
        }
    }

    // `(y0, y1, y2)`: feasible only when `s = 0` (`y0=1, y1=1, y2=0`), infeasible when `s = 1`.
    // Each `y_i` has 1 down + 2 up => `total_locks = 3`, `primary = 13 < 20 (t) < 23 (s)`.
    b.add_linear(
        [(y0, 1_i64), (y1, 1_i64), (y2, 1_i64)],
        problem::scalar::LinearRange::ge(2_i64),
        mk(),
    )
    .expect("ge2");
    b.add_linear(
        [(y0, 1_i64), (y1, 1_i64), (s, 1_i64)],
        problem::scalar::LinearRange::le(2_i64),
        mk(),
    )
    .expect("le_s");
    b.add_linear(
        [(y1, 1_i64), (y2, 1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        mk(),
    )
    .expect("le1b");
    b.add_linear(
        [(y0, 1_i64), (y2, 1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        mk(),
    )
    .expect("le1c");

    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    // `unit_sub_ticks()` makes `pass_cost` < 16 WU (< 16_384 sub-ticks), so
    // `backtrack_budget_sub_ticks < 1_024` (1 WU). Unwinding `t` then `s` to `s = 0`
    // proves actual sub-tick accounting instead of saturating on a 1-WU unwind floor.
    let prob = b.build().expect("prob");
    let km = model::Model::from_problem(&prob).expect("km");
    let mut clk = clock::DetClock::new(
        clock::WorkerId::new(0),
        clock::FamilyWeights::unit_sub_ticks(),
    );
    let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
    let mut obs = TestObserver::default();
    let res = super::run_lock_fixing_observed(
        &km,
        None,
        &policy::LpBridgePolicy::default(),
        super::LockFixingSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            frame_budget_sub_ticks: None,
            defer_completion: false,
            active_slot: 0,
        },
        None,
        frame.clock_mut(),
        &mut obs,
    )
    .expect("ok");
    let _ = frame.finish();
    assert!(
        obs.min_backtrack_budget_sub_ticks < clock::DetClock::work_units_to_sub_ticks(1),
        "expected < 1 WU backtrack budget on small model, got {}",
        obs.min_backtrack_budget_sub_ticks
    );
    assert!(obs.orders_run >= 1);
    assert!(
        obs.backtracks >= 2,
        "expected >= 2 unwinds (past t to s=0), got {}",
        obs.backtracks
    );
    assert_eq!(obs.holes_in_eval_prefix, 0);
    assert!(res.candidate.is_some());
}

struct TestObserver {
    orders_run: usize,
    backtracks: usize,
    backtrack_revisit_steps: usize,
    backtrack_revisit_flip_steps: usize,
    backtrack_budget_hits: usize,
    max_backtrack_spent_sub_ticks: u64,
    min_backtrack_budget_sub_ticks: u64,
    holes_in_eval_prefix: usize,
    attempted: Vec<bool>,
    deepest_attempted: Vec<bool>,
}

impl Default for TestObserver {
    fn default() -> Self {
        Self {
            orders_run: 0,
            backtracks: 0,
            backtrack_revisit_steps: 0,
            backtrack_revisit_flip_steps: 0,
            backtrack_budget_hits: 0,
            max_backtrack_spent_sub_ticks: 0,
            min_backtrack_budget_sub_ticks: u64::MAX,
            holes_in_eval_prefix: 0,
            attempted: Vec::new(),
            deepest_attempted: Vec::new(),
        }
    }
}

impl super::LockFixingObserver for TestObserver {
    fn on_order_start(&mut self, ranked_len: usize, backtrack_budget_sub_ticks: u64) {
        self.orders_run = self.orders_run.saturating_add(1);
        self.min_backtrack_budget_sub_ticks = self
            .min_backtrack_budget_sub_ticks
            .min(backtrack_budget_sub_ticks);
        self.attempted = vec![false; ranked_len];
        self.deepest_attempted = vec![false; ranked_len];
    }

    fn on_swap(&mut self, a: usize, b: usize) {
        self.attempted.swap(a, b);
    }

    fn on_attempted(&mut self, pos: usize) {
        if let Some(slot) = self.attempted.get_mut(pos) {
            *slot = true;
        }
    }

    fn on_revisit_step(&mut self) {
        self.backtrack_revisit_steps = self.backtrack_revisit_steps.saturating_add(1);
    }

    fn on_revisit_flip_step(&mut self) {
        self.backtrack_revisit_flip_steps = self.backtrack_revisit_flip_steps.saturating_add(1);
    }

    fn on_backtrack_budget_hit(&mut self) {
        self.backtrack_budget_hits = self.backtrack_budget_hits.saturating_add(1);
    }

    fn on_snapshot_deepest(&mut self) {
        self.deepest_attempted = self.attempted.clone();
    }

    fn on_unwind_from(&mut self, pos: usize) {
        if let Some(tail) = self.attempted.get_mut(pos..) {
            tail.fill(false);
        }
    }

    fn on_order_finish(
        &mut self,
        backtracks: usize,
        backtrack_spent_sub_ticks: u64,
        use_deepest: bool,
        deepest_pos: usize,
        pos: usize,
    ) {
        self.backtracks = self.backtracks.saturating_add(backtracks);
        self.max_backtrack_spent_sub_ticks = self
            .max_backtrack_spent_sub_ticks
            .max(backtrack_spent_sub_ticks);
        let (check_slice, limit) = if use_deepest {
            (
                self.deepest_attempted.as_slice(),
                deepest_pos.min(self.deepest_attempted.len()),
            )
        } else {
            (self.attempted.as_slice(), pos.min(self.attempted.len()))
        };
        let holes = check_slice
            .get(..limit)
            .map_or(0, |s| s.iter().filter(|&&seen| !seen).count());
        self.holes_in_eval_prefix = self.holes_in_eval_prefix.saturating_add(holes);
    }
}

#[test]
fn pick_best_guard_skips_unranked_hub_columns() {
    let mut b = problem::builder::Builder::new();
    let u = b.add_binary().expect("u");
    let x = b.add_binary().expect("x");
    b.add_linear_domain(
        vec![(u, -1), (x, 1)],
        milp_core::domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let tr = trail::Trail::from_model(&km);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let tracker = super::guard_cover::GuardCoverTracker {
        hub_cols: vec![u.slot(), x.slot()],
        hub_enable_val: vec![Some(1), Some(1)],
        hub_rows: vec![vec![0], vec![]],
        row_covered: vec![0],
        hub_active: vec![false, false],
        uncovered_rows: 1,
        undo_log: Vec::new(),
        hub_undo: Vec::new(),
        base_entries_len: 0,
        synced_entries: 0,
    };
    // `u` is unranked (`None`), so `pick_best_guard` must skip it instead of returning `usize::MAX`.
    let pos_of_col = vec![None, Some(0)];
    assert_eq!(
        tracker.pick_best_guard(&pos_of_col, 0, &tr, &km, &mut clk),
        None
    );
}

#[test]
fn order_loop_flushes_pending_rollback_work_on_budget_expired_and_unwind_exits() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    let x3 = b.add_binary().expect("x3");
    let mut tag = 0_u32;
    let mut mk = || {
        let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
        tag = tag.saturating_add(1);
        out
    };
    // x0 = 0 forces x1 = 1, x2 = 1, x3 = 1, then conflicts on x2 + x3 <= 1.
    b.add_linear(
        [(x0, 1_i64), (x1, 1_i64)],
        problem::scalar::LinearRange::ge(1_i64),
        mk(),
    )
    .expect("c0");
    b.add_linear(
        [(x1, -1_i64), (x2, 1_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        mk(),
    )
    .expect("c1");
    b.add_linear(
        [(x2, -1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::ge(0_i64),
        mk(),
    )
    .expect("c2");
    b.add_linear(
        [(x2, 1_i64), (x3, 1_i64)],
        problem::scalar::LinearRange::le(1_i64),
        mk(),
    )
    .expect("c3");
    // x0 = 1 also forces a conflict via x0 + x1 <= 1 and x1 >= 1 after x0 = 1 -> unwind/exit.
    b.add_linear(
        [(x0, 1_i64), (x1, -1_i64)],
        problem::scalar::LinearRange::le(0_i64),
        mk(),
    )
    .expect("c4");
    b.add_level(
        problem::objective::Sense::Minimize,
        [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");

    let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
    let km_arc = std::sync::Arc::new(km.clone());

    // Case 1: BudgetExpired exit from `run_fixing_order_loop` must leave zero pending ops.
    let mut clk = clock::DetClock::new(
        clock::WorkerId::new(0),
        clock::FamilyWeights::unit_sub_ticks(),
    );
    let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
    let metrics = super::ranking::compute_order_metrics(&km, 0, &mut clk);
    let mut prop =
        milp_model::kernel::propagation::Propagation::new(std::sync::Arc::clone(&km_arc));
    let mut cur_trail = trail::Trail::from_model(&km);
    let mut guard_tracker = super::guard_cover::GuardCoverTracker::build(&km, &st, &mut clk);
    let mut fix_counter = super::ranking::FixCounter {
        stamp: vec![0; km.num_cols()],
        generation: 0,
    };
    let mut ranked = vec![0, 1, 2, 3];
    let mut pos_of_col = vec![Some(0), Some(1), Some(2), Some(3)];
    let env = super::order_loop::OrderLoopEnv {
        km: &km,
        st: &st,
        metrics: &metrics,
        level_id: problem::objective::LevelId::new(0),
        cfg: super::OrderConfig {
            order: super::FixingOrder::LockScore,
            pref: super::PrefRule::LocksThenCost,
        },
        order_cap: 100_000,
        prop_budget_sub_ticks: 1,
        backtrack_budget_sub_ticks: 1,
        initial_prop_ok: true,
        ncols_ops: 4,
    };
    let mut state = super::order_loop::OrderLoopState {
        ranked: &mut ranked,
        pos_of_col: &mut pos_of_col,
        cur_trail: &mut cur_trail,
        prop: &mut prop,
        guard_tracker: &mut guard_tracker,
        fix_counter: &mut fix_counter,
    };
    let mut obs = TestObserver::default();
    let _ = super::order_loop::run_fixing_order_loop(&env, &mut state, &mut obs, None, &mut clk)
        .expect("order loop ok");
    let prop_after = clk.family_count(clock::CounterFamily::Propagation);
    let scan_after = clk.family_count(clock::CounterFamily::Scan);
    prop.record_pending_work(&mut clk);
    assert_eq!(
        clk.family_count(clock::CounterFamily::Propagation),
        prop_after,
        "BudgetExpired exit must not leave uncharged propagation ops pending"
    );
    assert_eq!(
        clk.family_count(clock::CounterFamily::Scan),
        scan_after,
        "BudgetExpired exit must not leave uncharged scan ops pending"
    );

    // Case 2: Conflict + stack unwind exit must also leave zero pending ops.
    // Use pigeonhole(4, 3) where early assignments commit frames before downstream double conflicts unwind.
    let km2 = pigeonhole_model(4, 3);
    let mut clk2 = clock::DetClock::new(
        clock::WorkerId::new(0),
        clock::FamilyWeights::unit_sub_ticks(),
    );
    let st2 = milp_model::kernel::structure::Structure::extract_from_model(&km2, &mut clk2);
    let metrics2 = super::ranking::compute_order_metrics(&km2, 0, &mut clk2);
    let mut prop2 =
        milp_model::kernel::propagation::Propagation::new(std::sync::Arc::new(km2.clone()));
    let mut cur_trail2 = trail::Trail::from_model(&km2);
    let mut guard_tracker2 = super::guard_cover::GuardCoverTracker::build(&km2, &st2, &mut clk2);
    let mut fix_counter2 = super::ranking::FixCounter {
        stamp: vec![0; km2.num_cols()],
        generation: 0,
    };
    let mut rank_keys2 = Vec::new();
    let mut ranked2 = Vec::new();
    super::ranking::rank_free_integers_into(
        &km2,
        &st2,
        &cur_trail2,
        &metrics2,
        super::FixingOrder::LockScore,
        &mut rank_keys2,
        &mut ranked2,
        &mut clk2,
    );
    let mut pos_of_col2: Vec<Option<usize>> = vec![None; km2.num_cols()];
    for (idx, &c) in ranked2.iter().enumerate() {
        if let Some(slot) = pos_of_col2.get_mut(c) {
            *slot = Some(idx);
        }
    }
    let env2 = super::order_loop::OrderLoopEnv {
        km: &km2,
        st: &st2,
        metrics: &metrics2,
        level_id: problem::objective::LevelId::new(0),
        cfg: super::OrderConfig {
            order: super::FixingOrder::LockScore,
            pref: super::PrefRule::LocksThenCost,
        },
        order_cap: 1_000_000,
        prop_budget_sub_ticks: 1_000_000,
        backtrack_budget_sub_ticks: 1_000_000,
        initial_prop_ok: true,
        ncols_ops: u64::try_from(km2.num_cols()).unwrap_or(u64::MAX),
    };
    let mut state2 = super::order_loop::OrderLoopState {
        ranked: &mut ranked2,
        pos_of_col: &mut pos_of_col2,
        cur_trail: &mut cur_trail2,
        prop: &mut prop2,
        guard_tracker: &mut guard_tracker2,
        fix_counter: &mut fix_counter2,
    };
    let mut obs2 = TestObserver::default();
    let res2 =
        super::order_loop::run_fixing_order_loop(&env2, &mut state2, &mut obs2, None, &mut clk2)
            .expect("order loop ok");
    assert!(
        res2.backtracks >= 1,
        "expected at least one stack unwind, got {}",
        res2.backtracks
    );
    let prop_after2 = clk2.family_count(clock::CounterFamily::Propagation);
    let scan_after2 = clk2.family_count(clock::CounterFamily::Scan);
    prop2.record_pending_work(&mut clk2);
    assert_eq!(
        clk2.family_count(clock::CounterFamily::Propagation),
        prop_after2,
        "unwind exit must not leave uncharged propagation ops pending"
    );
    assert_eq!(
        clk2.family_count(clock::CounterFamily::Scan),
        scan_after2,
        "unwind exit must not leave uncharged scan ops pending"
    );
}
