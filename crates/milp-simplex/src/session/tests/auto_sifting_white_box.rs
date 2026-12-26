//! White-box unit tests for automatic method selection, sifting, and copy-debt accounting.

use std::sync::Arc;

use milp_core::clock;

use crate::model::{builder, column, fixture, row};
use crate::{policy, session, solve};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub(super) fn build_wide_sifting_lp(
    rows: u32,
    cols: u32,
    include_unbounded_mix: bool,
    dense_rows: bool,
    seed: u64,
) -> Arc<crate::model::Model> {
    let mut b = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(cols as usize);
    let mut x_ref = Vec::with_capacity(cols as usize);
    for j in 0..cols {
        let cid = if include_unbounded_mix && j % 7 == 0 {
            b.steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                .unwrap()
        } else if include_unbounded_mix && j % 5 == 0 {
            b.steered(
                fixture::bounds(0, 10_000),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap()
        } else {
            b.column(fixture::bounds(0, 10)).unwrap()
        };
        col_ids.push(cid);
        let h = splitmix64(seed ^ u64::from(j));
        x_ref.push(if j < rows.saturating_mul(2) {
            i64::try_from(h % 4).unwrap_or(1)
        } else {
            0
        });
    }

    let nnz_per_row = if dense_rows {
        (cols / 4).clamp(6, 512)
    } else {
        4.min(cols)
    };
    for i in 0..rows {
        let mut terms_map = std::collections::BTreeMap::new();
        let step = (cols / nnz_per_row.max(1)).max(1);
        for t in 0..nnz_per_row {
            let col_idx = (i.saturating_mul(5) + t.saturating_mul(step) + t) % cols;
            let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx));
            let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
            let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
            if let Some(&cid) = col_ids.get(col_idx as usize) {
                terms_map.entry(cid).or_insert(coeff);
            }
        }
        if terms_map.is_empty()
            && let Some(&cid) = col_ids.first()
        {
            terms_map.insert(cid, 1);
        }
        let rhs: i64 = terms_map
            .iter()
            .map(|(cid, &c)| {
                let s = usize::try_from(cid.get()).unwrap_or(0);
                c * x_ref.get(s).copied().unwrap_or(0)
            })
            .sum();
        let range = match i % 3 {
            0 => row::Range::AtLeast(rhs),
            1 => row::Range::AtMost(rhs),
            _ => row::Range::Equal(rhs),
        };
        b.row(fixture::terms(terms_map), range).unwrap();
    }

    if include_unbounded_mix {
        for (j, &cid) in col_ids.iter().enumerate() {
            if j % 7 == 0 {
                let mut p = (j + 1) % col_ids.len();
                while (p % 7 == 0 || p % 5 == 0) && p != j {
                    p = (p + 1) % col_ids.len();
                }
                if let Some(&partner) = col_ids.get(p) {
                    let rhs =
                        2 * x_ref.get(j).copied().unwrap_or(0) + x_ref.get(p).copied().unwrap_or(0);
                    let mut m = std::collections::BTreeMap::new();
                    m.insert(cid, 2_i64);
                    if partner != cid {
                        m.insert(partner, 1_i64);
                    }
                    b.row(fixture::terms(m), row::Range::Equal(rhs)).unwrap();
                }
            }
        }
    }

    let mut obj = Vec::with_capacity(cols as usize);
    for (j, &cid) in col_ids.iter().enumerate() {
        let h = splitmix64(seed ^ 0xA1B2_C3D4 ^ u64::from(j as u32));
        let mag = 1 + i64::try_from(h % 9).unwrap_or(1);
        let cost = if include_unbounded_mix && j % 5 == 0 && j % 7 != 0 {
            mag
        } else if j % 4 == 0 {
            -mag
        } else {
            mag
        };
        obj.push((cid, cost));
    }
    let (b, _) = b.objective(fixture::terms(obj)).unwrap();
    Arc::new(b.build())
}

fn build_dual_feasible_wide_lp(rows: u32, cols: u32, seed: u64) -> Arc<crate::model::Model> {
    let mut b = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(cols as usize);
    let mut x_ref = Vec::with_capacity(cols as usize);
    for j in 0..cols {
        if j >= rows && j % 4 == 0 {
            col_ids.push(b.column(fixture::bounds(-10, 0)).unwrap());
            x_ref.push(-10);
        } else if j < rows {
            col_ids.push(b.column(fixture::bounds(0, 10)).unwrap());
            x_ref.push(5);
        } else {
            col_ids.push(b.column(fixture::bounds(0, 10)).unwrap());
            x_ref.push(0);
        }
    }
    let nnz_per_row = 512_u32.min(cols.max(1));
    let step = (cols / nnz_per_row.max(1)).max(1);
    for i in 0..rows {
        let mut terms_map = std::collections::BTreeMap::new();
        for t in 0..nnz_per_row {
            let col_idx = (i.saturating_mul(5) + t.saturating_mul(step) + t) % cols;
            let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx));
            let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
            let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
            if let Some(&cid) = col_ids.get(col_idx as usize) {
                terms_map.entry(cid).or_insert(coeff);
            }
        }
        // Dominant positive covering column `i < rows` ensures positive `rhs` on every row
        // (`p_frac == 1.0`) and keeps `W_0` primal feasible regardless of excluded `N_off`.
        if let Some(&cid) = col_ids.get(i as usize) {
            terms_map.insert(cid, 500_i64);
        }
        let rhs: i64 = terms_map
            .iter()
            .map(|(cid, &c)| c * x_ref.get(cid.get() as usize).copied().unwrap_or(0))
            .sum();
        let range = if i % 2 == 0 {
            row::Range::AtLeast(rhs)
        } else {
            row::Range::Equal(rhs)
        };
        b.row(fixture::terms(terms_map), range).unwrap();
    }
    let obj: Vec<_> = col_ids
        .iter()
        .enumerate()
        .map(|(j, &cid)| {
            let cost = if j < rows as usize {
                1_i64
            } else if j % 4 == 0 {
                20_i64
            } else {
                100_i64
            };
            (cid, cost)
        })
        .collect();
    let (b, _) = b.objective(fixture::terms(obj)).unwrap();
    Arc::new(b.build())
}

#[test]
fn sifting_dual_sub_settles_copied_debt_once_and_preserves_cold_auto_dual_feasibility() {
    // Initially dual-feasible wide finite-boxed LP containing negative lower-endpoint columns
    // (`[-10, 0]` with `|l| > |u|`, dual-feasible at `Lower`): under `Method::Auto`
    // (`Crash::Off`), `Session` must not prematurely call `reposition_for_primal_cold` before
    // `Sifting::start` evaluates `can_start_dual_sub`, must finish via `DualSub`, settle owed
    // `copied` debt strictly once across resume/Budget yields, and match `Dual`.
    let model = build_dual_feasible_wide_lp(200, 12_000, 0xCAFE_1234);

    let auto_pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            crash: policy::Crash::Off,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let req = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(20_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };

    let mut clk_debt = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut single = session::Session::new(Arc::clone(&model), auto_pol);
    single.shared_basis_mut().owe_copied(1_000);
    let single_val = match single.solve_with_clock(req, None, &mut clk_debt).unwrap() {
        solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
        other => panic!("auto cold sifting failed: {other:?}"),
    };
    assert_eq!(single.last_engine(), session::ActiveEngine::Sifting);
    assert_eq!(
        single.effective_last_engine(),
        session::ActiveEngine::Dual,
        "cold Auto on bounded negative-cost LP must preserve dual feasibility and finish via DualSub"
    );
    assert_eq!(single.shared_basis().pending_copied(), 0);

    let mut clk_clean =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut no_debt = session::Session::new(Arc::clone(&model), auto_pol);
    assert!(matches!(
        no_debt.solve_with_clock(req, None, &mut clk_clean).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let engine_diff = clk_debt
        .view()
        .family_count(clock::CounterFamily::Engine)
        .saturating_sub(clk_clean.view().family_count(clock::CounterFamily::Engine));
    assert_eq!(
        engine_diff, 1_000,
        "DualSub must charge copied debt strictly once (observed engine diff {engine_diff})"
    );

    // Also check chunked `Budget` yields with `owe_copied_for_method` under `DualSub`:
    // `copied` is settled once on the very first yield (both dual & primal copied become 0)
    // and never double-charged across subsequent `Budget` resumes.
    let mut clk_clean_chunk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut clean_chunk = session::Session::new(Arc::clone(&model), auto_pol);
    loop {
        let step_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(20_000))
                .with_work(clock::QuantizedCap::from_ticks(1)),
        )
        .with_bound(solve::Bound::SteeringOnly);
        match clean_chunk
            .solve_with_clock(step_req, None, &mut clk_clean_chunk)
            .unwrap()
        {
            solve::Outcome::Optimal(_) => break,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => continue,
            other => panic!("unexpected clean_chunk DualSub outcome: {other:?}"),
        }
    }

    let mut clk_chunk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut chunked = session::Session::new(Arc::clone(&model), auto_pol);
    chunked.shared_basis_mut().owe_copied(1_000);
    let mut yields = 0_u32;
    let chunk_val = loop {
        let step_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(20_000))
                .with_work(clock::QuantizedCap::from_ticks(1)),
        )
        .with_bound(solve::Bound::SteeringOnly);
        match chunked
            .solve_with_clock(step_req, None, &mut clk_chunk)
            .unwrap()
        {
            solve::Outcome::Optimal(_) => {
                break chunked
                    .solve_with_clock(req, None, &mut clk_chunk)
                    .ok()
                    .and_then(|out| match out {
                        solve::Outcome::Optimal(v) => {
                            Some(v.safe().unwrap().unwrap().value().approximate())
                        }
                        _ => None,
                    })
                    .unwrap();
            }
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => {
                yields = yields.saturating_add(1);
                if yields == 1 {
                    assert_eq!(chunked.shared_basis().pending_copied(), 0);
                }
                assert!(yields < 2_000);
            }
            other => panic!("unexpected chunked DualSub outcome: {other:?}"),
        }
    };
    assert!(yields >= 2, "expected multiple 1-tick yields in DualSub");
    assert_eq!(chunk_val.to_bits(), single_val.to_bits());
    assert_eq!(chunked.shared_basis().pending_copied(), 0);
    let chunk_engine = clk_chunk.view().family_count(clock::CounterFamily::Engine);
    let clean_chunk_engine = clk_clean_chunk
        .view()
        .family_count(clock::CounterFamily::Engine);
    let chunk_diff = chunk_engine.saturating_sub(clean_chunk_engine);
    assert!(
        (1_000..2_000).contains(&chunk_diff),
        "chunked DualSub copied mismatch: yields={yields}, chunk={chunk_engine}, clean_chunk={clean_chunk_engine}, diff={chunk_diff}"
    );

    let dual_val = match session::Session::new(model, policy::SimplexPolicy::default())
        .solve(req)
        .unwrap()
    {
        solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
        other => panic!("dual check failed: {other:?}"),
    };
    assert!((single_val - dual_val).abs() <= 1e-8 * (1.0 + dual_val.abs()));
}

#[test]
fn sifting_auto_cold_model_has_no_step_cliff_around_zero_primal_infeasibility() {
    // Verify smooth break-even behavior across adjacent `init_primal = 0, 1, 2` on a wide
    // matrix: `should_sift_cold` must never suffer a sudden 16x discontinuity at a single row.
    let wide = build_wide_sifting_lp(200, 12_000, false, true, 0xAAAA_5555);
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let d0 = session::auto::tests::should_sift_cold(&wide, &pol, (0, 2_000));
    let d1 = session::auto::tests::should_sift_cold(&wide, &pol, (1, 2_000));
    let d2 = session::auto::tests::should_sift_cold(&wide, &pol, (2, 2_000));
    // On a wide m=200 matrix with 2000 dual violations, all of (0, 1, 2) agree without flipping
    // solely at init_primal == 0 vs init_primal == 1.
    assert_eq!(d0, d1);
    assert_eq!(d1, d2);
}

#[test]
fn auto_cold_upper_bound_dominates_and_avoids_dual_scan_work() {
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };

    // 1. Verify exact upper-bound soundness (`!can_sift_cold_upper_bound => !should_sift_cold`)
    // across a ladder of matrix shapes and all feasibility extreme combinations.
    let shapes = [
        (20_u32, 40_u32),
        (64, 128),
        (220, 1_820),
        (520, 4_520),
        (200, 12_000),
    ];
    for (rows, cols) in shapes {
        let m = build_wide_sifting_lp(rows, cols, true, true, 0x1357_2468 ^ u64::from(cols));
        let ub = session::auto::tests::can_sift_cold_upper_bound(&m, &pol);
        if !ub {
            for p in [0_u64, 1, u64::from(rows / 2), u64::from(rows)] {
                for d in [0_u64, 1, u64::from(cols / 2), u64::from(cols)] {
                    assert!(
                        !session::auto::tests::should_sift_cold(&m, &pol, (p, d)),
                        "upper bound false yet should_sift_cold true on ({rows}, {cols}) at ({p}, {d})"
                    );
                }
            }
        }
    }

    // 2. Non-siftable LP routes to Dual in O(1) with ZERO extra DetClock work.
    let non_sift = build_wide_sifting_lp(40, 80, true, false, 0xCAFE_9001);
    assert!(!session::auto::tests::can_sift_cold_upper_bound(
        &non_sift, &pol
    ));

    let mut dual_pol = pol;
    dual_pol.dispatch.method = policy::Method::Dual;
    let mut auto_sess = session::Session::new(Arc::clone(&non_sift), pol);
    let mut dual_sess = session::Session::new(non_sift, dual_pol);

    let mut auto_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut dual_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(5_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let auto_out = auto_sess
        .solve_with_clock(req, None, &mut auto_clk)
        .unwrap();
    let dual_out = dual_sess
        .solve_with_clock(req, None, &mut dual_clk)
        .unwrap();
    assert!(matches!(auto_out, solve::Outcome::Optimal(_)));
    assert!(matches!(dual_out, solve::Outcome::Optimal(_)));
    assert_eq!(auto_sess.last_engine(), session::ActiveEngine::Dual);
    assert_eq!(
        auto_clk.view().spent_sub_ticks(),
        dual_clk.view().spent_sub_ticks(),
        "Method::Auto charged extra work ticks when falling directly back to Dual"
    );
    assert_eq!(auto_sess.counters().pivots, dual_sess.counters().pivots);

    // 3. On wide matrices, dual-feasible DualSub seeds sift cleanly while heavy dual-infeasible
    // PrimalSub seeds reflect the 2.2x primal subproblem pivot penalty.
    let wide = build_wide_sifting_lp(200, 12_000, false, true, 0x5555_AAAA);
    assert!(session::auto::tests::should_sift_cold(
        &wide,
        &pol,
        (200, 0)
    ));
    assert!(!session::auto::tests::should_sift_cold(
        &wide,
        &pol,
        (200, 6_000)
    ));
}

#[test]
fn auto_cold_penalizes_nonzero_resting_bounds_smoothly() {
    let wide = build_wide_sifting_lp(200, 12_000, false, true, 0x9999_1111);
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    assert!(session::auto::tests::should_sift_cold_with_nonzero(
        &wide,
        &pol,
        (200, 0, 0)
    ));
    // Smooth degradation across rising non-zero resting counts without a binary cliff.
    let s_half = session::auto::tests::should_sift_cold_with_nonzero(&wide, &pol, (200, 0, 6_000));
    assert!(!session::auto::tests::should_sift_cold_with_nonzero(
        &wide,
        &pol,
        (200, 0, 12_000)
    ));
    // Ensure zero-rest and mid-range remain consistent with monotonic penalty.
    if !s_half {
        assert!(!session::auto::tests::should_sift_cold_with_nonzero(
            &wide,
            &pol,
            (200, 0, 9_000)
        ));
    }
}

#[test]
fn dual_sub_bailout_routes_extreme_wide_to_primal_and_moderate_to_dual() {
    let sifting = policy::SiftingPolicy::default();
    let moderate = build_wide_sifting_lp(2_000, 120_000, false, true, 0x2222_3333);
    let extreme = build_wide_sifting_lp(500, 90_000, false, true, 0x4444_5555);
    assert!(!session::auto::should_fallback_to_primal_sifting(
        &moderate, &sifting
    ));
    assert!(session::auto::should_fallback_to_primal_sifting(
        &extreme, &sifting
    ));
}

#[test]
fn auto_cold_steered_column_applies_primal_sub_cost_model() {
    // Large-m wide model (`2_000 x 120_000`) where unsteered `DualSub` easily wins, whereas a
    // steered/free structural column scales Phase-I LU-fill and threshold smoothly with `p_frac`:
    // heavy primal infeasibility (`init_primal = 2_000`) stays on `Dual`, while near-feasible
    // `[0, +inf)` LPs (`init_primal = 10`) still select `Sifting`.
    let large_m_wide = build_wide_sifting_lp(2_000, 120_000, false, true, 0x3333_4444);
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    assert!(session::auto::tests::should_sift_cold_with_nonzero(
        &large_m_wide,
        &pol,
        (2_000, 0, 0)
    ));
    assert!(session::auto::tests::should_sift_cold_steered(
        &large_m_wide,
        &pol,
        (10, 0, 0)
    ));
    assert!(!session::auto::tests::should_sift_cold_steered(
        &large_m_wide,
        &pol,
        (2_000, 0, 0)
    ));
}

#[test]
fn auto_hold_resume_drains_shared_copy_debt_once() {
    let model = build_wide_sifting_lp(12, 36, false, false, 0x2468_1357);
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::PreferDualOnWarm,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut sess = session::Session::new(model, pol);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let held = sess.hold();
    assert!(sess.shared_basis().pending_copied() > 0);
    // Put the copied debt back as `hold()` did, resume, and solve again.
    let mut sess2 = session::Session::new(
        build_wide_sifting_lp(12, 36, false, false, 0x2468_1357),
        pol,
    );
    assert!(matches!(
        sess2.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let h2 = sess2.hold();
    sess2.resume(&h2).unwrap();
    assert!(matches!(
        sess2.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(sess2.last_engine(), session::ActiveEngine::Dual);
    assert_eq!(sess2.shared_basis().pending_copied(), 0);
    let _ = held;
}

#[test]
fn auto_cold_reads_nonzero_resting_bounds_from_domain_and_guards_wide_complement() {
    // Wide matrix where every nonbasic column rests at non-zero finite lower bound `[1, 5]`
    // and nonnegative cost `c_j >= 1`: before `solve()`, `state.primal()` is zeroed, so
    // `select_cold` must inspect `state.domain().bounds()` to route to `Dual` immediately.
    let (rows, cols) = (200_u32, 12_000_u32);
    let mut b = builder::Builder::new();
    let col_ids: Vec<_> = (0..cols)
        .map(|_| b.column(fixture::bounds(1, 5)).unwrap())
        .collect();
    for i in 0..rows {
        let mut terms = std::collections::BTreeMap::new();
        for t in 0..512_u32 {
            let col_idx = (i.saturating_mul(7) + t.saturating_mul(23)) % cols;
            if let Some(&cid) = col_ids.get(col_idx as usize) {
                terms.entry(cid).or_insert(1_i64);
            }
        }
        let rhs = i64::try_from(terms.len()).unwrap_or(1) * 2;
        b.row(fixture::terms(terms), row::Range::Equal(rhs))
            .unwrap();
    }
    let obj: Vec<_> = col_ids
        .iter()
        .enumerate()
        .map(|(j, &cid)| (cid, 1 + i64::try_from(j % 5).unwrap_or(0)))
        .collect();
    let (b, _) = b.objective(fixture::terms(obj)).unwrap();
    let wide_nonzero = Arc::new(b.build());

    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    assert!(session::auto::exceeds_sift_upper_bound(
        &wide_nonzero,
        &pol.sifting
    ));
    let mut sess = session::Session::new(wide_nonzero, pol);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)));
    let _ = sess.solve(req).unwrap();
    assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);

    let narrow = build_wide_sifting_lp(40, 80, false, false, 0x7777_8888);
    assert!(!session::auto::exceeds_sift_upper_bound(
        &narrow,
        &pol.sifting
    ));
}

#[test]
fn auto_reports_a_state_that_does_not_fit_its_model() {
    let pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let wide = build_wide_sifting_lp(200, 12_000, false, true, 0x5151_2323);
    assert!(session::auto::exceeds_sift_upper_bound(&wide, &pol.sifting));
    let select = |state_of: &session::Session| {
        session::auto::select_engine(
            &wide,
            &state_of.body.state,
            &state_of.body.basis,
            &pol,
            (
                session::driver::Continuation::Fresh,
                session::ActiveEngine::Dual,
                session::ActiveEngine::Dual,
                session::auto::BasisWarmth::Cold,
            ),
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
    };

    assert!(select(&session::Session::new(Arc::clone(&wide), pol)).is_ok());
    // Fewer rows, then fewer columns, than the model asks about.
    for (rows, cols) in [(12, 12_000), (12, 36)] {
        let small = build_wide_sifting_lp(rows, cols, false, false, 0x5151_2323);
        let fault = select(&session::Session::new(small, pol)).unwrap_err();
        assert_eq!(fault.at(), "partition::status");
    }
}

#[test]
fn single_copy_debt_not_double_charged_across_hold_resume_load_and_auto_engine_switches() {
    let model = build_wide_sifting_lp(12, 36, false, false, 0x1122_3344);
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
    let auto_pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::Strict,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };

    // 1. `hold` + `resume` + `set_method` switching across Primal/Dual/Sifting settles once.
    let mut sess = session::Session::new(Arc::clone(&model), auto_pol);
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let hold_fp = sess.hold_footprint();
    let held = sess.hold();
    sess.resume(&held).unwrap();
    let expected_debt = hold_fp.saturating_add(sess.resume_footprint());
    sess.set_method(policy::Method::Primal).unwrap();
    sess.set_method(policy::Method::Dual).unwrap();
    sess.set_method(policy::Method::Auto).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    sess.settle_copies(&mut clk);
    assert_eq!(
        clk.view().family_count(clock::CounterFamily::Engine),
        expected_debt
    );
    assert_eq!(sess.shared_basis().pending_copied(), 0);

    // 2. `load` after `hold`/`resume` settles debt cleanly across engine switches.
    let snap = sess.basis(crate::session::snapshot::Weights::Drop);
    sess.load(&snap).unwrap();
    let load_debt = sess.shared_basis().pending_copied();
    assert!(load_debt > 0);
    sess.set_method(policy::Method::Sifting).unwrap();
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(sess.shared_basis().pending_copied(), 0);
}
