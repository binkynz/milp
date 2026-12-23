//! Unit tests for column sifting: working-set maintenance, outer pricing, dual subproblem
//! setup, exact optimality/infeasibility parity, prefix determinism, and diversion guards.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;

use super::*;
use crate::model::{builder, column, fixture, row, term};
use crate::session::snapshot;
use crate::state;
use crate::{basis, counter, dual, policy, primal, scale, session, slot, solve};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn build_wide_lp(rows: u32, cols: u32, dual_feasible: bool, seed: u64) -> Arc<model::Model> {
    let mut b = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(cols as usize);
    let mut x_ref = Vec::with_capacity(cols as usize);

    for j in 0..cols {
        let cid = b.column(column::Bounds::new(0, 10).unwrap()).unwrap();
        col_ids.push(cid);
        let h = splitmix64(seed ^ u64::from(j));
        x_ref.push(if j < rows.saturating_mul(2) {
            i64::try_from(h % 4).unwrap_or(1)
        } else {
            0
        });
    }

    let nnz_per_row = (cols / 8).clamp(4, 32).min(cols);
    let step = (cols / nnz_per_row.max(1)).max(1);
    for i in 0..rows {
        let mut entries = BTreeMap::new();
        for t in 0..nnz_per_row {
            let col_idx = (i.saturating_mul(5) + t.saturating_mul(step) + t) % cols;
            let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx));
            let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
            let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
            if let Some(&cid) = col_ids.get(col_idx as usize) {
                entries.entry(cid).or_insert(coeff);
            }
        }
        let rhs: i64 = entries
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
        b.row(term::Terms::from_values(entries).unwrap(), range)
            .unwrap();
    }

    let mut obj = Vec::with_capacity(cols as usize);
    for (j, &cid) in col_ids.iter().enumerate() {
        let h = splitmix64(seed ^ 0xA1B2_C3D4 ^ u64::from(j as u32));
        let mag = 1 + i64::try_from(h % 9).unwrap_or(1);
        let cost = if dual_feasible || j % 4 != 0 {
            mag
        } else {
            -mag
        };
        obj.push((cid, cost));
    }
    let (ready, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
    Arc::new(ready.build())
}

fn sifting_policy(strategy: policy::SiftingStrategy) -> policy::SimplexPolicy {
    let mut pol = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            method: policy::Method::Sifting,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    pol.sifting.strategy = strategy;
    pol
}

fn full_request() -> solve::Request {
    solve::Request::new(solve::Budget::new(solve::Pivots::new(20_000)))
}

#[test]
fn working_set_init_norms_and_chunked_seed_construction() {
    // Use > SEED_BATCH (512) columns so both norm initialization and seed selection span chunks.
    let rows = 8_u32;
    let cols = 600_u32;
    let model = build_wide_lp(rows, cols, true, 0x51F7_0001);
    let scaling = scale::Scaling::new(&model);
    let st = state::State::slack(&model, &scaling);

    let mut ws = ws::WorkingSet::new(cols, rows);
    assert_eq!(ws.structurals(), cols);
    assert_eq!(ws.active_len(), 0);
    assert!(!ws.is_active(slot::Var::from_slot(0)));
    assert!(ws.is_active(slot::Var::from_slot(cols)));
    assert_eq!(ws.ensure_dimensions(cols, rows), 0);
    assert_eq!(
        ws.ensure_dimensions(cols + 1, rows),
        u64::from(cols + 1 + rows)
    );
    assert_eq!(ws.ensure_dimensions(cols, rows), u64::from(cols + rows));

    let mut next_col = 0_u32;
    let mut norm_chunks = 0_u32;
    let mut total_norm_ops = 0_u64;
    loop {
        let (ops, done) = ws.init_norms_step(&scaling, &mut next_col).unwrap();
        total_norm_ops = total_norm_ops.saturating_add(ops);
        norm_chunks += 1;
        if done {
            break;
        }
    }
    assert!(norm_chunks >= 3, "expected multiple NORM_BATCH chunks");
    assert!(total_norm_ops > u64::from(cols));
    assert_eq!(next_col, cols);
    for c in 0..cols {
        let norm = ws.norm_of(slot::Var::from_slot(c));
        assert!(norm.is_finite() && norm >= 0.0);
    }

    let mut seed = ws::SeedBuilder::new(rows, cols, 3);
    assert_eq!(seed.target(), (rows * 3) as usize);
    let mut seed_chunks = 0_u32;
    while !seed.is_finished(cols) {
        let ops = ws.seed_step(&model, &scaling, &st, &mut seed).unwrap();
        assert!(ops > 0);
        seed_chunks += 1;
    }
    assert!(seed_chunks >= 2, "expected multiple SEED_BATCH chunks");

    let fin_ops = ws.finalize_seed(st.partition(), &mut seed);
    assert!(fin_ops > 0);
    assert!(ws.active_len() > 0);
    assert!(ws.active_len() <= seed.target().max(rows as usize));

    let active = ws.active_structurals();
    assert!(active.is_sorted_by(|a, b| a < b));
    for &v in active {
        assert!(ws.is_active(v));
    }
}

#[test]
fn working_set_admit_purge_hysteresis_and_sync_basics() {
    let mut b = builder::Builder::new();
    let vars: Vec<_> = (0..6)
        .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    b.row(
        fixture::terms(vars.iter().map(|&c| (c, 1))),
        row::Range::Equal(4),
    )
    .unwrap();
    let (ready, _) = b
        .objective(fixture::terms(
            vars.iter().enumerate().map(|(i, &c)| (c, (i + 1) as i64)),
        ))
        .unwrap();
    let model = ready.build();
    let scaling = scale::Scaling::new(&model);
    let mut st = state::State::slack(&model, &scaling);
    let mut ws = ws::WorkingSet::new(6, 1);

    let mut next_col = 0;
    let _ = ws.init_norms_step(&scaling, &mut next_col).unwrap();

    // Admit columns out of order with duplicates and an out-of-range logical slot.
    let v = slot::Var::from_slot;
    let (admitted, ops) = ws.admit(&[v(4), v(1), v(4), v(2), v(0), v(6)], 1);
    assert_eq!(admitted, 4);
    assert!(ops > 0);
    assert_eq!(ws.active_structurals(), &[v(0), v(1), v(2), v(4)]);
    assert_eq!(ws.active_len(), 4);

    // Give columns 0..4 strongly non-promising reduced costs (at lower bound, side = +1).
    for c in 0..5 {
        st.set_reduced(v(c), 10.0).unwrap();
    }
    let pol = policy::SiftingPolicy {
        seed_multiplier: 1,
        purge_tenure: 2,
        ..policy::SiftingPolicy::default()
    };

    // Round 2: recently admitted at round 1 => protected by hysteresis.
    let _ = ws.capture_round_snapshot(st.partition());
    let (purged_r2, _) = ws.purge_stale(&st, &pol, (1e-7, 1e-7), 2);
    assert_eq!(purged_r2, 0);

    // Round 3: ages increment from 0 -> 1 (< tenure 2) => still kept.
    let _ = ws.capture_round_snapshot(st.partition());
    let (purged_r3, _) = ws.purge_stale(&st, &pol, (1e-7, 1e-7), 3);
    assert_eq!(purged_r3, 0);

    // Make v(1) have tiny reduced cost so it stays protected.
    st.set_reduced(v(1), 1e-6).unwrap();

    // Round 4: stale tenure reached for v(0), v(2), v(4); v(1) stays protected by small reduced cost.
    let _ = ws.capture_round_snapshot(st.partition());
    let (purged_r4, _) = ws.purge_stale(&st, &pol, (1e-7, 1e-7), 4);
    assert_eq!(purged_r4, 3);
    assert_eq!(ws.active_structurals(), &[v(1)]);

    // Dual-sub snapshot variant protects columns whose status changed since snapshot capture.
    let _ = ws.admit(&[v(0), v(3), v(5)], 4);
    let mut parent_statuses = vec![snapshot::Status::Lower; 6];
    parent_statuses.push(snapshot::Status::Basic);
    let _ = ws.capture_dual_sub_snapshot(&parent_statuses);
    *parent_statuses.get_mut(0).unwrap() = snapshot::Status::Basic; // Basic => never purged.
    *parent_statuses.get_mut(3).unwrap() = snapshot::Status::Upper; // Changed from snapshot => protected.
    let mut purged_out = Vec::new();
    let (p1, _) = ws.purge_stale_dual_sub(&st, &parent_statuses, &pol, 1e-7, 6, &mut purged_out);
    assert_eq!(p1, 0);
    let _ = ws.capture_dual_sub_snapshot(&parent_statuses);
    st.set_reduced(v(5), 10.0).unwrap();
    // Round 7 ages v(5) from 0 -> 1 (< tenure 2); round 8 reaches tenure 2 and purges v(5).
    let (p2, _) = ws.purge_stale_dual_sub(&st, &parent_statuses, &pol, 1e-7, 7, &mut purged_out);
    assert_eq!(p2, 0);
    let _ = ws.capture_dual_sub_snapshot(&parent_statuses);
    let (p3, _) = ws.purge_stale_dual_sub(&st, &parent_statuses, &pol, 1e-7, 8, &mut purged_out);
    assert_eq!(p3, 1);
    assert_eq!(purged_out, vec![v(5)]);

    // sync_basics brings any basic structural variable into W_k cleanly.
    let mut snap_statuses = vec![snapshot::Status::Lower; 6];
    snap_statuses.push(snapshot::Status::Lower);
    *snap_statuses.get_mut(2).unwrap() = snapshot::Status::Basic;
    let snap = snapshot::Snapshot::from_statuses(&model, &snap_statuses).unwrap();
    st.placement()
        .restore(snap.partition(&model).unwrap())
        .unwrap();
    let sync_ops = ws.sync_basics(st.partition(), 8);
    assert!(sync_ops > 0);
    assert!(ws.is_active(v(2)));
}

#[test]
fn outer_pricing_round_trip_admits_improving_and_confirms_zero() {
    let mut b = builder::Builder::new();
    let x0 = b.column(fixture::bounds(0, 10)).unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    let x2 = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(
        fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
        row::Range::AtLeast(1),
    )
    .unwrap();
    // x1 has negative cost so it violates dual feasibility at lower bound when y = 0.
    let (ready, _) = b
        .objective(fixture::terms([(x0, 5), (x1, -3), (x2, 4)]))
        .unwrap();
    let model = ready.build();
    let scaling = scale::Scaling::new(&model);
    let st = state::State::slack(&model, &scaling);
    let mut ws = ws::WorkingSet::new(3, 1);
    let mut next_col = 0;
    let _ = ws.init_norms_step(&scaling, &mut next_col).unwrap();
    let _ = ws.admit(&[slot::Var::from_slot(0)], 0);

    // Phase II pricing finds x1 (and skips active x0 and dual-feasible x2).
    let mut cursor =
        outer_pricing::OuterPriceCursor::new(outer_pricing::OuterPriceMode::PhaseII, 0, 3, 1);
    let outcome = cursor
        .step(&scaling, &st, &ws, 1e-7, None, |_| false)
        .unwrap();
    let outer_pricing::OuterPriceOutcome::Admit(admitted) = outcome else {
        panic!("expected Admit for negative-cost x1, got {outcome:?}");
    };
    assert_eq!(admitted.len(), 1);
    let cand = admitted.first().unwrap();
    assert_eq!(cand.var, slot::Var::from_slot(1));
    assert!(cand.reduced < 0.0);

    // After admitting x1, remaining inactive column x2 is dual-feasible => ConfirmedZero.
    let _ = ws.admit(&[cand.var], 1);
    let mut confirm = outer_pricing::OuterPriceCursor::new(
        outer_pricing::OuterPriceMode::PhaseII,
        cursor.cursor,
        3,
        1,
    );
    assert_eq!(
        confirm
            .step(&scaling, &st, &ws, 1e-7, None, |_| false)
            .unwrap(),
        outer_pricing::OuterPriceOutcome::ConfirmedZero
    );

    // Phase I with zero dual vector tightens tolerance and finishes with ConfirmedZero.
    let mut phase1 = outer_pricing::OuterPriceCursor::new(
        outer_pricing::OuterPriceMode::PhaseI {
            farkas_pos: slot::Position::from_slot(0),
        },
        0,
        3,
        1,
    );
    assert_eq!(
        phase1
            .step(&scaling, &st, &ws, 1e-7, None, |_| false)
            .unwrap(),
        outer_pricing::OuterPriceOutcome::ConfirmedZero
    );

    // Mid-scan yield and resume on a model whose first 256-column batch does not fill `batch_cap`.
    let mut yb = builder::Builder::new();
    let ycols: Vec<_> = (0..320_u32)
        .map(|_| yb.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    yb.row(
        fixture::terms([(*ycols.first().unwrap(), 1), (*ycols.get(300).unwrap(), 1)]),
        row::Range::AtLeast(1),
    )
    .unwrap();
    let yobj: Vec<_> = ycols
        .iter()
        .enumerate()
        .map(|(j, &c)| (c, if j == 300 { -5_i64 } else { 2_i64 }))
        .collect();
    let (yready, _) = yb.objective(fixture::terms(yobj)).unwrap();
    let wide_model = yready.build();
    let wide_scaling = scale::Scaling::new(&wide_model);
    let wide_st = state::State::slack(&wide_model, &wide_scaling);
    let mut wide_ws = ws::WorkingSet::new(320, 1);
    let mut nc = 0;
    while !wide_ws.init_norms_step(&wide_scaling, &mut nc).unwrap().1 {}
    let mut yielded_cursor =
        outer_pricing::OuterPriceCursor::new(outer_pricing::OuterPriceMode::PhaseII, 0, 320, 1);
    // Forcing budget expiration on first batch returns Yielded.
    let mut calls = 0_u32;
    let yielded = yielded_cursor
        .step(&wide_scaling, &wide_st, &wide_ws, 1e-7, None, |_| {
            calls += 1;
            calls == 1
        })
        .unwrap();
    assert_eq!(yielded, outer_pricing::OuterPriceOutcome::Yielded);
    let resumed = yielded_cursor
        .step(&wide_scaling, &wide_st, &wide_ws, 1e-7, None, |_| false)
        .unwrap();
    let outer_pricing::OuterPriceOutcome::Admit(resumed_cols) = resumed else {
        panic!("expected Admit for column 300 after resume, got {resumed:?}");
    };
    assert_eq!(resumed_cols.len(), 1);
    assert_eq!(resumed_cols.first().unwrap().var, slot::Var::from_slot(300));
}

#[test]
fn outer_pricing_stops_at_the_next_batch_once_cancelled_and_resumes() {
    let model = build_wide_lp(8, 1_024, true, 0x51F7_0003);
    let scaling = scale::Scaling::new(&model);
    let st = state::State::slack(&model, &scaling);
    let ws = ws::WorkingSet::new(1_024, 8);
    let phase1 = outer_pricing::OuterPriceMode::PhaseI {
        farkas_pos: slot::Position::from_slot(0),
    };

    // Uninterrupted, a Phase I sweep that prices nothing goes round again at tighter tolerances.
    let mut whole = outer_pricing::OuterPriceCursor::new(phase1, 0, 1_024, 8);
    let mut batches = 0_u32;
    let outcome = whole.step(&scaling, &st, &ws, 1e-7, None, |_| {
        batches += 1;
        false
    });
    assert_eq!(
        outcome.unwrap(),
        outer_pricing::OuterPriceOutcome::ConfirmedZero
    );
    assert!(batches > 4, "{batches}");

    // Signalled during a batch, it reads no further one, in the first sweep or a later one.
    for signalled in [1_u32, 4, 6] {
        let cancel = clock::CancelToken::new();
        let mut cursor = outer_pricing::OuterPriceCursor::new(phase1, 0, 1_024, 8);
        let mut read = 0_u32;
        let outcome = cursor.step(&scaling, &st, &ws, 1e-7, Some(&cancel), |_| {
            read += 1;
            if read == signalled {
                cancel.cancel();
            }
            false
        });
        assert_eq!(
            outcome.unwrap(),
            outer_pricing::OuterPriceOutcome::Cancelled
        );
        assert_eq!(read, signalled);

        let resumed = cursor.step(&scaling, &st, &ws, 1e-7, None, |_| {
            read += 1;
            false
        });
        assert_eq!(
            resumed.unwrap(),
            outer_pricing::OuterPriceOutcome::ConfirmedZero
        );
        assert_eq!(read, batches);
    }
}

#[test]
fn dual_sub_eligibility_and_chunked_init_activity() {
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let dual_feas = build_wide_lp(6, 560, true, 0xD0A1_0001);
    let df_scaling = scale::Scaling::new(&dual_feas);
    let df_state = state::State::slack(&dual_feas, &df_scaling);
    assert!(sub::can_start_dual_sub(
        &dual_feas,
        &df_state,
        1e-7,
        sub::DualFeasibilitySeed::RequireFeasible,
        &mut clk,
    ));

    // Dual-infeasible LP fails RequireFeasible but passes AllowInfeasible.
    let dual_infeas = build_wide_lp(6, 64, false, 0xD0A1_0002);
    let di_scaling = scale::Scaling::new(&dual_infeas);
    let di_state = state::State::slack(&dual_infeas, &di_scaling);
    assert!(!sub::can_start_dual_sub(
        &dual_infeas,
        &di_state,
        1e-7,
        sub::DualFeasibilitySeed::RequireFeasible,
        &mut clk,
    ));
    assert!(sub::can_start_dual_sub(
        &dual_infeas,
        &di_state,
        1e-7,
        sub::DualFeasibilitySeed::AllowInfeasible,
        &mut clk,
    ));

    // Chunked DualSubInit runs across > 512 columns and builds a valid initial subproblem.
    // Admit 0..12 so all nonzero rows of `build_wide_lp(6, 560, ...)` remain feasible.
    let mut ws = ws::WorkingSet::new(560, 6);
    let mut next_col = 0;
    while !ws.init_norms_step(&df_scaling, &mut next_col).unwrap().1 {}
    let seed_cols: Vec<_> = (0..12_u32).map(slot::Var::from_slot).collect();
    let _ = ws.admit(&seed_cols, 0);
    let mut init = sub::DualSubInit::new(&dual_feas, &df_state, &mut clk);
    let mut chunks = 0_u32;
    loop {
        let (ops, done) = init.step(&dual_feas, &df_state, &ws).unwrap();
        assert!(ops > 0);
        chunks += 1;
        if done {
            break;
        }
    }
    assert!(chunks >= 2, "expected multiple INIT_ACTIVITY_BATCH steps");

    let built = sub::DualSub::build_initial(
        &dual_feas,
        &df_state,
        &policy::SimplexPolicy::default(),
        &ws,
        init,
        &mut clk,
    )
    .unwrap();
    assert!(built.is_some());
    let mut ds = built.unwrap();
    let mut mut_state = df_state;
    let _ = ws.admit(&[slot::Var::from_slot(12)], 1);
    assert!(
        ds.advance_round(
            &dual_feas,
            &mut mut_state,
            &ws,
            (&[], &[slot::Var::from_slot(12)]),
            &mut clk,
        )
        .unwrap()
    );
}

#[test]
fn primal_and_dual_sub_sifting_match_direct_simplex_on_wide_lps() {
    for (rows, cols, dual_feasible, seed) in [
        (16_u32, 240_u32, false, 0xA001_0001_u64),
        (16_u32, 240_u32, true, 0xA001_0002_u64),
        (20_u32, 420_u32, false, 0xA001_0003_u64),
    ] {
        let model = build_wide_lp(rows, cols, dual_feasible, seed);
        let direct_pol = policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Dual,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut direct = session::Session::new(Arc::clone(&model), direct_pol);
        let expected = match direct.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
            other => panic!("direct dual failed on ({rows}x{cols}): {other:?}"),
        };

        for strategy in [
            policy::SiftingStrategy::Primal,
            policy::SiftingStrategy::Dual,
            policy::SiftingStrategy::Auto,
        ] {
            let mut sift = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
            let (actual, pd) = match sift.solve(full_request()).unwrap() {
                solve::Outcome::Optimal(view) => (
                    view.safe().unwrap().unwrap().value().approximate(),
                    view.primal_dual().unwrap().unwrap(),
                ),
                other => {
                    panic!(
                        "sifting ({strategy:?}, {rows}x{cols}, df={dual_feasible}) failed: {other:?}"
                    )
                }
            };
            assert!(sift.verify_primal_dual(&pd).unwrap());
            assert!(
                (actual - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
                "optimum mismatch for {strategy:?} on ({rows}x{cols}, df={dual_feasible}): actual={actual} expected={expected}"
            );
            assert!(sift.last_solve_baseline_scale() >= 1.0);
            assert!(sift.last_solve_baseline_scale() <= 4.0);
            if dual_feasible && strategy == policy::SiftingStrategy::Dual {
                assert_eq!(sift.effective_last_engine(), session::ActiveEngine::Dual);
            }
        }
    }
}

#[test]
fn infeasible_wide_lp_detects_infeasibility_with_farkas_certificate() {
    let mut b = builder::Builder::new();
    let cols = 160_u32;
    let col_ids: Vec<_> = (0..cols)
        .map(|_| b.column(column::Bounds::new(0, 2).unwrap()).unwrap())
        .collect();
    // Row 0: sum(x_0..x_39) <= 2; Row 1: sum(x_0..x_39) >= 5 (contradictory).
    let lhs: Vec<_> = col_ids
        .iter()
        .take(40)
        .map(|&cid| (cid, term::Coefficient::new(1).unwrap()))
        .collect();
    b.row(
        term::Terms::new(lhs.clone()).unwrap(),
        row::Range::AtMost(2),
    )
    .unwrap();
    b.row(term::Terms::new(lhs).unwrap(), row::Range::AtLeast(5))
        .unwrap();
    for r in 0..8_u32 {
        let mut entries = BTreeMap::new();
        for t in 0..10_u32 {
            let idx = ((r * 13 + t * 7) % cols) as usize;
            if let Some(&cid) = col_ids.get(idx) {
                entries.insert(cid, 1_i64);
            }
        }
        b.row(
            term::Terms::from_values(entries).unwrap(),
            row::Range::AtMost(10),
        )
        .unwrap();
    }
    let obj: Vec<_> = col_ids
        .iter()
        .enumerate()
        .map(|(j, &cid)| (cid, if j % 3 == 0 { -2_i64 } else { 3_i64 }))
        .collect();
    let (ready, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
    let model = Arc::new(ready.build());

    for strategy in [
        policy::SiftingStrategy::Primal,
        policy::SiftingStrategy::Dual,
        policy::SiftingStrategy::Auto,
    ] {
        let mut sess = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
        let outcome = sess.solve(full_request()).unwrap();
        let solve::Outcome::Infeasible(farkas) = outcome else {
            panic!("expected Infeasible for {strategy:?}, got {outcome:?}");
        };
        assert!(sess.verify(&farkas).unwrap());
        assert_eq!(farkas.margin().sign(), std::cmp::Ordering::Greater);
    }
}

#[test]
fn quantized_work_cap_chunks_match_single_shot_solve() {
    let model = build_wide_lp(16, 260, false, 0xD37E_9901);
    for strategy in [
        policy::SiftingStrategy::Primal,
        policy::SiftingStrategy::Dual,
        policy::SiftingStrategy::Auto,
    ] {
        let mut single_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut single = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
        let single_val = match single
            .solve_with_clock(full_request(), None, &mut single_clk)
            .unwrap()
        {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("single-shot {strategy:?} failed: {other:?}"),
        };

        let mut chunk_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut chunked = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
        let mut yields = 0_u32;
        let chunk_val = loop {
            let req = solve::Request::new(
                solve::Budget::new(solve::Pivots::new(20_000))
                    .with_work(clock::QuantizedCap::from_ticks(1)),
            );
            match chunked.solve_with_clock(req, None, &mut chunk_clk).unwrap() {
                solve::Outcome::Optimal(view) => break view.safe().unwrap().unwrap().value(),
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => {
                    yields = yields.saturating_add(1);
                    assert!(yields < 20_000, "chunked {strategy:?} did not converge");
                }
                other => panic!("chunked {strategy:?} exited unexpectedly: {other:?}"),
            }
        };
        assert!(yields >= 1, "expected chunk yields for {strategy:?}");
        assert_eq!(chunk_val, single_val, "mismatch for {strategy:?}");
        assert_eq!(
            chunked.last_solve_baseline_scale().to_bits(),
            single.last_solve_baseline_scale().to_bits()
        );
    }
}

#[test]
fn stall_and_rematerialize_diversion_and_lifecycle_helpers() {
    let model = build_wide_lp(12, 180, false, 0x57A1_1001);
    let scaling = scale::Scaling::new(&model);

    // Tight rematerialize_fraction diverts cleanly to direct polish and still matches exact optimum.
    let mut direct = session::Session::new(
        Arc::clone(&model),
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                method: policy::Method::Dual,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        },
    );
    let expected = match direct.solve(full_request()).unwrap() {
        solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value().approximate(),
        other => panic!("direct dual failed: {other:?}"),
    };

    let mut tight = sifting_policy(policy::SiftingStrategy::Primal);
    tight.sifting.seed_multiplier = 1;
    tight.sifting.rematerialize_fraction = 0.08;
    let mut diverted = session::Session::new(Arc::clone(&model), tight);
    let (actual, pd) = match diverted.solve(full_request()).unwrap() {
        solve::Outcome::Optimal(view) => (
            view.safe().unwrap().unwrap().value().approximate(),
            view.primal_dual().unwrap().unwrap(),
        ),
        other => panic!("diverted sifting failed: {other:?}"),
    };
    assert!(diverted.verify_primal_dual(&pd).unwrap());
    assert!((actual - expected).abs() <= 1e-8 * (1.0 + expected.abs()));

    // Direct unit check on Sifting stall tracking, baseline scaling, and invalidate/invalidate_stage.
    let pol = sifting_policy(policy::SiftingStrategy::Primal);
    let mut sifting = Sifting::new(&scaling, pol);
    assert_eq!(sifting.baseline_scale(), 1.0);
    assert_eq!(sifting.terminal_family(), session::ActiveEngine::Primal);

    sifting.record_subproblem_pivots(10);
    let scaled = sifting.baseline_scale();
    assert!((1.0..=4.0).contains(&scaled));
    sifting.invalidate_stage();
    assert_eq!(sifting.baseline_scale(), 1.0);
    sifting.invalidate(&scaling);

    let mut st = state::State::slack(&model, &scaling);
    let mut bs = basis::Basis::new(&scaling, pol);
    let mut dl = dual::Dual::new(&scaling, pol);
    let mut pr = primal::Primal::new(&scaling, pol);
    let mut counters = counter::Counters::default();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    // Simulate MAX_OUTER_STALL zero-progress rounds and verify PurgeAndAdmit diverts to DirectPolish.
    sifting.begin(&mut bs, &mut pr, solve::Pivots::new(5_000), 0);
    sifting.outer.stalled = MAX_OUTER_STALL;
    sifting.stage = SiftStage::PurgeAndAdmit {
        mode: outer_pricing::OuterPriceMode::PhaseII,
        admitted: Vec::new(),
    };
    let exit = sifting
        .iterate(
            &mut bs,
            &mut st,
            (&mut dl, &mut pr),
            SiftEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut counters,
                cutoff: None,
                cancel: None,
            },
            solve::Pivots::new(5_000),
            &mut clk,
        )
        .unwrap();
    assert!(matches!(exit, dual_iter::Exit::Optimal));
    assert!(matches!(
        sifting.stage,
        SiftStage::DirectPolish(PolishMode::Primal(_))
    ));
}

// An outer sweep that confirms the optimum prices its duals afresh. Within tolerance they are
// accepted on the factor at hand; past it, on a factor gone wrong, direct polish refactorises.
#[test]
fn a_confirmed_optimum_with_duals_past_tolerance_is_polished_on_a_fresh_factor() {
    // Every row is an equality no other shares a column with, so every basic column has a cost
    // and every dual, the one the last pivot of U gives among them, is positive.
    let mut b = builder::Builder::new();
    let columns: Vec<_> = (0..180_i64)
        .map(|j| (j, b.column(fixture::bounds(0, 10)).unwrap()))
        .collect();
    for r in 0..12 {
        let terms = columns.iter().filter(|(j, _)| j % 12 == r);
        b.row(
            fixture::terms(terms.map(|&(j, column)| (column, 1 + j % 5))),
            row::Range::Equal(7),
        )
        .unwrap();
    }
    let costs = columns.iter().map(|&(j, column)| (column, 1 + j % 7));
    let model = b.objective(fixture::terms(costs)).unwrap().0.build();
    let scaling = scale::Scaling::new(&model);
    let pol = sifting_policy(policy::SiftingStrategy::Primal);
    let pivots = solve::Pivots::new(5_000);

    for corrupted in [false, true] {
        let mut sifting = Sifting::new(&scaling, pol);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, pol);
        let mut dl = dual::Dual::new(&scaling, pol);
        let mut pr = primal::Primal::new(&scaling, pol);
        let mut counters = counter::Counters::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        sifting.begin(&mut bs, &mut pr, pivots, 0);
        let mut iterate = |sifting: &mut Sifting, bs: &mut basis::Basis| {
            let env = SiftEnv {
                model: &model,
                scaling: &scaling,
                counters: &mut counters,
                cutoff: None,
                cancel: None,
            };
            let exit = sifting
                .iterate(bs, &mut st, (&mut dl, &mut pr), env, pivots, &mut clk)
                .unwrap();
            assert!(matches!(exit, dual_iter::Exit::Optimal), "{exit:?}");
            (counters.rebuilds, st.price().y().values().to_vec())
        };

        sifting.outer.stalled = MAX_OUTER_STALL;
        sifting.stage = SiftStage::PurgeAndAdmit {
            mode: outer_pricing::OuterPriceMode::PhaseII,
            admitted: Vec::new(),
        };
        let (before, expected) = iterate(&mut sifting, &mut bs);
        if corrupted {
            bs.inverse_mut().corrupt(4.0).unwrap();
        }
        sifting.stage = SiftStage::OuterPrice {
            cursor: outer_pricing::OuterPriceCursor::new(
                outer_pricing::OuterPriceMode::PhaseII,
                0,
                180,
                12,
            ),
        };
        let (after, duals) = iterate(&mut sifting, &mut bs);

        // The factor is rebuilt once, as the polish starts, and not on trouble met later.
        assert_eq!(after.refactors - before.refactors, u64::from(corrupted));
        assert_eq!(after.numerical, before.numerical);
        for (ours, theirs) in duals.iter().zip(&expected) {
            assert!((ours - theirs).abs() <= 1e-9, "{ours} against {theirs}");
        }
    }
}
