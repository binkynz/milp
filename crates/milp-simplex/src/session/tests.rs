//! White-box unit tests for session lifecycle, cuts, basis repair, warm-starts, and weights.

use std::sync::Arc;

use milp_core::clock;
use milp_exact::value;

use crate::bound;
use crate::model::{builder, column, fixture, row};
use crate::policy;
use crate::session;
use crate::solve;

#[path = "tests/asked_batch.rs"]
pub(super) mod asked_batch;
#[path = "tests/auto_sifting_white_box.rs"]
mod auto_sifting_white_box;
#[path = "tests/carried.rs"]
pub(super) mod carried;
#[path = "tests/cut.rs"]
pub(super) mod cut;
#[path = "tests/faults.rs"]
pub(super) mod faults;
#[path = "tests/fixtures.rs"]
pub(super) mod fixtures;
#[path = "tests/kept.rs"]
pub(super) mod kept;
/// Tests for compacted session rebuilds, basis repair, and weight preservation.
#[path = "tests/rebuilt.rs"]
pub(super) mod rebuilt;
#[path = "tests/warm.rs"]
pub(super) mod warm;
#[path = "tests/whole_weights.rs"]
pub(super) mod whole_weights;

pub(super) const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(1_000));

pub(super) fn request(cutoff: Option<i64>) -> solve::Request {
    solve::Request {
        budget: BUDGET,
        cutoff,
        bound: solve::Bound::Each,
    }
}

// x0 + x1 ≥ 2 forces both unit columns to 1, and then x0 + x1 − x2 ≤ 0 needs x2 ≥ 2 from a column
// of width 1. Each row is reachable alone, so only the LP finds the infeasibility: once the first
// row is satisfied the second is 2 above its bound with candidates of total width 1, and the
// ratio test passes every breakpoint with the slope still positive.
fn contradictory() -> session::Session {
    let mut builder = builder::Builder::new();
    let [first, second, third]: [column::Id; 3] =
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
    builder
        .row(
            fixture::terms([(first, 1), (second, 1)]),
            row::Range::AtLeast(2),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(first, 1), (second, 1), (third, -1)]),
            row::Range::AtMost(0),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(first, 1), (second, 1), (third, 1)]))
        .unwrap();

    session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
}

// Five unit columns, at least three chosen, at costs 1 to 5: the optimum is 6.
pub(super) fn choose_three() -> session::Session {
    let mut builder = builder::Builder::new();
    let columns: Vec<column::Id> = (0..5)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            row::Range::AtLeast(3),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms(columns.iter().copied().zip(1..)))
        .unwrap();

    session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
}

// Rows over wide boxes whose open sides pass the magnitude limit by a growing factor: those
// sides steer at the limit, so the optimum x = 2, y = 1 still carries a safe bound of 4 (the
// scales are powers of two, so the duals are dyadic).
#[test]
fn rows_whose_open_sides_pass_the_limit_solve_with_a_safe_bound() {
    for scale in [1, 2, 1 << 20, 1 << 40] {
        let mut builder = builder::Builder::new();
        let x = builder
            .column(fixture::bounds(0, column::Bounds::LIMIT))
            .unwrap();
        let y = builder
            .column(fixture::bounds(0, column::Bounds::LIMIT))
            .unwrap();
        builder
            .row(
                fixture::terms([(x, scale), (y, scale)]),
                row::Range::AtLeast(3 * scale),
            )
            .unwrap();
        builder
            .row(
                fixture::terms([(x, scale), (y, -scale)]),
                row::Range::AtMost(scale),
            )
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(x, 1), (y, 2)])).unwrap();
        let mut engine =
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());

        let solve::Outcome::Optimal(view) = engine.solve(request(None)).unwrap() else {
            panic!("scale {scale}");
        };
        assert_eq!(view.objective(), 4.0, "scale {scale}");
        let safe = view.safe().unwrap().unwrap().value();
        assert_eq!(
            safe.compare(&value::Value::from_i128(4)),
            Some(std::cmp::Ordering::Equal),
            "scale {scale}"
        );
    }
}

#[test]
fn a_ray_whose_candidates_are_narrower_than_the_infeasibility_is_certified() {
    let mut engine = contradictory();

    let outcome = engine.solve(request(None)).unwrap();

    let solve::Outcome::Infeasible(farkas) = outcome else {
        panic!("{outcome:?}");
    };
    assert_eq!(farkas.margin().sign(), std::cmp::Ordering::Greater);
    assert!(!farkas.multipliers().is_empty());
    assert_eq!(
        (engine.counters().pivots, engine.counters().proofs.rays),
        (1, 1)
    );
    assert_eq!(engine.counters().proofs.certificates, 1);
    assert_eq!(engine.counters().proofs.certificate_failures, 0);
}

#[test]
fn a_cutoff_at_or_above_the_optimum_never_prunes() {
    for cutoff in [6, 7, i64::MAX] {
        let mut engine = choose_three();

        match engine.solve(request(Some(cutoff))).unwrap() {
            solve::Outcome::Optimal(view) => assert_eq!(view.objective(), 6.0),
            other => panic!("{cutoff}: {other:?}"),
        }
    }
}

#[test]
fn primal_hold_footprint_excludes_dual_and_charges_once() {
    let mut b = builder::Builder::new();
    let x0 = b
        .steered(fixture::bounds(-10, 10), column::Steering::BOTH)
        .unwrap();
    let xs: Vec<_> = (0..7)
        .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    for r in 0..16_usize {
        let mut row_terms = vec![(x0, if r % 2 == 0 { 1_i64 } else { -1_i64 })];
        if let Some(&c0) = xs.get(r % xs.len()) {
            row_terms.push((c0, 1));
        }
        if let Some(&c1) = xs.get((r + 3) % xs.len()) {
            row_terms.push((c1, 2));
        }
        b.row(fixture::terms(row_terms), row::Range::AtMost(10))
            .unwrap();
    }
    let mut obj_terms = vec![(x0, 1_i64)];
    for &xi in &xs {
        obj_terms.push((xi, -2));
    }
    let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
    let model = Arc::new(b.build());

    let primal_policy = policy::SimplexPolicy {
        method: policy::Method::Primal,
        ..policy::SimplexPolicy::default()
    };
    let mut pr_sess = session::Session::new(model, primal_policy);
    assert!(matches!(
        pr_sess.solve(request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(pr_sess.last_engine(), session::ActiveEngine::Primal);
    assert!(pr_sess.iterate().unwrap().basis_weights().is_none());
    let fp = pr_sess.hold_footprint();
    assert_eq!(
        fp,
        pr_sess
            .state
            .footprint()
            .saturating_add(pr_sess.basis.footprint())
            .saturating_add(pr_sess.engines.primal_footprint())
    );
    let held = pr_sess.hold();
    pr_sess.resume(&held).unwrap();
}

#[test]
fn lazy_engine_bank_never_allocates_primal_or_sifting_on_dual_and_warm_mip_solves() {
    let model = auto_sifting_white_box::build_wide_sifting_lp(12, 36, false, false, 0x1357_2468);
    let req = request(None);
    let policies = [
        policy::SimplexPolicy {
            method: policy::Method::Dual,
            ..policy::SimplexPolicy::default()
        },
        policy::SimplexPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::PreferDualOnWarm,
            ..policy::SimplexPolicy::default()
        },
    ];

    for pol in policies {
        let mut sess = session::Session::new(Arc::clone(&model), pol);
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let mark = sess.mark();
        let hold = sess.hold();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let col0 = column::Id::new(0);
        let bounds0 = sess.bounds(bound::Target::Column(col0)).unwrap();
        let _ = sess
            .tighten(col0, bound::Side::Lower, bounds0.lower().saturating_add(1))
            .unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let _ = sess.solve(req).unwrap();
        assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        sess.undo(mark).unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        sess.resume(&hold).unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let snap = sess.basis(session::snapshot::Weights::Keep);
        sess.load(&snap).unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let _ = sess
            .append_rows(
                [(
                    fixture::terms([(col0, 1), (column::Id::new(1), 1)]),
                    row::Range::AtLeast(0),
                )],
                session::rowset::Charge::Rows,
            )
            .unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());
    }

    // Explicitly switching to Primal allocates only Primal; switching to Sifting allocates both
    // Primal and Sifting on first dispatch.
    let mut sess = session::Session::new(
        Arc::clone(&model),
        policy::SimplexPolicy {
            method: policy::Method::Dual,
            ..policy::SimplexPolicy::default()
        },
    );
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sess.engines.primal().is_none());
    assert!(sess.engines.sifting().is_none());

    sess.set_method(policy::Method::Primal);
    assert!(sess.engines.primal().is_none());
    assert!(sess.engines.sifting().is_none());
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sess.engines.primal().is_some());
    assert!(sess.engines.sifting().is_none());

    sess.set_method(policy::Method::Sifting);
    assert!(sess.engines.sifting().is_none());
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sess.engines.primal().is_some());
    assert!(sess.engines.sifting().is_some());

    let mut sift_only = session::Session::new(
        model,
        policy::SimplexPolicy {
            method: policy::Method::Sifting,
            ..policy::SimplexPolicy::default()
        },
    );
    assert!(sift_only.engines.primal().is_none());
    assert!(sift_only.engines.sifting().is_none());
    assert!(matches!(
        sift_only.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sift_only.engines.primal().is_some());
    assert!(sift_only.engines.sifting().is_some());
}

#[test]
fn warm_dual_fast_path_and_inplace_hold_reuse_match_fresh_solve_bit_exact() {
    let model = auto_sifting_white_box::build_wide_sifting_lp(16, 48, false, false, 0xCAFE_BABE);
    let req = request(None);
    let row_ids: Vec<row::Id> = (0..model.rows()).map(row::Id::new).collect();

    // Part 1: Repeated `hold`/`resume` + `tighten`/`undo` + `drive_warm_dual` fast path vs fresh
    // reference sessions solving the same root + bound tightening without hold/resume reuse.
    for pol in [
        policy::SimplexPolicy {
            method: policy::Method::Dual,
            ..policy::SimplexPolicy::default()
        },
        policy::SimplexPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::PreferDualOnWarm,
            ..policy::SimplexPolicy::default()
        },
    ] {
        let mut sess = session::Session::new(Arc::clone(&model), pol);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
        assert!(sess.engines.primal().is_none());

        let root_mark = sess.mark();
        let root_hold = sess.hold();

        let branches = [
            (column::Id::new(0), bound::Side::Lower, 1_i64),
            (column::Id::new(1), bound::Side::Upper, 2_i64),
            (column::Id::new(2), bound::Side::Lower, 2_i64),
            (column::Id::new(3), bound::Side::Upper, 1_i64),
        ];

        for (idx, &(col, side, val)) in branches.iter().enumerate() {
            sess.undo(root_mark).unwrap();
            sess.resume(&root_hold).unwrap();
            let mut drain_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            sess.settle_copies(&mut drain_clk);

            let _ = sess.tighten(col, side, val).unwrap();
            let before_pivots = sess.counters().pivots;
            let mut branch_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let branch_outcome = sess.solve_with_clock(req, None, &mut branch_clk).unwrap();

            // Fresh reference session performing the same root solve + bound tightening without
            // hold/resume reuse.
            let mut fresh = session::Session::new(Arc::clone(&model), pol);
            assert!(matches!(
                fresh.solve(req).unwrap(),
                solve::Outcome::Optimal(_)
            ));
            let _ = fresh.tighten(col, side, val).unwrap();
            let fresh_before_pivots = fresh.counters().pivots;
            let mut fresh_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let fresh_outcome = fresh.solve_with_clock(req, None, &mut fresh_clk).unwrap();

            match (branch_outcome, fresh_outcome) {
                (solve::Outcome::Optimal(b_view), solve::Outcome::Optimal(f_view)) => {
                    assert_eq!(
                        b_view.objective().to_bits(),
                        f_view.objective().to_bits(),
                        "branch {idx} objective bits mismatch"
                    );
                    assert_eq!(
                        b_view.safe().unwrap().unwrap().value(),
                        f_view.safe().unwrap().unwrap().value(),
                        "branch {idx} exact safe value mismatch"
                    );
                    let b_duals: Vec<_> = row_ids
                        .iter()
                        .map(|&r| b_view.dual(r).map(f64::to_bits))
                        .collect();
                    let f_duals: Vec<_> = row_ids
                        .iter()
                        .map(|&r| f_view.dual(r).map(f64::to_bits))
                        .collect();
                    assert_eq!(b_duals, f_duals, "branch {idx} dual values mismatch");
                }
                (solve::Outcome::Infeasible(b_far), solve::Outcome::Infeasible(f_far)) => {
                    assert_eq!(b_far.margin(), f_far.margin());
                }
                (other_b, other_f) => {
                    panic!("branch {idx} outcome mismatch: {other_b:?} vs {other_f:?}")
                }
            }

            assert_eq!(
                sess.counters().pivots.saturating_sub(before_pivots),
                fresh.counters().pivots.saturating_sub(fresh_before_pivots),
                "branch {idx} pivot count mismatch"
            );
            assert_eq!(
                branch_clk.view().spent_sub_ticks(),
                fresh_clk.view().spent_sub_ticks(),
                "branch {idx} sub-tick work mismatch"
            );
            assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
            assert!(sess.engines.primal().is_none());
            assert!(sess.engines.sifting().is_none());
        }
    }

    // Part 2: Perturbed-cost hold/resume cycles covering `HeldCosts::altered` `None -> Some`,
    // `Some -> Some`, `Some -> None` in-place slot reuse and bit-exact parity against fresh solve.
    let pert_pol = policy::SimplexPolicy {
        method: policy::Method::Dual,
        perturbation: policy::PerturbationPolicy {
            mode: policy::Perturbation::On,
            ..policy::PerturbationPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let one_pivot = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)));

    let mut sess = session::Session::new(Arc::clone(&model), pert_pol);
    let mut fresh = session::Session::new(Arc::clone(&model), pert_pol);

    // 1. Clean state (`altered == false` -> `HeldCosts::altered == None`).
    assert!(!sess.state().costs().altered());
    let h_clean = sess.hold();

    // 2. One pivot under `Perturbation::On` leaves altered working costs (`None -> Some`).
    assert!(matches!(
        sess.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert!(matches!(
        fresh.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert!(sess.state().costs().altered());
    let h_pert_1 = sess.hold();

    // 3. Another pivot still has altered costs (`Some -> Some` in-place vector reuse).
    assert!(matches!(
        sess.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert!(matches!(
        fresh.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert!(sess.state().costs().altered());
    let h_pert_2 = sess.hold();

    // 4. Resume perturbed hold, drain hold/resume copy debt, and solve to optimality bit-exact
    // against both an un-held continuation and a single-hold session (proving in-place slot reuse
    // `None -> Some -> Some` adds zero behavioral or work-unit drift).
    sess.resume(&h_pert_2).unwrap();
    assert!(sess.state().costs().altered());
    let mut drain_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    sess.settle_copies(&mut drain_clk);

    let mut fresh_held = session::Session::new(Arc::clone(&model), pert_pol);
    assert!(matches!(
        fresh_held.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert!(matches!(
        fresh_held.solve(one_pivot).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    let fh = fresh_held.hold();
    fresh_held.resume(&fh).unwrap();
    fresh_held.settle_copies(&mut drain_clk);

    let mut sess_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut fresh_held_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let sess_opt = sess.solve_with_clock(req, None, &mut sess_clk).unwrap();
    let fresh_held_opt = fresh_held
        .solve_with_clock(req, None, &mut fresh_held_clk)
        .unwrap();
    let fresh_opt = fresh.solve(req).unwrap();

    match (sess_opt, fresh_held_opt, fresh_opt) {
        (
            solve::Outcome::Optimal(s_view),
            solve::Outcome::Optimal(fh_view),
            solve::Outcome::Optimal(f_view),
        ) => {
            assert_eq!(s_view.objective().to_bits(), fh_view.objective().to_bits());
            assert_eq!(s_view.objective().to_bits(), f_view.objective().to_bits());
            let s_safe = s_view.safe().unwrap().unwrap().value();
            assert_eq!(s_safe, fh_view.safe().unwrap().unwrap().value());
            assert_eq!(s_safe, f_view.safe().unwrap().unwrap().value());
            let s_duals: Vec<_> = row_ids
                .iter()
                .map(|&r| s_view.dual(r).map(f64::to_bits))
                .collect();
            let fh_duals: Vec<_> = row_ids
                .iter()
                .map(|&r| fh_view.dual(r).map(f64::to_bits))
                .collect();
            let f_duals: Vec<_> = row_ids
                .iter()
                .map(|&r| f_view.dual(r).map(f64::to_bits))
                .collect();
            assert_eq!(s_duals, fh_duals);
            assert_eq!(s_duals, f_duals);
        }
        (other_s, other_fh, other_f) => {
            panic!("perturbed solve mismatch: {other_s:?} vs {other_fh:?} vs {other_f:?}")
        }
    }
    assert_eq!(sess.counters().pivots, fresh_held.counters().pivots);
    assert_eq!(sess.counters().pivots, fresh.counters().pivots);
    assert_eq!(
        sess_clk.view().spent_sub_ticks(),
        fresh_held_clk.view().spent_sub_ticks()
    );
    assert!(!sess.state().costs().altered());

    // 5. Overwrite the single hold slot back to unperturbed (`Some -> None` transition) and resume.
    let h_clean_again = sess.hold();
    sess.resume(&h_clean_again).unwrap();
    assert!(!sess.state().costs().altered());
    let _ = (h_clean, h_pert_1);
}

#[test]
fn resume_before_primal_allocation_drops_primal_footprint_and_matches_fresh_determinism() {
    let model = auto_sifting_white_box::build_wide_sifting_lp(12, 36, false, false, 0xA110_CA7E);
    let primal_pol = policy::SimplexPolicy {
        method: policy::Method::Primal,
        perturbation: policy::PerturbationPolicy {
            mode: policy::Perturbation::On,
            ..policy::PerturbationPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));

    let mut sess = session::Session::new(Arc::clone(&model), primal_pol);
    assert!(sess.engines.primal().is_none());
    assert!(sess.engines.sifting().is_none());
    assert_eq!(sess.engines.primal_footprint(), 0);
    let pre_hold_fp = sess.hold_footprint();
    let pre_resume_fp = sess.resume_footprint();

    // Capture a hold before Primal (or Sifting) is ever allocated.
    let hold_before_primal = sess.hold();
    assert!(sess.engines.capture_primal_hold().is_none());

    // Allocate and mutate Primal state via a Primal solve, then resume to the pre-Primal hold.
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sess.engines.primal().is_some());
    assert!(sess.engines.primal_footprint() > 0);
    assert!(sess.hold_footprint() > pre_hold_fp);

    sess.resume(&hold_before_primal).unwrap();
    assert!(sess.engines.primal().is_none());
    assert!(sess.engines.sifting().is_none());
    assert_eq!(sess.engines.primal_footprint(), 0);
    assert_eq!(sess.hold_footprint(), pre_hold_fp);
    assert_eq!(sess.resume_footprint(), pre_resume_fp);
    assert!(sess.engines.capture_primal_hold().is_none());

    // Subsequent hold() must still capture None for Primal.
    let hold_after_resume = sess.hold();
    assert!(sess.engines.capture_primal_hold().is_none());
    sess.resume(&hold_after_resume).unwrap();
    assert!(sess.engines.primal().is_none());

    // Also verify Sifting allocation before resuming a pre-allocation hold drops both engines.
    sess.set_method(policy::Method::Sifting);
    assert!(matches!(
        sess.solve(req).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert!(sess.engines.primal().is_some());
    assert!(sess.engines.sifting().is_some());
    sess.set_method(policy::Method::Primal);
    sess.resume(&hold_after_resume).unwrap();
    assert!(sess.engines.primal().is_none());
    assert!(sess.engines.sifting().is_none());
    assert_eq!(sess.engines.primal_footprint(), 0);

    // Drain accumulated hold/resume copy debt and compare a resumed Primal solve bit-for-bit
    // against a fresh session from the same initial state.
    let mut drain_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    sess.settle_copies(&mut drain_clk);

    let mut fresh = session::Session::new(Arc::clone(&model), primal_pol);
    let mut sess_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut fresh_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let pivots_before = sess.counters().pivots;
    let sess_out = sess.solve_with_clock(req, None, &mut sess_clk).unwrap();
    let fresh_out = fresh.solve_with_clock(req, None, &mut fresh_clk).unwrap();
    match (sess_out, fresh_out) {
        (solve::Outcome::Optimal(s_view), solve::Outcome::Optimal(f_view)) => {
            assert_eq!(s_view.objective().to_bits(), f_view.objective().to_bits());
            assert_eq!(s_view.safe().unwrap(), f_view.safe().unwrap());
        }
        (s_other, f_other) => panic!("expected optimal solves, got {s_other:?} vs {f_other:?}"),
    }
    assert_eq!(
        sess.counters().pivots - pivots_before,
        fresh.counters().pivots
    );
    assert_eq!(
        sess_clk.view().spent_sub_ticks(),
        fresh_clk.view().spent_sub_ticks()
    );
    assert_eq!(
        sess.diagnostics().trace.path,
        fresh.diagnostics().trace.path
    );
}
