//! Unit tests for warm starts, holds, trail undo, level switches, and objective cutoffs.

use std::sync::Arc;

use milp_exact::value;

use crate::basis::{self as shared_basis, maintenance as trust};
use crate::model::{
    column, objective, row, {builder, fixture},
};
use crate::policy;
use crate::session::{self, hold, snapshot, trail};
use crate::state::{partition, primal};
use crate::{bound, slot, solve};

// x0 + x1 + x2 ≥ 1 over unit boxes at costs 2, 1 and 3: the optimum takes x1, with y = 1.

fn cheapest_of_three() -> (session::Session, [column::Id; 3]) {
    let mut builder = builder::Builder::new();
    let columns: [column::Id; 3] =
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            row::Range::AtLeast(1),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms(columns.iter().copied().zip([2, 1, 3])))
        .unwrap();

    let engine = session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    (engine, columns)
}

fn objective(engine: &mut session::Session) -> f64 {
    match engine.solve(super::request(None)).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        other => panic!("{other:?}"),
    }
}

fn dual_feasible(engine: &session::Session) -> bool {
    let state = engine.state();

    state
        .price()
        .ensure_feasible(
            state.partition(),
            state.domain(),
            policy::numerical::DUAL_FEASIBILITY,
        )
        .is_ok()
}

// Fixing x0 and the basic x1 at 0 makes x2 enter, which raises y to 3 and turns x0's d_j
// negative while x0, fixed, rests at its lower bound. Undoing widens x0 again, where that sign is
// infeasible at lower; the next solve must start dual feasible all the same.
#[test]
fn a_fixed_variable_whose_reduced_cost_changed_sign_is_dual_feasible_after_undo() {
    let (mut engine, [first, second, _]) = cheapest_of_three();
    assert_eq!(objective(&mut engine), 1.0);
    let root = engine.mark();

    let _ = engine.tighten(first, bound::Side::Upper, 0).unwrap();
    let _ = engine.tighten(second, bound::Side::Upper, 0).unwrap();
    assert_eq!(objective(&mut engine), 3.0);
    let x0 = slot::Var::from(first);
    assert_eq!(
        engine.state().partition().status(x0).unwrap(),
        partition::Status::Lower
    );
    assert!(engine.state().price().reduced(x0).unwrap() < -policy::numerical::DUAL_FEASIBILITY);

    engine.undo(root).unwrap();

    assert!(dual_feasible(&engine));
    assert_eq!(objective(&mut engine), 1.0);
}

#[test]
fn every_box_comes_back_bitwise_after_a_full_undo() {
    let mut engine = super::choose_three();
    let fresh = engine.state().domain().clone();
    objective(&mut engine);
    let root = engine.mark();

    for slot in 0..3 {
        let column = column::Id::new(slot);
        let _ = engine.tighten(column, bound::Side::Lower, 1).unwrap();
        objective(&mut engine);
    }
    engine.undo(root).unwrap();

    assert_eq!(engine.state().domain(), &fresh);
    assert_eq!(objective(&mut engine), 6.0);
}

#[test]
fn refused_and_idle_changes_leave_no_trail_entry() {
    let mut engine = super::choose_three();
    let column = column::Id::new(0);
    let before = engine.mark();

    assert_eq!(
        engine.tighten(column, bound::Side::Upper, 1),
        Ok(bound::Tightened::Unchanged)
    );
    assert_eq!(
        engine.tighten(column, bound::Side::Upper, -1),
        Ok(bound::Tightened::Empty)
    );
    assert_eq!(
        engine.tighten(column, bound::Side::Upper, 2),
        Err(bound::Error::Widens {
            side: bound::Side::Upper,
            current: 1,
            requested: 2
        })
    );
    assert_eq!(
        engine.relax(bound::Target::Column(column), bound::Side::Lower, -1),
        Err(bound::Error::BeyondModel {
            side: bound::Side::Lower,
            model: 0,
            requested: -1
        })
    );
    assert_eq!(
        engine.relax(bound::Target::Column(column), bound::Side::Lower, 0),
        Ok(bound::Relaxed::Unchanged)
    );

    assert_eq!(engine.mark(), before);
    assert_eq!(
        engine.bounds(bound::Target::Column(column)),
        Some(fixture::bounds(0, 1))
    );
}

#[test]
fn unknown_targets_are_refused() {
    let mut engine = super::choose_three();
    let column = column::Id::new(5);
    let row = row::Id::new(1);

    assert_eq!(
        engine.tighten(column, bound::Side::Lower, 0),
        Err(bound::Error::UnknownColumn(column))
    );
    assert_eq!(
        engine.relax(bound::Target::Row(row), bound::Side::Lower, 0),
        Err(bound::Error::UnknownRow(row))
    );
    assert_eq!(engine.bounds(bound::Target::Row(row)), None);
}

// The row's range is clipped to its activity range [3, 5] when built, which is as wide as it
// can be relaxed.
#[test]
fn a_row_range_relaxes_only_within_the_model() {
    let mut engine = super::choose_three();
    let row = bound::Target::Row(row::Id::new(0));

    assert_eq!(engine.bounds(row), Some(fixture::bounds(3, 5)));
    assert_eq!(
        engine.relax(row, bound::Side::Upper, 5),
        Ok(bound::Relaxed::Unchanged)
    );
    assert_eq!(
        engine.relax(row, bound::Side::Upper, 6),
        Err(bound::Error::BeyondModel {
            side: bound::Side::Upper,
            model: 5,
            requested: 6
        })
    );
}

#[test]
fn marks_and_holds_of_another_engine_are_foreign() {
    let mut mine = super::choose_three();
    let mut theirs = super::choose_three();

    let mark = theirs.mark();
    let hold = theirs.hold();

    assert_eq!(mine.undo(mark), Err(trail::Error::Foreign { mark }));
    assert_eq!(mine.resume(&hold), Err(hold::Error::Foreign));
}

#[test]
fn a_snapshot_loads_only_into_its_own_model() {
    let mut mine = super::choose_three();
    let theirs = super::choose_three();

    assert_eq!(
        mine.load(&theirs.basis(snapshot::Weights::Keep)),
        Err(snapshot::Error::Foreign)
    );
}

#[test]
fn resume_restores_the_held_iterate_bitwise() {
    let mut engine = super::choose_three();
    objective(&mut engine);
    let held = (
        engine.body.state.clone(),
        engine.body.basis.clone(),
        engine.dual().clone(),
    );
    let hold = engine.hold();
    let mark = engine.mark();

    let _ = engine
        .tighten(column::Id::new(0), bound::Side::Upper, 0)
        .unwrap();
    assert_eq!(objective(&mut engine), 9.0);
    engine.undo(mark).unwrap();
    engine.resume(&hold).unwrap();

    assert_eq!(&engine.body.state, &held.0);
    assert!(engine.body.basis.resumes_as(&held.1));
    assert!(engine.dual().resumes_as(&held.2));
    assert_eq!(engine.resume(&hold), Ok(()));
}

#[test]
fn settled_copies_are_charged_once_to_the_given_clock() {
    let mut engine = super::choose_three();
    objective(&mut engine);
    let hold = engine.hold();
    engine.resume(&hold).unwrap();
    let mut clk = milp_core::clock::DetClock::new(
        milp_core::clock::WorkerId::MAIN,
        milp_core::clock::FamilyWeights::default(),
    );

    engine.settle_copies(&mut clk);
    let charged = clk.spent_sub_ticks();
    engine.settle_copies(&mut clk);

    assert!(charged > 0);
    assert_eq!(clk.spent_sub_ticks(), charged);
}

#[test]
fn a_hold_goes_stale_when_the_trail_moves_or_a_newer_hold_replaces_it() {
    let mut engine = super::choose_three();
    objective(&mut engine);
    let first = engine.hold();
    let mark = engine.mark();

    let _ = engine
        .tighten(column::Id::new(0), bound::Side::Upper, 0)
        .unwrap();
    assert_eq!(engine.resume(&first), Err(hold::Error::Stale));

    engine.undo(mark).unwrap();
    assert_eq!(engine.resume(&first), Ok(()));

    let second = engine.hold();
    assert_eq!(engine.resume(&first), Err(hold::Error::Stale));
    assert_eq!(engine.resume(&second), Ok(()));
}

#[test]
fn a_hold_taken_in_a_popped_branch_is_stale_at_the_same_depth() {
    let mut engine = super::choose_three();
    let root = engine.mark();
    let _ = engine
        .tighten(column::Id::new(0), bound::Side::Upper, 0)
        .unwrap();
    let hold = engine.hold();

    engine.undo(root).unwrap();
    let _ = engine
        .tighten(column::Id::new(1), bound::Side::Upper, 0)
        .unwrap();

    assert_eq!(engine.resume(&hold), Err(hold::Error::Stale));
}

#[test]
fn loading_the_root_snapshot_refactors_once_and_charges_the_next_solve() {
    let mut engine = super::choose_three();
    objective(&mut engine);
    let root = engine.mark();
    let snapshot = engine.basis(snapshot::Weights::Drop);

    let _ = engine
        .tighten(column::Id::new(0), bound::Side::Upper, 0)
        .unwrap();
    assert_eq!(objective(&mut engine), 9.0);
    engine.undo(root).unwrap();
    engine.load(&snapshot).unwrap();

    assert_eq!(engine.counters().rebuilds.routine.load, 1);
    assert_eq!(objective(&mut engine), 6.0);
    assert_eq!(
        engine
            .basis(snapshot::Weights::Drop)
            .status(column::Id::new(0)),
        snapshot.status(column::Id::new(0))
    );
}

// A refactorisation and the weight recomputation each cost one pivot on one row: owed by the
// load, they exhaust a budget of two that the same warm re-solve without a load never touches.
#[test]
fn a_load_is_charged_to_the_next_solve() {
    let budget = |pivots| crate::solve::Request {
        budget: crate::solve::Budget::new(crate::solve::Pivots::new(pivots)),
        cutoff: None,
        bound: crate::solve::Bound::Each,
    };
    let mut engine = super::choose_three();
    objective(&mut engine);
    let snapshot = engine.basis(snapshot::Weights::Drop);

    assert!(matches!(
        engine.solve(budget(2)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    engine.load(&snapshot).unwrap();
    let pivots = engine.counters().pivots;

    assert!(matches!(
        engine.solve(budget(2)).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    assert_eq!(engine.counters().pivots, pivots);
    assert!(matches!(
        engine.solve(budget(2)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
}

pub(super) const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(100_000));

pub(super) fn request(cutoff: Option<i64>) -> solve::Request {
    solve::Request {
        budget: BUDGET,
        cutoff,
        bound: solve::Bound::Each,
    }
}

pub(super) fn ranked_settings() -> policy::SimplexPolicy {
    policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            chuzr: policy::Chuzr::Ranked,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    }
}

// Comparable exact verdict of one solve: optimal value + exact safe bound, Farkas margin, cutoff
// bound, or budget stop.
#[derive(Debug, PartialEq)]
pub(super) enum Exact {
    Optimal(i128, i128),
    Infeasible(value::Value),
    Cutoff(value::Value),
    Budget,
}

pub(super) fn exact_outcome(engine: &mut session::Session, req: solve::Request) -> Exact {
    match engine.solve(req).unwrap() {
        solve::Outcome::Optimal(view) => {
            let safe = view.safe().unwrap().unwrap().value();
            Exact::Optimal(safe.floor().unwrap(), safe.ceil().unwrap())
        }
        solve::Outcome::Infeasible(farkas) => {
            assert!(engine.verify(&farkas).unwrap());
            Exact::Infeasible(farkas.margin())
        }
        solve::Outcome::Cutoff(bound) => Exact::Cutoff(bound.value()),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        }) => Exact::Budget,
        other => panic!("unexpected outcome: {other:?}"),
    }
}

// Solves the current engine's boxes and active objective on a brand-new cold engine.
pub(super) fn cold_exact(
    engine: &session::Session,
    columns: &[column::Id],
    cutoff: Option<i64>,
) -> Exact {
    let mut fresh = session::Session::new(
        Arc::new(engine.model().clone()),
        policy::SimplexPolicy::default(),
    );
    fresh
        .activate(engine.body.state.costs().objective())
        .unwrap();
    for &column in columns {
        let model = fresh.bounds(bound::Target::Column(column)).unwrap();
        let current = engine.bounds(bound::Target::Column(column)).unwrap();
        if current.lower() > model.lower() {
            let _ = fresh
                .tighten(column, bound::Side::Lower, current.lower())
                .unwrap();
        }
        if current.upper() < model.upper() {
            let _ = fresh
                .tighten(column, bound::Side::Upper, current.upper())
                .unwrap();
        }
    }
    for slot in 0..engine.model().rows() {
        let row = crate::model::row::Id::new(slot);
        let model = fresh.bounds(bound::Target::Row(row)).unwrap();
        let current = engine.bounds(bound::Target::Row(row)).unwrap();
        if current.lower() > model.lower() {
            let _ = fresh
                .restrict(row, bound::Side::Lower, current.lower())
                .unwrap();
        }
        if current.upper() < model.upper() {
            let _ = fresh
                .restrict(row, bound::Side::Upper, current.upper())
                .unwrap();
        }
    }
    exact_outcome(&mut fresh, request(cutoff))
}

// Tightening more than rows/8 basic variables never overflows the nonbasic FTRAN limit, never
// triggers a moved FTRAN, marks every changed basic in CHUZR (scan and ranked heap alike), and
// agrees with a cold solve.
#[test]
fn basic_only_bound_changes_skip_ftran_and_keep_tracking_past_the_nonbasic_limit() {
    for settings in [policy::SimplexPolicy::default(), ranked_settings()] {
        let (model, columns) = super::faults::covering();
        let mut engine = session::Session::new(model, settings);
        let _ = exact_outcome(&mut engine, request(None));

        let limit = primal::Moved::limit(engine.model().rows());
        let basics: Vec<column::Id> = columns
            .iter()
            .copied()
            .filter(|&column| {
                let var = slot::Var::from(column);
                engine.body.state.partition().is_basic(var).unwrap()
                    && engine
                        .bounds(bound::Target::Column(column))
                        .unwrap()
                        .upper()
                        > 0
            })
            .take(limit + 3)
            .collect();
        assert!(basics.len() > limit, "need more basics than limit {limit}");

        for &column in &basics {
            let bounds = engine.bounds(bound::Target::Column(column)).unwrap();
            let _ = engine
                .tighten(column, bound::Side::Upper, bounds.upper() - 1)
                .unwrap();
        }
        assert_eq!(
            engine.body.state.moved().tracking(),
            primal::Tracking::Tracked
        );
        assert!(!engine.body.state.moved().has_nonbasics());

        let before = engine.counters();
        let body = &mut *engine.body;
        body.engines
            .dual_mut()
            .begin(&mut body.basis, BUDGET.pivots, None);
        let body = &mut *engine.body;
        body.engines
            .dual_mut()
            .start(
                &mut body.basis,
                &mut body.state,
                &body.scaling,
                &mut engine.stats.counters,
                None,
                &mut milp_core::clock::DetClock::new(
                    milp_core::clock::WorkerId::MAIN,
                    milp_core::clock::FamilyWeights::default(),
                ),
            )
            .unwrap();
        engine.tally();
        let after_start = engine.counters();
        assert_eq!(
            after_start.touched.linear.by_purpose.ftran.moved,
            before.touched.linear.by_purpose.ftran.moved
        );
        assert_eq!(
            after_start.touched.linear.by_purpose.ftran.primal,
            before.touched.linear.by_purpose.ftran.primal
        );
        assert_eq!(
            after_start.touched.passes.recomputed,
            before.touched.passes.recomputed
        );

        let warm = exact_outcome(&mut engine, request(None));
        let cold = cold_exact(&engine, &columns, None);
        assert_eq!(warm, cold);
    }
}

// Tightening nonbasics and undoing them back to their settled values cancels their entries in
// Moved to exact zero, so the next solve pays zero FTRAN and zero recomputation.
#[test]
fn cancelling_nonbasic_moves_across_undo_skip_ftran_completely() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(model, ranked_settings());
    let root = exact_outcome(&mut engine, request(None));
    let mark = engine.mark();

    let nonbasics: Vec<column::Id> = columns
        .iter()
        .copied()
        .filter(|&column| {
            !engine
                .body
                .state
                .partition()
                .is_basic(slot::Var::from(column))
                .unwrap()
        })
        .take(5)
        .collect();
    assert!(!nonbasics.is_empty());

    for &column in &nonbasics {
        let bounds = engine.bounds(bound::Target::Column(column)).unwrap();
        let _ = engine
            .tighten(column, bound::Side::Lower, bounds.lower() + 1)
            .unwrap();
    }
    assert_eq!(
        engine.body.state.moved().tracking(),
        primal::Tracking::Tracked
    );
    assert!(engine.body.state.moved().has_nonbasics());

    engine.undo(mark).unwrap();
    assert_eq!(
        engine.body.state.moved().tracking(),
        primal::Tracking::Tracked
    );
    assert!(engine.body.state.moved().is_empty());

    let before = engine.counters();
    let again = exact_outcome(&mut engine, request(None));
    let after = engine.counters();
    assert_eq!(again, root);
    assert_eq!(after.pivots, before.pivots);
    assert_eq!(
        after.touched.linear.by_purpose.ftran.moved,
        before.touched.linear.by_purpose.ftran.moved
    );
    assert_eq!(
        after.touched.linear.by_purpose.ftran.primal,
        before.touched.linear.by_purpose.ftran.primal
    );
    assert_eq!(
        after.touched.linear.by_purpose.btran.dual,
        before.touched.linear.by_purpose.btran.dual
    );
}

// End-to-end comparison across single-bound tightenings, multi-bound branch/probe sequences,
// undo/restore, unfixing via relax, empty boxes (l > u), perturbed objectives and cost changes:
// warm start, ranked CHUZR and forced from-scratch agree on every exact outcome and the warm
// engine touches strictly fewer from-scratch entries.
#[test]
fn repeated_bound_changes_match_forced_from_scratch_and_reduce_touched_entries() {
    let (model, columns) = super::faults::covering();
    let mut warm = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let mut ranked = session::Session::new(Arc::clone(&model), ranked_settings());
    let mut forced = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());

    let root = exact_outcome(&mut warm, request(None));
    assert_eq!(exact_outcome(&mut ranked, request(None)), root);
    assert_eq!(exact_outcome(&mut forced, request(None)), root);
    let warm_before = warm.counters();
    let forced_before = forced.counters();

    let root_mark_warm = warm.mark();
    let root_mark_ranked = ranked.mark();
    let root_mark_forced = forced.mark();

    let bought: Vec<column::Id> = columns
        .iter()
        .copied()
        .filter(|&column| {
            warm.body
                .state
                .primal()
                .value(slot::Var::from(column))
                .unwrap()
                > 0.5
        })
        .take(8)
        .collect();
    assert!(bought.len() >= 6);

    // 1. Repeated single-bound strong-branching probes with undo (both feasible and infeasible).
    for &column in bought.iter().take(5) {
        let mw = warm.mark();
        let mr = ranked.mark();
        let mf = forced.mark();

        for (side, value) in [(bound::Side::Upper, 0), (bound::Side::Lower, 2)] {
            let tw = warm.tighten(column, side, value).unwrap();
            let tr = ranked.tighten(column, side, value).unwrap();
            let tf = forced.tighten(column, side, value).unwrap();
            assert_eq!(tw, tr);
            assert_eq!(tw, tf);
            if tw == bound::Tightened::Applied {
                forced.shared_basis_mut().distrust();
                let ow = exact_outcome(&mut warm, request(None));
                let or = exact_outcome(&mut ranked, request(None));
                let of = exact_outcome(&mut forced, request(None));
                assert_eq!(ow, of);
                assert_eq!(or, of);
                assert_eq!(ow, cold_exact(&warm, &columns, None));
            }
            warm.undo(mw).unwrap();
            ranked.undo(mr).unwrap();
            forced.undo(mf).unwrap();
        }
    }

    // 2. Empty box (l > u) returns Empty without disturbing optimum or trail.
    let b0 = *bought.first().unwrap();
    let b1 = *bought.get(1).unwrap();
    let b2 = *bought.get(2).unwrap();
    let _ = warm.tighten(b0, bound::Side::Lower, 1).unwrap();
    let _ = ranked.tighten(b0, bound::Side::Lower, 1).unwrap();
    let _ = forced.tighten(b0, bound::Side::Lower, 1).unwrap();
    assert_eq!(
        warm.tighten(b0, bound::Side::Upper, 0),
        Ok(bound::Tightened::Empty)
    );
    assert_eq!(
        ranked.tighten(b0, bound::Side::Upper, 0),
        Ok(bound::Tightened::Empty)
    );
    assert_eq!(
        forced.tighten(b0, bound::Side::Upper, 0),
        Ok(bound::Tightened::Empty)
    );

    // 3. Multi-bound tightening + fixing + unfixing via relax.
    let _ = warm.tighten(b1, bound::Side::Upper, 0).unwrap();
    let _ = ranked.tighten(b1, bound::Side::Upper, 0).unwrap();
    let _ = forced.tighten(b1, bound::Side::Upper, 0).unwrap();
    forced.shared_basis_mut().distrust();
    assert_eq!(
        exact_outcome(&mut warm, request(None)),
        exact_outcome(&mut forced, request(None))
    );
    assert_eq!(
        exact_outcome(&mut ranked, request(None)),
        cold_exact(&warm, &columns, None)
    );

    assert_eq!(
        warm.relax(bound::Target::Column(b1), bound::Side::Upper, 2),
        Ok(bound::Relaxed::Applied)
    );
    assert_eq!(
        ranked.relax(bound::Target::Column(b1), bound::Side::Upper, 2),
        Ok(bound::Relaxed::Applied)
    );
    assert_eq!(
        forced.relax(bound::Target::Column(b1), bound::Side::Upper, 2),
        Ok(bound::Relaxed::Applied)
    );
    forced.shared_basis_mut().distrust();
    assert_eq!(
        exact_outcome(&mut warm, request(None)),
        exact_outcome(&mut forced, request(None))
    );
    assert_eq!(
        exact_outcome(&mut ranked, request(None)),
        cold_exact(&warm, &columns, None)
    );

    // 4. Cost change (level switch) + bound change + undo back to root.
    warm.activate(objective::Id::new(1)).unwrap();
    ranked.activate(objective::Id::new(1)).unwrap();
    forced.activate(objective::Id::new(1)).unwrap();
    let _ = warm.tighten(b2, bound::Side::Upper, 0).unwrap();
    let _ = ranked.tighten(b2, bound::Side::Upper, 0).unwrap();
    let _ = forced.tighten(b2, bound::Side::Upper, 0).unwrap();
    forced.shared_basis_mut().distrust();
    let l1_warm = exact_outcome(&mut warm, request(None));
    let l1_ranked = exact_outcome(&mut ranked, request(None));
    let l1_forced = exact_outcome(&mut forced, request(None));
    assert_eq!(l1_warm, l1_forced);
    assert_eq!(l1_ranked, l1_forced);
    assert_eq!(l1_warm, cold_exact(&warm, &columns, None));

    warm.undo(root_mark_warm).unwrap();
    ranked.undo(root_mark_ranked).unwrap();
    forced.undo(root_mark_forced).unwrap();
    forced.shared_basis_mut().distrust();
    assert_eq!(exact_outcome(&mut warm, request(None)), root);
    assert_eq!(exact_outcome(&mut ranked, request(None)), root);
    assert_eq!(exact_outcome(&mut forced, request(None)), root);

    // 5. Verify touched-entry reduction against forced from-scratch across the probe, relax and
    // level-switch sequence.
    let warm_after = warm.counters();
    let forced_after = forced.counters();
    let warm_recomputed =
        warm_after.touched.passes.recomputed - warm_before.touched.passes.recomputed;
    let forced_recomputed =
        forced_after.touched.passes.recomputed - forced_before.touched.passes.recomputed;
    let warm_primal = warm_after.touched.linear.by_purpose.ftran.primal
        - warm_before.touched.linear.by_purpose.ftran.primal;
    let forced_primal = forced_after.touched.linear.by_purpose.ftran.primal
        - forced_before.touched.linear.by_purpose.ftran.primal;
    let warm_dual = warm_after.touched.linear.by_purpose.btran.dual
        - warm_before.touched.linear.by_purpose.btran.dual;
    let forced_dual = forced_after.touched.linear.by_purpose.btran.dual
        - forced_before.touched.linear.by_purpose.btran.dual;
    assert!(
        warm_recomputed * 3 < forced_recomputed * 2,
        "expected >33% recomputed reduction: warm={warm_recomputed}, forced={forced_recomputed}"
    );
    assert!(
        warm_primal < forced_primal,
        "expected lower ftran.primal: warm={warm_primal}, forced={forced_primal}"
    );
    assert!(
        warm_dual < forced_dual,
        "expected lower btran.dual: warm={warm_dual}, forced={forced_dual}"
    );
}

// Restoring altered working costs when only nonbasic variables were perturbed or shifted recomputes
// those nonbasics directly from y without a BTRAN or full matrix scan and agrees with a cold solve.

#[test]
fn nonbasic_only_cost_restoration_skips_full_reprice_and_matches_cold() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(model, ranked_settings());
    let _ = exact_outcome(&mut engine, request(None));

    let nonbasics: Vec<slot::Var> = columns
        .iter()
        .map(|&column| slot::Var::from(column))
        .filter(|&var| !engine.body.state.partition().is_basic(var).unwrap())
        .take(4)
        .collect();
    assert_eq!(nonbasics.len(), 4);
    for (step, &var) in nonbasics.iter().enumerate() {
        let sign = match engine.body.state.partition().status(var).unwrap() {
            partition::Status::Lower => 1.0,
            partition::Status::Upper => -1.0,
            partition::Status::Basic(_) => unreachable!(),
        };
        engine
            .body
            .state
            .perturb(var, sign * 1e-6 * (step as f64 + 1.0))
            .unwrap();
    }

    let y_before = engine.body.state.price().y().clone();
    let before = engine.counters();
    let body = &mut *engine.body;
    assert_eq!(
        body.basis
            .restore_carried(&mut body.state, &body.scaling)
            .unwrap(),
        shared_basis::verify::Restored::Carried
    );
    assert_eq!(engine.body.state.price().y(), &y_before);
    engine.tally();
    let after_restore = engine.counters();
    assert_eq!(
        after_restore.touched.linear.by_purpose.btran.dual,
        before.touched.linear.by_purpose.btran.dual
    );
    assert!(
        after_restore.touched.passes.recomputed > before.touched.passes.recomputed
            && after_restore.touched.passes.recomputed - before.touched.passes.recomputed
                < u64::from(engine.model().rows()),
        "expected sparse charged restoration, got recomputed delta {}",
        after_restore.touched.passes.recomputed - before.touched.passes.recomputed
    );

    let basic = columns
        .iter()
        .copied()
        .find(|&column| {
            engine
                .body
                .state
                .partition()
                .is_basic(slot::Var::from(column))
                .unwrap()
        })
        .unwrap();
    let _ = engine.tighten(basic, bound::Side::Upper, 0).unwrap();
    let warm = exact_outcome(&mut engine, request(None));
    assert_eq!(warm, cold_exact(&engine, &columns, None));
}

// When any basic variable's working cost was altered, incremental restoration declines cleanly
// without mutating state, honestly charges every entry it inspected, and the solve falls back to a
// full reprice matching a cold solve.
#[test]
fn basic_cost_alteration_falls_back_cleanly_to_full_reprice() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
    let _ = exact_outcome(&mut engine, request(None));

    let nonbasics: Vec<slot::Var> = columns
        .iter()
        .map(|&column| slot::Var::from(column))
        .filter(|&var| !engine.body.state.partition().is_basic(var).unwrap())
        .take(5)
        .collect();
    for &var in &nonbasics {
        engine.body.state.perturb(var, 1e-6).unwrap();
    }
    let basic = columns
        .iter()
        .map(|&column| slot::Var::from(column))
        .find(|&var| engine.body.state.partition().is_basic(var).unwrap())
        .unwrap();
    engine.body.state.perturb(basic, 1e-5).unwrap();
    let snapshot_state = engine.body.state.clone();
    let before = engine.counters();
    let body = &mut *engine.body;
    assert_eq!(
        body.basis
            .restore_carried(&mut body.state, &body.scaling)
            .unwrap(),
        shared_basis::verify::Restored::Fallback
    );
    assert_eq!(engine.body.state, snapshot_state);
    engine.tally();
    let after = engine.counters();
    assert_eq!(
        after.touched.passes.recomputed - before.touched.passes.recomputed,
        nonbasics.len() as u64 + 1
    );

    let warm = exact_outcome(&mut engine, request(None));
    assert_eq!(warm, cold_exact(&engine, &columns, None));
}

// Repeated cancelling shifts never duplicate a variable in `altered`, and when a large scaled true
// cost absorbs a small shift into `working` before a mid-solve `reprice`, direct restoration from
// `y` still matches a full `reprice` bit-for-bit.
#[test]
fn cancelling_shifts_and_absorbed_wide_shifts_restore_bitwise_with_reprice() {
    let mut builder = builder::Builder::new();
    let wide = builder.column(fixture::bounds(0, 1)).unwrap();
    let other = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(
            fixture::terms([(wide, 1), (other, 1)]),
            row::Range::AtLeast(1),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(wide, 1_i64 << 40), (other, 1)]))
        .unwrap();
    let mut engine =
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    let _ = exact_outcome(&mut engine, request(None));

    // Lower objective exponent to 0 so `base[wide] = 2^40` (ulp = 2^-12 >> 1e-6).
    let _ = engine.body.state.rescale_costs(0);
    let body = &mut *engine.body;
    body.engines
        .dual_mut()
        .reprice(&mut body.basis, &mut body.state, &body.scaling)
        .unwrap();

    let var = slot::Var::from(wide);
    assert!(!engine.body.state.partition().is_basic(var).unwrap());
    let original_d = engine.body.state.price().reduced(var).unwrap();

    // Shift +1e-6, -1e-6, +1e-6: absorbed into `working == base`, and listed once.
    engine.body.state.set_reduced(var, -1e-6).unwrap();
    let _ = engine.body.state.shift_to_zero(var).unwrap();
    engine.body.state.set_reduced(var, 1e-6).unwrap();
    let _ = engine.body.state.shift_to_zero(var).unwrap();
    engine.body.state.set_reduced(var, -1e-6).unwrap();
    let _ = engine.body.state.shift_to_zero(var).unwrap();
    assert_eq!(engine.body.state.costs().altered_count(), 1);

    let body = &mut *engine.body;
    // Simulate a mid-solve `Recompute::duals` reading `working` (which absorbed the 1e-6 shift).
    body.basis.reprice(&mut body.state, &body.scaling).unwrap();
    assert_eq!(
        engine.body.state.price().reduced(var).unwrap().to_bits(),
        original_d.to_bits()
    );

    let mut reference_state = engine.body.state.clone();
    let mut reference_basis = engine.shared_basis().clone();
    reference_state.restore_costs();
    reference_basis
        .reprice(&mut reference_state, &engine.body.scaling)
        .unwrap();

    let body = &mut *engine.body;
    assert_eq!(
        body.basis
            .restore_carried(&mut body.state, &body.scaling)
            .unwrap(),
        shared_basis::verify::Restored::Carried
    );
    assert_eq!(
        engine.body.state.price().reduced(var).unwrap().to_bits(),
        reference_state.price().reduced(var).unwrap().to_bits()
    );
}

// Activating another objective already reprices y and d on the current factor; the next solve's
// prologue does not pay for a second reprice, while load and append still clear Standing::Priced.
#[test]
fn level_switch_prices_once_without_duplicate_reprice_in_start() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(model, ranked_settings());
    let _ = exact_outcome(&mut engine, request(None));

    engine.activate(objective::Id::new(1)).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Priced
    );
    let first = *columns.first().unwrap();
    let _ = engine.tighten(first, bound::Side::Upper, 0).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Priced
    );

    let before_start = engine.counters();
    let body = &mut *engine.body;
    body.engines
        .dual_mut()
        .begin(&mut body.basis, BUDGET.pivots, None);
    let body = &mut *engine.body;
    body.engines
        .dual_mut()
        .start(
            &mut body.basis,
            &mut body.state,
            &body.scaling,
            &mut engine.stats.counters,
            None,
            &mut milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                milp_core::clock::FamilyWeights::default(),
            ),
        )
        .unwrap();
    engine.tally();
    let after_start = engine.counters();
    assert_eq!(
        after_start.touched.linear.by_purpose.btran.dual,
        before_start.touched.linear.by_purpose.btran.dual
    );

    let warm = exact_outcome(&mut engine, request(None));
    assert_eq!(warm, cold_exact(&engine, &columns, None));

    // A basis load or appended row clears Standing::Priced back to Unverified.
    engine.activate(objective::Id::new(0)).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Priced
    );
    let snap = engine.basis(snapshot::Weights::Keep);
    engine.load(&snap).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Unverified
    );

    let _ = exact_outcome(&mut engine, request(None));
    engine.activate(objective::Id::new(1)).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Priced
    );
    let cut = fixture::terms(columns.iter().take(3).map(|&column| (column, 1)));
    engine.append_row(cut, row::Range::AtMost(4)).unwrap();
    assert_eq!(
        engine.shared_basis().trust().standing(),
        trust::Standing::Unverified
    );
    let warm = exact_outcome(&mut engine, request(None));
    assert_eq!(warm, cold_exact(&engine, &columns, None));
}

// At a full acceptance (`drift = 1`) after altered working costs with no nonbasic flips on
// restoration, `verify_duals` skips the redundant second primal recomputation and primal residual
// pass while matching a cold solve identically.
#[test]
fn full_acceptance_after_altered_costs_skips_redundant_primal_when_no_nonbasic_flips() {
    let mut settings = ranked_settings();
    settings.acceptance.drift = 1;
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(model, settings);
    let _ = exact_outcome(&mut engine, request(None));

    // Perturb a nonbasic so the solve enters Acceptance::accept with altered costs and no flip.
    let nonbasic = columns
        .iter()
        .map(|&column| slot::Var::from(column))
        .find(|&var| !engine.body.state.partition().is_basic(var).unwrap())
        .unwrap();
    let sign = match engine.body.state.partition().status(nonbasic).unwrap() {
        partition::Status::Lower => 1.0,
        partition::Status::Upper => -1.0,
        partition::Status::Basic(_) => unreachable!(),
    };
    let basic = columns
        .iter()
        .copied()
        .find(|&column| {
            engine
                .body
                .state
                .partition()
                .is_basic(slot::Var::from(column))
                .unwrap()
        })
        .unwrap();
    let _ = engine.tighten(basic, bound::Side::Upper, 0).unwrap();
    engine.body.state.perturb(nonbasic, sign * 1e-6).unwrap();

    let before = engine.counters();
    let warm = exact_outcome(&mut engine, request(None));
    let after = engine.counters();
    assert_eq!(warm, cold_exact(&engine, &columns, None));
    assert!(
        after.rebuilds.verification.possibly_optimal
            > before.rebuilds.verification.possibly_optimal,
        "expected full acceptance"
    );
}

const QUALITY: [i64; 5] = [3, 5, 2, 4, 1];
const COST: [i64; 5] = [7, 1, 3, 2, 1];

// At most two of five unit columns. Level 0 maximises quality, as the negated objective; level 1
// minimises cost. Level 0's tolerance row carries its terms over the loosest range, to be
// restricted once level 0 is done.
struct Levels {
    engine: session::Session,
    columns: Vec<column::Id>,
    tolerance: row::Id,
    quality: objective::Id,
    cost: objective::Id,
}

impl Levels {
    fn new() -> Levels {
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = (0..5)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                row::Range::AtMost(2),
            )
            .unwrap();
        let negated = || fixture::terms(columns.iter().copied().zip(QUALITY.map(|value| -value)));
        let tolerance = builder
            .row(negated(), row::Range::AtLeast(-column::Bounds::LIMIT))
            .unwrap();
        let (builder, ids) = builder
            .objectives([negated(), fixture::terms(columns.iter().copied().zip(COST))])
            .unwrap();
        let [quality, cost] = ids.as_slice() else {
            panic!("{ids:?}");
        };
        let engine =
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());

        Levels {
            engine,
            columns,
            tolerance,
            quality: *quality,
            cost: *cost,
        }
    }

    // The proven bound, rounded up, and the vertex's values.
    fn solve(&mut self) -> (i64, Vec<f64>) {
        match self.engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => (
                i64::try_from(view.safe().unwrap().unwrap().value().ceil().unwrap()).unwrap(),
                self.columns
                    .iter()
                    .map(|&column| view.value(column).unwrap())
                    .collect(),
            ),
            other => panic!("{other:?}"),
        }
    }

    fn quality(values: &[f64]) -> f64 {
        values
            .iter()
            .zip(QUALITY)
            .map(|(value, quality)| value * quality as f64)
            .sum()
    }
}

// The level's limit loosens toward worse values whatever the sign, and never below the
// incumbent: max(v_inc, b + ⌊tolerance·|b|⌋) with a tolerance of 1/4.
fn limit(bound: i64, incumbent: i64) -> i64 {
    incumbent.max(bound + bound.abs() / 4)
}

#[test]
fn a_maximised_level_with_a_tolerance_keeps_its_incumbent_feasible_after_restrict() {
    let mut levels = Levels::new();
    let (bound, values) = levels.solve();
    let incumbent = -Levels::quality(&values).round() as i64;
    assert_eq!((bound, incumbent), (-9, -9));
    let root = levels.engine.mark();

    let limit = limit(bound, incumbent);
    assert_eq!(limit, -7);
    assert!(
        (-9_i64 * 5).div_euclid(4) < incumbent,
        "⌊b·(1 + tolerance)⌋ excludes it"
    );
    assert_eq!(
        levels
            .engine
            .restrict(levels.tolerance, bound::Side::Upper, limit),
        Ok(bound::Tightened::Applied)
    );
    assert!(incumbent <= limit);
    levels.engine.activate(levels.cost).unwrap();

    let (cost, values) = levels.solve();
    assert_eq!(cost, 2);
    assert!(-Levels::quality(&values) <= limit as f64 + 1e-9);

    levels.engine.activate(levels.quality).unwrap();
    assert_eq!(levels.solve().0, -9);

    levels.engine.undo(root).unwrap();
    assert_eq!(
        levels.engine.bounds(bound::Target::Row(levels.tolerance)),
        Some(column::Bounds::new(-15, 0).unwrap())
    );
    assert_eq!(levels.solve().0, -9);
}

// A level cut short by its budget proves a bound below its incumbent. The tolerance applied to
// that bound alone would exclude the incumbent and leave the level infeasible; the limit keeps
// it.
#[test]
fn a_level_bound_below_its_incumbent_restricts_to_the_incumbent() {
    let mut levels = Levels::new();
    let (_, values) = levels.solve();
    let incumbent = -Levels::quality(&values).round() as i64;
    let bound: i64 = -14;
    let root = levels.engine.mark();

    assert_eq!(bound + bound.abs() / 4, -11);
    let _ = levels
        .engine
        .restrict(levels.tolerance, bound::Side::Upper, -11)
        .unwrap();
    assert!(matches!(
        levels.engine.solve(super::request(None)).unwrap(),
        solve::Outcome::Infeasible(_)
    ));
    levels.engine.undo(root).unwrap();

    assert_eq!(limit(bound, incumbent), incumbent);
    let _ = levels
        .engine
        .restrict(
            levels.tolerance,
            bound::Side::Upper,
            limit(bound, incumbent),
        )
        .unwrap();
    assert_eq!(levels.solve().0, incumbent);
}

#[test]
fn activating_is_trailed_and_the_active_objective_leaves_no_entry() {
    let mut levels = Levels::new();
    levels.solve();
    let root = levels.engine.mark();

    levels.engine.activate(levels.quality).unwrap();
    assert_eq!(levels.engine.mark(), root);
    assert!(matches!(
        levels.engine.activate(objective::Id::new(2)),
        Err(objective::Error::Unknown(_))
    ));
    assert_eq!(levels.engine.mark(), root);

    levels.engine.activate(levels.cost).unwrap();
    assert_ne!(levels.engine.mark(), root);
    assert_eq!(levels.solve().0, 0);
    levels.engine.undo(root).unwrap();
    assert_eq!(levels.solve().0, -9);
}

#[test]
fn a_hold_goes_stale_across_a_level_switch_and_resumes_once_it_is_undone() {
    let mut levels = Levels::new();
    levels.solve();
    let root = levels.engine.mark();
    let hold = levels.engine.hold();

    levels.engine.activate(levels.cost).unwrap();
    assert_eq!(levels.engine.resume(&hold), Err(hold::Error::Stale));
    levels.solve();

    levels.engine.undo(root).unwrap();
    assert_eq!(levels.engine.resume(&hold), Ok(()));
    assert_eq!(levels.solve().0, -9);
}

// With cost active and quality held at its optimum, the cost optimum is 3. A cutoff of -5 lies
// below every cost bound, which is never negative, but above the quality bound of -9: the bound
// the solve proves, whether it prunes itself or leaves the prune to the caller, is the cost's.
#[test]
fn a_cutoff_is_judged_in_the_active_objective() {
    let mut levels = Levels::new();
    levels.solve();
    levels.engine.activate(levels.cost).unwrap();
    let _ = levels
        .engine
        .restrict(levels.tolerance, bound::Side::Upper, -9)
        .unwrap();

    match levels.engine.solve(super::request(Some(-5))).unwrap() {
        solve::Outcome::Cutoff(bound) => assert!(bound.exceeds(-5) && !bound.exceeds(3)),
        solve::Outcome::Optimal(view) => {
            assert_eq!(view.objective().unwrap(), 3.0);
            assert!(view.safe().unwrap().unwrap().exceeds(-5));
        }
        other => panic!("{other:?}"),
    }

    levels.engine.activate(levels.quality).unwrap();
    match levels.engine.solve(super::request(Some(-5))).unwrap() {
        solve::Outcome::Optimal(view) => assert!(!view.safe().unwrap().unwrap().exceeds(-5)),
        other => panic!("{other:?}"),
    }
}

// Four rows x_i + z_i ≥ 1 at costs 1 and 2, solved by the dual simplex at x_i = 1. Capping each
// basic x_i at 0 then leaves every row infeasible, and the optimum takes z_i = 1 instead. `solves`
// between the cap and the last dual solve run `method` with those pivots, moving x_B and taking up
// the recorded moves.
fn dual_after_stopped(method: policy::Method, solves: &[u32]) -> f64 {
    let mut builder = builder::Builder::new();
    let pairs: [[column::Id; 2]; 4] = std::array::from_fn(|_| {
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 10)).unwrap())
    });
    for [x, z] in pairs {
        builder
            .row(fixture::terms([(x, 1), (z, 1)]), row::Range::AtLeast(1))
            .unwrap();
    }
    let costs = pairs.iter().flat_map(|&[x, z]| [(x, 1), (z, 2)]);
    let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
    let mut settings = policy::SimplexPolicy::default();
    settings.dispatch.method = policy::Method::Dual;
    let mut engine = session::Session::new(Arc::new(builder.build()), settings);
    assert_eq!(objective(&mut engine), 4.0);

    for [x, _] in pairs {
        let _ = engine.tighten(x, bound::Side::Upper, 0).unwrap();
    }
    engine.set_method(method).unwrap();
    for &pivots in solves {
        let stopped = engine
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(pivots)),
                ..super::request(None)
            })
            .unwrap();
        assert!(
            matches!(
                stopped,
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                })
            ),
            "{stopped:?}"
        );
    }
    engine.set_method(policy::Method::Dual).unwrap();
    objective(&mut engine)
}

// The dual's list of infeasible rows is not told of the moves another engine makes: a dual solve
// after one must look at every row again, or it misses rows and stops short of the optimum.
#[test]
fn dual_prices_every_infeasible_row_after_another_engine_moved_the_basics() {
    for method in [policy::Method::Primal, policy::Method::Sifting] {
        for pivots in 1..=3 {
            assert_eq!(
                dual_after_stopped(method, &[pivots]),
                8.0,
                "{method:?} {pivots}"
            );
        }
    }
}

// A solve another engine stopped on its budget is not the dual's to go on with: stopped before its
// first pivot, the primal simplex leaves its phase-one reduced costs, which are not dual feasible.
#[test]
fn dual_starts_afresh_after_another_engine_stopped_on_its_budget() {
    for method in [policy::Method::Primal, policy::Method::Sifting] {
        assert_eq!(dual_after_stopped(method, &[0]), 8.0, "{method:?}");
        assert_eq!(dual_after_stopped(method, &[0, 1]), 8.0, "{method:?}");
    }
}

// Columns with a ±2⁴⁴ stand-in for an open side leave rounding in x_B far above the feasibility
// tolerance, so every phase-two optimum looks infeasible, phase one repairs it, and the next one
// does again.
fn open_columns(
    costs: [i64; 2],
    upper: [Option<i64>; 2],
    ranges: [([i64; 2], i64, i64); 2],
) -> (session::Session, [column::Id; 2]) {
    let mut builder = builder::Builder::new();
    let columns = upper.map(|upper| {
        let limit = column::Bounds::LIMIT;
        builder
            .steered(
                fixture::bounds(-limit, upper.unwrap_or(limit)),
                column::Steering::of(
                    column::SideRole::Steering,
                    column::SideRole::from_steering(upper.is_none()),
                ),
            )
            .unwrap()
    });
    for (coefficients, lower, upper) in ranges {
        let terms = columns.into_iter().zip(coefficients);
        let terms = terms.filter(|&(_, a)| a != 0);
        builder
            .row(fixture::terms(terms), fixture::between(lower, upper))
            .unwrap();
    }
    let costs = columns
        .into_iter()
        .zip(costs)
        .filter(|&(_, cost)| cost != 0);
    let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
    let mut settings = policy::SimplexPolicy::default();
    settings.dispatch.method = policy::Method::Primal;
    (
        session::Session::new(Arc::new(builder.build()), settings),
        columns,
    )
}

fn stops_without_cycling(engine: &mut session::Session, trouble: solve::Trouble) {
    let before = engine.counters().pivots;
    let stopped = engine
        .solve(solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(20_000)),
            ..super::request(None)
        })
        .unwrap();
    match stopped {
        solve::Outcome::Unsolved(unsolved) => {
            assert_eq!(unsolved.cause, solve::Cause::Numerical(trouble));
        }
        other => panic!("{other:?}"),
    }
    assert!(engine.counters().pivots - before < 5_000);
}

#[test]
fn a_primal_solve_stops_when_its_phases_keep_undoing_each_other() {
    let (mut engine, _) = open_columns(
        [-2, 4],
        [Some(0), Some(-8)],
        [([-4, 7], 5, 7), ([4, -7], -6, -4)],
    );
    stops_without_cycling(&mut engine, solve::Trouble::Residual);
}

// Refining x_B for the strict rows shows at once that no pivot helps, so the phases take no turns.
#[test]
fn a_primal_solve_with_no_usable_pivot_on_open_columns_stops() {
    for start in [None, Some(policy::Method::Dual)] {
        let (mut engine, [x, _]) = open_columns(
            [0, 4],
            [Some(5), Some(-7)],
            [([9, -9], -9, 12), ([7, -7], 2, 8)],
        );
        if let Some(method) = start {
            engine.set_method(method).unwrap();
            let first = engine.solve(super::request(None)).unwrap();
            assert!(matches!(first, solve::Outcome::Optimal(_)));
            let _ = engine.tighten(x, bound::Side::Upper, 4).unwrap();
            engine.set_method(policy::Method::Primal).unwrap();
        }
        stops_without_cycling(&mut engine, solve::Trouble::PivotInstability);
    }
}

// The rows prove a free column both at most -1 and at least 15/2, in the ratio 2 : 9, which no
// power-of-two grid holds: the ray must cancel the column exactly to prove anything.
#[test]
fn a_ray_that_cancels_a_free_column_in_ninths_is_certified() {
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Auto,
    ] {
        let (mut engine, _) = open_columns(
            [-4, 0],
            [None, Some(5)],
            [([9, 0], -30, -9), ([-2, 0], -16, -15)],
        );
        engine.set_method(method).unwrap();
        let outcome = engine.solve(super::request(None)).unwrap();
        assert!(
            matches!(outcome, solve::Outcome::Infeasible(_)),
            "{method:?}"
        );
    }
}

// Undoing to the current mark changes nothing, so the stopped solve goes on under its new budget.
#[test]
fn an_idle_undo_keeps_a_stopped_solve_going() {
    for method in [
        policy::Method::Dual,
        policy::Method::Primal,
        policy::Method::Sifting,
    ] {
        // One row and many improving columns, so sifting prices a seed of them before it pivots.
        let mut builder = builder::Builder::new();
        let columns: [column::Id; 12] =
            std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
        builder
            .row(
                fixture::terms(columns.map(|column| (column, 1))),
                row::Range::AtMost(6),
            )
            .unwrap();
        let costs = columns.into_iter().zip(-12..);
        let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = method;
        let mut engine = session::Session::new(Arc::new(builder.build()), settings);

        let stopped = engine
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(1)),
                ..super::request(None)
            })
            .unwrap();
        assert!(matches!(
            stopped,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })
        ));
        engine.undo(engine.mark()).unwrap();
        assert_eq!(objective(&mut engine), -57.0, "{method:?}");
    }
}
