use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::dual::{self, fault, inverse};
use crate::engine::{self, run, settings, tests};
use crate::index::Key as _;
use crate::model::{builder, fixture, generator};
use crate::{
    basis, bound, column, counter, cut, factor, hot, objective, outcome, row, slot, solve,
};

fn objective(engine: &mut engine::Engine) -> f64 {
    match engine.solve(tests::request(None)).unwrap() {
        outcome::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

fn columns() -> [column::Id; 2] {
    [column::Id::new(0), column::Id::new(1)]
}

// x0 + x1 ≤ 1 over choose_three's columns: the optimum moves from 1 + 2 + 3 to 1 + 3 + 4.
fn cut(engine: &mut engine::Engine) -> row::Id {
    engine
        .append_row(
            fixture::terms(columns().map(|column| (column, 1))),
            row::Range::AtMost(1),
        )
        .unwrap()
}

#[test]
fn a_cut_is_refused_as_the_builder_refuses_a_row() {
    let mut engine = tests::choose_three();
    let [first, _] = columns();

    assert_eq!(
        engine.append_row(
            fixture::terms([(column::Id::new(5), 1)]),
            row::Range::AtMost(0)
        ),
        Err(cut::Error::UnknownColumn(column::Id::new(5)))
    );
    assert_eq!(
        engine.append_row(fixture::terms([(first, 1)]), row::Range::AtLeast(2)),
        Err(cut::Error::UnreachableRange {
            range: row::Range::AtLeast(2),
            activity_lower: 0,
            activity_upper: 1,
        })
    );

    let mut builder = builder::Builder::new();
    let wide = builder
        .column(fixture::bounds(0, column::Bounds::LIMIT))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(wide, 1)])).unwrap();
    let mut wide_engine =
        engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    assert_eq!(
        wide_engine.append_row(fixture::terms([(wide, 2)]), row::Range::AtLeast(0)),
        Err(cut::Error::RowNotRepresentable {
            range: row::Range::AtLeast(0),
            activity_lower: 0,
            activity_upper: 2 * i128::from(column::Bounds::LIMIT),
        })
    );
    assert_eq!((engine.model().rows(), wide_engine.model().rows()), (1, 0));
    assert_eq!(objective(&mut engine), 6.0);
}

#[test]
fn a_cut_survives_undo_keeps_marks_valid_and_matches_a_model_built_with_it() {
    let mut engine = tests::choose_three();
    let built = engine.model().clone();
    assert_eq!(objective(&mut engine), 6.0);
    let root = engine.mark();
    let _ = engine
        .tighten(column::Id::new(2), bound::Side::Upper, 0)
        .unwrap();
    let child = engine.mark();

    let row = cut(&mut engine);
    assert_eq!(row, row::Id::new(1));
    assert_eq!((engine.model().rows(), built.rows()), (2, 1));
    assert_eq!(engine.counters().rebuilds.cut, 1);
    assert_eq!(objective(&mut engine), 10.0);

    engine.undo(child).unwrap();
    engine.undo(root).unwrap();
    assert_eq!(objective(&mut engine), 8.0);

    let mut cold = engine::Engine::new(
        Arc::new(engine.model().clone()),
        settings::Settings::default(),
    );
    assert_eq!(objective(&mut cold), 8.0);
    assert_eq!(
        engine.relax(bound::Target::Row(row), bound::Side::Lower, -1),
        Err(bound::Error::BeyondModel {
            side: bound::Side::Lower,
            model: 0,
            requested: -1,
        })
    );
}

#[test]
fn a_cut_on_a_fresh_engine_waits_for_the_first_solve_to_factorise() {
    let mut engine = tests::choose_three();

    cut(&mut engine);

    assert_eq!(engine.counters().rebuilds.cut, 0);
    assert_eq!(objective(&mut engine), 8.0);
}

#[test]
fn a_snapshot_taken_before_a_cut_loads_with_the_cut_basic() {
    for weights in [basis::Weights::Keep, basis::Weights::Drop] {
        let mut engine = tests::choose_three();
        assert_eq!(objective(&mut engine), 6.0);
        let snapshot = engine.basis(weights);
        cut(&mut engine);

        engine.load(&snapshot).unwrap();
        assert_eq!(objective(&mut engine), 8.0);
    }
}

#[test]
fn a_snapshot_with_rows_the_engine_lacks_is_refused() {
    let mut engine = tests::choose_three();
    let model = Arc::new(engine.model().clone());
    let mut other = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    objective(&mut engine);
    cut(&mut engine);
    objective(&mut engine);

    let snapshot = engine.basis(basis::Weights::Keep);

    assert_eq!(
        other.load(&snapshot),
        Err(basis::Error::Rows {
            snapshot: 2,
            engine: 1,
        })
    );
}

// Two engines on one model that took different cuts both have a second row, but not the same
// one: a basis of either describes a row the other lacks.
#[test]
fn a_snapshot_from_a_copy_that_took_another_cut_is_foreign() {
    let mut engine = tests::choose_three();
    let model = Arc::new(engine.model().clone());
    let mut other = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    objective(&mut engine);
    objective(&mut other);
    cut(&mut engine);
    other
        .append_row(
            fixture::terms(columns().map(|column| (column, 1))),
            row::Range::AtMost(2),
        )
        .unwrap();
    objective(&mut engine);

    assert_eq!(
        other.load(&engine.basis(basis::Weights::Keep)),
        Err(basis::Error::Foreign)
    );
    assert_eq!(
        engine.load(&other.basis(basis::Weights::Keep)),
        Err(basis::Error::Foreign)
    );
}

// A copy of the engine's extended model shares its lineage, so the engine's basis loads there.
#[test]
fn a_snapshot_loads_into_a_copy_of_the_extended_model() {
    let mut engine = tests::choose_three();
    objective(&mut engine);
    cut(&mut engine);
    objective(&mut engine);
    let mut copy = engine::Engine::new(
        Arc::new(engine.model().clone()),
        settings::Settings::default(),
    );

    copy.load(&engine.basis(basis::Weights::Keep)).unwrap();
    assert_eq!(objective(&mut copy), 8.0);
}

#[test]
fn a_hold_taken_before_a_cut_is_stale() {
    let mut engine = tests::choose_three();
    objective(&mut engine);
    let hold = engine.hold();

    cut(&mut engine);

    assert_eq!(engine.resume(&hold), Err(hot::Error::Stale));
    assert_eq!(objective(&mut engine), 8.0);
}

#[test]
fn a_cut_is_charged_to_the_next_solve() {
    let mut engine = tests::choose_three();
    objective(&mut engine);
    cut(&mut engine);

    let tight = crate::solve::Request {
        budget: crate::solve::Budget {
            pivots: crate::solve::Pivots::new(2),
        },
        cutoff: None,
        bound: crate::solve::Bound::Each,
    };
    let outcome = engine.solve(tight).unwrap();

    assert!(
        matches!(
            outcome,
            outcome::Outcome::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Budget,
                ..
            })
        ),
        "{outcome:?}"
    );
}

// x0 ∈ [0, 1], x1 ∈ [0, 2^46], x2 ∈ [0, 2^50] with 2·x0 = 1 and 128·x1 = x0, at cost x2: a wide
// LP whose optimum leaves x2 at 0. The cut x1 − sign·x2 ≤ 0 then needs x2 = 1/256, or none,
// which the loose tolerance of about 1/150 on the cut's row lets pass at x2 = 0. With x2's box
// tightened, the vertex check finds the cut violated and the strict tolerance, the cut's logical
// included, takes the solve on.
fn wide_with_cut(sign: i64) -> engine::Engine {
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 1)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 1 << 46)).unwrap();
    let x2 = builder.column(fixture::bounds(0, 1 << 50)).unwrap();
    builder
        .row(fixture::terms([(x0, 2)]), row::Range::Equal(1))
        .unwrap();
    builder
        .row(fixture::terms([(x1, 128), (x0, -1)]), row::Range::Equal(0))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(x2, 1)])).unwrap();
    let mut engine = engine::Engine::new(Arc::new(builder.build()), settings::Settings::default());
    assert_eq!(objective(&mut engine), 0.0);

    let _ = engine
        .append_row(
            fixture::terms([(x1, 1), (x2, -sign)]),
            row::Range::AtMost(0),
        )
        .unwrap();
    let _ = engine.tighten(x2, bound::Side::Upper, 1 << 49).unwrap();
    engine
}

#[test]
fn a_cut_on_a_wide_lp_holds_its_vertex_to_the_strict_tolerance() {
    match wide_with_cut(1).solve(tests::request(None)).unwrap() {
        outcome::Outcome::Optimal(view) => {
            assert_eq!(view.value(column::Id::new(2)), Some(1.0 / 256.0));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        wide_with_cut(-1).solve(tests::request(None)).unwrap(),
        outcome::Outcome::Infeasible(_)
    ));
}

// The retried test's twenty blocks, x_i + z_i + z_(i−1) ≤ 1 and x_i − w_i ≤ 1 with x_i at cost −1
// and z_i at cost 100·2^30, but with w_i free above, a steering side at 2^33 standing in for it.
// The slack basis is the optimum the model-unit check rejects; its y = 0 proves −80.

fn steered() -> engine::Engine {
    let mut builder = builder::Builder::new();
    let above = column::Steering {
        lower: false,
        upper: true,
    };
    let blocks: Vec<_> = (0..20)
        .map(|_| {
            (
                builder.column(fixture::bounds(0, 4)).unwrap(),
                builder.column(fixture::bounds(0, 4)).unwrap(),
                builder.steered(fixture::bounds(0, 1 << 33), above).unwrap(),
            )
        })
        .collect();
    for (at, &(x, z, w)) in blocks.iter().enumerate() {
        let before = at.checked_sub(1).and_then(|before| blocks.get(before));
        let terms = [(x, 1), (z, 1)]
            .into_iter()
            .chain(before.map(|&(_, z, _)| (z, 1)));
        builder
            .row(fixture::terms(terms), row::Range::AtMost(1))
            .unwrap();
        builder
            .row(fixture::terms([(x, 1), (w, -1)]), row::Range::AtMost(1))
            .unwrap();
    }
    let costs = blocks
        .iter()
        .flat_map(|&(x, z, _)| [(x, -1), (z, 100 << 30)]);
    let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
    engine::Engine::new(Arc::new(builder.build()), settings::Settings::default())
}

fn request(pivots: u32) -> solve::Request {
    solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(pivots),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    }
}

fn unsolved(outcome: outcome::Outcome<'_>) -> outcome::Unsolved {
    match outcome {
        outcome::Outcome::Unsolved(unsolved) => unsolved,
        other => panic!("{other:?}"),
    }
}

// A retry that spends its allowance stops at an iterate whose bound may read less than the
// optimum it rejected, as through steering sides on a large LP: here a scaled dual of −1 set on
// x_0 + z_0 ≤ 1 stands in for it, since any y gives a weak-duality bound (a dual on the steered
// row x_0 − w_0 ≤ 1 would be clamped away). The solve, `bound` and a deferred capture all give
// the rejected optimum's −80, proved against the same rows and boxes, with no multipliers.
#[test]
fn a_capped_retry_keeps_the_rejected_optimums_bound_when_it_is_the_larger() {
    let mut engine = steered();
    let mark = engine.mark();
    let first = unsolved(engine.solve(request(2)).unwrap());
    assert_eq!(first.cause, outcome::Cause::Budget);
    assert!(engine.dual.retrying());
    let rejected = engine.dual.held(engine.binding()).unwrap();
    assert_eq!(rejected.approximate(), -80.0);
    // The iterate two pivots on proves more, so it is the bound, with its multipliers.
    assert_eq!(first.bound.unwrap().value().approximate(), -77.0);
    assert!(engine.multipliers().is_some());

    engine.dual.spend_retry();
    engine
        .state
        .set_dual(slot::Row::from_slot(0), -1.0)
        .unwrap();
    let capped = unsolved(engine.solve(request(u32::MAX)).unwrap());
    assert_eq!(
        capped.cause,
        outcome::Cause::Numerical(outcome::Trouble::Dual)
    );
    assert_eq!(capped.bound.map(|safe| safe.value()), Some(rejected));
    assert!(engine.multipliers().is_none());
    assert!(engine.correction().is_none());

    // The capped iterate's own bound is less, or none at all.
    let own = engine
        .proofs
        .proof
        .leaving(
            engine.spec.problem.model(),
            engine.spec.problem.scaling(),
            &engine.state,
            &mut crate::counter::Counters::default(),
        )
        .unwrap();
    assert!(own.is_none_or(|own| own.compare(&rejected) == Some(std::cmp::Ordering::Less)));

    assert_eq!(
        engine.bound().unwrap().map(|safe| safe.value()),
        Some(rejected)
    );
    assert!(engine.multipliers().is_none());
    let deferred = engine.defer_bound(mark).unwrap().unwrap();
    assert_eq!(
        engine
            .evaluate_deferred(&deferred)
            .unwrap()
            .map(|safe| safe.value()),
        Some(rejected)
    );
}

// Holding the rejected optimum's bound is kept out of the counters: the retried solve's one
// counted bound pass is its chunk's own, and its reading of −80 is no steering side's.
#[test]
fn holding_the_rejected_optimums_bound_counts_no_pass() {
    let mut engine = steered();
    let pass = engine.spec.problem.model().pass().count();
    let _ = unsolved(engine.solve(request(2)).unwrap());
    assert!(engine.dual.held(engine.binding()).is_some());
    assert_eq!(engine.stats.counters.touched.bound, pass);
    assert_eq!(engine.stats.counters.unbounded_bounds, 0);
    assert_eq!(engine.stats.counters.safe_bound_overflows, 0);
}

// A held bound answers only for the solve that held it: the next fresh solve starts with none.
#[test]
fn a_fresh_solve_holds_no_earlier_bound() {
    let mut engine = steered();
    let _ = unsolved(engine.solve(request(2)).unwrap());
    assert!(engine.dual.held(engine.binding()).is_some());

    engine.dual.begin(solve::Pivots::new(1), None);
    assert!(engine.dual.held(engine.binding()).is_none());
}

fn engine() -> engine::Engine {
    let instance = generator::Job {
        items: 50,
        sources: 100,
        stocked_percent: 30,
    }
    .instance();

    engine::Engine::new(
        Arc::new(fixture::model(&instance)),
        settings::Settings::default(),
    )
}

fn chunk(pivots: u32, cutoff: Option<i64>) -> solve::Request {
    solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(pivots),
        },
        cutoff,
        bound: solve::Bound::Each,
    }
}

// How a solve ended: the optimum's vertex and objective bit for bit, or the bound that cut it
// off.
#[derive(Debug, PartialEq)]
enum Ended {
    Optimal(Vec<u64>),
    Cutoff(bound::Safe),
}

// Chunks of `pivots` to the end, the n-th from zero asking for `cutoff(n)`: how it ended, its
// counters, and how many chunks ended unsolved.
fn ended(
    engine: &mut engine::Engine,
    pivots: u32,
    cutoff: impl Fn(u64) -> Option<i64>,
) -> (Ended, counter::Counters, u64) {
    let mut unsolved = 0;

    loop {
        match engine.solve(chunk(pivots, cutoff(unsolved))).unwrap() {
            outcome::Outcome::Optimal(view) => {
                let bits = view
                    .values()
                    .map(|(_, value)| value.to_bits())
                    .chain([view.objective().to_bits()])
                    .collect();
                return (Ended::Optimal(bits), engine.counters(), unsolved);
            }
            outcome::Outcome::Cutoff(bound) => {
                return (Ended::Cutoff(bound), engine.counters(), unsolved);
            }
            outcome::Outcome::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Budget,
                ..
            }) => {
                assert_eq!(engine.continuation(), run::Continuation::Continuing);
                unsolved += 1;
            }
            other => panic!("{other:?}"),
        }
    }
}

// The counters with what `unsolved` chunks add taken out: a solve and an exact-bound pass each.
fn unchunked(counters: counter::Counters, unsolved: u64, pass: u64) -> counter::Counters {
    counter::Counters {
        solves: counters.solves - unsolved,
        touched: counter::Touched {
            recomputed: counters.touched.recomputed - unsolved * pass,
            bound: counters.touched.bound - unsolved * pass,
            ..counters.touched
        },
        ..counters
    }
}

// The optimum's objective under the price.
fn optimum() -> f64 {
    match engine().solve(chunk(u32::MAX, None)).unwrap() {
        outcome::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

// A solve cut into chunks takes the pivots one solve takes and reaches the same vertex. Its
// counters differ only in the solves and in the exact bound's pass each unsolved chunk ends
// with, which is counted.
#[test]
fn a_solve_cut_into_chunks_pivots_as_one_solve() {
    let (single, once, _) = ended(&mut engine(), u32::MAX, |_| None);
    let pass = engine().model().pass().count();

    for pivots in [1, 2, 3, 7, 16, 64] {
        let (cut, counters, unsolved) = ended(&mut engine(), pivots, |_| None);

        assert!(unsolved > 0, "{pivots}");
        assert_eq!(cut, single, "{pivots}");
        assert_eq!(unchunked(counters, unsolved, pass), once, "{pivots}");
    }
}

// A cutoff below the optimum ends a chunked solve where it ends the single call, on the same
// bound; one above it lets the chunked solve reach the single call's optimum.
#[test]
fn a_chunked_solve_with_a_cutoff_ends_as_one_solve() {
    let optimum = optimum();
    let pass = engine().model().pass().count();

    for (cutoff, prunes) in [
        ((optimum * 0.9).floor() as i64, true),
        (optimum.ceil() as i64 + 1, false),
    ] {
        let (single, once, _) = ended(&mut engine(), u32::MAX, |_| Some(cutoff));

        assert_eq!(matches!(single, Ended::Cutoff(_)), prunes, "{cutoff}");

        for pivots in [1, 7, 16] {
            let (cut, counters, unsolved) = ended(&mut engine(), pivots, |_| Some(cutoff));

            assert_eq!(cut, single, "{cutoff} {pivots}");
            assert_eq!(
                unchunked(counters, unsolved, pass),
                once,
                "{cutoff} {pivots}"
            );
        }
    }
}

// A cutoff first asked for by a later chunk still ends the solve, on a bound past it and before
// the single call's optimum.
#[test]
fn a_cutoff_tightened_between_chunks_ends_the_solve() {
    let optimum = optimum();
    let cutoff = (optimum * 0.9).floor() as i64;
    let (_, whole, _) = ended(&mut engine(), u32::MAX, |_| None);
    let (_, early, _) = ended(&mut engine(), u32::MAX, |_| Some(cutoff));

    assert!(early.pivots > 8, "{}", early.pivots);
    let (cut, counters, _) = ended(&mut engine(), 4, |chunk| (chunk >= 2).then_some(cutoff));

    let Ended::Cutoff(bound) = cut else {
        panic!("{cut:?}");
    };
    assert!(bound.exceeds(cutoff));
    assert!(counters.pivots < whole.pivots);
}

fn stopped() -> engine::Engine {
    let mut engine = engine();

    assert!(matches!(
        engine.solve(chunk(4, None)).unwrap(),
        outcome::Outcome::Unsolved(_)
    ));
    assert_eq!(engine.continuation(), run::Continuation::Continuing);
    engine
}

// Whatever changes a box, a row, the objective or the basis ends the continuation; what changes
// nothing keeps it.
#[test]
fn the_continuation_ends_with_any_change() {
    let mut engine = stopped();
    let mark = engine.mark();
    engine.undo(mark).unwrap();
    engine.activate(objective::Id::new(0)).unwrap();
    let _ = engine.basis(basis::Weights::Keep);
    let _ = engine.hold();
    assert_eq!(engine.continuation(), run::Continuation::Continuing);

    let column = column::Id::new(0);
    let changes: [fn(&mut engine::Engine, column::Id); 6] = [
        |engine, column| {
            let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
        },
        |engine, column| {
            let mark = engine.mark();
            let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
            let _ = engine.solve(chunk(4, None)).unwrap();
            engine.undo(mark).unwrap();
        },
        |engine, _| {
            engine.activate(objective::Id::new(1)).unwrap();
        },
        |engine, _| {
            let snapshot = engine.basis(basis::Weights::Keep);
            engine.load(&snapshot).unwrap();
        },
        |engine, _| {
            let hold = engine.hold();
            engine.resume(&hold).unwrap();
        },
        |engine, column| {
            engine
                .append_row(fixture::terms([(column, 1)]), crate::row::Range::AtMost(1))
                .unwrap();
        },
    ];
    for change in changes {
        let mut engine = stopped();

        change(&mut engine, column);

        assert_eq!(engine.continuation(), run::Continuation::Fresh);
    }
}

// A solve stopped under one objective and finished under another reaches that objective's
// optimum, as a fresh engine does.
#[test]
fn a_solve_stopped_under_one_objective_finishes_under_the_next() {
    let mut switched = stopped();
    let mut fresh = engine();

    switched.activate(objective::Id::new(1)).unwrap();
    fresh.activate(objective::Id::new(1)).unwrap();

    let objective = |engine: &mut engine::Engine| match engine.solve(chunk(u32::MAX, None)) {
        Ok(outcome::Outcome::Optimal(view)) => view.objective(),
        other => panic!("{other:?}"),
    };
    let (ours, theirs) = (objective(&mut switched), objective(&mut fresh));
    assert!(
        (ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
        "{ours} against {theirs}"
    );
}

#[test]
fn an_optimum_leaves_nothing_to_continue() {
    let mut engine = stopped();

    assert!(matches!(
        engine.solve(chunk(u32::MAX, None)).unwrap(),
        outcome::Outcome::Optimal(_)
    ));

    assert_eq!(engine.continuation(), run::Continuation::Fresh);
}

fn full_request() -> solve::Request {
    solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(10_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    }
}

#[test]
fn pre_cancelled_solve_leaves_basis_intact_and_recovers_exact_optimum() {
    let instance = generator::committed()
        .into_iter()
        .find(|inst| inst.rows.len() >= 20)
        .unwrap();
    let model = Arc::new(fixture::model(&instance));

    let mut reference = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let expected_value = match reference.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal reference, got {other:?}"),
    };

    // 1. Pre-cancelled on a fresh unfactored engine.
    let mut engine = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let initial_basis = engine.basis(basis::Weights::Drop);
    let flag = AtomicBool::new(true);
    let outcome = engine
        .solve_with_cancel(full_request(), Some(&flag))
        .unwrap();
    assert!(matches!(
        outcome,
        outcome::Outcome::Unsolved(outcome::Unsolved {
            cause: outcome::Cause::Cancelled,
            bound: None,
        })
    ));
    assert_eq!(engine.dual().optimum(), dual::Optimum::Lost);
    assert_eq!(engine.continuation(), run::Continuation::Fresh);
    assert_eq!(engine.basis(basis::Weights::Drop), initial_basis);
    assert!(engine.tableau().is_none());
    assert!(engine.iterate().is_none());
    assert_eq!(engine.bound().unwrap(), None);

    flag.store(false, Ordering::Relaxed);
    let recovered = match engine.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal after clearing cancel, got {other:?}"),
    };
    assert_eq!(recovered, expected_value);

    // 2. Pre-cancelled after a budget stop resets continuation and optimum cleanly.
    let budget_req = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(5),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let mut chunked = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let stopped = chunked.solve(budget_req).unwrap();
    assert!(matches!(
        stopped,
        outcome::Outcome::Unsolved(outcome::Unsolved {
            cause: outcome::Cause::Budget,
            ..
        })
    ));
    let stopped_basis = chunked.basis(basis::Weights::Drop);
    flag.store(true, Ordering::Relaxed);
    let cancelled = chunked
        .solve_with_cancel(full_request(), Some(&flag))
        .unwrap();
    assert!(matches!(
        cancelled,
        outcome::Outcome::Unsolved(outcome::Unsolved {
            cause: outcome::Cause::Cancelled,
            bound: None,
        })
    ));
    assert_eq!(chunked.dual().optimum(), dual::Optimum::Lost);
    assert_eq!(chunked.continuation(), run::Continuation::Fresh);
    assert_eq!(chunked.basis(basis::Weights::Drop), stopped_basis);

    flag.store(false, Ordering::Relaxed);
    let recovered_chunked = match chunked.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal after chunked cancel, got {other:?}"),
    };
    assert_eq!(recovered_chunked, expected_value);
}

#[test]
fn mid_factorisation_cancellation_invalidates_lu_and_recovers_on_next_solve() {
    let instance = generator::committed()
        .into_iter()
        .find(|inst| inst.rows.len() >= 20)
        .unwrap();
    let model = Arc::new(fixture::model(&instance));

    let mut reference = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let expected_value = match reference.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal reference, got {other:?}"),
    };

    let mut engine = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let partial = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(8),
        },
        cutoff: None,
        bound: solve::Bound::Asked,
    };
    let _ = engine.solve(partial).unwrap();
    assert_eq!(engine.dual().inverse().status(), inverse::Status::Factored);

    // Simulate cancellation occurring inside refactorisation after pivots already moved the
    // basis away from slack, followed by `solve_with_cancel`'s state-reset contract.
    let flag = AtomicBool::new(true);
    let scaling = engine.spec.problem.scaling().clone();
    let factorised = engine
        .dual
        .basis_mut()
        .inverse_mut()
        .refactor(&mut engine.state, &scaling, Some(&flag))
        .unwrap();
    assert_eq!(factorised, factor::Factorised::Cancelled);
    assert_eq!(
        engine.dual().inverse().status(),
        inverse::Status::Unfactored
    );
    engine.history.continuation = run::Continuation::Fresh;
    engine.dual.conclude(dual::Optimum::Lost);

    // Also verify `Dual::start` directly honours cancellation during initial factorization.
    let started = engine
        .dual
        .start(
            &mut engine.state,
            &scaling,
            &mut engine.stats.counters,
            Some(&flag),
        )
        .unwrap();
    assert_eq!(started, dual::StartOutcome::Cancelled);
    assert_eq!(
        engine.dual().inverse().status(),
        inverse::Status::Unfactored
    );

    // Subsequent solve must detect Status::Unfactored, refactorize from state.basic(), and
    // converge to the exact optimum.
    let recovered = match engine.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal after LU invalidation, got {other:?}"),
    };
    assert_eq!(engine.dual().inverse().status(), inverse::Status::Factored);
    assert_eq!(recovered, expected_value);
}

#[test]
fn mid_solve_cancellation_in_dual_iterate_and_crashed_zero_pivot_cancel_recover() {
    let (model, expected_value) = generator::committed()
        .into_iter()
        .find_map(|inst| {
            let model = Arc::new(fixture::model(&inst));
            let mut reference =
                engine::Engine::new(Arc::clone(&model), settings::Settings::default());
            let val = match reference.solve(full_request()).unwrap() {
                outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
                _ => return None,
            };
            (reference.counters().pivots >= 80).then_some((model, val))
        })
        .expect("catalogue contains an instance requiring >= 80 dual pivots");

    // 1. Mid-solve cancellation inside `Dual::iterate` via `Engine::solve_with_cancel`.
    let mut engine = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let flag = AtomicBool::new(false);
    // Step 0 passes; step 64 polls and trips `flag` mid-solve after real dual pivots ran.
    engine.dual_mut().trip_cancel_after_polls(1);
    let outcome = engine
        .solve_with_cancel(full_request(), Some(&flag))
        .unwrap();
    assert!(matches!(
        outcome,
        outcome::Outcome::Unsolved(outcome::Unsolved {
            cause: outcome::Cause::Cancelled,
            bound: None,
        })
    ));
    assert!(flag.load(Ordering::Relaxed));
    assert!(engine.counters().pivots >= 64);
    assert_eq!(engine.dual().optimum(), dual::Optimum::Lost);
    assert_eq!(engine.continuation(), run::Continuation::Fresh);

    flag.store(false, Ordering::Relaxed);
    let recovered = match engine.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected optimal after mid-solve cancel, got {other:?}"),
    };
    assert_eq!(recovered, expected_value);

    // 2. Cancelling a `StartBasis::Crashed` engine at 0 pivots preserves the one-time
    // pre-pivot fallback to slack for the next uncancelled `solve()`.
    let crashed_settings = settings::Settings {
        dual: settings::DualRules {
            crash: settings::Crash::Triangular,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };
    let mut crashed = engine::Engine::new(Arc::clone(&model), crashed_settings);
    crashed.dual_mut().mark_crashed();
    flag.store(true, Ordering::Relaxed);
    let pre = crashed
        .solve_with_cancel(full_request(), Some(&flag))
        .unwrap();
    assert!(matches!(
        pre,
        outcome::Outcome::Unsolved(outcome::Unsolved {
            cause: outcome::Cause::Cancelled,
            bound: None,
        })
    ));
    assert_eq!(
        crashed.dual().start_basis(),
        dual::session::StartBasis::Crashed
    );

    // Clear cancel and inject a singular refactorisation fault on the crashed start: the
    // preserved `StartBasis::Crashed` triggers the one-time fallback to slack and converges.
    flag.store(false, Ordering::Relaxed);
    crashed
        .dual_mut()
        .basis_mut()
        .inverse_mut()
        .fault_mut()
        .singular = fault::Singular { after: 0, count: 1 };
    let recovered_crashed = match crashed.solve(full_request()).unwrap() {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("expected slack fallback optimal, got {other:?}"),
    };
    assert_eq!(recovered_crashed, expected_value);
}
