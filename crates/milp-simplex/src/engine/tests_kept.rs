use std::sync::Arc;

use crate::dual::fault;
use crate::engine::{self, settings, tests_faults as faults};
use crate::index::Key as _;
use crate::model::{fixture, generator};
use crate::state::nonbasic;
use crate::{basis, bound, column, counter, outcome, row, slot, solve};

const BUDGET: solve::Budget = solve::Budget {
    pivots: solve::Pivots::new(100_000),
};

fn optimum(engine: &mut engine::Engine) -> f64 {
    let request = solve::Request {
        budget: BUDGET,
        cutoff: None,
        bound: solve::Bound::Each,
    };
    match engine.solve(request).unwrap() {
        outcome::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

// Every row of the scaled matrix against the partition: a kept row holds exactly its nonbasic
// entries with their scaled values, another none, and the whole equals one refilled afresh from
// the partition, what each slot holds included. PRICE reads a kept row's entries and adds them in
// the order of ρ_r's rows, so with these equal it gives α_r the full row would.
fn kept_rows_agree(engine: &engine::Engine, step: &str) {
    let (state, scaling) = (engine.state(), engine.scaling());
    let by_row = scaling.by_row();
    let mut kept = 0;
    for slot in 0..by_row.count() {
        let row = slot::Row::from_slot(slot);
        kept += usize::from(state.nonbasic().keeps(row));
        assert!(
            state
                .nonbasic()
                .agrees(row, by_row, state.partition())
                .unwrap(),
            "{step}: row {slot} left the partition"
        );
    }
    assert!(kept > 0, "{step}: no row is kept");
    let mut fresh = nonbasic::Nonbasic::new(by_row, scaling.structurals());
    fresh.refill(state.partition()).unwrap();
    assert!(&fresh == state.nonbasic(), "{step}: not the refilled rows");
}

fn bought(engine: &mut engine::Engine, columns: &[column::Id]) -> Vec<column::Id> {
    let request = solve::Request {
        budget: BUDGET,
        cutoff: None,
        bound: solve::Bound::Each,
    };
    match engine.solve(request).unwrap() {
        outcome::Outcome::Optimal(view) => columns
            .iter()
            .copied()
            .filter(|&column| view.value(column).unwrap() > 0.5)
            .take(8)
            .collect(),
        other => panic!("{other:?}"),
    }
}

// The covering program's source rows hold about 90 entries each, so they are kept. Every way the
// basic set changes other than a pivot replaces the kept rows wholesale: a branch's solve and its
// undo, a resume, a loaded basis, an appended dense row (which rescales), a deactivated and
// reactivated row, a rebuilt engine, and a repaired factorisation. After each the kept rows still
// match the partition.
#[test]
fn the_kept_rows_follow_every_change_to_the_basic_set() {
    let (model, columns) = faults::covering();
    let mut engine = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    kept_rows_agree(&engine, "new");
    let root = optimum(&mut engine);
    kept_rows_agree(&engine, "solve");

    let hold = engine.hold();
    let mark = engine.mark();
    for column in bought(&mut engine, &columns) {
        let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
    }
    kept_rows_agree(&engine, "tighten");
    let _ = optimum(&mut engine);
    kept_rows_agree(&engine, "branch");
    let branch = engine.basis(basis::Weights::Keep);
    engine.undo(mark).unwrap();
    kept_rows_agree(&engine, "undo");
    engine.resume(&hold).unwrap();
    kept_rows_agree(&engine, "resume");
    assert_eq!(optimum(&mut engine).to_bits(), root.to_bits());

    engine.load(&branch).unwrap();
    kept_rows_agree(&engine, "load");
    let _ = optimum(&mut engine);
    kept_rows_agree(&engine, "load, solve");

    let dense = columns.iter().take(40).map(|&column| (column, 3));
    let _ = engine
        .append_row(fixture::terms(dense), row::Range::AtMost(50))
        .unwrap();
    kept_rows_agree(&engine, "append");
    let appended = optimum(&mut engine);
    kept_rows_agree(&engine, "append, solve");

    let source = row::Id::new(model.rows() - 1);
    let _ = engine.deactivate(&[source]).unwrap();
    kept_rows_agree(&engine, "deactivate");
    let _ = optimum(&mut engine);
    kept_rows_agree(&engine, "deactivate, solve");
    let _ = engine.reactivate(&[source]).unwrap();
    kept_rows_agree(&engine, "reactivate");
    let reactivated = optimum(&mut engine);
    kept_rows_agree(&engine, "reactivate, solve");
    assert!((reactivated - appended).abs() <= 1e-9 * (1.0 + appended.abs()));

    let mut rebuilt = engine.rebuild(&[], basis::Weights::Drop).unwrap();
    kept_rows_agree(rebuilt.engine(), "rebuild");
    let _ = optimum(rebuilt.engine());
    kept_rows_agree(rebuilt.engine(), "rebuild, solve");
}

// A loaded basis on a fresh engine, which has no clean factorisation to go back to, comes out
// singular: the factor displaces a column for its logical and the solve goes on from the
// repaired basis, with the kept rows refilled for it.
#[test]
fn the_kept_rows_follow_a_repaired_factorisation() {
    let (model, _) = faults::covering();
    let mut solved = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let expected = optimum(&mut solved);
    let snapshot = solved.basis(basis::Weights::Keep);
    let mut engine = engine::Engine::new(model, settings::Settings::default());
    engine.dual.basis_mut().inverse_mut().inject(fault::Fault {
        singular: fault::Singular { after: 0, count: 1 },
        ..fault::Fault::default()
    });

    engine.load(&snapshot).unwrap();
    assert_eq!(engine.counters().rebuilds.numerical.repaired, 1);
    kept_rows_agree(&engine, "repair");
    let found = optimum(&mut engine);

    assert!((found - expected).abs() <= 1e-9 * (1.0 + expected.abs()));
    kept_rows_agree(&engine, "repair, solve");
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

fn request(pivots: u32) -> solve::Request {
    solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(pivots),
        },
        cutoff: None,
        bound: solve::Bound::Asked,
    }
}

// Columns whose box is wider than a point at the anchor, with their bounds.
fn open(engine: &engine::Engine) -> Vec<(column::Id, i64, i64)> {
    (0..engine.model().columns())
        .map(column::Id::new)
        .filter_map(|column| {
            let bounds = engine.bounds(bound::Target::Column(column))?;
            (bounds.lower() < bounds.upper()).then_some((column, bounds.lower(), bounds.upper()))
        })
        .take(12)
        .collect()
}

// How a probe reads its bound: evaluated where it stops, or kept and evaluated once the engine
// is back at the anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reading {
    Eager,
    Deferred,
}

// Probes each open column's children from a solved root, as strong branching does: tighten,
// solve a little, read the bound, undo to the anchor and resume its hold. Returns each probe's
// bound, the counters where it stopped and the counters once its bound was read.
type Read = (Option<bound::Safe>, counter::Counters, counter::Counters);

fn probes(reading: Reading, pivots: u32) -> Vec<Read> {
    let mut engine = engine();
    assert!(matches!(
        engine.solve(request(u32::MAX)).unwrap(),
        outcome::Outcome::Optimal(_)
    ));
    let anchor = engine.mark();
    let hold = engine.hold();
    let mut read = Vec::new();

    for (column, lower, upper) in open(&engine) {
        for (side, value) in [(bound::Side::Upper, lower), (bound::Side::Lower, upper)] {
            assert!(matches!(
                engine.tighten(column, side, value).unwrap(),
                bound::Tightened::Applied
            ));
            let deferred = match engine.solve(request(pivots)).unwrap() {
                outcome::Outcome::Optimal(view) => match reading {
                    Reading::Eager => Err(view.safe().unwrap()),
                    Reading::Deferred => Ok(Some(view.defer(anchor).unwrap())),
                },
                outcome::Outcome::Unsolved(_) => match reading {
                    Reading::Eager => Err(engine.bound().unwrap()),
                    Reading::Deferred => Ok(engine.defer_bound(anchor).unwrap()),
                },
                outcome::Outcome::Infeasible(_) | outcome::Outcome::Cutoff(_) => Err(None),
            };
            let counters = engine.counters();
            engine.undo(anchor).unwrap();
            engine.resume(&hold).unwrap();
            let bound = match deferred {
                Err(bound) => bound,
                Ok(deferred) => {
                    deferred.and_then(|deferred| engine.evaluate_deferred(&deferred).unwrap())
                }
            };
            assert_eq!(engine.counters().touched, counters.touched);
            read.push((bound, counters, engine.counters()));
        }
    }
    read
}

// Solved and unfinished probes alike: the bound kept and evaluated at the anchor is the one read
// where the probe stopped, every probe counts the same work, its bound's pass included, and
// once its bound is read every counter, the bound's overflows among them, is where it was.
#[test]
fn a_deferred_bound_is_the_eager_one_and_charges_the_same() {
    for pivots in [2, 5, u32::MAX] {
        let eager = probes(Reading::Eager, pivots);
        let deferred = probes(Reading::Deferred, pivots);

        assert_eq!(eager.len(), deferred.len());
        assert!(eager.iter().any(|(bound, ..)| bound.is_some()), "{pivots}");
        for ((eager, stopped, read), (deferred, kept, evaluated)) in eager.iter().zip(&deferred) {
            assert_eq!(eager, deferred, "{pivots}");
            assert_eq!(stopped.touched, kept.touched, "{pivots}");
            assert_eq!(stopped.pivots, kept.pivots, "{pivots}");
            assert_eq!(read, evaluated, "{pivots}");
        }
    }
}

// A capture is evaluated only where it was made to be: at its anchor, with the same rows.
#[test]
fn a_deferred_bound_off_its_anchor_or_rows_is_refused() {
    let mut engine = engine();
    assert!(matches!(
        engine.solve(request(u32::MAX)).unwrap(),
        outcome::Outcome::Optimal(_)
    ));
    let anchor = engine.mark();
    let (column, lower, _) = *open(&engine).first().unwrap();
    assert!(matches!(
        engine.tighten(column, bound::Side::Upper, lower).unwrap(),
        bound::Tightened::Applied
    ));
    let deferred = match engine.solve(request(u32::MAX)).unwrap() {
        outcome::Outcome::Optimal(view) => view.defer(anchor).unwrap(),
        other => panic!("{other:?}"),
    };

    assert!(engine.evaluate_deferred(&deferred).is_err());
    engine.undo(anchor).unwrap();
    assert!(engine.evaluate_deferred(&deferred).unwrap().is_some());
    let terms = fixture::terms([(column, 1)]);
    engine
        .append_row(terms, row::Range::AtLeast(lower))
        .unwrap();
    assert!(engine.evaluate_deferred(&deferred).is_err());
}

// Nothing to keep after an optimum: the guard is `bound`'s, and nothing is counted.
#[test]
fn a_bound_is_deferred_only_where_a_solve_stopped_short() {
    let mut engine = engine();
    assert!(matches!(
        engine.solve(request(u32::MAX)).unwrap(),
        outcome::Outcome::Optimal(_)
    ));
    let anchor = engine.mark();
    let before = engine.counters();

    assert!(engine.defer_bound(anchor).unwrap().is_none());
    assert_eq!(engine.counters().touched, before.touched);
}
