//! Unit tests for retained snapshots, deferred bounds, and basis preservation.

use std::sync::Arc;

use milp_core::index::Key as _;

use crate::model::{
    column, row, {fixture, generator},
};
use crate::policy;
use crate::session::{self, snapshot};
use crate::state::nonbasic;
use crate::{bound, counter, slot, solve};

const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(100_000));

fn optimum(engine: &mut session::Session) -> f64 {
    let request = solve::Request {
        budget: BUDGET,
        cutoff: None,
        bound: solve::Bound::Each,
    };
    match engine.solve(request).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        other => panic!("{other:?}"),
    }
}

// Every row of the scaled matrix against the partition: a row holds exactly its nonbasic entries
// with their scaled values, and the whole equals one refilled afresh from the partition, what
// each slot holds included. PRICE reads a row's entries and adds them in the order of ρ_r's rows,
// so with these equal it gives the α_r that the full rows would.
fn kept_rows_agree(engine: &session::Session, step: &str) {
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
    let _ = fresh.refill(state.partition()).unwrap();
    assert!(&fresh == state.nonbasic(), "{step}: not the refilled rows");
}

fn bought(engine: &mut session::Session, columns: &[column::Id]) -> Vec<column::Id> {
    let request = solve::Request {
        budget: BUDGET,
        cutoff: None,
        bound: solve::Bound::Each,
    };
    match engine.solve(request).unwrap() {
        solve::Outcome::Optimal(view) => columns
            .iter()
            .copied()
            .filter(|&column| view.value(column).unwrap() > 0.5)
            .take(8)
            .collect(),
        other => panic!("{other:?}"),
    }
}

// The covering program's source rows hold about 90 entries each, so they are kept. Every way the
// basic set changes other than a pivot keeps the kept rows aligned (incrementally on resume,
// load, or repair, and rebuilt on append): a branch's solve and its undo, a resume, a loaded
// basis, an appended dense row (which rescales), a deactivated and reactivated row, a rebuilt
// engine, and a repaired factorisation. After each the kept rows still match the partition.
#[test]
fn the_kept_rows_follow_every_change_to_the_basic_set() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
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
    let branch = engine.basis(snapshot::Weights::Keep);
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

    let mut rebuilt = engine.rebuild(&[], snapshot::Weights::Drop).unwrap();
    kept_rows_agree(rebuilt.engine(), "rebuild");
    let _ = optimum(rebuilt.engine());
    kept_rows_agree(rebuilt.engine(), "rebuild, solve");
}

// A genuinely singular basis (two collinear basic columns) loaded on a fresh engine: LU
// factorisation detects singularity, displaces a column for its logical, and the solve goes
// on from the repaired basis with kept rows agreeing before and after solving.
#[test]
fn the_kept_rows_follow_a_repaired_factorisation() {
    let mut build = crate::model::builder::Builder::new();
    let c0 = build.column(fixture::bounds(0, 10)).unwrap();
    let c1 = build.column(fixture::bounds(0, 10)).unwrap();
    let c2 = build.column(fixture::bounds(0, 10)).unwrap();
    let extras: Vec<_> = (0..policy::PRICE_DENSE_ROW)
        .map(|_| build.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    let r0 = build
        .row(
            fixture::terms([(c0, 1), (c1, 2), (c2, 1)]),
            row::Range::Equal(4),
        )
        .unwrap();
    let r1 = build
        .row(fixture::terms([(c0, 1), (c1, 2)]), row::Range::Equal(3))
        .unwrap();
    let r2_terms: Vec<_> = [c0, c1, c2]
        .into_iter()
        .chain(extras.iter().copied())
        .map(|c| (c, 1))
        .collect();
    let r2 = build
        .row(fixture::terms(r2_terms), row::Range::AtMost(10))
        .unwrap();
    let obj_terms: Vec<_> = [(c0, 2), (c1, 3), (c2, 1)]
        .into_iter()
        .chain(extras.iter().copied().map(|c| (c, 1)))
        .collect();
    let (build, _) = build.objective(fixture::terms(obj_terms)).unwrap();
    let model = Arc::new(build.build());
    let mut solved = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let expected = optimum(&mut solved);
    // Basis `{c0, c1, s2}` is rank-2 because column `c1 = 2 * c0` on rows `(r0, r1)`, while
    // `r2` is dense enough to remain a kept row.
    let mut statuses = vec![
        snapshot::Status::Basic,
        snapshot::Status::Basic,
        snapshot::Status::Lower,
    ];
    statuses.extend(std::iter::repeat_n(snapshot::Status::Lower, extras.len()));
    statuses.extend([
        snapshot::Status::Lower,
        snapshot::Status::Lower,
        snapshot::Status::Basic,
    ]);
    let _ = (r0, r1, r2);
    let snapshot = snapshot::Snapshot::from_statuses(&model, &statuses).unwrap();
    let mut engine = session::Session::new(model, policy::SimplexPolicy::default());

    engine.load(&snapshot).unwrap();
    assert_eq!(engine.counters().rebuilds.numerical.repaired, 1);
    kept_rows_agree(&engine, "repair");
    let found = optimum(&mut engine);

    assert!((found - expected).abs() <= 1e-9 * (1.0 + expected.abs()));
    kept_rows_agree(&engine, "repair, solve");
}

fn engine() -> session::Session {
    let instance = generator::Job {
        items: 50,
        sources: 100,
        stocked_percent: 30,
    }
    .instance();

    session::Session::new(
        Arc::new(fixture::model(&instance)),
        policy::SimplexPolicy::default(),
    )
}

fn request(pivots: u32) -> solve::Request {
    solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(pivots)),
        cutoff: None,
        bound: solve::Bound::Asked,
    }
}

// Columns whose box is wider than a point at the anchor, with their bounds.
fn open(engine: &session::Session) -> Vec<(column::Id, i64, i64)> {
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
        solve::Outcome::Optimal(_)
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
                solve::Outcome::Optimal(view) => match reading {
                    Reading::Eager => Err(view.safe().unwrap()),
                    Reading::Deferred => Ok(Some(view.defer(anchor).unwrap())),
                },
                solve::Outcome::Unsolved(_) => match reading {
                    Reading::Eager => Err(engine.bound().unwrap()),
                    Reading::Deferred => Ok(engine.defer_bound(anchor).unwrap()),
                },
                solve::Outcome::Infeasible(_) | solve::Outcome::Cutoff(_) => Err(None),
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
        solve::Outcome::Optimal(_)
    ));
    let anchor = engine.mark();
    let (column, lower, _) = *open(&engine).first().unwrap();
    assert!(matches!(
        engine.tighten(column, bound::Side::Upper, lower).unwrap(),
        bound::Tightened::Applied
    ));
    let deferred = match engine.solve(request(u32::MAX)).unwrap() {
        solve::Outcome::Optimal(view) => view.defer(anchor).unwrap(),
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
        solve::Outcome::Optimal(_)
    ));
    let anchor = engine.mark();
    let before = engine.counters();

    assert!(engine.defer_bound(anchor).unwrap().is_none());
    assert_eq!(engine.counters().touched, before.touched);
}

// On a model with dense kept rows, `hold`, `resume`, and `load` avoid copying the full `Nonbasic`
// structure: pending copy debt stays strictly below `nonbasic().footprint()`, kept rows stay exact
// against a fresh refill, and the resumed optimum matches bit-for-bit.
#[test]
fn hold_resume_and_load_sync_kept_rows_incrementally_without_full_copy_debt() {
    let (model, columns) = super::faults::covering();
    let mut engine = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let root = optimum(&mut engine);
    kept_rows_agree(&engine, "root");
    let nb_fp = engine.state().nonbasic().footprint();
    assert!(nb_fp > 0);

    let hold = engine.hold();
    let hold_debt = engine.pending_copies();
    let full_state_hold_debt = engine
        .state()
        .footprint()
        .saturating_add(engine.shared_basis().footprint())
        .saturating_add(engine.dual().footprint());
    assert!(
        hold_debt.saturating_add(nb_fp) <= full_state_hold_debt,
        "hold_debt={hold_debt} nb_fp={nb_fp} full={full_state_hold_debt}"
    );
    let mark = engine.mark();
    for column in bought(&mut engine, &columns) {
        let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
    }
    let _ = optimum(&mut engine);
    let branch = engine.basis(snapshot::Weights::Keep);
    kept_rows_agree(&engine, "branch");

    engine.undo(mark).unwrap();
    let mut clk = milp_core::clock::DetClock::new(
        milp_core::clock::WorkerId::MAIN,
        milp_core::clock::FamilyWeights::default(),
    );
    engine.settle_copies(&mut clk);
    let upkeep_before_resume = engine.state().pending_upkeep();
    let resume_base = engine.resume_footprint();
    engine.resume(&hold).unwrap();
    let resume_debt = engine.pending_copies();
    let moved_on_resume = resume_debt.saturating_sub(resume_base);
    assert!(moved_on_resume > 0, "branch must move kept-row entries");
    assert_eq!(
        engine.state().pending_upkeep(),
        upkeep_before_resume,
        "resume must not leave refill upkeep pending for double-charging"
    );
    assert!(
        resume_debt < resume_base.saturating_add(nb_fp),
        "resume_debt={resume_debt} resume_fp={resume_base} nb_fp={nb_fp}"
    );
    // Settling + solving must charge `resume_debt` once and must not add `moved_on_resume` again
    // into `touched.linear.price` via `Nonbasic::upkeep`.
    let price_before_settle = engine.counters().touched.linear.price;
    let engine_before_settle = clk.family_count(milp_core::clock::CounterFamily::Engine);
    engine.settle_copies(&mut clk);
    let engine_after_settle = clk.family_count(milp_core::clock::CounterFamily::Engine);
    assert_eq!(
        engine_after_settle.saturating_sub(engine_before_settle),
        resume_debt
    );
    kept_rows_agree(&engine, "resume");
    let request = solve::Request {
        budget: BUDGET,
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let resumed_obj = match engine.solve_with_clock(request, None, &mut clk).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        other => panic!("{other:?}"),
    };
    assert_eq!(resumed_obj.to_bits(), root.to_bits());
    assert_eq!(engine.state().pending_upkeep(), 0);
    // The optimal resume does zero pivots; `touched.linear.price` must not absorb refill upkeep.
    assert_eq!(engine.counters().touched.linear.price, price_before_settle);

    engine.settle_copies(&mut clk);
    engine.load(&branch).unwrap();
    let load_debt = engine.pending_copies();
    let base_load_debt = engine
        .state()
        .partition()
        .footprint()
        .saturating_add(engine.state().primal().footprint())
        .saturating_add(engine.dual().footprint());
    assert!(
        load_debt < base_load_debt.saturating_add(nb_fp),
        "load_debt={load_debt} base={base_load_debt} nb_fp={nb_fp}"
    );
    kept_rows_agree(&engine, "load");

    // Repeated `load` of the same partition moves zero kept-row entries.
    engine.settle_copies(&mut clk);
    let same = engine.basis(snapshot::Weights::Keep);
    engine.load(&same).unwrap();
    let noop_load_debt = engine.pending_copies();
    assert_eq!(
        noop_load_debt, base_load_debt,
        "noop_load_debt={noop_load_debt} base={base_load_debt}"
    );
    assert!(noop_load_debt <= load_debt);
}
