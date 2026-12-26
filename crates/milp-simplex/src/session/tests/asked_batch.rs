//! Unit tests for deferred bound asking, batched row addition, snapshots, and crossover stats.

use std::sync::Arc;

use milp_core::index::Key as _;

use crate::dual::devex_account as account;
use crate::dual::pricing;
use crate::model::{
    builder, column, objective, row, term, {fixture, generator},
};
use crate::policy;
use crate::session::{self, rowset, snapshot};
use crate::{bound, solve};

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

fn chunk(bound: solve::Bound) -> solve::Request {
    solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(7)),
        cutoff: None,
        bound,
    }
}

// A short chunk under `Asked` that stops short and hands out no multipliers, leaving a bound to
// ask, which the engine confirms; the bound is returned.
fn stop(engine: &mut session::Session) -> bound::Safe {
    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(3)),
        ..chunk(solve::Bound::Asked)
    };
    match engine.solve(request).unwrap() {
        solve::Outcome::Unsolved(solve::Unsolved { bound: None, .. }) => {}
        other => panic!("{other:?}"),
    }
    assert!(engine.multipliers().is_none());
    let bound = engine.bound().unwrap().unwrap();
    engine.confirm(bound.binding()).unwrap();
    bound
}

// A solve that a cutoff below every bound ends at its first check.
fn cut_off(bound: solve::Bound) -> solve::Request {
    solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(u32::MAX)),
        cutoff: Some(i64::MIN / 2),
        bound,
    }
}

// A column whose box is wider than a point, with its lower bound.
fn open(engine: &session::Session) -> (column::Id, i64) {
    (0..)
        .map(column::Id::new)
        .find_map(|column| {
            let bounds = engine.bounds(bound::Target::Column(column))?;
            (bounds.lower() < bounds.upper()).then_some((column, bounds.lower()))
        })
        .unwrap()
}

// A chunked solve that leaves each bound to the asking reports none, hands out no multipliers
// until asked, and when asked gives what the eager solve reported, with the same multipliers.
// It pivots the same way, and asking every time counts what the eager solve counts.
#[test]
fn a_bound_left_to_asking_is_the_one_each_chunk_reports() {
    let (mut eager, mut asked, mut unasked) = (engine(), engine(), engine());
    let mut chunks = 0;

    loop {
        let reported = match eager.solve(chunk(solve::Bound::Each)).unwrap() {
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                bound,
            }) => bound,
            solve::Outcome::Optimal(view) => {
                let objective = view.objective().unwrap();
                for engine in [&mut asked, &mut unasked] {
                    match engine.solve(chunk(solve::Bound::Asked)).unwrap() {
                        solve::Outcome::Optimal(view) => {
                            assert_eq!(view.objective().unwrap().to_bits(), objective.to_bits());
                        }
                        other => panic!("{other:?}"),
                    }
                    assert_eq!(engine.bound().unwrap(), None);
                }
                break;
            }
            other => panic!("{other:?}"),
        };
        chunks += 1;

        for engine in [&mut asked, &mut unasked] {
            match engine.solve(chunk(solve::Bound::Asked)).unwrap() {
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    bound: None,
                }) => {}
                other => panic!("{other:?}"),
            }
            assert!(engine.multipliers().is_none());
        }
        assert!(reported.is_some());
        assert_eq!(asked.bound().unwrap(), reported);
        assert_eq!(
            asked
                .multipliers()
                .map(|(_, multipliers)| multipliers.to_vec()),
            eager
                .multipliers()
                .map(|(_, multipliers)| multipliers.to_vec())
        );
    }

    assert!(chunks > 2);
    assert_eq!(asked.counters(), eager.counters());
    let (once, never) = (eager.counters(), unasked.counters());
    assert_eq!(
        once.touched.passes.recomputed - never.touched.passes.recomputed,
        chunks * eager.model().pass().count()
    );
    assert_eq!(once.pivots, never.pivots);
}

// The bound is asked of the iterate a solve stopped at: a change since leaves none to ask.
#[test]
fn a_change_after_the_solve_leaves_no_bound_to_ask() {
    let mut engine = engine();
    assert!(matches!(
        engine.solve(chunk(solve::Bound::Asked)).unwrap(),
        solve::Outcome::Unsolved(_)
    ));
    let mark = engine.mark();
    assert!(engine.bound().unwrap().is_some());

    let (column, lower) = (0..)
        .map(column::Id::new)
        .find_map(|column| {
            let bounds = engine.bounds(bound::Target::Column(column))?;
            (bounds.lower() < bounds.upper()).then_some((column, bounds.lower()))
        })
        .unwrap();
    assert_eq!(
        engine.tighten(column, bound::Side::Upper, lower).unwrap(),
        bound::Tightened::Applied
    );
    assert_eq!(engine.bound().unwrap(), None);
    engine.undo(mark).unwrap();
    assert_eq!(engine.bound().unwrap(), None);
}

// Every entry point that changes the boxes, rows, objective or basis leaves no bound to ask; one
// that changes nothing keeps it, and it is still the bound of the same iterate.
#[test]
fn every_change_that_applies_leaves_no_bound_to_ask() {
    let changes: [fn(&mut session::Session); 10] = [
        |engine| {
            let (column, lower) = open(engine);
            let _ = engine.tighten(column, bound::Side::Upper, lower).unwrap();
        },
        |engine| {
            let (column, lower) = open(engine);
            let mark = engine.mark();
            let _ = engine.tighten(column, bound::Side::Upper, lower).unwrap();
            engine.undo(mark).unwrap();
        },
        |engine| {
            let mark = engine.mark();
            engine.undo(mark).unwrap();
        },
        |engine| engine.activate(objective::Id::new(1)).unwrap(),
        |engine| {
            let snapshot = engine.basis(snapshot::Weights::Keep);
            engine.load(&snapshot).unwrap();
        },
        |engine| {
            let (column, _) = open(engine);
            engine
                .append_row(fixture::terms([(column, 1)]), row::Range::AtMost(1))
                .unwrap();
        },
        |engine| {
            let _ = engine.deactivate(&[row::Id::new(0)]).unwrap();
        },
        |engine| {
            let _ = engine.deactivate(&[row::Id::new(0)]).unwrap();
            let _ = stop(engine);
            let _ = engine.reactivate(&[row::Id::new(0)]).unwrap();
        },
        |engine| {
            let (column, lower) = open(engine);
            let upper = engine
                .bounds(bound::Target::Column(column))
                .unwrap()
                .upper();
            let _ = engine.tighten(column, bound::Side::Upper, lower).unwrap();
            let _ = stop(engine);
            assert_eq!(
                engine
                    .relax(bound::Target::Column(column), bound::Side::Upper, upper)
                    .unwrap(),
                bound::Relaxed::Applied
            );
        },
        |engine| {
            assert!(matches!(
                engine.solve(cut_off(solve::Bound::Asked)).unwrap(),
                solve::Outcome::Cutoff(_)
            ));
        },
    ];
    for (index, change) in changes.into_iter().enumerate() {
        let mut engine = engine();
        let _ = stop(&mut engine);

        change(&mut engine);

        assert_eq!(engine.bound().unwrap(), None, "change {index}");
    }

    let unchanged: [fn(&mut session::Session); 4] = [
        |engine| engine.activate(objective::Id::new(0)).unwrap(),
        |engine| {
            let (column, _) = open(engine);
            let upper = engine
                .bounds(bound::Target::Column(column))
                .unwrap()
                .upper();
            assert_eq!(
                engine.tighten(column, bound::Side::Upper, upper).unwrap(),
                bound::Tightened::Unchanged
            );
        },
        |engine| {
            let (column, lower) = open(engine);
            assert_eq!(
                engine
                    .relax(bound::Target::Column(column), bound::Side::Lower, lower)
                    .unwrap(),
                bound::Relaxed::Unchanged
            );
        },
        |engine| {
            let _ = engine.basis(snapshot::Weights::Keep);
            let _ = engine.hold();
        },
    ];
    for (index, change) in unchanged.into_iter().enumerate() {
        let mut engine = engine();
        let before = stop(&mut engine);

        change(&mut engine);

        assert_eq!(engine.bound().unwrap(), Some(before), "no-op {index}");
        engine.confirm(before.binding()).unwrap();
    }
}

// A cutoff-checked solve that stops at its budget under `Asked` leaves the bound to the asking;
// when asked, it is what the eager twin reported, with the same multipliers. A chunk under
// `Asked` after a cutoff check hands out none of that check's multipliers.
#[test]
fn a_cutoff_checked_chunk_leaves_its_bound_to_the_asking() {
    let (mut eager, mut asked) = (engine(), engine());
    let request = |bound| solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(14)),
        cutoff: Some(i64::MAX / 2),
        bound,
    };

    let reported = match eager.solve(request(solve::Bound::Each)).unwrap() {
        solve::Outcome::Unsolved(unsolved) => unsolved.bound,
        other => panic!("{other:?}"),
    };
    match asked.solve(request(solve::Bound::Asked)).unwrap() {
        solve::Outcome::Unsolved(solve::Unsolved { bound: None, .. }) => {}
        other => panic!("{other:?}"),
    }
    assert!(asked.multipliers().is_none());
    assert!(reported.is_some());
    assert_eq!(asked.bound().unwrap(), reported);
    assert_eq!(
        asked.multipliers().map(|(_, found)| found.to_vec()),
        eager.multipliers().map(|(_, found)| found.to_vec())
    );

    let mut checked = engine();
    assert!(matches!(
        checked.solve(cut_off(solve::Bound::Each)).unwrap(),
        solve::Outcome::Cutoff(_)
    ));
    assert!(checked.multipliers().is_some());
    let _ = stop(&mut checked);
}

// A resume restores the ending held with the iterate: a hold taken where a solve stopped short
// gives that iterate's bound back after a later solve reached its optimum, and a hold taken
// after a change gives none.
#[test]
fn a_resume_restores_the_held_ending() {
    let mut engine = engine();
    let held = stop(&mut engine);
    let hold = engine.hold();

    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(u32::MAX)),
        ..chunk(solve::Bound::Asked)
    };
    assert!(matches!(
        engine.solve(request).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(engine.bound().unwrap(), None);

    engine.resume(&hold).unwrap();
    assert_eq!(engine.bound().unwrap(), Some(held));
    engine.confirm(held.binding()).unwrap();

    engine.activate(objective::Id::new(1)).unwrap();
    let lost = engine.hold();
    let _ = stop(&mut engine);
    engine.resume(&lost).unwrap();
    assert_eq!(engine.bound().unwrap(), None);
}

fn solved(name: &str, settings: policy::SimplexPolicy) -> session::Session {
    let instance = generator::committed()
        .into_iter()
        .find(|instance| instance.name == name)
        .unwrap();
    let mut engine = session::Session::new(Arc::new(fixture::model(&instance)), settings);
    assert!(matches!(
        engine.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    engine
}

fn objective(engine: &mut session::Session) -> f64 {
    match engine.solve(super::request(None)).unwrap() {
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
        other => panic!("{other:?}"),
    }
}

// The optimum's objective, or a certificate the engine proves again.
fn ending(engine: &mut session::Session) -> Option<f64> {
    match engine.solve(super::request(None)).unwrap() {
        solve::Outcome::Optimal(view) => Some(view.objective().unwrap()),
        solve::Outcome::Infeasible(farkas) => {
            assert_eq!(engine.verify(&farkas), Ok(true));
            None
        }
        other => panic!("{other:?}"),
    }
}

// Packing rows over three neighbouring columns each, which the covering optima break.
fn packing(engine: &session::Session, count: u32) -> Vec<(term::Terms, row::Range)> {
    let columns = engine.model().columns();
    (0..count)
        .map(|row| {
            let at = |offset: u32| column::Id::new((row * 2 + offset) % columns);
            (
                fixture::terms([(at(0), 1), (at(1), 1), (at(2), 1)]),
                row::Range::AtMost(1),
            )
        })
        .collect()
}

fn weights(engine: &session::Session) -> Vec<f64> {
    engine.dual().pricing().weights().values().to_vec()
}

fn owed(works: impl IntoIterator<Item = crate::basis::work::Work>) -> crate::basis::work::Debt {
    let mut debt = crate::basis::work::Debt::default();
    for work in works {
        debt.owe(work);
    }
    debt
}

// A batch of k rows on a factored basis is one refactorisation, charged by the rows it ends
// with, k exact weights and its entries, where k single appends are k refactorisations. Both keep every
// weight there was bit for bit, weigh the new positions alike up to the factor's rounding, end
// at the same scaling and nonbasic rows, and reach the same optimum; the batch moves the
// version once.
#[test]
fn a_batch_is_one_refactorisation_and_its_rows_exact_weights() {
    for devex in [
        policy::Devex::Off,
        policy::Devex::Always,
        policy::Devex::Rows,
    ] {
        let settings = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        for count in [1, 2, 7, 40] {
            let mut batch = solved("stress-15x25-p10-s1", settings);
            let mut single = solved("stress-15x25-p10-s1", settings);
            let rows = batch.model().rows();
            let (before, version) = (weights(&batch), batch.version());
            let cuts = batch.counters().rebuilds.routine.cut;

            let ids = batch
                .append_rows(
                    packing(&batch, count),
                    crate::session::rowset::Charge::Batch,
                )
                .unwrap();
            let singles: Vec<row::Id> = packing(&single, count)
                .into_iter()
                .map(|(terms, range)| single.append_row(terms, range).unwrap())
                .collect();

            assert_eq!(ids, singles);
            assert_eq!(batch.version(), version.following());
            assert_eq!(batch.counters().rebuilds.routine.cut, cuts + 1);
            assert_eq!(
                single.counters().rebuilds.routine.cut,
                cuts + u64::from(count)
            );
            assert_eq!(
                batch.dual().debt(),
                owed([
                    crate::basis::work::Work::refactor(rows + count),
                    crate::basis::work::Work::reweigh(count),
                    crate::basis::work::Work::entries(3 * u64::from(count)),
                ])
            );
            assert_eq!(
                single.dual().debt(),
                owed((1..=count).flat_map(|added| {
                    [
                        crate::basis::work::Work::refactor(rows + added),
                        crate::basis::work::Work::reweigh(1),
                    ]
                }))
            );
            assert!(batch.scaling() == single.scaling());
            assert!(batch.state().nonbasic() == single.state().nonbasic());
            let (ours, theirs) = (weights(&batch), weights(&single));
            assert_eq!(ours.get(..before.len()), Some(before.as_slice()));
            assert_eq!(theirs.get(..before.len()), Some(before.as_slice()));
            for (ours, theirs) in ours.iter().zip(&theirs).skip(before.len()) {
                assert!(
                    (ours - theirs).abs() <= 1e-12 * theirs.max(1.0),
                    "{devex:?}"
                );
            }
            assert_eq!(ending(&mut batch), ending(&mut single), "{devex:?} {count}");
        }
    }
}

// Every row is checked before the first change, each against the model with the batch's earlier
// rows in it; a refused batch names its first refused row and leaves the engine as it was.
#[test]
fn a_refused_batch_names_its_row_and_changes_nothing() {
    let mut engine = super::choose_three();
    assert_eq!(objective(&mut engine), 6.0);
    let (version, cuts) = (engine.version(), engine.counters().rebuilds.routine.cut);
    let [first, second] = [column::Id::new(0), column::Id::new(1)];

    let refused = engine.append_rows(
        [
            (
                fixture::terms([(first, 1), (second, 1)]),
                row::Range::AtMost(1),
            ),
            (fixture::terms([(first, 1)]), row::Range::AtLeast(0)),
            (
                fixture::terms([(column::Id::new(5), 1)]),
                row::Range::AtMost(0),
            ),
            (fixture::terms([(first, 1)]), row::Range::AtLeast(2)),
        ],
        crate::session::rowset::Charge::Batch,
    );

    assert_eq!(
        refused,
        Err(rowset::BatchError::Refused {
            at: 2,
            error: rowset::Error::UnknownColumn(column::Id::new(5)),
        })
    );
    assert_eq!(engine.model().rows(), 1);
    assert_eq!(engine.version(), version);
    assert_eq!(engine.counters().rebuilds.routine.cut, cuts);
    assert!(engine.iterate().is_some());
    assert_eq!(objective(&mut engine), 6.0);
}

// The batch's charge grows with its entries as well as its rows: dense rows owe more than
// sparse rows of the same count.
#[test]
fn a_batch_is_charged_by_its_entries() {
    let charged = |entries: u64| {
        let work = crate::basis::work::Work::entries(entries);
        let at = |count: u32| work.reaches(solve::Pivots::new(count));
        (1..=u32::MAX)
            .take_while(|&count| at(count))
            .last()
            .unwrap_or(0)
    };
    assert_eq!(
        crate::basis::work::Work::entries(0),
        crate::basis::work::Work::NONE
    );
    // 5,000 rows of two entries and 5,000 rows of 500: ⌈10,000 / 1,024⌉ and ⌈2,500,000 / 1,024⌉.
    assert_eq!(charged(5_000 * 2), 10);
    assert_eq!(charged(5_000 * 500), 2_442);
}

#[test]
fn an_empty_batch_changes_nothing() {
    let mut engine = super::choose_three();
    assert_eq!(objective(&mut engine), 6.0);
    let version = engine.version();

    assert_eq!(
        engine.append_rows([], crate::session::rowset::Charge::Batch),
        Ok(Vec::new())
    );

    assert_eq!(engine.version(), version);
    assert!(engine.tableau().is_some());
}

// On an engine never factored the batch waits for the first solve to factorise, as a single
// append does, and owes only its passes over its entries.
#[test]
fn a_batch_on_a_fresh_engine_waits_for_the_first_solve_to_factorise() {
    let mut engine = super::choose_three();
    let [first, second, third] = [0, 1, 2].map(column::Id::new);

    let ids = engine
        .append_rows(
            [
                (
                    fixture::terms([(first, 1), (second, 1)]),
                    row::Range::AtMost(1),
                ),
                (
                    fixture::terms([(second, 1), (third, 1)]),
                    row::Range::AtMost(1),
                ),
            ],
            crate::session::rowset::Charge::Batch,
        )
        .unwrap();

    assert_eq!(ids, vec![row::Id::new(1), row::Id::new(2)]);
    assert_eq!(engine.counters().rebuilds.routine.cut, 0);
    assert_eq!(
        engine.dual().debt(),
        owed([crate::basis::work::Work::entries(4)])
    );
    // x0 + x1 ≤ 1 and x1 + x2 ≤ 1 with three chosen: x1 = 0, x0 = x2 = 1 and one of x3, x4.
    assert_eq!(objective(&mut engine), 1.0 + 3.0 + 4.0);
}

// The iterate is there after an optimum and after a stop short of one, and gone after any
// change, as the asked bound is: at a stop, each row's activity is its terms' sum over the
// values, the nonbasics sit at their bounds, and a read takes nothing from the counters.
#[test]
fn the_iterate_is_read_at_a_stop_and_gone_after_a_change() {
    let instance = generator::committed()
        .into_iter()
        .find(|instance| instance.name == "stress-15x25-p10-s1")
        .unwrap();
    let mut engine = session::Session::new(
        Arc::new(fixture::model(&instance)),
        policy::SimplexPolicy::default(),
    );
    assert!(engine.iterate().is_none());
    let chunk = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(3)),
        cutoff: None,
        bound: solve::Bound::Asked,
    };
    assert!(matches!(
        engine.solve(chunk).unwrap(),
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        })
    ));
    let counters = engine.counters();
    let iterate = engine.iterate().unwrap();
    let model = engine.model();
    for slot in 0..model.rows() {
        let row = row::Id::new(slot);
        let sum: f64 = model
            .by_row()
            .line(slot)
            .into_iter()
            .flatten()
            .map(|(var, value)| {
                let column = column::Id::new(u32::try_from(var.slot()).unwrap());
                value as f64 * iterate.value(column).unwrap()
            })
            .sum();
        let activity = iterate.activity(row).unwrap();
        assert!((activity - sum).abs() <= 1e-9 * sum.abs().max(1.0), "{row}");
        assert!(iterate.row_status(row).is_some());
    }
    for (column, value) in iterate.values() {
        let bounds = engine.bounds(crate::bound::Target::Column(column)).unwrap();
        match iterate.status(column).unwrap() {
            snapshot::Status::Lower => assert_eq!(value, bounds.lower() as f64),
            snapshot::Status::Upper => assert_eq!(value, bounds.upper() as f64),
            snapshot::Status::Basic => {}
        }
    }
    assert_eq!(engine.counters(), counters);

    let _ = engine
        .tighten(column::Id::new(0), bound::Side::Upper, 0)
        .unwrap();
    assert!(engine.iterate().is_none());
    let solve::Outcome::Optimal(view) = engine.solve(super::request(None)).unwrap() else {
        panic!("not optimal");
    };
    let values: Vec<(column::Id, u64)> = view
        .values()
        .map(|(column, value)| (column, value.to_bits()))
        .collect();
    let iterate = engine.iterate().unwrap();
    assert_eq!(
        iterate
            .values()
            .map(|(column, value)| (column, value.to_bits()))
            .collect::<Vec<_>>(),
        values
    );
    let _ = engine
        .append_rows(packing(&engine, 2), crate::session::rowset::Charge::Batch)
        .unwrap();
    assert!(engine.iterate().is_none());
}

fn statuses(engine: &crate::session::Session) -> Vec<snapshot::Status> {
    engine
        .state()
        .partition()
        .statuses()
        .map(|(_, status)| snapshot::Status::from(status))
        .collect()
}

#[test]
fn statuses_alone_make_the_snapshot_a_capture_without_weights_makes() {
    let mut engine = super::choose_three();
    assert!(matches!(
        engine.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    let given = snapshot::Snapshot::from_statuses(engine.model(), &statuses(&engine)).unwrap();

    assert_eq!(given, engine.basis(snapshot::Weights::Drop));
}

#[test]
fn an_optimum_loaded_from_its_statuses_needs_no_pivot() {
    let mut solved = super::choose_three();
    assert!(matches!(
        solved.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let mut fresh = super::choose_three();
    let given = snapshot::Snapshot::from_statuses(fresh.model(), &statuses(&solved)).unwrap();

    fresh.load(&given).unwrap();
    let before = fresh.counters().pivots;

    assert!(matches!(
        fresh.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(fresh.counters().pivots, before);
}

#[test]
fn statuses_must_cover_every_variable_with_one_basic_per_row() {
    let engine = super::choose_three();
    let mut slack = statuses(&engine);

    assert_eq!(
        snapshot::Snapshot::from_statuses(engine.model(), slack.get(1..).unwrap()),
        Err(snapshot::Error::Statuses { given: 5, model: 6 })
    );
    *slack.first_mut().unwrap() = snapshot::Status::Basic;
    assert_eq!(
        snapshot::Snapshot::from_statuses(engine.model(), &slack),
        Err(snapshot::Error::Basics { basic: 2, rows: 1 })
    );
}

// The counters' factorisation and update entries are the diagnostics' own, drained with them,
// and a solve that pivots counts updates.

#[test]
fn the_counters_carry_the_factorisations_and_updates_the_diagnostics_measured() {
    let mut factored = 0;
    for instance in generator::committed().into_iter().take(12) {
        let mut engine = session::Session::new(
            Arc::new(fixture::model(&instance)),
            policy::SimplexPolicy::default(),
        );
        let solved = engine.solve(super::request(None)).unwrap();
        let optimal = matches!(solved, solve::Outcome::Optimal(_));
        let (touched, diagnostics) = (engine.counters().touched, engine.diagnostics());

        assert_eq!(
            touched.linear.factor, diagnostics.algebra.factor,
            "{}",
            instance.name
        );
        assert_eq!(
            touched.linear.update,
            diagnostics.algebra.chuzc
                + diagnostics.pricing.dse_update
                + diagnostics.algebra.primal_update
                + diagnostics.algebra.dual_update
                + diagnostics.pricing.refresh
                + diagnostics.devex.devex,
            "{}",
            instance.name
        );
        if optimal && engine.counters().pivots > 0 {
            assert!(touched.linear.update > 0, "{}", instance.name);
        }
        factored += touched.linear.factor;
    }

    assert!(factored > 0);
}

// Factor work the clock was charged for reaches the counters whichever engine did it.
#[test]
fn the_primal_counts_the_factor_work_it_clocked() {
    let mut pivoted = 0;
    for instance in generator::committed().into_iter().take(12) {
        let mut engine = session::Session::new(
            Arc::new(fixture::model(&instance)),
            policy::SimplexPolicy::default(),
        );
        engine.set_method(policy::Method::Primal).unwrap();
        let _ = engine.solve(super::request(None)).unwrap();
        let (touched, diagnostics) = (engine.counters().touched, engine.diagnostics());

        assert_eq!(touched.passes.replaced, diagnostics.algebra.replaced);
        if engine.counters().pivots > 0 {
            pivoted += 1;
            assert!(touched.linear.factor > 0, "{}", instance.name);
            assert!(touched.passes.replaced > 0, "{}", instance.name);
        }
    }
    assert!(pivoted > 0);
}

// The eliminations' and the replacements' entries are the diagnostics' own too, left out of the
// solves, and a solve that factorises a structural or updates its factor counts them.
#[test]
fn the_counters_carry_the_eliminations_and_replacements_the_diagnostics_measured() {
    let (mut eliminated, mut replaced) = (0, 0);
    for instance in generator::committed().into_iter().take(12) {
        let mut engine = session::Session::new(
            Arc::new(fixture::model(&instance)),
            policy::SimplexPolicy::default(),
        );
        let _ = engine.solve(super::request(None)).unwrap();
        let (touched, diagnostics) = (engine.counters().touched, engine.diagnostics());

        assert_eq!(
            touched.passes.eliminated, diagnostics.algebra.eliminated,
            "{}",
            instance.name
        );
        assert_eq!(
            touched.passes.replaced, diagnostics.algebra.replaced,
            "{}",
            instance.name
        );
        assert_eq!(
            touched.solves(),
            touched.linear.ftran + touched.linear.btran + touched.linear.price,
            "{}",
            instance.name
        );
        if engine.counters().pivots > 0 {
            assert!(touched.passes.replaced > 0, "{}", instance.name);
        }
        eliminated += touched.passes.eliminated;
        replaced += touched.passes.replaced;
    }

    assert!(eliminated > 0);
    assert!(replaced > 0);
}

#[test]
fn snapshot_and_restore_preserve_crossover_arms_and_statistics() {
    let instance = generator::committed()
        .into_iter()
        .find(|inst| inst.rows.len() >= 50)
        .unwrap();
    let model = Arc::new(fixture::model(&instance));
    let adaptive = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Account,
            chuzr: policy::Chuzr::Gauged,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };

    let mut engine = session::Session::new(Arc::clone(&model), adaptive);
    let fresh_snapshot = engine.crossover_snapshot();

    let partial = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(25)),
        cutoff: None,
        bound: solve::Bound::Asked,
    };
    let _ = engine.solve(partial).unwrap();
    let after_partial = engine.crossover_snapshot();
    assert_ne!(after_partial, fresh_snapshot);

    // Restoring onto a fresh engine transfers all crossover arms, phases, and EWMA statistics,
    // and the target converges cleanly under subsequent solves.
    let mut target = session::Session::new(Arc::clone(&model), adaptive);
    target.restore_crossover(&after_partial);
    assert_eq!(target.crossover_snapshot(), after_partial);
    let full = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(10_000)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    assert!(matches!(
        target.solve(full).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    // Solving further alters crossover state; restoring returns it identically.
    assert!(matches!(
        engine.solve(full).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let after_full = engine.crossover_snapshot();
    assert_ne!(after_full, after_partial);

    engine.restore_crossover(&after_partial);
    assert_eq!(engine.crossover_snapshot(), after_partial);

    // Switching `(PricingArm::Devex, Mode::Dse)` and `(PricingArm::Dse, Mode::Devex)` both
    // sync pricing mode and solve cleanly.
    let mut devex_source = session::Session::new(Arc::clone(&model), adaptive);
    // Drive an artificial Devex-arm snapshot via `Pricing::switch` + account observation, or
    // capture a `Devex::Always` snapshot (whose active arm is `PricingArm::Devex`).
    let always_devex = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Always,
            ..adaptive.pricing
        },
        ..adaptive
    };
    let devex_snap = session::Session::new(Arc::clone(&model), always_devex).crossover_snapshot();
    assert_eq!(devex_source.dual().pricing().mode(), pricing::Mode::Dse);
    devex_source.restore_crossover(&devex_snap);
    assert_eq!(devex_source.dual().pricing().mode(), pricing::Mode::Devex);
    assert!(matches!(
        devex_source.solve(full).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    devex_source.restore_crossover(&fresh_snapshot);
    assert_eq!(devex_source.crossover_snapshot(), fresh_snapshot);
    assert_eq!(devex_source.dual().pricing().mode(), pricing::Mode::Dse);
    assert!(matches!(
        devex_source.solve(full).unwrap(),
        solve::Outcome::Optimal(_)
    ));

    // Non-adaptive settings (`Devex::Off`, `Devex::Always`, `Chuzr::Ranked`,
    // `Hypersparsity::Off`) and barred accounts ignore mismatched crossover overwrites.
    let non_adaptive = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            hypersparsity: policy::Hypersparsity::Off,
            ..policy::DispatchPolicy::default()
        },
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Off,
            chuzr: policy::Chuzr::Ranked,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut fixed = session::Session::new(Arc::clone(&model), non_adaptive);
    let fixed_before = fixed.crossover_snapshot();
    fixed.restore_crossover(&devex_snap);
    assert_eq!(fixed.crossover_snapshot(), fixed_before);
    assert_eq!(fixed.dual().pricing().mode(), pricing::Mode::Dse);

    let mut barred = session::Session::new(Arc::clone(&model), adaptive);
    barred
        .body
        .engines
        .dual_mut()
        .pricing_mut()
        .recall_for_recovery();
    let barred_before = barred.crossover_snapshot();
    barred.restore_crossover(&devex_snap);
    assert_eq!(barred.crossover_snapshot(), barred_before);
    assert_eq!(barred.dual().pricing().mode(), pricing::Mode::Dse);

    // Restoring a Barred snapshot onto an active unbarred Mode::Devex session must switch back
    // to Mode::Dse and bar future Devex switches while still solving cleanly.
    let mut active_devex = session::Session::new(Arc::clone(&model), adaptive);
    active_devex.restore_crossover(&devex_snap);
    assert_eq!(active_devex.dual().pricing().mode(), pricing::Mode::Devex);
    active_devex.restore_crossover(&barred_before);
    assert_eq!(active_devex.dual().pricing().mode(), pricing::Mode::Dse);
    assert_eq!(active_devex.crossover_snapshot(), barred_before);
    assert!(matches!(
        active_devex.solve(full).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    assert_eq!(active_devex.dual().pricing().mode(), pricing::Mode::Dse);
    let _ = account::PricingArm::Dse;
}

#[test]
fn bound_direct_matches_each_on_boxed_and_skips_correction_on_steered() {
    let mut boxed_each = engine();
    let mut boxed_direct = engine();
    let req = |bound| solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(5)),
        cutoff: None,
        bound,
    };
    let each_out = match boxed_each.solve(req(solve::Bound::Each)).unwrap() {
        solve::Outcome::Unsolved(u) => u,
        other => panic!("expected unsolved on boxed each, got {other:?}"),
    };
    let direct_out = match boxed_direct.solve(req(solve::Bound::Direct)).unwrap() {
        solve::Outcome::Unsolved(u) => u,
        other => panic!("expected unsolved on boxed direct, got {other:?}"),
    };
    assert_eq!(each_out, direct_out);
    assert!(each_out.bound.is_some());
    assert_eq!(boxed_each.counters(), boxed_direct.counters());

    // Build a feasible steered LP whose equality constraint on a steering column requires a
    // non-dyadic dual multiplier (1/3), forcing Evaluation::evaluate to refuse while
    // Corrector::bound recovers the exact dual bound, and leave enough violated boxed rows that
    // the 4-pivot chunk ends Unsolved.
    let mut b = builder::Builder::new();
    let w = b
        .steered(fixture::bounds(-(1 << 30), 1 << 30), column::Steering::BOTH)
        .unwrap();
    let x0 = b.column(fixture::bounds(0, 4)).unwrap();
    b.row(fixture::terms([(w, 3), (x0, 1)]), row::Range::Equal(0))
        .unwrap();
    let mut blocks = Vec::with_capacity(12);
    for _ in 0..12 {
        let u = b.column(fixture::bounds(0, 4)).unwrap();
        let v = b.column(fixture::bounds(0, 4)).unwrap();
        b.row(fixture::terms([(u, 1), (v, 1)]), row::Range::AtLeast(1))
            .unwrap();
        blocks.push((u, v));
    }
    let costs = [(w, 1), (x0, 1)]
        .into_iter()
        .chain(blocks.iter().flat_map(|&(u, v)| [(u, 2), (v, 3)]));
    let (b, _) = b.objective(fixture::terms(costs)).unwrap();
    let model = Arc::new(b.build());

    let mut steered_each =
        session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let mut steered_direct =
        session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    let s_req = |bound| solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(4)),
        cutoff: None,
        bound,
    };
    let se = match steered_each.solve(s_req(solve::Bound::Each)).unwrap() {
        solve::Outcome::Unsolved(u) => u,
        other => panic!("expected unsolved on steered each, got {other:?}"),
    };
    let sd = match steered_direct.solve(s_req(solve::Bound::Direct)).unwrap() {
        solve::Outcome::Unsolved(u) => u,
        other => panic!("expected unsolved on steered direct, got {other:?}"),
    };
    assert_eq!(
        steered_each.counters().pivots,
        steered_direct.counters().pivots
    );
    assert_eq!(steered_direct.diagnostics().exact.corrections_tried, 0);
    assert_eq!(steered_direct.counters().touched.correction.integer, 0);
    assert_eq!(steered_direct.counters().touched.correction.fraction, 0);
    assert_eq!(steered_direct.counters().touched.widened.integer, 0);
    assert!(se.bound.is_some());
    assert_eq!(sd.bound, None);

    // Asking on-demand afterwards recovers the exact corrected bound identical to Bound::Each.
    assert_eq!(steered_direct.bound().unwrap(), se.bound);
}
