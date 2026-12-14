// Consolidated white-box unit tests for session lifecycle, cuts, basis repair, warm-starts, and weights.

use std::sync::Arc;

use milp_core::clock;
use milp_exact::value;

use crate::bound;
use crate::model::{builder, column, fixture, row};
use crate::policy;
use crate::session;
use crate::solve;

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

pub(super) mod asked_batch {
    use std::sync::Arc;

    use crate::dual::devex_account as account;
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::index::Key as _;
    use crate::model::{
        builder, column, objective, row, term, {fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, basis, rowset::cut};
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
                    let objective = view.objective();
                    for engine in [&mut asked, &mut unasked] {
                        match engine.solve(chunk(solve::Bound::Asked)).unwrap() {
                            solve::Outcome::Optimal(view) => {
                                assert_eq!(view.objective().to_bits(), objective.to_bits());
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
                let snapshot = engine.basis(basis::Weights::Keep);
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
                let _ = engine.basis(basis::Weights::Keep);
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
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    // The optimum's objective, or a certificate the engine proves again.
    fn ending(engine: &mut session::Session) -> Option<f64> {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => Some(view.objective()),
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

    fn owed(works: impl IntoIterator<Item = iteration::Work>) -> iteration::Debt {
        let mut debt = iteration::Debt::default();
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
                        crate::session::rowset::cut::Charge::Batch,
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
                        iteration::Work::refactor(rows + count),
                        iteration::Work::reweigh(count),
                        iteration::Work::entries(3 * u64::from(count)),
                    ])
                );
                assert_eq!(
                    single.dual().debt(),
                    owed((1..=count).flat_map(|added| {
                        [
                            iteration::Work::refactor(rows + added),
                            iteration::Work::reweigh(1),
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
            crate::session::rowset::cut::Charge::Batch,
        );

        assert_eq!(
            refused,
            Err(cut::BatchError::Refused {
                at: 2,
                error: cut::Error::UnknownColumn(column::Id::new(5)),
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
            let work = iteration::Work::entries(entries);
            let at = |count: u32| work.reaches(solve::Pivots::new(count));
            (1..=u32::MAX)
                .take_while(|&count| at(count))
                .last()
                .unwrap_or(0)
        };
        assert_eq!(iteration::Work::entries(0), iteration::Work::NONE);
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
            engine.append_rows([], crate::session::rowset::cut::Charge::Batch),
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
                crate::session::rowset::cut::Charge::Batch,
            )
            .unwrap();

        assert_eq!(ids, vec![row::Id::new(1), row::Id::new(2)]);
        assert_eq!(engine.counters().rebuilds.routine.cut, 0);
        assert_eq!(engine.dual().debt(), owed([iteration::Work::entries(4)]));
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
                basis::Status::Lower => assert_eq!(value, bounds.lower() as f64),
                basis::Status::Upper => assert_eq!(value, bounds.upper() as f64),
                basis::Status::Basic => {}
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
            .append_rows(
                packing(&engine, 2),
                crate::session::rowset::cut::Charge::Batch,
            )
            .unwrap();
        assert!(engine.iterate().is_none());
    }

    fn statuses(engine: &crate::session::Session) -> Vec<basis::Status> {
        engine
            .state()
            .partition()
            .statuses()
            .map(|(_, status)| basis::Status::from(status))
            .collect()
    }

    #[test]
    fn statuses_alone_make_the_snapshot_a_capture_without_weights_makes() {
        let mut engine = super::choose_three();
        assert!(matches!(
            engine.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let given = basis::Snapshot::from_statuses(engine.model(), &statuses(&engine)).unwrap();

        assert_eq!(given, engine.basis(basis::Weights::Drop));
    }

    #[test]
    fn an_optimum_loaded_from_its_statuses_needs_no_pivot() {
        let mut solved = super::choose_three();
        assert!(matches!(
            solved.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let mut fresh = super::choose_three();
        let given = basis::Snapshot::from_statuses(fresh.model(), &statuses(&solved)).unwrap();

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
            basis::Snapshot::from_statuses(engine.model(), slack.get(1..).unwrap()),
            Err(basis::Error::Statuses { given: 5, model: 6 })
        );
        *slack.first_mut().unwrap() = basis::Status::Basic;
        assert_eq!(
            basis::Snapshot::from_statuses(engine.model(), &slack),
            Err(basis::Error::Basics { basic: 2, rows: 1 })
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
        let devex_snap =
            session::Session::new(Arc::clone(&model), always_devex).crossover_snapshot();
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
            hypersparsity: policy::Hypersparsity::Off,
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
}

pub(super) mod carried {
    use std::sync::Arc;

    use crate::basis::maintenance as trust;
    use crate::model::{
        column, objective, row, {builder, fixture},
    };
    use crate::policy;
    use crate::session::{self, driver};
    use crate::{bound, counter, solve};

    const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(100_000));

    fn solve(engine: &mut session::Session, cutoff: Option<i64>) -> solve::Outcome<'_> {
        engine
            .solve(solve::Request {
                budget: BUDGET,
                cutoff,
                bound: solve::Bound::Each,
            })
            .unwrap()
    }

    // The objective, and up to `count` columns the optimum buys.
    fn optimum(
        engine: &mut session::Session,
        columns: &[column::Id],
        count: usize,
    ) -> (f64, Vec<column::Id>) {
        match solve(engine, None) {
            solve::Outcome::Optimal(view) => (
                view.objective(),
                columns
                    .iter()
                    .copied()
                    .filter(|&column| view.value(column).unwrap() > 0.5)
                    .take(count)
                    .collect(),
            ),
            other => panic!("{other:?}"),
        }
    }

    // The same boxes from the slack basis, for the objective a warm solve must match.
    fn cold(closed: &[column::Id]) -> f64 {
        let (model, _) = super::faults::covering();
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        for &column in closed {
            let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
        }

        match solve(&mut engine, None) {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    fn same(ours: f64, theirs: f64) {
        assert!(
            (ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
            "{ours} against {theirs}"
        );
    }

    // x_B, the residuals and d as carried, against a recomputation from scratch.
    fn audited(engine: &mut session::Session) {
        let (state, scaling) = (&engine.state, engine.spec.problem.scaling());

        engine.basis.audit(state, scaling).unwrap();
    }

    // A child one bound away from a checked optimum: y and d stand, x_B follows the moved column
    // through one solve, and the optimum is accepted on the carried iterate once the updated factor
    // passes its sampled test solve. Nothing passes over every variable or nonzero, which is what
    // keeps a node's fixed cost off the size of the model.
    #[test]
    fn a_child_of_a_checked_optimum_is_solved_without_a_pass_over_the_model() {
        let (model, columns) = super::faults::covering();
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        let (_, bought) = optimum(&mut engine, &columns, 1);
        let &[column] = bought.as_slice() else {
            panic!("{bought:?}");
        };
        let before = engine.counters();

        let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
        let (found, _) = optimum(&mut engine, &columns, 0);

        same(found, cold(&bought));
        let after = engine.counters();
        assert!(
            after.touched.passes.recomputed - before.touched.passes.recomputed
                < u64::from(engine.model().rows()),
            "{after:#?}"
        );
        assert_eq!(
            after.search.carried_acceptances,
            before.search.carried_acceptances + 1
        );
        assert_eq!(
            after.rebuilds.verification.possibly_optimal,
            before.rebuilds.verification.possibly_optimal
        );
        assert!(
            after.touched.linear.chuzr - before.touched.linear.chuzr
                < u64::from(engine.model().rows())
        );
        audited(&mut engine);
    }

    // Every change between solves leaves the carried iterate as a recomputation would find it:
    // box changes on columns and rows, undo, a hold and its resume, a cutoff, a level switch and its
    // undo, and an appended row.
    #[test]
    fn the_carried_iterate_matches_a_recomputation_across_every_change() {
        let (model, columns) = super::faults::covering();
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        let (root, bought) = optimum(&mut engine, &columns, 6);
        let &[first, second, third, fourth, fifth, sixth] = bought.as_slice() else {
            panic!("{bought:?}");
        };
        audited(&mut engine);
        let mark = engine.mark();
        let hold = engine.hold();

        let _ = engine.tighten(first, bound::Side::Upper, 0).unwrap();
        let _ = engine.tighten(second, bound::Side::Upper, 0).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);

        let _ = engine
            .relax(bound::Target::Column(second), bound::Side::Upper, 2)
            .unwrap();
        let _ = engine.tighten(third, bound::Side::Lower, 2).unwrap();
        let _ = engine
            .restrict(crate::model::row::Id::new(0), bound::Side::Upper, 2)
            .unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);

        engine.undo(mark).unwrap();
        engine.resume(&hold).unwrap();
        audited(&mut engine);
        let (resumed, _) = optimum(&mut engine, &columns, 0);
        same(resumed, root);

        let _ = engine.tighten(fourth, bound::Side::Upper, 0).unwrap();
        let cutoff = root.floor() as i64;
        assert!(matches!(
            solve(&mut engine, Some(cutoff)),
            solve::Outcome::Cutoff(_) | solve::Outcome::Optimal(_)
        ));
        let _ = engine.tighten(fifth, bound::Side::Upper, 0).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);
        engine.undo(mark).unwrap();

        let switch = engine.mark();
        engine.activate(objective::Id::new(1)).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);
        let _ = engine.tighten(first, bound::Side::Upper, 0).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);
        engine.undo(switch).unwrap();
        let (switched_back, _) = optimum(&mut engine, &columns, 0);
        same(switched_back, root);
        audited(&mut engine);

        let row = fixture::terms(bought.iter().map(|&column| (column, 1)));
        engine.append_row(row, row::Range::AtMost(4)).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);
        let _ = engine.tighten(sixth, bound::Side::Upper, 0).unwrap();
        optimum(&mut engine, &columns, 0);
        audited(&mut engine);
    }

    // Once the carried updates reach the drift limit, the next acceptance recomputes and checks the
    // iterate again, and the count starts over.
    #[test]
    fn the_drift_guard_recomputes_once_the_carried_updates_reach_its_limit() {
        let (model, columns) = super::faults::covering();
        let mut tight = policy::SimplexPolicy::default();
        tight.acceptance.drift = 4;
        let mut engine = session::Session::new(model, tight);
        let (_, bought) = optimum(&mut engine, &columns, 8);
        let mut checked = Vec::new();

        for &column in &bought {
            let before: counter::Counters = engine.counters();
            let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
            optimum(&mut engine, &columns, 0);
            let after = engine.counters();
            checked.push(
                after.rebuilds.verification.possibly_optimal
                    > before.rebuilds.verification.possibly_optimal,
            );
            assert!(matches!(
                engine.shared_basis().trust().standing(),
                trust::Standing::Verified(drift) if !drift.reaches(tight.acceptance.drift)
            ));
        }

        assert!(checked.iter().any(|&checked| checked), "{checked:?}");
        assert!(checked.iter().any(|&checked| !checked), "{checked:?}");
    }

    // A child of a checked optimum starts its pivots on the true costs: the perturbation waits for a
    // stall.
    #[test]
    fn a_solve_from_a_checked_optimum_starts_unperturbed() {
        let (model, columns) = super::faults::covering();
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        let (_, bought) = optimum(&mut engine, &columns, 1);
        let &[column] = bought.as_slice() else {
            panic!("{bought:?}");
        };

        let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
        engine
            .engines
            .dual_mut()
            .begin(&mut engine.basis, BUDGET.pivots, None);
        engine
            .engines
            .dual_mut()
            .start(
                &mut engine.basis,
                &mut engine.state,
                engine.spec.problem.scaling(),
                &mut engine.stats.counters,
                None,
                &mut milp_core::clock::DetClock::new(
                    milp_core::clock::WorkerId::MAIN,
                    milp_core::clock::FamilyWeights::default(),
                ),
            )
            .unwrap();

        assert!(!engine.state.costs().altered());
        assert!(!engine.state.costs().differs());
    }

    // Twenty blocks x_i + z_i + z_(i−1) ≤ 1 and x_i − w_i ≤ 1, x_i at cost −1 beside z_i at cost
    // `cost`, x_i and z_i in [0, 4], w_i in [0, 1]; the optimum is x = 1, at −20. With cost 100·2^30
    // the objective's exponent is 27 and x_i's reduced cost −1 reads −2^-27 at the slack basis,
    // inside the dual tolerance: the scaled test accepts that basis at 0, the model-unit check
    // rejects it, and flipping the x_i to 4 breaks the rows, so the retry pivots.

    fn hiding(
        cost: i64,
        settings: policy::SimplexPolicy,
    ) -> (session::Session, Vec<column::Id>, Vec<row::Id>) {
        let mut builder = builder::Builder::new();
        let blocks: Vec<_> = (0..20)
            .map(|_| {
                (
                    builder.column(fixture::bounds(0, 4)).unwrap(),
                    builder.column(fixture::bounds(0, 4)).unwrap(),
                    builder.column(fixture::bounds(0, 1)).unwrap(),
                )
            })
            .collect();
        let mut rows = Vec::new();
        for (at, &(x, z, w)) in blocks.iter().enumerate() {
            let before = at.checked_sub(1).and_then(|before| blocks.get(before));
            let terms = [(x, 1), (z, 1)]
                .into_iter()
                .chain(before.map(|&(_, z, _)| (z, 1)));
            rows.push(
                builder
                    .row(fixture::terms(terms), row::Range::AtMost(1))
                    .unwrap(),
            );
            rows.push(
                builder
                    .row(fixture::terms([(x, 1), (w, -1)]), row::Range::AtMost(1))
                    .unwrap(),
            );
        }
        let costs = blocks.iter().flat_map(|&(x, z, _)| [(x, -1), (z, cost)]);
        let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
        let columns = blocks.iter().flat_map(|&(x, z, w)| [x, z, w]).collect();
        let engine = session::Session::new(Arc::new(builder.build()), settings);
        (engine, columns, rows)
    }

    const COST: i64 = 100 << 30;

    fn request(pivots: u32, cutoff: Option<i64>) -> solve::Request {
        solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(pivots)),
            cutoff,
            bound: solve::Bound::Each,
        }
    }

    // The optimum's vertex and objective bit for bit, its counters, the chunks that ended unsolved
    // and, of those, the ones that stopped inside the retry.
    fn chunked(pivots: u32) -> (Vec<u64>, counter::Counters, u64, u64) {
        let (mut engine, _, _) = hiding(COST, policy::SimplexPolicy::default());
        let (mut unsolved, mut inside) = (0, 0);
        loop {
            match engine.solve(request(pivots, None)).unwrap() {
                solve::Outcome::Optimal(view) => {
                    let bits = view
                        .values()
                        .map(|(_, value)| value.to_bits())
                        .chain([view.objective().to_bits()])
                        .collect();
                    return (bits, engine.counters(), unsolved, inside);
                }
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => {
                    assert_eq!(engine.continuation(), driver::Continuation::Continuing);
                    unsolved += 1;
                    if engine.dual().retrying() {
                        inside += 1;
                    }
                }
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_hidden_reduced_cost_is_retried_to_the_optimum() {
        let (mut engine, _, _) = hiding(COST, policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap() else {
            panic!("not optimal");
        };
        assert_eq!(view.objective(), -20.0);
        let retried = engine.diagnostics().retried;
        assert_eq!((retried.summary.solves, retried.resolved.optimal), (1, 1));
        assert!(retried.summary.pivots > 7, "{retried:?}");
    }

    // A retry cut into chunks pivots as one solve does: each chunk that stops inside it leaves at the
    // model's exponent and the next goes back to the lowered one, both counted, and nothing else
    // differs but the solves and the exact bound's pass each unsolved chunk ends with.
    #[test]
    fn a_retry_cut_into_chunks_pivots_as_one_solve() {
        let (single, once, unsolved, _) = chunked(u32::MAX);
        assert_eq!(unsolved, 0);
        let (engine, _, _) = hiding(COST, policy::SimplexPolicy::default());
        let pass = engine.model().pass().count();
        let vars = u64::from(engine.state.partition().vars());
        let rows = u64::from(engine.model().rows());
        // Leaving rescales the costs and scales y and d; going back does both again.
        let boundary = 2 * (vars + rows + vars);

        for pivots in [1, 7, 1024] {
            let (cut, counters, unsolved, inside) = chunked(pivots);
            assert_eq!(cut, single, "{pivots}");
            if pivots < 1024 {
                assert!(inside > 0, "{pivots}");
            }
            let mut expected = counters;
            expected.solves -= unsolved;
            expected.touched.passes.recomputed -= unsolved * pass + inside * boundary;
            expected.touched.passes.bound -= unsolved * pass;
            assert_eq!(expected, once, "{pivots}");
        }
    }

    // Lowered, the objective's exponent moves the cutoff's scaled units with it: a cutoff above the
    // optimum makes no check due, and one below it, negative, still ends the solve there.
    #[test]
    fn a_retry_keeps_the_cutoff_in_the_units_of_its_exponent() {
        let (mut engine, _, _) = hiding(COST, policy::SimplexPolicy::default());
        assert!(matches!(
            engine.solve(request(u32::MAX, Some(1_000))).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(engine.diagnostics().retried.summary.solves > 0);
        assert_eq!(engine.counters().proofs.cutoff_checks, 0);

        let (mut engine, _, _) = hiding(COST, policy::SimplexPolicy::default());
        let solve::Outcome::Cutoff(bound) = engine.solve(request(u32::MAX, Some(-30))).unwrap()
        else {
            panic!("a cutoff of −30 below the optimum −20 is not met");
        };
        assert!(bound.value().exceeds(-30));
        assert_eq!(engine.diagnostics().retried.resolved.cutoff, 1);
    }

    // After a retried optimum every reader sees the model's exponent: the duals and reduced costs a
    // view reads are those a solve of the same basis without a retry reads, bit for bit, and a
    // bound deferred there evaluates to the view's own.
    #[test]
    fn a_retried_optimum_reads_as_the_same_basis_without_a_retry() {
        let (mut engine, columns, rows) = hiding(COST, policy::SimplexPolicy::default());
        let mark = engine.mark();
        let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap() else {
            panic!("not optimal");
        };
        let read = |view: &crate::solve::solution::View<'_>| {
            let duals: Vec<_> = rows
                .iter()
                .map(|&row| view.dual(row).map(f64::to_bits))
                .collect();
            let reduced: Vec<_> = columns
                .iter()
                .map(|&column| view.reduced_cost(column).map(f64::to_bits))
                .collect();
            (
                duals,
                reduced,
                view.safe().unwrap().map(|safe| safe.value()),
            )
        };
        let retried = read(&view);
        let deferred = view.defer(mark).unwrap();
        assert_eq!(
            engine
                .evaluate_deferred(&deferred)
                .unwrap()
                .map(|safe| safe.value()),
            retried.2
        );
        assert_eq!(engine.diagnostics().retried.summary.solves, 1);

        // The same basis, solved again from the trusted iterate: no pivot and no retry.
        let pivots = engine.counters().pivots;
        let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap() else {
            panic!("not optimal again");
        };
        assert_eq!(read(&view), retried);
        assert_eq!(engine.counters().pivots, pivots);
        assert_eq!(engine.diagnostics().retried.summary.solves, 1);
    }

    // A caller's dual tolerance of 1e-6 is the model-unit check's too: with the objective's exponent
    // at 21, x_i's reduced cost reads −2^-21, inside 1e-6 and beyond 1e-7. At 1e-6 the scaled test
    // accepts the slack basis and the check rejects it once; at the default 1e-7 acceptance itself
    // flips x_i, and nothing is retried.
    #[test]
    fn the_check_reads_the_callers_dual_tolerance() {
        let loose = policy::SimplexPolicy {
            numerical: policy::NumericalPolicy {
                feasibility: policy::Feasibility {
                    dual: 1e-6,
                    ..policy::SimplexPolicy::default().numerical.feasibility
                },
                ..policy::SimplexPolicy::default().numerical
            },
            ..policy::SimplexPolicy::default()
        };
        for (settings, solves) in [(loose, 1), (policy::SimplexPolicy::default(), 0)] {
            let (mut engine, _, _) = hiding(1 << 31, settings);
            let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap()
            else {
                panic!("not optimal");
            };
            assert_eq!(view.objective(), -20.0);
            let retried = engine.diagnostics().retried;
            assert_eq!(
                (retried.summary.solves, retried.summary.rounds),
                (solves, solves)
            );
            let hidden = engine.diagnostics().hidden;
            assert_eq!(hidden.exponents.objective.counts.get(21).copied(), Some(1));
            assert_eq!(hidden.counts.checked, 1 + solves);
        }
    }

    // Equality rows' logicals are fixed and carry a reduced cost of either sign by design: x0 = 3 on
    // an equality row at cost −2^40 sets the objective's exponent to 30 and gives the row's logical,
    // nonbasic, a reduced cost of 2^40 in model units, of the sign its fixed side need not have. The
    // check passes over it, and the optimum stands without a retry.
    #[test]
    fn equality_rows_raise_no_false_failure() {
        let mut builder = builder::Builder::new();
        let x0 = builder.column(fixture::bounds(0, 4)).unwrap();
        let x1 = builder.column(fixture::bounds(0, 4)).unwrap();
        builder
            .row(fixture::terms([(x0, 1)]), row::Range::Equal(3))
            .unwrap();
        builder
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(x0, -(1_i64 << 40)), (x1, 1)]))
            .unwrap();
        let mut engine =
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap() else {
            panic!("not optimal");
        };
        assert_eq!(view.objective(), -3.0 * (1_u64 << 40) as f64);
        let diagnostics = engine.diagnostics();
        assert_eq!(
            diagnostics
                .hidden
                .exponents
                .objective
                .counts
                .get(30)
                .copied(),
            Some(1)
        );
        assert_eq!(
            (
                diagnostics.hidden.counts.checked,
                diagnostics.hidden.counts.failed
            ),
            (1, 0)
        );
        assert_eq!(
            diagnostics.retried,
            counter::diagnostics::Retried::default()
        );
    }
}

pub(super) mod cut {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::basis::{self as shared_basis, inverse};
    use crate::dual;
    use crate::index::Key as _;
    use crate::model::{
        column, objective, row, {builder, fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, basis, basis::hold, driver, rowset::cut};
    use crate::{bound, counter, factor, slot, solve};

    fn objective(engine: &mut session::Session) -> f64 {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    fn columns() -> [column::Id; 2] {
        [column::Id::new(0), column::Id::new(1)]
    }

    // x0 + x1 ≤ 1 over choose_three's columns: the optimum moves from 1 + 2 + 3 to 1 + 3 + 4.
    fn cut(engine: &mut session::Session) -> row::Id {
        engine
            .append_row(
                fixture::terms(columns().map(|column| (column, 1))),
                row::Range::AtMost(1),
            )
            .unwrap()
    }

    #[test]
    fn a_cut_is_refused_as_the_builder_refuses_a_row() {
        let mut engine = super::choose_three();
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
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
        let past = column::Bounds::LIMIT + 1;
        assert_eq!(
            wide_engine.append_row(fixture::terms([(wide, 2)]), row::Range::AtLeast(past)),
            Err(cut::Error::RowNotRepresentable {
                range: row::Range::AtLeast(past),
                activity_lower: 0,
                activity_upper: 2 * i128::from(column::Bounds::LIMIT),
            })
        );
        assert_eq!((engine.model().rows(), wide_engine.model().rows()), (1, 0));
        assert_eq!(objective(&mut engine), 6.0);
    }

    #[test]
    fn a_cut_survives_undo_keeps_marks_valid_and_matches_a_model_built_with_it() {
        let mut engine = super::choose_three();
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
        assert_eq!(engine.counters().rebuilds.routine.cut, 1);
        assert_eq!(objective(&mut engine), 10.0);

        engine.undo(child).unwrap();
        engine.undo(root).unwrap();
        assert_eq!(objective(&mut engine), 8.0);

        let mut cold = session::Session::new(
            Arc::new(engine.model().clone()),
            policy::SimplexPolicy::default(),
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
        let mut engine = super::choose_three();

        cut(&mut engine);

        assert_eq!(engine.counters().rebuilds.routine.cut, 0);
        assert_eq!(objective(&mut engine), 8.0);
    }

    #[test]
    fn a_snapshot_taken_before_a_cut_loads_with_the_cut_basic() {
        for weights in [basis::Weights::Keep, basis::Weights::Drop] {
            let mut engine = super::choose_three();
            assert_eq!(objective(&mut engine), 6.0);
            let snapshot = engine.basis(weights);
            cut(&mut engine);

            engine.load(&snapshot).unwrap();
            assert_eq!(objective(&mut engine), 8.0);
        }
    }

    #[test]
    fn a_snapshot_with_rows_the_engine_lacks_is_refused() {
        let mut engine = super::choose_three();
        let model = Arc::new(engine.model().clone());
        let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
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
        let mut engine = super::choose_three();
        let model = Arc::new(engine.model().clone());
        let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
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
        let mut engine = super::choose_three();
        objective(&mut engine);
        cut(&mut engine);
        objective(&mut engine);
        let mut copy = session::Session::new(
            Arc::new(engine.model().clone()),
            policy::SimplexPolicy::default(),
        );

        copy.load(&engine.basis(basis::Weights::Keep)).unwrap();
        assert_eq!(objective(&mut copy), 8.0);
    }

    #[test]
    fn a_hold_taken_before_a_cut_is_stale() {
        let mut engine = super::choose_three();
        objective(&mut engine);
        let hold = engine.hold();

        cut(&mut engine);

        assert_eq!(engine.resume(&hold), Err(hold::Error::Stale));
        assert_eq!(objective(&mut engine), 8.0);
    }

    #[test]
    fn a_cut_is_charged_to_the_next_solve() {
        let mut engine = super::choose_three();
        objective(&mut engine);
        cut(&mut engine);

        let tight = crate::solve::Request {
            budget: crate::solve::Budget::new(crate::solve::Pivots::new(2)),
            cutoff: None,
            bound: crate::solve::Bound::Each,
        };
        let outcome = engine.solve(tight).unwrap();

        assert!(
            matches!(
                outcome,
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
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
    fn wide_with_cut(sign: i64) -> session::Session {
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
        let mut engine =
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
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
        match wide_with_cut(1).solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => {
                assert_eq!(view.value(column::Id::new(2)), Some(1.0 / 256.0));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            wide_with_cut(-1).solve(super::request(None)).unwrap(),
            solve::Outcome::Infeasible(_)
        ));
    }

    // The retried test's twenty blocks, x_i + z_i + z_(i−1) ≤ 1 and x_i − w_i ≤ 1 with x_i at cost −1
    // and z_i at cost 100·2^30, but with w_i free above, a steering side at 2^33 standing in for it.
    // The slack basis is the optimum the model-unit check rejects; its y = 0 proves −80.

    fn steered() -> session::Session {
        let mut builder = builder::Builder::new();
        let above = column::Steering::of(column::SideRole::Owned, column::SideRole::Steering);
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
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default())
    }

    fn request(pivots: u32) -> solve::Request {
        solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(pivots)),
            cutoff: None,
            bound: solve::Bound::Each,
        }
    }

    fn unsolved(outcome: solve::Outcome<'_>) -> solve::Unsolved {
        match outcome {
            solve::Outcome::Unsolved(unsolved) => unsolved,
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
        assert_eq!(first.cause, solve::Cause::Budget);
        assert!(engine.dual().retrying());
        let rejected = engine.dual().held(engine.binding()).unwrap();
        assert_eq!(rejected.approximate(), -80.0);
        // The iterate two pivots on proves more, so it is the bound, with its multipliers.
        assert_eq!(first.bound.unwrap().value().approximate(), -77.0);
        assert!(engine.multipliers().is_some());

        engine.engines.dual_mut().spend_retry();
        engine
            .state
            .set_dual(slot::Row::from_slot(0), -1.0)
            .unwrap();
        let capped = unsolved(engine.solve(request(u32::MAX)).unwrap());
        assert_eq!(capped.cause, solve::Cause::Numerical(solve::Trouble::Dual));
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
        assert!(engine.dual().held(engine.binding()).is_some());
        assert_eq!(engine.stats.counters.touched.passes.bound, pass);
        assert_eq!(engine.stats.counters.proofs.unbounded_bounds, 0);
        assert_eq!(engine.stats.counters.proofs.safe_bound_overflows, 0);
    }

    // A held bound answers only for the solve that held it: the next fresh solve starts with none.
    #[test]
    fn a_fresh_solve_holds_no_earlier_bound() {
        let mut engine = steered();
        let _ = unsolved(engine.solve(request(2)).unwrap());
        assert!(engine.dual().held(engine.binding()).is_some());

        engine
            .engines
            .dual_mut()
            .begin(&mut engine.basis, solve::Pivots::new(1), None);
        assert!(engine.dual().held(engine.binding()).is_none());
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

    fn chunk(pivots: u32, cutoff: Option<i64>) -> solve::Request {
        solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(pivots)),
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
        engine: &mut session::Session,
        pivots: u32,
        cutoff: impl Fn(u64) -> Option<i64>,
    ) -> (Ended, counter::Counters, u64) {
        let mut unsolved = 0;

        loop {
            match engine.solve(chunk(pivots, cutoff(unsolved))).unwrap() {
                solve::Outcome::Optimal(view) => {
                    let bits = view
                        .values()
                        .map(|(_, value)| value.to_bits())
                        .chain([view.objective().to_bits()])
                        .collect();
                    return (Ended::Optimal(bits), engine.counters(), unsolved);
                }
                solve::Outcome::Cutoff(bound) => {
                    return (Ended::Cutoff(bound), engine.counters(), unsolved);
                }
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => {
                    assert_eq!(engine.continuation(), driver::Continuation::Continuing);
                    unsolved += 1;
                }
                other => panic!("{other:?}"),
            }
        }
    }

    // The counters with what `unsolved` chunks add taken out: a solve and an exact-bound pass each.
    fn unchunked(mut counters: counter::Counters, unsolved: u64, pass: u64) -> counter::Counters {
        counters.solves -= unsolved;
        counters.touched.passes.recomputed -= unsolved * pass;
        counters.touched.passes.bound -= unsolved * pass;
        counters
    }

    // The optimum's objective under the price.
    fn optimum() -> f64 {
        match engine().solve(chunk(u32::MAX, None)).unwrap() {
            solve::Outcome::Optimal(view) => view.objective(),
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

    fn stopped() -> session::Session {
        let mut engine = engine();

        assert!(matches!(
            engine.solve(chunk(4, None)).unwrap(),
            solve::Outcome::Unsolved(_)
        ));
        assert_eq!(engine.continuation(), driver::Continuation::Continuing);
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
        assert_eq!(engine.continuation(), driver::Continuation::Continuing);

        let column = column::Id::new(0);
        let changes: [fn(&mut session::Session, column::Id); 6] = [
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
                    .append_row(
                        fixture::terms([(column, 1)]),
                        crate::model::row::Range::AtMost(1),
                    )
                    .unwrap();
            },
        ];
        for change in changes {
            let mut engine = stopped();

            change(&mut engine, column);

            assert_eq!(engine.continuation(), driver::Continuation::Fresh);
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

        let objective = |engine: &mut session::Session| match engine.solve(chunk(u32::MAX, None)) {
            Ok(solve::Outcome::Optimal(view)) => view.objective(),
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
            solve::Outcome::Optimal(_)
        ));

        assert_eq!(engine.continuation(), driver::Continuation::Fresh);
    }

    fn full_request() -> solve::Request {
        solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(10_000)),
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

        let mut reference =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let expected_value = match reference.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected optimal reference, got {other:?}"),
        };

        // 1. Pre-cancelled on a fresh unfactored engine.
        let mut engine =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let initial_basis = engine.basis(basis::Weights::Drop);
        let flag = AtomicBool::new(true);
        let outcome = engine
            .solve_with_cancel(full_request(), Some(&flag))
            .unwrap();
        assert!(matches!(
            outcome,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            })
        ));
        assert_eq!(engine.last_optimum(), shared_basis::Optimum::Lost);
        assert_eq!(engine.continuation(), driver::Continuation::Fresh);
        assert_eq!(engine.basis(basis::Weights::Drop), initial_basis);
        assert!(engine.tableau().is_none());
        assert!(engine.iterate().is_none());
        assert_eq!(engine.bound().unwrap(), None);

        flag.store(false, Ordering::Relaxed);
        let recovered = match engine.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected optimal after clearing cancel, got {other:?}"),
        };
        assert_eq!(recovered, expected_value);

        // 2. Pre-cancelled after a budget stop resets continuation and optimum cleanly.
        let budget_req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(5)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut chunked =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let stopped = chunked.solve(budget_req).unwrap();
        assert!(matches!(
            stopped,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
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
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            })
        ));
        assert_eq!(chunked.last_optimum(), shared_basis::Optimum::Lost);
        assert_eq!(chunked.continuation(), driver::Continuation::Fresh);
        assert_eq!(chunked.basis(basis::Weights::Drop), stopped_basis);

        flag.store(false, Ordering::Relaxed);
        let recovered_chunked = match chunked.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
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

        let mut reference =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let expected_value = match reference.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected optimal reference, got {other:?}"),
        };

        let mut engine =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let partial = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(8)),
            cutoff: None,
            bound: solve::Bound::Asked,
        };
        let _ = engine.solve(partial).unwrap();
        assert_eq!(
            engine.shared_basis().inverse().status(),
            inverse::Status::Factored
        );

        // Simulate cancellation occurring inside refactorisation after pivots already moved the
        // basis away from slack, followed by `solve_with_cancel`'s state-reset contract.
        let flag = AtomicBool::new(true);
        let scaling = engine.spec.problem.scaling().clone();
        let factorised = engine
            .basis
            .inverse_mut()
            .refactor(&mut engine.state, &scaling, Some(&flag))
            .unwrap();
        assert_eq!(factorised, factor::Factorised::Cancelled);
        assert_eq!(
            engine.shared_basis().inverse().status(),
            inverse::Status::Unfactored
        );
        engine.history.continuation = driver::Continuation::Fresh;
        engine.conclude(shared_basis::Optimum::Lost);

        // Also verify `Dual::start` directly honours cancellation during initial factorization.
        let started = engine
            .engines
            .dual_mut()
            .start(
                &mut engine.basis,
                &mut engine.state,
                &scaling,
                &mut engine.stats.counters,
                Some(&flag),
                &mut milp_core::clock::DetClock::new(
                    milp_core::clock::WorkerId::MAIN,
                    milp_core::clock::FamilyWeights::default(),
                ),
            )
            .unwrap();
        assert_eq!(started, dual::StartOutcome::Cancelled);
        assert_eq!(
            engine.shared_basis().inverse().status(),
            inverse::Status::Unfactored
        );

        // Subsequent solve must detect Status::Unfactored, refactorize from state.basic(), and
        // converge to the exact optimum.
        let recovered = match engine.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected optimal after LU invalidation, got {other:?}"),
        };
        assert_eq!(
            engine.shared_basis().inverse().status(),
            inverse::Status::Factored
        );
        assert_eq!(recovered, expected_value);
    }

    #[test]
    fn mid_solve_cancellation_in_dual_iterate_and_crashed_zero_pivot_cancel_recover() {
        let (model, expected_value) = generator::committed()
            .into_iter()
            .find_map(|inst| {
                let model = Arc::new(fixture::model(&inst));
                let mut reference =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let val = match reference.solve(full_request()).unwrap() {
                    solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
                    _ => return None,
                };
                (reference.counters().pivots >= 80).then_some((model, val))
            })
            .expect("catalogue contains an instance requiring >= 80 dual pivots");

        // 1. Mid-solve cancellation inside `Dual::iterate` via `Engine::solve_with_cancel`.
        let mut engine =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let flag = AtomicBool::new(false);
        // Step 0 passes; step 64 polls and trips `flag` mid-solve after real dual pivots ran.
        engine.engines.dual_mut().trip_cancel_after_polls(1);
        let outcome = engine
            .solve_with_cancel(full_request(), Some(&flag))
            .unwrap();
        assert!(matches!(
            outcome,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            })
        ));
        assert!(flag.load(Ordering::Relaxed));
        assert!(engine.counters().pivots >= 64);
        assert_eq!(engine.last_optimum(), shared_basis::Optimum::Lost);
        assert_eq!(engine.continuation(), driver::Continuation::Fresh);

        flag.store(false, Ordering::Relaxed);
        let recovered = match engine.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected optimal after mid-solve cancel, got {other:?}"),
        };
        assert_eq!(recovered, expected_value);

        // 2. Cancelling a `StartBasis::Crashed` engine at 0 pivots preserves the one-time
        // pre-pivot fallback to slack for the next uncancelled `solve()`.
        let crashed_settings = policy::SimplexPolicy {
            crash: policy::Crash::Triangular,
            ..policy::SimplexPolicy::default()
        };
        let mut crashed = session::Session::new(Arc::clone(&model), crashed_settings);
        crashed.shared_basis_mut().mark_crashed();
        flag.store(true, Ordering::Relaxed);
        let pre = crashed
            .solve_with_cancel(full_request(), Some(&flag))
            .unwrap();
        assert!(matches!(
            pre,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            })
        ));
        assert_eq!(
            crashed.shared_basis().start_basis(),
            shared_basis::StartBasis::Crashed
        );

        // Clear cancel and inject a singular refactorisation fault on the crashed start: the
        // preserved `StartBasis::Crashed` triggers the one-time fallback to slack and converges.
        flag.store(false, Ordering::Relaxed);
        crashed
            .shared_basis_mut()
            .inverse_mut()
            .fault_mut()
            .singular = inverse::SingularFault { after: 0, count: 1 };
        let recovered_crashed = match crashed.solve(full_request()).unwrap() {
            solve::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
            other => panic!("expected slack fallback optimal, got {other:?}"),
        };
        assert_eq!(recovered_crashed, expected_value);
        assert_eq!(
            crashed.shared_basis().start_basis(),
            shared_basis::StartBasis::Slack
        );
    }
}

pub(super) mod faults {
    use std::sync::Arc;

    use crate::basis::inverse;
    use crate::model::{
        self, column, row, term, {builder, fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, rowset::cut};
    use crate::{bound, counter, solve};

    const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(100_000));

    // A covering program that needs a few hundred pivots from the slack basis: each item's candidates
    // cover its demand, each source's columns stay within its capacity, at pseudo-random prices, with
    // a second objective of small costs derived from them for level switches.
    pub(super) fn covering() -> (Arc<model::Model>, Vec<column::Id>) {
        const ITEMS: usize = 300;
        const SOURCES: usize = 20;
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut builder = builder::Builder::new();
        let mut items: Vec<Vec<column::Id>> = vec![Vec::new(); ITEMS];
        let mut sources: Vec<Vec<column::Id>> = vec![Vec::new(); SOURCES];
        let mut costs = Vec::new();

        for (source, drawn) in sources.iter_mut().enumerate() {
            for (item, candidates) in items.iter_mut().enumerate() {
                if random() % 4 != 0 && source != item % SOURCES {
                    continue;
                }
                let column = builder.column(fixture::bounds(0, 2)).unwrap();
                candidates.push(column);
                drawn.push(column);
                costs.push((column, 100 + i64::try_from(random() % 900).unwrap()));
            }
        }
        for candidates in &items {
            let demand = 1 + i64::try_from(random() % 2).unwrap();
            builder
                .row(
                    fixture::terms(candidates.iter().map(|&column| (column, 1))),
                    row::Range::AtLeast(demand),
                )
                .unwrap();
        }
        for drawn in &sources {
            builder
                .row(
                    fixture::terms(drawn.iter().map(|&column| (column, 1))),
                    row::Range::AtMost(40),
                )
                .unwrap();
        }
        let columns = costs.iter().map(|&(column, _)| column).collect();
        let quality = costs
            .iter()
            .map(|&(column, cost)| (column, 1 + cost % 13))
            .collect::<Vec<_>>();
        let (builder, _) = builder
            .objectives([fixture::terms(costs), fixture::terms(quality)])
            .unwrap();

        (Arc::new(builder.build()), columns)
    }

    fn engine(model: &Arc<model::Model>) -> session::Session {
        session::Session::new(Arc::clone(model), policy::SimplexPolicy::default())
    }

    fn engine_update_limit(model: &Arc<model::Model>) -> session::Session {
        let mut cfg = policy::SimplexPolicy::default();
        cfg.refactor.trigger = policy::RefactorTrigger::UpdateLimit;
        session::Session::new(Arc::clone(model), cfg)
    }

    fn solve(engine: &mut session::Session) -> solve::Outcome<'_> {
        engine
            .solve(solve::Request {
                budget: BUDGET,
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap()
    }

    fn optimum(engine: &mut session::Session) -> f64 {
        match solve(engine) {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    // The columns the optimum buys, each closed to zero, so the next solve must pivot.
    fn close_bought(engine: &mut session::Session, columns: &[column::Id]) {
        let bought: Vec<column::Id> = match solve(engine) {
            solve::Outcome::Optimal(view) => columns
                .iter()
                .copied()
                .filter(|&column| view.value(column).unwrap() > 0.5)
                .take(8)
                .collect(),
            other => panic!("{other:?}"),
        };
        for column in bought {
            let _ = engine.tighten(column, bound::Side::Upper, 0).unwrap();
        }
    }

    fn inverse(engine: &mut session::Session) -> &mut inverse::Inverse {
        engine.shared_basis_mut().inverse_mut()
    }

    fn same(ours: f64, theirs: f64) {
        assert!(
            (ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
            "{ours} against {theirs}"
        );
    }

    fn report(counters: &counter::Counters) -> String {
        format!("{counters:#?}")
    }

    // One pivot of U scaled by four at the start of a warm solve that carries its iterate, as every
    // child of a checked optimum does: the factor fails its test solve at acceptance, so the iterate
    // is not carried but recomputed, which refactorises, and the solve still finds the optimum.
    #[test]
    fn a_corrupted_entry_of_u_is_refactorised_away_at_acceptance() {
        let (model, columns) = covering();
        let mut theirs = engine_update_limit(&model);
        close_bought(&mut theirs, &columns);
        let expected = optimum(&mut theirs);
        let mut ours = engine_update_limit(&model);
        close_bought(&mut ours, &columns);

        inverse(&mut ours).corrupt(4.0).unwrap();
        let before = ours.counters();
        let found = optimum(&mut ours);

        same(found, expected);
        let after = ours.counters();
        assert_eq!(
            after.search.carried_acceptances,
            before.search.carried_acceptances,
            "{}",
            report(&after)
        );
        assert_eq!(
            after.rebuilds.numerical.acceptance_refactors,
            before.rebuilds.numerical.acceptance_refactors + 1,
            "{}",
            report(&after)
        );
    }

    // The first refactorisation after the slack basis's comes out singular: the solve returns to
    // the last basis that factorised cleanly, forbids the pivot that led away from it, and still
    // finds the optimum.
    #[test]
    fn a_singular_refactorisation_backtracks_to_the_last_clean_basis() {
        let (model, _) = covering();
        let expected = optimum(&mut engine(&model));
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            singular: inverse::SingularFault { after: 1, count: 1 },
            ..inverse::Fault::default()
        });
        let found = optimum(&mut ours);

        same(found, expected);
        let counters = ours.counters();
        assert_eq!(
            counters.rebuilds.numerical.backtrack,
            1,
            "{}",
            report(&counters)
        );
        assert_eq!(
            counters.rebuilds.numerical.repaired,
            1,
            "{}",
            report(&counters)
        );
    }

    // The same backtrack with every CHUZR read off the heap of its rows, whose weights the repair
    // and the return to the clean basis rewrite: the same path to the same optimum.
    #[test]
    fn a_singular_refactorisation_backtracks_the_same_way_under_the_ranked_chuzr() {
        let (model, _) = covering();
        let ranked = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                chuzr: policy::Chuzr::Ranked,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let fault = inverse::Fault {
            singular: inverse::SingularFault { after: 1, count: 1 },
            ..inverse::Fault::default()
        };
        let mut scanned = engine(&model);
        inverse(&mut scanned).inject(fault);
        let expected = optimum(&mut scanned);
        let mut ours = session::Session::new(Arc::clone(&model), ranked);
        inverse(&mut ours).inject(fault);
        let found = optimum(&mut ours);

        assert_eq!(found.to_bits(), expected.to_bits());
        assert_eq!(
            ours.diagnostics().trace.path,
            scanned.diagnostics().trace.path
        );
        let counters = ours.counters();
        assert_eq!(
            counters.rebuilds.numerical.backtrack,
            1,
            "{}",
            report(&counters)
        );
    }

    // Every refactorisation after the first is singular: each one halves the update limit and goes
    // back again, until the limit is at its floor and the next singular one ends the solve.
    #[test]
    fn singular_refactorisations_that_keep_coming_end_the_solve_as_singular() {
        let (model, _) = covering();
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            singular: inverse::SingularFault {
                after: 1,
                count: u32::MAX,
            },
            ..inverse::Fault::default()
        });
        let outcome = solve(&mut ours);

        assert!(
            matches!(
                outcome,
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(solve::Trouble::Singular),
                    ..
                })
            ),
            "{outcome:?}"
        );
        let counters = ours.counters();
        assert!(
            counters.rebuilds.numerical.backtrack >= 2,
            "{}",
            report(&counters)
        );
        assert!(
            counters.rebuilds.numerical.repaired > counters.rebuilds.numerical.backtrack,
            "{}",
            report(&counters)
        );
        assert_eq!(inverse(&mut ours).ladder().2, policy::UPDATE_LIMIT_MIN);
        // A numerical stop lends no iterate to steer by: its partition may have been repaired.
        assert!(ours.iterate().is_none());
    }

    // Every pivot's two computations disagree: each rejection raises the LU threshold, and the one
    // that finds it already at the last step ends the solve.
    #[test]
    fn a_pivot_mismatch_at_the_last_lu_threshold_ends_the_solve_as_pivot_instability() {
        let (model, _) = covering();
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            mismatch: inverse::FaultMismatch::Always,
            ..inverse::Fault::default()
        });
        let outcome = ours.solve(super::request(None)).unwrap();

        assert!(
            matches!(
                outcome,
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(solve::Trouble::PivotInstability),
                    ..
                })
            ),
            "{outcome:?}"
        );
        let counters = ours.counters();
        assert_eq!(
            (
                counters.search.rejected_pivots,
                counters.rebuilds.numerical.pivot_mismatch
            ),
            (policy::LU_THRESHOLDS.len() as u64, 2),
            "{}",
            report(&counters)
        );
    }

    fn ends(outcome: &solve::Outcome<'_>, trouble: solve::Trouble) -> bool {
        matches!(
            outcome,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Numerical(found),
                ..
            }) if *found == trouble
        )
    }

    fn last_threshold() -> f64 {
        policy::LU_THRESHOLDS
            .last()
            .copied()
            .unwrap_or(f64::INFINITY)
    }

    // The ladder is climbed per solve: the next solve meets the same mismatches with a fresh budget,
    // and a clean one after it starts again from the first LU threshold.
    #[test]
    fn every_solve_climbs_the_lu_thresholds_from_the_first() {
        let (model, _) = covering();
        let expected = optimum(&mut engine(&model));
        let mut ours = engine(&model);
        let always = inverse::Fault {
            mismatch: inverse::FaultMismatch::Always,
            ..inverse::Fault::default()
        };

        let mut rejected = Vec::new();
        for _ in 0..2 {
            inverse(&mut ours).inject(always);
            let before = ours.counters().search.rejected_pivots;
            let outcome = solve(&mut ours);
            assert!(
                ends(&outcome, solve::Trouble::PivotInstability),
                "{outcome:?}"
            );
            rejected.push(ours.counters().search.rejected_pivots - before);
        }
        inverse(&mut ours).inject(inverse::Fault::default());
        let found = optimum(&mut ours);

        let steps = policy::LU_THRESHOLDS.len() as u64;
        assert_eq!(rejected, [steps, steps]);
        same(found, expected);
        assert_eq!(inverse(&mut ours).ladder().0, policy::LU_THRESHOLDS[0]);
    }

    // Every fresh factor misses the test solve: each one raises the LU threshold, the last accepts
    // the iterate on its residuals, and the ratio test's pivot tolerance never grows.
    #[test]
    fn a_solve_error_on_every_fresh_factor_climbs_the_lu_thresholds_but_not_the_pivot_tolerance() {
        let (model, _) = covering();
        let expected = optimum(&mut engine(&model));
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            check: inverse::FaultCheck::SolveError,
            ..inverse::Fault::default()
        });
        let found = optimum(&mut ours);

        same(found, expected);
        let (threshold, pivot, _) = inverse(&mut ours).ladder();
        let counters = ours.counters();
        assert_eq!(threshold, last_threshold(), "{}", report(&counters));
        assert!(
            counters.rebuilds.numerical.solve_error >= 2,
            "{}",
            report(&counters)
        );
        let ceiling = policy::PIVOT_TOLERANCE
            .steps
            .iter()
            .map(|step| step.tolerance)
            .fold(0.0, f64::max);
        assert!(pivot <= ceiling, "{pivot}");
    }

    // Solve errors spend the LU thresholds, not the mismatch budget: with both faults the solve
    // still rejects one pivot per threshold before it stops.
    #[test]
    fn solve_errors_leave_the_mismatch_budget_whole() {
        let (model, _) = covering();
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            check: inverse::FaultCheck::SolveError,
            mismatch: inverse::FaultMismatch::Always,
            ..inverse::Fault::default()
        });
        let outcome = solve(&mut ours);

        assert!(
            ends(&outcome, solve::Trouble::PivotInstability),
            "{outcome:?}"
        );
        let counters = ours.counters();
        assert_eq!(
            counters.search.rejected_pivots,
            policy::LU_THRESHOLDS.len() as u64,
            "{}",
            report(&counters)
        );
    }

    // Residuals that every fresh factor fails raise the LU threshold one refactorisation at a time,
    // never the pivot tolerance, and at the last threshold end the solve, with no iterate lent.
    #[test]
    fn residuals_failing_at_the_last_lu_threshold_end_the_solve_as_residual() {
        let (model, _) = covering();
        let mut ours = engine(&model);

        inverse(&mut ours).inject(inverse::Fault {
            check: inverse::FaultCheck::Residual,
            ..inverse::Fault::default()
        });
        let outcome = solve(&mut ours);

        assert!(ends(&outcome, solve::Trouble::Residual), "{outcome:?}");
        let (threshold, _, _) = inverse(&mut ours).ladder();
        let counters = ours.counters();
        assert_eq!(threshold, last_threshold(), "{}", report(&counters));
        assert_eq!(counters.search.rejected_pivots, 0, "{}", report(&counters));
        // A numerical stop lends no iterate to steer by: its x_B need not be finite.
        assert!(ours.iterate().is_none());
    }

    fn chunk(pivots: u32) -> solve::Request {
        solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(pivots)),
            cutoff: None,
            bound: solve::Bound::Each,
        }
    }

    // Rows of three to six columns spread over the model, with every fourth one over a run of 40
    // columns, long enough for PRICE to keep, each at most what its columns' lower bounds reach plus
    // a little, so most cut the optimum off.
    fn rows(engine: &session::Session, count: u32, salt: u32) -> Vec<(term::Terms, row::Range)> {
        let columns = engine.model().columns();
        (0..count)
            .map(|at| {
                let seed = at.wrapping_mul(7).wrapping_add(salt.wrapping_mul(13));
                let width = if at % 4 == 3 { 40 } else { 3 + seed % 4 };
                let mut picked: Vec<(column::Id, i64)> = (0..width.min(columns))
                    .map(|offset| {
                        let id = column::Id::new(
                            (seed.wrapping_mul(3) + offset * (1 + seed % 3)) % columns,
                        );
                        (id, 1 + i64::from((seed + offset) % 3))
                    })
                    .collect();
                picked.sort_by_key(|&(id, _)| id);
                picked.dedup_by_key(|&mut (id, _)| id);
                let reach: i64 = picked
                    .iter()
                    .map(|&(id, value)| {
                        let bounds = engine.bounds(crate::bound::Target::Column(id)).unwrap();
                        value * bounds.lower().max(-1_000)
                    })
                    .sum();
                (fixture::terms(picked), row::Range::AtMost(reach + 1))
            })
            .collect()
    }

    // The counters as the appends one at a time leave them: all but the entries the factorisations
    // built and their eliminations read or wrote, which a batch counts as it did them, in its one
    // factorisation.
    fn appended(mut counters: crate::counter::Counters) -> crate::counter::Counters {
        counters.touched.linear.factor = 0;
        counters.touched.passes.eliminated = 0;
        counters
    }

    fn following(version: crate::model::row::Version, count: u32) -> crate::model::row::Version {
        (0..count).fold(version, |version, _| version.following())
    }

    fn bits(engine: &session::Session) -> Vec<u64> {
        engine
            .dual()
            .pricing()
            .weights()
            .values()
            .iter()
            .map(|weight| weight.to_bits())
            .collect()
    }

    // What an outcome says, its objective's bits and its bounds, and whether the budget stopped it.
    fn summary(outcome: solve::Outcome<'_>) -> (String, bool) {
        match outcome {
            solve::Outcome::Optimal(view) => {
                (format!("optimal {}", view.objective().to_bits()), false)
            }
            solve::Outcome::Infeasible(farkas) => {
                (format!("infeasible {:?}", farkas.margin()), false)
            }
            solve::Outcome::Cutoff(safe) => (format!("cutoff {safe:?}"), false),
            solve::Outcome::Unsolved(unsolved) => (
                format!("unsolved {unsolved:?}"),
                unsolved.cause == solve::Cause::Budget,
            ),
        }
    }

    // Both engines solved in chunks of a few pivots to the end, with the same counters but the
    // entries factorisations built, debt and outcome after every chunk.
    fn solve_alike(single: &mut session::Session, batch: &mut session::Session, case: &str) {
        for _ in 0..10_000 {
            let (ours, open) = summary(batch.solve(chunk(5)).unwrap());
            let (theirs, _) = summary(single.solve(chunk(5)).unwrap());
            assert_eq!(ours, theirs, "{case}");
            assert_eq!(
                appended(batch.counters()),
                appended(single.counters()),
                "{case}"
            );
            assert!(batch.dual().resumes_as(single.dual()), "{case}");
            assert!(
                batch.shared_basis().resumes_as(single.shared_basis()),
                "{case}"
            );
            if !open {
                return;
            }
        }
        panic!("{case}: no end");
    }

    // A batch charged as rows leaves the engine as `append_row` on each row in turn does: the same
    // ids, version, counters, debt, weights bit for bit, factor, running densities and basis to fall
    // back on, and every chunked solve after it takes the same pivots and counts the same work,
    // under each kind of weights and with hypersparse routes on and off.
    #[test]
    fn a_batch_charged_as_rows_is_the_appends_one_at_a_time() {
        let mut compared = 0;
        for instance in generator::committed() {
            for devex in [
                policy::Devex::Off,
                policy::Devex::Always,
                policy::Devex::Rows,
            ] {
                for hypersparsity in [policy::Hypersparsity::On, policy::Hypersparsity::Off] {
                    let settings = policy::SimplexPolicy {
                        hypersparsity,
                        pricing: policy::PricingPolicy {
                            devex,
                            ..policy::PricingPolicy::default()
                        },
                        ..policy::SimplexPolicy::default()
                    };
                    let model = Arc::new(fixture::model(&instance));
                    let mut single = session::Session::new(Arc::clone(&model), settings);
                    let mut batch = session::Session::new(model, settings);
                    for (salt, count) in [1, 2, 5, 17, 40].into_iter().enumerate() {
                        let case = format!("{} {devex:?} {hypersparsity:?} {count}", instance.name);
                        let salt = u32::try_from(salt).unwrap();
                        solve_alike(&mut single, &mut batch, &case);
                        let cuts = rows(&batch, count, salt);
                        let (ours, theirs) = (batch.version(), single.version());
                        let Ok(ids) = batch.append_rows(cuts.clone(), cut::Charge::Rows) else {
                            break;
                        };
                        let singles: Vec<row::Id> = cuts
                            .into_iter()
                            .map(|(terms, range)| single.append_row(terms, range).unwrap())
                            .collect();

                        assert_eq!(ids, singles, "{case}");
                        assert_eq!(batch.version(), following(ours, count), "{case}");
                        assert_eq!(single.version(), following(theirs, count), "{case}");
                        assert_eq!(
                            appended(batch.counters()),
                            appended(single.counters()),
                            "{case}"
                        );
                        assert!(
                            batch.counters().touched.linear.factor
                                <= single.counters().touched.linear.factor,
                            "{case}"
                        );
                        assert_eq!(batch.dual().debt(), single.dual().debt(), "{case}");
                        assert_eq!(bits(&batch), bits(&single), "{case}");
                        assert!(batch.dual().resumes_as(single.dual()), "{case}");
                        assert!(
                            batch.shared_basis().resumes_as(single.shared_basis()),
                            "{case}"
                        );
                        assert!(
                            batch.state().nonbasic() == single.state().nonbasic(),
                            "{case}"
                        );
                        compared += 1;
                    }
                    solve_alike(&mut single, &mut batch, &instance.name);
                }
            }
        }
        assert!(compared > 200, "{compared}");
    }

    // On a model with no rows the batch is the appends themselves.
    #[test]
    fn a_batch_charged_as_rows_on_no_rows_is_the_appends() {
        let mut builder = crate::model::builder::Builder::new();
        let columns: Vec<column::Id> = (0..4)
            .map(|_| builder.column(fixture::bounds(0, 3)).unwrap())
            .collect();
        let (builder, _) = builder
            .objective(fixture::terms(columns.iter().map(|&column| (column, -1))))
            .unwrap();
        let model = Arc::new(builder.build());
        let mut single =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let mut batch = session::Session::new(model, policy::SimplexPolicy::default());
        solve_alike(&mut single, &mut batch, "empty");
        let version = batch.version();
        let cuts: Vec<(term::Terms, row::Range)> = columns
            .windows(2)
            .map(|pair| {
                (
                    fixture::terms(pair.iter().map(|&column| (column, 1))),
                    row::Range::AtMost(4),
                )
            })
            .collect();

        let ids = batch.append_rows(cuts.clone(), cut::Charge::Rows).unwrap();
        for (terms, range) in cuts {
            let _ = single.append_row(terms, range).unwrap();
        }

        assert_eq!(ids.len(), 3);
        assert_eq!(batch.version(), following(version, 3));
        assert_eq!(batch.counters(), single.counters());
        assert!(batch.dual().resumes_as(single.dual()));
        assert!(batch.shared_basis().resumes_as(single.shared_basis()));
        solve_alike(&mut single, &mut batch, "empty");
    }

    // Charged as rows, the batch still moves the version once a row and refactorises once, while
    // counting a refactorisation a row.
    #[test]
    fn a_batch_charged_as_rows_counts_a_refactorisation_a_row() {
        let mut engine = super::choose_three();
        assert!(matches!(
            engine.solve(chunk(1_000)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let (version, cuts) = (engine.version(), engine.counters().rebuilds.routine.cut);
        let [first, second, third] = [0, 1, 2].map(column::Id::new);

        let _ = engine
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
                session::rowset::cut::Charge::Rows,
            )
            .unwrap();

        assert_eq!(engine.version(), following(version, 2));
        assert_eq!(engine.counters().rebuilds.routine.cut, cuts + 2);
    }

    // A batch whose factorisation is repaired: the first append's is, and every later one's is
    // clean. Everything is as the appends one at a time leave it, the nonbasic rows' upkeep
    // included: the rebuilds after the repair count the displaced structurals.
    #[test]
    fn a_repaired_batch_charged_as_rows_is_the_appends() {
        let mut compared = 0;
        for instance in generator::committed() {
            for count in [1, 3, 9] {
                let settings = policy::SimplexPolicy::default();
                let model = Arc::new(fixture::model(&instance));
                let mut single = session::Session::new(Arc::clone(&model), settings);
                let mut batch = session::Session::new(model, settings);
                solve_alike(&mut single, &mut batch, &instance.name);
                let cuts = rows(&batch, count, 0);
                for engine in [&mut single, &mut batch] {
                    engine
                        .shared_basis_mut()
                        .inverse_mut()
                        .inject(inverse::Fault {
                            singular: inverse::SingularFault { after: 0, count: 1 },
                            ..inverse::Fault::default()
                        });
                }
                let Ok(_) = batch.append_rows(cuts.clone(), cut::Charge::Rows) else {
                    continue;
                };
                for (terms, range) in cuts {
                    let _ = single.append_row(terms, range).unwrap();
                }

                let case = format!("{} {count}", instance.name);
                assert_eq!(single.counters().rebuilds.numerical.repaired, 1, "{case}");
                assert_eq!(
                    appended(batch.counters()),
                    appended(single.counters()),
                    "{case}"
                );
                assert!(
                    batch.counters().touched.linear.factor
                        <= single.counters().touched.linear.factor,
                    "{case}"
                );
                assert_eq!(bits(&batch), bits(&single), "{case}");
                assert!(batch.dual().resumes_as(single.dual()), "{case}");
                compared += 1;
            }
        }
        assert!(compared > 20, "{compared}");
    }
}

pub(super) mod kept {
    use std::sync::Arc;

    use crate::basis::inverse;
    use crate::index::Key as _;
    use crate::model::{
        column, row, {fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, basis};
    use crate::state::domain::nonbasic;
    use crate::{bound, counter, slot, solve};

    const BUDGET: solve::Budget = solve::Budget::new(solve::Pivots::new(100_000));

    fn optimum(engine: &mut session::Session) -> f64 {
        let request = solve::Request {
            budget: BUDGET,
            cutoff: None,
            bound: solve::Bound::Each,
        };
        match engine.solve(request).unwrap() {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    // Every row of the scaled matrix against the partition: a kept row holds exactly its nonbasic
    // entries with their scaled values, another none, and the whole equals one refilled afresh from
    // the partition, what each slot holds included. PRICE reads a kept row's entries and adds them in
    // the order of ρ_r's rows, so with these equal it gives α_r the full row would.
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
        fresh.refill(state.partition()).unwrap();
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
    // basic set changes other than a pivot replaces the kept rows wholesale: a branch's solve and its
    // undo, a resume, a loaded basis, an appended dense row (which rescales), a deactivated and
    // reactivated row, a rebuilt engine, and a repaired factorisation. After each the kept rows still
    // match the partition.
    #[test]
    fn the_kept_rows_follow_every_change_to_the_basic_set() {
        let (model, columns) = super::faults::covering();
        let mut engine =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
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
        let (model, _) = super::faults::covering();
        let mut solved =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let expected = optimum(&mut solved);
        let snapshot = solved.basis(basis::Weights::Keep);
        let mut engine = session::Session::new(model, policy::SimplexPolicy::default());
        engine
            .shared_basis_mut()
            .inverse_mut()
            .inject(inverse::Fault {
                singular: inverse::SingularFault { after: 0, count: 1 },
                ..inverse::Fault::default()
            });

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
                (bounds.lower() < bounds.upper()).then_some((
                    column,
                    bounds.lower(),
                    bounds.upper(),
                ))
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
            for ((eager, stopped, read), (deferred, kept, evaluated)) in eager.iter().zip(&deferred)
            {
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
}

pub(super) mod rebuilt {
    use std::sync::Arc;

    use crate::dual::iteration;
    use crate::index::Key as _;
    use crate::model::{
        column, row, {builder, fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, basis};
    use crate::{slot, solve};

    // Unit checks of the weighted rebuild and of given snapshot weights, because only the crate sees the weights and their provenance.

    pub(super) const INSTANCES: [&str; 4] = [
        "stress-15x25-p10-s1",
        "stress-50x100-p10-s1",
        "share-50x100-p20-s1-reachable",
        "scenario-50x100-distinct",
    ];

    pub(super) fn solved(
        model: Arc<crate::model::Model>,
        settings: policy::SimplexPolicy,
    ) -> session::Session {
        let mut engine = session::Session::new(model, settings);
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(1_000_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        engine
    }

    // Solved to half the pivots its optimum takes, at least one.
    pub(super) fn stopped(
        model: Arc<crate::model::Model>,
        settings: policy::SimplexPolicy,
    ) -> session::Session {
        let pivots = solved(Arc::clone(&model), settings).counters().pivots;
        let mut engine = session::Session::new(model, settings);
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(
                u32::try_from(pivots / 2).unwrap().max(1),
            )),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let _ = engine.solve(request).unwrap();
        engine
    }

    pub(super) fn committed(name: &str) -> Arc<crate::model::Model> {
        let instance = generator::committed()
            .into_iter()
            .find(|instance| instance.name == name)
            .unwrap();
        Arc::new(fixture::model(&instance))
    }

    // Every `stride`-th row whose logical is basic.
    pub(super) fn basic_rows(engine: &session::Session, stride: usize) -> Vec<row::Id> {
        let structurals = engine.model().columns();
        engine
            .state()
            .partition()
            .positions()
            .filter_map(|(_, var)| u32::try_from(var.slot()).ok()?.checked_sub(structurals))
            .map(row::Id::new)
            .step_by(stride)
            .collect()
    }

    // The weights of the basics that stay, in variable order.
    fn kept_weights(engine: &session::Session, drop: &[row::Id]) -> Vec<f64> {
        let structurals = engine.model().columns();
        let mut kept: Vec<(slot::Var, f64)> = engine
            .state()
            .partition()
            .positions()
            .map(|(_, var)| var)
            .zip(engine.dual().pricing().weights().values().iter().copied())
            .filter(|&(var, _)| {
                u32::try_from(var.slot())
                    .ok()
                    .and_then(|slot| slot.checked_sub(structurals))
                    .is_none_or(|row| !drop.contains(&row::Id::new(row)))
            })
            .collect();
        kept.sort_by_key(|&(var, _)| var);
        kept.into_iter().map(|(_, weight)| weight).collect()
    }

    fn weights(rebuilt: &mut session::basis::rebuilt::Rebuilt) -> Vec<f64> {
        rebuilt
            .engine()
            .dual()
            .pricing()
            .weights()
            .values()
            .to_vec()
    }

    fn provenance(
        rebuilt: &mut session::basis::rebuilt::Rebuilt,
    ) -> crate::dual::devex_weight::Provenance {
        rebuilt.engine().dual().pricing().weights().provenance()
    }

    pub(super) fn owed(works: impl IntoIterator<Item = iteration::Work>) -> iteration::Debt {
        let mut debt = iteration::Debt::default();
        for work in works {
            debt.owe(work);
        }
        debt
    }

    fn objective(engine: &mut session::Session) -> f64 {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    // Dropping rows whose logicals are basic leaves each kept row of B⁻¹ as it was, so the kept
    // weights carry bit for bit and stay exact, at an optimum and halfway to it: they match the exact
    // norms that a rebuild without them recomputes, the weighted rebuild owes only its
    // refactorisation, and both reach the same optimum.
    #[test]
    fn a_weighted_rebuild_carries_the_kept_weights_bit_for_bit() {
        for (name, halfway) in INSTANCES
            .iter()
            .flat_map(|&name| [(name, false), (name, true)])
        {
            let settings = policy::SimplexPolicy::default();
            let engine = if halfway {
                stopped(committed(name), settings)
            } else {
                solved(committed(name), settings)
            };
            for stride in [1, 2, 5] {
                let drop = basic_rows(&engine, stride);
                assert!(!drop.is_empty(), "{name}");
                let expected = kept_weights(&engine, &drop);
                let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
                let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
                let rows = kept.engine().model().rows();

                assert_eq!(kept.engine().counters().rebuilds.routine.load, 1, "{name}");
                assert_eq!(weights(&mut kept), expected, "{name} {stride}");
                assert_eq!(
                    provenance(&mut kept),
                    crate::dual::devex_weight::Provenance::Exact,
                    "{name}"
                );
                assert_eq!(
                    kept.engine().dual().debt(),
                    owed([iteration::Work::refactor(rows)])
                );
                assert_eq!(
                    dropped.engine().dual().debt(),
                    owed([
                        iteration::Work::refactor(rows),
                        iteration::Work::reweigh(rows)
                    ])
                );
                for (position, (ours, exact)) in weights(&mut kept)
                    .iter()
                    .zip(weights(&mut dropped))
                    .enumerate()
                {
                    assert!(
                        (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                        "{name} {stride} position {position}: {ours} against {exact}"
                    );
                }

                let ours = objective(kept.engine());
                let theirs = objective(dropped.engine());
                assert!(
                    (ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
                    "{name}"
                );
            }
        }
    }

    // Reference weights, and weights a recall has left due to be weighed afresh, are no norms. On a
    // basis of at most the recompute limit's rows none carry, and the load weighs every position
    // exactly, as a rebuild without weights does: the two rebuilds hold the same exact weights.
    #[test]
    fn weights_that_are_no_norms_are_weighed_afresh_on_a_small_basis() {
        let model = committed("stress-15x25-p10-s1");
        let devex = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Always,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut recalled = solved(Arc::clone(&model), policy::SimplexPolicy::default());
        recalled.engines.dual_mut().pricing_mut().recall();
        for engine in [stopped(Arc::clone(&model), devex), recalled] {
            assert_ne!(
                (
                    engine.dual().pricing().weights().provenance(),
                    engine.dual().pricing().weights().pending()
                ),
                (
                    crate::dual::devex_weight::Provenance::Exact,
                    crate::dual::devex_weight::Pending::Nothing
                )
            );
            let drop = basic_rows(&engine, 2);
            let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
            assert!(
                policy::estimated_dse_init_work(
                    kept.engine().state().partition().rows(),
                    kept.engine().shared_basis().inverse().factor_nonzeros(),
                ) <= policy::DSE_INIT_WORK_BUDGET
            );
            assert_eq!(kept.engine().counters().rebuilds.routine.load, 1);
            assert_eq!(
                provenance(&mut kept),
                crate::dual::devex_weight::Provenance::Exact
            );
            assert_eq!(weights(&mut kept), weights(&mut dropped));
            assert_eq!(kept.engine().dual().debt(), dropped.engine().dual().debt());
            let ours = objective(kept.engine());
            let theirs = objective(dropped.engine());
            assert!((ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()));
        }
    }

    // Banded chain whose LU factor exceeds `DSE_INIT_WORK_BUDGET` without carried weights.
    fn chain() -> Arc<crate::model::Model> {
        let rows = 2_400_u32;
        let width = 16_usize;
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = (0..rows + width as u32)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        for start in 0..rows as usize {
            builder
                .row(
                    fixture::terms(
                        columns
                            .get(start..start + width)
                            .unwrap()
                            .iter()
                            .map(|&column| (column, 1)),
                    ),
                    row::Range::AtLeast(1),
                )
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(columns.iter().map(|&column| (column, 1))))
            .unwrap();
        Arc::new(builder.build())
    }

    // Rows dropped from the chain so that factor nonzeros exceed the initial reweigh work budget:
    // without carried weights the rebuilt engine prices with the slack basis's, while the weighted
    // rebuild keeps the solve's, still exact, and Devex reference weights with their values as
    // unweighed ones, which steer CHUZR and are never shown.
    #[test]
    fn above_the_recompute_limit_only_a_weighted_rebuild_keeps_the_weights() {
        let model = chain();
        let dse = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let devex = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Always,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        for (settings, carried) in [
            (dse, crate::dual::devex_weight::Provenance::Exact),
            (devex, crate::dual::devex_weight::Provenance::Unweighed),
        ] {
            let engine = solved(Arc::clone(&model), settings);
            let drop = basic_rows(&engine, 1);
            assert!(drop.len() > 10);

            let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
            assert!(
                policy::estimated_dse_init_work(
                    kept.engine().state().partition().rows(),
                    kept.engine().shared_basis().inverse().factor_nonzeros(),
                ) > policy::DSE_INIT_WORK_BUDGET
            );
            assert_eq!(weights(&mut kept), kept_weights(&engine, &drop));
            if carried == crate::dual::devex_weight::Provenance::Exact {
                assert!(weights(&mut kept).iter().any(|&weight| weight != 1.0));
            }
            assert_eq!(provenance(&mut kept), carried);
            assert!(weights(&mut dropped).iter().all(|&weight| weight == 1.0));
            assert_eq!(
                provenance(&mut dropped),
                crate::dual::devex_weight::Provenance::Unweighed
            );
            let ours = objective(kept.engine());
            let theirs = objective(dropped.engine());
            assert!((ours - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()));
        }
    }

    // Given weights load where the statuses place their basics, as unweighed weights, and a count
    // other than the rows, or a value outside the floor-to-ceiling range, is refused.
    #[test]
    fn a_snapshot_with_given_weights_loads_them_as_unweighed() {
        let model = committed("stress-15x25-p10-s1");
        let engine = solved(Arc::clone(&model), policy::SimplexPolicy::default());
        let statuses: Vec<basis::Status> = engine
            .state()
            .partition()
            .statuses()
            .map(|(_, status)| basis::Status::from(status))
            .collect();
        let given = kept_weights(&engine, &[]);
        let rows = model.rows();

        let snapshot =
            basis::Snapshot::from_statuses_and_weights(&model, &statuses, &given).unwrap();
        let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        other.load(&snapshot).unwrap();
        assert_eq!(other.dual().pricing().weights().values(), given.as_slice());
        assert_eq!(
            other.dual().pricing().weights().provenance(),
            crate::dual::devex_weight::Provenance::Unweighed
        );
        assert_eq!(other.dual().debt(), owed([iteration::Work::refactor(rows)]));
        assert_eq!(
            snapshot.weights().unwrap().weights(),
            engine
                .basis(basis::Weights::Keep)
                .weights()
                .unwrap()
                .weights()
        );

        let short = given.get(1..).unwrap();
        assert_eq!(
            basis::Snapshot::from_statuses_and_weights(&model, &statuses, short),
            Err(basis::Error::Weights {
                given: u64::from(rows) - 1,
                rows
            })
        );
        for bad in [
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            1e-300,
            policy::DSE_WEIGHT_FLOOR / 2.0,
            f64::MAX,
        ] {
            let mut weights = given.clone();
            *weights.get_mut(3).unwrap() = bad;
            assert_eq!(
                basis::Snapshot::from_statuses_and_weights(&model, &statuses, &weights),
                Err(basis::Error::Weight { at: 3 })
            );
        }
        assert!(matches!(
            basis::Snapshot::from_statuses_and_weights(&model, statuses.get(1..).unwrap(), &given),
            Err(basis::Error::Statuses { .. })
        ));
    }

    // Unit checks of the repaired rebuild, because only the crate sees the factor's repairs, the weights and their provenance.

    // Every `stride`-th row whose logical is nonbasic.

    fn nonbasic_rows(engine: &session::Session, stride: usize) -> Vec<row::Id> {
        let basic = basic_rows(engine, 1);
        (0..engine.model().rows())
            .map(row::Id::new)
            .filter(|row| !basic.contains(row))
            .step_by(stride)
            .collect()
    }

    fn statuses(rebuilt: &mut session::basis::rebuilt::Rebuilt) -> Vec<basis::Status> {
        rebuilt
            .engine()
            .state()
            .partition()
            .statuses()
            .map(|(_, status)| basis::Status::from(status))
            .collect()
    }

    fn solve(engine: &mut session::Session) -> (f64, u64) {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => (view.objective(), engine.counters().pivots),
            other => panic!("{other:?}"),
        }
    }

    // A dropped row whose logical is nonbasic takes one basic out of the basis, alike with and
    // without the kept weights: the rest loads without a factor repair, the kept weights are exact
    // and match the norms a rebuild without them weighs afresh, and both reach the optimum of an
    // engine built on the kept rows from the slack basis, on the four instances at the optimum and
    // halfway to it, with every, every second and every fifth nonbasic logical dropped beside every
    // third basic one. Taken together the repaired starts take no more pivots than the slack ones.
    #[test]
    fn a_dropped_nonbasic_logical_takes_one_basic_out_alike_under_both_weights() {
        let (mut repaired, mut slack, mut runs) = (0, 0, Vec::new());
        for (name, halfway) in INSTANCES
            .iter()
            .flat_map(|&name| [(name, false), (name, true)])
        {
            let settings = policy::SimplexPolicy::default();
            let engine = if halfway {
                stopped(committed(name), settings)
            } else {
                solved(committed(name), settings)
            };
            for stride in [1, 2, 5] {
                let nonbasic = nonbasic_rows(&engine, stride);
                assert!(!nonbasic.is_empty(), "{name}");
                let mut drop = nonbasic.clone();
                drop.extend(basic_rows(&engine, 3));
                let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
                let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
                let removed = u32::try_from(nonbasic.len()).unwrap();

                for rebuilt in [&mut kept, &mut dropped] {
                    assert_eq!(
                        rebuilt.start(),
                        session::basis::rebuilt::Start::Repaired { removed },
                        "{name} {stride}"
                    );
                    let counters = rebuilt.engine().counters();
                    assert_eq!(counters.rebuilds.routine.load, 1, "{name} {stride}");
                    assert_eq!(counters.rebuilds.numerical.repaired, 0, "{name} {stride}");
                    assert!(counters.touched.linear.ftran > 0, "{name} {stride}");
                }
                assert_eq!(statuses(&mut kept), statuses(&mut dropped), "{name}");
                assert_eq!(
                    kept.engine().dual().pricing().weights().provenance(),
                    crate::dual::devex_weight::Provenance::Exact
                );
                let exact = dropped
                    .engine()
                    .dual()
                    .pricing()
                    .weights()
                    .values()
                    .to_vec();
                let ours = kept.engine().dual().pricing().weights().values().to_vec();
                for (position, (ours, exact)) in ours.iter().zip(&exact).enumerate() {
                    assert!(
                        (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                        "{name} {stride} position {position}: {ours} against {exact}"
                    );
                }

                let model = Arc::new(kept.engine().model().clone());
                let mut cold = session::Session::new(model, settings);
                let (theirs, cold_pivots) = solve(&mut cold);
                for rebuilt in [&mut kept, &mut dropped] {
                    let (objective, pivots) = solve(rebuilt.engine());
                    assert!(
                        (objective - theirs).abs() <= 1e-9 * (1.0 + theirs.abs()),
                        "{name} {stride}: {objective} against {theirs}"
                    );
                    repaired += pivots;
                    runs.push(format!(
                        "{name} {halfway} {stride}: {pivots} against {cold_pivots}"
                    ));
                }
                slack += 2 * cold_pivots;
            }
        }
        assert!(
            !runs.is_empty() && repaired <= slack,
            "{repaired} pivots from the repaired bases, {slack} from the slack basis: {runs:#?}"
        );
    }

    // Only the positions whose rows of B⁻¹ the repair changed are weighed afresh: a weighted repaired
    // rebuild owes its refactorisation and fewer weighings than the rows, where one without weights
    // weighs every row.
    #[test]
    fn a_repaired_rebuild_weighs_only_the_rows_it_changed() {
        for &name in &INSTANCES {
            let engine = solved(committed(name), policy::SimplexPolicy::default());
            let drop = nonbasic_rows(&engine, 5);
            let mut kept = engine.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = engine.rebuild(&drop, basis::Weights::Drop).unwrap();
            let rows = kept.engine().model().rows();
            assert_eq!(
                dropped.engine().dual().debt(),
                owed([
                    iteration::Work::refactor(rows),
                    iteration::Work::reweigh(rows)
                ])
            );
            let debt = kept.engine().dual().debt();
            let weighed = (0..rows).find(|&count| {
                debt == owed([
                    iteration::Work::refactor(rows),
                    iteration::Work::reweigh(count),
                ])
            });
            assert!(weighed.is_some(), "{name}: {debt:?}");
        }
    }
}

pub(super) mod warm {
    use std::sync::Arc;

    use milp_exact::value;

    use crate::basis::{self as shared_basis, maintenance as trust};
    use crate::model::{
        column, objective, row, {builder, fixture},
    };
    use crate::policy;
    use crate::session::{self, basis, basis::hold, trail};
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

        let engine =
            session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
        (engine, columns)
    }

    fn objective(engine: &mut session::Session) -> f64 {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => view.objective(),
            other => panic!("{other:?}"),
        }
    }

    fn dual_feasible(engine: &session::Session) -> bool {
        let state = engine.state();

        state
            .price()
            .ensure_feasible(state.partition(), state.domain(), policy::DUAL_FEASIBILITY)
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
        assert!(engine.state().price().reduced(x0).unwrap() < -policy::DUAL_FEASIBILITY);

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
            mine.load(&theirs.basis(basis::Weights::Keep)),
            Err(basis::Error::Foreign)
        );
    }

    #[test]
    fn resume_restores_the_held_iterate_bitwise() {
        let mut engine = super::choose_three();
        objective(&mut engine);
        let held = (
            engine.state.clone(),
            engine.basis.clone(),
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

        assert_eq!(&engine.state, &held.0);
        assert!(engine.basis.resumes_as(&held.1));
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
        let snapshot = engine.basis(basis::Weights::Drop);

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
                .basis(basis::Weights::Drop)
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
        let snapshot = engine.basis(basis::Weights::Drop);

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
        fresh.activate(engine.state.costs().objective()).unwrap();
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
                    engine.state.partition().is_basic(var).unwrap()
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
            assert_eq!(engine.state.moved().tracking(), primal::Tracking::Tracked);
            assert!(!engine.state.moved().has_nonbasics());

            let before = engine.counters();
            engine
                .engines
                .dual_mut()
                .begin(&mut engine.basis, BUDGET.pivots, None);
            engine
                .engines
                .dual_mut()
                .start(
                    &mut engine.basis,
                    &mut engine.state,
                    engine.spec.problem.scaling(),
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
        assert_eq!(engine.state.moved().tracking(), primal::Tracking::Tracked);
        assert!(engine.state.moved().has_nonbasics());

        engine.undo(mark).unwrap();
        assert_eq!(engine.state.moved().tracking(), primal::Tracking::Tracked);
        assert!(engine.state.moved().is_empty());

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
        let mut forced =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());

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
            .filter(|&column| warm.state.primal().value(slot::Var::from(column)).unwrap() > 0.5)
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
            .filter(|&var| !engine.state.partition().is_basic(var).unwrap())
            .take(4)
            .collect();
        assert_eq!(nonbasics.len(), 4);
        for (step, &var) in nonbasics.iter().enumerate() {
            let sign = match engine.state.partition().status(var).unwrap() {
                partition::Status::Lower => 1.0,
                partition::Status::Upper => -1.0,
                partition::Status::Basic(_) => unreachable!(),
            };
            engine
                .state
                .perturb(var, sign * 1e-6 * (step as f64 + 1.0))
                .unwrap();
        }

        let y_before = engine.state.price().y().clone();
        let before = engine.counters();
        assert_eq!(
            engine
                .basis
                .restore_carried(&mut engine.state, engine.spec.problem.scaling())
                .unwrap(),
            shared_basis::Restored::Carried
        );
        assert_eq!(engine.state.price().y(), &y_before);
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
            .filter(|&var| !engine.state.partition().is_basic(var).unwrap())
            .take(5)
            .collect();
        for &var in &nonbasics {
            engine.state.perturb(var, 1e-6).unwrap();
        }
        let basic = columns
            .iter()
            .map(|&column| slot::Var::from(column))
            .find(|&var| engine.state.partition().is_basic(var).unwrap())
            .unwrap();
        engine.state.perturb(basic, 1e-5).unwrap();
        let snapshot_state = engine.state.clone();
        let before = engine.counters();
        assert_eq!(
            engine
                .basis
                .restore_carried(&mut engine.state, engine.spec.problem.scaling())
                .unwrap(),
            shared_basis::Restored::Fallback
        );
        assert_eq!(engine.state, snapshot_state);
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
        let _ = engine.state.rescale_costs(0);
        engine
            .engines
            .dual_mut()
            .reprice(
                &mut engine.basis,
                &mut engine.state,
                engine.spec.problem.scaling(),
            )
            .unwrap();

        let var = slot::Var::from(wide);
        assert!(!engine.state.partition().is_basic(var).unwrap());
        let original_d = engine.state.price().reduced(var).unwrap();

        // Shift +1e-6, -1e-6, +1e-6: absorbed into `working == base`, and listed once.
        engine.state.set_reduced(var, -1e-6).unwrap();
        let _ = engine.state.shift_to_zero(var).unwrap();
        engine.state.set_reduced(var, 1e-6).unwrap();
        let _ = engine.state.shift_to_zero(var).unwrap();
        engine.state.set_reduced(var, -1e-6).unwrap();
        let _ = engine.state.shift_to_zero(var).unwrap();
        assert_eq!(engine.state.costs().altered_count(), 1);

        // Simulate a mid-solve `Recompute::duals` reading `working` (which absorbed the 1e-6 shift).
        engine
            .basis
            .reprice(&mut engine.state, engine.spec.problem.scaling())
            .unwrap();
        assert_eq!(
            engine.state.price().reduced(var).unwrap().to_bits(),
            original_d.to_bits()
        );

        let mut reference_state = engine.state.clone();
        let mut reference_basis = engine.shared_basis().clone();
        reference_state.restore_costs();
        reference_basis
            .reprice(&mut reference_state, engine.spec.problem.scaling())
            .unwrap();

        assert_eq!(
            engine
                .basis
                .restore_carried(&mut engine.state, engine.spec.problem.scaling())
                .unwrap(),
            shared_basis::Restored::Carried
        );
        assert_eq!(
            engine.state.price().reduced(var).unwrap().to_bits(),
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
        engine
            .engines
            .dual_mut()
            .begin(&mut engine.basis, BUDGET.pivots, None);
        engine
            .engines
            .dual_mut()
            .start(
                &mut engine.basis,
                &mut engine.state,
                engine.spec.problem.scaling(),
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
        let snap = engine.basis(basis::Weights::Keep);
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
            .find(|&var| !engine.state.partition().is_basic(var).unwrap())
            .unwrap();
        let sign = match engine.state.partition().status(nonbasic).unwrap() {
            partition::Status::Lower => 1.0,
            partition::Status::Upper => -1.0,
            partition::Status::Basic(_) => unreachable!(),
        };
        let basic = columns
            .iter()
            .copied()
            .find(|&column| {
                engine
                    .state
                    .partition()
                    .is_basic(slot::Var::from(column))
                    .unwrap()
            })
            .unwrap();
        let _ = engine.tighten(basic, bound::Side::Upper, 0).unwrap();
        engine.state.perturb(nonbasic, sign * 1e-6).unwrap();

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
            let negated =
                || fixture::terms(columns.iter().copied().zip(QUALITY.map(|value| -value)));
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
                assert_eq!(view.objective(), 3.0);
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
}

pub(super) mod whole_weights {
    use std::sync::Arc;

    use super::rebuilt;
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::index::Key as _;
    use crate::model::{
        column, row, {builder, fixture, generator},
    };
    use crate::policy;
    use crate::session::{self, basis, driver};
    use crate::{bound, solve};

    // Unit checks that a weighted rebuild keeping every row takes the old engine's pivots, and that a weighted rebuild dropping rows keeps the old factor's schedule, because only the crate sees the whole iterate, dual and factor policy to compare.

    fn devex() -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Always,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    fn amortised() -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            refactor: policy::RefactorPolicy {
                trigger: policy::RefactorTrigger::Amortised,
                ..policy::RefactorPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    fn sparse() -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            hypersparsity: policy::Hypersparsity::Off,
            ..policy::SimplexPolicy::default()
        }
    }

    // The widest column held to its lower bound by an appended row, as a cut would.
    fn cut(engine: &mut session::Session) {
        let widest = (0..engine.model().columns())
            .map(column::Id::new)
            .max_by_key(|&column| {
                let bounds = engine.bounds(bound::Target::Column(column)).unwrap();
                (
                    bounds.upper() - bounds.lower(),
                    std::cmp::Reverse(column.get()),
                )
            })
            .unwrap();
        let lower = engine
            .bounds(bound::Target::Column(widest))
            .unwrap()
            .lower();
        let _ = engine
            .append_row(fixture::terms([(widest, 1)]), row::Range::AtMost(lower))
            .unwrap();
    }

    fn made(
        name: &str,
        settings: policy::SimplexPolicy,
        halfway: bool,
        cuts: bool,
    ) -> session::Session {
        let mut engine = if halfway {
            rebuilt::stopped(super::rebuilt::committed(name), settings)
        } else {
            rebuilt::solved(super::rebuilt::committed(name), settings)
        };
        if cuts {
            cut(&mut engine);
        }
        engine
    }

    // One more pivot of a solve, which continues a budget stop: how it ended, by kind and value.
    fn chunk(engine: &mut session::Session) -> String {
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(1)),
            ..super::request(None)
        };
        match engine.solve(request).unwrap() {
            solve::Outcome::Optimal(view) => format!("optimal {:x}", view.objective().to_bits()),
            solve::Outcome::Unsolved(unsolved) => format!(
                "{:?} {:?}",
                unsolved.cause,
                unsolved.bound.map(|bound| bound.value())
            ),
            solve::Outcome::Infeasible(_) => "infeasible".to_owned(),
            solve::Outcome::Cutoff(_) => "cutoff".to_owned(),
        }
    }

    fn ended(engine: &mut session::Session) -> String {
        match engine.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(view) => format!("optimal {:x}", view.objective().to_bits()),
            other => format!("{other:?}"),
        }
    }

    // Every part a solve reads or writes, bit for bit.
    fn same(ours: &session::Session, theirs: &session::Session, at: &str) {
        assert!(ours.state == theirs.state, "{at}: the iterates differ");
        assert!(ours.dual() == theirs.dual(), "{at}: the duals differ");
    }

    // The upper bound of the `step`-th column halved toward its lower one, on both engines alike.
    fn narrow(old: &mut session::Session, new: &mut session::Session, step: u32) {
        let column = column::Id::new((step * 7 + 1) % old.model().columns());
        let bounds = old.bounds(bound::Target::Column(column)).unwrap();
        let upper = bounds.lower() + (bounds.upper() - bounds.lower()) / 2;
        assert_eq!(
            old.tighten(column, bound::Side::Upper, upper),
            new.tighten(column, bound::Side::Upper, upper)
        );
    }

    // A rebuild that keeps every row under `Keep` loads nothing, owes what the old engine owed and
    // keeps its last ending and continuation. At an optimum it re-solves in no pivots, and at a
    // budget stop it continues the stopped solve as the old engine does; then, through tightenings,
    // a mark and its undo, it
    // takes the old engine's pivots and ends where the old one does, with every part of the iterate
    // and the dual bit for bit the old one's: halfway to the optimum and at it, after an appended
    // row, under steepest edge, Devex weights, the amortised trigger and without hypersparsity.
    #[test]
    fn a_rebuild_that_keeps_every_row_takes_the_old_engines_pivots() {
        let (mut runs, mut pivoted, mut continued) = (0, 0, 0);
        for name in rebuilt::INSTANCES {
            for settings in [
                policy::SimplexPolicy::default(),
                devex(),
                amortised(),
                sparse(),
            ] {
                for (halfway, cuts) in [(false, false), (true, false), (false, true), (true, true)]
                {
                    let at = format!("{name} {halfway} {cuts}");
                    let mut old = made(name, settings, halfway, cuts);
                    let twin = made(name, settings, halfway, cuts);
                    same(&old, &twin, &at);
                    let (mut new, renumbering) = twin
                        .rebuild(&[], basis::Weights::Keep)
                        .unwrap()
                        .into_parts();
                    for row in (0..old.model().rows()).map(row::Id::new) {
                        assert_eq!(renumbering.get(row), Some(row), "{at}");
                    }
                    assert_eq!(new.counters().rebuilds.routine.load, 0, "{at}");
                    assert_eq!(new.dual().debt(), old.dual().debt(), "{at}");
                    // The last ending and a budget stop's continuation carry: the same reads answer,
                    // and the next solve continues where the old engine's would.
                    assert_eq!(new.continuation(), old.continuation(), "{at}");
                    assert_eq!(new.tableau().is_some(), old.tableau().is_some(), "{at}");
                    assert_eq!(new.iterate().is_some(), old.iterate().is_some(), "{at}");
                    let bounds = (new.bound().unwrap(), old.bound().unwrap());
                    assert_eq!(
                        bounds.0.map(|bound| bound.value()),
                        bounds.1.map(|bound| bound.value()),
                        "{at}"
                    );
                    continued +=
                        usize::from(new.continuation() == driver::Continuation::Continuing);

                    if halfway {
                        let pivots = (old.counters().pivots, new.counters().pivots);
                        assert_eq!(chunk(&mut new), chunk(&mut old), "{at} continued");
                        assert_eq!(
                            new.counters().pivots - pivots.1,
                            old.counters().pivots - pivots.0,
                            "{at} continued"
                        );
                        assert_eq!(new.continuation(), old.continuation(), "{at} continued");
                        same(&old, &new, &format!("{at} continued"));
                    }
                    if !halfway && !cuts {
                        let pivots = old.counters().pivots;
                        assert_eq!(ended(&mut new), ended(&mut old), "{at}");
                        assert_eq!(new.counters().pivots, 0, "{at}");
                        assert_eq!(old.counters().pivots, pivots, "{at}");
                        same(&old, &new, &at);
                    }
                    let (first, mark) = (old.mark(), new.mark());
                    for step in 0..3 {
                        let pivots = (old.counters().pivots, new.counters().pivots);
                        narrow(&mut old, &mut new, step);
                        assert_eq!(ended(&mut new), ended(&mut old), "{at} {step}");
                        assert_eq!(
                            new.counters().pivots - pivots.1,
                            old.counters().pivots - pivots.0,
                            "{at} {step}"
                        );
                        same(&old, &new, &format!("{at} {step}"));
                        pivoted += usize::from(new.counters().pivots > pivots.1);
                    }
                    old.undo(first).unwrap();
                    new.undo(mark).unwrap();
                    assert_eq!(ended(&mut new), ended(&mut old), "{at} undone");
                    same(&old, &new, &format!("{at} undone"));
                    runs += 1;
                }
            }
        }
        assert_eq!(runs, rebuilt::INSTANCES.len() * 16);
        assert!(pivoted >= runs, "{pivoted} of {runs} runs' steps pivoted");
        assert!(continued > 0, "no rebuild continued a stopped solve");
    }

    // The old engine's boxes come along: a rebuild that keeps every row starts from them, where a
    // rebuild without weights starts from the model's.
    #[test]
    fn a_rebuild_that_keeps_every_row_keeps_the_boxes() {
        let mut old = rebuilt::solved(
            super::rebuilt::committed("stress-15x25-p10-s1"),
            policy::SimplexPolicy::default(),
        );
        let column = column::Id::new(3);
        let bounds = old.bounds(bound::Target::Column(column)).unwrap();
        let _ = old
            .tighten(column, bound::Side::Lower, bounds.upper())
            .unwrap();
        let narrowed = old.bounds(bound::Target::Column(column)).unwrap();
        assert_ne!(narrowed, bounds);

        let mut kept = old.rebuild(&[], basis::Weights::Keep).unwrap();
        let mut dropped = old.rebuild(&[], basis::Weights::Drop).unwrap();
        assert_eq!(
            kept.engine().bounds(bound::Target::Column(column)),
            Some(narrowed)
        );
        assert_eq!(
            dropped.engine().bounds(bound::Target::Column(column)),
            Some(bounds)
        );
        assert_eq!(dropped.engine().counters().rebuilds.routine.load, 1);
    }

    fn owed(works: impl IntoIterator<Item = iteration::Work>) -> iteration::Debt {
        let mut debt = iteration::Debt::default();
        for work in works {
            debt.owe(work);
        }
        debt
    }

    // A weighted rebuild that drops rows refactorises, but keeps the old factor's schedule, a
    // forced update limit included, and adds what the old engine owed to its own load; one without
    // weights starts the schedule afresh, as before.
    #[test]
    fn a_weighted_rebuild_that_drops_rows_keeps_the_factor_schedule() {
        for name in rebuilt::INSTANCES {
            let mut old = rebuilt::stopped(
                super::rebuilt::committed(name),
                policy::SimplexPolicy::default(),
            );
            old.shared_basis_mut()
                .inverse_mut()
                .force_update_limit(policy::UPDATE_LIMIT_MIN);
            let snapshot = old.basis(basis::Weights::Keep);
            old.load(&snapshot).unwrap();
            let owing = old.dual().debt();
            assert_ne!(owing, iteration::Debt::default(), "{name}");
            let drop = rebuilt::basic_rows(&old, 3);
            assert!(!drop.is_empty(), "{name}");

            let mut kept = old.rebuild(&drop, basis::Weights::Keep).unwrap();
            let mut dropped = old.rebuild(&drop, basis::Weights::Drop).unwrap();
            let rows = kept.engine().model().rows();
            assert_eq!(kept.engine().counters().rebuilds.routine.load, 1, "{name}");
            let mut expected = owing;
            expected.owe(iteration::Work::refactor(rows));
            assert_eq!(kept.engine().dual().debt(), expected, "{name}");
            assert_eq!(
                dropped.engine().dual().debt(),
                owed([
                    iteration::Work::refactor(rows),
                    iteration::Work::reweigh(rows)
                ]),
                "{name}"
            );
            let limit = |rebuilt: &mut session::basis::rebuilt::Rebuilt| {
                rebuilt.engine().shared_basis_mut().inverse_mut().ladder().2
            };
            assert_eq!(limit(&mut kept), policy::UPDATE_LIMIT_MIN, "{name}");
            assert_ne!(limit(&mut dropped), policy::UPDATE_LIMIT_MIN, "{name}");
            // The forced limit holds through the next solve's start, as on the old engine.
            let _ = kept.engine().solve(super::request(None)).unwrap();
            assert_eq!(limit(&mut kept), policy::UPDATE_LIMIT_MIN, "{name}");
        }
    }

    fn outcome_summary(outcome: solve::Outcome<'_>) -> (bool, String) {
        match outcome {
            solve::Outcome::Optimal(view) => {
                (false, format!("optimal {:x}", view.objective().to_bits()))
            }
            solve::Outcome::Unsolved(unsolved) => (true, format!("unsolved {:?}", unsolved.cause)),
            solve::Outcome::Infeasible(_) => (false, "infeasible".to_owned()),
            solve::Outcome::Cutoff(_) => (false, "cutoff".to_owned()),
        }
    }

    // Strict prefix determinism: solving under budget `W` vs `8 * W` produces an identical
    // `W`-pivot prefix and resumes over `7 * W` to bit-identical outcome, counters, crossover
    // states, iterate, and duals vs solving once with budget `8 * W`.
    #[test]
    fn budget_prefix_determinism_w_vs_8w() {
        const W: u32 = 64;

        for name in rebuilt::INSTANCES {
            let model = super::rebuilt::committed(name);
            for settings in [
                policy::SimplexPolicy::default(),
                devex(),
                amortised(),
                sparse(),
            ] {
                let mut single_w = session::Session::new(Arc::clone(&model), settings);
                let mut two_stage = session::Session::new(Arc::clone(&model), settings);
                let mut single_8w = session::Session::new(Arc::clone(&model), settings);

                let w_req = solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(W)),
                    cutoff: None,
                    bound: solve::Bound::Asked,
                };
                let seven_w_req = solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(7 * W)),
                    cutoff: None,
                    bound: solve::Bound::Asked,
                };
                let eight_w_req = solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(8 * W)),
                    cutoff: None,
                    bound: solve::Bound::Asked,
                };

                let out_w = outcome_summary(single_w.solve(w_req).unwrap());
                let out_prefix = outcome_summary(two_stage.solve(w_req).unwrap());
                assert_eq!(out_w, out_prefix, "{name}");
                assert!(
                    single_w.state() == two_stage.state(),
                    "{name} W prefix state"
                );
                assert!(
                    single_w.dual().resumes_as(two_stage.dual()),
                    "{name} W prefix dual"
                );
                assert!(
                    single_w.shared_basis().resumes_as(two_stage.shared_basis()),
                    "{name} W prefix basis"
                );
                assert_eq!(single_w.counters().pivots, two_stage.counters().pivots);
                assert_eq!(single_w.counters().touched, two_stage.counters().touched);

                // Resume `two_stage` for `7 * W` and compare against solving once with `8 * W`.
                let out_two_stage = if out_prefix.0 {
                    outcome_summary(two_stage.solve(seven_w_req).unwrap())
                } else {
                    out_prefix
                };
                let out_8w = outcome_summary(single_8w.solve(eight_w_req).unwrap());
                assert_eq!(out_two_stage.1, out_8w.1, "{name} W+7W");
                assert_eq!(
                    two_stage.counters().pivots,
                    single_8w.counters().pivots,
                    "{name}"
                );
                assert_eq!(
                    two_stage.counters().touched,
                    single_8w.counters().touched,
                    "{name}"
                );
                assert_eq!(
                    two_stage.counters().rebuilds.refactors,
                    single_8w.counters().rebuilds.refactors,
                    "{name}"
                );
                assert!(
                    two_stage.state() == single_8w.state(),
                    "{name} W+7W vs 8W state"
                );
                assert!(
                    two_stage.dual().resumes_as(single_8w.dual()),
                    "{name} W+7W vs 8W dual"
                );
                assert!(
                    two_stage
                        .shared_basis()
                        .resumes_as(single_8w.shared_basis()),
                    "{name} W+7W vs 8W basis"
                );
            }
        }
    }

    fn solved(name: &str) -> session::Session {
        let instance = generator::committed()
            .into_iter()
            .find(|instance| instance.name == name)
            .unwrap();
        let mut engine = session::Session::new(
            Arc::new(fixture::model(&instance)),
            policy::SimplexPolicy::default(),
        );
        assert!(matches!(
            engine.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        engine
    }

    fn weights(engine: &session::Session) -> Vec<f64> {
        engine.dual().pricing().weights().values().to_vec()
    }

    fn close(ours: &[f64], exact: &[f64]) {
        assert_eq!(ours.len(), exact.len());
        for (position, (ours, exact)) in ours.iter().zip(exact).enumerate() {
            assert!(
                (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                "position {position}: {ours} against {exact}"
            );
        }
    }

    // The updated weights a snapshot keeps, sorted by variable, land on the positions a load gives
    // those variables, where they match the exact norms a load without them recomputes.
    #[test]
    fn kept_weights_match_an_exact_recomputation_on_the_loaded_basis() {
        let mut engine = solved("stress-15x25-p10-s1");
        let kept = engine.basis(basis::Weights::Keep);
        let dropped = engine.basis(basis::Weights::Drop);

        engine.load(&kept).unwrap();
        let carried = weights(&engine);
        engine.load(&dropped).unwrap();
        let exact = weights(&engine);

        assert!(exact.iter().any(|&weight| weight != 1.0));
        close(&carried, &exact);
    }

    // An appended row's logical takes the last position with the exact weight of its row of B⁻¹;
    // the rest keep theirs, which the extended basis leaves exact.
    #[test]
    fn an_appended_row_is_weighed_exactly() {
        let mut engine = solved("stress-15x25-p10-s1");
        let [first, second] = [column::Id::new(0), column::Id::new(1)];
        engine
            .append_row(
                fixture::terms([(first, 1), (second, 1)]),
                row::Range::AtMost(1),
            )
            .unwrap();

        let kept = engine.basis(basis::Weights::Keep);
        let appended = kept.weights().unwrap().weights().to_vec();
        engine.load(&engine.basis(basis::Weights::Drop)).unwrap();

        close(&appended, &weights(&engine));
    }

    #[test]
    fn coverage_stale_defers_work_budgeting_without_binary_factor_cliff() {
        let rows = 500_u32;

        assert_eq!(
            pricing::Coverage::None.stale(rows, pricing::StructuralPresence::Present),
            0..rows
        );
        assert_eq!(
            pricing::Coverage::None.stale(rows, pricing::StructuralPresence::Absent),
            rows..rows
        );
        assert_eq!(
            pricing::Coverage::Prefix(3).stale(rows, pricing::StructuralPresence::Present),
            3..rows
        );
        assert_eq!(
            pricing::Coverage::All.stale(rows, pricing::StructuralPresence::Present),
            rows..rows
        );
    }

    #[test]
    fn mid_loop_reweigh_budget_retains_computed_weights_and_load_adapts_to_devex() {
        // Construct a 40-row coupled triangular structural system where `estimated_dse_init_work`
        // passes a tight budget (~1_000) cleanly while actual multi-row BTRAN back-substitution
        // exhausts the budget mid-loop (`0 < done < rows`).
        let rows = 40_u32;
        let mut builder = builder::Builder::new();
        let cols: Vec<column::Id> = (0..rows)
            .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..rows {
            let mut terms = Vec::new();
            let col_r = *cols.get(r as usize).unwrap();
            terms.push((col_r, 1));
            if r > 0 {
                let col_prev = *cols.get((r - 1) as usize).unwrap();
                terms.push((col_prev, 1));
            }
            if r >= 2 {
                let col_prev2 = *cols.get((r - 2) as usize).unwrap();
                terms.push((col_prev2, 1));
            }
            builder
                .row(fixture::terms(terms), row::Range::AtLeast(1))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(cols.iter().map(|&c| (c, 1))))
            .unwrap();
        let model = Arc::new(builder.build());

        let mut engine =
            session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        assert!(matches!(
            engine.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let factor_nnz = engine.shared_basis().inverse().factor_nonzeros();
        let est = policy::estimated_dse_init_work(rows, factor_nnz);
        assert!(est < est.saturating_mul(2));
        let mid_budget = est.saturating_add(40);
        let outcome = engine
            .engines
            .dual_mut()
            .dual_basis(&mut engine.basis)
            .test_reweigh_within_budget(rows, mid_budget)
            .unwrap();
        let crate::dual::devex_weight::ReweighOutcome::BudgetExhausted(work) = outcome else {
            panic!("expected mid-loop BudgetExhausted for budget={mid_budget}, est={est}");
        };
        assert_ne!(work, crate::dual::iteration::Work::NONE);
        // Exact prefix BTRANs computed before hitting `mid_budget` must be retained (`!= 1.0`),
        // not wiped back to `1.0`.
        assert!(
            engine
                .dual()
                .pricing()
                .weights()
                .values()
                .iter()
                .any(|&w| (w - 1.0).abs() > 1e-12),
            "mid-loop budget exhaustion must retain already-computed exact prefix norms"
        );
    }

    #[test]
    fn unweighed_crashed_structural_start_preserves_strict_prefix_across_budgets() {
        let rows = 32_u32;
        let mut builder = builder::Builder::new();
        let cols: Vec<column::Id> = (0..rows * 2)
            .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..rows {
            let c1 = *cols.get(r as usize).unwrap();
            let c2 = *cols.get((rows + r) as usize).unwrap();
            let mut terms = vec![(c1, 2), (c2, 1)];
            if r > 0 {
                terms.push((*cols.get((r - 1) as usize).unwrap(), 1));
            }
            builder
                .row(fixture::terms(terms), row::Range::Equal(4))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, i64::try_from((i % 5) + 1).unwrap())),
            ))
            .unwrap();
        let model = Arc::new(builder.build());
        let pol = policy::SimplexPolicy {
            crash: policy::Crash::Triangular,
            ..policy::SimplexPolicy::default()
        };

        // Run with outer work budget `W = 2_000` (small) vs `8 * W = 16_000` (large): initial mode
        // and weights after `refactor_start` / 1-pivot step must stay bit-for-bit identical.
        let run_start = |work_budget: u64| {
            let mut engine = session::Session::new(Arc::clone(&model), pol);
            let mut clock = milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                milp_core::clock::FamilyWeights::default(),
            );
            let cap = milp_core::clock::QuantizedCap::from_sub_ticks(work_budget);
            let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)).with_work(cap));
            let _ = engine.solve_with_clock(req, None, &mut clock).unwrap();
            (
                engine.dual().pricing().mode(),
                engine
                    .dual()
                    .pricing()
                    .weights()
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                engine.counters().pivots,
            )
        };

        // Also test at `budget = 1` and `budget = 64` sub-ticks: strict prefix property guarantees
        // initial pricing mode never depends on outer frame budget!
        assert_eq!(run_start(1).0, crate::dual::pricing::Mode::Dse);
        assert_eq!(run_start(64).0, crate::dual::pricing::Mode::Dse);
        assert_eq!(run_start(2_000), run_start(16_000));
    }

    // Banded chain whose BTRAN initialization exceeds `DSE_INIT_WORK_BUDGET`: a load without weights keeps
    // the slack basis's, while the carried ones are the solve's.
    #[test]
    fn a_large_basis_without_carried_weights_starts_from_the_slack_basis_weights() {
        let rows = 2_400_u32;
        let width = 16_usize;
        let mut builder = builder::Builder::new();
        let columns: Vec<column::Id> = (0..rows + width as u32)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        for start in 0..rows as usize {
            builder
                .row(
                    fixture::terms(
                        columns
                            .get(start..start + width)
                            .unwrap()
                            .iter()
                            .map(|&column| (column, 1)),
                    ),
                    row::Range::AtLeast(1),
                )
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms(columns.iter().map(|&column| (column, 1))))
            .unwrap();
        let dse = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Off,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let model = Arc::new(builder.build());
        let mut engine = session::Session::new(Arc::clone(&model), dse);
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(1_000_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        engine.load(&engine.basis(basis::Weights::Keep)).unwrap();
        assert!(weights(&engine).iter().any(|&weight| weight != 1.0));
        let drop_snap = engine.basis(basis::Weights::Drop);
        engine.load(&drop_snap).unwrap();
        assert!(weights(&engine).iter().all(|&weight| weight == 1.0));

        // Under adaptive `Devex::Account`, loading without carried weights beyond
        // `DSE_INIT_WORK_BUDGET` transitions smoothly to `Mode::Devex`.
        let mut adaptive = session::Session::new(model, policy::SimplexPolicy::default());
        adaptive.load(&drop_snap).unwrap();
        assert_eq!(
            adaptive.dual().pricing().mode(),
            crate::dual::pricing::Mode::Devex
        );
    }

    // Devex pivots make the weights reference weights: a snapshot drops them, so a load into any
    // engine gives no coverage and the weights start afresh there.
    #[test]
    fn a_snapshot_of_devex_weights_loads_with_no_coverage() {
        let instance = generator::committed()
            .into_iter()
            .find(|instance| instance.name == "stress-15x25-p10-s1")
            .unwrap();
        let model = Arc::new(fixture::model(&instance));
        let devex = policy::SimplexPolicy {
            pricing: policy::PricingPolicy {
                devex: policy::Devex::Always,
                ..policy::PricingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut engine = session::Session::new(Arc::clone(&model), devex);
        assert!(matches!(
            engine.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            crate::dual::devex_weight::Provenance::Reference
        );
        assert!(engine.diagnostics().devex.devex_pivots > 0);

        let kept = engine.basis(basis::Weights::Keep);
        assert!(kept.weights().is_none());
        let scaling = crate::scale::Scaling::new(&model);
        let mut fresh = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (policy::Devex::Off, policy::Chuzr::Gauged),
        );
        assert_eq!(fresh.load(kept.weights()), pricing::Coverage::None);

        let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        other.load(&kept).unwrap();
        let dropped = engine.basis(basis::Weights::Drop);
        let mut again = session::Session::new(model, policy::SimplexPolicy::default());
        again.load(&dropped).unwrap();
        assert_eq!(weights(&other), weights(&again));
    }

    // The leaving row's refresh writes exactly what a reweigh of that position writes, bit for bit,
    // whichever route the BTRAN takes.
    #[test]
    fn a_refreshed_weight_is_the_reweighed_weight_bit_for_bit() {
        let instance = generator::committed()
            .into_iter()
            .find(|instance| instance.name == "stress-15x25-p10-s1")
            .unwrap();
        for hypersparsity in [policy::Hypersparsity::On, policy::Hypersparsity::Off] {
            let settings = policy::SimplexPolicy {
                hypersparsity,
                ..policy::SimplexPolicy::default()
            };
            let mut engine = session::Session::new(Arc::new(fixture::model(&instance)), settings);
            assert!(matches!(
                engine.solve(super::request(None)).unwrap(),
                solve::Outcome::Optimal(_)
            ));

            let mut basis = engine.engines.dual_mut().dual_basis(&mut engine.basis);
            let rows = u32::try_from(basis.pricing.weights().values().len()).unwrap();
            let mut nontrivial = 0;
            for slot in 0..rows {
                let position = crate::index::Key::from_slot(slot);
                basis.pivoting().btran(position).unwrap();
                let refreshed = basis.pricing.weights().get(position).unwrap();
                let _ = basis.reweigh_slot(slot).unwrap();
                let reweighed = basis.pricing.weights().get(position).unwrap();
                assert_eq!(refreshed.to_bits(), reweighed.to_bits());
                nontrivial += usize::from(refreshed != 1.0);
            }
            assert!(nontrivial > 0);
        }
    }

    // Refreshing a drifted leaving weight under ranked CHUZR marks its position in the heap so the
    // next choice matches a full scan in both directions (demoting a row whose true norm is larger
    // and promoting one whose true norm is smaller), even without a pivot.
    #[test]
    fn refresh_write_back_keeps_ranked_chuzr_heap_in_parity_with_scan() {
        let mut builder = builder::Builder::new();
        let cols: Vec<column::Id> = (0..3)
            .map(|_| builder.column(fixture::bounds(0, 5)).unwrap())
            .collect();
        for &col in &cols {
            builder
                .row(fixture::terms([(col, 1)]), row::Range::AtLeast(2))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms([(*cols.first().unwrap(), 1)]))
            .unwrap();
        let model = builder.build();
        let scaling = crate::scale::Scaling::new(&model);
        let state = crate::state::State::slack(&model, &scaling);
        let tolerances = policy::SimplexPolicy::default().pricing;
        let allowance = crate::state::domain::Allowance::Loose(
            policy::SimplexPolicy::default()
                .numerical
                .feasibility
                .primal,
        );

        let mut pricing = pricing::Pricing::new(
            (scaling.rows(), scaling.structurals()),
            (policy::Devex::Off, policy::Chuzr::Ranked),
        );
        // Start with drifted weights: row 0 has artificially tiny weight (score 4/0.1 = 40), row 1 has
        // weight 1 (score 4), row 2 has artificially huge weight (score 4/100 = 0.04).
        pricing
            .restore((
                &[0.1, 1.0, 100.0],
                crate::dual::devex_weight::Provenance::Exact,
            ))
            .unwrap();

        let pos = |slot| crate::slot::Position::from_slot(slot);
        let rho_of = |value: f64| {
            let mut vector = crate::sparse::scattered::Scattered::new(3);
            vector
                .add(
                    crate::slot::Row::from_slot(0),
                    value,
                    crate::sparse::scattered::Mode::Sparse,
                )
                .unwrap();
            vector
        };

        // Initial ranked choice builds the heap and selects row 0.
        let first = pricing
            .choose(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(first.position, pos(0));

        // Refresh row 0 to true norm 16 (score 4/16 = 0.25) without pivoting: heap must demote row 0
        // and select row 1 (score 4.0) on the next choice, matching the scan.
        pricing
            .refresh(pos(0), &rho_of(4.0), 1, tolerances)
            .unwrap();
        assert_eq!(pricing.weights().get(pos(0)).unwrap(), 16.0);
        let second = pricing
            .choose(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(second.position, pos(1));

        // Refresh row 2 to true norm 0.25 (score 4/0.25 = 16.0) without pivoting: heap must promote
        // row 2 above row 1 and select row 2, matching the scan.
        pricing
            .refresh(pos(2), &rho_of(0.5), 1, tolerances)
            .unwrap();
        assert_eq!(pricing.weights().get(pos(2)).unwrap(), 0.25);
        let third = pricing
            .choose(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(third.position, pos(2));
    }
}

mod primal_continuity {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use milp_core::clock;

    use crate::model::{builder, column, fixture, row};
    use crate::policy;
    use crate::session;
    use crate::solve;

    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn sparse_structured_lp(
        rows: u32,
        cols: u32,
        degen_k: u32,
        seed: u64,
    ) -> Arc<crate::model::Model> {
        let mut b = builder::Builder::new();
        let total_cols = cols.saturating_add(degen_k);
        let mut col_ids = Vec::with_capacity(total_cols as usize);
        let mut x_ref = Vec::with_capacity(total_cols as usize);
        for j in 0..total_cols {
            let cid = b.column(fixture::bounds(0, 10)).unwrap();
            col_ids.push(cid);
            let val = if j < cols {
                1 + i64::try_from(splitmix64(seed ^ u64::from(j)) % 4).unwrap_or(1)
            } else {
                0
            };
            x_ref.push(val);
        }

        // Track column 0 terms so degenerate duplicates clone exact coefficients.
        let mut col0_rows = BTreeMap::new();
        for i in 0..rows {
            let mut row_map: BTreeMap<column::Id, i64> = BTreeMap::new();
            let anchor = (i.saturating_mul(7)) % cols;
            for t in 0..4_u32 {
                let col_idx = (anchor + t.saturating_mul(13) + (i / 3)) % cols;
                let h = splitmix64(seed ^ (u64::from(i) << 16) ^ u64::from(col_idx) ^ u64::from(t));
                let mag = 1 + i64::try_from(h % 3).unwrap_or(1);
                let coeff = if (h >> 8) & 1 == 0 { mag } else { -mag };
                if let Some(&cid) = col_ids.get(col_idx as usize) {
                    row_map.entry(cid).or_insert(coeff);
                    if col_idx == 0 {
                        col0_rows.entry(i).or_insert(coeff);
                    }
                }
            }
            if row_map.is_empty()
                && let Some(&cid) = col_ids.first()
            {
                row_map.insert(cid, 1);
                col0_rows.entry(i).or_insert(1);
            }
            if degen_k > 0
                && let Some(&c0_val) = col0_rows.get(&i)
            {
                for dup in 0..degen_k {
                    if let Some(&cid) = col_ids.get(cols.saturating_add(dup) as usize) {
                        row_map.insert(cid, c0_val);
                    }
                }
            }
            let rhs: i64 = row_map
                .iter()
                .map(|(cid, &c)| {
                    let slot = usize::try_from(cid.get()).unwrap_or(0);
                    c * x_ref.get(slot).copied().unwrap_or(0)
                })
                .sum();
            let range = match i % 3 {
                0 => row::Range::AtLeast(rhs),
                1 => row::Range::AtMost(rhs),
                _ => row::Range::Equal(rhs),
            };
            b.row(fixture::terms(row_map), range).unwrap();
        }

        let mut obj = Vec::with_capacity(total_cols as usize);
        let c0_cost = {
            let h = splitmix64(seed ^ 0xA5A5_5A5A);
            let mag = 1 + i64::try_from(h % 7).unwrap_or(1);
            if (h >> 12) & 1 == 0 { mag } else { -mag }
        };
        for j in 0..total_cols {
            let cid = col_ids.get(j as usize).copied().unwrap();
            let cost = if j == 0 || j >= cols {
                c0_cost
            } else {
                let h = splitmix64(seed ^ 0x5555_AAAA ^ u64::from(j));
                let mag = 1 + i64::try_from(h % 7).unwrap_or(1);
                if (h >> 12) & 1 == 0 { mag } else { -mag }
            };
            obj.push((cid, cost));
        }
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        Arc::new(b.build())
    }

    fn primal_policy(
        pricing: policy::PrimalPricing,
        pert: policy::Perturbation,
    ) -> policy::SimplexPolicy {
        policy::SimplexPolicy {
            method: policy::Method::Primal,
            primal_pricing: pricing,
            perturbation: policy::PerturbationPolicy {
                mode: pert,
                ..policy::PerturbationPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        }
    }

    #[test]
    fn parametric_continuity_ladder_primal_matches_dual_across_shapes_degen_and_pricing() {
        let req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(200_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        // Wide, square, tall, and large sparse geometries + pricing modes.
        let shapes = [
            (4_u32, 8_u32, 0_u32, policy::PrimalPricing::Auto),
            (64, 128, 0, policy::PrimalPricing::SteepestEdge),
            (64, 64, 0, policy::PrimalPricing::Devex),
            (64, 16, 0, policy::PrimalPricing::Auto),
            (512, 1024, 0, policy::PrimalPricing::Auto),
        ];
        for (idx, &(rows, cols, k, pricing)) in shapes.iter().enumerate() {
            let model =
                sparse_structured_lp(rows, cols, k, 0x1000 + u64::try_from(idx).unwrap_or(0));
            let mut dual_sess =
                session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut primal_sess = session::Session::new(
                Arc::clone(&model),
                primal_policy(pricing, policy::Perturbation::Auto),
            );

            let dual_val = match dual_sess.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    assert_eq!(
                        view.vertex_confirmation(),
                        solve::solution::VertexConfirmation::Confirmed
                    );
                    view.safe().unwrap().unwrap().value().approximate()
                }
                other => panic!("dual failed on ({rows}, {cols}): {other:?}"),
            };
            let primal_val = match primal_sess.solve(req).unwrap() {
                solve::Outcome::Optimal(view) => {
                    assert_eq!(
                        view.vertex_confirmation(),
                        solve::solution::VertexConfirmation::Confirmed
                    );
                    view.safe().unwrap().unwrap().value().approximate()
                }
                other => panic!("primal failed on ({rows}, {cols}, {pricing:?}): {other:?}"),
            };
            assert!(
                (primal_val - dual_val).abs() <= 1e-8 * (1.0 + dual_val.abs()),
                "objective mismatch on ({rows}, {cols}, {pricing:?}): primal={primal_val}, dual={dual_val}"
            );
        }

        // Degeneracy multiplicity ladder k in [0, 1, 4, 16] with Perturbation::{Auto, On}.
        for k in [0_u32, 1, 4, 16] {
            for (pricing, pert) in [
                (
                    policy::PrimalPricing::SteepestEdge,
                    policy::Perturbation::Auto,
                ),
                (policy::PrimalPricing::Devex, policy::Perturbation::On),
                (policy::PrimalPricing::Auto, policy::Perturbation::Auto),
            ] {
                let model = sparse_structured_lp(32, 32, k, 0x2000 + u64::from(k));
                let mut dual_sess =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let mut primal_sess =
                    session::Session::new(Arc::clone(&model), primal_policy(pricing, pert));

                let solve::Outcome::Optimal(dv) = dual_sess.solve(req).unwrap() else {
                    panic!("dual failed for k={k}");
                };
                let dual_safe = dv.safe().unwrap().unwrap().value().approximate();
                let solve::Outcome::Optimal(pv) = primal_sess.solve(req).unwrap() else {
                    panic!("primal failed for k={k}, pricing={pricing:?}, pert={pert:?}");
                };
                let primal_safe = pv.safe().unwrap().unwrap().value().approximate();
                assert!(
                    (primal_safe - dual_safe).abs() <= 1e-8 * (1.0 + dual_safe.abs()),
                    "k={k}, {pricing:?}: primal={primal_safe}, dual={dual_safe}"
                );
            }
        }
    }

    #[test]
    fn primal_chunked_quantized_cap_matches_single_shot_bit_identically() {
        let model = sparse_structured_lp(32, 48, 4, 0xBEEF);
        let settings = primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto);

        let mut single = session::Session::new(Arc::clone(&model), settings);
        let single_out = single
            .solve(solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(200_000)),
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap();
        let single_safe = match single_out {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
            other => panic!("single solve failed: {other:?}"),
        };

        let mut chunked = session::Session::new(Arc::clone(&model), settings);
        let mut chunks = 0_u32;
        let chunk_safe = loop {
            chunks = chunks.saturating_add(1);
            assert!(chunks < 50_000, "chunk loop exceeded bound");
            match chunked
                .solve(solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(200_000))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap()
            {
                solve::Outcome::Optimal(v) => break v.safe().unwrap().unwrap().value(),
                solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => continue,
                other => panic!("unexpected chunk exit: {other:?}"),
            }
        };
        assert!(
            chunks > 1,
            "expected multi-chunk splitting under 1-tick cap"
        );
        assert_eq!(chunk_safe, single_safe);
        assert_eq!(chunked.counters().pivots, single.counters().pivots);
        assert_eq!(
            chunked.state().primal().values(),
            single.state().primal().values()
        );
        assert_eq!(chunked.state().price().y(), single.state().price().y());
    }

    #[test]
    fn primal_farkas_steered_unbounded_rays_and_cancellation() {
        // 1. Farkas infeasibility via Session::solve with Method::Primal.
        let base_contradictory = super::contradictory();
        let model_inf = Arc::new(base_contradictory.model().clone());
        let mut pr_inf = session::Session::new(
            Arc::clone(&model_inf),
            primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
        );
        let out_inf = pr_inf.solve(super::request(None)).unwrap();
        let solve::Outcome::Infeasible(farkas) = out_inf else {
            panic!("expected primal Infeasible");
        };
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        assert!(pr_inf.verify_with_clock(&farkas, &mut clk).unwrap());

        // 2. Half-steered and double-steered unbounded LPs settle on SteeredSurrogate with ray candidates.
        for both_steered in [false, true] {
            let mut b = builder::Builder::new();
            let steering = if both_steered {
                column::Steering::BOTH
            } else {
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering)
            };
            let bounds = if both_steered {
                column::Bounds::new(-1_000_000_000, 1_000_000_000).unwrap()
            } else {
                column::Bounds::new(0, 1_000_000_000).unwrap()
            };
            let x0 = b.steered(bounds, steering).unwrap();
            let x1 = b.column(fixture::bounds(0, 10)).unwrap();
            b.row(fixture::terms([(x0, 1), (x1, -1)]), row::Range::AtLeast(0))
                .unwrap();
            let (b, _) = b.objective(fixture::terms([(x0, -1), (x1, 1)])).unwrap();
            let m = Arc::new(b.build());
            let mut sess = session::Session::new(
                m,
                primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
            );
            let solve::Outcome::Optimal(view) = sess.solve(super::request(None)).unwrap() else {
                panic!("expected Optimal (steered) for both_steered={both_steered}");
            };
            assert!(
                view.ray_candidates().next().is_some()
                    || view.row_ray_candidates().next().is_some(),
                "expected outward steering ray candidate for both_steered={both_steered} (conf={:?})",
                view.vertex_confirmation()
            );
        }

        // 3. Cooperative cancellation followed by uncancelled resume solves cleanly.
        let model_res = sparse_structured_lp(24, 36, 2, 0xCAFE);
        let mut sess_cancel = session::Session::new(
            Arc::clone(&model_res),
            primal_policy(policy::PrimalPricing::Auto, policy::Perturbation::Auto),
        );
        let flag = AtomicBool::new(true);
        let canceled = sess_cancel
            .solve_with_cancel(super::request(None), Some(&flag))
            .unwrap();
        assert!(matches!(
            canceled,
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None
            })
        ));
        let resumed = sess_cancel.solve(super::request(None)).unwrap();
        assert!(matches!(resumed, solve::Outcome::Optimal(_)));
    }

    #[test]
    fn method_auto_warm_dispatches_and_session_lifecycle_preserve_soundness() {
        let model = sparse_structured_lp(12, 16, 0, 0xFACE);
        let auto_policy = policy::SimplexPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::Strict,
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(Arc::clone(&model), auto_policy);
        let opt1 = match sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
            other => panic!("auto initial solve failed: {other:?}"),
        };
        let _ = opt1;

        // Warm objective change preserves primal feasibility -> Method::Auto selects Primal!
        let neg_obj = fixture::terms(
            (0..model.columns()).map(|c| (column::Id::new(c), if c % 2 == 0 { -2 } else { 3 })),
        );
        sess.replace_objective(neg_obj).unwrap();
        let opt2 = match sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("auto post-replace_objective failed: {other:?}"),
        };
        assert_eq!(sess.last_engine(), session::ActiveEngine::Primal);
        let mut cold_check = session::Session::new(
            Arc::new(sess.model().clone()),
            policy::SimplexPolicy::default(),
        );
        let cold_val = match cold_check.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("cold dual check failed: {other:?}"),
        };
        assert!((opt2 - cold_val).abs() <= 1e-8 * (1.0 + cold_val.abs()));

        // Hold & resume under Primal / Auto, then tighten active bound -> selects Dual!
        let mark = sess.mark();
        let hold = sess.hold();
        let col0 = column::Id::new(0);
        let cur_b = sess.bounds(crate::bound::Target::Column(col0)).unwrap();
        if cur_b.upper() > cur_b.lower() {
            let val_x0 = match sess.iterate() {
                Some(it) => it.value(col0).unwrap_or(0.0),
                None => 0.0,
            };
            let tight_target = if val_x0 > (cur_b.lower() as f64) + 0.5 {
                (crate::bound::Side::Upper, cur_b.lower())
            } else {
                (crate::bound::Side::Lower, cur_b.upper())
            };
            let _ = sess.tighten(col0, tight_target.0, tight_target.1).unwrap();
            let _ = sess.solve(super::request(None)).unwrap();
            assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
        }
        sess.undo(mark).unwrap();
        sess.resume(&hold).unwrap();
        let snap = sess.basis(session::basis::Weights::Drop);
        sess.load(&snap).unwrap();
        sess.renew(mark, &snap).unwrap();
        let rebuilt = sess.rebuild(&[], session::basis::Weights::Drop).unwrap();
        let (mut rebuilt_sess, _) = rebuilt.into_parts();
        rebuilt_sess.set_method(policy::Method::Primal);
        let opt_rebuilt = match rebuilt_sess.solve(super::request(None)).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("primal rebuilt solve failed: {other:?}"),
        };
        assert!((opt_rebuilt - cold_val).abs() <= 1e-8 * (1.0 + cold_val.abs()));
    }

    #[test]
    fn auto_cold_primal_repositions_free_variables_and_primal_iterate_omits_dual_weights() {
        // Tall initially primal-feasible LP (rows = 16, cols = 8) with a doubly-steered free
        // variable: cold Auto sees `tall_primal_favored` and selects Primal, repositions free
        // columns away from `-2^53`, solves cleanly to Optimal, `Iterate::basis_weights()`
        // returns `None` when last engine was Primal, and `hold` under `Method::Primal` excludes
        // `dual.footprint()` while counting `copied` cleanly once.
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(fixture::bounds(-10, 10), column::Steering::BOTH)
            .unwrap();
        let xs: Vec<_> = (0..7)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..16_usize {
            let mut row_terms = vec![(x0, if r % 2 == 0 { 1_i64 } else { -1_i64 })];
            let i0 = r % xs.len();
            let i1 = (r + 3) % xs.len();
            if let Some(&c0) = xs.get(i0) {
                row_terms.push((c0, 1));
            }
            if let Some(&c1) = xs.get(i1) {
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

        let auto_policy = policy::SimplexPolicy {
            method: policy::Method::Auto,
            ..policy::SimplexPolicy::default()
        };
        let mut auto_sess = session::Session::new(Arc::clone(&model), auto_policy);
        let outcome = auto_sess.solve(super::request(None)).unwrap();
        let auto_val = match outcome {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("auto cold solve failed: {other:?}"),
        };
        assert_eq!(auto_sess.last_engine(), session::ActiveEngine::Dual);

        let primal_policy = policy::SimplexPolicy {
            method: policy::Method::Primal,
            ..policy::SimplexPolicy::default()
        };
        let mut pr_sess = session::Session::new(model, primal_policy);
        let pr_out = pr_sess.solve(super::request(None)).unwrap();
        let pr_val = match pr_out {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("primal solve failed: {other:?}"),
        };
        assert!((pr_val - auto_val).abs() <= 1e-8 * (1.0 + auto_val.abs()));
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
}

mod sifting_continuity {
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
                        let rhs = 2 * x_ref.get(j).copied().unwrap_or(0)
                            + x_ref.get(p).copied().unwrap_or(0);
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

    fn sifting_policy(strategy: policy::SiftingStrategy) -> policy::SimplexPolicy {
        let mut pol = policy::SimplexPolicy {
            method: policy::Method::Sifting,
            ..policy::SimplexPolicy::default()
        };
        pol.sifting.strategy = strategy;
        pol
    }

    #[test]
    fn sifting_scaling_ladder_matches_dual_across_aspect_ratios_and_strategies() {
        for &(rows, cols) in &[(12_u32, 12_u32), (10, 40), (8, 128), (6, 384)] {
            for &unbounded_mix in &[false, true] {
                let model = build_wide_sifting_lp(
                    rows,
                    cols,
                    unbounded_mix,
                    cols >= 64,
                    0x51F7_0000 ^ (u64::from(rows) << 16) ^ u64::from(cols),
                );
                let mut ref_sess =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let ref_val = match ref_sess.solve(super::request(None)).unwrap() {
                    solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
                    other => panic!("dual reference ({rows}x{cols}) failed: {other:?}"),
                };

                for &strategy in &[
                    policy::SiftingStrategy::Auto,
                    policy::SiftingStrategy::Primal,
                    policy::SiftingStrategy::Dual,
                ] {
                    let mut s_sess =
                        session::Session::new(Arc::clone(&model), sifting_policy(strategy));
                    let (s_app, pd) = match s_sess.solve(super::request(None)).unwrap() {
                        solve::Outcome::Optimal(v) => {
                            let app = v.safe().unwrap().unwrap().value().approximate();
                            let pd = v.primal_dual().unwrap().unwrap();
                            (app, pd)
                        }
                        other => panic!(
                            "sifting ({rows}x{cols}, mix={unbounded_mix}, {strategy:?}) failed: {other:?}"
                        ),
                    };
                    assert!(s_sess.verify_primal_dual(&pd).unwrap());
                    assert!(s_sess.last_solve_baseline_scale() >= 1.0);
                    let ref_app = ref_val.approximate();
                    assert!(
                        (s_app - ref_app).abs() <= 1e-8 * (1.0 + ref_app.abs()),
                        "objective mismatch ({rows}x{cols}, mix={unbounded_mix}, {strategy:?}): s={s_app} ref={ref_app}"
                    );
                }
            }
        }
    }

    #[test]
    fn sifting_infeasible_phase1_produces_verified_farkas_certificate() {
        for &cols in &[24_u32, 96, 256] {
            let mut b = builder::Builder::new();
            let xs: Vec<_> = (0..cols)
                .map(|j| {
                    if j % 9 == 0 {
                        b.steered(
                            fixture::bounds(0, 5),
                            column::Steering::of(
                                column::SideRole::Owned,
                                column::SideRole::Steering,
                            ),
                        )
                        .unwrap()
                    } else {
                        b.column(fixture::bounds(0, 3)).unwrap()
                    }
                })
                .collect();
            let r0: Vec<_> = xs
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, 1 + ((i as i64) % 2)))
                .collect();
            b.row(fixture::terms(r0), row::Range::AtMost(4)).unwrap();
            let r1: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
            b.row(
                fixture::terms(r1),
                row::Range::AtLeast(i64::from(cols) * 10),
            )
            .unwrap();
            let obj: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
            let (b, _) = b.objective(fixture::terms(obj)).unwrap();
            let model = Arc::new(b.build());

            for &strategy in &[
                policy::SiftingStrategy::Primal,
                policy::SiftingStrategy::Dual,
                policy::SiftingStrategy::Auto,
            ] {
                let mut sess = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
                let out = sess.solve(super::request(None)).unwrap();
                let farkas = match out {
                    solve::Outcome::Infeasible(f) => f,
                    other => panic!("expected Infeasible for cols={cols}, {strategy:?}: {other:?}"),
                };
                assert!(sess.verify(&farkas).unwrap());
            }
        }
    }

    #[test]
    fn sifting_one_tick_chunk_determinism_matches_single_shot_bit_for_bit() {
        for &strategy in &[
            policy::SiftingStrategy::Primal,
            policy::SiftingStrategy::Auto,
            policy::SiftingStrategy::Dual,
        ] {
            let model = build_wide_sifting_lp(24, 640, false, true, 0xD37E_551F);
            let single_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)))
                .with_bound(solve::Bound::Asked);
            let mut single = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
            let single_val = match single.solve(single_req).unwrap() {
                solve::Outcome::Optimal(v) => v.objective(),
                other => panic!("single-shot sifting failed ({strategy:?}): {other:?}"),
            };
            let single_counters = single.counters();
            let single_primals: Vec<f64> = (0..model.columns())
                .map(|c| {
                    single
                        .iterate()
                        .and_then(|it| it.value(column::Id::new(c)))
                        .unwrap_or(0.0)
                })
                .collect();

            let mut chunked = session::Session::new(Arc::clone(&model), sifting_policy(strategy));
            let mut rounds = 0_u32;
            let chunk_val = loop {
                rounds = rounds.saturating_add(1);
                assert!(rounds < 50_000, "1-tick chunk loop stalled ({strategy:?})");
                let req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(u32::MAX))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::Asked);
                match chunked.solve(req).unwrap() {
                    solve::Outcome::Optimal(v) => break v.objective(),
                    solve::Outcome::Unsolved(u) if u.cause == solve::Cause::Budget => continue,
                    other => panic!("1-tick chunk sifting exited unexpectedly: {other:?}"),
                }
            };
            assert!(rounds > 2, "expected multiple 1-tick resumes ({rounds})");
            let chunk_counters = chunked.counters();
            let chunk_primals: Vec<f64> = (0..model.columns())
                .map(|c| {
                    chunked
                        .iterate()
                        .and_then(|it| it.value(column::Id::new(c)))
                        .unwrap_or(0.0)
                })
                .collect();

            assert_eq!(chunk_val.to_bits(), single_val.to_bits());
            assert_eq!(chunk_counters.pivots, single_counters.pivots);
            assert_eq!(chunk_counters.search.flips, single_counters.search.flips);
            assert_eq!(chunk_counters.touched, single_counters.touched);
            for (c, (&a, &b)) in single_primals.iter().zip(chunk_primals.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "primal col {c} bit mismatch under 1-tick chunks ({strategy:?})"
                );
            }
        }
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
    fn sifting_policy_knobs_are_live_and_continuous_auto_dispatch_routes_cleanly() {
        // 1. Wide dual-feasible dense-row LP selects Sifting under Method::Auto.
        let wide = build_dual_feasible_wide_lp(200, 12_000, 0xAAAA_5555);
        let wide_req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(20_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let auto_pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
            ..policy::SimplexPolicy::default()
        };
        let mut wide_sess = session::Session::new(Arc::clone(&wide), auto_pol);
        let wide_out = wide_sess.solve(wide_req).unwrap();
        assert!(matches!(wide_out, solve::Outcome::Optimal(_)));
        assert_eq!(wide_sess.last_engine(), session::ActiveEngine::Sifting);
        assert!(wide_sess.last_solve_baseline_scale() > 1.0);

        // Warm re-solve under PreferDualOnWarm stays strictly Dual.
        let col0 = column::Id::new(0);
        let cur = wide_sess
            .bounds(crate::bound::Target::Column(col0))
            .unwrap();
        if cur.upper() > cur.lower() {
            let _ = wide_sess
                .tighten(col0, crate::bound::Side::Upper, cur.upper() - 1)
                .unwrap();
            let warm_out = wide_sess.solve(wide_req).unwrap();
            assert!(matches!(warm_out, solve::Outcome::Optimal(_)));
            assert_eq!(wide_sess.last_engine(), session::ActiveEngine::Dual);
        }

        // Raising break_even_ratio / setup_overhead smoothly disables cold Sifting selection.
        let mut strict_pol = auto_pol;
        strict_pol.sifting.break_even_ratio = 100.0;
        strict_pol.sifting.setup_overhead = 50.0;
        let mut non_sift = session::Session::new(Arc::clone(&wide), strict_pol);
        assert!(matches!(
            non_sift.solve(wide_req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_ne!(non_sift.last_engine(), session::ActiveEngine::Sifting);

        // Exercise non-default working-set knobs cleanly (`seed_multiplier`, `purge_tenure`, `rematerialize_fraction`).
        let mut tuned_sift = sifting_policy(policy::SiftingStrategy::Primal);
        tuned_sift.sifting.seed_multiplier = 2;
        tuned_sift.sifting.purge_tenure = 2;
        tuned_sift.sifting.rematerialize_fraction = 0.20;
        let mut tuned_sess = session::Session::new(Arc::clone(&wide), tuned_sift);
        let tuned_val = match tuned_sess.solve(wide_req).unwrap() {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("tuned sifting failed: {other:?}"),
        };
        let dual_val = match session::Session::new(wide, policy::SimplexPolicy::default())
            .solve(wide_req)
            .unwrap()
        {
            solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
            other => panic!("dual check failed: {other:?}"),
        };
        assert!((tuned_val - dual_val).abs() <= 1e-8 * (1.0 + dual_val.abs()));

        // 2. Sparse network-like square-ish matrix stays on Dual under Method::Auto.
        let net_like = build_wide_sifting_lp(120, 180, false, false, 0x1234_5678);
        let mut net_sess = session::Session::new(net_like, auto_pol);
        assert!(matches!(
            net_sess.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(net_sess.last_engine(), session::ActiveEngine::Dual);

        // 3. Tall primal-feasible matrix selects Primal under Method::Auto.
        let mut tall_b = builder::Builder::new();
        let t_cols: Vec<_> = (0..16_u32)
            .map(|_| tall_b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..48_u32 {
            let mut terms_map = std::collections::BTreeMap::new();
            for t in 0..4_u32 {
                let c = usize::try_from((r * 3 + t) % 16).unwrap_or(0);
                if let Some(&cid) = t_cols.get(c) {
                    terms_map.insert(cid, 1 + i64::from(t % 3));
                }
            }
            tall_b
                .row(fixture::terms(terms_map), row::Range::AtMost(12))
                .unwrap();
        }
        let t_obj: Vec<_> = t_cols
            .iter()
            .enumerate()
            .map(|(j, &cid)| (cid, if j % 2 == 0 { -3_i64 } else { 2 }))
            .collect();
        let (tall_b, _) = tall_b.objective(fixture::terms(t_obj)).unwrap();
        let tall = Arc::new(tall_b.build());
        let mut tall_sess = session::Session::new(tall, auto_pol);
        assert!(matches!(
            tall_sess.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(tall_sess.last_engine(), session::ActiveEngine::Dual);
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
            method: policy::Method::Auto,
            crash: policy::Crash::Off,
            ..policy::SimplexPolicy::default()
        };
        let req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(20_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };

        let mut clk_debt =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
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
        assert_eq!(single.shared_basis_mut().take_copied(), 0);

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
                        assert_eq!(chunked.shared_basis_mut().take_copied(), 0);
                    }
                    assert!(yields < 2_000);
                }
                other => panic!("unexpected chunked DualSub outcome: {other:?}"),
            }
        };
        assert!(yields >= 2, "expected multiple 1-tick yields in DualSub");
        assert_eq!(chunk_val.to_bits(), single_val.to_bits());
        assert_eq!(chunked.shared_basis_mut().take_copied(), 0);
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
    fn sifting_direct_polish_budget_resume_determinism_at_one_tick() {
        // Exercises `DirectPolish` and `StartPopulate` across `1-tick` `QuantizedCap` yields for
        // both Primal (`rematerialize_fraction = 0.05` and small `seed_multiplier`) and Dual-sub
        // convergence (`DirectPolish(Dual)`), asserting bit-exact parity with unchunked execution.
        let model = build_wide_sifting_lp(12, 160, false, true, 0xFACE_0001);
        let mut pol_direct = sifting_policy(policy::SiftingStrategy::Primal);
        pol_direct.sifting.seed_multiplier = 20;
        pol_direct.sifting.rematerialize_fraction = 0.05;

        for pol in [pol_direct, sifting_policy(policy::SiftingStrategy::Dual)] {
            let mut single = session::Session::new(Arc::clone(&model), pol);
            let single_val = match single.solve(super::request(None)).unwrap() {
                solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value().approximate(),
                other => panic!("single polish solve failed: {other:?}"),
            };
            let single_pivots = single.counters().pivots;

            let mut chunked = session::Session::new(Arc::clone(&model), pol);
            let mut solves = 0_u32;
            let chunk_val = loop {
                solves = solves.saturating_add(1);
                assert!(solves < 20_000, "chunked polish stalled in Budget loop");
                let req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(1_000))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::Each);
                match chunked.solve(req).unwrap() {
                    solve::Outcome::Optimal(v) => {
                        break v.safe().unwrap().unwrap().value().approximate();
                    }
                    solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Budget,
                        ..
                    }) => continue,
                    other => panic!("unexpected chunked exit: {other:?}"),
                }
            };
            assert!(
                solves >= 2,
                "expected multiple 1-tick Budget yields across polish/start transitions"
            );
            assert_eq!(chunk_val.to_bits(), single_val.to_bits());
            assert_eq!(chunked.counters().pivots, single_pivots);
            assert_eq!(chunked.shared_basis_mut().take_copied(), 0);
        }
    }

    #[test]
    fn sifting_auto_cold_model_has_no_step_cliff_around_zero_primal_infeasibility() {
        // Verify smooth break-even behavior across adjacent `init_primal = 0, 1, 2` on a wide
        // matrix: `should_sift_cold` must never suffer a sudden 16x discontinuity at a single row.
        let wide = build_wide_sifting_lp(200, 12_000, false, true, 0xAAAA_5555);
        let pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
            ..policy::SimplexPolicy::default()
        };
        let d0 = session::auto::should_sift_cold(&wide, &pol, (0, 2_000));
        let d1 = session::auto::should_sift_cold(&wide, &pol, (1, 2_000));
        let d2 = session::auto::should_sift_cold(&wide, &pol, (2, 2_000));
        // On a wide m=200 matrix with 2000 dual violations, all of (0, 1, 2) agree without flipping
        // solely at init_primal == 0 vs init_primal == 1.
        assert_eq!(d0, d1);
        assert_eq!(d1, d2);
    }

    #[test]
    fn auto_cold_upper_bound_dominates_and_avoids_dual_scan_work() {
        let pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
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
            let ub = session::auto::can_sift_cold_upper_bound(&m, &pol);
            if !ub {
                for p in [0_u64, 1, u64::from(rows / 2), u64::from(rows)] {
                    for d in [0_u64, 1, u64::from(cols / 2), u64::from(cols)] {
                        assert!(
                            !session::auto::should_sift_cold(&m, &pol, (p, d)),
                            "upper bound false yet should_sift_cold true on ({rows}, {cols}) at ({p}, {d})"
                        );
                    }
                }
            }
        }

        // 2. Non-siftable LP routes to Dual in O(1) with ZERO extra DetClock work.
        let non_sift = build_wide_sifting_lp(40, 80, true, false, 0xCAFE_9001);
        assert!(!session::auto::can_sift_cold_upper_bound(&non_sift, &pol));

        let mut dual_pol = pol;
        dual_pol.method = policy::Method::Dual;
        let mut auto_sess = session::Session::new(Arc::clone(&non_sift), pol);
        let mut dual_sess = session::Session::new(non_sift, dual_pol);

        let mut auto_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut dual_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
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
        assert!(session::auto::should_sift_cold(&wide, &pol, (200, 0)));
        assert!(!session::auto::should_sift_cold(&wide, &pol, (200, 6_000)));
    }

    #[test]
    fn switching_from_primal_to_warm_dual_distrusts_carried_standing() {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..8_u32)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..16_usize {
            let mut terms = Vec::new();
            for offset in 0..3_usize {
                if let Some(&cid) = cols.get((r + offset) % cols.len()) {
                    terms.push((cid, 1 + i64::try_from(offset).unwrap_or(0)));
                }
            }
            b.row(fixture::terms(terms), row::Range::AtMost(10))
                .unwrap();
        }
        let obj: Vec<_> = cols.iter().map(|&cid| (cid, -2_i64)).collect();
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = Arc::new(b.build());

        let pol = policy::SimplexPolicy {
            method: policy::Method::Primal,
            warm_method: policy::WarmMethod::PreferDualOnWarm,
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(model, pol);
        let req = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(5_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.last_engine(), session::ActiveEngine::Primal);

        sess.set_method(policy::Method::Auto);
        if let Some(&c0) = cols.first() {
            let _ = sess.tighten(c0, crate::bound::Side::Upper, 3).unwrap();
        }
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.last_engine(), session::ActiveEngine::Dual);
    }

    #[test]
    fn auto_cold_penalizes_nonzero_resting_bounds_smoothly() {
        let wide = build_wide_sifting_lp(200, 12_000, false, true, 0x9999_1111);
        let pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
            ..policy::SimplexPolicy::default()
        };
        assert!(session::auto::should_sift_cold_with_nonzero(
            &wide,
            &pol,
            (200, 0, 0)
        ));
        // Smooth degradation across rising non-zero resting counts without a binary cliff.
        let s_half = session::auto::should_sift_cold_with_nonzero(&wide, &pol, (200, 0, 6_000));
        assert!(!session::auto::should_sift_cold_with_nonzero(
            &wide,
            &pol,
            (200, 0, 12_000)
        ));
        // Ensure zero-rest and mid-range remain consistent with monotonic penalty.
        if !s_half {
            assert!(!session::auto::should_sift_cold_with_nonzero(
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
            method: policy::Method::Auto,
            ..policy::SimplexPolicy::default()
        };
        assert!(session::auto::should_sift_cold_with_nonzero(
            &large_m_wide,
            &pol,
            (2_000, 0, 0)
        ));
        assert!(session::auto::should_sift_cold_steered(
            &large_m_wide,
            &pol,
            (10, 0, 0)
        ));
        assert!(!session::auto::should_sift_cold_steered(
            &large_m_wide,
            &pol,
            (2_000, 0, 0)
        ));
    }

    #[test]
    fn auto_hold_resume_drains_shared_copy_debt_once() {
        let model = build_wide_sifting_lp(12, 36, false, false, 0x2468_1357);
        let pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::PreferDualOnWarm,
            ..policy::SimplexPolicy::default()
        };
        let mut sess = session::Session::new(model, pol);
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let held = sess.hold();
        assert!(sess.shared_basis_mut().take_copied() > 0);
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
        assert_eq!(sess2.shared_basis_mut().take_copied(), 0);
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
            method: policy::Method::Auto,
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
    fn single_copy_debt_not_double_charged_across_hold_resume_load_and_auto_engine_switches() {
        let model = build_wide_sifting_lp(12, 36, false, false, 0x1122_3344);
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
        let auto_pol = policy::SimplexPolicy {
            method: policy::Method::Auto,
            warm_method: policy::WarmMethod::Strict,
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
        sess.set_method(policy::Method::Primal);
        sess.set_method(policy::Method::Dual);
        sess.set_method(policy::Method::Auto);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        sess.settle_copies(&mut clk);
        assert_eq!(
            clk.view().family_count(clock::CounterFamily::Engine),
            expected_debt
        );
        assert_eq!(sess.shared_basis_mut().take_copied(), 0);

        // 2. `load` after `hold`/`resume` settles debt cleanly across engine switches.
        let snap = sess.basis(crate::session::basis::Weights::Drop);
        sess.load(&snap).unwrap();
        let load_debt = sess.shared_basis_mut().take_copied();
        assert!(load_debt > 0);
        sess.shared_basis_mut().owe_copied(load_debt);
        sess.set_method(policy::Method::Sifting);
        assert!(matches!(
            sess.solve(req).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(sess.shared_basis_mut().take_copied(), 0);
    }

    #[test]
    fn chunked_quantized_continuation_bit_exact_across_dual_primal_and_sifting() {
        let model = build_wide_sifting_lp(40, 320, false, false, 0x5566_7788);
        for method in [
            policy::Method::Dual,
            policy::Method::Primal,
            policy::Method::Sifting,
        ] {
            let pol = policy::SimplexPolicy {
                method,
                ..policy::SimplexPolicy::default()
            };
            let full_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(20_000)))
                .with_bound(solve::Bound::SteeringOnly);
            let mut single = session::Session::new(Arc::clone(&model), pol);
            let mut single_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let single_val = match single
                .solve_with_clock(full_req, None, &mut single_clk)
                .unwrap()
            {
                solve::Outcome::Optimal(v) => v.safe().unwrap().unwrap().value(),
                other => panic!("{method:?} single solve failed: {other:?}"),
            };

            let mut chunked = session::Session::new(Arc::clone(&model), pol);
            let mut chunk_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut steps = 0_u32;
            let chunk_val = loop {
                steps = steps.saturating_add(1);
                assert!(steps < 50_000, "{method:?} chunked solve stalled");
                let step_req = solve::Request::new(
                    solve::Budget::new(solve::Pivots::new(20_000))
                        .with_work(clock::QuantizedCap::from_ticks(1)),
                )
                .with_bound(solve::Bound::SteeringOnly);
                match chunked
                    .solve_with_clock(step_req, None, &mut chunk_clk)
                    .unwrap()
                {
                    solve::Outcome::Optimal(v) => break v.safe().unwrap().unwrap().value(),
                    solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Budget,
                        ..
                    }) => continue,
                    other => panic!("{method:?} chunked solve failed: {other:?}"),
                }
            };
            assert!(steps >= 2, "{method:?} expected multiple 1-tick chunks");
            assert_eq!(chunk_val, single_val, "{method:?} exact value mismatch");
            assert_eq!(
                chunked.counters().pivots,
                single.counters().pivots,
                "{method:?} pivot count mismatch"
            );
            assert_eq!(
                chunk_clk.view().spent_sub_ticks(),
                single_clk.view().spent_sub_ticks(),
                "{method:?} sub-tick work mismatch"
            );
        }
    }
}

#[test]
fn lazy_engine_bank_never_allocates_primal_or_sifting_on_dual_and_warm_mip_solves() {
    let model = sifting_continuity::build_wide_sifting_lp(12, 36, false, false, 0x1357_2468);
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

        let snap = sess.basis(session::basis::Weights::Keep);
        sess.load(&snap).unwrap();
        assert!(sess.engines.primal().is_none());
        assert!(sess.engines.sifting().is_none());

        let _ = sess
            .append_rows(
                [(
                    fixture::terms([(col0, 1), (column::Id::new(1), 1)]),
                    row::Range::AtLeast(0),
                )],
                session::rowset::cut::Charge::Rows,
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
    let model = sifting_continuity::build_wide_sifting_lp(16, 48, false, false, 0xCAFE_BABE);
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
