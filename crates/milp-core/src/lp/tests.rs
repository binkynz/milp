use std::sync::Arc;

use milp_simplex::{basis, column as engine_column, outcome, row, solve};

use crate::control::work;
use crate::cut;
use crate::lp::{self, boxes, column, domain, formulation, propagation};
use crate::model::column as core_column;
use crate::model::row as core_row;
use crate::model::{builder, level, problem};
use crate::space::validity;

type Columns = Vec<(i64, i64, core_column::Integrality)>;
type Rows = Vec<(Vec<i64>, row::Range)>;

const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;
const INTEGER: core_column::Integrality = core_column::Integrality::Integer;

// A problem written densely, minimising `costs`, and its node LP.
fn node(columns: &Columns, rows: &Rows, costs: &[i64]) -> lp::NodeLp {
    lp::NodeLp::new(formulation::Formulation::new(Arc::new(written(columns, rows, costs))).unwrap())
}

// A problem written densely, minimising `costs`.
fn written(columns: &Columns, rows: &Rows, costs: &[i64]) -> problem::MipProblem {
    let mut built = builder::Builder::new();
    for (lower, upper, integrality) in columns {
        built
            .column(
                engine_column::Bounds::new(*lower, *upper).unwrap(),
                *integrality,
            )
            .unwrap();
    }
    for (slot, (terms, range)) in rows.iter().enumerate() {
        built
            .row(
                dense(terms),
                *range,
                core_row::Origin::Model(core_row::Tag::new(slot as u32)),
            )
            .unwrap();
    }
    let objective = built.objective(dense(costs)).unwrap();
    built
        .level(level::Level::new(
            objective,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

    built.build()
}

fn dense(values: &[i64]) -> Vec<(core_column::Id, i64)> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| **value != 0)
        .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
        .collect()
}

fn terms(lp: &lp::NodeLp, values: &[i64]) -> Vec<(column::Id, i64)> {
    lp.formulation()
        .map()
        .columns()
        .zip(values)
        .filter(|(_, value)| **value != 0)
        .map(|((id, _), value)| (id, *value))
        .collect()
}

// A record's row, appended with the problem's validity, as the pool's rows hold.
fn pooled(lp: &mut lp::NodeLp, at: u32, values: &[i64], upper: i64) -> cut::RowRef {
    let record = cut::RowRef::Pool(cut::PoolRef::new(at));
    let validity = lp.formulation().problem().validity();
    let row = terms(lp, values);
    let appended = lp.append(&row, upper, validity, Some(record)).unwrap();
    assert!(matches!(appended, lp::Appended::Applied(_)));

    record
}

// The LP solved to its optimum: the pivots it took and the exact bound's value.
fn solve(lp: &mut lp::NodeLp) -> (u64, milp_simplex::exact::Value) {
    let before = lp.engine().counters().pivots;
    let value = match lp
        .engine_mut()
        .solve(solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(100_000),
            },
            cutoff: None,
            bound: solve::Bound::Asked,
        })
        .unwrap()
    {
        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap().value(),
        other => panic!("not optimal: {other:?}"),
    };

    (lp.engine().counters().pivots - before, value)
}

// A small seeded generator for the random programs below.
struct Draw(u64);

impl Draw {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

// Deactivating only cut rows whose logicals are basic at the optimum widens basic boxes alone,
// so the basis stays primal and dual feasible: the solve after it takes no pivot and reaches the
// same exact bound, on random programs with random cut rows, slack ones and tight ones.
#[test]
fn deactivating_basic_rows_takes_no_pivot() {
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    let mut purged = 0;
    for _ in 0..300 {
        let count = 3 + draw.next(4) as usize;
        let columns: Columns = (0..count)
            .map(|_| (0, 1 + draw.next(9) as i64, CONTINUOUS))
            .collect();
        let rows: Rows = (0..2 + draw.next(3))
            .map(|_| {
                let values: Vec<i64> = (0..count).map(|_| draw.next(5) as i64).collect();
                let demand = values.iter().sum::<i64>() / 3;
                (values, row::Range::AtLeast(demand))
            })
            .collect();
        let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();
        let mut lp = node(&columns, &rows, &costs);
        let _ = solve(&mut lp);
        let records: Vec<cut::RowRef> = (0..1 + draw.next(5) as u32)
            .map(|at| {
                let values: Vec<i64> = (0..count).map(|_| draw.next(4) as i64).collect();
                let reach: i64 = values
                    .iter()
                    .zip(&columns)
                    .map(|(value, (_, upper, _))| value * upper)
                    .sum();
                pooled(
                    &mut lp,
                    at,
                    &values,
                    reach.max(1) * (1 + draw.next(3) as i64) / 3,
                )
            })
            .collect();
        let (_, before) = solve(&mut lp);
        let iterate = lp.engine().iterate().unwrap();
        let basic: Vec<cut::RowRef> = records
            .iter()
            .copied()
            .filter(|at| {
                let id = lp.current(lp.row(*at).unwrap()).unwrap();
                iterate.row_status(id) == Some(basis::Status::Basic)
            })
            .collect();
        if basic.is_empty() {
            continue;
        }

        lp.deactivate(&basic).unwrap();
        let (pivots, after) = solve(&mut lp);
        assert_eq!(pivots, 0, "{columns:?} {rows:?}");
        assert_eq!(after, before);
        assert_eq!(lp.deactivated(), basic.len());
        purged += 1;
    }

    assert!(purged > 100, "{purged} programs with basic cut rows");
}

// Multipliers proved before a row call are refused after it; a multiplier on a cut row that is
// no record's is an invariant error; a record's row holds where the record does. A row named in
// an engine since rebuilt is refused, never read as another row, and the rebuild drops exactly
// the deactivated rows, whose records the pool takes.
#[test]
fn stale_proofs_and_stale_rows_are_refused() {
    let columns: Columns = vec![(0, 10, CONTINUOUS), (0, 10, CONTINUOUS), (0, 1, INTEGER)];
    let rows: Rows = vec![
        (vec![1, 1, 0], row::Range::AtMost(15)),
        (vec![0, 1, 1], row::Range::AtLeast(1)),
    ];
    let mut lp = node(&columns, &rows, &[-1, -1, 1]);
    let tight = pooled(&mut lp, 0, &[1, 0, 0], 3);
    let slack = pooled(&mut lp, 1, &[0, 0, 1], 1);
    let _ = solve(&mut lp);
    let (binding, listed) = {
        let (_, engine) = lp.parts();
        let outcome = engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        let outcome::Outcome::Optimal(view) = outcome else {
            panic!("optimal");
        };
        let _ = view.safe().unwrap();
        let (binding, listed) = view.safe_multipliers().unwrap().unwrap();
        (binding, listed.to_vec())
    };
    let proved = lp.proved(binding, &listed).unwrap();
    assert_eq!(proved.reach(), validity::Reach::AllLevels);
    assert!(
        listed
            .iter()
            .any(|(id, _)| Some(*id) == lp.row(tight).map(|row| row.id()))
    );

    lp.deactivate(&[slack]).unwrap();
    assert!(lp.proved(binding, &listed).is_err(), "a stale proof");
    assert!(lp.engine().multipliers().is_none());

    let before = lp.row(tight).unwrap();
    let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
    let held = crate::model::row::Id::new(0);
    let _ = lp
        .switch(&[held], &boxes, work::Weights::default())
        .unwrap();
    assert!(lp.current(before).is_err(), "a row of the engine replaced");
    let after = lp.row(tight).unwrap();
    assert_eq!(after.generation(), before.generation() + 1);
    assert!(lp.current(after).is_ok());
    assert_eq!(lp.row(slack), None);
    assert_eq!(lp.take_left(), vec![slack]);
    assert_eq!(lp.deactivated(), 0);
    assert_eq!(lp.formulation().cuts(level::Id::new(0)), 1);

    // A cut row of no record: a bound that leans on it names a row that is neither.
    let mut bare = node(&columns, &rows, &[-1, -1, 1]);
    let row = terms(&bare, &[1, 0, 0]);
    let every = bare.formulation().problem().validity();
    let _ = bare.append(&row, 3, every, None).unwrap();
    let (_, engine) = bare.parts();
    let outcome = engine
        .solve(solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(100),
            },
            cutoff: None,
            bound: solve::Bound::Asked,
        })
        .unwrap();
    let outcome::Outcome::Optimal(view) = outcome else {
        panic!("optimal");
    };
    let _ = view.safe().unwrap();
    let (binding, listed) = view.safe_multipliers().unwrap().unwrap();
    let listed = listed.to_vec();
    assert!(bare.proved(binding, &listed).is_err(), "a row of no record");
}

// A copy of the node LP leaves the deactivated rows out: it holds the active rows, maps the
// records it kept to their new rows, and reaches the bound the node LP reaches with them
// deactivated.
#[test]
fn a_copy_holds_the_active_rows_only() {
    let columns: Columns = vec![(0, 4, CONTINUOUS), (0, 4, CONTINUOUS), (0, 4, CONTINUOUS)];
    let rows: Rows = vec![(vec![1, 1, 1], row::Range::AtLeast(5))];
    let mut lp = node(&columns, &rows, &[3, 2, 1]);
    let first = pooled(&mut lp, 0, &[0, 0, 1], 3);
    let second = pooled(&mut lp, 1, &[0, 1, 1], 6);
    let third = pooled(&mut lp, 2, &[1, 1, 0], 7);
    let _ = solve(&mut lp);
    lp.deactivate(&[first]).unwrap();
    let (_, value) = solve(&mut lp);
    let objective = lp
        .formulation()
        .objective(level::Id::new(0))
        .unwrap()
        .clone();

    let mut copy = lp.trial(&objective).unwrap();
    assert_eq!(
        copy.formulation().rows().len(),
        lp.formulation().rows().len() - 1
    );
    assert_eq!(copy.formulation().cuts(level::Id::new(0)), 2);
    assert_eq!(copy.row(first), None);
    for record in [second, third] {
        let row = copy.row(record).unwrap();
        assert_eq!(row.generation(), 0);
        assert!(copy.current(row).is_ok());
    }
    let (_, copied) = solve(&mut copy);
    assert_eq!(copied, value);
}

// A deactivated cut row's engine box is its activity range, so propagation over it tightens
// nothing; active, the same row tightens its column. Its own side stays the side it was appended
// with.
#[test]
fn propagation_over_a_deactivated_row_tightens_nothing() {
    let columns: Columns = vec![(0, 1, INTEGER), (0, 1, INTEGER), (0, 1, INTEGER)];
    let rows: Rows = vec![(vec![1, 1, 1], row::Range::AtLeast(1))];
    let mut lp = node(&columns, &rows, &[1, 1, 1]);
    let link = pooled(&mut lp, 0, &[1, -1, 0], 0);
    let ids: Vec<column::Id> = lp.formulation().map().columns().map(|(id, _)| id).collect();
    let start = domain::Domain::new(vec![
        domain::Interval::new(0, 1),
        domain::Interval::new(0, 0),
        domain::Interval::new(0, 1),
    ]);
    let grain = work::Grain::new(
        work::Units::new(u64::MAX / 4),
        work::Units::new(u64::MAX / 4),
    );
    let upper = |lp: &lp::NodeLp| {
        let propagator = propagation::Propagator::new(
            lp.formulation(),
            level::Id::new(0),
            work::Weights::default(),
            grain,
        );
        match propagator.run(lp.engine(), &start) {
            propagation::Propagated::Tightened { domain, .. } => {
                domain.of(*ids.first().unwrap()).unwrap().upper()
            }
            propagation::Propagated::Empty { .. } => panic!("a point is left"),
        }
    };

    assert_eq!(upper(&lp), 0, "the active row fixes its column");
    lp.deactivate(&[link]).unwrap();
    assert_eq!(upper(&lp), 1, "the deactivated row tightens nothing");
    let row = lp
        .formulation()
        .rows()
        .iter()
        .find(|row| Some(row.id()) == lp.row(link).map(|row| row.id()))
        .unwrap();
    assert_eq!(row.clipped(), Some(domain::Interval::new(-1, 0)));
}

// The test of whether a row can be deactivated mirrors the engine's: a row whose activity range
// over the model's boxes passes the engine's magnitude limit is not freeable, and the engine
// refuses to deactivate it, the call an invariant error that leaves the row active; a row within
// the limit is freeable and deactivated.
#[test]
fn the_freeable_test_mirrors_the_engine() {
    let huge = engine_column::Bounds::LIMIT / 2;
    let columns: Columns = vec![(0, huge, CONTINUOUS), (0, 1, INTEGER)];
    let rows: Rows = vec![(vec![1, 1], row::Range::AtLeast(1))];
    let mut lp = node(&columns, &rows, &[1, 1]);
    let wide = terms(&lp, &[4, 1]);
    let narrow = terms(&lp, &[1, 1]);

    assert!(!lp.formulation().freeable(&wide));
    assert!(lp.formulation().freeable(&narrow));
    let sticky = pooled(&mut lp, 0, &[4, 1], huge);
    let free = pooled(&mut lp, 1, &[1, 1], huge);
    assert!(lp.deactivate(&[sticky]).is_err());
    assert!(!lp.is_deactivated(sticky));
    lp.deactivate(&[free]).unwrap();
    assert!(lp.is_deactivated(free));
}

mod holding {
    mod born {
        use std::sync::Arc;

        use milp_simplex::{bound, outcome, row as engine_row, solve};

        use crate::control::work;
        use crate::lp::{self, tests};
        use crate::lp::{boxes, formulation, hold};
        use crate::model::{problem, row};

        pub(super) fn full(problem: &problem::MipProblem) -> lp::NodeLp {
            lp::NodeLp::new(formulation::Formulation::new(Arc::new(problem.clone())).unwrap())
        }

        pub(super) fn holding(problem: &problem::MipProblem, out: &[row::Id]) -> lp::NodeLp {
            lp::NodeLp::new(
                formulation::Formulation::holding(Arc::new(problem.clone()), out).unwrap(),
            )
        }

        // A random program of rows of every kind of range, each within reach of the boxes.
        pub(super) fn drawn(draw: &mut tests::Draw) -> (tests::Columns, tests::Rows, Vec<i64>) {
            let count = 3 + draw.next(3) as usize;
            let columns: tests::Columns = (0..count)
                .map(|slot| {
                    let kind = match slot % 2 {
                        0 => tests::INTEGER,
                        _ => tests::CONTINUOUS,
                    };
                    (0, 1 + draw.next(6) as i64, kind)
                })
                .collect();
            let rows: tests::Rows = (0..3 + draw.next(4))
                .map(|_| {
                    let terms: Vec<i64> = (0..count).map(|_| draw.next(7) as i64 - 2).collect();
                    let most: i64 = terms
                        .iter()
                        .zip(&columns)
                        .map(|(a, (_, upper, _))| (*a).max(0) * upper)
                        .sum();
                    let least: i64 = terms
                        .iter()
                        .zip(&columns)
                        .map(|(a, (_, upper, _))| (*a).min(0) * upper)
                        .sum();
                    let within = least + draw.next((most - least + 1) as u64) as i64;
                    let range = match draw.next(4) {
                        0 => engine_row::Range::AtMost(within),
                        1 => engine_row::Range::AtLeast(within),
                        2 => engine_row::Range::Equal(within),
                        _ => engine_row::Range::between(least.min(within - 1), within).unwrap(),
                    };
                    (terms, range)
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| draw.next(9) as i64 - 4).collect();

            (columns, rows, costs)
        }

        // A row left out when the engine is built is out of the engine and of its ids, held at exactly
        // the range the engine gives its logical when it is built with the row, with every other row at
        // the id a problem without it gives; and with no row named the formulation is the one `new`
        // builds.
        #[test]
        fn a_row_left_out_at_the_build_is_held_at_the_range_the_engine_would_give_it() {
            let mut draw = tests::Draw(0x243f_6a88_85a3_08d3);
            let mut held = 0;
            for _ in 0..300 {
                let (columns, rows, costs) = drawn(&mut draw);
                let problem = tests::written(&columns, &rows, &costs);
                let whole = full(&problem);
                let out: Vec<row::Id> = (0..rows.len() as u32)
                    .filter(|_| draw.next(2) == 0)
                    .map(row::Id::new)
                    .collect();
                let born = holding(&problem, &out);
                let none = holding(&problem, &[]);

                assert_eq!(none.formulation().ids(), whole.formulation().ids());
                assert_eq!(none.formulation().rows(), whole.formulation().rows());
                assert!(none.formulation().held().is_empty());

                let listed: Vec<row::Id> = born
                    .formulation()
                    .held()
                    .iter()
                    .map(|held| held.row())
                    .collect();
                assert_eq!(listed, out);
                assert_eq!(
                    born.formulation().rows().len(),
                    rows.len() - out.len(),
                    "{rows:?} less {out:?}"
                );
                for listed in born.formulation().held() {
                    let engine = whole.formulation().ids().row(listed.row()).unwrap();
                    let bounds = whole.engine().bounds(bound::Target::Row(engine)).unwrap();

                    assert_eq!(listed.cause(), hold::Cause::Birth);
                    assert_eq!(born.formulation().ids().row(listed.row()), None);
                    assert_eq!(
                        (listed.interval().lower(), listed.interval().upper()),
                        (bounds.lower(), bounds.upper()),
                        "{rows:?} row {:?}",
                        listed.row()
                    );
                    held += 1;
                }
                let kept: Vec<u32> = (0..rows.len() as u32)
                    .filter_map(|slot| born.formulation().ids().row(row::Id::new(slot)))
                    .map(|engine| engine.get())
                    .collect();
                assert_eq!(kept, (0..kept.len() as u32).collect::<Vec<_>>());
            }

            assert!(held > 300, "{held} rows held");
        }

        // The LP without the rows is a relaxation, and with each loaded it is the whole LP again: the
        // row at the range it was held at, and the optimum's exact bound the whole LP's.
        #[test]
        fn rows_held_from_the_build_load_back_to_the_whole_lp() {
            let mut draw = tests::Draw(0x1319_8a2e_0370_7344);
            let mut solved = 0;
            for _ in 0..300 {
                let (columns, rows, costs) = drawn(&mut draw);
                let problem = tests::written(&columns, &rows, &costs);
                let out: Vec<row::Id> = (0..rows.len() as u32).map(row::Id::new).collect();
                let mut whole = full(&problem);
                let mut born = holding(&problem, &out);
                let level = crate::model::level::Id::new(0);
                let objective = whole.formulation().objective(level).unwrap().id();
                whole.engine_mut().activate(objective).unwrap();
                born.engine_mut().activate(objective).unwrap();
                let Some(best) = attempt(&mut whole) else {
                    continue;
                };

                let relaxed = attempt(&mut born).unwrap();
                assert!(relaxed.ceil() <= best.ceil(), "{rows:?}");
                let loaded = born.reload(&out).unwrap();
                assert_eq!(loaded.len(), out.len());
                assert!(born.formulation().held().is_empty());
                for (row, engine) in &loaded {
                    let at = whole.formulation().ids().row(*row).unwrap();
                    assert_eq!(born.formulation().ids().row(*row), Some(*engine));
                    assert_eq!(
                        born.engine().bounds(bound::Target::Row(*engine)),
                        whole.engine().bounds(bound::Target::Row(at)),
                    );
                }
                assert_eq!(attempt(&mut born), Some(best), "{rows:?}");
                solved += 1;
            }

            assert!(solved > 100, "{solved} programs with a point");
        }

        // A rebuild holds the rows it is given again, each held out at the build and loaded since: they
        // leave the engine as held out from its build, at the range they were born with, and the LP is
        // the one the build gave, whose optimum it reaches, and with the rows loaded again the whole LP;
        // with none given the loaded rows stay in. The
        // rows held out at the build are remembered through the loads and the rebuild.
        #[test]
        fn a_rebuild_holds_loaded_rows_out_again_as_at_the_build() {
            let mut draw = tests::Draw(0xa409_3822_299f_31d0);
            let mut solved = 0;
            for _ in 0..300 {
                let (columns, rows, costs) = drawn(&mut draw);
                let problem = tests::written(&columns, &rows, &costs);
                let out: Vec<row::Id> = (0..rows.len() as u32).map(row::Id::new).collect();
                let again: Vec<row::Id> =
                    out.iter().copied().filter(|_| draw.next(2) == 0).collect();
                let level = crate::model::level::Id::new(0);
                let fresh = holding(&problem, &out);
                let born = |lp: &lp::NodeLp| {
                    let held: Vec<(row::Id, i64, i64)> = lp
                        .formulation()
                        .held()
                        .iter()
                        .map(|held| (held.row(), held.interval().lower(), held.interval().upper()))
                        .collect();
                    held
                };
                let at_build = born(&fresh);
                let rebuilt = |held: &[row::Id]| {
                    let mut lp = holding(&problem, &out);
                    lp.reload(&again).unwrap();
                    let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
                    lp.rebuild(level, held, &boxes, work::Weights::default())
                        .unwrap();
                    let objective = lp.formulation().objective(level).unwrap().id();
                    lp.engine_mut().activate(objective).unwrap();
                    lp
                };

                let mut held = rebuilt(&again);
                assert_eq!(held.formulation().born(), out.as_slice());
                assert_eq!(born(&held), at_build, "{rows:?}");
                assert!(
                    held.formulation()
                        .held()
                        .iter()
                        .all(|held| held.cause() == hold::Cause::Birth)
                );
                assert_eq!(held.formulation().rows().len(), 0);
                let mut kept = rebuilt(&[]);
                let left: Vec<row::Id> = kept
                    .formulation()
                    .held()
                    .iter()
                    .map(|held| held.row())
                    .collect();
                let expected: Vec<row::Id> = out
                    .iter()
                    .copied()
                    .filter(|row| !again.contains(row))
                    .collect();
                assert_eq!(left, expected);
                assert_eq!(kept.formulation().born(), out.as_slice());
                let mut fresh = fresh;
                let objective = fresh.formulation().objective(level).unwrap().id();
                fresh.engine_mut().activate(objective).unwrap();
                let Some(relaxed) = attempt(&mut fresh) else {
                    continue;
                };

                // Safe bounds from two bases may part in their last bits; their ceilings may not.
                let ceiling =
                    |value: Option<milp_simplex::exact::Value>| value.map(|value| value.ceil());
                assert_eq!(
                    ceiling(attempt(&mut held)),
                    ceiling(Some(relaxed)),
                    "{rows:?}"
                );
                held.reload(&out).unwrap();
                kept.reload(&out).unwrap();
                assert_eq!(
                    ceiling(attempt(&mut held)),
                    ceiling(attempt(&mut kept)),
                    "{rows:?}"
                );
                solved += 1;
            }

            assert!(solved > 100, "{solved} programs with a point");
        }

        // The LP's optimum, none when no point meets its rows.
        pub(super) fn attempt(lp: &mut lp::NodeLp) -> Option<milp_simplex::exact::Value> {
            match lp
                .engine_mut()
                .solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(100_000),
                    },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                })
                .unwrap()
            {
                outcome::Outcome::Optimal(view) => Some(view.safe().unwrap().unwrap().value()),
                _ => None,
            }
        }

        // A row no point of the boxes meets is the engine's to refuse whether or not it is named to be
        // left out: named, it stays in, and the build fails as it always has.
        #[test]
        fn a_row_out_of_reach_named_out_is_refused_as_with_it_in() {
            let base = tests::written(
                &vec![(0, 5, tests::INTEGER), (0, 1, tests::INTEGER)],
                &vec![(vec![1, 5], engine_row::Range::AtMost(5))],
                &[1, 1],
            );
            let listed = base.rows().get(row::Id::new(0)).unwrap();
            let unreachable = problem::MipProblem::new(
                base.columns().clone(),
                row::Rows::new(vec![
                    listed.clone(),
                    row::Row::new(
                        listed.terms().to_vec(),
                        engine_row::Range::AtLeast(11),
                        listed.origin(),
                    ),
                ]),
                base.indicators().clone(),
                base.objectives().clone(),
                base.tie().clone(),
                base.priorities().clone(),
                base.annotations().clone(),
            );
            let whole = formulation::Formulation::new(Arc::new(unreachable.clone()));
            let named =
                formulation::Formulation::holding(Arc::new(unreachable), &[row::Id::new(1)]);

            assert!(
                matches!(whole, Err(problem::Error::Unreachable)),
                "{whole:?}"
            );
            assert!(
                matches!(named, Err(problem::Error::Unreachable)),
                "{named:?}"
            );
        }

        // A row whose coefficient is past the engine's largest is within reach of the boxes, so nothing
        // about its range refuses it; named out it is refused at the build as with it in, not when a
        // point first loads it.
        #[test]
        fn a_row_with_a_coefficient_past_the_engines_named_out_is_refused_as_with_it_in() {
            let past = milp_simplex::coefficient::Coefficient::LIMIT * 2;
            let wide = tests::written(
                &vec![(0, past, tests::INTEGER), (0, 1, tests::INTEGER)],
                &vec![
                    (vec![1, 1], engine_row::Range::AtMost(past)),
                    (vec![1, past], engine_row::Range::AtMost(past)),
                ],
                &[1, 1],
            );
            let whole = formulation::Formulation::new(Arc::new(wide.clone()));
            let named =
                formulation::Formulation::holding(Arc::new(wide.clone()), &[row::Id::new(1)]);
            let other = formulation::Formulation::holding(Arc::new(wide), &[row::Id::new(0)]);

            assert!(matches!(whole, Err(problem::Error::Engine)), "{whole:?}");
            assert!(matches!(named, Err(problem::Error::Engine)), "{named:?}");
            assert!(matches!(other, Err(problem::Error::Engine)), "{other:?}");
        }
    }

    mod inplace {
        use milp_simplex::bound;

        use super::born;
        use crate::control::work;
        use crate::lp::{self, tests};
        use crate::lp::{accounting, boxes, hold};
        use crate::model::row;

        // The node LP of a drawn program at its optimum with the level's objective active, and the rows
        // to hold, about half of them; none when the program has no point.
        fn solved(
            draw: &mut tests::Draw,
        ) -> Option<(lp::NodeLp, Vec<row::Id>, milp_simplex::exact::Value, String)> {
            let (columns, rows, costs) = born::drawn(draw);
            let problem = tests::written(&columns, &rows, &costs);
            let mut lp = born::full(&problem);
            let level = crate::model::level::Id::new(0);
            let objective = lp.formulation().objective(level).unwrap().id();
            lp.engine_mut().activate(objective).unwrap();
            let best = born::attempt(&mut lp)?;
            let out: Vec<row::Id> = (0..rows.len() as u32)
                .filter(|_| draw.next(2) == 0)
                .map(row::Id::new)
                .collect();

            Some((lp, out, best, format!("{rows:?}")))
        }

        // Safe bounds from two bases may part in their last bits; their ceilings may not.
        fn ceiling(value: Option<milp_simplex::exact::Value>) -> Option<Option<i128>> {
            value.map(|value| value.ceil())
        }

        // Rows held in place at a warm optimum, their logicals basic or not, stay in the engine at the
        // ids they had and leave the formulation's rows, its ids and the boxes' rows; the LP is then the
        // one built without them, whose optimum it reaches, and each loaded back is the row it was, at
        // its id and box, the formulation's rows and ids as before, and the whole LP's optimum again.
        #[test]
        fn rows_held_in_place_are_the_lp_without_them_and_load_back_to_the_whole_lp() {
            let mut draw = tests::Draw(0x082e_fa98_ec4e_6c89);
            let (mut solved_count, mut nonbasic) = (0, 0);
            for _ in 0..300 {
                let Some((mut lp, out, best, shown)) = solved(&mut draw) else {
                    continue;
                };
                let problem = lp.formulation().problem().clone();
                let rows = lp.formulation().rows().to_vec();
                let ids = lp.formulation().ids().clone();
                let engine_rows = lp.engine().model().rows();
                let before: Vec<_> = rows
                    .iter()
                    .map(|row| lp.engine().bounds(bound::Target::Row(row.id())))
                    .collect();
                let iterate = lp.engine().iterate().unwrap();
                nonbasic += out
                    .iter()
                    .filter(|row| {
                        iterate.row_status(ids.row(**row).unwrap())
                            != Some(milp_simplex::basis::Status::Basic)
                    })
                    .count();
                let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

                let (held, went) = lp.hold_in_place(&out, &boxes).unwrap();
                assert_eq!(went, out.len(), "{shown}");
                assert_eq!(lp.formulation().in_place(), out.len());
                assert_eq!(lp.engine().model().rows(), engine_rows);
                assert_eq!(lp.formulation().rows().len(), rows.len() - out.len());
                for listed in lp.formulation().held() {
                    let id = ids.row(listed.row()).unwrap();
                    assert_eq!(listed.place(), hold::Place::Deactivated(id));
                    assert_eq!(lp.formulation().ids().row(listed.row()), None);
                    assert_eq!(held.row(id), None);
                    assert_eq!(listed.interval(), boxes.problem_row(listed.row()).unwrap());
                }
                assert_eq!(held.problem_rows(), boxes.problem_rows());
                let relaxed = born::attempt(&mut lp).unwrap();
                let mut born = born::holding(&problem, &out);
                let objective = born
                    .formulation()
                    .objective(crate::model::level::Id::new(0))
                    .unwrap()
                    .id();
                born.engine_mut().activate(objective).unwrap();
                assert_eq!(
                    ceiling(Some(relaxed)),
                    ceiling(born::attempt(&mut born)),
                    "{shown}"
                );
                assert!(relaxed.ceil() <= best.ceil(), "{shown}");

                let loaded = lp.reload(&out).unwrap();
                let expected: Vec<_> = out
                    .iter()
                    .map(|row| (*row, ids.row(*row).unwrap()))
                    .collect();
                assert_eq!(loaded, expected);
                assert!(lp.formulation().held().is_empty());
                assert_eq!(lp.formulation().rows(), rows.as_slice());
                assert_eq!(lp.formulation().ids(), &ids);
                let after: Vec<_> = rows
                    .iter()
                    .map(|row| lp.engine().bounds(bound::Target::Row(row.id())))
                    .collect();
                assert_eq!(after, before, "{shown}");
                assert_eq!(
                    ceiling(born::attempt(&mut lp)),
                    ceiling(Some(best)),
                    "{shown}"
                );
                solved_count += 1;
            }

            assert!(solved_count > 100, "{solved_count} programs with a point");
            assert!(
                nonbasic > 50,
                "{nonbasic} rows held with a nonbasic logical"
            );
        }

        // A trial copy of an LP with rows held in place holds them out of its own engine, which has only
        // the active rows, and reaches the same optimum; a rebuild drops them from the engine the same
        // way, as held out, and loading them back gives the whole LP. The work is priced at the engine's
        // rows, the rows held in place among them.
        #[test]
        fn a_copy_and_a_rebuild_hold_the_rows_held_in_place_out_of_their_engines() {
            let mut draw = tests::Draw(0x4528_21e6_38d0_1377);
            let mut solved_count = 0;
            let level = crate::model::level::Id::new(0);
            for _ in 0..300 {
                let Some((mut lp, out, best, shown)) = solved(&mut draw) else {
                    continue;
                };
                let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
                let (held, _) = lp.hold_in_place(&out, &boxes).unwrap();
                let reading = lp.counters();
                let relaxed = born::attempt(&mut lp).unwrap();
                assert_eq!(
                    lp.spent(work::Weights::default(), reading),
                    accounting::Spent::between(
                        reading.counters(),
                        lp.engine().counters(),
                        work::Weights::default(),
                        u64::from(lp.engine().model().rows()),
                    )
                );

                let objective = lp.formulation().objective(level).unwrap().clone();
                let mut copy = lp.trial(&objective).unwrap();
                assert_eq!(
                    copy.engine().model().rows() as usize,
                    lp.formulation().rows().len()
                );
                assert_eq!(copy.formulation().in_place(), 0);
                assert_eq!(copy.formulation().held().len(), out.len());
                assert!(
                    copy.formulation()
                        .held()
                        .iter()
                        .all(|listed| listed.place() == hold::Place::Out)
                );
                assert_eq!(
                    ceiling(born::attempt(&mut copy)),
                    ceiling(Some(relaxed)),
                    "{shown}"
                );

                let (_, _) = lp
                    .rebuild(level, &[], &held, work::Weights::default())
                    .unwrap();
                let objective = lp.formulation().objective(level).unwrap().id();
                lp.engine_mut().activate(objective).unwrap();
                assert_eq!(lp.formulation().in_place(), 0);
                assert_eq!(lp.formulation().held().len(), out.len());
                assert_eq!(
                    lp.engine().model().rows() as usize,
                    lp.formulation().rows().len()
                );
                assert_eq!(
                    ceiling(born::attempt(&mut lp)),
                    ceiling(Some(relaxed)),
                    "{shown}"
                );
                lp.reload(&out).unwrap();
                assert_eq!(
                    ceiling(born::attempt(&mut lp)),
                    ceiling(Some(best)),
                    "{shown}"
                );
                solved_count += 1;
            }

            assert!(solved_count > 100, "{solved_count} programs with a point");
        }
    }

    mod levels {
        use milp_simplex::{bound, row};

        use crate::control::work;
        use crate::cut;
        use crate::lp;
        use crate::lp::tests as base;
        use crate::lp::{boxes, change, trail};
        use crate::model::level;
        use crate::space::validity;

        // A record's row appended with the validity given.
        fn scoped(
            lp: &mut lp::NodeLp,
            at: u32,
            values: &[i64],
            upper: i64,
            validity: validity::Validity,
        ) -> cut::RowRef {
            let record = cut::RowRef::Pool(cut::PoolRef::new(at));
            let row = base::terms(lp, values);
            let appended = lp.append(&row, upper, validity, Some(record)).unwrap();
            assert!(matches!(appended, lp::Appended::Applied(_)));

            record
        }

        fn at_cutoff(slot: u32) -> validity::Validity {
            level::View::new(level::Id::new(slot), level::Position::Earlier).at_cutoff()
        }

        // The rebuild for the next level drops every cut row its scope leaves out, active or
        // deactivated, and every deactivated row, hands their records to the pool, keeps the rows of
        // every level at new ids and puts the boxes read before it back, a held box included: the LP it
        // leaves reaches the bound of a node LP built with the kept rows alone.
        #[test]
        fn a_rebuild_for_a_level_drops_the_rows_out_of_its_scope() {
            let columns: base::Columns = vec![(0, 4, base::CONTINUOUS); 3];
            let rows: base::Rows = vec![(vec![1, 1, 1], row::Range::AtLeast(5))];
            let (first, next) = (level::Id::new(0), level::Id::new(1));
            let mut lp = base::node(&columns, &rows, &[3, 2, 1]);
            let every = lp.formulation().problem().validity();
            let kept = scoped(&mut lp, 0, &[0, 0, 1], 3, every);
            let tied = scoped(&mut lp, 1, &[0, 1, 1], 4, at_cutoff(0));
            let parked = scoped(&mut lp, 2, &[1, 1, 0], 7, at_cutoff(0));
            let idle = scoped(&mut lp, 3, &[1, 0, 0], 4, every);
            lp.deactivate(&[parked, idle]).unwrap();
            assert_eq!(lp.validity(), Some(at_cutoff(0)));
            assert_eq!(lp.formulation().cuts(first), 4);
            assert_eq!(lp.formulation().cuts(next), 2);
            let x = *base::terms(&lp, &[1, 0, 0])
                .first()
                .map(|(id, _)| id)
                .unwrap();
            let _ = lp.tighten(
                &[change::Change::new(x, bound::Side::Upper, 2)],
                trail::Reason::Branch,
                0,
            );
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            let before = lp.row(kept).unwrap();
            let _ = lp
                .rebuild(next, &[], &boxes, work::Weights::default())
                .unwrap();
            assert!(lp.current(before).is_err(), "a row of the engine replaced");
            assert_eq!(lp.row(kept).unwrap().generation(), before.generation() + 1);
            for gone in [tied, parked, idle] {
                assert_eq!(lp.row(gone), None);
            }
            assert_eq!(lp.take_left(), vec![tied, parked, idle]);
            assert_eq!(lp.deactivated(), 0);
            assert_eq!(
                lp.validity().map(|held| held.reach()),
                Some(validity::Reach::AllLevels)
            );
            assert!(lp.formulation().rows().iter().all(|row| row.holds_at(next)));
            assert_eq!(lp.formulation().rows().len(), 2);
            let bounds = lp
                .engine()
                .bounds(bound::Target::Column(x.column()))
                .unwrap();
            assert_eq!((bounds.lower(), bounds.upper()), (0, 2));
            let (_, value) = base::solve(&mut lp);

            let mut fresh = base::node(&columns, &rows, &[3, 2, 1]);
            let _ = scoped(&mut fresh, 0, &[0, 0, 1], 3, every);
            let _ = fresh.tighten(
                &[change::Change::new(x, bound::Side::Upper, 2)],
                trail::Reason::Branch,
                0,
            );
            let (_, expected) = base::solve(&mut fresh);
            assert_eq!(value, expected);
        }

        // At the level its rows hold at, a rebuild drops only the deactivated rows, as a switch that
        // holds no problem row out does.
        #[test]
        fn a_rebuild_at_the_rows_own_level_drops_only_the_deactivated_rows() {
            let columns: base::Columns = vec![(0, 4, base::CONTINUOUS); 3];
            let rows: base::Rows = vec![(vec![1, 1, 1], row::Range::AtLeast(5))];
            let first = level::Id::new(0);
            let mut lp = base::node(&columns, &rows, &[3, 2, 1]);
            let tied = scoped(&mut lp, 0, &[0, 1, 1], 4, at_cutoff(0));
            let parked = scoped(&mut lp, 1, &[1, 1, 0], 7, at_cutoff(0));
            lp.deactivate(&[parked]).unwrap();
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            let _ = lp
                .rebuild(first, &[], &boxes, work::Weights::default())
                .unwrap();
            assert!(lp.row(tied).is_some());
            assert_eq!(lp.take_left(), vec![parked]);
            assert_eq!(lp.validity(), Some(at_cutoff(0)));
        }

        // A rebuild that drops nothing carries the basis it stood at with its exact pricing weights, so
        // the new engine weighs no position afresh (no unit BTRAN), and the level's root solve after it
        // starts at that optimum: no pivot, the same exact bound.
        #[test]
        fn a_rebuild_that_drops_nothing_keeps_the_basis_and_its_weights() {
            let columns: base::Columns = vec![(0, 4, base::CONTINUOUS); 3];
            let rows: base::Rows = vec![
                (vec![1, 1, 1], row::Range::AtLeast(5)),
                (vec![2, 1, 0], row::Range::AtLeast(3)),
            ];
            let first = level::Id::new(0);
            let mut lp = base::node(&columns, &rows, &[3, 2, 1]);
            let every = lp.formulation().problem().validity();
            let _ = scoped(&mut lp, 0, &[0, 1, 1], 4, every);
            let _ = scoped(&mut lp, 1, &[1, 0, 1], 5, every);
            let (_, before) = base::solve(&mut lp);
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

            let _ = lp
                .rebuild(first, &[], &boxes, work::Weights::default())
                .unwrap();
            assert_eq!(lp.take_left(), Vec::new());
            assert_eq!(lp.engine().counters().touched.by_purpose.btran.unit, 0);
            let (pivots, after) = base::solve(&mut lp);
            assert_eq!(pivots, 0);
            assert_eq!(after, before);
        }

        // A rebuild's engine starts from the old engine's boxes, so the mirror installs every box read
        // before it, widening as well as narrowing: a column narrowed after the boxes were read stands
        // at its read box again, and the level's root reaches the bound of the LP with that box.
        #[test]
        fn a_rebuild_widens_a_box_narrowed_after_the_boxes_were_read() {
            let columns: base::Columns = vec![(0, 4, base::CONTINUOUS); 3];
            let rows: base::Rows = vec![(vec![1, 1, 1], row::Range::AtLeast(5))];
            let first = level::Id::new(0);
            let mut lp = base::node(&columns, &rows, &[1, 2, 3]);
            let every = lp.formulation().problem().validity();
            let _ = scoped(&mut lp, 0, &[1, 1, 0], 6, every);
            let (_, before) = base::solve(&mut lp);
            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
            let x = *base::terms(&lp, &[1, 0, 0])
                .first()
                .map(|(id, _)| id)
                .unwrap();
            let _ = lp.tighten(
                &[change::Change::new(x, bound::Side::Upper, 1)],
                trail::Reason::Branch,
                0,
            );
            let (_, narrowed) = base::solve(&mut lp);
            assert_ne!(narrowed, before);

            let _ = lp
                .rebuild(first, &[], &boxes, work::Weights::default())
                .unwrap();
            let bounds = lp
                .engine()
                .bounds(bound::Target::Column(x.column()))
                .unwrap();
            assert_eq!((bounds.lower(), bounds.upper()), (0, 4));
            let (_, after) = base::solve(&mut lp);
            assert_eq!(after, before);
        }
    }

    mod started {
        use std::collections::BTreeMap;

        use milp_simplex::{basis, row};

        use crate::lp::tests;
        use crate::space::start;

        // A random covering program over a few columns, some integer, with rows of every kind of range.
        fn drawn(draw: &mut tests::Draw) -> (tests::Columns, tests::Rows, Vec<i64>) {
            let count = 3 + draw.next(6) as usize;
            let columns: tests::Columns = (0..count)
                .map(|_| {
                    let integrality = match draw.next(2) {
                        0 => tests::CONTINUOUS,
                        _ => tests::INTEGER,
                    };
                    (0, 1 + draw.next(9) as i64, integrality)
                })
                .collect();
            let rows: tests::Rows = (0..2 + draw.next(5))
                .map(|_| {
                    let values: Vec<i64> = (0..count).map(|_| draw.next(5) as i64).collect();
                    let reach: i64 = values
                        .iter()
                        .zip(&columns)
                        .map(|(value, (_, upper, _))| value * upper)
                        .sum();
                    let demand = reach / 3;
                    let range = match draw.next(3) {
                        0 => row::Range::AtLeast(demand),
                        1 => {
                            row::Range::between(demand, reach.max(demand) / 2 + demand + 1).unwrap()
                        }
                        _ => row::Range::AtMost(reach.max(1)),
                    };
                    (values, range)
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();

            (columns, rows, costs)
        }

        // The basis read at an optimum, given to a fresh node LP of the same problem, takes it to the
        // same optimum with no pivot; given to a problem that lost a row and a column, or gained a
        // row, mapped by id with what has no match left out, and in random statuses of any count, it
        // loads and the solve reaches the optimum a solve from the engine's own start reaches: the same
        // least whole value above its safe bound, which another final basis can move in its last bits.
        #[test]
        fn a_given_basis_is_only_where_the_solve_starts() {
            let mut draw = tests::Draw(0x2545_f491_4f6c_dd1d);
            let (mut related, mut random) = (0, 0);
            for _ in 0..300 {
                let (columns, rows, costs) = drawn(&mut draw);
                let mut parent = tests::node(&columns, &rows, &costs);
                let (_, optimum) = tests::solve(&mut parent);
                let read = parent.basis().unwrap();
                assert_eq!(read.columns().count(), columns.len());
                assert_eq!(read.rows().count(), rows.len());

                let mut again = tests::node(&columns, &rows, &costs);
                again.start(&read).unwrap();
                let (pivots, value) = tests::solve(&mut again);
                assert_eq!(
                    (pivots, value.ceil()),
                    (0, optimum.ceil()),
                    "{columns:?} {rows:?}"
                );

                // A child without one row and one column, and with one row more at the end.
                let (row, column) = (
                    draw.next(rows.len() as u64) as usize,
                    draw.next(columns.len() as u64) as usize,
                );
                let mut child_columns = columns.clone();
                child_columns.remove(column);
                let mut child_rows: tests::Rows = rows
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| *at != row)
                    .map(|(_, (values, range))| {
                        let mut values = values.clone();
                        values.remove(column);
                        let reach: i64 = values
                            .iter()
                            .zip(&child_columns)
                            .map(|(value, (_, upper, _))| value * upper)
                            .sum();
                        // What the lost column covered no longer can be.
                        let range = match *range {
                            row::Range::AtLeast(demand) => row::Range::AtLeast(demand.min(reach)),
                            row::Range::Between(between) => row::Range::between(
                                between.lower().min(reach),
                                between.upper().max(between.lower().min(reach)),
                            )
                            .unwrap(),
                            other => other,
                        };
                        (values, range)
                    })
                    .collect();
                child_rows.push((
                    child_columns.iter().map(|_| 1).collect(),
                    row::Range::AtMost(child_columns.iter().map(|(_, upper, _)| upper).sum()),
                ));
                let mut child_costs = costs.clone();
                child_costs.remove(column);
                let shifted = |at: usize, gone: usize| match at.cmp(&gone) {
                    std::cmp::Ordering::Less => Some(at),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some(at - 1),
                };
                let mapped = start::Start::new(
                    read.columns()
                        .filter_map(|(id, status)| {
                            let at = shifted(id.slot(), column)?;
                            Some((crate::model::column::Id::new(at as u32), status))
                        })
                        .collect(),
                    read.rows()
                        .filter_map(|(id, status)| {
                            let at = shifted(id.slot(), row)?;
                            Some((crate::model::row::Id::new(at as u32), status))
                        })
                        .collect(),
                );
                let mut cold = tests::node(&child_columns, &child_rows, &child_costs);
                let (_, expected) = tests::solve(&mut cold);
                let mut warm = tests::node(&child_columns, &child_rows, &child_costs);
                warm.start(&mapped).unwrap();
                assert_eq!(
                    tests::solve(&mut warm).1.ceil(),
                    expected.ceil(),
                    "{columns:?} {rows:?}"
                );
                related += 1;

                let statuses = [
                    basis::Status::Basic,
                    basis::Status::Lower,
                    basis::Status::Upper,
                ];
                let mut given = BTreeMap::new();
                for at in 0..columns.len() as u32 {
                    if draw.next(4) > 0 {
                        given.insert(
                            crate::model::column::Id::new(at),
                            *statuses.get(draw.next(3) as usize).unwrap(),
                        );
                    }
                }
                let mut logicals = BTreeMap::new();
                for at in 0..rows.len() as u32 {
                    if draw.next(4) > 0 {
                        logicals.insert(
                            crate::model::row::Id::new(at),
                            *statuses.get(draw.next(3) as usize).unwrap(),
                        );
                    }
                }
                let shuffled = start::Start::new(given, logicals);
                let mut any = tests::node(&columns, &rows, &costs);
                any.start(&shuffled).unwrap();
                assert_eq!(
                    tests::solve(&mut any).1.ceil(),
                    optimum.ceil(),
                    "{columns:?} {rows:?}"
                );
                random += 1;
            }

            assert_eq!((related, random), (300, 300));
        }

        // The basis the engine holds, read with or without an iterate: at an optimum the basis the solve
        // ended at, and after a load, with no iterate to read, exactly the basis given, which the next
        // solve then starts from and finishes at with no pivot.
        #[test]
        fn the_held_basis_is_the_one_the_next_solve_starts_from() {
            let mut draw = tests::Draw(0x6a09_e667_f3bc_c908);
            for _ in 0..200 {
                let (columns, rows, costs) = drawn(&mut draw);
                let mut parent = tests::node(&columns, &rows, &costs);
                let _ = tests::solve(&mut parent);
                let read = parent.basis().unwrap();
                assert_eq!(parent.held_basis(), read, "{columns:?} {rows:?}");

                let mut again = tests::node(&columns, &rows, &costs);
                again.start(&read).unwrap();
                assert_eq!(again.basis(), None);
                assert_eq!(again.held_basis(), read, "{columns:?} {rows:?}");
                let (pivots, _) = tests::solve(&mut again);
                assert_eq!(pivots, 0, "{columns:?} {rows:?}");
            }
        }
    }
}
mod sided_trail {
    mod freed {
        use milp_simplex::{bound, row};

        use super::sided;
        use crate::control::work;
        use crate::lp::propagation::activity;
        use crate::lp::{self, boxes, domain, propagation};
        use crate::model::{column, level, value};
        use crate::space::point;
        use crate::testing::{mixed, rng};

        const SEEDS: u64 = 400;

        // Every point of the program's boxes, all columns at whole values, that meets its rows.
        fn points(mixed: &mixed::Mixed) -> Vec<Vec<i64>> {
            let boxes: Vec<(i64, i64)> = mixed
                .integers
                .iter()
                .chain(&mixed.continuous)
                .copied()
                .collect();
            let every = boxes
                .iter()
                .fold(vec![Vec::new()], |points, (lower, upper)| {
                    points
                        .iter()
                        .flat_map(|point: &Vec<i64>| {
                            (*lower..=*upper).map(move |value| {
                                let mut longer = point.clone();
                                longer.push(value);
                                longer
                            })
                        })
                        .collect()
                });

            every
                .into_iter()
                .filter(|values| mixed.meets(&point::Point::new(values.clone())))
                .collect()
        }

        // The node propagation over the boxes the engine holds now, its free sides as the trail reads
        // them.
        fn propagated(lp: &lp::NodeLp) -> propagation::Propagated {
            let grain = work::Grain::new(
                work::Units::new(u64::MAX / 4),
                work::Units::new(u64::MAX / 4),
            );
            let start =
                domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering())
                    .unwrap();
            propagation::Propagator::new(
                lp.formulation(),
                level::Id::new(0),
                work::Weights::default(),
                grain,
            )
            .run_sided(lp.engine(), &start, &lp.trail().steering())
        }

        // Some sides of drawn programs left free, each stated instead by a row of its own, so the points
        // are the program's: the propagation over the problem and the node propagation never cut one
        // off, and leave a free side free unless a row bounds it; the boxes read every free side as free
        // and every other as the program's; and the root's bound, where there is one, is at most the
        // least value of the first level over the points. Each free side's row bounds it, so the root
        // always has a bound to check.
        #[test]
        fn free_sides_stated_by_rows_keep_every_point() {
            let mut rng = rng::Rng::new(0x5BA, 0);
            let (mut freed, mut bounded, mut propagated_count) = (0, 0, 0);
            for seed in 0..SEEDS {
                let program = mixed::Mixed::draw(seed);
                let width = program.integers.len() + program.continuous.len();
                let free: Vec<(usize, bound::Side)> = (0..width)
                    .flat_map(|slot| {
                        [bound::Side::Lower, bound::Side::Upper]
                            .into_iter()
                            .map(move |side| (slot, side))
                    })
                    .filter(|_| rng.range(0, 2) == 0)
                    .collect();
                if free.is_empty() {
                    continue;
                }
                let Some(problem) = program.freed(&free) else {
                    continue;
                };
                let points = points(&program);
                freed += 1;

                let mut activities = activity::Activities::new(&problem, &[], &[]);
                match activities.propagate(u64::MAX / 4) {
                    activity::Verdict::Empty => assert!(points.is_empty(), "{program:?} {free:?}"),
                    activity::Verdict::Holds | activity::Verdict::Spent => {
                        for slot in 0..width {
                            let (lower, upper) =
                                activities.range(column::Id::new(slot as u32)).unwrap();
                            assert!(
                                points.iter().all(|point| {
                                    let value = i128::from(*point.get(slot).unwrap());
                                    lower <= value && value <= upper
                                }),
                                "column {slot} at [{lower}, {upper}]: {program:?} {free:?}"
                            );
                        }
                    }
                }

                let mut lp = sided::node(problem.clone());
                let read = boxes::Boxes::read(&lp, &[]).unwrap();
                for (id, listed) in problem.columns().iter() {
                    let sides = read.problem_column_sides(id).unwrap();
                    assert_eq!(sides, (listed.lower(), listed.upper()));
                }
                match propagated(&lp) {
                    propagation::Propagated::Empty { .. } => {
                        assert!(points.is_empty(), "{program:?} {free:?}");
                    }
                    propagation::Propagated::Tightened { changes, .. } => {
                        for change in &changes {
                            let slot = change.column().slot();
                            let value = i128::from(change.value());
                            assert!(
                                points.iter().all(|point| {
                                    let at = i128::from(*point.get(slot).unwrap());
                                    match change.side() {
                                        bound::Side::Lower => at >= value,
                                        bound::Side::Upper => at <= value,
                                    }
                                }),
                                "{change:?}: {program:?} {free:?}"
                            );
                        }
                        propagated_count += usize::from(!changes.is_empty());
                    }
                }

                let least = points
                    .iter()
                    .map(|values| {
                        program
                            .objectives
                            .first()
                            .unwrap()
                            .iter()
                            .zip(values)
                            .map(|(cost, value)| i128::from(*cost) * i128::from(*value))
                            .sum::<i128>()
                    })
                    .min();
                if let (Some(Some(bound)), Some(least)) = (sided::bound(&mut lp), least) {
                    assert!(bound <= value::Value::from(least), "{program:?} {free:?}");
                    bounded += 1;
                }
            }

            assert!(
                freed > 300 && bounded > 200 && propagated_count > 200,
                "{freed} freed, {bounded} bounded, {propagated_count} propagated"
            );
        }

        // A free side whose steering box is tiny: a coefficient of 2^40 beside a column reaching
        // 2^53 - 2^42 holds x's box to [-4, 4], while x reaches 100 at the optimum and -2^12 + 4 where
        // y is largest. No bound, no propagated box and no side read rests on the box of 4: the engine
        // gives no bound short of -100, the problem's propagation bounds x above by its rows, at 4,096 or
        // 100, never below, and leaves y its box, and the node propagation takes nothing from x's
        // steering sides.
        #[test]
        fn a_tiny_steering_box_bounds_nothing() {
            let reach = (1_i64 << 23) - (1 << 12);
            let problem = sided::sided(
                &[
                    (
                        column::Side::Free,
                        column::Side::Free,
                        column::Integrality::Continuous,
                    ),
                    (
                        column::Side::Finite(0),
                        column::Side::Finite(reach),
                        column::Integrality::Integer,
                    ),
                ],
                &[
                    (
                        vec![(0, 1 << 40), (1, 1 << 30)],
                        row::Range::AtMost(1 << 52),
                    ),
                    (vec![(0, 1)], row::Range::AtMost(100)),
                ],
                &[(0, -1)],
            );
            let mut lp = sided::node(problem.clone());
            let x = lp.formulation().map().columns().next().unwrap().0;
            assert_eq!(lp.trail().current(x), Some((-4, 4)));
            let read = boxes::Boxes::read(&lp, &[]).unwrap();
            assert_eq!(
                read.column_sides(x),
                Some((column::Side::Free, column::Side::Free))
            );

            let mut activities = activity::Activities::new(&problem, &[], &[]);
            assert_eq!(activities.propagate(u64::MAX / 4), activity::Verdict::Holds);
            let (lower, upper) = activities.range(column::Id::new(0)).unwrap();
            assert!((100..=4096).contains(&upper), "{upper}");
            assert!(lower < -(1 << 40));
            assert_eq!(
                activities.range(column::Id::new(1)),
                Some((0, i128::from(reach)))
            );

            match propagated(&lp) {
                propagation::Propagated::Tightened { changes, .. } => {
                    assert!(changes.is_empty(), "{changes:?}");
                }
                propagation::Propagated::Empty { .. } => panic!("the program has points"),
            }

            match sided::bound(&mut lp) {
                Some(Some(bound)) => assert!(bound <= value::Value::from(-100)),
                Some(None) => {}
                None => panic!("the root LP ends at its optimum over the steering box"),
            }
        }
    }

    mod sided {
        use std::sync::Arc;

        use milp_simplex::{bound, column as engine_column, outcome, row, solve};

        use crate::lp::{self, boxes, change, formulation, trail};
        use crate::model::row as core_row;
        use crate::model::{builder, column, level, problem, value};

        const FREE: column::Side = column::Side::Free;

        // A problem of the columns given, each with its sides and kind, the rows over them and one
        // level minimising `costs`.
        pub(super) fn sided(
            columns: &[(column::Side, column::Side, column::Integrality)],
            rows: &[(Vec<(u32, i64)>, row::Range)],
            costs: &[(u32, i64)],
        ) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            for (lower, upper, integrality) in columns {
                built
                    .sided(column::Column::sided(*lower, *upper, *integrality).unwrap())
                    .unwrap();
            }
            let terms = |listed: &[(u32, i64)]| -> Vec<(column::Id, i64)> {
                listed
                    .iter()
                    .map(|(slot, value)| (column::Id::new(*slot), *value))
                    .collect()
            };
            for (slot, (listed, range)) in rows.iter().enumerate() {
                built
                    .row(
                        terms(listed),
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            let objective = built.objective(terms(costs)).unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            built.build()
        }

        pub(super) fn node(problem: problem::MipProblem) -> lp::NodeLp {
            lp::NodeLp::new(formulation::Formulation::sided(Arc::new(problem)).unwrap())
        }

        // The root LP solved: none when it does not end at an optimum, else the level's proven bound,
        // none where the engine gives no exact bound.
        pub(super) fn bound(lp: &mut lp::NodeLp) -> Option<Option<value::Value>> {
            let objective = lp
                .formulation()
                .objective(level::Id::new(0))
                .unwrap()
                .clone();
            match lp
                .engine_mut()
                .solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(100_000),
                    },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                })
                .unwrap()
            {
                outcome::Outcome::Optimal(view) => {
                    Some(view.safe().unwrap().and_then(|safe| objective.bound(&safe)))
                }
                _ => None,
            }
        }

        fn continuous(
            lower: column::Side,
            upper: column::Side,
        ) -> (column::Side, column::Side, column::Integrality) {
            (lower, upper, column::Integrality::Continuous)
        }

        fn integer(lower: i64, upper: i64) -> (column::Side, column::Side, column::Integrality) {
            (
                column::Side::Finite(lower),
                column::Side::Finite(upper),
                column::Integrality::Integer,
            )
        }

        // Every side a proof reads comes from the problem and the trail: the engine holds a free side at
        // a number, which the boxes read as free on the column and on a row side it gave the engine. A
        // branch on a free side makes it a bound, and undoing the branch makes it free again. Neither
        // file that reads the boxes asks the engine for a column's box.
        #[test]
        fn no_side_a_proof_reads_comes_from_the_engine() {
            let problem = sided(
                &[
                    continuous(FREE, FREE),
                    integer(0, 4),
                    (FREE, column::Side::Finite(3), column::Integrality::Integer),
                ],
                &[
                    (vec![(0, 1), (1, 1)], row::Range::AtLeast(1)),
                    (vec![(2, 1), (1, -1)], row::Range::AtMost(2)),
                ],
                &[(1, 1)],
            );
            let mut lp = node(problem.clone());
            let read = boxes::Boxes::read(&lp, &[]).unwrap();
            let columns: Vec<_> = lp.formulation().map().columns().map(|(id, _)| id).collect();
            for (id, listed) in columns
                .iter()
                .zip(problem.columns().iter().map(|(_, listed)| listed))
            {
                let engine = lp
                    .engine()
                    .bounds(bound::Target::Column(id.column()))
                    .unwrap();
                assert!(
                    engine.lower().unsigned_abs() < engine_column::Bounds::LIMIT.unsigned_abs()
                );
                assert!(
                    engine.upper().unsigned_abs() < engine_column::Bounds::LIMIT.unsigned_abs()
                );
                assert_eq!(
                    read.column_sides(*id),
                    Some((listed.lower(), listed.upper()))
                );
                assert_eq!(
                    lp.trail().sides(*id),
                    Some((listed.lower(), listed.upper()))
                );
                assert_eq!(read.finite_column(*id).is_some(), listed.finite().is_some());
            }
            let rows: Vec<_> = lp.formulation().rows().iter().map(|row| row.id()).collect();
            assert_eq!(
                read.row_sides(*rows.first().unwrap()),
                Some((column::Side::Finite(1), FREE))
            );
            assert_eq!(
                read.row_sides(*rows.get(1).unwrap()),
                Some((FREE, column::Side::Finite(2)))
            );

            let x = *columns.first().unwrap();
            let mark = lp.mark();
            lp.tighten(
                &[change::Change::new(x, milp_simplex::bound::Side::Upper, 7)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
            let at = read.at(&lp, read.validity()).unwrap();
            assert_eq!(at.column_sides(x), Some((FREE, column::Side::Finite(7))));
            lp.undo(mark).unwrap();
            let at = read.at(&lp, read.validity()).unwrap();
            assert_eq!(at.column_sides(x), Some((FREE, FREE)));

            let sources = [include_str!("boxes.rs")];
            assert!(sources.iter().all(|text| !text.contains("Target::Column")));
        }

        // The level's bound rests on no free side: a cost that picks one at the optimum leaves no bound,
        // and one the rows bound gives the exact bound.
        #[test]
        fn the_bound_is_absent_where_a_cost_picks_a_free_side() {
            let rows = [(vec![(0, 1), (1, 1)], row::Range::AtLeast(1))];
            let columns = [continuous(FREE, FREE), integer(0, 4)];

            // Minimising x over x + y >= 1 with y at most 4: x = -3, a bound the row gives.
            let mut lp = node(sided(&columns, &rows, &[(0, 1)]));
            assert_eq!(bound(&mut lp), Some(Some(value::Value::from(-3))));

            // Maximising x: nothing bounds it, so the engine's optimum at the steering box proves nothing.
            let mut lp = node(sided(&columns, &rows, &[(0, -1)]));
            assert_eq!(bound(&mut lp), Some(None));

            // A boxed column's cost beside a free column the cost does not pick.
            let mut lp = node(sided(&columns, &rows, &[(1, 1)]));
            assert_eq!(bound(&mut lp), Some(Some(value::Value::from(0))));
        }
    }

    mod trail {
        use std::sync::Arc;

        use milp_simplex::{bound, row};

        use crate::control::work;
        use crate::lp::tests as base;
        use crate::lp::{self, change, domain, formulation, propagation, trail};
        use crate::model::level;
        use crate::testing::{mixed, rng};

        // Propagation over the engine's boxes now, then its result on the node LP: the trail's length
        // before, and the log.
        fn propagate(
            lp: &mut lp::NodeLp,
            depth: u32,
        ) -> Option<(usize, Vec<propagation::Derived>)> {
            let grain = work::Grain::new(
                work::Units::new(u64::MAX / 4),
                work::Units::new(u64::MAX / 4),
            );
            let start =
                domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering())
                    .unwrap();
            let before = lp.trail().entries().len();
            let propagated = propagation::Propagator::new(
                lp.formulation(),
                level::Id::new(0),
                work::Weights::default(),
                grain,
            )
            .run(lp.engine(), &start);
            let propagation::Propagated::Tightened { changes, log, .. } = propagated else {
                return None;
            };
            let boxes = lp.trail().boxes().to_vec();
            lp.propagate(&changes, &log, depth).unwrap();
            assert_eq!(
                trail::Replay::new(lp).check(boxes, &log),
                Some(log.len() as u64),
                "every entry re-derives from where its reading began"
            );

            Some((before, log))
        }

        // A row read in a later pass tightens a column of a lower slot than the one an earlier row
        // tightened: the trail keeps the order they were derived in, each naming its row and the position
        // its reading began at, while the engine gets the net change in column order.
        #[test]
        fn the_trail_keeps_the_order_of_derivation() {
            let columns: base::Columns = vec![(0, 1, base::INTEGER); 2];
            let rows: base::Rows = vec![
                (vec![1, -1], row::Range::AtMost(0)),
                (vec![0, 1], row::Range::AtMost(0)),
            ];
            let mut lp = base::node(&columns, &rows, &[1, 1]);
            let [first, second]: [_; 2] = lp
                .formulation()
                .map()
                .columns()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let [model_first, model_second]: [_; 2] = lp
                .formulation()
                .rows()
                .iter()
                .map(|row| match row.origin() {
                    crate::lp::row::Origin::Problem(id) => id,
                    crate::lp::row::Origin::Cut => panic!("no cut here"),
                })
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let [row_first, row_second]: [_; 2] = lp
                .formulation()
                .rows()
                .iter()
                .map(|row| row.id())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();

            let (before, log) = propagate(&mut lp, 0).unwrap();

            assert_eq!(before, 0);
            let read: Vec<_> = log
                .iter()
                .map(|derived| {
                    (
                        derived.column(),
                        derived.value(),
                        derived.source(),
                        derived.pass(),
                        derived.start(),
                    )
                })
                .collect();
            assert_eq!(
                read,
                vec![
                    (second, 0, propagation::Line::Row(row_second), 0, 0),
                    (first, 0, propagation::Line::Row(row_first), 1, 1),
                ]
            );
            let entries: Vec<_> = lp
                .trail()
                .entries()
                .iter()
                .map(|entry| (entry.change().column(), entry.reason(), entry.start()))
                .collect();
            assert_eq!(
                entries,
                vec![
                    (second, trail::Reason::Model(model_second), 0),
                    (first, trail::Reason::Model(model_first), 1),
                ]
            );
            assert!(lp.consistent());
        }

        // On random mixed programs: decisions at random, propagation after each, the trail holding the
        // engine's boxes throughout and every entry re-deriving; undoing to a mark brings both back, and
        // a mark gone stale is refused by the engine and leaves the trail as it stands; the undos count
        // every entry they took off, and the stale one none.
        #[test]
        fn the_trail_follows_the_engine_through_marks_and_undos() {
            let mut replayed = 0;
            for seed in 0..300 {
                let mixed = mixed::Mixed::draw(seed);
                let problem = Arc::new(mixed.problem().unwrap());
                let mut lp = lp::NodeLp::new(formulation::Formulation::new(problem).unwrap());
                let mut rng = rng::Rng::new(seed, 0x7A11);
                let start = lp.mark();
                let boxes = lp.trail().boxes().to_vec();
                let mut marks = vec![start];

                for depth in 1..=3 {
                    let slot = rng.range(0, mixed.integers.len() as u64 - 1) as usize;
                    let (id, _) = lp.formulation().map().columns().nth(slot).unwrap();
                    let (lower, upper) = lp.trail().current(id).unwrap();
                    if lower == upper {
                        continue;
                    }
                    let value = lower + rng.range(0, (upper - lower) as u64) as i64;
                    let side = match rng.range(0, 1) {
                        0 => bound::Side::Upper,
                        _ => bound::Side::Lower,
                    };
                    marks.push(lp.mark());
                    let arrival = lp
                        .tighten(
                            &[change::Change::new(id, side, value)],
                            trail::Reason::Branch,
                            depth,
                        )
                        .unwrap();
                    assert_eq!(arrival, lp::Arrival::Ready);
                    assert!(lp.consistent(), "seed {seed}");
                    if let Some((_, log)) = propagate(&mut lp, depth) {
                        replayed += log.len();
                    }
                    assert!(lp.consistent(), "seed {seed}");
                }

                let made = lp.trail().entries().len() as u64;
                assert_eq!(lp.take_untrailed(), 0, "seed {seed}: nothing undone yet");
                let middle = marks.get(marks.len() / 2).copied().unwrap();
                let last = marks.last().copied().unwrap();
                lp.undo(middle).unwrap();
                assert!(lp.consistent(), "seed {seed}");
                let entries = lp.trail().entries().len();
                if last != middle {
                    assert!(
                        lp.undo(last).is_err(),
                        "seed {seed}: a popped mark is stale"
                    );
                    assert_eq!(lp.trail().entries().len(), entries);
                }
                lp.undo(start).unwrap();
                assert_eq!(lp.take_untrailed(), made, "seed {seed}");
                assert!(lp.trail().entries().is_empty());
                assert_eq!(lp.trail().boxes(), boxes.as_slice());
                assert!(lp.consistent(), "seed {seed}");
            }

            assert!(replayed > 100, "{replayed} entries replayed");
        }

        // An indicator record's row is read as any other row and gives what the rule gives, each way:
        // the literal held at one lowers the forced column to zero, and the forced column held above
        // zero closes the literal, every such bound naming the record's row as its reason and
        // re-deriving from it.
        #[test]
        fn an_indicator_records_row_gives_the_rules_bounds_and_is_their_reason() {
            let (mut forced_down, mut closed) = (0, 0);
            for seed in 0..300 {
                let mixed = mixed::Mixed::indicated(seed);
                let problem = Arc::new(mixed.problem().unwrap());
                for (record, opened) in problem
                    .indicators()
                    .records()
                    .iter()
                    .flat_map(|record| [(*record, true), (*record, false)])
                {
                    let mut lp = lp::NodeLp::new(
                        formulation::Formulation::new(Arc::clone(&problem)).unwrap(),
                    );
                    let column = |id| lp.formulation().column(id).unwrap();
                    let (literal, forced) = (column(record.literal()), column(record.forced()));
                    let (decided, derived, side, value) = match opened {
                        true => (literal, forced, bound::Side::Upper, 0),
                        false => (forced, literal, bound::Side::Upper, 0),
                    };
                    lp.tighten(
                        &[change::Change::new(decided, bound::Side::Lower, 1)],
                        trail::Reason::Branch,
                        1,
                    )
                    .unwrap();
                    if propagate(&mut lp, 1).is_none() {
                        continue;
                    }

                    let (_, upper) = lp.trail().current(derived).unwrap();
                    assert!(upper <= value, "seed {seed}: {mixed:?}");
                    let named = lp.trail().entries().iter().any(|entry| {
                        entry.change().column() == derived
                            && entry.change().side() == side
                            && entry.reason() == trail::Reason::Model(record.row())
                    });
                    match (opened, named) {
                        (true, true) => forced_down += 1,
                        (false, true) => closed += 1,
                        (_, false) => {}
                    }
                    assert!(lp.consistent(), "seed {seed}");
                }
            }

            assert!(forced_down > 50 && closed > 50, "{forced_down} {closed}");
        }
    }

    mod unreachable {
        use milp_simplex::row;

        use super::sided;
        use crate::lp::{self, column};
        use crate::model::column as core_column;

        const FREE: core_column::Side = core_column::Side::Free;
        const CONTINUOUS: core_column::Integrality = core_column::Integrality::Continuous;

        // y + s ≥ k as −y − s ≤ −k over y with a free upper side and s in [0, 4]: the engine holds y's
        // free side at a steering value, which bounds nothing, so no k makes the row unreachable.
        #[test]
        fn a_steering_side_never_makes_a_row_unreachable() {
            let problem = sided::sided(
                &[
                    (core_column::Side::Finite(0), FREE, CONTINUOUS),
                    (
                        core_column::Side::Finite(0),
                        core_column::Side::Finite(4),
                        CONTINUOUS,
                    ),
                ],
                &[(vec![(0, 1), (1, 1)], row::Range::AtLeast(0))],
                &[(0, 1)],
            );
            let lp = sided::node(problem);
            let [y, s] = ids(&lp);
            for k in [5, 1 << 40, i64::MAX / 2] {
                assert!(!lp.unreachable(&[(y, -1), (s, -1)], -k));
            }
            assert!(lp.unreachable(&[(s, -1)], -5));
            assert!(!lp.unreachable(&[(s, -1)], -4));
            assert!(!lp.unreachable(&[(y, 0), (s, -1)], -4));
        }

        // A column the node does not hold is read as reachable, never pruned on.
        #[test]
        fn a_column_the_node_does_not_hold_is_reachable() {
            let box_of = |columns: usize| {
                sided::node(sided::sided(
                    &vec![
                        (
                            core_column::Side::Finite(0),
                            core_column::Side::Finite(4),
                            CONTINUOUS
                        );
                        columns
                    ],
                    &[(vec![(0, 1)], row::Range::AtLeast(0))],
                    &[(0, 1)],
                ))
            };
            let (one, two) = (box_of(1), box_of(2));
            let [x, absent] = ids(&two);
            assert!(one.unreachable(&[(x, -1)], -5));
            assert!(!one.unreachable(&[(absent, -1)], -5));
        }

        fn ids<const N: usize>(lp: &lp::NodeLp) -> [column::Id; N] {
            let listed: Vec<_> = lp.formulation().map().columns().map(|(id, _)| id).collect();
            listed.try_into().unwrap()
        }
    }
}

mod asked {
    use milp_simplex::{row, solve};

    use crate::certificate::proof;
    use crate::control::{job, tally, work};
    use crate::lp::chunk;
    use crate::model::{level, value};
    use crate::space::{change, fixing, hold, record, shared, solution, validity};

    // A chunk under `Asked` pivots as one under `Each` does and ends with no bound; the bound asked
    // for after it is the one `Each` reported, raised on the level alike, and the chunk and the ask
    // together count what the chunk under `Each` did, pass for pass. Once anything changed the
    // engine since the chunk, even an undo to its own mark, asking proves nothing.
    #[test]
    fn a_chunks_bound_asked_after_it_is_the_one_each_chunk_reports() {
        let mut draw = super::Draw(0x510e_527f_ade6_82d1);
        let weights = work::Weights::default();
        let mut asked_any = 0;
        for _ in 0..100 {
            let count = 4 + draw.next(8) as usize;
            let columns: super::Columns = (0..count)
                .map(|_| (0, 1 + draw.next(9) as i64, super::CONTINUOUS))
                .collect();
            let rows: super::Rows = (0..3 + draw.next(6))
                .map(|_| {
                    let values: Vec<i64> = (0..count).map(|_| draw.next(5) as i64).collect();
                    let demand = values.iter().sum::<i64>() / 3;
                    (values, row::Range::AtLeast(demand))
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();
            let mut each = super::node(&columns, &rows, &costs);
            let mut asked = super::node(&columns, &rows, &costs);
            let objective = each
                .formulation()
                .objective(level::Id::new(0))
                .unwrap()
                .clone();
            let (mut by_each, mut by_asked) = (
                chunk::Chunk::new(&each, weights),
                chunk::Chunk::new(&asked, weights),
            );
            let (mut each_board, mut asked_board) = (Board::default(), Board::default());

            for _ in 0..1_000 {
                let chunk::Solved { chunked: ended, .. } = by_each
                    .solve(
                        &mut each,
                        &objective,
                        &mut each_board,
                        chunk::Call {
                            weights,
                            target: work::Units::new(1),
                            left: 1,
                            asking: solve::Bound::Each,
                            pace: &job::Pace::idle(),
                        },
                    )
                    .unwrap();
                let chunk::Solved {
                    chunked: stopped, ..
                } = by_asked
                    .solve(
                        &mut asked,
                        &objective,
                        &mut asked_board,
                        chunk::Call {
                            weights,
                            target: work::Units::new(1),
                            left: 1,
                            asking: solve::Bound::Asked,
                            pace: &job::Pace::idle(),
                        },
                    )
                    .unwrap();
                let chunk::Chunked::Unfinished(reported) = ended else {
                    assert_eq!(stopped, ended);
                    assert_eq!(asked.engine().counters(), each.engine().counters());
                    break;
                };
                assert_eq!(stopped, chunk::Chunked::Unfinished(None));
                let (proved, _) = by_asked
                    .ask(&mut asked, &objective, &mut asked_board, weights)
                    .unwrap();
                asked_any += usize::from(proved.is_some());

                assert_eq!(
                    proved.map(|bound| bound.value()),
                    reported.map(|bound| bound.value())
                );
                assert_eq!(asked.engine().counters(), each.engine().counters());
                assert_eq!(asked_board.raised, each_board.raised);
            }

            let mark = asked.engine().mark();
            asked.engine_mut().undo(mark).unwrap();
            let (stale, _) = by_asked
                .ask(&mut asked, &objective, &mut asked_board, weights)
                .unwrap();
            assert_eq!(stale, None);
        }
        assert!(asked_any > 100, "{asked_any}");
    }

    // The shared state a chunk raises bounds on in this test: every bound raised kept in order.
    #[derive(Clone, Debug, Default)]
    struct Board {
        raised: Vec<i128>,
        counters: record::Counters,
    }

    impl record::Recorder for Board {
        fn count(&mut self, _tally: tally::Tally) {}

        fn time(&mut self, _span: record::Span) {}

        fn event(&mut self, _event: record::Event) {}
    }

    impl shared::Shared for Board {
        type Witness = ();

        fn offer(&mut self, _solution: solution::Solution<()>) -> shared::Offered {
            shared::Offered::Kept
        }

        fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
            if let proof::Proven::Bound(bound) = bound {
                self.raised.push(bound.integral().unwrap());
            }
            shared::Raised::Raised
        }

        fn fix(&mut self, _change: change::Change, _validity: validity::Validity) {}

        fn incumbent(&self) -> Option<&solution::Solution<()>> {
            None
        }

        fn bound(&self) -> Option<proof::Proven> {
            self.raised
                .iter()
                .max()
                .map(|bound| proof::Proven::Bound(value::Value::from(*bound)))
        }

        fn held(&self) -> &[hold::Hold] {
            &[]
        }

        fn open(&self) -> bool {
            true
        }

        fn level(&self) -> level::View {
            level::View::new(level::Id::new(0), level::Position::Last)
        }

        fn fixings(&self) -> fixing::View<'_> {
            fixing::View::new(&[])
        }

        fn record(&mut self) -> &mut dyn record::Recorder {
            self
        }

        fn counters(&self) -> &record::Counters {
            &self.counters
        }

        fn resolve(&mut self) {}
    }
}

mod batched {
    use milp_simplex::{outcome, row, solve as engine_solve};

    use crate::{cut, lp};

    // The pivots the LP takes to its end, and its exact bound's value at an optimum.
    fn ended(lp: &mut lp::NodeLp) -> (u64, Option<milp_simplex::exact::Value>) {
        let before = lp.engine().counters().pivots;
        let request = engine_solve::Request {
            budget: engine_solve::Budget {
                pivots: engine_solve::Pivots::new(100_000),
            },
            cutoff: None,
            bound: engine_solve::Bound::Asked,
        };
        let value = match lp.engine_mut().solve(request).unwrap() {
            outcome::Outcome::Optimal(view) => Some(view.safe().unwrap().unwrap().value()),
            outcome::Outcome::Infeasible(_) => None,
            other => panic!("{other:?}"),
        };

        (lp.engine().counters().pivots - before, value)
    }

    // The engine's counters but the entries its factorisations built and their eliminations read or
    // wrote, which a batch counts as it did them, in one factorisation.
    fn appended(lp: &lp::NodeLp) -> milp_simplex::counter::Counters {
        let counters = lp.engine().counters();

        milp_simplex::counter::Counters {
            touched: milp_simplex::counter::Touched {
                factor: 0,
                eliminated: 0,
                ..counters.touched
            },
            ..counters
        }
    }

    fn factored(lp: &lp::NodeLp) -> u64 {
        lp.engine().counters().touched.factor
    }

    // A round's cuts appended as one batch leave the node LP as appending them one at a time does,
    // on random programs with random cut rows, some met by no point of the boxes and refused: the
    // same answers in order, the same engine counters but the entries factorisations built (no more
    // in the batch), rows and records, and the same pivots and exact bound after, solved again.
    #[test]
    fn a_batch_of_cuts_is_the_cuts_one_at_a_time() {
        let mut draw = super::Draw(0x2545_f491_4f6c_dd1d);
        let (mut batches, mut refused) = (0, 0);
        for _ in 0..200 {
            let count = 3 + draw.next(6) as usize;
            let columns: super::Columns = (0..count)
                .map(|_| (0, 1 + draw.next(9) as i64, super::CONTINUOUS))
                .collect();
            let rows: super::Rows = (0..2 + draw.next(4))
                .map(|_| {
                    let values: Vec<i64> = (0..count).map(|_| draw.next(5) as i64).collect();
                    let demand = values.iter().sum::<i64>() / 3;
                    (values, row::Range::AtLeast(demand))
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();
            let mut single = super::node(&columns, &rows, &costs);
            let mut batch = super::node(&columns, &rows, &costs);
            let _ = (super::solve(&mut single), super::solve(&mut batch));
            for round in 0..3_u32 {
                let cuts: Vec<(Vec<_>, i64, cut::RowRef)> = (0..1 + draw.next(9) as u32)
                    .map(|at| {
                        let values: Vec<i64> = (0..count).map(|_| draw.next(4) as i64).collect();
                        let reach: i64 = values
                            .iter()
                            .zip(&columns)
                            .map(|(value, (_, upper, _))| value * upper)
                            .sum();
                        // One in six is below every activity of a row with a positive entry.
                        let upper = match draw.next(6) {
                            0 => -1,
                            _ => reach.max(1) * (1 + draw.next(3) as i64) / 3,
                        };
                        let record = cut::RowRef::Pool(cut::PoolRef::new(round * 100 + at));
                        (super::terms(&single, &values), upper, record)
                    })
                    .collect();
                let validity = single.formulation().problem().validity();

                let ones: Vec<lp::Appended> = cuts
                    .iter()
                    .map(|(row, upper, record)| {
                        single.append(row, *upper, validity, Some(*record)).unwrap()
                    })
                    .collect();
                let all = batch
                    .append_all(
                        &cuts
                            .iter()
                            .map(|(row, upper, record)| lp::Cut {
                                terms: row,
                                upper: *upper,
                                validity,
                                pooled: Some(*record),
                            })
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();

                assert_eq!(all, ones);
                assert_eq!(appended(&batch), appended(&single));
                assert!(factored(&batch) <= factored(&single));
                assert_eq!(
                    batch.formulation().rows().len(),
                    single.formulation().rows().len()
                );
                for (_, _, record) in &cuts {
                    assert_eq!(batch.row(*record), single.row(*record));
                }
                let ending = ended(&mut single);
                assert_eq!(ended(&mut batch), ending);
                assert_eq!(appended(&batch), appended(&single));
                assert!(factored(&batch) <= factored(&single));
                if ending.1.is_none() {
                    break;
                }
                refused += ones
                    .iter()
                    .filter(|answer| **answer == lp::Appended::Refused)
                    .count();
                batches += 1;
            }
        }

        assert!(batches > 500 && refused > 50, "{batches} {refused}");
    }

    // A batch whose record already has a row is an invariant error before the engine is touched.
    #[test]
    fn a_batch_with_a_record_already_in_the_lp_is_refused_whole() {
        let columns: super::Columns = vec![(0, 3, super::CONTINUOUS), (0, 3, super::CONTINUOUS)];
        let rows: super::Rows = vec![(vec![1, 1], row::Range::AtLeast(2))];
        let mut lp = super::node(&columns, &rows, &[1, 2]);
        let _ = super::solve(&mut lp);
        let record = cut::RowRef::Pool(cut::PoolRef::new(0));
        let validity = lp.formulation().problem().validity();
        let row = super::terms(&lp, &[1, 0]);
        let _ = lp.append(&row, 2, validity, Some(record)).unwrap();
        let counters = lp.engine().counters();

        let cut = lp::Cut {
            terms: &row,
            upper: 1,
            validity,
            pooled: Some(record),
        };
        assert!(lp.append_all(&[cut]).is_err());

        assert_eq!(lp.engine().counters(), counters);
    }
}

mod emptied {
    use milp_simplex::row;

    use crate::control::work;
    use crate::lp::tests as base;
    use crate::lp::{self, domain, propagation};
    use crate::model::level;

    fn propagated(lp: &lp::NodeLp) -> propagation::Propagated {
        let grain = work::Grain::new(
            work::Units::new(u64::MAX / 4),
            work::Units::new(u64::MAX / 4),
        );
        let start =
            domain::Domain::read(lp.engine(), lp.formulation().map(), lp.trail().steering())
                .unwrap();

        propagation::Propagator::new(
            lp.formulation(),
            level::Id::new(0),
            work::Weights::default(),
            grain,
        )
        .run(lp.engine(), &start)
    }

    // A row whose activity over the boxes an earlier row narrowed cannot reach its range names
    // itself, in the first pass; the row before it, which only tightens, does not.
    #[test]
    fn an_unmet_row_names_itself() {
        let columns: base::Columns = vec![(0, 1, base::INTEGER); 3];
        let rows: base::Rows = vec![
            (vec![1, 1, 0], row::Range::AtMost(0)),
            (vec![1, 1, 1], row::Range::Equal(2)),
        ];
        let lp = base::node(&columns, &rows, &[1, 1, 1]);
        let second = lp.formulation().rows().get(1).unwrap().id();

        let propagation::Propagated::Empty {
            touched, source, ..
        } = propagated(&lp)
        else {
            panic!("the row cannot be met");
        };
        assert_eq!(
            (touched, source),
            (
                5,
                propagation::Emptied::Line {
                    line: propagation::Line::Row(second),
                    pass: 0,
                }
            )
        );
    }

    // An integer column whose bounds from a row cross after rounding inwards names the column and
    // the row it read, though the row's activity alone could meet its range.
    #[test]
    fn a_crossed_column_names_the_column_and_its_row() {
        let columns: base::Columns = vec![(0, 1, base::INTEGER), (0, 0, base::INTEGER)];
        let rows: base::Rows = vec![(vec![2, 0], row::Range::Equal(1))];
        let lp = base::node(&columns, &rows, &[1, 1]);
        let row = lp.formulation().rows().first().unwrap().id();
        let column = lp.formulation().map().columns().next().unwrap().0;

        let propagation::Propagated::Empty { source, .. } = propagated(&lp) else {
            panic!("no integer point meets 2x = 1");
        };
        assert_eq!(
            source,
            propagation::Emptied::Column {
                column,
                line: propagation::Line::Row(row),
                pass: 0,
            }
        );
        assert_eq!(source.pass(), 0);
    }
}

mod retired {
    use milp_simplex::counter;
    use milp_simplex::row;

    use crate::control::work;
    use crate::lp::boxes;

    // A node LP that switches rows out keeps the engine it replaced as it stood: its counters and
    // diagnostics are the old engine's at the switch, a reading after it names the new engine, and
    // the diagnostics over the whole node LP are the old engine's absorbed with the new one's.
    #[test]
    fn a_switch_keeps_the_replaced_engines_counters_and_diagnostics() {
        let mut draw = super::Draw(0xbb67_ae85_84ca_a73b);
        let mut moved = 0;
        for _ in 0..100 {
            let count = 3 + draw.next(4) as usize;
            let columns: super::Columns = (0..count)
                .map(|_| (0, 1 + draw.next(9) as i64, super::CONTINUOUS))
                .collect();
            let rows: super::Rows = (0..3 + draw.next(3))
                .map(|_| {
                    let values: Vec<i64> = (0..count).map(|_| 1 + draw.next(4) as i64).collect();
                    let demand = values.iter().sum::<i64>() / 3;
                    (values, row::Range::AtLeast(demand))
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();
            let mut lp = super::node(&columns, &rows, &costs);
            let _ = super::solve(&mut lp);
            let (counters, measured) = (lp.engine().counters(), lp.engine().diagnostics());
            assert!(lp.retired().is_empty());
            assert_eq!(lp.diagnostics(), measured);

            let boxes = boxes::Boxes::read(&lp, &[]).unwrap();
            let out = crate::model::row::Id::new(0);
            let _ = lp.switch(&[out], &boxes, work::Weights::default()).unwrap();
            let _ = super::solve(&mut lp);

            let [retired] = lp.retired() else {
                panic!("one engine replaced");
            };
            assert_eq!(retired.counters(), counters);
            assert_eq!(retired.diagnostics(), measured);
            assert_eq!(retired.rows(), rows.len() as u64);
            assert_eq!(lp.counters().engine(), 1);
            let mut whole = counter::Diagnostics::default();
            whole.absorb(&measured);
            whole.absorb(&lp.engine().diagnostics());
            assert_eq!(lp.diagnostics(), whole);
            if lp.engine().diagnostics().ratio_tests > 0 {
                assert_eq!(
                    lp.diagnostics().ratio_tests,
                    measured.ratio_tests + lp.engine().diagnostics().ratio_tests
                );
                moved += 1;
            }
        }

        assert!(moved > 0, "no switched engine pivoted");
    }
}

mod ruled {
    use std::sync::Arc;

    use milp_simplex::engine::settings;
    use milp_simplex::row;

    use crate::lp::{self, formulation};

    // A node LP built with the default dual rules is the node LP `new` builds, pivot for pivot; with
    // the raise waiting on degenerate pivots it may pivot otherwise, but proves the same exact
    // optimum.
    #[test]
    fn a_ruled_node_lp_proves_the_default_optimum() {
        let mut draw = super::Draw(0x3c6e_f372_fe94_f82b);
        let ruled = |columns: &super::Columns, rows: &super::Rows, costs: &[i64], raise| {
            let problem = Arc::new(super::written(columns, rows, costs));
            let rules = settings::DualRules {
                raise,
                ..settings::DualRules::default()
            };
            lp::NodeLp::ruled(formulation::Formulation::new(problem).unwrap(), rules)
        };
        for _ in 0..100 {
            let count = 3 + draw.next(6) as usize;
            let columns: super::Columns = (0..count)
                .map(|_| (0, 1 + draw.next(9) as i64, super::CONTINUOUS))
                .collect();
            let rows: super::Rows = (0..2 + draw.next(5))
                .map(|_| {
                    let values: Vec<i64> = (0..count).map(|_| draw.next(5) as i64).collect();
                    let demand = values.iter().sum::<i64>() / 3;
                    (values, row::Range::AtLeast(demand))
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| 1 + draw.next(9) as i64).collect();

            let default = super::solve(&mut super::node(&columns, &rows, &costs));
            let objective = super::solve(&mut ruled(
                &columns,
                &rows,
                &costs,
                settings::Raise::Objective,
            ));
            let (_, stepped) =
                super::solve(&mut ruled(&columns, &rows, &costs, settings::Raise::Steps));

            assert_eq!(objective, default);
            assert_eq!(stepped, default.1);
        }
    }
}
