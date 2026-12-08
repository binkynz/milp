use std::sync::Arc;

use crate::dual::{fault, inverse};
use crate::engine::{self, cut, settings, tests, tolerance};
use crate::model::{
    self, column, row, term, {builder, fixture, generator},
};
use crate::{bound, counter, solve};

const BUDGET: solve::Budget = solve::Budget {
    pivots: solve::Pivots::new(100_000),
};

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

fn engine(model: &Arc<model::Model>) -> engine::Engine {
    engine::Engine::new(Arc::clone(model), settings::Settings::default())
}

fn engine_update_limit(model: &Arc<model::Model>) -> engine::Engine {
    let mut cfg = settings::Settings::default();
    cfg.dual.refactor = settings::Trigger::UpdateLimit;
    engine::Engine::new(Arc::clone(model), cfg)
}

fn solve(engine: &mut engine::Engine) -> solve::Outcome<'_> {
    engine
        .solve(solve::Request {
            budget: BUDGET,
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap()
}

fn optimum(engine: &mut engine::Engine) -> f64 {
    match solve(engine) {
        solve::Outcome::Optimal(view) => view.objective(),
        other => panic!("{other:?}"),
    }
}

// The columns the optimum buys, each closed to zero, so the next solve must pivot.
fn close_bought(engine: &mut engine::Engine, columns: &[column::Id]) {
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

fn inverse(engine: &mut engine::Engine) -> &mut inverse::Inverse {
    engine.dual.basis_mut().inverse_mut()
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

    inverse(&mut ours).inject(fault::Fault {
        singular: fault::Singular { after: 1, count: 1 },
        ..fault::Fault::default()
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
    let ranked = settings::Settings {
        dual: settings::DualRules {
            chuzr: settings::Chuzr::Ranked,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };
    let fault = fault::Fault {
        singular: fault::Singular { after: 1, count: 1 },
        ..fault::Fault::default()
    };
    let mut scanned = engine(&model);
    inverse(&mut scanned).inject(fault);
    let expected = optimum(&mut scanned);
    let mut ours = engine::Engine::new(Arc::clone(&model), ranked);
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

    inverse(&mut ours).inject(fault::Fault {
        singular: fault::Singular {
            after: 1,
            count: u32::MAX,
        },
        ..fault::Fault::default()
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
    assert_eq!(inverse(&mut ours).ladder().2, tolerance::UPDATE_LIMIT_MIN);
    // A numerical stop lends no iterate to steer by: its partition may have been repaired.
    assert!(ours.iterate().is_none());
}

// Every pivot's two computations disagree: each rejection raises the LU threshold, and the one
// that finds it already at the last step ends the solve.
#[test]
fn a_pivot_mismatch_at_the_last_lu_threshold_ends_the_solve_as_pivot_instability() {
    let (model, _) = covering();
    let mut ours = engine(&model);

    inverse(&mut ours).inject(fault::Fault {
        mismatch: fault::Mismatch::Always,
        ..fault::Fault::default()
    });
    let outcome = ours.solve(tests::request(None)).unwrap();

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
        (tolerance::LU_THRESHOLDS.len() as u64, 2),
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
    tolerance::LU_THRESHOLDS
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
    let always = fault::Fault {
        mismatch: fault::Mismatch::Always,
        ..fault::Fault::default()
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
    inverse(&mut ours).inject(fault::Fault::default());
    let found = optimum(&mut ours);

    let steps = tolerance::LU_THRESHOLDS.len() as u64;
    assert_eq!(rejected, [steps, steps]);
    same(found, expected);
    assert_eq!(inverse(&mut ours).ladder().0, tolerance::LU_THRESHOLDS[0]);
}

// Every fresh factor misses the test solve: each one raises the LU threshold, the last accepts
// the iterate on its residuals, and the ratio test's pivot tolerance never grows.
#[test]
fn a_solve_error_on_every_fresh_factor_climbs_the_lu_thresholds_but_not_the_pivot_tolerance() {
    let (model, _) = covering();
    let expected = optimum(&mut engine(&model));
    let mut ours = engine(&model);

    inverse(&mut ours).inject(fault::Fault {
        check: fault::Check::SolveError,
        ..fault::Fault::default()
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
    let ceiling = tolerance::PIVOT_TOLERANCE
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

    inverse(&mut ours).inject(fault::Fault {
        check: fault::Check::SolveError,
        mismatch: fault::Mismatch::Always,
        ..fault::Fault::default()
    });
    let outcome = solve(&mut ours);

    assert!(
        ends(&outcome, solve::Trouble::PivotInstability),
        "{outcome:?}"
    );
    let counters = ours.counters();
    assert_eq!(
        counters.search.rejected_pivots,
        tolerance::LU_THRESHOLDS.len() as u64,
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

    inverse(&mut ours).inject(fault::Fault {
        check: fault::Check::Residual,
        ..fault::Fault::default()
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
        budget: solve::Budget {
            pivots: solve::Pivots::new(pivots),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    }
}

// Rows of three to six columns spread over the model, with every fourth one over a run of 40
// columns, long enough for PRICE to keep, each at most what its columns' lower bounds reach plus
// a little, so most cut the optimum off.
fn rows(engine: &engine::Engine, count: u32, salt: u32) -> Vec<(term::Terms, row::Range)> {
    let columns = engine.model().columns();
    (0..count)
        .map(|at| {
            let seed = at.wrapping_mul(7).wrapping_add(salt.wrapping_mul(13));
            let width = if at % 4 == 3 { 40 } else { 3 + seed % 4 };
            let mut picked: Vec<(column::Id, i64)> = (0..width.min(columns))
                .map(|offset| {
                    let id =
                        column::Id::new((seed.wrapping_mul(3) + offset * (1 + seed % 3)) % columns);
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

fn bits(engine: &engine::Engine) -> Vec<u64> {
    engine
        .dual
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
        solve::Outcome::Optimal(view) => (format!("optimal {}", view.objective().to_bits()), false),
        solve::Outcome::Infeasible(farkas) => (format!("infeasible {:?}", farkas.margin()), false),
        solve::Outcome::Cutoff(safe) => (format!("cutoff {safe:?}"), false),
        solve::Outcome::Unsolved(unsolved) => (
            format!("unsolved {unsolved:?}"),
            unsolved.cause == solve::Cause::Budget,
        ),
    }
}

// Both engines solved in chunks of a few pivots to the end, with the same counters but the
// entries factorisations built, debt and outcome after every chunk.
fn solve_alike(single: &mut engine::Engine, batch: &mut engine::Engine, case: &str) {
    for _ in 0..10_000 {
        let (ours, open) = summary(batch.solve(chunk(5)).unwrap());
        let (theirs, _) = summary(single.solve(chunk(5)).unwrap());
        assert_eq!(ours, theirs, "{case}");
        assert_eq!(
            appended(batch.counters()),
            appended(single.counters()),
            "{case}"
        );
        assert!(batch.dual.resumes_as(&single.dual), "{case}");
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
            settings::Devex::Off,
            settings::Devex::Always,
            settings::Devex::Rows,
        ] {
            for hypersparsity in [settings::Hypersparsity::On, settings::Hypersparsity::Off] {
                let settings = settings::Settings {
                    hypersparsity,
                    dual: settings::DualRules {
                        devex,
                        ..settings::DualRules::default()
                    },
                    ..settings::Settings::default()
                };
                let model = Arc::new(fixture::model(&instance));
                let mut single = engine::Engine::new(Arc::clone(&model), settings);
                let mut batch = engine::Engine::new(model, settings);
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
                    assert_eq!(batch.dual.debt(), single.dual.debt(), "{case}");
                    assert_eq!(bits(&batch), bits(&single), "{case}");
                    assert!(batch.dual.resumes_as(&single.dual), "{case}");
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
    let mut single = engine::Engine::new(Arc::clone(&model), settings::Settings::default());
    let mut batch = engine::Engine::new(model, settings::Settings::default());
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
    assert!(batch.dual.resumes_as(&single.dual));
    solve_alike(&mut single, &mut batch, "empty");
}

// Charged as rows, the batch still moves the version once a row and refactorises once, while
// counting a refactorisation a row.
#[test]
fn a_batch_charged_as_rows_counts_a_refactorisation_a_row() {
    let mut engine = tests::choose_three();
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
            cut::Charge::Rows,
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
            let settings = settings::Settings::default();
            let model = Arc::new(fixture::model(&instance));
            let mut single = engine::Engine::new(Arc::clone(&model), settings);
            let mut batch = engine::Engine::new(model, settings);
            solve_alike(&mut single, &mut batch, &instance.name);
            let cuts = rows(&batch, count, 0);
            for engine in [&mut single, &mut batch] {
                engine.dual.basis_mut().inverse_mut().inject(fault::Fault {
                    singular: fault::Singular { after: 0, count: 1 },
                    ..fault::Fault::default()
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
                batch.counters().touched.linear.factor <= single.counters().touched.linear.factor,
                "{case}"
            );
            assert_eq!(bits(&batch), bits(&single), "{case}");
            assert!(batch.dual.resumes_as(&single.dual), "{case}");
            compared += 1;
        }
    }
    assert!(compared > 20, "{compared}");
}
