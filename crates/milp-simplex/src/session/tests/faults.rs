//! Unit tests for factorization faults, basis repair, and numerical recovery paths.

use std::sync::Arc;

use crate::basis::{self as shared_basis, inverse};
use crate::factor::policy as factor_policy;
use crate::model::{
    self, column, row, term, {builder, fixture, generator},
};
use crate::policy;
use crate::session::{self, rowset};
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
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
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

// One pivot of U scaled by four at the start of a warm solve that carries its iterate: the
// factor fails its test solve at `Attempt::Carried`, so the iterate is refactorised rather
// than carried, and the subsequent solve still finds the optimum.
#[test]
fn a_corrupted_entry_of_u_is_refactorised_away_at_acceptance() {
    let (model, columns) = covering();
    let mut theirs = engine_update_limit(&model);
    close_bought(&mut theirs, &columns);
    let expected = optimum(&mut theirs);
    let mut ours = engine_update_limit(&model);
    close_bought(&mut ours, &columns);

    let before = ours.counters();
    inverse(&mut ours).corrupt(4.0).unwrap();
    let mut budget =
        shared_basis::work::Budget::new(solve::Pivots::new(64), shared_basis::work::Work::NONE);
    let verified = {
        let body = &mut *ours.body;
        let env = shared_basis::verify::VerifyEnv {
            state: &mut body.state,
            scaling: &body.scaling,
            counters: &mut ours.stats.counters,
            cancel: None,
        };
        body.basis.rebuild(
            env,
            body.engines.dual_mut().pricing_mut(),
            &mut budget,
            factor_policy::Reason::PossiblyOptimal,
        )
    }
    .unwrap();
    assert_eq!(
        verified,
        shared_basis::verify::Verified::Trusted(shared_basis::verify::Moved::Refactored)
    );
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
    let found = optimum(&mut ours);

    same(found, expected);
}

// Halving the update limit repeatedly descends to `UPDATE_LIMIT_MIN` and then returns
// `Limit::Minimum`, matching the singular-backtrack ladder termination condition.
#[test]
fn repeated_halve_limit_reaches_floor_and_returns_minimum() {
    let (model, _) = covering();
    let mut ours = engine(&model);

    let mut halved = 0_u32;
    while inverse(&mut ours).halve_limit() == factor_policy::Limit::Halved {
        halved += 1;
        assert!(inverse(&mut ours).ladder().2 >= policy::UPDATE_LIMIT_MIN);
    }
    assert!(halved >= 2);
    assert_eq!(inverse(&mut ours).ladder().2, policy::UPDATE_LIMIT_MIN);
    assert_eq!(
        inverse(&mut ours).halve_limit(),
        factor_policy::Limit::Minimum
    );
}

fn last_threshold() -> f64 {
    policy::LU_THRESHOLDS
        .last()
        .copied()
        .unwrap_or(f64::INFINITY)
}

// Real `Inverse` recovery ladder: mismatch escalation raises both LU threshold and pivot
// tolerance until `Exhausted`; `tighten_once` raises only the threshold without spending the
// mismatch budget or growing pivot tolerance; `tighten` raises base and current threshold; and
// `begin()` resets all three for the next solve.
#[test]
fn inverse_ladder_escalates_and_resets_per_solve() {
    let (model, _) = covering();
    let mut ours = engine(&model);
    inverse(&mut ours).begin();
    let (t0, p0, _) = inverse(&mut ours).ladder();
    assert_eq!(t0, policy::LU_THRESHOLDS[0]);

    // Solve-error step spends threshold without growing pivot tolerance or mismatch budget.
    assert_eq!(
        inverse(&mut ours).tighten_once(),
        factor_policy::Threshold::Raised
    );
    let (t1, p1, _) = inverse(&mut ours).ladder();
    assert!(t1 > t0);
    assert_eq!(p1, p0);
    assert_eq!(inverse(&mut ours).base_threshold(), t0);

    // Residual step raises both current and base threshold without growing pivot tolerance.
    inverse(&mut ours).settle();
    assert_eq!(
        inverse(&mut ours).tighten(),
        factor_policy::Threshold::Raised
    );
    let (t2, p2, _) = inverse(&mut ours).ladder();
    assert!(t2 > t0);
    assert_eq!(inverse(&mut ours).base_threshold(), t2);
    assert_eq!(p2, p0);

    // Mismatch escalation still has the full `LU_THRESHOLDS.len()` budget.
    for _ in 0..policy::LU_THRESHOLDS.len().saturating_sub(1) {
        assert_eq!(inverse(&mut ours).mismatched(), inverse::Escalation::Raised);
    }
    assert!(inverse(&mut ours).pivot_tolerance() > p0);
    assert_eq!(
        inverse(&mut ours).mismatched(),
        inverse::Escalation::Exhausted
    );

    // Next solve starts cleanly from the first LU threshold.
    inverse(&mut ours).begin();
    assert_eq!(inverse(&mut ours).ladder().0, policy::LU_THRESHOLDS[0]);
    assert_eq!(inverse(&mut ours).pivot_tolerance(), p0);

    // Climbing `tighten` to the end reaches `last_threshold()`.
    while inverse(&mut ours).tighten() == factor_policy::Threshold::Raised {}
    assert_eq!(inverse(&mut ours).ladder().0, last_threshold());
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
        solve::Outcome::Optimal(view) => (
            format!("optimal {}", view.objective().unwrap().to_bits()),
            false,
        ),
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
                    dispatch: policy::DispatchPolicy {
                        hypersparsity,
                        ..policy::DispatchPolicy::default()
                    },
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
                    let Ok(ids) = batch.append_rows(cuts.clone(), rowset::Charge::Rows) else {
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
    let mut single = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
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

    let ids = batch
        .append_rows(cuts.clone(), rowset::Charge::Rows)
        .unwrap();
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
            session::rowset::Charge::Rows,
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
            let Ok(_) = batch.append_rows(cuts.clone(), rowset::Charge::Rows) else {
                continue;
            };
            for (terms, range) in cuts {
                let _ = single.append_row(terms, range).unwrap();
            }

            let case = format!("{} {count}", instance.name);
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
            assert!(batch.dual().resumes_as(single.dual()), "{case}");
            compared += 1;
        }
    }
    assert!(compared > 20, "{compared}");
}
