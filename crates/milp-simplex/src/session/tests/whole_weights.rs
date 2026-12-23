//! Unit tests for dual weight preservation, reweighing budgets, and pricing heap parity.

use std::sync::Arc;

use milp_core::index::Key as _;

use super::fixtures;
use crate::dual::pricing;
use crate::model::{
    column, row, {builder, fixture, generator},
};
use crate::policy;
use crate::session::{self, driver, rebuilt, snapshot};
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
        dispatch: policy::DispatchPolicy {
            hypersparsity: policy::Hypersparsity::Off,
            ..policy::DispatchPolicy::default()
        },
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
        fixtures::stopped(fixtures::committed(name), settings)
    } else {
        fixtures::solved(fixtures::committed(name), settings)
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
        solve::Outcome::Optimal(view) => {
            format!("optimal {:x}", view.objective().unwrap().to_bits())
        }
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
        solve::Outcome::Optimal(view) => {
            format!("optimal {:x}", view.objective().unwrap().to_bits())
        }
        other => format!("{other:?}"),
    }
}

// Every part a solve reads or writes, bit for bit.
fn same(ours: &session::Session, theirs: &session::Session, at: &str) {
    assert!(
        ours.body.state == theirs.body.state,
        "{at}: the iterates differ"
    );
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
    for name in fixtures::INSTANCES {
        for settings in [
            policy::SimplexPolicy::default(),
            devex(),
            amortised(),
            sparse(),
        ] {
            for (halfway, cuts) in [(false, false), (true, false), (false, true), (true, true)] {
                let at = format!("{name} {halfway} {cuts}");
                let mut old = made(name, settings, halfway, cuts);
                let twin = made(name, settings, halfway, cuts);
                same(&old, &twin, &at);
                let (mut new, renumbering) = twin
                    .rebuild(&[], snapshot::Weights::Keep)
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
                continued += usize::from(new.continuation() == driver::Continuation::Continuing);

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
    assert_eq!(runs, fixtures::INSTANCES.len() * 16);
    assert!(pivoted >= runs, "{pivoted} of {runs} runs' steps pivoted");
    assert!(continued > 0, "no rebuild continued a stopped solve");
}

// The old engine's boxes come along: a rebuild that keeps every row starts from them, where a
// rebuild without weights starts from the model's.
#[test]
fn a_rebuild_that_keeps_every_row_keeps_the_boxes() {
    let mut old = fixtures::solved(
        fixtures::committed("stress-15x25-p10-s1"),
        policy::SimplexPolicy::default(),
    );
    let column = column::Id::new(3);
    let bounds = old.bounds(bound::Target::Column(column)).unwrap();
    let _ = old
        .tighten(column, bound::Side::Lower, bounds.upper())
        .unwrap();
    let narrowed = old.bounds(bound::Target::Column(column)).unwrap();
    assert_ne!(narrowed, bounds);

    let mut kept = old.rebuild(&[], snapshot::Weights::Keep).unwrap();
    let mut dropped = old.rebuild(&[], snapshot::Weights::Drop).unwrap();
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

fn owed(works: impl IntoIterator<Item = crate::basis::work::Work>) -> crate::basis::work::Debt {
    let mut debt = crate::basis::work::Debt::default();
    for work in works {
        debt.owe(work);
    }
    debt
}

// A weighted rebuild that drops rows refactorises, keeps the old factor's schedule across the
// rebuild (until the next solve's `Policy::begin(rows)` resets the update limit to the
// trigger's target), and adds what the old engine owed to its own load; one without weights
// starts the schedule afresh.
#[test]
fn a_weighted_rebuild_that_drops_rows_keeps_the_factor_schedule() {
    for name in fixtures::INSTANCES {
        let mut old =
            fixtures::stopped(fixtures::committed(name), policy::SimplexPolicy::default());
        old.shared_basis_mut()
            .inverse_mut()
            .set_update_limit(policy::UPDATE_LIMIT_MIN);
        let snapshot = old.basis(snapshot::Weights::Keep);
        old.load(&snapshot).unwrap();
        let owing = old.dual().debt();
        assert_ne!(owing, crate::basis::work::Debt::default(), "{name}");
        let drop = fixtures::basic_rows(&old, 3);
        assert!(!drop.is_empty(), "{name}");

        let mut kept = old.rebuild(&drop, snapshot::Weights::Keep).unwrap();
        let mut dropped = old.rebuild(&drop, snapshot::Weights::Drop).unwrap();
        let rows = kept.engine().model().rows();
        assert_eq!(kept.engine().counters().rebuilds.routine.load, 1, "{name}");
        let mut expected = owing;
        expected.owe(crate::basis::work::Work::refactor(rows));
        assert_eq!(kept.engine().dual().debt(), expected, "{name}");
        assert_eq!(
            dropped.engine().dual().debt(),
            owed([
                crate::basis::work::Work::refactor(rows),
                crate::basis::work::Work::reweigh(rows)
            ]),
            "{name}"
        );
        let limit = |rebuilt: &mut rebuilt::Rebuilt| {
            rebuilt.engine().shared_basis_mut().inverse_mut().ladder().2
        };
        assert_eq!(limit(&mut kept), policy::UPDATE_LIMIT_MIN, "{name}");
        assert_ne!(limit(&mut dropped), policy::UPDATE_LIMIT_MIN, "{name}");
        // At the start of the next solve, `Policy::begin(rows)` resets the update limit to
        // the trigger's target for the rebuilt row count.
        let _ = kept.engine().solve(super::request(None)).unwrap();
        assert_eq!(
            limit(&mut kept),
            policy::SimplexPolicy::default()
                .refactor
                .trigger
                .limit(rows),
            "{name}"
        );
    }
}

fn outcome_summary(outcome: solve::Outcome<'_>) -> (bool, String) {
    match outcome {
        solve::Outcome::Optimal(view) => (
            false,
            format!("optimal {:x}", view.objective().unwrap().to_bits()),
        ),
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

    for name in fixtures::INSTANCES {
        let model = fixtures::committed(name);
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
    let kept = engine.basis(snapshot::Weights::Keep);
    let dropped = engine.basis(snapshot::Weights::Drop);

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

    let kept = engine.basis(snapshot::Weights::Keep);
    let appended = kept.weights().unwrap().weights().to_vec();
    engine.load(&engine.basis(snapshot::Weights::Drop)).unwrap();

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

    let mut engine = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    assert!(matches!(
        engine.solve(super::request(None)).unwrap(),
        solve::Outcome::Optimal(_)
    ));
    let factor_nnz = engine.shared_basis().inverse().factor_nonzeros();
    let est = policy::estimated_dse_init_work(rows, factor_nnz);
    assert!(est < est.saturating_mul(2));
    let mid_budget = est.saturating_add(40);
    let body = &mut *engine.body;
    let outcome = body
        .engines
        .dual_mut()
        .dual_basis(&mut body.basis)
        .test_reweigh_within_budget(rows, mid_budget)
        .unwrap();
    let crate::dual::devex_weight::ReweighOutcome::BudgetExhausted(work) = outcome else {
        panic!("expected mid-loop BudgetExhausted for budget={mid_budget}, est={est}");
    };
    assert_ne!(work, crate::basis::work::Work::NONE);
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
        dispatch: policy::DispatchPolicy {
            crash: policy::Crash::Triangular,
            ..policy::DispatchPolicy::default()
        },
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

    engine.load(&engine.basis(snapshot::Weights::Keep)).unwrap();
    assert!(weights(&engine).iter().any(|&weight| weight != 1.0));
    let drop_snap = engine.basis(snapshot::Weights::Drop);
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

    let kept = engine.basis(snapshot::Weights::Keep);
    assert!(kept.weights().is_none());
    let scaling = crate::scale::Scaling::new(&model);
    let mut fresh = pricing::Pricing::new(
        (scaling.rows(), scaling.structurals()),
        (policy::Devex::Off, policy::Chuzr::Gauged),
    );
    assert_eq!(fresh.load(kept.weights()), pricing::Coverage::None);

    let mut other = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
    other.load(&kept).unwrap();
    let dropped = engine.basis(snapshot::Weights::Drop);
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
            dispatch: policy::DispatchPolicy {
                hypersparsity,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut engine = session::Session::new(Arc::new(fixture::model(&instance)), settings);
        assert!(matches!(
            engine.solve(super::request(None)).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let body = &mut *engine.body;
        let mut basis = body.engines.dual_mut().dual_basis(&mut body.basis);
        let rows = u32::try_from(basis.pricing.weights().values().len()).unwrap();
        let mut nontrivial = 0;
        for slot in 0..rows {
            let position = milp_core::index::Key::from_slot(slot);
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
