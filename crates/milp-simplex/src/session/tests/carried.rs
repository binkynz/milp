//! Unit tests for carried iterates, drift recomputation, and hidden reduced-cost retries.

use std::sync::Arc;

use crate::basis::maintenance as trust;
use crate::dual::iteration;
use crate::model::{
    column, objective, row, {builder, fixture},
};
use crate::policy;
use crate::session::{self, driver};
use crate::sparse::scattered;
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
            view.objective().unwrap(),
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
        solve::Outcome::Optimal(view) => view.objective().unwrap(),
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
    let body = &mut *engine.body;

    body.basis.audit(&body.state, &body.scaling).unwrap();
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
        after.touched.linear.chuzr - before.touched.linear.chuzr < u64::from(engine.model().rows())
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

// Iterates once more from a checked optimum with the cost of a basic column altered, that column's
// value off by `drift` and the factor by the relative `error`; returns the acceptance rebuilds
// that took. The sampled solve is too loose to show the error.
fn accepted_again(drift: f64, error: f64) -> u64 {
    let (model, columns) = super::faults::covering();
    let mut loose = policy::SimplexPolicy::default();
    loose.acceptance.solve_error = 1e-3;
    let mut engine = session::Session::new(model, loose);
    optimum(&mut engine, &columns, 0);
    let basic = columns
        .iter()
        .copied()
        .find(|&column| {
            engine
                .body
                .state
                .partition()
                .is_basic(column.into())
                .unwrap()
        })
        .unwrap();
    engine.body.state.perturb(basic.into(), 1e-3).unwrap();
    let mut basics = scattered::Scattered::new(engine.model().rows());
    for (position, var) in engine.body.state.partition().positions() {
        let by = if var == basic.into() { drift } else { 0.0 };
        let value = engine.body.state.primal().value(var).unwrap() + by;
        basics
            .add(position, value, scattered::Mode::Sparse)
            .unwrap();
    }
    engine.body.state.load_basics(&basics).unwrap();
    let inverse = engine.shared_basis_mut().inverse_mut();
    inverse.corrupt(1.0 + error).unwrap();
    let before = engine.counters();

    let body = &mut *engine.body;
    let dual = body.engines.dual_mut();
    dual.begin(&mut body.basis, BUDGET.pivots, None);
    let exit = dual
        .iterate(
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
    assert_eq!(exit, iteration::Exit::Optimal);
    audited(&mut engine);

    let after = engine.counters();
    assert_eq!(
        after.search.carried_acceptances,
        before.search.carried_acceptances + 1
    );
    after.rebuilds.verification.possibly_optimal - before.rebuilds.verification.possibly_optimal
}

#[test]
fn a_repriced_iterate_is_rebuilt_only_when_a_residual_is_beyond_tolerance() {
    assert_eq!(accepted_again(0.0, 0.0), 0);
    assert_eq!(accepted_again(1e-7, 0.0), 1);
    assert_eq!(accepted_again(0.0, 1e-6), 1);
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

    assert!(!engine.body.state.costs().altered());
    assert!(!engine.body.state.costs().differs());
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
                    .chain([view.objective().unwrap().to_bits()])
                    .collect();
                return (bits, engine.counters(), unsolved, inside);
            }
            solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }) => {
                assert_eq!(engine.continuation(), driver::Continuation::Continuing);
                unsolved += 1;
                if engine.dual().lifecycle().retrying() {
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
    assert_eq!(view.objective().unwrap(), -20.0);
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
    let vars = u64::from(engine.body.state.partition().vars());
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
    let solve::Outcome::Cutoff(bound) = engine.solve(request(u32::MAX, Some(-30))).unwrap() else {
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
// accepts the slack basis and the check rejects it, again once its duals are refined; at the
// default 1e-7 acceptance itself flips x_i, and nothing is retried.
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
        let solve::Outcome::Optimal(view) = engine.solve(request(u32::MAX, None)).unwrap() else {
            panic!("not optimal");
        };
        assert_eq!(view.objective().unwrap(), -20.0);
        let retried = engine.diagnostics().retried;
        assert_eq!(
            (retried.summary.solves, retried.summary.rounds),
            (solves, solves)
        );
        let hidden = engine.diagnostics().hidden;
        let at_first = hidden.exponents.objective.counts.get(21).copied();
        assert_eq!(at_first, Some(1 + solves));
        assert_eq!(hidden.counts.checked, 1 + 2 * solves);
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
    assert_eq!(view.objective().unwrap(), -3.0 * (1_u64 << 40) as f64);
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
