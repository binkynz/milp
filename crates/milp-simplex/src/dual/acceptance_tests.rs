//! Remedy regression tests for dual cleanup and cost perturbation.

use milp_core::clock;

use crate::basis::{self, recovery, verification};
use crate::dual;
use crate::dual::devex_weight as weight;
use crate::dual::iteration;
use crate::dual::perturbation;
use crate::dual::pricing;
use crate::dual::tests as core;
use crate::index::Key as _;
use crate::model::{
    column, row, {builder, fixture},
};
use crate::policy;
use crate::state::{self, partition};
use crate::{bound, counter, scale, slot, solve};

fn started() -> perturbation::Perturbation {
    ruled(policy::Raise::default())
}

fn ruled(rule: policy::Raise) -> perturbation::Perturbation {
    let mut perturbation = perturbation::Perturbation::new(policy::Perturbation::On, rule);
    perturbation.begin();
    perturbation
}

// A solve raises its spread once and never again.
#[test]
fn the_default_rule_raises_once() {
    let (mut state, scaling) = core::covering();
    let spread = policy::PerturbationPolicy::default();
    let mut perturbation = started();

    assert_eq!(
        perturbation.stall(spread),
        perturbation::Stall::Steps(spread.stall_pivots)
    );
    let first = perturbation.respond(&mut state, &scaling, spread).unwrap();
    let second = perturbation.respond(&mut state, &scaling, spread).unwrap();

    assert!(matches!(first, perturbation::Response::Raised(_)));
    assert_eq!(second, perturbation::Response::Unchanged);
    assert_eq!(perturbation.stall(spread), perturbation::Stall::Never);
}

// Under the steps rule the raise waits for as many degenerate pivots in a row as the objective
// rule waits for pivots with no rise, and no pivot reads the working objective: only the raise's
// own pass and the objective it rebases on are charged. The objective rule reads the working
// objective on every pivot until it raises once, and stops reading it afterwards.
#[test]
fn the_steps_rule_raises_on_degenerate_pivots_without_reading_the_objective() {
    let (mut state, scaling) = core::covering();
    let tolerances = policy::SimplexPolicy::default();
    let limit = tolerances.perturbation.stall_pivots;
    let mut tally = perturbation::Tally::default();
    let mut counters = crate::counter::Counters::default();
    let mut perturbation = started();
    assert_eq!(
        perturbation.stall(tolerances.perturbation),
        perturbation::Stall::Steps(limit)
    );
    let mut progress = iteration::Progress::new();
    progress.begin(None);
    let mut watch = |counters: &mut crate::counter::Counters, step: f64| {
        progress
            .watch(
                (&mut perturbation, &mut tally),
                &mut state,
                &scaling,
                counters,
                tolerances,
                step > policy::ZERO,
            )
            .unwrap()
            .0
    };

    for _ in 0..limit {
        assert_eq!(watch(&mut counters, 1.0), None);
    }
    for _ in 1..limit {
        assert_eq!(watch(&mut counters, 0.0), None);
    }
    let waiting = counters;
    assert_eq!(watch(&mut counters, 0.0), None);

    assert_eq!(waiting.search.perturbation_raises, 0);
    assert_eq!(waiting.touched.passes.recomputed, 0);
    // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
    assert_eq!(counters.search.perturbation_raises, 1);
    assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4);
    assert_eq!(watch(&mut counters, 0.0), None);
    assert_eq!(counters.search.perturbation_raises, 1);
    assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4);
    assert_eq!(
        perturbation.stall(tolerances.perturbation),
        perturbation::Stall::Never
    );
}

#[test]
fn the_objective_rule_raises_once_the_working_objective_stalls() {
    let (mut state, scaling) = core::covering();
    let tolerances = policy::SimplexPolicy::default();
    let limit = tolerances.perturbation.stall_pivots;
    let mut tally = perturbation::Tally::default();
    let mut counters = crate::counter::Counters::default();
    let mut objective = ruled(policy::Raise::Objective);
    assert_eq!(
        objective.stall(tolerances.perturbation),
        perturbation::Stall::Objective(limit)
    );
    let mut progress = iteration::Progress::new();
    progress.begin(None);
    let mut watch = |counters: &mut crate::counter::Counters| {
        progress
            .watch(
                (&mut objective, &mut tally),
                &mut state,
                &scaling,
                counters,
                tolerances,
                true,
            )
            .unwrap()
            .0
    };

    // First watch establishes the initial best objective; the next `limit - 1` pivots fail to
    // improve it without yet reaching `limit`.
    assert_eq!(watch(&mut counters), None);
    assert_eq!(counters.touched.passes.recomputed, 4);
    for _ in 1..limit {
        assert_eq!(watch(&mut counters), None);
    }
    let waiting = counters;
    assert_eq!(watch(&mut counters), None);

    let per_pivot_reads = (u64::from(limit) + 1) * 4;
    assert_eq!(waiting.search.perturbation_raises, 0);
    assert_eq!(waiting.touched.passes.recomputed, u64::from(limit) * 4);
    assert_eq!(counters.search.perturbation_raises, 1);
    // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
    assert_eq!(
        counters.touched.passes.recomputed,
        per_pivot_reads + 3 + 3 * 4 + 4
    );

    // Once raised, further pivots neither raise again nor read the working objective.
    assert_eq!(watch(&mut counters), None);
    assert_eq!(counters.search.perturbation_raises, 1);
    assert_eq!(
        counters.touched.passes.recomputed,
        per_pivot_reads + 3 + 3 * 4 + 4
    );
    assert_eq!(
        objective.stall(tolerances.perturbation),
        perturbation::Stall::Never
    );
}

// In a debug build a d_j left with the wrong sign at a change of spread is an invariant error,
// not a pivot.
#[cfg(debug_assertions)]
#[test]
fn a_change_of_spread_mid_solve_checks_the_reduced_costs() {
    let (mut state, scaling) = core::covering();
    core::reduced(&mut state, [1.0, 2.0, -1.0, 0.0]);
    let tolerances = policy::SimplexPolicy::default();
    let mut tally = perturbation::Tally::default();
    let mut counters = crate::counter::Counters::default();
    let mut perturbation = started();
    perturbation.defer();
    let mut progress = iteration::Progress::new();
    progress.begin(None);

    let mut watched = Ok(None);
    for _ in 0..tolerances.perturbation.deferred_stall_pivots {
        watched = progress
            .watch(
                (&mut perturbation, &mut tally),
                &mut state,
                &scaling,
                &mut counters,
                tolerances,
                false,
            )
            .map(|(exit, _)| exit);
    }

    assert_eq!(watched.unwrap_err().at, "price::ensure_feasible");
}

// x1 + x2 ≥ 2 and x1 + x2 ≥ 1 over unit boxes at costs 1 and 2, on the slack basis: both
// logicals are below their lower bounds, by 2 and by 1, with exact weights 1.
fn two_rows() -> (state::State, scale::Scaling) {
    let mut builder = builder::Builder::new();
    let columns: Vec<_> = (0..2)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    for lower in [2, 1] {
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                row::Range::AtLeast(lower),
            )
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(
            columns
                .iter()
                .zip(1..)
                .map(|(&column, cost)| (column, cost)),
        ))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let state = state::State::slack(&model, &scaling);
    (state, scaling)
}

// Steepest edge recalled from Devex weights weighs every position exactly at the top of the
// next pivot, whatever the weights were, and leaves them exact.
#[test]
fn a_recall_from_devex_weighs_every_position_afresh() {
    let (mut state, scaling) = two_rows();
    let settings = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Account,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();
    dual.begin(&mut basis, solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();

    let weights = dual.pricing_mut();
    weights.switch(pricing::Mode::Devex);
    weights
        .restore((&[7.0, 9.0], weight::Provenance::Reference))
        .unwrap();
    weights.recall();
    assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);
    assert_ne!(
        dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
    assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
    assert_eq!(
        dual.pricing().weights().provenance(),
        weight::Provenance::Exact
    );
    assert_eq!(dual.take_diagnostics(&mut basis).devex.devex_recalls, 1);
    assert_eq!(
        dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
}

// Weights put back exact by a backtrack, or loaded, after a recall stand: the reweigh recalled for the weights
// they replace is no longer due.
#[test]
fn exact_weights_put_back_after_a_recall_are_not_weighed_again() {
    let (mut state, scaling) = two_rows();
    let settings = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Account,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();
    dual.begin(&mut basis, solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();

    let weights = dual.pricing_mut();
    weights.switch(pricing::Mode::Devex);
    weights.recall();
    weights
        .restore((&[7.0, 9.0], weight::Provenance::Exact))
        .unwrap();
    assert_eq!(
        dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
    assert_eq!(dual.pricing().weights().values(), &[7.0, 9.0]);

    let weights = dual.pricing_mut();
    weights.recall();
    let _ = weights.load(None);
    assert_eq!(
        dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
    assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
}

// Nonbasics stranded on a single steering stand-in side with dual-feasible opposite reduced cost
// retreat to their finite bound once when strict tolerances still fail exact vertex confirmation,
// but caller-tightened bounds are not treated as steering sides and a second failure still stops.
#[test]
fn unconfirmed_retreats_steering_nonbasics_once_when_strict_check_fails() {
    let mut builder = builder::Builder::new();
    let steer = column::Steering::of(column::SideRole::Owned, column::SideRole::Steering);
    let open = fixture::bounds(0, 1_i64 << 53);
    let x0 = builder.steered(open, steer).unwrap();
    let x1 = builder.steered(open, steer).unwrap();
    let x2 = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(fixture::terms([(x2, 3)]), row::Range::Equal(1))
        .unwrap();
    builder
        .row(
            fixture::terms([(x0, -1), (x1, 1), (x2, -1)]),
            row::Range::Equal(0),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(x0, -1), (x1, 1), (x2, 1)]))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::equilibrated(&model);
    let mut state = state::State::slack(&model, &scaling);
    let settings = policy::SimplexPolicy::default();
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();

    dual.begin(&mut basis, solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();

    // Place x0 at its steering upper bound with zero reduced cost (opposing basic x1).
    let v0 = slot::Var::from_slot(0);
    let v1 = slot::Var::from_slot(1);
    let v2 = slot::Var::from_slot(2);
    let mut dummy_col = crate::sparse::scattered::Scattered::new(2);
    dummy_col
        .add(
            slot::Position::from_slot(0),
            3.0,
            crate::sparse::scattered::Mode::Sparse,
        )
        .unwrap();
    state
        .placement()
        .pivot(
            slot::Position::from_slot(0),
            v2,
            &dummy_col,
            partition::Status::Lower,
        )
        .unwrap();
    dummy_col.clear();
    dummy_col
        .add(
            slot::Position::from_slot(1),
            1.0,
            crate::sparse::scattered::Mode::Sparse,
        )
        .unwrap();
    state
        .placement()
        .pivot(
            slot::Position::from_slot(1),
            v1,
            &dummy_col,
            partition::Status::Lower,
        )
        .unwrap();
    state
        .placement()
        .rest(v0, partition::Status::Upper)
        .unwrap();
    state.set_reduced(v0, 0.0).unwrap();
    dual.dual_basis(&mut basis)
        .refactor(&mut state, &scaling, &mut counters, None, None)
        .unwrap();
    state.lose_moved();
    dual.dual_basis(&mut basis)
        .primal(&mut state, &scaling)
        .unwrap();

    let mut vertex = bound::kernel::vertex::Vertex::new();
    assert_eq!(
        vertex.check(&model, &scaling, &state).unwrap(),
        bound::kernel::vertex::Fit::Outside
    );

    // First failure switches Loose -> Strict without retreating.
    assert_eq!(
        dual.unconfirmed(
            &mut basis,
            &model,
            &mut state,
            &scaling,
            &mut counters,
            None
        )
        .unwrap(),
        verification::Settlement::Continue
    );
    assert_eq!(
        state.partition().status(v0).unwrap(),
        partition::Status::Upper
    );

    // Second failure retreats v0 off its steering upper bound to Lower and recomputes x_B.
    assert_eq!(
        dual.unconfirmed(
            &mut basis,
            &model,
            &mut state,
            &scaling,
            &mut counters,
            None
        )
        .unwrap(),
        verification::Settlement::Continue
    );
    assert_eq!(
        state.partition().status(v0).unwrap(),
        partition::Status::Lower
    );
    let x1 = state.primal().value(v1).unwrap() * scaling.column_factor(v1);
    assert!((x1 - (1.0 / 3.0)).abs() < 1e-12, "unexpected x1={x1}");
    assert_eq!(
        vertex.check(&model, &scaling, &state).unwrap(),
        bound::kernel::vertex::Fit::Within
    );

    // Third failure stops with Numerical(Vertex).
    assert_eq!(
        dual.unconfirmed(
            &mut basis,
            &model,
            &mut state,
            &scaling,
            &mut counters,
            None
        )
        .unwrap(),
        verification::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
    );

    // If the bound was narrowed away from the built steering bound, it is not retreated.
    let mut narrowed = state::State::slack(&model, &scaling);
    narrowed
        .placement()
        .reshape(v0, fixture::bounds(0, (1_i64 << 53) - 1), &scaling)
        .unwrap();
    narrowed
        .placement()
        .rest(v0, partition::Status::Upper)
        .unwrap();
    narrowed.set_reduced(v0, 0.0).unwrap();
    let mut basis2 = basis::Basis::new(&scaling, settings);
    let mut dual2 = dual::Dual::new(&scaling, settings);
    dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
    dual2
        .start(
            &mut basis2,
            &mut narrowed,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    assert_eq!(
        dual2
            .unconfirmed(
                &mut basis2,
                &model,
                &mut narrowed,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
        verification::Settlement::Continue
    );
    assert_eq!(
        dual2
            .unconfirmed(
                &mut basis2,
                &model,
                &mut narrowed,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
        verification::Settlement::Stop(solve::Cause::Numerical(solve::Trouble::Vertex))
    );
}

// Entering Strict vertex recovery under adaptive Devex recalls exact steepest-edge weights and
// bars further adaptive switches to Devex, while Devex::Always and Devex::Off stay untouched.
#[test]
fn unconfirmed_recalls_steepest_edge_and_bars_adaptive_devex() {
    let mut builder = builder::Builder::new();
    let cols: Vec<_> = (0..2)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    for lower in [2, 1] {
        builder
            .row(
                fixture::terms(cols.iter().map(|&column| (column, 1))),
                row::Range::AtLeast(lower),
            )
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(
            cols.iter().zip(1..).map(|(&col, cost)| (col, cost)),
        ))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);
    let settings = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Account,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();
    dual.begin(&mut basis, solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();

    dual.pricing_mut().switch(pricing::Mode::Devex);
    dual.pricing_mut()
        .restore((&[5.0, 7.0], weight::Provenance::Reference))
        .unwrap();
    assert_eq!(dual.pricing().mode(), pricing::Mode::Devex);

    assert_eq!(
        dual.unconfirmed(
            &mut basis,
            &model,
            &mut state,
            &scaling,
            &mut counters,
            None
        )
        .unwrap(),
        verification::Settlement::Continue
    );
    assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);
    assert_ne!(
        dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
    assert_eq!(
        dual.pricing().weights().provenance(),
        weight::Provenance::Exact
    );
    assert_eq!(dual.take_diagnostics(&mut basis).devex.devex_recalls, 1);

    // Further refactor boundaries stay barred from switching back to Devex.
    for _ in 0..8 {
        for _ in 0..50 {
            dual.pricing_mut().record_entering(100);
            dual.pricing_mut().record_update_columns(2_000, 60, 0, 0);
            dual.pricing_mut().record_price(100, 10, 0);
            dual.pricing_mut().pivoted(20, 1.0e6);
        }
        dual.pricing_mut().refactor_boundary();
    }
    assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);

    // If the work account already switched back Devex -> DSE (leaving Reference provenance in DSE
    // mode), entering strict recovery schedules exact reweighing without double-counting
    // dse_switches.
    let mut state2 = state::State::slack(&model, &scaling);
    let mut basis2 = basis::Basis::new(&scaling, settings);
    let mut dual2 = dual::Dual::new(&scaling, settings);
    dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
    dual2
        .start(
            &mut basis2,
            &mut state2,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    dual2.pricing_mut().switch(pricing::Mode::Devex);
    dual2
        .pricing_mut()
        .restore((&[5.0, 7.0], weight::Provenance::Reference))
        .unwrap();
    dual2.pricing_mut().switch(pricing::Mode::Dse);
    assert_eq!(dual2.pricing().mode(), pricing::Mode::Dse);
    assert_eq!(
        dual2.pricing().weights().provenance(),
        weight::Provenance::Reference
    );
    let _ = dual2.take_diagnostics(&mut basis2);

    assert_eq!(
        dual2
            .unconfirmed(
                &mut basis2,
                &model,
                &mut state2,
                &scaling,
                &mut counters,
                None
            )
            .unwrap(),
        verification::Settlement::Continue
    );
    assert_eq!(dual2.pricing().mode(), pricing::Mode::Dse);
    assert_eq!(
        dual2.pricing().weights().pending(),
        weight::Pending::Reweigh
    );
    let recovery_diag = dual2.take_diagnostics(&mut basis2);
    assert_eq!(recovery_diag.devex.dse_switches, 0);
    assert_eq!(recovery_diag.devex.devex_recalls, 0);
    assert_ne!(
        dual2.dual_basis(&mut basis2).pivoting().renew().unwrap(),
        iteration::Work::NONE
    );
    assert_eq!(
        dual2.pricing().weights().provenance(),
        weight::Provenance::Exact
    );
}

// Severely underestimated DSE weights trigger leaving-row repick after refreshing w_r (capped at
// DSE_MAX_REPICKS per pivot), whereas certificate retries never repick away from the retried row.
#[test]
fn severely_underestimated_dse_weight_repicks_leaving_row_up_to_cap() {
    let mut builder = builder::Builder::new();
    let cols: Vec<_> = (0..4)
        .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    // Four independent infeasible rows: violations 1, 2, 3, 4 on the slack basis.
    for (idx, &col) in cols.iter().enumerate() {
        let lower = i64::try_from(idx + 1).unwrap();
        builder
            .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);
    let settings = policy::SimplexPolicy {
        pricing: policy::PricingPolicy {
            devex: policy::Devex::Off,
            chuzr: policy::Chuzr::Ranked,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();
    dual.begin(&mut basis, solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();

    // Row 0 has tiny drifted weight 0.001 (score 1/0.001 = 1000) while row 3 has exact weight 1.0
    // (score 16/1 = 16). Exact ||rho_0||^2 = 1.0 > 4 * 0.001, so refresh demotes row 0 and
    // repicks row 3.
    dual.pricing_mut()
        .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
        .unwrap();
    let allowance = crate::state::domain::Allowance::Loose(
        crate::policy::NumericalPolicy::default().feasibility.primal,
    );
    let initial = dual
        .dual_basis(&mut basis)
        .leaving(&state, allowance, |_| false)
        .unwrap()
        .unwrap();
    assert_eq!(initial.position, slot::Position::from_slot(0));

    let _ = dual
        .iteration(&mut basis)
        .run(
            &mut state,
            &scaling,
            &mut counters,
            initial,
            recovery::Attempt::First,
            None,
        )
        .unwrap();
    // Row 0 was refreshed to exact weight 1.0 and stayed unpivoted (still logical); row 3 pivoted.
    assert_eq!(
        dual.pricing()
            .weights()
            .get(slot::Position::from_slot(0))
            .unwrap(),
        1.0
    );
    assert_eq!(
        state
            .partition()
            .basic_at(slot::Position::from_slot(0))
            .unwrap(),
        slot::Var::from_slot(4)
    );
    assert_eq!(
        state
            .partition()
            .basic_at(slot::Position::from_slot(3))
            .unwrap(),
        slot::Var::from_slot(3)
    );

    // When 3 remaining rows are all severely underestimated, repicks stop at DSE_MAX_REPICKS = 2.
    let mut state2 = state::State::slack(&model, &scaling);
    let mut basis2 = basis::Basis::new(&scaling, settings);
    let mut dual2 = dual::Dual::new(&scaling, settings);
    dual2.begin(&mut basis2, solve::Pivots::new(1_000), None);
    dual2
        .start(
            &mut basis2,
            &mut state2,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    // Scores: row 0 (1/0.0001 = 10000), row 1 (4/0.001 = 4000), row 2 (9/0.01 = 900), row 3 (16/1 = 16).
    // Initial: row 0 -> repick 1: row 1 -> repick 2: row 2 (stops at cap = 2, pivots row 2!).
    dual2
        .pricing_mut()
        .restore((&[0.0001, 0.001, 0.01, 1.0], weight::Provenance::Exact))
        .unwrap();
    let initial2 = dual2
        .dual_basis(&mut basis2)
        .leaving(&state2, allowance, |_| false)
        .unwrap()
        .unwrap();
    assert_eq!(initial2.position, slot::Position::from_slot(0));
    let _ = dual2
        .iteration(&mut basis2)
        .run(
            &mut state2,
            &scaling,
            &mut counters,
            initial2,
            recovery::Attempt::First,
            None,
        )
        .unwrap();
    assert_eq!(
        state2
            .partition()
            .basic_at(slot::Position::from_slot(2))
            .unwrap(),
        slot::Var::from_slot(2)
    );
    // Row 3 was not reached due to DSE_MAX_REPICKS = 2 cap.
    assert_eq!(
        state2
            .partition()
            .basic_at(slot::Position::from_slot(3))
            .unwrap(),
        slot::Var::from_slot(7)
    );

    // Certificate retries (Attempt::Retry) never repick away from the retried row.
    let mut state3 = state::State::slack(&model, &scaling);
    let mut basis3 = basis::Basis::new(&scaling, settings);
    let mut dual3 = dual::Dual::new(&scaling, settings);
    dual3.begin(&mut basis3, solve::Pivots::new(1_000), None);
    dual3
        .start(
            &mut basis3,
            &mut state3,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    dual3
        .pricing_mut()
        .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
        .unwrap();
    let initial3 = dual3
        .dual_basis(&mut basis3)
        .leaving(&state3, allowance, |_| false)
        .unwrap()
        .unwrap();
    let _ = dual3
        .iteration(&mut basis3)
        .run(
            &mut state3,
            &scaling,
            &mut counters,
            initial3,
            recovery::Attempt::Retry,
            None,
        )
        .unwrap();
    assert_eq!(
        state3
            .partition()
            .basic_at(slot::Position::from_slot(0))
            .unwrap(),
        slot::Var::from_slot(0)
    );
}

// A resume copies the retry state with the rest of what a hold keeps, and an engine resumes as
// the held one only with the same retry state.
#[test]
fn a_resume_carries_the_retry_state() {
    let (_, scaling) = core::covering();
    let settings = policy::SimplexPolicy::default();
    let mut held = dual::Dual::new(&scaling, settings);
    held.session.retry = verification::Retry::default().pivoted(40).round(17);

    let mut resumed = dual::Dual::new(&scaling, settings);
    assert!(!resumed.resumes_as(&held));
    resumed.resume(&held);
    assert!(resumed.resumes_as(&held));
    assert!(resumed.retrying());

    resumed.session.retry = verification::Retry::default().pivoted(40).round(16);
    assert!(!resumed.resumes_as(&held));
}

// A retry's round leaves the stall watch's best objective scaled with the costs: the first pivot
// at the lower exponent that gains on the rescaled best has not stalled, and the next, which
// gains nothing, has. Leaving scales y and d back by the same power of two.
#[test]
fn a_round_rescales_the_best_objective_with_the_costs() {
    let (mut state, scaling) = core::covering();
    let settings = policy::SimplexPolicy::default();
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = crate::counter::Counters::default();
    dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();
    dual.step.progress.rebase(-3.0);

    let exponent = state.costs().exponent();
    dual.retry(
        &mut basis,
        (&mut state, &scaling, &mut counters),
        exponent - 2,
        None,
        None,
    )
    .unwrap();
    assert_eq!(state.costs().exponent(), exponent - 2);
    assert!(!dual.step.progress.stalled(-11.5, 1));
    assert!(dual.step.progress.stalled(-11.5, 1));

    // Leaving goes back to the activated exponent and scales y and d exactly.
    let before: state::price::Price = state.price().clone();
    dual.leave(
        &mut basis,
        &mut state,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    );
    assert_eq!(state.costs().exponent(), state.costs().activated());
    for (now, was) in state.price().y().values().iter().zip(before.y().values()) {
        assert_eq!(*now, *was * 0.25);
    }
}

// Escalating from Loose to Strict confirmation with a stale Forrest-Tomlin update chain refactors
// the basis before running Strict confirmation so stale LU drift does not trigger a false fault.
#[test]
fn escalating_to_strict_refactors_stale_inverse() {
    let mut builder = builder::Builder::new();
    let cols: Vec<_> = (0..16)
        .map(|_| builder.column(fixture::bounds(0, 100)).unwrap())
        .collect();
    for (idx, &col) in cols.iter().enumerate() {
        let lower = i64::try_from(idx + 1).unwrap();
        builder
            .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);
    let settings = policy::SimplexPolicy::default();
    let mut basis = basis::Basis::new(&scaling, settings);
    let mut dual = dual::Dual::new(&scaling, settings);
    let mut counters = crate::counter::Counters::default();
    dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
    dual.start(
        &mut basis,
        &mut state,
        &scaling,
        &mut counters,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
    )
    .unwrap();
    dual.dual_basis(&mut basis)
        .refactor(&mut state, &scaling, &mut counters, None, None)
        .unwrap();

    let allowance = crate::state::domain::Allowance::Loose(
        crate::policy::NumericalPolicy::default().feasibility.primal,
    );
    while !basis.inverse().stale() {
        let row = dual
            .dual_basis(&mut basis)
            .leaving(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        let _ = dual
            .iteration(&mut basis)
            .run(
                &mut state,
                &scaling,
                &mut counters,
                row,
                recovery::Attempt::First,
                None,
            )
            .unwrap();
    }
    assert!(basis.inverse().stale());

    let outcome = dual
        .unconfirmed(
            &mut basis,
            &model,
            &mut state,
            &scaling,
            &mut counters,
            None,
        )
        .unwrap();
    assert_eq!(outcome, verification::Settlement::Continue);
    assert!(!basis.inverse().stale());
    assert_eq!(dual.session.strictness, verification::Strictness::Strict);
}

#[test]
fn tabu_clear_once_and_start_after_blocked_shortlist_never_trip_pricing_choose_list() {
    const ROWS: usize = 300;
    let mut builder = builder::Builder::new();
    let cols: Vec<_> = (0..ROWS)
        .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    for (idx, &col) in cols.iter().enumerate() {
        let lower = if idx == 0 {
            10
        } else {
            i64::try_from(1 + (idx % 5)).unwrap()
        };
        builder
            .row(fixture::terms([(col, 1)]), row::Range::AtLeast(lower))
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(cols.iter().map(|&col| (col, 1))))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let settings = policy::SimplexPolicy {
        perturbation: policy::PerturbationPolicy {
            mode: policy::Perturbation::Off,
            ..policy::PerturbationPolicy::default()
        },
        pricing: policy::PricingPolicy {
            chuzr: policy::Chuzr::Gauged,
            ..policy::PricingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let allowance = crate::state::domain::Allowance::Loose(policy::Feasibility::default().primal);

    // Scenario 1: Block the highest-scoring row (row 0), build a shortlist over rows 1..300
    // excluding row 0, then reset recovery via `Dual::start` and `Dual::resume`.
    let mut state1 = state::State::slack(&model, &scaling);
    let mut basis1 = basis::Basis::new(&scaling, settings);
    let mut dual1 = dual::Dual::new(&scaling, settings);
    let mut counters = counter::Counters::default();
    dual1.begin(&mut basis1, solve::Pivots::new(1_000), None);
    dual1
        .start(
            &mut basis1,
            &mut state1,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    let pos0 = slot::Position::from_slot(0);
    basis1
        .recovery_mut()
        .forbid(recovery::Change::new(pos0, slot::Var::from_slot(0)));
    let first = match dual1
        .dual_basis(&mut basis1)
        .next_leaving(&state1, allowance)
        .unwrap()
    {
        dual::basis::Next::Leave { leaving, .. } => leaving,
        dual::basis::Next::Stop => panic!("expected row 0 to leave before blocking"),
    };
    assert_eq!(first.position, pos0);
    // Running the iteration blocks row 0 because its sole entering choice is tabu.
    assert_eq!(
        dual1
            .iteration(&mut basis1)
            .run(
                &mut state1,
                &scaling,
                &mut counters,
                first,
                recovery::Attempt::First,
                None,
            )
            .unwrap(),
        None
    );
    assert!(basis1.recovery().blocked());
    // Next `choose` builds the CHUZR shortlist while row 0 is excluded, picking a lower-score row.
    let second = match dual1
        .dual_basis(&mut basis1)
        .next_leaving(&state1, allowance)
        .unwrap()
    {
        dual::basis::Next::Leave { leaving, .. } => leaving,
        dual::basis::Next::Stop => panic!("expected non-blocked row to leave"),
    };
    assert_ne!(second.position, pos0);

    // Simulating a held basis resumed on a fresh recovery state must discard the tainted shortlist.
    let mut basis_resumed = basis::Basis::new(&scaling, settings);
    basis_resumed.resume(&basis1);
    let mut resumed = dual::Dual::new(&scaling, settings);
    resumed.resume(&dual1);
    resumed.begin(&mut basis_resumed, solve::Pivots::new(1_000), None);
    resumed
        .start(
            &mut basis_resumed,
            &mut state1,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    let after_resume = resumed
        .dual_basis(&mut basis_resumed)
        .choose_filtered(&state1, allowance)
        .unwrap()
        .unwrap();
    assert_eq!(after_resume.position, pos0);

    // Restarting `dual1` directly clears recovery exclusions and invalidates the shortlist.
    dual1.begin(&mut basis1, solve::Pivots::new(1_000), None);
    dual1
        .start(
            &mut basis1,
            &mut state1,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    let after_restart = dual1
        .dual_basis(&mut basis1)
        .choose_filtered(&state1, allowance)
        .unwrap()
        .unwrap();
    assert_eq!(after_restart.position, pos0);

    // Scenario 2: Block all 300 rows so `next_leaving` triggers `tabu.clear_once()`, invalidates
    // any shortlist state, re-selects row 0, and solves to optimality.
    let mut state2 = state::State::slack(&model, &scaling);
    let mut basis2 = basis::Basis::new(&scaling, settings);
    let mut dual2 = dual::Dual::new(&scaling, settings);
    dual2.begin(&mut basis2, solve::Pivots::new(2_000), None);
    dual2
        .start(
            &mut basis2,
            &mut state2,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    for slot in 0..ROWS {
        let slot_u32 = u32::try_from(slot).unwrap();
        basis2.recovery_mut().forbid(recovery::Change::new(
            slot::Position::from_slot(slot_u32),
            slot::Var::from_slot(slot_u32),
        ));
    }
    for _ in 0..ROWS {
        let dual::basis::Next::Leave { leaving, attempt } = dual2
            .dual_basis(&mut basis2)
            .next_leaving(&state2, allowance)
            .unwrap()
        else {
            panic!("expected leaving row before all 300 rows are blocked");
        };
        assert_eq!(
            dual2
                .iteration(&mut basis2)
                .run(&mut state2, &scaling, &mut counters, leaving, attempt, None)
                .unwrap(),
            None
        );
    }
    assert!(basis2.recovery().blocked());

    let recovered = dual2
        .dual_basis(&mut basis2)
        .next_leaving(&state2, allowance)
        .unwrap();
    match recovered {
        dual::basis::Next::Leave { leaving, attempt } => {
            assert_eq!(leaving.position, pos0);
            assert_eq!(attempt, recovery::Attempt::First);
        }
        dual::basis::Next::Stop => panic!("tabu.clear_once() should have unblocked row 0"),
    }
    assert!(!basis2.recovery().blocked());

    let exit = dual2
        .iterate(
            &mut basis2,
            &mut state2,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();
    assert_eq!(exit, iteration::Exit::Optimal);
}
