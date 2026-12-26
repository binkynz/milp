//! Tests for clock-metered proof evaluation, frame budgets, and root-bound caching.

use std::cmp::Ordering;
use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;
use milp_exact::integer::Integer as _;
use milp_exact::{integer, value, vast};

use crate::bound::{effort, evaluation, multiplier};
use crate::model::{builder, column, row, term};
use crate::{policy, scale, session, slot, solve, state};

mod cutoff;

// w + x0 with 3w + x0 = 0 and w open both ways, whose multiplier 1/3 only the correction reaches.
fn torn() -> session::Session {
    let mut b = builder::Builder::new();
    let w = b
        .steered(
            column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
            column::Steering::BOTH,
        )
        .unwrap();
    let x0 = b.column(column::Bounds::new(0, 4).unwrap()).unwrap();
    let eq_terms = term::Terms::from_values([(w, 3), (x0, 1)]).unwrap();
    b.row(eq_terms, row::Range::Equal(0)).unwrap();
    let obj_terms = term::Terms::from_values([(w, 1), (x0, 1)]).unwrap();
    let (b, _) = b.objective(obj_terms).unwrap();
    let model = Arc::new(b.build());

    session::Session::new(model, policy::SimplexPolicy::default())
}

#[test]
fn a_stop_refuses_an_optimums_correction_and_leaves_the_clock_expired() {
    let mut spent = Vec::new();
    for stop in [u64::MAX, 1] {
        let mut sess = torn();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(policy::BoundEvaluationPolicy::Direct);
        let solve::Outcome::Optimal(view) = sess.solve_with_clock(req, None, &mut clk).unwrap()
        else {
            panic!("expected an optimum");
        };
        let mut frame = clk.push_stop_frame_sub_ticks(stop);
        let bound = view.safe_with_clock(frame.clock_mut()).unwrap();
        assert_eq!(bound.is_some(), stop == u64::MAX);
        assert_eq!(frame.is_expired(), stop == 1);
        spent.push(frame.finish());
    }
    assert!(spent.is_sorted_by(|whole, cut| cut < whole), "{spent:?}");
}

#[test]
fn safe_with_clock_meters_correction_once_per_settled_optimum() {
    let mut sess = torn();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
        .with_bound(policy::BoundEvaluationPolicy::Direct);

    let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
        solve::Outcome::Optimal(view) => view,
        other => panic!("expected optimal steered LP, got {other:?}"),
    };

    assert_eq!(view.safe_direct().unwrap(), None);

    // Inside DummyClockGuard, real clock remains uncharged and clock_recorded stays false.
    {
        let mut dummy = clk.enter_dummy();
        let b_dummy = view.safe_with_clock(dummy.clock_mut()).unwrap();
        assert!(b_dummy.is_some());
        assert!(dummy.elapsed_sub_ticks() > 0);
    }

    let before = clk.spent_sub_ticks();
    let before_384 = clk.family_count(clock::CounterFamily::Correction384);
    let before_wide = clk.family_count(clock::CounterFamily::CorrectionWide);
    let before_engine = clk.family_count(clock::CounterFamily::Engine);

    let bound1 = view.safe_with_clock(&mut clk).unwrap();
    assert!(bound1.is_some());
    let after = clk.spent_sub_ticks();
    let after_384 = clk.family_count(clock::CounterFamily::Correction384);
    let after_wide = clk.family_count(clock::CounterFamily::CorrectionWide);
    assert!(after > before);
    assert!(after_384 > before_384 || after_wide > before_wide);
    // The exact evaluation's own pass over the model is charged with its correction.
    let after_engine = clk.family_count(clock::CounterFamily::Engine);
    assert!(after_engine > before_engine);

    // Repeated calls on the same settled optimum do not double-charge DetClock.
    let bound2 = view.safe_with_clock(&mut clk).unwrap();
    assert_eq!(bound2, bound1);
    assert_eq!(clk.spent_sub_ticks(), after);
    assert_eq!(
        clk.family_count(clock::CounterFamily::Correction384),
        after_384
    );
    assert_eq!(
        clk.family_count(clock::CounterFamily::CorrectionWide),
        after_wide
    );
}

#[test]
fn bound_with_clock_respects_frame_budget_on_free_column_correction_across_ladder() {
    for n in [6_usize, 12, 24, 48] {
        let mut b = builder::Builder::new();
        let mut free_vars = Vec::with_capacity(n);
        for _ in 0..n {
            free_vars.push(
                b.steered(
                    column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                    column::Steering::BOTH,
                )
                .unwrap(),
            );
        }
        let slack_x = b.column(column::Bounds::new(0, 100).unwrap()).unwrap();
        for i in 0..n {
            let v0 = *free_vars.get(i).unwrap();
            let v1 = *free_vars.get((i + 1) % n).unwrap();
            b.row(
                term::Terms::from_values([(v0, 3), (v1, 2), (slack_x, 1)]).unwrap(),
                row::Range::Equal(i64::try_from(i + 1).unwrap()),
            )
            .unwrap();
        }
        let mut obj = vec![(slack_x, 1)];
        for (i, &v) in free_vars.iter().enumerate() {
            obj.push((v, i64::try_from((i % 5) + 1).unwrap()));
        }
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        let model = Arc::new(b.build());

        let run_with_cap = |cap_sub_ticks: u64| {
            let mut sess =
                session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let solve_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)))
                .with_bound(policy::BoundEvaluationPolicy::Direct);
            let out = sess.solve_with_clock(solve_req, None, &mut clk).unwrap();
            assert!(matches!(out, solve::Outcome::Unsolved(_)));

            let before = clk.spent_sub_ticks();
            let mut frame = clk.push_frame_sub_ticks(cap_sub_ticks);
            let bound = sess.bound_with_clock(frame.clock_mut()).unwrap();
            let _ = frame.finish();
            let delta = clk.spent_sub_ticks().saturating_sub(before);
            let c384 = clk.family_count(clock::CounterFamily::Correction384);
            let cwide = clk.family_count(clock::CounterFamily::CorrectionWide);
            (bound, delta, c384, cwide)
        };

        let (zero_bound, _, zero_384, zero_wide) = run_with_cap(0);
        assert_eq!(zero_bound, None);
        assert_eq!(zero_384, 0, "n={n}: zero budget must skip 384-bit kernel");
        assert_eq!(zero_wide, 0, "n={n}: zero budget must skip wide kernel");

        // A 1-wu budget that refuses must not spill into CorrectionWide (`Vast` fallback).
        let (tiny_bound, tiny_delta, _, tiny_wide) =
            run_with_cap(clock::DetClock::work_units_to_sub_ticks(1));
        if tiny_bound.is_none() {
            assert_eq!(tiny_wide, 0, "n={n}: Refusal::Allowance skipped Vast");
        }
        let tight_slack = clock::DetClock::work_units_to_sub_ticks(64);
        assert!(
            tiny_delta <= clock::DetClock::work_units_to_sub_ticks(1).saturating_add(tight_slack),
            "n={n}: tiny bounded delta {tiny_delta} exceeded tight slack"
        );

        let cap_wu = clock::DetClock::work_units_to_sub_ticks(256);
        let (_, bounded_delta, _, _) = run_with_cap(cap_wu);
        let pass_slack = clock::DetClock::work_units_to_sub_ticks(64);
        assert!(
            bounded_delta <= cap_wu.saturating_add(pass_slack),
            "n={n}: bounded correction delta {bounded_delta} exceeded cap {cap_wu} + slack"
        );
    }
}

#[test]
fn root_bound_with_clock_does_not_poison_cached_interior_on_transient_budget_expiry() {
    for n in [6_usize, 12] {
        let mut b = builder::Builder::new();
        let mut free_vars = Vec::with_capacity(n);
        for _ in 0..n {
            free_vars.push(
                b.steered(
                    column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                    column::Steering::BOTH,
                )
                .unwrap(),
            );
        }
        let slack_x = b.column(column::Bounds::new(0, 100).unwrap()).unwrap();
        for i in 0..n {
            let v0 = *free_vars.get(i).unwrap();
            let v1 = *free_vars.get((i + 1) % n).unwrap();
            b.row(
                term::Terms::from_values([(v0, 3), (v1, 2), (slack_x, 1)]).unwrap(),
                row::Range::Equal(i64::try_from(i + 1).unwrap()),
            )
            .unwrap();
        }
        let mut obj = vec![(slack_x, 1)];
        for (i, &v) in free_vars.iter().enumerate() {
            obj.push((v, i64::try_from((i % 5) + 1).unwrap()));
        }
        let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
        let model = Arc::new(b.build());

        let mut sess = session::Session::new(model, policy::SimplexPolicy::default());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let solve_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)))
            .with_bound(policy::BoundEvaluationPolicy::Direct);
        assert!(matches!(
            sess.solve_with_clock(solve_req, None, &mut clk).unwrap(),
            solve::Outcome::Unsolved(_)
        ));

        // Produce a refused reading (`Refusal::Allowance`) so `root_bound_with_clock` engages.
        let mut tiny_frame = clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(1));
        assert_eq!(sess.bound_with_clock(tiny_frame.clock_mut()).unwrap(), None);
        let _ = tiny_frame.finish();

        // Zero-tick and mid-flight 1-tick transient expiries must NOT poison `CachedInterior`.
        for cap_wu in [0_u64, 1] {
            let mut aux_frame =
                clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(cap_wu));
            assert_eq!(
                sess.root_bound_with_clock(solve::Pivots::new(64), aux_frame.clock_mut())
                    .unwrap(),
                None
            );
            let _ = aux_frame.finish();
        }

        // Subsequent call on the same objective with ample budget still recovers a bound.
        let recovered = sess
            .root_bound_with_clock(solve::Pivots::new(64), &mut clk)
            .unwrap();
        assert!(
            recovered.is_some(),
            "n={n}: transient budget exhaustion must not poison CachedInterior"
        );
    }
}

// Two free columns of one pattern but two costs ask for multipliers that cannot be: the 384-bit
// run finds that with every value in range, so the wide pass, which would find it again, never
// starts, and the reading is refused for the contradiction.
#[test]
fn a_contradiction_within_the_range_runs_no_wide_pass() {
    let mut b = builder::Builder::new();
    let free = column::Bounds::new(-(1 << 20), 1 << 20).unwrap();
    let first = b.steered(free, column::Steering::BOTH).unwrap();
    let second = b.steered(free, column::Steering::BOTH).unwrap();
    let slack = b.column(column::Bounds::new(0, 100).unwrap()).unwrap();
    for coefficient in [3, 2] {
        let terms = [(first, coefficient), (second, coefficient), (slack, 1)];
        b.row(
            term::Terms::from_values(terms).unwrap(),
            row::Range::Equal(1),
        )
        .unwrap();
    }
    let costs = [(first, 1), (second, 2), (slack, 1)];
    let (b, _) = b
        .objective(term::Terms::from_values(costs).unwrap())
        .unwrap();
    let mut sess = session::Session::new(Arc::new(b.build()), policy::SimplexPolicy::default());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)))
        .with_bound(policy::BoundEvaluationPolicy::Direct);
    assert!(matches!(
        sess.solve_with_clock(req, None, &mut clk).unwrap(),
        solve::Outcome::Unsolved(_)
    ));

    assert_eq!(sess.bound_with_clock(&mut clk).unwrap(), None);
    assert!(clk.family_count(clock::CounterFamily::Correction384) > 0);
    assert_eq!(clk.family_count(clock::CounterFamily::CorrectionWide), 0);
}

pub(super) fn vast_from_limbs(limbs: [u64; 6]) -> vast::Vast {
    let mut acc = vast::Vast::ZERO;
    for &limb in limbs.iter().rev() {
        acc = acc
            .checked_shl(64)
            .unwrap()
            .checked_add(&vast::Vast::from_i128(i128::from(limb)))
            .unwrap();
    }
    acc
}

pub(super) fn rational(value: &value::Value) -> integer::Fraction<vast::Vast> {
    let num = vast_from_limbs(value.magnitude());
    let num = match value.sign() {
        Ordering::Less => num.checked_neg().unwrap(),
        Ordering::Equal | Ordering::Greater => num,
    };
    let den = vast_from_limbs(value.denominator())
        .checked_shl(u32::from(value.exponent()))
        .unwrap();
    integer::Fraction::new(num, den).unwrap()
}

// min 4w + x over 6w + 2x ∈ [1, 53] and 2w + 3x ∈ [2, 53] with w open both ways and x above, whose
// optimum is −48/7. A bound refused before its budget paid for the reduced costs leaves some from
// before it, and a shift that read those gave 2/3.
#[test]
fn root_bound_does_not_shift_reduced_costs_a_spent_budget_left_unfinished() {
    let mut b = builder::Builder::new();
    let w = b
        .steered(
            column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
            column::Steering::BOTH,
        )
        .unwrap();
    let x = b
        .steered(
            column::Bounds::new(0, 1 << 20).unwrap(),
            column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
        )
        .unwrap();
    for (terms, least) in [([(w, 6), (x, 2)], 1), ([(w, 2), (x, 3)], 2)] {
        b.row(
            term::Terms::from_values(terms).unwrap(),
            row::Range::between(least, 53).unwrap(),
        )
        .unwrap();
    }
    let costs = term::Terms::from_values([(w, 4), (x, 1)]).unwrap();
    let (b, _) = b.objective(costs).unwrap();
    let model = Arc::new(b.build());

    let mut sess = session::Session::new(model, policy::SimplexPolicy::default());
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2)))
        .with_bound(policy::BoundEvaluationPolicy::Direct);
    let out = sess.solve_with_clock(req, None, &mut clk).unwrap();
    assert!(matches!(out, solve::Outcome::Unsolved(_)));

    let mut frame = clk.push_frame_sub_ticks(0);
    assert_eq!(sess.bound_with_clock(frame.clock_mut()).unwrap(), None);
    let _ = frame.finish();

    let root = sess.root_bound(solve::Pivots::new(10_000)).unwrap();
    assert!(root.is_none_or(|root| root.value().approximate() <= -48.0 / 7.0));
}

// A pass that stops at the first column leaves the second's reduced cost from the evaluation
// before it: that pricing is not handed out, and is recomputed where a caller asks for all of it.
#[test]
fn a_pass_that_stops_early_hands_out_no_stale_reduced_costs() {
    let mut b = builder::Builder::new();
    let open = b
        .steered(
            column::Bounds::new(0, 1 << 20).unwrap(),
            column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
        )
        .unwrap();
    let boxed = b.column(column::Bounds::new(0, 5).unwrap()).unwrap();
    let terms = term::Terms::from_values([(open, 1), (boxed, 1)]).unwrap();
    b.row(terms, row::Range::between(1, 9).unwrap()).unwrap();
    let costs = term::Terms::from_values([(open, 1), (boxed, 7)]).unwrap();
    let (b, _) = b.objective(costs).unwrap();
    let model = b.build();
    let scaling = scale::Scaling::new(&model);
    let state = state::State::slack(&model, &scaling);
    let objective = model.objective(state.costs().objective()).unwrap();
    let exponent = scaling.objective_exponent(objective);
    let boxes = state.domain().boxes();
    // A multiplier in model units, brought to the row's scale.
    let power = scaling.exponent(slot::Row::from_slot(0)).unwrap() - exponent;
    let multipliers = |dual: f64| {
        let dual = dual * scale::Scaling::power(power);
        let mut rounded = multiplier::Multipliers::new(model.rows());
        rounded
            .round(&scaling, exponent, [dual].into_iter())
            .unwrap();
        rounded
    };
    let of = |pricing: evaluation::pricing::EvaluatedPricing<'_>| {
        let of = |slot| {
            let &reduced = pricing.reduced().get(slot::Var::from_slot(slot)).unwrap();
            value::Value::new(reduced, pricing.common()).approximate()
        };
        [of(0), of(1)]
    };

    let mut evaluation = evaluation::Evaluation::new(model.rows(), model.columns());
    assert!(
        evaluation.as_evaluated_pricing().is_none(),
        "nothing evaluated"
    );
    let whole = evaluation.evaluate(&multipliers(0.0), &model, boxes, objective);
    assert!(matches!(whole, evaluation::Reading::Value(_)), "{whole:?}");
    let mut spent = effort::Effort::default();
    let kept = evaluation.whole(&model, &mut spent).unwrap();
    assert_eq!(of(kept.pricing()), [1.0, 7.0]);
    assert_eq!(spent, effort::Effort::default(), "a finished pass is free");

    // R = (1 - 2, 7 - 2): the first picks its open upper side, so the pass stops there.
    let cut = evaluation.evaluate(&multipliers(2.0), &model, boxes, objective);
    assert_eq!(cut, evaluation::Reading::Unbounded);
    assert!(evaluation.as_evaluated_pricing().is_none());
    assert!(evaluation.reduced(slot::Var::from_slot(1)).is_none());
    let recomputed = evaluation.whole(&model, &mut spent).unwrap();
    assert_eq!(of(recomputed.pricing()), [-1.0, 5.0]);
    assert_ne!(spent, effort::Effort::default());
}
