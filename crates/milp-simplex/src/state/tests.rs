//! Unit tests for simplex state consistency and pricing updates.

use milp_core::domain as core_domain;
use milp_core::index::Key as _;

use crate::model::{
    self, {builder, column, fixture},
};
use crate::sparse::scattered;
use crate::state::{self, cost, domain, partition, primal};
use crate::{policy, scale, session, slot};

impl state::State {
    pub(crate) fn set_dual(
        &mut self,
        row: slot::Row,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.price.set_dual(row, value)
    }

    pub(crate) fn drop_primal_for_fault_test(&mut self) {
        self.primal = primal::Primal::new(0);
    }
}

// Two unit columns in one row x0 + x1 in [0, 2], costs 3 and −4.
fn model() -> model::Model {
    let mut builder = builder::Builder::new();
    let first = builder.column(fixture::bounds(0, 1)).unwrap();
    let second = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(
            fixture::terms([(first, 1), (second, 1)]),
            fixture::between(0, 2),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(first, 3), (second, -4)]))
        .unwrap();

    builder.build()
}

// The pair on the slack basis.
fn pair() -> state::State {
    let model = model();

    state::State::slack(&model, &scale::Scaling::new(&model))
}

fn var(slot: u32) -> slot::Var {
    slot::Var::from_slot(slot)
}

#[test]
fn flipping_moves_only_wrong_signed_nonbasics_and_their_values() {
    let mut state = pair();
    state.set_reduced(var(0), 3.0).unwrap();
    state.set_reduced(var(1), -4.0).unwrap();

    let flipped = state
        .placement()
        .flip_infeasible(policy::numerical::DUAL_FEASIBILITY)
        .unwrap();

    assert_eq!(flipped, 1);
    assert_eq!(
        state.partition().status(var(1)).unwrap(),
        partition::Status::Upper
    );
    assert_eq!(state.primal().value(var(1)).unwrap(), 1.0);
    assert_eq!(
        state.partition().status(var(0)).unwrap(),
        partition::Status::Lower
    );
}

// Chunks are tested whole before any variable is, so the flips must match one-by-one tests at every
// chunk boundary, for a fixed variable, a basic one and reduced costs at the tolerance or NaN.
#[test]
fn flipping_by_chunk_matches_flipping_one_by_one() {
    let tolerance = policy::numerical::DUAL_FEASIBILITY;
    let mut builder = builder::Builder::new();
    let columns: Vec<_> = (0..37)
        .map(|slot| {
            builder
                .column(fixture::bounds(0, i64::from(slot != 20)))
                .unwrap()
        })
        .collect();
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            fixture::between(0, 9),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([])).unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);

    let reduced = [
        -1.0,
        1.0,
        -tolerance,
        tolerance,
        -2.0 * tolerance,
        2.0 * tolerance,
        f64::NAN,
        -0.0,
    ];
    for stride in 1..60_usize {
        let mut chunked = state::State::slack(&model, &scaling);
        for at in 0..38_u32 {
            let wrong = (at as usize).is_multiple_of(stride);
            let d = if wrong {
                *reduced.get((at as usize / stride + stride) % 8).unwrap()
            } else {
                0.0
            };
            if at % 3 == 1 && at < 37 {
                chunked
                    .placement()
                    .set_side_preserving_value(var(at), partition::Status::Upper)
                    .unwrap();
            }
            chunked.set_reduced(var(at), d).unwrap();
        }
        let mut single = chunked.clone();

        let flipped = chunked.placement().flip_infeasible(tolerance).unwrap();
        let mut expected = 0;
        for at in 0..38 {
            let moved = single
                .placement()
                .flip_if_infeasible(var(at), tolerance)
                .unwrap();
            expected += u32::from(moved);
        }

        assert_eq!(flipped, expected, "{stride}");
        for at in 0..38 {
            assert_eq!(
                chunked.partition().status(var(at)).unwrap(),
                single.partition().status(var(at)).unwrap()
            );
            assert_eq!(
                chunked.primal().value(var(at)).unwrap(),
                single.primal().value(var(at)).unwrap()
            );
        }
    }
}

#[test]
fn a_basic_variable_changes_status_only_through_a_pivot() {
    let mut state = pair();
    let logical = var(2);
    let position = slot::Position::from_slot(0);
    let mut column = scattered::Scattered::new(1);
    column.add(position, -1.0, scattered::Mode::Sparse).unwrap();

    assert!(state.placement().flip(&[logical], &column).is_err());
    assert!(state.flip_delta(logical).is_err());

    state
        .placement()
        .pivot(position, var(0), &column, partition::Status::Upper)
        .unwrap();

    assert_eq!(
        state.partition().status(var(0)).unwrap(),
        partition::Status::Basic(position)
    );
    assert_eq!(
        state.partition().status(logical).unwrap(),
        partition::Status::Upper
    );
    assert_eq!(state.primal().value(logical).unwrap(), 2.0);
    assert_eq!(state.primal().value(var(0)).unwrap(), 2.0);
    assert!(
        state
            .placement()
            .pivot(position, var(0), &column, partition::Status::Lower)
            .is_err()
    );
}

#[test]
fn working_costs_stay_the_sum_of_true_costs_perturbation_and_shifts() {
    let mut state = pair();

    state.perturb(var(0), 0.25).unwrap();
    state.perturb(var(0), 0.5).unwrap();
    state.set_reduced(var(1), -0.125).unwrap();
    state.shift_to_zero(var(1)).unwrap();

    assert_eq!(state.costs().working(var(0)).unwrap(), 3.5);
    assert_eq!(state.costs().working(var(1)).unwrap(), -3.875);
    assert_eq!(state.price().reduced(var(0)).unwrap(), 0.5);
    assert_eq!(state.price().reduced(var(1)).unwrap(), 0.0);
    assert!(state.costs().altered());

    state.restore_costs();

    assert_eq!(state.costs().working(var(0)).unwrap(), 3.0);
    assert_eq!(state.costs().working(var(1)).unwrap(), -4.0);
    assert!(!state.costs().altered());
}

// x0 ∈ [0, 2^50] is scaled by 2^16, so 10^-8 below its lower bound in scaled units is within
// the loose tolerance and beyond the strict one, which is 2^-9 of it.
#[test]
fn the_strict_tolerance_caps_what_a_column_scale_loosens() {
    let mut builder = builder::Builder::new();
    let wide = builder.column(fixture::bounds(0, 1 << 50)).unwrap();
    builder
        .row(fixture::terms([(wide, 1)]), fixture::between(0, 1))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(wide, 1)])).unwrap();
    let model = builder.build();
    let mut state = state::State::slack(&model, &scale::Scaling::new(&model));

    state.primal.set(var(0), -1e-8).unwrap();
    let loose = domain::Allowance::Loose(1e-7);
    let strict = domain::Allowance::Strict(1e-7);
    assert_eq!(state.infeasibility(var(0), loose).unwrap(), 0.0);
    assert_eq!(state.infeasibility(var(0), strict).unwrap(), -1e-8);
}

#[test]
fn infeasibility_is_signed_and_zero_within_the_tolerance() {
    let mut state = pair();
    let logical = var(2);

    state.primal.set(logical, 2.5).unwrap();
    assert_eq!(
        state
            .infeasibility(logical, domain::Allowance::Loose(1e-7))
            .unwrap(),
        0.5
    );

    state.primal.set(logical, -0.25).unwrap();
    assert_eq!(
        state
            .infeasibility(logical, domain::Allowance::Loose(1e-7))
            .unwrap(),
        -0.25
    );

    state.primal.set(logical, 2.0 + 1e-8).unwrap();
    assert_eq!(
        state
            .infeasibility(logical, domain::Allowance::Loose(1e-7))
            .unwrap(),
        0.0
    );

    state.primal.set(logical, f64::NAN).unwrap();
    assert!(
        state
            .infeasibility(logical, domain::Allowance::Loose(1e-7))
            .unwrap()
            .is_nan()
    );
}

// Perturbing and shifting list each variable once — even after a cancelling shift returns
// `shift[var]` to zero — and restoring through the list brings every working cost back to its
// true cost.
#[test]
fn restoring_the_listed_costs_restores_every_working_cost() {
    let mut state = pair();
    state.perturb(var(0), 1e-6).unwrap();
    state.perturb(var(0), 2e-6).unwrap();
    state.set_reduced(var(1), -0.5).unwrap();
    state.shift_to_zero(var(1)).unwrap();
    state.set_reduced(var(1), 0.5).unwrap();
    state.shift_to_zero(var(1)).unwrap();
    state.set_reduced(var(1), -0.25).unwrap();
    state.shift_to_zero(var(1)).unwrap();

    assert_eq!(state.costs().altered_count(), 2);
    assert!(state.costs().altered() && state.costs().differs());
    state.restore_costs();

    assert_eq!(state.costs().altered_count(), 0);
    assert!(!state.costs().altered() && !state.costs().differs());
}

// A box change records the net nonbasic move, or the basic whose row may now be infeasible. More
// distinct net-moved nonbasics than an eighth of the rows, here one, lose the record, as does a
// new basis; basic box changes and cancelling nonbasic moves never lose it.
#[test]
fn box_changes_are_recorded_until_too_many_or_a_new_basis_lose_them() {
    let mut state = pair();
    let scaling = scale::Scaling::new(&model());
    assert_eq!(state.moved().tracking(), primal::Tracking::Lost);
    state.settle_moved();
    assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);

    state
        .placement()
        .reshape(var(0), fixture::bounds(1, 1), &scaling)
        .unwrap();
    let nonbasics: Vec<_> = state.moved().nonbasics().collect();
    assert_eq!(nonbasics, vec![(var(0), 1.0)]);

    // Undoing var(0) back to its settled bound removes it with zero net move.
    state
        .placement()
        .reshape(var(0), fixture::bounds(0, 1), &scaling)
        .unwrap();
    assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
    assert!(!state.moved().has_nonbasics());

    // A basic box change does not count against the nonbasic limit.
    state
        .placement()
        .reshape(var(2), fixture::bounds(1, 2), &scaling)
        .unwrap();
    assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
    assert_eq!(state.moved().basics().collect::<Vec<_>>(), vec![var(2)]);

    state
        .placement()
        .reshape(var(0), fixture::bounds(1, 1), &scaling)
        .unwrap();
    assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
    state
        .placement()
        .reshape(var(1), fixture::bounds(1, 1), &scaling)
        .unwrap();
    assert_eq!(state.moved().tracking(), primal::Tracking::Lost);

    state.settle_moved();
    let partition = state.partition().clone();
    state.placement().restore(partition).unwrap();
    assert_eq!(state.moved().tracking(), primal::Tracking::Lost);
}

// The working objective over the support equals the sum over every variable through perturbing,
// shifting (back to zero too), restoring, resuming a hold and appending, and reads less while the
// support is a part of the variables.
#[test]
fn the_sum_over_the_support_equals_the_full_sum() {
    let mut rng = 0x5eed_u64;
    let mut next = |bound: u32| {
        rng = partition::SplitMix::mix(rng);
        u32::try_from(rng % u64::from(bound)).unwrap()
    };
    let vars = 150;
    let mut costs = cost::Costs::new(vars);
    let mut primal = primal::Primal::new(vars);
    for slot in 0..vars {
        let value = f64::from(next(2000)) / 7.0 - 100.0;
        primal.set(var(slot), value).unwrap();
    }
    let agree = |costs: &cost::Costs, primal: &primal::Primal| {
        let full = primal.dot(costs.working_values());
        let over = primal
            .dot_over(costs.working_values(), costs.support())
            .unwrap();
        assert_eq!(full, over);
    };

    agree(&costs, &primal);
    assert_eq!(costs.support().reads(), 3);
    for _ in 0..40 {
        let delta = f64::from(next(100)) / 8.0 - 6.0;
        costs.perturb(var(next(vars)), delta).unwrap();
        costs.shift(var(next(vars)), delta).unwrap();
        agree(&costs, &primal);
    }
    let shifted = var(next(vars));
    costs.shift(shifted, 0.5).unwrap();
    costs.shift(shifted, -0.5).unwrap();
    agree(&costs, &primal);
    assert!(costs.support().reads() < u64::from(vars));

    let held = costs.clone();
    costs.restore();
    agree(&costs, &primal);
    assert_eq!(costs.support().reads(), 3);
    costs.resume(&held);
    assert_eq!(costs, held);
    agree(&costs, &primal);

    costs.append();
    primal.append();
    primal.set(var(vars), 9.0).unwrap();
    costs.shift(var(vars), 2.0).unwrap();
    agree(&costs, &primal);
}

#[test]
fn a_non_finite_value_sends_the_working_objective_over_every_variable() {
    let mut state = pair();
    let vars = u64::from(state.partition().vars());
    assert_eq!(
        state.working_objective().unwrap().1.count(),
        state.costs.support().reads()
    );

    state.primal.set(var(2), f64::INFINITY).unwrap();
    state.primal.set(var(2), 0.0).unwrap();
    let (objective, pass) = state.working_objective().unwrap();

    assert_eq!(pass.count(), vars);
    assert_eq!(objective, state.primal.dot(state.costs.working_values()));
}

#[test]
fn dense_and_sparse_price_step_produce_identical_reduced_costs_and_crossed() {
    let cols = 120_u32;
    let mut builder = builder::Builder::new();
    let vars: Vec<_> = (0..cols)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(vars.iter().take(10).map(|&c| (c, 1))),
            fixture::between(0, 5),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);

    let mut dense_state = state::State::slack(&model, &scaling);
    let mut sparse_state = state::State::slack(&model, &scaling);
    for st in [&mut dense_state, &mut sparse_state] {
        for slot in 0..cols {
            let v = var(slot);
            st.set_reduced(v, if slot % 4 == 0 { -0.2 } else { 0.3 })
                .unwrap();
            if slot % 4 == 0 {
                st.placement().rest(v, partition::Status::Upper).unwrap();
            }
        }
    }

    let mut rho = scattered::Scattered::new(1);
    rho.add(slot::Row::from_slot(0), 1.5, scattered::Mode::Sparse)
        .unwrap();
    rho.tidy();

    let mut dense_row = scattered::Scattered::new(cols + 1);
    for slot in 0..cols {
        let v = var(slot);
        let alpha = match slot % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => 1e-15,
            3..=6 => 1.25,
            7..=10 => -2.5,
            11 => f64::NAN,
            _ => 0.5,
        };
        dense_row.add(v, alpha, scattered::Mode::Sparse).unwrap();
    }
    dense_row.tidy();
    // Copy into a wider-capacity row so tidy leaves it Tidy with keys.len()*4 < values.len()*3 -> sparse branch.
    let mut sparse_wide_row = scattered::Scattered::new((cols + 1) * 8);
    for &(k, v) in dense_row.entries().collect::<Vec<_>>().iter() {
        sparse_wide_row.add(k, v, scattered::Mode::Sparse).unwrap();
    }
    sparse_wide_row.tidy();
    assert_eq!(dense_row.pattern(), scattered::Pattern::Tidy);
    assert!(dense_row.keys_slice().len() * 4 >= dense_row.values().len() * 3);
    assert_eq!(sparse_wide_row.pattern(), scattered::Pattern::Tidy);
    assert!(sparse_wide_row.keys_slice().len() * 4 < sparse_wide_row.values().len() * 3);

    let leaving = var(cols);
    let theta = 0.4;
    let tol = policy::numerical::DUAL_FEASIBILITY;
    dense_state
        .price
        .step(
            theta,
            (&rho, &dense_row),
            leaving,
            &dense_state.partition,
            tol,
        )
        .unwrap();
    sparse_state
        .price
        .step(
            theta,
            (&rho, &sparse_wide_row),
            leaving,
            &sparse_state.partition,
            tol,
        )
        .unwrap();

    for slot in 0..=cols {
        let v = var(slot);
        assert_eq!(
            dense_state.price.reduced(v).unwrap().to_bits(),
            sparse_state.price.reduced(v).unwrap().to_bits(),
            "slot {slot}"
        );
    }
    assert_eq!(
        dense_state.crossed(tol).unwrap(),
        sparse_state.crossed(tol).unwrap()
    );
    dense_state
        .price
        .settle(&dense_state.partition, &dense_state.domain, tol)
        .unwrap();
    sparse_state
        .price
        .settle(&sparse_state.partition, &sparse_state.domain, tol)
        .unwrap();
    assert_eq!(
        dense_state.crossed(tol).unwrap(),
        sparse_state.crossed(tol).unwrap()
    );
}

#[test]
fn partition_side_and_domain_fixed_bitmap_stay_in_lockstep() {
    let mut builder = builder::Builder::new();
    let c0 = builder.column(fixture::bounds(2, 2)).unwrap();
    let c1 = builder.column(fixture::bounds(0, 5)).unwrap();
    let c2 = builder.column(fixture::bounds(1, 3)).unwrap();
    builder
        .row(
            fixture::terms([(c0, 1), (c1, 1), (c2, 1)]),
            fixture::between(4, 4),
        )
        .unwrap();
    builder
        .row(fixture::terms([(c1, 1), (c2, -1)]), fixture::between(0, 10))
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(c0, 1), (c1, 2), (c2, 3)]))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);

    let check_lockstep = |state: &state::State, count: u32| {
        let sides = state.partition.side_slice();
        let (fixed, fixed_count) = state.domain.fixed_bitmap();
        let structurals = state.partition.structurals();
        let mut seen_fixed = 0_u32;
        let mut seen_upper_structurals = 0_u32;
        for slot in 0..count {
            let v = var(slot);
            let status = state.partition.status(v).unwrap();
            let expected_side = match status {
                partition::Status::Basic(_) => 0_i8,
                partition::Status::Lower => 1_i8,
                partition::Status::Upper => -1_i8,
            };
            assert_eq!(sides.get(slot as usize).copied(), Some(expected_side));
            if slot < structurals && status == partition::Status::Upper {
                seen_upper_structurals += 1;
            }
            let is_fixed = state.domain.fixed(v).unwrap();
            assert_eq!(fixed.contains(slot), is_fixed);
            if is_fixed {
                seen_fixed += 1;
            }
        }
        assert_eq!(fixed_count, seen_fixed);
        assert_eq!(state.partition.upper_structurals(), seen_upper_structurals);
    };

    check_lockstep(&state, 5);
    state
        .placement()
        .rest(var(1), partition::Status::Upper)
        .unwrap();
    check_lockstep(&state, 5);
    // Exchanging a logical to Upper must not increment upper_structurals.
    state
        .partition
        .exchange(
            slot::Position::from_slot(0),
            var(2),
            partition::Status::Upper,
        )
        .unwrap();
    check_lockstep(&state, 5);
    // Exchanging an Upper structural into the basis decrements upper_structurals.
    state
        .partition
        .exchange(
            slot::Position::from_slot(1),
            var(1),
            partition::Status::Lower,
        )
        .unwrap();
    state
        .domain
        .set(var(0), fixture::bounds(0, 4), 1.0)
        .unwrap();
    state
        .domain
        .set(var(1), fixture::bounds(3, 3), 1.0)
        .unwrap();
    check_lockstep(&state, 5);

    let mut cloned = state.partition.clone();
    assert_eq!(
        cloned.upper_structurals(),
        state.partition.upper_structurals()
    );
    state
        .placement()
        .rest(var(0), partition::Status::Upper)
        .unwrap();
    check_lockstep(&state, 5);
    cloned.clone_from(&state.partition);
    assert_eq!(
        cloned.upper_structurals(),
        state.partition.upper_structurals()
    );

    let appended = state.domain.append(fixture::bounds(7, 7), 1.0, 1.0);
    assert_eq!(appended, var(5));
    state.partition.append();
    check_lockstep(&state, 6);
}

#[test]
fn all_lower_structural_price_step_matches_general_path() {
    let cols = 75_u32;
    let mut builder = builder::Builder::new();
    let vars: Vec<_> = (0..cols)
        .map(|_| builder.column(fixture::bounds(0, 5)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(vars.iter().take(8).map(|&c| (c, 1))),
            fixture::between(0, 10),
        )
        .unwrap();
    builder
        .row(
            fixture::terms(vars.iter().skip(8).take(8).map(|&c| (c, 1))),
            fixture::between(0, 10),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);

    let mut dense_state = state::State::slack(&model, &scaling);
    let mut sparse_state = state::State::slack(&model, &scaling);
    for st in [&mut dense_state, &mut sparse_state] {
        // Put row 0's logical at Upper while all nonbasic structurals stay at Lower.
        st.partition
            .exchange(
                slot::Position::from_slot(0),
                var(0),
                partition::Status::Upper,
            )
            .unwrap();
        assert_eq!(st.partition.upper_structurals(), 0);
        for slot in 0..cols + 2 {
            let v = var(slot);
            let d = if slot == cols {
                -0.15
            } else if slot % 5 == 0 {
                0.05
            } else {
                0.4
            };
            st.set_reduced(v, d).unwrap();
        }
    }

    let mut rho = scattered::Scattered::new(2);
    rho.add(slot::Row::from_slot(1), -0.75, scattered::Mode::Sparse)
        .unwrap();
    rho.tidy();

    let mut dense_row = scattered::Scattered::new(cols + 2);
    let mut sparse_row = scattered::Scattered::new((cols + 2) * 8);
    for slot in 0..cols + 2 {
        let v = var(slot);
        let alpha = match slot % 11 {
            0 => 0.0,
            1 => -0.0,
            2..=4 => 1.5,
            5..=7 => -2.25,
            _ => 0.25,
        };
        if alpha != 0.0 {
            dense_row.add(v, alpha, scattered::Mode::Dense).unwrap();
            sparse_row.add(v, alpha, scattered::Mode::Sparse).unwrap();
        }
    }
    dense_row.tidy_dense();
    sparse_row.tidy();
    assert!(dense_row.is_dense_tidy());
    assert!(!sparse_row.is_dense_tidy());

    let leaving = var(cols + 1);
    let tol = policy::numerical::DUAL_FEASIBILITY;
    dense_state
        .price
        .step(
            0.3,
            (&rho, &dense_row),
            leaving,
            &dense_state.partition,
            tol,
        )
        .unwrap();
    sparse_state
        .price
        .step(
            0.3,
            (&rho, &sparse_row),
            leaving,
            &sparse_state.partition,
            tol,
        )
        .unwrap();

    for slot in 0..cols + 2 {
        let v = var(slot);
        assert_eq!(
            dense_state.price.reduced(v).unwrap().to_bits(),
            sparse_state.price.reduced(v).unwrap().to_bits(),
            "slot {slot}"
        );
    }
    assert_eq!(
        dense_state.crossed(tol).unwrap(),
        sparse_state.crossed(tol).unwrap()
    );
}

#[test]
fn load_all_plain_working_matches_general_mask_path_bit_for_bit() {
    for &(rows, cols) in &[(1_u32, 4_u32), (8, 15), (17, 33)] {
        let mut builder = builder::Builder::new();
        let mut vars = Vec::new();
        for c in 0..cols {
            let hi = if c % 3 == 0 { 7 } else { 5 };
            vars.push(builder.column(fixture::bounds(0, hi)).unwrap());
        }
        for r in 0..rows {
            let mut terms = Vec::new();
            for (c, &v) in vars.iter().enumerate() {
                let c_u32 = u32::try_from(c).unwrap();
                if (c_u32 + r) % 3 == 0 || c_u32 == r % cols {
                    let coeff = if (c_u32 + r) % 2 == 0 { 2 } else { -3 };
                    terms.push((v, coeff));
                }
            }
            builder
                .row(fixture::terms(terms), fixture::between(0, 25))
                .unwrap();
        }
        let obj_terms = vars.iter().enumerate().filter_map(|(c, &v)| {
            let coeff = match c % 4 {
                0 => 3,
                1 => -5,
                2 => return None,
                _ => 7,
            };
            Some((v, coeff))
        });
        let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);

        let mut fast_state = state::State::slack(&model, &scaling);
        let mut ref_state = state::State::slack(&model, &scaling);

        let mut solved = scattered::Scattered::new(rows);
        for r in 0..rows {
            let val = match r % 4 {
                0 => 1.25,
                1 => -0.75,
                2 => -0.0,
                _ => 0.375,
            };
            if val != 0.0 || r % 4 == 2 {
                solved
                    .add(slot::Row::from_slot(r), val, scattered::Mode::Dense)
                    .unwrap();
            }
        }
        solved.tidy_dense();

        let basic_count = rows.min(cols) / 2;
        for st in [&mut fast_state, &mut ref_state] {
            for pos in 0..basic_count {
                let leave_side = if pos % 2 == 0 {
                    partition::Status::Lower
                } else {
                    partition::Status::Upper
                };
                st.partition
                    .exchange(slot::Position::from_slot(pos), var(pos), leave_side)
                    .unwrap();
            }
            for c in basic_count..cols {
                if c % 2 == 1 {
                    st.placement()
                        .rest(var(c), partition::Status::Upper)
                        .unwrap();
                }
            }
            for r in 0..rows {
                let logical = var(cols + r);
                if st.partition().status(logical).unwrap()
                    != partition::Status::Basic(slot::Position::from_slot(r))
                    && r % 2 == 0
                {
                    st.placement()
                        .rest(logical, partition::Status::Lower)
                        .unwrap();
                }
            }
            st.perturb(var(0), 0.125).unwrap();
            if cols > 2 {
                st.perturb(var(cols - 1), -0.375).unwrap();
            }
        }

        let all_mask = vec![true; cols as usize];
        let fast_res = fast_state
            .load_duals_scoped(&solved, &scaling, partition::scope::ColumnScope::All)
            .unwrap();
        let ref_res = ref_state
            .load_duals_scoped(
                &solved,
                &scaling,
                partition::scope::ColumnScope::Mask(&all_mask),
            )
            .unwrap();

        assert_eq!(
            fast_res.to_bits(),
            ref_res.to_bits(),
            "rows={rows}, cols={cols}"
        );
        for r in 0..rows {
            let row = slot::Row::from_slot(r);
            assert_eq!(
                fast_state.price().dual(row).unwrap().to_bits(),
                ref_state.price().dual(row).unwrap().to_bits(),
                "dual row={r}, rows={rows}"
            );
        }
        for slot in 0..(cols + rows) {
            let v = var(slot);
            assert_eq!(
                fast_state.price().reduced(v).unwrap().to_bits(),
                ref_state.price().reduced(v).unwrap().to_bits(),
                "reduced var={slot}, rows={rows}, cols={cols}"
            );
        }

        let short_solved = scattered::Scattered::new(rows - 1);
        assert!(
            fast_state
                .load_duals_scoped(&short_solved, &scaling, partition::scope::ColumnScope::All)
                .is_err()
        );
    }
}

// Row 0 has no basic, so only the reduced costs of its nonbasics read its dual.
#[test]
fn a_dual_that_is_not_finite_fails_the_residual_of_a_row_without_a_basic() {
    let mut builder = builder::Builder::new();
    let first = builder.column(fixture::bounds(0, 1)).unwrap();
    let second = builder.column(fixture::bounds(0, 1)).unwrap();
    for column in [first, second] {
        builder
            .row(fixture::terms([(column, 1)]), model::row::Range::AtLeast(0))
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms([(first, 1), (second, 1)]))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let load = |dual: f64, scope: partition::scope::ColumnScope<'_>| {
        let mut state = state::State::slack(&model, &scaling);
        state.partition = partition::Partition::crash(2, 2, &[Some(var(1)), None]);
        let mut solved = scattered::Scattered::new(2);
        solved
            .add(slot::Row::from_slot(0), dual, scattered::Mode::Dense)
            .unwrap();
        solved.tidy_dense();
        let (mut sums, mut comps) = ([0.0; 2], [0.0; 2]);
        [
            state.load_duals_scoped(&solved, &scaling, scope).unwrap(),
            state
                .load_duals_compensated_scoped(&solved, &scaling, scope)
                .unwrap()
                .0,
            state
                .load_duals_summing(&solved, &scaling, (&mut sums, &mut comps))
                .unwrap(),
        ]
    };

    for scope in [
        partition::scope::ColumnScope::All,
        partition::scope::ColumnScope::Mask(&[true, true]),
    ] {
        assert!(load(0.5, scope).iter().all(|residual| residual.is_finite()));
        for dual in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                load(dual, scope).iter().all(|residual| residual.is_nan()),
                "{dual}"
            );
        }
    }
}

#[test]
fn nonbasic_structurals_stay_exact_across_slack_crash_and_restored() {
    let slack = partition::Partition::slack(5, 2);
    assert_eq!(
        slack.nonbasic_structurals_slice(),
        &[var(0), var(1), var(2), var(3), var(4)]
    );

    let crash = partition::Partition::crash(5, 2, &[Some(var(3)), Some(var(1))]);
    assert_eq!(
        crash.nonbasic_structurals_slice(),
        &[var(0), var(2), var(4)]
    );

    let packed = session::snapshot::Packed::new(
        crash
            .statuses()
            .map(|(_, status)| session::snapshot::Status::from(status)),
    );
    let restored = partition::Partition::restored(&packed, 7, 2).unwrap();
    assert_eq!(
        restored.nonbasic_structurals_slice(),
        &[var(0), var(2), var(4)]
    );
}

// Two fully free columns resting at zero in one row.
fn free_pair() -> state::State {
    let mut builder = builder::Builder::new();
    let open = core_domain::Endpoint::Free;
    let columns = [(); 2].map(|()| {
        let bounds = column::Bounds::steered(open, open).unwrap();
        builder.steered(bounds, column::Steering::BOTH).unwrap()
    });
    builder
        .row(
            fixture::terms(columns.map(|column| (column, 1))),
            fixture::between(0, 2),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(columns[0], 1)]))
        .unwrap();
    let model = builder.build();
    let mut state = state::State::slack(&model, &scale::Scaling::new(&model));
    for slot in 0..2 {
        state.placement().rest_free(var(slot)).unwrap();
    }
    state
}

#[test]
fn a_value_that_is_not_a_number_moves_no_free_column() {
    let mut state = free_pair();
    state.set_reduced(var(0), f64::NAN).unwrap();
    state.set_reduced(var(1), 1.0).unwrap();
    assert_eq!(state.placement().leave_free(1e-7).unwrap(), 1);
    assert_eq!(state.primal().value(var(0)).unwrap(), 0.0);
    assert_ne!(state.primal().value(var(1)).unwrap(), 0.0);

    for side in [partition::Status::Lower, partition::Status::Upper] {
        let mut state = free_pair();
        for slot in 0..2 {
            state
                .placement()
                .set_side_preserving_value(var(slot), side)
                .unwrap();
        }
        let mut row = scattered::Scattered::new(3);
        row.add(var(0), f64::NAN, scattered::Mode::Sparse).unwrap();
        state.placement().turn_free(&row, 1.0).unwrap();
        assert_eq!(state.partition().status(var(0)).unwrap(), side);
    }
}

#[test]
fn a_basic_is_not_rested_at_zero() {
    let mut state = free_pair();
    let basic = state.partition().basic_at(slot::Position::from_slot(0));
    assert!(state.placement().rest_free(basic.unwrap()).is_err());
}
