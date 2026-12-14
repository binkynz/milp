//! Unit and integration tests for the dual simplex engine.

use milp_core::clock;

use crate::basis::{self, recovery};
use crate::dual;
use crate::dual::iteration;
use crate::dual::iteration::pivot;
use crate::dual::perturbation;
use crate::dual::ratio;
use crate::index::Key as _;
use crate::model::{
    column, row, {builder, fixture},
};
use crate::policy;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{counter, scale, slot};

// One row x1 + x2 + x3 in [2, 3] over unit boxes, with costs 1, 2, 3, on the slack basis.
pub(super) fn covering() -> (state::State, scale::Scaling) {
    covering_at_least(2)
}

fn covering_at_least(lower: i64) -> (state::State, scale::Scaling) {
    let mut builder = builder::Builder::new();
    let columns: Vec<_> = (0..3)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            fixture::between(lower, 3),
        )
        .unwrap();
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
    let mut state = state::State::slack(&model, &scaling);
    reduced(&mut state, [1.0, 2.0, 3.0, 0.0]);

    (state, scaling)
}

pub(super) fn reduced(state: &mut state::State, values: [f64; 4]) {
    for (slot, value) in (0..).zip(values) {
        state
            .set_reduced(slot::Var::from_slot(slot), value)
            .unwrap();
    }
}

// ρ_r = B⁻ᵀe_r = −e_r on the slack basis, so the pivot row is −1 on every structural.
fn pivot_row() -> scattered::Scattered<slot::Var> {
    let mut row = scattered::Scattered::new(4);
    for slot in 0..3 {
        row.add(slot::Var::from_slot(slot), -1.0, scattered::Mode::Sparse)
            .unwrap();
    }
    row
}

fn limits_of(attempt: recovery::Attempt, pivot: f64) -> ratio::Limits {
    let feasibility = policy::Feasibility {
        primal: policy::Feasibility::default().primal,
        dual: policy::DUAL_FEASIBILITY,
    };
    ratio::Limits::of(attempt, pivot, &feasibility, ratio::Relaxation::Harris)
}

fn limits() -> ratio::Limits {
    limits_of(recovery::Attempt::First, 1e-9)
}

#[test]
fn the_ratio_test_flips_through_breakpoints_until_the_slope_turns() {
    let (state, scaling) = covering();
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 2.0,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert_eq!(
        choice,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(1),
            alpha: -1.0,
            step: 2.0
        }
    );
    assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);
    assert_eq!(ratio.group(), &[slot::Var::from_slot(1)]);
}

// x1's breakpoint lies 1e-8 past x0's, inside the dual tolerance: with the relaxation the larger
// |α| of x1 enters, without it x0 does, at its own breakpoint.
#[test]
fn without_the_relaxation_the_ratio_test_takes_the_first_breakpoint_as_it_is() {
    let (mut state, scaling) = covering();
    reduced(&mut state, [1.0, 2.0 * (1.0 + 1e-8), 3.0, 0.0]);
    let mut row = scattered::Scattered::new(4);
    for (slot, alpha) in (0..).zip([-1.0, -2.0, -1.0]) {
        row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
            .unwrap();
    }
    let textbook = ratio::Limits::of(
        recovery::Attempt::First,
        1e-9,
        &policy::Feasibility {
            primal: policy::Feasibility::default().primal,
            dual: policy::DUAL_FEASIBILITY,
        },
        ratio::Relaxation::Textbook,
    );
    let mut ratio = ratio::Ratio::default();

    let relaxed = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 0.5,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();
    let exact = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 0.5,
                limits: textbook,
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert_eq!(textbook.dual(), 0.0);
    assert_eq!(
        relaxed,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(1),
            alpha: -2.0,
            step: 1.0 + 1e-8
        }
    );
    assert_eq!(
        exact,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(0),
            alpha: -1.0,
            step: 1.0
        }
    );
}

#[test]
fn the_ratio_test_reports_a_ray_when_every_breakpoint_leaves_the_slope_positive() {
    let (state, scaling) = covering();
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 3.5,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert_eq!(choice, ratio::Choice::Ray);
    assert!(ratio.flips().is_empty());
}

// Breakpoints at 1, 1.5 and 2 with |α| of 1, 2 and 1 drop the slope by 4 in all, short of 4.5.
#[test]
fn a_retried_row_enters_at_its_strongest_passed_group_instead_of_reporting_a_ray() {
    let (state, scaling) = covering();
    let mut ratio = ratio::Ratio::default();
    let mut row = scattered::Scattered::new(4);
    for (slot, alpha) in (0..).zip([-1.0, -1.0, -2.0]) {
        row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
            .unwrap();
    }
    let strongest = limits_of(recovery::Attempt::Retry, 1e-9);

    let ray = ratio.choose(
        ratio::Request {
            row: &row,
            direction: -1.0,
            slope: 4.5,
            limits: limits(),
        },
        &state,
        &scaling,
        |_| false,
    );
    let choice = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 4.5,
                limits: strongest,
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert_eq!(ray.unwrap(), ratio::Choice::Ray);
    assert_eq!(
        choice,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(2),
            alpha: -2.0,
            step: 1.5
        }
    );
    assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);
    assert_eq!(ratio.group(), &[slot::Var::from_slot(2)]);
}

// x2 at its upper bound has the wrong sign for this row. Excluding x0 keeps it from entering
// but not from flipping: stepping past its breakpoint unflipped would leave it dual infeasible.
#[test]
fn an_excluded_candidate_still_flips_but_never_enters() {
    let (mut state, scaling) = covering();
    state
        .placement()
        .rest(slot::Var::from_slot(2), partition::Status::Upper)
        .unwrap();
    let excluded = |var| var == slot::Var::from_slot(0);
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 1.5,
                limits: limits(),
            },
            &state,
            &scaling,
            excluded,
        )
        .unwrap();

    assert_eq!(
        choice,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(1),
            alpha: -1.0,
            step: 2.0
        }
    );
    assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);

    let choice = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 0.5,
                limits: limits(),
            },
            &state,
            &scaling,
            excluded,
        )
        .unwrap();

    assert_eq!(choice, ratio::Choice::Blocked);
    assert!(ratio.flips().is_empty());
}

// The slope left after every breakpoint is within the primal tolerance: passing them all would
// leave the row feasible, so the step enters at the strongest passed group rather than stop.
#[test]
fn a_slope_left_within_rounding_enters_instead_of_reporting_a_ray() {
    let (state, scaling) = covering();
    let mut ratio = ratio::Ratio::default();

    let tie = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 3.0 + 1e-12,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();
    let ray = ratio
        .choose(
            ratio::Request {
                row: &pivot_row(),
                direction: -1.0,
                slope: 3.0 + 1e-3,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert_eq!(
        tie,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(0),
            alpha: -1.0,
            step: 1.0
        }
    );
    assert_eq!(ray, ratio::Choice::Ray);
}

// x2's entry is below the pivot tolerance, so it never enters, yet the exact certificate counts
// its |α|·(u − l): a slope it could absorb is no ray.
#[test]
fn a_slope_entries_below_the_pivot_tolerance_could_absorb_is_no_ray() {
    let (state, scaling) = covering();
    let mut row = scattered::Scattered::new(4);
    for (slot, alpha) in (0..).zip([-1.0, -1.0, -0.1]) {
        row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
            .unwrap();
    }
    let limits = limits_of(recovery::Attempt::First, 0.5);
    let mut ratio = ratio::Ratio::default();

    let absorbed = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 2.05,
                limits,
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();
    let ray = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 2.5,
                limits,
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    assert!(
        matches!(absorbed, ratio::Choice::Enter { var, .. } if var != slot::Var::from_slot(2)),
        "{absorbed:?}"
    );
    assert_eq!(ray, ratio::Choice::Ray);
}

// Every entry is below the pivot tolerance, yet together they could absorb the slope: neither
// a ray nor a pivot, on the first pricing of the row or on its retry.
#[test]
fn a_slope_only_entries_below_the_pivot_tolerance_could_absorb_asks_for_a_smaller_one() {
    let (state, scaling) = covering();
    let mut row = scattered::Scattered::new(4);
    for slot in 0..3 {
        row.add(slot::Var::from_slot(slot), -0.1, scattered::Mode::Sparse)
            .unwrap();
    }
    let mut ratio = ratio::Ratio::default();
    let mut choose = |attempt, slope| {
        ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope,
                    limits: limits_of(attempt, 0.5),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap()
    };

    let first = choose(recovery::Attempt::First, 0.25);
    let retry = choose(recovery::Attempt::Retry, 0.25);
    let ray = choose(recovery::Attempt::First, 0.5);

    assert_eq!(first, ratio::Choice::Hidden);
    assert_eq!(retry, ratio::Choice::Hidden);
    assert_eq!(ray, ratio::Choice::Ray);
    assert!(ratio.flips().is_empty());
}

#[test]
fn harris_groups_near_ties_and_picks_the_largest_pivot() {
    let (mut state, scaling) = covering();
    reduced(
        &mut state,
        [1.0, 2.0 + 0.5 * policy::DUAL_FEASIBILITY, 3.0, 0.0],
    );
    let mut row = pivot_row();
    row.add(slot::Var::from_slot(1), -1.0, scattered::Mode::Sparse)
        .unwrap();
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 0.5,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        )
        .unwrap();

    let ratio::Choice::Enter { var, alpha, .. } = choice else {
        panic!("{choice:?}");
    };
    assert_eq!((var, alpha), (slot::Var::from_slot(1), -2.0));
    assert_eq!(
        ratio.group(),
        &[slot::Var::from_slot(0), slot::Var::from_slot(1)]
    );
}

// Groups x1 at t = 1 with |α| = 1 and x2 at t = 2 with |α| = 0.5, then the turn at x3 at t = 3,
// tabu. A turning group with nothing that may enter gives way to the strongest passed group: x1
// enters, not x2, the latest, and nothing flips.
#[test]
fn a_turning_group_that_may_not_enter_gives_way_to_the_strongest() {
    let (mut state, scaling) = covering();
    reduced(&mut state, [1.0, 1.0, 3.0, 0.0]);
    let mut pivot_row = scattered::Scattered::new(4);
    for (slot, alpha) in [(0, -1.0), (1, -0.5), (2, -1.0)] {
        pivot_row
            .add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
            .unwrap();
    }
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::Request {
                row: &pivot_row,
                direction: -1.0,
                slope: 2.0,
                limits: limits(),
            },
            &state,
            &scaling,
            |var| var == slot::Var::from_slot(2),
        )
        .unwrap();

    assert_eq!(
        choice,
        ratio::Choice::Enter {
            var: slot::Var::from_slot(0),
            alpha: -1.0,
            step: 1.0,
        }
    );
    assert!(ratio.flips().is_empty());
}

#[test]
fn perturbing_a_dual_degenerate_basis_keeps_every_reduced_cost_feasible() {
    let (mut state, scaling) = covering();
    reduced(&mut state, [0.0, 0.0, -1.0, 0.0]);
    for slot in [1, 2] {
        state
            .placement()
            .rest(slot::Var::from_slot(slot), partition::Status::Upper)
            .unwrap();
    }
    let mut perturbation =
        perturbation::Perturbation::new(policy::Perturbation::On, policy::Raise::Objective);
    perturbation.begin();

    let _ = perturbation
        .apply(&mut state, &scaling, policy::PerturbationPolicy::default())
        .unwrap();

    let d = |slot| state.price().reduced(slot::Var::from_slot(slot)).unwrap();
    assert!(d(0) > 0.0);
    assert!(d(1) < 0.0);
    assert!(d(2) < -1.0);
    assert_eq!(d(3), 0.0);
    assert!(state.costs().altered());
}

// A deferred spread applied on a stall counts as applied, not as a raise, and both its pass over
// the structurals and the working objective it rebases on are charged; from then on every pivot
// pays a pass over every variable for the objective it watches.
#[test]
fn a_deferred_perturbation_applied_on_a_stall_is_charged_its_passes() {
    let (mut state, scaling) = covering();
    let all = policy::SimplexPolicy::default();
    let tolerances = all.perturbation;
    let mut tally = perturbation::Tally::default();
    let mut perturbation =
        perturbation::Perturbation::new(policy::Perturbation::On, policy::Raise::Objective);
    perturbation.begin();
    perturbation.defer();
    let mut progress = iteration::Progress::new();
    progress.begin(None);
    let mut counters = counter::Counters::default();
    let mut watch = |counters: &mut counter::Counters| {
        progress
            .watch(
                (&mut perturbation, &mut tally),
                &mut state,
                &scaling,
                counters,
                all,
                false,
            )
            .unwrap()
            .0
    };

    for _ in 0..tolerances.deferred_stall_pivots {
        assert_eq!(watch(&mut counters), None);
    }
    let applied = counters;
    assert_eq!(watch(&mut counters), None);

    assert_eq!(applied.search.deferred_perturbations, 1);
    assert_eq!(applied.search.perturbation_raises, 0);
    // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
    assert_eq!(applied.touched.passes.recomputed, 3 + 3 * 4 + 4);
    assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4 + 4);
}

#[test]
fn a_sign_disagreeing_pivot_is_rejected_and_a_loose_one_refactorises() {
    let mismatch = policy::Pivoting::default().mismatch;

    assert_eq!(mismatch.agreement(0.5, -0.5), policy::Agreement::Reject);
    assert_eq!(mismatch.agreement(0.0, 0.0), policy::Agreement::Reject);
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-6)),
        policy::Agreement::Reject
    );
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-8)),
        policy::Agreement::Drifting
    );
    assert_eq!(mismatch.agreement(-0.5, -0.5), policy::Agreement::Agree);
}

// Each row gets two attempts of its own: another row's failures never use them up.
#[test]
fn a_row_whose_ray_keeps_failing_is_retried_then_forbidden() {
    let (state, _) = covering();
    let mut recovery = recovery::Recovery::new(policy::Window::Reset);
    let first = slot::Position::from_slot(0);
    let second = slot::Position::from_slot(1);

    assert_eq!(recovery.uncertified(first), recovery::Uncertified::Retry);
    assert_eq!(recovery.uncertified(first), recovery::Uncertified::Forbid);
    assert!(recovery.forbidden());
    assert_eq!(recovery.uncertified(second), recovery::Uncertified::Retry);

    recovery.begin(state.partition());
    assert!(!recovery.forbidden());
    assert_eq!(recovery.uncertified(first), recovery::Uncertified::Retry);
}

// A pivot back to a basis seen in this solve is reported, and the pair that made it may not
// pivot again, so the deterministic iterations cannot go round the same circle twice.
#[test]
fn a_pivot_back_to_a_recent_basis_is_forbidden() {
    let (state, _) = covering();
    let mut recovery = recovery::Recovery::new(policy::Window::Reset);
    recovery.begin(state.partition());
    let position = slot::Position::from_slot(0);
    let (logical, column) = (slot::Var::from_slot(3), slot::Var::from_slot(0));
    let mut partition = state.partition().clone();

    partition
        .exchange(position, column, partition::Status::Lower)
        .unwrap();
    let away = recovery.pivoted(position, column, &partition);
    partition
        .exchange(position, logical, partition::Status::Lower)
        .unwrap();
    let back = recovery.pivoted(position, logical, &partition);

    assert_eq!(away, recovery::Visit::New);
    assert_eq!(back, recovery::Visit::Repeated);
    assert!(recovery.tabu(pivot::Change::new(position, logical)));
    assert!(!recovery.tabu(pivot::Change::new(position, column)));
}

#[test]
fn the_budget_counts_every_charge_after_what_was_owed() {
    let mut budget = iteration::Budget::new(crate::solve::Pivots::new(3), iteration::Work::PIVOT);

    budget.charge(iteration::Work::PIVOT);
    assert!(!budget.exhausted());
    budget.charge(iteration::Work::PIVOT);
    assert!(budget.exhausted());
}

#[test]
fn progress_reports_a_stall_and_a_due_cutoff() {
    let mut progress = iteration::Progress::new();
    progress.begin(Some(1.0));

    assert!(!progress.stalled(0.5, 2));
    assert!(!progress.stalled(0.5, 2));
    assert!(progress.stalled(0.5, 2));
    progress.rebase(0.5);
    assert!(!progress.stalled(0.5, 2));

    let due: Vec<bool> = (0..policy::CUTOFF_CHECK_INTERVAL)
        .map(|_| progress.cutoff_due(|| Ok(2.0)).unwrap())
        .collect();
    assert_eq!(due.iter().filter(|&&due| due).count(), 1);
    assert_eq!(due.last(), Some(&true));
}

fn started(
    state: &mut state::State,
    scaling: &scale::Scaling,
    perturbation: policy::Perturbation,
) -> (basis::Basis, dual::Dual, counter::Counters) {
    let settings = policy::SimplexPolicy {
        perturbation: policy::PerturbationPolicy {
            mode: perturbation,
            ..policy::PerturbationPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut basis = basis::Basis::new(scaling, settings);
    let mut dual = dual::Dual::new(scaling, settings);
    let mut counters = counter::Counters::default();

    dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    dual.start(&mut basis, state, scaling, &mut counters, None, &mut clk)
        .unwrap();
    (basis, dual, counters)
}

// The slack row's logical is below its lower bound of 2 at x = 0.
fn below_lower() -> pivot::Leaving {
    pivot::Leaving {
        position: slot::Position::from_slot(0),
        var: slot::Var::from_slot(3),
        infeasibility: -2.0,
    }
}

#[test]
fn a_pivot_whose_priced_sign_disagrees_with_the_fresh_column_is_rejected_and_made_tabu() {
    let (mut state, scaling) = covering();
    let (mut basis, mut dual, mut counters) =
        started(&mut state, &scaling, policy::Perturbation::Off);
    let entering = slot::Var::from_slot(0);
    let position = slot::Position::from_slot(0);
    dual.dual_basis(&mut basis)
        .pivoting()
        .btran(position)
        .unwrap();
    dual.dual_basis(&mut basis)
        .pivoting()
        .price(&scaling, &state, position)
        .unwrap();

    // On the slack basis α_rq is −1 from both the pivot row and the FTRAN.
    let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, 1.0);
    let exit = dual
        .iteration(&mut basis)
        .enter(&mut state, &scaling, &mut counters, pivot, None)
        .unwrap();

    assert_eq!(exit, None);
    assert_eq!(counters.search.rejected_pivots, 1);
    assert_eq!(counters.pivots, 0);
    assert_eq!(counters.rebuilds.numerical.pivot_mismatch, 1);
    assert!(
        basis
            .recovery()
            .tabu(pivot::Change::new(position, entering))
    );
    assert_eq!(
        state.partition().status(entering).unwrap(),
        partition::Status::Lower
    );
}

#[test]
fn a_pivot_that_agrees_only_loosely_is_taken_and_refactorised_after() {
    let (mut state, scaling) = covering();
    let (mut basis, mut dual, mut counters) =
        started(&mut state, &scaling, policy::Perturbation::Off);
    let entering = slot::Var::from_slot(0);
    let position = slot::Position::from_slot(0);
    dual.dual_basis(&mut basis)
        .pivoting()
        .btran(position)
        .unwrap();
    dual.dual_basis(&mut basis)
        .pivoting()
        .price(&scaling, &state, position)
        .unwrap();

    let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, -(1.0 + 1e-8));
    dual.iteration(&mut basis)
        .enter(&mut state, &scaling, &mut counters, pivot, None)
        .unwrap();

    assert_eq!(counters.search.rejected_pivots, 0);
    assert_eq!(counters.pivots, 1);
    assert_eq!(counters.rebuilds.numerical.pivot_mismatch, 1);
    assert_eq!(
        state.partition().status(entering).unwrap(),
        partition::Status::Basic(position)
    );
}

// With the lower bound at 1 the first breakpoint alone turns the slope, so x0 is the only
// variable that could enter.
#[test]
fn a_row_whose_only_entering_choice_is_tabu_waits_instead_of_stepping_past_it() {
    let (mut state, scaling) = covering_at_least(1);
    let (mut basis, mut dual, mut counters) =
        started(&mut state, &scaling, policy::Perturbation::Off);
    let entering = slot::Var::from_slot(0);
    let position = slot::Position::from_slot(0);
    basis
        .recovery_mut()
        .forbid(pivot::Change::new(position, entering));
    let leaving = pivot::Leaving {
        infeasibility: -1.0,
        ..below_lower()
    };

    let exit = dual
        .iteration(&mut basis)
        .run(
            &mut state,
            &scaling,
            &mut counters,
            leaving,
            recovery::Attempt::First,
            None,
        )
        .unwrap();

    assert_eq!(exit, None);
    assert!(basis.recovery().blocked());
    assert_eq!(counters.pivots, 0);
    assert_eq!(state.price().reduced(entering).unwrap(), 1.0);

    let exit = dual
        .iterate(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
        )
        .unwrap();

    assert_eq!(exit, iteration::Exit::Optimal);
    assert_eq!(counters.pivots, 1);
}

// Five unit columns, at least three chosen, with tied zero costs: a dual degenerate start, and
// one negative cost the start has to flip before it perturbs.
#[test]
fn the_start_of_a_solve_is_dual_feasible_under_its_perturbed_working_costs() {
    let mut builder = builder::Builder::new();
    let columns: [column::Id; 5] =
        std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            row::Range::AtLeast(3),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([
            (columns.get(2).copied().unwrap(), 1),
            (columns.get(3).copied().unwrap(), -1),
        ]))
        .unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let mut state = state::State::slack(&model, &scaling);

    let _ = started(&mut state, &scaling, policy::Perturbation::On);

    let epsilon = policy::DUAL_FEASIBILITY;
    assert!(state.costs().altered());
    assert_eq!(
        state.partition().status(slot::Var::from_slot(3)).unwrap(),
        partition::Status::Upper
    );
    for (var, status) in state.partition().statuses() {
        let d = state.price().reduced(var).unwrap();
        let working = state.costs().working(var).unwrap();

        match status {
            partition::Status::Basic(_) => {
                assert_eq!(working, state.costs().base(var).unwrap(), "{var:?}");
            }
            partition::Status::Lower => assert!(d >= -epsilon, "{var:?}: {d}"),
            partition::Status::Upper => assert!(d <= epsilon, "{var:?}: {d}"),
        }
        if var.slot() < 5 {
            assert_eq!(d, working, "{var:?}");
        }
    }
}

#[test]
fn perturbation_auto_stays_unperturbed_on_clean_and_warm_lps_across_ladder() {
    use std::sync::Arc;

    use crate::solve;

    for k in [2_usize, 4, 8] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        for idx in 0..k {
            let x = b.column(fixture::bounds(0, 10)).unwrap();
            let y = b.column(fixture::bounds(0, 10)).unwrap();
            // Non-degenerate LP with distinct costs.
            b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(3))
                .unwrap();
            b.row(fixture::terms([(x, 2), (y, 1)]), row::Range::AtLeast(4))
                .unwrap();
            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.extend([(x, 3 + w), (y, 7 + w)]);
        }
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let model = Arc::new(b.build());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));

        let mut auto_eng =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let auto_safe = {
            let solve::Outcome::Optimal(auto_view) = auto_eng.solve(req).unwrap() else {
                panic!("expected auto optimal for k={k}");
            };
            auto_view.safe().unwrap().unwrap().value()
        };
        assert_eq!(auto_eng.counters().search.deferred_perturbations, 0);
        assert!(!auto_eng.state().costs().altered());

        let on_pol = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: policy::Perturbation::On,
                ..policy::PerturbationPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut on_eng = crate::session::Session::new(Arc::clone(&model), on_pol);
        let solve::Outcome::Optimal(on_view) = on_eng.solve(req).unwrap() else {
            panic!("expected on optimal for k={k}");
        };
        assert_eq!(auto_safe, on_view.safe().unwrap().unwrap().value());
    }
}

#[test]
fn perturbation_auto_triggers_on_stalled_degenerate_lp_and_preserves_l_vs_2l_prefix() {
    use std::sync::Arc;

    use crate::solve;

    for k in [2_usize, 4, 8] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        for _ in 0..k {
            // Degenerate staircase block: Row 0 sets d_{x1..x4} = 0, then Rows 1..4 pivot
            // x1..x4 with step = 0 consecutively (`>= 3` zero-step pivots).
            let x0 = b.column(fixture::bounds(0, 20)).unwrap();
            let xs: [column::Id; 4] =
                std::array::from_fn(|_| b.column(fixture::bounds(0, 20)).unwrap());
            let zs: [column::Id; 4] =
                std::array::from_fn(|_| b.column(fixture::bounds(0, 20)).unwrap());
            let mut row0_terms = vec![(x0, 1)];
            row0_terms.extend(xs.iter().map(|&x| (x, 1)));
            b.row(fixture::terms(row0_terms), row::Range::AtLeast(10))
                .unwrap();
            for (&x, &z) in xs.iter().zip(&zs) {
                b.row(fixture::terms([(x, 1), (z, 1)]), row::Range::AtLeast(2))
                    .unwrap();
                obj_terms.push((x, 1));
                obj_terms.push((z, 1));
            }
            obj_terms.push((x0, 1));
        }
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let model = Arc::new(b.build());

        // Verify iteration-0 start is unperturbed under Perturbation::Auto.
        let mut eng_check =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let stop0 = eng_check
            .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                0,
            ))))
            .unwrap();
        assert!(matches!(stop0, solve::Outcome::Unsolved(_)));
        assert!(!eng_check.state().costs().altered());

        // Verify full solve triggers deferred perturbation once and cleans up before acceptance.
        let mut full_eng =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let expected_safe = {
            let solve::Outcome::Optimal(full_view) = full_eng
                .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                    2_000,
                ))))
                .unwrap()
            else {
                panic!("expected optimal for k={k}");
            };
            full_view.safe().unwrap().unwrap().value()
        };
        assert!(
            full_eng.counters().search.deferred_perturbations >= 1,
            "k={k} expected deferred perturbation to trigger"
        );
        assert!(!full_eng.state().costs().altered());

        // Verify L vs 2L Cause::Budget chunked prefix determinism.
        let mut eng_l =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let mut clk_l =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut out_l = eng_l
            .solve_with_clock(
                solve::Request::new(solve::Budget::new(solve::Pivots::new(2))),
                None,
                &mut clk_l,
            )
            .unwrap();
        while matches!(out_l, solve::Outcome::Unsolved(_)) {
            out_l = eng_l
                .solve_with_clock(
                    solve::Request::new(solve::Budget::new(solve::Pivots::new(2))),
                    None,
                    &mut clk_l,
                )
                .unwrap();
        }

        let mut eng_2l =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let mut clk_2l =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut out_2l = eng_2l
            .solve_with_clock(
                solve::Request::new(solve::Budget::new(solve::Pivots::new(4))),
                None,
                &mut clk_2l,
            )
            .unwrap();
        while matches!(out_2l, solve::Outcome::Unsolved(_)) {
            out_2l = eng_2l
                .solve_with_clock(
                    solve::Request::new(solve::Budget::new(solve::Pivots::new(4))),
                    None,
                    &mut clk_2l,
                )
                .unwrap();
        }

        let (solve::Outcome::Optimal(vl), solve::Outcome::Optimal(v2l)) = (out_l, out_2l) else {
            panic!("expected optimal under chunked solves for k={k}");
        };
        assert_eq!(vl.safe().unwrap().unwrap().value(), expected_safe);
        assert_eq!(v2l.safe().unwrap().unwrap().value(), expected_safe);
        assert_eq!(eng_l.counters().pivots, eng_2l.counters().pivots);
        assert_eq!(
            eng_l.counters().search.deferred_perturbations,
            eng_2l.counters().search.deferred_perturbations
        );
    }
}

#[test]
fn amortised_trajectory_is_invariant_to_hypersparsity_across_ladder() {
    use std::sync::Arc;

    use crate::solve;

    for rows in [24_u32, 64] {
        let cols = rows * 3;
        let mut b = builder::Builder::new();
        let vars: Vec<_> = (0..cols)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        for r in 0..rows {
            let mut terms = Vec::new();
            for offset in 0..3_u32 {
                let idx = (r.wrapping_mul(5).wrapping_add(offset)) % cols;
                if let Some(&v) = vars.get(idx as usize) {
                    terms.push((v, i64::from(offset) + 1));
                }
            }
            terms.sort_unstable_by_key(|&(v, _)| v);
            terms.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 += a.1;
                    true
                } else {
                    false
                }
            });
            b.row(fixture::terms(terms), row::Range::AtLeast(5))
                .unwrap();
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from((i % 7) + 1).unwrap()))
            .collect();
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = Arc::new(b.build());

        let run_with = |hypersparsity: policy::Hypersparsity| {
            let pol = policy::SimplexPolicy {
                hypersparsity,
                refactor: policy::RefactorPolicy {
                    trigger: policy::RefactorTrigger::Amortised,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut sess = crate::session::Session::new(Arc::clone(&model), pol);
            let out = sess
                .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                    5_000,
                ))))
                .unwrap();
            let solve::Outcome::Optimal(view) = out else {
                panic!("expected optimal for rows={rows}");
            };
            let val = view.safe().unwrap().unwrap().value();
            (
                val,
                sess.counters().pivots,
                sess.counters().rebuilds.routine.amortised,
            )
        };

        let (val_on, piv_on, amort_on) = run_with(policy::Hypersparsity::On);
        let (val_off, piv_off, amort_off) = run_with(policy::Hypersparsity::Off);
        assert_eq!(val_on, val_off);
        assert_eq!(piv_on, piv_off);
        assert_eq!(amort_on, amort_off);
    }
}
