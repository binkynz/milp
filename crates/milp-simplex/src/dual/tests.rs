//! Unit and integration tests for the dual simplex engine.

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::{self, recovery};
use crate::dual::{self, iteration, perturbation, pivot, pricing, ratio};
use crate::model::{
    column, row, {builder, fixture},
};
use crate::policy;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{counter, scale, slot};

impl dual::Dual {
    // Back to a held dual state, what is owed for it, and the held ending.
    pub(crate) fn resume(&mut self, held: &dual::Dual) {
        self.resume_hold(&held.capture_hold());
    }

    // Whether everything `resume` copies is equal.
    pub(crate) fn resumes_as(&self, other: &dual::Dual) -> bool {
        self.capture_hold() == other.capture_hold()
    }

    pub(crate) fn pricing_mut(&mut self) -> &mut pricing::Pricing {
        &mut self.pricing
    }
}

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
        dual: policy::numerical::DUAL_FEASIBILITY,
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
            ratio::tests::Request {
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
            dual: policy::numerical::DUAL_FEASIBILITY,
        },
        ratio::Relaxation::Textbook,
    );
    let mut ratio = ratio::Ratio::default();

    let relaxed = ratio
        .choose(
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
        ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
            ratio::tests::Request {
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
                ratio::tests::Request {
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
        [
            1.0,
            2.0 + 0.5 * policy::numerical::DUAL_FEASIBILITY,
            3.0,
            0.0,
        ],
    );
    let mut row = pivot_row();
    row.add(slot::Var::from_slot(1), -1.0, scattered::Mode::Sparse)
        .unwrap();
    let mut ratio = ratio::Ratio::default();

    let choice = ratio
        .choose(
            ratio::tests::Request {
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
            ratio::tests::Request {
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

    assert_eq!(
        mismatch.agreement(0.5, -0.5),
        policy::numerical::Agreement::Reject
    );
    assert_eq!(
        mismatch.agreement(0.0, 0.0),
        policy::numerical::Agreement::Reject
    );
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-6)),
        policy::numerical::Agreement::Reject
    );
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-8)),
        policy::numerical::Agreement::Drifting
    );
    assert_eq!(
        mismatch.agreement(-0.5, -0.5),
        policy::numerical::Agreement::Agree
    );
}

// Each row gets two attempts of its own: another row's failures never use them up.
#[test]
fn a_row_whose_ray_keeps_failing_is_retried_then_forbidden() {
    let (state, _) = covering();
    let mut recovery = recovery::Recovery::new(policy::Window::Reset);
    let first = slot::Position::from_slot(0);
    let second = slot::Position::from_slot(1);
    let fails = |recovery: &mut recovery::Recovery, row| {
        recovery.uncertified(row, recovery::FactorAge::Fresh)
    };

    assert_eq!(fails(&mut recovery, first), recovery::Uncertified::Retry);
    assert_eq!(fails(&mut recovery, first), recovery::Uncertified::Forbid);
    assert!(recovery.forbidden());
    assert_eq!(fails(&mut recovery, second), recovery::Uncertified::Retry);

    recovery.begin(state.partition());
    assert!(!recovery.forbidden());
    assert_eq!(fails(&mut recovery, first), recovery::Uncertified::Retry);
}

// The violation may be the updated factor's own error, so the row is priced once more on a fresh
// one before it is forbidden, wherever the updates came from.
#[test]
fn a_row_that_fails_again_on_an_updated_factor_earns_one_refactorisation() {
    let mut recovery = recovery::Recovery::new(policy::Window::Reset);
    let row = slot::Position::from_slot(0);

    for (factor, expected) in [
        (recovery::FactorAge::Fresh, recovery::Uncertified::Retry),
        (
            recovery::FactorAge::Updated,
            recovery::Uncertified::Refactor,
        ),
        (recovery::FactorAge::Updated, recovery::Uncertified::Forbid),
    ] {
        assert_eq!(recovery.uncertified(row, factor), expected);
    }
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
    assert!(recovery.tabu(recovery::Change::new(position, logical)));
    assert!(!recovery.tabu(recovery::Change::new(position, column)));
}

#[test]
fn the_budget_counts_every_charge_after_what_was_owed() {
    let mut budget = crate::basis::work::Budget::new(
        crate::solve::Pivots::new(3),
        crate::basis::work::Work::PIVOT,
    );

    budget.charge(crate::basis::work::Work::PIVOT);
    assert!(!budget.exhausted());
    budget.charge(crate::basis::work::Work::PIVOT);
    assert!(budget.exhausted());
}

#[test]
fn progress_reports_a_stall() {
    let mut progress = iteration::Progress::new();
    progress.begin(None);

    assert!(!progress.stalled(0.5, 2));
    assert!(!progress.stalled(0.5, 2));
    assert!(progress.stalled(0.5, 2));
    progress.rebase(0.5);
    assert!(!progress.stalled(0.5, 2));
}

// The pivot whose gain carries the objective past the cutoff asks for a check, and asks once: when
// the exact bound does not agree, only the regular checks are left.
#[test]
fn a_cutoff_check_is_due_at_the_pivot_that_crosses_and_then_on_schedule() {
    let mut progress = iteration::Progress::new();
    progress.begin(Some(1.0));
    let mut passes = 0;

    let due: Vec<usize> = (1..=25)
        .filter(|&pivot| {
            progress.gained(0.25);
            let objective = 0.25 * f64::from(pivot);
            progress
                .cutoff_due(|| {
                    passes += 1;
                    Ok(objective)
                })
                .unwrap()
        })
        .map(|pivot| usize::try_from(pivot).unwrap())
        .collect();

    assert_eq!(due, [5, 10, 20]);
    assert_eq!(passes, 4);
}

// The gains only say when to look: where the objective itself has not crossed, nothing is due, and
// the count goes on from the objective.
#[test]
fn an_overstated_gain_leaves_the_cutoff_check_to_the_objective() {
    let mut progress = iteration::Progress::new();
    progress.begin(Some(1.0));
    assert!(!progress.cutoff_due(|| Ok(0.0)).unwrap());

    progress.gained(5.0);
    assert!(!progress.cutoff_due(|| Ok(0.5)).unwrap());
    progress.gained(0.25);
    assert!(!progress.cutoff_due(|| panic!("0.75 is below")).unwrap());
    progress.gained(0.5);
    assert!(progress.cutoff_due(|| Ok(1.25)).unwrap());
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
            .tabu(recovery::Change::new(position, entering))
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
        .forbid(recovery::Change::new(position, entering));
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

    let epsilon = policy::numerical::DUAL_FEASIBILITY;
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
                dispatch: policy::DispatchPolicy {
                    hypersparsity,
                    ..policy::DispatchPolicy::default()
                },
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

mod remedies {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::basis::{self, recovery, sharpness, verification};
    use crate::dual;
    use crate::dual::devex_weight as weight;
    use crate::dual::iteration;
    use crate::dual::pricing;
    use crate::dual::tests as core;
    use crate::model::{
        column, row, {builder, fixture},
    };
    use crate::policy;
    use crate::sparse::scattered;
    use crate::state::{self, domain, partition};
    use crate::{bound, counter, scale, slot, solve};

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
            crate::basis::work::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
        assert_eq!(
            dual.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics(&mut basis).devex.devex_recalls, 1);
        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            crate::basis::work::Work::NONE
        );
    }

    // Weights put back exact by a backtrack, or loaded, after a recall stand: the reweigh recalled
    // for the weights they replace is no longer due.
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
            crate::basis::work::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[7.0, 9.0]);

        let weights = dual.pricing_mut();
        weights.recall();
        let _ = weights.load(None);
        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            crate::basis::work::Work::NONE
        );
        assert_eq!(dual.pricing().weights().values(), &[1.0, 1.0]);
    }

    #[test]
    fn renew_skips_unbounded_btran_sweep_above_init_budget_and_keeps_finite_unweighed_weights() {
        let rows = 3_600_usize;
        let mut build = builder::Builder::new();
        let col = build.column(fixture::bounds(0, 1)).unwrap();
        for _ in 0..rows {
            build
                .row(fixture::terms([(col, 1)]), row::Range::AtLeast(0))
                .unwrap();
        }
        let (build, _) = build.objective(fixture::terms([(col, 1)])).unwrap();
        let model = build.build();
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

        assert!(
            policy::estimated_dse_init_work(scaling.rows(), basis.inverse.factor_nonzeros(),)
                > policy::DSE_INIT_WORK_BUDGET
        );

        let initial_weights = vec![3.5_f64; rows];
        let weights = dual.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights
            .restore((&initial_weights, weight::Provenance::Reference))
            .unwrap();
        weights.recall();
        assert_eq!(dual.pricing().mode(), pricing::Mode::Dse);

        assert_eq!(
            dual.dual_basis(&mut basis).pivoting().renew().unwrap(),
            crate::basis::work::Work::NONE
        );
        assert_ne!(
            dual.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert!(
            dual.pricing()
                .weights()
                .values()
                .iter()
                .all(|w| w.is_finite())
        );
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
        let mut dummy_col = scattered::Scattered::new(2);
        dummy_col
            .add(slot::Position::from_slot(0), 3.0, scattered::Mode::Sparse)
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
            .add(slot::Position::from_slot(1), 1.0, scattered::Mode::Sparse)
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

        let mut vertex = bound::vertex::Vertex::new();
        assert_eq!(
            vertex.check(&model, &scaling, &state).unwrap(),
            bound::vertex::Fit::Outside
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
            bound::vertex::Fit::Within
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
            crate::basis::work::Work::NONE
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
            crate::basis::work::Work::NONE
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
        let allowance =
            domain::Allowance::Loose(policy::NumericalPolicy::default().feasibility.primal);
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
        held.lifecycle.retry = verification::Retry::default().pivoted(40).round(17);

        let mut resumed = dual::Dual::new(&scaling, settings);
        assert!(!resumed.resumes_as(&held));
        resumed.resume(&held);
        assert!(resumed.resumes_as(&held));
        assert!(resumed.lifecycle.retrying());

        resumed.lifecycle.retry = verification::Retry::default().pivoted(40).round(16);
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
        dual.dual_basis(&mut basis)
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();

        let allowance =
            domain::Allowance::Loose(policy::NumericalPolicy::default().feasibility.primal);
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
        assert_eq!(dual.lifecycle.strictness, verification::Strictness::Strict);

        // Going on past an accepted optimum gives a used-up retreat back.
        dual.lifecycle.strictness = verification::Strictness::Retreated;
        dual.lifecycle.vertex_confirmation = solve::solution::VertexConfirmation::SteeredSurrogate;
        let started = dual
            .sharpen(
                &mut basis,
                (&mut state, &scaling, &mut counters),
                sharpness::Doubt::Primal(1e-9),
                None,
            )
            .unwrap();
        assert_eq!(started, dual::StartOutcome::Started);
        assert_eq!(dual.lifecycle.strictness, verification::Strictness::Strict);
        assert_eq!(
            dual.lifecycle.vertex_confirmation,
            solve::solution::VertexConfirmation::Confirmed
        );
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
        let allowance = domain::Allowance::Loose(policy::Feasibility::default().primal);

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

    #[test]
    fn start_audits_carried_iterate_under_guarded_trust() {
        let (mut state, scaling) = core::covering();
        let (mut basis, mut dual, mut counters) =
            core::started(&mut state, &scaling, policy::Perturbation::Off);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let exit = dual
            .iterate(
                &mut basis,
                &mut state,
                &scaling,
                &mut counters,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(exit, iteration::Exit::Optimal);

        // Next solve starts with guarded trust and carries the verified iterate.
        dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
        assert_eq!(
            basis.trust().check(),
            crate::basis::maintenance::Check::Guarded
        );
        assert_eq!(
            basis.trust().accept(),
            crate::basis::maintenance::Accept::Carry
        );

        let clean = dual
            .start(
                &mut basis,
                &mut state,
                &scaling,
                &mut counters,
                None,
                &mut clk,
            )
            .unwrap();
        assert_eq!(clean, dual::StartOutcome::Started);

        // Drift a nonbasic reduced cost in its dual-feasible direction so `ensure_feasible`
        // keeps it and the debug `Accept::Carry` audit guard in `dual.rs` catches the mismatch.
        let drifted_var = (0..4)
            .map(slot::Var::from_slot)
            .find(|&v| state.partition().status(v).ok() == Some(partition::Status::Lower))
            .expect("at least one nonbasic variable at lower bound");
        let fresh_d = state.price().reduced(drifted_var).unwrap();
        state.set_reduced(drifted_var, fresh_d + 1.0).unwrap();
        let res = dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clk,
        );
        #[cfg(debug_assertions)]
        assert_eq!(
            res,
            Err(crate::session::InvariantError {
                at: &"audit::duals"
            })
        );
        #[cfg(not(debug_assertions))]
        assert_eq!(res, Ok(dual::StartOutcome::Started));
    }
}
