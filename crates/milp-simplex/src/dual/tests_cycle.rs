use crate::dual::{self, basis, iteration, pivot, ratio, recovery};
use crate::engine::{settings, tolerance};
use crate::index::Key as _;
use crate::model::{builder, fixture};
use crate::state::{self, partition};
use crate::{counter, scale, slot, solve};

// One row x1 + … + x11 in [0, 11] over unit boxes at zero cost, on the slack basis: every basis
// that holds one of the twelve variables at the row's position is optimal at x = 0, so a pivot
// between them moves nothing and a ring of them is a degenerate cycle of twelve bases.
fn ring() -> (state::State, scale::Scaling) {
    let mut builder = builder::Builder::new();
    let columns: Vec<_> = (0..11)
        .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
        .collect();
    builder
        .row(
            fixture::terms(columns.iter().map(|&column| (column, 1))),
            fixture::between(0, 11),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([])).unwrap();
    let model = builder.build();
    let scaling = scale::Scaling::new(&model);
    let state = state::State::slack(&model, &scaling);
    (state, scaling)
}

const RING: usize = 12;

// The variable at the row's position after `step` pivots around the ring: the logical, then
// x1 to x11, then the logical again.
fn member(step: usize) -> slot::Var {
    match u32::try_from(step % RING).unwrap() {
        0 => slot::Var::from_slot(11),
        column => slot::Var::from_slot(column - 1),
    }
}

fn recovery_around_the_ring(rule: settings::Window) -> (bool, bool) {
    let (state, _) = ring();
    let position = slot::Position::from_slot(0);
    let mut recovery = recovery::Recovery::new(rule);
    let mut partition = state.partition().clone();
    recovery.begin(&partition);
    let mut repeated = false;

    for step in 1..=RING {
        let entering = member(step);
        partition
            .exchange(position, entering, partition::Status::Lower)
            .unwrap();
        repeated |= recovery.pivoted(position, entering, &partition) == recovery::Visit::Repeated;
        if step % 10 == 0 {
            assert_eq!(recovery.rebuilt(basis::Verified::Carried, &partition), None);
        }
    }
    (
        repeated,
        recovery.tabu(pivot::Change::new(position, member(0))),
    )
}

// A cycle of twelve bases with a refactorisation of the same basis every ten pivots: the kept
// window sees the return and forbids the pair that made it; a window reset at every
// refactorisation never holds the whole cycle.
#[test]
fn the_kept_window_sees_a_cycle_across_refactorisations() {
    assert_eq!(
        recovery_around_the_ring(settings::Window::Kept),
        (true, true)
    );
    assert_eq!(
        recovery_around_the_ring(settings::Window::Reset),
        (false, false)
    );
}

// A repair or a backtrack changed the basis, so the window starts afresh under either rule.
#[test]
fn a_rebuild_that_changed_the_basis_starts_the_window_afresh() {
    let (state, _) = ring();
    let position = slot::Position::from_slot(0);
    for moved in [
        basis::Moved::Repaired,
        basis::Moved::Backtracked(pivot::Change::new(position, member(1))),
    ] {
        let mut recovery = recovery::Recovery::new(settings::Window::Kept);
        let mut partition = state.partition().clone();
        recovery.begin(&partition);
        partition
            .exchange(position, member(1), partition::Status::Lower)
            .unwrap();
        let _ = recovery.pivoted(position, member(1), &partition);
        assert_eq!(
            recovery.rebuilt(basis::Verified::Trusted(moved), &partition),
            None
        );
        partition
            .exchange(position, member(0), partition::Status::Lower)
            .unwrap();
        assert_eq!(
            recovery.pivoted(position, member(0), &partition),
            recovery::Visit::New
        );
    }
    assert_eq!(
        basis::Moved::Refactored.then(basis::Moved::Repaired),
        basis::Moved::Repaired
    );
    assert_eq!(
        basis::Moved::Repaired.then(basis::Moved::Backtracked(pivot::Change::new(
            position,
            member(1)
        ))),
        basis::Moved::Backtracked(pivot::Change::new(position, member(1)))
    );
}

// What the ring's pivots left: the cycles the guard counted, the refactorisations before the
// first one, whether the pivot that made it became a tabu pair, whether a pair was entered after
// it became tabu, and the pivots taken.
#[derive(Debug, PartialEq)]
struct Caught {
    cycles: u64,
    refactorisations_before: Option<u64>,
    tabu: bool,
    reentered_tabu: bool,
    pivots: u64,
    amortised: u64,
}

// Who picks the entering variable: the script, around the ring, or the ratio test on the priced
// row, with the tabu pairs excluded.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entering {
    Ring,
    Chosen,
}

// The ring driven through the real pivots, each one taken through `Iteration::enter` with its
// own BTRAN, PRICE and FTRAN, the factor rebuilt every `limit` updates by the update limit, for a
// fixed two laps whatever the guard does, or until the ratio test finds nothing to enter. The
// ring's leaving rows are feasible at x = 0, so CHUZR would never choose them: the script names
// each leaving row itself, and so shows that the guard catches the cycle and forbids the pair
// that closed it. The solve then goes on from the basis the ring left, with its window and tabu
// pairs, and ends optimal; since every basis on the ring is optimal, that shows the guard leaves
// the solve able to end, not that it broke a cycle CHUZR chose.
fn scripted(rules: settings::DualRules, entering: Entering, limit: u32) -> Caught {
    let (mut state, scaling) = ring();
    let settings = settings::Settings {
        perturbation: settings::Perturbation::Off,
        dual: rules,
        ..settings::Settings::default()
    };
    let mut dual = dual::Dual::new(&scaling, settings);
    dual.basis.inverse_mut().force_update_limit(limit);
    if rules.refactor == settings::Trigger::Amortised {
        dual.basis.inverse_mut().force_amortised();
    }
    let mut counters = counter::Counters::default();
    dual.begin(solve::Pivots::new(1_000), None);
    dual.start(&mut state, &scaling, &mut counters, None)
        .unwrap();
    let position = slot::Position::from_slot(0);
    let mut caught = Caught {
        cycles: 0,
        refactorisations_before: None,
        tabu: false,
        reentered_tabu: false,
        pivots: 0,
        amortised: 0,
    };

    for step in 1..=2 * RING {
        let var = state.partition().basic_at(position).unwrap();
        dual.basis.pivoting().btran(position).unwrap();
        dual.basis
            .pivoting()
            .price(&scaling, &state, position)
            .unwrap();
        let leaving = pivot::Leaving {
            position,
            var,
            infeasibility: -f64::MIN_POSITIVE,
        };
        let entering = match entering {
            Entering::Ring => member(step),
            Entering::Chosen => {
                let limits = ratio::Limits::of(
                    recovery::Attempt::First,
                    dual.basis.inverse().pivot_tolerance(),
                    &dual.basis.tolerances().feasibility,
                    ratio::Relaxation::Harris,
                );
                let recovery = &dual.step.recovery;
                let choice = dual
                    .step
                    .ratio
                    .choose(
                        ratio::Request {
                            row: dual.basis.workspace().row(),
                            direction: leaving.direction(),
                            slope: leaving.infeasibility.abs(),
                            limits,
                        },
                        &state,
                        &scaling,
                        |var| recovery.tabu(pivot::Change::new(position, var)),
                    )
                    .unwrap();
                let ratio::Choice::Enter { var, .. } = choice else {
                    break;
                };
                var
            }
        };
        caught.reentered_tabu |= dual
            .step
            .recovery
            .tabu(pivot::Change::new(position, entering));
        let priced = dual.basis.workspace().row().value(entering).unwrap();
        let pivot = pivot::Pivot::new(leaving, entering, 0.0, priced);
        let refactorisations =
            counters.rebuilds.routine.update_limit + counters.rebuilds.routine.amortised;
        let exit = dual
            .iteration()
            .enter(&mut state, &scaling, &mut counters, pivot, None)
            .unwrap();
        assert_eq!(exit, None);
        if counters.search.cycles > 0 && caught.refactorisations_before.is_none() {
            caught.refactorisations_before = Some(refactorisations);
            caught.tabu = dual
                .step
                .recovery
                .tabu(pivot::Change::new(position, entering));
        }
    }
    caught.cycles = counters.search.cycles;
    caught.pivots = counters.pivots;
    caught.amortised = counters.rebuilds.routine.amortised;
    assert_eq!(
        dual.iterate(&mut state, &scaling, &mut counters, None)
            .unwrap(),
        iteration::Exit::Optimal
    );
    if entering == Entering::Ring {
        assert!(counters.rebuilds.routine.update_limit + counters.rebuilds.routine.amortised >= 2);
    }
    caught
}

fn rules(cycle: settings::Window) -> settings::DualRules {
    settings::DualRules {
        cycle,
        ..settings::DualRules::default()
    }
}

// The cycle is longer than the refactorisation interval. Kept across the refactorisations, the
// window holds the basis the ring returns to, so the return is counted and the pivot that made
// it becomes a tabu pair, with a refactorisation between the two visits; reset at each one, the
// window never holds the whole cycle and nothing is caught.
#[test]
fn the_kept_window_catches_a_degenerate_cycle_across_refactorisations() {
    let kept = scripted(rules(settings::Window::Kept), Entering::Ring, 10);
    assert!(kept.cycles > 0);
    assert!(kept.refactorisations_before.unwrap() >= 1);
    assert!(kept.tabu);

    let reset = scripted(rules(settings::Window::Reset), Entering::Ring, 10);
    assert_eq!(
        (reset.cycles, reset.refactorisations_before, reset.tabu),
        (0, None, false)
    );
}

// The same guard with the ratio test choosing each entering variable on the ring. The ratio
// test closes a cycle within a few pivots, so the factor is rebuilt after every update to put a
// refactorisation inside it. Kept, the window counts the return, the pair that made it becomes
// tabu and is never entered again, and the ring runs out of pivots long before its two laps;
// reset at each refactorisation, nothing is caught and the pivots go round to the end, as a solve
// would to its budget.
#[test]
fn the_kept_window_catches_the_cycle_the_ratio_test_pivots_around() {
    let kept = scripted(rules(settings::Window::Kept), Entering::Chosen, 1);
    assert!(kept.cycles > 0);
    assert!(kept.refactorisations_before.unwrap() >= 1);
    assert!(kept.tabu && !kept.reentered_tabu);
    assert!(kept.pivots < 2 * RING as u64);

    let reset = scripted(rules(settings::Window::Reset), Entering::Chosen, 1);
    assert_eq!(
        (reset.cycles, reset.tabu, reset.pivots),
        (0, false, 2 * RING as u64)
    );
}

// The amortised trigger may rebuild the factor as often as the update floor allows, inside a
// cycle of twelve bases. Forced to fire at the floor, it rebuilds the factor on its own reason
// every ten updates; with the update limit forced to the floor as well, the limit fires first.
// Either way the kept window holds the whole ring, the return is counted and becomes a tabu
// pair, and the solve ends optimal, the same way with every CHUZR read off the heap of its rows.
#[test]
fn the_kept_window_catches_a_degenerate_cycle_across_amortised_refactorisations() {
    let amortised = settings::DualRules {
        refactor: settings::Trigger::Amortised,
        ..rules(settings::Window::Kept)
    };
    for limit in [
        10 * tolerance::UPDATE_LIMIT_MIN,
        tolerance::UPDATE_LIMIT_MIN,
    ] {
        let kept = scripted(amortised, Entering::Ring, limit);
        let ranked = settings::DualRules {
            chuzr: settings::Chuzr::Ranked,
            ..amortised
        };
        assert_eq!(scripted(ranked, Entering::Ring, limit), kept, "{limit}");
        assert!(kept.cycles > 0, "{limit}");
        assert!(kept.refactorisations_before.unwrap() >= 1, "{limit}");
        assert!(kept.tabu, "{limit}");
        assert_eq!(
            kept.amortised > 0,
            limit > tolerance::UPDATE_LIMIT_MIN,
            "{limit}"
        );
    }
}
