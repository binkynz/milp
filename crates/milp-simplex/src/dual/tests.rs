use crate::dual::{self, iteration, perturbation, pivot, ratio, recovery};
use crate::engine::settings;
use crate::index::Key as _;
use crate::model::builder::{self, fixture};
use crate::sparse::scattered;
use crate::state::partition;
use crate::{column, counter, index, row, scale, state, tolerance};

mod cycle {
    use crate::dual::{self, basis, iteration, pivot, ratio, recovery};
    use crate::engine::settings;
    use crate::index::Key as _;
    use crate::model::builder::{self, fixture};
    use crate::state::partition;
    use crate::{counter, index, scale, solve, state, tolerance};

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
    fn member(step: usize) -> index::Var {
        match u32::try_from(step % RING).unwrap() {
            0 => index::Var::from_slot(11),
            column => index::Var::from_slot(column - 1),
        }
    }

    fn recovery_around_the_ring(rule: settings::Window) -> (bool, bool) {
        let (state, _) = ring();
        let position = index::Position::from_slot(0);
        let mut recovery = recovery::Recovery::new(rule);
        let mut partition = state.partition().clone();
        recovery.begin(&partition);
        let mut repeated = false;

        for step in 1..=RING {
            let entering = member(step);
            partition
                .exchange(position, entering, partition::Status::Lower)
                .unwrap();
            repeated |=
                recovery.pivoted(position, entering, &partition) == recovery::Visit::Repeated;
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
        let position = index::Position::from_slot(0);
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
        let position = index::Position::from_slot(0);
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
            let refactorisations = counters.rebuilds.update_limit + counters.rebuilds.amortised;
            let exit = dual
                .iteration()
                .enter(&mut state, &scaling, &mut counters, pivot, None)
                .unwrap();
            assert_eq!(exit, None);
            if counters.cycles > 0 && caught.refactorisations_before.is_none() {
                caught.refactorisations_before = Some(refactorisations);
                caught.tabu = dual
                    .step
                    .recovery
                    .tabu(pivot::Change::new(position, entering));
            }
        }
        caught.cycles = counters.cycles;
        caught.pivots = counters.pivots;
        caught.amortised = counters.rebuilds.amortised;
        assert_eq!(
            dual.iterate(&mut state, &scaling, &mut counters, None)
                .unwrap(),
            iteration::Exit::Optimal
        );
        if entering == Entering::Ring {
            assert!(counters.rebuilds.update_limit + counters.rebuilds.amortised >= 2);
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
}
mod perturbing {
    use super::covering;
    use crate::dual::{iteration, perturbation};
    use crate::engine::settings;
    use crate::tolerance;

    fn started() -> perturbation::Perturbation {
        ruled(settings::Raise::default())
    }

    fn ruled(rule: settings::Raise) -> perturbation::Perturbation {
        let mut perturbation = perturbation::Perturbation::new(settings::Perturbation::On, rule);
        perturbation.begin();
        perturbation
    }

    // A solve raises its spread once and never again.
    #[test]
    fn the_default_rule_raises_once() {
        let (mut state, scaling) = covering();
        let spread = tolerance::Tolerances::default().perturbation;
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
        let (mut state, scaling) = covering();
        let tolerances = tolerance::Tolerances::default();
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
                    step,
                )
                .unwrap()
        };

        for _ in 0..limit {
            assert_eq!(watch(&mut counters, 1.0), None);
        }
        for _ in 1..limit {
            assert_eq!(watch(&mut counters, 0.0), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters, 0.0), None);

        assert_eq!(waiting.perturbation_raises, 0);
        assert_eq!(waiting.touched.recomputed, 0);
        assert_eq!(counters.perturbation_raises, 1);
        assert_eq!(counters.touched.recomputed, 3 + 4);
        assert_eq!(watch(&mut counters, 0.0), None);
        assert_eq!(counters.perturbation_raises, 1);
        assert_eq!(counters.touched.recomputed, 3 + 4);
        assert_eq!(
            perturbation.stall(tolerances.perturbation),
            perturbation::Stall::Never
        );
    }

    #[test]
    fn the_objective_rule_raises_once_the_working_objective_stalls() {
        let (mut state, scaling) = covering();
        let tolerances = tolerance::Tolerances::default();
        let limit = tolerances.perturbation.stall_pivots;
        let mut tally = perturbation::Tally::default();
        let mut counters = crate::counter::Counters::default();
        let mut objective = ruled(settings::Raise::Objective);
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
                    1.0,
                )
                .unwrap()
        };

        // First watch establishes the initial best objective; the next `limit - 1` pivots fail to
        // improve it without yet reaching `limit`.
        assert_eq!(watch(&mut counters), None);
        assert_eq!(counters.touched.recomputed, 4);
        for _ in 1..limit {
            assert_eq!(watch(&mut counters), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters), None);

        let per_pivot_reads = (u64::from(limit) + 1) * 4;
        assert_eq!(waiting.perturbation_raises, 0);
        assert_eq!(waiting.touched.recomputed, u64::from(limit) * 4);
        assert_eq!(counters.perturbation_raises, 1);
        assert_eq!(counters.touched.recomputed, per_pivot_reads + 3 + 4);

        // Once raised, further pivots neither raise again nor read the working objective.
        assert_eq!(watch(&mut counters), None);
        assert_eq!(counters.perturbation_raises, 1);
        assert_eq!(counters.touched.recomputed, per_pivot_reads + 3 + 4);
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
        let (mut state, scaling) = covering();
        super::reduced(&mut state, [1.0, 2.0, -1.0, 0.0]);
        let tolerances = tolerance::Tolerances::default();
        let mut tally = perturbation::Tally::default();
        let mut counters = crate::counter::Counters::default();
        let mut perturbation = started();
        perturbation.defer();
        let mut progress = iteration::Progress::new();
        progress.begin(None);

        let mut watched = Ok(None);
        for _ in 0..tolerances.perturbation.deferred_stall_pivots {
            watched = progress.watch(
                (&mut perturbation, &mut tally),
                &mut state,
                &scaling,
                &mut counters,
                tolerances,
                0.0,
            );
        }

        assert_eq!(watched.unwrap_err().at, "price::ensure_feasible");
    }
}
mod remedies {
    use crate::dual::{self, iteration};
    use crate::dual::{pricing, pricing_weight as weight};
    use crate::engine::settings;
    use crate::index::Key as _;
    use crate::model::builder::{self, fixture};
    use crate::state::partition;
    use crate::{bound, column, counter, index, outcome, row, scale, solve, state};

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
        let settings = settings::Settings {
            dual: settings::DualRules {
                devex: settings::Devex::Account,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();

        let weights = dual.basis.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Reference))
            .unwrap();
        weights.recall();
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[1.0, 1.0]);
        assert_eq!(
            dual.basis.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics().devex_recalls, 1);
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
    }

    // Weights put back exact by a backtrack, or loaded, after a recall stand: the reweigh recalled for the weights
    // they replace is no longer due.
    #[test]
    fn exact_weights_put_back_after_a_recall_are_not_weighed_again() {
        let (mut state, scaling) = two_rows();
        let settings = settings::Settings {
            dual: settings::DualRules {
                devex: settings::Devex::Account,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();

        let weights = dual.basis.pricing_mut();
        weights.switch(pricing::Mode::Devex);
        weights.recall();
        weights
            .restore((&[7.0, 9.0], weight::Provenance::Exact))
            .unwrap();
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[7.0, 9.0]);

        let weights = dual.basis.pricing_mut();
        weights.recall();
        let _ = weights.load(None);
        assert_eq!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(dual.basis.pricing().weights().values(), &[1.0, 1.0]);
    }

    // Nonbasics stranded on a single steering stand-in side with dual-feasible opposite reduced cost
    // retreat to their finite bound once when strict tolerances still fail exact vertex confirmation,
    // but caller-tightened bounds are not treated as steering sides and a second failure still stops.
    #[test]
    fn unconfirmed_retreats_steering_nonbasics_once_when_strict_check_fails() {
        let mut builder = builder::Builder::new();
        let steer = column::Steering {
            lower: false,
            upper: true,
        };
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
        let mut dual = dual::Dual::new(&scaling, settings::Settings::default());
        let mut counters = counter::Counters::default();

        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();

        // Place x0 at its steering upper bound with zero reduced cost (opposing basic x1).
        let v0 = index::Var::from_slot(0);
        let v1 = index::Var::from_slot(1);
        let v2 = index::Var::from_slot(2);
        let mut dummy_col = crate::sparse::scattered::Scattered::new(2);
        dummy_col
            .add(
                index::Position::from_slot(0),
                3.0,
                crate::sparse::scattered::Mode::Sparse,
            )
            .unwrap();
        state
            .placement()
            .pivot(
                index::Position::from_slot(0),
                v2,
                &dummy_col,
                partition::Status::Lower,
            )
            .unwrap();
        dummy_col.clear();
        dummy_col
            .add(
                index::Position::from_slot(1),
                1.0,
                crate::sparse::scattered::Mode::Sparse,
            )
            .unwrap();
        state
            .placement()
            .pivot(
                index::Position::from_slot(1),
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
        dual.basis
            .refactor(&mut state, &scaling, &mut counters, None, None)
            .unwrap();
        state.lose_moved();
        dual.basis.primal(&mut state, &scaling).unwrap();

        let mut vertex = bound::vertex::Vertex::new();
        assert_eq!(
            vertex.check(&model, &scaling, &state).unwrap(),
            bound::vertex::Fit::Outside
        );

        // First failure switches Loose -> Strict without retreating.
        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            None
        );
        assert_eq!(
            state.partition().status(v0).unwrap(),
            partition::Status::Upper
        );

        // Second failure retreats v0 off its steering upper bound to Lower and recomputes x_B.
        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            None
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
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            Some(outcome::Cause::Numerical(outcome::Trouble::Vertex))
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
        let mut dual2 = dual::Dual::new(&scaling, settings::Settings::default());
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(&mut narrowed, &scaling, &mut counters, None)
            .unwrap();
        assert_eq!(
            dual2
                .unconfirmed(&model, &mut narrowed, &scaling, &mut counters, None)
                .unwrap(),
            None
        );
        assert_eq!(
            dual2
                .unconfirmed(&model, &mut narrowed, &scaling, &mut counters, None)
                .unwrap(),
            Some(outcome::Cause::Numerical(outcome::Trouble::Vertex))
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
        let settings = settings::Settings {
            dual: settings::DualRules {
                devex: settings::Devex::Account,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();

        dual.basis.pricing_mut().switch(pricing::Mode::Devex);
        dual.basis
            .pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Devex);

        assert_eq!(
            dual.unconfirmed(&model, &mut state, &scaling, &mut counters, None)
                .unwrap(),
            None
        );
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);
        assert_ne!(
            dual.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual.basis.pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        assert_eq!(dual.take_diagnostics().devex_recalls, 1);

        // Further refactor boundaries stay barred from switching back to Devex.
        for _ in 0..8 {
            for _ in 0..50 {
                dual.basis.pricing_mut().record_entering(100);
                dual.basis
                    .pricing_mut()
                    .record_update_columns(2_000, 60, 0, 0);
                dual.basis.pricing_mut().record_price(100, 10, 0);
                dual.basis.pricing_mut().pivoted(20, 1.0e6);
            }
            dual.basis.pricing_mut().refactor_boundary();
        }
        assert_eq!(dual.basis.pricing().mode(), pricing::Mode::Dse);

        // If the work account already switched back Devex -> DSE (leaving Reference provenance in DSE
        // mode), entering strict recovery schedules exact reweighing without double-counting
        // dse_switches.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(&mut state2, &scaling, &mut counters, None)
            .unwrap();
        dual2.basis.pricing_mut().switch(pricing::Mode::Devex);
        dual2
            .basis
            .pricing_mut()
            .restore((&[5.0, 7.0], weight::Provenance::Reference))
            .unwrap();
        dual2.basis.pricing_mut().switch(pricing::Mode::Dse);
        assert_eq!(dual2.basis.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.basis.pricing().weights().provenance(),
            weight::Provenance::Reference
        );
        let _ = dual2.take_diagnostics();

        assert_eq!(
            dual2
                .unconfirmed(&model, &mut state2, &scaling, &mut counters, None)
                .unwrap(),
            None
        );
        assert_eq!(dual2.basis.pricing().mode(), pricing::Mode::Dse);
        assert_eq!(
            dual2.basis.pricing().weights().pending(),
            weight::Pending::Reweigh
        );
        let recovery_diag = dual2.take_diagnostics();
        assert_eq!(recovery_diag.dse_switches, 0);
        assert_eq!(recovery_diag.devex_recalls, 0);
        assert_ne!(
            dual2.basis.pivoting().renew().unwrap(),
            iteration::Work::NONE
        );
        assert_eq!(
            dual2.basis.pricing().weights().provenance(),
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
        let settings = settings::Settings {
            dual: settings::DualRules {
                devex: settings::Devex::Off,
                chuzr: settings::Chuzr::Ranked,
                ..settings::DualRules::default()
            },
            ..settings::Settings::default()
        };
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = counter::Counters::default();
        dual.begin(solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();

        // Row 0 has tiny drifted weight 0.001 (score 1/0.001 = 1000) while row 3 has exact weight 1.0
        // (score 16/1 = 16). Exact ||rho_0||^2 = 1.0 > 4 * 0.001, so refresh demotes row 0 and
        // repicks row 3.
        dual.basis
            .pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let allowance = crate::state::domain::Allowance::Loose(
            crate::tolerance::Tolerances::default().feasibility.primal,
        );
        let initial = dual
            .basis
            .leaving(&state, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial.position, index::Position::from_slot(0));

        let _ = dual
            .iteration()
            .run(
                &mut state,
                &scaling,
                &mut counters,
                initial,
                crate::dual::recovery::Attempt::First,
                None,
            )
            .unwrap();
        // Row 0 was refreshed to exact weight 1.0 and stayed unpivoted (still logical); row 3 pivoted.
        assert_eq!(
            dual.basis
                .pricing()
                .weights()
                .get(index::Position::from_slot(0))
                .unwrap(),
            1.0
        );
        assert_eq!(
            state
                .partition()
                .basic_at(index::Position::from_slot(0))
                .unwrap(),
            index::Var::from_slot(4)
        );
        assert_eq!(
            state
                .partition()
                .basic_at(index::Position::from_slot(3))
                .unwrap(),
            index::Var::from_slot(3)
        );

        // When 3 remaining rows are all severely underestimated, repicks stop at DSE_MAX_REPICKS = 2.
        let mut state2 = state::State::slack(&model, &scaling);
        let mut dual2 = dual::Dual::new(&scaling, settings);
        dual2.begin(solve::Pivots::new(1_000), None);
        dual2
            .start(&mut state2, &scaling, &mut counters, None)
            .unwrap();
        // Scores: row 0 (1/0.0001 = 10000), row 1 (4/0.001 = 4000), row 2 (9/0.01 = 900), row 3 (16/1 = 16).
        // Initial: row 0 -> repick 1: row 1 -> repick 2: row 2 (stops at cap = 2, pivots row 2!).
        dual2
            .basis
            .pricing_mut()
            .restore((&[0.0001, 0.001, 0.01, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial2 = dual2
            .basis
            .leaving(&state2, allowance, |_| false)
            .unwrap()
            .unwrap();
        assert_eq!(initial2.position, index::Position::from_slot(0));
        let _ = dual2
            .iteration()
            .run(
                &mut state2,
                &scaling,
                &mut counters,
                initial2,
                crate::dual::recovery::Attempt::First,
                None,
            )
            .unwrap();
        assert_eq!(
            state2
                .partition()
                .basic_at(index::Position::from_slot(2))
                .unwrap(),
            index::Var::from_slot(2)
        );
        // Row 3 was not reached due to DSE_MAX_REPICKS = 2 cap.
        assert_eq!(
            state2
                .partition()
                .basic_at(index::Position::from_slot(3))
                .unwrap(),
            index::Var::from_slot(7)
        );

        // Certificate retries (Attempt::Retry) never repick away from the retried row.
        let mut state3 = state::State::slack(&model, &scaling);
        let mut dual3 = dual::Dual::new(&scaling, settings);
        dual3.begin(solve::Pivots::new(1_000), None);
        dual3
            .start(&mut state3, &scaling, &mut counters, None)
            .unwrap();
        dual3
            .basis
            .pricing_mut()
            .restore((&[0.001, 1.0, 1.0, 1.0], weight::Provenance::Exact))
            .unwrap();
        let initial3 = dual3
            .basis
            .leaving(&state3, allowance, |_| false)
            .unwrap()
            .unwrap();
        let _ = dual3
            .iteration()
            .run(
                &mut state3,
                &scaling,
                &mut counters,
                initial3,
                crate::dual::recovery::Attempt::Retry,
                None,
            )
            .unwrap();
        assert_eq!(
            state3
                .partition()
                .basic_at(index::Position::from_slot(0))
                .unwrap(),
            index::Var::from_slot(0)
        );
    }
}
mod retried {
    use crate::dual::{self, retry};
    use crate::engine::settings;
    use crate::state;

    // A resume copies the retry state with the rest of what a hold keeps, and an engine resumes as
    // the held one only with the same retry state.
    #[test]
    fn a_resume_carries_the_retry_state() {
        let (_, scaling) = super::covering();
        let settings = settings::Settings::default();
        let mut held = dual::Dual::new(&scaling, settings);
        held.session.retry = retry::Retry::default().pivoted(40).round(17);

        let mut resumed = dual::Dual::new(&scaling, settings);
        assert!(!resumed.resumes_as(&held));
        resumed.resume(&held);
        assert!(resumed.resumes_as(&held));
        assert!(resumed.retrying());

        resumed.session.retry = retry::Retry::default().pivoted(40).round(16);
        assert!(!resumed.resumes_as(&held));
    }

    // A retry's round leaves the stall watch's best objective scaled with the costs: the first pivot
    // at the lower exponent that gains on the rescaled best has not stalled, and the next, which
    // gains nothing, has. Leaving scales y and d back by the same power of two.
    #[test]
    fn a_round_rescales_the_best_objective_with_the_costs() {
        let (mut state, scaling) = super::covering();
        let settings = settings::Settings::default();
        let mut dual = dual::Dual::new(&scaling, settings);
        let mut counters = crate::counter::Counters::default();
        dual.begin(crate::solve::Pivots::new(1_000), None);
        dual.start(&mut state, &scaling, &mut counters, None)
            .unwrap();
        dual.step.progress.rebase(-3.0);

        let exponent = state.costs().exponent();
        dual.retry(
            &mut state,
            &scaling,
            &mut counters,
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
        dual.leave(&mut state, &mut counters, None);
        assert_eq!(state.costs().exponent(), state.costs().activated());
        for (now, was) in state.price().y().values().iter().zip(before.y().values()) {
            assert_eq!(*now, *was * 0.25);
        }
    }
}

// One row x1 + x2 + x3 in [2, 3] over unit boxes, with costs 1, 2, 3, on the slack basis.
fn covering() -> (state::State, scale::Scaling) {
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

fn reduced(state: &mut state::State, values: [f64; 4]) {
    for (slot, value) in (0..).zip(values) {
        state
            .set_reduced(index::Var::from_slot(slot), value)
            .unwrap();
    }
}

// ρ_r = B⁻ᵀe_r = −e_r on the slack basis, so the pivot row is −1 on every structural.
fn pivot_row() -> scattered::Scattered<index::Var> {
    let mut row = scattered::Scattered::new(4);
    for slot in 0..3 {
        row.add(index::Var::from_slot(slot), -1.0, scattered::Mode::Sparse)
            .unwrap();
    }
    row
}

fn limits_of(attempt: recovery::Attempt, pivot: f64) -> ratio::Limits {
    let feasibility = tolerance::Feasibility {
        primal: tolerance::PRIMAL_FEASIBILITY,
        dual: tolerance::DUAL_FEASIBILITY,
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
            var: index::Var::from_slot(1),
            alpha: -1.0,
            step: 2.0
        }
    );
    assert_eq!(ratio.flips(), &[index::Var::from_slot(0)]);
    assert_eq!(ratio.group(), &[index::Var::from_slot(1)]);
}

// x1's breakpoint lies 1e-8 past x0's, inside the dual tolerance: with the relaxation the larger
// |α| of x1 enters, without it x0 does, at its own breakpoint.
#[test]
fn without_the_relaxation_the_ratio_test_takes_the_first_breakpoint_as_it_is() {
    let (mut state, scaling) = covering();
    reduced(&mut state, [1.0, 2.0 * (1.0 + 1e-8), 3.0, 0.0]);
    let mut row = scattered::Scattered::new(4);
    for (slot, alpha) in (0..).zip([-1.0, -2.0, -1.0]) {
        row.add(index::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
            .unwrap();
    }
    let textbook = ratio::Limits::of(
        recovery::Attempt::First,
        1e-9,
        &tolerance::Feasibility {
            primal: tolerance::PRIMAL_FEASIBILITY,
            dual: tolerance::DUAL_FEASIBILITY,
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
            var: index::Var::from_slot(1),
            alpha: -2.0,
            step: 1.0 + 1e-8
        }
    );
    assert_eq!(
        exact,
        ratio::Choice::Enter {
            var: index::Var::from_slot(0),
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
        row.add(index::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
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
            var: index::Var::from_slot(2),
            alpha: -2.0,
            step: 1.5
        }
    );
    assert_eq!(ratio.flips(), &[index::Var::from_slot(0)]);
    assert_eq!(ratio.group(), &[index::Var::from_slot(2)]);
}

// x2 at its upper bound has the wrong sign for this row. Excluding x0 keeps it from entering
// but not from flipping: stepping past its breakpoint unflipped would leave it dual infeasible.
#[test]
fn an_excluded_candidate_still_flips_but_never_enters() {
    let (mut state, scaling) = covering();
    state
        .placement()
        .rest(index::Var::from_slot(2), partition::Status::Upper)
        .unwrap();
    let excluded = |var| var == index::Var::from_slot(0);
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
            var: index::Var::from_slot(1),
            alpha: -1.0,
            step: 2.0
        }
    );
    assert_eq!(ratio.flips(), &[index::Var::from_slot(0)]);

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
            var: index::Var::from_slot(0),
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
        row.add(index::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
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
        matches!(absorbed, ratio::Choice::Enter { var, .. } if var != index::Var::from_slot(2)),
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
        row.add(index::Var::from_slot(slot), -0.1, scattered::Mode::Sparse)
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
        [1.0, 2.0 + 0.5 * tolerance::DUAL_FEASIBILITY, 3.0, 0.0],
    );
    let mut row = pivot_row();
    row.add(index::Var::from_slot(1), -1.0, scattered::Mode::Sparse)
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
    assert_eq!((var, alpha), (index::Var::from_slot(1), -2.0));
    assert_eq!(
        ratio.group(),
        &[index::Var::from_slot(0), index::Var::from_slot(1)]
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
            .add(index::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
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
            |var| var == index::Var::from_slot(2),
        )
        .unwrap();

    assert_eq!(
        choice,
        ratio::Choice::Enter {
            var: index::Var::from_slot(0),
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
            .rest(index::Var::from_slot(slot), partition::Status::Upper)
            .unwrap();
    }
    let mut perturbation =
        perturbation::Perturbation::new(settings::Perturbation::On, settings::Raise::Objective);
    perturbation.begin();

    let _ = perturbation
        .apply(
            &mut state,
            &scaling,
            tolerance::Tolerances::default().perturbation,
        )
        .unwrap();

    let d = |slot| state.price().reduced(index::Var::from_slot(slot)).unwrap();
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
    let all = tolerance::Tolerances::default();
    let tolerances = all.perturbation;
    let mut tally = perturbation::Tally::default();
    let mut perturbation =
        perturbation::Perturbation::new(settings::Perturbation::On, settings::Raise::Objective);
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
                0.0,
            )
            .unwrap()
    };

    for _ in 0..tolerances.deferred_stall_pivots {
        assert_eq!(watch(&mut counters), None);
    }
    let applied = counters;
    assert_eq!(watch(&mut counters), None);

    assert_eq!(applied.deferred_perturbations, 1);
    assert_eq!(applied.perturbation_raises, 0);
    assert_eq!(applied.touched.recomputed, 3 + 4);
    assert_eq!(counters.touched.recomputed, 3 + 4 + 4);
}

#[test]
fn a_sign_disagreeing_pivot_is_rejected_and_a_loose_one_refactorises() {
    let mismatch = tolerance::Tolerances::default().pivoting.mismatch;

    assert_eq!(mismatch.agreement(0.5, -0.5), tolerance::Agreement::Reject);
    assert_eq!(mismatch.agreement(0.0, 0.0), tolerance::Agreement::Reject);
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-6)),
        tolerance::Agreement::Reject
    );
    assert_eq!(
        mismatch.agreement(0.5, 0.5 * (1.0 + 1e-8)),
        tolerance::Agreement::Drifting
    );
    assert_eq!(mismatch.agreement(-0.5, -0.5), tolerance::Agreement::Agree);
}

// Each row gets two attempts of its own: another row's failures never use them up.
#[test]
fn a_row_whose_ray_keeps_failing_is_retried_then_forbidden() {
    let (state, _) = covering();
    let mut recovery = recovery::Recovery::new(settings::Window::Reset);
    let first = index::Position::from_slot(0);
    let second = index::Position::from_slot(1);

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
    let mut recovery = recovery::Recovery::new(settings::Window::Reset);
    recovery.begin(state.partition());
    let position = index::Position::from_slot(0);
    let (logical, column) = (index::Var::from_slot(3), index::Var::from_slot(0));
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

    let due: Vec<bool> = (0..tolerance::CUTOFF_CHECK_INTERVAL)
        .map(|_| progress.cutoff_due(|| Ok(2.0)).unwrap())
        .collect();
    assert_eq!(due.iter().filter(|&&due| due).count(), 1);
    assert_eq!(due.last(), Some(&true));
}

fn started(
    state: &mut state::State,
    scaling: &scale::Scaling,
    perturbation: settings::Perturbation,
) -> (dual::Dual, counter::Counters) {
    let settings = settings::Settings {
        perturbation,
        ..settings::Settings::default()
    };
    let mut dual = dual::Dual::new(scaling, settings);
    let mut counters = counter::Counters::default();

    dual.begin(crate::solve::Pivots::new(1_000), None);
    dual.start(state, scaling, &mut counters, None).unwrap();
    (dual, counters)
}

// The slack row's logical is below its lower bound of 2 at x = 0.
fn below_lower() -> pivot::Leaving {
    pivot::Leaving {
        position: index::Position::from_slot(0),
        var: index::Var::from_slot(3),
        infeasibility: -2.0,
    }
}

#[test]
fn a_pivot_whose_priced_sign_disagrees_with_the_fresh_column_is_rejected_and_made_tabu() {
    let (mut state, scaling) = covering();
    let (mut dual, mut counters) = started(&mut state, &scaling, settings::Perturbation::Off);
    let entering = index::Var::from_slot(0);
    let position = index::Position::from_slot(0);
    dual.basis.pivoting().btran(position).unwrap();
    dual.basis
        .pivoting()
        .price(&scaling, &state, position)
        .unwrap();

    // On the slack basis α_rq is −1 from both the pivot row and the FTRAN.
    let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, 1.0);
    let exit = dual
        .iteration()
        .enter(&mut state, &scaling, &mut counters, pivot, None)
        .unwrap();

    assert_eq!(exit, None);
    assert_eq!(counters.rejected_pivots, 1);
    assert_eq!(counters.pivots, 0);
    assert_eq!(counters.rebuilds.pivot_mismatch, 1);
    assert!(
        dual.step
            .recovery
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
    let (mut dual, mut counters) = started(&mut state, &scaling, settings::Perturbation::Off);
    let entering = index::Var::from_slot(0);
    let position = index::Position::from_slot(0);
    dual.basis.pivoting().btran(position).unwrap();
    dual.basis
        .pivoting()
        .price(&scaling, &state, position)
        .unwrap();

    let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, -(1.0 + 1e-8));
    dual.iteration()
        .enter(&mut state, &scaling, &mut counters, pivot, None)
        .unwrap();

    assert_eq!(counters.rejected_pivots, 0);
    assert_eq!(counters.pivots, 1);
    assert_eq!(counters.rebuilds.pivot_mismatch, 1);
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
    let (mut dual, mut counters) = started(&mut state, &scaling, settings::Perturbation::Off);
    let entering = index::Var::from_slot(0);
    let position = index::Position::from_slot(0);
    dual.step
        .recovery
        .forbid(pivot::Change::new(position, entering));
    let leaving = pivot::Leaving {
        infeasibility: -1.0,
        ..below_lower()
    };

    let exit = dual
        .iteration()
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
    assert!(dual.step.recovery.blocked());
    assert_eq!(counters.pivots, 0);
    assert_eq!(state.price().reduced(entering).unwrap(), 1.0);

    let exit = dual
        .iterate(&mut state, &scaling, &mut counters, None)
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

    let _ = started(&mut state, &scaling, settings::Perturbation::On);

    let epsilon = tolerance::DUAL_FEASIBILITY;
    assert!(state.costs().altered());
    assert_eq!(
        state.partition().status(index::Var::from_slot(3)).unwrap(),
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
