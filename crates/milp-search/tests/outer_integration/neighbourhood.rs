// The neighbourhood pass over tiny mixed programs, with and without indicator records, at their
// first level and, held at the first level's least value, at their second, from the worst point
// enumeration completes there, steered by the best point's integer values: charged, it offers the
// level's least value whenever a column is left free, through the state, and every incumbent's
// witness is one the exact engine completes, within every held limit; in shadow the state, its
// work and the refusals noted are as they were; a child that stalls at once leaves the incumbent
// as it was, and a stall its agreement escapes leaves the run as it was; and a level a later one
// follows is passed over.

mod domain;
mod oracle;

use std::sync::Arc;

use milp_core::control::{net, work};
use milp_core::model::{level, ratio, value};
use milp_core::space::{self, hold, point, record};
use milp_core::testing::{enumerator, mixed};
use milp_search::formation;
use milp_search::heur::{candidate, evaluator};
use milp_search::member;
use milp_search::member::neighbourhood;
use milp_search::member::neighbourhood::Polish as _;
use milp_search::portfolio::method;
use milp_search::settings;
use milp_search::state;
use milp_search::tree::constants;

const SEEDS: u64 = 600;

// A level's value in a list of them, which every list here has.
fn nth<T: Copy>(values: &[T], slot: usize) -> T {
    values.get(slot).copied().unwrap()
}

// What one run of the pass left: the state's value after it, the work it charged, and whether
// the cell of refusals holds what it held before.
struct Ran {
    value: Option<i128>,
    spent: work::Units,
}

struct RunPolicy {
    switch: neighbourhood::Switch,
    beyond: work::Units,
    stall: neighbourhood::Stall,
}

fn run(
    mixed: &mixed::Mixed,
    place: usize,
    start: &[i64],
    best: &[i64],
    policy: RunPolicy,
    refuse: Option<i64>,
) -> (Ran, state::MipState<domain::Domain>) {
    let RunPolicy {
        switch,
        beyond,
        stall,
    } = policy;
    let problem = Arc::new(mixed.problem().unwrap());
    let places = mixed.objectives.len();
    let position = match place + 1 == places {
        true => level::Position::Last,
        false => level::Position::Earlier,
    };
    let at = level::View::new(level::Id::new(place as u32), position);
    let calibrated = settings::Settings::default();
    let oracle = oracle::Oracle {
        mixed: mixed.clone(),
        refuse,
    };
    let acceptor = formation::Domain::new(oracle);
    let build = {
        let (problem, acceptor) = (Arc::clone(&problem), acceptor.clone());
        Box::new(move || Ok(Some((Arc::clone(&problem), acceptor.clone(), 0))))
    };
    let constants = |net| {
        constants::Constants::new(
            calibrated.cuts,
            calibrated.gomory,
            calibrated.pool,
            calibrated.search,
            calibrated.weights,
            work::Grain::new(calibrated.slice, calibrated.grain),
            net,
        )
    };
    let mut pass = neighbourhood::Neighbourhood::new(
        build,
        neighbourhood::Settings {
            switch,
            floor: ratio::Ratio::ZERO,
            grains: 1_000,
            nodes: 100_000,
            levels: neighbourhood::Levels::Every,
            stall,
            ..neighbourhood::Settings::default()
        },
        work::Weights::default(),
        calibrated.grain,
        calibrated.presolve,
        constants(net::SafetyNet::Off),
        constants(net::SafetyNet::Off),
    );
    let mut state = state::MipState::new(
        domain::Domain {
            mixed: mixed.clone(),
            counters: record::Counters::default(),
        },
        at,
        method::Kind::Construction,
    );
    if place > 0 {
        let least = nth(&mixed.values(best), 0);
        state.hold(hold::Hold::new(
            level::Id::new(0),
            value::Value::from(least),
        ));
    }
    let mut values = start.to_vec();
    values.resize(mixed.integers.len() + mixed.continuous.len(), 0);
    let offered = evaluator::Evaluator
        .evaluate(
            candidate::Candidate::Integral(point::Point::new(values)),
            &problem,
            &space::Identity,
            &acceptor,
            None,
            &mut milp_core::control::work::Meter::default(),
        )
        .unwrap();
    milp_core::space::shared::Shared::offer(&mut state, offered);
    let mut reference: Vec<f64> = best.iter().map(|value| *value as f64).collect();
    reference.resize(mixed.integers.len() + mixed.continuous.len(), 0.5);
    let lent = member::Steer::Vertex(point::Relaxed::new(reference));
    let inherited = state.value();
    let spent = pass
        .polish(
            &mut state,
            Some(&lent),
            neighbourhood::Opening {
                inherited,
                spent: work::Units::new(1 << 20),
            },
            beyond,
        )
        .unwrap()
        .spent();

    (
        Ran {
            value: state.value().and_then(value::Value::integral),
            spent,
        },
        state,
    )
}

#[test]
fn the_charged_pass_reaches_the_least_value_and_the_shadow_leaves_the_state_as_it_was() {
    let mut reached = 0_u32;
    for seed in 0..SEEDS {
        let mixed = match seed % 3 {
            0 => mixed::Mixed::indicated(seed),
            _ => mixed::Mixed::draw(seed),
        };
        if mixed.problem().is_none() {
            continue;
        }
        let Some(completing) = enumerator::Enumerator::new(&mixed).completing() else {
            continue;
        };
        let Some((best, least)) = completing
            .iter()
            .min_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)))
            .cloned()
        else {
            continue;
        };
        for place in 0..mixed.objectives.len().min(2) {
            // From the worst point at the level among those the hold keeps.
            let Some((start, _)) = completing
                .iter()
                .filter(|(_, values)| place == 0 || nth(values, 0) <= nth(&least, 0))
                .max_by(|a, b| nth(&a.1, place).cmp(&nth(&b.1, place)).then(b.0.cmp(&a.0)))
            else {
                continue;
            };
            // A column the two points differ on is one the agreement leaves free.
            let free = start != &best;

            let (charged, state) = run(
                &mixed,
                place,
                start,
                &best,
                RunPolicy {
                    switch: neighbourhood::Switch::On,
                    beyond: work::Units::new(u64::MAX),
                    stall: neighbourhood::Stall::Off,
                },
                None,
            );
            let incumbent = state.incumbent().unwrap();
            let witness = incumbent.witness();
            assert!(
                completing.iter().any(|(values, _)| values == witness),
                "seed {seed} level {place}: {witness:?} does not complete"
            );
            for held in state.held() {
                assert!(
                    value::Value::from(nth(&mixed.values(witness), held.level().slot()))
                        <= held.limit()
                );
            }
            let value = charged.value.unwrap();
            assert!(value >= nth(&least, place), "seed {seed} level {place}");
            assert!(
                value <= nth(&mixed.values(start), place),
                "seed {seed} level {place}"
            );
            if value < nth(&mixed.values(start), place) {
                assert!(charged.spent.get() > 0, "seed {seed} level {place}");
            }
            // With the best point inside the neighbourhood and no cap that binds, the child
            // reaches the least value.
            if free {
                assert_eq!(value, nth(&least, place), "seed {seed} level {place}");
                reached += 1;
            }

            // With nothing left of the job's allowance for work past every share, the pass is
            // not built: it charges nothing and leaves the incumbent as it was.
            let (spared, state) = run(
                &mixed,
                place,
                start,
                &best,
                RunPolicy {
                    switch: neighbourhood::Switch::On,
                    beyond: work::Units::new(0),
                    stall: neighbourhood::Stall::Off,
                },
                None,
            );
            assert_eq!(spared.spent, work::Units::new(0), "seed {seed}");
            assert_eq!(state.spent(), work::Units::new(0), "seed {seed}");
            assert_eq!(state.incumbent().unwrap().witness(), start, "seed {seed}");

            let refuse = (start.first() != best.first())
                .then(|| best.first().copied())
                .flatten();
            let (shadowed, state) = run(
                &mixed,
                place,
                start,
                &best,
                RunPolicy {
                    switch: neighbourhood::Switch::Shadow,
                    beyond: work::Units::new(u64::MAX),
                    stall: neighbourhood::Stall::Off,
                },
                refuse,
            );
            assert_eq!(
                shadowed.value,
                Some(nth(&mixed.values(start), place)),
                "seed {seed}"
            );
            assert_eq!(shadowed.spent, work::Units::new(0), "seed {seed}");
            assert_eq!(state.spent(), work::Units::new(0), "seed {seed}");
            assert_eq!(state.incumbent().unwrap().witness(), start, "seed {seed}");

            // A child whose agreement fixes under the whole share and that may run no work with
            // no point stops before its first slice: the incumbent is left as it was. One whose
            // agreement fixes at least the share, here none at all, runs as with no stall.
            let at_once = neighbourhood::Stall::After {
                grains: 0,
                below: ratio::Ratio::new(1, 1).unwrap(),
                free: 0,
            };
            let (stalled, state) = run(
                &mixed,
                place,
                start,
                &best,
                RunPolicy {
                    switch: neighbourhood::Switch::On,
                    beyond: work::Units::new(u64::MAX),
                    stall: at_once,
                },
                None,
            );
            if free {
                assert_eq!(
                    stalled.value,
                    Some(nth(&mixed.values(start), place)),
                    "seed {seed} level {place}"
                );
                assert_eq!(state.incumbent().unwrap().witness(), start, "seed {seed}");
                assert!(stalled.spent <= charged.spent, "seed {seed} level {place}");
            }
            let escaped = neighbourhood::Stall::After {
                grains: 0,
                below: ratio::Ratio::ZERO,
                free: 0,
            };
            let (ran, _) = run(
                &mixed,
                place,
                start,
                &best,
                RunPolicy {
                    switch: neighbourhood::Switch::On,
                    beyond: work::Units::new(u64::MAX),
                    stall: escaped,
                },
                None,
            );
            assert_eq!(ran.value, charged.value, "seed {seed} level {place}");
            assert_eq!(ran.spent, charged.spent, "seed {seed} level {place}");
        }
    }
    assert!(reached > 100, "{reached} levels reached their least value");
}

// A level a later level follows is passed over under `Levels::Last`, the settings' default:
// nothing runs and nothing is charged.
#[test]
fn a_level_a_later_one_follows_is_passed_over() {
    let mut passed = 0_u32;
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        if mixed.objectives.len() < 2 {
            continue;
        }
        let Some(problem) = mixed.problem().map(Arc::new) else {
            continue;
        };
        let Some(completing) = enumerator::Enumerator::new(&mixed).completing() else {
            continue;
        };
        let Some((start, _)) = completing
            .iter()
            .max_by(|a, b| nth(&a.1, 0).cmp(&nth(&b.1, 0)))
        else {
            continue;
        };
        let calibrated = settings::Settings::default();
        let acceptor = formation::Domain::new(oracle::Oracle {
            mixed: mixed.clone(),
            refuse: None,
        });
        let build = {
            let (problem, acceptor) = (Arc::clone(&problem), acceptor.clone());
            Box::new(move || Ok(Some((Arc::clone(&problem), acceptor.clone(), 0))))
        };
        let constants = constants::Constants::new(
            calibrated.cuts,
            calibrated.gomory,
            calibrated.pool,
            calibrated.search,
            calibrated.weights,
            work::Grain::new(calibrated.slice, calibrated.grain),
            net::SafetyNet::Off,
        );
        let mut pass = neighbourhood::Neighbourhood::new(
            build,
            neighbourhood::Settings {
                levels: neighbourhood::Levels::Last,
                ..calibrated.heuristics.neighbourhood
            },
            calibrated.weights,
            calibrated.grain,
            calibrated.presolve,
            constants,
            constants,
        );
        let at = level::View::new(level::Id::new(0), level::Position::Earlier);
        let mut state = state::MipState::new(
            domain::Domain {
                mixed: mixed.clone(),
                counters: record::Counters::default(),
            },
            at,
            method::Kind::Construction,
        );
        let mut values = start.clone();
        values.resize(mixed.integers.len() + mixed.continuous.len(), 0);
        let offered = evaluator::Evaluator
            .evaluate(
                candidate::Candidate::Integral(point::Point::new(values)),
                &problem,
                &space::Identity,
                &acceptor,
                None,
                &mut milp_core::control::work::Meter::default(),
            )
            .unwrap();
        milp_core::space::shared::Shared::offer(&mut state, offered);
        let value = state.value();
        let lent = member::Steer::Vertex(point::Relaxed::new(vec![
            0.5;
            mixed.integers.len()
                + mixed.continuous.len()
        ]));
        let spent = pass
            .polish(
                &mut state,
                Some(&lent),
                neighbourhood::Opening {
                    inherited: value,
                    spent: work::Units::new(1 << 20),
                },
                work::Units::new(u64::MAX),
            )
            .unwrap()
            .spent();
        assert_eq!(spent, work::Units::new(0), "seed {seed}");
        assert_eq!(state.value(), value, "seed {seed}");
        passed += 1;
    }
    assert!(passed > 50, "{passed}");
}
