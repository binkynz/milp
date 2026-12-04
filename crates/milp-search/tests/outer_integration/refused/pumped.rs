// The root's feasibility pump on the same tiny programs, with some of their points refused: shut
// wherever the setup's first-point stages did not run and fail, the run then event for event the
// run without it; where they did, the search still ends at the best accepted point, and a pump
// that made no incumbent leaves the root's LP, its bound and cuts and every node the search reads
// after it as without it.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::families;
use milp_core::model::{level, value};
use milp_core::space::method::Method as _;
use milp_core::space::{change, method, point, record, shared, solution};
use milp_core::testing::rng;
use milp_search::state;
use milp_search::tree::{self, constants, pump, settings};

use super::{instance, oracle};

// The test domain, its events kept as written and its counts summed, every other record dropped.
#[derive(Clone, Debug)]
struct Recording {
    oracle: oracle::Oracle,
    counters: record::Counters,
    events: Rc<RefCell<Vec<record::Event>>>,
    tally: Rc<RefCell<tally::Tally>>,
}

impl record::Recorder for Recording {
    fn count(&mut self, tally: tally::Tally) {
        let summed = self.tally.borrow().add(tally);
        *self.tally.borrow_mut() = summed;
    }

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        self.events.borrow_mut().push(event);
    }
}

impl state::Domain for Recording {
    type Witness = point::Point;
    type Rank = solution::Rank;
    type Method = ();

    fn rank(&self, witness: &point::Point, _level: level::Id) -> Option<solution::Rank> {
        Some(self.oracle.ranked(witness))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}

    fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}

// The core solve with the pump as given, its gate opened as though the setup's stages had run and
// failed when `failed`: its value, bound, events and the counts it kept apart.
fn solve(
    instance: &instance::Instance,
    oracle: &oracle::Oracle,
    pump: pump::Settings,
    failed: bool,
) -> (
    Option<i128>,
    Option<proof::Proven>,
    Vec<record::Event>,
    tally::Apart,
) {
    let problem = Arc::new(instance.problem());
    let accepting = oracle.clone();
    let form = move || {
        Ok(method::Formed::Ready(
            Arc::clone(&problem),
            accepting.clone(),
            method::Read {
                entries: 0,
                removed: 0,
            },
        ))
    };
    let slice = work::Units::new(100_000);
    let mut core = tree::Search::new(
        form,
        constants::Constants::new(
            families::Families::of(families::Mode::On),
            milp_core::cut::gomory::settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            settings::Settings {
                level: settings::Level {
                    pump,
                    ..settings::Level::default()
                },
                ..settings::Settings::default()
            },
            work::Weights::default(),
            work::Grain::new(slice, work::Units::new(10_000)),
            net::SafetyNet::Off,
        ),
    );
    let events = Rc::new(RefCell::new(Vec::new()));
    let tally = Rc::new(RefCell::new(tally::Tally::default()));
    let mut shared = state::MipState::new(
        Recording {
            oracle: oracle.clone(),
            counters: record::Counters::default(),
            events: Rc::clone(&events),
            tally: Rc::clone(&tally),
        },
        level::View::new(level::Id::new(0), level::Position::Last),
        (),
    );
    if failed {
        shared.start_failed_at(level::Id::new(0), 0);
    }
    for _ in 0..100_000 {
        match core.advance(&mut shared, slice).unwrap() {
            method::Progress::Working { .. } => {}
            method::Progress::Finished { .. } => {
                let kept = events.borrow().clone();
                return (
                    shared.value().and_then(value::Value::integral),
                    shared.bound(),
                    kept,
                    tally.borrow().counted_apart(),
                );
            }
            method::Progress::Stopped { .. } => panic!("stopped with no safety net"),
        }
    }
    panic!("the search did not finish");
}

// Whether a run's pump made the incumbent.
fn improved(events: &[record::Event]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            record::Event::Pumped {
                offered: Some(shared::Offered::Improved),
                ..
            }
        )
    })
}

// The events the search's own engine and tree give, the pump's left out: what the root's LP,
// its cut loop and every node read.
fn searched(events: &[record::Event]) -> Vec<record::Event> {
    events
        .iter()
        .filter(|event| !matches!(event, record::Event::Pumped { .. }))
        .copied()
        .collect()
}

fn refused(instance: &instance::Instance, seed: u64) -> BTreeSet<Vec<i64>> {
    let mut drawn = rng::Rng::new(seed, 0x9047);
    instance
        .points()
        .into_iter()
        .filter(|point| instance.meets(point) && drawn.range(0, 3) > 0)
        .map(|point| point.values().to_vec())
        .collect()
}

#[test]
fn the_pump_never_runs_where_the_first_point_stages_did_not_fail() {
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let oracle = oracle::Oracle::new(instance.clone(), refused(&instance, seed));
        let off = solve(&instance, &oracle, pump::Settings::default(), false);
        let shut = solve(&instance, &oracle, pump::Settings::feasibility(), false);

        assert!(
            shut.2
                .iter()
                .all(|event| !matches!(event, record::Event::Pumped { .. })),
            "seed {seed}"
        );
        assert_eq!(off, shut, "seed {seed}");
    }
}

#[test]
fn a_pump_that_makes_no_incumbent_leaves_the_search_as_without_it() {
    let (mut pumped, mut found) = (0, 0);
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let oracle = oracle::Oracle::new(instance.clone(), refused(&instance, seed));
        let best = oracle.best();
        let off = solve(&instance, &oracle, pump::Settings::default(), true);
        for setting in [
            pump::Settings::feasibility(),
            pump::Settings {
                seat: pump::Seat::RootLp,
                ..pump::Settings::feasibility()
            },
            pump::Settings {
                mode: pump::Mode::Objective,
                ..pump::Settings::feasibility()
            },
        ] {
            let on = solve(&instance, &oracle, setting, true);
            assert_eq!(on.0, best, "seed {seed}: {instance:?}");
            if best.is_none() {
                assert_eq!(on.1, Some(proof::Proven::Infeasible), "seed {seed}");
            }
            let ran =
                on.2.iter()
                    .any(|event| matches!(event, record::Event::Pumped { .. }));
            pumped += usize::from(ran);
            if improved(&on.2) {
                found += 1;
                continue;
            }
            assert_eq!(
                searched(&on.2),
                searched(&off.2),
                "seed {seed}: {setting:?}"
            );
            assert_eq!((on.0, on.1), (off.0, off.1), "seed {seed}");
        }
    }

    assert!(pumped > 0, "no pump ran");
    assert!(found > 0, "no pump made an incumbent");
}

// The pump's own engine is counted apart, its pivots those its event reports, and charged
// nothing: the work the pump spent and the search after it are as without the count, and a run
// with no pump counts none.
#[test]
fn the_pump_s_engine_is_counted_apart_and_charged_nothing() {
    let mut counted = 0;
    for seed in 0..super::SEEDS {
        let instance = instance::Instance::draw(seed);
        let oracle = oracle::Oracle::new(instance.clone(), refused(&instance, seed));
        let off = solve(&instance, &oracle, pump::Settings::default(), true);
        assert_eq!(
            (off.3.pumping_pivots(), off.3.pumping_touched()),
            (0, 0),
            "seed {seed}"
        );
        assert_eq!(
            off.3.pumping_engine(),
            tally::Apart::default(),
            "seed {seed}"
        );

        let on = solve(&instance, &oracle, pump::Settings::feasibility(), true);
        let pivots: u64 =
            on.2.iter()
                .filter_map(|event| match event {
                    record::Event::Pumped { pivots, .. } => Some(*pivots),
                    _ => None,
                })
                .sum();
        assert_eq!(on.3.pumping_pivots(), pivots, "seed {seed}");
        if pivots > 0 {
            assert!(on.3.pumping_touched() > 0, "seed {seed}");
            counted += 1;
        }
    }

    assert!(counted > 0, "no pump pivoted");
}
