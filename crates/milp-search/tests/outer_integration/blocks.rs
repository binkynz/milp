// The blocks member on small lexicographic covering programs, with a count of open binaries, a
// floor column and a total column among their levels and rows, and on covering programs of parts
// and routes, against every point of their boxes: at each level, held at the levels before at their best values, every bound it proves is
// at most the best value (none where no point meets the rows), every point it hands the state
// meets every box, row and record, and where it answers exact its bound is the best value, its
// point has it, and at the last level a point it declares rank-minimal ranks as the best point
// does under the tie order. Some levels close on most draws, threshold levels among them.

mod bests;
mod instance;
mod oracle;
mod routed;

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::model::{level, value};
use milp_core::space::hold;
use milp_core::space::method as core_method;
use milp_search::member::blocks;
use milp_search::portfolio::method;
use milp_search::state;

const SEEDS: u64 = 300;

// What one program's levels came to under the settings.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    levels: u64,
    exact: u64,
    resolved: u64,
    floors: u64,
    tight: u64,
}

impl Counts {
    fn add(self, other: Counts) -> Counts {
        Counts {
            levels: self.levels + other.levels,
            exact: self.exact + other.exact,
            resolved: self.resolved + other.resolved,
            floors: self.floors + other.floors,
            tight: self.tight + other.tight,
        }
    }
}

fn on() -> blocks::Settings {
    blocks::Settings {
        switch: blocks::Switch::On,
        ..blocks::Settings::default()
    }
}

// At each level, held at the levels before at their best values, the member's bound, point and
// answer against every point of the program's boxes.
fn check(instance: &instance::Instance, settings: blocks::Settings, seed: u64) -> Counts {
    let mut counts = Counts::default();
    let problem = Arc::new(instance.problem());
    let feasible: Vec<Vec<i64>> = instance
        .points()
        .into_iter()
        .filter(|values| instance.meets(values))
        .collect();
    let mut held: Vec<hold::Hold> = Vec::new();
    let mut kept = feasible;
    let last = instance.levels.len() - 1;
    for at in 0..=last {
        let best = kept.iter().map(|values| instance.value(at, values)).min();
        let oracle = oracle::Oracle::new(instance.clone(), at);
        let acceptor = oracle.clone();
        let built = Arc::clone(&problem);
        let mut member = blocks::Blocks::new(
            Box::new(move || Ok(Some((Arc::clone(&built), acceptor.clone(), 0)))),
            settings,
            work::Weights::default(),
            work::Grain::new(work::Units::new(16_384), work::Units::new(16_384)),
        );
        let position = match at == last {
            true => level::Position::Last,
            false => level::Position::Earlier,
        };
        let id = level::Id::new(at as u32);
        let mut state =
            state::MipState::new(oracle, level::View::new(id, position), method::Kind::Blocks);
        for hold in &held {
            state.hold(*hold);
        }
        assert_eq!(
            milp_search::member::Member::<oracle::Oracle>::applicability(&member, id),
            core_method::Applicability::Exact
        );
        milp_search::member::Member::advance(&mut member, &mut state, work::Units::new(1)).unwrap();
        let answered = milp_search::member::Member::<oracle::Oracle>::applicability(&member, id);
        counts.levels += 1;
        match (state.bound(), best) {
            (Some(proof::Proven::Infeasible), None) | (None, _) => {}
            (Some(proof::Proven::Infeasible), Some(best)) => {
                panic!("seed {seed} level {at}: infeasible, but {best} is reached")
            }
            (Some(proof::Proven::Bound(bound)), Some(best)) => {
                assert!(
                    bound <= value::Value::from(best),
                    "seed {seed} level {at}: {bound} > {best}"
                )
            }
            (Some(proof::Proven::Bound(bound)), None) => {
                assert_ne!(
                    answered,
                    core_method::Applicability::Exact,
                    "seed {seed} level {at}: {bound} with no point"
                )
            }
        }
        if answered == core_method::Applicability::Exact {
            counts.exact += 1;
            match best {
                None => assert_eq!(
                    state.bound(),
                    Some(proof::Proven::Infeasible),
                    "seed {seed} level {at}"
                ),
                Some(best) => {
                    assert_eq!(
                        state.bound(),
                        Some(proof::Proven::Bound(value::Value::from(best))),
                        "seed {seed} level {at}"
                    );
                    if let Some(value) = state.value() {
                        assert_eq!(value, value::Value::from(best), "seed {seed} level {at}");
                    }
                }
            }
            if instance.levels.get(at).is_some_and(|aim| {
                aim.len() == 1
                    && aim.first().is_some_and(|(_, c)| *c == 1)
                    && aim.first().is_some_and(|(column, _)| *column == 8)
            }) {
                counts.floors += 1;
            }
        }
        if answered != core_method::Applicability::Exact
            && best.is_some_and(|best| {
                state.bound() == Some(proof::Proven::Bound(value::Value::from(best)))
            })
        {
            counts.tight += 1;
        }
        if state.ties() == state::Ties::Canonical {
            counts.resolved += 1;
            let rank = |values: &Vec<i64>| {
                (
                    instance.value(at, values),
                    std::cmp::Reverse(instance.amounts(values)),
                )
            };
            let top = kept.iter().map(rank).min().unwrap();
            let incumbent = state.incumbent().unwrap().witness().values().to_vec();
            assert_eq!(rank(&incumbent), top, "seed {seed} level {at}");
        }
        let Some(best) = best else {
            break;
        };
        kept.retain(|values| instance.value(at, values) <= best);
        held.push(hold::Hold::new(id, value::Value::from(best)));
    }

    counts
}

#[test]
fn every_level_closed_is_closed_at_the_best_point_and_every_bound_holds() {
    let counts = (0..SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&instance::Instance::draw(seed), on(), seed))
    });
    eprintln!("{counts:?}");

    assert!(counts.exact * 2 > counts.levels, "{counts:?}");
    assert!(counts.resolved * 4 > SEEDS, "{counts:?}");
    assert!(counts.floors > 0, "{counts:?}");
}

// With no block narrow enough to enumerate unless it holds one row, every block of more rows is
// read at its root alone, so its bound is the larger of the rows' greedy fills and the cost-share
// bound, and a held count of parts left uncovered across blocks adds the least increments: on
// the same programs and on covering programs of parts and routes every bound still holds, and on
// the routed ones some open levels are bounded at their best value. Enumerated as usual, the
// routed ones close on most levels; with every enumeration cut short at a few entries, every
// bound on both still holds.
#[test]
fn every_bound_of_a_block_read_at_its_root_holds() {
    let rooted = blocks::Settings { columns: 0, ..on() };
    let drawn = (0..SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&instance::Instance::draw(seed), rooted, seed))
    });
    let routed = (0..SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&routed::Routed::draw(seed), rooted, seed))
    });
    let enumerated = (0..SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&routed::Routed::draw(seed), on(), seed))
    });
    let capped = blocks::Settings {
        entries: 32,
        ..on()
    };
    let short = (0..SEEDS).fold(Counts::default(), |counts, seed| {
        counts
            .add(check(&instance::Instance::draw(seed), capped, seed))
            .add(check(&routed::Routed::draw(seed), capped, seed))
    });
    eprintln!("drawn {drawn:?} routed {routed:?} enumerated {enumerated:?} short {short:?}");

    assert!(routed.tight > 0, "{routed:?}");
    assert!(enumerated.exact * 2 > enumerated.levels, "{enumerated:?}");
}
