use std::rc::Rc;
use std::sync::Arc;

use milp_core::model::value;
use milp_core::presolve::postsolve;
use milp_core::testing::refusing;
use milp_search::formation;
use milp_search::lex::{self, record};
use milp_search::member::steered::gate;
use milp_search::member::{self, crushed, first_point, polish, steered};
use milp_search::settings;

use crate::{arms, check, fixture, oracle, prefix};

// The settings given with the first-point stages on for a level with no incumbent.
fn started(base: settings::Settings) -> settings::Settings {
    settings::Settings {
        heuristics: settings::Heuristics {
            first_point: first_point::Settings {
                mode: first_point::Mode::NoIncumbent,
                ..first_point::Settings::default()
            },
            ..base.heuristics
        },
        ..base
    }
}

// The same with every stage over the members' problem on as well: the lock-guided fixing with
// its child, the construction after it and the propagation dives.
fn staged(base: settings::Settings) -> settings::Settings {
    let on = started(base);

    settings::Settings {
        heuristics: settings::Heuristics {
            first_point: first_point::Settings {
                fix: polish::Switch::On,
                child: polish::Switch::On,
                dives: polish::Switch::On,
                ..on.heuristics.first_point
            },
            ..on.heuristics
        },
        ..on
    }
}

// The same with every stage on and the constructions after the members reading a level whose
// incumbent only the stages gave as one that holds none.
fn unstarted(base: settings::Settings) -> settings::Settings {
    let on = staged(base);

    settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                held: gate::Held::Unstarted,
                ..on.heuristics.steered
            },
            ..on.heuristics
        },
        ..on
    }
}

// The same with every stage on and the constructions after the members reading any incumbent
// (including one found by the first-point stages) as held.
fn any_held(base: settings::Settings) -> settings::Settings {
    let on = staged(base);

    settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                held: gate::Held::Any,
                ..on.heuristics.steered
            },
            ..on.heuristics
        },
        ..on
    }
}

// The settings with each level ended once its search holds two open nodes, so the search seldom
// betters the stages' point before the passes after the members run.
fn cut(base: settings::Settings) -> settings::Settings {
    settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                open_nodes: milp_search::tree::settings::Nodes::new(2),
                ..base.search.frontier
            },
            ..base.search
        },
        ..base
    }
}

// Every level's value where the session proved every level, none otherwise.
fn proven(end: &lex::End) -> Option<Vec<i128>> {
    let lex::End::Solved { records, .. } = end else {
        return None;
    };

    records
        .iter()
        .map(|record| match record.status() {
            record::Status::Proven => record.value().and_then(value::Value::integral),
            _ => None,
        })
        .collect()
}

// With the Lagrangian method kept for its bound, so the members' opening round leaves levels
// with no incumbent, the stages keep the prefix property under doubling budgets, and move some
// program's run from the run without them, so the check sees what they decide; but for the pair
// the calibrated gate on the Lagrangian member's first slice gives, where the smaller budget's
// share is spent before that slice and the member stays off the level.
#[test]
fn the_first_point_stages_keep_the_prefix_and_move_a_run() {
    prefix::passes_check(started(arms::bounding()), arms::bounding());
}

// With every stage on, the child among them, the prefix property holds under doubling budgets,
// and some program's run moves from the run without them, so the check sees what they decide.
#[test]
fn every_first_point_stage_keeps_the_prefix_and_moves_a_run() {
    prefix::passes_check(staged(arms::bounding()), arms::bounding());
}

// With the constructions after the members reading the stages' incumbent as none, on levels the
// search leaves early, the prefix property holds under doubling budgets, and some program's run
// moves from the one that reads it as held, so the check sees the constructions the stages' point
// no longer keeps from a level.
#[test]
fn the_unstarted_reading_keeps_the_prefix_and_moves_a_run() {
    prefix::passes_check(
        unstarted(cut(arms::bounding())),
        any_held(cut(arms::bounding())),
    );
}

// A program proved with every stage and that reading and without the stages ends at the same
// values at every level: the constructions' points are checked as every point is.
#[test]
fn the_unstarted_reading_proves_the_same_values() {
    proven_alike(unstarted);
}

// A program proved with and without the stages ends at the same values at every level: their
// points are checked as every point is, and they raise no bound.
#[test]
fn the_first_point_stages_prove_the_same_values() {
    proven_alike(started);
}

// The same with every stage on: a child that finds no point claims nothing of the level.
#[test]
fn every_first_point_stage_proves_the_same_values() {
    proven_alike(staged);
}

fn proven_alike(on: fn(settings::Settings) -> settings::Settings) {
    let lines = check::parallel(&prefix::small(), |programs| {
        let name = &programs.first().unwrap().name;
        let (with, _) = fixture::solve(programs, &on(arms::bounding()), fixture::PROVING);
        let (without, _) = fixture::solve(programs, &arms::bounding(), fixture::PROVING);
        match (proven(&with), proven(&without)) {
            (Some(left), Some(right)) => {
                assert_eq!(left, right, "{name}");
                format!("{name}: both proven\n")
            }
            _ => format!("{name}: not both proven\n"),
        }
    });
    eprint!("{lines}");

    assert!(
        lines.lines().any(|line| line.ends_with(": both proven")),
        "{lines}"
    );
}

// Two runs with the stages on take the same events at every budget, every stage on as well.
#[test]
fn the_first_point_stages_run_alike_twice() {
    let groups = prefix::small();
    for settings in [started(arms::bounding()), staged(arms::bounding())] {
        alike(&groups, &settings);
    }
}

fn alike(groups: &[Vec<fixture::Program>], settings: &settings::Settings) {
    let lines = check::parallel(groups, |programs| {
        for units in [1 << 12, 1 << 16, 1 << 20] {
            let once = fixture::run(programs, settings, units);
            let again = fixture::run(programs, settings, units);
            assert!(
                once.iter()
                    .map(|(events, _)| events)
                    .eq(again.iter().map(|(events, _)| events)),
                "{}",
                programs.first().unwrap().name
            );
        }
        format!("{}: alike\n", programs.first().unwrap().name)
    });

    assert!(
        lines.lines().all(|line| line.ends_with(": alike")),
        "{lines}"
    );
}

// The domains a first-point stage's integer values reach, the caller's own wrapped by the
// formation and behind an identity way back, refuse a point whose integer values alone break a
// row, whatever its continuous columns take.
#[test]
fn the_wrapped_domain_refuses_a_point_breaking_an_integer_row() {
    let mut checked = 0;
    for programs in prefix::small() {
        for program in programs {
            let problem = Arc::clone(&program.problem);
            let held = Rc::new(member::Holds::new(Arc::clone(&problem)));
            let wrapped = crushed::Crushed::new(
                formation::Domain::new(oracle::Oracle::new(Arc::clone(&problem), held)),
                Arc::new(postsolve::Postsolve::identity()),
            );
            let found = refusing::Refusing::new(&problem).check(&wrapped);
            assert!(found.is_ok(), "{}: took {found:?}", program.name);
            checked += found.unwrap_or(0);
        }
    }

    assert!(checked > 0);
}
