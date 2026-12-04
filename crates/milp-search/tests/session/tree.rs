use milp_core::control::{memory, work};
use milp_core::model::{ratio, value};
use milp_search::heur::allowance;
use milp_search::lex::{self, record};
use milp_search::member::{blocks, first_point, neighbourhood};
use milp_search::settings;
use milp_search::tree::settings as search_settings;
use milp_search::tree::settings::tree;

use crate::{arms, check, fixture, prefix};

// The calibrated settings with the neighbourhood search at the tree's nodes forced on: lent at
// every node from the first, with no wait, under an allowance no run here exhausts.
fn forced() -> settings::Settings {
    let defaults = arms::calibrated();
    settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                rins: tree::Tree::Rins {
                    period: search_settings::Nodes::new(1),
                    min_nodes: search_settings::Nodes::new(0),
                    wait: search_settings::Nodes::new(0),
                    allowance: allowance::Allowance {
                        share: ratio::Ratio::new(1, 1).unwrap(),
                        offset: work::Units::new(1 << 20),
                        boost: ratio::Ratio::ZERO,
                        boost_cap: ratio::Ratio::ZERO,
                        mult: 0,
                        least: work::Units::new(0),
                        most: work::Units::new(1 << 20),
                    },
                },
                ..defaults.search.frontier
            },
            ..defaults.search
        },
        ..defaults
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

// Forced at every node, the search at the tree's nodes keeps the prefix property, and moves some
// program's run from the run without it, so the check sees what it decides. Includes 50 × 100
// alongside `prefix::small()` because faster warm-start node LPs leave the smaller programs'
// event sequences unchanged under every doubling budget while `many-50x100-s1-A` still exercises
// the tree neighbourhood.
#[test]
fn the_tree_neighbourhood_keeps_the_prefix_and_moves_a_run() {
    let groups: Vec<Vec<fixture::Program>> = prefix::small()
        .into_iter()
        .chain(fixture::Program::drawn(50, 100, &[1], 0))
        .collect();
    prefix::passes_on(&groups, forced(), arms::calibrated(), &[]);
}

// Forced at every node, a program proved with and without it ends at the same values at every
// level: the search's points are checked as every point is, and it raises no bound.
#[test]
fn the_tree_neighbourhood_proves_the_same_values() {
    let lines = check::parallel(&prefix::small(), |programs| {
        let name = &programs.first().unwrap().name;
        let (with, _) = fixture::solve(programs, &forced(), fixture::PROVING);
        let (without, _) = fixture::solve(programs, &arms::calibrated(), fixture::PROVING);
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

// Root RENS + in-tree RINS preserve strict prefix determinism even when no pre-search or
// first-point heuristic supplies an initial incumbent before the root LP finishes.
#[test]
fn root_rens_preserves_prefix_determinism_without_initial_incumbent() {
    let calibrated = arms::calibrated();
    let base = settings::Settings {
        heuristics: settings::Heuristics {
            blocks: blocks::Settings {
                switch: blocks::Switch::Off,
                ..calibrated.heuristics.blocks
            },
            first_point: first_point::Settings::default(),
            neighbourhood: neighbourhood::Settings {
                floor: ratio::Ratio::new(1, 4).unwrap(),
                ..calibrated.heuristics.neighbourhood
            },
            ..calibrated.heuristics
        },
        search: milp_search::tree::settings::Settings {
            diving: milp_search::tree::settings::Diving {
                budget: work::Units::new(0),
                ..calibrated.search.diving
            },
            frontier: milp_search::tree::settings::Frontier {
                rins: tree::Tree::Off,
                ..calibrated.search.frontier
            },
            ..calibrated.search
        },
        ..calibrated
    };
    let with_tree = settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                rins: tree::Tree::rins(
                    search_settings::Nodes::new(64),
                    search_settings::Nodes::new(32),
                    search_settings::Nodes::new(16),
                    ratio::Ratio::new(1, 10).unwrap(),
                    base.grain,
                ),
                ..base.search.frontier
            },
            ..base.search
        },
        ..base
    };
    let groups: Vec<Vec<fixture::Program>> = prefix::small()
        .into_iter()
        .chain(fixture::Program::drawn(50, 100, &[1], 0))
        .collect();
    prefix::passes_on(&groups, with_tree, base, &[]);
}

// `Settings::certified(...)` forces `search.frontier.rins = Tree::Off`, `restarts = Restarts::Off`,
// and `children = Children::Skipped` so certified runs maintain a single VIPR root.
#[test]
fn certified_settings_disable_tree_rens_and_rins() {
    let certified = forced().certified(memory::Bytes::new(1 << 20));
    assert_eq!(certified.search.frontier.rins, tree::Tree::Off);
    assert_eq!(
        certified.search.frontier.restarts,
        search_settings::Restarts::Off
    );
    assert_eq!(
        certified.search.propagation.conflict.children,
        milp_search::conflict::Children::Skipped
    );
    assert!(certified.certificate.on());
}

// Bounded root restarts preserve strict prefix determinism under work-budget doubling and prove
// the exact same lexicographic optima as `Restarts::Off`.
#[test]
fn bounded_restarts_preserve_prefix_determinism_and_exact_optimum() {
    let calibrated = arms::calibrated();
    let base = settings::Settings {
        heuristics: settings::Heuristics {
            blocks: blocks::Settings {
                switch: blocks::Switch::Off,
                ..calibrated.heuristics.blocks
            },
            first_point: first_point::Settings::default(),
            ..calibrated.heuristics
        },
        search: milp_search::tree::settings::Settings {
            diving: milp_search::tree::settings::Diving {
                budget: work::Units::new(0),
                ..calibrated.search.diving
            },
            frontier: milp_search::tree::settings::Frontier {
                restarts: search_settings::Restarts::Off,
                ..calibrated.search.frontier
            },
            ..calibrated.search
        },
        ..calibrated
    };
    let with_restarts = settings::Settings {
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                restarts: search_settings::Restarts::Bounded {
                    max_restarts: 2,
                    cooldown_nodes: 1,
                    min_activity: 0,
                },
                ..base.search.frontier
            },
            ..base.search
        },
        ..base
    };
    let groups: Vec<Vec<fixture::Program>> = prefix::small()
        .into_iter()
        .chain(fixture::Program::drawn(50, 100, &[1], 0))
        .collect();
    prefix::passes_on(&groups, with_restarts, base, &[]);

    let lines = check::parallel(&prefix::small(), |programs| {
        let name = &programs.first().unwrap().name;
        let (with, _) = fixture::solve(programs, &with_restarts, fixture::PROVING);
        let (without, _) = fixture::solve(programs, &base, fixture::PROVING);
        match (proven(&with), proven(&without)) {
            (Some(left), Some(right)) => {
                assert_eq!(left, right, "{name}");
                format!("{name}: both proven\n")
            }
            _ => format!("{name}: not both proven\n"),
        }
    });
    assert!(
        lines.lines().any(|line| line.ends_with(": both proven")),
        "{lines}"
    );
}
