use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::work;
use milp_core::cut::families;
use milp_core::model::problem;
use milp_core::space::method;
use milp_search::node;
use milp_search::tree::process;
use milp_search::tree::settings;

use crate::{alone, event, fixture};

// One program of every mix and aim at 15 rows over 25 sites and, where `larger`, at 50 over 100,
// under each seed given.
pub fn programs(larger: bool) -> Vec<fixture::Program> {
    let sizes: &[(usize, usize)] = match larger {
        true => &[(15, 25), (50, 100)],
        false => &[(15, 25)],
    };

    sizes
        .iter()
        .flat_map(|(rows, sites)| fixture::Program::drawn(*rows, *sites, &[1, 2, 3], 0))
        .flatten()
        .collect()
}

// The search on a program's first level without cuts, so its root stays fractional, under these
// search settings and grain.
fn alone(
    problem: &Arc<problem::MipProblem>,
    settings: settings::Settings,
    grain: work::Units,
) -> alone::Alone {
    alone::Alone::new(
        problem,
        families::Families::of(families::Mode::Off),
        settings,
        grain,
    )
}

fn grain() -> work::Units {
    milp_search::settings::Settings::default().grain
}

// Runs the first level to its end a slice of one unit at a time, with a probe budget of one unit,
// so nodes past the root are left in process between slices, in their LP or their probing. The
// bound the level holds whenever such a node is in process must not exceed the level's optimum,
// which the run proves at its end: the tree counts the node in process towards its bound, since
// its queue no longer holds it. So whenever a child is in process the tree has a bound, at most
// the child's own, even when the queue is empty or holds only worse nodes; the run's state holds
// one too. Returns how many slices ended so.
fn past_the_root(program: &fixture::Program) -> usize {
    let settings = settings::Settings {
        branching: settings::Branching {
            probe_budget: work::Units::new(1),
            ..settings::Branching::default()
        },
        ..settings::Settings::default()
    };
    let mut run = alone(&program.problem, settings, grain());
    let mut held = Vec::new();

    loop {
        let progress = run.advance(1);
        if matches!(progress, method::Progress::Finished { .. }) {
            break;
        }
        let Some(tree) = run.search.tree() else {
            continue;
        };
        let Some(process) = tree.in_process() else {
            continue;
        };
        if process.node().place() != node::Place::Child {
            continue;
        }
        let own = process.node().bound().known().map(proof::Proven::Bound);
        assert!(
            own.is_some() && tree.bound().is_some() && tree.bound() <= own,
            "{}: the tree's {:?} leaves out the child in process at {own:?}",
            program.name,
            tree.bound()
        );
        assert!(run.shared.bound().is_some(), "{}", program.name);
        held.push(run.shared.bound());
    }

    let tree = run.search.tree().unwrap();
    assert!(
        tree.exhausted(),
        "{}: the level did not end proven",
        program.name
    );
    let optimum = run.shared.value().unwrap();
    for bound in &held {
        assert!(
            *bound <= Some(proof::Proven::Bound(optimum)),
            "{}: {bound:?} above the optimum {optimum}",
            program.name
        );
    }
    held.len()
}

// The 50 × 100 programs are in for the case that matters: there a child in process holds a bound
// below every queued node's, so a tree that left it out would read a higher bound.
#[test]
fn a_node_in_process_past_the_root_keeps_the_bound_below_the_optimum() {
    let held: usize = programs(true).iter().map(past_the_root).sum();

    assert!(held > 0, "no node past the root was left in process");
}

// What the first level took in and did up to its `nodes`-th node, or to its end: the events of its
// state and the counts of nodes, pivots, probes and their pivots, dives and fixings.
fn first_nodes(
    problem: &Arc<problem::MipProblem>,
    probe_budget: work::Units,
    nodes: u64,
) -> (Vec<event::Event>, [u64; 6]) {
    let settings = settings::Settings {
        branching: settings::Branching {
            probe_budget,
            ..settings::Branching::default()
        },
        diving: settings::Diving {
            budget: work::Units::new(0),
            ..settings::Diving::default()
        },
        ..settings::Settings::default()
    };
    let mut run = alone(problem, settings, work::Units::new(u64::MAX / 4));

    while run.shared.domain().ledger().counters().nodes() < nodes {
        if let method::Progress::Finished { .. } = run.advance(1) {
            break;
        }
    }

    let counters = run.shared.domain().ledger().counters();
    (
        run.shared.domain().hook().events(),
        [
            counters.nodes(),
            counters.pivots(),
            counters.probes(),
            counters.probe_pivots(),
            counters.dives(),
            counters.fixings(),
        ],
    )
}

// Probing that yields after every candidate and resumes in the next action chooses as probing
// run whole does: the same probes, the same branchings and so the same tree, node for node. Both
// run under a grain no action reaches, so only the probe budget differs.
#[test]
fn probing_resumed_after_every_candidate_branches_as_probing_run_whole() {
    let mut probed = 0;
    for program in programs(true) {
        let resumed = first_nodes(&program.problem, work::Units::new(1), 40);
        let whole = first_nodes(&program.problem, work::Units::new(u64::MAX / 4), 40);

        assert_eq!(resumed, whole, "{}", program.name);
        probed += resumed.1[2];
    }

    assert!(probed > 0, "no node was probed");
}

// Runs the first level a slice of one unit at a time, so every slice is one action, without dives
// so the root stays fractional, and with a probe budget of one unit so probing yields after every
// candidate. Each slice that ends while the root is probing must leave the root open: no bound
// above the root's raised and the level not finished; and each action of the root's probing
// probes one candidate's two children at most. Returns how many slices ended so, and the yields
// counted, which are among them: the slice that reaches the root's optimum ends in its probing
// without a yield.
fn root_probing(problem: &Arc<problem::MipProblem>) -> (u64, u64) {
    let settings = settings::Settings {
        branching: settings::Branching {
            probe_budget: work::Units::new(1),
            ..settings::Branching::default()
        },
        diving: settings::Diving {
            budget: work::Units::new(0),
            ..settings::Diving::default()
        },
        ..settings::Settings::default()
    };
    let mut run = alone(problem, settings, grain());
    let mut ended = 0;

    for _ in 0..100_000 {
        let probing = run
            .search
            .tree()
            .and_then(|tree| tree.in_process())
            .is_some_and(|process| matches!(process.phase(), process::Phase::Probing(_)));
        let probes = run.shared.domain().ledger().counters().probes();
        let progress = run.advance(1);
        if probing {
            let probed = run.shared.domain().ledger().counters().probes() - probes;
            assert!(probed <= 2, "{probed} probes in one action");
        }
        let process = run.search.tree().and_then(|tree| tree.in_process());
        let Some(process) = process else {
            if ended > 0 || matches!(progress, method::Progress::Finished { .. }) {
                break;
            }
            continue;
        };
        if process.node().place() != node::Place::Root {
            break;
        }
        if let process::Phase::Probing(_) = process.phase() {
            ended += 1;
            let root = process.node().bound().known().unwrap();
            assert!(
                matches!(progress, method::Progress::Working { .. }),
                "{progress:?}"
            );
            assert!(
                run.shared.bound() <= Some(proof::Proven::Bound(root)),
                "{:?} above the root's {root}",
                run.shared.bound()
            );
            assert!(!run.search.tree().unwrap().stalled());
        }
    }

    (
        ended,
        run.shared.domain().ledger().counters().probe_yields(),
    )
}

#[test]
fn a_slice_that_ends_in_the_roots_probing_leaves_the_root_open() {
    let runs: Vec<(String, (u64, u64))> = programs(true)
        .into_iter()
        .map(|program| (program.name, root_probing(&program.problem)))
        .collect();

    for (name, (ended, yields)) in &runs {
        assert!(yields <= ended, "{name}: {ended} slices, {yields} yields");
    }
    let yields: u64 = runs.iter().map(|(_, (_, yields))| yields).sum();
    assert!(yields > 0, "{runs:?}");
}

// Runs the first level in slices of the calibrated size, with a probe budget of one unit so every
// action of probing yields after one candidate, until the level finishes or for at most `slices`
// slices: a yield ends its slice, so no slice yields twice, though a slice holds many actions
// otherwise. Returns the yields.
fn yields(problem: &Arc<problem::MipProblem>, slices: usize) -> u64 {
    let settings = settings::Settings {
        branching: settings::Branching {
            probe_budget: work::Units::new(1),
            ..settings::Branching::default()
        },
        diving: settings::Diving {
            budget: work::Units::new(0),
            ..settings::Diving::default()
        },
        ..settings::Settings::default()
    };
    let slice = milp_search::settings::Settings::default().slice.get();
    let mut run = alone(problem, settings, grain());

    for _ in 0..slices {
        let before = run.shared.domain().ledger().counters().probe_yields();
        let progress = run.advance(slice);
        let yielded = run.shared.domain().ledger().counters().probe_yields() - before;
        assert!(yielded <= 1, "{yielded} yields in one slice");
        if matches!(progress, method::Progress::Finished { .. }) {
            break;
        }
    }

    run.shared.domain().ledger().counters().probe_yields()
}

#[test]
fn a_yield_ends_its_slice() {
    let yields: u64 = programs(true)
        .iter()
        .map(|program| yields(&program.problem, 200))
        .sum();

    assert!(yields > 0);
}
