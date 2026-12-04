// The core solve on small integer programs with cut rounds at the nodes whose bound is the tree's
// least: the answer is the best point, as trying every point of the boxes finds it, proven as
// the default search proves it, every bound proved on the way holds at it, and with node
// separation off the search runs exactly as by default. With the tableau family on, the same
// under its node arms, its cutoff scope and its replayed commit, and the replayed commit runs
// exactly as the trusted one, and the cutoff scope, which bears on a level's root alone, leaves
// the node rounds as they run under the level scope.

use super::progress::{domain, instance, oracle};
mod run;

use milp_core::cut;
use milp_core::cut::families;
use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::cut::settings::{self, node};

const SEEDS: u64 = 600;

fn separating(stall_rounds: u64) -> settings::Settings {
    settings::Settings {
        node: node::Node {
            separation: node::Separation::On,
            stall_rounds,
            ..node::Node::default()
        },
        ..settings::Settings::default()
    }
}

// Node rounds append rows on some instances and every answer stays the best point, under one
// stall round and three; the default runs as with every node setting at its first value.
#[test]
fn node_rounds_keep_the_best_point() {
    let mut cut = 0;
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        let default = run::Solved::run(&instance, settings::Settings::default());
        assert_eq!(default.value, best, "seed {seed}: {instance:?}");
        assert!(default.sound(best), "seed {seed}: {:?}", default.proved);
        for stall_rounds in [1, 3] {
            let ours = run::Solved::run(&instance, separating(stall_rounds));
            assert_eq!(
                ours.value, best,
                "seed {seed}, {stall_rounds}: {instance:?}"
            );
            assert!(
                ours.sound(best),
                "seed {seed}, {stall_rounds}: {:?} past {best:?}",
                ours.proved
            );
            assert_eq!(
                ours.closed(),
                default.closed(),
                "seed {seed}, {stall_rounds}"
            );
            cut += usize::from(ours.appended > default.appended);
        }
        let off = run::Solved::run(
            &instance,
            settings::Settings {
                node: node::Node {
                    stall_rounds: 3,
                    ..node::Node::default()
                },
                ..settings::Settings::default()
            },
        );
        assert_eq!(off.events, default.events, "seed {seed}");
        assert_eq!(off.spent, default.spent, "seed {seed}");
    }

    assert!(cut > 30, "{cut} runs appended rows at nodes");
}

// The tableau family at the nodes, over the level's boxes and over the node's: every answer
// stays the best point, proven as with the family at the root alone, and every bound proved on
// the way holds at it. Each arm runs otherwise than the family at the root alone on some
// instances. Replaying every tableau cut from its trace before the pool records it drops none
// and runs exactly as without the replay. The cutoff scope bears on a level's root alone, where
// these runs have no incumbent, so with it the node rounds run exactly as under the level scope.
#[test]
fn tableau_rows_at_nodes_keep_the_best_point() {
    let families = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    let trusted = milp_core::cut::gomory::settings::Settings::default();
    let replayed = milp_core::cut::gomory::settings::Settings {
        commit: gomory_settings::Commit::Replayed,
        ..trusted
    };
    let cutoff = milp_core::cut::gomory::settings::Settings {
        scope: gomory_settings::Scope::Cutoff,
        ..replayed
    };
    let at_nodes = |gomory: node::Gomory| settings::Settings {
        node: node::Node {
            gomory,
            ..separating(1).node
        },
        ..settings::Settings::default()
    };
    let arms = [
        ("global", trusted, at_nodes(node::Gomory::Global)),
        ("local", trusted, at_nodes(node::Gomory::Local)),
        ("global replayed", replayed, at_nodes(node::Gomory::Global)),
        ("cutoff local", cutoff, at_nodes(node::Gomory::Local)),
    ];
    let mut more = [0; 4];
    let mut runs = Vec::with_capacity(arms.len());
    for seed in 0..SEEDS {
        runs.clear();
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        let root = run::Solved::run_with(&instance, (families, trusted), separating(1));
        assert_eq!(root.value, best, "seed {seed}: {instance:?}");
        assert!(root.sound(best), "seed {seed}: {:?}", root.proved);
        let checked = run::Solved::run_with(&instance, (families, replayed), separating(1));
        assert_eq!(checked.events, root.events, "seed {seed}");
        assert_eq!(checked.spent, root.spent, "seed {seed}");
        for ((name, tableau, cuts), more) in arms.iter().zip(&mut more) {
            let ours = run::Solved::run_with(&instance, (families, *tableau), *cuts);
            assert_eq!(ours.value, best, "seed {seed}, {name}: {instance:?}");
            assert!(
                ours.sound(best),
                "seed {seed}, {name}: {:?} past {best:?}",
                ours.proved
            );
            assert_eq!(ours.closed(), root.closed(), "seed {seed}, {name}");
            *more += usize::from(ours.events != root.events);
            runs.push(ours);
        }
        let [_, local, _, cutoff] = runs.as_slice() else {
            panic!("four arms");
        };
        assert_eq!(cutoff.events, local.events, "seed {seed}");
        assert_eq!(cutoff.spent, local.spent, "seed {seed}");
    }

    assert!(more.iter().all(|more| *more > 0), "{more:?}");
}
