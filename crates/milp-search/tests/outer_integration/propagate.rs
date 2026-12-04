// The core solve with the store's propagators on, on tiny mixed programs of one to three levels
// against enumeration with the exact engine completing each integer assignment: every answer
// the enumeration's with the implications, the cliques and both read, over the boxes of every
// level alone and with each level's own pass, under the plunge rule and with plunging forced on
// and off, with cuts and with what the search learns from closed nodes on and off, from the
// programs' own start and from their worst point, where each level opens capped; and each of
// those again with every node's row sweep cut off before its first row, so that the store is what
// deduces at the nodes: there its readings give bounds and close nodes in every sweep. Every
// bound the shared state lists for every level holds at every point that meets the rows and the
// limits held. A shared bound does not say who fixed it, so the bounds the store shares, for
// every level and for one, are counted and checked against enumeration where nothing else fixes
// (`brute.rs`). A store left for each level's tree answers as one built at the level's begin
// (`built.rs`). Debug builds check at every node that every reading re-derives from its record's
// row side.

mod brute;
mod built;
mod checker;
#[path = "../conflict/domain.rs"]
mod domain;
mod named;
use super::trail::oracle;
mod run;
mod seam;

use milp_core::control::work;
use milp_core::cut::families;
use milp_core::space::{record, validity};
use milp_core::testing::{enumerator, mixed};
use milp_search::conflict;
use milp_search::tree::propagate;
use milp_search::tree::settings;

const SEEDS: u64 = 2000;

// The grain the suite runs at, and none: with no grain a node's row sweep stops before its first
// row, and the rows reach the node through its LP alone.
pub const GRAINS: [work::Units; 2] = [work::Units::new(10_000), work::Units::new(0)];

pub fn propagating(
    implications: propagate::Switch,
    cliques: propagate::Switch,
    level: propagate::Mode,
) -> propagate::Settings {
    propagate::Settings {
        implications,
        cliques,
        level,
        ..propagate::Settings::default()
    }
}

// What a sweep saw, summed over its programs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Summed {
    pub stored: u64,
    pub given: u64,
    pub emptied: u64,
    pub every: u64,
    pub level: u64,
}

// A solve's shared fixings read: one of every level holds at every point that meets the rows
// and the limits held when its level ended.
pub fn read(mixed: &mixed::Mixed, solved: &run::Solved, sum: &mut Summed) {
    let checker = checker::Checker::new(mixed);
    for (held, fixings) in &solved.fixings {
        for fixing in fixings {
            match fixing.validity().reach() {
                validity::Reach::AllLevels => {
                    sum.every += 1;
                    assert_eq!(
                        checker.outside(fixing.change(), held),
                        None,
                        "{fixing:?} within {held:?}: {mixed:?}"
                    );
                }
                validity::Reach::Level(_) | validity::Reach::After(_) => sum.level += 1,
            }
        }
    }
    sum.stored += solved.tally.stored();
    sum.given += solved.tally.given();
    sum.emptied += solved
        .closed
        .get(&record::Site::StoreEmpty)
        .copied()
        .unwrap_or(0);
}

fn sweep(plunging: settings::Plunging) -> Summed {
    let on = propagate::Switch::On;
    let off = propagate::Switch::Off;
    let mut sum = Summed::default();
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        let worst = checker::Checker::new(&mixed).worst();
        for (implications, cliques, level, cuts, learnt, started) in [
            (
                on,
                on,
                propagate::Mode::AllLevels,
                families::Mode::On,
                conflict::Switch::On,
                false,
            ),
            (
                on,
                on,
                propagate::Mode::AllLevels,
                families::Mode::Off,
                conflict::Switch::Off,
                true,
            ),
            (
                on,
                on,
                propagate::Mode::Level,
                families::Mode::On,
                conflict::Switch::On,
                true,
            ),
            (
                on,
                on,
                propagate::Mode::Level,
                families::Mode::Off,
                conflict::Switch::Off,
                false,
            ),
            (
                on,
                off,
                propagate::Mode::AllLevels,
                families::Mode::Off,
                conflict::Switch::On,
                true,
            ),
            (
                off,
                on,
                propagate::Mode::Level,
                families::Mode::On,
                conflict::Switch::Off,
                true,
            ),
        ] {
            let run = run::Run::new(mixed.clone(), propagating(implications, cliques, level))
                .plunging(plunging)
                .cuts(cuts)
                .learning(learnt);
            for grain in GRAINS {
                let run = run.clone().grain(grain);
                let solved = match (started, &worst) {
                    (true, Some(worst)) => run.started(worst.clone()).solve(),
                    _ => run.solve(),
                };
                assert_eq!(
                    solved.values, best,
                    "seed {seed} under {plunging:?}, implications {implications:?}, cliques \
                     {cliques:?}, {level:?}, cuts {cuts:?}, learning {learnt:?}, started \
                     {started}, grain {grain:?}: {mixed:?}"
                );
                read(&mixed, &solved, &mut sum);
            }
        }
    }

    sum
}

#[test]
fn the_store_read_at_nodes_answers_as_enumeration_under_the_plunge_rule() {
    let sum = sweep(settings::Plunging::Rule);

    assert!(
        sum.stored > 0 && sum.given > 0 && sum.emptied > 0,
        "{sum:?}"
    );
}

#[test]
fn the_store_read_at_nodes_answers_as_enumeration_with_plunging_forced_on() {
    let sum = sweep(settings::Plunging::Always);

    assert!(
        sum.stored > 0 && sum.given > 0 && sum.emptied > 0,
        "{sum:?}"
    );
}

#[test]
fn the_store_read_at_nodes_answers_as_enumeration_with_plunging_forced_off() {
    let sum = sweep(settings::Plunging::Never);

    assert!(
        sum.stored > 0 && sum.given > 0 && sum.emptied > 0,
        "{sum:?}"
    );
}

// With both propagators off no store is built and nothing is read or closed by one, whatever
// the mode says; and the answers are the enumeration's.
#[test]
fn with_both_propagators_off_nothing_is_stored_or_read() {
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        for level in [propagate::Mode::AllLevels, propagate::Mode::Level] {
            let solved = run::Run::new(
                mixed.clone(),
                propagating(propagate::Switch::Off, propagate::Switch::Off, level),
            )
            .solve();
            let mut sum = Summed::default();
            read(&mixed, &solved, &mut sum);

            assert_eq!(solved.values, best, "seed {seed}: {mixed:?}");
            assert_eq!(
                (sum.stored, sum.given, sum.emptied, sum.every),
                (0, 0, 0, 0),
                "seed {seed}"
            );
        }
    }
}
