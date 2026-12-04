// The learning as it reads by default, a strong-branch child's proof left unread and the objective
// read at the last level alone, against the reading in full on the same programs.

use milp_core::cut::families;
use milp_core::cut::pool;
use milp_core::space::record;
use milp_core::testing::mixed;
use milp_search::conflict;
use milp_search::tree::settings;

use crate::{Summed, run, stepped, tiered};

const STRONG: [record::Site; 4] = [
    record::Site::StrongInfeasible,
    record::Site::StrongCutoff,
    record::Site::StrongEmpty,
    record::Site::StrongBoth,
];

// Every answer the enumeration's and every committed row holding where its validity says, on the
// one- to three-level programs and on the capped two-level ones, under the default reading.
#[test]
fn the_default_reading_answers_as_enumeration_and_every_row_it_learns_holds() {
    let sum = crate::sweep(settings::Plunging::Rule, &crate::narrow);
    // Automatic reliability branching and root rounding dives solve tiny unclassed `Mixed`
    // programs without standalone node-LP Farkas closings under `Children::Skipped`, while
    // `stepped` below exercises node-LP conflict learning and cross-level survival.
    assert!(sum.objective > 0 && sum.bounded > 0, "{sum:?}");

    let stepped = crate::stepped(settings::Plunging::Rule, &crate::narrow);
    assert!(
        stepped.every > 0 && stepped.survived > 0 && stepped.analysed > 0 && stepped.swept > 0,
        "{stepped:?}"
    );
}

// The rows on, the objective off, with a strong-branch child's proof read or not.
fn rows(children: conflict::Children) -> conflict::Settings {
    conflict::Settings {
        proofs: conflict::Switch::On,
        children,
        ..conflict::Settings::default()
    }
}

// The proofs that close strong-branch children in a solve.
fn struck(solved: &run::Solved) -> u64 {
    STRONG
        .iter()
        .map(|site| solved.closed.get(site).copied().unwrap_or(0))
        .sum()
}

// The two readings part only where a strong-branch child closes or a level a later one follows
// reads its objective: with no child closed the rows alone learn and spend the same either way,
// and with the objective alone no earlier level of the default reading reads it, while a
// one-level program reads it the same either way. On the capped two-level programs, whose
// children close, leaving a child's proof unread gives the same answers from fewer analyses
// and fewer capped rows.
#[test]
fn the_default_reading_skips_only_a_childs_proof_and_an_earlier_levels_objective() {
    let (mut childless, mut children, mut earlier) = (0, 0, 0);
    for seed in 0..crate::SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let run = run::Run::new(mixed.clone(), settings::Plunging::Rule, families::Mode::On);
        let read = run.clone().learning(rows(conflict::Children::Read)).solve();
        let skipped = run
            .clone()
            .learning(rows(conflict::Children::Skipped))
            .solve();
        assert_eq!(skipped.values, read.values, "seed {seed}: {mixed:?}");
        match struck(&read) {
            0 => {
                childless += 1;
                assert_eq!(
                    (
                        &skipped.values,
                        skipped.learnt.len(),
                        skipped.tally.analysed(),
                        skipped.tally.conflicted()
                    ),
                    (
                        &read.values,
                        read.learnt.len(),
                        read.tally.analysed(),
                        read.tally.conflicted()
                    ),
                    "seed {seed}: {mixed:?}"
                );
            }
            _ => children += 1,
        }

        let objective = |levels: conflict::Levels| conflict::Settings {
            objective: conflict::Switch::On,
            levels,
            ..conflict::Settings::default()
        };
        let every = run
            .clone()
            .learning(objective(conflict::Levels::Every))
            .solve();
        let last = run.learning(objective(conflict::Levels::Last)).solve();
        assert_eq!(last.values, every.values, "seed {seed}: {mixed:?}");
        let count = last.objective.len();
        assert!(
            last.objective
                .iter()
                .take(count.saturating_sub(1))
                .all(|&read| read == 0),
            "seed {seed}: {:?}",
            last.objective
        );
        match count {
            1 => assert_eq!(last.objective, every.objective, "seed {seed}: {mixed:?}"),
            _ => earlier += u64::from(every.objective.first().is_some_and(|&read| read > 0)),
        }
    }

    assert!(
        childless > 0 && earlier > 0,
        "{childless} programs with no child closed, {children} with, {earlier} reading an \
         earlier level's objective in full"
    );

    let (mut closing, mut read, mut skipped) = (0_u64, Summed::default(), Summed::default());
    for seed in 0..crate::TIERED {
        let Some(tiered) = tiered::Tiered::draw(seed) else {
            continue;
        };
        let solve = |children: conflict::Children| {
            stepped::Stepped::new(
                tiered.clone(),
                settings::Plunging::Rule,
                families::Mode::On,
                rows(children),
            )
            .solve()
        };
        let (full, narrow) = (
            solve(conflict::Children::Read),
            solve(conflict::Children::Skipped),
        );
        assert_eq!(narrow.values, full.values, "seed {seed}: {tiered:?}");
        closing += u64::from(struck(&full) > 0);
        for (solved, sum) in [(&full, &mut read), (&narrow, &mut skipped)] {
            sum.analysed += solved.tally.analysed();
            sum.capped += solved
                .learnt
                .iter()
                .filter(|learnt| {
                    matches!(
                        learnt.conflict.proof(),
                        pool::Proof::Farkas { cap: Some(_), .. }
                    )
                })
                .count() as u64;
        }
    }

    assert!(closing > 0, "no capped two-level program closes a child");
    assert!(
        skipped.analysed < read.analysed && skipped.capped < read.capped,
        "{closing} programs closing a child; read in full {read:?}, a child's proof unread \
         {skipped:?}"
    );
}
