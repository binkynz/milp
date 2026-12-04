#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// The core solve learning from the nodes it closes, on tiny mixed programs of one to three levels
// against enumeration with the exact engine completing each integer assignment: every answer
// the enumeration's, and every row the pool's conflict section commits holding at every point
// its validity claims, a row of every level at every point that meets the rows and the limits
// held, a row of one level at those within the cutoff or the cap it read; no row of a level left
// after that level's hold, and the rows of every level kept; under the plunge rule and with
// plunging forced on and off, with cuts on and off; and the default reading, which leaves a
// strong-branch child's proof unread and reads the objective at the last level alone, against
// the reading in full.

#[path = "../outer_integration/shadow/capping.rs"]
mod capping;
mod checker;
#[expect(dead_code, reason = "the shadow suite's fixture, read here in part")]
#[path = "../outer_integration/shadow/cutoff.rs"]
mod cutoff;
mod direct;
mod domain;
#[expect(dead_code, reason = "the shadow suite's fixture, read here in part")]
#[path = "../outer_integration/shadow/instance.rs"]
mod instance;
mod learnt;
mod named;
mod narrow;
#[expect(dead_code, reason = "the trail suite's oracle, read here in part")]
#[path = "../outer_integration/trail/oracle.rs"]
mod oracle;
#[path = "../outer_integration/shadow/ranking.rs"]
mod ranking;
mod run;
#[path = "../outer_integration/shadow/domain.rs"]
mod shadowed;
mod stepped;
#[path = "../outer_integration/shadow/tiered.rs"]
mod tiered;
mod uncapped;

use milp_core::cut::families;
use milp_core::cut::pool;
use milp_core::cut::record as cut_record;
use milp_core::model::level;
use milp_core::space::{record, validity};
use milp_core::testing::{enumerator, mixed};
use milp_search::conflict;
use milp_search::tree::settings;

const SEEDS: u64 = 2000;
const TIERED: u64 = 1000;

// What a sweep saw, summed over its programs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Summed {
    pub rows: u64,
    pub every: u64,
    pub earlier: u64,
    pub last: u64,
    pub capped: u64,
    pub leaning: u64,
    pub tied: u64,
    pub survived: u64,
    pub emptied: u64,
    pub bounded: u64,
    pub analysed: u64,
    pub swept: u64,
    pub objective: u64,
}

// The rows on, with the objective as given, read in full: every closing's proof, a strong-branch
// child's too, and the objective at every level.
fn wide(objective: conflict::Switch) -> conflict::Settings {
    conflict::Settings {
        proofs: conflict::Switch::On,
        objective,
        children: conflict::Children::Read,
        levels: conflict::Levels::Every,
        ..conflict::Settings::default()
    }
}

// The rows on, with the objective as given, as the learning reads them by default.
fn narrow(objective: conflict::Switch) -> conflict::Settings {
    conflict::Settings {
        proofs: conflict::Switch::On,
        objective,
        ..conflict::Settings::default()
    }
}

// One program solved with learning on: its answer the enumeration's, every committed row checked
// by brute force where its validity says, and every hold's leftovers within the level that
// begins.
pub fn checked(mixed: &mixed::Mixed, solved: &run::Solved, sum: &mut Summed) {
    let checker = checker::Checker::new(mixed);
    let last = mixed.objectives.len() - 1;

    read(
        last,
        &|learned, limits| checker.broken(learned, limits),
        solved,
        sum,
    );
}

// The same for any program whose points `broken` tries: a point that breaks the row given within
// the limits given on its levels' values, if any.
pub fn read(
    last: usize,
    broken: &dyn Fn(&cut_record::Conflict, &[(usize, i128)]) -> Option<Vec<i64>>,
    solved: &run::Solved,
    sum: &mut Summed,
) {
    for learnt in &solved.learnt {
        let validity = learnt.conflict.validity();
        assert_eq!(validity.region(), validity::Region::Global, "{learnt:?}");
        sum.rows += 1;
        let limits = match (validity.reach(), learnt.conflict.proof()) {
            (validity::Reach::AllLevels, pool::Proof::Farkas { cap: None, .. }) => {
                sum.every += 1;
                // A row that fails once the held limits are let go read a held level's row.
                if learnt.place > 0 && broken(&learnt.conflict, &[]).is_some() {
                    sum.leaning += 1;
                }
                learnt.held.clone()
            }
            (validity::Reach::Level(level), pool::Proof::Farkas { cap: Some(_), .. }) => {
                assert_eq!(level.slot(), learnt.place, "{learnt:?}");
                sum.capped += 1;
                // The cap is put once, when the level opens, at the incumbent's value then: the
                // row is read at every point within that, not only those within the level's end.
                let cap = learnt.cap.expect("a capped level opens under an incumbent");
                assert!(learnt.value.is_some_and(|value| value <= cap), "{learnt:?}");
                [learnt.held.clone(), vec![(learnt.place, cap)]].concat()
            }
            (
                validity::Reach::Level(level),
                pool::Proof::Cutoff {
                    level: of, bound, ..
                },
            ) => {
                assert_eq!((level.slot(), of.slot()), (learnt.place, learnt.place));
                match learnt.place == last {
                    true => sum.last += 1,
                    false => {
                        sum.earlier += 1;
                        // An earlier level's cutoff row can cut off a point of the rows and
                        // the held limits: it must never be read as a row of every level.
                        if broken(&learnt.conflict, &learnt.held).is_some() {
                            sum.tied += 1;
                        }
                    }
                }
                [
                    learnt.held.clone(),
                    vec![(learnt.place, i128::from(*bound))],
                ]
                .concat()
            }
            other => panic!("a validity its proof does not give: {other:?} of {learnt:?}"),
        };
        let found = broken(&learnt.conflict, &limits);
        assert_eq!(found, None, "{learnt:?} within {limits:?}");
    }

    for (place, left) in solved.holds.iter().enumerate() {
        for kept in left {
            match kept.validity().reach() {
                validity::Reach::AllLevels => sum.survived += u64::from(place > 0),
                validity::Reach::Level(level) => {
                    assert_eq!(level.slot(), place, "{kept:?} left at level {place}");
                    panic!("no row of a level is learned before the level begins: {kept:?}");
                }
                validity::Reach::After(_) => panic!("no row is learned from a hold yet: {kept:?}"),
            }
        }
    }
    let count = |site: record::Site| solved.closed.get(&site).copied().unwrap_or(0);
    sum.emptied += count(record::Site::ConflictEmpty);
    sum.bounded += count(record::Site::ObjectiveEmpty);
    sum.analysed += solved.tally.analysed();
    sum.swept += solved.tally.conflicted();
    sum.objective += solved.tally.objective_read();
}

fn sweep(
    plunging: settings::Plunging,
    learn: &dyn Fn(conflict::Switch) -> conflict::Settings,
) -> Summed {
    let mut sum = Summed::default();
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        let worst = checker::Checker::new(&mixed).worst();
        for (cuts, objective, started) in [
            (families::Mode::On, conflict::Switch::On, false),
            (families::Mode::Off, conflict::Switch::On, true),
            (families::Mode::On, conflict::Switch::Off, true),
            (families::Mode::Off, conflict::Switch::Off, false),
            (families::Mode::Off, conflict::Switch::Off, true),
        ] {
            let run = run::Run::new(mixed.clone(), plunging, cuts).learning(learn(objective));
            // From the worst point the level opens under an incumbent: its cap and cutoff are
            // in force from the root.
            let solved = match (started, &worst) {
                (true, Some(worst)) => run.started(worst.clone()).solve(),
                _ => run.solve(),
            };
            assert_eq!(
                solved.values, best,
                "seed {seed} under {plunging:?}, cuts {cuts:?}, objective {objective:?}, \
                 started {started}: {mixed:?}"
            );
            checked(&mixed, &solved, &mut sum);
        }
    }

    sum
}

// Two-level pure integer programs from their worst point, each level opening capped: the answer
// the least value vector over every point of the boxes, and every committed row read at those
// points.
fn stepped(
    plunging: settings::Plunging,
    learn: &dyn Fn(conflict::Switch) -> conflict::Settings,
) -> Summed {
    let mut sum = Summed::default();
    for seed in 0..TIERED {
        let Some(tiered) = tiered::Tiered::draw(seed) else {
            continue;
        };
        let points: Vec<(Vec<i64>, [i128; 2])> = tiered
            .points()
            .into_iter()
            .filter(|point| tiered.meets(point))
            .map(|point| {
                let values = [0, 1].map(|slot| tiered.value(level::Id::new(slot), &point));
                (point.values().to_vec(), values)
            })
            .collect();
        let best = points.iter().map(|(_, values)| values.to_vec()).min();
        let broken = |learned: &cut_record::Conflict, limits: &[(usize, i128)]| {
            points
                .iter()
                .filter(|(_, values)| {
                    limits
                        .iter()
                        .all(|(place, limit)| values.get(*place).unwrap() <= limit)
                })
                .find(|(point, _)| {
                    let activity: i128 = learned
                        .row()
                        .terms()
                        .iter()
                        .map(|(id, a)| i128::from(*a) * i128::from(*point.get(id.slot()).unwrap()))
                        .sum();
                    activity < i128::from(learned.row().lower())
                })
                .map(|(point, _)| point.clone())
        };
        for (cuts, objective, capped) in [
            (families::Mode::On, conflict::Switch::On, true),
            (families::Mode::Off, conflict::Switch::Off, true),
            (families::Mode::On, conflict::Switch::Off, false),
            (families::Mode::Off, conflict::Switch::Off, false),
            (families::Mode::Off, conflict::Switch::On, false),
        ] {
            let stepped = stepped::Stepped::new(tiered.clone(), plunging, cuts, learn(objective));
            let solved = match capped {
                true => stepped.solve(),
                false => stepped.uncapped(),
            };
            assert_eq!(
                solved.values, best,
                "seed {seed} under {plunging:?}, cuts {cuts:?}, objective {objective:?}, \
                 capped {capped}: {tiered:?}"
            );
            read(1, &broken, &solved, &mut sum);
        }
    }

    sum
}

#[test]
fn every_learned_row_holds_where_its_validity_says_under_the_plunge_rule() {
    let sum = sweep(settings::Plunging::Rule, &wide);
    let stepped = stepped(settings::Plunging::Rule, &wide);

    assert!(
        sum.every > 0 && sum.leaning > 0 && sum.survived > 0,
        "{sum:?}"
    );
    assert!(
        sum.analysed > 0 && sum.swept > 0 && sum.objective > 0,
        "{sum:?}"
    );
    assert!(sum.bounded > 0, "{sum:?}");
    assert!(stepped.every > 0 && stepped.capped > 0, "{stepped:?}");
    assert!(stepped.leaning > 0 && stepped.survived > 0, "{stepped:?}");
    assert!(stepped.emptied > 0 && stepped.bounded > 0, "{stepped:?}");
}

#[test]
fn every_learned_row_holds_where_its_validity_says_with_plunging_forced_on() {
    let sum = sweep(settings::Plunging::Always, &wide);
    let stepped = stepped(settings::Plunging::Always, &wide);

    assert!(sum.every > 0 && sum.survived > 0, "{sum:?}");
    assert!(stepped.every > 0 && stepped.capped > 0, "{stepped:?}");
    assert!(stepped.survived > 0 && stepped.emptied > 0, "{stepped:?}");
}

#[test]
fn every_learned_row_holds_where_its_validity_says_with_plunging_forced_off() {
    let sum = sweep(settings::Plunging::Never, &wide);
    let stepped = stepped(settings::Plunging::Never, &wide);

    assert!(sum.every > 0 && sum.survived > 0, "{sum:?}");
    assert!(stepped.every > 0 && stepped.capped > 0, "{stepped:?}");
    assert!(stepped.survived > 0 && stepped.emptied > 0, "{stepped:?}");
}

// With each part alone the answers are still the enumeration's, the objective's reading closing
// nodes of its own; with both off nothing is learned, read or closed by either.
#[test]
fn each_part_alone_answers_as_enumeration_and_neither_reads_nothing() {
    let part = |proofs: conflict::Switch, objective: conflict::Switch| conflict::Settings {
        proofs,
        objective,
        children: conflict::Children::Read,
        levels: conflict::Levels::Every,
        ..conflict::Settings::default()
    };
    let (mut rows, mut bounded) = (0, 0);
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        let run = run::Run::new(mixed.clone(), settings::Plunging::Rule, families::Mode::On);
        let proofs = run
            .clone()
            .learning(part(conflict::Switch::On, conflict::Switch::Off))
            .solve();
        let objective = run
            .clone()
            .learning(part(conflict::Switch::Off, conflict::Switch::On))
            .solve();
        let neither = run.learning(conflict::Settings::default()).solve();

        assert_eq!(proofs.values, best, "seed {seed}: {mixed:?}");
        assert_eq!(objective.values, best, "seed {seed}: {mixed:?}");
        assert_eq!(neither.values, best, "seed {seed}: {mixed:?}");
        assert_eq!(proofs.tally.objective_read(), 0);
        assert!(objective.learnt.is_empty() && objective.tally.analysed() == 0);
        assert!(neither.learnt.is_empty() && neither.holds.iter().all(Vec::is_empty));
        assert_eq!(
            (
                neither.tally.analysed(),
                neither.tally.conflicted(),
                neither.tally.objective_read()
            ),
            (0, 0, 0)
        );
        let closed = |solved: &run::Solved, site: record::Site| {
            solved.closed.get(&site).copied().unwrap_or(0)
        };
        assert_eq!(closed(&neither, record::Site::ConflictEmpty), 0);
        assert_eq!(closed(&neither, record::Site::ObjectiveEmpty), 0);
        rows += proofs.learnt.len();
        bounded += closed(&objective, record::Site::ObjectiveEmpty);
    }

    assert!(rows > 0 && bounded > 0, "{rows} rows, {bounded} closed");
}
