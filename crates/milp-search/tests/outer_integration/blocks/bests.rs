use milp_core::lp::structure::split;
use milp_core::model::{column, level};
use milp_core::testing::rng;
use milp_search::member::blocks::{self, bests};

use super::instance;
use super::routed;

// What the class values came to over the draws.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    calls: u64,
    classes: u64,
    best: u64,
    unsolved: u64,
    infeasible: u64,
    split: u64,
    capped: u64,
}

impl Counts {
    fn add(self, other: Counts) -> Counts {
        Counts {
            calls: self.calls + other.calls,
            classes: self.classes + other.classes,
            best: self.best + other.best,
            unsolved: self.unsolved + other.unsolved,
            infeasible: self.infeasible + other.infeasible,
            split: self.split + other.split,
            capped: self.capped + other.capped,
        }
    }
}

fn whole() -> blocks::Settings {
    blocks::Settings {
        columns: u64::MAX,
        nodes: u64::MAX,
        entries: u64::MAX,
        ..blocks::Settings::default()
    }
}

// Settings whose nodes and entries the reading as a whole may spend, a few of each.
fn tight(rng: &mut rng::Rng) -> blocks::Settings {
    blocks::Settings {
        nodes: rng.range(2, 12),
        entries: rng.range(1, 256),
        ..whole()
    }
}

// Under caps on the whole reading's nodes and entries, a class is solved at the value it has with
// none, or not solved; a problem with no point is infeasible or leaves a class not solved; and the
// enumerations, each a prefix of their uncapped search or skipped, read no more than they did
// uncapped.
fn capped(whole: &bests::Bests, tight: &bests::Bests, context: &str, counts: &mut Counts) {
    assert!(
        tight.searched() <= whole.searched(),
        "{context}: capped read more"
    );
    match (whole.verdict(), tight.verdict()) {
        (bests::Verdict::Unsolved, bests::Verdict::Unsolved)
        | (bests::Verdict::Infeasible, bests::Verdict::Infeasible) => {}
        (bests::Verdict::Infeasible, bests::Verdict::Solved(values)) => {
            assert!(
                values.contains(&bests::Value::Unsolved),
                "{context}: capped solved every class of a problem with no point"
            );
            counts.capped += 1;
        }
        (bests::Verdict::Solved(found), bests::Verdict::Solved(values)) => {
            for (found, value) in found.iter().zip(values) {
                match value {
                    bests::Value::Best(_) => assert_eq!(found, value, "{context}"),
                    bests::Value::Unsolved => {
                        if *found != bests::Value::Unsolved {
                            counts.capped += 1;
                        }
                    }
                }
            }
        }
        (found, value) => panic!("{context}: {found:?} uncapped, {value:?} capped"),
    }
}

// Every prefix of the program's levels, with no cap and with a few columns capped at a drawn
// value, now and then one below its box: each class's values against the least, level by level,
// of its own share of each level over every point of the boxes that meets every row and record
// within the caps; infeasible exactly when no such point is.
fn check(instance: &instance::Instance, seed: u64) -> Counts {
    let mut counts = Counts::default();
    let problem = instance.problem();
    let classes = split::Split::new(&problem, split::Leave::Every);
    let points: Vec<Vec<i64>> = instance
        .points()
        .into_iter()
        .filter(|values| instance.meets(values))
        .collect();
    let mut rng = rng::Rng::new(seed, 0xBE57);
    let width = instance.boxes.len();
    let drawn: Vec<(usize, i64)> = (0..rng.range(1, 3))
        .map(|_| {
            let at = rng.range(0, width as u64 - 1) as usize;
            let (lower, upper) = *instance.boxes.get(at).unwrap();
            let cap = lower - 1 + rng.range(0, (upper - lower + 1) as u64) as i64;
            (at, cap)
        })
        .collect();
    for caps in [Vec::new(), drawn] {
        let kept: Vec<&Vec<i64>> = points
            .iter()
            .filter(|values| {
                caps.iter()
                    .all(|(at, cap)| *values.get(*at).unwrap() <= *cap)
            })
            .collect();
        let capped: Vec<(column::Id, i128)> = caps
            .iter()
            .map(|(at, cap)| (column::Id::new(*at as u32), i128::from(*cap)))
            .collect();
        for count in 1..=instance.levels.len() {
            let levels: Vec<level::Id> = (0..count).map(|at| level::Id::new(at as u32)).collect();
            let found = bests::Bests::new(&problem, &levels, &capped, &whole()).unwrap();
            counts.calls += 1;
            let context = format!("seed {seed} levels {count} caps {caps:?}");
            let settings = tight(&mut rng);
            let bounded = bests::Bests::new(&problem, &levels, &capped, &settings).unwrap();
            self::capped(
                &found,
                &bounded,
                &format!("{context} {settings:?}"),
                &mut counts,
            );
            match found.verdict() {
                bests::Verdict::Infeasible => {
                    assert!(kept.is_empty(), "{context}: infeasible with a point");
                    counts.infeasible += 1;
                }
                bests::Verdict::Unsolved => counts.unsolved += 1,
                bests::Verdict::Solved(values) => {
                    assert!(!kept.is_empty(), "{context}: solved with no point");
                    assert_eq!(values.len(), classes.classes().len(), "{context}");
                    if classes.classes().len() > 1 {
                        counts.split += 1;
                    }
                    for (slot, (class, value)) in classes.classes().iter().zip(values).enumerate() {
                        counts.classes += 1;
                        let share = |values: &Vec<i64>| -> Vec<i128> {
                            instance
                                .levels
                                .iter()
                                .take(count)
                                .map(|terms| {
                                    terms
                                        .iter()
                                        .filter(|(column, _)| {
                                            class
                                                .columns()
                                                .contains(&column::Id::new(*column as u32))
                                        })
                                        .map(|(column, c)| {
                                            i128::from(*c)
                                                * i128::from(*values.get(*column).unwrap())
                                        })
                                        .sum()
                                })
                                .collect()
                        };
                        let least = kept.iter().map(|values| share(values)).min().unwrap();
                        match value {
                            bests::Value::Best(found) => {
                                assert_eq!(found, &least, "{context} class {slot}");
                                counts.best += 1;
                            }
                            bests::Value::Unsolved => counts.unsolved += 1,
                        }
                    }
                }
            }
        }
    }

    counts
}

// On the drawn programs and the covering programs of parts and routes, each class's best over
// every prefix of the levels, with and without caps, is the least its own share takes level by
// level over every point that meets the rows; most classes are solved, some draws split into
// several classes, and a cap below a column's box is infeasible; under a few nodes and entries
// for the whole reading a class is solved at that same value or not at all, and some are not.
#[test]
fn each_class_best_is_its_least_share_level_by_level() {
    let drawn = (0..super::SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&instance::Instance::draw(seed), seed))
    });
    let routed = (0..super::SEEDS).fold(Counts::default(), |counts, seed| {
        counts.add(check(&routed::Routed::draw(seed), seed))
    });
    eprintln!("drawn {drawn:?} routed {routed:?}");

    for counts in [drawn, routed] {
        assert!(counts.best * 2 > counts.classes, "{counts:?}");
        assert!(counts.infeasible > 0, "{counts:?}");
        assert!(counts.capped > 0, "{counts:?}");
    }
    assert!(routed.split > 0, "{routed:?}");
}
