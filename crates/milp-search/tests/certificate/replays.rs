use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::certificate as core_certificate;
use milp_core::lp::hold;
use milp_core::model::level;
use milp_core::space::hold::HoldLowering as _;
use milp_format::vipr::checker;
use milp_search::certificate::manifest::{lines, writing};
use milp_search::certificate::problem::sides;
use milp_search::certificate::replaying::{certifying, replay};
use milp_search::certificate::{self as outer_cert, problem as stated};

use crate::{capping, mutants};

// The drawn programs a push replays, and the scheduled run's.
const PUSHED: u64 = 60;
const SCHEDULED: u64 = 1_000;

// What the replays came to: the caps the engine put and those the replay reached, the sides it
// adopted by reading, the caps on a side above a thousand by less than a thousandth of it, the
// files checked and the mutants of their replay lines, by kind, each rejected.
#[derive(Debug, Default)]
struct Reached {
    caps: usize,
    reached: usize,
    tally: BTreeMap<&'static str, usize>,
    fine: usize,
    files: usize,
    mutants: BTreeMap<&'static str, usize>,
}

// Each draw's levels after the first, the earlier ones held at their least value plus a slack
// (a wide draw's first level just below its reach), the engine's reading of each hold over the
// problem against the replay over the stated problem: every cap below the stated side is reached
// and stated at the engine's value, the file of the replay's lines is accepted, and every mutant
// of a replay line is rejected.
fn replayed(seeds: std::ops::Range<u64>, tag: &str) -> Reached {
    let mut done = Reached::default();
    for seed in seeds {
        let width = match seed % 3 {
            0 => capping::Width::Wide,
            _ => capping::Width::Small,
        };
        let drawn = capping::Capping::draw(seed, width, &[capping::Held::Row, capping::Held::Line]);
        let Some(mip) = drawn.problem() else {
            continue;
        };
        let mip = Arc::new(mip);
        let engine = hold::Implied::new(Arc::clone(&mip));
        let slack: Vec<i128> = (0..drawn.levels.len())
            .map(|place| match (place, width) {
                (0, capping::Width::Wide) => {
                    i128::from(capping::Capping::WIDE) - 5 - i128::from(seed % 4)
                }
                _ => i128::from(seed % 3),
            })
            .collect();
        for at in 1..drawn.levels.len() {
            let held: Vec<(level::Id, i128)> = (0..at)
                .map(|place| {
                    let id = level::Id::new(place as u32);
                    (
                        id,
                        drawn.least(place) + slack.get(place).copied().unwrap_or(0),
                    )
                })
                .collect();
            let mut caps: BTreeMap<usize, i128> = BTreeMap::new();
            for (id, value) in &held {
                for (column, cap) in engine.hold(*id, *value).unwrap().boxes() {
                    let least = caps.entry(column.slot()).or_insert(*cap);
                    *least = (*least).min(*cap);
                }
            }
            let level = level::Id::new(at as u32);
            let problem = stated::Problem::of(&mip, level, &held).unwrap();
            let moved: Vec<(usize, BigRational)> = caps
                .iter()
                .filter_map(|(column, cap)| {
                    let (_, own) = problem.columns().get(*column)?;
                    let cap = BigRational::from_integer(BigInt::from(*cap));
                    own.as_ref()
                        .is_some_and(|(_, own)| cap < *own)
                        .then_some((*column, cap))
                })
                .collect();
            if moved.is_empty() {
                continue;
            }
            let name = format!("{tag}-{seed}-{at}");
            done = reach(&name, &problem, &moved, done);
        }
    }

    done
}

// One level's replay: reached, stated at each engine value, its file accepted and its mutants
// rejected.
fn reach(
    name: &str,
    problem: &stated::Problem,
    moved: &[(usize, BigRational)],
    mut done: Reached,
) -> Reached {
    let mut sides = sides::Sides::of(problem);
    let first = core_certificate::Line::new(problem.constraints().len() as u64);
    let mut derived = certifying::Certifying::rounded(problem, &mut sides, first);
    let next = core_certificate::Line::new(first.get() + derived.len() as u64);
    let replayed = replay::Replay::new(problem)
        .derive(moved, &mut sides, next, None)
        .unwrap();
    assert_eq!(replayed.unreached(), 0, "{name}: {moved:?}");
    done.caps += moved.len();
    for (column, cap) in moved {
        assert!(
            sides
                .pick(*column, outer_cert::Side::Upper, Some(cap))
                .is_some(),
            "{name}: x{column} not stated at {cap}"
        );
        done.reached += 1;
        let own = problem
            .columns()
            .get(*column)
            .and_then(|(_, own)| own.clone())
            .map(|(_, own)| own)
            .unwrap();
        let thousand = BigRational::from_integer(BigInt::from(1_000));
        if !problem.is_integer(*column) && own > thousand && (&own - cap) * &thousand < own {
            done.fine += 1;
        }
    }
    for (name, count) in replayed.tally() {
        *done.tally.entry(name).or_default() += count;
    }
    let from = derived.len();
    let replayed_lines = replayed.into_derived();
    let parsed = mutants::parse_lines(&replayed_lines);
    assert_eq!(lines::Lines::from_derived(&parsed), replayed_lines);
    derived.extend(parsed);
    let (least, range) = mutants::least(problem, first.get() + derived.len() as u64);
    let range = outer_cert::Claim::Range(Some(range), None);
    let path = kept(name);
    let whole: Vec<outer_cert::Derivation> =
        derived.iter().cloned().chain([least.clone()]).collect();
    writing::Writing::new(problem, &lines::Lines::from_derived(&whole), &range, None)
        .write(&path)
        .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        checker::Checker::new(&text).check(),
        checker::Verdict::Accepted,
        "{name}"
    );
    done.files += 1;
    for (kind, mutant) in mutants::mutants(problem, &derived, from) {
        let path = kept(&format!(
            "{name}-mutant-{kind}-{}",
            done.mutants.values().sum::<usize>()
        ));
        let mutant: Vec<outer_cert::Derivation> =
            mutant.into_iter().chain([least.clone()]).collect();
        writing::Writing::new(problem, &lines::Lines::from_derived(&mutant), &range, None)
            .write(&path)
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            matches!(
                checker::Checker::new(&text).check(),
                checker::Verdict::Rejected(_)
            ),
            "{name}: mutant {kind} accepted"
        );
        *done.mutants.entry(kind).or_default() += 1;
    }

    done
}
// Where a file is written: the test's own directory, or the one `LEVELS_KEPT` names, which a
// measurement then hands to other checkers.
fn kept(name: &str) -> PathBuf {
    let dir = match std::env::var("LEVELS_KEPT") {
        Ok(kept) => Path::new(&kept).join("replay"),
        Err(_) => Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("certificate")
            .join("replay"),
    };
    std::fs::create_dir_all(&dir).unwrap();

    dir.join(format!("{name}.vipr"))
}
fn report(tag: &str, done: &Reached) {
    eprintln!(
        "{tag}: caps {} reached {} by reading {:?}, fine {} files {} mutants {:?}",
        done.caps, done.reached, done.tally, done.fine, done.files, done.mutants
    );
}

fn covered(done: &Reached) {
    for reading in ["line", "joined", "lower", "whole"] {
        assert!(
            done.tally.get(reading).copied().unwrap_or(0) > 0,
            "{reading}: {done:?}"
        );
    }
    assert!(
        done.tally.get("upper").copied().unwrap_or(0) > 0,
        "{done:?}"
    );
    assert!(done.fine > 0, "{done:?}");
    for kind in [
        "doubled-upper",
        "doubled-lower",
        "flipped-upper",
        "flipped-lower",
        "tightened",
        "moved-rnd",
        "dropped",
    ] {
        assert!(
            done.mutants.get(kind).copied().unwrap_or(0) > 0,
            "{kind}: {done:?}"
        );
    }
}

#[test]
fn a_replay_states_every_cap_the_engine_puts_on_a_held_levels_boxes() {
    let done = replayed(0..PUSHED, "pushed");
    report("pushed", &done);
    assert_eq!(done.reached, done.caps);
    covered(&done);
}

#[test]
#[ignore = "a thousand drawn programs, on a schedule"]
fn a_replay_states_every_cap_on_a_thousand_drawn_programs() {
    let done = replayed(0..SCHEDULED, "scheduled");
    report("scheduled", &done);
    assert_eq!(done.reached, done.caps);
    covered(&done);
}
