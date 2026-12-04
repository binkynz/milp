use std::sync::Arc;

use milp_core::model::problem;
use milp_search::settings;

use crate::capping::{Capping, Held, Width};
use crate::{checks, fixture};

// The drawn programs a push solves, and the scheduled run's.
const SOLVED: u64 = 30;
const SCHEDULED: u64 = 1_000;

// Solved under the certificate setting with the engine's own reading of each hold, every level
// of each drawn program is proved, the files with replay lines among them, and checked against
// enumeration.
fn solved(
    seeds: std::ops::Range<u64>,
    tag: &str,
    by: fixture::Lowering,
) -> (checks::Checked, usize) {
    let settings = settings::Settings::certifiable();
    let mut checked = checks::Checked::default();
    let mut replayed = 0;
    for seed in seeds {
        let drawn = Capping::draw(seed, Width::Small, &[Held::Row]);
        let Some(problem) = drawn.problem() else {
            continue;
        };
        let problem: Arc<problem::MipProblem> = Arc::new(problem);
        let name = format!("{tag}-{seed}");
        let proved = fixture::held(&name, &problem, &settings, false, by);
        checked = checked.add(checks::checked(&name, &problem, &proved));
        for listing in proved.manifest.listings() {
            if let Err(reason) = listing.proved() {
                eprintln!(
                    "{name} level {}: uncertified {reason}",
                    listing.level().slot()
                );
            }
        }
        for entry in std::fs::read_dir(&proved.dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|extension| extension != "vipr") {
                continue;
            }
            let text = std::fs::read_to_string(path).unwrap();
            let stated = |line: &str| {
                line.strip_prefix('P')
                    .is_some_and(|rest| rest.starts_with(|first: char| first.is_ascii_digit()))
            };
            if text.lines().any(stated) {
                replayed += 1;
            }
        }
    }

    (checked, replayed)
}

#[test]
fn levels_held_by_the_engines_reading_are_proved_with_their_caps_stated() {
    let (checked, replayed) = solved(0..SOLVED, "holds", fixture::Lowering::Holds);
    eprintln!("holds: {checked:?}, {replayed} files with replay lines");
    assert_eq!(checked.certified, checked.levels, "{checked:?}");
    assert!(replayed > 0);
}

// With the running level's cap read too, a level that reads the cap's steps is not yet proved,
// and every proof written still checks.
#[test]
fn levels_also_capped_at_an_incumbent_write_only_proofs_that_check() {
    let (checked, replayed) = solved(0..SOLVED, "implied", fixture::Lowering::Implied);
    eprintln!("implied: {checked:?}, {replayed} files with replay lines");
    assert!(replayed > 0);
}

#[test]
#[ignore = "a thousand drawn programs, on a schedule"]
fn levels_held_by_the_engines_reading_are_proved_on_a_thousand_drawn_programs() {
    let (checked, replayed) = solved(0..SCHEDULED, "scheduled-holds", fixture::Lowering::Holds);
    eprintln!("scheduled-holds: {checked:?}, {replayed} files with replay lines");
    assert_eq!(checked.certified, checked.levels, "{checked:?}");
    let (checked, replayed) = solved(
        0..SCHEDULED,
        "scheduled-implied",
        fixture::Lowering::Implied,
    );
    eprintln!("scheduled-implied: {checked:?}, {replayed} files with replay lines");
}
