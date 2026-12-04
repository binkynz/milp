use std::sync::Arc;

use milp_core::lp::structure::split;
use milp_core::model::level;
use milp_core::testing::blocked;
use milp_search::settings;

use crate::{checks, fixture};

// The drawn programs a push reads, and the scheduled run's.
const PUSHED: u64 = 200;
const SCHEDULED: u64 = 3_000;

// Each drawn program in groups that splits into two or more components, with a level the highest
// over them where `highest` asks and none where it does not, solved component by component under
// the certificate setting and checked; what the proofs came to over them and how many were run.
fn drawn(tag: &str, seeds: std::ops::Range<u64>, highest: bool) -> (checks::Checked, u64) {
    let settings = settings::Settings::certifiable();
    let mut checked = checks::Checked::default();
    let mut run = 0;
    for seed in seeds {
        let drawn = blocked::Blocked::draw(seed);
        let Some(problem) = drawn.problem() else {
            continue;
        };
        let read = milp_core::lp::structure::split::Split::new(&problem, split::Leave::Exact);
        let max = problem
            .objectives()
            .levels()
            .any(|(id, _)| read.combination(id) == split::Combination::Max);
        // An amount over a level is one limit over the whole level, which a split never holds.
        let amount = problem
            .objectives()
            .levels()
            .any(|(_, listed)| matches!(listed.rule(), level::Rule::Absolute { .. }));
        if read.classes().len() < 2 || max != highest || amount {
            continue;
        }
        let problem = Arc::new(problem);
        let name = format!("{tag}-{seed}");
        let proved = fixture::proved(&name, &problem, &settings, true);
        assert!(proved.manifest.components().len() > 1, "{name}");
        checked = checked.add(checks::checked(&name, &problem, &proved));
        run += 1;
    }

    (checked, run)
}

#[test]
fn summed_components_prove_each_level_over_the_whole_problem() {
    let (checked, run) = drawn("summed", 0..PUSHED, false);
    eprintln!("summed: {checked:?} over {run} programs");
    assert!(run > 0);
    assert_eq!(checked.certified, checked.levels, "{checked:?}");
    assert_eq!(checked.valued, checked.certified, "{checked:?}");
}

#[test]
fn a_level_highest_over_its_components_is_proved_by_the_highest() {
    let (checked, run) = drawn("highest", 0..PUSHED, true);
    eprintln!("highest: {checked:?} over {run} programs");
    assert!(run > 0);
    assert_eq!(checked.certified, checked.levels, "{checked:?}");
}

#[test]
#[ignore = "three thousand drawn programs in groups, on a schedule"]
fn drawn_programs_in_groups_scheduled_each_proof_accepted() {
    for (tag, highest) in [("scheduled-summed", false), ("scheduled-highest", true)] {
        let (checked, run) = drawn(tag, 0..SCHEDULED, highest);
        eprintln!("{tag}: {checked:?} over {run} programs");
        assert_eq!(checked.certified, checked.levels, "{tag}: {checked:?}");
    }
}
