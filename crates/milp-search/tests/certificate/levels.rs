use std::sync::Arc;

use milp_core::model::level;
use milp_core::testing::mixed;
use milp_search::settings;

use crate::{checks, fixture};

// The drawn programs a push checks, and the scheduled run's.
const PUSHED: u64 = 40;
const SCHEDULED: u64 = 1_000;

// Each drawn program of two or three levels, its earlier levels held by `rules`, solved as one
// component under the certificate setting and checked; what the proofs came to over them, and
// how many programs of each level count were run.
fn drawn(
    tag: &str,
    seeds: std::ops::Range<u64>,
    rules: &[level::Rule],
) -> (checks::Checked, [u64; 2]) {
    let settings = settings::Settings::certifiable();
    let mut checked = checks::Checked::default();
    let mut counted = [0_u64; 2];
    for seed in seeds {
        let drawn = mixed::Mixed::draw(seed);
        let levels = drawn.objectives.len();
        if levels < 2 {
            continue;
        }
        let Some(problem) = drawn.loosened(rules) else {
            continue;
        };
        let problem = Arc::new(problem);
        let name = format!("{tag}-{seed}");
        let proved = fixture::proved(&name, &problem, &settings, false);
        checked = checked.add(checks::checked(&name, &problem, &proved));
        if let Some(count) = counted.get_mut(levels - 2) {
            *count += 1;
        }
    }

    (checked, counted)
}

#[test]
fn two_and_three_level_programs_prove_each_level_with_the_earlier_ones_held() {
    let (checked, counted) = drawn("exact", 0..PUSHED, &[]);
    eprintln!("exact: {checked:?} over {counted:?} programs of two and three levels");
    assert!(counted.iter().all(|count| *count > 0), "{counted:?}");
    assert_eq!(checked.certified, checked.levels, "{checked:?}");
    assert_eq!(checked.valued, checked.certified, "{checked:?}");
}

#[test]
fn levels_held_within_a_tolerance_or_an_amount_are_stated_at_their_loosened_sides() {
    let tolerance = level::Rule::Tolerance {
        numerator: 1,
        denominator: 2,
    };
    let amount = level::Rule::Absolute { amount: 2 };
    for (tag, rules) in [
        ("tolerance", [tolerance, tolerance]),
        ("amount", [amount, tolerance]),
    ] {
        let (checked, counted) = drawn(tag, 0..PUSHED, &rules);
        eprintln!("{tag}: {checked:?} over {counted:?} programs of two and three levels");
        assert!(counted.iter().all(|count| *count > 0), "{counted:?}");
        assert_eq!(checked.certified, checked.levels, "{tag}: {checked:?}");
    }
}

#[test]
#[ignore = "a thousand drawn programs of each rule, on a schedule"]
fn drawn_programs_scheduled_each_level_proved_with_the_earlier_ones_held() {
    let tolerance = level::Rule::Tolerance {
        numerator: 1,
        denominator: 3,
    };
    for (tag, rules) in [
        ("scheduled-exact", Vec::new()),
        ("scheduled-tolerance", vec![tolerance, tolerance]),
        (
            "scheduled-amount",
            vec![level::Rule::Absolute { amount: 1 }; 2],
        ),
    ] {
        let (checked, counted) = drawn(tag, 0..SCHEDULED, &rules);
        eprintln!("{tag}: {checked:?} over {counted:?} programs of two and three levels");
        assert_eq!(checked.certified, checked.levels, "{tag}: {checked:?}");
    }
}
