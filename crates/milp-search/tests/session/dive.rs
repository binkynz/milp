use milp_core::control::work;
use milp_search::settings;

use crate::{arms, check, event, fixture, prefix};

// Wherever a budget lets the first root LP finish, the search has the incumbents the root solved
// in one engine call had by then, under the same dive budget: the run whole is one slice and one
// grain no budget ends. The blocks member is off and the Lagrangian method raises bounds alone,
// so no level closes before the search reaches it and no other member's point lands at a
// different place in the two runs.
#[test]
fn every_budget_that_finishes_the_root_lp_has_the_single_calls_incumbents() {
    let sliced = arms::bounding();
    let single = settings::Settings {
        slice: work::Units::new(u64::MAX / 4),
        grain: work::Units::new(u64::MAX / 4),
        ..sliced
    };
    let rooted = |events: &[event::Event]| -> Option<Vec<i128>> {
        let at = events
            .iter()
            .position(|event| *event == event::Event::Root(0))?;
        Some(
            events
                .iter()
                .take(at)
                .filter_map(|event| match event {
                    event::Event::Incumbent(0, value) => Some(*value),
                    _ => None,
                })
                .collect(),
        )
    };
    let lines = check::parallel(&prefix::small(), |programs| {
        let (whole, _) = fixture::run(programs, &single, prefix::LARGEST).remove(0);
        let Some(expected) = rooted(&whole) else {
            return format!("{}: no root\n", programs.first().unwrap().name);
        };
        let (mut finished, mut found) = (0, 0);
        for units in prefix::doubling() {
            let (events, _) = fixture::run(programs, &sliced, units).remove(0);
            if let Some(incumbents) = rooted(&events) {
                assert_eq!(
                    incumbents,
                    expected,
                    "{} under {units}",
                    programs.first().unwrap().name
                );
                finished += 1;
                found += usize::from(!incumbents.is_empty());
            }
        }
        format!(
            "{}: {finished} roots, {found} with an incumbent\n",
            programs.first().unwrap().name
        )
    });
    eprint!("{lines}");
    assert!(
        lines
            .lines()
            .any(|line| !line.contains(" 0 with an incumbent") && line.contains("roots")),
        "{lines}"
    );
}
