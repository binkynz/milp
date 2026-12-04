use milp_core::control::{budget, schedule};
use milp_core::space::method;

use crate::{arms, check, fixture, prefix};

// With the idle bound-only member seated last, at 1, 4 and 16 times the calibrated budget: once a
// run's level stands tied, every later slice goes to a member that answers exact there.
#[test]
fn a_tied_level_gives_its_slices_to_exact_members_only() {
    let calibrated = budget::Budget::CALIBRATED.units().get();
    let budgets = [calibrated, 4 * calibrated, 16 * calibrated];
    let settings = arms::searched();
    let lines = check::parallel(&prefix::small(), |programs| {
        let name = &programs.first().unwrap().name;
        budgets
            .iter()
            .map(|units| {
                let runs: Vec<_> = fixture::sliced(programs, &settings, *units)
                    .into_iter()
                    .flatten()
                    .collect();
                let (mut stood, mut after) = (0, 0);
                for run in &runs {
                    let Some(first) = run
                        .iter()
                        .position(|given| given.standing == schedule::Standing::Tied)
                    else {
                        continue;
                    };
                    stood += 1;
                    for given in run.iter().skip(first) {
                        assert_eq!(
                            given.applicability,
                            method::Applicability::Exact,
                            "{name} at {units}: {given:?}"
                        );
                        after += 1;
                    }
                }
                format!(
                    "{name} at {units}: {} runs, {stood} tied, {after} slices once tied\n",
                    runs.len()
                )
            })
            .collect::<String>()
    });
    eprint!("{lines}");

    let tied = |line: &str| -> usize {
        line.split(", ")
            .nth(2)
            .and_then(|part| part.split(' ').next())
            .and_then(|count| count.parse().ok())
            .unwrap_or(0)
    };
    assert!(lines.lines().any(|line| tied(line) > 0), "{lines}");
}
