use milp_core::control::work;
use milp_search::settings;

use crate::{arms, check, fixture};

// Every program of every mix and aim at 15 rows over 25 sites and 50 over 100, under three seeds.
pub fn programs() -> Vec<Vec<fixture::Program>> {
    fixture::Program::drawn(15, 25, &[1, 2, 3], 0)
        .into_iter()
        .chain(fixture::Program::drawn(50, 100, &[1, 2, 3], 0))
        .collect()
}

// The cuts every root loop appends, in order, by family, terms and right-hand side.
fn appended(programs: &[fixture::Program], settings: &settings::Settings) -> Vec<String> {
    milp_core::cut::record::Record::start();
    let _ = fixture::solve(programs, settings, fixture::PROVING);

    milp_core::cut::record::Record::take()
        .iter()
        .map(|recorded| {
            let cut = recorded.cut();
            format!("{:?} {:?} <= {}", cut.family(), cut.terms(), cut.upper())
        })
        .collect()
}

fn compare(sliced: settings::Settings, whole: settings::Settings) {
    let report = check::parallel(&programs(), |programs| {
        let name = &programs.first().unwrap().name;
        let cuts = appended(programs, &sliced);
        assert_eq!(cuts, appended(programs, &whole), "{name}");
        format!("{name}: {}\n", cuts.len())
    });
    let appended: usize = report
        .lines()
        .filter_map(|line| line.split(": ").nth(1)?.parse::<usize>().ok())
        .sum();

    assert!(appended > 0, "no loop appended a cut");
}

// One slice no budget ends, at the given grain and search settings.
fn whole(grain: work::Units, search: milp_search::tree::settings::Settings) -> settings::Settings {
    settings::Settings {
        slice: work::Units::new(u64::MAX / 4),
        grain,
        search,
        ..arms::bounding()
    }
}

// One-unit slices and grain stop the loop after every family's pass and every chunk of its
// solves, so each round resumes from what the one before it kept. It appends the cuts a whole-slice
// run at the same grain appends, in the same order. Without dives, which a one-unit grain caps at
// a unit, and with the Lagrangian method kept for its bound alone, both loops start from the same
// incumbent: with the method off, the weighted-violation repair beside the search lands its point
// between slices, at a different place in the two runs.
#[test]
fn a_cut_loop_resumed_after_every_action_appends_the_cuts_of_one_run_whole() {
    let base = arms::bounding();
    let grain = work::Units::new(1);
    let search = milp_search::tree::settings::Settings {
        diving: milp_search::tree::settings::Diving {
            budget: work::Units::new(0),
            ..base.search.diving
        },
        ..base.search
    };
    let sliced = settings::Settings {
        slice: work::Units::new(1),
        grain,
        search,
        ..base
    };

    compare(sliced, whole(grain, search));
}

// The calibrated slices and grain, which the calibrated dive fits, against one slice no budget
// ends under the same grain, which holds the dive and its propagation alike in both, with the
// Lagrangian method kept for its bound alone: both loops start from the incumbent of the same dive, with its cutoff
// and the fixings its value gives, and the sliced loop resumes wherever a slice ends.
#[test]
fn a_cut_loop_resumed_after_a_dive_appends_the_cuts_of_one_run_whole() {
    let sliced = arms::bounding();
    let whole = settings::Settings {
        slice: work::Units::new(u64::MAX / 4),
        ..sliced
    };

    compare(sliced, whole);
}
