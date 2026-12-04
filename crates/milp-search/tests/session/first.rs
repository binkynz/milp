use std::sync::Arc;

use milp_core::testing::mixed;
use milp_search::member::polish;
use milp_search::settings;
use milp_simplex::row;

use crate::{arms, check, drops, event, fixture, prefix};

// What a run came to, per component: the events its state took in and the work it spent; and the
// times its drop pass ran a second time straight after its first.
fn ran(
    programs: &[fixture::Program],
    settings: &settings::Settings,
    budget: u64,
) -> (Vec<(Vec<event::Event>, u64)>, usize) {
    let watch = drops::Drops::default();
    let (_, ran) = tracing::subscriber::with_default(watch.clone(), || {
        fixture::solve(programs, settings, budget)
    });
    let ends = ran
        .into_iter()
        .map(|ran| (ran.events, ran.spent.get()))
        .collect();

    (ends, watch.repeated())
}

// `copies` side by side of five binary columns `a, b, c, d, e`, with `a + b = 1` and each pair of
// `c, d, e` with `b` equal to one: `b` at one is the only point, while the cheaper `a` at one
// leaves `c, d, e` an odd cycle that no fixing of one column at a time shows closed.
fn cycles(copies: usize) -> fixture::Program {
    let width = 5 * copies;
    let mut rows = Vec::new();
    let costs = (0..width)
        .map(|column| match column % 5 {
            1 => 10,
            2 => 1,
            _ => 0,
        })
        .collect();
    for copy in 0..copies {
        let at = 5 * copy;
        for slots in [[0, 1].as_slice(), &[1, 2, 3], &[1, 2, 4], &[1, 3, 4]] {
            let mut terms = vec![0_i64; width];
            for slot in slots {
                if let Some(term) = terms.get_mut(at + slot) {
                    *term = 1;
                }
            }
            rows.push((terms, row::Range::Equal(1)));
        }
    }
    let program = mixed::Mixed {
        integers: vec![(0, 1); width],
        continuous: Vec::new(),
        rows,
        objectives: vec![costs],
        indicators: Vec::new(),
    };

    fixture::Program {
        name: format!("cycles-{copies}"),
        problem: Arc::new(program.problem().unwrap()),
    }
}

// The cycles and drawn mixed programs, one to a component.
fn unheld() -> Vec<Vec<fixture::Program>> {
    let drawn = (0..200).filter_map(|seed| {
        mixed::Mixed::draw(seed)
            .problem()
            .map(|problem| fixture::Program {
                name: format!("mixed-{seed}"),
                problem: Arc::new(problem),
            })
    });

    [cycles(1), cycles(2), cycles(3)]
        .into_iter()
        .chain(drawn)
        .map(|program| vec![program])
        .collect()
}

// With the blocks member and the construction's rival off and no budget for the members, some
// levels get their first incumbent from the calibrated steered constructions, after the move. Read
// as lowered, that first incumbent runs the improvement and the drop pass once more on some of
// them, so the run spends other work; with the second run off the reading changes no run. The
// drop's second run, where it would start where its first did with no incumbent taken between
// them, is skipped, so it never runs straight after the first.
#[test]
fn a_first_incumbent_after_the_move_runs_the_passes_again_only_where_it_counts_as_lowered() {
    let searched = arms::searched();
    let unlowered = arms::unseeded(searched, polish::Again::Unmoved, polish::First::Unlowered);
    let lowered = arms::unseeded(searched, polish::Again::Unmoved, polish::First::Lowered);
    let off = arms::unseeded(searched, polish::Again::Off, polish::First::Unlowered);
    let off_lowered = arms::unseeded(searched, polish::Again::Off, polish::First::Lowered);
    let moved: usize = check::each(&unheld(), |programs| {
        let mut moved = 0;
        for budget in [0, 1, 256] {
            let context = format!("{} at {budget}", programs.first().unwrap().name);
            let (before, unrepeated) = ran(programs, &unlowered, budget);
            let (after, repeated) = ran(programs, &lowered, budget);
            assert_eq!(unrepeated, 0, "{context}");
            assert_eq!(repeated, 0, "{context}");
            assert_eq!(
                ran(programs, &off, budget).0,
                ran(programs, &off_lowered, budget).0,
                "{context}"
            );
            moved += usize::from(after != before);
        }
        moved
    })
    .into_iter()
    .sum();

    assert!(
        moved > 0,
        "no first incumbent after the move ran the passes again"
    );
}

// With the steered constructions open on every level, as the construction's rival leaves each of
// the small covering programs' levels an incumbent before the move, no level gets its first one
// after it: the reading of a first incumbent after the move changes no run, and the drop's second
// run is never skipped on a level that held an incumbent at the move, even where the steered
// constructions lowered the value before its first run.
#[test]
fn a_first_incumbent_after_the_move_read_as_lowered_leaves_every_held_level_as_it_was() {
    let unlowered = arms::after(None);
    let lowered = arms::firsts(unlowered, polish::First::Lowered);
    let moved: usize = check::each(&prefix::small(), |programs| {
        prefix::doubling()
            .into_iter()
            .filter(|budget| {
                let (before, _) = ran(programs, &unlowered, *budget);
                let (after, _) = ran(programs, &lowered, *budget);
                assert_eq!(
                    before,
                    after,
                    "{} at {budget}",
                    programs.first().unwrap().name
                );
                before != ran(programs, &arms::unpassed(), *budget).0
            })
            .count()
    })
    .into_iter()
    .sum();

    assert!(moved > 0, "the steered constructions never ran");
}
