use milp_core::control::{schedule, work};
use milp_search::lex;
use milp_search::member::polish;

use crate::{arms, prefix};

// Drawing from an allowance that bounds nothing, each form of the passes after the members runs
// as it does outside it: their rooms never cut a limit, so no run here moves.
#[test]
fn the_passes_drawing_from_an_allowance_that_bounds_nothing_run_as_they_do_outside_it() {
    let off = arms::past(schedule::Past::Unbounded);
    for (passes, gate) in [
        (polish::Passes::Every, polish::Gate::Any),
        (polish::Passes::Again, polish::Gate::Any),
        (polish::Passes::Rival, polish::Gate::Later),
        (polish::Passes::Every, polish::Gate::Held),
    ] {
        let ran = prefix::moves(arms::drawn(off, passes, gate), off);
        assert!(
            ran.lines()
                .all(|line| line.contains(" moved the run under 0 of")),
            "{passes:?} {gate:?}: {ran}"
        );
    }
}

// With nothing allowed past every share every pass that draws is neither built nor charged: the
// first level is still a prefix, and some run here moves from the one where they run outside it.
#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_passes_drawing_from_no_allowance() {
    prefix::passes_check(
        arms::drawn(
            arms::past(schedule::Past::Budgets(0)),
            polish::Passes::Every,
            polish::Gate::Any,
        ),
        arms::past(schedule::Past::Budgets(0)),
    );
}

// What the steered constructions and the neighbourhood took of the allowance is gone for every
// drawing pass after them, so one case never draws more than the allowance holds.
#[test]
fn a_drawing_pass_after_the_steered_constructions_reads_what_they_left_of_the_allowance() {
    let every = polish::Draw {
        passes: polish::Passes::Every,
        gate: polish::Gate::Any,
        cap: None,
    };
    let mut running = lex::Drawing::new(every, polish::Admitted::Drawing, work::Units::new(100));
    let room = running.room(Some(polish::Part::First));
    assert_eq!(room, Some(work::Units::new(100)));
    running.spend(room, work::Units::new(30));
    running.took(work::Units::new(70));
    assert_eq!(
        running.room(Some(polish::Part::First)),
        Some(work::Units::new(0))
    );
    assert_eq!(running.drawn(), work::Units::new(30));
    assert_eq!(running.used(), work::Units::new(100));

    let mut off = lex::Drawing::new(
        polish::Draw::default(),
        polish::Admitted::Drawing,
        work::Units::new(100),
    );
    off.took(work::Units::new(70));
    assert_eq!(off.room(Some(polish::Part::First)), None);
    assert_eq!(off.drawn(), work::Units::new(0));
}
