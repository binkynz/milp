use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::model::ratio;
use milp_search::member::opendrop;
use milp_search::settings;

use crate::{arms, check, event, fixture};

// The budget past which no drawn program's first level moves on.
pub const LARGEST: u64 = 1 << 20;

// Budgets from 2⁸ units doubling to the largest.
pub fn doubling() -> Vec<u64> {
    fixture::budgets(1 << 8, LARGEST)
}

// The doubling budgets and, between each two, three halves of the smaller, so most budgets lie
// off the powers of two a doubling reaches.
fn interleaved() -> Vec<u64> {
    let mut budgets: Vec<u64> = fixture::budgets(1 << 8, LARGEST)
        .into_iter()
        .chain(fixture::budgets(3 << 7, LARGEST))
        .collect();
    budgets.sort_unstable();
    budgets.dedup();
    budgets
}

// One program of every mix and aim at 25 rows over 15 sites and at 100 rows over 50.
pub fn small() -> Vec<Vec<fixture::Program>> {
    fixture::Program::drawn(25, 15, &[1], 0)
        .into_iter()
        .chain(fixture::Program::drawn(100, 50, &[1], 0))
        .collect()
}

// Every line's count of first-level events, summed, so a check that saw nothing fails.
fn events(lines: &str) -> usize {
    lines
        .lines()
        .filter_map(|line| {
            line.split(", ")
                .nth(1)?
                .split(' ')
                .next()?
                .parse::<usize>()
                .ok()
        })
        .sum()
}

// The check's lines, with every pair that is no prefix exactly as listed.
pub fn checked(
    groups: &[Vec<fixture::Program>],
    settings: &settings::Settings,
    budgets: &[u64],
    listed: &[&str],
) -> String {
    let lines = check::check(groups, settings, budgets, None);
    eprint!("{lines}");
    assert!(events(&lines) > 0, "{lines}");
    assert_eq!(check::unmet(&lines), listed, "{lines}");
    lines
}

// The prefix check with the tableau pass on in each root's first round beside `settings`, its cuts
// always kept and then kept only when they raise the root's bound, under budgets between the
// doublings too. With its cuts always kept the pass must move some program's events from the run
// with the family off, so the check sees what the pass decides.
fn tableau_check(settings: settings::Settings, listed: &[&str]) {
    let off = arms::untableau(settings);
    let mut unmet = Vec::new();
    for progress in [
        gomory_settings::Progress::Off,
        gomory_settings::Progress::Grid,
    ] {
        let found = check::check(
            &small(),
            &arms::tableau(settings, progress),
            &interleaved(),
            Some(&off),
        );
        eprint!("{progress:?}:\n{found}");
        assert!(events(&found) > 0, "{found}");
        if progress == gomory_settings::Progress::Off {
            assert!(check::moved(&found), "{found}");
        }
        unmet.extend(check::unmet(&found).into_iter().map(str::to_owned));
    }
    assert_eq!(unmet, listed);
}

// The prefix check with a pass after the members on, and the count of budgets under which its run
// differs from the run with it off, at least one of which must.
pub fn passes_check(on: settings::Settings, off: settings::Settings) {
    passes_listed(on, off, &[]);
}

// The same with every pair that is no prefix exactly as listed.
pub fn passes_listed(on: settings::Settings, off: settings::Settings, listed: &[&str]) {
    passes_on(&small(), on, off, listed);
}

// The prefix check with a pass after the members on over `groups`, with every pair that is no
// prefix exactly as listed, asserting that at least one program's run moves under some budget.
pub fn passes_on(
    groups: &[Vec<fixture::Program>],
    on: settings::Settings,
    off: settings::Settings,
    listed: &[&str],
) {
    let found = checked(groups, &on, &doubling(), listed);
    let ran = moves_on(groups, on, off);
    assert!(
        ran.lines()
            .any(|line| !line.contains(" moved the run under 0 of")),
        "{found}{ran}"
    );
}

// Per program, the count of doubling budgets under which the run under `on` differs from the run
// under `off`.
pub fn moves(on: settings::Settings, off: settings::Settings) -> String {
    moves_on(&small(), on, off)
}

// Per program in `groups`, the count of doubling budgets under which the run under `on` differs
// from the run under `off`.
pub fn moves_on(
    groups: &[Vec<fixture::Program>],
    on: settings::Settings,
    off: settings::Settings,
) -> String {
    let budgets = doubling();
    let all = |programs: &[fixture::Program], settings: &settings::Settings, units: u64| {
        fixture::run(programs, settings, units)
            .into_iter()
            .flat_map(|(events, _)| events)
            .collect::<Vec<event::Event>>()
    };
    let ran = check::parallel(groups, |programs| {
        let moved = budgets
            .iter()
            .filter(|units| all(programs, &on, **units) != all(programs, &off, **units))
            .count();
        format!(
            "{}: the pass moved the run under {moved} of {} budgets\n",
            programs.first().unwrap().name,
            budgets.len()
        )
    });
    eprint!("{ran}");
    ran
}

#[test]
fn the_first_level_under_a_budget_is_a_prefix_of_it_under_twice_the_budget() {
    checked(&small(), &arms::calibrated(), &doubling(), &[]);
}

// The calibrated preset's run-on moves some run here, and the first level is still a prefix.
#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_run_on() {
    passes_check(arms::calibrated(), arms::within(arms::calibrated()));
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_through_presolve() {
    checked(&small(), &arms::presolved(), &doubling(), &[]);
}

#[test]
fn the_first_level_is_a_prefix_under_a_larger_budget_with_the_tableau_pass_on() {
    tableau_check(arms::calibrated(), &[]);
}

// The same with the pass's work charged to the level, gated on a share of the root's work or run
// where the loop would end: the gate reads work spent alone, so a smaller budget still runs a
// prefix of a larger one's actions.
#[test]
fn the_first_level_is_a_prefix_under_a_larger_budget_with_the_tableau_pass_charged_and_gated() {
    let calibrated = arms::calibrated();
    let off = arms::untableau(calibrated);
    for room in [
        gomory_settings::Room::Share(ratio::Ratio::new(1, 2).unwrap()),
        gomory_settings::Room::Stall,
    ] {
        let on = arms::tableau(calibrated, gomory_settings::Progress::Grid);
        let settings = settings::Settings {
            gomory: milp_core::cut::gomory::settings::Settings {
                room,
                aside: gomory_settings::Aside::Charged,
                ..on.gomory
            },
            ..on
        };
        let found = check::check(&small(), &settings, &interleaved(), Some(&off));
        eprint!("{room:?}:\n{found}");
        assert!(events(&found) > 0, "{found}");
        assert_eq!(check::unmet(&found), Vec::<&str>::new(), "{found}");
    }
}

// The calibrated settings, whose tableau pass runs once at the root loop's stall on up to 10
// candidates with its work set aside, under budgets between the doublings too, beside the same
// settings with the family off.
#[test]
fn the_first_level_is_a_prefix_under_a_larger_budget_with_the_tableau_pass_at_the_stall_by_default()
{
    let calibrated = arms::calibrated();
    let found = check::check(
        &small(),
        &calibrated,
        &interleaved(),
        Some(&arms::untableau(calibrated)),
    );
    eprint!("{found}");
    assert!(events(&found) > 0, "{found}");
    assert_eq!(check::unmet(&found), Vec::<&str>::new(), "{found}");
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_tie_search_cut_at_the_proof() {
    checked(&small(), &arms::cut_at_proof(), &doubling(), &[]);
}

#[test]
fn the_first_level_is_a_prefix_under_a_larger_budget_with_the_link_rows_held_out() {
    let found = check::check(
        &small(),
        &arms::held_out(),
        &interleaved(),
        Some(&arms::calibrated()),
    );
    eprint!("{found}");
    assert!(events(&found) > 0, "{found}");
    assert!(check::moved(&found), "{found}");
    assert!(check::unmet(&found).is_empty(), "{found}");
}

// The same with the rows held in place in the engine: still a prefix, and some run moves against
// the rows held out by a new engine.
#[test]
fn the_first_level_is_a_prefix_under_a_larger_budget_with_the_link_rows_held_in_place() {
    let found = check::check(
        &small(),
        &arms::held_in_place(),
        &interleaved(),
        Some(&arms::held_out()),
    );
    eprint!("{found}");
    assert!(events(&found) > 0, "{found}");
    assert!(check::moved(&found), "{found}");
    assert!(check::unmet(&found).is_empty(), "{found}");
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_constructions_after_the_members() {
    passes_check(arms::after(None), arms::unpassed());
}

// Under `Gate::Unheld` the constructions after the members run only while a level holds no
// incumbent. On these programs the construction's rival before them always leaves an incumbent, so
// that gate keeps the pass closed: the run is the one with no pass after the members under every
// budget. A program that reaches the pass under it fails this test.
#[test]
fn the_unheld_constructions_after_the_members_wait_on_every_program_here_for_an_unheld_level() {
    let calibrated = arms::calibrated();
    let unheld = settings::Settings {
        heuristics: settings::Heuristics {
            steered: milp_search::member::steered::Settings {
                gate: milp_search::member::steered::gate::Gate::Unheld,
                held: milp_search::member::steered::gate::Held::Any,
                ..calibrated.heuristics.steered
            },
            ..calibrated.heuristics
        },
        ..calibrated
    };
    let ran = moves(unheld, arms::unpassed());
    assert!(
        ran.lines()
            .all(|line| line.contains(" moved the run under 0 of")),
        "{ran}"
    );
}

// The calibrated constructions under `Gate::Gapped` also run on a level whose incumbent stands
// far above the bound (with guided repair off so the gapped constructions are reached rather than
// already closed by guided repair): still a prefix under twice the budget, and the run moves
// against the one with no pass after the members.
#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_calibrated_constructions_after_the_members()
 {
    use milp_search::member::guided_repair;
    use milp_search::member::steered::gate;

    let calibrated = arms::calibrated();
    let gapped = settings::Settings {
        heuristics: settings::Heuristics {
            steered: milp_search::member::steered::Settings {
                gate: gate::Gate::Gapped {
                    above: ratio::Ratio::new(1, 3).unwrap(),
                    by: gate::By::Any,
                },
                ..calibrated.heuristics.steered
            },
            polish: milp_search::member::polish::Settings {
                guided_repair: guided_repair::Switch::Off,
                ..calibrated.heuristics.polish
            },
            ..calibrated.heuristics
        },
        ..calibrated
    };
    let base_unpassed = arms::unpassed();
    let unpassed = settings::Settings {
        heuristics: settings::Heuristics {
            polish: milp_search::member::polish::Settings {
                guided_repair: guided_repair::Switch::Off,
                ..base_unpassed.heuristics.polish
            },
            ..base_unpassed.heuristics
        },
        ..base_unpassed
    };
    passes_check(gapped, unpassed);
}

// With the shortfall last and a stop at the first rival, as calibrated, and with a stop at the
// first point, the pass still reads no budget.
#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_constructions_after_the_members_stopped()
 {
    use milp_search::member::steered::after;
    for (stop, order) in [
        (after::Stop::Rival, after::Order::ShortfallLast),
        (after::Stop::Point, after::Order::Queued),
    ] {
        passes_check(arms::stopped(None, stop, order), arms::unpassed());
    }
}

// With nothing allowed past every share the neighbourhood and the dual step after a level's run
// never run: the first level is still a prefix, and some run here moves against no bound.
#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_nothing_allowed_past_every_share() {
    passes_check(
        arms::past(milp_core::control::schedule::Past::Budgets(0)),
        arms::past(milp_core::control::schedule::Past::Unbounded),
    );
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_constructions_after_the_members_capped()
 {
    passes_check(
        arms::after(Some(ratio::Ratio::new(1, 8).unwrap())),
        arms::unpassed(),
    );
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_the_drop_pass_on() {
    passes_check(
        arms::dropping(opendrop::Switch::On),
        arms::dropping(opendrop::Switch::Off),
    );
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_every_kind_priced_apart() {
    passes_check(arms::priced(), arms::calibrated());
}

#[test]
fn the_first_level_of_larger_programs_is_a_prefix_under_twice_the_budget() {
    checked(
        &fixture::Program::drawn(250, 100, &[1], 0),
        &arms::calibrated(),
        &doubling(),
        &[],
    );
}

// Two programs side by side as two components of each level: the second's share is what the
// level has left after the first, so it can fall under a larger budget, and where it falls the
// larger budget's run begins the smaller's.
#[test]
fn components_side_by_side_are_each_a_prefix_wherever_their_share_did_not_fall() {
    let groups: Vec<Vec<fixture::Program>> = fixture::Program::drawn(25, 15, &[1, 2], 1)
        .into_iter()
        .chain(fixture::Program::drawn(100, 50, &[1], 1))
        .collect();
    let lines = checked(&groups, &arms::calibrated(), &interleaved(), &[]);
    assert!(
        lines
            .lines()
            .filter(|line| !line.starts_with("unmet: "))
            .all(|line| line.contains(": 2 components")),
        "{lines}"
    );
    assert!(
        lines.lines().any(|line| !line.contains(" 0 shares fell")),
        "{lines}"
    );
}

#[test]
fn adaptive_effort_first_level_is_a_strict_prefix_between_w_and_8w_budgets() {
    for base in [1_u64 << 10, 1 << 12, 1 << 14] {
        checked(
            &small(),
            &arms::calibrated(),
            &[base, base.saturating_mul(8)],
            &[],
        );
    }
}
