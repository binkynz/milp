use std::sync::Arc;

use milp_core::control::work;
use milp_core::cut;
use milp_core::cut::families;
use milp_core::space::method;
use milp_core::testing::cycle;
use milp_search::tree::settings;

use crate::alone;

// The first level's root bound after the cut loop on an odd cycle of `rows` rows, with these
// families, read from the ledger's root; the bound before the loop is the relaxation's. Without
// the opening's dive the loop runs with no incumbent, so no rounded bound closes it early.
fn root(rows: usize, families: families::Families) -> f64 {
    let program = cycle::Cycle { rows };
    let problem = Arc::new(program.problem().unwrap());
    let settings = settings::Settings {
        diving: settings::Diving {
            budget: work::Units::new(0),
            ..settings::Diving::default()
        },
        ..settings::Settings::default()
    };
    let grain = milp_search::settings::Settings::default().grain;
    let mut run = alone::Alone::new(&problem, families, settings, grain);

    // One-unit slices take the search one action at a time, past its cut loop to the end.
    for _ in 0..10_000 {
        if !matches!(run.advance(1), method::Progress::Working { .. }) {
            break;
        }
    }
    let [root] = run.shared.domain().ledger().roots() else {
        panic!("{rows}: {:?}", run.shared.domain().ledger().roots());
    };
    let offset = root.offset() as f64;
    assert!((root.before().approximate() + offset - program.relaxed()).abs() < 1e-6);

    root.after().approximate() + offset
}

// On an odd cycle the {0,½}-cuts alone take the root bound to the known optimum: half the sum of
// the rows, rounded down, allows at most (rows − 1)/2 links.
#[test]
fn zero_half_cuts_close_an_odd_cycle() {
    let only = families::Families::of(families::Mode::On)
        .without(cut::Family::Knapsack)
        .without(cut::Family::Mir)
        .without(cut::Family::Clique);

    for rows in [3, 5, 7, 9] {
        let optimum = cycle::Cycle { rows }.optimum() as f64;
        assert!((root(rows, families::Families::of(families::Mode::On)) - optimum).abs() < 1e-6);
        assert!((root(rows, only) - optimum).abs() < 1e-6, "{rows}");
    }
}

// Without them the root stays at the relaxation from five rows on. Three links conflict
// pairwise, so the clique family alone closes the three-row cycle.
#[test]
fn without_zero_half_cuts_an_odd_cycle_stays_open() {
    let without = families::Families::of(families::Mode::On).without(cut::Family::ZeroHalf);

    for rows in [5, 7, 9] {
        let relaxed = cycle::Cycle { rows }.relaxed();
        assert!((root(rows, without) - relaxed).abs() < 1e-6, "{rows}");
    }
    let optimum = cycle::Cycle { rows: 3 }.optimum() as f64;
    assert!((root(3, without) - optimum).abs() < 1e-6);
}
