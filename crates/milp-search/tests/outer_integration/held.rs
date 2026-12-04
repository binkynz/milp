// The core solve on small fixed-charge programs with the variable upper bound rows held out of
// the root LP from its start: the answer is the best point, as trying every point of the boxes
// finds it, whatever the rows' boxes imply and with forms that are never held out beside them;
// and with the family off, or on but never fired, the search runs exactly as it did before the
// family.

mod domain;
mod instance;
mod oracle;
mod run;
mod watch;

use milp_core::cut::families;
use milp_core::model::ratio;
use milp_search::tree::holdout;
use milp_search::tree::settings;

const SEEDS: u64 = 600;

fn under(gate: holdout::Gate) -> settings::Settings {
    settings::Settings {
        lp: settings::Lp {
            holdout: holdout::Settings {
                gate,
                min_rows: holdout::Count::new(0),
                min_share: ratio::Ratio::ZERO,
                again: holdout::Again::Off,
                fallback: holdout::Stall::Bound,
                ..holdout::Settings::default()
            },
            ..settings::Lp::default()
        },
        ..settings::Settings::default()
    }
}

#[test]
fn rows_held_out_from_the_start_give_the_best_point() {
    let (mut switched, mut rounds) = (0, 0);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        for cuts in [
            families::Families::of(families::Mode::Off),
            families::Families::of(families::Mode::On),
        ] {
            let off = run::Solved::run(&instance, cuts, under(holdout::Gate::Off));
            let bare = run::Solved::run(&instance, cuts, under(holdout::Gate::Bare));
            assert_eq!(off.value, best, "seed {seed}: {instance:?}");
            assert_eq!(bare.value, best, "seed {seed}: {instance:?}");
            assert!(off.switched.is_empty(), "seed {seed}");
            switched += usize::from(bare.switched.iter().any(|held| *held > 0));
            rounds += bare.rounds;
        }
    }

    assert!(
        switched > SEEDS as usize && rounds > SEEDS,
        "{switched} switched, {rounds} rounds"
    );
}

#[test]
fn a_gate_that_never_fires_leaves_the_search_as_it_was() {
    for seed in 0..SEEDS / 2 {
        let instance = instance::Instance::draw(seed);
        let cuts = families::Families::of(families::Mode::On);
        let off = run::Solved::run(&instance, cuts, under(holdout::Gate::Off));
        let watching = run::Solved::run(&instance, cuts, settings::Settings::default());
        assert!(watching.switched.is_empty(), "seed {seed}");
        assert_eq!(watching.value, off.value, "seed {seed}: {instance:?}");
        assert_eq!(watching.events, off.events, "seed {seed}: {instance:?}");
        assert_eq!(watching.bound, off.bound, "seed {seed}");
        assert_eq!(watching.tally, off.tally, "seed {seed}: {instance:?}");
        assert_eq!(watching.spent, off.spent, "seed {seed}");
    }
}
