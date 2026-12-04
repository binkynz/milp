// The core solve on tiny mixed programs of one to three levels, with general integers and
// continuous columns gated by big-M rows, against enumeration with the exact engine completing
// each integer assignment; under the plunge rule, with plunging forced on, forced on until the
// level holds an incumbent, and forced off. Debug builds check at every node, on every route, that
// the node LP's trail holds the engine's boxes, and that every tightening propagation records
// re-derives from the bounds its reading began at.
// And the same programs with indicator records, each stated by its row: the row admits what the
// rule admits, and the solve, which propagates the row and branches by the record, answers as
// enumeration under the rule does, also with the rows an earlier level loaded held out again
// before each later root's first chunk. And the plain programs with the search's setup owed and
// paid a grain a slice, answering as enumeration does.

mod domain;
pub(crate) mod oracle;
mod run;
mod watch;

use milp_core::control::work;
use milp_core::testing::{enumerator, mixed, rng};
use milp_search::tree::holdout;
use milp_search::tree::settings;

const SEEDS: u64 = 2000;

// Every answer the enumeration's, and the routes and trail entries summed over the seeds.
fn sweep(plunging: settings::Plunging) -> run::Solved {
    (0..SEEDS).fold(
        run::Solved {
            values: None,
            routes: Default::default(),
            trailed: 0,
            capped: 0,
            instalments: 0,
            largest: 0,
        },
        |mut sum, seed| {
            let mixed = mixed::Mixed::draw(seed);
            let best = enumerator::Enumerator::new(&mixed).best();
            let solved =
                run::Run::new(mixed.clone(), plunging, holdout::Settings::default()).solve();
            assert_eq!(
                solved.values, best,
                "seed {seed} under {plunging:?}: {mixed:?}"
            );
            for (route, count) in solved.routes {
                *sum.routes.entry(route).or_insert(0) += count;
            }
            sum.trailed += solved.trailed;
            sum.capped += solved.capped;
            sum
        },
    )
}

#[test]
fn the_trail_follows_the_engine_under_the_plunge_rule() {
    let summed = sweep(settings::Plunging::Rule);

    assert!(summed.trailed > 0 && summed.capped > 0, "{summed:?}");
}

#[test]
fn the_trail_follows_the_engine_with_plunging_forced_on() {
    let summed = sweep(settings::Plunging::Always);
    let count = |route: &str| summed.routes.get(route).copied().unwrap_or(0);

    assert!(count("plunge") > 0 && count("resume") > 0, "{summed:?}");
    assert!(summed.trailed > 0, "{summed:?}");
}

// Diving into every child only until the level holds an incumbent: the routes of both kinds of
// dive arise, and every answer is still the enumeration's.
#[test]
fn the_trail_follows_the_engine_with_plunging_on_until_an_incumbent_is_held() {
    let summed = sweep(settings::Plunging::Unheld);
    let count = |route: &str| summed.routes.get(route).copied().unwrap_or(0);

    assert!(count("plunge") > 0 && count("jump") > 0, "{summed:?}");
    assert!(summed.trailed > 0, "{summed:?}");
}

#[test]
fn the_trail_follows_the_engine_with_plunging_forced_off() {
    let summed = sweep(settings::Plunging::Never);
    let count = |route: &str| summed.routes.get(route).copied().unwrap_or(0);

    assert_eq!(
        count("plunge") + count("resume") + count("fallback"),
        0,
        "{summed:?}"
    );
    assert!(count("jump") > 0, "{summed:?}");
}

// Each record's row, `x + U·b ≤ U`, against the rule it states, "b at one holds x at zero": the
// best value vector over the rows equals the best with the rows taken out and the rule applied by
// hand to every assignment, so the row moves no point in or out and no rank; and the solve gives
// that vector, at a point that keeps the rule. On some programs the rule decides the answer. The
// solve's LP starts without the records' rows: every optimum is read against them, and on the
// programs the rule decides it reaches the answer only through a row loaded or a branch on its
// record.
#[test]
fn an_indicator_records_row_answers_as_its_rule_does() {
    let (mut recorded, mut decided, mut trailed) = (0, 0, 0);
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::indicated(seed);
        if mixed.indicators.is_empty() {
            continue;
        }
        let enumerator = enumerator::Enumerator::new(&mixed);
        let stated = enumerator.best();
        let ruled = enumerator.ruled();
        let free = enumerator::Enumerator::new(&mixed.bare()).best();
        let solved = run::Run::new(
            mixed.clone(),
            settings::Plunging::Rule,
            holdout::Settings::default(),
        )
        .solve();

        assert_eq!(stated, ruled, "seed {seed}: {mixed:?}");
        assert_eq!(solved.values, ruled, "seed {seed}: {mixed:?}");
        recorded += 1;
        decided += u64::from(ruled != free);
        trailed += solved.trailed;
    }

    assert!(recorded > SEEDS / 3, "{recorded} programs with a record");
    assert!(decided > recorded / 20, "{decided} of {recorded} decided");
    assert!(trailed > 0);
}

// The same programs with the rows a node of an earlier level loaded held out again at each later
// root before its first chunk, as the bare gate does in place of its switch: the engine rebuilt
// mid-root without them, the cap and fixings put back on it, and its optima scanned against them
// again. The solve answers as enumeration under the rule does, on two- and three-level programs
// whose earlier trees loaded a record's row, and the rehold, counted through a subscriber, fires
// on some of them.
#[test]
fn an_indicator_records_row_held_out_again_at_a_later_root_answers_as_its_rule_does() {
    let reheld = holdout::Settings {
        gate: holdout::Gate::Bare,
        again: holdout::Again::Flat,
        ..holdout::Settings::default()
    };
    let watch = watch::Watch::default();
    let mut levelled = 0;
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::indicated(seed);
        if mixed.indicators.is_empty() {
            continue;
        }
        let ruled = enumerator::Enumerator::new(&mixed).ruled();
        let run = run::Run::new(mixed.clone(), settings::Plunging::Rule, reheld);
        let solved = tracing::subscriber::with_default(watch.clone(), || run.solve());

        assert_eq!(solved.values, ruled, "seed {seed}: {mixed:?}");
        levelled += u64::from(mixed.objectives.len() > 1);
    }

    assert!(
        levelled > SEEDS / 10,
        "{levelled} programs of several levels"
    );
    assert!(
        watch.reheld() > SEEDS / 50,
        "{} reholds over {levelled} programs of several levels",
        watch.reheld()
    );
}

// The same programs with the setup owed and paid a grain a slice, under a grain small enough that
// building the engine takes many slices: every answer the enumeration's, as with the setup taken
// whole under the same grain, and no working slice paying more than a grain of it.
#[test]
fn the_solve_answers_alike_with_its_setup_paid_a_grain_a_slice() {
    let grain = work::Units::new(8);
    let mut instalments = 0;
    for seed in 0..SEEDS {
        let mixed = mixed::Mixed::draw(seed);
        let best = enumerator::Enumerator::new(&mixed).best();
        let run = run::Run::new(
            mixed.clone(),
            settings::Plunging::Rule,
            holdout::Settings::default(),
        );
        let whole = run.clone().opened(grain, settings::Opening::Whole).solve();
        let grained = run.opened(grain, settings::Opening::Grained).solve();

        assert_eq!(whole.values, best, "seed {seed} whole: {mixed:?}");
        assert_eq!(grained.values, best, "seed {seed} grained: {mixed:?}");
        assert!(grained.largest <= grain.get(), "seed {seed}: {grained:?}");
        instalments += grained.instalments;
    }

    assert!(instalments > 2 * SEEDS, "{instalments} instalments");
}

// The same programs with random sides freed, each stated by a row of its own: the search over
// the free problem, its boxes, propagation, bounding, branching and fixing reading free sides as
// free, answers as enumeration over the boxed program does.
#[test]
fn the_core_solve_over_free_sides_answers_as_enumeration() {
    let mut rng = rng::Rng::new(0x5B8, 0);
    let mut freed = 0;
    for seed in 0..SEEDS / 4 {
        let mixed = mixed::Mixed::draw(seed);
        let width = mixed.integers.len() + mixed.continuous.len();
        let free: Vec<(usize, milp_simplex::bound::Side)> = (0..width)
            .flat_map(|slot| {
                [
                    milp_simplex::bound::Side::Lower,
                    milp_simplex::bound::Side::Upper,
                ]
                .into_iter()
                .map(move |side| (slot, side))
            })
            .filter(|_| rng.range(0, 2) == 0)
            .collect();
        if free.is_empty() || mixed.freed(&free).is_none() {
            continue;
        }
        freed += 1;
        let best = enumerator::Enumerator::new(&mixed).best();
        let solved = run::Run::new(
            mixed.clone(),
            settings::Plunging::Rule,
            holdout::Settings::default(),
        )
        .freed(free.clone())
        .solve();

        assert_eq!(solved.values, best, "seed {seed}, {free:?}: {mixed:?}");
    }

    assert!(freed > 300, "{freed} freed");
}
