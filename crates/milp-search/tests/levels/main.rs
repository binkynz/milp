#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// The core solve on tiny two-level integer programs whose first level ties decide nothing and
// whose second level decides among them: held at the first level's value, the second level ends
// at the point of least key, as trying every point of the boxes finds it, with the test producer
// of rows of the first level's cutoff on or off, and the engine rebuilt at the hold only when a
// dropped row is in it or at every hold, and with the tableau family measured at the cutoff.
// Debug builds also check that no row out of the second level's scope is in the engine once it
// begins.

mod domain;
mod instance;
mod oracle;
mod run;

use milp_core::cut;
use milp_core::cut::families;
use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::cut::settings as cut_settings;
use milp_simplex::row;

const SEEDS: u64 = 2500;

fn settings(rebuild: cut_settings::Rebuild) -> milp_core::cut::settings::Settings {
    let mut settings = milp_core::cut::settings::Settings::default();
    settings.hold.rebuild = rebuild;
    settings
}

// The point the solve ends with, against the brute-force best key; returns the records the
// holds dropped.
fn check(
    instance: &instance::Instance,
    cuts: families::Families,
    pool: milp_core::cut::settings::Settings,
    proposed: cut_settings::Cutoff,
    seed: u64,
) -> u64 {
    let oracle = oracle::Oracle::new(instance.clone());
    let best = oracle.best();
    let was = cut_settings::Cutoff::set(proposed);
    let _ = cut_settings::Cutoff::take_dropped();
    let (found, _) = run::Run::new(instance.clone(), oracle.clone(), cuts, pool).solve();
    let dropped = cut_settings::Cutoff::take_dropped();
    cut_settings::Cutoff::set(was);

    assert_eq!(
        found.map(|point| oracle.key(&point)),
        best,
        "seed {seed}: {instance:?}"
    );
    dropped
}

fn sweep(cuts: families::Families, rebuild: cut_settings::Rebuild) -> u64 {
    (0..SEEDS)
        .map(|seed| {
            let instance = instance::Instance::draw(seed);
            check(
                &instance,
                cuts,
                settings(rebuild),
                cut_settings::Cutoff::Proposed,
                seed,
            )
        })
        .sum()
}

// With rows of the first level's cutoff in the engine when the level ends, the hold drops them,
// and every row derived over them, so no point that ties at the first level is lost.
#[test]
fn rows_of_the_first_levels_cutoff_never_cost_the_second_level_its_best_point() {
    let dropped = sweep(
        families::Families::of(families::Mode::On),
        cut_settings::Rebuild::Needed,
    );

    assert!(dropped > 400, "{dropped} rows dropped at the holds");
}

// The same with the engine rebuilt at every hold, which drops the deactivated rows too and must
// install every held limit again.
#[test]
fn a_rebuild_at_every_hold_keeps_the_best_point() {
    let dropped = sweep(
        families::Families::of(families::Mode::On),
        cut_settings::Rebuild::Always,
    );

    assert!(dropped > 400, "{dropped} rows dropped at the holds");
}

// The same with the tableau family's cuts beside the standard ones, which read every row in the
// engine, the cutoff's included.
#[test]
fn the_tableau_family_over_rows_of_a_cutoff_keeps_the_best_point() {
    let cuts = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    for rebuild in [cut_settings::Rebuild::Needed, cut_settings::Rebuild::Always] {
        let dropped = sweep(cuts, rebuild);
        assert!(dropped > 400, "{dropped} rows dropped at the holds");
    }
}

// The tableau family at the first level's root under the cutoff scope of the incumbent the run
// starts from, each cut replayed from its trace before the pool records it, rebuilding at the
// hold as needed and always: the second level still ends at its best point. Nothing narrows the
// engine's columns at these roots, so a pass reads the boxes the level began with and the run
// ends exactly as under the level scope, at the same point with the same bound; the cutoff
// scope's narrowed reads are covered where a column is narrowed (in the cut round tests).
#[test]
fn the_tableau_family_under_the_cutoff_scope_runs_as_the_level_scope_where_nothing_narrows() {
    let cuts = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    let tableau = milp_core::cut::gomory::settings::Settings {
        scope: gomory_settings::Scope::Cutoff,
        commit: gomory_settings::Commit::Replayed,
        ..Default::default()
    };
    for rebuild in [cut_settings::Rebuild::Needed, cut_settings::Rebuild::Always] {
        for seed in 0..SEEDS {
            let instance = instance::Instance::draw(seed);
            let oracle = oracle::Oracle::new(instance.clone());
            let level = run::Run::new(instance.clone(), oracle.clone(), cuts, settings(rebuild));
            let (found, proven) = level.clone().with_tableau(tableau).solve();
            let (levelled, bound) = level.solve();
            assert_eq!(
                found.as_ref().map(|point| oracle.key(point)),
                oracle.best(),
                "seed {seed}: {instance:?}"
            );
            assert_eq!(
                found.map(|point| oracle.key(&point)),
                levelled.map(|point| oracle.key(&point)),
                "seed {seed}"
            );
            assert_eq!(proven, bound, "seed {seed}");
        }
    }
}

// With no row of a cutoff, a rebuild at every hold drops nothing but the deactivated rows: the
// solve ends at the same point with the same bound as without it.
#[test]
fn a_rebuild_that_drops_nothing_changes_nothing() {
    let cuts = families::Families::of(families::Mode::On);
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let oracle = oracle::Oracle::new(instance.clone());
        let [needed, always] =
            [cut_settings::Rebuild::Needed, cut_settings::Rebuild::Always].map(|rebuild| {
                run::Run::new(instance.clone(), oracle.clone(), cuts, settings(rebuild)).solve()
            });

        assert_eq!(
            needed.0.as_ref().map(|point| oracle.key(point)),
            oracle.best(),
            "seed {seed}"
        );
        assert_eq!(
            needed.0.map(|point| oracle.key(&point)),
            always.0.map(|point| oracle.key(&point)),
            "seed {seed}"
        );
        assert_eq!(needed.1, always.1, "seed {seed}");
    }
}

// Three binaries with x₁ + x₂ + x₃ ≥ 1, the first level x₁ + x₂ + 2x₃, the second −x₁, then
// −x₁ − x₂: the answer holds the first level at 1 and takes x₁ = 1, which a row of the first
// level's cutoff that survived the hold, or a held level row the rebuild lost, would cut off or
// let pass.
#[test]
fn the_counterexample_keeps_its_tied_point() {
    let binaries = vec![(0, 1); 3];
    let rows = vec![(vec![1, 1, 1], row::Range::AtLeast(1))];
    for second in [vec![-1, 0, 0], vec![-1, -1, 0]] {
        let instance = instance::Instance::new(
            binaries.clone(),
            rows.clone(),
            [vec![1, 1, 2], second],
            Vec::new(),
        );
        for rebuild in [cut_settings::Rebuild::Needed, cut_settings::Rebuild::Always] {
            for proposed in [cut_settings::Cutoff::Off, cut_settings::Cutoff::Proposed] {
                let _ = check(
                    &instance,
                    families::Families::of(families::Mode::On),
                    settings(rebuild),
                    proposed,
                    0,
                );
            }
        }
    }
}
