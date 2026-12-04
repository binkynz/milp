// The core solve on small integer programs with the tableau family's cuts held to a limit of
// their own and kept only when they raise the root's bound: the answer is the best point, as
// trying every point of the boxes finds it, and wherever the check rejects the pass the search
// runs as without the family, outside the check's own work.

pub(crate) mod domain;
pub(crate) mod instance;
mod lent;
pub(crate) mod oracle;
mod run;
mod watch;

use milp_core::cut;
use milp_core::cut::families;
use milp_core::cut::gomory::settings;
use milp_core::model::ratio;
use milp_search::tree::settings as search_settings;

const SEEDS: u64 = 600;

fn checked(progress: settings::Progress) -> settings::Settings {
    settings::Settings {
        limit: settings::Limit::Own(ratio::Ratio::new(1, 1).unwrap()),
        progress,
        ..settings::Settings::default()
    }
}

// Where every check rejected its pass, the events, from the level's opening to its end, are
// the same as without the family, and so are the nodes; the pivots differ by exactly the
// checks' own, and the work by at least the checks' own (beside the pass's reading).
#[test]
fn a_rejected_pass_leaves_the_search_as_without_the_family() {
    for progress in [settings::Progress::Grid] {
        let (mut rejected, mut kept) = (0, 0);
        for seed in 0..SEEDS {
            let instance = instance::Instance::draw(seed);
            let best = oracle::Oracle::new(instance.clone()).best();
            let default = run::Solved::run(
                &instance,
                families::Families::of(families::Mode::On),
                settings::Settings::default(),
            );
            let ours = run::Solved::run(
                &instance,
                families::Families::of(families::Mode::On).with(cut::Family::Gomory),
                checked(progress),
            );
            assert_eq!(default.value, best, "seed {seed}: {instance:?}");
            assert_eq!(ours.value, best, "seed {seed}, {progress:?}: {instance:?}");
            if ours.tried.is_empty() {
                continue;
            }
            if ours.kept() {
                assert!(ours.tried.iter().any(|tried| tried.verdict == "kept"));
                kept += 1;
                continue;
            }
            assert!(ours.tried.iter().all(|tried| tried.verdict == "rejected"));
            rejected += 1;

            let (pivots, work) = ours.tried.iter().fold((0, 0), |(pivots, work), tried| {
                (pivots + tried.pivots, work + tried.work)
            });
            assert_eq!(ours.events, default.events, "seed {seed}: {instance:?}");
            assert_eq!(ours.bound, default.bound, "seed {seed}");
            assert_eq!(ours.tally.nodes(), default.tally.nodes(), "seed {seed}");
            assert_eq!(
                ours.tally.pivots() - pivots,
                default.tally.pivots(),
                "seed {seed}: {instance:?}"
            );
            assert!(
                ours.spent.get() >= default.spent.get() + work,
                "seed {seed}"
            );
        }

        assert!(
            rejected > 30 && kept > 30,
            "{progress:?}: {rejected} rejected, {kept} kept"
        );
    }
}

// Under a gate that waits for more work than the root's loop spends, the search runs exactly as
// without the family, its events, bound, tallies and work all the same; under one that waits for
// none, as with no gate. Under a stall gate the pass runs where the loop would end, the answer is
// the best point, and where its check rejects the pass the search runs as without the family,
// outside the check's own work and the pass's reading.
#[test]
fn a_gated_pass_reads_only_the_work_spent() {
    let gated = |room| settings::Settings {
        room,
        ..checked(settings::Progress::Grid)
    };
    let with = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    let (mut checks, mut stalled) = (0, 0);
    for seed in 0..SEEDS / 2 {
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        let default = run::Solved::run(
            &instance,
            families::Families::of(families::Mode::On),
            settings::Settings::default(),
        );
        let always = run::Solved::run(&instance, with, checked(settings::Progress::Grid));
        let never = gated(settings::Room::After(settings::Count::new(u32::MAX)));
        let never = run::Solved::run(&instance, with, never);
        let first = run::Solved::run(
            &instance,
            with,
            gated(settings::Room::After(settings::Count::new(0))),
        );
        assert!(never.tried.is_empty(), "seed {seed}");
        assert_eq!(never.value, default.value, "seed {seed}: {instance:?}");
        assert_eq!(never.events, default.events, "seed {seed}: {instance:?}");
        assert_eq!(never.bound, default.bound, "seed {seed}");
        assert_eq!(never.tally, default.tally, "seed {seed}: {instance:?}");
        assert_eq!(never.spent, default.spent, "seed {seed}");
        assert_eq!(first.value, always.value, "seed {seed}: {instance:?}");
        assert_eq!(first.events, always.events, "seed {seed}: {instance:?}");
        assert_eq!(first.bound, always.bound, "seed {seed}");
        assert_eq!(first.tally, always.tally, "seed {seed}: {instance:?}");
        assert_eq!(first.spent, always.spent, "seed {seed}");
        checks += usize::from(!always.tried.is_empty());

        let stall = run::Solved::run(&instance, with, gated(settings::Room::Stall));
        assert_eq!(stall.value, best, "seed {seed}: {instance:?}");
        if stall.tried.is_empty() || stall.kept() {
            stalled += usize::from(!stall.tried.is_empty());
            continue;
        }
        stalled += 1;
        let pivots: u64 = stall.tried.iter().map(|tried| tried.pivots).sum();
        assert_eq!(stall.events, default.events, "seed {seed}: {instance:?}");
        assert_eq!(stall.bound, default.bound, "seed {seed}");
        assert_eq!(stall.tally.nodes(), default.tally.nodes(), "seed {seed}");
        assert_eq!(
            stall.tally.pivots() - pivots,
            default.tally.pivots(),
            "seed {seed}: {instance:?}"
        );
    }

    assert!(
        checks > 30 && stalled > 2,
        "{checks} checked in the first round, {stalled} at the stall"
    );
}

// A share gate of none runs the search as without the family, and the pass gated on half the
// root's work, or with its work charged to the level and run where the loop would end, answers
// at the best point.
#[test]
fn a_share_gate_and_charged_work_answer_at_the_best_value() {
    let gated = |room, aside| settings::Settings {
        room,
        aside,
        ..checked(settings::Progress::Grid)
    };
    let with = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
    let half = ratio::Ratio::new(1, 2).unwrap();
    let mut checks = 0;
    for seed in 0..SEEDS / 2 {
        let instance = instance::Instance::draw(seed);
        let best = oracle::Oracle::new(instance.clone()).best();
        let default = run::Solved::run(
            &instance,
            families::Families::of(families::Mode::On),
            settings::Settings::default(),
        );
        let none = gated(
            settings::Room::Share(ratio::Ratio::ZERO),
            settings::Aside::Apart,
        );
        let never = run::Solved::run(&instance, with, none);
        assert!(never.tried.is_empty(), "seed {seed}");
        assert_eq!(never.value, default.value, "seed {seed}: {instance:?}");
        assert_eq!(never.events, default.events, "seed {seed}: {instance:?}");
        assert_eq!(never.tally, default.tally, "seed {seed}: {instance:?}");
        assert_eq!(never.spent, default.spent, "seed {seed}");
        for settings in [
            gated(settings::Room::Share(half), settings::Aside::Charged),
            gated(settings::Room::Stall, settings::Aside::Charged),
        ] {
            let run = run::Solved::run(&instance, with, settings);
            assert_eq!(run.value, best, "seed {seed}: {instance:?}");
            checks += usize::from(!run.tried.is_empty());
        }
    }

    assert!(checks > 30, "{checks} checked");
}

// With the root LP's first optimum lent, the search takes every action and charges every unit as
// it does lending the settled root's point alone, and answers the same; it lends the settled
// root's point wherever that one stands, and before it, from the end of the root LP on, a point
// of the root's relaxation where the settled root's alone lends none.
#[test]
fn the_root_lps_first_optimum_is_lent_before_the_tree_and_moves_nothing() {
    let mut earlier = 0;
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let open = lent::Lent::run(&instance, search_settings::Lend::Open);
        let finished = lent::Lent::run(&instance, search_settings::Lend::Finished);
        assert_eq!(open.value, finished.value, "seed {seed}: {instance:?}");
        assert_eq!(open.slices.len(), finished.slices.len(), "seed {seed}");
        let mut since = false;
        for ((reported, settled, _), (ours, lent, _)) in open.slices.iter().zip(&finished.slices) {
            assert_eq!(reported, ours, "seed {seed}: {instance:?}");
            match (settled, lent) {
                (Some(settled), Some(lent)) => assert_eq!(settled, lent, "seed {seed}"),
                (None, Some(lent)) => {
                    assert!(instance.relaxes(lent), "seed {seed}: {lent:?}");
                    earlier += 1;
                }
                (None, None) => assert!(!since, "seed {seed}: a lent point withdrawn"),
                (Some(_), None) => panic!("seed {seed}: the settled root's point not lent"),
            }
            since |= lent.is_some();
        }
    }

    assert!(earlier > SEEDS, "{earlier} slices lent a point early");
}

// With the root LP's first optimum lent only while the level is undecided, the search takes every
// action and charges every unit as it does under either other rule, and answers the same; at
// every slice's end it lends what lending the first optimum at every level lends while the level
// is undecided, and what lending the settled root's point alone lends once it is decided.
#[test]
fn the_root_lps_first_optimum_is_lent_only_while_the_level_is_undecided() {
    let mut decided = 0;
    for seed in 0..SEEDS {
        let instance = instance::Instance::draw(seed);
        let open = lent::Lent::run(&instance, search_settings::Lend::Open);
        let finished = lent::Lent::run(&instance, search_settings::Lend::Finished);
        let undecided = lent::Lent::run(&instance, search_settings::Lend::Undecided);
        assert_eq!(open.value, undecided.value, "seed {seed}: {instance:?}");
        assert_eq!(open.slices.len(), undecided.slices.len(), "seed {seed}");
        let slices = open
            .slices
            .iter()
            .zip(&finished.slices)
            .zip(&undecided.slices);
        for (((reported, settled, _), (_, early, _)), (ours, lent, open)) in slices {
            assert_eq!(reported, ours, "seed {seed}: {instance:?}");
            match open {
                true => assert_eq!(lent, early, "seed {seed}"),
                false => {
                    assert_eq!(lent, settled, "seed {seed}");
                    decided += usize::from(early.is_some() && settled.is_none());
                }
            }
        }
    }

    assert!(decided > 0, "no decided level lent a first optimum early");
}
