// The calibrated settings' own numbers, pinned: a change to one is a change to every caller that
// solves under them.

use milp_core::control::work;
use milp_search::settings;

#[test]
fn the_calibrated_settings_are_the_measured_ones() {
    let defaults_settings = settings::Settings::default();
    let defaults = milp_core::presolve::settings::Caps::default();

    assert_eq!(defaults_settings.slice, work::Units::new(8_192));
    assert_eq!(defaults_settings.grain, work::Units::new(8_192));
    assert_eq!(
        defaults_settings.ties,
        settings::Ties::Allowance(work::Units::new(524_288))
    );
    assert_eq!(
        defaults_settings.ties.allowance(),
        Some(work::Units::new(8_192 * settings::Ties::GRAINS))
    );
    assert_eq!(settings::Ties::Full.allowance(), None);
    assert_eq!(
        defaults_settings.cuts,
        milp_core::cut::families::Families::of(milp_core::cut::families::Mode::On)
            .with(milp_core::cut::Family::Gomory)
    );
    assert_eq!(
        defaults_settings.presolve,
        milp_core::presolve::settings::Settings {
            mode: milp_core::presolve::settings::Mode::On(
                milp_core::presolve::settings::Caps::new(defaults.rounds(), defaults.effort(), 100)
            ),
            strengthen: milp_core::presolve::settings::Strengthen::On,
        }
    );
    assert!(defaults_settings.heuristics.blocks.on());
    assert!(defaults_settings.heuristics.opendrop.on());
    // The constructions run after the members with no point, only while a level holds no
    // incumbent or one a member found there at least a third above its bound, and once more with their fill ordered by cost with row pressure breaking ties,
    // then by tight rows' pressure, where none gave such a level a point.
    assert!(defaults_settings.heuristics.steered.after());
    assert_eq!(
        defaults_settings.heuristics.steered,
        milp_search::member::steered::Settings {
            arm: milp_search::member::steered::Arm::Unsteered,
            gate: milp_search::member::steered::gate::Gate::Gapped {
                above: milp_core::model::ratio::Ratio::new(1, 3).unwrap(),
                by: milp_search::member::steered::gate::By::Member,
            },
            held: milp_search::member::steered::gate::Held::Unstarted,
            pass: milp_search::member::steered::after::After {
                stop: milp_search::member::steered::after::Stop::Rival,
                order: milp_search::member::steered::after::Order::ShortfallLast,
                share: Some(milp_core::model::ratio::Ratio::new(1, 2).unwrap()),
                entries: Some(16_000_000),
                fallback: milp_search::member::steered::after::Fallback::Pressed {
                    tied: milp_search::member::steered::after::Tied::First,
                    weight: milp_search::member::steered::after::Weight::Tight,
                    backtracks: 1_024,
                },
                ..milp_search::member::steered::after::After::default()
            },
        }
    );
    // The passes past every share run within their own structural caps without scaling off job budget.
    assert_eq!(
        defaults_settings.schedule.past,
        milp_core::control::schedule::Past::Unbounded
    );
    assert_eq!(
        defaults_settings.weights,
        milp_core::control::work::Weights::default()
    );
    assert_eq!(
        defaults_settings.search,
        milp_search::tree::settings::Settings {
            lp: milp_search::tree::settings::Lp {
                raise: milp_simplex::engine::settings::Raise::Steps,
                devex: milp_simplex::engine::settings::Devex::Account,
                scaling: milp_simplex::engine::settings::Scaling::Equilibrated,
                ..milp_search::tree::settings::Lp::default()
            },
            branching: milp_search::tree::settings::Branching {
                lookahead_schedule: milp_search::tree::settings::LookaheadSchedule::Fixed,
                thrift: milp_search::tree::settings::Thrift::Off,
                node_probe_cap: milp_search::tree::settings::NodeProbeCap::Off,
                hybrid: milp_search::tree::settings::HybridMode::UnobservedOnly,
                ..milp_search::tree::settings::Branching::default()
            },
            diving: milp_search::tree::settings::Diving {
                early: milp_search::tree::settings::Nodes::new(8),
                until: milp_search::tree::settings::Nodes::new(64),
                budget: work::Units::new(32_768),
                grains: milp_search::tree::settings::Scale::new(4),
                rapid: milp_search::tree::propagate::Switch::On,
                rapid_starts: milp_search::tree::settings::RapidStarts::Extended,
                lp_jump: milp_search::tree::propagate::Switch::On,
                scaled_polish: milp_search::tree::propagate::Switch::On,
                ..milp_search::tree::settings::Diving::default()
            },
            frontier: milp_search::tree::settings::Frontier {
                rins: milp_search::tree::settings::tree::Tree::rins(
                    milp_search::tree::settings::Nodes::new(32),
                    milp_search::tree::settings::Nodes::new(8),
                    milp_search::tree::settings::Nodes::new(8),
                    milp_core::model::ratio::Ratio::new(1, 10).unwrap(),
                    defaults_settings.grain,
                ),
                tree_rens: milp_search::tree::settings::tree::TreeRens::Periodic {
                    start: milp_search::tree::settings::Nodes::new(1),
                    period: milp_search::tree::settings::Nodes::new(8),
                    max_runs: 8,
                    grains: 32,
                },
                polish_gap: milp_search::tree::propagate::Switch::On,
                early_rins: milp_search::tree::propagate::Switch::On,
                restarts: milp_search::tree::settings::Restarts::Bounded {
                    max_restarts: 4,
                    cooldown_nodes: 256,
                    min_activity: 64,
                },
                ..milp_search::tree::settings::Frontier::default()
            },
            propagation: milp_search::tree::settings::Propagation {
                store: milp_search::tree::propagate::Settings {
                    implications: milp_search::tree::propagate::Switch::On,
                    cliques: milp_search::tree::propagate::Switch::On,
                    level: milp_search::tree::propagate::Mode::Level,
                    build: milp_search::tree::propagate::Build::After(8),
                    ..milp_search::tree::propagate::Settings::default()
                },
                hold: milp_search::tree::settings::HoldPropagate::On,
                rc_propagate: milp_search::tree::propagate::Switch::On,
                conflict: milp_search::conflict::Settings {
                    proofs: milp_search::conflict::Switch::On,
                    objective: milp_search::conflict::Switch::On,
                    children: milp_search::conflict::Children::Skipped,
                    levels: milp_search::conflict::Levels::Last,
                    clauses: milp_search::conflict::Learning::On,
                    ..milp_search::conflict::Settings::default()
                },
                ..milp_search::tree::settings::Propagation::default()
            },
            level: milp_search::tree::settings::Level {
                lend: milp_search::tree::settings::Lend::Undecided,
                run_on: milp_search::tree::settings::RunOn::Near {
                    steps: 32,
                    most: None,
                    part: None
                },
                root_sprint: milp_search::tree::propagate::Switch::On,
                pump: milp_search::tree::pump::Settings {
                    seat: milp_search::tree::pump::Seat::RootLp,
                    work: 2,
                    ..milp_search::tree::pump::Settings::feasibility()
                },
                submit_per_64: 64,
                ..milp_search::tree::settings::Level::default()
            },
            effort: milp_search::effort::EffortMode::Adaptive(
                milp_search::effort::EffortSpec::default()
            ),
        }
    );
    // The search's own defaults stay off, which is what a written form without the keys reads as.
    assert_eq!(
        milp_search::tree::settings::Settings::default()
            .branching
            .thrift,
        milp_search::tree::settings::Thrift::Off
    );
    assert_eq!(
        milp_search::tree::settings::Settings::default().level.lend,
        milp_search::tree::settings::Lend::Open
    );
    assert_eq!(
        milp_search::tree::settings::Settings::default()
            .level
            .run_on,
        milp_search::tree::settings::RunOn::Off
    );
    // The neighbourhood runs at every level with half the level's work, up to 128 grains, as its
    // cap, and a child that fixes under 17/20 of its integer columns and leaves at least 1,000
    // free stops after 16 grains with no point, and a carried reference is left alone once the
    // child at the level that lent it spent its whole cap with no point and the later child
    // would be given less; its own default is the last level alone, an eighth up to 64 grains, its children
    // never stop for want of a point and it reads every carried reference.
    assert_eq!(
        defaults_settings.heuristics.neighbourhood,
        milp_search::member::neighbourhood::Settings {
            switch: milp_search::member::neighbourhood::Switch::On,
            part: milp_core::model::ratio::Ratio::new(1, 2).unwrap(),
            floor: milp_core::model::ratio::Ratio::new(1, 4).unwrap(),
            grains: 128,
            levels: milp_search::member::neighbourhood::Levels::Every,
            stall: milp_search::member::neighbourhood::Stall::After {
                grains: 16,
                below: milp_core::model::ratio::Ratio::new(17, 20).unwrap(),
                free: 1_000,
            },
            spent: milp_search::member::neighbourhood::Spent::Smaller,
            soft_rins: milp_search::tree::propagate::Switch::On,
            local_branching: milp_search::tree::propagate::Switch::On,
            proximity: milp_search::tree::propagate::Switch::On,
            radius: milp_search::member::neighbourhood::Radius::DEFAULT,
            ..milp_search::member::neighbourhood::Settings::default()
        }
    );
    assert_eq!(
        milp_search::member::neighbourhood::Settings::default().stall,
        milp_search::member::neighbourhood::Stall::Off
    );
    assert_eq!(
        milp_search::member::neighbourhood::Settings::default().spent,
        milp_search::member::neighbourhood::Spent::Off
    );
    assert_eq!(
        milp_search::member::neighbourhood::Settings::default().levels,
        milp_search::member::neighbourhood::Levels::Last
    );
    assert_eq!(
        (
            milp_search::member::neighbourhood::Settings::default().part,
            milp_search::member::neighbourhood::Settings::default().grains
        ),
        (milp_core::model::ratio::Ratio::new(1, 8).unwrap(), 64)
    ); // The passes after the members: the move reads up to 32 times the problem's entries, and the
    // improvement and the drop pass run once more where a later pass lowered the value; their own
    // default is every pass on, the move at 16, and no second run, which a form without the key
    // reads as.
    assert_eq!(
        defaults_settings.heuristics.polish,
        milp_search::member::polish::Settings {
            move_readings: 32,
            again: milp_search::member::polish::Again::Unmoved,
            first: milp_search::member::polish::First::Lowered,
            guided_repair: milp_search::member::guided_repair::Switch::On,
            rescue: milp_search::member::rescue::Switch::On,
            ..milp_search::member::polish::Settings::default()
        }
    );
    assert_eq!(
        milp_search::member::polish::Settings::default(),
        milp_search::member::polish::Settings {
            seed: milp_search::member::polish::Switch::On,
            improve: milp_search::member::polish::Switch::On,
            moves: milp_search::member::polish::Switch::On,
            seed_readings: 8,
            improve_readings: 16,
            move_readings: 16,
            order: milp_search::member::polish::Order::Improve,
            again: milp_search::member::polish::Again::Off,
            first: milp_search::member::polish::First::Unlowered,
            draw: milp_search::member::polish::Draw {
                passes: milp_search::member::polish::Passes::Off,
                gate: milp_search::member::polish::Gate::Any,
                cap: None,
            },
            guided_repair: milp_search::member::guided_repair::Switch::Off,
            rescue: milp_search::member::rescue::Switch::Off,
        }
    );
}
