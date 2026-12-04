use milp_core::control::work;
use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::model::ratio;
use milp_search::member::steered::after;
use milp_search::member::{blocks, first_point, opendrop, polish, steered};
use milp_search::settings;

// The calibrated settings.
pub fn calibrated() -> settings::Settings {
    settings::Settings::default()
}

// The settings with no level run on past its share, for the checks that read how the slices
// within a share are spread among the members: a run-on hands the search slices past it, which
// such a check would read as the share's.
pub fn within(settings: settings::Settings) -> settings::Settings {
    settings::Settings {
        search: milp_search::tree::settings::Settings {
            level: milp_search::tree::settings::Level {
                run_on: milp_search::tree::settings::RunOn::Off,
                ..settings.search.level
            },
            ..settings.search
        },
        ..settings
    }
}

// The calibrated settings with the blocks member off: the member closes most small levels in one
// pass before the search runs, so with it on these checks would see few roots.
pub fn searched() -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        heuristics: settings::Heuristics {
            blocks: blocks::Settings {
                switch: blocks::Switch::Off,
                ..defaults.heuristics.blocks
            },
            ..defaults.heuristics
        },
        ..defaults
    }
}

// The searched settings with no other member or pre-search/in-tree heuristic handing the state a
// point beside the search.
pub fn bounding() -> settings::Settings {
    let base = searched();
    settings::Settings {
        heuristics: settings::Heuristics {
            first_point: first_point::Settings::default(),
            ..base.heuristics
        },
        search: milp_search::tree::settings::Settings {
            frontier: milp_search::tree::settings::Frontier {
                rins: milp_search::tree::settings::tree::Tree::Off,
                ..base.search.frontier
            },
            level: milp_search::tree::settings::Level {
                pump: milp_search::tree::pump::Settings::default(),
                ..base.search.level
            },
            ..base.search
        },
        ..base
    }
}

// The calibrated settings with the search's presolve kept wherever it runs.
pub fn presolved() -> settings::Settings {
    settings::Settings {
        presolve: milp_core::presolve::settings::Settings::on(),
        ..calibrated()
    }
}

// The tableau family's pass beside the standard families, under a limit of its own, run in each
// root's first round on up to 100 candidates, its cuts kept as `progress` says. The gate and the
// cap are pinned, so the arm stays the first-round pass whatever the calibrated preset sets.
pub fn tableau(
    settings: settings::Settings,
    progress: gomory_settings::Progress,
) -> settings::Settings {
    settings::Settings {
        cuts: settings.cuts.with(milp_core::cut::Family::Gomory),
        gomory: milp_core::cut::gomory::settings::Settings {
            candidates: gomory_settings::Count::new(100),
            limit: milp_core::cut::gomory::settings::Limit::Own(ratio::Ratio::new(1, 1).unwrap()),
            progress,
            room: gomory_settings::Room::Always,
            ..settings.gomory
        },
        ..settings
    }
}

// The settings with the tableau family off, the standard families alone.
pub fn untableau(settings: settings::Settings) -> settings::Settings {
    settings::Settings {
        cuts: settings.cuts.without(milp_core::cut::Family::Gomory),
        ..settings
    }
}

// The calibrated settings with the last level's tie search cut at its proof.
pub fn cut_at_proof() -> settings::Settings {
    settings::Settings {
        ties: settings::Ties::Allowance(work::Units::new(0)),
        ..calibrated()
    }
}

// The calibrated settings with every level's variable upper bound rows held out of its root LP
// before the first chunk, no loaded row held out again in place of the switch and a switched LP
// read by its bound.
pub fn held_out() -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        search: milp_search::tree::settings::Settings {
            lp: milp_search::tree::settings::Lp {
                holdout: milp_search::tree::holdout::Settings {
                    gate: milp_search::tree::holdout::Gate::Bare,
                    min_rows: milp_search::tree::holdout::Count::new(0),
                    min_share: ratio::Ratio::ZERO,
                    again: milp_search::tree::holdout::Again::Off,
                    fallback: milp_search::tree::holdout::Stall::Bound,
                    ..defaults.search.lp.holdout
                },
                ..defaults.search.lp
            },
            ..defaults.search
        },
        ..defaults
    }
}

// The same with the rows deactivated in place of a new engine at the switch.
pub fn held_in_place() -> settings::Settings {
    let held = held_out();
    settings::Settings {
        search: milp_search::tree::settings::Settings {
            lp: milp_search::tree::settings::Lp {
                holdout: milp_search::tree::holdout::Settings {
                    hold: milp_search::tree::holdout::Hold::InPlace,
                    ..held.search.lp.holdout
                },
                ..held.search.lp
            },
            ..held.search
        },
        ..held
    }
}

// The calibrated settings with the steered constructions run after the members under no point at
// every level, each capped by `share` of the work the level spent where one is given, all of them
// run in the order a publication queues them.
pub fn after(share: Option<ratio::Ratio>) -> settings::Settings {
    stopped(
        share,
        after::After::default().stop,
        after::After::default().order,
    )
}

// The constructions after the members as `after` runs them, with the stop and the order given.
pub fn stopped(
    share: Option<ratio::Ratio>,
    stop: after::Stop,
    order: after::Order,
) -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                arm: steered::Arm::Unsteered,
                gate: steered::gate::Gate::Always,
                pass: steered::after::After {
                    share,
                    stop,
                    order,
                    ..defaults.heuristics.steered.pass
                },
                ..defaults.heuristics.steered
            },
            ..defaults.heuristics
        },
        ..defaults
    }
}

// The calibrated settings with no constructions after the members.
pub fn unpassed() -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings::default(),
            ..defaults.heuristics
        },
        ..defaults
    }
}

// The calibrated settings with the drop pass on or off.
// The calibrated settings with blocks and guided repair off and the drop pass set to `switch`, so
// the drop pass is reached on the small prefix fixtures rather than already closed before it runs.
pub fn dropping(switch: opendrop::Switch) -> settings::Settings {
    let defaults = searched();
    settings::Settings {
        heuristics: settings::Heuristics {
            opendrop: opendrop::Settings {
                switch,
                ..defaults.heuristics.opendrop
            },
            polish: polish::Settings {
                guided_repair: milp_search::member::guided_repair::Switch::Off,
                ..defaults.heuristics.polish
            },
            ..defaults.heuristics
        },
        ..defaults
    }
}

// The searched settings with no cut family, no presolve, no drop pass and the Lagrangian method
// off: branch-and-bound over the program's own rows, a proof by another path than the calibrated
// session's, for a reference optimum.
pub fn plain() -> settings::Settings {
    let defaults = searched();
    settings::Settings {
        cuts: milp_core::cut::families::Families::of(milp_core::cut::families::Mode::Off),
        presolve: milp_core::presolve::settings::Settings::off(),
        heuristics: settings::Heuristics {
            opendrop: opendrop::Settings {
                switch: opendrop::Switch::Off,
                ..defaults.heuristics.opendrop
            },
            ..defaults.heuristics
        },
        ..defaults
    }
}

// The calibrated settings with every kind priced apart from the rest: a completion's run and
// reuse, the column stage's screen, the cut loop preparation's structure and the engine's
// objective and exact bound passes, each at a weight of its own.
pub fn priced() -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        weights: work::Weights {
            completion_run: 40,
            completion_kept: Some(2),
            screen_per_64: 8,
            structure_per_64: 30,
            classification_per_64: 20,
            objective_per_1024: Some(2),
            bound_per_64: Some(4),
            ..defaults.weights
        },
        ..defaults
    }
}

// The calibrated settings with the allowance for work past every share given.
pub fn past(past: milp_core::control::schedule::Past) -> settings::Settings {
    let defaults = calibrated();
    settings::Settings {
        schedule: milp_core::control::schedule::Settings {
            past,
            ..defaults.schedule
        },
        ..defaults
    }
}

// The settings given with the construction's rival before the steered constructions off, so a
// level its members leave with no incumbent reaches them with none, the second run of the passes
// after the members as `again` says and a first incumbent found after the move read as `first`
// says.
pub fn unseeded(
    settings: settings::Settings,
    again: polish::Again,
    first: polish::First,
) -> settings::Settings {
    settings::Settings {
        heuristics: settings::Heuristics {
            polish: polish::Settings {
                seed: polish::Switch::Off,
                again,
                first,
                ..settings.heuristics.polish
            },
            ..settings.heuristics
        },
        ..settings
    }
}

// The settings given with a first incumbent found after the move read as `first` says.
pub fn firsts(settings: settings::Settings, first: polish::First) -> settings::Settings {
    settings::Settings {
        heuristics: settings::Heuristics {
            polish: polish::Settings {
                first,
                ..settings.heuristics.polish
            },
            ..settings.heuristics
        },
        ..settings
    }
}

// The settings given with the passes after the members named drawing from the job's allowance for
// work past every share, on the levels the gate admits.
pub fn drawn(
    settings: settings::Settings,
    passes: polish::Passes,
    gate: polish::Gate,
) -> settings::Settings {
    settings::Settings {
        heuristics: settings::Heuristics {
            polish: polish::Settings {
                draw: polish::Draw {
                    passes,
                    gate,
                    cap: None,
                },
                ..settings.heuristics.polish
            },
            ..settings.heuristics
        },
        ..settings
    }
}
