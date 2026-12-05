#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// The settings' written forms against settings objects taken from bundles recorded before the
// forms lived here, with the caller's own keys taken out: each must read, rebuild and write back
// to the text it was read from, whatever the defaults have become since.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use milp_core::control::work;
use milp_core::lp::pivots;
use milp_search::member::neighbourhood;
use milp_search::settings;
use milp_search::settings::written;
use milp_search::settings::written::{blocks, toggle};
use milp_search::tree::settings as search_settings;

mod bookkept;
mod gapped;
mod gated;
mod held;
mod priced;
mod probing;
mod tree;

// A caller with no key of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Bare {}

// A caller with one key of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Own {
    own: toggle::Toggle,
}

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/written/data")
}

fn recorded(name: &str) -> String {
    fs::read_to_string(directory().join(format!("{name}.json")))
        .unwrap()
        .trim_end()
        .to_owned()
}

fn recorded_base(name: &str) -> String {
    recorded(name)
}

fn read(text: &str) -> written::Settings<Bare> {
    serde_json::from_str(text).unwrap()
}

// The recorded text with one line replaced.
fn edited(name: &str, from: &str, to: &str) -> String {
    let text = recorded(name);
    assert_eq!(text.matches(from).count(), 1, "{from}");

    text.replacen(from, to, 1)
}

fn edited_base(name: &str, from: &str, to: &str) -> String {
    let text = recorded_base(name);
    assert_eq!(text.matches(from).count(), 1, "{from}");

    text.replacen(from, to, 1)
}

#[test]
fn conflict_clauses_setting_omits_when_off_roundtrips_when_on_and_stays_off_when_certified() {
    let defaults = settings::Settings::default();
    assert_eq!(
        defaults.search.propagation.conflict.clauses,
        milp_search::conflict::Learning::On
    );
    let written_on = written::Settings::of(&defaults, Bare {});
    let json_on = serde_json::to_string_pretty(&written_on).unwrap();
    assert!(
        json_on.contains("\"clauses\": \"on\""),
        "On must serialize explicitly"
    );
    let parsed: written::Settings<Bare> = serde_json::from_str(&json_on).unwrap();
    assert_eq!(parsed.rebuild().unwrap(), defaults);

    let mut without_clauses = defaults;
    without_clauses.search.propagation.conflict.clauses = milp_search::conflict::Learning::Off;
    let written_off = written::Settings::of(&without_clauses, Bare {});
    let json_off = serde_json::to_string_pretty(&written_off).unwrap();
    assert!(
        !json_off.contains("\"clauses\""),
        "Off must be omitted from written conflict JSON"
    );
    let parsed_off: written::Settings<Bare> = serde_json::from_str(&json_off).unwrap();
    assert_eq!(parsed_off.rebuild().unwrap(), without_clauses);

    // Certified settings MUST force clauses Off even when built from settings with clauses On.
    let cert = defaults.certified(milp_core::control::memory::Bytes::new(16 << 20));
    assert_eq!(
        cert.search.propagation.conflict.clauses,
        milp_search::conflict::Learning::Off
    );
}

#[test]
fn hold_propagate_setting_omits_when_off_roundtrips_when_on_and_stays_off_when_certified() {
    let defaults = settings::Settings::default();
    assert_eq!(
        defaults.search.propagation.hold,
        search_settings::HoldPropagate::On
    );
    let written_on = written::Settings::of(&defaults, Bare {});
    let json_on = serde_json::to_string_pretty(&written_on).unwrap();
    assert!(
        json_on.contains("\"hold_propagate\": \"on\""),
        "On must serialize explicitly"
    );
    let parsed: written::Settings<Bare> = serde_json::from_str(&json_on).unwrap();
    assert_eq!(parsed.rebuild().unwrap(), defaults);

    let mut without_hold_probe = defaults;
    without_hold_probe.search.propagation.hold = search_settings::HoldPropagate::Off;
    let written_off = written::Settings::of(&without_hold_probe, Bare {});
    let json_off = serde_json::to_string_pretty(&written_off).unwrap();
    assert!(
        !json_off.contains("\"hold_propagate\""),
        "Off must be omitted from written search JSON"
    );
    let parsed_off: written::Settings<Bare> = serde_json::from_str(&json_off).unwrap();
    assert_eq!(parsed_off.rebuild().unwrap(), without_hold_probe);

    // Explicit `"hold_propagate": "off"` must deserialize equal to written_off.
    let json_explicit_off = json_on.replacen(
        "\"hold_propagate\": \"on\"",
        "\"hold_propagate\": \"off\"",
        1,
    );
    let parsed_explicit_off: written::Settings<Bare> =
        serde_json::from_str(&json_explicit_off).unwrap();
    assert_eq!(parsed_explicit_off, written_off);
    assert_eq!(parsed_explicit_off.rebuild().unwrap(), without_hold_probe);

    // Certified settings MUST force hold_propagate Off even when built from settings with On.
    let cert = defaults.certified(milp_core::control::memory::Bytes::new(16 << 20));
    assert_eq!(
        cert.search.propagation.hold,
        search_settings::HoldPropagate::Off
    );
}

#[test]
fn guided_repair_setting_omits_when_off_roundtrips_when_on_and_stays_off_when_certified() {
    use milp_search::member::guided_repair;

    let defaults = settings::Settings::default();
    assert_eq!(
        defaults.heuristics.polish.guided_repair,
        guided_repair::Switch::On
    );
    let written_on = written::Settings::of(&defaults, Bare {});
    let json_on = serde_json::to_string_pretty(&written_on).unwrap();
    assert!(
        json_on.contains("\"guided_repair\": \"on\""),
        "On must serialize explicitly"
    );
    let parsed: written::Settings<Bare> = serde_json::from_str(&json_on).unwrap();
    assert_eq!(parsed.rebuild().unwrap(), defaults);

    let mut without_guided = defaults;
    without_guided.heuristics.polish.guided_repair = guided_repair::Switch::Off;
    let written_off = written::Settings::of(&without_guided, Bare {});
    let json_off = serde_json::to_string_pretty(&written_off).unwrap();
    assert!(
        !json_off.contains("\"guided_repair\""),
        "Off must be omitted from written polish JSON"
    );
    let parsed_off: written::Settings<Bare> = serde_json::from_str(&json_off).unwrap();
    assert_eq!(parsed_off.rebuild().unwrap(), without_guided);

    // Certified settings MUST force guided_repair Off even when built from settings with it On.
    let cert = defaults.certified(milp_core::control::memory::Bytes::new(16 << 20));
    assert_eq!(
        cert.heuristics.polish.guided_repair,
        guided_repair::Switch::Off
    );
}

#[test]
fn rescue_setting_omits_when_off_roundtrips_when_on_and_stays_off_when_certified() {
    use milp_search::member::rescue;

    let defaults = settings::Settings::default();
    assert_eq!(defaults.heuristics.polish.rescue, rescue::Switch::On);
    let written_on = written::Settings::of(&defaults, Bare {});
    let json_on = serde_json::to_string_pretty(&written_on).unwrap();
    assert!(
        json_on.contains("\"rescue\": \"on\""),
        "On must serialize explicitly"
    );
    let parsed: written::Settings<Bare> = serde_json::from_str(&json_on).unwrap();
    assert_eq!(parsed.rebuild().unwrap(), defaults);

    let mut without_rescue = defaults;
    without_rescue.heuristics.polish.rescue = rescue::Switch::Off;
    let written_off = written::Settings::of(&without_rescue, Bare {});
    let json_off = serde_json::to_string_pretty(&written_off).unwrap();
    assert!(
        !json_off.contains("\"rescue\""),
        "Off must be omitted from written polish JSON"
    );
    let parsed_off: written::Settings<Bare> = serde_json::from_str(&json_off).unwrap();
    assert_eq!(parsed_off.rebuild().unwrap(), without_rescue);

    let cert = defaults.certified(milp_core::control::memory::Bytes::new(16 << 20));
    assert_eq!(cert.heuristics.polish.rescue, rescue::Switch::Off);

    let no_heur = defaults.without_heuristics();
    assert_eq!(no_heur.heuristics.polish.rescue, rescue::Switch::Off);
}

#[test]
fn every_recorded_form_reads_rebuilds_and_writes_back_its_text() {
    let mut names: Vec<String> = fs::read_dir(directory())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| path.file_stem().unwrap().to_string_lossy().to_string())
        .filter(|name| name != "early")
        .collect();
    names.sort();
    assert_eq!(names.len(), 48);

    for name in names {
        let text = recorded(&name);
        let form = read(&text);
        let rebuilt = form.rebuild().unwrap();
        let written_back = written::Settings::of(&rebuilt, Bare {});

        assert_eq!(written_back.rebuild().unwrap(), rebuilt, "{name}");
        if name == "calibrated" {
            assert_eq!(serde_json::to_string_pretty(&form).unwrap(), text, "{name}");
            assert_eq!(written_back, form, "{name}");
        }
    }
}

// The calibrated settings write the recorded text, with no key for the blocks member; a form with
// no such key reads the member as this literal, so a change to the calibrated caps shows here
// rather than in how a recorded bundle replays.
#[test]
fn the_calibrated_settings_write_the_recorded_text_and_the_blocks_member_no_key() {
    let defaults = settings::Settings::default();
    let form = written::Settings::of(&defaults, Bare {});
    let text = serde_json::to_string_pretty(&form).unwrap();

    assert!(!text.contains("blocks"));
    assert_eq!(read(&text).rebuild().unwrap(), defaults);

    let historical = recorded("calibrated");
    let rebuilt_historical = read(&historical).rebuild().unwrap();
    assert_eq!(
        serde_json::to_string_pretty(&written::Settings::of(&rebuilt_historical, Bare {})).unwrap(),
        historical
    );
    assert_eq!(
        serde_json::to_string(&blocks::Blocks::default_on()).unwrap(),
        r#"{"on":{"columns":256,"nodes":4096,"entries":262144}}"#
    );
    assert_eq!(
        serde_json::to_string(&read(&recorded_base("blocks_off")).blocks).unwrap(),
        r#""off""#
    );
}

#[test]
fn a_form_written_before_a_key_existed_rebuilds_what_ran_then() {
    let defaults = settings::Settings::default();
    let calibrated = read(&recorded_base("calibrated")).rebuild().unwrap();
    let early = read(&recorded_base("early")).rebuild().unwrap();

    assert_eq!(early.ties, settings::Ties::Full);
    assert_eq!(
        early.presolve,
        milp_core::presolve::settings::Settings::off()
    );
    assert!(!early.heuristics.opendrop.on());
    assert!(!early.heuristics.neighbourhood.runs());
    assert_eq!(
        early.heuristics.polish,
        milp_search::member::polish::Settings::default()
    );
    assert!(!early.heuristics.steered.after());
    assert_eq!(
        early.schedule.past,
        milp_core::control::schedule::Past::Unbounded
    );
    assert_eq!(early.heuristics.blocks, defaults.heuristics.blocks);
    assert_eq!(early.pool, written::pool::Pool::first().rebuild().unwrap());
    assert_eq!(
        early.gomory,
        milp_core::cut::gomory::settings::Settings::default()
    );
    assert_eq!(
        early.cuts,
        milp_core::cut::families::Families::of(milp_core::cut::families::Mode::On)
    );
    assert!(!early.cuts.runs(milp_core::cut::Family::Gomory));
    assert_eq!(
        early.search.lp.holdout.again,
        milp_search::tree::holdout::Again::Off
    );
    assert_eq!(
        early.search.lp.holdout.fallback,
        milp_search::tree::holdout::Stall::Bound
    );
    assert_eq!(
        early.schedule.again,
        milp_core::control::schedule::Again::Whole
    );
    assert_eq!(
        early.search.propagation.conflict,
        milp_search::conflict::Settings::default()
    );
    let unpriced = work::Weights {
        completion_run: 0,
        completion_kept: None,
        screen_per_64: 0,
        structure_per_64: 0,
        classification_per_64: 0,
        objective_per_1024: None,
        bound_per_64: None,
        corrected_kernel_per_64: None,
        corrected_fraction_per_64: None,
        corrected_integer_per_64: None,
        widened_kernel_per_64: None,
        widened_fraction_per_64: None,
        widened_integer_per_64: None,
        verified_per_64: None,
        projected_per_64: None,
        shifted_per_64: None,
        visit_propagation_per_64: None,
        fixed_per_1024: None,
        narrowed_per_1024: None,
        kept_per_1024: None,
        accepted_per_1024: None,
        ..calibrated.weights
    };
    assert_eq!(early.weights, unpriced);
    assert_eq!(
        early.search.rules(u32::MAX),
        milp_simplex::engine::settings::DualRules {
            raise: milp_simplex::engine::settings::Raise::Objective,
            ..milp_simplex::engine::settings::DualRules::default()
        }
    );
    assert_eq!(
        read(&recorded_base("older")).rebuild().unwrap().weights,
        unpriced
    );
    assert_eq!(
        settings::Settings {
            weights: calibrated.weights,
            ties: calibrated.ties,
            presolve: calibrated.presolve,
            heuristics: calibrated.heuristics,
            pool: calibrated.pool,
            cuts: calibrated.cuts,
            gomory: calibrated.gomory,
            schedule: milp_core::control::schedule::Settings {
                again: calibrated.schedule.again,
                past: calibrated.schedule.past,
                ..early.schedule
            },
            search: milp_search::tree::settings::Settings {
                lp: search_settings::Lp {
                    holdout: calibrated.search.lp.holdout,
                    refactor: calibrated.search.lp.refactor,
                    dual_rows: calibrated.search.lp.dual_rows,
                    ..early.search.lp
                },
                branching: search_settings::Branching {
                    lookahead_schedule: calibrated.search.branching.lookahead_schedule,
                    thrift: calibrated.search.branching.thrift,
                    node_probe_cap: calibrated.search.branching.node_probe_cap,
                    hybrid: calibrated.search.branching.hybrid,
                    ..early.search.branching
                },
                diving: search_settings::Diving {
                    rapid_starts: calibrated.search.diving.rapid_starts,
                    ..early.search.diving
                },
                frontier: search_settings::Frontier {
                    open_nodes: calibrated.search.frontier.open_nodes,
                    restarts: calibrated.search.frontier.restarts,
                    ..early.search.frontier
                },
                propagation: search_settings::Propagation {
                    conflict: calibrated.search.propagation.conflict,
                    ..early.search.propagation
                },
                level: search_settings::Level {
                    lend: calibrated.search.level.lend,
                    run_on: calibrated.search.level.run_on,
                    ..early.search.level
                },
                effort: calibrated.search.effort,
            },
            ..early
        },
        calibrated
    );

    let link = edited("calibrated", "    \"link\": {", "    \"lonk\": {");
    assert_eq!(
        read(&link).rebuild().unwrap().search.lp.holdout.gate,
        milp_search::tree::holdout::Gate::Off
    );
    assert_eq!(
        read(&recorded_base("weights_kinds"))
            .rebuild()
            .unwrap()
            .weights,
        work::Weights {
            read_per_64: 1,
            polish_per_64: 5,
            ..unpriced
        }
    );
    assert_eq!(
        read(&recorded_base("weights_priced"))
            .rebuild()
            .unwrap()
            .weights,
        work::Weights {
            read_per_64: 1,
            polish_per_64: 5,
            completion_run: 6,
            completion_kept: Some(1),
            screen_per_64: 7,
            structure_per_64: 8,
            classification_per_64: 11,
            objective_per_1024: Some(9),
            bound_per_64: Some(10),
            ..unpriced
        }
    );
    assert_eq!(
        early.search.branching.thrift,
        milp_search::tree::settings::Thrift::Off
    );
    assert_eq!(
        read(&recorded_base("search_dive"))
            .rebuild()
            .unwrap()
            .search,
        milp_search::tree::settings::Settings {
            branching: search_settings::Branching {
                lookahead_schedule: milp_search::tree::settings::LookaheadSchedule::Fixed,
                thrift: milp_search::tree::settings::Thrift::Off,
                node_probe_cap: milp_search::tree::settings::NodeProbeCap::Off,
                hybrid: milp_search::tree::settings::HybridMode::UnobservedOnly,
                ..calibrated.search.branching
            },
            diving: search_settings::Diving {
                early: search_settings::Nodes::new(8),
                until: search_settings::Nodes::new(256),
                pivots: pivots::Pivots::new(128),
                budget: work::Units::new(16_384),
                grains: search_settings::Scale::new(2),
                rapid_starts: search_settings::RapidStarts::Standard,
                ..calibrated.search.diving
            },
            frontier: search_settings::Frontier {
                open_nodes: search_settings::Nodes::new(100_000),
                restarts: search_settings::Restarts::Off,
                ..calibrated.search.frontier
            },
            propagation: search_settings::Propagation {
                conflict: milp_search::conflict::Settings::default(),
                ..calibrated.search.propagation
            },
            level: search_settings::Level {
                lend: milp_search::tree::settings::Lend::Open,
                run_on: milp_search::tree::settings::RunOn::Off,
                ..calibrated.search.level
            },
            ..calibrated.search
        }
    );
    assert_eq!(
        (
            early.search.diving.early,
            early.search.diving.until,
            early.search.diving.grains
        ),
        (
            search_settings::Nodes::new(0),
            search_settings::Nodes::new(0),
            search_settings::Scale::new(1)
        )
    );
}

// The neighbourhood's form with every value off its default rebuilds each of them, a form
// without `stall` (every one written before the key) rebuilds its children never stopping for
// want of a point and one with it rebuilds it, a form without `spent` reads every carried
// reference and one with it rebuilds it, and the calibrated form names it on at every level with
// its stall and `spent`, the other values at their defaults.
#[test]
fn the_neighbourhoods_form_rebuilds_each_of_its_values() {
    let shadow = read(&recorded_base("neighbourhood_shadow"))
        .rebuild()
        .unwrap()
        .heuristics
        .neighbourhood;
    assert_eq!(
        shadow,
        neighbourhood::Settings {
            switch: neighbourhood::Switch::Shadow,
            part: milp_core::model::ratio::Ratio::new(1, 4).unwrap(),
            grains: 32,
            nodes: 512,
            floor: milp_core::model::ratio::Ratio::new(2, 3).unwrap(),
            calls: 3,
            reference: neighbourhood::Reference::Level,
            levels: neighbourhood::Levels::Every,
            start: neighbourhood::Start::Inherited,
            stall: neighbourhood::Stall::Off,
            spent: neighbourhood::Spent::Off,
            soft_rins: milp_search::tree::propagate::Switch::Off,
            local_branching: milp_search::tree::propagate::Switch::Off,
            proximity: milp_search::tree::propagate::Switch::Off,
            radius: neighbourhood::Radius::DEFAULT,
        }
    );
    let spent = edited_base(
        "neighbourhood_shadow",
        "\"start\": \"inherited\"",
        "\"start\": \"inherited\",\n      \"spent\": \"smaller\"",
    );
    assert_eq!(
        read(&spent).rebuild().unwrap().heuristics.neighbourhood,
        neighbourhood::Settings {
            spent: neighbourhood::Spent::Smaller,
            ..shadow
        }
    );
    let stalled = edited_base(
        "neighbourhood_shadow",
        "\"start\": \"inherited\"",
        "\"start\": \"inherited\",\n      \"stall\": {\"after\": {\"grains\": 8, \"below\": {\"numerator\": 3, \"denominator\": 4}, \"free\": 64}}",
    );
    assert_eq!(
        read(&stalled).rebuild().unwrap().heuristics.neighbourhood,
        neighbourhood::Settings {
            stall: neighbourhood::Stall::After {
                grains: 8,
                below: milp_core::model::ratio::Ratio::new(3, 4).unwrap(),
                free: 64,
            },
            ..shadow
        }
    );
    assert_eq!(
        settings::Settings::default().heuristics.neighbourhood,
        neighbourhood::Settings {
            switch: neighbourhood::Switch::On,
            part: milp_core::model::ratio::Ratio::new(1, 2).unwrap(),
            floor: milp_core::model::ratio::Ratio::new(1, 4).unwrap(),
            grains: 128,
            levels: neighbourhood::Levels::Every,
            stall: neighbourhood::Stall::After {
                grains: 16,
                below: milp_core::model::ratio::Ratio::new(17, 20).unwrap(),
                free: 1_000,
            },
            spent: neighbourhood::Spent::Smaller,
            soft_rins: milp_search::tree::propagate::Switch::On,
            local_branching: milp_search::tree::propagate::Switch::On,
            proximity: milp_search::tree::propagate::Switch::On,
            radius: neighbourhood::Radius::DEFAULT,
            ..neighbourhood::Settings::default()
        }
    );
}

// The propagators' form with every value off its default rebuilds each of them, the store left
// for the tree among them, and the same form without `build` reads the store as built at the
// level's begin, as every form written before the key did.
#[test]
fn the_propagators_form_rebuilds_each_of_its_values() {
    let on = milp_search::tree::propagate::Switch::On;
    let tree = read(&recorded_base("search_propagate_tree"))
        .rebuild()
        .unwrap()
        .search
        .propagation
        .store;
    assert_eq!(
        tree,
        milp_search::tree::propagate::Settings {
            implications: on,
            cliques: on,
            level: milp_search::tree::propagate::Mode::Level,
            sweep: 32_768,
            build: milp_search::tree::propagate::Build::Tree,
        }
    );
    let begun = edited_base(
        "search_propagate_tree",
        "\"sweep\": 32768,\n      \"build\": \"tree\"",
        "\"sweep\": 32768",
    );
    assert_eq!(
        read(&begun).rebuild().unwrap().search.propagation.store,
        milp_search::tree::propagate::Settings {
            build: milp_search::tree::propagate::Build::Begin,
            ..tree
        }
    );

    let defaults = settings::Settings::default();
    let defaults_text =
        serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(defaults_text.contains("\"after\": 8"), "{defaults_text}");
    assert_eq!(read(&defaults_text).rebuild().unwrap(), defaults);
}

// The search's learning written with a strong-branch child's proof read and the objective read
// at every level rebuilds both, and the default form names the rows, the objective, and clauses
// on with a child's proof unread and the objective read at the last level alone.
#[test]
fn the_learnings_form_rebuilds_each_of_its_values() {
    let defaults = settings::Settings::default().search.propagation.conflict;
    assert_eq!(
        read(&recorded_base("search_conflict_wide"))
            .rebuild()
            .unwrap()
            .search
            .propagation
            .conflict,
        milp_search::conflict::Settings {
            children: milp_search::conflict::Children::Read,
            levels: milp_search::conflict::Levels::Every,
            clauses: milp_search::conflict::Learning::Off,
            ..defaults
        }
    );
    assert_eq!(
        (
            defaults.proofs,
            defaults.objective,
            defaults.children,
            defaults.levels,
            defaults.clauses,
        ),
        (
            milp_search::conflict::Switch::On,
            milp_search::conflict::Switch::On,
            milp_search::conflict::Children::Skipped,
            milp_search::conflict::Levels::Last,
            milp_search::conflict::Learning::On,
        )
    );
}

// A caller's keys are written between `pool` and `presolve` and read from anywhere; a key no form
// names is ignored, and a missing or repeated key is refused.
#[test]
fn a_callers_keys_sit_between_the_pool_and_presolve() {
    let settings = read(&recorded_base("pool_grid")).rebuild().unwrap();
    let form = written::Settings::of(
        &settings,
        Own {
            own: toggle::Toggle::On,
        },
    );
    let text = serde_json::to_string(&form).unwrap();
    let before = r#""pool":{"gain":"grid","caps":"problem"},"own":"on","presolve":{"#;
    assert!(text.contains(before), "{text}");

    let moved = text.replacen(r#""own":"on","#, "", 1).replacen(
        r#"{"weights""#,
        r#"{"own":"on","other":[1,{"a":null}],"weights""#,
        1,
    );
    assert_eq!(
        serde_json::from_str::<written::Settings<Own>>(&moved).unwrap(),
        form
    );
    assert_eq!(read(&text).rebuild().unwrap(), settings);

    let missing = text.replacen(r#""own":"on","#, "", 1);
    assert!(serde_json::from_str::<written::Settings<Own>>(&missing).is_err());
    let slice = text.replacen(r#""slice":8192,"#, "", 1);
    assert!(serde_json::from_str::<written::Settings<Own>>(&slice).is_err());
    let twice = text.replacen(r#""slice":8192,"#, r#""slice":8192,"slice":8192,"#, 1);
    assert!(serde_json::from_str::<written::Settings<Own>>(&twice).is_err());
    let own = text.replacen(r#""own":"on","#, r#""own":"on","own":"off","#, 1);
    assert!(serde_json::from_str::<written::Settings<Own>>(&own).is_err());
}

// A value out of its range is refused by the setting's name, or as a fraction above one or over
// zero, and the Lagrangian method's settings are read first.
#[test]
fn a_value_out_of_range_is_refused() {
    let plunge = recorded("calibrated").replacen(
        "\"numerator\": 1,\n      \"denominator\": 4",
        "\"numerator\": 5,\n      \"denominator\": 4",
        1,
    );
    let fault = read(&plunge).rebuild().unwrap_err();
    assert!(matches!(fault, written::Error::Fraction(_)));
    assert_eq!(
        fault.to_string(),
        "the bundle's setting is not a fraction of one: 5/4 is above one"
    );

    // The share of node work the thrift waits for, above one.
    let thrift = edited(
        "calibrated",
        "          \"numerator\": 7,\n          \"denominator\": 8",
        "          \"numerator\": 9,\n          \"denominator\": 8",
    );
    assert!(matches!(
        read(&thrift).rebuild(),
        Err(written::Error::Fraction(_))
    ));

    // The neighbourhood's part of the level's work, above one.
    let part = edited_base(
        "neighbourhood_shadow",
        "        \"numerator\": 1,\n        \"denominator\": 4",
        "        \"numerator\": 5,\n        \"denominator\": 4",
    );
    assert!(matches!(
        read(&part).rebuild(),
        Err(written::Error::Fraction(_))
    ));

    let room = edited_base(
        "gomory_share",
        "        \"numerator\": 1,\n        \"denominator\": 2\n      }\n    },\n    \"aside\"",
        "        \"numerator\": 3,\n        \"denominator\": 2\n      }\n    },\n    \"aside\"",
    );
    assert!(matches!(
        read(&room).rebuild(),
        Err(written::Error::Fraction(_))
    ));

    let kept = edited_base(
        "schedule_levels_kept",
        "\"kept\": {\n        \"numerator\": 1,\n        \"denominator\": 8",
        "\"kept\": {\n        \"numerator\": 9,\n        \"denominator\": 8",
    );
    assert!(matches!(
        read(&kept).rebuild(),
        Err(written::Error::Fraction(_))
    ));
    let moving = edited_base(
        "schedule_again_moving",
        "\"moving\": {\n        \"numerator\": 1,\n        \"denominator\": 4",
        "\"moving\": {\n        \"numerator\": 5,\n        \"denominator\": 4",
    );
    assert!(matches!(
        read(&moving).rebuild(),
        Err(written::Error::Fraction(_))
    ));
    let closing = edited_base(
        "schedule_again_closing_kept",
        "\"closing_kept\": {\n        \"numerator\": 1,\n        \"denominator\": 4",
        "\"closing_kept\": {\n        \"numerator\": 5,\n        \"denominator\": 4",
    );
    assert!(matches!(
        read(&closing).rebuild(),
        Err(written::Error::Fraction(_))
    ));
    let after = edited_base(
        "schedule_stall_after",
        "\"after\": {\n        \"numerator\": 1,\n        \"denominator\": 1",
        "\"after\": {\n        \"numerator\": 1,\n        \"denominator\": 0",
    );
    assert!(matches!(
        read(&after).rebuild(),
        Err(written::Error::Fraction(_))
    ));

    let share = edited_base(
        "pool_scaled",
        "\"denominator\": 100\n    },\n    \"reference\"",
        "\"denominator\": 0\n    },\n    \"reference\"",
    );
    assert!(matches!(
        read(&share).rebuild(),
        Err(written::Error::Setting { name: "pool.share" })
    ));
    let rows = edited_base(
        "pool_node",
        "        1,\n        5\n",
        "        1,\n        0\n",
    );
    assert!(matches!(
        read(&rows).rebuild(),
        Err(written::Error::Setting {
            name: "pool.node.max_rows"
        })
    ));
    let work = edited_base(
        "pool_node_charged",
        "        1,\n        8\n",
        "        1,\n        0\n",
    );
    assert!(matches!(
        read(&work).rebuild(),
        Err(written::Error::Setting {
            name: "pool.node.work"
        })
    ));
}

// A value of the wrong type under one of this form's own keys is refused where it stands; one
// under a caller's key is read once the object is in hand, and refused where the object closes.
#[test]
fn a_faulty_value_is_refused_by_name_and_place() {
    let text = recorded("calibrated");
    let last = text.lines().count();
    let slice = text
        .lines()
        .position(|line| line.starts_with("  \"slice\": 8192"))
        .unwrap()
        + 1;

    let typed = text.replacen("  \"slice\": 8192", "  \"slice\": \"x\"", 1);
    assert_eq!(
        serde_json::from_str::<written::Settings<Bare>>(&typed)
            .unwrap_err()
            .to_string(),
        format!("invalid type: string \"x\", expected u64 at line {slice} column 14")
    );

    let owned = text.replacen(
        "  \"slice\": 8192",
        "  \"own\": \"onn\",\n  \"slice\": 8192",
        1,
    );
    assert_eq!(
        serde_json::from_str::<written::Settings<Own>>(&owned)
            .unwrap_err()
            .to_string(),
        format!(
            "unknown variant `onn`, expected `on` or `off` at line {} column 1",
            last + 1
        )
    );
}

// The allowance for the passes past every share and the steered constructions' entry cap, stop
// and order are written only off their defaults, so the calibrated text names only the ones it
// sets, and each form rebuilds what was written.
#[test]
fn the_allowance_past_every_share_and_the_constructions_stop_and_order_rebuild_as_written() {
    use milp_search::member::steered::{self, after};
    let defaults = settings::Settings::default();
    let text = serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(!text.contains("\"past\""));
    assert!(text.contains("\"after_stop\"") && text.contains("\"after_order\""));
    assert!(text.contains("\"after_entries\": 16000000"), "{text}");
    let bounded = settings::Settings {
        schedule: milp_core::control::schedule::Settings {
            past: milp_core::control::schedule::Past::Budgets(1),
            ..defaults.schedule
        },
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                pass: after::After::default(),
                ..defaults.heuristics.steered
            },
            ..defaults.heuristics
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&bounded, Bare {})).unwrap();
    assert!(text.contains("\"past\"") && !text.contains("\"after_"));
    assert_eq!(read(&text).rebuild().unwrap(), bounded);
    for (past, stop, order, entries) in [
        (
            milp_core::control::schedule::Past::Share(
                milp_core::model::ratio::Ratio::new(1, 2).unwrap(),
            ),
            after::Stop::Point,
            after::Order::Queued,
            Some(1_000_000),
        ),
        (
            milp_core::control::schedule::Past::Budgets(4),
            after::Stop::Never,
            after::Order::ShortfallLast,
            None,
        ),
    ] {
        let set = settings::Settings {
            schedule: milp_core::control::schedule::Settings {
                past,
                ..defaults.schedule
            },
            heuristics: settings::Heuristics {
                steered: steered::Settings {
                    pass: after::After {
                        stop,
                        order,
                        entries,
                        ..after::After::default()
                    },
                    ..defaults.heuristics.steered
                },
                ..defaults.heuristics
            },
            ..defaults
        };
        let text = serde_json::to_string_pretty(&written::Settings::of(&set, Bare {})).unwrap();
        assert_eq!(read(&text).rebuild().unwrap(), set, "{text}");
    }
}

// The steered constructions' round again by row pressure is written only when on: the default
// text names it, a recorded form without the key reads it off, and each form rebuilds what was
// written, the round ordered by cost first named only when it runs.
#[test]
fn the_constructions_round_by_row_pressure_is_written_only_when_on_and_rebuilds_as_written() {
    use milp_search::member::steered::{self, after};
    let defaults = settings::Settings::default();
    let text = serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(text.contains("\"after_fallback\"") && text.contains("\"tied\": \"first\""));
    assert_eq!(read(&text).rebuild().unwrap(), defaults);
    let older = read(&recorded_base("steered_after")).rebuild().unwrap();
    assert_eq!(older.heuristics.steered.pass.fallback, after::Fallback::Off);
    for (pass_fallback, written) in [
        (after::Fallback::Off, false),
        (
            after::Fallback::Pressed {
                tied: after::Tied::Skipped,
                weight: after::Weight::Even,
                backtracks: 64,
            },
            true,
        ),
        (
            after::Fallback::Pressed {
                tied: after::Tied::First,
                weight: after::Weight::Tight,
                backtracks: 0,
            },
            true,
        ),
    ] {
        let set = settings::Settings {
            heuristics: settings::Heuristics {
                steered: steered::Settings {
                    pass: after::After {
                        fallback: pass_fallback,
                        ..defaults.heuristics.steered.pass
                    },
                    ..defaults.heuristics.steered
                },
                ..defaults.heuristics
            },
            ..defaults
        };
        let text = serde_json::to_string_pretty(&written::Settings::of(&set, Bare {})).unwrap();
        assert_eq!(text.contains("\"after_fallback\""), written, "{text}");
        let first = matches!(
            pass_fallback,
            after::Fallback::Pressed {
                tied: after::Tied::First,
                ..
            }
        );
        assert_eq!(text.contains("\"tied\""), first, "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), set, "{text}");
    }
}

// The Devex rule's own row floor is written only when set: a form without the key (such as the
// default's `None`) names none and rebuilds with the one floor, and a set floor rebuilds as
// written.
#[test]
fn the_devex_rules_own_row_floor_is_written_only_when_set_and_rebuilds_as_written() {
    use milp_search::tree::settings as search_settings;
    use milp_simplex::engine::settings as engine_settings;
    let defaults = settings::Settings::default();
    let text_none =
        serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(!text_none.contains("\"devex_rows\""), "{text_none}");
    assert_eq!(read(&text_none).rebuild().unwrap(), defaults);

    assert_eq!(
        read(&recorded_base("search_dual_rules"))
            .rebuild()
            .unwrap()
            .search
            .lp
            .devex_rows,
        None
    );
    let apart = settings::Settings {
        search: milp_search::tree::settings::Settings {
            lp: search_settings::Lp {
                devex: engine_settings::Devex::Account,
                devex_rows: Some(search_settings::Rows::new(4_096)),
                ..defaults.search.lp
            },
            ..defaults.search
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&apart, Bare {})).unwrap();
    assert!(text.contains("\"devex_rows\": 4096"));
    assert_eq!(read(&text).rebuild().unwrap(), apart);
}

// Retired portfolio-competition schedule fields (`floor`, `window`, `setup`, `decline`) in older
// bundles are accepted and ignored on deserialization and omitted when writing new bundles.
#[test]
fn retired_schedule_fields_are_accepted_on_read_and_omitted_on_write() {
    let legacy = read(&recorded_base("schedule")).rebuild().unwrap();
    let text = serde_json::to_string_pretty(&written::Settings::of(&legacy, Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value.pointer("/schedule/floor"), None, "{text}");
    assert_eq!(value.pointer("/schedule/window"), None, "{text}");
    assert_eq!(value.pointer("/schedule/setup"), None, "{text}");
    assert_eq!(value.pointer("/schedule/decline"), None, "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), legacy);

    let mut with_all_four: serde_json::Value =
        serde_json::from_str(&recorded_base("schedule_again_closing_kept")).unwrap();
    with_all_four
        .pointer_mut("/schedule")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(
            String::from("decline"),
            serde_json::Value::String(String::from("held")),
        );
    assert_eq!(
        with_all_four.pointer("/schedule/setup"),
        Some(&serde_json::Value::String(String::from("apart")))
    );
    let rebuilt = read(&serde_json::to_string(&with_all_four).unwrap())
        .rebuild()
        .unwrap();
    let rewritten =
        serde_json::to_string_pretty(&written::Settings::of(&rebuilt, Bare {})).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&rewritten).unwrap();
    assert_eq!(parsed.pointer("/schedule/floor"), None, "{rewritten}");
    assert_eq!(parsed.pointer("/schedule/window"), None, "{rewritten}");
    assert_eq!(parsed.pointer("/schedule/setup"), None, "{rewritten}");
    assert_eq!(parsed.pointer("/schedule/decline"), None, "{rewritten}");
    assert_eq!(read(&rewritten).rebuild().unwrap(), rebuilt);
}

// Which passes after the members draw from the job's allowance is written only when any setting
// of it is off its default, so the calibrated text names none, each form rebuilds as written, and
// a part of the allowance that is no fraction of one is refused.
#[test]
fn the_passes_drawing_from_the_allowance_are_written_only_off_the_default_and_rebuild_as_written() {
    use milp_search::member::polish;
    let defaults = settings::Settings::default();
    let text = serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(!text.contains("\"draw\""));
    for set in [
        polish::Draw {
            passes: polish::Passes::Every,
            ..polish::Draw::default()
        },
        polish::Draw {
            passes: polish::Passes::Rival,
            gate: polish::Gate::Later,
            cap: Some(milp_core::model::ratio::Ratio::new(1, 2).unwrap()),
        },
        polish::Draw {
            passes: polish::Passes::Again,
            gate: polish::Gate::Held,
            cap: None,
        },
        polish::Draw {
            passes: polish::Passes::Off,
            gate: polish::Gate::Spent,
            cap: None,
        },
    ] {
        let drawn = settings::Settings {
            heuristics: settings::Heuristics {
                polish: polish::Settings {
                    draw: set,
                    ..defaults.heuristics.polish
                },
                ..defaults.heuristics
            },
            ..defaults
        };
        let text = serde_json::to_string_pretty(&written::Settings::of(&drawn, Bare {})).unwrap();
        assert!(text.contains("\"draw\""), "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), drawn, "{text}");
        if set.cap.is_some() {
            let (before, after) = text.split_at(text.find("\"draw\"").unwrap());
            let over = format!(
                "{before}{}",
                after.replacen("\"numerator\": 1", "\"numerator\": 3", 1)
            );
            assert!(over.contains("\"numerator\": 3"), "{text}");
            assert!(matches!(
                read(&over).rebuild(),
                Err(written::Error::Fraction(_))
            ));
        }
    }
}

// How the switch holds its rows out is written only when in place: the calibrated text names no
// hold and rebuilds with the rebuild, and the hold in place rebuilds as written.
#[test]
fn the_link_rows_held_in_place_is_written_only_when_set_and_rebuilds_as_written() {
    use milp_search::tree::holdout;
    let defaults = settings::Settings::default();
    let text = serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(!text.contains("\"hold\": \"rebuild\""), "{text}");
    assert!(!text.contains("\"in_place\""), "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), defaults);
    let placed = settings::Settings {
        search: milp_search::tree::settings::Settings {
            lp: search_settings::Lp {
                holdout: milp_search::tree::holdout::Settings {
                    hold: holdout::Hold::InPlace,
                    ..defaults.search.lp.holdout
                },
                ..defaults.search.lp
            },
            ..defaults.search
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&placed, Bare {})).unwrap();
    assert!(text.contains("\"hold\": \"in_place\""), "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), placed);
}

// Retired `branching` and `rounding` keys are never written by current presets, while legacy
// replay bundles containing `"branching"` or `"rounding"` still deserialize and rebuild cleanly.
#[test]
fn retired_branching_and_rounding_keys_are_omitted_on_write_and_ignored_in_legacy_json() {
    for preset in [
        settings::Settings::default(),
        settings::Settings::default().without_heuristics(),
        settings::Settings::certifiable(),
    ] {
        let text = serde_json::to_string_pretty(&written::Settings::of(&preset, Bare {})).unwrap();
        assert!(!text.contains("\"branching\""), "{text}");
        assert!(!text.contains("\"rounding\""), "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), preset);
    }

    let base_text = serde_json::to_string_pretty(&written::Settings::of(
        &settings::Settings::default(),
        Bare {},
    ))
    .unwrap();
    let legacy_text = base_text.replace(
        "\"probe_budget\":",
        "\"branching\": \"unclassed\",\n    \"rounding\": \"unclassed\",\n    \"probe_budget\":",
    );
    assert!(legacy_text.contains("\"branching\": \"unclassed\""));
    assert!(legacy_text.contains("\"rounding\": \"unclassed\""));
    assert_eq!(
        read(&legacy_text).rebuild().unwrap(),
        settings::Settings::default()
    );
    let rebuilt_search_dive = read(&recorded_base("search_dive")).rebuild().unwrap();
    let rewritten_search_dive =
        serde_json::to_string_pretty(&written::Settings::of(&rebuilt_search_dive, Bare {}))
            .unwrap();
    assert!(
        !rewritten_search_dive.contains("\"branching\""),
        "{rewritten_search_dive}"
    );
    assert!(
        !rewritten_search_dive.contains("\"rounding\""),
        "{rewritten_search_dive}"
    );
}

// Presolve row strengthening is written only when on: recorded forms without the key rebuild as
// `Off`, and `On` round-trips as `"strengthen": "on"`.
#[test]
fn presolve_strengthen_is_written_only_when_on_and_rebuilds_as_written() {
    let defaults = settings::Settings::default();
    let text = serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(text.contains("\"strengthen\": \"on\""), "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), defaults);
    assert_eq!(
        read(&recorded_base("presolve_caps"))
            .rebuild()
            .unwrap()
            .presolve
            .strengthen,
        milp_core::presolve::settings::Strengthen::Off
    );
    let unstrengthened = settings::Settings {
        presolve: milp_core::presolve::settings::Settings {
            strengthen: milp_core::presolve::settings::Strengthen::Off,
            ..defaults.presolve
        },
        ..defaults
    };
    let text =
        serde_json::to_string_pretty(&written::Settings::of(&unstrengthened, Bare {})).unwrap();
    assert!(!text.contains("\"strengthen\""), "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), unstrengthened);
}

#[test]
fn presets_round_trip_through_written_settings() {
    for preset in [
        settings::Settings::default(),
        settings::Settings::default().without_heuristics(),
        settings::Settings::certifiable(),
    ] {
        let written_first = written::Settings::of(&preset, Bare {});
        let text = serde_json::to_string_pretty(&written_first).unwrap();
        let rebuilt = read(&text).rebuild().unwrap();
        assert_eq!(rebuilt, preset);
        let written_second = written::Settings::of(&rebuilt, Bare {});
        assert_eq!(written_second, written_first);
        assert_eq!(serde_json::to_string_pretty(&written_second).unwrap(), text);
    }

    let defaults = settings::Settings::default();
    let gen_text =
        serde_json::to_string_pretty(&written::Settings::of(&defaults, Bare {})).unwrap();
    assert!(gen_text.contains("\"work_cap\""), "{gen_text}");
    assert_eq!(read(&gen_text).rebuild().unwrap().pool, defaults.pool);

    let without_cap = settings::Settings {
        pool: milp_core::cut::settings::Settings {
            work_cap: milp_core::cut::settings::WorkCap::Off,
            ..defaults.pool
        },
        ..defaults
    };
    let off_text =
        serde_json::to_string_pretty(&written::Settings::of(&without_cap, Bare {})).unwrap();
    assert!(!off_text.contains("\"work_cap\""), "{off_text}");
    assert_eq!(read(&off_text).rebuild().unwrap().pool, without_cap.pool);
}
