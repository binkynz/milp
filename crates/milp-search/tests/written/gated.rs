use milp_core::control::{schedule, work};
use milp_search::settings;
use milp_search::settings::written;
use milp_search::tree::settings as search_settings;

use crate::{read, recorded_base};

// Which root point the search lends the passes after the members is written only when it lends
// the root LP's first optimum, at every level or while the level is undecided as the calibrated
// preset does; a form without it, the forms recorded before it existed among them, rebuilds the
// settled root's alone, and every form that sets it rebuilds as written.
#[test]
fn the_searchs_lent_root_point_is_written_only_when_the_first_optimum() {
    let defaults = settings::Settings::default();
    assert_eq!(defaults.search.level.lend, search_settings::Lend::Undecided);
    let text =
        serde_json::to_string_pretty(&written::Settings::of(&defaults, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value.pointer("/search/lend"),
        Some(&serde_json::Value::from("undecided")),
        "{text}"
    );
    assert_eq!(read(&text).rebuild().unwrap(), defaults);

    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.search.level.lend, search_settings::Lend::Open);

    for (lent, written) in [
        (search_settings::Lend::Finished, Some("finished")),
        (search_settings::Lend::Open, None),
    ] {
        let own = settings::Settings {
            search: milp_search::tree::settings::Settings {
                level: search_settings::Level {
                    lend: lent,
                    ..defaults.search.level
                },
                ..defaults.search
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            value.pointer("/search/lend"),
            written.map(serde_json::Value::from).as_ref(),
            "{text}"
        );
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }
}

// Which levels take the root LP's raise rule, chunk bound and held-out rows' gate and hold is
// written only when they are held to a first level; a form without it, the calibrated preset's and
// the forms recorded before it existed among them, rebuilds every level, and a form that holds
// them to the job's or the search's first level rebuilds as written.
#[test]
fn the_first_level_gate_is_written_only_when_held_to_a_first_level() {
    let defaults = settings::Settings::default();
    assert_eq!(defaults.search.level.first, search_settings::First::Every);
    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.search.level.first, search_settings::First::Every);

    for (gated, written) in [
        (search_settings::First::Every, None),
        (search_settings::First::Job, Some("job")),
        (search_settings::First::Search, Some("search")),
    ] {
        let own = settings::Settings {
            search: milp_search::tree::settings::Settings {
                level: search_settings::Level {
                    first: gated,
                    ..defaults.search.level
                },
                ..defaults.search
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            value.pointer("/search/first"),
            written.map(serde_json::Value::from).as_ref(),
            "{text}"
        );
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }
}

// Whether a level near its bound runs its tree on past the share is written only when it does,
// and its room's cap and part only when given; a form recorded before the setting existed
// rebuilds no run-on, and the calibrated preset's run-on, one held to a cap and a part and one
// with no run-on rebuild as written.
#[test]
fn the_run_on_is_written_only_when_a_level_runs_on() {
    let defaults = settings::Settings::default();
    assert_eq!(
        defaults.search.level.run_on,
        search_settings::RunOn::Near {
            steps: 32,
            most: None,
            part: None
        }
    );
    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.search.level.run_on, search_settings::RunOn::Off);

    for (rule, written) in [
        (search_settings::RunOn::Off, None),
        (
            search_settings::RunOn::Near {
                steps: 32,
                most: None,
                part: None,
            },
            Some(serde_json::json!({ "near": { "steps": 32 } })),
        ),
        (
            search_settings::RunOn::Near {
                steps: 16,
                most: Some(work::Units::new(1_048_576)),
                part: Some(milp_core::model::ratio::Ratio::new(1, 4).unwrap()),
            },
            Some(serde_json::json!({ "near": {
                "steps": 16,
                "most": 1_048_576,
                "part": { "numerator": 1, "denominator": 4 }
            } })),
        ),
    ] {
        let own = settings::Settings {
            search: milp_search::tree::settings::Settings {
                level: search_settings::Level {
                    run_on: rule,
                    ..defaults.search.level
                },
                ..defaults.search
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value.pointer("/search/run_on"), written.as_ref(), "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }
}

// Whether a level's run-on is refused or ended once its gap stops closing is written only when it
// is; a form recorded before the setting existed rebuilds none, and each gate rebuilds as written.
#[test]
fn the_run_on_gate_is_written_only_when_set() {
    let defaults = settings::Settings::default();
    assert_eq!(defaults.schedule.run_on, schedule::Stall::Off);
    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.schedule.run_on, schedule::Stall::Off);
    let quarter = milp_core::model::ratio::Ratio::new(1, 4).unwrap();

    for (gate, written) in [
        (schedule::Stall::Off, None),
        (
            schedule::Stall::After(quarter),
            Some(serde_json::json!({ "after": { "numerator": 1, "denominator": 4 } })),
        ),
        (
            schedule::Stall::Quiet(quarter),
            Some(serde_json::json!({ "quiet": { "numerator": 1, "denominator": 4 } })),
        ),
    ] {
        let own = settings::Settings {
            schedule: milp_core::control::schedule::Settings {
                run_on: gate,
                ..defaults.schedule
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            value.pointer("/schedule/run_on"),
            written.as_ref(),
            "{text}"
        );
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }
}
