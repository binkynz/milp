use milp_search::member::steered::{self, gate};
use milp_search::settings;
use milp_search::settings::written;

use crate::{read, recorded_base};

#[test]
fn the_held_reading_is_written_only_when_it_is_not_every_incumbent() {
    let defaults = settings::Settings::default();
    assert_eq!(defaults.heuristics.steered.held, gate::Held::Unstarted);
    let older = read(&recorded_base("steered_after")).rebuild().unwrap();
    assert_eq!(older.heuristics.steered.held, gate::Held::Any);

    let any = settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                held: gate::Held::Any,
                ..defaults.heuristics.steered
            },
            ..defaults.heuristics
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&any, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value.pointer("/steered/on/held"), None, "{text}");
    assert_eq!(read(&text).rebuild().unwrap(), any);

    let text =
        serde_json::to_string_pretty(&written::Settings::of(&defaults, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value.pointer("/steered/on/held"),
        Some(&serde_json::json!("unstarted")),
        "{text}"
    );

    assert_eq!(read(&text).rebuild().unwrap(), defaults);
}
