use milp_core::control::work;
use milp_search::settings;
use milp_search::settings::written;

use crate::{read, recorded_base};

#[test]
fn the_searchs_build_scan_is_written_only_when_its_own() {
    let defaults = settings::Settings::default();
    let plain = settings::Settings {
        weights: work::Weights {
            search_scan_per_64: Some(defaults.weights.line_scan_per_64),
            ..defaults.weights
        },
        ..defaults
    };
    let text =
        serde_json::to_string_pretty(&written::Settings::of(&plain, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value.pointer("/weights/search_scan_per_64"), None, "{text}");
    let rebuilt = read(&text).rebuild().unwrap();
    assert_eq!(rebuilt.weights.search_scan_per_64, None);
    assert_eq!(
        rebuilt.weights.search_setup(),
        work::Weights {
            search_scan_per_64: None,
            ..plain.weights.search_setup()
        }
    );

    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.weights.search_scan_per_64, None);

    let own = settings::Settings {
        weights: work::Weights {
            search_scan_per_64: Some(45),
            ..defaults.weights
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value.pointer("/weights/search_scan_per_64"),
        Some(&serde_json::json!(45)),
        "{text}"
    );
    assert_eq!(read(&text).rebuild().unwrap(), own, "{text}");
}
