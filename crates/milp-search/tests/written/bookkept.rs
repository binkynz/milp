use milp_core::control::work;
use milp_search::settings;
use milp_search::settings::written;

use crate::{read, recorded_base};

// The visit's own propagation is written only at a weight of its own that differs from the
// propagation weight, and a node's bookkeeping only where it charges; a form without them, the
// forms recorded before they existed among them, rebuilds the visit at the propagation weight and
// the bookkeeping at nothing, and every form rebuilds as written.
#[test]
fn the_visit_and_a_node_s_bookkeeping_are_written_only_when_they_charge() {
    let defaults = settings::Settings::default();
    let plain = settings::Settings {
        weights: work::Weights {
            visit_propagation_per_64: Some(defaults.weights.propagation_per_64),
            fixed_per_1024: None,
            narrowed_per_1024: None,
            kept_per_1024: None,
            accepted_per_1024: None,
            ..defaults.weights
        },
        ..defaults
    };
    let text =
        serde_json::to_string_pretty(&written::Settings::of(&plain, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    for key in [
        "visit_propagation_per_64",
        "fixed_per_1024",
        "narrowed_per_1024",
        "kept_per_1024",
        "accepted_per_1024",
    ] {
        assert_eq!(value.pointer(&format!("/weights/{key}")), None, "{text}");
    }
    let rebuilt = read(&text).rebuild().unwrap().weights;
    assert_eq!(rebuilt.visit_propagation_per_64, None);
    assert_eq!(rebuilt.visit(640), plain.weights.propagation(640));
    assert_eq!(rebuilt.fixed(1_000), work::Units::new(0));
    assert_eq!(rebuilt.accepted(1_000), work::Units::new(0));

    let older = read(&recorded_base("older")).rebuild().unwrap().weights;
    assert_eq!(older.visit(640), older.propagation(640));
    assert_eq!(
        (
            older.fixed_per_1024,
            older.narrowed_per_1024,
            older.kept_per_1024,
            older.accepted_per_1024
        ),
        (None, None, None, None)
    );

    let own = settings::Settings {
        weights: work::Weights {
            visit_propagation_per_64: Some(5),
            fixed_per_1024: Some(900),
            narrowed_per_1024: Some(2),
            kept_per_1024: Some(70),
            accepted_per_1024: Some(600),
            ..defaults.weights
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value.pointer("/weights/visit_propagation_per_64"),
        Some(&serde_json::json!(5)),
        "{text}"
    );
    assert_eq!(
        value.pointer("/weights/accepted_per_1024"),
        Some(&serde_json::json!(600)),
        "{text}"
    );
    assert_eq!(read(&text).rebuild().unwrap().weights, own.weights);
}
