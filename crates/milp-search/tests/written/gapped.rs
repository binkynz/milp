use milp_core::model::ratio;
use milp_search::member::steered::{self, gate};
use milp_search::settings;
use milp_search::settings::written;

use crate::{read, recorded_base};

// The steered gate's gap form is written with its ratio, and its finders only when they are
// not the members; a form recorded before it existed rebuilds the gate it names, a ratio with no
// denominator is refused, and each form rebuilds as written.
#[test]
fn the_steered_gap_gate_is_written_with_its_ratio() {
    let defaults = settings::Settings::default();
    let older = read(&recorded_base("steered_after")).rebuild().unwrap();
    assert!(!matches!(
        older.heuristics.steered.gate,
        gate::Gate::Gapped { .. }
    ));
    let third = ratio::Ratio::new(1, 3).unwrap();

    for (gated, written) in [
        (gate::Gate::Unheld, serde_json::json!("unheld")),
        (
            gate::Gate::Gapped {
                above: third,
                by: gate::By::Member,
            },
            serde_json::json!({ "gapped": { "above": { "numerator": 1, "denominator": 3 } } }),
        ),
        (
            gate::Gate::Gapped {
                above: third,
                by: gate::By::Any,
            },
            serde_json::json!({
                "gapped": { "above": { "numerator": 1, "denominator": 3 }, "by": "any" }
            }),
        ),
    ] {
        let own = settings::Settings {
            heuristics: settings::Heuristics {
                steered: steered::Settings {
                    gate: gated,
                    ..defaults.heuristics.steered
                },
                ..defaults.heuristics
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value.pointer("/steered/on/gate"), Some(&written), "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }

    let own = settings::Settings {
        heuristics: settings::Heuristics {
            steered: steered::Settings {
                gate: gate::Gate::Gapped {
                    above: third,
                    by: gate::By::Member,
                },
                ..defaults.heuristics.steered
            },
            ..defaults.heuristics
        },
        ..defaults
    };
    let text = serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {}))
        .unwrap()
        .replace("\"denominator\": 3", "\"denominator\": 0");
    assert!(read(&text).rebuild().is_err(), "{text}");
}
