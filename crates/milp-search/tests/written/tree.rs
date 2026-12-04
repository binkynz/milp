use milp_core::control::work;
use milp_core::model::ratio;
use milp_search::heur::allowance;
use milp_search::settings;
use milp_search::settings::written;
use milp_search::tree::settings as search_settings;
use milp_search::tree::settings::tree;

use crate::{read, recorded_base};

// Whether a level's tree lends a node's optimum to a neighbourhood search is written only when it
// does, with its gate and allowance whole; a form recorded before the setting existed rebuilds
// none, the calibrated preset lends none, and a form with it on rebuilds as written.
#[test]
fn the_tree_neighbourhood_is_written_only_when_on() {
    let defaults = settings::Settings::default();
    assert!(matches!(
        defaults.search.frontier.rins,
        tree::Tree::Rins { .. }
    ));
    let older = read(&recorded_base("older")).rebuild().unwrap();
    assert_eq!(older.search.frontier.rins, tree::Tree::Off);

    let rins = tree::Tree::Rins {
        period: search_settings::Nodes::new(64),
        min_nodes: search_settings::Nodes::new(100),
        wait: search_settings::Nodes::new(32),
        allowance: allowance::Allowance {
            share: ratio::Ratio::new(1, 10).unwrap(),
            offset: work::Units::new(4_096),
            boost: ratio::Ratio::new(1, 2).unwrap(),
            boost_cap: ratio::Ratio::new(1, 1).unwrap(),
            mult: 2,
            least: work::Units::new(8_192),
            most: work::Units::new(1_048_576),
        },
    };
    for (rule, written) in [
        (tree::Tree::Off, None),
        (
            rins,
            Some(serde_json::json!({ "rins": {
                "period": 64,
                "min_nodes": 100,
                "wait": 32,
                "allowance": {
                    "share": { "numerator": 1, "denominator": 10 },
                    "offset": 4_096,
                    "boost": { "numerator": 1, "denominator": 2 },
                    "boost_cap": { "numerator": 1, "denominator": 1 },
                    "mult": 2,
                    "least": 8_192,
                    "most": 1_048_576
                }
            } })),
        ),
    ] {
        let own = settings::Settings {
            search: milp_search::tree::settings::Settings {
                frontier: search_settings::Frontier {
                    rins: rule,
                    ..defaults.search.frontier
                },
                ..defaults.search
            },
            ..defaults
        };
        let text =
            serde_json::to_string_pretty(&written::Settings::of(&own, crate::Bare {})).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value.pointer("/search/tree"), written.as_ref(), "{text}");
        assert_eq!(read(&text).rebuild().unwrap(), own);
    }
}
