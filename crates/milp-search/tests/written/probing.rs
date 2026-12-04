use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::lp::structure::implied_bound;
use milp_search::settings::written;

// An implied-bound key written before probing's offset, band and hard limit existed rebuilds the
// effort as it ran: its entries per column with no offset, the factor fixed at one and no hard
// limit; today's sizing is the first values, so settings that probe nothing differently write no
// key, and rebuild as written.
#[test]
fn an_implied_key_written_before_the_probing_band_rebuilds_the_base_alone() {
    let older = r#"{
      "per_side": "tightest",
      "min_efficacy": { "numerator": 1, "denominator": 10000 },
      "per_round": 200,
      "pairs": 64,
      "probe": "on",
      "effort": 256,
      "per_probe": 4096
    }"#;
    let form: written::implied::Implied = serde_json::from_str(older).unwrap();
    let rebuilt = form.rebuild().unwrap();
    assert_eq!(rebuilt.effort, gomory_settings::Count::new(256));
    assert_eq!(rebuilt.offset, gomory_settings::Count::new(0));
    assert_eq!(rebuilt.band, implied_bound::Band::FIXED);
    assert_eq!(rebuilt.hard, None);

    let today = milp_core::cut::settings::implied::Implied::default();
    assert_eq!(today.effort, gomory_settings::Count::new(3_333));
    assert_eq!(today.offset, gomory_settings::Count::new(10_000));
    assert_eq!(today.band, implied_bound::Band::SUCCESS);
    assert!(written::implied::Implied::of(today).is_first());
    assert_eq!(written::implied::Implied::first().rebuild().unwrap(), today);
    let upside: written::implied::Implied = serde_json::from_str(&older.replace(
        r#""per_probe": 4096"#,
        r#""per_probe": 4096, "band": { "lower": 2, "upper": 1 }"#,
    ))
    .unwrap();
    assert!(upside.rebuild().is_err());
}
