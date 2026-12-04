#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;

use proptest::prelude::*;
use proptest::sample;
use proptest::test_runner::{Config, FileFailurePersistence, RngSeed};

use milp_exact::decimal;
use milp_format::instance;
use milp_format::mps;

const SEED: u64 = 0x5EED_0000_0000_AD01;

fn config() -> Config {
    Config {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|cases| cases.parse().ok())
            .unwrap_or(128),
        rng_seed: RngSeed::Fixed(SEED),
        failure_persistence: Some(Box::new(FileFailurePersistence::WithSource("regressions"))),
        source_file: Some(file!()),
        ..Config::default()
    }
}

const ADVERSARIAL_TOKENS: [&str; 42] = [
    "NAME",
    "OBJSENSE",
    "MIN",
    "MAX",
    "ROWS",
    "COLUMNS",
    "RHS",
    "RANGES",
    "BOUNDS",
    "ENDATA",
    "SOS",
    "QUADOBJ",
    "QSECTION",
    "QMATRIX",
    "QCMATRIX",
    "INDICATORS",
    "N",
    "E",
    "L",
    "G",
    "UP",
    "LO",
    "FX",
    "FR",
    "MI",
    "PL",
    "BV",
    "LI",
    "UI",
    "SC",
    "SI",
    "'MARKER'",
    "'INTORG'",
    "'INTEND'",
    "1e99999",
    "1e-99999",
    "1e999999999999999999999",
    "NaN",
    "inf",
    "-inf",
    "170141183460469231731687303715884105728",
    "-9223372036854775809",
];

fn adversarial_line() -> impl Strategy<Value = String> {
    let prefix = prop_oneof![
        Just(""),
        Just(" "),
        Just("  "),
        Just("\t"),
        Just("*"),
        Just("* "),
        Just("    "),
    ];
    let name_or_token = prop_oneof![
        3 => sample::select(&ADVERSARIAL_TOKENS[..]).prop_map(str::to_owned),
        1 => "[a-zA-Z0-9_.'+-]{1,16}",
        1 => Just("X".repeat(256)),
        1 => "\\PC{0,24}",
    ];
    (prefix, prop::collection::vec(name_or_token, 0..=7))
        .prop_map(|(lead, tokens)| format!("{lead}{}", tokens.join(" ")))
}

fn adversarial_mps_text() -> impl Strategy<Value = String> {
    (
        prop::collection::vec(adversarial_line(), 0..32),
        prop_oneof![Just("\n"), Just("\r\n")],
        any::<bool>(),
    )
        .prop_map(|(lines, sep, include_endata)| {
            let mut joined = lines.join(sep);
            if include_endata {
                joined.push_str(sep);
                joined.push_str("ENDATA");
                joined.push_str(sep);
            }
            joined
        })
}

fn exercise_parsed(parsed: &mps::Mps) -> Result<(), TestCaseError> {
    let _ = parsed.constant();
    let _ = parsed.kinds();
    let _ = parsed.boxes();
    let _ = parsed.sides();
    let _ = parsed.instance();

    if let Ok(written) = parsed.text() {
        let reparsed = mps::Mps::parse(&written)
            .map_err(|err| TestCaseError::fail(format!("reparsing written MPS failed: {err}")))?;
        prop_assert_eq!(&reparsed, parsed);
    }
    Ok(())
}

#[test]
fn rejects_or_handles_extreme_exponents_nonfinite_massive_ints_and_scrambled_sections() {
    let invalid_parse_cases = [
        // Extreme exponents
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e99999\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e-99999\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  -1e1001\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e-1001\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e2147483648\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e-2147483648\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  1e99999999999999999999999999999\nENDATA\n",
        // Non-finite tokens
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  NaN\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  nan\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  inf\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  -inf\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  Infinity\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  -Infinity\nENDATA\n",
        // Duplicate names
        "ROWS\n N  COST\n E  R1\n L  R1\nENDATA\n",
        // Missing ENDATA
        "NAME          NOEND\nROWS\n N  COST\nCOLUMNS\n    X  COST  1\nRHS\n    RHS  COST  0\n",
        // Scrambled MPS keywords / sections out of order
        "RHS\n    RHS  R  1\nROWS\n L  R\nENDATA\n",
        "BOUNDS\n UP BND X 5\nCOLUMNS\n    X  R  1\nROWS\n L  R\nENDATA\n",
        "COLUMNS\n    X  COST  1\nROWS\n N  COST\nENDATA\n",
    ];

    for text in invalid_parse_cases {
        assert!(
            mps::Mps::parse(text).is_err(),
            "expected parse error for:\n{text}"
        );
    }

    let not_integer_cases = [
        // Massive integers beyond i64 and i128 (with X boxed so lowering checks integer range)
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  9223372036854775808\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  -9223372036854775809\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  170141183460469231731687303715884105728\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  99999999999999999999999999999999999999999999999999999999\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
    ];

    for text in not_integer_cases {
        let parsed = mps::Mps::parse(text).unwrap();
        assert!(
            matches!(parsed.instance(), Err(mps::Error::NotInteger { .. })),
            "expected NotInteger for:\n{text}"
        );
        let written = parsed.text().unwrap();
        assert_eq!(mps::Mps::parse(&written).unwrap(), parsed);
    }

    let accepted_edge_cases = [
        // Zero with extreme exponent normalizes cleanly to 0 (and is dropped by reader)
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  0e99999\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
        "ROWS\n N  COST\nCOLUMNS\n    X  COST  0.000e-99999\nBOUNDS\n LO BND  X  0\n UP BND  X  1\nENDATA\n",
        // Trailing data after ENDATA is ignored once ENDATA closes the MPS stream
        "ENDATA\nGARBAGE\n",
    ];

    for text in accepted_edge_cases {
        let parsed = mps::Mps::parse(text).unwrap();
        let _ = parsed.boxes();
        let _ = parsed.sides();
        let _ = parsed.constant();
        assert!(
            parsed.instance().is_ok(),
            "expected instance Ok for:\n{text}"
        );
        let written = parsed.text().unwrap();
        assert_eq!(mps::Mps::parse(&written).unwrap(), parsed);
    }

    // Long names (ASCII and multi-byte UTF-8) and truncated sections never panic or OOM.
    let long_ascii = "C".repeat(4096);
    let long_utf8 = "αβγδ".repeat(1024);
    let long_mps = format!(
        "NAME          {long_utf8}\nROWS\n N  {long_ascii}\n L  {long_utf8}\nCOLUMNS\n    {long_ascii}  {long_ascii}  170141183460469231731687303715884105728  {long_utf8}  -2\nRHS\n    RHS  {long_utf8}  9999999999999999999\nBOUNDS\n LO BND  {long_ascii}  -5\n UP BND  {long_ascii}  5\nENDATA\n"
    );
    let parsed = mps::Mps::parse(&long_mps).unwrap();
    assert!(matches!(
        parsed.instance(),
        Err(mps::Error::NotInteger { .. })
    ));
    assert_eq!(mps::Mps::parse(&parsed.text().unwrap()).unwrap(), parsed);

    // Truncated sections at every char boundary of a compact UTF-8 MPS, and at sampled boundaries of the long MPS.
    let short_mps = "NAME          αβγ\nROWS\n N  COST\n L  R1\nCOLUMNS\n    X1  COST  1  R1  -2\nRHS\n    RHS  R1  5\nBOUNDS\n LO BND  X1  -5\n UP BND  X1  5\nENDATA\n";
    for end in (0..=short_mps.len()).filter(|&i| short_mps.is_char_boundary(i)) {
        if let Some(slice) = short_mps.get(..end)
            && let Ok(prefix) = mps::Mps::parse(slice)
        {
            let _ = prefix.instance();
        }
    }
    for end in (0..=long_mps.len())
        .step_by(257)
        .chain(std::iter::once(long_mps.len()))
        .filter(|&i| long_mps.is_char_boundary(i))
    {
        if let Some(slice) = long_mps.get(..end)
            && let Ok(prefix) = mps::Mps::parse(slice)
        {
            let _ = prefix.instance();
        }
    }
}

const NAME_POOL: [&str; 12] = [
    "BND",
    "RHS",
    "'MARKER'",
    "MARKER",
    "1",
    "-0",
    "N",
    "E",
    "UP",
    "LO",
    "long_name_0123456789",
    "αβ",
];

fn unique_names(count: usize, prefix: &str) -> impl Strategy<Value = Vec<String>> {
    let prefix = prefix.to_owned();
    prop::collection::vec(
        prop::option::weighted(0.5, sample::select(&NAME_POOL[..])),
        count,
    )
    .prop_map(move |picks| {
        let mut seen = BTreeSet::new();
        picks
            .into_iter()
            .enumerate()
            .map(|(index, pick)| {
                let candidate = pick
                    .map(str::to_owned)
                    .filter(|name| seen.insert(name.clone()));
                candidate.unwrap_or_else(|| {
                    let fallback = format!("{prefix}_{index}");
                    seen.insert(fallback.clone());
                    fallback
                })
            })
            .collect()
    })
}

fn extreme_i64() -> impl Strategy<Value = i64> {
    prop_oneof![
        4 => -16_i64..=16,
        2 => -(1_i64 << 40)..=(1_i64 << 40),
        1 => Just(0),
        1 => Just(1),
        1 => Just(-1),
        1 => Just(1_i64 << 40),
        1 => Just(-(1_i64 << 40)),
        1 => Just(1_i64 << 53),
        1 => Just(-(1_i64 << 53)),
        1 => Just(i64::MIN),
        1 => Just(i64::MAX),
        2 => any::<i64>(),
    ]
}

fn nonzero_extreme_i64() -> impl Strategy<Value = i64> {
    extreme_i64().prop_filter("zero terms are dropped by MPS writer", |&v| v != 0)
}

fn column_box() -> impl Strategy<Value = (i64, i64, instance::Kind)> {
    let kind = prop_oneof![
        Just(instance::Kind::Continuous),
        Just(instance::Kind::Integer)
    ];
    prop_oneof![
        // Free-like extreme box
        Just((i64::MIN, i64::MAX)),
        Just((-(1_i64 << 53), 1_i64 << 53)),
        // Binary
        Just((0, 1)),
        // Fixed at extreme or zero values
        extreme_i64().prop_map(|v| (v, v)),
        // Zero lower with negative upper (ordering test in MPS bounds)
        (-1000_i64..=-1).prop_map(|u| (0, u)),
        // Arbitrary ordered box
        (extreme_i64(), extreme_i64()).prop_map(|(a, b)| (a.min(b), a.max(b))),
    ]
    .prop_flat_map(move |(lower, upper)| {
        if (lower, upper) == (0, 1) {
            (Just(lower), Just(upper), Just(instance::Kind::Integer)).boxed()
        } else {
            (Just(lower), Just(upper), kind.clone()).boxed()
        }
    })
}

fn row_range() -> impl Strategy<Value = instance::Range> {
    prop_oneof![
        extreme_i64().prop_map(instance::Range::Equal),
        extreme_i64().prop_map(instance::Range::AtLeast),
        extreme_i64().prop_map(instance::Range::AtMost),
        // Two-sided range including wide i64::MIN..=i64::MAX and degenerate lower == upper
        (extreme_i64(), extreme_i64()).prop_map(|(a, b)| instance::Range::Between {
            lower: a.min(b),
            upper: a.max(b),
        }),
    ]
}

fn row_terms(columns: usize) -> impl Strategy<Value = Vec<instance::Term>> {
    prop::collection::vec(prop::option::weighted(0.5, nonzero_extreme_i64()), columns).prop_map(
        |entries| {
            entries
                .into_iter()
                .enumerate()
                .filter_map(|(column, value)| {
                    Some(instance::Term {
                        column: u32::try_from(column).unwrap(),
                        value: value?,
                    })
                })
                .collect()
        },
    )
}

fn adversarial_instance() -> impl Strategy<Value = instance::Instance> {
    (0_usize..=6, 0_usize..=5, 0_usize..=3).prop_flat_map(|(cols, rows, objs)| {
        // Ensure writable when columns exist by requiring at least one row or objective.
        let objs = if cols > 0 && rows == 0 && objs == 0 {
            1
        } else {
            objs
        };
        (
            prop_oneof![
                Just(""),
                Just("ADV_MODEL"),
                Just("two words"),
                Just("ünï_α")
            ],
            prop::collection::vec(column_box(), cols),
            unique_names(cols, "col"),
            prop::collection::vec((row_terms(cols), row_range()), rows),
            prop::collection::vec(row_terms(cols), objs),
            unique_names(rows + objs, "row"),
        )
            .prop_map(
                |(name, col_specs, col_names, row_specs, obj_specs, row_names)| {
                    let (obj_names, constraint_names) = row_names.split_at(obj_specs.len());
                    let mut inst = instance::Instance::new(name);
                    for (name, (lower, upper, kind)) in col_names.into_iter().zip(col_specs) {
                        inst.column(name, lower, upper, kind);
                    }
                    for (name, (terms, range)) in constraint_names.iter().zip(row_specs) {
                        inst.row(name, terms, range);
                    }
                    for (name, terms) in obj_names.iter().zip(obj_specs) {
                        inst.objective(name, terms);
                    }
                    inst
                },
            )
    })
}

fn high_precision_decimal() -> impl Strategy<Value = decimal::Decimal> {
    prop_oneof![
        (-999_i64..=999, -20_i32..=20)
            .prop_map(|(m, e)| decimal::Decimal::integer(m).shifted(e).unwrap()),
        (any::<i64>(), -10_i32..=10)
            .prop_map(|(m, e)| decimal::Decimal::integer(m).shifted(e).unwrap()),
        Just(
            "1.2345678901234567890123456789"
                .parse::<decimal::Decimal>()
                .unwrap()
        ),
        Just(
            "-0.000000000000000000000001"
                .parse::<decimal::Decimal>()
                .unwrap()
        ),
        Just(
            "9999999999999999999999999999999999999999"
                .parse::<decimal::Decimal>()
                .unwrap()
        ),
    ]
}

fn adversarial_mps_model() -> impl Strategy<Value = mps::Mps> {
    (1_usize..=4, 1_usize..=5).prop_flat_map(|(rows, cols)| {
        let row_kind = prop_oneof![
            Just(mps::Kind::Free),
            Just(mps::Kind::Equal),
            Just(mps::Kind::Less),
            Just(mps::Kind::Greater),
        ];
        let nonzero_dec = high_precision_decimal().prop_filter("nonzero", |d| !d.is_zero());
        let col_entries = prop::collection::vec((0..rows, nonzero_dec), 0..=4).prop_map(|pairs| {
            pairs
                .into_iter()
                .map(|(row, value)| mps::Entry { row, value })
                .collect::<Vec<_>>()
        });
        let col_kind = prop_oneof![
            Just(instance::Kind::Continuous),
            Just(instance::Kind::Integer),
        ];
        let rhs_entries = prop::collection::vec((0..rows, high_precision_decimal()), 0..=4)
            .prop_map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(row, value)| mps::Entry { row, value })
                    .collect::<Vec<_>>()
            });
        let range_entries = prop::collection::vec((0..rows, high_precision_decimal()), 0..=3)
            .prop_map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(row, value)| mps::Entry { row, value })
                    .collect::<Vec<_>>()
            });
        let bound_kind = prop_oneof![
            Just(mps::Limit::Upper),
            Just(mps::Limit::Lower),
            Just(mps::Limit::Fixed),
            Just(mps::Limit::Free),
            Just(mps::Limit::Minus),
            Just(mps::Limit::Plus),
            Just(mps::Limit::Binary),
            Just(mps::Limit::IntegerLower),
            Just(mps::Limit::IntegerUpper),
        ];
        let bound_gen = (0..cols, bound_kind, high_precision_decimal(), any::<bool>()).prop_map(
            |(column, kind, dec, with_bv_val)| {
                let value = if kind.valued() || (kind == mps::Limit::Binary && with_bv_val) {
                    Some(dec)
                } else {
                    None
                };
                mps::Bound {
                    column,
                    kind,
                    value,
                }
            },
        );
        (
            prop_oneof![Just(mps::Sense::Minimise), Just(mps::Sense::Maximise)],
            prop::collection::vec(row_kind, rows),
            unique_names(rows, "r"),
            prop::collection::vec((col_kind, col_entries), cols),
            unique_names(cols, "c"),
            rhs_entries,
            range_entries,
            prop::collection::vec(bound_gen, 0..=8),
        )
            .prop_map(
                |(sense, row_kinds, row_names, col_specs, col_names, rhs, ranges, bounds)| {
                    let rows = row_kinds
                        .into_iter()
                        .zip(row_names)
                        .map(|(kind, name)| mps::Row { name, kind })
                        .collect();
                    let columns = col_specs
                        .into_iter()
                        .zip(col_names)
                        .map(|((kind, entries), name)| mps::Column {
                            name,
                            kind,
                            entries,
                        })
                        .collect();
                    mps::Mps::new(
                        "ADV_MPS".to_owned(),
                        sense,
                        mps::Sections::new(rows, columns, rhs, ranges, bounds),
                    )
                },
            )
    })
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn arbitrary_utf8_and_mps_keywords_never_panic_or_oom(text in adversarial_mps_text()) {
        if let Ok(parsed) = mps::Mps::parse(&text) {
            exercise_parsed(&parsed)?;
        }
    }

    #[test]
    fn arbitrary_raw_bytes_never_panic_or_oom(bytes in prop::collection::vec(any::<u8>(), 0..2048)) {
        let lossy = String::from_utf8_lossy(&bytes);
        if let Ok(parsed) = mps::Mps::parse(&lossy) {
            exercise_parsed(&parsed)?;
        }
    }

    #[test]
    fn adversarial_instances_round_trip_with_exact_equality(instance in adversarial_instance()) {
        let written = mps::Mps::from_instance(&instance);
        let text = written.text().unwrap();
        let parsed = mps::Mps::parse(&text).unwrap();

        prop_assert_eq!(&parsed, &written);
        prop_assert_eq!(parsed.instance().unwrap(), instance);
    }

    #[test]
    fn adversarial_mps_inputs_preserve_exact_decimals_and_constant(model in adversarial_mps_model()) {
        let text = model.text().unwrap();
        let parsed = mps::Mps::parse(&text).unwrap();

        prop_assert_eq!(&parsed, &model);
        prop_assert_eq!(parsed.constant(), model.constant());
        prop_assert_eq!(parsed.kinds(), model.kinds());
        prop_assert_eq!(parsed.boxes().is_ok(), model.boxes().is_ok());
        prop_assert_eq!(parsed.sides().is_ok(), model.sides().is_ok());

        if let Ok(boxes) = parsed.boxes() {
            prop_assert_eq!(boxes, model.boxes().unwrap());
        }
        if let Ok(sides) = parsed.sides() {
            prop_assert_eq!(sides, model.sides().unwrap());
        }
    }
}

#[test]
fn objsense_max_ranges_offsets_and_all_bound_types_round_trip_exactly() {
    let text = "\
NAME          ADV_OFFSET
OBJSENSE
    MAX
ROWS
 N  COST
 E  EQ_POS
 E  EQ_NEG
 L  LE_RNG
 G  GE_RNG
COLUMNS
    MARKER    'MARKER'    'INTORG'
    X_BIN     COST      -1099511627776   EQ_POS  1
    X_BIN     LE_RNG    2
    MARKER    'MARKER'    'INTEND'
    X_FREE    COST      3   EQ_NEG  -1   GE_RNG  5
    X_FIXED   EQ_POS    1   EQ_NEG  1
    X_WIDE    COST      1   LE_RNG  1    GE_RNG  1
    X_BV_BARE COST      2
RHS
    RHS       COST      -12345.6789
    RHS       EQ_POS    1000000000000000
    RHS       EQ_NEG    -1000000000000000
    RHS       LE_RNG    50
    RHS       GE_RNG    -50
RANGES
    RNG       EQ_POS    25
    RNG       EQ_NEG    -25
    RNG       LE_RNG    10
    RNG       GE_RNG    10
BOUNDS
 FR BND       X_FREE    99
 FX BND       X_FIXED   -42
 MI BND       X_WIDE    123
 PL BND       X_WIDE    -456
 LO BND       X_WIDE    -9223372036854775808
 UP BND       X_WIDE    9223372036854775807
 BV BND       X_BIN     1
 BV X_BV_BARE
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    let written = parsed.text().unwrap();
    let reparsed = mps::Mps::parse(&written).unwrap();
    assert_eq!(reparsed, parsed);

    // Objective constant is the negated RHS on the first free row.
    assert_eq!(
        parsed.constant(),
        "12345.6789".parse::<decimal::Decimal>().unwrap()
    );
    // Both X_BIN and X_BV_BARE are integer (one via INTORG+BV, one via standalone BV).
    assert_eq!(
        parsed.kinds(),
        vec![
            instance::Kind::Integer,
            instance::Kind::Continuous,
            instance::Kind::Continuous,
            instance::Kind::Continuous,
            instance::Kind::Integer,
        ]
    );
    assert_eq!(
        parsed.boxes().unwrap(),
        vec![
            (
                Some(decimal::Decimal::integer(0)),
                Some(decimal::Decimal::integer(1))
            ),
            (None, None),
            (
                Some(decimal::Decimal::integer(-42)),
                Some(decimal::Decimal::integer(-42))
            ),
            (
                Some(decimal::Decimal::integer(i64::MIN)),
                Some(decimal::Decimal::integer(i64::MAX))
            ),
            (
                Some(decimal::Decimal::integer(0)),
                Some(decimal::Decimal::integer(1))
            ),
        ]
    );
    // Free column X_FREE is refused as Unboxed when lowering to Instance.
    assert!(matches!(parsed.instance(), Err(mps::Error::Unboxed { .. })));

    // Boxing X_FREE still leaves a nonzero fractional offset on the free row, refused as ObjectiveConstant.
    let boxed_with_offset = text.replace(
        " FR BND       X_FREE    99\n",
        " LO BND       X_FREE    -10\n UP BND       X_FREE    10\n",
    );
    assert!(matches!(
        mps::Mps::parse(&boxed_with_offset).unwrap().instance(),
        Err(mps::Error::ObjectiveConstant { .. })
    ));

    // Removing the objective RHS offset as well lowers to an exact integer Instance.
    let lowerable = boxed_with_offset.replace("    RHS       COST      -12345.6789\n", "");
    let inst = mps::Mps::parse(&lowerable).unwrap().instance().unwrap();
    assert_eq!(
        inst.rows.iter().map(|r| r.range).collect::<Vec<_>>(),
        vec![
            instance::Range::Between {
                lower: 1_000_000_000_000_000,
                upper: 1_000_000_000_000_025,
            },
            instance::Range::Between {
                lower: -1_000_000_000_000_025,
                upper: -1_000_000_000_000_000,
            },
            instance::Range::Between {
                lower: 40,
                upper: 50,
            },
            instance::Range::Between {
                lower: -50,
                upper: -40,
            },
        ]
    );
    // Maximisation negates the objective coefficients.
    assert_eq!(
        inst.objectives.first().unwrap().terms,
        vec![
            instance::Term {
                column: 0,
                value: 1_099_511_627_776,
            },
            instance::Term {
                column: 1,
                value: -3,
            },
            instance::Term {
                column: 3,
                value: -1,
            },
            instance::Term {
                column: 4,
                value: -2,
            },
        ]
    );
}
