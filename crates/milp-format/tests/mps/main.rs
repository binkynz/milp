#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod convention;
mod edge;
mod generate;
mod malformed;
mod raw;
mod round_trip;
mod text;

use std::fs;

use proptest::test_runner::{Config, FileFailurePersistence, RngSeed};

use milp_exact::decimal;
use milp_format::{instance, mps};

const SEED: u64 = 0x5EED_0000_0000_000F;

const SAMPLE_LP: &str = "\
NAME          SAMPLELP
ROWS
 N  COST
 E  BAL0
 E  BAL1
 L  CAP0
 L  CAP1
COLUMNS
    X01       COST      -4    BAL0      1
    X01       CAP0      2
    X02       COST      -3    BAL0      -1
    X02       BAL1      1     CAP0      1
    X03       COST      2     BAL1      -1
    X03       CAP1      3
    X04       COST      5     CAP1      1
RHS
    RHS1      BAL0      0     CAP0      80
    RHS1      BAL1      0     CAP1      500
ENDATA
";

fn config() -> Config {
    Config {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|cases| cases.parse().ok())
            .unwrap_or(256),
        rng_seed: RngSeed::Fixed(SEED),
        failure_persistence: Some(Box::new(FileFailurePersistence::WithSource("regressions"))),
        source_file: Some(file!()),
        ..Config::default()
    }
}

#[test]
fn round_trips_gzipped_mps_file() {
    let original = mps::Mps::parse(SAMPLE_LP).unwrap();

    assert_eq!(original.name(), "SAMPLELP");
    assert_eq!(original.rows().len(), 5);
    assert_eq!(original.columns().len(), 4);
    assert_eq!(
        original
            .columns()
            .iter()
            .map(|column| column.entries.len())
            .sum::<usize>(),
        12
    );
    assert_eq!(
        mps::Mps::parse(&original.text().unwrap()).unwrap(),
        original
    );

    let directory = std::env::temp_dir().join("milp-format-gzip");
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("sample.mps.gz");
    original.write(&path).unwrap();
    assert_eq!(mps::Mps::read(&path).unwrap(), original);
    let _ = fs::remove_file(&path);
}

#[test]
fn reads_sample_sides_and_boxes() {
    let original = mps::Mps::parse(SAMPLE_LP).unwrap();
    let sides = original.sides().unwrap();
    let boxes = original.boxes().unwrap();

    let row = |name: &str| {
        original
            .rows()
            .iter()
            .position(|row| row.name == name)
            .unwrap()
    };
    let side = |name: &str| {
        let (lower, upper) = sides.get(row(name)).unwrap();
        (
            lower.as_ref().map(ToString::to_string),
            upper.as_ref().map(ToString::to_string),
        )
    };
    assert_eq!(side("COST"), (None, None));
    assert_eq!(side("BAL0"), (Some("0".to_owned()), Some("0".to_owned())));
    assert_eq!(side("CAP0"), (None, Some("80".to_owned())));
    assert_eq!(side("CAP1"), (None, Some("500".to_owned())));
    assert!(
        boxes
            .iter()
            .all(|bounds| *bounds == (Some("0".parse().unwrap()), None))
    );
}

#[test]
fn round_trips_ranges_markers_and_maximisation() {
    let text = "\
NAME          RANGED
OBJSENSE
    MAX
ROWS
 N  COST
 E  EQ
 L  LE
 G  GE
 E  EQNEG
COLUMNS
    MARKER    'MARKER'    'INTORG'
    X         COST      1   EQ   1
    X         LE        2
    MARKER    'MARKER'    'INTEND'
    Y         COST      -3  GE   1
    Y         EQNEG     1
RHS
    RHS       EQ        4   LE   10
    RHS       GE        -2  EQNEG 5
RANGES
    RNG       EQ        3   LE   4
    RNG       GE        6   EQNEG -2
BOUNDS
 UP BND       X         7
 LO BND       Y         -4
 UP BND       Y         9
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    assert_eq!(mps::Mps::parse(&parsed.text().unwrap()).unwrap(), parsed);

    let instance = parsed.instance().unwrap();
    let ranges: Vec<instance::Range> = instance.rows.iter().map(|row| row.range).collect();
    assert_eq!(
        ranges,
        vec![
            instance::Range::Between { lower: 4, upper: 7 },
            instance::Range::Between {
                lower: 6,
                upper: 10
            },
            instance::Range::Between {
                lower: -2,
                upper: 4
            },
            instance::Range::Between { lower: 3, upper: 5 },
        ]
    );
    assert_eq!(
        instance.columns.first().map(|column| column.kind),
        Some(instance::Kind::Integer)
    );
    assert_eq!(
        instance
            .objectives
            .first()
            .map(|objective| objective.terms.clone()),
        Some(vec![
            instance::Term {
                column: 0,
                value: -1
            },
            instance::Term {
                column: 1,
                value: 3
            },
        ])
    );
    assert!(matches!(
        mps::Mps::parse(&text.replace(" UP BND       Y         9\n", ""))
            .unwrap()
            .instance(),
        Err(mps::Error::Unboxed { .. })
    ));
}

#[test]
fn reads_every_bound_type_and_an_inline_sense() {
    let text = "\
NAME          BOUNDS
OBJSENSE MAX
ROWS
 N  COST
 L  LIM
COLUMNS
    FX        COST      1   LIM  1
    FR        LIM       1
    MI        LIM       1
    PL        LIM       1
    BV        LIM       1
    NEG       LIM       1
    NEGLO     LIM       1
    EMPTY     COST      0
RHS
    RHS       LIM       10
BOUNDS
 FX BND       FX        3
 FR BND       FR
 MI BND       MI
 UP BND       MI        4
 UP BND       PL        8
 PL BND       PL
 BV BND       BV
 UP BND       NEG       -2
 LO BND       NEGLO     0
 UP BND       NEGLO     -5
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    let decimal = |value: i64| Some(decimal::Decimal::integer(value));

    assert_eq!(parsed.sense(), mps::Sense::Maximise);
    assert_eq!(
        parsed.boxes().unwrap(),
        vec![
            (decimal(3), decimal(3)),
            (None, None),
            (None, decimal(4)),
            (decimal(0), None),
            (decimal(0), decimal(1)),
            (None, decimal(-2)),
            (None, decimal(-5)),
            (decimal(0), None),
        ]
    );
    assert_eq!(
        parsed.columns().last().map(|column| column.entries.len()),
        Some(0)
    );
    assert_eq!(mps::Mps::parse(&parsed.text().unwrap()).unwrap(), parsed);

    let boxed = text
        .replace(
            " FR BND       FR\n",
            " LO BND       FR        -1\n UP BND       FR        1\n",
        )
        .replace(
            " UP BND       PL        8\n PL BND       PL\n",
            " UP BND       PL        8\n",
        )
        .replace(
            " UP BND       NEGLO     -5\n",
            " LO BND       NEGLO     -9\n UP BND       NEGLO     -5\n",
        )
        .replace(
            " UP BND       NEG       -2\n",
            " UP BND       NEG       -2\n LO BND       NEG       -6\n",
        )
        .replace(" MI BND       MI\n", " LO BND       MI        -7\n")
        .replace(
            "ENDATA",
            " LO BND       EMPTY     2\n UP BND       EMPTY     2\nENDATA",
        );
    let instance = mps::Mps::parse(&boxed).unwrap().instance().unwrap();
    let boxes: Vec<(i64, i64)> = instance
        .columns
        .iter()
        .map(|column| (column.lower, column.upper))
        .collect();

    assert_eq!(
        boxes,
        vec![
            (3, 3),
            (-1, 1),
            (-7, 4),
            (0, 8),
            (0, 1),
            (-6, -2),
            (-9, -5),
            (2, 2),
        ]
    );
    assert_eq!(
        instance
            .objectives
            .first()
            .map(|objective| objective.terms.clone()),
        Some(vec![instance::Term {
            column: 0,
            value: -1
        }])
    );
}

#[test]
fn round_trips_a_column_with_no_entries() {
    let mut instance = instance::Instance::new("lonely");
    let a = instance.column("a", 0, 4, instance::Kind::Continuous);
    instance.column("b", -1, 3, instance::Kind::Continuous);
    instance.column("c", 2, 7, instance::Kind::Integer);
    instance.row(
        "only",
        [instance::Term {
            column: a,
            value: 1,
        }],
        instance::Range::AtMost(3),
    );
    instance.objective(
        "cost",
        [instance::Term {
            column: a,
            value: 2,
        }],
    );

    let written = mps::Mps::from_instance(&instance);
    let read = mps::Mps::parse(&written.text().unwrap()).unwrap();

    assert_eq!(read, written);
    assert_eq!(read.instance().unwrap(), instance);
}
