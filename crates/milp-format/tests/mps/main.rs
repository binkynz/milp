#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod convention;
mod edge;
mod generate;
mod malformed;
mod round_trip;
mod text;

use std::fs;

use milp_core::raw;
use milp_exact::decimal;
use milp_format::mps;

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

    let directory = TempDir::create("gzip");
    let path = directory.0.join("sample.mps.gz");
    original.write(&path).unwrap();
    assert_eq!(mps::Mps::read(&path).unwrap(), original);
}

fn unique_temp_path(tag: &str, ext: Option<&str>) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = match ext {
        Some(ext) => format!("milp-format-{tag}-{pid}-{stamp}-{seq}.{ext}"),
        None => format!("milp-format-{tag}-{pid}-{stamp}-{seq}"),
    };
    std::env::temp_dir().join(name)
}

pub(crate) struct TempDir(pub(crate) std::path::PathBuf);

impl TempDir {
    pub(crate) fn create(tag: &str) -> Self {
        let path = unique_temp_path(tag, None);
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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

    let raw_model = mps::to_raw(&parsed).unwrap();
    let bounds: Vec<(Option<decimal::Decimal>, Option<decimal::Decimal>)> = raw_model
        .rows
        .iter()
        .map(|row| (row.lower.clone(), row.upper.clone()))
        .collect();
    let d = |v: i64| Some(decimal::Decimal::integer(v));
    assert_eq!(
        bounds,
        vec![(d(4), d(7)), (d(6), d(10)), (d(-2), d(4)), (d(3), d(5)),]
    );
    assert_eq!(
        raw_model.columns.first().map(|column| column.kind),
        Some(raw::RawVarKind::Integer)
    );
    assert_eq!(
        raw_model
            .objectives
            .first()
            .map(|objective| (objective.sense, objective.terms.clone())),
        Some((
            raw::RawSense::Maximize,
            vec![
                (0, decimal::Decimal::integer(1)),
                (1, decimal::Decimal::integer(-3)),
            ]
        ))
    );
    let unboxed = mps::Mps::parse(&text.replace(" UP BND       Y         9\n", "")).unwrap();
    let unboxed_raw = mps::to_raw(&unboxed).unwrap();
    assert!(
        unboxed_raw
            .columns
            .get(1)
            .is_some_and(|c| c.bounds.upper().is_none())
    );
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
            (decimal(0), decimal(-5)),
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
    let raw_model = mps::to_raw(&mps::Mps::parse(&boxed).unwrap()).unwrap();
    let boxes: Vec<(i64, i64)> = raw_model
        .columns
        .iter()
        .map(|column| {
            (
                column.bounds.lower().unwrap().to_string().parse().unwrap(),
                column.bounds.upper().unwrap().to_string().parse().unwrap(),
            )
        })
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
        raw_model
            .objectives
            .first()
            .map(|objective| (objective.sense, objective.terms.clone())),
        Some((
            raw::RawSense::Maximize,
            vec![(0, decimal::Decimal::integer(1))]
        ))
    );
}

#[test]
fn round_trips_a_column_with_no_entries() {
    let raw_model = raw::RawModel::new(
        "lonely",
        vec![
            raw::RawColumn::new(
                "a",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(
                    Some(decimal::Decimal::integer(0)),
                    Some(decimal::Decimal::integer(4)),
                ),
            ),
            raw::RawColumn::new(
                "b",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(
                    Some(decimal::Decimal::integer(-1)),
                    Some(decimal::Decimal::integer(3)),
                ),
            ),
            raw::RawColumn::new(
                "c",
                raw::RawVarKind::Integer,
                raw::RawBounds::new(
                    Some(decimal::Decimal::integer(2)),
                    Some(decimal::Decimal::integer(7)),
                ),
            ),
        ],
        vec![raw::RawRow::at_most(
            "only",
            vec![(0, decimal::Decimal::integer(1))],
            decimal::Decimal::integer(3),
        )],
        vec![raw::RawObjective::minimize(
            "cost",
            vec![(0, decimal::Decimal::integer(2))],
        )],
    )
    .unwrap();

    let written = mps::from_raw(&raw_model).unwrap();
    let read = mps::Mps::parse(&written.text().unwrap()).unwrap();

    assert_eq!(read, written);
    assert_eq!(mps::to_raw(&read).unwrap(), raw_model);
}
