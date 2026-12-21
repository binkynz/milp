use milp_core::raw;
use milp_exact::decimal;
use milp_format::mps;

fn read_back(text: &str) -> (mps::Mps, mps::Mps) {
    let parsed = mps::Mps::parse(text).unwrap();
    let again = mps::Mps::parse(&parsed.text().unwrap()).unwrap();

    (parsed, again)
}

#[test]
fn refuses_to_write_an_empty_column_when_there_is_no_row() {
    let raw_model = raw::RawModel::new(
        "bare",
        vec![raw::RawColumn::new(
            "x0",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(
                Some(decimal::Decimal::integer(0)),
                Some(decimal::Decimal::integer(0)),
            ),
        )],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let written = mps::from_raw(&raw_model).unwrap();

    assert!(matches!(
        written.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "x0"
    ));
    let path = TempFile(std::env::temp_dir().join(unique_name("unwritable", "mps")));
    assert!(matches!(
        written.write(&path.0),
        Err(mps::Error::Unwritable { .. })
    ));
}

struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_name(tag: &str, ext: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "milp-format-{tag}-{}-{stamp}-{seq}.{ext}",
        std::process::id()
    )
}

#[test]
fn writes_a_file_with_no_rows_and_no_columns() {
    let raw_model = raw::RawModel::new("nothing", Vec::new(), Vec::new(), Vec::new()).unwrap();
    let written = mps::from_raw(&raw_model).unwrap();
    let read = mps::Mps::parse(&written.text().unwrap()).unwrap();

    assert_eq!(read, written);
    assert_eq!(mps::to_raw(&read).unwrap(), raw_model);
}

#[test]
fn writes_an_empty_column_on_an_empty_objective() {
    let raw_model = raw::RawModel::new(
        "idle",
        vec![raw::RawColumn::new(
            "x0",
            raw::RawVarKind::Integer,
            raw::RawBounds::new(
                Some(decimal::Decimal::integer(-3)),
                Some(decimal::Decimal::integer(5)),
            ),
        )],
        Vec::new(),
        vec![raw::RawObjective::minimize("cost", Vec::new())],
    )
    .unwrap();
    let written = mps::from_raw(&raw_model).unwrap();
    let read = mps::Mps::parse(&written.text().unwrap()).unwrap();

    assert_eq!(read, written);
    assert_eq!(mps::to_raw(&read).unwrap(), raw_model);
}

#[test]
fn round_trips_entries_on_a_row_named_like_the_marker() {
    let text = "\
NAME          MARKED
ROWS
 N  'MARKER'
 L  R
COLUMNS
    X         R         1   'MARKER'  2
    Y         'MARKER'  0   R         0
    Z         R         -1  'MARKER'  -4
RHS
    RHS       'MARKER'  0   R         3
ENDATA
";
    let (parsed, again) = read_back(text);

    assert_eq!(
        parsed
            .columns()
            .iter()
            .map(|column| column.entries.len())
            .collect::<Vec<_>>(),
        vec![2, 0, 2]
    );
    assert_eq!(again, parsed);
}

#[test]
fn round_trips_a_binary_bound_with_no_value_beside_a_column_named_bnd() {
    let text = "\
NAME          BINARY
ROWS
 N  COST
COLUMNS
    BND       COST      1
    1         COST      1
BOUNDS
 BV SET       1
 BV BND       BND       1
 BV 1
ENDATA
";
    let (parsed, again) = read_back(text);
    let bounds: Vec<(usize, Option<decimal::Decimal>)> = parsed
        .bounds()
        .iter()
        .map(|bound| (bound.column, bound.value.clone()))
        .collect();

    assert_eq!(
        bounds,
        vec![
            (1, None),
            (0, Some(decimal::Decimal::integer(1))),
            (1, None)
        ]
    );
    assert_eq!(again, parsed);
}

#[test]
fn round_trips_a_column_with_a_zero_lower_and_a_negative_upper() {
    let text = "\
NAME          EMPTYBOX
ROWS
 N  COST
COLUMNS
    X         COST      1
BOUNDS
 UP BND       X         -2
 LO BND       X         0
ENDATA
";
    let raw_model = mps::to_raw(&mps::Mps::parse(text).unwrap()).unwrap();
    assert_eq!(
        raw_model
            .columns
            .iter()
            .map(|column| (
                column.bounds.lower().cloned(),
                column.bounds.upper().cloned()
            ))
            .collect::<Vec<_>>(),
        vec![(
            Some(decimal::Decimal::integer(0)),
            Some(decimal::Decimal::integer(-2))
        )]
    );

    let written = mps::from_raw(&raw_model).unwrap();
    let read = mps::Mps::parse(&written.text().unwrap()).unwrap();
    assert_eq!(read, written);
    assert_eq!(mps::to_raw(&read).unwrap(), raw_model);
}

// Columns BND and 5 on one objective row, with the given RHS, ranges and bounds.
fn hand_built(
    entries: Vec<mps::Entry>,
    rhs: Vec<mps::Entry>,
    ranges: Vec<mps::Entry>,
    bounds: Vec<mps::Bound>,
) -> mps::Mps {
    let one = |row| mps::Entry {
        row,
        value: decimal::Decimal::integer(1),
    };
    let rows = vec![mps::Row {
        name: "COST".to_owned(),
        kind: mps::Kind::Free,
    }];
    let columns = vec![
        mps::Column {
            name: "BND".to_owned(),
            kind: raw::RawVarKind::Continuous,
            entries: vec![one(0)],
        },
        mps::Column {
            name: "5".to_owned(),
            kind: raw::RawVarKind::Continuous,
            entries: [vec![one(0)], entries].concat(),
        },
    ];
    let sections = mps::Sections::new(rows, columns, rhs, ranges, bounds);

    mps::Mps::new("HAND".to_owned(), mps::Sense::Minimise, sections)
}

#[test]
fn refuses_a_valued_bound_with_no_value() {
    for kind in [
        mps::Limit::Upper,
        mps::Limit::Lower,
        mps::Limit::Fixed,
        mps::Limit::IntegerLower,
        mps::Limit::IntegerUpper,
    ] {
        let bound = mps::Bound {
            column: 1,
            kind,
            value: None,
        };
        let model = hand_built(vec![], vec![], vec![], vec![bound]);

        assert!(
            matches!(
                model.text(),
                Err(mps::Error::Unwritable { column, .. }) if column == "5"
            ),
            "{kind:?}"
        );
    }
}

#[test]
fn refuses_a_reference_past_the_model() {
    let dangling = mps::Entry {
        row: 1,
        value: decimal::Decimal::integer(2),
    };
    let bound = mps::Bound {
        column: 2,
        kind: mps::Limit::Upper,
        value: Some(decimal::Decimal::integer(4)),
    };
    let cases = [
        (
            hand_built(vec![dangling.clone()], vec![], vec![], vec![]),
            "row",
            1,
        ),
        (
            hand_built(vec![], vec![dangling.clone()], vec![], vec![]),
            "row",
            1,
        ),
        (hand_built(vec![], vec![], vec![dangling], vec![]), "row", 1),
        (hand_built(vec![], vec![], vec![], vec![bound]), "column", 2),
    ];

    for (model, expected, at) in cases {
        assert!(
            matches!(
                model.text(),
                Err(mps::Error::Dangling { what, index }) if what == expected && index == at
            ),
            "{expected} {at}"
        );
    }
}

#[test]
fn parses_and_round_trips_objname() {
    let two_line = "\
NAME          OBJSEL
OBJNAME
    ALT
ROWS
 N  FIRST
 N  ALT
 L  LIM
COLUMNS
    X         FIRST     1     ALT       2     LIM       1
RHS
    RHS1      FIRST     9     ALT       -4    LIM       5
ENDATA
";
    let inline = two_line.replace("OBJNAME\n    ALT", "OBJNAME       ALT");

    for text in [two_line, inline.as_str()] {
        let parsed = mps::Mps::parse(text).unwrap();
        assert_eq!(parsed.objname(), Some("ALT"));
        assert_eq!(parsed.objective(), Some(1));
        assert_eq!(parsed.constant(), decimal::Decimal::integer(4));
        let written = parsed.text().unwrap();
        assert_eq!(mps::Mps::parse(&written).unwrap(), parsed);
    }
}
