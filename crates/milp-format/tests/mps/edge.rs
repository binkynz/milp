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
    let dir = super::TempDir::create("unwritable");
    let path = dir.0.join("unwritable.mps");
    assert!(matches!(
        written.write(&path),
        Err(mps::Error::Unwritable { .. })
    ));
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
    let cases = [
        (" BV SET       1\n", vec![(1, None)]),
        (" BV BND       1\n", vec![(1, None)]),
        (
            " BV BND       BND       1\n",
            vec![(0, Some(decimal::Decimal::integer(1)))],
        ),
        (" BV 1\n", vec![(1, None)]),
    ];
    for (line, expected) in cases {
        let text = format!(
            "\
NAME          BINARY
ROWS
 N  COST
COLUMNS
    BND       COST      1
    1         COST      1
BOUNDS
{line}ENDATA
"
        );
        let (parsed, again) = read_back(&text);
        let bounds: Vec<(usize, Option<decimal::Decimal>)> = parsed
            .bounds()
            .iter()
            .map(|bound| (bound.column, bound.value.clone()))
            .collect();

        assert_eq!(bounds, expected, "{line}");
        assert_eq!(again, parsed, "{line}");
    }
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

#[test]
fn round_trips_fixed_marker_row_with_embedded_spaces_and_scientific_values() {
    let text = "\
NAME          FIXEDSC
ROWS
 N  'MARKER'
 L  R   1
COLUMNS
    A   1     'MARKER'  2              R   1     1e-11
RHS
    RHS       R   1     1e15
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    let written = parsed.text().unwrap();

    let marker_line = written
        .lines()
        .find(|line| line.starts_with("    A   1     'MARKER'"))
        .expect("marker entry line");
    assert_eq!(
        marker_line.get(39..47),
        Some("'MARKER'"),
        "second 'MARKER' row must align at column 39: {marker_line:?}"
    );
    assert!(
        written.contains("1e-11"),
        "coefficient 1e-11 must stay compact in fixed-format output:\n{written}"
    );
    assert!(
        written.contains("1e15"),
        "RHS 1e15 must stay compact in fixed-format output:\n{written}"
    );

    let reparsed = mps::Mps::parse(&written).unwrap();
    assert_eq!(reparsed, parsed);
}

#[test]
fn round_trips_fixed_dot_leading_decimals_with_embedded_spaces() {
    let text = "\
NAME          DOTLEAD
ROWS
 N  OBJ
 L  R   1
 L  R   2
COLUMNS
    A   1     R   1     .12345678901
    A   1     R   2     -.1234567891
ENDATA
";
    let parsed = mps::Mps::parse(text).unwrap();
    let written = parsed.text().unwrap();

    let pos_line = written
        .lines()
        .find(|line| line.starts_with("    A   1") && line.contains("R   1"))
        .expect("positive decimal line");
    assert_eq!(pos_line.get(24..36), Some(".12345678901"));
    let neg_line = written
        .lines()
        .find(|line| line.starts_with("    A   1") && line.contains("R   2"))
        .expect("negative decimal line");
    assert_eq!(neg_line.get(24..36), Some("-.1234567891"));

    let reparsed = mps::Mps::parse(&written).unwrap();
    assert_eq!(reparsed, parsed);
}

#[test]
fn refuses_fixed_width_values_exceeding_twelve_characters() {
    for value in [
        decimal::Decimal::integer(1_234_567_890_123_i128),
        "1.234567890123".parse::<decimal::Decimal>().unwrap(),
    ] {
        let sections = mps::Sections::new(
            vec![
                mps::Row {
                    name: "OBJ".to_owned(),
                    kind: mps::Kind::Free,
                },
                mps::Row {
                    name: "R   1".to_owned(),
                    kind: mps::Kind::Less,
                },
            ],
            vec![mps::Column {
                name: "A   1".to_owned(),
                kind: raw::RawVarKind::Continuous,
                entries: vec![mps::Entry { row: 1, value }],
            }],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let model = mps::Mps::new("WIDE".to_owned(), mps::Sense::Minimise, sections);
        assert!(matches!(
            model.text(),
            Err(mps::Error::Unwritable { column, .. }) if column == "A   1"
        ));
    }

    // Overlong RHS in fixed-width mode also returns Unwritable instead of malformed card.
    let sections = mps::Sections::new(
        vec![
            mps::Row {
                name: "OBJ".to_owned(),
                kind: mps::Kind::Free,
            },
            mps::Row {
                name: "R   1".to_owned(),
                kind: mps::Kind::Less,
            },
        ],
        vec![mps::Column {
            name: "A   1".to_owned(),
            kind: raw::RawVarKind::Continuous,
            entries: vec![mps::Entry {
                row: 1,
                value: decimal::Decimal::integer(1),
            }],
        }],
        vec![mps::Entry {
            row: 1,
            value: decimal::Decimal::integer(1_234_567_890_123_i128),
        }],
        Vec::new(),
        Vec::new(),
    );
    let model = mps::Mps::new("WIDERHS".to_owned(), mps::Sense::Minimise, sections);
    assert!(matches!(
        model.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "R   1"
    ));
}

#[test]
fn refuses_overlong_or_non_ascii_names_in_fixed_width_mode() {
    let base_rows = || {
        vec![
            mps::Row {
                name: "OBJ".to_owned(),
                kind: mps::Kind::Free,
            },
            mps::Row {
                name: "R   1".to_owned(),
                kind: mps::Kind::Less,
            },
        ]
    };
    let base_col = || {
        vec![mps::Column {
            name: "A   1".to_owned(),
            kind: raw::RawVarKind::Continuous,
            entries: vec![mps::Entry {
                row: 1,
                value: decimal::Decimal::integer(1),
            }],
        }]
    };

    // >8-char row name rejected in fixed-width mode (ROWS).
    let long_row = mps::Mps::new(
        "LONGROW".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(
            vec![
                mps::Row {
                    name: "OBJ".to_owned(),
                    kind: mps::Kind::Free,
                },
                mps::Row {
                    name: "ROW_LONG9".to_owned(),
                    kind: mps::Kind::Less,
                },
            ],
            base_col(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    );
    assert!(matches!(
        long_row.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "ROW_LONG9"
    ));

    // >8-char column name rejected in fixed-width mode (COLUMNS/BOUNDS).
    let long_col = mps::Mps::new(
        "LONGCOL".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(
            base_rows(),
            vec![mps::Column {
                name: "COL_LONG9".to_owned(),
                kind: raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 1,
                    value: decimal::Decimal::integer(1),
                }],
            }],
            Vec::new(),
            Vec::new(),
            vec![mps::Bound {
                column: 0,
                kind: mps::Limit::Upper,
                value: Some(decimal::Decimal::integer(5)),
            }],
        ),
    );
    assert!(matches!(
        long_col.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "COL_LONG9"
    ));

    // >8-char SOS name.
    let long_sos = mps::Mps::new(
        "LONGSOS".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(base_rows(), base_col(), Vec::new(), Vec::new(), Vec::new()).with_sos(
            vec![mps::Sos {
                kind: mps::SosKind::S1,
                name: "SOS_LONG9".to_owned(),
                priority: Some(decimal::Decimal::integer(1)),
                entries: vec![mps::SosEntry {
                    column: 0,
                    weight: Some(decimal::Decimal::integer(2)),
                }],
            }],
        ),
    );
    assert!(matches!(
        long_sos.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "SOS_LONG9"
    ));

    // Non-ASCII name in fixed-width mode is rejected.
    let non_ascii = mps::Mps::new(
        "NONASCII".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(
            base_rows(),
            vec![mps::Column {
                name: "C_é".to_owned(),
                kind: raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 1,
                    value: decimal::Decimal::integer(1),
                }],
            }],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    );
    assert!(matches!(
        non_ascii.text(),
        Err(mps::Error::Unwritable { column, .. }) if column == "C_é"
    ));

    // Control characters and leading/trailing spaces are rejected in fixed-width mode.
    for bad_name in ["R\t1", "R\n1", "R\r1", " R1", "R1 "] {
        let model = mps::Mps::new(
            "BADCTRL".to_owned(),
            mps::Sense::Minimise,
            mps::Sections::new(
                vec![
                    mps::Row {
                        name: "OBJ".to_owned(),
                        kind: mps::Kind::Free,
                    },
                    mps::Row {
                        name: bad_name.to_owned(),
                        kind: mps::Kind::Less,
                    },
                ],
                base_col(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        );
        assert!(
            matches!(
                model.text(),
                Err(mps::Error::Unwritable { column, .. }) if column == bad_name
            ),
            "expected Unwritable for {bad_name:?}"
        );
    }

    // Exact 8-byte ASCII spaced names succeed and round-trip in fixed-width mode.
    let exact8 = mps::Mps::new(
        "EXACT8".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(
            vec![
                mps::Row {
                    name: "OBJ".to_owned(),
                    kind: mps::Kind::Free,
                },
                mps::Row {
                    name: "R 123456".to_owned(),
                    kind: mps::Kind::Less,
                },
            ],
            vec![mps::Column {
                name: "C 123456".to_owned(),
                kind: raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 1,
                    value: decimal::Decimal::integer(1),
                }],
            }],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    );
    let exact8_text = exact8.text().expect("exact 8-byte spaced names succeed");
    assert_eq!(mps::Mps::parse(&exact8_text).unwrap(), exact8);

    // >8-byte and non-ASCII names succeed in free-format mode (no whitespace in names).
    let free_fmt = mps::Mps::new(
        "FREEFMT".to_owned(),
        mps::Sense::Minimise,
        mps::Sections::new(
            vec![
                mps::Row {
                    name: "OBJ".to_owned(),
                    kind: mps::Kind::Free,
                },
                mps::Row {
                    name: "ROW_LONG9".to_owned(),
                    kind: mps::Kind::Less,
                },
            ],
            vec![mps::Column {
                name: "COL_é_LONG9".to_owned(),
                kind: raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 1,
                    value: decimal::Decimal::integer(1),
                }],
            }],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
    );
    let free_text = free_fmt
        .text()
        .expect(">8-byte and non-ASCII names succeed in free format");
    assert_eq!(mps::Mps::parse(&free_text).unwrap(), free_fmt);
}
