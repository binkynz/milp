use milp_core::raw;
use milp_exact::decimal;
use milp_format::mps;

fn decimal(text: &str) -> Option<decimal::Decimal> {
    Some(text.parse().unwrap())
}

// One column X on a row LIM, with the bound lines given.
fn bounded(bounds: &str) -> mps::Mps {
    let text = format!(
        "NAME  T\nROWS\n N  COST\n L  LIM\nCOLUMNS\n    X  COST  1  LIM  1\nRHS\n    RHS  LIM  4\nBOUNDS\n{bounds}ENDATA\n"
    );

    mps::Mps::parse(&text).unwrap()
}

fn one_box(model: &mps::Mps) -> (Option<decimal::Decimal>, Option<decimal::Decimal>) {
    model.boxes().unwrap().into_iter().next().unwrap()
}

// One row R of the given type with the right-hand side and range given.
fn sided(kind: &str, rhs: &str, range: Option<&str>) -> mps::Mps {
    let ranges = range.map_or_else(String::new, |range| {
        format!("RANGES\n    RNG  R  {range}\n")
    });
    let text = format!(
        "NAME  T\nROWS\n N  COST\n {kind}  R\nCOLUMNS\n    X  COST  1  R  1\nRHS\n    RHS  R  {rhs}\n{ranges}BOUNDS\n UP BND X 1\nENDATA\n"
    );

    mps::Mps::parse(&text).unwrap()
}

fn row_sides(
    model: &mps::Mps,
) -> Result<(Option<decimal::Decimal>, Option<decimal::Decimal>), mps::Error> {
    model.sides().map(|sides| sides.into_iter().nth(1).unwrap())
}

#[test]
fn a_bound_at_the_infinity_is_free_and_one_below_it_finite() {
    assert_eq!(one_box(&bounded(" UP BND X 1e20\n")), (decimal("0"), None));
    assert_eq!(one_box(&bounded(" UP BND X 1e30\n")), (decimal("0"), None));
    assert_eq!(
        one_box(&bounded(" UP BND X 9.99e19\n")),
        (decimal("0"), decimal("9.99e19"))
    );
    assert_eq!(
        one_box(&bounded(" UP BND X 99999999999999999999.999\n")),
        (decimal("0"), decimal("99999999999999999999.999"))
    );
    assert_eq!(one_box(&bounded(" LO BND X -1e20\n")), (None, None));
    assert_eq!(
        one_box(&bounded(" LO BND X -9.99e19\n UP BND X 3\n")),
        (decimal("-9.99e19"), decimal("3"))
    );
    assert_eq!(one_box(&bounded(" UI BND X 1e20\n")), (decimal("0"), None));
    assert_eq!(
        one_box(&bounded(" LI BND X -1e20\n UI BND X 2\n")),
        (None, decimal("2"))
    );

    let wider = bounded(" UP BND X 1e20\n").with_infinity("1e30".parse().unwrap());
    assert_eq!(
        wider.infinity().to_string(),
        "1".to_owned() + &"0".repeat(30)
    );
    assert_eq!(one_box(&wider), (decimal("0"), decimal("1e20")));
    assert_eq!(
        bounded("").infinity(),
        &"1e20".parse::<decimal::Decimal>().unwrap()
    );
}

#[test]
fn a_bound_at_the_infinity_on_the_side_it_cannot_free_is_refused() {
    for (line, limit) in [
        (" UP BND X -1e20\n", mps::Limit::Upper),
        (" UI BND X -1e25\n", mps::Limit::IntegerUpper),
        (" LO BND X 1e20\n", mps::Limit::Lower),
        (" LI BND X 2e20\n", mps::Limit::IntegerLower),
        (" FX BND X 1e20\n", mps::Limit::Fixed),
        (" FX BND X -1e20\n", mps::Limit::Fixed),
    ] {
        let model = bounded(line);

        assert!(
            matches!(
                model.boxes(),
                Err(mps::Error::InfiniteBound { ref column, limit: refused })
                    if column == "X" && refused == limit
            ),
            "{line}"
        );
        assert!(
            matches!(
                mps::to_raw(&model),
                Err(mps::MpsRawError::Mps(mps::Error::InfiniteBound { .. }))
            ),
            "{line}"
        );
    }
    assert!(bounded(" UP BND X -9.99e19\n").boxes().is_ok());
}

#[test]
fn a_side_at_the_infinity_is_free_and_one_below_it_finite() {
    let cases = [
        ("L", "1e20", None, (None, None)),
        ("L", "9.99e19", None, (None, decimal("9.99e19"))),
        ("G", "-1e20", None, (None, None)),
        ("G", "-9.99e19", None, (decimal("-9.99e19"), None)),
        ("L", "4", Some("1e20"), (None, decimal("4"))),
        (
            "L",
            "4",
            Some("-9.99e19"),
            (decimal("-99899999999999999996"), decimal("4")),
        ),
        ("G", "4", Some("-1e20"), (decimal("4"), None)),
        ("E", "4", Some("1e20"), (decimal("4"), None)),
        ("E", "4", Some("-1e20"), (None, decimal("4"))),
        (
            "E",
            "4",
            Some("9.99e19"),
            (decimal("4"), decimal("99900000000000000004")),
        ),
    ];

    for (kind, rhs, range, expected) in cases {
        assert_eq!(
            row_sides(&sided(kind, rhs, range)).unwrap(),
            expected,
            "{kind} {rhs} {range:?}"
        );
    }
}

#[test]
fn a_side_at_the_infinity_where_it_cannot_be_free_is_refused() {
    for (kind, rhs, range) in [
        ("E", "1e20", None),
        ("E", "-1e20", None),
        ("E", "1e20", Some("1")),
        ("L", "-1e20", None),
        ("G", "1e20", None),
        ("L", "1e30", Some("5")),
        ("E", "1e20", Some("-5")),
        ("L", "1e20", Some("5")),
        ("G", "-1e20", Some("5")),
    ] {
        let model = sided(kind, rhs, range);

        assert!(
            matches!(row_sides(&model), Err(mps::Error::InfiniteSide { ref row }) if row == "R"),
            "{kind} {rhs} {range:?}"
        );
        assert!(
            matches!(
                mps::to_raw(&model),
                Err(mps::MpsRawError::Mps(mps::Error::InfiniteSide { .. }))
            ),
            "{kind} {rhs} {range:?}"
        );
    }
}

#[test]
fn a_row_the_infinity_leaves_infinite_on_both_or_ranged_sides_is_refused_by_to_raw() {
    for (kind, rhs, range) in [
        ("L", "1e20", None),
        ("G", "-1e30", None),
        ("L", "4", Some("1e20")),
        ("G", "4", Some("-1e20")),
        ("E", "4", Some("1e20")),
        ("E", "4", Some("-1e25")),
    ] {
        let model = sided(kind, rhs, range);

        assert!(row_sides(&model).is_ok(), "{kind} {rhs} {range:?}");
        assert!(
            matches!(mps::to_raw(&model), Err(mps::MpsRawError::InfiniteRow { ref row }) if row == "R"),
            "{kind} {rhs} {range:?}"
        );
    }
    assert!(mps::to_raw(&sided("L", "4", Some("3"))).is_ok());
}

#[test]
fn an_infinite_bound_a_later_line_sets_again_is_judged_on_the_last() {
    for (lines, expected) in [
        (
            " LO BND X 1e30\n LO BND X 0\n UP BND X 5\n",
            (decimal("0"), decimal("5")),
        ),
        (
            " FX BND X 1e30\n FX BND X 2\n",
            (decimal("2"), decimal("2")),
        ),
        (
            " UP BND X -1e30\n LO BND X -5\n UP BND X 3\n",
            (decimal("-5"), decimal("3")),
        ),
        (" UP BND X -1e20\n FR BND X\n", (None, None)),
        (
            " LI BND X 1e20\n MI BND X\n UI BND X 2\n",
            (None, decimal("2")),
        ),
        (" FX BND X 1e20\n BV BND X\n", (decimal("0"), decimal("1"))),
    ] {
        assert_eq!(one_box(&bounded(lines)), expected, "{lines}");
    }
    assert!(mps::to_raw(&bounded(" LO BND X 1e30\n LO BND X 0\n UP BND X 5\n")).is_ok());
    for (lines, limit) in [
        (" FX BND X 1e20\n LO BND X 1\n", mps::Limit::Fixed),
        (" LO BND X 1\n UP BND X -1e20\n", mps::Limit::Upper),
        (" LO BND X 1e20\n UP BND X 2\n", mps::Limit::Lower),
    ] {
        assert!(
            matches!(
                bounded(lines).boxes(),
                Err(mps::Error::InfiniteBound { ref column, limit: refused })
                    if column == "X" && refused == limit
            ),
            "{lines}"
        );
    }
}

#[test]
fn li_and_ui_bound_like_lo_and_up_and_make_the_column_integer() {
    let model = bounded(" LI BND X -3\n UI BND X 7\n");

    assert_eq!(one_box(&model), (decimal("-3"), decimal("7")));
    assert_eq!(model.kinds(), vec![raw::RawVarKind::Integer]);
    assert_eq!(
        model.columns().first().unwrap().kind,
        raw::RawVarKind::Continuous
    );
    assert_eq!(
        mps::to_raw(&model)
            .unwrap()
            .columns
            .first()
            .map(|column| column.kind),
        Some(raw::RawVarKind::Integer)
    );

    let negative = bounded(" UI BND X -5\n");
    assert_eq!(one_box(&negative), (None, decimal("-5")));
    assert_eq!(negative.kinds(), vec![raw::RawVarKind::Integer]);
    assert_eq!(
        bounded(" LI BND X 2\n").kinds(),
        vec![raw::RawVarKind::Integer]
    );

    let written = model.text().unwrap();
    assert!(
        written.contains(" LI BND") && written.contains(" UI BND"),
        "{written}"
    );
    assert_eq!(mps::Mps::parse(&written).unwrap(), model);
}

#[test]
fn a_binary_bound_outside_the_markers_makes_its_column_integer() {
    let text = "NAME  T\nROWS\n N  COST\nCOLUMNS\n    MARKER  'MARKER'  'INTORG'\n    I  COST  1\n    MARKER  'MARKER'  'INTEND'\n    B  COST  1\n    C  COST  1\nRHS\nBOUNDS\n BV BND B\n UP BND C -5\nENDATA\n";
    let model = mps::Mps::parse(text).unwrap();

    assert_eq!(
        model.boxes().unwrap(),
        vec![
            (decimal("0"), None),
            (decimal("0"), decimal("1")),
            (None, decimal("-5")),
        ]
    );
    assert_eq!(
        model.kinds(),
        vec![
            raw::RawVarKind::Integer,
            raw::RawVarKind::Integer,
            raw::RawVarKind::Continuous,
        ]
    );
    assert_eq!(
        model.columns().get(1).map(|column| column.kind),
        Some(raw::RawVarKind::Continuous)
    );
}

#[test]
fn a_binary_bound_with_or_without_a_value_reads_integer_on_zero_and_one() {
    for line in [" BV BND X\n", " BV BND X 1\n", " BV BND X 0\n", " BV X\n"] {
        let model = bounded(line);

        assert_eq!(one_box(&model), (decimal("0"), decimal("1")), "{line}");
        assert_eq!(model.kinds(), vec![raw::RawVarKind::Integer], "{line}");
        let column = mps::to_raw(&model)
            .unwrap()
            .columns
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(
            (
                column.bounds.lower().cloned(),
                column.bounds.upper().cloned(),
                column.kind
            ),
            (decimal("0"), decimal("1"), raw::RawVarKind::Integer),
            "{line}"
        );
        assert_eq!(
            mps::Mps::parse(&model.text().unwrap()).unwrap(),
            model,
            "{line}"
        );
    }
}

#[test]
fn a_bound_after_a_binary_one_changes_only_the_box() {
    let cases = [
        (" BV BND X\n UP BND X 3\n", (decimal("0"), decimal("3"))),
        (" BV BND X\n LO BND X -2\n", (decimal("-2"), decimal("1"))),
        (" BV BND X\n FX BND X 0\n", (decimal("0"), decimal("0"))),
        (" BV BND X\n FR BND X\n", (None, None)),
        (" UP BND X 7\n BV BND X\n", (decimal("0"), decimal("1"))),
    ];

    for (lines, expected) in cases {
        let model = bounded(lines);
        assert_eq!(one_box(&model), expected, "{lines}");
        assert_eq!(model.kinds(), vec![raw::RawVarKind::Integer], "{lines}");
    }
}

#[test]
fn every_bound_form_reads_its_box_and_kind() {
    let continuous = raw::RawVarKind::Continuous;
    let integer = raw::RawVarKind::Integer;
    let cases = [
        (" UP BND X 4\n", (decimal("0"), decimal("4")), continuous),
        (" UP BND X -4\n", (None, decimal("-4")), continuous),
        (" LO BND X -3\n", (decimal("-3"), None), continuous),
        (" FX BND X 2\n", (decimal("2"), decimal("2")), continuous),
        (" FR BND X\n", (None, None), continuous),
        (" MI BND X\n", (None, None), continuous),
        (" PL BND X\n", (decimal("0"), None), continuous),
        (" BV BND X\n", (decimal("0"), decimal("1")), integer),
        (" LI BND X -3\n", (decimal("-3"), None), integer),
        (" UI BND X 4\n", (decimal("0"), decimal("4")), integer),
        (" UI BND X -4\n", (None, decimal("-4")), integer),
        (" UP X 4\n", (decimal("0"), decimal("4")), continuous),
        (" FR X\n", (None, None), continuous),
    ];

    for (line, expected, kind) in cases {
        let model = bounded(line);
        assert_eq!(one_box(&model), expected, "{line}");
        assert_eq!(model.kinds(), vec![kind], "{line}");
        assert_eq!(
            mps::Mps::parse(&model.text().unwrap()).unwrap(),
            model,
            "{line}"
        );
    }
}

#[test]
fn free_minus_and_plus_bounds_ignore_a_value_field() {
    for (kind, expected) in [
        ("FR", (None, None)),
        ("MI", (None, None)),
        ("PL", (decimal("0"), None)),
    ] {
        for value in ["0", ".000000", "-7.5"] {
            let line = format!(" {kind} BND X {value}\n");
            let model = bounded(&line);
            let bare = bounded(&format!(" {kind} BND X\n"));

            assert_eq!(one_box(&model), expected, "{line}");
            assert_eq!(model, bare, "{line}");
            assert_eq!(model.bounds().first().unwrap().value, None, "{line}");
            assert_eq!(model.text().unwrap(), bare.text().unwrap(), "{line}");
        }
    }

    let refused =
        "NAME  T\nROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n FR BND X one\nENDATA\n";
    assert!(mps::Mps::parse(refused).is_err());
}

#[test]
fn the_objective_constant_is_the_negated_right_hand_side_of_the_first_free_row() {
    for sense in ["", "OBJSENSE\n    MAX\n"] {
        let text = format!(
            "NAME  T\n{sense}ROWS\n N  COST\n N  OTHER\n L  LIM\nCOLUMNS\n    X  COST  1  LIM  1\nRHS\n    RHS  COST  2.5  OTHER  9\n    RHS  LIM  4  COST  -7.25\nBOUNDS\n UP BND X 3\nENDATA\n"
        );
        let model = mps::Mps::parse(&text).unwrap();

        assert_eq!(model.constant(), "7.25".parse().unwrap(), "{sense}");
        let read = mps::Mps::parse(&model.text().unwrap()).unwrap();
        assert_eq!(read.constant(), model.constant(), "{sense}");
        assert_eq!(read, model);
        let raw = mps::to_raw(&model).unwrap();
        assert_eq!(
            raw.objectives.first().map(|obj| &obj.constant),
            Some(&model.constant()),
            "{sense}"
        );
    }

    assert_eq!(bounded("").constant(), decimal::Decimal::integer(0));
    let none = mps::Mps::parse("NAME  T\nROWS\n L  LIM\nCOLUMNS\n    X  LIM  1\nENDATA\n").unwrap();
    assert_eq!(none.constant(), decimal::Decimal::integer(0));
}

#[test]
fn every_refused_section_is_a_typed_error_naming_it() {
    let head = "NAME  T\nROWS\n N  COST\nCOLUMNS\n    X  COST  1\nRHS\n";
    let cases = [
        ("SOS\n S1 SOS s1 1\n    s1:X  1\n", "SOS", 7),
        ("QUADOBJ\n    X  X  1\n", "QUADOBJ", 7),
        ("QSECTION  COST\n    X  X  1\n", "QSECTION", 7),
        ("QMATRIX\n    X  X  1\n", "QMATRIX", 7),
        ("QCMATRIX  COST\n    X  X  1\n", "QCMATRIX", 7),
        ("INDICATORS\n IF COST X 1\n", "INDICATORS", 7),
        ("BOUNDS\n SC BND X 4\n", "BOUNDS SC", 8),
        ("BOUNDS\n SI BND X 4\n", "BOUNDS SI", 8),
    ];

    for (tail, expected, at) in cases {
        let text = format!("{head}{tail}ENDATA\n");

        assert!(
            matches!(
                mps::Mps::parse(&text),
                Err(mps::Error::Unsupported { line, ref section }) if line == at && section == expected
            ),
            "{text}"
        );
    }
    assert!(matches!(
        mps::Mps::parse(&format!("{head}UNKNOWN\nENDATA\n")),
        Err(mps::Error::Malformed {
            reason: "unknown section",
            ..
        })
    ));
    assert!(matches!(
        mps::Mps::parse(&format!("{head}BOUNDS\n XX BND X 4\nENDATA\n")),
        Err(mps::Error::Malformed {
            reason: "unknown bound type",
            ..
        })
    ));
}

#[test]
fn an_infinity_token_is_a_typed_error_naming_it() {
    for token in ["Inf", "-Infinity", "1e30x"] {
        let text = format!(
            "NAME  T\nROWS\n N  COST\nCOLUMNS\n    X  COST  1\nBOUNDS\n UP BND X {token}\nENDATA\n"
        );

        assert!(
            matches!(
                mps::Mps::parse(&text),
                Err(mps::Error::Decimal(milp_exact::decimal::Error::Invalid { ref text })) if text == token
            ),
            "{token}"
        );
    }
}
