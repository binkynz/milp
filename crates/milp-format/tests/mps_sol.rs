//! Behavior of the MPS and `.sol` codecs.

#![cfg(feature = "mps")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic is how a test reports a failure"
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::num::NonZeroUsize;

use flate2::Compression;
use flate2::write::GzEncoder;
use milp_core::coord::{OrigCol, OrigRow};
use milp_core::domain::{Endpoint, Interval, ObjSense, VarKind};
use milp_core::raw::{RawColumn, RawConstraint, RawLevel, RawObjective, RawProblem, RawRow};
use milp_core::rng::DeterministicRng;
use milp_exact::Rational;
use milp_format::mps::{self, Layout, ReadOptions, read_str};
use milp_format::sol::{self, Solution};
use milp_format::{Error, Format, ParseReason, SymbolKind};

const FREE: ReadOptions = ReadOptions {
    layout: Layout::Free,
    max_bytes: None,
};
const FIXED: ReadOptions = ReadOptions {
    layout: Layout::Fixed,
    max_bytes: None,
};
const AUTO: ReadOptions = ReadOptions {
    layout: Layout::Auto,
    max_bytes: None,
};

const SMALL: &str = "\
* leading comment
NAME small model
ROWS
 N cost
 L cap

 G need
COLUMNS
    x cost 1.5 cap 1
    x need 2
* comment between records
    y cost -.25e1 cap 3
RHS
    RHS cap 10 need 1
    RHS cost -4
BOUNDS
 UP BND x 4
ENDATA
";

fn q(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn int(value: i64) -> Rational {
    Rational::from(value)
}

fn fin(value: i64) -> Endpoint<Rational> {
    Endpoint::Finite(int(value))
}

fn auto(text: &str) -> Result<RawProblem, Error> {
    read_str(text, AUTO)
}

fn limited(max_bytes: usize) -> ReadOptions {
    ReadOptions {
        max_bytes: Some(NonZeroUsize::new(max_bytes).unwrap()),
        ..AUTO
    }
}

fn sol_limited(max_bytes: usize) -> sol::ReadOptions {
    sol::ReadOptions {
        max_bytes: Some(NonZeroUsize::new(max_bytes).unwrap()),
    }
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

/// One column `x` on a row `r`, followed by the given sections.
fn with_sections(kind: &str, sections: &str) -> String {
    format!("NAME t\nROWS\n N c\n {kind} r\nCOLUMNS\n    x c 1 r 1\n{sections}ENDATA\n")
}

fn side(kind: &str, sections: &str) -> RawConstraint {
    let problem = auto(&with_sections(kind, sections)).unwrap();
    problem
        .rows
        .get(OrigRow::new(0))
        .unwrap()
        .constraint
        .clone()
}

fn bounded(bounds: &str) -> Result<RawColumn, Error> {
    let problem = auto(&with_sections("L", &format!("BOUNDS\n{bounds}")))?;
    Ok(problem.cols.get(OrigCol::new(0)).unwrap().clone())
}

fn assert_bounds(text: &str, kind: VarKind, lower: Endpoint<Rational>, upper: Endpoint<Rational>) {
    let column = bounded(text).unwrap();
    assert_eq!(column.kind, kind, "{text}");
    assert_eq!(
        column.bounds,
        Interval::new(lower, upper).unwrap(),
        "{text}"
    );
}

/// Lays out records in the classic column ranges.
fn card(kind: &str, name: &str, pairs: &[(&str, &str)]) -> String {
    let mut line = format!(" {kind:<2} {name:<8}");
    for (index, (row, value)) in pairs.iter().enumerate() {
        let gap = if index == 0 { "  " } else { "   " };
        write!(line, "{gap}{row:<8}  {value:>12}").unwrap();
    }
    line.trim_end().to_owned() + "\n"
}

#[test]
fn free_layout_reads_every_part_exactly() {
    let problem = read_str(SMALL, FREE).unwrap();
    assert_eq!(problem.name, "small model");
    let (x, y) = (OrigCol::new(0), OrigCol::new(1));
    let objective = problem.objectives.first().unwrap();
    assert_eq!(objective.name, "cost");
    assert_eq!(objective.sense, ObjSense::Minimize);
    assert_eq!(objective.offset, int(4));
    assert_eq!(objective.terms, [(x, q(3, 2)), (y, q(-5, 2))]);
    let rows: Vec<_> = problem.rows.iter().map(|(_, row)| row.clone()).collect();
    assert_eq!(
        rows,
        [
            RawRow {
                name: "cap".to_owned(),
                constraint: RawConstraint::Le(int(10)),
                terms: vec![(x, int(1)), (y, int(3))],
            },
            RawRow {
                name: "need".to_owned(),
                constraint: RawConstraint::Ge(int(1)),
                terms: vec![(x, int(2))],
            },
        ]
    );
    assert_eq!(auto(SMALL).unwrap(), problem);
    assert_eq!(auto(&SMALL.replace('\n', "\r\n")).unwrap(), problem);
}

#[test]
fn numbers_are_not_rounded() {
    let sections = "RHS\n    s r 0.1000000000000000000000000000000000001\n";
    let expected = q(1, 10) + q(1, 10_i128.pow(37));
    assert_eq!(side("L", sections), RawConstraint::Le(expected));
}

fn fixed_text(column: &str) -> String {
    [
        "NAME          fixed\nROWS\n".to_owned(),
        card("N", "COST", &[]),
        card("L", "ROW ONE", &[]),
        "COLUMNS\n".to_owned(),
        card("", "M1", &[("'MARKER'", ""), ("'INTORG'", "")]),
        card("", column, &[("COST", "1"), ("ROW ONE", "2.5")]),
        card("", "M2", &[("'MARKER'", ""), ("'INTEND'", "")]),
        "RHS\n".to_owned(),
        card("", "", &[("ROW ONE", "7")]),
        "BOUNDS\n".to_owned(),
        card("UP", "", &[(column, "3")]),
        "ENDATA\n".to_owned(),
    ]
    .concat()
}

#[test]
fn fixed_layout_allows_blanks_in_names_and_auto_detects_it() {
    let text = fixed_text("COL A");
    let problem = read_str(&text, FIXED).unwrap();
    let column = problem.cols.get(OrigCol::new(0)).unwrap();
    assert_eq!(column.name, "COL A");
    assert_eq!(column.kind, VarKind::Integer);
    assert_eq!(column.bounds, Interval::new(fin(0), fin(3)).unwrap());
    let row = problem.rows.get(OrigRow::new(0)).unwrap();
    assert_eq!(row.name, "ROW ONE");
    assert_eq!(row.constraint, RawConstraint::Le(int(7)));
    assert_eq!(row.terms, [(OrigCol::new(0), q(5, 2))]);
    assert_eq!(auto(&text).unwrap(), problem);
    assert!(read_str(&text, FREE).is_err());
}

#[test]
fn auto_keeps_fixed_vector_names_that_look_like_a_pair() {
    // Free format would read the vector name `R 1` as the value 1 of row `R`.
    let text = [
        "ROWS\n".to_owned(),
        card("N", "COST", &[]),
        card("L", "R", &[]),
        card("L", "ROW", &[]),
        "COLUMNS\n".to_owned(),
        card("", "X", &[("R", "1"), ("ROW", "1")]),
        "RHS\n".to_owned(),
        card("", "R 1", &[("ROW", "7")]),
        "RANGES\n".to_owned(),
        card("", "R 1", &[("ROW", "2")]),
        "ENDATA\n".to_owned(),
    ]
    .concat();
    let problem = auto(&text).unwrap();
    let constraints: Vec<_> = problem
        .rows
        .iter()
        .map(|(_, row)| &row.constraint)
        .collect();
    let range = RawConstraint::Range {
        lower: int(5),
        upper: int(7),
    };
    assert_eq!(constraints, [&RawConstraint::Le(int(0)), &range]);
    assert_eq!(read_str(&text, FIXED).unwrap(), problem);
    assert_ne!(read_str(&text, FREE).unwrap(), problem);
}

#[test]
fn fixed_marker_rejects_a_record_type() {
    for pairs in [
        [("'MARKER'", ""), ("'INTORG'", "")].as_slice(),
        &[("'MARKER'", "'INTORG'")],
    ] {
        let plain = card("", "M1", pairs);
        let original = card("", "M1", &[("'MARKER'", ""), ("'INTORG'", "")]);
        let text = fixed_text("COL A").replace(&original, &plain);
        assert!(read_str(&text, FIXED).is_ok(), "{text}");
        let typed = text.replace(&plain, &card("UP", "M1", pairs));
        assert!(
            matches!(read_str(&typed, FIXED), Err(Error::Parse { line: 6, .. })),
            "{typed}"
        );
    }
}

#[test]
fn fixed_layout_is_strict_about_columns() {
    // Records of free width are not aligned.
    assert!(matches!(
        read_str(SMALL, FIXED),
        Err(Error::Parse { line: 4, .. })
    ));
    let tabbed = "NAME\nROWS\n N\tCOST\nCOLUMNS\nENDATA\n";
    assert!(matches!(
        read_str(tabbed, FIXED),
        Err(Error::Parse { line: 3, .. })
    ));
    let trailing = fixed_text("COL A").replace("         2.5\n", "         2.5  extra\n");
    assert!(matches!(
        read_str(&trailing, FIXED),
        Err(Error::Parse { line: 7, .. })
    ));
}

#[test]
fn auto_reports_the_error_of_the_layout_that_got_further() {
    let text = fixed_text("COL A").replace("           7\n", "           z\n");
    assert!(matches!(
        auto(&text),
        Err(Error::InvalidNumber { line: 10, .. })
    ));
}

#[test]
fn objective_sense_spellings() {
    for (header, sense) in [
        ("OBJSENSE\n    MAX\n", ObjSense::Maximize),
        ("OBJSENSE\nMAX\n", ObjSense::Maximize),
        ("OBJSENSE MAXIMIZE\n", ObjSense::Maximize),
        ("OBJSENSE\n    MINIMIZE\n", ObjSense::Minimize),
        ("OBJSENSE\n    min\n", ObjSense::Minimize),
        ("OBJSENSE\n", ObjSense::Minimize),
        ("", ObjSense::Minimize),
    ] {
        let problem = auto(&format!("{header}{}", with_sections("L", ""))).unwrap();
        assert_eq!(problem.objectives.first().unwrap().sense, sense, "{header}");
    }
    for header in ["OBJSENSE\n    UP\n", "OBJSENSE MAX\n    MIN\n"] {
        let result = auto(&format!("{header}{}", with_sections("L", "")));
        assert!(
            matches!(result, Err(Error::Parse { line: 2, .. })),
            "{header}"
        );
    }
}

#[test]
fn objective_name_selects_among_free_rows() {
    let body = "ROWS\n N a\n L r\n N b\nCOLUMNS\n    x a 1 b 2\n    x r 3\nENDATA\n";
    let first = auto(body).unwrap();
    assert_eq!(first.objectives.first().unwrap().name, "a");
    let names = |problem: &RawProblem| -> Vec<String> {
        problem
            .rows
            .iter()
            .map(|(_, row)| row.name.clone())
            .collect()
    };
    assert_eq!(names(&first), ["r", "b"]);

    let second = auto(&format!("OBJNAME\n    b\n{body}")).unwrap();
    assert_eq!(second.objectives.len(), 1);
    assert_eq!(second.objectives.first().unwrap().name, "b");
    assert_eq!(names(&second), ["a", "r"]);
    let free = second.rows.get(OrigRow::new(0)).unwrap();
    assert_eq!(free.constraint, RawConstraint::Free);
    assert_eq!(free.terms, [(OrigCol::new(0), int(1))]);

    for name in ["missing", "r"] {
        assert!(matches!(
            auto(&format!("OBJNAME {name}\n{body}")),
            Err(Error::UnknownName {
                kind: SymbolKind::Objective,
                line: 1,
                ..
            })
        ));
    }
}

#[test]
fn a_model_without_free_rows_has_no_objective() {
    let problem = auto("ROWS\n L r\nCOLUMNS\n    x r 1\nENDATA\n").unwrap();
    assert!(problem.objectives.is_empty());
}

#[test]
fn markers_toggle_integrality() {
    let text = "ROWS\n N c\nCOLUMNS\n    a c 1\n    M 'MARKER' 'INTORG'\n    b c 1\n    \
                M 'MARKER' 'INTEND'\n    d c 1\nENDATA\n";
    let problem = auto(text).unwrap();
    let kinds: Vec<_> = problem.cols.iter().map(|(_, col)| col.kind).collect();
    assert_eq!(
        kinds,
        [VarKind::Continuous, VarKind::Integer, VarKind::Continuous]
    );
    let integer = problem.cols.get(OrigCol::new(1)).unwrap();
    assert_eq!(
        integer.bounds,
        Interval::new(fin(0), Endpoint::Unbounded).unwrap()
    );
    for (from, to) in [
        ("INTEND", "INTORG"),
        ("INTORG", "INTEND"),
        ("INTORG", "OTHER"),
        ("    M 'MARKER' 'INTEND'\n", ""),
    ] {
        let broken = text.replace(from, to);
        assert!(
            matches!(auto(&broken), Err(Error::Parse { .. })),
            "{broken}"
        );
    }
}

#[test]
fn ranges_follow_the_sign_rules() {
    let range = |lower, upper| RawConstraint::Range {
        lower: int(lower),
        upper: int(upper),
    };
    for (kind, value, expected) in [
        ("L", "3", range(7, 10)),
        ("L", "-3", range(7, 10)),
        ("G", "3", range(10, 13)),
        ("G", "-3", range(10, 13)),
        ("E", "3", range(10, 13)),
        ("E", "-3", range(7, 10)),
        ("E", "0", RawConstraint::Eq(int(10))),
        ("L", "0", range(10, 10)),
    ] {
        let after = format!("RHS\n    s r 10\nRANGES\n    s r {value}\n");
        assert_eq!(side(kind, &after), expected, "{kind} {value}");
        // Section order does not matter.
        let before = format!("RANGES\n    s r {value}\nRHS\n    s r 10\n");
        assert_eq!(side(kind, &before), expected, "{kind} {value}");
    }
    assert_eq!(side("L", "RANGES\n    r 4\n"), range(-4, 0));
}

#[test]
fn bound_types() {
    use VarKind::{Binary, Continuous, Integer};
    let open = || Endpoint::Unbounded;
    assert_bounds("", Continuous, fin(0), open());
    assert_bounds(" LO B x -2\n", Continuous, fin(-2), open());
    assert_bounds(" UP B x 5\n", Continuous, fin(0), fin(5));
    assert_bounds(" UP x 5\n", Continuous, fin(0), fin(5));
    assert_bounds(" UP B x 0\n", Continuous, fin(0), fin(0));
    assert_bounds(" UP B x -5\n", Continuous, open(), fin(-5));
    assert_bounds(" UP B x -5\n LO B x -9\n", Continuous, fin(-9), fin(-5));
    assert_bounds(" FX B x 5\n", Continuous, fin(5), fin(5));
    assert_bounds(" FR B x\n", Continuous, open(), open());
    assert_bounds(" FR x\n", Continuous, open(), open());
    assert_bounds(" MI B x\n", Continuous, open(), open());
    assert_bounds(" MI B x 0\n UP B x 3\n", Continuous, open(), fin(3));
    assert_bounds(" PL B x\n", Continuous, fin(0), open());
    assert_bounds(" FR B x 0\n", Continuous, open(), open());
    assert_bounds(" PL B x 0\n", Continuous, fin(0), open());
    assert_bounds(" BV B x\n", Binary, fin(0), fin(1));
    assert_bounds(" BV x 1\n", Binary, fin(0), fin(1));
    assert_bounds(" BV B x\n FX B x 0\n", Binary, fin(0), fin(0));
    assert_bounds(" LI B x -3\n", Integer, fin(-3), open());
    assert_bounds(" UI B x 7\n", Integer, fin(0), fin(7));
}

#[test]
fn rejected_bounds() {
    for (text, feature) in [
        (" SC B x 5\n", "semi-continuous bound"),
        (" SI B x 5\n", "semi-integer bound"),
    ] {
        assert!(matches!(
            bounded(text),
            Err(Error::Unsupported { format: Format::Mps, feature: found, line: Some(8) })
                if found == feature
        ));
    }
    for text in [
        " LO B x 1\n LO B x 1\n",
        " FX B x 1\n UP B x 2\n",
        " FR B x\n MI B x\n",
        " UP B x 1\n BV B x\n",
        " BV B x\n BV B x\n",
    ] {
        assert!(
            matches!(
                bounded(text),
                Err(Error::DuplicateName {
                    kind: SymbolKind::Bound,
                    line: 9,
                    ..
                })
            ),
            "{text}"
        );
    }
    assert!(matches!(
        bounded(" LO B x 3\n UP B x 2\n"),
        Err(Error::Parse { line: 9, .. })
    ));
    for text in [" UP B x\n", " UP\n", " XX B x 1\n", " UP B x 1 2 3\n"] {
        assert!(bounded(text).is_err(), "{text}");
    }
    assert!(matches!(
        bounded(" BV B x\n UP B x 2\n"),
        Err(Error::Scale(_))
    ));
}

#[test]
fn only_the_first_named_vector_applies() {
    let sections = "RHS\n    one r 1\n    two r 2\nBOUNDS\n UP one x 3\n UP two x 4\n";
    let problem = auto(&with_sections("L", sections)).unwrap();
    let row = problem.rows.get(OrigRow::new(0)).unwrap();
    assert_eq!(row.constraint, RawConstraint::Le(int(1)));
    let column = problem.cols.get(OrigCol::new(0)).unwrap();
    assert_eq!(column.bounds.upper(), &fin(3));
}

#[test]
fn unnamed_and_named_vectors_do_not_merge() {
    // Each case lists the set names of successive records; only the first set applies.
    for (sets, applied) in [
        (["", "one", ""], [true, false, true]),
        (["one", "", "one"], [true, false, true]),
        (["one", "two", ""], [true, false, false]),
    ] {
        let mut text = "ROWS\n N c\n L r0\n L r1\n L r2\nCOLUMNS\n".to_owned();
        for index in 0..3 {
            writeln!(text, "    x{index} r{index} 1").unwrap();
        }
        for (section, lead, name) in [
            ("RHS", "   ", "r"),
            ("RANGES", "   ", "r"),
            ("BOUNDS", " UP", "x"),
        ] {
            writeln!(text, "{section}").unwrap();
            for (index, set) in sets.iter().enumerate() {
                writeln!(text, "{lead} {set} {name}{index} 5").unwrap();
            }
        }
        text.push_str("ENDATA\n");
        let problem = auto(&text).unwrap();
        for ((_, row), applies) in problem.rows.iter().zip(applied) {
            let expected = if applies {
                RawConstraint::Range {
                    lower: int(0),
                    upper: int(5),
                }
            } else {
                RawConstraint::Le(int(0))
            };
            assert_eq!(row.constraint, expected, "{text}");
        }
        for ((_, column), applies) in problem.cols.iter().zip(applied) {
            let expected = if applies { fin(5) } else { Endpoint::Unbounded };
            assert_eq!(column.bounds.upper(), &expected, "{text}");
        }
    }
}

#[test]
fn duplicate_and_unknown_names() {
    let duplicate = |text: &str, expected: SymbolKind| {
        assert!(
            matches!(auto(text), Err(Error::DuplicateName { kind, .. }) if kind == expected),
            "{text}"
        );
    };
    let unknown = |text: &str, expected: SymbolKind| {
        assert!(
            matches!(auto(text), Err(Error::UnknownName { kind, .. }) if kind == expected),
            "{text}"
        );
    };
    duplicate("ROWS\n N c\n L c\nCOLUMNS\nENDATA\n", SymbolKind::Row);
    duplicate(
        "ROWS\n N c\nCOLUMNS\n    x c 1\n    y c 1\n    x c 1\nENDATA\n",
        SymbolKind::Column,
    );
    duplicate(
        &with_sections("L", "RHS\n    s r 1\n    s r 1\n"),
        SymbolKind::Rhs,
    );
    duplicate(
        &with_sections("L", "RANGES\n    s r 1 r 1\n"),
        SymbolKind::Range,
    );
    unknown("ROWS\n N c\nCOLUMNS\n    x d 1\nENDATA\n", SymbolKind::Row);
    unknown(&with_sections("L", "RHS\n    s z 1\n"), SymbolKind::Row);
    unknown(&with_sections("L", "RANGES\n    s z 1\n"), SymbolKind::Row);
    unknown(
        &with_sections("L", "BOUNDS\n UP B z 1\n"),
        SymbolKind::Column,
    );
}

#[test]
fn repeated_coefficients_add_up() {
    let text = "ROWS\n N c\n L r\nCOLUMNS\n    x r 1 r 2\n    x c 0\nENDATA\n";
    let problem = auto(text).unwrap();
    let x = OrigCol::new(0);
    let row = problem.rows.get(OrigRow::new(0)).unwrap();
    assert_eq!(row.terms, [(x, int(1)), (x, int(2))]);
    assert!(problem.objectives.first().unwrap().terms.is_empty());
    let merged = auto(&mps::Writer::write_string(&problem).unwrap()).unwrap();
    assert_eq!(
        merged.rows.get(OrigRow::new(0)).unwrap().terms,
        [(x, int(3))]
    );
}

#[test]
fn malformed_documents() {
    for text in [
        "ROWS\n X c\nCOLUMNS\nENDATA\n",
        "ROWS\n N\nCOLUMNS\nENDATA\n",
        "ROWS\n N c\nCOLUMNS\n    x c\nENDATA\n",
        "ROWS\n N c\nCOLUMNS\n    x c 1 c 1 c 1\nENDATA\n",
        "COLUMNS\nENDATA\n",
        "ROWS\n N c\nENDATA\n",
        "ROWS\n N c\nROWS\nCOLUMNS\nENDATA\n",
        "ROWS extra\n N c\nCOLUMNS\nENDATA\n",
        "WHAT\nENDATA\n",
        "    stray record\nENDATA\n",
        "NAME t\n    stray record\nENDATA\n",
    ] {
        assert!(matches!(auto(text), Err(Error::Parse { .. })), "{text}");
    }
    for text in ["", "NAME t\n", "ROWS\n N c\nCOLUMNS\n    x c 1\n"] {
        assert!(
            matches!(
                auto(text),
                Err(Error::UnexpectedEof {
                    format: Format::Mps,
                    expected: "ENDATA"
                })
            ),
            "{text}"
        );
    }
    assert!(matches!(
        auto("ROWS\n N c\nCOLUMNS\nSOS\nENDATA\n"),
        Err(Error::Unsupported { line: Some(4), .. })
    ));
    assert!(matches!(
        mps::read_raw(&b"NAME t\nROWS\n N \xff\n"[..], AUTO),
        Err(Error::Parse { line: 3, .. })
    ));
}

#[test]
fn invalid_numbers() {
    for value in [
        "abc", "1.2.3", "1e", "--1", "nan", "inf", "0x10", "1/2", "1e99999", "1_0",
    ] {
        let text = format!("ROWS\n N c\nCOLUMNS\n    x c {value}\nENDATA\n");
        assert!(
            matches!(
                auto(&text),
                Err(Error::InvalidNumber {
                    format: Format::Mps,
                    line: 4,
                    ..
                })
            ),
            "{value}"
        );
    }
}

#[test]
fn raw_input_is_capped() {
    assert!(read_str(SMALL, limited(SMALL.len())).is_ok());
    let limit = SMALL.len() - 1;
    assert!(matches!(
        read_str(SMALL, limited(limit)),
        Err(Error::InputTooLarge { format: Format::Mps, limit: found }) if found == limit
    ));
    assert!(read_str(SMALL, limited(usize::MAX)).is_ok());
}

#[test]
fn gzip_input_is_capped_after_decompression() {
    let expected = auto(SMALL).unwrap();
    let packed = gzip(SMALL.as_bytes());
    assert_eq!(mps::read_gzip(&packed[..], AUTO).unwrap(), expected);
    assert_eq!(
        mps::read_gzip(&packed[..], limited(SMALL.len())).unwrap(),
        expected
    );

    let (head, tail) = SMALL.as_bytes().split_at(40);
    let members = [gzip(head), gzip(tail)].concat();
    assert_eq!(mps::read_gzip(&members[..], AUTO).unwrap(), expected);

    let bomb = gzip(&vec![b'\n'; 4 << 20]);
    let limit = 1 << 16;
    assert!(bomb.len() < limit);
    assert!(matches!(
        mps::read_gzip(&bomb[..], limited(limit)),
        Err(Error::InputTooLarge {
            format: Format::Mps,
            ..
        })
    ));
    let truncated = packed.get(..packed.len() / 2).unwrap();
    for broken in [truncated, SMALL.as_bytes()] {
        assert!(matches!(
            mps::read_gzip(broken, AUTO),
            Err(Error::Io { .. })
        ));
    }
}

/// File in the test directory, removed even when the test panics.
#[cfg(feature = "fs")]
struct TempFile(std::path::PathBuf);

#[cfg(feature = "fs")]
impl TempFile {
    fn new(name: &str) -> TempFile {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
        TempFile(dir.join(format!("{}-{name}", std::process::id())))
    }
}

#[cfg(feature = "fs")]
impl std::ops::Deref for TempFile {
    type Target = std::path::Path;

    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(feature = "fs")]
impl Drop for TempFile {
    fn drop(&mut self) {
        // The test may have removed the file already, and a panic here could abort the run.
        if let Err(error) = std::fs::remove_file(&self.0)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("{}: {error}", self.0.display());
        }
    }
}

#[cfg(feature = "fs")]
#[test]
fn paths_detect_compression() {
    let path = TempFile::new;
    let problem = auto(SMALL).unwrap();

    let magic = path("magic.txt");
    std::fs::write(&*magic, gzip(SMALL.as_bytes())).unwrap();
    assert_eq!(mps::read_path(&magic, AUTO).unwrap(), problem);
    assert!(matches!(
        mps::read_path(&magic, limited(SMALL.len() - 1)),
        Err(Error::InputTooLarge { .. })
    ));

    let (plain, packed) = (path("plain.txt"), path("packed.gz"));
    mps::Writer::write_path(&problem, &plain).unwrap();
    mps::Writer::write_path(&problem, &packed).unwrap();
    assert!(std::fs::read(&*plain).unwrap().starts_with(b"NAME"));
    assert!(std::fs::read(&*packed).unwrap().starts_with(&[0x1f, 0x8b]));
    assert_eq!(mps::read_path(&plain, AUTO).unwrap(), problem);
    assert_eq!(mps::read_path(&packed, AUTO).unwrap(), problem);

    // The extension alone selects decompression.
    std::fs::write(&*packed, SMALL).unwrap();
    assert!(matches!(
        mps::read_path(&packed, AUTO),
        Err(Error::Io { .. })
    ));

    let solution = Solution::Optimal {
        objective: q(1, 3),
        values: BTreeMap::from([("x".to_owned(), q(2, 7))]),
    };
    let sol_path = path("solution.txt");
    sol::write_path(&solution, &sol_path).unwrap();
    assert_eq!(
        sol::read_path(&sol_path, sol::ReadOptions::default()).unwrap(),
        solution
    );

    for file in [magic, plain, packed, sol_path] {
        std::fs::remove_file(&*file).unwrap();
        assert!(matches!(mps::read_path(&file, AUTO), Err(Error::Io { .. })));
        assert!(matches!(
            sol::read_path(&file, sol::ReadOptions::default()),
            Err(Error::Io { .. })
        ));
    }
}

#[test]
fn canonical_text() {
    let text = "ROWS\n N c\n L r\n N f\nCOLUMNS\n    x c 0.5 r 1\n    m 'MARKER' 'INTORG'\n    \
                i r 2\n    b r 3\n    m 'MARKER' 'INTEND'\n    e c 0\nRHS\n    s r 4 c 1\n\
                RANGES\n    s r 1\nBOUNDS\n BV B b\n MI B x\n UP B x -1\nENDATA\n";
    let problem = auto(&format!("NAME demo\nOBJSENSE MAX\n{text}")).unwrap();
    let expected = "\
NAME demo
OBJSENSE
    MAX
ROWS
 N  c
 G  r
 N  f
COLUMNS
    x  c  0.5
    x  r  1
    MARKER  'MARKER'  'INTORG'
    i  r  2
    b  r  3
    MARKER  'MARKER'  'INTEND'
    e  c  0
RHS
    RHS  c  1
    RHS  r  3
RANGES
    RNG  r  1
BOUNDS
 MI BND  x
 UP BND  x  -1
 PL BND  i
 BV BND  b
ENDATA
";
    assert_eq!(mps::Writer::write_string(&problem).unwrap(), expected);
    assert_eq!(auto(expected).unwrap(), problem);
}

#[test]
fn unwritable_models() {
    let base = auto(SMALL).unwrap();
    let rejected = |change: &dyn Fn(&mut RawProblem)| {
        let mut problem = base.clone();
        change(&mut problem);
        let mut out = Vec::new();
        let result = mps::Writer::write_raw(&problem, &mut out);
        assert!(
            matches!(
                result,
                Err(Error::Unsupported {
                    format: Format::Mps,
                    line: None,
                    ..
                })
            ),
            "{result:?}"
        );
        assert!(out.is_empty());
    };
    let x = OrigCol::new(0);
    let rename = |problem: &mut RawProblem, name: &str| {
        problem.cols.get_mut(x).unwrap().name = name.to_owned();
    };
    rejected(&|problem| {
        let copy = problem.objectives.first().unwrap().clone();
        drop(problem.add_objective(copy));
    });
    rejected(&|problem| {
        problem.levels.push(RawLevel {
            priority: 1,
            weight: int(1),
            objective: milp_core::coord::ObjectiveId::new(0),
        });
    });
    rejected(&|problem| {
        problem
            .objectives
            .first_mut()
            .unwrap()
            .terms
            .push((x, q(1, 3)));
    });
    rejected(&|problem| problem.objectives.first_mut().unwrap().offset = q(1, 7));
    rejected(&|problem| {
        problem.rows.get_mut(OrigRow::new(0)).unwrap().constraint = RawConstraint::Le(q(1, 6));
    });
    rejected(&|problem| {
        problem.cols.get_mut(x).unwrap().bounds = Interval::point(q(1, 15));
    });
    rejected(&|problem| rename(problem, "y"));
    rejected(&|problem| rename(problem, "two words"));
    rejected(&|problem| rename(problem, ""));
    rejected(&|problem| problem.name = "two\nlines".to_owned());
    rejected(&|problem| {
        problem.objectives.clear();
        problem.rows.get_mut(OrigRow::new(0)).unwrap().constraint = RawConstraint::Free;
    });
    rejected(&|problem| {
        *problem = RawProblem {
            cols: problem.cols.clone(),
            ..RawProblem::new("")
        };
    });

    let mut inverted = base.clone();
    inverted.rows.get_mut(OrigRow::new(0)).unwrap().constraint = RawConstraint::Range {
        lower: int(1),
        upper: int(0),
    };
    assert!(matches!(
        mps::Writer::write_string(&inverted),
        Err(Error::Scale(_))
    ));
}

#[test]
fn unwritable_numbers_say_why() {
    let power = |base: i64, exponent: u32| {
        (0..u32::BITS).rev().fold(int(1), |power, bit| {
            let square = &power * &power;
            if exponent >> bit & 1 == 1 {
                &square * &int(base)
            } else {
                square
            }
        })
    };
    let inverse = |value: Rational| (&int(1) / &value).unwrap();
    let write = |value: Rational| {
        let mut problem = auto(SMALL).unwrap();
        problem.objectives.first_mut().unwrap().offset = value;
        mps::Writer::write_string(&problem)
    };
    let endless = "number without a finite decimal form";
    let range = "number with a decimal exponent out of range";
    for (value, expected) in [
        (q(1, 3), endless),
        (q(1, 30), endless),
        (inverse(power(5, 100_000)), range),
        (inverse(power(2, 100_000)), range),
        (inverse(power(5, 10_001)), range),
        (inverse(power(2, 10_001)), range),
        (power(10, 10_001), range),
    ] {
        let result = write(value);
        assert!(
            matches!(result, Err(Error::Unsupported { feature, .. }) if feature == expected),
            "{result:?}"
        );
    }
    for value in [
        inverse(power(5, 10_000)),
        inverse(power(2, 10_000)),
        power(10, 10_000),
    ] {
        let text = write(value.clone()).unwrap();
        assert_eq!(
            auto(&text).unwrap().objectives.first().unwrap().offset,
            value
        );
    }
}

#[test]
fn solutions_round_trip() {
    let values = BTreeMap::from([
        ("x".to_owned(), q(-22, 7)),
        ("y[1,2]".to_owned(), int(0)),
        ("z".to_owned(), int(5)),
    ]);
    let cases = [
        (
            Solution::Optimal {
                objective: q(1, 3),
                values: values.clone(),
            },
            "OPTIMAL\nOBJECTIVE 1/3\nx -22/7\ny[1,2] 0\nz 5\n",
        ),
        (
            Solution::Feasible {
                objective: None,
                values,
            },
            "FEASIBLE\nx -22/7\ny[1,2] 0\nz 5\n",
        ),
        (Solution::Infeasible, "INFEASIBLE\n"),
        (Solution::Unbounded, "UNBOUNDED\n"),
        (
            Solution::Unknown {
                objective: Some(int(2)),
                values: BTreeMap::new(),
            },
            "UNKNOWN\nOBJECTIVE 2\n",
        ),
    ];
    for (solution, text) in cases {
        assert_eq!(sol::write_string(&solution).unwrap(), text);
        assert_eq!(
            sol::read_str(text, sol::ReadOptions::default()).unwrap(),
            solution
        );
    }
}

#[test]
fn solution_input_is_capped() {
    let text = "OPTIMAL\nOBJECTIVE 1/3\nx 2/7\n";
    assert!(sol::read_str(text, sol_limited(text.len())).is_ok());
    let limit = text.len() - 1;
    assert!(matches!(
        sol::read_str(text, sol_limited(limit)),
        Err(Error::InputTooLarge {
            format: Format::Sol,
            limit: found,
        }) if found == limit
    ));
    let single_line = "A".repeat(1024);
    assert!(matches!(
        sol::read_str(&single_line, sol_limited(64)),
        Err(Error::InputTooLarge {
            format: Format::Sol,
            limit: 64,
        })
    ));
}

#[test]
fn solution_values_may_be_fractions_or_decimals() {
    let text = "\nOPTIMAL\r\n\nOBJECTIVE 2.50\n a  -6/4\n b\t1e-2\n c +3\n";
    let expected = Solution::Optimal {
        objective: q(5, 2),
        values: BTreeMap::from([
            ("a".to_owned(), q(-3, 2)),
            ("b".to_owned(), q(1, 100)),
            ("c".to_owned(), int(3)),
        ]),
    };
    assert_eq!(
        sol::read_str(text, sol::ReadOptions::default()).unwrap(),
        expected
    );
}

#[test]
fn malformed_solutions() {
    let opts = sol::ReadOptions::default();
    for text in [
        "INFEASIBLE\nOBJECTIVE 1\n",
        "INFEASIBLE\nx 1\n",
        "UNBOUNDED\nOBJECTIVE 1\n",
        "UNBOUNDED\nx 1\n",
        "FEASIBLE\nx\n",
        "FEASIBLE\nx 1 2\n",
        "DONE\nx 1\n",
        "FEASIBLE\nx 1\nOBJECTIVE 1\n",
    ] {
        assert!(
            matches!(
                sol::read_str(text, opts),
                Err(Error::Parse {
                    format: Format::Sol,
                    ..
                })
            ),
            "{text}"
        );
    }
    for (text, expected) in [
        ("FEASIBLE\nx 1\nx 1\n", SymbolKind::Column),
        (
            "FEASIBLE\nOBJECTIVE 1\nOBJECTIVE 1\n",
            SymbolKind::Objective,
        ),
    ] {
        assert!(matches!(
            sol::read_str(text, opts),
            Err(Error::DuplicateName { kind, line: 3, .. }) if kind == expected
        ));
    }
    let literal = ParseReason::InvalidNumberLiteral;
    for (value, expected) in [
        ("1/0", ParseReason::ZeroDenominator),
        ("x", literal),
        ("1.5/2", literal),
        ("inf", literal),
        ("1e99999", ParseReason::ScaleOutOfRange),
    ] {
        assert!(
            matches!(
                sol::read_str(&format!("FEASIBLE\nx {value}\n"), opts),
                Err(Error::InvalidNumber {
                    format: Format::Sol,
                    line: 2,
                    reason,
                }) if reason == expected
            ),
            "{value}"
        );
    }
    for text in ["", "OPTIMAL\nx 1\n"] {
        assert!(matches!(
            sol::read_str(text, opts),
            Err(Error::UnexpectedEof {
                format: Format::Sol,
                ..
            })
        ));
    }
    for name in ["", "two words", "bell\u{7}", "OBJECTIVE"] {
        let solution = Solution::Feasible {
            objective: None,
            values: BTreeMap::from([(name.to_owned(), int(1))]),
        };
        assert!(matches!(
            sol::write_string(&solution),
            Err(Error::Unsupported {
                format: Format::Sol,
                ..
            })
        ));
    }
}

/// Runs a property on generated cases, as many as `PROPTEST_CASES` asks for.
fn for_each_case(property: impl Fn(&mut DeterministicRng)) {
    let cases = std::env::var("PROPTEST_CASES").map_or(256, |count| count.parse().unwrap());
    for seed in 0..cases {
        println!("case {seed}");
        property(&mut DeterministicRng::new(seed));
    }
}

fn small_int(rng: &mut DeterministicRng, bound: u32) -> i64 {
    i64::from(rng.next_u32() % (2 * bound + 1)) - i64::from(bound)
}

/// Rational with a finite decimal form, zero included.
fn decimal(rng: &mut DeterministicRng) -> Rational {
    let denominator = 2_i128.pow(rng.next_u32() % 40) * 5_i128.pow(rng.next_u32() % 20);
    let magnitude = [3, 1000, u32::MAX / 4][rng.next_index(3)];
    q(i128::from(small_int(rng, magnitude)), denominator)
}

fn ordered(rng: &mut DeterministicRng) -> (Rational, Rational) {
    let (a, b) = (decimal(rng), decimal(rng));
    if a <= b { (a, b) } else { (b, a) }
}

fn column(rng: &mut DeterministicRng, index: usize) -> RawColumn {
    let kind = [VarKind::Continuous, VarKind::Integer, VarKind::Binary][rng.next_index(3)];
    let bounds = if kind == VarKind::Binary {
        let ends = [int(0), q(1, 2), int(1)];
        let (a, b) = (rng.next_index(3), rng.next_index(3));
        let end = |index: usize| Endpoint::Finite(ends[index].clone());
        Interval::new(end(a.min(b)), end(a.max(b)))
    } else {
        let (lower, upper) = ordered(rng);
        let lower = match rng.next_index(3) {
            0 => Endpoint::Unbounded,
            1 if !upper.is_negative() => fin(0),
            _ => Endpoint::Finite(lower),
        };
        let upper = match rng.next_index(2) {
            0 => Endpoint::Unbounded,
            _ => Endpoint::Finite(upper),
        };
        Interval::new(lower, upper)
    };
    RawColumn {
        name: format!("x{index}"),
        kind,
        bounds: bounds.unwrap(),
    }
}

/// Sorted nonzero terms, which is the form that the reader produces from canonical text.
fn terms(rng: &mut DeterministicRng, cols: &[OrigCol]) -> Vec<(OrigCol, Rational)> {
    let mut terms = Vec::new();
    for &col in cols {
        let value = decimal(rng);
        if rng.next_index(2) == 0 && !value.is_zero() {
            terms.push((col, value));
        }
    }
    terms
}

fn problem(rng: &mut DeterministicRng) -> RawProblem {
    let mut problem = RawProblem::new(["", "p", "two words"][rng.next_index(3)]);
    let cols: Vec<OrigCol> = (0..rng.next_index(6))
        .map(|index| problem.add_col(column(rng, index)).unwrap())
        .collect();
    problem
        .add_objective(RawObjective {
            name: "obj".to_owned(),
            sense: [ObjSense::Minimize, ObjSense::Maximize][rng.next_index(2)],
            offset: decimal(rng),
            terms: terms(rng, &cols),
        })
        .unwrap();
    for index in 0..rng.next_index(6) {
        let constraint = match rng.next_index(5) {
            0 => RawConstraint::Le(decimal(rng)),
            1 => RawConstraint::Eq(decimal(rng)),
            2 => RawConstraint::Ge(decimal(rng)),
            3 => {
                let (lower, upper) = ordered(rng);
                RawConstraint::Range { lower, upper }
            }
            _ => RawConstraint::Free,
        };
        let row = RawRow {
            name: format!("r{index}"),
            constraint,
            terms: terms(rng, &cols),
        };
        problem.add_row(row).unwrap();
    }
    problem
}

#[test]
fn property_written_models_read_back_equal() {
    for_each_case(|rng| {
        let problem = problem(rng);
        let text = mps::Writer::write_string(&problem).unwrap();
        assert_eq!(read_str(&text, FREE).unwrap(), problem, "{text}");
        assert_eq!(auto(&text).unwrap(), problem, "{text}");
        let packed = gzip(text.as_bytes());
        assert_eq!(mps::read_gzip(&packed[..], AUTO).unwrap(), problem);
    });
}

#[test]
fn property_mutated_text_never_panics() {
    for_each_case(|rng| {
        let mut bytes = mps::Writer::write_string(&problem(rng))
            .unwrap()
            .into_bytes();
        for _ in 0..=rng.next_index(4) {
            let at = rng.next_index(bytes.len());
            bytes[at] = b" \n*'-.eNx0\xff"[rng.next_index(11)];
        }
        for options in [FREE, FIXED, AUTO] {
            // Whatever still parses must also survive a round trip.
            if let Ok(parsed) = mps::read_raw(&bytes[..], options)
                && let Ok(text) = mps::Writer::write_string(&parsed)
            {
                let again = read_str(&text, FREE).unwrap();
                assert_eq!(mps::Writer::write_string(&again).unwrap(), text);
            }
        }
    });
}

#[test]
fn property_solutions_read_back_equal() {
    for_each_case(|rng| {
        let fraction = |rng: &mut DeterministicRng| {
            let numerator = small_int(rng, u32::MAX / 4);
            q(numerator.into(), i128::from(rng.next_u32()) + 1)
        };
        let values: BTreeMap<String, Rational> = (0..rng.next_index(8))
            .map(|index| (format!("x{index}"), fraction(rng)))
            .collect();
        let objective = fraction(rng);
        let solution = match rng.next_index(4) {
            0 => Solution::Optimal { objective, values },
            1 => Solution::Feasible {
                objective: Some(objective),
                values,
            },
            2 => Solution::Feasible {
                objective: None,
                values,
            },
            _ => Solution::Unknown {
                objective: Some(objective),
                values,
            },
        };
        let text = sol::write_string(&solution).unwrap();
        assert_eq!(
            sol::read_str(&text, sol::ReadOptions::default()).unwrap(),
            solution,
            "{text}"
        );
    });
}
