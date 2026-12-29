#![cfg(feature = "vipr")]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::num::NonZeroUsize;

use milp_core::coord::{OrigCol, OrigRow};
use milp_core::domain::{Endpoint, Interval, ObjSense, RelSense, VarKind};
use milp_core::problem::{Builder, Column, Constraint, ConstraintKind, Objective, Problem};
use milp_core::proof::vipr::{
    Certificate, Derivation, Fact, FactId, Goal, ProofStep, Solution, Statement,
};
use milp_core::row_origin::RowRef;
use milp_exact::Rational;
use milp_format::vipr::{
    Digest, ReadOptions, check_certificate, read_certificate, read_certificate_str,
    write_certificate_string,
};
use milp_format::{Error, Format, ParseReason};
use sha2::{Digest as _, Sha256};

const OPTS: ReadOptions = ReadOptions { max_bytes: None };

#[expect(clippy::unwrap_used, reason = "validated non-zero test limit")]
fn limited(max_bytes: usize) -> ReadOptions {
    ReadOptions {
        max_bytes: Some(NonZeroUsize::new(max_bytes).unwrap()),
    }
}

const X: OrigCol = OrigCol::new(0);
const Y: OrigCol = OrigCol::new(1);

fn int(value: i64) -> Rational {
    Rational::from(value)
}

#[expect(clippy::unwrap_used, reason = "validated test fixture helper")]
fn frac(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

#[expect(clippy::unwrap_used, reason = "validated test fixture helper")]
fn within(lower: i64, upper: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Finite(upper)).unwrap()
}

#[expect(clippy::unwrap_used, reason = "validated test fixture helper")]
fn at_least(lower: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Unbounded).unwrap()
}

fn build_problem(
    cols: &[(VarKind, Interval<i64>)],
    rows: &[(ConstraintKind, Vec<(OrigCol, i64)>)],
    sense: ObjSense,
    offset: i64,
    costs: Vec<(OrigCol, i64)>,
) -> Result<Problem, milp_core::problem::Error> {
    let mut builder = Builder::new("vipr_test");
    for (index, &(kind, bounds)) in cols.iter().enumerate() {
        builder.add_col(Column {
            name: format!("x{index}"),
            kind,
            bounds,
        })?;
    }
    for (id, (kind, terms)) in (0_u32..).zip(rows) {
        builder.add_row(Constraint {
            name: format!("r{id}"),
            origin: RowRef::Original(OrigRow::new(id)),
            kind: *kind,
            terms: terms.clone(),
        })?;
    }
    builder.add_objective(Objective {
        name: "obj".to_owned(),
        sense,
        offset: int(offset),
        terms: costs,
    })?;
    builder.build()
}

/// `min y` over integers `x, y` in `[0, 5]` with `2x - 2y <= 1` and `2x + 2y >= 5`.
fn integer_split_problem() -> Result<Problem, milp_core::problem::Error> {
    build_problem(
        &[(VarKind::Integer, within(0, 5)); 2],
        &[
            (ConstraintKind::Le(1), vec![(X, 2), (Y, -2)]),
            (ConstraintKind::Ge(5), vec![(X, 2), (Y, 2)]),
        ],
        ObjSense::Minimize,
        7,
        vec![(Y, 1)],
    )
}

/// `max 2x + y` over continuous `x, y >= 0` with `x + y <= 4` and `x - y = 1`.
fn continuous_lp_problem() -> Result<Problem, milp_core::problem::Error> {
    build_problem(
        &[
            (VarKind::Continuous, at_least(0)),
            (VarKind::Continuous, at_least(0)),
        ],
        &[
            (ConstraintKind::Le(4), vec![(X, 1), (Y, 1)]),
            (ConstraintKind::Eq(1), vec![(X, 1), (Y, -1)]),
        ],
        ObjSense::Maximize,
        10,
        vec![(X, 2), (Y, 1)],
    )
}

/// Infeasible integer problem: `2x = 3` for integer `x` in `[0, 5]`.
fn infeasible_integer_problem() -> Result<Problem, milp_core::problem::Error> {
    build_problem(
        &[(VarKind::Integer, within(0, 5))],
        &[(ConstraintKind::Range { lower: 3, upper: 3 }, vec![(X, 2)])],
        ObjSense::Minimize,
        0,
        vec![(X, 1)],
    )
}

fn sha256_digest(bytes: &[u8]) -> Digest {
    Digest::new(Sha256::digest(bytes).into())
}

const VALID_SPLIT_VIPR: &str = "\
% Optimality proof using asm, rnd, and uns steps
VER 1.0
VAR 2
x0
x1
INT 2 0 1 % both integer
OBJ min
1 1 1
CON 6 4
r0 L 1 2 0 2 1 -2
r1 G 5 2 0 2 1 2
x0_lb G 0 1 0 1
x0_ub L 5 1 0 1
x1_lb G 0 1 1 1
x1_ub L 5 1 1 1
RTP range 2 2
SOL 1
best 2 0 1 1 2
DER 5
a0 L 1 1 0 1 { asm } -1
a1 G 2 1 0 1 { asm } -1
b0 G 2 1 1 1 { rnd 2 1 1/2 6 -1 } -1
b1 G 2 1 1 1 { rnd 2 0 -1/2 7 1 } -1
u0 G 2 1 1 1 { uns 8 6 9 7 } -1
";

#[test]
fn valid_optimality_certificate_checks_and_round_trips() {
    let problem = integer_split_problem().unwrap();
    let expected_digest = sha256_digest(VALID_SPLIT_VIPR.as_bytes());

    let report =
        check_certificate(Cursor::new(VALID_SPLIT_VIPR.as_bytes()), &problem, 0, OPTS).unwrap();
    assert_eq!(report.digest, expected_digest);
    assert_eq!(report.axioms, 6);
    assert_eq!(report.steps, 5);
    assert_eq!(report.solutions, 1);

    let (cert, read_digest) = read_certificate_str(VALID_SPLIT_VIPR, OPTS).unwrap();
    assert_eq!(read_digest, expected_digest);
    assert!(cert.clone().verify_against(&problem, 0).is_ok());

    let (emitted, write_digest) = write_certificate_string(&cert).unwrap();
    assert_eq!(write_digest, sha256_digest(emitted.as_bytes()));

    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(reparse_digest, write_digest);
    assert_eq!(reparsed, cert);
    assert!(reparsed.verify_against(&problem, 0).is_ok());
}

#[test]
fn valid_infeasibility_certificate_without_sol_section() {
    let problem = infeasible_integer_problem().unwrap();
    let text = "\
VER 1.0
VAR 1
x0
INT 1 0
OBJ min 1 0 1
CON 4 2
r0_lo G 3 1 0 2
r0_hi L 3 1 0 2
x0_lo G 0 1 0 1
x0_hi L 5 1 0 1
RTP infeas
DER 3
d0 G 2 1 0 1 { rnd 1 0 1/2 } -1
d1 L 1 1 0 1 { rnd 1 1 1/2 } -1
contra G 1 0 { lin 2 4 1 5 -1 } -1
";
    let report = check_certificate(Cursor::new(text.as_bytes()), &problem, 0, OPTS).unwrap();
    assert_eq!(report.axioms, 4);
    assert_eq!(report.steps, 3);
    assert_eq!(report.solutions, 0);
    assert_eq!(report.digest, sha256_digest(text.as_bytes()));

    let (cert, _) = read_certificate_str(text, OPTS).unwrap();
    let (emitted, write_digest) = write_certificate_string(&cert).unwrap();
    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(write_digest, reparse_digest);
    assert_eq!(reparsed, cert);
    assert!(reparsed.verify_against(&problem, 0).is_ok());
}

#[test]
fn dense_all_terms_fractions_and_unbounded_goal_endpoint() {
    let problem = continuous_lp_problem().unwrap();
    let text = "\
% Dense 'all' vectors with exact rational coefficients
VER 1.0

VAR 2
x0
x1
INT 0
OBJ max
all 2 1
CON 4 2
r0 L 4 all 1 1
r1 E 1 all 1 -1
x0_lo G 0 all 1 0
x1_lo G 0 all 0 1
RTP range -inf 13/2
SOL 1
opt all 5/2 3/2
DER 1
bound L 13/2 all 2 1 { lin 2 0 3/2 1 1/2 } -1
";
    let report = check_certificate(Cursor::new(text.as_bytes()), &problem, 0, OPTS).unwrap();
    assert_eq!(report.axioms, 4);
    assert_eq!(report.steps, 1);
    assert_eq!(report.solutions, 1);

    let (cert, _) = read_certificate_str(text, OPTS).unwrap();
    assert_eq!(cert.solutions().len(), 1);
    let expected_values = BTreeMap::from([(X, frac(5, 2)), (Y, frac(3, 2))]);
    assert_eq!(
        cert.solutions().first().map(|s| &s.values),
        Some(&expected_values)
    );

    let (emitted, write_digest) = write_certificate_string(&cert).unwrap();
    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(write_digest, reparse_digest);
    assert_eq!(reparsed, cert);
}

#[test]
fn sol_reason_tight_braces_comments_and_crlf() {
    let problem = integer_split_problem().unwrap();
    let text = concat!(
        "VER 1.0\r\n",
        "% comment line\r\n",
        "\r\n",
        "VAR 2\r\n",
        "x0 x1\r\n",
        "INT 2 0 1\r\n",
        "OBJ min 1 1 1\r\n",
        "CON 6 4\r\n",
        "r0 L 1 2 0 2 1 -2\r\n",
        "r1 G 5 2 0 2 1 2\r\n",
        "lb0 G 0 1 0 1\r\n",
        "ub0 L 5 1 0 1\r\n",
        "lb1 G 0 1 1 1\r\n",
        "ub1 L 5 1 1 1\r\n",
        "RTP range 2 2\r\n",
        "SOL 1\r\n",
        "s0 2 0 1 1 2\r\n",
        "DER 6\r\n",
        "a0 L 1 1 0 1 {asm}-1\r\n",
        "a1 G 2 1 0 1 {asm} -1\r\n",
        "b0 G 2 1 1 1 {rnd 2 1 1/2 6 -1}-1\r\n",
        "b1 G 2 1 1 1 {rnd 2 0 -1/2 7 1}-1\r\n",
        "u0 G 2 1 1 1 {uns 8 6 9 7}-1\r\n",
        "cut L 2 1 1 1 {sol}-1\r\n",
        "% trailing comment without newline",
    );
    let report = check_certificate(Cursor::new(text.as_bytes()), &problem, 0, OPTS).unwrap();
    assert_eq!(report.steps, 6);
    assert_eq!(report.digest, sha256_digest(text.as_bytes()));

    let (cert, _) = read_certificate_str(text, OPTS).unwrap();
    assert_eq!(
        cert.steps().last().map(|d| &d.step),
        Some(&ProofStep::Solution)
    );
}

#[test]
fn digest_changes_on_single_byte_mutation_and_formats_hex() {
    let (_, orig_digest) = read_certificate_str(VALID_SPLIT_VIPR, OPTS).unwrap();
    let hex = orig_digest.to_string();
    assert_eq!(hex.len(), 64);
    assert!(
        hex.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );

    let mutated = VALID_SPLIT_VIPR.replace("both integer", "both Integers");
    let (_, mutated_digest) = read_certificate_str(&mutated, OPTS).unwrap();
    assert_ne!(orig_digest, mutated_digest);
    assert_eq!(mutated_digest, sha256_digest(mutated.as_bytes()));
}

#[test]
fn certificate_input_is_capped() {
    assert!(read_certificate_str(VALID_SPLIT_VIPR, limited(VALID_SPLIT_VIPR.len())).is_ok());
    let limit = VALID_SPLIT_VIPR.len() - 1;
    assert!(matches!(
        read_certificate_str(VALID_SPLIT_VIPR, limited(limit)),
        Err(Error::InputTooLarge {
            format: Format::Vipr,
            limit: found,
        }) if found == limit
    ));
    let single_line = format!("%{}", "x".repeat(2048));
    assert!(matches!(
        read_certificate_str(&single_line, limited(64)),
        Err(Error::InputTooLarge {
            format: Format::Vipr,
            limit: 64,
        })
    ));
}

#[test]
fn malformed_headers_versions_numbers_and_indices_are_rejected() {
    let unsupported_ver = VALID_SPLIT_VIPR.replace("VER 1.0", "VER 2.0");
    assert!(matches!(
        read_certificate_str(&unsupported_ver, OPTS),
        Err(Error::Unsupported {
            format: Format::Vipr,
            feature: "version",
            line: Some(2),
        })
    ));

    assert!(matches!(
        read_certificate_str("VAR 0\n", OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            ..
        })
    ));

    let bad_float = VALID_SPLIT_VIPR.replace("1/2", "0.5");
    assert!(matches!(
        read_certificate_str(&bad_float, OPTS),
        Err(Error::InvalidNumber {
            format: Format::Vipr,
            ..
        })
    ));

    let zero_denom = VALID_SPLIT_VIPR.replace("1/2", "1/0");
    assert!(matches!(
        read_certificate_str(&zero_denom, OPTS),
        Err(Error::InvalidNumber {
            format: Format::Vipr,
            reason: ParseReason::ZeroDenominator,
            ..
        })
    ));

    let bad_int_idx = VALID_SPLIT_VIPR.replace("INT 2 0 1", "INT 2 0 2");
    assert!(matches!(
        read_certificate_str(&bad_int_idx, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            reason: ParseReason::VarIndexOutOfRange,
            ..
        })
    ));

    let bad_con_counts = VALID_SPLIT_VIPR.replace("CON 6 4", "CON 6 7");
    assert!(matches!(
        read_certificate_str(&bad_con_counts, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            ..
        })
    ));

    let inverted_goal = VALID_SPLIT_VIPR.replace("RTP range 2 2", "RTP range 5 2");
    assert!(matches!(
        read_certificate_str(&inverted_goal, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            ..
        })
    ));

    let bad_lower_inf = VALID_SPLIT_VIPR.replace("RTP range 2 2", "RTP range inf 2");
    assert!(matches!(
        read_certificate_str(&bad_lower_inf, OPTS),
        Err(Error::InvalidNumber {
            format: Format::Vipr,
            ..
        })
    ));

    let bad_upper_inf = VALID_SPLIT_VIPR.replace("RTP range 2 2", "RTP range 2 -inf");
    assert!(matches!(
        read_certificate_str(&bad_upper_inf, OPTS),
        Err(Error::InvalidNumber {
            format: Format::Vipr,
            ..
        })
    ));

    let bad_life = VALID_SPLIT_VIPR.replace("{ asm } -1", "{ asm } -2");
    assert!(matches!(
        read_certificate_str(&bad_life, OPTS),
        Err(Error::InvalidNumber {
            format: Format::Vipr,
            ..
        })
    ));

    let bad_reason = VALID_SPLIT_VIPR.replace("{ asm }", "{ bogus }");
    assert!(matches!(
        read_certificate_str(&bad_reason, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            ..
        })
    ));

    let trailing = format!("{VALID_SPLIT_VIPR}EXTRA\n");
    assert!(matches!(
        read_certificate_str(&trailing, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            ..
        })
    ));

    assert!(matches!(
        read_certificate_str("VER 1.0\nVAR 2\nx0\n", OPTS),
        Err(Error::UnexpectedEof {
            format: Format::Vipr,
            ..
        })
    ));
}

#[test]
fn tampered_proofs_are_rejected_by_check_certificate() {
    let problem = integer_split_problem().unwrap();

    // Tampered derived RHS (claims y >= 3 from valid split that only yields y >= 2).
    let bad_rhs = VALID_SPLIT_VIPR.replace("u0 G 2 1 1 1", "u0 G 3 1 1 1");
    assert!(matches!(
        check_certificate(Cursor::new(bad_rhs.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));

    // Tampered axiom (does not belong to problem).
    let bad_axiom = VALID_SPLIT_VIPR.replace("r0 L 1 2 0 2 1 -2", "r0 L 2 2 0 2 1 -2");
    assert!(matches!(
        check_certificate(Cursor::new(bad_axiom.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));

    // Future fact reference in step.
    let future_ref = VALID_SPLIT_VIPR.replace("rnd 2 1 1/2 6 -1", "rnd 2 1 1/2 99 -1");
    assert!(matches!(
        check_certificate(Cursor::new(future_ref.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));

    // Discharging wrong assumption leaves an open assumption.
    let wrong_uns = VALID_SPLIT_VIPR.replace("uns 8 6 9 7", "uns 8 7 9 6");
    assert!(matches!(
        check_certificate(Cursor::new(wrong_uns.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));

    // Infeasible solution.
    let bad_sol = VALID_SPLIT_VIPR.replace("best 2 0 1 1 2", "best 2 0 1 1 1");
    assert!(matches!(
        check_certificate(Cursor::new(bad_sol.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));

    // Foreign objective sense.
    let bad_obj = VALID_SPLIT_VIPR.replace("OBJ min", "OBJ max");
    assert!(matches!(
        check_certificate(Cursor::new(bad_obj.as_bytes()), &problem, 0, OPTS),
        Err(Error::Proof(_))
    ));
}

#[test]
fn writer_rejects_invalid_labels_and_handles_empty_names() {
    let problem = infeasible_integer_problem().unwrap();
    for bad_name in ["bad label", "bad%label"] {
        let mut cert = Certificate::for_problem(&problem, 0, Goal::Infeasible).unwrap();
        cert.axioms_mut().push(Fact {
            name: bad_name.to_owned(),
            statement: Statement::new([(X, int(1))], RelSense::Ge, int(0)),
        });
        assert!(matches!(
            write_certificate_string(&cert),
            Err(Error::Unsupported {
                format: Format::Vipr,
                ..
            })
        ));
    }

    let mut clean = Certificate::for_problem(&problem, 0, Goal::Infeasible).unwrap();
    clean.vars_mut().get_mut(X).unwrap().name.clear();
    for axiom in clean.axioms_mut() {
        axiom.name.clear();
    }
    clean.solutions_mut().push(Solution {
        name: String::new(),
        values: BTreeMap::from([(X, int(0))]),
    });
    *clean.steps_mut() = vec![
        Derivation {
            fact: Fact {
                name: String::new(),
                statement: Statement::new([(X, int(1))], RelSense::Ge, int(2)),
            },
            step: ProofStep::Rounded(vec![(FactId::new(0), frac(1, 2))]),
        },
        Derivation {
            fact: Fact {
                name: String::new(),
                statement: Statement::new([(X, int(1))], RelSense::Le, int(1)),
            },
            step: ProofStep::Rounded(vec![(FactId::new(1), frac(1, 2))]),
        },
        Derivation {
            fact: Fact {
                name: String::new(),
                statement: Statement::new([], RelSense::Ge, int(1)),
            },
            step: ProofStep::Linear(vec![(FactId::new(4), int(1)), (FactId::new(5), int(-1))]),
        },
    ];
    let (text, digest) = write_certificate_string(&clean).unwrap();
    assert!(text.contains("\ns0 0\n"));
    let (reparsed, reparse_digest) = read_certificate_str(&text, OPTS).unwrap();
    assert_eq!(reparse_digest, digest);
    assert_eq!(
        reparsed.solutions().first().map(|s| s.name.as_str()),
        Some("s0")
    );
    assert_eq!(
        reparsed.solutions().first().map(|s| s.values.is_empty()),
        Some(true)
    );
    // The dummy zero solution is infeasible for `2x = 3`, so check without solutions.
    clean.solutions_mut().clear();
    let (text, digest) = write_certificate_string(&clean).unwrap();
    let report = check_certificate(Cursor::new(text.as_bytes()), &problem, 0, OPTS).unwrap();
    assert_eq!(report.digest, digest);
}

#[test]
fn obj_merges_duplicates_drops_zeros_and_round_trips() {
    let text = "\
VER 1.0
VAR 2
x0
x1
INT 0
OBJ min 4 1 0 0 2 0 3 1 0
CON 0 0
RTP range -inf inf
SOL 0
DER 0
";
    let (cert, _) = read_certificate_str(text, OPTS).unwrap();
    assert_eq!(cert.objective().terms, vec![(X, int(5))]);

    let (emitted, write_digest) = write_certificate_string(&cert).unwrap();
    assert!(emitted.contains("OBJ min\n1 0 5\n"));
    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(write_digest, reparse_digest);
    assert_eq!(reparsed, cert);
}

#[test]
fn sol_rejects_duplicates_and_normalizes_sparse_and_all() {
    let sparse_dup = VALID_SPLIT_VIPR.replace("best 2 0 1 1 2", "best 2 0 1 0 2");
    assert!(matches!(
        read_certificate_str(&sparse_dup, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            reason: ParseReason::DuplicateSolIndex,
            ..
        })
    ));

    let sparse_dup_zero = VALID_SPLIT_VIPR.replace("best 2 0 1 1 2", "best 2 0 0 0 1");
    assert!(matches!(
        read_certificate_str(&sparse_dup_zero, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            reason: ParseReason::DuplicateSolIndex,
            ..
        })
    ));

    let sparse_with_zero = "\
VER 1.0
VAR 2
x0
x1
INT 0
OBJ min 0
CON 0 0
RTP range -inf inf
SOL 1
p 2 0 3 1 0
DER 0
";
    let dense_all = sparse_with_zero.replace("p 2 0 3 1 0", "p all 3 0");
    let (sparse_cert, _) = read_certificate_str(sparse_with_zero, OPTS).unwrap();
    let (dense_cert, _) = read_certificate_str(&dense_all, OPTS).unwrap();
    assert_eq!(sparse_cert, dense_cert);

    let (emitted, write_digest) = write_certificate_string(&sparse_cert).unwrap();
    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(write_digest, reparse_digest);
    assert_eq!(reparsed, sparse_cert);
}

#[test]
fn int_rejects_duplicates_and_excess_count() {
    let dup_int = VALID_SPLIT_VIPR.replace("INT 2 0 1", "INT 2 0 0");
    assert!(matches!(
        read_certificate_str(&dup_int, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            reason: ParseReason::DuplicateIntIndex,
            ..
        })
    ));

    let too_many_int = VALID_SPLIT_VIPR.replace("INT 2 0 1", "INT 3 0 1 0");
    assert!(matches!(
        read_certificate_str(&too_many_int, OPTS),
        Err(Error::Parse {
            format: Format::Vipr,
            reason: ParseReason::IntCountExceedsVars,
            ..
        })
    ));
}

#[test]
fn check_certificate_forwards_objective_index_and_rejects_out_of_range() {
    let mut builder = Builder::new("multi_obj");
    builder
        .add_col(Column {
            name: "x0".to_owned(),
            kind: VarKind::Continuous,
            bounds: within(0, 5),
        })
        .unwrap();
    builder
        .add_objective(Objective {
            name: "first".to_owned(),
            sense: ObjSense::Minimize,
            offset: int(0),
            terms: vec![(X, 1)],
        })
        .unwrap();
    builder
        .add_objective(Objective {
            name: "second".to_owned(),
            sense: ObjSense::Maximize,
            offset: int(0),
            terms: vec![(X, 2)],
        })
        .unwrap();
    let problem = builder.build().unwrap();

    let text = "\
VER 1.0
VAR 1
x0
INT 0
OBJ max 1 0 2
CON 2 2
lb G 0 1 0 1
ub L 5 1 0 1
RTP range 10 inf
SOL 1
opt 1 0 5
DER 0
";
    let report = check_certificate(Cursor::new(text.as_bytes()), &problem, 1, OPTS).unwrap();
    assert_eq!(report.axioms, 2);
    assert_eq!(report.solutions, 1);

    assert!(matches!(
        check_certificate(Cursor::new(text.as_bytes()), &problem, 2, OPTS),
        Err(Error::Proof(_))
    ));
}

#[test]
fn bigint_rational_beyond_i128_round_trips() {
    let huge = "340282366920938463463374607431768211457/3";
    let text = format!(
        "VER 1.0\nVAR 1\nx0\nINT 0\nOBJ min 1 0 {huge}\nCON 1 0\nc0 L {huge} 1 0 1\nRTP range -inf inf\nSOL 0\nDER 0\n"
    );
    let (cert, _) = read_certificate_str(&text, OPTS).unwrap();
    let (emitted, write_digest) = write_certificate_string(&cert).unwrap();
    assert!(emitted.contains(huge));
    let (reparsed, reparse_digest) = read_certificate_str(&emitted, OPTS).unwrap();
    assert_eq!(write_digest, reparse_digest);
    assert_eq!(reparsed, cert);
}

#[test]
fn streaming_reader_handles_zero_vars_and_empty_cert() {
    let text = "VER 1.0\nVAR 0\nINT 0\nOBJ min 0\nCON 0 0\nRTP range -inf inf\nSOL 0\nDER 0\n";
    let (cert, digest) = read_certificate_str(text, OPTS).unwrap();
    assert!(cert.vars().is_empty());
    assert!(cert.axioms().is_empty());
    assert!(cert.solutions().is_empty());
    assert!(cert.steps().is_empty());
    assert!(cert.clone().verify().is_ok());

    let (reparsed, reparse_digest) = read_certificate(Cursor::new(text.as_bytes()), OPTS).unwrap();
    assert_eq!(reparse_digest, digest);
    assert_eq!(reparsed, cert);
}

#[cfg(feature = "fs")]
struct TempFileGuard(std::path::PathBuf);

#[cfg(feature = "fs")]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.0));
    }
}

#[cfg(feature = "fs")]
#[test]
fn path_helpers_round_trip_and_check_certificate() {
    use milp_format::vipr::{
        check_certificate_path, read_certificate_path, write_certificate_path,
    };

    let problem = integer_split_problem().unwrap();
    let (cert, _) = read_certificate_str(VALID_SPLIT_VIPR, OPTS).unwrap();
    let guard = TempFileGuard(
        std::env::temp_dir().join(format!("milp_vipr_test_{}.vipr", std::process::id())),
    );
    let path = &guard.0;

    let write_digest = write_certificate_path(&cert, path).unwrap();
    let (loaded, read_digest) = read_certificate_path(path, OPTS).unwrap();
    assert_eq!(read_digest, write_digest);
    assert_eq!(loaded, cert);

    let report = check_certificate_path(path, &problem, 0, OPTS).unwrap();
    assert_eq!(report.digest, write_digest);
    assert_eq!(report.axioms, 6);
    assert_eq!(report.steps, 5);
    assert_eq!(report.solutions, 1);
}
