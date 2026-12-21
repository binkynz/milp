#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_exact::number;
use milp_format::sol;

fn rat(text: &str) -> number::Rational {
    text.parse::<number::Rational>().unwrap()
}

#[test]
fn sol_json_parses_unquoted_numbers_and_rejects_malformed_numbers() {
    let record = sol::parse_json(
        r#"{
            "status": "optimal",
            "objective": 42,
            "values": {
                "x": 1.5,
                "y": -0.25,
                "z": 1e-3,
                "w": 0,
                "q": "3/7",
                "big": 2.5E+4
            }
        }"#,
    )
    .unwrap();

    assert_eq!(record.status.as_deref(), Some("optimal"));
    assert_eq!(record.objective, Some(rat("42")));
    assert_eq!(record.values.get("x"), Some(&rat("3/2")));
    assert_eq!(record.values.get("y"), Some(&rat("-1/4")));
    assert_eq!(record.values.get("z"), Some(&rat("1/1000")));
    assert_eq!(record.values.get("w"), Some(&rat("0")));
    assert_eq!(record.values.get("q"), Some(&rat("3/7")));
    assert_eq!(record.values.get("big"), Some(&rat("25000")));

    let obj_neg_float = sol::parse_json(r#"{"objective": -1.25, "values": {}}"#).unwrap();
    assert_eq!(obj_neg_float.objective, Some(rat("-5/4")));

    let oversized_frac = format!(r#"{{"values": {{"x": 0.{}}}}}"#, "1".repeat(4097));
    let oversized_exp = format!(r#"{{"values": {{"x": 1e{}}}}}"#, "9".repeat(5));
    for bad in [
        r#"{"objective": 01, "values": {}}"#,
        r#"{"objective": +1, "values": {}}"#,
        r#"{"objective": 1., "values": {}}"#,
        r#"{"objective": 1e, "values": {}}"#,
        r#"{"objective": .5, "values": {}}"#,
        r#"{"values": {"x": 01}}"#,
        r#"{"values": {"x": -}}"#,
        r#"{"values": {"x": 1.2e+}}"#,
        oversized_frac.as_str(),
        oversized_exp.as_str(),
    ] {
        assert!(
            sol::parse_json(bad).is_err(),
            "expected malformed JSON number rejection for: {bad}"
        );
    }

    let leading_zero_exp = sol::parse_json(r#"{"values": {"x": 1e00002}}"#).unwrap();
    assert_eq!(leading_zero_exp.values.get("x"), Some(&rat("100")));
}

#[test]
fn sol_json_rejects_escaped_duplicate_keys_null_values_and_handles_extreme_exponents() {
    assert!(matches!(
        sol::parse_json(r#"{"values": {"x": 1, "\u0078": 2}}"#),
        Err(sol::SolError::DuplicateVariable { ref name }) if name == "x"
    ));
    assert!(matches!(
        sol::parse_json(r#"{"\u006fbjective": 1, "objective": 2}"#),
        Err(sol::SolError::DuplicateDirective { ref name }) if name == "objective"
    ));
    assert!(matches!(
        sol::parse_json(r#"{"values": {"x": null}}"#),
        Err(sol::SolError::MalformedJson { .. })
    ));

    assert!(matches!(
        sol::parse_json(r#"{"values": {"x": 1e9999}}"#),
        Err(sol::SolError::InvalidNumber { .. })
    ));
    assert!(matches!(
        sol::parse_json(r#"{"values": {"x": -1e-9999}}"#),
        Err(sol::SolError::InvalidNumber { .. })
    ));

    let large = sol::parse_json(r#"{"values": {"x": 1e100}}"#).unwrap();
    let expected_large = format!("1{}", "0".repeat(100))
        .parse::<number::Rational>()
        .unwrap();
    assert_eq!(large.values.get("x"), Some(&expected_large));

    let tiny = sol::parse_json(r#"{"values": {"x": -1e-100}}"#).unwrap();
    let expected_tiny = format!("-1/1{}", "0".repeat(100))
        .parse::<number::Rational>()
        .unwrap();
    assert_eq!(tiny.values.get("x"), Some(&expected_tiny));

    let huge_int = format!("9{}", "8".repeat(199));
    let huge_doc = format!(r#"{{"values": {{"x": {huge_int}}}}}"#);
    let parsed_huge = sol::parse_json(&huge_doc).unwrap();
    assert_eq!(
        parsed_huge.values.get("x"),
        Some(&huge_int.parse::<number::Rational>().unwrap())
    );
}

#[test]
fn sol_json_rejects_nan_infinity_and_zero_denominator_literals() {
    for bad in [
        r#"{"objective": NaN, "values": {}}"#,
        r#"{"objective": Infinity, "values": {}}"#,
        r#"{"objective": -Infinity, "values": {}}"#,
        r#"{"objective": "NaN", "values": {}}"#,
        r#"{"objective": "Infinity", "values": {}}"#,
        r#"{"values": {"x": NaN}}"#,
        r#"{"values": {"x": Infinity}}"#,
        r#"{"values": {"x": -Infinity}}"#,
        r#"{"values": {"x": "inf"}}"#,
        r#"{"values": {"x": "-inf"}}"#,
        r#"{"values": {"x": "1/0"}}"#,
        r#"{"values": {"x": "0/0"}}"#,
    ] {
        assert!(
            sol::parse_json(bad).is_err(),
            "expected non-finite or zero-denominator rejection for: {bad}"
        );
    }
}

#[test]
fn sol_json_parses_beyond_i128_rationals_without_overflow() {
    let huge_num = "9".repeat(45);
    let huge_den = format!("1{}3", "0".repeat(44));
    let expected = format!("{huge_num}/{huge_den}")
        .parse::<number::Rational>()
        .unwrap();
    let doc = format!(
        r#"{{"objective": "-{huge_num}/{huge_den}", "values": {{"x": "{huge_num}/{huge_den}"}}}}"#
    );
    let record = sol::parse_json(&doc).unwrap();
    assert_eq!(record.objective, Some(-expected.clone()));
    assert_eq!(record.values.get("x"), Some(&expected));
}

#[cfg(feature = "mps")]
mod mps_tests {
    use std::env;
    use std::fs;
    use std::io::Write as _;
    use std::time::{SystemTime, UNIX_EPOCH};

    use milp_format::mps;

    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn create_new(tag: &str, ext: &str, bytes: &[u8]) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};

            static SEQ: AtomicU64 = AtomicU64::new(0);
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "milp-format-hardening-{tag}-{}-{stamp}-{seq}.{ext}",
                std::process::id()
            ));
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            let temp = Self(path);
            file.write_all(bytes).unwrap();
            temp
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn mps_rejects_truncated_gzip_duplicate_rows_and_duplicate_entries() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(b"NAME TINY\nROWS\n N OBJ\n L R1\nCOLUMNS\n X1 OBJ 1 R1 1\nRHS\n RHS1 R1 5\nENDATA\n")
            .unwrap();
        let mut gz = encoder.finish().unwrap();
        gz.truncate(gz.len() / 2);

        let path = TempFile::create_new("trunc", "mps.gz", &gz);
        let gz_err = mps::Mps::read(&path.0);
        assert!(gz_err.is_err(), "expected truncated gzip MPS to fail");

        let dup_row = "\
NAME DUPROW
ROWS
 N OBJ
 L R1
 L R1
COLUMNS
 X1 OBJ 1 R1 1
ENDATA
";
        assert!(
            mps::Mps::parse(dup_row).is_err(),
            "expected duplicate row name rejection"
        );

        let dup_entry = "\
NAME DUPENTRY
ROWS
 N OBJ
 L R1
COLUMNS
 X1 OBJ 1 R1 1
 X1 R1 2
RHS
 RHS1 R1 5
ENDATA
";
        let parsed = mps::Mps::parse(dup_entry).unwrap();
        assert!(
            mps::to_raw(&parsed).is_err(),
            "expected duplicate column/row entry rejection in to_raw"
        );
        assert!(
            mps::to_problem(&parsed).is_err(),
            "expected duplicate column/row entry rejection in to_problem"
        );
    }

    #[test]
    fn mps_rejects_trailing_objsense_sc_si_duplicate_objname_and_bad_indicators() {
        // Trailing garbage after one-line OBJSENSE must be rejected.
        let trailing_sense = "OBJSENSE MAX EXTRA\nROWS\n N OBJ\nENDATA\n";
        assert!(matches!(
            mps::Mps::parse(trailing_sense),
            Err(mps::Error::Malformed { .. })
        ));

        // Duplicate OBJNAME rejected.
        let dup_objname = "OBJNAME\n    A\n    B\nROWS\n N A\n N B\nENDATA\n";
        assert!(matches!(
            mps::Mps::parse(dup_objname),
            Err(mps::Error::Malformed { .. })
        ));

        // OBJNAME naming an E (non-free) row yields no objective rather than falling back to another N row.
        let objname_eq = "OBJNAME\n    EQROW\nROWS\n N FREE1\n E EQROW\nENDATA\n";
        let parsed_eq = mps::Mps::parse(objname_eq).unwrap();
        assert_eq!(parsed_eq.objective(), None);

        // SC and SI bounds rejected in both free and fixed formats.
        for semi in [
            "ROWS\n N OBJ\n L R1\nCOLUMNS\n X1 OBJ 1 R1 1\nBOUNDS\n SC BND X1 5\nENDATA\n",
            "ROWS\n N OBJ\n L R1\nCOLUMNS\n X1 OBJ 1 R1 1\nBOUNDS\n SI BND X1 5\nENDATA\n",
            "ROWS\n N  OBJ\n L  R   1\nCOLUMNS\n    X   1     OBJ                 1.   R   1               1.\nBOUNDS\n SC BND 1     X   1               5.\nENDATA\n",
            "ROWS\n N  OBJ\n L  R   1\nCOLUMNS\n    X   1     OBJ                 1.   R   1               1.\nBOUNDS\n SI BND 1     X   1               5.\nENDATA\n",
        ] {
            assert!(
                matches!(mps::Mps::parse(semi), Err(mps::Error::Unsupported { .. })),
                "expected Unsupported for semi-continuous/semi-integer bound:\n{semi}"
            );
        }

        // Non-numeric value on FR/MI/PL rejected.
        let bad_fr = "ROWS\n N OBJ\nCOLUMNS\n X1 OBJ 1\nBOUNDS\n FR BND X1 abc\nENDATA\n";
        assert!(mps::Mps::parse(bad_fr).is_err());

        // Zero and negative RANGES semantics and infinity overflow rejection.
        let ranges_text = "\
NAME RNG_EDGE
ROWS
 N OBJ
 E E_NEG
 L L_ZERO
 G G_NEG
COLUMNS
 X OBJ 1 E_NEG 1 L_ZERO 1 G_NEG 1
RHS
 RHS E_NEG 5 L_ZERO 4 G_NEG -3
RANGES
 RNG E_NEG -2 L_ZERO 0 G_NEG -7
ENDATA
";
        let rng = mps::Mps::parse(ranges_text).unwrap();
        let raw_rng = mps::to_raw(&rng).unwrap();
        let d = |v: i64| Some(milp_exact::decimal::Decimal::integer(v));
        assert_eq!(raw_rng.rows.first().unwrap().lower, d(3));
        assert_eq!(raw_rng.rows.first().unwrap().upper, d(5));
        assert_eq!(raw_rng.rows.get(1).unwrap().lower, d(4));
        assert_eq!(raw_rng.rows.get(1).unwrap().upper, d(4));
        assert_eq!(raw_rng.rows.get(2).unwrap().lower, d(-3));
        assert_eq!(raw_rng.rows.get(2).unwrap().upper, d(4));

        // Indicator trigger must be 0 or 1; indicator on N row rejected by to_problem.
        let bad_ind_val = "\
ROWS
 N OBJ
 L R1
COLUMNS
 Z OBJ 0 R1 1
INDICATORS
 IF R1 Z 2
ENDATA
";
        assert!(mps::Mps::parse(bad_ind_val).is_err());

        let ind_on_free = "\
ROWS
 N OBJ
 L R1
COLUMNS
 Z R1 1
BOUNDS
 BV BND Z
INDICATORS
 IF OBJ Z 1
ENDATA
";
        let parsed_ind = mps::Mps::parse(ind_on_free).unwrap();
        assert!(matches!(
            mps::to_problem(&parsed_ind),
            Err(mps::MpsProblemError::InvalidIndicator { .. })
        ));

        // Multiple indicators targeting the same row both lower cleanly.
        let multi_ind = "\
ROWS
 N OBJ
 L R1
COLUMNS
 Z1 OBJ 1 R1 0
 Z2 OBJ 1 R1 0
 X  OBJ 1 R1 1
RHS
 RHS R1 3
BOUNDS
 BV BND Z1
 BV BND Z2
 LO BND X 0
 UP BND X 5
INDICATORS
 IF R1 Z1 1
 IF R1 Z2 0
ENDATA
";
        let parsed_multi = mps::Mps::parse(multi_ind).unwrap();
        let prob = mps::to_problem(&parsed_multi).unwrap();
        assert_eq!(prob.constraints().len(), 2);
    }
}

#[cfg(feature = "vipr")]
mod vipr_tests {
    use milp_format::vipr::checker;

    #[test]
    fn vipr_rejects_huge_allocation_counts_without_oom() {
        let var_bomb = "VER 1.0\nVAR 999999999999999";
        assert!(var_bomb.len() <= 32);
        assert!(checker::Checker::new(var_bomb).parse_problem().is_err());
        assert!(matches!(
            checker::Checker::new(var_bomb).check(),
            checker::Verdict::Rejected(_)
        ));

        for bomb in [
            "VER 1.0\nVAR 1 x\nINT 999999999999999",
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 999999999999999 0",
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 0 0\nRTP infeas\nSOL 0\nDER 1\nd0 G 1 0 { lin 999999999999999 } -1",
        ] {
            assert!(
                matches!(
                    checker::Checker::new(bomb).check(),
                    checker::Verdict::Rejected(_)
                ),
                "expected rejection for allocation bomb: {bomb}"
            );
        }
    }

    #[test]
    fn vipr_rejects_malformed_rationals_and_oversized_fractions() {
        let oversized = format!("0.{}", "1".repeat(4097));
        let malformed = [
            "--5",
            "+-1.5",
            "+++3",
            "-+2",
            "--1/2",
            "1/++2",
            "1/0",
            ".",
            "+",
            "-",
            "1_000",
            "1.2.3",
            "1/2/3",
            oversized.as_str(),
        ];

        for literal in malformed {
            let mut tokens = checker::Tokens::new(literal);
            assert!(
                tokens.value().is_err(),
                "expected malformed rational rejection for: {literal}"
            );
        }

        let max_valid = format!("0.{}", "1".repeat(4096));
        for literal in ["-5", "+5", "1.5", ".5", "-1/2", "1/-2", max_valid.as_str()] {
            let mut tokens = checker::Tokens::new(literal);
            assert!(
                tokens.value().is_ok(),
                "expected valid rational acceptance for: {literal}"
            );
        }
    }

    #[test]
    fn vipr_strips_mid_file_percent_comments() {
        let proof = "\
% leading comment
VER 1.0
% comment before VAR
VAR 1
x
  % indented comment before INT
INT 1
0
% comment before OBJ
OBJ min
1 0 1
CON 2 1
B0L G 0 1 0 1
% comment between constraints
R0 G 1 1 0 2
RTP range 1 1
% comment before SOL
SOL 1
point 1 0 1
DER 1
% comment before derived line
D2 G 1 OBJ { rnd 1 1 1/2 } -1
% trailing comment
";
        assert_eq!(
            checker::Checker::new(proof).check(),
            checker::Verdict::Accepted
        );
    }

    #[test]
    fn vipr_rejects_malformed_lin_uns_and_undischarged_asm() {
        let base = "VER 1.0\nVAR 1 x\nINT 1 0\nOBJ min 1 0 1\nCON 2 1\nB0 G 0 1 0 1\nR0 L 1 1 0 1\nRTP infeas\nSOL 0\nDER ";
        let bad_proofs = [
            // `lin` referencing a future line (index 2 on derived line 2).
            format!("{base}1\nd0 G 1 0 1 0 {{ lin 1 2 1 }} -1"),
            // `lin` referencing the same line twice.
            format!("{base}1\nd0 G 1 0 2 0 {{ lin 2 0 1 0 1 }} -1"),
            // `lin` with conflicting multiplier signs on G and L constraints.
            format!("{base}1\nd0 G 0 0 {{ lin 2 0 1 1 1 }} -1"),
            // `uns` whose assumptions are not opposite senses.
            format!(
                "{base}5\na0 G 0 1 0 1 {{ asm }} -1\na1 G 1 1 0 1 {{ asm }} -1\nd0 G 1 0 {{ lin 1 2 1 }} -1\nd1 G 1 0 {{ lin 1 3 1 }} -1\nd2 G 1 0 {{ uns 4 2 5 3 }} -1"
            ),
            // `uns` with a gap larger than 1 between integer disjunction bounds.
            format!(
                "{base}5\na0 L 0 1 0 1 {{ asm }} -1\na1 G 2 1 0 1 {{ asm }} -1\nd0 G 1 0 {{ lin 1 2 1 }} -1\nd1 G 1 0 {{ lin 1 3 1 }} -1\nd2 G 1 0 {{ uns 4 2 5 3 }} -1"
            ),
            // `asm` left undischarged at the final claim.
            format!("{base}1\na0 G 1 0 {{ asm }} -1"),
        ];

        for proof in bad_proofs {
            assert!(
                matches!(
                    checker::Checker::new(&proof).check(),
                    checker::Verdict::Rejected(_)
                ),
                "expected rejection for malformed proof:\n{proof}"
            );
        }
    }

    #[test]
    fn vipr_rejects_malformed_asm_clause_and_trailing_tokens() {
        let base =
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 1 0\nC0 G 1 0\nRTP infeas\nSOL 0\nDER 1\n";
        let malformed = [
            // Unexpected token inside `{ asm ... }`.
            format!("{base}a0 G 1 0 {{ asm 0 }} -1"),
            // Missing closing brace on reason.
            format!("{base}d0 G 1 0 {{ lin 1 0 1 -1"),
            // Trailing text after the declared DER count.
            format!("{base}d0 G 1 0 {{ lin 1 0 1 }} -1 extra"),
        ];

        for proof in malformed {
            assert!(
                matches!(
                    checker::Checker::new(&proof).check(),
                    checker::Verdict::Rejected(_)
                ),
                "expected rejection for malformed proof:\n{proof}"
            );
        }
    }

    #[test]
    fn vipr_rejects_non_assumption_uns_bad_lifetimes_oob_lin_and_non_integer_disjunction() {
        let base = "VER 1.0\nVAR 1 x\nINT 1 0\nOBJ min 1 0 1\nCON 2 1\nB0 L 0 1 0 1\nR0 G 1 1 0 1\nRTP infeas\nSOL 0\nDER ";
        let bad_proofs = [
            // `uns` referencing axiom lines (0 and 1) instead of `asm` lines.
            format!(
                "{base}3\nd0 G 1 0 {{ lin 1 0 0 }} -1\nd1 G 1 0 {{ lin 1 1 0 }} -1\nd2 G 1 0 {{ uns 2 0 3 1 }} -1"
            ),
            // `uns` referencing derived `lin` lines instead of `asm` lines.
            format!(
                "{base}5\nd0 L 0 1 0 1 {{ lin 1 0 1 }} -1\nd1 G 1 1 0 1 {{ lin 1 1 1 }} -1\nd2 G 1 0 {{ lin 1 2 0 }} -1\nd3 G 1 0 {{ lin 1 3 0 }} -1\nd4 G 1 0 {{ uns 4 2 5 3 }} -1"
            ),
            // Invalid lifetime < -1.
            format!("{base}1\nd0 G 1 0 {{ lin 1 0 0 }} -2"),
            // Negative line index in `lin`.
            format!("{base}1\nd0 G 1 0 {{ lin 1 -1 1 }} -1"),
            // Out-of-bounds line index in `lin`.
            format!("{base}1\nd0 G 1 0 {{ lin 1 99 1 }} -1"),
            // Duplicate assumption reference in `lin`.
            format!(
                "{base}2\na0 G 0 1 0 1 {{ asm }} -1\nd0 G 0 1 0 2 {{ lin 2 2 1 2 1 }} -1"
            ),
            // Non-integer disjunction in `uns` (1/2 and 3/2).
            format!(
                "{base}5\na0 L 1/2 1 0 1 {{ asm }} -1\na1 G 3/2 1 0 1 {{ asm }} -1\nd0 G 1 0 {{ lin 1 2 1 }} -1\nd1 G 1 0 {{ lin 1 3 1 }} -1\nd2 G 1 0 {{ uns 4 2 5 3 }} -1"
            ),
            // Duplicate variable index in SOL.
            "VER 1.0\nVAR 1 x\nINT 1 0\nOBJ min 1 0 1\nCON 1 0\nC0 G 0 1 0 1\nRTP range 0 0\nSOL 1\np 2 0 1 0 1\nDER 1\nd0 G 0 1 0 1 { lin 1 0 1 } -1".to_owned(),
            // Duplicate variable index in OBJ.
            "VER 1.0\nVAR 1 x\nINT 1 0\nOBJ min 2 0 1 0 2\nCON 0 0\nRTP range 0 0\nSOL 0\nDER 0".to_owned(),
        ];

        for proof in bad_proofs {
            assert!(
                matches!(
                    checker::Checker::new(&proof).check(),
                    checker::Verdict::Rejected(_)
                ),
                "expected rejection for:\n{proof}"
            );
        }

        // Huge exact rational weights cancel cleanly without overflow to prove infeasibility.
        let big = format!("1{}", "0".repeat(120));
        let huge_proof = format!(
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 2 0\nC0 G 1 1 0 1\nC1 L 0 1 0 1\nRTP infeas\nSOL 0\nDER 1\nd0 G {big}/3 0 {{ lin 2 0 {big}/3 1 -{big}/3 }} -1"
        );
        assert_eq!(
            checker::Checker::new(&huge_proof).check(),
            checker::Verdict::Accepted
        );
    }
}
