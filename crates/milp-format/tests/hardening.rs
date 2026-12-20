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

#[cfg(feature = "vipr")]
mod vipr_tests {
    use milp_format::vipr::checker::{Checker, Tokens, Verdict};

    #[test]
    fn vipr_rejects_huge_allocation_counts_without_oom() {
        let var_bomb = "VER 1.0\nVAR 999999999999999";
        assert!(var_bomb.len() <= 32);
        assert!(Checker::new(var_bomb).parse_problem().is_err());
        assert!(matches!(
            Checker::new(var_bomb).check(),
            Verdict::Rejected(_)
        ));

        for bomb in [
            "VER 1.0\nVAR 1 x\nINT 999999999999999",
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 999999999999999 0",
            "VER 1.0\nVAR 1 x\nINT 0\nOBJ min 0\nCON 0 0\nRTP infeas\nSOL 0\nDER 1\nd0 G 1 0 { lin 999999999999999 } -1",
        ] {
            assert!(
                matches!(Checker::new(bomb).check(), Verdict::Rejected(_)),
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
            let mut tokens = Tokens::new(literal);
            assert!(
                tokens.value().is_err(),
                "expected malformed rational rejection for: {literal}"
            );
        }

        let max_valid = format!("0.{}", "1".repeat(4096));
        for literal in ["-5", "+5", "1.5", ".5", "-1/2", "1/-2", max_valid.as_str()] {
            let mut tokens = Tokens::new(literal);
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
        assert_eq!(Checker::new(proof).check(), Verdict::Accepted);
    }
}
