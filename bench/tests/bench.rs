//! Integration tests for `milp-bench`: `Digest`, `Emps`, `reference`, `catalog`, `Ledger`,
//! `Diff`, `Gate`, `lp::Instance`, and `Cli`.

use std::collections::BTreeSet;

use clap::Parser as _;
use milp_bench::catalog::{self, MiplibClass, NetlibGroup, Selector};
use milp_bench::cli::{Cli, CompareMode};
use milp_bench::diff::{Gate, Violation};
use milp_bench::digest::Digest;
use milp_bench::emps::Emps;
use milp_bench::ledger::{
    CheckLevel, Ledger, Row, RowIdentity, RowOutcome, RowStats, Shape, Status, SuiteTag, Verdict,
};
use milp_bench::lp::{Instance, SolveSpec, VerifiedOutcome};
use milp_bench::netlib_gen::NetlibGen;
use milp_bench::reference::{
    BoundViolation, ClaimKind, KochCheck, KochOptimum, MiplibBound, MiplibVerdict, NetlibRef,
    Scientific,
};
use milp_core::domain::ObjSense;
use milp_exact::Rational;
use milp_format::mps::{ReadOptions, read_str};
use milp_lp::Policy;

const SAMPLE_OPT_MPS: &str = "\
NAME          SAMPLE_OPT
ROWS
 N  OBJ
 L  R1
 L  R2
COLUMNS
    X1        OBJ       -1
    X1        R1         2
    X1        R2         1
    X2        OBJ       -1
    X2        R1         1
    X2        R2         2
RHS
    RHS1      OBJ        5
    RHS1      R1         4
    RHS1      R2         4
ENDATA
";

const SAMPLE_INFEAS_MPS: &str = "\
NAME          SAMPLE_INFEAS
ROWS
 N  OBJ
 L  R1
 G  R2
COLUMNS
    X1        OBJ        1
    X1        R1         1
    X1        R2         1
RHS
    RHS1      R1         1
    RHS1      R2         2
ENDATA
";

const SAMPLE_UNBOUNDED_MPS: &str = "\
NAME          SAMPLE_UNBD
ROWS
 N  OBJ
 G  R1
COLUMNS
    X1        OBJ       -1
    X1        R1         1
RHS
    RHS1      R1         1
ENDATA
";

fn make_row(
    suite: SuiteTag,
    instance: &str,
    status: Status,
    verdict: Verdict,
    vals: (&str, &str),
    work: u64,
) -> Row {
    let (objective, bound) = vals;
    Row {
        id: RowIdentity {
            suite,
            instance: instance.to_owned(),
            group: "-".to_owned(),
        },
        shape: Shape {
            rows: 10,
            cols: 10,
            nnz: Some(20),
            max_col_nnz: Some(4),
        },
        outcome: RowOutcome {
            status,
            verdict,
            check: if matches!(verdict, Verdict::Exact | Verdict::Pass) {
                CheckLevel::Exact
            } else {
                CheckLevel::None
            },
            objective: objective.to_owned(),
            bound: bound.to_owned(),
            published: "-".to_owned(),
            detail: "-".to_owned(),
        },
        stats: RowStats {
            work,
            iters: 12,
            refactors: 2,
            exact_solves: 1,
            nodes: 0,
        },
    }
}

#[expect(clippy::expect_used, reason = "test fixture builder")]
fn synthetic_emps() -> String {
    const DIGITS: &[u8; 92] = b"!\"#$%&'()*+,-./0123456789;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~";
    let checksum_of = |lines: &[&str]| -> String {
        let mut out = String::from(" ");
        for line in lines {
            let total = line.bytes().fold(0_u32, |acc, byte| {
                let code = (0_u32..)
                    .zip(DIGITS.iter())
                    .find_map(|(i, &d)| (d == byte).then_some(i))
                    .unwrap_or(92);
                if acc & 1 == 1 {
                    (acc >> 1) + code + 16_384
                } else {
                    (acc >> 1) + code
                }
            });
            out.push(char::from(
                DIGITS
                    .get(usize::try_from(total % 92).expect("mod 92 fits"))
                    .copied()
                    .expect("in bounds"),
            ));
        }
        out
    };
    let short_idx =
        |idx: usize| -> char { char::from(DIGITS.get(23 + idx).copied().expect("short idx")) };
    let small_pos = |val: usize| -> char {
        char::from(DIGITS.get(46 + 11 + 6 + val).copied().expect("small pos"))
    };
    let col_hdr = format!("{}X1", short_idx(0));
    let col_entry = format!("{}{}", short_idx(2), small_pos(1));
    let rhs_hdr = format!("{}RHS1", short_idx(0));
    let rhs_entry = format!("{}{}", short_idx(2), small_pos(2));
    let mut body = vec![
        "NAME          MINI",
        "2 1 0 1 1 1 0 0",
        "0 0 0",
        "NOBJ",
        "LR1",
        &col_hdr,
        &col_entry,
        &rhs_hdr,
        &rhs_entry,
    ];
    let chk = checksum_of(body.get(3..).expect("body lines"));
    body.push(&chk);
    body.join("\n")
}

#[test]
fn digest_round_trips_and_verifies() {
    let d = Digest::of(b"milp-bench");
    let text = d.to_string();
    assert_eq!(text.len(), 64);
    assert_eq!(Digest::parse(&text), d);
    assert!(d.matches(b"milp-bench"));
    assert!(!d.matches(b"other"));
    d.verify("sample", b"milp-bench");
}

#[test]
#[should_panic(expected = "invalid SHA-256 digest")]
fn digest_rejects_short_hex() {
    assert_eq!(Digest::parse("abcd").to_string(), "");
}

#[test]
#[should_panic(expected = "invalid hex digit")]
fn digest_rejects_non_hex() {
    assert_eq!(Digest::parse(&"z".repeat(64)).to_string(), "");
}

#[test]
fn catalogs_validate_and_filter_by_intrinsic_attributes() {
    let netlib = catalog::Netlib::load_default();
    assert_eq!(netlib.items().len(), 143);
    assert_eq!(netlib.select(&Selector::parse(Some("netlib"))).len(), 98);
    assert_eq!(
        netlib.select(&Selector::parse(Some("kennington"))).len(),
        16
    );
    assert_eq!(netlib.select(&Selector::parse(Some("infeas"))).len(), 29);
    assert_eq!(netlib.select(&Selector::parse(Some("inf"))).len(), 29);
    assert_eq!(netlib.find("afiro").group, NetlibGroup::Netlib);
    assert_eq!(netlib.find("itest2").group, NetlibGroup::Infeas);
    let unique_netlib: BTreeSet<&str> = netlib.items().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(unique_netlib.len(), 143);

    let miplib = catalog::Miplib::load_default();
    assert_eq!(miplib.items().len(), 240);
    let mut class_sum = 0_usize;
    for class in [
        MiplibClass::Boxing,
        MiplibClass::Core,
        MiplibClass::Free,
        MiplibClass::Large,
        MiplibClass::Mixed,
        MiplibClass::Scaling,
    ] {
        let count = miplib.select(&Selector::parse(Some(class.as_str()))).len();
        assert!(count > 0, "expected non-empty class {class}");
        class_sum += count;
    }
    assert_eq!(class_sum, 240);
    assert_eq!(miplib.select(&Selector::parse(Some("opt"))).len(), 232);
    assert_eq!(miplib.select(&Selector::parse(Some("inf"))).len(), 7);
    assert_eq!(miplib.select(&Selector::parse(Some("best"))).len(), 1);
    let unique_names: BTreeSet<&str> = miplib.items().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(unique_names.len(), 240);
}

#[test]
#[should_panic(expected = "unknown instance")]
fn netlib_find_panics_on_unknown() {
    assert_eq!(
        catalog::Netlib::load_default().find("does-not-exist").name,
        ""
    );
}

#[test]
fn emps_expands_valid_archive() {
    let mps = Emps::expand(&synthetic_emps());
    let parsed = read_str(&mps, ReadOptions::default()).expect("expanded MPS parses");
    assert_eq!(parsed.cols.len(), 1);
    assert_eq!(parsed.rows.len(), 1);
    assert_eq!(parsed.objectives.len(), 1);
}

#[test]
#[should_panic(expected = "no NAME line")]
fn emps_rejects_missing_name() {
    drop(Emps::expand("ROWS\n N OBJ\n"));
}

#[test]
#[should_panic(expected = "checksum mismatch")]
fn emps_rejects_bad_checksum() {
    let doc = synthetic_emps();
    drop(Emps::expand(doc.get(..doc.len() - 1).expect("non-empty")));
}

#[test]
#[should_panic(expected = "more than one problem")]
fn emps_rejects_duplicate_name() {
    let dup = format!("{}\nNAME          SECOND\n", synthetic_emps());
    drop(Emps::expand(&dup));
}

#[test]
fn reference_types_check_and_format_exactly() {
    let afiro = KochOptimum::parse("-0.46475314285714285714285714285714e3");
    let exact_afiro = Rational::new(-406_659, 875).expect("valid rational");
    assert!(matches!(afiro.check(&exact_afiro), KochCheck::Exact { digits } if digits >= 30));
    assert!(afiro.permits_bound(ObjSense::Minimize, &exact_afiro));
    assert!(!afiro.permits_bound(ObjSense::Minimize, &(&exact_afiro + Rational::from(1_i64))));
    let off = exact_afiro + Rational::new(1, 10_i128.pow(25)).expect("valid");
    assert!(matches!(afiro.check(&off), KochCheck::Wrong { .. }));

    let short = KochOptimum::parse("123.5");
    assert!(matches!(
        short.check(&Rational::new(247, 2).expect("valid")),
        KochCheck::Exact { .. }
    ));
    assert!(matches!(
        short.check(
            &(Rational::new(247, 2).expect("valid") + Rational::new(1, 10_000_000).expect("valid"))
        ),
        KochCheck::Wrong { .. }
    ));

    let fv47 = KochOptimum::parse("0.55018458882867447945812325883916e4");
    assert_eq!(Scientific::new(fv47.value(), 8).to_string(), "0.55018458e4");

    let r = Rational::from;
    let best_100 = MiplibBound::parse("best", Some("100"));
    let opt_100 = MiplibBound::parse("opt", Some("100"));
    assert_eq!(
        best_100.judge(
            ObjSense::Minimize,
            ClaimKind::Optimal,
            Some(&r(90)),
            Some(&r(90))
        ),
        MiplibVerdict::Pass
    );
    assert!(matches!(
        best_100.judge(
            ObjSense::Minimize,
            ClaimKind::Optimal,
            Some(&r(110)),
            Some(&r(110))
        ),
        MiplibVerdict::Wrong(BoundViolation::BoundExceedsPublished { .. })
    ));
    assert_eq!(
        best_100.judge(
            ObjSense::Maximize,
            ClaimKind::Optimal,
            Some(&r(110)),
            Some(&r(110))
        ),
        MiplibVerdict::Pass
    );
    assert!(matches!(
        opt_100.judge(
            ObjSense::Minimize,
            ClaimKind::Optimal,
            Some(&r(90)),
            Some(&r(90))
        ),
        MiplibVerdict::Wrong(BoundViolation::OptimumDisagrees { .. })
    ));
    assert_eq!(
        MiplibBound::Infeasible.judge(ObjSense::Minimize, ClaimKind::Infeasible, None, None),
        MiplibVerdict::Pass
    );
    assert_eq!(
        MiplibBound::Unbounded.judge(ObjSense::Minimize, ClaimKind::Unbounded, None, None),
        MiplibVerdict::Pass
    );
    assert_eq!(
        MiplibBound::Unknown.judge(ObjSense::Minimize, ClaimKind::DualInfeasible, None, None),
        MiplibVerdict::Open
    );
}

#[test]
fn netlib_reference_scores_infeasible_outcomes() {
    let inf_ref = NetlibRef::parse("inf");
    assert_eq!(inf_ref.printed(), "inf");
    assert_eq!(inf_ref.status_tag(), "inf");
    assert!(inf_ref.optimum().is_none());

    let opt_ref = NetlibRef::parse("12.5");
    assert_eq!(opt_ref.status_tag(), "opt");
    assert!(opt_ref.optimum().is_some());

    let exact_inf = VerifiedOutcome::Infeasible {
        margin: Rational::ONE,
    }
    .score(ObjSense::Minimize, Some(&inf_ref));
    assert_eq!(exact_inf.status, Status::Infeasible);
    assert_eq!(exact_inf.verdict, Verdict::Exact);
    assert_eq!(exact_inf.check, CheckLevel::Exact);

    let wrong_opt = VerifiedOutcome::Optimal {
        objective: Rational::ZERO,
        objective_without_offset: Rational::ZERO,
        dual_bound: Rational::ZERO,
    }
    .score(ObjSense::Minimize, Some(&inf_ref));
    assert_eq!(wrong_opt.verdict, Verdict::Wrong);

    let wrong_unbd = VerifiedOutcome::Unbounded {
        rate: Rational::from(-1_i64),
    }
    .score(ObjSense::Minimize, Some(&inf_ref));
    assert_eq!(wrong_unbd.verdict, Verdict::Wrong);

    let stopped = VerifiedOutcome::Stopped {
        kind: milp_core::clock::StopKind::WorkStop,
        dual_bound: None,
        dual_bound_without_offset: None,
    }
    .score(ObjSense::Minimize, Some(&inf_ref));
    assert_eq!(stopped.verdict, Verdict::Unsolved);
}

#[test]
fn netlib_generators_expand_synthetic_inputs() {
    let qap3 = "\
3
0,1,2
3,0,4
5,6,0
";
    let qap_mps = NetlibGen::expand_qap(qap3);
    let qap_raw = read_str(&qap_mps, ReadOptions::default()).expect("qap3 MPS parses");
    assert_eq!(qap_raw.rows.len(), 2 * 3 + 2 * 2 * 9);
    assert_eq!(qap_raw.cols.len(), 9 + 3 * 3 * 2);

    let truss_shar = "\
sed >numfrnds.dat <<'//GO.SYSIN DD numfrnds.dat' 's/^-//'
-1
//GO.SYSIN DD numfrnds.dat
sed >nodepos.dat <<'//GO.SYSIN DD nodepos.dat' 's/^-//'
-  0.00D+00  0.00D+00
-  0.10D+02  0.00D+00
-  0.00D+00  0.10D+02
//GO.SYSIN DD nodepos.dat
sed >loads.dat <<'//GO.SYSIN DD loads.dat' 's/^-//'
-  1.000D+00
-  0.000D+00
//GO.SYSIN DD loads.dat
";
    let truss_mps = NetlibGen::expand_truss(truss_shar);
    let truss_raw = read_str(&truss_mps, ReadOptions::default()).expect("truss MPS parses");
    assert_eq!(truss_raw.rows.len(), 2);
    assert_eq!(truss_raw.cols.len(), 4);

    let core_emps = synthetic_emps();
    let core_prefixed: String = core_emps.lines().fold(String::new(), |mut acc, l| {
        acc.push('-');
        acc.push_str(l);
        acc.push('\n');
        acc
    });
    let stocfor_shar = format!(
        "\
sed >core.mpc <<'//GO.SYSIN DD core.mpc' 's/^-//'
{core_prefixed}//GO.SYSIN DD core.mpc
sed >time7.frs <<'//GO.SYSIN DD time7.frs' 's/^-//'
-TIME          MINI
-PERIODS
-    X1        OBJ                      PERIOD1
-ENDATA
//GO.SYSIN DD time7.frs
sed >stoch3.frs <<'//GO.SYSIN DD stoch3.frs' 's/^-//'
-STOCH         MINI
-BLOCKS        DISCRETE
-ENDATA
//GO.SYSIN DD stoch3.frs
"
    );
    let stocfor_mps = NetlibGen::expand_stocfor3(&stocfor_shar);
    let stocfor_raw = read_str(&stocfor_mps, ReadOptions::default()).expect("stocfor MPS parses");
    assert_eq!(stocfor_raw.rows.len(), 1);
    assert_eq!(stocfor_raw.cols.len(), 1);
}

#[test]
#[should_panic(expected = "invalid MIPLIB reference")]
fn miplib_bound_rejects_bad_status() {
    drop(MiplibBound::parse("bad", None));
}

#[test]
fn prepared_lp_verifies_compares_and_checks_determinism() {
    let spec = SolveSpec::new();
    let opt = Instance::from_mps_str(SAMPLE_OPT_MPS);
    let sample = opt.check_determinism("sample_opt", &spec, 3);
    match sample.verified {
        VerifiedOutcome::Optimal {
            objective,
            objective_without_offset,
            dual_bound,
        } => {
            assert_eq!(objective, Rational::new(-23, 3).expect("valid"));
            assert_eq!(
                objective_without_offset,
                Rational::new(-8, 3).expect("valid")
            );
            assert_eq!(dual_bound, objective);
        }
        other @ (VerifiedOutcome::Infeasible { .. }
        | VerifiedOutcome::Unbounded { .. }
        | VerifiedOutcome::DualInfeasible
        | VerifiedOutcome::Stopped { .. }) => panic!("expected Optimal, got {other:?}"),
    }

    let base_policy = Policy::new();
    for mode in [
        CompareMode::Barrier,
        CompareMode::PrimalDual,
        CompareMode::Presolve,
        CompareMode::Scaling,
    ] {
        let (left, right) = mode.arms(base_policy);
        let cmp = opt.compare("sample_opt", left, right, &spec);
        assert!(cmp.left.verified.agrees_with(&cmp.right.verified));
    }

    let inf = Instance::from_mps_str(SAMPLE_INFEAS_MPS);
    assert!(matches!(
        inf.solve_verified(&spec).verified,
        VerifiedOutcome::Infeasible { .. }
    ));

    let unbd = Instance::from_mps_str(SAMPLE_UNBOUNDED_MPS);
    assert!(matches!(
        unbd.solve_verified(&spec).verified,
        VerifiedOutcome::Unbounded { .. }
    ));
}

#[test]
#[should_panic(expected = "--runs must be at least 2")]
fn determinism_rejects_single_run() {
    drop(Instance::from_mps_str(SAMPLE_OPT_MPS).check_determinism("opt", &SolveSpec::new(), 1));
}

#[test]
fn ledger_round_trip_diff_and_typed_gates() {
    let r1 = make_row(
        SuiteTag::Netlib,
        "afiro",
        Status::Optimal,
        Verdict::Exact,
        ("-0.464e3", "-0.464e3"),
        1_000,
    );
    let line = r1.to_tsv_line();
    let parsed = Row::parse_tsv_line("test.tsv", 1, &line);
    assert_eq!(parsed, r1);

    let ledger = Ledger::new(vec![r1]);
    let same = ledger.diff(&ledger);
    Gate::Netlib.assert(&same);
    assert!((same.geomean_work_ratio - 1.0).abs() < 1e-12);

    let lost = Ledger::new(vec![make_row(
        SuiteTag::Netlib,
        "afiro",
        Status::Stopped,
        Verdict::Unsolved,
        ("-", "-"),
        2_000,
    )]);
    let violations = Gate::Netlib.violations(&ledger.diff(&lost));
    assert!(
        violations
            .iter()
            .any(|v| matches!(v, Violation::LostExact { .. }))
    );

    let m_base = Ledger::new(vec![
        make_row(
            SuiteTag::Miplib,
            "a",
            Status::Stopped,
            Verdict::Open,
            ("10", "5"),
            500,
        ),
        make_row(
            SuiteTag::Miplib,
            "b",
            Status::Stopped,
            Verdict::Open,
            ("20", "8"),
            500,
        ),
    ]);
    let m_drop = Ledger::new(vec![
        make_row(
            SuiteTag::Miplib,
            "a",
            Status::Stopped,
            Verdict::Open,
            ("-", "5"),
            500,
        ),
        make_row(
            SuiteTag::Miplib,
            "b",
            Status::Stopped,
            Verdict::Open,
            ("20", "8"),
            500,
        ),
    ]);
    let m_diff = m_base.diff(&m_drop);
    assert!(matches!(
        Gate::Miplib { max_inc_drop: 0 }
            .violations(&m_diff)
            .as_slice(),
        [Violation::IncumbentDropped {
            base: 2,
            cand: 1,
            allowed: 0
        }]
    ));
    assert!(
        Gate::Miplib { max_inc_drop: 1 }
            .violations(&m_diff)
            .is_empty()
    );
}

#[test]
fn cli_parses_all_subcommands_without_panels() {
    assert!(
        Cli::try_parse_from([
            "milp-bench",
            "fetch",
            "--suite",
            "netlib",
            "--only",
            "kennington"
        ])
        .is_ok()
    );
    assert!(
        Cli::try_parse_from(["milp-bench", "fetch", "--suite", "miplib", "--only", "core"]).is_ok()
    );
    assert!(
        Cli::try_parse_from(["milp-bench", "run", "--suite", "netlib", "--workers", "2"]).is_ok()
    );
    assert!(Cli::try_parse_from(["milp-bench", "run", "--suite", "files", "a.mps"]).is_ok());
    assert!(Cli::try_parse_from(["milp-bench", "diff", "a.tsv", "b.tsv", "--gate-netlib"]).is_ok());
    assert!(Cli::try_parse_from(["milp-bench", "diff", "a.tsv", "b.tsv", "--gate-panel"]).is_err());
    assert!(
        Cli::try_parse_from([
            "milp-bench",
            "compare",
            "--suite",
            "netlib",
            "afiro",
            "--mode",
            "scaling"
        ])
        .is_ok()
    );
    assert!(
        Cli::try_parse_from([
            "milp-bench",
            "determinism",
            "--suite",
            "netlib",
            "afiro",
            "--runs",
            "3"
        ])
        .is_ok()
    );
}

#[test]
#[should_panic(expected = "MIPLIB 2017 solving is not yet available")]
fn cli_run_miplib_panics_cleanly() {
    Cli::try_parse_from(["milp-bench", "run", "--suite", "miplib"])
        .expect("parse miplib run")
        .run();
}
