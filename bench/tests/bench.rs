#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn bench_bin() -> &'static str {
    env!("CARGO_BIN_EXE_milp-bench")
}

fn temp_dir(tag: &str) -> PathBuf {
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "milp-bench-test-{}-{}-{seq}",
        std::process::id(),
        tag
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_bench_cli(args: &[&str]) -> std::process::Output {
    Command::new(bench_bin()).args(args).output().unwrap()
}

#[test]
fn help_and_argument_validation_work_cleanly() {
    let root = run_bench_cli(&["--help"]);
    assert!(root.status.success());
    let stdout = String::from_utf8(root.stdout).unwrap();
    assert!(stdout.contains("fetch"));
    assert!(stdout.contains("run"));
    assert!(stdout.contains("diff"));

    let bad_perm = run_bench_cli(&["run", "--suite", "miplib", "--permutations", "0"]);
    assert!(!bad_perm.status.success());

    let bad_threads = run_bench_cli(&["run", "--suite", "miplib", "--threads", "0"]);
    assert!(!bad_threads.status.success());

    let conflict_budget = run_bench_cli(&[
        "run",
        "--suite",
        "multilevel",
        "--budget",
        "1",
        "--raw-work-limit",
        "500000",
    ]);
    assert!(!conflict_budget.status.success());

    let zero_raw = run_bench_cli(&["run", "--suite", "multilevel", "--raw-work-limit", "0"]);
    assert!(!zero_raw.status.success());
}

#[test]
fn multilevel_run_cli_and_low_budget_diff_gate_work_end_to_end() {
    let dir = temp_dir("multilevel");
    let out_tsv = dir.join("ml.tsv");
    let run_res = run_bench_cli(&[
        "run",
        "--suite",
        "multilevel",
        "--only",
        "bap_01_disjoint_4l,cond_card_cover_30x15,wide_sparse_assign_200",
        "--raw-work-limit",
        "100000",
        "--workers",
        "1",
        "--threads",
        "1",
        "--out",
        out_tsv.to_str().unwrap(),
    ]);
    assert!(
        run_res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_res.stderr)
    );
    let content = fs::read_to_string(&out_tsv).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 4);
    for (idx, expected_name) in [
        "bap_01_disjoint_4l",
        "cond_card_cover_30x15",
        "wide_sparse_assign_200",
    ]
    .into_iter()
    .enumerate()
    {
        let parsed =
            milp_bench::BenchRow::parse_tsv_line(lines.get(idx + 1).unwrap(), idx + 2).unwrap();
        assert_eq!(parsed.id.suite, "multilevel");
        assert_eq!(parsed.id.instance, expected_name);
        assert!(!parsed.is_wrong());
        assert_eq!(parsed.to_tsv_line(), *lines.get(idx + 1).unwrap());
        let trail = &parsed.anytime.incumbent_trail;
        assert_eq!(
            parsed.anytime.has_incumbent,
            trail.final_inc_source.is_some(),
            "{expected_name}"
        );
        if parsed.anytime.has_incumbent {
            assert!(trail.first_inc_source.is_some());
            assert!(trail.first_inc_work.is_some_and(|w| w <= parsed.stats.work));
            assert!(
                [
                    "pre_lp",
                    "root_lp",
                    "root_cuts",
                    "root_heuristics",
                    "tree",
                    "sub_mip"
                ]
                .contains(&trail.first_inc_stage.as_deref().unwrap())
            );
        }
    }
    let header = lines.first().unwrap();
    assert!(header.ends_with(
        "final_inc_source\tgap_integral\tprimal_integral\ttree_progress_final\ttree_estimate_error\tnnz\tmax_col_nnz"
    ));
    let fields_31: Vec<&str> = lines.get(1).unwrap().split('\t').collect();
    assert_eq!(fields_31.len(), 31);
    let parsed_31 = milp_bench::BenchRow::parse_tsv_line(lines.get(1).unwrap(), 2).unwrap();
    assert!(parsed_31.id.nnz.is_some_and(|n| n > 0));
    assert!(parsed_31.id.max_col_nnz.is_some_and(|m| m > 0));
    let legacy: Vec<&str> = lines.get(1).unwrap().split('\t').take(21).collect();
    let legacy_row = milp_bench::BenchRow::parse_tsv_line(&legacy.join("\t"), 2).unwrap();
    assert_eq!(legacy_row.anytime.incumbent_trail.first_inc_source, None);
    let pre_integral: Vec<&str> = lines.get(1).unwrap().split('\t').take(25).collect();
    let pre_row = milp_bench::BenchRow::parse_tsv_line(&pre_integral.join("\t"), 2).unwrap();
    assert_eq!(pre_row.anytime.gap_integral, None);
    let odd: Vec<&str> = lines.get(1).unwrap().split('\t').take(26).collect();
    assert!(milp_bench::BenchRow::parse_tsv_line(&odd.join("\t"), 2).is_err());
    let pre_tree: Vec<&str> = lines.get(1).unwrap().split('\t').take(27).collect();
    let pre_tree_row = milp_bench::BenchRow::parse_tsv_line(&pre_tree.join("\t"), 2).unwrap();
    assert_eq!(pre_tree_row.anytime.tree_progress_final, None);
    let odd_tree: Vec<&str> = lines.get(1).unwrap().split('\t').take(28).collect();
    assert!(milp_bench::BenchRow::parse_tsv_line(&odd_tree.join("\t"), 2).is_err());
    let legacy_29: Vec<&str> = lines.get(1).unwrap().split('\t').take(29).collect();
    let legacy_29_row = milp_bench::BenchRow::parse_tsv_line(&legacy_29.join("\t"), 2).unwrap();
    assert_eq!(legacy_29_row.id.nnz, None);
    assert_eq!(legacy_29_row.id.max_col_nnz, None);
    let odd_sparsity: Vec<&str> = lines.get(1).unwrap().split('\t').take(30).collect();
    assert!(milp_bench::BenchRow::parse_tsv_line(&odd_sparsity.join("\t"), 2).is_err());

    let self_diff = run_bench_cli(&[
        "diff",
        out_tsv.to_str().unwrap(),
        out_tsv.to_str().unwrap(),
        "--gate-low-budget",
    ]);
    assert!(self_diff.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn canary_suite_phases_out_and_settings_json_work_end_to_end() {
    let dir = temp_dir("canary");
    let out_tsv = dir.join("canary.tsv");
    let phases_tsv = dir.join("phases.tsv");
    let settings_json = dir.join("settings.json");
    fs::write(
        &settings_json,
        r#"{"effort": "standard", "seed": 7, "presolve": "enabled"}"#,
    )
    .unwrap();

    let res = run_bench_cli(&[
        "run",
        "--suite",
        "canary",
        "--only",
        "bap_01_disjoint_4l,sbs_01_pack_2l",
        "--raw-work-limit",
        "100000",
        "--settings",
        settings_json.to_str().unwrap(),
        "--out",
        out_tsv.to_str().unwrap(),
        "--phases-out",
        phases_tsv.to_str().unwrap(),
    ]);
    assert!(
        res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let rows = milp_bench::diff::read_tsv(&out_tsv).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.id.suite == "canary"));
    assert!(rows.iter().all(|r| !r.is_wrong()));

    let phases = fs::read_to_string(&phases_tsv).unwrap();
    let phase_lines: Vec<&str> = phases.lines().collect();
    assert_eq!(phase_lines.len(), 3);
    let phase_cols: Vec<&str> = phase_lines.first().unwrap().split('\t').collect();
    assert_eq!(phase_cols.len(), 35);
    let unique_cols: std::collections::BTreeSet<&str> = phase_cols.iter().copied().collect();
    assert_eq!(
        unique_cols.len(),
        phase_cols.len(),
        "duplicate columns in phases TSV header: {:?}",
        phase_lines.first()
    );
    assert_eq!(
        phase_cols.iter().filter(|&&c| c == "relax_lp_raw").count(),
        1
    );
    assert_eq!(
        phase_cols.iter().filter(|&&c| c == "node_lp_raw").count(),
        1
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn netlib_runner_supports_equilibrated_and_none_scaling_modes() {
    let dir = temp_dir("scale_modes");
    let mps_text = "\
NAME          SMALL_SCALE
OBJSENSE
    MIN
ROWS
 N  OBJ
 G  R1
 G  R2
COLUMNS
    X1        OBJ                  3   R1                   2
    X1        R2                   1
    X2        OBJ                  2   R1                   1
    X2        R2                   2
RHS
    RHS1      R1                   4   R2                   5
ENDATA
";
    fs::write(dir.join("small_scale.mps"), mps_text).unwrap();
    let digest = milp_bench::manifest::sha256_hex(mps_text.as_bytes());
    let entry = milp_bench::manifest::NetlibEntry {
        name: "small_scale".to_owned(),
        group: "netlib".to_owned(),
        url: String::new(),
        sha256_fetched: digest.clone(),
        sha256_mps: digest,
        published_value: Some("7".to_owned()),
    };

    for scale_mode in [
        milp_bench::ScaleMode::Equilibrated,
        milp_bench::ScaleMode::None,
    ] {
        let row = milp_bench::netlib::run_instance(
            &entry,
            &dir,
            (scale_mode, milp_bench::MethodMode::Dual),
            None,
            None,
        );
        assert_eq!(row.outcome.status, "optimal", "{scale_mode:?}: {row:?}");
        assert_eq!(row.outcome.verdict, "exact", "{scale_mode:?}: {row:?}");
        assert_eq!(row.outcome.check, "exact", "{scale_mode:?}: {row:?}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scale_none_is_supported_by_cli_runner() {
    let dir = temp_dir("scale_none_cli");
    let mps_text = "\
NAME          SMALL_SCALE
OBJSENSE
    MIN
ROWS
 N  OBJ
 G  R1
 G  R2
COLUMNS
    X1        OBJ                  3   R1                   2
    X1        R2                   1
    X2        OBJ                  2   R1                   1
    X2        R2                   2
RHS
    RHS1      R1                   4   R2                   5
ENDATA
";
    fs::write(dir.join("small_scale.mps"), mps_text).unwrap();
    let digest = milp_bench::manifest::sha256_hex(mps_text.as_bytes());
    let manifest_path = dir.join("netlib.tsv");
    let manifest_text = format!(
        "name\tgroup\turl\tsha256_fetched\tsha256_mps\tpublished_value\n\
         small_scale\tnetlib\t\t{digest}\t{digest}\t7\n"
    );
    fs::write(&manifest_path, manifest_text).unwrap();

    let cli = run_bench_cli(&[
        "run",
        "--suite",
        "netlib",
        "--scale",
        "none",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--data",
        dir.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8_lossy(&cli.stdout);
    let stderr = String::from_utf8_lossy(&cli.stderr);
    assert!(cli.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("small_scale") && stdout.contains("optimal") && stdout.contains("exact"),
        "unexpected stdout:\n{stdout}"
    );

    let canary_cli = run_bench_cli(&[
        "run",
        "--suite",
        "canary",
        "--scale",
        "none",
        "--only",
        "bap_01_disjoint_4l",
    ]);
    let canary_stdout = String::from_utf8_lossy(&canary_cli.stdout);
    let canary_stderr = String::from_utf8_lossy(&canary_cli.stderr);
    assert!(
        canary_cli.status.success(),
        "canary stdout:\n{canary_stdout}\ncanary stderr:\n{canary_stderr}"
    );
    assert!(
        canary_stdout.contains("bap_01_disjoint_4l"),
        "unexpected canary stdout:\n{canary_stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mps_checker_honors_objname_with_multiple_free_rows() {
    let text = "\
NAME          MULTI_N
OBJSENSE
    MIN
OBJNAME
    OBJ2
ROWS
 N  OBJ1
 N  OBJ2
 G  C1
COLUMNS
    X1        OBJ1                 100   OBJ2                 2
    X1        C1                   1
    X2        OBJ1                 50    OBJ2                 5
    X2        C1                   1
RHS
    RHS1      OBJ1                 7
    RHS1      OBJ2                 3
    RHS1      C1                   1
ENDATA
";
    let mps = milp_format::mps::Mps::parse(text).unwrap();
    let checker = milp_bench::checker::mps::MpsChecker::new(&mps);
    let rat = |n: i64, d: i64| {
        num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
    };

    // At x = (1, 0): OBJ2 = 2*1 - 3 = -1 (whereas OBJ1 would be 100*1 - 7 = 93).
    let val = checker.check_feasible(&[rat(1, 1), rat(0, 1)]).unwrap();
    assert_eq!(val, rat(-1, 1));
    checker
        .check_point(&[rat(1, 1), rat(0, 1)], &rat(-1, 1))
        .unwrap();

    // Non-integral path exercises activities() -> objective_from_activities() as well.
    let frac_val = checker
        .check_feasible_with_integrality(
            &[rat(1, 2), rat(1, 2)],
            milp_bench::checker::Integrality::Relaxed,
        )
        .unwrap();
    assert_eq!(frac_val, rat(1, 2));

    // Improving ray check must also inspect OBJ2 (OBJ2 moves by -2 if free lower).
    let ray_text = "\
NAME          MULTI_N_RAY
OBJSENSE
    MIN
OBJNAME
    OBJ2
ROWS
 N  OBJ1
 N  OBJ2
COLUMNS
    X1        OBJ1                 10    OBJ2                 -3
ENDATA
";
    let ray_mps = milp_format::mps::Mps::parse(ray_text).unwrap();
    let ray_checker = milp_bench::checker::mps::MpsChecker::new(&ray_mps);
    ray_checker
        .check_ray(&[(0, rat(1, 1))], milp_bench::checker::Integrality::Relaxed)
        .unwrap();
}

#[test]
fn mps_checker_honors_custom_infinity_on_rows_and_bounds() {
    let text = "\
NAME          CUSTOM_INF
ROWS
 N  OBJ
 L  R1
COLUMNS
    X1        OBJ                  1     R1                   1
RHS
    RHS1      R1                   100
BOUNDS
 UP BND1      X1                   100
ENDATA
";
    let inf = milp_exact::decimal::Decimal::integer(100);
    let mps = milp_format::mps::Mps::parse(text)
        .unwrap()
        .with_infinity(inf.clone());
    let sides = milp_bench::checker::mps::RowSides::of(&mps).unwrap();
    assert_eq!(sides.get(1).unwrap().lower(), None);
    assert_eq!(sides.get(1).unwrap().upper(), None);

    let checker = milp_bench::checker::mps::MpsChecker::new(&mps);
    let rat = |n: i64| num_rational::BigRational::from_integer(num_bigint::BigInt::from(n));
    // With infinity = 100, both R1 <= 100 and X1 <= 100 are treated as open upper sides.
    assert_eq!(checker.check_feasible(&[rat(250)]).unwrap(), rat(250));

    // Lower bound at +infinity must fail loudly.
    let bad_bound_text = "\
NAME          BAD_BOUND_INF
ROWS
 N  OBJ
COLUMNS
    X1        OBJ                  1
BOUNDS
 LO BND1      X1                   100
ENDATA
";
    let bad_bound_mps = milp_format::mps::Mps::parse(bad_bound_text)
        .unwrap()
        .with_infinity(inf.clone());
    assert!(
        milp_bench::checker::mps::MpsChecker::new(&bad_bound_mps)
            .check_feasible(&[rat(100)])
            .is_err()
    );

    // Greater-than row with RHS at +infinity must fail loudly.
    let bad_row_text = "\
NAME          BAD_ROW_INF
ROWS
 N  OBJ
 G  R1
COLUMNS
    X1        OBJ                  1     R1                   1
RHS
    RHS1      R1                   100
ENDATA
";
    let bad_row_mps = milp_format::mps::Mps::parse(bad_row_text)
        .unwrap()
        .with_infinity(inf);
    assert!(milp_bench::checker::mps::RowSides::of(&bad_row_mps).is_err());
    assert!(
        milp_bench::checker::mps::MpsChecker::new(&bad_row_mps)
            .check_feasible(&[rat(100)])
            .is_err()
    );
}

#[test]
fn mps_checker_rejects_indicators_and_sos_sections() {
    let rat = |n: i64| num_rational::BigRational::from_integer(num_bigint::BigInt::from(n));
    let ind_text = "\
NAME          IND_CHECK
ROWS
 N  OBJ
 G  R_IND
COLUMNS
    Z         OBJ                  1
    X         R_IND                1
RHS
    RHS1      R_IND                2
BOUNDS
 BV BND       Z
 UP BND       X                    4
INDICATORS
 IF R_IND     Z                    1
ENDATA
";
    let ind_mps = milp_format::mps::Mps::parse(ind_text).unwrap();
    let ind_checker = milp_bench::checker::mps::MpsChecker::new(&ind_mps);
    assert!(matches!(
        ind_checker.check_feasible(&[rat(0), rat(0)]),
        Err(milp_bench::checker::Rejection::Certificate { .. })
    ));
    assert!(matches!(
        ind_checker.check_ray(&[(0, rat(1))], milp_bench::checker::Integrality::Relaxed),
        Err(milp_bench::checker::Rejection::Certificate { .. })
    ));

    let sos_text = "\
NAME          SOS_CHECK
OBJSENSE
    MAX
ROWS
 N  OBJ
COLUMNS
    X         OBJ                  1
    Y         OBJ                  1
BOUNDS
 BV BND       X
 BV BND       Y
SOS
 S1 S_ONE
    X         1
    Y         2
ENDATA
";
    let sos_mps = milp_format::mps::Mps::parse(sos_text).unwrap();
    let sos_checker = milp_bench::checker::mps::MpsChecker::new(&sos_mps);
    assert!(matches!(
        sos_checker.check_feasible(&[rat(1), rat(1)]),
        Err(milp_bench::checker::Rejection::Certificate { .. })
    ));
    assert!(matches!(
        sos_checker.check_ray(&[(0, rat(1))], milp_bench::checker::Integrality::Relaxed),
        Err(milp_bench::checker::Rejection::Certificate { .. })
    ));
}

#[test]
fn milp_checker_rejects_out_of_range_indicator_literal_and_checks_all_levels() {
    use milp_core::domain;
    use milp_core::problem::{self, column, constraint, metadata, objective};

    let rat = |n: i64| num_rational::BigRational::from_integer(num_bigint::BigInt::from(n));

    // 1. Out-of-range indicator literal slot must fail loudly (not substitute 0).
    let bin_bounds = domain::Bounds::new(0, 1).unwrap();
    let cols = column::Columns::new(vec![column::Column::new(
        bin_bounds,
        column::Integrality::Integer,
    )]);
    let bad_ind = constraint::IndicatorConstraint::new(
        column::Id::new(5),
        constraint::ActiveOn::One,
        vec![(column::Id::new(0), 1)],
        domain::Range::AtMost(0),
    );
    let cons = constraint::Constraints::new(vec![constraint::Constraint::indicator(
        bad_ind,
        constraint::Origin::Model(constraint::Tag::new(0)),
    )]);
    let bad_ind_prob = problem::Problem::new(
        cols,
        cons,
        objective::Objectives::default(),
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    let err = milp_bench::checker::MilpChecker::check_problem(&bad_ind_prob, &[rat(0)], None, None)
        .unwrap_err();
    assert!(
        matches!(err, milp_bench::checker::Rejection::Column { .. }),
        "expected Rejection::Column, got {err:?}"
    );

    // 2. Multi-level objectives: all levels are evaluated and validated.
    let box_bounds = domain::Bounds::new(0, 10).unwrap();
    let two_cols = column::Columns::new(vec![
        column::Column::new(box_bounds, column::Integrality::Integer),
        column::Column::new(box_bounds, column::Integrality::Integer),
    ]);
    let objs = objective::Objectives::new(
        vec![
            objective::Objective::new(vec![(column::Id::new(0), 1)]),
            objective::Objective::new(vec![(column::Id::new(1), 2)]),
        ],
        vec![
            objective::Level::new(
                objective::ObjectiveId::new(0),
                10,
                None,
                objective::HoldRule::Exact,
                None,
                objective::Position::Earlier,
            ),
            objective::Level::new(
                objective::ObjectiveId::new(1),
                -3,
                None,
                objective::HoldRule::Exact,
                None,
                objective::Position::Last,
            ),
        ],
    );
    let ml_prob = problem::Problem::new(
        two_cols.clone(),
        constraint::Constraints::default(),
        objs,
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    let vals = milp_bench::checker::MilpChecker::check_problem_levels(
        &ml_prob,
        &[rat(2), rat(4)],
        &[rat(12), rat(5)],
        &[Some(rat(12)), Some(rat(5))],
    )
    .unwrap();
    assert_eq!(vals, vec![rat(12), rat(5)]);

    // Secondary level claimed-value mismatch must be rejected.
    let mismatch = milp_bench::checker::MilpChecker::check_problem_levels(
        &ml_prob,
        &[rat(2), rat(4)],
        &[rat(12), rat(6)],
        &[],
    )
    .unwrap_err();
    assert!(matches!(
        mismatch,
        milp_bench::checker::Rejection::Value { .. }
    ));

    // Secondary level dual bound exceeding objective must be rejected.
    let dual_err = milp_bench::checker::MilpChecker::check_problem_levels(
        &ml_prob,
        &[rat(2), rat(4)],
        &[rat(12), rat(5)],
        &[Some(rat(12)), Some(rat(6))],
    )
    .unwrap_err();
    assert!(matches!(
        dual_err,
        milp_bench::checker::Rejection::Duality { .. }
    ));

    // Unknown objective id on secondary level must be rejected even via check_problem.
    let bad_objs = objective::Objectives::new(
        vec![objective::Objective::new(vec![(column::Id::new(0), 1)])],
        vec![
            objective::Level::new(
                objective::ObjectiveId::new(0),
                0,
                None,
                objective::HoldRule::Exact,
                None,
                objective::Position::Earlier,
            ),
            objective::Level::new(
                objective::ObjectiveId::new(9),
                0,
                None,
                objective::HoldRule::Exact,
                None,
                objective::Position::Last,
            ),
        ],
    );
    let bad_ml_prob = problem::Problem::new(
        two_cols,
        constraint::Constraints::default(),
        bad_objs,
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    let unknown_err = milp_bench::checker::MilpChecker::check_problem(
        &bad_ml_prob,
        &[rat(2), rat(4)],
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        unknown_err,
        milp_bench::checker::Rejection::Certificate { .. }
    ));

    // Fractional + integer mixed evaluation (single-pass eval_linear_terms path).
    let mixed_cols = column::Columns::new(vec![
        column::Column::new(box_bounds, column::Integrality::Continuous),
        column::Column::new(box_bounds, column::Integrality::Continuous),
    ]);
    let mixed_objs = objective::Objectives::new(
        vec![objective::Objective::new(vec![
            (column::Id::new(0), 3),
            (column::Id::new(1), 5),
        ])],
        vec![objective::Level::new(
            objective::ObjectiveId::new(0),
            1,
            None,
            objective::HoldRule::Exact,
            None,
            objective::Position::Last,
        )],
    );
    let mixed_prob = problem::Problem::new(
        mixed_cols,
        constraint::Constraints::default(),
        mixed_objs,
        metadata::TieOrder::default(),
        metadata::PriorityOrder::default(),
        metadata::Annotations::default(),
    );
    let half =
        num_rational::BigRational::new(num_bigint::BigInt::from(1), num_bigint::BigInt::from(2));
    // 3*2 + 5*(1/2) + 1 = 9 + 1/2 = 19/2
    let expected =
        num_rational::BigRational::new(num_bigint::BigInt::from(19), num_bigint::BigInt::from(2));
    let got = milp_bench::checker::MilpChecker::check_problem(
        &mixed_prob,
        &[rat(2), half],
        Some(&expected),
        None,
    )
    .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn bench_diff_gates_pass_and_detect_regressions_and_flips() {
    let dir = temp_dir("diff");
    let header = milp_bench::BenchRow::HEADER;
    let base_tsv = format!(
        "{header}\n\
         netlib\tafiro\tnetlib\t28\t32\toptimal\texact\t-464.753\t-464.753\t-464.753\texact\t0\t0\t12\t10\t-\n\
         netlib\tadlittle\tnetlib\t57\t97\toptimal\texact\t225494.9\t225494.9\t225494.9\texact\t0\t0\t110\t20\t-\n"
    );
    let cand_ok_tsv = format!(
        "{header}\n\
         netlib\tafiro\tnetlib\t28\t32\toptimal\texact\t-464.753\t-464.753\t-464.753\texact\t0\t0\t12\t8\t-\n\
         netlib\tadlittle\tnetlib\t57\t97\toptimal\texact\t225494.9\t225494.9\t225494.9\texact\t0\t0\t110\t15\t-\n"
    );
    let cand_reg_tsv = format!(
        "{header}\n\
         netlib\tafiro\tnetlib\t28\t32\toptimal\texact\t-464.753\t-464.753\t-464.753\texact\t0\t0\t12\t8\t-\n\
         netlib\tadlittle\tnetlib\t57\t97\tunsolved\tunsolved\t-\t-\t225494.9\tnone\t0\t0\t1000\t200\tBudget\n"
    );
    let cand_flip_tsv = format!(
        "{header}\n\
         netlib\tafiro\tnetlib\t28\t32\toptimal\texact\t-460.0\t-460.0\t-464.753\texact\t0\t0\t12\t8\t-\n\
         netlib\tadlittle\tnetlib\t57\t97\toptimal\texact\t225494.9\t225494.9\t225494.9\texact\t0\t0\t110\t15\t-\n"
    );

    let base_p = dir.join("base.tsv");
    let ok_p = dir.join("cand_ok.tsv");
    let reg_p = dir.join("cand_reg.tsv");
    let flip_p = dir.join("cand_flip.tsv");
    fs::write(&base_p, base_tsv).unwrap();
    fs::write(&ok_p, cand_ok_tsv).unwrap();
    fs::write(&reg_p, cand_reg_tsv).unwrap();
    fs::write(&flip_p, cand_flip_tsv).unwrap();

    let pass = run_bench_cli(&[
        "diff",
        base_p.to_str().unwrap(),
        ok_p.to_str().unwrap(),
        "--gate-netlib",
    ]);
    assert!(pass.status.success());

    let fail = run_bench_cli(&[
        "diff",
        base_p.to_str().unwrap(),
        reg_p.to_str().unwrap(),
        "--gate-netlib",
    ]);
    assert!(!fail.status.success());

    let flip = run_bench_cli(&[
        "diff",
        base_p.to_str().unwrap(),
        flip_p.to_str().unwrap(),
        "--gate-netlib",
    ]);
    assert!(!flip.status.success());

    let m_base = format!(
        "{header}\n\
         miplib\tdecomp2\tcore/proven\t10765\t13726\toptimal\tpass\t-160\t-160\topt:-160\tmet\t1000\t1\t0\t50\t-\n\
         miplib\tair05\tcore/tight-gap\t427\t7195\tfeasible\topen\t29834\t25967\topt:26374\tmet\t9000\t24\t0\t500\t-\n"
    );
    let m_reg = format!(
        "{header}\n\
         miplib\tdecomp2\tcore/proven\t10765\t13726\toptimal\tpass\t-160\t-160\topt:-160\tmet\t1000\t1\t0\t50\t-\n\
         miplib\tair05\tcore/tight-gap\t427\t7195\tunknown\topen\t-\t25967\topt:26374\tnone\t9000\t24\t0\t500\t-\n"
    );
    let mb_p = dir.join("m_base.tsv");
    let mr_p = dir.join("m_reg.tsv");
    fs::write(&mb_p, m_base).unwrap();
    fs::write(&mr_p, m_reg).unwrap();

    let m_fail = run_bench_cli(&[
        "diff",
        mb_p.to_str().unwrap(),
        mr_p.to_str().unwrap(),
        "--gate-miplib",
    ]);
    assert!(!m_fail.status.success());

    let m_allow = run_bench_cli(&[
        "diff",
        mb_p.to_str().unwrap(),
        mr_p.to_str().unwrap(),
        "--gate-miplib",
        "--max-inc-drop",
        "1",
    ]);
    assert!(m_allow.status.success());

    let p_fail = run_bench_cli(&[
        "diff",
        mb_p.to_str().unwrap(),
        mr_p.to_str().unwrap(),
        "--gate-panel",
    ]);
    assert!(!p_fail.status.success());

    let m_panel_ok = format!(
        "{header}\n\
         miplib\tdecomp2\tcore/proven\t10765\t13726\toptimal\tpass\t-160\t-160\topt:-160\tmet\t1000\t1\t0\t50\t-\n\
         miplib\tair05\tcore/tight-gap\t427\t7195\tunknown\topen\t-\t26100\topt:26374\tnone\t9000\t24\t0\t500\t-\n\
         miplib\tbinkar10_1\tmixed\t1027\t2298\toptimal\tpass\t6741\t6741\topt:6741\tmet\t9000\t24\t0\t500\t-\n"
    );
    let mb_panel = format!(
        "{header}\n\
         miplib\tdecomp2\tcore/proven\t10765\t13726\toptimal\tpass\t-160\t-160\topt:-160\tmet\t1000\t1\t0\t50\t-\n\
         miplib\tair05\tcore/tight-gap\t427\t7195\tfeasible\topen\t29834\t25967\topt:26374\tmet\t9000\t24\t0\t500\t-\n\
         miplib\tbinkar10_1\tmixed\t1027\t2298\tfeasible\topen\t6800\t6700\topt:6741\tmet\t9000\t24\t0\t500\t-\n"
    );
    let mbp_p = dir.join("mb_panel.tsv");
    let mrp_p = dir.join("mr_panel.tsv");
    fs::write(&mbp_p, mb_panel).unwrap();
    fs::write(&mrp_p, m_panel_ok).unwrap();

    let p_pass = run_bench_cli(&[
        "diff",
        mbp_p.to_str().unwrap(),
        mrp_p.to_str().unwrap(),
        "--gate-panel",
    ]);
    assert!(p_pass.status.success());
    let p_stdout = String::from_utf8(p_pass.stdout).unwrap();
    assert!(p_stdout.contains("Dual W/L="));
    assert!(p_stdout.contains("Primal W/L="));
    assert!(p_stdout.contains("geomean_gap_ratio (shifted +0.01):"));

    let bad_drop = run_bench_cli(&[
        "diff",
        mbp_p.to_str().unwrap(),
        mrp_p.to_str().unwrap(),
        "--max-inc-drop",
        "1",
    ]);
    assert!(!bad_drop.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_diff_reports_integrals_tree_estimates_and_budget_overruns() {
    let dir = temp_dir("integrals_overrun");
    let header = milp_bench::BenchRow::HEADER;
    // 29-column rows:
    // synth_a: gap_integral 0.40 -> 0.20 (better), primal_integral 0.50 -> 0.25 (better),
    //          tree_progress 0.50 -> 1.00, tree_error - -> -
    // synth_b: gap_integral 0.10 -> 0.10 (same), primal_integral 0.10 -> 0.20 (worse),
    //          tree_progress 1.00 -> 1.00, tree_error 0.40 -> 0.20 (better)
    //          cand has work 250_000 (> 1.05 * 100_000, nodes=12) => flagged overrun
    // synth_c: pure root LP overrun (nodes=0, root_lp_pct=98.0) => NOT flagged
    // synth_d: non-root-LP overrun (nodes=0, root_lp_pct=30.0) => flagged overrun
    let base_tsv = format!(
        "{header}\n\
         miplib\tsynth_a\tcore\t10\t20\tfeasible\topen\t120\t80\topt:100\tmet\t100000\t5\t10\t50\t-\t0\t1\t10.00\t20.00\t0.333333\theur\troot_heuristics\t1000\theur\t0.400000000\t0.500000000\t0.500000\t-\n\
         miplib\tsynth_b\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t80000\t10\t20\t40\t-\t1\t1\t5.00\t15.00\t0.000000\troot_lp\troot_lp\t500\troot_lp\t0.100000000\t0.100000000\t1.000000\t0.400000\n\
         miplib\tsynth_c\tcore\t10\t20\tfeasible\topen\t110\t90\topt:100\tmet\t100000\t0\t10\t30\t-\t0\t1\t1.00\t98.00\t0.181818\troot_lp\troot_lp\t99000\troot_lp\t0.600000000\t0.600000000\t-\t-\n\
         miplib\tsynth_d\tcore\t10\t20\tfeasible\topen\t110\t90\topt:100\tmet\t102000\t0\t10\t30\t-\t0\t1\t30.00\t30.00\t0.181818\theur\troot_heuristics\t50000\theur\t0.600000000\t0.600000000\t-\t-\n"
    );
    let cand_tsv = format!(
        "{header}\n\
         miplib\tsynth_a\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t90000\t4\t10\t40\t-\t1\t1\t10.00\t20.00\t0.000000\theur\troot_heuristics\t1000\theur\t0.200000000\t0.250000000\t1.000000\t-\n\
         miplib\tsynth_b\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t250000\t12\t20\t60\tbudget:100000\t1\t1\t5.00\t15.00\t0.000000\troot_lp\troot_lp\t500\troot_lp\t0.100000000\t0.200000000\t1.000000\t0.200000\n\
         miplib\tsynth_c\tcore\t10\t20\tfeasible\topen\t110\t90\topt:100\tmet\t150000\t0\t10\t35\twork_limit:100000\t0\t1\t1.00\t98.00\t0.181818\troot_lp\troot_lp\t140000\troot_lp\t0.600000000\t0.600000000\t-\t-\n\
         miplib\tsynth_d\tcore\t10\t20\tfeasible\topen\t110\t90\topt:100\tmet\t150000\t0\t10\t35\twork_limit:100000\t0\t1\t30.00\t30.00\t0.181818\theur\troot_heuristics\t50000\theur\t0.600000000\t0.600000000\t-\t-\n"
    );

    let base_p = dir.join("base_29.tsv");
    let cand_p = dir.join("cand_29.tsv");
    fs::write(&base_p, &base_tsv).unwrap();
    fs::write(&cand_p, &cand_tsv).unwrap();

    // Check library API with explicit budget and inferred budget.
    let base_rows = milp_bench::diff::read_tsv(&base_p).unwrap();
    let cand_rows = milp_bench::diff::read_tsv(&cand_p).unwrap();
    let summary = milp_bench::diff::evaluate_diff_with_budget(
        &base_rows,
        &cand_rows,
        milp_bench::diff::Gate::None,
        Some(100_000),
    )
    .unwrap();

    let gi = &summary.anytime.gap_integral;
    assert_eq!(gi.common, 4);
    assert_eq!(gi.better, 1);
    assert_eq!(gi.same, 3);
    assert_eq!(gi.worse, 0);
    let expected_gi_geo = (((0.201_f64 / 0.401_f64).ln()) / 4.0).exp();
    assert!((gi.geomean_ratio - expected_gi_geo).abs() < 1e-12);

    let pi = &summary.anytime.primal_integral;
    assert_eq!(pi.common, 4);
    assert_eq!(pi.better, 1);
    assert_eq!(pi.same, 2);
    assert_eq!(pi.worse, 1);
    let expected_pi_geo =
        (((0.251_f64 / 0.501_f64).ln() + (0.201_f64 / 0.101_f64).ln()) / 4.0).exp();
    assert!((pi.geomean_ratio - expected_pi_geo).abs() < 1e-12);

    let te = &summary.anytime.tree_estimate;
    assert_eq!(te.progress_common, 2);
    assert!((te.mean_base_progress - 0.75).abs() < 1e-12);
    assert!((te.mean_cand_progress - 1.0).abs() < 1e-12);
    assert_eq!(te.error_common, 1);
    assert_eq!(te.error_better, 1);
    assert_eq!(te.error_same, 0);
    assert_eq!(te.error_worse, 0);

    // Budget overruns: synth_b [cand] and synth_d [cand] flagged; synth_c (root LP) not flagged;
    // synth_d [base] (102_000 <= 105_000) not flagged.
    assert_eq!(summary.findings.budget_overruns.len(), 2);
    assert!(
        summary
            .findings
            .budget_overruns
            .first()
            .unwrap()
            .contains("synth_b [cand]")
    );
    assert!(
        summary
            .findings
            .budget_overruns
            .get(1)
            .unwrap()
            .contains("synth_d [cand]")
    );

    // Verify CLI output surfaces all new sections (both with explicit --raw-work-limit and inferred).
    let cli_explicit = run_bench_cli(&[
        "diff",
        base_p.to_str().unwrap(),
        cand_p.to_str().unwrap(),
        "--raw-work-limit",
        "100000",
    ]);
    assert!(cli_explicit.status.success());
    let stdout = String::from_utf8(cli_explicit.stdout).unwrap();
    assert!(stdout.contains("gap_integral: n=4"));
    assert!(stdout.contains("better/same/worse=1/3/0"));
    assert!(stdout.contains("primal_integral: n=4"));
    assert!(stdout.contains("better/same/worse=1/2/1"));
    assert!(stdout.contains("tree_progress_final: n=2"));
    assert!(stdout.contains("tree_estimate_error: n=1"));
    assert!(stdout.contains("budget_overruns (2):"));
    assert!(stdout.contains("synth_b [cand]"));
    assert!(stdout.contains("synth_d [cand]"));

    let cli_inferred = run_bench_cli(&["diff", base_p.to_str().unwrap(), cand_p.to_str().unwrap()]);
    assert!(cli_inferred.status.success());
    let stdout_inf = String::from_utf8(cli_inferred.stdout).unwrap();
    assert!(stdout_inf.contains("budget_overruns (2):"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn settings_json_ablation_overrides_run_multilevel_exact() {
    use milp_model::ablation;

    let dir = temp_dir("ablation_settings");
    let settings_json = dir.join("ablation.json");
    let out_tsv = dir.join("ablated.tsv");
    let json = r#"{
        "ablation": {
            "disabled": ["cut:gomory", "heur:feasibility_pump"],
            "effort_per_mille": {"cut:knapsack": 500}
        }
    }"#;
    fs::write(&settings_json, json).unwrap();

    let settings = milp_bench::load_settings_json(&settings_json).unwrap();
    let ab = settings.ablation.as_ref().unwrap();
    assert!(!ab.is_enabled(ablation::ComponentId::Cut(ablation::CutFamily::Gomory)));
    assert!(!ab.is_enabled(ablation::ComponentId::Heur(
        ablation::HeurRuleId::FeasibilityPump
    )));
    assert_eq!(
        ab.scale_per_mille(ablation::ComponentId::Cut(ablation::CutFamily::Knapsack)),
        500
    );
    let default_opts = milp::options::Options::default();
    let applied_opts = settings.apply_to(default_opts.clone()).unwrap();
    assert_eq!(applied_opts.emphasis, default_opts.emphasis);
    assert_eq!(applied_opts.seed, default_opts.seed);
    assert_eq!(applied_opts.limits, default_opts.limits);
    assert_eq!(applied_opts.unsettled, default_opts.unsettled);

    let res = run_bench_cli(&[
        "run",
        "--suite",
        "multilevel",
        "--only",
        "cond_card_cover_30x15",
        "--raw-work-limit",
        "500000",
        "--workers",
        "1",
        "--threads",
        "1",
        "--settings",
        settings_json.to_str().unwrap(),
        "--out",
        out_tsv.to_str().unwrap(),
    ]);
    assert!(
        res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let rows = milp_bench::diff::read_tsv(&out_tsv).unwrap();
    assert_eq!(rows.len(), 1);
    let wrong = rows.iter().filter(|r| r.outcome.verdict == "wrong").count();
    let error = rows.iter().filter(|r| r.outcome.verdict == "error").count();
    assert_eq!(wrong, 0);
    assert_eq!(error, 0);
    let row = rows.first().unwrap();
    assert_eq!(row.id.instance, "cond_card_cover_30x15");
    assert_eq!(row.outcome.check, "met");
    assert!(row.anytime.has_incumbent);
    assert!(row.anytime.levels_done >= 1);
    if row.outcome.objective == "-" {
        // Budget can stop right after opening a higher level before it has its own objective/bound.
        assert_eq!(row.outcome.status, "feasible");
        assert_eq!(row.outcome.bound, "-");
        assert!(row.anytime.levels_done >= 2);
    } else if row.anytime.rel_gap.is_some_and(|g| g > 0.0) {
        assert_ne!(row.outcome.objective, row.outcome.bound);
    } else if row.outcome.status == "optimal" {
        assert_eq!(row.outcome.objective, row.outcome.bound);
    } else {
        assert_eq!(row.outcome.status, "feasible");
        assert_eq!(row.outcome.bound, "-");
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Every permutation of a MIPLIB run solves under the `--settings` ablation, not only `#p0`.
#[test]
fn settings_json_ablation_applies_to_every_miplib_permutation() {
    use std::io::Write as _;

    let dir = temp_dir("miplib_perm_ablation");
    let mut mps_text = String::from("NAME          PACK\nROWS\n N  OBJ\n");
    for row in 0..4 {
        mps_text.push_str(&format!(" L  R{row}\n"));
    }
    mps_text.push_str("COLUMNS\n    M1        'MARKER'                 'INTORG'\n");
    for col in 0..18 {
        mps_text.push_str(&format!("    X{col}  OBJ  -{}\n", 11 + (col * 7) % 19));
        for row in 0..4 {
            let weight = 5 + (col * (2 * row + 3) + row) % 17;
            mps_text.push_str(&format!("    X{col}  R{row}  {weight}\n"));
        }
    }
    mps_text.push_str("    M2        'MARKER'                 'INTEND'\nRHS\n");
    for row in 0..4 {
        mps_text.push_str(&format!("    RHS1  R{row}  {}\n", 61 + 2 * row));
    }
    mps_text.push_str("BOUNDS\n");
    for col in 0..18 {
        mps_text.push_str(&format!(" BV BND  X{col}\n"));
    }
    mps_text.push_str("ENDATA\n");

    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(mps_text.as_bytes()).unwrap();
    let gz = gz.finish().unwrap();
    fs::write(dir.join("pack.mps.gz"), &gz).unwrap();
    let digest = milp_bench::manifest::sha256_hex(&gz);
    let manifest = dir.join("miplib.tsv");
    fs::write(
        &manifest,
        format!("name\tsha256\tstatus\tvalue\tclass\tpanel\npack\t{digest}\tunkn\t-\tpure\t-\n"),
    )
    .unwrap();
    let settings = dir.join("ablation.json");
    let json = r#"{"ablation": {"disabled": ["cut:knapsack", "cut:mir", "cut:gomory",
        "heur:feasibility_jump", "heur:rounding", "heur:shift"], "effort_per_mille": {}}}"#;
    fs::write(&settings, json).unwrap();

    let run = |out: &str, extra: &[&str]| {
        let out = dir.join(out);
        let mut args = vec![
            "run",
            "--suite",
            "miplib",
            "--manifest",
            manifest.to_str().unwrap(),
            "--data",
            dir.to_str().unwrap(),
            "--raw-work-limit",
            "2000000",
            "--permutations",
            "3",
            "--out",
            out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = run_bench_cli(&args);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(res.status.success(), "stderr: {stderr}");
        milp_bench::diff::read_tsv(&out).unwrap()
    };
    let plain = run("plain.tsv", &[]);
    let repeat = run("repeat.tsv", &[]);
    let ablated = run("ablated.tsv", &["--settings", settings.to_str().unwrap()]);
    assert_eq!((plain.len(), repeat.len(), ablated.len()), (3, 3, 3));
    for ((plain, repeat), ablated) in plain.iter().zip(&repeat).zip(&ablated) {
        let name = &plain.id.instance;
        assert_eq!(name, &ablated.id.instance);
        assert_eq!(plain.outcome.status, "optimal", "{plain:?}");
        assert_eq!(ablated.outcome.status, "optimal", "{ablated:?}");
        assert_eq!(plain.outcome.objective, ablated.outcome.objective);
        assert_eq!(plain.stats.work, repeat.stats.work, "{name} drifted");
        assert_ne!(
            plain.stats.work, ablated.stats.work,
            "{name} ignored --settings"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn netlib_suite_rejects_settings_instead_of_ignoring_them() {
    let dir = temp_dir("netlib_settings");
    let settings = dir.join("settings.json");
    fs::write(&settings, r#"{"presolve": "off"}"#).unwrap();
    let res = run_bench_cli(&[
        "run",
        "--suite",
        "netlib",
        "--only",
        "afiro",
        "--data",
        dir.to_str().unwrap(),
        "--settings",
        settings.to_str().unwrap(),
    ]);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(!res.status.success());
    assert!(
        stderr.contains("--settings is not supported with --suite netlib"),
        "unexpected stderr:\n{stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_29_col_baselines_and_31_col_sparsity_rows_round_trip() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in ["canary.tsv", "multilevel.tsv", "netlib.tsv"] {
        let path = manifest_dir.join("baselines").join(file);
        let rows = milp_bench::diff::read_tsv(&path).unwrap();
        assert!(!rows.is_empty(), "{file}");
        for row in &rows {
            assert!(row.id.nnz.is_some(), "{file}");
            assert!(row.id.max_col_nnz.is_some(), "{file}");
            let encoded = row.to_tsv_line();
            assert_eq!(encoded.split('\t').count(), 31, "{file}");
            let reparsed = milp_bench::BenchRow::parse_tsv_line(&encoded, 2).unwrap();
            assert_eq!(reparsed.id.nnz, row.id.nnz, "{file}");
            assert_eq!(reparsed.id.max_col_nnz, row.id.max_col_nnz, "{file}");
        }
    }

    let sample_29 = "miplib\tsynth\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t1000\t1\t5\t10\t-\t1\t1\t5.00\t20.00\t0.000000\theur\troot_heuristics\t100\theur\t0.100000000\t0.200000000\t1.000000\t0.050000";
    let parsed_29 = milp_bench::BenchRow::parse_tsv_line(sample_29, 2).unwrap();
    assert_eq!(parsed_29.id.nnz, None);
    assert_eq!(parsed_29.id.max_col_nnz, None);
    let encoded_29 = parsed_29.to_tsv_line();
    assert_eq!(encoded_29.split('\t').count(), 31);
    assert!(encoded_29.ends_with("\t-\t-"));
    let reparsed_29 = milp_bench::BenchRow::parse_tsv_line(&encoded_29, 2).unwrap();
    assert_eq!(reparsed_29.id.nnz, None);
    assert_eq!(reparsed_29.id.max_col_nnz, None);

    let sample_31 = "miplib\tsynth\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t1000\t1\t5\t10\t-\t1\t1\t5.00\t20.00\t0.000000\theur\troot_heuristics\t100\theur\t0.100000000\t0.200000000\t1.000000\t0.050000\t42\t7";
    let parsed = milp_bench::BenchRow::parse_tsv_line(sample_31, 2).unwrap();
    assert_eq!(parsed.id.nnz, Some(42));
    assert_eq!(parsed.id.max_col_nnz, Some(7));
    assert_eq!(parsed.to_tsv_line(), sample_31);

    let bad_nnz = "miplib\tsynth\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t1000\t1\t5\t10\t-\t1\t1\t5.00\t20.00\t0.000000\theur\troot_heuristics\t100\theur\t0.100000000\t0.200000000\t1.000000\t0.050000\tabc\t7";
    assert!(milp_bench::BenchRow::parse_tsv_line(bad_nnz, 2).is_err());

    let bad_max = "miplib\tsynth\tcore\t10\t20\toptimal\tpass\t100\t100\topt:100\tmet\t1000\t1\t5\t10\t-\t1\t1\t5.00\t20.00\t0.000000\theur\troot_heuristics\t100\theur\t0.100000000\t0.200000000\t1.000000\t0.050000\t42\t-1";
    assert!(milp_bench::BenchRow::parse_tsv_line(bad_max, 2).is_err());
}

#[test]
fn settings_json_rejects_unknown_top_level_fields() {
    let dir = temp_dir("settings_unknown_fields");
    let unwrapped = dir.join("unwrapped_ablation.json");
    fs::write(&unwrapped, r#"{"disabled": ["cut:gomory"]}"#).unwrap();
    let err = milp_bench::load_settings_json(&unwrapped).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("unknown field") && msg.contains("disabled"),
        "unexpected error: {msg}"
    );

    let typo = dir.join("typo.json");
    fs::write(&typo, r#"{"effort": "standard", "sead": 7}"#).unwrap();
    let err = milp_bench::load_settings_json(&typo).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("unknown field") && msg.contains("sead"),
        "unexpected error: {msg}"
    );

    let nested_typo = dir.join("nested_typo.json");
    fs::write(&nested_typo, r#"{"ablation": {"disbled": ["cut:gomory"]}}"#).unwrap();
    let err = milp_bench::load_settings_json(&nested_typo).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("unknown field") && msg.contains("disbled"),
        "unexpected error: {msg}"
    );

    let empty = dir.join("empty.json");
    fs::write(&empty, r#"{}"#).unwrap();
    assert_eq!(
        milp_bench::load_settings_json(&empty).unwrap(),
        milp_bench::BenchSettings::default()
    );

    let _ = fs::remove_dir_all(&dir);
}
