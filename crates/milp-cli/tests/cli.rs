#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::Compression;
use flate2::write::GzEncoder;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn milp_bin() -> &'static str {
    env!("CARGO_BIN_EXE_milp")
}

fn temp_dir(tag: &str) -> PathBuf {
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "milp-cli-test-{}-{}-{seq}",
        std::process::id(),
        tag
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

const SAMPLE_LP_MPS: &str = "\
NAME          SAMPLELP
ROWS
 N  OBJ
 G  R1
 L  R2
COLUMNS
    X         OBJ       3
    X         R1        1
    X         R2        1
    Y         OBJ       2
    Y         R1        1
    Y         R2        2
RHS
    RHS1      R1        4
    RHS1      R2        10
BOUNDS
 LO BND       X         0
 UP BND       X         10
 LO BND       Y         0
 UP BND       Y         10
ENDATA
";

const SAMPLE_MILP_MPS: &str = "\
NAME          TINYMIP
ROWS
 N  OBJ
 G  C1
 L  C2
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    X         OBJ       5
    X         C1        2
    X         C2        1
    Y         OBJ       4
    Y         C1        3
    Y         C2        2
    MARK0001  'MARKER'                 'INTEND'
RHS
    RHS1      C1        7
    RHS1      C2        8
BOUNDS
 LO BND       X         0
 UP BND       X         5
 LO BND       Y         0
 UP BND       Y         5
ENDATA
";

fn run_milp(args: &[&str]) -> std::process::Output {
    Command::new(milp_bin()).args(args).output().unwrap()
}

fn strip_volatile_json(raw: &str, file_path: &Path) -> serde_json::Value {
    let mut val: serde_json::Value = serde_json::from_str(raw).unwrap();
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "file".to_owned(),
            serde_json::Value::String("<FILE>".to_owned()),
        );
        if obj.get("solution_file").is_some_and(|v| !v.is_null()) {
            obj.insert(
                "solution_file".to_owned(),
                serde_json::Value::String("<SOL>".to_owned()),
            );
        }
        if obj.get("vipr_file").is_some_and(|v| !v.is_null()) {
            obj.insert(
                "vipr_file".to_owned(),
                serde_json::Value::String("<VIPR>".to_owned()),
            );
        }
        // Zero out volatile timing and solver counters so snapshots pin output schema/values only.
        obj.insert("wall_ms".to_owned(), serde_json::json!(0));
        obj.insert("work".to_owned(), serde_json::json!(0));
        obj.insert("nodes".to_owned(), serde_json::json!(0));
        obj.insert("pivots".to_owned(), serde_json::json!(0));
    }
    let _ = file_path;
    val
}

#[test]
fn help_outputs_match_snapshots() {
    let root = run_milp(&["--help"]);
    assert!(root.status.success());
    insta::assert_snapshot!("help_root", String::from_utf8(root.stdout).unwrap());

    let solve = run_milp(&["solve", "--help"]);
    assert!(solve.status.success());
    insta::assert_snapshot!("help_solve", String::from_utf8(solve.stdout).unwrap());

    let bench = run_milp(&["bench", "--help"]);
    assert!(bench.status.success());
    insta::assert_snapshot!("help_bench", String::from_utf8(bench.stdout).unwrap());
}

#[test]
fn solve_check_and_verify_roundtrip_on_plain_and_gzipped_mps() {
    let dir = temp_dir("roundtrip");
    let lp_path = dir.join("sample.mps");
    let mip_gz_path = dir.join("tiny.mps.gz");
    let sol_path = dir.join("sample.sol");
    let sol_json_path = dir.join("tiny.json");
    let vipr_path = dir.join("tiny.vipr");

    fs::write(&lp_path, SAMPLE_LP_MPS).unwrap();
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(SAMPLE_MILP_MPS.as_bytes()).unwrap();
    fs::write(&mip_gz_path, enc.finish().unwrap()).unwrap();

    // 1. Solve LP with --json and --solution .sol
    let lp_out = run_milp(&[
        "solve",
        lp_path.to_str().unwrap(),
        "--solution",
        sol_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        lp_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&lp_out.stderr)
    );
    let lp_json = strip_volatile_json(&String::from_utf8(lp_out.stdout).unwrap(), &lp_path);
    insta::assert_snapshot!(
        "solve_lp_json",
        serde_json::to_string_pretty(&lp_json).unwrap()
    );

    // 2. Check written .sol against original MPS
    let chk_ok = run_milp(&[
        "check",
        lp_path.to_str().unwrap(),
        sol_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(chk_ok.status.success());
    let chk_val: serde_json::Value =
        serde_json::from_str(&String::from_utf8(chk_ok.stdout).unwrap()).unwrap();
    assert_eq!(chk_val.get("valid"), Some(&serde_json::json!(true)));
    assert_eq!(chk_val.get("objective"), Some(&serde_json::json!("8")));

    // 3. Tampered solution must fail `milp check`
    let bad_sol = dir.join("bad.sol");
    fs::write(&bad_sol, "=obj= 8\nX 0\nY 1\n").unwrap();
    let chk_bad = run_milp(&[
        "check",
        lp_path.to_str().unwrap(),
        bad_sol.to_str().unwrap(),
    ]);
    assert!(!chk_bad.status.success());

    // 4. Solve gzipped MILP with --vipr and --solution .json
    let mip_out = run_milp(&[
        "solve",
        mip_gz_path.to_str().unwrap(),
        "--solution",
        sol_json_path.to_str().unwrap(),
        "--vipr",
        vipr_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        mip_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&mip_out.stderr)
    );
    let mip_json = strip_volatile_json(&String::from_utf8(mip_out.stdout).unwrap(), &mip_gz_path);
    insta::assert_snapshot!(
        "solve_milp_vipr_json",
        serde_json::to_string_pretty(&mip_json).unwrap()
    );

    // 5. Check JSON solution and verify VIPR certificate
    let chk_mip = run_milp(&[
        "check",
        mip_gz_path.to_str().unwrap(),
        sol_json_path.to_str().unwrap(),
    ]);
    assert!(chk_mip.status.success());

    let ver_ok = run_milp(&[
        "verify",
        mip_gz_path.to_str().unwrap(),
        vipr_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ver_ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ver_ok.stderr)
    );
    let ver_val: serde_json::Value =
        serde_json::from_str(&String::from_utf8(ver_ok.stdout).unwrap()).unwrap();
    assert_eq!(ver_val.get("valid"), Some(&serde_json::json!(true)));

    // 6. Tampered VIPR proof must fail `milp verify`
    let tampered = fs::read_to_string(&vipr_path)
        .unwrap()
        .replace("range ", "range 99999 ");
    let bad_vipr = dir.join("bad.vipr");
    fs::write(&bad_vipr, tampered).unwrap();
    let ver_bad = run_milp(&[
        "verify",
        mip_gz_path.to_str().unwrap(),
        bad_vipr.to_str().unwrap(),
    ]);
    assert!(!ver_bad.status.success());

    // 7. Solve MILP in relaxed `--mode lp`
    let relaxed = run_milp(&[
        "solve",
        mip_gz_path.to_str().unwrap(),
        "--mode",
        "lp",
        "--json",
    ]);
    assert!(relaxed.status.success());
    let rel_val: serde_json::Value =
        serde_json::from_str(&String::from_utf8(relaxed.stdout).unwrap()).unwrap();
    assert_eq!(rel_val.get("mode"), Some(&serde_json::json!("lp")));
    assert_eq!(rel_val.get("status"), Some(&serde_json::json!("optimal")));
    assert_eq!(rel_val.get("objective"), Some(&serde_json::json!("28/3")));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_diff_gates_pass_and_detect_regressions() {
    let dir = temp_dir("diff");
    let header = milp_cli::bench_cmd::BenchRow::HEADER;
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

    let base_p = dir.join("base.tsv");
    let ok_p = dir.join("cand_ok.tsv");
    let reg_p = dir.join("cand_reg.tsv");
    fs::write(&base_p, base_tsv).unwrap();
    fs::write(&ok_p, cand_ok_tsv).unwrap();
    fs::write(&reg_p, cand_reg_tsv).unwrap();

    let pass = run_milp(&[
        "bench",
        "diff",
        base_p.to_str().unwrap(),
        ok_p.to_str().unwrap(),
        "--gate-netlib",
    ]);
    assert!(pass.status.success());

    let fail = run_milp(&[
        "bench",
        "diff",
        base_p.to_str().unwrap(),
        reg_p.to_str().unwrap(),
        "--gate-netlib",
    ]);
    assert!(!fail.status.success());

    // MIPLIB gate test: losing an incumbent must fail --gate-miplib.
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

    let m_fail = run_milp(&[
        "bench",
        "diff",
        mb_p.to_str().unwrap(),
        mr_p.to_str().unwrap(),
        "--gate-miplib",
    ]);
    assert!(!m_fail.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_rejects_invalid_budget_time_limit_and_incompatible_flags() {
    let dir = temp_dir("invalid_flags");
    let mps_path = dir.join("tiny.mps");
    fs::write(&mps_path, SAMPLE_MILP_MPS).unwrap();
    let vipr_path = dir.join("proof.vipr");

    // --budget 0 must fail cleanly.
    let bad_budget = run_milp(&["solve", mps_path.to_str().unwrap(), "--budget", "0"]);
    assert!(!bad_budget.status.success());

    // --budget 1 --time-limit 0 / -1 / NaN must fail cleanly (never panic).
    for bad_tl in ["0", "-1", "NaN", "inf"] {
        let out = run_milp(&[
            "solve",
            mps_path.to_str().unwrap(),
            "--budget",
            "1",
            "--time-limit",
            bad_tl,
        ]);
        assert!(
            !out.status.success(),
            "expected failure for --time-limit {bad_tl}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked"),
            "CLI panicked on --time-limit {bad_tl}: {stderr}"
        );
    }

    // --vipr with --mode lp must fail cleanly rather than silently ignoring --mode lp.
    let bad_combo = run_milp(&[
        "solve",
        mps_path.to_str().unwrap(),
        "--mode",
        "lp",
        "--vipr",
        vipr_path.to_str().unwrap(),
    ]);
    assert!(!bad_combo.status.success());

    // --permutations 0 must fail cleanly.
    let bad_perm = run_milp(&["bench", "run", "--suite", "miplib", "--permutations", "0"]);
    assert!(!bad_perm.status.success());

    let _ = fs::remove_dir_all(&dir);
}
