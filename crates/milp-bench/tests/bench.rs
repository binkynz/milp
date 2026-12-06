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

    let m_fail = run_bench_cli(&[
        "diff",
        mb_p.to_str().unwrap(),
        mr_p.to_str().unwrap(),
        "--gate-miplib",
    ]);
    assert!(!m_fail.status.success());

    let _ = fs::remove_dir_all(&dir);
}
