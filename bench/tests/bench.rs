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
        "final_inc_source\tgap_integral\tprimal_integral\ttree_progress_final\ttree_estimate_error"
    ));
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
    assert_eq!(phase_lines.first().unwrap().split('\t').count(), 35);

    let _ = fs::remove_dir_all(&dir);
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
