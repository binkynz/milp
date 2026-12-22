//! Suite and panel regression gate evaluation for `milp-bench diff`.

use super::eval;

pub(super) struct GateInputs<'a> {
    pub(super) acc: &'a eval::PairAccumulator<'a>,
    pub(super) base_counts: &'a super::SummaryCounts,
    pub(super) cand_counts: &'a super::SummaryCounts,
    pub(super) gap: &'a super::GapComparison,
    pub(super) published_dual_gap: &'a super::DualGapComparison,
    pub(super) anytime: &'a super::AnytimeComparison,
    pub(super) has_multi_perm: bool,
    pub(super) all_cand_wrong: usize,
    pub(super) all_cand_timeout: usize,
}

pub(super) fn evaluate_gate(gate: super::Gate, inputs: &GateInputs<'_>) -> Vec<String> {
    let GateInputs {
        acc,
        base_counts,
        cand_counts,
        gap,
        published_dual_gap,
        anytime,
        has_multi_perm,
        all_cand_wrong,
        all_cand_timeout,
    } = *inputs;
    let mut gate_failures = Vec::new();
    for flip in &acc.flips {
        if gate != super::Gate::None {
            gate_failures.push(format!("status/objective flip detected: {}", flip.trim()));
        }
    }

    match gate {
        super::Gate::None => {}
        super::Gate::Netlib => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "netlib gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if cand_counts.exact < base_counts.exact {
                gate_failures.push(format!(
                    "netlib gate: exact count regressed {} -> {}",
                    base_counts.exact, cand_counts.exact
                ));
            }
            for (b, c) in acc.paired_base.iter().zip(&acc.paired_cand) {
                if b.outcome.verdict == "exact" && c.outcome.verdict != "exact" {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} lost exact verdict ({} -> {})",
                        b.id.suite, b.id.instance, b.outcome.verdict, c.outcome.verdict
                    ));
                } else if !matches!(b.outcome.verdict.as_str(), "unsolved" | "unrepresentable")
                    && c.outcome.verdict == "unsolved"
                {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} regressed to unsolved ({} -> {})",
                        b.id.suite, b.id.instance, b.outcome.verdict, c.outcome.verdict
                    ));
                }
            }
        }
        super::Gate::Miplib => check_miplib_counts(
            &mut gate_failures,
            "miplib gate",
            all_cand_wrong,
            base_counts,
            cand_counts,
            0,
        ),
        super::Gate::MiplibWithIncDrop { max_inc_drop } => check_miplib_counts(
            &mut gate_failures,
            "miplib gate",
            all_cand_wrong,
            base_counts,
            cand_counts,
            max_inc_drop,
        ),
        super::Gate::Panel { max_inc_drop } => {
            check_miplib_counts(
                &mut gate_failures,
                "panel gate",
                all_cand_wrong,
                base_counts,
                cand_counts,
                max_inc_drop,
            );
            let inc_drop = base_counts.inc.saturating_sub(cand_counts.inc);
            if inc_drop > 0 && inc_drop <= max_inc_drop {
                let proven_increased = cand_counts.proven > base_counts.proven;
                let dual_and_gap_improved =
                    acc.dual_wl.wins > acc.dual_wl.losses && gap.geomean_gap_ratio < 0.99;
                if !proven_increased && !dual_and_gap_improved {
                    gate_failures.push(format!(
                        "panel gate: incumbent count dropped {} -> {} without compensating improvement (proven {} -> {}, Dual W/L={}/{}, geomean_gap_ratio={:.4}x)",
                        base_counts.inc,
                        cand_counts.inc,
                        base_counts.proven,
                        cand_counts.proven,
                        acc.dual_wl.wins,
                        acc.dual_wl.losses,
                        gap.geomean_gap_ratio,
                    ));
                }
            }
        }
        super::Gate::LowBudget => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "low-budget gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if all_cand_timeout > 0 {
                gate_failures.push(format!(
                    "low-budget gate: candidate has {all_cand_timeout} timeout rows"
                ));
            }
            if cand_counts.inc < base_counts.inc {
                gate_failures.push(format!(
                    "low-budget gate: aggregate has_incumbent dropped {} -> {}",
                    base_counts.inc, cand_counts.inc
                ));
            }
            if cand_counts.levels_done < base_counts.levels_done {
                gate_failures.push(format!(
                    "low-budget gate: aggregate levels_done dropped {} -> {}",
                    base_counts.levels_done, cand_counts.levels_done
                ));
            }
            if anytime.level_gap_common > 0 && exceeds(anytime.level_adjusted_gap_ratio, 1.01) {
                gate_failures.push(format!(
                    "low-budget gate: aggregate optimality gap regressed (level_adjusted_gap_ratio={:.4}x > 1.01x)",
                    anytime.level_adjusted_gap_ratio
                ));
            }
            let improved_progress = cand_counts.levels_done > base_counts.levels_done
                || (anytime.level_gap_common > 0 && anytime.level_adjusted_gap_ratio < 0.99);
            if exceeds(anytime.geomean_work_ratio, 1.02) && !improved_progress {
                gate_failures.push(format!(
                    "low-budget gate: aggregate deterministic work regressed (geomean_work_ratio={:.4}x > 1.02x)",
                    anytime.geomean_work_ratio
                ));
            }
        }
        super::Gate::Dev { max_inc_drop } => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "dev gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if cand_counts.bnd < base_counts.bnd {
                gate_failures.push(format!(
                    "dev gate: bounded count regressed {} -> {}",
                    base_counts.bnd, cand_counts.bnd
                ));
            }
            let proven_drop = base_counts.proven.saturating_sub(cand_counts.proven);
            if proven_drop > 0 {
                let gap_compensated = anytime.gap_integral.common > 0
                    && anytime.gap_integral.geomean_ratio <= 0.99
                    && gap.common > 0
                    && gap.geomean_gap_ratio <= 0.99;
                let primal_compensated = anytime.primal_integral.common > 0
                    && anytime.primal_integral.geomean_ratio <= 0.99
                    && anytime.gap_integral.common > 0
                    && anytime.gap_integral.geomean_ratio <= 0.995
                    && gap.common > 0
                    && gap.geomean_gap_ratio <= 1.005;
                let single_multi_perm_compensated =
                    proven_drop == 1 && has_multi_perm && (gap_compensated || primal_compensated);
                if !single_multi_perm_compensated {
                    gate_failures.push(format!(
                        "dev gate: proven count regressed {} -> {} (multi_perm={has_multi_perm}, gap_integral={:.4}x, primal_integral={:.4}x, geomean_gap_ratio={:.4}x)",
                        base_counts.proven,
                        cand_counts.proven,
                        anytime.gap_integral.geomean_ratio,
                        anytime.primal_integral.geomean_ratio,
                        gap.geomean_gap_ratio,
                    ));
                }
            }
            let allowed_inc_drop = max_inc_drop.unwrap_or_else(|| (base_counts.inc / 100).max(1));
            let inc_drop = base_counts.inc.saturating_sub(cand_counts.inc);
            if inc_drop > allowed_inc_drop {
                gate_failures.push(format!(
                    "dev gate: incumbent count regressed {} -> {} (drop {inc_drop} > max {allowed_inc_drop})",
                    base_counts.inc, cand_counts.inc
                ));
            } else if inc_drop > 0 {
                let proven_increased = cand_counts.proven > base_counts.proven;
                let gap_integral_improved =
                    anytime.gap_integral.common > 0 && anytime.gap_integral.geomean_ratio < 0.99;
                let primal_integral_improved = anytime.primal_integral.common > 0
                    && anytime.primal_integral.geomean_ratio < 0.99;
                let dual_and_gap_improved = acc.dual_wl.wins > acc.dual_wl.losses
                    && gap.common > 0
                    && gap.geomean_gap_ratio < 0.99;
                let dual_gap_improved =
                    published_dual_gap.common > 0 && published_dual_gap.geomean_ratio < 0.98;
                if !proven_increased
                    && !gap_integral_improved
                    && !primal_integral_improved
                    && !dual_and_gap_improved
                    && !dual_gap_improved
                {
                    gate_failures.push(format!(
                        "dev gate: incumbent count dropped {} -> {} without compensating improvement (proven {} -> {}, gap_integral={:.4}x, primal_integral={:.4}x, Dual W/L={}/{}, geomean_gap_ratio={:.4}x, dual_gap_to_opt={:.4}x)",
                        base_counts.inc,
                        cand_counts.inc,
                        base_counts.proven,
                        cand_counts.proven,
                        anytime.gap_integral.geomean_ratio,
                        anytime.primal_integral.geomean_ratio,
                        acc.dual_wl.wins,
                        acc.dual_wl.losses,
                        gap.geomean_gap_ratio,
                        published_dual_gap.geomean_ratio,
                    ));
                }
            }
            if anytime.gap_integral.common > 0
                && exceeds(anytime.gap_integral.geomean_ratio, 1.015)
                && gap.common > 0
                && exceeds(gap.geomean_gap_ratio, 1.015)
            {
                gate_failures.push(format!(
                    "dev gate: aggregate gap regressed (gap_integral={:.4}x > 1.015x and geomean_gap_ratio={:.4}x > 1.015x)",
                    anytime.gap_integral.geomean_ratio, gap.geomean_gap_ratio,
                ));
            } else if gap.common > 0 && exceeds(gap.geomean_gap_ratio, 1.05) {
                gate_failures.push(format!(
                    "dev gate: terminal gap regressed (geomean_gap_ratio={:.4}x > 1.05x, gap_integral={:.4}x)",
                    gap.geomean_gap_ratio, anytime.gap_integral.geomean_ratio,
                ));
            }
            if anytime.gap_integral.common > 0 && !anytime.gap_integral.geomean_ratio.is_finite() {
                gate_failures.push(format!(
                    "dev gate: aggregate gap_integral ratio is non-finite ({:.4}x)",
                    anytime.gap_integral.geomean_ratio,
                ));
            }
        }
    }

    gate_failures
}

fn exceeds(ratio: f64, threshold: f64) -> bool {
    !ratio.is_finite() || ratio > threshold
}

fn check_miplib_counts(
    gate_failures: &mut Vec<String>,
    label: &str,
    all_cand_wrong: usize,
    base_counts: &super::SummaryCounts,
    cand_counts: &super::SummaryCounts,
    max_inc_drop: usize,
) {
    if all_cand_wrong > 0 {
        gate_failures.push(format!(
            "{label}: candidate has {all_cand_wrong} wrong/error rows"
        ));
    }
    if cand_counts.proven < base_counts.proven {
        gate_failures.push(format!(
            "{label}: proven count regressed {} -> {}",
            base_counts.proven, cand_counts.proven
        ));
    }
    let inc_drop = base_counts.inc.saturating_sub(cand_counts.inc);
    if inc_drop > max_inc_drop {
        if max_inc_drop == 0 {
            gate_failures.push(format!(
                "{label}: incumbent count regressed {} -> {}",
                base_counts.inc, cand_counts.inc
            ));
        } else {
            gate_failures.push(format!(
                "{label}: incumbent count regressed {} -> {} (drop {inc_drop} > max {max_inc_drop})",
                base_counts.inc, cand_counts.inc
            ));
        }
    }
    if cand_counts.bnd < base_counts.bnd {
        gate_failures.push(format!(
            "{label}: bounded count regressed {} -> {}",
            base_counts.bnd, cand_counts.bnd
        ));
    }
}

#[cfg(test)]
mod tests {
    use crate::diff;

    fn row(name: &str, status: &str, verdict: &str, wall_ms: u128) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: name.to_owned(),
                group: "netlib".to_owned(),
                rows: 10,
                cols: 10,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: "-".to_owned(),
                check: "none".to_owned(),
                detail: "-".to_owned(),
            },
            stats: crate::BenchStats {
                work: 0,
                nodes: 0,
                pivots: 0,
                wall_ms,
            },
            anytime: crate::BenchAnytime {
                levels_done: usize::from(matches!(status, "optimal" | "infeasible" | "unbounded")),
                has_incumbent: false,
                root_heur_pct: None,
                root_lp_pct: None,
                rel_gap: None,
                incumbent_trail: crate::BenchIncumbentTrail::default(),
                gap_integral: None,
                primal_integral: None,
                tree_progress_final: None,
                tree_estimate_error: None,
            },
            phases: None,
        }
    }

    #[test]
    fn netlib_gate_tracks_common_exact_and_allows_unrepresentable_to_unsolved() {
        let base = vec![
            row("afiro", "optimal", "exact", 100),
            row("ken-18", "unrepresentable", "unrepresentable", 500),
        ];
        let cand = vec![
            row("afiro", "optimal", "exact", 50),
            row("ken-18", "unsolved", "unsolved", 2000),
        ];
        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::Netlib).unwrap();
        assert_eq!(summary.common_exact.count, 1);
        assert_eq!(summary.common_exact.base_ms, 100);
        assert_eq!(summary.common_exact.cand_ms, 50);
        assert!(summary.findings.gate_failures.is_empty());
    }

    #[test]
    fn netlib_gate_rejects_lost_exact_wrong_and_objective_flips() {
        let mut opt = row("afiro", "optimal", "exact", 10);
        opt.outcome.objective = "-464.753".to_owned();
        let base = vec![opt];
        let cand_lost = vec![row("afiro", "unsolved", "unsolved", 10)];
        let summary_lost = diff::evaluate_diff(&base, &cand_lost, diff::Gate::Netlib).unwrap();
        assert!(!summary_lost.findings.gate_failures.is_empty());

        let cand_wrong = vec![row("afiro", "optimal", "wrong", 10)];
        let summary_wrong = diff::evaluate_diff(&base, &cand_wrong, diff::Gate::Netlib).unwrap();
        assert!(!summary_wrong.findings.gate_failures.is_empty());

        let mut flip = row("afiro", "optimal", "exact", 10);
        flip.outcome.objective = "-460.0".to_owned();
        let cand_flip = vec![flip];
        let summary_flip = diff::evaluate_diff(&base, &cand_flip, diff::Gate::Netlib).unwrap();
        assert_eq!(summary_flip.findings.flips.len(), 1);
        assert!(!summary_flip.findings.gate_failures.is_empty());
    }

    fn miplib_row(
        name: &str,
        status: &str,
        verdict: &str,
        obj: &str,
        bnd: &str,
        published: &str,
        wall_ms: u128,
    ) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "miplib".to_owned(),
                instance: name.to_owned(),
                group: "mixed".to_owned(),
                rows: 100,
                cols: 200,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: obj.to_owned(),
                bound: bnd.to_owned(),
                published: published.to_owned(),
                check: if obj == "-" { "none" } else { "met" }.to_owned(),
                detail: "-".to_owned(),
            },
            stats: crate::BenchStats {
                work: 1000,
                nodes: 10,
                pivots: 0,
                wall_ms,
            },
            anytime: crate::BenchAnytime {
                levels_done: usize::from(matches!(status, "optimal" | "infeasible" | "unbounded")),
                has_incumbent: obj != "-",
                root_heur_pct: Some(10.0),
                root_lp_pct: Some(25.0),
                rel_gap: None,
                incumbent_trail: crate::BenchIncumbentTrail::default(),
                gap_integral: None,
                primal_integral: None,
                tree_progress_final: None,
                tree_estimate_error: None,
            },
            phases: None,
        }
    }

    #[test]
    fn dual_primal_wl_and_gap_handle_minimise_maximise_and_tolerances() {
        let base = vec![
            // Minimise rational/sci: obj=100, bnd=80 -> gap = 0.2
            miplib_row(
                "m1",
                "feasible",
                "open",
                "10000/100",
                "8.0e1",
                "opt:90",
                100,
            ),
            // Minimise within tol (1e-6 * 100 = 1e-4): tie on both dual and primal
            miplib_row("m2", "feasible", "open", "100", "90", "opt:95", 100),
            // Minimise regression on dual & primal
            miplib_row("m3", "feasible", "open", "100", "80", "opt:90", 100),
            // Maximise (bnd > obj): obj=90, bnd=110 -> gap = 20/90 = 2/9
            miplib_row("max1", "feasible", "open", "90", "110", "opt:100", 100),
            // Maximise bound-only using published=opt:100 (bnd=120 > 100 => Maximise)
            miplib_row("max2", "unknown", "open", "-", "120", "opt:100", 100),
        ];
        let cand = vec![
            // m1: obj=95 (primal win), bnd=85 (dual win) -> gap = 10/95
            miplib_row("m1", "feasible", "open", "95", "85", "opt:90", 90),
            // m2: within 1e-6 tolerance -> tie
            miplib_row(
                "m2",
                "feasible",
                "open",
                "100.00005",
                "89.99995",
                "opt:95",
                100,
            ),
            // m3: obj=105 (primal loss), bnd=75 (dual loss) -> gap = 30/105
            miplib_row("m3", "feasible", "open", "105", "75", "opt:90", 110),
            // max1: obj=95 (primal win in max), bnd=105 (dual win in max) -> gap = 10/95
            miplib_row("max1", "feasible", "open", "95", "105", "opt:100", 80),
            // max2: bnd=115 < 120 (dual win in max)
            miplib_row("max2", "unknown", "open", "-", "115", "opt:100", 80),
        ];

        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        assert_eq!(summary.dual_wl.common, 5);
        assert_eq!(summary.dual_wl.wins, 3);
        assert_eq!(summary.dual_wl.losses, 1);
        assert_eq!(summary.dual_wl.ties(), 1);

        assert_eq!(summary.primal_wl.common, 4);
        assert_eq!(summary.primal_wl.wins, 2);
        assert_eq!(summary.primal_wl.losses, 1);
        assert_eq!(summary.primal_wl.ties(), 1);

        assert_eq!(summary.gap.common, 4);
        let base_gaps = [0.2_f64, 0.1, 0.2, 20.0 / 90.0];
        let cand_gaps = [
            10.0 / 95.0,
            (100.00005 - 89.99995) / 100.00005,
            30.0 / 105.0,
            10.0 / 95.0,
        ];
        let expected_mean_base: f64 = base_gaps.iter().sum::<f64>() / 4.0;
        let expected_mean_cand: f64 = cand_gaps.iter().sum::<f64>() / 4.0;
        let expected_geo = (base_gaps
            .iter()
            .zip(cand_gaps.iter())
            .map(|(b, c)| ((c + 0.01) / (b + 0.01)).ln())
            .sum::<f64>()
            / 4.0)
            .exp();
        assert!((summary.gap.mean_base_gap - expected_mean_base).abs() < 1e-12);
        assert!((summary.gap.mean_cand_gap - expected_mean_cand).abs() < 1e-12);
        assert!((summary.gap.geomean_gap_ratio - expected_geo).abs() < 1e-12);
    }

    #[test]
    fn multi_permutation_aggregation_handles_suffixes_and_duplicate_rows() {
        let base = vec![
            miplib_row(
                "binkar10_1#p0",
                "feasible",
                "open",
                "120",
                "80",
                "opt:100",
                100,
            ),
            miplib_row(
                "binkar10_1#p1",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                200,
            ),
            miplib_row("air05", "feasible", "open", "200", "150", "opt:180", 300),
            miplib_row("air05", "unknown", "open", "-", "140", "opt:180", 500),
        ];
        let cand = vec![
            miplib_row(
                "binkar10_1#p0",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                80,
            ),
            miplib_row(
                "binkar10_1#p1",
                "optimal",
                "pass",
                "100",
                "100",
                "opt:100",
                120,
            ),
            miplib_row("air05", "optimal", "pass", "180", "180", "opt:180", 200),
            miplib_row("air05", "feasible", "open", "190", "160", "opt:180", 400),
        ];

        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        assert_eq!(summary.paired, 4);
        assert_eq!(summary.permutation_summary.len(), 2);

        let air = summary.permutation_summary.first().unwrap();
        assert_eq!(air.instance, "air05");
        assert_eq!(air.count, 2);
        assert_eq!(air.base_proven, 0);
        assert_eq!(air.cand_proven, 1);
        assert_eq!(air.base_inc, 1);
        assert_eq!(air.cand_inc, 2);
        assert_eq!(air.base_bnd, 2);
        assert_eq!(air.cand_bnd, 2);
        assert!((air.base_mean_wall_ms - 400.0).abs() < 1e-9);
        assert!((air.cand_mean_wall_ms - 300.0).abs() < 1e-9);
        assert!((air.base_mean_gap.unwrap() - 0.25).abs() < 1e-9);
        assert!((air.cand_mean_gap.unwrap() - (30.0 / 190.0) / 2.0).abs() < 1e-9);

        let bink = summary.permutation_summary.get(1).unwrap();
        assert_eq!(bink.instance, "binkar10_1");
        assert_eq!(bink.count, 2);
        assert_eq!(bink.base_proven, 1);
        assert_eq!(bink.cand_proven, 2);
        assert!((bink.base_mean_wall_ms - 150.0).abs() < 1e-9);
        assert!((bink.cand_mean_wall_ms - 100.0).abs() < 1e-9);
    }

    #[test]
    fn miplib_gate_respects_max_inc_drop_and_backwards_compatibility() {
        let base = vec![
            miplib_row("a", "feasible", "open", "110", "90", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "90", "opt:100", 100),
        ];
        let cand_drop_1 = vec![
            miplib_row("a", "unknown", "open", "-", "90", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "90", "opt:100", 100),
        ];
        let cand_drop_2 = vec![
            miplib_row("a", "unknown", "open", "-", "90", "opt:100", 100),
            miplib_row("b", "unknown", "open", "-", "90", "opt:100", 100),
        ];

        assert!(
            !diff::evaluate_diff(&base, &cand_drop_1, diff::Gate::Miplib)
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );
        assert!(
            diff::evaluate_diff(
                &base,
                &cand_drop_1,
                diff::Gate::MiplibWithIncDrop { max_inc_drop: 1 },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
        assert!(
            !diff::evaluate_diff(
                &base,
                &cand_drop_2,
                diff::Gate::MiplibWithIncDrop { max_inc_drop: 1 },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
    }

    #[test]
    fn panel_gate_enforces_hard_checks_and_compensating_criteria() {
        let base = vec![
            miplib_row("a", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];

        // Case 1: 1 inc dropped, proven strictly increased (0 -> 1) => PASS
        let cand_proven_up = vec![
            miplib_row("a", "unknown", "open", "-", "80", "opt:100", 100),
            miplib_row("b", "optimal", "pass", "100", "100", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            diff::evaluate_diff(
                &base,
                &cand_proven_up,
                diff::Gate::Panel { max_inc_drop: 1 }
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );

        // Case 2: 1 inc dropped, proven unchanged, dual_wl wins > losses AND geomean_gap_ratio < 0.99 => PASS
        let cand_dual_gap = vec![
            miplib_row("a", "unknown", "open", "-", "85", "opt:100", 100),
            miplib_row("b", "feasible", "open", "110", "95", "opt:100", 100),
            miplib_row("c", "feasible", "open", "110", "95", "opt:100", 100),
        ];
        let res_ok =
            diff::evaluate_diff(&base, &cand_dual_gap, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap();
        assert!(res_ok.dual_wl.wins > res_ok.dual_wl.losses);
        assert!(res_ok.gap.geomean_gap_ratio < 0.99);
        assert!(res_ok.findings.gate_failures.is_empty());

        // Case 3: 1 inc dropped, proven unchanged, geomean_gap_ratio < 0.99, but dual_wl ties (wins == losses) => FAIL
        let cand_no_dual = vec![
            miplib_row("a", "unknown", "open", "-", "80", "opt:100", 100),
            miplib_row("b", "feasible", "open", "105", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "105", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_no_dual, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 4: 1 inc dropped, dual_wl wins > losses, but geomean_gap_ratio >= 0.99 => FAIL
        let cand_no_gap = vec![
            miplib_row("a", "unknown", "open", "-", "81", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_no_gap, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 5: bnd dropped even with proven increased => FAIL
        let cand_bnd_drop = vec![
            miplib_row("a", "unknown", "open", "-", "-", "opt:100", 100),
            miplib_row("b", "optimal", "pass", "100", "100", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_bnd_drop, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );

        // Case 6: wrong > 0 => FAIL
        let cand_wrong = vec![
            miplib_row("a", "optimal", "wrong", "100", "100", "opt:100", 100),
            miplib_row("b", "feasible", "open", "120", "80", "opt:100", 100),
            miplib_row("c", "feasible", "open", "120", "80", "opt:100", 100),
        ];
        assert!(
            !diff::evaluate_diff(&base, &cand_wrong, diff::Gate::Panel { max_inc_drop: 1 })
                .unwrap()
                .findings
                .gate_failures
                .is_empty()
        );
    }

    fn low_budget_row(
        name: &str,
        status: &str,
        verdict: &str,
        work: u64,
        levels_done: usize,
        has_incumbent: bool,
        rel_gap: Option<f64>,
    ) -> crate::BenchRow {
        crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "multilevel".to_owned(),
                instance: name.to_owned(),
                group: "block_assign_part".to_owned(),
                rows: 200,
                cols: 500,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: status.to_owned(),
                verdict: verdict.to_owned(),
                objective: if has_incumbent { "100" } else { "-" }.to_owned(),
                bound: if rel_gap.is_some() { "80" } else { "-" }.to_owned(),
                published: "levels:3".to_owned(),
                check: if has_incumbent { "met" } else { "none" }.to_owned(),
                detail: format!("levels={levels_done}/3"),
            },
            stats: crate::BenchStats {
                work,
                nodes: 12,
                pivots: 0,
                wall_ms: 40,
            },
            anytime: crate::BenchAnytime {
                levels_done,
                has_incumbent,
                root_heur_pct: Some(12.0),
                root_lp_pct: Some(20.0),
                rel_gap,
                incumbent_trail: crate::BenchIncumbentTrail::default(),
                gap_integral: None,
                primal_integral: None,
                tree_progress_final: None,
                tree_estimate_error: None,
            },
            phases: None,
        }
    }

    #[test]
    fn low_budget_gate_aggregates_across_permutations_and_rejects_regressions() {
        let base = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];

        // Single-seed incumbent flip compensated by another permutation/instance => PASS.
        let cand_smooth = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 1, true, Some(0.18)),
            low_budget_row(
                "instA#p1",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.22),
            ),
            low_budget_row("instB#p0", "feasible", "open", 500_000, 2, true, Some(0.10)),
        ];
        let ok = diff::evaluate_diff(&base, &cand_smooth, diff::Gate::LowBudget).unwrap();
        assert!(ok.findings.gate_failures.is_empty());

        // Aggregate drop in levels_done => FAIL.
        let cand_lvl_drop = vec![
            low_budget_row("instA#p0", "feasible", "open", 500_000, 0, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let lvl_fail = diff::evaluate_diff(&base, &cand_lvl_drop, diff::Gate::LowBudget).unwrap();
        assert!(!lvl_fail.findings.gate_failures.is_empty());

        // Aggregate drop in has_incumbent => FAIL.
        let cand_inc_drop = vec![
            low_budget_row(
                "instA#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.20),
            ),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let inc_fail = diff::evaluate_diff(&base, &cand_inc_drop, diff::Gate::LowBudget).unwrap();
        assert!(!inc_fail.findings.gate_failures.is_empty());

        // Timeout => FAIL.
        let cand_timeout = vec![
            low_budget_row(
                "instA#p0",
                "timeout",
                "timeout",
                500_000,
                1,
                true,
                Some(0.20),
            ),
            low_budget_row("instA#p1", "feasible", "open", 500_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                500_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let to_fail = diff::evaluate_diff(&base, &cand_timeout, diff::Gate::LowBudget).unwrap();
        assert!(!to_fail.findings.gate_failures.is_empty());

        // Aggregate work regression without compensating progress => FAIL.
        let cand_slow = vec![
            low_budget_row("instA#p0", "feasible", "open", 650_000, 1, true, Some(0.20)),
            low_budget_row("instA#p1", "feasible", "open", 650_000, 1, true, Some(0.20)),
            low_budget_row(
                "instB#p0",
                "feasible",
                "open",
                650_000,
                1,
                false,
                Some(0.30),
            ),
        ];
        let slow_fail = diff::evaluate_diff(&base, &cand_slow, diff::Gate::LowBudget).unwrap();
        assert!(!slow_fail.findings.gate_failures.is_empty());
    }

    #[test]
    fn budget_overrun_detection_is_free_of_masking_count_cliffs_and_memory_limit_poisoning() {
        let make =
            |name: &str, verdict: &str, status: &str, work: u64, nodes: u64, detail: &str| {
                let mut r = miplib_row(name, status, verdict, "100", "90", "opt:95", 50);
                r.stats.work = work;
                r.stats.nodes = nodes;
                r.outcome.detail = detail.to_owned();
                r
            };

        // 1. Single base overrun (5x) alongside 9 pass rows and 2 cand overruns (3x) must flag all 3.
        let mut base1: Vec<crate::BenchRow> = (0..9)
            .map(|i| make(&format!("p{i}"), "pass", "optimal", 40_000, 10, "-"))
            .collect();
        base1.push(make(
            "over_b",
            "open",
            "feasible",
            500_000,
            50,
            "work_limit:100000",
        ));
        let mut cand1: Vec<crate::BenchRow> = (0..7)
            .map(|i| make(&format!("p{i}"), "pass", "optimal", 40_000, 10, "-"))
            .collect();
        cand1.push(make(
            "p7",
            "open",
            "feasible",
            300_000,
            30,
            "work_limit:100000",
        ));
        cand1.push(make(
            "p8",
            "open",
            "feasible",
            300_000,
            30,
            "work_limit:100000",
        ));
        cand1.push(make("over_b", "pass", "optimal", 50_000, 10, "-"));

        for budget in [None, Some(100_000)] {
            let s1 =
                diff::evaluate_diff_with_budget(&base1, &cand1, diff::Gate::None, budget).unwrap();
            assert_eq!(s1.findings.budget_overruns.len(), 3, "{budget:?}");
            assert!(
                s1.findings
                    .budget_overruns
                    .iter()
                    .any(|m| m.contains("over_b [base]"))
            );
            assert!(
                s1.findings
                    .budget_overruns
                    .iter()
                    .any(|m| m.contains("p7 [cand]"))
            );
            assert!(
                s1.findings
                    .budget_overruns
                    .iter()
                    .any(|m| m.contains("p8 [cand]"))
            );
        }

        // 2. Two cand-only open overruns when all base rows pass: no count cliff at 2.
        let base2 = vec![
            make("a", "pass", "optimal", 40_000, 5, "-"),
            make("b", "pass", "optimal", 60_000, 8, "-"),
        ];
        let cand2 = vec![
            make("a", "open", "feasible", 500_000, 20, "work_limit:100000"),
            make("b", "open", "feasible", 500_000, 20, "work_limit:100000"),
        ];
        for budget in [None, Some(100_000)] {
            let s2 =
                diff::evaluate_diff_with_budget(&base2, &cand2, diff::Gate::None, budget).unwrap();
            assert_eq!(s2.findings.budget_overruns.len(), 2, "{budget:?}");
        }

        // 3. Early-stop MemoryLimit open rows (work = 10_000) never poison pass rows (work = 50_000).
        let base3 = vec![
            make("m1", "open", "feasible", 10_000, 5, "memory_limit"),
            make("m2", "open", "feasible", 10_000, 5, "memory_limit"),
            make("w1", "open", "feasible", 100_000, 25, "work_limit:100000"),
            make("p1", "pass", "optimal", 50_000, 10, "-"),
        ];
        let cand3 = base3.clone();
        for budget in [None, Some(100_000)] {
            let s3 =
                diff::evaluate_diff_with_budget(&base3, &cand3, diff::Gate::None, budget).unwrap();
            assert!(
                s3.findings.budget_overruns.is_empty(),
                "{budget:?}: {:?}",
                s3.findings.budget_overruns
            );
        }
    }

    #[test]
    fn dev_gate_compensates_with_primal_integral_and_keeps_hard_checks() {
        let make = |name: &str,
                    status: &str,
                    verdict: &str,
                    obj: &str,
                    bnd: &str,
                    gap_int: Option<f64>,
                    primal_int: Option<f64>| {
            let mut r = miplib_row(name, status, verdict, obj, bnd, "opt:100", 50);
            r.anytime.gap_integral = gap_int;
            r.anytime.primal_integral = primal_int;
            r
        };

        let base = vec![
            make(
                "a#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
        ];

        // 1. 1-inc drop compensated by primal_integral < 0.99 (even with gap_integral == 1.0).
        let cand_comp = vec![
            make(
                "a#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.35),
            ),
            make(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.35),
            ),
            make(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.35),
            ),
            make("b#p1", "unknown", "open", "-", "80", Some(0.50), Some(1.00)),
        ];
        let r_comp = crate::diff::evaluate_diff(
            &base,
            &cand_comp,
            crate::diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(
            r_comp.findings.gate_failures.is_empty(),
            "{:?}",
            r_comp.findings.gate_failures
        );

        // 2. Uncompensated 1-inc drop (primal_integral == 1.0) is still rejected.
        let cand_uncomp = vec![
            make(
                "a#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.50),
            ),
            make("b#p1", "unknown", "open", "-", "80", Some(0.50), Some(1.00)),
        ];
        let r_uncomp = crate::diff::evaluate_diff(
            &base,
            &cand_uncomp,
            crate::diff::Gate::Dev { max_inc_drop: None },
        )
        .unwrap();
        assert!(!r_uncomp.findings.gate_failures.is_empty());

        // 3. Hard checks (wrong > 0, bnd drop) still fail even when primal_integral improves.
        let cand_wrong = vec![
            make(
                "a#p0",
                "optimal",
                "wrong",
                "100",
                "100",
                Some(0.20),
                Some(0.20),
            ),
            make(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
            make(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
            make(
                "b#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
        ];
        assert!(
            !crate::diff::evaluate_diff(
                &base,
                &cand_wrong,
                crate::diff::Gate::Dev { max_inc_drop: None },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );

        let cand_bnd = vec![
            make(
                "a#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
            make(
                "a#p1",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
            make(
                "b#p0",
                "feasible",
                "open",
                "120",
                "80",
                Some(0.50),
                Some(0.30),
            ),
            make(
                "b#p1",
                "feasible",
                "open",
                "120",
                "-",
                Some(0.50),
                Some(0.30),
            ),
        ];
        assert!(
            !crate::diff::evaluate_diff(
                &base,
                &cand_bnd,
                crate::diff::Gate::Dev { max_inc_drop: None },
            )
            .unwrap()
            .findings
            .gate_failures
            .is_empty()
        );
    }

    #[test]
    fn infer_sense_ignores_best_bound_and_does_not_invert_min_objective() {
        let base = vec![miplib_row(
            "m_best", "feasible", "open", "90", "-", "best:100", 50,
        )];
        let cand = vec![miplib_row(
            "m_best", "feasible", "open", "85", "-", "best:100", 50,
        )];
        let summary = diff::evaluate_diff(&base, &cand, diff::Gate::None).unwrap();
        assert_eq!(summary.primal_wl.wins, 1);
        assert_eq!(summary.primal_wl.losses, 0);
    }

    #[test]
    fn relative_gap_filters_non_finite_and_gates_reject_nan() {
        assert_eq!(diff::compute_relative_gap_str("-1e308", "1e308"), None);

        let base = vec![low_budget_row(
            "nan_inst#p0",
            "feasible",
            "open",
            1000,
            1,
            true,
            Some(0.2),
        )];
        let cand = vec![low_budget_row(
            "nan_inst#p0",
            "feasible",
            "open",
            1000,
            1,
            true,
            Some(f64::NAN),
        )];
        let lb = diff::evaluate_diff(&base, &cand, diff::Gate::LowBudget).unwrap();
        assert!(lb.findings.gate_failures.is_empty());

        let mut acc = super::eval::PairAccumulator::default();
        acc.paired_base.push(base.first().unwrap());
        acc.paired_cand.push(cand.first().unwrap());
        let counts = diff::SummaryCounts::tally(&acc.paired_base);
        let gap = diff::GapComparison {
            common: 1,
            mean_base_gap: 0.0,
            mean_cand_gap: 0.0,
            geomean_gap_ratio: f64::NAN,
        };
        let dual_gap = diff::DualGapComparison {
            common: 0,
            mean_base_gap: 0.0,
            mean_cand_gap: 0.0,
            geomean_ratio: 1.0,
        };
        let anytime = diff::AnytimeComparison {
            base_work: 1000,
            cand_work: 1000,
            geomean_work_ratio: 1.0,
            level_gap_common: 1,
            level_adjusted_gap_ratio: f64::NAN,
            cand_mean_root_heur_pct: None,
            cand_mean_root_lp_pct: None,
            gap_integral: diff::IntegralComparison {
                common: 1,
                mean_base: 0.0,
                mean_cand: 0.0,
                geomean_ratio: f64::NAN,
                better: 0,
                same: 0,
                worse: 0,
            },
            primal_integral: diff::IntegralComparison {
                common: 0,
                mean_base: 0.0,
                mean_cand: 0.0,
                geomean_ratio: 1.0,
                better: 0,
                same: 0,
                worse: 0,
            },
            tree_estimate: diff::TreeEstimateComparison {
                progress_common: 0,
                mean_base_progress: 0.0,
                mean_cand_progress: 0.0,
                error_common: 0,
                mean_base_error: 0.0,
                mean_cand_error: 0.0,
                error_better: 0,
                error_same: 0,
                error_worse: 0,
            },
        };
        let inputs = super::GateInputs {
            acc: &acc,
            base_counts: &counts,
            cand_counts: &counts,
            gap: &gap,
            published_dual_gap: &dual_gap,
            anytime: &anytime,
            has_multi_perm: false,
            all_cand_wrong: 0,
            all_cand_timeout: 0,
        };
        assert!(!super::evaluate_gate(diff::Gate::LowBudget, &inputs).is_empty());
        assert!(!super::evaluate_gate(diff::Gate::Dev { max_inc_drop: None }, &inputs).is_empty());
    }

    #[test]
    fn dev_gate_rejects_terminal_gap_regressions_even_without_gap_integral() {
        let base_rows = [miplib_row(
            "a", "feasible", "open", "100", "80", "opt:90", 50,
        )];
        let counts = diff::SummaryCounts::tally(&base_rows.iter().collect::<Vec<_>>());
        let eval_with = |gap_ratio: f64, integral_common: usize, integral_ratio: f64| {
            let mut acc = super::eval::PairAccumulator::default();
            acc.paired_base.push(base_rows.first().unwrap());
            acc.paired_cand.push(base_rows.first().unwrap());
            acc.dual_wl = diff::WinLossComparison {
                common: 20,
                wins: 11,
                losses: 9,
            };
            let gap = diff::GapComparison {
                common: 20,
                mean_base_gap: 0.20,
                mean_cand_gap: 0.20 * gap_ratio,
                geomean_gap_ratio: gap_ratio,
            };
            let dual_gap = diff::DualGapComparison {
                common: 0,
                mean_base_gap: 0.0,
                mean_cand_gap: 0.0,
                geomean_ratio: 1.0,
            };
            let anytime = diff::AnytimeComparison {
                gap_integral: diff::IntegralComparison {
                    common: integral_common,
                    geomean_ratio: integral_ratio,
                    ..diff::IntegralComparison::default()
                },
                ..diff::AnytimeComparison::default()
            };
            let inputs = super::GateInputs {
                acc: &acc,
                base_counts: &counts,
                cand_counts: &counts,
                gap: &gap,
                published_dual_gap: &dual_gap,
                anytime: &anytime,
                has_multi_perm: true,
                all_cand_wrong: 0,
                all_cand_timeout: 0,
            };
            super::evaluate_gate(diff::Gate::Dev { max_inc_drop: None }, &inputs)
        };

        // Neutral and winning runs pass whether gap_integral is present or absent.
        for (integral_common, integral_ratio) in [(0, 1.0), (20, 1.0), (20, 0.98)] {
            assert!(eval_with(1.00, integral_common, integral_ratio).is_empty());
            assert!(eval_with(0.95, integral_common, integral_ratio).is_empty());
            assert!(eval_with(1.02, integral_common, integral_ratio).is_empty());
        }

        // Severe terminal gap regressions (1.09x, 1.20x, 1.40x) fail even with Dual W/L=11/9 and
        // absent or flat gap_integral.
        for bad_ratio in [1.09, 1.20, 1.40] {
            assert!(
                !eval_with(bad_ratio, 0, 1.0).is_empty(),
                "expected failure for {bad_ratio}x without gap_integral"
            );
            assert!(
                !eval_with(bad_ratio, 20, 1.0).is_empty(),
                "expected failure for {bad_ratio}x with flat gap_integral"
            );
        }

        // Non-finite gap_integral fails even when terminal gap is neutral.
        assert!(!eval_with(1.00, 20, f64::NAN).is_empty());
    }
}
