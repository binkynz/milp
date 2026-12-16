//! Console reporting for `milp-bench diff`.

pub(super) fn print_diff_summary(
    summary: &super::DiffSummary,
    base_total: usize,
    cand_total: usize,
) {
    println!(
        "paired: {} instances (base={}, cand={})",
        summary.paired, base_total, cand_total
    );
    println!(
        "base: exact={} proven={} inc={} bnd={} levels_done={} wrong={} timeout={}",
        summary.base_counts.exact,
        summary.base_counts.proven,
        summary.base_counts.inc,
        summary.base_counts.bnd,
        summary.base_counts.levels_done,
        summary.base_counts.wrong,
        summary.base_counts.timeout
    );
    println!(
        "cand: exact={} proven={} inc={} bnd={} levels_done={} wrong={} timeout={}",
        summary.cand_counts.exact,
        summary.cand_counts.proven,
        summary.cand_counts.inc,
        summary.cand_counts.bnd,
        summary.cand_counts.levels_done,
        summary.cand_counts.wrong,
        summary.cand_counts.timeout
    );
    println!(
        "geomean_wall_ratio (shifted +10ms): {:.4}x",
        summary.geomean_wall_ratio
    );
    let common_ratio = if summary.common_exact.base_ms > 0 {
        (summary.common_exact.cand_ms as f64) / (summary.common_exact.base_ms as f64)
    } else {
        1.0
    };
    println!(
        "common_exact_ms: n={} base={}ms cand={}ms ratio={:.4}x geomean_ratio={:.4}x",
        summary.common_exact.count,
        summary.common_exact.base_ms,
        summary.common_exact.cand_ms,
        common_ratio,
        summary.common_exact.geomean_ratio
    );
    println!(
        "Dual W/L={}/{} (common={} ties={})",
        summary.dual_wl.wins,
        summary.dual_wl.losses,
        summary.dual_wl.common,
        summary.dual_wl.ties()
    );
    println!(
        "Primal W/L={}/{} (common={} ties={})",
        summary.primal_wl.wins,
        summary.primal_wl.losses,
        summary.primal_wl.common,
        summary.primal_wl.ties()
    );
    println!(
        "geomean_gap_ratio (shifted +0.01): {:.4}x (n={}, mean_base_gap={:.4}, mean_cand_gap={:.4})",
        summary.gap.geomean_gap_ratio,
        summary.gap.common,
        summary.gap.mean_base_gap,
        summary.gap.mean_cand_gap
    );
    if summary.published_dual_gap.common > 0 {
        println!(
            "dual_gap_to_opt (shifted +0.01): {:.4}x (n={}, mean_base_gap={:.4}, mean_cand_gap={:.4})",
            summary.published_dual_gap.geomean_ratio,
            summary.published_dual_gap.common,
            summary.published_dual_gap.mean_base_gap,
            summary.published_dual_gap.mean_cand_gap
        );
    }
    let root_heur_str = summary
        .anytime
        .cand_mean_root_heur_pct
        .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}%"));
    let root_lp_str = summary
        .anytime
        .cand_mean_root_lp_pct
        .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}%"));
    println!(
        "anytime: geomean_work_ratio={:.4}x level_gap_ratio={:.4}x (n={}) cand_root_heur_pct={} cand_root_lp_pct={}",
        summary.anytime.geomean_work_ratio,
        summary.anytime.level_adjusted_gap_ratio,
        summary.anytime.level_gap_common,
        root_heur_str,
        root_lp_str,
    );
    print_integral_line("gap_integral", &summary.anytime.gap_integral);
    print_integral_line("primal_integral", &summary.anytime.primal_integral);
    let te = &summary.anytime.tree_estimate;
    if te.progress_common > 0 {
        println!(
            "tree_progress_final: n={} mean_base={:.4} mean_cand={:.4}",
            te.progress_common, te.mean_base_progress, te.mean_cand_progress
        );
    }
    if te.error_common > 0 {
        println!(
            "tree_estimate_error: n={} mean_base={:.4} mean_cand={:.4} better/same/worse={}/{}/{}",
            te.error_common,
            te.mean_base_error,
            te.mean_cand_error,
            te.error_better,
            te.error_same,
            te.error_worse
        );
    }

    if !summary.permutation_summary.is_empty() {
        let n_inst = summary.permutation_summary.len();
        let total_rows: usize = summary.permutation_summary.iter().map(|p| p.count).sum();
        let base_proven: usize = summary
            .permutation_summary
            .iter()
            .map(|p| p.base_proven)
            .sum();
        let cand_proven: usize = summary
            .permutation_summary
            .iter()
            .map(|p| p.cand_proven)
            .sum();
        println!(
            "per_instance (multi-perm, instances={n_inst}, rows={total_rows}, proven={base_proven}/{total_rows}->{cand_proven}/{total_rows}):"
        );
        for inst in &summary.permutation_summary {
            let base_gap_str = inst
                .base_mean_gap
                .map_or_else(|| "-".to_owned(), |g| format!("{g:.4}"));
            let cand_gap_str = inst
                .cand_mean_gap
                .map_or_else(|| "-".to_owned(), |g| format!("{g:.4}"));
            println!(
                "  {}/{}: n={} proven={}/{}->{}/{} inc={}/{}->{}/{} bnd={}/{}->{}/{} mean_wall_ms={:.1}->{:.1} mean_gap={}->{}",
                inst.suite,
                inst.instance,
                inst.count,
                inst.base_proven,
                inst.count,
                inst.cand_proven,
                inst.count,
                inst.base_inc,
                inst.count,
                inst.cand_inc,
                inst.count,
                inst.base_bnd,
                inst.count,
                inst.cand_bnd,
                inst.count,
                inst.base_mean_wall_ms,
                inst.cand_mean_wall_ms,
                base_gap_str,
                cand_gap_str,
            );
        }
    }

    if !summary.findings.gains.is_empty() {
        println!("gains ({}):", summary.findings.gains.len());
        for line in &summary.findings.gains {
            println!("{line}");
        }
    }
    if !summary.findings.losses.is_empty() {
        println!("losses ({}):", summary.findings.losses.len());
        for line in &summary.findings.losses {
            println!("{line}");
        }
    }
    if !summary.findings.flips.is_empty() {
        println!("flips ({}):", summary.findings.flips.len());
        for line in &summary.findings.flips {
            println!("{line}");
        }
    }
    if !summary.findings.budget_overruns.is_empty() {
        println!(
            "budget_overruns ({}):",
            summary.findings.budget_overruns.len()
        );
        for line in &summary.findings.budget_overruns {
            println!("{line}");
        }
    }
}

fn print_integral_line(label: &str, cmp: &super::IntegralComparison) {
    if cmp.common == 0 {
        return;
    }
    println!(
        "{label}: n={} mean_base={:.6} mean_cand={:.6} geomean_ratio(+1e-3)={:.4}x better/same/worse={}/{}/{}",
        cmp.common,
        cmp.mean_base,
        cmp.mean_cand,
        cmp.geomean_ratio,
        cmp.better,
        cmp.same,
        cmp.worse
    );
}
