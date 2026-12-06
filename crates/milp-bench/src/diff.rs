//! Paired benchmark ledger comparison (`milp-bench diff`) and Netlib/MIPLIB regression gates.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

/// Aggregate summary counters across a paired set of benchmark rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryCounts {
    /// Total rows tallied.
    pub total: usize,
    /// Rows with `verdict == "exact"`.
    pub exact: usize,
    /// Rows with `verdict == "exact"` or `"pass"`.
    pub proven: usize,
    /// Rows with a finite primal objective.
    pub inc: usize,
    /// Rows with a finite dual bound.
    pub bnd: usize,
    /// Rows with `verdict == "wrong"` or `"error"`.
    pub wrong: usize,
    /// Rows with `timeout` status/verdict.
    pub timeout: usize,
}

impl SummaryCounts {
    /// Creates zeroed [`SummaryCounts`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0,
            exact: 0,
            proven: 0,
            inc: 0,
            bnd: 0,
            wrong: 0,
            timeout: 0,
        }
    }

    fn tally(rows: &[&crate::BenchRow]) -> Self {
        let mut c = Self {
            total: rows.len(),
            ..Self::new()
        };
        for r in rows {
            if r.outcome.verdict == "exact" {
                c.exact += 1;
            }
            if matches!(r.outcome.verdict.as_str(), "exact" | "pass") {
                c.proven += 1;
            }
            if r.outcome.objective != "-" && !r.outcome.objective.is_empty() {
                c.inc += 1;
            }
            if r.outcome.bound != "-" && !r.outcome.bound.is_empty() {
                c.bnd += 1;
            }
            if r.is_wrong() {
                c.wrong += 1;
            }
            if r.outcome.verdict == "timeout" || r.outcome.status == "timeout" {
                c.timeout += 1;
            }
        }
        c
    }
}

/// Parses a unified benchmark TSV ledger file into [`crate::BenchRow`] entries.
pub fn read_tsv(path: &Path) -> Result<Vec<crate::BenchRow>, crate::BenchError> {
    let text = fs::read_to_string(path).map_err(|source| crate::BenchError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("suite\t") {
            saw_header = true;
            continue;
        }
        rows.push(crate::BenchRow::parse_tsv_line(line, idx + 1)?);
    }

    Ok(rows)
}

/// Regression gate applied by [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gate {
    /// Report paired metrics without asserting a suite gate.
    #[default]
    None,
    /// Enforce Netlib exact-count and no-loss regression checks.
    Netlib,
    /// Enforce MIPLIB proven/incumbent/bounded/wrong regression checks.
    Miplib,
}

/// Wall-clock timing comparison over instances verified `exact` in both ledgers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExactComparison {
    /// Number of paired instances verified `exact` in both ledgers.
    pub count: usize,
    /// Total base wall-clock milliseconds across commonly exact instances.
    pub base_ms: u128,
    /// Total candidate wall-clock milliseconds across commonly exact instances.
    pub cand_ms: u128,
    /// Shifted geometric mean wall-clock ratio across commonly exact instances.
    pub geomean_ratio: f64,
}

/// Gains, losses, objective/feasibility flips, and gate violations collected by [`evaluate_diff`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiffFindings {
    /// Formatted outcome improvements from base to candidate.
    pub gains: Vec<String>,
    /// Formatted outcome regressions from base to candidate.
    pub losses: Vec<String>,
    /// Formatted objective/status flips detected between base and candidate.
    pub flips: Vec<String>,
    /// Descriptions of violated gate assertions, empty when passing.
    pub gate_failures: Vec<String>,
}

/// Summary of a paired ledger comparison.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct DiffSummary {
    /// Number of paired `(suite, instance)` rows present in both ledgers.
    pub paired: usize,
    /// Aggregate outcome counts for the base ledger across paired instances.
    pub base_counts: SummaryCounts,
    /// Aggregate outcome counts for the candidate ledger across paired instances.
    pub cand_counts: SummaryCounts,
    /// Shifted geometric mean wall-clock ratio (`(cand + 10ms) / (base + 10ms)`) over paired rows.
    pub geomean_wall_ratio: f64,
    /// Timing and count breakdown over instances verified `exact` in both ledgers.
    pub common_exact: ExactComparison,
    /// Per-instance gains, losses, flips, and gate violations.
    pub findings: DiffFindings,
}

/// Evaluates paired benchmark rows and optional regression gate checks.
pub fn evaluate_diff(
    base_rows: &[crate::BenchRow],
    cand_rows: &[crate::BenchRow],
    gate: Gate,
) -> Result<DiffSummary, crate::BenchError> {
    let base_map: BTreeMap<(String, String), &crate::BenchRow> = base_rows
        .iter()
        .map(|r| ((r.id.suite.clone(), r.id.instance.clone()), r))
        .collect();
    let cand_map: BTreeMap<(String, String), &crate::BenchRow> = cand_rows
        .iter()
        .map(|r| ((r.id.suite.clone(), r.id.instance.clone()), r))
        .collect();

    let mut paired_base = Vec::new();
    let mut paired_cand = Vec::new();
    let mut gains = Vec::new();
    let mut losses = Vec::new();
    let mut flips = Vec::new();
    let mut wall_log_sum = 0.0_f64;
    let mut wall_pairs = 0_usize;
    let mut common_exact_count = 0_usize;
    let mut common_exact_base_ms = 0_u128;
    let mut common_exact_cand_ms = 0_u128;
    let mut common_exact_log_sum = 0.0_f64;

    for (key, b) in &base_map {
        let Some(c) = cand_map.get(key) else {
            continue;
        };
        let label = format!("{}/{}", key.0, key.1);
        paired_base.push(*b);
        paired_cand.push(*c);

        let b_ms = (b.stats.wall_ms as f64) + 10.0;
        let c_ms = (c.stats.wall_ms as f64) + 10.0;
        let ratio_ln = (c_ms / b_ms).ln();
        wall_log_sum += ratio_ln;
        wall_pairs += 1;

        if b.outcome.verdict == "exact" && c.outcome.verdict == "exact" {
            common_exact_count += 1;
            common_exact_base_ms = common_exact_base_ms.saturating_add(b.stats.wall_ms);
            common_exact_cand_ms = common_exact_cand_ms.saturating_add(c.stats.wall_ms);
            common_exact_log_sum += ratio_ln;
        }

        if let Some(flip_msg) = detect_flip(&label, b, c) {
            flips.push(flip_msg);
        }

        let b_rank = row_rank(b);
        let c_rank = row_rank(c);
        if c_rank > b_rank {
            gains.push(format!(
                "  + {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.outcome.status,
                b.outcome.verdict,
                c.outcome.status,
                c.outcome.verdict,
                b.stats.wall_ms,
                c.stats.wall_ms
            ));
        } else if c_rank < b_rank {
            losses.push(format!(
                "  - {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.outcome.status,
                b.outcome.verdict,
                c.outcome.status,
                c.outcome.verdict,
                b.stats.wall_ms,
                c.stats.wall_ms
            ));
        }
    }

    if paired_base.is_empty() {
        return Err(crate::BenchError::Ledger(
            "no overlapping instances between base and candidate ledgers".to_owned(),
        ));
    }

    let base_counts = SummaryCounts::tally(&paired_base);
    let cand_counts = SummaryCounts::tally(&paired_cand);
    let geomean_wall_ratio = if wall_pairs > 0 {
        (wall_log_sum / (wall_pairs as f64)).exp()
    } else {
        1.0
    };
    let common_exact_geomean_ratio = if common_exact_count > 0 {
        (common_exact_log_sum / (common_exact_count as f64)).exp()
    } else {
        1.0
    };

    let all_cand_wrong = cand_rows.iter().filter(|r| r.is_wrong()).count();
    let mut gate_failures = Vec::new();
    for flip in &flips {
        if gate != Gate::None {
            gate_failures.push(format!("status/objective flip detected: {}", flip.trim()));
        }
    }
    match gate {
        Gate::None => {}
        Gate::Netlib => {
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
            for (b, c) in paired_base.iter().zip(&paired_cand) {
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
        Gate::Miplib => {
            if all_cand_wrong > 0 {
                gate_failures.push(format!(
                    "miplib gate: candidate has {all_cand_wrong} wrong/error rows"
                ));
            }
            if cand_counts.proven < base_counts.proven {
                gate_failures.push(format!(
                    "miplib gate: proven count regressed {} -> {}",
                    base_counts.proven, cand_counts.proven
                ));
            }
            if cand_counts.inc < base_counts.inc {
                gate_failures.push(format!(
                    "miplib gate: incumbent count regressed {} -> {}",
                    base_counts.inc, cand_counts.inc
                ));
            }
            if cand_counts.bnd < base_counts.bnd {
                gate_failures.push(format!(
                    "miplib gate: bounded count regressed {} -> {}",
                    base_counts.bnd, cand_counts.bnd
                ));
            }
        }
    }

    Ok(DiffSummary {
        paired: base_counts.total,
        base_counts,
        cand_counts,
        geomean_wall_ratio,
        common_exact: ExactComparison {
            count: common_exact_count,
            base_ms: common_exact_base_ms,
            cand_ms: common_exact_cand_ms,
            geomean_ratio: common_exact_geomean_ratio,
        },
        findings: DiffFindings {
            gains,
            losses,
            flips,
            gate_failures,
        },
    })
}

/// Executes `milp-bench diff <base.tsv> <cand.tsv> [--gate-netlib|--gate-miplib]`.
pub fn run_diff(args: crate::DiffArgs) -> Result<ExitCode, crate::BenchError> {
    let base_rows = read_tsv(&args.base)?;
    let cand_rows = read_tsv(&args.cand)?;
    let gate = if args.gate_netlib {
        Gate::Netlib
    } else if args.gate_miplib {
        Gate::Miplib
    } else {
        Gate::None
    };
    let summary = evaluate_diff(&base_rows, &cand_rows, gate)?;

    println!(
        "paired: {} instances (base={}, cand={})",
        summary.paired,
        base_rows.len(),
        cand_rows.len()
    );
    println!(
        "base: exact={} proven={} inc={} bnd={} wrong={} timeout={}",
        summary.base_counts.exact,
        summary.base_counts.proven,
        summary.base_counts.inc,
        summary.base_counts.bnd,
        summary.base_counts.wrong,
        summary.base_counts.timeout
    );
    println!(
        "cand: exact={} proven={} inc={} bnd={} wrong={} timeout={}",
        summary.cand_counts.exact,
        summary.cand_counts.proven,
        summary.cand_counts.inc,
        summary.cand_counts.bnd,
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

    if !summary.findings.gate_failures.is_empty() {
        for reason in &summary.findings.gate_failures {
            eprintln!("REGRESSION: {reason}");
        }
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

fn detect_flip(label: &str, base: &crate::BenchRow, cand: &crate::BenchRow) -> Option<String> {
    let base_inf = base.outcome.status == "infeasible";
    let cand_inf = cand.outcome.status == "infeasible";
    let base_feas = matches!(
        base.outcome.status.as_str(),
        "optimal" | "feasible" | "unbounded"
    );
    let cand_feas = matches!(
        cand.outcome.status.as_str(),
        "optimal" | "feasible" | "unbounded"
    );
    if (base_inf && cand_feas) || (cand_inf && base_feas) {
        return Some(format!(
            "  ! {label}: feasibility flip {} -> {}",
            base.outcome.status, cand.outcome.status
        ));
    }

    let base_opt = base.outcome.status == "optimal" && base.outcome.objective != "-";
    let cand_opt = cand.outcome.status == "optimal" && cand.outcome.objective != "-";
    if base_opt && cand_opt && base.outcome.objective != cand.outcome.objective {
        return Some(format!(
            "  ! {label}: optimal objective flip {} -> {}",
            base.outcome.objective, cand.outcome.objective
        ));
    }

    None
}

fn row_rank(row: &crate::BenchRow) -> i32 {
    if row.is_wrong() {
        return -2;
    }
    match row.outcome.verdict.as_str() {
        "exact" | "pass" => 4,
        "open" => {
            let has_inc = row.outcome.objective != "-" && !row.outcome.objective.is_empty();
            let has_bnd = row.outcome.bound != "-" && !row.outcome.bound.is_empty();
            match (has_inc, has_bnd) {
                (true, true) => 3,
                (true, false) => 2,
                (false, true) => 1,
                (false, false) => 0,
            }
        }
        "timeout" => -1,
        _ => 0,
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
}
