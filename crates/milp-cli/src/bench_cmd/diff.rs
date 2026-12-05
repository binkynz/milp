//! Paired benchmark ledger comparison (`milp bench diff`) and Netlib/MIPLIB regression gates.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use crate::DiffArgs;
use crate::bench_cmd::BenchRow;

/// Aggregate summary counters across a paired set of benchmark rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryCounts {
    pub total: usize,
    pub exact: usize,
    pub proven: usize,
    pub inc: usize,
    pub bnd: usize,
    pub wrong: usize,
    pub timeout: usize,
}

impl SummaryCounts {
    fn tally(rows: &[&BenchRow]) -> SummaryCounts {
        let mut c = SummaryCounts {
            total: rows.len(),
            ..SummaryCounts::default()
        };
        for r in rows {
            if r.verdict == "exact" {
                c.exact += 1;
            }
            if matches!(r.verdict.as_str(), "exact" | "pass") {
                c.proven += 1;
            }
            if r.objective != "-" && !r.objective.is_empty() {
                c.inc += 1;
            }
            if r.bound != "-" && !r.bound.is_empty() {
                c.bnd += 1;
            }
            if r.is_wrong() {
                c.wrong += 1;
            }
            if r.verdict == "timeout" || r.status == "timeout" {
                c.timeout += 1;
            }
        }
        c
    }
}

/// Parses a unified benchmark TSV ledger file into [`BenchRow`] entries.
pub fn read_tsv(path: &Path) -> Result<Vec<BenchRow>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("reading ledger {}: {e}", path.display()))?;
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
        rows.push(BenchRow::parse_tsv_line(line, idx + 1)?);
    }

    Ok(rows)
}

/// Regression gate applied by [`evaluate_diff`].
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

/// Summary of a paired ledger comparison.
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
    /// Number of paired instances verified `exact` in both ledgers.
    pub common_exact_count: usize,
    /// Total base wall-clock milliseconds across commonly exact instances.
    pub common_exact_base_ms: u128,
    /// Total candidate wall-clock milliseconds across commonly exact instances.
    pub common_exact_cand_ms: u128,
    /// Shifted geometric mean wall-clock ratio across commonly exact instances.
    pub common_exact_geomean_ratio: f64,
    /// Formatted outcome improvements from base to candidate.
    pub gains: Vec<String>,
    /// Formatted outcome regressions from base to candidate.
    pub losses: Vec<String>,
    /// Descriptions of violated gate assertions, empty when passing.
    pub gate_failures: Vec<String>,
}

/// Evaluates paired benchmark rows and optional regression gate checks.
pub fn evaluate_diff(
    base_rows: &[BenchRow],
    cand_rows: &[BenchRow],
    gate: Gate,
) -> Result<DiffSummary, String> {
    let base_map: BTreeMap<(String, String), &BenchRow> = base_rows
        .iter()
        .map(|r| ((r.suite.clone(), r.instance.clone()), r))
        .collect();
    let cand_map: BTreeMap<(String, String), &BenchRow> = cand_rows
        .iter()
        .map(|r| ((r.suite.clone(), r.instance.clone()), r))
        .collect();

    let mut paired_base = Vec::new();
    let mut paired_cand = Vec::new();
    let mut gains = Vec::new();
    let mut losses = Vec::new();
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

        let b_ms = (b.wall_ms as f64) + 10.0;
        let c_ms = (c.wall_ms as f64) + 10.0;
        let ratio_ln = (c_ms / b_ms).ln();
        wall_log_sum += ratio_ln;
        wall_pairs += 1;

        if b.verdict == "exact" && c.verdict == "exact" {
            common_exact_count += 1;
            common_exact_base_ms = common_exact_base_ms.saturating_add(b.wall_ms);
            common_exact_cand_ms = common_exact_cand_ms.saturating_add(c.wall_ms);
            common_exact_log_sum += ratio_ln;
        }

        let b_rank = row_rank(b);
        let c_rank = row_rank(c);
        if c_rank > b_rank {
            gains.push(format!(
                "  + {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.status, b.verdict, c.status, c.verdict, b.wall_ms, c.wall_ms
            ));
        } else if c_rank < b_rank {
            losses.push(format!(
                "  - {label}: {}/{} -> {}/{} ({}ms -> {}ms)",
                b.status, b.verdict, c.status, c.verdict, b.wall_ms, c.wall_ms
            ));
        }
    }

    if paired_base.is_empty() {
        return Err("no overlapping instances between base and candidate ledgers".to_owned());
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
                if b.verdict == "exact" && c.verdict != "exact" {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} lost exact verdict ({} -> {})",
                        b.suite, b.instance, b.verdict, c.verdict
                    ));
                } else if !matches!(b.verdict.as_str(), "unsolved" | "unrepresentable")
                    && c.verdict == "unsolved"
                {
                    gate_failures.push(format!(
                        "netlib gate: {}/{} regressed to unsolved ({} -> {})",
                        b.suite, b.instance, b.verdict, c.verdict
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
        common_exact_count,
        common_exact_base_ms,
        common_exact_cand_ms,
        common_exact_geomean_ratio,
        gains,
        losses,
        gate_failures,
    })
}

/// Executes `milp bench diff <base.tsv> <cand.tsv> [--gate-netlib|--gate-miplib]`.
pub fn run_diff(args: DiffArgs) -> Result<ExitCode, String> {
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
    let common_ratio = if summary.common_exact_base_ms > 0 {
        (summary.common_exact_cand_ms as f64) / (summary.common_exact_base_ms as f64)
    } else {
        1.0
    };
    println!(
        "common_exact_ms: n={} base={}ms cand={}ms ratio={:.4}x geomean_ratio={:.4}x",
        summary.common_exact_count,
        summary.common_exact_base_ms,
        summary.common_exact_cand_ms,
        common_ratio,
        summary.common_exact_geomean_ratio
    );

    if !summary.gains.is_empty() {
        println!("gains ({}):", summary.gains.len());
        for line in &summary.gains {
            println!("{line}");
        }
    }
    if !summary.losses.is_empty() {
        println!("losses ({}):", summary.losses.len());
        for line in &summary.losses {
            println!("{line}");
        }
    }

    if !summary.gate_failures.is_empty() {
        for reason in &summary.gate_failures {
            eprintln!("REGRESSION: {reason}");
        }
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

fn row_rank(row: &BenchRow) -> i32 {
    if row.is_wrong() {
        return -2;
    }
    match row.verdict.as_str() {
        "exact" | "pass" => 4,
        "open" => {
            let has_inc = row.objective != "-" && !row.objective.is_empty();
            let has_bnd = row.bound != "-" && !row.bound.is_empty();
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
    use crate::bench_cmd::BenchRow;
    use crate::bench_cmd::diff::{Gate, evaluate_diff};

    fn row(name: &str, status: &str, verdict: &str, wall_ms: u128) -> BenchRow {
        BenchRow {
            suite: "netlib".to_owned(),
            instance: name.to_owned(),
            group: "netlib".to_owned(),
            rows: 10,
            cols: 10,
            status: status.to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: "-".to_owned(),
            check: "none".to_owned(),
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms,
            detail: "-".to_owned(),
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
        let summary = evaluate_diff(&base, &cand, Gate::Netlib).unwrap();
        assert_eq!(summary.common_exact_count, 1);
        assert_eq!(summary.common_exact_base_ms, 100);
        assert_eq!(summary.common_exact_cand_ms, 50);
        assert!(summary.gate_failures.is_empty());
    }

    #[test]
    fn netlib_gate_rejects_lost_exact_and_wrong() {
        let base = vec![row("afiro", "optimal", "exact", 10)];
        let cand_lost = vec![row("afiro", "unsolved", "unsolved", 10)];
        let summary_lost = evaluate_diff(&base, &cand_lost, Gate::Netlib).unwrap();
        assert!(!summary_lost.gate_failures.is_empty());

        let cand_wrong = vec![row("afiro", "optimal", "wrong", 10)];
        let summary_wrong = evaluate_diff(&base, &cand_wrong, Gate::Netlib).unwrap();
        assert!(!summary_wrong.gate_failures.is_empty());
    }
}
