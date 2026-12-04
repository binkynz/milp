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

/// Executes `milp bench diff <base.tsv> <cand.tsv> [--gate-netlib|--gate-miplib]`.
pub fn run_diff(args: DiffArgs) -> Result<ExitCode, String> {
    let base_rows = read_tsv(&args.base)?;
    let cand_rows = read_tsv(&args.cand)?;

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

    for (key, b) in &base_map {
        let Some(c) = cand_map.get(key) else {
            continue;
        };
        let label = format!("{}/{}", key.0, key.1);
        paired_base.push(*b);
        paired_cand.push(*c);

        let b_ms = (b.wall_ms as f64) + 10.0;
        let c_ms = (c.wall_ms as f64) + 10.0;
        wall_log_sum += (c_ms / b_ms).ln();
        wall_pairs += 1;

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
    let geomean_wall = if wall_pairs > 0 {
        (wall_log_sum / (wall_pairs as f64)).exp()
    } else {
        1.0
    };

    println!(
        "paired: {} instances (base={}, cand={})",
        base_counts.total,
        base_rows.len(),
        cand_rows.len()
    );
    println!(
        "base: exact={} proven={} inc={} bnd={} wrong={} timeout={}",
        base_counts.exact,
        base_counts.proven,
        base_counts.inc,
        base_counts.bnd,
        base_counts.wrong,
        base_counts.timeout
    );
    println!(
        "cand: exact={} proven={} inc={} bnd={} wrong={} timeout={}",
        cand_counts.exact,
        cand_counts.proven,
        cand_counts.inc,
        cand_counts.bnd,
        cand_counts.wrong,
        cand_counts.timeout
    );
    println!("geomean_wall_ratio (shifted +10ms): {geomean_wall:.4}x");

    if !gains.is_empty() {
        println!("gains ({}):", gains.len());
        for line in &gains {
            println!("{line}");
        }
    }
    if !losses.is_empty() {
        println!("losses ({}):", losses.len());
        for line in &losses {
            println!("{line}");
        }
    }

    let all_cand_wrong = cand_rows.iter().filter(|r| r.is_wrong()).count();
    let mut gate_failures = Vec::new();
    if args.gate_netlib {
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
            } else if b.verdict != "unsolved" && c.verdict == "unsolved" {
                gate_failures.push(format!(
                    "netlib gate: {}/{} regressed to unsolved ({} -> {})",
                    b.suite, b.instance, b.verdict, c.verdict
                ));
            }
        }
    } else if args.gate_miplib {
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

    if !gate_failures.is_empty() {
        for reason in &gate_failures {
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
