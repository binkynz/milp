//! MIPLIB 2017 (185) calibrated benchmark runner with deterministic `--budget 16`
//! exact solving, independent exact MPS solution checking, and published-bound verdicts.

use std::path::Path;
use std::time::{Duration, Instant};

use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_format::mps;
use milp_search::settings;
use milp_testkit::{checker, manifest};

use crate::bench_cmd::BenchRow;
use crate::solve_cmd;

/// Solves and independently checks one MIPLIB 2017 benchmark instance.
pub fn run_instance(
    entry: &manifest::MiplibEntry,
    data_dir: &Path,
    budget_multiple: u32,
    engine_settings: settings::Settings,
    timeout: Option<Duration>,
    permutation: Option<u32>,
) -> BenchRow {
    let started = Instant::now();
    let group = match &entry.panel {
        Some(p) => format!("{}/{p}", entry.class),
        None => entry.class.clone(),
    };
    let published_str = match &entry.value {
        Some(v) => format!("{}:{v}", entry.status),
        None => entry.status.clone(),
    };

    let path = match entry.verified_path(data_dir) {
        Ok(p) => p,
        Err(err) => {
            return error_row(
                entry,
                &group,
                (0, 0),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };

    let raw_parsed = match mps::Mps::read(&path) {
        Ok(m) => m,
        Err(err) => {
            return error_row(
                entry,
                &group,
                (0, 0),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };
    let parsed = match permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed = mps::PermuteSeed::new(perm_idx, mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let rows = parsed.rows().len();
    let cols = parsed.columns().len();

    let summary = match solve_cmd::solve_calibrated_mps(
        &entry.name,
        &parsed,
        budget_multiple,
        engine_settings,
        timeout,
        started,
    ) {
        Ok(s) => s,
        Err(msg) => {
            let is_refused = msg.starts_with("entry refused:");
            let outcome_pair = if is_refused {
                ("refused", "refused")
            } else {
                ("error", "wrong")
            };
            return error_row(
                entry,
                &group,
                (rows, cols),
                outcome_pair,
                &published_str,
                started,
                msg,
            );
        }
    };

    // Independently verify incumbent against raw MPS file in exact rational arithmetic.
    let checker = checker::MpsChecker::new(&parsed);
    let (check_str, check_err) = match (&summary.solution, &summary.objective) {
        (Some(assignments), Some(claimed_obj)) => {
            let vals: Vec<BigRational> = assignments.iter().map(|(_, v)| v.clone()).collect();
            match checker.check_point(&vals, claimed_obj) {
                Ok(()) => {
                    if let Some(bound) = &summary.bound {
                        match checker.check_duality(claimed_obj, bound) {
                            Ok(()) => ("met".to_owned(), None),
                            Err(rej) => (format!("rejected: {rej}"), Some(rej.to_string())),
                        }
                    } else {
                        ("met".to_owned(), None)
                    }
                }
                Err(rej) => (format!("rejected: {rej}"), Some(rej.to_string())),
            }
        }
        (None, Some(_)) => (
            "missing".to_owned(),
            Some("objective claimed with no primal solution".to_owned()),
        ),
        _ => ("none".to_owned(), None),
    };

    let (verdict, detail) = if let Some(err) = check_err {
        ("wrong".to_owned(), err)
    } else if summary.status == "timeout" {
        ("timeout".to_owned(), "wall-clock timeout".to_owned())
    } else if let Some(pub_bound) = entry.published_bound() {
        match pub_bound.judge(
            parsed.sense(),
            &summary.status,
            summary.objective.as_ref(),
            summary.bound.as_ref(),
        ) {
            manifest::MiplibVerdict::Pass => (
                "pass".to_owned(),
                summary.detail.unwrap_or_else(|| "-".to_owned()),
            ),
            manifest::MiplibVerdict::Open => (
                "open".to_owned(),
                summary.detail.unwrap_or_else(|| "-".to_owned()),
            ),
            manifest::MiplibVerdict::Refused => (
                "refused".to_owned(),
                summary.detail.unwrap_or_else(|| "-".to_owned()),
            ),
            manifest::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
        }
    } else {
        (
            if matches!(
                summary.status.as_str(),
                "optimal" | "infeasible" | "unbounded"
            ) {
                "pass".to_owned()
            } else {
                "open".to_owned()
            },
            summary.detail.unwrap_or_else(|| "-".to_owned()),
        )
    };

    let fmt_rat = |v: Option<&BigRational>| -> String {
        match v {
            None => "-".to_owned(),
            Some(r) if r.is_integer() => r.numer().to_string(),
            Some(r) => {
                let s = r.to_string();
                if s.len() <= 32 {
                    s
                } else {
                    r.to_f64().map_or(s, |f| format!("{f:.12e}"))
                }
            }
        }
    };

    BenchRow {
        suite: "miplib".to_owned(),
        instance: entry.name.clone(),
        group,
        rows,
        cols,
        status: summary.status,
        verdict,
        objective: fmt_rat(summary.objective.as_ref()),
        bound: fmt_rat(summary.bound.as_ref()),
        published: published_str,
        check: check_str,
        work: summary.work,
        nodes: summary.nodes,
        pivots: summary.pivots,
        wall_ms: summary.wall_ms,
        detail,
    }
}

fn error_row(
    entry: &manifest::MiplibEntry,
    group: &str,
    (rows, cols): (usize, usize),
    (status, verdict): (&str, &str),
    published: &str,
    started: Instant,
    detail: String,
) -> BenchRow {
    BenchRow {
        suite: "miplib".to_owned(),
        instance: entry.name.clone(),
        group: group.to_owned(),
        rows,
        cols,
        status: status.to_owned(),
        verdict: verdict.to_owned(),
        objective: "-".to_owned(),
        bound: "-".to_owned(),
        published: published.to_owned(),
        check: "none".to_owned(),
        work: 0,
        nodes: 0,
        pivots: 0,
        wall_ms: started.elapsed().as_millis(),
        detail,
    }
}
