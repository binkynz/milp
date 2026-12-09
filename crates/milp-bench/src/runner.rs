//! Parallel benchmark suite execution, wall-clock timeout wrapper, and permutation reporting
//! for `milp-bench run`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use milp_core::clock;
use milp_mip::config;
use milp_testkit::manifest;

use crate::{miplib, multilevel, netlib};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeoutOutcome {
    Completed,
    TimedOut,
}

pub(crate) struct TimedRun<T> {
    pub(crate) value: T,
    pub(crate) outcome: TimeoutOutcome,
}

pub(crate) fn run_with_timeout<T>(
    timeout: Option<Duration>,
    cancel_token: &clock::CancelToken,
    work: impl FnOnce() -> T,
) -> TimedRun<T> {
    let Some(limit) = timeout else {
        return TimedRun {
            value: work(),
            outcome: TimeoutOutcome::Completed,
        };
    };

    let done = Mutex::new(false);
    let cvar = Condvar::new();
    let timed_out = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + limit;

    let value = std::thread::scope(|scope| {
        let done_ref = &done;
        let cvar_ref = &cvar;
        let timed_ref = Arc::clone(&timed_out);

        let _watcher = scope.spawn(move || {
            let Ok(mut finished) = done_ref.lock() else {
                return;
            };
            while !*finished {
                let now = Instant::now();
                if now >= deadline {
                    timed_ref.store(true, Ordering::Release);
                    cancel_token.cancel();
                    break;
                }
                let rem = deadline.saturating_duration_since(now);
                let Ok((guard, _)) = cvar_ref.wait_timeout(finished, rem) else {
                    break;
                };
                finished = guard;
            }
        });

        let out = work();
        if let Ok(mut finished) = done.lock() {
            *finished = true;
            cvar.notify_all();
        }
        out
    });

    let outcome = if timed_out.load(Ordering::Acquire) {
        TimeoutOutcome::TimedOut
    } else {
        TimeoutOutcome::Completed
    };

    TimedRun { value, outcome }
}

pub(crate) fn parse_filter(only: Option<&str>) -> Option<BTreeSet<String>> {
    only.map(|csv| {
        csv.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    })
}

pub(crate) fn parse_miplib_filter(only: Option<&str>) -> Option<BTreeSet<String>> {
    parse_filter(only).map(|mut tokens| {
        if tokens.remove("near-opt") {
            tokens.extend(miplib::NEAR_OPT_PANEL.iter().map(|s| (*s).to_owned()));
        }
        tokens
    })
}

pub(crate) fn miplib_entry_matches(
    entry: &manifest::MiplibEntry,
    filter: Option<&BTreeSet<String>>,
) -> bool {
    filter.as_ref().is_none_or(|f| {
        f.contains(&entry.name)
            || f.contains(&entry.class)
            || entry.panel.as_ref().is_some_and(|p| f.contains(p))
    })
}

pub(crate) fn select_miplib_entries(
    entries: Vec<manifest::MiplibEntry>,
    only: Option<&str>,
) -> Vec<manifest::MiplibEntry> {
    let filter = parse_miplib_filter(only);
    entries
        .into_iter()
        .filter(|e| miplib_entry_matches(e, filter.as_ref()))
        .collect()
}

pub(crate) fn select_multilevel_instances(
    entries: Vec<multilevel::MultilevelInstance>,
    only: Option<&str>,
) -> Vec<multilevel::MultilevelInstance> {
    let filter = parse_filter(only);
    entries
        .into_iter()
        .filter(|e| {
            filter
                .as_ref()
                .is_none_or(|f| f.contains(&e.name) || f.contains(e.family))
        })
        .collect()
}

pub(crate) fn run_bench(args: crate::RunArgs) -> Result<ExitCode, crate::BenchError> {
    let work_limit = crate::resolve_work_limit(&args.exec)?;
    let workers = args.exec.workers.max(1);
    if args.exec.threads == 0 {
        return Err(crate::BenchError::InvalidArg(
            "--threads must be at least 1".to_owned(),
        ));
    }
    if config::types::WorkerCount::new(args.exec.threads).is_err() {
        return Err(crate::BenchError::InvalidArg(format!(
            "--threads {} exceeds maximum {}",
            args.exec.threads,
            config::types::WorkerCount::MAX
        )));
    }
    if args.exec.permutations == 0 {
        return Err(crate::BenchError::InvalidArg(
            "--permutations must be at least 1".to_owned(),
        ));
    }
    let permutations = args.exec.permutations;
    let timeout = match args.exec.timeout {
        Some(secs) => {
            if !secs.is_finite() || secs <= 0.0 {
                return Err(crate::BenchError::InvalidArg(
                    "--timeout must be a positive finite number of seconds".to_owned(),
                ));
            }
            Some(Duration::from_secs_f64(secs))
        }
        None => None,
    };

    let rows: Vec<crate::BenchRow> = match args.target.suite {
        crate::SuiteKind::Netlib => {
            let manifest_path =
                crate::resolve_manifest_path(args.target.suite, args.target.manifest.as_deref())?;
            let data_dir = match &args.target.data {
                Some(dir) => dir.clone(),
                None => crate::resolve_cache_dir(None)?.join("netlib"),
            };
            let filter = parse_filter(args.target.only.as_deref());
            let entries = manifest::load_netlib(&manifest_path)?;
            let selected: Vec<manifest::NetlibEntry> = entries
                .into_iter()
                .filter(|e| {
                    filter
                        .as_ref()
                        .is_none_or(|f| f.contains(&e.name) || f.contains(&e.group))
                })
                .collect();
            if selected.is_empty() {
                return Err(crate::BenchError::InvalidArg(
                    "no Netlib instances matched the filter".to_owned(),
                ));
            }
            let scale = args.exec.scale;
            if permutations == 1 {
                run_parallel(&selected, workers, |entry| {
                    netlib::run_instance(entry, &data_dir, scale, timeout, None)
                })
            } else {
                let tasks: Vec<(&manifest::NetlibEntry, u32)> = selected
                    .iter()
                    .flat_map(|entry| (0..permutations).map(move |perm_idx| (entry, perm_idx)))
                    .collect();
                run_parallel(&tasks, workers, |(entry, perm_idx)| {
                    let mut row =
                        netlib::run_instance(entry, &data_dir, scale, timeout, Some(*perm_idx));
                    row.id.instance = format!("{}#p{perm_idx}", entry.name);
                    row
                })
            }
        }
        crate::SuiteKind::Miplib => {
            let manifest_path =
                crate::resolve_manifest_path(args.target.suite, args.target.manifest.as_deref())?;
            let data_dir = match &args.target.data {
                Some(dir) => dir.clone(),
                None => crate::resolve_cache_dir(None)?.join("miplib"),
            };
            let entries = manifest::load_miplib(&manifest_path)?;
            let selected = select_miplib_entries(entries, args.target.only.as_deref());
            if selected.is_empty() {
                return Err(crate::BenchError::InvalidArg(
                    "no MIPLIB instances matched the filter".to_owned(),
                ));
            }
            let engine_cfg = match args.exec.settings.as_deref() {
                Some(path) => crate::load_engine_config_json(path)?,
                None => config::EngineConfig::default(),
            };
            let budget = args.exec.budget.max(1);
            let raw_work_limit = args.exec.raw_work_limit;
            let threads = args.exec.threads;
            if permutations == 1 {
                run_parallel(&selected, workers, |entry| {
                    let req = miplib::MiplibRunRequest {
                        data_dir: &data_dir,
                        budget_multiple: budget,
                        raw_work_limit,
                        threads,
                        engine_config: engine_cfg,
                        timeout,
                        permutation: None,
                    };
                    miplib::run_instance(entry, &req)
                })
            } else {
                let tasks: Vec<(&manifest::MiplibEntry, u32)> = selected
                    .iter()
                    .flat_map(|entry| (0..permutations).map(move |perm_idx| (entry, perm_idx)))
                    .collect();
                run_parallel(&tasks, workers, |(entry, perm_idx)| {
                    let req = miplib::MiplibRunRequest {
                        data_dir: &data_dir,
                        budget_multiple: budget,
                        raw_work_limit,
                        threads,
                        engine_config: engine_cfg,
                        timeout,
                        permutation: Some(*perm_idx),
                    };
                    let mut row = miplib::run_instance(entry, &req);
                    row.id.instance = format!("{}#p{perm_idx}", entry.name);
                    row
                })
            }
        }
        crate::SuiteKind::Multilevel => {
            let entries = multilevel::generate_suite();
            let selected = select_multilevel_instances(entries, args.target.only.as_deref());
            if selected.is_empty() {
                return Err(crate::BenchError::InvalidArg(
                    "no multilevel instances matched the filter".to_owned(),
                ));
            }
            let engine_cfg = match args.exec.settings.as_deref() {
                Some(path) => crate::load_engine_config_json(path)?,
                None => config::EngineConfig::default(),
            };
            let threads = args.exec.threads;
            if permutations == 1 {
                run_parallel(&selected, workers, |inst| {
                    let req = multilevel::MultilevelRunRequest {
                        work_limit,
                        threads,
                        engine_config: engine_cfg,
                        timeout,
                        permutation: None,
                    };
                    multilevel::run_instance(inst, &req)
                })
            } else {
                let tasks: Vec<(&multilevel::MultilevelInstance, u32)> = selected
                    .iter()
                    .flat_map(|inst| (0..permutations).map(move |perm_idx| (inst, perm_idx)))
                    .collect();
                run_parallel(&tasks, workers, |(inst, perm_idx)| {
                    let req = multilevel::MultilevelRunRequest {
                        work_limit,
                        threads,
                        engine_config: engine_cfg,
                        timeout,
                        permutation: Some(*perm_idx),
                    };
                    let mut row = multilevel::run_instance(inst, &req);
                    row.id.instance = format!("{}#p{perm_idx}", inst.name);
                    row
                })
            }
        }
    };

    let mut tsv_out = String::new();
    tsv_out.push_str(crate::BenchRow::HEADER);
    tsv_out.push('\n');
    for row in &rows {
        tsv_out.push_str(&row.to_tsv_line());
        tsv_out.push('\n');
    }

    print!("{tsv_out}");

    if permutations > 1 {
        report_permutation_summary(&rows, permutations);
    }

    if let Some(out_path) = &args.out {
        if out_path.extension().and_then(|e| e.to_str()) == Some("json") {
            let json = serde_json::to_string_pretty(&rows)
                .map_err(|e| crate::BenchError::Ledger(e.to_string()))?;
            fs::write(out_path, format!("{json}\n")).map_err(|source| crate::BenchError::Io {
                path: out_path.display().to_string(),
                source,
            })?;
        } else {
            fs::write(out_path, &tsv_out).map_err(|source| crate::BenchError::Io {
                path: out_path.display().to_string(),
                source,
            })?;
        }
    }

    let wrong = rows.iter().filter(|r| r.is_wrong()).count();
    if wrong > 0 {
        eprintln!("{wrong} wrong/error instance(s) detected");
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

fn report_permutation_summary(rows: &[crate::BenchRow], permutations: u32) {
    let mut grouped: BTreeMap<&str, Vec<&crate::BenchRow>> = BTreeMap::new();
    for row in rows {
        let base = row
            .id
            .instance
            .rsplit_once("#p")
            .map_or(row.id.instance.as_str(), |(name, _)| name);
        grouped.entry(base).or_default().push(row);
    }

    let mut total_proven = 0_usize;
    let mut total_inc = 0_usize;
    let mut total_bnd = 0_usize;
    let mut total_wrong = 0_usize;
    let mut total_timeout = 0_usize;
    let mut consistent_instances = 0_usize;
    let mut wall_log_sum = 0.0_f64;

    for (name, inst_rows) in &grouped {
        let n = inst_rows.len();
        let proven = inst_rows
            .iter()
            .filter(|r| matches!(r.outcome.verdict.as_str(), "exact" | "pass"))
            .count();
        let inc = inst_rows
            .iter()
            .filter(|r| r.outcome.objective != "-" && !r.outcome.objective.is_empty())
            .count();
        let bnd = inst_rows
            .iter()
            .filter(|r| r.outcome.bound != "-" && !r.outcome.bound.is_empty())
            .count();
        let wrong = inst_rows.iter().filter(|r| r.is_wrong()).count();
        let timeout = inst_rows
            .iter()
            .filter(|r| r.outcome.verdict == "timeout" || r.outcome.status == "timeout")
            .count();
        let work_sum: u128 = inst_rows.iter().map(|r| u128::from(r.stats.work)).sum();
        let work_min = inst_rows.iter().map(|r| r.stats.work).min().unwrap_or(0);
        let work_max = inst_rows.iter().map(|r| r.stats.work).max().unwrap_or(0);
        let wall_sum: u128 = inst_rows.iter().map(|r| r.stats.wall_ms).sum();
        let denom = n.max(1) as f64;
        let work_mean = (work_sum as f64) / denom;
        let wall_mean = (wall_sum as f64) / denom;

        let opt_objs: BTreeSet<&str> = inst_rows
            .iter()
            .filter(|r| r.outcome.status == "optimal" && r.outcome.objective != "-")
            .map(|r| r.outcome.objective.as_str())
            .collect();
        let has_infeasible = inst_rows.iter().any(|r| r.outcome.status == "infeasible");
        let has_feasible = inst_rows.iter().any(|r| {
            matches!(
                r.outcome.status.as_str(),
                "optimal" | "feasible" | "unbounded"
            )
        });
        let consistent = wrong == 0 && opt_objs.len() <= 1 && !(has_infeasible && has_feasible);

        if consistent {
            consistent_instances += 1;
        }
        total_proven += proven;
        total_inc += inc;
        total_bnd += bnd;
        total_wrong += wrong;
        total_timeout += timeout;
        for r in inst_rows {
            wall_log_sum += ((r.stats.wall_ms as f64) + 10.0).ln();
        }

        eprintln!(
            "perm_summary {name}: n={n} proven={proven}/{n} inc={inc}/{n} bnd={bnd}/{n} wrong={wrong} timeout={timeout} work_mean={work_mean:.1} work_range={work_min}..{work_max} wall_ms_mean={wall_mean:.1} consistent={}",
            if consistent { "yes" } else { "no" }
        );
    }

    let total_runs = rows.len();
    let geomean_wall_ms = if total_runs > 0 {
        (wall_log_sum / (total_runs as f64)).exp() - 10.0
    } else {
        0.0
    };
    eprintln!(
        "perm_aggregate: instances={} permutations={permutations} total_runs={total_runs} proven={total_proven} inc={total_inc} bnd={total_bnd} wrong={total_wrong} timeout={total_timeout} consistent_instances={consistent_instances}/{} geomean_wall_ms={geomean_wall_ms:.1}",
        grouped.len(),
        grouped.len(),
    );
}

fn run_parallel<T, F>(items: &[T], workers: usize, func: F) -> Vec<crate::BenchRow>
where
    T: Sync,
    F: Fn(&T) -> crate::BenchRow + Sync,
{
    let n = items.len();
    let slots: Vec<Mutex<Option<crate::BenchRow>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    let thread_count = workers.min(n).max(1);

    std::thread::scope(|scope| {
        for _ in 0..thread_count {
            let next_ref = &next_idx;
            let slots_ref = &slots;
            let func_ref = &func;
            scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(idx) else {
                        break;
                    };
                    let row = func_ref(item);
                    if let Some(slot) = slots_ref.get(idx)
                        && let Ok(mut guard) = slot.lock()
                    {
                        *guard = Some(row);
                    }
                }
            });
        }
    });

    slots
        .into_iter()
        .filter_map(|m| m.into_inner().ok().flatten())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_testkit::manifest;

    use crate::{miplib, runner};

    #[test]
    fn near_opt_filter_expands_to_curated_30_instances() {
        let path = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None).unwrap();
        let entries = manifest::load_miplib(&path).unwrap();
        let selected = runner::select_miplib_entries(entries, Some("near-opt"));
        assert_eq!(selected.len(), 30);

        let got: BTreeSet<String> = selected.into_iter().map(|e| e.name).collect();
        let expected: BTreeSet<String> = miplib::NEAR_OPT_PANEL
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn near_opt_filter_composes_and_preserves_existing_panel_tags() {
        let path = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None).unwrap();
        let entries = manifest::load_miplib(&path).unwrap();

        let tight_gap = runner::select_miplib_entries(entries.clone(), Some("tight-gap"));
        assert!(!tight_gap.is_empty());
        assert!(
            tight_gap
                .iter()
                .all(|e| e.panel.as_deref() == Some("tight-gap"))
        );

        let combined = runner::select_miplib_entries(entries, Some("near-opt,decomp2"));
        assert_eq!(combined.len(), 31);
        assert!(combined.iter().any(|e| e.name == "decomp2"));
        assert!(combined.iter().any(|e| e.name == "air05"));
    }

    #[test]
    fn multilevel_filter_selects_by_family_and_instance_name() {
        let all = crate::multilevel::generate_suite();
        assert_eq!(all.len(), 22);

        let by_family = runner::select_multilevel_instances(
            all.clone(),
            Some("block_assign_part,fac_cap_minmax,cond_card_cover"),
        );
        assert_eq!(by_family.len(), 11);
        assert!(by_family.iter().all(|i| {
            i.family == "block_assign_part"
                || i.family == "fac_cap_minmax"
                || i.family == "cond_card_cover"
        }));

        let by_name = runner::select_multilevel_instances(
            all,
            Some("sbs_01_pack_2l,mkf_04_cap_5l,wide_sparse_assign_200"),
        );
        assert_eq!(by_name.len(), 3);
    }
}
