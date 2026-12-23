//! Parallel benchmark suite execution, wall-clock timeout wrapper, and permutation reporting
//! for `milp-bench run`.

pub mod phases;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use milp::{exec, options, outcome};

use crate::{canary, manifest, miplib, multilevel, netlib};

pub(crate) fn outcome_status_str(out: &outcome::Outcome, timed_out: bool) -> &'static str {
    match out {
        outcome::Outcome::Optimal(_) => "optimal",
        outcome::Outcome::Feasible(_) => "feasible",
        outcome::Outcome::Infeasible(_) => "infeasible",
        outcome::Outcome::Unbounded(_) => "unbounded",
        outcome::Outcome::Unknown(unk) if unk.is_infeasible_or_unbounded() => {
            "infeasible-or-unbounded"
        }
        outcome::Outcome::Unknown(unk)
            if timed_out || unk.reason() == outcome::StopReason::Cancelled =>
        {
            "timeout"
        }
        outcome::Outcome::Unknown(_) => "unknown",
        _ => "unknown",
    }
}

pub(crate) fn stop_detail(
    out: &outcome::Outcome,
    status: &str,
    timed_out: bool,
    clock_work: u64,
    budget: u64,
) -> String {
    if status == "timeout" || timed_out {
        return "wall-clock timeout".to_owned();
    }
    let reason = match out {
        outcome::Outcome::Feasible(f) => Some(f.reason()),
        outcome::Outcome::Unknown(u) => Some(u.reason()),
        _ => None,
    };
    match reason {
        Some(outcome::StopReason::Cancelled) => "cancelled".to_owned(),
        Some(outcome::StopReason::WorkLimit) if budget > 0 => format!("work_limit:{budget}"),
        Some(outcome::StopReason::MemoryLimit) => "memory_limit".to_owned(),
        Some(outcome::StopReason::NodeLimit) => "node_limit".to_owned(),
        Some(outcome::StopReason::SolutionLimit) => "solution_limit".to_owned(),
        Some(outcome::StopReason::TimeLimit) => "time_limit".to_owned(),
        Some(outcome::StopReason::Aborted) => "aborted".to_owned(),
        _ if budget > 0 && clock_work > budget.saturating_add((budget / 20).max(1)) => {
            format!("budget:{budget}")
        }
        _ => "-".to_owned(),
    }
}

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
    cancel_token: &exec::CancelToken,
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
        if tokens.remove("dev-core") {
            tokens.extend(miplib::DEV_CORE_PANEL.iter().map(|s| (*s).to_owned()));
        }
        if tokens.remove("cut-dev") {
            tokens.extend(miplib::CUT_DEV_PANEL.iter().map(|s| (*s).to_owned()));
        }
        if tokens.remove("feas-dev") {
            tokens.extend(miplib::FEAS_DEV_PANEL.iter().map(|s| (*s).to_owned()));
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
    let node_limit = crate::resolve_node_limit(&args.exec)?;
    if node_limit.is_some() && args.target.suite == crate::SuiteKind::Netlib {
        return Err(crate::BenchError::InvalidArg(
            "--node-limit is not supported with --suite netlib".to_owned(),
        ));
    }
    if args.exec.settings.is_some() && args.target.suite == crate::SuiteKind::Netlib {
        return Err(crate::BenchError::InvalidArg(
            "--settings is not supported with --suite netlib".to_owned(),
        ));
    }
    let workers = args.exec.workers.max(1);
    if args.exec.threads == 0 {
        return Err(crate::BenchError::InvalidArg(
            "--threads must be at least 1".to_owned(),
        ));
    }
    if exec::WorkerCount::new(args.exec.threads).is_err() {
        return Err(crate::BenchError::InvalidArg(format!(
            "--threads {} exceeds maximum {}",
            args.exec.threads,
            exec::WorkerCount::MAX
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

    let (base_options, ablation) = match args.exec.settings.as_deref() {
        Some(path) => {
            let settings = crate::load_settings_json(path)?;
            let opts = settings.apply_to(options::Options::default())?;
            (opts, settings.ablation)
        }
        None => (options::Options::default(), None),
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
            let method = args.exec.method;
            if permutations == 1 {
                run_parallel(&selected, workers, |entry| {
                    netlib::run_instance(entry, &data_dir, (scale, method), timeout, None)
                })
            } else {
                let tasks: Vec<(&manifest::NetlibEntry, u32)> = selected
                    .iter()
                    .flat_map(|entry| (0..permutations).map(move |perm_idx| (entry, perm_idx)))
                    .collect();
                run_parallel(&tasks, workers, |(entry, perm_idx)| {
                    let mut row = netlib::run_instance(
                        entry,
                        &data_dir,
                        (scale, method),
                        timeout,
                        Some(*perm_idx),
                    );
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
            let budget = args.exec.budget.max(1);
            let raw_work_limit = args.exec.raw_work_limit;
            let threads = args.exec.threads;
            if permutations == 1 {
                run_parallel(&selected, workers, |entry| {
                    let req = miplib::MiplibRunRequest {
                        data_dir: &data_dir,
                        budget_multiple: budget,
                        raw_work_limit,
                        node_limit,
                        threads,
                        options: base_options.clone(),
                        timeout,
                        permutation: None,
                        ablation: ablation.as_ref(),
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
                        node_limit,
                        threads,
                        options: base_options.clone(),
                        timeout,
                        permutation: Some(*perm_idx),
                        ablation: ablation.as_ref(),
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
            let threads = args.exec.threads;
            if permutations == 1 {
                run_parallel(&selected, workers, |inst| {
                    let req = multilevel::MultilevelRunRequest {
                        work_limit,
                        node_limit,
                        threads,
                        options: base_options.clone(),
                        timeout,
                        permutation: None,
                        ablation: ablation.clone(),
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
                        node_limit,
                        threads,
                        options: base_options.clone(),
                        timeout,
                        permutation: Some(*perm_idx),
                        ablation: ablation.clone(),
                    };
                    let mut row = multilevel::run_instance(inst, &req);
                    row.id.instance = format!("{}#p{perm_idx}", inst.name);
                    row
                })
            }
        }
        crate::SuiteKind::Canary => {
            if args.target.manifest.is_some() {
                return Err(crate::BenchError::InvalidArg(
                    "--manifest is not supported with --suite canary".to_owned(),
                ));
            }
            let req = canary::CanaryRequest {
                data: args.target.data.as_deref(),
                netlib_data: args.target.netlib_data.as_deref(),
                only: args.target.only.as_deref(),
                work_limit,
                budget_multiple: args.exec.budget.max(1),
                raw_work_limit: args.exec.raw_work_limit,
                node_limit,
                workers,
                threads: args.exec.threads,
                scale: args.exec.scale,
                method: args.exec.method,
                options: base_options,
                timeout,
                permutations,
                ablation: ablation.as_ref(),
            };
            canary::run_canary(&req)?
        }
    };

    let phase_rows: Vec<phases::PhaseRow> = args
        .phases_out
        .as_ref()
        .map(|_| rows.iter().map(phases::PhaseRow::from_row).collect())
        .unwrap_or_default();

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

    if let Some(phases_path) = &args.phases_out {
        phases::write_phases_output(phases_path, &phase_rows)?;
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

pub(crate) fn run_parallel<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    func: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    if workers <= 1 || n == 1 {
        return items.iter().map(func).collect();
    }

    let slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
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

    use crate::{manifest, miplib, multilevel, runner};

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
        let all = multilevel::generate_suite();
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

    #[test]
    fn phases_tsv_header_and_row_cover_all_twelve_phases() {
        let header = runner::phases::phases_tsv_header();
        let cols: Vec<&str> = header.split('\t').collect();
        let unique: BTreeSet<&str> = cols.iter().copied().collect();
        assert_eq!(
            unique.len(),
            cols.len(),
            "phase TSV header contains duplicate column names: {header}"
        );
        assert_eq!(cols.iter().filter(|&&c| c == "relax_lp_raw").count(), 1);
        assert_eq!(cols.iter().filter(|&&c| c == "node_lp_raw").count(), 1);
        for name in runner::phases::PHASE_NAMES {
            assert!(header.contains(&format!("{name}_pct")));
            assert!(header.contains(&format!("{name}_raw")));
        }

        let all = multilevel::generate_suite();
        let inst = all
            .iter()
            .find(|i| i.name == "sbs_01_pack_2l")
            .expect("planted multilevel instance");
        let req = multilevel::MultilevelRunRequest {
            work_limit: 500_000,
            node_limit: None,
            threads: 1,
            options: milp::options::Options::default(),
            timeout: None,
            permutation: None,
            ablation: None,
        };
        let row = multilevel::run_instance(inst, &req);
        let phase_row = runner::phases::PhaseRow::from_row(&row);
        assert_eq!(phase_row.work, row.stats.work);
        assert_eq!(phase_row.phase_pct.len(), runner::phases::PHASE_NAMES.len());

        let formatted = runner::phases::format_phases_tsv(&[phase_row]);
        assert_eq!(formatted.lines().count(), 2);
        assert_eq!(
            formatted.lines().next().unwrap_or("").split('\t').count(),
            11 + 2 * runner::phases::PHASE_NAMES.len()
        );
    }

    #[test]
    fn dev_panels_exist_in_manifest_with_zero_duplicates_and_expand_filters() {
        let path = crate::resolve_manifest_path(crate::SuiteKind::Miplib, None).unwrap();
        let entries = manifest::load_miplib(&path).unwrap();
        let manifest_names: BTreeSet<String> = entries.iter().map(|e| e.name.clone()).collect();

        for (tag, panel, expected_len) in [
            ("dev-core", miplib::DEV_CORE_PANEL.as_slice(), 45_usize),
            ("cut-dev", miplib::CUT_DEV_PANEL.as_slice(), 26_usize),
            ("feas-dev", miplib::FEAS_DEV_PANEL.as_slice(), 20_usize),
        ] {
            assert_eq!(panel.len(), expected_len, "panel {tag} length mismatch");
            let unique: BTreeSet<&str> = panel.iter().copied().collect();
            assert_eq!(
                unique.len(),
                panel.len(),
                "panel {tag} contains duplicate names"
            );
            for &name in panel {
                assert!(
                    manifest_names.contains(name),
                    "panel {tag} references unknown MIPLIB instance '{name}'"
                );
            }
            let selected = runner::select_miplib_entries(entries.clone(), Some(tag));
            assert_eq!(
                selected.len(),
                expected_len,
                "filter '{tag}' selected wrong count"
            );
            let got: BTreeSet<String> = selected.into_iter().map(|e| e.name).collect();
            let expected: BTreeSet<String> = panel.iter().map(|s| (*s).to_owned()).collect();
            assert_eq!(got, expected);
        }

        let union_expected: BTreeSet<&str> = miplib::CUT_DEV_PANEL
            .iter()
            .chain(miplib::FEAS_DEV_PANEL.iter())
            .copied()
            .collect();
        let combined = runner::select_miplib_entries(entries, Some("cut-dev,feas-dev"));
        assert_eq!(combined.len(), union_expected.len());
    }

    #[test]
    fn node_limit_cli_parsing_validation_and_root_only_execution() {
        use std::num::NonZeroU64;

        use clap::Parser as _;

        // Valid `--node-limit 1` parses without colliding with default `--budget`.
        let parsed = crate::BenchCli::try_parse_from([
            "milp-bench",
            "run",
            "--suite",
            "miplib",
            "--only",
            "cut-dev",
            "--node-limit",
            "1",
        ])
        .expect("parses --node-limit 1");
        let crate::BenchCommand::Run(run_args) = parsed.command else {
            panic!("expected Run command");
        };
        assert_eq!(
            crate::resolve_node_limit(&run_args.exec).unwrap(),
            Some(NonZeroU64::MIN)
        );

        // Conflicts with `--budget` and `--raw-work-limit`.
        assert!(
            crate::BenchCli::try_parse_from([
                "milp-bench",
                "run",
                "--suite",
                "miplib",
                "--node-limit",
                "1",
                "--budget",
                "64",
            ])
            .is_err()
        );
        assert!(
            crate::BenchCli::try_parse_from([
                "milp-bench",
                "run",
                "--suite",
                "miplib",
                "--node-limit",
                "1",
                "--raw-work-limit",
                "1000",
            ])
            .is_err()
        );

        // Zero node limit returns InvalidArg.
        let parsed_zero = crate::BenchCli::try_parse_from([
            "milp-bench",
            "run",
            "--suite",
            "miplib",
            "--node-limit",
            "0",
        ])
        .expect("parses u64 zero");
        let crate::BenchCommand::Run(zero_args) = parsed_zero.command else {
            panic!("expected Run command");
        };
        assert!(matches!(
            crate::resolve_node_limit(&zero_args.exec),
            Err(crate::BenchError::InvalidArg(_))
        ));

        // Netlib rejects `--node-limit`.
        let netlib_nl = crate::BenchCli::try_parse_from([
            "milp-bench",
            "run",
            "--suite",
            "netlib",
            "--node-limit",
            "1",
        ])
        .expect("parses netlib --node-limit");
        let crate::BenchCommand::Run(netlib_args) = netlib_nl.command else {
            panic!("expected Run command");
        };
        assert!(matches!(
            runner::run_bench(netlib_args),
            Err(crate::BenchError::InvalidArg(_))
        ));

        // Root-only multilevel solve honors `Limits::nodes(1)`.
        let all = multilevel::generate_suite();
        let inst = all
            .iter()
            .find(|i| i.name == "sbs_01_pack_2l")
            .expect("planted multilevel instance");
        let req = multilevel::MultilevelRunRequest {
            work_limit: 500_000,
            node_limit: Some(NonZeroU64::MIN),
            threads: 1,
            options: milp::options::Options::default(),
            timeout: None,
            permutation: None,
            ablation: None,
        };
        let row = multilevel::run_instance(inst, &req);
        assert_ne!(row.outcome.verdict, "wrong");
        assert!(row.stats.nodes <= 2);
    }
}
