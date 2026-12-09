//! Parallel benchmark suite execution, wall-clock timeout wrapper, and permutation reporting
//! for `milp-bench run`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};
use serde::Serialize;

use milp_core::{check, clock, exec as core_exec, model::problem, raw, scale};
use milp_exact::{decimal, number};
use milp_format::mps;
use milp_mip::config::types as config_types;
use milp_mip::{config, metrics, solve};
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

    let collect_phases = args.phases_out.is_some();
    let results: Vec<(crate::BenchRow, Option<PhaseRow>)> = match args.target.suite {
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
                    let row = netlib::run_instance(entry, &data_dir, scale, timeout, None);
                    let phase = collect_phases.then(|| PhaseRow::from_row(&row, None));
                    (row, phase)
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
                    let phase = collect_phases.then(|| PhaseRow::from_row(&row, None));
                    (row, phase)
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
                    if collect_phases {
                        let (row, phase) = run_miplib_with_phases(entry, &req);
                        (row, Some(phase))
                    } else {
                        (miplib::run_instance(entry, &req), None)
                    }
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
                    if collect_phases {
                        let (mut row, mut phase) = run_miplib_with_phases(entry, &req);
                        row.id.instance = format!("{}#p{perm_idx}", entry.name);
                        phase.instance.clone_from(&row.id.instance);
                        (row, Some(phase))
                    } else {
                        let mut row = miplib::run_instance(entry, &req);
                        row.id.instance = format!("{}#p{perm_idx}", entry.name);
                        (row, None)
                    }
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
                    if collect_phases {
                        let (row, phase) = run_multilevel_with_phases(inst, &req);
                        (row, Some(phase))
                    } else {
                        (multilevel::run_instance(inst, &req), None)
                    }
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
                    if collect_phases {
                        let (mut row, mut phase) = run_multilevel_with_phases(inst, &req);
                        row.id.instance = format!("{}#p{perm_idx}", inst.name);
                        phase.instance.clone_from(&row.id.instance);
                        (row, Some(phase))
                    } else {
                        let mut row = multilevel::run_instance(inst, &req);
                        row.id.instance = format!("{}#p{perm_idx}", inst.name);
                        (row, None)
                    }
                })
            }
        }
    };

    let rows: Vec<crate::BenchRow> = results.iter().map(|(r, _)| r.clone()).collect();
    let phase_rows: Vec<PhaseRow> = results.into_iter().filter_map(|(_, p)| p).collect();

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
        write_phases_output(phases_path, &phase_rows)?;
    }

    let wrong = rows.iter().filter(|r| r.is_wrong()).count();
    if wrong > 0 {
        eprintln!("{wrong} wrong/error instance(s) detected");
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

#[derive(Clone, Debug, Serialize)]
struct PhaseRow {
    suite: String,
    instance: String,
    group: String,
    status: String,
    verdict: String,
    work: u64,
    nodes: u64,
    wall_ms: u128,
    heur_lp_raw: u64,
    node_lp_raw: u64,
    other_raw: u64,
    phase_pct: BTreeMap<&'static str, f64>,
    phase_raw: BTreeMap<&'static str, u64>,
}

impl PhaseRow {
    fn from_row(row: &crate::BenchRow, tel: Option<&metrics::SearchMetrics>) -> Self {
        let mut phase_pct = BTreeMap::new();
        let mut phase_raw = BTreeMap::new();
        let (heur_lp_raw, node_lp_raw, raw_sum) = match tel {
            Some(m) => {
                let raw_arr = m.all_phase_raw();
                let pct_arr = m.all_phase_shares_pct();
                let mut sum = 0_u64;
                for &phase in &metrics::Phase::ALL {
                    let idx = phase.index();
                    let raw = raw_arr.get(idx).copied().unwrap_or(0);
                    let pct = pct_arr.get(idx).copied().unwrap_or(0.0);
                    phase_raw.insert(phase.name(), raw);
                    phase_pct.insert(phase.name(), pct);
                    sum = sum.saturating_add(raw);
                }

                (m.heur_lp_raw(), m.node_lp_raw(), sum)
            }
            None => {
                for &phase in &metrics::Phase::ALL {
                    phase_raw.insert(phase.name(), 0);
                    phase_pct.insert(phase.name(), 0.0);
                }

                (0, 0, 0)
            }
        };

        Self {
            suite: row.id.suite.clone(),
            instance: row.id.instance.clone(),
            group: row.id.group.clone(),
            status: row.outcome.status.clone(),
            verdict: row.outcome.verdict.clone(),
            work: row.stats.work,
            nodes: row.stats.nodes,
            wall_ms: row.stats.wall_ms,
            heur_lp_raw,
            node_lp_raw,
            other_raw: row.stats.work.saturating_sub(raw_sum),
            phase_pct,
            phase_raw,
        }
    }
}

fn phases_tsv_header() -> String {
    let mut out = String::from(
        "suite\tinstance\tgroup\tstatus\tverdict\twork\tnodes\twall_ms\theur_lp_raw\tnode_lp_raw\tother_raw",
    );
    for phase in metrics::Phase::ALL {
        let _ = write!(&mut out, "\t{}_pct", phase.name());
    }
    for phase in metrics::Phase::ALL {
        let _ = write!(&mut out, "\t{}_raw", phase.name());
    }

    out
}

fn format_phases_tsv(rows: &[PhaseRow]) -> String {
    let mut out = phases_tsv_header();
    out.push('\n');
    for row in rows {
        let _ = write!(
            &mut out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            row.suite,
            row.instance,
            row.group,
            row.status,
            row.verdict,
            row.work,
            row.nodes,
            row.wall_ms,
            row.heur_lp_raw,
            row.node_lp_raw,
            row.other_raw
        );
        for phase in metrics::Phase::ALL {
            let pct = row.phase_pct.get(phase.name()).copied().unwrap_or(0.0);
            let _ = write!(&mut out, "\t{pct:.2}");
        }
        for phase in metrics::Phase::ALL {
            let raw = row.phase_raw.get(phase.name()).copied().unwrap_or(0);
            let _ = write!(&mut out, "\t{raw}");
        }
        out.push('\n');
    }

    out
}

fn write_phases_output(
    phases_path: &std::path::Path,
    rows: &[PhaseRow],
) -> Result<(), crate::BenchError> {
    if phases_path.extension().and_then(|e| e.to_str()) == Some("json") {
        let json = serde_json::to_string_pretty(rows)
            .map_err(|e| crate::BenchError::Ledger(e.to_string()))?;
        fs::write(phases_path, format!("{json}\n")).map_err(|source| crate::BenchError::Io {
            path: phases_path.display().to_string(),
            source,
        })?;
    } else {
        let tsv = format_phases_tsv(rows);
        fs::write(phases_path, tsv).map_err(|source| crate::BenchError::Io {
            path: phases_path.display().to_string(),
            source,
        })?;
    }

    Ok(())
}

fn resolve_execution_modes(
    threads: u16,
) -> Result<(config_types::ExecutionMode, core_exec::Execution), String> {
    if threads <= 1 {
        return Ok((
            config_types::ExecutionMode::Inline,
            core_exec::Execution::Inline,
        ));
    }
    let cfg_wc = config_types::WorkerCount::new(threads)
        .map_err(|_| format!("invalid thread count {threads}"))?;
    let core_wc = core_exec::WorkerCount::new(threads)
        .map_err(|_| format!("invalid thread count {threads}"))?;

    Ok((
        config_types::ExecutionMode::Dedicated(cfg_wc),
        core_exec::Execution::Dedicated(core_wc),
    ))
}

fn lex_status_str(
    verdict: solve::LevelVerdict,
    stop_reason: solve::StopReason,
    timed_out: bool,
) -> &'static str {
    match verdict {
        solve::LevelVerdict::Optimal => "optimal",
        solve::LevelVerdict::Infeasible => "infeasible",
        solve::LevelVerdict::Unbounded => "unbounded",
        solve::LevelVerdict::InfeasibleOrUnbounded => "infeasible-or-unbounded",
        solve::LevelVerdict::Feasible => "feasible",
        solve::LevelVerdict::Unknown
            if timed_out || stop_reason == solve::StopReason::Cancelled =>
        {
            "timeout"
        }
        _ => "unknown",
    }
}

fn levels_done_count(lex_out: &solve::SolveOutcome) -> usize {
    lex_out
        .levels
        .records
        .iter()
        .filter(|r| {
            matches!(
                r.status.verdict,
                solve::LevelVerdict::Optimal
                    | solve::LevelVerdict::Infeasible
                    | solve::LevelVerdict::Unbounded
            )
        })
        .count()
}

fn format_big_rat(v: Option<&BigRational>) -> String {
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
}

fn rel_gap_from_pair(obj: Option<&BigRational>, bnd: Option<&BigRational>) -> Option<f64> {
    let (Some(obj), Some(bnd)) = (obj, bnd) else {
        return None;
    };
    let diff = (obj - bnd).abs();
    let one = BigRational::from_integer(BigInt::from(1));
    let scale = obj.abs().max(one);

    (diff / scale).to_f64().filter(|g| g.is_finite())
}

fn blank_bench_row(
    id: crate::BenchIdentity,
    (status, verdict): (&str, &str),
    published: String,
    started: Instant,
    detail: String,
) -> crate::BenchRow {
    crate::BenchRow {
        id,
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published,
            check: "none".to_owned(),
            detail,
        },
        stats: crate::BenchStats {
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime::default(),
    }
}

fn run_miplib_with_phases(
    entry: &manifest::MiplibEntry,
    req: &miplib::MiplibRunRequest<'_>,
) -> (crate::BenchRow, PhaseRow) {
    let started = Instant::now();
    let group = match &entry.panel {
        Some(p) => format!("{}/{p}", entry.class),
        None => entry.class.clone(),
    };
    let published = match &entry.value {
        Some(v) => format!("{}:{v}", entry.status),
        None => entry.status.clone(),
    };
    let make_id = |rows: usize, cols: usize| crate::BenchIdentity {
        suite: "miplib".to_owned(),
        instance: entry.name.clone(),
        group: group.clone(),
        rows,
        cols,
    };
    let fail = |dims: (usize, usize), sv: (&str, &str), detail: String| {
        let row = blank_bench_row(
            make_id(dims.0, dims.1),
            sv,
            published.clone(),
            started,
            detail,
        );
        let phase = PhaseRow::from_row(&row, None);
        (row, phase)
    };

    let path = match entry.verified_path(req.data_dir) {
        Ok(p) => p,
        Err(err) => return fail((0, 0), ("refused", "refused"), err.to_string()),
    };
    let raw_parsed = match mps::Mps::read(&path) {
        Ok(m) => m,
        Err(err) => return fail((0, 0), ("refused", "refused"), err.to_string()),
    };
    let parsed = match req.permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed = mps::PermuteSeed::new(perm_idx, mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let dims = (parsed.rows().len(), parsed.columns().len());

    let mut raw_model = match mps::to_raw(&parsed) {
        Ok(m) => m,
        Err(err) => return fail(dims, ("refused", "refused"), err.to_string()),
    };
    if raw_model.objectives.is_empty() {
        let raw_sense = match parsed.sense() {
            mps::Sense::Minimise => raw::RawSense::Minimize,
            mps::Sense::Maximise => raw::RawSense::Maximize,
        };
        raw_model.objectives.push(raw::RawObjective::new(
            "",
            raw_sense,
            Vec::new(),
            decimal::Decimal::integer(0),
        ));
    }
    let raw_arc = Arc::new(raw_model);

    let spec = match scale::ExactScaler::exact().scale(&raw_arc, None) {
        Ok(s) => s,
        Err(scale::ScaleError::TriviallyInfeasible { .. }) => {
            let (verdict, detail) = match entry.published_bound() {
                Some(pub_bound) => {
                    match pub_bound.judge(parsed.sense(), "infeasible", None, None) {
                        manifest::MiplibVerdict::Pass => {
                            ("pass".to_owned(), "trivially infeasible".to_owned())
                        }
                        manifest::MiplibVerdict::Open => {
                            ("open".to_owned(), "trivially infeasible".to_owned())
                        }
                        manifest::MiplibVerdict::Refused => {
                            ("refused".to_owned(), "trivially infeasible".to_owned())
                        }
                        manifest::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
                        _ => ("wrong".to_owned(), "unknown verdict".to_owned()),
                    }
                }
                None => ("pass".to_owned(), "trivially infeasible".to_owned()),
            };
            let mut row = blank_bench_row(
                make_id(dims.0, dims.1),
                ("infeasible", &verdict),
                published,
                started,
                detail,
            );
            row.anytime.levels_done = 1;
            let phase = PhaseRow::from_row(&row, None);
            return (row, phase);
        }
        Err(err) => {
            return fail(
                dims,
                ("refused", "refused"),
                format!("entry refused: {err}"),
            );
        }
    };

    let rescale = Arc::new(spec.rescale.clone());
    let mip_problem = match problem::MipProblem::from_scaled_spec(&spec) {
        Ok(p) => Arc::new(p),
        Err(err) => {
            return fail(
                dims,
                ("refused", "refused"),
                format!("entry refused: {err}"),
            );
        }
    };

    let mut cfg = req.engine_config;
    cfg.control.work.work_limit = Some(
        req.raw_work_limit
            .unwrap_or_else(|| crate::work_unit_budget(req.budget_multiple)),
    );
    let (cfg_exec, core_exec) = match resolve_execution_modes(req.threads) {
        Ok(modes) => modes,
        Err(msg) => return fail(dims, ("error", "error"), msg),
    };
    cfg.runtime.execution = cfg_exec;

    let cancel = clock::CancelToken::new();
    let solve_opts = solve::SolveOptions::new()
        .with_execution(core_exec)
        .with_raw(Arc::clone(&raw_arc), Arc::clone(&rescale))
        .with_cancel(cancel.clone());
    let timed = run_with_timeout(req.timeout, &cancel, || {
        solve::LexOrchestrator::new().solve(mip_problem, &cfg, &solve_opts)
    });
    let timed_out = timed.outcome == TimeoutOutcome::TimedOut;
    let lex_out = match timed.value {
        Ok(out) => out,
        Err(err) => return fail(dims, ("error", "wrong"), err.to_string()),
    };

    let status = lex_status_str(lex_out.verdict(), lex_out.stop_reason(), timed_out);
    let objective = lex_out
        .levels
        .level_values
        .first()
        .and_then(|v| rescale.unscale_objective(0, v).ok())
        .map(|r| r.to_big_rational());
    let bound = match status {
        "infeasible" | "unbounded" => None,
        _ => lex_out
            .levels
            .dual_bounds
            .first()
            .and_then(Option::as_ref)
            .and_then(|b| rescale.unscale_objective(0, b).ok())
            .map(|r| r.to_big_rational()),
    };

    let unscaled_primals = match lex_out.incumbent() {
        Some(inc) => match rescale.unscale_primal(&inc.candidate.values) {
            Ok(vals) => Some(vals),
            Err(err) => {
                return fail(
                    dims,
                    ("error", "wrong"),
                    format!("unscale primal failed: {err}"),
                );
            }
        },
        None => None,
    };

    let (check_str, check_err) = match (&unscaled_primals, &objective) {
        (Some(primals), Some(claimed_obj)) => {
            match check::check_raw(&raw_arc, primals, check::CheckMode::Integral) {
                Ok(objs) => {
                    let recomputed = objs
                        .first()
                        .map_or_else(|| claimed_obj.clone(), |o| o.to_big_rational());
                    if recomputed != *claimed_obj {
                        (
                            format!("rejected: objective {recomputed} != {claimed_obj}"),
                            Some(format!(
                                "claimed objective {claimed_obj} differs from recomputed {recomputed}"
                            )),
                        )
                    } else if let Some(bnd) = &bound {
                        let duality_ok = match parsed.sense() {
                            mps::Sense::Minimise => bnd <= claimed_obj,
                            mps::Sense::Maximise => bnd >= claimed_obj,
                        };
                        if duality_ok {
                            ("met".to_owned(), None)
                        } else {
                            let msg = format!(
                                "dual bound {bnd} violates weak duality vs objective {claimed_obj}"
                            );
                            (format!("rejected: {msg}"), Some(msg))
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
    } else if status == "timeout" {
        ("timeout".to_owned(), "wall-clock timeout".to_owned())
    } else if let Some(pub_bound) = entry.published_bound() {
        match pub_bound.judge(parsed.sense(), status, objective.as_ref(), bound.as_ref()) {
            manifest::MiplibVerdict::Pass => ("pass".to_owned(), "-".to_owned()),
            manifest::MiplibVerdict::Open => ("open".to_owned(), "-".to_owned()),
            manifest::MiplibVerdict::Refused => ("refused".to_owned(), "-".to_owned()),
            manifest::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
            _ => ("wrong".to_owned(), "unknown verdict".to_owned()),
        }
    } else {
        (
            if matches!(status, "optimal" | "infeasible" | "unbounded") {
                "pass".to_owned()
            } else {
                "open".to_owned()
            },
            "-".to_owned(),
        )
    };

    let rel_gap = if status == "optimal" {
        Some(0.0)
    } else if matches!(
        status,
        "infeasible" | "unbounded" | "infeasible-or-unbounded"
    ) {
        None
    } else {
        rel_gap_from_pair(objective.as_ref(), bound.as_ref())
    };

    let row = crate::BenchRow {
        id: make_id(dims.0, dims.1),
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: format_big_rat(objective.as_ref()),
            bound: format_big_rat(bound.as_ref()),
            published,
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work: lex_out.metrics.total_raw(),
            nodes: lex_out.metrics.nodes_processed(),
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done: levels_done_count(&lex_out),
            has_incumbent: unscaled_primals.is_some(),
            root_heur_pct: Some(
                lex_out
                    .metrics
                    .phase_share_pct(metrics::Phase::RootHeuristics),
            ),
            root_lp_pct: Some(lex_out.metrics.phase_share_pct(metrics::Phase::RootLp)),
            rel_gap,
        },
    };
    let phase = PhaseRow::from_row(&row, Some(&lex_out.metrics));

    (row, phase)
}

fn verify_multilevel(
    prob: &problem::MipProblem,
    status: &str,
    lex_out: &solve::SolveOutcome,
    total_levels: usize,
) -> Option<String> {
    if status == "infeasible" {
        return Some("planted-feasible multilevel instance returned infeasible verdict".to_owned());
    }
    if status == "optimal" && lex_out.incumbent().is_none() {
        return Some("optimal verdict claimed without primal incumbent".to_owned());
    }
    if let Some(inc) = lex_out.incumbent() {
        match check::check_problem(prob, &inc.candidate.values, check::CheckMode::Integral) {
            Ok(checked_vals) => {
                if checked_vals != lex_out.levels.level_values {
                    return Some(format!(
                        "claimed level values {:?} != checked {:?}",
                        lex_out.levels.level_values, checked_vals
                    ));
                }
            }
            Err(err) => return Some(format!("check_problem rejected incumbent: {err}")),
        }
    }
    for (idx, rec) in lex_out.levels.records.iter().enumerate() {
        if let (Some(obj), Some(bnd)) = (&rec.bounds.objective_value, &rec.bounds.dual_bound)
            && bnd > obj
        {
            return Some(format!(
                "level {idx} dual bound {bnd} exceeds objective {obj}"
            ));
        }
        if rec.status.verdict == solve::LevelVerdict::Optimal
            && let (Some(obj), Some(bnd)) = (&rec.bounds.objective_value, &rec.bounds.dual_bound)
            && bnd != obj
        {
            return Some(format!(
                "optimal level {idx} dual bound {bnd} != objective {obj}"
            ));
        }
    }
    if status == "optimal" {
        if lex_out.levels.level_values.len() != total_levels {
            return Some(format!(
                "optimal status returned {} level values for {total_levels} levels",
                lex_out.levels.level_values.len()
            ));
        }
        for idx in 0..total_levels {
            let val = lex_out.levels.level_values.get(idx);
            let bnd = lex_out.levels.dual_bounds.get(idx).and_then(Option::as_ref);
            if val != bnd {
                return Some(format!(
                    "optimal level {idx} value {val:?} != dual bound {bnd:?}"
                ));
            }
        }
    }

    None
}

fn run_multilevel_with_phases(
    inst: &multilevel::MultilevelInstance,
    req: &multilevel::MultilevelRunRequest,
) -> (crate::BenchRow, PhaseRow) {
    let started = Instant::now();
    let effective_inst = match req.permutation {
        Some(p) if p > 0 => multilevel::permute_instance(inst, p),
        _ => inst.clone(),
    };
    let rows = effective_inst.problem.rows().len();
    let cols = effective_inst.problem.columns().len();
    let total_levels = effective_inst.problem.objectives().levels().count();
    let published = format!("levels:{total_levels}");
    let id = crate::BenchIdentity {
        suite: "multilevel".to_owned(),
        instance: inst.name.clone(),
        group: inst.family.to_owned(),
        rows,
        cols,
    };

    let mut cfg = req.engine_config;
    cfg.control.work.work_limit = Some(req.work_limit);
    let (cfg_exec, core_exec) = match resolve_execution_modes(req.threads) {
        Ok(modes) => modes,
        Err(msg) => {
            let row = blank_bench_row(id, ("error", "error"), published, started, msg);
            let phase = PhaseRow::from_row(&row, None);
            return (row, phase);
        }
    };
    cfg.runtime.execution = cfg_exec;

    let cancel = clock::CancelToken::new();
    let solve_opts = effective_inst
        .options
        .clone()
        .with_execution(core_exec)
        .with_cancel(cancel.clone());
    let prob_arc = Arc::new(effective_inst.problem);
    let timed = run_with_timeout(req.timeout, &cancel, || {
        solve::LexOrchestrator::new().solve(Arc::clone(&prob_arc), &cfg, &solve_opts)
    });
    let timed_out = timed.outcome == TimeoutOutcome::TimedOut;
    let lex_out = match timed.value {
        Ok(out) => out,
        Err(err) => {
            let row = blank_bench_row(id, ("error", "wrong"), published, started, err.to_string());
            let phase = PhaseRow::from_row(&row, None);
            return (row, phase);
        }
    };

    let status = lex_status_str(lex_out.verdict(), lex_out.stop_reason(), timed_out);
    let level0_obj = lex_out
        .levels
        .level_values
        .first()
        .map(number::Rational::to_big_rational);
    let level0_bnd = match status {
        "infeasible" | "unbounded" => None,
        _ => lex_out
            .levels
            .dual_bounds
            .first()
            .and_then(Option::as_ref)
            .map(number::Rational::to_big_rational),
    };
    let levels_done = levels_done_count(&lex_out);
    let has_incumbent = lex_out.incumbent().is_some();
    let check_err = verify_multilevel(&prob_arc, status, &lex_out, total_levels);
    let (check_str, verdict, detail) = if let Some(err) = check_err {
        (format!("rejected: {err}"), "wrong".to_owned(), err)
    } else if status == "timeout" {
        (
            if has_incumbent { "met" } else { "none" }.to_owned(),
            "timeout".to_owned(),
            "wall-clock timeout".to_owned(),
        )
    } else {
        let chk = if has_incumbent { "met" } else { "none" };
        let verd = if matches!(status, "optimal" | "infeasible" | "unbounded") {
            "pass"
        } else {
            "open"
        };
        (
            chk.to_owned(),
            verd.to_owned(),
            format!("levels={levels_done}/{total_levels}"),
        )
    };

    let rel_gap = if status == "optimal" {
        Some(0.0)
    } else if matches!(
        status,
        "infeasible" | "unbounded" | "infeasible-or-unbounded"
    ) || (levels_done < total_levels && lex_out.levels.records.len() == levels_done)
    {
        None
    } else {
        let last_rec = lex_out.levels.records.last();
        let last_obj = last_rec
            .and_then(|r| r.bounds.objective_value.as_ref())
            .map(number::Rational::to_big_rational);
        let last_bnd = last_rec
            .and_then(|r| r.bounds.dual_bound.as_ref())
            .map(number::Rational::to_big_rational);
        rel_gap_from_pair(last_obj.as_ref(), last_bnd.as_ref())
    };

    let row = crate::BenchRow {
        id,
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: format_big_rat(level0_obj.as_ref()),
            bound: format_big_rat(level0_bnd.as_ref()),
            published,
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work: lex_out.metrics.total_raw(),
            nodes: lex_out.metrics.nodes_processed(),
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done,
            has_incumbent,
            root_heur_pct: Some(
                lex_out
                    .metrics
                    .phase_share_pct(metrics::Phase::RootHeuristics),
            ),
            root_lp_pct: Some(lex_out.metrics.phase_share_pct(metrics::Phase::RootLp)),
            rel_gap,
        },
    };
    let phase = PhaseRow::from_row(&row, Some(&lex_out.metrics));

    (row, phase)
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

fn run_parallel<T, R, F>(items: &[T], workers: usize, func: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let n = items.len();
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

    #[test]
    fn phases_tsv_header_and_row_cover_all_eleven_phases_and_preserve_bench_row_parity() {
        let header = runner::phases_tsv_header();
        for phase in milp_mip::metrics::Phase::ALL {
            assert!(header.contains(&format!("{}_pct", phase.name())));
            assert!(header.contains(&format!("{}_raw", phase.name())));
        }

        let all = crate::multilevel::generate_suite();
        let inst = all
            .iter()
            .find(|i| i.name == "sbs_01_pack_2l")
            .expect("planted multilevel instance");
        let req = crate::multilevel::MultilevelRunRequest {
            work_limit: 500_000,
            threads: 1,
            engine_config: milp_mip::config::EngineConfig::default(),
            timeout: None,
            permutation: None,
        };
        let plain = crate::multilevel::run_instance(inst, &req);
        let (with_phases, phase_row) = runner::run_multilevel_with_phases(inst, &req);
        assert_eq!(with_phases.outcome, plain.outcome);
        assert_eq!(with_phases.stats.work, plain.stats.work);
        assert_eq!(with_phases.stats.nodes, plain.stats.nodes);
        assert_eq!(phase_row.work, plain.stats.work);
        assert_eq!(phase_row.phase_pct.len(), milp_mip::metrics::Phase::COUNT);

        let formatted = runner::format_phases_tsv(&[phase_row]);
        assert_eq!(formatted.lines().count(), 2);
        assert_eq!(
            formatted.lines().next().unwrap_or("").split('\t').count(),
            11 + 2 * milp_mip::metrics::Phase::COUNT
        );
    }
}
