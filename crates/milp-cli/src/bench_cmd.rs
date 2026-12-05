//! Unified benchmark fetcher, parallel exact runner, and paired TSV diff/gate driver for
//! Netlib+Kennington (109) and MIPLIB 2017 (185).

pub mod diff;
pub mod miplib;
pub mod netlib;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};

use milp_testkit::manifest;

use crate::solve_cmd;
use crate::{BenchCommand, FetchArgs, RunArgs, SuiteKind};

/// Unified benchmark result row shared identically across Netlib and MIPLIB runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchRow {
    pub suite: String,
    pub instance: String,
    pub group: String,
    pub rows: usize,
    pub cols: usize,
    pub status: String,
    pub verdict: String,
    pub objective: String,
    pub bound: String,
    pub published: String,
    pub check: String,
    pub work: u64,
    pub nodes: u64,
    pub pivots: u64,
    pub wall_ms: u128,
    pub detail: String,
}

impl BenchRow {
    /// Tab-separated header line for the unified benchmark schema.
    pub const HEADER: &'static str = "suite\tinstance\tgroup\trows\tcols\tstatus\tverdict\tobjective\tbound\tpublished\tcheck\twork\tnodes\tpivots\twall_ms\tdetail";

    /// Formats this row as a single TSV line (sanitizing tabs/newlines in detail).
    pub fn to_tsv_line(&self) -> String {
        let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            clean(&self.suite),
            clean(&self.instance),
            clean(&self.group),
            self.rows,
            self.cols,
            clean(&self.status),
            clean(&self.verdict),
            clean(&self.objective),
            clean(&self.bound),
            clean(&self.published),
            clean(&self.check),
            self.work,
            self.nodes,
            self.pivots,
            self.wall_ms,
            clean(&self.detail),
        )
    }

    /// Parses one TSV line conforming to [`BenchRow::HEADER`].
    pub fn parse_tsv_line(line: &str, line_num: usize) -> Result<BenchRow, String> {
        let parts: Vec<&str> = line.split('\t').collect();
        let [
            suite,
            instance,
            group,
            rows,
            cols,
            status,
            verdict,
            objective,
            bound,
            published,
            check,
            work,
            nodes,
            pivots,
            wall_ms,
            detail,
        ] = parts.as_slice()
        else {
            return Err(format!(
                "line {line_num}: expected 16 tab-separated fields, found {}",
                parts.len()
            ));
        };

        let parse_usize = |s: &str, f: &str| {
            s.parse::<usize>()
                .map_err(|_| format!("line {line_num}: invalid {f} '{s}'"))
        };
        let parse_u64 = |s: &str, f: &str| {
            s.parse::<u64>()
                .map_err(|_| format!("line {line_num}: invalid {f} '{s}'"))
        };
        let parse_u128 = |s: &str, f: &str| {
            s.parse::<u128>()
                .map_err(|_| format!("line {line_num}: invalid {f} '{s}'"))
        };

        Ok(BenchRow {
            suite: (*suite).to_owned(),
            instance: (*instance).to_owned(),
            group: (*group).to_owned(),
            rows: parse_usize(rows, "rows")?,
            cols: parse_usize(cols, "cols")?,
            status: (*status).to_owned(),
            verdict: (*verdict).to_owned(),
            objective: (*objective).to_owned(),
            bound: (*bound).to_owned(),
            published: (*published).to_owned(),
            check: (*check).to_owned(),
            work: parse_u64(work, "work")?,
            nodes: parse_u64(nodes, "nodes")?,
            pivots: parse_u64(pivots, "pivots")?,
            wall_ms: parse_u128(wall_ms, "wall_ms")?,
            detail: (*detail).to_owned(),
        })
    }

    /// Whether this row indicates a soundness contradiction or internal fault.
    pub fn is_wrong(&self) -> bool {
        matches!(self.verdict.as_str(), "wrong" | "error")
    }
}

/// Dispatches `milp bench <fetch|run|diff>`.
pub fn run(cmd: BenchCommand) -> Result<ExitCode, String> {
    match cmd {
        BenchCommand::Fetch(args) => run_fetch(args),
        BenchCommand::Run(args) => run_bench(args),
        BenchCommand::Diff(args) => diff::run_diff(args),
    }
}

/// Resolves the benchmark cache root (`--cache`, `$MILP_BENCH_CACHE`, or `$HOME/.cache/milp/benchmarks`).
pub fn resolve_cache_dir(override_dir: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(dir) = override_dir {
        return Ok(dir.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("MILP_BENCH_CACHE")
        && !env_dir.trim().is_empty()
    {
        return Ok(PathBuf::from(env_dir));
    }
    let home = std::env::var("HOME").map_err(|_| {
        "HOME environment variable is unset; pass --cache or set MILP_BENCH_CACHE".to_owned()
    })?;
    Ok(PathBuf::from(home).join(".cache/milp/benchmarks"))
}

/// Resolves the manifest path for `suite` (`--manifest` or `bench/manifests/<suite>.tsv`).
pub fn resolve_manifest_path(
    suite: SuiteKind,
    override_path: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = override_path {
        return Ok(path.to_path_buf());
    }
    let rel = match suite {
        SuiteKind::Netlib => "bench/manifests/netlib.tsv",
        SuiteKind::Miplib => "bench/manifests/miplib.tsv",
    };
    let cwd_candidate = PathBuf::from(rel);
    if cwd_candidate.exists() {
        return Ok(cwd_candidate);
    }
    let repo_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join(rel));
    if let Some(path) = repo_candidate
        && path.exists()
    {
        return Ok(path);
    }

    Err(format!(
        "could not locate {rel}; run from workspace root or pass --manifest <path>"
    ))
}

fn parse_filter(only: Option<&str>) -> Option<BTreeSet<String>> {
    only.map(|csv| {
        csv.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    })
}

fn run_fetch(args: FetchArgs) -> Result<ExitCode, String> {
    let cache_root = resolve_cache_dir(args.cache.as_deref())?;
    let manifest_path = resolve_manifest_path(args.suite, args.manifest.as_deref())?;
    let filter = parse_filter(args.only.as_deref());

    match args.suite {
        SuiteKind::Netlib => {
            let entries = manifest::load_netlib(&manifest_path).map_err(|e| e.to_string())?;
            let dest_dir = cache_root.join("netlib");
            fs::create_dir_all(&dest_dir)
                .map_err(|e| format!("creating {}: {e}", dest_dir.display()))?;
            let selected: Vec<&manifest::NetlibEntry> = entries
                .iter()
                .filter(|e| {
                    filter
                        .as_ref()
                        .is_none_or(|f| f.contains(&e.name) || f.contains(&e.group))
                })
                .collect();
            let (mut skipped, mut fetched) = (0_usize, 0_usize);
            for entry in selected {
                if entry.load_mps_text(&dest_dir).is_ok() {
                    skipped += 1;
                    continue;
                }
                fetch_netlib_entry(entry, &dest_dir)?;
                fetched += 1;
                eprintln!("fetched netlib/{} (SHA-256 verified)", entry.name);
            }
            println!(
                "fetch netlib: fetched={fetched} cached={skipped} dir={}",
                dest_dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        SuiteKind::Miplib => {
            let entries = manifest::load_miplib(&manifest_path).map_err(|e| e.to_string())?;
            let dest_dir = cache_root.join("miplib");
            fs::create_dir_all(&dest_dir)
                .map_err(|e| format!("creating {}: {e}", dest_dir.display()))?;
            let selected: Vec<&manifest::MiplibEntry> = entries
                .iter()
                .filter(|e| {
                    filter.as_ref().is_none_or(|f| {
                        f.contains(&e.name)
                            || f.contains(&e.class)
                            || e.panel.as_ref().is_some_and(|p| f.contains(p))
                    })
                })
                .collect();
            let (mut skipped, mut fetched) = (0_usize, 0_usize);
            for entry in selected {
                if entry.verified_path(&dest_dir).is_ok() {
                    skipped += 1;
                    continue;
                }
                fetch_miplib_entry(entry, &dest_dir)?;
                fetched += 1;
                eprintln!("fetched miplib/{} (SHA-256 verified)", entry.name);
            }
            println!(
                "fetch miplib: fetched={fetched} cached={skipped} dir={}",
                dest_dir.display()
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn curl_download(url: &str, dest: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .arg("-fsSL")
        .arg("--retry")
        .arg("3")
        .arg("-A")
        .arg("milp-bench/0.1")
        .arg("-o")
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| format!("spawning curl for {url}: {e}"))?;
    if !status.success() {
        let _ = fs::remove_file(dest);
        return Err(format!("curl failed for {url} with status {status}"));
    }
    Ok(())
}

fn fetch_netlib_entry(entry: &manifest::NetlibEntry, dest_dir: &Path) -> Result<(), String> {
    let tmp_raw = dest_dir.join(format!(".{}.raw.tmp", entry.name));
    curl_download(&entry.url, &tmp_raw)?;
    let raw_bytes =
        fs::read(&tmp_raw).map_err(|e| format!("reading downloaded {}: {e}", tmp_raw.display()))?;
    let _ = fs::remove_file(&tmp_raw);

    let got_fetched = manifest::sha256_hex(&raw_bytes);
    if got_fetched != entry.sha256_fetched {
        return Err(format!(
            "{}: downloaded SHA-256 {got_fetched} != manifest {}",
            entry.name, entry.sha256_fetched
        ));
    }

    let compressed = if entry.url.ends_with(".gz") {
        use std::io::Read as _;
        let mut s = String::new();
        flate2::read::GzDecoder::new(raw_bytes.as_slice())
            .read_to_string(&mut s)
            .map_err(|e| format!("{}: decompressing fetched archive: {e}", entry.name))?;
        s
    } else {
        String::from_utf8(raw_bytes)
            .map_err(|e| format!("{}: fetched file is not UTF-8/ASCII: {e}", entry.name))?
    };

    let mps_text = manifest::emps::expand(&compressed)
        .map_err(|e| format!("{}: expanding Netlib format: {e}", entry.name))?;
    let got_mps = manifest::sha256_hex(mps_text.as_bytes());
    if got_mps != entry.sha256_mps {
        return Err(format!(
            "{}: expanded MPS SHA-256 {got_mps} != manifest {}",
            entry.name, entry.sha256_mps
        ));
    }

    let tmp_gz = dest_dir.join(format!(".{}.mps.gz.tmp", entry.name));
    let final_gz = dest_dir.join(format!("{}.mps.gz", entry.name));
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(mps_text.as_bytes())
        .map_err(|e| format!("{}: gzip encoding: {e}", entry.name))?;
    let gz_bytes = enc
        .finish()
        .map_err(|e| format!("{}: finishing gzip stream: {e}", entry.name))?;
    fs::write(&tmp_gz, gz_bytes).map_err(|e| format!("writing {}: {e}", tmp_gz.display()))?;
    fs::rename(&tmp_gz, &final_gz).map_err(|e| {
        format!(
            "renaming {} -> {}: {e}",
            tmp_gz.display(),
            final_gz.display()
        )
    })?;

    Ok(())
}

fn fetch_miplib_entry(entry: &manifest::MiplibEntry, dest_dir: &Path) -> Result<(), String> {
    let url = entry.upstream_url();
    let tmp = dest_dir.join(format!(".{}.mps.gz.tmp", entry.name));
    let final_path = dest_dir.join(format!("{}.mps.gz", entry.name));
    curl_download(&url, &tmp)?;
    let bytes = fs::read(&tmp).map_err(|e| format!("reading downloaded {}: {e}", tmp.display()))?;
    let got = manifest::sha256_hex(&bytes);
    if got != entry.sha256 {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "{}: downloaded SHA-256 {got} != manifest {}",
            entry.name, entry.sha256
        ));
    }
    fs::rename(&tmp, &final_path).map_err(|e| {
        format!(
            "renaming {} -> {}: {e}",
            tmp.display(),
            final_path.display()
        )
    })?;
    Ok(())
}

fn run_bench(args: RunArgs) -> Result<ExitCode, String> {
    let manifest_path = resolve_manifest_path(args.suite, args.manifest.as_deref())?;
    let data_dir = match &args.data {
        Some(dir) => dir.clone(),
        None => {
            let cache = resolve_cache_dir(None)?;
            match args.suite {
                SuiteKind::Netlib => cache.join("netlib"),
                SuiteKind::Miplib => cache.join("miplib"),
            }
        }
    };
    let workers = args.workers.max(1);
    if args.permutations == 0 {
        return Err("--permutations must be at least 1".to_owned());
    }
    let permutations = args.permutations;
    let filter = parse_filter(args.only.as_deref());
    let timeout = match args.timeout {
        Some(secs) => {
            if !secs.is_finite() || secs <= 0.0 {
                return Err("--timeout must be a positive finite number of seconds".to_owned());
            }
            Some(Duration::from_secs_f64(secs))
        }
        None => None,
    };

    let rows: Vec<BenchRow> = match args.suite {
        SuiteKind::Netlib => {
            let entries = manifest::load_netlib(&manifest_path).map_err(|e| e.to_string())?;
            let selected: Vec<manifest::NetlibEntry> = entries
                .into_iter()
                .filter(|e| {
                    filter
                        .as_ref()
                        .is_none_or(|f| f.contains(&e.name) || f.contains(&e.group))
                })
                .collect();
            if selected.is_empty() {
                return Err("no Netlib instances matched the filter".to_owned());
            }
            let scale = args.scale;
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
                    row.instance = format!("{}#p{perm_idx}", entry.name);
                    row
                })
            }
        }
        SuiteKind::Miplib => {
            let entries = manifest::load_miplib(&manifest_path).map_err(|e| e.to_string())?;
            let selected: Vec<manifest::MiplibEntry> = entries
                .into_iter()
                .filter(|e| {
                    filter.as_ref().is_none_or(|f| {
                        f.contains(&e.name)
                            || f.contains(&e.class)
                            || e.panel.as_ref().is_some_and(|p| f.contains(p))
                    })
                })
                .collect();
            if selected.is_empty() {
                return Err("no MIPLIB instances matched the filter".to_owned());
            }
            let settings = match args.settings.as_deref() {
                Some(path) => solve_cmd::load_settings_json(path)?,
                None => milp_search::settings::Settings::default(),
            };
            let budget = args.budget.max(1);
            if permutations == 1 {
                run_parallel(&selected, workers, |entry| {
                    miplib::run_instance(entry, &data_dir, budget, settings, timeout, None)
                })
            } else {
                let tasks: Vec<(&manifest::MiplibEntry, u32)> = selected
                    .iter()
                    .flat_map(|entry| (0..permutations).map(move |perm_idx| (entry, perm_idx)))
                    .collect();
                run_parallel(&tasks, workers, |(entry, perm_idx)| {
                    let mut row = miplib::run_instance(
                        entry,
                        &data_dir,
                        budget,
                        settings,
                        timeout,
                        Some(*perm_idx),
                    );
                    row.instance = format!("{}#p{perm_idx}", entry.name);
                    row
                })
            }
        }
    };

    let mut tsv_out = String::new();
    tsv_out.push_str(BenchRow::HEADER);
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
            let json = serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())?;
            fs::write(out_path, format!("{json}\n"))
                .map_err(|e| format!("writing {}: {e}", out_path.display()))?;
        } else {
            fs::write(out_path, &tsv_out)
                .map_err(|e| format!("writing {}: {e}", out_path.display()))?;
        }
    }

    let wrong = rows.iter().filter(|r| r.is_wrong()).count();
    if wrong > 0 {
        eprintln!("{wrong} wrong/error instance(s) detected");
        return Ok(ExitCode::FAILURE);
    }

    Ok(ExitCode::SUCCESS)
}

fn report_permutation_summary(rows: &[BenchRow], permutations: u32) {
    let mut grouped: BTreeMap<&str, Vec<&BenchRow>> = BTreeMap::new();
    for row in rows {
        let base = row
            .instance
            .rsplit_once("#p")
            .map_or(row.instance.as_str(), |(name, _)| name);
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
            .filter(|r| matches!(r.verdict.as_str(), "exact" | "pass"))
            .count();
        let inc = inst_rows
            .iter()
            .filter(|r| r.objective != "-" && !r.objective.is_empty())
            .count();
        let bnd = inst_rows
            .iter()
            .filter(|r| r.bound != "-" && !r.bound.is_empty())
            .count();
        let wrong = inst_rows.iter().filter(|r| r.is_wrong()).count();
        let timeout = inst_rows
            .iter()
            .filter(|r| r.verdict == "timeout" || r.status == "timeout")
            .count();
        let work_sum: u128 = inst_rows.iter().map(|r| u128::from(r.work)).sum();
        let work_min = inst_rows.iter().map(|r| r.work).min().unwrap_or(0);
        let work_max = inst_rows.iter().map(|r| r.work).max().unwrap_or(0);
        let wall_sum: u128 = inst_rows.iter().map(|r| r.wall_ms).sum();
        let denom = n.max(1) as f64;
        let work_mean = (work_sum as f64) / denom;
        let wall_mean = (wall_sum as f64) / denom;

        let opt_objs: BTreeSet<&str> = inst_rows
            .iter()
            .filter(|r| r.status == "optimal" && r.objective != "-")
            .map(|r| r.objective.as_str())
            .collect();
        let has_infeasible = inst_rows.iter().any(|r| r.status == "infeasible");
        let has_feasible = inst_rows
            .iter()
            .any(|r| matches!(r.status.as_str(), "optimal" | "feasible" | "unbounded"));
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
            wall_log_sum += ((r.wall_ms as f64) + 10.0).ln();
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

fn run_parallel<T, F>(items: &[T], workers: usize, func: F) -> Vec<BenchRow>
where
    T: Sync,
    F: Fn(&T) -> BenchRow + Sync,
{
    let n = items.len();
    let slots: Vec<Mutex<Option<BenchRow>>> = (0..n).map(|_| Mutex::new(None)).collect();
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
