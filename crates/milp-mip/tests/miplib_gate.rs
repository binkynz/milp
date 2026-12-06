#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
#[cfg(feature = "vipr")]
use sha2::{Digest as _, Sha256};

use milp_core::model::problem;
use milp_core::{check, clock, exec, raw, scale};
use milp_exact::number;
use milp_format::mps as format_mps;
use milp_lp::mps as lp_mps;
use milp_mip::config::types;
use milp_mip::{config, executive, telemetry};

const TIER2_PANEL: [&str; 60] = [
    "30n20b8",
    "CMS750_4",
    "academictimetablesmall",
    "air05",
    "app1-1",
    "assign1-5-8",
    "b1c1s1",
    "binkar10_1",
    "blp-ar98",
    "bnatt400",
    "bnatt500",
    "bppc4-08",
    "brazil3",
    "chromaticindex1024-7",
    "chromaticindex512-7",
    "co-100",
    "cod105",
    "cryptanalysiskb128n5obj14",
    "cryptanalysiskb128n5obj16",
    "csched007",
    "csched008",
    "dano3_3",
    "decomp2",
    "eil33-2",
    "eilA101-2",
    "enlight_hard",
    "fhnw-binpack4-48",
    "gen-ip002",
    "gen-ip054",
    "gmu-35-40",
    "gmu-35-50",
    "icir97_tension",
    "irp",
    "k1mushroom",
    "lectsched-5-obj",
    "mzzv11",
    "n2seq36q",
    "neos-1171448",
    "neos-1171737",
    "neos-1582420",
    "neos-2657525-crna",
    "neos-3004026-krka",
    "neos-3083819-nubu",
    "neos-4387871-tavua",
    "neos-827175",
    "neos5",
    "neos8",
    "nu25-pr12",
    "pg",
    "pg5_34",
    "pk1",
    "radiationm18-12-05",
    "sct2",
    "seymour",
    "seymour1",
    "supportcase18",
    "swath1",
    "swath3",
    "traininstance6",
    "wachplan",
];

#[derive(Clone, Debug)]
struct ManifestEntry {
    name: String,
    #[cfg_attr(
        not(feature = "vipr"),
        expect(dead_code, reason = "checked when vipr feature is enabled")
    )]
    sha256: String,
    status: String,
    value: Option<String>,
    class: String,
    panel: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateMode {
    Tier1,
    Tier2,
    Perm3,
    Parallel4,
}

impl GateMode {
    fn from_env() -> Self {
        match env::var("MILP_GATE_MODE").ok().as_deref() {
            Some("tier2") => Self::Tier2,
            Some("perm3") => Self::Perm3,
            Some("parallel4") => Self::Parallel4,
            Some("tier1") | None | Some("") => Self::Tier1,
            Some(other) => panic!("unsupported MILP_GATE_MODE '{other}'"),
        }
    }
}

#[derive(Clone, Debug)]
struct InstanceRow {
    name: String,
    perm: u32,
    class: String,
    verdict: String,
    stop_reason: String,
    gate_result: String,
    proven: bool,
    has_incumbent: bool,
    has_bound: bool,
    wrong: bool,
    objective: String,
    dual_bound: String,
    published: String,
    nodes: u64,
    work_ticks: u64,
    wall_ms: u128,
    detail: String,
}

fn resolve_miplib_dir() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("MILP_MIPLIB_DIR")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        let p = PathBuf::from(xdg).join("milp").join("miplib");
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(home) = env::var("HOME")
        && !home.is_empty()
    {
        let primary = PathBuf::from(&home)
            .join(".cache")
            .join("milp")
            .join("miplib");
        if primary.is_dir() {
            return Some(primary);
        }
        let alt = PathBuf::from(home)
            .join(".cache")
            .join("milp")
            .join("benchmarks")
            .join("miplib");
        if alt.is_dir() {
            return Some(alt);
        }
    }

    None
}

fn load_manifest() -> Vec<ManifestEntry> {
    let manifest_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/manifests/miplib.tsv");
    let raw_text = fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", manifest_path.display()));
    let mut entries = Vec::new();
    for line in raw_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("name\t") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let Some(name) = cols.first().copied() else {
            continue;
        };
        let Some(sha256) = cols.get(1).copied() else {
            continue;
        };
        let Some(status) = cols.get(2).copied() else {
            continue;
        };
        let value = cols
            .get(3)
            .copied()
            .filter(|s| !s.is_empty() && *s != "-")
            .map(str::to_owned);
        let class = cols.get(4).copied().unwrap_or("-").to_owned();
        let panel = cols
            .get(5)
            .copied()
            .filter(|s| !s.is_empty() && *s != "-")
            .map(str::to_owned);
        entries.push(ManifestEntry {
            name: name.to_owned(),
            sha256: sha256.to_owned(),
            status: status.to_owned(),
            value,
            class,
            panel,
        });
    }

    entries
}

fn parse_decimal_rational(text: &str) -> Option<BigRational> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (mantissa_str, exp_pow) = match trimmed.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (trimmed, 0_i32),
    };
    let (neg, unsigned) = match mantissa_str.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (
            false,
            mantissa_str.strip_prefix('+').unwrap_or(mantissa_str),
        ),
    };
    let (whole, frac) = match unsigned.split_once('.') {
        Some((w, f)) => (w, f),
        None => (unsigned, ""),
    };
    let mut digits = String::with_capacity(whole.len() + frac.len());
    digits.push_str(whole);
    digits.push_str(frac);
    if digits.is_empty() {
        return None;
    }
    let frac_len = i32::try_from(frac.len()).ok()?;
    let net_exp = exp_pow.checked_sub(frac_len)?;
    let numer_mag = BigInt::parse_bytes(digits.as_bytes(), 10)?;
    let numer = if neg { -numer_mag } else { numer_mag };
    let ten = BigInt::from(10_u32);
    if net_exp >= 0 {
        let pow = u32::try_from(net_exp).ok()?;
        Some(BigRational::from_integer(numer * ten.pow(pow)))
    } else {
        let pow = u32::try_from(-net_exp).ok()?;
        Some(BigRational::new(numer, ten.pow(pow)))
    }
}

fn locate_and_verify_mps(dir: &Path, entry: &ManifestEntry) -> Result<PathBuf, String> {
    let gz = dir.join(format!("{}.mps.gz", entry.name));
    let plain = dir.join(format!("{}.mps", entry.name));
    let path = if gz.is_file() {
        gz
    } else if plain.is_file() {
        plain
    } else {
        return Err(format!("missing archive for {}", entry.name));
    };

    #[cfg(feature = "vipr")]
    if path.extension().and_then(|e| e.to_str()) == Some("gz") {
        let bytes = fs::read(&path).map_err(|e| e.to_string())?;
        let digest = Sha256::digest(&bytes);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        if !entry.sha256.is_empty() && hex != entry.sha256 {
            return Err(format!(
                "sha256 mismatch for {}: expected {} got {}",
                entry.name, entry.sha256, hex
            ));
        }
    }

    Ok(path)
}

fn big_from_rational(r: &number::Rational) -> BigRational {
    match r.as_ratio_i128() {
        Some((n, d)) => BigRational::new(BigInt::from(n), BigInt::from(d)),
        None => {
            let text = r.to_string();
            match text.split_once('/') {
                Some((n, d)) => {
                    let ni = BigInt::parse_bytes(n.as_bytes(), 10).unwrap_or_else(BigInt::zero);
                    let di =
                        BigInt::parse_bytes(d.as_bytes(), 10).unwrap_or_else(|| BigInt::from(1));
                    BigRational::new(ni, di)
                }
                None => BigRational::from_integer(
                    BigInt::parse_bytes(text.as_bytes(), 10).unwrap_or_else(BigInt::zero),
                ),
            }
        }
    }
}

fn judge_published(
    entry: &ManifestEntry,
    sense: format_mps::Sense,
    verdict: executive::LevelVerdict,
    objective: Option<&BigRational>,
    bound: Option<&BigRational>,
) -> Result<(), String> {
    let orient = |v: &BigRational| match sense {
        format_mps::Sense::Minimise => v.clone(),
        format_mps::Sense::Maximise => -v,
    };
    let obj = objective.map(orient);
    let bnd = bound.map(orient);

    if entry.status == "inf" {
        if matches!(
            verdict,
            executive::LevelVerdict::Optimal | executive::LevelVerdict::Feasible
        ) || obj.is_some()
        {
            return Err("claimed feasible/optimal on published infeasible instance".to_owned());
        }
        if matches!(
            verdict,
            executive::LevelVerdict::Unbounded | executive::LevelVerdict::InfeasibleOrUnbounded
        ) {
            return Err("claimed unbounded on published infeasible instance".to_owned());
        }
        return Ok(());
    }

    if entry.status == "unb" {
        if matches!(
            verdict,
            executive::LevelVerdict::Infeasible | executive::LevelVerdict::Optimal
        ) {
            return Err(
                "claimed finite optimal/infeasible on published unbounded instance".to_owned(),
            );
        }
        return Ok(());
    }

    if matches!(
        verdict,
        executive::LevelVerdict::Infeasible
            | executive::LevelVerdict::Unbounded
            | executive::LevelVerdict::InfeasibleOrUnbounded
    ) {
        return Err(format!(
            "claimed {verdict:?} on published {} instance",
            entry.status
        ));
    }

    if let Some(val_str) = &entry.value
        && let Some(pub_val) = parse_decimal_rational(val_str)
    {
        let target = orient(&pub_val);
        let mag = target.abs();
        let one = BigRational::from_integer(BigInt::from(1));
        let base = if mag > one { mag } else { one };
        let tol = base / BigInt::from(1_000_000_i64);
        let above = &target + &tol;
        let below = &target - &tol;

        if let Some(b) = &bnd
            && *b > above
        {
            return Err(format!(
                "proven bound {} lies above published {}",
                b.to_f64().unwrap_or(f64::NAN),
                target.to_f64().unwrap_or(f64::NAN)
            ));
        }
        if verdict == executive::LevelVerdict::Optimal
            && let Some(v) = &obj
            && (*v > above || *v < below)
        {
            return Err(format!(
                "claimed optimum {} disagrees with published {}",
                v.to_f64().unwrap_or(f64::NAN),
                target.to_f64().unwrap_or(f64::NAN)
            ));
        }
    }

    Ok(())
}

fn fmt_opt_big(v: Option<&BigRational>) -> String {
    match v {
        None => "-".to_owned(),
        Some(r) if r.is_integer() => r.numer().to_string(),
        Some(r) => r
            .to_f64()
            .map_or_else(|| r.to_string(), |f| format!("{f:.9}")),
    }
}

fn run_one(
    entry: &ManifestEntry,
    perm: u32,
    data_dir: &Path,
    mode: GateMode,
    timeout: Duration,
    work_limit: Option<u64>,
) -> InstanceRow {
    let started = Instant::now();
    let pub_str = entry
        .value
        .as_ref()
        .map_or_else(|| entry.status.clone(), |v| format!("{}:{v}", entry.status));

    let mps_path = match locate_and_verify_mps(data_dir, entry) {
        Ok(p) => p,
        Err(reason) => {
            return InstanceRow {
                name: entry.name.clone(),
                perm,
                class: entry.class.clone(),
                verdict: "refused".to_owned(),
                stop_reason: "Completed".to_owned(),
                gate_result: "refused".to_owned(),
                proven: false,
                has_incumbent: false,
                has_bound: false,
                wrong: false,
                objective: "-".to_owned(),
                dual_bound: "-".to_owned(),
                published: pub_str,
                nodes: 0,
                work_ticks: 0,
                wall_ms: started.elapsed().as_millis(),
                detail: reason,
            };
        }
    };

    let parsed = match format_mps::Mps::read(&mps_path) {
        Ok(m) => m,
        Err(err) => {
            return InstanceRow {
                name: entry.name.clone(),
                perm,
                class: entry.class.clone(),
                verdict: "refused".to_owned(),
                stop_reason: "Completed".to_owned(),
                gate_result: "refused".to_owned(),
                proven: false,
                has_incumbent: false,
                has_bound: false,
                wrong: false,
                objective: "-".to_owned(),
                dual_bound: "-".to_owned(),
                published: pub_str,
                nodes: 0,
                work_ticks: 0,
                wall_ms: started.elapsed().as_millis(),
                detail: err.to_string(),
            };
        }
    };
    let sense = parsed.sense();
    let permuted = if perm > 0 {
        let pseed =
            format_mps::PermuteSeed::new(perm, format_mps::PermuteSeed::hash_name(&entry.name));
        parsed.permute(pseed)
    } else {
        parsed
    };

    let raw_model = match lp_mps::to_raw(&permuted) {
        Ok(rm) => rm,
        Err(err) => {
            return InstanceRow {
                name: entry.name.clone(),
                perm,
                class: entry.class.clone(),
                verdict: "refused".to_owned(),
                stop_reason: "Completed".to_owned(),
                gate_result: "refused".to_owned(),
                proven: false,
                has_incumbent: false,
                has_bound: false,
                wrong: false,
                objective: "-".to_owned(),
                dual_bound: "-".to_owned(),
                published: pub_str,
                nodes: 0,
                work_ticks: 0,
                wall_ms: started.elapsed().as_millis(),
                detail: format!("to_raw failed: {err}"),
            };
        }
    };

    let scaled =
        match scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
            .scale(&raw_model, None)
        {
            Ok(s) => s,
            Err(err) => {
                return InstanceRow {
                    name: entry.name.clone(),
                    perm,
                    class: entry.class.clone(),
                    verdict: "refused".to_owned(),
                    stop_reason: "Completed".to_owned(),
                    gate_result: "refused".to_owned(),
                    proven: false,
                    has_incumbent: false,
                    has_bound: false,
                    wrong: false,
                    objective: "-".to_owned(),
                    dual_bound: "-".to_owned(),
                    published: pub_str,
                    nodes: 0,
                    work_ticks: 0,
                    wall_ms: started.elapsed().as_millis(),
                    detail: format!("scale refused: {err}"),
                };
            }
        };

    let problem = match problem::MipProblem::from_scaled_spec(&scaled) {
        Ok(p) => Arc::new(p),
        Err(err) => {
            return InstanceRow {
                name: entry.name.clone(),
                perm,
                class: entry.class.clone(),
                verdict: "refused".to_owned(),
                stop_reason: "Completed".to_owned(),
                gate_result: "refused".to_owned(),
                proven: false,
                has_incumbent: false,
                has_bound: false,
                wrong: false,
                objective: "-".to_owned(),
                dual_bound: "-".to_owned(),
                published: pub_str,
                nodes: 0,
                work_ticks: 0,
                wall_ms: started.elapsed().as_millis(),
                detail: format!("lower refused: {err}"),
            };
        }
    };

    let mut cfg = config::EngineConfig::default().with_work_limit(work_limit);
    let execution = match mode {
        GateMode::Parallel4 => {
            let wc = types::WorkerCount::new(4).unwrap();
            cfg = cfg.with_execution(types::ExecutionMode::Dedicated(wc));
            exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap())
        }
        GateMode::Tier1 | GateMode::Tier2 | GateMode::Perm3 => exec::Execution::Inline,
    };

    let cancel = clock::CancelToken::new();
    let watchdog_cancel = cancel.clone();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watchdog_done = Arc::clone(&done);
    let watchdog = thread::spawn(move || {
        let deadline = Instant::now() + timeout;
        while !watchdog_done.load(std::sync::atomic::Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                watchdog_cancel.cancel();
                break;
            }
            let rem = deadline.saturating_duration_since(now);
            thread::sleep(rem.min(Duration::from_millis(50)));
        }
    });

    let solve_res = executive::solve_with(problem, &cfg, execution, Some(&cancel));
    done.store(true, std::sync::atomic::Ordering::Release);
    let _ = watchdog.join();

    let outcome = match solve_res {
        Ok(o) => o,
        Err(err) => {
            return InstanceRow {
                name: entry.name.clone(),
                perm,
                class: entry.class.clone(),
                verdict: "error".to_owned(),
                stop_reason: "error".to_owned(),
                gate_result: "wrong".to_owned(),
                proven: false,
                has_incumbent: false,
                has_bound: false,
                wrong: true,
                objective: "-".to_owned(),
                dual_bound: "-".to_owned(),
                published: pub_str,
                nodes: 0,
                work_ticks: 0,
                wall_ms: started.elapsed().as_millis(),
                detail: format!("solve error: {err}"),
            };
        }
    };

    let obj_rescale = scaled.rescale.objectives().first();
    let scaled_obj = outcome.level_values.first().cloned();
    let raw_obj_exact = scaled_obj
        .as_ref()
        .map(|v| obj_rescale.map_or_else(|| v.clone(), |r| r.unscale(v)));
    let scaled_bnd = outcome.dual_bounds.first().and_then(|b| b.clone());
    let raw_bnd_exact = scaled_bnd
        .as_ref()
        .map(|b| obj_rescale.map_or_else(|| b.clone(), |r| r.unscale(b)));

    let mut wrong_detail: Option<String> = None;

    // Independent exact raw-model verification for every claimed incumbent.
    if let Some(inc) = &outcome.incumbent {
        let raw_pt = scaled.rescale.unscale_primal(&inc.candidate.values);
        match raw_pt {
            Ok(pt) => match check::check_raw(&raw_model, &pt, check::CheckMode::Integral) {
                Ok(checked_objs) => {
                    if let (Some(checked), Some(claimed)) = (checked_objs.first(), &raw_obj_exact)
                        && checked != claimed
                    {
                        wrong_detail = Some(format!(
                            "raw objective mismatch: check_raw={checked} solver={claimed}"
                        ));
                    }
                }
                Err(violation) => {
                    wrong_detail = Some(format!("check_raw rejected incumbent: {violation}"));
                }
            },
            Err(err) => {
                wrong_detail = Some(format!("unscale_primal failed: {err}"));
            }
        }
    }

    // Dual-primal consistency in minimized scaled space: dual_bound <= primal_obj.
    if wrong_detail.is_none()
        && let (Some(sb), Some(sp)) = (&scaled_bnd, &scaled_obj)
        && sb > sp
    {
        wrong_detail = Some(format!("scaled dual bound {sb} exceeds primal {sp}"));
    }

    let big_obj = raw_obj_exact.as_ref().map(big_from_rational);
    let big_bnd = raw_bnd_exact.as_ref().map(big_from_rational);

    if wrong_detail.is_none()
        && let Err(reason) = judge_published(
            entry,
            sense,
            outcome.verdict,
            big_obj.as_ref(),
            big_bnd.as_ref(),
        )
    {
        wrong_detail = Some(reason);
    }

    let wrong = wrong_detail.is_some();
    let proven = matches!(
        outcome.verdict,
        executive::LevelVerdict::Optimal
            | executive::LevelVerdict::Infeasible
            | executive::LevelVerdict::Unbounded
    );
    let gate_result = if wrong {
        "wrong".to_owned()
    } else if proven {
        "pass".to_owned()
    } else {
        "open".to_owned()
    };

    if env::var("MILP_GATE_VERBOSE_PHASES").is_ok_and(|v| v == "1") {
        let phase_summary: Vec<String> = telemetry::Phase::ALL
            .iter()
            .filter_map(|&p| {
                let raw = outcome.telemetry.phase_raw(p);
                (raw > 0).then(|| format!("{}={raw}", p.name()))
            })
            .collect();
        eprintln!(
            "PHASES {}: ms={} total_raw={} nodes={} pruned={} branched={} sb={} cuts={}/{} verdict={:?} stop={:?} [{}]",
            entry.name,
            started.elapsed().as_millis(),
            outcome.telemetry.total_raw(),
            outcome.telemetry.nodes_processed(),
            outcome.telemetry.nodes_pruned(),
            outcome.telemetry.nodes_branched(),
            outcome.telemetry.strong_probes(),
            outcome.telemetry.cuts_applied(),
            outcome.telemetry.cuts_generated(),
            outcome.verdict,
            outcome.stop_reason,
            phase_summary.join(" ")
        );
    }

    InstanceRow {
        name: entry.name.clone(),
        perm,
        class: entry.class.clone(),
        verdict: format!("{:?}", outcome.verdict),
        stop_reason: format!("{:?}", outcome.stop_reason),
        gate_result,
        proven,
        has_incumbent: outcome.incumbent.is_some(),
        has_bound: big_bnd.is_some(),
        wrong,
        objective: fmt_opt_big(big_obj.as_ref()),
        dual_bound: fmt_opt_big(big_bnd.as_ref()),
        published: pub_str,
        nodes: outcome.telemetry.nodes_processed(),
        work_ticks: outcome.telemetry.total_ticks().get(),
        wall_ms: started.elapsed().as_millis(),
        detail: wrong_detail.unwrap_or_else(|| "-".to_owned()),
    }
}

fn select_tasks(manifest: &[ManifestEntry], mode: GateMode) -> Vec<(ManifestEntry, u32)> {
    let tier2_set: BTreeSet<&str> = TIER2_PANEL.iter().copied().collect();
    let quick_panel = env::var("MILP_GATE_PANEL").ok().as_deref() == Some("quick");
    match mode {
        GateMode::Tier1 | GateMode::Parallel4 => manifest
            .iter()
            .filter(|e| !quick_panel || matches!(e.panel.as_deref(), Some("proven" | "tight-gap")))
            .map(|e| (e.clone(), 0_u32))
            .collect(),
        GateMode::Tier2 => manifest
            .iter()
            .filter(|e| tier2_set.contains(e.name.as_str()))
            .map(|e| (e.clone(), 0_u32))
            .collect(),
        GateMode::Perm3 => {
            let mut out = Vec::new();
            for e in manifest.iter().filter(|e| {
                if quick_panel {
                    matches!(e.panel.as_deref(), Some("proven" | "tight-gap"))
                } else {
                    tier2_set.contains(e.name.as_str())
                }
            }) {
                for seed in 0..3_u32 {
                    out.push((e.clone(), seed));
                }
            }
            out
        }
    }
}

#[test]
#[ignore = "requires local MIPLIB 2017 archive configured via MILP_MIPLIB_DIR or standard cache"]
fn miplib_gate() {
    let Some(data_dir) = resolve_miplib_dir() else {
        eprintln!(
            "skipping miplib_gate: set MILP_MIPLIB_DIR or populate $XDG_CACHE_HOME/milp/miplib"
        );
        return;
    };

    let mode = GateMode::from_env();
    let timeout_secs: u64 = env::var("MILP_GATE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(45);
    let timeout = Duration::from_secs(timeout_secs);
    let work_limit: Option<u64> = env::var("MILP_GATE_WORK_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok());
    let default_workers = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 8);
    let outer_workers: usize = env::var("MILP_GATE_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if mode == GateMode::Parallel4 {
            1
        } else {
            default_workers
        })
        .max(1);

    let manifest = load_manifest();
    let mut tasks = select_tasks(&manifest, mode);
    if let Ok(filter) = env::var("MILP_GATE_FILTER")
        && !filter.is_empty()
    {
        let keep: BTreeSet<&str> = filter.split(',').collect();
        tasks.retain(|(e, _)| keep.contains(e.name.as_str()));
    }
    assert!(
        !tasks.is_empty(),
        "manifest selection for {mode:?} produced zero instances"
    );

    let gate_started = Instant::now();
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Arc<Mutex<Vec<Option<InstanceRow>>>> =
        Arc::new(Mutex::new(vec![None; tasks.len()]));

    thread::scope(|scope| {
        for _ in 0..outer_workers {
            scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((entry, perm)) = tasks.get(idx) else {
                        break;
                    };
                    let row = run_one(entry, *perm, &data_dir, mode, timeout, work_limit);
                    let mut guard = results.lock().unwrap();
                    if let Some(slot) = guard.get_mut(idx) {
                        *slot = Some(row);
                    }
                }
            });
        }
    });

    let rows: Vec<InstanceRow> = results
        .lock()
        .unwrap()
        .iter()
        .filter_map(Clone::clone)
        .collect();

    if let Ok(out_path) = env::var("MILP_GATE_OUT")
        && !out_path.is_empty()
    {
        if let Some(parent) = Path::new(&out_path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        let file =
            File::create(&out_path).unwrap_or_else(|e| panic!("failed to create {out_path}: {e}"));
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "name\tperm\tclass\tverdict\tstop_reason\tgate_result\tobjective\tdual_bound\tpublished\tnodes\twork_ticks\twall_ms\tdetail"
        )
        .unwrap();
        for r in &rows {
            writeln!(
                writer,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.name,
                r.perm,
                r.class,
                r.verdict,
                r.stop_reason,
                r.gate_result,
                r.objective,
                r.dual_bound,
                r.published,
                r.nodes,
                r.work_ticks,
                r.wall_ms,
                r.detail
            )
            .unwrap();
        }
        writer.flush().unwrap();
    }

    let proven = rows.iter().filter(|r| r.proven).count();
    let inc = rows.iter().filter(|r| r.has_incumbent).count();
    let bnd = rows.iter().filter(|r| r.has_bound).count();
    let wrong = rows.iter().filter(|r| r.wrong).count();
    let consistent = wrong == 0 && rows.len() == tasks.len();
    let wall_ms = gate_started.elapsed().as_millis();

    println!(
        "miplib_gate({mode:?}): total={} proven={proven} inc={inc} bnd={bnd} wrong={wrong} consistent={consistent} wall_ms={wall_ms}",
        rows.len()
    );
    for r in rows.iter().filter(|r| r.wrong) {
        eprintln!("WRONG {}: perm={} detail={}", r.name, r.perm, r.detail);
    }

    assert_eq!(wrong, 0, "miplib_gate observed {wrong} wrong results");
    let _ = raw::RawSense::Minimize;
}
