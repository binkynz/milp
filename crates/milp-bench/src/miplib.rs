//! MIPLIB 2017 (185) calibrated benchmark runner executing through `milp-mip` (`LexOrchestrator`)
//! with independent exact checking against the unscaled [`raw::RawModel`] and published-bound
//! verdicts.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::{check, clock, exec as core_exec, model::problem, raw, scale};
use milp_exact::decimal;
use milp_format::mps;
use milp_mip::config::types as config_types;
use milp_mip::{config, metrics, solve};
use milp_testkit::manifest;

use crate::runner;

/// Curated 30-instance MIPLIB panel (`--only near-opt`) targeting tight-gap, symmetric, and
/// brittle instances.
pub const NEAR_OPT_PANEL: [&str; 30] = [
    "neos-3083819-nubu",
    "binkar10_1",
    "nu25-pr12",
    "neos17",
    "air05",
    "proteindesign122trx11p8",
    "mik-250-20-75-4",
    "icir97_tension",
    "pg",
    "neos-960392",
    "pg5_34",
    "supportcase18",
    "seymour1",
    "neos-1171448",
    "neos5",
    "ic97_potential",
    "physiciansched6-2",
    "neos-3627168-kasai",
    "mcsched",
    "assign1-5-8",
    "sp150x300d",
    "wachplan",
    "neos-1582420",
    "bppc4-08",
    "traininstance2",
    "roll3000",
    "blp-ar98",
    "piperout-08",
    "fhnw-binpack4-4",
    "neos-911970",
];

/// Request parameters for solving a single MIPLIB 2017 benchmark instance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct MiplibRunRequest<'a> {
    /// Directory containing downloaded `.mps.gz` files.
    pub data_dir: &'a Path,
    /// Calibrated deterministic work budget multiplier (each unit = `441_706` work units).
    pub budget_multiple: u32,
    /// Optional direct deterministic work-unit limit overriding `budget_multiple`.
    pub raw_work_limit: Option<u64>,
    /// Number of parallel solver worker threads (`>= 1`).
    pub threads: u16,
    /// Base `milp-mip` engine configuration.
    pub engine_config: config::EngineConfig,
    /// Optional per-instance wall-clock safety net.
    pub timeout: Option<Duration>,
    /// Optional deterministic row/column permutation index.
    pub permutation: Option<u32>,
}

/// Solves and independently checks one MIPLIB 2017 benchmark instance.
pub fn run_instance(entry: &manifest::MiplibEntry, req: &MiplibRunRequest<'_>) -> crate::BenchRow {
    let started = Instant::now();
    let group = match &entry.panel {
        Some(p) => format!("{}/{p}", entry.class),
        None => entry.class.clone(),
    };
    let published_str = match &entry.value {
        Some(v) => format!("{}:{v}", entry.status),
        None => entry.status.clone(),
    };

    let path = match entry.verified_path(req.data_dir) {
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
    let parsed = match req.permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed = mps::PermuteSeed::new(perm_idx, mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let rows = parsed.rows().len();
    let cols = parsed.columns().len();

    let mut raw_model = match mps::to_raw(&parsed) {
        Ok(m) => m,
        Err(err) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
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
            return judge_trivial_infeasible(
                entry,
                &group,
                (rows, cols),
                &published_str,
                parsed.sense(),
                started,
            );
        }
        Err(err) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("refused", "refused"),
                &published_str,
                started,
                format!("entry refused: {err}"),
            );
        }
    };

    let rescale = Arc::new(spec.rescale.clone());
    let mip_problem = match problem::MipProblem::from_scaled_spec(&spec) {
        Ok(p) => Arc::new(p),
        Err(err) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("refused", "refused"),
                &published_str,
                started,
                format!("entry refused: {err}"),
            );
        }
    };

    let mut cfg = req.engine_config;
    let work_limit = req
        .raw_work_limit
        .unwrap_or_else(|| crate::work_unit_budget(req.budget_multiple));
    cfg.control.work.work_limit = Some(work_limit);
    let (cfg_exec, core_exec) = if req.threads <= 1 {
        (
            config_types::ExecutionMode::Inline,
            core_exec::Execution::Inline,
        )
    } else {
        let Ok(cfg_wc) = config_types::WorkerCount::new(req.threads) else {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("error", "error"),
                &published_str,
                started,
                format!("invalid thread count {}", req.threads),
            );
        };
        let Ok(core_wc) = core_exec::WorkerCount::new(req.threads) else {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("error", "error"),
                &published_str,
                started,
                format!("invalid thread count {}", req.threads),
            );
        };
        (
            config_types::ExecutionMode::Dedicated(cfg_wc),
            core_exec::Execution::Dedicated(core_wc),
        )
    };
    cfg.runtime.execution = cfg_exec;

    let cancel = clock::CancelToken::new();
    let solve_opts = solve::SolveOptions::new()
        .with_execution(core_exec)
        .with_raw(Arc::clone(&raw_arc), Arc::clone(&rescale))
        .with_cancel(cancel.clone());

    let timed = runner::run_with_timeout(req.timeout, &cancel, || {
        solve::LexOrchestrator::new().solve(mip_problem, &cfg, &solve_opts)
    });
    let lex_res = timed.value;
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;

    let lex_out = match lex_res {
        Ok(out) => out,
        Err(err) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("error", "wrong"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };

    let status = match lex_out.verdict() {
        solve::LevelVerdict::Optimal => "optimal",
        solve::LevelVerdict::Infeasible => "infeasible",
        solve::LevelVerdict::Unbounded => "unbounded",
        solve::LevelVerdict::InfeasibleOrUnbounded => "infeasible-or-unbounded",
        solve::LevelVerdict::Feasible => "feasible",
        solve::LevelVerdict::Unknown
            if timed_out || lex_out.stop_reason() == solve::StopReason::Cancelled =>
        {
            "timeout"
        }
        _ => "unknown",
    };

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
                return error_row(
                    entry,
                    &group,
                    (rows, cols),
                    ("error", "wrong"),
                    &published_str,
                    started,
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

    let levels_done = lex_out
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
        .count();
    let rel_gap = if status == "optimal" {
        Some(0.0)
    } else if matches!(
        status,
        "infeasible" | "unbounded" | "infeasible-or-unbounded"
    ) {
        None
    } else if let (Some(obj), Some(bnd)) = (&objective, &bound) {
        let diff = (obj - bnd).abs();
        let one = BigRational::from_integer(BigInt::from(1));
        let scale = obj.abs().max(one);
        (diff / scale).to_f64().filter(|g| g.is_finite())
    } else {
        None
    };

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "miplib".to_owned(),
            instance: entry.name.clone(),
            group,
            rows,
            cols,
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: fmt_rat(objective.as_ref()),
            bound: fmt_rat(bound.as_ref()),
            published: published_str,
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
            has_incumbent: unscaled_primals.is_some(),
            root_heur_pct: Some(phase_share_pct(
                &lex_out.metrics,
                metrics::Phase::RootHeuristics,
            )),
            root_lp_pct: Some(phase_share_pct(&lex_out.metrics, metrics::Phase::RootLp)),
            rel_gap,
        },
    }
}

fn phase_share_pct(m: &metrics::SearchMetrics, phase: metrics::Phase) -> f64 {
    let total = m.total_raw();
    if total == 0 {
        return 0.0;
    }

    (100.0 * (m.phase_raw(phase) as f64) / (total as f64)).clamp(0.0, 100.0)
}

fn judge_trivial_infeasible(
    entry: &manifest::MiplibEntry,
    group: &str,
    (rows, cols): (usize, usize),
    published_str: &str,
    sense: mps::Sense,
    started: Instant,
) -> crate::BenchRow {
    let (verdict, detail) = match entry.published_bound() {
        Some(pub_bound) => match pub_bound.judge(sense, "infeasible", None, None) {
            manifest::MiplibVerdict::Pass => ("pass".to_owned(), "trivially infeasible".to_owned()),
            manifest::MiplibVerdict::Open => ("open".to_owned(), "trivially infeasible".to_owned()),
            manifest::MiplibVerdict::Refused => {
                ("refused".to_owned(), "trivially infeasible".to_owned())
            }
            manifest::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
            _ => ("wrong".to_owned(), "unknown verdict".to_owned()),
        },
        None => ("pass".to_owned(), "trivially infeasible".to_owned()),
    };

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "miplib".to_owned(),
            instance: entry.name.clone(),
            group: group.to_owned(),
            rows,
            cols,
        },
        outcome: crate::BenchOutcome {
            status: "infeasible".to_owned(),
            verdict,
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str.to_owned(),
            check: "none".to_owned(),
            detail,
        },
        stats: crate::BenchStats {
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done: 1,
            has_incumbent: false,
            root_heur_pct: Some(0.0),
            root_lp_pct: Some(0.0),
            rel_gap: None,
        },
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
) -> crate::BenchRow {
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "miplib".to_owned(),
            instance: entry.name.clone(),
            group: group.to_owned(),
            rows,
            cols,
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published.to_owned(),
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
