//! MIPLIB 2017 (185) calibrated benchmark runner executing through `milp::mps` with independent
//! exact verification against [`milp::check::check_mps`], [`fmt_mps::Mps`], and published bounds.

use std::num::NonZeroU64;
use std::path::Path;
use std::time::{Duration, Instant};

use num_traits::{Signed as _, ToPrimitive as _};

use milp::{check, exec, mps, options, outcome};
use milp_core::raw;
use milp_exact::decimal;
use milp_format::mps as fmt_mps;

use crate::{checker, estimate, integral, manifest, runner};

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

/// Curated 45-instance MIPLIB development panel (`--only dev-core`) balancing proven/borderline,
/// tight-gap cut-closure, and feasibility-critical instances.
pub const DEV_CORE_PANEL: [&str; 45] = [
    // Proven / borderline (13)
    "ex10",
    "ex9",
    "neos-1171448",
    "nw04",
    "irp",
    "app1-1",
    "neos-1122047",
    "piperout-27",
    "sp150x300d",
    "neos8",
    "neos-827175",
    "neos-3004026-krka",
    "decomp2",
    // Tight-gap / cut & closure (18)
    "radiationm40-10-02",
    "gmu-35-40",
    "neos-3083819-nubu",
    "gmu-35-50",
    "n2seq36q",
    "nu25-pr12",
    "mik-250-20-75-4",
    "neos-2978193-inde",
    "neos-3627168-kasai",
    "fiball",
    "gen-ip054",
    "air05",
    "gen-ip002",
    "binkar10_1",
    "sct2",
    "icir97_tension",
    "neos5",
    "ic97_potential",
    // Feasibility / no-incumbent / fragile (14)
    "csched007",
    "csched008",
    "bnatt400",
    "bnatt500",
    "piperout-08",
    "peg-solitaire-a3",
    "fhnw-binpack4-4",
    "neos859080",
    "enlight_hard",
    "roll3000",
    "wachplan",
    "co-100",
    "neos-4387871-tavua",
    "traininstance2",
];

/// Curated 26-instance MIPLIB cut-development panel (`--only cut-dev`) combining the 18 tight-gap
/// targets with 8 cut-sensitive proven instances.
pub const CUT_DEV_PANEL: [&str; 26] = [
    // Tight-gap / cut & closure (18)
    "radiationm40-10-02",
    "gmu-35-40",
    "neos-3083819-nubu",
    "gmu-35-50",
    "n2seq36q",
    "nu25-pr12",
    "mik-250-20-75-4",
    "neos-2978193-inde",
    "neos-3627168-kasai",
    "fiball",
    "gen-ip054",
    "air05",
    "gen-ip002",
    "binkar10_1",
    "sct2",
    "icir97_tension",
    "neos5",
    "ic97_potential",
    // Cut-sensitive proven (8)
    "irp",
    "nw04",
    "neos-1171448",
    "app1-1",
    "neos-1122047",
    "piperout-27",
    "sp150x300d",
    "neos8",
];

/// Curated 20-instance MIPLIB feasibility-development panel (`--only feas-dev`) combining the 14
/// feasibility targets with 6 root-stuck no-incumbent instances.
pub const FEAS_DEV_PANEL: [&str; 20] = [
    // Feasibility / fragile (14)
    "csched007",
    "csched008",
    "bnatt400",
    "bnatt500",
    "piperout-08",
    "peg-solitaire-a3",
    "fhnw-binpack4-4",
    "neos859080",
    "enlight_hard",
    "roll3000",
    "wachplan",
    "co-100",
    "neos-4387871-tavua",
    "traininstance2",
    // Root-stuck no-incumbent (6)
    "neos-5049753-cuanza",
    "bab6",
    "irish-electricity",
    "triptim1",
    "academictimetablesmall",
    "satellites2-40",
];

/// Request parameters for solving a single MIPLIB 2017 benchmark instance.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct MiplibRunRequest<'a> {
    /// Directory containing downloaded `.mps.gz` files.
    pub data_dir: &'a Path,
    /// Calibrated deterministic work budget multiplier (each unit = `441_706` work units).
    pub budget_multiple: u32,
    /// Optional direct deterministic work-unit limit overriding `budget_multiple`.
    pub raw_work_limit: Option<u64>,
    /// Optional branch-and-bound node limit overriding work-unit budgets (`1` = root only).
    pub node_limit: Option<NonZeroU64>,
    /// Number of parallel solver worker threads (`>= 1`).
    pub threads: u16,
    /// Base solver configuration.
    pub options: options::Options,
    /// Optional per-instance wall-clock safety net.
    pub timeout: Option<Duration>,
    /// Optional deterministic row/column permutation index.
    pub permutation: Option<u32>,
    /// Optional per-component deterministic ablation overrides.
    pub ablation: Option<&'a milp_model::ablation::AblationOverrides>,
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

    let (parsed, raw_model) = match load_miplib_instance(entry, req) {
        Ok(pair) => pair,
        Err((shape, detail)) => {
            return error_row(
                entry,
                &group,
                shape,
                ("refused", "refused"),
                &published_str,
                started,
                detail,
            );
        }
    };
    let rows = parsed.rows().len();
    let cols = parsed.columns().len();
    let sense = parsed.sense();

    let loaded = match mps::load_parsed(parsed) {
        Ok(m) => m,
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
    let Some(built) = loaded.model() else {
        let (nnz, max_col_nnz) = crate::raw_matrix_sparsity(&raw_model);
        let mut row =
            judge_trivial_infeasible(entry, &group, (rows, cols), &published_str, sense, started);
        row.id.nnz = Some(nnz);
        row.id.max_col_nnz = Some(max_col_nnz);
        return row;
    };

    let (opts, work_budget_for_metrics) = match build_miplib_options(req) {
        Ok(pair) => pair,
        Err(detail) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("error", "error"),
                &published_str,
                started,
                detail,
            );
        }
    };
    let (out, timed_out, recorder) =
        match solve_built_miplib(entry, sense, built, &opts, work_budget_for_metrics, req) {
            Ok(res) => res,
            Err(detail) => {
                return error_row(
                    entry,
                    &group,
                    (rows, cols),
                    ("error", "wrong"),
                    &published_str,
                    started,
                    detail,
                );
            }
        };

    evaluate_miplib_outcome(
        &MiplibEvalContext {
            entry,
            group: &group,
            shape: (rows, cols),
            sense,
            raw_model: &raw_model,
            loaded: &loaded,
            published_str: &published_str,
            budget: work_budget_for_metrics,
            node_limit: req.node_limit,
        },
        &out,
        timed_out,
        recorder,
        started,
    )
}

fn solve_built_miplib(
    entry: &manifest::MiplibEntry,
    sense: fmt_mps::Sense,
    built: &milp::model::BuiltModel,
    opts: &options::Options,
    work_budget_for_metrics: u64,
    req: &MiplibRunRequest<'_>,
) -> Result<(outcome::Outcome, bool, RunRecorder), String> {
    let mut recorder = RunRecorder {
        gap: integral::GapRecorder::new(
            reference_bound(entry, sense),
            integral::Horizon::from_budget(work_budget_for_metrics),
        ),
        tree: estimate::TreeRecorder::new(),
        last_event_work: 0,
    };
    let cancel = exec::CancelToken::new();
    let timed = runner::run_with_timeout(req.timeout, &cancel, || match req.ablation {
        Some(ablation) => {
            built.solve_with_ablation(opts, ablation, Some(&cancel), Some(&mut recorder))
        }
        None => built.solve_with(opts, &[], Some(&cancel), Some(&mut recorder)),
    });
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;
    let out = timed.value.map_err(|e| e.to_string())?;
    Ok((out, timed_out, recorder))
}

fn build_miplib_options(req: &MiplibRunRequest<'_>) -> Result<(options::Options, u64), String> {
    let (limits, work_budget_for_metrics) = resolve_miplib_limits(req)?;
    let execution = resolve_execution(req.threads)?;
    let opts = req
        .options
        .clone()
        .with_limits(limits)
        .with_execution(execution);
    Ok((opts, work_budget_for_metrics))
}

fn load_miplib_instance(
    entry: &manifest::MiplibEntry,
    req: &MiplibRunRequest<'_>,
) -> Result<(fmt_mps::Mps, raw::RawModel), ((usize, usize), String)> {
    let path = entry
        .verified_path(req.data_dir)
        .map_err(|e| ((0, 0), e.to_string()))?;
    let raw_parsed = fmt_mps::Mps::read(&path).map_err(|e| ((0, 0), e.to_string()))?;
    let parsed = match req.permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed =
                fmt_mps::PermuteSeed::new(perm_idx, fmt_mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let shape = (parsed.rows().len(), parsed.columns().len());
    let sense = parsed.sense();
    let mut raw_model = fmt_mps::to_raw(&parsed).map_err(|e| (shape, e.to_string()))?;
    if raw_model.objectives.is_empty() {
        let raw_sense = match sense {
            fmt_mps::Sense::Minimise => raw::RawSense::Minimize,
            fmt_mps::Sense::Maximise => raw::RawSense::Maximize,
        };
        raw_model.objectives.push(raw::RawObjective::new(
            "",
            raw_sense,
            Vec::new(),
            decimal::Decimal::integer(0),
        ));
    }

    Ok((parsed, raw_model))
}

fn resolve_miplib_limits(req: &MiplibRunRequest<'_>) -> Result<(options::Limits, u64), String> {
    if let Some(nodes) = req.node_limit {
        let mut limits = req.options.limits;
        limits.work = None;
        limits.nodes = Some(nodes);
        return Ok((limits, 0_u64));
    }
    let work_limit = req
        .raw_work_limit
        .unwrap_or_else(|| crate::work_unit_budget(req.budget_multiple));
    let work_units = options::WorkUnits::new(work_limit)
        .map_err(|_| format!("invalid zero work limit {work_limit}"))?;
    let mut limits = req.options.limits;
    limits.nodes = None;
    limits.work = Some(work_units);
    Ok((limits, work_limit))
}

fn resolve_execution(threads: u16) -> Result<exec::Execution, String> {
    if threads <= 1 {
        return Ok(exec::Execution::Inline);
    }
    let wc =
        exec::WorkerCount::new(threads).map_err(|_| format!("invalid thread count {threads}"))?;
    Ok(exec::Execution::Dedicated(wc))
}

/// Observer feeding both the gap integrals and the tree-estimate accuracy of one run.
struct RunRecorder {
    gap: integral::GapRecorder,
    tree: estimate::TreeRecorder,
    last_event_work: u64,
}

impl outcome::Observer for RunRecorder {
    fn on_event(&mut self, event: &outcome::ProgressEvent) {
        if let outcome::ProgressEvent::IncumbentAccepted { work_units, .. }
        | outcome::ProgressEvent::DualBoundImproved { work_units, .. }
        | outcome::ProgressEvent::EpochCommitted { work_units, .. } = event
        {
            self.last_event_work = self.last_event_work.max(*work_units);
        }
        self.gap.on_event(event);
        self.tree.on_event(event);
    }
}

fn reference_bound(
    entry: &manifest::MiplibEntry,
    sense: fmt_mps::Sense,
) -> Option<integral::ReferenceBound> {
    let integral_sense = match sense {
        fmt_mps::Sense::Minimise => integral::Sense::Minimize,
        fmt_mps::Sense::Maximise => integral::Sense::Maximize,
    };
    match entry.published_bound()? {
        manifest::published::PublishedBound::Optimal(v) => {
            Some(integral::ReferenceBound::Optimal(v))
        }
        manifest::published::PublishedBound::Best(v) => Some(integral::ReferenceBound::BestKnown {
            value: v,
            sense: integral_sense,
        }),
        manifest::published::PublishedBound::Infeasible
        | manifest::published::PublishedBound::Unbounded
        | manifest::published::PublishedBound::Unknown => None,
    }
}

fn closure_for_status(status: &str) -> integral::Closure {
    if matches!(status, "optimal" | "infeasible" | "unbounded") {
        integral::Closure::Proven
    } else {
        integral::Closure::Open
    }
}

struct MiplibEvalContext<'a> {
    entry: &'a manifest::MiplibEntry,
    group: &'a str,
    shape: (usize, usize),
    sense: fmt_mps::Sense,
    raw_model: &'a raw::RawModel,
    loaded: &'a mps::LoadedMps,
    published_str: &'a str,
    budget: u64,
    node_limit: Option<NonZeroU64>,
}

fn evaluate_miplib_outcome(
    ctx: &MiplibEvalContext<'_>,
    out: &outcome::Outcome,
    timed_out: bool,
    recorder: RunRecorder,
    started: Instant,
) -> crate::BenchRow {
    let MiplibEvalContext {
        entry,
        group,
        shape: (rows, cols),
        sense,
        raw_model,
        loaded,
        published_str,
        budget,
        node_limit,
    } = *ctx;
    let status = runner::outcome_status_str(out, timed_out);
    let objective = out.objective().map(|r| r.to_big());
    let bound = match status {
        "infeasible" | "unbounded" => None,
        _ => out.dual_bound().map(|r| r.to_big()),
    };

    let solution_vals: Option<Vec<num_rational::BigRational>> = out
        .solution()
        .map(|sol| sol.values().iter().map(|r| r.to_big()).collect());

    let (check_str, check_err) = verify_miplib_solution(
        loaded,
        out,
        raw_model,
        solution_vals.as_deref(),
        objective.as_ref(),
        bound.as_ref(),
    );
    let (verdict, detail) = judge_miplib_verdict(
        entry,
        sense,
        status,
        check_err,
        objective.as_ref(),
        bound.as_ref(),
    );

    let stats = out.stats();
    let clock_work = out
        .levels()
        .first()
        .map_or(stats.work_units, |lvl| lvl.work_units)
        .max(stats.work_units)
        .max(recorder.last_event_work);
    let detail = miplib_detail(
        out, status, timed_out, clock_work, budget, node_limit, detail,
    );
    let phases = crate::BenchPhases::from_stats(stats);
    let anytime = build_miplib_anytime(
        status,
        (objective.as_ref(), bound.as_ref(), solution_vals.is_some()),
        out,
        recorder,
        clock_work,
        &phases,
    );
    let (nnz, max_col_nnz) = crate::raw_matrix_sparsity(raw_model);
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "miplib".to_owned(),
            instance: entry.name.clone(),
            group: group.to_owned(),
            rows,
            cols,
            nnz: Some(nnz),
            max_col_nnz: Some(max_col_nnz),
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: crate::fmt_big_rat(objective.as_ref()),
            bound: crate::fmt_big_rat(bound.as_ref()),
            published: published_str.to_owned(),
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work: clock_work,
            nodes: stats.nodes,
            pivots: stats.simplex_pivots,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime,
        phases: Some(phases),
    }
}

fn build_miplib_anytime(
    status: &str,
    (objective, bound, has_incumbent): (
        Option<&num_rational::BigRational>,
        Option<&num_rational::BigRational>,
        bool,
    ),
    out: &outcome::Outcome,
    recorder: RunRecorder,
    clock_work: u64,
    phases: &crate::BenchPhases,
) -> crate::BenchAnytime {
    let levels_done = out
        .levels()
        .iter()
        .filter(|lvl| {
            matches!(
                lvl.status,
                outcome::LevelStatus::Optimal
                    | outcome::LevelStatus::Infeasible
                    | outcome::LevelStatus::Unbounded
            )
        })
        .count();
    let rel_gap = compute_miplib_rel_gap(status, objective, bound);
    let stats = out.stats();
    let closure = closure_for_status(status);
    let tree = recorder.tree.finish(stats.tree.ppm, clock_work);
    let tree_estimate_error = if closure == integral::Closure::Proven {
        tree.error
    } else {
        None
    };
    let integrals = recorder.gap.finish(&integral::Terminal {
        objective,
        bound,
        closure,
        work_used: clock_work,
    });
    let (root_heur_pct, root_lp_pct) = phases.root_shares_pct(clock_work);

    crate::BenchAnytime {
        levels_done,
        has_incumbent,
        root_heur_pct,
        root_lp_pct,
        rel_gap,
        incumbent_trail: crate::BenchIncumbentTrail::from_stats(stats),
        gap_integral: Some(integrals.gap),
        primal_integral: integrals.primal,
        tree_progress_final: tree.progress_final,
        tree_estimate_error,
    }
}

fn miplib_detail(
    out: &outcome::Outcome,
    status: &str,
    timed_out: bool,
    clock_work: u64,
    budget: u64,
    node_limit: Option<NonZeroU64>,
    detail: String,
) -> String {
    if detail != "-" {
        return detail;
    }
    let base_detail = runner::stop_detail(out, status, timed_out, clock_work, budget);
    if let Some(nodes) = node_limit
        && matches!(status, "feasible" | "unknown")
        && (base_detail == "-" || base_detail == "node_limit")
    {
        return format!("node_limit:{}", nodes.get());
    }
    base_detail
}

fn verify_miplib_solution(
    loaded: &mps::LoadedMps,
    out: &outcome::Outcome,
    raw_model: &raw::RawModel,
    solution_vals: Option<&[num_rational::BigRational]>,
    objective: Option<&num_rational::BigRational>,
    bound: Option<&num_rational::BigRational>,
) -> (String, Option<String>) {
    match (check::check_mps(loaded, out), solution_vals, objective) {
        (Err(viol), _, _) => (format!("rejected: {viol}"), Some(viol.to_string())),
        (Ok(()), Some(primals), Some(claimed_obj)) => {
            match checker::MilpChecker::check_raw_model(
                raw_model,
                primals,
                Some(claimed_obj),
                bound,
            ) {
                Ok(_) => ("met".to_owned(), None),
                Err(rej) => (format!("rejected: {rej}"), Some(rej.to_string())),
            }
        }
        (Ok(()), None, Some(_)) => (
            "missing".to_owned(),
            Some("objective claimed with no primal solution".to_owned()),
        ),
        (Ok(()), _, None) => ("none".to_owned(), None),
    }
}

fn judge_miplib_verdict(
    entry: &manifest::MiplibEntry,
    sense: fmt_mps::Sense,
    status: &str,
    check_err: Option<String>,
    objective: Option<&num_rational::BigRational>,
    bound: Option<&num_rational::BigRational>,
) -> (String, String) {
    if let Some(err) = check_err {
        return ("wrong".to_owned(), err);
    }
    if status == "timeout" {
        return ("timeout".to_owned(), "wall-clock timeout".to_owned());
    }
    let Some(pub_bound) = entry.published_bound() else {
        let verdict = if matches!(status, "optimal" | "infeasible" | "unbounded") {
            "pass"
        } else {
            "open"
        };
        return (verdict.to_owned(), "-".to_owned());
    };
    match pub_bound.judge(sense, status, objective, bound) {
        manifest::published::MiplibVerdict::Pass => ("pass".to_owned(), "-".to_owned()),
        manifest::published::MiplibVerdict::Open => ("open".to_owned(), "-".to_owned()),
        manifest::published::MiplibVerdict::Refused => ("refused".to_owned(), "-".to_owned()),
        manifest::published::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
    }
}

fn compute_miplib_rel_gap(
    status: &str,
    objective: Option<&num_rational::BigRational>,
    bound: Option<&num_rational::BigRational>,
) -> Option<f64> {
    if status == "optimal" {
        return Some(0.0);
    }
    if matches!(
        status,
        "infeasible" | "unbounded" | "infeasible-or-unbounded"
    ) {
        return None;
    }
    let (Some(obj), Some(bnd)) = (objective, bound) else {
        return None;
    };
    let diff = (obj - bnd).abs();
    let one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1));
    let denom = obj.abs().max(one);
    (diff / denom).to_f64().filter(|g| g.is_finite())
}

fn judge_trivial_infeasible(
    entry: &manifest::MiplibEntry,
    group: &str,
    (rows, cols): (usize, usize),
    published_str: &str,
    sense: fmt_mps::Sense,
    started: Instant,
) -> crate::BenchRow {
    let trivial =
        integral::GapRecorder::new(reference_bound(entry, sense), integral::Horizon::WorkUsed)
            .finish(&integral::Terminal {
                objective: None,
                bound: None,
                closure: integral::Closure::Proven,
                work_used: 0,
            });
    let (verdict, detail) = match entry.published_bound() {
        Some(pub_bound) => match pub_bound.judge(sense, "infeasible", None, None) {
            manifest::published::MiplibVerdict::Pass => {
                ("pass".to_owned(), "trivially infeasible".to_owned())
            }
            manifest::published::MiplibVerdict::Open => {
                ("open".to_owned(), "trivially infeasible".to_owned())
            }
            manifest::published::MiplibVerdict::Refused => {
                ("refused".to_owned(), "trivially infeasible".to_owned())
            }
            manifest::published::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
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
            nnz: None,
            max_col_nnz: None,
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
            root_heur_pct: None,
            root_lp_pct: None,
            rel_gap: None,
            incumbent_trail: crate::BenchIncumbentTrail::default(),
            gap_integral: Some(trivial.gap),
            primal_integral: trivial.primal,
            tree_progress_final: None,
            tree_estimate_error: None,
        },
        phases: None,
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
            nnz: None,
            max_col_nnz: None,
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
        phases: None,
    }
}

#[cfg(test)]
mod tests {

    use milp_format::mps as fmt_mps;

    use crate::{integral, manifest};

    fn synthetic_entry(status: &str, value: Option<&str>) -> manifest::MiplibEntry {
        manifest::MiplibEntry {
            name: "synthetic_case".to_owned(),
            sha256: String::new(),
            status: status.to_owned(),
            value: value.map(ToOwned::to_owned),
            class: "core".to_owned(),
            panel: None,
        }
    }

    #[test]
    fn infeasible_or_unbounded_maps_to_open_closure() {
        assert_eq!(
            super::closure_for_status("optimal"),
            integral::Closure::Proven
        );
        assert_eq!(
            super::closure_for_status("infeasible"),
            integral::Closure::Proven
        );
        assert_eq!(
            super::closure_for_status("unbounded"),
            integral::Closure::Proven
        );
        assert_eq!(
            super::closure_for_status("infeasible-or-unbounded"),
            integral::Closure::Open
        );
        assert_eq!(
            super::closure_for_status("feasible"),
            integral::Closure::Open
        );
        assert_eq!(
            super::closure_for_status("unknown"),
            integral::Closure::Open
        );
        assert_eq!(
            super::closure_for_status("timeout"),
            integral::Closure::Open
        );

        // Verify an `infeasible-or-unbounded` run with no incumbent keeps gap_integral == 1.0.
        let rec = integral::GapRecorder::new(None, integral::Horizon::from_budget(100));
        let integrals = rec.finish(&integral::Terminal {
            objective: None,
            bound: None,
            closure: super::closure_for_status("infeasible-or-unbounded"),
            work_used: 25,
        });
        assert!((integrals.gap - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stop_detail_encodes_work_limit_memory_limit_and_post_budget_overrun() {
        let mut m = milp::model::Model::new();
        let x = m.bin_var().unwrap();
        m.minimize(x).unwrap();
        let built = m.build().unwrap();
        let out = built.solve(&milp::options::Options::default()).unwrap();

        assert_eq!(
            crate::runner::stop_detail(&out, "optimal", false, 50_000, 100_000),
            "-"
        );
        assert_eq!(
            crate::runner::stop_detail(&out, "optimal", false, 120_000, 100_000),
            "budget:100000"
        );
        assert_eq!(
            crate::runner::stop_detail(&out, "timeout", false, 50_000, 100_000),
            "wall-clock timeout"
        );
        assert_eq!(
            crate::runner::stop_detail(&out, "feasible", true, 50_000, 100_000),
            "wall-clock timeout"
        );

        // Two-row knapsack with tiny work budget stops with `StopReason::WorkLimit`.
        let mut km = milp::model::Model::new();
        let xs: Vec<milp::model::Var> = (0..20).map(|_| km.bin_var().unwrap()).collect();
        let row1: milp::model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(4 + (i * 7) % 23).unwrap()))
            .collect();
        let row2: milp::model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + (i * 11) % 23).unwrap()))
            .collect();
        let obj: milp::model::LinearExpr = xs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(9 + (i * 5) % 19).unwrap()))
            .collect();
        km.constrain(row1.le(101)).unwrap();
        km.constrain(row2.le(101)).unwrap();
        km.maximize(obj).unwrap();
        let kbuilt = km.build().unwrap();
        let kopts = milp::options::Options::new().with_limits(milp::options::Limits::work(
            milp::options::WorkUnits::new(50).unwrap(),
        ));
        let kout = kbuilt.solve(&kopts).unwrap();
        if matches!(
            kout,
            milp::outcome::Outcome::Feasible(_) | milp::outcome::Outcome::Unknown(_)
        ) {
            let level_work = kout
                .levels()
                .first()
                .map_or(kout.stats().work_units, |l| l.work_units);
            let cw = level_work.max(kout.stats().work_units);
            assert_eq!(
                crate::runner::stop_detail(&kout, "feasible", false, cw, 50),
                "work_limit:50"
            );
        }
    }

    #[test]
    fn reference_bound_preserves_best_vs_optimal_and_sense() {
        let hundred = num_rational::BigRational::from_integer(num_bigint::BigInt::from(100));
        let best_entry = synthetic_entry("best", Some("100"));
        assert_eq!(
            super::reference_bound(&best_entry, fmt_mps::Sense::Minimise),
            Some(integral::ReferenceBound::BestKnown {
                value: hundred.clone(),
                sense: integral::Sense::Minimize,
            })
        );
        assert_eq!(
            super::reference_bound(&best_entry, fmt_mps::Sense::Maximise),
            Some(integral::ReferenceBound::BestKnown {
                value: hundred.clone(),
                sense: integral::Sense::Maximize,
            })
        );

        let opt_entry = synthetic_entry("opt", Some("100"));
        assert_eq!(
            super::reference_bound(&opt_entry, fmt_mps::Sense::Maximise),
            Some(integral::ReferenceBound::Optimal(hundred))
        );

        let inf_entry = synthetic_entry("inf", None);
        assert_eq!(
            super::reference_bound(&inf_entry, fmt_mps::Sense::Minimise),
            None
        );
    }
}
