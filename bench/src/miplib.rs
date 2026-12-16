//! MIPLIB 2017 (185) calibrated benchmark runner executing through `milp::mps` with independent
//! exact verification against [`milp::check::check_mps`], [`fmt_mps::Mps`], and published bounds.

use std::num::NonZeroU64;
use std::path::Path;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};

use milp::{check, exec, mps, options, outcome};
use milp_core::{raw, scale};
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

    let raw_parsed = match fmt_mps::Mps::read(&path) {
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
            let seed =
                fmt_mps::PermuteSeed::new(perm_idx, fmt_mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let rows = parsed.rows().len();
    let cols = parsed.columns().len();

    let mut raw_model = match fmt_mps::to_raw(&parsed) {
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

    if let Err(err) = scale::ExactScaler::exact().scale(&raw_model, None) {
        if matches!(err, scale::ScaleError::TriviallyInfeasible { .. }) {
            return judge_trivial_infeasible(
                entry,
                &group,
                (rows, cols),
                &published_str,
                parsed.sense(),
                started,
            );
        }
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

    let mps_text = match parsed.text() {
        Ok(text) => text,
        Err(err) => {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("refused", "refused"),
                &published_str,
                started,
                format!("serializing MPS failed: {err}"),
            );
        }
    };
    let loaded = match mps::load_str(&mps_text) {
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

    let (budget_opt, work_budget_for_metrics) = if let Some(nodes) = req.node_limit {
        (options::Budget::Nodes(nodes), 0_u64)
    } else {
        let work_limit = req
            .raw_work_limit
            .unwrap_or_else(|| crate::work_unit_budget(req.budget_multiple));
        let Ok(work_units) = options::WorkUnits::new(work_limit) else {
            return error_row(
                entry,
                &group,
                (rows, cols),
                ("error", "error"),
                &published_str,
                started,
                format!("invalid zero work limit {work_limit}"),
            );
        };
        (options::Budget::Work(work_units), work_limit)
    };
    let parallelism = if req.threads <= 1 {
        options::Parallelism::Sequential
    } else {
        let Ok(wc) = exec::WorkerCount::new(req.threads) else {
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
        options::Parallelism::Workers(wc)
    };

    let opts = req
        .options
        .clone()
        .with_budget(budget_opt)
        .with_parallelism(parallelism);

    let mut recorder = RunRecorder {
        gap: integral::GapRecorder::new(
            reference_bound(entry, parsed.sense()),
            integral::Horizon::from_budget(work_budget_for_metrics),
        ),
        tree: estimate::TreeRecorder::new(),
        last_event_work: 0,
    };
    let cancel = exec::CancelToken::new();
    let timed = runner::run_with_timeout(req.timeout, &cancel, || {
        loaded.solve_with(&opts, &[], Some(&cancel), Some(&mut recorder))
    });
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;

    let out = match timed.value {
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

    evaluate_miplib_outcome(
        &MiplibEvalContext {
            entry,
            group: &group,
            shape: (rows, cols),
            parsed: &parsed,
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
    parsed: &'a fmt_mps::Mps,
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
        parsed,
        raw_model,
        loaded,
        published_str,
        budget,
        node_limit,
    } = *ctx;
    let status = outcome_status_str(out, timed_out);
    let objective = out.objective().map(|r| r.to_big());
    let bound = match status {
        "infeasible" | "unbounded" => None,
        _ => out.dual_bound().map(|r| r.to_big()),
    };

    let solution_vals: Option<Vec<BigRational>> = out
        .solution()
        .map(|sol| sol.values().iter().map(|r| r.to_big()).collect());

    let (check_str, check_err) = match (check::check_mps(loaded, out), &solution_vals, &objective) {
        (Err(viol), _, _) => (format!("rejected: {viol}"), Some(viol.to_string())),
        (Ok(()), Some(primals), Some(claimed_obj)) => {
            match checker::MilpChecker::check_raw_model(
                raw_model,
                primals,
                Some(claimed_obj),
                bound.as_ref(),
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
    };

    let (verdict, detail) = if let Some(err) = check_err {
        ("wrong".to_owned(), err)
    } else if status == "timeout" {
        ("timeout".to_owned(), "wall-clock timeout".to_owned())
    } else if let Some(pub_bound) = entry.published_bound() {
        match pub_bound.judge(parsed.sense(), status, objective.as_ref(), bound.as_ref()) {
            manifest::published::MiplibVerdict::Pass => ("pass".to_owned(), "-".to_owned()),
            manifest::published::MiplibVerdict::Open => ("open".to_owned(), "-".to_owned()),
            manifest::published::MiplibVerdict::Refused => ("refused".to_owned(), "-".to_owned()),
            manifest::published::MiplibVerdict::Wrong(reason) => ("wrong".to_owned(), reason),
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
        let denom = obj.abs().max(one);
        (diff / denom).to_f64().filter(|g| g.is_finite())
    } else {
        None
    };

    let stats = out.stats();
    let clock_work = out
        .levels()
        .first()
        .map_or(stats.work_units, |lvl| lvl.work_units)
        .max(stats.work_units)
        .max(recorder.last_event_work);
    let detail = if detail == "-" {
        let base_detail = runner::stop_detail(out, status, clock_work, budget);
        if let Some(nodes) = node_limit
            && matches!(status, "feasible" | "unknown")
            && (base_detail == "-" || base_detail == "node_limit")
        {
            format!("node_limit:{}", nodes.get())
        } else {
            base_detail
        }
    } else {
        detail
    };
    let closure = closure_for_status(status);
    let tree = recorder.tree.finish(stats.tree_progress_ppm, clock_work);
    let tree_estimate_error = if closure == integral::Closure::Proven {
        tree.error
    } else {
        None
    };
    let integrals = recorder.gap.finish(&integral::Terminal {
        objective: objective.as_ref(),
        bound: bound.as_ref(),
        closure,
        work_used: clock_work,
    });
    let phases = crate::BenchPhases::from_stats(stats);
    let (root_heur_pct, root_lp_pct) = phases.root_shares_pct(clock_work);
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
            verdict,
            objective: fmt_rat(objective.as_ref()),
            bound: fmt_rat(bound.as_ref()),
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
        anytime: crate::BenchAnytime {
            levels_done,
            has_incumbent: solution_vals.is_some(),
            root_heur_pct,
            root_lp_pct,
            rel_gap,
            incumbent_trail: crate::BenchIncumbentTrail::from_stats(stats),
            gap_integral: Some(integrals.gap),
            primal_integral: integrals.primal,
            tree_progress_final: tree.progress_final,
            tree_estimate_error,
        },
        phases: Some(phases),
    }
}

fn outcome_status_str(out: &outcome::Outcome, timed_out: bool) -> &'static str {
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

fn fmt_rat(v: Option<&BigRational>) -> String {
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
    use num_bigint::BigInt;
    use num_rational::BigRational;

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
            crate::runner::stop_detail(&out, "optimal", 50_000, 100_000),
            "-"
        );
        assert_eq!(
            crate::runner::stop_detail(&out, "optimal", 120_000, 100_000),
            "budget:100000"
        );
        assert_eq!(
            crate::runner::stop_detail(&out, "timeout", 50_000, 100_000),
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
        let kopts = milp::options::Options::new().with_budget(milp::options::Budget::Work(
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
                crate::runner::stop_detail(&kout, "feasible", cw, 50),
                "work_limit:50"
            );
        }
    }

    #[test]
    fn reference_bound_preserves_best_vs_optimal_and_sense() {
        let hundred = BigRational::from_integer(BigInt::from(100));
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
