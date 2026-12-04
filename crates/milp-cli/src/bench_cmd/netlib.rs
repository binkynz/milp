//! Netlib+Kennington (109) exact benchmark runner using `--scale equilibrated` free-side
//! steered LP solving and independent exact basis verification.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use num_rational::BigRational;

use milp_format::{instance, mps};
use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, column, outcome, row, solve, term};
use milp_testkit::{checker, manifest};

use crate::ScaleMode;
use crate::bench_cmd::BenchRow;

const NETLIB_PIVOT_BUDGET: u32 = 1_000_000;
const TIMEOUT_CHUNK_PIVOTS: u32 = 25_000;

/// Solves and independently checks one Netlib or Kennington LP instance.
pub fn run_instance(
    entry: &manifest::NetlibEntry,
    data_dir: &Path,
    scale: ScaleMode,
    timeout: Option<Duration>,
) -> BenchRow {
    let started = Instant::now();
    let published_str = entry
        .published_value
        .clone()
        .unwrap_or_else(|| "-".to_owned());

    let text = match entry.load_mps_text(data_dir) {
        Ok(t) => t,
        Err(err) => {
            return make_error_row(
                entry,
                (0, 0),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };
    let parsed = match mps::Mps::parse(&text) {
        Ok(m) => m,
        Err(err) => {
            return make_error_row(
                entry,
                (0, 0),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };
    let orig_rows = parsed.rows().len();
    let orig_cols = parsed.columns().len();

    let lowered = match manifest::PublishedMps::read(&parsed) {
        Ok(l) => l,
        Err(err @ milp_testkit::manifest::published::PublishedError::Unrepresentable { .. }) => {
            return make_error_row(
                entry,
                (orig_rows, orig_cols),
                ("unrepresentable", "unrepresentable"),
                &published_str,
                started,
                err.to_string(),
            );
        }
        Err(err) => {
            return make_error_row(
                entry,
                (orig_rows, orig_cols),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };

    let (model, cols, rows) = match build_steered_model(&lowered.instance, &lowered.free) {
        Ok(built) => built,
        Err(BuildFail::Unrepresentable(msg)) => {
            return make_error_row(
                entry,
                (orig_rows, orig_cols),
                ("unrepresentable", "unrepresentable"),
                &published_str,
                started,
                msg,
            );
        }
        Err(BuildFail::Refused(msg)) => {
            return make_error_row(
                entry,
                (orig_rows, orig_cols),
                ("refused", "refused"),
                &published_str,
                started,
                msg,
            );
        }
    };

    let model = Arc::new(model);
    let checker = match checker::LpChecker::steered(&lowered.instance, 0, &lowered.free) {
        Ok(chk) => chk,
        Err(err) => {
            return make_error_row(
                entry,
                (orig_rows, orig_cols),
                ("error", "error"),
                &published_str,
                started,
                format!("checker setup: {err}"),
            );
        }
    };

    let engine_rows: Vec<(bool, bool)> = rows
        .iter()
        .map(|&r| {
            let s = model.steering(bound::Target::Row(r)).unwrap_or_default();
            (s.lower, s.upper)
        })
        .collect();
    if engine_rows != checker.row_steering() {
        return make_error_row(
            entry,
            (orig_rows, orig_cols),
            ("error", "error"),
            &published_str,
            started,
            "engine and checker steering rows differ".to_owned(),
        );
    }

    let scaling = match scale {
        ScaleMode::Equilibrated => settings::Scaling::Equilibrated,
        ScaleMode::None => settings::Scaling::BoxRow,
    };
    let eng_settings = settings::Settings {
        dual: settings::DualRules {
            scaling,
            ..settings::DualRules::default()
        },
        ..settings::Settings::default()
    };

    let mut eng = engine::Engine::new(Arc::clone(&model), eng_settings);
    let solve_res = solve_with_optional_timeout(&mut eng, &cols, &rows, timeout, started);
    let pivots = eng.counters().pivots;
    let koch = entry.koch_reference();
    let koch_val = koch.as_ref().map(manifest::KochReference::value);

    match solve_res {
        SolveStep::TimedOut => BenchRow {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows: orig_rows,
            cols: orig_cols,
            status: "timeout".to_owned(),
            verdict: "timeout".to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str,
            check: "none".to_owned(),
            work: 0,
            nodes: 0,
            pivots,
            wall_ms: started.elapsed().as_millis(),
            detail: "wall-clock timeout".to_owned(),
        },
        SolveStep::Error(msg) => make_error_row(
            entry,
            (orig_rows, orig_cols),
            ("error", "error"),
            &published_str,
            started,
            msg,
        ),
        SolveStep::Optimal(claim) => evaluate_optimal(
            OptimalEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                lowered: &lowered,
                checker: &checker,
                koch: koch.as_ref(),
                koch_val: koch_val.as_ref(),
                published_str: &published_str,
            },
            &claim,
            pivots,
            started,
        ),
        SolveStep::Infeasible => {
            let (verdict, detail) = if koch.is_some() {
                ("wrong", "infeasible claimed where published optimum exists")
            } else {
                ("unproven", "infeasible with no published reference")
            };
            BenchRow {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
                status: "infeasible".to_owned(),
                verdict: verdict.to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: published_str,
                check: "none".to_owned(),
                work: 0,
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
                detail: detail.to_owned(),
            }
        }
        SolveStep::Unsolved { cause, bound } => {
            let safe_bound = bound.map(|b| lowered.unscale_objective(&b));
            let mut verdict = "unsolved".to_owned();
            let mut detail = cause;
            if let (Some(b), Some(k)) = (&safe_bound, &koch_val)
                && lowered.scale_objective(b) > lowered.scale_objective(k)
            {
                verdict = "wrong".to_owned();
                detail = "safe bound lies above published optimum".to_owned();
            }
            BenchRow {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
                status: "unsolved".to_owned(),
                verdict,
                objective: "-".to_owned(),
                bound: safe_bound.as_ref().map_or_else(
                    || "-".to_owned(),
                    |b| manifest::format_significant_decimal(b, 16),
                ),
                published: published_str,
                check: "none".to_owned(),
                work: 0,
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
                detail,
            }
        }
    }
}

enum SolveStep {
    Optimal(milp_testkit::checker::Claim),
    Infeasible,
    Unsolved {
        cause: String,
        bound: Option<BigRational>,
    },
    TimedOut,
    Error(String),
}

fn solve_with_optional_timeout(
    eng: &mut engine::Engine,
    cols: &[column::Id],
    rows: &[row::Id],
    timeout: Option<Duration>,
    started: Instant,
) -> SolveStep {
    if timeout.is_none() {
        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(NETLIB_PIVOT_BUDGET),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        return match eng.solve(req) {
            Ok(outcome::Outcome::Optimal(view)) => {
                match checker::claim_from_view(cols, rows, &view) {
                    Ok(claim) => SolveStep::Optimal(claim),
                    Err(e) => SolveStep::Error(format!("extracting claim: {e}")),
                }
            }
            Ok(outcome::Outcome::Infeasible(_)) => SolveStep::Infeasible,
            Ok(outcome::Outcome::Cutoff(_)) => {
                SolveStep::Error("cutoff returned with no cutoff requested".to_owned())
            }
            Ok(outcome::Outcome::Unsolved(u)) => SolveStep::Unsolved {
                cause: format!("{:?}", u.cause),
                bound: u.bound.map(|s| checker::engine_rational(&s.value())),
            },
            Err(e) => SolveStep::Error(format!("solve error: {e}")),
        };
    }

    let mut remaining = NETLIB_PIVOT_BUDGET;
    while remaining > 0 {
        if let Some(limit) = timeout
            && started.elapsed() >= limit
        {
            return SolveStep::TimedOut;
        }
        let chunk = remaining.min(TIMEOUT_CHUNK_PIVOTS);
        remaining -= chunk;
        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(chunk),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        match eng.solve(req) {
            Ok(outcome::Outcome::Optimal(view)) => {
                return match checker::claim_from_view(cols, rows, &view) {
                    Ok(claim) => SolveStep::Optimal(claim),
                    Err(e) => SolveStep::Error(format!("extracting claim: {e}")),
                };
            }
            Ok(outcome::Outcome::Infeasible(_)) => return SolveStep::Infeasible,
            Ok(outcome::Outcome::Cutoff(_)) => {
                return SolveStep::Error("cutoff returned with no cutoff requested".to_owned());
            }
            Ok(outcome::Outcome::Unsolved(u)) => {
                if u.cause != outcome::Cause::Budget || remaining == 0 {
                    return SolveStep::Unsolved {
                        cause: format!("{:?}", u.cause),
                        bound: u.bound.map(|s| checker::engine_rational(&s.value())),
                    };
                }
            }
            Err(e) => return SolveStep::Error(format!("solve error: {e}")),
        }
    }

    SolveStep::Unsolved {
        cause: "Budget".to_owned(),
        bound: None,
    }
}

struct OptimalEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    lowered: &'a manifest::PublishedMps,
    checker: &'a checker::LpChecker<'a>,
    koch: Option<&'a manifest::KochReference>,
    koch_val: Option<&'a BigRational>,
    published_str: &'a str,
}

fn evaluate_optimal(
    ctx: OptimalEvalContext<'_>,
    claim: &milp_testkit::checker::Claim,
    pivots: u64,
    started: Instant,
) -> BenchRow {
    let OptimalEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        lowered,
        checker,
        koch,
        koch_val,
        published_str,
    } = ctx;
    let tol_err = checker.optimal(claim).err().map(|e| e.to_string());
    let optimum = checker.optimum(claim);
    let integral = match &optimum {
        Ok(Some(v)) => Some(v.clone()),
        _ => None,
    };

    let bound = match &claim.bound {
        None => None,
        Some(_) => match checker.safe(claim, integral.as_ref()) {
            Ok(b) => Some(lowered.unscale_objective(&b)),
            Err(failure) => {
                return BenchRow {
                    suite: "netlib".to_owned(),
                    instance: entry.name.clone(),
                    group: entry.group.clone(),
                    rows: orig_rows,
                    cols: orig_cols,
                    status: "optimal".to_owned(),
                    verdict: "wrong".to_owned(),
                    objective: "-".to_owned(),
                    bound: "-".to_owned(),
                    published: published_str.to_owned(),
                    check: format!("rejected: safe bound {failure}"),
                    work: 0,
                    nodes: 0,
                    pivots,
                    wall_ms: started.elapsed().as_millis(),
                    detail: format!("safe bound: {failure}"),
                };
            }
        },
    };

    let exact_obj = integral.as_ref().map(|v| lowered.unscale_objective(v));
    let (mut verdict, mut check, mut detail) = match (&exact_obj, &optimum, koch) {
        (Some(exact), _, Some(k)) => match k.compare(exact) {
            manifest::KochVerdict::Exact { digits } => (
                "exact".to_owned(),
                "exact".to_owned(),
                format!("digits={digits}"),
            ),
            manifest::KochVerdict::Wrong { reason, .. } => {
                ("wrong".to_owned(), "rejected".to_owned(), reason)
            }
        },
        (Some(_), _, None) => ("exact".to_owned(), "exact".to_owned(), "-".to_owned()),
        (None, Ok(None), _) => (
            "unproven".to_owned(),
            "none".to_owned(),
            "basis not exactly optimal for free LP".to_owned(),
        ),
        (None, Err(err), _) => (
            "unproven".to_owned(),
            "none".to_owned(),
            format!("checker: {err}"),
        ),
        (None, Ok(Some(_)), _) => ("unproven".to_owned(), "none".to_owned(), "-".to_owned()),
    };

    if let (Some(b), Some(k)) = (&bound, koch_val)
        && lowered.scale_objective(b) > lowered.scale_objective(k)
        && verdict != "wrong"
    {
        verdict = "wrong".to_owned();
        check = "rejected".to_owned();
        detail = "safe bound lies above published optimum".to_owned();
    }
    if let Some(t) = tol_err
        && detail == "-"
    {
        detail = format!("tol={t}");
    }

    BenchRow {
        suite: "netlib".to_owned(),
        instance: entry.name.clone(),
        group: entry.group.clone(),
        rows: orig_rows,
        cols: orig_cols,
        status: "optimal".to_owned(),
        verdict,
        objective: exact_obj.as_ref().map_or_else(
            || "-".to_owned(),
            |v| manifest::format_significant_decimal(v, 20),
        ),
        bound: bound.as_ref().map_or_else(
            || "-".to_owned(),
            |b| manifest::format_significant_decimal(b, 16),
        ),
        published: published_str.to_owned(),
        check,
        work: 0,
        nodes: 0,
        pivots,
        wall_ms: started.elapsed().as_millis(),
        detail,
    }
}

enum BuildFail {
    Unrepresentable(String),
    Refused(String),
}

fn build_steered_model(
    inst: &instance::Instance,
    free: &[(bool, bool)],
) -> Result<(milp_simplex::model::Model, Vec<column::Id>, Vec<row::Id>), BuildFail> {
    let mut b = builder::Builder::new();
    let mut cols = Vec::with_capacity(inst.columns.len());
    for (col, &(free_lo, free_hi)) in inst.columns.iter().zip(free) {
        let bounds = column::Bounds::new(col.lower, col.upper)
            .map_err(|e| BuildFail::Refused(e.to_string()))?;
        let id = if free_lo || free_hi {
            b.steered(
                bounds,
                column::Steering {
                    lower: free_lo,
                    upper: free_hi,
                },
            )
            .map_err(|e| BuildFail::Refused(e.to_string()))?
        } else {
            b.column(bounds)
                .map_err(|e| BuildFail::Refused(e.to_string()))?
        };
        cols.push(id);
    }

    let mut rows = Vec::with_capacity(inst.rows.len());
    for r in &inst.rows {
        let terms = term::Terms::from_values(
            r.terms
                .iter()
                .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value))),
        )
        .map_err(|e| BuildFail::Refused(e.to_string()))?;
        let range = match r.range {
            instance::Range::Equal(v) => row::Range::Equal(v),
            instance::Range::AtLeast(v) => row::Range::AtLeast(v),
            instance::Range::AtMost(v) => row::Range::AtMost(v),
            instance::Range::Between { lower, upper } => {
                row::Range::between(lower, upper).map_err(|e| BuildFail::Refused(e.to_string()))?
            }
        };
        let row_id = b.row(terms, range).map_err(|e| match e {
            builder::Error::RowNotRepresentable { .. } => BuildFail::Unrepresentable(e.to_string()),
            other => BuildFail::Refused(other.to_string()),
        })?;
        rows.push(row_id);
    }

    let obj_terms = term::Terms::from_values(
        inst.objectives
            .first()
            .into_iter()
            .flat_map(|o| &o.terms)
            .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value))),
    )
    .map_err(|e| BuildFail::Refused(e.to_string()))?;
    let (b, _) = b.objective(obj_terms).map_err(|e| match e.error() {
        builder::Error::ObjectiveNotRepresentable { .. } => {
            BuildFail::Unrepresentable(e.error().to_string())
        }
        other => BuildFail::Refused(other.to_string()),
    })?;

    Ok((b.build(), cols, rows))
}

fn make_error_row(
    entry: &manifest::NetlibEntry,
    (rows, cols): (usize, usize),
    (status, verdict): (&str, &str),
    published: &str,
    started: Instant,
    detail: String,
) -> BenchRow {
    BenchRow {
        suite: "netlib".to_owned(),
        instance: entry.name.clone(),
        group: entry.group.clone(),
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
