//! Netlib+Kennington (109) exact benchmark runner using `milp-lp` and independent exact
//! primal/objective checking against the unscaled [`raw::RawModel`].

use std::path::Path;
use std::time::{Duration, Instant};

use num_rational::BigRational;
use num_traits::{ToPrimitive as _, Zero as _};

use milp_core::{check, clock, raw, scale};
use milp_exact::decimal;
use milp_format::mps;
use milp_lp::solver as lp_solver;
use milp_testkit::manifest;

use crate::runner;

const NETLIB_PIVOT_BUDGET: u32 = 1_000_000;

/// Solves and independently checks one Netlib or Kennington LP instance.
pub fn run_instance(
    entry: &manifest::NetlibEntry,
    data_dir: &Path,
    scale_mode: crate::ScaleMode,
    timeout: Option<Duration>,
    permutation: Option<u32>,
) -> crate::BenchRow {
    let started = Instant::now();
    let published_str = entry
        .published_value
        .clone()
        .unwrap_or_else(|| "-".to_owned());

    let text = match entry.load_mps_text(data_dir) {
        Ok(t) => t,
        Err(err) => {
            return make_row(
                entry,
                (0, 0),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };
    let raw_parsed = match mps::Mps::parse(&text) {
        Ok(m) => m,
        Err(err) => {
            return make_row(
                entry,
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
    let orig_rows = parsed.rows().len();
    let orig_cols = parsed.columns().len();

    let mut raw_model = match mps::to_raw(&parsed) {
        Ok(m) => m,
        Err(err) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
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

    let scaler =
        scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()));
    let spec = match scaler.scale(&raw_model, None) {
        Ok(s) => s,
        Err(scale::ScaleError::TriviallyInfeasible { .. }) => {
            return infeasible_row(
                entry,
                (orig_rows, orig_cols),
                &published_str,
                entry.koch_reference().as_ref(),
                0,
                0,
                started,
            );
        }
        Err(err @ scale::ScaleError::Unrepresentable { .. }) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
                ("unrepresentable", "unrepresentable"),
                &published_str,
                started,
                err.to_string(),
            );
        }
        Err(err) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
                ("refused", "refused"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };

    let scaling = match scale_mode {
        crate::ScaleMode::Equilibrated => lp_solver::ScalingMode::Equilibrated,
        crate::ScaleMode::None => lp_solver::ScalingMode::BoxRow,
    };
    let lp_opts = lp_solver::LpOptions::new()
        .with_scaling(scaling)
        .with_polish(lp_solver::PolishMode::Auto)
        .with_presolve(lp_solver::PresolveMode::Auto)
        .with_pivot_limit(Some(lp_solver::PivotLimit::new(NETLIB_PIVOT_BUDGET)));

    let cancel = clock::CancelToken::new();
    let mut work_clock =
        clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let timed = runner::run_with_timeout(timeout, &cancel, || {
        lp_solver::LpSolver::solve_scaled(
            &spec,
            &lp_opts,
            &mut work_clock,
            Some(cancel.as_atomic()),
        )
    });
    let solve_res = timed.value;
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;
    let work = work_clock.spent_raw();

    let outcome = match solve_res {
        Ok(out) => out,
        Err(err) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
                ("error", "error"),
                &published_str,
                started,
                err.to_string(),
            );
        }
    };

    let pivots = outcome.pivots();
    let koch = entry.koch_reference();
    let koch_val = koch.as_ref().map(manifest::KochReference::value);
    let sense = parsed.sense();
    let obj_const = raw_model
        .objectives
        .first()
        .map_or_else(BigRational::zero, |o| o.constant.rational());

    match outcome.verdict() {
        lp_solver::LpVerdict::Cancelled if timed_out => crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
            },
            outcome: crate::BenchOutcome {
                status: "timeout".to_owned(),
                verdict: "timeout".to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: published_str,
                check: "none".to_owned(),
                detail: "wall-clock timeout".to_owned(),
            },
            stats: crate::BenchStats {
                work,
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
            },
            anytime: crate::BenchAnytime::default(),
        },
        lp_solver::LpVerdict::Infeasible => infeasible_row(
            entry,
            (orig_rows, orig_cols),
            &published_str,
            koch.as_ref(),
            work,
            pivots,
            started,
        ),
        lp_solver::LpVerdict::Optimal => evaluate_optimal(
            OptimalEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                sense,
                raw_model: &raw_model,
                obj_const: &obj_const,
                koch: koch.as_ref(),
                koch_val: koch_val.as_ref(),
                published_str: &published_str,
            },
            &outcome,
            work,
            pivots,
            started,
        ),
        lp_solver::LpVerdict::Unbounded | lp_solver::LpVerdict::InfeasibleOrUnbounded => {
            let status = if outcome.verdict() == lp_solver::LpVerdict::Unbounded {
                "unbounded"
            } else {
                "infeasible-or-unbounded"
            };
            let (verdict, detail) = if koch.is_some() {
                ("wrong", "claimed unbounded where published optimum exists")
            } else {
                ("unproven", "unbounded with no published reference")
            };
            crate::BenchRow {
                id: crate::BenchIdentity {
                    suite: "netlib".to_owned(),
                    instance: entry.name.clone(),
                    group: entry.group.clone(),
                    rows: orig_rows,
                    cols: orig_cols,
                },
                outcome: crate::BenchOutcome {
                    status: status.to_owned(),
                    verdict: verdict.to_owned(),
                    objective: "-".to_owned(),
                    bound: "-".to_owned(),
                    published: published_str,
                    check: "none".to_owned(),
                    detail: detail.to_owned(),
                },
                stats: crate::BenchStats {
                    work,
                    nodes: 0,
                    pivots,
                    wall_ms: started.elapsed().as_millis(),
                },
                anytime: crate::BenchAnytime {
                    levels_done: usize::from(status == "unbounded"),
                    has_incumbent: false,
                    root_heur_pct: None,
                    root_lp_pct: None,
                    rel_gap: None,
                },
            }
        }
        other => {
            let bound = outcome.bound().map(|b| b.to_big_rational() - &obj_const);
            let mut verdict = "unsolved".to_owned();
            let mut detail = format!("{other:?}");
            if let (Some(b), Some(k), Some(kr)) = (&bound, &koch_val, &koch)
                && bound_exceeds_optimum(sense, b, k)
                && !matches!(kr.compare(b), manifest::KochVerdict::Exact { .. })
            {
                verdict = "wrong".to_owned();
                detail = "safe bound lies above published optimum".to_owned();
            }
            crate::BenchRow {
                id: crate::BenchIdentity {
                    suite: "netlib".to_owned(),
                    instance: entry.name.clone(),
                    group: entry.group.clone(),
                    rows: orig_rows,
                    cols: orig_cols,
                },
                outcome: crate::BenchOutcome {
                    status: "unsolved".to_owned(),
                    verdict,
                    objective: "-".to_owned(),
                    bound: bound.as_ref().map_or_else(
                        || "-".to_owned(),
                        |b| manifest::format_significant_decimal(b, 16),
                    ),
                    published: published_str,
                    check: "none".to_owned(),
                    detail,
                },
                stats: crate::BenchStats {
                    work,
                    nodes: 0,
                    pivots,
                    wall_ms: started.elapsed().as_millis(),
                },
                anytime: crate::BenchAnytime::default(),
            }
        }
    }
}

struct OptimalEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    sense: mps::Sense,
    raw_model: &'a raw::RawModel,
    obj_const: &'a BigRational,
    koch: Option<&'a manifest::KochReference>,
    koch_val: Option<&'a BigRational>,
    published_str: &'a str,
}

fn evaluate_optimal(
    ctx: OptimalEvalContext<'_>,
    outcome: &lp_solver::LpOutcome,
    work: u64,
    pivots: u64,
    started: Instant,
) -> crate::BenchRow {
    let OptimalEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        sense,
        raw_model,
        obj_const,
        koch,
        koch_val,
        published_str,
    } = ctx;

    let Some(primals) = outcome.primals_slice() else {
        return make_row(
            entry,
            (orig_rows, orig_cols),
            ("optimal", "wrong"),
            published_str,
            started,
            "optimal LP outcome missing primals".to_owned(),
        );
    };

    let checked_objs = match check::check_raw(raw_model, primals, check::CheckMode::Relaxed) {
        Ok(objs) => objs,
        Err(violation) => {
            return crate::BenchRow {
                id: crate::BenchIdentity {
                    suite: "netlib".to_owned(),
                    instance: entry.name.clone(),
                    group: entry.group.clone(),
                    rows: orig_rows,
                    cols: orig_cols,
                },
                outcome: crate::BenchOutcome {
                    status: "optimal".to_owned(),
                    verdict: "wrong".to_owned(),
                    objective: "-".to_owned(),
                    bound: "-".to_owned(),
                    published: published_str.to_owned(),
                    check: format!("rejected: {violation}"),
                    detail: format!("raw check failed: {violation}"),
                },
                stats: crate::BenchStats {
                    work,
                    nodes: 0,
                    pivots,
                    wall_ms: started.elapsed().as_millis(),
                },
                anytime: crate::BenchAnytime::default(),
            };
        }
    };

    let exact_obj = checked_objs.first().map_or_else(
        || outcome.objective().map(|o| o.to_big_rational()),
        |o| Some(o.to_big_rational()),
    );
    if let (Some(checked), Some(claimed)) = (&exact_obj, outcome.objective())
        && *checked != claimed.to_big_rational()
    {
        return crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
            },
            outcome: crate::BenchOutcome {
                status: "optimal".to_owned(),
                verdict: "wrong".to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: published_str.to_owned(),
                check: "rejected: objective mismatch".to_owned(),
                detail: format!("checked objective {checked} != claimed {claimed}"),
            },
            stats: crate::BenchStats {
                work,
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
            },
            anytime: crate::BenchAnytime::default(),
        };
    }

    let bound = outcome.bound().map(|b| b.to_big_rational());
    if let (Some(obj), Some(bnd)) = (&exact_obj, &bound)
        && bound_exceeds_optimum(sense, bnd, obj)
    {
        return crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
            },
            outcome: crate::BenchOutcome {
                status: "optimal".to_owned(),
                verdict: "wrong".to_owned(),
                objective: manifest::format_significant_decimal(obj, 20),
                bound: manifest::format_significant_decimal(bnd, 16),
                published: published_str.to_owned(),
                check: "rejected: safe bound exceeds optimum".to_owned(),
                detail: format!(
                    "safe bound {} lies past optimum {}",
                    bnd.to_f64().unwrap_or(f64::NAN),
                    obj.to_f64().unwrap_or(f64::NAN)
                ),
            },
            stats: crate::BenchStats {
                work,
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
            },
            anytime: crate::BenchAnytime::default(),
        };
    }

    let exact_without_const = exact_obj.as_ref().map(|v| v - obj_const);
    let bound_without_const = bound.as_ref().map(|b| b - obj_const);

    let (mut verdict, mut check_str, mut detail) = match (&exact_without_const, koch) {
        (Some(exact), Some(k)) => match k.compare(exact) {
            manifest::KochVerdict::Exact { digits } => (
                "exact".to_owned(),
                "exact".to_owned(),
                format!("digits={digits}"),
            ),
            manifest::KochVerdict::Wrong { reason, .. } => {
                ("wrong".to_owned(), "rejected".to_owned(), reason)
            }
            _ => (
                "wrong".to_owned(),
                "rejected".to_owned(),
                "unknown Koch verdict".to_owned(),
            ),
        },
        (Some(_), None) => ("exact".to_owned(), "exact".to_owned(), "-".to_owned()),
        (None, _) => (
            "unproven".to_owned(),
            "none".to_owned(),
            "missing exact objective".to_owned(),
        ),
    };

    if let (Some(b), Some(k), Some(kr)) = (&bound_without_const, koch_val, koch)
        && bound_exceeds_optimum(sense, b, k)
        && !matches!(kr.compare(b), manifest::KochVerdict::Exact { .. })
        && verdict != "wrong"
    {
        verdict = "wrong".to_owned();
        check_str = "rejected".to_owned();
        detail = "safe bound lies above published optimum".to_owned();
    }

    let is_exact = verdict == "exact";
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows: orig_rows,
            cols: orig_cols,
        },
        outcome: crate::BenchOutcome {
            status: "optimal".to_owned(),
            verdict,
            objective: exact_without_const.as_ref().map_or_else(
                || "-".to_owned(),
                |v| manifest::format_significant_decimal(v, 20),
            ),
            bound: bound_without_const.as_ref().map_or_else(
                || "-".to_owned(),
                |b| manifest::format_significant_decimal(b, 16),
            ),
            published: published_str.to_owned(),
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work,
            nodes: 0,
            pivots,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done: usize::from(is_exact),
            has_incumbent: exact_without_const.is_some(),
            root_heur_pct: None,
            root_lp_pct: None,
            rel_gap: if is_exact { Some(0.0) } else { None },
        },
    }
}

fn bound_exceeds_optimum(sense: mps::Sense, bound: &BigRational, optimum: &BigRational) -> bool {
    match sense {
        mps::Sense::Minimise => bound > optimum,
        mps::Sense::Maximise => bound < optimum,
    }
}

fn infeasible_row(
    entry: &manifest::NetlibEntry,
    (orig_rows, orig_cols): (usize, usize),
    published_str: &str,
    koch: Option<&manifest::KochReference>,
    work: u64,
    pivots: u64,
    started: Instant,
) -> crate::BenchRow {
    let (verdict, detail) = if koch.is_some() {
        ("wrong", "infeasible claimed where published optimum exists")
    } else {
        ("unproven", "infeasible with no published reference")
    };

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows: orig_rows,
            cols: orig_cols,
        },
        outcome: crate::BenchOutcome {
            status: "infeasible".to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str.to_owned(),
            check: "none".to_owned(),
            detail: detail.to_owned(),
        },
        stats: crate::BenchStats {
            work,
            nodes: 0,
            pivots,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done: 1,
            has_incumbent: false,
            root_heur_pct: None,
            root_lp_pct: None,
            rel_gap: None,
        },
    }
}

fn make_row(
    entry: &manifest::NetlibEntry,
    (rows, cols): (usize, usize),
    (status, verdict): (&str, &str),
    published: &str,
    started: Instant,
    detail: String,
) -> crate::BenchRow {
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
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
