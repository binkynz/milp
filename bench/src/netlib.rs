//! Netlib+Kennington (109) exact LP benchmark runner using `milp::lp` and independent exact
//! primal/objective checking against the unscaled [`raw::RawModel`] and [`fmt_mps::Mps`].

use std::path::Path;
use std::time::{Duration, Instant};

use num_traits::{ToPrimitive as _, Zero as _};

use milp::{exec, lp};
use milp_core::{check as core_check, raw, scale};
use milp_exact::{decimal, number};
use milp_format::mps as fmt_mps;

use crate::{checker, manifest, runner};

const NETLIB_PIVOT_BUDGET: u32 = 1_000_000;

/// Solves a scaled [`scale::ScaledSpec`] via [`lp::LpModel`] / [`lp::LpSolver`] and unscales
/// the primal vector and optimal objective into original [`raw::RawModel`] coordinates.
#[cfg(test)]
pub(crate) fn solve_scaled_spec(
    spec: &scale::ScaledSpec,
) -> Result<(num_rational::BigRational, Vec<number::Rational>), String> {
    let mut solver = build_lp_from_spec(spec)?;
    let sol = solver
        .solve_with(&lp::LpOptions::new().with_pivot_limit(NETLIB_PIVOT_BUDGET))
        .map_err(|e| format!("LP solve failed: {e}"))?;
    if sol.status() != lp::Status::Optimal {
        return Err(format!("expected Optimal, got {:?}", sol.status()));
    }
    let scaled_primals: Vec<number::Rational> = sol
        .primals()
        .iter()
        .map(|r| number::Rational::from_big(r.to_big()))
        .collect();
    let orig_primals = spec
        .rescale
        .unscale_primal(&scaled_primals)
        .map_err(|e| format!("unscale primal failed: {e}"))?;
    let scaled_obj = sol
        .objective()
        .ok_or_else(|| "missing objective on Optimal LP outcome".to_owned())?;
    let orig_obj = spec
        .rescale
        .unscale_objective(0, &number::Rational::from_big(scaled_obj.to_big()))
        .map_err(|e| format!("unscale objective failed: {e}"))?;

    Ok((orig_obj.to_big_rational(), orig_primals))
}

/// Solves and independently checks one Netlib or Kennington LP instance.
pub fn run_instance(
    entry: &manifest::NetlibEntry,
    data_dir: &Path,
    (scale_mode, method_mode): (crate::ScaleMode, crate::MethodMode),
    timeout: Option<Duration>,
    permutation: Option<u32>,
) -> crate::BenchRow {
    let started = Instant::now();
    let published_str = entry
        .published_value
        .clone()
        .unwrap_or_else(|| "-".to_owned());

    let (parsed, raw_model) = match load_netlib_instance(entry, data_dir, permutation) {
        Ok(pair) => pair,
        Err((shape, detail)) => {
            return make_row(
                entry,
                shape,
                ("refused", "refused"),
                &published_str,
                started,
                detail,
            );
        }
    };
    let orig_rows = parsed.rows().len();
    let orig_cols = parsed.columns().len();
    let (nnz, max_col_nnz) = crate::raw_matrix_sparsity(&raw_model);
    let with_sparsity = |mut r: crate::BenchRow| {
        r.id.nnz = Some(nnz);
        r.id.max_col_nnz = Some(max_col_nnz);
        r
    };

    let spec = match scale_netlib_model(
        entry,
        (orig_rows, orig_cols),
        &raw_model,
        &published_str,
        started,
    ) {
        Ok(s) => s,
        Err(row) => return with_sparsity(*row),
    };
    let mut solver = match build_lp_from_spec(&spec) {
        Ok(s) => s,
        Err(err) => {
            return with_sparsity(make_row(
                entry,
                (orig_rows, orig_cols),
                ("error", "error"),
                &published_str,
                started,
                err,
            ));
        }
    };

    let (sol, timed_out) = match solve_netlib_lp(&mut solver, scale_mode, method_mode, timeout) {
        Ok(res) => res,
        Err(err) => {
            return with_sparsity(make_row(
                entry,
                (orig_rows, orig_cols),
                ("error", "error"),
                &published_str,
                started,
                err,
            ));
        }
    };

    with_sparsity(classify_netlib_solution(
        NetlibEvalContext {
            entry,
            shape: (orig_rows, orig_cols),
            parsed: &parsed,
            raw_model: &raw_model,
            spec: &spec,
            published_str: &published_str,
        },
        &sol,
        timed_out,
        started,
    ))
}

fn load_netlib_instance(
    entry: &manifest::NetlibEntry,
    data_dir: &Path,
    permutation: Option<u32>,
) -> Result<(fmt_mps::Mps, raw::RawModel), ((usize, usize), String)> {
    let text = entry
        .load_mps_text(data_dir)
        .map_err(|e| ((0, 0), e.to_string()))?;
    let raw_parsed = fmt_mps::Mps::parse(&text).map_err(|e| ((0, 0), e.to_string()))?;
    let parsed = match permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed =
                fmt_mps::PermuteSeed::new(perm_idx, fmt_mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let shape = (parsed.rows().len(), parsed.columns().len());
    let mut raw_model = fmt_mps::to_raw(&parsed).map_err(|e| (shape, e.to_string()))?;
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

    Ok((parsed, raw_model))
}

fn scale_netlib_model(
    entry: &manifest::NetlibEntry,
    shape: (usize, usize),
    raw_model: &raw::RawModel,
    published_str: &str,
    started: Instant,
) -> Result<scale::ScaledSpec, Box<crate::BenchRow>> {
    let scaler =
        scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()));
    scaler.scale(raw_model, None).map_err(|err| {
        Box::new(match err {
            scale::ScaleError::TriviallyInfeasible { .. } => infeasible_row(
                entry,
                shape,
                published_str,
                entry.koch_reference().as_ref(),
                "none",
                (0, 0),
                started,
            ),
            scale::ScaleError::Unrepresentable { .. } => make_row(
                entry,
                shape,
                ("unrepresentable", "unrepresentable"),
                published_str,
                started,
                err.to_string(),
            ),
            _ => make_row(
                entry,
                shape,
                ("refused", "refused"),
                published_str,
                started,
                err.to_string(),
            ),
        })
    })
}

fn solve_netlib_lp(
    solver: &mut lp::LpSolver,
    scale_mode: crate::ScaleMode,
    method_mode: crate::MethodMode,
    timeout: Option<Duration>,
) -> Result<(lp::LpSolution, bool), String> {
    let lp_scaling = match scale_mode {
        crate::ScaleMode::Equilibrated => lp::LpScaling::Equilibrated,
        crate::ScaleMode::None => lp::LpScaling::None,
    };
    let lp_method = match method_mode {
        crate::MethodMode::Dual => lp::LpMethod::Dual,
        crate::MethodMode::Primal => lp::LpMethod::Primal,
        crate::MethodMode::Sifting => lp::LpMethod::Sifting,
        crate::MethodMode::Auto => lp::LpMethod::Auto,
    };
    let cancel = exec::CancelToken::new();
    let lp_opts = lp::LpOptions::new()
        .with_pivot_limit(NETLIB_PIVOT_BUDGET)
        .with_presolve(lp::LpPresolve::Auto)
        .with_method(lp_method)
        .with_scaling(lp_scaling)
        .with_cancel(cancel.clone());
    let timed = runner::run_with_timeout(timeout, &cancel, || solver.solve_with(&lp_opts));
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;
    let sol = timed.value.map_err(|e| e.to_string())?;
    Ok((sol, timed_out))
}

struct NetlibEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    parsed: &'a fmt_mps::Mps,
    raw_model: &'a raw::RawModel,
    spec: &'a scale::ScaledSpec,
    published_str: &'a str,
}

fn classify_netlib_solution(
    ctx: NetlibEvalContext<'_>,
    sol: &lp::LpSolution,
    timed_out: bool,
    started: Instant,
) -> crate::BenchRow {
    let NetlibEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        parsed,
        raw_model,
        spec,
        published_str,
    } = ctx;
    let pivots = sol.pivots();
    let work = sol.work_units();
    let koch = entry.koch_reference();
    let koch_val = koch.as_ref().map(manifest::published::KochReference::value);
    let sense = parsed.sense();
    let obj_const = raw_model
        .objectives
        .first()
        .map_or_else(num_rational::BigRational::zero, |o| o.constant.rational());

    match sol.status() {
        lp::Status::Unsolved if timed_out => crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: entry.name.clone(),
                group: entry.group.clone(),
                rows: orig_rows,
                cols: orig_cols,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: "timeout".to_owned(),
                verdict: "timeout".to_owned(),
                objective: "-".to_owned(),
                bound: "-".to_owned(),
                published: published_str.to_owned(),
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
            phases: None,
        },
        lp::Status::Infeasible => evaluate_infeasible(
            entry,
            (orig_rows, orig_cols),
            spec,
            koch.as_ref(),
            published_str,
            sol,
            started,
        ),
        lp::Status::Optimal => evaluate_optimal(
            OptimalEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                sense,
                parsed,
                raw_model,
                spec,
                obj_const: &obj_const,
                koch: koch.as_ref(),
                koch_val: koch_val.as_ref(),
                published_str,
            },
            sol,
            pivots,
            started,
        ),
        lp::Status::Unbounded => evaluate_unbounded(
            &UnboundedEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                parsed,
                spec,
                koch: koch.as_ref(),
                published_str,
            },
            sol,
            pivots,
            started,
        ),
        other => evaluate_unsolved(
            &ctx,
            sense,
            &obj_const,
            (koch.as_ref(), koch_val.as_ref()),
            (sol, other),
            started,
        ),
    }
}

fn evaluate_infeasible(
    entry: &manifest::NetlibEntry,
    shape: (usize, usize),
    spec: &scale::ScaledSpec,
    koch: Option<&manifest::published::KochReference>,
    published_str: &str,
    sol: &lp::LpSolution,
    started: Instant,
) -> crate::BenchRow {
    let check_str = match sol.farkas() {
        Some(farkas) => match checker::MilpChecker::check_farkas_scaled(spec, farkas) {
            Ok(()) => "exact",
            Err(rej) => {
                return make_row(
                    entry,
                    shape,
                    ("infeasible", "wrong"),
                    published_str,
                    started,
                    format!("Farkas rejected: {rej}"),
                );
            }
        },
        None => "none",
    };
    infeasible_row(
        entry,
        shape,
        published_str,
        koch,
        check_str,
        (sol.work_units(), sol.pivots()),
        started,
    )
}

fn evaluate_unsolved(
    ctx: &NetlibEvalContext<'_>,
    sense: fmt_mps::Sense,
    obj_const: &num_rational::BigRational,
    (koch, koch_val): (
        Option<&manifest::published::KochReference>,
        Option<&num_rational::BigRational>,
    ),
    (sol, status): (&lp::LpSolution, lp::Status),
    started: Instant,
) -> crate::BenchRow {
    let NetlibEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        spec,
        published_str,
        ..
    } = *ctx;
    let bound = sol
        .safe_dual_bound()
        .and_then(|b| {
            spec.rescale
                .unscale_bound(0, &number::Rational::from_big(b.to_big()))
                .ok()
        })
        .map(|r| r.to_big_rational() - obj_const);
    let mut verdict = "unsolved".to_owned();
    let mut detail = sol
        .stop_reason()
        .map_or_else(|| format!("{status:?}"), |sr| format!("{sr:?}"));
    if let (Some(b), Some(k), Some(kr)) = (&bound, koch_val, koch)
        && bound_exceeds_optimum(sense, b, k)
        && !matches!(
            kr.compare(b),
            manifest::published::KochVerdict::Exact { .. }
        )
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
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "unsolved".to_owned(),
            verdict,
            objective: "-".to_owned(),
            bound: bound.as_ref().map_or_else(
                || "-".to_owned(),
                |b| manifest::published::format_significant_decimal(b, 16),
            ),
            published: published_str.to_owned(),
            check: "none".to_owned(),
            detail,
        },
        stats: crate::BenchStats {
            work: sol.work_units(),
            nodes: 0,
            pivots: sol.pivots(),
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime::default(),
        phases: None,
    }
}

fn build_lp_from_spec(spec: &scale::ScaledSpec) -> Result<lp::LpSolver, String> {
    lp::LpSolver::from_scaled_spec(spec).map_err(|e| format!("building LP solver model: {e}"))
}

struct OptimalEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    sense: fmt_mps::Sense,
    parsed: &'a fmt_mps::Mps,
    raw_model: &'a raw::RawModel,
    spec: &'a scale::ScaledSpec,
    obj_const: &'a num_rational::BigRational,
    koch: Option<&'a manifest::published::KochReference>,
    koch_val: Option<&'a num_rational::BigRational>,
    published_str: &'a str,
}

fn evaluate_optimal(
    ctx: OptimalEvalContext<'_>,
    sol: &lp::LpSolution,
    pivots: u64,
    started: Instant,
) -> crate::BenchRow {
    let work = sol.work_units();
    let (exact_obj, bound) = match verify_optimal_primal(&ctx, sol, pivots, started) {
        Ok(pair) => pair,
        Err(row) => return *row,
    };

    let OptimalEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        sense,
        obj_const,
        koch,
        koch_val,
        published_str,
        ..
    } = ctx;

    let exact_without_const = exact_obj.as_ref().map(|v| v - obj_const);
    let bound_without_const = bound.as_ref().map(|b| b - obj_const);
    let (verdict, check_str, detail) = judge_optimal_verdict(
        sense,
        exact_without_const.as_ref(),
        bound_without_const.as_ref(),
        koch,
        koch_val,
    );
    let is_exact = verdict == "exact";

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows: orig_rows,
            cols: orig_cols,
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "optimal".to_owned(),
            verdict,
            objective: exact_without_const.as_ref().map_or_else(
                || "-".to_owned(),
                |v| manifest::published::format_significant_decimal(v, 20),
            ),
            bound: bound_without_const.as_ref().map_or_else(
                || "-".to_owned(),
                |b| manifest::published::format_significant_decimal(b, 16),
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
            incumbent_trail: crate::BenchIncumbentTrail::default(),
            gap_integral: None,
            primal_integral: None,
            tree_progress_final: None,
            tree_estimate_error: None,
        },
        phases: None,
    }
}

fn verify_optimal_primal(
    ctx: &OptimalEvalContext<'_>,
    sol: &lp::LpSolution,
    pivots: u64,
    started: Instant,
) -> Result<
    (
        Option<num_rational::BigRational>,
        Option<num_rational::BigRational>,
    ),
    Box<crate::BenchRow>,
> {
    let work = sol.work_units();
    let scaled_primals: Vec<number::Rational> = sol
        .primals()
        .iter()
        .map(|r| number::Rational::from_big(r.to_big()))
        .collect();
    if scaled_primals.is_empty() && ctx.shape.1 > 0 {
        return Err(Box::new(make_row(
            ctx.entry,
            ctx.shape,
            ("optimal", "wrong"),
            ctx.published_str,
            started,
            "optimal LP outcome missing primals".to_owned(),
        )));
    }
    let unscaled_primals = ctx
        .spec
        .rescale
        .unscale_primal(&scaled_primals)
        .map_err(|err| {
            Box::new(make_row(
                ctx.entry,
                ctx.shape,
                ("optimal", "wrong"),
                ctx.published_str,
                started,
                format!("unscaling primals failed: {err}"),
            ))
        })?;
    let checked_objs = core_check::check_raw(
        ctx.raw_model,
        &unscaled_primals,
        core_check::CheckMode::Relaxed,
    )
    .map_err(|violation| {
        Box::new(wrong_row(
            ctx.entry,
            ctx.shape,
            ctx.published_str,
            format!("rejected: {violation}"),
            format!("raw check failed: {violation}"),
            (work, pivots),
            started,
        ))
    })?;
    let primals_big: Vec<num_rational::BigRational> = unscaled_primals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    checker::mps::MpsChecker::new(ctx.parsed)
        .check_feasible_with_integrality(&primals_big, checker::Integrality::Relaxed)
        .map_err(|rej| {
            Box::new(wrong_row(
                ctx.entry,
                ctx.shape,
                ctx.published_str,
                format!("rejected: {rej}"),
                format!("MPS check failed: {rej}"),
                (work, pivots),
                started,
            ))
        })?;

    let exact_obj = verify_optimal_objective(ctx, sol, &checked_objs, pivots, started)?;
    let bound = verify_optimal_bound(ctx, sol, exact_obj.as_ref(), pivots, started)?;
    Ok((exact_obj, bound))
}

fn verify_optimal_objective(
    ctx: &OptimalEvalContext<'_>,
    sol: &lp::LpSolution,
    checked_objs: &[number::Rational],
    pivots: u64,
    started: Instant,
) -> Result<Option<num_rational::BigRational>, Box<crate::BenchRow>> {
    let claimed_obj = sol.objective().and_then(|o| {
        ctx.spec
            .rescale
            .unscale_objective(0, &number::Rational::from_big(o.to_big()))
            .ok()
    });
    let exact_obj = checked_objs.first().map_or_else(
        || claimed_obj.as_ref().map(number::Rational::to_big_rational),
        |o| Some(o.to_big_rational()),
    );
    if let (Some(checked), Some(claimed)) = (&exact_obj, &claimed_obj) {
        let claimed_big = claimed.to_big_rational();
        if *checked != claimed_big {
            return Err(Box::new(wrong_row(
                ctx.entry,
                ctx.shape,
                ctx.published_str,
                "rejected: objective mismatch".to_owned(),
                format!("checked objective {checked} != claimed {claimed_big}"),
                (sol.work_units(), pivots),
                started,
            )));
        }
    }

    Ok(exact_obj)
}

fn verify_optimal_bound(
    ctx: &OptimalEvalContext<'_>,
    sol: &lp::LpSolution,
    exact_obj: Option<&num_rational::BigRational>,
    pivots: u64,
    started: Instant,
) -> Result<Option<num_rational::BigRational>, Box<crate::BenchRow>> {
    let bound = sol
        .safe_dual_bound()
        .and_then(|b| {
            ctx.spec
                .rescale
                .unscale_bound(0, &number::Rational::from_big(b.to_big()))
                .ok()
        })
        .map(|b| b.to_big_rational());
    if let (Some(obj), Some(bnd)) = (exact_obj, &bound)
        && bound_exceeds_optimum(ctx.sense, bnd, obj)
    {
        return Err(Box::new(crate::BenchRow {
            id: crate::BenchIdentity {
                suite: "netlib".to_owned(),
                instance: ctx.entry.name.clone(),
                group: ctx.entry.group.clone(),
                rows: ctx.shape.0,
                cols: ctx.shape.1,
                nnz: None,
                max_col_nnz: None,
            },
            outcome: crate::BenchOutcome {
                status: "optimal".to_owned(),
                verdict: "wrong".to_owned(),
                objective: manifest::published::format_significant_decimal(obj, 20),
                bound: manifest::published::format_significant_decimal(bnd, 16),
                published: ctx.published_str.to_owned(),
                check: "rejected: safe bound exceeds optimum".to_owned(),
                detail: format!(
                    "safe bound {} lies past optimum {}",
                    bnd.to_f64().unwrap_or(f64::NAN),
                    obj.to_f64().unwrap_or(f64::NAN)
                ),
            },
            stats: crate::BenchStats {
                work: sol.work_units(),
                nodes: 0,
                pivots,
                wall_ms: started.elapsed().as_millis(),
            },
            anytime: crate::BenchAnytime::default(),
            phases: None,
        }));
    }

    Ok(bound)
}

fn judge_optimal_verdict(
    sense: fmt_mps::Sense,
    exact_without_const: Option<&num_rational::BigRational>,
    bound_without_const: Option<&num_rational::BigRational>,
    koch: Option<&manifest::published::KochReference>,
    koch_val: Option<&num_rational::BigRational>,
) -> (String, String, String) {
    let (mut verdict, mut check_str, mut detail) = match (exact_without_const, koch) {
        (Some(exact), Some(k)) => match k.compare(exact) {
            manifest::published::KochVerdict::Exact { digits } => (
                "exact".to_owned(),
                "exact".to_owned(),
                format!("digits={digits}"),
            ),
            manifest::published::KochVerdict::Wrong { reason, .. } => {
                ("wrong".to_owned(), "rejected".to_owned(), reason)
            }
        },
        (Some(_), None) => ("exact".to_owned(), "exact".to_owned(), "-".to_owned()),
        (None, _) => (
            "unproven".to_owned(),
            "none".to_owned(),
            "missing exact objective".to_owned(),
        ),
    };
    if let (Some(b), Some(k), Some(kr)) = (bound_without_const, koch_val, koch)
        && bound_exceeds_optimum(sense, b, k)
        && !matches!(
            kr.compare(b),
            manifest::published::KochVerdict::Exact { .. }
        )
        && verdict != "wrong"
    {
        verdict = "wrong".to_owned();
        check_str = "rejected".to_owned();
        detail = "safe bound lies above published optimum".to_owned();
    }
    (verdict, check_str, detail)
}

struct UnboundedEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    parsed: &'a fmt_mps::Mps,
    spec: &'a scale::ScaledSpec,
    koch: Option<&'a manifest::published::KochReference>,
    published_str: &'a str,
}

fn evaluate_unbounded(
    ctx: &UnboundedEvalContext<'_>,
    sol: &lp::LpSolution,
    pivots: u64,
    started: Instant,
) -> crate::BenchRow {
    let UnboundedEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        parsed,
        spec,
        koch,
        published_str,
    } = *ctx;
    let mut check_str = "none".to_owned();
    if let Some(ray) = sol.ray() {
        let mut dense = vec![number::Rational::default(); spec.columns.len()];
        for &(var, step) in ray.entries() {
            if let Some(slot) = dense.get_mut(var.index()) {
                *slot = number::Rational::from_big(num_rational::BigRational::from_integer(
                    num_bigint::BigInt::from(step),
                ));
            }
        }
        if let Ok(unscaled_ray) = spec.rescale.unscale_ray(&dense) {
            let entries: Vec<(usize, num_rational::BigRational)> = unscaled_ray
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .map(|(i, v)| (i, v.to_big_rational()))
                .collect();
            if checker::mps::MpsChecker::new(parsed)
                .check_ray(&entries, checker::Integrality::Relaxed)
                .is_ok()
            {
                check_str = "exact".to_owned();
            }
        }
    }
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
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "unbounded".to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str.to_owned(),
            check: check_str,
            detail: detail.to_owned(),
        },
        stats: crate::BenchStats {
            work: sol.work_units(),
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
            incumbent_trail: crate::BenchIncumbentTrail::default(),
            gap_integral: None,
            primal_integral: None,
            tree_progress_final: None,
            tree_estimate_error: None,
        },
        phases: None,
    }
}

fn bound_exceeds_optimum(
    sense: fmt_mps::Sense,
    bound: &num_rational::BigRational,
    optimum: &num_rational::BigRational,
) -> bool {
    match sense {
        fmt_mps::Sense::Minimise => bound > optimum,
        fmt_mps::Sense::Maximise => bound < optimum,
    }
}

fn infeasible_row(
    entry: &manifest::NetlibEntry,
    (orig_rows, orig_cols): (usize, usize),
    published_str: &str,
    koch: Option<&manifest::published::KochReference>,
    check_str: &str,
    (work, pivots): (u64, u64),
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
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "infeasible".to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str.to_owned(),
            check: check_str.to_owned(),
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
            incumbent_trail: crate::BenchIncumbentTrail::default(),
            gap_integral: None,
            primal_integral: None,
            tree_progress_final: None,
            tree_estimate_error: None,
        },
        phases: None,
    }
}

fn wrong_row(
    entry: &manifest::NetlibEntry,
    (rows, cols): (usize, usize),
    published: &str,
    check_str: String,
    detail: String,
    (work, pivots): (u64, u64),
    started: Instant,
) -> crate::BenchRow {
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows,
            cols,
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "optimal".to_owned(),
            verdict: "wrong".to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published.to_owned(),
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work,
            nodes: 0,
            pivots,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime::default(),
        phases: None,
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
