//! Netlib+Kennington (109) exact LP benchmark runner using `milp::lp` and independent exact
//! primal/objective checking against the unscaled [`raw::RawModel`] and [`fmt_mps::Mps`].

use std::path::Path;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive as _, Zero as _};

use milp::{exec, lp, model};
use milp_core::{check as core_check, domain, raw, scale};
use milp_exact::{decimal, number};
use milp_format::mps as fmt_mps;

use crate::{checker, manifest, runner};

const NETLIB_PIVOT_BUDGET: u32 = 1_000_000;

/// Solves a scaled [`scale::ScaledSpec`] via [`lp::LpModel`] / [`lp::LpSolver`] and unscales
/// the primal vector and optimal objective into original [`raw::RawModel`] coordinates.
#[cfg(test)]
pub(crate) fn solve_scaled_spec(
    spec: &scale::ScaledSpec,
) -> Result<(BigRational, Vec<number::Rational>), String> {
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
    match scale_mode {
        crate::ScaleMode::Equilibrated => {}
        crate::ScaleMode::None => {
            return make_row(
                entry,
                (0, 0),
                ("error", "error"),
                &published_str,
                started,
                "scaling mode 'none' is unsupported until milp::lp exposes LP scaling configuration"
                    .to_owned(),
            );
        }
    }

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
    let raw_parsed = match fmt_mps::Mps::parse(&text) {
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
            let seed =
                fmt_mps::PermuteSeed::new(perm_idx, fmt_mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
    };
    let orig_rows = parsed.rows().len();
    let orig_cols = parsed.columns().len();

    let mut raw_model = match fmt_mps::to_raw(&parsed) {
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
                "none",
                (0, 0),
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

    let mut solver = match build_lp_from_spec(&spec) {
        Ok(s) => s,
        Err(err) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
                ("error", "error"),
                &published_str,
                started,
                err,
            );
        }
    };

    let cancel = exec::CancelToken::new();
    let lp_method = match method_mode {
        crate::MethodMode::Dual => lp::LpMethod::Dual,
        crate::MethodMode::Primal => lp::LpMethod::Primal,
        crate::MethodMode::Sifting => lp::LpMethod::Sifting,
        crate::MethodMode::Auto => lp::LpMethod::Auto,
    };
    let lp_opts = lp::LpOptions::new()
        .with_pivot_limit(NETLIB_PIVOT_BUDGET)
        .with_presolve(lp::LpPresolve::Auto)
        .with_method(lp_method)
        .with_cancel(cancel.clone());

    let timed = runner::run_with_timeout(timeout, &cancel, || solver.solve_with(&lp_opts));
    let solve_res = timed.value;
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;

    let sol = match solve_res {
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

    let pivots = sol.pivots();
    let work = sol.work_units();
    let koch = entry.koch_reference();
    let koch_val = koch.as_ref().map(manifest::published::KochReference::value);
    let sense = parsed.sense();
    let obj_const = raw_model
        .objectives
        .first()
        .map_or_else(BigRational::zero, |o| o.constant.rational());

    match sol.status() {
        lp::Status::Unsolved if timed_out => crate::BenchRow {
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
            phases: None,
        },
        lp::Status::Infeasible => {
            let check_str = match sol.farkas() {
                Some(farkas) => match checker::MilpChecker::check_farkas_scaled(&spec, farkas) {
                    Ok(()) => "exact",
                    Err(rej) => {
                        return make_row(
                            entry,
                            (orig_rows, orig_cols),
                            ("infeasible", "wrong"),
                            &published_str,
                            started,
                            format!("Farkas rejected: {rej}"),
                        );
                    }
                },
                None => "none",
            };
            infeasible_row(
                entry,
                (orig_rows, orig_cols),
                &published_str,
                koch.as_ref(),
                check_str,
                (work, pivots),
                started,
            )
        }
        lp::Status::Optimal => evaluate_optimal(
            OptimalEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                sense,
                parsed: &parsed,
                raw_model: &raw_model,
                spec: &spec,
                obj_const: &obj_const,
                koch: koch.as_ref(),
                koch_val: koch_val.as_ref(),
                published_str: &published_str,
            },
            &sol,
            pivots,
            started,
        ),
        lp::Status::Unbounded => evaluate_unbounded(
            &UnboundedEvalContext {
                entry,
                shape: (orig_rows, orig_cols),
                parsed: &parsed,
                spec: &spec,
                koch: koch.as_ref(),
                published_str: &published_str,
            },
            &sol,
            pivots,
            started,
        ),
        other => {
            let bound = sol
                .safe_dual_bound()
                .and_then(|b| {
                    spec.rescale
                        .unscale_bound(0, &number::Rational::from_big(b.to_big()))
                        .ok()
                })
                .map(|r| r.to_big_rational() - &obj_const);
            let mut verdict = "unsolved".to_owned();
            let mut detail = sol
                .stop_reason()
                .map_or_else(|| format!("{other:?}"), |sr| format!("{sr:?}"));
            if let (Some(b), Some(k), Some(kr)) = (&bound, &koch_val, &koch)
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
                },
                outcome: crate::BenchOutcome {
                    status: "unsolved".to_owned(),
                    verdict,
                    objective: "-".to_owned(),
                    bound: bound.as_ref().map_or_else(
                        || "-".to_owned(),
                        |b| manifest::published::format_significant_decimal(b, 16),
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
                phases: None,
            }
        }
    }
}

fn build_lp_from_spec(spec: &scale::ScaledSpec) -> Result<lp::LpSolver, String> {
    let mut lm = lp::LpModel::new();
    let mut cols = Vec::with_capacity(spec.columns.len());
    for col in &spec.columns {
        let bounds = model::Bounds::new(col.lower_side.finite(), col.upper_side.finite())
            .map_err(|e| format!("invalid column bounds on {}: {e}", col.name))?;
        let var = lm
            .real_var(bounds)
            .map_err(|e| format!("adding LP variable {}: {e}", col.name))?;
        cols.push(var);
    }

    for row in &spec.rows {
        let terms = row
            .terms
            .iter()
            .filter_map(|&(idx, coeff)| cols.get(idx).map(|&v| (v, coeff.get())));
        match row.range {
            domain::Range::Equal(v) => {
                let _ = lm
                    .add_eq(terms, v)
                    .map_err(|e| format!("adding equality row {}: {e}", row.name))?;
            }
            domain::Range::AtLeast(v) => {
                let _ = lm
                    .add_ge(terms, v)
                    .map_err(|e| format!("adding ge row {}: {e}", row.name))?;
            }
            domain::Range::AtMost(v) => {
                let _ = lm
                    .add_le(terms, v)
                    .map_err(|e| format!("adding le row {}: {e}", row.name))?;
            }
            domain::Range::Between(b) => {
                let _ = lm
                    .add_range(terms, b.lower(), b.upper())
                    .map_err(|e| format!("adding range row {}: {e}", row.name))?;
            }
        }
    }

    if let Some(obj) = spec.objectives.first() {
        let obj_terms = obj
            .terms
            .iter()
            .filter_map(|&(idx, coeff)| cols.get(idx).map(|&v| (v, coeff.get())));
        lm.set_objective(model::Sense::Minimize, obj_terms)
            .map_err(|e| format!("setting LP objective: {e}"))?;
    }

    lm.build()
        .map_err(|e| format!("building LP solver model: {e}"))
}

struct OptimalEvalContext<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    sense: fmt_mps::Sense,
    parsed: &'a fmt_mps::Mps,
    raw_model: &'a raw::RawModel,
    spec: &'a scale::ScaledSpec,
    obj_const: &'a BigRational,
    koch: Option<&'a manifest::published::KochReference>,
    koch_val: Option<&'a BigRational>,
    published_str: &'a str,
}

fn evaluate_optimal(
    ctx: OptimalEvalContext<'_>,
    sol: &lp::LpSolution,
    pivots: u64,
    started: Instant,
) -> crate::BenchRow {
    let OptimalEvalContext {
        entry,
        shape: (orig_rows, orig_cols),
        sense,
        parsed,
        raw_model,
        spec,
        obj_const,
        koch,
        koch_val,
        published_str,
    } = ctx;

    let work = sol.work_units();
    let scaled_primals: Vec<number::Rational> = sol
        .primals()
        .iter()
        .map(|r| number::Rational::from_big(r.to_big()))
        .collect();
    if scaled_primals.is_empty() && orig_cols > 0 {
        return make_row(
            entry,
            (orig_rows, orig_cols),
            ("optimal", "wrong"),
            published_str,
            started,
            "optimal LP outcome missing primals".to_owned(),
        );
    }
    let unscaled_primals = match spec.rescale.unscale_primal(&scaled_primals) {
        Ok(p) => p,
        Err(err) => {
            return make_row(
                entry,
                (orig_rows, orig_cols),
                ("optimal", "wrong"),
                published_str,
                started,
                format!("unscaling primals failed: {err}"),
            );
        }
    };

    let checked_objs =
        match core_check::check_raw(raw_model, &unscaled_primals, core_check::CheckMode::Relaxed) {
            Ok(objs) => objs,
            Err(violation) => {
                return wrong_row(
                    entry,
                    (orig_rows, orig_cols),
                    published_str,
                    format!("rejected: {violation}"),
                    format!("raw check failed: {violation}"),
                    (work, pivots),
                    started,
                );
            }
        };

    let primals_big: Vec<BigRational> = unscaled_primals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let mps_checker = checker::mps::MpsChecker::new(parsed);
    if let Err(rej) =
        mps_checker.check_feasible_with_integrality(&primals_big, checker::Integrality::Relaxed)
    {
        return wrong_row(
            entry,
            (orig_rows, orig_cols),
            published_str,
            format!("rejected: {rej}"),
            format!("MPS check failed: {rej}"),
            (work, pivots),
            started,
        );
    }

    let claimed_obj = sol.objective().and_then(|o| {
        spec.rescale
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
            return wrong_row(
                entry,
                (orig_rows, orig_cols),
                published_str,
                "rejected: objective mismatch".to_owned(),
                format!("checked objective {checked} != claimed {claimed_big}"),
                (work, pivots),
                started,
            );
        }
    }

    let bound = sol
        .safe_dual_bound()
        .and_then(|b| {
            spec.rescale
                .unscale_bound(0, &number::Rational::from_big(b.to_big()))
                .ok()
        })
        .map(|b| b.to_big_rational());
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
                objective: manifest::published::format_significant_decimal(obj, 20),
                bound: manifest::published::format_significant_decimal(bnd, 16),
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
            phases: None,
        };
    }

    let exact_without_const = exact_obj.as_ref().map(|v| v - obj_const);
    let bound_without_const = bound.as_ref().map(|b| b - obj_const);

    let (mut verdict, mut check_str, mut detail) = match (&exact_without_const, koch) {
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

    if let (Some(b), Some(k), Some(kr)) = (&bound_without_const, koch_val, koch)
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
                *slot = number::Rational::from_big(BigRational::from_integer(BigInt::from(step)));
            }
        }
        if let Ok(unscaled_ray) = spec.rescale.unscale_ray(&dense) {
            let entries: Vec<(usize, BigRational)> = unscaled_ray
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
    bound: &BigRational,
    optimum: &BigRational,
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
