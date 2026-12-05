//! Netlib+Kennington (109) exact benchmark runner using `--scale equilibrated` free-side
//! steered LP solving and independent exact basis verification.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_format::{instance, mps};
use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{basis, bound, column, outcome, presolve, row, solve, term, tolerance};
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
    permutation: Option<u32>,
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
    let raw_parsed = match mps::Mps::parse(&text) {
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
    let parsed = match permutation {
        Some(perm_idx) if perm_idx > 0 => {
            let seed = mps::PermuteSeed::new(perm_idx, mps::PermuteSeed::hash_name(&entry.name));
            raw_parsed.permute(seed)
        }
        _ => raw_parsed,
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

    let koch = entry.koch_reference();
    let koch_val = koch.as_ref().map(manifest::KochReference::value);

    let mut presolved_pivots = 0_u64;
    match presolve::presolve(&model) {
        presolve::Outcome::Infeasible => {
            return infeasible_row(
                entry,
                (orig_rows, orig_cols),
                &published_str,
                koch.as_ref(),
                0,
                started,
            );
        }
        presolve::Outcome::Presolved(presolved)
            if presolved.model().rows() < model.rows()
                || presolved.model().columns() < model.columns() =>
        {
            match try_presolved_netlib(
                PresolvedNetlibCtx {
                    entry,
                    shape: (orig_rows, orig_cols),
                    lowered: &lowered,
                    koch: koch.as_ref(),
                    published_str: &published_str,
                    eng_settings,
                    timeout,
                    started,
                },
                &presolved,
            ) {
                PresolvedRun::Done(row) => return *row,
                PresolvedRun::Fallback(pivs) => presolved_pivots = pivs,
            }
        }
        _ => {}
    }

    let mut eng = engine::Engine::new(Arc::clone(&model), eng_settings);
    let solve_res =
        solve_with_optional_timeout(&mut eng, &cols, &rows, timeout, started, solve::Bound::Each);
    let mut pivots = presolved_pivots.saturating_add(eng.counters().pivots);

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
        SolveStep::Optimal(mut claim) => {
            let mut optimum = checker.optimum(&claim);
            if matches!(optimum, Ok(None))
                && let Some((polished, polish_pivs)) =
                    polish_basis(&model, &eng, eng_settings, &cols, &rows)
            {
                claim = polished;
                pivots = pivots.saturating_add(polish_pivs);
                optimum = checker.optimum(&claim);
            }
            evaluate_optimal(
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
                optimum,
                pivots,
                started,
            )
        }
        SolveStep::Infeasible => infeasible_row(
            entry,
            (orig_rows, orig_cols),
            &published_str,
            koch.as_ref(),
            pivots,
            started,
        ),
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
    bound: solve::Bound,
) -> SolveStep {
    if timeout.is_none() {
        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(NETLIB_PIVOT_BUDGET),
            },
            cutoff: None,
            bound,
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
            bound,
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
    optimum: Result<Option<BigRational>, checker::Failure>,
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
    let (b, _) = b.lp_objective(obj_terms).map_err(|e| match e.error() {
        builder::Error::ObjectiveNotRepresentable { .. } => {
            BuildFail::Unrepresentable(e.error().to_string())
        }
        other => BuildFail::Refused(other.to_string()),
    })?;

    Ok((b.build(), cols, rows))
}

#[derive(Clone, Copy)]
struct PresolvedNetlibCtx<'a> {
    entry: &'a manifest::NetlibEntry,
    shape: (usize, usize),
    lowered: &'a manifest::PublishedMps,
    koch: Option<&'a manifest::KochReference>,
    published_str: &'a str,
    eng_settings: settings::Settings,
    timeout: Option<Duration>,
    started: Instant,
}

enum PresolvedRun {
    Done(Box<BenchRow>),
    Fallback(u64),
}

fn try_presolved_netlib(
    ctx: PresolvedNetlibCtx<'_>,
    presolved: &presolve::Presolved,
) -> PresolvedRun {
    let PresolvedNetlibCtx {
        entry,
        shape: (orig_rows, orig_cols),
        lowered,
        koch,
        published_str,
        eng_settings,
        timeout,
        started,
    } = ctx;

    if presolved.model().columns() == 0 && presolved.model().rows() == 0 {
        let Some(orig_obj) = postsolve_and_verify(
            &lowered.instance,
            &lowered.free,
            presolved.stack(),
            &[],
            &BigInt::zero(),
            &BigInt::one(),
        ) else {
            return PresolvedRun::Fallback(0);
        };
        return PresolvedRun::Done(Box::new(finish_exact_row(&ctx, &orig_obj, 0)));
    }

    let mut red_inst = instance::Instance::new(lowered.instance.name.clone());
    let mut red_free = Vec::with_capacity(presolved.reduced_columns().len());
    let mut red_cols = Vec::with_capacity(presolved.reduced_columns().len());
    let mut obj_terms = Vec::new();
    for (slot, col) in presolved.reduced_columns().iter().enumerate() {
        if usize::try_from(col.id.get()).ok() != Some(slot) {
            return PresolvedRun::Fallback(0);
        }
        red_inst.column(
            format!("c{slot}"),
            col.bounds.lower(),
            col.bounds.upper(),
            instance::Kind::Continuous,
        );
        red_free.push((col.steering.lower, col.steering.upper));
        red_cols.push(col.id);
        if let Some(cost) = col.cost
            && let Ok(col_u32) = u32::try_from(slot)
        {
            obj_terms.push(instance::Term {
                column: col_u32,
                value: cost.get(),
            });
        }
    }
    red_inst.objective("obj".to_owned(), obj_terms);

    let mut red_rows = Vec::with_capacity(presolved.reduced_rows().len());
    for (slot, r) in presolved.reduced_rows().iter().enumerate() {
        let terms: Vec<instance::Term> = r
            .terms
            .iter()
            .map(|&(cid, coeff)| instance::Term {
                column: cid.get(),
                value: coeff.get(),
            })
            .collect();
        let range = match r.range {
            row::Range::Equal(v) => instance::Range::Equal(v),
            row::Range::AtLeast(v) => instance::Range::AtLeast(v),
            row::Range::AtMost(v) => instance::Range::AtMost(v),
            row::Range::Between(b) => instance::Range::Between {
                lower: b.lower(),
                upper: b.upper(),
            },
        };
        red_inst.row(format!("r{slot}"), terms, range);
        red_rows.push(r.id);
    }

    let Ok(red_checker) = checker::LpChecker::steered(&red_inst, 0, &red_free) else {
        return PresolvedRun::Fallback(0);
    };
    let red_model = Arc::new(presolved.model().clone());
    let mut red_settings = eng_settings;
    if red_model.rows() > 10_000 {
        red_settings.dual.refactor = settings::Trigger::Amortised;
    }
    let mut red_eng = engine::Engine::new(Arc::clone(&red_model), red_settings);
    let step = solve_with_optional_timeout(
        &mut red_eng,
        &red_cols,
        &red_rows,
        timeout,
        started,
        solve::Bound::Asked,
    );
    let mut pivots = red_eng.counters().pivots;

    match step {
        SolveStep::TimedOut => PresolvedRun::Done(Box::new(BenchRow {
            suite: "netlib".to_owned(),
            instance: entry.name.clone(),
            group: entry.group.clone(),
            rows: orig_rows,
            cols: orig_cols,
            status: "timeout".to_owned(),
            verdict: "timeout".to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published_str.to_owned(),
            check: "none".to_owned(),
            work: 0,
            nodes: 0,
            pivots,
            wall_ms: started.elapsed().as_millis(),
            detail: "wall-clock timeout".to_owned(),
        })),
        SolveStep::Infeasible => PresolvedRun::Done(Box::new(infeasible_row(
            entry,
            (orig_rows, orig_cols),
            published_str,
            koch,
            pivots,
            started,
        ))),
        SolveStep::Optimal(mut claim) => {
            let mut opt_res = red_checker.optimum_scaled_with_primals(&claim);
            if matches!(opt_res, Ok(None))
                && let Some((polished, polish_pivs)) =
                    polish_basis(&red_model, &red_eng, eng_settings, &red_cols, &red_rows)
            {
                claim = polished;
                pivots = pivots.saturating_add(polish_pivs);
                opt_res = red_checker.optimum_scaled_with_primals(&claim);
            }
            let Ok(Some((red_obj_num, red_primal_nums, common_den))) = opt_res else {
                return PresolvedRun::Fallback(pivots);
            };
            let Some(orig_obj) = postsolve_and_verify(
                &lowered.instance,
                &lowered.free,
                presolved.stack(),
                &red_primal_nums,
                &red_obj_num,
                &common_den,
            ) else {
                return PresolvedRun::Fallback(pivots);
            };
            PresolvedRun::Done(Box::new(finish_exact_row(&ctx, &orig_obj, pivots)))
        }
        SolveStep::Unsolved { .. } | SolveStep::Error(_) => PresolvedRun::Fallback(pivots),
    }
}

fn polish_basis(
    model: &Arc<milp_simplex::model::Model>,
    eng: &engine::Engine,
    base_settings: settings::Settings,
    cols: &[column::Id],
    rows: &[row::Id],
) -> Option<(checker::Claim, u64)> {
    let snap = eng.basis(basis::Weights::Keep);
    let mut tight = base_settings;
    tight.perturbation = settings::Perturbation::Off;
    tight.tolerances.feasibility = tolerance::Feasibility {
        primal: 1.0e-12,
        dual: 1.0e-12,
    };
    let mut polish_eng = engine::Engine::new(Arc::clone(model), tight);
    polish_eng.load(&snap).ok()?;
    let req = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(20_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let res = polish_eng.solve(req).ok()?;
    let outcome::Outcome::Optimal(view) = res else {
        return None;
    };
    let claim = checker::claim_from_view(cols, rows, &view).ok()?;
    let pivs = polish_eng.counters().pivots;
    Some((claim, pivs))
}

fn postsolve_and_verify(
    orig: &instance::Instance,
    free: &[(bool, bool)],
    stack: &presolve::PostsolveStack,
    red_primal_nums: &[BigInt],
    red_obj_num: &BigInt,
    common_den: &BigInt,
) -> Option<BigRational> {
    let n_orig = usize::try_from(stack.orig_columns()).ok()?;
    if orig.columns.len() != n_orig || free.len() != n_orig {
        return None;
    }
    let expected_red = stack.col_map().iter().filter(|m| m.is_some()).count();
    if red_primal_nums.len() != expected_red {
        return None;
    }

    let mut primals = vec![BigInt::zero(); n_orig];
    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped
            && let Ok(red_slot) = usize::try_from(red_col.get())
            && let Some(val) = red_primal_nums.get(red_slot)
            && let Some(dst) = primals.get_mut(orig_slot)
        {
            *dst = val.clone();
        }
    }

    let mut common_den = common_den.clone();
    let mut obj_scale = BigInt::one();
    let scaled_i64 = |v: i64, den: &BigInt| -> BigInt {
        if v == 0 {
            BigInt::zero()
        } else {
            BigInt::from(v) * den
        }
    };

    for step in stack.steps().iter().rev() {
        match step {
            presolve::Reduction::FixedVar { col, value }
            | presolve::Reduction::ParallelFixed { col, value, .. } => {
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = scaled_i64(*value, &common_den);
            }
            presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let other_slot = usize::try_from(other.get()).ok()?;
                    let x_other = primals.get(other_slot)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = acc * coeff.as_i64();
            }
            presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
                let sum_val = primals.get(partner_slot)?.clone();
                let col_lo = scaled_i64(col_bounds.lower(), &common_den);
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let x_col = &sum_val - &x_partner;
                *primals.get_mut(partner_slot)? = x_partner;
                *primals.get_mut(col_slot)? = x_col;
            }
            presolve::Reduction::ParallelScaledMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
                scale,
            } => {
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
                let sum_val = primals.get(partner_slot)?.clone();
                let k_big = BigInt::from(scale.get());
                let col_lo = scaled_i64(col_bounds.lower(), &common_den) * &k_big;
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let rem = &sum_val - &x_partner;
                if (&rem % &k_big).is_zero() {
                    *primals.get_mut(partner_slot)? = x_partner;
                    *primals.get_mut(col_slot)? = rem / &k_big;
                } else {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= &k_big;
                        }
                    }
                    common_den *= &k_big;
                    obj_scale *= &k_big;
                    *primals.get_mut(partner_slot)? = x_partner * &k_big;
                    *primals.get_mut(col_slot)? = rem;
                }
            }
            _ => return None,
        }
    }

    for ((col, &(free_lo, free_hi)), val) in orig.columns.iter().zip(free).zip(&primals) {
        if !free_lo && *val < scaled_i64(col.lower, &common_den) {
            return None;
        }
        if !free_hi && *val > scaled_i64(col.upper, &common_den) {
            return None;
        }
    }
    for r in &orig.rows {
        let mut act = BigInt::zero();
        for term in &r.terms {
            let v = usize::try_from(term.column)
                .ok()
                .and_then(|c| primals.get(c))?;
            if !v.is_zero() {
                act += v * term.value;
            }
        }
        let ok = match r.range {
            instance::Range::Equal(v) => act == scaled_i64(v, &common_den),
            instance::Range::AtLeast(v) => act >= scaled_i64(v, &common_den),
            instance::Range::AtMost(v) => act <= scaled_i64(v, &common_den),
            instance::Range::Between { lower, upper } => {
                act >= scaled_i64(lower, &common_den) && act <= scaled_i64(upper, &common_den)
            }
        };
        if !ok {
            return None;
        }
    }

    let mut orig_obj_num = BigInt::zero();
    if let Some(obj) = orig.objectives.first() {
        for term in &obj.terms {
            let v = usize::try_from(term.column)
                .ok()
                .and_then(|c| primals.get(c))?;
            if !v.is_zero() {
                orig_obj_num += v * term.value;
            }
        }
    }
    let expected = red_obj_num * obj_scale * BigInt::from(stack.objective_gcd())
        + BigInt::from(stack.objective_offset()) * &common_den;
    if orig_obj_num != expected {
        return None;
    }

    Some(BigRational::new(orig_obj_num, common_den))
}

fn finish_exact_row(ctx: &PresolvedNetlibCtx<'_>, orig_obj: &BigRational, pivots: u64) -> BenchRow {
    let PresolvedNetlibCtx {
        entry,
        shape: (orig_rows, orig_cols),
        lowered,
        koch,
        published_str,
        started,
        ..
    } = *ctx;
    let exact_obj = lowered.unscale_objective(orig_obj);
    let (verdict, check, detail) = match koch {
        Some(k) => match k.compare(&exact_obj) {
            manifest::KochVerdict::Exact { digits } => (
                "exact".to_owned(),
                "exact".to_owned(),
                format!("digits={digits}"),
            ),
            manifest::KochVerdict::Wrong { reason, .. } => {
                ("wrong".to_owned(), "rejected".to_owned(), reason)
            }
        },
        None => ("exact".to_owned(), "exact".to_owned(), "-".to_owned()),
    };

    BenchRow {
        suite: "netlib".to_owned(),
        instance: entry.name.clone(),
        group: entry.group.clone(),
        rows: orig_rows,
        cols: orig_cols,
        status: "optimal".to_owned(),
        verdict,
        objective: manifest::format_significant_decimal(&exact_obj, 20),
        bound: "-".to_owned(),
        published: published_str.to_owned(),
        check,
        work: 0,
        nodes: 0,
        pivots,
        wall_ms: started.elapsed().as_millis(),
        detail,
    }
}

fn infeasible_row(
    entry: &manifest::NetlibEntry,
    (orig_rows, orig_cols): (usize, usize),
    published_str: &str,
    koch: Option<&manifest::KochReference>,
    pivots: u64,
    started: Instant,
) -> BenchRow {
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
        published: published_str.to_owned(),
        check: "none".to_owned(),
        work: 0,
        nodes: 0,
        pivots,
        wall_ms: started.elapsed().as_millis(),
        detail: detail.to_owned(),
    }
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
