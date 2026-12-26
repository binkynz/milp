//! Execution, model lowering, exact outcome verification, and unit tests for `--suite multilevel`.

use std::time::Instant;

use num_traits::{Signed as _, ToPrimitive as _};

use milp::{check, exact, exec, model, options, outcome};

use crate::runner;

pub(super) fn run_instance(
    inst: &super::MultilevelInstance,
    req: &super::MultilevelRunRequest,
) -> crate::BenchRow {
    let started = Instant::now();
    let permuted = match req.permutation {
        Some(p) if p > 0 => super::permute_instance(inst, p),
        _ => inst.clone(),
    };
    let shape = (permuted.spec.rows.len(), permuted.spec.cols.len());
    let sparsity = spec_matrix_sparsity(&permuted.spec);
    let total_levels = permuted.spec.levels.len();

    let (built, level_ids) = match build_spec_model(&permuted.spec) {
        Ok(res) => res,
        Err(err) => return error_row(&permuted, shape, started, err),
    };
    let (opts, work_budget_for_detail) =
        match build_multilevel_options(&permuted.spec, &level_ids, req) {
            Ok(pair) => pair,
            Err(err) => return error_row(&permuted, shape, started, err),
        };

    let cancel = exec::CancelToken::new();
    let timed = runner::run_with_timeout(req.timeout, &cancel, || match req.ablation.as_ref() {
        Some(ablation) => built.solve_with_ablation(&opts, ablation, Some(&cancel), None),
        None => built.solve_with(&opts, &[], Some(&cancel), None),
    });
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;
    let out = match timed.value {
        Ok(out) => out,
        Err(err) => return error_row(&permuted, shape, started, err.to_string()),
    };

    build_multilevel_row(
        inst,
        &built,
        &out,
        timed_out,
        MultilevelRowMeta {
            shape,
            sparsity,
            total_levels,
            work_budget_for_detail,
            node_limit: req.node_limit,
            started,
        },
    )
}

fn build_multilevel_options(
    spec: &super::SpecModel,
    level_ids: &[model::LevelId],
    req: &super::MultilevelRunRequest,
) -> Result<(options::Options, u64), String> {
    let (limits, work_budget_for_detail) = if let Some(nodes) = req.node_limit {
        let mut limits = req.options.limits;
        limits.work = None;
        limits.nodes = Some(nodes);
        (limits, 0_u64)
    } else {
        let work_units = options::WorkUnits::new(req.work_limit.max(1))
            .map_err(|_| format!("invalid work limit {}", req.work_limit))?;
        let mut limits = req.options.limits;
        limits.nodes = None;
        limits.work = Some(work_units);
        (limits, req.work_limit.max(1))
    };
    let execution = if req.threads <= 1 {
        exec::Execution::Inline
    } else {
        let wc = exec::WorkerCount::new(req.threads)
            .map_err(|_| format!("invalid thread count {}", req.threads))?;
        exec::Execution::Dedicated(wc)
    };

    let mut opts = req
        .options
        .clone()
        .with_limits(limits)
        .with_execution(execution);

    for (spec_lvl, &lid) in spec.levels.iter().zip(level_ids) {
        let apply_lvl_work = req.node_limit.is_none() && spec_lvl.work_limit.is_some();
        if apply_lvl_work || spec_lvl.drop_hold_unsettled {
            let mut ov = options::LevelOptions::new();
            if apply_lvl_work
                && let Some(wl) = spec_lvl.work_limit
                && let Ok(wu) = options::WorkUnits::new(wl)
            {
                ov = ov.with_limits(options::Limits::work(wu).with_tree_memory(limits.tree_memory));
            }
            if spec_lvl.drop_hold_unsettled {
                ov = ov.with_unsettled(options::UnsettledPolicy::DropHold);
            }
            opts = opts.with_level_override(lid, ov);
        }
    }

    Ok((opts, work_budget_for_detail))
}

struct MultilevelRowMeta {
    shape: (usize, usize),
    sparsity: (usize, usize),
    total_levels: usize,
    work_budget_for_detail: u64,
    node_limit: Option<std::num::NonZeroU64>,
    started: Instant,
}

fn build_multilevel_row(
    inst: &super::MultilevelInstance,
    built: &model::BuiltModel,
    out: &outcome::Outcome,
    timed_out: bool,
    meta: MultilevelRowMeta,
) -> crate::BenchRow {
    let status = runner::outcome_status_str(out, timed_out);
    let check_err = verify_multilevel_outcome(built, status, out, meta.total_levels);
    let check_str = match &check_err {
        Some(err) => format!("rejected: {err}"),
        None if out.solution().is_some() => "met".to_owned(),
        None => "none".to_owned(),
    };

    let (verdict, detail) = if let Some(err) = check_err {
        ("wrong".to_owned(), err)
    } else if status == "timeout" {
        ("timeout".to_owned(), "wall-clock timeout".to_owned())
    } else if status == "optimal" {
        ("pass".to_owned(), "-".to_owned())
    } else {
        ("open".to_owned(), "-".to_owned())
    };

    let levels_done = out
        .levels()
        .iter()
        .filter(|r| {
            matches!(
                r.status,
                outcome::LevelStatus::Optimal
                    | outcome::LevelStatus::Infeasible
                    | outcome::LevelStatus::Unbounded
            )
        })
        .count();
    let (obj, bound) = active_level_obj_and_bound(status, out);
    let rel_gap = compute_multilevel_rel_gap(status, out, levels_done, meta.total_levels);
    let stats = out.stats();
    let clock_work = out
        .levels()
        .iter()
        .map(|l| l.work_units)
        .fold(0_u64, u64::saturating_add)
        .max(stats.work_units);
    let detail = if detail == "-" {
        let base_detail = runner::stop_detail(
            out,
            status,
            timed_out,
            clock_work,
            meta.work_budget_for_detail,
        );
        if let Some(nodes) = meta.node_limit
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
    let phases = crate::BenchPhases::from_stats(stats);
    let (root_heur_pct, root_lp_pct) = phases.root_shares_pct(clock_work);

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "multilevel".to_owned(),
            instance: inst.name.clone(),
            group: inst.family.to_owned(),
            rows: meta.shape.0,
            cols: meta.shape.1,
            nnz: Some(meta.sparsity.0),
            max_col_nnz: Some(meta.sparsity.1),
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: crate::fmt_big_rat(obj.as_ref()),
            bound: crate::fmt_big_rat(bound.as_ref()),
            published: "feas".to_owned(),
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work: clock_work,
            nodes: stats.nodes,
            pivots: stats.simplex_pivots,
            wall_ms: meta.started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done,
            has_incumbent: out.solution().is_some(),
            root_heur_pct,
            root_lp_pct,
            rel_gap,
            incumbent_trail: crate::BenchIncumbentTrail::from_stats(stats),
            gap_integral: None,
            primal_integral: None,
            tree_progress_final: None,
            tree_estimate_error: None,
        },
        phases: Some(phases),
    }
}

fn active_level_obj_and_bound(
    status: &str,
    out: &outcome::Outcome,
) -> (
    Option<num_rational::BigRational>,
    Option<num_rational::BigRational>,
) {
    match status {
        "infeasible" | "unbounded" => (out.objective().map(|r| r.to_big()), None),
        "optimal" | "infeasible-or-unbounded" => (
            out.objective().map(|r| r.to_big()),
            out.dual_bound().map(|r| r.to_big()),
        ),
        _ => match out
            .levels()
            .last()
            .filter(|r| !matches!(r.status, outcome::LevelStatus::Optimal))
        {
            Some(last_rec) => (
                last_rec.objective.as_ref().map(|r| r.to_big()),
                last_rec.dual_bound.as_ref().map(|r| r.to_big()),
            ),
            None => (
                out.objective().map(|r| r.to_big()),
                out.dual_bound().map(|r| r.to_big()),
            ),
        },
    }
}

pub(super) fn build_spec_model(
    spec: &super::SpecModel,
) -> Result<(model::BuiltModel, Vec<model::LevelId>), String> {
    let mut m = model::Model::new();
    let mut vars = Vec::with_capacity(spec.cols.len());
    for col in &spec.cols {
        let v = match col.kind {
            super::SpecVarKind::Binary => m.bin_var(),
            super::SpecVarKind::Integer(lo, hi) => m.int_var(lo..=hi),
            super::SpecVarKind::Continuous(lo, hi) => m.real_var(lo..=hi),
        }
        .map_err(|e| format!("variable creation failed: {e}"))?;
        vars.push(v);
    }

    for row in &spec.rows {
        let constraint = build_constraint(&vars, &row.terms, row.range);
        m.constrain(constraint)
            .map_err(|e| format!("row constraint failed: {e}"))?;
    }

    for ind in &spec.indicators {
        let Some(&lit) = vars.get(ind.binary_col) else {
            return Err(format!("indicator trigger {} out of range", ind.binary_col));
        };
        let active_on = match ind.on {
            super::SpecActiveOn::Zero => model::ActiveOn::Zero,
            super::SpecActiveOn::One => model::ActiveOn::One,
        };
        let constraint = build_constraint(&vars, &ind.terms, ind.range);
        m.indicator((lit, active_on), constraint)
            .map_err(|e| format!("indicator constraint failed: {e}"))?;
    }

    let mut level_ids = Vec::with_capacity(spec.levels.len());
    for lvl in &spec.levels {
        let expr = build_expr(&vars, &lvl.terms);
        let hold = match lvl.hold {
            super::SpecHold::Exact => model::HoldRule::Exact,
            super::SpecHold::Relative(num, den) => {
                let n = u32::try_from(num).map_err(|_| format!("invalid numerator {num}"))?;
                let d = u32::try_from(den).map_err(|_| format!("invalid denominator {den}"))?;
                let ratio = options::ToleranceRatio::new(n, d)
                    .map_err(|e| format!("invalid relative tolerance {num}/{den}: {e}"))?;
                model::HoldRule::Relative(ratio)
            }
            super::SpecHold::Absolute(num, den) => {
                let rat = exact::Rational::new(i128::from(num), i128::from(den))
                    .map_err(|e| format!("invalid absolute tolerance {num}/{den}: {e}"))?;
                let abs = options::AbsoluteTolerance::new(rat)
                    .map_err(|e| format!("invalid absolute tolerance {num}/{den}: {e}"))?;
                model::HoldRule::Absolute(abs)
            }
        };
        let lid = m
            .add_level(model::Sense::Minimize, expr, hold)
            .map_err(|e| format!("level creation failed: {e}"))?;
        level_ids.push(lid);
    }

    for &(col_idx, sign) in &spec.ties {
        if let Some(&v) = vars.get(col_idx) {
            let dir = if sign >= 0 {
                model::TieDirection::Maximize
            } else {
                model::TieDirection::Minimize
            };
            m.add_tie_break(v, dir)
                .map_err(|e| format!("tie break failed: {e}"))?;
        }
    }

    let built = m.build().map_err(|e| format!("model build failed: {e}"))?;
    Ok((built, level_ids))
}

fn build_expr(vars: &[model::Var], terms: &[(usize, i64)]) -> model::LinearExpr {
    model::LinearExpr::sum(
        terms
            .iter()
            .filter_map(|&(idx, coeff)| vars.get(idx).map(|&v| (v, coeff))),
    )
}

fn build_constraint(
    vars: &[model::Var],
    terms: &[(usize, i64)],
    range: super::SpecRange,
) -> model::LinearConstraint {
    let expr = build_expr(vars, terms);
    match range {
        super::SpecRange::Equal(v) => expr.eq(v),
        super::SpecRange::AtLeast(v) => expr.ge(v),
        super::SpecRange::AtMost(v) => expr.le(v),
    }
}

fn verify_multilevel_outcome(
    built: &model::BuiltModel,
    status: &str,
    out: &outcome::Outcome,
    total_levels: usize,
) -> Option<String> {
    if status == "infeasible" {
        return Some("planted-feasible multilevel instance returned infeasible verdict".to_owned());
    }
    if status == "optimal" && out.solution().is_none() {
        return Some("optimal verdict claimed without primal incumbent".to_owned());
    }
    if let Err(viol) = check::check_outcome(built, out) {
        return Some(format!("check_outcome rejected outcome: {viol}"));
    }

    for (idx, rec) in out.levels().iter().enumerate() {
        if let (Some(obj), Some(bnd)) = (&rec.objective, &rec.dual_bound)
            && bnd > obj
        {
            return Some(format!(
                "level {idx} dual bound {bnd} exceeds objective {obj}"
            ));
        }
        if rec.status == outcome::LevelStatus::Optimal
            && let (Some(obj), Some(bnd)) = (&rec.objective, &rec.dual_bound)
            && bnd != obj
        {
            return Some(format!(
                "optimal level {idx} dual bound {bnd} != objective {obj}"
            ));
        }
    }

    if status == "optimal" {
        let levels = out.levels();
        if levels.len() != total_levels {
            return Some(format!(
                "optimal status returned {} levels for {total_levels} levels",
                levels.len()
            ));
        }
    }

    None
}

fn compute_multilevel_rel_gap(
    status: &str,
    out: &outcome::Outcome,
    levels_done: usize,
    total_levels: usize,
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
    if levels_done < total_levels && out.levels().len() == levels_done {
        return None;
    }
    let last_rec = out.levels().last()?;
    let obj = last_rec.objective.as_ref()?.to_big();
    let bnd = last_rec.dual_bound.as_ref()?.to_big();
    let diff = (&obj - &bnd).abs();
    let one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1));
    let denom = obj.abs().max(one);
    (diff / denom).to_f64().filter(|g| g.is_finite())
}

fn spec_matrix_sparsity(spec: &super::SpecModel) -> (usize, usize) {
    let mut col_counts = vec![0_usize; spec.cols.len()];
    let mut nnz = 0_usize;
    for row in &spec.rows {
        for &(col_idx, coeff) in &row.terms {
            if coeff == 0 {
                continue;
            }
            nnz = nnz.saturating_add(1);
            if let Some(count) = col_counts.get_mut(col_idx) {
                *count = count.saturating_add(1);
            }
        }
    }
    let max_col_nnz = col_counts.into_iter().max().unwrap_or(0);
    (nnz, max_col_nnz)
}

fn error_row(
    inst: &super::MultilevelInstance,
    (rows, cols): (usize, usize),
    started: Instant,
    detail: String,
) -> crate::BenchRow {
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "multilevel".to_owned(),
            instance: inst.name.clone(),
            group: inst.family.to_owned(),
            rows,
            cols,
            nnz: None,
            max_col_nnz: None,
        },
        outcome: crate::BenchOutcome {
            status: "error".to_owned(),
            verdict: "wrong".to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: "feas".to_owned(),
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
    use std::collections::BTreeSet;

    use milp::{options, outcome};

    use crate::multilevel;

    #[test]
    fn generated_suite_covers_all_six_families_within_size_and_level_bounds() {
        let suite = multilevel::generate_suite();
        assert_eq!(suite.len(), 22);

        let families: BTreeSet<&str> = suite.iter().map(|i| i.family).collect();
        assert_eq!(
            families,
            BTreeSet::from([
                "block_assign_part",
                "fac_cap_minmax",
                "sparse_bundle_setpack",
                "multi_knap_fixed",
                "cond_card_cover",
                "wide_sparse_assign",
            ])
        );

        let mut names = BTreeSet::new();
        for inst in &suite {
            assert!(names.insert(inst.name.clone()));
            let ncols = inst.spec.cols.len();
            let nlevels = inst.spec.levels.len();
            assert!(
                (400..=9_500).contains(&ncols),
                "{} has {ncols} cols outside 400..=9500",
                inst.name
            );
            assert!(
                (2..=8).contains(&nlevels),
                "{} has {nlevels} levels outside 2..=8",
                inst.name
            );
            let (built, _) = super::build_spec_model(&inst.spec).expect("builds");
            assert_eq!(built.num_vars(), ncols);
            assert_eq!(built.num_levels(), nlevels);
        }

        let ccc: Vec<_> = suite
            .iter()
            .filter(|i| i.family == "cond_card_cover")
            .collect();
        assert_eq!(ccc.len(), 3);
        let ccc_names: BTreeSet<&str> = ccc.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            ccc_names,
            BTreeSet::from([
                "cond_card_cover_30x15",
                "cond_card_cover_60x25",
                "cond_card_cover_100x30",
            ])
        );
        for inst in &ccc {
            assert_eq!(inst.spec.levels.len(), 3);
            assert_eq!(inst.spec.indicators.len(), 1);
        }

        let wsa: Vec<_> = suite
            .iter()
            .filter(|i| i.family == "wide_sparse_assign")
            .collect();
        assert_eq!(wsa.len(), 3);
        let wsa_names: BTreeSet<&str> = wsa.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            wsa_names,
            BTreeSet::from([
                "wide_sparse_assign_200",
                "wide_sparse_assign_500",
                "wide_sparse_assign_1000",
            ])
        );
        for (inst, (exp_cols, exp_rows)) in wsa.iter().zip([(1820, 220), (4520, 520), (9020, 1020)])
        {
            assert_eq!(inst.spec.cols.len(), exp_cols);
            assert_eq!(inst.spec.rows.len(), exp_rows);
            assert_eq!(inst.spec.levels.len(), 2);
        }
    }

    #[test]
    fn cond_card_cover_is_infeasible_at_v_zero_and_exact_solvable_at_v_one() {
        let suite = multilevel::generate_suite();
        let ccc_small = suite
            .iter()
            .find(|i| i.name == "cond_card_cover_30x15")
            .expect("cond_card_cover_30x15 present");

        let v_col = ccc_small
            .spec
            .levels
            .first()
            .and_then(|lvl| lvl.terms.first().map(|&(cid, _)| cid))
            .expect("level 0 objective has violation column v");
        let mut fixed = ccc_small.clone();
        fixed
            .spec
            .push_row(vec![(v_col, 1)], multilevel::SpecRange::Equal(0));

        let (built_fixed, _) = super::build_spec_model(&fixed.spec).expect("builds fixed");
        let out = built_fixed
            .solve(&options::Options::default())
            .expect("solve succeeds");
        assert!(matches!(out, outcome::Outcome::Infeasible(_)));

        let req = multilevel::MultilevelRunRequest {
            work_limit: 500_000,
            node_limit: None,
            threads: 1,
            options: options::Options::default(),
            timeout: None,
            permutation: None,
            ablation: None,
        };
        let row = multilevel::run_instance(ccc_small, &req);
        assert_ne!(row.outcome.verdict, "wrong");
        assert!(row.anytime.has_incumbent);
        assert!(row.anytime.levels_done >= 1);
        if row.anytime.rel_gap.is_some_and(|g| g > 0.0) {
            assert_ne!(
                row.outcome.objective, row.outcome.bound,
                "open multi-level row must align objective and bound with the active level used for rel_gap"
            );
        } else if row.outcome.status == "optimal" {
            assert_eq!(row.outcome.objective, "1");
        } else {
            assert_eq!(
                row.outcome.objective, row.outcome.bound,
                "zero-gap open multi-level row must align active-level objective and bound"
            );
        }
        let (built_ccc, _) = super::build_spec_model(&ccc_small.spec).expect("builds ccc");
        let ccc_opts = options::Options::new().with_limits(options::Limits::work(
            options::WorkUnits::new(req.work_limit).expect("work limit"),
        ));
        let ccc_out = built_ccc.solve(&ccc_opts).expect("solve succeeds");
        assert_eq!(
            ccc_out
                .levels()
                .first()
                .and_then(|l| l.objective.as_ref())
                .map(|r| r.to_big().to_string()),
            Some("1".to_owned())
        );

        let wsa_small = suite
            .iter()
            .find(|i| i.name == "wide_sparse_assign_200")
            .expect("wide_sparse_assign_200 present");
        let wsa_row = multilevel::run_instance(wsa_small, &req);
        assert_ne!(wsa_row.outcome.verdict, "wrong");
        assert!(wsa_row.anytime.has_incumbent);
    }

    #[test]
    fn permutation_preserves_problem_dimensions_and_is_deterministic() {
        let suite = multilevel::generate_suite();
        for inst in &suite {
            let p1_a = multilevel::permute_instance(inst, 1);
            let p1_b = multilevel::permute_instance(inst, 1);
            assert_eq!(p1_a.spec, p1_b.spec);
            assert_eq!(p1_a.spec.cols.len(), inst.spec.cols.len());
            assert_eq!(p1_a.spec.rows.len(), inst.spec.rows.len());
            assert_eq!(p1_a.spec.indicators.len(), inst.spec.indicators.len());
            assert_eq!(p1_a.spec.levels.len(), inst.spec.levels.len());
        }
    }
}
