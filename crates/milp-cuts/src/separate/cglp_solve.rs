//! Subproblem solving, multiplier rationalization, and modular split strengthening for localized CGLP.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::column as model_col;
use milp_simplex::engine::{self as simplex_engine, settings as simplex_settings};
use milp_simplex::model::{
    self as simplex_model, builder as simplex_builder, column as simplex_col, row as simplex_row,
    term as simplex_coeff, term as simplex_term,
};
use milp_simplex::solve as simplex_solve;

use crate::separate::{cglp, cglp_strengthen};
use crate::{cut, separate};

const CGLP_COL_LIMIT_BITS: u32 = 30;
const CGLP_BETA_LIMIT_BITS: u32 = 35;
const NORM_TARGET: i64 = 10_000;
const OBJ_SCALE: f64 = 1_000.0;
const CGLP_WORK_PER_PIVOT: u64 = 16;
const MIN_BOUND_MULTIPLIER: f64 = 1e-7;
const MIN_MAX_MULTIPLIER: f64 = 1e-9;
const SUBMATRIX_SCALE_NUMERATOR: i64 = 1_i64 << 28;
const MIN_SCALE_TARGET: i64 = 100;
const MAX_SCALE_TARGET: i64 = 10_000;

pub(super) struct DisjunctionOutcome {
    pub(super) cut: Option<cut::Cut>,
    pub(super) work: u64,
    pub(super) status: separate::SeparationStatus,
}

impl DisjunctionOutcome {
    const fn empty() -> Self {
        Self {
            cut: None,
            work: 0,
            status: separate::SeparationStatus::Completed,
        }
    }
}

pub(super) struct ArmMultipliers {
    pub(super) rows: Vec<f64>,
    pub(super) bound: f64,
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
}

pub(super) struct RawMultipliers {
    pub(super) arm0: ArmMultipliers,
    pub(super) arm1: ArmMultipliers,
    pub(super) scale: f64,
}

struct ArmVars {
    row_vars: Vec<simplex_col::Id>,
    bound_var: simplex_col::Id,
    s_lo: Vec<Option<simplex_col::Id>>,
    s_hi: Vec<Option<simplex_col::Id>>,
}

struct CglpModelVars {
    model: Arc<simplex_model::Model>,
    arm0: ArmVars,
    arm1: ArmVars,
}

struct ObjectiveScaling {
    eff_scale: f64,
    beta_step: i64,
    beta_cost: i64,
}

fn compute_objective_scaling(
    env: &separate::SeparationEnv<'_>,
    cols: &[model_col::Id],
) -> Option<ObjectiveScaling> {
    let mut max_abs_x = 0.0_f64;
    for &col in cols {
        let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        if !x_val.is_finite() {
            return None;
        }
        max_abs_x = max_abs_x.max(x_val.abs());
    }

    let limit_f = (simplex_coeff::Coefficient::LIMIT as f64) * 0.5;
    if max_abs_x * OBJ_SCALE <= limit_f {
        let beta_cost = i64_within_coeff_limit(OBJ_SCALE)?;
        return Some(ObjectiveScaling {
            eff_scale: OBJ_SCALE,
            beta_step: 1,
            beta_cost,
        });
    }

    let raw_scale = limit_f / max_abs_x;
    if raw_scale >= 1.0 {
        let floored = raw_scale.floor().min(OBJ_SCALE);
        let beta_cost = i64_within_coeff_limit(floored)?;
        return (beta_cost >= 1).then_some(ObjectiveScaling {
            eff_scale: beta_cost as f64,
            beta_step: 1,
            beta_cost,
        });
    }

    let mut shift = 1_u32;
    while shift <= 30 {
        let step = 1_i64 << shift;
        let prod = (step as f64) * raw_scale;
        if prod >= 1.0 {
            let beta_cost = i64_within_coeff_limit(prod.floor())?;
            if beta_cost >= 1 {
                return Some(ObjectiveScaling {
                    eff_scale: (beta_cost as f64) / (step as f64),
                    beta_step: step,
                    beta_cost,
                });
            }
        }
        shift = shift.saturating_add(1);
    }

    None
}

fn build_cglp_model(
    env: &separate::SeparationEnv<'_>,
    disj: cglp::Disjunction,
    sub: &cglp::Submatrix,
) -> Option<CglpModelVars> {
    let scaling = compute_objective_scaling(env, &sub.cols)?;
    let mut builder = simplex_builder::Builder::new();
    let col_limit = 1_i64 << CGLP_COL_LIMIT_BITS;
    let beta_limit = 1_i64 << CGLP_BETA_LIMIT_BITS;
    let scaled_beta_limit = (beta_limit / scaling.beta_step).max(1);
    let col_upper = simplex_col::Bounds::new(0, col_limit).ok()?;
    let alpha_bounds = simplex_col::Bounds::new(-col_limit, col_limit).ok()?;
    let beta_bounds = simplex_col::Bounds::new(-scaled_beta_limit, scaled_beta_limit).ok()?;

    let m = sub.rows.len();
    let n = sub.cols.len();
    let mut arm0 = ArmVars {
        row_vars: Vec::with_capacity(m),
        bound_var: builder.column(col_upper).ok()?,
        s_lo: Vec::with_capacity(n),
        s_hi: Vec::with_capacity(n),
    };
    let mut arm1 = ArmVars {
        row_vars: Vec::with_capacity(m),
        bound_var: builder.column(col_upper).ok()?,
        s_lo: Vec::with_capacity(n),
        s_hi: Vec::with_capacity(n),
    };
    for _ in 0..m {
        arm0.row_vars.push(builder.column(col_upper).ok()?);
        arm1.row_vars.push(builder.column(col_upper).ok()?);
    }

    let mut alpha_vars = Vec::with_capacity(n);
    for &col in &sub.cols {
        alpha_vars.push(builder.column(alpha_bounds).ok()?);
        let sides = env.relaxation.col_sides.get(col.slot());
        let has_lo = sides
            .and_then(|s| s.exact_lower())
            .is_some_and(|l| l.saturating_abs() <= cglp::MAX_ROW_COEFF);
        let has_hi = sides
            .and_then(|s| s.exact_upper())
            .is_some_and(|h| h.saturating_abs() <= cglp::MAX_ROW_COEFF);
        arm0.s_lo
            .push(has_lo.then(|| builder.column(col_upper).ok()).flatten());
        arm0.s_hi
            .push(has_hi.then(|| builder.column(col_upper).ok()).flatten());
        arm1.s_lo
            .push(has_lo.then(|| builder.column(col_upper).ok()).flatten());
        arm1.s_hi
            .push(has_hi.then(|| builder.column(col_upper).ok()).flatten());
    }
    let beta_var = builder.column(beta_bounds).ok()?;

    // Normalization constraint: sum(u) + sum(v) + u0 + v0 = NORM_TARGET.
    let mut norm_terms: Vec<(simplex_col::Id, i64)> = Vec::new();
    for &u in &arm0.row_vars {
        norm_terms.push((u, 1));
    }
    for &v in &arm1.row_vars {
        norm_terms.push((v, 1));
    }
    norm_terms.push((arm0.bound_var, 1));
    norm_terms.push((arm1.bound_var, 1));
    let norm_t = simplex_term::Terms::from_values(norm_terms).ok()?;
    builder
        .row(norm_t, simplex_row::Range::Equal(NORM_TARGET))
        .ok()?;

    // Column dual coupling constraints on arm 0 and arm 1.
    let mut col_row_coeffs: BTreeMap<model_col::Id, Vec<(usize, i64)>> = BTreeMap::new();
    for (r_idx, row) in sub.rows.iter().enumerate() {
        for &(c, coeff) in &row.terms {
            col_row_coeffs.entry(c).or_default().push((r_idx, coeff));
        }
    }

    for (j, &col) in sub.cols.iter().enumerate() {
        let mut t0: Vec<(simplex_col::Id, i64)> = Vec::new();
        let mut t1: Vec<(simplex_col::Id, i64)> = Vec::new();
        if let Some(entries) = col_row_coeffs.get(&col) {
            for &(r_idx, coeff) in entries {
                if let Some(&uv) = arm0.row_vars.get(r_idx) {
                    t0.push((uv, coeff));
                }
                if let Some(&vv) = arm1.row_vars.get(r_idx) {
                    t1.push((vv, coeff));
                }
            }
        }
        if col == disj.col {
            t0.push((arm0.bound_var, 1));
            t1.push((arm1.bound_var, -1));
        }
        if let Some(Some(s)) = arm0.s_lo.get(j) {
            t0.push((*s, -1));
        }
        if let Some(Some(s)) = arm0.s_hi.get(j) {
            t0.push((*s, 1));
        }
        if let Some(Some(s)) = arm1.s_lo.get(j) {
            t1.push((*s, -1));
        }
        if let Some(Some(s)) = arm1.s_hi.get(j) {
            t1.push((*s, 1));
        }
        if let Some(&av) = alpha_vars.get(j) {
            t0.push((av, -1));
            t1.push((av, -1));
        }
        let st0 = simplex_term::Terms::from_values(t0).ok()?;
        let st1 = simplex_term::Terms::from_values(t1).ok()?;
        builder.row(st0, simplex_row::Range::Equal(0)).ok()?;
        builder.row(st1, simplex_row::Range::Equal(0)).ok()?;
    }

    // Beta constraints.
    let mut b0: Vec<(simplex_col::Id, i64)> = Vec::new();
    let mut b1: Vec<(simplex_col::Id, i64)> = Vec::new();
    for (r_idx, row) in sub.rows.iter().enumerate() {
        if row.rhs != 0 {
            if let Some(&uv) = arm0.row_vars.get(r_idx) {
                b0.push((uv, row.rhs));
            }
            if let Some(&vv) = arm1.row_vars.get(r_idx) {
                b1.push((vv, row.rhs));
            }
        }
    }
    if disj.floor != 0 {
        b0.push((arm0.bound_var, disj.floor));
    }
    if disj.ceil != 0 {
        b1.push((arm1.bound_var, disj.ceil.checked_neg()?));
    }
    for (j, &col) in sub.cols.iter().enumerate() {
        let sides = env.relaxation.col_sides.get(col.slot());
        if let Some(lo) = sides.and_then(|s| s.exact_lower())
            && lo != 0
            && let Some(neg_lo) = lo.checked_neg()
        {
            if let Some(Some(s)) = arm0.s_lo.get(j) {
                b0.push((*s, neg_lo));
            }
            if let Some(Some(s)) = arm1.s_lo.get(j) {
                b1.push((*s, neg_lo));
            }
        }
        if let Some(hi) = sides.and_then(|s| s.exact_upper())
            && hi != 0
        {
            if let Some(Some(s)) = arm0.s_hi.get(j) {
                b0.push((*s, hi));
            }
            if let Some(Some(s)) = arm1.s_hi.get(j) {
                b1.push((*s, hi));
            }
        }
    }
    let neg_beta_step = scaling.beta_step.checked_neg()?;
    b0.push((beta_var, neg_beta_step));
    b1.push((beta_var, neg_beta_step));
    let sb0 = simplex_term::Terms::from_values(b0).ok()?;
    let sb1 = simplex_term::Terms::from_values(b1).ok()?;
    builder.row(sb0, simplex_row::Range::AtMost(0)).ok()?;
    builder.row(sb1, simplex_row::Range::AtMost(0)).ok()?;

    // Objective: maximize alpha^T x* - beta  <=> minimize beta - alpha^T x*.
    let mut obj_terms: Vec<(simplex_col::Id, i64)> = Vec::new();
    for (j, &col) in sub.cols.iter().enumerate() {
        let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let scaled = (-x_val * scaling.eff_scale).round();
        let c = i64_within_coeff_limit(scaled)?;
        if c != 0
            && let Some(&av) = alpha_vars.get(j)
        {
            obj_terms.push((av, c));
        }
    }
    obj_terms.push((beta_var, scaling.beta_cost));
    let obj = simplex_term::Terms::from_values(obj_terms).ok()?;
    let (built, _) = builder.lp_objective(obj).ok()?;

    Some(CglpModelVars {
        model: Arc::new(built.build()),
        arm0,
        arm1,
    })
}

fn extract_arm_multipliers(
    arm: &ArmVars,
    vals: &BTreeMap<simplex_col::Id, f64>,
) -> Option<ArmMultipliers> {
    let read_pos = |id: simplex_col::Id| -> f64 { vals.get(&id).copied().unwrap_or(0.0).max(0.0) };
    let bound = read_pos(arm.bound_var);
    if bound <= MIN_BOUND_MULTIPLIER {
        return None;
    }

    Some(ArmMultipliers {
        rows: arm.row_vars.iter().map(|&id| read_pos(id)).collect(),
        bound,
        lo: arm
            .s_lo
            .iter()
            .map(|opt| opt.map_or(0.0, read_pos))
            .collect(),
        hi: arm
            .s_hi
            .iter()
            .map(|opt| opt.map_or(0.0, read_pos))
            .collect(),
    })
}

fn extract_raw_multipliers(
    vars: &CglpModelVars,
    vals: &BTreeMap<simplex_col::Id, f64>,
    max_abs: i64,
) -> Option<RawMultipliers> {
    let arm0 = extract_arm_multipliers(&vars.arm0, vals)?;
    let arm1 = extract_arm_multipliers(&vars.arm1, vals)?;
    let max_mult = [&arm0, &arm1]
        .into_iter()
        .flat_map(|arm| {
            arm.rows
                .iter()
                .chain(&arm.lo)
                .chain(&arm.hi)
                .copied()
                .chain(std::iter::once(arm.bound))
        })
        .fold(0.0_f64, f64::max);
    if max_mult <= MIN_MAX_MULTIPLIER || !max_mult.is_finite() {
        return None;
    }

    let max_int_mult = (SUBMATRIX_SCALE_NUMERATOR / max_abs.max(1))
        .clamp(MIN_SCALE_TARGET, MAX_SCALE_TARGET) as f64;

    Some(RawMultipliers {
        arm0,
        arm1,
        scale: max_int_mult / max_mult,
    })
}

pub(super) fn solve_disjunction(
    env: &separate::SeparationEnv<'_>,
    disj: cglp::Disjunction,
    sub: &cglp::Submatrix,
) -> DisjunctionOutcome {
    let Some(vars) = build_cglp_model(env, disj, sub) else {
        return DisjunctionOutcome::empty();
    };

    let mut sub_engine = simplex_engine::Engine::new(
        Arc::clone(&vars.model),
        simplex_settings::Settings::default(),
    );
    let mut cancelled = false;
    let vals: Option<BTreeMap<simplex_col::Id, f64>> = match sub_engine.solve_with_cancel(
        simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(
            env.control.settings.cglp.max_pivots.get(),
        )))
        .with_bound(simplex_solve::Bound::Asked),
        env.control.cancel,
    ) {
        Ok(simplex_solve::Outcome::Optimal(view)) => Some(view.values().collect()),
        Ok(simplex_solve::Outcome::Unsolved(u)) if u.cause == simplex_solve::Cause::Cancelled => {
            cancelled = true;
            None
        }
        _ => None,
    };

    let counters = sub_engine.counters();
    let sub_work = counters
        .pivots
        .saturating_mul(CGLP_WORK_PER_PIVOT)
        .saturating_add(counters.touched.linear.ftran)
        .saturating_add(counters.touched.linear.btran)
        .saturating_add(counters.touched.linear.update);

    if cancelled {
        return DisjunctionOutcome {
            cut: None,
            work: sub_work,
            status: separate::SeparationStatus::Cancelled,
        };
    }
    let Some(vals) = vals else {
        return DisjunctionOutcome {
            cut: None,
            work: sub_work,
            status: separate::SeparationStatus::Completed,
        };
    };

    let Some(mults) = extract_raw_multipliers(&vars, &vals, sub.max_abs) else {
        return DisjunctionOutcome {
            cut: None,
            work: sub_work,
            status: separate::SeparationStatus::Completed,
        };
    };

    let cut = cglp_strengthen::rationalize_and_strengthen(env, disj, sub, &mults);
    DisjunctionOutcome {
        cut,
        work: sub_work,
        status: separate::SeparationStatus::Completed,
    }
}

fn i64_within_coeff_limit(v: f64) -> Option<i64> {
    if !v.is_finite() || v.abs() > (simplex_coeff::Coefficient::LIMIT as f64) {
        return None;
    }
    Some(v as i64)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::model::{builder, column as model_col, level, row as model_row};
    use milp_lp::node::view as lp_view;
    use milp_lp::structure;
    use milp_simplex::engine as simplex_engine;
    use milp_simplex::solve as simplex_solve;

    use crate::separate::cglp;
    use crate::{cut, separate};

    #[test]
    fn objective_scaling_preserves_huge_and_extreme_lp_values() {
        let mut b = builder::Builder::new();
        let x0 = b.add_column(model_col::Column::binary().unwrap()).unwrap();
        let x1 = b
            .add_column(
                model_col::Column::bounded(
                    0,
                    domain::BOUND_LIMIT,
                    model_col::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let r0 = b
            .add_row(model_row::Row::at_most(
                vec![(x0, 1), (x1, 1)],
                100,
                model_row::Origin::Model(model_row::Tag::new(0)),
            ))
            .unwrap();
        let mip = b.build();

        let col_sides: Vec<lp_view::BoundSides> = mip
            .columns()
            .iter()
            .map(|(_, col)| {
                let lo_auth = if col.lower().is_free() {
                    lp_view::SideAuthority::Steering
                } else {
                    lp_view::SideAuthority::Exact
                };
                let hi_auth = if col.upper().is_free() {
                    lp_view::SideAuthority::Steering
                } else {
                    lp_view::SideAuthority::Exact
                };
                lp_view::BoundSides::new(col.domain_bounds(), lo_auth, hi_auth)
            })
            .collect();

        let stores = structure::Structure::new();
        let point = [0.5_f64, 1e15_f64];
        let row_sides = Vec::new();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&mip, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(mip.validity(), level::Id::new(0)),
        );

        let scaling =
            super::compute_objective_scaling(&env, &[x0, x1]).expect("scaling must succeed");
        assert!(scaling.beta_step >= 1);
        assert!(scaling.beta_cost >= 1);

        let sub = cglp::Submatrix {
            rows: vec![cglp::LocalRow {
                premise: cut::RowPremise::problem(r0, domain::Side::Upper, 1, 100),
                terms: vec![(x0, 1), (x1, 1)],
                rhs: 100,
                slack: 0.0,
                max_abs: 1,
                validity: mip.validity(),
            }],
            cols: vec![x0, x1],
            max_abs: 1,
        };
        let vars = super::build_cglp_model(
            &env,
            cglp::Disjunction {
                col: x0,
                floor: 0,
                ceil: 1,
            },
            &sub,
        )
        .expect("huge LP values must still build CGLP model");
        assert_eq!(vars.arm0.row_vars.len(), 1);
        let mut eng = simplex_engine::Engine::new(
            Arc::clone(&vars.model),
            simplex_engine::settings::Settings::default(),
        );
        let res = eng.solve_with_cancel(
            simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(
                100,
            ))),
            None,
        );
        assert!(matches!(res, Ok(simplex_solve::Outcome::Optimal(_))));
    }

    #[test]
    fn objective_scaling_rejects_non_finite_lp_point() {
        let mut b = builder::Builder::new();
        let x0 = b.add_column(model_col::Column::binary().unwrap()).unwrap();
        let mip = b.build();
        let col_sides = Vec::new();
        let row_sides = Vec::new();
        let point = [f64::NAN];
        let stores = structure::Structure::new();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&mip, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(mip.validity(), level::Id::new(0)),
        );
        assert!(super::compute_objective_scaling(&env, &[x0]).is_none());
    }
}
