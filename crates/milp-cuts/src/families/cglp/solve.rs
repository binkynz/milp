//! Subproblem solving and multiplier rationalization for localized disjunctive lift-and-project
//! (CGLP) cuts using [`direct::AuxLpModel`].
//!
//! # References
//!
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols (1993). A lift-and-project cutting plane
//!   algorithm for mixed 0-1 programs. Mathematical Programming 58(1-3):295-324.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_model::kernel::cut;
use milp_model::lp_bridge::direct;

use crate::env as separate;
use crate::families::cglp;
use crate::families::cglp::strengthen as cglp_strengthen;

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
    pub(super) const fn empty() -> Self {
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

/// Multiplier columns of one arm, whose side of the disjunction reads
/// `split_coeff * x_k <= split_rhs`.
struct ArmVars {
    split_coeff: i64,
    split_rhs: i64,
    row_vars: Vec<direct::AuxColId>,
    bound_var: direct::AuxColId,
    s_lo: Vec<Option<direct::AuxColId>>,
    s_hi: Vec<Option<direct::AuxColId>>,
}

struct CglpModelVars {
    model: direct::AuxLpModel,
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
    cols: &[column::Id],
) -> Option<ObjectiveScaling> {
    let mut max_abs_x = 0.0_f64;
    for &col in cols {
        let x_val = env.relaxation.value(col);
        if !x_val.is_finite() {
            return None;
        }
        max_abs_x = max_abs_x.max(x_val.abs());
    }

    let limit_f = (direct::AUX_COEFF_LIMIT as f64) * 0.5;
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

/// Bound that a slack multiplier may use, skipped when it would dominate the subproblem.
fn slack_bound(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    side: domain::Side,
) -> Option<i64> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let bound = match side {
        domain::Side::Lower => sides.exact_lower(),
        domain::Side::Upper => sides.exact_upper(),
    };
    bound.filter(|value| value.saturating_abs() <= cglp::MAX_ROW_COEFF)
}

impl ArmVars {
    const fn new(bound_var: direct::AuxColId, split_coeff: i64, split_rhs: i64) -> Self {
        Self {
            split_coeff,
            split_rhs,
            row_vars: Vec::new(),
            bound_var,
            s_lo: Vec::new(),
            s_hi: Vec::new(),
        }
    }

    /// Multipliers of column `idx` combine to its cut coefficient `alpha`.
    fn coupling_row(
        &self,
        idx: usize,
        entries: &[(usize, i64)],
        is_split: bool,
        alpha: direct::AuxColId,
    ) -> Vec<(direct::AuxColId, i64)> {
        let mut terms: Vec<(direct::AuxColId, i64)> = entries
            .iter()
            .filter_map(|&(row, coeff)| Some((*self.row_vars.get(row)?, coeff)))
            .collect();
        if is_split {
            terms.push((self.bound_var, self.split_coeff));
        }
        terms.extend(self.s_lo.get(idx).copied().flatten().map(|var| (var, -1)));
        terms.extend(self.s_hi.get(idx).copied().flatten().map(|var| (var, 1)));
        terms.push((alpha, -1));

        terms
    }

    /// Right-hand side reached by the multipliers, before subtracting the cut's own.
    fn rhs_terms(
        &self,
        env: &separate::SeparationEnv<'_>,
        sub: &cglp::Submatrix,
    ) -> Vec<(direct::AuxColId, i64)> {
        let mut terms: Vec<(direct::AuxColId, i64)> = sub
            .rows
            .iter()
            .zip(&self.row_vars)
            .map(|(row, &var)| (var, row.rhs))
            .collect();
        terms.push((self.bound_var, self.split_rhs));
        for ((&col, lo), hi) in sub.cols.iter().zip(&self.s_lo).zip(&self.s_hi) {
            if let Some(var) = *lo
                && let Some(bound) = slack_bound(env, col, domain::Side::Lower)
            {
                terms.push((var, bound.saturating_neg()));
            }
            if let Some(var) = *hi
                && let Some(bound) = slack_bound(env, col, domain::Side::Upper)
            {
                terms.push((var, bound));
            }
        }
        terms.retain(|&(_, coeff)| coeff != 0);

        terms
    }
}

fn build_cglp_model(
    env: &separate::SeparationEnv<'_>,
    disj: cglp::Disjunction,
    sub: &cglp::Submatrix,
) -> Option<CglpModelVars> {
    let scaling = compute_objective_scaling(env, &sub.cols)?;
    let mut builder = direct::AuxLpBuilder::new();
    let col_limit = 1_i64 << CGLP_COL_LIMIT_BITS;
    let beta_limit = 1_i64 << CGLP_BETA_LIMIT_BITS;
    let scaled_beta_limit = (beta_limit / scaling.beta_step).max(1);
    let col_upper = domain::Bounds::new(0, col_limit).ok()?;
    let alpha_bounds = domain::Bounds::new(-col_limit, col_limit).ok()?;
    let beta_bounds = domain::Bounds::new(-scaled_beta_limit, scaled_beta_limit).ok()?;

    let mut arms = [
        ArmVars::new(builder.column(col_upper).ok()?, 1, disj.floor),
        ArmVars::new(
            builder.column(col_upper).ok()?,
            -1,
            disj.ceil.checked_neg()?,
        ),
    ];
    for _ in &sub.rows {
        for arm in &mut arms {
            arm.row_vars.push(builder.column(col_upper).ok()?);
        }
    }
    let mut alpha_vars = Vec::with_capacity(sub.cols.len());
    for &col in &sub.cols {
        alpha_vars.push(builder.column(alpha_bounds).ok()?);
        let has_lo = slack_bound(env, col, domain::Side::Lower).is_some();
        let has_hi = slack_bound(env, col, domain::Side::Upper).is_some();
        for arm in &mut arms {
            arm.s_lo
                .push(has_lo.then(|| builder.column(col_upper).ok()).flatten());
            arm.s_hi
                .push(has_hi.then(|| builder.column(col_upper).ok()).flatten());
        }
    }
    let beta_var = builder.column(beta_bounds).ok()?;

    // Objective: minimize beta - alpha^T x* (<=> maximize alpha^T x* - beta).
    let mut obj_terms: Vec<(direct::AuxColId, i64)> = Vec::new();
    for (&col, &alpha) in sub.cols.iter().zip(&alpha_vars) {
        let scaled = (-env.relaxation.value(col) * scaling.eff_scale).round();
        let coeff = i64_within_coeff_limit(scaled)?;
        if coeff != 0 {
            obj_terms.push((alpha, coeff));
        }
    }
    obj_terms.push((beta_var, scaling.beta_cost));
    let mut built = builder.objective(obj_terms).ok()?;

    // Normalization constraint: sum(u) + sum(v) + u0 + v0 = NORM_TARGET.
    let norm_terms: Vec<(direct::AuxColId, i64)> = arms
        .iter()
        .flat_map(|arm| &arm.row_vars)
        .chain(arms.iter().map(|arm| &arm.bound_var))
        .map(|&var| (var, 1))
        .collect();
    built
        .row(norm_terms, domain::Range::Equal(NORM_TARGET))
        .ok()?;

    // Column dual coupling constraints across arms 0 and 1.
    let mut col_entries: BTreeMap<column::Id, Vec<(usize, i64)>> = BTreeMap::new();
    for (row_idx, row) in sub.rows.iter().enumerate() {
        for &(col, coeff) in &row.terms {
            col_entries.entry(col).or_default().push((row_idx, coeff));
        }
    }
    for (idx, (col, &alpha)) in sub.cols.iter().zip(&alpha_vars).enumerate() {
        let entries = col_entries.get(col).map_or(&[][..], Vec::as_slice);
        for arm in &arms {
            let terms = arm.coupling_row(idx, entries, *col == disj.col, alpha);
            built.row(terms, domain::Range::Equal(0)).ok()?;
        }
    }

    // Beta objective-gap constraints per arm.
    let neg_beta_step = scaling.beta_step.checked_neg()?;
    for arm in &arms {
        let mut terms = arm.rhs_terms(env, sub);
        terms.push((beta_var, neg_beta_step));
        built.row(terms, domain::Range::AtMost(0)).ok()?;
    }

    let [arm0, arm1] = arms;
    Some(CglpModelVars {
        model: built.build(),
        arm0,
        arm1,
    })
}

fn extract_arm_multipliers(arm: &ArmVars, vals: &[f64]) -> Option<ArmMultipliers> {
    let read_pos =
        |id: direct::AuxColId| -> f64 { vals.get(id.slot()).copied().unwrap_or(0.0).max(0.0) };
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
    vals: &[f64],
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
    rem_work: u64,
) -> DisjunctionOutcome {
    let Some(vars) = build_cglp_model(env, disj, sub) else {
        return DisjunctionOutcome::empty();
    };

    let row_cost = u64::try_from(sub.rows.len()).unwrap_or(1).max(1);
    let est_work_per_pivot = CGLP_WORK_PER_PIVOT.saturating_add(row_cost.saturating_mul(4));
    let pivot_budget =
        u32::try_from((rem_work / est_work_per_pivot.max(1)).max(1)).unwrap_or(u32::MAX);
    let max_pivots = env.control.settings.cglp.max_pivots.get().min(pivot_budget);

    let outcome = vars.model.solve(max_pivots, env.control.cancel);
    let sub_work = outcome
        .pivots
        .saturating_mul(CGLP_WORK_PER_PIVOT)
        .saturating_add(outcome.ftran)
        .saturating_add(outcome.btran)
        .saturating_add(outcome.update);

    if outcome.cancelled {
        return DisjunctionOutcome {
            cut: None,
            work: sub_work,
            status: separate::SeparationStatus::Cancelled,
        };
    }
    let Some(vals) = outcome.values else {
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
    if !v.is_finite() || v.abs() > (direct::AUX_COEFF_LIMIT as f64) {
        return None;
    }
    Some(v as i64)
}
