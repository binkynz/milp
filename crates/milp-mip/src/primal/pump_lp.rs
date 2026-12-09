//! Projection LP construction, warm-started completion, and initial relaxation helpers
//! for [`crate::primal::pump`].
//!
//! # References
//!
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.
//! - Tobias Achterberg, Timo Berthold (2007). Improving the feasibility pump. Discrete
//!   Optimization 4(1):77-86.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{clock, domain, raw};
use milp_lp::{node as lp_node, solver};

use crate::config;
use crate::primal;

const COMPLETION_REL_FEAS_TOL: f64 = 1e-4;
const BLEND_SCALE_DENOM: u64 = 1_000_000;
const BLEND_PPM_PER_WEIGHT: u64 = 1_000;
const UNBLENDED_DIST_WEIGHT: i64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PumpStageScope {
    BinaryOnly,
    AllIntegers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InteriorPair {
    pub(super) target_col: column::Id,
    pub(super) dist_col: column::Id,
}

pub(super) struct ProjectionSpec<'a> {
    pub(super) problem: &'a problem::MipProblem,
    pub(super) boxes: &'a [domain::Bounds],
    pub(super) target: &'a [i64],
    pub(super) locks: &'a [(u32, u32)],
    pub(super) costs: &'a [i64],
    pub(super) blend_share_ppm: u64,
    pub(super) ema_infeas: f64,
    pub(super) scope: PumpStageScope,
    pub(super) pivots: &'a config::PumpPivotConfig,
}

fn adaptive_projection_pivots(
    problem: &problem::MipProblem,
    pivots: &config::PumpPivotConfig,
) -> u32 {
    let min_p = pivots.projection_min.get();
    let max_p = pivots.projection_max.get().max(min_p);
    let row_based = problem.rows().len().saturating_mul(2);
    let col_based = problem.columns().len() / 8;
    u32::try_from(row_based.max(col_based))
        .unwrap_or(max_p)
        .clamp(min_p, max_p)
}

fn adaptive_completion_pivots(
    problem: &problem::MipProblem,
    pivots: &config::PumpPivotConfig,
) -> u32 {
    let min_p = pivots.completion_min.get();
    let max_p = pivots.completion_max.get().max(min_p);
    let row_based = problem.rows().len().saturating_mul(2);
    let col_based = problem.columns().len() / 4;
    u32::try_from(row_based.max(col_based))
        .unwrap_or(max_p)
        .clamp(min_p, max_p)
}

pub(super) struct InteriorPumpLp {
    pub(super) lp: lp_node::NodeLp,
    pub(super) num_orig_cols: usize,
    pub(super) interior_pairs: Vec<Option<InteriorPair>>,
}

pub(super) struct BasePumpLp {
    pub(super) lp: solver::LpSolver,
    pub(super) vars: Vec<solver::Var>,
    pub(super) num_orig_cols: usize,
    pub(super) interior: Option<InteriorPumpLp>,
}

pub(super) fn flip_target(
    col: column::Id,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
    rounded: &mut [i64],
) {
    let Some(b) = boxes.get(col.slot()).copied() else {
        return;
    };
    let Some(cur) = rounded.get_mut(col.slot()) else {
        return;
    };
    if b.lower() >= 0 && b.upper() <= 1 {
        *cur = b.lower().saturating_add(b.upper()).saturating_sub(*cur);
    } else {
        let cur_f = cur.to_f64().unwrap_or(0.0);
        let lp_v = lp_vals.get(col.slot()).copied().unwrap_or(cur_f);
        let dir = if lp_v >= cur_f { 1 } else { -1 };
        let next = cur.saturating_add(dir).clamp(b.lower(), b.upper());
        *cur = if next == *cur {
            cur.saturating_sub(dir).clamp(b.lower(), b.upper())
        } else {
            next
        };
    }
}

pub(super) fn count_row_feasibility_violations(
    problem: &problem::MipProblem,
    values: &[i64],
) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| {
            let mut act_int = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            for &(col, coeff) in r.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(col_def) = problem.columns().get(col) else {
                    continue;
                };
                if col_def.integrality() == column::Integrality::Integer {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act_int =
                        act_int.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                } else {
                    let (tlo, thi) = primal::continuous_term_range(
                        i128::from(coeff),
                        col_def.lower(),
                        col_def.upper(),
                    );
                    cont_min = match (cont_min, tlo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, thi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
            }
            let (lo, hi) = r.bounds();
            let lo_broken = match (lo, cont_max) {
                (Some(l), Some(cm)) => act_int.saturating_add(cm) < i128::from(l),
                _ => false,
            };
            let hi_broken = match (hi, cont_min) {
                (Some(h), Some(cm)) => act_int.saturating_add(cm) > i128::from(h),
                _ => false,
            };
            lo_broken || hi_broken
        })
        .count()
}

pub(super) fn solve_initial_relaxation(
    problem: &problem::MipProblem,
    active_level: level::Id,
    boxes: &[domain::Bounds],
    initial_pivots: u32,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let (lo, hi) = resolved_col_endpoints(col_def, boxes.get(col_id.slot()).copied());
        vars.push(builder.add_var(lo, hi).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let costs = primal::level_costs(problem, active_level);
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let mut lp = builder.build().ok()?;
    let out = lp
        .solve_with_cancel(initial_pivots, frame.clock_mut(), cancel)
        .ok()?;
    let primals = out.primals_slice()?;

    Some(
        primals
            .iter()
            .map(|r| {
                let b = r.to_big_rational();
                b.numer().to_f64().unwrap_or(0.0) / b.denom().to_f64().unwrap_or(1.0)
            })
            .collect(),
    )
}

fn normalize_objective_terms(terms: Vec<(column::Id, i64)>) -> Vec<(column::Id, i64)> {
    let mut summed: Vec<(column::Id, i128)> = terms
        .into_iter()
        .filter(|&(_, c)| c != 0)
        .map(|(col, c)| (col, i128::from(c)))
        .collect();
    summed.sort_by_key(|(col, _)| *col);

    let mut combined: Vec<(column::Id, i64)> = Vec::with_capacity(summed.len());
    for (col, coeff) in summed {
        if let Some((last_col, last_coeff)) = combined.last_mut()
            && *last_col == col
        {
            let merged = i128::from(*last_coeff).saturating_add(coeff).clamp(
                -i128::from(domain::Coefficient::LIMIT),
                i128::from(domain::Coefficient::LIMIT),
            );
            *last_coeff = i64::try_from(merged).unwrap_or(domain::Coefficient::LIMIT);
        } else {
            let clamped = coeff.clamp(
                -i128::from(domain::Coefficient::LIMIT),
                i128::from(domain::Coefficient::LIMIT),
            );
            let val = i64::try_from(clamped).unwrap_or(domain::Coefficient::LIMIT);
            combined.push((col, val));
        }
    }
    combined.retain(|&(_, c)| c != 0);
    combined
}

fn resolved_col_endpoints(
    col_def: &column::Column,
    active_box: Option<domain::Bounds>,
) -> (domain::Endpoint, domain::Endpoint) {
    if let Some(b) = active_box {
        let lo = match col_def.lower() {
            column::Side::Finite(l) => domain::Endpoint::Finite(l.max(b.lower())),
            column::Side::Free => {
                if b.lower() > -domain::BOUND_LIMIT {
                    domain::Endpoint::Finite(b.lower())
                } else {
                    domain::Endpoint::Free
                }
            }
        };
        let hi = match col_def.upper() {
            column::Side::Finite(u) => domain::Endpoint::Finite(u.min(b.upper())),
            column::Side::Free => {
                if b.upper() < domain::BOUND_LIMIT {
                    domain::Endpoint::Finite(b.upper())
                } else {
                    domain::Endpoint::Free
                }
            }
        };
        (lo, hi)
    } else {
        let lo = match col_def.lower() {
            column::Side::Finite(l) => domain::Endpoint::Finite(l),
            column::Side::Free => domain::Endpoint::Free,
        };
        let hi = match col_def.upper() {
            column::Side::Finite(u) => domain::Endpoint::Finite(u),
            column::Side::Free => domain::Endpoint::Free,
        };
        (lo, hi)
    }
}

fn endpoint_to_side(ep: domain::Endpoint) -> column::Side {
    match ep {
        domain::Endpoint::Finite(v) => column::Side::Finite(v),
        domain::Endpoint::Free => column::Side::Free,
    }
}

fn build_base_pump_builder(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
) -> Option<(builder::Builder, Vec<column::Id>, u32)> {
    let mut built = builder::Builder::new();
    let num_orig_cols = problem.columns().len();
    let mut orig_cols = Vec::with_capacity(num_orig_cols);
    for (col_id, col_def) in problem.columns().iter() {
        let (lo_ep, hi_ep) = resolved_col_endpoints(col_def, boxes.get(col_id.slot()).copied());
        let col = column::Column::sided(
            endpoint_to_side(lo_ep),
            endpoint_to_side(hi_ep),
            column::Integrality::Continuous,
        )
        .ok()?;
        let added = built.add_column(col).ok()?;
        if added.slot() != col_id.slot() {
            return None;
        }
        orig_cols.push(added);
    }

    let mut next_tag = 0_u32;
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(column::Id, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*orig_cols.get(c.slot())?, v)))
            .collect();
        let row_def = row::Row::from_domain(
            terms,
            r_def.domain_range(),
            row::Origin::Model(row::Tag::new(next_tag)),
        );
        next_tag = next_tag.saturating_add(1);
        built.add_row(row_def).ok()?;
    }

    Some((built, orig_cols, next_tag))
}

fn finish_pump_node_lp(
    mut built: builder::Builder,
    orig_cols: &[column::Id],
    costs: &[i64],
) -> Option<lp_node::NodeLp> {
    let obj_terms: Vec<(column::Id, i64)> = orig_cols
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| {
            let coeff = costs.get(i).copied().unwrap_or(0);
            (coeff != 0).then_some((c, coeff))
        })
        .collect();
    let obj_id = built.objective(obj_terms).ok()?;
    built
        .level(level::Level::new(
            obj_id,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .ok()?;
    let pump_problem = Arc::new(built.build());
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    lp_node::NodeLp::new(pump_problem, opts).ok()
}

pub(super) fn build_base_pump_lp(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    costs: &[i64],
) -> Option<BasePumpLp> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let (lo, hi) = resolved_col_endpoints(col_def, boxes.get(col_id.slot()).copied());
        vars.push(builder.add_var(lo, hi).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    let lp = builder.build_with_options(opts).ok()?;
    let num_orig_cols = vars.len();

    Some(BasePumpLp {
        lp,
        vars,
        num_orig_cols,
        interior: None,
    })
}

fn build_interior_pump_lp(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    costs: &[i64],
) -> Option<InteriorPumpLp> {
    let (mut built, orig_cols, mut next_tag) = build_base_pump_builder(problem, boxes)?;
    let num_orig_cols = orig_cols.len();
    let mut interior_pairs = vec![None; num_orig_cols];
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() || (b.lower() >= 0 && b.upper() <= 1) {
            continue;
        }
        if b.lower() < -domain::BOUND_LIMIT || b.upper() > domain::BOUND_LIMIT {
            continue;
        }
        let Some(span) = b.upper().checked_sub(b.lower()) else {
            continue;
        };
        if span <= 1 || span > domain::BOUND_LIMIT {
            continue;
        }
        let x_col = *orig_cols.get(col_id.slot())?;
        let t_col = built
            .add_column(
                column::Column::bounded(b.lower(), b.upper(), column::Integrality::Continuous)
                    .ok()?,
            )
            .ok()?;
        let d_col = built
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .ok()?,
            )
            .ok()?;
        built
            .add_row(row::Row::at_least(
                vec![(d_col, 1), (x_col, -1), (t_col, 1)],
                0,
                row::Origin::Model(row::Tag::new(next_tag)),
            ))
            .ok()?;
        next_tag = next_tag.saturating_add(1);
        built
            .add_row(row::Row::at_least(
                vec![(d_col, 1), (x_col, 1), (t_col, -1)],
                0,
                row::Origin::Model(row::Tag::new(next_tag)),
            ))
            .ok()?;
        next_tag = next_tag.saturating_add(1);
        if let Some(slot) = interior_pairs.get_mut(col_id.slot()) {
            *slot = Some(InteriorPair {
                target_col: t_col,
                dist_col: d_col,
            });
        }
    }

    let lp = finish_pump_node_lp(built, &orig_cols, costs)?;

    Some(InteriorPumpLp {
        lp,
        num_orig_cols,
        interior_pairs,
    })
}

pub(super) fn complete_continuous_feasible(
    base: &mut Option<BasePumpLp>,
    problem: &problem::MipProblem,
    costs: &[i64],
    rounded: &[i64],
    pivots: &config::PumpPivotConfig,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let Some(base_lp) = base.as_mut() else {
        return false;
    };
    let completion_cap = adaptive_completion_pivots(problem, pivots);
    let mark = base_lp.lp.mark();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(&var) = base_lp.vars.get(col_id.slot()) else {
            let _ = base_lp.lp.undo(mark);
            return false;
        };
        let target = rounded.get(col_id.slot()).copied().unwrap_or(0);
        if matches!(
            base_lp.lp.tighten(var, solver::Side::Lower, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) || matches!(
            base_lp.lp.tighten(var, solver::Side::Upper, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) {
            let _ = base_lp.lp.undo(mark);
            return false;
        }
    }
    let obj_terms: Vec<(solver::Var, i64)> = base_lp
        .vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    let ok = base_lp
        .lp
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .is_ok()
        && base_lp
            .lp
            .solve_steered_primals(completion_cap, frame.clock_mut(), cancel)
            .ok()
            .flatten()
            .is_some_and(|primals| primals_satisfy_rows(problem, &primals));
    let _ = base_lp.lp.undo(mark);

    ok
}

fn primals_satisfy_rows(problem: &problem::MipProblem, primals: &[f64]) -> bool {
    for (_, r) in problem.rows().iter() {
        let mut act = 0.0_f64;
        let mut abs_sum = 1.0_f64;
        for &(col, coeff) in r.terms() {
            let val = primals.get(col.slot()).copied().unwrap_or(0.0);
            if !val.is_finite() {
                return false;
            }
            let c = coeff.to_f64().unwrap_or(0.0);
            let prod = c * val;
            act += prod;
            abs_sum += prod.abs();
        }
        let (lo, hi) = r.bounds();
        if let Some(l) = lo
            && let Some(lf) = l.to_f64()
        {
            let tol = COMPLETION_REL_FEAS_TOL * (abs_sum + lf.abs());
            if act < lf - tol {
                return false;
            }
        }
        if let Some(h) = hi
            && let Some(hf) = h.to_f64()
        {
            let tol = COMPLETION_REL_FEAS_TOL * (abs_sum + hf.abs());
            if act > hf + tol {
                return false;
            }
        }
    }

    true
}

fn blended_weights(costs: &[i64], blend_share_ppm: u64) -> (i64, i64, i64) {
    let clamped_blend = blend_share_ppm.min(BLEND_SCALE_DENOM.saturating_sub(BLEND_PPM_PER_WEIGHT));
    if clamped_blend == 0 {
        return (UNBLENDED_DIST_WEIGHT, 0, 1);
    }
    let dist_w =
        i64::try_from((BLEND_SCALE_DENOM.saturating_sub(clamped_blend)) / BLEND_PPM_PER_WEIGHT)
            .unwrap_or(1)
            .max(1);
    let obj_peak = i64::try_from(clamped_blend / BLEND_PPM_PER_WEIGHT).unwrap_or(0);
    let max_abs_cost = costs.iter().map(|c| c.saturating_abs()).max().unwrap_or(0);
    if obj_peak <= 0 || max_abs_cost == 0 {
        return (dist_w, 0, 1);
    }

    (dist_w, obj_peak, max_abs_cost)
}

fn normalized_blended_coeff(c: i64, obj_peak: i64, max_abs_cost: i64) -> Option<i64> {
    if c == 0 || obj_peak <= 0 || max_abs_cost <= 0 {
        return None;
    }
    let scaled = i128::from(c).saturating_mul(i128::from(obj_peak)) / i128::from(max_abs_cost);
    let val = if scaled == 0 {
        c.signum()
    } else {
        i64::try_from(scaled).unwrap_or_else(|_| c.signum().saturating_mul(obj_peak))
    };

    (val != 0).then_some(val)
}

fn append_blended_terms<K>(
    costs: &[i64],
    blend_share_ppm: u64,
    items: impl Iterator<Item = (K, i64)>,
    obj_terms: &mut Vec<(K, i64)>,
) {
    let (_, obj_peak, max_abs_cost) = blended_weights(costs, blend_share_ppm);
    if obj_peak <= 0 {
        return;
    }
    for (key, c) in items {
        if let Some(sc) = normalized_blended_coeff(c, obj_peak, max_abs_cost) {
            obj_terms.push((key, sc));
        }
    }
}

pub(super) fn solve_projection_lp(
    base: &mut Option<BasePumpLp>,
    spec: &ProjectionSpec<'_>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let base_lp = base.as_mut()?;
    let problem = spec.problem;
    let boxes = spec.boxes;
    let target = spec.target;
    let locks = spec.locks;
    let costs = spec.costs;
    let blend_share_ppm = spec.blend_share_ppm;
    let scope = spec.scope;
    let proj_pivots = adaptive_projection_pivots(problem, spec.pivots);
    let (dist_w, _, _) = blended_weights(costs, blend_share_ppm);
    let mid_dist_w = if spec.ema_infeas > 0.25 {
        dist_w.saturating_mul(2).max(1)
    } else {
        dist_w.max(1)
    };

    let needs_interior = scope == PumpStageScope::AllIntegers
        && problem.columns().iter().any(|(col_id, col_def)| {
            if col_def.integrality() != column::Integrality::Integer {
                return false;
            }
            let Some(b) = boxes.get(col_id.slot()).copied() else {
                return false;
            };
            if b.is_fixed() || (b.lower() >= 0 && b.upper() <= 1) {
                return false;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                return false;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            b.lower() < t && t < b.upper()
        });

    if !needs_interior {
        let mut obj_terms: Vec<(solver::Var, i64)> = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let b = boxes.get(col_id.slot()).copied()?;
            if b.is_fixed() {
                continue;
            }
            let is_bin = b.lower() >= 0 && b.upper() <= 1;
            if scope == PumpStageScope::BinaryOnly && !is_bin {
                continue;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                continue;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            let var = *base_lp.vars.get(col_id.slot())?;
            if t == b.lower() {
                obj_terms.push((var, mid_dist_w));
            } else if t == b.upper() {
                obj_terms.push((var, -mid_dist_w));
            }
        }
        append_blended_terms(
            costs,
            blend_share_ppm,
            base_lp.vars.iter().copied().zip(costs.iter().copied()),
            &mut obj_terms,
        );
        base_lp
            .lp
            .set_objective(raw::RawSense::Minimize, obj_terms)
            .ok()?;

        return base_lp
            .lp
            .solve_steered_primals(proj_pivots, frame.clock_mut(), cancel)
            .ok()?;
    }

    if base_lp.interior.is_none() {
        base_lp.interior = build_interior_pump_lp(problem, boxes, costs);
    }
    let interior_lp = base_lp.interior.as_mut()?;

    let mark = interior_lp.lp.mark();
    let mut obj_terms: Vec<(column::Id, i64)> = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
        if (dl == 0) != (ul == 0) {
            continue;
        }
        let t = target
            .get(col_id.slot())
            .copied()
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper());
        if t == b.lower() {
            obj_terms.push((col_id, mid_dist_w));
        } else if t == b.upper() {
            obj_terms.push((col_id, -mid_dist_w));
        } else if let Some(Some(pair)) = interior_lp.interior_pairs.get(col_id.slot()).copied() {
            if matches!(
                interior_lp
                    .lp
                    .tighten(pair.target_col, domain::Side::Lower, t),
                Ok(solver::Tightened::Empty) | Err(_)
            ) || matches!(
                interior_lp
                    .lp
                    .tighten(pair.target_col, domain::Side::Upper, t),
                Ok(solver::Tightened::Empty) | Err(_)
            ) {
                let _ = interior_lp.lp.undo(mark);
                return None;
            }
            obj_terms.push((pair.dist_col, mid_dist_w));
        }
    }

    append_blended_terms(
        costs,
        blend_share_ppm,
        problem
            .columns()
            .iter()
            .map(|(col_id, _)| (col_id, costs.get(col_id.slot()).copied().unwrap_or(0))),
        &mut obj_terms,
    );
    let obj_terms = normalize_objective_terms(obj_terms);
    if interior_lp
        .lp
        .replace_objective(&obj_terms, frame.clock_mut())
        .is_err()
    {
        let _ = interior_lp.lp.undo(mark);
        return None;
    }

    let mut primals = interior_lp
        .lp
        .solve_steered_primals(
            solver::PivotLimit::new(proj_pivots),
            frame.clock_mut(),
            cancel,
        )
        .ok()
        .flatten();
    let _ = interior_lp.lp.undo(mark);
    if let Some(ref mut vals) = primals {
        vals.truncate(interior_lp.num_orig_cols);
    }

    primals
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, row};

    #[test]
    fn blended_weights_normalize_extreme_costs_and_free_endpoints() {
        let extreme_costs = [0_i64, 1_000_000_000_000_i64, -500_000_000_000_i64];
        let (dist_w, obj_peak, max_abs) = super::blended_weights(&extreme_costs, 500_000);
        assert_eq!(dist_w, 500);
        assert_eq!(obj_peak, 500);
        assert_eq!(max_abs, 1_000_000_000_000);
        assert_eq!(
            super::normalized_blended_coeff(1_000_000_000_000_i64, obj_peak, max_abs),
            Some(500)
        );
        assert_eq!(
            super::normalized_blended_coeff(-500_000_000_000_i64, obj_peak, max_abs),
            Some(-250)
        );

        let free_col = column::Column::sided(
            column::Side::Free,
            column::Side::Free,
            column::Integrality::Continuous,
        )
        .unwrap();
        assert_eq!(
            super::resolved_col_endpoints(&free_col, Some(domain::Bounds::new(-100, 100).unwrap())),
            (
                domain::Endpoint::Finite(-100),
                domain::Endpoint::Finite(100)
            )
        );
        assert_eq!(
            super::resolved_col_endpoints(&free_col, None),
            (domain::Endpoint::Free, domain::Endpoint::Free)
        );
    }

    #[test]
    fn primals_satisfy_rows_rejects_violated_iterate() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            5,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let problem = b.build();

        assert!(super::primals_satisfy_rows(&problem, &[1.0, 4.0]));
        assert!(!super::primals_satisfy_rows(&problem, &[1.0, 3.0]));
    }
}
