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

use crate::primal;

const INITIAL_LP_PIVOT_CAP: u32 = 5_000;
const COMPLETION_LP_PIVOT_CAP: u32 = 1_000;
const PROJECTION_LP_PIVOT_CAP: u32 = 2_000;
const BLENDED_DIST_WEIGHT: i64 = 1_000;
const UNBLENDED_DIST_WEIGHT: i64 = 1;
const BLEND_PPM_PER_WEIGHT: u64 = 1_000;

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
    pub(super) scope: PumpStageScope,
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
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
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
        .solve_with_cancel(INITIAL_LP_PIVOT_CAP, frame.clock_mut(), cancel)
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

fn build_base_pump_builder(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
) -> Option<(builder::Builder, Vec<column::Id>, u32)> {
    let mut built = builder::Builder::new();
    let num_orig_cols = problem.columns().len();
    let mut orig_cols = Vec::with_capacity(num_orig_cols);
    for (col_id, col_def) in problem.columns().iter() {
        let (lo_side, hi_side) = if let Some(b) = boxes.get(col_id.slot()).copied() {
            let lo = match col_def.lower() {
                column::Side::Finite(l) => column::Side::Finite(l.max(b.lower())),
                column::Side::Free => {
                    if b.lower() > -domain::BOUND_LIMIT {
                        column::Side::Finite(b.lower())
                    } else {
                        column::Side::Free
                    }
                }
            };
            let hi = match col_def.upper() {
                column::Side::Finite(u) => column::Side::Finite(u.min(b.upper())),
                column::Side::Free => {
                    if b.upper() < domain::BOUND_LIMIT {
                        column::Side::Finite(b.upper())
                    } else {
                        column::Side::Free
                    }
                }
            };
            (lo, hi)
        } else {
            (col_def.lower(), col_def.upper())
        };
        let col = column::Column::sided(lo_side, hi_side, column::Integrality::Continuous).ok()?;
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
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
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
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let Some(base_lp) = base.as_mut() else {
        return true;
    };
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
            .solve_steered_primals(COMPLETION_LP_PIVOT_CAP, frame.clock_mut(), cancel)
            .ok()
            .flatten()
            .is_some();
    let _ = base_lp.lp.undo(mark);

    ok
}

fn append_blended_var_terms(
    vars: &[solver::Var],
    costs: &[i64],
    blend_share_ppm: u64,
    obj_terms: &mut Vec<(solver::Var, i64)>,
) {
    if blend_share_ppm == 0 {
        return;
    }
    let obj_scale = i64::try_from(blend_share_ppm / BLEND_PPM_PER_WEIGHT).unwrap_or(0);
    if obj_scale <= 0 {
        return;
    }
    for (idx, &v) in vars.iter().enumerate() {
        let c = costs.get(idx).copied().unwrap_or(0);
        if c != 0
            && let Some(sc) = c.checked_mul(obj_scale)
        {
            obj_terms.push((v, sc));
        }
    }
}

fn append_blended_objective_terms(
    problem: &problem::MipProblem,
    costs: &[i64],
    blend_share_ppm: u64,
    dist_w: i64,
    obj_terms: &mut Vec<(column::Id, i64)>,
) {
    if blend_share_ppm == 0 {
        return;
    }
    let raw_scale = i64::try_from(blend_share_ppm / BLEND_PPM_PER_WEIGHT).unwrap_or(0);
    if raw_scale <= 0 {
        return;
    }
    let max_abs_cost = costs.iter().map(|c| c.saturating_abs()).max().unwrap_or(0);
    if max_abs_cost == 0 {
        return;
    }
    let room = domain::Coefficient::LIMIT.saturating_sub(dist_w);
    let obj_scale = raw_scale.min(room / max_abs_cost);
    if obj_scale <= 0 {
        return;
    }
    for (col_id, _) in problem.columns().iter() {
        let c = costs.get(col_id.slot()).copied().unwrap_or(0);
        if c != 0
            && let Some(sc) = c.checked_mul(obj_scale)
        {
            obj_terms.push((col_id, sc));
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
    let dist_w = if blend_share_ppm > 0 {
        BLENDED_DIST_WEIGHT
    } else {
        UNBLENDED_DIST_WEIGHT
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
                obj_terms.push((var, dist_w));
            } else if t == b.upper() {
                obj_terms.push((var, -dist_w));
            }
        }
        append_blended_var_terms(&base_lp.vars, costs, blend_share_ppm, &mut obj_terms);
        base_lp
            .lp
            .set_objective(raw::RawSense::Minimize, obj_terms)
            .ok()?;

        return base_lp
            .lp
            .solve_steered_primals(PROJECTION_LP_PIVOT_CAP, frame.clock_mut(), cancel)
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
            obj_terms.push((col_id, dist_w));
        } else if t == b.upper() {
            obj_terms.push((col_id, -dist_w));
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
            obj_terms.push((pair.dist_col, dist_w));
        }
    }

    append_blended_objective_terms(problem, costs, blend_share_ppm, dist_w, &mut obj_terms);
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
            solver::PivotLimit::new(PROJECTION_LP_PIVOT_CAP),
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
