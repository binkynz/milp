//! Tableau row activity reading and variable bound shift selection for Gomory separation.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::row_origin;
use milp_core::space::validity;
use milp_lp::basis;
use milp_lp::node::cuts as lp_cuts;
use milp_lp::structure::{self, tables};

use crate::separate::gomory;
use crate::{cut, separate, settings};

const VUB_ROOM_TOL: f64 = 1e-6;

#[derive(Clone, Debug)]
pub(super) struct VubSubstitution {
    pub(super) col: model_col::Id,
    pub(super) vub: tables::VubEntry,
    pub(super) row_premises: Vec<(cut::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

#[derive(Clone, Debug)]
pub(super) enum VarShift {
    Bound(separate::Shift),
    Vub(VubSubstitution),
}

#[derive(Clone, Copy)]
pub(super) struct TableauStatuses<'a> {
    pub(super) active_cuts: &'a BTreeMap<row_origin::RowRef, lp_cuts::ActiveCut>,
    pub(super) col_statuses: &'a [Option<basis::VarBasisStatus>],
    pub(super) row_statuses: &'a [Option<basis::VarBasisStatus>],
    pub(super) cut_statuses: &'a BTreeMap<row_origin::RowRef, basis::VarBasisStatus>,
}

#[derive(Clone, Debug)]
pub(super) struct RowActivityInfo {
    pub(super) terms: Vec<(model_col::Id, i64)>,
    pub(super) integrality: model_col::Integrality,
    pub(super) divisor: i64,
    pub(super) exact_lower: Option<i64>,
    pub(super) exact_upper: Option<i64>,
    pub(super) validity: validity::Validity,
}

fn eval_linear_activity(terms: &[(model_col::Id, i64)], point: &[f64]) -> f64 {
    terms
        .iter()
        .map(|&(c, v)| (v as f64) * point.get(c.slot()).copied().unwrap_or(0.0))
        .sum()
}

pub(super) fn read_row_activity(
    ctx: &gomory::GomoryContext<'_>,
    origin: lp_cuts::NodeRowOrigin,
) -> Option<RowActivityInfo> {
    match origin {
        lp_cuts::NodeRowOrigin::Problem(row_id) => {
            let row_def = ctx.env.model.problem.rows().get(row_id)?;
            let row_validity = match row_def.origin() {
                model_row::Origin::Model(_) => ctx.env.model.problem.validity(),
                model_row::Origin::Level(lvl) => {
                    let view = model_level::View::new(lvl, model_level::Position::Earlier);
                    if ctx.env.scope.level > lvl {
                        view.after()
                    } else {
                        model_level::View::new(ctx.env.scope.level, model_level::Position::Last)
                            .at_cutoff()
                    }
                }
            };
            if !structure::is_valid_at(row_validity, ctx.env.scope.level, ctx.env.scope.lineage) {
                return None;
            }
            let (exact_lower, exact_upper) = if ctx.env.control.settings.gomory.fractions.scope
                == settings::GomoryScope::Level
                && (ctx.env.scope.validity.region() != validity::Region::Global
                    || ctx.env.scope.lineage.is_some())
                && matches!(row_def.origin(), model_row::Origin::Model(_))
            {
                let (lo, hi) = row_def.bounds();
                (
                    lo.filter(|&v| domain::Bounds::admits(i128::from(v))),
                    hi.filter(|&v| domain::Bounds::admits(i128::from(v))),
                )
            } else {
                let sides = ctx.env.relaxation.row_sides.get(row_id.slot())?;
                (sides.exact_lower(), sides.exact_upper())
            };
            let terms = row_def.terms().to_vec();
            let all_int = !terms.is_empty()
                && terms.iter().all(|&(c, _)| {
                    ctx.env
                        .model
                        .problem
                        .columns()
                        .get(c)
                        .is_some_and(|col| col.integrality() == model_col::Integrality::Integer)
                });
            if let (Some(lo), Some(hi)) = (exact_lower, exact_upper)
                && lo > hi
            {
                return None;
            }

            Some(RowActivityInfo {
                terms,
                integrality: if all_int {
                    model_col::Integrality::Integer
                } else {
                    model_col::Integrality::Continuous
                },
                divisor: 1,
                exact_lower,
                exact_upper,
                validity: row_validity,
            })
        }
        lp_cuts::NodeRowOrigin::Cut(rref) => {
            let ac = ctx.statuses.active_cuts.get(&rref)?;
            Some(RowActivityInfo {
                terms: ac.terms.clone(),
                integrality: model_col::Integrality::Continuous,
                divisor: 1,
                exact_lower: None,
                exact_upper: Some(ac.upper),
                validity: ac.validity,
            })
        }
        lp_cuts::NodeRowOrigin::Unmapped | _ => None,
    }
}

pub(super) fn determine_var_shift(
    ctx: &gomory::GomoryContext<'_>,
    activities: &BTreeMap<lp_cuts::NodeRowOrigin, RowActivityInfo>,
    var: gomory::TableauVar,
    cand_var: gomory::TableauVar,
    bound_limit: i128,
) -> Option<VarShift> {
    let bound_shift = determine_bound_shift(ctx, activities, var, bound_limit);
    if let gomory::TableauVar::Column(col) = var
        && let Some(vub_sub) = try_vub_substitution(ctx, col, cand_var, bound_shift, bound_limit)
    {
        return Some(VarShift::Vub(vub_sub));
    }

    bound_shift.map(VarShift::Bound)
}

pub(super) fn determine_bound_shift(
    ctx: &gomory::GomoryContext<'_>,
    activities: &BTreeMap<lp_cuts::NodeRowOrigin, RowActivityInfo>,
    var: gomory::TableauVar,
    bound_limit: i128,
) -> Option<separate::Shift> {
    let (status, exact_lo, exact_hi, val) = match var {
        gomory::TableauVar::Column(col) => {
            let (lo, hi) = if is_isolated_level_scope(ctx) {
                let col_def = ctx.env.model.problem.columns().get(col)?;
                (
                    col_def
                        .lower()
                        .finite()
                        .filter(|&v| domain::Bounds::admits(i128::from(v))),
                    col_def
                        .upper()
                        .finite()
                        .filter(|&v| domain::Bounds::admits(i128::from(v))),
                )
            } else {
                let sides = ctx.env.relaxation.col_sides.get(col.slot())?;
                (sides.exact_lower(), sides.exact_upper())
            };
            let st = ctx.statuses.col_statuses.get(col.slot()).copied().flatten();
            let x = ctx
                .env
                .relaxation
                .point
                .get(col.slot())
                .copied()
                .unwrap_or(0.0);
            (st, lo, hi, x)
        }
        gomory::TableauVar::ProblemRow(row_id) => {
            let act = activities.get(&lp_cuts::NodeRowOrigin::Problem(row_id))?;
            let st = ctx
                .statuses
                .row_statuses
                .get(row_id.slot())
                .copied()
                .flatten();
            let raw_act = eval_linear_activity(&act.terms, ctx.env.relaxation.point);
            (
                st,
                act.exact_lower,
                act.exact_upper,
                raw_act / (act.divisor as f64),
            )
        }
        gomory::TableauVar::CutRow(rref) => {
            let act = activities.get(&lp_cuts::NodeRowOrigin::Cut(rref))?;
            let st = ctx.statuses.cut_statuses.get(&rref).copied();
            let raw_act = eval_linear_activity(&act.terms, ctx.env.relaxation.point);
            (st, None, act.exact_upper, raw_act)
        }
    };

    let usable_lo = exact_lo.filter(|&lo| i128::from(lo).abs() < bound_limit);
    let usable_hi = exact_hi.filter(|&hi| i128::from(hi).abs() < bound_limit);

    match status {
        Some(basis::VarBasisStatus::Lower) => usable_lo.map(separate::Shift::Lower),
        Some(basis::VarBasisStatus::Upper) => usable_hi.map(separate::Shift::Upper),
        _ => match (usable_lo, usable_hi) {
            (Some(lo), Some(hi)) => Some(separate::Shift::nearer(lo, hi, val)),
            (Some(lo), None) => Some(separate::Shift::Lower(lo)),
            (None, Some(hi)) => Some(separate::Shift::Upper(hi)),
            (None, None) => None,
        },
    }
}

fn is_isolated_level_scope(ctx: &gomory::GomoryContext<'_>) -> bool {
    ctx.env.control.settings.gomory.fractions.scope == settings::GomoryScope::Level
        && (ctx.env.scope.validity.region() != validity::Region::Global
            || ctx.env.scope.lineage.is_some())
}

fn try_vub_substitution(
    ctx: &gomory::GomoryContext<'_>,
    col: model_col::Id,
    cand_var: gomory::TableauVar,
    bound_shift: Option<separate::Shift>,
    bound_limit: i128,
) -> Option<VubSubstitution> {
    let col_def = ctx.env.model.problem.columns().get(col)?;
    if col_def.integrality() != model_col::Integrality::Continuous {
        return None;
    }

    let is_level_scope =
        ctx.env.control.settings.gomory.fractions.scope == settings::GomoryScope::Level;
    let isolate_level = is_isolated_level_scope(ctx);
    let vub_lineage = if is_level_scope {
        None
    } else {
        ctx.env.scope.lineage
    };

    let vub = *ctx
        .env
        .model
        .structure
        .vubs
        .of(col, ctx.env.scope.level, vub_lineage)?;
    if vub.variable != col || vub.binary == col || vub.factor == 0 {
        return None;
    }
    let factor_abs = vub.factor.checked_abs()?;
    let offset_abs = vub.offset.checked_abs()?;
    if factor_abs >= bound_limit || offset_abs >= bound_limit {
        return None;
    }
    if is_level_scope && vub.validity.region() != validity::Region::Global {
        return None;
    }
    if !structure::is_valid_at(vub.validity, ctx.env.scope.level, vub_lineage) {
        return None;
    }
    if bound_shift.is_some() && gomory::TableauVar::Column(vub.binary) == cand_var {
        return None;
    }

    let is_bin = if isolate_level {
        separate::is_global_binary_column(ctx.env.model.problem, vub.binary)
    } else {
        separate::is_binary_column(
            ctx.env.model.problem,
            ctx.env.relaxation.col_sides,
            vub.binary,
        )
    };
    if !is_bin {
        return None;
    }

    let x_val = ctx
        .env
        .relaxation
        .point
        .get(col.slot())
        .copied()
        .unwrap_or(0.0);
    let y_val = ctx
        .env
        .relaxation
        .point
        .get(vub.binary.slot())
        .copied()
        .unwrap_or(0.0);
    let room = (vub.factor as f64) * y_val + (vub.offset as f64) - x_val;
    if !room.is_finite() || room < -VUB_ROOM_TOL {
        return None;
    }
    let bound_room = match bound_shift {
        Some(separate::Shift::Lower(lo)) => (x_val - (lo as f64)).max(0.0),
        Some(separate::Shift::Upper(hi)) => ((hi as f64) - x_val).max(0.0),
        None => f64::INFINITY,
    };
    if room >= bound_room {
        return None;
    }

    let mut validity = vub.validity;
    let mut row_premises = Vec::new();
    if let Some((vub_rows, row_val)) =
        separate::find_vub_row_premise_with_scope(ctx.env, &[], vub, !isolate_level)
    {
        if is_level_scope && row_val.region() != validity::Region::Global {
            return None;
        }
        validity = separate::join_validity(validity, row_val, vub_lineage)?;
        row_premises = vub_rows;
    }

    let mut col_premises = Vec::new();
    if !separate::is_global_binary_column(ctx.env.model.problem, vub.binary) {
        if isolate_level {
            return None;
        }
        separate::push_local_binary_premises(
            ctx.env.model.problem,
            vub.binary,
            false,
            factor_abs,
            &mut col_premises,
        );
    }

    Some(VubSubstitution {
        col,
        vub,
        row_premises,
        col_premises,
        validity,
    })
}
