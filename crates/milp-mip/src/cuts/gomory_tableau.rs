//! Tableau row activity reconstruction and exact shift/VUB selection for Gomory cuts.
//!
//! Maps simplex tableau logicals and basis statuses back to exact MIP problem constraints,
//! active cuts, and column bound authorities without leaking internal simplex state outside
//! cutting-plane separation.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::row_origin;
use milp_core::space::validity;

use crate::cuts::{cut, exact, separate, settings};
use crate::kernel::structure;
use crate::lp_bridge::basis;

/// Resolved tableau origin identifying either a canonical MIP constraint or an active pool cut.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableauRowOrigin {
    /// Canonical model constraint (`Linear` or `Cardinality`).
    Problem(constraint::Id),
    /// Active pool cutting plane.
    Cut(row_origin::RowRef),
}

/// Basic variable identity read from a simplex tableau row header.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableauVar {
    /// Original structural MIP column.
    Column(column::Id),
    /// Slack/surplus logical associated with an original integer problem constraint.
    ProblemRow(constraint::Id),
    /// Slack logical associated with an active cut row.
    CutRow(row_origin::RowRef),
}

pub(crate) struct RowActivityInfo {
    pub(crate) terms: Vec<(column::Id, i64)>,
    pub(crate) divisor: i64,
    pub(crate) integrality: column::Integrality,
    pub(crate) exact_lower: Option<i64>,
    pub(crate) exact_upper: Option<i64>,
    pub(crate) validity: validity::Validity,
}

#[derive(Clone, Copy)]
pub(crate) struct TableauStatuses<'a> {
    pub(crate) active_cuts: &'a BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'a>>,
    pub(crate) col_statuses: &'a [Option<basis::BasisStatus>],
    pub(crate) row_statuses: &'a [Option<basis::BasisStatus>],
    pub(crate) cut_statuses: &'a BTreeMap<row_origin::RowRef, basis::BasisStatus>,
}

pub(crate) struct GomoryLimits {
    pub(crate) away_rhs: f64,
    pub(crate) min_eff: f64,
    pub(crate) max_support: usize,
    pub(crate) max_range: u128,
}

pub(crate) struct GomoryContext<'a> {
    pub(crate) env: &'a separate::SeparationEnv<'a>,
    pub(crate) statuses: TableauStatuses<'a>,
    pub(crate) limits: GomoryLimits,
}

pub(crate) struct VubSubstitution {
    pub(crate) col: column::Id,
    pub(crate) vub: structure::VubEntry,
    pub(crate) validity: validity::Validity,
    pub(crate) row_premises: Vec<(cut::RowPremise, i128)>,
    pub(crate) col_premises: Vec<(cut::ColumnPremise, i128)>,
}

pub(crate) enum VarShift {
    Bound(exact::Shift),
    Vub(VubSubstitution),
}

pub(crate) fn read_row_activity(
    ctx: &GomoryContext<'_>,
    origin: TableauRowOrigin,
) -> Option<RowActivityInfo> {
    let scope = ctx.env.control.settings.gomory.scope;
    match origin {
        TableauRowOrigin::Problem(cid) => {
            let con = ctx.env.model.problem.constraints().get(cid)?;
            let terms: Vec<(column::Id, i64)> = match con.kind() {
                constraint::ConstraintKind::Linear(lin) => lin.terms().to_vec(),
                constraint::ConstraintKind::Cardinality(card) => {
                    card.columns().iter().map(|&c| (c, 1_i64)).collect()
                }
                _ => return None,
            };
            if terms.is_empty() {
                return None;
            }
            let all_int = terms.iter().all(|&(c, _)| {
                ctx.env
                    .model
                    .problem
                    .columns()
                    .get(c)
                    .is_some_and(|col| col.integrality() == column::Integrality::Integer)
            });
            let integrality = if all_int {
                column::Integrality::Integer
            } else {
                column::Integrality::Continuous
            };
            let divisor = 1_i64;

            let (orig_lo, orig_hi) = match con.kind() {
                constraint::ConstraintKind::Linear(lin) => lin.range().bounds(),
                constraint::ConstraintKind::Cardinality(card) => card.range().bounds(),
                _ => (None, None),
            };
            let sides = if scope == settings::GomoryScope::Level {
                exact::BoundSides::new(
                    domain::Bounds::new(
                        orig_lo.unwrap_or(-domain::BOUND_LIMIT),
                        orig_hi.unwrap_or(domain::BOUND_LIMIT),
                    )
                    .ok()?,
                    if orig_lo.is_some() {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    },
                    if orig_hi.is_some() {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    },
                )
            } else {
                *ctx.env.relaxation.row_sides.get(cid.slot())?
            };

            Some(RowActivityInfo {
                terms,
                divisor,
                integrality,
                exact_lower: sides.exact_lower(),
                exact_upper: sides.exact_upper(),
                validity: ctx.env.model.problem.validity(),
            })
        }
        TableauRowOrigin::Cut(rref) => {
            let ac = ctx.statuses.active_cuts.get(&rref)?;
            let cut_obj = ac.cut?;
            Some(RowActivityInfo {
                terms: cut_obj.terms().to_vec(),
                divisor: 1,
                integrality: column::Integrality::Continuous,
                exact_lower: None,
                exact_upper: Some(cut_obj.upper()),
                validity: ac.validity,
            })
        }
    }
}

pub(crate) fn determine_var_shift(
    ctx: &GomoryContext<'_>,
    activities: &BTreeMap<TableauRowOrigin, RowActivityInfo>,
    var: TableauVar,
    cand_var: TableauVar,
    bound_limit: i64,
) -> Option<VarShift> {
    if var != cand_var
        && let TableauVar::Column(col) = var
        && let Some(cdef) = ctx.env.model.problem.columns().get(col)
        && cdef.integrality() == column::Integrality::Continuous
    {
        let sides = column_bound_sides(ctx, col)?;
        let val = ctx
            .env
            .relaxation
            .point
            .get(col.slot())
            .copied()
            .unwrap_or(0.0);
        if let Some(sub) = find_vub_substitution(ctx, col, sides, val) {
            return Some(VarShift::Vub(sub));
        }
    }

    determine_bound_shift(ctx, activities, var, bound_limit).map(VarShift::Bound)
}

pub(crate) fn determine_bound_shift(
    ctx: &GomoryContext<'_>,
    activities: &BTreeMap<TableauRowOrigin, RowActivityInfo>,
    var: TableauVar,
    bound_limit: i64,
) -> Option<exact::Shift> {
    match var {
        TableauVar::Column(col) => {
            let sides = column_bound_sides(ctx, col)?;
            let lo = sides.exact_lower().filter(|&v| v.abs() <= bound_limit);
            let hi = sides.exact_upper().filter(|&v| v.abs() <= bound_limit);
            let status = ctx.statuses.col_statuses.get(col.slot()).copied().flatten();
            let val = ctx
                .env
                .relaxation
                .point
                .get(col.slot())
                .copied()
                .unwrap_or(0.0);
            pick_shift(lo, hi, status, val)
        }
        TableauVar::ProblemRow(cid) => {
            let act = activities.get(&TableauRowOrigin::Problem(cid))?;
            let lo = act
                .exact_lower
                .filter(|&v| i128::from(v).rem_euclid(i128::from(act.divisor)) == 0)
                .map(|v| v / act.divisor)
                .filter(|&v| v.abs() <= bound_limit);
            let hi = act
                .exact_upper
                .filter(|&v| i128::from(v).rem_euclid(i128::from(act.divisor)) == 0)
                .map(|v| v / act.divisor)
                .filter(|&v| v.abs() <= bound_limit);
            let status = ctx.statuses.row_statuses.get(cid.slot()).copied().flatten();
            let act_val: f64 = act
                .terms
                .iter()
                .map(|&(c, coeff)| {
                    (coeff as f64)
                        * ctx
                            .env
                            .relaxation
                            .point
                            .get(c.slot())
                            .copied()
                            .unwrap_or(0.0)
                })
                .sum();
            pick_shift(lo, hi, status, act_val / (act.divisor as f64))
        }
        TableauVar::CutRow(rref) => {
            let act = activities.get(&TableauRowOrigin::Cut(rref))?;
            let hi = act.exact_upper.filter(|&v| v.abs() <= bound_limit)?;
            match ctx.statuses.cut_statuses.get(&rref).copied() {
                Some(basis::BasisStatus::Upper) | None => Some(exact::Shift::Upper(hi)),
                Some(_) => None,
            }
        }
    }
}

fn pick_shift(
    lo: Option<i64>,
    hi: Option<i64>,
    status: Option<basis::BasisStatus>,
    val: f64,
) -> Option<exact::Shift> {
    match status {
        Some(basis::BasisStatus::Lower) => lo
            .map(exact::Shift::Lower)
            .or_else(|| hi.map(exact::Shift::Upper)),
        Some(basis::BasisStatus::Upper) => hi
            .map(exact::Shift::Upper)
            .or_else(|| lo.map(exact::Shift::Lower)),
        _ => match (lo, hi) {
            (Some(l), Some(u)) => Some(exact::Shift::nearer(l, u, val)),
            (Some(l), None) => Some(exact::Shift::Lower(l)),
            (None, Some(u)) => Some(exact::Shift::Upper(u)),
            (None, None) => None,
        },
    }
}

fn column_bound_sides(ctx: &GomoryContext<'_>, col: column::Id) -> Option<exact::BoundSides> {
    if ctx.env.control.settings.gomory.scope == settings::GomoryScope::Level {
        let cdef = ctx.env.model.problem.columns().get(col)?;
        Some(exact::BoundSides::from_column(cdef))
    } else {
        ctx.env.relaxation.col_sides.get(col.slot()).copied()
    }
}

fn find_vub_substitution(
    ctx: &GomoryContext<'_>,
    col: column::Id,
    sides: exact::BoundSides,
    val: f64,
) -> Option<VubSubstitution> {
    let scope = ctx.env.control.settings.gomory.scope;
    let effective_lineage = if scope == settings::GomoryScope::Level {
        None
    } else {
        ctx.env.scope.lineage
    };

    for vub in ctx.env.model.structure.vubs.entries_of(col) {
        if scope == settings::GomoryScope::Level
            && vub.validity.region() != validity::Region::Global
        {
            continue;
        }
        if !structure::is_valid_at(vub.validity, ctx.env.scope.level, effective_lineage) {
            continue;
        }
        if vub.factor <= 0 {
            continue;
        }
        let bin_valid = if scope == settings::GomoryScope::Level {
            separate::is_global_binary_column(ctx.env.model.problem, vub.binary)
        } else {
            separate::is_binary_column(
                ctx.env.model.problem,
                ctx.env.relaxation.col_sides,
                vub.binary,
            )
        };
        if !bin_valid {
            continue;
        }
        let y_val = ctx
            .env
            .relaxation
            .point
            .get(vub.binary.slot())
            .copied()
            .unwrap_or(0.0);
        let room = (vub.factor as f64) * y_val + (vub.offset as f64) - val;
        let bound_room = match (sides.exact_lower(), sides.exact_upper()) {
            (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
            (Some(lo), None) => val - (lo as f64),
            (None, Some(hi)) => (hi as f64) - val,
            (None, None) => f64::INFINITY,
        };
        if room < -1e-6 || room >= bound_room {
            continue;
        }
        let Some((row_premises, row_val)) = separate::find_vub_row_premise(ctx.env, &[], *vub)
        else {
            continue;
        };
        let Some(validity) = separate::join_validity(vub.validity, row_val, effective_lineage)
        else {
            continue;
        };
        let mut col_premises = Vec::new();
        if scope == settings::GomoryScope::Node
            && !separate::is_global_binary_column(ctx.env.model.problem, vub.binary)
        {
            separate::push_local_binary_premises(
                ctx.env.model.problem,
                vub.binary,
                false,
                vub.factor.abs(),
                &mut col_premises,
            );
        }

        return Some(VubSubstitution {
            col,
            vub: *vub,
            validity,
            row_premises,
            col_premises,
        });
    }

    None
}
