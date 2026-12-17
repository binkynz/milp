//! Tableau row activity reconstruction and exact shift/VUB selection for Gomory cuts.
//!
//! Maps simplex tableau logicals and basis statuses back to exact MIP problem constraints,
//! active cuts, and column bound authorities without leaking internal simplex state outside
//! cutting-plane separation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum VarBoundKind {
    Vub,
    Vlb,
}

pub(crate) struct VubSubstitution {
    pub(crate) col: column::Id,
    pub(crate) kind: VarBoundKind,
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
        let vub_sub = find_vub_substitution(
            ctx,
            col,
            cand_var,
            sides,
            val,
            bound_limit,
            VarBoundKind::Vub,
        );
        let vlb_sub = find_vub_substitution(
            ctx,
            col,
            cand_var,
            sides,
            val,
            bound_limit,
            VarBoundKind::Vlb,
        );
        match (vub_sub, vlb_sub) {
            (Some((vub, vub_room)), Some((vlb, vlb_room))) => {
                let chosen = if vlb_room.max(0.0).total_cmp(&vub_room.max(0.0)) == Ordering::Less {
                    vlb
                } else {
                    vub
                };
                return Some(VarShift::Vub(chosen));
            }
            (Some((vub, _)), None) => return Some(VarShift::Vub(vub)),
            (None, Some((vlb, _))) => return Some(VarShift::Vub(vlb)),
            (None, None) => {}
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
            let _ = ctx.statuses.cut_statuses.get(&rref);
            Some(exact::Shift::Upper(hi))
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

fn ranked_vlbs_of_col<'a>(
    vlbs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    let entries = vlbs.entries_of(col);
    if entries.is_empty() {
        return Vec::new();
    }
    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
    let mut ranked: Vec<(
        u8,
        f64,
        column::Id,
        u128,
        i128,
        usize,
        &'a structure::VubEntry,
    )> = entries
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
        })
        .map(|(idx, v)| {
            let y_val = point.get(v.binary.slot()).copied().unwrap_or(0.0);
            let slack = x_val - ((v.factor as f64) * y_val + (v.offset as f64));
            let (tier, key_slack) = if !slack.is_finite() {
                (2_u8, f64::INFINITY)
            } else if slack < -1e-6 {
                (1_u8, -slack)
            } else {
                (0_u8, slack.max(0.0))
            };
            (
                tier,
                key_slack,
                v.binary,
                v.factor.unsigned_abs(),
                v.offset,
                idx,
                v,
            )
        })
        .collect();

    ranked.sort_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
            .then_with(|| l.5.cmp(&r.5))
    });

    ranked.into_iter().map(|entry| entry.6).collect()
}

fn find_vub_substitution(
    ctx: &GomoryContext<'_>,
    col: column::Id,
    cand_var: TableauVar,
    sides: exact::BoundSides,
    val: f64,
    bound_limit: i64,
    kind: VarBoundKind,
) -> Option<(VubSubstitution, f64)> {
    let scope = ctx.env.control.settings.gomory.scope;
    let effective_lineage = if scope == settings::GomoryScope::Level {
        None
    } else {
        ctx.env.scope.lineage
    };
    let limit_i128 = i128::from(bound_limit);
    let bound_room = match (sides.exact_lower(), sides.exact_upper()) {
        (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
        (Some(lo), None) => val - (lo as f64),
        (None, Some(hi)) => (hi as f64) - val,
        (None, None) => f64::INFINITY,
    };

    let candidates = match kind {
        VarBoundKind::Vub => separate::ranked_vubs_of_col(
            ctx.env.vubs(),
            col,
            ctx.env.relaxation.point,
            ctx.env.scope.level,
            effective_lineage,
        ),
        VarBoundKind::Vlb => ranked_vlbs_of_col(
            ctx.env.vlbs()?,
            col,
            ctx.env.relaxation.point,
            ctx.env.scope.level,
            effective_lineage,
        ),
    };

    for entry in candidates {
        if scope == settings::GomoryScope::Level
            && entry.validity.region() != validity::Region::Global
        {
            continue;
        }
        if entry.variable != col || entry.binary == col || entry.factor == 0 {
            continue;
        }
        if TableauVar::Column(entry.binary) == cand_var {
            continue;
        }
        let (Some(factor_abs), Some(offset_abs)) =
            (entry.factor.checked_abs(), entry.offset.checked_abs())
        else {
            continue;
        };
        if factor_abs >= limit_i128 || offset_abs >= limit_i128 {
            continue;
        }
        let bin_valid = if scope == settings::GomoryScope::Level {
            separate::is_global_binary_column(ctx.env.model.problem, entry.binary)
        } else {
            separate::is_binary_column(
                ctx.env.model.problem,
                ctx.env.relaxation.col_sides,
                entry.binary,
            )
        };
        if !bin_valid {
            continue;
        }
        let y_val = ctx
            .env
            .relaxation
            .point
            .get(entry.binary.slot())
            .copied()
            .unwrap_or(0.0);
        // Works uniformly for both `factor > 0` and complemented `factor < 0` (`y_comp = 1 - y`).
        let bound_val = (entry.factor as f64) * y_val + (entry.offset as f64);
        let room = match kind {
            VarBoundKind::Vub => bound_val - val,
            VarBoundKind::Vlb => val - bound_val,
        };
        if !room.is_finite() || room < -1e-6 || room >= bound_room {
            continue;
        }
        if kind == VarBoundKind::Vlb && room.max(0.0) >= bound_room {
            continue;
        }
        let premise = match kind {
            VarBoundKind::Vub => separate::find_vub_row_premise(ctx.env, &[], *entry),
            VarBoundKind::Vlb => ctx.env.derived_vlb_premise(*entry),
        };
        let (row_premises, row_val) = match premise {
            Some(found) => found,
            None if !ctx.env.is_certified_vipr() => (Vec::new(), entry.validity),
            None => continue,
        };
        if scope == settings::GomoryScope::Level && row_val.region() != validity::Region::Global {
            continue;
        }
        let Some(validity) = separate::join_validity(entry.validity, row_val, effective_lineage)
        else {
            continue;
        };
        let mut col_premises = Vec::new();
        if scope == settings::GomoryScope::Node
            && !separate::is_global_binary_column(ctx.env.model.problem, entry.binary)
        {
            separate::push_local_binary_premises(
                ctx.env.model.problem,
                entry.binary,
                entry.factor < 0,
                factor_abs,
                &mut col_premises,
            );
        }

        return Some((
            VubSubstitution {
                col,
                kind,
                vub: *entry,
                validity,
                row_premises,
                col_premises,
            },
            room,
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_core::{clock, domain};

    #[cfg(feature = "vipr")]
    use crate::cert::{basis as cert_basis, dag};
    use crate::cuts::{exact, gomory, gomory_tableau, separate};
    use crate::kernel::{model, structure};
    use crate::lp_bridge::basis;
    use crate::policy;

    #[test]
    fn gomory_tableau_supports_complemented_negative_factor_vub() {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        let z = b.add_integer(0, 10).expect("z");
        // Complemented VUB: x + 10*y <= 10  =>  x <= -10*y + 10 (factor = -10, offset = 10).
        b.add_linear_domain(
            vec![(x, 1), (y, 10)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub");
        // x + 2*z >= 5 => at y = 0.5, x = 5, z = 0: VUB slack is 0 while bound_room = 5.
        b.add_linear_domain(
            vec![(x, 1), (z, 2)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1), (z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = [0.5_f64, 5.0_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Lower),
        ];
        let cut = gomory::separate_explicit_row(
            &env,
            gomory_tableau::TableauVar::Column(y),
            &[
                (
                    gomory_tableau::TableauRowOrigin::Problem(constraint::Id::new(0)),
                    0.1,
                ),
                (
                    gomory_tableau::TableauRowOrigin::Problem(constraint::Id::new(1)),
                    -0.1,
                ),
            ],
            &col_statuses,
            &row_statuses,
            &[],
        );
        let cut = cut.expect("Gomory cut must accept complemented VUB (factor < 0)");
        assert!(cut.efficacy(&point) > 0.0);
    }

    #[test]
    fn cut_row_falls_through_to_upper_shift_on_basic_or_lower_status() {
        use std::collections::BTreeMap;

        use milp_core::row_origin;

        use crate::cuts::cut;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.0_f64, 1.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let cut_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        let proof = cut::CutProof::combined(
            prob.validity(),
            cut::CombinedProof::new(
                vec![(cut::RowPremise::problem(r0, domain::Side::Upper, 2, 5), 1)],
                Vec::new(),
                1,
                cut::RoundMode::Exact,
            ),
        );
        let cut_obj =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1), (x1, 1)], 2, proof).expect("cut");
        let mut active_cuts = BTreeMap::new();
        active_cuts.insert(
            cut_ref,
            separate::ActiveCutSnapshot::new(
                cut_ref,
                Some(&cut_obj),
                Some(cut_obj.proof()),
                prob.validity(),
            ),
        );
        let mut cut_statuses = BTreeMap::new();
        for status in [basis::BasisStatus::Basic, basis::BasisStatus::Lower] {
            cut_statuses.insert(cut_ref, status);
            let ctx = gomory_tableau::GomoryContext {
                env: &env,
                statuses: gomory_tableau::TableauStatuses {
                    active_cuts: &active_cuts,
                    col_statuses: &[],
                    row_statuses: &[],
                    cut_statuses: &cut_statuses,
                },
                limits: gomory_tableau::GomoryLimits {
                    away_rhs: 1e-2,
                    min_eff: 1e-6,
                    max_support: 100,
                    max_range: 1_000_000,
                },
            };
            let mut activities = BTreeMap::new();
            activities.insert(
                gomory_tableau::TableauRowOrigin::Cut(cut_ref),
                gomory_tableau::read_row_activity(
                    &ctx,
                    gomory_tableau::TableauRowOrigin::Cut(cut_ref),
                )
                .expect("activity"),
            );
            let shift = gomory_tableau::determine_bound_shift(
                &ctx,
                &activities,
                gomory_tableau::TableauVar::CutRow(cut_ref),
                1_000,
            );
            assert_eq!(shift, Some(exact::Shift::Upper(2)));
        }
    }

    #[test]
    fn gomory_derives_cut_for_scaled_bounds_above_2_to_30() {
        let mut b = builder::Builder::new();
        // Scaled integerized constraint with RHS = 2 * 10^10 + 1 (> 2^30, < 2^50).
        let huge_ub = 20_000_000_000_i64;
        let x0 = b.add_integer(0, huge_ub).expect("x0");
        let x1 = b.add_integer(0, huge_ub).expect("x1");
        let rhs = 20_000_000_001_i64;
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [10_000_000_000.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let cut = gomory::separate_explicit_row(
            &env,
            gomory_tableau::TableauVar::Column(x0),
            &[(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5)],
            &col_statuses,
            &row_statuses,
            &[],
        )
        .expect("Gomory cut must handle scaled RHS above 2^30");
        assert!(cut.efficacy(&point) > 0.0);
    }

    #[test]
    fn gomory_extended_precision_fallback_fires_at_root_only() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 100).expect("x0");
        let x1 = b.add_integer(0, 100).expect("x1");
        let y = b.add_integer(0, 100).expect("y");
        // Row 0 defines 2*x0 + 2*x1 <= 5 (needs multiplier 0.5 on x0, scaled down to 2e-5 relative
        // to Row 1's 1.0 multiplier). Row 1 has huge coefficients so 1.0*r1 + 2e-5*r0 cancels y
        // and leaves a clean violated GMI row on x0 when extended precision keeps the 2e-5 term.
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (y, 50_000)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        let r1 = b
            .add_linear_domain(
                vec![(y, 1)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r1");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64, 0.0_f64];
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Upper),
        ];
        // Ratio between r0 (2e-5) and r1 (-1.0) is 50_000 > default weight_range (10_000) and
        // 2e-5 < default min_weight (100 ppm = 1e-4), so the primary tight pass drops r0 (`own_coeff == 0`).
        let raw_rho = [
            (gomory_tableau::TableauRowOrigin::Problem(r0), 2e-5),
            (gomory_tableau::TableauRowOrigin::Problem(r1), -1.0),
        ];

        let root_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let root_cut = gomory::separate_explicit_row(
            &root_env,
            gomory_tableau::TableauVar::Column(x0),
            &raw_rho,
            &col_statuses,
            &row_statuses,
            &[],
        )
        .expect("global root scope must recover wide-range Gomory cut via extended fallback");
        assert!(root_cut.efficacy(&point) > 0.0);

        let local_val = validity::Validity::below(space_node::NodeId::new(0, 7));
        let local_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(local_val, objective::LevelId::new(0)),
        );
        let local_cut = gomory::separate_explicit_row(
            &local_env,
            gomory_tableau::TableauVar::Column(x0),
            &raw_rho,
            &col_statuses,
            &row_statuses,
            &[],
        );
        assert!(
            local_cut.is_none(),
            "local tree-node scope must keep tight conditioning without extended fallback"
        );
    }

    #[test]
    fn scale_aware_rho_preserves_high_scale_rows_across_ladder() {
        for &scale in &[1_i64, 10_000_i64, 100_000_000_i64] {
            let mut b = builder::Builder::new();
            let x0 = b.add_integer(0, 10).expect("x0");
            let x1 = b.add_integer(0, 10).expect("x1");
            b.add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
            b.add_linear_domain(
                vec![(x0, scale), (x1, -scale)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r1");
            b.add_level(
                objective::Sense::Maximize,
                [(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides: Vec<_> = prob
                .columns()
                .iter()
                .map(|(_, c)| exact::BoundSides::from_column(c))
                .collect();
            let row_sides: Vec<_> = prob
                .constraints()
                .iter()
                .filter_map(|(_, c)| c.as_linear())
                .map(exact::BoundSides::from_linear_constraint)
                .collect();
            let point = [0.5_f64, 0.5_f64];
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            );
            let col_statuses = [
                Some(basis::BasisStatus::Basic),
                Some(basis::BasisStatus::Basic),
            ];
            let row_statuses = [
                Some(basis::BasisStatus::Upper),
                Some(basis::BasisStatus::Upper),
            ];
            let raw_rho = [
                (
                    gomory_tableau::TableauRowOrigin::Problem(constraint::Id::new(0)),
                    0.5,
                ),
                (
                    gomory_tableau::TableauRowOrigin::Problem(constraint::Id::new(1)),
                    0.5 / (scale as f64),
                ),
            ];
            let cut = gomory::separate_explicit_row(
                &env,
                gomory_tableau::TableauVar::Column(x0),
                &raw_rho,
                &col_statuses,
                &row_statuses,
                &[],
            )
            .expect("scale-aware rho must emit a GMI cut across ladder");
            assert!(cut.efficacy(&point) > 0.0);
            for feas in [[0_i128, 0_i128], [0_i128, 1_i128]] {
                let lhs: i128 = cut
                    .terms()
                    .iter()
                    .filter_map(|&(c, a)| feas.get(c.slot()).map(|&v| i128::from(a) * v))
                    .sum();
                assert!(
                    lhs <= i128::from(cut.upper()),
                    "cut must be valid at {feas:?}"
                );
            }
        }
    }

    #[test]
    fn gomory_tableau_vlb_substitution_ladder() {
        for &steering_free in &[true, false] {
            for &complemented in &[false, true] {
                for &scale in &[1_i64, 5_i64, 100_i64, 10_000_i64] {
                    // Part A: `rounded_s != 0` (`2*z - x <= 2`, `x >= VLB(y)`).
                    // At `y_active = 0`, `x = 1`, `z = 1.5` (VLB slack = 0).
                    {
                        let mut b = builder::Builder::new();
                        let y = b.add_binary().expect("y");
                        let x = if steering_free {
                            b.add_column(
                                column::Column::sided(
                                    column::Side::Free,
                                    column::Side::Free,
                                    column::Integrality::Continuous,
                                )
                                .expect("x"),
                            )
                            .expect("x col")
                        } else {
                            b.add_continuous(0, 1_000_000).expect("x")
                        };
                        let z = b.add_integer(-1_000_000, 1_000_000).expect("z");

                        let vlb_terms = if complemented {
                            // x >= scale*(1 - y) + 1 = -scale*y + (scale + 1) => x + scale*y >= scale + 1
                            vec![(x, 1), (y, scale)]
                        } else {
                            // x >= scale*y + 1 => x - scale*y >= 1
                            vec![(x, 1), (y, -scale)]
                        };
                        let vlb_rhs = if complemented { scale + 1 } else { 1 };
                        let r_vlb = b
                            .add_linear_domain(
                                vlb_terms,
                                domain::Range::AtLeast(vlb_rhs),
                                constraint::Origin::Model(constraint::Tag::new(0)),
                            )
                            .expect("vlb");
                        let r_main = b
                            .add_linear_domain(
                                vec![(z, 2), (x, -1)],
                                domain::Range::AtMost(2),
                                constraint::Origin::Model(constraint::Tag::new(1)),
                            )
                            .expect("main");
                        b.add_level(
                            objective::Sense::Maximize,
                            [(z, 1)],
                            0_i64,
                            objective::HoldRule::exact(),
                        )
                        .expect("obj");
                        let prob = b.build().expect("prob");
                        let st = structure::Structure::new();
                        let col_sides = exact::read_col_bound_sides(&prob);
                        let row_sides = exact::read_row_bound_sides(&prob);
                        let bases =
                            separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                        let derived = separate::DerivedVubIndex::from_bases(
                            &prob,
                            &col_sides,
                            prob.validity(),
                            None,
                            &bases,
                        );
                        let y_pt = if complemented { 1.0_f64 } else { 0.0_f64 };
                        let point = [y_pt, 1.0_f64, 1.5_f64];
                        let env = separate::SeparationEnv::new(
                            separate::ModelContext::new(&prob, &st),
                            separate::RelaxationState::new(&col_sides, &row_sides, &point),
                            separate::SeparationScope::root(
                                prob.validity(),
                                objective::LevelId::new(0),
                            ),
                        )
                        .with_derived_vubs(&derived);
                        let y_status = if complemented {
                            basis::BasisStatus::Upper
                        } else {
                            basis::BasisStatus::Lower
                        };
                        let col_statuses = [
                            Some(y_status),
                            Some(basis::BasisStatus::Basic),
                            Some(basis::BasisStatus::Basic),
                        ];
                        let row_statuses = [
                            Some(basis::BasisStatus::Lower),
                            Some(basis::BasisStatus::Upper),
                        ];
                        // `2*z - x <= 2` (`r_main`, +1) -> `z = 1 + 0.5*x - 0.5*s_main`,
                        // with `x` substituted by VLB (`r_vlb`).
                        let cut = gomory::separate_explicit_row(
                            &env,
                            gomory_tableau::TableauVar::Column(z),
                            &[(gomory_tableau::TableauRowOrigin::Problem(r_main), 0.5)],
                            &col_statuses,
                            &row_statuses,
                            &[],
                        )
                        .expect("Gomory cut must separate VLB-substituted continuous row");
                        assert!(cut.efficacy(&point) > 0.0);

                        for y_val in [0_i64, 1_i64] {
                            let x_min = if complemented {
                                scale * (1 - y_val) + 1
                            } else {
                                scale * y_val + 1
                            };
                            for x_val in [x_min, x_min + 1, x_min + 2, x_min + 3] {
                                // `2*z <= 2 + x_val`
                                let z_max = (2 + x_val).div_euclid(2);
                                for z_val in [z_max - 1, z_max] {
                                    let feas =
                                        [i128::from(y_val), i128::from(x_val), i128::from(z_val)];
                                    let lhs: i128 = cut
                                        .terms()
                                        .iter()
                                        .filter_map(|&(c, a)| {
                                            feas.get(c.slot()).map(|&v| i128::from(a) * v)
                                        })
                                        .sum();
                                    assert!(
                                        lhs <= i128::from(cut.upper()),
                                        "cut invalid at y={y_val}, x={x_val}, z={z_val} (scale={scale}, complemented={complemented}, steering_free={steering_free})"
                                    );
                                }
                            }
                        }
                        let _ = r_vlb;
                    }

                    // Part B: `rounded_s == 0` (`2*z + x <= 4`, `x >= VLB(y)`), certified under VIPR!
                    // All remaining terms are integer, so VIPR `ProofDag::record_cut` must certify it.
                    {
                        let mut b = builder::Builder::new();
                        let y = b.add_binary().expect("y");
                        let x = if steering_free {
                            b.add_column(
                                column::Column::sided(
                                    column::Side::Free,
                                    column::Side::Free,
                                    column::Integrality::Continuous,
                                )
                                .expect("x"),
                            )
                            .expect("x col")
                        } else {
                            b.add_continuous(0, 1_000_000).expect("x")
                        };
                        let z = b.add_integer(-1_000_000, 1_000_000).expect("z");

                        let vlb_terms = if complemented {
                            vec![(x, 1), (y, scale)]
                        } else {
                            vec![(x, 1), (y, -scale)]
                        };
                        let vlb_rhs = if complemented { scale + 1 } else { 1 };
                        b.add_linear_domain(
                            vlb_terms,
                            domain::Range::AtLeast(vlb_rhs),
                            constraint::Origin::Model(constraint::Tag::new(0)),
                        )
                        .expect("vlb");
                        let r_main = b
                            .add_linear_domain(
                                vec![(z, 2), (x, 1)],
                                domain::Range::AtMost(4),
                                constraint::Origin::Model(constraint::Tag::new(1)),
                            )
                            .expect("main");
                        b.add_level(
                            objective::Sense::Maximize,
                            [(z, 1)],
                            0_i64,
                            objective::HoldRule::exact(),
                        )
                        .expect("obj");
                        let prob = b.build().expect("prob");
                        let st = structure::Structure::new();
                        let col_sides = exact::read_col_bound_sides(&prob);
                        let row_sides = exact::read_row_bound_sides(&prob);
                        let bases =
                            separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                        let derived = separate::DerivedVubIndex::from_bases(
                            &prob,
                            &col_sides,
                            prob.validity(),
                            None,
                            &bases,
                        );
                        let y_pt = if complemented { 1.0_f64 } else { 0.0_f64 };
                        let point = [y_pt, 1.0_f64, 1.5_f64];
                        let env = separate::SeparationEnv::new(
                            separate::ModelContext::new(&prob, &st),
                            separate::RelaxationState::new(&col_sides, &row_sides, &point),
                            separate::SeparationScope::root(
                                prob.validity(),
                                objective::LevelId::new(0),
                            ),
                        )
                        .with_certified(policy::CertifiedMode::Vipr)
                        .with_derived_vubs(&derived);
                        let y_status = if complemented {
                            basis::BasisStatus::Upper
                        } else {
                            basis::BasisStatus::Lower
                        };
                        let col_statuses = [
                            Some(y_status),
                            Some(basis::BasisStatus::Basic),
                            Some(basis::BasisStatus::Basic),
                        ];
                        let row_statuses = [
                            Some(basis::BasisStatus::Lower),
                            Some(basis::BasisStatus::Upper),
                        ];
                        let cut = gomory::separate_explicit_row(
                            &env,
                            gomory_tableau::TableauVar::Column(z),
                            &[(gomory_tableau::TableauRowOrigin::Problem(r_main), 0.5)],
                            &col_statuses,
                            &row_statuses,
                            &[],
                        )
                        .expect("VIPR-certified Gomory VLB cut must emit");
                        assert!(cut.efficacy(&point) > 0.0);

                        #[cfg(feature = "vipr")]
                        {
                            let mut proof_dag =
                                dag::ProofDag::from_problem(&prob, objective::LevelId::new(0))
                                    .expect("proof dag");
                            let active = cert_basis::NodeActiveBounds::from_dag(&proof_dag);
                            proof_dag
                                .record_cut(&cut, &active, dag::StepScope::Global)
                                .expect("VIPR ProofDag must certify Gomory VLB cut");
                        }

                        for y_val in [0_i64, 1_i64] {
                            let x_min = if complemented {
                                scale * (1 - y_val) + 1
                            } else {
                                scale * y_val + 1
                            };
                            let z_max = (4 - x_min).div_euclid(2);
                            for z_val in [z_max - 1, z_max] {
                                let feas =
                                    [i128::from(y_val), i128::from(x_min), i128::from(z_val)];
                                let lhs: i128 = cut
                                    .terms()
                                    .iter()
                                    .filter_map(|&(c, a)| {
                                        feas.get(c.slot()).map(|&v| i128::from(a) * v)
                                    })
                                    .sum();
                                assert!(
                                    lhs <= i128::from(cut.upper()),
                                    "VIPR cut invalid at y={y_val}, x={x_min}, z={z_val}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gomory_tableau_prefers_strictly_tighter_vlb_and_keeps_ties_on_vub() {
        let mut b = builder::Builder::new();
        let y_vub = b.add_binary().expect("y_vub");
        let y_vlb = b.add_binary().expect("y_vlb");
        let x = b.add_continuous(0, 100).expect("x");
        let z = b.add_integer(0, 100).expect("z");
        // VUB: x <= 10*y_vub
        b.add_linear_domain(
            vec![(x, 1), (y_vub, -10)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub");
        // VLB: x >= 10*y_vlb
        b.add_linear_domain(
            vec![(x, 1), (y_vlb, -10)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("vlb");
        b.add_level(
            objective::Sense::Minimize,
            [(z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);

        let activities = BTreeMap::new();
        let active_cuts = BTreeMap::new();
        let cut_statuses = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Lower),
        ];
        let make_limits = || gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        };
        let statuses = gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            cut_statuses: &cut_statuses,
        };

        // Case 1: Tie (`vub_room == 0.0`, `vlb_room == 0.0`) -> keeps `Vub` (zero-drift).
        let tie_point = [0.5_f64, 0.5_f64, 5.0_f64, 0.5_f64];
        let tie_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &tie_point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let tie_ctx = gomory_tableau::GomoryContext {
            env: &tie_env,
            statuses,
            limits: make_limits(),
        };
        let tie_shift = gomory_tableau::determine_var_shift(
            &tie_ctx,
            &activities,
            gomory_tableau::TableauVar::Column(x),
            gomory_tableau::TableauVar::Column(z),
            1_000_000,
        );
        assert!(matches!(
            tie_shift,
            Some(gomory_tableau::VarShift::Vub(sub))
                if sub.kind == gomory_tableau::VarBoundKind::Vub && sub.vub.binary == y_vub
        ));

        // Case 2: Strictly tighter VLB (`vub_room = 2.0`, `vlb_room = 0.0 < bound_room = 5.0`) -> picks `Vlb`.
        let vlb_point = [0.7_f64, 0.5_f64, 5.0_f64, 0.5_f64];
        let vlb_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &vlb_point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let vlb_ctx = gomory_tableau::GomoryContext {
            env: &vlb_env,
            statuses,
            limits: make_limits(),
        };
        let vlb_shift = gomory_tableau::determine_var_shift(
            &vlb_ctx,
            &activities,
            gomory_tableau::TableauVar::Column(x),
            gomory_tableau::TableauVar::Column(z),
            1_000_000,
        );
        assert!(matches!(
            vlb_shift,
            Some(gomory_tableau::VarShift::Vub(sub))
                if sub.kind == gomory_tableau::VarBoundKind::Vlb && sub.vub.binary == y_vlb
        ));

        // Case 3: `x` at exact lower bound (`bound_room == 0.0`, `vlb_room == 0.0`) -> falls back to `Bound(Lower(0))`.
        let bound_point = [0.5_f64, 0.0_f64, 0.0_f64, 0.5_f64];
        let bound_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &bound_point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let bound_ctx = gomory_tableau::GomoryContext {
            env: &bound_env,
            statuses,
            limits: make_limits(),
        };
        let bound_shift = gomory_tableau::determine_var_shift(
            &bound_ctx,
            &activities,
            gomory_tableau::TableauVar::Column(x),
            gomory_tableau::TableauVar::Column(z),
            1_000_000,
        );
        assert!(matches!(
            bound_shift,
            Some(gomory_tableau::VarShift::Bound(exact::Shift::Lower(0)))
        ));
    }
}
