//! Tableau row activity reconstruction and exact shift/VUB selection for Gomory cuts.
//!
//! Maps simplex tableau logicals and basis statuses back to exact MIP problem constraints,
//! active cuts, and column bound authorities without leaking internal simplex state outside
//! cutting-plane separation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column, constraint};
use milp_core::row_origin;
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::cut_proof;
use milp_model::kernel::structure;
use milp_model::lp_bridge::basis;

use crate::env as separate;
use crate::exact;
use crate::settings;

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

#[derive(Clone, Copy)]
pub(crate) enum RowTerms<'a> {
    Pairs(&'a [(column::Id, i64)]),
    UnitCols(&'a [column::Id]),
}

impl RowTerms<'_> {
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Pairs(pairs) => pairs.len(),
            Self::UnitCols(cols) => cols.len(),
        }
    }

    pub(crate) const fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub(crate) fn all(self, mut pred: impl FnMut(column::Id, i64) -> bool) -> bool {
        match self {
            Self::Pairs(pairs) => pairs.iter().all(|&(c, v)| pred(c, v)),
            Self::UnitCols(cols) => cols.iter().all(|&c| pred(c, 1)),
        }
    }

    pub(crate) fn try_for_each<E>(
        self,
        mut f: impl FnMut(column::Id, i64) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Pairs(pairs) => {
                for &(c, v) in pairs {
                    f(c, v)?;
                }
            }
            Self::UnitCols(cols) => {
                for &c in cols {
                    f(c, 1)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn fold<B>(self, init: B, mut f: impl FnMut(B, column::Id, i64) -> B) -> B {
        match self {
            Self::Pairs(pairs) => pairs.iter().fold(init, |acc, &(c, v)| f(acc, c, v)),
            Self::UnitCols(cols) => cols.iter().fold(init, |acc, &c| f(acc, c, 1)),
        }
    }
}

pub(crate) struct RowActivityInfo<'a> {
    pub(crate) terms: RowTerms<'a>,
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

impl<'a> GomoryContext<'a> {
    /// Whether cuts must hold across the whole objective level instead of only at this node.
    fn is_level_scoped(&self) -> bool {
        self.env.control.settings.gomory.scope == settings::GomoryScope::Level
    }

    /// Lineage along which premises may be joined; level-scoped cuts admit none.
    pub(super) fn lineage(&self) -> Option<&'a space_node::Lineage> {
        if self.is_level_scoped() {
            None
        } else {
            self.env.scope.lineage
        }
    }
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
    pub(crate) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(crate) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

pub(crate) enum VarShift {
    Bound(exact::Shift),
    Vub(VubSubstitution),
}

/// Terms of a linear or cardinality constraint, or `None` for any other kind.
pub(super) fn constraint_terms(
    problem: &problem::Problem,
    cid: constraint::Id,
) -> Option<RowTerms<'_>> {
    match problem.constraints().get(cid)?.kind() {
        constraint::ConstraintKind::Linear(lin) => Some(RowTerms::Pairs(lin.terms())),
        constraint::ConstraintKind::Cardinality(card) => Some(RowTerms::UnitCols(card.columns())),
        _ => None,
    }
}

/// Returns the number of linear terms in `origin` without copying or scanning the row.
pub(crate) fn row_term_count(ctx: &GomoryContext<'_>, origin: TableauRowOrigin) -> usize {
    match origin {
        TableauRowOrigin::Problem(cid) => {
            constraint_terms(ctx.env.model.problem, cid).map_or(0, RowTerms::len)
        }
        TableauRowOrigin::Cut(rref) => ctx
            .statuses
            .active_cuts
            .get(&rref)
            .and_then(|ac| ac.cut)
            .map_or(0, |c| c.terms().len()),
    }
}

pub(crate) fn read_row_activity<'a>(
    ctx: &GomoryContext<'a>,
    origin: TableauRowOrigin,
) -> Option<RowActivityInfo<'a>> {
    match origin {
        TableauRowOrigin::Problem(cid) => {
            let con = ctx.env.model.problem.constraints().get(cid)?;
            let terms = constraint_terms(ctx.env.model.problem, cid)?;
            if terms.is_empty() {
                return None;
            }
            let all_int = terms.all(|c, _| separate::is_integer_column(ctx.env.model.problem, c));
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
            let sides = if ctx.is_level_scoped() {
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
                terms: RowTerms::Pairs(cut_obj.terms()),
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
    activities: &BTreeMap<TableauRowOrigin, RowActivityInfo<'_>>,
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
        let val = ctx.env.relaxation.value(col);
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
    activities: &BTreeMap<TableauRowOrigin, RowActivityInfo<'_>>,
    var: TableauVar,
    bound_limit: i64,
) -> Option<exact::Shift> {
    match var {
        TableauVar::Column(col) => {
            let sides = column_bound_sides(ctx, col)?;
            let lo = sides.exact_lower().filter(|&v| v.abs() <= bound_limit);
            let hi = sides.exact_upper().filter(|&v| v.abs() <= bound_limit);
            let status = ctx.statuses.col_statuses.get(col.slot()).copied().flatten();
            let val = ctx.env.relaxation.value(col);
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
            let act_val: f64 = act.terms.fold(0.0_f64, |acc, c, coeff| {
                acc + (coeff as f64) * ctx.env.relaxation.value(c)
            });
            pick_shift(lo, hi, status, act_val / (act.divisor as f64))
        }
        TableauVar::CutRow(rref) => {
            let act = activities.get(&TableauRowOrigin::Cut(rref))?;
            let hi = act.exact_upper.filter(|&v| v.abs() <= bound_limit)?;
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
    if ctx.is_level_scoped() {
        let cdef = ctx.env.model.problem.columns().get(col)?;
        Some(exact::BoundSides::from_column(cdef))
    } else {
        ctx.env.relaxation.col_sides.get(col.slot()).copied()
    }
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
    let room = match (sides.exact_lower(), sides.exact_upper()) {
        (Some(lo), Some(hi)) => (val - (lo as f64)).min((hi as f64) - val),
        (Some(lo), None) => val - (lo as f64),
        (None, Some(hi)) => (hi as f64) - val,
        (None, None) => f64::INFINITY,
    };
    let query = VarBoundQuery {
        col,
        cand_var,
        val,
        room,
        limit: i128::from(bound_limit),
    };
    let scope = ctx.env.scope;
    let point = ctx.env.relaxation.point;
    let candidates = match kind {
        VarBoundKind::Vub => {
            let vubs = ctx.env.vubs();
            crate::vub::ranked_vubs_of_col(vubs, col, point, scope.level, ctx.lineage())
        }
        VarBoundKind::Vlb => {
            let vlbs = ctx.env.vlbs()?;
            crate::vub::ranked_vlbs_of_col(vlbs, col, point, scope.level, ctx.lineage())
        }
    };

    candidates
        .into_iter()
        .find_map(|entry| query.substitute(ctx, *entry, kind))
}

/// Continuous column looking for a variable bound tighter than its simple bounds.
struct VarBoundQuery {
    col: column::Id,
    cand_var: TableauVar,
    val: f64,
    /// Distance from `val` to the nearest simple bound.
    room: f64,
    limit: i128,
}

impl VarBoundQuery {
    /// Builds the substitution by `entry` with its distance from the relaxation point, or `None`
    /// when `entry` is unusable or no tighter than the simple bounds.
    fn substitute(
        &self,
        ctx: &GomoryContext<'_>,
        entry: structure::VubEntry,
        kind: VarBoundKind,
    ) -> Option<(VubSubstitution, f64)> {
        let env = ctx.env;
        let level_scoped = ctx.is_level_scoped();
        let is_usable = |validity: validity::Validity| {
            !level_scoped || validity.region() == validity::Region::Global
        };
        if !is_usable(entry.validity)
            || entry.variable != self.col
            || entry.binary == self.col
            || entry.factor == 0
            || TableauVar::Column(entry.binary) == self.cand_var
        {
            return None;
        }
        let factor_abs = entry.factor.checked_abs()?;
        if factor_abs >= self.limit || entry.offset.checked_abs()? >= self.limit {
            return None;
        }
        let is_global = separate::is_global_binary_column(env.model.problem, entry.binary);
        let is_binary = if level_scoped {
            is_global
        } else {
            env.is_binary(entry.binary)
        };
        if !is_binary {
            return None;
        }
        // Works uniformly for both `factor > 0` and complemented `factor < 0` (`y_comp = 1 - y`).
        let y_val = env.relaxation.value(entry.binary);
        let bound_val = (entry.factor as f64) * y_val + (entry.offset as f64);
        let room = match kind {
            VarBoundKind::Vub => bound_val - self.val,
            VarBoundKind::Vlb => self.val - bound_val,
        };
        if !room.is_finite()
            || room < -1e-6
            || room >= self.room
            || (kind == VarBoundKind::Vlb && room.max(0.0) >= self.room)
        {
            return None;
        }
        let premise = match kind {
            VarBoundKind::Vub => {
                crate::vub::find_vub_row_premise(env, separate::BaseSlices::default(), entry)
            }
            VarBoundKind::Vlb => env.derived_vlb_premise(entry),
        };
        let (row_premises, row_val) = match premise {
            Some(found) => found,
            None if !env.is_certified_vipr() => (Vec::new(), entry.validity),
            None => return None,
        };
        if !is_usable(row_val) {
            return None;
        }
        let validity = separate::join_validity(entry.validity, row_val, ctx.lineage())?;
        let mut col_premises = Vec::new();
        if !level_scoped && !is_global {
            separate::push_local_binary_premises(
                env.model.problem,
                entry.binary,
                entry.factor < 0,
                factor_abs,
                &mut col_premises,
            );
        }
        let sub = VubSubstitution {
            col: self.col,
            kind,
            vub: entry,
            validity,
            row_premises,
            col_premises,
        };

        Some((sub, room))
    }
}

pub(super) struct RowPremiseScale {
    pub(super) sign: i128,
    pub(super) k: i128,
    pub(super) rem_comp: i128,
    pub(super) divisor: i128,
}

pub(super) fn push_net_row_premises(
    activities: &BTreeMap<TableauRowOrigin, RowActivityInfo<'_>>,
    multipliers: &[(TableauRowOrigin, i64)],
    row_restored: &BTreeMap<TableauRowOrigin, i128>,
    scale: RowPremiseScale,
    out: &mut Vec<(cut_proof::RowPremise, i128)>,
) -> Option<()> {
    for &(origin, mult) in multipliers {
        let eff_mult = i128::from(mult)
            .checked_mul(scale.sign)?
            .checked_mul(scale.k)?;
        let Some(act) = activities.get(&origin) else {
            continue;
        };
        let net_mult = match row_restored.get(&origin) {
            Some(&rest) => eff_mult
                .checked_mul(scale.rem_comp)?
                .checked_add(rest.checked_mul(scale.divisor)?)?,
            None => eff_mult.checked_mul(scale.rem_comp)?,
        };
        if net_mult == 0 {
            continue;
        }
        match origin {
            TableauRowOrigin::Problem(cid) => {
                let (side, val) = if net_mult >= 0 {
                    (domain::Side::Upper, act.exact_upper?)
                } else {
                    (domain::Side::Lower, act.exact_lower?)
                };
                out.push((
                    cut_proof::RowPremise::problem(cid, side, act.divisor, val),
                    net_mult.abs(),
                ));
            }
            TableauRowOrigin::Cut(rref) => {
                if net_mult <= 0 {
                    return None;
                }
                let val = act.exact_upper?;
                out.push((cut_proof::RowPremise::cut(rref, val), net_mult));
            }
        }
    }
    Some(())
}

pub(super) fn unscale_rem_comp(
    terms: &mut [(column::Id, i128)],
    rhs: &mut i128,
    col_premises: &mut [(cut_proof::ColumnPremise, i128)],
    row_premises: &mut [(cut_proof::RowPremise, i128)],
    rem_comp: i128,
) {
    if rem_comp <= 1 {
        return;
    }
    if rhs.rem_euclid(rem_comp) != 0
        || terms.iter().any(|&(_, c)| c.rem_euclid(rem_comp) != 0)
        || col_premises
            .iter()
            .any(|&(_, w)| w.rem_euclid(rem_comp) != 0)
        || row_premises
            .iter()
            .any(|&(_, w)| w.rem_euclid(rem_comp) != 0)
    {
        return;
    }
    for (_, c) in terms {
        *c /= rem_comp;
    }
    *rhs /= rem_comp;
    for (_, w) in col_premises {
        *w /= rem_comp;
    }
    for (_, w) in row_premises {
        *w /= rem_comp;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};
    use milp_model::lp_bridge::basis;

    use crate::env as separate;
    use crate::exact;
    use crate::families::gomory;
    use crate::families::gomory::tableau as gomory_tableau;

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
        use milp_model::kernel::{cut, cut_proof};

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
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 2, 5),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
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
        for _status in [basis::BasisStatus::Basic, basis::BasisStatus::Lower] {
            let ctx = gomory_tableau::GomoryContext {
                env: &env,
                statuses: gomory_tableau::TableauStatuses {
                    active_cuts: &active_cuts,
                    col_statuses: &[],
                    row_statuses: &[],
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

        let local_val = validity::Validity::below(milp_core::space::node::NodeId::new(0, 7));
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
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::new(&bases),
        );

        let activities = BTreeMap::new();
        let active_cuts = BTreeMap::new();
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

    #[test]
    fn push_net_row_premises_returns_none_when_required_side_absent() {
        let cid = constraint::Id::new(0);
        let origin = gomory_tableau::TableauRowOrigin::Problem(cid);
        let lower_only = gomory_tableau::RowActivityInfo {
            terms: gomory_tableau::RowTerms::Pairs(&[]),
            divisor: 1,
            integrality: milp_core::problem::column::Integrality::Integer,
            exact_lower: Some(5),
            exact_upper: None,
            validity: structure::global_validity(),
        };
        let mut activities = BTreeMap::new();
        activities.insert(origin, lower_only);
        let mut out = Vec::new();
        assert!(
            gomory_tableau::push_net_row_premises(
                &activities,
                &[(origin, 1)],
                &BTreeMap::new(),
                gomory_tableau::RowPremiseScale {
                    sign: 1,
                    k: 1,
                    rem_comp: 1,
                    divisor: 1,
                },
                &mut out,
            )
            .is_none()
        );
        assert!(out.is_empty());

        let upper_only = gomory_tableau::RowActivityInfo {
            terms: gomory_tableau::RowTerms::Pairs(&[]),
            divisor: 1,
            integrality: milp_core::problem::column::Integrality::Integer,
            exact_lower: None,
            exact_upper: Some(5),
            validity: structure::global_validity(),
        };
        activities.insert(origin, upper_only);
        assert!(
            gomory_tableau::push_net_row_premises(
                &activities,
                &[(origin, -1)],
                &BTreeMap::new(),
                gomory_tableau::RowPremiseScale {
                    sign: 1,
                    k: 1,
                    rem_comp: 1,
                    divisor: 1,
                },
                &mut out,
            )
            .is_none()
        );
        assert!(out.is_empty());
    }
}
