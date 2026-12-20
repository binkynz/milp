//! Sign-aware flow row extraction and group construction for generalized flow cover cuts.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::cut_proof;
use milp_model::kernel::structure;

use crate::env as separate;
use crate::exact;
use crate::families::flow::vub as flow_vub;

#[derive(Clone, Debug)]
pub(super) struct FlowGroup {
    pub(super) literal: structure::BinaryLiteral,
    pub(super) terms: Vec<(column::Id, i128)>,
    pub(super) capacity: i128,
    pub(super) offset_gap: i128,
    pub(super) vlb_jump: i128,
    pub(super) u0_shift: i128,
    pub(super) l0_shift: Option<i128>,
    pub(super) y_star: f64,
    pub(super) from_u0_star: f64,
    pub(super) from_l0_star: Option<f64>,
    pub(super) lower_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SlackKind {
    LowerBound {
        column: column::Id,
        magnitude: i128,
        lower: i64,
    },
    VlbResidual {
        column: column::Id,
        magnitude: i128,
        literal: structure::BinaryLiteral,
        l0: i128,
        l_jump: i128,
    },
}

pub(super) struct RelaxedFlowRow {
    pub(super) inflows: Vec<FlowGroup>,
    pub(super) outflows: Vec<FlowGroup>,
    pub(super) slacks: Vec<SlackKind>,
    pub(super) rhs: i128,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

impl RelaxedFlowRow {
    pub(super) fn has_fractional_binary(&self, frac_tol: f64) -> bool {
        self.inflows
            .iter()
            .chain(self.outflows.iter())
            .any(|g| g.y_star > frac_tol && g.y_star < 1.0 - frac_tol)
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingArc {
    col: column::Id,
    mag: i128,
    literal: structure::BinaryLiteral,
    capacity: i128,
    offset_gap: i128,
    vlb_jump: i128,
    u0_shift: i128,
    l0_shift: Option<i128>,
    lower_premise: Option<(cut_proof::ColumnPremise, i128)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TermSign {
    Negative,
    Positive,
}

pub(super) fn extract_flow_row(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bounds_index: &flow_vub::VarBoundsIndex,
    shared: &mut SharedLiterals,
) -> Option<RelaxedFlowRow> {
    shared.collect(env, base, bounds_index);
    let mut inflow_arcs: Vec<PendingArc> = Vec::new();
    let mut outflow_arcs: Vec<PendingArc> = Vec::new();
    let mut direct_in: BTreeMap<structure::BinaryLiteral, i128> = BTreeMap::new();
    let mut direct_out: BTreeMap<structure::BinaryLiteral, i128> = BTreeMap::new();
    let mut slacks: Vec<SlackKind> = Vec::new();
    let mut row_premises: Vec<(cut_proof::RowPremise, i128)> = base.rows.clone();
    let mut col_premises: Vec<(cut_proof::ColumnPremise, i128)> = Vec::new();
    let mut rhs = base.derivation.upper();
    let mut validity =
        separate::join_validity(base.validity, env.scope.validity, env.scope.lineage)?;

    for (col, coeff) in base.derivation.terms() {
        let sides = env.relaxation.col_sides.get(col.slot())?;
        if let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
            && lo == hi
        {
            rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
            let side = if coeff > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            col_premises.push((cut_proof::ColumnPremise::new(col, side, lo), coeff.abs()));
            continue;
        }

        let sign = if coeff > 0 {
            TermSign::Positive
        } else {
            TermSign::Negative
        };
        let is_bin = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col);

        if let Some(selected) =
            select_bound_link(env, col, *sides, sign, is_bin, bounds_index, shared)
            && let Some(joined) =
                separate::join_validity(validity, selected.validity, env.scope.lineage)
        {
            if coeff > 0 {
                let mag = coeff;
                if let Some((u0, u1)) = selected.vub
                    && let Some((l0, l1)) = clamped_lower(sides, selected.vlb)
                    && u0 >= l0
                    && u1 >= l1
                    && u1 > u0
                {
                    validity = joined;
                    push_scaled_rows(&mut row_premises, &selected.vub_rows, mag)?;
                    push_scaled_cols(&mut col_premises, &selected.vub_cols, mag)?;
                    if selected.vlb.is_some() {
                        push_scaled_rows(&mut row_premises, &selected.vlb_rows, mag)?;
                        push_scaled_cols(&mut col_premises, &selected.vlb_cols, mag)?;
                    }
                    let l0_w = mag.checked_mul(l0)?;
                    let l1_w = mag.checked_mul(l1)?;
                    let u0_w = mag.checked_mul(u0)?;
                    let u1_w = mag.checked_mul(u1)?;
                    rhs = rhs.checked_sub(l0_w)?;
                    if let Some(lo_i64) = sides.exact_lower()
                        && i128::from(lo_i64) == l0
                    {
                        col_premises.push((
                            cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo_i64),
                            mag,
                        ));
                    }
                    inflow_arcs.push(PendingArc {
                        col,
                        mag,
                        literal: selected.literal,
                        capacity: u1_w.checked_sub(u0_w)?,
                        offset_gap: u0_w.checked_sub(l0_w)?,
                        vlb_jump: l1_w.checked_sub(l0_w)?.max(0),
                        u0_shift: u0_w,
                        l0_shift: Some(l0_w),
                        lower_premise: None,
                    });
                    continue;
                }
                if let Some((l0, l1)) = selected.vlb {
                    let (eff_l0, eff_l1) = clamp_vlb(sides, l0, l1);
                    if eff_l1 > eff_l0 {
                        validity = joined;
                        push_scaled_rows(&mut row_premises, &selected.vlb_rows, mag)?;
                        push_scaled_cols(&mut col_premises, &selected.vlb_cols, mag)?;
                        if let Some(lo_i64) = sides.exact_lower()
                            && i128::from(lo_i64) == eff_l0
                            && eff_l0 > l0
                        {
                            col_premises.push((
                                cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo_i64),
                                mag,
                            ));
                        }
                        let l0_w = mag.checked_mul(eff_l0)?;
                        let jump = mag.checked_mul(eff_l1.checked_sub(eff_l0)?)?;
                        rhs = rhs.checked_sub(l0_w)?;
                        let entry = direct_in.entry(selected.literal).or_insert(0);
                        *entry = entry.checked_add(jump)?;
                        continue;
                    }
                }
            } else {
                let mag = coeff.checked_neg()?;
                if let Some((u0, u1)) = selected.vub {
                    let eff_u0 = sides.exact_upper().map_or(u0, |hi| u0.min(i128::from(hi)));
                    let eff_u1 = sides.exact_upper().map_or(u1, |hi| u1.min(i128::from(hi)));
                    if eff_u1 > eff_u0 {
                        validity = joined;
                        push_scaled_rows(&mut row_premises, &selected.vub_rows, mag)?;
                        push_scaled_cols(&mut col_premises, &selected.vub_cols, mag)?;
                        if let Some(hi_i64) = sides.exact_upper()
                            && i128::from(hi_i64) < u1
                        {
                            col_premises.push((
                                cut_proof::ColumnPremise::new(col, domain::Side::Upper, hi_i64),
                                mag,
                            ));
                        }
                        let u0_w = mag.checked_mul(eff_u0)?;
                        let u1_w = mag.checked_mul(eff_u1)?;
                        rhs = rhs.checked_add(u0_w)?;
                        let exact_l0 = sides.exact_lower().map(i128::from);
                        let l0_shift = match exact_l0 {
                            Some(l0) => Some(mag.checked_mul(l0.min(eff_u0))?),
                            None => None,
                        };
                        let lower_premise = exact_l0.and_then(|l0| {
                            (l0 <= eff_u0)
                                .then(|| sides.exact_lower())
                                .flatten()
                                .map(|lo_i64| {
                                    (
                                        cut_proof::ColumnPremise::new(
                                            col,
                                            domain::Side::Lower,
                                            lo_i64,
                                        ),
                                        mag,
                                    )
                                })
                        });
                        outflow_arcs.push(PendingArc {
                            col,
                            mag,
                            literal: selected.literal,
                            capacity: u1_w.checked_sub(u0_w)?,
                            offset_gap: 0,
                            vlb_jump: 0,
                            u0_shift: u0_w,
                            l0_shift,
                            lower_premise,
                        });
                        continue;
                    }
                }
                if let Some((l0, l1)) = selected.vlb {
                    let (eff_l0, eff_l1) = clamp_vlb(sides, l0, l1);
                    if eff_l1 > eff_l0 {
                        validity = joined;
                        push_scaled_rows(&mut row_premises, &selected.vlb_rows, mag)?;
                        push_scaled_cols(&mut col_premises, &selected.vlb_cols, mag)?;
                        if let Some(lo_i64) = sides.exact_lower()
                            && i128::from(lo_i64) == eff_l0
                            && eff_l0 > l0
                        {
                            col_premises.push((
                                cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo_i64),
                                mag,
                            ));
                        }
                        let l0_w = mag.checked_mul(eff_l0)?;
                        let jump = mag.checked_mul(eff_l1.checked_sub(eff_l0)?)?;
                        rhs = rhs.checked_add(l0_w)?;
                        let entry = direct_out.entry(selected.literal).or_insert(0);
                        *entry = entry.checked_add(jump)?;
                        slacks.push(SlackKind::VlbResidual {
                            column: col,
                            magnitude: mag,
                            literal: selected.literal,
                            l0: l0_w,
                            l_jump: jump,
                        });
                        continue;
                    }
                }
            }
        }

        if is_bin {
            let lit = structure::BinaryLiteral::new(col, structure::BinaryPolarity::One);
            if coeff > 0 {
                let entry = direct_in.entry(lit).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            } else {
                let entry = direct_out.entry(lit).or_insert(0);
                *entry = entry.checked_add(coeff.checked_neg()?)?;
            }
            continue;
        }

        // Sign-aware non-VUB relaxation: negative outflow accepts `(None, Some(hi))` without requiring
        // an exact lower bound; positive inflow requires an exact lower bound.
        relax_non_vub(
            col,
            coeff,
            sides.exact_lower(),
            sides.exact_upper(),
            &mut rhs,
            &mut slacks,
            &mut col_premises,
        )?;
    }

    let inflows = build_groups(env, inflow_arcs, direct_in)?;
    let outflows = build_groups(env, outflow_arcs, direct_out)?;

    Some(RelaxedFlowRow {
        inflows,
        outflows,
        slacks,
        rhs,
        row_premises,
        col_premises,
        validity,
    })
}

/// Sign-aware relaxation for continuous or non-binary non-VUB flow terms.
pub(super) fn relax_non_vub(
    col: column::Id,
    coeff: i128,
    lo: Option<i64>,
    hi: Option<i64>,
    rhs: &mut i128,
    slacks: &mut Vec<SlackKind>,
    col_premises: &mut Vec<(cut_proof::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff > 0 {
        let lower = lo?;
        *rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lower))?)?;
        col_premises.push((
            cut_proof::ColumnPremise::new(col, domain::Side::Lower, lower),
            coeff,
        ));
    } else {
        let mag = coeff.checked_neg()?;
        if let Some(upper) = hi {
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(upper))?)?;
            col_premises.push((
                cut_proof::ColumnPremise::new(col, domain::Side::Upper, upper),
                mag,
            ));
        } else {
            let lower = lo?;
            *rhs = rhs.checked_add(mag.checked_mul(i128::from(lower))?)?;
            slacks.push(SlackKind::LowerBound {
                column: col,
                magnitude: mag,
                lower,
            });
        }
    }

    Some(())
}

fn push_scaled_rows(
    out: &mut Vec<(cut_proof::RowPremise, i128)>,
    rows: &[(cut_proof::RowPremise, i128)],
    scale: i128,
) -> Option<()> {
    for &(premise, weight) in rows {
        out.push((premise, weight.checked_mul(scale)?));
    }
    Some(())
}

fn push_scaled_cols(
    out: &mut Vec<(cut_proof::ColumnPremise, i128)>,
    cols: &[(cut_proof::ColumnPremise, i128)],
    scale: i128,
) -> Option<()> {
    for &(premise, weight) in cols {
        out.push((premise, weight.checked_mul(scale)?));
    }
    Some(())
}

fn clamped_lower(sides: &exact::BoundSides, vlb: Option<(i128, i128)>) -> Option<(i128, i128)> {
    match (sides.exact_lower().map(i128::from), vlb) {
        (Some(glob), Some((l0, l1))) => Some((glob.max(l0), glob.max(l1))),
        (Some(glob), None) => Some((glob, glob)),
        (None, Some((l0, l1))) => Some((l0, l1)),
        (None, None) => None,
    }
}

fn clamp_vlb(sides: &exact::BoundSides, l0: i128, l1: i128) -> (i128, i128) {
    match sides.exact_lower().map(i128::from) {
        Some(glob) => (glob.max(l0), glob.max(l1)),
        None => (l0, l1),
    }
}

/// `(literal, sign)` keys carried by at least two same-sign terms of one base, sorted for binary
/// search; both buffers are reused across the bases of one separation call.
#[derive(Default)]
pub(super) struct SharedLiterals {
    keys: Vec<(structure::BinaryLiteral, TermSign)>,
    shared: Vec<(structure::BinaryLiteral, TermSign)>,
}

impl SharedLiterals {
    fn collect(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        base: &separate::BaseInequality,
        bounds_index: &flow_vub::VarBoundsIndex,
    ) {
        self.keys.clear();
        for (col, coeff) in base.derivation.terms() {
            let sign = if coeff > 0 {
                TermSign::Positive
            } else {
                TermSign::Negative
            };
            // `links(col)` holds at most one link per literal and never a literal on `col` itself,
            // so every valid link and the column's own literal are distinct per term.
            self.keys.extend(
                bounds_index
                    .links(col)
                    .iter()
                    .filter(|link| {
                        structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage)
                    })
                    .map(|link| (link.literal, sign)),
            );
            if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
                let lit = structure::BinaryLiteral::new(col, structure::BinaryPolarity::One);
                self.keys.push((lit, sign));
            }
        }
        // Links ascend by literal, so each term adds presorted runs that the stable sort merges.
        self.keys.sort();
        self.shared.clear();
        self.shared.extend(
            self.keys
                .chunk_by(|l, r| l == r)
                .filter(|run| run.len() >= 2)
                .filter_map(|run| run.first().copied()),
        );
    }

    /// Whether at least two terms of `sign` carry `literal`.
    fn is_shared(&self, literal: structure::BinaryLiteral, sign: TermSign) -> bool {
        self.shared.binary_search(&(literal, sign)).is_ok()
    }
}

fn select_bound_link<'a>(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    sides: exact::BoundSides,
    sign: TermSign,
    is_bin: bool,
    bounds_index: &'a flow_vub::VarBoundsIndex,
    shared: &SharedLiterals,
) -> Option<&'a flow_vub::VarBoundLink> {
    let x_star = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
    let mut best: Option<(bool, bool, f64, &'a flow_vub::VarBoundLink)> = None;

    for link in bounds_index.links(col) {
        if !structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage)
            || separate::join_validity(env.scope.validity, link.validity, env.scope.lineage)
                .is_none()
        {
            continue;
        }
        let is_shared = shared.is_shared(link.literal, sign);
        if is_bin && (link.literal.column == col || !is_shared) {
            continue;
        }
        let usable = match sign {
            TermSign::Positive => {
                if let Some((u0, u1)) = link.vub
                    && let Some((l0, l1)) = clamped_lower(&sides, link.vlb)
                {
                    u0 >= l0 && u1 >= l1 && u1 > u0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1);
                    e1 > e0
                } else {
                    false
                }
            }
            TermSign::Negative => {
                if let Some((u0, u1)) = link.vub {
                    let e0 = sides.exact_upper().map_or(u0, |hi| u0.min(i128::from(hi)));
                    let e1 = sides.exact_upper().map_or(u1, |hi| u1.min(i128::from(hi)));
                    e1 > e0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1);
                    e1 > e0
                } else {
                    false
                }
            }
        };
        if !usable {
            continue;
        }

        let has_vub = link.vub.is_some();
        let y_star = separate::literal_value(link.literal, env.relaxation.point);
        let slack = if let Some((u0, u1)) = link.vub {
            ((u0 as f64) + ((u1 - u0) as f64) * y_star - x_star).abs()
        } else if let Some((l0, l1)) = link.vlb {
            (x_star - ((l0 as f64) + ((l1 - l0) as f64) * y_star)).abs()
        } else {
            f64::INFINITY
        };

        let better = best
            .as_ref()
            .is_none_or(|(b_shared, b_vub, b_slack, b_link)| {
                is_shared
                    .cmp(b_shared)
                    .then_with(|| has_vub.cmp(b_vub))
                    .then_with(|| b_slack.total_cmp(&slack))
                    .then_with(|| b_link.literal.cmp(&link.literal))
                    == Ordering::Greater
            });
        if better {
            best = Some((is_shared, has_vub, slack, link));
        }
    }

    best.map(|(_, _, _, link)| link)
}

fn build_groups(
    env: &separate::SeparationEnv<'_>,
    arcs: Vec<PendingArc>,
    direct: BTreeMap<structure::BinaryLiteral, i128>,
) -> Option<Vec<FlowGroup>> {
    let mut merged: BTreeMap<structure::BinaryLiteral, FlowGroup> = BTreeMap::new();
    for arc in arcs {
        if arc.capacity <= 0 {
            continue;
        }
        let x_star = env
            .relaxation
            .point
            .get(arc.col.slot())
            .copied()
            .unwrap_or(0.0);
        let y_star = separate::literal_value(arc.literal, env.relaxation.point);
        let group = merged.entry(arc.literal).or_insert_with(|| FlowGroup {
            literal: arc.literal,
            terms: Vec::new(),
            capacity: 0,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: 0,
            l0_shift: Some(0),
            y_star,
            from_u0_star: 0.0,
            from_l0_star: Some(0.0),
            lower_premises: Vec::new(),
        });
        group.terms.push((arc.col, arc.mag));
        group.capacity = group.capacity.checked_add(arc.capacity)?;
        group.offset_gap = group.offset_gap.checked_add(arc.offset_gap)?;
        group.vlb_jump = group.vlb_jump.checked_add(arc.vlb_jump)?;
        group.u0_shift = group.u0_shift.checked_add(arc.u0_shift)?;
        group.from_u0_star += (arc.mag as f64) * x_star - (arc.u0_shift as f64);
        group.l0_shift = match (group.l0_shift, arc.l0_shift) {
            (Some(acc), Some(shift)) => Some(acc.checked_add(shift)?),
            _ => None,
        };
        group.from_l0_star = match (group.from_l0_star, arc.l0_shift) {
            (Some(acc), Some(shift)) => Some(acc + (arc.mag as f64) * x_star - (shift as f64)),
            _ => None,
        };
        if let Some(prem) = arc.lower_premise {
            group.lower_premises.push(prem);
        }
    }

    for (literal, mag) in direct {
        if mag <= 0 {
            continue;
        }
        let y_star = separate::literal_value(literal, env.relaxation.point);
        let group = merged.entry(literal).or_insert_with(|| FlowGroup {
            literal,
            terms: Vec::new(),
            capacity: 0,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: 0,
            l0_shift: Some(0),
            y_star,
            from_u0_star: 0.0,
            from_l0_star: Some(0.0),
            lower_premises: Vec::new(),
        });
        group.terms.push((literal.column, mag));
        group.capacity = group.capacity.checked_add(mag)?;
        group.vlb_jump = group.vlb_jump.checked_add(mag)?;
        let term_star = (mag as f64) * y_star;
        group.from_u0_star += term_star;
        group.from_l0_star = group.from_l0_star.map(|acc| acc + term_star);
    }

    let mut groups: Vec<FlowGroup> = merged.into_values().filter(|g| g.capacity > 0).collect();
    groups.sort_by_key(|g| g.literal);

    Some(groups)
}
