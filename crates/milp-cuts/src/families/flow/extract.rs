//! Sign-aware flow row extraction and group construction for generalized flow cover cuts.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover
//!   inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

pub(in crate::families) mod split;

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

/// Variable bounds of one arc, kept only for certificates.
#[derive(Clone, Copy, Debug)]
pub(super) struct LinkUse<'a> {
    link: &'a flow_vub::VarBoundLink,
    weight: i128,
    /// Whether the relaxation uses the variable lower bound.
    has_floor: bool,
}

#[derive(Clone, Debug)]
pub(super) struct FlowGroup<'a> {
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
    links: Vec<LinkUse<'a>>,
}

impl<'a> FlowGroup<'a> {
    /// Empty group of `literal`.
    fn at(env: &separate::SeparationEnv<'_>, literal: structure::BinaryLiteral) -> Self {
        Self {
            literal,
            terms: Vec::new(),
            capacity: 0,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: 0,
            l0_shift: Some(0),
            y_star: separate::literal_value(literal, env.relaxation.point),
            from_u0_star: 0.0,
            from_l0_star: Some(0.0),
            lower_premises: Vec::new(),
            links: Vec::new(),
        }
    }

    /// Adds `arc`, whose column is at `x_star`.
    fn add_arc(&mut self, arc: &PendingArc<'a>, x_star: f64) -> Option<()> {
        self.terms.push((arc.col, arc.mag));
        self.links.extend(arc.link);
        self.capacity = self.capacity.checked_add(arc.capacity)?;
        self.offset_gap = self.offset_gap.checked_add(arc.offset_gap)?;
        self.vlb_jump = self.vlb_jump.checked_add(arc.vlb_jump)?;
        self.u0_shift = self.u0_shift.checked_add(arc.u0_shift)?;
        self.from_u0_star += (arc.mag as f64) * x_star - (arc.u0_shift as f64);
        self.l0_shift = match (self.l0_shift, arc.l0_shift) {
            (Some(acc), Some(shift)) => Some(acc.checked_add(shift)?),
            _ => None,
        };
        self.from_l0_star = match (self.from_l0_star, arc.l0_shift) {
            (Some(acc), Some(shift)) => Some(acc + (arc.mag as f64) * x_star - (shift as f64)),
            _ => None,
        };
        self.lower_premises.extend(arc.lower_premise);
        Some(())
    }

    /// Adds `mag` times the literal itself.
    fn add_direct(&mut self, mag: i128) -> Option<()> {
        self.terms.push((self.literal.column, mag));
        self.capacity = self.capacity.checked_add(mag)?;
        self.vlb_jump = self.vlb_jump.checked_add(mag)?;
        let term_star = (mag as f64) * self.y_star;
        self.from_u0_star += term_star;
        self.from_l0_star = self.from_l0_star.map(|acc| acc + term_star);
        Some(())
    }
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

pub(super) struct RelaxedFlowRow<'a> {
    pub(super) inflows: Vec<FlowGroup<'a>>,
    pub(super) outflows: Vec<FlowGroup<'a>>,
    pub(super) slacks: Vec<SlackKind>,
    pub(super) rhs: i128,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
    /// Inflows replaced by their variable lower bound, kept only for certificates.
    inflow_floors: Vec<LinkUse<'a>>,
    /// Outflows split at their variable lower bound, kept only for certificates.
    outflow_floors: Vec<LinkUse<'a>>,
}

impl RelaxedFlowRow<'_> {
    pub(super) fn has_fractional_binary(&self, frac_tol: f64) -> bool {
        self.inflows
            .iter()
            .chain(self.outflows.iter())
            .any(|g| g.y_star > frac_tol && g.y_star < 1.0 - frac_tol)
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingArc<'a> {
    col: column::Id,
    mag: i128,
    literal: structure::BinaryLiteral,
    capacity: i128,
    offset_gap: i128,
    vlb_jump: i128,
    u0_shift: i128,
    l0_shift: Option<i128>,
    lower_premise: Option<(cut_proof::ColumnPremise, i128)>,
    link: Option<LinkUse<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TermSign {
    Negative,
    Positive,
}

impl TermSign {
    const fn of(coeff: i128) -> Self {
        if coeff > 0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

pub(super) fn extract_flow_row<'a>(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    bounds_index: &'a flow_vub::VarBoundsIndex,
    shared: &mut SharedLiterals,
) -> Option<RelaxedFlowRow<'a>> {
    shared.collect(env, base, bounds_index);
    let mut builder = RowBuilder {
        env,
        certified: env.is_certified_vipr(),
        inflow_arcs: Vec::new(),
        outflow_arcs: Vec::new(),
        direct_in: BTreeMap::new(),
        direct_out: BTreeMap::new(),
        row: RelaxedFlowRow {
            inflows: Vec::new(),
            outflows: Vec::new(),
            slacks: Vec::new(),
            rhs: base.derivation.upper(),
            row_premises: base.rows.clone(),
            col_premises: Vec::new(),
            validity: env.join_scope(base.validity)?,
            inflow_floors: Vec::new(),
            outflow_floors: Vec::new(),
        },
    };

    for (col, coeff) in base.derivation.terms() {
        let sides = *env.relaxation.col_sides.get(col.slot())?;
        if let Some(value) = env.fixed_value(col) {
            builder.fix(col, coeff, value)?;
            continue;
        }
        let sign = TermSign::of(coeff);
        let is_bin = env.is_binary(col);
        let term = FlowTerm {
            col,
            mag: coeff.checked_abs()?,
            sign,
            sides,
        };
        if let Some(link) = select_bound_link(env, col, sides, sign, is_bin, bounds_index, shared)
            && builder.relax_by_link(term, link)?
        {
            continue;
        }
        if is_bin {
            let literal = structure::BinaryLiteral::new(col, structure::BinaryPolarity::One);
            builder.add_direct(literal, sign, term.mag)?;
            continue;
        }
        // Sign-aware non-VUB relaxation: negative outflow accepts `(None, Some(hi))` without
        // requiring an exact lower bound; positive inflow requires an exact lower bound.
        relax_non_vub(
            col,
            coeff,
            sides.exact_lower(),
            sides.exact_upper(),
            &mut builder.row.rhs,
            &mut builder.row.slacks,
            &mut builder.row.col_premises,
        )?;
    }

    builder.finish()
}

/// Unfixed row term `±mag * col`.
#[derive(Clone, Copy)]
struct FlowTerm {
    col: column::Id,
    mag: i128,
    sign: TermSign,
    sides: exact::BoundSides,
}

/// Flow row under construction, before its arcs are grouped by literal.
struct RowBuilder<'a, 'e> {
    env: &'e separate::SeparationEnv<'e>,
    certified: bool,
    inflow_arcs: Vec<PendingArc<'a>>,
    outflow_arcs: Vec<PendingArc<'a>>,
    direct_in: BTreeMap<structure::BinaryLiteral, i128>,
    direct_out: BTreeMap<structure::BinaryLiteral, i128>,
    row: RelaxedFlowRow<'a>,
}

impl<'a> RowBuilder<'a, '_> {
    fn finish(self) -> Option<RelaxedFlowRow<'a>> {
        Some(RelaxedFlowRow {
            inflows: build_groups(self.env, self.inflow_arcs, self.direct_in)?,
            outflows: build_groups(self.env, self.outflow_arcs, self.direct_out)?,
            ..self.row
        })
    }

    fn fix(&mut self, col: column::Id, coeff: i128, value: i64) -> Option<()> {
        let product = coeff.checked_mul(i128::from(value))?;
        self.row.rhs = self.row.rhs.checked_sub(product)?;
        let side = if coeff > 0 {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        self.push_bound(col, side, value, coeff.abs());
        Some(())
    }

    fn push_bound(&mut self, col: column::Id, side: domain::Side, bound: i64, weight: i128) {
        let premise = cut_proof::ColumnPremise::new(col, side, bound);
        self.row.col_premises.push((premise, weight));
    }

    fn add_direct(
        &mut self,
        literal: structure::BinaryLiteral,
        sign: TermSign,
        mag: i128,
    ) -> Option<()> {
        let direct = match sign {
            TermSign::Positive => &mut self.direct_in,
            TermSign::Negative => &mut self.direct_out,
        };
        let entry = direct.entry(literal).or_insert(0);
        *entry = entry.checked_add(mag)?;
        Some(())
    }

    /// Relaxes `term` by the variable bounds of `link`, returning whether one applied.
    fn relax_by_link(&mut self, term: FlowTerm, link: &'a flow_vub::VarBoundLink) -> Option<bool> {
        let Some(joined) =
            separate::join_validity(self.row.validity, link.validity, self.env.scope.lineage)
        else {
            return Some(false);
        };
        let is_arc = match term.sign {
            TermSign::Positive => self.add_inflow_arc(term, link)?,
            TermSign::Negative => self.add_outflow_arc(term, link)?,
        };
        let applied = is_arc || self.add_floor(term, link)?;
        if applied {
            self.row.validity = joined;
        }

        Some(applied)
    }

    fn push_vub_premises(&mut self, link: &flow_vub::VarBoundLink, mag: i128) -> Option<()> {
        push_scaled_rows(&mut self.row.row_premises, &link.vub_rows, mag)?;
        push_scaled_cols(&mut self.row.col_premises, &link.vub_cols, mag)
    }

    fn push_vlb_premises(&mut self, link: &flow_vub::VarBoundLink, mag: i128) -> Option<()> {
        push_scaled_rows(&mut self.row.row_premises, &link.vlb_rows, mag)?;
        push_scaled_cols(&mut self.row.col_premises, &link.vlb_cols, mag)
    }

    /// Adds an inflow between its lower bound and its variable upper bound, when those are ordered.
    fn add_inflow_arc(&mut self, term: FlowTerm, link: &'a flow_vub::VarBoundLink) -> Option<bool> {
        let FlowTerm {
            col, mag, sides, ..
        } = term;
        let (Some((u0, u1)), Some((l0, l1))) =
            (link.vub, clamped_lower(&sides, link.vlb, self.certified))
        else {
            return Some(false);
        };
        if u0 < l0 || u1 < l1 || u1 <= u0 {
            return Some(false);
        }
        self.push_vub_premises(link, mag)?;
        if link.vlb.is_some() {
            self.push_vlb_premises(link, mag)?;
        }
        let l0_w = mag.checked_mul(l0)?;
        let l1_w = mag.checked_mul(l1)?;
        let u0_w = mag.checked_mul(u0)?;
        let u1_w = mag.checked_mul(u1)?;
        self.row.rhs = self.row.rhs.checked_sub(l0_w)?;
        if let Some(lo) = sides.exact_lower().filter(|&lo| i128::from(lo) == l0) {
            self.push_bound(col, domain::Side::Lower, lo, mag);
        }
        self.inflow_arcs.push(PendingArc {
            col,
            mag,
            literal: link.literal,
            capacity: u1_w.checked_sub(u0_w)?,
            offset_gap: u0_w.checked_sub(l0_w)?,
            vlb_jump: l1_w.checked_sub(l0_w)?.max(0),
            u0_shift: u0_w,
            l0_shift: Some(l0_w),
            lower_premise: None,
            link: self.certified.then_some(LinkUse {
                link,
                weight: mag,
                has_floor: link.vlb.is_some_and(|(at_zero, _)| at_zero == l0),
            }),
        });

        Some(true)
    }

    /// Adds an outflow below its variable upper bound, when that bound still switches it.
    fn add_outflow_arc(
        &mut self,
        term: FlowTerm,
        link: &'a flow_vub::VarBoundLink,
    ) -> Option<bool> {
        let FlowTerm {
            col, mag, sides, ..
        } = term;
        let Some((u0, u1)) = link.vub else {
            return Some(false);
        };
        let (eff_u0, eff_u1) = clamp_vub(&sides, u0, u1, self.certified);
        if eff_u1 <= eff_u0 {
            return Some(false);
        }
        self.push_vub_premises(link, mag)?;
        if let Some(hi) = sides.exact_upper().filter(|&hi| i128::from(hi) < u1) {
            self.push_bound(col, domain::Side::Upper, hi, mag);
        }
        let u0_w = mag.checked_mul(eff_u0)?;
        let u1_w = mag.checked_mul(eff_u1)?;
        self.row.rhs = self.row.rhs.checked_add(u0_w)?;
        let l0_shift = match sides.exact_lower().map(i128::from) {
            Some(l0) => Some(mag.checked_mul(l0.min(eff_u0))?),
            None => None,
        };
        let lower_premise = sides
            .exact_lower()
            .filter(|&lo| i128::from(lo) <= eff_u0)
            .map(|lo| {
                let premise = cut_proof::ColumnPremise::new(col, domain::Side::Lower, lo);
                (premise, mag)
            });
        self.outflow_arcs.push(PendingArc {
            col,
            mag,
            literal: link.literal,
            capacity: u1_w.checked_sub(u0_w)?,
            offset_gap: 0,
            vlb_jump: 0,
            u0_shift: u0_w,
            l0_shift,
            lower_premise,
            link: self.certified.then_some(LinkUse {
                link,
                weight: mag,
                has_floor: false,
            }),
        });

        Some(true)
    }

    /// Replaces a term by its variable lower bound, when that bound still switches it.
    fn add_floor(&mut self, term: FlowTerm, link: &'a flow_vub::VarBoundLink) -> Option<bool> {
        let FlowTerm {
            col,
            mag,
            sign,
            sides,
        } = term;
        let Some((l0, l1)) = link.vlb else {
            return Some(false);
        };
        let (eff_l0, eff_l1) = clamp_vlb(&sides, l0, l1, self.certified);
        if eff_l1 <= eff_l0 {
            return Some(false);
        }
        self.push_vlb_premises(link, mag)?;
        if let Some(lo) = sides.exact_lower().filter(|&lo| i128::from(lo) == eff_l0)
            && eff_l0 > l0
        {
            self.push_bound(col, domain::Side::Lower, lo, mag);
        }
        let l0_w = mag.checked_mul(eff_l0)?;
        let jump = mag.checked_mul(eff_l1.checked_sub(eff_l0)?)?;
        let floor = self.certified.then_some(LinkUse {
            link,
            weight: mag,
            has_floor: true,
        });
        self.add_direct(link.literal, sign, jump)?;
        match sign {
            TermSign::Positive => {
                self.row.rhs = self.row.rhs.checked_sub(l0_w)?;
                self.row.inflow_floors.extend(floor);
            }
            TermSign::Negative => {
                self.row.rhs = self.row.rhs.checked_add(l0_w)?;
                self.row.outflow_floors.extend(floor);
                self.row.slacks.push(SlackKind::VlbResidual {
                    column: col,
                    magnitude: mag,
                    literal: link.literal,
                    l0: l0_w,
                    l_jump: jump,
                });
            }
        }

        Some(true)
    }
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

// Cutting a variable bound off at a column bound strictly between its two values holds for a binary
// switch, but follows from no linear combination. Certified separation therefore keeps one of the
// two bounds as it is.

fn clamped_lower(
    sides: &exact::BoundSides,
    vlb: Option<(i128, i128)>,
    certified: bool,
) -> Option<(i128, i128)> {
    match (sides.exact_lower().map(i128::from), vlb) {
        (Some(glob), Some((l0, _))) if certified && l0 < glob => Some((glob, glob)),
        (Some(glob), Some((l0, l1))) => Some((glob.max(l0), glob.max(l1))),
        (Some(glob), None) => Some((glob, glob)),
        (None, Some((l0, l1))) => Some((l0, l1)),
        (None, None) => None,
    }
}

fn clamp_vlb(sides: &exact::BoundSides, l0: i128, l1: i128, certified: bool) -> (i128, i128) {
    match sides.exact_lower().map(i128::from) {
        Some(glob) if certified && l0 < glob && glob < l1 => (l0, l1),
        Some(glob) => (glob.max(l0), glob.max(l1)),
        None => (l0, l1),
    }
}

fn clamp_vub(sides: &exact::BoundSides, u0: i128, u1: i128, certified: bool) -> (i128, i128) {
    match sides.exact_upper().map(i128::from) {
        Some(glob) if certified && u0 < glob && glob < u1 => (u0, u1),
        Some(glob) => (u0.min(glob), u1.min(glob)),
        None => (u0, u1),
    }
}

/// Packed `(literal, sign)` keys carried by at least two same-sign terms of one base, sorted for
/// binary search; both buffers are reused across the bases of one separation call.
#[derive(Default)]
pub(super) struct SharedLiterals {
    keys: Vec<u64>,
    shared: Vec<u64>,
}

impl SharedLiterals {
    /// One integer per literal and sign.
    fn key(literal: structure::BinaryLiteral, sign: TermSign) -> u64 {
        let is_one = literal.polarity == structure::BinaryPolarity::One;
        (u64::from(literal.column.get()) << 2)
            | (u64::from(is_one) << 1)
            | u64::from(sign == TermSign::Positive)
    }

    fn collect(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        base: &separate::BaseInequality,
        bounds_index: &flow_vub::VarBoundsIndex,
    ) {
        self.keys.clear();
        for (col, coeff) in base.derivation.terms() {
            let sign = TermSign::of(coeff);
            // `links(col)` holds at most one link per literal and never a literal on `col` itself,
            // so every valid link and the column's own literal are distinct per term.
            self.keys.extend(
                bounds_index
                    .links(col)
                    .iter()
                    .filter(|link| {
                        structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage)
                    })
                    .map(|link| Self::key(link.literal, sign)),
            );
            if separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col) {
                let lit = structure::BinaryLiteral::new(col, structure::BinaryPolarity::One);
                self.keys.push(Self::key(lit, sign));
            }
        }
        self.keys.sort_unstable();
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
        self.shared.binary_search(&Self::key(literal, sign)).is_ok()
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
    let certified = env.is_certified_vipr();
    let x_star = env.relaxation.value(col);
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
                    && let Some((l0, l1)) = clamped_lower(&sides, link.vlb, certified)
                {
                    u0 >= l0 && u1 >= l1 && u1 > u0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1, certified);
                    e1 > e0
                } else {
                    false
                }
            }
            TermSign::Negative => {
                if let Some((u0, u1)) = link.vub {
                    let (e0, e1) = clamp_vub(&sides, u0, u1, certified);
                    e1 > e0
                } else if let Some((l0, l1)) = link.vlb {
                    let (e0, e1) = clamp_vlb(&sides, l0, l1, certified);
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

/// Groups `arcs` and `direct` terms by literal, ascending, arcs first within a group.
fn build_groups<'a>(
    env: &separate::SeparationEnv<'_>,
    mut arcs: Vec<PendingArc<'a>>,
    direct: BTreeMap<structure::BinaryLiteral, i128>,
) -> Option<Vec<FlowGroup<'a>>> {
    arcs.retain(|arc| arc.capacity > 0);
    // Stable, so that the arcs of a literal keep their order.
    arcs.sort_by_key(|arc| arc.literal);
    let mut direct = direct.into_iter().filter(|&(_, mag)| mag > 0).peekable();
    let mut groups = Vec::new();
    for run in arcs.chunk_by(|l, r| l.literal == r.literal) {
        let Some(literal) = run.first().map(|arc| arc.literal) else {
            continue;
        };
        while let Some((alone, mag)) = direct.next_if(|&(at, _)| at < literal) {
            let mut group = FlowGroup::at(env, alone);
            group.add_direct(mag)?;
            groups.push(group);
        }
        let mut group = FlowGroup::at(env, literal);
        group.terms.reserve(run.len());
        for arc in run {
            group.add_arc(arc, env.relaxation.value(arc.col))?;
        }
        if let Some((_, mag)) = direct.next_if(|&(at, _)| at == literal) {
            group.add_direct(mag)?;
        }
        groups.push(group);
    }
    for (alone, mag) in direct {
        let mut group = FlowGroup::at(env, alone);
        group.add_direct(mag)?;
        groups.push(group);
    }

    Some(groups)
}
