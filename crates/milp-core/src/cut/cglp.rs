//! Compact localized lift-and-project disjunctive cutting planes.
//!
//! Separates split cuts over single integer variable disjunctions `x_k <= floor \/ x_k >= ceil`
//! on bounded local submatrices around each fractional integer variable, rationalizing the dual
//! multiplier solution into exact `i128` split certificates.
//!
//! # References
//!
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols (1993). A lift-and-project cutting plane
//!   algorithm for mixed 0-1 programs. Mathematical Programming 58(1-3):295-324.
//! - Egon Balas, Michael Perregaard (2003). A precise correspondence between lift-and-project cuts,
//!   simple disjunctive cuts, and mixed integer Gomory cuts for 0-1 MIPs. Mathematical Programming
//!   94(2-3):221-245.
//! - Michael Perregaard, Egon Balas (2001). Generating cuts from multiple-term disjunctions.
//!   In IPCO 2001, Lecture Notes in Computer Science 2081, Springer, pp. 348-360.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use milp_simplex::engine::settings as engine_settings;
use milp_simplex::model::builder;
use milp_simplex::{
    bound, coefficient, column as engine_column, engine, outcome, row, solve, term,
};

use crate::certificate::{self, derivation};
use crate::control::work;
use crate::cut::{self, exact, gomory, pool, separation};
use crate::lp::row as lp_row;
use crate::lp::{self, boxes, column, formulation, map, vertex};
use crate::model::column as core_column;
use crate::space::validity;

const MAX_DISJUNCTIONS: usize = 12;
const MAX_SMALL_DISJUNCTIONS: usize = 10;
const MAX_CGLP_ROWS: usize = 64;
const MAX_CGLP_COLS: usize = 128;
const EXPANDED_CGLP_COLS: usize = 196;
const MAX_MEDIUM_ROWS: usize = 600;
const MAX_SMALL_ROWS: usize = 1_000;
const MAX_CAND_ROW_LEN: usize = 256;
const MAX_PIVOTS: u32 = 256;
const MAX_SMALL_PIVOTS: u32 = 128;
const STALL_AFTER_ZERO: usize = 6;
const MAX_SLACK: f64 = 0.5;
const TIGHT_SLACK: f64 = 1e-4;
const MIN_FRAC: f64 = 0.05;
const MIN_EFFICACY: f64 = 1e-3;
const MAX_DYNAMISM: u64 = 1_000_000;
const MAX_SUPPORT: usize = 250;
const MAX_ROW_COEFF: i64 = 1_i64 << 30;
const RELAXED_TARGET: i128 = 1_i128 << 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitDomain {
    BinaryZeroOne,
    IntegerFloorCeil { floor: i64, ceil: i64 },
}

impl SplitDomain {
    fn bounds(self) -> (i64, i64) {
        match self {
            SplitDomain::BinaryZeroOne => (0, 1),
            SplitDomain::IntegerFloorCeil { floor, ceil } => (floor, ceil),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Disjunction {
    column: column::Id,
    domain: SplitDomain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormKind {
    Structural,
    #[cfg(test)]
    AllMultipliers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisjunctionStop {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "policy variant for disabling early stall cutoff")
    )]
    Unlimited,
    StallAfterZero(usize),
}

impl DisjunctionStop {
    fn stops(self, zero_streak: usize) -> bool {
        match self {
            DisjunctionStop::Unlimited => false,
            DisjunctionStop::StallAfterZero(limit) => zero_streak >= limit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColLimit {
    Standard,
    Expanded(usize),
}

impl ColLimit {
    fn cols(self) -> usize {
        match self {
            ColLimit::Standard => MAX_CGLP_COLS,
            ColLimit::Expanded(limit) => limit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LpScale {
    Small,
    Large,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PivotCap {
    Standard,
    Small(u32),
}

impl PivotCap {
    fn pivots(self) -> u32 {
        match self {
            PivotCap::Standard => MAX_PIVOTS,
            PivotCap::Small(limit) => limit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TightBucket {
    Tight,
    Slack,
}

impl TightBucket {
    fn of(slack: f64) -> TightBucket {
        if slack <= TIGHT_SLACK {
            TightBucket::Tight
        } else {
            TightBucket::Slack
        }
    }
}

/// Exact replayable proof trace for a lift-and-project split cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitTrace {
    validity: validity::Validity,
    disjunction: Vec<(column::Id, i128)>,
    disjunction_rhs: i128,
    arms: [ArmTrace; 2],
    alpha: Vec<(column::Id, i128)>,
    beta: i128,
    relaxed: Option<exact::RelaxedTrace>,
}

impl SplitTrace {
    /// Returns the validity scope over which this split cut holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Reconstructs the exact two-arm split derivation for certificate output, if all premises
    /// remain mapped in `formulation`.
    pub(crate) fn stated(
        &self,
        formulation: &formulation::Formulation,
    ) -> Option<derivation::Split> {
        let rows = gomory::RowMap::from_formulation(formulation, BTreeMap::new());
        let build_arm = |trace: &ArmTrace| -> Option<Vec<(derivation::Premised, i128)>> {
            let mut weights = Vec::new();
            if trace.assumed > 0 {
                weights.push((derivation::Premised::Assumed, trace.assumed));
            }
            for &(row_id, side, cut_ref, weight) in &trace.rows {
                if weight <= 0 {
                    continue;
                }
                let listed = rows.get(&row_id)?;
                let named = match listed.origin() {
                    lp_row::Origin::Problem(problem) => certificate::Named::Problem(problem),
                    lp_row::Origin::Cut => {
                        if side != bound::Side::Upper {
                            return None;
                        }
                        certificate::Named::Record(cut_ref?)
                    }
                };
                weights.push((
                    derivation::Premised::Row {
                        row: named,
                        side,
                        divisor: 1,
                        value: trace_row_bound(listed, side, &trace.row_bounds, row_id)?,
                    },
                    weight,
                ));
            }
            for &(col, side, value, weight) in &trace.columns {
                if weight <= 0 {
                    continue;
                }
                add_premise_weight(
                    &mut weights,
                    derivation::Premised::Column {
                        column: col.problem(),
                        side,
                        value,
                    },
                    weight,
                )?;
            }
            Some(weights)
        };

        let [arm0, arm1] = &self.arms;
        let mut first = build_arm(arm0)?;
        let mut second = build_arm(arm1)?;
        let implied = match &self.relaxed {
            None => derivation::Halfspace::new(
                self.alpha
                    .iter()
                    .map(|&(id, coeff)| (id.problem(), coeff))
                    .collect(),
                self.beta,
            ),
            Some(relaxed) => {
                let d = relaxed.divisor();
                if d <= 1 {
                    return None;
                }
                let mut final_terms = Vec::new();
                let mut final_upper = self.beta;
                for &(col, coeff) in &self.alpha {
                    let q_lo = coeff.div_euclid(d);
                    let r_lo = coeff.checked_sub(q_lo.checked_mul(d)?)?;
                    if r_lo == 0 {
                        if q_lo != 0 {
                            final_terms.push((col.problem(), coeff));
                        }
                        continue;
                    }
                    let pos = relaxed
                        .bounds()
                        .binary_search_by_key(&col, |(id, ..)| *id)
                        .ok()?;
                    let &(_, side, bound_val) = relaxed.bounds().get(pos)?;
                    let (q, r, weight) = match side {
                        bound::Side::Lower => (q_lo, r_lo, r_lo),
                        bound::Side::Upper => {
                            let r = r_lo.checked_sub(d)?;
                            (q_lo.checked_add(1)?, r, r.checked_neg()?)
                        }
                    };
                    if weight <= 0 {
                        return None;
                    }
                    let premise = derivation::Premised::Column {
                        column: col.problem(),
                        side,
                        value: bound_val,
                    };
                    add_premise_weight(&mut first, premise, weight)?;
                    add_premise_weight(&mut second, premise, weight)?;
                    final_upper = final_upper.checked_sub(r.checked_mul(i128::from(bound_val))?)?;
                    if q != 0 {
                        final_terms.push((col.problem(), d.checked_mul(q)?));
                    }
                }
                if final_terms.is_empty() {
                    return None;
                }
                derivation::Halfspace::new(final_terms, final_upper)
            }
        };

        Some(derivation::Split::new(
            derivation::Halfspace::new(
                self.disjunction
                    .iter()
                    .filter(|(_, coeff)| *coeff != 0)
                    .map(|&(id, coeff)| (id.problem(), coeff))
                    .collect(),
                self.disjunction_rhs,
            ),
            [
                derivation::Arm::new(1, first),
                derivation::Arm::new(1, second),
            ],
            implied,
        ))
    }

    pub(crate) fn replay_matches(
        &self,
        formulation: &formulation::Formulation,
        boxes: &boxes::Boxes,
        cut: &cut::Cut,
    ) -> bool {
        if self.validity != boxes.validity() {
            return false;
        }
        let rows = gomory::RowMap::from_formulation(formulation, BTreeMap::new());
        let arms_admitted = self.arms.iter().all(|arm| {
            arm.columns.iter().all(|&(col, side, val, weight)| {
                weight > 0 && column_side_holds(boxes, col, side, val)
            }) && arm.rows.iter().all(|&(row_id, side, _, weight)| {
                let Some(listed) = rows.get(&row_id) else {
                    return false;
                };
                let cut_ok = match listed.origin() {
                    lp_row::Origin::Problem(_) => true,
                    lp_row::Origin::Cut => {
                        side == bound::Side::Upper && rows.compatible_with(listed, boxes)
                    }
                };
                let Some(recorded) = arm
                    .row_bounds
                    .iter()
                    .find(|&&((id, s), _)| id == row_id && s == side)
                    .map(|&(_, val)| val)
                else {
                    return false;
                };
                weight > 0 && cut_ok && row_side_holds(boxes, row_id, side, recorded)
            })
        });
        if !arms_admitted {
            return false;
        }
        let Some(deriv) = exact::Derivation::new(self.alpha.iter().copied(), self.beta) else {
            return false;
        };
        let rebuilt = match &self.relaxed {
            Some(relaxed) => {
                deriv.apply_relaxed_trace(cut::Family::Gomory, formulation.map(), boxes, relaxed)
            }
            None => deriv.cut(cut::Family::Gomory, formulation.map(), boxes),
        };
        rebuilt
            .is_some_and(|rebuilt| rebuilt.terms() == cut.terms() && rebuilt.upper() == cut.upper())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ArmTrace {
    assumed: i128,
    rows: Vec<(row::Id, bound::Side, Option<cut::RowRef>, i128)>,
    row_bounds: Vec<((row::Id, bound::Side), i64)>,
    columns: Vec<(column::Id, bound::Side, i64, i128)>,
}

fn trace_row_bound(
    _row: &lp_row::Row,
    side: bound::Side,
    bounds: &[((row::Id, bound::Side), i64)],
    id: row::Id,
) -> Option<i64> {
    bounds
        .iter()
        .find(|&&((listed, s), _)| listed == id && s == side)
        .map(|&(_, value)| value)
}

fn add_premise_weight(
    list: &mut Vec<(derivation::Premised, i128)>,
    premise: derivation::Premised,
    weight: i128,
) -> Option<()> {
    if let Some((_, existing)) = list.iter_mut().find(|(p, _)| *p == premise) {
        *existing = existing.checked_add(weight)?;
    } else {
        list.push((premise, weight));
    }
    Some(())
}

fn column_side_holds(boxes: &boxes::Boxes, col: column::Id, side: bound::Side, val: i64) -> bool {
    let Some((lo, hi)) = boxes.column_sides(col) else {
        return false;
    };
    let steering = boxes.column_steering(col);
    match side {
        bound::Side::Lower => !steering.lower && lo == core_column::Side::Finite(val),
        bound::Side::Upper => !steering.upper && hi == core_column::Side::Finite(val),
    }
}

fn row_side_holds(boxes: &boxes::Boxes, row_id: row::Id, side: bound::Side, val: i64) -> bool {
    let Some(range) = boxes.row(row_id) else {
        return false;
    };
    let steering = boxes.row_steering(row_id);
    match side {
        bound::Side::Lower => !steering.lower && range.lower() == val,
        bound::Side::Upper => !steering.upper && range.upper() == val,
    }
}

#[derive(Clone, Debug)]
struct LocalRow {
    id: row::Id,
    side: bound::Side,
    cut_ref: Option<cut::RowRef>,
    terms: Vec<(column::Id, i64)>,
    rhs: i64,
    bound_val: i64,
    slack: f64,
    max_abs: i64,
}

#[derive(Clone, Copy, Debug)]
struct ColBounds {
    lower: Option<i64>,
    upper: Option<i64>,
}

/// Compact localized lift-and-project separator over single integer disjunctions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cglp<'a> {
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
    weights: work::Weights,
}

impl<'a> Cglp<'a> {
    pub(crate) fn new(
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
        weights: work::Weights,
    ) -> Cglp<'a> {
        Cglp {
            boxes,
            point,
            weights,
        }
    }

    #[cfg(test)]
    pub(crate) fn separate(&self, lp: &lp::NodeLp) -> separation::Separated {
        self.separate_with_gomory(lp, &[])
    }

    pub(crate) fn separate_with_gomory(
        &self,
        lp: &lp::NodeLp,
        gomory_cuts: &[cut::Cut],
    ) -> separation::Separated {
        let formulation = lp.formulation();
        let lp_rows = formulation.rows().len();
        let map = formulation.map();
        let (rows, col_to_rows, touched_prep) = self.collect_active_rows(lp);
        if rows.len() < 2 {
            return separation::Separated::charging(Vec::new(), touched_prep, work::Units::new(0));
        }

        let scale = match lp_rows <= MAX_SMALL_ROWS {
            true => LpScale::Small,
            false => LpScale::Large,
        };
        let col_limit = match lp_rows <= MAX_MEDIUM_ROWS {
            true => ColLimit::Expanded(EXPANDED_CGLP_COLS),
            false => ColLimit::Standard,
        };
        let pivot_cap = match scale {
            LpScale::Small => PivotCap::Small(MAX_SMALL_PIVOTS),
            LpScale::Large => PivotCap::Standard,
        };
        let max_disjunctions = match scale {
            LpScale::Small => MAX_SMALL_DISJUNCTIONS,
            LpScale::Large => MAX_DISJUNCTIONS,
        };
        let stop_policy = DisjunctionStop::StallAfterZero(STALL_AFTER_ZERO);
        let disjunctions = self.select_disjunctions(map, &col_to_rows);
        if disjunctions.is_empty() {
            return separation::Separated::charging(Vec::new(), touched_prep, work::Units::new(0));
        }

        let mut cuts = Vec::new();
        let mut seen: BTreeSet<(Vec<(column::Id, i64)>, i64)> = match scale {
            LpScale::Small => gomory_cuts
                .iter()
                .map(|cut| (cut.terms().to_vec(), cut.upper()))
                .collect(),
            LpScale::Large => BTreeSet::new(),
        };
        let mut touched = touched_prep;
        let mut engine_work = work::Units::new(0);
        let mut zero_streak = 0_usize;

        for disjunction in disjunctions.into_iter().take(max_disjunctions) {
            if stop_policy.stops(zero_streak) {
                break;
            }
            let (local_rows, local_cols, local_touched) =
                self.extract_submatrix(disjunction.column, &rows, &col_to_rows, col_limit);
            touched = touched.saturating_add(local_touched);
            if local_rows.len() < 2 || local_cols.len() < 2 {
                continue;
            }
            let (cut_opt, sub_work, sub_touched) = self.solve_disjunction(
                disjunction,
                &local_rows,
                &local_cols,
                formulation,
                (NormKind::Structural, pivot_cap),
            );
            touched = touched.saturating_add(sub_touched);
            engine_work = engine_work.add(sub_work);
            if let Some(cut) = cut_opt
                && seen.insert((cut.terms().to_vec(), cut.upper()))
            {
                cuts.push(cut);
                zero_streak = 0;
            } else {
                zero_streak = zero_streak.saturating_add(1);
            }
        }

        separation::Separated::charging(cuts, touched, engine_work)
    }

    fn collect_active_rows(
        &self,
        lp: &lp::NodeLp,
    ) -> (Vec<LocalRow>, BTreeMap<column::Id, Vec<usize>>, u64) {
        let formulation = lp.formulation();
        let mut rows = Vec::new();
        let mut col_to_rows: BTreeMap<column::Id, Vec<usize>> = BTreeMap::new();
        let mut touched = 0_u64;

        for row in formulation.rows() {
            let len = row.terms().len();
            if len == 0 || len > MAX_CAND_ROW_LEN {
                continue;
            }
            touched = touched.saturating_add(len as u64);
            let cut_ref = match row.origin() {
                lp_row::Origin::Problem(_) => None,
                lp_row::Origin::Cut => {
                    let Some(cut_ref) = lp.record_of(row.id()) else {
                        continue;
                    };
                    if row
                        .validity()
                        .join_along(self.boxes.validity(), lp.lineage())
                        != Some(self.boxes.validity())
                    {
                        continue;
                    }
                    Some(cut_ref)
                }
            };
            let Some(range) = self.boxes.row(row.id()) else {
                continue;
            };
            let steering = self.boxes.row_steering(row.id());
            let activity: f64 = row
                .terms()
                .iter()
                .map(|&(id, coeff)| (coeff as f64) * self.point.value(id))
                .sum();
            if !activity.is_finite() {
                continue;
            }
            let max_term = row
                .terms()
                .iter()
                .map(|&(_, coeff)| coeff.saturating_abs())
                .max()
                .unwrap_or(0);
            if max_term > MAX_ROW_COEFF {
                continue;
            }

            if !steering.upper && range.upper().saturating_abs() <= MAX_ROW_COEFF {
                let slack = (range.upper() as f64 - activity).max(0.0);
                if slack <= MAX_SLACK {
                    let idx = rows.len();
                    let terms: Vec<(column::Id, i64)> = row.terms().to_vec();
                    for &(col, _) in &terms {
                        col_to_rows.entry(col).or_default().push(idx);
                    }
                    rows.push(LocalRow {
                        id: row.id(),
                        side: bound::Side::Upper,
                        cut_ref,
                        terms,
                        rhs: range.upper(),
                        bound_val: range.upper(),
                        slack,
                        max_abs: max_term.max(range.upper().saturating_abs()),
                    });
                }
            }

            if cut_ref.is_none()
                && !steering.lower
                && range.lower().saturating_abs() <= MAX_ROW_COEFF
            {
                let slack = (activity - range.lower() as f64).max(0.0);
                if slack <= MAX_SLACK {
                    let Some(neg_rhs) = range.lower().checked_neg() else {
                        continue;
                    };
                    let Some(neg_terms) = row
                        .terms()
                        .iter()
                        .map(|&(id, coeff)| Some((id, coeff.checked_neg()?)))
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    let idx = rows.len();
                    for &(col, _) in &neg_terms {
                        col_to_rows.entry(col).or_default().push(idx);
                    }
                    rows.push(LocalRow {
                        id: row.id(),
                        side: bound::Side::Lower,
                        cut_ref: None,
                        terms: neg_terms,
                        rhs: neg_rhs,
                        bound_val: range.lower(),
                        slack,
                        max_abs: max_term.max(neg_rhs.saturating_abs()),
                    });
                }
            }
        }

        for list in col_to_rows.values_mut() {
            list.sort_by(|&left, &right| {
                let l = rows.get(left);
                let r = rows.get(right);
                match (l, r) {
                    (Some(l), Some(r)) => TightBucket::of(l.slack)
                        .cmp(&TightBucket::of(r.slack))
                        .then_with(|| l.slack.total_cmp(&r.slack))
                        .then_with(|| l.terms.len().cmp(&r.terms.len()))
                        .then_with(|| l.id.cmp(&r.id))
                        .then_with(|| left.cmp(&right)),
                    _ => left.cmp(&right),
                }
            });
        }

        (rows, col_to_rows, touched)
    }

    fn select_disjunctions(
        &self,
        map: &map::Map,
        col_to_rows: &BTreeMap<column::Id, Vec<usize>>,
    ) -> Vec<Disjunction> {
        let mut candidates: Vec<(Disjunction, f64)> = map
            .columns()
            .filter_map(|(col, integrality)| {
                if integrality != core_column::Integrality::Integer {
                    return None;
                }
                let val = self.point.value(col);
                if !val.is_finite() {
                    return None;
                }
                let floor_f = val.floor();
                let frac = val - floor_f;
                if !(MIN_FRAC..=1.0 - MIN_FRAC).contains(&frac)
                    || floor_f.abs() > MAX_ROW_COEFF as f64
                {
                    return None;
                }
                let floor = floor_f as i64;
                let ceil = floor.checked_add(1)?;
                if ceil.saturating_abs() > MAX_ROW_COEFF {
                    return None;
                }
                let (lo, hi) = self.boxes.column_sides(col)?;
                let steering = self.boxes.column_steering(col);
                if !steering.lower
                    && let core_column::Side::Finite(l) = lo
                    && floor < l
                {
                    return None;
                }
                if !steering.upper
                    && let core_column::Side::Finite(h) = hi
                    && ceil > h
                {
                    return None;
                }
                let domain = if !steering.lower
                    && !steering.upper
                    && lo == core_column::Side::Finite(0)
                    && hi == core_column::Side::Finite(1)
                    && floor == 0
                    && ceil == 1
                {
                    SplitDomain::BinaryZeroOne
                } else {
                    SplitDomain::IntegerFloorCeil { floor, ceil }
                };
                let deg = col_to_rows.get(&col).map_or(0, Vec::len);
                if deg == 0 {
                    return None;
                }
                let score = frac * (1.0 - frac) * (1.0 + deg as f64);
                Some((
                    Disjunction {
                        column: col,
                        domain,
                    },
                    score,
                ))
            })
            .collect();

        candidates.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.column.cmp(&right.0.column))
        });
        candidates
            .into_iter()
            .take(MAX_DISJUNCTIONS)
            .map(|(disjunction, _)| disjunction)
            .collect()
    }

    fn extract_submatrix(
        &self,
        disjunction_col: column::Id,
        rows: &[LocalRow],
        col_to_rows: &BTreeMap<column::Id, Vec<usize>>,
        col_limit: ColLimit,
    ) -> (Vec<LocalRow>, Vec<column::Id>, u64) {
        let max_cols = col_limit.cols();
        let mut selected_rows: Vec<usize> = Vec::new();
        let mut seen_rows: BTreeSet<usize> = BTreeSet::new();
        let mut local_cols: BTreeSet<column::Id> = BTreeSet::from([disjunction_col]);
        let mut visited_cols: BTreeSet<column::Id> = BTreeSet::from([disjunction_col]);
        let mut queue: VecDeque<column::Id> = VecDeque::from([disjunction_col]);
        let mut touched = 0_u64;

        while let Some(col) = queue.pop_front() {
            if selected_rows.len() >= MAX_CGLP_ROWS {
                break;
            }
            let Some(adj) = col_to_rows.get(&col) else {
                continue;
            };
            let mut newly_added: Vec<(column::Id, f64)> = Vec::new();
            for &row_idx in adj {
                if selected_rows.len() >= MAX_CGLP_ROWS {
                    break;
                }
                if seen_rows.contains(&row_idx) {
                    continue;
                }
                let Some(row) = rows.get(row_idx) else {
                    continue;
                };
                touched = touched.saturating_add(row.terms.len() as u64);
                let added = row
                    .terms
                    .iter()
                    .filter(|&&(c, _)| !local_cols.contains(&c))
                    .count();
                if local_cols.len().saturating_add(added) > max_cols {
                    continue;
                }
                for &(c, _) in &row.terms {
                    if local_cols.insert(c) && visited_cols.insert(c) {
                        let val = self.point.value(c);
                        let frac = val - val.floor();
                        let score = if frac.is_finite() {
                            frac * (1.0 - frac)
                        } else {
                            0.0
                        };
                        newly_added.push((c, score));
                    }
                }
                seen_rows.insert(row_idx);
                selected_rows.push(row_idx);
            }
            newly_added.sort_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            for (c, _) in newly_added {
                queue.push_back(c);
            }
        }

        let out_rows = selected_rows
            .into_iter()
            .filter_map(|idx| rows.get(idx).cloned())
            .collect();
        let out_cols = local_cols.into_iter().collect();

        (out_rows, out_cols, touched)
    }

    fn col_bounds(&self, col: column::Id) -> Option<ColBounds> {
        let (lo_side, hi_side) = self.boxes.column_sides(col)?;
        let steering = self.boxes.column_steering(col);
        let lower = match (!steering.lower, lo_side) {
            (true, core_column::Side::Finite(val)) if val.saturating_abs() <= MAX_ROW_COEFF => {
                Some(val)
            }
            (true, core_column::Side::Finite(_)) => return None,
            _ => None,
        };
        let upper = match (!steering.upper, hi_side) {
            (true, core_column::Side::Finite(val)) if val.saturating_abs() <= MAX_ROW_COEFF => {
                Some(val)
            }
            (true, core_column::Side::Finite(_)) => return None,
            _ => None,
        };
        Some(ColBounds { lower, upper })
    }

    fn solve_disjunction(
        &self,
        disjunction: Disjunction,
        local_rows: &[LocalRow],
        local_cols: &[column::Id],
        formulation: &formulation::Formulation,
        (_norm_kind, pivot_cap): (NormKind, PivotCap),
    ) -> (Option<cut::Cut>, work::Units, u64) {
        let Some(col_bounds) = local_cols
            .iter()
            .map(|&col| self.col_bounds(col))
            .collect::<Option<Vec<_>>>()
        else {
            return (None, work::Units::new(0), 0);
        };
        let col_index: BTreeMap<column::Id, usize> = local_cols
            .iter()
            .enumerate()
            .map(|(idx, &col)| (col, idx))
            .collect();
        let Some(&k_idx) = col_index.get(&disjunction.column) else {
            return (None, work::Units::new(0), 0);
        };

        let (floor, ceil) = disjunction.domain.bounds();
        let mut max_abs = 1_i64.max(floor.saturating_abs()).max(ceil.saturating_abs());
        for row in local_rows {
            max_abs = max_abs.max(row.max_abs);
        }
        for b in &col_bounds {
            if let Some(lo) = b.lower {
                max_abs = max_abs.max(lo.saturating_abs());
            }
            if let Some(hi) = b.upper {
                max_abs = max_abs.max(hi.saturating_abs());
            }
        }
        let norm = ((1_i64 << 36) / max_abs.max(1)).clamp(100, 10_000);
        let Ok(mult_bounds) = engine_column::Bounds::new(0, norm) else {
            return (None, work::Units::new(0), 0);
        };
        let beta_lim = norm
            .saturating_mul(max_abs)
            .saturating_mul(
                i64::try_from(local_rows.len())
                    .unwrap_or(64)
                    .saturating_add(3),
            )
            .min(engine_column::Bounds::LIMIT / 4);
        let Ok(beta_bounds) = engine_column::Bounds::new(-beta_lim, beta_lim) else {
            return (None, work::Units::new(0), 0);
        };

        let mut max_x = 1.0_f64;
        for &col in local_cols {
            let val = self.point.value(col).abs();
            if val.is_finite() {
                max_x = max_x.max(val);
            }
        }
        let obj_scale = (100_000.0 / max_x).clamp(1.0, 10_000.0);

        let mut lp_builder = builder::Builder::new();
        let mut u_vars = Vec::with_capacity(local_rows.len());
        let mut v_vars = Vec::with_capacity(local_rows.len());
        for _ in local_rows {
            let Ok(u) = lp_builder.column(mult_bounds) else {
                return (None, work::Units::new(0), 0);
            };
            let Ok(v) = lp_builder.column(mult_bounds) else {
                return (None, work::Units::new(0), 0);
            };
            u_vars.push(u);
            v_vars.push(v);
        }
        let (Ok(u0), Ok(v0), Ok(beta_var)) = (
            lp_builder.column(mult_bounds),
            lp_builder.column(mult_bounds),
            lp_builder.column(beta_bounds),
        ) else {
            return (None, work::Units::new(0), 0);
        };

        let mut s0_lo: Vec<Option<milp_simplex::column::Id>> = vec![None; local_cols.len()];
        let mut s0_hi: Vec<Option<milp_simplex::column::Id>> = vec![None; local_cols.len()];
        let mut s1_lo: Vec<Option<milp_simplex::column::Id>> = vec![None; local_cols.len()];
        let mut s1_hi: Vec<Option<milp_simplex::column::Id>> = vec![None; local_cols.len()];
        for (j, b) in col_bounds.iter().enumerate() {
            if b.lower.is_some() {
                let (Ok(c0), Ok(c1)) = (
                    lp_builder.column(mult_bounds),
                    lp_builder.column(mult_bounds),
                ) else {
                    return (None, work::Units::new(0), 0);
                };
                if let Some(slot) = s0_lo.get_mut(j) {
                    *slot = Some(c0);
                }
                if let Some(slot) = s1_lo.get_mut(j) {
                    *slot = Some(c1);
                }
            }
            if b.upper.is_some() {
                let (Ok(c0), Ok(c1)) = (
                    lp_builder.column(mult_bounds),
                    lp_builder.column(mult_bounds),
                ) else {
                    return (None, work::Units::new(0), 0);
                };
                if let Some(slot) = s0_hi.get_mut(j) {
                    *slot = Some(c0);
                }
                if let Some(slot) = s1_hi.get_mut(j) {
                    *slot = Some(c1);
                }
            }
        }

        // Alpha matching rows: A^T u - s0_lo + s0_hi + u0 e_k - A^T v + s1_lo - s1_hi + v0 e_k = 0
        let mut col_terms: Vec<Vec<(milp_simplex::column::Id, i64)>> =
            vec![Vec::new(); local_cols.len()];
        for (i, r) in local_rows.iter().enumerate() {
            let (Some(&u_var), Some(&v_var)) = (u_vars.get(i), v_vars.get(i)) else {
                return (None, work::Units::new(0), 0);
            };
            for &(col, coeff) in &r.terms {
                let Some(&j) = col_index.get(&col) else {
                    return (None, work::Units::new(0), 0);
                };
                let Some(neg_coeff) = coeff.checked_neg() else {
                    return (None, work::Units::new(0), 0);
                };
                if let Some(list) = col_terms.get_mut(j) {
                    list.push((u_var, coeff));
                    list.push((v_var, neg_coeff));
                }
            }
        }
        for (j, list) in col_terms.iter_mut().enumerate() {
            if let Some(Some(var)) = s0_lo.get(j) {
                list.push((*var, -1));
            }
            if let Some(Some(var)) = s0_hi.get(j) {
                list.push((*var, 1));
            }
            if let Some(Some(var)) = s1_lo.get(j) {
                list.push((*var, 1));
            }
            if let Some(Some(var)) = s1_hi.get(j) {
                list.push((*var, -1));
            }
            if j == k_idx {
                list.push((u0, 1));
                list.push((v0, 1));
            }
            let Ok(terms) = term::Terms::from_values(list.iter().copied()) else {
                return (None, work::Units::new(0), 0);
            };
            if lp_builder.row(terms, row::Range::Equal(0)).is_err() {
                return (None, work::Units::new(0), 0);
            }
        }

        // Arm 0 RHS row: sum b_i u_i - sum l_j s0_lo_j + sum u_j s0_hi_j - beta <= 0
        let mut arm0_terms = Vec::new();
        let mut arm1_terms = Vec::new();
        for (i, r) in local_rows.iter().enumerate() {
            if r.rhs != 0 {
                if let Some(&u_var) = u_vars.get(i) {
                    arm0_terms.push((u_var, r.rhs));
                }
                if let Some(&v_var) = v_vars.get(i) {
                    arm1_terms.push((v_var, r.rhs));
                }
            }
        }
        for (j, b) in col_bounds.iter().enumerate() {
            if let Some(lo) = b.lower
                && let Some(neg_lo) = lo.checked_neg().filter(|&v| v != 0)
            {
                if let Some(Some(var)) = s0_lo.get(j) {
                    arm0_terms.push((*var, neg_lo));
                }
                if let Some(Some(var)) = s1_lo.get(j) {
                    arm1_terms.push((*var, neg_lo));
                }
            }
            if let Some(hi) = b.upper
                && hi != 0
            {
                if let Some(Some(var)) = s0_hi.get(j) {
                    arm0_terms.push((*var, hi));
                }
                if let Some(Some(var)) = s1_hi.get(j) {
                    arm1_terms.push((*var, hi));
                }
            }
        }
        let Some(neg_ceil) = ceil.checked_neg() else {
            return (None, work::Units::new(0), 0);
        };
        if floor != 0 {
            arm0_terms.push((u0, floor));
        }
        arm1_terms.push((v0, neg_ceil));
        arm0_terms.push((beta_var, -1));
        arm1_terms.push((beta_var, -1));
        let (Ok(t0), Ok(t1)) = (
            term::Terms::from_values(arm0_terms),
            term::Terms::from_values(arm1_terms),
        ) else {
            return (None, work::Units::new(0), 0);
        };
        if lp_builder.row(t0, row::Range::AtMost(0)).is_err()
            || lp_builder.row(t1, row::Range::AtMost(0)).is_err()
        {
            return (None, work::Units::new(0), 0);
        }

        let mut norm_terms = Vec::new();
        for (&u_var, &v_var) in u_vars.iter().zip(&v_vars) {
            norm_terms.push((u_var, 1));
            norm_terms.push((v_var, 1));
        }
        norm_terms.push((u0, 1));
        norm_terms.push((v0, 1));
        #[cfg(test)]
        if _norm_kind == NormKind::AllMultipliers {
            for var in s0_lo
                .iter()
                .chain(&s0_hi)
                .chain(&s1_lo)
                .chain(&s1_hi)
                .flatten()
            {
                norm_terms.push((*var, 1));
            }
        }
        let Ok(norm_row) = term::Terms::from_values(norm_terms) else {
            return (None, work::Units::new(0), 0);
        };
        if lp_builder.row(norm_row, row::Range::AtMost(norm)).is_err() {
            return (None, work::Units::new(0), 0);
        }

        // Objective: min -(x^*)^T alpha + beta
        let mut obj_terms = Vec::new();
        for (i, r) in local_rows.iter().enumerate() {
            let act: f64 = r
                .terms
                .iter()
                .map(|&(col, coeff)| (coeff as f64) * self.point.value(col))
                .sum();
            let cost = (-act * obj_scale).round();
            if cost.is_finite()
                && let Some(c) = i64_within_limit(cost)
                && c != 0
                && let Some(&u_var) = u_vars.get(i)
            {
                obj_terms.push((u_var, c));
            }
        }
        for (j, &col) in local_cols.iter().enumerate() {
            let x_val = self.point.value(col);
            let scaled = (x_val * obj_scale).round();
            if scaled.is_finite()
                && let Some(c) = i64_within_limit(scaled)
                && c != 0
            {
                if let Some(Some(var)) = s0_lo.get(j) {
                    obj_terms.push((*var, c));
                }
                if let Some(Some(var)) = s0_hi.get(j)
                    && let Some(neg_c) = c.checked_neg()
                {
                    obj_terms.push((*var, neg_c));
                }
            }
        }
        let xk_cost = (-self.point.value(disjunction.column) * obj_scale).round();
        if xk_cost.is_finite()
            && let Some(c) = i64_within_limit(xk_cost)
            && c != 0
        {
            obj_terms.push((u0, c));
        }
        if let Some(beta_cost) = i64_within_limit(obj_scale.round())
            && beta_cost != 0
        {
            obj_terms.push((beta_var, beta_cost));
        }
        let Ok(obj) = term::Terms::from_values(obj_terms) else {
            return (None, work::Units::new(0), 0);
        };
        let Ok((built, _)) = lp_builder.objective(obj) else {
            return (None, work::Units::new(0), 0);
        };

        let mut sub_engine = engine::Engine::new(
            Arc::new(built.build()),
            engine_settings::Settings::default(),
        );
        let vals: Option<BTreeMap<milp_simplex::column::Id, f64>> =
            match sub_engine.solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(pivot_cap.pivots()),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            }) {
                Ok(outcome::Outcome::Optimal(view)) => Some(view.values().collect()),
                _ => None,
            };
        let counters = sub_engine.counters();
        let sub_touched = counters
            .touched
            .ftran
            .saturating_add(counters.touched.btran)
            .saturating_add(counters.touched.update)
            .saturating_add(counters.touched.factor);
        let sub_work = work::Units::new(
            counters
                .pivots
                .saturating_mul(u64::from(self.weights.pivot)),
        )
        .add(self.weights.touched(sub_touched));
        let Some(vals) = vals else {
            return (None, sub_work, sub_touched);
        };
        let read_val = |var: milp_simplex::column::Id| -> f64 {
            vals.get(&var).copied().unwrap_or(0.0).max(0.0)
        };
        let u0_f = read_val(u0);
        let v0_f = read_val(v0);
        if u0_f <= 1e-7 || v0_f <= 1e-7 {
            return (None, sub_work, sub_touched);
        }

        let u_f: Vec<f64> = u_vars.iter().map(|&v| read_val(v)).collect();
        let v_f: Vec<f64> = v_vars.iter().map(|&v| read_val(v)).collect();
        let s0_lo_f: Vec<f64> = s0_lo.iter().map(|opt| opt.map_or(0.0, read_val)).collect();
        let s0_hi_f: Vec<f64> = s0_hi.iter().map(|opt| opt.map_or(0.0, read_val)).collect();
        let s1_lo_f: Vec<f64> = s1_lo.iter().map(|opt| opt.map_or(0.0, read_val)).collect();
        let s1_hi_f: Vec<f64> = s1_hi.iter().map(|opt| opt.map_or(0.0, read_val)).collect();

        let max_mult = u_f
            .iter()
            .chain(&v_f)
            .chain(&s0_lo_f)
            .chain(&s0_hi_f)
            .chain(&s1_lo_f)
            .chain(&s1_hi_f)
            .chain([u0_f, v0_f].iter())
            .copied()
            .fold(0.0_f64, f64::max);
        if max_mult <= 1e-9 || !max_mult.is_finite() {
            return (None, sub_work, sub_touched);
        }
        let max_int_mult = ((1_i64 << 28) / max_abs.max(1)).clamp(100, 10_000) as f64;
        let mult_scale = max_int_mult / max_mult;

        let mults = RawMultipliers {
            u: &u_f,
            v: &v_f,
            u0: u0_f,
            v0: v0_f,
            s0_lo: &s0_lo_f,
            s0_hi: &s0_hi_f,
            s1_lo: &s1_lo_f,
            s1_hi: &s1_hi_f,
            scale: mult_scale,
        };
        let cut = self.rationalize_and_strengthen(
            disjunction,
            local_rows,
            local_cols,
            &col_bounds,
            mults,
            formulation,
        );

        (cut, sub_work, sub_touched)
    }

    fn rationalize_and_strengthen(
        &self,
        disjunction: Disjunction,
        local_rows: &[LocalRow],
        local_cols: &[column::Id],
        col_bounds: &[ColBounds],
        mults: RawMultipliers<'_>,
        formulation: &formulation::Formulation,
    ) -> Option<cut::Cut> {
        let binary = disjunction.column;
        let (floor, ceil) = disjunction.domain.bounds();
        let RawMultipliers {
            u: u_f,
            v: v_f,
            u0: u0_f,
            v0: v0_f,
            s0_lo: s0_lo_f,
            s0_hi: s0_hi_f,
            s1_lo: s1_lo_f,
            s1_hi: s1_hi_f,
            scale,
        } = mults;
        let to_int = |x: f64| -> Option<i128> {
            let r = (x * scale).round();
            if !r.is_finite() || r <= 0.0 || r > 1e15 {
                return None;
            }
            Some(r as i128)
        };
        let u0_int = to_int(u0_f)?;
        let v0_int = to_int(v0_f)?;

        let mut raw0: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut raw1: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut beta_0 = u0_int.checked_mul(i128::from(floor))?;
        let mut beta_1 = v0_int.checked_mul(i128::from(ceil))?.checked_neg()?;
        let mut arm0_rows = Vec::new();
        let mut arm1_rows = Vec::new();
        let mut arm0_row_bounds = Vec::new();
        let mut arm1_row_bounds = Vec::new();

        for (i, r) in local_rows.iter().enumerate() {
            if let Some(&uf) = u_f.get(i)
                && let Some(ui) = to_int(uf)
            {
                for &(col, coeff) in &r.terms {
                    let entry = raw0.entry(col).or_insert(0);
                    *entry = entry.checked_add(ui.checked_mul(i128::from(coeff))?)?;
                }
                beta_0 = beta_0.checked_add(ui.checked_mul(i128::from(r.rhs))?)?;
                arm0_rows.push((r.id, r.side, r.cut_ref, ui));
                arm0_row_bounds.push(((r.id, r.side), r.bound_val));
            }
            if let Some(&vf) = v_f.get(i)
                && let Some(vi) = to_int(vf)
            {
                for &(col, coeff) in &r.terms {
                    let entry = raw1.entry(col).or_insert(0);
                    *entry = entry.checked_add(vi.checked_mul(i128::from(coeff))?)?;
                }
                beta_1 = beta_1.checked_add(vi.checked_mul(i128::from(r.rhs))?)?;
                arm1_rows.push((r.id, r.side, r.cut_ref, vi));
                arm1_row_bounds.push(((r.id, r.side), r.bound_val));
            }
        }
        let cancel_opposing =
            |rows: &mut Vec<(row::Id, bound::Side, Option<cut::RowRef>, i128)>,
             bounds: &mut Vec<((row::Id, bound::Side), i64)>| {
                let mut by_id: BTreeMap<
                    row::Id,
                    (
                        Option<(Option<cut::RowRef>, i128, i64)>,
                        Option<(Option<cut::RowRef>, i128, i64)>,
                    ),
                > = BTreeMap::new();
                for (&(id, side, cut_ref, weight), &(_, bound_val)) in
                    rows.iter().zip(bounds.iter())
                {
                    let slot = by_id.entry(id).or_insert((None, None));
                    match side {
                        bound::Side::Upper => slot.0 = Some((cut_ref, weight, bound_val)),
                        bound::Side::Lower => slot.1 = Some((cut_ref, weight, bound_val)),
                    }
                }
                rows.clear();
                bounds.clear();
                for (id, (upper, lower)) in by_id {
                    match (upper, lower) {
                        (Some((up_ref, w_up, b_up)), Some((lo_ref, w_lo, b_lo)))
                            if b_up == b_lo =>
                        {
                            match w_up.cmp(&w_lo) {
                                Ordering::Greater => {
                                    rows.push((id, bound::Side::Upper, up_ref, w_up - w_lo));
                                    bounds.push(((id, bound::Side::Upper), b_up));
                                }
                                Ordering::Less => {
                                    rows.push((id, bound::Side::Lower, lo_ref, w_lo - w_up));
                                    bounds.push(((id, bound::Side::Lower), b_lo));
                                }
                                Ordering::Equal => {}
                            }
                        }
                        (up, lo) => {
                            if let Some((up_ref, w_up, b_up)) = up {
                                rows.push((id, bound::Side::Upper, up_ref, w_up));
                                bounds.push(((id, bound::Side::Upper), b_up));
                            }
                            if let Some((lo_ref, w_lo, b_lo)) = lo {
                                rows.push((id, bound::Side::Lower, lo_ref, w_lo));
                                bounds.push(((id, bound::Side::Lower), b_lo));
                            }
                        }
                    }
                }
            };
        cancel_opposing(&mut arm0_rows, &mut arm0_row_bounds);
        cancel_opposing(&mut arm1_rows, &mut arm1_row_bounds);
        *raw0.entry(binary).or_insert(0) = raw0
            .get(&binary)
            .copied()
            .unwrap_or(0)
            .checked_add(u0_int)?;
        *raw1.entry(binary).or_insert(0) = raw1
            .get(&binary)
            .copied()
            .unwrap_or(0)
            .checked_sub(v0_int)?;

        let map = formulation.map();
        let mut alpha: Vec<(column::Id, i128)> = Vec::with_capacity(local_cols.len());
        let mut disjunction: Vec<(column::Id, i128)> = vec![(binary, 1)];
        let mut state = ReconcileState {
            beta_0,
            beta_1,
            arm0_cols: Vec::new(),
            arm1_cols: Vec::new(),
        };

        // First apply non-integer & binary disjunction columns using CGLP slacks + exact rounding gap fix.
        let mut int_indices = Vec::new();
        for (j, (&col, &bounds)) in local_cols.iter().zip(col_bounds).enumerate() {
            let r0 = raw0.get(&col).copied().unwrap_or(0);
            let r1 = raw1.get(&col).copied().unwrap_or(0);
            if col != binary && map.integrality(col) == Some(core_column::Integrality::Integer) {
                int_indices.push((j, col, bounds, r0, r1));
                continue;
            }
            let s0l = s0_lo_f.get(j).copied().and_then(to_int).unwrap_or(0);
            let s0h = s0_hi_f.get(j).copied().and_then(to_int).unwrap_or(0);
            let s1l = s1_lo_f.get(j).copied().and_then(to_int).unwrap_or(0);
            let s1h = s1_hi_f.get(j).copied().and_then(to_int).unwrap_or(0);

            let a0 = r0.checked_sub(s0l)?.checked_add(s0h)?;
            let a1 = r1.checked_sub(s1l)?.checked_add(s1h)?;
            if s0l > 0 {
                let lo = bounds.lower?;
                state.beta_0 = state.beta_0.checked_sub(s0l.checked_mul(i128::from(lo))?)?;
                state.arm0_cols.push((col, bound::Side::Lower, lo, s0l));
            }
            if s0h > 0 {
                let hi = bounds.upper?;
                state.beta_0 = state.beta_0.checked_add(s0h.checked_mul(i128::from(hi))?)?;
                state.arm0_cols.push((col, bound::Side::Upper, hi, s0h));
            }
            if s1l > 0 {
                let lo = bounds.lower?;
                state.beta_1 = state.beta_1.checked_sub(s1l.checked_mul(i128::from(lo))?)?;
                state.arm1_cols.push((col, bound::Side::Lower, lo, s1l));
            }
            if s1h > 0 {
                let hi = bounds.upper?;
                state.beta_1 = state.beta_1.checked_add(s1h.checked_mul(i128::from(hi))?)?;
                state.arm1_cols.push((col, bound::Side::Upper, hi, s1h));
            }

            let reconciled =
                reconcile_column(col, a0, a1, bounds, self.point.value(col), &mut state)?;
            if reconciled != 0 {
                alpha.push((col, reconciled));
            }
        }

        // Now strengthen integer columns via Balas-Ceria-Cornuejols modular split strengthening.
        let sum_uv = u0_int.checked_add(v0_int)?;
        for (j, col, bounds, r0, r1) in int_indices {
            let x_val = self.point.value(col);
            let mut candidates_m = Vec::with_capacity(3);
            candidates_m.push(0_i128);
            if let Some(diff) = r1.checked_sub(r0) {
                let m_floor = diff.div_euclid(sum_uv);
                if m_floor != 0 {
                    candidates_m.push(m_floor);
                }
                if let Some(m_ceil) = m_floor.checked_add(1)
                    && m_ceil != 0
                {
                    candidates_m.push(m_ceil);
                }
            }
            let mut best: Option<(f64, i128, i128, Option<(usize, bound::Side, i64, i128)>)> = None;
            for m in candidates_m {
                let Some(a0) = m.checked_mul(u0_int).and_then(|d| r0.checked_add(d)) else {
                    continue;
                };
                let Some(a1) = m.checked_mul(v0_int).and_then(|d| r1.checked_sub(d)) else {
                    continue;
                };
                if a0 == a1 {
                    let score = (a0 as f64) * x_val - (state.beta_0.max(state.beta_1) as f64);
                    let replace = match best {
                        None => true,
                        Some((best_score, best_m, ..)) => {
                            score > best_score + 1e-12
                                || ((score - best_score).abs() <= 1e-12 && m.abs() < best_m.abs())
                        }
                    };
                    if replace {
                        best = Some((score, m, a0, None));
                    }
                    continue;
                }
                let Some(gap) = a1.checked_sub(a0).and_then(i128::checked_abs) else {
                    continue;
                };
                if let Some(lo) = bounds.lower {
                    let coeff = a0.min(a1);
                    if let Some(delta_rhs) = gap.checked_mul(i128::from(lo)) {
                        let (arm_idx, new_b0, new_b1) = if a0 > a1 {
                            (
                                0_usize,
                                state.beta_0.checked_sub(delta_rhs),
                                Some(state.beta_1),
                            )
                        } else {
                            (
                                1_usize,
                                Some(state.beta_0),
                                state.beta_1.checked_sub(delta_rhs),
                            )
                        };
                        if let (Some(nb0), Some(nb1)) = (new_b0, new_b1) {
                            let score = (coeff as f64) * x_val - (nb0.max(nb1) as f64);
                            let replace = match best {
                                None => true,
                                Some((best_score, best_m, ..)) => {
                                    score > best_score + 1e-12
                                        || ((score - best_score).abs() <= 1e-12
                                            && m.abs() < best_m.abs())
                                }
                            };
                            if replace {
                                best = Some((
                                    score,
                                    m,
                                    coeff,
                                    Some((arm_idx, bound::Side::Lower, lo, gap)),
                                ));
                            }
                        }
                    }
                }
                if let Some(hi) = bounds.upper {
                    let coeff = a0.max(a1);
                    if let Some(delta_rhs) = gap.checked_mul(i128::from(hi)) {
                        let (arm_idx, new_b0, new_b1) = if a0 < a1 {
                            (
                                0_usize,
                                state.beta_0.checked_add(delta_rhs),
                                Some(state.beta_1),
                            )
                        } else {
                            (
                                1_usize,
                                Some(state.beta_0),
                                state.beta_1.checked_add(delta_rhs),
                            )
                        };
                        if let (Some(nb0), Some(nb1)) = (new_b0, new_b1) {
                            let score = (coeff as f64) * x_val - (nb0.max(nb1) as f64);
                            let replace = match best {
                                None => true,
                                Some((best_score, best_m, ..)) => {
                                    score > best_score + 1e-12
                                        || ((score - best_score).abs() <= 1e-12
                                            && m.abs() < best_m.abs())
                                }
                            };
                            if replace {
                                best = Some((
                                    score,
                                    m,
                                    coeff,
                                    Some((arm_idx, bound::Side::Upper, hi, gap)),
                                ));
                            }
                        }
                    }
                }
            }

            let Some((_, best_m, coeff, fix_opt)) = best else {
                let s0l = s0_lo_f.get(j).copied().and_then(to_int).unwrap_or(0);
                let s0h = s0_hi_f.get(j).copied().and_then(to_int).unwrap_or(0);
                let s1l = s1_lo_f.get(j).copied().and_then(to_int).unwrap_or(0);
                let s1h = s1_hi_f.get(j).copied().and_then(to_int).unwrap_or(0);
                let a0 = r0.checked_sub(s0l)?.checked_add(s0h)?;
                let a1 = r1.checked_sub(s1l)?.checked_add(s1h)?;
                if a0 != a1 {
                    return None;
                }
                if s0l > 0 {
                    let lo = bounds.lower?;
                    state.beta_0 = state.beta_0.checked_sub(s0l.checked_mul(i128::from(lo))?)?;
                    state.arm0_cols.push((col, bound::Side::Lower, lo, s0l));
                }
                if s0h > 0 {
                    let hi = bounds.upper?;
                    state.beta_0 = state.beta_0.checked_add(s0h.checked_mul(i128::from(hi))?)?;
                    state.arm0_cols.push((col, bound::Side::Upper, hi, s0h));
                }
                if s1l > 0 {
                    let lo = bounds.lower?;
                    state.beta_1 = state.beta_1.checked_sub(s1l.checked_mul(i128::from(lo))?)?;
                    state.arm1_cols.push((col, bound::Side::Lower, lo, s1l));
                }
                if s1h > 0 {
                    let hi = bounds.upper?;
                    state.beta_1 = state.beta_1.checked_add(s1h.checked_mul(i128::from(hi))?)?;
                    state.arm1_cols.push((col, bound::Side::Upper, hi, s1h));
                }
                if a0 != 0 {
                    alpha.push((col, a0));
                }
                continue;
            };

            if best_m != 0 {
                disjunction.push((col, best_m));
            }
            if let Some((arm_idx, side, bound_val, gap)) = fix_opt {
                let signed_delta = match side {
                    bound::Side::Lower => gap.checked_mul(i128::from(bound_val))?.checked_neg()?,
                    bound::Side::Upper => gap.checked_mul(i128::from(bound_val))?,
                };
                if arm_idx == 0 {
                    state.beta_0 = state.beta_0.checked_add(signed_delta)?;
                    state.arm0_cols.push((col, side, bound_val, gap));
                } else {
                    state.beta_1 = state.beta_1.checked_add(signed_delta)?;
                    state.arm1_cols.push((col, side, bound_val, gap));
                }
            }
            if coeff != 0 {
                alpha.push((col, coeff));
            }
        }

        if alpha.is_empty() {
            return None;
        }
        alpha.sort_by_key(|(col, _)| *col);
        let beta = state.beta_0.max(state.beta_1);
        let deriv = exact::Derivation::new(alpha.iter().copied(), beta)?;
        let (cut, relaxed) = match deriv
            .cut(cut::Family::Gomory, map, self.boxes)
            .filter(|cut| gomory::Fit::new(self.boxes).admits(cut))
        {
            Some(cut) => (cut, None),
            None => {
                let (cut, rtrace) = deriv
                    .relaxed_cut_traced(
                        cut::Family::Gomory,
                        map,
                        self.boxes,
                        self.point,
                        RELAXED_TARGET,
                    )
                    .filter(|(cut, _)| gomory::Fit::new(self.boxes).admits(cut))?;
                (cut, Some(rtrace))
            }
        };

        if cut.terms().len() > MAX_SUPPORT {
            return None;
        }
        let (smallest, largest) = cut
            .terms()
            .iter()
            .map(|(_, v)| v.unsigned_abs())
            .fold((u64::MAX, 0_u64), |(lo, hi), v| (lo.min(v), hi.max(v)));
        if smallest == 0 || largest > smallest.saturating_mul(MAX_DYNAMISM) {
            return None;
        }
        let efficacy = cut.efficacy(self.point);
        if !efficacy.is_finite() || efficacy < MIN_EFFICACY {
            return None;
        }

        let trace = Arc::new(SplitTrace {
            validity: self.boxes.validity(),
            disjunction,
            disjunction_rhs: i128::from(floor),
            arms: [
                ArmTrace {
                    assumed: u0_int,
                    rows: arm0_rows,
                    row_bounds: arm0_row_bounds,
                    columns: state.arm0_cols,
                },
                ArmTrace {
                    assumed: v0_int,
                    rows: arm1_rows,
                    row_bounds: arm1_row_bounds,
                    columns: state.arm1_cols,
                },
            ],
            alpha,
            beta,
            relaxed,
        });

        #[cfg(any(test, feature = "testing"))]
        {
            debug_assert!(trace.replay_matches(formulation, self.boxes, &cut));
            if let Some(split) = trace.stated(formulation) {
                debug_assert!(arm_holds_split(&split, 0, formulation, self.boxes) != Some(false));
                debug_assert!(arm_holds_split(&split, 1, formulation, self.boxes) != Some(false));
            }
        }

        Some(cut.proven(pool::Proof::Split(trace)))
    }
}

struct RawMultipliers<'a> {
    u: &'a [f64],
    v: &'a [f64],
    u0: f64,
    v0: f64,
    s0_lo: &'a [f64],
    s0_hi: &'a [f64],
    s1_lo: &'a [f64],
    s1_hi: &'a [f64],
    scale: f64,
}

struct ReconcileState {
    beta_0: i128,
    beta_1: i128,
    arm0_cols: Vec<(column::Id, bound::Side, i64, i128)>,
    arm1_cols: Vec<(column::Id, bound::Side, i64, i128)>,
}

fn reconcile_column(
    col: column::Id,
    a0: i128,
    a1: i128,
    bounds: ColBounds,
    x_val: f64,
    state: &mut ReconcileState,
) -> Option<i128> {
    if a0 == a1 {
        return Some(a0);
    }
    let gap = a1.checked_sub(a0)?.checked_abs()?;
    let lo_slack = bounds
        .lower
        .map(|lo| (gap as f64) * (x_val - lo as f64).max(0.0));
    let hi_slack = bounds
        .upper
        .map(|hi| (gap as f64) * (hi as f64 - x_val).max(0.0));
    let use_lower = match (lo_slack, hi_slack) {
        (Some(ls), Some(hs)) => ls <= hs,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return None,
    };
    if use_lower {
        let lo = bounds.lower?;
        let delta = gap.checked_mul(i128::from(lo))?;
        if a0 > a1 {
            state.beta_0 = state.beta_0.checked_sub(delta)?;
            state.arm0_cols.push((col, bound::Side::Lower, lo, gap));
            Some(a1)
        } else {
            state.beta_1 = state.beta_1.checked_sub(delta)?;
            state.arm1_cols.push((col, bound::Side::Lower, lo, gap));
            Some(a0)
        }
    } else {
        let hi = bounds.upper?;
        let delta = gap.checked_mul(i128::from(hi))?;
        if a0 < a1 {
            state.beta_0 = state.beta_0.checked_add(delta)?;
            state.arm0_cols.push((col, bound::Side::Upper, hi, gap));
            Some(a1)
        } else {
            state.beta_1 = state.beta_1.checked_add(delta)?;
            state.arm1_cols.push((col, bound::Side::Upper, hi, gap));
            Some(a0)
        }
    }
}

fn i64_within_limit(value: f64) -> Option<i64> {
    if !value.is_finite() || value.abs() > coefficient::Coefficient::LIMIT as f64 {
        return None;
    }
    Some(value as i64)
}

#[cfg(any(test, feature = "testing"))]
fn arm_holds_split(
    split: &derivation::Split,
    place: usize,
    formulation: &formulation::Formulation,
    boxes: &boxes::Boxes,
) -> Option<bool> {
    let arm = split.arms().get(place)?;
    let (disjunction, beta) = (split.disjunction().terms(), split.disjunction().rhs());
    let mut terms: BTreeMap<crate::model::column::Id, i128> = BTreeMap::new();
    let mut rhs: i128 = 0;
    let mut add =
        |listed: &[(crate::model::column::Id, i128)], right: i128, weight: i128| -> Option<()> {
            for (col, value) in listed {
                let entry = terms.entry(*col).or_insert(0);
                *entry = entry.checked_add(value.checked_mul(weight)?)?;
            }
            rhs = rhs.checked_add(right.checked_mul(weight)?)?;
            Some(())
        };
    for (premise, weight) in arm.weights() {
        if *weight < 0 {
            return Some(false);
        }
        match premise {
            derivation::Premised::Assumed => match place {
                0 => add(disjunction, beta, *weight)?,
                _ => {
                    let negated: Vec<(crate::model::column::Id, i128)> =
                        disjunction.iter().map(|(id, v)| (*id, -v)).collect();
                    add(&negated, -beta - 1, *weight)?;
                }
            },
            derivation::Premised::Column {
                column,
                side,
                value,
            } => {
                let range = boxes.problem_column(*column)?;
                let (coeff, held) = match side {
                    bound::Side::Lower => (-1, range.lower() >= *value),
                    bound::Side::Upper => (1, range.upper() <= *value),
                };
                if !held {
                    return Some(false);
                }
                add(&[(*column, coeff)], coeff * i128::from(*value), *weight)?;
            }
            derivation::Premised::Row { row, .. } => {
                let certificate::Named::Problem(id) = row else {
                    return None;
                };
                let side = match premise {
                    derivation::Premised::Row { side, .. } => side,
                    _ => return Some(false),
                };
                let (divisor, value) = match premise {
                    derivation::Premised::Row { divisor, value, .. } => (divisor, value),
                    _ => return Some(false),
                };
                let stated = formulation.problem().rows().get(*id)?;
                let range = boxes.problem_row(*id)?;
                let divisor = i128::from(*divisor);
                let sign: i128 = match side {
                    bound::Side::Lower => -1,
                    bound::Side::Upper => 1,
                };
                let over: Vec<(crate::model::column::Id, i128)> = stated
                    .terms()
                    .iter()
                    .map(|(col, v)| {
                        let v = i128::from(*v);
                        (v % divisor == 0).then_some((*col, sign * v / divisor))
                    })
                    .collect::<Option<_>>()?;
                let held = match side {
                    bound::Side::Lower => {
                        i128::from(*value) <= -(-i128::from(range.lower())).div_euclid(divisor)
                    }
                    bound::Side::Upper => {
                        i128::from(*value) >= i128::from(range.upper()).div_euclid(divisor)
                    }
                };
                if !held {
                    return Some(false);
                }
                add(&over, sign * i128::from(*value), *weight)?;
            }
        }
    }
    let scale = arm.scale();
    let wanted: BTreeMap<crate::model::column::Id, i128> = split
        .row()
        .terms()
        .iter()
        .map(|(id, v)| (*id, v * scale))
        .filter(|(_, v)| *v != 0)
        .collect();
    terms.retain(|_, v| *v != 0);

    Some(terms == wanted && rhs <= split.row().rhs().checked_mul(scale)?)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_simplex::row;

    use crate::control::work;
    use crate::cut::cglp::{self, arm_holds_split};
    use crate::cut::{fixture, pool};
    use crate::lp::vertex;
    use crate::model::column;
    use crate::testing::mixed as drawn;

    #[test]
    fn cglp_separates_valid_split_cut_with_verified_arms() {
        let simple = fixture::Mixed::new(
            vec![
                (0, 1, column::Integrality::Integer),
                (0, 1, column::Integrality::Integer),
            ],
            vec![
                (vec![2, 1], row::Range::AtLeast(2)),
                (vec![1, 2], row::Range::AtLeast(2)),
                (vec![1, 1], row::Range::AtMost(2)),
            ],
        );
        // Feasible integer point: (1, 1) only; LP point (2/3, 2/3) is fractional.
        let simple_enum = fixture::Enumeration::new(&simple);
        assert!(simple_enum.feasible());
        let simple_lp = simple.lp();
        let simple_boxes = fixture::Mixed::boxes(&simple_lp);
        let point = vertex::Vertex::new(vec![2.0 / 3.0, 2.0 / 3.0]);
        let cuts = cglp::Cglp::new(&simple_boxes, &point, work::Weights::default())
            .separate(&simple_lp)
            .into_cuts();
        assert!(!cuts.is_empty(), "expected CGLP cut at (2/3, 2/3)");
        for cut in &cuts {
            simple_enum.cut(cut).unwrap();
            let pool::Proof::Split(trace) = cut.proof() else {
                panic!("expected Proof::Split, got {:?}", cut.proof());
            };
            let split = trace.stated(simple_lp.formulation()).unwrap();
            assert_eq!(
                arm_holds_split(&split, 0, simple_lp.formulation(), &simple_boxes),
                Some(true)
            );
            assert_eq!(
                arm_holds_split(&split, 1, simple_lp.formulation(), &simple_boxes),
                Some(true)
            );
            assert!(trace.replay_matches(simple_lp.formulation(), &simple_boxes, cut));
        }
    }

    #[test]
    fn cglp_separates_general_integer_split_with_verified_arms() {
        let simple = fixture::Mixed::new(
            vec![
                (0, 4, column::Integrality::Integer),
                (0, 4, column::Integrality::Integer),
            ],
            vec![
                (vec![2, 1], row::Range::AtMost(5)),
                (vec![1, 2], row::Range::AtMost(5)),
                (vec![1, 1], row::Range::AtLeast(3)),
            ],
        );
        let simple_enum = fixture::Enumeration::new(&simple);
        assert!(simple_enum.feasible());
        let simple_lp = simple.lp();
        let simple_boxes = fixture::Mixed::boxes(&simple_lp);
        let point = vertex::Vertex::new(vec![5.0 / 3.0, 5.0 / 3.0]);
        let cuts = cglp::Cglp::new(&simple_boxes, &point, work::Weights::default())
            .separate(&simple_lp)
            .into_cuts();
        assert!(
            !cuts.is_empty(),
            "expected general-integer CGLP cut at (5/3, 5/3)"
        );
        for cut in &cuts {
            simple_enum.cut(cut).unwrap();
            let pool::Proof::Split(trace) = cut.proof() else {
                panic!("expected Proof::Split, got {:?}", cut.proof());
            };
            let split = trace.stated(simple_lp.formulation()).unwrap();
            assert_eq!(
                arm_holds_split(&split, 0, simple_lp.formulation(), &simple_boxes),
                Some(true)
            );
            assert_eq!(
                arm_holds_split(&split, 1, simple_lp.formulation(), &simple_boxes),
                Some(true)
            );
            assert!(trace.replay_matches(simple_lp.formulation(), &simple_boxes, cut));
        }
    }

    #[test]
    fn cglp_expanded_col_limit_and_stall_stop_replay_and_hold() {
        // Medium continuous-chain style row exceeding standard 128 cols (140 binary vars + 1 row)
        // combined with tight upper bounds: Expanded(196) admits it while Standard(128) skips.
        let n = 140_usize;
        let row0: Vec<i64> = (0..n).map(|j| if j < 2 { 3 } else { 2 }).collect();
        let row1: Vec<i64> = (0..n).map(|j| i64::from(j < 2)).collect();
        let row2: Vec<i64> = (0..n).map(|j| if j == 0 { 2 } else { 1 }).collect();
        let mixed = fixture::Mixed::new(
            vec![(0, 1, column::Integrality::Integer); n],
            vec![
                (row0, row::Range::AtMost(3)),
                (row1, row::Range::AtLeast(1)),
                (row2, row::Range::AtLeast(2)),
            ],
        );
        let lp = mixed.lp();
        let col0 = lp.formulation().column(column::Id::new(0)).unwrap();
        let boxes = fixture::Mixed::boxes(&lp);
        let pt: Vec<f64> = (0..n).map(|j| if j < 2 { 0.5 } else { 0.0 }).collect();
        let point = vertex::Vertex::new(pt);
        let sep = cglp::Cglp::new(&boxes, &point, work::Weights::default());
        let (rows, col_to_rows, _) = sep.collect_active_rows(&lp);
        let (std_rows, std_cols, _) =
            sep.extract_submatrix(col0, &rows, &col_to_rows, super::ColLimit::Standard);
        let (exp_rows, exp_cols, _) = sep.extract_submatrix(
            col0,
            &rows,
            &col_to_rows,
            super::ColLimit::Expanded(super::EXPANDED_CGLP_COLS),
        );
        assert!(exp_cols.len() > super::MAX_CGLP_COLS);
        assert!(exp_rows.len() > std_rows.len() || exp_cols.len() > std_cols.len());

        let (cut_opt, _, _) = sep.solve_disjunction(
            super::Disjunction {
                column: col0,
                domain: super::SplitDomain::BinaryZeroOne,
            },
            &exp_rows,
            &exp_cols,
            lp.formulation(),
            (
                super::NormKind::Structural,
                super::PivotCap::Small(super::MAX_SMALL_PIVOTS),
            ),
        );
        if let Some(cut) = cut_opt {
            let pool::Proof::Split(trace) = cut.proof() else {
                panic!("expected Proof::Split");
            };
            let split = trace.stated(lp.formulation()).unwrap();
            assert_eq!(
                arm_holds_split(&split, 0, lp.formulation(), &boxes),
                Some(true)
            );
            assert_eq!(
                arm_holds_split(&split, 1, lp.formulation(), &boxes),
                Some(true)
            );
            assert!(trace.replay_matches(lp.formulation(), &boxes, &cut));
        }
        assert!(super::DisjunctionStop::StallAfterZero(super::STALL_AFTER_ZERO).stops(6));
        assert!(!super::DisjunctionStop::StallAfterZero(super::STALL_AFTER_ZERO).stops(5));
        assert!(!super::DisjunctionStop::Unlimited.stops(100));
    }

    #[test]
    fn cglp_all_multipliers_norm_matches_split_replay() {
        let simple = fixture::Mixed::new(
            vec![
                (0, 1, column::Integrality::Integer),
                (0, 1, column::Integrality::Integer),
            ],
            vec![
                (vec![2, 1], row::Range::AtLeast(2)),
                (vec![1, 2], row::Range::AtLeast(2)),
                (vec![1, 1], row::Range::AtMost(2)),
            ],
        );
        let simple_enum = fixture::Enumeration::new(&simple);
        let simple_lp = simple.lp();
        let simple_boxes = fixture::Mixed::boxes(&simple_lp);
        let point = vertex::Vertex::new(vec![2.0 / 3.0, 2.0 / 3.0]);
        let sep = cglp::Cglp::new(&simple_boxes, &point, work::Weights::default());
        let (rows, col_to_rows, _) = sep.collect_active_rows(&simple_lp);
        let disjunctions = sep.select_disjunctions(simple_lp.formulation().map(), &col_to_rows);
        for disjunction in disjunctions {
            let (local_rows, local_cols, _) = sep.extract_submatrix(
                disjunction.column,
                &rows,
                &col_to_rows,
                super::ColLimit::Standard,
            );
            let (cut_opt, _, _) = sep.solve_disjunction(
                disjunction,
                &local_rows,
                &local_cols,
                simple_lp.formulation(),
                (super::NormKind::AllMultipliers, super::PivotCap::Standard),
            );
            if let Some(cut) = cut_opt {
                simple_enum.cut(&cut).unwrap();
                let pool::Proof::Split(trace) = cut.proof() else {
                    panic!("expected Proof::Split");
                };
                assert!(trace.replay_matches(simple_lp.formulation(), &simple_boxes, &cut));
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn every_general_integer_cglp_cut_replays_and_holds(
            seed in 0_u64..5_000,
            upper_scale in 2_i64..6,
            frac_choice in 0_u8..4,
        ) {
            let drawn = drawn::Mixed::draw(seed);
            if drawn.rows.is_empty() || drawn.integers.is_empty() {
                return Ok(());
            }
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lo, hi)| (*lo, (*hi).max(*lo + upper_scale), column::Integrality::Integer))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lo, hi)| (*lo, *hi, column::Integrality::Continuous)),
                )
                .collect();
            let mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let point_vals: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lo, hi, _)| {
                    (*lo as f64) + ((hi - lo) as f64) * (f64::from(frac_choice) + 0.5) / 4.5
                })
                .collect();
            let point = vertex::Vertex::new(point_vals);
            let cuts = cglp::Cglp::new(&boxes, &point, work::Weights::default())
                .separate(&lp)
                .into_cuts();
            for cut in &cuts {
                prop_assert!(enumeration.cut(cut).is_ok());
                let pool::Proof::Split(trace) = cut.proof() else {
                    prop_assert!(false, "expected Proof::Split");
                    return Ok(());
                };
                let Some(split) = trace.stated(lp.formulation()) else {
                    prop_assert!(false, "CGLP trace must state a split");
                    return Ok(());
                };
                prop_assert_eq!(arm_holds_split(&split, 0, lp.formulation(), &boxes), Some(true));
                prop_assert_eq!(arm_holds_split(&split, 1, lp.formulation(), &boxes), Some(true));
                prop_assert!(trace.replay_matches(lp.formulation(), &boxes, cut));
            }
        }

        #[test]
        fn every_cglp_cut_states_a_valid_split(seed in 0_u64..10_000, frac_choice in 0_u8..4) {
            let drawn = drawn::Mixed::draw(seed);
            if drawn.rows.is_empty() {
                return Ok(());
            }
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lo, hi)| (*lo, *hi, column::Integrality::Integer))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lo, hi)| (*lo, *hi, column::Integrality::Continuous)),
                )
                .collect();
            let mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let point_vals: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lo, hi, _)| {
                    (*lo as f64) + ((hi - lo) as f64) * (f64::from(frac_choice) + 0.5) / 4.5
                })
                .collect();
            let point = vertex::Vertex::new(point_vals);
            let cuts = cglp::Cglp::new(&boxes, &point, work::Weights::default())
                .separate(&lp)
                .into_cuts();
            for cut in &cuts {
                prop_assert!(
                    enumeration.cut(cut).is_ok(),
                    "invalid CGLP cut {:?} for seed {}",
                    cut,
                    seed
                );
                let pool::Proof::Split(trace) = cut.proof() else {
                    prop_assert!(false, "expected Proof::Split");
                    return Ok(());
                };
                let Some(split) = trace.stated(lp.formulation()) else {
                    prop_assert!(false, "CGLP trace must state a split");
                    return Ok(());
                };
                prop_assert_eq!(arm_holds_split(&split, 0, lp.formulation(), &boxes), Some(true));
                prop_assert_eq!(arm_holds_split(&split, 1, lp.formulation(), &boxes), Some(true));
                prop_assert!(trace.replay_matches(lp.formulation(), &boxes, cut));
            }
        }
    }
}
