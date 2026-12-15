//! Equality formula substitution, singleton bound folding, and continuous slack folding.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{math, record, reduce, reduce_witness, working};

pub(super) const MAX_SUBSTITUTE_FILL: i128 = 12;
pub(super) const MAX_SCALED_SUBSTITUTE_FILL: i128 = 8;
pub(super) const MAX_PIVOT_DENOM: i64 = 64;
const MAX_FOLD_DEGREE: usize = 2;

#[derive(Clone, Copy)]
pub(super) enum SubstitutionRecordKind {
    Equality,
    SlackFold,
    BoundSingleton,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FoldDirection {
    Increase,
    Decrease,
}

#[derive(Clone, Copy)]
struct RowIncident {
    row_idx: usize,
    coeff: i64,
}

#[derive(Clone, Copy)]
struct FoldCandidate {
    col_slot: u32,
    bounds: domain::Bounds,
    open: math::Open,
    all_nonneg: bool,
    all_nonpos: bool,
}

fn substitution_preserves_sparsity(row_len: usize, deg: usize, max_net_fill: i128) -> bool {
    let added = i128::try_from(
        row_len
            .saturating_sub(1)
            .saturating_mul(deg.saturating_sub(1)),
    )
    .unwrap_or(i128::MAX);
    let removed =
        i128::try_from(row_len.saturating_add(deg.saturating_sub(1))).unwrap_or(i128::MAX);

    added.saturating_sub(removed) <= max_net_fill
}

/// Live column degrees memoized lazily across candidate scans within one equality sweep.
///
/// Pivot selection reads the workspace immutably, so cached column degrees remain valid until
/// a substitution rewrites rows (`invalidate`).
pub(super) struct LiveDegreeMemo {
    degrees: BTreeMap<usize, usize>,
}

impl LiveDegreeMemo {
    pub(super) fn new() -> Self {
        Self {
            degrees: BTreeMap::new(),
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.degrees.clear();
    }

    pub(super) fn degree(&mut self, ws: &working::Working, idx: usize, slot: u32) -> usize {
        if let Some(&deg) = self.degrees.get(&idx) {
            return deg;
        }
        let deg = live_degree(ws, idx, slot);
        self.degrees.insert(idx, deg);
        deg
    }
}

pub(super) fn live_degree(ws: &working::Working, idx: usize, slot: u32) -> usize {
    ws.row_inc.get(idx).map_or(0, |v| {
        v.iter()
            .filter(|&&r| {
                ws.rows
                    .get(r)
                    .is_some_and(|rw| rw.live && reduce::row_coeff(&rw.terms, slot) != 0)
            })
            .count()
    })
}

pub(super) fn is_zero_cost(ws: &working::Working, slot: u32) -> bool {
    ws.objectives
        .iter()
        .all(|obj| obj.terms.get(&slot).copied().unwrap_or(0) == 0)
}

pub(super) fn build_formula(
    ws: &working::Working,
    pivot: u32,
    a_k: i64,
    rhs_eq: i128,
    terms: &[(u32, i64)],
    pivot_kind: problem::column::Integrality,
) -> Option<working::Formula> {
    let pivot_is_int = matches!(pivot_kind, problem::column::Integrality::Integer);
    if pivot_is_int
        && terms.iter().any(|&(s, c)| {
            s != pivot
                && c != 0
                && ws
                    .kinds
                    .get(s as usize)
                    .copied()
                    .is_some_and(|k| !matches!(k, problem::column::Integrality::Integer))
        })
    {
        return None;
    }
    let a = i128::from(a_k);
    let (denom_abs, rhs_num, negate_others) = if a > 0 {
        (a.unsigned_abs(), rhs_eq, true)
    } else {
        (a.unsigned_abs(), rhs_eq.checked_neg()?, false)
    };
    let mut g = math::RowMath::gcd_u128(denom_abs, rhs_num.unsigned_abs());
    for &(s, c) in terms {
        if s != pivot && c != 0 {
            g = math::RowMath::gcd_u128(g, u128::from(c.unsigned_abs()));
        }
    }
    if g == 0 {
        return None;
    }
    let g_i = i128::try_from(g).ok()?;
    let denom = i64::try_from(denom_abs / g).ok()?;
    if denom < 1 {
        return None;
    }
    if denom > 1 && (pivot_is_int || denom > MAX_PIVOT_DENOM) {
        return None;
    }
    let rhs = rhs_num / g_i;
    if !math::side_fits(rhs) {
        return None;
    }

    let mut f_terms = Vec::with_capacity(terms.len().saturating_sub(1));
    for &(s, c) in terms {
        if s == pivot || c == 0 {
            continue;
        }
        let signed = if negate_others {
            i128::from(c).checked_neg()?
        } else {
            i128::from(c)
        };
        let num = signed / g_i;
        let coeff64 = i64::try_from(num).ok()?;
        if !domain::Coefficient::admits(i128::from(coeff64)) {
            return None;
        }
        f_terms.push((s, coeff64));
    }

    Some(working::Formula {
        column: pivot,
        denom,
        rhs,
        terms: f_terms,
    })
}

pub(super) fn apply_singleton_bound_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    rhs_eq: i128,
    formula: working::Formula,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let slot = formula.column;
    let Ok(idx) = usize::try_from(slot) else {
        return Ok(false);
    };
    let (Some(&bounds), Some(&open)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return Ok(false);
    };
    let Some(a_k) = terms
        .iter()
        .find(|&&(s, _)| s == slot)
        .map(|&(_, a)| i128::from(a))
        .filter(|&a| a != 0)
    else {
        return Ok(false);
    };

    let lo_term = (!open.lower_open)
        .then(|| a_k.checked_mul(i128::from(bounds.lower())))
        .flatten();
    let hi_term = (!open.upper_open)
        .then(|| a_k.checked_mul(i128::from(bounds.upper())))
        .flatten();
    if (!open.lower_open && lo_term.is_none()) || (!open.upper_open && hi_term.is_none()) {
        return Ok(false);
    }

    let (new_lo, new_hi) = if a_k > 0 {
        (
            hi_term.and_then(|t| rhs_eq.checked_sub(t)),
            lo_term.and_then(|t| rhs_eq.checked_sub(t)),
        )
    } else {
        (
            lo_term.and_then(|t| rhs_eq.checked_sub(t)),
            hi_term.and_then(|t| rhs_eq.checked_sub(t)),
        )
    };
    if (!open.upper_open && a_k > 0 && new_lo.is_none())
        || (!open.lower_open && a_k > 0 && new_hi.is_none())
        || (!open.lower_open && a_k < 0 && new_lo.is_none())
        || (!open.upper_open && a_k < 0 && new_hi.is_none())
    {
        return Ok(false);
    }
    if new_lo.is_some_and(|v| !math::side_fits(v)) || new_hi.is_some_and(|v| !math::side_fits(v)) {
        return Ok(false);
    }
    if new_lo.is_none() && new_hi.is_none() {
        return apply_formula_substitution(
            ws,
            pivot_row_idx,
            pivot_row_id,
            formula,
            SubstitutionRecordKind::BoundSingleton,
            clock,
        );
    }

    let remaining: Vec<(u32, i64)> = terms
        .iter()
        .copied()
        .filter(|&(s, c)| s != slot && c != 0)
        .collect();
    if remaining.is_empty() {
        return Ok(false);
    }
    if let Some(row_mut) = ws.rows.get_mut(pivot_row_idx) {
        row_mut.lower = new_lo;
        row_mut.upper = new_hi;
    }
    ws.replace_row_terms(pivot_row_idx, remaining);

    if let Some(elim) = ws.eliminated.get_mut(idx) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        ws.records.push(record::Record::BoundSubstituted {
            column: problem::column::Id::new(slot),
            row: id,
        });
    } else if let Some(&synthetic_row) = ws.row_to_synthetic.get(&pivot_row_idx) {
        ws.records.push(record::Record::SyntheticSubstituted {
            column: problem::column::Id::new(slot),
            synthetic_row,
            kind: record::SyntheticSubstitutionKind::BoundSingleton,
        });
    }
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    Ok(true)
}

pub(super) fn apply_formula_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: SubstitutionRecordKind,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut ignored = Vec::new();
    apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula,
        record_kind,
        &mut ignored,
        clock,
    )
}

pub(super) fn apply_formula_substitution_tracking(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: SubstitutionRecordKind,
    rewritten_rows: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let pivot = formula.column;
    let denom_i = i128::from(formula.denom);

    let inc_rows = ws.row_inc.get(pivot as usize).cloned().unwrap_or_default();
    let mut pending_rewrites = Vec::new();
    for &r_idx in &inc_rows {
        if r_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        if clock.is_frame_expired() {
            return Ok(false);
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                row.terms
                    .len()
                    .saturating_add(formula.terms.len())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return Ok(false);
        }
        let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == pivot) else {
            continue;
        };
        let a_piv_i = i128::from(a_piv);
        let (scale_row, scale_form) = if a_piv_i % denom_i == 0 {
            (1_i128, a_piv_i / denom_i)
        } else {
            let g = i128::try_from(math::RowMath::gcd_u128(
                denom_i.unsigned_abs(),
                a_piv_i.unsigned_abs(),
            ))
            .unwrap_or(1);
            (denom_i / g, a_piv_i / g)
        };
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in &row.terms {
            if s == pivot {
                continue;
            }
            let Some(v) = i128::from(c).checked_mul(scale_row) else {
                return Ok(false);
            };
            acc.insert(s, v);
        }
        for &(fs, fc) in &formula.terms {
            let Some(add) = i128::from(fc).checked_mul(scale_form) else {
                return Ok(false);
            };
            let entry = acc.entry(fs).or_insert(0);
            let Some(sum) = (*entry).checked_add(add) else {
                return Ok(false);
            };
            *entry = sum;
        }
        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if val == 0 {
                continue;
            }
            let Ok(c64) = i64::try_from(val) else {
                return Ok(false);
            };
            if !domain::Coefficient::admits(i128::from(c64)) {
                return Ok(false);
            }
            new_terms.push((s, c64));
        }
        let Some(shift) = formula.rhs.checked_mul(scale_form) else {
            return Ok(false);
        };
        let new_lo = match row.lower {
            Some(l) => {
                let Some(scaled) = l.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nl) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nl) {
                    return Ok(false);
                }
                Some(nl)
            }
            None => None,
        };
        let new_hi = match row.upper {
            Some(u) => {
                let Some(scaled) = u.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nu) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nu) {
                    return Ok(false);
                }
                Some(nu)
            }
            None => None,
        };
        pending_rewrites.push((r_idx, new_terms, new_lo, new_hi));
    }

    let mut pending_obj_updates: Vec<(usize, i128, i128)> = Vec::new();
    for (o_idx, obj) in ws.objectives.iter().enumerate() {
        if let Some(&c_piv) = obj.terms.get(&pivot)
            && c_piv != 0
        {
            if c_piv % denom_i != 0 {
                return Ok(false);
            }
            let factor = c_piv / denom_i;
            let Some(const_delta) = formula.rhs.checked_mul(factor) else {
                return Ok(false);
            };
            if obj.constant.checked_add(const_delta).is_none() {
                return Ok(false);
            }
            for &(fs, fc) in &formula.terms {
                let Some(add) = i128::from(fc).checked_mul(factor) else {
                    return Ok(false);
                };
                let cur = obj.terms.get(&fs).copied().unwrap_or(0);
                let Some(next_val) = cur.checked_add(add) else {
                    return Ok(false);
                };
                if next_val != 0 && !domain::Coefficient::admits(next_val) {
                    return Ok(false);
                }
            }
            pending_obj_updates.push((o_idx, factor, const_delta));
        }
    }

    for (r_idx, new_terms, new_lo, new_hi) in pending_rewrites {
        rewritten_rows.push(r_idx);
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, new_terms);
    }
    for (o_idx, factor, const_delta) in pending_obj_updates {
        if let Some(obj) = ws.objectives.get_mut(o_idx) {
            let _ = obj.terms.remove(&pivot);
            if let Some(next_const) = obj.constant.checked_add(const_delta) {
                obj.constant = next_const;
            }
            for &(fs, fc) in &formula.terms {
                if let Some(add) = i128::from(fc).checked_mul(factor) {
                    let e = obj.terms.entry(fs).or_insert(0);
                    if let Some(next_e) = e.checked_add(add) {
                        *e = next_e;
                    }
                    if *e == 0 {
                        obj.terms.remove(&fs);
                    }
                }
            }
        }
    }

    rewritten_rows.push(pivot_row_idx);
    if ws.retire_row(pivot_row_idx) {
        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.eliminated.get_mut(pivot as usize) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        let column = problem::column::Id::new(pivot);
        match record_kind {
            SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    ws.records.push(record::Record::ScaledSubstituted {
                        column,
                        row: id,
                        denom: formula.denom,
                    });
                } else {
                    ws.records
                        .push(record::Record::Substituted { column, row: id });
                }
            }
            SubstitutionRecordKind::SlackFold => {
                ws.records
                    .push(record::Record::SlackFolded { column, row: id });
            }
            SubstitutionRecordKind::BoundSingleton => {
                ws.records
                    .push(record::Record::BoundSubstituted { column, row: id });
            }
        }
    } else if let Some(&synthetic_row) = ws.row_to_synthetic.get(&pivot_row_idx) {
        let column = problem::column::Id::new(pivot);
        let kind = match record_kind {
            SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    record::SyntheticSubstitutionKind::ScaledEquality {
                        denom: formula.denom,
                    }
                } else {
                    record::SyntheticSubstitutionKind::Equality
                }
            }
            SubstitutionRecordKind::SlackFold => record::SyntheticSubstitutionKind::SlackFold,
            SubstitutionRecordKind::BoundSingleton => {
                record::SyntheticSubstitutionKind::BoundSingleton
            }
        };
        ws.records.push(record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            kind,
        });
    }
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    Ok(true)
}

pub(super) fn fold_continuous_inequalities(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }

    let mut progress = false;
    for idx in 0..ws.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(&kind)) =
            (ws.boxes.get(idx), ws.opens.get(idx), ws.kinds.get(idx))
        else {
            continue;
        };
        if !matches!(kind, problem::column::Integrality::Continuous)
            || (open.both_bounded() && bounds.is_fixed())
        {
            continue;
        }

        let Some(incidents) = collect_open_fold_incidents(ws, idx, slot, clock) else {
            continue;
        };
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let cand = FoldCandidate {
            col_slot: slot,
            bounds,
            open,
            all_nonneg,
            all_nonpos,
        };
        let pairs = match *incidents.as_slice() {
            [a] => [(a, None), (a, None)],
            [a, b] => [(a, Some(b)), (b, Some(a))],
            _ => continue,
        };
        let try_count = if incidents.len() == 1 { 1 } else { 2 };
        for &(def_inc, other_inc) in pairs.iter().take(try_count) {
            if try_fold_continuous_slack(ws, cand, def_inc, other_inc, clock)? {
                progress = true;
                break;
            }
        }
    }

    Ok(progress)
}

fn collect_open_fold_incidents(
    ws: &working::Working,
    col_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> Option<Vec<RowIncident>> {
    let inc = ws.row_inc.get(col_idx)?;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inc.len().max(1)).unwrap_or(u64::MAX),
    );
    let mut live = Vec::with_capacity(MAX_FOLD_DEGREE);
    for &r_idx in inc {
        let row = ws.rows.get(r_idx)?;
        if !row.live {
            continue;
        }
        let coeff = reduce::row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            continue;
        }
        if row.guard != working::Guard::Open
            || row.shadow_of_indicator.is_some()
            || live.iter().any(|prev: &RowIncident| prev.row_idx == r_idx)
            || live.len() >= MAX_FOLD_DEGREE
        {
            return None;
        }
        live.push(RowIncident {
            row_idx: r_idx,
            coeff,
        });
    }
    if live.is_empty() { None } else { Some(live) }
}

fn try_fold_continuous_slack(
    ws: &mut working::Working,
    cand: FoldCandidate,
    def_inc: RowIncident,
    other_inc: Option<RowIncident>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Some(def_row) = ws.rows.get(def_inc.row_idx).cloned() else {
        return Ok(false);
    };
    if def_row.terms.len() < 2 {
        return Ok(false);
    }
    let Some((rhs, dir)) = fold_direction(def_inc.coeff, def_row.lower, def_row.upper) else {
        return Ok(false);
    };
    let cost_ok = match dir {
        FoldDirection::Increase => cand.all_nonpos,
        FoldDirection::Decrease => cand.all_nonneg,
    };
    if !cost_ok {
        return Ok(false);
    }

    let other_row = match other_inc {
        Some(other) => {
            let Some(row) = ws.rows.get(other.row_idx) else {
                return Ok(false);
            };
            if row_blocks_fold(row, other.coeff, dir) {
                return Ok(false);
            }
            Some(row)
        }
        None => None,
    };

    let Some(formula) = build_formula(
        ws,
        cand.col_slot,
        def_inc.coeff,
        rhs,
        &def_row.terms,
        problem::column::Integrality::Continuous,
    ) else {
        return Ok(false);
    };
    if other_inc.is_some() {
        let max_fill = if formula.denom == 1 {
            MAX_SUBSTITUTE_FILL
        } else {
            MAX_SCALED_SUBSTITUTE_FILL
        };
        if !substitution_preserves_sparsity(def_row.terms.len(), MAX_FOLD_DEGREE, max_fill) {
            return Ok(false);
        }
    }
    if !reduce_witness::is_implied_free_with_witness(
        ws,
        &formula,
        cand.bounds,
        cand.open,
        other_row,
    ) {
        return Ok(false);
    }

    apply_formula_substitution(
        ws,
        def_inc.row_idx,
        def_row.orig_id,
        formula,
        SubstitutionRecordKind::SlackFold,
        clock,
    )
}

pub(super) fn fold_direction(
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Option<(i128, FoldDirection)> {
    match (lower, upper) {
        (None, Some(hi)) => Some((
            hi,
            if coeff > 0 {
                FoldDirection::Increase
            } else {
                FoldDirection::Decrease
            },
        )),
        (Some(lo), None) => Some((
            lo,
            if coeff > 0 {
                FoldDirection::Decrease
            } else {
                FoldDirection::Increase
            },
        )),
        _ => None,
    }
}

pub(super) fn row_blocks_fold(
    other: &working::WorkingRow,
    other_coeff: i64,
    dir: FoldDirection,
) -> bool {
    if other.guard == working::Guard::Protected || other.shadow_of_indicator.is_some() {
        return true;
    }
    match dir {
        FoldDirection::Increase => {
            (other_coeff > 0 && other.upper.is_some()) || (other_coeff < 0 && other.lower.is_some())
        }
        FoldDirection::Decrease => {
            (other_coeff > 0 && other.lower.is_some()) || (other_coeff < 0 && other.upper.is_some())
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};

    use crate::lp_bridge::direct;
    use crate::policy;
    use crate::presolve::{aggregate, emit, record, working};

    #[test]
    fn equality_substitution_declines_objective_above_coeff_limit_and_i64_max() {
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let half_limit = 1_i64 << 45;

        // Case 1: Substituting `x = 2 * y` updates `y`'s objective coeff to `3 * 2^45 > 2^46`.
        let mut b1 = problem::builder::Builder::new();
        let x1 = b1.add_integer(0, 10).expect("x1");
        let y1 = b1.add_integer(0, 5).expect("y1");
        b1.add_linear_domain(vec![(x1, 1), (y1, -2)], domain::Range::Equal(0), origin(0))
            .expect("eq1");
        b1.add_linear_domain(vec![(x1, 1), (y1, 1)], domain::Range::AtMost(9), origin(1))
            .expect("ineq1");
        b1.objective(vec![(x1, half_limit), (y1, half_limit)])
            .expect("obj1");
        let prob1 = b1.build().expect("prob1");

        let mut clk1 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws1 = working::Working::from_problem(&prob1, None, &mut clk1).expect("ws1");
        let formula1 = working::Formula {
            column: u32::try_from(x1.slot()).expect("x1 slot"),
            denom: 1,
            rhs: 0,
            terms: vec![(u32::try_from(y1.slot()).expect("y1 slot"), 2)],
        };
        assert!(
            !super::apply_formula_substitution(
                &mut ws1,
                0,
                None,
                formula1,
                super::SubstitutionRecordKind::Equality,
                &mut clk1,
            )
            .expect("apply_formula_substitution 1")
        );
        let prog1 = aggregate::substitute_equalities_with_policy(
            &mut ws1,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000_000),
            None,
            &mut clk1,
        )
        .expect("aggregate 1");
        assert!(!prog1);
        assert!(
            !ws1.records
                .iter()
                .any(|r| matches!(r, record::Record::Substituted { .. })),
            "equality substitution must decline when objective coeff exceeds 2^46"
        );
        let red1 = emit::emit_reduced(&ws1, &prob1, None, &mut clk1).expect("emit_reduced 1");
        direct::lower_problem(&red1.problem).expect("LP lowering 1 must succeed");

        // Case 2: Substituting `x = 2^45 * y` updates `y`'s objective coeff to `2^91 > i64::MAX`.
        let mut b2 = problem::builder::Builder::new();
        let x2 = b2.add_integer(0, half_limit).expect("x2");
        let y2 = b2.add_binary().expect("y2");
        b2.add_linear_domain(
            vec![(x2, 1), (y2, -half_limit)],
            domain::Range::Equal(0),
            origin(10),
        )
        .expect("eq2");
        b2.add_linear_domain(
            vec![(x2, 1), (y2, 1)],
            domain::Range::AtMost(domain::BOUND_LIMIT),
            origin(11),
        )
        .expect("ineq2");
        b2.objective(vec![(x2, domain::COEFFICIENT_LIMIT)])
            .expect("obj2");
        let prob2 = b2.build().expect("prob2");

        let mut clk2 =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        let prog2 = aggregate::substitute_equalities_with_policy(
            &mut ws2,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000_000),
            None,
            &mut clk2,
        )
        .expect("aggregate 2");
        assert!(!prog2);
        assert!(
            !ws2.records
                .iter()
                .any(|r| matches!(r, record::Record::Substituted { .. })),
            "equality substitution must decline when objective coeff exceeds i64::MAX"
        );
        let red2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit_reduced 2");
        direct::lower_problem(&red2.problem).expect("LP lowering 2 must succeed");
    }
}
