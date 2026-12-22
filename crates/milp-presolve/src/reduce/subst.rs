//! Equality formula substitution, singleton bound folding, and continuous slack folding.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

pub(crate) mod fold;

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use super as reduce;
use super::super::{math, record, working};

pub(crate) const MAX_SUBSTITUTE_FILL: i128 = 12;
pub(crate) const MAX_SCALED_SUBSTITUTE_FILL: i128 = 8;
pub(crate) const MAX_PIVOT_DENOM: i64 = 64;

#[derive(Clone, Copy)]
pub(crate) enum SubstitutionRecordKind {
    Equality,
    SlackFold,
    BoundSingleton,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoldDirection {
    Increase,
    Decrease,
}

pub(super) fn substitution_preserves_sparsity(
    row_len: usize,
    deg: usize,
    max_net_fill: i128,
) -> bool {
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
pub(crate) struct LiveDegreeMemo {
    stamp: Vec<u32>,
    degrees: Vec<usize>,
    cur: u32,
}

impl LiveDegreeMemo {
    pub(crate) fn new() -> Self {
        Self {
            stamp: Vec::new(),
            degrees: Vec::new(),
            cur: 1,
        }
    }

    pub(crate) fn invalidate(&mut self) {
        if self.cur >= u32::MAX - 2 {
            self.stamp.fill(0);
            self.cur = 0;
        }
        self.cur = self.cur.saturating_add(1);
    }

    pub(crate) fn invalidate_formula(&mut self, formula: &working::Formula) {
        if let Some(st) = self.stamp.get_mut(formula.column as usize) {
            *st = 0;
        }
        for &(slot, _) in &formula.terms {
            if let Some(st) = self.stamp.get_mut(slot as usize) {
                *st = 0;
            }
        }
    }

    pub(crate) fn degree(&mut self, ws: &working::Working, idx: usize, slot: u32) -> usize {
        if self.stamp.get(idx).copied() == Some(self.cur)
            && let Some(&deg) = self.degrees.get(idx)
        {
            return deg;
        }
        let deg = live_degree(ws, idx, slot);
        if idx >= self.stamp.len() {
            let new_len = ws.cols.boxes.len().max(idx.saturating_add(1));
            self.stamp.resize(new_len, 0);
            self.degrees.resize(new_len, 0);
        }
        if let (Some(st), Some(d)) = (self.stamp.get_mut(idx), self.degrees.get_mut(idx)) {
            *st = self.cur;
            *d = deg;
        }
        deg
    }
}

pub(crate) fn live_degree(ws: &working::Working, idx: usize, slot: u32) -> usize {
    ws.inc.row_inc.get(idx).map_or(0, |v| {
        v.iter()
            .filter(|&&r| {
                ws.form
                    .rows
                    .get(r)
                    .is_some_and(|rw| rw.live && reduce::row_coeff(&rw.terms, slot) != 0)
            })
            .count()
    })
}

pub(crate) fn is_zero_cost(ws: &working::Working, slot: u32) -> bool {
    ws.form
        .objectives
        .iter()
        .all(|obj| obj.terms.get(&slot).copied().unwrap_or(0) == 0)
}

pub(crate) fn build_formula(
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
                    .cols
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
    let mut g = milp_exact::integer::gcd_u128(denom_abs, rhs_num.unsigned_abs());
    for &(s, c) in terms {
        if s != pivot && c != 0 {
            g = milp_exact::integer::gcd_u128(g, u128::from(c.unsigned_abs()));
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

pub(crate) fn apply_singleton_bound_substitution(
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
    let (Some(&bounds), Some(&open)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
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
    if let Some(row_mut) = ws.form.rows.get_mut(pivot_row_idx) {
        row_mut.lower = new_lo;
        row_mut.upper = new_hi;
    }
    ws.replace_row_terms(pivot_row_idx, remaining);

    if let Some(elim) = ws.cols.eliminated.get_mut(idx) {
        *elim = true;
        ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        ws.log.records.push(record::Record::BoundSubstituted {
            column: problem::column::Id::new(slot),
            row: id,
        });
    } else if let Some(&synthetic_row) = ws.form.row_to_synthetic.get(&pivot_row_idx) {
        ws.log.records.push(record::Record::SyntheticSubstituted {
            column: problem::column::Id::new(slot),
            synthetic_row,
            kind: record::SyntheticSubstitutionKind::BoundSingleton,
        });
    }
    ws.xform.push_substitute(formula);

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

fn is_strictly_sorted_terms(terms: &[(u32, i64)]) -> bool {
    terms.windows(2).all(|w| match (w.first(), w.get(1)) {
        (Some(&(a, _)), Some(&(b, _))) => a < b,
        _ => true,
    })
}

fn push_scaled_term(out: &mut Vec<(u32, i64)>, slot: u32, val: i128) -> bool {
    if val == 0 {
        return true;
    }
    let Ok(c64) = i64::try_from(val) else {
        return false;
    };
    if !domain::Coefficient::admits(i128::from(c64)) {
        return false;
    }
    out.push((slot, c64));
    true
}

fn merge_substituted_terms(
    row_terms: &[(u32, i64)],
    pivot: u32,
    scale_row: i128,
    formula_terms: &[(u32, i64)],
    scale_form: i128,
) -> Option<Vec<(u32, i64)>> {
    if !is_strictly_sorted_terms(row_terms) || !is_strictly_sorted_terms(formula_terms) {
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in row_terms {
            if s == pivot {
                continue;
            }
            acc.insert(s, i128::from(c).checked_mul(scale_row)?);
        }
        for &(fs, fc) in formula_terms {
            let add = i128::from(fc).checked_mul(scale_form)?;
            let entry = acc.entry(fs).or_insert(0);
            *entry = (*entry).checked_add(add)?;
        }
        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if !push_scaled_term(&mut new_terms, s, val) {
                return None;
            }
        }
        return Some(new_terms);
    }

    let mut new_terms = Vec::with_capacity(row_terms.len().saturating_add(formula_terms.len()));
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < row_terms.len() || j < formula_terms.len() {
        while let Some(&(rs, _)) = row_terms.get(i) {
            if rs == pivot {
                i = i.saturating_add(1);
            } else {
                break;
            }
        }
        match (row_terms.get(i), formula_terms.get(j)) {
            (Some(&(rs, rc)), Some(&(fs, fc))) => match rs.cmp(&fs) {
                std::cmp::Ordering::Less => {
                    let v = i128::from(rc).checked_mul(scale_row)?;
                    if !push_scaled_term(&mut new_terms, rs, v) {
                        return None;
                    }
                    i = i.saturating_add(1);
                }
                std::cmp::Ordering::Greater => {
                    let add = i128::from(fc).checked_mul(scale_form)?;
                    if !push_scaled_term(&mut new_terms, fs, add) {
                        return None;
                    }
                    j = j.saturating_add(1);
                }
                std::cmp::Ordering::Equal => {
                    let v = i128::from(rc).checked_mul(scale_row)?;
                    let add = i128::from(fc).checked_mul(scale_form)?;
                    let sum = v.checked_add(add)?;
                    if !push_scaled_term(&mut new_terms, rs, sum) {
                        return None;
                    }
                    i = i.saturating_add(1);
                    j = j.saturating_add(1);
                }
            },
            (Some(&(rs, rc)), None) => {
                let v = i128::from(rc).checked_mul(scale_row)?;
                if !push_scaled_term(&mut new_terms, rs, v) {
                    return None;
                }
                i = i.saturating_add(1);
            }
            (None, Some(&(fs, fc))) => {
                let add = i128::from(fc).checked_mul(scale_form)?;
                if !push_scaled_term(&mut new_terms, fs, add) {
                    return None;
                }
                j = j.saturating_add(1);
            }
            (None, None) => break,
        }
    }

    Some(new_terms)
}

pub(crate) fn apply_formula_substitution_tracking(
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

    let inc_rows: &[usize] = ws
        .inc
        .row_inc
        .get(pivot as usize)
        .map_or(&[], Vec::as_slice);
    let mut pending_rewrites = Vec::new();
    for &r_idx in inc_rows {
        if r_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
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
            let g = i128::try_from(milp_exact::integer::gcd_u128(
                denom_i.unsigned_abs(),
                a_piv_i.unsigned_abs(),
            ))
            .unwrap_or(1);
            (denom_i / g, a_piv_i / g)
        };
        let Some(new_terms) =
            merge_substituted_terms(&row.terms, pivot, scale_row, &formula.terms, scale_form)
        else {
            return Ok(false);
        };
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
    for (o_idx, obj) in ws.form.objectives.iter().enumerate() {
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
        if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, new_terms);
    }
    for (o_idx, factor, const_delta) in pending_obj_updates {
        if let Some(obj) = ws.form.objectives.get_mut(o_idx) {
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
        ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.cols.eliminated.get_mut(pivot as usize) {
        *elim = true;
        ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        let column = problem::column::Id::new(pivot);
        match record_kind {
            SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    ws.log.records.push(record::Record::ScaledSubstituted {
                        column,
                        row: id,
                        denom: formula.denom,
                    });
                } else {
                    ws.log
                        .records
                        .push(record::Record::Substituted { column, row: id });
                }
            }
            SubstitutionRecordKind::SlackFold => {
                ws.log
                    .records
                    .push(record::Record::SlackFolded { column, row: id });
            }
            SubstitutionRecordKind::BoundSingleton => {
                ws.log
                    .records
                    .push(record::Record::BoundSubstituted { column, row: id });
            }
        }
    } else if let Some(&synthetic_row) = ws.form.row_to_synthetic.get(&pivot_row_idx) {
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
        ws.log.records.push(record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            kind,
        });
    }
    ws.xform.push_substitute(formula);

    Ok(true)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::policy;

    use crate::{aggregate, emit, record, working};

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
            !ws1.log
                .records
                .iter()
                .any(|r| matches!(r, record::Record::Substituted { .. })),
            "equality substitution must decline when objective coeff exceeds 2^46"
        );
        let _red1 = emit::emit_reduced(&ws1, &prob1, None, &mut clk1).expect("emit_reduced 1");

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
            !ws2.log
                .records
                .iter()
                .any(|r| matches!(r, record::Record::Substituted { .. })),
            "equality substitution must decline when objective coeff exceeds i64::MAX"
        );
        let _red2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk2).expect("emit_reduced 2");
    }
}
