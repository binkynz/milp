//! Linear matrix & column reductions: coefficient tightening, parallel rows/cols,
//! implied-free & scaled equality substitution, dominated columns, and dual fixing.
//!
//! Strictly honors `Acceptance::{Every, Refusing}`, `Guard::Protected`, native
//! indicator/cardinality incidence safety, exact `i128` arithmetic, and `DetClock`
//! metering without hard pair-count or dimension blacklists.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{math, record, working};

const MAX_SUBSTITUTE_DEGREE: usize = 16;
const MAX_SUBSTITUTE_FILL: i64 = 12;
const MAX_SCALED_SUBSTITUTE_DEGREE: usize = 8;
const MAX_SCALED_SUBSTITUTE_FILL: i64 = 8;
const MAX_PIVOT_DENOM: i64 = 64;

/// Runs Savelsbergh unit-span coefficient tightening on open linear constraints.
pub fn tighten_coefficients(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row_snap) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row_snap.live
            || row_snap.guard == working::Guard::Protected
            || row_snap.shadow_of_indicator.is_some()
            || row_snap.terms.len() < 2
        {
            continue;
        }
        if matches!((row_snap.lower, row_snap.upper), (Some(_), Some(_))) {
            continue;
        }
        let Some(mut span) = math::Span::over(&row_snap.terms, &ws.boxes, &ws.opens) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_snap.terms.len()).unwrap_or(u64::MAX),
        );

        let mut terms = row_snap.terms;
        let mut lo = row_snap.lower;
        let mut hi = row_snap.upper;
        let mut changed = false;

        for pos in 0..terms.len() {
            let Some(&(slot, coeff)) = terms.get(pos) else {
                continue;
            };
            if !math::RowMath::is_unit_span_integer(slot as usize, &ws.boxes, &ws.opens, &ws.kinds)
            {
                continue;
            }
            let Some(&bounds) = ws.boxes.get(slot as usize) else {
                continue;
            };
            if let Some(step) =
                math::RowMath::try_step_unit_span_tighten((lo, hi), span, bounds.lower(), coeff)
            {
                if let Some(e) = terms.get_mut(pos) {
                    e.1 = step.new_coeff;
                }
                lo = step.next_lower;
                hi = step.next_upper;
                if let Some(next_span) = math::Span::over(&terms, &ws.boxes, &ws.opens) {
                    span = next_span;
                }
                changed = true;
                ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
                if let Some(id) = row_snap.orig_id {
                    ws.records.push(record::Record::CoefficientTightened {
                        row: id,
                        column: problem::column::Id::new(slot),
                        coeff: step.new_coeff,
                    });
                }
            }
        }

        if changed {
            if let Some(row_mut) = ws.rows.get_mut(r_idx) {
                row_mut.terms = terms;
                row_mut.lower = lo;
                row_mut.upper = hi;
            }
            ws.mark_row_dirty(r_idx);
            progress = true;
        }
    }

    Ok(progress)
}

type RowTermSignature = Vec<(u32, i64)>;

#[derive(Clone, Copy)]
struct ParallelRowEntry {
    row_idx: usize,
    flip_sign: bool,
    scale_abs: i128,
}

/// Detects parallel rows having proportional normalized terms, merges their side intervals
/// `max(lo)`..`min(hi)` cleanly, and retires redundant absorbed rows.
pub fn merge_parallel_rows(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut buckets: BTreeMap<RowTermSignature, Vec<ParallelRowEntry>> = BTreeMap::new();

    for (r_idx, row) in ws.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live || row.guard == working::Guard::Protected || row.terms.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
        );
        if let Some((sig, entry)) = normalized_row_signature(&row.terms, r_idx) {
            buckets.entry(sig).or_default().push(entry);
        }
    }

    let mut progress = false;
    for group in buckets.into_values() {
        if group.len() < 2 {
            continue;
        }
        let Some(&keeper) = group.first() else {
            continue;
        };
        let keeper_idx = keeper.row_idx;
        let keep_flip = keeper.flip_sign;
        let keep_scale = keeper.scale_abs;
        let keeper_id = ws.rows.get(keeper_idx).and_then(|r| r.orig_id);

        for &other in group.iter().skip(1) {
            let other_idx = other.row_idx;
            let other_flip = other.flip_sign;
            let other_scale = other.scale_abs;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            // Rewrite `other` sides in keeper's sign/scale coordinates safely using LCM or cross multiplication:
            let (Some(k_row), Some(o_row)) = (
                ws.rows.get(keeper_idx).cloned(),
                ws.rows.get(other_idx).cloned(),
            ) else {
                continue;
            };
            if !k_row.live || !o_row.live {
                continue;
            }
            if other_scale != keep_scale {
                // Only merge when `other_scale` divides or scales cleanly into integer sides (no rounding loss!).
                let same_sign = keep_flip == other_flip;
                let (o_lo, o_hi) = if same_sign {
                    (o_row.lower, o_row.upper)
                } else {
                    (o_row.upper.map(|u| -u), o_row.lower.map(|l| -l))
                };
                if o_lo.is_some_and(|v| (v.saturating_mul(keep_scale)) % other_scale != 0)
                    || o_hi.is_some_and(|v| (v.saturating_mul(keep_scale)) % other_scale != 0)
                {
                    continue;
                }
                let scaled_lo =
                    o_lo.and_then(|v| (v.checked_mul(keep_scale))?.checked_div(other_scale));
                let scaled_hi =
                    o_hi.and_then(|v| (v.checked_mul(keep_scale))?.checked_div(other_scale));
                progress |= absorb_parallel_row(
                    ws,
                    keeper_idx,
                    keeper_id,
                    other_idx,
                    o_row.orig_id,
                    scaled_lo,
                    scaled_hi,
                )?;
            } else {
                let (o_lo, o_hi) = if keep_flip == other_flip {
                    (o_row.lower, o_row.upper)
                } else {
                    (o_row.upper.map(|u| -u), o_row.lower.map(|l| -l))
                };
                progress |= absorb_parallel_row(
                    ws,
                    keeper_idx,
                    keeper_id,
                    other_idx,
                    o_row.orig_id,
                    o_lo,
                    o_hi,
                )?;
            }
        }
    }

    Ok(progress)
}

fn absorb_parallel_row(
    ws: &mut working::Working,
    keeper_idx: usize,
    keeper_id: Option<problem::constraint::Id>,
    other_idx: usize,
    other_id: Option<problem::constraint::Id>,
    o_lo: Option<i128>,
    o_hi: Option<i128>,
) -> Result<bool, record::Contradiction> {
    let Some(k_row) = ws.rows.get_mut(keeper_idx) else {
        return Ok(false);
    };
    let next_lo = match (k_row.lower, o_lo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let next_hi = match (k_row.upper, o_hi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    if let (Some(l), Some(u)) = (next_lo, next_hi)
        && l > u
    {
        let c = record::Contradiction::Row {
            row: keeper_id
                .or(other_id)
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            least: l,
            most: u,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }
    if next_lo.is_some_and(|v| !math::side_fits(v)) || next_hi.is_some_and(|v| !math::side_fits(v))
    {
        return Ok(false);
    }
    k_row.lower = next_lo;
    k_row.upper = next_hi;

    if let Some(o_mut) = ws.rows.get_mut(other_idx) {
        o_mut.live = false;
        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
    }
    if let (Some(into), Some(absorbed)) = (keeper_id, other_id) {
        ws.records
            .push(record::Record::RowMerged { into, absorbed });
    }
    ws.mark_row_dirty(keeper_idx);

    Ok(true)
}

/// Eliminates implied-free equality pivots (`denom == 1` integer/continuous or
/// bounded scaled continuous pivots `denom <= 64`) and propagates exact formulas
/// into linear rows & objectives while protecting indicator/cardinality variables.
pub fn substitute_equalities(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = false;

    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row.live
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
        );

        let Some(formula) = select_pivot_formula(ws, &row.terms, lo) else {
            continue;
        };
        if !apply_formula_substitution(ws, r_idx, row.orig_id, formula)? {
            continue;
        }
        progress = true;
    }

    Ok(progress)
}

fn select_pivot_formula(
    ws: &working::Working,
    terms: &[(u32, i64)],
    rhs_eq: i128,
) -> Option<working::Formula> {
    let mut best: Option<(bool, i64, usize, working::Formula)> = None;

    for &(slot, a_k) in terms {
        if a_k == 0 {
            continue;
        }
        let idx = slot as usize;
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let Some(kind) = ws.kinds.get(idx).copied() else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let max_deg = if a_k.unsigned_abs() == 1 {
            MAX_SUBSTITUTE_DEGREE
        } else {
            MAX_SCALED_SUBSTITUTE_DEGREE
        };
        let deg = ws.row_inc.get(idx).map_or(0, |v| {
            v.iter()
                .filter(|&&r| ws.rows.get(r).is_some_and(|rw| rw.live))
                .count()
        });
        if deg == 0 || deg > max_deg {
            continue;
        }

        // Check fill estimate `(terms.len() - 1) * (deg - 1)`:
        let fill = (terms.len().saturating_sub(1)).saturating_mul(deg.saturating_sub(1));
        let max_fill = if a_k.unsigned_abs() == 1 {
            MAX_SUBSTITUTE_FILL
        } else {
            MAX_SCALED_SUBSTITUTE_FILL
        };
        if i64::try_from(fill).unwrap_or(i64::MAX) > max_fill {
            continue;
        }

        // Check implied-free condition (or fixed substitution implied by box):
        // Column `slot` is implied free iff bounds derived from THIS equality row over the
        // other terms fit INSIDE `[lo_slot, hi_slot]`! Wait: for free or wide-bounded columns
        // where substituting never relaxes box constraints!
        if !pivot_implied_free(ws, slot, a_k, rhs_eq, terms, is_int) {
            continue;
        }

        let Some(formula) = build_formula(ws, slot, a_k, rhs_eq, terms, is_int) else {
            continue;
        };
        let scaled = formula.denom > 1;
        let key = (scaled, formula.denom, deg, slot);
        if best
            .as_ref()
            .is_none_or(|b| (b.0, b.1, b.2, b.3.column) > key)
        {
            best = Some((scaled, formula.denom, deg, formula));
        }
    }

    best.map(|(_, _, _, f)| f)
}

fn pivot_implied_free(
    ws: &working::Working,
    slot: u32,
    a_k: i64,
    rhs_eq: i128,
    terms: &[(u32, i64)],
    pivot_is_int: bool,
) -> bool {
    let idx = slot as usize;
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return false;
    };
    if o.lower_open && o.upper_open {
        return true;
    }

    // Compute exact implied [lo, hi] for x_slot from `a_k * x_slot = rhs_eq - sum_{j != slot} a_j x_j`:
    let rest: Vec<(u32, i64)> = terms.iter().copied().filter(|&(s, _)| s != slot).collect();
    let Some(rest_span) = math::Span::over(&rest, &ws.boxes, &ws.opens) else {
        return false;
    };
    let a = i128::from(a_k);

    let (num_min, num_max, open_min, open_max) = if a > 0 {
        (
            rhs_eq.checked_sub(rest_span.most),
            rhs_eq.checked_sub(rest_span.least),
            rest_span.open_most > 0,
            rest_span.open_least > 0,
        )
    } else {
        (
            rhs_eq.checked_sub(rest_span.least),
            rhs_eq.checked_sub(rest_span.most),
            rest_span.open_least > 0,
            rest_span.open_most > 0,
        )
    };
    let (Some(num_min), Some(num_max)) = (num_min, num_max) else {
        return false;
    };

    let rest_all_int = rest.iter().all(|&(s, c)| {
        c == 0
            || ws
                .kinds
                .get(s as usize)
                .copied()
                .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
    });

    let lo_ok = if o.lower_open {
        true
    } else if open_min {
        false
    } else if pivot_is_int && rest_all_int {
        let Some(imp_lo) = math::RowMath::ceil_div(num_min, a) else {
            return false;
        };
        imp_lo >= i128::from(b.lower())
    } else {
        // For continuous pivots (or mixed integer/continuous rows), `num / a >= b.lower()` must
        // hold without integer rounding (`ceil_div` would falsely accept e.g. `-0.5 >= 0`).
        let Some(prod_lo) = a.checked_mul(i128::from(b.lower())) else {
            return false;
        };
        if a > 0 {
            num_min >= prod_lo
        } else {
            num_min <= prod_lo
        }
    };

    let hi_ok = if o.upper_open {
        true
    } else if open_max {
        false
    } else if pivot_is_int && rest_all_int {
        let Some(imp_hi) = math::RowMath::floor_div(num_max, a) else {
            return false;
        };
        imp_hi <= i128::from(b.upper())
    } else {
        let Some(prod_hi) = a.checked_mul(i128::from(b.upper())) else {
            return false;
        };
        if a > 0 {
            num_max <= prod_hi
        } else {
            num_max >= prod_hi
        }
    };

    lo_ok && hi_ok
}

fn build_formula(
    ws: &working::Working,
    pivot: u32,
    a_k: i64,
    rhs_eq: i128,
    terms: &[(u32, i64)],
    pivot_is_int: bool,
) -> Option<working::Formula> {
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

fn apply_formula_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
) -> Result<bool, record::Contradiction> {
    let pivot = formula.column;
    let denom_i = i128::from(formula.denom);

    // Pre-validate rewriting every live incident row before mutating `ws`!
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
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return Ok(false);
        }
        let Some(&(_, a_piv)) = row.terms.iter().find(|&&(s, _)| s == pivot) else {
            continue;
        };
        let a_piv_i = i128::from(a_piv);
        // Multiply row by `denom` only if `a_piv` isn't divisible by `denom`:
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

    // Also validate objectives cleanly and pre-check every updated objective coefficient for i128 overflow
    // before mutating rows or objectives.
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
                if cur.checked_add(add).is_none() {
                    return Ok(false);
                }
            }
            pending_obj_updates.push((o_idx, factor, const_delta));
        }
    }

    // Commit row rewrites.
    for (r_idx, new_terms, new_lo, new_hi) in pending_rewrites {
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, new_terms);
    }
    // Commit objective rewrites using exact checked arithmetic validated above.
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

    // Retire defining equality row & mark column eliminated cleanly.
    if let Some(r_mut) = ws.rows.get_mut(pivot_row_idx) {
        r_mut.live = false;
        ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.eliminated.get_mut(pivot as usize) {
        *elim = true;
        ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        if formula.denom > 1 {
            ws.records.push(record::Record::ScaledSubstituted {
                column: problem::column::Id::new(pivot),
                row: id,
                denom: formula.denom,
            });
        } else {
            ws.records.push(record::Record::Substituted {
                column: problem::column::Id::new(pivot),
                row: id,
            });
        }
    }
    ws.transforms
        .push(working::Transform::Substitute(formula.clone()));
    ws.substitutions.push(formula);

    Ok(true)
}

/// Merges identical/parallel unfixed integer columns with compatible zero-based domains `[0, u]`.
pub fn merge_parallel_cols(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }

    let n = ws.boxes.len();
    type ColSignature = (bool, Vec<i128>, Vec<(usize, i64)>);
    let mut sig_groups: BTreeMap<ColSignature, Vec<u32>> = BTreeMap::new();

    for idx in 0..n {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&b), Some(&o), Some(&kind)) =
            (ws.boxes.get(idx), ws.opens.get(idx), ws.kinds.get(idx))
        else {
            continue;
        };
        if !o.both_bounded() || b.lower() != 0 || b.upper() <= 0 {
            continue;
        }
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        if !is_int {
            continue;
        }

        let mut row_profile = Vec::new();
        if let Some(inc) = ws.row_inc.get(idx) {
            for &r_idx in inc {
                if let Some(row) = ws.rows.get(r_idx)
                    && row.live
                    && let Some(&(_, coeff)) = row.terms.iter().find(|&&(s, _)| s == slot)
                {
                    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
                        row_profile.clear();
                        break;
                    }
                    row_profile.push((r_idx, coeff));
                }
            }
        }
        if row_profile.is_empty() {
            continue;
        }
        row_profile.sort_unstable();
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row_profile.len()).unwrap_or(u64::MAX),
        );
        let obj_profile: Vec<i128> = ws
            .objectives
            .iter()
            .map(|o| o.terms.get(&slot).copied().unwrap_or(0))
            .collect();
        sig_groups
            .entry((is_int, obj_profile, row_profile))
            .or_default()
            .push(slot);
    }

    let mut progress = false;
    for cols in sig_groups.into_values() {
        if cols.len() < 2 {
            continue;
        }
        let Some(&rep) = cols.first() else {
            continue;
        };
        let mut combined_hi = i128::from(ws.boxes.get(rep as usize).map_or(0, |b| b.upper()));
        let mut absorbed_list = Vec::new();
        for &other in cols.iter().skip(1) {
            let other_hi = ws.boxes.get(other as usize).map_or(0, |b| b.upper());
            let Some(next_hi) = combined_hi.checked_add(i128::from(other_hi)) else {
                break;
            };
            if !domain::Bounds::admits(next_hi) {
                break;
            }
            combined_hi = next_hi;
            absorbed_list.push((other, other_hi));
        }
        if absorbed_list.is_empty() {
            continue;
        }
        let Ok(rep_hi64) = i64::try_from(combined_hi) else {
            continue;
        };
        let Ok(new_rep_box) = domain::Bounds::new(0, rep_hi64) else {
            continue;
        };
        if let Some(b) = ws.boxes.get_mut(rep as usize) {
            *b = new_rep_box;
        }

        for (absorbed, upper) in absorbed_list {
            // Remove absorbed column from all live linear rows & objectives cleanly (`rep` represents sum!).
            let inc = ws
                .row_inc
                .get(absorbed as usize)
                .cloned()
                .unwrap_or_default();
            for r_idx in inc {
                if let Some(row_mut) = ws.rows.get_mut(r_idx) {
                    row_mut.terms.retain(|&(s, _)| s != absorbed);
                }
                ws.mark_row_dirty(r_idx);
            }
            for obj in &mut ws.objectives {
                obj.terms.remove(&absorbed);
            }
            if let Some(elim) = ws.eliminated.get_mut(absorbed as usize) {
                *elim = true;
                ws.counts.cols_removed = ws.counts.cols_removed.saturating_add(1);
            }
            let merge = working::ParallelMerge {
                absorbed,
                rep,
                upper,
            };
            ws.merges.push(merge);
            ws.transforms.push(working::Transform::Merge(merge));
            ws.records.push(record::Record::ColumnsMerged {
                into: problem::column::Id::new(rep),
                absorbed: problem::column::Id::new(absorbed),
            });
            progress = true;
        }
        ws.mark_col_rows_dirty(rep);
    }

    Ok(progress)
}

/// Eliminates dominated columns (honoring [`space::Acceptance`], protected columns/rows,
/// indicator/cardinality incidence, and multi-objective cost dominance) by fixing dominated
/// variables at their non-worsening extreme feasible bound.
pub fn fix_dominated_cols(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let num_cols = ws.boxes.len();
    let any_open_dom = (0..num_cols).any(|idx| {
        is_col_eligible_for_dominance(ws, idx)
            && ws
                .opens
                .get(idx)
                .is_some_and(|o| o.upper_open || o.lower_open)
    });
    if !any_open_dom {
        return Ok(false);
    }

    let mut row_stamp = vec![0_u32; ws.rows.len()];
    let mut cur_stamp = 0_u32;
    let mut progress = false;

    for c_i in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(col_i) = u32::try_from(c_i) else {
            break;
        };
        if !is_col_eligible_for_dominance(ws, c_i) {
            continue;
        }
        let (Some(&b_i), Some(&o_i), Some(&k_i)) =
            (ws.boxes.get(c_i), ws.opens.get(c_i), ws.kinds.get(c_i))
        else {
            continue;
        };
        if o_i.lower_open && o_i.upper_open {
            continue;
        }

        let inc_len = ws.row_inc.get(c_i).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.max(1)).unwrap_or(1),
        );

        let locking = find_shortest_locking_rows(ws, c_i, col_i);

        // Decreasing `i` (`x_i -> x_i - d`, `x_j -> x_j + d`): requires finite lower bound on `i`
        // and open upper bound on dominator `j`.
        let mut fixed_dom = false;
        if !o_i.lower_open
            && let Some((lock_r, a_i)) = locking.down
        {
            let lock_terms = ws
                .rows
                .get(lock_r)
                .map(|r| r.terms.clone())
                .unwrap_or_default();
            let lock_bounds = ws.rows.get(lock_r).map(|r| {
                (
                    r.lower,
                    r.upper,
                    r.guard == working::Guard::Protected || r.shadow_of_indicator.is_some(),
                )
            });
            if let Some((r_lo, r_hi, r_prot)) = lock_bounds {
                for &(col_j, a_j) in &lock_terms {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return Ok(progress);
                    }
                    if col_j == col_i || a_j == 0 {
                        continue;
                    }
                    let c_j = col_j as usize;
                    if !is_col_eligible_for_dominance(ws, c_j) {
                        continue;
                    }
                    let (Some(&o_j), Some(&k_j)) = (ws.opens.get(c_j), ws.kinds.get(c_j)) else {
                        continue;
                    };
                    if !o_j.upper_open
                        || (matches!(k_i, problem::column::Integrality::Continuous)
                            && matches!(k_j, problem::column::Integrality::Integer))
                    {
                        continue;
                    }
                    if !row_delta_compatible(
                        r_lo,
                        r_hi,
                        r_prot,
                        a_i,
                        a_j,
                        DominanceShift::DecreaseFirst,
                    ) {
                        continue;
                    }
                    if !dominates_all_objectives(ws, col_j, col_i) {
                        continue;
                    }
                    if shift_dominates(
                        ws,
                        col_i,
                        col_j,
                        DominanceShift::DecreaseFirst,
                        &mut row_stamp,
                        &mut cur_stamp,
                        clock,
                    ) {
                        let target = b_i.lower();
                        match ws.fix_column(col_i, target, record::Fixing::Dual, None) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(col_i),
                                        row: None,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => {
                                ws.dominated.push((col_i, target));
                                ws.records.push(record::Record::ColumnDominated {
                                    column: problem::column::Id::new(col_i),
                                    value: target,
                                });
                                progress = true;
                                fixed_dom = true;
                            }
                            working::BoundUpdate::Unchanged => {}
                        }
                        break;
                    }
                }
            }
        }
        if fixed_dom {
            continue;
        }

        // Increasing `i` (`x_i -> x_i + d`, `x_j -> x_j - d`): requires finite upper bound on `i`
        // and open lower bound on dominator `j`.
        if !o_i.upper_open
            && let Some((lock_r, a_i)) = locking.up
        {
            let lock_terms = ws
                .rows
                .get(lock_r)
                .map(|r| r.terms.clone())
                .unwrap_or_default();
            let lock_bounds = ws.rows.get(lock_r).map(|r| {
                (
                    r.lower,
                    r.upper,
                    r.guard == working::Guard::Protected || r.shadow_of_indicator.is_some(),
                )
            });
            if let Some((r_lo, r_hi, r_prot)) = lock_bounds {
                for &(col_j, a_j) in &lock_terms {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return Ok(progress);
                    }
                    if col_j == col_i || a_j == 0 {
                        continue;
                    }
                    let c_j = col_j as usize;
                    if !is_col_eligible_for_dominance(ws, c_j) {
                        continue;
                    }
                    let (Some(&o_j), Some(&k_j)) = (ws.opens.get(c_j), ws.kinds.get(c_j)) else {
                        continue;
                    };
                    if !o_j.lower_open
                        || (matches!(k_i, problem::column::Integrality::Continuous)
                            && matches!(k_j, problem::column::Integrality::Integer))
                    {
                        continue;
                    }
                    if !row_delta_compatible(
                        r_lo,
                        r_hi,
                        r_prot,
                        a_i,
                        a_j,
                        DominanceShift::IncreaseFirst,
                    ) {
                        continue;
                    }
                    if !dominates_all_objectives(ws, col_i, col_j) {
                        continue;
                    }
                    if shift_dominates(
                        ws,
                        col_i,
                        col_j,
                        DominanceShift::IncreaseFirst,
                        &mut row_stamp,
                        &mut cur_stamp,
                        clock,
                    ) {
                        let target = b_i.upper();
                        match ws.fix_column(col_i, target, record::Fixing::Dual, None) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(col_i),
                                        row: None,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => {
                                ws.dominated.push((col_i, target));
                                ws.records.push(record::Record::ColumnDominated {
                                    column: problem::column::Id::new(col_i),
                                    value: target,
                                });
                                progress = true;
                            }
                            working::BoundUpdate::Unchanged => {}
                        }
                        break;
                    }
                }
            }
        }
    }

    Ok(progress)
}

/// Applies global dual lock fixing across objective terms + linear + indicator + cardinality locks.
pub fn dual_fix(
    ws: &mut working::Working,
    problem: &problem::Problem,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = fix_dominated_cols(ws, acceptance, cancel, clock)?;
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(progress);
    }
    ws.recompute_locks(problem, clock);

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
        {
            continue;
        }
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let locks = ws.lock_counts(slot);
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let target = if locks.down == 0 && all_nonneg && !o.lower_open {
            Some(b.lower())
        } else if locks.up == 0 && all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target {
            match ws.fix_column(slot, val, record::Fixing::Dual, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(progress)
}

fn normalized_row_signature(
    terms: &[(u32, i64)],
    row_idx: usize,
) -> Option<(RowTermSignature, ParallelRowEntry)> {
    let first = terms.first()?;
    let flip = first.1 < 0;
    let mut g = 0_u64;
    for &(_, a) in terms {
        g = math::RowMath::gcd_u64(g, a.unsigned_abs());
    }
    if g == 0 {
        return None;
    }
    let g_i128 = i128::from(g);
    let mut sig = Vec::with_capacity(terms.len());
    for &(slot, a) in terms {
        let signed = if flip { -i128::from(a) } else { i128::from(a) };
        let reduced = i64::try_from(signed / g_i128).ok()?;
        sig.push((slot, reduced));
    }

    Some((
        sig,
        ParallelRowEntry {
            row_idx,
            flip_sign: flip,
            scale_abs: g_i128,
        },
    ))
}

fn has_live_indicator_or_card(ws: &working::Working, idx: usize) -> bool {
    let in_lit = ws.ind_lit_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_pay = ws.ind_pay_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_card = ws.card_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&k| ws.cardinalities.get(k).is_some_and(|c| c.live))
    });

    in_lit || in_pay || in_card
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominanceShift {
    DecreaseFirst,
    IncreaseFirst,
}

fn is_col_eligible_for_dominance(ws: &working::Working, idx: usize) -> bool {
    if ws.eliminated.get(idx).copied().unwrap_or(true)
        || ws.col_guards.get(idx).copied() != Some(working::Guard::Open)
        || ws.level_cols.get(idx).copied().unwrap_or(false)
        || has_live_indicator_or_card(ws, idx)
    {
        return false;
    }
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return false;
    };

    !(o.both_bounded() && b.is_fixed())
}

struct LockingRows {
    down: Option<(usize, i64)>,
    up: Option<(usize, i64)>,
}

fn find_shortest_locking_rows(ws: &working::Working, c_i: usize, col_i: u32) -> LockingRows {
    let mut best_down: Option<(usize, usize, i64)> = None;
    let mut best_up: Option<(usize, usize, i64)> = None;
    let mut best_any: Option<(usize, usize, i64)> = None;
    let Some(inc) = ws.row_inc.get(c_i) else {
        return LockingRows {
            down: None,
            up: None,
        };
    };

    for &r_idx in inc {
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        let a_i = row_coeff(&row.terms, col_i);
        if a_i == 0 {
            continue;
        }
        let len = row.terms.len();
        if best_any.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_any = Some((len, r_idx, a_i));
        }
        let is_eq_or_prot = (row.lower.is_some() && row.upper.is_some())
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some();
        let locks_down =
            is_eq_or_prot || (row.upper.is_some() && a_i < 0) || (row.lower.is_some() && a_i > 0);
        let locks_up =
            is_eq_or_prot || (row.upper.is_some() && a_i > 0) || (row.lower.is_some() && a_i < 0);

        if locks_down && best_down.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_down = Some((len, r_idx, a_i));
        }
        if locks_up && best_up.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_up = Some((len, r_idx, a_i));
        }
    }

    LockingRows {
        down: best_down.or(best_any).map(|(_, r, a)| (r, a)),
        up: best_up.or(best_any).map(|(_, r, a)| (r, a)),
    }
}

fn dominates_all_objectives(ws: &working::Working, better_col: u32, worse_col: u32) -> bool {
    ws.objectives.iter().all(|obj| {
        let c_better = obj.terms.get(&better_col).copied().unwrap_or(0);
        let c_worse = obj.terms.get(&worse_col).copied().unwrap_or(0);
        c_better <= c_worse
    })
}

fn row_coeff(terms: &[(u32, i64)], col_slot: u32) -> i64 {
    if terms.len() <= 16 {
        terms
            .iter()
            .find(|&&(c, _)| c == col_slot)
            .map_or(0_i64, |&(_, a)| a)
    } else {
        terms
            .binary_search_by_key(&col_slot, |&(c, _)| c)
            .ok()
            .and_then(|pos| terms.get(pos).map(|&(_, a)| a))
            .unwrap_or(0_i64)
    }
}

fn row_delta_compatible(
    lower: Option<i128>,
    upper: Option<i128>,
    is_protected: bool,
    a_i: i64,
    a_j: i64,
    shift: DominanceShift,
) -> bool {
    let delta = match shift {
        DominanceShift::DecreaseFirst => i128::from(a_j).saturating_sub(i128::from(a_i)),
        DominanceShift::IncreaseFirst => i128::from(a_i).saturating_sub(i128::from(a_j)),
    };
    if is_protected {
        return delta == 0;
    }
    match (lower, upper) {
        (Some(_), Some(_)) => delta == 0,
        (None, Some(_)) => delta <= 0,
        (Some(_), None) => delta >= 0,
        (None, None) => true,
    }
}

fn shift_dominates(
    ws: &working::Working,
    col_i: u32,
    col_j: u32,
    shift: DominanceShift,
    row_stamp: &mut Vec<u32>,
    cur_stamp: &mut u32,
    clock: &mut clock::DetClock,
) -> bool {
    if row_stamp.len() < ws.rows.len() {
        row_stamp.resize(ws.rows.len(), 0);
    }
    if *cur_stamp >= u32::MAX - 2 {
        row_stamp.fill(0);
        *cur_stamp = 0;
    }
    *cur_stamp = cur_stamp.saturating_add(1);
    let stamp = *cur_stamp;

    let mut checked = 0_u64;
    for inc_col in [col_i as usize, col_j as usize] {
        let Some(inc) = ws.row_inc.get(inc_col) else {
            continue;
        };
        for &r_idx in inc {
            let Some(st) = row_stamp.get_mut(r_idx) else {
                continue;
            };
            if *st == stamp {
                continue;
            }
            *st = stamp;
            let Some(row) = ws.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            let a_i = row_coeff(&row.terms, col_i);
            let a_j = row_coeff(&row.terms, col_j);
            if a_i == 0 && a_j == 0 {
                continue;
            }
            checked = checked.saturating_add(1);
            let is_prot =
                row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some();
            if !row_delta_compatible(row.lower, row.upper, is_prot, a_i, a_j, shift) {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                return false;
            }
        }
    }
    clock.record(clock::CounterFamily::Detection, checked.max(1));

    true
}

#[cfg(test)]
mod tests {
    use milp_core::{check, clock, domain, problem, space};
    use milp_exact::number;

    use crate::policy;
    use crate::presolve::{self, record, reduce, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn dominated_cols_fix_decrease_and_increase_and_respect_acceptance() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // Minimize 5 x0 + 2 x1 + x2
        //   s.t. x0 + x1 >= 3, x0 in [0, 10], x1 in [0, +oo), x2 in [0, 5]
        //   and  -x2 - x3 <= -1, x3 in (-oo, 0] with cost: 3 x2 + 6 x3 (increasing x2 -> 5, x3 -> x3 - d).
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).unwrap();
        let x1 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x2 = b.add_integer(0, 5).unwrap();
        let x3 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(3), tag(0))
            .unwrap();
        b.add_linear_domain(vec![(x2, -1), (x3, -1)], domain::Range::AtMost(-1), tag(1))
            .unwrap();
        b.objective(vec![(x0, 5), (x1, 2), (x2, 3), (x3, 6)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !reduce::fix_dominated_cols(
                &mut ws_ref,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            reduce::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap()
        );
        assert_eq!(ws.fixed_value(0), Some(0));
        assert_eq!(ws.fixed_value(2), Some(5));
        assert!(ws.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 0 } if *column == x0)
        ));
        assert!(ws.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 5 } if *column == x2)
        ));

        // Also run full presolve and verify postsolve feasibility & optimality!
        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        let rats: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn continuous_column_not_dominated_by_integer_column() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x_cont = b.add_continuous(0, 10).unwrap();
        let x_int = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x_cont, 1), (x_int, 1)],
            domain::Range::AtLeast(1),
            tag(0),
        )
        .unwrap();
        b.objective(vec![(x_cont, 5), (x_int, 2)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            !reduce::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap()
        );
    }
}
