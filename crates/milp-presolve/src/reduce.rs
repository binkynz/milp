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

pub(crate) mod dominance;
pub(crate) mod dual;
pub(crate) mod parallel_cols;
pub(crate) mod parallel_rows;
pub(crate) mod spans;
pub(crate) mod subst;
pub(crate) mod witness;

use milp_core::{clock, problem};

use super::{math, pacer, record, working};

/// Runs Savelsbergh general-integer coefficient tightening on open linear constraints
/// to fixpoint per row under `DetClock` and cancellation.
pub fn tighten_coefficients(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for r_idx in 0..ws.form.rows.len() {
        if pacer::interrupted(cancel, clock) {
            return Ok(progress);
        }
        progress |= tighten_row_coefficients(ws, r_idx, cancel, clock);
    }

    Ok(progress)
}

/// One-sided row under integer coefficient tightening.
struct RowTightening {
    r_idx: usize,
    span: math::Span,
    /// Current `(lower, upper)` sides.
    sides: (Option<i128>, Option<i128>),
    /// Tightened copy of the row terms, present once any coefficient changed.
    terms: Option<Vec<(u32, i64)>>,
}

impl RowTightening {
    /// Tightens the term at `pos`, returning whether its coefficient changed.
    fn try_term(&mut self, ws: &mut working::Working, pos: usize) -> bool {
        let Some(row) = ws.form.rows.get(self.r_idx) else {
            return false;
        };
        let current = self.terms.as_ref().unwrap_or(&row.terms);
        let Some(&(slot, coeff)) = current.get(pos) else {
            return false;
        };
        let idx = slot as usize;
        if ws.cols.kinds.get(idx).copied() != Some(problem::column::Integrality::Integer) {
            return false;
        }
        let (Some(&bounds), Some(&open)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            return false;
        };
        let Some(step) =
            math::RowMath::try_step_int_tighten(self.sides, self.span, bounds, open, coeff)
        else {
            return false;
        };
        let terms = self.terms.get_or_insert_with(|| row.terms.clone());
        if let Some(entry) = terms.get_mut(pos) {
            entry.1 = step.new_coeff;
        }
        self.sides = (step.next_lower, step.next_upper);
        if !self
            .span
            .adjust_term_coeff(coeff, step.new_coeff, bounds, open)
            && let Some(next_span) = math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens)
        {
            self.span = next_span;
        }
        debug_assert_eq!(
            math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens),
            Some(self.span)
        );
        ws.log.counts.coeffs_tightened = ws.log.counts.coeffs_tightened.saturating_add(1);
        ws.log_coefficient_tightened(self.r_idx, slot, step.new_coeff);
        true
    }
}

/// Tightens one open one-sided row to fixpoint, returning whether it changed.
fn tighten_row_coefficients(
    ws: &mut working::Working,
    r_idx: usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !row_ref.live
        || row_ref.guard == working::Guard::Protected
        || row_ref.shadow_of_indicator.is_some()
        || row_ref.terms.len() < 2
        || matches!((row_ref.lower, row_ref.upper), (Some(_), Some(_)))
    {
        return false;
    }
    let Some(span) = math::Span::over(&row_ref.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    let terms_len = row_ref.terms.len();
    let mut tightening = RowTightening {
        r_idx,
        span,
        sides: (row_ref.lower, row_ref.upper),
        terms: None,
    };
    while !pacer::interrupted(cancel, clock) {
        clock.record_scan(terms_len);
        let mut sweep_changed = false;
        for pos in 0..terms_len {
            sweep_changed |= tightening.try_term(ws, pos);
        }
        if !sweep_changed {
            break;
        }
    }

    let Some(terms) = tightening.terms else {
        return false;
    };
    if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
        row_mut.terms = terms;
        (row_mut.lower, row_mut.upper) = tightening.sides;
    }
    ws.mark_row_dirty(r_idx);
    true
}

pub(super) fn has_live_indicator_or_card(ws: &working::Working, idx: usize) -> bool {
    let in_lit = ws.inc.ind_lit_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.form.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_pay = ws.inc.ind_pay_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.form.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_card = ws.inc.card_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&k| ws.form.cardinalities.get(k).is_some_and(|c| c.live))
    });

    in_lit || in_pay || in_card
}
pub(super) fn row_coeff(terms: &[(u32, i64)], col_slot: u32) -> i64 {
    terms
        .binary_search_by_key(&col_slot, |&(c, _)| c)
        .ok()
        .and_then(|pos| terms.get(pos).map(|&(_, a)| a))
        .unwrap_or(0_i64)
}

#[cfg(test)]
mod tests;
