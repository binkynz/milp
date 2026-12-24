//! Residual linear-activity propagation and pairwise Farkas checks for branch probing.

use milp_core::{clock, domain, problem};
use milp_exact::integer;

use super::{math, working};

/// Read-only view of stamped branch overrides overlaid onto global working domains.
#[derive(Clone, Copy)]
pub(super) struct BranchBoxes<'a> {
    pub(super) ws: &'a working::Working,
    pub(super) col_stamp: &'a [u32],
    pub(super) cur_col_stamp: u32,
    pub(super) lo_override: &'a [i64],
    pub(super) hi_override: &'a [i64],
    pub(super) lo_open_override: &'a [bool],
    pub(super) hi_open_override: &'a [bool],
}

/// Borrowed linear row or indicator payload bounds to evaluate under branch overrides.
#[derive(Clone, Copy)]
pub(super) struct RowSpec<'a> {
    pub(super) terms: &'a [(u32, i64)],
    pub(super) lower: Option<i128>,
    pub(super) upper: Option<i128>,
}

impl RowSpec<'_> {
    /// Returns `true` when no term can be tightened because every finite side leaves at least
    /// `max_step` of slack.
    ///
    /// A term's implied bound improves its box only if the slack is below `|a| * (hi - lo)`, and
    /// integer rounding preserves that comparison because `hi - lo` is integral. `max_step` must
    /// bound that product over all terms; boxes only shrink within a branch, so an earlier value
    /// stays valid.
    pub(super) fn slack_covers(&self, span: math::Span, max_step: i128) -> bool {
        let covers = |slack: Option<i128>| slack.is_some_and(|s| s >= max_step);
        max_step < i128::MAX
            && self.upper.is_none_or(|u| covers(u.checked_sub(span.least)))
            && self.lower.is_none_or(|l| covers(span.most.checked_sub(l)))
    }
}

/// Largest activity change `|a| * (hi - lo)` one term can cause, or `i128::MAX` if unbounded.
pub(super) fn term_step(coeff: i64, bound: (i64, i64, bool, bool)) -> i128 {
    let (lo, hi, lo_open, hi_open) = bound;
    if lo_open || hi_open {
        return i128::MAX;
    }
    i128::from(coeff)
        .saturating_abs()
        .saturating_mul(i128::from(hi).saturating_sub(i128::from(lo)))
}

/// Largest [`term_step`] over `terms` under the global working boxes.
pub(super) fn base_max_step(ws: &working::Working, terms: &[(u32, i64)]) -> i128 {
    terms
        .iter()
        .filter(|&&(_, a)| a != 0)
        .map(|&(slot, a)| {
            let idx = slot as usize;
            match (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) {
                (Some(b), Some(o)) => {
                    term_step(a, (b.lower(), b.upper(), o.lower_open, o.upper_open))
                }
                _ => i128::MAX,
            }
        })
        .max()
        .unwrap_or(0)
}

impl<'a> BranchBoxes<'a> {
    /// Returns the active lower/upper bounds and openness flags for `slot`.
    pub(super) fn cur_box(&self, slot: u32) -> Option<(i64, i64, bool, bool)> {
        let idx = slot as usize;
        if self.col_stamp.get(idx).copied() == Some(self.cur_col_stamp) {
            Some((
                *self.lo_override.get(idx)?,
                *self.hi_override.get(idx)?,
                *self.lo_open_override.get(idx)?,
                *self.hi_open_override.get(idx)?,
            ))
        } else {
            let b = self.ws.cols.boxes.get(idx)?;
            let o = self.ws.cols.opens.get(idx)?;
            Some((b.lower(), b.upper(), o.lower_open, o.upper_open))
        }
    }

    /// Computes min/max residual activity span of `terms` under active branch overrides.
    pub(super) fn compute_branch_span(&self, terms: &[(u32, i64)]) -> Option<math::Span> {
        let mut least = 0_i128;
        let mut most = 0_i128;
        let mut open_least = 0_usize;
        let mut open_most = 0_usize;

        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            let (lo, hi, lo_open, hi_open) = self.cur_box(slot)?;
            let coeff = i128::from(a);
            if a > 0 {
                if lo_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(lo))?)?;
                }
                if hi_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(hi))?)?;
                }
            } else {
                if hi_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(hi))?)?;
                }
                if lo_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(lo))?)?;
                }
            }
        }

        Some(math::Span {
            least,
            most,
            open_least,
            open_most,
        })
    }
}

/// Collects integer bound tightenings implied by `row` under active branch domains and returns
/// the largest [`term_step`] seen, or `i128::MAX` when the scan was skipped.
pub(super) fn collect_row_implied(
    boxes: BranchBoxes<'_>,
    row: RowSpec<'_>,
    span: math::Span,
    implied_buf: &mut Vec<(u32, domain::Side, i64)>,
    clock: &mut clock::DetClock,
) -> i128 {
    implied_buf.clear();
    // Skip term scan when both open-end counts exclude bound propagation.
    let check_u = row.upper.is_some() && span.open_least <= 1;
    let check_l = row.lower.is_some() && span.open_most <= 1;
    if !check_u && !check_l {
        return i128::MAX;
    }
    clock.record(
        clock::CounterFamily::Propagation,
        u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );

    let mut max_step = 0_i128;
    for &(slot, a) in row.terms {
        if a == 0 {
            continue;
        }
        let Some(&kind) = boxes.ws.cols.kinds.get(slot as usize) else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let Some((lo, hi, lo_open, hi_open)) = boxes.cur_box(slot) else {
            continue;
        };
        if !lo_open && !hi_open && lo == hi {
            continue;
        }
        max_step = max_step.max(term_step(a, (lo, hi, lo_open, hi_open)));
        let coeff = i128::from(a);

        if let Some(u) = row.upper {
            if a > 0 && (span.open_least == 0 || (span.open_least == 1 && lo_open)) {
                let min_rest = if lo_open {
                    span.least
                } else {
                    let Some(d) = coeff
                        .checked_mul(i128::from(lo))
                        .and_then(|c| span.least.checked_sub(c))
                    else {
                        continue;
                    };
                    d
                };
                if let Some(rem) = u.checked_sub(min_rest)
                    && let Some(raw_ub) = if is_int {
                        math::RowMath::floor_div(rem, coeff)
                    } else {
                        math::RowMath::ceil_div(rem, coeff)
                    }
                    && let Ok(v64) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(v64))
                    && (hi_open || v64 < hi)
                {
                    implied_buf.push((slot, domain::Side::Upper, v64));
                }
            } else if a < 0 && (span.open_least == 0 || (span.open_least == 1 && hi_open)) {
                let min_rest = if hi_open {
                    span.least
                } else {
                    let Some(d) = coeff
                        .checked_mul(i128::from(hi))
                        .and_then(|c| span.least.checked_sub(c))
                    else {
                        continue;
                    };
                    d
                };
                if let Some(rem) = u.checked_sub(min_rest)
                    && let Some(raw_lb) = if is_int {
                        math::RowMath::ceil_div(rem, coeff)
                    } else {
                        math::RowMath::floor_div(rem, coeff)
                    }
                    && let Ok(v64) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(v64))
                    && (lo_open || v64 > lo)
                {
                    implied_buf.push((slot, domain::Side::Lower, v64));
                }
            }
        }

        if let Some(l) = row.lower {
            if a > 0 && (span.open_most == 0 || (span.open_most == 1 && hi_open)) {
                let max_rest = if hi_open {
                    span.most
                } else {
                    let Some(d) = coeff
                        .checked_mul(i128::from(hi))
                        .and_then(|c| span.most.checked_sub(c))
                    else {
                        continue;
                    };
                    d
                };
                if let Some(rem) = l.checked_sub(max_rest)
                    && let Some(raw_lb) = if is_int {
                        math::RowMath::ceil_div(rem, coeff)
                    } else {
                        math::RowMath::floor_div(rem, coeff)
                    }
                    && let Ok(v64) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(v64))
                    && (lo_open || v64 > lo)
                {
                    implied_buf.push((slot, domain::Side::Lower, v64));
                }
            } else if a < 0 && (span.open_most == 0 || (span.open_most == 1 && lo_open)) {
                let max_rest = if lo_open {
                    span.most
                } else {
                    let Some(d) = coeff
                        .checked_mul(i128::from(lo))
                        .and_then(|c| span.most.checked_sub(c))
                    else {
                        continue;
                    };
                    d
                };
                if let Some(rem) = l.checked_sub(max_rest)
                    && let Some(raw_ub) = if is_int {
                        math::RowMath::floor_div(rem, coeff)
                    } else {
                        math::RowMath::ceil_div(rem, coeff)
                    }
                    && let Ok(v64) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(v64))
                    && (hi_open || v64 < hi)
                {
                    implied_buf.push((slot, domain::Side::Upper, v64));
                }
            }
        }
    }

    max_step
}

/// Evaluates exact 1-row Farkas activity dominance (`den * ind_act` vs `rem + num * row_rhs`)
/// across candidate live linear rows sharing any payload column with an activated indicator,
/// detecting multi-variable infeasibility across arbitrary row lengths cleanly.
pub(super) fn check_activated_indicator_against_rows(
    boxes: BranchBoxes<'_>,
    ind: RowSpec<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    if ind.terms.is_empty() {
        return true;
    }
    let single_slice;
    let mut merged_rows = Vec::new();
    let cand_rows: &[usize] = if let Some(&(first_col, first_a)) = ind.terms.first()
        && ind.terms.len() == 1
    {
        if first_a == 0 {
            return true;
        }
        let Some(list) = boxes.ws.inc.row_inc.get(first_col as usize) else {
            return true;
        };
        single_slice = list.as_slice();
        single_slice
    } else {
        let mut scan_ops = 0_usize;
        for &(slot, coeff) in ind.terms {
            if coeff == 0 {
                continue;
            }
            if let Some(list) = boxes.ws.inc.row_inc.get(slot as usize) {
                merged_rows.extend_from_slice(list);
                scan_ops = scan_ops.saturating_add(list.len().max(1));
                if scan_ops >= 32 {
                    clock.record(
                        clock::CounterFamily::Scan,
                        u64::try_from(scan_ops.div_ceil(8)).unwrap_or(1),
                    );
                    scan_ops = 0;
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return true;
                    }
                }
            }
        }
        if scan_ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(scan_ops.div_ceil(8)).unwrap_or(1),
            );
        }
        if merged_rows.is_empty() {
            return true;
        }
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(merged_rows.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        merged_rows.sort_unstable();
        merged_rows.dedup();
        merged_rows.as_slice()
    };

    for &r_idx in cand_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return true;
        }
        let Some(row) = boxes.ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live || row.terms.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(
                row.terms
                    .len()
                    .saturating_add(ind.terms.len())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        if !farkas_row_pair_feasible(boxes, ind, row, cancel, clock) {
            return false;
        }
    }

    true
}

/// Outcome of applying an incremental bound delta to a cached [`math::Span`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeltaOutcome {
    /// Neither endpoint changed (or `coeff == 0`).
    Unchanged,
    /// The span was updated without overflow.
    Updated,
    /// Checked `i128` arithmetic overflowed; the caller must recompute `Span::over` from scratch.
    Overflow,
}

/// Applies incremental bound changes `(old_box -> new_box)` on `coeff` to `span` using checked
/// `i128` arithmetic, leaving `span` untouched on [`DeltaOutcome::Unchanged`] or
/// [`DeltaOutcome::Overflow`].
pub(super) fn apply_coeff_delta(
    span: &mut math::Span,
    coeff: i64,
    (old_lo, old_hi, old_lo_o, old_hi_o): (i64, i64, bool, bool),
    (new_lo, new_hi, new_lo_o, new_hi_o): (i64, i64, bool, bool),
) -> DeltaOutcome {
    if coeff == 0 {
        return DeltaOutcome::Unchanged;
    }
    let changed_lo = old_lo_o != new_lo_o || (!new_lo_o && old_lo != new_lo);
    let changed_hi = old_hi_o != new_hi_o || (!new_hi_o && old_hi != new_hi);
    if !changed_lo && !changed_hi {
        return DeltaOutcome::Unchanged;
    }
    let c = i128::from(coeff);
    let (mut next_least, mut next_open_least) = (span.least, span.open_least);
    let (mut next_most, mut next_open_most) = (span.most, span.open_most);

    let step_endpoint = |acc: &mut i128,
                         open_cnt: &mut usize,
                         old_v: i64,
                         old_open: bool,
                         new_v: i64,
                         new_open: bool|
     -> Option<()> {
        if old_open && !new_open {
            *open_cnt = open_cnt.checked_sub(1)?;
            let term = c.checked_mul(i128::from(new_v))?;
            *acc = acc.checked_add(term)?;
        } else if !old_open && new_open {
            *open_cnt = open_cnt.checked_add(1)?;
            let term = c.checked_mul(i128::from(old_v))?;
            *acc = acc.checked_sub(term)?;
        } else if !old_open {
            let diff = i128::from(new_v).checked_sub(i128::from(old_v))?;
            let term = c.checked_mul(diff)?;
            *acc = acc.checked_add(term)?;
        }
        Some(())
    };

    let updated = if coeff > 0 {
        let lo_ok = !changed_lo
            || step_endpoint(
                &mut next_least,
                &mut next_open_least,
                old_lo,
                old_lo_o,
                new_lo,
                new_lo_o,
            )
            .is_some();
        let hi_ok = !changed_hi
            || step_endpoint(
                &mut next_most,
                &mut next_open_most,
                old_hi,
                old_hi_o,
                new_hi,
                new_hi_o,
            )
            .is_some();
        lo_ok && hi_ok
    } else {
        let hi_ok = !changed_hi
            || step_endpoint(
                &mut next_least,
                &mut next_open_least,
                old_hi,
                old_hi_o,
                new_hi,
                new_hi_o,
            )
            .is_some();
        let lo_ok = !changed_lo
            || step_endpoint(
                &mut next_most,
                &mut next_open_most,
                old_lo,
                old_lo_o,
                new_lo,
                new_lo_o,
            )
            .is_some();
        hi_ok && lo_ok
    };
    if !updated {
        return DeltaOutcome::Overflow;
    }

    span.least = next_least;
    span.open_least = next_open_least;
    span.most = next_most;
    span.open_most = next_open_most;
    DeltaOutcome::Updated
}

fn farkas_row_pair_feasible(
    boxes: BranchBoxes<'_>,
    ind: RowSpec<'_>,
    row: &working::WorkingRow,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut ia = 0_usize;
    let mut ib = 0_usize;
    let mut seen_scales: Vec<(i128, i128, bool)> = Vec::new();

    while let (Some(&(ca, anchor_a)), Some(&(cb, anchor_b))) =
        (ind.terms.get(ia), row.terms.get(ib))
    {
        match ca.cmp(&cb) {
            std::cmp::Ordering::Less => {
                ia = ia.saturating_add(1);
                continue;
            }
            std::cmp::Ordering::Greater => {
                ib = ib.saturating_add(1);
                continue;
            }
            std::cmp::Ordering::Equal => {
                ia = ia.saturating_add(1);
                ib = ib.saturating_add(1);
            }
        }
        if anchor_a == 0 || anchor_b == 0 {
            continue;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return true;
        }
        let g = i128::from(integer::gcd_u64(
            anchor_a.unsigned_abs(),
            anchor_b.unsigned_abs(),
        ));
        let scale_a = i128::from(anchor_b).abs() / g;
        let scale_b_abs = i128::from(anchor_a).abs() / g;
        let same_sign = (anchor_a > 0) == (anchor_b > 0);
        let scale_b = if same_sign { -scale_b_abs } else { scale_b_abs };
        if seen_scales.contains(&(scale_a, scale_b, same_sign)) {
            continue;
        }
        seen_scales.push((scale_a, scale_b, same_sign));
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(
                row.terms
                    .len()
                    .saturating_add(ind.terms.len())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );

        let Some(rem_span) = combined_span(boxes, ind.terms, &row.terms, scale_a, scale_b) else {
            continue;
        };

        if let Some(l_ind) = ind.lower {
            let rhs_opt = if same_sign {
                row.upper
            } else {
                row.lower.and_then(i128::checked_neg)
            };
            if let Some(rhs_r) = rhs_opt
                && rem_span.open_most == 0
                && let Some(prod) = scale_b_abs.checked_mul(rhs_r)
                && let (Some(lhs), Some(rhs_sum)) =
                    (scale_a.checked_mul(l_ind), rem_span.most.checked_add(prod))
                && lhs > rhs_sum
            {
                return false;
            }
        }
        if let Some(u_ind) = ind.upper {
            let rhs_opt = if same_sign {
                row.lower
            } else {
                row.upper.and_then(i128::checked_neg)
            };
            if let Some(rhs_r) = rhs_opt
                && rem_span.open_least == 0
                && let Some(prod) = scale_b_abs.checked_mul(rhs_r)
                && let (Some(lhs), Some(rhs_sum)) =
                    (scale_a.checked_mul(u_ind), rem_span.least.checked_add(prod))
                && lhs < rhs_sum
            {
                return false;
            }
        }
    }

    true
}

fn combined_span(
    boxes: BranchBoxes<'_>,
    a_terms: &[(u32, i64)],
    b_terms: &[(u32, i64)],
    scale_a: i128,
    scale_b: i128,
) -> Option<math::Span> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_usize;
    let mut open_most = 0_usize;

    let mut ia = 0_usize;
    let mut ib = 0_usize;
    while ia < a_terms.len() || ib < b_terms.len() {
        let (col, coeff_wide) = match (a_terms.get(ia), b_terms.get(ib)) {
            (Some(&(ca, va)), Some(&(cb, vb))) => match ca.cmp(&cb) {
                std::cmp::Ordering::Less => {
                    ia = ia.saturating_add(1);
                    (ca, scale_a.checked_mul(i128::from(va))?)
                }
                std::cmp::Ordering::Greater => {
                    ib = ib.saturating_add(1);
                    (cb, scale_b.checked_mul(i128::from(vb))?)
                }
                std::cmp::Ordering::Equal => {
                    ia = ia.saturating_add(1);
                    ib = ib.saturating_add(1);
                    let p1 = scale_a.checked_mul(i128::from(va))?;
                    let p2 = scale_b.checked_mul(i128::from(vb))?;
                    (ca, p1.checked_add(p2)?)
                }
            },
            (Some(&(ca, va)), None) => {
                ia = ia.saturating_add(1);
                (ca, scale_a.checked_mul(i128::from(va))?)
            }
            (None, Some(&(cb, vb))) => {
                ib = ib.saturating_add(1);
                (cb, scale_b.checked_mul(i128::from(vb))?)
            }
            (None, None) => break,
        };

        if coeff_wide == 0 {
            continue;
        }
        let (lo, hi, lo_open, hi_open) = boxes.cur_box(col)?;
        if coeff_wide > 0 {
            if lo_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff_wide.checked_mul(i128::from(lo))?)?;
            }
            if hi_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff_wide.checked_mul(i128::from(hi))?)?;
            }
        } else {
            if hi_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff_wide.checked_mul(i128::from(hi))?)?;
            }
            if lo_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff_wide.checked_mul(i128::from(lo))?)?;
            }
        }
    }

    Some(math::Span {
        least,
        most,
        open_least,
        open_most,
    })
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::{clock, problem};

    use crate::{math, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(256))]

        /// A row the slack test skips has nothing to tighten, also when its step bound predates
        /// the branch's box overrides.
        #[test]
        fn slack_covered_rows_have_no_implied_bounds(
            cols in prop::collection::vec(
                (-6_i64..=6, 0_i64..=8, 0_i64..=8, 0_i64..=8, any::<bool>(), 0_u8..10, -5_i64..=5),
                1..6,
            ),
            lower in prop::option::of(-120_i128..=120),
            upper in prop::option::of(-120_i128..=120),
        ) {
            let mut b = problem::builder::Builder::new();
            let mut terms = Vec::new();
            let (mut los, mut his) = (Vec::new(), Vec::new());
            let mut open_hi = Vec::new();
            for (i, &(lo, width, cut_lo, cut_hi, integral, open, coeff)) in cols.iter().enumerate() {
                let kind = if integral {
                    problem::column::Integrality::Integer
                } else {
                    problem::column::Integrality::Continuous
                };
                let hi_side = if open == 0 {
                    problem::column::Side::Free
                } else {
                    problem::column::Side::Finite(lo + width)
                };
                b.sided(
                    problem::column::Column::sided(problem::column::Side::Finite(lo), hi_side, kind)
                        .expect("column"),
                )
                .expect("add column");
                terms.push((u32::try_from(i).expect("slot"), coeff));
                let new_lo = lo + cut_lo.min(width);
                los.push(new_lo);
                his.push((lo + width - cut_hi).max(new_lo));
                open_hi.push(open == 0);
            }
            let prob = b.build().expect("problem");
            let mut clk = test_clock();
            let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            let base_step = super::base_max_step(&ws, &terms);
            let row = super::RowSpec { terms: &terms, lower, upper };
            let no_open = vec![false; terms.len()];
            for stamp in [0_u32, 1] {
                // Stamp 1 leaves the global boxes active; stamp 0 activates the shrunk overrides.
                let boxes = super::BranchBoxes {
                    ws: &ws,
                    col_stamp: &vec![0; terms.len()],
                    cur_col_stamp: stamp,
                    lo_override: &los,
                    hi_override: &his,
                    lo_open_override: &no_open,
                    hi_open_override: &open_hi,
                };
                let span = boxes.compute_branch_span(&terms).expect("span");
                let mut implied = Vec::new();
                let step = super::collect_row_implied(boxes, row, span, &mut implied, &mut clk);
                prop_assert!(!row.slack_covers(span, base_step) || implied.is_empty());
                prop_assert!(!row.slack_covers(span, step) || implied.is_empty());
                prop_assert!(step == i128::MAX || step <= base_step);
                if base_step < i128::MAX && !implied.is_empty() {
                    prop_assert!(!row.slack_covers(span, step));
                }
            }
        }
    }

    #[test]
    fn farkas_row_pair_cancels_unequal_anchor_coefficients() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 100).unwrap();
        let _y = b.add_integer(0, 2).unwrap();
        b.objective(vec![(x, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let boxes = super::BranchBoxes {
            ws: &ws,
            col_stamp: &[0, 0],
            cur_col_stamp: 1,
            lo_override: &[0, 0],
            hi_override: &[100, 2],
            lo_open_override: &[false, false],
            hi_open_override: &[false, false],
        };

        // 2x + 3y >= 10 with 3x + 2y <= 8 eliminates x to 5y >= 14, contradicting y <= 2.
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(1));
        let ind_same = super::RowSpec {
            terms: &[(0, 2), (1, 3)],
            lower: Some(10),
            upper: None,
        };
        let row_same = working::WorkingRow {
            origin,
            orig_id: None,
            terms: vec![(0, 3), (1, 2)],
            lower: None,
            upper: Some(8),
            live: true,
            guard: working::Guard::Open,
            shadow_of_indicator: None,
        };
        assert!(!super::farkas_row_pair_feasible(
            boxes, ind_same, &row_same, None, &mut clk
        ));

        // 2x - 3y >= 10 with -3x + 2y >= -8 eliminates x to -5y >= 14, contradicting y >= 0.
        let ind_opp_lo = super::RowSpec {
            terms: &[(0, 2), (1, -3)],
            lower: Some(10),
            upper: None,
        };
        let row_opp_lo = working::WorkingRow {
            origin,
            orig_id: None,
            terms: vec![(0, -3), (1, 2)],
            lower: Some(-8),
            upper: None,
            live: true,
            guard: working::Guard::Open,
            shadow_of_indicator: None,
        };
        assert!(!super::farkas_row_pair_feasible(
            boxes,
            ind_opp_lo,
            &row_opp_lo,
            None,
            &mut clk
        ));

        // 2x - 3y <= -10 with -3x + 2y <= 8 eliminates x to -5y <= -14, contradicting y <= 2.
        let ind_opp_hi = super::RowSpec {
            terms: &[(0, 2), (1, -3)],
            lower: None,
            upper: Some(-10),
        };
        let row_opp_hi = working::WorkingRow {
            origin,
            orig_id: None,
            terms: vec![(0, -3), (1, 2)],
            lower: None,
            upper: Some(8),
            live: true,
            guard: working::Guard::Open,
            shadow_of_indicator: None,
        };
        assert!(!super::farkas_row_pair_feasible(
            boxes,
            ind_opp_hi,
            &row_opp_hi,
            None,
            &mut clk
        ));

        // Relaxing 3x + 2y <= 10 gives 5y >= 10, compatible with y = 2.
        let mut row_compat = row_same;
        row_compat.upper = Some(10);
        assert!(super::farkas_row_pair_feasible(
            boxes,
            ind_same,
            &row_compat,
            None,
            &mut clk
        ));
    }

    #[test]
    fn apply_coeff_delta_handles_zero_coeff_and_overflow_without_mutating_span() {
        let mut span = math::Span {
            least: 10,
            most: 20,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::apply_coeff_delta(&mut span, 0, (0, 1, false, false), (1, 1, false, false)),
            super::DeltaOutcome::Unchanged
        );
        assert_eq!(span.least, 10);
        assert_eq!(span.most, 20);

        let mut extreme = math::Span {
            least: i128::MAX - 5,
            most: i128::MAX,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::apply_coeff_delta(
                &mut extreme,
                100,
                (0, 10, false, false),
                (5, 10, false, false)
            ),
            super::DeltaOutcome::Overflow
        );
        assert_eq!(extreme.least, i128::MAX - 5);
        assert_eq!(extreme.most, i128::MAX);
    }

    #[test]
    fn apply_coeff_delta_handles_closed_to_open_transition_for_both_signs() {
        // Positive coeff: term 3*x with [2, 5] contributes [6, 15] to base [10, 20] -> [16, 35].
        let mut pos_span = math::Span {
            least: 16,
            most: 35,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::apply_coeff_delta(&mut pos_span, 3, (2, 5, false, false), (0, 5, true, false)),
            super::DeltaOutcome::Updated
        );
        assert_eq!(pos_span.least, 10);
        assert_eq!(pos_span.open_least, 1);
        assert_eq!(pos_span.most, 35);
        assert_eq!(pos_span.open_most, 0);

        assert_eq!(
            super::apply_coeff_delta(&mut pos_span, 3, (0, 5, true, false), (0, 99, true, true)),
            super::DeltaOutcome::Updated
        );
        assert_eq!(pos_span.least, 10);
        assert_eq!(pos_span.open_least, 1);
        assert_eq!(pos_span.most, 20);
        assert_eq!(pos_span.open_most, 1);

        // Negative coeff: term -3*x with [2, 5] contributes [-15, -6] to base [10, 20] -> [-5, 14].
        let mut neg_span = math::Span {
            least: -5,
            most: 14,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::apply_coeff_delta(&mut neg_span, -3, (2, 5, false, false), (2, 0, false, true)),
            super::DeltaOutcome::Updated
        );
        assert_eq!(neg_span.least, 10);
        assert_eq!(neg_span.open_least, 1);
        assert_eq!(neg_span.most, 14);
        assert_eq!(neg_span.open_most, 0);

        assert_eq!(
            super::apply_coeff_delta(&mut neg_span, -3, (2, 0, false, true), (99, 0, true, true)),
            super::DeltaOutcome::Updated
        );
        assert_eq!(neg_span.least, 10);
        assert_eq!(neg_span.open_least, 1);
        assert_eq!(neg_span.most, 20);
        assert_eq!(neg_span.open_most, 1);

        // Overflow on closed-to-open transition leaves span untouched.
        let mut ovf_span = math::Span {
            least: i128::MAX - 1,
            most: i128::MAX,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::apply_coeff_delta(
                &mut ovf_span,
                10,
                (-10, 5, false, false),
                (0, 5, true, false)
            ),
            super::DeltaOutcome::Overflow
        );
        assert_eq!(ovf_span.least, i128::MAX - 1);
        assert_eq!(ovf_span.open_least, 0);
        assert_eq!(ovf_span.most, i128::MAX);
        assert_eq!(ovf_span.open_most, 0);
    }
}
