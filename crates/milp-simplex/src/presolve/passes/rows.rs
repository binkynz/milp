//! Row pruning, exact integer singleton rows, and activity bound propagation.

use milp_core::clock;

use crate::model::column;
use crate::presolve::{aggregate, working};
use crate::session;

/// A row as the row pass finds it, its dead entries dropped.
struct RowVisit {
    lower: Option<i64>,
    upper: Option<i64>,
    len: usize,
    singleton: Option<(u32, i64)>,
    activity: Option<working::Activity>,
}

/// A side of a row, which holds its activity from below or above.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowSide {
    Lower,
    Upper,
}

/// One end of a row's activity: what its bounded columns sum to, `None` past `i128`, and how many
/// more have no bound there.
#[derive(Clone, Copy)]
struct Reach {
    sum: Option<i128>,
    free: u32,
}

impl Reach {
    const ZERO: Reach = Reach {
        sum: Some(0),
        free: 0,
    };

    #[inline]
    fn add(&mut self, coeff: i64, role: column::SideRole, bound: i64) {
        if role.is_steering() {
            self.free = self.free.saturating_add(1);
        } else if let Some(sum) = self.sum {
            self.sum = i128::from(coeff)
                .checked_mul(i128::from(bound))
                .and_then(|term| sum.checked_add(term));
        }
    }

    /// Its sum where it says something about some column: with two free ones no column is held.
    fn usable(self) -> Option<i128> {
        self.sum.filter(|_| self.free <= 1)
    }
}

/// What one row side makes of one column.
enum Tightening {
    None,
    Moved(working::ColState),
    Infeasible,
}

impl working::Working {
    pub(in crate::presolve) fn process_rows(
        &mut self,
    ) -> Result<(working::WorkingStatus, u64), session::InvariantError> {
        let mut scanned = 0_u64;
        let mut forcing_scratch: Vec<(u32, i64)> = Vec::new();
        for r_idx in 0..self.rows.len() {
            scanned = scanned.saturating_add(1);
            let Some(visit) = self.visit_row(r_idx, &mut scanned) else {
                continue;
            };
            let status = self.process_row(r_idx, &visit, &mut forcing_scratch)?;
            if status != working::WorkingStatus::Ready {
                return Ok((status, scanned));
            }
        }
        Ok((working::WorkingStatus::Ready, scanned))
    }

    /// Reads row `r_idx` and marks it seen, `None` where it is dead or was already.
    fn visit_row(&mut self, r_idx: usize, scanned: &mut u64) -> Option<RowVisit> {
        let working::Working { rows, cols, .. } = self;
        let row = rows.get_mut(r_idx)?;
        if !row.status.is_alive() || row.seen.pruned {
            return None;
        }
        *scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
        row.entries.retain(|&(c, _)| {
            cols.get(c as usize)
                .is_some_and(|col| col.status.is_alive())
        });
        let len = row.entries.len();
        let singleton = if len == 1 {
            row.entries.first().copied()
        } else {
            None
        };
        let activity = if len > 1 && (row.lower.is_some() || row.upper.is_some()) {
            working::Activity::of(&row.entries, |col| cols.get(col as usize))
        } else {
            None
        };
        row.seen = working::RowSeen {
            pruned: true,
            propagated: activity.is_some_and(|act| !act.may_tighten(row.lower, row.upper)),
        };
        Some(RowVisit {
            lower: row.lower,
            upper: row.upper,
            len,
            singleton,
            activity,
        })
    }

    fn process_row(
        &mut self,
        r_idx: usize,
        visit: &RowVisit,
        forcing_scratch: &mut Vec<(u32, i64)>,
    ) -> Result<working::WorkingStatus, session::InvariantError> {
        let &RowVisit { lower, upper, .. } = visit;
        if visit.len == 0 {
            if lower.is_some_and(|lo| lo > 0) || upper.is_some_and(|hi| hi < 0) {
                return Ok(working::WorkingStatus::Infeasible);
            }
            if let Some(row) = self.rows.get_mut(r_idx) {
                row.status = working::EntityStatus::Eliminated;
            }
            self.stats.rows.empty_rows = self.stats.rows.empty_rows.saturating_add(1);
            return Ok(working::WorkingStatus::Ready);
        }
        if let (Some(lo), Some(hi)) = (lower, upper)
            && lo > hi
        {
            return Ok(working::WorkingStatus::Infeasible);
        }
        if lower.is_none() && upper.is_none() {
            self.drop_redundant_row(r_idx);
            return Ok(working::WorkingStatus::Ready);
        }
        if visit.len == 1 {
            return match visit.singleton {
                Some((col_idx, coeff)) if coeff != 0 => {
                    self.try_singleton_row(r_idx, (col_idx, coeff), (lower, upper))
                }
                _ => Ok(working::WorkingStatus::Ready),
            };
        }
        let Some(act) = visit.activity else {
            return Ok(working::WorkingStatus::Ready);
        };
        if act.misses(lower, upper) {
            return Ok(working::WorkingStatus::Infeasible);
        }
        let lo_redundant =
            lower.is_none_or(|lo| act.lower_freedom.is_bounded() && act.min >= i128::from(lo));
        let hi_redundant =
            upper.is_none_or(|hi| act.upper_freedom.is_bounded() && act.max <= i128::from(hi));
        if lo_redundant && hi_redundant {
            self.drop_redundant_row(r_idx);
            return Ok(working::WorkingStatus::Ready);
        }
        let forced_max =
            act.upper_freedom.is_bounded() && lower.is_some_and(|lo| act.max == i128::from(lo));
        let forced_min =
            act.lower_freedom.is_bounded() && upper.is_some_and(|hi| act.min == i128::from(hi));
        if forced_max || forced_min {
            self.apply_forcing_row(r_idx, (forced_min, forced_max), forcing_scratch)?;
        }
        Ok(working::WorkingStatus::Ready)
    }

    fn drop_redundant_row(&mut self, r_idx: usize) {
        self.eliminate_row(r_idx);
        self.stats.rows.redundant_rows = self.stats.rows.redundant_rows.saturating_add(1);
    }

    /// Fixes every column of a row that only one end of its activity satisfies.
    fn apply_forcing_row(
        &mut self,
        r_idx: usize,
        (forced_min, forced_max): (bool, bool),
        scratch: &mut Vec<(u32, i64)>,
    ) -> Result<(), session::InvariantError> {
        scratch.clear();
        if let Some(row) = self.rows.get(r_idx) {
            scratch.extend_from_slice(&row.entries);
        }
        let mut all_fixed = true;
        for &(c_u32, a) in &*scratch {
            let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                all_fixed = false;
                continue;
            };
            let pick_upper = (forced_max && a > 0) || (forced_min && a < 0);
            let target = if pick_upper { col.upper } else { col.lower };
            if self.try_fix_var(c_u32, target, None)? == super::FixOutcome::Skipped {
                all_fixed = false;
            }
        }
        if all_fixed {
            self.eliminate_row(r_idx);
            self.stats.rows.forcing_rows = self.stats.rows.forcing_rows.saturating_add(1);
        } else if let Some(row) = self.rows.get_mut(r_idx) {
            row.seen = working::RowSeen::default();
        }
        Ok(())
    }

    /// Makes a row of one column its bounds, where they are integers in range.
    fn try_singleton_row(
        &mut self,
        r_idx: usize,
        (col_idx, coeff): (u32, i64),
        (row_lo, row_hi): (Option<i64>, Option<i64>),
    ) -> Result<working::WorkingStatus, session::InvariantError> {
        let a = i128::from(coeff);
        let div_exact = |side: Option<i64>| {
            let quotient = |side: i128| match side % a {
                0 => working::endpoint(side / a),
                _ => Err(working::Rejected),
            };
            side.map(|side| quotient(i128::from(side))).transpose()
        };
        let (raw_lo, raw_hi) = if a > 0 {
            (row_lo, row_hi)
        } else {
            (row_hi, row_lo)
        };
        let (Ok(cand_lo), Ok(cand_hi)) = (div_exact(raw_lo), div_exact(raw_hi)) else {
            return Ok(working::WorkingStatus::Ready);
        };
        let Some(mut updated) = self.cols.get(col_idx as usize).copied() else {
            return Ok(working::WorkingStatus::Ready);
        };
        if let Some(lo) = cand_lo {
            updated.raise_lower(lo);
        }
        if let Some(hi) = cand_hi {
            updated.cut_upper(hi);
        }
        if updated.is_crossed() {
            return Ok(working::WorkingStatus::Infeasible);
        }
        if aggregate::keep_steered_strict(&mut updated) == working::StrictBounds::Infeasible {
            return Ok(working::WorkingStatus::Ready);
        }
        self.update_col(col_idx, updated);
        self.eliminate_row(r_idx);
        self.stats.rows.singleton_rows = self.stats.rows.singleton_rows.saturating_add(1);
        if updated.is_fixed() {
            let _ = self.try_fix_var(col_idx, updated.lower, None)?;
        }
        Ok(working::WorkingStatus::Ready)
    }

    pub(in crate::presolve) fn propagate_activity_bounds(
        &mut self,
        max_passes: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<working::WorkingStatus, session::InvariantError> {
        let mut entries_scratch: Vec<(u32, i64)> = Vec::new();
        for _pass in 0..max_passes {
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(working::WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }
            let mut changed = false;
            let mut pass_scan = 0_u64;
            for r_idx in 0..self.rows.len() {
                let status =
                    self.propagate_row(r_idx, &mut entries_scratch, &mut pass_scan, &mut changed)?;
                if status != working::WorkingStatus::Ready {
                    clock.record(clock::CounterFamily::Scan, pass_scan);
                    return Ok(status);
                }
            }
            if pass_scan > 0 {
                clock.record(clock::CounterFamily::Scan, pass_scan);
            }
            if !changed || clock.is_frame_expired() {
                break;
            }
        }
        Ok(working::WorkingStatus::Ready)
    }

    /// Tightens the columns of row `r_idx` against both its sides, by its activity as it was
    /// before either.
    fn propagate_row(
        &mut self,
        r_idx: usize,
        entries: &mut Vec<(u32, i64)>,
        scan: &mut u64,
        changed: &mut bool,
    ) -> Result<working::WorkingStatus, session::InvariantError> {
        *scan = scan.saturating_add(1);
        let Some(row) = self.rows.get_mut(r_idx) else {
            return Ok(working::WorkingStatus::Ready);
        };
        if !row.status.is_alive()
            || row.seen.propagated
            || row.entries.is_empty()
            || (row.lower.is_none() && row.upper.is_none())
        {
            return Ok(working::WorkingStatus::Ready);
        }
        *scan = scan.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
        // A column this visit moves clears the mark again.
        row.seen.propagated = true;

        let (lowest, highest) = activity_ends(&row.entries, &self.cols);
        let at_least = row.lower.filter(|_| highest.usable().is_some());
        let at_most = row.upper.filter(|_| lowest.usable().is_some());
        if at_least.is_none() && at_most.is_none() {
            return Ok(working::WorkingStatus::Ready);
        }
        entries.clear();
        entries.extend_from_slice(&row.entries);

        for (row_side, rhs, reach) in [
            (RowSide::Lower, at_least, highest),
            (RowSide::Upper, at_most, lowest),
        ] {
            let Some(rhs) = rhs else {
                continue;
            };
            for &(c_u32, a) in &*entries {
                let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                    continue;
                };
                if a == 0 || !col.status.is_alive() {
                    continue;
                }
                let mut updated = match tighten(col, a, row_side, i128::from(rhs), reach) {
                    Tightening::None => continue,
                    Tightening::Infeasible => return Ok(working::WorkingStatus::Infeasible),
                    Tightening::Moved(updated) => updated,
                };
                if updated.is_crossed() {
                    return Ok(working::WorkingStatus::Infeasible);
                }
                if aggregate::keep_steered_strict(&mut updated) == working::StrictBounds::Infeasible
                {
                    continue;
                }
                self.update_col(c_u32, updated);
                self.stats.rows.activity_tightenings =
                    self.stats.rows.activity_tightenings.saturating_add(1);
                *changed = true;
                if updated.is_fixed() {
                    let _ = self.try_fix_var(c_u32, updated.lower, None)?;
                }
            }
        }
        Ok(working::WorkingStatus::Ready)
    }
}

/// The lowest and highest end of the activity of `entries`.
fn activity_ends(entries: &[(u32, i64)], cols: &[working::ColState]) -> (Reach, Reach) {
    let (mut lowest, mut highest) = (Reach::ZERO, Reach::ZERO);
    for &(c_u32, a) in entries {
        let Some(col) = cols.get(c_u32 as usize) else {
            lowest.sum = None;
            highest.sum = None;
            break;
        };
        if !col.status.is_alive() || a == 0 {
            continue;
        }
        let lower = (col.steering.lower, col.lower);
        let upper = (col.steering.upper, col.upper);
        let (low, high) = if a > 0 {
            (lower, upper)
        } else {
            (upper, lower)
        };
        lowest.add(a, low.0, low.1);
        highest.add(a, high.0, high.1);
    }
    (lowest, highest)
}

/// Tightens `col`, which has `a` in a row held to `rhs` from `row_side`, given the end of the
/// row's activity away from that side.
fn tighten(
    col: working::ColState,
    a: i64,
    row_side: RowSide,
    rhs: i128,
    reach: Reach,
) -> Tightening {
    let Some(sum) = reach.sum else {
        return Tightening::None;
    };
    // The bound the row's end is reached at; the other one is what the row side tightens.
    let at_upper = (a > 0) == (row_side == RowSide::Lower);
    let (role, bound, other_role) = if at_upper {
        (col.steering.upper, col.upper, col.steering.lower)
    } else {
        (col.steering.lower, col.lower, col.steering.upper)
    };
    if reach.free == 1 && !role.is_steering() {
        return Tightening::None;
    }
    let term = i128::from(a).checked_mul(i128::from(bound));
    let rest = if role.is_steering() {
        Some(sum)
    } else {
        term.and_then(|term| sum.checked_sub(term))
    };
    let Some(rem) = rest.and_then(|rest| rhs.checked_sub(rest)) else {
        return Tightening::None;
    };
    let out_of_reach = |term: i128| match row_side {
        RowSide::Lower => rem > term,
        RowSide::Upper => rem < term,
    };
    if !role.is_steering() && term.is_some_and(out_of_reach) {
        return Tightening::Infeasible;
    }
    if other_role.is_steering() {
        return Tightening::None;
    }
    let numerator = if a > 0 { Some(rem) } else { rem.checked_neg() };
    let Some(numerator) = numerator else {
        return Tightening::None;
    };
    let denominator = i128::from(a.unsigned_abs());
    let mut updated = col;
    if at_upper {
        if floor_exceeds(numerator, denominator, col.lower)
            && let Some(Ok(cand)) = div_floor(numerator, denominator).map(working::endpoint)
            && cand > col.lower
        {
            updated.lower = cand;
            return Tightening::Moved(updated);
        }
    } else if ceil_undercuts(numerator, denominator, col.upper)
        && let Some(Ok(cand)) = div_ceil(numerator, denominator).map(working::endpoint)
        && cand < col.upper
    {
        updated.upper = cand;
        return Tightening::Moved(updated);
    }
    Tightening::None
}

fn div_floor(num: i128, den: i128) -> Option<i128> {
    let q = num.checked_div(den)?;
    let r = num.checked_rem(den)?;
    if r < 0 { q.checked_sub(1) } else { Some(q) }
}

fn div_ceil(num: i128, den: i128) -> Option<i128> {
    let q = num.checked_div(den)?;
    let r = num.checked_rem(den)?;
    if r > 0 { q.checked_add(1) } else { Some(q) }
}

// Whether `num / den` rounded down is above `side`, without dividing; `den` is a positive
// coefficient, so the product fits.
fn floor_exceeds(num: i128, den: i128, side: i64) -> bool {
    num >= den * (i128::from(side) + 1)
}

// Whether `num / den` rounded up is below `side`, likewise.
fn ceil_undercuts(num: i128, den: i128, side: i64) -> bool {
    num <= den * (i128::from(side) - 1)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super as rows;

    proptest! {
        #[test]
        fn a_side_is_passed_exactly_when_the_rounded_quotient_passes_it(
            quotient in -40_i64..40, rest in -40_i64..40, den in 1_i64..12, side in -40_i64..40,
        ) {
            let num = quotient * den + rest;
            let floor = num.div_euclid(den);
            let ceil = -(-num).div_euclid(den);
            let (num, den) = (i128::from(num), i128::from(den));
            prop_assert_eq!(rows::floor_exceeds(num, den, side), floor > side);
            prop_assert_eq!(rows::ceil_undercuts(num, den, side), ceil < side);
        }

        #[test]
        fn extreme_sides_do_not_overflow(num: i128, side: i64) {
            let den = i128::from(i64::MAX) + 1;
            let floor = num.div_euclid(den);
            prop_assert_eq!(rows::floor_exceeds(num, den, side), floor > i128::from(side));
        }
    }
}
