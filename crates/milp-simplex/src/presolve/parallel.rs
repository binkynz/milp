//! Parallel column and parallel row presolve reductions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::num::NonZeroU64;

use milp_core::clock;
use milp_exact::integer;

use crate::model::{column, row, term};
use crate::presolve::{self, signature, working};
use crate::session;

impl working::Working {
    pub(super) fn reduce_parallel_cols(&mut self) -> Result<u64, session::InvariantError> {
        let (signatures, mut scanned) = self.column_signatures();
        let lines = signatures.lines();
        if lines.len() < 2 {
            return Ok(scanned.saturating_add(u64::try_from(self.cols.len()).unwrap_or(u64::MAX)));
        }
        scanned = scanned.saturating_add(u64::try_from(lines.len()).unwrap_or(u64::MAX));
        let mut candidates: Vec<signature::Line> = lines
            .iter()
            .zip(signatures.repeated())
            .filter_map(|(&line, repeated)| repeated.then_some(line))
            .collect();
        let cols = &self.cols;
        candidates.sort_unstable_by(|left, right| {
            let by_terms = signatures.terms(left).cmp(signatures.terms(right));
            by_terms.then(left.sign.cmp(&right.sign)).then_with(|| {
                let a = cols.get(left.owner as usize);
                let b = cols.get(right.owner as usize);
                let rank = |c: Option<&working::ColState>| -> u8 {
                    match c {
                        Some(s)
                            if s.steering.lower.is_steering() && s.steering.upper.is_steering() =>
                        {
                            0
                        }
                        Some(s)
                            if s.steering.upper.is_steering() || s.steering.lower.is_steering() =>
                        {
                            1
                        }
                        _ => 2,
                    }
                };
                rank(a)
                    .cmp(&rank(b))
                    .then_with(|| left.gcd.cmp(&right.gcd))
                    .then_with(|| {
                        let ca = a.map_or(0, |s| s.cost);
                        let cb = b.map_or(0, |s| s.cost);
                        ca.cmp(&cb)
                    })
                    .then_with(|| left.owner.cmp(&right.owner))
            })
        });

        let mut start = 0_usize;
        while start < candidates.len() {
            let mut end = start + 1;
            let Some(head) = candidates.get(start) else {
                break;
            };
            let partner_gcd = head.gcd;
            let partner = head.owner;
            while let Some(next) = candidates.get(end) {
                if next.sign != head.sign || signatures.terms(next) != signatures.terms(head) {
                    break;
                }
                end += 1;
            }
            if end - start > 1 {
                for idx in (start + 1)..end {
                    let Some(cand) = candidates.get(idx) else {
                        continue;
                    };
                    if cand.gcd % partner_gcd != 0 {
                        continue;
                    }
                    let Some(scale) = NonZeroU64::new(cand.gcd / partner_gcd) else {
                        continue;
                    };
                    let kind = if scale.get() == 1 {
                        presolve::ParallelKind::Exact
                    } else {
                        presolve::ParallelKind::Scaled(scale)
                    };
                    self.try_parallel_pair(partner, cand.owner, kind)?;
                }
            }
            start = end;
        }
        Ok(scanned)
    }

    // Every live column's entries in live rows, normalised, and the entries read.
    fn column_signatures(&self) -> (signature::Signatures, u64) {
        let mut scanned = 0_u64;
        let mut start = vec![0_usize; self.cols.len().saturating_add(1)];
        let live = |&&(col, coeff): &&(u32, i64)| {
            coeff != 0
                && self
                    .cols
                    .get(col as usize)
                    .is_some_and(|col| col.status.is_alive())
        };
        let rows = || {
            (0_u32..)
                .zip(&self.rows)
                .filter(|(_, row)| row.status.is_alive())
        };
        for (_, row) in rows() {
            scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
            for &(col, _) in row.entries.iter().filter(live) {
                if let Some(count) = start.get_mut(col as usize) {
                    *count += 1;
                }
            }
        }
        let mut total = 0_usize;
        for slot in &mut start {
            total += std::mem::replace(slot, total);
        }

        // Filling a column moves its start to its end, where the next column's start was.
        let mut entries = vec![(0_u32, 0_i64); total];
        for (row_idx, row) in rows() {
            for &(col, coeff) in row.entries.iter().filter(live) {
                if let Some(next) = start.get_mut(col as usize)
                    && let Some(entry) = entries.get_mut(*next)
                {
                    *entry = (row_idx, coeff);
                    *next += 1;
                }
            }
        }
        let mut signatures = signature::Signatures::with_capacity(self.cols.len(), total);
        let mut begin = 0_usize;
        for (col, &end) in (0_u32..).zip(start.iter().take(self.cols.len())) {
            let column = entries.get(begin..end).unwrap_or_default();
            signatures.push(col, column.iter().copied());
            begin = end;
        }
        (signatures, scanned)
    }

    fn try_parallel_pair(
        &mut self,
        partner: u32,
        col: u32,
        kind: presolve::ParallelKind,
    ) -> Result<(), session::InvariantError> {
        let Some(p_state) = self.cols.get(partner as usize).copied() else {
            return Ok(());
        };
        let Some(c_state) = self.cols.get(col as usize).copied() else {
            return Ok(());
        };
        if !p_state.status.is_alive() || !c_state.status.is_alive() {
            return Ok(());
        }
        let scale = match kind {
            presolve::ParallelKind::Exact => 1_i128,
            presolve::ParallelKind::Scaled(s) => i128::from(s.get()),
        };
        let Some(scaled_p_cost) = p_state.cost.checked_mul(scale) else {
            return Ok(());
        };
        if p_state.steering.upper.is_steering()
            && !c_state.steering.lower.is_steering()
            && scaled_p_cost <= c_state.cost
        {
            let _ = self.try_fix_var(col, c_state.lower, Some(partner))?;
            return Ok(());
        }
        if p_state.steering.lower.is_steering()
            && !c_state.steering.upper.is_steering()
            && scaled_p_cost >= c_state.cost
        {
            let _ = self.try_fix_var(col, c_state.upper, Some(partner))?;
            return Ok(());
        }
        if !p_state.steering.any()
            && !c_state.steering.any()
            && scaled_p_cost == c_state.cost
            && let Some(scaled_c_lo) = i128::from(c_state.lower).checked_mul(scale)
            && let Some(scaled_c_hi) = i128::from(c_state.upper).checked_mul(scale)
            && let Some(new_lo) = i128::from(p_state.lower).checked_add(scaled_c_lo)
            && let Some(new_hi) = i128::from(p_state.upper).checked_add(scaled_c_hi)
            && column::Bounds::admits(new_lo)
            && column::Bounds::admits(new_hi)
            && let (Ok(lo), Ok(hi)) = (i64::try_from(new_lo), i64::try_from(new_hi))
            && let (Ok(partner_bounds), Ok(col_bounds)) = (
                column::Bounds::new(p_state.lower, p_state.upper),
                column::Bounds::new(c_state.lower, c_state.upper),
            )
        {
            if let Some(row_list) = self.col_rows.get(col as usize).cloned() {
                for r_u32 in row_list {
                    if let Some(row) = self.rows.get_mut(r_u32 as usize)
                        && row.status.is_alive()
                    {
                        row.entries.retain(|&(c, _)| c != col);
                    }
                }
            }
            if let Some(p_mut) = self.cols.get_mut(partner as usize) {
                p_mut.lower = lo;
                p_mut.upper = hi;
            }
            if let Some(c_mut) = self.cols.get_mut(col as usize) {
                c_mut.status = working::EntityStatus::Eliminated;
                c_mut.cost = 0;
            }
            if let Some(deg) = self.col_deg.get_mut(col as usize) {
                *deg = 0;
            }
            match kind {
                presolve::ParallelKind::Exact => {
                    self.steps.push(presolve::Reduction::ParallelMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                    });
                }
                presolve::ParallelKind::Scaled(scale) => {
                    self.steps.push(presolve::Reduction::ParallelScaledMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                        scale,
                    });
                }
            }
            self.stats.columns.parallel_cols = self.stats.columns.parallel_cols.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn reduce_parallel_rows(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> working::WorkingStatus {
        let mut signatures = signature::Signatures::with_capacity(self.rows.len(), 0);

        for (r_idx, row) in self.rows.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                return working::WorkingStatus::Cancelled;
            }
            clock.record(clock::CounterFamily::Scan, 1);
            if clock.is_frame_expired() {
                return working::WorkingStatus::Ready;
            }
            if !row.status.is_alive() || row.entries.is_empty() {
                continue;
            }
            let Ok(r_u32) = u32::try_from(r_idx) else {
                continue;
            };
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row.entries.len()).unwrap_or(u64::MAX),
            );
            let live = row.entries.iter().copied().filter(|&(col, coeff)| {
                coeff != 0
                    && self
                        .cols
                        .get(col as usize)
                        .is_some_and(|col| col.status.is_alive())
            });
            signatures.push(r_u32, live);
        }

        // Buckets are taken in the order of their terms, and those of a single row only count.
        let (candidates, singles) = row_buckets(&signatures);
        let buckets = candidates
            .chunk_by(|left, right| signatures.terms(left) == signatures.terms(right))
            .map(Some)
            .chain(std::iter::once(None));
        for (bucket, before) in buckets.zip(singles) {
            for _ in 0..before {
                if clock::CancelToken::any_cancelled(cancel) {
                    return working::WorkingStatus::Cancelled;
                }
                clock.record(clock::CounterFamily::Scan, 1);
                if clock.is_frame_expired() {
                    return working::WorkingStatus::Ready;
                }
            }
            let Some(bucket) = bucket else {
                break;
            };
            if clock::CancelToken::any_cancelled(cancel) {
                return working::WorkingStatus::Cancelled;
            }
            clock.record(clock::CounterFamily::Scan, 1);
            if clock.is_frame_expired() {
                return working::WorkingStatus::Ready;
            }
            let Some(head) = bucket.first() else {
                continue;
            };
            let keeper_idx = head.owner as usize;
            let mut keeper_gcd = head.gcd;
            let sigma_1 = head.sign;

            for other in bucket.iter().skip(1) {
                if clock::CancelToken::any_cancelled(cancel) {
                    return working::WorkingStatus::Cancelled;
                }
                clock.record(clock::CounterFamily::Scan, 1);
                if clock.is_frame_expired() {
                    return working::WorkingStatus::Ready;
                }
                let other_idx = other.owner as usize;
                let (Some(keeper), Some(other_row)) =
                    (self.rows.get(keeper_idx), self.rows.get(other_idx))
                else {
                    continue;
                };
                if !keeper.status.is_alive() || !other_row.status.is_alive() {
                    continue;
                }
                let keeper_lo = keeper.lower;
                let keeper_hi = keeper.upper;
                let other_lo = other_row.lower;
                let other_hi = other_row.upper;
                let other_len = other_row.entries.len();
                let g = integer::gcd_u64(keeper_gcd, other.gcd);
                if g == 0 {
                    continue;
                }
                let m_1 = other.gcd / g;
                let m_2 = keeper_gcd / g;

                let mut new_keeper_gcd = keeper_gcd;
                let mut scaled_keeper_entries = Vec::new();
                let (l1_p, u1_p, l2_p, u2_p) = if m_1 == 1 {
                    let l2 = match scale_row_bound(other_lo, 1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let u2 = match scale_row_bound(other_hi, 1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    (keeper_lo, keeper_hi, l2, u2)
                } else if other_lo.is_none_or(|v| i128::from(v) % i128::from(m_1) == 0)
                    && other_hi.is_none_or(|v| i128::from(v) % i128::from(m_1) == 0)
                    && let working::BoundUpdate::Unbounded | working::BoundUpdate::Finite(_) =
                        scale_row_bound(other_lo, m_1, m_2)
                    && let working::BoundUpdate::Unbounded | working::BoundUpdate::Finite(_) =
                        scale_row_bound(other_hi, m_1, m_2)
                {
                    let l2 = match scale_row_bound(other_lo, m_1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let u2 = match scale_row_bound(other_hi, m_1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    (keeper_lo, keeper_hi, l2, u2)
                } else {
                    let Some(next_gcd) = keeper_gcd.checked_mul(m_1) else {
                        continue;
                    };
                    let coeff_limit = i128::from(term::Coefficient::LIMIT);
                    let m1_i128 = i128::from(m_1);
                    let mut entries_ok = true;
                    scaled_keeper_entries.reserve(keeper.entries.len());
                    for &(c, a) in &keeper.entries {
                        let Some(scaled) = i128::from(a).checked_mul(m1_i128) else {
                            entries_ok = false;
                            break;
                        };
                        if scaled.abs() > coeff_limit {
                            entries_ok = false;
                            break;
                        }
                        if let Ok(q) = i64::try_from(scaled) {
                            scaled_keeper_entries.push((c, q));
                        } else {
                            entries_ok = false;
                            break;
                        }
                    }
                    if !entries_ok {
                        continue;
                    }
                    let l1 = match scale_row_bound(keeper_lo, 1, m_1) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let u1 = match scale_row_bound(keeper_hi, 1, m_1) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let l2 = match scale_row_bound(other_lo, 1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let u2 = match scale_row_bound(other_hi, 1, m_2) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    new_keeper_gcd = next_gcd;
                    (l1, u1, l2, u2)
                };

                let same_sign = sigma_1 == other.sign;
                let (l2_f, u2_f) = if same_sign {
                    (l2_p, u2_p)
                } else {
                    let nl = match negate_row_bound(u2_p) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    let nu = match negate_row_bound(l2_p) {
                        working::BoundUpdate::Unbounded => None,
                        working::BoundUpdate::Finite(v) => Some(v),
                        working::BoundUpdate::Rejected => continue,
                    };
                    (nl, nu)
                };

                let new_lo = match (l1_p, l2_f) {
                    (None, b) => b,
                    (a, None) => a,
                    (Some(a), Some(b)) => Some(a.max(b)),
                };
                let new_hi = match (u1_p, u2_f) {
                    (None, b) => b,
                    (a, None) => a,
                    (Some(a), Some(b)) => Some(a.min(b)),
                };
                if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                    && lo > hi
                {
                    return working::WorkingStatus::Infeasible;
                }

                let keeper_owns_lower = !(l1_p.is_none() && l2_f.is_some()
                    || matches!((l1_p, l2_f), (Some(a), Some(b)) if b > a));
                let keeper_owns_upper = !(u1_p.is_none() && u2_f.is_some()
                    || matches!((u1_p, u2_f), (Some(a), Some(b)) if b < a));

                let prop_work = u64::try_from(other_len.max(1)).unwrap_or(1);
                if let Some(keeper_mut) = self.rows.get_mut(keeper_idx) {
                    if new_keeper_gcd != keeper_gcd {
                        keeper_mut.entries = scaled_keeper_entries;
                        keeper_gcd = new_keeper_gcd;
                    }
                    keeper_mut.lower = new_lo;
                    keeper_mut.upper = new_hi;
                }
                self.eliminate_row(other_idx);
                self.stats.rows.parallel_rows = self.stats.rows.parallel_rows.saturating_add(1);
                clock.record(clock::CounterFamily::Propagation, prop_work);
                if !keeper_owns_lower || !keeper_owns_upper {
                    self.steps.push(presolve::Reduction::ParallelRowMerged {
                        keeper: row::Id::new(head.owner),
                        absorbed: row::Id::new(other.owner),
                        same_sign,
                        keeper_owns_lower,
                        keeper_owns_upper,
                    });
                }
            }
        }

        working::WorkingStatus::Ready
    }
}

// The rows sharing their terms with another, sorted by terms, then gcd, then row; and how many
// other rows' terms sort before each such bucket and after the last.
fn row_buckets(signatures: &signature::Signatures) -> (Vec<signature::Line>, Vec<u64>) {
    let repeated = signatures.repeated();
    let mut candidates: Vec<signature::Line> = signatures
        .lines()
        .iter()
        .zip(&repeated)
        .filter_map(|(&line, &repeated)| repeated.then_some(line))
        .collect();
    candidates.sort_unstable_by(|left, right| {
        let by_terms = signatures.terms(left).cmp(signatures.terms(right));
        by_terms.then_with(|| (left.gcd, left.owner).cmp(&(right.gcd, right.owner)))
    });
    let mut alone: Vec<signature::Line> = signatures
        .lines()
        .iter()
        .zip(&repeated)
        .filter_map(|(&line, &repeated)| (!repeated).then_some(line))
        .collect();
    let mut shared = Vec::with_capacity(candidates.len());
    let mut heads: Vec<&[(u32, i64)]> = Vec::new();
    for bucket in
        candidates.chunk_by(|left, right| signatures.terms(left) == signatures.terms(right))
    {
        match bucket {
            &[line] => alone.push(line),
            _ => {
                heads.extend(bucket.first().map(|line| signatures.terms(line)));
                shared.extend_from_slice(bucket);
            }
        }
    }
    let mut singles = vec![0_u64; heads.len().saturating_add(1)];
    for line in &alone {
        let terms = signatures.terms(line);
        if let Some(count) = singles.get_mut(heads.partition_point(|head| *head < terms)) {
            *count += 1;
        }
    }
    (shared, singles)
}

fn scale_row_bound(side: Option<i64>, div: u64, mul: u64) -> working::BoundUpdate<i64> {
    match side {
        None => working::BoundUpdate::Unbounded,
        Some(v) => {
            let v_i128 = i128::from(v);
            let div_i128 = i128::from(div);
            if div_i128 == 0 || v_i128 % div_i128 != 0 {
                return working::BoundUpdate::Rejected;
            }
            let Some(scaled) = (v_i128 / div_i128).checked_mul(i128::from(mul)) else {
                return working::BoundUpdate::Rejected;
            };
            if !column::Bounds::admits(scaled) {
                return working::BoundUpdate::Rejected;
            }
            match i64::try_from(scaled) {
                Ok(v) => working::BoundUpdate::Finite(v),
                Err(_) => working::BoundUpdate::Rejected,
            }
        }
    }
}

fn negate_row_bound(side: Option<i64>) -> working::BoundUpdate<i64> {
    match side {
        None => working::BoundUpdate::Unbounded,
        Some(v) => {
            let Some(neg) = i128::from(v).checked_neg() else {
                return working::BoundUpdate::Rejected;
            };
            if !column::Bounds::admits(neg) {
                return working::BoundUpdate::Rejected;
            }
            match i64::try_from(neg) {
                Ok(v) => working::BoundUpdate::Finite(v),
                Err(_) => working::BoundUpdate::Rejected,
            }
        }
    }
}
