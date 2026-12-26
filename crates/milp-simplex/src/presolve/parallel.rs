//! Parallel column and parallel row presolve reductions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::num::NonZeroU64;

use milp_core::clock;
use milp_exact::integer;

use crate::model::{column, row};
use crate::presolve::{self, signature, working};
use crate::session;
use crate::state::partition;

impl working::Working {
    pub(super) fn reduce_parallel_cols(&mut self) -> Result<u64, session::InvariantError> {
        let pairable = self.pairable_columns();
        let mut scanned = u64::try_from(self.cols.len()).unwrap_or(u64::MAX);
        if pairable.len() < 2 {
            return Ok(scanned);
        }
        let (signatures, read) = self.column_signatures(&pairable);
        scanned = scanned.saturating_add(read);
        let lines = signatures.lines();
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

    /// The columns that may be parallel to one they can be merged with or fixed against, told from
    /// how many rows they are in, which come first and last, and their cost there: a pair acts only
    /// where one has a free side or both cost the same per unit of the row.
    pub(super) fn pairable_columns(&self) -> Vec<u32> {
        let mut shapes: Vec<(u32, u64)> = Vec::new();
        let mut prices: Vec<(u32, u64)> = Vec::new();
        let mut open: Vec<u64> = Vec::new();
        for ((slot, col), (rows, &degree)) in (0_u32..)
            .zip(&self.cols)
            .zip(self.col_rows.iter().zip(&self.col_deg))
        {
            if !col.status.is_alive() || degree == 0 {
                continue;
            }
            let mut live = rows.iter().filter_map(|&row| {
                let state = self.rows.get(row as usize)?;
                state.status.is_alive().then_some((row, state))
            });
            let Some((first, state)) = live.next() else {
                continue;
            };
            let last = live.next_back().map_or(first, |(row, _)| row);
            let ends = u64::from(first) << 32 | u64::from(last);
            let shape =
                partition::SplitMix::mix(partition::SplitMix::mix(ends) ^ u64::from(degree));
            shapes.push((slot, shape));
            if col.steering.any() {
                open.push(shape);
            } else if let Some(coeff) = state.coefficient(slot) {
                prices.push((slot, shape ^ unit_price(col.cost, coeff)));
            }
        }
        open.sort_unstable();
        let shared = signature::repeated(&shapes, |&(_, shape)| shape);
        let beside_open = shapes
            .iter()
            .zip(shared)
            .filter(|((_, shape), shared)| *shared && open.binary_search(shape).is_ok())
            .map(|(&(slot, _), _)| slot);
        let shared = signature::repeated(&prices, |&(_, price)| price);
        let same_price = prices
            .iter()
            .zip(shared)
            .filter_map(|(&(slot, _), shared)| shared.then_some(slot));
        let mut pairable: Vec<u32> = beside_open.chain(same_price).collect();
        pairable.sort_unstable();
        pairable.dedup();
        pairable
    }

    // The entries of `columns` in live rows, normalised, and the entries read.
    fn column_signatures(&self, columns: &[u32]) -> (signature::Signatures, u64) {
        let mut signatures = signature::Signatures::default();
        let mut read = 0_u64;
        for &col in columns {
            let rows = self
                .col_rows
                .get(col as usize)
                .map_or(&[][..], Vec::as_slice);
            read = read.saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
            let entries = rows.iter().filter_map(|&row| {
                let state = self.rows.get(row as usize)?;
                let coeff = state.status.is_alive().then(|| state.coefficient(col))??;
                Some((row, coeff))
            });
            signatures.push(col, entries);
        }
        (signatures, read)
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
                        row.seen = working::RowSeen::default();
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
        match self.merge_parallel_rows(cancel, clock) {
            Ok(()) => working::WorkingStatus::Ready,
            Err(status) => status,
        }
    }

    fn merge_parallel_rows(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<(), working::WorkingStatus> {
        let signatures = self.row_signatures(cancel, clock)?;
        // Buckets are taken in the order of their terms, and those of a single row only count.
        let (candidates, singles) = row_buckets(&signatures);
        let buckets = candidates
            .chunk_by(|left, right| signatures.terms(left) == signatures.terms(right))
            .map(Some)
            .chain(std::iter::once(None));
        for (bucket, before) in buckets.zip(singles) {
            for _ in 0..before {
                working::tick(cancel, clock)?;
            }
            let Some(bucket) = bucket else {
                break;
            };
            working::tick(cancel, clock)?;
            let Some((keeper, others)) = bucket.split_first() else {
                continue;
            };
            let mut keeper = *keeper;
            for other in others {
                working::tick(cancel, clock)?;
                self.absorb_parallel_row(&mut keeper, other, clock)?;
            }
        }
        Ok(())
    }

    // The live entries of every row that may be parallel to another, normalised.
    fn row_signatures(
        &self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<signature::Signatures, working::WorkingStatus> {
        let mut signatures = signature::Signatures::default();
        let alike = signature::repeated(&self.rows, |row| row_ends(&row.entries));
        for ((r_idx, row), alike) in self.rows.iter().enumerate().zip(alike) {
            working::tick(cancel, clock)?;
            if !alike || !row.status.is_alive() || row.entries.is_empty() {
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
        Ok(signatures)
    }

    // Holds `keeper` to the sides of `other` too, which then goes, unless a value leaves its range.
    fn absorb_parallel_row(
        &mut self,
        keeper: &mut signature::Line,
        other: &signature::Line,
        clock: &mut clock::DetClock,
    ) -> Result<(), working::WorkingStatus> {
        let (keeper_idx, other_idx) = (keeper.owner as usize, other.owner as usize);
        let (Some(keeper_row), Some(other_row)) =
            (self.rows.get(keeper_idx), self.rows.get(other_idx))
        else {
            return Ok(());
        };
        if !keeper_row.status.is_alive() || !other_row.status.is_alive() {
            return Ok(());
        }
        let Ok(merge) = RowMerge::plan((keeper, keeper_row), (other, other_row)) else {
            return Ok(());
        };
        if let (Some(lo), Some(hi)) = (merge.lower, merge.upper)
            && lo > hi
        {
            return Err(working::WorkingStatus::Infeasible);
        }

        let prop_work = u64::try_from(other_row.entries.len().max(1)).unwrap_or(1);
        if let Some(keeper_mut) = self.rows.get_mut(keeper_idx) {
            if let Some((gcd, entries)) = merge.rescaled {
                keeper_mut.entries = entries;
                keeper.gcd = gcd;
            }
            keeper_mut.lower = merge.lower;
            keeper_mut.upper = merge.upper;
            keeper_mut.seen = working::RowSeen::default();
        }
        self.eliminate_row(other_idx);
        self.stats.rows.parallel_rows = self.stats.rows.parallel_rows.saturating_add(1);
        clock.record(clock::CounterFamily::Propagation, prop_work);
        if !merge.keeper_owns_lower || !merge.keeper_owns_upper {
            self.steps.push(presolve::Reduction::ParallelRowMerged {
                keeper: row::Id::new(keeper.owner),
                absorbed: row::Id::new(other.owner),
                same_sign: keeper.sign == other.sign,
                keeper_owns_lower: merge.keeper_owns_lower,
                keeper_owns_upper: merge.keeper_owns_upper,
            });
        }
        Ok(())
    }
}

// What the kept one of two parallel rows becomes.
struct RowMerge {
    lower: Option<i64>,
    upper: Option<i64>,
    // Whether the side was its own already, and not the other row's tighter one.
    keeper_owns_lower: bool,
    keeper_owns_upper: bool,
    // Its gcd and entries where they had to grow to hold the other row's sides as integers.
    rescaled: Option<(u64, Vec<(u32, i64)>)>,
}

impl RowMerge {
    fn plan(
        (keeper, keeper_row): (&signature::Line, &working::RowState),
        (other, other_row): (&signature::Line, &working::RowState),
    ) -> Result<RowMerge, working::Rejected> {
        let g = integer::gcd_u64(keeper.gcd, other.gcd);
        let (Some(m_1), Some(m_2)) = (other.gcd.checked_div(g), keeper.gcd.checked_div(g)) else {
            return Err(working::Rejected);
        };
        let scale_sides = |row: &working::RowState, div: u64, mul: u64| {
            Ok((
                scale_row_bound(row.lower, div, mul)?,
                scale_row_bound(row.upper, div, mul)?,
            ))
        };
        let ((l1, u1), (l2, u2), rescaled) = match scale_sides(other_row, m_1, m_2) {
            Ok(sides) => ((keeper_row.lower, keeper_row.upper), sides, None),
            Err(working::Rejected) => {
                let gcd = keeper.gcd.checked_mul(m_1).ok_or(working::Rejected)?;
                let entries = keeper_row
                    .entries
                    .iter()
                    .map(|&(c, a)| {
                        let scaled = i128::from(a).checked_mul(i128::from(m_1));
                        Ok((c, working::coefficient(scaled.ok_or(working::Rejected)?)?))
                    })
                    .collect::<Result<Vec<_>, working::Rejected>>()?;
                (
                    scale_sides(keeper_row, 1, m_1)?,
                    scale_sides(other_row, 1, m_2)?,
                    Some((gcd, entries)),
                )
            }
        };
        let (l2, u2) = if keeper.sign == other.sign {
            (l2, u2)
        } else {
            (negate_row_bound(u2)?, negate_row_bound(l2)?)
        };
        Ok(RowMerge {
            lower: l1.max(l2),
            upper: match (u1, u2) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
            keeper_owns_lower: l2 <= l1,
            keeper_owns_upper: match (u1, u2) {
                (Some(a), Some(b)) => a <= b,
                (a, b) => a.is_some() || b.is_none(),
            },
            // A keeper that already holds the other row's sides keeps its entries as they are.
            rescaled: rescaled.filter(|&(gcd, _)| gcd != keeper.gcd),
        })
    }
}

// A hash of what parallel rows share and reading it whole is not needed for: how many entries
// there are and which columns come first and last.
fn row_ends(entries: &[(u32, i64)]) -> u64 {
    let end = |entry: Option<&(u32, i64)>| entry.map_or(0, |&(col, _)| u64::from(col));
    let len = u64::try_from(entries.len()).unwrap_or(u64::MAX);
    let ends = end(entries.first()) << 32 | end(entries.last());
    partition::SplitMix::mix(partition::SplitMix::mix(ends) ^ len)
}

// A hash of `cost / |coeff|` in lowest terms.
fn unit_price(cost: i128, coeff: i64) -> u64 {
    let units = u128::from(coeff.unsigned_abs());
    let gcd = integer::gcd_u128(cost.unsigned_abs(), units).max(1);
    let (cost, units) = (cost.unsigned_abs() / gcd, units / gcd);
    let low = |value: u128| u64::try_from(value & u128::from(u64::MAX)).unwrap_or_default();
    let mixed = partition::SplitMix::mix(low(cost) ^ low(cost >> 64).rotate_left(32));
    partition::SplitMix::mix(mixed ^ low(units))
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

fn scale_row_bound(
    side: Option<i64>,
    div: u64,
    mul: u64,
) -> Result<Option<i64>, working::Rejected> {
    let Some(side) = side.map(i128::from) else {
        return Ok(None);
    };
    let div = i128::from(div);
    if div == 0 || side % div != 0 {
        return Err(working::Rejected);
    }
    let scaled = (side / div)
        .checked_mul(i128::from(mul))
        .ok_or(working::Rejected)?;
    working::endpoint(scaled).map(Some)
}

fn negate_row_bound(side: Option<i64>) -> Result<Option<i64>, working::Rejected> {
    side.map(|side| working::endpoint(-i128::from(side)))
        .transpose()
}
