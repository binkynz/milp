//! Covering-clique index, gap evaluation, and implication insertion helpers.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::*;

/// Covering-clique index over a [`kernel::structure::CliqueTable`].
///
/// Knapsack star cliques number one per tail item and share their heavy prefix, so a column
/// can sit in thousands of them. They are kept as one [`StarFamily`] per row, indexed per
/// column by `(family, position)`; every other kept clique stays in a per-column list. A cover
/// lookup then costs the families of its terms times a binary search, not the stars.
#[derive(Default)]
pub(crate) struct CoverIndex {
    pub(super) families: Vec<StarFamily>,
    /// `(family, position)` per column slot, sorted by family.
    pub(super) family_of_col: Vec<Vec<(u32, u32)>>,
    /// `(largest clique, family)` for the families in which the column is heavy (twice its
    /// weight exceeds the capacity), per column slot, by descending size then family. Light
    /// items never conflict with each other, so a cover holds at most one light term.
    pub(super) heavy_of_col: Vec<Vec<(Reverse<usize>, u32)>>,
    /// Kept cliques outside every family per column slot, ascending.
    pub(super) plain_of_col: Vec<Vec<usize>>,
}

impl CoverIndex {
    /// Indexes every clique of `cliques` as plain.
    #[cfg(test)]
    pub(super) fn plain(cliques: &kernel::structure::CliqueTable) -> Self {
        let mut out = Self::default();
        for (c_idx, rec) in cliques.records().iter().enumerate() {
            out.register(c_idx, &rec.members, None);
        }
        out
    }

    /// Records the family of one knapsack row, `lits` (with their heaviness) in weight order;
    /// its cliques are bound by [`Self::register`] as they are kept.
    pub(super) fn add_family(
        &mut self,
        support: Option<problem::constraint::Id>,
        cutoff: usize,
        reach: Vec<usize>,
        lits: impl Iterator<Item = (kernel::structure::BinaryLiteral, bool)>,
        clock: &mut clock::DetClock,
    ) {
        let Ok(fid) = u32::try_from(self.families.len()) else {
            return;
        };
        let size = reach
            .first()
            .map_or(0, |r| r.saturating_add(2))
            .max(cutoff.saturating_add(1));
        let mut count = 0_usize;
        for (pos, (lit, heavy)) in lits.enumerate() {
            let Ok(pos) = u32::try_from(pos) else {
                break;
            };
            if let Some(list) = grow_slot(&mut self.family_of_col, lit.column.slot()) {
                list.push((fid, pos));
            }
            if heavy && let Some(list) = grow_slot(&mut self.heavy_of_col, lit.column.slot()) {
                list.push((Reverse(size), fid));
            }
            count = count.saturating_add(1);
        }
        record_ops(clock, count);
        self.families.push(StarFamily {
            support,
            cutoff,
            stars: vec![None; reach.len()],
            reach,
            primary: None,
            runs: Vec::new(),
        });
    }

    /// Binds kept clique `c_idx` to its family slot, or lists it per column when plain.
    pub(super) fn register(
        &mut self,
        c_idx: usize,
        members: &[kernel::structure::BinaryLiteral],
        family: Option<FamilyTag>,
    ) {
        if let Some(tag) = family {
            let Some(fam) = usize::try_from(tag.family)
                .ok()
                .and_then(|f| self.families.get_mut(f))
            else {
                return;
            };
            match tag.member {
                FamilyMember::Primary => fam.primary = Some(c_idx),
                FamilyMember::Star(j) => {
                    if let Some(slot) = fam.stars.get_mut(j) {
                        *slot = Some(c_idx);
                    }
                }
            }
            return;
        }
        for m in members {
            if let Some(list) = grow_slot(&mut self.plain_of_col, m.column.slot())
                && list.last() != Some(&c_idx)
            {
                list.push(c_idx);
            }
        }
    }

    /// Builds each family's runs once every clique is bound, one pass over its stars.
    pub(super) fn seal(&mut self, clock: &mut clock::DetClock) {
        let mut ops = 0_usize;
        for fam in &mut self.families {
            ops = ops.saturating_add(fam.reach.len());
            fam.runs.clear();
            let mut upto: Option<(usize, usize)> = None;
            let mut start = 0_usize;
            while let Some(&r) = fam.reach.get(start) {
                let len = fam
                    .reach
                    .get(start..)
                    .map_or(0, |rest| rest.iter().take_while(|&&x| x == r).count());
                let end = start.saturating_add(len.max(1));
                let (mut first, mut second) = (None, None);
                for &c_idx in fam.stars.get(start..end).unwrap_or(&[]).iter().flatten() {
                    if first.is_none_or(|f| c_idx < f) {
                        second = first;
                        first = Some(c_idx);
                    } else if second.is_none_or(|s| c_idx < s) {
                        second = Some(c_idx);
                    }
                }
                if let Some(f) = first {
                    upto = Some((fam.runs.len(), f));
                }
                fam.runs.push(StarRun {
                    end,
                    size: r.saturating_add(2),
                    second,
                    upto,
                });
                start = end;
            }
        }
        for list in &mut self.heavy_of_col {
            ops = ops.saturating_add(list.len().saturating_mul(ceil_log2(list.len())));
            list.sort_unstable();
        }
        record_ops(clock, ops);
    }

    pub(super) fn plain_of(&self, slot: u32) -> &[usize] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.plain_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn families_of(&self, slot: u32) -> &[(u32, u32)] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.family_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn heavy_of(&self, slot: u32) -> &[(Reverse<usize>, u32)] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.heavy_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    /// Families with a clique of at least `min_size` that are heavy in one of the `k` columns
    /// of `slots` with the fewest such families: one pass over the columns, a binary search per
    /// column, and a merge of the chosen lists.
    pub(super) fn heavy_candidates(
        &self,
        slots: impl Iterator<Item = u32>,
        k: usize,
        min_size: usize,
        meter: &mut OpMeter,
    ) -> Vec<u32> {
        let mut fewest: Vec<(usize, u32)> = Vec::with_capacity(k.saturating_add(1));
        for slot in slots {
            let list = self.heavy_of(slot);
            let len = list.partition_point(|&(Reverse(size), _)| size >= min_size);
            meter.add(ceil_log2(list.len()).saturating_add(k));
            let key = (len, slot);
            let at = fewest.partition_point(|&f| f <= key);
            if at < k {
                fewest.insert(at, key);
                fewest.truncate(k);
            }
        }
        let mut out: Vec<(Reverse<usize>, u32)> = Vec::new();
        for &(len, slot) in &fewest {
            let list = self.heavy_of(slot).get(..len).unwrap_or(&[]);
            meter.add(out.len().saturating_add(len));
            out = merge_unique(&out, list);
        }
        out.into_iter().map(|(_, fid)| fid).collect()
    }

    /// Position of column `slot` in family `fid`, with the probes of the binary search.
    pub(super) fn position(&self, slot: u32, fid: u32) -> (Option<usize>, usize) {
        let list = self.families_of(slot);
        let at = list
            .binary_search_by_key(&fid, |&(f, _)| f)
            .ok()
            .and_then(|i| list.get(i))
            .and_then(|&(_, pos)| usize::try_from(pos).ok());
        (at, ceil_log2(list.len()))
    }
}

/// Sorted union of two ascending lists.
pub(super) fn merge_unique<T: Ord + Copy>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len().saturating_add(b.len()));
    let (mut a, mut b) = (a.iter().peekable(), b.iter().peekable());
    loop {
        let next = match (a.peek(), b.peek()) {
            (Some(&&x), Some(&&y)) if x <= y => {
                a.next();
                if x == y {
                    b.next();
                }
                x
            }
            (_, Some(&&y)) => {
                b.next();
                y
            }
            (Some(&&x), None) => {
                a.next();
                x
            }
            (None, None) => break,
        };
        out.push(next);
    }
    out
}

/// The list at `slot`, growing `table` on demand.
pub(super) fn grow_slot<T>(table: &mut Vec<Vec<T>>, slot: usize) -> Option<&mut Vec<T>> {
    if slot >= table.len()
        && let Some(len) = slot.checked_add(1)
    {
        table.resize_with(len, Vec::new);
    }
    table.get_mut(slot)
}

/// Which terms of `bin_terms` `rec` misses: `Some(None)` for none, `Some(Some(pos))` for exactly
/// the term at `pos`, and `None` for more than `max_missing`, or when `rec` holds a term under
/// both polarities. Probing stops at the first rejection and charges one binary search per probe.
pub(super) fn clique_cover_gap(
    rec: &kernel::structure::CliqueRecord,
    bin_terms: &[(u32, i64)],
    max_missing: usize,
    clock: &mut clock::DetClock,
) -> Option<Option<usize>> {
    let mut probes = 0_usize;
    let mut missing: Option<usize> = None;
    let mut rejected = false;
    for (pos, &(slot, _)) in bin_terms.iter().enumerate() {
        probes = probes.saturating_add(1);
        match member_position(rec, slot) {
            // Members are sorted by literal, so both polarities of a column are adjacent.
            Some(at) => {
                let same = |i: Option<usize>| {
                    i.and_then(|i| rec.members.get(i))
                        .is_some_and(|m| m.column.get() == slot)
                };
                if same(at.checked_sub(1)) || same(at.checked_add(1)) {
                    rejected = true;
                }
            }
            None if missing.is_none() && max_missing > 0 => missing = Some(pos),
            None => rejected = true,
        }
        if rejected {
            break;
        }
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(
            probes
                .saturating_mul(ceil_log2(rec.members.len()))
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(u64::MAX),
    );
    if rejected { None } else { Some(missing) }
}

pub(super) fn binary_lit_to_trail(lit: kernel::structure::BinaryLiteral) -> kernel::trail::Literal {
    kernel::trail::Literal::from_indicator(
        lit.column,
        match lit.polarity {
            kernel::structure::BinaryPolarity::One => problem::constraint::ActiveOn::One,
            kernel::structure::BinaryPolarity::Zero => problem::constraint::ActiveOn::Zero,
        },
    )
}

pub(super) fn push_unique_implication(
    implications: &mut kernel::structure::ImplicationTable,
    seen: &mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    edge: kernel::structure::ImplicationEdge,
) {
    if edge.trigger.column == edge.implied.column {
        return;
    }
    let key = (
        edge.trigger.column.get(),
        edge.trigger.side,
        edge.trigger.value,
        edge.implied.column.get(),
        edge.implied.side,
        edge.implied.value,
    );
    if seen.insert(key) {
        let _ = implications.insert(edge);
    }
}
