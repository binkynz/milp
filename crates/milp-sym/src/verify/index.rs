//! Compact CSR column-to-row support index for automorphism verification.

use std::collections::BTreeMap;

use milp_core::clock;

#[derive(Clone, Debug)]
pub(super) struct ColRowIndex {
    offsets: Vec<usize>,
    entries: Vec<usize>,
}

impl ColRowIndex {
    fn from_adjacency(mut by_col: Vec<Vec<usize>>, clock: &mut clock::DetClock) -> Self {
        let mut offsets = Vec::with_capacity(by_col.len().saturating_add(1));
        let mut entries = Vec::new();
        let mut cursor = 0_usize;
        for list in &mut by_col {
            offsets.push(cursor);
            list.sort_unstable();
            list.dedup();
            cursor = cursor.saturating_add(list.len());
            entries.extend_from_slice(list);
        }
        offsets.push(cursor);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(entries.len()).unwrap_or(u64::MAX),
        );

        Self { offsets, entries }
    }

    pub(super) fn rows_for(&self, col: usize) -> &[usize] {
        let (Some(&start), Some(&end)) = (
            self.offsets.get(col),
            self.offsets.get(col.saturating_add(1)),
        ) else {
            return &[];
        };

        self.entries.get(start..end).unwrap_or(&[])
    }
}

#[derive(Clone, Debug)]
pub(super) struct IndexedRows<T> {
    pub(super) entries: Vec<(T, usize)>,
    pub(super) counts: BTreeMap<T, usize>,
    pub(super) by_col: ColRowIndex,
}

impl<T: Ord + Clone> IndexedRows<T> {
    pub(super) fn build(
        num_cols: usize,
        counts: BTreeMap<T, usize>,
        mut for_each_col: impl FnMut(&T, &mut dyn FnMut(u32)),
        clock: &mut clock::DetClock,
    ) -> Self {
        let mut entries = Vec::with_capacity(counts.len());
        let mut by_col: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
        for (row, &count) in &counts {
            let rid = entries.len();
            entries.push((row.clone(), count));
            let mut push = |col: u32| {
                if let Some(list) = by_col.get_mut(col as usize) {
                    list.push(rid);
                }
            };
            for_each_col(row, &mut push);
        }
        let by_col = ColRowIndex::from_adjacency(by_col, clock);

        Self {
            entries,
            counts,
            by_col,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct TouchedScratch {
    stamp: u32,
    row_stamp: Vec<u32>,
    touched: Vec<usize>,
}

impl TouchedScratch {
    pub(super) fn collect_touched_rows(
        &mut self,
        by_col: &ColRowIndex,
        num_rows: usize,
        perm: &super::Permutation,
    ) -> &[usize] {
        self.touched.clear();
        if num_rows == 0 {
            return &self.touched;
        }
        if self.row_stamp.len() < num_rows {
            self.row_stamp.resize(num_rows, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.row_stamp.fill(0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        for &(col, img) in &perm.support {
            if col == img {
                continue;
            }
            for &rid in by_col.rows_for(col as usize) {
                if let Some(slot) = self.row_stamp.get_mut(rid)
                    && *slot != stamp
                {
                    *slot = stamp;
                    self.touched.push(rid);
                }
            }
        }
        self.touched.sort_unstable();

        &self.touched
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::clock;

    #[test]
    fn touched_scratch_wraps_stamp_without_stale_dedup() {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        counts.insert(0, 1);
        counts.insert(1, 1);
        counts.insert(2, 1);
        let indexed = super::IndexedRows::build(
            4,
            counts,
            |row, push| {
                push(*row);
                push(row.saturating_add(1));
            },
            &mut clk,
        );
        let mut scratch = super::TouchedScratch::default();
        let perm = super::super::Permutation {
            support: vec![(0, 1), (1, 0)],
        };
        let first = scratch
            .collect_touched_rows(&indexed.by_col, indexed.entries.len(), &perm)
            .to_vec();
        assert_eq!(first, vec![0, 1]);

        scratch.stamp = u32::MAX;
        let wrapped = scratch
            .collect_touched_rows(&indexed.by_col, indexed.entries.len(), &perm)
            .to_vec();
        assert_eq!(wrapped, vec![0, 1]);

        let perm2 = super::super::Permutation {
            support: vec![(2, 3), (3, 2)],
        };
        let after_wrap = scratch
            .collect_touched_rows(&indexed.by_col, indexed.entries.len(), &perm2)
            .to_vec();
        assert_eq!(after_wrap, vec![1, 2]);
    }
}
