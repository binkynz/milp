//! Compact CSR column-to-row support index for automorphism verification.

use std::collections::BTreeMap;

use milp_core::clock;

use super::Permutation;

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

pub(super) fn collect_touched_rows(by_col: &ColRowIndex, perm: &Permutation) -> Vec<usize> {
    let mut touched = Vec::new();
    for &(col, img) in &perm.support {
        if col == img {
            continue;
        }
        touched.extend_from_slice(by_col.rows_for(col as usize));
    }
    touched.sort_unstable();
    touched.dedup();

    touched
}
