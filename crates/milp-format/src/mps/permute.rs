//! Deterministic row and column permutation for [`mps::Mps`] models.

use milp_core::clock;
use milp_exact::decimal;

use crate::mps;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: mps::PermuteSeed) -> SplitMix64 {
        let state = seed
            .instance_hash()
            .wrapping_add(u64::from(seed.perm_idx()).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ 0xbf58_476d_1ce4_e5b9;

        SplitMix64(state)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

        z ^ (z >> 31)
    }

    fn shuffle(&mut self, values: &mut [usize]) {
        for i in (1..values.len()).rev() {
            let bound = u64::try_from(i.saturating_add(1)).unwrap_or(u64::MAX);
            let j = usize::try_from(self.next_u64() % bound).unwrap_or(0);
            values.swap(i, j);
        }
    }
}

pub(in crate::mps) fn apply(model: &mps::Mps, seed: mps::PermuteSeed) -> mps::Mps {
    let mut rng = SplitMix64::new(seed);
    permute_with(model, &mut |slice| rng.shuffle(slice), false)
}

pub(in crate::mps) fn apply_deterministic(model: &mps::Mps, seed: u64) -> mps::Mps {
    let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);
    permute_with(model, &mut |slice| shuffle(&mut rng, slice), true)
}

pub(in crate::mps) fn shuffle(rng: &mut clock::DeterministicRng, values: &mut [usize]) {
    for i in (1..values.len()).rev() {
        let bound = u64::try_from(i.saturating_add(1)).unwrap_or(u64::MAX);
        let j = usize::try_from(rng.next_bounded(bound)).unwrap_or(0);
        values.swap(i, j);
    }
}

fn permute_with(
    model: &mps::Mps,
    shuffle: &mut dyn FnMut(&mut [usize]),
    shuffle_extra: bool,
) -> mps::Mps {
    let nrows = model.rows().len();
    let ncols = model.columns().len();

    // Keep `Free` (`N`) rows fixed in place so `objective()` and `constant()` stay invariant.
    let constraint_slots: Vec<usize> = model
        .rows()
        .iter()
        .enumerate()
        .filter(|(_, row)| row.kind != mps::Kind::Free)
        .map(|(idx, _)| idx)
        .collect();
    let mut perm_constraints = constraint_slots.clone();
    shuffle(&mut perm_constraints);

    let mut new_to_old_row: Vec<usize> = (0..nrows).collect();
    for (&slot, &old_idx) in constraint_slots.iter().zip(&perm_constraints) {
        if let Some(dst) = new_to_old_row.get_mut(slot) {
            *dst = old_idx;
        }
    }
    let mut old_to_new_row: Vec<usize> = (0..nrows).collect();
    for (new_idx, &old_idx) in new_to_old_row.iter().enumerate() {
        if let Some(slot) = old_to_new_row.get_mut(old_idx) {
            *slot = new_idx;
        }
    }

    let mut new_to_old_col: Vec<usize> = (0..ncols).collect();
    shuffle(&mut new_to_old_col);
    let mut old_to_new_col: Vec<usize> = (0..ncols).collect();
    for (new_idx, &old_idx) in new_to_old_col.iter().enumerate() {
        if let Some(slot) = old_to_new_col.get_mut(old_idx) {
            *slot = new_idx;
        }
    }

    let rows: Vec<mps::Row> = new_to_old_row
        .iter()
        .filter_map(|&old_idx| model.rows().get(old_idx).cloned())
        .collect();
    let columns: Vec<mps::Column> = new_to_old_col
        .iter()
        .filter_map(|&old_idx| {
            let col = model.columns().get(old_idx)?;
            let entries = col
                .entries
                .iter()
                .map(|entry| mps::Entry {
                    row: old_to_new_row.get(entry.row).copied().unwrap_or(entry.row),
                    value: entry.value.clone(),
                })
                .collect();

            Some(mps::Column {
                name: col.name.clone(),
                kind: col.kind,
                entries,
            })
        })
        .collect();
    let rhs = permute_entries(model.rhs(), &old_to_new_row);
    let ranges = permute_entries(model.ranges(), &old_to_new_row);
    let bounds: Vec<mps::Bound> = model
        .bounds()
        .iter()
        .map(|bound| mps::Bound {
            column: old_to_new_col
                .get(bound.column)
                .copied()
                .unwrap_or(bound.column),
            kind: bound.kind,
            value: bound.value.clone(),
        })
        .collect();

    let mut ind_order: Vec<usize> = (0..model.indicators().len()).collect();
    if shuffle_extra {
        shuffle(&mut ind_order);
    }
    let indicators: Vec<mps::Indicator> = ind_order
        .into_iter()
        .filter_map(|idx| model.indicators().get(idx))
        .map(|indicator| mps::Indicator {
            row: old_to_new_row
                .get(indicator.row)
                .copied()
                .unwrap_or(indicator.row),
            column: old_to_new_col
                .get(indicator.column)
                .copied()
                .unwrap_or(indicator.column),
            active_on: indicator.active_on,
        })
        .collect();

    let mut sos_order: Vec<usize> = (0..model.sos().len()).collect();
    if shuffle_extra {
        shuffle(&mut sos_order);
    }
    let sos: Vec<mps::Sos> = sos_order
        .into_iter()
        .filter_map(|idx| model.sos().get(idx))
        .map(|set| mps::Sos {
            name: set.name.clone(),
            kind: set.kind,
            priority: set.priority.clone(),
            entries: set
                .entries
                .iter()
                .map(|entry| mps::SosEntry {
                    column: old_to_new_col
                        .get(entry.column)
                        .copied()
                        .unwrap_or(entry.column),
                    weight: entry.weight.clone(),
                })
                .collect(),
        })
        .collect();

    mps::Mps::new(
        model.name().to_owned(),
        model.sense(),
        mps::Sections::new(rows, columns, rhs, ranges, bounds)
            .with_indicators(indicators)
            .with_sos(sos),
    )
    .with_objname(model.objname().map(str::to_owned))
    .with_infinity(decimal::Decimal::clone(model.infinity()))
}

fn permute_entries(entries: &[mps::Entry], old_to_new_row: &[usize]) -> Vec<mps::Entry> {
    entries
        .iter()
        .map(|entry| mps::Entry {
            row: old_to_new_row.get(entry.row).copied().unwrap_or(entry.row),
            value: entry.value.clone(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::mps;

    const SAMPLE_MPS: &str = "\
NAME          SAMPLE
ROWS
 N  OBJ
 G  R1
 L  R2
 E  R3
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    X1        OBJ       5
    X1        R1        2
    X1        R3        1
    X2        OBJ       3
    X2        R2        4
    X2        R3        1
    MARK0001  'MARKER'                 'INTEND'
    X3        OBJ       1
    X3        R1        1
    X3        R2        1
RHS
    RHS1      R1        3
    RHS1      R2        10
    RHS1      R3        4
RANGES
    RNG1      R2        2
BOUNDS
 UP BND       X1        5
 LO BND       X2        1
 UP BND       X2        6
 BV BND       X3
ENDATA
";

    #[test]
    fn permute_is_deterministic_preserves_objective_and_roundtrips() {
        let orig = mps::Mps::parse(SAMPLE_MPS).unwrap();
        let hash = mps::PermuteSeed::hash_name("SAMPLE");
        let p1_a = orig.permute(mps::PermuteSeed::new(1, hash));
        let p1_b = orig.permute(mps::PermuteSeed::new(1, hash));
        let p2 = orig.permute(mps::PermuteSeed::new(2, hash));

        assert_eq!(p1_a, p1_b);
        assert_ne!(p1_a, p2);
        assert_eq!(p1_a.objective(), orig.objective());
        assert_eq!(p1_a.constant(), orig.constant());
        assert_eq!(p1_a.rows().len(), orig.rows().len());
        assert_eq!(p1_a.columns().len(), orig.columns().len());

        // Round-tripping permuted MPS text preserves boxes, kinds, sides, and raw lowering.
        let reparsed = mps::Mps::parse(&p1_a.text().unwrap()).unwrap();
        assert_eq!(reparsed.boxes().unwrap(), p1_a.boxes().unwrap());
        assert_eq!(reparsed.kinds(), p1_a.kinds());
        assert_eq!(reparsed.sides().unwrap(), p1_a.sides().unwrap());
        assert_eq!(mps::to_raw(&reparsed).unwrap(), mps::to_raw(&p1_a).unwrap());
    }
}
