use milp_core::index::Key as _;

use crate::sparse::{bitmap, scattered};
use crate::{policy, session, slot};

impl<I: milp_core::index::Key + Ord> scattered::Scattered<I> {
    pub(crate) fn add_marked(
        &mut self,
        key: I,
        delta: f64,
    ) -> Result<bool, session::InvariantError> {
        self.restore_member();
        let missing = session::InvariantError {
            at: &"scattered::add_marked",
        };
        let value = self.value.get_mut(key.slot()).ok_or(missing)?;
        let newly_marked = self.member.insert(scattered::Scattered::<I>::bit(key));

        if newly_marked {
            self.index.push(key);
        }
        self.member_state = scattered::MemberBitmap::Populated;
        *value += delta;
        self.pattern = scattered::Pattern::Dirty;
        Ok(newly_marked)
    }

    pub(crate) fn push_ordered(
        &mut self,
        key: I,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        let invalid = session::InvariantError {
            at: &"scattered::push_ordered",
        };
        if self.tracking != scattered::Index::Exact {
            return Err(invalid);
        }
        debug_assert!(self.index.last().is_none_or(|&prev| prev < key));
        if self.index.last().is_some_and(|&prev| prev >= key) {
            self.pattern = scattered::Pattern::Dirty;
        }
        let slot = self.value.get_mut(key.slot()).ok_or(invalid)?;
        if value.abs() < policy::ZERO {
            return Ok(());
        }
        *slot = value;
        self.member.insert(scattered::Scattered::<I>::bit(key));
        self.member_state = scattered::MemberBitmap::Populated;
        self.index.push(key);
        Ok(())
    }

    pub(crate) fn take(&mut self, key: I) -> Result<f64, session::InvariantError> {
        let slot = self
            .value
            .get_mut(key.slot())
            .ok_or(session::InvariantError {
                at: &"scattered::take",
            })?;
        let value = *slot;

        if value.to_bits() != 0 {
            *slot = 0.0;
        }
        self.pattern = scattered::Pattern::Dirty;
        Ok(value)
    }

    pub(crate) fn load(
        &mut self,
        other: &scattered::Scattered<I>,
    ) -> Result<(), session::InvariantError> {
        self.load_for_mode(other, scattered::Mode::Sparse)
    }
}

#[test]
fn cancelled_key_is_indexed_once() {
    let key = slot::Row::from_slot(1);
    let mut source = scattered::Scattered::new(3);
    source.add(key, 1.0, scattered::Mode::Sparse).unwrap();
    source.add(key, -1.0, scattered::Mode::Sparse).unwrap();
    source.add(key, 2.0, scattered::Mode::Sparse).unwrap();
    assert_eq!(source.entries().collect::<Vec<_>>(), vec![(key, 2.0)]);

    let mut copy = scattered::Scattered::new(3);
    copy.load(&source).unwrap();
    assert_eq!(copy.value(key), Some(2.0));
    assert_eq!(copy.count(), 1);
}

#[test]
fn taken_key_is_indexed_once() {
    let key = slot::Row::from_slot(0);
    let mut source = scattered::Scattered::new(2);
    source.add(key, 3.0, scattered::Mode::Sparse).unwrap();
    assert_eq!(source.take(key).unwrap(), 3.0);
    source.add(key, 4.0, scattered::Mode::Sparse).unwrap();
    assert_eq!(source.count(), 1);

    let mut copy = scattered::Scattered::new(2);
    copy.load(&source).unwrap();
    assert_eq!(copy.value(key), Some(4.0));
}

#[test]
fn tidy_forgets_cancelled_keys() {
    let key = slot::Row::from_slot(2);
    let mut vector = scattered::Scattered::new(3);
    vector.add(key, 1.0, scattered::Mode::Sparse).unwrap();
    vector.add(key, -1.0, scattered::Mode::Sparse).unwrap();
    vector.tidy();
    assert_eq!(vector.count(), 0);

    vector.add(key, 5.0, scattered::Mode::Sparse).unwrap();
    assert_eq!(vector.entries().collect::<Vec<_>>(), vec![(key, 5.0)]);
}

// A pattern dense enough to be rebuilt by a scan of the values gives the keys a sort of the
// pattern gives, in the same order, without the ones that cancelled.
#[test]
fn a_dense_pattern_tidies_to_what_the_sorted_pattern_gives() {
    let slots = [7_u32, 3, 9, 0, 12, 5, 1, 15, 4, 11];
    let mut dense = scattered::Scattered::new(16);
    let mut sparse = scattered::Scattered::new(400);
    for (&slot, value) in slots.iter().zip(1..) {
        let value = f64::from(value);
        dense
            .add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
            .unwrap();
        sparse
            .add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
            .unwrap();
    }
    for vector in [&mut dense, &mut sparse] {
        vector
            .add(slot::Row::from_slot(9), -3.0, scattered::Mode::Sparse)
            .unwrap();
        vector.tidy();
    }

    let keys = |vector: &scattered::Scattered<slot::Row>| vector.entries().collect::<Vec<_>>();
    assert_eq!(keys(&dense), keys(&sparse));
    assert_eq!(dense.count(), slots.len() - 1);
    assert!(
        keys(&dense)
            .iter()
            .zip(keys(&dense).iter().skip(1))
            .all(|(before, after)| before.0 < after.0)
    );
}

// A NaN is kept as a member whichever way the pattern is tidied, so the checks that read the
// result see it.
#[test]
fn a_nan_survives_tidying_dense_or_sparse() {
    let nan = slot::Row::from_slot(3);
    let mut dense = scattered::Scattered::new(4);
    let mut sparse = scattered::Scattered::new(400);
    for vector in [&mut dense, &mut sparse] {
        vector
            .add(slot::Row::from_slot(1), 1.0, scattered::Mode::Sparse)
            .unwrap();
        vector.add(nan, f64::NAN, scattered::Mode::Sparse).unwrap();
        vector.tidy();
    }

    for vector in [&dense, &sparse] {
        assert_eq!(vector.count(), 2);
        assert!(vector.value(nan).unwrap().is_nan());
    }
}

// A dense scan over many words of slots, the last one partially filled, keeps what a sorted pattern
// keeps in the same order, with a NaN and without the values that cancelled or fell under the
// zero tolerance, and leaves the dropped slots zero and outside the pattern.
#[test]
fn a_dense_scan_over_many_words_keeps_what_the_sorted_pattern_keeps() {
    let size = 203_u32;
    let value = |slot: u32| match slot % 11 {
        0 => 1e-16,
        1 => -0.0,
        2 if slot.is_multiple_of(3) => f64::NAN,
        3 => -f64::from(slot),
        _ => f64::from(slot) + 0.5,
    };
    let slots: Vec<u32> = (0..size).rev().filter(|slot| slot % 7 != 4).collect();
    let mut dense = scattered::Scattered::new(size);
    let mut sparse = scattered::Scattered::new(size * 64);
    let mut lost = scattered::Scattered::new(size);
    for &slot in &slots {
        let key = slot::Row::from_slot(slot);
        dense
            .add(key, value(slot), scattered::Mode::Sparse)
            .unwrap();
        sparse
            .add(key, value(slot), scattered::Mode::Sparse)
            .unwrap();
        lost.add(key, value(slot), scattered::Mode::Dense).unwrap();
    }
    for vector in [&mut dense, &mut sparse, &mut lost] {
        vector.tidy();
    }

    let bits = |vector: &scattered::Scattered<slot::Row>| {
        vector
            .entries()
            .map(|(key, value)| (key, value.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&dense), bits(&sparse));
    assert_eq!(bits(&lost), bits(&sparse));
    let kept: Vec<u32> = (0..size)
        .filter(|slot| {
            slots.contains(slot) && (value(*slot).abs() >= 1e-14 || value(*slot).is_nan())
        })
        .collect();
    assert_eq!(
        dense
            .keys()
            .map(|key| key.slot() as u32)
            .collect::<Vec<_>>(),
        kept
    );
    for slot in 0..size {
        let key = slot::Row::from_slot(slot);
        if !kept.contains(&slot) {
            assert_eq!(dense.value(key).unwrap().to_bits(), 0.0_f64.to_bits());
            assert_eq!(lost.value(key).unwrap().to_bits(), 0.0_f64.to_bits());
        }
    }
    dense
        .add(slot::Row::from_slot(1), 2.0, scattered::Mode::Sparse)
        .unwrap();
    assert_eq!(dense.count(), kept.len() + 1);
}

// A tracked pattern ordered by a pass over its members' words, one ordered by a sort (the same
// slots among many more) and an untracked one rebuilt by a scan keep the same entries in the
// same order, and afterwards each holds as members exactly the slots it kept.
#[test]
fn the_members_pass_the_sort_and_the_scan_tidy_alike() {
    let size = 203_u32;
    let value = |slot: u32| match slot % 5 {
        0 => 1e-15,
        1 => -0.0,
        _ => f64::from(slot) - 100.5,
    };
    let slots: Vec<u32> = (0..size).rev().filter(|slot| slot % 3 != 1).collect();
    let mut walked = scattered::Scattered::new(size);
    let mut sorted = scattered::Scattered::new(size * 512);
    let mut scanned = scattered::Scattered::new(size);
    for &slot in &slots {
        let key = slot::Row::from_slot(slot);
        walked
            .add(key, value(slot), scattered::Mode::Sparse)
            .unwrap();
        sorted
            .add(key, value(slot), scattered::Mode::Sparse)
            .unwrap();
        scanned
            .add(key, value(slot), scattered::Mode::Dense)
            .unwrap();
    }
    for vector in [&mut walked, &mut sorted, &mut scanned] {
        vector.tidy();
    }

    let bits = |vector: &scattered::Scattered<slot::Row>| {
        vector
            .entries()
            .map(|(key, value)| (key, value.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&walked), bits(&sorted));
    assert_eq!(bits(&scanned), bits(&sorted));
    for vector in [&mut walked, &mut sorted, &mut scanned] {
        let before = vector.count();
        for slot in 0..size {
            vector
                .add(slot::Row::from_slot(slot), 0.0, scattered::Mode::Sparse)
                .unwrap();
        }
        assert_eq!(vector.count(), size as usize);
        assert!(before < vector.count());
        vector.tidy();
        assert_eq!(vector.count(), before);
    }
}

#[test]
fn add_marked_reports_only_first_insertion_and_accumulates_deltas() {
    let key = slot::Row::from_slot(2);
    let other = slot::Row::from_slot(5);
    let mut vector = scattered::Scattered::new(8);

    assert!(vector.add_marked(key, 1.5).unwrap());
    assert!(!vector.add_marked(key, 2.5).unwrap());
    assert!(vector.add_marked(other, -3.0).unwrap());
    assert!(!vector.add_marked(other, 0.0).unwrap());
    assert_eq!(vector.count(), 2);
    assert_eq!(vector.value(key), Some(4.0));
    assert_eq!(vector.value(other), Some(-3.0));

    vector.clear();
    assert!(vector.add_marked(key, 1.0).unwrap());
}

#[test]
fn push_ordered_matches_add_and_tidy_across_zeros_and_nans() {
    let entries = [
        (0_u32, 3.5),
        (2, 0.0),
        (5, 1e-16),
        (7, -0.0),
        (63, f64::NAN),
        (64, -4.25),
        (129, 1e-14),
    ];
    let mut ordered = scattered::Scattered::new(140);
    let mut via_add = scattered::Scattered::new(140);

    for &(slot, value) in &entries {
        let key = slot::Row::from_slot(slot);
        ordered.push_ordered(key, value).unwrap();
        via_add.add(key, value, scattered::Mode::Sparse).unwrap();
    }
    via_add.tidy();

    let to_bits = |vec: &scattered::Scattered<slot::Row>| {
        vec.entries()
            .map(|(k, v)| (k, v.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(to_bits(&ordered), to_bits(&via_add));
    assert_eq!(ordered.count(), 4);

    ordered.clear();
    assert_eq!(ordered.count(), 0);
    for &(slot, _) in &entries {
        let key = slot::Row::from_slot(slot);
        assert_eq!(ordered.value(key), Some(0.0));
        ordered.push_ordered(key, 1.0).unwrap();
    }
    assert_eq!(ordered.count(), entries.len());
}

#[test]
fn dense_tracked_tidy_matches_sparse_on_partial_cancellations_and_nans() {
    let mut dense = scattered::Scattered::new(130);
    let mut sparse = scattered::Scattered::new(10_000);
    let ops = [
        (3_u32, 1.0),
        (10, 2.5),
        (63, -3.0),
        (64, 4.0),
        (65, f64::NAN),
        (128, 1e-15),
        (3, -1.0),
        (70, 5.0),
        (80, 6.0),
        (90, 7.0),
        (100, 8.0),
        (110, 9.0),
        (120, 10.0),
    ];
    for &(slot, value) in &ops {
        let key = slot::Row::from_slot(slot);
        dense.add(key, value, scattered::Mode::Sparse).unwrap();
        sparse.add(key, value, scattered::Mode::Sparse).unwrap();
    }
    dense.tidy();
    sparse.tidy();

    let to_bits = |vec: &scattered::Scattered<slot::Row>| {
        vec.entries()
            .map(|(k, v)| (k, v.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(to_bits(&dense), to_bits(&sparse));
    dense.clear();
    for slot in 0..130_u32 {
        assert_eq!(dense.value(slot::Row::from_slot(slot)), Some(0.0));
    }
}

#[test]
fn lost_tidy_skips_zero_chunks_clears_stale_bits_and_tracks_pattern() {
    let size = 260_u32;
    let mut lost = scattered::Scattered::new(size);
    let mut exact = scattered::Scattered::new(size * 64);
    assert_eq!(lost.pattern(), scattered::Pattern::Tidy);

    // Populate chunk 0 and chunk 2, leaving chunk 1 and chunk 3 all +0.0.
    // Mark a stale bit in chunk 1 via add_sparse + take before switching to Lost.
    let stale = slot::Row::from_slot(70);
    lost.add(stale, 3.0, scattered::Mode::Sparse).unwrap();
    assert_eq!(lost.pattern(), scattered::Pattern::Dirty);
    assert_eq!(lost.take(stale).unwrap(), 3.0);
    assert_eq!(lost.pattern(), scattered::Pattern::Dirty);

    let entries = [
        (0_u32, -0.0),
        (3, 1e-15),
        (5, 2.5),
        (63, f64::NAN),
        (130, -4.0),
        (135, -0.0),
        (191, 1e-16),
    ];
    for &(slot, value) in &entries {
        let key = slot::Row::from_slot(slot);
        lost.add(key, value, scattered::Mode::Dense).unwrap();
        exact.add(key, value, scattered::Mode::Sparse).unwrap();
    }
    assert_eq!(lost.tracking(), scattered::Index::Lost);
    assert_eq!(lost.pattern(), scattered::Pattern::Dirty);

    lost.tidy();
    exact.tidy();
    assert_eq!(lost.tracking(), scattered::Index::Exact);
    assert_eq!(lost.pattern(), scattered::Pattern::Tidy);

    let to_bits = |vec: &scattered::Scattered<slot::Row>| {
        vec.entries()
            .map(|(k, v)| (k, v.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(to_bits(&lost), to_bits(&exact));
    for slot in [0_u32, 3, 70, 135, 191] {
        assert_eq!(
            lost.value(slot::Row::from_slot(slot)).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
    }

    // Re-adding into a tidied vector marks it dirty again; clear and push_ordered stay tidy.
    let _ = lost.values_mut();
    assert_eq!(lost.pattern(), scattered::Pattern::Dirty);
    lost.clear();
    assert_eq!(lost.pattern(), scattered::Pattern::Tidy);
    lost.push_ordered(slot::Row::from_slot(2), 1.5).unwrap();
    lost.push_ordered(slot::Row::from_slot(4), 1e-16).unwrap();
    assert_eq!(lost.pattern(), scattered::Pattern::Tidy);
}

#[test]
fn lost_tidy_eight_slot_subchunks_match_sparse_across_boundaries_and_tails() {
    let size = 133_u32;
    let mut lost = scattered::Scattered::new(size);
    let mut exact = scattered::Scattered::new(size * 64);

    // Exercise 8-slot sub-chunk boundaries (7, 8, 63, 64, 71, 72) and partial tail (< 8 slots),
    // leaving adjacent 8-slot sub-chunks untouched +0.0.
    let entries = [
        (0_u32, -0.0),
        (7, 4.5),
        (8, 1e-15),
        (63, f64::NAN),
        (64, -2.0),
        (71, -0.0),
        (72, 3.25),
        (128, 1e-16),
        (131, -7.5),
    ];
    for &(slot, value) in &entries {
        let key = slot::Row::from_slot(slot);
        lost.add(key, value, scattered::Mode::Dense).unwrap();
        exact.add(key, value, scattered::Mode::Sparse).unwrap();
    }
    lost.tidy();
    exact.tidy();

    let to_bits = |vec: &scattered::Scattered<slot::Row>| {
        vec.entries()
            .map(|(k, v)| (k, v.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(to_bits(&lost), to_bits(&exact));
    for slot in 0..size {
        if !exact.keys_slice().contains(&slot::Row::from_slot(slot)) {
            assert_eq!(
                lost.value(slot::Row::from_slot(slot)).unwrap().to_bits(),
                0.0_f64.to_bits()
            );
        }
    }
}

#[test]
fn copy_entries_into_matches_entries_and_replaces_prior_buffer() {
    let mut vec = scattered::Scattered::new(16);
    vec.add(slot::Row::from_slot(9), -3.5, scattered::Mode::Sparse)
        .unwrap();
    vec.add(slot::Row::from_slot(2), 1.25, scattered::Mode::Sparse)
        .unwrap();
    vec.add(slot::Row::from_slot(5), f64::NAN, scattered::Mode::Sparse)
        .unwrap();
    vec.tidy();

    let mut out = vec![(slot::Row::from_slot(15), 99.0)];
    vec.copy_entries_into(&mut out).unwrap();

    let expected: Vec<_> = vec.entries().map(|(k, v)| (k, v.to_bits())).collect();
    let actual: Vec<_> = out.iter().map(|&(k, v)| (k, v.to_bits())).collect();
    assert_eq!(actual, expected);

    vec.clear();
    vec.copy_entries_into(&mut out).unwrap();
    assert!(out.is_empty());
}

#[test]
fn tidy_dense_matches_tidy_across_listed_lost_and_nan() {
    for (size, stride) in [(137_u32, 4_u32), (137_u32, 1_u32), (4105_u32, 1_u32)] {
        let mut dense = scattered::Scattered::new(size);
        let mut reference = scattered::Scattered::new(size);
        for slot in 0..size {
            let key = slot::Row::from_slot(slot);
            let value = if slot % stride != 0 {
                0.0
            } else {
                match slot % 19 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-16,
                    3 => -1e-16,
                    4 => f64::NAN,
                    5 => 1.5,
                    _ => -2.25 + f64::from(slot % 7),
                }
            };
            if value.to_bits() != 0 {
                dense.add(key, value, scattered::Mode::Dense).unwrap();
                reference.add(key, value, scattered::Mode::Dense).unwrap();
            }
        }
        dense.tidy_dense();
        reference.tidy();

        assert_eq!(dense.count(), reference.count());
        assert_eq!(dense.pattern(), scattered::Pattern::Tidy);
        if stride == 4 {
            assert_eq!(dense.tracking(), scattered::Index::Listed);
            assert_eq!(dense.keys_slice(), reference.keys_slice());
        } else {
            assert_eq!(dense.tracking(), scattered::Index::Lost);
            assert!(dense.is_dense_tidy());
        }
        for slot in 0..size {
            let key = slot::Row::from_slot(slot);
            assert_eq!(
                dense.value(key).unwrap().to_bits(),
                reference.value(key).unwrap().to_bits(),
                "size={size} stride={stride} slot={slot}"
            );
        }

        dense.clear();
        assert_eq!(dense.count(), 0);
        assert_eq!(dense.tracking(), scattered::Index::Exact);
        assert!(dense.values().iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn tidy_dense_clears_prior_sparse_members_before_listed_and_clear() {
    let mut vec = scattered::Scattered::new(128);
    let dropped = slot::Row::from_slot(11);
    let kept = slot::Row::from_slot(25);
    vec.add_sparse(dropped, 1.0).unwrap();
    vec.add_sparse(kept, 2.0).unwrap();

    // Cancel `dropped` via dense write, then `tidy_dense` into `Index::Listed`.
    vec.add(dropped, -1.0, scattered::Mode::Dense).unwrap();
    vec.tidy_dense();
    assert_eq!(vec.tracking(), scattered::Index::Listed);
    assert_eq!(vec.keys_slice(), &[kept]);

    // Clearing must leave no stale bitmap bits for `dropped`, so a later sparse write indexes it.
    vec.clear();
    vec.add_sparse(dropped, 3.5).unwrap();
    assert_eq!(vec.count(), 1);
    assert_eq!(vec.entries().collect::<Vec<_>>(), vec![(dropped, 3.5)]);
}

#[test]
fn sparse_mutators_after_listed_tidy_dense_avoid_duplicate_keys() {
    let k0 = slot::Row::from_slot(4);
    let k1 = slot::Row::from_slot(19);
    let k2 = slot::Row::from_slot(40);
    let make_listed = || {
        let mut vec = scattered::Scattered::new(128);
        vec.add(k0, 1.5, scattered::Mode::Dense).unwrap();
        vec.add(k1, -2.5, scattered::Mode::Dense).unwrap();
        vec.tidy_dense();
        assert_eq!(vec.tracking(), scattered::Index::Listed);
        vec
    };

    let mut via_sparse = make_listed();
    via_sparse.add_sparse(k0, 0.5).unwrap();
    via_sparse.add_sparse(k2, 3.0).unwrap();
    assert_eq!(via_sparse.tracking(), scattered::Index::Exact);
    assert_eq!(via_sparse.count(), 3);
    via_sparse.tidy();
    assert_eq!(
        via_sparse.entries().collect::<Vec<_>>(),
        vec![(k0, 2.0), (k1, -2.5), (k2, 3.0)]
    );

    let mut via_marked = make_listed();
    assert!(!via_marked.add_marked(k1, 1.0).unwrap());
    assert!(via_marked.add_marked(k2, 4.0).unwrap());
    assert_eq!(via_marked.count(), 3);
    assert_eq!(via_marked.value(k1), Some(-1.5));

    let mut via_scaled = make_listed();
    via_scaled.add_sparse(k0, 1.0).unwrap();
    via_scaled.add_sparse(k2, -0.5).unwrap();
    assert_eq!(via_scaled.count(), 3);
    assert_eq!(via_scaled.value(k0), Some(2.5));
    assert_eq!(via_scaled.value(k2), Some(-0.5));

    let mut via_parts = make_listed();
    let (values, member, index) = via_parts.sparse_parts_mut();
    assert!(!member.insert(4));
    assert!(member.insert(40));
    index.push(k2);
    *values.get_mut(40).unwrap() += 7.0;
    assert_eq!(via_parts.count(), 3);
    assert_eq!(via_parts.value(k2), Some(7.0));
}

#[test]
fn load_for_mode_and_mark_zeroed_preserve_values_and_state() {
    let mut source = scattered::Scattered::new(40);
    for (slot, val) in [(3_u32, 1.5), (17, -2.25), (39, 4.0)] {
        source
            .add(slot::Row::from_slot(slot), val, scattered::Mode::Sparse)
            .unwrap();
    }

    let mut sparse = scattered::Scattered::new(40);
    sparse
        .load_for_mode(&source, scattered::Mode::Sparse)
        .unwrap();
    assert_eq!(sparse.tracking(), scattered::Index::Exact);
    assert_eq!(sparse.count(), 3);
    assert_eq!(sparse.value(slot::Row::from_slot(17)), Some(-2.25));

    let mut dense = scattered::Scattered::new(40);
    dense
        .load_for_mode(&source, scattered::Mode::Dense)
        .unwrap();
    assert_eq!(dense.tracking(), scattered::Index::Lost);
    assert_eq!(dense.value(slot::Row::from_slot(3)), Some(1.5));
    assert_eq!(dense.value(slot::Row::from_slot(39)), Some(4.0));

    // Manually zero values (mirroring an exhaustive dense U sweep) and mark zeroed.
    dense.values_mut().fill(0.0);
    dense.mark_zeroed();
    assert_eq!(dense.tracking(), scattered::Index::Exact);
    assert_eq!(dense.pattern(), scattered::Pattern::Tidy);
    assert_eq!(dense.count(), 0);
    dense.add_sparse(slot::Row::from_slot(5), 9.0).unwrap();
    assert_eq!(
        dense.entries().collect::<Vec<_>>(),
        vec![(slot::Row::from_slot(5), 9.0)]
    );
}

#[test]
fn listed_rebuilds_and_sort_listed_handle_full_chunks_tails_and_dense_fallback() {
    // All-8 nonzero chunk (0xFF mask) plus tail remainder, sparse enough to stay Listed.
    let mut vec = scattered::Scattered::new(128);
    for slot in (8_u32..16).chain([125_u32, 127]) {
        let key = slot::Row::from_slot(slot);
        vec.add(key, f64::from(slot) + 0.5, scattered::Mode::Dense)
            .unwrap();
    }
    vec.rebuild_listed_from_tidy_dense();
    assert_eq!(vec.tracking(), scattered::Index::Listed);
    assert_eq!(vec.count(), 10);
    assert_eq!(
        vec.keys_slice(),
        &[8_u32, 9, 10, 11, 12, 13, 14, 15, 125, 127].map(slot::Row::from_slot)
    );

    // Sub-tolerance noise is zeroed by tidy_listed_from_dense while full chunks are kept.
    let mut dirty = scattered::Scattered::new(128);
    for slot in 0_u32..8 {
        dirty
            .add(slot::Row::from_slot(slot), 2.0, scattered::Mode::Dense)
            .unwrap();
    }
    dirty
        .add(slot::Row::from_slot(20), 1e-16, scattered::Mode::Dense)
        .unwrap();
    dirty
        .add(slot::Row::from_slot(126), -3.0, scattered::Mode::Dense)
        .unwrap();
    dirty.tidy_listed_from_dense();
    assert_eq!(dirty.tracking(), scattered::Index::Listed);
    assert_eq!(dirty.count(), 9);
    assert_eq!(dirty.value(slot::Row::from_slot(20)), Some(0.0));
    assert_eq!(dirty.value(slot::Row::from_slot(126)), Some(-3.0));

    // Dense rebuild always populates sorted Listed keys without touching the bitmap.
    let mut heavy = scattered::Scattered::new(64);
    for slot in 0_u32..48 {
        heavy
            .add(slot::Row::from_slot(slot), 1.0, scattered::Mode::Dense)
            .unwrap();
    }
    heavy.rebuild_listed_from_tidy_dense();
    assert_eq!(heavy.tracking(), scattered::Index::Listed);
    assert_eq!(heavy.count(), 48);
    assert_eq!(heavy.keys_slice().len(), 48);

    // sort_listed sorts out-of-order listed keys without touching the bitmap.
    let mut unsorted = scattered::Scattered::new(64);
    {
        let (values, keys) = unsorted.listed_parts_mut();
        for (slot, val) in [(30_u32, 3.0), (5, 1.0), (12, 2.0)] {
            *values.get_mut(slot as usize).unwrap() = val;
            keys.push(slot::Row::from_slot(slot));
        }
    }
    unsorted.sort_listed();
    assert_eq!(unsorted.tracking(), scattered::Index::Listed);
    assert_eq!(
        unsorted.entries().collect::<Vec<_>>(),
        vec![
            (slot::Row::from_slot(5), 1.0),
            (slot::Row::from_slot(12), 2.0),
            (slot::Row::from_slot(30), 3.0),
        ]
    );
}

#[test]
fn hierarchical_sort_listed_and_tidy_match_sort_across_scaling_ladder() {
    for size in [64_u32, 512, 4_096, 16_384, 200_000] {
        for k in [0_usize, 1, 32, 33, 63, 64, 65, 256, 4_000] {
            if k > size as usize {
                continue;
            }
            let stride = (size as usize / k.max(1)).max(1);
            let mut slots = Vec::with_capacity(k);
            for i in 0..k {
                let s = ((i * stride + (i & 3) * 7) % size as usize) as u32;
                if !slots.contains(&s) {
                    slots.push(s);
                }
            }

            // 1) sort_listed continuity & repeated reuse cleanly zeroing member + sort_summary.
            let mut vec_listed = scattered::Scattered::new(size);
            {
                let (values, keys) = vec_listed.listed_parts_mut();
                for &s in slots.iter().rev() {
                    *values.get_mut(s as usize).unwrap() = f64::from(s) + 1.0;
                    keys.push(slot::Row::from_slot(s));
                }
            }
            vec_listed.sort_listed();
            let mut expected_slots = slots.clone();
            expected_slots.sort_unstable();
            let got_listed: Vec<u32> = vec_listed
                .keys()
                .map(|row| u32::try_from(row.slot()).unwrap())
                .collect();
            assert_eq!(got_listed, expected_slots, "sort_listed size={size} k={k}");
            assert!(vec_listed.member.words_slice().iter().all(|&w| w == 0));
            assert!(vec_listed.sort_summary.iter().all(|&w| w == 0));

            // 2) tidy (Exact) continuity with cancelled entries and NaN preservation.
            let mut vec_exact = scattered::Scattered::new(size);
            let mut expected_entries = Vec::new();
            for (pos, &s) in slots.iter().rev().enumerate() {
                let v = match pos % 7 {
                    0 => 1e-16,
                    1 => f64::NAN,
                    _ => f64::from(s) + 2.5,
                };
                vec_exact
                    .add(slot::Row::from_slot(s), v, scattered::Mode::Sparse)
                    .unwrap();
                if v.abs() >= 1e-14 || v.is_nan() {
                    expected_entries.push((s, v.to_bits()));
                }
            }
            expected_entries.sort_unstable_by_key(|&(s, _)| s);
            vec_exact.tidy();
            let got_entries: Vec<(u32, u64)> = vec_exact
                .entries()
                .map(|(row, v)| (u32::try_from(row.slot()).unwrap(), v.to_bits()))
                .collect();
            assert_eq!(got_entries, expected_entries, "tidy size={size} k={k}");
            assert!(vec_exact.sort_summary.iter().all(|&w| w == 0));
        }
    }
}

#[test]
fn hierarchical_fallbacks_populated_member_duplicates_and_clone_partial_eq() {
    // 1) k > 64 with s_words > 2 * k exercises the sort fallback for both sort_listed and tidy.
    let big_size = 1_000_000_u32;
    let k = 65_usize;
    let mut big_listed = scattered::Scattered::new(big_size);
    let mut big_exact = scattered::Scattered::new(big_size);
    let mut big_slots = Vec::with_capacity(k);
    for i in 0..k {
        let s = u32::try_from(i * 15_000).unwrap();
        big_slots.push(s);
    }
    {
        let (values, keys) = big_listed.listed_parts_mut();
        for &s in big_slots.iter().rev() {
            *values.get_mut(s as usize).unwrap() = f64::from(s) + 1.0;
            keys.push(slot::Row::from_slot(s));
        }
    }
    big_listed.sort_listed();
    assert_eq!(
        big_listed
            .keys()
            .map(|r| u32::try_from(r.slot()).unwrap())
            .collect::<Vec<_>>(),
        big_slots
    );
    for &s in big_slots.iter().rev() {
        big_exact
            .add(slot::Row::from_slot(s), 3.0, scattered::Mode::Sparse)
            .unwrap();
    }
    big_exact.tidy();
    assert_eq!(
        big_exact
            .keys()
            .map(|r| u32::try_from(r.slot()).unwrap())
            .collect::<Vec<_>>(),
        big_slots
    );

    // 2) sort_listed with MemberBitmap::Populated falls back safely without clearing member bits.
    let mut pop_vec = scattered::Scattered::new(200_000);
    for i in 0_u32..70 {
        pop_vec
            .add(
                slot::Row::from_slot(i * 2_000),
                1.0,
                scattered::Mode::Sparse,
            )
            .unwrap();
    }
    assert_eq!(pop_vec.member_state, scattered::MemberBitmap::Populated);
    pop_vec.sort_listed();
    assert!(pop_vec.member.contains(0));
    assert!(pop_vec.sort_summary.iter().all(|&w| w == 0));

    // 3) Defensive ok = false fallback on duplicate key in listed_parts_mut cleans up member + summary.
    let mut dup_vec = scattered::Scattered::new(16_384);
    {
        let (values, keys) = dup_vec.listed_parts_mut();
        for i in (0_u32..70).rev() {
            let s = i * 200;
            *values.get_mut(s as usize).unwrap() = 2.0;
            keys.push(slot::Row::from_slot(s));
        }
        keys.push(slot::Row::from_slot(400));
    }
    dup_vec.sort_listed();
    assert!(dup_vec.member.words_slice().iter().all(|&w| w == 0));
    assert!(dup_vec.sort_summary.iter().all(|&w| w == 0));
    assert_eq!(dup_vec.count(), 71);

    // 4) Clone, PartialEq, and resize stay consistent around hierarchical operations.
    let mut a = scattered::Scattered::new(20_000);
    let mut b = scattered::Scattered::new(20_000);
    for i in 0_u32..70 {
        let s = i * 250;
        a.add(slot::Row::from_slot(s), 1.0, scattered::Mode::Sparse)
            .unwrap();
        b.add(slot::Row::from_slot(s), 1.0, scattered::Mode::Sparse)
            .unwrap();
    }
    a.tidy();
    let a_clone = a.clone();
    b.sort_listed();
    b.tidy();
    assert_eq!(a, a_clone);
    a.resize(30_000);
    a.add(slot::Row::from_slot(25_000), 4.0, scattered::Mode::Sparse)
        .unwrap();
    a.tidy();
    assert_eq!(a.count(), 1);
    assert!(a.sort_summary.iter().all(|&w| w == 0));
}

#[test]
fn load_sorted_column_for_mode_matches_add_tidy_and_load_for_mode() {
    let rows = 20_u32;
    let keys = [
        slot::Row::from_slot(1),
        slot::Row::from_slot(4),
        slot::Row::from_slot(9),
        slot::Row::from_slot(12),
        slot::Row::from_slot(18),
    ];
    let values = [2.5, -0.0, 1e-16, -3.0, f64::NAN];

    for mode in [scattered::Mode::Sparse, scattered::Mode::Dense] {
        let mut via_rhs = scattered::Scattered::new(rows);
        for (&k, &v) in keys.iter().zip(&values) {
            via_rhs.add(k, v, scattered::Mode::Sparse).unwrap();
        }
        via_rhs.tidy();
        let mut expected = scattered::Scattered::new(rows);
        expected.load_for_mode(&via_rhs, mode).unwrap();

        let mut direct = scattered::Scattered::new(rows);
        direct
            .load_sorted_column_for_mode(scattered::SortedColumn::Slice(&keys, &values), mode)
            .unwrap();

        assert_eq!(direct.tracking(), expected.tracking());
        assert_eq!(
            direct
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(direct.keys_slice(), expected.keys_slice());
        if mode == scattered::Mode::Sparse {
            assert_eq!(direct.pattern(), scattered::Pattern::Tidy);
            assert_eq!(direct.member_state, scattered::MemberBitmap::Populated);
        }

        // Single-entry logical variant (-1.0) matches as well.
        let single_key = slot::Row::from_slot(7);
        let mut via_single_rhs = scattered::Scattered::new(rows);
        via_single_rhs
            .add(single_key, -1.0, scattered::Mode::Sparse)
            .unwrap();
        via_single_rhs.tidy();
        let mut expected_single = scattered::Scattered::new(rows);
        expected_single
            .load_for_mode(&via_single_rhs, mode)
            .unwrap();

        let mut direct_single = scattered::Scattered::new(rows);
        direct_single
            .load_sorted_column_for_mode(scattered::SortedColumn::Single(single_key, -1.0), mode)
            .unwrap();

        assert_eq!(direct_single.tracking(), expected_single.tracking());
        assert_eq!(
            direct_single
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_single
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(direct_single.keys_slice(), expected_single.keys_slice());
    }
}

#[test]
fn extract_tidy_entries_into_matches_tidy_without_touching_member_or_index() {
    for size in [5_u32, 8, 13, 19] {
        let mut direct = scattered::Scattered::<slot::Row>::new(size);
        let mut ref_vec = scattered::Scattered::<slot::Row>::new(size);
        direct.set_lost();
        ref_vec.set_lost();
        for slot in 0..size {
            let v = match slot % 5 {
                0 => 0.0,
                1 => -0.0,
                2 => 1e-16,
                3 => f64::from(slot) + 1.5,
                _ => -f64::from(slot) - 0.25,
            };
            *direct.values_mut().get_mut(slot as usize).unwrap() = v;
            *ref_vec.values_mut().get_mut(slot as usize).unwrap() = v;
        }
        if size >= 12 {
            *direct.values_mut().get_mut(11).unwrap() = f64::NAN;
            *ref_vec.values_mut().get_mut(11).unwrap() = f64::NAN;
        }

        let mut direct_out = vec![(slot::Row::from_slot(0), 99.0)];
        direct.extract_tidy_entries_into(&mut direct_out);

        ref_vec.tidy();
        let mut expected_out = Vec::new();
        ref_vec.copy_entries_into(&mut expected_out).unwrap();

        assert_eq!(direct.tracking(), scattered::Index::Lost);
        assert_eq!(direct.member_state, scattered::MemberBitmap::Clear);
        assert!(direct.keys_slice().is_empty());
        assert!(direct.member.words_slice().iter().all(|&w| w == 0));

        assert_eq!(
            direct_out
                .iter()
                .map(|&(r, v)| (r, v.to_bits()))
                .collect::<Vec<_>>(),
            expected_out
                .iter()
                .map(|&(r, v)| (r, v.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            direct
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ref_vec
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn flat_tidy_matches_sort_reference_across_word_boundaries_and_overflow() {
    type Case = (u32, Vec<(u32, f64)>, usize);
    let at_zero = policy::ZERO;
    let below_zero = f64::from_bits(policy::ZERO.to_bits() - 1);
    let mut cases: Vec<Case> = Vec::new();

    for size in [63_u32, 64, 65, 127, 128, 129] {
        let mut entries = Vec::new();
        for slot in [0_u32, 1, 31, 62, 63, 64, 65, 126, 127, 128] {
            if slot < size {
                let value = match slot % 6 {
                    0 => at_zero,
                    1 => below_zero,
                    2 => -at_zero,
                    3 => -0.0,
                    4 => f64::NAN,
                    _ => f64::from(slot) + 1.0,
                };
                entries.push((slot, value));
            }
        }
        cases.push((size, entries, 0));
    }

    // All entries dropped across a full 64-slot word, with kept entries after it.
    let mut dropped_word: Vec<(u32, f64)> = (0_u32..64).map(|s| (s, below_zero)).collect();
    dropped_word.push((64, at_zero));
    dropped_word.push((127, -below_zero));
    dropped_word.push((128, f64::NAN));
    cases.push((129, dropped_word, 0));

    // `index` shorter than the member count (forces the slice overflow restart path).
    let overflow_entries = vec![
        (0_u32, below_zero),
        (2, at_zero),
        (3, 3.5),
        (63, f64::NAN),
        (64, -at_zero),
        (128, -2.0),
    ];
    cases.push((129, overflow_entries, 1));

    // Also test a `rem`-word overflow where `index` fills up at the tail chunk.
    let tail_overflow = vec![(0_u32, 1.0), (64, 2.0), (128, 3.0)];
    cases.push((129, tail_overflow, 2));

    for (size, entries, truncate_index_to) in cases {
        let mut direct = scattered::Scattered::<slot::Row>::new(size);
        let mut expected = scattered::Scattered::<slot::Row>::new(size);
        for &(raw, value) in &entries {
            let key = slot::Row::from_slot(raw);
            direct.add(key, value, scattered::Mode::Sparse).unwrap();
            expected.add(key, value, scattered::Mode::Sparse).unwrap();
            if let Some(slot) = direct.values_mut().get_mut(raw as usize) {
                *slot = value;
            }
            if let Some(slot) = expected.values_mut().get_mut(raw as usize) {
                *slot = value;
            }
        }
        if truncate_index_to > 0 {
            direct.index.truncate(truncate_index_to);
        }
        let words = bitmap::Bitmap::words_for(size);
        assert!(
            words
                <= direct
                    .index
                    .len()
                    .saturating_mul(scattered::Scattered::<slot::Row>::FLAT_WORDS_PER_ENTRY)
        );

        direct.tidy();

        // Sort-based reference matching exact `tidy` semantics (keeps NaN and `|v| >= ZERO`,
        // zeroes dropped entries to `+0.0` and clears their member bits).
        expected.index.sort_unstable();
        expected.index.retain(|&key| {
            let Some(entry) = expected.value.get_mut(key.slot()) else {
                return false;
            };
            if entry.abs() < policy::ZERO {
                *entry = 0.0;
                expected
                    .member
                    .remove(scattered::Scattered::<slot::Row>::bit(key));
                false
            } else {
                true
            }
        });

        assert_eq!(
            direct.keys_slice(),
            expected.keys_slice(),
            "size={size} trunc={truncate_index_to}"
        );
        assert_eq!(
            direct.member.words_slice(),
            expected.member.words_slice(),
            "size={size} trunc={truncate_index_to}"
        );
        assert_eq!(
            direct
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "size={size} trunc={truncate_index_to}"
        );
    }
}

#[test]
fn dense_listing_matches_a_plain_scan_at_every_density() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = |below: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % below
    };
    let lengths = [
        0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 200, 4095, 4096, 4099, 5003,
    ];
    for (size, percent) in lengths
        .into_iter()
        .flat_map(|size| [0_u64, 3, 20, 50, 74, 76, 100].map(|percent| (size, percent)))
    {
        let raw: Vec<f64> = (0..size)
            .map(|_| match draw(100) < percent {
                false => 0.0,
                true => match draw(24) {
                    0 => policy::ZERO / 2.0,
                    1 => -0.0,
                    2 => f64::NAN,
                    3 => policy::ZERO,
                    4 => -policy::ZERO,
                    5 => f64::NEG_INFINITY,
                    n => n as f64 - 12.5,
                },
            })
            .collect();
        let is_kept = |v: f64| v.abs() >= policy::ZERO || v.is_nan();
        let tidied: Vec<u64> = raw
            .iter()
            .map(|&v| if is_kept(v) { v.to_bits() } else { 0 })
            .collect();
        let keys: Vec<slot::Var> = (0_u32..)
            .zip(&raw)
            .filter(|&(_, &v)| is_kept(v))
            .map(|(at, _)| slot::Var::from_slot(at))
            .collect();
        let written = || {
            let mut vector = scattered::Scattered::<slot::Var>::new(size);
            vector.values_mut().copy_from_slice(&raw);
            vector.set_lost();
            vector
        };
        let bits = |vector: &scattered::Scattered<slot::Var>| -> Vec<u64> {
            vector.values().iter().map(|v| v.to_bits()).collect()
        };

        let mut listed = written();
        listed.tidy_listed_from_dense();
        assert_eq!(bits(&listed), tidied, "{size} at {percent}%");
        assert_eq!(listed.keys_slice(), keys);
        assert_eq!(listed.tracking(), scattered::Index::Listed);

        listed.rebuild_listed_from_tidy_dense();
        assert_eq!(listed.keys_slice(), keys);

        let mut tidy = written();
        tidy.tidy_dense();
        assert_eq!(bits(&tidy), tidied, "{size} at {percent}%");
        assert_eq!(tidy.count(), keys.len());
        assert_eq!(tidy.pattern(), scattered::Pattern::Tidy);
        if tidy.tracking() == scattered::Index::Listed {
            assert_eq!(tidy.keys_slice(), keys);
        } else {
            assert!(tidy.keys_slice().is_empty());
            assert!(keys.len() * 4 >= raw.len());
        }
        if raw.len() < 4096 {
            let sparse = keys.is_empty() || keys.len() < raw.len() * 3 / 4;
            assert_eq!(tidy.tracking() == scattered::Index::Listed, sparse);
        }
    }
}
