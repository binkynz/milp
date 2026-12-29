#![expect(
    clippy::disallowed_methods,
    reason = "bit-exact IEEE-754 test assertions"
)]

use std::collections::BTreeSet;

use milp_core::InvariantError;
use milp_core::clock::Work;
use milp_core::coord::{
    BlockCol, BlockRow, ColMap, CutId, CutRow, FamilyId, LpCol, LpRow, NodeId, ObjectiveId,
    OrigCol, OrigRow, PresolvedCol, PresolvedRow, RowMap, RuleId, SpaceMap, WorkerId,
};
use milp_core::domain::{self, BoundSide, Endpoint, Interval, ObjSense, RelSense, VarKind};
use milp_core::index::{
    BitSet, CapacityError, DimensionError, IndexVec, TableKind, Worklist, define_index_id,
};
use milp_core::invariant::{self, Origin};
use milp_core::pacing::{
    DEFAULT_CALL_SLICE_SHARE, DEFAULT_LP_WORK_SHARE, GapState, LaunchDecision, RuleAllowance,
    RuleHistory, RulePacingPolicy, SearchContext, TrialStats,
};
use milp_core::rng::DeterministicRng;
use milp_core::sparse::{self, Lines, Matrix, Scattered};
use milp_core::units::{
    FiniteF64, FloatRangeError, GeOneF64, NotFiniteError, OpenUnitF64, PerMille, PositiveFiniteF64,
    Ppm, ScaledRatio, UnitHalfOpenF64,
};
use milp_core::util::{
    FnvHasher, f64_to_u64_saturating, i64_to_f64, saturating_u64, set_bits, sort_by_score_desc,
    split_u64, u16_to_usize, u32_to_usize, u64_to_f64, usize_to_u64,
};
use proptest::prelude::*;

define_index_id! {
    struct TestSlot;
}

#[test]
fn invariant_error_is_copy_compact_and_tracks_origin() {
    let err = InvariantError::new(Origin::Core, "broken");
    let copied = err;
    assert_eq!(err, copied);
    assert_eq!(copied.origin(), Origin::Core);
    assert_eq!(copied.message(), "broken");
    assert_eq!(
        copied.to_string(),
        "internal invariant broken (core): broken"
    );
    assert_eq!(size_of::<invariant::Error>(), 3 * size_of::<usize>());

    let origins = [
        Origin::Exact,
        Origin::Core,
        Origin::Simplex,
        Origin::Format,
        Origin::Model,
        Origin::Search,
        Origin::Cert,
    ];
    let labels: BTreeSet<&str> = origins.into_iter().map(Origin::as_str).collect();
    assert_eq!(labels.len(), origins.len());
}

#[test]
fn units_scale_without_overflow_and_order_finites() {
    assert_eq!(PerMille::ONE.scale_u64(u64::MAX), u64::MAX);
    assert_eq!(PerMille::new(500).scale_u64(1_001), 500);
    assert_eq!(PerMille::new(500).scale_u64_ceil(1_001), 501);
    assert_eq!(PerMille::new(250).to_ppm(), Ppm::new(250_000));
    assert_eq!(Ppm::ONE.scale_u64(u64::MAX), u64::MAX);
    assert_eq!(Ppm::new(1).scale_u64_ceil(1), 1);

    assert_eq!(FiniteF64::new(f64::NAN), Err(NotFiniteError));
    assert_eq!(FiniteF64::new(f64::INFINITY), Err(NotFiniteError));
    assert_eq!(FiniteF64::new(f64::NEG_INFINITY), Err(NotFiniteError));

    let neg_zero = FiniteF64::new(-0.0).unwrap();
    let pos_zero = FiniteF64::new(0.0).unwrap();
    let one = FiniteF64::ONE;
    assert!(neg_zero < pos_zero);
    assert!(pos_zero < one);
    assert_eq!(neg_zero, neg_zero);

    let mut set = BTreeSet::new();
    set.insert(one);
    set.insert(pos_zero);
    set.insert(neg_zero);
    assert_eq!(set.len(), 3);

    assert_eq!(ScaledRatio::<1_000>::DENOM, PerMille::DENOM);
    assert_eq!(ScaledRatio::<100>::new(25).scale_u64(400), 100);
    assert!(PositiveFiniteF64::new(0.0).is_err());
    assert!(PositiveFiniteF64::new(-1.0).is_err());
    assert!(
        PositiveFiniteF64::new(2.5)
            .unwrap()
            .get()
            .total_cmp(&2.5)
            .is_eq()
    );
    assert!(OpenUnitF64::new(0.0).is_err());
    assert!(OpenUnitF64::new(1.0).is_err());
    assert!(
        OpenUnitF64::new(0.5)
            .unwrap()
            .as_positive()
            .get()
            .total_cmp(&0.5)
            .is_eq()
    );
    assert_eq!(
        UnitHalfOpenF64::new(-0.0),
        Err(FloatRangeError { range: "[+0, 1)" })
    );
    assert_eq!(UnitHalfOpenF64::new(0.0), Ok(UnitHalfOpenF64::ZERO));
    assert!(UnitHalfOpenF64::new(1.0).is_err());
    assert!(GeOneF64::new(0.99).is_err());
    assert_eq!(GeOneF64::new(1.0), Ok(GeOneF64::ONE));
    assert!(
        GeOneF64::new(3.0)
            .unwrap()
            .as_positive()
            .get()
            .total_cmp(&3.0)
            .is_eq()
    );
}

#[test]
fn index_vec_operations_are_checked() {
    let mut table: IndexVec<TestSlot, i32> = IndexVec::with_capacity(2);
    assert!(table.is_empty());
    let k0 = table.push(10).unwrap();
    table.push_discard(20).unwrap();
    let k1 = TestSlot::new(1);
    assert_eq!(k0.index(), 0);
    assert_eq!(k1.get(), 1);
    assert_eq!(table.get(k1), Some(&20));
    assert_eq!(table.get(TestSlot::new(9)), None);
    assert!(table.get_checked(TestSlot::new(9)).is_err());
    if let Some(v) = table.get_mut(k0) {
        *v = 11;
    }
    table.swap(k0, k1).unwrap();
    assert_eq!(table.as_slice(), &[20, 11]);
    assert!(table.swap(k0, TestSlot::new(5)).is_err());
    assert_eq!(table.pop(), Some((k1, 11)));
    assert_eq!(table.len(), 1);
    table.fill(3, 7);
    assert_eq!(table.keys().count(), 3);
    assert_eq!(table.iter().map(|(_, v)| *v).sum::<i32>(), 21);

    assert_eq!(table.try_fill(2, 9), Ok(()));
    assert_eq!(table.as_slice(), &[9, 9]);
    let built: IndexVec<TestSlot, i32> = IndexVec::try_constant(3, 5).unwrap();
    assert_eq!(built.as_slice(), &[5, 5, 5]);
    #[cfg(target_pointer_width = "64")]
    {
        let too_large = usize::try_from(u32::MAX).unwrap() + 1;
        assert_eq!(
            table.try_fill(too_large, 0),
            Err(CapacityError::u32_overflow(
                TableKind::IndexTable,
                too_large
            ))
        );
        assert_eq!(
            IndexVec::<TestSlot, i32>::try_constant(too_large, 0),
            Err(CapacityError::u32_overflow(
                TableKind::IndexTable,
                too_large
            ))
        );
        assert_eq!(table.as_slice(), &[9, 9]);
    }

    let mut a: IndexVec<TestSlot, f64> = IndexVec::try_from_iter([1.0, 2.0]).unwrap();
    let b: IndexVec<TestSlot, f64> = IndexVec::try_from_iter([3.0, 4.0]).unwrap();
    let c: IndexVec<TestSlot, f64> = IndexVec::try_from_iter([5.0]).unwrap();
    assert_eq!(a.axpy(2.0, &b), Ok(()));
    assert_eq!(a.as_slice(), &[7.0, 10.0]);
    assert_eq!(
        a.axpy(1.0, &c),
        Err(DimensionError {
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn coord_sizes_display_and_map_composition() {
    assert_eq!(size_of::<OrigCol>(), size_of::<u32>());
    assert_eq!(size_of::<PresolvedCol>(), size_of::<u32>());
    assert_eq!(size_of::<BlockCol>(), size_of::<u32>());
    assert_eq!(size_of::<LpCol>(), size_of::<u32>());
    assert_eq!(size_of::<OrigRow>(), size_of::<u32>());
    assert_eq!(size_of::<PresolvedRow>(), size_of::<u32>());
    assert_eq!(size_of::<BlockRow>(), size_of::<u32>());
    assert_eq!(size_of::<LpRow>(), size_of::<u32>());
    assert_eq!(size_of::<CutRow>(), size_of::<u32>());
    assert_eq!(size_of::<RuleId>(), size_of::<u32>());
    assert_eq!(size_of::<FamilyId>(), size_of::<u32>());
    assert_eq!(size_of::<ObjectiveId>(), size_of::<u32>());
    assert_eq!(size_of::<NodeId>(), size_of::<u64>());
    assert_eq!(size_of::<CutId>(), size_of::<u64>());
    assert_eq!(size_of::<WorkerId>(), size_of::<u16>());

    assert_eq!(ObjectiveId::new(3).to_string(), "obj#3");
    assert_eq!(NodeId::ROOT.to_string(), "node#0");
    assert_eq!(WorkerId::MAIN.to_string(), "worker#0");
    assert_eq!(CutId::new(7).to_string(), "cut#7");

    let mut orig_to_pre: SpaceMap<OrigCol, PresolvedCol> = ColMap::new();
    let c0 = orig_to_pre.push(Some(PresolvedCol::new(1))).unwrap();
    let c1 = orig_to_pre.push(None).unwrap();
    let c2 = orig_to_pre.push(Some(PresolvedCol::new(0))).unwrap();

    let mut pre_to_lp: ColMap<PresolvedCol, LpCol> = ColMap::new();
    pre_to_lp.push(Some(LpCol::new(4))).unwrap();
    pre_to_lp.push(Some(LpCol::new(2))).unwrap();

    let composed: ColMap<OrigCol, LpCol> = orig_to_pre.compose(&pre_to_lp);
    assert_eq!(composed.get(c0), Some(LpCol::new(2)));
    assert_eq!(composed.get(c1), None);
    assert_eq!(composed.get(c2), Some(LpCol::new(4)));

    let mut r_orig_to_pre: RowMap<OrigRow, PresolvedRow> = RowMap::new();
    let r0 = r_orig_to_pre.push(Some(PresolvedRow::new(0))).unwrap();
    let mut r_pre_to_lp: RowMap<PresolvedRow, LpRow> = RowMap::new();
    r_pre_to_lp.push(Some(LpRow::new(3))).unwrap();
    assert_eq!(
        r_orig_to_pre.compose(&r_pre_to_lp).get(r0),
        Some(LpRow::new(3))
    );
}

#[test]
fn domain_intervals_and_enums_behave_unambiguously() {
    assert_eq!(BoundSide::Lower.other(), BoundSide::Upper);
    assert_eq!(ObjSense::Minimize.sign(), 1);
    assert_eq!(ObjSense::Maximize.sign(), -1);
    assert_eq!(RelSense::Le.flipped(), RelSense::Ge);
    assert_eq!(RelSense::Eq.flipped(), RelSense::Eq);
    assert!(!VarKind::Continuous.is_integral());
    assert!(VarKind::Integer.is_integral());
    assert!(VarKind::Binary.is_integral());

    let free: Interval<i64> = Interval::unbounded();
    assert!(free.contains(&-999));
    assert!(!free.is_fixed());

    let pt = Interval::point(5_i64);
    assert!(pt.is_fixed());
    assert!(pt.contains(&5));
    assert!(!pt.contains(&4));

    assert_eq!(
        Interval::new(Endpoint::Finite(10), Endpoint::Finite(5)),
        Err(domain::Error::InvertedBounds)
    );

    let iv = Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).unwrap();
    assert_eq!(iv.tighten(BoundSide::Lower, Endpoint::Unbounded), Ok(iv));
    let narrowed = iv.tighten(BoundSide::Lower, Endpoint::Finite(4)).unwrap();
    assert_eq!(narrowed.lower(), &Endpoint::Finite(4));
    assert_eq!(narrowed.upper(), &Endpoint::Finite(10));
    assert_eq!(
        narrowed.tighten(BoundSide::Upper, Endpoint::Finite(3)),
        Err(domain::Error::EmptyIntersection)
    );

    let other = Interval::new(Endpoint::Finite(7), Endpoint::Finite(20)).unwrap();
    let inter = narrowed.intersect(&other).unwrap();
    assert_eq!(inter.lower(), &Endpoint::Finite(7));
    assert_eq!(inter.upper(), &Endpoint::Finite(10));

    let disjoint = Interval::new(Endpoint::Finite(11), Endpoint::Finite(12)).unwrap();
    assert_eq!(
        inter.intersect(&disjoint),
        Err(domain::Error::EmptyIntersection)
    );
    assert_eq!(
        Endpoint::Finite(10_i64).shift_i128(-3),
        Some(Endpoint::Finite(7))
    );
    assert_eq!(Endpoint::Unbounded.shift_i128(5), Some(Endpoint::Unbounded));
    assert_eq!(Endpoint::Finite(i64::MIN + 1).shift_i128(-1), None);
}

#[test]
fn rng_is_deterministic_and_splits_cleanly() {
    let mut a = DeterministicRng::from_context(42, 1, 2, WorkerId::MAIN);
    let mut b = DeterministicRng::from_context(42, 1, 2, WorkerId::MAIN);
    let mut c = DeterministicRng::from_context(42, 1, 2, WorkerId::new(1));
    assert_eq!(a.next_u64(), b.next_u64());
    assert_ne!(a.next_u64(), c.next_u64());

    let child = a.split();
    assert_ne!(a.state(), child.state());

    for _ in 0..64 {
        let f = a.next_f64();
        assert!((0.0..1.0).contains(&f));
        assert!(a.next_bounded(17) < 17);
    }

    let mut data = [0_u32, 1, 2, 3, 4, 5, 6, 7];
    a.shuffle(&mut data);
    let mut sorted = data;
    sorted.sort_unstable();
    assert_eq!(sorted, [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn pacing_enforces_roi_regime_and_cap_clamping() {
    assert!(
        (TrialStats {
            successes: 0,
            failures: 0,
        }
        .roi_factor()
        .get()
            - 5.0)
            .abs()
            < 1e-12
    );
    assert!(
        (TrialStats {
            successes: 0,
            failures: 3,
        }
        .roi_factor()
        .get()
            - 2.0)
            .abs()
            < 1e-12
    );
    assert_eq!(
        GapState::Open.regime_multiplier(),
        FiniteF64::new(2.0).unwrap()
    );
    assert_eq!(
        GapState::Finite(FiniteF64::new(0.25).unwrap()).regime_multiplier(),
        FiniteF64::new(2.0).unwrap()
    );
    assert_eq!(
        GapState::Finite(FiniteF64::new(0.10).unwrap()).regime_multiplier(),
        FiniteF64::ONE
    );
    assert_eq!(
        GapState::Finite(FiniteF64::ZERO).regime_multiplier(),
        FiniteF64::ZERO
    );
    assert_eq!(GapState::Closed.regime_multiplier(), FiniteF64::ZERO);

    let cap = Work::new(2_097_152);
    let res = RuleAllowance::compute(
        SearchContext {
            total_lp_work: Work::new(20_000_000),
            nodes_processed: 0,
            gap: GapState::Open,
        },
        RuleHistory {
            trials: TrialStats {
                successes: 0,
                failures: 1,
            },
            spent: cap,
            prior_cost: Work::new(100_000),
        },
        RulePacingPolicy {
            root_credit: Work::ZERO,
            min_useful_floor: Work::ZERO,
            per_call_cap: Some(cap),
            use_min_useful_floor: true,
            lp_work_share: DEFAULT_LP_WORK_SHARE,
            call_slice_share: DEFAULT_CALL_SLICE_SHARE,
        },
    );
    assert_eq!(res.min_useful, cap);
    assert_eq!(res.decision, LaunchDecision::Launch(cap));
    assert!(res.decision.can_launch());
    assert_eq!(res.decision.call_slice(), cap);

    let closed = RuleAllowance::compute(
        SearchContext {
            total_lp_work: Work::from_units(1_000),
            nodes_processed: 0,
            gap: GapState::Closed,
        },
        RuleHistory {
            trials: TrialStats {
                successes: 5,
                failures: 0,
            },
            spent: Work::ZERO,
            prior_cost: Work::ZERO,
        },
        RulePacingPolicy {
            root_credit: Work::from_units(100),
            min_useful_floor: Work::ZERO,
            per_call_cap: None,
            use_min_useful_floor: false,
            lp_work_share: DEFAULT_LP_WORK_SHARE,
            call_slice_share: DEFAULT_CALL_SLICE_SHARE,
        },
    );
    assert_eq!(closed.decision, LaunchDecision::Hold);
    assert!(!closed.decision.can_launch());
    assert_eq!(closed.allowance, Work::ZERO);
    assert_eq!(closed.decision.call_slice(), Work::ZERO);
}

#[test]
fn util_sort_is_deterministic() {
    let mut items = [(1_u32, 0.5_f64), (3, 1.0), (2, 1.0), (0, -0.0), (4, 0.0)];
    sort_by_score_desc(&mut items, |x| x.1, |x| x.0);
    assert_eq!(items.map(|x| x.0), [2, 3, 1, 4, 0]);
}

#[test]
fn util_conversions_are_exact() {
    assert_eq!(u16_to_usize(0), 0);
    assert_eq!(u16_to_usize(u16::MAX), usize::from(u16::MAX));
    assert_eq!(u32_to_usize(0), 0);
    assert_eq!(u32_to_usize(1), 1);
    assert_eq!(u32_to_usize(u32::MAX), usize::try_from(u32::MAX).unwrap());

    assert_eq!(usize_to_u64(0), 0);
    assert_eq!(usize_to_u64(1), 1);
    assert_eq!(usize_to_u64(usize::MAX), u64::try_from(usize::MAX).unwrap());

    assert_eq!(split_u64(0), (0, 0));
    assert_eq!(split_u64(0x1234_5678_9abc_def0), (0x1234_5678, 0x9abc_def0));
    assert_eq!(split_u64(u64::MAX), (u32::MAX, u32::MAX));

    assert_eq!(saturating_u64(0), 0);
    assert_eq!(saturating_u64(u128::from(u64::MAX)), u64::MAX);
    assert_eq!(saturating_u64(u128::from(u64::MAX) + 1), u64::MAX);
    assert_eq!(saturating_u64(u128::MAX), u64::MAX);

    assert_eq!(u64_to_f64(0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(u64_to_f64(1).to_bits(), 1.0_f64.to_bits());
    let two_pow_53 = 1_u64 << 53;
    assert_eq!(
        u64_to_f64(two_pow_53).to_bits(),
        (9_007_199_254_740_992.0_f64).to_bits()
    );
    assert!(u64_to_f64(u64::MAX).is_finite());
    assert!(u64_to_f64(u64::MAX) >= 1.844_674_407_370_955e19);

    assert_eq!(i64_to_f64(0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(i64_to_f64(-1).to_bits(), (-1.0_f64).to_bits());
    assert_eq!(
        i64_to_f64(1_i64 << 53).to_bits(),
        (9_007_199_254_740_992.0_f64).to_bits()
    );
    assert_eq!(
        i64_to_f64(-(1_i64 << 53)).to_bits(),
        (-9_007_199_254_740_992.0_f64).to_bits()
    );
    assert!(i64_to_f64(i64::MAX).is_finite());
    assert!(i64_to_f64(i64::MIN).is_finite());

    assert_eq!(Ppm::DENOM_NONZERO.get(), u64::from(Ppm::DENOM));
}

#[test]
fn util_f64_to_u64_saturating_handles_edges() {
    let two_pow_53 = 1_u64 << 53;
    assert_eq!(f64_to_u64_saturating(f64::NAN), 0);
    assert_eq!(f64_to_u64_saturating(f64::NEG_INFINITY), 0);
    assert_eq!(f64_to_u64_saturating(f64::INFINITY), u64::MAX);
    assert_eq!(f64_to_u64_saturating(-0.0), 0);
    assert_eq!(f64_to_u64_saturating(0.0), 0);
    assert_eq!(f64_to_u64_saturating(-1.0), 0);
    assert_eq!(f64_to_u64_saturating(f64::MIN_POSITIVE), 0);
    assert_eq!(f64_to_u64_saturating(f64::from_bits(1)), 0);
    assert_eq!(f64_to_u64_saturating(0.999), 0);
    assert_eq!(f64_to_u64_saturating(1.0), 1);
    assert_eq!(f64_to_u64_saturating(1.999), 1);
    assert_eq!(f64_to_u64_saturating(9_007_199_254_740_992.0), two_pow_53);
    assert_eq!(
        f64_to_u64_saturating(f64::from_bits(0x43EF_FFFF_FFFF_FFFF)),
        0xFFFF_FFFF_FFFF_F800
    );
    assert_eq!(f64_to_u64_saturating(2.0_f64.powi(64)), u64::MAX);
    assert_eq!(f64_to_u64_saturating(1e100), u64::MAX);
}

#[test]
fn util_set_bits_yields_ascending_fused_indices() {
    assert_eq!(set_bits(0).collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(set_bits(1).collect::<Vec<_>>(), vec![0]);
    assert_eq!(set_bits(1_u64 << 63).collect::<Vec<_>>(), vec![63]);
    assert_eq!(
        set_bits(u64::MAX).collect::<Vec<_>>(),
        (0..64).collect::<Vec<_>>()
    );

    let mut iter = set_bits(0b1011_0001);
    assert_eq!(iter.len(), 4);
    assert_eq!(iter.next(), Some(0));
    assert_eq!(iter.len(), 3);
    assert_eq!(iter.next(), Some(4));
    assert_eq!(iter.next(), Some(5));
    assert_eq!(iter.next(), Some(7));
    assert_eq!(iter.len(), 0);
    assert_eq!(iter.next(), None);
    assert_eq!(iter.next(), None);
}

#[test]
fn rng_next_index_and_shuffle_are_deterministic() {
    let mut rng_a = DeterministicRng::new(42);
    let mut rng_b = DeterministicRng::new(42);
    for _ in 0..32 {
        let idx_a = rng_a.next_index(17);
        let idx_b = rng_b.next_index(17);
        assert_eq!(idx_a, idx_b);
        assert!(idx_a < 17);
    }
    assert_eq!(rng_a.next_index(0), 0);
    assert_eq!(rng_a.next_index(1), 0);
    let mut xs_a: Vec<u32> = (0..20).collect();
    let mut xs_b = xs_a.clone();
    rng_a.shuffle(&mut xs_a);
    rng_b.shuffle(&mut xs_b);
    assert_eq!(xs_a, xs_b);
}

#[test]
fn bitset_handles_boundaries_resize_and_iteration() {
    let mut bits: BitSet<TestSlot> = BitSet::new(70);
    assert_eq!(bits.len(), 70);
    assert!(!bits.is_empty());
    assert_eq!(bits.count_ones(), 0);
    assert!(bits.insert(TestSlot::new(0)));
    assert!(!bits.insert(TestSlot::new(0)));
    assert!(bits.insert(TestSlot::new(63)));
    assert!(bits.insert(TestSlot::new(69)));
    assert!(!bits.insert(TestSlot::new(70)));
    assert!(bits.contains(TestSlot::new(69)));
    assert!(!bits.contains(TestSlot::new(70)));
    assert_eq!(bits.count_ones(), 3);
    let collected: Vec<u32> = bits.iter().map(TestSlot::get).collect();
    assert_eq!(collected, vec![0, 63, 69]);
    assert!(bits.remove(TestSlot::new(63)));
    assert!(!bits.remove(TestSlot::new(63)));

    bits.fill_all();
    assert_eq!(bits.count_ones(), 70);
    bits.resize(65);
    assert_eq!(bits.count_ones(), 65);
    bits.resize(130);
    assert_eq!(bits.count_ones(), 65);
    bits.clear();
    assert_eq!(bits.count_ones(), 0);
}

#[test]
fn sparse_lines_matrix_and_transpose_round_trip() {
    let mut cols: Lines<OrigRow, i64> = Lines::with_capacity(3, 2, 4);
    assert_eq!(
        cols.push_line([(OrigRow::new(0), 2), (OrigRow::new(2), -5)]),
        Ok(0)
    );
    assert_eq!(
        cols.push_line([(OrigRow::new(1), 7), (OrigRow::new(2), 3)]),
        Ok(1)
    );
    assert_eq!(
        cols.push_line([(OrigRow::new(3), 1)]),
        Err(sparse::Error::IndexOutOfRange { index: 3, limit: 3 })
    );
    assert_eq!(cols.line_count(), 2);
    assert_eq!(cols.nnz(), 4);

    let matrix: Matrix<OrigRow, OrigCol, i64> = Matrix::from_columns(cols).unwrap();
    assert_eq!(matrix.row_count(), 3);
    assert_eq!(matrix.col_count(), 2);
    assert_eq!(
        matrix.row(OrigRow::new(2)),
        Some((
            [OrigCol::new(0), OrigCol::new(1)].as_slice(),
            [-5, 3].as_slice()
        ))
    );
    assert_eq!(
        matrix.col(OrigCol::new(1)),
        Some((
            [OrigRow::new(1), OrigRow::new(2)].as_slice(),
            [7, 3].as_slice()
        ))
    );
    assert_eq!(matrix.row(OrigRow::new(9)), None);
}

#[test]
fn scattered_accumulates_drains_sorted_and_clears() {
    let mut acc: Scattered<TestSlot> = Scattered::new(8);
    acc.accumulate(TestSlot::new(5), 2.5, |old, d| old + d)
        .unwrap();
    acc.accumulate(TestSlot::new(1), 1.0, |old, d| old + d)
        .unwrap();
    acc.accumulate(TestSlot::new(5), -0.5, |old, d| old + d)
        .unwrap();
    assert_eq!(acc.touched_count(), 2);
    assert!(acc.is_marked(TestSlot::new(5)));
    assert_eq!(
        acc.set(TestSlot::new(8), 1.0),
        Err(sparse::Error::IndexOutOfRange { index: 8, limit: 8 })
    );
    let drained = acc.drain_sorted();
    assert_eq!(
        drained,
        vec![(TestSlot::new(1), 1.0), (TestSlot::new(5), 2.0)]
    );
    assert_eq!(acc.touched_count(), 0);
    assert_eq!(acc.get(TestSlot::new(5)), Some(0.0));

    acc.set(TestSlot::new(3), 4.0).unwrap();
    acc.clear();
    assert_eq!(acc.touched_count(), 0);
    assert!(!acc.is_marked(TestSlot::new(3)));
    assert_eq!(acc.get(TestSlot::new(3)), Some(0.0));
}

#[test]
fn worklist_deduplicates_preserves_fifo_and_clears() {
    let mut wl: Worklist<TestSlot> = Worklist::new(4);
    assert!(wl.is_empty());
    assert_eq!(wl.len(), 0);
    assert_eq!(wl.pop(), None);

    assert!(wl.push(TestSlot::new(2)));
    assert!(!wl.push(TestSlot::new(2)));
    assert!(wl.push(TestSlot::new(0)));
    assert!(!wl.push(TestSlot::new(4)));
    assert_eq!(wl.len(), 2);
    assert!(!wl.is_empty());

    assert_eq!(wl.pop(), Some(TestSlot::new(2)));
    assert!(wl.push(TestSlot::new(2)));
    assert_eq!(wl.pop(), Some(TestSlot::new(0)));
    assert_eq!(wl.pop(), Some(TestSlot::new(2)));
    assert_eq!(wl.pop(), None);
    assert!(wl.is_empty());

    let mut capped: Worklist<TestSlot> = Worklist::with_capacity(6, 4);
    assert!(capped.push(TestSlot::new(1)));
    assert!(capped.push(TestSlot::new(5)));
    capped.clear();
    assert!(capped.is_empty());
    assert_eq!(capped.len(), 0);
    assert!(capped.push(TestSlot::new(1)));
    assert_eq!(capped.pop(), Some(TestSlot::new(1)));
}

#[test]
fn scattered_ensure_len_preserves_matching_and_resets_changed() {
    let mut acc: Scattered<TestSlot> = Scattered::new(4);
    acc.set(TestSlot::new(2), 3.5).unwrap();
    acc.ensure_len(4);
    assert_eq!(acc.len(), 4);
    assert_eq!(acc.touched_count(), 1);
    assert!(acc.is_marked(TestSlot::new(2)));
    assert_eq!(acc.get(TestSlot::new(2)), Some(3.5));

    acc.ensure_len(6);
    assert_eq!(acc.len(), 6);
    assert_eq!(acc.touched_count(), 0);
    assert!(!acc.is_marked(TestSlot::new(2)));
    assert_eq!(acc.get(TestSlot::new(2)), Some(0.0));
    assert_eq!(acc.get(TestSlot::new(5)), Some(0.0));

    acc.set(TestSlot::new(5), 9.0).unwrap();
    acc.ensure_len(2);
    assert_eq!(acc.len(), 2);
    assert_eq!(acc.touched_count(), 0);
    assert_eq!(acc.get(TestSlot::new(5)), None);
}

#[test]
fn peak_max_finite_abs_skips_non_finite_values() {
    assert_eq!(
        milp_core::util::max_finite_abs(&[]).total_cmp(&0.0),
        std::cmp::Ordering::Equal
    );
    assert_eq!(
        milp_core::util::max_finite_abs(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
            .total_cmp(&0.0),
        std::cmp::Ordering::Equal
    );
    assert_eq!(
        milp_core::util::max_finite_abs(&[
            -0.0,
            f64::NAN,
            -3.5,
            f64::INFINITY,
            2.25,
            f64::NEG_INFINITY,
        ])
        .total_cmp(&3.5),
        std::cmp::Ordering::Equal
    );
}

#[test]
fn fnv_hasher_matches_reference_vectors_and_typed_writes() {
    assert_eq!(FnvHasher::default().finish(), 0xcbf2_9ce4_8422_2325);

    let mut single = FnvHasher::new();
    single.write_u8(b'a');
    assert_eq!(single.finish(), 0xaf63_dc4c_8601_ec8c);

    let mut bytes = FnvHasher::new();
    bytes.write_bytes(b"foobar");
    assert_eq!(bytes.finish(), 0x8594_4171_f739_67e8);

    let mut typed = FnvHasher::new();
    typed.write_u32(0x1234_5678);
    typed.write_u64(0x0102_0304_0506_0708);
    typed.write_i64(-42);

    let mut manual = FnvHasher::new();
    manual.write_bytes(&0x1234_5678_u32.to_le_bytes());
    manual.write_bytes(&0x0102_0304_0506_0708_u64.to_le_bytes());
    manual.write_bytes(&(-42_i64).to_le_bytes());
    assert_eq!(typed.finish(), manual.finish());
}

proptest! {
    #[test]
    fn permille_and_ppm_scaling_agree_with_u128_oracle(
        value in any::<u64>(),
        pm in 0_u32..=2_000_u32,
    ) {
        let p = PerMille::new(pm);
        let q = p.to_ppm();
        prop_assert_eq!(p.scale_u64(value), q.scale_u64(value));
        prop_assert!(p.scale_u64_ceil(value) >= p.scale_u64(value));
    }

    #[test]
    fn roi_always_lies_in_unit_range(successes in any::<u64>(), failures in any::<u64>()) {
        let roi = TrialStats { successes, failures }.roi_factor().get();
        prop_assert!(roi.is_finite());
        prop_assert!((1.0..=5.0).contains(&roi));
    }
}

#[test]
fn coeff_key_range_macros_and_total_eq_slice() {
    use milp_core::domain::{Coeff, MinIntError};
    use milp_core::index::{Key, KeyRange};
    use milp_core::units::{ge_one_f64, open_unit_f64, positive_finite_f64};
    use milp_core::util::total_eq_slice;

    assert_eq!(Coeff::new(i64::MIN), Err(MinIntError));
    assert_eq!(Coeff::from_non_min(i64::MIN), None);
    assert_eq!(Coeff::from_i128(i128::from(i64::MIN)), None);
    let c = Coeff::new(-7).expect("non-min");
    assert_eq!((-c).get(), 7);
    assert_eq!(c.abs(), 7);
    assert_eq!(
        Coeff::from_interval(Interval::point(-5)).map(|i| *i.lower()),
        Ok(Endpoint::Finite(Coeff::new(-5).unwrap()))
    );

    let range: Vec<LpCol> = LpCol::range(4).collect();
    assert_eq!(
        range,
        vec![LpCol::new(0), LpCol::new(1), LpCol::new(2), LpCol::new(3)]
    );
    let rev: Vec<LpRow> = KeyRange::new(1, 4).rev().collect();
    assert_eq!(rev, vec![LpRow::new(3), LpRow::new(2), LpRow::new(1)]);
    assert_eq!(KeyRange::<LpCol>::new(5, 2).len(), 0);

    assert!(open_unit_f64!(0.25).get().total_cmp(&0.25).is_eq());
    assert!(positive_finite_f64!(1e-6).get().total_cmp(&1e-6).is_eq());
    assert!(ge_one_f64!(1.0).get().total_cmp(&1.0).is_eq());

    assert!(total_eq_slice(
        &[1.0, f64::NAN, -0.0],
        &[1.0, f64::NAN, -0.0]
    ));
    assert!(!total_eq_slice(&[-0.0], &[0.0]));
    assert!(!total_eq_slice(&[1.0], &[1.0, 2.0]));

    assert!(
        milp_core::util::canonical_zero(-0.0)
            .total_cmp(&0.0)
            .is_eq()
    );
    assert!(milp_core::util::canonical_zero(3.5).total_cmp(&3.5).is_eq());
    assert_eq!(Interval::at_least(5_i64).lower(), &Endpoint::Finite(5));
    assert_eq!(Interval::at_least(5_i64).upper(), &Endpoint::Unbounded);
    assert_eq!(Interval::at_most(-2_i64).lower(), &Endpoint::Unbounded);
    assert_eq!(Interval::at_most(-2_i64).upper(), &Endpoint::Finite(-2));
    assert_eq!(TableKind::Rows.check_u32(7), Ok(7));
    if usize::BITS > 32 {
        assert!(TableKind::Rows.check_u32(usize::MAX).is_err());
    }
}

#[test]
fn pdv_primitives_and_units() {
    use milp_core::domain::{Coeff, NonZeroCoeff, Sign};
    use milp_core::units::{NonNegFiniteF64, non_neg_finite_f64};

    // Sign
    assert_eq!(Sign::from_bool(true), Sign::Pos);
    assert_eq!(Sign::from_bool(false), Sign::Neg);
    assert!(Sign::Pos.is_pos() && !Sign::Pos.is_neg());
    assert!(Sign::Neg.is_neg() && !Sign::Neg.is_pos());
    assert_eq!(Sign::Pos.flip(), Sign::Neg);
    assert_eq!(Sign::Neg.mul(Sign::Neg), Sign::Pos);
    assert_eq!(Sign::Pos.mul(Sign::Neg), Sign::Neg);
    assert_eq!(Sign::Pos.as_i64(), 1);
    assert_eq!(Sign::Neg.as_i128(), -1);
    assert!(Sign::Pos.as_f64().total_cmp(&1.0).is_eq());
    assert!(Sign::Neg.as_f64().total_cmp(&-1.0).is_eq());

    // NonZeroCoeff
    assert_eq!(NonZeroCoeff::from_i64(0), None);
    assert_eq!(NonZeroCoeff::from_i64(i64::MIN), None);
    let nz = NonZeroCoeff::from_i64(-5).unwrap();
    assert_eq!(nz.get(), -5);
    assert_eq!(nz.coeff(), Coeff::new(-5).unwrap());
    assert_eq!(nz.sign(), Sign::Neg);
    assert_eq!((-nz).sign(), Sign::Pos);
    assert_eq!((-nz).get(), 5);

    // Ergonomic Interval constructors
    assert_eq!(Interval::<i64>::free(), Interval::unbounded());
    assert_eq!(Interval::fixed(7_i64), Interval::point(7_i64));
    assert_eq!(
        Interval::between(1_i64, 5_i64),
        Interval::new(Endpoint::Finite(1), Endpoint::Finite(5))
    );
    assert_eq!(
        Interval::between(5_i64, 1_i64),
        Err(milp_core::domain::Error::InvertedBounds)
    );

    // NonNegFiniteF64
    assert!(NonNegFiniteF64::ZERO.get().total_cmp(&0.0).is_eq());
    assert!(NonNegFiniteF64::new(0.0).is_ok());
    assert!(NonNegFiniteF64::new(-0.0).is_err());
    assert!(NonNegFiniteF64::new(-1.0).is_err());
    assert!(NonNegFiniteF64::new(f64::NAN).is_err());
    assert!(NonNegFiniteF64::new(f64::INFINITY).is_err());
    assert!(non_neg_finite_f64!(2.5).get().total_cmp(&2.5).is_eq());
}

#[test]
fn packed_opt_bitset_and_peer_matrix() {
    use milp_core::index::PackedOpt;
    use milp_core::sparse::{PeerMatrix, SlotOffset};

    // PackedOpt
    assert_eq!(size_of::<PackedOpt<LpCol>>(), 4);
    assert!(PackedOpt::<LpCol>::NONE.is_none());
    assert_eq!(PackedOpt::<LpCol>::NONE.get(), None);
    assert_eq!(PackedOpt::some(LpCol::new(u32::MAX)), None);
    assert!(PackedOpt::<LpCol>::try_from(Some(LpCol::new(u32::MAX))).is_err());
    let mut packed = PackedOpt::some(LpCol::new(42)).unwrap();
    assert!(packed.is_some());
    assert_eq!(packed.get(), Some(LpCol::new(42)));
    assert_eq!(packed.take(), Some(LpCol::new(42)));
    assert!(packed.is_none());

    // BitSet intersection_count & union_with
    let mut bs_a = BitSet::<LpCol>::new(70);
    let mut bs_b = BitSet::<LpCol>::new(70);
    assert!(bs_a.insert(LpCol::new(1)));
    assert!(bs_a.insert(LpCol::new(65)));
    assert!(bs_b.insert(LpCol::new(65)));
    assert!(bs_b.insert(LpCol::new(69)));
    assert_eq!(bs_a.intersection_count(&bs_b), 1);
    bs_a.union_with(&bs_b);
    assert_eq!(bs_a.count_ones(), 3);
    assert!(bs_a.contains(LpCol::new(69)));

    // Generic PeerMatrix with PackedOpt lookup sync
    let mut pm = PeerMatrix::<LpRow, LpCol, i64>::new();
    pm.reset_with_counts(&[1, 1], &[1, 1, 1]).unwrap();
    pm.insert_within_cap(LpRow::new(0), LpCol::new(0), 10)
        .unwrap();
    let _ = pm.insert(LpRow::new(0), LpCol::new(1), 20).unwrap();
    let _ = pm.insert(LpRow::new(0), LpCol::new(2), 30).unwrap();
    let _ = pm.insert(LpRow::new(1), LpCol::new(1), -5).unwrap();
    assert_eq!(pm.nnz(), 4);
    assert_eq!(pm.row_len(LpRow::new(0)), 3);
    assert_eq!(pm.col_len(LpCol::new(1)), 2);

    pm.set_value_in_row(LpRow::new(0), 1, 25).unwrap();
    assert_eq!(pm.row_entry(LpRow::new(0), 1), Some((LpCol::new(1), 25)));

    let mut lookup: IndexVec<LpCol, PackedOpt<SlotOffset>> = IndexVec::constant(3, PackedOpt::NONE);
    for off in 0..3 {
        let (col, _) = pm.row_entry(LpRow::new(0), off).unwrap();
        *lookup.get_mut(col).unwrap() =
            PackedOpt::some(SlotOffset::new(u32::try_from(off).unwrap())).unwrap();
    }
    let (removed_col, removed_val) = pm
        .remove_in_row_sync(LpRow::new(0), 0, &mut lookup)
        .unwrap();
    assert_eq!((removed_col, removed_val), (LpCol::new(0), 10));
    assert!(lookup.get(LpCol::new(0)).unwrap().is_none());
    assert_eq!(
        lookup.get(LpCol::new(2)).unwrap().get(),
        Some(SlotOffset::new(0))
    );
    assert_eq!(pm.nnz(), 3);
    assert_eq!(
        pm.pop_col_entry(LpCol::new(1)).unwrap(),
        Some((LpRow::new(1), -5))
    );
    assert!(pm.pop_row_entry(LpRow::new(0)).unwrap().is_some());
    pm.compact_if_fragmented().unwrap();
}
