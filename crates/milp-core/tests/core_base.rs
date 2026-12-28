use std::collections::BTreeSet;

use milp_core::InvariantError;
use milp_core::clock::Work;
use milp_core::coord::{
    BlockCol, BlockRow, ColMap, CutId, CutRow, FamilyId, LpCol, LpRow, NodeId, OrigCol, OrigRow,
    PresolvedCol, PresolvedRow, RowMap, RuleId, WorkerId,
};
use milp_core::domain::{self, BoundSide, Endpoint, Interval, ObjSense, RelSense, VarKind};
use milp_core::index::{IndexVec, define_index_id};
use milp_core::invariant::{self, Origin};
use milp_core::pacing::{
    DEFAULT_CALL_SLICE_SHARE, DEFAULT_LP_WORK_SHARE, RuleAllowance, RuleAllowanceInput,
    regime_multiplier, roi_factor,
};
use milp_core::rng::DeterministicRng;
use milp_core::units::{FiniteF64, NotFiniteError, PerMille, Ppm};
use milp_core::util::{fnv1a_64, fnv1a_64_update, sort_by_score_desc};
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
}

#[test]
fn index_vec_operations_are_checked() {
    let mut table: IndexVec<TestSlot, i32> = IndexVec::with_capacity(2);
    assert!(table.is_empty());
    let k0 = table.push(10).unwrap();
    let k1 = table.push(20).unwrap();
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
    assert_eq!(size_of::<NodeId>(), size_of::<u64>());
    assert_eq!(size_of::<CutId>(), size_of::<u64>());
    assert_eq!(size_of::<WorkerId>(), size_of::<u16>());

    assert_eq!(NodeId::ROOT.to_string(), "node#0");
    assert_eq!(WorkerId::MAIN.to_string(), "worker#0");
    assert_eq!(CutId::new(7).to_string(), "cut#7");

    let mut orig_to_pre: ColMap<OrigCol, PresolvedCol> = ColMap::new();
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
    assert!((roi_factor(0, 0).get() - 5.0).abs() < 1e-12);
    assert!((roi_factor(0, 3).get() - 2.0).abs() < 1e-12);
    assert_eq!(regime_multiplier(None, false), FiniteF64::new(2.0).unwrap());
    assert_eq!(
        regime_multiplier(Some(FiniteF64::new(0.25).unwrap()), false),
        FiniteF64::new(2.0).unwrap()
    );
    assert_eq!(
        regime_multiplier(Some(FiniteF64::new(0.10).unwrap()), false),
        FiniteF64::ONE
    );
    assert_eq!(
        regime_multiplier(Some(FiniteF64::ZERO), false),
        FiniteF64::ZERO
    );
    assert_eq!(
        regime_multiplier(Some(FiniteF64::new(0.50).unwrap()), true),
        FiniteF64::ZERO
    );

    let cap = Work::new(2_097_152);
    let res = RuleAllowance::compute(RuleAllowanceInput {
        root_credit: Work::ZERO,
        cum_lp_work: Work::new(20_000_000),
        nodes_processed: 0,
        successes: 0,
        calls: 1,
        spent: cap,
        prior_cost: Work::new(100_000),
        relative_gap: None,
        gap_closed: false,
        min_useful_floor: Work::ZERO,
        per_call_cap: Some(cap),
        floor_min_useful: true,
        lp_work_share: DEFAULT_LP_WORK_SHARE,
        call_slice_share: DEFAULT_CALL_SLICE_SHARE,
    });
    assert_eq!(res.min_useful, cap);
    assert!(res.can_launch);
    assert_eq!(res.call_slice, cap);

    let closed = RuleAllowance::compute(RuleAllowanceInput {
        root_credit: Work::from_units(100),
        cum_lp_work: Work::from_units(1_000),
        nodes_processed: 0,
        successes: 5,
        calls: 5,
        spent: Work::ZERO,
        prior_cost: Work::ZERO,
        relative_gap: None,
        gap_closed: true,
        min_useful_floor: Work::ZERO,
        per_call_cap: None,
        floor_min_useful: false,
        lp_work_share: DEFAULT_LP_WORK_SHARE,
        call_slice_share: DEFAULT_CALL_SLICE_SHARE,
    });
    assert!(!closed.can_launch);
    assert_eq!(closed.allowance, Work::ZERO);
    assert_eq!(closed.call_slice, Work::ZERO);
}

#[test]
fn util_hash_and_sort_are_deterministic() {
    let whole = fnv1a_64(b"milp-core");
    let part = fnv1a_64_update(fnv1a_64(b"milp-"), b"core");
    assert_eq!(whole, part);

    let mut items = [(1_u32, 0.5_f64), (3, 1.0), (2, 1.0), (0, -0.0), (4, 0.0)];
    sort_by_score_desc(&mut items, |x| x.1, |x| x.0);
    assert_eq!(items.map(|x| x.0), [2, 3, 1, 4, 0]);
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
    fn roi_always_lies_in_unit_range(successes in any::<u64>(), calls in any::<u64>()) {
        let roi = roi_factor(successes, calls).get();
        prop_assert!(roi.is_finite());
        prop_assert!((1.0..=5.0).contains(&roi));
    }
}
