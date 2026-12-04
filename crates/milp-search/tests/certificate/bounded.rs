//! Test the replay byte cap, lazy joined premises and bounded formatted line storage on wide hold rows paired with equalities, because tight caps must stop with `Uncertified::Size` at batch, per-line, exact and finish checks while peak memory tracks serialized bytes rather than wide multiplier vectors.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::certificate as core_certificate;
use milp_core::control::memory;
use milp_core::lp::hold;
use milp_core::model::row as core_row;
use milp_core::model::{builder, column, level, problem};
use milp_core::space::hold::HoldLowering as _;
use milp_format::vipr::checker;
use milp_search::certificate::manifest::{lines, sizing, uncertified};
use milp_search::certificate::problem::{constraint, mapped, sides};
use milp_search::certificate::replaying::{certifying, replay};
use milp_search::certificate::searching::{self, collected, reason};
use milp_search::certificate::{self as outer_cert, problem as stated};
use milp_search::settings;
use milp_simplex::{column as engine_column, row};

use crate::{fixture, mutants};

// Builds a two-level problem with `width` integer columns x_0..x_{width-1} (upper bounds from
// `x_upper(j)`) and `equalities` continuous columns z_0..z_{equalities-1} in [0, 100], each
// linked by `z_k - x_k - x_{k+1} = 0`, optionally with `x_0 >= 1`. Level 0 minimises `Σ x_j`
// (held by a wide level row); level 1 minimises `Σ z_k` (or `x_0` when `equalities == 0`).
fn wide_problem(
    width: usize,
    equalities: usize,
    require_first: bool,
    x_upper: impl Fn(usize) -> i64,
) -> problem::MipProblem {
    let mut built = builder::Builder::new();
    for j in 0..width {
        built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Finite(x_upper(j)),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
    }
    for _ in 0..equalities {
        built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Finite(100),
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let id = |slot: usize| column::Id::new(u32::try_from(slot).unwrap());
    if require_first {
        built
            .row(
                vec![(id(0), 1)],
                row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
    }
    for k in 0..equalities {
        let next = (k + 1) % width;
        built
            .row(
                vec![(id(width + k), 1), (id(k), -1), (id(next), -1)],
                row::Range::Equal(0),
                core_row::Origin::Model(core_row::Tag::new(u32::try_from(k + 1).unwrap())),
            )
            .unwrap();
    }
    let level0_terms: Vec<(column::Id, i64)> = (0..width).map(|j| (id(j), 1)).collect();
    let objective0 = built.objective(level0_terms.clone()).unwrap();
    let level0 = level::Id::new(0);
    let hold_row = built
        .row(
            level0_terms,
            row::Range::AtMost(engine_column::Bounds::LIMIT),
            core_row::Origin::Level(level0),
        )
        .unwrap();
    built
        .level(level::Level::new(
            objective0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
    let level1_terms: Vec<(column::Id, i64)> = match equalities {
        0 => vec![(id(0), 1)],
        _ => (0..equalities).map(|k| (id(width + k), 1)).collect(),
    };
    let objective1 = built.objective(level1_terms).unwrap();
    built
        .level(level::Level::new(
            objective1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

    built.build()
}

fn moved_sides(
    mip: &Arc<problem::MipProblem>,
    stated: &stated::Problem,
    held_value: i128,
) -> Vec<(usize, BigRational)> {
    let engine = hold::Implied::new(Arc::clone(mip));
    let effect = engine.hold(level::Id::new(0), held_value).unwrap();

    effect
        .boxes()
        .iter()
        .filter_map(|(column, cap)| {
            let (_, own) = stated.columns().get(column.slot())?;
            let cap = BigRational::from_integer(BigInt::from(*cap));
            own.as_ref()
                .is_some_and(|(_, own)| cap < *own)
                .then_some((column.slot(), cap))
        })
        .collect()
}

#[test]
fn wide_hold_row_stops_cleanly_at_tight_cap_and_certifies_with_ample_cap() {
    let mip = Arc::new(wide_problem(120, 30, true, |_| 10));
    let held = vec![(level::Id::new(0), 1)];
    let level1 = level::Id::new(1);
    let stated = stated::Problem::of(&mip, level1, &held).unwrap();
    let moved = moved_sides(&mip, &stated, 1);
    assert!(moved.len() >= 120);

    let tight = memory::Bytes::new(8_192);
    let mut sides = sides::Sides::of(&stated);
    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let capped = replay::Replay::new(&stated).derive(&moved, &mut sides, first, Some(tight));
    assert_eq!(capped, Err(uncertified::Uncertified::Size));

    let empty = collected::Collected::default();
    let identity = mapped::Mapped::identity(mip.rows().len(), mip.columns().len());
    let searching = searching::Searching::new(&stated, &identity, outer_cert::Rows::Read);
    let proved = searching.prove((&empty, None), (None, None, None), (&moved, Some(tight)));
    assert_eq!(proved, Err((uncertified::Uncertified::Size, None)));

    let mut sides = sides::Sides::of(&stated);
    let mut derived =
        lines::Lines::from_derived(&certifying::Certifying::rounded(&stated, &mut sides, first));
    let next = core_certificate::Line::new(first.get() + u64::try_from(derived.len()).unwrap());
    let replayed = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, next, None)
        .unwrap();
    assert_eq!(replayed.unreached(), 0);
    assert!(replayed.tally().get("line").copied().unwrap_or(0) > 0);
    assert!(replayed.tally().get("joined").copied().unwrap_or(0) > 0);
    for (column, cap) in &moved {
        assert!(
            sides
                .pick(*column, outer_cert::Side::Upper, Some(cap))
                .is_some()
        );
    }
    for parsed in mutants::parse_lines(replayed.derived()) {
        let actual = u64::try_from(format!("{parsed}\n").len()).unwrap();
        assert_eq!(sizing::Sizing::derivation(&parsed).get(), actual);
        let terms = parsed.constraint().terms().map_or(0, <[_]>::len);
        let entries = match parsed.reason() {
            reason::Reason::Lin(listed) | reason::Reason::Rnd(listed) => listed.len(),
            reason::Reason::Asm | reason::Reason::Uns { .. } => 0,
        };
        assert!(sizing::Sizing::minimum(terms, entries).get() <= actual);
    }
    derived.append(replayed.into_derived());
    assert!(derived.bytes() > tight);

    let tight_settings = settings::Settings::certifiable().certified(memory::Bytes::new(24_000));
    let tight_run = fixture::held(
        "wide-tight",
        &mip,
        &tight_settings,
        false,
        fixture::Lowering::Holds,
    );
    assert_eq!(tight_run.manifest.listings().len(), 2);
    assert!(
        tight_run
            .manifest
            .listings()
            .first()
            .unwrap()
            .proved()
            .is_ok()
    );
    assert_eq!(
        tight_run.manifest.listings().get(1).unwrap().proved(),
        Err(uncertified::Uncertified::Size)
    );
    assert!(!tight_run.dir.join("level-1.vipr").exists());

    let ample_run = fixture::held(
        "wide-ample",
        &mip,
        &settings::Settings::certifiable(),
        false,
        fixture::Lowering::Holds,
    );
    for listing in ample_run.manifest.listings() {
        let proved = listing.proved().unwrap();
        let text = std::fs::read_to_string(ample_run.dir.join(&proved.file)).unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted,
            "{}",
            proved.file
        );
    }
}

#[test]
fn very_wide_hold_row_with_many_equalities_aborts_before_wide_allocations() {
    let mip = Arc::new(wide_problem(2_000, 200, true, |_| 10));
    let held = vec![(level::Id::new(0), 1)];
    let stated = stated::Problem::of(&mip, level::Id::new(1), &held).unwrap();
    let moved = moved_sides(&mip, &stated, 1);
    assert!(moved.len() >= 2_000);

    let mut sides = sides::Sides::of(&stated);
    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let result = replay::Replay::new(&stated).derive(
        &moved,
        &mut sides,
        first,
        Some(memory::Bytes::new(1 << 20)),
    );
    assert_eq!(result, Err(uncertified::Uncertified::Size));
}

#[test]
fn cumulative_joined_premises_hit_per_line_cap_and_exact_boundary() {
    // Every x_j is already in [0, 1], so the hold row adopts 0 caps directly; each Joined premise
    // emits 1 wide line capping z_k <= 1, passing batch_exceeds individually until cumulative used
    // crosses cap.
    let mip = Arc::new(wide_problem(200, 40, false, |_| 1));
    let held = vec![(level::Id::new(0), 1)];
    let stated = stated::Problem::of(&mip, level::Id::new(1), &held).unwrap();
    let moved = moved_sides(&mip, &stated, 1);
    assert_eq!(moved.len(), 40);

    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let mut sides = sides::Sides::of(&stated);
    let full = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, None)
        .unwrap();
    assert_eq!(full.unreached(), 0);
    assert_eq!(full.tally().get("line").copied().unwrap_or(0), 0);
    assert_eq!(full.tally().get("joined").copied().unwrap_or(0), 40);
    let total = full.derived().bytes().get();
    let one_min = sizing::Sizing::minimum(1, 201).get();
    let half = total / 2;
    assert!(one_min < half);

    let mut sides = sides::Sides::of(&stated);
    let mid = replay::Replay::new(&stated).derive(
        &moved,
        &mut sides,
        first,
        Some(memory::Bytes::new(half)),
    );
    assert_eq!(mid, Err(uncertified::Uncertified::Size));

    let mut sides = sides::Sides::of(&stated);
    let exact = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, Some(memory::Bytes::new(total)))
        .unwrap();
    assert_eq!(exact.unreached(), 0);
    assert_eq!(exact.derived().bytes().get(), total);
}

#[test]
fn minimum_projection_under_cap_still_stops_when_formatted_line_exceeds_cap() {
    // Only x_0 has upper bound > 1, so the hold line adopts exactly 1 wide bound.
    let mip = Arc::new(wide_problem(80, 0, false, |j| match j {
        0 => 10,
        _ => 1,
    }));
    let held = vec![(level::Id::new(0), 1)];
    let stated = stated::Problem::of(&mip, level::Id::new(1), &held).unwrap();
    let moved = moved_sides(&mip, &stated, 1);
    assert_eq!(moved.len(), 1);

    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let mut sides = sides::Sides::of(&stated);
    let full = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, None)
        .unwrap();
    assert_eq!(full.derived().len(), 1);
    let actual = full.derived().bytes().get();
    let minimum = sizing::Sizing::minimum(1, 80).get();
    assert!(
        minimum < actual,
        "expected minimum {minimum} < actual {actual}"
    );

    // Cap at actual - 1 passes batch_exceeds and per-line minimum pre-check, then fails exact check.
    let mut sides = sides::Sides::of(&stated);
    let under = replay::Replay::new(&stated).derive(
        &moved,
        &mut sides,
        first,
        Some(memory::Bytes::new(actual - 1)),
    );
    assert_eq!(under, Err(uncertified::Uncertified::Size));

    let mut sides = sides::Sides::of(&stated);
    let at_cap = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, Some(memory::Bytes::new(actual)))
        .unwrap();
    assert_eq!(at_cap.unreached(), 0);
}

#[test]
fn finish_cap_checks_stop_before_and_after_formatting_target_line() {
    // Hold row derives x_0 <= 1 while moved asks for x_0 <= 2_000_000, so finish() emits a second
    // weakening line whose exact length exceeds Sizing::minimum(1, 1).
    let mip = Arc::new(wide_problem(20, 0, false, |j| match j {
        0 => 10_000_000,
        _ => 1,
    }));
    let held = vec![(level::Id::new(0), 1)];
    let stated = stated::Problem::of(&mip, level::Id::new(1), &held).unwrap();
    let moved = vec![(0, BigRational::from_integer(BigInt::from(2_000_000)))];

    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let mut sides = sides::Sides::of(&stated);
    let full = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, None)
        .unwrap();
    assert_eq!(full.derived().len(), 2);
    let lengths: Vec<u64> = full
        .derived()
        .iter()
        .map(|line| u64::try_from(line.len() + 1).unwrap())
        .collect();
    let (adopted, finished) = (*lengths.first().unwrap(), *lengths.get(1).unwrap());
    let finish_min = sizing::Sizing::minimum(1, 1).get();
    assert!(finish_min < finished);

    // Cap leaving no room for finish's minimum pre-check.
    let mut sides = sides::Sides::of(&stated);
    assert_eq!(
        replay::Replay::new(&stated).derive(
            &moved,
            &mut sides,
            first,
            Some(memory::Bytes::new(adopted)),
        ),
        Err(uncertified::Uncertified::Size)
    );

    // Cap passing finish's minimum pre-check but 1 byte short of its formatted line.
    let mut sides = sides::Sides::of(&stated);
    assert_eq!(
        replay::Replay::new(&stated).derive(
            &moved,
            &mut sides,
            first,
            Some(memory::Bytes::new(adopted + finished - 1)),
        ),
        Err(uncertified::Uncertified::Size)
    );

    // Exact total succeeds.
    let mut sides = sides::Sides::of(&stated);
    let exact = replay::Replay::new(&stated)
        .derive(
            &moved,
            &mut sides,
            first,
            Some(memory::Bytes::new(adopted + finished)),
        )
        .unwrap();
    assert_eq!(exact.unreached(), 0);
    assert_eq!(exact.derived().len(), 2);
}

#[test]
fn wide_joined_accumulation_keeps_peak_heap_near_serialized_bytes() {
    // 1,500 hold columns x 300 equalities emits ~4 MiB of wide Joined lines (~450k entries);
    // retaining structured BigRational vectors would peak at ~50-65 MiB (> 12x text bytes).
    let mip = Arc::new(wide_problem(1_500, 300, false, |_| 1));
    let held = vec![(level::Id::new(0), 1)];
    let stated = stated::Problem::of(&mip, level::Id::new(1), &held).unwrap();
    let moved = moved_sides(&mip, &stated, 1);
    assert_eq!(moved.len(), 300);

    let first = core_certificate::Line::new(u64::try_from(stated.constraints().len()).unwrap());
    let mut sides = sides::Sides::of(&stated);
    let full = replay::Replay::new(&stated)
        .derive(&moved, &mut sides, first, None)
        .unwrap();
    let text_bytes = full.derived().bytes().get();
    assert!(
        text_bytes >= 3 << 20,
        "expected >= 3 MiB text, got {text_bytes}"
    );

    let cap = memory::Bytes::new(2 << 20);
    let mut sides = sides::Sides::of(&stated);
    let capped = replay::Replay::new(&stated).derive(&moved, &mut sides, first, Some(cap));
    assert_eq!(capped, Err(uncertified::Uncertified::Size));
}

#[test]
fn sizing_matches_formatted_length_and_bounds_large_rationals() {
    let huge = BigInt::from(1_u128 << 100) * BigInt::from(1_u128 << 80);
    let cases = vec![
        outer_cert::Derivation::new(
            constraint::Constraint::new(
                "P0".to_owned(),
                outer_cert::Sense::AtMost,
                BigRational::from_integer(BigInt::from(0)),
                Some(vec![(0, BigRational::from_integer(BigInt::from(1)))]),
            ),
            reason::Reason::Lin(vec![(
                core_certificate::Line::new(0),
                BigRational::from_integer(BigInt::from(1)),
            )]),
        ),
        outer_cert::Derivation::new(
            constraint::Constraint::new(
                "P98765".to_owned(),
                outer_cert::Sense::AtLeast,
                BigRational::new(BigInt::from(-123_456), BigInt::from(7)),
                Some(vec![
                    (12, BigRational::from_integer(BigInt::from(-5))),
                    (345, BigRational::new(BigInt::from(3), BigInt::from(11))),
                ]),
            ),
            reason::Reason::Rnd(vec![
                (
                    core_certificate::Line::new(9),
                    BigRational::from_integer(BigInt::from(-1)),
                ),
                (
                    core_certificate::Line::new(10_000),
                    BigRational::new(BigInt::from(2), BigInt::from(3)),
                ),
            ]),
        ),
        outer_cert::Derivation::new(
            constraint::Constraint::new(
                "D42".to_owned(),
                outer_cert::Sense::AtLeast,
                BigRational::from_integer(BigInt::from(7)),
                None,
            ),
            reason::Reason::Asm,
        ),
        outer_cert::Derivation::new(
            constraint::Constraint::new(
                "D99".to_owned(),
                outer_cert::Sense::AtLeast,
                BigRational::from_integer(BigInt::from(7)),
                Some(Vec::new()),
            ),
            reason::Reason::Uns {
                first: (
                    core_certificate::Line::new(12),
                    core_certificate::Line::new(345),
                ),
                second: (
                    core_certificate::Line::new(6_789),
                    core_certificate::Line::new(10),
                ),
            },
        ),
    ];
    for line in &cases {
        let actual = u64::try_from(format!("{line}\n").len()).unwrap();
        assert_eq!(sizing::Sizing::derivation(line).get(), actual, "{line}");
    }
    let big = outer_cert::Derivation::new(
        constraint::Constraint::new(
            "P1".to_owned(),
            outer_cert::Sense::AtMost,
            BigRational::new(-huge.clone(), BigInt::from(3)),
            Some(vec![(1, BigRational::from_integer(huge))]),
        ),
        reason::Reason::Lin(vec![(
            core_certificate::Line::new(1_000_000),
            BigRational::from_integer(BigInt::from(1)),
        )]),
    );
    let actual = u64::try_from(format!("{big}\n").len()).unwrap();
    assert!(sizing::Sizing::derivation(&big).get() <= actual);
    assert!(sizing::Sizing::minimum(1, 1).get() <= actual);
}
