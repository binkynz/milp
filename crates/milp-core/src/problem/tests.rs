//! Unit tests for the canonical immutable `Problem` IR, builder validation, native
//! indicator/cardinality constraints, exact scalars, hold rules, and steering bounds.

use std::cmp::Ordering;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use milp_exact::{decimal, number};

use crate::problem::{self, builder, column, constraint, metadata, objective, scalar, value};
use crate::space::{self, lazy};
use crate::{check, domain, invariant, raw, scale};

fn dec(s: &str) -> decimal::Decimal {
    s.parse().unwrap()
}

fn hashed(v: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

#[test]
fn linear_indicator_zero_and_one_and_cardinality_preserve_native_structure() {
    for active_on in [constraint::ActiveOn::Zero, constraint::ActiveOn::One] {
        for mode in [
            constraint::IndicatorMode::If,
            constraint::IndicatorMode::OnlyIf,
            constraint::IndicatorMode::Iff,
        ] {
            for len in [1_usize, 8, 9, 30] {
                let mut b = builder::Builder::new();
                let lit = b.add_binary().unwrap();
                let mut xs = Vec::with_capacity(len);
                for _ in 0..len {
                    // Use bounds near 2^50 so naive Big-M (M > 2^46) would fail,
                    // verifying native Indicator preservation has zero Big-M overflow.
                    xs.push(b.add_integer(0, 1_i64 << 50).unwrap());
                }
                let terms: Vec<(column::Id, i64)> = xs.iter().map(|&c| (c, 3)).collect();
                let ind_id = b
                    .add_indicator(
                        lit,
                        active_on,
                        mode,
                        terms.clone(),
                        scalar::LinearRange::le(12),
                        constraint::Origin::Model(constraint::Tag::new(0)),
                    )
                    .unwrap();

                let mut bin_set = Vec::new();
                for _ in 0..4 {
                    bin_set.push(b.add_binary().unwrap());
                }
                let card_id = b
                    .add_cardinality(
                        bin_set.clone(),
                        constraint::CardinalitySense::AtMost,
                        2,
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .unwrap();

                b.add_level(
                    objective::Sense::Minimize,
                    [(lit, 1)],
                    0,
                    objective::HoldRule::Exact,
                )
                .unwrap();

                let prob = b.build().unwrap();
                let ind = prob
                    .constraints()
                    .get(ind_id)
                    .and_then(constraint::Constraint::as_indicator)
                    .unwrap();
                assert_eq!(ind.literal(), lit);
                assert_eq!(ind.active_on(), active_on);
                assert_eq!(ind.mode(), mode);
                assert_eq!(ind.terms().len(), len);
                assert_eq!(ind.range(), domain::Range::AtMost(4));

                let card = prob
                    .constraints()
                    .get(card_id)
                    .and_then(constraint::Constraint::as_cardinality)
                    .unwrap();
                assert_eq!(card.columns().len(), 4);
                assert_eq!(card.sense(), constraint::CardinalitySense::AtMost);
                assert_eq!(card.rhs(), 2);
                assert_eq!(prob.constraints().indicator_count(), 1);
                assert_eq!(prob.constraints().cardinality_count(), 1);
            }
        }
    }
}

#[test]
fn cardinality_ladder_validates_k_and_rejects_duplicates_and_non_binaries() {
    for k in [1_u32, 2, 3] {
        for sense in [
            constraint::CardinalitySense::AtMost,
            constraint::CardinalitySense::AtLeast,
            constraint::CardinalitySense::Equal,
        ] {
            let mut b = builder::Builder::new();
            let vars: Vec<column::Id> = (0..5).map(|_| b.add_binary().unwrap()).collect();
            let cid = b
                .add_cardinality(
                    vars.iter().copied().rev(),
                    sense,
                    k,
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let prob = b.build().unwrap();
            let card = prob
                .constraints()
                .get(cid)
                .unwrap()
                .as_cardinality()
                .unwrap();
            assert_eq!(card.columns(), vars.as_slice());
            assert_eq!(card.rhs(), k);
            assert_eq!(card.sense(), sense);
        }
    }

    let mut b = builder::Builder::new();
    let b0 = b.add_binary().unwrap();
    let b1 = b.add_binary().unwrap();
    let gen_int = b.add_integer(0, 2).unwrap();
    let cont = b.add_continuous(0, 1).unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));

    assert!(matches!(
        b.add_cardinality([b0, b0], constraint::CardinalitySense::AtMost, 1, origin),
        Err(builder::Error::InvalidCardinality { .. })
    ));
    assert!(matches!(
        b.add_cardinality(
            [b0, gen_int],
            constraint::CardinalitySense::AtMost,
            1,
            origin
        ),
        Err(builder::Error::InvalidCardinality { .. })
    ));
    assert!(matches!(
        b.add_cardinality([b0, cont], constraint::CardinalitySense::AtMost, 1, origin),
        Err(builder::Error::InvalidCardinality { .. })
    ));
    assert_eq!(
        b.add_cardinality([b0, b1], constraint::CardinalitySense::AtLeast, 3, origin),
        Err(builder::Error::Unreachable)
    );
}

#[test]
fn builder_validates_indicators_scalars_reachability_and_ties() {
    let mut b = builder::Builder::new();
    let x = b
        .add_var(
            scalar::Bounds::between(dec("0.25"), dec("2.5")).unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let y = b.add_binary().unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));

    // Fractional row over continuous scaled column: 0.5*x + 1.5*y <= 2.25.
    b.add_linear(
        [(x, dec("0.5")), (y, dec("1.5"))],
        scalar::LinearRange::le(dec("2.25")),
        origin,
    )
    .unwrap();
    // Fractional indicator payload on ActiveOn::Zero: y == 0 => 0.5*x >= 0.5.
    b.add_indicator(
        y,
        constraint::ActiveOn::Zero,
        constraint::IndicatorMode::If,
        [(x, dec("0.5"))],
        scalar::LinearRange::ge(dec("0.5")),
        origin,
    )
    .unwrap();

    b.add_level(
        objective::Sense::Maximize,
        [(x, dec("3.5")), (y, dec("7"))],
        dec("1.25"),
        objective::HoldRule::relative(1, 20).unwrap(),
    )
    .unwrap();

    let prob = b.build().unwrap();
    assert!(prob.rescale().is_some());
    assert_eq!(prob.columns().get(x).unwrap().bounds().lower(), 1);
    assert_eq!(prob.columns().get(x).unwrap().bounds().upper(), 10);

    // Check unscaled original point x = 1.5, y = 1 (passes indicator vacuously & linear row).
    let orig_pt = vec![
        number::Rational::new(3, 2).unwrap(),
        number::Rational::one(),
    ];
    let vals = check::check_problem_original(&prob, &orig_pt, check::CheckMode::Integral).unwrap();
    assert_eq!(vals, vec![number::Rational::new(27, 2).unwrap()]);

    // Rejects literal in indicator payload, non-binary literal, and crossed bounds.
    let mut bad = builder::Builder::new();
    let lit = bad.add_binary().unwrap();
    let non_bin = bad.add_integer(0, 2).unwrap();
    assert!(matches!(
        bad.add_indicator(
            lit,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            [(lit, 1), (non_bin, 1)],
            scalar::LinearRange::le(2),
            origin,
        ),
        Err(builder::Error::InvalidIndicator { .. })
    ));
    assert!(matches!(
        bad.add_indicator(
            non_bin,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            [(lit, 1)],
            scalar::LinearRange::le(1),
            origin,
        ),
        Err(builder::Error::InvalidIndicator { .. })
    ));
    assert_eq!(
        bad.add_var(
            scalar::Bounds::between(dec("1.2"), dec("1.8")).unwrap(),
            column::Integrality::Integer,
        ),
        Err(builder::Error::EmptyBounds)
    );
}

#[test]
fn hold_rule_and_value_enforce_exact_checked_invariants() {
    assert!(objective::HoldRule::relative(1, 0).is_err());
    assert!(objective::HoldRule::relative(3, 2).is_err());
    assert!(objective::HoldRule::absolute_i128(-1).is_err());
    assert!(objective::HoldRule::absolute_scalar(dec("-0.1")).is_err());

    let tol = objective::HoldRule::relative(2, 100).unwrap();
    let positive = value::Value::ratio(201, 2).unwrap();
    assert_eq!(
        tol.hold(positive).unwrap(),
        value::Value::ratio(10_251, 100).unwrap()
    );
    let negative = value::Value::ratio(-201, 2).unwrap();
    assert_eq!(
        tol.hold(negative).unwrap(),
        value::Value::ratio(-9_849, 100).unwrap()
    );

    let abs_quarter = objective::HoldRule::absolute_scalar(dec("0.25")).unwrap();
    assert_eq!(
        abs_quarter.hold(value::Value::from(2)).unwrap(),
        value::Value::ratio(9, 4).unwrap()
    );

    let rules = [tol, objective::HoldRule::Exact];
    assert!(
        !objective::HoldRule::dominates(
            &rules,
            &[value::Value::from(992), value::Value::from(6)],
            &[value::Value::from(1000), value::Value::from(5)],
            objective::Order::FirstOpenOnly,
        )
        .unwrap()
    );
    assert!(
        objective::HoldRule::dominates(
            &rules,
            &[value::Value::from(970), value::Value::from(6)],
            &[value::Value::from(1000), value::Value::from(5)],
            objective::Order::FirstOpenOnly,
        )
        .unwrap()
    );

    // Whole values hash and compare identically to i128.
    let w = value::Value::from(123);
    assert_eq!(hashed(&w), hashed(&123_i128));
    assert_eq!(
        value::Value::ratio(6, -4)
            .unwrap()
            .cmp(&value::Value::from(-1)),
        Ordering::Less
    );
    assert_eq!(value::Value::from(i128::MIN).checked_abs(), None);
    assert_eq!(
        value::Value::from(-5).checked_abs(),
        Some(value::Value::from(5))
    );
    assert_eq!(
        value::Value::ratio(-3, 2).unwrap().checked_abs(),
        value::Value::ratio(3, 2)
    );
    assert_eq!(value::Value::ZERO.checked_abs(), Some(value::Value::ZERO));
    assert_eq!(
        value::Value::from(5).checked_abs(),
        Some(value::Value::from(5))
    );
}

struct StubFamily {
    id: lazy::Id,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
}

impl lazy::LazyFamily for StubFamily {
    fn id(&self) -> lazy::Id {
        self.id
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, _: &space::Point, _: &mut lazy::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, pt: &space::Point, _: &mut lazy::Meter) -> Option<space::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _: &space::Relaxed,
        _: &mut Vec<constraint::LinearConstraint>,
        _: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
        None
    }
}

#[test]
fn metadata_keys_families_and_steering_bounds_validate_cleanly() {
    let mut b = builder::Builder::new();
    let free_col = column::Column::sided(
        column::Side::Free,
        column::Side::Free,
        column::Integrality::Continuous,
    )
    .unwrap();
    let x = b.sided(free_col).unwrap();
    let y = b.add_integer(0, 4).unwrap();
    let z = b.add_binary().unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear_domain(vec![(x, 1_000_000)], domain::Range::AtMost(5), origin)
        .unwrap();
    b.add_indicator_domain(
        z,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(y, 1)],
        domain::Range::AtMost(2),
        origin,
    )
    .unwrap();
    b.tie(metadata::TieEntry::new(
        metadata::TieCoordinate::new(0),
        y,
        1,
    ))
    .unwrap();
    assert!(
        b.tie(metadata::TieEntry::new(
            metadata::TieCoordinate::new(0),
            x,
            1
        ))
        .is_err()
    );
    b.annotate(
        metadata::AnnotationKey::ENTITY_OWNER,
        metadata::AnnotationTarget::Columns,
        vec![None, Some(0), None],
    )
    .unwrap();
    b.annotate(
        metadata::AnnotationKey::COVER_SET,
        metadata::AnnotationTarget::Constraints,
        vec![Some(0), None],
    )
    .unwrap();

    let prob = b.build().unwrap();
    assert!(!prob.boxed());
    assert_eq!(prob.columns().free(), 2);
    let steered = prob.steering_bounds();
    assert!(steered.iter().all(Result::is_ok));
    assert_eq!(
        steered.first().unwrap().unwrap(),
        domain::Bounds::new(-(1 << 33), 1 << 33).unwrap()
    );

    let keys = metadata::Keys::new(
        vec![
            Some(metadata::CallerKey::new(7)),
            Some(metadata::CallerKey::new(8)),
            Some(metadata::CallerKey::new(7)),
        ],
        vec![
            Some(metadata::CallerKey::new(1)),
            Some(metadata::CallerKey::new(2)),
        ],
    );
    let keyed = prob.clone().keyed(keys).unwrap();
    assert_eq!(keyed.keys().unique().column(x), None);
    assert_eq!(
        keyed.keys().unique().column(y),
        Some(metadata::CallerKey::new(8))
    );

    let fam = lazy::Families::new(vec![Arc::new(StubFamily {
        id: lazy::Id::new(0),
        support: vec![y],
        owned: vec![z],
    })]);
    let with_fam = prob.clone().with_families(fam).unwrap();
    assert!(with_fam.family_integral(lazy::Id::new(0)));

    let labelled = metadata::Labelled::new(prob, vec!["x", "y", "z"], vec!["lin", "ind"]).unwrap();
    assert_eq!(labelled.column(y), Some(&"y"));
    assert_eq!(labelled.constraint(constraint::Id::new(1)), Some(&"ind"));
    let (unwrapped, col_labels, con_labels) = labelled.into_parts();
    assert_eq!(unwrapped.columns().len(), 3);
    assert_eq!(col_labels, vec!["x", "y", "z"]);
    assert_eq!(con_labels, vec!["lin", "ind"]);
}

#[test]
fn from_scaled_spec_preserves_rescale_grids_and_level_rows() {
    let cols = vec![
        raw::RawColumn::new("x", raw::RawVarKind::Integer, raw::RawBounds::binary()),
        raw::RawColumn::new(
            "y",
            raw::RawVarKind::Integer,
            raw::RawBounds::new(Some(dec("0")), Some(dec("5"))),
        ),
    ];
    let rows = vec![raw::RawRow::at_least(
        "r0",
        vec![(0, dec("1")), (1, dec("1"))],
        dec("1"),
    )];
    let objs = vec![
        raw::RawObjective::minimize("p0", vec![(0, dec("4")), (1, dec("6"))]),
        raw::RawObjective::minimize("p1", vec![(0, dec("1")), (1, dec("-3"))]),
    ];
    let raw_model = raw::RawModel::new("lex", cols, rows, objs).unwrap();
    let spec = scale::ExactScaler::exact().scale(&raw_model, None).unwrap();

    let problem = problem::Problem::from_scaled_spec(&spec).unwrap();
    assert!(problem.rescale().is_some());
    assert_eq!(problem.objectives().objectives().len(), 2);
    let levels: Vec<_> = problem.objectives().levels().collect();
    assert_eq!(levels.len(), 2);

    let (l0_id, l0) = *levels.first().unwrap();
    let (_, l1) = *levels.get(1).unwrap();
    assert_eq!(l0.position(), objective::Position::Earlier);
    assert_eq!(l0.grid(), Some(2));
    assert_eq!(l0.rule(), objective::HoldRule::Exact);
    let hold_id = l0.row().unwrap();
    let hold_c = problem.constraints().get(hold_id).unwrap();
    assert_eq!(hold_c.origin(), constraint::Origin::Level(l0_id));
    assert_eq!(
        hold_c.as_linear().unwrap().range(),
        domain::Range::AtMost(34)
    );
    assert_eq!(l1.position(), objective::Position::Last);
    assert_eq!(l1.grid(), Some(1));
    assert_eq!(l1.row(), None);
}

/// Counts `ERROR` events emitted on the current thread while installed.
struct ErrorCounter(Arc<AtomicUsize>);

impl tracing::Subscriber for ErrorCounter {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::ERROR {
            self.0.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn building_valid_scaled_rows_logs_no_invariant_errors() {
    let errors = Arc::new(AtomicUsize::new(0));
    tracing::subscriber::with_default(ErrorCounter(Arc::clone(&errors)), || {
        let mut b = builder::Builder::new();
        let xs: Vec<column::Id> = (0..8).map(|_| b.add_integer(0, 10).unwrap()).collect();
        let lit = b.add_binary().unwrap();
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        let terms: Vec<_> = xs.iter().map(|&x| (x, dec("0.5"))).collect();
        b.add_linear(terms.clone(), scalar::LinearRange::le(dec("3.5")), origin)
            .unwrap();
        b.add_indicator(
            lit,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            terms,
            scalar::LinearRange::le(dec("2.5")),
            origin,
        )
        .unwrap();
        assert_eq!(errors.load(AtomicOrdering::Relaxed), 0);

        // The counter does observe a genuinely constructed invariant error.
        let _ = invariant::Error::new(&"problem::tests::control");
        assert_eq!(errors.load(AtomicOrdering::Relaxed), 1);
    });
}
