//! Properties of [`postsolve::ForwardMap`] over real multi-rule presolve pipelines.

use std::collections::BTreeSet;

use proptest::prelude::*;
use proptest::strategy::ValueTree as _;

use milp_core::space::{self, coord};
use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::{ablation, policy};
use milp_testkit::oracle;

use crate::{postsolve, record};

/// Structure planted into a random model so that a given family of rules has something to reduce.
#[derive(Clone, Debug)]
enum Plant {
    FixedColumn {
        col: usize,
    },
    SingletonRow {
        col: usize,
        rhs: i64,
    },
    ForcingRow {
        cols: (usize, usize),
    },
    ParallelColumn {
        col: usize,
    },
    ParallelRow {
        row: usize,
        scale: i64,
    },
    ScaledRow {
        row: usize,
        scale: i64,
    },
    Doubleton {
        cols: (usize, usize),
        ratio: i64,
    },
    FreeSlack {
        cols: (usize, usize),
    },
    Indicator {
        literal: usize,
        col: usize,
        active: bool,
    },
    Cardinality {
        cols: (usize, usize),
    },
}

fn arb_plant() -> impl Strategy<Value = Plant> {
    let slot = 0_usize..64;
    let pair = (slot.clone(), slot.clone());
    prop_oneof![
        slot.clone().prop_map(|col| Plant::FixedColumn { col }),
        (slot.clone(), 0_i64..=2).prop_map(|(col, rhs)| Plant::SingletonRow { col, rhs }),
        pair.clone().prop_map(|cols| Plant::ForcingRow { cols }),
        slot.clone().prop_map(|col| Plant::ParallelColumn { col }),
        (slot.clone(), 1_i64..=3).prop_map(|(row, scale)| Plant::ParallelRow { row, scale }),
        (slot.clone(), 2_i64..=6).prop_map(|(row, scale)| Plant::ScaledRow { row, scale }),
        (pair.clone(), 1_i64..=2).prop_map(|(cols, ratio)| Plant::Doubleton { cols, ratio }),
        pair.clone().prop_map(|cols| Plant::FreeSlack { cols }),
        (slot.clone(), slot, any::<bool>()).prop_map(|(literal, col, active)| {
            Plant::Indicator {
                literal,
                col,
                active,
            }
        }),
        pair.prop_map(|cols| Plant::Cardinality { cols }),
    ]
}

impl Plant {
    fn apply(self, spec: &mut oracle::SmallMilp) {
        let width = spec.columns.len();
        let distinct = |(a, b): (usize, usize)| {
            let first = a % width;
            (first, (first + 1 + b % (width - 1)) % width)
        };
        match self {
            Plant::FixedColumn { col } => {
                let column = spec.columns.get_mut(col % width).expect("column");
                column.upper = column.lower;
            }
            Plant::SingletonRow { col, rhs } => spec.rows.push(oracle::RowSpec {
                terms: vec![(col % width, 1)],
                range: domain::Range::AtMost(rhs),
            }),
            Plant::ForcingRow { cols } => {
                let (a, b) = distinct(cols);
                spec.rows.push(oracle::RowSpec {
                    terms: vec![(a, 1), (b, 1)],
                    range: domain::Range::AtMost(column(spec, a).lower + column(spec, b).lower),
                });
            }
            Plant::ParallelColumn { col } => {
                let twin = col % width;
                spec.columns.push(column(spec, twin));
                for row in &mut spec.rows {
                    copy_coeff(&mut row.terms, twin, width);
                }
                for level in &mut spec.objectives {
                    copy_coeff(&mut level.terms, twin, width);
                }
            }
            Plant::ParallelRow { row, scale } => {
                let at = row % spec.rows.len();
                let copy = scaled(spec.rows.get(at).expect("row"), scale);
                spec.rows.push(copy);
            }
            Plant::ScaledRow { row, scale } => {
                let at = row % spec.rows.len();
                let row = spec.rows.get_mut(at).expect("row");
                *row = scaled(row, scale);
            }
            Plant::Doubleton { cols, ratio } => {
                let (a, b) = distinct(cols);
                spec.rows.push(oracle::RowSpec {
                    terms: vec![(a, 1), (b, -ratio)],
                    range: domain::Range::Equal(0),
                });
            }
            Plant::FreeSlack { cols } => {
                let (a, b) = distinct(cols);
                spec.columns.push(oracle::ColumnSpec {
                    lower: -50,
                    upper: 50,
                    kind: problem::column::Integrality::Integer,
                });
                spec.rows.push(oracle::RowSpec {
                    terms: vec![(a, 2), (b, -3), (width, 1)],
                    range: domain::Range::Equal(1),
                });
            }
            Plant::Indicator {
                literal,
                col,
                active,
            } => {
                let (literal, col) = distinct((literal, col));
                make_binary(spec, literal);
                spec.indicators.push(oracle::IndicatorSpec {
                    literal,
                    active_on: if active {
                        problem::constraint::ActiveOn::One
                    } else {
                        problem::constraint::ActiveOn::Zero
                    },
                    mode: problem::constraint::IndicatorMode::If,
                    terms: vec![(col, 1)],
                    range: domain::Range::AtMost(0),
                });
            }
            Plant::Cardinality { cols } => {
                let (a, b) = distinct(cols);
                make_binary(spec, a);
                make_binary(spec, b);
                spec.cardinalities.push(oracle::CardinalitySpec {
                    vars: vec![a, b],
                    sense: problem::constraint::CardinalitySense::AtMost,
                    rhs: 1,
                });
            }
        }
    }
}

fn column(spec: &oracle::SmallMilp, col: usize) -> oracle::ColumnSpec {
    *spec.columns.get(col).expect("column")
}

fn make_binary(spec: &mut oracle::SmallMilp, col: usize) {
    *spec.columns.get_mut(col).expect("column") = oracle::ColumnSpec {
        lower: 0,
        upper: 1,
        kind: problem::column::Integrality::Integer,
    };
}

fn copy_coeff(terms: &mut Vec<(usize, i64)>, from: usize, to: usize) {
    if let Some(&(_, coeff)) = terms.iter().find(|&&(col, _)| col == from) {
        terms.push((to, coeff));
    }
}

fn scaled(row: &oracle::RowSpec, scale: i64) -> oracle::RowSpec {
    oracle::RowSpec {
        terms: row.terms.iter().map(|&(c, a)| (c, a * scale)).collect(),
        range: match row.range {
            domain::Range::AtMost(hi) => domain::Range::AtMost(hi * scale),
            domain::Range::AtLeast(lo) => domain::Range::AtLeast(lo * scale),
            domain::Range::Equal(at) => domain::Range::Equal(at * scale),
            other => other,
        },
    }
}

/// Whether some point in the box meets `range`, as the problem builder demands of every row.
fn reachable(columns: &[oracle::ColumnSpec], terms: &[(usize, i64)], range: domain::Range) -> bool {
    let (least, most) = terms.iter().fold((0, 0), |(least, most), &(col, a)| {
        let spec = columns.get(col).expect("column");
        let (x, y) = (a * spec.lower, a * spec.upper);
        (least + x.min(y), most + x.max(y))
    });
    match range {
        domain::Range::AtMost(hi) => least <= hi,
        domain::Range::AtLeast(lo) => most >= lo,
        domain::Range::Equal(at) => least <= at && at <= most,
        _ => true,
    }
}

pub(super) fn arb_model() -> impl Strategy<Value = oracle::SmallMilp> {
    let column =
        (0_i64..=1, 1_i64..=3, prop::bool::weighted(0.8)).prop_map(|(lower, span, int)| {
            oracle::ColumnSpec {
                lower,
                upper: lower + span,
                kind: if int {
                    problem::column::Integrality::Integer
                } else {
                    problem::column::Integrality::Continuous
                },
            }
        });
    (prop::collection::vec(column, 4..=8), 2_usize..=6)
        .prop_flat_map(|(columns, rows)| {
            let width = columns.len();
            let row = (
                prop::collection::btree_map(0..width, prop_oneof![-3_i64..=-1, 1_i64..=4], 2..=4),
                0_i64..=9,
                0_u8..=5,
            );
            (
                Just(columns),
                prop::collection::vec(row, rows),
                prop::collection::vec(-4_i64..=4, width),
                prop::collection::vec(arb_plant(), 0..=5),
            )
        })
        .prop_map(|(columns, rows, costs, plants)| {
            let rows = rows
                .into_iter()
                .map(|(terms, rhs, sense)| oracle::RowSpec {
                    terms: terms.into_iter().collect(),
                    range: match sense {
                        0 => domain::Range::Equal(rhs.min(4)),
                        1 | 2 => domain::Range::AtLeast(rhs.min(3)),
                        _ => domain::Range::AtMost(rhs + 2),
                    },
                })
                .collect();
            let mut spec = oracle::SmallMilp {
                name: "forward_map".to_owned(),
                columns,
                rows,
                indicators: Vec::new(),
                cardinalities: Vec::new(),
                objectives: vec![oracle::ObjectiveSpec {
                    sense: problem::objective::Sense::Minimize,
                    terms: costs.into_iter().enumerate().filter(|t| t.1 != 0).collect(),
                    offset: 0,
                    hold: oracle::HoldSpec::Exact,
                }],
                ties: Vec::new(),
            };
            for plant in plants {
                plant.apply(&mut spec);
            }
            let columns = &spec.columns;
            spec.rows
                .retain(|row| reachable(columns, &row.terms, row.range));
            spec.indicators
                .retain(|ind| reachable(columns, &ind.terms, ind.range));
            spec
        })
}

/// Rule subset and optional work cap of one presolve pass.
pub(super) type PassSetup = (u16, Option<u64>);

pub(super) fn arb_setup() -> impl Strategy<Value = PassSetup> {
    (
        any::<u16>(),
        prop::option::weighted(0.2, 1_000_u64..400_000),
    )
}

pub(super) const FULL: PassSetup = (u16::MAX, None);

/// One presolve pass, or `None` when it proved the problem infeasible.
fn presolve(
    prob: &problem::Problem,
    (rules, cap): PassSetup,
) -> Option<(problem::Problem, postsolve::Postsolve)> {
    let mut overrides = ablation::AblationOverrides::default();
    for (bit, id) in ablation::PresolveRuleId::ALL.into_iter().enumerate() {
        if rules & (1 << bit) == 0 {
            overrides.disable(ablation::ComponentId::Presolve(id));
        }
    }
    let mut clk = super::test_clock();
    let mut frame = clk.push_frame_sub_ticks(cap.unwrap_or(u64::MAX));
    let out = crate::Presolve::run_with_ablation(
        prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &overrides,
        frame.clock_mut(),
    )
    .expect("presolve");
    match out {
        record::Outcome::Unchanged { postsolve, .. } => Some((prob.clone(), *postsolve)),
        record::Outcome::Reduced(red) => Some((red.problem, red.postsolve)),
        record::Outcome::Stopped(stop) => {
            assert_eq!(stop.reason, clock::StopReason::WorkLimit);
            Some((stop.partial.problem, stop.partial.postsolve))
        }
        record::Outcome::Infeasible { .. } => None,
    }
}

fn cols_of(prob: &problem::Problem) -> Vec<problem::column::Id> {
    prob.columns().iter().map(|(id, _)| id).collect()
}

fn rows_of(prob: &problem::Problem) -> Vec<problem::constraint::Id> {
    prob.constraints().iter().map(|(id, _)| id).collect()
}

/// Checks shape, bijection, and row identity of `fwd` between two problems.
///
/// Every generated constraint carries its own origin tag, so matching tags identify a row
/// independently of the fates.
fn assert_connects(fwd: &postsolve::ForwardMap, orig: &problem::Problem, red: &problem::Problem) {
    assert_eq!(fwd.orig_cols(), orig.columns().len());
    assert_eq!(fwd.orig_rows(), orig.constraints().len());
    assert_eq!(fwd.reduced_cols(), red.columns().len());
    assert_eq!(fwd.reduced_rows(), red.constraints().len());

    let cols: Vec<_> = cols_of(orig)
        .into_iter()
        .filter_map(|c| fwd.col(c.into()).expect("in range"))
        .collect();
    assert!(cols.is_sorted(), "surviving columns keep their order");
    let cols: Vec<_> = cols.into_iter().map(coord::PresolvedCol::id).collect();
    assert_eq!(cols, cols_of(red), "columns must biject");

    let mut hit = BTreeSet::new();
    for id in rows_of(orig) {
        if let Some(to) = fwd.row(id.into()).expect("in range") {
            assert!(hit.insert(to), "two rows map to {to:?}");
            let to = red
                .constraints()
                .get(to.id())
                .expect("reduced row in bounds");
            let from = orig.constraints().get(id).expect("original row");
            assert_eq!(from.origin(), to.origin(), "row {id:?} changed identity");
        }
    }

    let past = coord::OrigCol::new(u32::try_from(fwd.orig_cols()).expect("width"));
    fwd.col(past).expect_err("column past the end");
    let past = coord::OrigRow::new(u32::try_from(fwd.orig_rows()).expect("height"));
    fwd.row(past).expect_err("row past the end");
}

/// Checks `fwd` against the fates of `post`.
fn assert_matches_fates(fwd: &postsolve::ForwardMap, post: &postsolve::Postsolve) {
    let (Some(col_fates), Some(row_fates)) = (post.column_fates(), post.row_fates()) else {
        assert!(post.is_identity() && fwd.is_identity());
        return;
    };
    for (slot, fate) in (0_u32..).zip(col_fates) {
        let to = fwd.col(coord::OrigCol::new(slot)).expect("in range");
        match *fate {
            postsolve::Fate::Kept(red) => assert_eq!(to, Some(red)),
            _ => assert_eq!(to, None),
        }
    }
    for (slot, fate) in (0_u32..).zip(row_fates) {
        let to = fwd.row(coord::OrigRow::new(slot)).expect("in range");
        match *fate {
            postsolve::RowFate::Kept { constraint, .. } => assert_eq!(to, Some(constraint)),
            _ => assert_eq!(to, None),
        }
    }
}

/// Reduced coordinates that are pairwise distinct, so an uncrushed value names its source column.
fn distinct_point(width: usize) -> Vec<i64> {
    (0..width)
        .map(|slot| 1_000 + 7 * i64::try_from(slot).expect("small width"))
        .collect()
}

/// Whether `orig` holds the sum of a merged run rather than its own value.
fn holds_a_run(post: &postsolve::Postsolve, orig: coord::OrigCol) -> bool {
    post.records()
        .iter()
        .any(|rec| matches!(rec, record::Record::ColumnsMerged { into, .. } if *into == orig.id()))
}

/// Checks that uncrushing carries each reduced coordinate to the column `fwd` maps onto it.
fn assert_matches_uncrush(fwd: &postsolve::ForwardMap, post: &postsolve::Postsolve) {
    let point = distinct_point(fwd.reduced_cols());
    let exact: Vec<_> = point.iter().map(|&v| number::Rational::from(v)).collect();
    let lifted = post.uncrush_rational(&exact).expect("uncrush");
    let integral = post.try_uncrush(&space::Point::new(point)).ok();
    let lowered = post.crush_rational(&lifted).expect("crush");
    assert_eq!(lowered, exact, "crush inverts uncrush");
    for (slot, value) in lifted.iter().enumerate() {
        let orig = coord::OrigCol::new(u32::try_from(slot).expect("slot"));
        let Some(red) = fwd.col(orig).expect("in range") else {
            continue;
        };
        assert_eq!(post.is_merged_rep(orig), holds_a_run(post, orig));
        if holds_a_run(post, orig) {
            assert_eq!(post.unmerged_original_column(red), None);
            continue;
        }
        assert_eq!(post.unmerged_original_column(red), Some(orig));
        assert_eq!(Some(value), exact.get(red.slot()));
        if let Some(integral) = &integral {
            let integral = integral.value(orig.id()).map(number::Rational::from);
            assert_eq!(integral.as_ref(), Some(value));
        }
    }
}

pub(super) fn checked_pass(
    prob: &problem::Problem,
    setup: PassSetup,
) -> Option<(
    problem::Problem,
    postsolve::Postsolve,
    postsolve::ForwardMap,
)> {
    let (red, post) = presolve(prob, setup)?;
    let fwd = post.forward().expect("forward");
    assert_connects(&fwd, prob, &red);
    assert_matches_fates(&fwd, &post);
    assert_matches_uncrush(&fwd, &post);
    Some((red, post, fwd))
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn forward_agrees_with_postsolve(spec in arb_model(), setup in arb_setup()) {
        let prob = spec.to_problem().expect("valid model");
        checked_pass(&prob, FULL);
        checked_pass(&prob, setup);
    }

    #[test]
    fn composition_matches_chained_passes(
        spec in arb_model(),
        first in arb_setup(),
        second in arb_setup(),
    ) {
        let prob = spec.to_problem().expect("valid model");
        let Some((red1, post1, fwd1)) = checked_pass(&prob, first) else {
            return Ok(());
        };
        let Some((red2, post2, fwd2)) = checked_pass(&red1, second) else {
            return Ok(());
        };
        let both = fwd1.compose(&fwd2).expect("compose");
        assert_connects(&both, &prob, &red2);

        let exact: Vec<_> = distinct_point(red2.columns().len())
            .into_iter()
            .map(number::Rational::from)
            .collect();
        let middle = post2.uncrush_rational(&exact).expect("second uncrush");
        let lifted = post1.uncrush_rational(&middle).expect("first uncrush");
        for orig in cols_of(&prob).into_iter().map(coord::OrigCol::from) {
            let mid = fwd1.col(orig).expect("in range");
            let mid = mid.map(|mid| coord::OrigCol::from(mid.id()));
            let end = both.col(orig).expect("in range");
            prop_assert_eq!(end, mid.and_then(|mid| fwd2.col(mid).expect("in range")));
            if let (Some(mid), Some(end)) = (mid, end)
                && !holds_a_run(&post1, orig)
                && !holds_a_run(&post2, mid)
            {
                prop_assert_eq!(lifted.get(orig.slot()), exact.get(end.slot()));
                prop_assert!(lifted.get(orig.slot()).is_some());
            }
        }
        for orig in rows_of(&prob).into_iter().map(coord::OrigRow::from) {
            let mid = fwd1.row(orig).expect("in range");
            let mid = mid.map(|mid| coord::OrigRow::from(mid.id()));
            let end = both.row(orig).expect("in range");
            prop_assert_eq!(end, mid.and_then(|mid| fwd2.row(mid).expect("in range")));
        }

        let identity = |p: &problem::Problem| {
            postsolve::ForwardMap::identity(p.columns().len(), p.constraints().len())
                .expect("identity")
        };
        prop_assert_eq!(&identity(&prob).compose(&fwd1).expect("left unit"), &fwd1);
        prop_assert_eq!(&fwd1.compose(&identity(&red1)).expect("right unit"), &fwd1);
        if let Some((red3, _, fwd3)) = checked_pass(&red2, FULL) {
            let left = both.compose(&fwd3).expect("left grouping");
            let right = fwd1
                .compose(&fwd2.compose(&fwd3).expect("inner"))
                .expect("right grouping");
            prop_assert_eq!(&left, &right);
            assert_connects(&left, &prob, &red3);
        }
    }

    #[test]
    fn forward_rejects_a_foreign_reduced_problem(spec in arb_model(), setup in arb_setup()) {
        let prob = spec.to_problem().expect("valid model");
        let Some((red, post, fwd)) = checked_pass(&prob, setup) else {
            return Ok(());
        };
        if post.is_identity() {
            return Ok(());
        }
        let mut wider = problem::builder::Builder::new();
        for _ in 0..=red.columns().len() {
            wider.add_binary().expect("binary");
        }
        let wider = wider.build().expect("wider");
        post.with_reduced(&wider).forward().expect_err("foreign width");
        let mismatched = postsolve::ForwardMap::identity(
            red.columns().len(),
            red.constraints().len() + 1,
        )
        .expect("identity");
        fwd.compose(&mismatched).expect_err("foreign height");
    }
}

/// The properties above are only worth their name if the generator reaches every fate.
#[test]
fn generated_pipelines_reach_every_fate() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let mut seen = BTreeSet::new();
    for _ in 0..400 {
        let spec = arb_model().new_tree(&mut runner).expect("tree").current();
        let first = arb_setup().new_tree(&mut runner).expect("tree").current();
        let prob = spec.to_problem().expect("valid model");
        let Some((red, post, fwd)) = checked_pass(&prob, first) else {
            seen.insert("infeasible");
            continue;
        };
        for fate in post.column_fates().unwrap_or_default() {
            seen.insert(match fate {
                postsolve::Fate::Kept(_) => "col kept",
                postsolve::Fate::Fixed { .. } => "col fixed",
                postsolve::Fate::Merged { .. } => "col merged",
                postsolve::Fate::MergedEliminated { .. } => "col merged, then eliminated",
                postsolve::Fate::Substituted(_) => "col substituted",
            });
        }
        for fate in post.row_fates().unwrap_or_default() {
            seen.insert(match fate {
                postsolve::RowFate::Kept { .. } => "row kept",
                postsolve::RowFate::Removed => "row removed",
                postsolve::RowFate::Joined { .. } => "row joined",
            });
        }
        if post.is_identity() {
            seen.insert("unchanged");
        }
        let mapped = rows_of(&prob)
            .into_iter()
            .filter(|&r| fwd.row(r.into()).expect("in range").is_some())
            .count();
        if mapped < fwd.reduced_rows() {
            seen.insert("row synthesized");
        }
        if fwd.reduced_cols() > 0
            && !fwd.is_identity()
            && let Some((_, _, next)) = checked_pass(&red, FULL)
            && next.reduced_cols() > 0
            && !next.is_identity()
        {
            seen.insert("two reducing passes");
        }
    }
    let wanted = BTreeSet::from([
        "infeasible",
        "unchanged",
        "col kept",
        "col fixed",
        "col merged",
        "col merged, then eliminated",
        "col substituted",
        "row kept",
        "row removed",
        "row joined",
        "row synthesized",
        "two reducing passes",
    ]);
    assert_eq!(seen, wanted);
}
