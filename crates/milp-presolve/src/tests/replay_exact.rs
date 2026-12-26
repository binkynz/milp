//! Replay accepts every log presolve emits and rejects forged bookkeeping records.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use proptest::prelude::*;

use milp_core::{domain, problem, space};
use milp_model::kernel::structure;
use milp_model::{ablation, policy};
use milp_testkit::oracle;

use super::rule_contracts;
use crate::{record, replay};

type Col = (i64, i64, problem::column::Integrality);
type Row = (Vec<(usize, i64)>, domain::Range);

const INT: problem::column::Integrality = problem::column::Integrality::Integer;
const CONT: problem::column::Integrality = problem::column::Integrality::Continuous;

fn between(lo: i64, hi: i64) -> domain::Range {
    domain::Range::Between(domain::Between::new(lo, hi).unwrap())
}

fn model(cols: &[Col], rows: Vec<Row>, objective: Vec<(usize, i64)>) -> oracle::SmallMilp {
    rule_contracts::small_spec(cols, rows, Vec::new(), Vec::new(), objective)
}

/// Log and contradiction of presolving `prob` without the rules in `off`.
fn presolve(
    prob: &problem::Problem,
    off: &[ablation::PresolveRuleId],
) -> (Vec<record::Record>, Option<record::Contradiction>) {
    let mut rules = ablation::AblationOverrides::default();
    for &id in off {
        rules.disable(ablation::ComponentId::Presolve(id));
    }
    let outcome = crate::Presolve::run_with_ablation(
        prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &rules,
        &mut rule_contracts::test_clock(),
    )
    .unwrap();
    match outcome {
        record::Outcome::Reduced(reduced) => {
            assert!(
                !reduced
                    .postsolve
                    .records()
                    .iter()
                    .any(record::Record::is_bookkeeping),
                "postsolve must not carry bookkeeping"
            );
            (reduced.records, None)
        }
        record::Outcome::Infeasible {
            contradiction,
            records,
            ..
        } => (records, Some(contradiction)),
        _ => (Vec::new(), None),
    }
}

fn check(
    prob: &problem::Problem,
    records: &[record::Record],
    contradiction: Option<&record::Contradiction>,
) -> Result<replay::ReplayReport, replay::ReplayError> {
    replay::verify_replay(
        prob,
        records,
        contradiction,
        &mut rule_contracts::test_clock(),
    )
}

/// Presolves `spec` without `off`, requires replay to accept the log, and returns it.
fn assert_replays(
    spec: &oracle::SmallMilp,
    off: &[ablation::PresolveRuleId],
) -> (Vec<record::Record>, Option<record::Contradiction>) {
    let prob = spec.to_problem().unwrap();
    let (records, contradiction) = presolve(&prob, off);
    if let Err(e) = check(&prob, &records, contradiction.as_ref()) {
        panic!("{e:?} without {off:?} on {spec:?}\n{records:?} {contradiction:?}");
    }
    (records, contradiction)
}

/// Asserts that the log has a record matching `needs` that some later record matching `then` needs:
/// without the former, replay rejects.
fn assert_needed(
    spec: &oracle::SmallMilp,
    off: &[ablation::PresolveRuleId],
    needs: fn(&record::Record) -> bool,
    then: fn(&record::Record) -> bool,
) {
    let (records, contradiction) = assert_replays(spec, off);
    let first = records.iter().position(needs).expect("bookkeeping record");
    assert!(
        records.iter().skip(first).any(then),
        "no dependent record in {records:?}"
    );
    let stripped: Vec<_> = records.iter().filter(|r| !needs(r)).cloned().collect();
    let prob = spec.to_problem().unwrap();
    assert!(
        matches!(
            check(&prob, &stripped, contradiction.as_ref()),
            Err(replay::ReplayError::InvalidRecord { .. })
        ),
        "replay guessed an unlogged change in {stripped:?}"
    );
}

const fn is_side_drop(r: &record::Record) -> bool {
    matches!(r, record::Record::RowSideDropped { .. })
}

const fn is_fold(r: &record::Record) -> bool {
    matches!(r, record::Record::RowFolded { .. })
}

const fn is_tightened(r: &record::Record) -> bool {
    matches!(r, record::Record::CoefficientTightened { .. })
}

const fn is_slack_fold(r: &record::Record) -> bool {
    matches!(r, record::Record::SlackFolded { .. })
}

#[test]
fn clique_side_drop_before_slack_fold_replays() {
    let spec = model(
        &[(0, 1, CONT), (0, 1, INT), (0, 1, INT)],
        vec![
            (vec![(0, 3), (1, 3), (2, 1)], between(4, 7)),
            (vec![(0, 3), (1, 1), (2, -2)], domain::Range::AtMost(0)),
        ],
        Vec::new(),
    );
    assert_needed(&spec, &[], is_side_drop, is_slack_fold);
}

#[test]
fn clique_side_drop_before_row_scaling_replays() {
    let spec = model(
        &[
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, CONT),
            (0, 3, INT),
        ],
        vec![
            (vec![(1, 2), (2, 2), (3, -4)], between(-5, 2)),
            (vec![(1, 1), (2, -1)], between(0, 1)),
        ],
        vec![(3, 1)],
    );
    assert_needed(&spec, &[], is_side_drop, |r| {
        matches!(r, record::Record::RowScaled { .. })
    });
}

#[test]
fn clique_side_drop_before_coefficient_tightening_replays() {
    let spec = model(
        &[
            (0, 1, INT),
            (0, 1, CONT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
        ],
        vec![
            (vec![(1, -2), (2, 1), (3, 3)], between(1, 3)),
            (vec![(0, -1), (2, -1), (4, 1)], domain::Range::Equal(0)),
            (vec![(2, -1), (3, -1)], domain::Range::Equal(-1)),
        ],
        Vec::new(),
    );
    assert_replays(&spec, &[]);
    let spec = model(
        &[(0, 1, INT), (0, 1, INT), (0, 1, INT)],
        vec![
            (vec![(0, -1), (2, 1)], domain::Range::AtLeast(0)),
            (vec![(0, -4), (2, 3)], between(-1, 0)),
        ],
        Vec::new(),
    );
    assert_needed(
        &spec,
        &[ablation::PresolveRuleId::Probing],
        is_side_drop,
        is_tightened,
    );
}

#[test]
fn clique_side_drop_without_clean_replays() {
    let off = [ablation::PresolveRuleId::Clean];
    let spec = model(
        &[(0, 4, CONT), (0, 1, INT), (0, 1, INT)],
        vec![
            (vec![(0, -1), (1, 1), (2, 3)], domain::Range::AtLeast(1)),
            (vec![(0, 1), (1, 4), (2, -1)], between(2, 8)),
        ],
        Vec::new(),
    );
    assert_replays(&spec, &off);
    let spec = model(
        &[(0, 1, INT), (0, 1, CONT), (0, 1, INT)],
        vec![
            (vec![(0, -3), (1, -1), (2, 1)], domain::Range::Equal(0)),
            (vec![(0, 2), (1, 1), (2, -1)], between(0, 7)),
        ],
        Vec::new(),
    );
    assert_replays(&spec, &off);
}

#[test]
fn partly_folded_row_before_scaled_substitution_replays() {
    let spec = model(
        &[(0, 1, INT), (0, 3, CONT), (0, 1, INT), (0, 3, CONT)],
        vec![
            (vec![(1, -1), (2, 1), (3, -5)], domain::Range::Equal(-2)),
            (
                vec![(0, 3), (1, 1), (2, -3), (3, 1)],
                domain::Range::Equal(3),
            ),
        ],
        vec![(1, -1), (3, -1)],
    );
    assert_needed(&spec, &[ablation::PresolveRuleId::Clique], is_fold, |r| {
        matches!(r, record::Record::ScaledSubstituted { denom: 2, .. })
    });
}

#[test]
fn partly_folded_row_before_row_merge_replays() {
    let spec = model(
        &[(0, 1, CONT), (-1, 2, INT), (-1, 1, INT)],
        vec![
            (vec![(0, -5), (2, 3)], between(0, 1)),
            (vec![(0, -2), (1, 1)], domain::Range::AtLeast(0)),
            (vec![(0, -2), (1, -1), (2, 3)], domain::Range::AtLeast(2)),
            (vec![(0, 5), (2, -2)], domain::Range::Equal(1)),
        ],
        Vec::new(),
    );
    assert_replays(&spec, &[ablation::PresolveRuleId::Clique]);
}

#[test]
fn partly_folded_row_before_coefficient_tightening_replays() {
    let spec = model(
        &[(1, 2, CONT), (0, 1, CONT), (1, 3, INT), (0, 3, INT)],
        vec![
            (vec![(0, 5), (1, -2), (2, -2)], domain::Range::AtLeast(0)),
            (vec![(0, 2), (2, 3), (3, -3)], domain::Range::AtMost(-1)),
        ],
        vec![(1, -1), (2, -1)],
    );
    assert_replays(&spec, &[ablation::PresolveRuleId::Clique]);
}

#[test]
fn clique_tightening_that_makes_the_row_a_clique_replays() {
    // `4x0 + 2x1 + 3x3 <= 5` first drops to `2x0 + 2x1 + 3x3 <= 3`, itself a clique that absorbs
    // the cardinality clique behind the second step.
    let spec = rule_contracts::small_spec(
        &[
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 3, CONT),
        ],
        vec![
            (vec![(0, 1)], domain::Range::AtMost(1)),
            (vec![(1, 2), (3, 3), (4, -2)], domain::Range::AtMost(1)),
            (vec![(4, 1), (0, 2)], domain::Range::Equal(2)),
        ],
        vec![oracle::IndicatorSpec {
            literal: 3,
            active_on: problem::constraint::ActiveOn::Zero,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(0, 1)],
            range: domain::Range::AtMost(0),
        }],
        vec![(
            vec![0, 1, 2, 3],
            problem::constraint::CardinalitySense::AtMost,
            1,
        )],
        vec![(1, -1), (4, 1)],
    );
    let off = [ablation::PresolveRuleId::Indicator];
    let (records, _) = assert_replays(&spec, &off);
    assert_eq!(records.iter().filter(|r| is_tightened(r)).count(), 2);
    // Cliques justify a coefficient only inside a logged pass.
    assert_needed(
        &spec,
        &off,
        |r| matches!(r, record::Record::CliquePassStarted),
        is_tightened,
    );
}

#[test]
fn contradiction_in_block_with_settled_rows_is_confirmed() {
    let spec = model(
        &[
            (1, 2, INT),
            (1, 5, INT),
            (-1, 0, INT),
            (1, 4, INT),
            (0, 3, INT),
            (1, 3, INT),
        ],
        vec![
            (vec![(0, 1), (1, 1), (2, 1)], domain::Range::AtLeast(0)),
            (vec![(1, 1), (2, 1)], domain::Range::Equal(0)),
            (vec![(1, 1), (3, -1)], domain::Range::AtMost(0)),
            (vec![(2, 4)], between(0, 1)),
        ],
        Vec::new(),
    );
    let (_, contradiction) = assert_replays(
        &spec,
        &[
            ablation::PresolveRuleId::Clean,
            ablation::PresolveRuleId::ParallelRows,
            ablation::PresolveRuleId::DualFix,
            ablation::PresolveRuleId::Clique,
        ],
    );
    assert!(matches!(
        contradiction,
        Some(record::Contradiction::Row { .. })
    ));
}

#[test]
fn contradiction_on_equivalence_row_is_confirmed() {
    let spec = model(
        &[(0, 1, INT); 6],
        vec![
            (vec![(0, 2), (1, -1), (5, 2)], domain::Range::Equal(0)),
            (vec![(2, 1), (4, -4), (5, 1)], domain::Range::Equal(-1)),
            (vec![(0, 3), (4, -2)], between(0, 3)),
        ],
        vec![(1, 1), (2, -1)],
    );
    let (_, contradiction) = assert_replays(
        &spec,
        &[
            ablation::PresolveRuleId::Clean,
            ablation::PresolveRuleId::Indicator,
            ablation::PresolveRuleId::ParallelRows,
            ablation::PresolveRuleId::DualFix,
            ablation::PresolveRuleId::Probing,
            ablation::PresolveRuleId::ImplicationScc,
        ],
    );
    assert!(matches!(
        contradiction,
        Some(record::Contradiction::Column { row: None, .. })
    ));
}

#[test]
fn contradiction_on_indicator_shadow_row_is_confirmed() {
    for (payload, objective) in [
        (vec![(3, -1), (1, -1)], vec![(2, -1), (3, -1), (4, -2)]),
        (vec![(2, -1), (1, -1)], vec![(2, -1), (4, -2)]),
    ] {
        let spec = rule_contracts::small_spec(
            &[
                (0, 1, INT),
                (0, 1, INT),
                (0, 1, INT),
                (0, 3, CONT),
                (0, 3, CONT),
            ],
            vec![
                (vec![(4, 3), (1, 3), (2, -1)], domain::Range::AtLeast(5)),
                (vec![(4, 3), (2, 1)], domain::Range::AtMost(4)),
                (vec![(4, 2), (0, 3), (1, 3)], domain::Range::Equal(6)),
            ],
            vec![oracle::IndicatorSpec {
                literal: 0,
                active_on: problem::constraint::ActiveOn::Zero,
                mode: problem::constraint::IndicatorMode::If,
                terms: payload,
                range: domain::Range::Equal(0),
            }],
            vec![(
                vec![0, 1, 2],
                problem::constraint::CardinalitySense::AtMost,
                1,
            )],
            objective,
        );
        let (_, contradiction) = assert_replays(&spec, &[]);
        assert!(contradiction.is_some());
    }
}

#[test]
fn scaled_equivalence_row_before_clique_tightening_replays() {
    // The equivalence row of columns 0 and 3 becomes an exactly-one clique only once scaled.
    let spec = model(
        &[
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 2, CONT),
        ],
        vec![
            (vec![(3, 1), (5, 2)], domain::Range::Equal(3)),
            (
                vec![(0, -1), (1, -2), (3, 1), (4, 2)],
                domain::Range::Equal(-1),
            ),
            (
                vec![(0, 2), (1, 1), (2, 4), (4, -1)],
                domain::Range::AtMost(3),
            ),
        ],
        vec![(2, -1), (5, -1)],
    );
    assert_needed(
        &spec,
        &[],
        |r| matches!(r, record::Record::SyntheticRowChanged { .. }),
        is_tightened,
    );
}

fn iff(
    literal: usize,
    active_on: problem::constraint::ActiveOn,
    terms: &[(usize, i64)],
    range: domain::Range,
) -> oracle::IndicatorSpec {
    oracle::IndicatorSpec {
        literal,
        active_on,
        mode: problem::constraint::IndicatorMode::Iff,
        terms: terms.to_vec(),
        range,
    }
}

#[test]
fn removed_equivalence_row_is_logged() {
    let spec = rule_contracts::small_spec(
        &[(0, 1, INT); 6],
        vec![(
            vec![(0, 1), (2, 2), (3, 1), (5, -2)],
            domain::Range::Equal(0),
        )],
        vec![iff(
            1,
            problem::constraint::ActiveOn::One,
            &[(0, 1)],
            domain::Range::AtMost(0),
        )],
        Vec::new(),
        vec![(3, -1), (5, 2)],
    );
    let (records, _) = assert_replays(&spec, &[]);
    assert!(
        records.iter().any(|r| matches!(
            r,
            record::Record::SyntheticRowChanged {
                change: record::SyntheticRowChange::Removed,
                ..
            }
        )),
        "{records:?}"
    );
}

#[test]
fn contradiction_on_one_of_two_violated_indicators_is_confirmed() {
    // The conflict names the last indicator although the first is violated too.
    let first = rule_contracts::small_spec(
        &[(0, 1, INT), (0, 1, INT), (0, 1, INT), (0, 2, INT)],
        vec![(vec![(0, 1), (2, 1), (3, 1)], domain::Range::AtMost(0))],
        vec![
            iff(
                2,
                problem::constraint::ActiveOn::One,
                &[(1, 1), (3, 1)],
                domain::Range::Equal(1),
            ),
            iff(
                1,
                problem::constraint::ActiveOn::One,
                &[(0, 1)],
                domain::Range::AtMost(0),
            ),
            iff(
                1,
                problem::constraint::ActiveOn::Zero,
                &[(2, 1)],
                domain::Range::AtMost(0),
            ),
        ],
        Vec::new(),
        Vec::new(),
    );
    let second = rule_contracts::small_spec(
        &[(0, 1, INT), (0, 1, INT), (0, 1, INT), (0, 2, INT)],
        vec![(vec![(0, 2), (3, -3)], between(-2, -1))],
        vec![
            iff(
                0,
                problem::constraint::ActiveOn::Zero,
                &[(1, 1), (2, 1)],
                between(1, 2),
            ),
            iff(
                2,
                problem::constraint::ActiveOn::One,
                &[(3, -2)],
                domain::Range::AtLeast(-4),
            ),
            iff(
                2,
                problem::constraint::ActiveOn::Zero,
                &[(3, -2)],
                domain::Range::AtLeast(-3),
            ),
        ],
        Vec::new(),
        Vec::new(),
    );
    for spec in [first, second] {
        let (_, contradiction) = assert_replays(&spec, &[]);
        assert!(matches!(
            contradiction,
            Some(record::Contradiction::Row {
                row: record::RowRef::Original(id),
                ..
            }) if id.slot() == 3
        ));
    }
}

#[test]
fn cover_contradiction_on_row_settled_while_probing_is_confirmed() {
    let spec = rule_contracts::small_spec(
        &[(0, 1, INT), (0, 1, INT), (0, 1, INT), (0, 3, CONT)],
        vec![
            (vec![(2, -2), (3, 3)], domain::Range::Equal(0)),
            (vec![(2, 1)], domain::Range::AtMost(0)),
            (vec![(3, 3), (2, -2)], domain::Range::AtLeast(1)),
        ],
        vec![oracle::IndicatorSpec {
            literal: 0,
            active_on: problem::constraint::ActiveOn::One,
            mode: problem::constraint::IndicatorMode::If,
            terms: vec![(1, -1)],
            range: domain::Range::Equal(0),
        }],
        vec![(
            vec![0, 1, 2],
            problem::constraint::CardinalitySense::AtMost,
            1,
        )],
        vec![(2, 1), (3, -3)],
    );
    let (_, contradiction) = assert_replays(
        &spec,
        &[
            ablation::PresolveRuleId::Clean,
            ablation::PresolveRuleId::Indicator,
            ablation::PresolveRuleId::TightenCoeff,
            ablation::PresolveRuleId::ParallelRows,
            ablation::PresolveRuleId::ParallelCols,
            ablation::PresolveRuleId::DualFix,
            ablation::PresolveRuleId::Clique,
            ablation::PresolveRuleId::LinkGubs,
            ablation::PresolveRuleId::TrivialComponents,
        ],
    );
    assert!(matches!(
        contradiction,
        Some(record::Contradiction::DisjunctiveCover { .. })
    ));
}

#[test]
fn contradictions_from_the_last_clique_pass_are_confirmed() {
    // Closing the implications of the pass gives the conflict, but only on the final state itself:
    // reducing that state further fixes the column they are about.
    let closure = model(
        &[(0, 1, INT), (0, 3, INT), (0, 1, INT)],
        vec![
            (vec![(0, -1), (1, 4), (2, -1)], domain::Range::Equal(2)),
            (vec![(0, -4), (1, 1), (2, 1)], domain::Range::AtLeast(0)),
            (vec![(1, 3), (2, 1)], domain::Range::Equal(2)),
        ],
        Vec::new(),
    );
    let (_, contradiction) = assert_replays(
        &closure,
        &[
            ablation::PresolveRuleId::Clean,
            ablation::PresolveRuleId::Indicator,
            ablation::PresolveRuleId::TightenCoeff,
            ablation::PresolveRuleId::ParallelRows,
            ablation::PresolveRuleId::SubstEq,
            ablation::PresolveRuleId::LinkGubs,
            ablation::PresolveRuleId::Probing,
        ],
    );
    assert!(contradiction.is_some());

    // Probing needs implications that the final state no longer yields.
    let probe = rule_contracts::small_spec(
        &[
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, INT),
            (0, 1, CONT),
            (0, 1, INT),
            (0, 3, CONT),
        ],
        vec![
            (vec![(0, 1), (1, 1), (4, 3)], domain::Range::Equal(2)),
            (vec![(0, 1), (1, -1)], between(-1, 0)),
            (vec![(2, 1), (3, -2)], domain::Range::AtLeast(-1)),
        ],
        vec![iff(
            1,
            problem::constraint::ActiveOn::One,
            &[(3, 3)],
            domain::Range::AtLeast(2),
        )],
        vec![(vec![1, 2], problem::constraint::CardinalitySense::AtMost, 1)],
        Vec::new(),
    );
    let (_, contradiction) = assert_replays(
        &probe,
        &[
            ablation::PresolveRuleId::Clean,
            ablation::PresolveRuleId::Indicator,
            ablation::PresolveRuleId::ParallelCols,
            ablation::PresolveRuleId::ImplicationScc,
        ],
    );
    assert!(matches!(
        contradiction,
        Some(record::Contradiction::ProbeBothInfeasible { .. })
    ));
}

#[test]
fn probe_contradiction_beside_a_violated_row_is_confirmed() {
    use problem::constraint;

    let one = constraint::ActiveOn::One;
    let zero = constraint::ActiveOn::Zero;
    // Fixings from implications violate a row that the probed column is not in.
    let first = rule_contracts::small_spec(
        &[(0, 1, INT); 6],
        vec![
            (vec![(0, -2), (2, 1), (4, -2)], domain::Range::AtLeast(-2)),
            (vec![(0, 1), (2, 1), (4, 2)], domain::Range::AtLeast(2)),
            (vec![(0, -1), (4, 1)], domain::Range::AtLeast(0)),
        ],
        vec![
            iff(0, one, &[(1, 1)], domain::Range::AtLeast(0)),
            iff(0, one, &[(1, 1), (2, 1), (5, 1)], domain::Range::AtLeast(2)),
            iff(2, one, &[(3, -1), (4, 1), (5, 1)], domain::Range::AtMost(0)),
        ],
        vec![(vec![0, 1], constraint::CardinalitySense::AtMost, 1)],
        Vec::new(),
    );
    let second = rule_contracts::small_spec(
        &[(0, 1, INT); 6],
        vec![
            (vec![(0, 1), (1, 1), (5, 1)], domain::Range::AtLeast(2)),
            (vec![(1, 1), (2, 1), (4, -2)], domain::Range::Equal(-1)),
        ],
        vec![
            iff(2, zero, &[(1, 1)], domain::Range::AtMost(0)),
            iff(1, zero, &[(2, 1), (5, 1)], domain::Range::AtMost(0)),
            iff(
                2,
                one,
                &[(1, -2), (3, -2), (5, -2)],
                domain::Range::AtMost(-6),
            ),
        ],
        Vec::new(),
        vec![(0, 1)],
    );
    for (spec, off) in [
        (first, vec![ablation::PresolveRuleId::Clean]),
        (second, Vec::new()),
    ] {
        let (_, contradiction) = assert_replays(&spec, &off);
        assert!(matches!(
            contradiction,
            Some(record::Contradiction::ProbeBothInfeasible { .. })
        ));
    }
}

fn lit(column: u32) -> structure::BinaryLiteral {
    structure::BinaryLiteral {
        column: problem::column::Id::new(column),
        polarity: structure::BinaryPolarity::One,
    }
}

fn drop_side(row: u32, side: domain::Side, cliques: &[(u32, &[u32])]) -> record::Record {
    record::Record::RowSideDropped {
        row: problem::constraint::Id::new(row),
        side,
        cliques: cliques
            .iter()
            .map(|&(support, members)| record::CliqueSupport {
                row: problem::constraint::Id::new(support),
                members: members.iter().copied().map(lit).collect(),
            })
            .collect(),
    }
}

#[test]
fn forged_side_drops_are_rejected() {
    let upper = domain::Side::Upper;
    let lower = domain::Side::Lower;
    // Rows 0 and 1 hold the clique {0, 1}, row 2 holds {2, 3}, row 3 holds none.
    let prob = model(
        &[(0, 1, INT); 4],
        vec![
            (vec![(0, 1), (1, 1)], between(-1, 1)),
            (vec![(0, 2), (1, 2), (2, 1)], between(1, 3)),
            (vec![(2, 1), (3, 1)], between(0, 1)),
            (vec![(0, 1), (1, 1), (2, 1), (3, 1)], between(1, 3)),
        ],
        vec![(0, 1)],
    )
    .to_problem()
    .unwrap();
    let removed = record::Record::RowRemoved {
        row: problem::constraint::Id::new(0),
    };
    let valid = drop_side(1, upper, &[(0, &[0, 1])]);

    let accepted = [
        vec![valid.clone()],
        vec![drop_side(3, upper, &[(0, &[0, 1]), (2, &[2, 3])])],
        // Column bounds alone imply the lower side of row 0.
        vec![drop_side(0, lower, &[])],
        // One backing row may serve several drops.
        vec![valid.clone(), drop_side(3, upper, &[(0, &[0, 1])])],
    ];
    for records in &accepted {
        let res = check(&prob, records, None);
        assert!(res.is_ok(), "{res:?} on {records:?}");
    }

    let rejected = [
        // The side is not implied, or not without the clique.
        vec![drop_side(1, lower, &[(0, &[0, 1])])],
        vec![drop_side(1, upper, &[])],
        // The support does not exclude the pair, is the row itself, or does not exist.
        vec![drop_side(1, upper, &[(3, &[0, 1])])],
        vec![drop_side(1, upper, &[(1, &[0, 1])])],
        vec![drop_side(1, upper, &[(9, &[0, 1])])],
        vec![drop_side(1, upper, &[(0, &[0, 2])])],
        // Cliques overlap, or a member is missing from the row.
        vec![drop_side(3, upper, &[(0, &[0, 1]), (1, &[0, 1])])],
        vec![drop_side(1, upper, &[(2, &[2, 3])])],
        // The side is gone, the support is dead, or the row is dead.
        vec![valid.clone(), valid.clone()],
        vec![removed.clone(), valid.clone()],
        vec![removed, drop_side(0, lower, &[])],
        // A weakened row backs nothing, and a backing row keeps its sides.
        vec![drop_side(0, lower, &[]), valid.clone()],
        vec![valid, drop_side(0, upper, &[(1, &[0, 1])])],
    ];
    for records in &rejected {
        assert_eq!(
            check(&prob, records, None),
            Err(replay::ReplayError::InvalidRecord {
                index: records.len() - 1
            }),
            "{records:?}"
        );
    }
}

#[test]
fn forged_row_folds_are_rejected() {
    let prob = model(
        &[(0, 1, INT); 3],
        vec![(vec![(0, 1), (1, 1), (2, 1)], between(1, 2))],
        vec![(0, 1)],
    )
    .to_problem()
    .unwrap();
    let row = problem::constraint::Id::new(0);
    let fixed = record::Record::ColumnFixed {
        column: problem::column::Id::new(0),
        value: 1,
        fixing: record::Fixing::Dual,
        witness: None,
    };
    let fold = record::Record::RowFolded {
        row: record::RowRef::Original(row),
    };
    assert!(check(&prob, &[fixed.clone(), fold.clone()], None).is_ok());
    for records in [
        vec![fold.clone()],
        vec![fixed.clone(), fold.clone(), fold.clone()],
        vec![fixed, record::Record::RowRemoved { row }, fold],
    ] {
        assert_eq!(
            check(&prob, &records, None),
            Err(replay::ReplayError::InvalidRecord {
                index: records.len() - 1
            }),
            "{records:?}"
        );
    }
}

#[test]
fn forged_synthetic_row_steps_are_rejected() {
    let prob = model(
        &[(0, 1, INT); 2],
        vec![(vec![(0, 2), (1, 2)], between(1, 3))],
        vec![(0, 1)],
    )
    .to_problem()
    .unwrap();
    let equivalent = record::Record::BinaryEquivalent {
        target: problem::column::Id::new(0),
        source: problem::column::Id::new(1),
        relation: record::Relation::Complement,
    };
    let step = |slot, change| record::Record::SyntheticRowChanged {
        synthetic_row: record::SyntheticRow::new(slot),
        change,
    };
    let removed = record::SyntheticRowChange::Removed;
    assert!(check(&prob, &[equivalent.clone(), step(0, removed)], None).is_ok());
    for records in [
        vec![step(0, removed)],
        vec![equivalent.clone(), step(1, removed)],
        vec![equivalent.clone(), step(0, removed), step(0, removed)],
        vec![
            equivalent.clone(),
            step(0, record::SyntheticRowChange::Scaled { gcd: 2 }),
        ],
        vec![
            equivalent,
            step(
                0,
                record::SyntheticRowChange::CoefficientTightened {
                    column: problem::column::Id::new(0),
                    coeff: 2,
                },
            ),
        ],
    ] {
        assert_eq!(
            check(&prob, &records, None),
            Err(replay::ReplayError::InvalidRecord {
                index: records.len() - 1
            }),
            "{records:?}"
        );
    }
}

/// A range that meets the activity interval of `terms`: `at` per mille picks the activity it holds.
fn reachable_range(cols: &[Col], terms: &[(usize, i64)], at: i64, shape: Shape) -> domain::Range {
    let (mut least, mut most) = (0, 0);
    for &(slot, coeff) in terms {
        let &(lo, hi, _) = cols.get(slot).unwrap();
        least += (coeff * lo).min(coeff * hi);
        most += (coeff * lo).max(coeff * hi);
    }
    let held = least + (most - least) * at / 1000;
    match shape {
        Shape::Between(below, above) => between(held - below, held + above),
        Shape::Equal => domain::Range::Equal(held),
        Shape::AtMost => domain::Range::AtMost(held),
        Shape::AtLeast => domain::Range::AtLeast(held),
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Between(i64, i64),
    Equal,
    AtMost,
    AtLeast,
}

fn arb_ranged_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    let col = prop_oneof![
        3 => Just((0, 1, INT)),
        2 => (-1_i64..=1, 1_i64..=3).prop_map(|(lo, w)| (lo, lo + w, INT)),
        2 => (0_i64..=1, 1_i64..=3).prop_map(|(lo, w)| (lo, lo + w, CONT)),
    ];
    prop::collection::vec(col, 3..=6).prop_flat_map(|cols| {
        let n = cols.len();
        let coeff = prop_oneof![-5_i64..=-1, 1_i64..=5];
        let terms = prop::collection::vec((0..n, coeff), 2..=4)
            .prop_map(|t| t.into_iter().collect::<BTreeMap<_, _>>());
        let shape = prop_oneof![
            4 => (0_i64..=7, 1_i64..=7).prop_map(|(below, above)| Shape::Between(below, above)),
            3 => Just(Shape::Equal),
            1 => Just(Shape::AtMost),
            1 => Just(Shape::AtLeast),
        ];
        (
            Just(cols),
            prop::collection::vec((terms, 0_i64..=1000, shape), 1..=5),
            prop::collection::vec(-3_i64..=3, n),
        )
            .prop_map(|(cols, rows, cost)| {
                let rows = rows
                    .into_iter()
                    .map(|(terms, at, shape)| {
                        let terms: Vec<_> = terms.into_iter().collect();
                        let range = reachable_range(&cols, &terms, at, shape);
                        (terms, range)
                    })
                    .collect();
                let cost = cost.into_iter().enumerate().filter(|&(_, c)| c != 0);
                model(&cols, rows, cost.collect())
            })
    })
}

/// Ranged models with indicators that share triggers and payload columns.
fn arb_indicator_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    arb_ranged_milp().prop_flat_map(|spec| {
        let n = spec.columns.len();
        let indicator = (
            0..n.min(3),
            prop_oneof![
                Just(problem::constraint::ActiveOn::Zero),
                Just(problem::constraint::ActiveOn::One)
            ],
            prop_oneof![
                2 => Just(problem::constraint::IndicatorMode::If),
                1 => Just(problem::constraint::IndicatorMode::OnlyIf),
                1 => Just(problem::constraint::IndicatorMode::Iff),
            ],
            prop::collection::btree_map(0..n, prop_oneof![-4_i64..=-1, 1_i64..=4], 1..=3),
            prop_oneof![
                (-3_i64..=4).prop_map(domain::Range::AtMost),
                (-3_i64..=4).prop_map(domain::Range::AtLeast),
                (-1_i64..=2).prop_map(domain::Range::Equal),
            ],
        );
        prop::collection::vec(indicator, 1..=3).prop_map(move |indicators| {
            let mut spec = spec.clone();
            for col in spec.columns.iter_mut().take(3) {
                (col.lower, col.upper, col.kind) = (0, 1, INT);
            }
            spec.indicators = indicators
                .into_iter()
                .map(
                    |(literal, active_on, mode, terms, range)| oracle::IndicatorSpec {
                        literal,
                        active_on,
                        mode,
                        terms: terms.into_iter().collect(),
                        range,
                    },
                )
                .collect();
            spec
        })
    })
}

fn arb_off() -> impl Strategy<Value = Vec<ablation::PresolveRuleId>> {
    let all = ablation::PresolveRuleId::ALL.to_vec();
    let len = all.len();
    prop_oneof![Just(Vec::new()), prop::sample::subsequence(all, 1..=len)]
}

proptest! {
    #![proptest_config(rule_contracts::contract_config(512))]

    #[test]
    fn every_emitted_log_replays(
        spec in prop_oneof![
            2 => arb_ranged_milp(),
            2 => arb_indicator_milp(),
            1 => rule_contracts::arb_small_mixed_milp(),
            1 => rule_contracts::arb_small_pure_int_milp(),
        ],
        off in arb_off(),
    ) {
        // Contract specs may hold a row that no point reaches.
        if spec.to_problem().is_none() {
            return Ok(());
        }
        assert_replays(&spec, &off);
        let clique = ablation::PresolveRuleId::Clique;
        if !off.contains(&clique) {
            assert_replays(&spec, &[off, vec![clique]].concat());
        }
    }

    #[test]
    fn ranged_integer_models_keep_their_optimum(spec in arb_ranged_milp()) {
        let mut spec = spec;
        for col in &mut spec.columns {
            col.kind = INT;
        }
        rule_contracts::assert_pure_int_contract(
            &spec.to_problem().unwrap(),
            &spec,
            &ablation::AblationOverrides::default(),
            "ranged",
        );
    }
}
