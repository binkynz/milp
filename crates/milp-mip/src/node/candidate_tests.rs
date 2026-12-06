//! Unit tests for exact candidate evaluation and lazy separation.

use std::sync::Arc;

use milp_core::model::{builder, column, level, problem, row, value};
use milp_core::space::{acceptor, hold, lazy, point};
use milp_core::{clock, domain, raw, scale};
use milp_exact::{decimal, number};
use milp_presolve::{postsolve, primal, settings};

use crate::node::{self, candidate};

struct ParityLazy {
    id: lazy::Id,
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
    cap: lazy::Capabilities,
    locks: Option<lazy::Locks>,
}

impl lazy::LazyFamily for ParityLazy {
    fn id(&self) -> lazy::Id {
        self.id
    }

    fn capabilities(&self) -> lazy::Capabilities {
        self.cap
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, pt: &point::Point, meter: &mut lazy::Meter) -> lazy::Verdict {
        meter.report(1);
        let sup = self.support.first().copied().unwrap_or(column::Id::new(0));
        let own = self.owned.first().copied().unwrap_or(column::Id::new(0));
        let x = pt.value(sup).unwrap_or(0);
        let y = pt.value(own).unwrap_or(0);
        if y >= x {
            lazy::Verdict::Holds
        } else {
            lazy::Verdict::Violated {
                rows: vec![row::Row::at_least(
                    vec![(own, 1), (sup, -1)],
                    0,
                    row::Origin::Model(row::Tag::new(99)),
                )],
            }
        }
    }

    fn complete(&self, pt: &point::Point, meter: &mut lazy::Meter) -> Option<point::Point> {
        meter.report(1);
        let sup = self.support.first().copied()?;
        let own = self.owned.first().copied()?;
        let x = pt.value(sup).unwrap_or(0);
        let mut vals = pt.values().to_vec();
        if let Some(slot) = vals.get_mut(own.slot()) {
            *slot = x;
        }
        Some(point::Point::new(vals))
    }

    fn separate(&self, pt: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut lazy::Meter) {
        meter.report(1);
        let sup = self.support.first().copied().unwrap_or(column::Id::new(0));
        let own = self.owned.first().copied().unwrap_or(column::Id::new(0));
        let x = pt.value(sup).unwrap_or(0.0);
        let y = pt.value(own).unwrap_or(0.0);
        if y + node::INTEGRALITY_EPS < x {
            out.push(row::Row::at_least(
                vec![(own, 1), (sup, -1)],
                0,
                row::Origin::Model(row::Tag::new(99)),
            ));
        }
    }

    fn locks(&self, col: column::Id) -> Option<lazy::Locks> {
        if self.owned.first().copied() == Some(col) {
            self.locks
        } else {
            Some(lazy::Locks::new(0, 1))
        }
    }
}

#[test]
fn evaluates_mixed_integer_multi_level_with_presolve_and_raw_check() {
    let raw_model = raw::RawModel::new(
        "lex_mixed",
        vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Integer,
                raw::RawBounds::new(
                    Some(decimal::Decimal::integer(0)),
                    Some(decimal::Decimal::integer(5)),
                ),
            ),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(
                    Some(decimal::Decimal::integer(0)),
                    Some(decimal::Decimal::integer(10)),
                ),
            ),
        ],
        vec![
            raw::RawRow::new(
                "r0",
                vec![
                    (0, decimal::Decimal::integer(1)),
                    (1, decimal::Decimal::integer(2)),
                ],
                Some(decimal::Decimal::integer(4)),
                None,
            )
            .unwrap(),
        ],
        vec![
            raw::RawObjective::new(
                "o0",
                raw::RawSense::Minimize,
                vec![(0, decimal::Decimal::integer(1))],
                decimal::Decimal::integer(0),
            ),
            raw::RawObjective::new(
                "o1",
                raw::RawSense::Minimize,
                vec![(1, decimal::Decimal::integer(1))],
                decimal::Decimal::integer(0),
            ),
        ],
    )
    .unwrap();

    let scaled = scale::ExactScaler::default()
        .scale(&raw_model, None)
        .unwrap();
    let prob = problem::MipProblem::from_scaled_spec(&scaled).unwrap();
    let outcome = primal::Presolve::run(
        &prob,
        settings::Settings::off(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let _ = outcome;
    let ps = postsolve::Postsolve::identity();
    let held = [hold::Hold::new(level::Id::new(0), value::Value::from(1))];
    let ctx = candidate::EvaluationContext::new(&prob, &ps, level::Id::new(1))
        .with_raw(&raw_model, &scaled.rescale)
        .with_held(&held);
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let ev = candidate::CandidateEvaluator::new();

    // x = 1, y completed to 3/2 = 1.5 (satisfies x + 2y >= 4 and x <= 1).
    let res = ev.evaluate(
        &ctx,
        candidate::CandidatePoint::ReducedIntegral(point::Point::new(vec![1, 0])),
        &mut clk,
    );
    match res {
        candidate::EvaluationOutcome::Accepted { candidate: acc, .. } => {
            assert_eq!(acc.values.first(), Some(&number::Rational::from(1)));
            assert_eq!(
                acc.values.get(1),
                Some(&number::Rational::new(3, 2).unwrap())
            );
            assert_eq!(acc.active_value, number::Rational::new(3, 2).unwrap());
            assert!(acc.raw_values.is_some());
            assert!(acc.raw_objectives.is_some());
        }
        other => panic!("expected accepted candidate, got {other:?}"),
    }

    // x = 2 violates held level 0 <= 1 (rejected either during continuous completion or hold check).
    let rej = ev.evaluate(
        &ctx,
        candidate::CandidatePoint::ReducedIntegral(point::Point::new(vec![2, 0])),
        &mut clk,
    );
    assert!(matches!(
        rej,
        candidate::EvaluationOutcome::Rejected {
            reason: candidate::RejectionReason::Completion(_)
                | candidate::RejectionReason::HeldLevelViolated { .. },
            ..
        }
    ));

    // Direct rational candidate violating held level 0 <= 1 triggers HeldLevelViolated.
    let rej_rat = ev.evaluate(
        &ctx,
        candidate::CandidatePoint::OriginalRational(vec![
            number::Rational::from(2),
            number::Rational::from(1),
        ]),
        &mut clk,
    );
    assert!(matches!(
        rej_rat,
        candidate::EvaluationOutcome::Rejected {
            reason: candidate::RejectionReason::HeldLevelViolated { .. },
            ..
        }
    ));
}

#[test]
fn honors_lazy_family_capabilities_locks_and_completion() {
    let mut b = builder::Builder::new();
    let x = b
        .add_column(column::Column::from_domain(
            domain::Bounds::new(0, 4).unwrap(),
            column::Integrality::Integer,
        ))
        .unwrap();
    let y = b
        .add_column(column::Column::from_domain(
            domain::Bounds::new(0, 4).unwrap(),
            column::Integrality::Integer,
        ))
        .unwrap();
    let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
    b.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();
    let fam: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(ParityLazy {
        id: lazy::Id::new(0),
        support: vec![x],
        owned: vec![y],
        cap: lazy::Capabilities::Fractional,
        locks: Some(lazy::Locks::new(2, 0)),
    });
    let problem = b
        .build()
        .with_families(lazy::Families::new(vec![fam]))
        .unwrap();

    assert_eq!(
        candidate::CandidateEvaluator::combined_lazy_locks(&problem, y),
        Some(lazy::Locks::new(2, 0))
    );
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let sep = candidate::CandidateEvaluator::separate_fractional(
        &problem,
        &point::Relaxed::new(vec![2.0, 0.5]),
        &mut clk,
    );
    assert_eq!(sep.len(), 1);

    let ps = postsolve::Postsolve::identity();
    let ctx = candidate::EvaluationContext::new(&problem, &ps, level::Id::new(0));
    let ev = candidate::CandidateEvaluator::new();
    let res = ev.evaluate(
        &ctx,
        candidate::CandidatePoint::OriginalIntegral(point::Point::new(vec![2, 0])),
        &mut clk,
    );
    match res {
        candidate::EvaluationOutcome::Accepted {
            candidate: acc,
            separated_lazy_rows,
        } => {
            assert_eq!(acc.values.get(1), Some(&number::Rational::from(2)));
            assert_eq!(separated_lazy_rows.len(), 1);
        }
        other => panic!("expected lazy completion acceptance, got {other:?}"),
    }
}
