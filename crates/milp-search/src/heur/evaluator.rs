//! Exact candidate evaluator gating every primal heuristic proposal.

use milp_core::certificate::proof;
use milp_core::control::{job, tally, work};
use milp_core::model::{column, problem, row};
use milp_core::space::{self, acceptor, lazy, point, solution};
use milp_simplex::row as engine_row;

use crate::heur::candidate;

/// Exact verification gate converting heuristic [`candidate::Candidate`] proposals into accepted
/// [`solution::Solution`] values.
///
/// Checks variable bounds and linear rows in exact `i128`, invokes any lazy-constraint families
/// (including completion re-verification), uncrushes back to original columns, calls the caller's
/// [`acceptor::Acceptor`], and enforces strict improvement over the current incumbent rank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Evaluator;

impl Evaluator {
    /// Evaluates `candidate` against `problem`, `post`, `acceptor`, and `incumbent` with an idle
    /// pace, charging work (including lazy-family checks) to `meter`.
    pub fn evaluate<A: acceptor::Acceptor, U: space::Uncrush>(
        &self,
        candidate: candidate::Candidate,
        problem: &problem::MipProblem,
        post: &U,
        acceptor: &A,
        incumbent: Option<&solution::Rank>,
        meter: &mut work::Meter,
    ) -> Result<solution::Solution<A::Witness>, candidate::Rejection> {
        self.evaluate_paced(
            candidate,
            problem,
            (post, acceptor),
            incumbent,
            (meter, &mut job::Pace::idle()),
        )
    }

    /// Evaluates `candidate` while pacing acceptance checks through `pace`, charging lazy-family
    /// work to `meter` and discarding any stated lazy rows.
    pub fn evaluate_paced<A: acceptor::Acceptor, U: space::Uncrush>(
        &self,
        candidate: candidate::Candidate,
        problem: &problem::MipProblem,
        (post, acceptor): (&U, &A),
        incumbent: Option<&solution::Rank>,
        (meter, pace): (&mut work::Meter, &mut job::Pace),
    ) -> Result<solution::Solution<A::Witness>, candidate::Rejection> {
        let checked = self.evaluate_checked(
            candidate,
            lazy::Source::Heuristic,
            problem,
            (post, acceptor),
            incumbent,
            (meter, pace),
        );
        let (result, _, _, families) = checked.into_parts();
        if !problem.families().is_empty() {
            meter.charge(families.spent(), families.tally());
        }

        result
    }

    /// Evaluates `candidate` and returns a [`candidate::Checked`] bundle exposing any violated
    /// lazy-family rows, the lazy verdict, and the families' separate work meter.
    pub fn evaluate_checked<A: acceptor::Acceptor, U: space::Uncrush>(
        &self,
        candidate: candidate::Candidate,
        source: lazy::Source,
        problem: &problem::MipProblem,
        (post, acceptor): (&U, &A),
        incumbent: Option<&solution::Rank>,
        (meter, pace): (&mut work::Meter, &mut job::Pace),
    ) -> candidate::Checked<A::Witness> {
        let mut families = work::Meter::default();
        let judged = |point: &point::Point, integral: bool| match integral {
            false => Evaluator::holds(problem, point),
            true => Evaluator::integers(problem, point),
        };
        let (point, integral) = match candidate {
            // A partial candidate needs a completion LP, which nothing proposes one for yet.
            candidate::Candidate::Partial(_) => {
                return candidate::Checked::new(
                    source,
                    Err(candidate::Rejection::Infeasible),
                    Vec::new(),
                    candidate::Judged::Held,
                    families,
                );
            }
            candidate::Candidate::Complete(point) => (point, false),
            // Its continuous values are not claimed, so no row is checked at them; the domain
            // decides from the integer columns alone.
            candidate::Candidate::Integral(point) => (point, true),
        };
        if !judged(&point, integral) {
            return candidate::Checked::new(
                source,
                Err(candidate::Rejection::Infeasible),
                Vec::new(),
                candidate::Judged::Held,
                families,
            );
        }
        if problem.families().is_empty() {
            let result =
                Evaluator::accepted(source, &point, post, acceptor, incumbent, (meter, pace));
            return candidate::Checked::new(
                source,
                result,
                Vec::new(),
                candidate::Judged::Held,
                families,
            );
        }

        let (rows, judged_by, completed) = Evaluator::lazy(problem, point, &mut families);
        if judged_by == candidate::Judged::Held {
            let result = completed
                .ok_or(candidate::Rejection::Infeasible)
                .and_then(|point| {
                    Evaluator::accepted(source, &point, post, acceptor, incumbent, (meter, pace))
                });
            return candidate::Checked::new(source, result, rows, judged_by, families);
        }
        // The completion is judged as the candidate was: its rows again for a whole point, its
        // integer boxes for an integral one, and for an integral one also every owned column's box
        // and every row naming one, since a completion moved those values off the vertex they had.
        let result = completed
            .filter(|point| {
                judged(point, integral) && (!integral || Evaluator::owned(problem, point))
            })
            .ok_or(candidate::Rejection::Infeasible)
            .and_then(|point| {
                Evaluator::accepted(source, &point, post, acceptor, incumbent, (meter, pace))
            });

        candidate::Checked::new(source, result, rows, candidate::Judged::Rejected, families)
    }

    // Every family's check of the point in id order, each call counted, and the rows of those
    // that reject it; with any, the point completed through each rejecting family in id order,
    // or none when one has no completion, and the completion kept only where every family holds
    // at it when asked again and it meets every row they stated. A point every family holds at
    // comes back as given.
    fn lazy(
        problem: &problem::MipProblem,
        point: point::Point,
        meter: &mut work::Meter,
    ) -> (
        Vec<(lazy::Id, row::Row)>,
        candidate::Judged,
        Option<point::Point>,
    ) {
        let call = tally::Lazy {
            checks: 1,
            entries: 0,
        };
        let mut rows: Vec<(lazy::Id, row::Row)> = Vec::new();
        let mut rejecting: Vec<lazy::Id> = Vec::new();
        for family in problem.families().iter() {
            meter.charge(
                milp_core::control::work::Units::new(0),
                tally::Tally::lazy(call),
            );
            if let lazy::Verdict::Violated { rows: stated } = family.check(&point, meter) {
                debug_assert!(
                    stated.iter().all(|row| Evaluator::breaks(row, &point)),
                    "every row a family states cuts off the point it rejected"
                );
                rejecting.push(family.id());
                rows.extend(stated.into_iter().map(|row| (family.id(), row)));
            }
        }
        if rejecting.is_empty() {
            return (rows, candidate::Judged::Held, Some(point));
        }

        let completed = problem
            .families()
            .iter()
            .filter(|family| rejecting.contains(&family.id()))
            .try_fold(point, |point, family| {
                meter.charge(
                    milp_core::control::work::Units::new(0),
                    tally::Tally::lazy(call),
                );
                family.complete(&point, meter)
            })
            .filter(|completed| {
                // One family's completion may move a column another family reads or owns, so
                // every family is asked again, priced and counted as the first time.
                let held = problem.families().iter().all(|family| {
                    meter.charge(
                        milp_core::control::work::Units::new(0),
                        tally::Tally::lazy(call),
                    );
                    family.check(completed, meter) == lazy::Verdict::Holds
                });
                held && rows.iter().all(|(_, row)| Evaluator::meets(row, completed))
            });

        (rows, candidate::Judged::Rejected, completed)
    }

    // Every box of a column a family owns, and every problem row naming one, holds at the point,
    // in i128.
    fn owned(problem: &problem::MipProblem, point: &point::Point) -> bool {
        let owned = |id: &column::Id| {
            problem
                .families()
                .iter()
                .any(|family| family.owned().contains(id))
        };
        let boxed = problem
            .columns()
            .iter()
            .filter(|(id, _)| owned(id))
            .all(|(id, column)| Evaluator::boxed(column, point.value(id)));

        boxed
            && problem
                .rows()
                .iter()
                .filter(|(_, row)| row.terms().iter().any(|(id, _)| owned(id)))
                .all(|(_, row)| Evaluator::meets(row, point))
    }

    // The point mapped back through the reductions, accepted by the domain and ranked against the
    // incumbent.
    fn accepted<A: acceptor::Acceptor, U: space::Uncrush>(
        source: lazy::Source,
        point: &point::Point,
        post: &U,
        acceptor: &A,
        incumbent: Option<&solution::Rank>,
        (meter, pace): (&mut work::Meter, &mut job::Pace),
    ) -> Result<solution::Solution<A::Witness>, candidate::Rejection> {
        let original = post.uncrush(point);
        let accepted = acceptor
            .accept_source(&original, source, meter, pace)
            .map_err(candidate::Rejection::Refused)?;
        if incumbent.is_some_and(|incumbent| *incumbent <= *accepted.rank()) {
            if accepted.optimality() == proof::Optimality::Unproved {
                return Err(candidate::Rejection::Refused(acceptor::Refusal::undecided()));
            }

            return Err(candidate::Rejection::NotBetter);
        }

        Ok(solution::Solution::new(
            original,
            accepted.rank().clone(),
            accepted,
        ))
    }

    // Whether the point breaks the row, in i128; a point missing a column breaks it.
    fn breaks(row: &row::Row, point: &point::Point) -> bool {
        !Evaluator::meets(row, point)
    }

    // Every integer column's box holds at the point.
    fn integers(problem: &problem::MipProblem, point: &point::Point) -> bool {
        problem
            .columns()
            .iter()
            .filter(|(_, column)| column.integrality() == column::Integrality::Integer)
            .all(|(id, column)| Evaluator::boxed(column, point.value(id)))
    }

    fn boxed(column: &column::Column, value: Option<i64>) -> bool {
        value.is_some_and(|value| {
            column.bounds().lower() <= value && value <= column.bounds().upper()
        })
    }

    // Every box and every row's range holds at the point, in i128.
    fn holds(problem: &problem::MipProblem, point: &point::Point) -> bool {
        let boxed = problem
            .columns()
            .iter()
            .all(|(id, column)| Evaluator::boxed(column, point.value(id)));

        boxed
            && problem
                .rows()
                .iter()
                .all(|(_, row)| Evaluator::meets(row, point))
    }

    // The row's range holds at the point, in i128.
    fn meets(row: &row::Row, point: &point::Point) -> bool {
        let activity = row.terms().iter().try_fold(0_i128, |sum, (id, value)| {
            sum.checked_add(i128::from(*value).checked_mul(i128::from(point.value(*id)?))?)
        });

        activity.is_some_and(|activity| match row.range() {
            engine_row::Range::AtMost(upper) => activity <= i128::from(upper),
            engine_row::Range::AtLeast(lower) => activity >= i128::from(lower),
            engine_row::Range::Between(between) => {
                i128::from(between.lower()) <= activity && activity <= i128::from(between.upper())
            }
            engine_row::Range::Equal(value) => activity == i128::from(value),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::control::work;
    use milp_core::model::column as core_column;
    use milp_core::model::{builder, problem, row};
    use milp_core::space::{self, lazy, point};
    use milp_core::testing::{accepting, charge};
    use milp_simplex::{column, row as engine_row};

    use crate::heur::{candidate, evaluator};

    // A family that refuses every point with its one column above a cap and owns nothing, so it has
    // no completion.
    struct Cap {
        support: [core_column::Id; 1],
        cap: i64,
    }

    impl lazy::LazyFamily for Cap {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(1)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[core_column::Id] {
            &self.support
        }

        fn owned(&self) -> &[core_column::Id] {
            &[]
        }

        fn check(&self, point: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
            match point
                .value(self.support[0])
                .is_some_and(|value| value > self.cap)
            {
                false => lazy::Verdict::Holds,
                true => lazy::Verdict::Violated {
                    rows: vec![row::Row::new(
                        vec![(self.support[0], 1)],
                        engine_row::Range::AtMost(self.cap),
                        row::Origin::Model(row::Tag::new(1)),
                    )],
                },
            }
        }

        fn complete(&self, _: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
            None
        }

        fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

        fn locks(&self, _: core_column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    // A binary x and the column y a charge of `charged` at x = 1 owns, boxed to `most`, with the
    // row y ≤ `row` where one is given, and the cap beside the charge where one is given.
    fn problem(
        owned: core_column::Integrality,
        (charged, most): (i64, i64),
        row: Option<i64>,
        cap: Option<i64>,
    ) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let x = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let y = built
            .column(column::Bounds::new(0, most).unwrap(), owned)
            .unwrap();
        if let Some(row) = row {
            built
                .row(
                    vec![(y, 1)],
                    engine_row::Range::AtMost(row),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
        }
        let charge = charge::Charge::new(lazy::Id::new(0), vec![x], y, vec![0, charged]).unwrap();
        let mut listed: Vec<Arc<dyn lazy::LazyFamily + Send + Sync>> = vec![Arc::new(charge)];
        if let Some(cap) = cap {
            listed.push(Arc::new(Cap { support: [y], cap }));
        }

        built
            .build()
            .with_families(lazy::Families::new(listed))
            .unwrap()
    }

    fn gate(
        problem: &problem::MipProblem,
        candidate: candidate::Candidate,
    ) -> (
        Result<point::Point, candidate::Rejection>,
        candidate::Judged,
    ) {
        let checked = evaluator::Evaluator.evaluate_checked(
            candidate,
            lazy::Source::Node,
            problem,
            (&space::Identity, &accepting::Accepting),
            None,
            (
                &mut work::Meter::default(),
                &mut milp_core::control::job::Pace::idle(),
            ),
        );
        let judged = checked.judged();
        let (result, _, _, _) = checked.into_parts();

        (result.map(|solution| solution.point().clone()), judged)
    }

    // A completion is offered only where every family holds at it when asked again: the charge's
    // completion raises y past the cap another family reads, so the point is infeasible, though the
    // cap held at the candidate.
    #[test]
    fn a_completion_another_family_rejects_is_not_offered() {
        let candidate = || candidate::Candidate::Complete(point::Point::new(vec![1, 0]));

        assert_eq!(
            gate(
                &problem(core_column::Integrality::Integer, (10, 20), None, Some(5)),
                candidate()
            ),
            (
                Err(candidate::Rejection::Infeasible),
                candidate::Judged::Rejected
            )
        );
        assert_eq!(
            gate(
                &problem(core_column::Integrality::Integer, (4, 20), None, Some(5)),
                candidate()
            ),
            (
                Ok(point::Point::new(vec![1, 4])),
                candidate::Judged::Rejected
            )
        );
    }

    // An integral candidate's completion keeps the owned columns' boxes and every row naming one,
    // whether the owned column is continuous or not: the charge's value off y's box, or past the row
    // over y, leaves no point to offer.
    #[test]
    fn an_integral_candidate_s_completion_keeps_the_owned_columns_boxes_and_rows() {
        let candidate = || candidate::Candidate::Integral(point::Point::new(vec![1, 0]));
        for owned in [
            core_column::Integrality::Continuous,
            core_column::Integrality::Integer,
        ] {
            let refused = (
                Err(candidate::Rejection::Infeasible),
                candidate::Judged::Rejected,
            );

            assert_eq!(
                gate(&problem(owned, (10, 5), None, None), candidate()),
                refused
            );
            assert_eq!(
                gate(&problem(owned, (10, 20), Some(7), None), candidate()),
                refused
            );
            assert_eq!(
                gate(&problem(owned, (4, 5), Some(7), None), candidate()),
                (
                    Ok(point::Point::new(vec![1, 4])),
                    candidate::Judged::Rejected
                )
            );
        }
    }
}
