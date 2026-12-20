//! Presolve adapter bridging `heur::sub_presolve`'s [`sub_presolve::SubPresolver`] trait to `milp_presolve::presolve`.

use milp_core::{clock, invariant, problem, space};
use milp_exact::number;
use milp_heur::heur::sub_presolve;
use milp_model::policy;
use milp_presolve::presolve::{self, postsolve, record as presolve_record};

struct PostsolveAdapter(postsolve::Postsolve);

impl sub_presolve::SubPostsolve for PostsolveAdapter {
    fn unmerged_original_column(&self, col: problem::column::Id) -> Option<problem::column::Id> {
        self.0.unmerged_original_column(col)
    }

    fn try_uncrush_int(&self, values: &[i64]) -> Option<Vec<i64>> {
        self.0
            .try_uncrush(&space::Point::new(values.to_vec()))
            .ok()
            .map(|pt| pt.values().to_vec())
    }

    fn uncrush_rational(&self, values: &[number::Rational]) -> Option<Vec<number::Rational>> {
        self.0.uncrush_rational(values).ok()
    }
}

/// Concrete [`sub_presolve::SubPresolver`] delegating sub-MIP reduction to [`presolve::Presolve`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PresolveAdapter;

impl sub_presolve::SubPresolver for PresolveAdapter {
    fn reduce_sub_model(
        &self,
        sub_prob: &problem::Problem,
        pol: policy::PresolvePolicy,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<sub_presolve::SubPresolveOutcome, invariant::Error> {
        match presolve::Presolve::run(sub_prob, pol, space::Acceptance::Every, None, cancel, clock)
        {
            Ok(presolve_record::Outcome::Infeasible { .. }) => {
                Ok(sub_presolve::SubPresolveOutcome::Infeasible)
            }
            Ok(presolve_record::Outcome::Reduced(r)) => {
                Ok(sub_presolve::SubPresolveOutcome::Reduced {
                    problem: r.problem,
                    postsolve: Box::new(PostsolveAdapter(r.postsolve)),
                    structure: r.structure,
                })
            }
            Ok(presolve_record::Outcome::Stopped(s)) => {
                Ok(sub_presolve::SubPresolveOutcome::Stopped {
                    problem: s.partial.problem,
                    postsolve: Box::new(PostsolveAdapter(s.partial.postsolve)),
                    structure: s.partial.structure,
                })
            }
            Ok(presolve_record::Outcome::Unchanged {
                postsolve: ps,
                structure: st,
                ..
            }) => Ok(sub_presolve::SubPresolveOutcome::Unchanged {
                postsolve: Box::new(PostsolveAdapter(*ps)),
                structure: *st,
            }),
            Err(presolve_record::PresolveError::Invariant(inv)) => Err(inv),
            Err(_) => Ok(sub_presolve::SubPresolveOutcome::Skipped),
        }
    }
}
