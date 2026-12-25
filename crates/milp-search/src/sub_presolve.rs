//! Bounded presolve of a projected sub-MIP and the way back to the projection.

use milp_core::{clock, invariant, problem, space};
use milp_exact::number;
use milp_heur::sub_presolve;
use milp_model::{ablation, policy};
use milp_presolve::{self as presolve, postsolve, record as presolve_record};

/// Way from the presolved sub-problem back to the projected one.
pub(crate) enum Lift {
    /// The projected sub-problem is solved as it is.
    Unchanged,
    /// Reduced by this crate's presolve.
    Presolved(Box<postsolve::Postsolve>),
    /// Reduced by a caller-supplied presolver, which does not say where constraints went.
    External(Box<dyn sub_presolve::SubPostsolve>),
}

impl Lift {
    /// Uncrushes an exact point of the solved sub-problem back to the projected one.
    pub(crate) fn uncrush(self, values: Vec<number::Rational>) -> Option<Vec<number::Rational>> {
        match self {
            Self::Unchanged => Some(values),
            Self::Presolved(ps) => ps.uncrush_rational(&values).ok(),
            Self::External(ps) => ps.uncrush_rational(&values),
        }
    }

    /// Renames a basis of the projected sub-problem onto the solved one.
    pub(crate) fn crush(
        &self,
        carried: &postsolve::ProblemBasis,
        clock: &mut clock::DetClock,
    ) -> Result<Option<postsolve::ProblemBasis>, invariant::Error> {
        match self {
            Self::Unchanged => Ok(Some(carried.clone())),
            Self::Presolved(ps) => crate::warm::crush(carried, ps, clock).map(Some),
            Self::External(_) => Ok(None),
        }
    }
}

/// Result of [`reduce`].
pub(crate) enum Reduced {
    Infeasible,
    Ready {
        problem: Box<problem::Problem>,
        lift: Lift,
    },
}

/// Presolves `sub_prob` within `cap_sub_ticks`, through `external` if one is supplied.
///
/// A non-invariant presolve limitation leaves `sub_prob` as it is.
pub(crate) fn reduce(
    sub_prob: &problem::Problem,
    external: Option<&dyn sub_presolve::SubPresolver>,
    ablation_ov: &ablation::AblationOverrides,
    cap_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Reduced, invariant::Error> {
    let mut pol = policy::PresolvePolicy::default();
    pol.enabled = policy::Switch::On;
    pol.budget.rounds = policy::PositiveCount::const_new(2);
    pol.budget.effort_factor = policy::PositiveCount::const_new(4);
    pol.strengthen = policy::Switch::On;
    pol.structure = policy::Switch::Off;
    pol.trivial_block_solve = policy::Switch::On;

    let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks);
    let reduced = match external {
        Some(presolver) => run_external(presolver, sub_prob, pol, cancel, frame.clock_mut()),
        None => run_own(sub_prob, pol, ablation_ov, cancel, frame.clock_mut()),
    };
    let _ = frame.finish();
    reduced
}

fn unchanged(sub_prob: &problem::Problem) -> Reduced {
    Reduced::Ready {
        problem: Box::new(sub_prob.clone()),
        lift: Lift::Unchanged,
    }
}

fn run_own(
    sub_prob: &problem::Problem,
    pol: policy::PresolvePolicy,
    ablation_ov: &ablation::AblationOverrides,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Reduced, invariant::Error> {
    let reduced = match presolve::Presolve::run_with_ablation(
        sub_prob,
        pol,
        space::Acceptance::Every,
        None,
        cancel,
        ablation_ov,
        clock,
    ) {
        Ok(presolve_record::Outcome::Infeasible { .. }) => return Ok(Reduced::Infeasible),
        Ok(presolve_record::Outcome::Unchanged { .. }) => return Ok(unchanged(sub_prob)),
        Ok(presolve_record::Outcome::Reduced(reduced)) => *reduced,
        Ok(presolve_record::Outcome::Stopped(stopped)) => stopped.partial,
        Err(presolve_record::PresolveError::Invariant(fault)) => return Err(fault),
        Err(_) => return Ok(unchanged(sub_prob)),
    };
    Ok(Reduced::Ready {
        problem: Box::new(reduced.problem),
        lift: Lift::Presolved(Box::new(reduced.postsolve)),
    })
}

fn run_external(
    presolver: &dyn sub_presolve::SubPresolver,
    sub_prob: &problem::Problem,
    pol: policy::PresolvePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Reduced, invariant::Error> {
    Ok(
        match presolver.reduce_sub_model(sub_prob, pol, cancel, clock)? {
            sub_presolve::SubPresolveOutcome::Infeasible => Reduced::Infeasible,
            sub_presolve::SubPresolveOutcome::Reduced {
                problem, postsolve, ..
            }
            | sub_presolve::SubPresolveOutcome::Stopped {
                problem, postsolve, ..
            } => Reduced::Ready {
                problem: Box::new(problem),
                lift: Lift::External(postsolve),
            },
            _ => unchanged(sub_prob),
        },
    )
}
