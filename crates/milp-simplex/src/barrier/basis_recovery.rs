//! Recovery of an optimal vertex basis from an interior [`barrier::Point`].
//!
//! The pair is split into variables at a bound and variables between bounds; the latter fill a
//! first basis in order of how far inside they lie; pushes remove every reduced cost from the
//! basis and every superbasic from outside it; and the simplex method solves from there. Only that
//! last step claims anything.

mod classify;
mod condition;
mod frame;
mod matching;
mod push;
#[cfg(test)]
mod tests;

use milp_core::clock;

use super::{kernel, problem};
use crate::session::{self, snapshot};
use crate::solve::{self, solution};
use crate::{barrier, policy};

/// Deterministic effort figures of [`recover_basis`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecoveryStats {
    /// Variables the point holds strictly between their bounds.
    pub interior: u32,
    /// Exchanges that took nearly dependent columns out of the first basis.
    pub conditioning_exchanges: u32,
    /// Interior variables the first well-conditioned basis left out.
    pub superbasic: u32,
    /// Basics whose reduced cost was driven to zero or onto a blocking nonbasic.
    pub dual_pushes: u32,
    /// Dual pushes that exchanged a basic for a nonbasic.
    pub dual_exchanges: u32,
    /// Superbasics moved to a bound or into the basis.
    pub primal_pushes: u32,
    /// Primal pushes that exchanged a basic for a superbasic.
    pub primal_exchanges: u32,
    /// Factorizations of the basis during the pushes.
    pub factorizations: u32,
    /// Simplex pivots from the recovered basis to the verdict.
    pub polish_pivots: u64,
}

/// Verdict of the simplex polish, with the effort of the recovery before it.
#[must_use]
#[derive(Debug)]
pub struct Recovery<'s> {
    /// How the simplex solve from the recovered basis ended.
    pub outcome: solve::Outcome<'s>,
    /// Effort of the recovery.
    pub stats: RecoveryStats,
}

/// Moves `session` to a vertex basis near `point` and solves from there.
///
/// `point` only steers: the verdict is the simplex engine's own, whatever the quality of the
/// pair. The pushes and the solve share the work budget of `request`; one that runs out leaves
/// the session on the basis reached so far, and the session keeps its configured method.
pub fn recover_basis<'s>(
    session: &'s mut session::Session,
    point: &barrier::Point,
    request: solve::Request,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Recovery<'s>, barrier::Error> {
    let mut stats = RecoveryStats::default();
    let mut frame = clock.push_frame(request.budget.work);
    let clock = frame.clock_mut();
    let landing = land(session, point, cancel, clock, &mut stats)?;

    let method = match landing {
        Some(landing) => {
            session.load(&landing.basis)?;
            landing.method
        }
        None => session.policy().dispatch.method,
    };
    let before = session.counters().pivots;
    let mut polish = session.with_method(method)?;
    // An optimal view borrows the session, which must take its method back first.
    let unsettled = match polish.solve_with_clock(request, cancel, clock) {
        Ok(solve::Outcome::Optimal(_)) => Ok(None),
        Ok(solve::Outcome::Infeasible(ray)) => Ok(Some(solve::Outcome::Infeasible(ray))),
        Ok(solve::Outcome::Cutoff(bound)) => Ok(Some(solve::Outcome::Cutoff(bound))),
        Ok(solve::Outcome::Unsolved(unsolved)) => Ok(Some(solve::Outcome::Unsolved(unsolved))),
        Err(err) => Err(err),
    }?;
    drop(polish);
    stats.polish_pivots = session.counters().pivots.saturating_sub(before);

    Ok(Recovery {
        outcome: unsettled.unwrap_or_else(|| solve::Outcome::Optimal(solution::View::new(session))),
        stats,
    })
}

// The basis the pushes reached and the engine to finish from it.
pub(super) struct Landing {
    pub(super) basis: snapshot::Snapshot,
    pub(super) method: policy::Method,
}

// `None` if the clock or the caller stopped before there was a nonsingular basis.
pub(super) fn land(
    session: &session::Session,
    point: &barrier::Point,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    stats: &mut RecoveryStats,
) -> Result<Option<Landing>, barrier::Error> {
    let model = session.model();
    let objective = session.active_objective();
    let shape = (
        point.primal.len(),
        point.reduced_costs.len(),
        point.dual.len(),
        point.trend.len(),
    );
    let columns = model.columns() as usize;
    let rows = model.rows() as usize;
    if shape != (columns, columns, rows, columns + rows) {
        return Err(barrier::Error::ForeignPoint);
    }
    let problem = problem::Problem::read(model, objective)
        .ok_or(barrier::Error::UnknownObjective(objective))?;
    let pair = classify::Pair::read(session, &problem, point)?;
    let interior = pair.interior()?;
    stats.interior = kernel::narrow(interior.len(), &"barrier::recover_basis")?;
    clock.record(
        clock::CounterFamily::Engine,
        kernel::ops(8 * problem.by_row.nonzeros() + 8 * pair.value.len()),
    );

    let mut matching = matching::Matching::new(model.rows());
    for var in interior {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(None);
        }
        matching.offer(session.scaling(), var)?;
        clock.record(
            clock::CounterFamily::Engine,
            std::mem::take(&mut matching.work),
        );
        if clock.is_frame_expired() {
            return Ok(None);
        }
    }

    let mut frame = frame::Frame::new(session, pair, matching.owners())?;
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(None);
    }
    if frame.factor(cancel)? == frame::Factored::Cancelled {
        frame.charge(clock);
        return Ok(None);
    }
    let mut limits = push::Limits {
        cancel,
        clock,
        tolerance: session.policy().numerical.feasibility,
        stats,
    };
    let mut flow = condition::condition(&mut frame, &mut limits)?;
    limits.stats.superbasic = frame.superbasic()?;
    if flow == push::Flow::Done {
        flow = push::dual(&mut frame, &mut limits)?;
    }
    if flow == push::Flow::Done {
        frame.settle()?;
        flow = push::primal(&mut frame, &mut limits)?;
    }
    let method = match flow {
        push::Flow::Done => frame.finisher(limits.tolerance)?,
        push::Flow::Stopped => session.policy().dispatch.method,
    };
    frame.charge(limits.clock);
    stats.factorizations = frame.factorizations;

    Ok(Some(Landing {
        basis: snapshot::Snapshot::from_statuses(model, &frame.statuses())?,
        method,
    }))
}
