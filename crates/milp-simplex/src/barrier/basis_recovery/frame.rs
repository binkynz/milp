//! Scratch basis the pushes work on: an iterate copied from the session with a factor of its own.

use milp_core::clock;
use milp_core::index::Key as _;

use super::classify;
use crate::barrier::kernel;
use crate::basis::{inverse, workspace};
use crate::factor::{self, route};
use crate::policy::{self, numerical};
use crate::session::{self, snapshot};
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{scale, slot};

const SITE: &&str = &"basis_recovery::frame";

// Entries scanned in the time a factorization takes over one singleton.
const SINGLETON: u64 = 64;

// Rows for each reduced cost that may be wrong-signed where the dual simplex method finishes. It
// sets such costs aside and mends them last, a few pivots each.
const FEW: u32 = 1_024;

/// The basis being recovered, with the primal values in `state` and the duals in `pair`.
pub(super) struct Frame<'s> {
    pub(super) scaling: &'s scale::Scaling,
    pub(super) state: state::State,
    pub(super) inverse: inverse::Inverse,
    pub(super) workspace: workspace::Workspace,
    pub(super) pair: classify::Pair,
    /// Entries read or written outside the solves since the last charge.
    pub(super) scanned: u64,
    pub(super) factorizations: u32,
    values: Values,
    right: scattered::Scattered<slot::Row>,
    solved: scattered::Scattered<slot::Position>,
}

// Whether a factorization recomputes the values of the basics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Values {
    // Nothing reads them yet: they are what the exchanges made of the point's.
    Deferred,
    Current,
}

/// Whether the basis could be factored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Factored {
    Yes,
    Cancelled,
}

impl<'s> Frame<'s> {
    /// Takes the basis whose row `i` is held by `owners[i]`, or by its logical, still unfactored.
    pub(super) fn new(
        session: &'s session::Session,
        pair: classify::Pair,
        owners: &[Option<slot::Var>],
    ) -> Result<Frame<'s>, session::InvariantError> {
        let scaling = session.scaling();
        let mut state = session.state().clone();
        state.placement().restore(partition::Partition::crash(
            scaling.structurals(),
            scaling.rows(),
            owners,
        ))?;
        for (slot, value) in (0_u32..).zip(&pair.value) {
            let var = slot::Var::from_slot(slot);
            state.primal_mut().set(var, *value)?;
            if !state.partition().is_basic(var)? {
                let side = match kernel::at(&pair.rest, var.slot(), SITE)?.side() {
                    Some(side) => side,
                    None => state.domain().nearer(var, *value)?,
                };
                state.placement().set_side_preserving_value(var, side)?;
            }
        }

        Ok(Frame {
            scaling,
            state,
            inverse: inverse::Inverse::new(scaling, session.policy()),
            workspace: workspace::Workspace::new(scaling),
            pair,
            scanned: 0,
            factorizations: 0,
            values: Values::Deferred,
            right: scattered::Scattered::new(scaling.rows()),
            solved: scattered::Scattered::new(scaling.rows()),
        })
    }

    /// Factors the basis and, once they are [`settle`](Frame::settle)d, recomputes its values.
    /// Columns the factor finds dependent leave for logicals and keep the value they had.
    pub(super) fn factor(
        &mut self,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Factored, session::InvariantError> {
        let before: Vec<f64> = self
            .state
            .partition()
            .basic_slice()
            .iter()
            .map(|&var| self.state.primal().value(var))
            .collect::<Result<_, _>>()?;

        match self
            .inverse
            .refactor(&mut self.state, self.scaling, cancel)?
        {
            factor::Factorised::Cancelled => return Ok(Factored::Cancelled),
            factor::Factorised::Complete => {}
            factor::Factorised::Repaired { replacements } => {
                for (position, displaced) in replacements {
                    let value = kernel::at(&before, position.slot(), SITE)?;
                    self.state.primal_mut().set(displaced, value)?;
                }
            }
        }
        self.factorizations += 1;
        // The factor counts its eliminations, not the singletons it only passes over.
        self.scanned += SINGLETON * u64::from(self.scaling.rows());
        if self.values == Values::Current {
            self.recompute()?;
        }
        Ok(Factored::Yes)
    }

    /// Computes the values of the basics, which follow every factorization from here on. Until
    /// then only the nonbasics have theirs, and no pass before the primal pushes reads others.
    pub(super) fn settle(&mut self) -> Result<(), session::InvariantError> {
        self.values = Values::Current;
        self.recompute()
    }

    // x_B = −B⁻¹ N x_N.
    fn recompute(&mut self) -> Result<(), session::InvariantError> {
        self.right.clear();
        for (var, status) in self.state.partition().statuses() {
            if matches!(status, partition::Status::Basic(_)) {
                continue;
            }
            let value = self.state.primal().value(var)?;
            if value != 0.0 {
                self.scaling.add_column(var, -value, &mut self.right)?;
            }
        }
        self.scanned += kernel::ops(self.scaling.by_column().nonzeros());
        self.right.tidy();
        self.solved.clear();
        self.inverse
            .ftran(&self.right, &mut self.solved, route::Purpose::Primal)?;
        self.state.load_basics(&self.solved)
    }

    /// Exchanges the basic at `position` for `entering`, whose column is the last one solved. The
    /// leaving variable lands on `rest`.
    pub(super) fn exchange(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        rest: classify::Rest,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Factored, session::InvariantError> {
        let side = rest.side().ok_or(session::InvariantError { at: SITE })?;
        let leaving = self.state.partition().basic_at(position)?;
        self.state
            .placement()
            .pivot(position, entering, self.workspace.column(), side)?;
        self.scanned += kernel::ops(self.workspace.column().count()) + clock::SIMPLEX_PIVOT_OPS;
        *kernel::at_mut(&mut self.pair.rest, leaving.slot(), SITE)? = rest;
        *kernel::at_mut(&mut self.pair.rest, entering.slot(), SITE)? = classify::Rest::Interior;

        match self.inverse.update(position)? {
            Some(_) => self.factor(cancel),
            None => Ok(Factored::Yes),
        }
    }

    /// Nonbasics between their bounds.
    pub(super) fn superbasic(&self) -> Result<u32, session::InvariantError> {
        let mut count = 0;
        for (var, status) in self.state.partition().statuses() {
            let interior =
                kernel::at(&self.pair.rest, var.slot(), SITE)? == classify::Rest::Interior;
            count += u32::from(interior && !matches!(status, partition::Status::Basic(_)));
        }
        Ok(count)
    }

    pub(super) fn statuses(&self) -> Vec<snapshot::Status> {
        self.state
            .partition()
            .statuses()
            .map(|(_, status)| snapshot::Status::from(status))
            .collect()
    }

    /// The simplex method to finish with under the model's own costs: the dual one, unless more
    /// than one reduced cost in [`FEW`] rows is wrong-signed.
    ///
    /// Whether the basics are within their bounds does not count. The checks to come hold them to
    /// tighter ones, and the primal method meets a basic a hair outside with a phase one that
    /// forgets the costs, and so gives up a basis a few dual pivots from the optimum.
    pub(super) fn finisher(
        &mut self,
        tolerance: numerical::Feasibility,
    ) -> Result<policy::Method, session::InvariantError> {
        self.solved.clear();
        for (position, var) in self.state.partition().positions() {
            let cost = self.state.costs().base(var)?;
            if cost != 0.0 {
                self.solved.add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.scanned += kernel::ops(self.pair.rest.len());
        self.solved.tidy();
        self.workspace
            .btran_rhs(&mut self.inverse, &self.solved, route::Purpose::Dual)?;
        self.workspace.price_indexed(self.scaling, &self.state)?;
        let mut left = self.scaling.rows() / FEW;
        for (var, status) in self.state.partition().statuses() {
            let priced = self.workspace.row().value(var).unwrap_or(0.0);
            let reduced = self.state.costs().base(var)? - priced;
            let wrong = match status {
                partition::Status::Lower => !reduced.is_finite() || reduced < -tolerance.dual,
                partition::Status::Upper => !reduced.is_finite() || reduced > tolerance.dual,
                partition::Status::Basic(_) => false,
            };
            if wrong && !self.state.domain().fixed(var)? {
                let Some(fewer) = left.checked_sub(1) else {
                    return Ok(policy::Method::Primal);
                };
                left = fewer;
            }
        }
        Ok(policy::Method::Dual)
    }

    /// Exchanges the basic at `position` for `entering`, whose column is the last one solved, and
    /// leaves it where the pair has it.
    pub(super) fn evict(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Factored, session::InvariantError> {
        let leaving = self.state.partition().basic_at(position)?;
        let value = kernel::at(&self.pair.value, leaving.slot(), SITE)?;
        let side = self.state.domain().nearer(leaving, value)?;
        self.state
            .placement()
            .pivot(position, entering, self.workspace.column(), side)?;
        self.state.primal_mut().set(leaving, value)?;
        self.scanned += kernel::ops(self.workspace.column().count()) + clock::SIMPLEX_PIVOT_OPS;

        match self.inverse.update(position)? {
            Some(_) => self.factor(cancel),
            None => Ok(Factored::Yes),
        }
    }

    /// Charges the work since the last call to `clock`.
    pub(super) fn charge(&mut self, clock: &mut clock::DetClock) {
        let mut delta = self.inverse.take_delta();
        delta.touched.linear.price = self.workspace.take_priced();
        delta.priced.engine = std::mem::take(&mut self.scanned);
        delta.record(clock);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use crate::barrier::basis_recovery::{classify, frame};
    use crate::barrier::problem;
    use crate::model::{builder, fixture, row};
    use crate::policy::{self, numerical};
    use crate::{session, slot};

    #[test]
    fn finisher_chooses_primal_when_reduced_cost_is_non_finite() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::Equal(5))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
        let sess = session::Session::new(Arc::new(b.build()), policy::SimplexPolicy::default());
        let vars = sess.scaling().structurals() as usize + sess.scaling().rows() as usize;
        let pair = classify::Pair {
            value: vec![0.0; vars],
            point: vec![0.0; vars],
            reduced: vec![0.0; vars],
            ratio: vec![0.0; vars],
            rest: vec![classify::Rest::Lower; vars],
            sides: (0..vars)
                .map(|s| {
                    let (lo, hi) = sess
                        .state()
                        .domain()
                        .get(slot::Var::from_slot(s as u32))
                        .unwrap();
                    problem::Interval::of(Some(lo.round() as i64), Some(hi.round() as i64))
                })
                .collect(),
        };
        let mut recovered =
            frame::Frame::new(&sess, pair, &[Some(slot::Var::from_slot(x.get()))]).unwrap();
        recovered.factor(None).unwrap();
        // Force x to be infeasible so finisher prices reduced costs, then overflow costs so
        // `cost(y) - priced(y) = inf - inf = NaN`.
        recovered
            .state
            .primal_mut()
            .set(slot::Var::from_slot(x.get()), -10.0)
            .unwrap();
        // `Scaling::power` clamps each call to 2^1023, so two calls overflow costs to +inf and
        // yield `cost(y) - priced(y) = inf - inf = NaN`.
        let _ = recovered.state.rescale_costs(-1024);
        let _ = recovered.state.rescale_costs(-2048);
        let method = recovered
            .finisher(numerical::Feasibility::default())
            .unwrap();
        assert_eq!(method, policy::Method::Primal);
    }
}
