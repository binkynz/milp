//! Shared terminal certification helpers for dual and primal simplex solves.
//!
//! Houses model-unit unscaled optimality checks (`Unscaled`), lowered objective-exponent retry
//! accounting with weak-duality bound retention (`Retry`, `Held`), strict tolerance escalation
//! (`Strictness`), and finite-steering outward bound retreat and surrogate settlement
//! (`retreat_steering`, `settle_steered`) so both simplex engines certify vertices identically.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.

#[cfg(any(test, debug_assertions))]
use milp_core::index;
use milp_core::index::Key as _;

use crate::basis::unscaled;
#[cfg(any(test, debug_assertions))]
use crate::basis::{inverse, maintenance, recompute};
#[cfg(any(test, debug_assertions))]
use crate::factor::route;
#[cfg(any(test, debug_assertions))]
use crate::sparse::scattered;
use crate::state::{domain, partition};
use crate::{counter, model, policy, scale, session, slot, solve, state};

/// Origin of the iterate read by the unscaled model-unit reduced-cost check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CarryOrigin {
    Full,
    Carried,
}

/// Which primal/dual tolerance a solve applies. Starts `Loose`; an optimum whose vertex failed its
/// exact check escalates to `Strict`, and if nonbasics rest on single steering stand-in sides with
/// favorable opposite reduced costs, one `Retreated` pass moves them to their finite bounds before
/// concluding surrogate optimality or trouble.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Strictness {
    #[default]
    Loose,
    Strict,
    Retreated,
}

impl Strictness {
    /// Where a solve that goes on past an accepted optimum stands: an escalation holds, but its
    /// retreat is available again to the vertices to come.
    pub(crate) fn resumed(self) -> Strictness {
        match self {
            Strictness::Loose => Strictness::Loose,
            Strictness::Strict | Strictness::Retreated => Strictness::Strict,
        }
    }

    pub(crate) fn allowance(self, tolerance: f64) -> domain::Allowance {
        match self {
            Strictness::Loose => domain::Allowance::Loose(tolerance),
            Strictness::Strict | Strictness::Retreated => domain::Allowance::Strict(tolerance),
        }
    }
}

/// Where an optimum's exact vertex check leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Settlement {
    /// Pivot on from the recomputed iterate.
    Continue,
    /// Settle the optimum: its vertex passed, or rests on a stand-in pushed outward.
    Settled,
    Stop(solve::Cause),
}

/// Settles a failed vertex if some nonbasic rests on a stand-in side in force whose reduced cost
/// pushes it outward beyond `dual_tolerance`; otherwise returns numerical vertex trouble.
pub(crate) fn settle_steered(
    model: &model::Model,
    state: &state::State,
    dual_tolerance: f64,
) -> Result<Settlement, session::InvariantError> {
    if model.steered() {
        for slot in 0..state.partition().vars() {
            let var = slot::Var::from_slot(slot);
            let steering = match model.bounds(var) {
                Some(built) => model
                    .steering_of(var)
                    .in_force(built, state.domain().bounds(var)?),
                None => model.steering_of(var),
            };
            let reduced = state.price().reduced(var)?;
            let outward = match state.partition().status(var)? {
                partition::Status::Lower => {
                    steering.lower.is_steering() && reduced > dual_tolerance
                }
                partition::Status::Upper => {
                    steering.upper.is_steering() && reduced < -dual_tolerance
                }
                partition::Status::Basic(_) => false,
            };
            if outward {
                return Ok(Settlement::Settled);
            }
        }
    }
    Ok(Settlement::Stop(solve::Cause::Numerical(
        solve::Trouble::Vertex,
    )))
}

/// The nonbasics [`retreat_steering`] took off their stand-ins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Retreat {
    /// Every one of them.
    pub(crate) moved: u32,
    /// Those with no bound of their own, which rest at zero inside their box.
    pub(crate) free: u32,
}

/// Retreats nonbasic variables resting on steering stand-in bounds with reduced costs permitting
/// motion to their opposite finite owned bound, or to zero where they have none, so 53-bit
/// stand-in cancellation does not mask a valid vertex.
pub(crate) fn retreat_steering(
    model: &model::Model,
    state: &mut state::State,
    dual_tolerance: f64,
) -> Result<Retreat, session::InvariantError> {
    let mut retreat = Retreat::default();
    if !model.steered() {
        return Ok(retreat);
    }

    for slot in 0..state.partition().vars() {
        let var = slot::Var::from_slot(slot);
        if state.domain().fixed(var)? || state.rows().saved(var).is_some() {
            continue;
        }
        let status = state.partition().status(var)?;
        let Some(built) = model.bounds(var) else {
            continue;
        };
        let now = state.domain().bounds(var)?;
        let steering = model.steering_of(var).in_force(built, now);
        let reduced = state.price().reduced(var)?;
        let opposite = match (
            status,
            steering.lower.is_steering(),
            steering.upper.is_steering(),
        ) {
            (partition::Status::Lower, true, false) if reduced <= dual_tolerance => {
                Some(partition::Status::Upper)
            }
            (partition::Status::Upper, false, true) if reduced >= -dual_tolerance => {
                Some(partition::Status::Lower)
            }
            (partition::Status::Lower | partition::Status::Upper, true, true)
                if reduced.abs() <= dual_tolerance
                    && !state
                        .domain()
                        .is_free_interior(var, state.primal().value(var)?) =>
            {
                state.placement().rest_free(var)?;
                retreat.moved = retreat.moved.saturating_add(1);
                retreat.free = retreat.free.saturating_add(1);
                None
            }
            _ => None,
        };
        if let Some(side) = opposite {
            state.placement().rest(var, side)?;
            retreat.moved = retreat.moved.saturating_add(1);
        }
    }
    Ok(retreat)
}

/// Tracks objective-exponent retries when reduced costs fail in unscaled model units.
///
/// Every solve starts idle, counting its pivots across continuations; the first optimum whose
/// reduced costs fail in model units starts the retry, whose rounds together may spend
/// `RETRY_FLOOR` pivots plus one in `RETRY_SHARE` of the pivots made before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retry {
    Idle {
        pivots: u64,
    },
    Active {
        exponent: i32,
        used: u64,
        allowance: u64,
    },
}

impl Default for Retry {
    fn default() -> Retry {
        Retry::Idle { pivots: 0 }
    }
}

impl Retry {
    /// The exponent in force while the retry is active.
    pub(crate) fn exponent(self) -> Option<i32> {
        match self {
            Retry::Idle { .. } => None,
            Retry::Active { exponent, .. } => Some(exponent),
        }
    }

    /// A round at `exponent`; the first one sets the allowance.
    pub(crate) fn round(self, exponent: i32) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Active {
                exponent,
                used: 0,
                allowance: policy::RETRY_FLOOR.saturating_add(pivots / policy::RETRY_SHARE),
            },
            Retry::Active {
                used, allowance, ..
            } => Retry::Active {
                exponent,
                used,
                allowance,
            },
        }
    }

    /// `made` more pivots.
    pub(crate) fn pivoted(self, made: u64) -> Retry {
        match self {
            Retry::Idle { pivots } => Retry::Idle {
                pivots: pivots.saturating_add(made),
            },
            Retry::Active {
                exponent,
                used,
                allowance,
            } => Retry::Active {
                exponent,
                used: used.saturating_add(made),
                allowance,
            },
        }
    }

    /// The pivots the rounds made, `made` more included.
    pub(crate) fn used(self, made: u64) -> u64 {
        match self {
            Retry::Idle { .. } => 0,
            Retry::Active { used, .. } => used.saturating_add(made),
        }
    }

    /// Whether the rounds spent their allowance, `made` more pivots included.
    pub(crate) fn capped(self, made: u64) -> bool {
        match self {
            Retry::Idle { .. } => false,
            Retry::Active { allowance, .. } => self.used(made) >= allowance,
        }
    }

    /// A continued solve goes back to the lowered exponent its last chunk left at.
    pub(crate) fn resume(self, state: &mut state::State, counters: &mut counter::Counters) {
        if let Some(exponent) = self.exponent() {
            Retry::rescale(state, counters, exponent, unscaled::Prices::Scaled);
        }
    }

    /// Leaving the solve: the active objective back at the exponent its activation chose, and `y`
    /// and `d` with it, so every reader after the solve sees the model's exponent.
    pub(crate) fn leave(self, state: &mut state::State, counters: &mut counter::Counters) {
        let activated = state.costs().activated();
        if self
            .exponent()
            .is_some_and(|exponent| exponent != activated)
        {
            Retry::rescale(state, counters, activated, unscaled::Prices::Scaled);
        }
    }

    /// A cutoff in the model's units, in the scaled units of the active objective as it stands.
    pub(crate) fn scaled_cutoff(state: &state::State, cutoff: Option<i64>) -> Option<f64> {
        cutoff.map(|cutoff| cutoff as f64 * scale::Scaling::power(-state.costs().exponent()))
    }

    /// The active objective at `2^-exponent` from whichever exponent it is at, and `y` and `d`
    /// scaled with it unless they are about to be recomputed; every pass is counted.
    pub(crate) fn rescale(
        state: &mut state::State,
        counters: &mut counter::Counters,
        exponent: i32,
        prices: unscaled::Prices,
    ) {
        let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
        counters.passed(state.rescale_costs(exponent));
        if prices == unscaled::Prices::Scaled {
            counters.passed(state.scale_prices(factor));
        }
    }
}

#[cfg(any(test, debug_assertions))]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Audit {
    rows: scattered::Scattered<slot::Row>,
    solved: scattered::Scattered<slot::Position>,
    positions: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
}

#[cfg(any(test, debug_assertions))]
impl Audit {
    pub(crate) fn new(rows: u32) -> Audit {
        Audit {
            rows: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
        }
    }

    pub(crate) fn carried(
        &mut self,
        inverse: &mut inverse::Inverse,
        recompute: &mut recompute::Recompute,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        self.primal(
            inverse,
            scaling,
            state,
            tolerances.numerical.feasibility.primal,
        )?;

        let primal = recompute.unobserved(|recompute| {
            recompute.primal_residual(scaling, state, tolerances.acceptance.residual)
        })?;
        let dual = Audit::dual_residual(scaling, state, tolerances.acceptance.residual)?;
        if primal.and(dual) != maintenance::Residual::Within {
            return Err(session::InvariantError {
                at: &"audit::carried residual",
            });
        }

        let costs = state.costs();
        let widened = scale::Scaling::power(costs.activated().saturating_sub(costs.exponent()));
        self.duals(
            inverse,
            scaling,
            state,
            tolerances.numerical.feasibility.dual * widened,
        )
    }

    fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let drifted = session::InvariantError {
            at: &"audit::primal",
        };

        self.rows.clear();
        let mut largest: f64 = 0.0;
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let value = state.primal().value(var)?;
            largest = recompute::Recompute::larger(largest, value);
            if value != 0.0 {
                scaling.add_column(var, -value, &mut self.rows)?;
            }
        }
        self.rows.tidy();
        let (rows, solved) = (&self.rows, &mut self.solved);
        inverse.unobserved(|inverse| inverse.ftran(rows, solved, route::Purpose::Primal))?;
        self.rows.clear();

        let bound = largest * scaling.largest();
        for (position, var) in state.partition().positions() {
            let fresh = self.solved.value(position).ok_or(drifted)?;
            let carried = state.primal().value(var)?;
            if maintenance::Residual::of(
                (fresh - carried).abs(),
                tolerance * (1.0 + fresh.abs() + bound),
            ) != maintenance::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let drifted = session::InvariantError {
            at: &"audit::duals",
        };

        self.positions.clear();
        let mut largest_cost: f64 = 0.0;
        for (position, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest_cost = recompute::Recompute::larger(largest_cost, cost);
            if cost != 0.0 {
                self.positions
                    .add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.positions.tidy();
        let (positions, duals) = (&self.positions, &mut self.duals);
        inverse.unobserved(|inverse| inverse.btran(positions, duals, route::Purpose::Dual))?;
        self.positions.clear();

        let mut fresh = index::Vec::new();
        fresh.fill(state.partition().rows(), 0.0);
        for (row, value) in self.duals.entries() {
            if !value.is_finite() {
                return Err(drifted);
            }
            *fresh.get_mut(row).ok_or(drifted)? = value;
        }
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let cost = state.costs().working(var)?;
            let mut dot = 0.0;
            let mut abs_dot = 0.0;
            for (row, value) in scaling.entries(var)? {
                let y = fresh.get(row).copied().ok_or(drifted)?;
                let term = value * y;
                dot += term;
                abs_dot += term.abs();
            }
            let d = cost - dot;
            let carried = state.price().reduced(var)?;
            let scale = recompute::Recompute::larger(
                recompute::Recompute::larger(largest_cost, cost),
                abs_dot,
            );
            if maintenance::Residual::of((d - carried).abs(), tolerance * (1.0 + d.abs() + scale))
                != maintenance::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    fn dual_residual(
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let mut residual: f64 = 0.0;
        let mut largest: f64 = 0.0;

        for (_, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest = recompute::Recompute::larger(largest, cost);
            residual =
                recompute::Recompute::larger(residual, cost - scaling.dot(var, state.price().y())?);
        }
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use super as verification;
    use crate::basis::{inverse, recompute};
    use crate::model::{
        row, {builder, fixture},
    };
    use crate::policy;
    use crate::sparse::scattered;
    use crate::{bound, slot, solve};

    impl verification::Retry {
        /// An active retry with no pivots left, for a test that must reach the cap.
        pub(crate) fn spent(self) -> verification::Retry {
            match self {
                verification::Retry::Idle { .. } => self,
                verification::Retry::Active { exponent, used, .. } => verification::Retry::Active {
                    exponent,
                    used,
                    allowance: used,
                },
            }
        }
    }

    #[test]
    fn an_idle_retry_lowers_nothing_and_is_never_capped() {
        let retry = verification::Retry::default().pivoted(10);

        assert_eq!(retry.exponent(), None);
        assert_eq!(retry.used(1_000_000), 0);
        assert!(!retry.capped(u64::MAX));
    }

    #[test]
    fn the_rounds_share_one_allowance_set_by_the_pivots_before_the_first() {
        let before = 64 * policy::RETRY_SHARE;
        let retry = verification::Retry::default()
            .pivoted(before - 1)
            .pivoted(1)
            .round(20);
        let allowance = policy::RETRY_FLOOR + 64;

        assert_eq!(retry.exponent(), Some(20));
        assert!(!retry.capped(allowance - 1));
        assert!(retry.capped(allowance));

        let again = retry.pivoted(5).round(17);
        assert_eq!(again.exponent(), Some(17));
        assert_eq!(again.used(0), 5);
        assert!(!again.capped(allowance - 6));
        assert!(again.capped(allowance - 5));
    }

    #[test]
    fn carried_audit_allows_cancellation_from_large_coefficients_and_costs() {
        let big = 1_i64 << 40;
        let a_x = 7_i64 << 20;
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let y = build.column(fixture::bounds(0, 2)).unwrap();
        let z = build.column(fixture::bounds(0, 2)).unwrap();
        let w = build.column(fixture::bounds(0, 10)).unwrap();
        let u = build.column(fixture::bounds(0, 2)).unwrap();
        build
            .row(
                fixture::terms([(x, a_x), (y, big), (z, -big + 3)]),
                row::Range::Equal(a_x + 3),
            )
            .unwrap();
        build
            .row(fixture::terms([(w, 7), (u, 7)]), row::Range::Equal(21))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([
                (x, 1_i64 << 20),
                (y, big),
                (z, big),
                (w, big),
                (u, big - (1_i64 << 24)),
            ]))
            .unwrap();
        let model = Arc::new(build.build());

        let mut engine =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(1_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let _ = engine.tighten(y, bound::Side::Lower, 1).unwrap();
        let _ = engine.tighten(z, bound::Side::Lower, 1).unwrap();
        let before = engine.counters();
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(engine.counters().search.carried_acceptances > before.search.carried_acceptances);

        let scaling = engine.scaling();
        let mut state = engine.state().clone();
        let mut inv = inverse::Inverse::new(
            scaling,
            policy::SimplexPolicy {
                dispatch: policy::DispatchPolicy {
                    hypersparsity: policy::Hypersparsity::Off,
                    ..policy::DispatchPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            },
        );
        inv.refactor(&mut state, scaling, None).unwrap();
        let mut recompute = recompute::Recompute::new(scaling.rows());
        let tolerances = policy::SimplexPolicy::default();
        recompute
            .check(&mut inv, scaling, &mut state, &tolerances)
            .unwrap();

        let x_var = slot::Var::from_slot(0);
        let u_var = slot::Var::from_slot(4);
        let pos = match state.partition().status(x_var).unwrap() {
            crate::state::partition::Status::Basic(pos) => pos,
            other => panic!("expected x basic, got {other:?}"),
        };
        let fresh_x = state.primal().value(x_var).unwrap();
        let fresh_u_d = state.price().reduced(u_var).unwrap();
        let primal_drift = 5e-5;
        let dual_drift = 2e-5;
        let load_x = |state: &mut crate::state::State, delta: f64| {
            let mut drifted_x = scattered::Scattered::new(scaling.rows());
            for (position, var) in state.partition().positions() {
                let value = if position == pos {
                    fresh_x + delta
                } else {
                    state.primal().value(var).unwrap()
                };
                drifted_x
                    .add(position, value, scattered::Mode::Sparse)
                    .unwrap();
            }
            state.load_basics(&drifted_x).unwrap();
        };
        load_x(&mut state, primal_drift);
        state.set_reduced(u_var, fresh_u_d + dual_drift).unwrap();

        let mut audit = super::Audit::new(scaling.rows());
        audit
            .carried(&mut inv, &mut recompute, scaling, &state, &tolerances)
            .unwrap();

        state.set_reduced(u_var, fresh_u_d + 5e-4).unwrap();
        assert_eq!(
            audit.carried(&mut inv, &mut recompute, scaling, &state, &tolerances),
            Err(crate::session::InvariantError {
                at: &"audit::duals"
            })
        );

        state.set_reduced(u_var, fresh_u_d).unwrap();
        load_x(&mut state, 1e-3);
        assert_eq!(
            audit.carried(&mut inv, &mut recompute, scaling, &state, &tolerances),
            Err(crate::session::InvariantError {
                at: &"audit::primal"
            })
        );
    }
}
