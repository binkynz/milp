//! Finding an optimum whose tolerances could hide another objective, and the tolerances to pivot on from it.
//!
//! A tolerance bounds a violation, not what it does to the objective: a basic 5e-8 outside its
//! bound moves the objective by that much times the bound's shadow price, and a reduced cost with
//! the wrong sign by as much as its size times the variable's range. On wide coefficients either
//! factor can pass 1e9. Such an optimum is refined first, as most of these are what computing it
//! left behind, and pivoted on from under a strict tolerance on the side still in doubt. What that
//! ends in stands; pivots that keep gaining nothing show that the ranges hide nothing within reach,
//! and the optimum stands as it was. Numerical trouble shows nothing: the optimum is given back,
//! reported as in doubt.
//!
//! # References
//!
//! - Ambros M. Gleixner, Daniel E. Steffy, Kati Wolter (2016). Iterative refinement for linear programming. INFORMS Journal on Computing 28(3):449-464.

use milp_core::index::Key as _;

use crate::state::{domain, partition};
use crate::{policy, scale, session, slot, state};

/// The largest reduced cost of the wrong sign taken for zero.
const DUAL: f64 = 1e-12;

/// The share of the objective the reduced costs of the wrong sign may hide.
const OBJECTIVE: f64 = 1e-7;

/// The share of the objective one basic outside its bound may hide.
const VIOLATION: f64 = 1e-10;

/// The share of the objective that rounding `x_B` may show before it is refined.
const REFINED: f64 = 1e-8;

/// The rounding a sum may carry, over its largest term.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// Pivots in a row that gain nothing after which the strict tolerances are given up.
pub(crate) const PATIENCE: u32 = 64;

/// The policy a basis works under, and the feasibility tolerances it goes back to while a solve
/// holds it to the strict ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Tolerances {
    pub(super) policy: policy::SimplexPolicy,
    relaxed: Option<policy::Feasibility>,
    settled: bool,
}

impl Tolerances {
    pub(super) const fn new(policy: policy::SimplexPolicy) -> Tolerances {
        Tolerances {
            policy,
            relaxed: None,
            settled: false,
        }
    }

    /// Takes the strict tolerance on the side in doubt; false when the policy is already as strict,
    /// the solve has settled, or the primal side took one already: the next follows the objective,
    /// and could without end.
    pub(super) fn sharpen(&mut self, doubt: Doubt) -> bool {
        if self.settled {
            return false;
        }
        let current = self.policy.numerical.feasibility;
        let relaxed = self.relaxed.unwrap_or(current);
        let mut strict = current;
        match doubt {
            Doubt::Primal(tolerance) if current.primal == relaxed.primal => {
                strict.primal = current.primal.min(tolerance);
            }
            Doubt::Dual => strict.dual = current.dual.min(DUAL),
            Doubt::Primal(_) | Doubt::Rounding => {}
        }
        if strict == current {
            return false;
        }
        self.relaxed = Some(relaxed);
        self.policy.numerical.feasibility = strict;
        true
    }

    /// Whether a strict tolerance is in force.
    pub(super) const fn strict(&self) -> bool {
        self.relaxed.is_some()
    }

    /// Goes back to the policy's own tolerances for the rest of the solve; false when they hold.
    pub(super) fn settle(&mut self) -> bool {
        let strict = self.strict();
        self.relax();
        self.settled = strict;
        strict
    }

    pub(super) fn relax(&mut self) {
        self.settled = false;
        if let Some(relaxed) = self.relaxed.take() {
            self.policy.numerical.feasibility = relaxed;
        }
    }
}

/// What about an optimum its tolerances could hide another objective behind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Doubt {
    /// A basic lies outside its bound by more than rounding, far enough to move the objective by a
    /// [`VIOLATION`] share; with the tolerance to hold the basics to instead.
    Primal(f64),
    /// The reduced costs of the wrong sign, each over its variable's whole range, add up to more
    /// than a [`OBJECTIVE`] share of it.
    Dual,
    /// Neither, but what computing `x_B` left behind could show in the objective.
    Rounding,
}

/// What of an accepted optimum is in doubt, the primal side first, if anything is.
///
/// A violation is taken to move the objective by itself times the spread of the scaled
/// coefficients, which one pivot can carry it by, times the largest cost. One that is lost in the
/// rounding of every row it enters is none: no pivot could tell it from a zero.
pub(crate) fn doubt(
    state: &state::State,
    scaling: &scale::Scaling,
) -> Result<Option<Doubt>, session::InvariantError> {
    let objective = size(state)?;
    let reach = scaling.spread() * (state.costs().largest() / objective).max(1.0);
    let tolerance = VIOLATION / reach;
    let (partition, domain) = (state.partition(), state.domain());
    let (mut hidden, mut widest) = (0.0_f64, 0.0_f64);
    let mut outside = Vec::new();
    for slot in 0..partition.vars() {
        let var = slot::Var::from_slot(slot);
        let value = state.primal().value(var)?;
        let status = partition.status(var)?;
        if matches!(status, partition::Status::Basic(_)) {
            widest = widest.max(value.abs());
            let allowance = domain::Allowance::Loose(tolerance);
            let violation = domain.violation(var, value, allowance)?;
            if violation != 0.0 {
                outside.push((var, violation.abs()));
            }
            continue;
        }

        let reduced = state.price().reduced(var)?;
        let wrong = match status {
            _ if domain.is_free_interior(var, value) => true,
            partition::Status::Lower => reduced < 0.0,
            partition::Status::Upper => reduced > 0.0,
            partition::Status::Basic(_) => false,
        };
        if wrong && reduced.abs() > DUAL && !domain.fixed(var)? {
            let (lower, upper) = domain.get(var)?;
            let gain = reduced.abs() * (upper - lower);
            if gain > 0.0 && reduced.abs() > rounding(state, scaling, var)? {
                hidden += gain;
            }
        }
    }
    if let Some(least) = least_shown(state, scaling, &outside)? {
        return Ok(Some(Doubt::Primal(least / 2.0)));
    }
    if hidden > OBJECTIVE * objective {
        return Ok(Some(Doubt::Dual));
    }
    let shows = f64::EPSILON * widest * reach > REFINED;
    Ok(shows.then_some(Doubt::Rounding))
}

/// The gain of one pivot under which [`PATIENCE`] of them in a row amount to nothing.
pub(super) fn idle_gain(state: &state::State) -> Result<f64, session::InvariantError> {
    Ok(OBJECTIVE * size(state)? / f64::from(PATIENCE))
}

// The magnitude of the working objective, at least one unit of the model's.
fn size(state: &state::State) -> Result<f64, session::InvariantError> {
    let (objective, _) = state.working_objective()?;
    let unit = scale::Scaling::power(-state.costs().exponent());
    Ok(objective.abs().max(unit))
}

// The least of the violations `outside` that some row of its variable shows over the rounding of
// its own terms, if any does.
fn least_shown(
    state: &state::State,
    scaling: &scale::Scaling,
    outside: &[(slot::Var, f64)],
) -> Result<Option<f64>, session::InvariantError> {
    if outside.is_empty() {
        return Ok(None);
    }
    let at = || session::InvariantError {
        at: &"sharpness::least_shown",
    };
    let partition = state.partition();
    let mut terms = vec![0.0_f64; partition.rows() as usize];
    for slot in 0..partition.vars() {
        let var = slot::Var::from_slot(slot);
        let value = state.primal().value(var)?;
        if value == 0.0 {
            continue;
        }
        for (row, entry) in scaling.entries(var)? {
            let largest = terms.get_mut(row.slot()).ok_or_else(at)?;
            *largest = largest.max((entry * value).abs());
        }
    }
    let mut least: Option<f64> = None;
    for &(var, violation) in outside {
        for (row, entry) in scaling.entries(var)? {
            let largest = terms.get(row.slot()).ok_or_else(at)?;
            if (entry * violation).abs() > f64::EPSILON * largest {
                least = Some(least.map_or(violation, |least| least.min(violation)));
                break;
            }
        }
    }
    Ok(least)
}

// What the terms of d_j = c_j − Σ_i a_ij y_i can leave behind in rounding.
fn rounding(
    state: &state::State,
    scaling: &scale::Scaling,
    var: slot::Var,
) -> Result<f64, session::InvariantError> {
    let mut magnitude = state.costs().working(var)?.abs();
    for (row, value) in scaling.entries(var)? {
        let dual = state.price().dual(row).ok_or(session::InvariantError {
            at: &"sharpness::rounding",
        })?;
        magnitude += (value * dual).abs();
    }
    Ok(ROUNDING * magnitude)
}
