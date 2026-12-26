//! Reading of an interior pair as "at a bound" or "between bounds" for every variable.
//!
//! Complementarity drives one factor of `distance * |reduced cost|` to zero for each variable. Which
//! one is falling says on which side of the split the variable belongs, whatever the units; where
//! neither clearly is, the ratio of the two decides.

use milp_core::index::Key as _;

use crate::barrier::{self, kernel, problem};
use crate::primal::phase;
use crate::state::partition;
use crate::{scale, session, slot};

const SITE: &&str = &"basis_recovery::classify";

// Half the logarithm of the fall in complementarity a trend is measured over (`hsd::SPAN`).
const CLEAR: f64 = 2.3;

/// Where the pair puts a variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rest {
    Lower,
    Upper,
    /// Between its bounds, or free.
    Interior,
}

impl Rest {
    /// The nonbasic status that names this bound.
    pub(super) fn side(self) -> Option<partition::Status> {
        match self {
            Rest::Lower => Some(partition::Status::Lower),
            Rest::Upper => Some(partition::Status::Upper),
            Rest::Interior => None,
        }
    }

    /// `reduced` without the part this rest makes wrong-signed; zero if it is not a number.
    pub(super) fn clip(self, sides: problem::Interval, reduced: f64) -> f64 {
        match self {
            _ if reduced.is_nan() => 0.0,
            _ if sides.fixed() => reduced,
            Rest::Lower => reduced.max(0.0),
            Rest::Upper => reduced.min(0.0),
            Rest::Interior => 0.0,
        }
    }
}

/// A complementary pair in scaled units over columns then logicals.
#[derive(Clone, Debug)]
pub(super) struct Pair {
    /// Bounds with open and implied sides infinite.
    pub(super) sides: Vec<problem::Interval>,
    pub(super) value: Vec<f64>,
    /// The value before the variable was taken to its bound.
    pub(super) point: Vec<f64>,
    pub(super) reduced: Vec<f64>,
    pub(super) rest: Vec<Rest>,
    /// Distance to the nearest bound over the size of the reduced cost.
    pub(super) ratio: Vec<f64>,
}

impl Pair {
    /// Reads `point` in the units of `session`'s simplex, with each variable on exactly one side
    /// of the complementarity split.
    pub(super) fn read(
        session: &session::Session,
        problem: &problem::Problem,
        point: &barrier::Point,
    ) -> Result<Pair, session::InvariantError> {
        let scaling = session.scaling();
        let domain = session.state().domain();
        let price = scale::Scaling::power(-session.state().costs().exponent());
        let activity = problem.activity(&point.primal)?;
        let count = point.primal.len() + activity.len();
        let mut pair = Pair {
            sides: Vec::with_capacity(count),
            value: Vec::with_capacity(count),
            point: Vec::with_capacity(count),
            reduced: Vec::with_capacity(count),
            rest: Vec::with_capacity(count),
            ratio: Vec::with_capacity(count),
        };

        let values = point.primal.iter().chain(&activity);
        let multipliers = point.reduced_costs.iter().chain(&point.dual);
        for (index, ((value, multiplier), trend)) in
            values.zip(multipliers).zip(&point.trend).enumerate()
        {
            let var = slot::Var::from_slot(kernel::narrow(index, SITE)?);
            let (lower, upper) = domain.get(var)?;
            let steering = phase::effective_steering(session.model(), domain, var);
            let implied = match scaling.logical(var) {
                Some(row) => Some(kernel::at(&problem.rows, row.slot(), SITE)?),
                None => None,
            };
            let open = |steered: bool, side: fn(problem::Interval) -> f64| {
                steered || implied.is_some_and(|row| side(row).is_infinite())
            };
            let factor = scaling.box_factor(var);

            pair.push(
                problem::Interval {
                    lower: if open(steering.lower.is_steering(), |row| row.lower) {
                        f64::NEG_INFINITY
                    } else {
                        lower
                    },
                    upper: if open(steering.upper.is_steering(), |row| row.upper) {
                        f64::INFINITY
                    } else {
                        upper
                    },
                },
                value * factor,
                multiplier / factor * price,
                *trend,
            );
        }
        Ok(pair)
    }

    fn push(&mut self, sides: problem::Interval, value: f64, multiplier: f64, trend: f64) {
        let value = if value.is_finite() {
            value
        } else {
            sides.anchor()
        };
        let multiplier = if multiplier.is_finite() {
            multiplier
        } else {
            0.0
        };
        let nearest = if value - sides.lower <= sides.upper - value {
            (Rest::Lower, sides.lower)
        } else {
            (Rest::Upper, sides.upper)
        };
        let distance = sides.distance(value);
        // A variable with neither distance nor reduced cost says nothing: it rests at its bound.
        let ratio = match distance {
            distance if distance.is_infinite() => f64::INFINITY,
            0.0 => 0.0,
            distance => distance / multiplier.abs(),
        };
        let inside = if trend.abs() >= CLEAR {
            trend > 0.0
        } else {
            ratio > 1.0
        };
        self.point.push(value);
        let interior = !sides.fixed() && (distance.is_infinite() || inside);
        let (rest, value) = if interior {
            (Rest::Interior, value)
        } else {
            nearest
        };

        self.sides.push(sides);
        self.value.push(value);
        self.reduced.push(rest.clip(sides, multiplier));
        self.rest.push(rest);
        self.ratio.push(ratio);
    }

    /// The interior variables, the ones farthest inside first.
    pub(super) fn interior(&self) -> Result<Vec<slot::Var>, session::InvariantError> {
        let mut ranked = Vec::new();
        for (index, (rest, ratio)) in self.rest.iter().zip(&self.ratio).enumerate() {
            if *rest == Rest::Interior {
                ranked.push((*ratio, kernel::narrow(index, SITE)?));
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        Ok(ranked
            .into_iter()
            .map(|(_, slot)| slot::Var::from_slot(slot))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::barrier::basis_recovery::classify;
    use crate::barrier::problem;

    const EMPTY: classify::Pair = classify::Pair {
        sides: Vec::new(),
        value: Vec::new(),
        point: Vec::new(),
        reduced: Vec::new(),
        rest: Vec::new(),
        ratio: Vec::new(),
    };

    fn boxed(lower: f64, upper: f64) -> problem::Interval {
        problem::Interval { lower, upper }
    }

    #[test]
    fn each_variable_keeps_a_distance_or_a_reduced_cost_but_not_both() {
        let mut pair = EMPTY;
        pair.push(boxed(0.0, 4.0), 1e-9, 0.5, 0.0);
        pair.push(boxed(0.0, 4.0), 4.0 - 1e-9, -0.5, 0.0);
        pair.push(boxed(0.0, 4.0), 1.5, -1e-9, 0.0);
        pair.push(boxed(0.0, f64::INFINITY), 1e-9, -0.5, 0.0);
        pair.push(boxed(3.0, 3.0), 3.0, -0.5, 0.0);
        pair.push(boxed(f64::NEG_INFINITY, f64::INFINITY), 0.0, 0.5, 0.0);

        assert_eq!(
            pair.rest,
            [
                classify::Rest::Lower,
                classify::Rest::Upper,
                classify::Rest::Interior,
                classify::Rest::Lower,
                classify::Rest::Lower,
                classify::Rest::Interior,
            ]
        );
        assert_eq!(pair.value, [0.0, 4.0, 1.5, 0.0, 3.0, 0.0]);
        assert_eq!(pair.reduced, [0.5, -0.5, 0.0, 0.0, -0.5, 0.0]);
    }

    #[test]
    fn a_clear_trend_overrules_the_ratio_and_a_weak_one_does_not() {
        let mut pair = EMPTY;
        for trend in [5.0, -5.0, 1.0, -1.0, f64::NAN] {
            pair.push(boxed(0.0, 4.0), 1e-6, 1e-3, trend);
            pair.push(boxed(0.0, 4.0), 1e-3, 1e-6, trend);
        }
        let interior: Vec<bool> = pair
            .rest
            .iter()
            .map(|&rest| rest == classify::Rest::Interior)
            .collect();

        assert_eq!(
            interior,
            [
                true, true, false, false, false, true, false, true, false, true
            ]
        );
    }

    #[test]
    fn numbers_that_are_not_finite_rest_on_an_owned_side() {
        let mut pair = EMPTY;
        pair.push(boxed(f64::NEG_INFINITY, 4.0), f64::NAN, f64::NAN, 0.0);
        pair.push(boxed(-1.0, 4.0), f64::INFINITY, f64::NEG_INFINITY, 0.0);

        assert_eq!(pair.value, [4.0, -1.0]);
        assert_eq!(pair.reduced, [0.0, 0.0]);
    }

    #[test]
    fn a_reduced_cost_keeps_only_the_sign_its_rest_allows() {
        let sides = boxed(0.0, 4.0);

        assert_eq!(classify::Rest::Lower.clip(sides, 2.0), 2.0);
        assert_eq!(classify::Rest::Lower.clip(sides, -2.0), 0.0);
        assert_eq!(classify::Rest::Upper.clip(sides, -2.0), -2.0);
        assert_eq!(classify::Rest::Interior.clip(sides, 2.0), 0.0);
        assert_eq!(classify::Rest::Lower.clip(boxed(4.0, 4.0), -2.0), -2.0);
        assert_eq!(classify::Rest::Upper.clip(boxed(4.0, 4.0), f64::NAN), 0.0);
    }

    #[test]
    fn interior_variables_are_ranked_by_ratio_then_index() {
        let mut pair = EMPTY;
        for (value, multiplier) in [(2.0, 0.5), (3.0, 0.1), (0.0, 1.0), (2.0, 0.5)] {
            pair.push(boxed(0.0, 9.0), value, multiplier, 1.0);
        }
        let order: Vec<usize> = pair
            .interior()
            .unwrap()
            .into_iter()
            .map(milp_core::index::Key::slot)
            .collect();

        assert_eq!(order, [1, 0, 3]);
    }
}
