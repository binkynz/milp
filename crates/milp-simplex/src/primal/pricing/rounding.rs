//! Tells a reduced cost that is nothing but rounding from one worth a pivot.
//!
//! `d_j = c_j - a_jᵀy` carries an error in proportion to its terms. Where the multipliers are so
//! large that this passes the dual tolerance, an optimal basis still prices as improving, and the
//! pivots taken on it go round the bases of one vertex until every one of them is forbidden.
//!
//! # References
//!
//! - Nicholas J. Higham (2002). Accuracy and Stability of Numerical Algorithms, 2nd edition. SIAM, Philadelphia.

use crate::{scale, session, slot, state};

/// The rounding a reduced cost may carry over its terms: as much as the check for doubt at an
/// optimum lets it, so that no pivot is made on what that check takes for zero.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// Whether the phase-two reduced cost of `var` is no larger than the rounding of its own terms,
/// and the entries read to tell.
pub(crate) fn is_rounding(
    state: &state::State,
    scaling: &scale::Scaling,
    var: slot::Var,
) -> Result<(bool, u64), session::InvariantError> {
    let price = state.price();
    let mut magnitude = state.costs().working(var)?.abs();
    let mut read = 1_u64;
    for (row, value) in scaling.entries(var)? {
        let dual = price.dual(row).ok_or(session::InvariantError {
            at: &"primal_pricing::is_rounding",
        })?;
        magnitude += (value * dual).abs();
        read = read.saturating_add(1);
    }

    if !magnitude.is_finite() {
        return Ok((false, read));
    }
    Ok((price.reduced(var)?.abs() <= ROUNDING * magnitude, read))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::model::{builder, fixture, row};
    use crate::primal::pricing::rounding;
    use crate::session::{self, snapshot};
    use crate::{policy, scale, slot, solve, state};

    // Minimize over x_1 and x_2, whose columns are nearly parallel (their determinant is 1), so the
    // multipliers are far larger than the costs, and over combinations of the two that cost what
    // their parts do: each has a reduced cost of exactly zero, and any basis holding x_1 and x_2 is
    // optimal.
    #[test]
    fn a_vertex_priced_only_by_rounding_is_optimal_without_a_pivot() {
        const K: i64 = 10_000;
        let parts = [(1, 0), (0, 1)]
            .into_iter()
            .chain((1..8).flat_map(|p| (1..8).map(move |q| (p, q))));
        let mut builder = builder::Builder::new();
        let (mut upper_row, mut lower_row, mut costs) = (Vec::new(), Vec::new(), Vec::new());
        let mut statuses = Vec::new();
        for (p, q) in parts {
            let (range, status) = if p * q == 0 {
                (1_000, snapshot::Status::Basic)
            } else {
                (3, snapshot::Status::Lower)
            };
            let column = builder.column(fixture::bounds(0, range)).unwrap();
            upper_row.push((column, p * K + q * (K + 1)));
            lower_row.push((column, p * (K - 1) + q * K));
            costs.push((column, p * 70_000_001 + q * 30_000_007));
            statuses.push(status);
        }
        for (terms, side) in [(upper_row, 2 * K + 1), (lower_row, 2 * K - 1)] {
            builder
                .row(fixture::terms(terms), row::Range::Equal(500 * side))
                .unwrap();
            statuses.push(snapshot::Status::Lower);
        }
        let (builder, _) = builder.objective(fixture::terms(costs)).unwrap();
        let model = Arc::new(builder.build());

        let start = snapshot::Snapshot::from_statuses(&model, &statuses).unwrap();
        let mut settings = policy::SimplexPolicy::default();
        settings.dispatch.method = policy::Method::Primal;
        let mut session = session::Session::new(model, settings);
        session.load(&start).unwrap();
        let request = solve::Request::new(solve::Budget::new(solve::Pivots::new(1_000)));

        assert!(matches!(
            session.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert_eq!(session.counters().pivots, 0);
    }

    #[test]
    fn the_bound_follows_the_terms_and_not_the_tolerance() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 10)).unwrap();
        for _ in 0..2 {
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtMost(5))
                .unwrap();
        }
        let (builder, _) = builder.objective(fixture::terms([(x, 1)])).unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let var = slot::Var::from(x);
        let is_rounding = |state: &state::State| {
            let (is_rounding, read) = rounding::is_rounding(state, &scaling, var).unwrap();
            assert_eq!(read, 3);
            is_rounding
        };

        state.set_reduced(var, -1e-6).unwrap();
        assert!(!is_rounding(&state));
        for (row, dual) in [(0, 1e11), (1, -1e11)] {
            state
                .add_dual(milp_core::index::Key::from_slot(row), dual)
                .unwrap();
        }
        assert!(is_rounding(&state));
        state.set_reduced(var, -1.0).unwrap();
        assert!(!is_rounding(&state));
    }
}
