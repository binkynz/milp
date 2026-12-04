//! Exact integer reduced-cost bound tightening from a safe LP optimum.
//!
//! # References
//!
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization. Wiley, New York.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use std::cmp::Ordering;

use milp_simplex::{bound, solution};

use crate::invariant;
use crate::lp::{change, domain, formulation};
use crate::model::column as core_column;

/// Computes exact reduced-cost bound tightenings for all unfixed integer columns at an LP
/// optimum `view` with safe dual lower bound `safe`, valid for every feasible solution whose
/// engine objective does not exceed `cutoff`.
///
/// Fails with [`invariant::Error`] if reading a safe reduced cost from `view` fails.
pub fn fixings(
    view: &solution::View<'_>,
    safe: &bound::Safe,
    formulation: &formulation::Formulation,
    domain: &domain::Domain,
    cutoff: i64,
) -> Result<(Vec<change::Change>, u64), invariant::Error> {
    const MARGIN: f64 = 1e-9;
    let bound_value = safe.value();
    let gap = cutoff as f64 - bound_value.approximate();
    if gap.is_nan() || gap < 0.0 {
        return Ok((Vec::new(), 0));
    }

    let at = |_| invariant::Error::new(&"lp::reduced_cost::fixings");
    let free = domain.free();
    let mut changes = Vec::new();
    let mut scanned = 0_u64;

    for (id, integrality) in formulation.map().columns() {
        if integrality != core_column::Integrality::Integer {
            continue;
        }
        let Some(interval) = domain.of(id).filter(|_| !domain.settled(id)) else {
            continue;
        };
        let Some(width) = interval.upper().checked_sub(interval.lower()) else {
            continue;
        };
        if width <= 0 {
            continue;
        }
        let Some((lower_side, upper_side)) = domain.sides(id) else {
            continue;
        };
        scanned = scanned.saturating_add(1);
        let Some(reduced) = view.safe_reduced_cost(id.column()).map_err(at)? else {
            continue;
        };
        let value = reduced.value();
        let (step, side) = match value.sign() {
            Ordering::Greater if !free || lower_side.finite().is_some() => {
                (value, bound::Side::Upper)
            }
            Ordering::Less if !free || upper_side.finite().is_some() => {
                let Some(negated) = value.negated() else {
                    continue;
                };
                (negated, bound::Side::Lower)
            }
            Ordering::Greater | Ordering::Less | Ordering::Equal => continue,
        };
        let estimate = gap / step.approximate();
        if estimate.is_nan() || estimate >= width as f64 * (1.0 + MARGIN) + 1.0 {
            continue;
        }
        let Some(steps) = bound_value
            .steps_within(&step, cutoff)
            .and_then(|steps| i64::try_from(steps).ok())
        else {
            continue;
        };
        if steps >= width {
            continue;
        }
        let tightened = match side {
            bound::Side::Upper => change::Change::new(id, side, interval.lower() + steps),
            bound::Side::Lower => change::Change::new(id, side, interval.upper() - steps),
        };
        changes.push(tightened);
    }

    Ok((changes, scanned))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::{bound, column as engine_column, outcome, row as engine_row, solve};

    use crate::lp::{self, domain, formulation, reduced_cost};
    use crate::model::{builder, column as core_column, level, row as core_row};

    #[test]
    fn exact_reduced_cost_fixing_tightens_expensive_columns_without_eliminating_valid_points() {
        // min 10 x0 + 1 x1  s.t.  x0 + x1 >= 1, x0 in [0, 3], x1 in [0, 3].
        // LP opt is (0, 1) with obj = 1, rc(x0) = 9.
        // With cutoff = 12: x0 <= 0 + floor((12 - 1)/9) = 1.
        // Every feasible integer point with obj <= 12 satisfies x0 <= 1.
        let mut built = builder::Builder::new();
        let Ok(bounds) = engine_column::Bounds::new(0, 3) else {
            return;
        };
        let Ok(x0) = built.column(bounds, core_column::Integrality::Integer) else {
            return;
        };
        let Ok(x1) = built.column(bounds, core_column::Integrality::Integer) else {
            return;
        };
        assert!(
            built
                .row(
                    vec![(x0, 1), (x1, 1)],
                    engine_row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .is_ok()
        );
        let Ok(obj) = built.objective(vec![(x0, 10), (x1, 1)]) else {
            return;
        };
        assert!(
            built
                .level(level::Level::new(
                    obj,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .is_ok()
        );

        let Ok(form) = formulation::Formulation::new(Arc::new(built.build())) else {
            return;
        };
        let mut node_lp = lp::NodeLp::new(form);
        let Some(lp_x0) = node_lp.formulation().column(x0) else {
            return;
        };
        let steering = node_lp.trail().steering();
        let (formulation, engine) = node_lp.parts();
        let Some(dom) = domain::Domain::read(engine, formulation.map(), steering) else {
            return;
        };
        let solved = engine.solve(solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(100),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        });
        let Ok(outcome::Outcome::Optimal(view)) = solved else {
            assert!(matches!(solved, Ok(outcome::Outcome::Optimal(_))));
            return;
        };
        let safe_res = view.safe();
        assert!(matches!(safe_res, Ok(Some(_))));
        let Ok(Some(safe)) = safe_res else {
            return;
        };
        let fixed_res = reduced_cost::fixings(&view, &safe, formulation, &dom, 12);
        assert!(fixed_res.is_ok());
        let Ok((changes, scanned)) = fixed_res else {
            return;
        };
        assert!(scanned >= 2);
        assert_eq!(changes.len(), 1);
        let Some(change) = changes.first().copied() else {
            return;
        };
        assert_eq!(change.column(), lp_x0);
        assert_eq!(change.side(), bound::Side::Upper);
        assert_eq!(change.value(), 1);

        // Exhaustive check: every integer (v0, v1) in [0,3]^2 with v0 + v1 >= 1 and 10*v0 + v1 <= 12
        // satisfies v0 <= 1.
        for v0 in 0..=3_i64 {
            for v1 in 0..=3_i64 {
                if v0 + v1 >= 1 && 10 * v0 + v1 <= 12 {
                    assert!(v0 <= change.value());
                }
            }
        }
    }
}
