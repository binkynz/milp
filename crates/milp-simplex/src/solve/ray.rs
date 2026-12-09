//! Exact integral edge directions out of an optimal basis.
//!
//! An unbounded edge read exactly from the basis the engine stands at, because over steering boxes the engine always ends at a vertex and the edge out of it along a ray candidate is the direction that candidate names.

use milp_exact::{integer, wide};

use crate::bound::{effort, kernel};
use crate::engine::{self, basis};
use crate::index::Key as _;
use crate::model::{column, row};
use crate::slot;

/// An exact integral direction over structural columns in model units, reduced to lowest terms.
///
/// Returned by [`crate::solve::solution::View::ray`] for a nonbasic column leaving its side: every
/// row whose logical is nonbasic keeps its activity constant along this direction, every other
/// nonbasic structural column stays fixed, and the basic structural columns move according to
/// the basis equations.
///
/// Construction does not certify that the direction is an unbounded ray of the caller's
/// problem; callers verify feasibility and objective improvement against their own rows and
/// bounds.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(column::Id, i128)>,
}

impl Ray {
    pub(crate) fn new(entries: Vec<(column::Id, i128)>) -> Ray {
        Ray { entries }
    }

    /// Returns the non-zero `(column, value)` entries in ascending [`column::Id`] order.
    pub fn entries(&self) -> &[(column::Id, i128)] {
        &self.entries
    }

    // The edge out of the basis along `column`, nonbasic at a side, away from that side: down
    // from its lower side, up from its upper one. None where it is basic, the system is past the
    // exact kernel's size or 384 bits, or an entry leaves i128. It pivots and counts nothing.
    pub(crate) fn edge(engine: &engine::Engine, column: column::Id) -> Option<Ray> {
        let partition = engine.state().partition();
        let entering = slot::Var::from(column);
        let step = outward_step(basis::Status::from(partition.status(entering).ok()?))?;

        Ray::edge_along(
            engine,
            EdgeSource::Column {
                var: entering,
                id: column.get(),
                step,
            },
        )
    }

    // The edge out of the basis along a row's nonbasic logical away from its active side.
    pub(crate) fn row_edge(engine: &engine::Engine, row: row::Id) -> Option<Ray> {
        let model = engine.model();
        if row.get() >= model.rows() {
            return None;
        }
        let partition = engine.state().partition();
        let row_slot = slot::Row::from(row);
        let logical = engine.scaling().logical_of(row_slot)?;
        let step = outward_step(basis::Status::from(partition.status(logical).ok()?))?;

        Ray::edge_along(
            engine,
            EdgeSource::Row {
                slot: row.get(),
                step,
            },
        )
    }

    fn edge_along(engine: &engine::Engine, source: EdgeSource) -> Option<Ray> {
        let model = engine.model();
        let partition = engine.state().partition();

        // The unknowns: each basic structural, by its slot among them.
        let mut unknown_of = vec![None; usize::try_from(model.columns()).ok()?];
        let mut basic = Vec::new();
        for slot in 0..model.columns() {
            if partition.is_basic(slot::Var::from_slot(slot)).ok()? {
                *unknown_of.get_mut(usize::try_from(slot).ok()?)? =
                    Some(u32::try_from(basic.len()).ok()?);
                basic.push(slot);
            }
        }

        // One equation per row whose logical stays at its side: Σ a_ij d_j = rhs_i over the
        // basic structurals j.
        let mut equations = Vec::new();
        for row in 0..model.rows() {
            let logical = engine.scaling().logical_of(slot::Row::from_slot(row))?;
            if partition.is_basic(logical).ok()? {
                continue;
            }
            let mut terms = Vec::new();
            let mut moved = 0_i64;
            for (var, value) in model.by_row().line(row)? {
                if let EdgeSource::Column { var: entering, .. } = source
                    && var == entering
                {
                    moved = value;
                } else if let Some(Some(unknown)) = unknown_of.get(var.slot()) {
                    terms.push((*unknown, value));
                }
            }
            let rhs_i128 = match source {
                EdgeSource::Column { step, .. } => -i128::from(moved) * i128::from(step),
                EdgeSource::Row { slot, step } => {
                    if row == slot {
                        i128::from(step)
                    } else {
                        0
                    }
                }
            };
            let rhs = wide::Wide::from_i128(rhs_i128);
            equations.push((terms, integer::Fraction::integer(rhs)));
        }
        if equations.len() != basic.len() {
            return None;
        }

        // A view's reading, which counts nothing, as its comment says.
        let mut allowance = kernel::LARGEST;
        let solved = kernel::solve(
            &equations,
            u32::try_from(basic.len()).ok()?,
            (&mut allowance, &mut effort::Effort::default()),
        )?;
        let mut values: Vec<(u32, integer::Fraction<wide::Wide>)> = basic
            .into_iter()
            .zip(solved)
            .filter(|(_, value)| !value.is_zero())
            .collect();
        if let EdgeSource::Column { id, step, .. } = source {
            values.push((
                id,
                integer::Fraction::integer(wide::Wide::from_i128(i128::from(step))),
            ));
        }

        Ray::integral(values)
    }

    // The values over their least common denominator, divided by the numerators' gcd.
    fn integral(mut values: Vec<(u32, integer::Fraction<wide::Wide>)>) -> Option<Ray> {
        values.sort_by_key(|&(slot, _)| slot);
        let mut common = wide::Wide::ONE;
        for (_, value) in &values {
            let shared = common.gcd(value.denominator())?;
            common =
                common.checked_mul(integer::Division::exact(&value.denominator(), &shared)?)?;
        }
        let scaled = values
            .iter()
            .map(|(slot, value)| {
                let factor = integer::Division::exact(&common, &value.denominator())?;
                Some((*slot, value.numerator().checked_mul(factor)?))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut divisor = wide::Wide::ZERO;
        for (_, value) in &scaled {
            divisor = divisor.gcd(*value)?;
        }
        if divisor == wide::Wide::ZERO {
            return None;
        }

        scaled
            .into_iter()
            .map(|(slot, value)| {
                let entry = integer::Division::exact(&value, &divisor)?.to_i128()?;
                Some((column::Id::new(slot), entry))
            })
            .collect::<Option<Vec<_>>>()
            .map(Ray::new)
    }
}

#[derive(Clone, Copy)]
enum EdgeSource {
    Column { var: slot::Var, id: u32, step: i64 },
    Row { slot: u32, step: i64 },
}

fn outward_step(status: basis::Status) -> Option<i64> {
    match status {
        basis::Status::Lower => Some(-1),
        basis::Status::Upper => Some(1),
        basis::Status::Basic => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::engine::{self, settings};
    use crate::model::{builder, column, fixture, row};
    use crate::solve;

    #[test]
    fn row_ray_extracts_exact_unbounded_direction_from_steered_row_logical() {
        // Maximize x (minimize -x) subject to x >= 1, with upper steering stand-in x <= 100.
        // Under Crash::Triangular, x enters the basis leaving the row logical nonbasic at its
        // steered upper bound; View::row_ray_candidates + View::row_ray yield the unbounded ray +x.
        let mut build = builder::Builder::new();
        let x = build
            .steered(
                fixture::bounds(0, 100),
                column::Steering {
                    lower: column::SideRole::Owned,
                    upper: column::SideRole::Steering,
                },
            )
            .unwrap();
        build
            .row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x, -1)])).unwrap();
        let model = Arc::new(build.build());

        let mut solver = engine::Engine::new(
            model,
            settings::Settings {
                dual: settings::DualRules {
                    crash: settings::Crash::Triangular,
                    ..settings::DualRules::default()
                },
                ..settings::Settings::default()
            },
        );
        let outcome = solver
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap();
        let solve::Outcome::Optimal(view) = outcome else {
            panic!("expected Optimal under steering bounds, got {outcome:?}");
        };
        let candidates: Vec<_> = view.row_ray_candidates().collect();
        assert_eq!(candidates.len(), 1);
        let (row_id, _) = *candidates.first().unwrap();
        let ray = view.row_ray(row_id).expect("exact row ray expected");
        assert_eq!(ray.entries(), &[(x, 1)]);
    }
}
