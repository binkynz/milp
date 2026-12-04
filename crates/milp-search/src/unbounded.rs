//! Exact integral recession-cone ray search certifying an unbounded objective level.
//!
//! # References
//!
//! - R. R. Meyer (1974). On the existence of optimal solutions to integer and mixed-integer programming problems. Mathematical Programming 7(1):223-235.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{hold, lazy};
use milp_simplex::{engine, row as engine_row, solve};

use crate::node::start;
use crate::tree::settings;

/// Searches for an exact verified integral recession-cone ray at a single objective level with
/// all earlier levels held equal to their optimal values.
#[derive(Clone, Copy, Debug)]
pub struct Unbounded<'a> {
    problem: &'a problem::MipProblem,
    settings: settings::Settings,
}

impl<'a> Unbounded<'a> {
    /// Creates an unbounded-ray finder over `problem` using the root pivot cap from `settings`.
    pub fn new(problem: &'a problem::MipProblem, settings: settings::Settings) -> Unbounded<'a> {
        Unbounded { problem, settings }
    }

    /// Searches for a verified improving integral ray at `level` given exact earlier-level values
    /// `held`, optional hold `lowering`, and active lazy `families`.
    pub fn run(
        &self,
        level: level::Id,
        held: &[value::Value],
        lowering: Option<&dyn hold::HoldLowering>,
        families: &[&dyn lazy::LazyFamily],
    ) -> Result<Outcome, Error> {
        let Some(listed) = self.problem.objectives().level(level) else {
            return Ok(Outcome::Open);
        };
        if self.problem.boxed() || held.len() != level.slot() {
            return Ok(Outcome::Open);
        }
        let Some((rows, effects)) = self.holds(held, lowering)? else {
            return Ok(Outcome::Open);
        };

        let twin;
        let solved = match rows.is_empty() {
            true => self.problem,
            false => {
                twin = self.twin(rows);
                &twin
            }
        };
        let (built, ids) = match solved.engine() {
            Ok(built) => built,
            Err(problem::Error::Unreachable) => return Ok(Outcome::Open),
            Err(_) => return Err(Error::Engine),
        };
        let objective = ids.objective(listed.objective()).ok_or(Error::Engine)?;
        let mut engine =
            engine::Engine::new(Arc::new(built), engine::settings::Settings::default());
        engine.activate(objective).map_err(|_| Error::Engine)?;
        let size = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);
        let pivots = self.settings.cap(start::Start::Root {
            size: size(solved.columns().len()).saturating_add(size(solved.rows().len())),
        });

        let solved = engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: pivots.into(),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .map_err(|_| Error::Solve)?;
        let milp_simplex::outcome::Outcome::Optimal(view) = solved else {
            return Ok(Outcome::Open);
        };

        let columns: BTreeMap<milp_simplex::column::Id, column::Id> = self
            .problem
            .columns()
            .iter()
            .filter_map(|(id, _)| Some((ids.column(id)?, id)))
            .collect();
        for (candidate, _) in view.ray_candidates() {
            let Some(edge) = view.ray(candidate) else {
                continue;
            };
            let Some(mut entries) = edge
                .entries()
                .iter()
                .map(|(id, entry)| Some((*columns.get(id)?, *entry)))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            entries.sort_by_key(|&(id, _)| id);
            let found = proof::Ray::new(entries);
            if found.check(self.problem, level, &effects, families).is_ok() {
                return Ok(Outcome::Ray(found));
            }
        }
        Ok(Outcome::Open)
    }

    // Each earlier level's equation at its value less its offset (scaling fractional values by
    // their denominator when exact `i64` scaling fits), and its hold's effect where the caller has
    // a lowering; none where exact scaling overflows or passes a row's side.
    fn holds(
        &self,
        held: &[value::Value],
        lowering: Option<&dyn hold::HoldLowering>,
    ) -> Result<Option<(Vec<row::Row>, Vec<hold::Effect>)>, Error> {
        let mut rows = Vec::with_capacity(held.len());
        let mut effects = Vec::new();
        for ((id, listed), value) in self.problem.objectives().levels().zip(held) {
            let Some(objective) = self.problem.objectives().objective(listed.objective()) else {
                return Ok(None);
            };
            let denom = value.denominator();
            let (terms, side) = if denom == 1 {
                let Some(side) = value
                    .numerator()
                    .checked_sub(listed.offset())
                    .and_then(|side| i64::try_from(side).ok())
                else {
                    return Ok(None);
                };
                (objective.terms().to_vec(), side)
            } else {
                let Some(scaled_terms) = objective
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| {
                        let prod = i128::from(coeff).checked_mul(denom)?;
                        Some((col, i64::try_from(prod).ok()?))
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                let Some(side) = listed
                    .offset()
                    .checked_mul(denom)
                    .and_then(|off| value.numerator().checked_sub(off))
                    .and_then(|side| i64::try_from(side).ok())
                else {
                    return Ok(None);
                };
                (scaled_terms, side)
            };
            rows.push(row::Row::new(
                terms,
                engine_row::Range::Equal(side),
                row::Origin::Level(id),
            ));
            if let Some(lowering) = lowering {
                effects.push(lowering.hold(id, value.ceil())?);
            }
        }

        Ok(Some((rows, effects)))
    }

    // The problem with the rows added after its own.
    fn twin(&self, added: Vec<row::Row>) -> problem::MipProblem {
        let rows = self
            .problem
            .rows()
            .iter()
            .map(|(_, row)| row.clone())
            .chain(added)
            .collect();

        problem::MipProblem::new(
            self.problem.columns().clone(),
            row::Rows::new(rows),
            self.problem.indicators().clone(),
            self.problem.objectives().clone(),
            self.problem.tie().clone(),
            self.problem.priorities().clone(),
            self.problem.annotations().clone(),
        )
    }
}

/// Result of searching for an exact improving integral recession-cone ray.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Verified improving integral ray accepted by [`proof::Ray::check`].
    Ray(proof::Ray),
    /// No verified ray was found (level may be bounded or cap reached).
    Open,
}

/// Error returned while constructing or solving the recession-cone LP.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The LP engine rejected the problem or objective setup.
    #[error("the engine refused the problem")]
    Engine,
    /// The LP solve returned an internal failure.
    #[error("the engine's solve failed")]
    Solve,
    /// Internal invariant error while lowering held levels.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

#[cfg(test)]
mod tests {
    use milp_core::certificate::proof;
    use milp_core::control::work;
    use milp_core::model::{builder, column, level, problem, row, value};
    use milp_core::space::{lazy, point};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::tree::settings;
    use crate::unbounded;

    // x ≥ 0 integer with its upper side free, y ∈ [0, 5] integer, z free on both sides and
    // continuous; x − 2y ≥ −4 and z − x = 0; one level per objective over (x, y, z), in order.
    fn problem(levels: &[[i64; 3]]) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let x = built
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let y = built
            .column(
                engine_column::Bounds::new(0, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let z = built
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        for (slot, (terms, range)) in [
            (vec![(x, 1), (y, -2)], engine_row::Range::AtLeast(-4)),
            (vec![(z, 1), (x, -1)], engine_row::Range::Equal(0)),
        ]
        .into_iter()
        .enumerate()
        {
            built
                .row(
                    terms,
                    range,
                    row::Origin::Model(row::Tag::new(u32::try_from(slot).unwrap())),
                )
                .unwrap();
        }
        for (at, costs) in levels.iter().enumerate() {
            let terms = [x, y, z]
                .into_iter()
                .zip(costs.iter().copied())
                .filter(|&(_, cost)| cost != 0)
                .collect();
            let objective = built.objective(terms).unwrap();
            let position = match at + 1 == levels.len() {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    position,
                ))
                .unwrap();
        }
        built.build()
    }

    fn run(
        problem: &problem::MipProblem,
        level: u32,
        held: &[i128],
        families: &[&dyn lazy::LazyFamily],
    ) -> unbounded::Outcome {
        let held: Vec<value::Value> = held
            .iter()
            .map(|&value| value::Value::from(value))
            .collect();

        unbounded::Unbounded::new(problem, settings::Settings::default())
            .run(level::Id::new(level), &held, None, families)
            .unwrap()
    }

    fn found(entries: &[(u32, i128)]) -> unbounded::Outcome {
        unbounded::Outcome::Ray(proof::Ray::new(
            entries
                .iter()
                .map(|&(slot, entry)| (column::Id::new(slot), entry))
                .collect(),
        ))
    }

    // min −z: z follows x up without end.
    #[test]
    fn a_level_with_no_bound_gives_its_ray() {
        assert_eq!(
            run(&problem(&[[0, 0, -1]]), 0, &[], &[]),
            found(&[(0, 1), (2, 1)])
        );
    }

    // min y, then min −x: the first level is bounded at 0, and the second, with y held there, has
    // the ray. The second level asked without the first's value is left open.
    #[test]
    fn a_bounded_level_has_no_ray_and_the_unbounded_one_after_it_does() {
        let problem = problem(&[[0, 1, 0], [-1, 0, 0]]);

        assert_eq!(run(&problem, 0, &[], &[]), unbounded::Outcome::Open);
        assert_eq!(run(&problem, 1, &[0], &[]), found(&[(0, 1), (2, 1)]));
        assert_eq!(run(&problem, 1, &[], &[]), unbounded::Outcome::Open);
    }

    // min x: every side x moves toward bounds the level, and a problem with no free side is never
    // solved for a ray.
    #[test]
    fn a_bounded_level_or_a_boxed_problem_gives_no_ray() {
        assert_eq!(
            run(&problem(&[[1, 0, 0]]), 0, &[], &[]),
            unbounded::Outcome::Open
        );

        let mut built = builder::Builder::new();
        let x = built
            .column(
                engine_column::Bounds::new(0, 9).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let objective = built.objective(vec![(x, -1)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        assert_eq!(run(&built.build(), 0, &[], &[]), unbounded::Outcome::Open);
    }

    // A family over x that locks it upward, as one whose rows a rising x could break.
    struct Locking {
        support: [column::Id; 1],
    }

    impl lazy::LazyFamily for Locking {
        fn id(&self) -> lazy::Id {
            lazy::Id::new(0)
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(&self, _: &point::Point, _: &mut work::Meter) -> lazy::Verdict {
            lazy::Verdict::Holds
        }

        fn complete(&self, point: &point::Point, _: &mut work::Meter) -> Option<point::Point> {
            Some(point.clone())
        }

        fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

        fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
            Some(lazy::Locks::new(0, 1))
        }
    }

    // The same ray through a lazy family's support, which the family locks upward, is refused, and
    // no other edge stands in for it.
    #[test]
    fn a_ray_through_a_lazy_support_is_refused() {
        assert_eq!(
            run(
                &problem(&[[0, 0, -1]]),
                0,
                &[],
                &[&Locking {
                    support: [column::Id::new(0)]
                }]
            ),
            unbounded::Outcome::Open
        );
    }
}
