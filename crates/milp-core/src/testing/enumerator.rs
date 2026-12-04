//! Answer a mixed program by trying every integer assignment and asking the exact engine whether its continuous columns complete it, so a search's answer is checked without trusting any of the search's own pieces.

use std::sync::Arc;

use milp_simplex::engine::settings;
use milp_simplex::{bound, engine, outcome, solve};

use crate::model::level;
use crate::testing::mixed;

// The least value vector, level by level, over the integer assignments of a mixed program whose
// continuous columns the exact LP completes, each assignment fixed in the engine and undone. The
// levels cost the integer columns alone, so a completion's value is the assignment's.
#[derive(Clone, Copy, Debug)]
pub struct Enumerator<'a> {
    mixed: &'a mixed::Mixed,
}

impl<'a> Enumerator<'a> {
    const PIVOTS: u32 = 100_000;

    pub fn new(mixed: &'a mixed::Mixed) -> Enumerator<'a> {
        Enumerator { mixed }
    }

    // None when no assignment completes, or the engine fails on one.
    pub fn best(&self) -> Option<Vec<i128>> {
        Enumerator::least(self.mixed, &[])
    }

    // The same over the program without its records' rows, each record read as its rule in
    // their place: an assignment with a literal at one is dropped when the integer column it
    // forces is positive, and completed with the continuous column it forces held at zero.
    pub fn ruled(&self) -> Option<Vec<i128>> {
        Enumerator::least(&self.mixed.bare(), &self.mixed.indicators)
    }

    // Every integer assignment the exact LP completes, in lexicographic order, each with its
    // value at every level. The continuous columns' values are not given: what a row with a
    // continuous column takes over an assignment's completions is the caller's to work out.
    pub fn completing(&self) -> Option<Vec<(Vec<i64>, Vec<i128>)>> {
        Enumerator::walk(self.mixed, &[])
    }

    fn least(mixed: &mixed::Mixed, rules: &[(usize, usize, usize)]) -> Option<Vec<i128>> {
        Enumerator::walk(mixed, rules)?
            .into_iter()
            .map(|(_, values)| values)
            .min()
    }

    fn walk(
        mixed: &mixed::Mixed,
        rules: &[(usize, usize, usize)],
    ) -> Option<Vec<(Vec<i64>, Vec<i128>)>> {
        let problem = mixed.problem()?;
        let (model, ids) = problem.engine().ok()?;
        let mut engine = engine::Engine::new(Arc::new(model), settings::Settings::default());
        let first = problem.objectives().level(level::Id::new(0))?;
        engine.activate(ids.objective(first.objective())?).ok()?;
        let columns = ids.columns().to_vec();
        let mut completing = Vec::new();

        for assignment in mixed.assignments() {
            let forced: Vec<usize> = rules
                .iter()
                .filter(|(literal, _, _)| assignment.get(*literal).is_some_and(|value| *value >= 1))
                .map(|(_, forced, _)| *forced)
                .collect();
            if forced
                .iter()
                .any(|slot| assignment.get(*slot).is_some_and(|value| *value > 0))
            {
                continue;
            }
            let mark = engine.mark();
            let fixed = assignment.iter().zip(&columns).all(|(value, column)| {
                engine.tighten(*column, bound::Side::Lower, *value).is_ok()
                    && engine.tighten(*column, bound::Side::Upper, *value).is_ok()
            });
            let held = forced
                .iter()
                .filter(|slot| **slot >= assignment.len())
                .all(|slot| {
                    columns.get(*slot).is_some_and(|column| {
                        engine.tighten(*column, bound::Side::Upper, 0).is_ok()
                    })
                });
            let completes = fixed
                && held
                && matches!(
                    engine.solve(solve::Request {
                        budget: solve::Budget {
                            pivots: solve::Pivots::new(Enumerator::PIVOTS),
                        },
                        cutoff: None,
                        bound: solve::Bound::Asked,
                    }),
                    Ok(outcome::Outcome::Optimal(_))
                );
            engine.undo(mark).ok()?;
            if completes {
                let values = mixed.values(&assignment);
                completing.push((assignment, values));
            }
        }

        Some(completing)
    }
}
