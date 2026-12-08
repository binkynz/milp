//! Compacted engine result returned by [`crate::engine::Engine::rebuild`].
//!
//! Rebuild an engine on its kept rows and carry the basis over, with its pricing weights if asked, taking one basic out by partial pivoting for each dropped row whose logical is nonbasic, because the kept basis is then square and nonsingular and only the rows of the inverse that those columns touch change; with every row kept under Keep, carry the whole iterate and dual unchanged.

use std::sync::Arc;

use crate::dual::{
    pricing_weight as weight, {inverse, workspace},
};
use crate::engine::{self, basis};
use crate::index::Key as _;
use crate::model::row;
use crate::state::partition;
use crate::{counter, slot};

/// Result of [`engine::Engine::rebuild`], bundling the compacted engine, old-to-new row
/// [`row::Renumbering`], and how the basis was initialized ([`Start`]).
///
/// The rebuilt engine has a fresh identity and an empty trail. Unless [`Rebuilt::start`] is
/// [`Start::Whole`], the rebuilt engine begins at the model's built boxes and first
/// objective, so callers re-install any active node bounds and objective.
#[must_use]
#[derive(Debug)]
pub struct Rebuilt {
    engine: engine::Engine,
    renumbering: row::Renumbering,
    start: Start,
}

impl Rebuilt {
    /// Reports how the rebuilt engine's starting basis was obtained.
    pub fn start(&self) -> Start {
        self.start
    }

    /// Borrows the rebuilt [`engine::Engine`] mutably.
    pub fn engine(&mut self) -> &mut engine::Engine {
        &mut self.engine
    }

    /// Borrows the [`row::Renumbering`] mapping source row ids to rebuilt row ids.
    pub fn renumbering(&self) -> &row::Renumbering {
        &self.renumbering
    }

    /// Consumes `self` and returns `(engine, renumbering)`.
    pub fn into_parts(self) -> (engine::Engine, row::Renumbering) {
        (self.engine, self.renumbering)
    }

    // The basis carries over when every dropped row's logical is basic: the rest of the basis
    // is then square on the kept rows and stays nonsingular, since a dropped logical's column is
    // the unit column of its own row. For each dropped row whose logical is nonbasic one basic
    // leaves, picked so that the rest stays nonsingular; where none can be picked the new engine
    // starts from the slack basis. An inconsistent old engine is an error, never a slack start.
    pub(super) fn of(
        old: &engine::Engine,
        drop: &[row::Id],
        weights: basis::Weights,
    ) -> Result<Rebuilt, engine::RebuildError> {
        let model = old.spec.problem.model();
        let (structurals, rows) = (model.columns(), model.rows());
        let state = old.state();
        let mut kept: Vec<bool> = (0..rows)
            .map(|row| !state.rows().deactivated(slot::Row::from_slot(row)))
            .collect();
        for &row in drop {
            *kept
                .get_mut(row.get() as usize)
                .ok_or(engine::RebuildError::UnknownRow(row))? = false;
        }
        let dropped = |var: slot::Var| {
            u32::try_from(var.slot())
                .ok()
                .and_then(|slot| slot.checked_sub(structurals))
                .is_some_and(|row| !kept.get(row as usize).copied().unwrap_or(true))
        };
        let all_kept = kept.iter().all(|&kept| kept);
        let problem = if all_kept {
            engine::Problem::with_scaling(
                Arc::new(model.compacted(&kept)),
                old.spec.problem.scaling().clone(),
                old.spec.settings.dual.scaling,
            )
        } else {
            engine::Problem::new(
                Arc::new(model.compacted(&kept)),
                old.spec.settings.dual.scaling,
                old.spec.settings.tolerances.equilibration,
            )
        };
        let renumbering = row::Renumbering::new(&kept);
        // Nothing to drop: the compacted model has the old rows in their order, and so the old
        // scaling, which the comparison makes sure of. The iterate, the factor with its updates,
        // its schedule and densities, the weights, the trust, the recorded moves, the last
        // solve's ending and a budget stop's continuation all fit it as they are, so the next
        // solve takes the pivots the old engine's would, a continued one included.
        if weights == basis::Weights::Keep
            && all_kept
            && problem.scaling() == old.spec.problem.scaling()
        {
            let mut engine = engine::Engine::assembled(
                problem,
                old.state.clone(),
                old.dual.clone(),
                old.spec.settings,
            );
            engine.history.continuation = old.history.continuation;
            return Ok(Rebuilt {
                engine,
                renumbering,
                start: Start::Whole,
            });
        }
        let mut fresh = engine::Engine::from_slack(problem, old.spec.settings);

        let carries = state
            .partition()
            .statuses()
            .all(|(var, status)| matches!(status, partition::Status::Basic(_)) || !dropped(var));
        let repair = if carries {
            Some(Repair::none())
        } else {
            Repair::of(old, &dropped, &mut fresh.stats.counters)?
        };
        let start = match &repair {
            None => Start::Slack,
            Some(_) if carries => Start::Carried,
            Some(repair) => Start::Repaired {
                removed: u32::try_from(repair.count()).unwrap_or(u32::MAX),
            },
        };
        if let Some(repair) = repair {
            let statuses = state
                .partition()
                .statuses()
                .filter(|&(var, _)| !dropped(var))
                .map(|(var, status)| repair.removed(var).unwrap_or(status));
            let packed = basis::Packed::new(statuses.map(basis::Status::from));
            let model = fresh.spec.problem.model();
            let partition = partition::Partition::restored(
                &packed,
                model.columns().saturating_add(model.rows()),
                model.rows(),
            )?;
            let carried = match weights {
                basis::Weights::Keep => {
                    if fresh
                        .spec
                        .problem
                        .scaling()
                        .same_for_kept(old.spec.problem.scaling(), &kept)
                    {
                        Rebuilt::carried(old, &dropped, &repair)
                    } else {
                        None
                    }
                }
                basis::Weights::Drop => None,
            };
            debug_assert!(
                carried
                    .as_ref()
                    .is_none_or(|carried| carried.weights().len() == model.rows() as usize)
            );
            // The factor's schedule and densities and what the old engine owed go on; the factor
            // itself is new, since it cannot drop rows.
            if weights == basis::Weights::Keep {
                fresh.dual.carry(&old.dual);
            }
            fresh.state.placement().restore(partition)?;
            fresh.dual.load(
                &mut fresh.state,
                fresh.spec.problem.scaling(),
                &mut fresh.stats.counters,
                carried.as_ref(),
            )?;
            fresh.tally();
        }

        Ok(Rebuilt {
            engine: fresh,
            renumbering,
            start,
        })
    }

    // The kept basics' weights in variable order, the order the restored partition places them
    // in, since renumbering keeps the variables' order. With the dropped logicals last and their
    // rows last, B is [[B', 0], [C, D]] with D diagonal, so each kept row of B⁻¹ is that of B'⁻¹
    // padded with zeros, and the scaling of the kept rows is unchanged: an exact weight stays
    // exactly what it was. Where basics were taken out, B' is that of the basis with the
    // dropped nonbasic logicals brought in for them, so the same holds for every row the repair
    // leaves unchanged, and the rows it changes are listed for the load to weigh afresh.
    // Reference weights, and weights waiting to be weighed afresh, still steer but are no norms,
    // so they carry as unweighed ones when the old factor's nonzeros exceed the initial reweigh
    // work budget; within budget none carry, and the load weighs every position exactly.
    fn carried(
        old: &engine::Engine,
        dropped: &impl Fn(slot::Var) -> bool,
        repair: &Repair,
    ) -> Option<basis::Carried> {
        let weights = old.dual.pricing().weights();
        let mut kept: Vec<(slot::Var, f64, bool)> = old
            .state()
            .partition()
            .positions()
            .zip(weights.values().iter().copied())
            .filter(|&((_, var), _)| !dropped(var) && repair.removed(var).is_none())
            .map(|((position, var), weight)| (var, weight, repair.changed(position)))
            .collect();
        kept.sort_by_key(|&(var, _, _)| var);
        let provenance = match (weights.provenance(), weights.pending()) {
            (weight::Provenance::Exact, weight::Pending::Nothing) => weight::Provenance::Exact,
            _ if old.dual.inverse().factor_nonzeros()
                <= crate::engine::tolerance::REWEIGH_FACTOR_NNZ_BUDGET =>
            {
                return None;
            }
            _ => weight::Provenance::Unweighed,
        };
        let stale = match provenance {
            weight::Provenance::Exact => kept
                .iter()
                .enumerate()
                .filter(|&(_, &(_, _, changed))| changed)
                .filter_map(|(slot, _)| u32::try_from(slot).ok())
                .map(slot::Position::from_slot)
                .collect(),
            _ => Box::default(),
        };

        Some(basis::Carried::listed(
            kept.into_iter().map(|(_, weight, _)| weight).collect(),
            provenance,
            stale,
        ))
    }
}

/// Describes how [`crate::engine::Engine::rebuild`] initialized the new engine's basis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// No rows were dropped under [`crate::engine::basis::Weights::Keep`]; the entire iterate,
    /// factorization, active boxes, objective, and continuation were carried over unchanged.
    Whole,
    /// Every dropped row had a basic logical; the remaining basis carried directly.
    Carried,
    /// Some dropped rows had nonbasic logicals; `removed` basic variables were pivoted out to
    /// preserve a non-singular carried basis.
    Repaired {
        /// Number of basic variables removed during basis repair.
        removed: u32,
    },
    /// A dropped row had a nonbasic logical and no numerically valid repair was found; the
    /// rebuilt engine started from the slack basis.
    Slack,
}

// The basics a rebuild takes out of the basis, in variable order, each with the bound it rests
// at from then on, and the old positions whose rows of B⁻¹ the rebuild changes.
#[derive(Debug, Default)]
struct Repair {
    removed: Vec<(slot::Var, partition::Status)>,
    changed: Vec<bool>,
}

impl Repair {
    // Every dropped logical basic: nothing leaves and no kept row of B⁻¹ changes.
    fn none() -> Repair {
        Repair::default()
    }

    // Let R′ be the kept rows, Q the positions of the dropped logicals that are basic, D the
    // dropped rows and P the basics taken out here. The kept basis B[R′, S \ (P ∪ Q)] is
    // nonsingular exactly when B⁻¹[P ∪ Q, D] is, by the complementary minors of B and B⁻¹. A
    // basic logical's row has e_q for its column of B⁻¹, q the logical's position, so that holds
    // exactly when B⁻¹[P, D_n] is nonsingular, D_n the dropped rows whose logicals are nonbasic.
    // Each such column of B⁻¹ is one FTRAN of the row's logical column, and partial pivoting
    // over them, each reduced by the pivots before it, picks P outside Q: the largest reduced
    // entry, ties to the basic nearer a bound and then the smaller position, and that basic
    // rests at its nearer bound. A row of B⁻¹ changes only where these columns have an entry:
    // exchanging the basics of P for the logicals of D_n changes a row of B⁻¹ by multiples of
    // the column of each logical brought in. The solves run on a copy of the old engine's factor
    // in a workspace of their own, so the old engine stays as it was, and their work is charged
    // to `counters`. None when the old basis is not factored or a column has no entry above the
    // factor's pivot tolerance: the rebuild then starts from the slack basis. A position without
    // a basic, a variable outside the domain or a failed solve on the factored copy is an
    // inconsistent engine, and its error passes on.
    fn of(
        old: &engine::Engine,
        dropped: &impl Fn(slot::Var) -> bool,
        counters: &mut counter::Counters,
    ) -> Result<Option<Repair>, engine::InvariantError> {
        let source = old.dual.inverse();
        if source.status() != inverse::Status::Factored {
            return Ok(None);
        }
        let mut inverse = source.clone();
        let _ = inverse.take_touched();

        let repair = Repair::chosen(old, dropped, &mut inverse);
        counters.touched.absorb(inverse.take_touched());
        repair
    }

    fn chosen(
        old: &engine::Engine,
        dropped: &impl Fn(slot::Var) -> bool,
        inverse: &mut inverse::Inverse,
    ) -> Result<Option<Repair>, engine::InvariantError> {
        let missing = engine::InvariantError {
            at: "repair: a position outside the basis",
        };
        let (scaling, state) = (old.scaling(), old.state());
        let partition = state.partition();
        let rows = partition.rows() as usize;
        let mut blocked = vec![false; rows];
        let mut logicals = Vec::new();
        for (var, status) in partition.statuses() {
            if !dropped(var) {
                continue;
            }
            match status {
                partition::Status::Basic(position) => {
                    *blocked.get_mut(position.slot()).ok_or(missing)? = true;
                }
                partition::Status::Lower | partition::Status::Upper => logicals.push(var),
            }
        }

        let basic_at = |row: usize| {
            u32::try_from(row)
                .map_err(|_| missing)
                .and_then(|slot| partition.basic_at(slot::Position::from_slot(slot)))
        };
        let distance = |row: usize| -> Result<Option<f64>, engine::InvariantError> {
            if blocked.get(row).copied().unwrap_or(true) {
                return Ok(None);
            }
            let var = basic_at(row)?;
            let (lower, upper) = state.domain().get(var)?;
            let value = state.primal().value(var)?;
            Ok(Some((value - lower).abs().min((upper - value).abs())))
        };
        let tolerance = inverse.pivot_tolerance();
        let mut workspace = workspace::Workspace::new(scaling);
        let mut elimination = Elimination::new(rows);
        let mut changed = vec![false; rows];
        let mut removed = Vec::with_capacity(logicals.len());
        for logical in logicals {
            workspace.ftran_entering(inverse, scaling, logical)?;
            let column = workspace.column();
            for position in column.keys() {
                *changed.get_mut(position.slot()).ok_or(missing)? = true;
            }
            let entries = column
                .entries()
                .map(|(position, value)| (position.slot(), value));
            let Some(row) = elimination.pivot(entries, tolerance, distance)? else {
                return Ok(None);
            };
            let var = basic_at(row)?;
            let rest = state.domain().nearer(var, state.primal().value(var)?)?;
            removed.push((var, rest));
        }
        removed.sort_by_key(|&(var, _)| var);

        Ok(Some(Repair { removed, changed }))
    }

    // The bound a basic taken out rests at; None for every other variable.
    fn removed(&self, var: slot::Var) -> Option<partition::Status> {
        self.removed
            .binary_search_by_key(&var, |&(removed, _)| removed)
            .ok()
            .and_then(|at| self.removed.get(at))
            .map(|&(_, status)| status)
    }

    fn count(&self) -> usize {
        self.removed.len()
    }

    // Whether the old position's row of B⁻¹ changes once the basics are taken out.
    fn changed(&self, position: slot::Position) -> bool {
        self.changed.get(position.slot()).copied().unwrap_or(false)
    }
}

// A pivot chosen: its row, its entry, and its column as reduced when it was chosen, without the
// pivot's own entry.
type Pivot = (usize, f64, Vec<(usize, f64)>);

// The column being reduced, dense over the rows with its nonzeros listed, and the pivots chosen so
// far, in order.
#[derive(Debug)]
struct Elimination {
    dense: Vec<f64>,
    marked: Vec<bool>,
    listed: Vec<usize>,
    chosen: Vec<bool>,
    pivots: Vec<Pivot>,
}

impl Elimination {
    const MISSING: engine::InvariantError = engine::InvariantError {
        at: "elimination: a row outside the basis",
    };

    fn new(rows: usize) -> Elimination {
        Elimination {
            dense: vec![0.0; rows],
            marked: vec![false; rows],
            listed: Vec::new(),
            chosen: vec![false; rows],
            pivots: Vec::new(),
        }
    }

    // Reduces `column` by every pivot chosen before it, in order, and picks its pivot among the
    // rows `distance` admits and no pivot took: the largest entry in magnitude, ties to the
    // smaller distance and then the smaller row. None when that entry is not above `tolerance`.
    fn pivot(
        &mut self,
        column: impl Iterator<Item = (usize, f64)>,
        tolerance: f64,
        distance: impl Fn(usize) -> Result<Option<f64>, engine::InvariantError>,
    ) -> Result<Option<usize>, engine::InvariantError> {
        for (row, value) in column {
            self.add(row, value)?;
        }
        let pivots = std::mem::take(&mut self.pivots);
        for (row, pivot, reduced) in &pivots {
            let entry = self.entry(*row)?;
            if entry == 0.0 {
                continue;
            }
            let factor = entry / pivot;
            for &(other, value) in reduced {
                self.add(other, -factor * value)?;
            }
            *self.dense.get_mut(*row).ok_or(Elimination::MISSING)? = 0.0;
        }
        self.pivots = pivots;

        let mut best: Option<(usize, f64, f64)> = None;
        for &row in &self.listed {
            if self.chosen.get(row).copied().unwrap_or(true) {
                continue;
            }
            let Some(distance) = distance(row)? else {
                continue;
            };
            let magnitude = self.entry(row)?.abs();
            let better = best.is_none_or(|(at, largest, nearest)| {
                magnitude
                    .total_cmp(&largest)
                    .then(nearest.total_cmp(&distance))
                    .then(at.cmp(&row))
                    .is_gt()
            });
            if better {
                best = Some((row, magnitude, distance));
            }
        }
        let best = best
            .filter(|&(_, magnitude, _)| magnitude > tolerance)
            .map(|(row, _, _)| row);

        if let Some(row) = best {
            let pivot = self.entry(row)?;
            let mut reduced = Vec::new();
            for &other in &self.listed {
                let value = self.entry(other)?;
                if other != row && value != 0.0 {
                    reduced.push((other, value));
                }
            }
            *self.chosen.get_mut(row).ok_or(Elimination::MISSING)? = true;
            self.pivots.push((row, pivot, reduced));
        }
        self.clear()?;
        Ok(best)
    }

    fn entry(&self, row: usize) -> Result<f64, engine::InvariantError> {
        self.dense.get(row).copied().ok_or(Elimination::MISSING)
    }

    fn add(&mut self, row: usize, value: f64) -> Result<(), engine::InvariantError> {
        let marked = self.marked.get_mut(row).ok_or(Elimination::MISSING)?;
        if !*marked {
            *marked = true;
            self.listed.push(row);
        }
        *self.dense.get_mut(row).ok_or(Elimination::MISSING)? += value;
        Ok(())
    }

    fn clear(&mut self) -> Result<(), engine::InvariantError> {
        for row in self.listed.drain(..) {
            *self.dense.get_mut(row).ok_or(Elimination::MISSING)? = 0.0;
            *self.marked.get_mut(row).ok_or(Elimination::MISSING)? = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::engine;

    fn everywhere(_: usize) -> Result<Option<f64>, engine::InvariantError> {
        Ok(Some(0.0))
    }

    // The second column is the first plus a multiple of e_2: once reduced it has only row 2 left, so
    // that row is picked though row 0 holds the larger entry before the reduction.
    #[test]
    fn a_column_is_reduced_by_the_pivots_before_it() {
        let mut elimination = super::Elimination::new(4);
        let first = elimination
            .pivot([(0, 4.0), (1, 1.0)].into_iter(), 1e-9, everywhere)
            .unwrap();
        assert_eq!(first, Some(0));
        let second = elimination
            .pivot([(0, 8.0), (1, 2.0), (2, 0.5)].into_iter(), 1e-9, everywhere)
            .unwrap();
        assert_eq!(second, Some(2));
    }

    // A column that the pivots before it reduce to nothing has no pivot, and neither has one whose
    // entries are all at most the tolerance or on rows not admitted.
    #[test]
    fn a_dependent_or_tiny_column_has_no_pivot() {
        let mut elimination = super::Elimination::new(3);
        assert_eq!(
            elimination
                .pivot([(1, 2.0)].into_iter(), 1e-9, everywhere)
                .unwrap(),
            Some(1)
        );
        assert_eq!(
            elimination
                .pivot([(1, -6.0)].into_iter(), 1e-9, everywhere)
                .unwrap(),
            None
        );
        assert_eq!(
            elimination
                .pivot([(0, 1e-12), (2, -1e-12)].into_iter(), 1e-9, everywhere)
                .unwrap(),
            None
        );
        let only_two = |row: usize| Ok((row == 2).then_some(0.0));
        assert_eq!(
            elimination
                .pivot([(0, 5.0)].into_iter(), 1e-9, only_two)
                .unwrap(),
            None
        );
    }

    // The largest entry in magnitude is picked, however far its row is from a bound; between equal
    // entries the nearer row, and between equal distances the smaller row.
    #[test]
    fn the_largest_entry_is_picked_ties_to_the_nearest_row() {
        let distances = [3.0, 1.0, 1.0, 0.0];
        let distance = |row: usize| Ok(distances.get(row).copied());
        let pick = |column: [(usize, f64); 4]| {
            super::Elimination::new(4)
                .pivot(column.into_iter(), 1e-9, distance)
                .unwrap()
        };
        assert_eq!(pick([(0, 10.0), (1, -2.0), (2, 1.5), (3, 9.5)]), Some(0));
        assert_eq!(pick([(0, 2.0), (1, -2.0), (2, 2.0), (3, 0.5)]), Some(1));
        assert_eq!(pick([(0, 2.0), (2, -2.0), (1, 2.0), (3, 2.0)]), Some(3));
    }
}
