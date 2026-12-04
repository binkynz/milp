//! Root-level and node-level column and row bound boxes.

use std::collections::BTreeMap;

use milp_simplex::{bound, column as engine_column, row as engine_row};

use crate::lp::{self, column, domain, map, row, trail};
use crate::model::column as core_column;
use crate::space::{node, validity};

/// Column and row bound boxes read once held level limits apply and before level- or
/// node-scoped narrowings are applied.
///
/// Tracks the node LP column map, column intervals, engine row intervals, problem row
/// intervals, joined [`validity::Validity`], and which sides only steer ([`Free`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boxes {
    map: map::Map,
    columns: Vec<domain::Interval>,
    rows: BTreeMap<engine_row::Id, domain::Interval>,
    problem: Vec<domain::Interval>,
    validity: validity::Validity,
    free: Free,
}

impl Boxes {
    /// Reads column and row boxes from `lp`, joining the problem's validity with `scoped`.
    ///
    /// Returns `None` if `scoped` cannot be joined with the problem's validity, any column or
    /// row bound is unavailable, or the problem row identifiers are not dense.
    pub fn read(lp: &lp::NodeLp, scoped: &[validity::Validity]) -> Option<Boxes> {
        debug_assert!(lp.consistent(), "the trail holds the engine's boxes");
        let formulation = lp.formulation();
        let engine = lp.engine();
        let validity =
            validity::Validity::joined(formulation.problem().validity(), scoped.iter().copied())?;
        let columns = Boxes::trailed(lp)?;
        let rows = formulation
            .rows()
            .iter()
            .map(|listed| {
                let bounds = engine.bounds(bound::Target::Row(listed.id()))?;

                Some((
                    listed.id(),
                    domain::Interval::new(bounds.lower(), bounds.upper()),
                ))
            })
            .collect::<Option<BTreeMap<_, _>>>()?;
        // A problem row held out of the engine keeps the range it had when it left, so the
        // problem's rows are read whole whichever are in the engine.
        let mut problem = formulation
            .rows()
            .iter()
            .filter_map(|listed| match listed.origin() {
                row::Origin::Problem(id) => Some((id, rows.get(&listed.id()).copied())),
                row::Origin::Cut => None,
            })
            .chain(
                formulation
                    .held()
                    .iter()
                    .map(|held| (held.row(), Some(held.interval()))),
            )
            .map(|(id, interval)| Some((id, interval?)))
            .collect::<Option<Vec<_>>>()?;
        problem.sort_by_key(|(id, _)| *id);
        let dense = (0_u32..)
            .zip(&problem)
            .all(|(slot, (id, _))| id.get() == slot);
        if !dense {
            return None;
        }
        let problem = problem.into_iter().map(|(_, interval)| interval).collect();

        Some(Boxes {
            map: formulation.map().clone(),
            columns,
            free: Free::read(lp, &rows),
            rows,
            problem,
            validity,
        })
    }

    /// Returns a copy of these boxes mapped across an engine row `renumbering`.
    pub fn renumbered(&self, renumbering: &engine_row::Renumbering) -> Boxes {
        Boxes {
            rows: self
                .rows
                .iter()
                .filter_map(|(id, interval)| Some((renumbering.get(*id)?, *interval)))
                .collect(),
            free: self.free.renumbered(renumbering),
            ..self.clone()
        }
    }

    /// Returns a copy of these boxes with engine rows `held` removed from the engine-row table.
    pub fn held(&self, held: &[engine_row::Id]) -> Boxes {
        let mut held = held.to_vec();
        held.sort();

        Boxes {
            rows: self
                .rows
                .iter()
                .filter(|(id, _)| held.binary_search(id).is_err())
                .map(|(id, interval)| (*id, *interval))
                .collect(),
            free: self.free.held(&held),
            ..self.clone()
        }
    }

    /// Returns a copy of these boxes with `loaded` problem rows inserted at their new engine ids.
    pub fn loaded(&self, loaded: &[(crate::model::row::Id, engine_row::Id)]) -> Boxes {
        Boxes {
            rows: self
                .rows
                .iter()
                .map(|(id, interval)| (*id, *interval))
                .chain(
                    loaded
                        .iter()
                        .filter_map(|(row, id)| Some((*id, self.problem_row(*row)?))),
                )
                .collect(),
            free: self.free.loaded(loaded),
            ..self.clone()
        }
    }

    /// Returns boxes with column bounds refreshed from `lp` at a tree node, joined with `scoped`,
    /// while keeping the row ranges from the start of the level.
    ///
    /// Returns `None` if `scoped` cannot be joined with `self.validity` or column bounds cannot
    /// be read.
    pub fn at(&self, lp: &lp::NodeLp, scoped: validity::Validity) -> Option<Boxes> {
        debug_assert!(lp.consistent(), "the trail holds the engine's boxes");

        Some(Boxes {
            columns: Boxes::trailed(lp)?,
            validity: self.validity.join(scoped)?,
            free: self.free.at(lp),
            ..self.clone()
        })
    }

    /// Returns these boxes with `validity` joined into their validity scope.
    ///
    /// Returns `None` if the two validities are incompatible.
    pub fn joined(&self, validity: validity::Validity) -> Option<Boxes> {
        Some(Boxes {
            validity: self.validity.join(validity)?,
            ..self.clone()
        })
    }

    /// Returns these boxes with `validity` joined along `lineage`.
    ///
    /// Returns `None` if the two validities are incompatible along `lineage`.
    pub fn joined_along(
        &self,
        validity: validity::Validity,
        lineage: &node::Lineage,
    ) -> Option<Boxes> {
        Some(Boxes {
            validity: self.validity.join_along(validity, lineage)?,
            ..self.clone()
        })
    }

    /// Returns the node LP column map.
    pub fn map(&self) -> &map::Map {
        &self.map
    }

    /// Returns the validity scope under which claims derived from these boxes hold.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Returns all column intervals in node LP column order.
    pub fn columns(&self) -> &[domain::Interval] {
        &self.columns
    }

    /// Returns the interval of node LP column `id`.
    pub fn column(&self, id: column::Id) -> Option<domain::Interval> {
        self.columns.get(id.slot()).copied()
    }

    /// Returns the interval of engine row `id`.
    pub fn row(&self, id: engine_row::Id) -> Option<domain::Interval> {
        self.rows.get(&id).copied()
    }

    /// Returns the interval of problem column `id`.
    pub fn problem_column(&self, id: crate::model::column::Id) -> Option<domain::Interval> {
        self.columns.get(id.slot()).copied()
    }

    /// Returns all problem row intervals in canonical problem row order.
    pub fn problem_rows(&self) -> &[domain::Interval] {
        &self.problem
    }

    /// Returns the interval of problem row `id`.
    pub fn problem_row(&self, id: crate::model::row::Id) -> Option<domain::Interval> {
        self.problem.get(id.slot()).copied()
    }

    /// Returns the proof-level `(lower, upper)` sides of node LP column `id`.
    pub fn column_sides(&self, id: column::Id) -> Option<(core_column::Side, core_column::Side)> {
        Some(self.column(id)?.sides(self.free.column(id.slot())))
    }

    /// Returns the proof-level `(lower, upper)` sides of problem column `id`.
    pub fn problem_column_sides(
        &self,
        id: crate::model::column::Id,
    ) -> Option<(core_column::Side, core_column::Side)> {
        Some(self.problem_column(id)?.sides(self.free.column(id.slot())))
    }

    /// Returns the interval of node LP column `id` if neither side is free.
    pub fn finite_column(&self, id: column::Id) -> Option<domain::Interval> {
        self.column(id)
            .filter(|_| !self.free.column(id.slot()).any())
    }

    /// Returns the interval of problem column `id` if neither side is free.
    pub fn finite_problem_column(&self, id: crate::model::column::Id) -> Option<domain::Interval> {
        self.problem_column(id)
            .filter(|_| !self.free.column(id.slot()).any())
    }

    /// Returns the proof-level `(lower, upper)` sides of engine row `id`.
    pub fn row_sides(&self, id: engine_row::Id) -> Option<(core_column::Side, core_column::Side)> {
        Some(self.row(id)?.sides(self.free.row(id)))
    }

    /// Returns the proof-level `(lower, upper)` sides of problem row `id`.
    pub fn problem_row_sides(
        &self,
        id: crate::model::row::Id,
    ) -> Option<(core_column::Side, core_column::Side)> {
        Some(self.problem_row(id)?.sides(self.free.problem_row(id)))
    }

    /// Returns which sides of node LP column `id` only steer rather than bound proofs.
    pub fn column_steering(&self, id: column::Id) -> engine_column::Steering {
        self.free.column(id.slot())
    }

    /// Returns which sides of engine row `id` only steer rather than bound proofs.
    pub fn row_steering(&self, id: engine_row::Id) -> engine_column::Steering {
        self.free.row(id)
    }

    /// Returns which sides of problem row `id` only steer rather than bound proofs.
    pub fn problem_row_steering(&self, id: crate::model::row::Id) -> engine_column::Steering {
        self.free.problem_row(id)
    }

    /// Returns whether any column or row side in these boxes is free (steering only).
    pub fn free(&self) -> bool {
        self.free.any()
    }

    // The column boxes the trail holds, which are the engine's, in the node LP's column order.
    fn trailed(lp: &lp::NodeLp) -> Option<Vec<domain::Interval>> {
        let trail = lp.trail();

        lp.formulation()
            .map()
            .columns()
            .map(|(id, _)| {
                let (lower, upper) = trail.current(id)?;

                Some(domain::Interval::new(lower, upper))
            })
            .collect()
    }
}

/// Steering-only (free) side flags for columns and clipped rows in [`Boxes`].
///
/// Empty throughout when every column side of the problem is finite.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Free {
    columns: Vec<engine_column::Steering>,
    rows: BTreeMap<engine_row::Id, engine_column::Steering>,
    problem: BTreeMap<crate::model::row::Id, engine_column::Steering>,
}

impl Free {
    /// Reads the free-side steering flags from `lp` for the given engine `rows` intervals.
    pub fn read(lp: &lp::NodeLp, rows: &BTreeMap<engine_row::Id, domain::Interval>) -> Free {
        let active_trail = lp.trail();
        if !active_trail.free() {
            return Free::default();
        }
        let formulation = lp.formulation();
        let open: Vec<(
            engine_row::Id,
            Option<crate::model::row::Id>,
            engine_column::Steering,
        )> = formulation
            .rows()
            .iter()
            .filter_map(|listed| {
                let open =
                    formulation.open(listed.terms(), listed.range(), *rows.get(&listed.id())?);
                let (problem, open) = match listed.origin() {
                    row::Origin::Problem(id) => (
                        Some(id),
                        engine_column::Steering {
                            upper: open.upper
                                && active_trail.source(id) == trail::RangeSource::Model,
                            ..open
                        },
                    ),
                    row::Origin::Cut => (None, open),
                };

                open.any().then_some((listed.id(), problem, open))
            })
            .collect();

        Free {
            columns: active_trail.steering(),
            rows: open.iter().map(|(id, _, open)| (*id, *open)).collect(),
            problem: open
                .iter()
                .filter_map(|(_, problem, open)| Some(((*problem)?, *open)))
                .collect(),
        }
    }

    /// Returns a copy with column steering refreshed from `lp`'s active trail.
    pub fn at(&self, lp: &lp::NodeLp) -> Free {
        Free {
            columns: lp.trail().steering(),
            ..self.clone()
        }
    }

    /// Returns a copy with engine row ids remapped through `renumbering`.
    pub fn renumbered(&self, renumbering: &engine_row::Renumbering) -> Free {
        Free {
            rows: self
                .rows
                .iter()
                .filter_map(|(id, open)| Some((renumbering.get(*id)?, *open)))
                .collect(),
            ..self.clone()
        }
    }

    /// Returns a copy with sorted engine row ids `held` removed.
    pub fn held(&self, held: &[engine_row::Id]) -> Free {
        Free {
            rows: self
                .rows
                .iter()
                .filter(|(id, _)| held.binary_search(id).is_err())
                .map(|(id, open)| (*id, *open))
                .collect(),
            ..self.clone()
        }
    }

    /// Returns a copy with `loaded` problem rows reinstated at their engine row ids.
    pub fn loaded(&self, loaded: &[(crate::model::row::Id, engine_row::Id)]) -> Free {
        Free {
            rows: self
                .rows
                .iter()
                .map(|(id, open)| (*id, *open))
                .chain(
                    loaded
                        .iter()
                        .filter_map(|(row, id)| Some((*id, *self.problem.get(row)?))),
                )
                .collect(),
            ..self.clone()
        }
    }

    /// Returns the steering flags for column `slot`.
    pub fn column(&self, slot: usize) -> engine_column::Steering {
        self.columns
            .get(slot)
            .copied()
            .unwrap_or(engine_column::Steering::NONE)
    }

    /// Returns the steering flags for engine row `id`.
    pub fn row(&self, id: engine_row::Id) -> engine_column::Steering {
        self.rows
            .get(&id)
            .copied()
            .unwrap_or(engine_column::Steering::NONE)
    }

    /// Returns the steering flags for problem row `id`.
    pub fn problem_row(&self, id: crate::model::row::Id) -> engine_column::Steering {
        self.problem
            .get(&id)
            .copied()
            .unwrap_or(engine_column::Steering::NONE)
    }

    /// Returns whether any column side in the problem is free.
    pub fn any(&self) -> bool {
        !self.columns.is_empty()
    }
}
