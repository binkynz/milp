//! Read-only node LP row and trail view for proof and conflict analysis.

use milp_simplex::{
    bound, certificate, column as engine_column, objective as engine_objective, row as engine_row,
};

use crate::lp::{self, column, domain, hold, map, propagation, row, trail};
use crate::model::column as core_column;
use crate::model::row as model_row;
use crate::space::{node, validity};

/// Read-only view of the node LP's rows, ranges, validities, objectives, and active trail.
///
/// Allows conflict and proof analyzers to inspect active and held rows without mutating the
/// engine.
#[derive(Clone, Copy)]
pub struct Analysis<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Analysis<'a> {
    /// Returns whether a proof tagged with `binding` matches the engine's current state.
    pub fn confirms(&self, binding: certificate::Binding) -> bool {
        self.lp.engine.confirm(binding).is_ok()
    }

    /// Returns the active engine row `id` with its current engine range, steering flags,
    /// validity, and range source.
    pub fn line(&self, id: engine_row::Id) -> Option<Line<'a>> {
        let listed = self.lp.row_of(id)?;
        let range = self.lp.engine.bounds(bound::Target::Row(id))?;
        let (validity, source) = match listed.origin() {
            row::Origin::Problem(problem) => (
                Some(self.lp.formulation.problem().validity()),
                self.lp.trail.source(problem),
            ),
            row::Origin::Cut => {
                let validity = self.lp.rows.of(id).map(|(record, validity)| {
                    match self.lp.rows.is_deactivated(record) {
                        true => validity.unscoped(),
                        false => validity,
                    }
                });
                (validity, trail::RangeSource::Model)
            }
        };

        let held = domain::Interval::new(range.lower(), range.upper());
        let open = self
            .lp
            .formulation
            .open(listed.terms(), listed.range(), held);
        // A side a held limit or the cap set is mip's own value, whatever was clipped before.
        let open = engine_column::Steering {
            upper: open.upper && source == trail::RangeSource::Model,
            ..open
        };

        Some(Line::new(
            listed.terms(),
            (range.lower(), range.upper()),
            open,
            validity,
            source,
        ))
    }

    /// Returns a problem row whether currently loaded in the engine or held out of it.
    pub fn problem_line(&self, id: model_row::Id) -> Option<Line<'a>> {
        if let Some(engine_id) = self.lp.formulation.ids().row(id) {
            return self.line(engine_id);
        }
        let held_rows = self.lp.formulation.held();
        let place = held_rows.binary_search_by_key(&id, hold::Held::row).ok()?;
        let held = held_rows.get(place)?;
        let interval = held.interval();
        let source = self.lp.trail.source(id);
        let open = self
            .lp
            .formulation
            .open(held.terms(), held.range(), interval);
        let open = engine_column::Steering {
            upper: open.upper && source == trail::RangeSource::Model,
            ..open
        };

        Some(Line::new(
            held.terms(),
            (interval.lower(), interval.upper()),
            open,
            Some(self.lp.formulation.problem().validity()),
            source,
        ))
    }

    /// Returns a propagation line, dispatching between loaded engine rows and held problem rows.
    pub fn line_of(&self, line: propagation::Line) -> Option<Line<'a>> {
        match line {
            propagation::Line::Row(id) => self.line(id),
            propagation::Line::Held(row) => self.problem_line(row),
        }
    }

    /// Returns the validity of the underlying problem's own rows and column boxes.
    pub fn problem(&self) -> validity::Validity {
        self.lp.formulation.problem().validity()
    }

    /// Returns the node LP column map.
    pub fn map(&self) -> &'a map::Map {
        self.lp.formulation.map()
    }

    /// Returns the number of columns in the node LP.
    pub fn columns(&self) -> usize {
        self.lp.formulation.map().count()
    }

    /// Returns the integrality requirement of `column`.
    pub fn integrality(&self, column: column::Id) -> Option<core_column::Integrality> {
        self.lp.formulation.map().integrality(column)
    }

    /// Returns the nonzero `(column, cost)` terms of engine `objective`.
    pub fn costs(&self, objective: engine_objective::Id) -> Option<Vec<(column::Id, i64)>> {
        Some(
            self.lp
                .engine
                .model()
                .costs(objective)?
                .map(|(column, cost)| (column::Id::new(column), cost))
                .collect(),
        )
    }

    /// Returns the active bound trail.
    pub fn trail(&self) -> &'a trail::Trail {
        &self.lp.trail
    }

    /// Returns the current search node lineage.
    pub fn lineage(&self) -> &'a node::Lineage {
        self.lp.formulation.lineage()
    }

    pub(crate) fn new(lp: &'a lp::NodeLp) -> Analysis<'a> {
        Analysis { lp }
    }
}

/// One active or held row as read by proof and conflict analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line<'a> {
    terms: &'a [(column::Id, i64)],
    range: (i64, i64),
    steering: engine_column::Steering,
    validity: Option<validity::Validity>,
    source: trail::RangeSource,
}

impl<'a> Line<'a> {
    /// Returns the row's exact `(column, coefficient)` terms.
    pub fn terms(&self) -> &'a [(column::Id, i64)] {
        self.terms
    }

    /// Returns the row's active lower bound.
    pub fn lower(&self) -> i64 {
        self.range.0
    }

    /// Returns the row's active upper bound.
    pub fn upper(&self) -> i64 {
        self.range.1
    }

    /// Returns which row sides are steering-only and must not be used in proofs.
    pub fn steering(&self) -> engine_column::Steering {
        self.steering
    }

    /// Returns the validity scope of the row, or `None` for an unrecorded cut row.
    pub fn validity(&self) -> Option<validity::Validity> {
        self.validity
    }

    /// Returns the origin of the row's active upper range.
    pub fn source(&self) -> trail::RangeSource {
        self.source
    }

    pub(crate) fn new(
        terms: &'a [(column::Id, i64)],
        range: (i64, i64),
        steering: engine_column::Steering,
        validity: Option<validity::Validity>,
        source: trail::RangeSource,
    ) -> Line<'a> {
        Line {
            terms,
            range,
            steering,
            validity,
            source,
        }
    }
}
