//! Opaque, simplex-free tableau, LP relaxation iterate, and bound-authority read views for
//! [`node::NodeLp`].

use std::collections::BTreeMap;

use milp_core::model::{column as model_col, row as model_row};
use milp_core::{domain, invariant as core_invariant, row_origin};
use milp_simplex::model::{column as simplex_column, row as simplex_row};
use milp_simplex::solve::{solution as simplex_solution, tableau as simplex_tableau};

use crate::node::{cuts, manage};
use crate::{basis, node};

/// Whether a bound side on [`node::NodeLp`] rests on an exact domain bound or an internal
/// steering stand-in placed on an unbounded model side.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideAuthority {
    /// Exact bound derived from the model or a trailed fixing/tightening.
    Exact,
    /// Steering stand-in for an unbounded (`Side::Free`) model side; never valid in cut proofs.
    Steering,
}

/// Active interval bounds paired with [`SideAuthority`] for lower and upper endpoints.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundSides {
    /// Active integer box `[lower, upper]` on the node LP trail.
    pub bounds: domain::Bounds,
    /// Authority of the lower endpoint.
    pub lower: SideAuthority,
    /// Authority of the upper endpoint.
    pub upper: SideAuthority,
}

impl BoundSides {
    /// Constructs [`BoundSides`] from `bounds`, `lower`, and `upper` authorities.
    #[must_use]
    pub const fn new(bounds: domain::Bounds, lower: SideAuthority, upper: SideAuthority) -> Self {
        Self {
            bounds,
            lower,
            upper,
        }
    }

    /// Returns the lower endpoint if it has [`SideAuthority::Exact`].
    #[must_use]
    pub const fn exact_lower(self) -> Option<i64> {
        match self.lower {
            SideAuthority::Exact => Some(self.bounds.lower()),
            SideAuthority::Steering => None,
        }
    }

    /// Returns the upper endpoint if it has [`SideAuthority::Exact`].
    #[must_use]
    pub const fn exact_upper(self) -> Option<i64> {
        match self.upper {
            SideAuthority::Exact => Some(self.bounds.upper()),
            SideAuthority::Steering => None,
        }
    }

    /// Returns `true` iff both lower and upper sides have [`SideAuthority::Exact`].
    #[must_use]
    pub const fn is_fully_exact(self) -> bool {
        matches!(
            (self.lower, self.upper),
            (SideAuthority::Exact, SideAuthority::Exact)
        )
    }
}

/// Identifies the basic variable occupying one position in a [`NodeTableau`] header.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableauBasic {
    /// Structural problem column is basic at this position.
    Column(model_col::Id),
    /// Logical (slack/surplus) variable of a problem or cut row is basic at this position.
    Row(cuts::NodeRowOrigin),
}

/// One row entry in a [`NodeTableau`] basis header.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableauHeaderEntry {
    /// Zero-based basis position index.
    pub position: u32,
    /// Basic structural column or row logical occupying this position.
    pub basic: TableauBasic,
    /// Dual steepest-edge weight at this position when available (steering only).
    pub edge_weight: Option<f64>,
}

impl TableauHeaderEntry {
    /// Creates a [`TableauHeaderEntry`].
    #[must_use]
    pub const fn new(position: u32, basic: TableauBasic, edge_weight: Option<f64>) -> Self {
        Self {
            position,
            basic,
            edge_weight,
        }
    }
}

/// Read-only floating-point view of [`node::NodeLp`]'s most recent optimal or budget-stopped
/// relaxation iterate.
///
/// All numeric values are for steering only; exact bounds and cut derivations come from exact
/// problem/trail arithmetic.
pub struct NodeIterate<'e> {
    iterate: simplex_solution::Iterate<'e>,
    ids: &'e manage::EngineIds,
    cuts: &'e cuts::CutTable,
}

impl<'e> NodeIterate<'e> {
    pub(crate) fn new(
        iterate: simplex_solution::Iterate<'e>,
        ids: &'e manage::EngineIds,
        cuts: &'e cuts::CutTable,
    ) -> Self {
        Self { iterate, ids, cuts }
    }

    /// Returns the floating-point primal value of `col` in model units (steering only).
    #[must_use]
    pub fn col_value(&self, col: model_col::Id) -> Option<f64> {
        let eng_col = self.ids.column(col)?;

        self.iterate.value(eng_col)
    }

    /// Returns all structural column primal values in canonical problem column order.
    #[must_use]
    pub fn col_values(&self) -> Vec<f64> {
        self.ids
            .columns()
            .iter()
            .map(|&eng_col| self.iterate.value(eng_col).unwrap_or(0.0))
            .collect()
    }

    /// Returns the basis [`basis::VarBasisStatus`] of structural `col`, if mapped.
    #[must_use]
    pub fn col_status(&self, col: model_col::Id) -> Option<basis::VarBasisStatus> {
        let eng_col = self.ids.column(col)?;

        self.iterate
            .status(eng_col)
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the basis [`basis::VarBasisStatus`] of problem `row`'s logical variable.
    #[must_use]
    pub fn row_status(&self, row: model_row::Id) -> Option<basis::VarBasisStatus> {
        let eng_row = self.ids.row(row)?;

        self.iterate
            .row_status(eng_row)
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the basis [`basis::VarBasisStatus`] of appended cut `row_ref`'s logical variable.
    #[must_use]
    pub fn cut_status(&self, row_ref: row_origin::RowRef) -> Option<basis::VarBasisStatus> {
        let rec = self.cuts.get(row_ref)?;
        if rec.activity == cuts::CutActivity::Deactivated {
            return None;
        }

        self.iterate
            .row_status(rec.engine_row.simplex_id())
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the floating-point activity `a^T x` of problem `row` (steering only).
    #[must_use]
    pub fn row_activity(&self, row: model_row::Id) -> Option<f64> {
        let eng_row = self.ids.row(row)?;

        self.iterate.activity(eng_row)
    }

    /// Returns the floating-point activity `a^T x` of appended cut `row_ref` (steering only).
    #[must_use]
    pub fn cut_activity(&self, row_ref: row_origin::RowRef) -> Option<f64> {
        let rec = self.cuts.get(row_ref)?;
        if rec.activity == cuts::CutActivity::Deactivated {
            return None;
        }

        self.iterate.activity(rec.engine_row.simplex_id())
    }
}

/// Read-only view of [`node::NodeLp`]'s optimal simplex basis and `B^{-1}` tableau rows,
/// translated into canonical problem and cut-reference identifiers.
pub struct NodeTableau<'e> {
    tableau: simplex_tableau::Tableau<'e>,
    positions: Vec<simplex_tableau::Position<'e>>,
    basics: Vec<TableauBasic>,
    weights: Vec<Option<f64>>,
    ids: &'e manage::EngineIds,
    cuts: &'e cuts::CutTable,
    engine_to_problem_col: &'e BTreeMap<simplex_column::Id, model_col::Id>,
    engine_to_problem_row: &'e BTreeMap<simplex_row::Id, model_row::Id>,
}

impl<'e> NodeTableau<'e> {
    pub(crate) fn new(
        tableau: simplex_tableau::Tableau<'e>,
        model: &'e manage::NodeModel,
        cuts: &'e cuts::CutTable,
    ) -> Self {
        let ids = &model.ids;
        let engine_to_problem_col = &model.engine_to_problem_col;
        let engine_to_problem_row = &model.engine_to_problem_row;
        let raw_header = tableau.header();
        let mut positions = Vec::with_capacity(raw_header.len());
        let mut basics = Vec::with_capacity(raw_header.len());
        let mut weights = Vec::with_capacity(raw_header.len());
        for (pos, raw_basic) in raw_header {
            let weight = tableau.edge_weight(&pos);
            let mapped = match raw_basic {
                simplex_tableau::Basic::Column(eng_col) => {
                    match engine_to_problem_col.get(&eng_col) {
                        Some(&col) => TableauBasic::Column(col),
                        None => TableauBasic::Row(cuts::NodeRowOrigin::Unmapped),
                    }
                }
                simplex_tableau::Basic::Logical(eng_row) => {
                    TableauBasic::Row(map_row_origin(cuts, engine_to_problem_row, eng_row))
                }
            };
            positions.push(pos);
            basics.push(mapped);
            weights.push(weight);
        }

        Self {
            tableau,
            positions,
            basics,
            weights,
            ids,
            cuts,
            engine_to_problem_col,
            engine_to_problem_row,
        }
    }

    /// Returns the basis header entries in basis-position order.
    #[must_use]
    pub fn header(&self) -> Vec<TableauHeaderEntry> {
        self.positions
            .iter()
            .zip(self.basics.iter().zip(self.weights.iter()))
            .map(|(pos, (&basic, &edge_weight))| {
                TableauHeaderEntry::new(pos.get(), basic, edge_weight)
            })
            .collect()
    }

    /// Writes row `position` of `B^{-1}` in model units into `out` (zeros omitted).
    pub fn inverse_row(
        &mut self,
        position: u32,
        out: &mut Vec<(cuts::NodeRowOrigin, f64)>,
    ) -> Result<(), node::NodeError> {
        out.clear();
        let slot = usize::try_from(position).map_err(|_| node::NodeError::UnknownTarget)?;
        let pos = self
            .positions
            .get(slot)
            .ok_or(node::NodeError::UnknownTarget)?;
        let mut raw = Vec::new();
        self.tableau.inverse_row(pos, &mut raw).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::tableau::inverse_row"))
        })?;
        out.reserve(raw.len());
        for (eng_row, value) in raw {
            let origin = map_row_origin(self.cuts, self.engine_to_problem_row, eng_row);
            out.push((origin, value));
        }

        Ok(())
    }

    /// Writes row `position` of `B^{-1} A` over nonbasic structural columns into `out` (zeros omitted).
    pub fn priced_row(
        &mut self,
        position: u32,
        out: &mut Vec<(model_col::Id, f64)>,
    ) -> Result<(), node::NodeError> {
        out.clear();
        let slot = usize::try_from(position).map_err(|_| node::NodeError::UnknownTarget)?;
        let pos = self
            .positions
            .get(slot)
            .ok_or(node::NodeError::UnknownTarget)?;
        let mut raw = Vec::new();
        self.tableau.priced_row(pos, &mut raw).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::tableau::priced_row"))
        })?;
        out.reserve(raw.len());
        for (eng_col, value) in raw {
            if let Some(&col) = self.engine_to_problem_col.get(&eng_col) {
                out.push((col, value));
            }
        }

        Ok(())
    }

    /// Returns the basis [`basis::VarBasisStatus`] of structural `col`, if mapped.
    #[must_use]
    pub fn col_status(&self, col: model_col::Id) -> Option<basis::VarBasisStatus> {
        let eng_col = self.ids.column(col)?;

        self.tableau
            .status(eng_col)
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the basis [`basis::VarBasisStatus`] of problem `row`'s logical variable.
    #[must_use]
    pub fn row_status(&self, row: model_row::Id) -> Option<basis::VarBasisStatus> {
        let eng_row = self.ids.row(row)?;

        self.tableau
            .row_status(eng_row)
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the basis [`basis::VarBasisStatus`] of appended cut `row_ref`'s logical variable.
    #[must_use]
    pub fn cut_status(&self, row_ref: row_origin::RowRef) -> Option<basis::VarBasisStatus> {
        let rec = self.cuts.get(row_ref)?;
        if rec.activity == cuts::CutActivity::Deactivated {
            return None;
        }

        self.tableau
            .row_status(rec.engine_row.simplex_id())
            .map(basis::VarBasisStatus::from_simplex)
    }

    /// Returns the floating-point dual multiplier of problem `row` in model units (steering only).
    #[must_use]
    pub fn row_dual(&self, row: model_row::Id) -> Option<f64> {
        let eng_row = self.ids.row(row)?;

        self.tableau.dual(eng_row)
    }

    /// Returns the floating-point dual multiplier of appended cut `row_ref` (steering only).
    #[must_use]
    pub fn cut_dual(&self, row_ref: row_origin::RowRef) -> Option<f64> {
        let rec = self.cuts.get(row_ref)?;
        if rec.activity == cuts::CutActivity::Deactivated {
            return None;
        }

        self.tableau.dual(rec.engine_row.simplex_id())
    }

    /// Returns the floating-point reduced cost of structural `col` in model units (steering only).
    #[must_use]
    pub fn reduced_cost(&self, col: model_col::Id) -> Option<f64> {
        let eng_col = self.ids.column(col)?;

        self.tableau.reduced_cost(eng_col)
    }
}

pub(crate) fn map_row_origin(
    cuts: &cuts::CutTable,
    engine_to_problem_row: &BTreeMap<simplex_row::Id, model_row::Id>,
    eng_row: simplex_row::Id,
) -> cuts::NodeRowOrigin {
    if let Some(&prob_id) = engine_to_problem_row.get(&eng_row) {
        return cuts::NodeRowOrigin::Problem(prob_id);
    }
    if let Some(rec) = cuts.by_engine_id(eng_row) {
        return cuts::NodeRowOrigin::Cut(rec.row_ref);
    }

    cuts::NodeRowOrigin::Unmapped
}
