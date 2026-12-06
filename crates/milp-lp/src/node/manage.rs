//! Construction, cut management, holdouts, and basis/crossover state for [`node::NodeLp`].

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::model::{column as model_col, level as model_level, problem, row as model_row};
use milp_core::space::{node as space_node, validity};
use milp_core::{domain, invariant as core_invariant, row_origin};
use milp_simplex::{
    bound as simplex_bound, column as simplex_column, cut as simplex_cut, engine as simplex_engine,
    row as simplex_row, term as simplex_term,
};

use crate::node::{cuts, solve};
use crate::{basis, node, solver};

impl node::NodeLp {
    /// Constructs a [`node::NodeLp`] over `problem` with all problem rows active.
    pub fn new(
        problem: Arc<problem::MipProblem>,
        options: solver::LpOptions,
    ) -> Result<Self, node::NodeError> {
        Self::with_holdouts(problem, &[], options)
    }

    /// Constructs a [`node::NodeLp`] holding problem rows `holdouts` out of the initial simplex
    /// model.
    pub fn with_holdouts(
        problem: Arc<problem::MipProblem>,
        holdouts: &[model_row::Id],
        options: solver::LpOptions,
    ) -> Result<Self, node::NodeError> {
        let (built, engine_ids) =
            problem
                .engine_without(holdouts)
                .map_err(|err| node::NodeError::Lowering {
                    reason: match err {
                        problem::Error::Unreachable => "unreachable finite row",
                        _ => "engine rejected lowered problem",
                    },
                })?;
        let num_rows = usize::try_from(built.rows()).unwrap_or(usize::MAX);
        let settings = solve::build_node_settings(options, num_rows);
        let engine = simplex_engine::Engine::new(Arc::new(built), settings);

        let mut engine_to_problem_col = BTreeMap::new();
        let mut built_col_bounds = Vec::with_capacity(problem.columns().len());
        for (id, _) in problem.columns().iter() {
            if let Some(eng_col) = engine_ids.column(id) {
                engine_to_problem_col.insert(eng_col, id);
                let bounds = engine
                    .bounds(simplex_bound::Target::Column(eng_col))
                    .unwrap_or(simplex_column::Bounds::ZERO);
                built_col_bounds.push(bounds);
            }
        }

        let mut engine_to_problem_row = BTreeMap::new();
        let mut built_row_bounds = BTreeMap::new();
        for (id, _) in problem.rows().iter() {
            if let Some(eng_row) = engine_ids.row(id) {
                engine_to_problem_row.insert(eng_row, id);
                if let Some(bounds) = engine.bounds(simplex_bound::Target::Row(eng_row)) {
                    built_row_bounds.insert(eng_row, bounds);
                }
            }
        }

        let mut vub_holds = cuts::VubHoldTable::new();
        for &row_id in holdouts {
            if let Some(row) = problem.rows().get(row_id) {
                let (lo, hi) = row.bounds();
                let clamped_lo = lo
                    .unwrap_or(-domain::BOUND_LIMIT)
                    .clamp(-domain::BOUND_LIMIT, domain::BOUND_LIMIT);
                let clamped_hi = hi
                    .unwrap_or(domain::BOUND_LIMIT)
                    .clamp(clamped_lo, domain::BOUND_LIMIT);
                if let Ok(interval) = domain::Bounds::new(clamped_lo, clamped_hi) {
                    vub_holds.insert_held_row(cuts::HeldProblemRow {
                        row: row_id,
                        interval,
                        place: cuts::HoldPlace::Absent,
                    });
                }
            }
        }

        Ok(Self {
            problem,
            ids: engine_ids,
            engine,
            loaded_basis: None,
            cuts: cuts::CutTable::default(),
            vub_holds,
            lineage: space_node::Lineage::default(),
            engine_to_problem_col,
            engine_to_problem_row,
            built_col_bounds,
            built_row_bounds,
            pivots_offset: 0,
        })
    }

    /// Appends a cutting plane `sum(terms) <= upper` keyed by `row_ref` with `validity`.
    pub fn append_cut(
        &mut self,
        terms: &[(model_col::Id, i64)],
        upper: i64,
        validity: validity::Validity,
        row_ref: row_origin::RowRef,
    ) -> Result<node::CutAppended, node::NodeError> {
        if self.cuts.contains(row_ref) {
            return Err(node::NodeError::DuplicateCut(row_ref));
        }
        let pairs = terms
            .iter()
            .map(|&(col, coeff)| Some((self.ids.column(col)?, coeff)))
            .collect::<Option<Vec<_>>>()
            .ok_or(node::NodeError::UnknownTarget)?;
        let simplex_terms = simplex_term::Terms::from_values(pairs).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::cut"))
        })?;

        match self
            .engine
            .append_row(simplex_terms, simplex_row::Range::AtMost(upper))
        {
            Ok(id) => {
                let stored_terms: Arc<[(model_col::Id, i64)]> = Arc::from(terms);
                let engine_row = self.cuts.insert(row_ref, id, stored_terms, upper, validity);
                self.loaded_basis = None;
                Ok(node::CutAppended::Applied(engine_row))
            }
            Err(simplex_cut::Error::Invariant(_)) => Err(node::NodeError::Invariant(
                core_invariant::Error::new(&"milp_lp::node::append_cut"),
            )),
            Err(_) => Ok(node::CutAppended::Refused),
        }
    }

    /// Deactivates appended cuts `refs` in place without rebuilding the engine.
    pub fn deactivate_cuts(&mut self, refs: &[row_origin::RowRef]) -> Result<(), node::NodeError> {
        let mut ids = Vec::with_capacity(refs.len());
        for &r in refs {
            let rec = self.cuts.get(r).ok_or(node::NodeError::UnknownCut(r))?;
            if !rec.deactivated {
                ids.push(rec.engine_row.simplex_id());
            }
        }
        if ids.is_empty() {
            return Ok(());
        }
        let _ = self.engine.deactivate(&ids).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::deactivate"))
        })?;
        for &r in refs {
            self.cuts.set_deactivated(r, true);
        }
        self.loaded_basis = None;

        Ok(())
    }

    /// Deactivates appended cuts `refs` in the engine and forgets their [`row_origin::RowRef`]
    /// keys so subsequent node-local pools never collide on reused IDs.
    pub fn forget_deactivated_cuts(
        &mut self,
        refs: &[row_origin::RowRef],
    ) -> Result<(), node::NodeError> {
        let existing: Vec<row_origin::RowRef> = refs
            .iter()
            .copied()
            .filter(|&r| self.cuts.get(r).is_some())
            .collect();
        if existing.is_empty() {
            return Ok(());
        }
        self.deactivate_cuts(&existing)?;
        for r in existing {
            self.cuts.remove(r);
        }

        Ok(())
    }

    /// Reactivates previously deactivated cuts `refs` in place.
    pub fn reactivate_cuts(&mut self, refs: &[row_origin::RowRef]) -> Result<(), node::NodeError> {
        let mut ids = Vec::with_capacity(refs.len());
        for &r in refs {
            let rec = self.cuts.get(r).ok_or(node::NodeError::UnknownCut(r))?;
            if rec.deactivated {
                ids.push(rec.engine_row.simplex_id());
            }
        }
        if ids.is_empty() {
            return Ok(());
        }
        let _ = self.engine.reactivate(&ids).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::reactivate"))
        })?;
        for &r in refs {
            self.cuts.set_deactivated(r, false);
        }
        self.loaded_basis = None;

        Ok(())
    }

    /// Updates the stored validity scope of appended cut `row_ref`.
    pub fn rescope_cut(&mut self, row_ref: row_origin::RowRef, validity: validity::Validity) {
        self.cuts.rescope(row_ref, validity);
    }

    /// Returns the number of active cuts in scope at `level` and the current lineage.
    #[must_use]
    pub fn active_cuts(&self, level: model_level::Id) -> usize {
        self.cuts.active_in_scope(level, Some(&self.lineage))
    }

    /// Deactivates problem rows `rows` in place and records them in the value-typed holdout table.
    pub fn hold_rows_in_place(&mut self, rows: &[model_row::Id]) -> Result<usize, node::NodeError> {
        let mut to_deactivate = Vec::new();
        let mut records = Vec::new();
        for &row_id in rows {
            if self.vub_holds.held_row(row_id).is_some() {
                continue;
            }
            let Some(eng_row) = self.ids.row(row_id) else {
                continue;
            };
            let Some(bounds) = self.engine.bounds(simplex_bound::Target::Row(eng_row)) else {
                continue;
            };
            const { assert!(domain::BOUND_LIMIT == simplex_column::Bounds::LIMIT) };
            let interval = domain::Bounds::new(bounds.lower(), bounds.upper()).map_err(|_| {
                node::NodeError::Invariant(core_invariant::Error::new(
                    &"milp_lp::node::hold_bounds",
                ))
            })?;
            to_deactivate.push(eng_row);
            records.push(cuts::HeldProblemRow {
                row: row_id,
                interval,
                place: cuts::HoldPlace::Deactivated,
            });
        }
        if to_deactivate.is_empty() {
            return Ok(0);
        }
        if self.engine.deactivate(&to_deactivate).is_err() {
            return Ok(0);
        }
        let count = records.len();
        for rec in records {
            self.vub_holds.insert_held_row(rec);
        }
        self.loaded_basis = None;

        Ok(count)
    }

    /// Reactivates previously in-place-held problem rows `rows`.
    pub fn reload_held_rows(&mut self, rows: &[model_row::Id]) -> Result<usize, node::NodeError> {
        let mut to_reactivate = Vec::new();
        let mut reloaded = Vec::new();
        for &row_id in rows {
            if let Some(rec) = self.vub_holds.held_row(row_id)
                && rec.place == cuts::HoldPlace::Deactivated
                && let Some(eng_row) = self.ids.row(row_id)
            {
                to_reactivate.push(eng_row);
                reloaded.push(row_id);
            }
        }
        if to_reactivate.is_empty() {
            return Ok(0);
        }
        let _ = self.engine.reactivate(&to_reactivate).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::reload_held"))
        })?;
        for row_id in &reloaded {
            self.vub_holds.remove_held_row(*row_id);
        }
        self.loaded_basis = None;

        Ok(reloaded.len())
    }

    /// Captures an opaque [`basis::BasisSnapshot`] and caches it as the loaded basis.
    #[must_use]
    pub fn save_basis(&mut self, retention: basis::WeightRetention) -> basis::BasisSnapshot {
        let snap = basis::BasisSnapshot::from_simplex(self.engine.basis(retention.to_simplex()));
        self.loaded_basis = Some(snap.clone());

        snap
    }

    /// Loads `snapshot` unless the exact same `Arc` snapshot is already active in this node LP.
    pub fn load_basis(&mut self, snapshot: &basis::BasisSnapshot) -> Result<(), node::NodeError> {
        if self
            .loaded_basis
            .as_ref()
            .is_some_and(|cur| cur.ptr_eq(snapshot))
        {
            return Ok(());
        }
        self.engine
            .load(snapshot.as_simplex())
            .map_err(basis::BasisError::from_simplex)?;
        self.loaded_basis = Some(snapshot.clone());

        Ok(())
    }

    /// Clears the cached loaded-basis pointer so the next [`node::NodeLp::load_basis`] reloads.
    pub fn forget_loaded_basis(&mut self) {
        self.loaded_basis = None;
    }

    /// Queries the stored [`basis::VarBasisStatus`] of structural `col` inside `snapshot`.
    #[must_use]
    pub fn basis_col_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        col: model_col::Id,
    ) -> Option<basis::VarBasisStatus> {
        let eng_col = self.ids.column(col)?;

        snapshot.col_status(eng_col)
    }

    /// Queries the stored [`basis::VarBasisStatus`] of problem `row` inside `snapshot`.
    #[must_use]
    pub fn basis_row_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        row: model_row::Id,
    ) -> Option<basis::VarBasisStatus> {
        let eng_row = self.ids.row(row)?;

        snapshot.row_status(eng_row)
    }

    /// Captures an opaque [`basis::CrossoverSnapshot`] of adaptive simplex selectors.
    #[must_use]
    pub fn crossover_snapshot(&self) -> basis::CrossoverSnapshot {
        basis::CrossoverSnapshot::from_simplex(self.engine.crossover_snapshot())
    }

    /// Restores adaptive simplex selectors from `snapshot`.
    pub fn restore_crossover(&mut self, snapshot: &basis::CrossoverSnapshot) {
        self.engine.restore_crossover(snapshot.as_simplex());
    }
}
