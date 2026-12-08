//! Construction, cut management, holdouts, and basis/crossover state for [`node::NodeLp`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use milp_core::model::{
    column as model_col, level as model_level, objective as model_obj, problem, row as model_row,
};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, invariant as core_invariant, row_origin};
use milp_simplex::bound as simplex_bound;
use milp_simplex::engine::{self as simplex_engine, basis as simplex_basis, cut as simplex_cut};
use milp_simplex::model::{
    self as simplex_model, builder as simplex_builder, column as simplex_column,
    objective as simplex_obj, row as simplex_row, term as simplex_term,
};

use crate::node::{cuts, solve, view};
use crate::{basis, node, solver};

/// Mapping from problem column, row, and objective identifiers to simplex engine identifiers.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub(crate) struct EngineIds {
    columns: Vec<simplex_column::Id>,
    rows: Vec<Option<simplex_row::Id>>,
    objectives: Vec<simplex_obj::Id>,
}

impl EngineIds {
    pub(crate) fn new(
        columns: Vec<simplex_column::Id>,
        rows: Vec<Option<simplex_row::Id>>,
        objectives: Vec<simplex_obj::Id>,
    ) -> Self {
        Self {
            columns,
            rows,
            objectives,
        }
    }

    pub(crate) fn column(&self, id: model_col::Id) -> Option<simplex_column::Id> {
        self.columns.get(id.slot()).copied()
    }

    pub(crate) fn row(&self, id: model_row::Id) -> Option<simplex_row::Id> {
        self.rows.get(id.slot()).copied().flatten()
    }

    pub(crate) fn objective(&self, id: model_obj::Id) -> Option<simplex_obj::Id> {
        self.objectives.get(id.slot()).copied()
    }

    pub(crate) fn columns(&self) -> &[simplex_column::Id] {
        &self.columns
    }
}

impl fmt::Debug for EngineIds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows: Vec<&dyn fmt::Debug> = self
            .rows
            .iter()
            .map(|id| match id {
                Some(id) => id as &dyn fmt::Debug,
                None => &None::<simplex_row::Id> as &dyn fmt::Debug,
            })
            .collect();

        f.debug_struct("EngineIds")
            .field("columns", &self.columns)
            .field("rows", &rows)
            .field("objectives", &self.objectives)
            .finish()
    }
}

pub(crate) fn lower_problem_without(
    problem: &problem::MipProblem,
    out: &[model_row::Id],
) -> Result<(simplex_model::Model, EngineIds), problem::Error> {
    let out: BTreeSet<model_row::Id> = out.iter().copied().collect();
    let mut built = simplex_builder::Builder::new();
    let steered = if problem.boxed() {
        Vec::new()
    } else {
        problem.steering_bounds()
    };
    let to_simplex_bounds = |b: domain::Bounds| {
        simplex_column::Bounds::new(b.lower(), b.upper()).map_err(|_| problem::Error::Engine)
    };
    let to_simplex_range = |r: domain::Range| -> Result<simplex_row::Range, problem::Error> {
        match r {
            domain::Range::Equal(v) => Ok(simplex_row::Range::Equal(v)),
            domain::Range::AtLeast(v) => Ok(simplex_row::Range::AtLeast(v)),
            domain::Range::AtMost(v) => Ok(simplex_row::Range::AtMost(v)),
            domain::Range::Between(b) => simplex_row::Range::between(b.lower(), b.upper())
                .map_err(|_| problem::Error::Engine),
        }
    };
    let col_ids = problem
        .columns()
        .iter()
        .map(|(id, listed)| {
            let pushed = if problem.boxed() || listed.finite().is_some() {
                built.column(to_simplex_bounds(listed.bounds())?)
            } else {
                let bounds = steered
                    .get(id.slot())
                    .copied()
                    .ok_or(problem::Error::Engine)?
                    .map_err(|_| problem::Error::Engine)?;
                built.steered(
                    to_simplex_bounds(bounds)?,
                    simplex_column::Steering::of(
                        simplex_column::SideRole::from_steering(listed.lower().is_free()),
                        simplex_column::SideRole::from_steering(listed.upper().is_free()),
                    ),
                )
            };

            pushed.map_err(|_| problem::Error::Engine)
        })
        .collect::<Result<Vec<simplex_column::Id>, _>>()?;
    let terms = |listed: &[(model_col::Id, i64)]| {
        let resolved = simplex_term::Terms::from_values(
            listed
                .iter()
                .filter_map(|(id, value)| col_ids.get(id.slot()).map(|col| (*col, *value))),
        )
        .map_err(|_| problem::Error::Engine)?;

        match resolved.len() == listed.len() {
            true => Ok(resolved),
            false => Err(problem::Error::Engine),
        }
    };

    let mut rows = Vec::with_capacity(problem.rows().len());
    for (id, listed) in problem.rows().iter() {
        let terms = terms(listed.terms())?;
        if out.contains(&id) {
            rows.push(None);
            continue;
        }
        match built.row(terms, to_simplex_range(listed.domain_range())?) {
            Ok(id) => rows.push(Some(id)),
            Err(simplex_builder::Error::UnreachableRange { .. }) if problem.boxed() => {
                return Err(problem::Error::Unreachable);
            }
            Err(_) => return Err(problem::Error::Engine),
        }
    }
    let single_level =
        problem.objectives().levels().count() <= 1 && problem.objectives().objectives().len() == 1;
    let objectives = problem
        .objectives()
        .objectives()
        .iter()
        .map(|obj| terms(obj.terms()))
        .collect::<Result<Vec<_>, _>>()?;
    let (built, engine) = match built.objectives(objectives) {
        Ok(pair) => pair,
        Err(rejected)
            if single_level
                && matches!(
                    rejected.error(),
                    simplex_builder::Error::ObjectiveNotRepresentable { .. }
                ) =>
        {
            let first = problem
                .objectives()
                .objectives()
                .first()
                .ok_or(problem::Error::Engine)?;
            let first_terms = terms(first.terms())?;
            let (built, id) = rejected
                .into_builder()
                .lp_objective(first_terms)
                .map_err(|_| problem::Error::Engine)?;
            (built, vec![id])
        }
        Err(_) => return Err(problem::Error::Engine),
    };

    Ok((built.build(), EngineIds::new(col_ids, rows, engine)))
}

/// Immutable problem model, bidirectional engine identifier mappings, and built reference bounds.
pub(crate) struct NodeModel {
    pub(crate) problem: Arc<problem::MipProblem>,
    pub(crate) ids: EngineIds,
    pub(crate) engine_to_problem_col: BTreeMap<simplex_column::Id, model_col::Id>,
    pub(crate) engine_to_problem_row: BTreeMap<simplex_row::Id, model_row::Id>,
    pub(crate) built_col_bounds: Vec<simplex_column::Bounds>,
    pub(crate) built_row_bounds: BTreeMap<simplex_row::Id, simplex_column::Bounds>,
}

/// Active dual simplex engine, cached warm-start basis pointer, and cumulative pivot offset.
pub(crate) struct NodeRuntime {
    pub(crate) engine: simplex_engine::Engine,
    pub(crate) loaded_basis: Option<basis::BasisSnapshot>,
    pub(crate) pivots_offset: u64,
}

impl NodeRuntime {
    pub(crate) fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.engine.counters().pivots)
    }
}

/// Active search-tree lineage and value-typed VUB / row holdout table.
pub(crate) struct NodeScope {
    pub(crate) lineage: space_node::Lineage,
    pub(crate) vub_holds: cuts::VubHoldTable,
}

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
            lower_problem_without(&problem, holdouts).map_err(|err| node::NodeError::Lowering {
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
            model: NodeModel {
                problem,
                ids: engine_ids,
                engine_to_problem_col,
                engine_to_problem_row,
                built_col_bounds,
                built_row_bounds,
            },
            runtime: NodeRuntime {
                engine,
                loaded_basis: None,
                pivots_offset: 0,
            },
            cuts: cuts::CutTable::default(),
            scope: NodeScope {
                lineage: space_node::Lineage::default(),
                vub_holds,
            },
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
            .map(|&(col, coeff)| Some((self.model.ids.column(col)?, coeff)))
            .collect::<Option<Vec<_>>>()
            .ok_or(node::NodeError::UnknownTarget)?;
        let simplex_terms = simplex_term::Terms::from_values(pairs).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::cut"))
        })?;

        match self
            .runtime
            .engine
            .append_row(simplex_terms, simplex_row::Range::AtMost(upper))
        {
            Ok(id) => {
                let stored_terms: Arc<[(model_col::Id, i64)]> = Arc::from(terms);
                let engine_row = self.cuts.insert(row_ref, id, stored_terms, upper, validity);
                self.runtime.loaded_basis = None;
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
            if rec.activity == cuts::CutActivity::Active {
                ids.push(rec.engine_row.simplex_id());
            }
        }
        if ids.is_empty() {
            return Ok(());
        }
        let _ = self.runtime.engine.deactivate(&ids).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::deactivate"))
        })?;
        for &r in refs {
            self.cuts.set_activity(r, cuts::CutActivity::Deactivated);
        }
        self.runtime.loaded_basis = None;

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
            if rec.activity == cuts::CutActivity::Deactivated {
                ids.push(rec.engine_row.simplex_id());
            }
        }
        if ids.is_empty() {
            return Ok(());
        }
        let _ = self.runtime.engine.reactivate(&ids).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::reactivate"))
        })?;
        for &r in refs {
            self.cuts.set_activity(r, cuts::CutActivity::Active);
        }
        self.runtime.loaded_basis = None;

        Ok(())
    }

    /// Updates the stored validity scope of appended cut `row_ref`.
    pub fn rescope_cut(&mut self, row_ref: row_origin::RowRef, validity: validity::Validity) {
        self.cuts.rescope(row_ref, validity);
    }

    /// Returns the number of active cuts in scope at `level` and the current lineage.
    #[must_use]
    pub fn active_cuts(&self, level: model_level::Id) -> usize {
        self.cuts.active_in_scope(level, Some(&self.scope.lineage))
    }

    /// Deactivates problem rows `rows` in place and records them in the value-typed holdout table.
    pub fn hold_rows_in_place(&mut self, rows: &[model_row::Id]) -> Result<usize, node::NodeError> {
        let mut to_deactivate = Vec::new();
        let mut records = Vec::new();
        for &row_id in rows {
            if self.scope.vub_holds.held_row(row_id).is_some() {
                continue;
            }
            let Some(eng_row) = self.model.ids.row(row_id) else {
                continue;
            };
            let Some(bounds) = self
                .runtime
                .engine
                .bounds(simplex_bound::Target::Row(eng_row))
            else {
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
        if self.runtime.engine.deactivate(&to_deactivate).is_err() {
            return Ok(0);
        }
        let count = records.len();
        for rec in records {
            self.scope.vub_holds.insert_held_row(rec);
        }
        self.runtime.loaded_basis = None;

        Ok(count)
    }

    /// Reactivates previously in-place-held problem rows `rows`.
    pub fn reload_held_rows(&mut self, rows: &[model_row::Id]) -> Result<usize, node::NodeError> {
        let mut to_reactivate = Vec::new();
        let mut reloaded = Vec::new();
        for &row_id in rows {
            if let Some(rec) = self.scope.vub_holds.held_row(row_id)
                && rec.place == cuts::HoldPlace::Deactivated
                && let Some(eng_row) = self.model.ids.row(row_id)
            {
                to_reactivate.push(eng_row);
                reloaded.push(row_id);
            }
        }
        if to_reactivate.is_empty() {
            return Ok(0);
        }
        let _ = self
            .runtime
            .engine
            .reactivate(&to_reactivate)
            .map_err(|_| {
                node::NodeError::Invariant(core_invariant::Error::new(
                    &"milp_lp::node::reload_held",
                ))
            })?;
        for row_id in &reloaded {
            self.scope.vub_holds.remove_held_row(*row_id);
        }
        self.runtime.loaded_basis = None;

        Ok(reloaded.len())
    }

    /// Captures an opaque [`basis::BasisSnapshot`] and caches it as the loaded basis.
    #[must_use]
    pub fn save_basis(&mut self, retention: basis::WeightRetention) -> basis::BasisSnapshot {
        let snap =
            basis::BasisSnapshot::from_simplex(self.runtime.engine.basis(retention.to_simplex()));
        self.runtime.loaded_basis = Some(snap.clone());

        snap
    }

    /// Loads `snapshot` unless the exact same `Arc` snapshot is already active in this node LP.
    pub fn load_basis(&mut self, snapshot: &basis::BasisSnapshot) -> Result<(), node::NodeError> {
        if self
            .runtime
            .loaded_basis
            .as_ref()
            .is_some_and(|cur| cur.ptr_eq(snapshot))
        {
            return Ok(());
        }
        self.runtime
            .engine
            .load(snapshot.as_simplex())
            .map_err(basis::BasisError::from_simplex)?;
        self.runtime.loaded_basis = Some(snapshot.clone());

        Ok(())
    }

    /// Loads `snapshot` via [`node::NodeLp::load_basis`] when lineage matches, or adapts its
    /// structural column and base problem row statuses to warm-start across divergent cut sets.
    pub fn load_basis_or_adapt(
        &mut self,
        snapshot: &basis::BasisSnapshot,
    ) -> Result<(), node::NodeError> {
        match self.load_basis(snapshot) {
            Err(node::NodeError::Basis(
                basis::BasisError::Foreign | basis::BasisError::TooManyRows { .. },
            )) => {}
            other => return other,
        }

        let model = self.runtime.engine.model();
        let ncols = usize::try_from(model.columns()).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::adapt_ncols"))
        })?;
        let nrows = usize::try_from(model.rows()).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::adapt_nrows"))
        })?;
        let total = ncols.checked_add(nrows).ok_or_else(|| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::adapt_total"))
        })?;

        let mut statuses = Vec::with_capacity(total);
        statuses.resize(ncols, simplex_basis::Status::Lower);
        statuses.resize(total, simplex_basis::Status::Basic);

        for (&eng_col, &prob_col) in &self.model.engine_to_problem_col {
            if let Ok(slot) = usize::try_from(eng_col.get())
                && let Some(entry) = statuses.get_mut(slot)
            {
                *entry = snapshot
                    .as_simplex()
                    .status(eng_col)
                    .unwrap_or_else(|| self.default_nonbasic_col_status(prob_col));
            }
        }

        for &eng_row in self.model.engine_to_problem_row.keys() {
            if let Some(status) = snapshot.as_simplex().row_status(eng_row)
                && let Some(row_slot) = usize::try_from(eng_row.get())
                    .ok()
                    .and_then(|r| ncols.checked_add(r))
                && let Some(entry) = statuses.get_mut(row_slot)
            {
                *entry = status;
            }
        }

        let basic_count = statuses
            .iter()
            .filter(|&&status| status == simplex_basis::Status::Basic)
            .count();

        if basic_count > nrows {
            let mut excess = basic_count.saturating_sub(nrows);
            for (&eng_col, &prob_col) in &self.model.engine_to_problem_col {
                if excess == 0 {
                    break;
                }
                if let Ok(slot) = usize::try_from(eng_col.get())
                    && let Some(entry) = statuses.get_mut(slot)
                    && *entry == simplex_basis::Status::Basic
                {
                    *entry = self.default_nonbasic_col_status(prob_col);
                    excess = excess.saturating_sub(1);
                }
            }
            for (&eng_row, &prob_row) in &self.model.engine_to_problem_row {
                if excess == 0 {
                    break;
                }
                if let Some(row_slot) = usize::try_from(eng_row.get())
                    .ok()
                    .and_then(|r| ncols.checked_add(r))
                    && let Some(entry) = statuses.get_mut(row_slot)
                    && *entry == simplex_basis::Status::Basic
                {
                    *entry = self.default_nonbasic_row_status(prob_row);
                    excess = excess.saturating_sub(1);
                }
            }
            if excess > 0 {
                for entry in statuses.iter_mut().skip(ncols) {
                    if excess == 0 {
                        break;
                    }
                    if *entry == simplex_basis::Status::Basic {
                        *entry = simplex_basis::Status::Lower;
                        excess = excess.saturating_sub(1);
                    }
                }
            }
        } else if basic_count < nrows {
            let mut deficit = nrows.saturating_sub(basic_count);
            for entry in statuses.iter_mut().skip(ncols) {
                if deficit == 0 {
                    break;
                }
                if *entry != simplex_basis::Status::Basic {
                    *entry = simplex_basis::Status::Basic;
                    deficit = deficit.saturating_sub(1);
                }
            }
            for entry in statuses.iter_mut().take(ncols) {
                if deficit == 0 {
                    break;
                }
                if *entry != simplex_basis::Status::Basic {
                    *entry = simplex_basis::Status::Basic;
                    deficit = deficit.saturating_sub(1);
                }
            }
        }

        let adapted = basis::BasisSnapshot::from_simplex(
            simplex_basis::Snapshot::from_statuses(model, &statuses)
                .map_err(basis::BasisError::from_simplex)?,
        );
        self.runtime
            .engine
            .load(adapted.as_simplex())
            .map_err(basis::BasisError::from_simplex)?;
        self.runtime.loaded_basis = Some(adapted);

        Ok(())
    }

    fn default_nonbasic_col_status(&self, col: model_col::Id) -> simplex_basis::Status {
        nonbasic_status_for_sides(self.col_bound_sides(col))
    }

    fn default_nonbasic_row_status(&self, row: model_row::Id) -> simplex_basis::Status {
        nonbasic_status_for_sides(self.row_bound_sides(row))
    }

    /// Clears the cached loaded-basis pointer so the next [`node::NodeLp::load_basis`] reloads.
    pub fn forget_loaded_basis(&mut self) {
        self.runtime.loaded_basis = None;
    }

    /// Replaces the active objective coefficients in place while keeping the basis,
    /// factorization, and steepest-edge weights warm, recording repricing work on `clock`.
    ///
    /// Fails with [`node::NodeError::UnknownTarget`] if any column is not in the model, or
    /// [`node::NodeError::Lowering`] if any accumulated coefficient exceeds
    /// [`domain::Coefficient::LIMIT`].
    pub fn replace_objective(
        &mut self,
        terms: &[(model_col::Id, i64)],
        clock: &mut clock::WorkClock,
    ) -> Result<(), node::NodeError> {
        let mut combined: BTreeMap<simplex_column::Id, i128> = BTreeMap::new();
        for &(col, coeff) in terms {
            let eng_col = self
                .model
                .ids
                .column(col)
                .ok_or(node::NodeError::UnknownTarget)?;
            let entry = combined.entry(eng_col).or_insert(0);
            *entry = entry.checked_add(i128::from(coeff)).ok_or({
                node::NodeError::Lowering {
                    reason: "objective coefficient sum overflowed exact integer arithmetic",
                }
            })?;
        }
        let limit = i128::from(domain::Coefficient::LIMIT);
        let mut pairs = Vec::with_capacity(combined.len());
        for (eng_col, sum) in combined {
            if sum == 0 {
                continue;
            }
            if !(-limit..=limit).contains(&sum) {
                return Err(node::NodeError::Lowering {
                    reason: "objective coefficient exceeds exact limit",
                });
            }
            let coeff = i64::try_from(sum).map_err(|_| node::NodeError::Lowering {
                reason: "objective coefficient exceeds exact limit",
            })?;
            pairs.push((eng_col, coeff));
        }
        let simplex_terms = simplex_term::Terms::from_values(pairs).map_err(|_| {
            node::NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::replace_obj"))
        })?;
        let before = self.runtime.engine.counters();
        self.runtime
            .engine
            .replace_objective(simplex_terms)
            .map_err(|err| match err {
                simplex_obj::Error::Unknown(_) | simplex_obj::Error::UnknownColumn(_) => {
                    node::NodeError::UnknownTarget
                }
                _ => node::NodeError::Invariant(core_invariant::Error::new(
                    &"milp_lp::node::replace_obj_exec",
                )),
            })?;
        let after = self.runtime.engine.counters();
        solver::record_counters(clock, before, after);
        self.runtime.loaded_basis = None;

        Ok(())
    }

    /// Captures the engine's current basis, factorization, and dual steepest-edge weights into a
    /// single hot-start slot without re-factorizing on resume.
    #[must_use]
    pub fn hold(&mut self) -> node::NodeHold {
        node::NodeHold::new(self.runtime.engine.hold(), self.cuts.generation())
    }

    /// Restores the hot-start state saved in `hold`, failing with [`node::NodeError::StaleMark`]
    /// if the engine trail is not standing at `hold`'s mark or the slot was invalidated.
    pub fn resume(&mut self, hold: &node::NodeHold) -> Result<(), node::NodeError> {
        if hold.generation() != self.cuts.generation() {
            return Err(node::NodeError::StaleMark);
        }
        self.runtime.loaded_basis = None;
        self.runtime
            .engine
            .resume(hold.as_simplex())
            .map_err(|_| node::NodeError::StaleMark)
    }

    /// Queries the stored [`basis::VarBasisStatus`] of structural `col` inside `snapshot`.
    #[must_use]
    pub fn basis_col_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        col: model_col::Id,
    ) -> Option<basis::VarBasisStatus> {
        let eng_col = self.model.ids.column(col)?;

        snapshot.col_status(eng_col)
    }

    /// Queries the stored [`basis::VarBasisStatus`] of problem `row` inside `snapshot`.
    #[must_use]
    pub fn basis_row_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        row: model_row::Id,
    ) -> Option<basis::VarBasisStatus> {
        let eng_row = self.model.ids.row(row)?;

        snapshot.row_status(eng_row)
    }

    /// Captures an opaque [`basis::CrossoverSnapshot`] of adaptive simplex selectors.
    #[must_use]
    pub fn crossover_snapshot(&self) -> basis::CrossoverSnapshot {
        basis::CrossoverSnapshot::from_simplex(self.runtime.engine.crossover_snapshot())
    }

    /// Restores adaptive simplex selectors from `snapshot`.
    pub fn restore_crossover(&mut self, snapshot: &basis::CrossoverSnapshot) {
        self.runtime.engine.restore_crossover(snapshot.as_simplex());
    }
}

fn nonbasic_status_for_sides(sides: Option<view::BoundSides>) -> simplex_basis::Status {
    let lower_free_upper_finite = sides.is_some_and(|s| {
        s.lower == view::SideAuthority::Steering && s.upper == view::SideAuthority::Exact
    });
    if lower_free_upper_finite {
        simplex_basis::Status::Upper
    } else {
        simplex_basis::Status::Lower
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, key, level, problem, row};
    use milp_core::{clock, domain, row_origin};
    use milp_exact::number;
    use milp_simplex::bound as simplex_bound;
    use milp_simplex::engine::basis as simplex_basis;
    use milp_simplex::model::column as simplex_column;

    use crate::node::manage;
    use crate::{basis, node, solver};

    fn paired(pairs: &[(u32, u32)]) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for _ in 0..3 {
            built
                .column(
                    domain::Bounds::new(0, 4).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
        }
        let col = column::Id::new;
        for (slot, (first, second)) in pairs.iter().enumerate() {
            built
                .row(
                    vec![(col(*first), 1), (col(*second), 1)],
                    domain::Range::AtMost(5),
                    row::Origin::Model(row::Tag::new(u32::try_from(slot).unwrap_or(u32::MAX))),
                )
                .unwrap();
        }
        let objective = built.objective(vec![(col(0), 1)]).unwrap();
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

        built.build()
    }

    #[test]
    fn lowered_engine_model_without_a_row_matches_model_without_it() {
        let whole = paired(&[(0, 1), (1, 2), (0, 2)]);
        let less = paired(&[(0, 1), (0, 2)]);
        let out = row::Id::new(1);

        let (model, ids) = manage::lower_problem_without(&whole, &[out]).unwrap();
        let (expected, least) = manage::lower_problem_without(&less, &[]).unwrap();
        assert_eq!(model.rows(), expected.rows());
        assert_eq!(model.columns(), expected.columns());
        assert_eq!(ids.row(out), None);
        assert_eq!(ids.row(row::Id::new(0)), least.row(row::Id::new(0)));
        assert_eq!(ids.row(row::Id::new(2)), least.row(row::Id::new(1)));
        assert_eq!(ids.columns(), least.columns());
        assert_eq!(
            format!("{ids:?}").replace(", None", ""),
            format!("{least:?}")
        );

        let (model, ids) = manage::lower_problem_without(&whole, &[]).unwrap();
        let (expected, all) = manage::lower_problem_without(&whole, &[]).unwrap();
        assert_eq!(model.rows(), expected.rows());
        assert_eq!(ids, all);
        assert_eq!(format!("{ids:?}"), format!("{all:?}"));

        let keyed = whole
            .clone()
            .keyed(key::Keys::new(
                vec![Some(key::Key::new(7)), Some(key::Key::new(8)), None],
                vec![None, Some(key::Key::new(2)), None],
            ))
            .unwrap();
        assert_eq!(
            format!(
                "{:?}",
                manage::lower_problem_without(&keyed, &[]).unwrap().1
            ),
            format!("{all:?}")
        );
    }

    fn free_problem(rows: &[(i64, i64, domain::Range)]) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let free_col = column::Column::sided(
            column::Side::Free,
            column::Side::Free,
            column::Integrality::Continuous,
        )
        .unwrap();
        let x = built.sided(free_col).unwrap();
        let y = built
            .column(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        for (slot, (on_x, on_y, range)) in rows.iter().enumerate() {
            built
                .row(
                    [(x, *on_x), (y, *on_y)]
                        .into_iter()
                        .filter(|(_, value)| *value != 0)
                        .collect(),
                    *range,
                    row::Origin::Model(row::Tag::new(u32::try_from(slot).unwrap_or(u32::MAX))),
                )
                .unwrap();
        }
        let objective = built.objective(vec![(x, 1)]).unwrap();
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

        built.build()
    }

    #[test]
    fn steering_sides_are_forwarded_and_free_sides_stay_reachable() {
        let problem = free_problem(&[
            (1 << 39, 0, domain::Range::AtMost(0)),
            (1, 0, domain::Range::AtMost(-(1 << 20))),
        ]);
        assert!(manage::lower_problem_without(&problem, &[]).is_ok());

        let problem = free_problem(&[(1, 1, domain::Range::AtMost(5))]);
        let (model, ids) = manage::lower_problem_without(&problem, &[]).unwrap();
        let mut columns = problem
            .columns()
            .iter()
            .map(|(id, _)| ids.column(id).unwrap());
        let (x, y) = (columns.next().unwrap(), columns.next().unwrap());

        assert_eq!(
            model.steering(simplex_bound::Target::Column(x)),
            Some(simplex_column::Steering::BOTH)
        );
        assert_eq!(
            model.steering(simplex_bound::Target::Column(y)),
            Some(simplex_column::Steering::NONE)
        );
    }

    #[test]
    fn load_basis_or_adapt_transfers_basis_across_independent_node_lps_with_divergent_cuts() {
        let mut built = builder::Builder::new();
        let x = built
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = built
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        built
            .add_row(row::Row::at_least(
                vec![(x, 1), (y, 1)],
                4,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = built.objective(vec![(x, 3), (y, 2)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = Arc::new(built.build());

        let mut lp1 = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let mut lp2 = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();

        let cut1 = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        let cut2 = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
        assert!(matches!(
            lp1.append_cut(&[(x, 1), (y, 1)], 8, prob.validity(), cut1)
                .unwrap(),
            node::CutAppended::Applied(_)
        ));
        assert!(matches!(
            lp2.append_cut(&[(x, 1), (y, 2)], 10, prob.validity(), cut2)
                .unwrap(),
            node::CutAppended::Applied(_)
        ));

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out1 = lp1
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let expected_bound = match out1 {
            node::NodeOutcome::Optimal {
                safe_bound: Some(b),
                ..
            } => b,
            other => panic!("expected optimal lp1 outcome with safe bound, got {other:?}"),
        };
        assert_eq!(expected_bound, number::Rational::from(8));

        let snap = lp1.save_basis(basis::WeightRetention::Keep);
        assert_eq!(
            lp2.load_basis(&snap),
            Err(node::NodeError::Basis(basis::BasisError::Foreign))
        );
        lp2.load_basis_or_adapt(&snap).unwrap();

        let out2 = lp2
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            out2,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == expected_bound
        ));
    }

    #[test]
    fn load_basis_or_adapt_repairs_nonbasic_cut_excess_deterministically() {
        let mut built = builder::Builder::new();
        let x = built
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = built
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        built
            .add_row(row::Row::at_most(
                vec![(x, 1), (y, 1)],
                10,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = built.objective(vec![(x, -2), (y, -1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = Arc::new(built.build());

        let mut lp1 = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let cut1 = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        assert!(matches!(
            lp1.append_cut(&[(x, 1), (y, 2)], 8, prob.validity(), cut1)
                .unwrap(),
            node::CutAppended::Applied(_)
        ));

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out1 = lp1
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            out1,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == number::Rational::from(-16)
        ));
        assert_ne!(
            lp1.iterate().unwrap().cut_status(cut1),
            Some(basis::VarBasisStatus::Basic)
        );
        let snap = lp1.save_basis(basis::WeightRetention::Keep);

        // Divergent cut set with equal row count (`Foreign` + non-basic cut excess).
        let mut lp2_a = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let mut lp2_b = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        let cut2 = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
        let cut2_row = match lp2_a
            .append_cut(&[(x, 2), (y, 1)], 18, prob.validity(), cut2)
            .unwrap()
        {
            node::CutAppended::Applied(row) => row,
            other => panic!("expected applied cut, got {other:?}"),
        };
        let cut2_b_row = match lp2_b
            .append_cut(&[(x, 2), (y, 1)], 18, prob.validity(), cut2)
            .unwrap()
        {
            node::CutAppended::Applied(row) => row,
            other => panic!("expected applied cut, got {other:?}"),
        };
        assert_eq!(
            lp2_a.load_basis(&snap),
            Err(node::NodeError::Basis(basis::BasisError::Foreign))
        );
        lp2_a.load_basis_or_adapt(&snap).unwrap();
        lp2_b.load_basis_or_adapt(&snap).unwrap();

        let adapted_a = lp2_a.runtime.loaded_basis.as_ref().unwrap();
        let adapted_b = lp2_b.runtime.loaded_basis.as_ref().unwrap();
        for &col in lp2_a.model.ids.columns() {
            assert_eq!(
                adapted_a.as_simplex().status(col),
                adapted_b.as_simplex().status(col)
            );
        }
        for &row in lp2_a.model.engine_to_problem_row.keys() {
            assert_eq!(
                adapted_a.as_simplex().row_status(row),
                adapted_b.as_simplex().row_status(row)
            );
        }
        assert_eq!(
            adapted_a.as_simplex().row_status(cut2_row.simplex_id()),
            adapted_b.as_simplex().row_status(cut2_b_row.simplex_id())
        );

        let adapted = adapted_a;
        let nrows2 = usize::try_from(lp2_a.runtime.engine.model().rows()).unwrap();
        let basic_cols = lp2_a
            .model
            .ids
            .columns()
            .iter()
            .filter(|&&col| adapted.as_simplex().status(col) == Some(simplex_basis::Status::Basic))
            .count();
        let basic_rows = lp2_a
            .model
            .engine_to_problem_row
            .keys()
            .copied()
            .chain(std::iter::once(cut2_row.simplex_id()))
            .filter(|&row| {
                adapted.as_simplex().row_status(row) == Some(simplex_basis::Status::Basic)
            })
            .count();
        assert_eq!(basic_cols + basic_rows, nrows2);
        let out2 = lp2_a
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(out2, node::NodeOutcome::Optimal { .. }));
        assert_eq!(lp2_a.tableau().unwrap().header().len(), nrows2);

        // Fewer rows on target (`Foreign` with `snap` having more rows than target + non-basic cut excess).
        let mut lp3 = node::NodeLp::new(Arc::clone(&prob), solver::LpOptions::default()).unwrap();
        assert_eq!(
            lp3.load_basis(&snap),
            Err(node::NodeError::Basis(basis::BasisError::Foreign))
        );
        lp3.load_basis_or_adapt(&snap).unwrap();
        let out3 = lp3
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            out3,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == number::Rational::from(-20)
        ));
    }
}
