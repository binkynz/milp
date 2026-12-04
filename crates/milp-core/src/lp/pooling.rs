//! Give a pool's records their engine rows through the node LP alone, deactivating and reactivating them there, because only the node LP sees every rebuild and can tell a stale row from a live one.

use std::collections::{BTreeMap, BTreeSet};

use milp_simplex::{basis, bound, certificate, cut as engine_cut, row as engine_row, term};

use crate::control::work;
use crate::lp::{self, accounting, column, domain, objective, row, trail};
use crate::model::level;
use crate::space::validity;
use crate::{cut, invariant};

impl lp::NodeLp {
    /// Clones an independent trial node LP over the currently active rows and basis with
    /// `objective` activated.
    ///
    /// Deactivated cuts and in-place held rows are omitted from the trial engine. Fails with
    /// [`invariant::Error`] on engine rebuild or activation failure.
    pub fn trial(&self, objective: &objective::Objective) -> Result<lp::NodeLp, invariant::Error> {
        Pooling::trial(self, objective)
    }

    /// Appends a single cut `sum(terms) <= upper` holding over `validity`, optionally owned by
    /// `pooled`.
    ///
    /// Returns [`lp::Appended::Refused`] if the engine rejects the row for numerical or activity
    /// limits. Fails with [`invariant::Error`] on duplicate pool reference or engine invariant
    /// fault.
    pub fn append(
        &mut self,
        terms: &[(column::Id, i64)],
        upper: i64,
        validity: validity::Validity,
        pooled: Option<cut::RowRef>,
    ) -> Result<lp::Appended, invariant::Error> {
        Pooling::new(self).append(terms, upper, validity, pooled)
    }

    /// Returns whether `sum(terms) <= upper` is provably unreachable over the trail's current
    /// proof-level column sides.
    pub fn unreachable(&self, terms: &[(column::Id, i64)], upper: i64) -> bool {
        let least = terms
            .iter()
            .map(|(id, value)| {
                let (lower, upper) = self.trail.sides(*id)?;
                let side = match value.signum() {
                    0 => return Some(0),
                    1 => lower,
                    _ => upper,
                };

                Some(i128::from(*value) * i128::from(side.finite()?))
            })
            .sum::<Option<i128>>();

        least.is_some_and(|least| least > i128::from(upper))
    }

    /// Returns the number of active (non-deactivated) cut rows in scope at `level` and the
    /// current node.
    pub fn active_cuts(&self, level: level::Id) -> usize {
        self.formulation
            .active(level)
            .filter(|listed| listed.origin() == row::Origin::Cut)
            .filter(|listed| {
                self.rows
                    .of(listed.id())
                    .is_none_or(|(record, _)| !self.rows.is_deactivated(record))
            })
            .count()
    }

    /// Deactivates the engine rows for `refs` in place without rebuilding.
    ///
    /// Fails with [`invariant::Error`] if any reference is missing, already deactivated, or the
    /// engine rejects deactivation.
    pub fn deactivate(&mut self, refs: &[cut::RowRef]) -> Result<(), invariant::Error> {
        Pooling::new(self).deactivate(refs)
    }

    /// Reactivates previously deactivated cut rows `refs`.
    ///
    /// Fails with [`invariant::Error`] if any reference is missing, already active, or the
    /// engine rejects reactivation.
    pub fn reactivate(&mut self, refs: &[cut::RowRef]) -> Result<(), invariant::Error> {
        Pooling::new(self).reactivate(refs)
    }

    /// Updates the recorded validity scope of cut record `at` without touching the engine.
    pub fn rescope(&mut self, at: cut::RowRef, validity: validity::Validity) {
        if let Some(id) = self.rows.rescope(at, validity) {
            self.formulation.rescope(id, validity);
        }
    }

    /// Returns the validity scope recorded for cut record `at`, if loaded.
    pub fn scope(&self, at: cut::RowRef) -> Option<validity::Validity> {
        self.rows.scope(at)
    }

    /// Returns the generation-tagged [`lp::EngineRow`] for cut record `at`, if loaded.
    pub fn row(&self, at: cut::RowRef) -> Option<lp::EngineRow> {
        self.rows.get(at)
    }

    /// Resolves a generation-tagged `row` to its raw engine row id in the current engine.
    ///
    /// Fails with [`invariant::Error`] if `row` belongs to a retired engine generation.
    pub fn current(&self, row: lp::EngineRow) -> Result<engine_row::Id, invariant::Error> {
        self.rows
            .current(row)
            .ok_or_else(|| invariant::Error::new(&"search::lp::current"))
    }

    /// Returns whether cut record `at` is currently deactivated in the engine.
    pub fn is_deactivated(&self, at: cut::RowRef) -> bool {
        self.rows.is_deactivated(at)
    }

    /// Returns the total number of deactivated cut rows currently sitting in the engine.
    pub fn deactivated(&self) -> usize {
        self.rows.deactivated()
    }

    /// Iterates over all loaded cut records and their engine rows (including deactivated ones).
    pub fn records(&self) -> impl Iterator<Item = (cut::RowRef, lp::EngineRow)> + '_ {
        self.rows.iter()
    }

    /// Returns and clears the list of cut records dropped by engine rebuilds since the last call.
    pub fn take_left(&mut self) -> Vec<cut::RowRef> {
        std::mem::take(&mut self.left)
    }

    /// Computes the joined [`validity::Validity`] of all rows referenced by nonzero multipliers
    /// in `listed`, verified against `binding`.
    ///
    /// Fails with [`invariant::Error`] if `binding` is stale, any multiplier names an unrecorded
    /// cut row, or row validities cannot be joined along the current lineage.
    pub fn proved(
        &self,
        binding: certificate::Binding,
        listed: &[(engine_row::Id, bound::Multiplier)],
    ) -> Result<validity::Validity, invariant::Error> {
        Pooling::proved(self, binding, listed)
    }
}

pub(crate) struct Pooling<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Pooling<'a> {
    pub(crate) fn new(lp: &'a mut lp::NodeLp) -> Pooling<'a> {
        Pooling { lp }
    }

    pub(crate) fn append(
        self,
        terms: &[(column::Id, i64)],
        upper: i64,
        validity: validity::Validity,
        pooled: Option<cut::RowRef>,
    ) -> Result<lp::Appended, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::append");
        // A record has one row at a time; checked before the engine is touched.
        if pooled.is_some_and(|record| self.lp.rows.get(record).is_some()) {
            return Err(at());
        }
        let engine_terms =
            term::Terms::from_values(terms.iter().map(|(id, value)| (id.column(), *value)))
                .map_err(|_| at())?;

        let id = match self
            .lp
            .engine
            .append_row(engine_terms, engine_row::Range::AtMost(upper))
        {
            Ok(id) => id,
            Err(engine_cut::Error::Invariant(_)) => return Err(at()),
            Err(_) => return Ok(lp::Appended::Refused),
        };

        Ok(lp::Appended::Applied(
            self.taken(id, terms, upper, validity, pooled)?,
        ))
    }

    pub(crate) fn taken(
        self,
        id: engine_row::Id,
        terms: &[(column::Id, i64)],
        upper: i64,
        validity: validity::Validity,
        pooled: Option<cut::RowRef>,
    ) -> Result<lp::EngineRow, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::append");
        // The engine clipped the row to its activity over the boxes; that clipped range is the
        // row's own, which no later change to its logical's box moves.
        let clipped = self
            .lp
            .engine
            .bounds(bound::Target::Row(id))
            .ok_or_else(at)?;
        self.lp.formulation.append(row::Row::cut(
            id,
            terms.to_vec(),
            engine_row::Range::AtMost(upper),
            domain::Interval::new(clipped.lower(), clipped.upper()),
            validity,
        ));
        self.lp.loaded = None;

        match pooled {
            Some(record) => self.lp.rows.insert(record, id, validity).ok_or_else(at),
            None => Ok(lp::EngineRow::new(self.lp.rows.generation(), id)),
        }
    }

    pub(crate) fn deactivate(self, refs: &[cut::RowRef]) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::deactivate");
        let ids = self.ids(refs, Activity::Active).ok_or_else(at)?;
        if ids.is_empty() {
            return Ok(());
        }

        // The version moves on: every proof and multiplier read before is stale.
        let _version = self
            .lp
            .engine
            .deactivate(&ids)
            .map_err(|error| invariant::Error::engine(&"search::lp::deactivate", &error))?;
        for record in refs {
            self.lp.rows.deactivate(*record);
        }
        self.lp.formulation.bump_row_version();
        self.lp.loaded = None;

        Ok(())
    }

    pub(crate) fn reactivate(self, refs: &[cut::RowRef]) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::reactivate");
        let ids = self.ids(refs, Activity::Deactivated).ok_or_else(at)?;
        if ids.is_empty() {
            return Ok(());
        }

        let _version = self
            .lp
            .engine
            .reactivate(&ids)
            .map_err(|error| invariant::Error::engine(&"search::lp::reactivate", &error))?;
        for record in refs {
            self.lp.rows.reactivate(*record);
        }
        self.lp.formulation.bump_row_version();
        self.lp.loaded = None;

        Ok(())
    }

    pub(crate) fn trial(
        from: &lp::NodeLp,
        objective: &objective::Objective,
    ) -> Result<lp::NodeLp, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::trial");
        let model = from.engine.model();
        let inside = from.formulation.in_place();
        if from.formulation.rows().len().checked_add(inside) != Some(model.rows() as usize)
            || from.formulation.map().count() != model.columns() as usize
        {
            return Err(at());
        }
        // A rebuild keeps the active rows only, so exactly the deactivated cut rows leave it, with
        // the rows held in place, which the copy holds out of its engine.
        let dropped = from.rows.deactivated_ids();
        let (mut engine, renumbering) = from
            .engine
            .rebuild(&[], basis::Weights::Drop)
            .map_err(|error| invariant::Error::engine(&"search::lp::trial", &error))?
            .into_parts();
        let formulation = from
            .formulation
            .switched(&renumbering, Vec::new(), &dropped)
            .ok_or_else(at)?;
        let (rows, _) = from.rows.renumbered(&renumbering, 0, &[]).ok_or_else(at)?;
        let kept = (model.rows() as usize)
            .checked_sub(dropped.len())
            .and_then(|kept| kept.checked_sub(inside));
        if kept != Some(engine.model().rows() as usize)
            || formulation.rows().len() != engine.model().rows() as usize
        {
            return Err(at());
        }
        trail::Mirror::new(&from.engine, &from.formulation)
            .and_then(|mirror| mirror.renumbered(&renumbering, &dropped))
            .ok_or_else(at)?
            .onto(&mut engine)?;
        engine
            .activate(objective.id())
            .map_err(|error| invariant::Error::engine(&"search::lp::trial", &error))?;
        let trail = from
            .trail
            .restarted(lp::NodeLp::columns(&engine, &formulation));

        Ok(lp::NodeLp {
            trail,
            formulation,
            engine,
            loaded: None,
            paid: work::Units::new(0),
            aside: accounting::Counted::default(),
            retired: Vec::new(),
            rows,
            left: Vec::new(),
        })
    }

    pub(crate) fn proved(
        lp: &lp::NodeLp,
        binding: certificate::Binding,
        listed: &[(engine_row::Id, bound::Multiplier)],
    ) -> Result<validity::Validity, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::proved");
        lp.engine
            .confirm(binding)
            .map_err(|error| invariant::Error::engine(&"search::lp::proved", &error))?;
        let mut problem: Vec<engine_row::Id> = lp
            .formulation
            .rows()
            .iter()
            .filter(|listed| matches!(listed.origin(), row::Origin::Problem(_)))
            .map(row::Row::id)
            .collect();
        problem.sort();
        // A deactivated row's logical is boxed by its activity over the problem's column boxes,
        // so a multiplier on it reads no node's bounds, whichever node's bounds made it.
        let cuts = listed
            .iter()
            .filter(|(_, multiplier)| multiplier.numerator() != 0)
            .filter(|(id, _)| problem.binary_search(id).is_err())
            .map(|(id, _)| {
                let (record, validity) = lp.rows.of(*id)?;

                Some(match lp.rows.is_deactivated(record) {
                    true => validity.unscoped(),
                    false => validity,
                })
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(at)?;

        validity::Validity::joined_along(
            lp.formulation.problem().validity(),
            cuts,
            lp.formulation.lineage(),
        )
        .ok_or_else(at)
    }

    fn ids(&self, refs: &[cut::RowRef], from: Activity) -> Option<Vec<engine_row::Id>> {
        refs.iter()
            .map(|record| {
                let listed = self.lp.rows.get(*record)?;
                let deactivated = self.lp.rows.is_deactivated(*record);
                match (from, deactivated) {
                    (Activity::Active, false) | (Activity::Deactivated, true) => {
                        self.lp.rows.current(listed)
                    }
                    _ => None,
                }
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rows {
    generation: u32,
    rows: BTreeMap<cut::RowRef, (engine_row::Id, validity::Validity)>,
    records: BTreeMap<engine_row::Id, cut::RowRef>,
    deactivated: BTreeSet<cut::RowRef>,
}

impl Rows {
    pub(crate) fn generation(&self) -> u32 {
        self.generation
    }

    pub(crate) fn insert(
        &mut self,
        at: cut::RowRef,
        id: engine_row::Id,
        validity: validity::Validity,
    ) -> Option<lp::EngineRow> {
        if self.rows.contains_key(&at) || self.records.contains_key(&id) {
            return None;
        }
        self.rows.insert(at, (id, validity));
        self.records.insert(id, at);

        Some(lp::EngineRow::new(self.generation, id))
    }

    pub(crate) fn get(&self, at: cut::RowRef) -> Option<lp::EngineRow> {
        self.rows
            .get(&at)
            .map(|(id, _)| lp::EngineRow::new(self.generation, *id))
    }

    pub(crate) fn current(&self, row: lp::EngineRow) -> Option<engine_row::Id> {
        (row.generation() == self.generation && self.records.contains_key(&row.id()))
            .then_some(row.id())
    }

    pub(crate) fn of(&self, id: engine_row::Id) -> Option<(cut::RowRef, validity::Validity)> {
        let at = self.records.get(&id)?;
        let (_, validity) = self.rows.get(at)?;

        Some((*at, *validity))
    }

    pub(crate) fn is_deactivated(&self, at: cut::RowRef) -> bool {
        self.deactivated.contains(&at)
    }

    pub(crate) fn deactivated(&self) -> usize {
        self.deactivated.len()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (cut::RowRef, lp::EngineRow)> + '_ {
        self.rows
            .iter()
            .map(|(at, (id, _))| (*at, lp::EngineRow::new(self.generation, *id)))
    }

    pub(crate) fn deactivated_ids(&self) -> Vec<engine_row::Id> {
        let mut ids: Vec<engine_row::Id> = self
            .deactivated
            .iter()
            .filter_map(|at| self.rows.get(at).map(|(id, _)| *id))
            .collect();
        ids.sort();

        ids
    }

    pub(crate) fn scope(&self, at: cut::RowRef) -> Option<validity::Validity> {
        self.rows.get(&at).map(|(_, validity)| *validity)
    }

    pub(crate) fn rescope(
        &mut self,
        at: cut::RowRef,
        validity: validity::Validity,
    ) -> Option<engine_row::Id> {
        let (id, held) = self.rows.get_mut(&at)?;
        *held = validity;

        Some(*id)
    }

    pub(crate) fn deactivate(&mut self, at: cut::RowRef) {
        self.deactivated.insert(at);
    }

    pub(crate) fn reactivate(&mut self, at: cut::RowRef) {
        self.deactivated.remove(&at);
    }

    pub(crate) fn renumbered(
        &self,
        renumbering: &engine_row::Renumbering,
        generation: u32,
        dropped: &[cut::RowRef],
    ) -> Option<(Rows, Vec<cut::RowRef>)> {
        let mut left = Vec::new();
        let mut rows = BTreeMap::new();
        for (at, (id, validity)) in &self.rows {
            match renumbering.get(*id) {
                Some(new) => {
                    rows.insert(*at, (new, *validity));
                }
                None if self.deactivated.contains(at) || dropped.contains(at) => left.push(*at),
                None => return None,
            }
        }
        let records = rows.iter().map(|(at, (id, _))| (*id, *at)).collect();
        let deactivated = self
            .deactivated
            .iter()
            .copied()
            .filter(|at| rows.contains_key(at))
            .collect();

        Some((
            Rows {
                generation,
                rows,
                records,
                deactivated,
            },
            left,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activity {
    Active,
    Deactivated,
}
