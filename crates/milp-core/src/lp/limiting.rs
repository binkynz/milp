//! Apply held level limits, caps, basis warm starts, and batched cut appends through the node LP, because each mutates the engine together with the formulation and trail.

use std::collections::BTreeMap;

use milp_simplex::{
    basis, bound, column as engine_column, cut as engine_cut, row as engine_row, term,
};

use crate::invariant;
use crate::lp::{self, pooling};
use crate::lp::{change, column, row, trail};
use crate::model::{level, row as core_row};
use crate::space::{hold, start};

impl lp::NodeLp {
    /// Holds `level` at `limit` for all remaining levels, applying its holding row and `effect`
    /// bounds and rebasing the trail onto the new global base.
    ///
    /// Fails with [`invariant::Error`] if `level` is unknown or any bound becomes empty.
    pub fn hold(
        &mut self,
        level: level::Id,
        limit: i128,
        effect: &hold::Effect,
    ) -> Result<(), invariant::Error> {
        Limiting::new(self).hold(level, limit, effect)
    }

    /// Commits permanent depth-0 bound tightenings applied after held limits into the trail base
    /// so subsequent level transitions and conflict analyzers treat them as base bounds.
    pub fn commit_base(&mut self) {
        self.trail
            .commit_base(lp::NodeLp::columns(&self.engine, &self.formulation));
    }

    /// Applies an incumbent cap `effect` on the running `level`, pushing reversible trail entries
    /// and row range overrides at depth 0.
    ///
    /// Fails with [`invariant::Error`] if any column or row is missing or becomes empty.
    pub fn cap(&mut self, level: level::Id, effect: &hold::Effect) -> Result<(), invariant::Error> {
        Limiting::new(self).cap(level, effect)
    }

    /// Returns the basis of the last solved iterate in problem identifiers, or `None` if no
    /// iterate exists.
    pub fn basis(&self) -> Option<start::Start> {
        Starting::new(self).read()
    }

    /// Returns the basis currently held by the engine in problem identifiers (diagnostic only;
    /// charges no work).
    pub fn held_basis(&self) -> start::Start {
        Starting::new(self).held()
    }

    /// Warm-starts the engine from `start` expressed in problem identifiers.
    ///
    /// Fails with [`basis::Error`] if constructing or loading the snapshot fails.
    pub fn start(&mut self, start: &start::Start) -> Result<(), basis::Error> {
        let statuses = Starting::new(self).statuses(start);
        let basis = basis::Snapshot::from_statuses(self.engine.model(), &statuses)?;

        self.engine.load(&basis)?;
        self.loaded = None;

        Ok(())
    }

    /// Appends a batch of `cuts` in one engine batch call, returning [`lp::Appended`] for each
    /// entry in order.
    ///
    /// Fails with [`invariant::Error`] if a duplicate pool reference or engine invariant fault
    /// occurs.
    pub fn append_all(
        &mut self,
        cuts: &[lp::Cut<'_>],
    ) -> Result<Vec<lp::Appended>, invariant::Error> {
        Batching::new(self).append(cuts)
    }
}

pub(crate) struct Limiting<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Limiting<'a> {
    pub(crate) fn new(lp: &'a mut lp::NodeLp) -> Limiting<'a> {
        Limiting { lp }
    }

    pub(crate) fn hold(
        &mut self,
        level: level::Id,
        limit: i128,
        effect: &hold::Effect,
    ) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::hold");
        let objective = self.lp.formulation.objective(level).ok_or_else(at)?;
        let source = trail::RangeSource::Held(level);
        if let Some(held_row) = objective.held_row() {
            let applied = self.restrict(held_row, limit - objective.offset())?;
            if applied && let Some(problem) = self.lp.problem_row(held_row) {
                self.lp.trail.hold(problem, source);
            }
        }
        for (problem_row, applied) in self.apply(effect)? {
            if applied {
                self.lp.trail.hold(problem_row, source);
            }
        }
        // Everything held so far holds at every level after: it joins the trail's base.
        self.lp
            .trail
            .rebase(lp::NodeLp::columns(&self.lp.engine, &self.lp.formulation));

        Ok(())
    }

    pub(crate) fn cap(
        &mut self,
        level: level::Id,
        effect: &hold::Effect,
    ) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::cap");
        self.load_named(effect)?;
        for (col, upper) in effect.boxes() {
            let id = self.lp.formulation.column(*col).ok_or_else(at)?;
            if let Some((value, previous)) = self.lower(id, *upper)? {
                let start = self.lp.trail.entries().len();
                self.lp.trail.push(trail::Entry::new(
                    change::Change::new(id, bound::Side::Upper, value),
                    previous,
                    trail::Reason::Cap(level),
                    0,
                    start,
                ));
            }
        }
        for (problem_row, upper) in effect.ranges() {
            let id = self.lp.formulation.ids().row(*problem_row).ok_or_else(at)?;
            if self.restrict(id, *upper)? {
                self.lp.trail.range(trail::Range::new(
                    *problem_row,
                    trail::RangeSource::Cap(level),
                ));
            }
        }

        Ok(())
    }

    fn load_named(&mut self, effect: &hold::Effect) -> Result<(), invariant::Error> {
        let mut named: Vec<core_row::Id> = effect
            .ranges()
            .iter()
            .map(|(listed, _)| *listed)
            .filter(|listed| self.lp.formulation.held_out(*listed))
            .collect();
        named.sort();
        named.dedup();
        self.lp.reload(&named)?;

        Ok(())
    }

    fn apply(
        &mut self,
        effect: &hold::Effect,
    ) -> Result<Vec<(core_row::Id, bool)>, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::apply");
        self.load_named(effect)?;
        for (col, upper) in effect.boxes() {
            let id = self.lp.formulation.column(*col).ok_or_else(at)?;
            self.lower(id, *upper)?;
        }

        effect
            .ranges()
            .iter()
            .map(|(listed, upper)| {
                let id = self.lp.formulation.ids().row(*listed).ok_or_else(at)?;

                Ok((*listed, self.restrict(id, *upper)?))
            })
            .collect()
    }

    fn restrict(&mut self, target: engine_row::Id, upper: i128) -> Result<bool, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::restrict");
        let current = self
            .lp
            .engine
            .bounds(bound::Target::Row(target))
            .ok_or_else(at)?;
        if upper >= i128::from(current.upper()) {
            return Ok(false);
        }
        let upper = i64::try_from(upper.max(i128::from(current.lower()))).map_err(|_| at())?;

        match self
            .lp
            .engine
            .restrict(target, bound::Side::Upper, upper)
            .map_err(|error| invariant::Error::engine(&"search::lp::restrict", &error))?
        {
            bound::Tightened::Empty => Err(at()),
            bound::Tightened::Applied => {
                self.lp.formulation.bump_row_version();
                Ok(true)
            }
            bound::Tightened::Unchanged => Ok(false),
        }
    }

    fn lower(
        &mut self,
        id: column::Id,
        upper: i128,
    ) -> Result<Option<(i64, i64)>, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::lower");
        let current = self
            .lp
            .engine
            .bounds(bound::Target::Column(id.column()))
            .ok_or_else(at)?;
        if upper >= i128::from(current.upper()) {
            return Ok(None);
        }
        let upper = i64::try_from(upper.max(i128::from(current.lower()))).map_err(|_| at())?;

        match self
            .lp
            .engine
            .tighten(id.column(), bound::Side::Upper, upper)
            .map_err(|error| invariant::Error::engine(&"search::lp::lower", &error))?
        {
            bound::Tightened::Empty => Err(at()),
            bound::Tightened::Applied => Ok(Some((upper, current.upper()))),
            bound::Tightened::Unchanged => Ok(None),
        }
    }
}

struct Starting<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Starting<'a> {
    fn new(lp: &'a lp::NodeLp) -> Starting<'a> {
        Starting { lp }
    }

    fn read(&self) -> Option<start::Start> {
        let iterate = self.lp.engine().iterate()?;

        Some(self.mapped(
            |col| iterate.status(col),
            |listed| iterate.row_status(listed),
        ))
    }

    fn held(&self) -> start::Start {
        let held = self.lp.engine().basis(basis::Weights::Drop);

        self.mapped(|col| held.status(col), |listed| held.row_status(listed))
    }

    fn statuses(&self, start: &start::Start) -> Vec<basis::Status> {
        let model = self.lp.engine().model();
        let formulation = self.lp.formulation();
        let columns: BTreeMap<u32, basis::Status> = (0_u32..)
            .zip(formulation.map().columns())
            .filter_map(|(slot, (col, _))| {
                let status = start.column(crate::model::column::Id::new(slot))?;

                Some((col.column().get(), status))
            })
            .collect();
        let rows: BTreeMap<u32, basis::Status> = formulation
            .rows()
            .iter()
            .filter_map(|listed| match listed.origin() {
                row::Origin::Problem(id) => Some((listed.id().get(), start.row(id)?)),
                row::Origin::Cut => None,
            })
            .collect();
        let mut statuses: Vec<basis::Status> = (0..model.columns())
            .map(|col| columns.get(&col).copied().unwrap_or(basis::Status::Lower))
            .chain(
                (0..model.rows())
                    .map(|listed| rows.get(&listed).copied().unwrap_or(basis::Status::Basic)),
            )
            .collect();

        let wanted = usize::try_from(model.rows()).unwrap_or(usize::MAX);
        let column_count = usize::try_from(model.columns()).unwrap_or(usize::MAX);
        let mut basic = statuses
            .iter()
            .filter(|&&status| status == basis::Status::Basic)
            .count();
        for status in statuses.iter_mut().take(column_count).rev() {
            if basic <= wanted {
                break;
            }
            if *status == basis::Status::Basic {
                *status = basis::Status::Lower;
                basic = basic.saturating_sub(1);
            }
        }
        for status in statuses.iter_mut().skip(column_count).rev() {
            if basic >= wanted {
                break;
            }
            if *status != basis::Status::Basic {
                *status = basis::Status::Basic;
                basic = basic.saturating_add(1);
            }
        }

        statuses
    }

    fn mapped(
        &self,
        column_status: impl Fn(engine_column::Id) -> Option<basis::Status>,
        row_status: impl Fn(engine_row::Id) -> Option<basis::Status>,
    ) -> start::Start {
        let formulation = self.lp.formulation();
        let columns = (0_u32..)
            .zip(formulation.map().columns())
            .filter_map(|(slot, (col, _))| {
                Some((
                    crate::model::column::Id::new(slot),
                    column_status(col.column())?,
                ))
            })
            .collect();
        let rows = formulation
            .rows()
            .iter()
            .filter_map(|listed| match listed.origin() {
                row::Origin::Problem(id) => Some((id, row_status(listed.id())?)),
                row::Origin::Cut => None,
            })
            .collect();

        start::Start::new(columns, rows)
    }
}

struct Batching<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Batching<'a> {
    fn new(lp: &'a mut lp::NodeLp) -> Batching<'a> {
        Batching { lp }
    }

    fn append(self, cuts: &[lp::Cut<'_>]) -> Result<Vec<lp::Appended>, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::append_all");
        // A record has one row at a time; checked before the engine is touched.
        if cuts.iter().any(|cut| {
            cut.pooled
                .is_some_and(|record| self.lp.rows.get(record).is_some())
        }) {
            return Err(at());
        }
        let rows = cuts
            .iter()
            .map(|cut| {
                term::Terms::from_values(cut.terms.iter().map(|(id, value)| (id.column(), *value)))
                    .map(|terms| (terms, engine_row::Range::AtMost(cut.upper)))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| at())?;

        let mut entering: Vec<usize> = (0..cuts.len()).collect();
        let ids = loop {
            let batch = entering
                .iter()
                .filter_map(|&cut| rows.get(cut).cloned())
                .collect::<Vec<_>>();
            match self.lp.engine.append_rows(batch, engine_cut::Charge::Rows) {
                Ok(ids) => break ids,
                Err(engine_cut::BatchError::Refused { at: refused, error })
                    if !matches!(error, engine_cut::Error::Invariant(_))
                        && refused < entering.len() =>
                {
                    entering.remove(refused);
                }
                Err(_) => return Err(at()),
            }
        };
        if ids.len() != entering.len() {
            return Err(at());
        }
        let taken: BTreeMap<usize, engine_row::Id> = entering.into_iter().zip(ids).collect();

        cuts.iter()
            .enumerate()
            .map(|(index, cut)| match taken.get(&index) {
                Some(&id) => pooling::Pooling::new(self.lp)
                    .taken(id, cut.terms, cut.upper, cut.validity, cut.pooled)
                    .map(lp::Appended::Applied),
                None => Ok(lp::Appended::Refused),
            })
            .collect()
    }
}
