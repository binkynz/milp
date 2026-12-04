//! Row holdouts (`Held`, `Holding`) and implied bound lowering (`Implied`) for held
//! lexicographic levels and incumbent caps.
//!
//! # References
//!
//! - George B. Dantzig, Richard M. Van Slyke (1967). Generalized upper bounding techniques.
//!   Journal of Computer and System Sciences 1(3):213-226.
//! - Linus Schrage (1975). Implicit representation of variable upper bounds in linear programming.
//!   Mathematical Programming Study 4:118-132.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use milp_exact::integer;
use milp_simplex::{
    basis, bound, column as engine_column, cut as engine_cut, row as engine_row, term,
};

use crate::control::{tally, work};
use crate::lp::propagation::activity;
use crate::lp::{self, boxes, column as lp_column, domain, propagation, row, trail};
use crate::model::{column, level, problem, row as core_row};
use crate::space::{hold, validity};
use crate::{cut, invariant};

/// A problem row currently held out of the LP engine (or kept deactivated in place).
///
/// Retains its original terms, requested range, clipped logical interval, holdout [`Cause`],
/// and current [`Place`] so it can be scanned by propagation and loaded back on demand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    row: core_row::Id,
    terms: Vec<(lp_column::Id, i64)>,
    range: engine_row::Range,
    interval: domain::Interval,
    cause: Cause,
    place: Place,
}

impl Held {
    /// Creates a held-row record placed [`Place::Out`] of the engine.
    pub fn new(
        row: core_row::Id,
        terms: Vec<(lp_column::Id, i64)>,
        range: engine_row::Range,
        interval: domain::Interval,
        cause: Cause,
    ) -> Held {
        Held {
            row,
            terms,
            range,
            interval,
            cause,
            place: Place::Out,
        }
    }

    /// Returns the problem row identifier.
    pub fn row(&self) -> core_row::Id {
        self.row
    }

    /// Returns the row's `(column, coefficient)` terms.
    pub fn terms(&self) -> &[(lp_column::Id, i64)] {
        &self.terms
    }

    /// Returns the row's original range from the problem.
    pub fn range(&self) -> engine_row::Range {
        self.range
    }

    /// Returns the logical interval clipped to the row's activity when it was held out.
    pub fn interval(&self) -> domain::Interval {
        self.interval
    }

    /// Returns why the row was held out of the engine.
    pub fn cause(&self) -> Cause {
        self.cause
    }

    /// Returns where the held row currently resides relative to the engine.
    pub fn place(&self) -> Place {
        self.place
    }

    // The same row held at `place`.
    pub(crate) fn placed(self, place: Place) -> Held {
        Held { place, ..self }
    }

    // The range a row's logical gets in an engine built with the row: each side the row states,
    // a side it leaves open the activity's over the problem's column boxes, both clipped to that
    // activity, as the engine clips them. None for a row the engine would refuse, out of reach of
    // the boxes or past its magnitude limit, which is left for the engine to refuse.
    pub(crate) fn reach(
        problem: &problem::MipProblem,
        row: core_row::Id,
    ) -> Option<domain::Interval> {
        let listed = problem.rows().get(row)?;
        let (least, most) = listed.terms().iter().try_fold(
            (0_i128, 0_i128),
            |(least, most), (column, value)| {
                let bounds = problem.columns().get(*column)?.finite()?;
                let value = i128::from(*value);
                let low = value.checked_mul(i128::from(bounds.lower()))?;
                let high = value.checked_mul(i128::from(bounds.upper()))?;

                Some((
                    least.checked_add(low.min(high))?,
                    most.checked_add(low.max(high))?,
                ))
            },
        )?;
        let (lower, upper) = match listed.range() {
            engine_row::Range::Equal(value) => (i128::from(value), i128::from(value)),
            engine_row::Range::AtLeast(value) => (i128::from(value), most),
            engine_row::Range::AtMost(value) => (least, i128::from(value)),
            engine_row::Range::Between(between) => {
                (i128::from(between.lower()), i128::from(between.upper()))
            }
        };
        let (lower, upper) = (lower.max(least), upper.min(most));
        let limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
        if lower > upper || lower.unsigned_abs() > limit || upper.unsigned_abs() > limit {
            return None;
        }

        Some(domain::Interval::new(
            i64::try_from(lower).ok()?,
            i64::try_from(upper).ok()?,
        ))
    }
}

/// Reason a problem row is held out of the LP engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cause {
    /// Removed or deactivated during a holdout switch.
    Switch,
    /// Omitted when the engine model was initially built.
    Birth,
}

/// Current engine residency of a [`Held`] row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// Absent from the simplex engine model.
    Out,
    /// Still present in the engine at the given row id, with its logical widened to its activity.
    Deactivated(milp_simplex::row::Id),
}

impl lp::NodeLp {
    /// Rebuilds the engine holding problem rows `out` out of the LP at the ranges recorded in
    /// `boxes`, returning updated boxes and the rebuild setup tally.
    ///
    /// Fails with [`invariant::Error`] if any held row is inconsistent or engine rebuild fails.
    pub fn switch(
        &mut self,
        out: &[core_row::Id],
        boxes: &boxes::Boxes,
        weights: work::Weights,
    ) -> Result<(boxes::Boxes, tally::Tally), invariant::Error> {
        let switched = Holding::new(self).switch(out, boxes, weights)?;
        self.restart();

        Ok(switched)
    }

    /// Rebuilds the engine for `level`, dropping out-of-scope and deactivated cut rows and
    /// re-holding birth-held rows `again`, returning updated boxes and the rebuild setup tally.
    ///
    /// Fails with [`invariant::Error`] if row renumbering or engine rebuild fails.
    pub fn rebuild(
        &mut self,
        level: level::Id,
        again: &[core_row::Id],
        boxes: &boxes::Boxes,
        weights: work::Weights,
    ) -> Result<(boxes::Boxes, tally::Tally), invariant::Error> {
        let rebuilt = Holding::new(self).rebuild(level, again, boxes, weights)?;
        self.restart();

        Ok(rebuilt)
    }

    /// Deactivates problem rows `out` in place without rebuilding the engine, returning updated
    /// boxes and how many rows were deactivated.
    ///
    /// Rows whose activity exceeds engine limits remain active. Fails with [`invariant::Error`]
    /// if engine deactivation fails.
    pub fn hold_in_place(
        &mut self,
        out: &[core_row::Id],
        boxes: &boxes::Boxes,
    ) -> Result<(boxes::Boxes, usize), invariant::Error> {
        Holding::new(self).hold_in_place(out, boxes)
    }

    /// Loads held problem rows `rows` back into the engine in canonical row order, reactivating
    /// in-place rows and batch-appending absent rows.
    ///
    /// Returns the loaded `(problem_row, engine_row)` pairs. Fails with [`invariant::Error`] if
    /// reactivation, batch append, or logical bound restoration fails.
    pub fn reload(
        &mut self,
        rows: &[core_row::Id],
    ) -> Result<Vec<(core_row::Id, engine_row::Id)>, invariant::Error> {
        Holding::new(self).reload(rows)
    }

    /// Loads back every problem row currently held out due to [`Cause::Switch`].
    ///
    /// Rows held out at build time stay out until violated. Fails with [`invariant::Error`] on
    /// engine reload error.
    pub fn reload_switched(
        &mut self,
    ) -> Result<Vec<(core_row::Id, engine_row::Id)>, invariant::Error> {
        let rows: Vec<core_row::Id> = self
            .formulation
            .held_for(Cause::Switch)
            .map(Held::row)
            .collect();

        self.reload(&rows)
    }

    // The trail over a new engine, with nothing past its boxes.
    fn restart(&mut self) {
        self.trail = self
            .trail
            .restarted(lp::NodeLp::columns(&self.engine, &self.formulation));
    }
}

// The node LP holding rows out of its engine and loading them back: the engine replaced by one
// without them, or the rows deactivated in it, and the rows appended to it or reactivated, each
// in one batch, with the formulation, the ids and the boxes following the engine's rows.
pub(crate) struct Holding<'a> {
    lp: &'a mut lp::NodeLp,
}

impl<'a> Holding<'a> {
    pub(crate) fn new(lp: &'a mut lp::NodeLp) -> Holding<'a> {
        Holding { lp }
    }

    pub(crate) fn switch(
        self,
        out: &[core_row::Id],
        boxes: &boxes::Boxes,
        weights: work::Weights,
    ) -> Result<(boxes::Boxes, tally::Tally), invariant::Error> {
        let leaving = self
            .leaving(out, boxes, Cause::Switch)
            .ok_or_else(|| invariant::Error::new(&"search::lp::switch"))?;
        let drop: Vec<engine_row::Id> = leaving.iter().map(|(id, _)| *id).collect();
        // The rebuild also drops every deactivated cut row, whose records leave the engine.
        let cuts = self.lp.rows.deactivated_ids();

        self.replace(
            Replacement {
                drop: &drop,
                leaving: leaving.into_iter().map(|(_, listed)| listed).collect(),
                cuts: &cuts,
                records: &[],
                pricing: basis::Weights::Drop,
            },
            boxes,
            weights,
        )
    }

    pub(crate) fn hold_in_place(
        self,
        out: &[core_row::Id],
        boxes: &boxes::Boxes,
    ) -> Result<(boxes::Boxes, usize), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::hold_in_place");
        let leaving: Vec<(engine_row::Id, Held)> = self
            .leaving(out, boxes, Cause::Switch)
            .ok_or_else(at)?
            .into_iter()
            .filter(|(_, listed)| self.lp.formulation.freeable(listed.terms()))
            .collect();
        if leaving.is_empty() {
            return Ok((boxes.clone(), 0));
        }
        let ids: Vec<engine_row::Id> = leaving.iter().map(|(id, _)| *id).collect();
        // The version moves on: every proof and multiplier read before is stale.
        let _version = self
            .lp
            .engine
            .deactivate(&ids)
            .map_err(|error| invariant::Error::engine(&"search::lp::hold_in_place", &error))?;
        let held = leaving
            .into_iter()
            .map(|(id, listed)| listed.placed(Place::Deactivated(id)))
            .collect();

        self.lp.formulation.held_in_place(held);
        self.lp.loaded = None;

        Ok((boxes.held(&ids), ids.len()))
    }

    pub(crate) fn rebuild(
        self,
        level: level::Id,
        again: &[core_row::Id],
        boxes: &boxes::Boxes,
        weights: work::Weights,
    ) -> Result<(boxes::Boxes, tally::Tally), invariant::Error> {
        let leaving = self
            .leaving(again, boxes, Cause::Birth)
            .ok_or_else(|| invariant::Error::new(&"search::lp::rebuild"))?;
        let deactivated = self.lp.rows.deactivated_ids();
        let scoped: Vec<engine_row::Id> = self
            .lp
            .formulation
            .rows()
            .iter()
            .filter(|listed| {
                listed.origin() == row::Origin::Cut
                    && (!listed.holds_at(level)
                        || listed.validity().region() != validity::Region::Global)
            })
            .map(row::Row::id)
            .collect();
        // The engine drops the deactivated rows itself; only the active ones are listed.
        let drop: Vec<engine_row::Id> = scoped
            .iter()
            .copied()
            .filter(|id| deactivated.binary_search(id).is_err())
            .chain(leaving.iter().map(|(id, _)| *id))
            .collect();
        let records: Vec<cut::RowRef> = scoped
            .iter()
            .filter_map(|id| self.lp.rows.of(*id).map(|(at, _)| at))
            .collect();
        let mut cuts: Vec<engine_row::Id> = deactivated.into_iter().chain(scoped).collect();
        cuts.sort();
        cuts.dedup();

        self.replace(
            Replacement {
                drop: &drop,
                leaving: leaving.into_iter().map(|(_, listed)| listed).collect(),
                cuts: &cuts,
                records: &records,
                pricing: basis::Weights::Keep,
            },
            boxes,
            weights,
        )
    }

    pub(crate) fn reload(
        mut self,
        rows: &[core_row::Id],
    ) -> Result<Vec<(core_row::Id, engine_row::Id)>, invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::reload");
        let mut rows: Vec<core_row::Id> = rows
            .iter()
            .copied()
            .filter(|listed| self.lp.formulation.held_out(*listed))
            .collect();
        rows.sort();
        rows.dedup();
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let (inside, back): (Vec<&Held>, Vec<&Held>) = self
            .lp
            .formulation
            .held()
            .iter()
            .filter(|listed| rows.binary_search(&listed.row()).is_ok())
            .partition(|listed| listed.place() != Place::Out);
        let reactivated: Vec<(core_row::Id, engine_row::Id)> = inside
            .iter()
            .map(|listed| match listed.place() {
                Place::Deactivated(id) => Some((listed.row(), id)),
                Place::Out => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(at)?;
        let rows: Vec<core_row::Id> = back.iter().map(|listed| listed.row()).collect();
        let batch = back
            .iter()
            .map(|listed| {
                let terms = term::Terms::from_values(
                    listed
                        .terms()
                        .iter()
                        .map(|(id, value)| (id.column(), *value)),
                )
                .ok()?;

                Some((terms, listed.range()))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(at)?;
        let intervals: Vec<domain::Interval> =
            back.iter().map(|listed| listed.interval()).collect();
        if !reactivated.is_empty() {
            let ids: Vec<engine_row::Id> = reactivated.iter().map(|(_, id)| *id).collect();
            let _version = self
                .lp
                .engine
                .reactivate(&ids)
                .map_err(|error| invariant::Error::engine(&"search::lp::reload", &error))?;
        }
        let ids = match batch.is_empty() {
            true => Vec::new(),
            false => self
                .lp
                .engine
                .append_rows(batch, engine_cut::Charge::Batch)
                .map_err(|error| invariant::Error::engine(&"search::lp::reload", &error))?,
        };
        if ids.len() != rows.len() {
            return Err(at());
        }
        for (id, interval) in ids.iter().zip(&intervals) {
            self.narrow(*id, *interval)?;
        }
        let mut loaded: Vec<(core_row::Id, engine_row::Id)> =
            rows.into_iter().zip(ids).chain(reactivated).collect();
        loaded.sort_by_key(|(listed, _)| *listed);

        self.lp.formulation.loaded(&loaded);
        self.lp.loaded = None;

        Ok(loaded)
    }

    fn leaving(
        &self,
        rows: &[core_row::Id],
        boxes: &boxes::Boxes,
        cause: Cause,
    ) -> Option<Vec<(engine_row::Id, Held)>> {
        let problem = self.lp.formulation.shared();
        let mut rows: Vec<core_row::Id> = rows
            .iter()
            .copied()
            .filter(|listed| !self.lp.formulation.held_out(*listed))
            .collect();
        rows.sort();
        rows.dedup();

        rows.iter()
            .map(|listed_id| {
                let listed = problem.rows().get(*listed_id)?;
                let terms = listed
                    .terms()
                    .iter()
                    .map(|(column, value)| Some((self.lp.formulation.column(*column)?, *value)))
                    .collect::<Option<Vec<_>>>()?;
                let interval = boxes.problem_row(*listed_id)?;

                Some((
                    self.lp.formulation.ids().row(*listed_id)?,
                    Held::new(*listed_id, terms, listed.range(), interval, cause),
                ))
            })
            .collect()
    }

    fn replace(
        self,
        plan: Replacement<'_>,
        boxes: &boxes::Boxes,
        weights: work::Weights,
    ) -> Result<(boxes::Boxes, tally::Tally), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::switch");
        let (mut engine, renumbering) = self
            .lp
            .engine
            .rebuild(plan.drop, plan.pricing)
            .map_err(|error| invariant::Error::engine(&"search::lp::switch", &error))?
            .into_parts();
        let formulation = self
            .lp
            .formulation
            .switched(&renumbering, plan.leaving, plan.cuts)
            .ok_or_else(at)?;
        let (rows, left) = self
            .lp
            .rows
            .renumbered(
                &renumbering,
                self.lp.rows.generation().saturating_add(1),
                plan.records,
            )
            .ok_or_else(at)?;
        let boxes = boxes.renumbered(&renumbering);
        trail::Mirror::of(&boxes, &formulation)
            .ok_or_else(at)?
            .onto(&mut engine)?;

        let old = std::mem::replace(&mut self.lp.engine, engine);
        self.lp.retired.push(lp::Retired::new(
            old.counters(),
            old.diagnostics(),
            u64::from(old.model().rows()),
        ));
        self.lp.formulation = formulation;
        self.lp.rows = rows;
        self.lp.left.extend(left);
        self.lp.loaded = None;

        Ok((boxes, self.lp.setup(weights)))
    }

    fn narrow(
        &mut self,
        row: engine_row::Id,
        interval: domain::Interval,
    ) -> Result<(), invariant::Error> {
        let at = || invariant::Error::new(&"search::lp::narrow");
        let current = self
            .lp
            .engine
            .bounds(bound::Target::Row(row))
            .ok_or_else(at)?;
        for (side, value, tighter) in [
            (
                bound::Side::Lower,
                interval.lower(),
                interval.lower() > current.lower(),
            ),
            (
                bound::Side::Upper,
                interval.upper(),
                interval.upper() < current.upper(),
            ),
        ] {
            if tighter
                && self
                    .lp
                    .engine
                    .restrict(row, side, value)
                    .map_err(|error| invariant::Error::engine(&"search::lp::narrow", &error))?
                    == bound::Tightened::Empty
            {
                return Err(at());
            }
        }

        Ok(())
    }
}

struct Replacement<'a> {
    drop: &'a [engine_row::Id],
    leaving: Vec<Held>,
    cuts: &'a [engine_row::Id],
    records: &'a [cut::RowRef],
    pricing: basis::Weights,
}

/// Implied [`hold::HoldLowering`] implementation deriving upper-bound caps from a level's
/// objective line, shared equality rows, and activity propagation.
///
/// Caches the most recent hold and cap evaluation per level so repeated queries at the same
/// value return immediately with zero entries read.
#[derive(Debug)]
pub struct Implied {
    problem: Arc<problem::MipProblem>,
    kept: RefCell<BTreeMap<(Reading, level::Id), (i128, hold::Effect)>>,
}

impl Implied {
    // The readings of the problem's nonzeros the rows may take after the build's own.
    const READINGS: u64 = 8;
    // The times a hold reads the line and its equality rows again over what the rows left.
    const ROUNDS: usize = 3;

    /// Creates an implied hold lowerer over `problem`.
    pub fn new(problem: Arc<problem::MipProblem>) -> Implied {
        Implied {
            problem,
            kept: RefCell::new(BTreeMap::new()),
        }
    }

    // The level's effect at the value: the one kept, counted as no reading, or read now.
    fn effect(
        &self,
        reading: Reading,
        level: level::Id,
        value: i128,
    ) -> Result<hold::Effect, invariant::Error> {
        if let Some((at, kept)) = self.kept.borrow().get(&(reading, level))
            && *at == value
        {
            return Ok(hold::Effect::new(
                kept.boxes().to_vec(),
                kept.ranges().to_vec(),
            ));
        }
        let at = || invariant::Error::new(&"hold::implied::effect");
        let problem: &problem::MipProblem = &self.problem;
        let listed = problem.objectives().level(level).ok_or_else(at)?;
        let objective = problem
            .objectives()
            .objective(listed.objective())
            .ok_or_else(at)?;
        // The line reads every side as a value, so a problem with a free side is capped nowhere.
        let read = match value.checked_sub(listed.offset()) {
            Some(limit) if problem.boxed() => {
                let line = Line::new(problem.columns().len(), objective.terms(), limit);
                match reading {
                    Reading::Hold => self.settled(&line, listed.row()),
                    Reading::Cap => self.lined(&line),
                }
            }
            _ => hold::Effect::default(),
        };
        self.kept
            .borrow_mut()
            .insert((reading, level), (value, read.clone()));

        Ok(read)
    }

    // The line and its equality rows read once over the problem's own boxes.
    fn lined(&self, line: &Line) -> hold::Effect {
        let problem: &problem::MipProblem = &self.problem;
        let own: Vec<(i128, i128)> = problem
            .columns()
            .iter()
            .map(|(_, listed)| {
                (
                    i128::from(listed.bounds().lower()),
                    i128::from(listed.bounds().upper()),
                )
            })
            .collect();
        let (found, read) = line.caps(problem, &|column: column::Id| {
            own.get(column.slot()).copied()
        });
        let least = found
            .into_iter()
            .fold(BTreeMap::new(), |mut least, (column, cap)| {
                least
                    .entry(column)
                    .and_modify(|held: &mut i128| *held = (*held).min(cap))
                    .or_insert(cap);
                least
            });
        let caps: Vec<(column::Id, i128)> = least.into_iter().collect();

        hold::Effect::counted(caps, Vec::new(), read)
    }

    // The lighter reading's caps put on the boxes, the level row at the line's limit when the
    // level has one, and the problem's rows read until nothing changes, the line and its
    // equality rows read again over what the rows leave.
    fn settled(&self, line: &Line, row: Option<core_row::Id>) -> hold::Effect {
        let problem: &problem::MipProblem = &self.problem;
        let lined = self.lined(line);
        let rows: Vec<(core_row::Id, i128)> =
            row.map(|row| (row, line.limit())).into_iter().collect();
        let mut activities = activity::Activities::new(problem, &rows, lined.boxes());
        activities.charge(lined.read());
        let allowed = activities
            .touched()
            .saturating_mul(Implied::READINGS.saturating_add(1));
        let mut verdict = activities.propagate(allowed);

        for _ in 0..Implied::ROUNDS {
            if verdict != activity::Verdict::Holds {
                break;
            }
            let (caps, entries) =
                line.caps(problem, &|column: column::Id| activities.range(column));
            activities.charge(entries);
            let before = activities.mark();
            for (column, cap) in caps {
                verdict = activities.bound(column, bound::Side::Upper, cap, allowed);
                if verdict != activity::Verdict::Holds {
                    break;
                }
            }
            if activities.mark() == before {
                break;
            }
        }
        // Where a row cannot be met, or the reading ran out, the boxes reached so far each follow
        // from rows read over boxes that held, so they are caps all the same.
        let boxes: Vec<(column::Id, i128)> = problem
            .columns()
            .iter()
            .filter_map(|(id, listed)| {
                let (_, upper) = activities.range(id)?;

                (upper < i128::from(listed.bounds().upper())).then_some((id, upper))
            })
            .collect();

        hold::Effect::counted(boxes, Vec::new(), activities.touched())
    }
}

impl hold::HoldLowering for Implied {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.effect(Reading::Hold, level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.effect(Reading::Cap, level, value)
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<core_row::Id>) {
        (Vec::new(), Vec::new())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Reading {
    Hold,
    Cap,
}

// A held level's line, its costs over the columns at most a limit, as the caps it puts on
// columns over the boxes in force: on its own columns, and, with each equality row that shares
// a column with it, on that row's columns once the row is added in the multiple that cancels the
// first column they share.
#[derive(Clone, Debug)]
struct Line {
    // Each column's cost by its slot, zero where the line has none.
    costs: Vec<i128>,
    columns: Vec<column::Id>,
    limit: i128,
}

impl Line {
    fn new(width: usize, terms: &[(column::Id, i64)], limit: i128) -> Line {
        let costs = terms
            .iter()
            .fold(vec![0_i128; width], |mut costs, (column, cost)| {
                if let Some(entry) = costs.get_mut(column.slot()) {
                    *entry = entry.saturating_add(i128::from(*cost));
                }
                costs
            });
        let mut columns: Vec<column::Id> = terms
            .iter()
            .map(|(column, _)| *column)
            .filter(|column| costs.get(column.slot()).is_some_and(|cost| *cost != 0))
            .collect();
        columns.sort();
        columns.dedup();

        Line {
            costs,
            columns,
            limit,
        }
    }

    fn limit(&self) -> i128 {
        self.limit
    }

    fn caps(
        &self,
        problem: &problem::MipProblem,
        boxes: &impl Fn(column::Id) -> Option<(i128, i128)>,
    ) -> (Vec<(column::Id, i128)>, u64) {
        let Some(least) = self.columns.iter().try_fold(0_i128, |least, column| {
            least.checked_add(Line::low(self.cost(*column), boxes(*column)?)?)
        }) else {
            return (Vec::new(), 0);
        };
        let own = self.columns.iter().filter_map(|column| {
            Line::cap(
                boxes,
                (*column, Line::kind(problem, *column)),
                self.cost(*column),
                (least, self.limit),
            )
        });
        let mut seen = vec![0_usize; self.costs.len()];
        let mut read = self.columns.len();
        let mut caps: Vec<(column::Id, i128)> = own.collect();

        for (stamp, (_, listed)) in (1_usize..).zip(problem.rows().iter()) {
            let value = match listed.range() {
                engine_row::Range::Equal(value) => value,
                engine_row::Range::Between(between) if between.lower() == between.upper() => {
                    between.lower()
                }
                engine_row::Range::Between(_)
                | engine_row::Range::AtMost(_)
                | engine_row::Range::AtLeast(_) => {
                    continue;
                }
            };
            read = read.saturating_add(listed.terms().len());
            if let Some(derived) = self.with(
                problem,
                boxes,
                (listed.terms(), value),
                least,
                (&mut seen, stamp),
            ) {
                caps.extend(derived);
            }
        }

        (caps, u64::try_from(read).unwrap_or(u64::MAX))
    }

    fn with(
        &self,
        problem: &problem::MipProblem,
        boxes: &impl Fn(column::Id) -> Option<(i128, i128)>,
        (terms, value): (&[(column::Id, i64)], i64),
        least: i128,
        (seen, stamp): (&mut [usize], usize),
    ) -> Option<Vec<(column::Id, i128)>> {
        let (shared, entry) = terms
            .iter()
            .map(|(column, entry)| (self.cost(*column), i128::from(*entry)))
            .find(|(cost, entry)| *cost != 0 && *entry != 0)?;
        for (column, _) in terms {
            let mark = seen.get_mut(column.slot())?;
            if *mark == stamp {
                return None;
            }
            *mark = stamp;
        }
        // scale * line + times * row, with scale above zero, has no entry on the shared column.
        let divisor = Line::gcd(shared.unsigned_abs(), entry.unsigned_abs()).max(1);
        let divisor = i128::try_from(divisor).ok()?;
        let (scale, times) = match entry > 0 {
            true => (entry / divisor, -(shared / divisor)),
            false => (-(entry / divisor), shared / divisor),
        };
        let joined = |column: column::Id, entry: i64| {
            scale
                .checked_mul(self.cost(column))?
                .checked_add(times.checked_mul(i128::from(entry))?)
        };
        let moved = terms.iter().try_fold(0_i128, |moved, (column, entry)| {
            let range = boxes(*column)?;
            let before = Line::low(scale.checked_mul(self.cost(*column))?, range)?;
            let after = Line::low(joined(*column, *entry)?, range)?;

            moved.checked_add(after.checked_sub(before)?)
        })?;
        let least = scale.checked_mul(least)?.checked_add(moved)?;
        let limit = scale
            .checked_mul(self.limit)?
            .checked_add(times.checked_mul(i128::from(value))?)?;

        // The one continuous column of an equality over integer columns, with an entry of one
        // either way, takes only whole values, so its cap rounds as an integer column's does.
        let mut continuous = terms
            .iter()
            .filter(|(column, _)| Line::kind(problem, *column) == column::Integrality::Continuous);
        let whole = match (continuous.next(), continuous.next()) {
            (Some((column, entry)), None) if entry.unsigned_abs() == 1 => Some(*column),
            _ => None,
        };

        Some(
            terms
                .iter()
                .filter_map(|(column, entry)| {
                    let kind = match whole == Some(*column) {
                        true => column::Integrality::Integer,
                        false => Line::kind(problem, *column),
                    };

                    Line::cap(
                        boxes,
                        (*column, kind),
                        joined(*column, *entry)?,
                        (least, limit),
                    )
                })
                .collect(),
        )
    }

    fn cap(
        boxes: &impl Fn(column::Id) -> Option<(i128, i128)>,
        (column, kind): (column::Id, column::Integrality),
        cost: i128,
        (least, limit): (i128, i128),
    ) -> Option<(column::Id, i128)> {
        if cost <= 0 {
            return None;
        }
        let (lower, upper) = boxes(column)?;
        let rest = least.checked_sub(cost.checked_mul(lower)?)?;
        let cap = propagation::Rounding::down(limit.checked_sub(rest)?, cost, kind).max(lower);

        (cap < upper).then_some((column, cap))
    }

    fn kind(problem: &problem::MipProblem, column: column::Id) -> column::Integrality {
        problem
            .columns()
            .get(column)
            .map_or(column::Integrality::Continuous, |listed| {
                listed.integrality()
            })
    }

    fn cost(&self, column: column::Id) -> i128 {
        self.costs.get(column.slot()).copied().unwrap_or(0)
    }

    // A term's least value over its column's box.
    fn low(cost: i128, (lower, upper): (i128, i128)) -> Option<i128> {
        match cost > 0 {
            true => cost.checked_mul(lower),
            false => cost.checked_mul(upper),
        }
    }

    fn gcd(a: u128, b: u128) -> u128 {
        integer::gcd_u128(a, b)
    }
}

#[cfg(test)]
mod tests {
    mod brute {
        use std::sync::Arc;

        use milp_simplex::row;

        use crate::lp::hold as lp_hold;
        use crate::model::level;
        use crate::space::hold;
        use crate::testing::{enumerator, mixed};

        // The program with the level's costs at most the value as a row of its own.
        fn held(drawn: &mixed::Mixed, level: usize, value: i128) -> mixed::Mixed {
            let width = drawn.integers.len() + drawn.continuous.len();
            let mut terms = drawn.objectives.get(level).cloned().unwrap();
            terms.resize(width, 0);
            let mut rows = drawn.rows.clone();
            rows.push((terms, row::Range::AtMost(i64::try_from(value).unwrap())));

            mixed::Mixed {
                rows,
                ..drawn.clone()
            }
        }

        // The program with each cap as a row of its own, the column at most its cap and never below its
        // lower bound, so the boxes an indicator record's row is read over stay as drawn; and how many
        // caps lie below their column's upper bound.
        fn capped(
            drawn: &mixed::Mixed,
            boxes: &[(crate::model::column::Id, i128)],
        ) -> (mixed::Mixed, usize) {
            let width = drawn.integers.len() + drawn.continuous.len();
            let own: Vec<(i64, i64)> = drawn
                .integers
                .iter()
                .chain(&drawn.continuous)
                .copied()
                .collect();
            let caps: Vec<(usize, i64)> = boxes
                .iter()
                .map(|(column, cap)| {
                    let (lower, _) = *own.get(column.slot()).unwrap();
                    (
                        column.slot(),
                        i64::try_from((*cap).max(i128::from(lower))).unwrap(),
                    )
                })
                .collect();
            let narrowed = caps
                .iter()
                .filter(|(slot, cap)| *cap < own.get(*slot).unwrap().1)
                .count();
            let rows = drawn
                .rows
                .iter()
                .cloned()
                .chain(caps.iter().map(|(slot, cap)| {
                    let terms = (0..width).map(|place| i64::from(place == *slot)).collect();
                    (terms, row::Range::AtMost(*cap))
                }))
                .collect();

            (
                mixed::Mixed {
                    rows,
                    ..drawn.clone()
                },
                narrowed,
            )
        }

        // Over drawn mixed programs of one to three levels, with and without indicator records, at each
        // level and at every value an assignment takes there, one below the least and one above the
        // most: the integer assignments the exact LP completes within the level's value are the same
        // with the caps on the boxes as without them, each with the same value at every level, under
        // the hold's caps and under the running level's lighter ones, so either keeps every point of the
        // held problem, its best among them. A level with a
        // level row and the last, which has none, both arise; so do holds no assignment meets, caps
        // that narrow a box, and a cap on a continuous column. A level's value is its costs plus a
        // constant, drawn above and below nothing: a hold names the value, and the line it reads is the
        // costs at most the value less the constant, so a constant read with the wrong sign, or not at
        // all, cuts a point off under a constant of one sign or the other.
        #[test]
        fn every_cap_keeps_every_point_of_the_held_problem() {
            let (mut checked, mut narrowing, mut unmet, mut rowless, mut continuous) =
                (0, 0, 0, 0, 0);
            let (mut lighter, mut raised, mut sunk) = (0, 0, 0);
            let programs = (0..500_u64)
                .map(|seed| (seed, mixed::Mixed::draw(seed)))
                .chain((0..250).map(|seed| (seed + 1, mixed::Mixed::indicated(seed))));

            for (seed, drawn) in programs {
                let constants: Vec<i128> = (0..drawn.objectives.len() as u64)
                    .map(|level| {
                        *[0, 3, -4, 11, -1]
                            .get(((seed + level) % 5) as usize)
                            .unwrap()
                    })
                    .collect();
                let Some(problem) = drawn.shifted(&constants) else {
                    continue;
                };
                let Some(all) = enumerator::Enumerator::new(&drawn).completing() else {
                    continue;
                };
                let problem = Arc::new(problem);
                let lowering = lp_hold::Implied::new(Arc::clone(&problem));
                for level in 0..drawn.objectives.len() {
                    let id = level::Id::new(level as u32);
                    let mut values: Vec<i128> = all
                        .iter()
                        .map(|(_, values)| *values.get(level).unwrap())
                        .collect();
                    values.sort();
                    values.dedup();
                    let ends = [
                        values.first().map(|least| least - 1),
                        values.last().map(|most| most + 1),
                    ];
                    let constant = *constants.get(level).unwrap();
                    raised += usize::from(constant > 0);
                    sunk += usize::from(constant < 0);
                    for value in values.iter().copied().chain(ends.into_iter().flatten()) {
                        let hold =
                            hold::HoldLowering::hold(&lowering, id, value + constant).unwrap();
                        let cap = hold::HoldLowering::cap(&lowering, id, value + constant).unwrap();
                        let within = held(&drawn, level, value);
                        // A program a row of which nothing can reach is no program to the enumerator: it has
                        // no point either way.
                        let before = enumerator::Enumerator::new(&within)
                            .completing()
                            .unwrap_or_default();
                        let mut narrowed = 0;
                        for effect in [&hold, &cap] {
                            assert!(effect.ranges().is_empty());
                            let (under, lowered) = capped(&within, effect.boxes());
                            let after = enumerator::Enumerator::new(&under)
                                .completing()
                                .unwrap_or_default();
                            assert_eq!(before, after, "{drawn:?} level {level} value {value}");
                            narrowed += lowered;
                        }
                        lighter += usize::from(cap.boxes() != hold.boxes());
                        checked += 1;
                        narrowing += usize::from(narrowed > 0);
                        unmet += usize::from(before.is_empty());
                        rowless += usize::from(
                            problem
                                .objectives()
                                .level(id)
                                .is_some_and(|l| l.row().is_none()),
                        );
                        continuous += usize::from(
                            hold.boxes()
                                .iter()
                                .any(|(column, _)| column.slot() >= drawn.integers.len()),
                        );
                    }
                }
            }

            assert!(checked > 3_000, "{checked}");
            assert!(narrowing > 500, "{narrowing}");
            assert!(unmet > 300, "{unmet}");
            assert!(rowless > 1_000, "{rowless}");
            assert!(continuous > 20, "{continuous}");
            assert!(lighter > 100, "{lighter}");
            assert!(raised > 200 && sunk > 200, "{raised} {sunk}");
        }
    }

    mod free {
        use std::sync::Arc;

        use milp_simplex::column as engine_column;

        use crate::lp::hold as lp_hold;
        use crate::model::{builder, column, level, problem};
        use crate::space::hold;

        // One level over x on [0, 10] and y on [0, upper], held by no row.
        fn problem(upper: column::Side) -> Arc<problem::MipProblem> {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    engine_column::Bounds::new(0, 10).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .sided(
                    column::Column::sided(
                        column::Side::Finite(0),
                        upper,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let objective = built.objective(vec![(x, 1), (y, 1)]).unwrap();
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

            Arc::new(built.build())
        }

        // The line reads every side as a value, so with a free side it caps nothing and reads nothing,
        // where the same problem boxed has x capped at the value held.
        #[test]
        fn a_problem_with_a_free_side_is_capped_nowhere() {
            let level = level::Id::new(0);
            let boxed = lp_hold::Implied::new(problem(column::Side::Finite(10)));
            let held = hold::HoldLowering::hold(&boxed, level, 5).unwrap();
            assert!(held.boxes().contains(&(column::Id::new(0), 5)));

            let free = lp_hold::Implied::new(problem(column::Side::Free));
            for effect in [
                hold::HoldLowering::hold(&free, level, 5).unwrap(),
                hold::HoldLowering::cap(&free, level, 5).unwrap(),
            ] {
                assert!(effect.boxes().is_empty() && effect.ranges().is_empty());
                assert_eq!(effect.read(), 0);
            }
            assert!(hold::HoldLowering::hold(&free, level::Id::new(3), 5).is_err());
        }
    }

    mod named {
        use std::sync::Arc;

        use milp_simplex::{column as engine_column, row};

        use crate::lp::hold as lp_hold;
        use crate::model::row as core_row;
        use crate::model::{builder, column, level, problem};
        use crate::space::hold;

        type Terms = Vec<(u32, i64)>;

        // A problem of columns in the boxes given, integer but for the slots named, the rows given and
        // one level per objective, each held by a level row when asked.
        fn problem(
            boxes: &[(i64, i64)],
            continuous: &[usize],
            rows: &[(Terms, row::Range)],
            levels: &[(Terms, bool)],
        ) -> Arc<problem::MipProblem> {
            shifted(boxes, continuous, rows, levels, &[])
        }

        // The same, each level's value its costs plus the constant given for it.
        fn shifted(
            boxes: &[(i64, i64)],
            continuous: &[usize],
            rows: &[(Terms, row::Range)],
            levels: &[(Terms, bool)],
            constants: &[i128],
        ) -> Arc<problem::MipProblem> {
            let ids = |terms: &Terms| -> Vec<(column::Id, i64)> {
                terms
                    .iter()
                    .map(|(slot, a)| (column::Id::new(*slot), *a))
                    .collect()
            };
            let mut built = builder::Builder::new();
            for (slot, (lower, upper)) in boxes.iter().enumerate() {
                let kind = match continuous.contains(&slot) {
                    true => column::Integrality::Continuous,
                    false => column::Integrality::Integer,
                };
                built
                    .column(engine_column::Bounds::new(*lower, *upper).unwrap(), kind)
                    .unwrap();
            }
            for (slot, (terms, range)) in rows.iter().enumerate() {
                built
                    .row(
                        ids(terms),
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                    )
                    .unwrap();
            }
            for (place, (terms, rowed)) in levels.iter().enumerate() {
                let objective = built.objective(ids(terms)).unwrap();
                let id = level::Id::new(place as u32);
                let row = rowed.then(|| {
                    built
                        .row(
                            ids(terms),
                            row::Range::AtMost(engine_column::Bounds::LIMIT),
                            core_row::Origin::Level(id),
                        )
                        .unwrap()
                });
                let position = match place + 1 == levels.len() {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                };
                built
                    .level(level::Level::new(
                        objective,
                        constants.get(place).copied().unwrap_or(0),
                        Some(1),
                        level::Rule::Exact,
                        row,
                        position,
                    ))
                    .unwrap();
            }

            Arc::new(built.build())
        }

        fn caps(problem: &Arc<problem::MipProblem>, level: u32, value: i128) -> Vec<(u32, i128)> {
            let lowering = lp_hold::Implied::new(Arc::clone(problem));

            hold::HoldLowering::hold(&lowering, level::Id::new(level), value)
                .unwrap()
                .boxes()
                .iter()
                .map(|(column, cap)| (column.get(), *cap))
                .collect()
        }

        // A floor z over three choices worth 2, 5 and 9, lifted by z − 3·a1 − 7·a2 ≥ 2 (the least
        // value's choice lifts nothing), a second column of the dearest choice, u, that no lifting row
        // holds, and an indicator b of the dearest choice with b − a2 − u ≤ 0. The level costs z and has
        // no row. Held at 5 the floor is capped at 5 and the lifting row closes a2. Its other column u
        // is in no row the floor reaches, so it stays open, and with it b: what no row states is not
        // closed. Held at 1, below the floor's least, the floor stays at its least, 2, and every choice
        // worth more is closed; a choice worth the least stays open.
        #[test]
        fn a_floor_with_no_level_row_closes_what_its_lifting_rows_close() {
            let rows = vec![
                (vec![(0, 1), (2, -3), (3, -7)], row::Range::AtLeast(2)),
                (vec![(5, 1), (3, -1), (4, -1)], row::Range::AtMost(0)),
            ];
            let boxes = [(2, 9), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)];
            let rowless = problem(
                &boxes,
                &[],
                &rows,
                &[(vec![(0, 1)], false), (vec![(1, 1)], false)],
            );

            assert_eq!(caps(&rowless, 0, 5), vec![(0, 5), (3, 0)]);
            assert_eq!(caps(&rowless, 0, 9), vec![]);
            assert_eq!(caps(&rowless, 0, 1), vec![(0, 2), (2, 0), (3, 0)]);

            // With a row that ties the dearest choice's other column to an indicator the lifting row
            // closes, u ≤ a2, the indicator of the choice closes once both its columns have.
            let mut tied = rows.clone();
            tied.push((vec![(4, 1), (3, -1)], row::Range::AtMost(0)));
            let tied = problem(
                &boxes,
                &[],
                &tied,
                &[(vec![(0, 1)], false), (vec![(1, 1)], false)],
            );
            assert_eq!(caps(&tied, 0, 5), vec![(0, 5), (3, 0), (4, 0), (5, 0)]);
        }

        // A total defined as the sum of what three columns spend, t − 3·x0 − 5·x1 − 2·x2 = 0, under a
        // level that costs the same spend twice over, 6·x0 + 10·x1 + 4·x2, with a level row. Held at 21
        // each column is capped by the level row alone, and the total by no single row: the defining
        // row over those caps leaves it 3·3 + 5·2 + 2·5 = 29. The two rows together give 2·t ≤ 21, so
        // the total is capped at 10. A level that costs something else leaves the total alone.
        #[test]
        fn a_column_an_equality_defines_over_the_levels_columns_is_capped_by_the_two_rows_together()
        {
            let rows = vec![(
                vec![(3, 1), (0, -3), (1, -5), (2, -2)],
                row::Range::Equal(0),
            )];
            let boxes = [(0, 9), (0, 9), (0, 9), (0, 200)];
            let spend = vec![(0, 6), (1, 10), (2, 4)];
            let held = problem(
                &boxes,
                &[],
                &rows,
                &[(spend.clone(), true), (vec![(3, 1)], false)],
            );

            assert_eq!(caps(&held, 0, 21), vec![(0, 3), (1, 2), (2, 5), (3, 10)]);
            // The last level has no level row: held, or capped while it runs, its costs alone give the
            // same.
            let last = problem(&boxes, &[], &rows, &[(vec![(3, 1)], true), (spend, false)]);
            assert_eq!(caps(&last, 1, 21), vec![(0, 3), (1, 2), (2, 5), (3, 10)]);
            let running = lp_hold::Implied::new(Arc::clone(&last));
            let capped = hold::HoldLowering::cap(&running, level::Id::new(1), 21).unwrap();
            assert_eq!(
                capped.boxes(),
                hold::HoldLowering::hold(&running, level::Id::new(1), 21)
                    .unwrap()
                    .boxes()
            );
            // The first level costs the total itself: its row caps the total and, through the defining
            // row, each column.
            assert_eq!(caps(&last, 0, 10), vec![(0, 3), (1, 2), (2, 5), (3, 10)]);
            // A continuous total defined by whole columns takes whole values, so its cap rounds down as
            // an integer column's does; a continuous column no such row defines rounds outwards, here a
            // total with an entry of two, t ≤ 21 / 4 read as at most 6.
            let spend = vec![(0, 6), (1, 10), (2, 4)];
            let whole = problem(
                &boxes,
                &[3],
                &rows,
                &[(spend.clone(), true), (vec![(3, 1)], false)],
            );
            assert_eq!(caps(&whole, 0, 21), vec![(0, 3), (1, 2), (2, 5), (3, 10)]);
            let halves = vec![(
                vec![(3, 2), (0, -3), (1, -5), (2, -2)],
                row::Range::Equal(0),
            )];
            let outward = problem(
                &boxes,
                &[3],
                &halves,
                &[(spend, true), (vec![(3, 1)], false)],
            );
            assert_eq!(caps(&outward, 0, 21), vec![(0, 3), (1, 2), (2, 5), (3, 6)]);
        }

        // A level's value is its costs plus its constant, and a hold names the value: the line read is
        // the costs at most the value less the constant. With a level row, costs 6·x0 + 10·x1 + 4·x2
        // and a constant of 4, a hold at 25 reads as one at 21 without it does; with a constant of −4,
        // a hold at 17 does. With no level row, a floor z held at 8 under a constant of 3 is capped at
        // 5 and closes what a floor at 5 closes, and under a constant of −3 a hold at 2 does the same.
        #[test]
        fn a_levels_constant_comes_off_the_value_before_the_line_is_read() {
            let rows = vec![(
                vec![(3, 1), (0, -3), (1, -5), (2, -2)],
                row::Range::Equal(0),
            )];
            let boxes = [(0, 9), (0, 9), (0, 9), (0, 200)];
            let levels = [(vec![(0, 6), (1, 10), (2, 4)], true), (vec![(3, 1)], false)];
            let plain = caps(&problem(&boxes, &[], &rows, &levels), 0, 21);
            assert_eq!(plain, vec![(0, 3), (1, 2), (2, 5), (3, 10)]);
            for (constant, value) in [(4, 25), (-4, 17)] {
                let moved = shifted(&boxes, &[], &rows, &levels, &[constant, 0]);
                assert_eq!(caps(&moved, 0, value), plain, "{constant}");
                let running = lp_hold::Implied::new(Arc::clone(&moved));
                let capped = hold::HoldLowering::cap(&running, level::Id::new(0), value).unwrap();
                assert_eq!(
                    capped
                        .boxes()
                        .iter()
                        .map(|(column, cap)| (column.get(), *cap))
                        .collect::<Vec<_>>(),
                    plain,
                    "{constant}"
                );
            }

            let rows = vec![(vec![(0, 1), (2, -3), (3, -7)], row::Range::AtLeast(2))];
            let boxes = [(2, 9), (0, 1), (0, 1), (0, 1)];
            let levels = [(vec![(0, 1)], false), (vec![(1, 1)], false)];
            assert_eq!(
                caps(&problem(&boxes, &[], &rows, &levels), 0, 5),
                vec![(0, 5), (3, 0)]
            );
            for (constant, value) in [(3, 8), (-3, 2)] {
                let moved = shifted(&boxes, &[], &rows, &levels, &[constant, 0]);
                assert_eq!(caps(&moved, 0, value), vec![(0, 5), (3, 0)], "{constant}");
            }
        }

        // The same value asked again is handed back with no entries read; another value is read anew.
        // A level held below anything its row can reach, so that no point is left, still gives caps no
        // lower than a column's lower bound; and a level that is not the problem's is refused.
        #[test]
        fn a_repeat_reads_nothing_and_an_unmet_hold_stays_within_the_boxes() {
            let rows = vec![(vec![(0, 1), (1, 1)], row::Range::AtLeast(3))];
            let boxes = [(1, 4), (0, 4)];
            let held = problem(
                &boxes,
                &[],
                &rows,
                &[(vec![(0, 2), (1, 3)], true), (vec![(0, 1)], false)],
            );
            let lowering = lp_hold::Implied::new(Arc::clone(&held));
            let level = level::Id::new(0);

            let first = hold::HoldLowering::hold(&lowering, level, 9).unwrap();
            assert!(first.read() > 0);
            let again = hold::HoldLowering::hold(&lowering, level, 9).unwrap();
            assert_eq!(again.read(), 0);
            assert_eq!(again.boxes(), first.boxes());
            // The cap is a reading of its own, kept apart from the hold's.
            let capped = hold::HoldLowering::cap(&lowering, level, 9).unwrap();
            assert!(capped.read() > 0);
            assert_eq!(
                hold::HoldLowering::cap(&lowering, level, 9).unwrap().read(),
                0
            );
            assert_eq!(
                hold::HoldLowering::hold(&lowering, level, 9)
                    .unwrap()
                    .read(),
                0
            );
            let other = hold::HoldLowering::hold(&lowering, level, 8).unwrap();
            assert!(other.read() > 0);

            // A hold reads the problem's rows, which costs more entries than the line alone, as the
            // level's cap while it runs is read.
            assert!(first.read() > capped.read());
            let last = level::Id::new(1);
            let settled = hold::HoldLowering::hold(&lowering, last, 2).unwrap();
            let lined = hold::HoldLowering::cap(&lowering, last, 2).unwrap();
            assert!(settled.read() > lined.read() && lined.read() > 0);
            // Held at 2 the last level's column is capped at 2, and the row that asks for three of the
            // two columns is read; nothing it gives is an upper cap.
            assert_eq!(settled.boxes(), lined.boxes());
            assert_eq!(settled.boxes(), &[(column::Id::new(0), 2)]);

            let unmet = hold::HoldLowering::hold(&lowering, level, 3).unwrap();
            for (column, cap) in unmet.boxes() {
                let lower = held.columns().get(*column).unwrap().bounds().lower();
                assert!(*cap >= i128::from(lower));
            }
            assert!(hold::HoldLowering::hold(&lowering, level::Id::new(7), 3).is_err());
            assert_eq!(
                hold::HoldLowering::support(&lowering, level),
                (Vec::new(), Vec::new())
            );
        }
    }
}
