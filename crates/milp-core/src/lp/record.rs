//! Thread-local chunk bound and proof recording hook (feature `testing` only).

use std::cell::RefCell;

use milp_simplex::{bound, exact};

use crate::cut;
use crate::lp::{self, objective, row};
use crate::model::level;
use crate::space::validity;

thread_local! {
    static RAISED: RefCell<Option<Vec<Option<Raised>>>> = const { RefCell::new(None) };
    static PROVED: RefCell<Option<Vec<Option<validity::Validity>>>> = const { RefCell::new(None) };
}

/// Thread-local recording hook capturing raised root chunk bounds and proof validities.
pub struct Record;

impl Record {
    /// Starts recording raised bounds and proof validities on the current thread.
    pub fn start() {
        RAISED.with(|raised| *raised.borrow_mut() = Some(Vec::new()));
        PROVED.with(|proved| *proved.borrow_mut() = Some(Vec::new()));
    }

    /// Stops recording and returns all raised chunk bounds captured since [`Record::start`].
    pub fn take() -> Vec<Option<Raised>> {
        RAISED.with(|raised| raised.borrow_mut().take().unwrap_or(Vec::new()))
    }

    /// Stops recording and returns all proof validities captured since [`Record::start`].
    pub fn proofs() -> Vec<Option<validity::Validity>> {
        PROVED.with(|proved| proved.borrow_mut().take().unwrap_or(Vec::new()))
    }

    /// Appends one proof validity to the active thread-local log, if recording.
    pub fn proved(validity: Option<validity::Validity>) {
        PROVED.with(|proved| {
            if let Some(list) = proved.borrow_mut().as_mut() {
                list.push(validity);
            }
        });
    }

    /// Appends a snapshot of a raised chunk bound to the active thread-local log, if recording.
    pub fn raised(lp: &lp::NodeLp, objective: &objective::Objective, bound: Option<&bound::Safe>) {
        let recording = RAISED.with(|raised| raised.borrow().is_some());
        if !recording {
            return;
        }
        let kept = bound.and_then(|bound| Raised::new(lp, objective, bound));

        RAISED.with(|raised| {
            if let Some(list) = raised.borrow_mut().as_mut() {
                list.push(kept);
            }
        });
    }
}

/// Row identity in a recorded proof, stable across engine rebuilds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Named {
    /// Row originating from the problem.
    Problem(crate::model::row::Id),
    /// Cut row from the global cut pool.
    Pool(cut::PoolRef),
    /// Cut row from the level's local cut store.
    Local(cut::LocalRef),
}

/// One dyadic row multiplier recorded in [`Raised`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    /// Stable identity of the row.
    pub row: Named,
    /// Dyadic numerator.
    pub numerator: i64,
    /// Power-of-two denominator exponent.
    pub exponent: i16,
}

/// One row snapshot recorded in [`Raised`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedRow {
    /// Stable identity of the row.
    pub name: Named,
    /// `(column_slot, coefficient)` terms of the row.
    pub terms: Vec<(usize, i64)>,
    /// `(lower, upper)` row logical bounds in the engine when the chunk stopped.
    pub range: (i64, i64),
}

/// Snapshot of a dual bound raised by a cut-short root chunk, together with all rows, boxes,
/// objective terms, and dyadic multipliers needed to recompute it independently.
#[derive(Clone, Debug)]
pub struct Raised {
    level: level::Id,
    value: exact::Value,
    grid: Option<i128>,
    validity: validity::Validity,
    multipliers: Vec<Multiplier>,
    rows: Vec<RecordedRow>,
    columns: Vec<(i64, i64)>,
    objective: Vec<(usize, i64)>,
    offset: i128,
    width: Option<i128>,
}

impl Raised {
    /// Captures a complete proof snapshot from `lp` for `objective` and `bound`.
    pub fn new(
        lp: &lp::NodeLp,
        objective: &objective::Objective,
        bound: &bound::Safe,
    ) -> Option<Raised> {
        let engine = lp.engine();
        let formulation = lp.formulation();
        let range = |target| {
            engine
                .bounds(target)
                .map(|bounds| (bounds.lower(), bounds.upper()))
        };
        let names: Vec<(milp_simplex::row::Id, Named)> = formulation
            .rows()
            .iter()
            .map(|listed| {
                let name = match listed.origin() {
                    row::Origin::Problem(id) => Named::Problem(id),
                    row::Origin::Cut => match lp
                        .records()
                        .find(|(_, held)| lp.current(*held).ok() == Some(listed.id()))
                        .map(|(at, _)| at)?
                    {
                        cut::RowRef::Pool(at) => Named::Pool(at),
                        cut::RowRef::Local(at) => Named::Local(at),
                        cut::RowRef::Conflict(_) => return None,
                    },
                };

                Some((listed.id(), name))
            })
            .collect::<Option<Vec<_>>>()?;
        let name = |id: milp_simplex::row::Id| {
            names
                .iter()
                .find(|(listed, _)| *listed == id)
                .map(|(_, name)| *name)
        };
        let (binding, multipliers) = engine.multipliers().filter(|(binding, _)| {
            *binding == bound.binding() && engine.confirm(*binding).is_ok()
        })?;
        let validity = lp.proved(binding, multipliers).ok()?;
        let multipliers = multipliers
            .iter()
            .map(|(listed, multiplier)| {
                Some(Multiplier {
                    row: name(*listed)?,
                    numerator: multiplier.numerator(),
                    exponent: multiplier.exponent(),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let rows = formulation
            .rows()
            .iter()
            .map(|listed| {
                Some(RecordedRow {
                    name: name(listed.id())?,
                    terms: listed
                        .terms()
                        .iter()
                        .map(|(id, value)| (id.slot(), *value))
                        .collect(),
                    range: range(bound::Target::Row(listed.id()))?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let columns = formulation
            .map()
            .columns()
            .map(|(id, _)| range(bound::Target::Column(id.column())))
            .collect::<Option<Vec<_>>>()?;
        let objective_terms = engine
            .model()
            .costs(objective.id())?
            .map(|(column, cost)| (column.get() as usize, cost))
            .collect();

        Some(Raised {
            level: objective.level(),
            value: bound.value(),
            grid: objective.bound(bound).and_then(|bound| bound.integral()),
            validity,
            multipliers,
            rows,
            columns,
            objective: objective_terms,
            offset: objective.offset(),
            width: objective.grid(),
        })
    }

    /// Returns the level whose bound was raised.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns the raw exact dual value reported by the engine.
    pub fn value(&self) -> exact::Value {
        self.value
    }

    /// Returns the bound rounded up onto the level's grid, if integral.
    pub fn grid(&self) -> Option<i128> {
        self.grid
    }

    /// Returns the joined validity of the rows referenced by the proof multipliers.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Returns the recorded dyadic row multipliers.
    pub fn multipliers(&self) -> &[Multiplier] {
        &self.multipliers
    }

    /// Returns all active rows and their bounds at the moment the chunk stopped.
    pub fn rows(&self) -> &[RecordedRow] {
        &self.rows
    }

    /// Returns all column `(lower, upper)` bounds at the moment the chunk stopped.
    pub fn columns(&self) -> &[(i64, i64)] {
        &self.columns
    }

    /// Returns the `(column_slot, cost)` objective terms.
    pub fn objective(&self) -> &[(usize, i64)] {
        &self.objective
    }

    /// Returns the level objective's constant offset.
    pub fn offset(&self) -> i128 {
        self.offset
    }

    /// Returns the level's declared objective grid step, if any.
    pub fn width(&self) -> Option<i128> {
        self.width
    }
}
