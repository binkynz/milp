//! Domain adapter mapping acceptors, hold lowerings, cut bases, and spaces across presolve.

use std::borrow::Cow;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{job, work};
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::boxes;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, row};
use milp_core::presolve::postsolve;
use milp_core::space::{self, acceptor, change, hold, lazy, point, solution};

/// Wraps a caller's domain `A` through a [`postsolve::Postsolve`] reduction map.
///
/// Uncrushes candidate points on acceptance, maps hold effects and fixings across kept columns,
/// delegates cut bases directly, and crushes ranks into reduced tie coordinates.
#[derive(Clone, Debug)]
pub struct Crushed<A> {
    inner: A,
    postsolve: Arc<postsolve::Postsolve>,
}

impl<A> Crushed<A> {
    /// Wraps `inner` with `postsolve`.
    pub fn new(inner: A, postsolve: Arc<postsolve::Postsolve>) -> Crushed<A> {
        Crushed { inner, postsolve }
    }

    /// Returns a reference to the wrapped domain.
    pub fn inner(&self) -> &A {
        &self.inner
    }

    /// Unwraps and returns the inner domain.
    pub fn into_inner(self) -> A {
        self.inner
    }

    /// Returns the shared [`postsolve::Postsolve`] map.
    pub fn postsolve(&self) -> &Arc<postsolve::Postsolve> {
        &self.postsolve
    }

    fn effect(&self, effect: hold::Effect) -> Result<hold::Effect, invariant::Error> {
        if self.postsolve.is_identity() {
            return Ok(effect);
        }
        let at = || invariant::Error::new(&"member::crushed::effect");
        // A cap on a column held at one value changes nothing there; a cap on a column of a
        // merged run is no box on the run's total, so omitting it only loses tightening.
        let boxes = effect
            .boxes()
            .iter()
            .filter_map(|(column, upper)| match self.postsolve.status(*column) {
                Some(postsolve::Fate::Kept(kept)) if self.postsolve.stands(kept) => None,
                Some(postsolve::Fate::Kept(kept)) => Some(Ok((kept, *upper))),
                Some(
                    postsolve::Fate::Fixed { .. }
                    | postsolve::Fate::Merged { .. }
                    | postsolve::Fate::Substituted(_),
                ) => None,
                None => Some(Err(at())),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ranges = effect
            .ranges()
            .iter()
            .map(|(listed, upper)| match self.postsolve.row(*listed) {
                Some(postsolve::RowFate::Kept { row, constant }) => {
                    Ok((row, upper.checked_sub(constant).ok_or_else(at)?))
                }
                Some(postsolve::RowFate::Removed | postsolve::RowFate::Joined { .. }) | None => {
                    Err(at())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(hold::Effect::counted(boxes, ranges, effect.read()))
    }
}

impl<A: acceptor::Acceptor> acceptor::Acceptor for Crushed<A> {
    type Witness = A::Witness;

    fn accept(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        let original = self.postsolve.uncrush(point);

        self.inner.accept(&original, meter)
    }

    fn accept_paced(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        let original = self.postsolve.uncrush(point);

        self.inner.accept_paced(&original, meter, pace)
    }

    fn accept_source(
        &self,
        point: &point::Point,
        source: lazy::Source,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        let original = self.postsolve.uncrush(point);

        self.inner.accept_source(&original, source, meter, pace)
    }

    fn rank(&self, witness: &A::Witness) -> solution::Rank {
        match self.postsolve.is_identity() {
            true => self.inner.rank(witness),
            false => self.postsolve.crush_rank(&self.inner.rank(witness)),
        }
    }
}

impl<A: hold::HoldLowering> hold::HoldLowering for Crushed<A> {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.effect(self.inner.hold(level, value)?)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.effect(self.inner.cap(level, value)?)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        let (columns, rows) = self.inner.support(level);
        if self.postsolve.is_identity() {
            return (columns, rows);
        }

        (
            columns
                .into_iter()
                .filter_map(|column| match self.postsolve.status(column)? {
                    postsolve::Fate::Kept(kept) => Some(kept),
                    postsolve::Fate::Fixed { .. }
                    | postsolve::Fate::Merged { .. }
                    | postsolve::Fate::Substituted(_) => None,
                })
                .collect(),
            rows.into_iter()
                .filter_map(|listed| match self.postsolve.row(listed)? {
                    postsolve::RowFate::Kept { row, .. } => Some(row),
                    postsolve::RowFate::Removed | postsolve::RowFate::Joined { .. } => None,
                })
                .collect(),
        )
    }
}

impl<A: base::BaseSource> base::BaseSource for Crushed<A> {
    fn bases(
        &self,
        purpose: base::BasePurpose,
        problem: &problem::MipProblem,
        slots: &slots::Slots,
        boxes: &boxes::Boxes,
        out: &mut Vec<base::BaseRecipe>,
        meter: &mut work::Meter,
    ) {
        self.inner.bases(purpose, problem, slots, boxes, out, meter);
    }

    fn reading(&self) -> base::Reading {
        self.inner.reading()
    }
}

// Presolve maps every feasible point when `keeps_every_point` holds; reductions that dominated or
// merged columns keep only an optimum, so no fixing leaves them while incoming fixings apply to
// every kept column standing for itself alone.
impl<A> space::Space for Crushed<A> {
    fn outward(&self, change: change::Change) -> Option<change::Change> {
        if !self.postsolve.keeps_every_point() {
            return None;
        }
        let column = self.postsolve.original(change.column())?;

        Some(change::Change::new(column, change.side(), change.value()))
    }

    fn inward(&self, change: change::Change) -> Option<change::Change> {
        match self.postsolve.status(change.column())? {
            postsolve::Fate::Kept(kept) if self.postsolve.stands(kept) => None,
            postsolve::Fate::Kept(kept) => {
                Some(change::Change::new(kept, change.side(), change.value()))
            }
            postsolve::Fate::Fixed { .. }
            | postsolve::Fate::Merged { .. }
            | postsolve::Fate::Substituted(_) => None,
        }
    }

    fn point_outward(&self, point: point::Relaxed) -> point::Relaxed {
        self.postsolve.uncrush_relaxed(point)
    }

    fn exact_outward(&self, point: point::Point) -> Option<point::Point> {
        self.postsolve.try_uncrush(&point).map(Cow::into_owned)
    }

    fn exact_inward(&self, point: point::Point) -> Option<point::Point> {
        self.postsolve.crush(point)
    }
}
