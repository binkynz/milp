//! Bound-flipping dual ratio test with Harris tolerances and largest-pivot group selection. Admit pivots by tolerance, treat a leftover slope within rounding as zero without weakening certificate retries, and switch to the textbook ratio test after the second cleanup round to break shift-and-flip loops.
//!
//! Stops on dual unboundedness and hands the ray to the exact Farkas check; a leftover slope within rounding enters from the strongest passed group; entering choice picks largest pivot within a group with ties to the smaller variable.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::ops::Range;

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::acceptance::recovery;
use crate::dual::iteration::pivot;
use crate::sparse::scattered;
use crate::{policy, session};
use crate::{scale, slot, state};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FlipWindow(u8);

impl FlipWindow {
    const BURST: FlipWindow = FlipWindow(8);

    fn is_active(self) -> bool {
        self.0 > 0
    }

    fn tick(&mut self) {
        self.0 = self.0.saturating_sub(1);
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Ratio {
    breakpoints: breakpoint::Breakpoints,
    flips: Vec<slot::Var>,
    group: Vec<slot::Var>,
    // Σ |α_rj|·(u_j − l_j) over the entries below the pivot tolerance that the step would also
    // drive to a breakpoint.
    hidden: f64,
    // The dual objective's gain over the last step chosen, Σ (t_g − t_{g−1})·slope_g up to it.
    gain: f64,
    // Remaining pivots in a burst where BFRT flips were recently seen; seeds Pass-1 window.
    flip_window: FlipWindow,
    tally: Tally,
}

// The leaving row and stepping parameters for one dual ratio test.
#[cfg(test)]
pub(crate) struct Request<'a> {
    pub(crate) row: &'a scattered::Scattered<slot::Var>,
    pub(crate) direction: f64,
    pub(crate) slope: f64,
    pub(crate) limits: Limits,
}

// The stepping parameters for one dual ratio test whose pivot row is passed separately.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub(crate) direction: f64,
    pub(crate) slope: f64,
    pub(crate) limits: Limits,
}

impl Ratio {
    pub(crate) fn flips(&self) -> &[slot::Var] {
        &self.flips
    }

    pub(crate) fn group(&self) -> &[slot::Var] {
        &self.group
    }

    // Measured, and read by the work account's guard, which only steers the weights' kind.
    pub(crate) fn gain(&self) -> f64 {
        self.gain
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> u64 {
        std::mem::take(&mut self.tally.work)
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.tally.drain_into(diagnostics);
    }

    // Bound-flipping ratio test with Harris tolerances. Every candidate is boxed, so passing its
    // breakpoint flips it to its other bound and lowers the dual objective's slope by
    // |α_rj|·(u_j − l_j); the step stops in the group where the slope turns, and within that
    // group the largest |α_rj| that may enter does. When none of that group may, the step stops
    // short at the passed group with the largest such |α_rj|: a shorter step still raises the
    // dual objective and leaves every passed breakpoint flipped. A slope still positive after
    // every breakpoint means the dual is unbounded along ρ_r: a ray, and nothing flips. Entries
    // below the pivot tolerance are no candidates, yet the exact certificate counts them, so a
    // slope they could absorb is no ray either; nor is one no larger than rounding. Such a slope
    // with no passed group that may enter blocks the row when every passed candidate is tabu,
    // and with none passed asks for a smaller pivot tolerance.
    // An excluded variable still flips and still lowers the slope,
    // since stepping past its breakpoint without flipping it would leave it dual infeasible; it
    // only may not enter.
    #[cfg(test)]
    pub(crate) fn choose(
        &mut self,
        request: Request<'_>,
        state: &state::State,
        scaling: &scale::Scaling,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> Result<Choice, session::InvariantError> {
        let params = Params {
            direction: request.direction,
            slope: request.slope,
            limits: request.limits,
        };
        let scan = self.breakpoints.collect_bounded(
            request.row,
            state,
            params.direction,
            params.limits,
        )?;
        self.finish_choose(request.row, scan, params, state, scaling, excluded)
    }

    // Same ratio test, fusing dense row tidying with Group-1 collection when `row` is untidy.
    pub(crate) fn choose_mut(
        &mut self,
        row: &mut scattered::Scattered<slot::Var>,
        params: Params,
        state: &state::State,
        scaling: &scale::Scaling,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> Result<Choice, session::InvariantError> {
        let window_slope =
            (self.flip_window.is_active() && row.values().len() >= 4096).then_some(params.slope);
        let scan = self.breakpoints.collect_bounded_mut(
            row,
            state,
            params.direction,
            params.limits,
            window_slope,
        )?;
        let choice = self.finish_choose(row, scan, params, state, scaling, excluded)?;
        if !self.flips.is_empty() {
            self.flip_window = FlipWindow::BURST;
        } else {
            self.flip_window.tick();
        }
        Ok(choice)
    }

    fn finish_choose(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        scan: breakpoint::Scan,
        params: Params,
        state: &state::State,
        scaling: &scale::Scaling,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> Result<Choice, session::InvariantError> {
        self.flips.clear();
        self.group.clear();
        self.gain = 0.0;
        self.hidden = scan.hidden;
        self.tally.tested(row.count(), scan.eligible);

        let choice = match scan.mode {
            breakpoint::ScanMode::FirstGroup => {
                let group = 0..self.breakpoints.candidates().len();
                if !group.is_empty() {
                    match self.breakpoints.cross(group.clone(), params.slope) {
                        breakpoint::Crossing::Turns => {
                            let members = self
                                .breakpoints
                                .candidates()
                                .get(group.clone())
                                .unwrap_or_default();
                            if members
                                .iter()
                                .any(|candidate| candidate.absorbs(scaling, params.slope))
                            {
                                self.tally.widely();
                            }
                            self.turn(group, None, &excluded)
                        }
                        breakpoint::Crossing::Passes { drop } => {
                            let pass2 = self.breakpoints.collect_windowed(
                                row,
                                state,
                                params.direction,
                                params.limits,
                                params.slope - drop,
                            )?;
                            self.hidden = pass2.hidden;
                            match pass2.mode {
                                breakpoint::ScanMode::TwoBucket { inner, outer } => {
                                    let initial = WalkCursor::start(params.slope);
                                    match self.walk_within(
                                        initial,
                                        inner,
                                        scaling,
                                        params.limits,
                                        &excluded,
                                    ) {
                                        WalkWithin::Found(found) => found,
                                        WalkWithin::Exhausted(cursor) => {
                                            self.breakpoints.merge_overflow();
                                            match self.walk_within(
                                                cursor,
                                                outer,
                                                scaling,
                                                params.limits,
                                                &excluded,
                                            ) {
                                                WalkWithin::Found(found) => found,
                                                WalkWithin::Exhausted(cursor2) => self
                                                    .finish_window_fallback(
                                                        (row, state, scaling),
                                                        (params, outer),
                                                        cursor2,
                                                        &excluded,
                                                    )?,
                                            }
                                        }
                                    }
                                }
                                breakpoint::ScanMode::Window(limit) => {
                                    let initial = WalkCursor::start(params.slope);
                                    match self.walk_within(
                                        initial,
                                        limit,
                                        scaling,
                                        params.limits,
                                        &excluded,
                                    ) {
                                        WalkWithin::Found(found) => found,
                                        WalkWithin::Exhausted(cursor) => self
                                            .finish_window_fallback(
                                                (row, state, scaling),
                                                (params, limit),
                                                cursor,
                                                &excluded,
                                            )?,
                                    }
                                }
                                _ => self.walk(scaling, params.slope, params.limits, excluded),
                            }
                        }
                    }
                } else {
                    self.hidden =
                        self.breakpoints
                            .collect(row, state, params.direction, params.limits)?;
                    self.walk(scaling, params.slope, params.limits, excluded)
                }
            }
            breakpoint::ScanMode::Window(limit) => {
                let initial = WalkCursor::start(params.slope);
                match self.walk_within(initial, limit, scaling, params.limits, &excluded) {
                    WalkWithin::Found(found) => found,
                    WalkWithin::Exhausted(cursor) => self.finish_window_fallback(
                        (row, state, scaling),
                        (params, limit),
                        cursor,
                        &excluded,
                    )?,
                }
            }
            _ => self.walk(scaling, params.slope, params.limits, excluded),
        };
        self.gain = match choice {
            Choice::Enter { step, .. } => self.gained(params.slope, step),
            _ => 0.0,
        };
        Ok(choice)
    }

    fn finish_window_fallback(
        &mut self,
        (row, state, scaling): (
            &scattered::Scattered<slot::Var>,
            &state::State,
            &scale::Scaling,
        ),
        (params, limit): (Params, f64),
        cursor: WalkCursor,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Result<Choice, session::InvariantError> {
        self.breakpoints
            .collect_above(row, state, params.direction, params.limits, limit)?;
        Ok(self.walk_from(cursor, scaling, params.limits, excluded))
    }

    fn walk_within(
        &mut self,
        mut cursor: WalkCursor,
        limit: f64,
        scaling: &scale::Scaling,
        limits: Limits,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> WalkWithin {
        loop {
            let length = match self.breakpoints.next_within(cursor.start, limit) {
                breakpoint::NextWithin::Group(len) => len,
                breakpoint::NextWithin::ExceedsLimit | breakpoint::NextWithin::Done => {
                    return WalkWithin::Exhausted(cursor);
                }
            };
            let group = cursor.start..cursor.start + length;
            let crossing = self.breakpoints.cross(group.clone(), cursor.slope);
            let members = self
                .breakpoints
                .candidates()
                .get(group.clone())
                .unwrap_or_default();

            let breakpoint::Crossing::Passes { drop } = crossing else {
                for _ in 0..cursor.passed_groups {
                    self.tally.passed();
                }
                if members
                    .iter()
                    .any(|candidate| candidate.absorbs(scaling, cursor.slope))
                {
                    self.tally.widely();
                }
                return WalkWithin::Found(self.turn(group, cursor.strongest, excluded));
            };

            let largest = Selection::largest(
                members
                    .iter()
                    .filter(|candidate| !excluded(candidate.var())),
            );
            cursor.strongest = Strongest::keep(cursor.strongest, largest, group, self.flips.len());

            self.flips
                .extend(members.iter().map(breakpoint::Candidate::var));
            cursor.passed_groups = cursor.passed_groups.saturating_add(1);
            cursor.slope -= drop;
            cursor.start += length;
            let _ = limits;
        }
    }

    fn walk(
        &mut self,
        scaling: &scale::Scaling,
        slope: f64,
        limits: Limits,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> Choice {
        self.walk_from(WalkCursor::start(slope), scaling, limits, &excluded)
    }

    fn walk_from(
        &mut self,
        cursor: WalkCursor,
        scaling: &scale::Scaling,
        limits: Limits,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Choice {
        for _ in 0..cursor.passed_groups {
            self.tally.passed();
        }
        let mut slope = cursor.slope;
        let mut start = cursor.start;
        let mut strongest = cursor.strongest;
        while let Some(length) = self.breakpoints.next(start) {
            let group = start..start + length;
            let crossing = self.breakpoints.cross(group.clone(), slope);
            let members = self
                .breakpoints
                .candidates()
                .get(group.clone())
                .unwrap_or_default();

            let breakpoint::Crossing::Passes { drop } = crossing else {
                if members
                    .iter()
                    .any(|candidate| candidate.absorbs(scaling, slope))
                {
                    self.tally.widely();
                }
                return self.turn(group, strongest, excluded);
            };

            let largest = Selection::largest(
                members
                    .iter()
                    .filter(|candidate| !excluded(candidate.var())),
            );
            strongest = Strongest::keep(strongest, largest, group, self.flips.len());

            self.flips
                .extend(members.iter().map(breakpoint::Candidate::var));
            self.tally.passed();
            slope -= drop;
            start += length;
        }

        let rounding = limits.rounding(slope, self.hidden);
        if let Some(strongest) = strongest.filter(|_| rounding) {
            return self.back_to(strongest.group(), strongest.flips(), excluded);
        }

        let passed = !self.flips.is_empty();
        self.flips.clear();
        match (rounding, passed) {
            (true, true) => Choice::Blocked,
            (true, false) if self.hidden > 0.0 => Choice::Hidden,
            _ => Choice::Ray,
        }
    }

    // The dual objective's gain along the step: each flipped breakpoint, in the order the walk
    // passed them, lowers the slope from where it lies, and the step itself ends the last piece.
    fn gained(&self, slope: f64, step: f64) -> f64 {
        let mut slope = slope;
        let mut at = 0.0_f64;
        let mut gain = 0.0;
        let flipped = self
            .breakpoints
            .candidates()
            .get(..self.flips.len())
            .unwrap_or_default();
        for candidate in flipped {
            let next = candidate.step().max(at);
            gain += (next - at) * slope;
            slope -= candidate.lowering();
            at = next;
        }
        gain + (step.max(at) - at) * slope
    }

    // The slope turns in `group`: its chosen member that may enter does, or failing one the
    // strongest passed group's.
    fn turn(
        &mut self,
        group: Range<usize>,
        strongest: Option<Strongest>,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Choice {
        let members = self
            .breakpoints
            .candidates()
            .get(group.clone())
            .unwrap_or_default();
        let largest = Selection::largest(
            members
                .iter()
                .filter(|candidate| !excluded(candidate.var())),
        );
        let (group, flips) = match strongest {
            Some(strongest) if largest == 0.0 => (strongest.group(), strongest.flips()),
            _ => (group, self.flips.len()),
        };
        self.back_to(group, flips, excluded)
    }

    // Stops at the group, flipping only the groups before it.
    fn back_to(
        &mut self,
        group: Range<usize>,
        flips: usize,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Choice {
        self.flips.truncate(flips);
        self.enter(group, excluded)
    }

    fn enter(&mut self, group: Range<usize>, excluded: &impl Fn(slot::Var) -> bool) -> Choice {
        let group = self.breakpoints.candidates().get(group).unwrap_or_default();
        let Some(&chosen) = Selection::chosen(group, excluded) else {
            self.flips.clear();
            return Choice::Blocked;
        };
        let tie = if group.iter().any(|candidate| {
            candidate.var() != chosen.var()
                && !excluded(candidate.var())
                && candidate.alpha().abs() == chosen.alpha().abs()
        }) {
            pivot::Tie::Tied
        } else {
            pivot::Tie::Alone
        };
        self.tally.entered(chosen.alpha().abs(), tie);

        self.group
            .extend(group.iter().map(breakpoint::Candidate::var));
        Choice::Enter {
            var: chosen.var(),
            alpha: chosen.alpha(),
            step: chosen.step(),
        }
    }
}

// What the ratio test lets enter, and what it does once every breakpoint is passed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Limits {
    pivot: f64,
    dual: f64,
    // A slope left after every breakpoint up to this is rounding, not a ray.
    rounding: f64,
    beyond: Beyond,
}

impl Limits {
    // A row priced again after its ray failed certification keeps the pivot tolerance: an
    // entry below it is rounding noise, and pivoting on one is what the tolerance prevents.
    pub(crate) fn of(
        attempt: recovery::Attempt,
        pivot: f64,
        feasibility: &policy::Feasibility,
        relaxation: Relaxation,
    ) -> Limits {
        let beyond = match attempt {
            recovery::Attempt::First => Beyond::Ray,
            recovery::Attempt::Retry => Beyond::Strongest,
        };

        Limits {
            pivot,
            dual: match relaxation {
                Relaxation::Harris => feasibility.dual,
                Relaxation::Textbook => 0.0,
            },
            rounding: feasibility.primal,
            beyond,
        }
    }

    // Whether a pivot-row entry is large enough to enter.
    pub(crate) fn admits(&self, alpha: f64) -> bool {
        alpha.abs() >= self.pivot
    }

    #[inline]
    pub(crate) fn pivot(&self) -> f64 {
        self.pivot
    }

    pub(crate) fn dual(&self) -> f64 {
        self.dual
    }

    // Whether the slope left after every breakpoint is rounding rather than a ray: no more than
    // the primal tolerance plus what the entries too small to enter would absorb, or anything at
    // all once the row's ray has failed its certificate.
    fn rounding(&self, slope: f64, hidden: f64) -> bool {
        match self.beyond {
            Beyond::Ray => slope <= self.rounding + hidden,
            Beyond::Strongest => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Choice {
    Enter {
        var: slot::Var,
        alpha: f64,
        step: f64,
    },
    Ray,
    // No member of the turning group, nor of any group before it, may enter.
    Blocked,
    // Every breakpoint is passed and only entries too small to enter could absorb the slope
    // left: no ray, but nothing to pivot on under the current pivot tolerance either.
    Hidden,
}

// Whether the ratio test passes breakpoints within the dual feasibility tolerance, shifting the
// costs that are then a little dual infeasible, or takes every breakpoint as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Relaxation {
    // The bound-flipping test with the Harris relaxation: a wider choice of pivots, paid for
    // by cost shifts that acceptance drops.
    Harris,
    // No relaxation. A solve uses it once restoring its costs twice was followed by flips that
    // broke primal feasibility: where many parallel boxed columns tie at zero cost, every pass
    // back under Harris makes a fresh set of shifts whose removal flips them again, and the
    // rounds do not converge.
    Textbook,
}

// What the ratio test does when the slope is still positive after every breakpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Beyond {
    // The dual is unbounded along ρ_r, unless the slope left is no more than rounding: then
    // passing every breakpoint would leave the row within its feasibility tolerance.
    Ray,
    // The ray already failed its certificate, so whatever slope is left is rounding.
    Strongest,
}

// Which member of a breakpoint group enters: of those that may, the largest |α_rj|, ties to the
// smaller variable.
struct Selection;

impl Selection {
    fn chosen<'c>(
        group: &'c [breakpoint::Candidate],
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Option<&'c breakpoint::Candidate> {
        group
            .iter()
            .filter(|candidate| !excluded(candidate.var()))
            .fold(None, |best, candidate| match best {
                Some(best) if best.stronger(candidate) => Some(best),
                _ => Some(candidate),
            })
    }

    // The largest |α_rj| of the members given.
    fn largest<'c>(members: impl Iterator<Item = &'c breakpoint::Candidate>) -> f64 {
        members.fold(0.0, |largest: f64, candidate| {
            largest.max(candidate.alpha().abs())
        })
    }
}

// The passed group holding the largest |α_rj| that may enter: that |α_rj|, the group's
// candidates, and how many flips came before it.
#[derive(Clone, Debug, PartialEq)]
struct Strongest {
    strength: f64,
    group: Range<usize>,
    flips: usize,
}

impl Strongest {
    // `current` gives way to the group when its |α_rj| is larger; no group without one that
    // may enter is ever the strongest.
    fn keep(
        current: Option<Strongest>,
        strength: f64,
        group: Range<usize>,
        flips: usize,
    ) -> Option<Strongest> {
        let floor = current.as_ref().map_or(0.0, |current| current.strength);
        if strength > floor {
            return Some(Strongest {
                strength,
                group,
                flips,
            });
        }
        current
    }

    fn group(&self) -> Range<usize> {
        self.group.clone()
    }

    // The flips made before the group, which a step stopping there keeps.
    fn flips(&self) -> usize {
        self.flips
    }
}

struct WalkCursor {
    start: usize,
    slope: f64,
    passed_groups: u32,
    strongest: Option<Strongest>,
}

impl WalkCursor {
    fn start(slope: f64) -> WalkCursor {
        WalkCursor {
            start: 0,
            slope,
            passed_groups: 0,
            strongest: None,
        }
    }
}

enum WalkWithin {
    Found(Choice),
    Exhausted(WalkCursor),
}

// What the ratio tests measured about themselves since they were last taken: their work, the
// groups they stepped past, walks a wide box ended, ties on |α_rj| and each pivot's |α_rq|.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    work: u64,
    tests: u64,
    groups: u64,
    wide: u64,
    ties: u64,
    alpha: counter::Histogram,
}

impl Tally {
    fn tested(&mut self, entries: usize, candidates: usize) {
        let work = entries.saturating_add(candidates);
        self.work = self
            .work
            .saturating_add(u64::try_from(work).unwrap_or(u64::MAX));
        self.tests = self.tests.saturating_add(1);
    }

    fn passed(&mut self) {
        self.groups = self.groups.saturating_add(1);
    }

    fn widely(&mut self) {
        self.wide = self.wide.saturating_add(1);
    }

    fn entered(&mut self, alpha: f64, tie: pivot::Tie) {
        self.alpha.record(alpha);
        self.ties = self.ties.saturating_add(tie.count());
    }

    fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        let tally = std::mem::take(self);
        let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
        add(&mut diagnostics.algebra.chuzc, tally.work);
        add(&mut diagnostics.search.ratio_tests, tally.tests);
        add(&mut diagnostics.search.groups_passed, tally.groups);
        add(&mut diagnostics.search.wide_box_walks, tally.wide);
        add(&mut diagnostics.search.chuzc_ties, tally.ties);
        diagnostics.trace.alpha.absorb(&tally.alpha);
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::breakpoint;
    use crate::dual::acceptance::recovery;
    use crate::dual::ratio;
    use crate::index::Key as _;
    use crate::model::{builder, fixture, row};
    use crate::policy;
    use crate::sparse::scattered;
    use crate::{scale, slot, state};

    // Any scaling serves: it only says whether a candidate's box is wide, which both walks ask alike.
    fn scaling() -> scale::Scaling {
        let mut builder = builder::Builder::new();
        let column = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(fixture::terms([(column, 1)]), fixture::between(0, 1))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
        scale::Scaling::new(&builder.build())
    }

    fn limits(retry: bool) -> ratio::Limits {
        let feasibility = policy::Feasibility {
            primal: policy::Feasibility::default().primal,
            dual: policy::DUAL_FEASIBILITY,
        };
        let attempt = if retry {
            recovery::Attempt::Retry
        } else {
            recovery::Attempt::First
        };
        ratio::Limits::of(attempt, 1e-9, &feasibility, ratio::Relaxation::Harris)
    }

    // Breakpoints with many ties, zeros of both signs, widths up to infinite boxes and pivots of
    // every size, in no order.
    fn candidates() -> impl Strategy<Value = Vec<breakpoint::Candidate>> {
        proptest::collection::vec(
            (
                prop_oneof![
                    Just(0.0),
                    Just(-0.0),
                    (0_u32..4).prop_map(f64::from),
                    0.0..4.0
                ],
                prop_oneof![Just(1.0), Just(-1.0), 0.5..4.0, -4.0..-1e-6, Just(1e-300)],
                prop_oneof![
                    8 => Just(1.0),
                    8 => 0.1..8.0,
                    4 => Just(3.0e15),
                    1 => Just(1e30),
                    1 => Just(f64::INFINITY)
                ],
            ),
            0..300,
        )
        .prop_flat_map(|entries| {
            let len = entries.len();
            (
                Just(entries),
                Just((0..len as u32).collect::<Vec<u32>>()).prop_shuffle(),
            )
        })
        .prop_map(|(entries, vars)| {
            entries
                .into_iter()
                .zip(vars)
                .map(|((step, directed, width), var)| {
                    breakpoint::Candidate::new(
                        slot::Var::from_slot(var),
                        directed,
                        directed,
                        (step * directed, 1.0),
                        policy::DUAL_FEASIBILITY,
                        width,
                    )
                })
                .collect()
        })
    }

    // A slope near the sum of some of the drops, so turns land on group edges and within rounding of
    // them, or any slope at all.
    fn slope_for(
        candidates: &[breakpoint::Candidate],
        picks: &[bool],
        nudge: i32,
        any: f64,
    ) -> f64 {
        if picks.is_empty() {
            return any;
        }
        let sum: f64 = candidates
            .iter()
            .zip(picks.iter().cycle())
            .filter(|(_, pick)| **pick)
            .map(|(candidate, _)| candidate.lowering())
            .sum();
        sum * (1.0 + f64::from(nudge) * f64::EPSILON)
    }

    fn walked(
        candidates: &[breakpoint::Candidate],
        eager: breakpoint::EagerSort,
        (slope, hidden, retry): (f64, f64, bool),
        excluded: u32,
    ) -> (ratio::Ratio, ratio::Choice) {
        let mut ratio = ratio::Ratio {
            breakpoints: breakpoint::Breakpoints::of(candidates.to_vec(), eager),
            hidden,
            ..ratio::Ratio::default()
        };
        let excluded = |var: slot::Var| excluded != 0 && var.slot() % excluded as usize == 1;
        let choice = ratio.walk(&scaling(), slope, limits(retry), excluded);
        ratio.gain = match choice {
            ratio::Choice::Enter { step, .. } => ratio.gained(slope, step),
            _ => 0.0,
        };
        (ratio, choice)
    }

    proptest! {
        #[test]
        fn the_deferred_sort_walks_as_the_sorted_one(
            candidates in candidates(),
            picks in proptest::collection::vec(any::<bool>(), 0..12),
            nudge in -8_i32..8,
            any in prop_oneof![0.0..1e3, Just(f64::INFINITY), Just(0.0)],
            hidden in prop_oneof![Just(0.0), 0.0..1.0],
            retry in any::<bool>(),
            excluded in 0_u32..5,
        ) {
            let slope = slope_for(&candidates, &picks, nudge, any);
            let given = (slope, hidden, retry);
            let (deferred, choice) =
                walked(&candidates, breakpoint::EagerSort::Deferred, given, excluded);
            let (sorted, expected) =
                walked(&candidates, breakpoint::EagerSort::Eager, given, excluded);

            prop_assert_eq!(choice, expected);
            prop_assert_eq!(deferred.flips(), sorted.flips());
            prop_assert_eq!(deferred.gain().to_bits(), sorted.gain().to_bits());
            prop_assert_eq!(deferred.tally, sorted.tally);
            let mut group = deferred.group().to_vec();
            let mut expected_group = sorted.group().to_vec();
            group.sort_unstable();
            expected_group.sort_unstable();
            prop_assert_eq!(group, expected_group);
        }
    }

    // One group, every breakpoint at zero, with drops whose sum rounds differently in pass order and
    // in variable order, and a slope at either sum or one step beside it: where the order decides the
    // turn, the deferred walk must sum in order as the sorted one does.
    fn one_group() -> impl Strategy<Value = (Vec<breakpoint::Candidate>, f64)> {
        proptest::collection::vec(
            prop_oneof![
                4 => Just(1.0),
                4 => Just(0.1),
                4 => Just(3.0e15),
                8 => 1e-3..1e3,
                1 => Just(f64::INFINITY)
            ],
            2..24,
        )
        .prop_flat_map(|widths| {
            let len = widths.len();
            (
                Just(widths),
                Just((0..len as u32).collect::<Vec<u32>>()).prop_shuffle(),
                0_usize..6,
            )
        })
        .prop_map(|(widths, vars, at)| {
            let candidates: Vec<_> = widths
                .into_iter()
                .zip(vars)
                .map(|(width, var)| {
                    breakpoint::Candidate::new(
                        slot::Var::from_slot(var),
                        1.0,
                        1.0,
                        (0.0, 1.0),
                        policy::DUAL_FEASIBILITY,
                        width,
                    )
                })
                .collect();
            let lying: f64 = candidates.iter().map(breakpoint::Candidate::lowering).sum();
            let mut ordered = candidates.clone();
            ordered.sort_unstable_by(breakpoint::Candidate::order);
            let sorted: f64 = ordered.iter().map(breakpoint::Candidate::lowering).sum();
            let slope = match at {
                0 => lying,
                1 => sorted,
                2 => lying.next_up(),
                3 => lying.next_down(),
                4 => sorted.next_up(),
                _ => sorted.next_down(),
            };
            (candidates, slope)
        })
    }

    proptest! {
        #[test]
        fn a_turn_within_rounding_of_the_drop_waits_for_the_order(
            (candidates, slope) in one_group(),
            retry in any::<bool>(),
        ) {
            let given = (slope, 0.0, retry);
            let (deferred, choice) = walked(&candidates, breakpoint::EagerSort::Deferred, given, 0);
            let (sorted, expected) = walked(&candidates, breakpoint::EagerSort::Eager, given, 0);

            prop_assert_eq!(choice, expected);
            prop_assert_eq!(deferred.flips(), sorted.flips());
            prop_assert_eq!(deferred.gain().to_bits(), sorted.gain().to_bits());
            prop_assert_eq!(deferred.tally, sorted.tally);
        }
    }

    #[test]
    fn flip_window_fallback_retains_flips_and_matches_full_walk_bit_for_bit() {
        let cols = 4_096_u32;
        let mut build = builder::Builder::new();
        let vars: Vec<_> = (0..cols)
            .map(|_| build.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        let terms = fixture::terms(vars.iter().map(|&col| (col, 1)));
        build.row(terms, row::Range::AtMost(1)).unwrap();
        let obj_terms = fixture::terms(
            vars.iter()
                .enumerate()
                .map(|(i, &col)| (col, i64::try_from(i + 1).unwrap())),
        );
        let (build, _) = build.objective(obj_terms).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        for (i, &col) in vars.iter().enumerate() {
            // Strictly increasing positive breakpoints at lower bound so prefix flips precede the pivot.
            st.set_reduced(slot::Var::from(col), (i + 1) as f64)
                .unwrap();
        }

        let build_row = || {
            let mut vec = scattered::Scattered::new(scaling.structurals() + scaling.rows());
            for &col in &vars {
                vec.add(slot::Var::from(col), 1.0, scattered::Mode::Sparse)
                    .unwrap();
            }
            vec.tidy();
            vec
        };

        let mut row_seed = build_row();
        let mut r_win = ratio::Ratio::default();
        let _ = r_win
            .choose_mut(
                &mut row_seed,
                ratio::Params {
                    direction: 1.0,
                    slope: 2.5,
                    limits: limits(false),
                },
                &st,
                &scaling,
                |_| false,
            )
            .unwrap();
        assert!(r_win.flip_window.is_active());

        let mut r_full = r_win.clone();
        r_full.flip_window = ratio::FlipWindow(0);
        let mut row_win = build_row();
        let mut row_full = build_row();
        let params = ratio::Params {
            direction: 1.0,
            slope: 250.0,
            limits: limits(false),
        };

        let choice_win = r_win
            .choose_mut(&mut row_win, params, &st, &scaling, |_| false)
            .unwrap();
        let choice_full = r_full
            .choose_mut(&mut row_full, params, &st, &scaling, |_| false)
            .unwrap();

        assert!(r_win.flips().len() > 200);
        assert_eq!(choice_win, choice_full);
        assert_eq!(r_win.flips(), r_full.flips());
        assert_eq!(r_win.group(), r_full.group());
        assert_eq!(r_win.gain().to_bits(), r_full.gain().to_bits());
        assert_eq!(r_win.tally, r_full.tally);
    }
}

/// Breakpoint groups of the bound-flipping ratio test.
///
/// Passes, then one sort after enough passes, giving identical groups in breakpoint-then-variable order (Koberstein §8.2.3 argues against a heap); each group is ordered by sorting one packed integer key per candidate (the step's total-order bits, the variable, its place) rather than the candidates; the group the slope turns in is left unsorted where its drop, summed as it lies, is farther from the slope than a rounding bound on any order's sum (twice 2γ/(1 − γ) of the sum), so the turn is the sorted order's; hidden mass of sub-tolerance entries collected for the ray decision.
///
/// # References
///
/// - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
/// - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.
mod breakpoint {
    use std::cmp::Ordering;
    use std::ops::Range;

    use crate::index::Key as _;
    use crate::policy;
    use crate::{scale, slot};

    // The largest count·ε for which `Breakpoints::clear_of` takes γ_{count−1} as (count − 1)·ε/2.
    const CLEAR_COUNT_SHARE: f64 = 1.0 / 1_048_576.0;

    // The ratio test's candidates, handed out a breakpoint group at a time. A group is every
    // candidate left whose breakpoint is no later than the lowest Harris-relaxed breakpoint left,
    // or the earliest one if none is. Most rows turn within a group or two, so the groups are found
    // by passes over what is left; a row that needs many passes sorts the rest once instead. Each
    // group the slope passes ends up in place, in breakpoint then variable order, so both ways give
    // the same groups in the same order. The group the slope turns in is put in order only where its
    // order could decide the turn.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub(crate) struct Breakpoints {
        pub(super) candidates: Vec<Candidate>,
        overflow: Vec<Candidate>,
        reach: Vec<f64>,
        cursor: PassCursor,
        scratch: ArrangeScratch,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct PassCursor {
        passes: u32,
        sorting: Sorting,
        // The group a pass handed out and left as it lies, until it is crossed.
        loose: Option<Range<usize>>,
        // Puts every group in order as its pass hands it out, the walk the deferred one is held to.
        #[cfg(test)]
        eager: EagerSort,
    }

    #[cfg(test)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum EagerSort {
        #[default]
        Deferred,
        Eager,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    struct ArrangeScratch {
        // Scratch for `arrange`, empty between calls.
        keys: Vec<u128>,
        arranged: Vec<Candidate>,
    }

    // Result of a bounded ratio-test scan over the pivot row.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Scan {
        pub(crate) hidden: f64,
        pub(crate) eligible: usize,
        pub(crate) mode: ScanMode,
    }

    // Whether `candidates` holds every eligible candidate in the row, only Group 1, or
    // candidates within a sampled step window `limit`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum ScanMode {
        Complete,
        FirstGroup,
        Window(f64),
        TwoBucket { inner: f64, outer: f64 },
    }

    pub(crate) enum NextWithin {
        Done,
        ExceedsLimit,
        Group(usize),
    }

    impl Breakpoints {
        pub(crate) fn candidates(&self) -> &[Candidate] {
            &self.candidates
        }

        // The length of the group that starts at `start`, None once every candidate is in one.
        pub(crate) fn next(&mut self, start: usize) -> Option<usize> {
            if start >= self.candidates.len() {
                return None;
            }
            if self.cursor.sorting == Sorting::Scanning
                && self.cursor.passes >= policy::BFRT_PASSES_BEFORE_SORT
            {
                self.settle();
                self.sort(start);
            }

            Some(match self.cursor.sorting {
                Sorting::Scanning => self.pass(start),
                Sorting::Sorted { from } => self.walk(start, from),
            })
        }

        // Next group only when `min_relaxed <= limit` so skipped candidates `> limit` cannot enter.
        pub(crate) fn next_within(&mut self, start: usize, limit: f64) -> NextWithin {
            if start >= self.candidates.len() {
                return NextWithin::Done;
            }
            if self.cursor.sorting == Sorting::Scanning
                && self.cursor.passes >= policy::BFRT_PASSES_BEFORE_SORT
            {
                self.settle();
                self.sort(start);
            }
            match self.cursor.sorting {
                Sorting::Scanning => {
                    self.settle();
                    let remaining = self.candidates.get(start..).unwrap_or_default();
                    let reach = remaining.iter().fold(f64::INFINITY, |lowest, candidate| {
                        lowest.min(candidate.relaxed())
                    });
                    if reach > limit || reach.is_nan() {
                        return NextWithin::ExceedsLimit;
                    }
                    NextWithin::Group(self.pass(start))
                }
                Sorting::Sorted { from } => {
                    let reach = self
                        .reach
                        .get(start - from)
                        .copied()
                        .unwrap_or(f64::INFINITY);
                    if reach > limit || reach.is_nan() {
                        return NextWithin::ExceedsLimit;
                    }
                    NextWithin::Group(self.walk(start, from))
                }
            }
        }

        #[cfg(test)]
        pub(crate) fn of(candidates: Vec<Candidate>, eager: EagerSort) -> Breakpoints {
            Breakpoints {
                candidates,
                cursor: PassCursor {
                    eager,
                    ..PassCursor::default()
                },
                ..Breakpoints::default()
            }
        }

        // Whether the slope turns in `group`, the group handed out last, or passes it, and by how
        // much. The turn compares the slope with the group's drop, a sum whose rounding depends on
        // its order, so a group a pass left as it lies has its drop summed as it lies first: where
        // that sum is farther from the slope than the two orders' sums can differ, the order cannot
        // change the turn, and a group the slope turns in is left as it lies, which no later step
        // reads in order. Otherwise, and for every group the slope passes, whose order the flips and
        // the gain keep, the group is put in order and its drop summed in that order.
        pub(crate) fn cross(&mut self, group: Range<usize>, slope: f64) -> Crossing {
            if self.cursor.loose.as_ref() == Some(&group) {
                let members = self.candidates.get(group.clone()).unwrap_or_default();
                let drop: f64 = members.iter().map(Candidate::lowering).sum();
                if Breakpoints::clear_of(slope, drop, members.len()) && slope - drop <= 0.0 {
                    return Crossing::Turns;
                }
            }
            self.settle();

            let members = self.candidates.get(group).unwrap_or_default();
            let drop: f64 = members.iter().map(Candidate::lowering).sum();
            if slope - drop <= 0.0 {
                Crossing::Turns
            } else {
                Crossing::Passes { drop }
            }
        }

        pub(crate) fn merge_overflow(&mut self) {
            if !self.overflow.is_empty() {
                self.candidates.append(&mut self.overflow);
            }
            self.prepare_tail();
        }

        pub(super) fn prepare_tail(&mut self) {
            self.cursor.passes = 0;
            self.cursor.sorting = Sorting::Scanning;
            self.cursor.loose = None;
            self.reach.clear();
        }

        pub(super) fn partition_overflow(&mut self, inner_thresh: f64) {
            self.overflow.clear();
            let mut idx = 0;
            while idx < self.candidates.len() {
                let keep = self
                    .candidates
                    .get(idx)
                    .is_some_and(|c| c.step() <= inner_thresh);
                if keep {
                    idx += 1;
                } else {
                    self.overflow.push(self.candidates.swap_remove(idx));
                }
            }
        }

        pub(super) fn clear(&mut self) {
            self.candidates.clear();
            self.overflow.clear();
            self.reach.clear();
            self.cursor.passes = 0;
            self.cursor.sorting = Sorting::Scanning;
            self.cursor.loose = None;
        }

        pub(super) fn set_loose(&mut self, range: Range<usize>) {
            self.cursor.loose = Some(range);
        }

        fn pass(&mut self, start: usize) -> usize {
            self.settle();
            self.cursor.passes += 1;
            let remaining = self.candidates.get_mut(start..).unwrap_or_default();
            let reach = remaining.iter().fold(f64::INFINITY, |lowest, candidate| {
                lowest.min(candidate.relaxed())
            });

            let cutoff = reach.max(0.0);
            let mut length = 0;
            for at in 0..remaining.len() {
                if remaining
                    .get(at)
                    .is_some_and(|candidate| candidate.step() <= cutoff)
                {
                    if length != at {
                        remaining.swap(length, at);
                    }
                    length += 1;
                }
            }
            if length == 0 {
                let earliest = (0..remaining.len())
                    .min_by(|&a, &b| {
                        let (a, b) = (remaining.get(a), remaining.get(b));
                        a.zip(b).map_or(Ordering::Equal, |(a, b)| a.order(b))
                    })
                    .unwrap_or(0);
                remaining.swap(0, earliest);
                length = 1;
            }

            self.cursor.loose = Some(start..start + length);
            #[cfg(test)]
            if self.cursor.eager == EagerSort::Eager {
                self.settle();
            }
            length
        }

        // Whether `slope` is farther from `drop`, a sum of `count` non-negative terms, than a sum of
        // the same terms in any other order can lie from it. Each order's sum lies within
        // γ_{count−1}·S of the exact sum S, so the two lie within 2γ/(1 − γ)·`drop` of each other,
        // about count·ε·`drop`; the margin is twice that, which also covers the rounding of the margin
        // and of the difference. A margin that is not normal, terms or a slope that are not finite, or
        // a count so large that γ is no longer near (count − 1)·ε/2, decide nothing.
        fn clear_of(slope: f64, drop: f64, count: usize) -> bool {
            let count = count as f64;
            if !(slope.is_finite() && drop.is_finite()) || count * f64::EPSILON > CLEAR_COUNT_SHARE
            {
                return false;
            }
            let margin = 2.0 * count * f64::EPSILON * drop;
            margin.is_normal() && (slope - drop).abs() > margin
        }

        // Puts the group a pass left as it lies in order.
        fn settle(&mut self) {
            if let Some(group) = self.cursor.loose.take() {
                self.arrange(group.start, group.end);
            }
        }

        fn walk(&self, start: usize, from: usize) -> usize {
            let reach = self
                .reach
                .get(start - from)
                .copied()
                .unwrap_or(f64::INFINITY);

            self.candidates
                .get(start..)
                .unwrap_or_default()
                .iter()
                .take_while(|candidate| candidate.step() <= reach.max(0.0))
                .count()
                .max(1)
        }

        // Sorts what is left and the lowest relaxed breakpoint from each on.
        fn sort(&mut self, start: usize) {
            self.arrange(start, self.candidates.len());
            let remaining = self.candidates.get(start..).unwrap_or_default();

            self.reach.clear();
            self.reach.resize(remaining.len(), f64::INFINITY);
            let mut lowest = f64::INFINITY;
            for (candidate, reach) in remaining.iter().zip(&mut self.reach).rev() {
                lowest = lowest.min(candidate.relaxed());
                *reach = lowest;
            }
            self.cursor.sorting = Sorting::Sorted { from: start };
        }

        // Puts the candidates in `start..end` in breakpoint then variable order. A group can hold
        // tens of thousands of candidates on a long pivot row, so this sorts their packed keys,
        // integers of 16 bytes, and places each candidate once, instead of comparing and moving the
        // candidates themselves. The variable decides every tie, so the order is the comparator's.
        fn arrange(&mut self, start: usize, end: usize) {
            let Some(range) = self.candidates.get(start..end) else {
                return;
            };
            if range.len() < 2 {
                return;
            }
            self.scratch.keys.clear();
            self.scratch.keys.extend(
                (0_u32..)
                    .zip(range)
                    .map(|(at, candidate)| candidate.key(at)),
            );
            self.scratch.keys.sort_unstable();

            self.scratch.arranged.clear();
            self.scratch.arranged.extend(
                self.scratch
                    .keys
                    .iter()
                    .filter_map(|&key| {
                        usize::try_from(key & u128::from(u32::MAX))
                            .ok()
                            .and_then(|slot| range.get(slot))
                    })
                    .copied(),
            );
            if let Some(range) = self.candidates.get_mut(start..end) {
                for (slot, candidate) in range.iter_mut().zip(&self.scratch.arranged) {
                    *slot = *candidate;
                }
            }
            self.scratch.keys.clear();
            self.scratch.arranged.clear();
        }
    }

    // A nonbasic whose reduced cost the dual step drives toward zero: its pivot-row entry, its
    // breakpoint and Harris-relaxed breakpoint, and the box width a flip moves it across.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Candidate {
        pub(super) var: slot::Var,
        pub(super) alpha: f64,
        pub(super) step: f64,
        pub(super) relaxed: f64,
        pub(super) width: f64,
    }

    impl Candidate {
        // `directed` is s·α_rj and `side` +1 at lower, −1 at upper, so d_j / directed ≥ 0 up to
        // the dual tolerance.
        #[cfg(test)]
        pub(crate) fn new(
            var: slot::Var,
            alpha: f64,
            directed: f64,
            (d, side): (f64, f64),
            dual: f64,
            width: f64,
        ) -> Candidate {
            Candidate {
                var,
                alpha,
                step: (d / directed).max(0.0),
                relaxed: (d + side * dual) / directed,
                width,
            }
        }

        pub(crate) fn var(&self) -> slot::Var {
            self.var
        }

        pub(crate) fn alpha(&self) -> f64 {
            self.alpha
        }

        pub(crate) fn step(&self) -> f64 {
            self.step
        }

        // How much passing this breakpoint lowers the slope of the dual objective.
        pub(crate) fn lowering(&self) -> f64 {
            self.alpha.abs() * self.width
        }

        // Whether its box is wider than column scaling leaves alone, in model units, and absorbs what
        // is left of the slope by itself.
        pub(crate) fn absorbs(&self, scaling: &scale::Scaling, slope: f64) -> bool {
            let wide = scale::Scaling::power(policy::COLUMN_SCALE_WIDE);
            let factor = scaling.box_factor(self.var);
            let widened = match scaling.logical(self.var) {
                Some(_) => self.width / factor > wide,
                None => factor < 1.0,
            };
            widened && self.lowering() >= slope
        }

        // The larger |α_rj|, ties to the smaller variable.
        pub(crate) fn stronger(&self, other: &Candidate) -> bool {
            self.alpha.abs() > other.alpha.abs()
                || (self.alpha.abs() == other.alpha.abs() && self.var < other.var)
        }

        // Breakpoint order, ties to the smaller variable.
        pub(super) fn order(&self, other: &Candidate) -> Ordering {
            self.step
                .total_cmp(&other.step)
                .then(self.var.cmp(&other.var))
        }

        fn relaxed(&self) -> f64 {
            self.relaxed
        }

        // Breakpoint order as one integer, for sorting many at once: the step's bits mapped so that
        // integers order as `f64::total_cmp` does, then the variable, which decides every tie as
        // `order` does, then `at`, which only carries the candidate's place along.
        fn key(&self, at: u32) -> u128 {
            let bits = self.step.to_bits();
            let ordered = if bits >> 63 == 1 {
                !bits
            } else {
                bits | (1 << 63)
            };
            let var = u32::try_from(self.var.slot()).unwrap_or(u32::MAX);

            (u128::from(ordered) << 64) | (u128::from(var) << 32) | u128::from(at)
        }
    }

    // How the dual objective's slope fares at a breakpoint group: it turns there, or it passes the
    // group, lowered by the group's drop summed in breakpoint then variable order.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Crossing {
        Turns,
        Passes { drop: f64 },
    }

    // How the ratio test finds its next breakpoint group: by a pass over the candidates left, or,
    // after enough passes, by walking them sorted from where sorting began.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Sorting {
        #[default]
        Scanning,
        Sorted {
            from: usize,
        },
    }

    #[cfg(test)]
    mod tests {
        use std::cmp::Ordering;

        use proptest::prelude::*;

        use crate::dual::acceptance::recovery;
        use crate::dual::ratio;
        use crate::dual::ratio::breakpoint;
        use crate::index::Key as _;
        use crate::model::{builder, fixture};
        use crate::policy;
        use crate::sparse::scattered;
        use crate::state::{self, partition};
        use crate::{scale, slot};

        // breakpoint::Candidates with many equal breakpoints, zeros of both signs among them, in no order.
        fn candidates() -> impl Strategy<Value = Vec<breakpoint::Candidate>> {
            proptest::collection::vec(
                (
                    prop_oneof![
                        Just(0.0),
                        Just(-0.0),
                        (0_u32..5).prop_map(f64::from),
                        -10.0..10.0
                    ],
                    prop_oneof![Just(1.0), Just(-1.0), 0.5..4.0],
                ),
                0..400,
            )
            .prop_flat_map(|entries| {
                let len = entries.len();
                (
                    Just(entries),
                    Just((0..len as u32).collect::<Vec<u32>>()).prop_shuffle(),
                )
            })
            .prop_map(|(entries, vars)| {
                entries
                    .into_iter()
                    .zip(vars)
                    .map(|((d, directed), var)| {
                        breakpoint::Candidate::new(
                            slot::Var::from_slot(var),
                            directed,
                            directed,
                            (d, 1.0),
                            1e-9,
                            1.0,
                        )
                    })
                    .collect()
            })
        }

        proptest! {
            #[test]
            fn arranging_gives_the_comparators_order(
                candidates in candidates(),
                cut in (0_usize..400, 0_usize..400),
            ) {
                let start = cut.0.min(candidates.len());
                let end = cut.1.clamp(start, candidates.len());
                let mut expected = candidates.clone();
                if let Some(range) = expected.get_mut(start..end) {
                    range.sort_unstable_by(breakpoint::Candidate::order);
                }

                let mut breakpoints = breakpoint::Breakpoints {
                    candidates,
                    ..breakpoint::Breakpoints::default()
                };
                breakpoints.arrange(start, end);

                prop_assert_eq!(&breakpoints.candidates, &expected);
                prop_assert!(breakpoints.scratch.keys.is_empty() && breakpoints.scratch.arranged.is_empty());
            }
        }

        fn candidate(step: f64, var: u32) -> breakpoint::Candidate {
            breakpoint::Candidate {
                var: slot::Var::from_slot(var),
                alpha: 1.0,
                step,
                relaxed: step,
                width: 1.0,
            }
        }

        fn step() -> impl Strategy<Value = f64> {
            prop_oneof![
                any::<u64>().prop_map(f64::from_bits),
                prop_oneof![
                    Just(0.0),
                    Just(-0.0),
                    Just(f64::INFINITY),
                    Just(f64::NEG_INFINITY),
                    Just(f64::NAN),
                    Just(-f64::NAN),
                    Just(f64::MIN_POSITIVE),
                    Just(1.0),
                ],
                (0_u32..4).prop_map(f64::from),
            ]
        }

        #[test]
        fn the_key_orders_the_signed_zeros_and_infinities_as_the_comparator_does() {
            let steps = [
                -f64::NAN,
                f64::NEG_INFINITY,
                -1.0,
                -0.0,
                0.0,
                1.0,
                f64::INFINITY,
                f64::NAN,
            ];
            for (a, &first) in steps.iter().enumerate() {
                for (b, &second) in steps.iter().enumerate() {
                    let (x, y) = (candidate(first, 3), candidate(second, 3));
                    assert_eq!(x.key(0).cmp(&y.key(1)), a.cmp(&b).then(Ordering::Less));
                }
            }
        }

        proptest! {
            #[test]
            fn the_key_orders_as_the_comparator(
                first in step(),
                second in step(),
                vars in (0_u32..8, 0_u32..8),
                at in (any::<u32>(), any::<u32>()),
            ) {
                let (x, y) = (candidate(first, vars.0), candidate(second, vars.1));
                let by_key = (x.key(at.0) >> 32).cmp(&(y.key(at.1) >> 32));
                prop_assert_eq!(by_key, x.order(&y));
                prop_assert_eq!(x.key(at.0) as u32, at.0);
            }
        }

        #[test]
        fn dense_and_sparse_collect_produce_identical_candidates_and_hidden() {
            let cols = 140_u32;
            let mut builder = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|slot| {
                    let b = if slot % 11 == 0 {
                        fixture::bounds(2, 2)
                    } else {
                        fixture::bounds(0, i64::from(slot % 5) + 1)
                    };
                    builder.column(b).unwrap()
                })
                .collect();
            builder
                .row(
                    fixture::terms(vars.iter().take(20).map(|&c| (c, 1))),
                    fixture::between(0, 10),
                )
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
                .unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);

            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                let d = f64::from(slot % 7) * 0.25;
                state
                    .set_reduced(var, if slot % 3 == 0 { -d } else { d })
                    .unwrap();
                if slot % 3 == 0 {
                    state
                        .placement()
                        .rest(var, partition::Status::Upper)
                        .unwrap();
                }
            }

            let mut dense_row = scattered::Scattered::new(cols + 1);
            let mut untidied_row = scattered::Scattered::new(cols + 1);
            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                let alpha = match slot % 17 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-16,
                    3 => 1e-10,
                    4 => -1e-10,
                    5 => f64::NAN,
                    6..=9 => 0.75,
                    10..=13 => -1.25,
                    _ => 2.5,
                };
                dense_row.add(var, alpha, scattered::Mode::Sparse).unwrap();
                untidied_row
                    .add(var, alpha, scattered::Mode::Sparse)
                    .unwrap();
            }
            dense_row.tidy();
            assert_eq!(dense_row.pattern(), scattered::Pattern::Tidy);
            assert!(dense_row.keys_slice().len() * 4 >= dense_row.values().len() * 3);
            assert_eq!(untidied_row.pattern(), scattered::Pattern::Dirty);

            let limits = ratio::Limits::of(
                recovery::Attempt::First,
                1e-9,
                &policy::Feasibility {
                    primal: policy::Feasibility::default().primal,
                    dual: policy::DUAL_FEASIBILITY,
                },
                ratio::Relaxation::Harris,
            );

            let mut bp_dense = breakpoint::Breakpoints::default();
            let mut bp_sparse = breakpoint::Breakpoints::default();
            for direction in [-1.0, 1.0] {
                let h_dense = bp_dense
                    .collect(&dense_row, &state, direction, limits)
                    .unwrap();
                let h_sparse = bp_sparse
                    .collect(&untidied_row, &state, direction, limits)
                    .unwrap();
                assert_eq!(h_dense.to_bits(), h_sparse.to_bits());
                assert_eq!(bp_dense.candidates().len(), bp_sparse.candidates().len());
                for (a, b) in bp_dense
                    .candidates()
                    .iter()
                    .zip(bp_sparse.candidates().iter())
                {
                    assert_eq!(a.var(), b.var());
                    assert_eq!(a.alpha().to_bits(), b.alpha().to_bits());
                    assert_eq!(a.step().to_bits(), b.step().to_bits());
                    assert_eq!(a.lowering().to_bits(), b.lowering().to_bits());
                }
            }
        }

        #[test]
        fn collect_bounded_matches_full_collect_for_first_group_and_fallback() {
            let cols = 180_u32;
            let mut builder = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|slot| {
                    let b = if slot % 13 == 0 {
                        fixture::bounds(3, 3)
                    } else {
                        fixture::bounds(0, i64::from(slot % 6) + 1)
                    };
                    builder.column(b).unwrap()
                })
                .collect();
            builder
                .row(
                    fixture::terms(vars.iter().take(24).map(|&c| (c, 1))),
                    fixture::between(0, 12),
                )
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
                .unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);

            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                let d = f64::from(slot % 29) * 0.5;
                state
                    .set_reduced(var, if slot % 4 == 0 { -d } else { d })
                    .unwrap();
                if slot % 4 == 0 {
                    state
                        .placement()
                        .rest(var, partition::Status::Upper)
                        .unwrap();
                }
            }

            let mut dense_row = scattered::Scattered::new(cols + 1);
            let mut sparse_row = scattered::Scattered::new(cols + 1);
            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                let alpha = match slot % 15 {
                    0 => 0.0,
                    1 => 1e-10,
                    2..=7 => 1.5,
                    8..=11 => -2.0,
                    _ => 0.75,
                };
                if alpha != 0.0 {
                    dense_row.add(var, alpha, scattered::Mode::Dense).unwrap();
                    sparse_row.add(var, alpha, scattered::Mode::Sparse).unwrap();
                }
            }
            dense_row.tidy_dense();
            sparse_row.tidy();

            let limits = ratio::Limits::of(
                recovery::Attempt::First,
                1e-9,
                &policy::Feasibility {
                    primal: policy::Feasibility::default().primal,
                    dual: policy::DUAL_FEASIBILITY,
                },
                ratio::Relaxation::Harris,
            );

            let mut bp_bounded = breakpoint::Breakpoints::default();
            let mut bp_full = breakpoint::Breakpoints::default();
            for row in [&dense_row, &sparse_row] {
                for direction in [-1.0, 1.0] {
                    let scan = bp_bounded
                        .collect_bounded(row, &state, direction, limits)
                        .unwrap();
                    let hidden = bp_full.collect(row, &state, direction, limits).unwrap();
                    assert_eq!(scan.hidden.to_bits(), hidden.to_bits());
                    assert_eq!(scan.eligible, bp_full.candidates().len());

                    if scan.mode == breakpoint::ScanMode::FirstGroup {
                        let first_len = bp_full.next(0).unwrap();
                        let mut bounded: Vec<_> = bp_bounded.candidates().to_vec();
                        let mut full: Vec<_> =
                            bp_full.candidates().get(..first_len).unwrap().to_vec();
                        bounded.sort_unstable_by(breakpoint::Candidate::order);
                        full.sort_unstable_by(breakpoint::Candidate::order);
                        assert_eq!(bounded.len(), full.len());
                        for (a, b) in bounded.iter().zip(&full) {
                            assert_eq!(a.var(), b.var());
                            assert_eq!(a.alpha().to_bits(), b.alpha().to_bits());
                            assert_eq!(a.step().to_bits(), b.step().to_bits());
                            assert_eq!(a.lowering().to_bits(), b.lowering().to_bits());
                        }
                    }
                }
            }
        }

        #[test]
        fn collect_bounded_probe_ignores_sub_zero_entries_on_dirty_row() {
            let cols = 96_u32;
            let mut builder = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|_| builder.column(fixture::bounds(0, 10)).unwrap())
                .collect();
            builder
                .row(
                    fixture::terms(vars.iter().take(8).map(|&c| (c, 1))),
                    fixture::between(0, 4),
                )
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
                .unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);

            let mut dirty_row = scattered::Scattered::new(cols + 1);
            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                if slot == 0 {
                    // Sub-ZERO entry with tiny d that probe must ignore just like scan does.
                    state.set_reduced(var, 0.0).unwrap();
                    dirty_row.add_sparse(var, policy::ZERO * 0.1).unwrap();
                } else {
                    state
                        .set_reduced(var, 1.0 + f64::from(slot) * 0.25)
                        .unwrap();
                    dirty_row.add_sparse(var, 1.0).unwrap();
                }
            }
            assert_eq!(dirty_row.pattern(), scattered::Pattern::Dirty);

            // Custom pivot tolerance smaller than `policy::ZERO` so `limits.admits` accepts slot 0.
            let limits = ratio::Limits::of(
                recovery::Attempt::First,
                policy::ZERO * 0.01,
                &policy::Feasibility {
                    primal: policy::Feasibility::default().primal,
                    dual: policy::DUAL_FEASIBILITY,
                },
                ratio::Relaxation::Harris,
            );

            let mut bp_bounded = breakpoint::Breakpoints::default();
            let mut bp_full = breakpoint::Breakpoints::default();
            let scan = bp_bounded
                .collect_bounded(&dirty_row, &state, 1.0, limits)
                .unwrap();
            let hidden = bp_full.collect(&dirty_row, &state, 1.0, limits).unwrap();
            assert_eq!(scan.hidden.to_bits(), hidden.to_bits());
            assert_eq!(scan.eligible, bp_full.candidates().len());
            assert!(!bp_bounded.candidates().is_empty());

            let first_len = bp_full.next(0).unwrap();
            let mut bounded: Vec<_> = bp_bounded.candidates().to_vec();
            let mut full: Vec<_> = bp_full.candidates().get(..first_len).unwrap().to_vec();
            bounded.sort_unstable_by(breakpoint::Candidate::order);
            full.sort_unstable_by(breakpoint::Candidate::order);
            assert_eq!(bounded.len(), full.len());
            for (a, b) in bounded.iter().zip(&full) {
                assert_eq!(a.var(), b.var());
                assert_eq!(a.step().to_bits(), b.step().to_bits());
            }
        }

        #[test]
        fn all_lower_structural_collect_matches_general_path_dense_and_sparse() {
            let cols = 131_u32;
            let mut builder = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|slot| {
                    builder
                        .column(fixture::bounds(0, i64::from(slot % 7) + 2))
                        .unwrap()
                })
                .collect();
            builder
                .row(
                    fixture::terms(vars.iter().take(12).map(|&c| (c, 1))),
                    fixture::between(0, 20),
                )
                .unwrap();
            builder
                .row(
                    fixture::terms(vars.iter().skip(12).take(12).map(|&c| (c, 1))),
                    fixture::between(0, 20),
                )
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
                .unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let mut state = state::State::slack(&model, &scaling);

            // Move logical of row 0 to Upper while keeping every nonbasic structural at Lower.
            let mut unit = scattered::Scattered::new(2);
            unit.add_sparse(slot::Position::from_slot(0), 1.0).unwrap();
            state
                .placement()
                .pivot(
                    slot::Position::from_slot(0),
                    slot::Var::from_slot(0),
                    &unit,
                    partition::Status::Upper,
                )
                .unwrap();
            assert_eq!(state.partition().upper_structurals(), 0);
            assert_eq!(state.domain().fixed_bitmap().1, 0);

            for slot in 0..cols + 2 {
                let var = slot::Var::from_slot(slot);
                let d = if slot == cols {
                    -0.35
                } else {
                    f64::from(slot % 19) * 0.25
                };
                state.set_reduced(var, d).unwrap();
            }

            let mut dense_row = scattered::Scattered::new(cols + 2);
            let mut sparse_row = scattered::Scattered::new((cols + 2) * 8);
            let mut dirty_row = scattered::Scattered::new(cols + 2);
            for slot in 0..cols + 2 {
                let var = slot::Var::from_slot(slot);
                let alpha = match slot % 13 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-10,
                    3 => -1e-10,
                    4..=6 => 1.25,
                    7..=9 => -1.75,
                    _ => 0.5,
                };
                if alpha != 0.0 {
                    dense_row.add(var, alpha, scattered::Mode::Dense).unwrap();
                    sparse_row.add(var, alpha, scattered::Mode::Sparse).unwrap();
                    dirty_row.add(var, alpha, scattered::Mode::Sparse).unwrap();
                }
            }
            dense_row.tidy_dense();
            sparse_row.tidy();
            assert!(dense_row.is_dense_tidy());
            assert!(!sparse_row.is_dense_tidy());
            assert_eq!(dirty_row.pattern(), scattered::Pattern::Dirty);

            let limits = ratio::Limits::of(
                recovery::Attempt::First,
                1e-9,
                &policy::Feasibility {
                    primal: policy::Feasibility::default().primal,
                    dual: policy::DUAL_FEASIBILITY,
                },
                ratio::Relaxation::Harris,
            );

            let mut bp_fast = breakpoint::Breakpoints::default();
            let mut bp_ref = breakpoint::Breakpoints::default();
            for row in [&dense_row, &sparse_row] {
                for direction in [-1.0, 1.0, -2.0, 2.0] {
                    let h_fast = bp_fast.collect(row, &state, direction, limits).unwrap();
                    let h_ref = bp_ref
                        .collect(&dirty_row, &state, direction, limits)
                        .unwrap();
                    assert_eq!(h_fast.to_bits(), h_ref.to_bits());
                    assert_eq!(bp_fast.candidates().len(), bp_ref.candidates().len());
                    for (a, b) in bp_fast.candidates().iter().zip(bp_ref.candidates().iter()) {
                        assert_eq!(a.var(), b.var());
                        assert_eq!(a.alpha().to_bits(), b.alpha().to_bits());
                        assert_eq!(a.step().to_bits(), b.step().to_bits());
                        assert_eq!(a.lowering().to_bits(), b.lowering().to_bits());
                    }

                    let scan = bp_fast
                        .collect_bounded(row, &state, direction, limits)
                        .unwrap();
                    assert_eq!(scan.hidden.to_bits(), h_ref.to_bits());
                    assert_eq!(scan.eligible, bp_ref.candidates().len());
                    if scan.mode == breakpoint::ScanMode::FirstGroup {
                        let first_len = bp_ref.next(0).unwrap();
                        let mut fast: Vec<_> = bp_fast.candidates().to_vec();
                        let mut full: Vec<_> =
                            bp_ref.candidates().get(..first_len).unwrap().to_vec();
                        fast.sort_unstable_by(breakpoint::Candidate::order);
                        full.sort_unstable_by(breakpoint::Candidate::order);
                        assert_eq!(fast.len(), full.len());
                        for (a, b) in fast.iter().zip(&full) {
                            assert_eq!(a.var(), b.var());
                            assert_eq!(a.step().to_bits(), b.step().to_bits());
                        }
                    }
                }
            }

            // NaN in both an 8-lane chunk slot and a remainder slot must propagate identically to `hidden`.
            for nan_slot in [3_u32, cols - 1] {
                let mut dense_nan = dense_row.clone();
                let mut sparse_nan = sparse_row.clone();
                let mut dirty_nan = dirty_row.clone();
                let var = slot::Var::from_slot(nan_slot);
                dense_nan
                    .add(var, f64::NAN, scattered::Mode::Dense)
                    .unwrap();
                sparse_nan
                    .add(var, f64::NAN, scattered::Mode::Sparse)
                    .unwrap();
                dirty_nan
                    .add(var, f64::NAN, scattered::Mode::Sparse)
                    .unwrap();
                dense_nan.tidy_dense();
                sparse_nan.tidy();

                for row in [&dense_nan, &sparse_nan] {
                    for direction in [-1.0, 1.0] {
                        let h_fast = bp_fast.collect(row, &state, direction, limits).unwrap();
                        let h_ref = bp_ref
                            .collect(&dirty_nan, &state, direction, limits)
                            .unwrap();
                        assert!(h_ref.is_nan());
                        assert!(h_fast.is_nan());
                        let scan = bp_fast
                            .collect_bounded(row, &state, direction, limits)
                            .unwrap();
                        assert!(scan.hidden.is_nan());
                    }
                }
            }

            // Fused dense tidy + Group-1 scan (`collect_bounded_mut`) matches `tidy_dense` +
            // `collect_bounded` bit-for-bit on dense dirty rows, sub-tolerance noise, NaN, and sparse
            // fallback.
            let mut fused_row = scattered::Scattered::new(cols);
            for slot in 0..cols {
                let var = slot::Var::from_slot(slot);
                let value = if slot % 19 == 0 {
                    1e-16 // sub-tolerance noise zeroed in place
                } else if slot % 2 == 0 {
                    0.5 + f64::from(slot % 7) * 0.25
                } else {
                    -(0.5 + f64::from(slot % 5) * 0.25)
                };
                fused_row.add(var, value, scattered::Mode::Dense).unwrap();
            }
            for direction in [-1.0, 1.0] {
                let mut row_fused = fused_row.clone();
                let mut row_ref = fused_row.clone();
                row_ref.tidy_dense();
                assert!(row_fused.is_dense_dirty());

                let scan_fused = bp_fast
                    .collect_bounded_mut(&mut row_fused, &state, direction, limits, None)
                    .unwrap();
                let scan_ref = bp_ref
                    .collect_bounded(&row_ref, &state, direction, limits)
                    .unwrap();

                assert_eq!(scan_fused.hidden.to_bits(), scan_ref.hidden.to_bits());
                assert_eq!(scan_fused.eligible, scan_ref.eligible);
                assert_eq!(scan_fused.mode, scan_ref.mode);
                assert_eq!(row_fused.count(), row_ref.count());
                assert_eq!(row_fused.pattern(), scattered::Pattern::Tidy);
                assert_eq!(row_fused.value(slot::Var::from_slot(0)), Some(0.0));
                assert_eq!(bp_fast.candidates().len(), bp_ref.candidates().len());
                for (a, b) in bp_fast.candidates().iter().zip(bp_ref.candidates().iter()) {
                    assert_eq!(a.var(), b.var());
                    assert_eq!(a.alpha().to_bits(), b.alpha().to_bits());
                    assert_eq!(a.step().to_bits(), b.step().to_bits());
                    assert_eq!(a.lowering().to_bits(), b.lowering().to_bits());
                }
            }

            // Sparse-after-cancellation dense dirty row falls back cleanly to tidy_dense.
            let mut sparse_dirty = scattered::Scattered::new(cols);
            sparse_dirty
                .add(slot::Var::from_slot(2), 1.5, scattered::Mode::Dense)
                .unwrap();
            sparse_dirty
                .add(slot::Var::from_slot(5), -2.5, scattered::Mode::Dense)
                .unwrap();
            let scan = bp_fast
                .collect_bounded_mut(&mut sparse_dirty, &state, 1.0, limits, None)
                .unwrap();
            assert_eq!(sparse_dirty.tracking(), scattered::Index::Listed);
            assert_eq!(sparse_dirty.count(), 2);
            assert!(scan.eligible <= 2);
        }

        #[test]
        fn merge_overflow_with_empty_overflow_resets_sorted_state() {
            let count = usize::try_from(policy::BFRT_PASSES_BEFORE_SORT).unwrap() + 4;
            let candidates: Vec<_> = (0..count)
                .map(|idx| candidate((idx + 1) as f64, u32::try_from(idx).unwrap()))
                .collect();
            let mut bp = breakpoint::Breakpoints::of(candidates, breakpoint::EagerSort::Deferred);
            let mut start = 0;
            while let breakpoint::NextWithin::Group(len) = bp.next_within(start, 100.0) {
                start += len;
            }
            assert!(matches!(
                bp.cursor.sorting,
                breakpoint::Sorting::Sorted { .. }
            ));
            assert!(bp.overflow.is_empty());

            bp.merge_overflow();
            assert_eq!(bp.cursor.sorting, breakpoint::Sorting::Scanning);
            assert_eq!(bp.cursor.passes, 0);
            assert!(bp.cursor.loose.is_none());
            assert!(bp.reach.is_empty());
            assert!(matches!(
                bp.next_within(0, 100.0),
                breakpoint::NextWithin::Group(_)
            ));
        }
    }
}

/// Single-pass Group-1 bounded collection for the bound-flipping ratio test.
///
/// Probes evenly spaced row entries to seed a safe relaxed-breakpoint cutoff before scanning, fuses sub-tolerance tidying with the bounded Group-1 scan on dense rows (`ratio/dense.rs`), checks fixed status via a compact bitmap so scaled bounds are loaded only for candidates below the cutoff, and falls back to full collection only when Group 1 passes.
///
/// # References
///
/// - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
/// - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.
mod collect {
    use crate::dual::ratio::{self, breakpoint};
    use crate::index::Key as _;
    use crate::slot;
    use crate::sparse::{bitmap, scattered};
    use crate::state::{self, domain};
    use crate::{policy, session};

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum ThresholdMode {
        Dynamic,
        Fixed,
    }

    pub(super) const SCAN_ALL: u8 = 0;
    pub(super) const SCAN_BOUNDED: u8 = 1;
    pub(super) const SCAN_ABOVE: u8 = 2;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum FilterSkip {
        None,
        SkippedSome,
    }

    #[derive(Clone, Copy)]
    pub(super) struct Filter {
        pub(super) hidden: f64,
        pub(super) eligible: usize,
        pub(super) min_relaxed: f64,
        pub(super) thresh: f64,
        pub(super) skip: FilterSkip,
        pub(super) threshold_mode: ThresholdMode,
    }

    impl Filter {
        fn new() -> Filter {
            Filter {
                hidden: 0.0,
                eligible: 0,
                min_relaxed: f64::INFINITY,
                thresh: f64::INFINITY,
                skip: FilterSkip::None,
                threshold_mode: ThresholdMode::Dynamic,
            }
        }

        #[inline]
        pub(super) fn seed(&mut self, relaxed: f64) {
            if self.threshold_mode == ThresholdMode::Dynamic && relaxed < self.min_relaxed {
                self.min_relaxed = relaxed;
                self.thresh = breakpoint::Breakpoints::threshold(relaxed);
            }
        }
    }

    impl breakpoint::Breakpoints {
        const BOUNDED_MIN_KEYS: usize = 64;
        const MIN_PROBE_SAMPLES: usize = 32;
        const MAX_PROBE_SAMPLES: usize = 256;

        // The nonbasics of the pivot row that the step can drive to a breakpoint. Returns
        // Σ |α_rj|·(u_j − l_j) over the entries below the pivot tolerance that the step would also
        // drive to one.
        pub(crate) fn collect(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
        ) -> Result<f64, session::InvariantError> {
            self.clear();
            let mut filter = Filter::new();
            self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
            Ok(filter.hidden)
        }

        // Appends only the candidates skipped by an earlier `Fixed(threshold(min_relaxed))` scan,
        // keeping previously collected prefixes and flips untouched.
        pub(crate) fn collect_above(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
            min_relaxed: f64,
        ) -> Result<(), session::InvariantError> {
            self.prepare_tail();
            let mut filter = Filter::new();
            filter.min_relaxed = min_relaxed;
            filter.thresh = breakpoint::Breakpoints::threshold(min_relaxed);
            filter.threshold_mode = ThresholdMode::Fixed;
            self.scan::<SCAN_ABOVE>(row, state, (direction, limits), &mut filter)
        }

        // Single-pass scan that skips divisions and pushes for candidates provably beyond the lowest
        // relaxed breakpoint seen so far; when any candidate is skipped, `candidates` holds Group 1.
        #[cfg(test)]
        pub(crate) fn collect_bounded(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
        ) -> Result<breakpoint::Scan, session::InvariantError> {
            self.clear();
            let mut filter = Filter::new();
            let bounded = row.is_dense_tidy()
                || row.keys_slice().len() >= breakpoint::Breakpoints::BOUNDED_MIN_KEYS;
            if bounded {
                breakpoint::Breakpoints::probe(row, state, (direction, limits), &mut filter);
                self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
            } else {
                self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
            }
            Ok(self.finish_bounded(filter))
        }

        // Second-pass bounded scan using a sampled slope-absorbing window cutoff. When any
        // candidate above `limit` is skipped, `ScanMode::Window(window)` records `window` so
        // `walk_within` remains bit-identical to full collection while `threshold(window)`
        // maintains a floating-point safety margin above `window`.
        pub(crate) fn collect_windowed(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
            rem_slope: f64,
        ) -> Result<breakpoint::Scan, session::InvariantError> {
            self.clear();
            let mut filter = Filter::new();
            let (inner, outer) =
                breakpoint::Breakpoints::probe_window(row, state, (direction, limits), rem_slope);
            if outer.is_finite() {
                let limit = breakpoint::Breakpoints::threshold(outer);
                filter.min_relaxed = outer;
                filter.thresh = limit;
                filter.threshold_mode = ThresholdMode::Fixed;
                self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
                let mode = if filter.skip == FilterSkip::None {
                    breakpoint::ScanMode::Complete
                } else if inner.is_finite() && outer > inner {
                    let inner_thresh = breakpoint::Breakpoints::threshold(inner);
                    self.partition_overflow(inner_thresh);
                    breakpoint::ScanMode::TwoBucket { inner, outer }
                } else {
                    breakpoint::ScanMode::Window(outer)
                };
                Ok(breakpoint::Scan {
                    hidden: filter.hidden,
                    eligible: filter.eligible,
                    mode,
                })
            } else {
                self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
                Ok(breakpoint::Scan {
                    hidden: filter.hidden,
                    eligible: filter.eligible,
                    mode: breakpoint::ScanMode::Complete,
                })
            }
        }

        fn probe_window(
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            (direction, limits): (f64, ratio::Limits),
            rem_slope: f64,
        ) -> (f64, f64) {
            const WINDOW_SAMPLES: usize = 192;
            let sides = state.partition().side_slice();
            let scaled = state.domain().scaled_slice();
            let (fixed, fixed_count) = state.domain().fixed_bitmap();
            let reduced = state.price().reduced_slice();
            let row_values = row.values();
            let mut samples = [(0.0_f64, 0.0_f64); WINDOW_SAMPLES];
            let mut n_samples = 0_usize;

            let step = if row.is_dense_tidy() || row.is_dense_dirty() {
                let total = row_values.len();
                let stride = (total / WINDOW_SAMPLES).max(1);
                let tidy = row.pattern() == scattered::Pattern::Tidy;
                let mut slot = 0;
                while let Some(&alpha) = row_values.get(slot) {
                    if alpha != 0.0
                        && (tidy || alpha.abs() >= policy::ZERO)
                        && let Some(&side) = sides.get(slot)
                        && side != 0
                    {
                        let directed = direction * alpha;
                        let side_f = f64::from(side);
                        if side_f * directed > 0.0
                            && limits.admits(alpha)
                            && (fixed_count == 0
                                || !fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)))
                            && let (Some(&d), Some(b), Some(dst)) = (
                                reduced.get(slot),
                                scaled.get(slot),
                                samples.get_mut(n_samples),
                            )
                        {
                            let relaxed = (d + side_f * limits.dual()) / directed;
                            let drop = (b.upper - b.lower) * alpha.abs();
                            *dst = (relaxed, drop);
                            n_samples += 1;
                        }
                    }
                    slot = slot.saturating_add(stride);
                }
                stride as f64
            } else {
                let keys = row.keys_slice();
                let stride = (keys.len() / WINDOW_SAMPLES).max(1);
                let tidy = row.pattern() == scattered::Pattern::Tidy;
                let mut at = 0;
                while let Some(&var) = keys.get(at) {
                    let slot = var.slot();
                    if let (Some(&alpha), Some(&side)) = (row_values.get(slot), sides.get(slot))
                        && (tidy || alpha.abs() >= policy::ZERO)
                        && side != 0
                    {
                        let directed = direction * alpha;
                        let side_f = f64::from(side);
                        if side_f * directed > 0.0
                            && limits.admits(alpha)
                            && (fixed_count == 0
                                || !fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)))
                            && let (Some(&d), Some(b), Some(dst)) = (
                                reduced.get(slot),
                                scaled.get(slot),
                                samples.get_mut(n_samples),
                            )
                        {
                            let relaxed = (d + side_f * limits.dual()) / directed;
                            let drop = (b.upper - b.lower) * alpha.abs();
                            *dst = (relaxed, drop);
                            n_samples += 1;
                        }
                    }
                    at = at.saturating_add(stride);
                }
                stride as f64
            };

            let Some(used) = samples.get_mut(..n_samples) else {
                return (f64::INFINITY, f64::INFINITY);
            };
            if used.len() < 8 {
                return (f64::INFINITY, f64::INFINITY);
            }
            used.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let inner_target = rem_slope * 4.0;
            let outer_target = rem_slope * 12.0;
            let mut inner = f64::INFINITY;
            let mut outer = f64::INFINITY;
            let mut cum = 0.0;
            for &(relaxed, drop) in used.iter() {
                cum += drop * step;
                if !inner.is_finite() && cum >= inner_target {
                    inner = relaxed;
                }
                if cum >= outer_target {
                    outer = relaxed;
                    break;
                }
            }
            (inner, outer)
        }

        // Same bounded scan, fusing dense row tidying with scanning when `row` is untidy dense.
        // When `window_slope` is provided on a large row, seeds the scan directly from a
        // sampled BFRT window so flipping pivots avoid a second full scan.
        pub(crate) fn collect_bounded_mut(
            &mut self,
            row: &mut scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
            window_slope: Option<f64>,
        ) -> Result<breakpoint::Scan, session::InvariantError> {
            self.clear();
            let mut filter = Filter::new();
            if let Some(slope) = window_slope {
                let (window, _) =
                    breakpoint::Breakpoints::probe_window(row, state, (direction, limits), slope);
                if window.is_finite() {
                    filter.min_relaxed = window;
                    filter.thresh = breakpoint::Breakpoints::threshold(window);
                    filter.threshold_mode = ThresholdMode::Fixed;
                }
            }
            if row.is_dense_dirty() {
                if self.try_scan_dense_fused(row, state, (direction, limits), &mut filter)? {
                    return Ok(self.finish_bounded(filter));
                }
                row.tidy_dense();
            }
            let bounded = row.is_dense_tidy()
                || row.keys_slice().len() >= breakpoint::Breakpoints::BOUNDED_MIN_KEYS;
            if bounded {
                if filter.threshold_mode == ThresholdMode::Dynamic {
                    breakpoint::Breakpoints::probe(row, state, (direction, limits), &mut filter);
                }
                self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
            } else {
                self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
            }
            Ok(self.finish_bounded(filter))
        }

        fn finish_bounded(&mut self, filter: Filter) -> breakpoint::Scan {
            if filter.skip == FilterSkip::None {
                return breakpoint::Scan {
                    hidden: filter.hidden,
                    eligible: filter.eligible,
                    mode: breakpoint::ScanMode::Complete,
                };
            }
            if filter.threshold_mode == ThresholdMode::Fixed {
                return breakpoint::Scan {
                    hidden: filter.hidden,
                    eligible: filter.eligible,
                    mode: breakpoint::ScanMode::Window(filter.min_relaxed),
                };
            }
            let cutoff = filter.min_relaxed.max(0.0);
            self.candidates
                .retain(|candidate| candidate.step() <= cutoff);
            let loose_end = self.candidates.len();
            self.set_loose(0..loose_end);
            breakpoint::Scan {
                hidden: filter.hidden,
                eligible: filter.eligible,
                mode: breakpoint::ScanMode::FirstGroup,
            }
        }

        #[inline]
        pub(super) fn threshold(min_relaxed: f64) -> f64 {
            if !min_relaxed.is_finite() {
                return f64::INFINITY;
            }
            min_relaxed.max(0.0) * (1.0 + 1e-10) + 1e-14
        }

        // Samples evenly spaced positions across the row to seed `filter.thresh` before slot 0.
        pub(super) fn probe(
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            (direction, limits): (f64, ratio::Limits),
            filter: &mut Filter,
        ) {
            let sides = state.partition().side_slice();
            let (fixed, fixed_count) = state.domain().fixed_bitmap();
            let reduced = state.price().reduced_slice();
            let row_values = row.values();
            let mut try_slot = |slot: usize, alpha: f64| {
                let Some(&side) = sides.get(slot) else {
                    return;
                };
                if side == 0 {
                    return;
                }
                let directed = direction * alpha;
                let side = f64::from(side);
                if side * directed <= 0.0 || !limits.admits(alpha) {
                    return;
                }
                if fixed_count != 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
                    return;
                }
                if let Some(&d) = reduced.get(slot) {
                    filter.seed((d + side * limits.dual()) / directed);
                }
            };
            if row.is_dense_tidy() || row.is_dense_dirty() {
                let tidy = row.pattern() == scattered::Pattern::Tidy;
                let samples = (row_values.len() / 512).clamp(
                    breakpoint::Breakpoints::MIN_PROBE_SAMPLES,
                    breakpoint::Breakpoints::MAX_PROBE_SAMPLES,
                );
                let step = (row_values.len() / samples).max(1);
                let mut slot = 0;
                while let Some(&alpha) = row_values.get(slot) {
                    if alpha != 0.0 && (tidy || alpha.abs() >= policy::ZERO) {
                        try_slot(slot, alpha);
                    }
                    slot = slot.saturating_add(step);
                }
            } else {
                let tidy = row.pattern() == scattered::Pattern::Tidy;
                let keys = row.keys_slice();
                let samples = (keys.len() / 512).clamp(
                    breakpoint::Breakpoints::MIN_PROBE_SAMPLES,
                    breakpoint::Breakpoints::MAX_PROBE_SAMPLES,
                );
                let step = (keys.len() / samples).max(1);
                let mut at = 0;
                while let Some(&var) = keys.get(at) {
                    if let Some(&alpha) = row_values.get(var.slot())
                        && (tidy || alpha.abs() >= policy::ZERO)
                    {
                        try_slot(var.slot(), alpha);
                    }
                    at = at.saturating_add(step);
                }
            }
        }

        fn scan<const MODE: u8>(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            (direction, limits): (f64, ratio::Limits),
            filter: &mut Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let sides = state.partition().side_slice();
            let scaled = state.domain().scaled_slice();
            let fixed = state.domain().fixed_bitmap();
            let reduced = state.price().reduced_slice();
            let row_values = row.values();
            let fast_lower = state.partition().upper_structurals() == 0
                && fixed.1 == 0
                && direction.abs() == 1.0;
            let structurals = (state.partition().structurals() as usize).min(row_values.len());

            if row.is_dense_tidy() {
                if sides.len() < row_values.len()
                    || scaled.len() < row_values.len()
                    || reduced.len() < row_values.len()
                {
                    return Err(missing);
                }
                if fast_lower {
                    if direction > 0.0 {
                        self.scan_dense_lower::<MODE, true>(
                            (
                                row_values.get(..structurals).ok_or(missing)?,
                                sides.get(..structurals).ok_or(missing)?,
                            ),
                            (scaled, reduced),
                            limits,
                            filter,
                        )?;
                    } else {
                        self.scan_dense_lower::<MODE, false>(
                            (
                                row_values.get(..structurals).ok_or(missing)?,
                                sides.get(..structurals).ok_or(missing)?,
                            ),
                            (scaled, reduced),
                            limits,
                            filter,
                        )?;
                    }
                    let start = u32::try_from(structurals).map_err(|_| missing)?;
                    for (slot, (&alpha, &side)) in (start..).zip(
                        row_values
                            .get(structurals..)
                            .ok_or(missing)?
                            .iter()
                            .zip(sides.get(structurals..).ok_or(missing)?),
                    ) {
                        if alpha == 0.0 || side == 0 {
                            continue;
                        }
                        self.push_entry::<MODE>(
                            (slot::Var::from_slot(slot), alpha),
                            side,
                            (direction, limits),
                            (scaled, reduced, fixed),
                            filter,
                        )?;
                    }
                    return Ok(());
                }
                if direction.abs() == 1.0 {
                    if direction > 0.0 {
                        return self.scan_dense_general::<MODE, true>(
                            (row_values, sides),
                            (scaled, reduced, fixed),
                            limits,
                            filter,
                        );
                    }
                    return self.scan_dense_general::<MODE, false>(
                        (row_values, sides),
                        (scaled, reduced, fixed),
                        limits,
                        filter,
                    );
                }
                let n = row_values.len();
                let (alpha_chunks, alpha_rem) = row_values.as_chunks::<8>();
                let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
                let mut base = 0_u32;
                for (alpha_chunk, side_chunk) in alpha_chunks.iter().zip(side_chunks) {
                    let any = alpha_chunk.iter().fold(0_u64, |acc, v| acc | v.to_bits());
                    if any != 0 {
                        for (offset, (&alpha, &side)) in
                            (0_u32..).zip(alpha_chunk.iter().zip(side_chunk))
                        {
                            if alpha == 0.0 || side == 0 {
                                continue;
                            }
                            self.push_entry::<MODE>(
                                (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                                side,
                                (direction, limits),
                                (scaled, reduced, fixed),
                                filter,
                            )?;
                        }
                    }
                    base = base.saturating_add(8);
                }
                for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
                    if alpha == 0.0 || side == 0 {
                        continue;
                    }
                    self.push_entry::<MODE>(
                        (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                        side,
                        (direction, limits),
                        (scaled, reduced, fixed),
                        filter,
                    )?;
                }
            } else if row.pattern() == scattered::Pattern::Tidy && direction.abs() == 1.0 {
                let sorted = row.tracking() == scattered::Index::Listed;
                if fast_lower {
                    if direction > 0.0 {
                        self.scan_sparse_lower::<MODE, true>(
                            (row.keys_slice(), structurals, sorted),
                            (row_values, sides, scaled, reduced),
                            (direction, limits),
                            fixed,
                            filter,
                        )?;
                    } else {
                        self.scan_sparse_lower::<MODE, false>(
                            (row.keys_slice(), structurals, sorted),
                            (row_values, sides, scaled, reduced),
                            (direction, limits),
                            fixed,
                            filter,
                        )?;
                    }
                } else if direction > 0.0 {
                    self.scan_sparse_general::<MODE, true>(
                        row.keys_slice(),
                        (row_values, sides, scaled, reduced),
                        limits,
                        fixed,
                        filter,
                    )?;
                } else {
                    self.scan_sparse_general::<MODE, false>(
                        row.keys_slice(),
                        (row_values, sides, scaled, reduced),
                        limits,
                        fixed,
                        filter,
                    )?;
                }
            } else {
                let tidy = row.pattern() == scattered::Pattern::Tidy;
                for &var in row.keys_slice() {
                    let slot = var.slot();
                    let alpha = *row_values.get(slot).ok_or(missing)?;
                    if !tidy && alpha.abs() < policy::ZERO {
                        continue;
                    }
                    let side = *sides.get(slot).ok_or(missing)?;
                    if side == 0 {
                        continue;
                    }
                    self.push_entry::<MODE>(
                        (var, alpha),
                        side,
                        (direction, limits),
                        (scaled, reduced, fixed),
                        filter,
                    )?;
                }
            }
            Ok(())
        }

        fn scan_sparse_lower<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            (keys, structurals, sorted): (&[slot::Var], usize, bool),
            (row_values, sides, scaled, reduced): (&[f64], &[i8], &[domain::Scaled], &[f64]),
            (direction, limits): (f64, ratio::Limits),
            fixed: (&bitmap::Bitmap, u32),
            filter: &mut Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let dual_tol = limits.dual();
            let pivot_tol = limits.pivot();
            let mut eligible = filter.eligible;
            let mut skipped = filter.skip;
            let mut thresh = filter.thresh;
            let (struct_keys, tail_keys) = if sorted {
                keys.split_at(keys.partition_point(|var| var.slot() < structurals))
            } else {
                (&[][..], keys)
            };
            for &var in struct_keys {
                let slot = var.slot();
                let alpha = *row_values.get(slot).ok_or(missing)?;
                let directed = if DIR_POS { alpha } else { -alpha };
                if directed < pivot_tol || directed.is_nan() {
                    if MODE == SCAN_ABOVE
                        || directed <= 0.0
                        || *sides.get(slot).ok_or(missing)? == 0
                    {
                        continue;
                    }
                    let bounds = *scaled.get(slot).ok_or(missing)?;
                    filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                    continue;
                }
                if *sides.get(slot).ok_or(missing)? == 0 {
                    continue;
                }
                if MODE != SCAN_ABOVE {
                    eligible += 1;
                }
                let d = *reduced.get(slot).ok_or(missing)?;
                if MODE == SCAN_BOUNDED && d > thresh * directed {
                    skipped = FilterSkip::SkippedSome;
                    continue;
                }
                if MODE == SCAN_ABOVE
                    && d.partial_cmp(&(thresh * directed)) != Some(std::cmp::Ordering::Greater)
                {
                    continue;
                }
                let bounds = *scaled.get(slot).ok_or(missing)?;
                let relaxed = (d + dual_tol) / directed;
                if MODE == SCAN_BOUNDED {
                    filter.seed(relaxed);
                    thresh = filter.thresh;
                }
                self.candidates.push(breakpoint::Candidate {
                    var,
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
            filter.eligible = eligible;
            filter.skip = skipped;
            for &var in tail_keys {
                let slot = var.slot();
                let alpha = *row_values.get(slot).ok_or(missing)?;
                let side = *sides.get(slot).ok_or(missing)?;
                if side == 0 {
                    continue;
                }
                self.push_entry::<MODE>(
                    (var, alpha),
                    side,
                    (direction, limits),
                    (scaled, reduced, fixed),
                    filter,
                )?;
            }
            Ok(())
        }

        fn scan_sparse_general<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            keys: &[slot::Var],
            (row_values, sides, scaled, reduced): (&[f64], &[i8], &[domain::Scaled], &[f64]),
            limits: ratio::Limits,
            (fixed, fixed_count): (&bitmap::Bitmap, u32),
            filter: &mut Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let dual_tol = limits.dual();
            let pivot_tol = limits.pivot();
            let has_fixed = fixed_count != 0;
            let mut eligible = filter.eligible;
            let mut skipped = filter.skip;
            let mut thresh = filter.thresh;
            for &var in keys {
                let slot = var.slot();
                let &side = sides.get(slot).ok_or(missing)?;
                if side == 0 {
                    continue;
                }
                let alpha = *row_values.get(slot).ok_or(missing)?;
                let directed = if DIR_POS { alpha } else { -alpha };
                let side_f = f64::from(side);
                if side_f * directed <= 0.0 {
                    continue;
                }
                if has_fixed && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
                    continue;
                }
                let abs_alpha = alpha.abs();
                if abs_alpha < pivot_tol || abs_alpha.is_nan() {
                    if MODE != SCAN_ABOVE {
                        let bounds = *scaled.get(slot).ok_or(missing)?;
                        filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
                    }
                    continue;
                }
                if MODE != SCAN_ABOVE {
                    eligible += 1;
                }
                let &d = reduced.get(slot).ok_or(missing)?;
                if MODE == SCAN_BOUNDED && side_f * d > thresh * abs_alpha {
                    skipped = FilterSkip::SkippedSome;
                    continue;
                }
                if MODE == SCAN_ABOVE
                    && (side_f * d).partial_cmp(&(thresh * abs_alpha))
                        != Some(std::cmp::Ordering::Greater)
                {
                    continue;
                }
                let bounds = *scaled.get(slot).ok_or(missing)?;
                let relaxed = (d + side_f * dual_tol) / directed;
                if MODE == SCAN_BOUNDED {
                    filter.seed(relaxed);
                    thresh = filter.thresh;
                }
                self.candidates.push(breakpoint::Candidate {
                    var,
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
            filter.eligible = eligible;
            filter.skip = skipped;
            Ok(())
        }

        #[inline]
        pub(super) fn push_entry<const MODE: u8>(
            &mut self,
            (var, alpha): (slot::Var, f64),
            side: i8,
            (direction, limits): (f64, ratio::Limits),
            (scaled, reduced, (fixed, fixed_count)): (
                &[domain::Scaled],
                &[f64],
                (&bitmap::Bitmap, u32),
            ),
            filter: &mut Filter,
        ) -> Result<(), session::InvariantError> {
            let directed = direction * alpha;
            let side = f64::from(side);
            if side * directed <= 0.0 {
                return Ok(());
            }
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let slot = var.slot();
            if fixed_count != 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
                return Ok(());
            }
            let abs_alpha = alpha.abs();
            if !limits.admits(alpha) {
                if MODE != SCAN_ABOVE {
                    let bounds = *scaled.get(slot).ok_or(missing)?;
                    filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
                }
                return Ok(());
            }
            if MODE != SCAN_ABOVE {
                filter.eligible += 1;
            }
            let d = *reduced.get(slot).ok_or(missing)?;
            if MODE == SCAN_BOUNDED && side * d > filter.thresh * directed.abs() {
                filter.skip = FilterSkip::SkippedSome;
                return Ok(());
            }
            if MODE == SCAN_ABOVE
                && (side * d).partial_cmp(&(filter.thresh * directed.abs()))
                    != Some(std::cmp::Ordering::Greater)
            {
                return Ok(());
            }
            let bounds = *scaled.get(slot).ok_or(missing)?;
            let relaxed = (d + side * limits.dual()) / directed;
            if MODE == SCAN_BOUNDED {
                filter.seed(relaxed);
            }
            self.candidates.push(breakpoint::Candidate {
                var,
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
            Ok(())
        }
    }
}

/// Dense breakpoint scan fused with sub-tolerance tidying.
///
/// # References
///
/// - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
/// - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.
mod dense {
    use crate::dual::ratio::{self, breakpoint, collect};
    use crate::index::Key as _;
    use crate::slot;
    use crate::sparse::{bitmap, scattered};
    use crate::state::{self, domain};
    use crate::{policy, session};

    impl breakpoint::Breakpoints {
        // Fuses sub-tolerance tidying with the bounded Group-1 scan in a single pass over an
        // untidy dense row, retaining `Index::Listed` when nonzeros stay below 1/4 so
        // downstream passes skip zeros instead of scanning densely.
        pub(super) fn try_scan_dense_fused(
            &mut self,
            row: &mut scattered::Scattered<slot::Var>,
            state: &state::State,
            (direction, limits): (f64, ratio::Limits),
            filter: &mut collect::Filter,
        ) -> Result<bool, session::InvariantError> {
            if direction.abs() != 1.0 {
                return Ok(false);
            }
            let zero_bits = policy::ZERO.to_bits();
            if !row.samples_at_least(zero_bits, 192) {
                return Ok(false);
            }
            let fixed = state.domain().fixed_bitmap();
            let fast_lower = state.partition().upper_structurals() == 0 && fixed.1 == 0;
            if filter.threshold_mode == collect::ThresholdMode::Dynamic {
                breakpoint::Breakpoints::probe(row, state, (direction, limits), filter);
            }
            let values = row.begin_dense_only_tidy();
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let sides = state.partition().side_slice();
            let scaled = state.domain().scaled_slice();
            let reduced = state.price().reduced_slice();
            let n = values.len();
            if sides.len() < n || scaled.len() < n || reduced.len() < n {
                return Err(missing);
            }
            if !fast_lower {
                let count = self.try_scan_dense_fused_general(
                    values,
                    (sides, scaled, reduced),
                    (direction, limits),
                    (fixed, zero_bits),
                    filter,
                )?;
                row.finish_dense_only_tidy(count);
                if count.saturating_mul(4) < n {
                    row.rebuild_listed_from_tidy_dense();
                }
                return Ok(true);
            }
            let structurals = (state.partition().structurals() as usize).min(n);
            let (struct_vals, tail_vals) = values.split_at_mut(structurals);
            let (alpha_chunks, alpha_rem) = struct_vals.as_chunks_mut::<8>();
            let (side_chunks, side_rem) = sides.get(..structurals).ok_or(missing)?.as_chunks::<8>();
            let (d_chunks, _) = reduced.get(..structurals).ok_or(missing)?.as_chunks::<8>();

            let mut count = 0_usize;
            let mut base = 0_u32;
            if direction > 0.0 {
                for ((alpha_chunk, side_chunk), d_chunk) in
                    alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
                {
                    let (kept, dir_mask) = breakpoint::Breakpoints::tidy_and_dir_chunk8::<true>(
                        alpha_chunk,
                        zero_bits,
                    );
                    if kept != 0 {
                        count += kept.count_ones() as usize;
                        if dir_mask != 0 {
                            self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, true>(
                                base,
                                dir_mask,
                                (alpha_chunk, side_chunk, d_chunk),
                                scaled,
                                limits,
                                filter,
                            )?;
                        }
                    }
                    base = base.saturating_add(8);
                }
            } else {
                for ((alpha_chunk, side_chunk), d_chunk) in
                    alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
                {
                    let (kept, dir_mask) = breakpoint::Breakpoints::tidy_and_dir_chunk8::<false>(
                        alpha_chunk,
                        zero_bits,
                    );
                    if kept != 0 {
                        count += kept.count_ones() as usize;
                        if dir_mask != 0 {
                            self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, false>(
                                base,
                                dir_mask,
                                (alpha_chunk, side_chunk, d_chunk),
                                scaled,
                                limits,
                                filter,
                            )?;
                        }
                    }
                    base = base.saturating_add(8);
                }
            }
            if !alpha_rem.is_empty() {
                let kept =
                    scattered::Scattered::<slot::Var>::tidy_subchunk_mask(alpha_rem, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    self.scan_dense_lower_rem::<{ collect::SCAN_BOUNDED }>(
                        base,
                        direction > 0.0,
                        (alpha_rem, side_rem),
                        (scaled, reduced),
                        limits,
                        filter,
                    )?;
                }
                base = base.saturating_add(u32::try_from(alpha_rem.len()).map_err(|_| missing)?);
            }

            let tail_sides = sides.get(structurals..n).ok_or(missing)?;
            let (tail_chunks, tail_rem) = tail_vals.as_chunks_mut::<8>();
            let (tail_side_chunks, tail_side_rem) = tail_sides.as_chunks::<8>();
            for (alpha_chunk, side_chunk) in tail_chunks.iter_mut().zip(tail_side_chunks) {
                let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    for (offset, (&alpha, &side)) in
                        (0_u32..).zip(alpha_chunk.iter().zip(side_chunk))
                    {
                        if alpha == 0.0 || side == 0 {
                            continue;
                        }
                        self.push_entry::<{ collect::SCAN_BOUNDED }>(
                            (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                            side,
                            (direction, limits),
                            (scaled, reduced, fixed),
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
            if !tail_rem.is_empty() {
                let kept =
                    scattered::Scattered::<slot::Var>::tidy_subchunk_mask(tail_rem, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    for (offset, (&alpha, &side)) in
                        (0_u32..).zip(tail_rem.iter().zip(tail_side_rem))
                    {
                        if alpha == 0.0 || side == 0 {
                            continue;
                        }
                        self.push_entry::<{ collect::SCAN_BOUNDED }>(
                            (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                            side,
                            (direction, limits),
                            (scaled, reduced, fixed),
                            filter,
                        )?;
                    }
                }
            }
            row.finish_dense_only_tidy(count);
            if count.saturating_mul(4) < n {
                row.rebuild_listed_from_tidy_dense();
            }
            Ok(true)
        }

        fn try_scan_dense_fused_general(
            &mut self,
            values: &mut [f64],
            (sides, scaled, reduced): (&[i8], &[domain::Scaled], &[f64]),
            (direction, limits): (f64, ratio::Limits),
            (fixed, zero_bits): ((&bitmap::Bitmap, u32), u64),
            filter: &mut collect::Filter,
        ) -> Result<usize, session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let n = values.len();
            let (alpha_chunks, alpha_rem) = values.as_chunks_mut::<8>();
            let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
            let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
            let fixed_words = fixed.0.words_slice();
            let has_fixed = fixed.1 != 0;
            let dir_pos = direction > 0.0;
            let mut count = 0_usize;
            let mut base = 0_u32;

            for ((alpha_chunk, side_chunk), d_chunk) in
                alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
            {
                let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    let unfixed = if !has_fixed {
                        0xff_u8
                    } else {
                        unfixed_mask(fixed_words, base)
                    };
                    let active = kept & unfixed;
                    if active != 0 {
                        if dir_pos {
                            self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, true>(
                                base,
                                active,
                                (alpha_chunk, side_chunk, d_chunk),
                                scaled,
                                limits,
                                filter,
                            )?;
                        } else {
                            self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, false>(
                                base,
                                active,
                                (alpha_chunk, side_chunk, d_chunk),
                                scaled,
                                limits,
                                filter,
                            )?;
                        }
                    }
                }
                base = base.saturating_add(8);
            }
            if !alpha_rem.is_empty() {
                let kept =
                    scattered::Scattered::<slot::Var>::tidy_subchunk_mask(alpha_rem, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
                        if alpha == 0.0 || side == 0 {
                            continue;
                        }
                        self.push_entry::<{ collect::SCAN_BOUNDED }>(
                            (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                            side,
                            (direction, limits),
                            (scaled, reduced, fixed),
                            filter,
                        )?;
                    }
                }
            }
            Ok(count)
        }

        #[inline]
        pub(super) fn scan_dense_general<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            (alphas, sides): (&[f64], &[i8]),
            (scaled, reduced, fixed): (&[domain::Scaled], &[f64], (&bitmap::Bitmap, u32)),
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let n = alphas.len();
            let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
            let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
            let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
            let fixed_words = fixed.0.words_slice();
            let has_fixed = fixed.1 != 0;
            let direction = if DIR_POS { 1.0 } else { -1.0 };
            let mut base = 0_u32;

            for ((alpha_chunk, side_chunk), d_chunk) in
                alpha_chunks.iter().zip(side_chunks).zip(d_chunks)
            {
                if alpha_chunk
                    .iter()
                    .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                    != 0
                {
                    let unfixed = if !has_fixed {
                        0xff_u8
                    } else {
                        unfixed_mask(fixed_words, base)
                    };
                    self.scan_dense_general_chunk::<MODE, DIR_POS>(
                        base,
                        unfixed,
                        (alpha_chunk, side_chunk, d_chunk),
                        scaled,
                        limits,
                        filter,
                    )?;
                }
                base = base.saturating_add(8);
            }
            for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
                if alpha == 0.0 || side == 0 {
                    continue;
                }
                self.push_entry::<MODE>(
                    (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                    side,
                    (direction, limits),
                    (scaled, reduced, fixed),
                    filter,
                )?;
            }
            Ok(())
        }

        #[inline]
        fn scan_dense_general_chunk<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            base: u32,
            unfixed: u8,
            (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
            scaled: &[domain::Scaled],
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let pivot_tol = limits.pivot();
            let thresh = filter.thresh;
            let mut eligible_mask = 0_u8;
            let mut hidden_mask = 0_u8;
            let mut push_mask = 0_u8;
            let mut skipped = false;
            for (offset, ((&alpha, &side), &d)) in
                (0_u32..).zip(alpha_chunk.iter().zip(side_chunk).zip(d_chunk))
            {
                let bit = 1_u8 << offset;
                let directed = if DIR_POS { alpha } else { -alpha };
                let side_f = f64::from(side);
                let dir_ok = ((unfixed & bit) != 0)
                    && (side_f * directed > 0.0 || (side != 0 && alpha.is_nan()));
                let abs_alpha = alpha.abs();
                let admits = abs_alpha >= pivot_tol;
                let above = (side_f * d).partial_cmp(&(thresh * abs_alpha))
                    == Some(std::cmp::Ordering::Greater);
                if MODE != collect::SCAN_ABOVE {
                    eligible_mask |= u8::from(dir_ok & admits) << offset;
                    hidden_mask |= u8::from(dir_ok & !admits) << offset;
                }
                let want = match MODE {
                    collect::SCAN_BOUNDED => !above,
                    collect::SCAN_ABOVE => above,
                    _ => true,
                };
                push_mask |= u8::from(dir_ok & admits & want) << offset;
                skipped |= (MODE == collect::SCAN_BOUNDED) & dir_ok & admits & above;
            }
            if MODE != collect::SCAN_ABOVE {
                filter.eligible += eligible_mask.count_ones() as usize;
                if skipped {
                    filter.skip = collect::FilterSkip::SkippedSome;
                }
            }
            let slow = hidden_mask | push_mask;
            if slow == 0 {
                return Ok(());
            }
            self.scan_dense_general_slow::<MODE, DIR_POS>(
                base,
                slow,
                (alpha_chunk, side_chunk, d_chunk),
                scaled,
                limits,
                filter,
            )
        }

        #[inline(never)]
        fn scan_dense_general_slow<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            base: u32,
            mut active: u8,
            (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
            scaled: &[domain::Scaled],
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let dual_tol = limits.dual();
            let mut skip = filter.skip;
            let mut thresh = filter.thresh;
            while active != 0 {
                let bit = active.trailing_zeros();
                active &= active - 1;
                let lane = usize::try_from(bit).unwrap_or(8);
                let side = *side_chunk.get(lane).ok_or(missing)?;
                let alpha = *alpha_chunk.get(lane).ok_or(missing)?;
                let directed = if DIR_POS { alpha } else { -alpha };
                let side_f = f64::from(side);
                let slot = base.saturating_add(bit);
                let idx = usize::try_from(slot).map_err(|_| missing)?;
                if !limits.admits(alpha) {
                    if MODE != collect::SCAN_ABOVE {
                        let bounds = *scaled.get(idx).ok_or(missing)?;
                        filter.hidden += alpha.abs() * (bounds.upper - bounds.lower);
                    }
                    continue;
                }
                let d = *d_chunk.get(lane).ok_or(missing)?;
                if MODE == collect::SCAN_BOUNDED && side_f * d > thresh * directed.abs() {
                    skip = collect::FilterSkip::SkippedSome;
                    continue;
                }
                let bounds = *scaled.get(idx).ok_or(missing)?;
                let relaxed = (d + side_f * dual_tol) / directed;
                if MODE == collect::SCAN_BOUNDED {
                    filter.seed(relaxed);
                    thresh = filter.thresh;
                }
                self.candidates.push(breakpoint::Candidate {
                    var: slot::Var::from_slot(slot),
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
            filter.skip = skip;
            Ok(())
        }

        #[inline]
        pub(super) fn scan_dense_lower<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            (alphas, sides): (&[f64], &[i8]),
            (scaled, reduced): (&[domain::Scaled], &[f64]),
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let n = alphas.len();
            let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
            let (side_chunks, side_rem) = sides.as_chunks::<8>();
            let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
            let mut base = 0_u32;
            for ((alpha_chunk, side_chunk), d_chunk) in
                alpha_chunks.iter().zip(side_chunks).zip(d_chunks)
            {
                if alpha_chunk
                    .iter()
                    .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                    != 0
                {
                    self.scan_dense_lower_chunk::<MODE, DIR_POS>(
                        base,
                        (alpha_chunk, side_chunk, d_chunk),
                        scaled,
                        limits,
                        filter,
                    )?;
                }
                base = base.saturating_add(8);
            }
            self.scan_dense_lower_rem::<MODE>(
                base,
                DIR_POS,
                (alpha_rem, side_rem),
                (scaled, reduced),
                limits,
                filter,
            )
        }

        #[inline]
        fn scan_dense_lower_chunk<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            base: u32,
            (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
            scaled: &[domain::Scaled],
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let mut dir_mask = 0_u8;
            for (offset, &alpha) in (0_u32..).zip(alpha_chunk) {
                let active = if DIR_POS {
                    alpha > 0.0 || alpha.is_nan()
                } else {
                    alpha < 0.0 || alpha.is_nan()
                };
                dir_mask |= u8::from(active) << offset;
            }
            if dir_mask == 0 {
                return Ok(());
            }
            self.scan_dense_lower_masked::<MODE, DIR_POS>(
                base,
                dir_mask,
                (alpha_chunk, side_chunk, d_chunk),
                scaled,
                limits,
                filter,
            )
        }

        #[inline]
        fn tidy_and_dir_chunk8<const DIR_POS: bool>(
            sub: &mut [f64; 8],
            zero_bits: u64,
        ) -> (u8, u8) {
            let any = sub.iter().fold(0_u64, |acc, v| acc | v.to_bits());
            if any == 0 {
                return (0, 0);
            }
            const SIGN_BIT: u64 = 0x8000_0000_0000_0000;
            const INF_BITS: u64 = 0x7ff0_0000_0000_0000;
            let mut kept = 0_u8;
            let mut clear = 0_u8;
            let mut dir_mask = 0_u8;
            for (offset, &value) in sub.iter().enumerate() {
                let bits = value.to_bits();
                let abs_bits = bits & !SIGN_BIT;
                let keep = abs_bits >= zero_bits;
                let nonzero = bits != 0;
                let is_nan = abs_bits > INF_BITS;
                let sign_ok = if DIR_POS {
                    (bits & SIGN_BIT) == 0
                } else {
                    (bits & SIGN_BIT) != 0
                };
                kept |= u8::from(keep) << offset;
                clear |= u8::from(nonzero != keep) << offset;
                dir_mask |= u8::from(keep & (is_nan | sign_ok)) << offset;
            }
            while clear != 0 {
                let offset = clear.trailing_zeros() as usize;
                clear &= clear - 1;
                if let Some(entry) = sub.get_mut(offset) {
                    *entry = 0.0;
                }
            }
            (kept, dir_mask)
        }

        #[inline]
        fn scan_dense_lower_masked<const MODE: u8, const DIR_POS: bool>(
            &mut self,
            base: u32,
            mut dir_mask: u8,
            (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
            scaled: &[domain::Scaled],
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let dual_tol = limits.dual();
            let pivot_tol = limits.pivot();
            let mut thresh = filter.thresh;
            let mut eligible = filter.eligible;
            let mut skip = filter.skip;
            while dir_mask != 0 {
                let bit = dir_mask.trailing_zeros();
                dir_mask &= dir_mask - 1;
                let lane = (bit & 7) as usize;
                if *side_chunk.get(lane).ok_or(missing)? == 0 {
                    continue;
                }
                let alpha = *alpha_chunk.get(lane).ok_or(missing)?;
                let directed = if DIR_POS { alpha } else { -alpha };
                let slot = base.saturating_add(bit);
                let idx = slot as usize;
                if directed < pivot_tol || directed.is_nan() {
                    if MODE != collect::SCAN_ABOVE {
                        let bounds = *scaled.get(idx).ok_or(missing)?;
                        filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                    }
                    continue;
                }
                if MODE != collect::SCAN_ABOVE {
                    eligible += 1;
                }
                let d = *d_chunk.get(lane).ok_or(missing)?;
                if MODE == collect::SCAN_BOUNDED && d > thresh * directed {
                    skip = collect::FilterSkip::SkippedSome;
                    continue;
                }
                if MODE == collect::SCAN_ABOVE
                    && d.partial_cmp(&(thresh * directed)) != Some(std::cmp::Ordering::Greater)
                {
                    continue;
                }
                let bounds = *scaled.get(idx).ok_or(missing)?;
                let relaxed = (d + dual_tol) / directed;
                if MODE == collect::SCAN_BOUNDED {
                    filter.seed(relaxed);
                    thresh = filter.thresh;
                }
                self.candidates.push(breakpoint::Candidate {
                    var: slot::Var::from_slot(slot),
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
            filter.eligible = eligible;
            filter.skip = skip;
            Ok(())
        }

        fn scan_dense_lower_rem<const MODE: u8>(
            &mut self,
            base: u32,
            dir_pos: bool,
            (alpha_rem, side_rem): (&[f64], &[i8]),
            (scaled, reduced): (&[domain::Scaled], &[f64]),
            limits: ratio::Limits,
            filter: &mut collect::Filter,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "breakpoint::collect",
            };
            let dual_tol = limits.dual();
            for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
                let directed = if dir_pos { alpha } else { -alpha };
                if directed <= 0.0 || side == 0 {
                    continue;
                }
                let slot = base.saturating_add(offset);
                let idx = slot as usize;
                if !limits.admits(directed) {
                    if MODE != collect::SCAN_ABOVE {
                        let bounds = *scaled.get(idx).ok_or(missing)?;
                        filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                    }
                    continue;
                }
                if MODE != collect::SCAN_ABOVE {
                    filter.eligible += 1;
                }
                let d = *reduced.get(idx).ok_or(missing)?;
                if MODE == collect::SCAN_BOUNDED && d > filter.thresh * directed {
                    filter.skip = collect::FilterSkip::SkippedSome;
                    continue;
                }
                if MODE == collect::SCAN_ABOVE
                    && d.partial_cmp(&(filter.thresh * directed))
                        != Some(std::cmp::Ordering::Greater)
                {
                    continue;
                }
                let bounds = *scaled.get(idx).ok_or(missing)?;
                let relaxed = (d + dual_tol) / directed;
                if MODE == collect::SCAN_BOUNDED {
                    filter.seed(relaxed);
                }
                self.candidates.push(breakpoint::Candidate {
                    var: slot::Var::from_slot(slot),
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
            Ok(())
        }
    }

    #[inline]
    fn unfixed_mask(fixed_words: &[u64], base: u32) -> u8 {
        let w_idx = usize::try_from(base >> 6).unwrap_or(usize::MAX);
        let word = fixed_words.get(w_idx).copied().unwrap_or(0);
        let byte = u8::try_from((word >> (base & 63)) & 0xff).unwrap_or(0);
        !byte
    }
}
