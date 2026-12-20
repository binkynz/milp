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

use crate::basis::recovery;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{pivot, ratio_breakpoints as breakpoint};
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

    use crate::basis::recovery;
    use crate::dual::ratio;
    use crate::dual::ratio_breakpoints as breakpoint;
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

    #[test]
    fn regression_one_group_turn_within_rounding_matches_sorted_walk() {
        let entries = [
            (0_u32, 3_000_000_000_000_000.0_f64),
            (6, 3_000_000_000_000_000.0),
            (4, 220.730_084_646_669_9),
            (7, 24.173_242_195_907_25),
            (8, 3_000_000_000_000_000.0),
            (2, 0.1),
            (3, 864.230_929_244_104_9),
            (5, 0.1),
            (1, 5.854_700_035_225_489),
        ];
        let candidates: Vec<_> = entries
            .into_iter()
            .map(|(var, width)| {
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
        let given = (9_000_000_000_001_115.0_f64, 0.0, true);
        let (deferred, choice) = walked(&candidates, breakpoint::EagerSort::Deferred, given, 0);
        let (sorted, expected) = walked(&candidates, breakpoint::EagerSort::Eager, given, 0);

        assert_eq!(choice, expected);
        assert_eq!(deferred.flips(), sorted.flips());
        assert_eq!(deferred.gain().to_bits(), sorted.gain().to_bits());
        assert_eq!(deferred.tally, sorted.tally);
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
