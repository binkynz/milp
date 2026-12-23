//! Breakpoint walk, fallback scanning, group turning, and entering-variable selection.

use std::ops::Range;

use crate::dual::{pivot, ratio_breakpoints as breakpoint};
use crate::sparse::scattered;
use crate::{scale, session, slot, state};

impl super::Ratio {
    pub(super) fn finish_choose(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        scan: breakpoint::Scan,
        params: super::Params,
        state: &state::State,
        scaling: &scale::Scaling,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> Result<super::Choice, session::InvariantError> {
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
            super::Choice::Enter { step, .. } => self.gained(params.slope, step),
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
        (params, limit): (super::Params, f64),
        cursor: WalkCursor,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Result<super::Choice, session::InvariantError> {
        self.breakpoints
            .collect_above(row, state, params.direction, params.limits, limit)?;
        Ok(self.walk_from(cursor, scaling, params.limits, excluded))
    }

    fn walk_within(
        &mut self,
        mut cursor: WalkCursor,
        limit: f64,
        scaling: &scale::Scaling,
        limits: super::Limits,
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

            let flips_before = self.flips.len();
            self.flips.reserve(members.len());
            let mut largest = 0.0_f64;
            for candidate in members {
                let var = candidate.var();
                self.flips.push(var);
                if !excluded(var) {
                    largest = largest.max(candidate.alpha().abs());
                }
            }
            cursor.strongest = Strongest::keep(cursor.strongest, largest, group, flips_before);
            cursor.passed_groups = cursor.passed_groups.saturating_add(1);
            cursor.slope -= drop;
            cursor.start += length;
            let _ = limits;
        }
    }

    pub(super) fn walk(
        &mut self,
        scaling: &scale::Scaling,
        slope: f64,
        limits: super::Limits,
        excluded: impl Fn(slot::Var) -> bool,
    ) -> super::Choice {
        self.walk_from(WalkCursor::start(slope), scaling, limits, &excluded)
    }

    fn walk_from(
        &mut self,
        cursor: WalkCursor,
        scaling: &scale::Scaling,
        limits: super::Limits,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> super::Choice {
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

            let flips_before = self.flips.len();
            self.flips.reserve(members.len());
            let mut largest = 0.0_f64;
            for candidate in members {
                let var = candidate.var();
                self.flips.push(var);
                if !excluded(var) {
                    largest = largest.max(candidate.alpha().abs());
                }
            }
            strongest = Strongest::keep(strongest, largest, group, flips_before);
            self.tally.passed();
            slope -= drop;
            start += length;
        }

        let rounding = limits.rounding(slope, cursor.from, self.hidden);
        if let Some(strongest) = strongest.filter(|_| rounding) {
            return self.back_to(strongest.group(), strongest.flips(), excluded);
        }

        let passed = !self.flips.is_empty();
        self.flips.clear();
        match (rounding, passed) {
            (true, true) => super::Choice::Blocked,
            (true, false) if self.hidden > 0.0 => super::Choice::Hidden,
            _ => super::Choice::Ray,
        }
    }

    // The dual objective's gain along the step: each flipped breakpoint, in the order the walk
    // passed them, lowers the slope from where it lies, and the step itself ends the last piece.
    pub(super) fn gained(&self, slope: f64, step: f64) -> f64 {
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
    ) -> super::Choice {
        let (group, flips) = match strongest {
            Some(strongest) => {
                let members = self
                    .breakpoints
                    .candidates()
                    .get(group.clone())
                    .unwrap_or_default();
                let has_eligible = members
                    .iter()
                    .any(|candidate| !excluded(candidate.var()) && candidate.alpha().abs() > 0.0);
                if !has_eligible {
                    (strongest.group(), strongest.flips())
                } else {
                    (group, self.flips.len())
                }
            }
            None => (group, self.flips.len()),
        };
        self.back_to(group, flips, excluded)
    }

    // Stops at the group, flipping only the groups before it.
    fn back_to(
        &mut self,
        group: Range<usize>,
        flips: usize,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> super::Choice {
        self.flips.truncate(flips);
        self.enter(group, excluded)
    }

    fn enter(
        &mut self,
        group: Range<usize>,
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> super::Choice {
        let group = self.breakpoints.candidates().get(group).unwrap_or_default();
        let Some((&chosen, tie)) = Selection::chosen_and_tie(group, excluded) else {
            self.flips.clear();
            return super::Choice::Blocked;
        };
        self.tally.entered(chosen.alpha().abs(), tie);

        self.group
            .extend(group.iter().map(breakpoint::Candidate::var));
        super::Choice::Enter {
            var: chosen.var(),
            alpha: chosen.alpha(),
            step: chosen.step(),
        }
    }
}

// Which member of a breakpoint group enters: of those that may, the largest |α_rj|, ties to the
// smaller variable.
struct Selection;

impl Selection {
    fn chosen_and_tie<'c>(
        group: &'c [breakpoint::Candidate],
        excluded: &impl Fn(slot::Var) -> bool,
    ) -> Option<(&'c breakpoint::Candidate, pivot::Tie)> {
        let mut best: Option<&'c breakpoint::Candidate> = None;
        let mut best_abs = 0.0_f64;
        let mut tied = false;
        let mut saw_nan = false;
        for candidate in group {
            let var = candidate.var();
            if excluded(var) {
                continue;
            }
            let abs = candidate.alpha().abs();
            if abs.is_nan() {
                saw_nan = true;
            }
            match best {
                None => {
                    best = Some(candidate);
                    best_abs = abs;
                }
                Some(prev) => {
                    if abs > best_abs {
                        best = Some(candidate);
                        best_abs = abs;
                        tied = false;
                    } else if abs == best_abs {
                        if var != prev.var() {
                            tied = true;
                            if var < prev.var() {
                                best = Some(candidate);
                            }
                        }
                    } else if !prev.stronger(candidate) {
                        best = Some(candidate);
                        best_abs = abs;
                        tied = false;
                    }
                }
            }
        }
        let chosen = best?;
        let tie = if saw_nan {
            if group.iter().any(|candidate| {
                candidate.var() != chosen.var()
                    && !excluded(candidate.var())
                    && candidate.alpha().abs() == chosen.alpha().abs()
            }) {
                pivot::Tie::Tied
            } else {
                pivot::Tie::Alone
            }
        } else if tied {
            pivot::Tie::Tied
        } else {
            pivot::Tie::Alone
        };
        Some((chosen, tie))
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
    // The slope the walk started from.
    from: f64,
    start: usize,
    slope: f64,
    passed_groups: u32,
    strongest: Option<Strongest>,
}

impl WalkCursor {
    fn start(slope: f64) -> WalkCursor {
        WalkCursor {
            from: slope,
            start: 0,
            slope,
            passed_groups: 0,
            strongest: None,
        }
    }
}

enum WalkWithin {
    Found(super::Choice),
    Exhausted(WalkCursor),
}
