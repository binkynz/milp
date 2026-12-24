//! Breakpoint groups of the bound-flipping ratio test.
//!
//! Passes, then one sort after enough passes, giving identical groups in breakpoint-then-variable order (Koberstein §8.2.3 argues against a heap); each group is ordered by sorting one packed integer key per candidate (the step's total-order bits, the variable, its place) rather than the candidates; the group the slope turns in is left unsorted where its drop, summed as it lies, is farther from the slope than a rounding bound on any order's sum (twice 2γ/(1 − γ) of the sum), so the turn is the sorted order's; hidden mass of sub-tolerance entries collected for the ray decision.
//!
//! # References
//!
//! - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
//! - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.

use std::cmp::Ordering;
use std::ops::Range;

use milp_core::index::Key as _;

use crate::policy;
use crate::{scale, session, slot};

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

    // The candidates of `group`, which never reaches past them.
    pub(crate) fn members(
        &self,
        group: Range<usize>,
    ) -> Result<&[Candidate], session::InvariantError> {
        self.candidates.get(group).ok_or(session::InvariantError {
            at: &"breakpoints::members",
        })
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
                NextWithin::Group(self.pass_with_reach(start, reach))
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

    // Whether the slope turns in `group`, the group handed out last, or passes it, and by how
    // much. The turn compares the slope with the group's drop, a sum whose rounding depends on
    // its order, so a group a pass left as it lies has its drop summed as it lies first: where
    // that sum is farther from the slope than the two orders' sums can differ, the order cannot
    // change the turn, and a group the slope turns in is left as it lies, which no later step
    // reads in order. Otherwise, and for every group the slope passes, whose order the flips and
    // the gain keep, the group is put in order and its drop summed in that order.
    pub(crate) fn cross(&mut self, group: Range<usize>, slope: f64) -> Crossing {
        if self.cursor.loose.as_ref() == Some(&group) {
            if group.len() <= 1 {
                self.cursor.loose = None;
            } else {
                let members = self.candidates.get(group.clone()).unwrap_or_default();
                let drop: f64 = members.iter().map(Candidate::lowering).sum();
                if Breakpoints::clear_of(slope, drop, members.len()) && slope - drop <= 0.0 {
                    return Crossing::Turns;
                }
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
        let remaining = self.candidates.get(start..).unwrap_or_default();
        let reach = remaining.iter().fold(f64::INFINITY, |lowest, candidate| {
            lowest.min(candidate.relaxed())
        });
        self.pass_with_reach(start, reach)
    }

    fn pass_with_reach(&mut self, start: usize, reach: f64) -> usize {
        self.cursor.passes += 1;
        let remaining = self.candidates.get_mut(start..).unwrap_or_default();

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
        if !(slope.is_finite() && drop.is_finite()) || count * f64::EPSILON > CLEAR_COUNT_SHARE {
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
            range.copy_from_slice(&self.scratch.arranged);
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
pub(crate) mod tests {
    use std::cmp::Ordering;

    use proptest::prelude::*;

    use milp_core::domain as core_domain;
    use milp_core::index::Key as _;

    use crate::basis::recovery;
    use crate::dual::ratio;
    use crate::dual::ratio_breakpoints as breakpoint;
    use crate::model::{builder, column, fixture};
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

    // Inside its box a free column is a stand-in's distance from either side, not two; on a side,
    // two. The dense and the sparse scan agree on it, in the first pass and past a cutoff.
    #[test]
    fn a_free_column_inside_its_box_flips_across_half_of_it() {
        let mut builder = builder::Builder::new();
        let open = core_domain::Endpoint::Free;
        let columns = [(); 2].map(|()| {
            let bounds = column::Bounds::steered(open, open).unwrap();
            builder.steered(bounds, column::Steering::BOTH).unwrap()
        });
        let terms = fixture::terms(columns.map(|column| (column, 1)));
        builder.row(terms.clone(), fixture::between(0, 10)).unwrap();
        let (builder, _) = builder.objective(terms).unwrap();
        let model = builder.build();
        let mut state = state::State::slack(&model, &scale::Scaling::new(&model));
        let inside = slot::Var::from(columns[0]);
        state.placement().rest_free(inside).unwrap();
        let side = partition::Status::Lower;
        let onside = slot::Var::from(columns[1]);
        state.placement().rest(onside, side).unwrap();

        let mut row = scattered::Scattered::new(3);
        for column in columns {
            let alpha = match state.partition().status(slot::Var::from(column)).unwrap() {
                partition::Status::Upper => -1.0,
                _ => 1.0,
            };
            state.set_reduced(slot::Var::from(column), alpha).unwrap();
            row.add(slot::Var::from(column), alpha, scattered::Mode::Sparse)
                .unwrap();
        }
        let mut dense = row.clone();
        dense.tidy();
        let limits = ratio::Limits::of(
            recovery::Attempt::First,
            1e-7,
            &policy::Feasibility::default(),
            ratio::Relaxation::Harris,
        );
        for row in [&row, &dense] {
            for above in [false, true] {
                let mut breakpoints = breakpoint::Breakpoints::default();
                if above {
                    breakpoints
                        .collect_above(row, &state, 1.0, limits, 0.5)
                        .unwrap();
                } else {
                    breakpoints.collect(row, &state, 1.0, limits).unwrap();
                }
                assert_eq!(breakpoints.candidates().len(), 2);
                for candidate in breakpoints.candidates() {
                    let across = state.flip_delta(candidate.var()).unwrap().abs();
                    assert_eq!(candidate.lowering(), across);
                }
                let of = |column| {
                    let var = slot::Var::from(column);
                    let mut all = breakpoints.candidates().iter();
                    all.find(|candidate| candidate.var() == var)
                        .unwrap()
                        .lowering()
                };
                assert_eq!(2.0 * of(columns[0]), of(columns[1]));
            }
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
                dual: policy::numerical::DUAL_FEASIBILITY,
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
                dual: policy::numerical::DUAL_FEASIBILITY,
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
                    let mut full: Vec<_> = bp_full.candidates().get(..first_len).unwrap().to_vec();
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
                dual: policy::numerical::DUAL_FEASIBILITY,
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
                dual: policy::numerical::DUAL_FEASIBILITY,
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
                    let mut full: Vec<_> = bp_ref.candidates().get(..first_len).unwrap().to_vec();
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
        let mut bp =
            breakpoint::Breakpoints::of(candidates, breakpoint::tests::EagerSort::Deferred);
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

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum EagerSort {
        #[default]
        Deferred,
        Eager,
    }

    impl breakpoint::Breakpoints {
        pub(crate) fn of(
            candidates: Vec<breakpoint::Candidate>,
            eager: EagerSort,
        ) -> breakpoint::Breakpoints {
            let mut bp = breakpoint::Breakpoints {
                candidates,
                cursor: breakpoint::PassCursor::default(),
                ..breakpoint::Breakpoints::default()
            };
            if eager == EagerSort::Eager {
                bp.sort(0);
            }
            bp
        }
    }

    impl breakpoint::Candidate {
        // `directed` is s·α_rj and `side` +1 at lower, −1 at upper, so d_j / directed ≥ 0 up to
        // the dual tolerance.
        pub(crate) fn new(
            var: slot::Var,
            alpha: f64,
            directed: f64,
            (d, side): (f64, f64),
            dual: f64,
            width: f64,
        ) -> breakpoint::Candidate {
            breakpoint::Candidate {
                var,
                alpha,
                step: (d / directed).max(0.0),
                relaxed: (d + side * dual) / directed,
                width,
            }
        }
    }
}
