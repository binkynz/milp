//! Bound-flipping dual ratio test with Harris tolerances and largest-pivot group selection. Admit pivots by tolerance, treat a leftover slope within rounding as zero without weakening certificate retries, and switch to the textbook ratio test after the second cleanup round to break shift-and-flip loops.
//!
//! Stops on dual unboundedness and hands the ray to the exact Farkas check; a leftover slope within rounding enters from the strongest passed group; entering choice picks largest pivot within a group with ties to the smaller variable.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::basis::recovery;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{pivot, ratio_breakpoints as breakpoint};
use crate::sparse::scattered;
use crate::{policy, scale, session, slot, state};

mod walk;

// The share of its starting value a slope may keep as rounding: a few units in the last place of
// the row's value and of each drop. It passes the primal tolerance only for slopes beyond `1e7`,
// where a box reaches out to the stand-in for an open side.
const CANCELLED: f64 = 16.0 * f64::EPSILON;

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
    // the primal tolerance plus what the entries too small to enter would absorb and what passing
    // the breakpoints cancelled of the slope they started `from`, or anything at all once the
    // row's ray has failed its certificate.
    fn rounding(&self, slope: f64, from: f64, hidden: f64) -> bool {
        match self.beyond {
            Beyond::Ray => {
                let cancelled = if from.is_finite() {
                    CANCELLED * from
                } else {
                    0.0
                };
                slope <= self.rounding + hidden + cancelled
            }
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
        // Every other measurement follows a counted test.
        if self.tests == 0 {
            return;
        }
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
pub(crate) mod tests {
    use proptest::prelude::*;

    use milp_core::index::Key as _;

    use crate::basis::recovery;
    use crate::dual::ratio;
    use crate::dual::ratio_breakpoints as breakpoint;
    use crate::model::{builder, fixture, row};
    use crate::policy;
    use crate::sparse::scattered;
    use crate::{scale, slot, state};

    // The leaving row and stepping parameters for one dual ratio test.
    pub(crate) struct Request<'a> {
        pub(crate) row: &'a scattered::Scattered<slot::Var>,
        pub(crate) direction: f64,
        pub(crate) slope: f64,
        pub(crate) limits: ratio::Limits,
    }

    impl ratio::Ratio {
        pub(crate) fn choose(
            &mut self,
            request: Request<'_>,
            state: &state::State,
            scaling: &scale::Scaling,
            excluded: impl Fn(slot::Var) -> bool,
        ) -> Result<ratio::Choice, crate::session::InvariantError> {
            let params = ratio::Params {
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
    }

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
            dual: policy::numerical::DUAL_FEASIBILITY,
        };
        let attempt = if retry {
            recovery::Attempt::Retry
        } else {
            recovery::Attempt::First
        };
        ratio::Limits::of(attempt, 1e-9, &feasibility, ratio::Relaxation::Harris)
    }

    #[test]
    fn a_slope_from_infinity_is_never_all_rounding() {
        let limits = limits(false);
        assert!(limits.rounding(1e-5, 1e11, 0.0));
        assert!(!limits.rounding(1.0, 1e11, 0.0));
        assert!(!limits.rounding(1.0, f64::INFINITY, 0.0));
        assert!(!limits.rounding(f64::INFINITY, f64::INFINITY, 0.0));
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
                        policy::numerical::DUAL_FEASIBILITY,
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
        eager: breakpoint::tests::EagerSort,
        (slope, hidden, retry): (f64, f64, bool),
        excluded: u32,
    ) -> (ratio::Ratio, ratio::Choice) {
        let mut ratio = ratio::Ratio {
            breakpoints: breakpoint::Breakpoints::of(candidates.to_vec(), eager),
            hidden,
            ..ratio::Ratio::default()
        };
        let excluded = |var: slot::Var| excluded != 0 && var.slot() % excluded as usize == 1;
        let choice = ratio
            .walk(&scaling(), slope, limits(retry), excluded)
            .unwrap();
        ratio.gain = match choice {
            ratio::Choice::Enter { step, .. } => ratio.gained(slope, step).unwrap(),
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
                walked(&candidates, breakpoint::tests::EagerSort::Deferred, given, excluded);
            let (sorted, expected) =
                walked(&candidates, breakpoint::tests::EagerSort::Eager, given, excluded);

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
                        policy::numerical::DUAL_FEASIBILITY,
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
                    policy::numerical::DUAL_FEASIBILITY,
                    width,
                )
            })
            .collect();
        let given = (9_000_000_000_001_115.0_f64, 0.0, true);
        let (deferred, choice) = walked(
            &candidates,
            breakpoint::tests::EagerSort::Deferred,
            given,
            0,
        );
        let (sorted, expected) = walked(&candidates, breakpoint::tests::EagerSort::Eager, given, 0);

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
            let (deferred, choice) =
                walked(&candidates, breakpoint::tests::EagerSort::Deferred, given, 0);
            let (sorted, expected) =
                walked(&candidates, breakpoint::tests::EagerSort::Eager, given, 0);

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

    // A group past the candidates is a fault of the walk, not a group without members, which would
    // read as a blocked row.
    #[test]
    fn a_group_past_the_candidates_is_an_invariant_error() {
        let candidates = [0.5, 1.0].map(|step| {
            breakpoint::Candidate::new(
                slot::Var::from_slot(0),
                1.0,
                1.0,
                (step, 1.0),
                policy::numerical::DUAL_FEASIBILITY,
                1.0,
            )
        });
        let mut ratio = ratio::Ratio {
            breakpoints: breakpoint::Breakpoints::of(
                candidates.to_vec(),
                breakpoint::tests::EagerSort::Eager,
            ),
            ..ratio::Ratio::default()
        };

        assert!(matches!(
            ratio.enter(0..2, &|_| false),
            Ok(ratio::Choice::Enter { .. })
        ));
        assert_eq!(ratio.enter(0..0, &|_| false), Ok(ratio::Choice::Blocked));
        let fault = ratio.enter(1..3, &|_| false).unwrap_err();
        assert_eq!(fault.at(), "breakpoints::members");

        ratio.flips = vec![slot::Var::from_slot(0); 3];
        assert_eq!(ratio.gained(1.0, 1.0), Err(fault));
    }
}
