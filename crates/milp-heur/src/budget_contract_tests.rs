//! Budget contract and fixtures shared by the heuristics that report [`clock::Budgeted`] results.

use milp_core::{check, clock, problem, util};
use milp_exact::number;

use crate::verify::completion_stage;

/// What a run held when it ended.
#[derive(Clone, Debug)]
pub(crate) struct Held {
    pub(crate) complete: bool,
    pub(crate) point: Option<Vec<number::Rational>>,
    pub(crate) spent_sub_ticks: u64,
}

impl Held {
    /// Reads the point of a rule outcome, checking its reported objective against `prob`.
    pub(crate) fn from_rule(
        prob: &problem::Problem,
        ended: clock::Budgeted<completion_stage::RuleOutcome>,
        spent_sub_ticks: u64,
    ) -> Self {
        let complete = ended.is_complete();
        let point = match ended.into_partial() {
            Some(completion_stage::RuleOutcome::Candidate(cand)) => {
                let levels = check::check_problem(prob, &cand.values, check::CheckMode::Integral)
                    .expect("candidate is exactly feasible");
                assert_eq!(levels.first(), Some(&cand.objective));
                Some(cand.values)
            }
            Some(completion_stage::RuleOutcome::PendingSkeletons(list)) => {
                assert!(!list.is_empty());
                None
            }
            Some(completion_stage::RuleOutcome::None) => {
                assert!(complete, "an empty partial result is `partial: None`");
                None
            }
            None => None,
        };
        Self {
            complete,
            point,
            spent_sub_ticks,
        }
    }
}

/// Observable event of a capped run.
#[derive(Clone, Debug, PartialEq)]
enum Event {
    /// The run holds a feasible point, which a longer run may still improve.
    Holds,
    /// The run finished with this answer.
    Finished(Option<Vec<number::Rational>>),
}

/// Sweeps `run` over every cap up to the work its uncapped run needs, in work units: every point
/// is exactly feasible, a point held under one cap is held under all wider ones, only runs inside
/// their cap report a finished answer, and all of them report the same one.
///
/// `run` must apply the cap as a stop frame, which planning cannot see.
pub(crate) fn sweep_stop_caps(prob: &problem::Problem, run: impl Fn(u64) -> Held) -> usize {
    let run = |cap: u64| run(clock::DetClock::work_units_to_sub_ticks(cap).min(u64::MAX / 4));
    let whole = run(u64::MAX / 4);
    assert!(whole.complete);
    // A frame expires once the work reaches its cap, hence the extra unit.
    let finish = |held: &Held| clock::DetClock::sub_ticks_to_work_units(held.spent_sub_ticks) + 1;
    let last = finish(&whole);
    let mut cut_short_holds = 0_usize;
    let holds: Vec<bool> = (0..=last)
        .map(|cap| {
            let held = run(cap);
            cut_short_holds += usize::from(!held.complete && held.point.is_some());
            held.point.is_some()
        })
        .collect();
    let first_held = holds.iter().position(|&held| held);
    if let Some(first) = first_held {
        assert!(
            holds.iter().skip(first).all(|&held| held),
            "a point held at cap {first} of {last} was dropped later: {holds:?}"
        );
        assert!(cut_short_holds > 0, "every cut-short run came back empty");
    }
    let first_held = util::sat_u64(first_held.unwrap_or(0));

    let mut budgets = milp_testkit::BUDGET_SWEEP.to_vec();
    budgets.extend([first_held.saturating_sub(1), first_held, last - 1, last]);
    budgets.extend((1..64).map(|k| last * k / 64));
    milp_testkit::sweep_budget_contract(
        &budgets,
        run,
        |cap, held| {
            let inside = held.spent_sub_ticks < clock::DetClock::work_units_to_sub_ticks(cap);
            assert!(inside || !held.complete, "cap {cap}: {held:?}");
            if let Some(point) = &held.point {
                assert!(check::check_problem(prob, point, check::CheckMode::Integral).is_ok());
            }
        },
        |held| {
            let mut events = Vec::new();
            if held.point.is_some() {
                events.push((first_held, Event::Holds));
            }
            if held.complete {
                events.push((finish(held), Event::Finished(held.point.clone())));
            }
            events
        },
    )
}

/// Exact point of an integer assignment.
pub(crate) fn rational_point(vals: &[i64]) -> Vec<number::Rational> {
    vals.iter().map(|&v| number::Rational::from(v)).collect()
}

/// Two exclusive picks linked by covers whose cheapest rounding is infeasible.
pub(crate) fn pure_integer_problem() -> problem::Problem {
    milp_testkit::test_model! {
        vars: {
            a0: bin, a1: bin, a2: bin,
            b0: bin, b1: bin, b2: bin,
            n: int(0, 4), m: int(0, 4),
        },
        rows: [
            [(a0, 1), (a1, 1), (a2, 1)] == 1,
            [(b0, 1), (b1, 1), (b2, 1)] == 1,
            [(a0, 1), (b0, 1)] <= 1,
            [(a1, 2), (b1, 2), (n, 1)] >= 3,
            [(a2, 1), (b2, 3), (m, 1)] >= 2,
            [(n, 1), (m, 1)] <= 5,
        ],
        obj: min [(a0, 1), (a1, 4), (a2, 2), (b0, 1), (b1, 3), (b2, 5), (n, 2), (m, 3)],
    }
}

/// Fixed-charge supply of a shared demand: the integer part alone never decides feasibility.
pub(crate) fn mixed_integer_problem() -> problem::Problem {
    milp_testkit::test_model! {
        vars: {
            y0: bin, y1: bin, y2: bin, k: int(0, 3),
            c0: cont(0, 10), c1: cont(0, 10), c2: cont(0, 10),
        },
        rows: [
            [(c0, 1), (y0, -4)] <= 0,
            [(c1, 1), (y1, -5)] <= 0,
            [(c2, 1), (y2, -3)] <= 0,
            [(c0, 1), (c1, 1), (c2, 1), (k, 2)] >= 9,
            [(y0, 1), (y1, 1), (y2, 1), (k, 1)] <= 3,
        ],
        obj: min [(y0, 5), (y1, 7), (y2, 4), (k, 6), (c0, 1), (c1, 2), (c2, 1)],
    }
}

/// Sweeps a rule under stop caps ([`sweep_stop_caps`]), then under budgets it can plan for. Those
/// size its slices, so only soundness carries from one budget to the next.
pub(crate) fn check_stop_and_budget_caps(
    prob: &problem::Problem,
    stopped: impl Fn(&mut clock::ClockFrame<'_>) -> clock::Budgeted<completion_stage::RuleOutcome>,
    budgeted: impl Fn(&mut clock::ClockFrame<'_>, u64) -> clock::Budgeted<completion_stage::RuleOutcome>,
) {
    let new_clock = || clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let compared = sweep_stop_caps(prob, |stop| {
        let mut clk = new_clock();
        let mut frame = clk.push_stop_frame_sub_ticks(stop);
        let ended = stopped(&mut frame);
        Held::from_rule(prob, ended, frame.finish())
    });
    assert!(compared > 0);

    let mut held = 0_usize;
    let unordered = milp_testkit::sweep_budget_contract(
        &milp_testkit::BUDGET_SWEEP,
        |cap| {
            let budget = clock::DetClock::work_units_to_sub_ticks(cap).min(u64::MAX / 4);
            let mut clk = new_clock();
            let mut frame = clk.push_frame_sub_ticks(budget);
            let ended = budgeted(&mut frame, budget);
            Held::from_rule(prob, ended, frame.finish())
        },
        |cap, run| {
            let inside = run.spent_sub_ticks < clock::DetClock::work_units_to_sub_ticks(cap);
            assert!(inside || !run.complete, "budget {cap}: {run:?}");
            held += usize::from(run.point.is_some());
        },
        |_| Vec::<(u64, ())>::new(),
    );
    assert_eq!(unordered, 0);
    assert!(held > 0, "no budget reached a point");
}
