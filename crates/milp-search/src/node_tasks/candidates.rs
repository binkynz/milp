//! The one loop that verifies heuristic candidates under an outer stop.

use std::ops::ControlFlow;

use milp_core::clock;
use milp_heur as heur;

use crate as search;

/// What a stage lends [`verify_candidates_bounded`]: its stop, its cutoff and what it does with
/// the evaluation's work and with each verified record.
pub(crate) trait VerifyHost {
    /// Sub-ticks left before the outer stop; `None` without one.
    fn remaining(&self, clk: &clock::DetClock) -> Option<u64>;

    /// Inputs of the next evaluation.
    fn input(&self) -> super::HeurEvalInput<'_>;

    /// Moves the work of one evaluation off `clk`, whether or not its verdict counts.
    fn charge(&mut self, _clk: &mut clock::DetClock) {}

    /// Takes a record verified before the stop, and says whether to go on.
    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()>;
}

/// Why [`verify_candidates_bounded`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifyEnd {
    /// Every candidate was evaluated, or the host broke off.
    Finished,
    /// The outer stop was reached: the candidate under evaluation and all later ones are dropped.
    Expired,
    Cancelled,
}

/// Verifies `candidates` in order against the original problem until the host's stop.
///
/// A verdict reached at or past the stop is dropped, so the records accepted under one work limit
/// are a prefix of those accepted under any larger one.
pub(crate) fn verify_candidates_bounded(
    clk: &mut clock::DetClock,
    candidates: Vec<heur::PrimalCandidate>,
    cancel: Option<&clock::CancelToken>,
    host: &mut impl VerifyHost,
) -> VerifyEnd {
    for candidate in candidates {
        let remaining = host.remaining(clk);
        if remaining == Some(0) {
            return VerifyEnd::Expired;
        }
        if clock::CancelToken::any_cancelled(cancel) {
            return VerifyEnd::Cancelled;
        }
        let run = clk.run_with_stop(remaining, clock::ZeroStop::AlreadyExpired, |active_clk| {
            super::incumbent_from_heur_candidate(host.input(), candidate, active_clk)
        });
        host.charge(clk);
        if run.expired {
            return VerifyEnd::Expired;
        }
        if clock::CancelToken::any_cancelled(cancel) {
            return VerifyEnd::Cancelled;
        }
        if let Some(record) = run.value
            && host.accept(record).is_break()
        {
            break;
        }
    }

    VerifyEnd::Finished
}

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;
    use std::sync::Arc;

    use milp_core::clock;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;
    use milp_model::policy;
    use milp_testkit::test_model;

    use crate as search;
    use crate::branch::state;
    use crate::node_tasks::{self, candidates};

    struct Collect<'a> {
        ctx: &'a state::LevelContext,
        mip_policy: &'a policy::MipPolicy,
        stop_at: Option<u64>,
        // Cancelled while the first evaluation runs, when set.
        cancel_in_flight: Option<&'a clock::CancelToken>,
        charged: u32,
        accepted: usize,
        room: usize,
    }

    impl candidates::VerifyHost for Collect<'_> {
        fn remaining(&self, clk: &clock::DetClock) -> Option<u64> {
            self.stop_at
                .map(|stop| stop.saturating_sub(clk.spent_sub_ticks()))
        }

        fn input(&self) -> node_tasks::HeurEvalInput<'_> {
            if let Some(cancel) = self.cancel_in_flight {
                cancel.cancel();
            }
            node_tasks::HeurEvalInput {
                ctx: self.ctx,
                mip_policy: self.mip_policy,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                found_at_node: 0,
                found_work_sub_ticks: 0,
                discovery: search::Discovery::new(
                    heur::ExecutionStage::Tree,
                    metrics::Phase::TreeHeuristics,
                    0,
                ),
                cancel: None,
            }
        }

        fn charge(&mut self, _clk: &mut clock::DetClock) {
            self.charged += 1;
        }

        fn accept(&mut self, _record: search::IncumbentRecord) -> ControlFlow<()> {
            self.accepted += 1;
            if self.accepted == self.room {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }
    }
    // x + y >= 1 at least cost: (1, 1) and then (1, 0) are feasible, and each verifies.
    fn points() -> Vec<heur::PrimalCandidate> {
        [[1, 1], [1, 0]]
            .map(|point| heur::PrimalCandidate {
                values: point.map(number::Rational::from).to_vec(),
                objective: number::Rational::from(point.iter().sum::<i64>()),
                source: heur::CandidateSource::Rounding,
                rule: None,
            })
            .to_vec()
    }

    // Runs the loop on a fresh clock and returns why it ended, the evaluations charged, the
    // records accepted and the work spent.
    fn run(
        stop_at: Option<u64>,
        room: usize,
        cancel: Option<&clock::CancelToken>,
    ) -> (candidates::VerifyEnd, u32, usize, u64) {
        let problem = test_model! {
            vars: { x: bin, y: bin },
            rows: [[(x, 1), (y, 1)] >= 1],
            obj: min [(x, 1), (y, 1)],
        };
        let bundle = state::ProblemBundle::unreduced(Arc::new(problem)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip_policy = policy::MipPolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut host = Collect {
            ctx: &ctx,
            mip_policy: &mip_policy,
            stop_at,
            cancel_in_flight: cancel,
            charged: 0,
            accepted: 0,
            room,
        };
        let end = candidates::verify_candidates_bounded(&mut clk, points(), cancel, &mut host);

        (end, host.charged, host.accepted, clk.spent_sub_ticks())
    }

    // A verdict reached exactly at the stop is past it: the record is dropped, its work is still
    // charged and nothing after it is evaluated. One sub-tick more room keeps it.
    #[test]
    fn a_verdict_at_the_stop_is_dropped_and_one_before_it_is_kept() {
        let (end, charged, accepted, one) = run(None, 1, None);
        assert_eq!(
            (end, charged, accepted),
            (candidates::VerifyEnd::Finished, 1, 1)
        );
        assert!(one > 0);

        let (end, charged, accepted, spent) = run(Some(one), 2, None);
        assert_eq!(
            (end, charged, accepted, spent),
            (candidates::VerifyEnd::Expired, 1, 0, one)
        );
        let (end, charged, accepted, _) = run(Some(one + 1), 2, None);
        assert_eq!(
            (end, charged, accepted),
            (candidates::VerifyEnd::Expired, 2, 1)
        );
    }

    #[test]
    fn nothing_is_evaluated_once_the_stop_is_spent() {
        assert_eq!(
            run(Some(0), 2, None),
            (candidates::VerifyEnd::Expired, 0, 0, 0)
        );
        let (end, _, accepted, _) = run(None, 2, None);
        assert_eq!((end, accepted), (candidates::VerifyEnd::Finished, 2));
    }

    #[test]
    fn a_verdict_reached_after_a_cancellation_is_dropped() {
        let cancel = clock::CancelToken::new();
        let (end, charged, accepted, _) = run(None, 2, Some(&cancel));
        assert_eq!(
            (end, charged, accepted),
            (candidates::VerifyEnd::Cancelled, 1, 0)
        );
    }
}
