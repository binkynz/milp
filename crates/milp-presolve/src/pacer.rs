//! Prefix-deterministic multi-round presolve pacer driven solely by [`clock::ClockView`].
//!
//! Tracks round yield across structural removals, bound/coefficient tightenings, record growth,
//! and implication credits so rounds making productive implication progress are not halted
//! prematurely while genuinely stalling tails terminate cleanly. All decisions depend only on
//! cumulative spent work exposed via [`clock::ClockView`], never on remaining global budget or
//! wall-clock time.

use milp_core::clock;
use milp_model::policy;

use super::{clique, working};

/// Conservative cap on consecutive implication-only rounds lacking structural removals.
const DEFAULT_MAX_IMPLICATION_ONLY_ROUNDS: usize = 2;

/// Configuration governing [`PresolvePacer`] stopping thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PacerConfig {
    /// Minimum completed rounds before tail-yield stopping activates.
    pub min_rounds_before_least: usize,
    /// Per-mille removal floor for tail-yield termination.
    pub least_removed_per_mille: usize,
    /// Maximum consecutive rounds kept alive purely by implication credits.
    pub max_implication_only_rounds: usize,
}

impl PacerConfig {
    /// Builds conservative defaults matching [`policy::PresolvePolicy`].
    #[must_use]
    pub(super) fn from_policy(policy: policy::PresolvePolicy) -> Self {
        Self {
            min_rounds_before_least: policy.budget.min_rounds_before_least.as_usize(),
            least_removed_per_mille: policy.budget.least_removed_per_mille.get() as usize,
            max_implication_only_rounds: DEFAULT_MAX_IMPLICATION_ONLY_ROUNDS,
        }
    }
}

/// Cumulative counters captured at a round boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RoundSnapshot {
    /// Live nonzeros across linear, indicator, and cardinality rows.
    pub live_nnz: usize,
    /// Count of uneliminated columns.
    pub live_cols: usize,
    /// Number of emitted reduction records.
    pub records: usize,
    /// Cumulative bound tightenings.
    pub bounds_tightened: usize,
    /// Cumulative coefficient tightenings.
    pub coeffs_tightened: usize,
    /// Cumulative indicator reductions.
    pub indicators_reduced: usize,
    /// Cumulative cardinality reductions.
    pub cardinalities_reduced: usize,
    /// Cumulative probing fixings.
    pub probing_fixings: usize,
    /// Cumulative implication-edge and clique-guard credits.
    pub implications: usize,
    /// Cumulative deterministic sub-ticks read from [`clock::ClockView`].
    pub spent_sub_ticks: u64,
}

impl RoundSnapshot {
    /// Captures a deterministic snapshot from `ws`, optional `cliques`, and `view`.
    #[must_use]
    pub(super) fn capture(
        ws: &working::Working,
        cliques: Option<&clique::CliqueAnalysis>,
        view: clock::ClockView<'_>,
    ) -> Self {
        let imp_edges = cliques.map_or(0, |c| c.implications.edges().len());
        Self {
            live_nnz: ws.total_live_nnz(),
            live_cols: ws.col_count_live(),
            records: ws.log.records.len(),
            bounds_tightened: ws.log.counts.bounds_tightened,
            coeffs_tightened: ws.log.counts.coeffs_tightened,
            indicators_reduced: ws.log.counts.special.indicators_reduced,
            cardinalities_reduced: ws.log.counts.special.cardinalities_reduced,
            probing_fixings: ws.log.counts.probing_fixings,
            implications: imp_edges
                .saturating_add(ws.cliques.weakened_rows.len())
                .saturating_add(ws.log.counts.cliques_extracted),
            spent_sub_ticks: view.spent_sub_ticks(),
        }
    }
}

/// Reason the pacer recommended terminating the presolve round loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PaceStopReason {
    /// Round produced zero structural removals, records, tightenings, or implication credits.
    NoProgress,
    /// Removal tail stayed below the configured per-mille floor after minimum rounds.
    TailYield,
}

/// Decision returned after evaluating one completed presolve round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PaceDecision {
    /// Continue executing subsequent presolve rounds.
    Continue,
    /// Stop the round loop cleanly with the given reason.
    Stop(PaceStopReason),
}

/// Per-round progress summary computed by [`PresolvePacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RoundProgress {
    /// Net removed live nonzeros.
    pub removed_nnz: usize,
    /// Net removed live columns.
    pub removed_cols: usize,
    /// New reduction records appended this round.
    pub records_added: usize,
    /// New bound, coefficient, indicator, cardinality, or probing credits.
    pub tightening_credits: usize,
    /// New implication-graph or clique credits.
    pub implication_credits: usize,
    /// Per-mille share of nonzeros removed this round.
    pub removed_nnz_per_mille: usize,
    /// Per-mille share of live columns removed this round.
    pub removed_cols_per_mille: usize,
    /// Deterministic sub-ticks elapsed during this round via [`clock::ClockView`].
    pub elapsed_sub_ticks: u64,
    /// Continuation or stop recommendation.
    pub decision: PaceDecision,
}

impl RoundProgress {
    /// Returns `true` when the round modified the working model.
    #[must_use]
    pub(super) const fn modified_model(self) -> bool {
        self.records_added > 0
            || self.removed_nnz > 0
            || self.removed_cols > 0
            || self.tightening_credits > 0
    }
}

/// Tracks multi-round presolve yield using [`clock::ClockView`] exclusively.
#[derive(Clone, Debug)]
pub(super) struct PresolvePacer {
    config: PacerConfig,
    implication_streak: usize,
}

impl PresolvePacer {
    /// Creates a new pacer configured from `config`.
    #[must_use]
    pub(super) const fn new(config: PacerConfig) -> Self {
        Self {
            config,
            implication_streak: 0,
        }
    }

    /// Evaluates one completed round from `before` to `after` after `completed_rounds` rounds.
    pub(super) fn finish_round(
        &mut self,
        completed_rounds: usize,
        before: RoundSnapshot,
        after: RoundSnapshot,
    ) -> RoundProgress {
        let removed_nnz = before.live_nnz.saturating_sub(after.live_nnz);
        let removed_cols = before.live_cols.saturating_sub(after.live_cols);
        let records_added = after.records.saturating_sub(before.records);
        let tightening_credits = after
            .bounds_tightened
            .saturating_sub(before.bounds_tightened)
            .saturating_add(
                after
                    .coeffs_tightened
                    .saturating_sub(before.coeffs_tightened),
            )
            .saturating_add(
                after
                    .indicators_reduced
                    .saturating_sub(before.indicators_reduced),
            )
            .saturating_add(
                after
                    .cardinalities_reduced
                    .saturating_sub(before.cardinalities_reduced),
            )
            .saturating_add(after.probing_fixings.saturating_sub(before.probing_fixings));
        let implication_credits = after.implications.saturating_sub(before.implications);
        let removed_nnz_per_mille = removed_nnz
            .saturating_mul(1_000)
            .checked_div(before.live_nnz.max(1))
            .unwrap_or(0);
        let removed_cols_per_mille = removed_cols
            .saturating_mul(1_000)
            .checked_div(before.live_cols.max(1))
            .unwrap_or(0);
        let elapsed_sub_ticks = after.spent_sub_ticks.saturating_sub(before.spent_sub_ticks);

        let structural_hit = removed_nnz_per_mille >= self.config.least_removed_per_mille
            || removed_cols_per_mille >= self.config.least_removed_per_mille;
        let has_model_progress =
            removed_nnz > 0 || removed_cols > 0 || records_added > 0 || tightening_credits > 0;

        let decision = if !has_model_progress && implication_credits == 0 {
            self.implication_streak = 0;
            PaceDecision::Stop(PaceStopReason::NoProgress)
        } else if completed_rounds < self.config.min_rounds_before_least || structural_hit {
            self.implication_streak = 0;
            PaceDecision::Continue
        } else if implication_credits > 0
            && self.config.least_removed_per_mille < 1_000
            && self.implication_streak < self.config.max_implication_only_rounds
        {
            self.implication_streak = self.implication_streak.saturating_add(1);
            PaceDecision::Continue
        } else {
            self.implication_streak = 0;
            PaceDecision::Stop(PaceStopReason::TailYield)
        };

        RoundProgress {
            removed_nnz,
            removed_cols,
            records_added,
            tightening_credits,
            implication_credits,
            removed_nnz_per_mille,
            removed_cols_per_mille,
            elapsed_sub_ticks,
            decision,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    fn config() -> super::PacerConfig {
        super::PacerConfig {
            min_rounds_before_least: 1,
            least_removed_per_mille: 5,
            max_implication_only_rounds: 2,
        }
    }

    #[test]
    fn implication_credits_prevent_premature_stop_then_cap_grace_rounds() {
        let mut pacer = super::PresolvePacer::new(config());
        let base = super::RoundSnapshot {
            live_nnz: 1_000,
            live_cols: 100,
            ..super::RoundSnapshot::default()
        };
        let with_imp_1 = super::RoundSnapshot {
            implications: 4,
            spent_sub_ticks: 1_024,
            ..base
        };
        let p1 = pacer.finish_round(1, base, with_imp_1);
        assert_eq!(p1.implication_credits, 4);
        assert_eq!(p1.decision, super::PaceDecision::Continue);

        let with_imp_2 = super::RoundSnapshot {
            implications: 6,
            spent_sub_ticks: 2_048,
            ..base
        };
        assert_eq!(
            pacer.finish_round(2, with_imp_1, with_imp_2).decision,
            super::PaceDecision::Continue
        );

        let with_imp_3 = super::RoundSnapshot {
            implications: 8,
            spent_sub_ticks: 3_072,
            ..base
        };
        assert_eq!(
            pacer.finish_round(3, with_imp_2, with_imp_3).decision,
            super::PaceDecision::Stop(super::PaceStopReason::TailYield)
        );
    }

    #[test]
    fn stalling_round_stops_with_no_progress() {
        let mut pacer = super::PresolvePacer::new(config());
        let snap = super::RoundSnapshot {
            live_nnz: 500,
            live_cols: 50,
            records: 3,
            spent_sub_ticks: 4_096,
            ..super::RoundSnapshot::default()
        };
        let progress = pacer.finish_round(2, snap, snap);
        assert_eq!(
            progress.decision,
            super::PaceDecision::Stop(super::PaceStopReason::NoProgress)
        );
        assert!(!progress.modified_model());
    }

    #[test]
    fn prefix_determinism_holds_across_distinct_outer_stop_limits() {
        let run_trace = |outer_limit: u64| {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut stop = clk.push_stop_frame_sub_ticks(outer_limit);
            let mut pacer = super::PresolvePacer::new(config());
            let mut snaps = vec![super::RoundSnapshot {
                live_nnz: 1_000,
                live_cols: 200,
                spent_sub_ticks: stop.view().spent_sub_ticks(),
                ..super::RoundSnapshot::default()
            }];
            let deltas = [(10_usize, 1_usize, 0_usize), (0, 0, 3), (0, 0, 0)];
            let mut decisions = Vec::new();
            for (idx, (nnz_drop, col_drop, imp_gain)) in deltas.into_iter().enumerate() {
                stop.record(clock::CounterFamily::Scan, 64);
                let prev = *snaps.last().unwrap_or(&super::RoundSnapshot::default());
                let next = super::RoundSnapshot {
                    live_nnz: prev.live_nnz.saturating_sub(nnz_drop),
                    live_cols: prev.live_cols.saturating_sub(col_drop),
                    implications: prev.implications.saturating_add(imp_gain),
                    spent_sub_ticks: stop.view().spent_sub_ticks(),
                    ..prev
                };
                decisions.push(pacer.finish_round(idx + 1, prev, next).decision);
                snaps.push(next);
            }
            decisions
        };

        assert_eq!(run_trace(10_000), run_trace(1_000_000));
        assert_eq!(run_trace(1_000_000), run_trace(u64::MAX / 2));
    }
}
