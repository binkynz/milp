//! Prefix-deterministic multi-round presolve pacer driven solely by [`clock::ClockView`].
//!
//! Tracks round yield across structural removals, bound/coefficient tightenings, record growth,
//! and implication credits. Model credits seed and update the EMA yield baseline, while
//! implication credits count toward `NoProgress`, `max_implication_only_rounds`, and staying
//! ungated during implication-productive rounds so genuinely stalling tails terminate cleanly.
//! All decisions depend only on cumulative spent work exposed via [`clock::ClockView`], never
//! on remaining global budget or wall-clock time.

use milp_core::clock;
use milp_model::policy;

use super::{clique, working};

/// Conservative cap on consecutive implication-only rounds lacking structural removals.
const DEFAULT_MAX_IMPLICATION_ONLY_ROUNDS: usize = 2;
/// Fixed-point numerator scale (`2^40`) for exact `u128` yield-per-work tracking.
const YIELD_RATE_SCALE: u128 = 1_u128 << 40;
/// Model-local floor (`4,096 WU`) before yield-per-work gating activates.
const DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS: u64 = 4_194_304;
/// Marginal yield-per-work ratio (per-mille of smoothed baseline) below which
/// expensive passes are gated for the following round (`150` = 15%).
const DEFAULT_EXPENSIVE_GATE_PER_MILLE: u64 = 150;

/// Returns `true` once a cancellation token fired or the active budget frame expired.
pub(super) fn interrupted(cancel: Option<&clock::CancelToken>, clock: &clock::DetClock) -> bool {
    clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired()
}

/// Charges one detection unit at every `stride`-th index and returns whether the frame then expired.
pub(super) fn tick_expired(idx: usize, stride: usize, clock: &mut clock::DetClock) -> bool {
    if !idx.is_multiple_of(stride) {
        return false;
    }
    clock.record(clock::CounterFamily::Detection, 1);
    clock.is_frame_expired()
}

/// Work units charged for scanning `len` packed entries: one per eight, and at least one.
pub(super) fn scan_units(len: usize) -> u64 {
    u64::try_from(len.div_ceil(8).max(1)).unwrap_or(1)
}

/// Configuration governing [`PresolvePacer`] stopping and expensive-pass gating thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PacerConfig {
    /// Minimum completed rounds before tail-yield stopping activates.
    pub min_rounds_before_least: usize,
    /// Per-mille removal floor for tail-yield termination.
    pub least_removed_per_mille: usize,
    /// Maximum consecutive rounds kept alive purely by implication credits.
    pub max_implication_only_rounds: usize,
    /// Model-local sub-tick floor per round before yield-per-work gating activates.
    pub min_work_for_yield_sub_ticks: u64,
    /// Marginal yield-per-work ratio (per-mille of smoothed baseline) below which
    /// expensive structural passes are gated for the next round.
    pub expensive_gate_per_mille: u64,
}

impl PacerConfig {
    /// Builds conservative defaults matching [`policy::PresolvePolicy`] and model-local `effort_base`.
    #[must_use]
    pub(super) fn from_policy(policy: policy::PresolvePolicy, effort_base: u64) -> Self {
        Self {
            min_rounds_before_least: policy.budget.min_rounds_before_least.as_usize(),
            least_removed_per_mille: policy.budget.least_removed_per_mille.get() as usize,
            max_implication_only_rounds: DEFAULT_MAX_IMPLICATION_ONLY_ROUNDS,
            min_work_for_yield_sub_ticks: effort_base
                .saturating_mul(1_024)
                .max(DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS),
            expensive_gate_per_mille: DEFAULT_EXPENSIVE_GATE_PER_MILLE,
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
        let clique_count = cliques.map_or(0, |c| c.cliques.records().len());
        Self {
            live_nnz: ws.total_live_nnz(),
            live_cols: ws.col_count_live(),
            records: ws.log.reductions(),
            bounds_tightened: ws.log.counts.bounds_tightened,
            coeffs_tightened: ws.log.counts.coeffs_tightened,
            indicators_reduced: ws.log.counts.special.indicators_reduced,
            cardinalities_reduced: ws.log.counts.special.cardinalities_reduced,
            probing_fixings: ws.log.counts.probing_fixings,
            implications: imp_edges
                .saturating_add(ws.cliques.weakened_rows.len())
                .saturating_add(clique_count),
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
    /// Whether expensive structural passes remain enabled for the next round.
    pub allow_expensive_next: bool,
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

/// Exact fixed-point credits-per-sub-tick ratio scaled by [`YIELD_RATE_SCALE`].
const fn yield_rate_q(credits: usize, elapsed_sub_ticks: u64) -> u128 {
    let work = if elapsed_sub_ticks == 0 {
        1_u128
    } else {
        elapsed_sub_ticks as u128
    };
    (credits as u128).saturating_mul(YIELD_RATE_SCALE) / work
}

/// Tracks multi-round presolve yield using [`clock::ClockView`] exclusively.
#[derive(Clone, Debug)]
pub(super) struct PresolvePacer {
    config: PacerConfig,
    implication_streak: usize,
    ema_yield_q: u128,
    expensive_gated: bool,
}

impl PresolvePacer {
    /// Creates a new pacer configured from `config`.
    #[must_use]
    pub(super) const fn new(config: PacerConfig) -> Self {
        Self {
            config,
            implication_streak: 0,
            ema_yield_q: 0,
            expensive_gated: false,
        }
    }

    /// Returns `true` when expensive structural passes are permitted in the current round.
    #[must_use]
    pub(super) const fn expensive_passes_enabled(&self) -> bool {
        !self.expensive_gated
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
        // Model credits alone seed and update `ema_yield_q` so one-time clique and
        // implication graph construction cannot inflate the baseline, while
        // `implication_credits` still count toward the current round's gate check,
        // `NoProgress`, and `max_implication_only_rounds`.
        let model_credits = removed_nnz
            .saturating_add(removed_cols.saturating_mul(4))
            .saturating_add(tightening_credits)
            .max(records_added);
        let total_credits = model_credits.saturating_add(implication_credits);

        let mut allow_expensive_next = !self.expensive_gated;
        if elapsed_sub_ticks >= self.config.min_work_for_yield_sub_ticks {
            let model_rate_q = yield_rate_q(model_credits, elapsed_sub_ticks);
            let gate_rate_q = yield_rate_q(total_credits, elapsed_sub_ticks);
            if self.ema_yield_q == 0 {
                if model_rate_q > 0 {
                    self.ema_yield_q = model_rate_q;
                }
            } else {
                let gate_thresh = self
                    .ema_yield_q
                    .saturating_mul(u128::from(self.config.expensive_gate_per_mille))
                    / 1_000;
                allow_expensive_next = structural_hit || gate_rate_q >= gate_thresh;
                self.ema_yield_q = self.ema_yield_q.saturating_add(model_rate_q) / 2;
            }
        }

        let decision = if !has_model_progress && implication_credits == 0 {
            self.implication_streak = 0;
            self.expensive_gated = true;
            PaceDecision::Stop(PaceStopReason::NoProgress)
        } else if completed_rounds < self.config.min_rounds_before_least || structural_hit {
            self.implication_streak = 0;
            self.expensive_gated = if structural_hit {
                false
            } else {
                !allow_expensive_next
            };
            PaceDecision::Continue
        } else if implication_credits > 0
            && self.config.least_removed_per_mille < 1_000
            && self.implication_streak < self.config.max_implication_only_rounds
        {
            self.implication_streak = self.implication_streak.saturating_add(1);
            self.expensive_gated = !allow_expensive_next;
            PaceDecision::Continue
        } else {
            self.implication_streak = 0;
            self.expensive_gated = true;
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
            allow_expensive_next: !self.expensive_gated,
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
            min_work_for_yield_sub_ticks: super::DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS,
            expensive_gate_per_mille: super::DEFAULT_EXPENSIVE_GATE_PER_MILLE,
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

    #[test]
    fn productive_round_two_after_high_yield_round_one_gates_then_recovers() {
        let mut pacer = super::PresolvePacer::new(super::PacerConfig {
            min_rounds_before_least: 1,
            least_removed_per_mille: 50,
            max_implication_only_rounds: 2,
            min_work_for_yield_sub_ticks: super::DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS,
            expensive_gate_per_mille: super::DEFAULT_EXPENSIVE_GATE_PER_MILLE,
        });
        let r0 = super::RoundSnapshot {
            live_nnz: 100_000,
            live_cols: 10_000,
            spent_sub_ticks: 0,
            ..super::RoundSnapshot::default()
        };
        // Round 1: high yield establishes a high EMA baseline.
        let r1 = super::RoundSnapshot {
            live_nnz: 94_000,
            live_cols: 9_800,
            implications: 1_000,
            spent_sub_ticks: 100_000 * 1_024,
            ..r0
        };
        assert_eq!(
            pacer.finish_round(1, r0, r1).decision,
            super::PaceDecision::Continue
        );
        // Round 2: heavy marginal-yield round with new implications gates expensive passes but continues.
        let r2 = super::RoundSnapshot {
            implications: 1_002,
            spent_sub_ticks: 200_000 * 1_024,
            ..r1
        };
        let p2 = pacer.finish_round(2, r1, r2);
        assert_eq!(p2.decision, super::PaceDecision::Continue);
        assert!(!p2.allow_expensive_next);
        assert!(!pacer.expensive_passes_enabled());
        // Round 3: productive follow-up cascade clears the gate and restores expensive passes.
        let r3 = super::RoundSnapshot {
            live_nnz: 88_000,
            live_cols: 9_500,
            spent_sub_ticks: 250_000 * 1_024,
            ..r2
        };
        let p3 = pacer.finish_round(3, r2, r3);
        assert_eq!(p3.decision, super::PaceDecision::Continue);
        assert!(p3.allow_expensive_next);
        assert!(pacer.expensive_passes_enabled());
    }

    #[test]
    fn expensive_gated_persists_across_short_rounds_until_full_work_clears_gate() {
        let mut pacer = super::PresolvePacer::new(super::PacerConfig {
            min_rounds_before_least: 5,
            least_removed_per_mille: 50,
            max_implication_only_rounds: 2,
            min_work_for_yield_sub_ticks: 4_194_304,
            expensive_gate_per_mille: 150,
        });
        let r0 = super::RoundSnapshot {
            live_nnz: 100_000,
            live_cols: 10_000,
            spent_sub_ticks: 0,
            ..super::RoundSnapshot::default()
        };
        // Round 1: high yield seeds EMA.
        let r1 = super::RoundSnapshot {
            live_nnz: 94_000,
            live_cols: 9_800,
            spent_sub_ticks: 100_000 * 1_024,
            ..r0
        };
        assert!(pacer.finish_round(1, r0, r1).allow_expensive_next);
        // Round 2: marginal full-work round gates expensive passes.
        let r2 = super::RoundSnapshot {
            live_nnz: 93_600,
            live_cols: 9_790,
            spent_sub_ticks: 150_000 * 1_024,
            ..r1
        };
        let p2 = pacer.finish_round(2, r1, r2);
        assert_eq!(p2.decision, super::PaceDecision::Continue);
        assert!(!p2.allow_expensive_next);
        assert!(!pacer.expensive_passes_enabled());
        // Round 3: short non-structural round must NOT clear expensive_gated.
        let r3 = super::RoundSnapshot {
            bounds_tightened: 2,
            spent_sub_ticks: r2.spent_sub_ticks + 1_024,
            ..r2
        };
        let p3 = pacer.finish_round(3, r2, r3);
        assert_eq!(p3.decision, super::PaceDecision::Continue);
        assert!(!p3.allow_expensive_next);
        assert!(!pacer.expensive_passes_enabled());
        // Round 4: full-work round clearing gate_thresh restores expensive passes.
        let r4 = super::RoundSnapshot {
            bounds_tightened: 1_000,
            spent_sub_ticks: r3.spent_sub_ticks + 10_000 * 1_024,
            ..r3
        };
        let p4 = pacer.finish_round(4, r3, r4);
        assert_eq!(p4.decision, super::PaceDecision::Continue);
        assert!(p4.allow_expensive_next);
        assert!(pacer.expensive_passes_enabled());
    }

    #[test]
    fn snapshot_counts_current_cliques_not_cumulative_extracted_total() {
        let mut b = milp_core::problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let tag = milp_core::problem::constraint::Origin::Model(
            milp_core::problem::constraint::Tag::new(0),
        );
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            milp_core::domain::Range::AtMost(1),
            tag,
        )
        .expect("row");
        b.objective(vec![(x0, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let ca = crate::clique::run(&mut ws, milp_core::space::Acceptance::Every, None, &mut clk)
            .expect("clique");
        let live_cliques = ca.cliques.records().len();
        let live_imps = ca.implications.edges().len();
        let snap1 = super::RoundSnapshot::capture(&ws, Some(&ca), clk.view());
        ws.log.counts.cliques_extracted = ws.log.counts.cliques_extracted.saturating_add(50);
        let snap2 = super::RoundSnapshot::capture(&ws, Some(&ca), clk.view());
        assert_eq!(snap1.implications, live_imps.saturating_add(live_cliques));
        assert_eq!(snap2.implications, snap1.implications);
    }

    #[test]
    fn round_one_clique_build_does_not_inflate_ema_or_gate_round_three() {
        let mut pacer = super::PresolvePacer::new(super::PacerConfig {
            min_rounds_before_least: 4,
            least_removed_per_mille: 50,
            max_implication_only_rounds: 2,
            min_work_for_yield_sub_ticks: super::DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS,
            expensive_gate_per_mille: super::DEFAULT_EXPENSIVE_GATE_PER_MILLE,
        });
        let r0 = super::RoundSnapshot {
            live_nnz: 100_000,
            live_cols: 10_000,
            spent_sub_ticks: 0,
            ..super::RoundSnapshot::default()
        };
        // Round 1: modest model yield (900 credits) plus large one-time clique/implication build.
        let r1 = super::RoundSnapshot {
            live_nnz: 99_500,
            live_cols: 9_950,
            bounds_tightened: 200,
            implications: 50_000,
            spent_sub_ticks: 50_000 * 1_024,
            ..r0
        };
        let p1 = pacer.finish_round(1, r0, r1);
        assert_eq!(p1.implication_credits, 50_000);
        assert_eq!(p1.decision, super::PaceDecision::Continue);
        assert!(p1.allow_expensive_next);
        assert!(pacer.expensive_passes_enabled());
        // Round 2: steady-state yield (710 credits, 0 new implications) is judged against Round 1's
        // model-only baseline and keeps Round 3 ungated.
        let r2 = super::RoundSnapshot {
            live_nnz: 99_100,
            live_cols: 9_910,
            bounds_tightened: 350,
            spent_sub_ticks: 100_000 * 1_024,
            ..r1
        };
        let p2 = pacer.finish_round(2, r1, r2);
        assert_eq!(p2.implication_credits, 0);
        assert_eq!(p2.decision, super::PaceDecision::Continue);
        assert!(p2.allow_expensive_next);
        assert!(pacer.expensive_passes_enabled());
        // Round 3: genuinely low yield (10 credits vs ~120 floor) still gates expensive passes.
        let r3 = super::RoundSnapshot {
            bounds_tightened: 360,
            spent_sub_ticks: 150_000 * 1_024,
            ..r2
        };
        let p3 = pacer.finish_round(3, r2, r3);
        assert_eq!(p3.decision, super::PaceDecision::Continue);
        assert!(!p3.allow_expensive_next);
        assert!(!pacer.expensive_passes_enabled());
    }

    #[test]
    fn default_policy_round_two_keeps_structure_open_with_model_and_implication_credits() {
        let mut pacer = super::PresolvePacer::new(super::PacerConfig {
            min_rounds_before_least: 2,
            least_removed_per_mille: 100,
            max_implication_only_rounds: 2,
            min_work_for_yield_sub_ticks: super::DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS,
            expensive_gate_per_mille: super::DEFAULT_EXPENSIVE_GATE_PER_MILLE,
        });
        let r0 = super::RoundSnapshot {
            live_nnz: 100_000,
            live_cols: 10_000,
            spent_sub_ticks: 0,
            ..super::RoundSnapshot::default()
        };
        // Round 1: 900 model credits + 50,000 one-time implications; EMA baseline seeds at 900.
        let r1 = super::RoundSnapshot {
            live_nnz: 99_500,
            live_cols: 9_950,
            bounds_tightened: 200,
            implications: 50_000,
            spent_sub_ticks: 50_000 * 1_024,
            ..r0
        };
        let p1 = pacer.finish_round(1, r0, r1);
        assert_eq!(p1.decision, super::PaceDecision::Continue);
        assert!(p1.allow_expensive_next);
        // Round 2: 100 model credits + 100 implication credits (200 total >= 135 gate floor).
        let r2 = super::RoundSnapshot {
            live_nnz: 99_400,
            implications: 50_100,
            spent_sub_ticks: 100_000 * 1_024,
            ..r1
        };
        let p2 = pacer.finish_round(2, r1, r2);
        assert_eq!(p2.implication_credits, 100);
        assert_eq!(p2.decision, super::PaceDecision::Continue);
        assert!(p2.allow_expensive_next);
        assert!(pacer.expensive_passes_enabled());
    }

    #[test]
    fn implication_only_full_work_round_leaves_unseeded_ema_zero_then_gates_against_model_ema() {
        let mut pacer = super::PresolvePacer::new(super::PacerConfig {
            min_rounds_before_least: 4,
            least_removed_per_mille: 50,
            max_implication_only_rounds: 2,
            min_work_for_yield_sub_ticks: super::DEFAULT_MIN_WORK_FOR_YIELD_SUB_TICKS,
            expensive_gate_per_mille: super::DEFAULT_EXPENSIVE_GATE_PER_MILLE,
        });
        let r0 = super::RoundSnapshot {
            live_nnz: 100_000,
            live_cols: 10_000,
            spent_sub_ticks: 0,
            ..super::RoundSnapshot::default()
        };
        // Round 1: full work with implication credits only must keep EMA unseeded and ungated.
        let r1 = super::RoundSnapshot {
            implications: 500,
            spent_sub_ticks: 50_000 * 1_024,
            ..r0
        };
        let p1 = pacer.finish_round(1, r0, r1);
        assert_eq!(p1.decision, super::PaceDecision::Continue);
        assert!(p1.allow_expensive_next);
        assert_eq!(pacer.ema_yield_q, 0);
        // Round 2: model progress (700 credits) seeds EMA.
        let r2 = super::RoundSnapshot {
            live_nnz: 99_500,
            live_cols: 9_950,
            spent_sub_ticks: 100_000 * 1_024,
            ..r1
        };
        let p2 = pacer.finish_round(2, r1, r2);
        assert_eq!(p2.decision, super::PaceDecision::Continue);
        assert!(p2.allow_expensive_next);
        assert!(pacer.ema_yield_q > 0);
        // Round 3: implication-only round (200 >= 105 floor) stays ungated and halves EMA.
        let r3 = super::RoundSnapshot {
            implications: 700,
            spent_sub_ticks: 150_000 * 1_024,
            ..r2
        };
        let p3 = pacer.finish_round(3, r2, r3);
        assert_eq!(p3.decision, super::PaceDecision::Continue);
        assert!(p3.allow_expensive_next);
        // Round 4: implication-only round (10 < 52 floor) gates expensive passes while continuing.
        let r4 = super::RoundSnapshot {
            implications: 710,
            spent_sub_ticks: 200_000 * 1_024,
            ..r3
        };
        let p4 = pacer.finish_round(4, r3, r4);
        assert_eq!(p4.decision, super::PaceDecision::Continue);
        assert!(!p4.allow_expensive_next);
        assert!(!pacer.expensive_passes_enabled());
    }
}
