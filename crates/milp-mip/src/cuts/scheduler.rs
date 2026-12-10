//! Cut-loop controller, smooth `DetClock` + dual-bound ROI adaptation, and family work budgeting.
//!
//! Coordinates root and tree-node cutting-plane rounds using shared monotonic `(cuts_rem,
//! nnz_rem, work_rem)` budgets, smooth row-count ROI scaling (zero rectangular row walls),
//! deterministic per-family work floors reserving budget for auxiliary separators, stagnation
//! strategy escalation, single-increment `zero_rounds` merging across workers, and clean
//! flag-zeroing transitions into branching.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.

use std::collections::BTreeMap;

use milp_exact::number;

use crate::cuts::{cut, settings};
use crate::policy;

/// Minimum deterministic work floor reserved for each active auxiliary cutting-plane family so
/// downstream generators are never starved by earlier expensive passes.
pub const MIN_FAMILY_FLOOR_WORK: u64 = 128;

const SMOOTH_ROI_PIVOT_ROWS: u128 = 2_000;
const MIN_ROI_PPM: u64 = 250_000; // 0.25 floor in parts per million
const PRIMARY_FAMILY_SHARE_NUM: u64 = 3;
const PRIMARY_FAMILY_SHARE_DEN: u64 = 10;

/// Search context governing cut-loop pass intensity and smooth tail-off limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Root relaxation separation loop before branching begins.
    Root,
    /// Search-tree node separation pass at tree `depth`.
    TreeNode {
        /// Zero-based search-tree depth.
        depth: u32,
    },
}

/// Shared monotonic resource budget `(cuts_remaining, nnz_remaining, work_remaining)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundBudget {
    /// Remaining accepted cuts permitted in this round.
    pub cuts_remaining: usize,
    /// Remaining matrix non-zeros permitted across accepted cuts.
    pub nnz_remaining: usize,
    /// Remaining deterministic `DetClock` sub-ticks allotted to separation work.
    pub work_remaining: u64,
}

impl RoundBudget {
    /// Creates a new [`RoundBudget`].
    #[must_use]
    pub const fn new(cuts_remaining: usize, nnz_remaining: usize, work_remaining: u64) -> Self {
        Self {
            cuts_remaining,
            nnz_remaining,
            work_remaining,
        }
    }

    /// Deducts committed cuts, nonzeros, and work monotonically (saturating at zero).
    pub fn consume(&mut self, cuts: usize, nnz: usize, work: u64) {
        self.cuts_remaining = self.cuts_remaining.saturating_sub(cuts);
        self.nnz_remaining = self.nnz_remaining.saturating_sub(nnz);
        self.work_remaining = self.work_remaining.saturating_sub(work);
    }

    /// Returns `true` when cuts or work budget has reached zero.
    #[must_use]
    pub const fn exhausted(&self) -> bool {
        self.cuts_remaining == 0 || self.work_remaining == 0
    }
}

/// Reasons a cutting-plane loop cleanly stops and hands off control to Branch-and-Cut.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Master cuts switch disabled or problem ineligible (e.g., node depth > limit).
    Disabled,
    /// Maximum configured root or node rounds reached smoothly.
    MaxRounds,
    /// No active family separated any violated cut in this pass.
    NoCutsFound,
    /// Work-normalized relative dual-bound gain fell below the configured ROI threshold.
    TailOff,
    /// Shared deterministic work, cut-count, or nonzero budget exhausted.
    BudgetExhausted,
    /// Cooperative cancellation flag observed.
    Cancelled,
}

/// Clean handoff state produced when transitioning out of cutting planes into branching.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchTransition {
    /// Always `false` upon transition so downstream branching sees separation flags zeroed.
    pub cuts_active: bool,
    /// Why the cut loop terminated.
    pub reason: StopReason,
    /// Total rounds completed in this controller lifetime.
    pub rounds_completed: u32,
    /// Cumulative cuts applied across rounds.
    pub total_cuts_applied: usize,
    /// Final escalation strategy reached before handoff.
    pub final_strategy: policy::CutStrategy,
}

/// Decision returned by [`CutLoopController::record_round`] after evaluating ROI and budgets.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutLoopDecision {
    /// Continue with another separation round under updated strategy and budget.
    Continue {
        /// Escalated or maintained separation strategy for the next pass.
        strategy: policy::CutStrategy,
        /// Per-round budget allocated for the next pass.
        next_budget: RoundBudget,
    },
    /// Conclude cutting planes and hand off cleanly to Branch-and-Cut.
    Stop(BranchTransition),
}

/// Worker-local cutting-plane round summary emitted at epoch barriers for deterministic merge.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerRoundSummary {
    /// Cuts applied by this worker during the barrier epoch.
    pub cuts_applied: usize,
    /// Matrix non-zeros added by this worker during the barrier epoch.
    pub nnz_applied: usize,
    /// Deterministic separation work ticks charged by this worker during the barrier epoch.
    pub work_spent: u64,
    /// Rounds executed in this epoch (`0` or `>= 1`).
    pub rounds_completed: u32,
}

impl WorkerRoundSummary {
    /// Creates a [`WorkerRoundSummary`] emitted at an epoch synchronization barrier.
    #[must_use]
    pub const fn new(
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        rounds_completed: u32,
    ) -> Self {
        Self {
            cuts_applied,
            nnz_applied,
            work_spent,
            rounds_completed,
        }
    }
}

/// Shared cross-round state tracking cumulative ROI, zero-cut stagnation, and budget ledger.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutSchedulerState {
    /// Active cutting-plane strategy (may escalate smoothly upon stagnation).
    pub strategy: policy::CutStrategy,
    /// Cumulative rounds executed in the current context.
    pub rounds_completed: u32,
    /// Consecutive zero-applied-cut passes (`incremented at most once per epoch/round`).
    pub zero_rounds: u32,
    /// Consecutive dual-bound tail-off rounds below ROI threshold.
    pub stagnant_rounds: u32,
    /// Total cuts applied so far.
    pub total_cuts_applied: usize,
    /// Total non-zeros applied so far.
    pub total_nnz_applied: usize,
    /// Total deterministic separation work spent so far.
    pub total_work_spent: u64,
    /// Latest exact or rationalized dual bound recorded after resolving LP.
    pub last_bound: Option<number::Rational>,
    /// Flag cleared to `false` when transitioning to branching.
    pub cuts_active: bool,
}

impl CutSchedulerState {
    /// Creates initial [`CutSchedulerState`] for `strategy`.
    #[must_use]
    pub const fn new(strategy: policy::CutStrategy) -> Self {
        Self {
            strategy,
            rounds_completed: 0,
            zero_rounds: 0,
            stagnant_rounds: 0,
            total_cuts_applied: 0,
            total_nnz_applied: 0,
            total_work_spent: 0,
            last_bound: None,
            cuts_active: true,
        }
    }
}

/// Smooth dual-bound ROI and `DetClock`-budgeted cutting-plane loop controller.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CutLoopController {
    cfg: settings::CutSettings,
    mode: ContextMode,
    row_count: usize,
    col_count: usize,
    root_lp_work: u64,
    remaining_total_work: u64,
    state: CutSchedulerState,
    roi_factor_ppm: u64,
}

impl CutLoopController {
    /// Constructs a [`CutLoopController`] calibrated smoothly against formulation size and `root_lp_work`.
    #[must_use]
    pub fn new(
        policy: policy::CutsPolicy,
        mode: ContextMode,
        row_count: usize,
        col_count: usize,
        root_lp_work: u64,
        initial_bound: Option<number::Rational>,
    ) -> Self {
        let cfg = settings::CutSettings::from_policy(policy);
        let roi_factor_ppm = smooth_row_roi_ppm(row_count);
        let floor_work = policy.work_cap_floor.sub_ticks();
        let mult_work = root_lp_work.saturating_mul(u64::from(policy.work_cap_multiple.get()));
        let raw_work = floor_work.max(mult_work);
        let scaled_work = raw_work.saturating_mul(roi_factor_ppm) / 1_000_000;
        let remaining_total_work = scaled_work.max(MIN_FAMILY_FLOOR_WORK);

        let mut state = CutSchedulerState::new(policy.strategy);
        state.last_bound = initial_bound;
        state.cuts_active = Self::is_eligible(policy, mode);

        Self {
            cfg,
            mode,
            row_count,
            col_count,
            root_lp_work,
            remaining_total_work,
            state,
            roi_factor_ppm,
        }
    }

    /// Returns whether cutting planes should execute at all under `(policy, mode)`.
    #[must_use]
    pub const fn is_eligible(policy: policy::CutsPolicy, mode: ContextMode) -> bool {
        if !policy.enabled.is_on() {
            return false;
        }
        match mode {
            ContextMode::Root => policy.root_rounds.get() > 0,
            ContextMode::TreeNode { depth } => {
                policy.node_rounds.get() > 0 && depth <= policy.node_max_depth.get()
            }
        }
    }

    /// Returns the smooth ROI factor in parts per million `[250_000 ..= 1_000_000]`.
    #[must_use]
    pub const fn roi_factor_ppm(&self) -> u64 {
        self.roi_factor_ppm
    }

    /// Returns the maximum smoothed round count allowed for this context.
    #[must_use]
    pub fn effective_max_rounds(&self) -> u32 {
        let base = match self.mode {
            ContextMode::Root => self.cfg.policy.root_rounds.get(),
            ContextMode::TreeNode { .. } => self.cfg.policy.node_rounds.get(),
        };
        if base == 0 {
            return 0;
        }
        let scaled = u64::from(base).saturating_mul(self.roi_factor_ppm) / 1_000_000;

        u32::try_from(scaled).unwrap_or(base).max(1)
    }

    /// Returns the current round [`RoundBudget`] combining smooth ROI scaling, cut cap, and
    /// nonzero limits without any abrupt row-count cutoffs.
    #[must_use]
    pub fn next_round_budget(&self) -> RoundBudget {
        if !self.state.cuts_active || self.remaining_total_work == 0 {
            return RoundBudget::new(0, 0, 0);
        }
        let max_cuts_base = usize::try_from(self.cfg.policy.budget_cuts_cap.get()).unwrap_or(256);
        let cuts_scaled = (max_cuts_base
            .saturating_mul(usize::try_from(self.roi_factor_ppm).unwrap_or(1_000_000))
            / 1_000_000)
            .max(1);
        let nnz_cap = self
            .row_count
            .max(1)
            .saturating_add(self.col_count)
            .saturating_mul(usize::try_from(self.cfg.policy.budget_nnz_mult.get()).unwrap_or(8));

        let rounds_left = u64::from(
            self.effective_max_rounds()
                .saturating_sub(self.state.rounds_completed)
                .max(1),
        );
        let per_round_work =
            (self.remaining_total_work / rounds_left).max(self.remaining_total_work.min(
                MIN_FAMILY_FLOOR_WORK.saturating_mul(u64::from(self.cfg.families.count().max(1))),
            ));

        RoundBudget::new(cuts_scaled, nnz_cap.max(1), per_round_work)
    }

    /// Allocates deterministic per-family work budgets across active separators in `families`,
    /// reserving at least `MIN_FAMILY_FLOOR_WORK` per active family (while tapering primary
    /// knapsack/MIR/clique consumers proportionally) so downstream families (`Flow`, `StrongCg`,
    /// `Implied`, `Cglp`) never suffer budget starvation.
    #[must_use]
    pub fn allocate_family_budgets(
        &self,
        families: settings::FamilyMask,
        total_round_work: u64,
    ) -> BTreeMap<cut::SeparatorSlot, u64> {
        let active: Vec<cut::SeparatorSlot> = cut::SeparatorSlot::ALL
            .into_iter()
            .filter(|&slot| families.contains(slot))
            .collect();
        let mut alloc = BTreeMap::new();
        if active.is_empty() || total_round_work == 0 {
            return alloc;
        }
        let n = u64::try_from(active.len()).unwrap_or(1);
        let per_floor = (total_round_work / n).min(MIN_FAMILY_FLOOR_WORK);
        let reserved = per_floor.saturating_mul(n);
        let rem = total_round_work.saturating_sub(reserved);

        // Smooth distribution: divide surplus proportionally with modest weighting toward
        // earlier/core separation families while keeping every active family funded.
        let mut weights: Vec<u64> = Vec::with_capacity(active.len());
        let mut weight_sum = 0_u64;
        for &slot in &active {
            let w = match slot {
                cut::SeparatorSlot::Mir
                | cut::SeparatorSlot::Knapsack
                | cut::SeparatorSlot::Gomory => PRIMARY_FAMILY_SHARE_NUM.max(1),
                cut::SeparatorSlot::Flow
                | cut::SeparatorSlot::Cglp
                | cut::SeparatorSlot::StrongCg => PRIMARY_FAMILY_SHARE_NUM.saturating_sub(1).max(1),
                cut::SeparatorSlot::Clique
                | cut::SeparatorSlot::ZeroHalf
                | cut::SeparatorSlot::Implied => PRIMARY_FAMILY_SHARE_DEN / 5,
            };
            weights.push(w);
            weight_sum = weight_sum.saturating_add(w);
        }

        let mut distributed = 0_u64;
        for (idx, (&slot, &w)) in active.iter().zip(&weights).enumerate() {
            let extra = if idx + 1 == active.len() {
                rem.saturating_sub(distributed)
            } else {
                let share = rem.saturating_mul(w) / weight_sum.max(1);
                distributed = distributed.saturating_add(share);
                share
            };
            alloc.insert(slot, per_floor.saturating_add(extra));
        }

        alloc
    }

    /// Evaluates one completed separation round and decides whether to continue or cleanly transition
    /// into branching with `cuts_active == false`.
    pub fn record_round(
        &mut self,
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        cancelled: bool,
    ) -> CutLoopDecision {
        if cancelled {
            return CutLoopDecision::Stop(self.finish(StopReason::Cancelled));
        }
        if !self.state.cuts_active {
            return CutLoopDecision::Stop(self.finish(StopReason::Disabled));
        }

        self.state.rounds_completed = self.state.rounds_completed.saturating_add(1);
        self.state.total_cuts_applied = self.state.total_cuts_applied.saturating_add(cuts_applied);
        self.state.total_nnz_applied = self.state.total_nnz_applied.saturating_add(nnz_applied);
        self.state.total_work_spent = self.state.total_work_spent.saturating_add(work_spent);
        self.remaining_total_work = self.remaining_total_work.saturating_sub(work_spent);

        if cuts_applied == 0 {
            self.state.zero_rounds = self.state.zero_rounds.saturating_add(1);
            return CutLoopDecision::Stop(self.finish(StopReason::NoCutsFound));
        }
        self.state.zero_rounds = 0;

        let tail_off = self.evaluate_tail_off(work_spent, new_bound, incumbent_bound);
        if let Some(b) = new_bound {
            self.state.last_bound = Some(b.clone());
        }

        if tail_off {
            self.state.stagnant_rounds = self.state.stagnant_rounds.saturating_add(1);
            if self.state.stagnant_rounds >= self.cfg.policy.stagnation_rounds.get() {
                return CutLoopDecision::Stop(self.finish(StopReason::TailOff));
            }
            self.state.strategy = escalate_strategy(self.state.strategy);
        } else {
            self.state.stagnant_rounds = 0;
        }

        if self.state.rounds_completed >= self.effective_max_rounds() {
            return CutLoopDecision::Stop(self.finish(StopReason::MaxRounds));
        }
        if self.remaining_total_work == 0 {
            return CutLoopDecision::Stop(self.finish(StopReason::BudgetExhausted));
        }

        CutLoopDecision::Continue {
            strategy: self.state.strategy,
            next_budget: self.next_round_budget(),
        }
    }

    /// Merges synchronized worker round summaries into `dst` at a deterministic epoch barrier.
    ///
    /// Aggregates total cuts, nonzeros, and work across workers and advances `dst.zero_rounds` by
    /// **at most 1** per round/epoch rather than summing worker round counts.
    pub fn merge_workers(dst: &mut CutSchedulerState, workers: &[WorkerRoundSummary]) {
        let mut total_cuts = 0_usize;
        let mut total_nnz = 0_usize;
        let mut total_work = 0_u64;
        let mut any_rounds = false;

        for w in workers {
            total_cuts = total_cuts.saturating_add(w.cuts_applied);
            total_nnz = total_nnz.saturating_add(w.nnz_applied);
            total_work = total_work.saturating_add(w.work_spent);
            if w.rounds_completed > 0 {
                any_rounds = true;
            }
        }

        if !any_rounds {
            return;
        }

        dst.rounds_completed = dst.rounds_completed.saturating_add(1);
        dst.total_cuts_applied = dst.total_cuts_applied.saturating_add(total_cuts);
        dst.total_nnz_applied = dst.total_nnz_applied.saturating_add(total_nnz);
        dst.total_work_spent = dst.total_work_spent.saturating_add(total_work);
        if total_cuts == 0 {
            dst.zero_rounds = dst.zero_rounds.saturating_add(1);
        } else {
            dst.zero_rounds = 0;
        }
    }

    /// Returns read-only snapshot of current controller state.
    #[must_use]
    pub const fn state(&self) -> &CutSchedulerState {
        &self.state
    }

    /// Returns smooth work-normalized relative gain check across both Root and TreeNode modes.
    fn evaluate_tail_off(
        &self,
        work_spent: u64,
        new_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
    ) -> bool {
        let (Some(prev), Some(curr)) = (&self.state.last_bound, new_bound) else {
            return false;
        };
        let gain = curr.to_f64_lossy() - prev.to_f64_lossy();
        if !gain.is_finite() || gain <= 0.0 {
            return true;
        }
        let denom = match incumbent_bound {
            Some(inc) => (inc.to_f64_lossy() - prev.to_f64_lossy())
                .abs()
                .max(prev.to_f64_lossy().abs())
                .max(1.0),
            None => prev.to_f64_lossy().abs().max(1.0),
        };
        let rel_gain = gain / denom;
        let base_req = f64::from(self.cfg.policy.tail_off_rel_ppm.get()) * 1e-6;
        let work_ratio = if self.root_lp_work > 0 {
            ((work_spent as f64) / (self.root_lp_work as f64)).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let threshold = match self.cfg.policy.tail_off_mode {
            policy::CutTailOffMode::FixedRelative => base_req,
            policy::CutTailOffMode::ScaleAwareRelative => {
                base_req
                    * (f64::from(u32::try_from(self.roi_factor_ppm).unwrap_or(500_000))
                        / 1_000_000.0)
                    * work_ratio.sqrt()
            }
        };

        rel_gain < threshold
    }

    fn finish(&mut self, reason: StopReason) -> BranchTransition {
        self.state.cuts_active = false;
        BranchTransition {
            cuts_active: false,
            reason,
            rounds_completed: self.state.rounds_completed,
            total_cuts_applied: self.state.total_cuts_applied,
            final_strategy: self.state.strategy,
        }
    }
}

/// Smooth continuously decreasing ROI factor in ppm (`1_000_000 * pivot / (pivot + rows)` clamped
/// above `MIN_ROI_PPM`), eliminating abrupt step cliffs across 500 / 1_500 / 3_000+ rows.
#[must_use]
pub fn smooth_row_roi_ppm(row_count: usize) -> u64 {
    let rows = u128::try_from(row_count).unwrap_or(u128::MAX);
    let num = SMOOTH_ROI_PIVOT_ROWS.saturating_mul(1_000_000);
    let den = SMOOTH_ROI_PIVOT_ROWS.saturating_add(rows).max(1);
    let scaled = u64::try_from(num / den).unwrap_or(MIN_ROI_PPM);

    scaled.clamp(MIN_ROI_PPM, 1_000_000)
}

const fn escalate_strategy(current: policy::CutStrategy) -> policy::CutStrategy {
    match current {
        policy::CutStrategy::Conservative => policy::CutStrategy::Balanced,
        policy::CutStrategy::Balanced | policy::CutStrategy::Aggressive => {
            policy::CutStrategy::Aggressive
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cuts::scheduler;
    use crate::policy;

    #[test]
    fn smooth_roi_factor_tapers_monotonically_without_row_cliffs() {
        let at_500 = scheduler::smooth_row_roi_ppm(500);
        let at_1500 = scheduler::smooth_row_roi_ppm(1_500);
        let at_1850 = scheduler::smooth_row_roi_ppm(1_850);
        let at_1851 = scheduler::smooth_row_roi_ppm(1_851);
        let at_2500 = scheduler::smooth_row_roi_ppm(2_500);
        let at_2501 = scheduler::smooth_row_roi_ppm(2_501);
        let at_3000 = scheduler::smooth_row_roi_ppm(3_000);

        assert!(at_500 > at_1500);
        assert!(at_1500 > at_1850);
        assert!(at_1850 - at_1851 <= 500);
        assert!(at_2500 - at_2501 <= 500);
        assert!(at_1500 > at_3000);
        assert!(at_3000 >= 250_000);
    }

    #[test]
    fn merge_workers_advances_zero_rounds_at_most_once_per_epoch() {
        let mut state = scheduler::CutSchedulerState::new(policy::CutStrategy::Balanced);
        let workers = [
            scheduler::WorkerRoundSummary {
                cuts_applied: 0,
                nnz_applied: 0,
                work_spent: 100,
                rounds_completed: 3,
            },
            scheduler::WorkerRoundSummary {
                cuts_applied: 0,
                nnz_applied: 0,
                work_spent: 200,
                rounds_completed: 5,
            },
        ];
        scheduler::CutLoopController::merge_workers(&mut state, &workers);
        assert_eq!(state.zero_rounds, 1);
        assert_eq!(state.rounds_completed, 1);
        assert_eq!(state.total_work_spent, 300);
    }
}
