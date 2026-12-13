//! Primal heuristics, 49-slot ROI accounting ledger, diving multi-armed
//! bandit, feasibility pump, and LNS sub-MIP interfaces.
//!
//! Tracks per-heuristic work, hit rates, and exponential miss backoff across
//! slot `0` (global aggregate) and rule slots `1..=48` via [`HeuristicLedger`],
//! ensuring smooth scale-free deterministic budget allocation under
//! [`crate::policy::HeurPolicy`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.
//! - Emilie Danna, Edward Rothberg, and Claude Le Pape (2005). Exploring
//!   relaxation induced neighborhoods to improve MIP solutions. Mathematical
//!   Programming 102(1):71-90.

pub mod dep_graph;
pub mod dive;
pub mod interval_sweep;
pub mod ledger;
pub mod lock_fixing;
pub mod neighborhood;
pub mod polish;
pub mod pump;
pub mod pump_lp;
pub mod rapid_clique;
pub mod rounding;
pub mod row_eval;
pub mod scheduler;
pub mod set_cover;
pub mod shift;
pub mod submip;
pub mod suite;
pub mod verify;
pub mod walk_sat;

use thiserror::Error;

use milp_core::{clock, invariant, space};
use milp_exact::number;

use crate::{kernel, lp_bridge, policy};

/// Summary configuration binding primal heuristics to [`policy::HeurPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HeurContext {
    /// Active heuristic suite and ledger policy.
    pub policy: policy::HeurPolicy,
}

impl HeurContext {
    /// Binds a primal heuristic policy into a context wrapper.
    #[must_use]
    pub const fn new(policy: policy::HeurPolicy) -> Self {
        Self { policy }
    }
}

/// Errors returned during primal heuristic execution or verification.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum HeurError {
    /// Supplied heuristic slot fell outside `0..=48`.
    #[error("heuristic slot {slot} exceeds maximum {max}")]
    InvalidSlot {
        /// Supplied slot.
        slot: u8,
        /// Inclusive upper bound.
        max: u8,
    },
    /// Heuristic policy validation failed.
    #[error(transparent)]
    InvalidPolicy(#[from] policy::PolicyError),
    /// Exact candidate verification failed.
    #[error(transparent)]
    Verify(#[from] lp_bridge::verify::VerifyError),
    /// Incremental LP bridge session operation failed.
    #[error(transparent)]
    LpSession(#[from] lp_bridge::session::SessionError),
    /// Direct auxiliary LP bridge operation failed.
    #[error(transparent)]
    LpDirect(#[from] lp_bridge::direct::DirectError),
    /// Kernel model lookup or bound update failed.
    #[error(transparent)]
    Model(#[from] kernel::model::ModelError),
    /// Deterministic budget, memory, cancellation, or fault stop signaled mid-run.
    #[error("primal heuristic stopped: {reason:?}")]
    Stopped {
        /// Deterministic termination reason.
        reason: clock::StopReason,
    },
    /// Structural solver invariant violation.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Solver lifecycle phase invoking primal heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionStage {
    /// Prior to solving the initial root LP relaxation.
    PreLp,
    /// Root node cutting-plane and diving loop (`Node 0`).
    Root,
    /// General branch-and-bound tree node exploration.
    Tree,
    /// Bounded end-of-search solution polishing pass.
    Polish,
}

/// Identifying heuristic family that generated a primal candidate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CandidateSource {
    /// Pre-LP trivial rounding/propagation constructor.
    PreLpTrivial,
    /// Relaxation rounding (simple, locks, shifting, or propagation).
    Rounding,
    /// Guided LP diving rule selected by the diving bandit.
    Diving,
    /// Linear/objective feasibility pump projection loop.
    FeasibilityPump,
    /// Relaxation-enforced neighborhood search prior to incumbents.
    Rens,
    /// Relaxation-induced neighborhood search.
    Rins,
    /// Multi-incumbent crossover neighborhood search.
    Crossover,
    /// Distance-induced neighborhood search.
    Dins,
    /// Local branching Hamming-ball search.
    LocalBranching,
    /// Post-search solution polishing sub-MIP.
    Polish,
}

impl CandidateSource {
    /// Stable snake-case source identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PreLpTrivial => "pre_lp_trivial",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Rens => "rens",
            Self::Rins => "rins",
            Self::Crossover => "crossover",
            Self::Dins => "dins",
            Self::LocalBranching => "local_branching",
            Self::Polish => "polish",
        }
    }
}

/// Signed optimality gap bucket steering heuristic budget amplification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GapStatus {
    /// Negative gap beyond `closed_gap_neg_per_mille` (`< -0.1`): suppress (`0x`).
    ClosedOrOverSatisfied,
    /// Gap inside `[-closed_gap_neg_per_mille, wide_gap_per_mille]`: nominal (`1x`).
    Nominal,
    /// Wide positive gap exceeding `wide_gap_per_mille`: boost (`wide_gap_mult`).
    Wide,
    /// No verified primal incumbent exists yet: prioritize discovery (`wide_gap_mult`).
    NoIncumbent,
}

impl GapStatus {
    /// Classifies a signed relative gap in per-mille units against `ledger` bounds.
    #[must_use]
    pub const fn from_signed_gap_per_mille(
        signed_gap_per_mille: i64,
        ledger: &policy::LedgerPolicy,
    ) -> Self {
        let neg_floor = -(ledger.closed_gap_neg_per_mille.get() as i64);
        if signed_gap_per_mille < neg_floor {
            Self::ClosedOrOverSatisfied
        } else if signed_gap_per_mille > ledger.wide_gap_per_mille.get() as i64 {
            Self::Wide
        } else {
            Self::Nominal
        }
    }

    /// Returns the per-mille work multiplier implied by the gap bucket.
    #[must_use]
    pub const fn multiplier(self, ledger: &policy::LedgerPolicy) -> policy::ScalePerMille {
        match self {
            Self::ClosedOrOverSatisfied => policy::ScalePerMille::ZERO,
            Self::Nominal => policy::ScalePerMille::ONE,
            Self::Wide | Self::NoIncumbent => ledger.wide_gap_mult,
        }
    }
}

/// Whether global dual bound progress has stagnated at the current stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DualStagnationState {
    /// Dual bound and propagation are progressing normally.
    Nominal,
    /// Dual progress has stagnated over recent rounds/nodes.
    Stagnated,
}

/// Distinguishes LNS sub-MIP heuristics from lightweight primal heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LnsClass {
    /// Standard lightweight primal rule (rounding, diving, feasibility pump).
    Standard,
    /// Large-neighborhood sub-MIP rule (`RINS`, `Crossover`, `DINS`, `RENS`, local branching).
    Lns,
}

/// Outcome of one primal heuristic invocation for ledger accounting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotOutcome {
    /// At least one verified primal solution improved or matched quality targets.
    FoundSolution,
    /// No improving candidate was discovered during this invocation.
    NoSolution,
}

/// Inputs required to compute a smooth deterministic slot work allowance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllowanceRequest {
    /// Target heuristic slot (`1..=48`) or global aggregate (`0`).
    pub slot: policy::HeuristicSlot,
    /// Current solver lifecycle stage.
    pub stage: ExecutionStage,
    /// Current optimality gap classification.
    pub gap: GapStatus,
    /// Cumulative node work across LP and propagation in sub-ticks.
    pub total_node_work_sub_ticks: u64,
    /// Cumulative LP work in sub-ticks.
    pub cumulative_lp_work_sub_ticks: u64,
    /// Total explored tree nodes so far.
    pub tree_nodes_explored: u64,
    /// Integer column fraction across all variables in per-mille units.
    pub integer_density_per_mille: policy::PerMille,
    /// Global dual progress status.
    pub dual_stagnated: DualStagnationState,
    /// Whether the candidate rule belongs to the LNS sub-MIP class.
    pub lns_class: LnsClass,
    /// Work one useful call of an LNS rule needs (`0` for Standard rules).
    pub lns_useful_sub_ticks: u64,
    /// LP work on the tree checkpoint axis (see the slot's `tree_lp_checkpoint_sub_ticks`).
    pub tree_lp_axis_sub_ticks: u64,
}

/// Cumulative deterministic ROI counters tracked per slot in [`HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SlotStats {
    /// Total recorded invocations on this slot.
    pub calls: u64,
    /// Total invocations yielding a verified candidate improvement.
    pub successes: u64,
    /// Consecutive zero-improvement invocations since the last success.
    pub consecutive_misses: u32,
    /// Cumulative deterministic work charged to this slot in sub-ticks.
    pub work_spent_sub_ticks: u64,
    /// Maximum relative objective improvement observed across hits (PPM).
    pub best_improvement_ppm: u64,
    /// Cumulative `NodeLp` work (in sub-ticks) recorded at the most recent tree attempt.
    pub tree_lp_checkpoint_sub_ticks: u64,
    /// Tree-stage invocations of this slot (a subset of `calls`).
    pub tree_calls: u64,
    /// Work of the tree-stage invocations in sub-ticks (a subset of `work_spent_sub_ticks`).
    pub tree_work_spent_sub_ticks: u64,
    /// Summed sub-MIP entry work (call start to sub-root LP optimum) over `entry_samples`.
    pub entry_sum_sub_ticks: u64,
    /// Sub-MIP calls that measured an entry cost.
    pub entry_samples: u64,
    /// Summed sub-MIP dive work (sub-root LP to first sub-incumbent) over `dive_samples`.
    pub dive_sum_sub_ticks: u64,
    /// Sub-MIP calls that measured a dive cost.
    pub dive_samples: u64,
}

impl SlotStats {
    /// Returns mean work per call in sub-ticks (`0` when `calls == 0`).
    #[must_use]
    pub const fn average_work_sub_ticks(self) -> u64 {
        match self.work_spent_sub_ticks.checked_div(self.calls) {
            Some(avg) => avg,
            None => 0,
        }
    }
}

/// Single deterministic accounting delta applied to [`HeuristicLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LedgerDelta {
    /// Rule slot (`1..=48`) updated by the delta (slot `0` is updated alongside it).
    pub slot: policy::HeuristicSlot,
    /// Deterministic work consumed in sub-ticks.
    pub work_spent_sub_ticks: u64,
    /// Hit/miss status of the invocation.
    pub outcome: SlotOutcome,
    /// Relative objective improvement observed on hit (PPM).
    pub improvement_ppm: u64,
}

impl LedgerDelta {
    /// Builds one deterministic invocation delta for `slot`.
    #[must_use]
    pub const fn new(
        slot: policy::HeuristicSlot,
        work_spent_sub_ticks: u64,
        outcome: SlotOutcome,
        improvement_ppm: u64,
    ) -> Self {
        Self {
            slot,
            work_spent_sub_ticks,
            outcome,
            improvement_ppm,
        }
    }
}

/// Capacity of each per-arm sliding observation window on [`HeuristicLedger`].
pub(crate) const LEDGER_BANDIT_WINDOW_CAP: usize = policy::MAX_DIVE_BANDIT_WINDOW as usize;

/// Single compact observation stored in a fixed-capacity sliding bandit window.
///
/// Bit layout (32 bits total to keep [`HeuristicLedger`] compact on stack):
/// - bit 31: hit flag (`1` for [`SlotOutcome::FoundSolution`])
/// - bits 17..=30 (14 bits): quantized `half_imp / 32` in `0..=15_625`
/// - bits 0..=16 (17 bits): float-packed work units (`exp:5 | mant:12`, exact for `<= 4095`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct BanditWindowSample(u32);

impl BanditWindowSample {
    const fn pack_wu(work_wu: u32) -> u32 {
        let wu = if work_wu == 0 { 1 } else { work_wu };
        if wu <= 0xfff {
            wu
        } else {
            let bit_len = 32_u32.saturating_sub(wu.leading_zeros());
            let shift = bit_len.saturating_sub(12);
            let exp = if shift > 20 { 20 } else { shift };
            let mant = (wu >> exp) & 0xfff;
            (exp << 12) | mant
        }
    }

    pub(crate) fn from_delta(delta: LedgerDelta) -> Self {
        let work_wu = u32::try_from(clock::DetClock::sub_ticks_to_work_units(
            delta.work_spent_sub_ticks,
        ))
        .unwrap_or(u32::MAX)
        .max(1);
        let packed_wu = Self::pack_wu(work_wu) & 0x1_ffff;
        let bits = match delta.outcome {
            SlotOutcome::FoundSolution => {
                let half_imp = delta.improvement_ppm.min(1_000_000) / 2;
                let q = u32::try_from(half_imp / 32).unwrap_or(15_625).min(15_625);
                (1_u32 << 31) | (q << 17) | packed_wu
            }
            SlotOutcome::NoSolution => packed_wu,
        };
        Self(bits)
    }

    #[must_use]
    pub(crate) const fn reward_ppm(self) -> u32 {
        if (self.0 & (1_u32 << 31)) == 0 {
            0
        } else {
            let q = (self.0 >> 17) & 0x3fff;
            500_000_u32.saturating_add(q.saturating_mul(32))
        }
    }

    #[must_use]
    pub(crate) const fn work_wu(self) -> u32 {
        let wu_bits = self.0 & 0x1_ffff;
        let exp = (wu_bits >> 12) & 0x1f;
        let mant = wu_bits & 0xfff;
        if exp == 0 {
            if mant == 0 { 1 } else { mant }
        } else {
            let decoded = mant.saturating_mul(1_u32 << exp);
            if decoded == 0 { 1 } else { decoded }
        }
    }
}

/// Fixed-size FIFO ring buffer tracking the most recent arm pulls for sliding-window UCB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BanditWindowRing {
    samples: [BanditWindowSample; LEDGER_BANDIT_WINDOW_CAP],
    cursor: u16,
    len: u16,
}

impl Default for BanditWindowRing {
    fn default() -> Self {
        Self::new()
    }
}

impl BanditWindowRing {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            samples: [BanditWindowSample(0); LEDGER_BANDIT_WINDOW_CAP],
            cursor: 0,
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, sample: BanditWindowSample) {
        let idx = usize::from(self.cursor) % LEDGER_BANDIT_WINDOW_CAP;
        if let Some(slot) = self.samples.get_mut(idx) {
            *slot = sample;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cursor wraps modulo LEDGER_BANDIT_WINDOW_CAP (32)"
        )]
        {
            self.cursor = ((idx + 1) % LEDGER_BANDIT_WINDOW_CAP) as u16;
        }
        if usize::from(self.len) < LEDGER_BANDIT_WINDOW_CAP {
            self.len = self.len.saturating_add(1);
        }
    }

    #[must_use]
    pub(crate) fn effective_len(&self, max_window: usize) -> usize {
        usize::from(self.len)
            .min(max_window.max(1))
            .min(LEDGER_BANDIT_WINDOW_CAP)
    }

    pub(crate) fn merge_from(&mut self, peer: &Self) {
        let count = usize::from(peer.len).min(LEDGER_BANDIT_WINDOW_CAP);
        if count == 0 {
            return;
        }
        let start = (usize::from(peer.cursor) + LEDGER_BANDIT_WINDOW_CAP - count)
            % LEDGER_BANDIT_WINDOW_CAP;
        for step in 0..count {
            let idx = (start + step) % LEDGER_BANDIT_WINDOW_CAP;
            if let Some(&sample) = peer.samples.get(idx) {
                self.push(sample);
            }
        }
    }

    /// Copies the newest `min(self.len, max_window)` samples in chronological order into `out`.
    pub(crate) fn copy_recent(
        &self,
        max_window: usize,
        out: &mut [BanditWindowSample; LEDGER_BANDIT_WINDOW_CAP],
    ) -> usize {
        let count = usize::from(self.len)
            .min(max_window.max(1))
            .min(LEDGER_BANDIT_WINDOW_CAP);
        if count == 0 {
            return 0;
        }
        let start = (usize::from(self.cursor) + LEDGER_BANDIT_WINDOW_CAP - count)
            % LEDGER_BANDIT_WINDOW_CAP;
        for (dst_idx, slot) in out.iter_mut().take(count).enumerate() {
            let src_idx = (start + dst_idx) % LEDGER_BANDIT_WINDOW_CAP;
            *slot = self.samples.get(src_idx).copied().unwrap_or_default();
        }
        count
    }
}

/// Deterministic 49-slot ROI ledger governing primal heuristic scheduling.
///
/// Slot `0` (`HeuristicSlot::GLOBAL`) tracks aggregate heuristic spending across all
/// rules, while slots `1..=48` track individual heuristic arms cleanly in fixed-size
/// array storage with zero heap allocations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeuristicLedger {
    slots: [SlotStats; policy::HEURISTIC_SLOT_COUNT],
    dive_windows: [BanditWindowRing; 8],
    live_dive_windows: [BanditWindowRing; 8],
}

impl Default for HeuristicLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl HeuristicLedger {
    /// Constructs a zero-initialized 49-slot heuristic ledger.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [SlotStats {
                calls: 0,
                successes: 0,
                consecutive_misses: 0,
                work_spent_sub_ticks: 0,
                best_improvement_ppm: 0,
                tree_lp_checkpoint_sub_ticks: 0,
                tree_calls: 0,
                tree_work_spent_sub_ticks: 0,
                entry_sum_sub_ticks: 0,
                entry_samples: 0,
                dive_sum_sub_ticks: 0,
                dive_samples: 0,
            }; policy::HEURISTIC_SLOT_COUNT],
            dive_windows: [BanditWindowRing::new(); 8],
            live_dive_windows: [BanditWindowRing::new(); 8],
        }
    }

    /// Returns statistics for `slot`.
    #[must_use]
    pub fn slot(&self, slot: policy::HeuristicSlot) -> SlotStats {
        self.slots.get(slot.index()).copied().unwrap_or_default()
    }

    /// Returns global aggregate statistics (slot `0`).
    #[must_use]
    pub fn global(&self) -> SlotStats {
        self.slot(policy::HeuristicSlot::GLOBAL)
    }

    /// Returns the recent sliding-window sample buffer for periodic or live dive arm `arm_idx`.
    #[must_use]
    pub(crate) fn arm_window(&self, arm_idx: usize, live: bool) -> Option<&BanditWindowRing> {
        if live {
            self.live_dive_windows.get(arm_idx)
        } else {
            self.dive_windows.get(arm_idx)
        }
    }

    /// Records a single invocation delta into `delta.slot`, its dive bandit sliding
    /// window when applicable, and slot `0` without cross-polluting `DIVE_FAMILY_SLOT`.
    pub fn record(&mut self, delta: LedgerDelta) {
        let idx = delta.slot.index();
        if let Some(entry) = self.slots.get_mut(idx) {
            apply_delta(entry, delta);
        }

        if ledger::is_dive_family_slot(delta.slot)
            && let Some(ring) = self.dive_windows.get_mut(idx.saturating_sub(11))
        {
            ring.push(BanditWindowSample::from_delta(delta));
        } else if ledger::is_live_dive_slot(delta.slot)
            && let Some(ring) = self.live_dive_windows.get_mut(idx.saturating_sub(30))
        {
            ring.push(BanditWindowSample::from_delta(delta));
        }

        if idx != policy::HeuristicSlot::GLOBAL.index()
            && let Some(global) = self.slots.get_mut(policy::HeuristicSlot::GLOBAL.index())
        {
            apply_delta(global, delta);
        }
    }

    /// Records a Tree-stage periodic `Dive` delta into `DIVE_FAMILY_SLOT` without
    /// altering individual arm slots or slot `0`.
    pub(crate) fn record_tree_dive_family(&mut self, delta: LedgerDelta) {
        if ledger::is_dive_family_slot(delta.slot)
            && let Some(dive_entry) = self.slots.get_mut(ledger::DIVE_FAMILY_SLOT.index())
        {
            apply_delta(dive_entry, delta);
        }
    }

    /// Merges a barrier delta `peer` (calls recorded since the last merge) into `self`. Misses
    /// keep accumulating across deltas; a delta with a success restarts the run at its trailing
    /// misses.
    pub fn merge_barrier_delta(&mut self, peer: &Self) {
        for (dst, src) in self.slots.iter_mut().zip(peer.slots.iter()) {
            dst.calls = dst.calls.saturating_add(src.calls);
            dst.successes = dst.successes.saturating_add(src.successes);
            dst.consecutive_misses = if src.successes > 0 {
                src.consecutive_misses
            } else {
                dst.consecutive_misses
                    .saturating_add(src.consecutive_misses)
            };
            dst.work_spent_sub_ticks = dst
                .work_spent_sub_ticks
                .saturating_add(src.work_spent_sub_ticks);
            dst.best_improvement_ppm = dst.best_improvement_ppm.max(src.best_improvement_ppm);
            dst.tree_lp_checkpoint_sub_ticks = dst
                .tree_lp_checkpoint_sub_ticks
                .max(src.tree_lp_checkpoint_sub_ticks);
            dst.tree_calls = dst.tree_calls.saturating_add(src.tree_calls);
            dst.tree_work_spent_sub_ticks = dst
                .tree_work_spent_sub_ticks
                .saturating_add(src.tree_work_spent_sub_ticks);
            dst.entry_sum_sub_ticks = dst
                .entry_sum_sub_ticks
                .saturating_add(src.entry_sum_sub_ticks);
            dst.entry_samples = dst.entry_samples.saturating_add(src.entry_samples);
            dst.dive_sum_sub_ticks = dst
                .dive_sum_sub_ticks
                .saturating_add(src.dive_sum_sub_ticks);
            dst.dive_samples = dst.dive_samples.saturating_add(src.dive_samples);
        }
        for (dst, src) in self.dive_windows.iter_mut().zip(peer.dive_windows.iter()) {
            dst.merge_from(src);
        }
        for (dst, src) in self
            .live_dive_windows
            .iter_mut()
            .zip(peer.live_dive_windows.iter())
        {
            dst.merge_from(src);
        }
    }

    /// Computes the quantized [`clock::DetClock`] allowance for one invocation request.
    ///
    /// Combines gap scaling (`0x` on closed/over-satisfied gaps, `wide_gap_mult` on wide/missing
    /// incumbents), slot priority amplification, integer density scaling, smooth root-to-tree
    /// decay, exponential consecutive-miss backoff, and global/per-invocation LP share ceilings.
    #[must_use]
    pub fn compute_allowance(
        &self,
        req: AllowanceRequest,
        policy: &policy::HeurPolicy,
    ) -> policy::DetBudget {
        if policy.enabled.is_off() {
            return policy::DetBudget::ZERO;
        }

        if matches!(req.dual_stagnated, DualStagnationState::Stagnated)
            && matches!(req.lns_class, LnsClass::Standard)
        {
            return policy::DetBudget::ZERO;
        }

        if matches!(req.dual_stagnated, DualStagnationState::Stagnated)
            && matches!(req.lns_class, LnsClass::Lns)
            && policy.submip.lns_dual_reset_exempt.is_off()
        {
            return policy::DetBudget::ZERO;
        }

        let ledger = &policy.ledger;
        let gap_mult = u128::from(req.gap.multiplier(ledger).get());
        if gap_mult == 0 {
            return policy::DetBudget::ZERO;
        }

        let stats = self.slot(req.slot);
        let global = self.global();

        let root_floor = ledger.root_base_budget.sub_ticks();
        let decay_num = u128::from(ledger.root_decay_nodes.get());
        let decay_den = decay_num.saturating_add(u128::from(req.tree_nodes_explored));
        let decayed_root = u128::from(root_floor)
            .saturating_mul(decay_num)
            .checked_div(decay_den)
            .unwrap_or(0);

        let lp_share = u128::from(req.cumulative_lp_work_sub_ticks)
            .saturating_mul(u128::from(ledger.invocation_share_per_mille.get()))
            / u128::from(policy::PerMille::MAX);

        let mut base = match req.stage {
            ExecutionStage::PreLp | ExecutionStage::Root => decayed_root.max(lp_share),
            ExecutionStage::Tree | ExecutionStage::Polish => decayed_root.max(lp_share),
        };

        if stats.calls == 0 {
            base = base.max(u128::from(ledger.first_call_min_surplus.sub_ticks()));
        } else {
            let avg_cap = u128::from(stats.average_work_sub_ticks())
                .saturating_mul(u128::from(ledger.repeat_avg_mult.get()))
                / u128::from(policy::ScalePerMille::ONE.get());
            base = base.min(avg_cap.max(u128::from(ledger.first_call_min_surplus.sub_ticks())));
        }

        base = base.saturating_mul(gap_mult) / u128::from(policy::ScalePerMille::ONE.get());

        if ledger.priority_boost_slots.contains(req.slot) {
            base = base.saturating_mul(u128::from(ledger.priority_boost_mult.get()))
                / u128::from(policy::ScalePerMille::ONE.get());
        }

        if req.integer_density_per_mille >= ledger.heavy_int_density_per_mille {
            base = base.saturating_mul(u128::from(policy::ScalePerMille::DOUBLE.get()))
                / u128::from(policy::ScalePerMille::ONE.get());
        }

        let backoff_shift = stats
            .consecutive_misses
            .min(u32::from(ledger.miss_backoff_max_shift.get()));
        base >>= backoff_shift;

        let global_cap = u128::from(req.total_node_work_sub_ticks)
            .max(u128::from(root_floor))
            .saturating_mul(u128::from(ledger.global_share_per_mille.get()))
            / u128::from(policy::PerMille::MAX);
        let global_remaining = global_cap.saturating_sub(u128::from(global.work_spent_sub_ticks));

        let capped =
            base.min(global_remaining.max(u128::from(ledger.first_call_min_surplus.sub_ticks())));
        let sub_ticks = u64::try_from(capped).unwrap_or(u64::MAX);

        policy::DetBudget::from_sub_ticks(sub_ticks)
    }

    /// Updates miss backoffs upon a global dual-bound improvement while
    /// uniformly skipping all LNS slots when configured.
    pub fn record_dual_bound_improved(&mut self, submip: &policy::SubMipPolicy) {
        ledger::apply_dual_bound_improved(&mut self.slots, submip);
    }

    /// Computes stage-differentiated ROI work allowance honoring LNS exemption
    /// across `PreLp`, `Root`, `Tree`, and `Polish`.
    #[must_use]
    pub fn stage_allowance(
        &self,
        req: AllowanceRequest,
        policy: &policy::HeurPolicy,
    ) -> policy::DetBudget {
        if policy.enabled.is_off() {
            return policy::DetBudget::ZERO;
        }
        let sub_ticks =
            ledger::compute_stage_allowance(&self.slots, req, &policy.ledger, &policy.submip);

        policy::DetBudget::from_sub_ticks(sub_ticks)
    }
}

/// Exact rational candidate solution emitted by a primal heuristic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimalCandidate {
    /// Exact candidate coordinate vector in working model column order.
    pub values: Vec<number::Rational>,
    /// Exact candidate objective value under the current objective level.
    pub objective: number::Rational,
    /// Heuristic rule family that discovered the point.
    pub source: CandidateSource,
    /// Heuristic ledger slot associated with this candidate.
    pub slot: policy::HeuristicSlot,
}

/// Output produced by one invocation of a [`PrimalHeuristic`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeurOutcome {
    /// Heuristic completed cleanly without discovering a candidate.
    NoCandidate,
    /// Heuristic produced a single candidate awaiting exact verification.
    Candidate(PrimalCandidate),
    /// Heuristic produced multiple candidate points (for example crossover pool variants).
    Multiple(Vec<PrimalCandidate>),
}

/// Immutable context bundle passed to [`PrimalHeuristic::run`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct HeurRunInput<'a> {
    /// Solver stage invoking the heuristic.
    pub stage: ExecutionStage,
    /// Current working MIP model.
    pub model: &'a kernel::model::Model,
    /// Optional steering relaxation vector from the active node LP.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Optional best-known primal vector in working column order.
    pub incumbent: Option<&'a [number::Rational]>,
    /// Validated heuristic configuration.
    pub policy: &'a policy::HeurPolicy,
    /// Deterministic sub-tick budget allocated by [`HeuristicLedger`].
    pub budget: policy::DetBudget,
    /// Current cumulative kernel metrics snapshot.
    pub metrics: &'a kernel::metrics::Metrics,
}

/// Trait implemented by modular primal heuristic engines under `heur/`.
pub trait PrimalHeuristic {
    /// Returns the ledger slot index `1..=48` owned by this heuristic.
    fn slot(&self) -> policy::HeuristicSlot;

    /// Returns the heuristic family tag recorded on emitted candidates.
    fn source(&self) -> CandidateSource;

    /// Executes the heuristic within `input.budget` using `clock`.
    fn run(
        &mut self,
        input: HeurRunInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<HeurOutcome, HeurError>;
}

/// Applies one invocation delta cleanly to `entry`.
fn apply_delta(entry: &mut SlotStats, delta: LedgerDelta) {
    entry.calls = entry.calls.saturating_add(1);
    entry.work_spent_sub_ticks = entry
        .work_spent_sub_ticks
        .saturating_add(delta.work_spent_sub_ticks);

    match delta.outcome {
        SlotOutcome::FoundSolution => {
            entry.successes = entry.successes.saturating_add(1);
            entry.consecutive_misses = 0;
            entry.best_improvement_ppm = entry.best_improvement_ppm.max(delta.improvement_ppm);
        }
        SlotOutcome::NoSolution => {
            entry.consecutive_misses = entry.consecutive_misses.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{heur, policy};

    #[test]
    fn forty_nine_slot_ledger_accounts_globally_and_accumulates_misses_across_deltas() {
        let mut ledger = heur::HeuristicLedger::new();
        let slot = policy::HeuristicSlot::const_clamped(7);

        ledger.record(heur::LedgerDelta {
            slot,
            work_spent_sub_ticks: 1_024,
            outcome: heur::SlotOutcome::NoSolution,
            improvement_ppm: 0,
        });
        assert_eq!(ledger.slot(slot).calls, 1);
        assert_eq!(ledger.slot(slot).consecutive_misses, 1);
        assert_eq!(ledger.global().calls, 1);
        assert_eq!(ledger.global().work_spent_sub_ticks, 1_024);

        let mut peer = heur::HeuristicLedger::new();
        peer.record(heur::LedgerDelta {
            slot,
            work_spent_sub_ticks: 512,
            outcome: heur::SlotOutcome::NoSolution,
            improvement_ppm: 0,
        });
        peer.record(heur::LedgerDelta {
            slot,
            work_spent_sub_ticks: 512,
            outcome: heur::SlotOutcome::NoSolution,
            improvement_ppm: 0,
        });

        ledger.merge_barrier_delta(&peer);
        assert_eq!(ledger.slot(slot).calls, 3);
        assert_eq!(ledger.slot(slot).consecutive_misses, 3);
        assert_eq!(ledger.global().work_spent_sub_ticks, 2_048);

        // A delta holding a success restarts the run at the misses recorded after it.
        let mut hit = heur::HeuristicLedger::new();
        for outcome in [
            heur::SlotOutcome::NoSolution,
            heur::SlotOutcome::FoundSolution,
            heur::SlotOutcome::NoSolution,
        ] {
            hit.record(heur::LedgerDelta {
                slot,
                work_spent_sub_ticks: 64,
                outcome,
                improvement_ppm: 0,
            });
        }
        let mut reset = ledger;
        reset.merge_barrier_delta(&hit);
        assert_eq!(reset.slot(slot).consecutive_misses, 1);
        assert_eq!(reset.slot(slot).successes, 1);

        ledger.record(heur::LedgerDelta {
            slot,
            work_spent_sub_ticks: 256,
            outcome: heur::SlotOutcome::FoundSolution,
            improvement_ppm: 45_000,
        });
        assert_eq!(ledger.slot(slot).consecutive_misses, 0);
        assert_eq!(ledger.slot(slot).successes, 1);
        assert_eq!(ledger.slot(slot).best_improvement_ppm, 45_000);
    }

    #[test]
    fn ledger_allowance_respects_gap_buckets_and_lns_stagnation_exemption() {
        let heur_pol = policy::HeurPolicy::default();
        assert_eq!(
            heur::GapStatus::from_signed_gap_per_mille(-150, &heur_pol.ledger),
            heur::GapStatus::ClosedOrOverSatisfied
        );
        assert_eq!(
            heur::GapStatus::from_signed_gap_per_mille(50, &heur_pol.ledger),
            heur::GapStatus::Nominal
        );
        assert_eq!(
            heur::GapStatus::from_signed_gap_per_mille(350, &heur_pol.ledger),
            heur::GapStatus::Wide
        );

        let ledger = heur::HeuristicLedger::new();
        let closed = ledger.compute_allowance(
            heur::AllowanceRequest {
                slot: policy::HeuristicSlot::const_clamped(2),
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::ClosedOrOverSatisfied,
                total_node_work_sub_ticks: 100_000,
                cumulative_lp_work_sub_ticks: 50_000,
                tree_nodes_explored: 20,
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Standard,
                lns_useful_sub_ticks: 0,
                tree_lp_axis_sub_ticks: 0,
            },
            &heur_pol,
        );
        assert_eq!(closed, policy::DetBudget::ZERO);

        let std_stagnated = ledger.compute_allowance(
            heur::AllowanceRequest {
                slot: policy::HeuristicSlot::const_clamped(2),
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: 100_000,
                cumulative_lp_work_sub_ticks: 50_000,
                tree_nodes_explored: 20,
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Stagnated,
                lns_class: heur::LnsClass::Standard,
                lns_useful_sub_ticks: 0,
                tree_lp_axis_sub_ticks: 0,
            },
            &heur_pol,
        );
        assert_eq!(std_stagnated, policy::DetBudget::ZERO);

        let lns_stagnated = ledger.compute_allowance(
            heur::AllowanceRequest {
                slot: policy::HeuristicSlot::const_clamped(12),
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: 100_000,
                cumulative_lp_work_sub_ticks: 50_000,
                tree_nodes_explored: 20,
                integer_density_per_mille: policy::PerMille::default(),
                dual_stagnated: heur::DualStagnationState::Stagnated,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: 0,
                tree_lp_axis_sub_ticks: 0,
            },
            &heur_pol,
        );
        assert!(lns_stagnated.sub_ticks() > 0);
    }
}
