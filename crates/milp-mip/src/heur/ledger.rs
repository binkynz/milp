//! 49-slot heuristic ROI ledger, sliding-window diving bandit, uniform LNS
//! dual-improvement exemptions, and ranked candidate pool management.
//!
//! Sliding-window UCB diving rule selection and non-blocking deterministic work
//! budgeting follow Achterberg (2007), *Constraint Integer Programming* (PhD
//! thesis, TU Berlin) and Hendel (2022), *Adaptive Large Neighborhood Search
//! for Mixed Integer Programming*, Mathematical Programming Computation 14:185-221.

use std::collections::VecDeque;

use milp_core::clock;
use milp_exact::number;

use crate::heur::{submip, verify};
use crate::kernel::{metrics, model, propagation};
use crate::{heur, policy};

/// Number of concrete solver heuristic rules tracked in [`RULE_DESCRIPTORS`].
pub const RULE_DESCRIPTOR_COUNT: usize = 25;

/// Canonical heuristic rule identifiers mapped onto slots `1..=48`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuleFamily {
    /// Lock- and activity-guided LP solution rounding.
    Rounding,
    /// Multi-order lock/cost propagation fixing.
    LockFixing,
    /// Sparse multi-start shift-and-propagate constructor.
    Shift,
    /// Sparse binary implication and clique DAG constructor.
    DepGraph,
    /// Sparse partition/cover/packing implication DFS.
    RapidClique,
    /// Exact 1-opt coordinate interval sweep.
    IntervalSweep,
    /// Balas-Carrera Lagrangian set-covering surrogate heuristic.
    SetCover,
    /// Weighted-violation feasibility WalkSAT jump search.
    FeasibilityJump,
    /// Objective-aware cutoff WalkSAT jump search.
    CutoffJump,
    /// Two-stage linear feasibility pump.
    FeasibilityPump,
    /// Eight-arm LP-guided diving rule.
    Dive(DiveArm),
    /// Relaxation-enforced neighborhood search prior to incumbents.
    Rens,
    /// Relaxation-induced neighborhood search.
    Rins,
    /// Multi-incumbent crossover neighborhood search.
    Crossover,
    /// Distance-induced neighborhood search.
    Dins,
    /// Asymmetric Hamming local branching.
    LocalBranching,
    /// Proximity search minimizing Hamming distance subject to cutoff.
    Proximity,
    /// End-of-search bounded solution polishing sub-MIP.
    Polish,
}

/// Canonical eight-arm LP diving rule catalogue.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiveArm {
    /// Branches closest to half-integrality toward the nearest integer.
    Fractional,
    /// Branches preferring small objective degradation weighted by lock counts.
    Coefficient,
    /// Prefers shortest column matrix support weighted by objective sensitivity.
    VectorLength,
    /// Projects along the incumbent-to-LP ray to round fractional targets.
    Linesearch,
    /// Rounds fractional columns toward the active incumbent coordinate.
    Guided,
    /// Prefers slack/nonbasic margin before diving deeper into fixed variables.
    BasisRoom,
    /// Prioritizes columns most active in recent conflict clauses.
    Conflict,
    /// Orders fractional columns by deterministic pseudocost score estimates.
    Pseudocost,
}

impl DiveArm {
    /// Canonical fixed order of all eight diving arms.
    pub const ALL: [Self; 8] = [
        Self::Fractional,
        Self::Coefficient,
        Self::VectorLength,
        Self::Linesearch,
        Self::Guided,
        Self::BasisRoom,
        Self::Conflict,
        Self::Pseudocost,
    ];

    /// Canonical `0..=7` index matching [`DiveArm::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fractional => 0,
            Self::Coefficient => 1,
            Self::VectorLength => 2,
            Self::Linesearch => 3,
            Self::Guided => 4,
            Self::BasisRoom => 5,
            Self::Conflict => 6,
            Self::Pseudocost => 7,
        }
    }

    /// Returns the human-readable rule tag for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fractional => "dive_fractional",
            Self::Coefficient => "dive_coefficient",
            Self::VectorLength => "dive_vector_length",
            Self::Linesearch => "dive_linesearch",
            Self::Guided => "dive_guided",
            Self::BasisRoom => "dive_basis_room",
            Self::Conflict => "dive_conflict",
            Self::Pseudocost => "dive_pseudocost",
        }
    }
}

impl RuleFamily {
    /// Canonical heuristic ledger slot index in `1..=48`.
    #[must_use]
    pub const fn slot(self) -> policy::HeuristicSlot {
        let idx = match self {
            Self::Rounding => 1,
            Self::LockFixing => 2,
            Self::Shift => 3,
            Self::DepGraph => 4,
            Self::RapidClique => 5,
            Self::IntervalSweep => 6,
            Self::SetCover => 7,
            Self::FeasibilityJump => 8,
            Self::CutoffJump => 9,
            Self::FeasibilityPump => 10,
            Self::Dive(DiveArm::Fractional) => 11,
            Self::Dive(DiveArm::Coefficient) => 12,
            Self::Dive(DiveArm::VectorLength) => 13,
            Self::Dive(DiveArm::Linesearch) => 14,
            Self::Dive(DiveArm::Guided) => 15,
            Self::Dive(DiveArm::BasisRoom) => 16,
            Self::Dive(DiveArm::Conflict) => 17,
            Self::Dive(DiveArm::Pseudocost) => 18,
            Self::Rens => 19,
            Self::Rins => 20,
            Self::Crossover => 21,
            Self::Dins => 22,
            Self::LocalBranching => 23,
            Self::Proximity => 24,
            Self::Polish => 25,
        };

        policy::HeuristicSlot::const_clamped(idx)
    }

    /// Stable snake-case rule identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounding => "rounding",
            Self::LockFixing => "lock_fixing",
            Self::Shift => "shift",
            Self::DepGraph => "dep_graph",
            Self::RapidClique => "rapid_clique",
            Self::IntervalSweep => "interval_sweep",
            Self::SetCover => "set_cover",
            Self::FeasibilityJump => "feasibility_jump",
            Self::CutoffJump => "cutoff_jump",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Dive(arm) => arm.name(),
            Self::Rens => "rens",
            Self::Rins => "rins",
            Self::Crossover => "crossover",
            Self::Dins => "dins",
            Self::LocalBranching => "local_branching",
            Self::Proximity => "proximity",
            Self::Polish => "polish",
        }
    }

    /// Maps this rule uniformly to its [`heur::CandidateSource`].
    #[must_use]
    pub const fn source(self) -> heur::CandidateSource {
        match self {
            Self::Rounding
            | Self::LockFixing
            | Self::Shift
            | Self::DepGraph
            | Self::RapidClique
            | Self::IntervalSweep
            | Self::SetCover
            | Self::FeasibilityJump
            | Self::CutoffJump => heur::CandidateSource::Rounding,
            Self::FeasibilityPump => heur::CandidateSource::FeasibilityPump,
            Self::Dive(_) => heur::CandidateSource::Diving,
            Self::Rens => heur::CandidateSource::Rens,
            Self::Rins => heur::CandidateSource::Rins,
            Self::Crossover => heur::CandidateSource::Crossover,
            Self::Dins => heur::CandidateSource::Dins,
            Self::LocalBranching | Self::Proximity => heur::CandidateSource::LocalBranching,
            Self::Polish => heur::CandidateSource::Polish,
        }
    }

    /// Maps every LNS family uniformly to [`heur::LnsClass::Lns`].
    #[must_use]
    pub const fn lns_class(self) -> heur::LnsClass {
        match self {
            Self::Rens
            | Self::Rins
            | Self::Crossover
            | Self::Dins
            | Self::LocalBranching
            | Self::Proximity
            | Self::Polish => heur::LnsClass::Lns,
            Self::Rounding
            | Self::LockFixing
            | Self::Shift
            | Self::DepGraph
            | Self::RapidClique
            | Self::IntervalSweep
            | Self::SetCover
            | Self::FeasibilityJump
            | Self::CutoffJump
            | Self::FeasibilityPump
            | Self::Dive(_) => heur::LnsClass::Standard,
        }
    }
}

/// Static slot metadata record used for uniform LNS classification and
/// dual-improvement reset exemption across all 49 ledger slots.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotDescriptor {
    /// Canonical rule family owning this slot.
    pub rule: RuleFamily,
    /// Checked slot index `1..=48`.
    pub slot: policy::HeuristicSlot,
    /// Standard vs. LNS sub-MIP classification.
    pub lns_class: heur::LnsClass,
    /// Reported candidate source tag.
    pub source: heur::CandidateSource,
}

const fn describe(rule: RuleFamily) -> SlotDescriptor {
    SlotDescriptor {
        rule,
        slot: rule.slot(),
        lns_class: rule.lns_class(),
        source: rule.source(),
    }
}

/// Canonical table mapping rule slots `1..=25` uniformly.
pub const RULE_DESCRIPTORS: [SlotDescriptor; RULE_DESCRIPTOR_COUNT] = [
    describe(RuleFamily::Rounding),
    describe(RuleFamily::LockFixing),
    describe(RuleFamily::Shift),
    describe(RuleFamily::DepGraph),
    describe(RuleFamily::RapidClique),
    describe(RuleFamily::IntervalSweep),
    describe(RuleFamily::SetCover),
    describe(RuleFamily::FeasibilityJump),
    describe(RuleFamily::CutoffJump),
    describe(RuleFamily::FeasibilityPump),
    describe(RuleFamily::Dive(DiveArm::Fractional)),
    describe(RuleFamily::Dive(DiveArm::Coefficient)),
    describe(RuleFamily::Dive(DiveArm::VectorLength)),
    describe(RuleFamily::Dive(DiveArm::Linesearch)),
    describe(RuleFamily::Dive(DiveArm::Guided)),
    describe(RuleFamily::Dive(DiveArm::BasisRoom)),
    describe(RuleFamily::Dive(DiveArm::Conflict)),
    describe(RuleFamily::Dive(DiveArm::Pseudocost)),
    describe(RuleFamily::Rens),
    describe(RuleFamily::Rins),
    describe(RuleFamily::Crossover),
    describe(RuleFamily::Dins),
    describe(RuleFamily::LocalBranching),
    describe(RuleFamily::Proximity),
    describe(RuleFamily::Polish),
];

/// Looks up the [`RuleFamily`] owning `slot` in [`RULE_DESCRIPTORS`], if any.
#[must_use]
pub fn rule_for_slot(slot: policy::HeuristicSlot) -> Option<RuleFamily> {
    let idx = usize::from(slot.get());
    if idx == 0 {
        return None;
    }

    RULE_DESCRIPTORS.get(idx.saturating_sub(1)).map(|d| d.rule)
}

/// Looks up the uniform [`heur::LnsClass`] of `slot` without per-rule special cases.
#[must_use]
pub fn slot_lns_class(slot: policy::HeuristicSlot) -> heur::LnsClass {
    let idx = usize::from(slot.get());
    if idx == 0 {
        return heur::LnsClass::Standard;
    }

    RULE_DESCRIPTORS
        .get(idx.saturating_sub(1))
        .map_or(heur::LnsClass::Standard, |desc| desc.lns_class)
}

/// Applies a global dual-bound improvement event across all 49 ledger slots.
///
/// Standard lightweight heuristics receive smooth consecutive-miss halving so
/// new LP bounds trigger renewed attempts, whereas **all** LNS families (`Rens`,
/// `Rins`, `Crossover`, `Dins`, `LocalBranching`, `Proximity`, `Polish`) are
/// uniformly skipped when `lns_dual_reset_exempt == Switch::On`.
pub fn apply_dual_bound_improved(
    slots: &mut [heur::SlotStats; policy::HEURISTIC_SLOT_COUNT],
    submip: &policy::SubMipPolicy,
) {
    let exempt_lns = submip.lns_dual_reset_exempt == policy::Switch::On;

    for (raw_idx, stat) in slots.iter_mut().enumerate().skip(1) {
        let Some(slot) = u8::try_from(raw_idx)
            .ok()
            .and_then(|v| policy::HeuristicSlot::new(v).ok())
        else {
            continue;
        };
        if exempt_lns && slot_lns_class(slot) == heur::LnsClass::Lns {
            continue;
        }
        stat.consecutive_misses /= 2;
    }
}

/// Stage-aware ROI allowance computation over the 49-slot heuristic ledger.
///
/// Separates `PreLp` (work-free constructive seeding), `Root` (undecayed node
/// zero allowance), `Tree` (smooth node-decay ROI capped by global and LP work
/// shares), and `Polish` (bounded end-of-search allowance), honoring uniform LNS
/// stagnation exemption and `.max()` worker miss backoff.
#[must_use]
pub fn compute_stage_allowance(
    slots: &[heur::SlotStats; policy::HEURISTIC_SLOT_COUNT],
    req: heur::AllowanceRequest,
    cfg: &policy::LedgerPolicy,
    submip: &policy::SubMipPolicy,
) -> u64 {
    if req.gap == heur::GapStatus::ClosedOrOverSatisfied {
        return 0;
    }

    let slot_idx = req.slot.index();
    let tree_global = slots
        .get(TREE_GLOBAL_SLOT.index())
        .copied()
        .unwrap_or_default();
    let stat = slots.get(slot_idx).copied().unwrap_or_default();
    let lns_useful = if req.lns_class == heur::LnsClass::Lns {
        capped_lns_useful(req.lns_useful_sub_ticks, submip)
    } else {
        0
    };

    let inv_cap = req
        .cumulative_lp_work_sub_ticks
        .saturating_mul(u64::from(cfg.invocation_share_per_mille.get()))
        / 1_000;

    let stage_base = match req.stage {
        heur::ExecutionStage::PreLp => cfg.root_base_budget.sub_ticks().max(1_024),
        heur::ExecutionStage::Root => {
            let root_share = req
                .cumulative_lp_work_sub_ticks
                .saturating_mul(u64::from(cfg.global_share_per_mille.get()))
                / 1_000;

            cfg.root_base_budget.sub_ticks().max(root_share)
        }
        heur::ExecutionStage::Tree => {
            let global_cap = req
                .total_node_work_sub_ticks
                .saturating_mul(u64::from(cfg.global_share_per_mille.get()))
                / 1_000;
            let remaining_global = global_cap.saturating_sub(tree_global.work_spent_sub_ticks);
            let decay_num = u128::from(cfg.root_decay_nodes.get());
            let decay_den = decay_num.saturating_add(u128::from(req.tree_nodes_explored));
            let base = if req.lns_class == heur::LnsClass::Lns && stat.calls == 0 {
                cfg.first_call_min_surplus
                    .sub_ticks()
                    .max(submip.submip_work_cap.sub_ticks() / 2)
            } else if stat.calls == 0 {
                cfg.first_call_min_surplus.sub_ticks()
            } else {
                stat.average_work_sub_ticks()
                    .saturating_mul(u64::from(cfg.repeat_avg_mult.get()))
                    / 1_000
            };
            let decayed = u128::from(base)
                .saturating_mul(decay_num)
                .checked_div(decay_den.max(1))
                .unwrap_or(0);
            let decayed_u64 = u64::try_from(decayed).unwrap_or(u64::MAX);
            let unboosted = decayed_u64.max(if req.lns_class == heur::LnsClass::Lns {
                lns_useful
            } else {
                cfg.root_base_budget.sub_ticks() / 4
            });
            let no_inc_floor = if req.gap == heur::GapStatus::NoIncumbent {
                cfg.root_base_budget.sub_ticks() / 4
            } else {
                0
            };

            unboosted
                .min(
                    remaining_global
                        .max(cfg.first_call_min_surplus.sub_ticks())
                        .max(no_inc_floor),
                )
                .max(lns_useful)
        }
        heur::ExecutionStage::Polish => cfg
            .root_base_budget
            .sub_ticks()
            .max(cfg.first_call_min_surplus.sub_ticks()),
    };

    let density_boosted =
        if req.integer_density_per_mille.get() >= cfg.heavy_int_density_per_mille.get() {
            let extra = req
                .integer_density_per_mille
                .get()
                .saturating_sub(cfg.heavy_int_density_per_mille.get());
            let denom = 1_000_u32
                .saturating_sub(cfg.heavy_int_density_per_mille.get())
                .max(1);
            let boost_ppm =
                1_000_u64.saturating_add(u64::from(extra).saturating_mul(500) / u64::from(denom));

            stage_base.saturating_mul(boost_ppm) / 1_000
        } else {
            stage_base
        };

    let gap_mult = u64::from(req.gap.multiplier(cfg).get());
    let mut scaled = density_boosted.saturating_mul(gap_mult) / 1_000;

    if cfg.priority_boost_slots.contains(req.slot) {
        scaled = scaled.saturating_mul(u64::from(cfg.priority_boost_mult.get())) / 1_000;
    }

    let lns_exempt =
        req.lns_class == heur::LnsClass::Lns && submip.lns_dual_reset_exempt == policy::Switch::On;
    if req.dual_stagnated == heur::DualStagnationState::Stagnated && lns_exempt {
        scaled = scaled.saturating_mul(3) / 2;
    } else if req.dual_stagnated == heur::DualStagnationState::Stagnated {
        scaled = scaled.saturating_mul(3) / 4;
    }

    let capped = if inv_cap > 0 && req.stage == heur::ExecutionStage::Tree {
        scaled.min(
            inv_cap
                .max(cfg.first_call_min_surplus.sub_ticks())
                .max(lns_useful),
        )
    } else {
        scaled
    };

    let max_shift = if req.lns_class == heur::LnsClass::Lns {
        u32::from(cfg.miss_backoff_max_shift.get()).min(MAX_LNS_BACKOFF_SHIFT)
    } else {
        u32::from(cfg.miss_backoff_max_shift.get())
    };
    let shift = stat.consecutive_misses.min(max_shift);

    let shifted = capped >> shift;
    // A due tree LNS call gets one useful call; the LP since its last call, on the checkpoint
    // axis, must cover that cost doubled per miss.
    let lp_since_last = req
        .tree_lp_axis_sub_ticks
        .saturating_sub(stat.tree_lp_checkpoint_sub_ticks);
    let lns_due_lp = lns_useful.checked_shl(shift).unwrap_or(u64::MAX);
    let lns_allowance = if req.stage == heur::ExecutionStage::Tree
        && req.lns_class == heur::LnsClass::Lns
        && (stat.calls == 0 || lp_since_last >= lns_due_lp)
    {
        shifted.max(lns_useful)
    } else {
        shifted
    };
    let bounded = if req.lns_class == heur::LnsClass::Lns && submip.submip_work_cap.sub_ticks() > 0
    {
        lns_allowance.min(submip.submip_work_cap.sub_ticks())
    } else {
        lns_allowance
    };

    bounded.max(u64::from(stat.calls == 0))
}

const TREE_COOLDOWN_SHALLOW_WU: u64 = 8_192;
const TREE_COOLDOWN_MEDIUM_WU: u64 = 16_384;
const TREE_COOLDOWN_HEAVY_WU: u64 = 32_768;
const MAX_LNS_BACKOFF_SHIFT: u32 = 3;
const MAX_COOLDOWN_SHIFT: u32 = 16;
pub(crate) const DIVE_FAMILY_SLOT: policy::HeuristicSlot = policy::HeuristicSlot::const_clamped(26);
const DEFERRED_ROOT_SLOT: policy::HeuristicSlot = policy::HeuristicSlot::const_clamped(47);
const TREE_GLOBAL_SLOT: policy::HeuristicSlot = policy::HeuristicSlot::const_clamped(48);
const LIVE_DIVE_BASE_SLOT: u8 = 30;
const LIVE_DIVE_GLOBAL_SLOT: policy::HeuristicSlot = policy::HeuristicSlot::const_clamped(38);

/// Returns `true` when `slot` belongs to periodic `RuleFamily::Dive(_)` (`11..=18`).
#[must_use]
pub(crate) const fn is_dive_family_slot(slot: policy::HeuristicSlot) -> bool {
    let idx = slot.get();
    idx >= 11 && idx <= 18
}

/// Returns `true` when `slot` belongs to live-node `DiveArm` tracking (`30..=37`).
#[must_use]
pub(crate) const fn is_live_dive_slot(slot: policy::HeuristicSlot) -> bool {
    let idx = slot.get();
    idx >= LIVE_DIVE_BASE_SLOT && idx < LIVE_DIVE_BASE_SLOT + 8
}

/// Isolated ledger slot (`30..=37`) for inline live-node diving arm `arm`, keeping
/// periodic `RuleFamily::Dive(arm)` slots (`11..=18`) and checkpoints untouched.
#[must_use]
pub(crate) const fn live_dive_slot(arm: DiveArm) -> policy::HeuristicSlot {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "DiveArm::index() is strictly in 0..8"
    )]
    let idx = LIVE_DIVE_BASE_SLOT + (arm.index() as u8);
    policy::HeuristicSlot::const_clamped(idx)
}

/// One useful LNS call, `useful_sub_ticks`, within the per-call `submip_work_cap`.
#[must_use]
pub(crate) const fn capped_lns_useful(useful_sub_ticks: u64, submip: &policy::SubMipPolicy) -> u64 {
    let cap = submip.submip_work_cap.sub_ticks();
    if cap > 0 && cap < useful_sub_ticks {
        cap
    } else {
        useful_sub_ticks
    }
}

/// LP-work axis (sub-ticks) used identically for tree slot readiness and checkpoints; LNS rules
/// also count half the root LP.
#[must_use]
pub(crate) const fn tree_lp_axis_sub_ticks(
    is_lns: bool,
    node_lp_sub: u64,
    root_lp_sub: u64,
) -> u64 {
    if is_lns {
        node_lp_sub.saturating_add(root_lp_sub / 2)
    } else {
        node_lp_sub
    }
}

/// How a budgeted completion attempt ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttemptEnd {
    /// Answered (point, infeasible, or a failure more work would not fix).
    Settled,
    /// Stopped on its work budget.
    Expired,
}

/// A completion attempt stopped on its budget, resumable from the basis it reached.
#[derive(Clone, Debug)]
pub(crate) struct PendingCompletion {
    pub(crate) skeleton: heur::verify::PendingSkeleton,
    pub(crate) basis: heur::verify::CompletionBasis,
    /// Work already spent on this skeleton.
    pub(crate) invested_sub_ticks: u64,
}

/// Completion work account: an attempt is granted the largest of the caller's seed (one measured
/// LP solve), the remaining measured completion cost, and what the skeleton has already invested.
///
/// An expired attempt parks its basis, so a resumed skeleton keeps its investment; granting at
/// least that investment doubles the total per attempt, bounding the attempts on an unmeasured
/// completion by `log2(cost / seed)`. Callers add each attempt's priced fixed overhead (scans,
/// hold, basis load, restore) on top, so restarts never eat the grant.
#[derive(Clone, Debug, Default)]
pub(crate) struct CompletionAccount {
    expected_sub_ticks: u64,
    pending: Option<PendingCompletion>,
}

impl CompletionAccount {
    /// Work to grant an attempt on a skeleton that already invested `invested_sub_ticks`.
    pub(crate) fn grant_sub_ticks(&self, seed_sub_ticks: u64, invested_sub_ticks: u64) -> u64 {
        self.expected_sub_ticks
            .saturating_sub(invested_sub_ticks)
            .max(seed_sub_ticks)
            .max(invested_sub_ticks)
            .max(1)
    }

    /// Records an attempt on a skeleton that had invested `invested_sub_ticks` before spending
    /// `spent_sub_ticks`; a settled attempt's total is a measured completion cost.
    pub(crate) fn record(
        &mut self,
        invested_sub_ticks: u64,
        spent_sub_ticks: u64,
        end: AttemptEnd,
    ) {
        if end == AttemptEnd::Settled {
            let total = invested_sub_ticks.saturating_add(spent_sub_ticks);
            self.expected_sub_ticks = self.expected_sub_ticks.max(total);
        }
    }

    /// Parks an expired attempt so the next attempt resumes it.
    pub(crate) fn park(&mut self, pending: PendingCompletion) {
        self.pending = Some(pending);
    }

    /// Takes the parked attempt, if any.
    pub(crate) fn take_pending(&mut self) -> Option<PendingCompletion> {
        self.pending.take()
    }

    /// The parked attempt when it can resume here: a reduced-LP basis resumes anywhere, a
    /// working-LP basis only with a live LP.
    pub(crate) fn resumable(&self, has_live_lp: bool) -> Option<&PendingCompletion> {
        self.pending
            .as_ref()
            .filter(|p| has_live_lp || matches!(p.basis, heur::verify::CompletionBasis::Cold(_)))
    }

    /// Adopts `other`'s measurement and, when this account has none parked, its parked attempt.
    pub(crate) fn adopt(&mut self, other: Self) {
        self.expected_sub_ticks = self.expected_sub_ticks.max(other.expected_sub_ticks);
        if self.pending.is_none() {
            self.pending = other.pending;
        }
    }
}

/// Returns the baseline LP-work cooldown interval (in deterministic sub-ticks) between tree
/// heuristic attempts for `slot`.
#[must_use]
pub fn base_tree_cooldown_sub_ticks(slot: policy::HeuristicSlot, has_incumbent: bool) -> u64 {
    let wu = if slot == DIVE_FAMILY_SLOT {
        TREE_COOLDOWN_MEDIUM_WU
    } else {
        match rule_for_slot(slot) {
            Some(RuleFamily::Rounding) => TREE_COOLDOWN_SHALLOW_WU,
            Some(RuleFamily::FeasibilityJump | RuleFamily::Shift) => {
                if has_incumbent {
                    TREE_COOLDOWN_HEAVY_WU
                } else {
                    TREE_COOLDOWN_SHALLOW_WU
                }
            }
            Some(RuleFamily::Dive(_) | RuleFamily::LockFixing | RuleFamily::FeasibilityPump) => {
                TREE_COOLDOWN_MEDIUM_WU
            }
            Some(
                RuleFamily::Rens
                | RuleFamily::CutoffJump
                | RuleFamily::DepGraph
                | RuleFamily::RapidClique
                | RuleFamily::IntervalSweep
                | RuleFamily::SetCover
                | RuleFamily::Rins
                | RuleFamily::Crossover
                | RuleFamily::Dins
                | RuleFamily::LocalBranching
                | RuleFamily::Proximity
                | RuleFamily::Polish,
            )
            | None => TREE_COOLDOWN_HEAVY_WU,
        }
    };

    clock::DetClock::work_units_to_sub_ticks(wu)
}

/// Computes normalized gap closure `(frac, ppm)` for a verified improving primal candidate.
#[must_use]
pub(crate) fn compute_improvement_frac_and_ppm(
    prev_obj: Option<&number::Rational>,
    new_obj: &number::Rational,
    dual_bound_f64: Option<f64>,
) -> (f64, u64) {
    if prev_obj.is_some_and(|old| new_obj >= old) {
        return (0.0, 0);
    }
    let new_ub = new_obj.to_f64_lossy();
    match (prev_obj.map(number::Rational::to_f64_lossy), dual_bound_f64) {
        (None, _) => (1.0, 1_000_000_u64),
        (Some(old_ub), Some(lb)) if old_ub.is_finite() && lb.is_finite() && old_ub > lb + 1e-9 => {
            let frac = ((old_ub - new_ub) / (old_ub - lb)).clamp(0.0, 1.0);
            let ppm = (frac * 1_000_000.0).round() as u64;
            (frac, ppm.clamp(1, 1_000_000))
        }
        (Some(old_ub), _) if old_ub.is_finite() && new_ub.is_finite() && new_ub < old_ub => {
            let denom = old_ub.abs().max(1.0);
            let frac = ((old_ub - new_ub) / denom).clamp(0.01, 1.0);
            let ppm = (frac * 1_000_000.0).round() as u64;
            (frac, ppm.clamp(1, 1_000_000))
        }
        _ => (0.1, 100_000),
    }
}

/// Computes integer improvement in parts-per-million (`1..=1_000_000`) for ledger recording.
#[must_use]
pub(crate) fn compute_improvement_ppm(
    prev_obj: Option<&number::Rational>,
    new_obj: &number::Rational,
    dual_bound_f64: Option<f64>,
) -> u64 {
    compute_improvement_frac_and_ppm(prev_obj, new_obj, dual_bound_f64).1
}

/// Priced cost of a sub-MIP call whose rule has not measured one yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LnsCostPrior {
    /// Model-size setup (sub-model build, LP session, propagator and trail), priced as Scan work.
    pub(crate) setup_sub_ticks: u64,
    /// The cold sub-root LP: a restricted sub-LP needs at most about one root LP.
    pub(crate) lp_sub_ticks: u64,
    /// The dive from the sub-root LP to a first sub-incumbent.
    pub(crate) dive_sub_ticks: u64,
}

impl LnsCostPrior {
    /// Prices the setup of a sub-MIP over `km`; an upper bound since the sub-model is smaller.
    pub(crate) fn for_model(
        weights: &clock::FamilyWeights,
        km: &model::Model,
        root_lp_sub_ticks: u64,
    ) -> Self {
        let ops = verify::model_clone_ops(km)
            .saturating_add(propagation::Propagation::setup_ops_for(km))
            .saturating_add(verify::trail_setup_ops(km, None));
        Self {
            setup_sub_ticks: weights.charge_for(clock::CounterFamily::Scan, ops),
            lp_sub_ticks: root_lp_sub_ticks,
            dive_sub_ticks: root_lp_sub_ticks,
        }
    }

    /// Tree prior: the sub-root LP costs at most one cold root solve (measured, scaled to `nnz`;
    /// else the root LP work) and the dive starts at one warm re-solve, the mean node LP. A call
    /// that misses the estimate doubles it.
    pub(crate) fn for_tree(
        setup_sub_ticks: u64,
        nnz: usize,
        search_metrics: &metrics::Metrics,
    ) -> Self {
        let lp_sub_ticks = search_metrics
            .lp_cost()
            .cold_root_sub_ticks(nnz)
            .unwrap_or_else(|| search_metrics.phase_sub_ticks(metrics::Phase::RootLp));
        let dive_sub_ticks = search_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .checked_div(search_metrics.nodes_processed())
            .filter(|&mean| mean > 0)
            .unwrap_or(lp_sub_ticks);
        Self {
            setup_sub_ticks,
            lp_sub_ticks,
            dive_sub_ticks,
        }
    }
}

impl super::HeuristicLedger {
    /// Work one useful call of `rule` needs: its mean measured entry (call start to sub-root LP
    /// optimum) plus its mean measured dive (sub-root LP to first sub-incumbent). A rule without
    /// entry samples takes the pooled entry of all LNS rules, as setup and sub-root LP scale with
    /// the model; before any sample the entry is the priced setup plus one LP, and a dive without
    /// samples is the prior's.
    #[must_use]
    pub(crate) fn lns_useful_cost_sub_ticks(&self, rule: RuleFamily, prior: LnsCostPrior) -> u64 {
        let stat = self.slot(rule.slot());
        let entry = stat
            .entry_sum_sub_ticks
            .checked_div(stat.entry_samples)
            .or_else(|| {
                let (sum, n) = RULE_DESCRIPTORS
                    .iter()
                    .filter(|d| d.lns_class == heur::LnsClass::Lns)
                    .map(|d| self.slot(d.slot))
                    .fold((0_u64, 0_u64), |(s, c), d| {
                        (
                            s.saturating_add(d.entry_sum_sub_ticks),
                            c.saturating_add(d.entry_samples),
                        )
                    });
                sum.checked_div(n)
            })
            .unwrap_or_else(|| prior.setup_sub_ticks.saturating_add(prior.lp_sub_ticks));
        let dive = stat
            .dive_sum_sub_ticks
            .checked_div(stat.dive_samples)
            .unwrap_or(prior.dive_sub_ticks);

        entry.saturating_add(dive).max(1)
    }

    /// Records how far one sub-MIP call of `slot` that spent `spent_sub_ticks` got. A call that
    /// stopped on its budget short of a mark only bounds that cost from below, so it records
    /// twice its spend: repeated misses double the estimate until a call gets through.
    pub(crate) fn record_submip_reach(
        &mut self,
        slot: policy::HeuristicSlot,
        spent_sub_ticks: u64,
        reach: submip::SubMipReach,
    ) {
        let (entry, dive) = match reach {
            submip::SubMipReach::NotRun => return,
            submip::SubMipReach::ExpiredBeforeRoot => (spent_sub_ticks.saturating_mul(2), None),
            submip::SubMipReach::RootSolved {
                after_root_sub_ticks,
                to_first_leaf_sub_ticks,
                expired,
            } => (
                spent_sub_ticks.saturating_sub(after_root_sub_ticks),
                to_first_leaf_sub_ticks
                    .or_else(|| expired.then(|| after_root_sub_ticks.saturating_mul(2))),
            ),
        };
        let Some(stat) = self
            .slots
            .get_mut(slot.index())
            .filter(|_| slot != policy::HeuristicSlot::GLOBAL)
        else {
            return;
        };
        stat.entry_sum_sub_ticks = stat.entry_sum_sub_ticks.saturating_add(entry);
        stat.entry_samples = stat.entry_samples.saturating_add(1);
        if let Some(d) = dive {
            stat.dive_sum_sub_ticks = stat.dive_sum_sub_ticks.saturating_add(d);
            stat.dive_samples = stat.dive_samples.saturating_add(1);
        }
    }

    /// Adds the sub-MIP cost samples `after` gained over `before`, so a barrier delta carries
    /// what a tree call measured.
    pub(crate) fn absorb_cost_samples(&mut self, before: &Self, after: &Self) {
        for ((dst, b), a) in self.slots.iter_mut().zip(&before.slots).zip(&after.slots) {
            dst.entry_sum_sub_ticks = dst
                .entry_sum_sub_ticks
                .saturating_add(a.entry_sum_sub_ticks.saturating_sub(b.entry_sum_sub_ticks));
            dst.entry_samples = dst
                .entry_samples
                .saturating_add(a.entry_samples.saturating_sub(b.entry_samples));
            dst.dive_sum_sub_ticks = dst
                .dive_sum_sub_ticks
                .saturating_add(a.dive_sum_sub_ticks.saturating_sub(b.dive_sum_sub_ticks));
            dst.dive_samples = dst
                .dive_samples
                .saturating_add(a.dive_samples.saturating_sub(b.dive_samples));
        }
    }

    /// Orders `rules` by Laplace-smoothed success per unit of useful-call work, best first,
    /// ties by canonical slot.
    pub(crate) fn rank_lns_rules(&self, rules: &mut [RuleFamily], prior: LnsCostPrior) {
        let value = |rule: RuleFamily| {
            let stat = self.slot(rule.slot());
            (
                u128::from(stat.successes.saturating_add(1)),
                u128::from(stat.calls.saturating_add(2))
                    .saturating_mul(u128::from(self.lns_useful_cost_sub_ticks(rule, prior))),
            )
        };
        rules.sort_by(|&a, &b| {
            let ((na, da), (nb, db)) = (value(a), value(b));
            nb.saturating_mul(da)
                .cmp(&na.saturating_mul(db))
                .then_with(|| a.slot().cmp(&b.slot()))
        });
    }

    /// Accumulates `Tree`-stage heuristic work separately so `PreLp` and `Root`
    /// heuristic spending does not exhaust the tree 15% `global_cap`.
    pub fn record_tree_work(&mut self, work_sub_ticks: u64) {
        if let Some(entry) = self.slots.get_mut(TREE_GLOBAL_SLOT.index()) {
            entry.work_spent_sub_ticks = entry.work_spent_sub_ticks.saturating_add(work_sub_ticks);
        }
    }

    /// Returns cumulative `Tree`-stage heuristic work recorded via [`Self::record_tree_work`].
    #[must_use]
    pub fn tree_work_spent_sub_ticks(&self) -> u64 {
        self.slots
            .get(TREE_GLOBAL_SLOT.index())
            .map_or(0, |s| s.work_spent_sub_ticks)
    }

    /// Accumulates inline live-node diving work separately from periodic tree heuristics so
    /// live-dive spend never consumes periodic `std_pool` or `lns_pool` credits.
    pub fn record_live_dive_work(&mut self, work_sub_ticks: u64) {
        if let Some(entry) = self.slots.get_mut(LIVE_DIVE_GLOBAL_SLOT.index()) {
            entry.work_spent_sub_ticks = entry.work_spent_sub_ticks.saturating_add(work_sub_ticks);
        }
    }

    /// Returns cumulative inline live-node diving work recorded via [`Self::record_live_dive_work`].
    #[must_use]
    pub fn live_dive_work_spent_sub_ticks(&self) -> u64 {
        self.slots
            .get(LIVE_DIVE_GLOBAL_SLOT.index())
            .map_or(0, |s| s.work_spent_sub_ticks)
    }

    /// Returns `true` once the one-shot tree deferred-root heuristic pass has been dispatched.
    #[must_use]
    pub fn is_deferred_root_fired(&self) -> bool {
        self.slots
            .get(DEFERRED_ROOT_SLOT.index())
            .is_some_and(|s| s.calls > 0)
    }

    /// Marks the one-shot tree deferred-root heuristic pass as dispatched across barriers.
    pub fn mark_deferred_root_fired(&mut self) {
        if let Some(entry) = self.slots.get_mut(DEFERRED_ROOT_SLOT.index()) {
            entry.calls = entry.calls.saturating_add(1);
        }
    }

    /// Returns the cumulative `NodeLp` work (in sub-ticks) recorded at the most recent tree
    /// attempt for `slot`.
    #[must_use]
    pub fn tree_lp_checkpoint(&self, slot: policy::HeuristicSlot) -> u64 {
        self.slots
            .get(slot.index())
            .map_or(0, |s| s.tree_lp_checkpoint_sub_ticks)
    }

    /// Records the cumulative `NodeLp` work (in sub-ticks) at the latest tree attempt for `slot`
    /// without altering global aggregate counters.
    pub fn record_tree_lp_checkpoint(&mut self, slot: policy::HeuristicSlot, lp_sub: u64) {
        if slot == policy::HeuristicSlot::GLOBAL {
            return;
        }
        if let Some(entry) = self.slots.get_mut(slot.index()) {
            entry.tree_lp_checkpoint_sub_ticks = entry.tree_lp_checkpoint_sub_ticks.max(lp_sub);
        }
        if is_dive_family_slot(slot)
            && let Some(dive_entry) = self.slots.get_mut(DIVE_FAMILY_SLOT.index())
        {
            dive_entry.tree_lp_checkpoint_sub_ticks =
                dive_entry.tree_lp_checkpoint_sub_ticks.max(lp_sub);
        }
    }

    /// Records one tree-stage call of `slot` that spent `work_sub_ticks`.
    pub fn record_tree_call(&mut self, slot: policy::HeuristicSlot, work_sub_ticks: u64) {
        if slot == policy::HeuristicSlot::GLOBAL {
            return;
        }
        if let Some(entry) = self.slots.get_mut(slot.index()) {
            entry.tree_calls = entry.tree_calls.saturating_add(1);
            entry.tree_work_spent_sub_ticks = entry
                .tree_work_spent_sub_ticks
                .saturating_add(work_sub_ticks);
        }
        if is_dive_family_slot(slot)
            && let Some(dive_entry) = self.slots.get_mut(DIVE_FAMILY_SLOT.index())
        {
            dive_entry.tree_calls = dive_entry.tree_calls.saturating_add(1);
            dive_entry.tree_work_spent_sub_ticks = dive_entry
                .tree_work_spent_sub_ticks
                .saturating_add(work_sub_ticks);
        }
    }

    /// Mean tree call cost (sub-ticks) of `rule`'s family; dive arms share one history since
    /// they differ only in fixing order. `0` before the first call.
    #[must_use]
    pub fn tree_family_average_work_sub_ticks(&self, rule: RuleFamily) -> u64 {
        let (calls, work) = match rule {
            RuleFamily::Dive(_) => DiveArm::ALL.iter().fold((0_u64, 0_u64), |(c, w), &arm| {
                let stat = self.slot(RuleFamily::Dive(arm).slot());
                (
                    c.saturating_add(stat.tree_calls),
                    w.saturating_add(stat.tree_work_spent_sub_ticks),
                )
            }),
            _ => {
                let stat = self.slot(rule.slot());
                (stat.tree_calls, stat.tree_work_spent_sub_ticks)
            }
        };

        work.checked_div(calls).unwrap_or(0)
    }

    /// Computes the deterministic LP-work cooldown (in sub-ticks) for `slot`, doubling per
    /// consecutive miss up to `cfg.miss_backoff_max_shift` and resetting when a hit clears misses.
    #[must_use]
    pub fn tree_cooldown_sub_ticks(
        &self,
        slot: policy::HeuristicSlot,
        has_incumbent: bool,
        cfg: &policy::LedgerPolicy,
    ) -> u64 {
        let base = base_tree_cooldown_sub_ticks(slot, has_incumbent);
        let stat = self.slot(slot);
        let max_shift = if slot_lns_class(slot) == heur::LnsClass::Lns {
            u32::from(cfg.miss_backoff_max_shift.get()).min(MAX_LNS_BACKOFF_SHIFT)
        } else {
            u32::from(cfg.miss_backoff_max_shift.get())
        };
        let shift = stat
            .consecutive_misses
            .min(max_shift)
            .min(MAX_COOLDOWN_SHIFT);

        base.checked_shl(shift).unwrap_or(u64::MAX)
    }

    /// Returns `true` when cumulative `NodeLp` work `lp_sub` has advanced past `slot`'s
    /// exponential LP-interval cooldown since its last attempt.
    #[must_use]
    pub fn is_tree_slot_due(
        &self,
        slot: policy::HeuristicSlot,
        lp_sub: u64,
        has_incumbent: bool,
        cfg: &policy::LedgerPolicy,
    ) -> bool {
        let stat = self.slot(slot);
        let cooldown_sub = self.tree_cooldown_sub_ticks(slot, has_incumbent, cfg);
        let last_lp_sub = self.tree_lp_checkpoint(slot);
        if stat.calls == 0 && last_lp_sub == 0 {
            return lp_sub >= cooldown_sub / 4;
        }

        lp_sub.saturating_sub(last_lp_sub) >= cooldown_sub
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArmObservation {
    reward_ppm: u64,
    work_sub_ticks: u64,
}

#[derive(Clone, Debug, Default)]
struct ArmWindowState {
    window: VecDeque<ArmObservation>,
    total_calls: u64,
    total_successes: u64,
}

/// Sliding-window UCB1 / round-robin bandit choosing among the eight diving
/// arms without permanent `core_found == 0` lockouts.
#[derive(Clone, Debug)]
pub struct DiveBandit {
    mode: policy::DiveBanditMode,
    window_cap: usize,
    exploration_per_mille: u32,
    round_robin_cursor: usize,
    total_pulls: u64,
    arms: [ArmWindowState; 8],
}

impl DiveBandit {
    /// Constructs a diving bandit initialized from `policy`.
    #[must_use]
    pub fn from_policy(cfg: &policy::DiveAndPumpPolicy) -> Self {
        Self {
            mode: cfg.bandit_mode,
            window_cap: usize::try_from(cfg.bandit_window.get())
                .unwrap_or(32)
                .max(1),
            exploration_per_mille: cfg.bandit_exploration_per_mille.get(),
            round_robin_cursor: 0,
            total_pulls: 0,
            arms: Default::default(),
        }
    }

    /// Returns total recorded arm pulls across the sliding bandit history.
    #[must_use]
    pub const fn total_pulls(&self) -> u64 {
        self.total_pulls
    }

    /// Selects the next enabled [`DiveArm`] given `enabled_mask` bitset (`bit i`
    /// controls [`DiveArm::ALL`]`[i]`), ensuring failed early probes naturally
    /// recover once evicted from the sliding window.
    #[must_use]
    pub fn select_arm(&mut self, enabled_mask: u8) -> Option<DiveArm> {
        if enabled_mask == 0 {
            return None;
        }

        if self.mode == policy::DiveBanditMode::RoundRobin {
            for step in 0..8 {
                let idx = (self.round_robin_cursor + step) % 8;
                if (enabled_mask & (1_u8 << idx)) != 0 {
                    self.round_robin_cursor = (idx + 1) % 8;

                    return DiveArm::ALL.get(idx).copied();
                }
            }

            return None;
        }

        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            if self.arms.get(idx).is_some_and(|st| st.total_calls == 0) {
                return Some(arm);
            }
        }

        let ln_total = ((self.total_pulls.max(1) as f64) + 1.0).ln().max(0.0);
        let c_explore = f64::from(self.exploration_per_mille) / 1_000.0;

        let mut best_arm: Option<DiveArm> = None;
        let mut best_score = f64::NEG_INFINITY;

        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            let Some(state) = self.arms.get(idx) else {
                continue;
            };
            let n_win = state.window.len();
            let score = if n_win == 0 {
                f64::INFINITY
            } else {
                let sum_reward: u128 = state
                    .window
                    .iter()
                    .map(|obs| u128::from(obs.reward_ppm))
                    .sum();
                let sum_wu: u128 = state
                    .window
                    .iter()
                    .map(|obs| {
                        u128::from(
                            clock::DetClock::sub_ticks_to_work_units(obs.work_sub_ticks).max(1),
                        )
                    })
                    .sum();
                let mean_reward = (sum_reward as f64) / ((n_win as f64) * 1_000_000.0);
                let mean_work = ((sum_wu as f64) / (n_win as f64)).max(1.0);
                let efficiency = mean_reward / mean_work.log2().max(1.0);
                let ucb = c_explore * (ln_total / (n_win as f64)).sqrt();

                efficiency + ucb
            };

            if best_arm.is_none() || score.total_cmp(&best_score).is_gt() {
                best_score = score;
                best_arm = Some(arm);
            }
        }

        best_arm
    }

    /// Records an outcome (`reward_ppm` normalized to `0..=1_000_000`) into `arm`'s
    /// bounded sliding window, evicting oldest entries rather than locking out `arm`.
    pub fn record_outcome(&mut self, arm: DiveArm, reward_ppm: u64, work_sub_ticks: u64) {
        self.total_pulls = self.total_pulls.saturating_add(1);
        let Some(state) = self.arms.get_mut(arm.index()) else {
            return;
        };
        state.total_calls = state.total_calls.saturating_add(1);
        if reward_ppm > 0 {
            state.total_successes = state.total_successes.saturating_add(1);
        }
        if state.window.len() >= self.window_cap {
            let _ = state.window.pop_front();
        }
        state.window.push_back(ArmObservation {
            reward_ppm,
            work_sub_ticks: work_sub_ticks.max(1),
        });
    }

    /// Returns cumulative `(calls, successes)` observed for `arm`.
    #[must_use]
    pub fn arm_totals(&self, arm: DiveArm) -> (u64, u64) {
        self.arms
            .get(arm.index())
            .map_or((0, 0), |st| (st.total_calls, st.total_successes))
    }

    /// Returns active sliding-window sample count for `arm`.
    #[must_use]
    pub fn arm_window_len(&self, arm: DiveArm) -> usize {
        self.arms.get(arm.index()).map_or(0, |st| st.window.len())
    }

    /// Selects the highest-priority enabled [`DiveArm`] directly from ledger [`heur::SlotStats`]
    /// using `cfg` (`RoundRobin` vs `SlidingWindowUcb`), ensuring deterministic consistency across
    /// periodic diving, live-node diving, and parallel root diving.
    #[must_use]
    pub fn select_arm_from_slot_stats(
        stats: &[heur::SlotStats; 8],
        cfg: &policy::DiveAndPumpPolicy,
        enabled_mask: u8,
    ) -> Option<DiveArm> {
        if enabled_mask == 0 {
            return None;
        }
        if cfg.bandit_mode == policy::DiveBanditMode::RoundRobin {
            let mut best: Option<(u64, DiveArm)> = None;
            for arm in DiveArm::ALL {
                let idx = arm.index();
                if (enabled_mask & (1_u8 << idx)) == 0 {
                    continue;
                }
                let calls = stats.get(idx).map_or(0, |st| st.calls);
                if best.is_none_or(|(bc, ba)| calls < bc || (calls == bc && idx < ba.index())) {
                    best = Some((calls, arm));
                }
            }
            return best.map(|(_, arm)| arm);
        }

        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            if stats.get(idx).is_some_and(|st| st.calls == 0) {
                return Some(arm);
            }
        }

        let window_cap = u64::from(cfg.bandit_window.get()).max(1);
        let total_pulls = stats
            .iter()
            .map(|st| st.calls.min(window_cap))
            .sum::<u64>()
            .max(1);
        let ln_total = ((total_pulls as f64) + 1.0).ln().max(0.0);
        let c_explore = f64::from(cfg.bandit_exploration_per_mille.get()) / 1_000.0;

        let mut best: Option<(f64, DiveArm)> = None;
        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            let Some(st) = stats.get(idx) else {
                continue;
            };
            let n_win = (st.calls.min(window_cap).max(1)) as f64;
            let hit_rate = (st.successes as f64) / (st.calls.max(1) as f64);
            let imp_bonus = ((st.best_improvement_ppm as f64) / 1_000_000.0).clamp(0.0, 1.0);
            let miss_shift = i32::try_from(st.consecutive_misses.min(4)).unwrap_or(4);
            let miss_decay = 0.5_f64.powi(miss_shift);
            let mean_reward = (hit_rate * (0.5 + 0.5 * imp_bonus) * miss_decay).clamp(0.0, 1.0);
            let mean_wu =
                clock::DetClock::sub_ticks_to_work_units(st.work_spent_sub_ticks / st.calls.max(1))
                    .max(1) as f64;
            let mean_work = mean_wu.log2().max(1.0);
            let efficiency = mean_reward / mean_work;
            let ucb = c_explore * (ln_total / n_win).sqrt();
            let score = efficiency + ucb;

            if best.is_none_or(|(bs, ba)| {
                score.total_cmp(&bs).is_gt() || (score.total_cmp(&bs).is_eq() && idx < ba.index())
            }) {
                best = Some((score, arm));
            }
        }

        best.map(|(_, arm)| arm)
    }

    /// Selects the highest-priority enabled [`DiveArm`] using sliding-window history from
    /// bounded `bandit_window` rings (`live == false` for periodic slots `11..=18`, `true` for `30..=37`).
    #[must_use]
    pub(crate) fn select_arm_from_windows(
        windows: &[heur::BanditWindowRing; 8],
        calls: &[u64; 8],
        cfg: &policy::DiveAndPumpPolicy,
        enabled_mask: u8,
    ) -> Option<DiveArm> {
        if enabled_mask == 0 {
            return None;
        }
        if cfg.bandit_mode == policy::DiveBanditMode::RoundRobin {
            let mut best: Option<(u64, DiveArm)> = None;
            for arm in DiveArm::ALL {
                let idx = arm.index();
                if (enabled_mask & (1_u8 << idx)) == 0 {
                    continue;
                }
                let arm_calls = calls.get(idx).copied().unwrap_or(0);
                if best
                    .is_none_or(|(bc, ba)| arm_calls < bc || (arm_calls == bc && idx < ba.index()))
                {
                    best = Some((arm_calls, arm));
                }
            }
            return best.map(|(_, arm)| arm);
        }

        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            if calls.get(idx).copied().unwrap_or(0) == 0 {
                return Some(arm);
            }
        }

        let window_cap = usize::try_from(cfg.bandit_window.get())
            .unwrap_or(heur::LEDGER_BANDIT_WINDOW_CAP)
            .clamp(1, heur::LEDGER_BANDIT_WINDOW_CAP);
        let mut scratch = [heur::BanditWindowSample::default(); heur::LEDGER_BANDIT_WINDOW_CAP];
        let mut counts = [0_usize; 8];
        let mut total_pulls = 0_usize;
        for arm in DiveArm::ALL {
            let idx = arm.index();
            if let Some(ring) = windows.get(idx) {
                let n = ring.copy_recent(window_cap, &mut scratch);
                if let Some(c) = counts.get_mut(idx) {
                    *c = n;
                }
                total_pulls = total_pulls.saturating_add(n);
            }
        }
        if total_pulls == 0 {
            let stats = [heur::SlotStats::default(); 8];
            return Self::select_arm_from_slot_stats(&stats, cfg, enabled_mask);
        }

        let ln_total = ((total_pulls as f64) + 1.0).ln().max(0.0);
        let c_explore = f64::from(cfg.bandit_exploration_per_mille.get()) / 1_000.0;
        let mut best: Option<(f64, DiveArm)> = None;
        for arm in DiveArm::ALL {
            let idx = arm.index();
            if (enabled_mask & (1_u8 << idx)) == 0 {
                continue;
            }
            let Some(ring) = windows.get(idx) else {
                continue;
            };
            let n = ring.copy_recent(window_cap, &mut scratch);
            if n == 0 {
                return Some(arm);
            }
            let slice = scratch.get(..n).unwrap_or(&[]);
            let sum_reward: u128 = slice.iter().map(|s| u128::from(s.reward_ppm())).sum();
            let sum_wu: u128 = slice.iter().map(|s| u128::from(s.work_wu().max(1))).sum();
            let trailing_misses = slice
                .iter()
                .rev()
                .take_while(|s| s.reward_ppm() == 0)
                .count();
            let miss_shift = i32::try_from(trailing_misses.min(4)).unwrap_or(4);
            let miss_decay = 0.5_f64.powi(miss_shift);
            let mean_reward =
                ((sum_reward as f64) / ((n as f64) * 1_000_000.0) * miss_decay).clamp(0.0, 1.0);
            let mean_wu = ((sum_wu as f64) / (n as f64)).max(1.0);
            let efficiency = mean_reward / mean_wu.log2().max(1.0);
            let ucb = c_explore * (ln_total / (n as f64)).sqrt();
            let score = efficiency + ucb;

            if best.is_none_or(|(bs, ba)| {
                score.total_cmp(&bs).is_gt() || (score.total_cmp(&bs).is_eq() && idx < ba.index())
            }) {
                best = Some((score, arm));
            }
        }

        best.map(|(_, arm)| arm)
    }

    /// Selects an enabled [`DiveArm`] using bounded sliding windows stored on `ledger`.
    #[must_use]
    pub fn select_arm_from_ledger(
        ledger: &heur::HeuristicLedger,
        live: bool,
        cfg: &policy::DiveAndPumpPolicy,
        enabled_mask: u8,
    ) -> Option<DiveArm> {
        let windows = DiveArm::ALL.map(|arm| {
            ledger
                .arm_window(arm.index(), live)
                .copied()
                .unwrap_or_default()
        });
        let calls = DiveArm::ALL.map(|arm| {
            let slot = if live {
                live_dive_slot(arm)
            } else {
                RuleFamily::Dive(arm).slot()
            };
            ledger.slot(slot).calls
        });
        let has_samples = calls.iter().any(|&c| c > 0);
        if !has_samples {
            let stats = [heur::SlotStats::default(); 8];
            return Self::select_arm_from_slot_stats(&stats, cfg, enabled_mask);
        }
        Self::select_arm_from_windows(&windows, &calls, cfg, enabled_mask)
    }

    /// Ranks all 8 [`DiveArm`]s deterministically from `ledger` using `cfg`, placing the
    /// highest-scoring bandit choice first.
    #[must_use]
    pub fn rank_arms_from_ledger(
        ledger: &heur::HeuristicLedger,
        cfg: &policy::DiveAndPumpPolicy,
    ) -> [DiveArm; 8] {
        let mut mask = u8::MAX;
        let mut out = DiveArm::ALL;
        for slot in &mut out {
            if let Some(arm) = Self::select_arm_from_ledger(ledger, false, cfg, mask) {
                *slot = arm;
                mask &= !(1_u8 << arm.index());
            }
        }
        out
    }
}

/// Entry stored in [`CandidatePool`] pairing exact values and lexicographic rank.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolEntry {
    /// Exact primal candidate values and primary objective.
    pub candidate: heur::PrimalCandidate,
    /// Full lexicographic objective vector across all active model levels.
    pub rank_objectives: Vec<number::Rational>,
    /// Monotonic deterministic sequence number at insertion.
    pub sequence: u64,
}

/// Deterministic bounded pool of verified primal solutions supporting `Crossover`,
/// `Dins`, `LocalBranching`, `Proximity`, and `Polish`.
#[derive(Clone, Debug)]
pub struct CandidatePool {
    max_entries: usize,
    next_sequence: u64,
    entries: Vec<PoolEntry>,
}

impl CandidatePool {
    /// Creates an empty candidate pool retaining up to `max_entries` sorted entries.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            next_sequence: 0,
            entries: Vec::new(),
        }
    }

    /// Inserts `candidate` with full lexicographic evaluation against `km`,
    /// deduplicating identical solutions deterministically. Returns `true` when
    /// retained as a new or strictly better pool entry.
    pub fn insert(&mut self, km: &model::Model, candidate: heur::PrimalCandidate) -> bool {
        if self
            .entries
            .iter()
            .any(|existing| existing.candidate.values == candidate.values)
        {
            return false;
        }

        let rank_objectives = crate::heur::verify::evaluate_all_objectives(km, &candidate.values);
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);

        self.entries.push(PoolEntry {
            candidate,
            rank_objectives,
            sequence,
        });
        self.entries.sort_by(|a, b| {
            a.rank_objectives
                .cmp(&b.rank_objectives)
                .then_with(|| a.sequence.cmp(&b.sequence))
        });

        if self.entries.len() > self.max_entries {
            let trimmed_seq = self.entries.get(self.max_entries).map(|e| e.sequence);
            self.entries.truncate(self.max_entries);

            trimmed_seq != Some(sequence)
        } else {
            true
        }
    }

    /// Returns the lexicographically best pool entry, if present.
    #[must_use]
    pub fn best(&self) -> Option<&PoolEntry> {
        self.entries.first()
    }

    /// Returns all retained pool entries in canonical sorted order.
    #[must_use]
    pub fn entries(&self) -> &[PoolEntry] {
        &self.entries
    }

    /// Selects a deterministic diverse partner differing from `best` on maximum
    /// integer coordinate positions for `Crossover` and `Dins`.
    #[must_use]
    pub fn diverse_partner(&self, km: &model::Model) -> Option<&PoolEntry> {
        let best = self.entries.first()?;
        let mut chosen: Option<&PoolEntry> = None;
        let mut best_hamming = 0_usize;

        for entry in self.entries.iter().skip(1) {
            let mut hamming = 0_usize;
            for (idx, spec) in km.columns().iter().enumerate() {
                if spec.integrality == milp_core::problem::column::Integrality::Integer
                    && entry.candidate.values.get(idx) != best.candidate.values.get(idx)
                {
                    hamming = hamming.saturating_add(1);
                }
            }
            if chosen.is_none() || hamming > best_hamming {
                best_hamming = hamming;
                chosen = Some(entry);
            }
        }

        chosen
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::number;

    use crate::kernel::metrics;
    use crate::{heur, policy};

    #[test]
    fn lns_useful_cost_moves_from_priced_prior_to_measured_samples() {
        let rens = super::RuleFamily::Rens;
        let empty = heur::HeuristicLedger::new();
        let mut prev = 0_u64;
        for setup in [1_024_u64, 65_536, 4_194_304] {
            for root_lp in [1_024_u64, 16_384, 131_072, 1_048_576] {
                let prior = super::LnsCostPrior {
                    setup_sub_ticks: setup,
                    lp_sub_ticks: root_lp,
                    dive_sub_ticks: root_lp,
                };
                let useful = empty.lns_useful_cost_sub_ticks(rens, prior);
                assert_eq!(useful, setup + 2 * root_lp);
                assert!(useful > prev || root_lp == 1_024);
                prev = useful;
            }
        }

        let prior = super::LnsCostPrior {
            setup_sub_ticks: 1 << 30,
            lp_sub_ticks: 1 << 30,
            dive_sub_ticks: 1 << 30,
        };
        let mut ledger = heur::HeuristicLedger::new();
        ledger.record_submip_reach(rens.slot(), 9_999, super::submip::SubMipReach::NotRun);
        ledger.record_submip_reach(
            policy::HeuristicSlot::GLOBAL,
            9_999,
            super::submip::SubMipReach::ExpiredBeforeRoot,
        );
        assert_eq!(ledger, heur::HeuristicLedger::new());

        // Entry is the spend before the sub-root LP's end; the dive runs to the first leaf.
        ledger.record_submip_reach(
            rens.slot(),
            1_000,
            super::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 300,
                to_first_leaf_sub_ticks: Some(100),
                expired: false,
            },
        );
        assert_eq!(ledger.lns_useful_cost_sub_ticks(rens, prior), 800);
        // A call cut short records twice its spend on the mark it missed.
        ledger.record_submip_reach(
            rens.slot(),
            500,
            super::submip::SubMipReach::ExpiredBeforeRoot,
        );
        ledger.record_submip_reach(
            rens.slot(),
            900,
            super::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 400,
                to_first_leaf_sub_ticks: None,
                expired: true,
            },
        );
        let entry = (700 + 1_000 + 500) / 3;
        let dive = (100 + 800) / 2;
        assert_eq!(ledger.lns_useful_cost_sub_ticks(rens, prior), entry + dive);

        let mut merged = heur::HeuristicLedger::new();
        merged.merge_barrier_delta(&ledger);
        merged.merge_barrier_delta(&ledger);
        assert_eq!(merged.lns_useful_cost_sub_ticks(rens, prior), entry + dive);
        assert_eq!(merged.slot(rens.slot()).entry_samples, 6);
    }

    #[test]
    fn unmeasured_lns_rule_takes_pooled_entry_and_tree_prior_prices_cold_entry_warm_dive() {
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        let solved = |after, leaf| super::submip::SubMipReach::RootSolved {
            after_root_sub_ticks: after,
            to_first_leaf_sub_ticks: Some(leaf),
            expired: false,
        };
        let dins = super::RuleFamily::Dins;
        // Ladder over root LP work, measured cold solve (absent or present), model nonzeros, mean
        // node LP and K measured rules.
        for root_lp in [wu(1_000), wu(64_000), wu(4_000_000)] {
            for cold in [None, Some(root_lp / 8)] {
                for (nnz, node_lp) in [(100_usize, 0), (10_000, wu(10)), (1_000_000, wu(50_000))] {
                    let mut m = metrics::Metrics::new();
                    m.merge_delta(&metrics::MetricsDelta {
                        nodes_processed: 10,
                        ..Default::default()
                    });
                    m.record_phase(metrics::Phase::RootLp, root_lp);
                    m.record_phase(metrics::Phase::NodeLp, node_lp * 10);
                    if let Some(c) = cold {
                        m.merge_lp_cost(crate::kernel::lp_cost::LpCostRecord::measured(c, 10_000));
                    }
                    let prior = super::LnsCostPrior::for_tree(wu(100), nnz, &m);
                    let lp = cold.map_or(root_lp, |c| (c * nnz as u64 / 10_000).max(1));
                    let dive = if node_lp > 0 { node_lp } else { lp };
                    assert_eq!((prior.lp_sub_ticks, prior.dive_sub_ticks), (lp, dive));
                    let empty = heur::HeuristicLedger::new();
                    assert_eq!(
                        empty.lns_useful_cost_sub_ticks(dins, prior),
                        wu(100) + lp + dive
                    );

                    let measured = [
                        super::RuleFamily::Rens,
                        super::RuleFamily::Rins,
                        super::RuleFamily::Crossover,
                    ];
                    for k in 1..=measured.len() {
                        let mut ledger = heur::HeuristicLedger::new();
                        let mut entry_sum = 0_u64;
                        for (i, rule) in measured.iter().take(k).enumerate() {
                            let scale = u64::try_from(i + 1).unwrap_or(1);
                            let (entry, leaf) = (root_lp / 4 * scale, root_lp / 8 * scale);
                            ledger.record_submip_reach(
                                rule.slot(),
                                entry + leaf,
                                solved(leaf, leaf),
                            );
                            entry_sum += entry;
                        }
                        let n = u64::try_from(k).unwrap_or(1);
                        // Entry pools across rules; the dive is rule-specific.
                        assert_eq!(
                            ledger.lns_useful_cost_sub_ticks(dins, prior),
                            entry_sum / n + dive
                        );
                        assert_eq!(
                            ledger.lns_useful_cost_sub_ticks(super::RuleFamily::Rens, prior),
                            (root_lp / 4 + root_lp / 8).max(1)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tree_cost_samples_reach_the_barrier_delta() {
        let rins = super::RuleFamily::Rins.slot();
        let mut worker = heur::HeuristicLedger::new();
        worker.record_submip_reach(
            rins,
            900,
            super::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 400,
                to_first_leaf_sub_ticks: Some(100),
                expired: false,
            },
        );
        let before = worker;
        worker.record_submip_reach(
            rins,
            700,
            super::submip::SubMipReach::RootSolved {
                after_root_sub_ticks: 300,
                to_first_leaf_sub_ticks: Some(200),
                expired: false,
            },
        );
        let mut delta = heur::HeuristicLedger::new();
        delta.absorb_cost_samples(&before, &worker);
        let mut shared = before;
        shared.merge_barrier_delta(&delta);
        assert_eq!(shared, worker);
        assert_eq!(delta.slot(rins).entry_samples, 1);
        assert_eq!(delta.slot(rins).entry_sum_sub_ticks, 400);
    }

    #[test]
    fn lns_rules_rank_by_success_per_useful_work_with_canonical_ties() {
        let prior = super::LnsCostPrior {
            setup_sub_ticks: 1_000,
            lp_sub_ticks: 1_000,
            dive_sub_ticks: 1_000,
        };
        let all = [
            super::RuleFamily::Proximity,
            super::RuleFamily::Rins,
            super::RuleFamily::Rens,
        ];
        for k in 1..=all.len() {
            let mut rules = all.get(..k).map(<[_]>::to_vec).unwrap_or_default();
            heur::HeuristicLedger::new().rank_lns_rules(&mut rules, prior);
            let mut canonical = rules.clone();
            canonical.sort_by_key(|r| r.slot());
            assert_eq!(rules, canonical, "ties go by canonical slot (K = {k})");
        }

        // A cheaper measured call outranks an equal success record; a success outranks a miss.
        let mut ledger = heur::HeuristicLedger::new();
        let solved = |leaf| super::submip::SubMipReach::RootSolved {
            after_root_sub_ticks: leaf,
            to_first_leaf_sub_ticks: Some(leaf),
            expired: false,
        };
        ledger.record_submip_reach(super::RuleFamily::Proximity.slot(), 200, solved(100));
        ledger.record_submip_reach(super::RuleFamily::Rins.slot(), 2_000, solved(1_000));
        let mut rules = all.to_vec();
        ledger.rank_lns_rules(&mut rules, prior);
        assert_eq!(rules.first(), Some(&super::RuleFamily::Proximity));
        ledger.record(heur::LedgerDelta::new(
            super::RuleFamily::Rins.slot(),
            1,
            heur::SlotOutcome::FoundSolution,
            0,
        ));
        ledger.record(heur::LedgerDelta::new(
            super::RuleFamily::Rens.slot(),
            1,
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.rank_lns_rules(&mut rules, prior);
        let rins = rules.iter().position(|r| *r == super::RuleFamily::Rins);
        let rens = rules.iter().position(|r| *r == super::RuleFamily::Rens);
        assert!(rins < rens);
    }

    #[test]
    fn tree_call_history_pools_dive_arms_and_merges_across_workers() {
        let fractional = super::RuleFamily::Dive(super::DiveArm::Fractional);
        let guided = super::RuleFamily::Dive(super::DiveArm::Guided);
        let shift = super::RuleFamily::Shift;
        let mut main = heur::HeuristicLedger::new();
        assert_eq!(main.tree_family_average_work_sub_ticks(fractional), 0);

        main.record_tree_call(fractional.slot(), 1_000);
        let mut peer = heur::HeuristicLedger::new();
        peer.record_tree_call(guided.slot(), 3_000);
        peer.record_tree_call(shift.slot(), 50);
        peer.record_tree_call(policy::HeuristicSlot::GLOBAL, 9_999);
        main.merge_barrier_delta(&peer);

        // Both dive arms read the pooled dive history; other rules keep their own.
        assert_eq!(main.tree_family_average_work_sub_ticks(fractional), 2_000);
        assert_eq!(main.tree_family_average_work_sub_ticks(guided), 2_000);
        assert_eq!(main.tree_family_average_work_sub_ticks(shift), 50);
        assert_eq!(main.slot(guided.slot()).tree_calls, 1);
        assert_eq!(
            main.global().tree_calls,
            0,
            "the aggregate slot is never a tree rule"
        );
        assert_eq!(
            main.slot(guided.slot()).calls,
            0,
            "tree history leaves call counts alone"
        );
    }

    #[test]
    fn uniform_lns_dual_bound_improved_skips_all_lns_and_halves_standard() {
        let mut slots = [heur::SlotStats::default(); policy::HEURISTIC_SLOT_COUNT];
        for desc in super::RULE_DESCRIPTORS {
            if let Some(entry) = slots.get_mut(desc.slot.index()) {
                entry.calls = 4;
                entry.consecutive_misses = 8;
            }
        }

        let submip = policy::SubMipPolicy::default();
        super::apply_dual_bound_improved(&mut slots, &submip);

        for desc in super::RULE_DESCRIPTORS {
            let misses = slots
                .get(desc.slot.index())
                .map_or(0, |s| s.consecutive_misses);
            if desc.lns_class == heur::LnsClass::Lns {
                assert_eq!(misses, 8, "LNS rule {:?} must stay exempt", desc.rule);
            } else {
                assert_eq!(misses, 4, "standard rule {:?} must halve misses", desc.rule);
            }
        }

        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Rins.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Rens.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Crossover.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Dins.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::LocalBranching.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Proximity.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Polish.slot()),
            heur::LnsClass::Lns
        );
        assert_eq!(
            super::slot_lns_class(super::RuleFamily::Dive(super::DiveArm::BasisRoom).slot()),
            heur::LnsClass::Standard
        );
    }

    #[test]
    fn sliding_window_ucb_recovers_after_zero_reward_failures_without_lockout() {
        let cfg = policy::DiveAndPumpPolicy {
            bandit_window: policy::PositiveCount::const_new(4),
            ..Default::default()
        };
        let mut bandit = super::DiveBandit::from_policy(&cfg);
        let mask = 0b1111_1111_u8;

        for expected in super::DiveArm::ALL {
            let picked = bandit.select_arm(mask);
            assert_eq!(picked, Some(expected));
            bandit.record_outcome(expected, 0, 100);
        }

        bandit.record_outcome(super::DiveArm::BasisRoom, 900_000, 32);
        assert_eq!(bandit.arm_window_len(super::DiveArm::BasisRoom), 2);

        for _ in 0..24 {
            let arm = bandit
                .select_arm(mask)
                .expect("an arm must remain selectable");
            let reward = if arm == super::DiveArm::Pseudocost {
                850_000
            } else {
                0
            };
            bandit.record_outcome(arm, reward, 16);
        }

        for arm in super::DiveArm::ALL {
            assert!(
                bandit.arm_window_len(arm) <= 4,
                "window cap must evict old zero-reward entries"
            );
            assert!(
                bandit.arm_totals(arm).0 >= 1,
                "every arm must stay active without permanent lockout"
            );
        }
        let _ = number::Rational::zero();
    }

    #[test]
    fn lns_allowance_backs_off_smoothly_to_lns_floor_shift_on_small_misses() {
        let mut slots = [heur::SlotStats::default(); policy::HEURISTIC_SLOT_COUNT];
        let rins_slot = super::RuleFamily::Rins.slot();
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        if let Some(entry) = slots.get_mut(rins_slot.index()) {
            entry.calls = 3;
            entry.consecutive_misses = 3;
            entry.work_spent_sub_ticks = 9_000;
        }
        let heur_pol = policy::HeurPolicy::default();
        let useful = wu(32_768);
        let allowance = super::compute_stage_allowance(
            &slots,
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: 10_000_000,
                cumulative_lp_work_sub_ticks: 5_000_000,
                tree_nodes_explored: 32,
                integer_density_per_mille: policy::PerMille::const_clamped(500),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: useful,
                tree_lp_axis_sub_ticks: 0,
            },
            &heur_pol.ledger,
            &heur_pol.submip,
        );
        let expected_floor = useful >> super::MAX_LNS_BACKOFF_SHIFT;
        assert_eq!(
            allowance, expected_floor,
            "LNS allowance must back off smoothly and stay floored at one useful call >> MAX_LNS_BACKOFF_SHIFT until due"
        );
    }

    #[test]
    fn tree_lp_interval_cooldown_backs_off_exponentially_and_resets_on_hit() {
        let mut ledger = heur::HeuristicLedger::new();
        let cfg = policy::LedgerPolicy::default();
        let slot = super::RuleFamily::Rounding.slot();
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;

        // First call gates until lp_sub >= base / 4 (2,048 WU for Rounding).
        assert!(!ledger.is_tree_slot_due(slot, wu(1_000), false, &cfg));
        assert!(ledger.is_tree_slot_due(slot, wu(2_048), false, &cfg));

        // Miss #1 at 2,048 WU -> cooldown doubles from 8,192 WU to 16,384 WU.
        ledger.record(heur::LedgerDelta::new(
            slot,
            wu(256),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(slot, wu(2_048));
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(slot, false, &cfg),
            wu(16_384)
        );
        assert!(!ledger.is_tree_slot_due(slot, wu(18_431), false, &cfg));
        assert!(ledger.is_tree_slot_due(slot, wu(18_432), false, &cfg));

        // Miss #2 at 18,432 WU -> cooldown doubles again to 32,768 WU.
        ledger.record(heur::LedgerDelta::new(
            slot,
            wu(256),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(slot, wu(18_432));
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(slot, false, &cfg),
            wu(32_768)
        );
        assert!(!ledger.is_tree_slot_due(slot, wu(51_199), false, &cfg));
        assert!(ledger.is_tree_slot_due(slot, wu(51_200), false, &cfg));

        // Hit resets consecutive misses and restores base cooldown (8,192 WU).
        ledger.record(heur::LedgerDelta::new(
            slot,
            wu(256),
            heur::SlotOutcome::FoundSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(slot, wu(51_200));
        assert_eq!(ledger.tree_cooldown_sub_ticks(slot, false, &cfg), wu(8_192));
        assert!(!ledger.is_tree_slot_due(slot, wu(59_391), false, &cfg));
        assert!(ledger.is_tree_slot_due(slot, wu(59_392), false, &cfg));

        // Barrier merge preserves the maximum LP checkpoint across workers.
        let mut peer = heur::HeuristicLedger::new();
        peer.record(heur::LedgerDelta::new(
            slot,
            wu(128),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        peer.record_tree_lp_checkpoint(slot, wu(64_000));
        ledger.merge_barrier_delta(&peer);
        assert_eq!(ledger.tree_lp_checkpoint(slot), wu(64_000));
    }

    #[test]
    fn tree_cooldown_backs_off_across_single_call_epoch_deltas() {
        let cfg = policy::LedgerPolicy::default();
        let slot = super::RuleFamily::Rounding.slot();
        let base = super::base_tree_cooldown_sub_ticks(slot, false);
        let max_shift = u32::from(cfg.miss_backoff_max_shift.get()).min(super::MAX_COOLDOWN_SHIFT);
        let mut ledger = heur::HeuristicLedger::new();
        // Each tree epoch contributes a fresh one-call delta; the merged run must keep growing.
        for misses in 1_u32..=max_shift.saturating_add(2) {
            let mut epoch = heur::HeuristicLedger::new();
            epoch.record(heur::LedgerDelta::new(
                slot,
                1_024,
                heur::SlotOutcome::NoSolution,
                0,
            ));
            ledger.merge_barrier_delta(&epoch);
            assert_eq!(ledger.slot(slot).consecutive_misses, misses);
            assert_eq!(
                ledger.tree_cooldown_sub_ticks(slot, false, &cfg),
                base << misses.min(max_shift)
            );
        }
        let mut hit = heur::HeuristicLedger::new();
        hit.record(heur::LedgerDelta::new(
            slot,
            1_024,
            heur::SlotOutcome::FoundSolution,
            1,
        ));
        ledger.merge_barrier_delta(&hit);
        assert_eq!(ledger.tree_cooldown_sub_ticks(slot, false, &cfg), base);
    }

    #[test]
    fn tree_lns_miss_records_honest_slot_and_paces_via_lp_checkpoint() {
        let mut ledger = heur::HeuristicLedger::new();
        let cfg = policy::LedgerPolicy::default();
        let rins_slot = super::RuleFamily::Rins.slot();
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;

        let base_cooldown = super::base_tree_cooldown_sub_ticks(rins_slot, true);
        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            wu(1),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(rins_slot, wu(10_000));
        assert_eq!(ledger.slot(rins_slot).calls, 1);
        let cooled_once = base_cooldown.saturating_mul(2);
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            cooled_once
        );
        assert!(!ledger.is_tree_slot_due(rins_slot, wu(10_000), true, &cfg));
        assert!(!ledger.is_tree_slot_due(
            rins_slot,
            wu(10_000).saturating_add(cooled_once).saturating_sub(1),
            true,
            &cfg
        ));
        assert!(ledger.is_tree_slot_due(
            rins_slot,
            wu(10_000).saturating_add(cooled_once),
            true,
            &cfg
        ));

        for _ in 0..4 {
            ledger.record(heur::LedgerDelta::new(
                rins_slot,
                wu(1),
                heur::SlotOutcome::NoSolution,
                0,
            ));
        }
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            base_cooldown.saturating_mul(8)
        );
    }

    #[test]
    fn tree_lns_allowance_decays_on_productive_misses_without_524k_floor() {
        let mut slots = [heur::SlotStats::default(); policy::HEURISTIC_SLOT_COUNT];
        let rins_slot = super::RuleFamily::Rins.slot();
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        if let Some(entry) = slots.get_mut(rins_slot.index()) {
            entry.calls = 4;
            entry.consecutive_misses = 4;
            entry.work_spent_sub_ticks = wu(131_072);
        }
        let heur_pol = policy::HeurPolicy::default();
        let allowance = super::compute_stage_allowance(
            &slots,
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: wu(400_000),
                cumulative_lp_work_sub_ticks: wu(200_000),
                tree_nodes_explored: 64,
                integer_density_per_mille: policy::PerMille::const_clamped(500),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: 0,
                tree_lp_axis_sub_ticks: 0,
            },
            &heur_pol.ledger,
            &heur_pol.submip,
        );
        assert!(
            allowance < wu(16_384),
            "4 consecutive real LNS misses must decay below 16k WU (got {allowance})"
        );
    }

    #[test]
    fn tree_lns_misses_scale_exponential_cooldown_smoothly_up_to_8x_across_sizes() {
        let mut ledger = heur::HeuristicLedger::new();
        let cfg = policy::LedgerPolicy::default();
        let submip = policy::SubMipPolicy::default();
        let rins_slot = super::RuleFamily::Rins.slot();
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        let base_cooldown = super::base_tree_cooldown_sub_ticks(rins_slot, true);

        let useful = wu(32_768);

        // Misses of all sizes (1_024, 8_192, 10_240 WU) back off smoothly up to 8x.
        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            wu(1_024),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            base_cooldown.saturating_mul(2)
        );

        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            wu(8_192),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            base_cooldown.saturating_mul(4)
        );

        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            wu(10_240),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            base_cooldown.saturating_mul(8)
        );

        let mut slots = [heur::SlotStats::default(); policy::HEURISTIC_SLOT_COUNT];
        if let Some(entry) = slots.get_mut(rins_slot.index()) {
            *entry = ledger.slot(rins_slot);
        }
        let shifted_allowance = super::compute_stage_allowance(
            &slots,
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: wu(400_000),
                cumulative_lp_work_sub_ticks: wu(200_000),
                tree_nodes_explored: 32,
                integer_density_per_mille: policy::PerMille::const_clamped(500),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: useful,
                tree_lp_axis_sub_ticks: 0,
            },
            &cfg,
            &submip,
        );
        assert!(shifted_allowance >= useful >> 3);

        // Reset misses to 0 to compare shifted vs unshifted allowance cleanly.
        if let Some(entry) = slots.get_mut(rins_slot.index()) {
            entry.consecutive_misses = 0;
        }
        let unshifted_allowance = super::compute_stage_allowance(
            &slots,
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Wide,
                total_node_work_sub_ticks: wu(400_000),
                cumulative_lp_work_sub_ticks: wu(200_000),
                tree_nodes_explored: 32,
                integer_density_per_mille: policy::PerMille::const_clamped(500),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: useful,
                tree_lp_axis_sub_ticks: 0,
            },
            &cfg,
            &submip,
        );
        assert_eq!(shifted_allowance, unshifted_allowance >> 3);

        // LNS backoff shift is capped at 3 so cooldown never explodes past 8x base.
        for _ in 0..4 {
            ledger.record(heur::LedgerDelta::new(
                rins_slot,
                wu(10_240),
                heur::SlotOutcome::NoSolution,
                0,
            ));
        }
        assert_eq!(
            ledger.tree_cooldown_sub_ticks(rins_slot, true, &cfg),
            base_cooldown.saturating_mul(8)
        );
    }

    #[test]
    fn tree_global_cap_excludes_root_work_and_preserves_lns_floor_after_clamp() {
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        let heur_pol = policy::HeurPolicy::default();
        let rins_slot = super::RuleFamily::Rins.slot();
        let mut ledger = heur::HeuristicLedger::new();

        // Heavy PreLp/Root work recorded only in GLOBAL (slot 0) must not starve Tree allowance.
        ledger.record(heur::LedgerDelta::new(
            super::RuleFamily::FeasibilityPump.slot(),
            wu(4_000_000),
            heur::SlotOutcome::NoSolution,
            0,
        ));
        let req_with_inc = heur::AllowanceRequest {
            slot: rins_slot,
            stage: heur::ExecutionStage::Tree,
            gap: heur::GapStatus::Wide,
            total_node_work_sub_ticks: wu(5_000_000),
            cumulative_lp_work_sub_ticks: wu(2_000_000),
            tree_nodes_explored: 20,
            integer_density_per_mille: policy::PerMille::const_clamped(500),
            dual_stagnated: heur::DualStagnationState::Nominal,
            lns_class: heur::LnsClass::Lns,
            lns_useful_sub_ticks: wu(131_072),
            tree_lp_axis_sub_ticks: 0,
        };
        let allowance_unstarved = ledger.stage_allowance(req_with_inc, &heur_pol);
        assert!(
            allowance_unstarved.sub_ticks() >= wu(262_144),
            "root work must not zero out Tree remaining_global (got {})",
            allowance_unstarved.sub_ticks()
        );

        // Once Tree-stage work itself exhausts global_cap, one useful call must still survive the
        // first_call_min_surplus clamp, with or without an incumbent.
        ledger.record_tree_work(wu(1_000_000));
        let allowance_at_tree_cap_inc = ledger.stage_allowance(req_with_inc, &heur_pol);
        assert!(
            allowance_at_tree_cap_inc.sub_ticks() >= wu(131_072),
            "with-incumbent useful call must survive remaining_global == 0 (got {})",
            allowance_at_tree_cap_inc.sub_ticks()
        );

        let req_no_inc = heur::AllowanceRequest {
            gap: heur::GapStatus::NoIncumbent,
            ..req_with_inc
        };
        let allowance_at_tree_cap_no_inc = ledger.stage_allowance(req_no_inc, &heur_pol);
        assert!(
            allowance_at_tree_cap_no_inc.sub_ticks() >= wu(131_072),
            "no-incumbent useful call must survive remaining_global == 0 (got {})",
            allowance_at_tree_cap_no_inc.sub_ticks()
        );
    }

    #[test]
    fn tree_lns_nominal_gap_after_first_miss_waits_for_lp_and_meets_min_budget() {
        let wu = milp_core::clock::DetClock::work_units_to_sub_ticks;
        let heur_pol = policy::HeurPolicy::default();
        let min_lns = wu(32_768);
        let mut ledger = heur::HeuristicLedger::new();
        let rins_slot = super::RuleFamily::Rins.slot();

        // First call at checkpoint 10,000 WU misses -> consecutive_misses = 1, cooldown = 65,536 WU.
        ledger.record(heur::LedgerDelta::new(
            rins_slot,
            min_lns,
            heur::SlotOutcome::NoSolution,
            0,
        ));
        ledger.record_tree_lp_checkpoint(rins_slot, wu(10_000));

        // Before lp_since_last reaches 65,536 WU, slot is not due (waits smoothly).
        assert!(!ledger.is_tree_slot_due(
            rins_slot,
            wu(10_000) + wu(65_536) - 1,
            true,
            &heur_pol.ledger,
        ));

        // Once lp_since_last accrues to 65,536 WU (total LP = 75,536 WU), slot becomes due AND
        // Nominal-gap allowance meets one useful call without lockout.
        let due_lp = wu(10_000) + wu(65_536);
        assert!(ledger.is_tree_slot_due(rins_slot, due_lp, true, &heur_pol.ledger));
        let allowance = ledger.stage_allowance(
            heur::AllowanceRequest {
                slot: rins_slot,
                stage: heur::ExecutionStage::Tree,
                gap: heur::GapStatus::Nominal,
                total_node_work_sub_ticks: wu(200_000),
                cumulative_lp_work_sub_ticks: due_lp,
                tree_nodes_explored: 24,
                integer_density_per_mille: policy::PerMille::const_clamped(500),
                dual_stagnated: heur::DualStagnationState::Nominal,
                lns_class: heur::LnsClass::Lns,
                lns_useful_sub_ticks: min_lns,
                tree_lp_axis_sub_ticks: due_lp,
            },
            &heur_pol,
        );
        assert!(
            allowance.sub_ticks() >= min_lns,
            "due Tree LNS under GapStatus::Nominal after 1st miss must meet one useful call ({min_lns}), got {}",
            allowance.sub_ticks()
        );
    }

    #[test]
    fn completion_account_grants_the_seed_until_a_settled_attempt_measures_more() {
        for seed in [1_u64, 1_000, 1_000_000] {
            let mut acct = super::CompletionAccount::default();
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed);
            // Expiries carry no measurement: the grant never grows without one.
            acct.record(0, seed, super::AttemptEnd::Expired);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed);
            // A settled completion that cost five seeds is the expected cost from then on.
            acct.record(seed, seed.saturating_mul(4), super::AttemptEnd::Settled);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed.saturating_mul(5));
            // A resumed skeleton is granted what remains of it, and at least its investment.
            assert_eq!(
                acct.grant_sub_ticks(seed, seed.saturating_mul(2)),
                seed.saturating_mul(3)
            );
            assert_eq!(
                acct.grant_sub_ticks(seed, seed.saturating_mul(9)),
                seed.saturating_mul(9)
            );
            // A cheaper settled attempt never lowers the measured cost.
            acct.record(0, seed / 2, super::AttemptEnd::Settled);
            assert_eq!(acct.grant_sub_ticks(seed, 0), seed.saturating_mul(5));
        }
    }

    #[test]
    fn completion_account_resumes_and_accumulates_investment() {
        // A completion of cost `total` seeded with `seed` finishes after at most
        // `2 + log2(total / seed)` resumed attempts and spends exactly `total` overall.
        for (total, seed) in [(10_u64, 3_u64), (9, 3), (1_000, 1), (7, 10)] {
            let mut acct = super::CompletionAccount::default();
            let mut invested = 0_u64;
            let mut attempts = 0_u64;
            loop {
                attempts = attempts.saturating_add(1);
                let grant = acct.grant_sub_ticks(seed, invested);
                let spent = grant.min(total.saturating_sub(invested));
                let end = if invested.saturating_add(spent) >= total {
                    super::AttemptEnd::Settled
                } else {
                    super::AttemptEnd::Expired
                };
                acct.record(invested, spent, end);
                invested = invested.saturating_add(spent);
                if end == super::AttemptEnd::Settled {
                    break;
                }
            }
            assert_eq!(invested, total);
            let doublings = u64::from(total.div_ceil(seed).next_power_of_two().trailing_zeros());
            assert!(
                attempts <= doublings.saturating_add(2),
                "{attempts} attempts"
            );
            assert_eq!(acct.grant_sub_ticks(seed, 0), total.max(seed));
        }
    }

    #[test]
    fn dive_bandit_honors_mode_window_exploration_wu_scaling_and_stage_isolation() {
        use milp_core::clock;

        let wu = clock::DetClock::work_units_to_sub_ticks;
        let all_arms = u8::MAX;

        // 1. RoundRobin always picks the least-called arm regardless of success rates.
        let mut rr_ledger = heur::HeuristicLedger::new();
        for _ in 0..3 {
            rr_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Fractional).slot(),
                outcome: heur::SlotOutcome::FoundSolution,
                work_spent_sub_ticks: wu(512),
                improvement_ppm: 500_000,
            });
        }
        let rr_cfg = policy::DiveAndPumpPolicy {
            bandit_mode: policy::DiveBanditMode::RoundRobin,
            ..policy::DiveAndPumpPolicy::default()
        };
        assert_eq!(
            super::DiveBandit::select_arm_from_ledger(&rr_ledger, false, &rr_cfg, all_arms),
            Some(super::DiveArm::Coefficient),
            "RoundRobin must select the first unpulled arm instead of exploiting hits"
        );

        // 2. Root-stage Dive(arm) calls must NEVER pollute DIVE_FAMILY_SLOT (slot 26).
        assert_eq!(
            rr_ledger.slot(super::DIVE_FAMILY_SLOT).calls,
            0,
            "Root/PreLp dive records must leave DIVE_FAMILY_SLOT untouched"
        );
        rr_ledger.record_tree_dive_family(heur::LedgerDelta {
            slot: super::RuleFamily::Dive(super::DiveArm::Fractional).slot(),
            outcome: heur::SlotOutcome::NoSolution,
            work_spent_sub_ticks: wu(256),
            improvement_ppm: 0,
        });
        assert_eq!(rr_ledger.slot(super::DIVE_FAMILY_SLOT).calls, 1);

        // 3. Sub-tick-to-WU log scaling: among two hit-only arms with equal reward,
        //    low WU spend (`512` WU) materially outscores huge WU spend (`1_000_000` WU).
        let mut stats = [heur::SlotStats::default(); 8];
        for s in &mut stats {
            s.calls = 4;
            s.successes = 4;
            s.best_improvement_ppm = 500_000;
            s.work_spent_sub_ticks = wu(1_000_000) * 4;
        }
        if let Some(cheap) = stats.get_mut(super::DiveArm::Linesearch.index()) {
            cheap.work_spent_sub_ticks = wu(512) * 4;
        }
        let exploit_cfg = policy::DiveAndPumpPolicy {
            bandit_mode: policy::DiveBanditMode::SlidingWindowUcb,
            bandit_window: policy::PositiveCount::const_new(8),
            bandit_exploration_per_mille: policy::ScalePerMille::const_clamped(100),
            ..policy::DiveAndPumpPolicy::default()
        };
        assert_eq!(
            super::DiveBandit::select_arm_from_slot_stats(&stats, &exploit_cfg, all_arms),
            Some(super::DiveArm::Linesearch)
        );

        // 4. Sliding window eviction: arm 0 suffers 6 old misses followed by 4 hits; arm 1
        //    has 4 misses and 4 lower-reward hits. With bandit_window = 4, arm 0's old misses
        //    are evicted and arm 0 wins cleanly.
        let mut win_ledger = heur::HeuristicLedger::new();
        let two_arms = (1_u8 << super::DiveArm::Fractional.index())
            | (1_u8 << super::DiveArm::Coefficient.index());
        for _ in 0..6 {
            win_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Fractional).slot(),
                outcome: heur::SlotOutcome::NoSolution,
                work_spent_sub_ticks: wu(256),
                improvement_ppm: 0,
            });
        }
        for _ in 0..4 {
            win_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Fractional).slot(),
                outcome: heur::SlotOutcome::FoundSolution,
                work_spent_sub_ticks: wu(256),
                improvement_ppm: 800_000,
            });
        }
        for _ in 0..4 {
            win_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Coefficient).slot(),
                outcome: heur::SlotOutcome::NoSolution,
                work_spent_sub_ticks: wu(256),
                improvement_ppm: 0,
            });
        }
        for _ in 0..4 {
            win_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Coefficient).slot(),
                outcome: heur::SlotOutcome::FoundSolution,
                work_spent_sub_ticks: wu(256),
                improvement_ppm: 100_000,
            });
        }
        let short_win = policy::DiveAndPumpPolicy {
            bandit_mode: policy::DiveBanditMode::SlidingWindowUcb,
            bandit_window: policy::PositiveCount::const_new(4),
            bandit_exploration_per_mille: policy::ScalePerMille::const_clamped(50),
            ..policy::DiveAndPumpPolicy::default()
        };
        assert_eq!(
            super::DiveBandit::select_arm_from_ledger(&win_ledger, false, &short_win, two_arms),
            Some(super::DiveArm::Fractional),
            "short window (4) must evict arm 0's 6 stale misses"
        );

        // 5. Exploration scaling: arm 1 pulled once with medium hit, arm 0 pulled 20 times with
        //    slightly higher mean reward -> high exploration promotes under-sampled arm 1.
        let mut exp_ledger = heur::HeuristicLedger::new();
        for _ in 0..20 {
            exp_ledger.record(heur::LedgerDelta {
                slot: super::RuleFamily::Dive(super::DiveArm::Fractional).slot(),
                outcome: heur::SlotOutcome::FoundSolution,
                work_spent_sub_ticks: wu(256),
                improvement_ppm: 200_000,
            });
        }
        exp_ledger.record(heur::LedgerDelta {
            slot: super::RuleFamily::Dive(super::DiveArm::Coefficient).slot(),
            outcome: heur::SlotOutcome::FoundSolution,
            work_spent_sub_ticks: wu(256),
            improvement_ppm: 100_000,
        });
        let low_explore = policy::DiveAndPumpPolicy {
            bandit_mode: policy::DiveBanditMode::SlidingWindowUcb,
            bandit_window: policy::PositiveCount::const_new(32),
            bandit_exploration_per_mille: policy::ScalePerMille::const_clamped(0),
            ..policy::DiveAndPumpPolicy::default()
        };
        let high_explore = policy::DiveAndPumpPolicy {
            bandit_exploration_per_mille: policy::ScalePerMille::const_clamped(3_000),
            ..low_explore
        };
        assert_eq!(
            super::DiveBandit::select_arm_from_ledger(&exp_ledger, false, &low_explore, two_arms),
            Some(super::DiveArm::Fractional)
        );
        assert_eq!(
            super::DiveBandit::select_arm_from_ledger(&exp_ledger, false, &high_explore, two_arms),
            Some(super::DiveArm::Coefficient)
        );
    }
}
