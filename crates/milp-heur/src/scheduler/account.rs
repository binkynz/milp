//! Accounting types, deterministic merge deltas, and cost-model priors
//! backing [`super::HeurScheduler`].
//!
//! Defines the lightweight per-rule and live-dive statistics accumulators,
//! sequential-equivalent worker deltas ([`SchedulerDelta`]), sub-MIP phase cost
//! priors ([`LnsCostPrior`]), and tree selection query contracts without
//! fixed-size slot tables or rolling sample buffers.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.
//! - Gregor Hendel (2022). Adaptive Large Neighborhood Search for Mixed
//!   Integer Programming. Mathematical Programming Computation 14:185-221.

mod delta;

use milp_core::clock;
use milp_exact::number;
use milp_model::kernel::{metrics, model, propagation, regime};
use milp_model::policy;

pub use self::delta::{RuleLane, RuleOutcomeEvent, SchedulerDelta, SubMipCostSample};
use crate as heur;

const DEFAULT_ROI_PRIOR: f64 = 0.20;

/// Whether a heuristic invocation discovered or improved a verified incumbent.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IncumbentOutcome {
    /// No verified improving solution was discovered.
    #[default]
    NoImprovement,
    /// At least one verified primal solution was discovered or improved.
    FoundIncumbent,
}

impl IncumbentOutcome {
    /// Converts an optional incumbent candidate into [`IncumbentOutcome`].
    #[must_use]
    pub const fn from_option<T>(candidate: Option<&T>) -> Self {
        if candidate.is_some() {
            Self::FoundIncumbent
        } else {
            Self::NoImprovement
        }
    }
}

/// Whether a fresh fractional tree-node snapshot has arrived since the previous check.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SnapshotFreshness {
    /// No new fractional tree snapshot is available.
    #[default]
    Stale,
    /// At least one fresh fractional snapshot is ready.
    Fresh,
}

/// Structural applicability class of a heuristic rule family.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuleEligibility {
    /// Lightweight constructive rule applicable with or without an incumbent.
    Constructive,
    /// Exploratory discovery rule boosted when [`regime::IncumbentState::Absent`].
    Discovery,
    /// Incumbent-improving rule requiring [`regime::IncumbentState::Present`].
    Improvement,
    /// Post-search polishing rule excluded from live tree scheduling.
    PostSearchOnly,
}

impl RuleEligibility {
    /// Classifies `rule` uniformly across all 25 rule families.
    #[must_use]
    pub const fn of(rule: heur::RuleFamily) -> Self {
        match rule {
            heur::RuleFamily::Rounding
            | heur::RuleFamily::LockFixing
            | heur::RuleFamily::Shift
            | heur::RuleFamily::DepGraph
            | heur::RuleFamily::RapidClique
            | heur::RuleFamily::IntervalSweep
            | heur::RuleFamily::SetCover => Self::Constructive,
            heur::RuleFamily::FeasibilityJump
            | heur::RuleFamily::FeasibilityPump
            | heur::RuleFamily::Dive(_)
            | heur::RuleFamily::Rens => Self::Discovery,
            heur::RuleFamily::CutoffJump
            | heur::RuleFamily::Rins
            | heur::RuleFamily::Dins
            | heur::RuleFamily::LocalBranching
            | heur::RuleFamily::Proximity
            | heur::RuleFamily::Crossover => Self::Improvement,
            heur::RuleFamily::Polish => Self::PostSearchOnly,
        }
    }

    /// Returns `true` when `rule` is structurally eligible under `incumbent`.
    #[must_use]
    pub const fn is_eligible(self, incumbent: regime::IncumbentState) -> bool {
        match self {
            Self::Constructive | Self::Discovery => true,
            Self::Improvement => incumbent.is_present(),
            Self::PostSearchOnly => false,
        }
    }
}

/// Live-node dive credit balance and committed node count tracked by [`super::HeurScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolCredits {
    pub(crate) live_dive_sub_ticks: u64,
    pub(crate) last_live_dive_lp_sub_ticks: u64,
    pub(crate) nodes_processed: u64,
}

/// Per-rule deterministic ROI, invocation history, tree history, and sub-MIP cost tracking.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleAccount {
    /// Exponential moving average of empirical gap/primal ROI per log-work unit.
    pub ema_roi: f64,
    /// Total invocations recorded across all stages.
    pub calls: u64,
    /// Total invocations producing a verified improving incumbent.
    pub successes: u64,
    /// Consecutive invocations without improvement (halved on dual improvements; used by non-tree
    /// stage backoff).
    pub consecutive_misses: u32,
    /// Cumulative `DetClock` sub-ticks spent by this rule across all stages.
    pub work_spent_sub_ticks: u64,
    /// Tree-stage invocations recorded on this rule.
    pub tree_calls: u64,
    /// Tree-stage invocations producing a verified improving incumbent.
    pub(crate) tree_successes: u64,
    /// Cumulative `DetClock` sub-ticks spent by this rule in tree epochs.
    pub tree_work_spent_sub_ticks: u64,
    /// LP work axis checkpoint at the most recent tree invocation.
    pub last_lp_axis_sub_ticks: u64,
    /// Sum of measured LNS entry costs (setup plus sub-root LP) in sub-ticks.
    pub(crate) entry_sum_sub_ticks: u64,
    /// Number of measured LNS entry cost samples.
    pub(crate) entry_samples: u64,
    /// Sum of measured LNS sub-tree dive costs to first leaf in sub-ticks.
    pub(crate) dive_sum_sub_ticks: u64,
    /// Number of measured LNS dive cost samples.
    pub(crate) dive_samples: u64,
}

impl Default for RuleAccount {
    fn default() -> Self {
        Self {
            ema_roi: DEFAULT_ROI_PRIOR,
            calls: 0,
            successes: 0,
            consecutive_misses: 0,
            work_spent_sub_ticks: 0,
            tree_calls: 0,
            tree_successes: 0,
            tree_work_spent_sub_ticks: 0,
            last_lp_axis_sub_ticks: 0,
            entry_sum_sub_ticks: 0,
            entry_samples: 0,
            dive_sum_sub_ticks: 0,
            dive_samples: 0,
        }
    }
}

/// Priced cost of a sub-MIP call whose rule has not measured one yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LnsCostPrior {
    /// Model-size setup (sub-model build, LP session, propagator and trail), priced as Scan work.
    pub setup_sub_ticks: u64,
    /// The cold sub-root LP: a restricted sub-LP needs at most about one root LP.
    pub lp_sub_ticks: u64,
    /// The dive from the sub-root LP to a first sub-incumbent.
    pub dive_sub_ticks: u64,
}

impl LnsCostPrior {
    /// Prices the setup of a sub-MIP over `km`; an upper bound since the sub-model is smaller.
    #[must_use]
    pub fn for_model(
        weights: &clock::FamilyWeights,
        km: &model::Model,
        root_lp_sub_ticks: u64,
    ) -> Self {
        let ops = heur::verify::completion_stage::setup::model_clone_ops(km)
            .saturating_add(propagation::Propagation::setup_ops_for(km))
            .saturating_add(heur::verify::trail_setup_ops(km, None));
        Self {
            setup_sub_ticks: weights.charge_for(clock::CounterFamily::Scan, ops),
            lp_sub_ticks: root_lp_sub_ticks,
            dive_sub_ticks: root_lp_sub_ticks,
        }
    }

    /// Tree prior: the sub-root LP costs at most one cold root solve (measured, scaled to `nnz`;
    /// else the root LP work) and the dive starts at one warm re-solve, the mean node LP. A call
    /// that misses the estimate doubles it.
    #[must_use]
    pub fn for_tree(setup_sub_ticks: u64, nnz: usize, search_metrics: &metrics::Metrics) -> Self {
        let lp_sub_ticks = search_metrics
            .lp_cost()
            .effective_resolve_sub_ticks(nnz)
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

/// One useful LNS call, `useful_sub_ticks`, within the per-call `submip_work_cap` (`0` when
/// `heur.submip` is disabled or has zero work cap).
#[must_use]
pub const fn capped_lns_useful(useful_sub_ticks: u64, submip: &policy::SubMipPolicy) -> u64 {
    if !submip.enabled.is_on() {
        return 0;
    }
    let cap = submip.submip_work_cap.sub_ticks();
    if cap == 0 || cap < useful_sub_ticks {
        cap
    } else {
        useful_sub_ticks
    }
}

/// LP-work axis (sub-ticks) used identically for tree rule readiness and checkpoints; LNS rules
/// also count half the root LP.
#[must_use]
pub const fn tree_lp_axis_sub_ticks(is_lns: bool, node_lp_sub: u64, root_lp_sub: u64) -> u64 {
    if is_lns {
        node_lp_sub.saturating_add(root_lp_sub / 2)
    } else {
        node_lp_sub
    }
}

/// Computes normalized gap closure `(frac, ppm)` for a verified improving primal candidate.
#[must_use]
pub fn compute_improvement_frac_and_ppm(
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

/// Computes integer improvement in parts-per-million (`1..=1_000_000`) for outcome tracking.
#[must_use]
pub fn compute_improvement_ppm(
    prev_obj: Option<&number::Rational>,
    new_obj: &number::Rational,
    dual_bound_f64: Option<f64>,
) -> u64 {
    compute_improvement_frac_and_ppm(prev_obj, new_obj, dual_bound_f64).1
}

/// Model-size and history cost query passed to [`super::HeurScheduler::select_best_tree_rule`].
pub trait TreeCostModel {
    /// Minimum useful deterministic budget floor for `rule` in sub-ticks.
    fn min_useful_sub_ticks(&self, rule: heur::RuleFamily) -> u64;

    /// Capped useful LNS sub-MIP work requirement for `rule` in sub-ticks.
    fn lns_need_sub_ticks(&self, rule: heur::RuleFamily) -> u64;
}

/// Snapshot passed to [`super::HeurScheduler::select_best_tree_rule`].
#[derive(Clone, Copy)]
pub struct TreeSelectionRequest<'a> {
    /// Optional class restriction (`Standard` vs `Lns`, or `None` for any).
    pub class_filter: Option<heur::LnsClass>,
    /// Cumulative `NodeLp` work processed so far in sub-ticks.
    pub node_lp_sub_ticks: u64,
    /// Cumulative `RootLp` work processed in sub-ticks.
    pub root_lp_sub_ticks: u64,
    /// Whether a fresh fractional LP relaxation snapshot arrived for tree RENS.
    pub frac_snapshot_freshness: SnapshotFreshness,
    /// Current coupled LP/MIP search regime.
    pub regime: &'a regime::SearchRegime,
    /// Validated primal heuristic policy.
    pub heur_policy: &'a policy::HeurPolicy,
    /// Deterministic tree cost model.
    pub cost_model: &'a dyn TreeCostModel,
    /// Current size of the verified incumbent solution pool.
    pub incumbent_pool_len: usize,
}

/// Selected periodic tree heuristic rule paired with its credit-bounded work cap.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedTreeRule {
    /// Winning rule family across all due candidates.
    pub rule: heur::RuleFamily,
    /// Credit-bounded execution work cap in sub-ticks.
    pub cap_sub_ticks: u64,
    /// Anti-fragmentation minimum useful cost (sub-ticks) used for headroom reservation.
    pub min_useful_sub_ticks: u64,
    /// Deterministic priority score used to select this rule.
    pub score: f64,
}

impl PlannedTreeRule {
    /// Whether this rule goes first: by score, then by canonical index.
    pub(super) fn outranks(&self, other: &Self) -> bool {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.rule.index().cmp(&self.rule.index()))
            .is_gt()
    }
}

/// Credit-funded live-node warm-basis diving grant emitted at an active B&B node.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveDiveGrant {
    /// Selected diving arm ranked by [`super::HeurScheduler::select_dive_arm`].
    pub arm: milp_model::kernel::dive::DiveArm,
    /// Work budget allocated for this live dive in sub-ticks.
    pub budget_sub_ticks: u64,
}

/// LP-axis and cost context passed to [`super::HeurScheduler::score_rule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuleScoreContext {
    /// Current LP-axis work in sub-ticks.
    pub lp_axis_sub_ticks: u64,
    /// Base cost-proportional cooldown interval in sub-ticks.
    pub cooldown_sub_ticks: u64,
    /// Expected rule call cost in sub-ticks used for `log2(cost)` normalization.
    pub expected_cost_sub_ticks: u64,
}

pub(crate) fn apply_event_to_account(
    acc: &mut RuleAccount,
    is_tree: bool,
    event: RuleOutcomeEvent,
    roi_ema_alpha: f64,
) {
    // 0-work no-ops must not inflate `calls` (`n`) or degrade ROI/cooldowns.
    if event.work_spent_sub_ticks == 0 && event.outcome == IncumbentOutcome::NoImprovement {
        return;
    }
    acc.calls = acc.calls.saturating_add(1);
    acc.work_spent_sub_ticks = acc
        .work_spent_sub_ticks
        .saturating_add(event.work_spent_sub_ticks);
    if is_tree {
        acc.tree_calls = acc.tree_calls.saturating_add(1);
        if event.outcome == IncumbentOutcome::FoundIncumbent {
            acc.tree_successes = acc.tree_successes.saturating_add(1);
        }
        acc.tree_work_spent_sub_ticks = acc
            .tree_work_spent_sub_ticks
            .saturating_add(event.work_spent_sub_ticks);
        acc.last_lp_axis_sub_ticks = acc.last_lp_axis_sub_ticks.max(event.lp_axis_sub_ticks);
    }

    let inst_roi = match event.outcome {
        IncumbentOutcome::FoundIncumbent => {
            acc.successes = acc.successes.saturating_add(1);
            acc.consecutive_misses = 0;
            let work_wu =
                clock::DetClock::sub_ticks_to_work_units(event.work_spent_sub_ticks).max(1) as f64;
            ((1.0 + 2.0 * event.gap_closed_frac.clamp(0.0, 1.0))
                / (1.0 + 0.15 * work_wu.log2().max(1.0)))
            .clamp(0.25, 4.0)
        }
        IncumbentOutcome::NoImprovement => {
            acc.consecutive_misses = acc.consecutive_misses.saturating_add(1);
            0.0
        }
    };
    let alpha = roi_ema_alpha.clamp(0.01, 1.0);
    acc.ema_roi = (1.0 - alpha) * acc.ema_roi + alpha * inst_roi;
}

pub(crate) const fn is_rule_policy_enabled(
    rule: heur::RuleFamily,
    heur_policy: &policy::HeurPolicy,
) -> bool {
    let sub = &heur_policy.submip;
    match rule {
        heur::RuleFamily::FeasibilityPump => {
            heur_policy.dive_and_pump.feasibility_pump_enabled.is_on()
        }
        heur::RuleFamily::Rens => sub.enabled.is_on() && sub.rens_enabled.is_on(),
        heur::RuleFamily::Rins => sub.enabled.is_on() && sub.rins_enabled.is_on(),
        heur::RuleFamily::Crossover => sub.enabled.is_on() && sub.crossover_enabled.is_on(),
        heur::RuleFamily::Dins => sub.enabled.is_on() && sub.dins_enabled.is_on(),
        heur::RuleFamily::LocalBranching | heur::RuleFamily::Proximity => {
            sub.enabled.is_on() && sub.local_branching_enabled.is_on()
        }
        heur::RuleFamily::Polish => false,
        _ => true,
    }
}

pub(crate) fn scale_sub_ticks(sub_ticks: u64, factor: f64) -> u64 {
    if sub_ticks == 0 || !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((sub_ticks as f64) * factor)
        .round()
        .clamp(0.0, u64::MAX as f64) as u64
}
