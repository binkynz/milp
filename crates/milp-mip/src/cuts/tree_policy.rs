//! Adaptive tree-node cutting-plane policy replacing fixed depth cutoffs with continuous
//! bound-distance priority, per-family failure backoff and efficacy EMA, LP-density headroom
//! guarding, and incumbent-aware work-share valuation.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, TU Berlin.
//! - Egon Balas, Sebastian Ceria, Gerard Cornuejols, Natraj R. Natraj (1996). Gomory cuts
//!   revisited. Operations Research Letters, 19(1), 1-9.

use milp_exact::number;

use crate::cuts::{cut, settings};
use crate::policy;

const MIN_HEADROOM_PPM: u64 = 250_000;
const PPM_SCALE: u64 = 1_000_000;
const REL_SCALE_EPS: f64 = 1e-12;

/// Relaxation solve classification consumed by [`evaluate_round_value`] without coupling to LP
/// bridge types.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundOutcomeKind {
    /// Post-cut relaxation settled to a finite optimum.
    Optimal,
    /// Post-cut relaxation proved dual infeasibility.
    Infeasible,
    /// Post-cut relaxation proved cutoff against an active incumbent bound.
    Cutoff,
    /// Post-cut relaxation halted early or remained unsettled.
    Unsolved,
}

/// Whether equality `node_lb == incumbent` is dominated at the active objective level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IncumbentDominationMode {
    /// Final objective level without ties: `node_lb >= incumbent` dominates.
    #[default]
    EqualPermitted,
    /// Earlier lexicographic level or non-empty ties: only strict `node_lb > incumbent` dominates.
    StrictOnly,
}

impl IncumbentDominationMode {
    fn dominates(self, bound: &number::Rational, incumbent: &number::Rational) -> bool {
        match self {
            Self::EqualPermitted => bound >= incumbent,
            Self::StrictOnly => bound > incumbent,
        }
    }
}

/// Productivity classification of a completed tree-node cut round.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundProductivity {
    /// Round achieved meaningful dual movement or exact closure.
    Productive,
    /// Round achieved negligible dual movement and did not close the node.
    Stagnant,
}

/// Closure classification of a completed tree-node cut round.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoundClosure {
    /// Post-cut relaxation proved exact infeasibility or incumbent domination.
    Pruned,
    /// Node remains open after the cut round.
    Open,
}

/// Incumbent-aware valuation of one completed tree-node cut round.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundValue {
    /// Whether the round produced meaningful bound progress or exact closure.
    pub productivity: RoundProductivity,
    /// Whether the node was closed by exact infeasibility or verified domination.
    pub closure: RoundClosure,
    /// Work/scale-normalized relative dual gain in `[0.0, 1.0+]`.
    pub rel_gain: f64,
}

impl RoundValue {
    const ZERO: Self = Self {
        productivity: RoundProductivity::Stagnant,
        closure: RoundClosure::Open,
        rel_gain: 0.0,
    };

    const fn new(productivity: RoundProductivity, closure: RoundClosure, rel_gain: f64) -> Self {
        Self {
            productivity,
            closure,
            rel_gain,
        }
    }

    /// Returns `true` when the round achieved meaningful dual movement or node closure.
    #[must_use]
    pub const fn is_productive(self) -> bool {
        matches!(self.productivity, RoundProductivity::Productive)
    }

    /// Returns `true` when the post-cut LP closed the node.
    #[must_use]
    pub const fn is_pruned(self) -> bool {
        matches!(self.closure, RoundClosure::Pruned)
    }
}

fn relative_gap_ratio(
    prev: &number::Rational,
    curr: &number::Rational,
    inc: &number::Rational,
    prev_scale: f64,
) -> Option<f64> {
    if inc <= prev {
        return None;
    }
    let (prev_f, curr_f, inc_f) = (prev.to_f64_lossy(), curr.to_f64_lossy(), inc.to_f64_lossy());
    let (gap_f, gain_f) = (inc_f - prev_f, curr_f - prev_f);
    if inc_f.is_finite()
        && prev_f.is_finite()
        && curr_f.is_finite()
        && gap_f > REL_SCALE_EPS * prev_scale
        && gain_f >= 0.0
    {
        return Some((gain_f / gap_f).max(0.0));
    }
    let ratio = (curr.clone() - prev)
        .checked_div(&(inc.clone() - prev))?
        .to_f64_lossy();
    (ratio.is_finite() && ratio >= 0.0).then_some(ratio)
}

/// Evaluates whether a tree-node cutting-plane round produced meaningful dual progress.
///
/// Before an incumbent exists (`incumbent_bound == None`), dual movement `(post - prev) / max(|prev|, 1)`
/// is valued directly without awarding illusory pruning credits from missing cutoffs.
#[must_use]
pub fn evaluate_round_value(
    init_lb: Option<&number::Rational>,
    post_lb: Option<&number::Rational>,
    outcome: RoundOutcomeKind,
    incumbent_bound: Option<&number::Rational>,
    domination_mode: IncumbentDominationMode,
    tail_off_rel_ppm: u32,
) -> RoundValue {
    match outcome {
        RoundOutcomeKind::Infeasible => {
            RoundValue::new(RoundProductivity::Productive, RoundClosure::Pruned, 1.0)
        }
        RoundOutcomeKind::Cutoff if incumbent_bound.is_some() => {
            RoundValue::new(RoundProductivity::Productive, RoundClosure::Pruned, 1.0)
        }
        RoundOutcomeKind::Cutoff | RoundOutcomeKind::Unsolved => RoundValue::ZERO,
        RoundOutcomeKind::Optimal => {
            let effective_post = match (init_lb, post_lb) {
                (Some(prev), Some(curr)) if curr >= prev => Some(curr),
                (Some(prev), _) => Some(prev),
                (None, Some(curr)) => Some(curr),
                (None, None) => None,
            };
            match (init_lb, effective_post) {
                (None, Some(_)) => {
                    RoundValue::new(RoundProductivity::Productive, RoundClosure::Open, 1.0)
                }
                (Some(prev), Some(curr)) if curr > prev => {
                    let prev_f = prev.to_f64_lossy();
                    let gain = curr.to_f64_lossy() - prev_f;
                    let prev_scale = prev_f.abs().max(1.0);
                    let base_rel = if gain.is_finite() && gain > 0.0 {
                        gain / prev_scale
                    } else {
                        ((curr.clone() - prev).to_f64_lossy() / prev_scale).max(0.0)
                    };
                    let closed =
                        incumbent_bound.is_some_and(|inc| domination_mode.dominates(curr, inc));
                    let rel_gain = match incumbent_bound {
                        Some(_) if closed => base_rel.max(1.0),
                        Some(inc) => relative_gap_ratio(prev, curr, inc, prev_scale)
                            .map_or(base_rel, |r| base_rel.max(r)),
                        None => base_rel,
                    };
                    let threshold = f64::from(tail_off_rel_ppm) * 1e-6 * 0.5;
                    RoundValue::new(
                        if closed || rel_gain >= threshold {
                            RoundProductivity::Productive
                        } else {
                            RoundProductivity::Stagnant
                        },
                        if closed {
                            RoundClosure::Pruned
                        } else {
                            RoundClosure::Open
                        },
                        rel_gain,
                    )
                }
                _ => RoundValue::ZERO,
            }
        }
    }
}

/// Root-baseline and active LP size snapshot used to compute dynamic row/nonzero headroom.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LpSizeSnapshot {
    /// Initial linear row count at root relaxation start (`>= 1`).
    pub initial_rows: usize,
    /// Initial matrix nonzero count at root relaxation start (`>= 1`).
    pub initial_nnz: usize,
    /// Current active LP row count (base rows plus active appended cuts).
    pub current_rows: usize,
    /// Current active LP nonzero count (base nonzeros plus active appended cut nonzeros).
    pub current_nnz: usize,
}

impl LpSizeSnapshot {
    /// Constructs a validated [`LpSizeSnapshot`] clamping baseline counts to at least `1`.
    #[must_use]
    pub fn new(
        initial_rows: usize,
        initial_nnz: usize,
        current_rows: usize,
        current_nnz: usize,
    ) -> Self {
        Self {
            initial_rows: initial_rows.max(1),
            initial_nnz: initial_nnz.max(1),
            current_rows: current_rows.max(1),
            current_nnz: current_nnz.max(1),
        }
    }
}

/// Dynamic LP-density headroom derived from row/nonzero bloat relative to root LP size and
/// average row density.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensityHeadroom {
    pressure_milli: u64,
    headroom_ppm: u64,
}

impl Default for DensityHeadroom {
    fn default() -> Self {
        Self {
            pressure_milli: 0,
            headroom_ppm: PPM_SCALE,
        }
    }
}

impl DensityHeadroom {
    /// Computes continuous density headroom for `snapshot` under `policy`.
    #[must_use]
    pub fn compute(snapshot: LpSizeSnapshot, policy: &TreeCutPolicy) -> Self {
        let (init_r, init_n) = (snapshot.initial_rows.max(1), snapshot.initial_nnz.max(1));
        let (cur_r, cur_n) = (
            snapshot.current_rows.max(init_r),
            snapshot.current_nnz.max(init_n),
        );
        let row_r = (cur_r as f64) / (init_r as f64);
        let nnz_r = (cur_n as f64) / (init_n as f64);
        let row_span = (policy.max_row_growth - 1.0).max(0.1);
        let nnz_span = (policy.max_nnz_growth - 1.0).max(0.1);
        let r_p = ((row_r - 1.0) / row_span).clamp(0.0, 1.0);
        let bloat = r_p.max(((nnz_r - 1.0) / nnz_span).clamp(0.0, 1.0));
        let avg_row_nnz = (snapshot.current_nnz as f64) / (snapshot.current_rows.max(1) as f64);
        let pivot = policy.dense_row_nnz_pivot.max(4.0);
        let excess = (avg_row_nnz - pivot * 0.25).max(0.0);
        let intrinsic = (excess / (excess + pivot)).clamp(0.0, 1.0);
        let pressure = (1.0 - (1.0 - bloat) * (1.0 - intrinsic)).clamp(0.0, 1.0);
        let scaled = (pressure * 1_000.0).round().clamp(0.0, 1_000.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled clamped to [0, 1000]"
        )]
        let pressure_milli = scaled as u64;
        let headroom_ppm = PPM_SCALE
            .saturating_sub(pressure_milli * 750)
            .clamp(MIN_HEADROOM_PPM, PPM_SCALE);
        Self {
            pressure_milli,
            headroom_ppm,
        }
    }

    /// Normalized LP density pressure in `[0 ..= 1_000]` per-mille.
    #[must_use]
    pub const fn pressure_milli(self) -> u64 {
        self.pressure_milli
    }

    /// Smooth remaining headroom in `[250_000 ..= 1_000_000]` parts-per-million.
    #[must_use]
    pub const fn headroom_ppm(self) -> u64 {
        self.headroom_ppm
    }

    /// Smooth remaining headroom factor in `[0.25, 1.0]`.
    #[must_use]
    pub fn headroom_factor(self) -> f64 {
        let ppm_u32 = u32::try_from(self.headroom_ppm).unwrap_or(1_000_000);
        f64::from(ppm_u32) / 1_000_000.0
    }

    /// Smoothly tightens minimum required cut efficacy as LP density pressure rises (`[1x, 4x]`).
    #[must_use]
    pub fn tighten_min_efficacy(self, base_efficacy: f64) -> f64 {
        let p_u32 = u32::try_from(self.pressure_milli.min(1_000)).unwrap_or(1_000);
        base_efficacy * (1.0 + 3.0 * (f64::from(p_u32) / 1_000.0))
    }

    /// Smoothly increases minimum required orthogonality in per-mille (`1_000 - max_cos_sim`) as
    /// LP density pressure rises.
    #[must_use]
    pub fn tighten_min_ortho_per_mille(self, base_ortho_pm: u32) -> u32 {
        let clamped_ortho = base_ortho_pm.min(1_000);
        let base_sim = 1_000_u32.saturating_sub(clamped_ortho);
        let p_u32 = u32::try_from(self.pressure_milli.min(1_000)).unwrap_or(1_000);
        let sim_scale_milli = 1_000_u32.saturating_sub((p_u32.saturating_mul(250)) / 1_000);
        let scaled_sim = (u64::from(base_sim).saturating_mul(u64::from(sim_scale_milli))) / 1_000;
        let sim_u32 = u32::try_from(scaled_sim).unwrap_or(base_sim);

        1_000_u32
            .saturating_sub(sim_u32)
            .clamp(clamped_ortho, 1_000)
    }

    /// Returns a budget scaling factor in `[250 ..= 1_000]` per-mille.
    #[must_use]
    pub const fn scale_budget_milli(self) -> u64 {
        self.headroom_ppm / 1_000
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FamilySlotState {
    fail_streak: u32,
    structural_skip_streak: u32,
    efficacy_ema: f64,
    samples: u32,
}

impl FamilySlotState {
    const ZERO: Self = Self {
        fail_streak: 0,
        structural_skip_streak: 0,
        efficacy_ema: 0.0,
        samples: 0,
    };
}

/// Per-family failure backoff and smoothed efficacy EMA state across tree nodes.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeFamilyTracker {
    slots: [FamilySlotState; cut::SeparatorSlot::ALL.len()],
}

impl TreeFamilyTracker {
    /// Creates a fresh [`TreeFamilyTracker`] with zeroed failure streaks and efficacy EMAs.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [FamilySlotState::ZERO; cut::SeparatorSlot::ALL.len()],
        }
    }

    fn slot_state(&self, slot: cut::SeparatorSlot) -> FamilySlotState {
        self.slots
            .get(slot.bit() as usize)
            .copied()
            .unwrap_or(FamilySlotState::ZERO)
    }

    /// Returns the consecutive zero-cut failure streak for `slot`.
    #[must_use]
    pub fn fail_streak(&self, slot: cut::SeparatorSlot) -> u32 {
        self.slot_state(slot).fail_streak
    }

    /// Returns the smoothed efficacy EMA for `slot`.
    #[must_use]
    pub fn efficacy_ema(&self, slot: cut::SeparatorSlot) -> f64 {
        self.slot_state(slot).efficacy_ema
    }

    /// Returns `true` when `slot` is due for separation at `node_index` under backoff stride
    /// `n % (fail_streak / scale + 1) == 0`.
    #[must_use]
    pub fn is_family_due(
        &self,
        slot: cut::SeparatorSlot,
        node_index: u64,
        policy: &TreeCutPolicy,
    ) -> bool {
        let st = self.slot_state(slot);
        let eff_streak = st.fail_streak.max(st.structural_skip_streak);
        if eff_streak == 0 {
            return true;
        }
        let mut stride = (eff_streak / policy.backoff_scale.max(1)).saturating_add(1);
        if st.fail_streak > 0
            && st.samples > 0
            && (!st.efficacy_ema.is_finite() || st.efficacy_ema < policy.min_ema_efficacy)
        {
            stride = stride.saturating_mul(2);
        }
        node_index.is_multiple_of(u64::from(stride.min(policy.max_backoff_stride.max(1))))
    }

    /// Filters `configured_bits` to families due at `node_index`.
    #[must_use]
    pub fn active_family_mask(
        &self,
        configured_bits: u32,
        node_index: u64,
        policy: &TreeCutPolicy,
    ) -> u32 {
        cut::SeparatorSlot::ALL
            .into_iter()
            .fold(0_u32, |mask, slot| {
                let bit = 1_u32 << slot.bit();
                if (configured_bits & bit) != 0 && self.is_family_due(slot, node_index, policy) {
                    mask | bit
                } else {
                    mask
                }
            })
    }

    /// Orders active families deterministically by descending `efficacy_ema`, ascending
    /// `fail_streak`, and canonical `SeparatorSlot::bit()`.
    #[must_use]
    pub fn ranked_families(&self, active_bits: u32) -> Vec<cut::SeparatorSlot> {
        let mut slots: Vec<cut::SeparatorSlot> = cut::SeparatorSlot::ALL
            .into_iter()
            .filter(|slot| (active_bits & (1_u32 << slot.bit())) != 0)
            .collect();
        slots.sort_by(|left, right| {
            let (ls, rs) = (self.slot_state(*left), self.slot_state(*right));
            let l_ema = if ls.efficacy_ema.is_finite() {
                ls.efficacy_ema
            } else {
                0.0
            };
            let r_ema = if rs.efficacy_ema.is_finite() {
                rs.efficacy_ema
            } else {
                0.0
            };
            r_ema
                .total_cmp(&l_ema)
                .then_with(|| ls.fail_streak.cmp(&rs.fail_streak))
                .then_with(|| left.bit().cmp(&right.bit()))
        });
        slots
    }

    /// Resets structural-inapplicability backoff streaks (e.g. after cuts tighten or dual progress).
    pub fn reset_structural_skips(&mut self) {
        for st in &mut self.slots {
            st.structural_skip_streak = 0;
        }
    }

    /// Updates per-family failure streaks and efficacy EMAs from one completed node round.
    ///
    /// Families in `ran_mask` that applied cuts reset `fail_streak` immediately to `0`; families in
    /// `ran_mask` with zero applied cuts increment `fail_streak` and decay `efficacy_ema`. Families
    /// skipped due to structural inapplicability (`structural_skipped_mask`) update only
    /// `structural_skip_streak`, while budget-starved trailing families incur zero penalty.
    pub fn observe_round(
        &mut self,
        ran_mask: u32,
        structural_skipped_mask: u32,
        applied_by_slot: &[u64; cut::SeparatorSlot::ALL.len()],
        round_efficacy_by_slot: &[f64; cut::SeparatorSlot::ALL.len()],
        policy: &TreeCutPolicy,
    ) {
        let alpha = policy.ema_alpha.clamp(1e-3, 1.0);
        for slot in cut::SeparatorSlot::ALL {
            let idx = slot.bit() as usize;
            let bit = 1_u32 << slot.bit();
            let applied = applied_by_slot.get(idx).copied().unwrap_or(0);
            let Some(st) = self.slots.get_mut(idx) else {
                continue;
            };
            if applied > 0 {
                let raw = round_efficacy_by_slot.get(idx).copied().unwrap_or(0.0);
                let safe = if raw.is_finite() && raw >= 0.0 {
                    raw
                } else {
                    0.0
                };
                st.efficacy_ema = if st.samples == 0 {
                    safe
                } else {
                    (1.0 - alpha) * st.efficacy_ema + alpha * safe
                };
                st.fail_streak = 0;
                st.structural_skip_streak = 0;
                st.samples = st.samples.saturating_add(1);
            } else if (ran_mask & bit) != 0 {
                if st.samples > 0 {
                    st.efficacy_ema *= 1.0 - alpha;
                }
                st.fail_streak = st.fail_streak.saturating_add(1);
                st.structural_skip_streak = 0;
                st.samples = st.samples.saturating_add(1);
            } else if (structural_skipped_mask & bit) != 0 {
                st.structural_skip_streak = st.structural_skip_streak.saturating_add(1);
            }
        }
    }
}

/// Classification explaining why a search node is eligible or skipped for tree separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeCutEligibility {
    /// Node passed bound-distance, work-share, and family-backoff checks.
    Eligible,
    /// Master cuts switch is off or `node_rounds == 0`.
    PolicyDisabled,
    /// Node lower bound sits too far above the global dual bound (`bound_weight < min_activation_weight`).
    FarFromGlobalBound,
    /// Cumulative tree-cut work exhausted its continuous share of cumulative `NodeLp` work.
    WorkShareExhausted,
    /// Every configured family is temporarily backed off for this node index.
    FamiliesBackedOff,
}

/// Continuous decision returned by [`TreeCutPolicy::evaluate`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeCutDecision {
    /// Eligibility status for tree-node cut separation.
    pub eligibility: NodeCutEligibility,
    /// Continuous bound-proximity priority weight in `[0.0, 1.0]`.
    pub bound_weight: f64,
    /// Dynamic LP-density headroom derived from root baseline and active LP size.
    pub density_headroom: DensityHeadroom,
    /// Combined continuous budget scaling factor in `[0.0, 1.0]`.
    pub budget_scale: f64,
    /// Remaining tree-cut work allowance (sub-ticks) under the `NodeLp` work share.
    pub work_allowance_sub_ticks: u64,
    /// Bitmask of due separator families after per-family failure backoff.
    pub active_family_bits: u32,
}

impl NodeCutDecision {
    /// Returns `true` when tree-node separation should execute on this node.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self.eligibility, NodeCutEligibility::Eligible)
    }
}

/// Inputs governing adaptive tree-node separation at one search node.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct TreeCutEligibilityInput<'a> {
    /// Active cuts policy.
    pub policy: policy::CutsPolicy,
    /// Zero-based search-tree depth (informational; never a hard eligibility wall).
    pub depth: u32,
    /// Deterministic node probe count `n` governing `n % (fail_streak / scale + 1) == 0`.
    pub node_index: u64,
    /// Current node dual lower bound (from relaxation or inherited from parent).
    pub node_lb: Option<&'a number::Rational>,
    /// Global best dual lower bound across the active search tree.
    pub global_dual_bound: Option<&'a number::Rational>,
    /// Verified incumbent objective bound when available.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Whether `node_lb == incumbent` is dominated at this objective level.
    pub domination_mode: IncumbentDominationMode,
    /// Optional root-vs-active LP size snapshot for density headroom guarding.
    pub lp_size: Option<LpSizeSnapshot>,
    /// Cumulative `NodeLp` work spent in sub-ticks.
    pub cum_node_lp_sub: u64,
    /// Cumulative `TreeCuts` work spent in sub-ticks.
    pub cum_tree_cuts_sub: u64,
}

impl<'a> TreeCutEligibilityInput<'a> {
    /// Constructs a [`TreeCutEligibilityInput`] for `policy` at `(depth, node_index)`.
    #[must_use]
    pub const fn new(policy: policy::CutsPolicy, depth: u32, node_index: u64) -> Self {
        Self {
            policy,
            depth,
            node_index,
            node_lb: None,
            global_dual_bound: None,
            incumbent_bound: None,
            domination_mode: IncumbentDominationMode::EqualPermitted,
            lp_size: None,
            cum_node_lp_sub: 0,
            cum_tree_cuts_sub: 0,
        }
    }

    /// Attaches `(node_lb, global_dual_bound, incumbent_bound)` for bound-distance gating.
    #[must_use]
    pub const fn with_bounds(
        mut self,
        node_lb: Option<&'a number::Rational>,
        global_dual_bound: Option<&'a number::Rational>,
        incumbent_bound: Option<&'a number::Rational>,
    ) -> Self {
        (self.node_lb, self.global_dual_bound, self.incumbent_bound) =
            (node_lb, global_dual_bound, incumbent_bound);
        self
    }

    /// Sets whether equality `node_lb == incumbent` is considered dominated.
    #[must_use]
    pub const fn with_domination_mode(mut self, mode: IncumbentDominationMode) -> Self {
        self.domination_mode = mode;
        self
    }

    /// Attaches root and active LP size metrics for density headroom guarding.
    #[must_use]
    pub const fn with_lp_size(mut self, lp_size: Option<LpSizeSnapshot>) -> Self {
        self.lp_size = lp_size;
        self
    }

    /// Attaches cumulative `NodeLp` and `TreeCuts` work counters in sub-ticks.
    #[must_use]
    pub const fn with_work(mut self, cum_node_lp_sub: u64, cum_tree_cuts_sub: u64) -> Self {
        (self.cum_node_lp_sub, self.cum_tree_cuts_sub) = (cum_node_lp_sub, cum_tree_cuts_sub);
        self
    }
}

/// Principled continuous adaptive policy governing tree-node cutting-plane separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeCutPolicy {
    /// Maximum normalized bound distance `(node_lb - best_bound) / norm` where separation shuts off.
    pub bound_distance_horizon: f64,
    /// Minimum continuous bound-proximity weight in `[0.0, 1.0]` required for separation.
    pub min_activation_weight: f64,
    /// Divisor controlling failure-streak backoff stride `fail_streak / backoff_scale + 1`.
    pub backoff_scale: u32,
    /// Maximum stride cap under per-family failure backoff.
    pub max_backoff_stride: u32,
    /// Exponential moving average smoothing factor `alpha` in `(0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Efficacy EMA floor below which low-yield families receive mild extra backoff.
    pub min_ema_efficacy: f64,
    /// Cumulative `NodeLp` work share allotted to tree cuts in parts-per-million.
    pub work_share_ppm: u64,
    /// Baseline sub-tick work allowance floor before substantial `NodeLp` work accumulates.
    pub work_share_floor_sub_ticks: u64,
    /// Row growth ratio relative to root LP saturating row-bloat pressure.
    pub max_row_growth: f64,
    /// Nonzero growth ratio relative to root LP saturating nonzero-bloat pressure.
    pub max_nnz_growth: f64,
    /// Average row nonzero pivot governing intrinsic matrix density throttling.
    pub dense_row_nnz_pivot: f64,
}

impl Default for TreeCutPolicy {
    fn default() -> Self {
        Self::from_settings(&settings::TreeCutSettings::default())
    }
}

impl TreeCutPolicy {
    /// Converts validated [`settings::TreeCutSettings`] into a continuous [`TreeCutPolicy`].
    #[must_use]
    pub fn from_settings(cfg: &settings::TreeCutSettings) -> Self {
        Self {
            bound_distance_horizon: (f64::from(cfg.bound_distance_horizon_ppm) * 1e-6).max(1e-3),
            min_activation_weight: (f64::from(cfg.min_activation_weight_ppm) * 1e-6)
                .clamp(0.0, 1.0),
            backoff_scale: cfg.backoff_scale.get(),
            max_backoff_stride: cfg.max_backoff_stride.get(),
            ema_alpha: (f64::from(cfg.ema_alpha_ppm) * 1e-6).clamp(1e-3, 1.0),
            min_ema_efficacy: f64::from(cfg.min_ema_efficacy_ppm) * 1e-6,
            work_share_ppm: u64::from(cfg.work_share_ppm),
            work_share_floor_sub_ticks: cfg.work_share_floor_sub_ticks,
            max_row_growth: (f64::from(cfg.max_row_growth_milli.get()) / 1_000.0).max(1.1),
            max_nnz_growth: (f64::from(cfg.max_nnz_growth_milli.get()) / 1_000.0).max(1.1),
            dense_row_nnz_pivot: f64::from(cfg.dense_row_nnz_pivot.get()).max(4.0),
        }
    }

    /// Derives a [`TreeCutPolicy`] directly from [`policy::CutsPolicy`].
    #[must_use]
    pub fn from_policy(cuts_policy: policy::CutsPolicy) -> Self {
        Self::from_settings(&settings::CutSettings::from_policy(cuts_policy).tree)
    }

    /// Computes continuous bound-distance proximity weight in `[0.0, 1.0]`.
    ///
    /// Nodes defining or sitting at `global_dual_bound` receive `1.0` at **any** depth. Nodes
    /// further from `global_dual_bound` decay smoothly via a cubic Hermite taper over
    /// `bound_distance_horizon` normalized by `incumbent - best_bound` (when an incumbent exists)
    /// or `max(|best_bound|, 1.0)` (before an incumbent exists).
    #[must_use]
    pub fn bound_proximity_weight(
        &self,
        node_lb: Option<&number::Rational>,
        global_dual_bound: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        domination_mode: IncumbentDominationMode,
    ) -> f64 {
        let (Some(nlb), Some(best)) = (node_lb, global_dual_bound) else {
            return 1.0;
        };
        if nlb <= best {
            return 1.0;
        }
        let rel_dist = match incumbent_bound {
            Some(inc) if domination_mode.dominates(nlb, inc) => return 0.0,
            Some(inc) => {
                let best_scale = best.to_f64_lossy().abs().max(1.0);
                let Some(ratio) = relative_gap_ratio(best, nlb, inc, best_scale) else {
                    return 0.0;
                };
                ratio
            }
            None => {
                let (node_f, best_f) = (nlb.to_f64_lossy(), best.to_f64_lossy());
                if !node_f.is_finite() || !best_f.is_finite() {
                    return 1.0;
                }
                ((node_f - best_f).max(0.0) / best_f.abs().max(1.0)).max(0.0)
            }
        };
        let horizon = self.bound_distance_horizon.max(1e-6);
        if rel_dist >= horizon {
            return 0.0;
        }
        let u = (rel_dist / horizon).clamp(0.0, 1.0);
        (1.0 - u * u * (3.0 - 2.0 * u)).clamp(0.0, 1.0)
    }

    /// Computes total tree-cut allowance as a continuous share of cumulative `NodeLp` work plus
    /// baseline floor.
    #[must_use]
    pub fn total_work_allowance_sub_ticks(&self, cum_node_lp_sub: u64) -> u64 {
        let lp_share = u128::from(cum_node_lp_sub).saturating_mul(u128::from(self.work_share_ppm))
            / u128::from(PPM_SCALE);
        u64::try_from(lp_share)
            .unwrap_or(u64::MAX)
            .saturating_add(self.work_share_floor_sub_ticks)
    }

    /// Evaluates full adaptive tree-node cut eligibility without any depth cliff.
    #[must_use]
    pub fn evaluate(
        &self,
        input: &TreeCutEligibilityInput<'_>,
        tracker: &TreeFamilyTracker,
    ) -> NodeCutDecision {
        let _ = input.depth;
        let density_headroom = input.lp_size.map_or_else(DensityHeadroom::default, |snap| {
            DensityHeadroom::compute(snap, self)
        });
        let bound_weight = self.bound_proximity_weight(
            input.node_lb,
            input.global_dual_bound,
            input.incumbent_bound,
            input.domination_mode,
        );
        let total_allowance = self.total_work_allowance_sub_ticks(input.cum_node_lp_sub);
        let remaining_allowance = total_allowance.saturating_sub(input.cum_tree_cuts_sub);
        let skipped = |eligibility, allowance| NodeCutDecision {
            eligibility,
            bound_weight,
            density_headroom,
            budget_scale: 0.0,
            work_allowance_sub_ticks: allowance,
            active_family_bits: 0,
        };

        if !input.policy.enabled.is_on()
            || input.policy.node_rounds.get() == 0
            || input.policy.family_bits == 0
        {
            return skipped(NodeCutEligibility::PolicyDisabled, 0);
        }
        if input.cum_tree_cuts_sub >= total_allowance || remaining_allowance == 0 {
            return skipped(NodeCutEligibility::WorkShareExhausted, 0);
        }
        if bound_weight < self.min_activation_weight {
            return skipped(NodeCutEligibility::FarFromGlobalBound, remaining_allowance);
        }
        let active_family_bits =
            tracker.active_family_mask(input.policy.family_bits, input.node_index, self);
        if active_family_bits == 0 {
            return skipped(NodeCutEligibility::FamiliesBackedOff, remaining_allowance);
        }

        let budget_scale = (bound_weight * density_headroom.headroom_factor()).clamp(0.0, 1.0);
        NodeCutDecision {
            eligibility: NodeCutEligibility::Eligible,
            bound_weight,
            density_headroom,
            budget_scale,
            work_allowance_sub_ticks: remaining_allowance,
            active_family_bits,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;

    use crate::cuts::{cut, tree_policy};
    use crate::policy;

    type Slot = cut::SeparatorSlot;
    type TP = tree_policy::TreeCutPolicy;
    type Elig = tree_policy::NodeCutEligibility;
    type Mode = tree_policy::IncumbentDominationMode;
    type Kind = tree_policy::RoundOutcomeKind;

    fn rat(n: i64) -> number::Rational {
        number::Rational::from(n)
    }
    fn set_s<T: Copy + Default>(slot: Slot, v: T) -> [T; Slot::ALL.len()] {
        let mut a = [T::default(); Slot::ALL.len()];
        if let Some(c) = a.get_mut(slot.bit() as usize) {
            *c = v;
        }
        a
    }

    #[test]
    fn deep_node_near_global_bound_is_eligible_while_shallow_distant_node_throttles() {
        let (cp, tr) = (
            policy::CutsPolicy::default(),
            tree_policy::TreeFamilyTracker::new(),
        );
        let tp = TP::from_policy(cp);
        let (b, i, f) = (rat(100), rat(120), rat(115));
        let eval_b = |d, n, g, inc| {
            let inp = tree_policy::TreeCutEligibilityInput::new(cp, d, 1).with_bounds(n, g, inc);
            tp.evaluate(&inp, &tr)
        };
        let (deep, far) = (
            eval_b(20, Some(&b), Some(&b), Some(&i)),
            eval_b(2, Some(&f), Some(&b), Some(&i)),
        );
        assert!(deep.is_eligible() && (deep.bound_weight - 1.0).abs() < 1e-12);
        assert_eq!(
            (far.eligibility, far.bound_weight),
            (Elig::FarFromGlobalBound, 0.0)
        );

        let mut pw = 1.0_f64;
        for d in [0_i64, 1, 2, 4, 6, 8, 10, 12] {
            let w = tp.bound_proximity_weight(
                Some(&rat(100 + d)),
                Some(&b),
                Some(&i),
                Mode::EqualPermitted,
            );
            assert!(w <= pw + 1e-12);
            pw = w;
        }
        assert!(pw < 1e-6 && eval_b(25, Some(&b), Some(&b), None).is_eligible());
        assert_eq!(
            eval_b(1, Some(&rat(160)), Some(&b), None).eligibility,
            Elig::FarFromGlobalBound
        );

        let (ti, tn) = (
            number::Rational::new(1_000_000_000_005_i128, 10_000_000_000_i128).expect("i"),
            number::Rational::new(1_000_000_000_001_i128, 10_000_000_000_i128).expect("n"),
        );
        assert!(
            tp.bound_proximity_weight(Some(&tn), Some(&b), Some(&ti), Mode::EqualPermitted) > 0.6
        );
        assert!(
            (tp.bound_proximity_weight(Some(&b), Some(&b), Some(&b), Mode::StrictOnly) - 1.0).abs()
                < 1e-12
        );
    }

    #[test]
    fn family_failure_backoff_and_efficacy_ema_recover_immediately_on_success() {
        let (tp, mut tr) = (TP::default(), tree_policy::TreeFamilyTracker::new());
        let (m, g, im, s) = (Slot::Mir, Slot::Gomory, Slot::Implied, Slot::StrongCg);
        let (mb, gb, ib, sb) = (1 << m.bit(), 1 << g.bit(), 1 << im.bit(), 1 << s.bit());
        let (za, ze) = ([0_u64; Slot::ALL.len()], [0.0_f64; Slot::ALL.len()]);
        let due = |t: &tree_policy::TreeFamilyTracker, slot, n| t.is_family_due(slot, n, &tp);

        for _ in 0..2 {
            tr.observe_round(gb, 0, &za, &ze, &tp);
        }
        assert!(tr.fail_streak(g) == 2 && !due(&tr, g, 3) && due(&tr, g, 4) && due(&tr, m, 3));
        for _ in 0..4 {
            tr.observe_round(gb, 0, &za, &ze, &tp);
        }
        assert!(tr.fail_streak(g) == 6 && !due(&tr, g, 7) && due(&tr, g, 8));

        let (app, eff) = (set_s(g, 2_u64), set_s(g, 0.08_f64));
        tr.observe_round(mb | gb, sb, &app, &eff, &tp);
        assert!(tr.fail_streak(g) == 0 && tr.efficacy_ema(g) > 0.0 && due(&tr, g, 9));

        tr.observe_round(ib, 0, &set_s(im, 1_u64), &set_s(im, 0.05_f64), &tp);
        let imp_ema = tr.efficacy_ema(im);
        for _ in 0..8 {
            tr.observe_round(gb, sb, &za, &ze, &tp);
        }
        assert_eq!((tr.fail_streak(im), tr.fail_streak(s)), (0, 0));
        assert!((tr.efficacy_ema(im) - imp_ema).abs() < 1e-12);
        assert_eq!(tr.ranked_families(mb | gb).first().copied(), Some(g));

        let ema0 = tr.efficacy_ema(g);
        tr.observe_round(gb, 0, &za, &ze, &tp);
        assert!(tr.efficacy_ema(g) < ema0);
    }

    #[test]
    fn density_headroom_throttles_monotonically_across_bloat_and_matrix_density_ladder() {
        let tp = TP::default();
        let snap_fn = tree_policy::LpSizeSnapshot::new;
        let hd_fn = tree_policy::DensityHeadroom::compute;
        for (ir, inz) in [(50_usize, 200_usize), (500, 3_000), (5_000, 40_000)] {
            let (mut ph, mut po, mut pe) = (u64::MAX, 0_u32, 0.0_f64);
            for m in [10_usize, 12, 15, 20, 25, 30] {
                let hd = hd_fn(snap_fn(ir, inz, ir * m / 10, inz * m / 10), &tp);
                let (o, e) = (
                    hd.tighten_min_ortho_per_mille(100),
                    hd.tighten_min_efficacy(1e-4),
                );
                assert!(hd.headroom_ppm() <= ph && o >= po && e >= pe);
                (ph, po, pe) = (hd.headroom_ppm(), o, e);
            }
            assert!(ph < 1_000_000 && po > 100 && pe > 1e-4);
        }
        let mut prev_p = 0_u64;
        for nnz in [4_usize, 16, 32, 64, 128, 256, 512] {
            let hd = hd_fn(snap_fn(100, 100 * nnz, 100, 100 * nnz), &tp);
            assert!(hd.pressure_milli() >= prev_p);
            prev_p = hd.pressure_milli();
        }
        assert!(prev_p > 500);
    }

    #[test]
    fn round_valuation_and_work_share_scale_continuously() {
        let (lb0, lb1, inc) = (rat(100), rat(105), rat(120));
        let (eq, st) = (Mode::EqualPermitted, Mode::StrictOnly);
        let eval =
            |p, q, k, i, m| tree_policy::evaluate_round_value(Some(p), Some(q), k, i, m, 1_000);
        let vd = eval(&lb0, &lb1, Kind::Optimal, None, eq);
        let vs = eval(&lb0, &lb0, Kind::Cutoff, None, eq);
        let vc = eval(&lb0, &inc, Kind::Cutoff, Some(&inc), eq);
        let vt = eval(&lb0, &inc, Kind::Optimal, Some(&inc), st);
        assert!(vd.is_productive() && !vd.is_pruned() && vd.rel_gain > 0.04);
        assert!(!vs.is_productive() && !vs.is_pruned() && vs.rel_gain == 0.0);
        assert!(vc.is_productive() && vc.is_pruned() && vt.is_productive() && !vt.is_pruned());

        let cp = policy::CutsPolicy::default();
        let tr = tree_policy::TreeFamilyTracker::new();
        let tp = TP::from_policy(cp);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let a1 = tp.total_work_allowance_sub_ticks(wu(80_000));
        assert!(tp.total_work_allowance_sub_ticks(wu(160_000)) > a1);
        let ex = tree_policy::TreeCutEligibilityInput::new(cp, 8, 1).with_work(wu(80_000), a1);
        let dec = tp.evaluate(&ex, &tr);
        assert!(dec == tp.evaluate(&ex, &tr) && dec.work_allowance_sub_ticks == 0);
        assert_eq!(dec.eligibility, Elig::WorkShareExhausted);

        let by_s = |s| TP::from_policy(policy::CutsPolicy { strategy: s, ..cp });
        let c = by_s(policy::CutStrategy::Conservative);
        let b = by_s(policy::CutStrategy::Balanced);
        let a = by_s(policy::CutStrategy::Aggressive);
        assert!(c.bound_distance_horizon < b.bound_distance_horizon);
        assert!(b.bound_distance_horizon < a.bound_distance_horizon);
        assert!(c.work_share_ppm < b.work_share_ppm && b.work_share_ppm < a.work_share_ppm);
        assert!(c.backoff_scale < b.backoff_scale && b.backoff_scale < a.backoff_scale);
    }
}
