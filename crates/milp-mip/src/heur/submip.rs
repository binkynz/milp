//! Bounded auxiliary sub-MIP solver over [`crate::kernel`] propagation and
//! [`crate::lp_bridge`].
//!
//! Lowers arbitrary LNS sub-problems (variable fixings, extra linear Hamming or
//! objective cutoff rows, and optional Hamming proximity objectives) directly into
//! compact child [`model::Model`] instances, executing a deterministic LP-backed
//! branch-and-bound loop metered strictly by [`clock::DetClock`] and validating
//! every candidate against the full original model before returning.
//!
//! Follows Danna, Rothberg, and Le Pape (2005), *Exploring Relaxation Induced
//! Neighborhoods to Improve MIP Solutions*, Mathematical Programming 102(1):71-90.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_simplex::model as simplex_model;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::solve as simplex_solve;

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::lp_bridge::{basis, direct, session};
use crate::presolve::{self, postsolve, record as presolve_record};
use crate::{heur, policy};

/// Additional linear constraint inserted into an auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubMipExtraRow {
    /// Original-column sparse terms `(col, coeff)`.
    pub terms: Vec<(problem::column::Id, i64)>,
    /// Exact shifted right-hand activity range.
    pub range: domain::Range,
}

/// Early-stopping policy once an auxiliary sub-MIP discovers an accepted candidate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubMipStopMode {
    /// Halt immediately after finding the first accepted improving candidate.
    StopOnFirst,
    /// Continue searching within budget to sharpen candidate objective quality.
    ContinueImproving,
}

/// Complete specification of an LNS or polishing auxiliary sub-MIP.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SubMipSpec {
    /// Integer columns pinned to exact integer values inside the child sub-MIP.
    pub fixed_integers: Vec<(problem::column::Id, i64)>,
    /// Optional domain bound tightenings applied to unfixed integer columns inside the child sub-MIP.
    pub tightened_bounds: Vec<(problem::column::Id, domain::Side, i64)>,
    /// Additional Hamming, distance, or objective-cutoff rows in original column IDs.
    pub extra_rows: Vec<SubMipExtraRow>,
    /// Optional replacement objective terms (used by `Proximity` Hamming search).
    pub override_objective: Option<Vec<(problem::column::Id, i64)>>,
    /// Optional exact strict-improvement cutoff evaluated on the original objective.
    pub cutoff_objective_upper: Option<number::Rational>,
    /// Heuristic source tag applied to verified candidates.
    pub source: heur::CandidateSource,
    /// Heuristic rule identity credited with sub-MIP work and outcomes.
    pub rule: Option<heur::RuleFamily>,
    /// Zero-based active lexicographic objective level slot (`0` for primary objective).
    pub active_slot: usize,
    /// Early-stopping behavior once an accepted candidate is discovered.
    pub stop_mode: SubMipStopMode,
}

#[derive(Clone, Copy)]
pub(crate) struct WarmBasisHint<'a> {
    pub(crate) basis: &'a basis::BasisState,
    pub(crate) parent_lowered: Option<&'a direct::LoweredModel>,
}

/// Node-ordering and branching objective priority for auxiliary sub-MIPs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SubMipSearchMode {
    /// Optimize the sub-MIP objective from the root using pseudocosts and strong branching.
    #[default]
    Optimality,
    /// Prioritize deepest, least-fractional nodes until the first sub-incumbent is found.
    FeasibilityFirst,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SubMipExtraInput<'a> {
    pub(crate) extra_cols: &'a [problem::column::Column],
    pub(crate) warm_basis: Option<WarmBasisHint<'a>>,
    pub(crate) search_mode: SubMipSearchMode,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SubMipOutcome {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) lp_solves: u64,
    /// True when pre-LP reduction, presolve, or root-node LP/probing proves the sub-MIP infeasible.
    pub(crate) presolve_infeasible: bool,
    /// How far the call got, measured for the scheduler's entry-cost estimate.
    pub(crate) reach: SubMipReach,
}

/// Progress of one sub-MIP call, in work measured on its frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SubMipReach {
    /// Stopped before a sub-root LP for a reason more work would not change.
    #[default]
    NotRun,
    /// Ran out of budget before the sub-root LP finished.
    ExpiredBeforeRoot,
    /// Solved the sub-root LP and searched on from it.
    RootSolved {
        /// Work after the sub-root LP.
        after_root_sub_ticks: u64,
        /// Work from the sub-root LP to the first sub-incumbent, if one was found.
        to_first_leaf_sub_ticks: Option<u64>,
        /// Whether the call stopped on its budget.
        expired: bool,
    },
}

impl SubMipOutcome {
    /// Splits off the candidate, storing the measured reach in `reach`.
    pub(crate) fn into_parts(self, reach: &mut SubMipReach) -> Option<heur::PrimalCandidate> {
        *reach = self.reach;
        self.candidate
    }

    fn expired_before_root() -> Self {
        Self {
            reach: SubMipReach::ExpiredBeforeRoot,
            ..Self::default()
        }
    }
}

/// Measured LP reoptimization costs of one sub-MIP that price its strong-branching probes.
#[derive(Clone, Copy, Debug, Default)]
struct ReoptCost {
    root_lp_sub_ticks: u64,
    warm_sum_sub_ticks: u64,
    warm_count: u64,
    probe_sum_sub_ticks: u64,
    probe_count: u64,
    /// Budget of the last probe that stopped on it; doubled into the next probe budget.
    limit_hit_sub_ticks: u64,
}

impl ReoptCost {
    /// Mean warm (plunged) node LP cost; half the sub-root LP before the first sample.
    fn warm_sub_ticks(&self) -> u64 {
        self.warm_sum_sub_ticks
            .checked_div(self.warm_count)
            .unwrap_or(self.root_lp_sub_ticks / 2)
            .max(1)
    }

    /// Probe budget: twice the larger of the measured probe and warm node LP costs.
    fn probe_budget_sub_ticks(&self) -> u64 {
        let probe = self
            .probe_sum_sub_ticks
            .checked_div(self.probe_count)
            .unwrap_or(0)
            .max(self.limit_hit_sub_ticks);
        probe.max(self.warm_sub_ticks()).saturating_mul(2)
    }

    fn observe_node_lp(&mut self, cost_sub_ticks: u64, is_root: bool, is_plunged: bool) {
        if is_root {
            self.root_lp_sub_ticks = cost_sub_ticks;
        } else if is_plunged {
            self.warm_sum_sub_ticks = self.warm_sum_sub_ticks.saturating_add(cost_sub_ticks);
            self.warm_count = self.warm_count.saturating_add(1);
        }
    }

    fn observe_probe(&mut self, cost_sub_ticks: u64, budget_sub_ticks: u64, hit_limit: bool) {
        if hit_limit {
            self.limit_hit_sub_ticks = budget_sub_ticks;
        } else {
            self.probe_sum_sub_ticks = self.probe_sum_sub_ticks.saturating_add(cost_sub_ticks);
            self.probe_count = self.probe_count.saturating_add(1);
            self.limit_hit_sub_ticks = 0;
        }
    }
}

struct ProjectedSubModel {
    sub_prob: problem::Problem,
    has_continuous: bool,
    fixed_dense: Vec<Option<i64>>,
    new_to_old: Vec<usize>,
}

struct SubNode {
    trail_state: trail::Trail,
    depth: u32,
    frac_count: usize,
    feasibility_first: bool,
    lower_bound: f64,
    estimate: f64,
    seq: u64,
    parent_branch: Option<(usize, domain::Side, f64, f64)>,
    basis: Option<basis::BasisState>,
}

/// Minimum down and up observations before a sub-MIP column skips strong-branching probes.
const SUBMIP_SB_RELIABILITY_OBS: u32 = 4;
/// Maximum consecutive non-improving strong-branching probes before lookahead stops.
const SUBMIP_SB_LOOKAHEAD: usize = 4;
/// Maximum unreliable candidates strong-branched at one sub-MIP node.
const SUBMIP_SB_MAX_PROBES: usize = 8;

struct SubPseudocosts {
    down_sum: Vec<f64>,
    down_cnt: Vec<u32>,
    up_sum: Vec<f64>,
    up_cnt: Vec<u32>,
}

impl SubPseudocosts {
    fn new(ncols: usize) -> Self {
        Self {
            down_sum: vec![0.0; ncols],
            down_cnt: vec![0; ncols],
            up_sum: vec![0.0; ncols],
            up_cnt: vec![0; ncols],
        }
    }

    fn observe(&mut self, col: usize, side: domain::Side, frac_dist: f64, delta_obj: f64) {
        if !delta_obj.is_finite() || !frac_dist.is_finite() || frac_dist <= 1e-6 {
            return;
        }
        let gain = (delta_obj.max(0.0) / frac_dist).min(1e12);
        let (sums, cnts) = match side {
            domain::Side::Upper => (&mut self.down_sum, &mut self.down_cnt),
            domain::Side::Lower => (&mut self.up_sum, &mut self.up_cnt),
        };
        if let Some(s) = sums.get_mut(col) {
            *s += gain;
        }
        if let Some(c) = cnts.get_mut(col) {
            *c = c.saturating_add(1);
        }
    }

    fn is_reliable(&self, col: usize, min_obs: u32) -> bool {
        let down = self.down_cnt.get(col).copied().unwrap_or(0);
        let up = self.up_cnt.get(col).copied().unwrap_or(0);
        down >= min_obs && up >= min_obs
    }

    fn expected_degradation(
        &self,
        col: usize,
        side: domain::Side,
        frac_dist: f64,
        prior: f64,
    ) -> f64 {
        let (sums, cnts) = match side {
            domain::Side::Upper => (&self.down_sum, &self.down_cnt),
            domain::Side::Lower => (&self.up_sum, &self.up_cnt),
        };
        let cnt = cnts.get(col).copied().unwrap_or(0);
        let psi = if cnt > 0 {
            let sum = sums.get(col).copied().unwrap_or(0.0);
            (sum / f64::from(cnt)).max(1e-6)
        } else {
            prior.max(1e-3)
        };

        (frac_dist.clamp(0.0, 1.0) * psi).max(1e-6)
    }
}

struct BestEstNode(SubNode);

impl PartialEq for BestEstNode {
    fn eq(&self, other: &Self) -> bool {
        self.0.seq == other.0.seq
    }
}

impl Eq for BestEstNode {}

impl PartialOrd for BestEstNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BestEstNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .feasibility_first
            .cmp(&self.0.feasibility_first)
            .then_with(|| {
                let ord = other
                    .0
                    .estimate
                    .total_cmp(&self.0.estimate)
                    .then_with(|| other.0.lower_bound.total_cmp(&self.0.lower_bound));
                if self.0.feasibility_first {
                    self.0
                        .depth
                        .cmp(&other.0.depth)
                        .then_with(|| other.0.frac_count.cmp(&self.0.frac_count))
                        .then(ord)
                        .then_with(|| other.0.seq.cmp(&self.0.seq))
                } else {
                    ord.then_with(|| other.0.seq.cmp(&self.0.seq))
                }
            })
    }
}

/// Open-node lower bounds kept next to the best-estimate heap for an `O(log n)` best-bound
/// lookup; each update returns its comparison count for the caller to charge.
#[derive(Default)]
struct OpenBounds(BTreeSet<(u64, u64)>);

impl OpenBounds {
    /// Order-preserving `u64` key of an `f64` under [`f64::total_cmp`].
    fn key(v: f64) -> u64 {
        let bits = v.to_bits();
        if bits >> 63 == 1 {
            !bits
        } else {
            bits | (1 << 63)
        }
    }

    fn unkey(key: u64) -> f64 {
        f64::from_bits(if key >> 63 == 1 {
            key & !(1 << 63)
        } else {
            !key
        })
    }

    fn log_ops(&self) -> u64 {
        u64::from(usize::BITS - self.0.len().leading_zeros()).max(1)
    }

    fn insert(&mut self, node: &SubNode) -> u64 {
        let _ = self.0.insert((Self::key(node.lower_bound), node.seq));
        self.log_ops()
    }

    fn remove(&mut self, node: &SubNode) -> u64 {
        let ops = self.log_ops();
        let _ = self.0.remove(&(Self::key(node.lower_bound), node.seq));
        ops
    }

    fn rebuild(&mut self, heap: &BinaryHeap<BestEstNode>) -> u64 {
        self.0 = heap
            .iter()
            .map(|n| (Self::key(n.0.lower_bound), n.0.seq))
            .collect();
        let n = u64::try_from(self.0.len()).unwrap_or(u64::MAX);
        n.saturating_mul(self.log_ops())
    }

    fn min(&self) -> Option<f64> {
        self.0.first().map(|&(key, _)| Self::unkey(key))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WalkKind {
    /// A plunged child below the sub-root.
    Dive,
    /// The sub-root or a node popped from the heap.
    #[default]
    BestFirst,
}

/// Measured sub-MIP node work split between the current dive and best-first nodes.
#[derive(Clone, Copy, Debug, Default)]
struct WalkWork {
    /// Work on plunged nodes since the last best-first node.
    dive_sub_ticks: u64,
    /// Work on best-first nodes over the whole call.
    best_first_sub_ticks: u64,
    mark_sub_ticks: u64,
    kind: WalkKind,
}

impl WalkWork {
    /// Charges the work since the last mark to the node kind that was running.
    fn settle(&mut self, now_sub_ticks: u64) {
        let spent = now_sub_ticks.saturating_sub(self.mark_sub_ticks);
        match self.kind {
            WalkKind::Dive => self.dive_sub_ticks = self.dive_sub_ticks.saturating_add(spent),
            WalkKind::BestFirst => {
                self.best_first_sub_ticks = self.best_first_sub_ticks.saturating_add(spent);
            }
        }
        self.mark_sub_ticks = now_sub_ticks;
    }

    fn begin(&mut self, kind: WalkKind) {
        if kind == WalkKind::BestFirst {
            self.dive_sub_ticks = 0;
        }
        self.kind = kind;
    }
}

struct PlungeGap {
    child_lb: f64,
    open_lb: Option<f64>,
    /// Sub-incumbent cutoff; `None` before the first sub-incumbent.
    cutoff: Option<f64>,
    best_first_sub_ticks: u64,
    dive_sub_ticks: u64,
}

/// Whether a dive continues into its preferred child. Before a sub-incumbent it runs to a leaf
/// (a dead dive ends on its own by infeasibility or cutoff). After one, the child bound must lie
/// within the fraction `rho = best_first / (best_first + dive + 1)` of the gap above the best
/// open bound, so a dive that outspends best-first search narrows its band toward it.
fn plunge_continues(gap: &PlungeGap) -> bool {
    let (Some(upper), Some(open_lb)) = (gap.cutoff, gap.open_lb) else {
        return true;
    };
    if !gap.child_lb.is_finite() || !open_lb.is_finite() || !upper.is_finite() {
        return true;
    }
    let best_first = gap.best_first_sub_ticks as f64;
    let rho = best_first / (best_first + gap.dive_sub_ticks as f64 + 1.0);

    gap.child_lb <= open_lb + (upper - open_lb).max(0.0) * rho
}

fn shift_linear_terms_and_range(
    terms: impl Iterator<Item = (usize, i64)>,
    range: domain::Range,
    fixed_dense: &[Option<i64>],
    old_to_new: &[Option<problem::column::Id>],
) -> Option<(Vec<(problem::column::Id, i64)>, domain::Range)> {
    let mut fixed_contrib: i128 = 0;
    let mut mapped = Vec::new();

    for (old_slot, coeff) in terms {
        if let Some(fixed_val) = fixed_dense.get(old_slot).copied().flatten() {
            fixed_contrib =
                fixed_contrib.checked_add(i128::from(coeff).checked_mul(i128::from(fixed_val))?)?;
        } else if let Some(new_col) = old_to_new.get(old_slot).copied().flatten() {
            mapped.push((new_col, coeff));
        }
    }

    let (r_lo, r_hi) = range.bounds();
    let shifted_lo = match r_lo {
        Some(l) => Some(i64::try_from(i128::from(l).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };
    let shifted_hi = match r_hi {
        Some(h) => Some(i64::try_from(i128::from(h).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };

    let shifted_range = match (shifted_lo, shifted_hi) {
        (Some(l), Some(h)) if l == h => domain::Range::Equal(l),
        (Some(l), Some(h)) => domain::Range::between(l, h).ok()?,
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, Some(h)) => domain::Range::AtMost(h),
        (None, None) => return None,
    };

    Some((mapped, shifted_range))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowActivityStatus {
    Infeasible,
    Redundant,
    Active,
}

fn linear_row_activity_bounds(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
) -> Option<(Option<i128>, Option<i128>)> {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);

    for &(new_col, coeff) in mapped {
        if coeff == 0 {
            continue;
        }
        let &old_slot = new_to_old.get(new_col.slot())?;
        let &lo_ep = lower_dense.get(old_slot)?;
        let &hi_ep = upper_dense.get(old_slot)?;

        let c = i128::from(coeff);
        let (min_bound, max_bound) = if coeff > 0 {
            (lo_ep.finite(), hi_ep.finite())
        } else {
            (hi_ep.finite(), lo_ep.finite())
        };

        act_lo = act_lo.and_then(|acc| {
            let b = i128::from(min_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });
        act_hi = act_hi.and_then(|acc| {
            let b = i128::from(max_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });

        if act_lo.is_none() && act_hi.is_none() {
            return Some((None, None));
        }
    }

    Some((act_lo, act_hi))
}

fn classify_linear_row(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
    shifted: domain::Range,
) -> RowActivityStatus {
    let Some((act_lo, act_hi)) =
        linear_row_activity_bounds(lower_dense, upper_dense, new_to_old, mapped)
    else {
        return RowActivityStatus::Active;
    };

    let (r_lo, r_hi) = shifted.bounds();
    let too_high = r_hi.is_some_and(|hi| act_lo.is_some_and(|a| a > i128::from(hi)));
    let too_low = r_lo.is_some_and(|lo| act_hi.is_some_and(|a| a < i128::from(lo)));
    if too_high || too_low {
        return RowActivityStatus::Infeasible;
    }

    let lo_ok = r_lo.is_none_or(|lo| act_lo.is_some_and(|a| a >= i128::from(lo)));
    let hi_ok = r_hi.is_none_or(|hi| act_hi.is_some_and(|a| a <= i128::from(hi)));
    if lo_ok && hi_ok {
        RowActivityStatus::Redundant
    } else {
        RowActivityStatus::Active
    }
}

fn side_to_endpoint(side: problem::column::Side) -> domain::Endpoint {
    match side {
        problem::column::Side::Finite(v) => domain::Endpoint::Finite(v),
        problem::column::Side::Free => domain::Endpoint::Free,
    }
}

fn build_sub_model(
    km: &model::Model,
    spec: &SubMipSpec,
    extra_cols: &[problem::column::Column],
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<ProjectedSubModel>, heur::HeurError> {
    let base_cols = km.num_cols();
    let total_cols = base_cols.saturating_add(extra_cols.len());
    let mut fixed_dense = vec![None; base_cols];
    let mut lower_dense: Vec<domain::Endpoint> = km
        .columns()
        .iter()
        .map(|c| c.lower)
        .chain(extra_cols.iter().map(|c| side_to_endpoint(c.lower())))
        .collect();
    let mut upper_dense: Vec<domain::Endpoint> = km
        .columns()
        .iter()
        .map(|c| c.upper)
        .chain(extra_cols.iter().map(|c| side_to_endpoint(c.upper())))
        .collect();

    // Dense setup: the fixed table, the lower/upper bound collects, the crossing and
    // fixed-value sweep, and the old-to-new map (one op per entry each), plus one op per
    // tightened bound and per fixed integer applied. Recorded before conflict checks so rejected
    // sub-models are metered too.
    let dense_setup_ops = base_cols
        .saturating_add(total_cols.saturating_mul(4))
        .saturating_add(spec.tightened_bounds.len())
        .saturating_add(spec.fixed_integers.len());
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(dense_setup_ops.max(1)).unwrap_or(u64::MAX),
    );

    for &(col, side, val) in &spec.tightened_bounds {
        let slot = col.slot();
        match side {
            domain::Side::Lower => {
                if let Some(lo_ref) = lower_dense.get_mut(slot)
                    && lo_ref.finite().is_none_or(|cur| val > cur)
                {
                    *lo_ref = domain::Endpoint::Finite(val);
                }
            }
            domain::Side::Upper => {
                if let Some(hi_ref) = upper_dense.get_mut(slot)
                    && hi_ref.finite().is_none_or(|cur| val < cur)
                {
                    *hi_ref = domain::Endpoint::Finite(val);
                }
            }
        }
    }

    for (c, (lo_ep, hi_ep)) in lower_dense.iter().zip(upper_dense.iter()).enumerate() {
        if let (Some(lo), Some(hi)) = (lo_ep.finite(), hi_ep.finite()) {
            if lo > hi {
                return Ok(None);
            }
            if lo == hi
                && let Some(slot_ref) = fixed_dense.get_mut(c)
                && slot_ref.is_none()
            {
                *slot_ref = Some(lo);
            }
        }
    }

    for &(col, val) in &spec.fixed_integers {
        let slot = col.slot();
        let Some(col_spec) = km.columns().get(slot) else {
            continue;
        };
        let eff_lo = lower_dense.get(slot).copied().unwrap_or(col_spec.lower);
        let eff_hi = upper_dense.get(slot).copied().unwrap_or(col_spec.upper);
        if !verify::in_endpoint_box_i64(eff_lo, eff_hi, val) {
            return Ok(None);
        }
        if let Some(slot_ref) = fixed_dense.get_mut(slot) {
            if let Some(prev) = *slot_ref
                && prev != val
            {
                return Ok(None);
            }
            *slot_ref = Some(val);
        }
        if let Some(lo_ref) = lower_dense.get_mut(slot) {
            *lo_ref = domain::Endpoint::Finite(val);
        }
        if let Some(hi_ref) = upper_dense.get_mut(slot) {
            *hi_ref = domain::Endpoint::Finite(val);
        }
    }

    let mut b = problem::builder::Builder::new();
    let mut old_to_new: Vec<Option<problem::column::Id>> = vec![None; total_cols];
    let mut new_to_old: Vec<usize> = Vec::new();

    for (c, col_spec) in km.columns().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        if fixed_dense.get(c).copied().flatten().is_some() {
            continue;
        }
        let eff_lo = lower_dense.get(c).copied().unwrap_or(col_spec.lower);
        let eff_hi = upper_dense.get(c).copied().unwrap_or(col_spec.upper);
        let lo_side = match eff_lo.finite() {
            Some(v) => problem::column::Side::Finite(v),
            None => problem::column::Side::Free,
        };
        let hi_side = match eff_hi.finite() {
            Some(v) => problem::column::Side::Finite(v),
            None => problem::column::Side::Free,
        };
        let Ok(col_def) = problem::column::Column::sided(lo_side, hi_side, col_spec.integrality)
        else {
            return Ok(None);
        };
        let Ok(new_id) = b.add_column(col_def) else {
            return Ok(None);
        };
        if let Some(slot_ref) = old_to_new.get_mut(c) {
            *slot_ref = Some(new_id);
        }
        new_to_old.push(c);
    }

    for (ei, &extra_col) in extra_cols.iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let old_slot = base_cols.saturating_add(ei);
        let Ok(new_id) = b.add_column(extra_col) else {
            return Ok(None);
        };
        if let Some(slot_ref) = old_to_new.get_mut(old_slot) {
            *slot_ref = Some(new_id);
        }
        new_to_old.push(old_slot);
    }

    if new_to_old.is_empty() {
        return Ok(None);
    }
    // Each emitted column is one builder column definition (problem formation).
    frame.record(
        clock::CounterFamily::Setup,
        u64::try_from(new_to_old.len()).unwrap_or(u64::MAX),
    );

    let mut tag_counter: u32 = 0;
    let mut emitted_terms = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let raw_terms = km.linear_terms(r);
        // One op per source term for the shift/map pass and the activity classification.
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(raw_terms.len().max(1)).unwrap_or(u64::MAX),
        );
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            raw_terms.iter().map(|t| (t.column.slot(), t.coeff)),
            row.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        if mapped.is_empty() {
            if !shifted.contains(0) {
                return Ok(None);
            }
            continue;
        }
        match classify_linear_row(&lower_dense, &upper_dense, &new_to_old, &mapped, shifted) {
            RowActivityStatus::Infeasible => return Ok(None),
            RowActivityStatus::Redundant => continue,
            RowActivityStatus::Active => {}
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        emitted_terms = emitted_terms.saturating_add(mapped.len());
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
        // Each emitted row is one builder constraint (canonical sum, activity, push).
        frame.record(clock::CounterFamily::Setup, 1);
    }

    for extra in &spec.extra_rows {
        if frame.is_expired() {
            return Ok(None);
        }
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(extra.terms.len().max(1)).unwrap_or(u64::MAX),
        );
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            extra.terms.iter().map(|&(c, w)| (c.slot(), w)),
            extra.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        if mapped.is_empty() {
            if !shifted.contains(0) {
                return Ok(None);
            }
            continue;
        }
        match classify_linear_row(&lower_dense, &upper_dense, &new_to_old, &mapped, shifted) {
            RowActivityStatus::Infeasible => return Ok(None),
            RowActivityStatus::Redundant => continue,
            RowActivityStatus::Active => {}
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        emitted_terms = emitted_terms.saturating_add(mapped.len());
        if b.add_linear_domain(mapped, shifted, origin).is_err() {
            return Ok(None);
        }
        // Each emitted row is one builder constraint (canonical sum, activity, push).
        frame.record(clock::CounterFamily::Setup, 1);
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let payload = km.indicator_terms(ind_slot);
        // One op per payload term plus the literal.
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(payload.len().saturating_add(1)).unwrap_or(u64::MAX),
        );
        let Some((mapped, shifted)) = shift_linear_terms_and_range(
            payload.iter().map(|t| (t.column.slot(), t.coeff)),
            ind.range,
            &fixed_dense,
            &old_to_new,
        ) else {
            return Ok(None);
        };
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);

        if let Some(fixed_lit) = fixed_dense.get(ind.literal.slot()).copied().flatten() {
            let active = ind.active_on.matches_i64(fixed_lit);
            if active && ind.mode.includes_if() {
                if mapped.is_empty() {
                    if !shifted.contains(0) {
                        return Ok(None);
                    }
                } else {
                    match classify_linear_row(
                        &lower_dense,
                        &upper_dense,
                        &new_to_old,
                        &mapped,
                        shifted,
                    ) {
                        RowActivityStatus::Infeasible => return Ok(None),
                        RowActivityStatus::Redundant => continue,
                        RowActivityStatus::Active => {}
                    }
                    emitted_terms = emitted_terms.saturating_add(mapped.len());
                    if b.add_linear_domain(mapped, shifted, origin).is_err() {
                        return Ok(None);
                    }
                    frame.record(clock::CounterFamily::Setup, 1);
                }
            }
        } else if let Some(new_lit) = old_to_new.get(ind.literal.slot()).copied().flatten()
            && !mapped.is_empty()
        {
            emitted_terms = emitted_terms.saturating_add(mapped.len().saturating_add(1));
            if b.add_indicator_domain(new_lit, ind.active_on, ind.mode, mapped, shifted, origin)
                .is_err()
            {
                return Ok(None);
            }
            frame.record(clock::CounterFamily::Setup, 1);
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            return Ok(None);
        }
        let members = km.cardinality_columns(card_slot);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(members.len().max(1)).unwrap_or(u64::MAX),
        );
        let mut fixed_ones: u32 = 0;
        let mut open_cols = Vec::new();
        for col_id in members {
            if let Some(fv) = fixed_dense.get(col_id.slot()).copied().flatten() {
                if fv > 0 {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
            } else if let Some(nc) = old_to_new.get(col_id.slot()).copied().flatten() {
                open_cols.push(nc);
            }
        }
        if open_cols.is_empty() {
            let rhs = card.rhs;
            let holds = match card.sense {
                problem::constraint::CardinalitySense::AtMost => fixed_ones <= rhs,
                problem::constraint::CardinalitySense::AtLeast => fixed_ones >= rhs,
                problem::constraint::CardinalitySense::Equal => fixed_ones == rhs,
            };
            if !holds {
                return Ok(None);
            }
            continue;
        }
        let Some(rem_rhs) = card.rhs.checked_sub(fixed_ones) else {
            if matches!(
                card.sense,
                problem::constraint::CardinalitySense::AtMost
                    | problem::constraint::CardinalitySense::Equal
            ) {
                return Ok(None);
            }
            continue;
        };
        if matches!(
            card.sense,
            problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal
        ) && open_cols.len() < usize::try_from(rem_rhs).unwrap_or(usize::MAX)
        {
            return Ok(None);
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag_counter));
        tag_counter = tag_counter.saturating_add(1);
        emitted_terms = emitted_terms.saturating_add(open_cols.len());
        if b.add_cardinality(open_cols, card.sense, rem_rhs, origin)
            .is_err()
        {
            return Ok(None);
        }
        frame.record(clock::CounterFamily::Setup, 1);
    }

    let obj_terms: Vec<(problem::column::Id, i64)> = if let Some(ref ovr) = spec.override_objective
    {
        ovr.iter()
            .filter_map(|&(col, coeff)| {
                old_to_new
                    .get(col.slot())
                    .copied()
                    .flatten()
                    .map(|nc| (nc, coeff))
            })
            .collect()
    } else if spec.active_slot < km.levels().len() {
        km.level_terms(spec.active_slot)
            .iter()
            .filter_map(|t| {
                old_to_new
                    .get(t.column.slot())
                    .copied()
                    .flatten()
                    .map(|nc| (nc, t.coeff))
            })
            .collect()
    } else {
        Vec::new()
    };

    let Ok(obj_id) = b.objective(obj_terms) else {
        return Ok(None);
    };
    if b.level(problem::objective::Level::new(
        obj_id,
        0_i128,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))
    .is_err()
    {
        return Ok(None);
    }

    let Ok(prob) = b.build() else {
        return Ok(None);
    };
    let has_continuous = prob
        .columns()
        .iter()
        .any(|(_, col)| col.integrality() != problem::column::Integrality::Integer);
    // Objective remap (one op per source objective term), the builder finalize over every
    // emitted nonzero and column, and the continuous-column sweep.
    let obj_source_terms = spec
        .override_objective
        .as_ref()
        .map_or_else(|| km.level_terms(spec.active_slot).len(), Vec::len);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            obj_source_terms
                .saturating_add(emitted_terms)
                .saturating_add(new_to_old.len().saturating_mul(2))
                .max(1),
        )
        .unwrap_or(u64::MAX),
    );

    Ok(Some(ProjectedSubModel {
        sub_prob: prob,
        has_continuous,
        fixed_dense,
        new_to_old,
    }))
}

/// Returns `(nonzeros, constraints visited)` of `prob`.
fn problem_total_nnz(prob: &problem::Problem) -> (usize, usize) {
    prob.constraints()
        .iter()
        .map(|(_, c)| match c.kind() {
            problem::constraint::ConstraintKind::Linear(lin) => lin.terms().len(),
            problem::constraint::ConstraintKind::Indicator(ind) => {
                ind.terms().len().saturating_add(1)
            }
            problem::constraint::ConstraintKind::Cardinality(card) => card.columns().len(),
            _ => 0,
        })
        .fold((0_usize, 0_usize), |(nnz, rows), len| {
            (nnz.saturating_add(len), rows.saturating_add(1))
        })
}

fn open_sub_lp_session(
    presolved_km: &model::Model,
    lp_policy: policy::LpBridgePolicy,
) -> Result<Option<Box<session::LpSession>>, heur::HeurError> {
    match session::LpSession::from_kernel_model(presolved_km, lp_policy) {
        Ok(lp) => Ok(Some(Box::new(lp))),
        Err(session::SessionError::Direct {
            error:
                direct::DirectError::Builder {
                    error:
                        simplex_model::builder::Error::UnreachableRange { .. }
                        | simplex_model::builder::Error::RowNotRepresentable { .. }
                        | simplex_model::builder::Error::TooMany { .. },
                }
                | direct::DirectError::Domain {
                    error:
                        domain::DomainError::InvertedBounds { .. }
                        | domain::DomainError::EmptyRange { .. }
                        | domain::DomainError::BoundOutOfRange { .. },
                },
        }) => Ok(None),
        Err(err) => Err(heur::HeurError::from(err)),
    }
}

/// Runs a bounded LP-backed branch-and-bound auxiliary sub-MIP on `km` matching
/// `spec`, honoring `submip_policy` limits and [`clock::DetClock`], and
/// verifies every candidate strictly against the full original `km`.
pub fn run_submip(
    km: &model::Model,
    spec: &SubMipSpec,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let out = run_submip_detailed(km, spec, None, heur_policy, lp_policy, cancel, clock)?;

    Ok(out.candidate)
}

pub(crate) fn run_submip_detailed(
    km: &model::Model,
    spec: &SubMipSpec,
    warm_basis: Option<WarmBasisHint<'_>>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SubMipOutcome, heur::HeurError> {
    run_submip_with_extras(
        km,
        spec,
        SubMipExtraInput {
            extra_cols: &[],
            warm_basis,
            search_mode: SubMipSearchMode::Optimality,
        },
        heur_policy,
        lp_policy,
        cancel,
        clock,
    )
}

pub(crate) fn run_submip_with_extras(
    km: &model::Model,
    spec: &SubMipSpec,
    extras: SubMipExtraInput<'_>,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SubMipOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(SubMipOutcome::default());
    }
    let submip_pol = &heur_policy.submip;
    if submip_pol.enabled == policy::Switch::Off {
        return Ok(SubMipOutcome::default());
    }

    let total_cap_sub_ticks = submip_pol.submip_work_cap.sub_ticks();
    let mut frame = clock.push_frame_sub_ticks(total_cap_sub_ticks);

    let built = build_sub_model(km, spec, extras.extra_cols, &mut frame)?;
    let Some(proj) = built else {
        let expired = frame.is_expired();
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            presolve_infeasible: !expired,
            ..SubMipOutcome::default()
        });
    };

    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(SubMipOutcome::expired_before_root());
    }

    let (sub_nnz, sub_rows) = problem_total_nnz(&proj.sub_prob);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(sub_rows.max(1)).unwrap_or(u64::MAX),
    );
    let presolve_cap = submip_presolve_cap_sub_ticks(total_cap_sub_ticks, sub_nnz);
    let sub_presolve_pol = policy::PresolvePolicy {
        enabled: policy::Switch::On,
        rounds: policy::PositiveCount::const_new(2),
        effort_factor: policy::PositiveCount::const_new(4),
        strengthen: policy::Switch::On,
        structure: policy::Switch::Off,
        trivial_block_solve: policy::Switch::On,
        ..policy::PresolvePolicy::default()
    };
    let presolve_res = {
        let mut pframe = frame.clock_mut().push_frame_sub_ticks(presolve_cap);
        let res = presolve::Presolve::run(
            &proj.sub_prob,
            sub_presolve_pol,
            space::Acceptance::Every,
            None,
            cancel,
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        res
    };

    let (presolved_km, sub_postsolve, sub_st) = match presolve_res {
        Ok(presolve_record::Outcome::Infeasible { .. }) => {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        Ok(presolve_record::Outcome::Reduced(r)) => {
            let pkm = model::Model::from_problem(&r.problem)?;
            (pkm, r.postsolve, r.structure)
        }
        Ok(presolve_record::Outcome::Stopped(s)) => {
            if s.partial.problem.columns().len() <= proj.sub_prob.columns().len() {
                let pkm = model::Model::from_problem(&s.partial.problem)?;
                (pkm, s.partial.postsolve, s.partial.structure)
            } else {
                let sub_km = model::Model::from_problem(&proj.sub_prob)?;
                let st = structure::Structure::extract_from_model(&sub_km, frame.clock_mut());
                (sub_km, postsolve::Postsolve::identity(), st)
            }
        }
        Ok(presolve_record::Outcome::Unchanged {
            postsolve: ps,
            structure: st,
            ..
        }) => {
            let sub_km = model::Model::from_problem(&proj.sub_prob)?;
            (sub_km, *ps, *st)
        }
        Err(presolve_record::PresolveError::Invariant(inv)) => {
            let _ = frame.finish();
            return Err(heur::HeurError::Invariant(inv));
        }
        Err(_) => {
            let sub_km = model::Model::from_problem(&proj.sub_prob)?;
            let st = structure::Structure::extract_from_model(&sub_km, frame.clock_mut());
            (sub_km, postsolve::Postsolve::identity(), st)
        }
    };

    // Kernel model formation sweeps every column, row, and stored nonzero once.
    frame.record(
        clock::CounterFamily::Scan,
        verify::model_clone_ops(&presolved_km),
    );
    if frame.is_expired() {
        let _ = frame.finish();
        return Ok(SubMipOutcome::expired_before_root());
    }

    if presolved_km.num_cols() == 0 {
        let empty_rows_ok = presolved_km
            .linear_rows()
            .iter()
            .all(|row| row.range.contains(0));
        let empty_cards_ok = presolved_km
            .cardinalities()
            .iter()
            .all(|card| match card.sense {
                problem::constraint::CardinalitySense::AtMost => true,
                problem::constraint::CardinalitySense::AtLeast
                | problem::constraint::CardinalitySense::Equal => card.rhs == 0,
            });
        if !empty_rows_ok || !empty_cards_ok {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        let (cand, solved_lp) = try_recover_presolve_solved_candidate(
            km,
            &proj,
            &sub_postsolve,
            spec,
            lp_policy,
            cancel,
            &mut frame,
        )?;
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            candidate: cand,
            lp_solves: u64::from(solved_lp),
            presolve_infeasible: false,
            ..Default::default()
        });
    }

    let level_id = presolved_km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    if !verify::setup_fits_frame(
        frame.clock_mut(),
        propagation::Propagation::setup_ops_for(&presolved_km)
            .saturating_add(verify::trail_setup_ops(&presolved_km, None)),
    ) {
        let _ = frame.finish();
        return Ok(SubMipOutcome::default());
    }
    let presolved_km = Arc::new(presolved_km);
    let mut prop = propagation::Propagation::new(Arc::clone(&presolved_km));
    frame.record(clock::CounterFamily::Scan, prop.setup_ops());
    let mut root_trail = trail::Trail::from_model(&presolved_km);
    frame.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(&presolved_km, None),
    );
    let frame_rem = frame
        .budget_remaining_sub_ticks()
        .map_or(u64::MAX, |rem| (rem / 4).max(1));
    let root_prop_cap = verify::initial_propagation_cap_sub_ticks(frame.clock_mut(), &presolved_km)
        .min(frame_rem)
        .max(1);
    let root_prop_out = {
        let mut rframe = frame.clock_mut().push_frame_sub_ticks(root_prop_cap);
        let out = prop.propagate(&mut root_trail, &sub_st, level_id, None, rframe.clock_mut());
        let _ = rframe.finish();
        out
    };
    match root_prop_out {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::Conflict { .. } => {
            let _ = frame.finish();
            return Ok(SubMipOutcome {
                presolve_infeasible: true,
                ..SubMipOutcome::default()
            });
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            prop.sync_root_boxes_idle(&root_trail);
            if frame.is_expired() {
                let _ = frame.finish();
                return Ok(SubMipOutcome::expired_before_root());
            }
        }
    }

    let Some(mut lp) = open_sub_lp_session(&presolved_km, *lp_policy)? else {
        let _ = frame.finish();
        return Ok(SubMipOutcome {
            presolve_infeasible: true,
            ..SubMipOutcome::default()
        });
    };
    // Lowering plus the LP session build sweep every column, row, and nonzero once.
    frame.record(
        clock::CounterFamily::Scan,
        verify::model_clone_ops(&presolved_km),
    );
    if let Some(warm) = extras.warm_basis {
        adapt_warm_basis_onto_sub_lp(
            &presolved_km,
            &proj,
            &sub_postsolve,
            warm,
            &mut lp,
            &mut frame,
        );
    }

    let sub_ncols = presolved_km.num_cols();
    let sub_nrows = presolved_km.linear_rows().len();
    let sub_pivots = lp_policy.max_node_pivots.get().min(
        u32::try_from(sub_ncols.max(sub_nrows))
            .unwrap_or(u32::MAX)
            .saturating_mul(2)
            .max(256),
    );
    let root_sub_pivots = lp_policy
        .max_node_pivots
        .get()
        .min(sub_pivots.saturating_mul(2).max(2_048));
    let mut lp_cutoff = compute_sub_lp_cutoff(km, &proj, &presolved_km, spec, None);
    let mut base_lp_req = session::LpRequest::from_policy(lp_policy)
        .with_bound_mode(policy::BoundEvalMode::SteeringOnly)
        .with_cutoff(lp_cutoff);

    let sub_obj = verify::objective_coeffs_f64(&presolved_km);
    let sub_obj_is_zero = sub_obj.iter().all(|&c| c.abs() <= 1e-12);
    let sub_obj_i64 = verify::objective_coeffs_i64(&presolved_km);
    frame.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(&presolved_km, 0).saturating_mul(2),
    );

    let want_feas_first = extras.search_mode == SubMipSearchMode::FeasibilityFirst;
    let mut next_seq = 1_u64;
    let mut plunge_node = Some(SubNode {
        trail_state: root_trail,
        depth: 0,
        frac_count: 0,
        feasibility_first: sub_obj_is_zero || want_feas_first,
        lower_bound: f64::NEG_INFINITY,
        estimate: f64::NEG_INFINITY,
        seq: 0,
        parent_branch: None,
        basis: None,
    });
    let mut open_heap: BinaryHeap<BestEstNode> = BinaryHeap::new();
    let mut open_bounds = OpenBounds::default();
    let mut walk = WalkWork::default();
    let mut reopt = ReoptCost::default();
    let mut root_lp_end_sub_ticks: Option<u64> = None;
    let mut first_leaf_sub_ticks: Option<u64> = None;
    let mut pcosts = SubPseudocosts::new(sub_ncols);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(sub_ncols.saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
    );
    let node_limit = usize::try_from(submip_pol.submip_node_limit.get()).unwrap_or(500);
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut best_active_obj: Option<number::Rational> = None;
    let mut lp_solves = 0_u64;
    let mut nodes_visited = 0_u64;
    let mut sb_work_used = 0_u64;
    let mut last_frac_recovery_end_sub_ticks = 0_u64;
    let mut last_frac_recovery_cost_sub_ticks = 0_u64;
    let mut frac_recovery_work_used = 0_u64;
    let mut root_lp_error = false;

    for _ in 0..node_limit {
        walk.settle(frame.elapsed_sub_ticks());
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let (node, is_plunged) = if let Some(n) = plunge_node.take() {
            (n, true)
        } else if let Some(n) = open_heap.pop() {
            frame.record(clock::CounterFamily::Scan, open_bounds.remove(&n.0));
            (n.0, false)
        } else {
            break;
        };
        walk.begin(if is_plunged && node.depth > 0 {
            WalkKind::Dive
        } else {
            WalkKind::BestFirst
        });
        // A plunged child extends the trail the propagator was rolled back to, so replaying its
        // entries brings the cache to the child before the branching arms mark it.
        if is_plunged {
            prop.sync_from_trail(&node.trail_state);
        } else {
            prop.sync_root_boxes_idle(&node.trail_state);
        }
        nodes_visited = nodes_visited.saturating_add(1);
        frame.record(clock::CounterFamily::Node, 1);

        let lp_mark = lp.mark();
        let mut synced = 0_usize;
        if verify::sync_trail_into_lp(&node.trail_state, &mut synced, &mut lp).is_err() {
            let _ = lp.undo(lp_mark);
            continue;
        }
        if !is_plunged && let Some(ref warm_node_basis) = node.basis {
            let _ = lp.load_basis_or_adapt(warm_node_basis);
        }

        let node_pivots = if nodes_visited == 1 {
            root_sub_pivots
        } else {
            sub_pivots
        };
        let node_lp_req = base_lp_req.with_budget(
            policy::PositiveCount::new(node_pivots, "submip_pivots")
                .unwrap_or(lp_policy.max_node_pivots),
            lp_policy.node_work_cap,
        );

        let lp_t0 = frame.elapsed_sub_ticks();
        let lp_out = lp.solve(
            node_lp_req,
            cancel.map(clock::CancelToken::as_atomic),
            frame.clock_mut(),
        );
        let sub_lp_cost_sub_ticks = frame.elapsed_sub_ticks().saturating_sub(lp_t0);
        reopt.observe_node_lp(sub_lp_cost_sub_ticks, nodes_visited == 1, is_plunged);
        if nodes_visited == 1 {
            root_lp_end_sub_ticks = Some(frame.elapsed_sub_ticks());
        }
        let (objective_approx, primal, lp_optimal) = match lp_out {
            Ok(session::LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal,
                ..
            }) => {
                lp_solves = lp_solves.saturating_add(1);
                if let (Some(sb), Some(cut_i64)) = (safe_bound, lp_cutoff)
                    && sb.value().exceeds(cut_i64)
                {
                    let _ = lp.undo(lp_mark);
                    continue;
                }
                if let Some((p_col, p_side, p_frac, p_lb)) = node.parent_branch
                    && objective_approx.is_finite()
                    && p_lb.is_finite()
                {
                    pcosts.observe(p_col, p_side, p_frac, (objective_approx - p_lb).max(0.0));
                }
                (objective_approx, primal, true)
            }
            Ok(session::LpOutcome::Unsolved { cause, bound })
                if nodes_visited == 1 || matches!(cause, simplex_solve::Cause::Budget) =>
            {
                lp_solves = lp_solves.saturating_add(1);
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    let _ = lp.undo(lp_mark);
                    break;
                }
                let fallback_primal =
                    fallback_center_primal(&presolved_km, &node.trail_state, &mut frame);
                let primal = match lp.primal_iterate() {
                    Some(mut vals) if vals.len() == sub_ncols => {
                        for (val, &center) in vals.iter_mut().zip(fallback_primal.iter()) {
                            if !val.is_finite() {
                                *val = center;
                            }
                        }
                        vals
                    }
                    _ => fallback_primal,
                };
                let approx = bound
                    .and_then(|b| verify::rational_to_f64(&number::Rational::from_value(b.value())))
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NEG_INFINITY);
                (approx, primal, false)
            }
            Ok(
                session::LpOutcome::Infeasible { .. }
                | session::LpOutcome::Cutoff { .. }
                | session::LpOutcome::Unsolved { .. },
            ) => {
                lp_solves = lp_solves.saturating_add(1);
                let _ = lp.undo(lp_mark);
                continue;
            }
            Err(_) => {
                if nodes_visited <= 1 {
                    root_lp_error = true;
                }
                let _ = lp.undo(lp_mark);
                continue;
            }
        };

        // Try rounded / interval-repaired candidate at this node whenever integral or when
        // cumulative DetClock work since the last fractional attempt passes the adaptive cooldown.
        let (num_int, frac_int_count) =
            count_fractional_integers(&presolved_km, &primal, &mut frame);
        let no_incumbent = spec.cutoff_objective_upper.is_none() && best_cand.is_none();
        let work_since_frac = frame
            .elapsed_sub_ticks()
            .saturating_sub(last_frac_recovery_end_sub_ticks);
        let base_cooldown = if no_incumbent {
            sub_lp_cost_sub_ticks.max(1)
        } else {
            sub_lp_cost_sub_ticks.saturating_mul(2).max(1)
        };
        let adaptive_cooldown = fractional_recovery_cooldown_sub_ticks(
            base_cooldown,
            last_frac_recovery_cost_sub_ticks,
            frac_int_count,
            num_int,
        );
        let frac_budget_cap = if no_incumbent {
            total_cap_sub_ticks / 2
        } else {
            total_cap_sub_ticks / 3
        };
        let fractional_mode = if frac_int_count == 0 {
            LeafFractionalMode::IntegralOnly
        } else if (nodes_visited <= 1 || work_since_frac >= adaptive_cooldown)
            && frac_recovery_work_used < frac_budget_cap
        {
            LeafFractionalMode::AllowFractional
        } else {
            LeafFractionalMode::IntegralOnly
        };
        let leaf_ctx = LeafRecoveryContext {
            orig_km: km,
            proj: &proj,
            presolved_km: &presolved_km,
            sub_postsolve: &sub_postsolve,
            spec,
            sub_trail: &node.trail_state,
            sub_primal: &primal,
            sub_obj_i64: &sub_obj_i64,
            lp_policy,
            fractional_mode,
            cancel,
        };
        let leaf_start_sub = frame.elapsed_sub_ticks();
        let (leaf_cand, leaf_ovr_obj, leaf_solved_lp) =
            try_node_leaf_candidate(&leaf_ctx, &mut frame)?;
        if fractional_mode == LeafFractionalMode::AllowFractional {
            last_frac_recovery_end_sub_ticks = frame.elapsed_sub_ticks();
            last_frac_recovery_cost_sub_ticks =
                last_frac_recovery_end_sub_ticks.saturating_sub(leaf_start_sub);
            frac_recovery_work_used =
                frac_recovery_work_used.saturating_add(last_frac_recovery_cost_sub_ticks);
        }
        if leaf_solved_lp {
            lp_solves = lp_solves.saturating_add(1);
        }
        if let Some(cand) = leaf_cand {
            let cand_active_obj =
                verify::evaluate_level_objective_exact(km, spec.active_slot, &cand.values);
            if best_active_obj
                .as_ref()
                .is_none_or(|prev| cand_active_obj < *prev)
            {
                best_active_obj = Some(cand_active_obj.clone());
                best_cand = Some(cand);
                let was_first_leaf = first_leaf_sub_ticks.is_none();
                if was_first_leaf {
                    first_leaf_sub_ticks = Some(frame.elapsed_sub_ticks());
                }
                if spec.stop_mode == SubMipStopMode::StopOnFirst {
                    let _ = lp.undo(lp_mark);
                    break;
                }
                let cutoff_target = leaf_ovr_obj.as_ref().unwrap_or(&cand_active_obj);
                let tightened =
                    compute_sub_lp_cutoff(km, &proj, &presolved_km, spec, Some(cutoff_target));
                if let Some(c) = tightened {
                    let eff = lp_cutoff.map_or(c, |prev| prev.min(c));
                    lp_cutoff = Some(eff);
                    base_lp_req = base_lp_req.with_cutoff(lp_cutoff);
                    let cutoff_f64 = (eff as f64) + 1e-6;
                    open_heap
                        .retain(|n| !n.0.lower_bound.is_finite() || n.0.lower_bound <= cutoff_f64);
                    frame.record(clock::CounterFamily::Scan, open_bounds.rebuild(&open_heap));
                }
                if was_first_leaf && !sub_obj_is_zero && want_feas_first && !open_heap.is_empty() {
                    let transitioned: Vec<BestEstNode> = open_heap
                        .drain()
                        .map(|mut n| {
                            n.0.feasibility_first = false;
                            n
                        })
                        .collect();
                    let rebuild_ops = u64::try_from(transitioned.len().max(1)).unwrap_or(u64::MAX);
                    open_heap = BinaryHeap::from(transitioned);
                    frame.record(clock::CounterFamily::Scan, rebuild_ops);
                }
            }
        }

        if objective_approx.is_finite()
            && lp_cutoff.is_some_and(|c| objective_approx > (c as f64) + 1e-6)
        {
            let _ = lp.undo(lp_mark);
            continue;
        }

        // Choose branching fractional integer variable cleanly under remaining DetClock budget.
        let feasibility_first = sub_obj_is_zero || (want_feas_first && best_cand.is_none());
        let frame_rem = total_cap_sub_ticks.saturating_sub(frame.elapsed_sub_ticks());
        let sb_rem_budget = (total_cap_sub_ticks / 4).saturating_sub(sb_work_used);
        let sb_slice_cap = sb_rem_budget.min(frame_rem / 4);
        let branch_ctx = BranchPickContext {
            sub_km: &presolved_km,
            sub_st: &sub_st,
            sub_trail: &node.trail_state,
            primal: &primal,
            sub_obj: &sub_obj,
            parent_lb: objective_approx,
            strong_branching: if lp_optimal
                && !feasibility_first
                && submip_pol.submip_strong_branching.is_on()
            {
                policy::Switch::On
            } else {
                policy::Switch::Off
            },
            feasibility_first,
            lp_req: base_lp_req,
            sb_grant: SbGrant {
                slice_cap_sub_ticks: Some(sb_slice_cap),
                frame_rem_sub_ticks: frame_rem,
            },
            cancel,
        };
        let sb_start_sub = frame.elapsed_sub_ticks();
        let (branch_pick, probe_solves) =
            pick_submip_branch(&branch_ctx, &mut pcosts, &mut reopt, &mut lp, &mut frame);
        lp_solves = lp_solves.saturating_add(probe_solves);
        if probe_solves > 0 {
            sb_work_used =
                sb_work_used.saturating_add(frame.elapsed_sub_ticks().saturating_sub(sb_start_sub));
        }

        let _ = lp.undo(lp_mark);

        let (branch_col, prune_down, prune_up) = match branch_pick {
            BranchPickDecision::PruneNode => continue,
            BranchPickDecision::Branch {
                col,
                x_val,
                prune_down,
                prune_up,
            } => (Some((col, x_val)), prune_down, prune_up),
            BranchPickDecision::None => (None, false, false),
        };

        let Some((col_idx, fl, ce, down_frac, up_frac)) = (match branch_col {
            Some((c, x_val)) => presolved_km.columns().get(c).map(|col_spec| {
                let cbox = node
                    .trail_state
                    .box_of(col_spec.id)
                    .unwrap_or(trail::ColBox {
                        lower: col_spec.lower,
                        upper: col_spec.upper,
                        integrality: col_spec.integrality,
                    });
                let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, x_val.floor());
                let ce = fl.saturating_add(1);
                let down_frac = (x_val - (fl as f64)).clamp(0.0, 1.0);
                let up_frac = ((ce as f64) - x_val).clamp(0.0, 1.0);
                (c, fl, ce, down_frac, up_frac)
            }),
            None if !lp_optimal => pick_unfixed_integer_fallback(
                &presolved_km,
                &sub_st,
                &node.trail_state,
                &sub_obj,
                &mut frame,
            ),
            None => None,
        }) else {
            continue;
        };
        let Some(col_spec) = presolved_km.columns().get(col_idx) else {
            continue;
        };
        let locks = sub_st.locks.get(col_spec.id);
        let col_cost = sub_obj.get(col_idx).copied().unwrap_or(0.0).abs() + 1.0;
        let prior = (col_cost / (f64::from(locks.up.min(locks.down)) + 1.0)).max(1e-3);
        let d_down = pcosts.expected_degradation(col_idx, domain::Side::Upper, down_frac, prior);
        let d_up = pcosts.expected_degradation(col_idx, domain::Side::Lower, up_frac, prior);
        let prefer_down = if prune_down && !prune_up {
            false
        } else if prune_up && !prune_down {
            true
        } else if feasibility_first {
            if locks.down < locks.up {
                true
            } else if locks.up < locks.down {
                false
            } else {
                down_frac <= up_frac
            }
        } else {
            match d_down.total_cmp(&d_up) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => down_frac <= up_frac,
            }
        };
        let branch_arms = if prefer_down {
            [
                (true, domain::Side::Upper, fl, down_frac, d_down),
                (false, domain::Side::Lower, ce, up_frac, d_up),
            ]
        } else {
            [
                (true, domain::Side::Lower, ce, up_frac, d_up),
                (false, domain::Side::Upper, fl, down_frac, d_down),
            ]
        };

        let (lb_clean, est_base) = if objective_approx.is_finite() {
            (objective_approx, objective_approx)
        } else {
            (f64::NEG_INFINITY, 0.0)
        };
        let allow_plunge = prune_down
            || prune_up
            || node.depth == 0
            || plunge_continues(&PlungeGap {
                child_lb: lb_clean,
                open_lb: open_bounds.min(),
                cutoff: best_cand
                    .is_some()
                    .then_some(lp_cutoff)
                    .flatten()
                    .map(|c| c as f64),
                best_first_sub_ticks: walk.best_first_sub_ticks,
                dive_sub_ticks: walk.dive_sub_ticks,
            });
        let mut sibling_basis: Option<basis::BasisState> = None;
        for (is_pref, side, bound_v, br_frac, d_est) in branch_arms {
            if (side == domain::Side::Upper && prune_down)
                || (side == domain::Side::Lower && prune_up)
            {
                continue;
            }
            if !verify::in_endpoint_box_i64(col_spec.lower, col_spec.upper, bound_v) {
                continue;
            }
            let prop_mark = prop.mark();
            let mut child_trail = node.trail_state.clone();
            let lit = trail::Literal {
                column: col_spec.id,
                side,
                value: bound_v,
            };
            let propagated_ok = child_trail.push_decision(lit)
                != Ok(trail::TightenOutcome::Conflict)
                && matches!(
                    prop.propagate(&mut child_trail, &sub_st, level_id, None, frame.clock_mut()),
                    propagation::PropagateOutcome::Consistent { .. }
                );
            prop.rollback_to(prop_mark);
            if propagated_ok {
                let will_plunge = is_pref && allow_plunge && plunge_node.is_none();
                let child_basis = if will_plunge {
                    None
                } else {
                    if sibling_basis.is_none() && lp_optimal {
                        sibling_basis = Some(lp.capture_basis(basis::CaptureWeights::Include));
                    }
                    sibling_basis.clone()
                };
                let est = est_base + d_est;
                let child = SubNode {
                    trail_state: child_trail,
                    depth: node.depth.saturating_add(1),
                    frac_count: frac_int_count,
                    feasibility_first,
                    lower_bound: lb_clean,
                    estimate: if est.is_finite() { est } else { est_base },
                    seq: next_seq,
                    parent_branch: Some((col_idx, side, br_frac, lb_clean)),
                    basis: child_basis,
                };
                next_seq = next_seq.saturating_add(1);
                if will_plunge {
                    plunge_node = Some(child);
                } else {
                    frame.record(clock::CounterFamily::Scan, open_bounds.insert(&child));
                    open_heap.push(BestEstNode(child));
                }
            }
        }
    }

    let frame_expired = frame.is_expired();
    let root_infeasible = best_cand.is_none()
        && nodes_visited <= 1
        && plunge_node.is_none()
        && open_heap.is_empty()
        && !root_lp_error
        && !frame_expired
        && !clock::CancelToken::any_cancelled(cancel);
    let end_sub_ticks = frame.elapsed_sub_ticks();
    let _ = frame.finish();
    let reach = match root_lp_end_sub_ticks {
        Some(root_end) => SubMipReach::RootSolved {
            after_root_sub_ticks: end_sub_ticks.saturating_sub(root_end),
            to_first_leaf_sub_ticks: first_leaf_sub_ticks.map(|t| t.saturating_sub(root_end)),
            expired: frame_expired,
        },
        None if frame_expired => SubMipReach::ExpiredBeforeRoot,
        None => SubMipReach::NotRun,
    };

    Ok(SubMipOutcome {
        candidate: best_cand,
        lp_solves,
        presolve_infeasible: root_infeasible,
        reach,
    })
}

fn adapt_warm_basis_onto_sub_lp(
    presolved_km: &model::Model,
    proj: &ProjectedSubModel,
    sub_postsolve: &postsolve::Postsolve,
    warm: WarmBasisHint<'_>,
    lp: &mut session::LpSession,
    frame: &mut clock::ClockFrame<'_>,
) {
    let sub_lowered = lp.lowered();
    let smodel = &sub_lowered.simplex_model;
    let Ok(ncols) = usize::try_from(smodel.columns()) else {
        return;
    };
    let Ok(nrows) = usize::try_from(smodel.rows()) else {
        return;
    };
    if ncols == 0 || nrows == 0 {
        return;
    }

    let total = ncols.saturating_add(nrows);
    let mut statuses = vec![simplex_snapshot::Status::Basic; total];
    let mut default_col = vec![simplex_snapshot::Status::Lower; ncols];
    let mut fixed_col = vec![false; ncols];
    // Three dense status tables.
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(total.saturating_add(ncols.saturating_mul(2))).unwrap_or(u64::MAX),
    );

    let mut scan_ops = 0_u64;
    for (sc, col_spec) in presolved_km.columns().iter().enumerate() {
        scan_ops += 1;
        if scan_ops.is_multiple_of(64) {
            frame.record(clock::CounterFamily::Scan, 64);
            scan_ops = 0;
            if frame.is_expired() {
                return;
            }
        }
        let Some(&sid) = sub_lowered.col_map.get(sc) else {
            continue;
        };
        let lp_slot = usize::try_from(sid.get()).unwrap_or(usize::MAX);
        if lp_slot >= ncols {
            continue;
        }
        if let Some(f) = fixed_col.get_mut(lp_slot) {
            *f = matches!((col_spec.lower.finite(), col_spec.upper.finite()), (Some(l), Some(h)) if l == h);
        }
        let def_st = if col_spec.lower.finite().is_some() || col_spec.upper.finite().is_none() {
            simplex_snapshot::Status::Lower
        } else {
            simplex_snapshot::Status::Upper
        };
        if let Some(d) = default_col.get_mut(lp_slot) {
            *d = def_st;
        }

        let mapped_status = sub_postsolve
            .unmerged_original_column(col_spec.id)
            .and_then(|proj_col| proj.new_to_old.get(proj_col.slot()).copied())
            .and_then(|orig_slot| u32::try_from(orig_slot).ok())
            .and_then(|orig_u32| {
                let orig_id = problem::column::Id::new(orig_u32);
                if let Some(pl) = warm.parent_lowered {
                    warm.basis
                        .column_basis_status(pl, orig_id)
                        .map(|bs| match bs {
                            basis::BasisStatus::Basic => simplex_snapshot::Status::Basic,
                            basis::BasisStatus::Lower => simplex_snapshot::Status::Lower,
                            basis::BasisStatus::Upper => simplex_snapshot::Status::Upper,
                        })
                } else {
                    warm.basis.snapshot.column_status_at(orig_u32)
                }
            })
            .unwrap_or(def_st);

        if let Some(entry) = statuses.get_mut(lp_slot) {
            *entry = mapped_status;
        }
    }
    let rem_scan = scan_ops;
    if rem_scan > 0 {
        frame.record(clock::CounterFamily::Scan, rem_scan);
    }
    if frame.is_expired() {
        return;
    }

    let mut polish_ops = 0_u64;
    let basic_count = statuses
        .iter()
        .filter(|&&st| st == simplex_snapshot::Status::Basic)
        .count();

    if basic_count > nrows {
        let mut excess = basic_count.saturating_sub(nrows);
        for slot in 0..ncols {
            polish_ops += 1;
            if polish_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Polish, 4);
                polish_ops = 0;
                if frame.is_expired() {
                    return;
                }
            }
            if excess == 0 {
                break;
            }
            if fixed_col.get(slot).copied().unwrap_or(false)
                && let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_snapshot::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_snapshot::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for slot in 0..ncols {
            polish_ops += 1;
            if polish_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Polish, 4);
                polish_ops = 0;
                if frame.is_expired() {
                    return;
                }
            }
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_snapshot::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_snapshot::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for r_slot in 0..nrows {
            polish_ops += 1;
            if polish_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Polish, 4);
                polish_ops = 0;
                if frame.is_expired() {
                    return;
                }
            }
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
                && *entry == simplex_snapshot::Status::Basic
            {
                *entry = simplex_snapshot::Status::Lower;
                excess = excess.saturating_sub(1);
            }
        }
    } else if basic_count < nrows {
        let mut deficit = nrows.saturating_sub(basic_count);
        for entry in statuses.iter_mut().skip(ncols) {
            polish_ops += 1;
            if polish_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Polish, 4);
                polish_ops = 0;
                if frame.is_expired() {
                    return;
                }
            }
            if deficit == 0 {
                break;
            }
            if *entry != simplex_snapshot::Status::Basic {
                *entry = simplex_snapshot::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        for entry in statuses.iter_mut().take(ncols) {
            polish_ops += 1;
            if polish_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Polish, 4);
                polish_ops = 0;
                if frame.is_expired() {
                    return;
                }
            }
            if deficit == 0 {
                break;
            }
            if *entry != simplex_snapshot::Status::Basic {
                *entry = simplex_snapshot::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        let _ = basic_count;
    }
    let rem_polish = polish_ops.div_ceil(16);
    if rem_polish > 0 {
        frame.record(clock::CounterFamily::Polish, rem_polish);
    }

    if !frame.is_expired()
        && let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(smodel, &statuses)
    {
        let adapted = basis::BasisState::from_snapshot_only(snap);
        let _ = lp.load_basis(&adapted);
    }
}

fn continuous_f64_to_rational(
    lower: domain::Endpoint,
    upper: domain::Endpoint,
    rx: f64,
) -> number::Rational {
    let mut val = if rx.is_finite() { rx } else { 0.0 };
    if let Some(hi) = upper.finite() {
        val = val.min(hi as f64);
    }
    if let Some(lo) = lower.finite() {
        val = val.max(lo as f64);
    }
    let mut rat = BigRational::from_float(val)
        .map(number::Rational::from_big)
        .unwrap_or_else(number::Rational::zero);
    if let Some(lo) = lower.finite() {
        let lo_r = number::Rational::from(lo);
        if rat < lo_r {
            rat = lo_r;
        }
    }
    if let Some(hi) = upper.finite() {
        let hi_r = number::Rational::from(hi);
        if rat > hi_r {
            rat = hi_r;
        }
    }

    rat
}

fn uncrush_presolved_sub_rats(
    proj: &ProjectedSubModel,
    presolved_km: &model::Model,
    sub_postsolve: &postsolve::Postsolve,
    sub_trail: &trail::Trail,
    sub_vals: &[i64],
    sub_primal: &[f64],
) -> Option<Vec<number::Rational>> {
    let any_continuous = verify::has_continuous_columns(presolved_km) || proj.has_continuous;
    if !any_continuous
        && let Ok(pt) = sub_postsolve.try_uncrush(&space::Point::new(sub_vals.to_vec()))
    {
        return Some(
            pt.values()
                .iter()
                .copied()
                .map(number::Rational::from)
                .collect(),
        );
    }

    let sub_rats: Vec<number::Rational> = presolved_km
        .columns()
        .iter()
        .enumerate()
        .map(|(sc, cs)| {
            if cs.integrality == problem::column::Integrality::Integer {
                number::Rational::from(sub_vals.get(sc).copied().unwrap_or(0))
            } else {
                let cbox = sub_trail.box_of(cs.id).unwrap_or(trail::ColBox {
                    lower: cs.lower,
                    upper: cs.upper,
                    integrality: cs.integrality,
                });
                let rx = sub_primal.get(sc).copied().unwrap_or(0.0);
                continuous_f64_to_rational(cbox.lower, cbox.upper, rx)
            }
        })
        .collect();

    sub_postsolve.uncrush_rational(&sub_rats).ok()
}

fn accepts_active_cutoff(
    orig_km: &model::Model,
    spec: &SubMipSpec,
    values: &[number::Rational],
) -> bool {
    let Some(ref cutoff) = spec.cutoff_objective_upper else {
        return true;
    };
    let cand_active_obj = verify::evaluate_level_objective_exact(orig_km, spec.active_slot, values);
    let is_last_level = orig_km
        .levels()
        .get(spec.active_slot)
        .is_some_and(|lvl| lvl.position == problem::objective::Position::Last);
    if is_last_level {
        cand_active_obj < *cutoff
    } else {
        cand_active_obj <= *cutoff
    }
}

fn evaluate_override_objective(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    proj_rats: &[number::Rational],
    cand_values: &[number::Rational],
    ovr: &[(problem::column::Id, i64)],
) -> number::Rational {
    let mut acc = BigRational::zero();
    for &(col, coeff) in ovr {
        if coeff == 0 {
            continue;
        }
        let val_opt = if col.slot() < orig_km.num_cols() {
            cand_values.get(col.slot())
        } else {
            proj.new_to_old
                .iter()
                .position(|&oc| oc == col.slot())
                .and_then(|pc| proj_rats.get(pc))
        };
        if let Some(v) = val_opt {
            acc += v.to_big_rational() * BigInt::from(coeff);
        }
    }

    number::Rational::from_big(acc)
}

fn map_proj_to_orig_and_verify(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    proj_rats: &[number::Rational],
    spec: &SubMipSpec,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<
    (
        Option<heur::PrimalCandidate>,
        Option<number::Rational>,
        bool,
    ),
    heur::HeurError,
> {
    let ncols = orig_km.num_cols();
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(3).div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut orig_rats = vec![number::Rational::zero(); ncols];
    for (old_c, slot_ref) in orig_rats.iter_mut().enumerate() {
        if let Some(fv) = proj.fixed_dense.get(old_c).copied().flatten() {
            *slot_ref = number::Rational::from(fv);
        }
    }
    for (sub_c, &old_c) in proj.new_to_old.iter().enumerate() {
        if let (Some(slot_ref), Some(r)) = (orig_rats.get_mut(old_c), proj_rats.get(sub_c)) {
            *slot_ref = r.clone();
        }
    }

    let mut orig_vals = vec![0_i64; ncols];
    let mut all_ints_exact = true;
    for (c, (cs, r)) in orig_km.columns().iter().zip(orig_rats.iter()).enumerate() {
        if cs.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let val = if let Some(iv) = r.as_i128().and_then(|v| i64::try_from(v).ok()) {
            if !verify::in_endpoint_box_i64(cs.lower, cs.upper, iv) {
                all_ints_exact = false;
            }
            verify::clamp_i64_to_box(cs.lower, cs.upper, iv)
        } else {
            all_ints_exact = false;
            let f = verify::rational_to_f64(r).unwrap_or(0.0);
            verify::round_f64_in_box(cs.lower, cs.upper, f)
        };
        if let Some(slot_ref) = orig_vals.get_mut(c) {
            *slot_ref = val;
        }
    }

    if all_ints_exact
        && spec.override_objective.is_none()
        && verify::has_continuous_columns(orig_km)
    {
        let target = verify::CompletionTarget::new(spec.source, spec.rule, false, spec.active_slot);
        if let Some(cand) = verify::verify_rational_candidate_at(
            orig_km,
            None,
            orig_rats,
            target,
            frame.clock_mut(),
        )? && accepts_active_cutoff(orig_km, spec, &cand.values)
        {
            return Ok((Some(cand), None, false));
        }
    }

    let engine_before = frame.clock_mut().family_count(clock::CounterFamily::Engine);
    let fact_before = frame
        .clock_mut()
        .family_count(clock::CounterFamily::Factorisation);
    let cand_opt = verify::complete_and_verify_target(
        orig_km,
        &orig_vals,
        lp_policy,
        verify::CompletionTarget::new(spec.source, spec.rule, false, spec.active_slot),
        cancel,
        frame.clock_mut(),
    )?;
    let solved_lp = frame.clock_mut().family_count(clock::CounterFamily::Engine) > engine_before
        || frame
            .clock_mut()
            .family_count(clock::CounterFamily::Factorisation)
            > fact_before;

    let Some(cand) = cand_opt else {
        return Ok((None, None, solved_lp));
    };
    if !accepts_active_cutoff(orig_km, spec, &cand.values) {
        return Ok((None, None, solved_lp));
    }

    let ovr_obj = spec
        .override_objective
        .as_ref()
        .map(|ovr| evaluate_override_objective(orig_km, proj, proj_rats, &cand.values, ovr));

    Ok((Some(cand), ovr_obj, solved_lp))
}

fn try_recover_presolve_solved_candidate(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    sub_postsolve: &postsolve::Postsolve,
    spec: &SubMipSpec,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<(Option<heur::PrimalCandidate>, bool), heur::HeurError> {
    let proj_rats: Vec<number::Rational> = if !proj.has_continuous
        && let Ok(pt) = sub_postsolve.try_uncrush(&space::Point::new(Vec::new()))
    {
        pt.values()
            .iter()
            .copied()
            .map(number::Rational::from)
            .collect()
    } else if let Ok(rats) = sub_postsolve.uncrush_rational(&[]) {
        rats
    } else {
        return Ok((None, false));
    };

    let (cand, _ovr_obj, solved_lp) =
        map_proj_to_orig_and_verify(orig_km, proj, &proj_rats, spec, lp_policy, cancel, frame)?;

    Ok((cand, solved_lp))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeafFractionalMode {
    IntegralOnly,
    AllowFractional,
}

struct LeafRecoveryContext<'a> {
    orig_km: &'a model::Model,
    proj: &'a ProjectedSubModel,
    presolved_km: &'a model::Model,
    sub_postsolve: &'a postsolve::Postsolve,
    spec: &'a SubMipSpec,
    sub_trail: &'a trail::Trail,
    sub_primal: &'a [f64],
    sub_obj_i64: &'a [i64],
    lp_policy: &'a policy::LpBridgePolicy,
    fractional_mode: LeafFractionalMode,
    cancel: Option<&'a clock::CancelToken>,
}

fn count_fractional_integers(
    km: &model::Model,
    primal: &[f64],
    frame: &mut clock::ClockFrame<'_>,
) -> (usize, usize) {
    let mut num_int = 0_usize;
    let mut frac_int = 0_usize;
    let mut scan_ops = 0_u64;
    for (sc, cs) in km.columns().iter().enumerate() {
        scan_ops += 1;
        if scan_ops.is_multiple_of(64) {
            frame.record(clock::CounterFamily::Scan, 64);
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if cs.integrality != problem::column::Integrality::Integer {
            continue;
        }
        num_int = num_int.saturating_add(1);
        let rx = primal.get(sc).copied().unwrap_or(0.0);
        if !rx.is_finite() || (rx - rx.round()).abs() > 1e-6 {
            frac_int = frac_int.saturating_add(1);
        }
    }
    let rem = scan_ops;
    if rem > 0 {
        frame.record(clock::CounterFamily::Scan, rem);
    }

    (num_int, frac_int)
}

fn submip_presolve_cap_sub_ticks(submip_work_cap_sub_ticks: u64, nnz: usize) -> u64 {
    let nnz_wu = u64::try_from(nnz.max(1))
        .unwrap_or(u64::MAX)
        .saturating_mul(8)
        .clamp(32_768, 524_288);
    let nnz_cap = clock::DetClock::work_units_to_sub_ticks(nnz_wu);
    let budget_cap = submip_work_cap_sub_ticks / 4;

    nnz_cap.min(budget_cap)
}

fn try_node_leaf_candidate(
    ctx: &LeafRecoveryContext<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<
    (
        Option<heur::PrimalCandidate>,
        Option<number::Rational>,
        bool,
    ),
    heur::HeurError,
> {
    let (_, frac_int_count) = count_fractional_integers(ctx.presolved_km, ctx.sub_primal, frame);
    let all_near_integral = frac_int_count == 0;
    if !all_near_integral && ctx.fractional_mode == LeafFractionalMode::IntegralOnly {
        return Ok((None, None, false));
    }

    // One op per column for the continuous-column test and the value collect.
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ctx.presolved_km.num_cols().max(1)).unwrap_or(u64::MAX),
    );
    let has_continuous = verify::has_continuous_columns(ctx.presolved_km);
    let mut sub_vals: Vec<i64> = ctx
        .presolved_km
        .columns()
        .iter()
        .enumerate()
        .map(|(sc, cs)| {
            if cs.integrality == problem::column::Integrality::Integer {
                let cbox = ctx.sub_trail.box_of(cs.id).unwrap_or(trail::ColBox {
                    lower: cs.lower,
                    upper: cs.upper,
                    integrality: cs.integrality,
                });
                let rx = ctx.sub_primal.get(sc).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            } else {
                0
            }
        })
        .collect();

    if !all_near_integral {
        let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
            ctx.presolved_km,
            &sub_vals,
            frame,
        ) else {
            return Ok((None, None, false));
        };
        if !inc.is_all_satisfied() {
            let _ = interval_sweep::sweep_in_place(
                ctx.presolved_km,
                ctx.sub_trail.boxes(),
                &mut sub_vals,
                &mut inc,
                ctx.sub_obj_i64,
                1,
                frame,
            );
            if !has_continuous && !inc.is_all_satisfied() {
                return Ok((None, None, false));
            }
        }
        if !verify::pure_integer_rows_satisfied(ctx.presolved_km, &sub_vals, frame.clock_mut()) {
            return Ok((None, None, false));
        }
    } else if !verify::pure_integer_rows_satisfied(ctx.presolved_km, &sub_vals, frame.clock_mut()) {
        if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
            ctx.presolved_km,
            &sub_vals,
            frame,
        ) && !inc.is_all_satisfied()
        {
            let _ = interval_sweep::sweep_in_place(
                ctx.presolved_km,
                ctx.sub_trail.boxes(),
                &mut sub_vals,
                &mut inc,
                ctx.sub_obj_i64,
                1,
                frame,
            );
        }
        if !verify::pure_integer_rows_satisfied(ctx.presolved_km, &sub_vals, frame.clock_mut()) {
            return Ok((None, None, false));
        }
    }

    let Some(proj_rats) = uncrush_presolved_sub_rats(
        ctx.proj,
        ctx.presolved_km,
        ctx.sub_postsolve,
        ctx.sub_trail,
        &sub_vals,
        ctx.sub_primal,
    ) else {
        return Ok((None, None, false));
    };

    map_proj_to_orig_and_verify(
        ctx.orig_km,
        ctx.proj,
        &proj_rats,
        ctx.spec,
        ctx.lp_policy,
        ctx.cancel,
        frame,
    )
}

struct BranchPickContext<'a> {
    sub_km: &'a model::Model,
    sub_st: &'a structure::Structure,
    sub_trail: &'a trail::Trail,
    primal: &'a [f64],
    sub_obj: &'a [f64],
    parent_lb: f64,
    strong_branching: policy::Switch,
    feasibility_first: bool,
    lp_req: session::LpRequest,
    sb_grant: SbGrant,
    cancel: Option<&'a clock::CancelToken>,
}

/// Work a node may spend on strong branching and what it must keep to finish a dive.
#[derive(Clone, Copy, Debug)]
struct SbGrant {
    /// Strong-branching share left for this node (`None`: unbounded).
    slice_cap_sub_ticks: Option<u64>,
    /// Sub-MIP frame work left.
    frame_rem_sub_ticks: u64,
}

/// Node work owed after a fractional leaf recovery before the next one: the node-LP cooldown
/// scaled by the fractional share, and at least the last recovery's own measured cost, since a
/// recovery may complete continuous columns on the full model at many times a sub-LP's cost.
fn fractional_recovery_cooldown_sub_ticks(
    base_cooldown_sub_ticks: u64,
    last_recovery_cost_sub_ticks: u64,
    frac_int_count: usize,
    num_int: usize,
) -> u64 {
    let frac_den = u64::try_from(num_int.max(1)).unwrap_or(1);
    let frac_num = u64::try_from(frac_int_count).unwrap_or(1);

    base_cooldown_sub_ticks
        .saturating_mul(frac_num)
        .div_ceil(frac_den)
        .max(base_cooldown_sub_ticks / 2)
        .max(last_recovery_cost_sub_ticks)
}

fn submip_sb_probe_budget(reopt: &ReoptCost, lp_req_work: policy::DetBudget) -> policy::DetBudget {
    policy::DetBudget::from_sub_ticks(reopt.probe_budget_sub_ticks()).min(lp_req_work)
}

/// Strong branching pays when the grant covers both arms of one candidate and the frame still
/// finishes a dive afterwards: one warm reoptimization per fractional integer.
fn sb_affordable(
    grant: SbGrant,
    probe_sub_ticks: u64,
    frac_count: usize,
    warm_sub_ticks: u64,
) -> bool {
    let both_arms = probe_sub_ticks.saturating_mul(2);
    let dive = u64::try_from(frac_count)
        .unwrap_or(u64::MAX)
        .saturating_mul(warm_sub_ticks);
    grant.slice_cap_sub_ticks.is_none_or(|cap| cap >= both_arms)
        && grant.frame_rem_sub_ticks >= both_arms.saturating_add(dive)
}

/// Result of one strong-branching arm probe.
#[derive(Clone, Copy, Debug)]
struct ArmProbe {
    gain: Option<f64>,
    infeasible: bool,
    solved: u64,
}

#[derive(Clone, Copy, Debug)]
enum BranchPickDecision {
    PruneNode,
    Branch {
        col: usize,
        x_val: f64,
        prune_down: bool,
        prune_up: bool,
    },
    None,
}

#[derive(Clone, Copy, Debug)]
struct BranchCandidateEntry {
    col: usize,
    x_val: f64,
    frac: f64,
    priority: f64,
    d_down_prior: f64,
    d_up_prior: f64,
}

fn probe_submip_arm(
    lp: &mut session::LpSession,
    hold: &session::LpHold,
    col_id: problem::column::Id,
    arm: (domain::Side, i64),
    (probe_req, reopt): (session::LpRequest, &mut ReoptCost),
    ctx: &BranchPickContext<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> ArmProbe {
    let (side, val) = arm;
    if let Some(lp_bounds) = lp.column_bounds(col_id) {
        let crosses = match side {
            domain::Side::Lower => val > lp_bounds.upper(),
            domain::Side::Upper => val < lp_bounds.lower(),
        };
        if crosses {
            return ArmProbe {
                gain: None,
                infeasible: true,
                solved: 0,
            };
        }
    }

    let _ = lp.resume(hold);
    let mark = lp.mark();
    let mut solved = 0_u64;
    let mut gain_opt: Option<f64> = None;
    let mut infeas = false;

    let probe_t0 = frame.elapsed_sub_ticks();
    if lp.tighten_column(col_id, side, val).is_err() {
        infeas = true;
    } else if let Ok(outcome) = lp.solve(
        probe_req,
        ctx.cancel.map(clock::CancelToken::as_atomic),
        frame.clock_mut(),
    ) {
        solved = 1;
        let hit_limit = matches!(
            outcome,
            session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Budget,
                ..
            }
        );
        reopt.observe_probe(
            frame.elapsed_sub_ticks().saturating_sub(probe_t0),
            probe_req.work.sub_ticks(),
            hit_limit,
        );
        match outcome {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => {
                if ctx.parent_lb.is_finite() && objective_approx.is_finite() {
                    gain_opt = Some((objective_approx - ctx.parent_lb).max(0.0));
                } else {
                    gain_opt = Some(0.0);
                }
            }
            session::LpOutcome::Infeasible { .. } | session::LpOutcome::Cutoff { .. } => {
                infeas = true;
            }
            session::LpOutcome::Unsolved { .. } => {}
        }
    }
    let _ = lp.undo(mark);

    ArmProbe {
        gain: gain_opt,
        infeasible: infeas,
        solved,
    }
}

fn update_best_sb(
    best_sb: &mut Option<(f64, usize, f64)>,
    prod_score: f64,
    col: usize,
    x_val: f64,
) {
    let take = best_sb.is_none_or(|(bs, bc, _)| {
        prod_score.total_cmp(&bs).is_gt() || (prod_score.total_cmp(&bs).is_eq() && col < bc)
    });
    if take {
        *best_sb = Some((prod_score, col, x_val));
    }
}

fn sb_score_improved(best_probe_score: Option<f64>, prod_score: f64) -> bool {
    best_probe_score.is_none_or(|prev| {
        if prev == 0.0 {
            prod_score > prev + 1e-15
        } else {
            prod_score > prev * (1.0 + 1e-6)
        }
    })
}

fn pick_submip_branch(
    ctx: &BranchPickContext<'_>,
    pcosts: &mut SubPseudocosts,
    reopt: &mut ReoptCost,
    lp: &mut session::LpSession,
    frame: &mut clock::ClockFrame<'_>,
) -> (BranchPickDecision, u64) {
    let mut ranked: Vec<BranchCandidateEntry> = Vec::new();
    let mut scan_ops = 0_u64;
    for (c, spec) in ctx.sub_km.columns().iter().enumerate() {
        scan_ops += 1;
        if scan_ops.is_multiple_of(64) {
            frame.record(clock::CounterFamily::Scan, 64);
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = ctx.sub_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let x = ctx.primal.get(c).copied().unwrap_or(0.0);
        let frac = (x - x.round()).abs();
        if frac <= 1e-6 {
            continue;
        }
        let locks = ctx.sub_st.locks.get(spec.id);
        let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, x.floor());
        let ce = fl.saturating_add(1);
        let down_frac = (x - (fl as f64)).clamp(0.0, 1.0);
        let up_frac = ((ce as f64) - x).clamp(0.0, 1.0);
        let (priority, d_down_prior, d_up_prior) = if ctx.feasibility_first {
            let lock_difficulty = f64::from(locks.up.min(locks.down))
                + 0.25 * f64::from(locks.up.max(locks.down))
                + 1.0;
            let frac_balance = (4.0 * down_frac * up_frac).max(1e-3);
            (-(lock_difficulty * frac_balance), down_frac, up_frac)
        } else {
            let obj_c = ctx.sub_obj.get(c).copied().unwrap_or(0.0).abs() + 1.0;
            let lock_score = f64::from(locks.up.min(locks.down)) + 1.0;
            let prior = (obj_c / lock_score).max(1e-3);
            let d_down_prior =
                pcosts.expected_degradation(c, domain::Side::Upper, down_frac, prior);
            let d_up_prior = pcosts.expected_degradation(c, domain::Side::Lower, up_frac, prior);
            (-(d_down_prior * d_up_prior), d_down_prior, d_up_prior)
        };
        ranked.push(BranchCandidateEntry {
            col: c,
            x_val: x,
            frac,
            priority,
            d_down_prior,
            d_up_prior,
        });
    }
    let rem_scan = scan_ops;
    if rem_scan > 0 {
        frame.record(clock::CounterFamily::Scan, rem_scan);
    }

    if ranked.is_empty() {
        return (BranchPickDecision::None, 0);
    }
    // One op per scored candidate plus `len * ceil(log2 len)` comparisons for the sort below.
    let ranked_len = u64::try_from(ranked.len()).unwrap_or(u64::MAX);
    frame.record(
        clock::CounterFamily::Scan,
        ranked_len.saturating_mul(
            1_u64.saturating_add(u64::from(usize::BITS - ranked.len().leading_zeros())),
        ),
    );

    let probe_work = submip_sb_probe_budget(reopt, ctx.lp_req.work);
    if ctx.strong_branching == policy::Switch::Off
        || ranked.len() == 1
        || frame.is_expired()
        || !sb_affordable(
            ctx.sb_grant,
            probe_work.sub_ticks(),
            ranked.len(),
            reopt.warm_sub_ticks(),
        )
    {
        ranked.sort_by(|a, b| {
            a.priority
                .total_cmp(&b.priority)
                .then_with(|| a.col.cmp(&b.col))
        });
        let pick = ranked.first().map_or(BranchPickDecision::None, |best| {
            BranchPickDecision::Branch {
                col: best.col,
                x_val: best.x_val,
                prune_down: false,
                prune_up: false,
            }
        });
        return (pick, 0);
    }

    // Pseudocost-ordered strong branching continuously metered by a DetClock probe sub-frame.
    ranked.sort_by(|a, b| {
        a.priority
            .total_cmp(&b.priority)
            .then_with(|| b.frac.total_cmp(&a.frac))
            .then_with(|| a.col.cmp(&b.col))
    });

    // Score reliable candidates from observed pseudocosts; skip probing entirely when none are unreliable.
    frame.record(clock::CounterFamily::Scan, ranked_len);
    let mut has_unreliable = false;
    let mut best_sb: Option<(f64, usize, f64)> = None;
    for cand in &ranked {
        if pcosts.is_reliable(cand.col, SUBMIP_SB_RELIABILITY_OBS) {
            let prod_score = cand.d_down_prior.max(1e-3) * cand.d_up_prior.max(1e-3);
            update_best_sb(&mut best_sb, prod_score, cand.col, cand.x_val);
        } else {
            has_unreliable = true;
        }
    }
    if !has_unreliable && let Some((_, col, x_val)) = best_sb {
        return (
            BranchPickDecision::Branch {
                col,
                x_val,
                prune_down: false,
                prune_up: false,
            },
            0,
        );
    }

    let probe_req = ctx.lp_req.with_budget(ctx.lp_req.pivots, probe_work);
    let sb_sub_cap = ctx
        .sb_grant
        .slice_cap_sub_ticks
        .unwrap_or(ctx.sb_grant.frame_rem_sub_ticks)
        .max(1);

    let hold = lp.hold();
    let mut sb_frame = frame.push_frame_sub_ticks(sb_sub_cap);
    let mut probe_solves = 0_u64;
    let mut probes_done = 0_usize;
    let mut fails = 0_usize;
    let mut best_probe_score: Option<f64> = None;
    let mut best_forced: Option<(f64, usize, f64, bool, bool)> = None;

    for cand in &ranked {
        if pcosts.is_reliable(cand.col, SUBMIP_SB_RELIABILITY_OBS) {
            continue;
        }
        if probes_done >= SUBMIP_SB_MAX_PROBES
            || fails >= SUBMIP_SB_LOOKAHEAD
            || sb_frame.is_expired()
            || clock::CancelToken::any_cancelled(ctx.cancel)
        {
            break;
        }
        let Some(col_spec) = ctx.sub_km.columns().get(cand.col) else {
            continue;
        };
        probes_done = probes_done.saturating_add(1);
        let cbox = ctx.sub_trail.box_of(col_spec.id).unwrap_or(trail::ColBox {
            lower: col_spec.lower,
            upper: col_spec.upper,
            integrality: col_spec.integrality,
        });
        let fl = verify::round_f64_in_box(cbox.lower, cbox.upper, cand.x_val.floor());
        let ce = fl.saturating_add(1);
        let down_frac = (cand.x_val - (fl as f64)).clamp(0.0, 1.0);
        let up_frac = ((ce as f64) - cand.x_val).clamp(0.0, 1.0);

        let (down_gain, down_infeas) = if verify::in_endpoint_box_i64(cbox.lower, cbox.upper, fl) {
            let probe = probe_submip_arm(
                lp,
                &hold,
                col_spec.id,
                (domain::Side::Upper, fl),
                (probe_req, &mut *reopt),
                ctx,
                &mut sb_frame,
            );
            probe_solves = probe_solves.saturating_add(probe.solved);
            if let Some(gain) = probe.gain {
                pcosts.observe(cand.col, domain::Side::Upper, down_frac, gain);
            }
            (probe.gain, probe.infeasible)
        } else {
            (None, true)
        };

        let (up_gain, up_infeas) = if verify::in_endpoint_box_i64(cbox.lower, cbox.upper, ce) {
            let probe = probe_submip_arm(
                lp,
                &hold,
                col_spec.id,
                (domain::Side::Lower, ce),
                (probe_req, &mut *reopt),
                ctx,
                &mut sb_frame,
            );
            probe_solves = probe_solves.saturating_add(probe.solved);
            if let Some(gain) = probe.gain {
                pcosts.observe(cand.col, domain::Side::Lower, up_frac, gain);
            }
            (probe.gain, probe.infeasible)
        } else {
            (None, true)
        };

        if down_infeas && up_infeas {
            let _ = lp.resume(&hold);
            let _ = sb_frame.finish();
            return (BranchPickDecision::PruneNode, probe_solves);
        }

        if down_infeas || up_infeas {
            let surv_gain = if down_infeas {
                up_gain.unwrap_or(cand.d_up_prior)
            } else {
                down_gain.unwrap_or(cand.d_down_prior)
            };
            let take = best_forced.is_none_or(|(bg, bc, ..)| {
                surv_gain.total_cmp(&bg).is_gt()
                    || (surv_gain.total_cmp(&bg).is_eq() && cand.col < bc)
            });
            if take {
                best_forced = Some((surv_gain, cand.col, cand.x_val, down_infeas, up_infeas));
                fails = 0;
            } else {
                fails = fails.saturating_add(1);
            }
            continue;
        }

        let both_unsolved = down_gain.is_none() && up_gain.is_none();
        let dg = down_gain.unwrap_or(cand.d_down_prior).max(1e-3);
        let ug = up_gain.unwrap_or(cand.d_up_prior).max(1e-3);
        let prod_score = dg * ug;
        update_best_sb(&mut best_sb, prod_score, cand.col, cand.x_val);
        if both_unsolved {
            fails = fails.saturating_add(1);
        } else if sb_score_improved(best_probe_score, prod_score) {
            best_probe_score = Some(prod_score);
            fails = 0;
        } else {
            fails = fails.saturating_add(1);
        }
    }

    let _ = sb_frame.finish();
    let _ = lp.resume(&hold);

    if let Some((_, col, x_val, prune_down, prune_up)) = best_forced {
        return (
            BranchPickDecision::Branch {
                col,
                x_val,
                prune_down,
                prune_up,
            },
            probe_solves,
        );
    }

    if let Some((_, col, x_val)) = best_sb {
        return (
            BranchPickDecision::Branch {
                col,
                x_val,
                prune_down: false,
                prune_up: false,
            },
            probe_solves,
        );
    }

    ranked.sort_by(|a, b| {
        a.priority
            .total_cmp(&b.priority)
            .then_with(|| a.col.cmp(&b.col))
    });
    let fallback = ranked.first().map_or(BranchPickDecision::None, |best| {
        BranchPickDecision::Branch {
            col: best.col,
            x_val: best.x_val,
            prune_down: false,
            prune_up: false,
        }
    });

    (fallback, probe_solves)
}

fn compute_sub_lp_cutoff(
    orig_km: &model::Model,
    proj: &ProjectedSubModel,
    presolved_km: &model::Model,
    spec: &SubMipSpec,
    incumbent_upper: Option<&number::Rational>,
) -> Option<i64> {
    let presolved_lvl = presolved_km.levels().first()?;
    if presolved_km.level_terms(0).is_empty() {
        return None;
    }
    let (cutoff_upper, orig_offset, fixed_contrib, require_strict_int) = if let Some(ref ovr) =
        spec.override_objective
    {
        let ovr_upper = incumbent_upper?;
        let mut fixed_c: i128 = 0;
        for &(col, coeff) in ovr {
            if let Some(fv) = proj.fixed_dense.get(col.slot()).copied().flatten() {
                fixed_c = fixed_c.checked_add(i128::from(coeff).checked_mul(i128::from(fv))?)?;
            }
        }
        (ovr_upper, 0_i128, fixed_c, false)
    } else {
        let orig_lvl = orig_km.levels().get(spec.active_slot)?;
        let upper = match (spec.cutoff_objective_upper.as_ref(), incumbent_upper) {
            (Some(a), Some(b)) => {
                if a <= b {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        let orig_terms = orig_km.level_terms(spec.active_slot);
        let strict_int = orig_lvl.position == problem::objective::Position::Last
            && orig_terms.iter().all(|t| {
                orig_km
                    .columns()
                    .get(t.column.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
            });
        let mut fixed_c: i128 = 0;
        for term in orig_terms {
            if let Some(fv) = proj.fixed_dense.get(term.column.slot()).copied().flatten() {
                fixed_c =
                    fixed_c.checked_add(i128::from(term.coeff).checked_mul(i128::from(fv))?)?;
            }
        }
        (upper, orig_lvl.offset, fixed_c, strict_int)
    };
    let total_offset = orig_offset
        .checked_add(fixed_contrib)?
        .checked_add(presolved_lvl.offset)?;
    let shifted = cutoff_upper.clone() - number::Rational::from(total_offset);
    let ceil_i128 = if let Some(whole) = shifted.as_i128() {
        whole
    } else {
        i128::try_from(&shifted.ceil_bigint()).ok()?
    };
    let bound_i128 = if require_strict_int {
        ceil_i128.checked_sub(1)?
    } else {
        ceil_i128
    };

    i64::try_from(bound_i128).ok()
}

fn box_center_f64(cbox: &trail::ColBox) -> f64 {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => 0.5 * (lo as f64) + 0.5 * (hi as f64),
        (Some(lo), None) => (lo as f64).max(0.0),
        (None, Some(hi)) => (hi as f64).min(0.0),
        (None, None) => 0.0,
    }
}

fn fallback_center_primal(
    km: &model::Model,
    sub_trail: &trail::Trail,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; km.num_cols()];
    let mut scan_ops = 0_u64;
    for (slot, cs) in km.columns().iter().enumerate() {
        scan_ops += 1;
        if scan_ops.is_multiple_of(64) {
            frame.record(clock::CounterFamily::Scan, 64);
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        let cbox = sub_trail.box_of(cs.id).unwrap_or(trail::ColBox {
            lower: cs.lower,
            upper: cs.upper,
            integrality: cs.integrality,
        });
        if let Some(dst) = out.get_mut(slot) {
            *dst = box_center_f64(&cbox);
        }
    }
    let rem = scan_ops;
    if rem > 0 {
        frame.record(clock::CounterFamily::Scan, rem);
    }

    out
}

fn pick_unfixed_integer_fallback(
    sub_km: &model::Model,
    sub_st: &structure::Structure,
    sub_trail: &trail::Trail,
    sub_obj: &[f64],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(usize, i64, i64, f64, f64)> {
    let mut best: Option<(f64, usize, i64, i64)> = None;
    let mut scan_ops = 0_u64;
    for (c, spec) in sub_km.columns().iter().enumerate() {
        scan_ops += 1;
        if scan_ops.is_multiple_of(64) {
            frame.record(clock::CounterFamily::Scan, 64);
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = sub_trail.box_of(spec.id) else {
            continue;
        };
        let (fl, ce) = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(lo), Some(hi)) => {
                if lo >= hi {
                    continue;
                }
                let mid = lo.checked_add_unsigned(hi.abs_diff(lo) / 2).unwrap_or(lo);
                (mid, mid.saturating_add(1))
            }
            (Some(lo), None) => {
                let mid = lo.max(0);
                (mid, mid.saturating_add(1))
            }
            (None, Some(hi)) => {
                let mid = hi.min(0).saturating_sub(1);
                (mid, mid.saturating_add(1))
            }
            (None, None) => (0_i64, 1_i64),
        };
        let locks = sub_st.locks.get(spec.id);
        let obj_c = sub_obj.get(c).copied().unwrap_or(0.0).abs() + 1.0;
        let lock_score = f64::from(locks.up.min(locks.down)) + 1.0;
        let prior = (obj_c / lock_score).max(1e-3);
        if best.is_none_or(|(bp, bc, _, _)| {
            prior.total_cmp(&bp).is_gt() || (prior.total_cmp(&bp).is_eq() && c < bc)
        }) {
            best = Some((prior, c, fl, ce));
        }
    }
    let rem = scan_ops;
    if rem > 0 {
        frame.record(clock::CounterFamily::Scan, rem);
    }

    best.map(|(_, c, fl, ce)| (c, fl, ce, 0.5, 0.5))
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use milp_core::{clock, domain, problem};
    use milp_exact::number;

    use crate::kernel::{model, trail};
    use crate::{heur, policy};

    #[test]
    fn submip_solves_projected_binary_problem_with_extra_hamming_row() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64), (x2, 2_i64), (x3, 9_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let spec = super::SubMipSpec {
            fixed_integers: vec![(x0, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(5_i64)),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let res = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok")
            .expect("candidate");
        assert!(res.objective <= number::Rational::from(5_i64));
    }

    #[test]
    fn linear_row_implied_redundancy_detects_always_satisfied_rows() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lower_dense = [
            milp_core::domain::Endpoint::Finite(0),
            milp_core::domain::Endpoint::Finite(0),
        ];
        let upper_dense = [
            milp_core::domain::Endpoint::Finite(1),
            milp_core::domain::Endpoint::Finite(1),
        ];
        let new_to_old = [0_usize, 1_usize];
        let sub0 = problem::column::Id::new(0);
        let sub1 = problem::column::Id::new(1);

        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &upper_dense,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(2),
            ),
            super::RowActivityStatus::Redundant,
        );
        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &upper_dense,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(1),
            ),
            super::RowActivityStatus::Active,
        );

        let tightened_upper = [
            milp_core::domain::Endpoint::Finite(0),
            milp_core::domain::Endpoint::Finite(1),
        ];
        assert_eq!(
            super::classify_linear_row(
                &lower_dense,
                &tightened_upper,
                &new_to_old,
                &[(sub0, 1), (sub1, 1)],
                domain::Range::AtMost(1),
            ),
            super::RowActivityStatus::Redundant,
        );

        let open_lower = [
            milp_core::domain::Endpoint::Finite(9),
            milp_core::domain::Endpoint::Finite(0),
        ];
        let open_upper = [
            milp_core::domain::Endpoint::Free,
            milp_core::domain::Endpoint::Finite(1),
        ];
        assert_eq!(
            super::classify_linear_row(
                &open_lower,
                &open_upper,
                &new_to_old,
                &[(sub0, 10), (sub1, 1)],
                domain::Range::Equal(0),
            ),
            super::RowActivityStatus::Infeasible,
        );
        let _ = km;
    }

    /// Before a sub-incumbent the dive always continues; after one, the child bound must sit in
    /// the measured best-first work share of the gap above the best open bound, which narrows
    /// continuously as the dive outspends best-first search and resets with a heap pop.
    #[test]
    fn plunge_dives_to_a_leaf_then_narrows_by_measured_work_share() {
        let gap =
            |child_lb: f64, cutoff: Option<f64>, best_first: u64, dive: u64| super::PlungeGap {
                child_lb,
                open_lb: Some(0.0),
                cutoff,
                best_first_sub_ticks: best_first,
                dive_sub_ticks: dive,
            };
        for depth_work in [0_u64, 15, 16, 17, 1 << 20] {
            assert!(super::plunge_continues(&gap(1e9, None, 1, depth_work)));
        }
        assert!(super::plunge_continues(&super::PlungeGap {
            open_lb: None,
            ..gap(50.0, Some(100.0), 0, 1_000)
        }));
        // Band = rho * gap with rho = bf / (bf + dive + 1): the child at 40% of the gap plunges
        // while the dive is cheap and stops once it has spent more than best-first search.
        assert!(super::plunge_continues(&gap(40.0, Some(100.0), 1_000, 0)));
        assert!(super::plunge_continues(&gap(
            40.0,
            Some(100.0),
            1_000,
            1_000
        )));
        assert!(!super::plunge_continues(&gap(
            40.0,
            Some(100.0),
            1_000,
            1_600
        )));
        assert!(super::plunge_continues(&gap(0.0, Some(100.0), 0, 1 << 30)));
        let mut prev = true;
        for dive in (0..=8).map(|k| 250_u64 * k) {
            let now = super::plunge_continues(&gap(40.0, Some(100.0), 1_000, dive));
            assert!(prev || !now, "the band only narrows as the dive grows");
            prev = now;
        }

        let mut walk = super::WalkWork::default();
        walk.begin(super::WalkKind::BestFirst);
        walk.settle(100);
        walk.begin(super::WalkKind::Dive);
        walk.settle(400);
        assert_eq!((walk.best_first_sub_ticks, walk.dive_sub_ticks), (100, 300));
        walk.begin(super::WalkKind::BestFirst);
        walk.settle(450);
        assert_eq!((walk.best_first_sub_ticks, walk.dive_sub_ticks), (150, 0));
    }

    /// Odd-cycle covers of length `2D + 1` (optimum `D + 1`) need dives on both sides of the
    /// former 16-level restart; every rung finds the optimum and repeats bit-identically.
    #[test]
    fn submip_finds_odd_cycle_optimum_across_depth_ladder() {
        for d in [8_usize, 15, 16, 17, 32, 64] {
            let n = 2 * d + 1;
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
            for (i, &u) in cols.iter().enumerate() {
                let Some(&v) = cols.get((i + 1) % n) else {
                    continue;
                };
                b.add_linear(
                    [(u, 1_i64), (v, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("cover");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                cols.iter().map(|&c| (c, 1_i64)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let spec = super::SubMipSpec {
                fixed_integers: Vec::new(),
                tightened_bounds: Vec::new(),
                extra_rows: Vec::new(),
                override_objective: None,
                cutoff_objective_upper: None,
                source: heur::CandidateSource::Rens,
                rule: Some(heur::RuleFamily::Rens),
                active_slot: 0,
                stop_mode: super::SubMipStopMode::ContinueImproving,
            };
            let run = || {
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let out = super::run_submip_detailed(
                    &km,
                    &spec,
                    None,
                    &policy::HeurPolicy::default(),
                    &policy::LpBridgePolicy::default(),
                    None,
                    &mut clk,
                )
                .expect("ok");
                (
                    out.candidate.map(|c| c.objective),
                    out.reach,
                    clk.spent_sub_ticks(),
                )
            };
            let first = run();
            assert_eq!(
                first.0,
                Some(number::Rational::from(i64::try_from(d + 1).unwrap_or(0)))
            );
            assert!(matches!(
                first.1,
                super::SubMipReach::RootSolved {
                    to_first_leaf_sub_ticks: Some(_),
                    ..
                }
            ));
            assert_eq!(first, run(), "D = {d}");
        }
    }

    /// Strong branching turns on from measured reoptimization costs: across frame budgets and
    /// fractional counts it is affordable exactly when the slice holds both arms and the frame
    /// still finishes a dive, which a 32k WU sub-MIP with cheap warm LPs now satisfies.
    #[test]
    fn sb_affordability_follows_measured_reoptimization_cost_across_budget_ladder() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut reopt = super::ReoptCost::default();
        reopt.observe_node_lp(wu(2_000), true, false);
        for _ in 0..4 {
            reopt.observe_node_lp(wu(300), false, true);
        }
        reopt.observe_node_lp(wu(50_000), false, false);
        assert_eq!(reopt.warm_sub_ticks(), wu(300));
        let probe = reopt.probe_budget_sub_ticks();
        assert_eq!(probe, wu(600));
        for frac in [1_usize, 2, 3, 40] {
            let mut prev = false;
            for total in [4_096_u64, 16_384, 32_768, 131_072, 524_288].map(wu) {
                let grant = super::SbGrant {
                    slice_cap_sub_ticks: Some(total / 4),
                    frame_rem_sub_ticks: total,
                };
                let on = super::sb_affordable(grant, probe, frac, reopt.warm_sub_ticks());
                let expected = total / 4 >= 2 * probe
                    && total >= 2 * probe + wu(300) * u64::try_from(frac).unwrap_or(u64::MAX);
                assert_eq!(on, expected, "frac={frac} total={total}");
                assert!(on || !prev, "affordability never drops as the budget grows");
                prev = on;
                if total == wu(32_768) && frac <= 3 {
                    assert!(on);
                }
            }
        }
    }

    #[test]
    fn submip_presolves_indicator_and_solves_with_best_estimate() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let y = b.add_continuous(0_i64, 20_i64).expect("y");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_indicator(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(y, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ind");
        b.add_linear(
            [(y, 1_i64), (z, -4_i64), (x0, -2_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("link");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 5_i64), (x0, 3_i64), (x1, 1_i64), (y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let spec = super::SubMipSpec {
            fixed_integers: vec![(z, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            rule: Some(heur::RuleFamily::Rens),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let out = super::run_submip_detailed(&km, &spec, None, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok");
        let cand = out.candidate.expect("candidate");
        assert_eq!(cand.objective, number::Rational::from(1_i64));
    }

    #[test]
    fn submip_returns_none_when_fixed_and_tightened_bounds_leave_row_infeasible() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_binary().expect("z");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 10_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        // Fixing z = 0 and tightening x0 >= 9 leaves 10*x0 + x1 == 0 with activity [90, 101].
        let spec = super::SubMipSpec {
            fixed_integers: vec![(z, 0)],
            tightened_bounds: vec![(x0, domain::Side::Lower, 9)],
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };

        let mut frame = clk.push_frame(heur_pol.submip.submip_work_cap.as_cap());
        let built = super::build_sub_model(&km, &spec, &[], &mut frame).expect("build ok");
        let _ = frame.finish();
        assert!(built.is_none());

        let cand = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("infeasible submip should return Ok(None)");
        assert!(cand.is_none());
    }

    #[test]
    fn open_sub_lp_session_returns_none_on_unreachable_row_activity_range() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let base_prob = b.build().expect("base prob");
        // Emulate a presolve-emitted Problem whose tightened column bounds leave
        // 10*x0 + x1 == 0 with activity range [90, 101].
        let prob = problem::Problem::new(
            problem::column::Columns::new(vec![
                problem::column::Column::bounded(
                    9_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("tightened x0"),
                problem::column::Column::binary().expect("x1 binary"),
            ]),
            base_prob.constraints().clone(),
            base_prob.objectives().clone(),
            base_prob.tie().clone(),
            base_prob.priorities().clone(),
            base_prob.annotations().clone(),
        );
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();

        let opened = super::open_sub_lp_session(&km, lp_pol).expect("builder error handled");
        assert!(opened.is_none());
    }

    #[test]
    fn submip_returns_none_when_coupled_presolve_or_propagation_detects_infeasibility() {
        let mut b = problem::builder::Builder::new();
        let x0 = b
            .add_column(
                problem::column::Column::bounded(
                    0_i64,
                    10_i64,
                    problem::column::Integrality::Integer,
                )
                .expect("x0 col"),
            )
            .expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_binary().expect("z");
        let w = b.add_binary().expect("w");

        b.add_linear(
            [(x0, 10_i64), (x1, 1_i64), (z, -100_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq0");
        b.add_linear(
            [(x0, 1_i64), (w, -9_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("link");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64), (z, 10_i64), (w, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        // Each row is individually feasible in build_sub_model, but z = 0 and w = 1 force x0 >= 9
        // and 10*x0 + x1 == 0 -> [90, 101] cannot meet Equal(0).
        let spec = super::SubMipSpec {
            fixed_integers: vec![(z, 0), (w, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };

        let cand = super::run_submip(&km, &spec, &heur_pol, &lp_pol, None, &mut clk)
            .expect("coupled infeasible submip should return Ok(None)");
        assert!(cand.is_none());
    }

    #[test]
    fn fractional_recovery_cooldown_is_priced_by_its_own_measured_cost_across_ladder() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        for base in [wu(1), wu(96), wu(4_096), wu(282_000)] {
            for (frac, num_int) in [(1_usize, 19_usize), (7, 19), (19, 19), (305, 447)] {
                let lp_only = super::fractional_recovery_cooldown_sub_ticks(base, 0, frac, num_int);
                assert!(lp_only >= base / 2 && lp_only <= base);
                let mut prev = lp_only;
                for mult in [0_u64, 1, 2, 25, 1_000] {
                    let last = base.saturating_mul(mult);
                    let cd =
                        super::fractional_recovery_cooldown_sub_ticks(base, last, frac, num_int);
                    assert_eq!(cd, lp_only.max(last));
                    assert!(cd >= prev);
                    prev = cd;
                }
            }
        }
    }

    #[test]
    fn submip_presolve_budget_scales_with_nnz_and_recovers_bounded_fractional_leaves() {
        // Small nnz clamps at 32_768 WU on a generous 1_024-tick work_cap (work_cap / 4 = 262_144 WU).
        let cap_1024 = policy::DetBudget::from_ticks(1_024).sub_ticks();
        let small_nnz_cap = super::submip_presolve_cap_sub_ticks(cap_1024, 20);
        assert_eq!(
            small_nnz_cap,
            clock::DetClock::work_units_to_sub_ticks(32_768)
        );
        // Medium nnz scales at nnz * 8 WU within [32_768, 524_288] WU.
        let med_nnz_cap = super::submip_presolve_cap_sub_ticks(cap_1024, 5_000);
        assert_eq!(
            med_nnz_cap,
            clock::DetClock::work_units_to_sub_ticks(40_000)
        );
        // Large nnz on cap_64 clamps at cap_64 / 4 (< 160_000 WU), while cap_1024 hits 160_000 WU.
        let cap_64 = policy::DetBudget::from_ticks(64).sub_ticks();
        let med_cap = super::submip_presolve_cap_sub_ticks(cap_64, 20_000);
        assert_eq!(med_cap, cap_64 / 4);
        let large_nnz_cap = super::submip_presolve_cap_sub_ticks(cap_1024, 20_000);
        assert_eq!(
            large_nnz_cap,
            clock::DetClock::work_units_to_sub_ticks(160_000)
        );
        // Tiny work_cap (1 tick) clamps safely at cap / 4 without min > max panic.
        let tiny_cap_in = policy::DetBudget::from_ticks(1).sub_ticks();
        let tiny_cap = super::submip_presolve_cap_sub_ticks(tiny_cap_in, 5_000);
        assert_eq!(tiny_cap, tiny_cap_in / 4);
        // Generous work_cap + large nnz clamps at 524_288 WU.
        let huge_cap = super::submip_presolve_cap_sub_ticks(
            policy::DetBudget::from_ticks(10_000).sub_ticks(),
            100_000,
        );
        assert_eq!(huge_cap, clock::DetClock::work_units_to_sub_ticks(524_288));

        // Fractional sub-MIP node in IntegralOnly mode exits early without invoking LP completion,
        // while AllowFractional recovers a valid continuous completion cleanly.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 2_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let proj = super::ProjectedSubModel {
            sub_prob: prob.clone(),
            has_continuous: true,
            new_to_old: vec![0, 1],
            fixed_dense: vec![None, None],
        };
        let sub_trail = crate::kernel::trail::Trail::from_model(&km);
        let sub_post = crate::presolve::postsolve::Postsolve::identity();
        let lp_pol = policy::LpBridgePolicy::default();
        let spec = super::SubMipSpec {
            fixed_integers: Vec::new(),
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            rule: Some(heur::RuleFamily::Rens),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let sub_primal = [0.5_f64, 1.0_f64];
        let sub_obj_i64 = [1_i64, 1_i64];
        let integral_only_ctx = super::LeafRecoveryContext {
            orig_km: &km,
            proj: &proj,
            presolved_km: &km,
            sub_postsolve: &sub_post,
            spec: &spec,
            sub_trail: &sub_trail,
            sub_primal: &sub_primal,
            sub_obj_i64: &sub_obj_i64,
            lp_policy: &lp_pol,
            fractional_mode: super::LeafFractionalMode::IntegralOnly,
            cancel: None,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let (skipped, _, _) =
            super::try_node_leaf_candidate(&integral_only_ctx, &mut frame).expect("ok");
        let _ = frame.finish();
        assert!(skipped.is_none());
        assert_eq!(clk.family_count(clock::CounterFamily::Engine), 0);
        // One Scan op per presolved column swept for the leaf.
        assert_eq!(
            clk.family_count(clock::CounterFamily::Scan),
            u64::try_from(km.num_cols()).unwrap_or(u64::MAX)
        );

        let allow_frac_ctx = super::LeafRecoveryContext {
            fractional_mode: super::LeafFractionalMode::AllowFractional,
            ..integral_only_ctx
        };
        let mut frame2 = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let (recovered_opt, _, solved_lp) =
            super::try_node_leaf_candidate(&allow_frac_ctx, &mut frame2).expect("ok");
        let recovered = recovered_opt.expect("recovered fractional node candidate");
        let _ = frame2.finish();
        assert_eq!(recovered.objective, number::Rational::from(3_i64));
        assert!(solved_lp);
    }

    #[test]
    fn mixed_fractional_leaf_with_unsatisfied_indicator_payload_completes_via_lp() {
        // Indicator payload involves continuous z, so rounded z=0 violates indicator in
        // IncrementalRows while pure-integer rows hold and LP completion sets z=5.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_indicator(
            x0,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(z, 1_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ind");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 10_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let proj = super::ProjectedSubModel {
            sub_prob: prob.clone(),
            has_continuous: true,
            new_to_old: vec![0, 1, 2],
            fixed_dense: vec![None, None, None],
        };
        let sub_trail = crate::kernel::trail::Trail::from_model(&km);
        let sub_post = crate::presolve::postsolve::Postsolve::identity();
        let lp_pol = policy::LpBridgePolicy::default();
        let spec = super::SubMipSpec {
            fixed_integers: Vec::new(),
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            rule: Some(heur::RuleFamily::Rens),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let sub_primal = [0.6_f64, 0.0_f64, 0.0_f64];
        let sub_obj_i64 = [1_i64, 10_i64, 1_i64];
        let ctx = super::LeafRecoveryContext {
            orig_km: &km,
            proj: &proj,
            presolved_km: &km,
            sub_postsolve: &sub_post,
            spec: &spec,
            sub_trail: &sub_trail,
            sub_primal: &sub_primal,
            sub_obj_i64: &sub_obj_i64,
            lp_policy: &lp_pol,
            fractional_mode: super::LeafFractionalMode::AllowFractional,
            cancel: None,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let (cand_opt, _, solved_lp) =
            super::try_node_leaf_candidate(&ctx, &mut frame).expect("ok");
        let _ = frame.finish();
        let cand = cand_opt.expect("mixed fractional leaf must pass pure-int check and complete");
        assert!(solved_lp);
        assert_eq!(cand.objective, number::Rational::from(6_i64));
    }

    #[test]
    fn submip_pseudocosts_observe_and_guide_branch_scoring() {
        let mut pcosts = super::SubPseudocosts::new(2);
        pcosts.observe(0, domain::Side::Upper, 0.5, 4.0);
        pcosts.observe(0, domain::Side::Lower, 0.5, 6.0);
        let d_down = pcosts.expected_degradation(0, domain::Side::Upper, 0.5, 1.0);
        let d_up = pcosts.expected_degradation(0, domain::Side::Lower, 0.5, 1.0);
        assert!((d_down - 4.0).abs() < 1e-9);
        assert!((d_up - 6.0).abs() < 1e-9);
        let fallback = pcosts.expected_degradation(1, domain::Side::Upper, 0.5, 2.0);
        assert!((fallback - 1.0).abs() < 1e-9);
    }

    #[test]
    fn submip_cutoff_respects_offsets_and_recovers_when_root_lp_is_unsolved() {
        // 1. Verify `compute_sub_lp_cutoff` adjusts for orig offset, fixed columns, and
        //    presolved offset without truncating fractional continuous improvements.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 1_i64), (z, -2_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 5_i64), (z, 2_i64)],
            4_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");

        // Suppose x1 is fixed to 1 (+5) and orig offset is 4 -> fixed+orig = 9.
        // Cutoff 11 - 1/2 = 21/2 => shifted = 3/2 => ceil = 2 (never truncated to 1!).
        let mut p_sub = problem::builder::Builder::new();
        let sx0 = p_sub.add_binary().expect("sx0");
        let sz = p_sub.add_continuous(0_i64, 10_i64).expect("sz");
        p_sub
            .add_level(
                problem::objective::Sense::Minimize,
                [(sx0, 3_i64), (sz, 2_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("sobj");
        let sub_prob = p_sub.build().expect("sub_prob");
        let sub_km = model::Model::from_problem(&sub_prob).expect("sub_km");
        let proj = super::ProjectedSubModel {
            sub_prob,
            has_continuous: true,
            fixed_dense: vec![None, Some(1), None],
            new_to_old: vec![0, 2],
        };
        let cutoff_val = number::Rational::new(21_i128, 2_i128).expect("rational");
        let spec_cutoff = super::SubMipSpec {
            fixed_integers: vec![(x1, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(cutoff_val.clone()),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        assert_eq!(
            super::compute_sub_lp_cutoff(&km, &proj, &sub_km, &spec_cutoff, None),
            Some(2)
        );
        assert_eq!(
            super::compute_sub_lp_cutoff(
                &km,
                &proj,
                &sub_km,
                &spec_cutoff,
                Some(&number::Rational::from(10_i64)),
            ),
            Some(1)
        );
        let spec_override = super::SubMipSpec {
            override_objective: Some(vec![(x0, 1_i64)]),
            ..spec_cutoff
        };
        assert_eq!(
            super::compute_sub_lp_cutoff(&km, &proj, &sub_km, &spec_override, None),
            None
        );
        assert_eq!(
            super::compute_sub_lp_cutoff(
                &km,
                &proj,
                &sub_km,
                &spec_override,
                Some(&number::Rational::from(2_i64)),
            ),
            Some(2)
        );

        // 2. Force root LP to return `Unsolved` (`max_node_pivots = 1`) on a coupled binary
        //    problem and verify `run_submip_detailed` branches / recovers instead of returning None.
        let mut b2 = problem::builder::Builder::new();
        let y0 = b2.add_binary().expect("y0");
        let y1 = b2.add_binary().expect("y1");
        let y2 = b2.add_binary().expect("y2");
        let y3 = b2.add_binary().expect("y3");
        b2.add_linear(
            [(y0, 1_i64), (y1, 1_i64), (y2, 1_i64), (y3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b2.add_linear(
            [(y0, 2_i64), (y1, 3_i64), (y2, 1_i64), (y3, 1_i64)],
            problem::scalar::LinearRange::ge(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("knap");
        b2.add_level(
            problem::objective::Sense::Minimize,
            [(y0, 4_i64), (y1, 5_i64), (y2, 1_i64), (y3, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let p2 = b2.build().expect("p2");
        let km2 = model::Model::from_problem(&p2).expect("km2");
        let lp_pol = policy::LpBridgePolicy {
            pivot_floor: policy::PositiveCount::const_new(1),
            max_node_pivots: policy::PositiveCount::const_new(1),
            ..policy::LpBridgePolicy::default()
        };
        let heur_pol = policy::HeurPolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let spec2 = super::SubMipSpec {
            fixed_integers: vec![(y0, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(8_i64)),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let out =
            super::run_submip_detailed(&km2, &spec2, None, &heur_pol, &lp_pol, None, &mut clk)
                .expect("ok");
        let cand = out
            .candidate
            .expect("root Unsolved must fall back to recovery/branching");
        assert!(cand.objective < number::Rational::from(8_i64));
    }

    #[test]
    fn submip_cutoff_rejects_ties_on_single_last_level_and_allows_ties_on_multilevel() {
        let build_problem = |multi_level: bool| {
            let mut b = problem::builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            let x1 = b.add_binary().expect("x1");
            let x2 = b.add_binary().expect("x2");
            b.add_linear(
                [(x0, 1_i64), (x1, 1_i64), (x2, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("eq");
            b.add_level(
                problem::objective::Sense::Minimize,
                [(x0, 2_i64), (x1, 5_i64), (x2, 5_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("lvl0");
            if multi_level {
                b.add_level(
                    problem::objective::Sense::Minimize,
                    [(x0, 1_i64), (x1, 1_i64), (x2, 3_i64)],
                    0_i64,
                    problem::objective::HoldRule::Exact,
                )
                .expect("lvl1");
            }
            let prob = b.build().expect("prob");
            (model::Model::from_problem(&prob).expect("km"), x0)
        };

        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();

        let (km_single, x0_single) = build_problem(false);
        let spec_single = super::SubMipSpec {
            fixed_integers: vec![(x0_single, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(5_i64)),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let mut clk_single =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let res_single = super::run_submip(
            &km_single,
            &spec_single,
            &heur_pol,
            &lp_pol,
            None,
            &mut clk_single,
        )
        .expect("single ok");
        assert!(
            res_single.is_none(),
            "single-level Position::Last submip must reject equal-objective tie",
        );

        let (km_multi, x0_multi) = build_problem(true);
        let spec_multi = super::SubMipSpec {
            fixed_integers: vec![(x0_multi, 0)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(5_i64)),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let mut clk_multi =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let res_multi = super::run_submip(
            &km_multi,
            &spec_multi,
            &heur_pol,
            &lp_pol,
            None,
            &mut clk_multi,
        )
        .expect("multi ok")
        .expect("multi-level submip allows level-0 tie for lower levels");
        assert_eq!(res_multi.objective, number::Rational::from(5_i64));
    }

    #[test]
    fn submip_shallow_strong_branching_updates_pseudocosts_prunes_infeasible_arm_and_restores_lp() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        // x0 + x1 >= 1, z >= 5*x0, z <= 2 + 10*x1:
        // If x1 == 0, x0 >= 1 => 5 <= z <= 2 (infeasible!). So x1 <= 0 arm is LP-infeasible!
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(z, 1_i64), (x0, -5_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("lb_z");
        b.add_linear(
            [(z, 1_i64), (x1, -10_i64)],
            problem::scalar::LinearRange::le(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("ub_z");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 10_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = super::open_sub_lp_session(&km, lp_pol)
            .expect("lp ok")
            .expect("lp session");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(512));
        let lp_req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let root_out = lp.solve(lp_req, None, frame.clock_mut()).expect("solve ok");
        let crate::lp_bridge::session::LpOutcome::Optimal {
            objective_approx,
            primal,
            ..
        } = root_out
        else {
            panic!("expected Optimal root LP");
        };

        let st = crate::kernel::structure::Structure::extract_from_model(&km, frame.clock_mut());
        let sub_trail = crate::kernel::trail::Trail::from_model(&km);
        let sub_obj = [1.0_f64, 10.0_f64, 1.0_f64];
        let mut pcosts = super::SubPseudocosts::new(3);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        // Before any warm sample the probe budget is the sub-root LP cost (twice half of it).
        let mut reopt = super::ReoptCost::default();
        reopt.observe_node_lp(wu(80_000), true, false);
        assert_eq!(
            super::submip_sb_probe_budget(&reopt, lp_req.work),
            policy::DetBudget::from_sub_ticks(wu(80_000)).min(lp_req.work)
        );
        // Warm node LPs replace the seed, and a probe that hits its budget doubles it.
        reopt.observe_node_lp(wu(1_000), false, true);
        assert_eq!(reopt.probe_budget_sub_ticks(), wu(2_000));
        reopt.observe_probe(wu(2_000), wu(2_000), true);
        assert_eq!(reopt.probe_budget_sub_ticks(), wu(4_000));
        reopt.observe_probe(wu(600), wu(4_000), false);
        assert_eq!(reopt.probe_budget_sub_ticks(), wu(2_000));

        let gated_ctx = super::BranchPickContext {
            sub_km: &km,
            sub_st: &st,
            sub_trail: &sub_trail,
            primal: &primal,
            sub_obj: &sub_obj,
            parent_lb: objective_approx,
            strong_branching: policy::Switch::On,
            feasibility_first: false,
            lp_req,
            sb_grant: super::SbGrant {
                slice_cap_sub_ticks: Some(wu(3_000)),
                frame_rem_sub_ticks: wu(1_000_000),
            },
            cancel: None,
        };
        let (_, gated_probes) =
            super::pick_submip_branch(&gated_ctx, &mut pcosts, &mut reopt, &mut lp, &mut frame);
        assert_eq!(
            gated_probes, 0,
            "SB must skip probing when the grant cannot fit two arm probes"
        );
        let dive_gated_ctx = super::BranchPickContext {
            sb_grant: super::SbGrant {
                slice_cap_sub_ticks: None,
                frame_rem_sub_ticks: wu(4_000),
            },
            ..gated_ctx
        };
        let (_, dive_gated_probes) = super::pick_submip_branch(
            &dive_gated_ctx,
            &mut pcosts,
            &mut reopt,
            &mut lp,
            &mut frame,
        );
        assert_eq!(
            dive_gated_probes, 0,
            "SB must skip probing when the frame cannot finish a dive afterwards"
        );

        let ctx = super::BranchPickContext {
            sb_grant: super::SbGrant {
                slice_cap_sub_ticks: None,
                frame_rem_sub_ticks: wu(1_000_000),
            },
            ..gated_ctx
        };
        let (decision, probe_solves) =
            super::pick_submip_branch(&ctx, &mut pcosts, &mut reopt, &mut lp, &mut frame);
        let _ = frame.finish();

        assert!(probe_solves >= 2);
        match decision {
            super::BranchPickDecision::Branch {
                col,
                prune_down,
                prune_up,
                ..
            } => {
                // Either x1<=0 is pruned (col=1, prune_down=true) or x0>=1 is pruned (col=0, prune_up=true),
                // wait: at x0=1, x1=0.3 is LP feasible, whereas at x1=0, x0>=1 => infeasible!
                assert_eq!(col, 1);
                assert!(prune_down);
                assert!(!prune_up);
            }
            other => panic!("expected Branch with pruned down arm, got {other:?}"),
        }
        // Verify LP bounds were restored cleanly with zero leaks.
        assert_eq!(
            lp.column_bounds(x0).map(|b| (b.lower(), b.upper())),
            Some((0, 1))
        );
        assert_eq!(
            lp.column_bounds(x1).map(|b| (b.lower(), b.upper())),
            Some((0, 1))
        );
        assert!(
            pcosts
                .down_cnt
                .iter()
                .chain(pcosts.up_cnt.iter())
                .any(|&c| c > 0)
        );
    }

    #[test]
    fn submip_uncrush_preserves_continuous_fraction_and_recovers_presolve_solved() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(z, 2_i64), (x0, -2_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let spec = super::SubMipSpec {
            fixed_integers: vec![(x0, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            rule: Some(heur::RuleFamily::Rens),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let out = super::run_submip_detailed(&km, &spec, None, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok");
        let cand = out
            .candidate
            .expect("presolve-solved fractional continuous subproblem must recover");
        let expected_z = number::Rational::new(3_i128, 2_i128).expect("rational");
        let expected_obj = number::Rational::new(5_i128, 2_i128).expect("rational");
        assert_eq!(cand.values.get(z.slot()), Some(&expected_z));
        assert_eq!(cand.objective, expected_obj);
    }

    #[test]
    fn submip_respects_active_slot_and_stop_on_first_mode() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("lvl1");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let spec_stop_first = super::SubMipSpec {
            fixed_integers: Vec::new(),
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(5_i64)),
            source: heur::CandidateSource::LocalBranching,
            rule: Some(heur::RuleFamily::Proximity),
            active_slot: 1,
            stop_mode: super::SubMipStopMode::StopOnFirst,
        };
        let out = super::run_submip_detailed(
            &km,
            &spec_stop_first,
            None,
            &heur_pol,
            &lp_pol,
            None,
            &mut clk,
        )
        .expect("ok");
        let cand = out.candidate.expect("slot-1 candidate found");
        assert_eq!(
            cand.values.get(x0.slot()),
            Some(&number::Rational::from(0_i64))
        );
        assert_eq!(
            cand.values.get(x1.slot()),
            Some(&number::Rational::from(1_i64))
        );
        assert!(out.lp_solves <= 2);

        let spec_tight = super::SubMipSpec {
            cutoff_objective_upper: Some(number::Rational::from(3_i64)),
            ..spec_stop_first
        };
        let out_tight =
            super::run_submip_detailed(&km, &spec_tight, None, &heur_pol, &lp_pol, None, &mut clk)
                .expect("ok");
        assert!(
            out_tight.candidate.is_none(),
            "Position::Last active_slot=1 must strictly reject tie at cutoff=3"
        );
    }

    #[test]
    fn submip_marks_node1_lp_infeasible_for_retry() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let z1 = b.add_continuous(0_i64, 5_i64).expect("z1");
        let z2 = b.add_continuous(0_i64, 5_i64).expect("z2");
        let z3 = b.add_continuous(0_i64, 5_i64).expect("z3");

        b.add_linear(
            [(z1, 2_i64), (z2, 3_i64), (z3, 2_i64), (x0, -10_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lb_comb");
        b.add_linear(
            [(z1, 1_i64), (z2, 1_i64), (z3, 1_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ub_sum");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 1_i64),
                (x1, 1_i64),
                (x2, 1_i64),
                (z1, 1_i64),
                (z2, 1_i64),
                (z3, 1_i64),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let spec = super::SubMipSpec {
            fixed_integers: vec![(x0, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: None,
            source: heur::CandidateSource::Rens,
            rule: Some(heur::RuleFamily::Rens),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        let out = super::run_submip_detailed(&km, &spec, None, &heur_pol, &lp_pol, None, &mut clk)
            .expect("ok");
        assert!(out.candidate.is_none());
        assert!(out.lp_solves <= 1);
        assert!(
            out.presolve_infeasible,
            "Node-1 LP infeasibility must signal infeasible outcome for LNS retry"
        );
    }

    #[test]
    fn zero_objective_submip_branches_feasibility_first_and_reoptimizes_continuous_cols() {
        for n in [4_usize, 8, 12] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            let z = b.add_continuous(0_i64, 10_i64).expect("z");

            let x0 = *xs.first().expect("x0");
            let x1 = *xs.get(1).expect("x1");
            let x2 = *xs.get(2).expect("x2");

            // Coupled fractional root (2*(x0+x1) >= 3) plus continuous slack z >= 1.
            b.add_linear(
                [(x0, 2_i64), (x1, 2_i64)],
                problem::scalar::LinearRange::ge(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cover01");
            b.add_linear(
                [(z, 1_i64), (x2, 1_i64)],
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("cont_link");
            b.add_linear(
                xs.iter().map(|&x| (x, 1_i64)).collect::<Vec<_>>(),
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
            )
            .expect("global_min");

            let mut obj_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
            obj_terms.push((z, 7_i64));
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let heur_pol = policy::HeurPolicy::default();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

            let spec = super::SubMipSpec {
                fixed_integers: Vec::new(),
                tightened_bounds: Vec::new(),
                extra_rows: Vec::new(),
                override_objective: Some(Vec::new()),
                cutoff_objective_upper: None,
                source: heur::CandidateSource::Rens,
                rule: Some(heur::RuleFamily::Rens),
                active_slot: 0,
                stop_mode: super::SubMipStopMode::StopOnFirst,
            };
            let out =
                super::run_submip_detailed(&km, &spec, None, &heur_pol, &lp_pol, None, &mut clk)
                    .expect("zero obj ok");
            let cand = out
                .candidate
                .expect("zero-objective sub-MIP must find feasible point");
            assert_eq!(cand.source, heur::CandidateSource::Rens);
            assert_eq!(cand.rule, Some(heur::RuleFamily::Rens));
            // Verify original objective continuous completion re-optimized z cleanly:
            // once x2 in {0, 1} is fixed, z achieves its tightest lower bound (2 - x2 <= 2).
            let z_val = cand.values.get(z.slot()).expect("z val");
            let x2_val = cand.values.get(x2.slot()).expect("x2 val");
            assert_eq!(
                *z_val,
                number::Rational::from(2_i64) - x2_val.clone(),
                "continuous variable z must be re-optimized under original objective (n={n})"
            );
        }
    }

    #[test]
    fn best_est_node_cmp_is_strict_total_order_and_prefers_depth_when_feasibility_first() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let empty_trail = trail::Trail::from_model(&km);

        let mk = |ff: bool, depth: u32, frac: usize, est: f64, lb: f64, seq: u64| {
            super::BestEstNode(super::SubNode {
                trail_state: empty_trail.clone(),
                depth,
                frac_count: frac,
                feasibility_first: ff,
                lower_bound: lb,
                estimate: est,
                seq,
                parent_branch: None,
                basis: None,
            })
        };

        let nodes = [
            mk(false, 1, 5, 10.0, 5.0, 1),
            mk(false, 4, 2, 12.0, 4.0, 2),
            mk(false, 4, 1, 10.0, 6.0, 3),
            mk(false, 2, 3, 10.0, 6.0, 4),
            mk(true, 1, 5, 2.0, 1.0, 5),
            mk(true, 3, 4, 50.0, 40.0, 6),
            mk(true, 3, 2, 99.0, 90.0, 7),
            mk(true, 5, 6, 100.0, 80.0, 8),
        ];

        for (i, a) in nodes.iter().enumerate() {
            assert_eq!(a.cmp(a), Ordering::Equal);
            for (j, b_node) in nodes.iter().enumerate() {
                assert_eq!(a.cmp(b_node), b_node.cmp(a).reverse(), "antisym ({i},{j})");
                for (k, c) in nodes.iter().enumerate() {
                    if a.cmp(b_node) == Ordering::Less && b_node.cmp(c) == Ordering::Less {
                        assert_eq!(a.cmp(c), Ordering::Less, "trans ({i},{j},{k})");
                    }
                    if a.cmp(b_node) == Ordering::Greater && b_node.cmp(c) == Ordering::Greater {
                        assert_eq!(a.cmp(c), Ordering::Greater, "trans_gt ({i},{j},{k})");
                    }
                }
            }
        }

        // Among feasibility_first = true nodes, deeper depth=5 wins over shallower depth=3
        // despite worse estimate (100 vs 50), and equal depth prefers fewer fractionals (2 < 4).
        let ff_shallow = mk(true, 3, 4, 50.0, 40.0, 10);
        let ff_fewer_frac = mk(true, 3, 2, 99.0, 90.0, 11);
        let ff_deeper = mk(true, 5, 6, 100.0, 80.0, 12);
        assert!(ff_fewer_frac > ff_shallow);
        assert!(ff_deeper > ff_fewer_frac);
    }

    #[test]
    fn pre_incumbent_nonzero_obj_submip_uses_feasibility_first_and_recovers_across_scales() {
        let lp_pol = policy::LpBridgePolicy::default();
        let heur_pol = policy::HeurPolicy::default();

        for n in [6_usize, 12, 24] {
            let mut b = problem::builder::Builder::new();
            let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            let z = b.add_continuous(0_i64, 20_i64).expect("z");

            let x0 = *xs.first().expect("x0");
            let x1 = *xs.get(1).expect("x1");
            let x2 = *xs.get(2).expect("x2");

            b.add_linear(
                [(x0, 2_i64), (x1, 2_i64)],
                problem::scalar::LinearRange::ge(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("pair01");
            b.add_linear(
                [(z, 1_i64), (x2, 1_i64)],
                problem::scalar::LinearRange::ge(2_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("cont_link");
            b.add_linear(
                xs.iter().map(|&x| (x, 1_i64)).collect::<Vec<_>>(),
                problem::scalar::LinearRange::ge(n as i64 / 2),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
            )
            .expect("global_min");

            let mut obj_terms: Vec<_> = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| (x, i64::try_from((i % 3) + 1).unwrap_or(1)))
                .collect();
            obj_terms.push((z, 5_i64));
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");

            let spec = super::SubMipSpec {
                fixed_integers: Vec::new(),
                tightened_bounds: Vec::new(),
                extra_rows: Vec::new(),
                override_objective: None,
                cutoff_objective_upper: None,
                source: heur::CandidateSource::Rens,
                rule: Some(heur::RuleFamily::Rens),
                active_slot: 0,
                stop_mode: super::SubMipStopMode::ContinueImproving,
            };
            for mode in [
                super::SubMipSearchMode::FeasibilityFirst,
                super::SubMipSearchMode::Optimality,
            ] {
                let mut mclk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let extras = super::SubMipExtraInput {
                    search_mode: mode,
                    ..Default::default()
                };
                let out = super::run_submip_with_extras(
                    &km, &spec, extras, &heur_pol, &lp_pol, None, &mut mclk,
                )
                .expect("submip ok");
                assert!(
                    out.candidate.is_some(),
                    "pre-incumbent nonzero-obj submip ({mode:?}) must recover solution for n={n}"
                );
                if let Some(cand) = out.candidate {
                    let z_val = cand.values.get(z.slot()).expect("z val");
                    let x2_val = cand.values.get(x2.slot()).expect("x2 val");
                    assert_eq!(
                        *z_val,
                        number::Rational::from(2_i64) - x2_val.clone(),
                        "continuous z must re-optimize for n={n} ({mode:?})"
                    );
                }
            }
        }
    }

    #[test]
    fn compute_sub_lp_cutoff_uses_strict_int_minus_one_only_on_pure_int_last_level() {
        let mut pb = problem::builder::Builder::new();
        let x0 = pb.add_binary().expect("x0");
        let x1 = pb.add_integer(0_i64, 5_i64).expect("x1");
        pb.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 2_i64), (x1, 3_i64)],
            5_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = pb.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let proj = super::ProjectedSubModel {
            sub_prob: prob,
            has_continuous: false,
            fixed_dense: vec![Some(1), None],
            new_to_old: vec![1],
        };
        let mut pb_pres = problem::builder::Builder::new();
        let px1 = pb_pres.add_integer(0_i64, 5_i64).expect("px1");
        pb_pres
            .add_level(
                problem::objective::Sense::Minimize,
                [(px1, 3_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("pobj");
        let p_km = model::Model::from_problem(&pb_pres.build().expect("pprob")).expect("pkm");
        let mut spec = super::SubMipSpec {
            fixed_integers: vec![(x0, 1)],
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(number::Rational::from(14_i64)),
            source: heur::CandidateSource::Rins,
            rule: Some(heur::RuleFamily::Rins),
            active_slot: 0,
            stop_mode: super::SubMipStopMode::ContinueImproving,
        };
        // orig_offset=5, fixed_contrib=2, cutoff=14 -> shifted=7 -> pure-int Last requires <= 6.
        assert_eq!(
            super::compute_sub_lp_cutoff(&km, &proj, &p_km, &spec, None),
            Some(6)
        );
        // Override objective keeps ceil semantics instead of -1.
        spec.override_objective = Some(vec![(x1, 1_i64)]);
        assert_eq!(
            super::compute_sub_lp_cutoff(
                &km,
                &proj,
                &p_km,
                &spec,
                Some(&number::Rational::from(4_i64))
            ),
            Some(4)
        );
        spec.override_objective = None;

        // Earlier lexicographic level keeps ceil semantics (<= allowed).
        let mut eb = problem::builder::Builder::new();
        let e0 = eb.add_binary().expect("e0");
        eb.add_level(
            problem::objective::Sense::Minimize,
            [(e0, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        eb.add_level(
            problem::objective::Sense::Minimize,
            [(e0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");
        let eprob = eb.build().expect("eprob");
        let ekm = model::Model::from_problem(&eprob).expect("ekm");
        let eproj = super::ProjectedSubModel {
            sub_prob: eprob,
            has_continuous: false,
            fixed_dense: vec![None],
            new_to_old: vec![0],
        };
        assert_eq!(
            super::compute_sub_lp_cutoff(&ekm, &eproj, &ekm, &spec, None),
            Some(14)
        );

        // Continuous column in active objective preserves ceil semantics.
        let mut cb = problem::builder::Builder::new();
        let cx = cb.add_binary().expect("cx");
        let cz = cb.add_continuous(0_i64, 5_i64).expect("cz");
        cb.add_level(
            problem::objective::Sense::Minimize,
            [(cx, 2_i64), (cz, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("cobj");
        let cprob = cb.build().expect("cprob");
        let ckm = model::Model::from_problem(&cprob).expect("ckm");
        let cproj = super::ProjectedSubModel {
            sub_prob: cprob,
            has_continuous: true,
            fixed_dense: vec![None, None],
            new_to_old: vec![0, 1],
        };
        assert_eq!(
            super::compute_sub_lp_cutoff(&ckm, &cproj, &ckm, &spec, None),
            Some(14)
        );
    }

    #[test]
    fn submip_pseudocost_reliability_and_lookahead_probe_limits() {
        // 1. SubPseudocosts::is_reliable requires min_obs on BOTH sides.
        let mut pcosts = super::SubPseudocosts::new(2);
        assert!(!pcosts.is_reliable(0, super::SUBMIP_SB_RELIABILITY_OBS));
        assert!(!pcosts.is_reliable(99, super::SUBMIP_SB_RELIABILITY_OBS));
        for _ in 0..5 {
            pcosts.observe(0, domain::Side::Upper, 0.5, 2.0);
        }
        for _ in 0..3 {
            pcosts.observe(0, domain::Side::Lower, 0.5, 2.0);
        }
        assert!(!pcosts.is_reliable(0, super::SUBMIP_SB_RELIABILITY_OBS));
        pcosts.observe(0, domain::Side::Lower, 0.5, 2.0);
        assert!(pcosts.is_reliable(0, super::SUBMIP_SB_RELIABILITY_OBS));

        // 2. Scaling ladder of independent fractional pairs (x_k, z_k):
        //    2*x_k + 2*z_k >= 1, x_k binary (cost 2), z_k continuous in [0, 1] (cost 10*(k+1)).
        //    Root LP has x_k = 0.5, z_k = 0.0; branching x_k <= 0 yields gain 5*(k+1)-1,
        //    branching x_k >= 1 yields gain 1.
        for n in [6_usize, 10, 14] {
            let mut b = problem::builder::Builder::new();
            let mut xs = Vec::with_capacity(n);
            let mut zs = Vec::with_capacity(n);
            let mut obj_terms = Vec::with_capacity(n.saturating_mul(2));
            let mut sub_obj = Vec::with_capacity(n.saturating_mul(2));
            for k in 0..n {
                let x = b.add_binary().expect("x");
                let z = b.add_continuous(0_i64, 1_i64).expect("z");
                let tag = u32::try_from(k).expect("tag");
                b.add_linear(
                    [(x, 2_i64), (z, 2_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(tag)),
                )
                .expect("pair");
                let z_cost = 10_i64.saturating_mul(i64::try_from(k).expect("k") + 1);
                obj_terms.push((x, 2_i64));
                obj_terms.push((z, z_cost));
                sub_obj.push(2.0_f64);
                sub_obj.push(z_cost as f64);
                xs.push(x);
                zs.push(z);
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = super::open_sub_lp_session(&km, lp_pol)
                .expect("lp ok")
                .expect("lp session");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(4_096));
            let lp_req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
                .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
            let root_out = lp.solve(lp_req, None, frame.clock_mut()).expect("solve ok");
            let crate::lp_bridge::session::LpOutcome::Optimal {
                objective_approx,
                primal,
                ..
            } = root_out
            else {
                panic!("expected Optimal root LP");
            };
            let st =
                crate::kernel::structure::Structure::extract_from_model(&km, frame.clock_mut());
            let sub_trail = crate::kernel::trail::Trail::from_model(&km);
            let wu = clock::DetClock::work_units_to_sub_ticks;
            let mut reopt = super::ReoptCost::default();
            reopt.observe_node_lp(wu(500), false, true);
            let ctx = super::BranchPickContext {
                sub_km: &km,
                sub_st: &st,
                sub_trail: &sub_trail,
                primal: &primal,
                sub_obj: &sub_obj,
                parent_lb: objective_approx,
                strong_branching: policy::Switch::On,
                feasibility_first: false,
                lp_req,
                sb_grant: super::SbGrant {
                    slice_cap_sub_ticks: None,
                    frame_rem_sub_ticks: wu(10_000_000),
                },
                cancel: None,
            };

            // (a) Strictly improving unreliable candidates stop at max_probes = 8.
            // Give each x_k 1 prior observation decreasing with k so ranked visits k = 0, 1, ...
            let mut improving_pcosts = super::SubPseudocosts::new(km.columns().len());
            for (k, x) in xs.iter().enumerate() {
                let c = x.slot();
                let seed_gain = ((n.saturating_sub(k)) as f64) * 100.0;
                improving_pcosts.observe(c, domain::Side::Upper, 0.5, seed_gain);
                improving_pcosts.observe(c, domain::Side::Lower, 0.5, 1.0);
            }
            let (dec_cap, solves_cap) = super::pick_submip_branch(
                &ctx,
                &mut improving_pcosts,
                &mut reopt,
                &mut lp,
                &mut frame,
            );
            let expected_probes = n.min(super::SUBMIP_SB_MAX_PROBES);
            assert_eq!(
                solves_cap,
                u64::try_from(expected_probes.saturating_mul(2)).expect("u64"),
                "n={n}: max_probes must cap strong branching at 8 candidates"
            );
            let expected_best_col = xs
                .get(expected_probes.saturating_sub(1))
                .expect("best x")
                .slot();
            match dec_cap {
                super::BranchPickDecision::Branch { col, .. } => {
                    assert_eq!(col, expected_best_col);
                }
                other => panic!("expected Branch decision, got {other:?}"),
            }

            // (b) When all candidates are reliable, SB probing is skipped (0 solves) and the
            //     highest pseudocost candidate is picked.
            let mut all_rel_pcosts = super::SubPseudocosts::new(km.columns().len());
            for (k, x) in xs.iter().enumerate() {
                let c = x.slot();
                let gain = ((k + 1) as f64) * 5.0;
                for _ in 0..super::SUBMIP_SB_RELIABILITY_OBS {
                    all_rel_pcosts.observe(c, domain::Side::Upper, 0.5, gain);
                    all_rel_pcosts.observe(c, domain::Side::Lower, 0.5, gain);
                }
            }
            let (dec_rel, solves_rel) = super::pick_submip_branch(
                &ctx,
                &mut all_rel_pcosts,
                &mut reopt,
                &mut lp,
                &mut frame,
            );
            assert_eq!(
                solves_rel, 0,
                "n={n}: all-reliable pool must skip SB probing"
            );
            let last_x_col = xs.last().expect("last x").slot();
            match dec_rel {
                super::BranchPickDecision::Branch { col, .. } => {
                    assert_eq!(col, last_x_col);
                }
                other => panic!("expected Branch decision, got {other:?}"),
            }

            // (c) Mixed reliable + unreliable: reliable column is not probed and wins when its
            //     pseudocost exceeds probed unreliable candidates.
            let mut mixed_pcosts = super::SubPseudocosts::new(km.columns().len());
            let rel_x_col = xs.first().expect("first x").slot();
            for _ in 0..super::SUBMIP_SB_RELIABILITY_OBS {
                mixed_pcosts.observe(rel_x_col, domain::Side::Upper, 0.5, 1_000.0);
                mixed_pcosts.observe(rel_x_col, domain::Side::Lower, 0.5, 1_000.0);
            }
            let (dec_mixed, solves_mixed) =
                super::pick_submip_branch(&ctx, &mut mixed_pcosts, &mut reopt, &mut lp, &mut frame);
            assert!(
                solves_mixed > 0 && solves_mixed <= 16,
                "n={n}: mixed pool must probe unreliable candidates up to cap, got {solves_mixed}"
            );
            assert_eq!(
                mixed_pcosts.down_cnt.get(rel_x_col).copied(),
                Some(super::SUBMIP_SB_RELIABILITY_OBS),
                "reliable candidate must not receive extra SB probes"
            );
            match dec_mixed {
                super::BranchPickDecision::Branch { col, .. } => {
                    assert_eq!(col, rel_x_col);
                }
                other => panic!("expected reliable column to win, got {other:?}"),
            }
            let _ = frame.finish();
        }

        // 3. Lookahead stall limit (fails >= 4): equal-gain fractional pairs stop after
        //    1 initial + 4 non-improving probes = 5 candidates (10 LP solves) on n = 10 pairs.
        let n_pairs = 10_usize;
        let mut lb = problem::builder::Builder::new();
        let mut pair_obj = Vec::with_capacity(n_pairs.saturating_mul(2));
        let mut pair_sub_obj = Vec::with_capacity(n_pairs.saturating_mul(2));
        let mut pair_primal = Vec::with_capacity(n_pairs.saturating_mul(2));
        for k in 0..n_pairs {
            let x = lb.add_binary().expect("x");
            let y = lb.add_binary().expect("y");
            let tag = u32::try_from(k).expect("tag");
            lb.add_linear(
                [(x, 1_i64), (y, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(tag)),
            )
            .expect("pair");
            pair_obj.push((x, 1_i64));
            pair_obj.push((y, 1_i64));
            pair_sub_obj.push(1.0_f64);
            pair_sub_obj.push(1.0_f64);
            pair_primal.push(0.5_f64);
            pair_primal.push(0.5_f64);
        }
        lb.add_level(
            problem::objective::Sense::Minimize,
            pair_obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let lprob = lb.build().expect("lprob");
        let lkm = model::Model::from_problem(&lprob).expect("lkm");
        let lp_pol = policy::LpBridgePolicy::default();
        let mut llp = super::open_sub_lp_session(&lkm, lp_pol)
            .expect("lp ok")
            .expect("lp session");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(4_096));
        let lp_req = crate::lp_bridge::session::LpRequest::from_policy(&lp_pol)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly);
        let root_out = llp
            .solve(lp_req, None, frame.clock_mut())
            .expect("solve ok");
        let crate::lp_bridge::session::LpOutcome::Optimal {
            objective_approx, ..
        } = root_out
        else {
            panic!("expected Optimal LP");
        };
        let lst = crate::kernel::structure::Structure::extract_from_model(&lkm, frame.clock_mut());
        let ltrail = crate::kernel::trail::Trail::from_model(&lkm);
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut reopt = super::ReoptCost::default();
        reopt.observe_node_lp(wu(500), false, true);
        let mut lpcosts = super::SubPseudocosts::new(lkm.columns().len());
        let lctx = super::BranchPickContext {
            sub_km: &lkm,
            sub_st: &lst,
            sub_trail: &ltrail,
            primal: &pair_primal,
            sub_obj: &pair_sub_obj,
            parent_lb: objective_approx,
            strong_branching: policy::Switch::On,
            feasibility_first: false,
            lp_req,
            sb_grant: super::SbGrant {
                slice_cap_sub_ticks: None,
                frame_rem_sub_ticks: wu(10_000_000),
            },
            cancel: None,
        };
        let (_, stall_solves) =
            super::pick_submip_branch(&lctx, &mut lpcosts, &mut reopt, &mut llp, &mut frame);
        let _ = frame.finish();
        assert_eq!(
            stall_solves,
            u64::try_from((1 + super::SUBMIP_SB_LOOKAHEAD).saturating_mul(2)).expect("u64"),
            "lookahead must stop after 1 initial + 4 consecutive non-improving probes"
        );
    }
}
