//! Round valuation and LP-density headroom helpers for [`super::TreeCutPolicy`].

use milp_exact::number;

use super::{PPM_SCALE, TreeCutPolicy};

const MIN_HEADROOM_PPM: u64 = 250_000;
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
    pub(super) fn dominates(self, bound: &number::Rational, incumbent: &number::Rational) -> bool {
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

pub(super) fn relative_gap_ratio(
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
