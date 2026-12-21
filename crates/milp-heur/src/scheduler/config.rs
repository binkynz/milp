//! Deterministic `DetClock`-normalized configuration governing [`super::HeurScheduler`].
//!
//! Splits scheduler tuning parameters into cohesive sub-configurations for
//! credit-pool LP shares, live-node warm-basis diving budgets, and ROI/backoff
//! adaptation.

use milp_core::clock;
use milp_model::policy;

const DEFAULT_STD_LP_SHARE_MIN: f64 = 0.06;
const DEFAULT_STD_LP_SHARE_MAX: f64 = 0.16;
const DEFAULT_LNS_LP_SHARE_MIN: f64 = 0.08;
const DEFAULT_LNS_LP_SHARE_MAX: f64 = 0.18;
const DEFAULT_STD_INIT_WU: u64 = 16_384;
const DEFAULT_LNS_INIT_WU: u64 = 262_144;
const DEFAULT_LIVE_DIVE_LP_SHARE: f64 = 0.025;
const DEFAULT_LIVE_DIVE_MIN_WU: u64 = 2_048;
const DEFAULT_LIVE_DIVE_MAX_WU: u64 = 32_768;
const DEFAULT_ROI_EMA_ALPHA: f64 = 0.30;
const DEFAULT_GAP_DECAY_RATE: f64 = 1.50;
const DEFAULT_MAX_MISS_BACKOFF_SHIFT: u32 = 5;
const DEFAULT_MAX_LNS_BACKOFF_SHIFT: u32 = 3;

/// LP work shares and initial setup credits for Standard and LNS credit pools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetShareConfig {
    /// Minimum LP work share accrued to Standard heuristics at near-closed gaps.
    pub std_lp_share_min: f64,
    /// Maximum LP work share accrued to Standard heuristics at open gaps.
    pub std_lp_share_max: f64,
    /// Minimum LP work share accrued to LNS sub-MIP heuristics at tight gaps.
    pub lns_lp_share_min: f64,
    /// Maximum LP work share accrued to LNS sub-MIP heuristics at open gaps.
    pub lns_lp_share_max: f64,
    /// Initial setup credit allowance for Standard rules in sub-ticks.
    pub std_initial_credit_sub_ticks: u64,
    /// Initial setup credit allowance for LNS rules in sub-ticks.
    pub lns_initial_credit_sub_ticks: u64,
}

impl Default for BudgetShareConfig {
    fn default() -> Self {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        Self {
            std_lp_share_min: DEFAULT_STD_LP_SHARE_MIN,
            std_lp_share_max: DEFAULT_STD_LP_SHARE_MAX,
            lns_lp_share_min: DEFAULT_LNS_LP_SHARE_MIN,
            lns_lp_share_max: DEFAULT_LNS_LP_SHARE_MAX,
            std_initial_credit_sub_ticks: wu(DEFAULT_STD_INIT_WU),
            lns_initial_credit_sub_ticks: wu(DEFAULT_LNS_INIT_WU),
        }
    }
}

/// Credit share and per-dive budget bounds for inline live-node warm-basis diving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveDiveBudgetConfig {
    /// Fraction of node LP work accrued to live-node warm-basis diving.
    pub lp_share: f64,
    /// Minimum `DetClock` budget for one live-node warm-basis dive.
    pub min_sub_ticks: u64,
    /// Maximum `DetClock` budget for one live-node warm-basis dive.
    pub max_sub_ticks: u64,
}

impl Default for LiveDiveBudgetConfig {
    fn default() -> Self {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        Self {
            lp_share: DEFAULT_LIVE_DIVE_LP_SHARE,
            min_sub_ticks: wu(DEFAULT_LIVE_DIVE_MIN_WU),
            max_sub_ticks: wu(DEFAULT_LIVE_DIVE_MAX_WU),
        }
    }
}

/// ROI smoothing, gap-based discovery decay, and miss backoff exponents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptationConfig {
    /// Smoothing factor `alpha` in `(0, 1]` for empirical ROI EMA updates.
    pub roi_ema_alpha: f64,
    /// Exponential decay rate throttling discovery rules as relative gap closes.
    pub gap_decay_rate: f64,
    /// Maximum shift exponent for consecutive miss backoff on Standard rules.
    pub max_miss_backoff_shift: u32,
    /// Maximum shift exponent for consecutive miss backoff on LNS rules.
    pub max_lns_backoff_shift: u32,
}

impl Default for AdaptationConfig {
    fn default() -> Self {
        Self {
            roi_ema_alpha: DEFAULT_ROI_EMA_ALPHA,
            gap_decay_rate: DEFAULT_GAP_DECAY_RATE,
            max_miss_backoff_shift: DEFAULT_MAX_MISS_BACKOFF_SHIFT,
            max_lns_backoff_shift: DEFAULT_MAX_LNS_BACKOFF_SHIFT,
        }
    }
}

/// Deterministic `DetClock`-normalized parameters governing [`super::HeurScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SchedulerConfig {
    /// LP work shares and initial credits for Standard and LNS credit pools.
    pub budget: BudgetShareConfig,
    /// Credit share and per-dive bounds for live-node warm-basis diving.
    pub live_dive: LiveDiveBudgetConfig,
    /// ROI smoothing, gap decay, and consecutive miss backoff parameters.
    pub adaptation: AdaptationConfig,
}

impl SchedulerConfig {
    /// Constructs a [`SchedulerConfig`] consistent with `heur_policy`.
    #[must_use]
    pub fn from_heur_policy(heur_policy: &policy::HeurPolicy) -> Self {
        let mut cfg = Self::default();
        if heur_policy.enabled.is_off() {
            cfg.budget.std_initial_credit_sub_ticks = 0;
            cfg.budget.lns_initial_credit_sub_ticks = 0;
            cfg.budget.std_lp_share_min = 0.0;
            cfg.budget.std_lp_share_max = 0.0;
            cfg.budget.lns_lp_share_min = 0.0;
            cfg.budget.lns_lp_share_max = 0.0;
            cfg.live_dive.lp_share = 0.0;
        }
        cfg
    }
}
