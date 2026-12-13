//! Deterministic `DetClock`-driven search regime tracker and smooth steering queries.
//!
//! Aggregates [`IncumbentState`], continuous relative gap normalization, and
//! semigroup-consistent primal-improvement stagnation strictly over deterministic
//! `DetClock` work counters. Wall-clock timers and remaining global budgets are never
//! consulted, preserving strict prefix determinism across work limits and thread counts.
//!
//! Pure query helpers emit continuous steering signals without discontinuous step cliffs
//! across gap or miss thresholds, following Berthold (2006), *Primal Heuristics for
//! Mixed Integer Programs*, TU Berlin, Achterberg (2007), *Constraint Integer Programming*,
//! TU Berlin, and Hendel, Miltenberger, and Witzig (2018), *Adaptive Algorithmic Behavior
//! for Solving Mixed Integer Programs Using Bandit Algorithms*, Operations Research
//! Proceedings.

use milp_core::clock;
use milp_exact::number;

use crate::heur;
use crate::kernel::metrics;
use crate::search;

const DEFAULT_STALL_HALF_LIFE_WU: u64 = 65_536;
const DEFAULT_MIN_AGGRESSIVENESS: f64 = 0.25;
const DEFAULT_MAX_AGGRESSIVENESS: f64 = 2.00;
const DEFAULT_PRIMAL_URGENCY_ABSENT_FLOOR: f64 = 0.85;
const DEFAULT_WEIGHT_FLOOR: f64 = 0.15;
const GAP_SCALE_EPS: f64 = 1e-9;

/// Whether a verified primal incumbent has been discovered at the active objective level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IncumbentState {
    /// No verified primal incumbent is currently available.
    #[default]
    Absent,
    /// At least one verified primal incumbent has been accepted.
    Present,
}

impl IncumbentState {
    /// Returns `true` when no primal incumbent has been found yet.
    #[must_use]
    pub const fn is_absent(self) -> bool {
        matches!(self, Self::Absent)
    }

    /// Returns `true` when a verified primal incumbent is present.
    #[must_use]
    pub const fn is_present(self) -> bool {
        matches!(self, Self::Present)
    }

    /// Maps an optional reference into [`IncumbentState`].
    #[must_use]
    pub const fn from_option<T>(opt: Option<&T>) -> Self {
        match opt {
            Some(_) => Self::Present,
            None => Self::Absent,
        }
    }
}

/// Deterministic `DetClock`-normalized configuration governing [`SearchRegime`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegimeConfig {
    /// Deterministic sub-tick half-life over which primal stall EMA decays halfway toward `1.0`.
    pub stall_half_life_sub_ticks: u64,
    /// Lower bound of the smooth aggressiveness factor (`>= 0.05`).
    pub min_aggressiveness: f64,
    /// Upper bound of the smooth aggressiveness factor (`>= min_aggressiveness`).
    pub max_aggressiveness: f64,
    /// Minimum primal urgency emitted while [`IncumbentState::Absent`].
    pub primal_urgency_absent_floor: f64,
    /// Minimum normalized primal or dual weight (`<= 0.45`).
    pub weight_floor: f64,
}

impl Default for RegimeConfig {
    fn default() -> Self {
        Self {
            stall_half_life_sub_ticks: clock::DetClock::work_units_to_sub_ticks(
                DEFAULT_STALL_HALF_LIFE_WU,
            ),
            min_aggressiveness: DEFAULT_MIN_AGGRESSIVENESS,
            max_aggressiveness: DEFAULT_MAX_AGGRESSIVENESS,
            primal_urgency_absent_floor: DEFAULT_PRIMAL_URGENCY_ABSENT_FLOOR,
            weight_floor: DEFAULT_WEIGHT_FLOOR,
        }
    }
}

/// Normalized continuous steering weights emitted by [`SearchRegime`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteeringWeights {
    /// Normalized primal emphasis in `[weight_floor, 1.0 - weight_floor]`.
    pub primal_weight: f64,
    /// Normalized dual emphasis (`1.0 - primal_weight`).
    pub dual_weight: f64,
    /// Continuous primal discovery/improvement urgency in `[0.0, 1.0]`.
    pub primal_urgency: f64,
    /// Continuous dual bound tightening urgency in `[0.0, 1.0]`.
    pub dual_urgency: f64,
    /// Smooth aggressiveness multiplier in `[min_aggressiveness, max_aggressiveness]`.
    pub aggressiveness: f64,
    /// Continuous normalized gap `rel / (0.15 + rel)` in `[0.0, 1.0]` (`1.0` when open).
    pub normalized_gap: f64,
}

/// Deterministic `DetClock`-driven search regime tracker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchRegime {
    config: RegimeConfig,
    incumbent_state: IncumbentState,
    best_incumbent_obj: Option<f64>,
    best_dual_bound: Option<f64>,
    relative_gap: Option<f64>,
    normalized_gap: f64,
    primal_stall_ema: f64,
}

impl Default for SearchRegime {
    fn default() -> Self {
        Self::new(RegimeConfig::default())
    }
}

impl SearchRegime {
    /// Initializes a clean regime snapshot with `config` and zero primal stall.
    #[must_use]
    fn new(config: RegimeConfig) -> Self {
        Self {
            config,
            incumbent_state: IncumbentState::Absent,
            best_incumbent_obj: None,
            best_dual_bound: None,
            relative_gap: None,
            normalized_gap: 1.0,
            primal_stall_ema: 0.0,
        }
    }

    /// Reconstructs a deterministic regime snapshot from current epoch inputs.
    ///
    /// Computes continuous gap and `DetClock`-keyed primal stall strictly from committed
    /// bounds, `search_metrics`, and `heur_ledger` (never wall clock or remaining budget).
    #[must_use]
    pub fn from_epoch_state(
        incumbent: Option<&search::IncumbentRecord>,
        dual_bound: Option<&number::Rational>,
        search_metrics: &metrics::Metrics,
        heur_ledger: &heur::HeuristicLedger,
        config: RegimeConfig,
    ) -> Self {
        Self::from_bounds_and_metrics(
            incumbent.map(|inc| &inc.point.objective),
            incumbent.map(|inc| inc.found_work_sub_ticks),
            dual_bound,
            search_metrics,
            heur_ledger,
            config,
        )
    }

    /// Reconstructs a deterministic regime snapshot from optional rational objective bounds,
    /// optional incumbent discovery work timestamp, `search_metrics`, and `heur_ledger`.
    #[must_use]
    pub fn from_bounds_and_metrics(
        incumbent_obj: Option<&number::Rational>,
        incumbent_found_work_sub_ticks: Option<u64>,
        dual_bound: Option<&number::Rational>,
        search_metrics: &metrics::Metrics,
        heur_ledger: &heur::HeuristicLedger,
        config: RegimeConfig,
    ) -> Self {
        Self::from_f64_bounds_and_metrics(
            incumbent_obj.map(number::Rational::to_f64_lossy),
            incumbent_found_work_sub_ticks,
            dual_bound.map(number::Rational::to_f64_lossy),
            search_metrics,
            heur_ledger,
            config,
        )
    }

    /// Reconstructs a deterministic regime snapshot from optional finite `f64` objective bounds,
    /// optional incumbent discovery work timestamp, `search_metrics`, and `heur_ledger`.
    #[must_use]
    pub fn from_f64_bounds_and_metrics(
        incumbent_obj: Option<f64>,
        incumbent_found_work_sub_ticks: Option<u64>,
        dual_bound: Option<f64>,
        search_metrics: &metrics::Metrics,
        heur_ledger: &heur::HeuristicLedger,
        config: RegimeConfig,
    ) -> Self {
        let mut regime = Self::new(config);
        let finite_inc = incumbent_obj.filter(|v| v.is_finite());
        let finite_lb = dual_bound.filter(|v| v.is_finite());
        regime.best_incumbent_obj = finite_inc;
        regime.best_dual_bound = finite_lb;
        regime.incumbent_state = IncumbentState::from_option(finite_inc.as_ref());
        regime.recompute_gap();

        let total_search_sub = search_metrics.search_phase_sub_ticks();
        let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
        let half_life = config.stall_half_life_sub_ticks.max(1);
        let primal_idle_sub = match (finite_inc, incumbent_found_work_sub_ticks) {
            (Some(_), Some(found_sub)) => total_search_sub.saturating_sub(found_sub),
            (Some(_), None) => node_lp_sub / 2,
            (None, _) => node_lp_sub.max(total_search_sub / 2),
        };
        let work_confidence = semigroup_decay(primal_idle_sub, half_life);
        let miss_exp = i32::try_from(heur_ledger.global().consecutive_misses.min(30)).unwrap_or(30);
        let miss_confidence = 0.85_f64.powi(miss_exp);
        regime.primal_stall_ema = (1.0 - work_confidence * miss_confidence).clamp(0.0, 1.0);

        regime
    }

    fn recompute_gap(&mut self) {
        if self.incumbent_state.is_absent() {
            self.relative_gap = None;
            self.normalized_gap = 1.0;
            return;
        }
        let (Some(ub), Some(lb)) = (self.best_incumbent_obj, self.best_dual_bound) else {
            self.relative_gap = None;
            self.normalized_gap = 1.0;
            return;
        };
        if ub <= lb {
            self.relative_gap = Some(0.0);
            self.normalized_gap = 0.0;
            return;
        }
        let diff = (ub - lb).max(0.0);
        let denom = ub.abs().max(lb.abs()).max(GAP_SCALE_EPS);
        let rel = diff / denom;
        let rel = if rel.is_finite() { rel.max(0.0) } else { 1e9 };
        self.relative_gap = Some(rel);
        self.normalized_gap = (rel / (0.15 + rel)).clamp(0.0, 1.0);
    }

    /// Current [`IncumbentState`] (`Absent` vs `Present`).
    #[must_use]
    pub const fn incumbent_state(&self) -> IncumbentState {
        self.incumbent_state
    }

    /// Continuous non-negative relative gap `|ub - lb| / max(|ub|, |lb|, 1e-9)` when finite.
    #[must_use]
    pub const fn relative_gap(&self) -> Option<f64> {
        self.relative_gap
    }

    /// Smooth normalized gap `rel / (0.15 + rel)` in `[0.0, 1.0]` (`1.0` when open).
    #[must_use]
    pub const fn normalized_gap(&self) -> f64 {
        self.normalized_gap
    }

    /// Returns `true` when an incumbent is present and the active gap is closed (`<= 0`).
    #[must_use]
    pub fn is_gap_closed(&self) -> bool {
        self.incumbent_state.is_present() && self.relative_gap.is_some_and(|g| g <= 0.0)
    }

    /// Exponential moving average primal-improvement stall indicator in `[0.0, 1.0]`.
    #[must_use]
    pub const fn primal_stall_ema(&self) -> f64 {
        self.primal_stall_ema
    }

    /// Pure query returning normalized primal/dual steering weights and smooth aggressiveness.
    #[must_use]
    pub fn steering(&self) -> SteeringWeights {
        let g = self.normalized_gap;
        let min_aggr = if self.config.min_aggressiveness.is_finite() {
            self.config.min_aggressiveness.clamp(0.05, 4.0)
        } else {
            DEFAULT_MIN_AGGRESSIVENESS
        };
        let max_aggr = if self.config.max_aggressiveness.is_finite() {
            self.config.max_aggressiveness.clamp(min_aggr, 10.0)
        } else {
            DEFAULT_MAX_AGGRESSIVENESS.max(min_aggr)
        };
        let absent_floor = if self.config.primal_urgency_absent_floor.is_finite() {
            self.config.primal_urgency_absent_floor.clamp(0.1, 1.0)
        } else {
            DEFAULT_PRIMAL_URGENCY_ABSENT_FLOOR
        };
        let floor = if self.config.weight_floor.is_finite() {
            self.config.weight_floor.clamp(0.01, 0.45)
        } else {
            DEFAULT_WEIGHT_FLOOR
        };

        let raw_primal = if self.incumbent_state.is_absent() {
            (0.75 + 0.15 * self.primal_stall_ema).max(absent_floor)
        } else {
            0.25 + 0.50 * g + 0.10 * g * self.primal_stall_ema - 0.10 * (1.0 - g)
        };
        let primal_weight = raw_primal.clamp(floor, 1.0 - floor);
        let dual_weight = (1.0 - primal_weight).clamp(floor, 1.0 - floor);

        let primal_urgency = if self.incumbent_state.is_absent() {
            (absent_floor + (1.0 - absent_floor) * self.primal_stall_ema).clamp(0.0, 1.0)
        } else {
            (0.65 * g + 0.35 * g * self.primal_stall_ema).clamp(0.0, 1.0)
        };

        let dual_urgency = if self.incumbent_state.is_absent() {
            0.25
        } else {
            (0.55 * (1.0 - 0.5 * g) + 0.25 * self.primal_stall_ema).clamp(0.0, 1.0)
        };

        let intensity = if self.incumbent_state.is_absent() {
            (0.55 + 0.45 * self.primal_stall_ema).clamp(0.0, 1.0)
        } else {
            (0.60 * g + 0.30 * g * self.primal_stall_ema).clamp(0.0, 1.0)
        };
        let aggressiveness = min_aggr + (max_aggr - min_aggr) * intensity;

        SteeringWeights {
            primal_weight,
            dual_weight,
            primal_urgency,
            dual_urgency,
            aggressiveness,
            normalized_gap: g,
        }
    }
}

/// Exact semigroup-consistent exponential decay `2^(-dt / half_life)`.
#[must_use]
fn semigroup_decay(dt_sub_ticks: u64, half_life_sub_ticks: u64) -> f64 {
    if dt_sub_ticks == 0 {
        return 1.0;
    }
    let ratio = (dt_sub_ticks as f64) / (half_life_sub_ticks.max(1) as f64);
    2.0_f64.powf(-ratio).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::number;

    use crate::heur;
    use crate::kernel::metrics;
    use crate::kernel::regime;
    use crate::search;

    #[test]
    fn regime_prefix_determinism_semigroup_decay_across_l_and_2l_steps() {
        let cfg = regime::RegimeConfig::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let ledger = heur::HeuristicLedger::new();
        let inc = search::IncumbentRecord::for_test(
            heur::PrimalCandidate {
                values: Vec::new(),
                objective: number::Rational::from(200_i128),
                source: heur::CandidateSource::Rounding,
                slot: crate::policy::HeuristicSlot::GLOBAL,
            },
            Vec::new(),
        );
        let lb = number::Rational::from(100_i128);

        for l_wu in [1_024_u64, 8_192, 32_768, 131_072] {
            let mut m_two = metrics::Metrics::new();
            m_two.record_phase(metrics::Phase::NodeLp, wu(l_wu));
            let s1 =
                regime::SearchRegime::from_epoch_state(Some(&inc), Some(&lb), &m_two, &ledger, cfg);
            m_two.record_phase(metrics::Phase::NodeLp, wu(l_wu));
            let s2 =
                regime::SearchRegime::from_epoch_state(Some(&inc), Some(&lb), &m_two, &ledger, cfg);

            let mut m_one = metrics::Metrics::new();
            m_one.record_phase(metrics::Phase::NodeLp, wu(l_wu.saturating_mul(2)));
            let s_2l =
                regime::SearchRegime::from_epoch_state(Some(&inc), Some(&lb), &m_one, &ledger, cfg);

            assert!(
                (s2.primal_stall_ema() - s_2l.primal_stall_ema()).abs() < 1e-12,
                "l_wu={l_wu}: primal stall must satisfy L+L == 2*L semigroup consistency"
            );
            let rem1 = 1.0 - s1.primal_stall_ema();
            let rem2 = 1.0 - s2.primal_stall_ema();
            assert!((rem1 * rem1 - rem2).abs() < 1e-12);
        }
    }

    #[test]
    fn relative_gap_is_continuous_across_tiny_denominator_boundary() {
        let cfg = regime::RegimeConfig::default();
        let m = metrics::Metrics::new();
        let ledger = heur::HeuristicLedger::new();

        let mut prev_rel = f64::INFINITY;
        for ub in [1e-6_f64, 1e-8, 2e-9, 1e-9, 5e-10, 1e-10, 1e-12, 0.0] {
            let r = regime::SearchRegime::from_f64_bounds_and_metrics(
                Some(ub),
                Some(0),
                Some(0.0),
                &m,
                &ledger,
                cfg,
            );
            let rel = r.relative_gap().expect("finite rel gap");
            assert!(
                rel <= prev_rel + 1e-12,
                "ub={ub}: rel={rel} must decay smoothly across 1e-9 boundary without jumping (prev={prev_rel})"
            );
            prev_rel = rel;
        }
        assert!((prev_rel - 0.0).abs() < 1e-15);
    }

    #[test]
    fn steering_weights_vary_smoothly_without_step_cliffs_across_gap_ladder() {
        let cfg = regime::RegimeConfig::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(16_384));
        let ledger = heur::HeuristicLedger::new();

        let mut prev_aggr = f64::INFINITY;
        let mut prev_primal_w = f64::INFINITY;
        let mut prev_norm_gap = f64::INFINITY;

        for ub in [
            10_000.0_f64,
            500.0,
            200.0,
            140.0,
            115.0,
            104.0,
            100.3,
            100.0,
        ] {
            let r = regime::SearchRegime::from_f64_bounds_and_metrics(
                Some(ub),
                Some(0),
                Some(100.0),
                &m,
                &ledger,
                cfg,
            );
            let w = r.steering();
            assert!((w.primal_weight + w.dual_weight - 1.0).abs() < 1e-12);
            assert!(w.aggressiveness >= cfg.min_aggressiveness - 1e-12);
            assert!(w.aggressiveness <= cfg.max_aggressiveness + 1e-12);
            assert!(w.normalized_gap <= prev_norm_gap);
            assert!(w.aggressiveness <= prev_aggr + 1e-12);
            assert!(w.primal_weight <= prev_primal_w + 1e-12);
            prev_norm_gap = w.normalized_gap;
            prev_aggr = w.aggressiveness;
            prev_primal_w = w.primal_weight;
        }
    }

    #[test]
    fn absent_incumbent_and_zero_cuts_do_not_falsely_trigger_cliffs() {
        let cfg = regime::RegimeConfig::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let mut ledger = heur::HeuristicLedger::new();

        let mut m = metrics::Metrics::new();
        // Even after large NodeLp work with zero cuts applied, regime tracks continuous primal stall cleanly.
        m.record_phase(metrics::Phase::NodeLp, wu(262_144));
        let lb = number::Rational::from(10_i128);
        let r0 = regime::SearchRegime::from_epoch_state(None, Some(&lb), &m, &ledger, cfg);
        assert_eq!(r0.incumbent_state(), regime::IncumbentState::Absent);
        assert!(r0.steering().primal_urgency >= cfg.primal_urgency_absent_floor);
        assert!(r0.primal_stall_ema() > 0.75);

        // Consecutive misses smoothly raise primal stall past K = 4 without clamping at a hard step.
        let mut prev_stall = r0.primal_stall_ema();
        for _ in 0..8 {
            ledger.record(heur::LedgerDelta::new(
                crate::policy::HeuristicSlot::new(1).expect("slot"),
                wu(512),
                heur::SlotOutcome::NoSolution,
                0,
            ));
            let rk = regime::SearchRegime::from_epoch_state(None, Some(&lb), &m, &ledger, cfg);
            assert!(rk.primal_stall_ema() > prev_stall);
            prev_stall = rk.primal_stall_ema();
        }
    }

    #[test]
    fn non_default_regime_config_fields_all_steer_outputs() {
        let wu = clock::DetClock::work_units_to_sub_ticks;
        let ledger = heur::HeuristicLedger::new();
        let mut m = metrics::Metrics::new();
        m.record_phase(metrics::Phase::NodeLp, wu(32_768));

        // 1. `stall_half_life_sub_ticks` controls how quickly `primal_stall_ema` rises.
        let fast_cfg = regime::RegimeConfig {
            stall_half_life_sub_ticks: wu(8_192),
            ..regime::RegimeConfig::default()
        };
        let slow_cfg = regime::RegimeConfig {
            stall_half_life_sub_ticks: wu(262_144),
            ..regime::RegimeConfig::default()
        };
        let r_fast = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(200.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            fast_cfg,
        );
        let r_slow = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(200.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            slow_cfg,
        );
        assert!(r_fast.primal_stall_ema() > r_slow.primal_stall_ema());

        // 2. `min_aggressiveness` and `max_aggressiveness` bound steering aggressiveness cleanly.
        let aggr_cfg = regime::RegimeConfig {
            min_aggressiveness: 0.65,
            max_aggressiveness: 3.50,
            ..regime::RegimeConfig::default()
        };
        let r_closed = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(100.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            aggr_cfg,
        );
        let r_wide = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(100_000.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            aggr_cfg,
        );
        let r_wide_def = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(100_000.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            regime::RegimeConfig::default(),
        );
        assert!((r_closed.steering().aggressiveness - 0.65).abs() < 1e-12);
        assert!(r_wide.steering().aggressiveness > r_wide_def.steering().aggressiveness);
        assert!(r_wide.steering().aggressiveness > 2.20);
        assert!(r_wide.steering().aggressiveness <= 3.50 + 1e-12);

        // 3. `primal_urgency_absent_floor` sets the minimum primal urgency when Absent.
        let m_zero = metrics::Metrics::new();
        let low_floor = regime::RegimeConfig {
            primal_urgency_absent_floor: 0.45,
            ..regime::RegimeConfig::default()
        };
        let high_floor = regime::RegimeConfig {
            primal_urgency_absent_floor: 0.96,
            ..regime::RegimeConfig::default()
        };
        let r_low = regime::SearchRegime::from_f64_bounds_and_metrics(
            None,
            None,
            Some(10.0),
            &m_zero,
            &ledger,
            low_floor,
        );
        let r_high = regime::SearchRegime::from_f64_bounds_and_metrics(
            None,
            None,
            Some(10.0),
            &m_zero,
            &ledger,
            high_floor,
        );
        assert!((r_low.steering().primal_urgency - 0.45).abs() < 1e-12);
        assert!((r_high.steering().primal_urgency - 0.96).abs() < 1e-12);

        // 4. `weight_floor` clamps `[primal_weight, dual_weight]` to `[weight_floor, 1 - weight_floor]`.
        let wf_cfg = regime::RegimeConfig {
            weight_floor: 0.35,
            ..regime::RegimeConfig::default()
        };
        let r_wf_closed = regime::SearchRegime::from_f64_bounds_and_metrics(
            Some(100.0),
            Some(0),
            Some(100.0),
            &m,
            &ledger,
            wf_cfg,
        );
        let r_wf_absent = regime::SearchRegime::from_f64_bounds_and_metrics(
            None,
            None,
            Some(10.0),
            &m,
            &ledger,
            wf_cfg,
        );
        assert!((r_wf_closed.steering().primal_weight - 0.35).abs() < 1e-12);
        assert!((r_wf_closed.steering().dual_weight - 0.65).abs() < 1e-12);
        assert!((r_wf_absent.steering().primal_weight - 0.65).abs() < 1e-12);
        assert!((r_wf_absent.steering().dual_weight - 0.35).abs() < 1e-12);
    }
}
