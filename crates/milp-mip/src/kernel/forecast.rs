//! Double exponential smoothing of a tree progress measure over deterministic work.
//!
//! A [`Series`] samples one measure on a uniform work grid, linearly interpolating between the
//! barrier observations, and fits Holt's level/trend recursion (Holt, C. C. (1957). Forecasting
//! seasonals and trends by exponentially weighted moving averages. ONR Memorandum 52; reprinted
//! 2004 in International Journal of Forecasting 20(1)):
//! `q_t = α y_t + (1 - α)(q_{t-1} + s_{t-1})`, `s_t = β (q_t - q_{t-1}) + (1 - β) s_{t-1}`,
//! initialised with `q_1 = y_1`, `s_1 = y_1 - y_0`. The forecast completes when the linear
//! extrapolation `q + h s` reaches the measure's terminal value, after `h = (target - q) / s` grid
//! steps; a trend of zero or of the wrong sign forecasts twice the elapsed work.
//!
//! The grid uses the adaptive resolution of Hendel, G., Anderson, D., Le Bodic, P., & Pfetsch,
//! M. E. (2022). Estimating the size of branch-and-bound trees. INFORMS Journal on Computing
//! 34(2): a series holds at most [`CAPACITY`] points; when full, the grid spacing doubles, every
//! second point is kept and the fit is recomputed. The series therefore always spans the whole
//! elapsed work at between `CAPACITY / 2` and `CAPACITY` points, which makes the smoothing
//! parameters scale-free. Their capacity and per-measure `(α, β)` are the values calibrated in
//! that paper (§6.3, Table 2) for series indexed by leaves at the same capacity; here a grid step
//! is a fixed slice of work, so the forecast horizon `h` converts to remaining work directly.
//! Compression costs `O(CAPACITY)` at most once per doubling of the elapsed work, so updates are
//! `O(1)` amortised in the tree size.

/// Grid points held before the resolution halves (Hendel et al. 2022, §6.3).
const CAPACITY: usize = 1024;

/// Largest power of two at most `n` (floored at `1`).
const fn prev_pow2(n: u64) -> u64 {
    if n == 0 {
        1
    } else {
        1_u64 << (63 - n.leading_zeros())
    }
}

/// Returns `true` iff `a` and `b` are nonzero and share the same sign, without multiplying.
const fn same_nonzero_sign(a: f64, b: f64) -> bool {
    (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0)
}

/// Holt smoothing parameters `(α, β)` of one measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Smoothing {
    /// Level weight `α` in `(0, 1)`.
    pub(crate) level: f64,
    /// Trend weight `β` in `(0, 1)`.
    pub(crate) trend: f64,
}

/// Whether a forecast comes from a Holt trend toward the target or the twice-elapsed-work
/// fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForecastKind {
    /// Extrapolated from a Holt trend toward the target (or already at/past the target).
    Trend,
    /// Stalled or diverging trend falling back to twice the elapsed work.
    Fallback,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: u64,
    value: f64,
    total: f64,
    kind: ForecastKind,
}

/// One measure's forecast of the total tree work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Forecast {
    /// Forecast total tree work, in sub-ticks since the tree began.
    pub(crate) total: f64,
    /// Revision of the forecast total over the last half of the series, in bits per doubling of
    /// the elapsed work: `|Δ log2 T̂| / Δ log2 w`. A forecast that held scores `0`; the
    /// twice-the-work fallback scores `1`.
    pub(crate) revision: f64,
    /// Whether this forecast is a genuine trend or a twice-work fallback.
    pub(crate) kind: ForecastKind,
}

/// Work-indexed time series of one progress measure with its Holt fit.
#[derive(Clone, Debug)]
pub(crate) struct Series {
    smoothing: Smoothing,
    target: f64,
    origin: Option<u64>,
    quantum: u64,
    points: Vec<Point>,
    level: f64,
    trend: f64,
    initial_gap: Option<f64>,
    prev_fit: Option<(f64, f64, Option<f64>)>,
    last: Option<(u64, f64)>,
}

impl Series {
    /// Empty series of a measure that reaches `target` when the tree closes.
    pub(crate) const fn new(smoothing: Smoothing, target: f64) -> Self {
        Self {
            smoothing,
            target,
            origin: None,
            quantum: 1,
            points: Vec::new(),
            level: 0.0,
            trend: 0.0,
            initial_gap: None,
            prev_fit: None,
            last: None,
        }
    }

    /// Records `value` observed at `work` sub-ticks since the tree began. Observations must not
    /// go back in work; a repeated `work` replaces the pending value and updates the latest point
    /// if it lies on `work`.
    pub(crate) fn observe(&mut self, work: u64, value: f64) {
        if !value.is_finite() {
            return;
        }
        let Some((last_work, last_value)) = self.last else {
            self.last = Some((work, value));
            if work > 0 {
                self.origin = Some(work);
                self.push(work, value);
            }
            return;
        };
        if work < last_work {
            return;
        }
        if work == last_work {
            self.last = Some((work, value));
            if self.points.last().is_some_and(|p| p.at == work)
                && let Some((level, trend, initial_gap)) = self.prev_fit
            {
                let _ = self.points.pop();
                self.level = level;
                self.trend = trend;
                self.initial_gap = initial_gap;
                self.push(work, value);
            }
            return;
        }
        let Some(origin) = self.origin else {
            self.origin = Some(work);
            self.last = Some((work, value));
            self.push(work, value);
            return;
        };
        let cur_off = work.saturating_sub(origin);
        if self.points.len() == 1 && last_work == origin && cur_off > 0 {
            self.quantum = prev_pow2((cur_off / 16).max(1));
        }
        let last_off = last_work.saturating_sub(origin);
        while self
            .points
            .len()
            .saturating_add(self.pending(last_off, cur_off))
            > CAPACITY
            && self.compress()
        {}
        let span = (work - last_work) as f64;
        let first = last_off / self.quantum + 1;
        for step in first..=cur_off / self.quantum {
            let at = origin.saturating_add(step.saturating_mul(self.quantum));
            let t = at.saturating_sub(last_work) as f64 / span;
            self.push(at, last_value + t * (value - last_value));
        }
        self.last = Some((work, value));
    }

    /// Forecast at the latest grid point, with its revision since half the elapsed work ago;
    /// `None` until the series spans two points.
    pub(crate) fn forecast(&self) -> Option<Forecast> {
        let last = self.points.last()?;
        let half = last.at / 2;
        let start = self.points.partition_point(|p| p.at < half);
        let reference = self.points.get(start)?;
        if reference.at >= last.at {
            return None;
        }
        if last.kind == ForecastKind::Fallback {
            let elapsed = self.last.map_or(last.at, |(w, _)| w) as f64;
            return Some(Forecast {
                total: 2.0 * elapsed,
                revision: 1.0,
                kind: ForecastKind::Fallback,
            });
        }
        let span = (last.at as f64 / reference.at as f64).log2();
        if !span.is_finite() || span <= 0.0 || last.total <= 0.0 || reference.total <= 0.0 {
            return None;
        }
        let raw_revision = (last.total / reference.total).log2().abs() / span.max(1.0);
        let revision = if reference.kind == ForecastKind::Fallback {
            raw_revision.max(1.0)
        } else {
            raw_revision
        };
        if !revision.is_finite() {
            return None;
        }

        Some(Forecast {
            total: last.total,
            revision,
            kind: ForecastKind::Trend,
        })
    }

    fn pending(&self, last_off: u64, cur_off: u64) -> usize {
        usize::try_from(cur_off / self.quantum - last_off / self.quantum).unwrap_or(usize::MAX)
    }

    /// Doubles the grid spacing, keeping the points aligned to `origin`, and refits.
    fn compress(&mut self) -> bool {
        let Some(origin) = self.origin else {
            return false;
        };
        let Some(quantum) = self.quantum.checked_mul(2) else {
            return false;
        };
        self.quantum = quantum;
        let kept: Vec<(u64, f64)> = self
            .points
            .iter()
            .filter(|p| p.at.saturating_sub(origin).is_multiple_of(quantum))
            .map(|p| (p.at, p.value))
            .collect();
        self.points.clear();
        self.prev_fit = None;
        self.initial_gap = None;
        for (at, value) in kept {
            self.push(at, value);
        }

        true
    }

    fn push(&mut self, at: u64, value: f64) {
        self.prev_fit = Some((self.level, self.trend, self.initial_gap));
        let Smoothing { level: a, trend: b } = self.smoothing;
        match self.points.last() {
            None => {
                self.level = value;
                self.trend = 0.0;
            }
            Some(prev) if self.points.len() == 1 => {
                self.level = value;
                self.trend = value - prev.value;
            }
            Some(_) => {
                let prev_level = self.level;
                self.level = a * value + (1.0 - a) * (self.level + self.trend);
                self.trend = b * (self.level - prev_level) + (1.0 - b) * self.trend;
            }
        }
        if self.initial_gap.is_none() {
            let g0 = self.target - value;
            if g0.is_finite() && g0 != 0.0 {
                self.initial_gap = Some(g0);
            }
        }
        let (total, kind) = self.total_at(at);
        self.points.push(Point {
            at,
            value,
            total,
            kind,
        });
    }

    /// Total work at which the fitted line reaches the target, `at` once the level reaches or
    /// overshoots the target, or twice `at` without a trend towards it.
    fn total_at(&self, at: u64) -> (f64, ForecastKind) {
        let gap = self.target - self.level;
        let elapsed = at as f64;
        if !gap.is_finite() {
            return (2.0 * elapsed, ForecastKind::Fallback);
        }
        if gap == 0.0
            || self
                .initial_gap
                .is_some_and(|g0| !same_nonzero_sign(g0, gap))
        {
            return (elapsed, ForecastKind::Trend);
        }
        if same_nonzero_sign(gap, self.trend) {
            let total = elapsed + (gap / self.trend) * self.quantum as f64;
            if total.is_finite() {
                return (total, ForecastKind::Trend);
            }
        }

        (2.0 * elapsed, ForecastKind::Fallback)
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::forecast;

    const SMOOTH: forecast::Smoothing = forecast::Smoothing {
        level: 0.65,
        trend: 0.15,
    };

    #[test]
    fn linear_measures_forecast_their_completion_exactly_across_scales() {
        for total in [100_u64, 10_000, 1_000_000, 1 << 40] {
            for barriers in [3_u64, 10, 100, 5_000] {
                let mut s = forecast::Series::new(SMOOTH, 1.0);
                for i in 1..barriers {
                    let w = total * i / barriers;
                    s.observe(w, w as f64 / total as f64);
                }
                let f = s.forecast();
                let got = f.map_or(0.0, |f| f.total);
                assert!(
                    (got / total as f64 - 1.0).abs() < 1e-6,
                    "{total} {barriers} {f:?}"
                );
                assert!(barriers < 10 || f.is_some_and(|f| f.revision < 1e-6));
                assert!(s.points.len() <= forecast::CAPACITY);
            }
        }
    }

    #[test]
    fn decreasing_targets_and_stalls_fall_back_to_twice_the_work() {
        let mut down = forecast::Series::new(SMOOTH, 0.0);
        for w in 1..=50_u64 {
            down.observe(w * 10, 1.0 - w as f64 / 100.0);
        }
        let got = down.forecast().map_or(0.0, |f| f.total);
        assert!((got - 1000.0).abs() < 1e-6, "{got}");

        let mut flat = forecast::Series::new(SMOOTH, 1.0);
        for w in 1..=50_u64 {
            flat.observe(w * 10, 0.25);
        }
        let f = flat.forecast();
        assert_eq!(f.map(|f| f.total), Some(1000.0));
        // Twice the work, revised in step with it.
        assert!(f.is_some_and(|f| (f.revision - 1.0).abs() < 1e-9));

        // A measure that speeds up halfway revises its forecast down.
        let mut fast = forecast::Series::new(SMOOTH, 1.0);
        for w in 1..=100_u64 {
            let y = if w <= 50 {
                w as f64 / 400.0
            } else {
                0.125 + (w - 50) as f64 / 100.0
            };
            fast.observe(w * 10, y);
        }
        let f = fast.forecast();
        assert!(
            f.is_some_and(|f| f.revision > 1.0 && f.total < 2000.0),
            "{f:?}"
        );
    }

    #[test]
    fn resolution_doubles_and_keeps_aligned_points() {
        let mut s = forecast::Series::new(SMOOTH, 1.0);
        for w in 1..=10_000_u64 {
            s.observe(w * 3, 0.0);
        }
        assert!(s.points.len() <= forecast::CAPACITY);
        assert!(s.points.len() >= forecast::CAPACITY / 2);
        let origin = s.origin.expect("origin set");
        assert!(
            s.points
                .iter()
                .all(|p| (p.at - origin).is_multiple_of(s.quantum))
        );
        // One huge jump compresses repeatedly without exceeding the capacity.
        s.observe(u64::MAX / 2, 0.5);
        assert!(s.points.len() <= forecast::CAPACITY);
        assert!(s.forecast().is_some());
    }

    #[test]
    fn repeated_or_backward_work_and_non_finite_values_are_ignored() {
        let mut s = forecast::Series::new(SMOOTH, 1.0);
        s.observe(10, 0.1);
        s.observe(10, 0.2);
        s.observe(5, 0.9);
        s.observe(20, f64::NAN);
        assert!(s.forecast().is_none());
        s.observe(20, 0.3);
        assert_eq!(s.last, Some((20, 0.3)));
        assert_eq!(s.points.first().map(|p| p.value), Some(0.2));
        assert!(s.forecast().is_some());
    }

    #[test]
    fn real_scale_barriers_retain_first_point_and_holt_smoothing_memory() {
        for step in [10_000_u64, 500_000, 5_000_000] {
            for odd_offset in [0_u64, 1, 7] {
                let work0 = step + odd_offset;
                let mut s = forecast::Series::new(SMOOTH, 1.0);
                // Accelerating quadratic progress over 8 real-scale barriers: Holt smoothing must
                // remember earlier slower steps rather than collapsing into a 2-point secant.
                let barriers = 8_u64;
                let mut prev = (work0, 0.0_f64);
                for i in 0..barriers {
                    let w = work0 + i * step;
                    let frac = (i as f64) / (barriers as f64);
                    let y = frac * frac;
                    s.observe(w, y);
                    if i == 1 {
                        assert!(
                            s.points.len() <= 32,
                            "step={step} must not flood collinear points: {}",
                            s.points.len()
                        );
                    }
                    if i + 1 == barriers {
                        prev = (w - step, ((i - 1) as f64 / barriers as f64).powi(2));
                    }
                }
                assert_eq!(s.points.first().map(|p| p.at), Some(work0));
                let f = s.forecast().expect("forecast");
                assert_eq!(f.kind, forecast::ForecastKind::Trend);
                // Compare against a memoryless 2-point secant between the last two barriers: since
                // progress accelerated, remembered slower history predicts strictly later closure.
                let last_w = work0 + (barriers - 1) * step;
                let last_y = ((barriers - 1) as f64 / barriers as f64).powi(2);
                let secant_slope = (last_y - prev.1) / (last_w - prev.0) as f64;
                let secant_total = last_w as f64 + (1.0 - last_y) / secant_slope;
                assert!(
                    f.total > secant_total,
                    "step={step} odd={odd_offset}: Holt total {} should reflect earlier slower steps (> secant {secant_total})",
                    f.total
                );
            }
        }
    }

    #[test]
    fn holt_overshoot_clamps_total_to_elapsed_for_increasing_and_decreasing_targets() {
        for scale in [10_u64, 1_000, 1_000_000] {
            let mut inc = forecast::Series::new(SMOOTH, 1.0);
            for i in 1..=6_u64 {
                let y = match i {
                    1 => 0.1,
                    2 => 0.35,
                    3 => 0.65,
                    4 => 0.90,
                    5 => 0.99,
                    _ => 1.02,
                };
                inc.observe(i * scale, y);
            }
            let f_inc = inc.forecast().expect("inc forecast");
            assert_eq!(f_inc.kind, forecast::ForecastKind::Trend);
            assert!(
                (f_inc.total - (6 * scale) as f64).abs() <= scale as f64,
                "scale={scale}: {f_inc:?}"
            );
            assert!(f_inc.total <= (6 * scale) as f64 + 1e-6);

            let mut dec = forecast::Series::new(SMOOTH, 0.0);
            for i in 1..=6_u64 {
                let y = match i {
                    1 => 0.9,
                    2 => 0.65,
                    3 => 0.35,
                    4 => 0.10,
                    5 => 0.01,
                    _ => -0.02,
                };
                dec.observe(i * scale, y);
            }
            let f_dec = dec.forecast().expect("dec forecast");
            assert_eq!(f_dec.kind, forecast::ForecastKind::Trend);
            assert!(f_dec.total <= (6 * scale) as f64 + 1e-6);
        }
    }

    #[test]
    fn subnormal_gap_products_do_not_trigger_false_overshoot_or_fallback() {
        let mut s = forecast::Series::new(SMOOTH, 0.0);
        // At ~1e-170 scale, `g0 * gap` and `gap * trend` underflow to 0.0 in f64 while remaining
        // strictly nonzero and same-signed.
        s.observe(100, 1e-170);
        s.observe(200, 5e-171);
        let f = s.forecast().expect("forecast");
        assert_eq!(f.kind, forecast::ForecastKind::Trend);
        assert!(
            (f.total - 300.0).abs() < 1e-6,
            "expected extrapolation to 300.0, got {f:?}"
        );
    }

    #[test]
    fn overflowed_level_falls_back_instead_of_fake_overshoot() {
        let gap_smooth = forecast::Smoothing {
            level: 0.60,
            trend: 0.15,
        };
        let mut s = forecast::Series::new(gap_smooth, 0.0);
        s.observe(100, 0.0);
        for w in [200_u64, 300, 400, 500] {
            s.observe(w, 1e308);
        }
        let f = s.forecast().expect("forecast");
        assert_eq!(f.kind, forecast::ForecastKind::Fallback);
        assert_eq!(f.total, 1000.0);
    }

    #[test]
    fn large_first_jump_followed_by_smaller_steps_retains_fine_grid() {
        let mut s = forecast::Series::new(SMOOTH, 1.0);
        s.observe(100, 0.0);
        s.observe(10_000_100, 0.25);
        let initial_len = s.points.len();
        assert!((16..=32).contains(&initial_len), "len={initial_len}");
        // Subsequent smaller steps of 100_000 cross grid boundaries within 6 steps, not 400+.
        for k in 1..=10_u64 {
            s.observe(10_000_100 + k * 100_000, 0.25 + (k as f64) * 0.0025);
        }
        assert!(s.points.len() > initial_len);
    }

    #[test]
    fn short_span_linear_trend_caps_revision_divisor_while_tiny_slope_spikes() {
        let smooth = forecast::Smoothing {
            level: 0.5,
            trend: 0.5,
        };
        let mut clean = forecast::Series::new(smooth, 0.0);
        clean.observe(100, 10.0);
        clean.observe(102, 8.0);
        clean.observe(105, 5.0);
        let f_clean = clean.forecast().expect("clean forecast");
        assert_eq!(f_clean.kind, forecast::ForecastKind::Trend);
        assert!(f_clean.revision <= 1.0, "got {f_clean:?}");

        let mut erratic = forecast::Series::new(smooth, 0.0);
        erratic.observe(100, 100.0);
        erratic.observe(101, 100.0 - 1e-12);
        erratic.observe(102, 100.0 - 2e-12);
        let f_err = erratic.forecast().expect("erratic forecast");
        assert_eq!(f_err.kind, forecast::ForecastKind::Trend);
        assert!(f_err.revision > 10.0, "got {f_err:?}");
    }
}
