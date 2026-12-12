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

/// Holt smoothing parameters `(α, β)` of one measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Smoothing {
    /// Level weight `α` in `(0, 1)`.
    pub(crate) level: f64,
    /// Trend weight `β` in `(0, 1)`.
    pub(crate) trend: f64,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: u64,
    value: f64,
    total: f64,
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
}

/// Work-indexed time series of one progress measure with its Holt fit.
#[derive(Clone, Debug)]
pub(crate) struct Series {
    smoothing: Smoothing,
    target: f64,
    quantum: u64,
    points: Vec<Point>,
    level: f64,
    trend: f64,
    last: Option<(u64, f64)>,
}

impl Series {
    /// Empty series of a measure that reaches `target` when the tree closes.
    pub(crate) const fn new(smoothing: Smoothing, target: f64) -> Self {
        Self {
            smoothing,
            target,
            quantum: 1,
            points: Vec::new(),
            level: 0.0,
            trend: 0.0,
            last: None,
        }
    }

    /// Records `value` observed at `work` sub-ticks since the tree began. Observations must not
    /// go back in work; a repeated `work` replaces the pending value.
    pub(crate) fn observe(&mut self, work: u64, value: f64) {
        if !value.is_finite() {
            return;
        }
        let Some((last_work, last_value)) = self.last else {
            self.last = Some((work, value));
            if work > 0 {
                self.push(work, value);
            }
            return;
        };
        if work <= last_work {
            if work == last_work {
                self.last = Some((work, value));
            }
            return;
        }
        while self
            .points
            .len()
            .saturating_add(self.pending(last_work, work))
            > CAPACITY
            && self.compress()
        {}
        let span = (work - last_work) as f64;
        let first = last_work / self.quantum + 1;
        for step in first..=work / self.quantum {
            let at = step.saturating_mul(self.quantum);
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
        let span = (last.at as f64 / reference.at as f64).log2();
        let revision = (last.total.log2() - reference.total.log2()).abs() / span;

        Some(Forecast {
            total: last.total,
            revision,
        })
    }

    fn pending(&self, last_work: u64, work: u64) -> usize {
        usize::try_from(work / self.quantum - last_work / self.quantum).unwrap_or(usize::MAX)
    }

    /// Doubles the grid spacing, keeping the points on the coarser grid, and refits.
    fn compress(&mut self) -> bool {
        let Some(quantum) = self.quantum.checked_mul(2) else {
            return false;
        };
        self.quantum = quantum;
        let kept: Vec<(u64, f64)> = self
            .points
            .iter()
            .filter(|p| p.at % quantum == 0)
            .map(|p| (p.at, p.value))
            .collect();
        self.points.clear();
        for (at, value) in kept {
            self.push(at, value);
        }

        true
    }

    fn push(&mut self, at: u64, value: f64) {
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
        let total = self.total_at(at);
        self.points.push(Point { at, value, total });
    }

    /// Total work at which the fitted line reaches the target, or twice `at` without a trend
    /// towards it.
    fn total_at(&self, at: u64) -> f64 {
        let gap = self.target - self.level;
        let elapsed = at as f64;
        if gap * self.trend > 0.0 {
            let total = elapsed + gap / self.trend * self.quantum as f64;
            if total.is_finite() {
                return total;
            }
        }

        2.0 * elapsed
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
        assert!(s.points.iter().all(|p| p.at % s.quantum == 0));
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
        assert!(s.forecast().is_some());
    }
}
