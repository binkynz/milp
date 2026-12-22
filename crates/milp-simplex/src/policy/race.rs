//! Policy of the race between the simplex and barrier methods on cold solves.

/// Whether a cold [`Method::Auto`](super::Method::Auto) solve may race the interior-point method
/// against the selected simplex engine.
///
/// The race changes only which certified basis a solve ends on. Warm solves never race.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RacePolicy {
    /// The selected simplex engine always solves alone.
    Off,
    /// The barrier joins once the simplex has worked as long as the barrier is expected to.
    Auto(RaceBudget),
}

impl Default for RacePolicy {
    fn default() -> RacePolicy {
        RacePolicy::Auto(RaceBudget::default())
    }
}

/// When the barrier joins a race and how finely the arms alternate, all relative to measured or
/// estimated work, never to what the caller has left to spend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaceBudget {
    /// Work units the simplex works alone on any model before the normal equations are analysed.
    pub solo_work: u32,
    /// Passes over the model it works alone on top of [`RaceBudget::solo_work`].
    pub solo_passes: u32,
    /// Largest share of the simplex work so far that posing and analysing may take in all, meant
    /// to lie in `0.0..=1.0`. An analysis that does not fit is tried again each time the simplex
    /// work doubles; at `0.0`, below it or at NaN none is tried, and above `1.0` the analysis may
    /// outweigh the simplex.
    pub analysis_share: f64,
    /// Estimated steps a barrier solve and its basis recovery are expected to be worth. The
    /// simplex works alone for as long, so heavy fill keeps the barrier out.
    pub steps: u32,
    /// Epochs the expected barrier work is cut into; `0` counts as `1`.
    pub epochs: u32,
}

impl Default for RaceBudget {
    fn default() -> RaceBudget {
        RaceBudget {
            solo_work: 200_000,
            solo_passes: 1_024,
            analysis_share: 0.05,
            steps: 64,
            epochs: 16,
        }
    }
}
