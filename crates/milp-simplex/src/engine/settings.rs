//! Solver configuration, perturbation/hypersparsity switches, sampling, and dual rules.
//!
//! Group solver tolerances and dual-simplex rule switches under one Settings struct, keeping non-default rules for checks and measurements.

use crate::engine::tolerance;

/// Configuration passed to [`crate::engine::Engine::new`].
///
/// [`Settings::default`] selects the standard measured configuration. Non-default rule switches
/// alter only which basis trajectory is followed, never the soundness of exact bounds or
/// certificates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Scaled-space numerical tolerances.
    pub tolerances: tolerance::Tolerances,
    /// Whether anti-degeneracy cost perturbation is enabled.
    pub perturbation: Perturbation,
    /// Whether hypersparse FTRAN/BTRAN routing is enabled.
    pub hypersparsity: Hypersparsity,
    /// Diagnostic exact-weight sampling frequency.
    pub diagnostics: Sampling,
    /// Dual simplex pivoting, pricing, refactorization, and cycle-guard rules.
    pub dual: DualRules,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            tolerances: tolerance::Tolerances::default(),
            perturbation: Perturbation::On,
            hypersparsity: Hypersparsity::On,
            diagnostics: Sampling::Off,
            dual: DualRules::default(),
        }
    }
}

/// Controls whether anti-degeneracy cost perturbation is applied during dual simplex solves.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Perturbation {
    /// Perturb working costs to break dual degeneracy (true costs are restored before acceptance).
    #[default]
    On,
    /// Keep true working costs throughout the solve.
    Off,
}

/// Controls whether FTRAN and BTRAN use hypersparse reachability traversal.
///
/// Both modes produce bit-identical numerical results; only touched work counts differ.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Hypersparsity {
    /// Use reachability-guided hypersparse solves when density is low.
    #[default]
    On,
    /// Sweep the full factor on every FTRAN and BTRAN.
    Off,
}

/// Controls diagnostic exact-weight sampling recorded into
/// [`crate::counter::diagnostics::TraceHistograms::sample_error`].
///
/// Pure measurement; changes no pivot, route, or work counter.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Sampling {
    /// Do not sample exact weights.
    #[default]
    Off,
    /// Sample a fixed deterministic subset of positions every `64` pivots.
    On,
    /// Sample a fixed deterministic subset of positions after every pivot.
    EveryPivot,
}

impl Sampling {
    // The pivots between samples, None with the sample off.
    pub(crate) fn interval(self) -> Option<u64> {
        match self {
            Sampling::Off => None,
            Sampling::On => Some(tolerance::SAMPLE_INTERVAL),
            Sampling::EveryPivot => Some(1),
        }
    }
}

/// Configurable dual simplex rule switches beyond numerical tolerances.
///
/// [`DualRules::default`] selects [`Window::Kept`], [`Devex::Account`], [`Trigger::UpdateLimit`],
/// [`Chuzr::Gauged`], [`Raise::Steps`], [`Crash::Off`], and [`Scaling::BoxRow`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DualRules {
    /// Cycle-guard window behavior across basis refactorizations.
    pub cycle: Window,
    /// Steepest-edge vs. Devex pricing weight strategy.
    pub devex: Devex,
    /// Routine basis refactorization schedule.
    pub refactor: Trigger,
    /// Leaving-row (CHUZR) selection data structure.
    pub chuzr: Chuzr,
    /// Stall rule governing when cost perturbation spread is raised.
    pub raise: Raise,
    /// Initial basis selection strategy when creating a fresh engine.
    pub crash: Crash,
    /// Matrix scaling strategy used when constructing the solver scaling.
    pub scaling: Scaling,
}

/// Matrix scaling strategy used when constructing the scaled LP model.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scaling {
    /// Wide-box column scaling followed by a single power-of-two row pass.
    #[default]
    BoxRow,
    /// Deterministic four-pass alternating power-of-two row and column matrix equilibration
    /// whenever the `BoxRow`-scaled matrix row spread exceeds four binary exponents.
    Equilibrated,
}

/// Initial basis selection strategy when starting a solve from scratch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Crash {
    /// Start from the all-logical (slack) basis.
    #[default]
    Off,
    /// Build a deterministic lower-triangular structural basis before starting simplex, falling
    /// back once to the slack basis if initial factorization or residual verification fails at
    /// pivot zero.
    Triangular,
    /// Use [`Crash::Triangular`] when triangular singleton peeling places at least one quarter
    /// of the basis rows structurally, and [`Crash::Off`] otherwise.
    Auto,
}

/// Controls whether leaving-row selection scans infeasible rows or ranks them in a heap.
///
/// Both variants select the exact same leaving row on every pivot; only
/// [`crate::counter::LinearTouched::chuzr`] differs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Chuzr {
    /// Adaptively switch between linear scan (with shortlist) and candidate heap using measured
    /// empirical work.
    #[default]
    Gauged,
    /// Always select leaving rows via the ranked heap regardless of basis size.
    Ranked,
}

/// Selects between dual steepest-edge weights and Devex reference weights.
///
/// Weights only steer leaving-row choice and never affect exact bounds or certificates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Devex {
    /// Use dual steepest-edge weights throughout.
    Off,
    /// Use Devex reference weights throughout (skipping the steepest-edge update FTRAN).
    Always,
    /// Adaptively switch between steepest edge and Devex based on pivot-work accounting,
    /// recalling steepest edge if Devex stalls or strict recovery runs.
    #[default]
    Account,
    /// Like [`Devex::Account`], also switching to Devex while pivot rows remain dense.
    Rows,
}

/// Controls how a perturbed solve detects stalling before raising the perturbation spread.
///
/// [`Raise::default`] selects [`Raise::Steps`], avoiding per-pivot working-objective sweeps while
/// perturbation is active. Changes only working-cost scheduling; true costs are restored before
/// acceptance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Raise {
    /// Raise after `stall_pivots` consecutive pivots without working-objective increase.
    Objective,
    /// Raise after `stall_pivots` consecutive zero-step dual pivots (skipping per-pivot
    /// working-objective sweeps).
    #[default]
    Steps,
}

/// Selects when routine basis refactorizations occur.
///
/// Both variants read factor sizes only, preserving identical trajectories regardless of
/// [`Hypersparsity`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Trigger {
    /// Refactorize after a fixed update count.
    #[default]
    UpdateLimit,
    /// Scale the maximum update ceiling with row count and refactorize earlier once average
    /// work per update stops decreasing.
    Amortised,
}

impl Trigger {
    // The update count a solve starts with on a basis of `rows` rows.
    pub(crate) fn limit(self, rows: u32) -> u32 {
        match self {
            Trigger::UpdateLimit => tolerance::UPDATE_LIMIT,
            Trigger::Amortised => (rows / tolerance::UPDATE_LIMIT_ROWS)
                .clamp(tolerance::UPDATE_LIMIT, tolerance::UPDATE_LIMIT_MAX),
        }
    }
}

/// Controls whether the cycle guard retains recent basis fingerprints across routine
/// refactorizations of the same basis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// Keep the recent-basis window across refactorizations that leave the basis unchanged.
    #[default]
    Kept,
    /// Clear the recent-basis window on every refactorization.
    Reset,
}

#[cfg(test)]
mod tests {
    use std::hash::{DefaultHasher, Hash, Hasher};

    use crate::engine::settings;

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn settings_enum_defaults_match_settings_default() {
        let defaults = settings::Settings::default();
        assert_eq!(settings::Perturbation::default(), defaults.perturbation);
        assert_eq!(settings::Hypersparsity::default(), defaults.hypersparsity);
        assert_eq!(settings::Sampling::default(), defaults.diagnostics);
        assert_eq!(settings::Raise::default(), settings::Raise::Steps);
        assert_eq!(defaults.dual.raise, settings::Raise::Steps);
        assert_eq!(settings::Devex::default(), settings::Devex::Account);
        assert_eq!(defaults.dual.devex, settings::Devex::Account);
    }

    #[test]
    fn settings_enums_implement_hash_consistently() {
        assert_ne!(
            hash_of(&settings::Chuzr::Gauged),
            hash_of(&settings::Chuzr::Ranked)
        );
        assert_ne!(
            hash_of(&settings::Window::Kept),
            hash_of(&settings::Window::Reset)
        );
        assert_ne!(
            hash_of(&settings::Raise::Objective),
            hash_of(&settings::Raise::Steps)
        );
        assert_ne!(
            hash_of(&settings::Crash::Off),
            hash_of(&settings::Crash::Triangular)
        );
        assert_ne!(
            hash_of(&settings::Crash::Off),
            hash_of(&settings::Crash::Auto)
        );
        assert_ne!(
            hash_of(&settings::Crash::Triangular),
            hash_of(&settings::Crash::Auto)
        );
        assert_ne!(
            hash_of(&settings::Scaling::BoxRow),
            hash_of(&settings::Scaling::Equilibrated)
        );
        assert_ne!(
            hash_of(&settings::Perturbation::On),
            hash_of(&settings::Perturbation::Off)
        );
        assert_ne!(
            hash_of(&settings::Hypersparsity::On),
            hash_of(&settings::Hypersparsity::Off)
        );
        assert_ne!(
            hash_of(&settings::Sampling::Off),
            hash_of(&settings::Sampling::On)
        );
        assert_ne!(
            hash_of(&settings::Sampling::Off),
            hash_of(&settings::Sampling::EveryPivot)
        );
        assert_ne!(
            hash_of(&settings::Sampling::On),
            hash_of(&settings::Sampling::EveryPivot)
        );
        assert_eq!(
            hash_of(&settings::Sampling::On),
            hash_of(&settings::Sampling::On)
        );

        let default_rules = settings::DualRules::default();
        let ranked_rules = settings::DualRules {
            chuzr: settings::Chuzr::Ranked,
            ..default_rules
        };
        assert_eq!(
            hash_of(&default_rules),
            hash_of(&settings::DualRules::default())
        );
        assert_ne!(hash_of(&default_rules), hash_of(&ranked_rules));
    }
}
