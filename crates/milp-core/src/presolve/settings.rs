//! Presolve configuration, size-based work caps, and column-stage toggles.
//!
//! # References
//!
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

/// Top-level primal presolve configuration controlling whether presolve runs, its size-based work
/// caps, and whether exact primal row-strengthening passes are enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether primal presolve runs and, when enabled, its size-based caps.
    pub mode: Mode,
    /// Whether exact primal row-strengthening passes run inside the presolve loop.
    pub strengthen: Strengthen,
}

impl Settings {
    /// Returns settings with primal presolve disabled.
    pub fn off() -> Settings {
        Settings {
            mode: Mode::Off,
            strengthen: Strengthen::Off,
        }
    }

    /// Returns settings with default primal presolve enabled and strengthening disabled.
    pub fn on() -> Settings {
        Settings {
            mode: Mode::On(Caps::default()),
            strengthen: Strengthen::Off,
        }
    }

    /// Returns settings with default primal presolve and exact row strengthening enabled.
    pub fn strengthened() -> Settings {
        Settings {
            mode: Mode::On(Caps::default()),
            strengthen: Strengthen::On,
        }
    }
}

/// Enable/disable switch for primal presolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Leave every problem unchanged and read nothing.
    Off,
    /// Run primal presolve under the supplied size-based caps.
    On(Caps),
}

/// Size-based work limits and acceptance threshold for primal presolve.
///
/// Caps depend strictly on problem size (never on a solve budget), so every solve budget that lets
/// presolve finish sees the same reduced problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Caps {
    rounds: u32,
    effort: u32,
    least: u32,
}

impl Caps {
    /// Creates caps limiting presolve to `rounds` rounds, `effort` passes over the problem's
    /// nonzeros, and requiring at least `least` thousandths of nonzeros removed to keep a plain
    /// reduction.
    pub fn new(rounds: u32, effort: u32, least: u32) -> Caps {
        Caps {
            rounds,
            effort,
            least,
        }
    }

    /// Returns the maximum number of presolve rounds.
    pub fn rounds(&self) -> u32 {
        self.rounds
    }

    /// Returns the maximum number of nonzero-matrix readings permitted across all rounds.
    pub fn effort(&self) -> u32 {
        self.effort
    }

    /// Returns the minimum share of nonzeros removed (in thousandths) required to keep a plain
    /// reduction.
    pub fn least(&self) -> u32 {
        self.least
    }

    /// Returns whether removing `removed` of `nonzeros` meets the acceptance threshold.
    pub fn enough(&self, removed: u64, nonzeros: u64) -> bool {
        u128::from(removed) * 1_000 >= u128::from(nonzeros) * u128::from(self.least)
    }

    /// Returns the maximum entry reads and writes permitted on a problem with `nonzeros` entries
    /// (at least one reading of a single entry).
    pub fn entries(&self, nonzeros: u64) -> u64 {
        nonzeros.max(1).saturating_mul(u64::from(self.effort))
    }
}

impl Default for Caps {
    // A row is read about twice per round, and a fixing reaches the rows it empties within a
    // few rounds; the caps leave room for that and stop a chain that creeps one unit per round.
    // A reduction of under 2% of the nonzeros (a few singleton rows) buys nothing measurable and
    // moves every method's path, so it is not kept.
    fn default() -> Caps {
        Caps {
            rounds: 32,
            effort: 24,
            least: 20,
        }
    }
}

/// Enable/disable switch for exact primal row-strengthening passes (implied-integer detection,
/// row GCD and integer RHS tightening, binary coefficient tightening, parallel row merging,
/// capped unit-pivot implied-free equality substitution, and binary probing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Strengthen {
    /// Disable row-strengthening passes.
    #[default]
    Off,
    /// Enable exact row-strengthening passes inside the primal presolve loop.
    On,
}

/// Enable/disable switch and scan multiplier for the column reduction stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Columns {
    /// Leave every problem unchanged and read nothing.
    Off,
    /// Run column passes, capping each pass to `reach` times the scanned rows' nonzeros.
    On {
        /// Multiplier on nonzero count bounding per-pass column comparisons.
        reach: u32,
    },
}

impl Columns {
    /// Returns the default enabled column-stage setting (`reach = 4`).
    pub fn on() -> Columns {
        Columns::On { reach: 4 }
    }

    /// Returns the maximum comparisons one column pass may perform on a problem with `nonzeros`
    /// entries, or `None` when disabled.
    pub fn scans(&self, nonzeros: u64) -> Option<u64> {
        match self {
            Columns::Off => None,
            Columns::On { reach } => Some(nonzeros.max(1).saturating_mul(u64::from(*reach))),
        }
    }
}

/// Enable/disable switch for multi-round exact lock-based dual fixing inside the column stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DualFix {
    /// Disable lock-based dual fixing.
    #[default]
    Off,
    /// Run lock-based dual fixing before the dominated and parallel column passes.
    On,
}
