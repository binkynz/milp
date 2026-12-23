//! Canonical solver component identifiers and deterministic ablation overrides.
//!
//! Provides finite [`enum_table::EnumIndex`] enums for presolve passes, cutting-plane
//! families, primal heuristic rules, and symmetry-breaking mechanisms, paired
//! with integer per-mille effort scaling via [`AblationOverrides`] so ablations
//! introduce zero floating-point drift.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use thiserror::Error;

use crate::kernel::dive;
use crate::kernel::enum_table;

/// Error returned when parsing a component identifier from text fails.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("unknown {kind} identifier: {value}")]
pub struct ParseComponentError {
    /// Category being parsed.
    pub kind: &'static str,
    /// Unrecognized input text.
    pub value: String,
}

macro_rules! impl_enum_codec {
    ($ty:ty, $kind:literal) => {
        impl enum_table::EnumIndex for $ty {
            const COUNT: usize = Self::COUNT;
            fn index(self) -> usize {
                Self::index(self)
            }
        }
        impl fmt::Display for $ty {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.name())
            }
        }
        impl FromStr for $ty {
            type Err = ParseComponentError;
            fn from_str(text: &str) -> Result<Self, Self::Err> {
                Self::ALL
                    .into_iter()
                    .find(|item| item.name() == text)
                    .ok_or_else(|| ParseComponentError {
                        kind: $kind,
                        value: text.to_owned(),
                    })
            }
        }
    };
}

macro_rules! define_indexed_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident ($kind:literal, $count:expr) {
            $( $(#[$vmeta:meta])* $variant:ident = $idx:expr => $label:literal ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis enum $name {
            $( $(#[$vmeta])* $variant, )+
        }
        impl $name {
            /// Total number of canonical variants.
            pub const COUNT: usize = $count;
            /// All canonical variants in dense index order.
            pub const ALL: [Self; Self::COUNT] = [$(Self::$variant),+];
            /// Returns the dense canonical index in `0..Self::COUNT`.
            #[must_use]
            pub const fn index(self) -> usize {
                match self { $(Self::$variant => $idx),+ }
            }
            /// Stable snake-case identifier.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => $label),+ }
            }
        }
        impl_enum_codec!($name, $kind);
    };
}

define_indexed_enum! {
    /// Canonical identifiers for live primal presolve passes.
    pub enum PresolveRuleId ("presolve rule", 12) {
        /// Bound-propagation, activity, and cardinality fixpoint cleanup.
        Clean = 0 => "clean",
        /// Multi-phase native indicator normalization and tightening.
        Indicator = 1 => "indicator",
        /// Linear coefficient tightening pass.
        TightenCoeff = 2 => "tighten_coeff",
        /// Parallel row detection and merging.
        ParallelRows = 3 => "parallel_rows",
        /// Equality substitution and Markowitz aggregation.
        SubstEq = 4 => "subst_eq",
        /// Parallel column detection and merging.
        ParallelCols = 5 => "parallel_cols",
        /// Dual lock fixing and dominance reduction.
        DualFix = 6 => "dual_fix",
        /// Clique and implication graph extraction.
        Clique = 7 => "clique",
        /// Generalized upper-bound linking over extracted cliques.
        LinkGubs = 8 => "link_gubs",
        /// Ranked binary/indicator switch probing and covering refutation.
        Probing = 9 => "probing",
        /// Strongly connected component equivalence harvesting on implications.
        ImplicationScc = 10 => "implication_scc",
        /// LP-free exact solving of trivial disconnected components.
        TrivialComponents = 11 => "trivial_components",
    }
}

define_indexed_enum! {
    /// Canonical identifiers for all nine live cutting-plane separator families.
    pub enum CutFamily ("cut family", 9) {
        /// Lifted 0-1 knapsack cover inequalities.
        Knapsack = 0 => "knapsack",
        /// Complemented mixed-integer rounding inequalities.
        Mir = 1 => "mir",
        /// Violated binary clique inequalities.
        Clique = 2 => "clique",
        /// Mod-2 `{0, 1/2}` Chvatal-Gomory cuts.
        ZeroHalf = 3 => "zerohalf",
        /// Lifted simple generalized flow cover inequalities.
        Flow = 4 => "flow",
        /// Strong Chvatal-Gomory rank-1 cuts.
        StrongCg = 5 => "strong_cg",
        /// Gomory mixed-integer cuts from simplex tableau rows.
        Gomory = 6 => "gomory",
        /// Implication and GUB-implied variable-bound cuts.
        Implied = 7 => "implied",
        /// Localized lift-and-project disjunctive CGLP cuts.
        Cglp = 8 => "cglp",
    }
}

define_indexed_enum! {
    /// Canonical identifiers for live symmetry-breaking mechanisms.
    pub enum SymmetryKind ("symmetry kind", 3) {
        /// Packing, partitioning, or full orbitope fixing.
        Orbitopal = 0 => "orbitopal",
        /// Static lexicographic ordering propagation.
        StaticLex = 1 => "static_lex",
        /// Dynamic orbital stabilizer fixing during tree search.
        DynamicOrbital = 2 => "dynamic_orbital",
    }
}

/// Canonical identifiers for all 25 live primal heuristic rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeurRuleId {
    /// Lock- and activity-guided LP solution rounding.
    Rounding,
    /// Multi-order lock/cost propagation fixing.
    LockFixing,
    /// Sparse multi-start shift-and-propagate constructor.
    Shift,
    /// Sparse binary implication and clique DAG constructor.
    DepGraph,
    /// Sparse partition/cover/packing implication DFS.
    RapidClique,
    /// Exact 1-opt coordinate interval sweep.
    IntervalSweep,
    /// Lagrangian set-covering surrogate heuristic.
    SetCover,
    /// Weighted-violation feasibility jump search.
    FeasibilityJump,
    /// Objective-aware cutoff jump search.
    CutoffJump,
    /// Two-stage linear feasibility pump.
    FeasibilityPump,
    /// Eight-arm LP-guided diving rule.
    Dive(dive::DiveArm),
    /// Relaxation-enforced neighborhood search prior to incumbents.
    Rens,
    /// Relaxation-induced neighborhood search.
    Rins,
    /// Multi-incumbent crossover neighborhood search.
    Crossover,
    /// Distance-induced neighborhood search.
    Dins,
    /// Asymmetric Hamming local branching.
    LocalBranching,
    /// Proximity search minimizing Hamming distance subject to cutoff.
    Proximity,
    /// End-of-search bounded solution polishing sub-MIP.
    Polish,
}

impl HeurRuleId {
    /// Total number of concrete primal heuristic rules.
    pub const COUNT: usize = 25;

    /// All canonical heuristic rules in dense index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Rounding,
        Self::LockFixing,
        Self::Shift,
        Self::DepGraph,
        Self::RapidClique,
        Self::IntervalSweep,
        Self::SetCover,
        Self::FeasibilityJump,
        Self::CutoffJump,
        Self::FeasibilityPump,
        Self::Dive(dive::DiveArm::Fractional),
        Self::Dive(dive::DiveArm::Coefficient),
        Self::Dive(dive::DiveArm::VectorLength),
        Self::Dive(dive::DiveArm::Linesearch),
        Self::Dive(dive::DiveArm::Guided),
        Self::Dive(dive::DiveArm::BasisRoom),
        Self::Dive(dive::DiveArm::Conflict),
        Self::Dive(dive::DiveArm::Pseudocost),
        Self::Rens,
        Self::Rins,
        Self::Crossover,
        Self::Dins,
        Self::LocalBranching,
        Self::Proximity,
        Self::Polish,
    ];

    /// Returns the dense canonical index in `0..Self::COUNT`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Rounding => 0,
            Self::LockFixing => 1,
            Self::Shift => 2,
            Self::DepGraph => 3,
            Self::RapidClique => 4,
            Self::IntervalSweep => 5,
            Self::SetCover => 6,
            Self::FeasibilityJump => 7,
            Self::CutoffJump => 8,
            Self::FeasibilityPump => 9,
            Self::Dive(arm) => 10 + arm.index(),
            Self::Rens => 18,
            Self::Rins => 19,
            Self::Crossover => 20,
            Self::Dins => 21,
            Self::LocalBranching => 22,
            Self::Proximity => 23,
            Self::Polish => 24,
        }
    }

    /// Stable snake-case rule identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounding => "rounding",
            Self::LockFixing => "lock_fixing",
            Self::Shift => "shift",
            Self::DepGraph => "dep_graph",
            Self::RapidClique => "rapid_clique",
            Self::IntervalSweep => "interval_sweep",
            Self::SetCover => "set_cover",
            Self::FeasibilityJump => "feasibility_jump",
            Self::CutoffJump => "cutoff_jump",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Dive(arm) => arm.name(),
            Self::Rens => "rens",
            Self::Rins => "rins",
            Self::Crossover => "crossover",
            Self::Dins => "dins",
            Self::LocalBranching => "local_branching",
            Self::Proximity => "proximity",
            Self::Polish => "polish",
        }
    }
}

impl_enum_codec!(HeurRuleId, "heuristic rule");

/// Unified identifier addressing any ablatable solver component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentId {
    /// Primal presolve pass.
    Presolve(PresolveRuleId),
    /// Cutting-plane separator family.
    Cut(CutFamily),
    /// Primal heuristic rule.
    Heur(HeurRuleId),
    /// Symmetry-breaking propagation mechanism.
    Symmetry(SymmetryKind),
}

impl fmt::Display for ComponentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Presolve(id) => write!(formatter, "presolve:{id}"),
            Self::Cut(id) => write!(formatter, "cut:{id}"),
            Self::Heur(id) => write!(formatter, "heur:{id}"),
            Self::Symmetry(id) => write!(formatter, "symmetry:{id}"),
        }
    }
}

impl FromStr for ComponentId {
    type Err = ParseComponentError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let Some((prefix, rest)) = text.split_once(':') else {
            return Err(ParseComponentError {
                kind: "component",
                value: text.to_owned(),
            });
        };
        match prefix {
            "presolve" => PresolveRuleId::from_str(rest).map(Self::Presolve),
            "cut" => CutFamily::from_str(rest).map(Self::Cut),
            "heur" => HeurRuleId::from_str(rest).map(Self::Heur),
            "symmetry" => SymmetryKind::from_str(rest).map(Self::Symmetry),
            _ => Err(ParseComponentError {
                kind: "component",
                value: text.to_owned(),
            }),
        }
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for ComponentId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ComponentId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Per-component disable flags and deterministic integer effort overrides.
///
/// Effort scales are expressed in per-mille units where `1_000` represents the
/// default `1.0x` budget and `0` disables the component.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct AblationOverrides {
    /// Components explicitly disabled regardless of effort scale.
    pub disabled: BTreeSet<ComponentId>,
    /// Deterministic per-mille effort multipliers (`1_000` = default, `0` = off).
    pub effort_per_mille: BTreeMap<ComponentId, u32>,
}

impl AblationOverrides {
    /// Default unscaled effort multiplier (`1_000` = `1.0x`).
    pub const DEFAULT_SCALE_PER_MILLE: u32 = 1_000;

    /// Creates an empty set of ablation overrides.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            disabled: BTreeSet::new(),
            effort_per_mille: BTreeMap::new(),
        }
    }

    /// Returns `true` when `id` is neither disabled nor scaled to zero.
    #[must_use]
    pub fn is_enabled(&self, id: ComponentId) -> bool {
        self.scale_per_mille(id) > 0
    }

    /// Returns the effective per-mille effort scale for `id` (`0` if disabled).
    #[must_use]
    pub fn scale_per_mille(&self, id: ComponentId) -> u32 {
        if self.disabled.contains(&id) {
            0
        } else {
            self.effort_per_mille
                .get(&id)
                .copied()
                .unwrap_or(Self::DEFAULT_SCALE_PER_MILLE)
        }
    }

    /// Scales a base deterministic sub-tick budget using exact integer math.
    #[must_use]
    pub fn apply_to_budget(&self, id: ComponentId, base_sub_ticks: u64) -> u64 {
        let scale = u128::from(self.scale_per_mille(id));
        if scale == 0 {
            return 0;
        }
        let scaled = u128::from(base_sub_ticks).saturating_mul(scale) / 1_000;
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    /// Explicitly disables `id`.
    pub fn disable(&mut self, id: ComponentId) {
        self.disabled.insert(id);
    }

    /// Sets the integer per-mille effort multiplier for `id`.
    ///
    /// Passing [`Self::DEFAULT_SCALE_PER_MILLE`] removes any stored override.
    pub fn set_scale(&mut self, id: ComponentId, per_mille: u32) {
        if per_mille == Self::DEFAULT_SCALE_PER_MILLE {
            self.effort_per_mille.remove(&id);
        } else {
            self.effort_per_mille.insert(id, per_mille);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::enum_table;

    fn assert_enum_bijection<
        T: enum_table::EnumIndex + std::fmt::Display + std::str::FromStr + std::fmt::Debug,
    >(
        all: &[T],
    ) where
        T::Err: std::fmt::Debug,
    {
        assert_eq!(all.len(), T::COUNT);
        for (idx, &item) in all.iter().enumerate() {
            assert_eq!(item.index(), idx);
            let parsed: T = item
                .to_string()
                .parse()
                .expect("display/from_str round-trip");
            assert_eq!(parsed, item);
        }
        assert!("__unknown_component__".parse::<T>().is_err());
    }

    #[test]
    fn all_component_enums_satisfy_index_and_codec_round_trip() {
        assert_enum_bijection(&super::PresolveRuleId::ALL);
        assert_enum_bijection(&super::CutFamily::ALL);
        assert_enum_bijection(&super::HeurRuleId::ALL);
        assert_enum_bijection(&super::SymmetryKind::ALL);

        let ids = [
            super::ComponentId::Presolve(super::PresolveRuleId::Probing),
            super::ComponentId::Cut(super::CutFamily::Cglp),
            super::ComponentId::Heur(super::HeurRuleId::Dive(
                crate::kernel::dive::DiveArm::Fractional,
            )),
            super::ComponentId::Symmetry(super::SymmetryKind::DynamicOrbital),
        ];
        for id in ids {
            let parsed: super::ComponentId = id.to_string().parse().expect("component round-trip");
            assert_eq!(parsed, id);
        }
        assert!("missing_colon".parse::<super::ComponentId>().is_err());
        assert!("unknown:foo".parse::<super::ComponentId>().is_err());
    }

    #[test]
    fn ablation_overrides_gate_and_scale_budgets_deterministically() {
        let mut overrides = super::AblationOverrides::default();
        let cut = super::ComponentId::Cut(super::CutFamily::Gomory);
        let probe = super::ComponentId::Presolve(super::PresolveRuleId::Probing);

        assert!(overrides.is_enabled(cut));
        assert_eq!(overrides.scale_per_mille(cut), 1_000);
        assert_eq!(overrides.apply_to_budget(cut, 2_500), 2_500);

        overrides.set_scale(cut, 500);
        assert!(overrides.is_enabled(cut));
        assert_eq!(overrides.scale_per_mille(cut), 500);
        assert_eq!(overrides.apply_to_budget(cut, 2_500), 1_250);

        overrides.set_scale(cut, 2_000);
        assert_eq!(overrides.apply_to_budget(cut, 2_500), 5_000);
        assert_eq!(overrides.apply_to_budget(cut, u64::MAX), u64::MAX);

        overrides.set_scale(cut, 1_000);
        assert!(overrides.effort_per_mille.is_empty());

        overrides.set_scale(cut, 0);
        assert!(!overrides.is_enabled(cut));
        assert_eq!(overrides.scale_per_mille(cut), 0);
        assert_eq!(overrides.apply_to_budget(cut, 2_500), 0);

        overrides.set_scale(probe, 2_000);
        overrides.disable(probe);
        assert!(!overrides.is_enabled(probe));
        assert_eq!(overrides.scale_per_mille(probe), 0);
        assert_eq!(overrides.apply_to_budget(probe, 4_000), 0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn ablation_overrides_serde_json_round_trip() {
        let mut overrides = super::AblationOverrides::default();
        overrides.disable(super::ComponentId::Presolve(
            super::PresolveRuleId::Indicator,
        ));
        overrides.set_scale(super::ComponentId::Cut(super::CutFamily::Mir), 250);
        overrides.set_scale(
            super::ComponentId::Heur(super::HeurRuleId::Dive(
                crate::kernel::dive::DiveArm::Guided,
            )),
            1_500,
        );

        let json = serde_json::to_string(&overrides).expect("serialize AblationOverrides");
        let parsed: super::AblationOverrides =
            serde_json::from_str(&json).expect("deserialize AblationOverrides");
        assert_eq!(parsed, overrides);

        let empty: super::AblationOverrides =
            serde_json::from_str("{}").expect("empty JSON default");
        assert_eq!(empty, super::AblationOverrides::default());
    }
}
