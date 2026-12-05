//! Versioned JSON serialization and validated reconstruction of [`crate::settings::Settings`]
//! for deterministic replay bundles.

pub mod again {
    //! Written level retry policy (`Again`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::schedule;
    use milp_core::model::ratio;

    use crate::settings::written;

    /// Whether a level runs again into everything it may spend at once, in parts of its share while a
    /// part buys something, or after trying the construction, kept then only when it closes the level,
    /// in one of its forms (on the last level alone, held back while the runs take a part of the
    /// share, or with its ties ordered by the next level); written only off the first.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Again {
        /// `whole` variant.
        Whole,
        /// `moving` variant.
        Moving(written::Ratio),
        /// `closing` variant.
        Closing,
        /// `closing last` variant.
        ClosingLast,
        /// `closing kept` variant.
        ClosingKept(written::Ratio),
        /// `closing tied` variant.
        ClosingTied,
    }

    impl Again {
        /// Returns the `whole` baseline [`Again`].
        pub fn whole() -> Again {
            Again::Whole
        }

        /// Returns `true` when `self` equals the `whole` baseline.
        pub fn is_whole(&self) -> bool {
            *self == Again::Whole
        }

        /// Converts runtime settings to [`Again`].
        pub fn of(again: schedule::Again) -> Again {
            let part = |part: ratio::Ratio| written::Ratio {
                numerator: part.numerator(),
                denominator: part.denominator().get(),
            };

            match again {
                schedule::Again::Whole => Again::Whole,
                schedule::Again::Moving(moving) => Again::Moving(part(moving)),
                schedule::Again::Closing => Again::Closing,
                schedule::Again::ClosingLast => Again::ClosingLast,
                schedule::Again::ClosingKept(kept) => Again::ClosingKept(part(kept)),
                schedule::Again::ClosingTied => Again::ClosingTied,
            }
        }

        /// Rebuilds runtime settings from [`Again`].
        pub fn rebuild(self) -> Result<schedule::Again, written::Error> {
            Ok(match self {
                Again::Whole => schedule::Again::Whole,
                Again::Moving(part) => {
                    schedule::Again::Moving(ratio::Ratio::new(part.numerator, part.denominator)?)
                }
                Again::Closing => schedule::Again::Closing,
                Again::ClosingLast => schedule::Again::ClosingLast,
                Again::ClosingKept(part) => schedule::Again::ClosingKept(ratio::Ratio::new(
                    part.numerator,
                    part.denominator,
                )?),
                Again::ClosingTied => schedule::Again::ClosingTied,
            })
        }
    }
}
pub mod allowance {
    //! Written heuristic work-allowance parameters (`Allowance`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::heur::allowance;
    use crate::settings::written;

    /// A heuristic's allowance, field by field, its ratios as fractions and its work as numbers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Allowance {
        /// Written `share` setting.
        pub share: written::Ratio,
        /// Written `offset` setting.
        pub offset: u64,
        /// Written `boost` setting.
        pub boost: written::Ratio,
        /// Written `boost cap` setting.
        pub boost_cap: written::Ratio,
        /// Written `mult` setting.
        pub mult: u32,
        /// Written `least` setting.
        pub least: u64,
        /// Written `most` setting.
        pub most: u64,
    }

    impl Allowance {
        /// Converts runtime settings to [`Allowance`].
        pub fn of(listed: allowance::Allowance) -> Allowance {
            let fraction = |ratio: ratio::Ratio| written::Ratio {
                numerator: ratio.numerator(),
                denominator: ratio.denominator().get(),
            };

            Allowance {
                share: fraction(listed.share),
                offset: listed.offset.get(),
                boost: fraction(listed.boost),
                boost_cap: fraction(listed.boost_cap),
                mult: listed.mult,
                least: listed.least.get(),
                most: listed.most.get(),
            }
        }

        /// Rebuilds runtime settings from [`Allowance`].
        pub fn rebuild(self) -> Result<allowance::Allowance, written::Error> {
            let fraction =
                |written: written::Ratio| ratio::Ratio::new(written.numerator, written.denominator);

            Ok(allowance::Allowance {
                share: fraction(self.share)?,
                offset: work::Units::new(self.offset),
                boost: fraction(self.boost)?,
                boost_cap: fraction(self.boost_cap)?,
                mult: self.mult,
                least: work::Units::new(self.least),
                most: work::Units::new(self.most),
            })
        }
    }
}
pub mod append {
    //! Written root-loop cut-appending mode (`Append`).

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings;

    /// How the root loop's rounds handed their cuts to the node LP: one at a time, as every bundle
    /// written before the setting did, or as one batch charged as those rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Append {
        /// `rows` variant.
        Rows,
        /// `batch` variant.
        Batch,
    }

    impl Append {
        /// Returns the `first` baseline [`Append`].
        pub fn first() -> Append {
            Append::Rows
        }

        /// Returns `true` when `self` equals the `first` baseline.
        pub fn is_first(&self) -> bool {
            *self == Append::first()
        }

        /// Converts runtime settings to [`Append`].
        pub fn of(append: settings::Append) -> Append {
            match append {
                settings::Append::Rows => Append::Rows,
                settings::Append::Batch => Append::Batch,
            }
        }

        /// Rebuilds runtime settings from [`Append`].
        pub fn rebuild(self) -> settings::Append {
            match self {
                Append::Rows => settings::Append::Rows,
                Append::Batch => settings::Append::Batch,
            }
        }
    }
}
pub mod blocks {
    //! Written disjoint-block pre-search settings (`Blocks`).

    use serde::{Deserialize, Serialize};

    use crate::member::blocks;

    /// Serialized form of [`blocks::Settings`]; omitted when equal to [`Blocks::default_on`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Blocks {
        /// Pre-search pass disabled.
        Off,
        /// Pre-search pass enabled with per-block column, node, and entry caps.
        On {
            /// Maximum columns per block.
            columns: u64,
            /// Maximum branch-and-bound nodes per block.
            nodes: u64,
            /// Maximum nonzero entries per block.
            entries: u64,
        },
    }

    impl Blocks {
        /// Returns the default blocks setting omitted from bundles.
        pub fn default_on() -> Blocks {
            Blocks::of(crate::settings::Settings::default().heuristics.blocks)
        }

        /// Returns `true` when `self` equals [`Blocks::default_on`].
        pub fn is_default(&self) -> bool {
            *self == Blocks::default_on()
        }

        /// Converts runtime blocks settings to their written form.
        pub fn of(settings: blocks::Settings) -> Blocks {
            match settings.switch {
                blocks::Switch::Off => Blocks::Off,
                blocks::Switch::On => Blocks::On {
                    columns: settings.columns,
                    nodes: settings.nodes,
                    entries: settings.entries,
                },
            }
        }

        /// Rebuilds runtime blocks settings from their written form.
        pub fn rebuild(self) -> blocks::Settings {
            match self {
                Blocks::Off => blocks::Settings {
                    switch: blocks::Switch::Off,
                    ..blocks::Settings::default()
                },
                Blocks::On {
                    columns,
                    nodes,
                    entries,
                } => blocks::Settings {
                    switch: blocks::Switch::On,
                    columns,
                    nodes,
                    entries,
                },
            }
        }
    }
}
pub mod budget {
    //! Written sized-budget policy record for replay bundles.

    use serde::{Deserialize, Serialize};

    use milp_core::control::{budget, work};

    /// Serialized sized-budget policy, chosen model class, tier in hundredths, and resulting budget.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Budget {
        /// Sized budget policy parameters.
        pub policy: SizedPolicy,
        /// Size class chosen for the caller's model.
        pub class: Class,
        /// Chosen tier multiplier in hundredths of the unit.
        pub tier_hundredths: u32,
        /// Resulting budget in work units.
        pub units: u64,
    }

    impl Budget {
        /// Returns the written sized-budget record when `policy` and `choice` are sized, or `None`
        /// for a flat budget policy.
        pub fn of(policy: budget::Policy, choice: budget::Choice) -> Option<Budget> {
            let budget::Policy::Sized(sized) = policy else {
                return None;
            };

            match choice {
                budget::Choice::Flat(_) => None,
                budget::Choice::Sized {
                    class,
                    tier,
                    budget,
                } => Some(Budget {
                    policy: SizedPolicy::of(sized),
                    class: Class::of(class),
                    tier_hundredths: tier.get(),
                    units: budget.units().get(),
                }),
            }
        }

        /// Rebuilds the sized budget policy for re-evaluation on a replayed model.
        pub fn rebuild(&self) -> budget::Policy {
            budget::Policy::Sized(self.policy.rebuild())
        }
    }

    /// Written form of [`budget::Class`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Class {
        /// Base-sized model class.
        Base,
        /// Large model class.
        Large,
        /// Capped model class.
        Capped,
    }

    impl Class {
        /// Converts a runtime budget class to its written form.
        pub fn of(class: budget::Class) -> Class {
            match class {
                budget::Class::Base => Class::Base,
                budget::Class::Large => Class::Large,
                budget::Class::Capped => Class::Capped,
            }
        }
    }

    /// Written form of [`budget::Sized`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct SizedPolicy {
        /// Base unit budget in work units.
        pub unit: u64,
        /// Base class tier in hundredths of `unit`.
        pub base_hundredths: u32,
        /// Large class tier in hundredths of `unit`.
        pub large_hundredths: u32,
        /// Capped class tier in hundredths of `unit`.
        pub capped_hundredths: u32,
        /// Minimum row count for the large class.
        pub rows_at_least: u64,
        /// Minimum nonzero count for the large class.
        pub nonzeros_at_least: u64,
        /// Column cap threshold for the capped class.
        pub columns_cap: u64,
    }

    impl SizedPolicy {
        /// Converts runtime sized-budget parameters to their written form.
        pub fn of(sized: budget::Sized) -> SizedPolicy {
            SizedPolicy {
                unit: sized.unit.units().get(),
                base_hundredths: sized.base.get(),
                large_hundredths: sized.large.get(),
                capped_hundredths: sized.capped.get(),
                rows_at_least: sized.rows_at_least,
                nonzeros_at_least: sized.nonzeros_at_least,
                columns_cap: sized.columns_cap,
            }
        }

        /// Rebuilds runtime sized-budget parameters from their written form.
        pub fn rebuild(self) -> budget::Sized {
            budget::Sized {
                unit: budget::Budget::new(work::Units::new(self.unit)),
                base: budget::Tier::hundredths(self.base_hundredths),
                large: budget::Tier::hundredths(self.large_hundredths),
                capped: budget::Tier::hundredths(self.capped_hundredths),
                rows_at_least: self.rows_at_least,
                nonzeros_at_least: self.nonzeros_at_least,
                columns_cap: self.columns_cap,
            }
        }
    }
}
pub mod certificate {
    //! Written per-level VIPR certificate recording setting (`Certificate`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::memory;

    use crate::settings;

    /// Whether the solve kept each level's proof, with the most bytes a level's proof may take;
    /// written only when on.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Certificate {
        /// `off` variant.
        Off,
        /// `on` variant.
        On {
            /// Written `cap` setting.
            cap: u64,
        },
    }

    impl Certificate {
        /// Returns the `off` baseline [`Certificate`].
        pub fn off() -> Certificate {
            Certificate::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Certificate::Off
        }

        /// Converts runtime settings to [`Certificate`].
        pub fn of(setting: settings::Certificate) -> Certificate {
            match setting {
                settings::Certificate::Off => Certificate::Off,
                settings::Certificate::On { cap } => Certificate::On { cap: cap.get() },
            }
        }

        /// The settings rebuilt from the rest of a bundle, with this setting's moves made again where
        /// it is on.
        pub fn rebuild(self, settings: crate::settings::Settings) -> crate::settings::Settings {
            match self {
                Certificate::Off => settings,
                Certificate::On { cap } => settings.certified(memory::Bytes::new(cap)),
            }
        }
    }
}
pub mod conflict {
    //! Written branch-and-bound conflict learning settings.

    use serde::{Deserialize, Serialize};

    use milp_core::cut::conflict;
    use milp_core::model::ratio;

    use crate::conflict as search_conflict;
    use crate::settings::written::{self, toggle};

    /// Serialized form of [`search_conflict::Settings`].
    ///
    /// Omitted when equal to [`Conflict::absent`] (all learning disabled) so older bundles replay
    /// unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Conflict {
        /// Whether dual-proof conflict analysis is enabled.
        pub proofs: toggle::Toggle,
        /// Whether objective-bound conflict analysis is enabled.
        pub objective: toggle::Toggle,
        /// Whether learned conflict clauses are enabled.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub clauses: toggle::Toggle,
        /// Whether strong-branch children are analyzed.
        pub children: Children,
        /// Which levels analyze objective conflicts.
        pub levels: Levels,
        /// Maximum stored infeasibility conflicts.
        pub infeasible: u32,
        /// Maximum stored cutoff conflicts.
        pub cutoff: u32,
        /// Maximum total stored conflict nonzeros.
        pub nonzeros: u64,
        /// Maximum rows considered dense during analysis.
        pub rows_dense: u32,
        /// Maximum dense column fraction.
        pub columns_dense: written::Ratio,
        /// Maximum conflict support width.
        pub support: u32,
        /// Work cap per conflict analysis call.
        pub analysis: u64,
        /// Interval between conflict pool sweeps.
        pub sweep: u64,
    }

    impl Conflict {
        /// Converts runtime conflict settings to their written form.
        pub fn of(settings: search_conflict::Settings) -> Conflict {
            let toggle = |switch: search_conflict::Switch| match switch {
                search_conflict::Switch::On => toggle::Toggle::On,
                search_conflict::Switch::Off => toggle::Toggle::Off,
            };
            let clauses = match settings.clauses {
                search_conflict::Learning::On => toggle::Toggle::On,
                search_conflict::Learning::Off => toggle::Toggle::Off,
            };

            Conflict {
                proofs: toggle(settings.proofs),
                objective: toggle(settings.objective),
                clauses,
                children: Children::of(settings.children),
                levels: Levels::of(settings.levels),
                infeasible: settings.caps.infeasible,
                cutoff: settings.caps.cutoff,
                nonzeros: settings.caps.nonzeros,
                rows_dense: settings.caps.rows_dense,
                columns_dense: written::Ratio {
                    numerator: settings.caps.columns_dense.numerator(),
                    denominator: settings.caps.columns_dense.denominator().get(),
                },
                support: settings.support,
                analysis: settings.analysis,
                sweep: settings.sweep,
            }
        }

        /// Rebuilds runtime conflict settings from their written form.
        pub fn rebuild(self) -> Result<search_conflict::Settings, written::Error> {
            let switch = |toggle: toggle::Toggle| match toggle {
                toggle::Toggle::On => search_conflict::Switch::On,
                toggle::Toggle::Off => search_conflict::Switch::Off,
            };
            let clauses = match self.clauses {
                toggle::Toggle::On => search_conflict::Learning::On,
                toggle::Toggle::Off => search_conflict::Learning::Off,
            };

            Ok(search_conflict::Settings {
                proofs: switch(self.proofs),
                objective: switch(self.objective),
                clauses,
                children: self.children.rebuild(),
                levels: self.levels.rebuild(),
                caps: conflict::Caps {
                    infeasible: self.infeasible,
                    cutoff: self.cutoff,
                    nonzeros: self.nonzeros,
                    rows_dense: self.rows_dense,
                    columns_dense: ratio::Ratio::new(
                        self.columns_dense.numerator,
                        self.columns_dense.denominator,
                    )?,
                },
                support: self.support,
                analysis: self.analysis,
                sweep: self.sweep,
            })
        }

        /// Returns the baseline conflict settings read when a bundle omits `conflict`.
        pub fn absent() -> Conflict {
            Conflict::of(search_conflict::Settings::default())
        }

        /// Returns `true` when `self` equals [`Conflict::absent`].
        pub fn is_absent(&self) -> bool {
            *self == Conflict::absent()
        }
    }

    /// Written form of [`search_conflict::Children`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Children {
        /// Skip strong-branch child proofs.
        Skipped,
        /// Analyze strong-branch child closing proofs with bounded caps.
        AnalyzeClosed,
        /// Analyze strong-branch child proofs.
        Read,
    }

    impl Children {
        /// Converts runtime strong-branch child policy to its written form.
        pub fn of(children: search_conflict::Children) -> Children {
            match children {
                search_conflict::Children::Skipped => Children::Skipped,
                search_conflict::Children::AnalyzeClosed => Children::AnalyzeClosed,
                search_conflict::Children::Read => Children::Read,
            }
        }

        /// Rebuilds runtime strong-branch child policy from its written form.
        pub fn rebuild(self) -> search_conflict::Children {
            match self {
                Children::Skipped => search_conflict::Children::Skipped,
                Children::AnalyzeClosed => search_conflict::Children::AnalyzeClosed,
                Children::Read => search_conflict::Children::Read,
            }
        }
    }

    /// Written form of [`search_conflict::Levels`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Levels {
        /// Analyze objective conflicts only on the last level.
        Last,
        /// Analyze objective conflicts on every level.
        Every,
    }

    impl Levels {
        /// Converts runtime objective-conflict level scope to its written form.
        pub fn of(levels: search_conflict::Levels) -> Levels {
            match levels {
                search_conflict::Levels::Last => Levels::Last,
                search_conflict::Levels::Every => Levels::Every,
            }
        }

        /// Rebuilds runtime objective-conflict level scope from its written form.
        pub fn rebuild(self) -> search_conflict::Levels {
            match self {
                Levels::Last => search_conflict::Levels::Last,
                Levels::Every => search_conflict::Levels::Every,
            }
        }
    }
}
pub mod cuts {
    //! Written cutting-plane family selection.

    use serde::{Deserialize, Serialize};

    use milp_core::cut;
    use milp_core::cut::families;

    use crate::settings::written::toggle;

    /// Serialized cutting-plane family selection.
    ///
    /// Writes as a single toggle when all standard families are enabled or all families are disabled,
    /// and as a per-family [`Each`] map otherwise.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(untagged)]
    pub enum Cuts {
        /// All standard families enabled or all disabled.
        Every(toggle::Toggle),
        /// Per-family selection.
        Each(Each),
    }

    impl Cuts {
        /// Converts runtime cut-family selection to its written form.
        pub fn of(families: families::Families) -> Cuts {
            if families == families::Families::of(families::Mode::On) {
                return Cuts::Every(toggle::Toggle::On);
            }
            if families.is_empty() {
                return Cuts::Every(toggle::Toggle::Off);
            }

            Cuts::Each(Each::of(families))
        }

        /// Rebuilds runtime cut-family selection from its written form.
        pub fn rebuild(self) -> families::Families {
            match self {
                Cuts::Every(toggle::Toggle::On) => families::Families::of(families::Mode::On),
                Cuts::Every(toggle::Toggle::Off) => families::Families::of(families::Mode::Off),
                Cuts::Each(each) => each.rebuild(),
            }
        }
    }

    /// Per-family cutting-plane toggles.
    ///
    /// `flow`, `strong_cg`, `gomory`, and `implied` are omitted when off for backward compatibility
    /// with older bundles.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Each {
        /// Knapsack cover cuts.
        pub knapsack: toggle::Toggle,
        /// Mixed-integer rounding cuts.
        pub mir: toggle::Toggle,
        /// Clique cuts.
        pub clique: toggle::Toggle,
        /// Zero-half cuts.
        pub zerohalf: toggle::Toggle,
        /// Lifted simple generalized flow cover cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub flow: toggle::Toggle,
        /// Strong Chvatal-Gomory cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub strong_cg: toggle::Toggle,
        /// Gomory mixed-integer tableau cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub gomory: toggle::Toggle,
        /// Implied-bound cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub implied: toggle::Toggle,
    }

    impl Each {
        /// Converts runtime cut-family selection to per-family toggles.
        pub fn of(families: families::Families) -> Each {
            let toggle = |family| match families.runs(family) {
                true => toggle::Toggle::On,
                false => toggle::Toggle::Off,
            };

            Each {
                knapsack: toggle(cut::Family::Knapsack),
                mir: toggle(cut::Family::Mir),
                clique: toggle(cut::Family::Clique),
                zerohalf: toggle(cut::Family::ZeroHalf),
                flow: toggle(cut::Family::Flow),
                strong_cg: toggle(cut::Family::StrongCg),
                gomory: toggle(cut::Family::Gomory),
                implied: toggle(cut::Family::Implied),
            }
        }

        /// Rebuilds runtime cut-family selection from per-family toggles.
        pub fn rebuild(self) -> families::Families {
            [
                (cut::Family::Knapsack, self.knapsack),
                (cut::Family::Mir, self.mir),
                (cut::Family::Clique, self.clique),
                (cut::Family::ZeroHalf, self.zerohalf),
                (cut::Family::Flow, self.flow),
                (cut::Family::StrongCg, self.strong_cg),
                (cut::Family::Gomory, self.gomory),
                (cut::Family::Implied, self.implied),
            ]
            .into_iter()
            .filter(|(_, toggle)| *toggle == toggle::Toggle::On)
            .fold(
                families::Families::of(families::Mode::Off),
                |families, (family, _)| families.with(family),
            )
        }
    }
}
pub mod devex {
    //! Written LP Devex dual-pricing policy (`Devex`).

    use serde::{Deserialize, Serialize};

    use milp_simplex::engine::settings;

    /// The engine's Devex rule for the search's node LPs: off (steepest edge throughout), always, by
    /// the work account, or by the account and the pivot row's length; written only when it is not
    /// off, so a bundle at the default reads as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Devex {
        /// `off` variant.
        Off,
        /// `always` variant.
        Always,
        /// `account` variant.
        Account,
        /// `rows` variant.
        Rows,
    }

    impl Devex {
        /// Returns the `off` baseline [`Devex`].
        pub fn off() -> Devex {
            Devex::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Devex::Off
        }

        /// Converts runtime settings to [`Devex`].
        pub fn of(devex: settings::Devex) -> Devex {
            match devex {
                settings::Devex::Off => Devex::Off,
                settings::Devex::Always => Devex::Always,
                settings::Devex::Account => Devex::Account,
                settings::Devex::Rows => Devex::Rows,
            }
        }

        /// Rebuilds runtime settings from [`Devex`].
        pub fn rebuild(self) -> settings::Devex {
            match self {
                Devex::Off => settings::Devex::Off,
                Devex::Always => settings::Devex::Always,
                Devex::Account => settings::Devex::Account,
                Devex::Rows => settings::Devex::Rows,
            }
        }
    }
}
pub mod first_jump {
    //! Written first-point weighted feasibility jump settings (`FirstJump`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;

    use crate::member::{first_point, polish};
    use crate::settings::written::toggle;

    /// The weighted feasibility jump as a bundle writes it: whether it runs, the columns it draws for
    /// each move, the readings it may spend in all and without a fall in its penalty, and the optional
    /// work-unit ceiling.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct FirstJump {
        /// Written `jump` setting.
        pub jump: toggle::Toggle,
        /// Written `jump sample` setting.
        pub jump_sample: u32,
        /// Written `jump readings` setting.
        pub jump_readings: u64,
        /// Idle reading limit without sufficient penalty drop before jump stops.
        pub jump_idle: u64,
        /// Optional written `jump ceiling` work-unit cap (omitted when equal to default).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub jump_ceiling: Option<u64>,
    }

    impl FirstJump {
        /// The block, none when every value is the default.
        pub fn of(settings: first_point::Settings) -> Option<FirstJump> {
            let jump = FirstJump::whole(settings);

            (jump != FirstJump::whole(first_point::Settings::default())).then_some(jump)
        }

        /// The settings with the block's values; a bundle with no block keeps the defaults.
        pub fn rebuild(
            jump: Option<FirstJump>,
            settings: first_point::Settings,
        ) -> first_point::Settings {
            let Some(jump) = jump else {
                return settings;
            };

            first_point::Settings {
                jump: match jump.jump {
                    toggle::Toggle::On => polish::Switch::On,
                    toggle::Toggle::Off => polish::Switch::Off,
                },
                jump_sample: jump.jump_sample,
                jump_readings: jump.jump_readings,
                jump_idle: jump.jump_idle,
                jump_ceiling: work::Units::new(
                    jump.jump_ceiling
                        .unwrap_or(first_point::Settings::JUMP_CEILING),
                ),
                ..settings
            }
        }

        fn whole(settings: first_point::Settings) -> FirstJump {
            let default_ceiling = work::Units::new(first_point::Settings::JUMP_CEILING);

            FirstJump {
                jump: match settings.jump {
                    polish::Switch::On => toggle::Toggle::On,
                    polish::Switch::Off => toggle::Toggle::Off,
                },
                jump_sample: settings.jump_sample,
                jump_readings: settings.jump_readings,
                jump_idle: settings.jump_idle,
                jump_ceiling: (settings.jump_ceiling != default_ceiling)
                    .then_some(settings.jump_ceiling.get()),
            }
        }
    }
}
pub mod first_level {
    //! Written first-level scope restriction (`FirstLevel`).

    use serde::{Deserialize, Serialize};

    use crate::tree::settings;

    /// Every level, the job's first alone, or the search's first alone; written only off every level.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum FirstLevel {
        /// `every` variant.
        Every,
        /// `job` variant.
        Job,
        /// `search` variant.
        Search,
    }

    impl FirstLevel {
        /// Returns the `every` baseline [`FirstLevel`].
        pub fn every() -> FirstLevel {
            FirstLevel::Every
        }

        /// Returns `true` when `self` equals the `every` baseline.
        pub fn is_every(&self) -> bool {
            *self == FirstLevel::Every
        }

        /// Converts runtime settings to [`FirstLevel`].
        pub fn of(listed: settings::First) -> FirstLevel {
            match listed {
                settings::First::Every => FirstLevel::Every,
                settings::First::Job => FirstLevel::Job,
                settings::First::Search => FirstLevel::Search,
            }
        }

        /// Rebuilds runtime settings from [`FirstLevel`].
        pub fn rebuild(self) -> settings::First {
            match self {
                FirstLevel::Every => settings::First::Every,
                FirstLevel::Job => settings::First::Job,
                FirstLevel::Search => settings::First::Search,
            }
        }
    }
}
pub mod first_point {
    //! Written first-point construction settings (`FirstPoint`).

    use serde::{Deserialize, Serialize};

    use crate::member::first_point;
    use crate::settings::written::{self, first_stages};

    /// Whether the first-point stages run on a level with no incumbent, with the sweeps and readings
    /// they may spend and the stages over the members' problem when any is not the default; written
    /// only when not the default, so a bundle with no key replays them off.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum FirstPoint {
        /// `off` variant.
        Off,
        /// `no incumbent` variant.
        NoIncumbent {
            /// Written `sweeps` setting.
            sweeps: u32,
            /// Written `sweep readings` setting.
            sweep_readings: u64,
            /// Written `box readings` setting.
            box_readings: u64,
            /// Written `stages` setting.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            stages: Option<first_stages::FirstStages>,
        },
    }

    impl FirstPoint {
        /// Returns the `off` baseline [`FirstPoint`].
        pub fn off() -> FirstPoint {
            FirstPoint::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == FirstPoint::Off
        }

        /// Converts runtime settings to [`FirstPoint`].
        pub fn of(settings: first_point::Settings) -> FirstPoint {
            match settings.mode {
                first_point::Mode::Off => FirstPoint::Off,
                first_point::Mode::NoIncumbent => FirstPoint::NoIncumbent {
                    sweeps: settings.sweeps,
                    sweep_readings: settings.sweep_readings,
                    box_readings: settings.box_readings,
                    stages: first_stages::FirstStages::of(settings),
                },
            }
        }

        /// Rebuilds runtime settings from [`FirstPoint`].
        pub fn rebuild(self) -> Result<first_point::Settings, written::Error> {
            match self {
                FirstPoint::Off => Ok(first_point::Settings::default()),
                FirstPoint::NoIncumbent {
                    sweeps,
                    sweep_readings,
                    box_readings,
                    stages,
                } => first_stages::FirstStages::rebuild(
                    stages,
                    first_point::Settings {
                        mode: first_point::Mode::NoIncumbent,
                        sweeps,
                        sweep_readings,
                        box_readings,
                        ..first_point::Settings::default()
                    },
                ),
            }
        }
    }
}
pub mod first_stages {
    //! Written first-point construction stage settings.

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::heur::{construction, first};
    use crate::member::{first_point, polish};
    use crate::settings::written::{self, first_jump, toggle};

    /// Serialized lock-guided fixing, child search, propagation dives, and jump stages.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct FirstStages {
        /// Whether lock-guided fixing runs.
        pub fix: toggle::Toggle,
        /// Reading limit for lock-guided fixing.
        pub fix_readings: u64,
        /// Backtrack limit for lock-guided fixing.
        pub fix_backtracks: u64,
        /// Bound-narrowing mode for lock-guided fixing.
        pub fix_narrowing: Narrowing,
        /// Side tie-breaking rule for lock-guided fixing.
        pub fix_ties: TieRule,
        /// Whether the child search stage runs.
        pub child: toggle::Toggle,
        /// Budget share for the child search stage.
        pub child_share: written::Ratio,
        /// Node cap for the child search stage.
        pub child_nodes: u64,
        /// Reading limit for the child search stage.
        pub child_readings: u64,
        /// Whether propagation dives run.
        pub dives: toggle::Toggle,
        /// Backtrack limit for propagation dives.
        pub dive_backtracks: u64,
        /// Reading limit for propagation dives.
        pub dive_readings: u64,
        /// Fraction threshold for skipping propagation dives.
        pub dive_skip: written::Ratio,
        /// Optional jump stage override when non-default.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub jump: Option<first_jump::FirstJump>,
        /// Pre-LP compact LP-free construction pass scope.
        #[serde(
            default = "PreLpScope::off",
            skip_serializing_if = "PreLpScope::is_off"
        )]
        pub pre_lp: PreLpScope,
    }

    /// Written pre-LP construction pass scope.
    ///
    /// Omitted when equal to [`PreLpScope::Off`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum PreLpScope {
        /// Disabled before the root LP.
        #[default]
        Off,
        /// Enabled before the root LP on large models (`cols >= 12_000 || nonzeros >= 100_000`).
        Large,
    }

    impl PreLpScope {
        /// Returns the legacy `off` baseline [`PreLpScope`].
        pub fn off() -> PreLpScope {
            PreLpScope::Off
        }

        /// Returns `true` when `self` equals [`PreLpScope::Off`].
        pub fn is_off(&self) -> bool {
            *self == PreLpScope::Off
        }

        /// Converts runtime [`first_point::PreLpScope`] to its written form.
        pub fn of(scope: first_point::PreLpScope) -> PreLpScope {
            match scope {
                first_point::PreLpScope::Off => PreLpScope::Off,
                first_point::PreLpScope::Large => PreLpScope::Large,
            }
        }

        /// Rebuilds runtime [`first_point::PreLpScope`] from its written form.
        pub fn rebuild(self) -> first_point::PreLpScope {
            match self {
                PreLpScope::Off => first_point::PreLpScope::Off,
                PreLpScope::Large => first_point::PreLpScope::Large,
            }
        }
    }

    impl FirstStages {
        /// Returns the written stages block, or `None` when every value equals the default.
        pub fn of(settings: first_point::Settings) -> Option<FirstStages> {
            let stages = FirstStages::whole(settings);

            (stages != FirstStages::whole(first_point::Settings::default())).then_some(stages)
        }

        /// Rebuilds first-point stage settings on top of `settings`.
        pub fn rebuild(
            stages: Option<FirstStages>,
            settings: first_point::Settings,
        ) -> Result<first_point::Settings, written::Error> {
            let Some(stages) = stages else {
                return Ok(settings);
            };
            let switch = |toggle: toggle::Toggle| match toggle {
                toggle::Toggle::On => polish::Switch::On,
                toggle::Toggle::Off => polish::Switch::Off,
            };

            Ok(first_jump::FirstJump::rebuild(
                stages.jump,
                first_point::Settings {
                    pre_lp: stages.pre_lp.rebuild(),
                    fix: switch(stages.fix),
                    fix_readings: stages.fix_readings,
                    fix_backtracks: stages.fix_backtracks,
                    fix_narrowing: stages.fix_narrowing.rebuild(),
                    fix_ties: stages.fix_ties.rebuild(),
                    child: switch(stages.child),
                    child_share: ratio::Ratio::new(
                        stages.child_share.numerator,
                        stages.child_share.denominator,
                    )?,
                    child_nodes: stages.child_nodes,
                    child_readings: stages.child_readings,
                    dives: switch(stages.dives),
                    dive_backtracks: stages.dive_backtracks,
                    dive_readings: stages.dive_readings,
                    dive_skip: ratio::Ratio::new(
                        stages.dive_skip.numerator,
                        stages.dive_skip.denominator,
                    )?,
                    ..settings
                },
            ))
        }

        fn whole(settings: first_point::Settings) -> FirstStages {
            let toggle = |switch: polish::Switch| match switch {
                polish::Switch::On => toggle::Toggle::On,
                polish::Switch::Off => toggle::Toggle::Off,
            };
            let fraction = |ratio: ratio::Ratio| written::Ratio {
                numerator: ratio.numerator(),
                denominator: ratio.denominator().get(),
            };

            FirstStages {
                pre_lp: PreLpScope::of(settings.pre_lp),
                fix: toggle(settings.fix),
                fix_readings: settings.fix_readings,
                fix_backtracks: settings.fix_backtracks,
                fix_narrowing: Narrowing::of(settings.fix_narrowing),
                fix_ties: TieRule::of(settings.fix_ties),
                child: toggle(settings.child),
                child_share: fraction(settings.child_share),
                child_nodes: settings.child_nodes,
                child_readings: settings.child_readings,
                dives: toggle(settings.dives),
                dive_backtracks: settings.dive_backtracks,
                dive_readings: settings.dive_readings,
                dive_skip: fraction(settings.dive_skip),
                jump: first_jump::FirstJump::of(settings),
            }
        }
    }

    /// Written form of [`construction::Narrowing`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Narrowing {
        /// Propagate each fixed bound through the domain.
        Propagated,
        /// Place each fixed bound directly without propagation.
        Placed,
    }

    impl Narrowing {
        /// Converts runtime narrowing mode to its written form.
        pub fn of(narrowing: construction::Narrowing) -> Narrowing {
            match narrowing {
                construction::Narrowing::Propagated => Narrowing::Propagated,
                construction::Narrowing::Placed => Narrowing::Placed,
            }
        }

        /// Rebuilds runtime narrowing mode from its written form.
        pub fn rebuild(self) -> construction::Narrowing {
            match self {
                Narrowing::Propagated => construction::Narrowing::Propagated,
                Narrowing::Placed => construction::Narrowing::Placed,
            }
        }
    }

    /// Written form of [`first::Ties`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum TieRule {
        /// Break side ties by column bounds.
        Bounds,
        /// Break side ties by objective coefficient.
        Objective,
    }

    impl TieRule {
        /// Converts a runtime side tie rule to its written form.
        pub fn of(ties: first::Ties) -> TieRule {
            match ties {
                first::Ties::Bounds => TieRule::Bounds,
                first::Ties::Objective => TieRule::Objective,
            }
        }

        /// Rebuilds a runtime side tie rule from its written form.
        pub fn rebuild(self) -> first::Ties {
            match self {
                TieRule::Bounds => first::Ties::Bounds,
                TieRule::Objective => first::Ties::Objective,
            }
        }
    }
}
pub mod gomory {
    //! Written Gomory mixed-integer cut separator settings.

    use serde::{Deserialize, Serialize};

    use milp_core::cut::gomory::settings;
    use milp_core::model::ratio;

    use crate::settings::written;

    /// Serialized form of [`settings::Settings`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Gomory {
        /// Minimum fractional distance from an integer for basic variables.
        pub away: written::Ratio,
        /// Minimum fractional distance for the right-hand side.
        pub away_rhs: written::Ratio,
        /// Maximum tableau candidate rows inspected per pass.
        pub candidates: u32,
        /// Minimum row weight threshold.
        pub min_weight: written::Ratio,
        /// Maximum weight dynamic range.
        pub weight_range: u64,
        /// Maximum multiplier bit width.
        pub multiplier_bits: u32,
        /// Fit margin in bits.
        pub fit_margin: u32,
        /// Maximum bound bit width.
        pub bound_limit: u32,
        /// Maximum coefficient dynamic range.
        pub max_range: u64,
        /// Maximum cut support width.
        pub max_support: u32,
        /// Minimum cut efficacy.
        pub min_efficacy: written::Ratio,
        /// Per-round cut-count limit mode.
        #[serde(default, skip_serializing_if = "Limit::is_shared")]
        pub limit: Limit,
        /// Bound-progress requirement for keeping cuts.
        #[serde(default, skip_serializing_if = "Progress::is_off")]
        pub progress: Progress,
        /// Root round scheduling policy.
        #[serde(default, skip_serializing_if = "Room::is_always")]
        pub room: Room,
        /// Work accounting mode (`apart` vs `charged`).
        #[serde(default, skip_serializing_if = "Aside::is_apart")]
        pub aside: Aside,
        /// Bound scope measured at the root (`level` vs `cutoff`).
        #[serde(default, skip_serializing_if = "Scope::is_level")]
        pub scope: Scope,
        /// Commit verification mode (`trusted` vs `replayed`).
        #[serde(default, skip_serializing_if = "Commit::is_trusted")]
        pub commit: Commit,
        /// Maximum consecutive improving Gomory passes per root loop.
        #[serde(default = "Gomory::one", skip_serializing_if = "Gomory::is_one")]
        pub max_passes: u32,
    }

    impl Default for Gomory {
        fn default() -> Gomory {
            Gomory::of(settings::Settings::default())
        }
    }

    impl Gomory {
        /// Converts runtime Gomory settings to their written form.
        pub fn of(settings: settings::Settings) -> Gomory {
            let settings::Settings {
                away,
                away_rhs,
                candidates,
                min_weight,
                weight_range,
                multiplier_bits,
                fit_margin,
                bound_limit,
                max_range,
                max_support,
                min_efficacy,
                limit,
                progress,
                room,
                aside,
                scope,
                commit,
                max_passes,
            } = settings;
            let written = |ratio: ratio::Ratio| written::Ratio {
                numerator: ratio.numerator(),
                denominator: ratio.denominator().get(),
            };

            Gomory {
                away: written(away),
                away_rhs: written(away_rhs),
                candidates: candidates.get(),
                min_weight: written(min_weight),
                weight_range: weight_range.get(),
                multiplier_bits: multiplier_bits.get(),
                fit_margin: fit_margin.get(),
                bound_limit: bound_limit.get(),
                max_range: max_range.get(),
                max_support: max_support.get(),
                min_efficacy: written(min_efficacy),
                limit: Limit::of(limit),
                progress: Progress::of(progress),
                room: Room::of(room),
                aside: Aside::of(aside),
                scope: Scope::of(scope),
                commit: Commit::of(commit),
                max_passes: max_passes.get(),
            }
        }

        /// Returns `true` when `self` equals [`Gomory::default`].
        pub fn is_default(&self) -> bool {
            *self == Gomory::default()
        }

        /// Rebuilds runtime Gomory settings from their written form.
        pub fn rebuild(self) -> Result<settings::Settings, written::Error> {
            let ratio =
                |written: written::Ratio| ratio::Ratio::new(written.numerator, written.denominator);

            Ok(settings::Settings {
                away: ratio(self.away)?,
                away_rhs: ratio(self.away_rhs)?,
                candidates: settings::Count::new(self.candidates),
                min_weight: ratio(self.min_weight)?,
                weight_range: settings::Factor::new(self.weight_range),
                multiplier_bits: settings::Bits::new(self.multiplier_bits),
                fit_margin: settings::Bits::new(self.fit_margin),
                bound_limit: settings::Bits::new(self.bound_limit),
                max_range: settings::Factor::new(self.max_range),
                max_support: settings::Count::new(self.max_support),
                min_efficacy: ratio(self.min_efficacy)?,
                limit: self.limit.rebuild()?,
                progress: self.progress.rebuild()?,
                room: self.room.rebuild()?,
                aside: self.aside.rebuild(),
                scope: self.scope.rebuild(),
                commit: self.commit.rebuild(),
                max_passes: settings::Count::new(self.max_passes.max(1)),
            })
        }

        fn one() -> u32 {
            1
        }

        fn is_one(value: &u32) -> bool {
            *value == 1
        }
    }

    /// Written form of [`settings::Aside`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Aside {
        /// Set Gomory pass work aside from the level budget.
        #[default]
        Apart,
        /// Charge Gomory pass work to the level budget.
        Charged,
    }

    impl Aside {
        /// Converts runtime accounting mode to its written form.
        pub fn of(aside: settings::Aside) -> Aside {
            match aside {
                settings::Aside::Apart => Aside::Apart,
                settings::Aside::Charged => Aside::Charged,
            }
        }

        /// Returns `true` when `self` is [`Aside::Apart`].
        pub fn is_apart(&self) -> bool {
            *self == Aside::Apart
        }

        /// Rebuilds runtime accounting mode from its written form.
        pub fn rebuild(self) -> settings::Aside {
            match self {
                Aside::Apart => settings::Aside::Apart,
                Aside::Charged => settings::Aside::Charged,
            }
        }
    }

    /// Written form of [`settings::Commit`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Commit {
        /// Commit derived cuts without replaying their traces.
        #[default]
        Trusted,
        /// Replay each cut from its trace before recording in the pool.
        Replayed,
    }

    impl Commit {
        /// Converts runtime commit policy to its written form.
        pub fn of(commit: settings::Commit) -> Commit {
            match commit {
                settings::Commit::Trusted => Commit::Trusted,
                settings::Commit::Replayed => Commit::Replayed,
            }
        }

        /// Returns `true` when `self` is [`Commit::Trusted`].
        pub fn is_trusted(&self) -> bool {
            *self == Commit::Trusted
        }

        /// Rebuilds runtime commit policy from its written form.
        pub fn rebuild(self) -> settings::Commit {
            match self {
                Commit::Trusted => settings::Commit::Trusted,
                Commit::Replayed => settings::Commit::Replayed,
            }
        }
    }

    /// Written form of [`settings::Limit`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Limit {
        /// Share the round's combined cut limit with standard families.
        #[default]
        Shared,
        /// Grant Gomory cuts a separate share of the round limit.
        Own(written::Ratio),
    }

    impl Limit {
        /// Converts runtime limit policy to its written form.
        pub fn of(limit: settings::Limit) -> Limit {
            match limit {
                settings::Limit::Shared => Limit::Shared,
                settings::Limit::Own(share) => Limit::Own(written::Ratio {
                    numerator: share.numerator(),
                    denominator: share.denominator().get(),
                }),
            }
        }

        /// Returns `true` when `self` is [`Limit::Shared`].
        pub fn is_shared(&self) -> bool {
            *self == Limit::Shared
        }

        /// Rebuilds runtime limit policy from its written form.
        pub fn rebuild(self) -> Result<settings::Limit, written::Error> {
            Ok(match self {
                Limit::Shared => settings::Limit::Shared,
                Limit::Own(share) => {
                    settings::Limit::Own(ratio::Ratio::new(share.numerator, share.denominator)?)
                }
            })
        }
    }

    /// Written form of [`settings::Progress`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Progress {
        /// Do not require root bound progress to keep cuts.
        #[default]
        Off,
        /// Require bound progress on the level's objective grid.
        Grid,
    }

    impl Progress {
        /// Converts runtime progress policy to its written form.
        pub fn of(progress: settings::Progress) -> Progress {
            match progress {
                settings::Progress::Off => Progress::Off,
                settings::Progress::Grid => Progress::Grid,
            }
        }

        /// Returns `true` when `self` is [`Progress::Off`].
        pub fn is_off(&self) -> bool {
            *self == Progress::Off
        }

        /// Rebuilds runtime progress policy from its written form.
        pub fn rebuild(self) -> Result<settings::Progress, written::Error> {
            Ok(match self {
                Progress::Off => settings::Progress::Off,
                Progress::Grid => settings::Progress::Grid,
            })
        }
    }

    /// Written form of [`settings::Room`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Room {
        /// Run from the first root cut round.
        #[default]
        Always,
        /// Run after `u32` grains of root loop work.
        After(u32),
        /// Run when the standard root loop would otherwise stall.
        Stall,
        /// Run once the given share of root work covers the estimated pass cost.
        Share(written::Ratio),
    }

    impl Room {
        /// Converts runtime room policy to its written form.
        pub fn of(room: settings::Room) -> Room {
            match room {
                settings::Room::Always => Room::Always,
                settings::Room::After(grains) => Room::After(grains.get()),
                settings::Room::Stall => Room::Stall,
                settings::Room::Share(share) => Room::Share(written::Ratio {
                    numerator: share.numerator(),
                    denominator: share.denominator().get(),
                }),
            }
        }

        /// Returns `true` when `self` is [`Room::Always`].
        pub fn is_always(&self) -> bool {
            *self == Room::Always
        }

        /// Rebuilds runtime room policy from its written form.
        pub fn rebuild(self) -> Result<settings::Room, written::Error> {
            Ok(match self {
                Room::Always => settings::Room::Always,
                Room::After(grains) => settings::Room::After(settings::Count::new(grains)),
                Room::Stall => settings::Room::Stall,
                Room::Share(share) => {
                    settings::Room::Share(ratio::Ratio::new(share.numerator, share.denominator)?)
                }
            })
        }
    }

    /// Written form of [`settings::Scope`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Scope {
        /// Measure root bounds against the level's base domain.
        #[default]
        Level,
        /// Measure root bounds at the cutoff once an incumbent stands.
        Cutoff,
    }

    impl Scope {
        /// Converts runtime scope policy to its written form.
        pub fn of(scope: settings::Scope) -> Scope {
            match scope {
                settings::Scope::Level => Scope::Level,
                settings::Scope::Cutoff => Scope::Cutoff,
            }
        }

        /// Returns `true` when `self` is [`Scope::Level`].
        pub fn is_level(&self) -> bool {
            *self == Scope::Level
        }

        /// Rebuilds runtime scope policy from its written form.
        pub fn rebuild(self) -> settings::Scope {
            match self {
                Scope::Level => settings::Scope::Level,
                Scope::Cutoff => settings::Scope::Cutoff,
            }
        }
    }
}
pub mod hold {
    //! Written cut-pool level-holding policy (`Hold`).

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings;

    use crate::settings::written::toggle;

    /// What a level's hold did to the cut rows: each key written only when it is on, so a bundle with
    /// none of them, or with no key at all, replays the engine rebuilt only when a dropped row is in
    /// it and every age carried across the hold.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Hold {
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        /// Written `rebuild always` setting.
        pub rebuild_always: toggle::Toggle,
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        /// Written `ages reset` setting.
        pub ages_reset: toggle::Toggle,
    }

    impl Hold {
        /// The defaults, the engine rebuilt only when a dropped row is in it and every age carried
        /// across the hold, as every bundle written before these were settings ran.
        pub fn default_hold() -> Hold {
            Hold::of(settings::Hold::default())
        }

        /// Returns `true` when `self` equals the `default` baseline.
        pub fn is_default(&self) -> bool {
            *self == Hold::default_hold()
        }

        /// Converts runtime settings to [`Hold`].
        pub fn of(hold: settings::Hold) -> Hold {
            let on = |on: bool| match on {
                true => toggle::Toggle::On,
                false => toggle::Toggle::Off,
            };

            Hold {
                rebuild_always: on(hold.rebuild == settings::Rebuild::Always),
                ages_reset: on(hold.reset_ages == settings::ResetAges::On),
            }
        }

        /// Rebuilds runtime settings from [`Hold`].
        pub fn rebuild(self) -> settings::Hold {
            settings::Hold {
                rebuild: match self.rebuild_always {
                    toggle::Toggle::On => settings::Rebuild::Always,
                    toggle::Toggle::Off => settings::Rebuild::Needed,
                },
                reset_ages: match self.ages_reset {
                    toggle::Toggle::On => settings::ResetAges::On,
                    toggle::Toggle::Off => settings::ResetAges::Off,
                },
            }
        }
    }
}
pub mod implied {
    //! Written implied-bound cut family and root probing settings.

    use serde::{Deserialize, Serialize};

    use milp_core::cut::gomory::settings as gomory_settings;
    use milp_core::cut::settings::implied;
    use milp_core::lp::structure::implied_bound;
    use milp_core::model::ratio;

    use crate::settings::written::{self, toggle};

    /// Serialized form of [`implied::Implied`].
    ///
    /// Omitted when equal to [`Implied::first`] so older bundles replay with probing disabled and
    /// legacy caps intact.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Implied {
        /// Selection of implied cuts offered per column side.
        pub per_side: PerSide,
        /// Minimum cut efficacy.
        pub min_efficacy: written::Ratio,
        /// Maximum implied cuts per round.
        pub per_round: u32,
        /// Maximum stored records per row side.
        pub pairs: u32,
        /// Whether root probing runs.
        pub probe: toggle::Toggle,
        /// Probing effort entries per column.
        pub effort: u32,
        /// Extra column offset for probing effort.
        #[serde(default)]
        pub offset: u32,
        /// Probing success-factor band in thousandths.
        #[serde(default = "Band::fixed")]
        pub band: Band,
        /// Entry limit per probe.
        pub per_probe: u32,
        /// Optional hard probing limit.
        #[serde(default)]
        pub hard: Option<u32>,
    }

    impl Implied {
        /// Returns the legacy baseline implied-bound settings omitted from bundles.
        pub fn first() -> Implied {
            Implied {
                per_side: PerSide::Tightest,
                min_efficacy: written::Ratio {
                    numerator: 1,
                    denominator: 10_000,
                },
                per_round: 200,
                pairs: 64,
                probe: toggle::Toggle::Off,
                effort: 3_333,
                offset: 10_000,
                band: Band::of(implied_bound::Band::SUCCESS),
                per_probe: 4_096,
                hard: None,
            }
        }

        /// Returns `true` when `self` equals [`Implied::first`].
        pub fn is_first(&self) -> bool {
            *self == Implied::first()
        }

        /// Converts runtime implied-bound settings to their written form.
        pub fn of(settings: implied::Implied) -> Implied {
            Implied {
                per_side: PerSide::of(settings.per_side),
                min_efficacy: written::Ratio {
                    numerator: settings.min_efficacy.numerator(),
                    denominator: settings.min_efficacy.denominator().get(),
                },
                per_round: settings.per_round.get(),
                pairs: settings.pairs.get(),
                probe: match settings.probe {
                    implied::Probe::On => toggle::Toggle::On,
                    implied::Probe::Off => toggle::Toggle::Off,
                },
                effort: settings.effort.get(),
                offset: settings.offset.get(),
                band: Band::of(settings.band),
                per_probe: settings.per_probe.get(),
                hard: settings.hard.map(gomory_settings::Count::get),
            }
        }

        /// Rebuilds runtime implied-bound settings from their written form.
        pub fn rebuild(self) -> Result<implied::Implied, written::Error> {
            Ok(implied::Implied {
                per_side: self.per_side.rebuild(),
                min_efficacy: ratio::Ratio::new(
                    self.min_efficacy.numerator,
                    self.min_efficacy.denominator,
                )?,
                per_round: gomory_settings::Count::new(self.per_round),
                pairs: gomory_settings::Count::new(self.pairs),
                probe: match self.probe {
                    toggle::Toggle::On => implied::Probe::On,
                    toggle::Toggle::Off => implied::Probe::Off,
                },
                effort: gomory_settings::Count::new(self.effort),
                offset: gomory_settings::Count::new(self.offset),
                band: self.band.rebuild()?,
                per_probe: gomory_settings::Count::new(self.per_probe),
                hard: self.hard.map(gomory_settings::Count::new),
            })
        }
    }

    /// Written form of [`implied_bound::Band`] in thousandths.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Band {
        /// Lower band endpoint in thousandths.
        pub lower: u32,
        /// Upper band endpoint in thousandths.
        pub upper: u32,
    }

    impl Band {
        /// Returns the legacy fixed-at-one band used when omitted from older bundles.
        pub fn fixed() -> Band {
            Band::of(implied_bound::Band::FIXED)
        }

        /// Converts a runtime success band to its written form.
        pub fn of(band: implied_bound::Band) -> Band {
            Band {
                lower: band.lower(),
                upper: band.upper(),
            }
        }

        /// Rebuilds a runtime success band from its written form.
        pub fn rebuild(self) -> Result<implied_bound::Band, written::Error> {
            implied_bound::Band::new(self.lower, self.upper).ok_or(written::Error::Setting {
                name: "implied.band",
            })
        }
    }

    /// Written form of [`implied::PerSide`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum PerSide {
        /// Offer only the tightest implied cut per column side.
        Tightest,
        /// Offer all violated implied cuts per column side.
        All,
    }

    impl PerSide {
        /// Converts runtime per-side policy to its written form.
        pub fn of(per_side: implied::PerSide) -> PerSide {
            match per_side {
                implied::PerSide::Tightest => PerSide::Tightest,
                implied::PerSide::All => PerSide::All,
            }
        }

        /// Rebuilds runtime per-side policy from its written form.
        pub fn rebuild(self) -> implied::PerSide {
            match self {
                PerSide::Tightest => implied::PerSide::Tightest,
                PerSide::All => implied::PerSide::All,
            }
        }
    }
}
pub mod lend {
    //! Written root LP optimum lending policy (`Lend`).

    use serde::{Deserialize, Serialize};

    use crate::tree::settings;

    /// The settled root's point alone, or the root LP's first optimum before it, at every level or only
    /// while the level is undecided; written only when the first optimum is lent.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Lend {
        /// `open` variant.
        Open,
        /// `finished` variant.
        Finished,
        /// `undecided` variant.
        Undecided,
    }

    impl Lend {
        /// Returns the `open` baseline [`Lend`].
        pub fn open() -> Lend {
            Lend::Open
        }

        /// Returns `true` when `self` equals the `open` baseline.
        pub fn is_open(&self) -> bool {
            *self == Lend::Open
        }

        /// Converts runtime settings to [`Lend`].
        pub fn of(listed: settings::Lend) -> Lend {
            match listed {
                settings::Lend::Open => Lend::Open,
                settings::Lend::Finished => Lend::Finished,
                settings::Lend::Undecided => Lend::Undecided,
            }
        }

        /// Rebuilds runtime settings from [`Lend`].
        pub fn rebuild(self) -> settings::Lend {
            match self {
                Lend::Open => settings::Lend::Open,
                Lend::Finished => settings::Lend::Finished,
                Lend::Undecided => settings::Lend::Undecided,
            }
        }
    }
}
pub mod levels {
    //! Written cross-level budget splitting policy (`Levels`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::schedule;
    use milp_core::model::ratio;

    use crate::settings::written;

    /// Whether a level that runs again without an incumbent may take the whole of what the job has
    /// left or keeps the written part of the later levels' shares; written only when it keeps one.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Levels {
        /// `even` variant.
        Even,
        /// `kept` variant.
        Kept(written::Ratio),
    }

    impl Levels {
        /// Returns the `even` baseline [`Levels`].
        pub fn even() -> Levels {
            Levels::Even
        }

        /// Returns `true` when `self` equals the `even` baseline.
        pub fn is_even(&self) -> bool {
            *self == Levels::Even
        }

        /// Converts runtime settings to [`Levels`].
        pub fn of(levels: schedule::Levels) -> Levels {
            match levels {
                schedule::Levels::Even => Levels::Even,
                schedule::Levels::Kept(kept) => Levels::Kept(written::Ratio {
                    numerator: kept.numerator(),
                    denominator: kept.denominator().get(),
                }),
            }
        }

        /// Rebuilds runtime settings from [`Levels`].
        pub fn rebuild(self) -> Result<schedule::Levels, written::Error> {
            Ok(match self {
                Levels::Even => schedule::Levels::Even,
                Levels::Kept(kept) => {
                    schedule::Levels::Kept(ratio::Ratio::new(kept.numerator, kept.denominator)?)
                }
            })
        }
    }
}
pub mod link {
    //! Written root VUB holdout settings.

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::settings::written;
    use crate::tree::holdout;

    /// Serialized form of [`holdout::Settings`].
    ///
    /// Omitted when equal to [`Link::absent`] (holdout disabled) so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Link {
        /// Gate deciding whether root LP holdout activates.
        pub gate: Gate,
        /// Minimum candidate rows to activate holdout.
        pub min_rows: u64,
        /// Minimum fraction of rows that must be holdout candidates.
        pub min_share: written::Ratio,
        /// Maximum fraction of candidate rows kept in the LP.
        pub max_kept: written::Ratio,
        /// Maximum fraction of rows brought back in.
        pub max_in: written::Ratio,
        /// Optional round limit for bringing held-out rows back.
        pub rounds: Option<u32>,
        /// Policy for re-holding rows on later levels.
        #[serde(default = "Again::off", skip_serializing_if = "Again::is_off")]
        pub again: Again,
        /// Fallback stall criterion for switched root LPs.
        #[serde(default = "Stall::bound", skip_serializing_if = "Stall::is_bound")]
        pub fallback: Stall,
        /// How held-out rows are removed from the LP (`rebuild` vs `in_place`).
        #[serde(default, skip_serializing_if = "Hold::is_rebuild")]
        pub hold: Hold,
    }

    impl Link {
        /// Converts runtime holdout settings to their written form.
        pub fn of(settings: holdout::Settings) -> Link {
            let ratio = |ratio: ratio::Ratio| written::Ratio {
                numerator: ratio.numerator(),
                denominator: ratio.denominator().get(),
            };

            Link {
                gate: match settings.gate {
                    holdout::Gate::Off => Gate::Off,
                    holdout::Gate::Progress => Gate::Progress,
                    holdout::Gate::Bare => Gate::Bare,
                },
                min_rows: settings.min_rows.get(),
                min_share: ratio(settings.min_share),
                max_kept: ratio(settings.max_kept),
                max_in: ratio(settings.max_in),
                rounds: settings.rounds.map(holdout::Rounds::get),
                again: match settings.again {
                    holdout::Again::Off => Again::Off,
                    holdout::Again::Level => Again::Level,
                    holdout::Again::Flat => Again::Flat,
                },
                fallback: match settings.fallback {
                    holdout::Stall::Bound => Stall::Bound,
                    holdout::Stall::Infeasibility => Stall::Infeasibility,
                },
                hold: Hold::of(settings.hold),
            }
        }

        /// Rebuilds runtime holdout settings from their written form.
        pub fn rebuild(self) -> Result<holdout::Settings, written::Error> {
            Ok(holdout::Settings {
                gate: match self.gate {
                    Gate::Off => holdout::Gate::Off,
                    Gate::Progress => holdout::Gate::Progress,
                    Gate::Bare => holdout::Gate::Bare,
                },
                min_rows: holdout::Count::new(self.min_rows),
                min_share: ratio::Ratio::new(self.min_share.numerator, self.min_share.denominator)?,
                max_kept: ratio::Ratio::new(self.max_kept.numerator, self.max_kept.denominator)?,
                max_in: ratio::Ratio::new(self.max_in.numerator, self.max_in.denominator)?,
                rounds: self.rounds.map(holdout::Rounds::new),
                again: match self.again {
                    Again::Off => holdout::Again::Off,
                    Again::Level => holdout::Again::Level,
                    Again::Flat => holdout::Again::Flat,
                },
                fallback: match self.fallback {
                    Stall::Bound => holdout::Stall::Bound,
                    Stall::Infeasibility => holdout::Stall::Infeasibility,
                },
                hold: self.hold.rebuild(),
            })
        }

        /// Returns the baseline disabled holdout settings read when a bundle omits `link`.
        pub fn absent() -> Link {
            Link::of(holdout::Settings {
                gate: holdout::Gate::Off,
                again: holdout::Again::Off,
                fallback: holdout::Stall::Bound,
                ..holdout::Settings::default()
            })
        }

        /// Returns `true` when `self` equals [`Link::absent`].
        pub fn is_absent(&self) -> bool {
            *self == Link::absent()
        }
    }

    /// Written form of [`holdout::Again`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Again {
        /// Do not re-hold rows on later levels.
        Off,
        /// Re-hold rows per level.
        Level,
        /// Re-hold rows flat across levels.
        Flat,
    }

    impl Again {
        /// Returns [`Again::Off`].
        pub fn off() -> Again {
            Again::Off
        }

        /// Returns `true` when `self` is [`Again::Off`].
        pub fn is_off(&self) -> bool {
            *self == Again::Off
        }
    }

    /// Written form of [`holdout::Gate`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Gate {
        /// Disable holdout.
        Off,
        /// Switch root LP on progress gate.
        Progress,
        /// Switch root LP unconditionally when eligible.
        Bare,
    }

    /// Written form of [`holdout::Hold`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Hold {
        /// Rebuild the LP engine when holding out rows.
        #[default]
        Rebuild,
        /// Hold out rows in place without rebuilding.
        InPlace,
    }

    impl Hold {
        /// Converts runtime hold mode to its written form.
        pub fn of(hold: holdout::Hold) -> Hold {
            match hold {
                holdout::Hold::Rebuild => Hold::Rebuild,
                holdout::Hold::InPlace => Hold::InPlace,
            }
        }

        /// Returns `true` when `self` is [`Hold::Rebuild`].
        pub fn is_rebuild(&self) -> bool {
            *self == Hold::Rebuild
        }

        /// Rebuilds runtime hold mode from its written form.
        pub fn rebuild(self) -> holdout::Hold {
            match self {
                Hold::Rebuild => holdout::Hold::Rebuild,
                Hold::InPlace => holdout::Hold::InPlace,
            }
        }
    }

    /// Written form of [`holdout::Stall`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Stall {
        /// Detect stall by dual bound alone.
        Bound,
        /// Detect stall by infeasibility as well as bound.
        Infeasibility,
    }

    impl Stall {
        /// Returns [`Stall::Bound`].
        pub fn bound() -> Stall {
            Stall::Bound
        }

        /// Returns `true` when `self` is [`Stall::Bound`].
        pub fn is_bound(&self) -> bool {
            *self == Stall::Bound
        }
    }
}
pub mod neighbourhood {
    //! Written post-member neighbourhood search settings.

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::member::neighbourhood;
    use crate::settings::written::{self, toggle};

    /// Serialized form of [`neighbourhood::Settings`].
    ///
    /// Omitted when [`Neighbourhood::Off`] so older bundles replay without the pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Neighbourhood {
        /// Pass disabled.
        Off,
        /// Run aside for trace measurement without applying incumbents.
        Shadow(Run),
        /// Run charged and apply improving incumbents.
        On(Run),
    }

    impl Neighbourhood {
        /// Returns [`Neighbourhood::Off`].
        pub fn off() -> Neighbourhood {
            Neighbourhood::Off
        }

        /// Returns `true` when `self` is [`Neighbourhood::Off`].
        pub fn is_off(&self) -> bool {
            *self == Neighbourhood::Off
        }

        /// Converts runtime neighbourhood settings to their written form.
        pub fn of(settings: neighbourhood::Settings) -> Neighbourhood {
            let run = Run {
                part: written::Ratio {
                    numerator: settings.part.numerator(),
                    denominator: settings.part.denominator().get(),
                },
                grains: settings.grains,
                nodes: settings.nodes,
                floor: written::Ratio {
                    numerator: settings.floor.numerator(),
                    denominator: settings.floor.denominator().get(),
                },
                calls: settings.calls,
                reference: Reference::of(settings.reference),
                levels: Levels::of(settings.levels),
                start: Start::of(settings.start),
                stall: Stall::of(settings.stall),
                spent: Spent::of(settings.spent),
                soft_rins: toggle::Toggle::of_propagate(settings.soft_rins),
                local_branching: toggle::Toggle::of_propagate(settings.local_branching),
                proximity: toggle::Toggle::of_propagate(settings.proximity),
                radius: settings.radius.get(),
            };

            match settings.switch {
                neighbourhood::Switch::Off => Neighbourhood::Off,
                neighbourhood::Switch::Shadow => Neighbourhood::Shadow(run),
                neighbourhood::Switch::On => Neighbourhood::On(run),
            }
        }

        /// Rebuilds runtime neighbourhood settings from their written form.
        pub fn rebuild(self) -> Result<neighbourhood::Settings, written::Error> {
            let (switch, run) = match self {
                Neighbourhood::Off => {
                    return Ok(neighbourhood::Settings {
                        switch: neighbourhood::Switch::Off,
                        ..neighbourhood::Settings::default()
                    });
                }
                Neighbourhood::Shadow(run) => (neighbourhood::Switch::Shadow, run),
                Neighbourhood::On(run) => (neighbourhood::Switch::On, run),
            };

            Ok(neighbourhood::Settings {
                switch,
                part: ratio::Ratio::new(run.part.numerator, run.part.denominator)?,
                grains: run.grains,
                nodes: run.nodes,
                floor: ratio::Ratio::new(run.floor.numerator, run.floor.denominator)?,
                calls: run.calls,
                reference: run.reference.rebuild(),
                levels: run.levels.rebuild(),
                start: run.start.rebuild(),
                stall: run.stall.rebuild()?,
                spent: run.spent.rebuild(),
                soft_rins: run.soft_rins.propagate(),
                local_branching: run.local_branching.propagate(),
                proximity: run.proximity.propagate(),
                radius: neighbourhood::Radius::new(run.radius).ok_or(written::Error::Setting {
                    name: "neighbourhood.radius",
                })?,
            })
        }
    }

    /// Limits and policies for an active neighbourhood pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Run {
        /// Child search share of level work.
        pub part: written::Ratio,
        /// Maximum work grains for the child search.
        pub grains: u64,
        /// Maximum branch-and-bound nodes for the child search.
        pub nodes: u64,
        /// Minimum fraction of integer columns fixed by agreement.
        pub floor: written::Ratio,
        /// Maximum neighbourhood calls per level.
        pub calls: u64,
        /// Relaxed reference point source.
        pub reference: Reference,
        /// Which levels run the pass.
        pub levels: Levels,
        /// Which incumbents trigger the pass.
        pub start: Start,
        /// Early-stall cutoff for the child search.
        #[serde(default, skip_serializing_if = "Stall::is_off")]
        pub stall: Stall,
        /// Policy for skipping carried references that exhausted a larger budget.
        #[serde(default, skip_serializing_if = "Spent::is_off")]
        pub spent: Spent,
        /// Allow soft RINS ranking fallback when strict agreement falls short of `floor`.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub soft_rins: toggle::Toggle,
        /// Run local-branching child MIP when RINS fails to improve.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub local_branching: toggle::Toggle,
        /// Run proximity-search child MIP when RINS fails to improve on tight gaps.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub proximity: toggle::Toggle,
        /// Hamming-ball radius `k` used for local branching.
        #[serde(
            default = "Run::default_radius",
            skip_serializing_if = "Run::is_default_radius"
        )]
        pub radius: u32,
    }

    impl Run {
        fn default_radius() -> u32 {
            20
        }

        fn is_default_radius(radius: &u32) -> bool {
            *radius == 20
        }
    }

    /// Written form of [`neighbourhood::Levels`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Levels {
        /// Run at every level.
        Every,
        /// Run only at the last level.
        Last,
    }

    impl Levels {
        /// Converts runtime level scope to its written form.
        pub fn of(levels: neighbourhood::Levels) -> Levels {
            match levels {
                neighbourhood::Levels::Every => Levels::Every,
                neighbourhood::Levels::Last => Levels::Last,
            }
        }

        /// Rebuilds runtime level scope from its written form.
        pub fn rebuild(self) -> neighbourhood::Levels {
            match self {
                Levels::Every => neighbourhood::Levels::Every,
                Levels::Last => neighbourhood::Levels::Last,
            }
        }
    }

    /// Written form of [`neighbourhood::Reference`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Reference {
        /// Compare against the current level's relaxed point.
        Level,
        /// Fall back to an earlier level's relaxed point.
        Earlier,
    }

    impl Reference {
        /// Converts runtime reference policy to its written form.
        pub fn of(reference: neighbourhood::Reference) -> Reference {
            match reference {
                neighbourhood::Reference::Level => Reference::Level,
                neighbourhood::Reference::Earlier => Reference::Earlier,
            }
        }

        /// Rebuilds runtime reference policy from its written form.
        pub fn rebuild(self) -> neighbourhood::Reference {
            match self {
                Reference::Level => neighbourhood::Reference::Level,
                Reference::Earlier => neighbourhood::Reference::Earlier,
            }
        }
    }

    /// Written form of [`neighbourhood::Spent`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Spent {
        /// Never skip a carried reference based on prior spend.
        #[default]
        Off,
        /// Skip when the lending level exhausted its cap and this child would get less.
        Smaller,
    }

    impl Spent {
        /// Returns `true` when `self` is [`Spent::Off`].
        pub fn is_off(&self) -> bool {
            *self == Spent::Off
        }

        /// Converts runtime spent policy to its written form.
        pub fn of(spent: neighbourhood::Spent) -> Spent {
            match spent {
                neighbourhood::Spent::Off => Spent::Off,
                neighbourhood::Spent::Smaller => Spent::Smaller,
            }
        }

        /// Rebuilds runtime spent policy from its written form.
        pub fn rebuild(self) -> neighbourhood::Spent {
            match self {
                Spent::Off => neighbourhood::Spent::Off,
                Spent::Smaller => neighbourhood::Spent::Smaller,
            }
        }
    }

    /// Written form of [`neighbourhood::Stall`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Stall {
        /// Never stop a neighbourhood child early for stalling.
        #[default]
        Off,
        /// Stop after `grains` when fewer than `below` integer columns are fixed and at least `free`
        /// remain unfixed.
        After {
            /// Grains without an improving point before stopping.
            grains: u64,
            /// Fixed-fraction threshold below which the stall rule applies.
            below: written::Ratio,
            /// Minimum free integer columns required for the stall rule to apply.
            free: u64,
        },
    }

    impl Stall {
        /// Returns `true` when `self` is [`Stall::Off`].
        pub fn is_off(&self) -> bool {
            *self == Stall::Off
        }

        /// Converts runtime stall policy to its written form.
        pub fn of(stall: neighbourhood::Stall) -> Stall {
            match stall {
                neighbourhood::Stall::Off => Stall::Off,
                neighbourhood::Stall::After {
                    grains,
                    below,
                    free,
                } => Stall::After {
                    grains,
                    below: written::Ratio {
                        numerator: below.numerator(),
                        denominator: below.denominator().get(),
                    },
                    free,
                },
            }
        }

        /// Rebuilds runtime stall policy from its written form.
        pub fn rebuild(self) -> Result<neighbourhood::Stall, written::Error> {
            Ok(match self {
                Stall::Off => neighbourhood::Stall::Off,
                Stall::After {
                    grains,
                    below,
                    free,
                } => neighbourhood::Stall::After {
                    grains,
                    below: ratio::Ratio::new(below.numerator, below.denominator)?,
                    free,
                },
            })
        }
    }

    /// Written form of [`neighbourhood::Start`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Start {
        /// Run only from inherited incumbents.
        Inherited,
        /// Run from any incumbent.
        Any,
    }

    impl Start {
        /// Converts runtime start policy to its written form.
        pub fn of(start: neighbourhood::Start) -> Start {
            match start {
                neighbourhood::Start::Inherited => Start::Inherited,
                neighbourhood::Start::Any => Start::Any,
            }
        }

        /// Rebuilds runtime start policy from its written form.
        pub fn rebuild(self) -> neighbourhood::Start {
            match self {
                Start::Inherited => neighbourhood::Start::Inherited,
                Start::Any => neighbourhood::Start::Any,
            }
        }
    }
}
pub mod node {
    //! Written node-level cutting-plane round settings.

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings::{self, node};

    use crate::settings::written::{self, toggle};

    /// Serialized form of [`node::Node`].
    ///
    /// Omitted when equal to [`Node::first`] so older bundles replay without node cut rounds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Node {
        /// Whether node-level cut separation runs.
        pub separation: toggle::Toggle,
        /// Stall rounds before ending node cut separation.
        pub stall_rounds: u64,
        /// Maximum local rows as a `(numerator, denominator)` share of problem rows.
        pub max_rows: (u32, u32),
        /// Whether nodes scan the global cut pool.
        pub pool_scan: toggle::Toggle,
        /// Depth interval between cut pool scans.
        pub pool_freq: u32,
        /// Node-level Gomory cut scope.
        #[serde(default, skip_serializing_if = "Gomory::is_off")]
        pub gomory: Gomory,
        /// Node-level Gomory work accounting mode.
        #[serde(default, skip_serializing_if = "Aside::is_root")]
        pub aside: Aside,
        /// Optional work share cap for node cut rounds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub work: Option<(u32, u32)>,
        /// Minimum tree nodes processed before node cut rounds run.
        #[serde(default, skip_serializing_if = "is_zero")]
        pub min_nodes: u64,
        /// Optional maximum depth at which node cut rounds run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub max_depth: Option<u32>,
    }

    fn is_zero(value: &u64) -> bool {
        *value == 0
    }

    impl Node {
        /// Returns the legacy baseline node-cut settings omitted from bundles.
        pub fn first() -> Node {
            Node {
                separation: toggle::Toggle::Off,
                stall_rounds: 1,
                max_rows: (1, 10),
                pool_scan: toggle::Toggle::Off,
                pool_freq: 10,
                gomory: Gomory::Off,
                aside: Aside::Root,
                work: None,
                min_nodes: 0,
                max_depth: None,
            }
        }

        /// Returns `true` when `self` equals [`Node::first`].
        pub fn is_first(&self) -> bool {
            *self == Node::first()
        }

        /// Converts runtime node-cut settings to their written form.
        pub fn of(settings: node::Node) -> Node {
            let on = |on: bool| match on {
                true => toggle::Toggle::On,
                false => toggle::Toggle::Off,
            };

            Node {
                separation: on(settings.separation == node::Separation::On),
                stall_rounds: settings.stall_rounds,
                max_rows: (
                    settings.max_rows.numerator(),
                    settings.max_rows.denominator(),
                ),
                pool_scan: on(settings.pool_scan == node::Scan::On),
                pool_freq: settings.pool_freq,
                gomory: Gomory::of(settings.gomory),
                aside: Aside::of(settings.aside),
                work: settings
                    .work
                    .map(|share| (share.numerator(), share.denominator())),
                min_nodes: settings.min_nodes,
                max_depth: settings.max_depth,
            }
        }

        /// Rebuilds runtime node-cut settings from their written form.
        pub fn rebuild(self) -> Result<node::Node, written::Error> {
            let (numerator, denominator) = self.max_rows;

            Ok(node::Node {
                separation: match self.separation {
                    toggle::Toggle::On => node::Separation::On,
                    toggle::Toggle::Off => node::Separation::Off,
                },
                stall_rounds: self.stall_rounds,
                max_rows: settings::Share::new(numerator, denominator).ok_or(
                    written::Error::Setting {
                        name: "pool.node.max_rows",
                    },
                )?,
                pool_scan: match self.pool_scan {
                    toggle::Toggle::On => node::Scan::On,
                    toggle::Toggle::Off => node::Scan::Off,
                },
                pool_freq: self.pool_freq,
                gomory: self.gomory.rebuild(),
                aside: self.aside.rebuild(),
                work: self
                    .work
                    .map(|(numerator, denominator)| {
                        settings::Share::new(numerator, denominator).ok_or(
                            written::Error::Setting {
                                name: "pool.node.work",
                            },
                        )
                    })
                    .transpose()?,
                min_nodes: self.min_nodes,
                max_depth: self.max_depth,
            })
        }
    }

    /// Written form of [`node::Aside`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Aside {
        /// Follow the root's set-aside policy for node Gomory rounds.
        #[default]
        Root,
        /// Charge node Gomory work directly to the slice.
        Charged,
    }

    impl Aside {
        /// Converts runtime accounting policy to its written form.
        pub fn of(aside: node::Aside) -> Aside {
            match aside {
                node::Aside::Root => Aside::Root,
                node::Aside::Charged => Aside::Charged,
            }
        }

        /// Returns `true` when `self` is [`Aside::Root`].
        pub fn is_root(&self) -> bool {
            *self == Aside::Root
        }

        /// Rebuilds runtime accounting policy from its written form.
        pub fn rebuild(self) -> node::Aside {
            match self {
                Aside::Root => node::Aside::Root,
                Aside::Charged => node::Aside::Charged,
            }
        }
    }

    /// Written form of [`node::Gomory`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Gomory {
        /// Do not run Gomory cuts at branch-and-bound nodes.
        #[default]
        Off,
        /// Run globally valid Gomory cuts into the cut pool.
        Global,
        /// Run node-local Gomory cuts into the local store.
        Local,
    }

    impl Gomory {
        /// Converts runtime node Gomory policy to its written form.
        pub fn of(gomory: node::Gomory) -> Gomory {
            match gomory {
                node::Gomory::Off => Gomory::Off,
                node::Gomory::Global => Gomory::Global,
                node::Gomory::Local => Gomory::Local,
            }
        }

        /// Returns `true` when `self` is [`Gomory::Off`].
        pub fn is_off(&self) -> bool {
            *self == Gomory::Off
        }

        /// Rebuilds runtime node Gomory policy from its written form.
        pub fn rebuild(self) -> node::Gomory {
            match self {
                Gomory::Off => node::Gomory::Off,
                Gomory::Global => node::Gomory::Global,
                Gomory::Local => node::Gomory::Local,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::cut::settings::{self, node};

        use crate::settings::written;

        #[test]
        fn min_nodes_omits_zero_and_round_trips_nonzero() {
            let legacy = r#"{
                "separation": "off",
                "stall_rounds": 1,
                "max_rows": [1, 10],
                "pool_scan": "off",
                "pool_freq": 10
            }"#;
            let parsed: Result<written::node::Node, _> = serde_json::from_str(legacy);
            assert!(parsed.is_ok());
            let Ok(parsed) = parsed else {
                return;
            };
            assert_eq!(parsed, written::node::Node::first());
            assert_eq!(parsed.rebuild().ok(), Some(node::Node::default()));

            let gated = node::Node {
                separation: node::Separation::On,
                work: settings::Share::new(1, 5),
                pool_scan: node::Scan::On,
                min_nodes: 48,
                max_depth: Some(4),
                ..node::Node::default()
            };
            let written = written::node::Node::of(gated);
            let serialized = serde_json::to_string(&written);
            assert!(serialized.is_ok());
            let Ok(serialized) = serialized else {
                return;
            };
            assert!(serialized.contains("\"min_nodes\":48"));
            assert!(serialized.contains("\"max_depth\":4"));
            let decoded: Result<written::node::Node, _> = serde_json::from_str(&serialized);
            assert_eq!(decoded.ok().and_then(|n| n.rebuild().ok()), Some(gated));

            let default_json = serde_json::to_string(&written::node::Node::first());
            assert!(default_json.is_ok());
            if let Ok(default_json) = default_json {
                assert!(!default_json.contains("min_nodes"));
                assert!(!default_json.contains("max_depth"));
            }
        }
    }
}
pub mod opendrop {
    //! Written post-member open-and-drop pass settings.

    use serde::{Deserialize, Serialize};

    use crate::heur::opendrop as heur_opendrop;
    use crate::member::opendrop;

    /// Serialized form of [`opendrop::Settings`].
    ///
    /// Omitted when [`Opendrop::Off`] so older bundles replay without the pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Opendrop {
        /// Pass disabled.
        Off,
        /// Pass enabled with the configured limits and acceptance criterion.
        On {
            /// Reading limit for the drop pass.
            readings: u64,
            /// Widest cover row considered.
            dense: u64,
            /// Which objective values a drop must strictly improve.
            keep: Keep,
        },
    }

    impl Opendrop {
        /// Returns [`Opendrop::Off`].
        pub fn off() -> Opendrop {
            Opendrop::Off
        }

        /// Returns `true` when `self` is [`Opendrop::Off`].
        pub fn is_off(&self) -> bool {
            *self == Opendrop::Off
        }

        /// Converts runtime drop-pass settings to their written form.
        pub fn of(settings: opendrop::Settings) -> Opendrop {
            match settings.switch {
                opendrop::Switch::Off => Opendrop::Off,
                opendrop::Switch::On => Opendrop::On {
                    readings: settings.readings,
                    dense: settings.dense,
                    keep: Keep::of(settings.keep),
                },
            }
        }

        /// Rebuilds runtime drop-pass settings from their written form.
        pub fn rebuild(self) -> opendrop::Settings {
            let defaults = opendrop::Settings::default();

            match self {
                Opendrop::Off => opendrop::Settings {
                    switch: opendrop::Switch::Off,
                    ..defaults
                },
                Opendrop::On {
                    readings,
                    dense,
                    keep,
                } => opendrop::Settings {
                    switch: opendrop::Switch::On,
                    readings,
                    dense,
                    keep: keep.rebuild(),
                },
            }
        }
    }

    /// Written form of [`heur_opendrop::Keep`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Keep {
        /// Require improvement in the current level's objective.
        Own,
        /// Require lexicographic improvement across levels.
        Lexicographic,
    }

    impl Keep {
        /// Converts runtime drop-acceptance rule to its written form.
        pub fn of(keep: heur_opendrop::Keep) -> Keep {
            match keep {
                heur_opendrop::Keep::Own => Keep::Own,
                heur_opendrop::Keep::Lexicographic => Keep::Lexicographic,
            }
        }

        /// Rebuilds runtime drop-acceptance rule from its written form.
        pub fn rebuild(self) -> heur_opendrop::Keep {
            match self {
                Keep::Own => heur_opendrop::Keep::Own,
                Keep::Lexicographic => heur_opendrop::Keep::Lexicographic,
            }
        }
    }
}
pub mod opening {
    //! Written opening-slice mode (`Opening`).

    use serde::{Deserialize, Serialize};

    use crate::tree::settings;

    /// Whether a member charges its setup on the slice it is computed in or pays it a grain a slice;
    /// written only when grained, so a bundle at the default reads as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Opening {
        /// `whole` variant.
        Whole,
        /// `grained` variant.
        Grained,
    }

    impl Opening {
        /// Returns the `whole` baseline [`Opening`].
        pub fn whole() -> Opening {
            Opening::Whole
        }

        /// Returns `true` when `self` equals the `whole` baseline.
        pub fn is_whole(&self) -> bool {
            *self == Opening::Whole
        }

        /// Converts runtime settings to [`Opening`].
        pub fn of(opening: settings::Opening) -> Opening {
            match opening {
                settings::Opening::Whole => Opening::Whole,
                settings::Opening::Grained => Opening::Grained,
            }
        }

        /// Rebuilds runtime settings from [`Opening`].
        pub fn rebuild(self) -> settings::Opening {
            match self {
                Opening::Whole => settings::Opening::Whole,
                Opening::Grained => settings::Opening::Grained,
            }
        }
    }
}
pub mod past {
    //! Written past-share job-allowance policy (`Past`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::schedule;
    use milp_core::model::ratio;

    use crate::settings::written;

    /// How much work the passes past every share may take over a job: without a bound, a number of
    /// budgets or a share of one; written only when bounded.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Past {
        /// `unbounded` variant.
        Unbounded,
        /// `budgets` variant.
        Budgets(u32),
        /// `share` variant.
        Share(written::Ratio),
    }

    impl Past {
        /// Returns the `unbounded` baseline [`Past`].
        pub fn unbounded() -> Past {
            Past::Unbounded
        }

        /// Returns `true` when `self` equals the `unbounded` baseline.
        pub fn is_unbounded(&self) -> bool {
            *self == Past::Unbounded
        }

        /// Converts runtime settings to [`Past`].
        pub fn of(past: schedule::Past) -> Past {
            match past {
                schedule::Past::Unbounded => Past::Unbounded,
                schedule::Past::Budgets(times) => Past::Budgets(times),
                schedule::Past::Share(share) => Past::Share(written::Ratio {
                    numerator: share.numerator(),
                    denominator: share.denominator().get(),
                }),
            }
        }

        /// Rebuilds runtime settings from [`Past`].
        pub fn rebuild(self) -> Result<schedule::Past, written::Error> {
            Ok(match self {
                Past::Unbounded => schedule::Past::Unbounded,
                Past::Budgets(times) => schedule::Past::Budgets(times),
                Past::Share(share) => {
                    schedule::Past::Share(ratio::Ratio::new(share.numerator, share.denominator)?)
                }
            })
        }
    }
}
pub mod plunging {
    //! Written branch-and-bound plunging rule (`Plunging`).

    use serde::{Deserialize, Serialize};

    /// Whether the search's dive goes on into a child by its plunge rule, always, never, or always
    /// until the level holds an incumbent; written only off the rule, so a bundle at the default reads
    /// as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Plunging {
        /// `rule` variant.
        Rule,
        /// `always` variant.
        Always,
        /// `never` variant.
        Never,
        /// `unheld` variant.
        Unheld,
    }

    impl Plunging {
        /// Returns the `rule` baseline [`Plunging`].
        pub fn rule() -> Plunging {
            Plunging::Rule
        }

        /// Returns `true` when `self` equals the `rule` baseline.
        pub fn is_rule(&self) -> bool {
            *self == Plunging::Rule
        }

        /// Converts runtime settings to [`Plunging`].
        pub fn of(plunging: crate::tree::settings::Plunging) -> Plunging {
            match plunging {
                crate::tree::settings::Plunging::Rule => Plunging::Rule,
                crate::tree::settings::Plunging::Always => Plunging::Always,
                crate::tree::settings::Plunging::Never => Plunging::Never,
                crate::tree::settings::Plunging::Unheld => Plunging::Unheld,
            }
        }

        /// Rebuilds runtime settings from [`Plunging`].
        pub fn rebuild(self) -> crate::tree::settings::Plunging {
            match self {
                Plunging::Rule => crate::tree::settings::Plunging::Rule,
                Plunging::Always => crate::tree::settings::Plunging::Always,
                Plunging::Never => crate::tree::settings::Plunging::Never,
                Plunging::Unheld => crate::tree::settings::Plunging::Unheld,
            }
        }
    }

    /// Written form of [`crate::tree::settings::Restarts`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Restarts {
        /// Never restart the tree frontier.
        #[default]
        Off,
        /// Bounded root restart policy.
        Bounded {
            /// Maximum root restarts per level.
            max_restarts: u16,
            /// Minimum nodes between consecutive restarts.
            cooldown_nodes: u64,
            /// Minimum accumulated conflict/closure updates.
            min_activity: u64,
        },
    }

    impl Restarts {
        /// Returns the `off` baseline [`Restarts`].
        pub fn off() -> Restarts {
            Restarts::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Restarts::Off
        }

        /// Converts runtime restart settings to [`Restarts`].
        pub fn of(restarts: crate::tree::settings::Restarts) -> Restarts {
            match restarts {
                crate::tree::settings::Restarts::Off => Restarts::Off,
                crate::tree::settings::Restarts::Bounded {
                    max_restarts,
                    cooldown_nodes,
                    min_activity,
                } => Restarts::Bounded {
                    max_restarts,
                    cooldown_nodes,
                    min_activity,
                },
            }
        }

        /// Rebuilds runtime restart settings from [`Restarts`].
        pub fn rebuild(self) -> crate::tree::settings::Restarts {
            match self {
                Restarts::Off => crate::tree::settings::Restarts::Off,
                Restarts::Bounded {
                    max_restarts,
                    cooldown_nodes,
                    min_activity,
                } => crate::tree::settings::Restarts::Bounded {
                    max_restarts,
                    cooldown_nodes,
                    min_activity,
                },
            }
        }
    }
}
pub mod polish {
    //! Written post-member polish and guided repair pass settings.

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::member::{guided_repair, polish, rescue};
    use crate::settings::written::{self, toggle};

    /// Serialized form of [`polish::Settings`].
    ///
    /// Omitted when equal to [`Polish::default`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Polish {
        /// Whether the construction rival seed pass runs.
        pub seed: toggle::Toggle,
        /// Whether the incumbent improvement pass runs.
        pub improve: toggle::Toggle,
        /// Whether the open-and-close move pass runs.
        pub moves: toggle::Toggle,
        /// Reading limit for the seed pass.
        pub seed_readings: u64,
        /// Reading limit for the improvement pass.
        pub improve_readings: u64,
        /// Reading limit for the move pass.
        pub move_readings: u64,
        /// Ordering of the move and improvement passes.
        pub order: Order,
        /// Whether polish repeats after a later pass lowers the incumbent value.
        pub again: Again,
        /// Whether a first incumbent found after the move counts as lowered.
        #[serde(default, skip_serializing_if = "First::is_unlowered")]
        pub first: First,
        /// Job-allowance draw policy for polish passes.
        #[serde(default, skip_serializing_if = "Draw::is_default")]
        pub draw: Draw,
        /// Whether the non-Lagrangian guided repair pass runs.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub guided_repair: toggle::Toggle,
        /// Whether the post-member feasibility and cutoff-jump rescue pass runs.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub rescue: toggle::Toggle,
    }

    impl Default for Polish {
        fn default() -> Polish {
            Polish::of(polish::Settings::default())
        }
    }

    impl Polish {
        /// Returns `true` when `self` equals [`Polish::default`].
        pub fn is_default(&self) -> bool {
            *self == Polish::default()
        }

        /// Converts runtime polish settings to their written form.
        pub fn of(settings: polish::Settings) -> Polish {
            let toggle = |switch: polish::Switch| match switch {
                polish::Switch::On => toggle::Toggle::On,
                polish::Switch::Off => toggle::Toggle::Off,
            };
            let guided = match settings.guided_repair {
                guided_repair::Switch::On => toggle::Toggle::On,
                guided_repair::Switch::Off => toggle::Toggle::Off,
            };
            let rescue_toggle = match settings.rescue {
                rescue::Switch::On => toggle::Toggle::On,
                rescue::Switch::Off => toggle::Toggle::Off,
            };

            Polish {
                seed: toggle(settings.seed),
                improve: toggle(settings.improve),
                moves: toggle(settings.moves),
                seed_readings: settings.seed_readings,
                improve_readings: settings.improve_readings,
                move_readings: settings.move_readings,
                order: Order::of(settings.order),
                again: Again::of(settings.again),
                first: First::of(settings.first),
                draw: Draw::of(settings.draw),
                guided_repair: guided,
                rescue: rescue_toggle,
            }
        }

        /// Rebuilds runtime polish settings from their written form.
        pub fn rebuild(self) -> Result<polish::Settings, written::Error> {
            let switch = |toggle: toggle::Toggle| match toggle {
                toggle::Toggle::On => polish::Switch::On,
                toggle::Toggle::Off => polish::Switch::Off,
            };
            let guided_repair = match self.guided_repair {
                toggle::Toggle::On => guided_repair::Switch::On,
                toggle::Toggle::Off => guided_repair::Switch::Off,
            };
            let rescue_switch = match self.rescue {
                toggle::Toggle::On => rescue::Switch::On,
                toggle::Toggle::Off => rescue::Switch::Off,
            };

            Ok(polish::Settings {
                seed: switch(self.seed),
                improve: switch(self.improve),
                moves: switch(self.moves),
                seed_readings: self.seed_readings,
                improve_readings: self.improve_readings,
                move_readings: self.move_readings,
                order: self.order.rebuild(),
                again: self.again.rebuild(),
                first: self.first.rebuild(),
                draw: self.draw.rebuild()?,
                guided_repair,
                rescue: rescue_switch,
            })
        }
    }

    /// Written form of [`polish::Again`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Again {
        /// Do not repeat polish passes.
        Off,
        /// Repeat after any later pass improves the incumbent.
        Improved,
        /// Repeat when the incumbent improved without having moved yet.
        Unmoved,
    }

    impl Again {
        /// Converts runtime repeat policy to its written form.
        pub fn of(again: polish::Again) -> Again {
            match again {
                polish::Again::Off => Again::Off,
                polish::Again::Improved => Again::Improved,
                polish::Again::Unmoved => Again::Unmoved,
            }
        }

        /// Rebuilds runtime repeat policy from its written form.
        pub fn rebuild(self) -> polish::Again {
            match self {
                Again::Off => polish::Again::Off,
                Again::Improved => polish::Again::Improved,
                Again::Unmoved => polish::Again::Unmoved,
            }
        }
    }

    /// Written form of [`polish::Draw`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Draw {
        /// Which polish passes may draw from the job's extra allowance.
        pub passes: Passes,
        /// Level gate controlling when drawing is allowed.
        #[serde(default, skip_serializing_if = "Gate::is_any")]
        pub gate: Gate,
        /// Optional fraction cap of the extra allowance one level may draw.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub cap: Option<written::Ratio>,
    }

    impl Draw {
        /// Returns `true` when `self` equals [`Draw::default`].
        pub fn is_default(&self) -> bool {
            *self == Draw::default()
        }

        /// Converts runtime draw policy to its written form.
        pub fn of(draw: polish::Draw) -> Draw {
            Draw {
                passes: Passes::of(draw.passes),
                gate: Gate::of(draw.gate),
                cap: draw.cap.map(|cap| written::Ratio {
                    numerator: cap.numerator(),
                    denominator: cap.denominator().get(),
                }),
            }
        }

        /// Rebuilds runtime draw policy from its written form.
        pub fn rebuild(self) -> Result<polish::Draw, written::Error> {
            Ok(polish::Draw {
                passes: self.passes.rebuild(),
                gate: self.gate.rebuild(),
                cap: match self.cap {
                    Some(cap) => Some(ratio::Ratio::new(cap.numerator, cap.denominator)?),
                    None => None,
                },
            })
        }
    }

    /// Written form of [`polish::Gate`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Gate {
        /// Allow drawing at any level.
        #[default]
        Any,
        /// Allow drawing once budget is spent.
        Spent,
        /// Allow drawing when held limits are active.
        Held,
        /// Allow drawing on later levels only.
        Later,
    }

    impl Gate {
        /// Returns `true` when `self` is [`Gate::Any`].
        pub fn is_any(&self) -> bool {
            *self == Gate::Any
        }

        /// Converts runtime draw gate to its written form.
        pub fn of(gate: polish::Gate) -> Gate {
            match gate {
                polish::Gate::Any => Gate::Any,
                polish::Gate::Spent => Gate::Spent,
                polish::Gate::Held => Gate::Held,
                polish::Gate::Later => Gate::Later,
            }
        }

        /// Rebuilds runtime draw gate from its written form.
        pub fn rebuild(self) -> polish::Gate {
            match self {
                Gate::Any => polish::Gate::Any,
                Gate::Spent => polish::Gate::Spent,
                Gate::Held => polish::Gate::Held,
                Gate::Later => polish::Gate::Later,
            }
        }
    }

    /// Written form of [`polish::Passes`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Passes {
        /// No polish passes draw from the job's extra allowance.
        #[default]
        Off,
        /// Every polish pass may draw.
        Every,
        /// Only repeat polish passes may draw.
        Again,
        /// Only rival polish passes may draw.
        Rival,
    }

    impl Passes {
        /// Converts runtime draw-pass selection to its written form.
        pub fn of(passes: polish::Passes) -> Passes {
            match passes {
                polish::Passes::Off => Passes::Off,
                polish::Passes::Every => Passes::Every,
                polish::Passes::Again => Passes::Again,
                polish::Passes::Rival => Passes::Rival,
            }
        }

        /// Rebuilds runtime draw-pass selection from its written form.
        pub fn rebuild(self) -> polish::Passes {
            match self {
                Passes::Off => polish::Passes::Off,
                Passes::Every => polish::Passes::Every,
                Passes::Again => polish::Passes::Again,
                Passes::Rival => polish::Passes::Rival,
            }
        }
    }

    /// Written form of [`polish::First`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum First {
        /// Do not count a first post-move incumbent as lowered.
        #[default]
        Unlowered,
        /// Count a first post-move incumbent as lowered.
        Lowered,
    }

    impl First {
        /// Converts runtime first-incumbent policy to its written form.
        pub fn of(first: polish::First) -> First {
            match first {
                polish::First::Unlowered => First::Unlowered,
                polish::First::Lowered => First::Lowered,
            }
        }

        /// Returns `true` when `self` is [`First::Unlowered`].
        pub fn is_unlowered(&self) -> bool {
            *self == First::Unlowered
        }

        /// Rebuilds runtime first-incumbent policy from its written form.
        pub fn rebuild(self) -> polish::First {
            match self {
                First::Unlowered => polish::First::Unlowered,
                First::Lowered => polish::First::Lowered,
            }
        }
    }

    /// Written form of [`polish::Order`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Order {
        /// Run improvement before the open-and-close move pass.
        Improve,
        /// Run the open-and-close move pass before improvement.
        Move,
    }

    impl Order {
        /// Converts runtime polish pass order to its written form.
        pub fn of(order: polish::Order) -> Order {
            match order {
                polish::Order::Improve => Order::Improve,
                polish::Order::Move => Order::Move,
            }
        }

        /// Rebuilds runtime polish pass order from its written form.
        pub fn rebuild(self) -> polish::Order {
            match self {
                Order::Improve => polish::Order::Improve,
                Order::Move => polish::Order::Move,
            }
        }
    }
}
pub mod pool {
    //! Written cut-pool and root cutting-plane loop settings.

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;
    use milp_core::cut::settings;

    use crate::settings::written::{
        self, append, hold, implied, node, purge, reference, selection, share, toggle,
    };

    /// Serialized form of [`settings::Settings`].
    ///
    /// Omitted when equal to [`Pool::first`] so older bundles replay with legacy root-loop defaults.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Pool {
        /// Bound-gain test terminating root cut rounds.
        pub gain: Gain,
        /// Cut-count cap reference basis.
        pub caps: Caps,
        /// Cut purging policy.
        #[serde(
            default = "purge::Purge::off",
            skip_serializing_if = "purge::Purge::is_off"
        )]
        pub purge: purge::Purge,
        /// Cut-retention policy when moving across levels.
        #[serde(
            default = "hold::Hold::default_hold",
            skip_serializing_if = "hold::Hold::is_default"
        )]
        pub hold: hold::Hold,
        /// Cut scoring and selection settings.
        #[serde(
            default = "selection::Selection::default_selection",
            skip_serializing_if = "selection::Selection::is_default"
        )]
        pub selection: selection::Selection,
        /// Minimum relative bound-gain share.
        #[serde(
            default = "share::Share::first",
            skip_serializing_if = "share::Share::is_first"
        )]
        pub share: share::Share,
        /// Reference value for measuring relative bound gain.
        #[serde(
            default = "reference::Reference::first",
            skip_serializing_if = "reference::Reference::is_first"
        )]
        pub reference: reference::Reference,
        /// Node-level cut separation settings.
        #[serde(
            default = "node::Node::first",
            skip_serializing_if = "node::Node::is_first"
        )]
        pub node: node::Node,
        /// Implied-bound cut family and probing settings.
        #[serde(
            default = "implied::Implied::first",
            skip_serializing_if = "implied::Implied::is_first"
        )]
        pub implied: implied::Implied,
        /// How separated cuts are appended to the LP.
        #[serde(
            default = "append::Append::first",
            skip_serializing_if = "append::Append::is_first"
        )]
        pub append: append::Append,
        /// Deterministic cap on root cutting-plane work relative to the initial LP solve.
        #[serde(default, skip_serializing_if = "WorkCap::is_off")]
        pub work_cap: WorkCap,
        /// Root-loop reduced-cost fixing and implied-bound promotion with constraint propagation.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub root_fixing: toggle::Toggle,
    }

    impl Pool {
        /// Returns the legacy baseline pool settings omitted from bundles.
        pub fn first() -> Pool {
            Pool {
                gain: Gain::Float,
                caps: Caps::Engine,
                purge: purge::Purge::off(),
                hold: hold::Hold::default_hold(),
                selection: selection::Selection::default_selection(),
                share: share::Share::first(),
                reference: reference::Reference::first(),
                node: node::Node::first(),
                implied: implied::Implied::first(),
                append: append::Append::first(),
                work_cap: WorkCap::Off,
                root_fixing: toggle::Toggle::Off,
            }
        }

        /// Returns `true` when `self` equals [`Pool::first`].
        pub fn is_first(&self) -> bool {
            *self == Pool::first()
        }

        /// Converts runtime pool settings to their written form.
        pub fn of(settings: settings::Settings) -> Pool {
            Pool {
                gain: Gain::of(settings.gain),
                caps: Caps::of(settings.caps),
                purge: purge::Purge::of(settings.purge),
                hold: hold::Hold::of(settings.hold),
                selection: selection::Selection::of(settings.selection),
                share: share::Share::of(settings.share),
                reference: reference::Reference::of(settings.reference),
                node: node::Node::of(settings.node),
                implied: implied::Implied::of(settings.implied),
                append: append::Append::of(settings.append),
                work_cap: WorkCap::of(settings.work_cap),
                root_fixing: match settings.root_fixing {
                    settings::RootFixing::Off => toggle::Toggle::Off,
                    settings::RootFixing::On => toggle::Toggle::On,
                },
            }
        }

        /// Rebuilds runtime pool settings from their written form.
        pub fn rebuild(self) -> Result<settings::Settings, written::Error> {
            Ok(settings::Settings {
                gain: self.gain.rebuild(),
                caps: self.caps.rebuild(),
                purge: self.purge.rebuild(),
                hold: self.hold.rebuild(),
                selection: self.selection.rebuild(),
                share: self.share.rebuild()?,
                reference: self.reference.rebuild(),
                node: self.node.rebuild()?,
                implied: self.implied.rebuild()?,
                append: self.append.rebuild(),
                work_cap: self.work_cap.rebuild(),
                root_fixing: match self.root_fixing {
                    toggle::Toggle::Off => settings::RootFixing::Off,
                    toggle::Toggle::On => settings::RootFixing::On,
                },
            })
        }
    }

    /// Written form of [`settings::WorkCap`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum WorkCap {
        /// Do not cap root cut-loop work relative to the initial LP solve.
        #[default]
        Off,
        /// Stop the root cut loop once cut-loop work spent exceeds `max(floor, multiple * rooted)`.
        Multiple {
            /// Multiplier applied to initial root LP solve work.
            multiple: u32,
            /// Minimum work allowance before the multiple cap engages.
            floor: u64,
        },
    }

    impl WorkCap {
        fn is_off(&self) -> bool {
            matches!(self, WorkCap::Off)
        }

        /// Converts runtime work cap to its written form.
        pub fn of(work_cap: settings::WorkCap) -> WorkCap {
            match work_cap {
                settings::WorkCap::Off => WorkCap::Off,
                settings::WorkCap::Multiple { multiple, floor } => WorkCap::Multiple {
                    multiple,
                    floor: floor.get(),
                },
            }
        }

        /// Rebuilds runtime work cap from its written form.
        pub fn rebuild(self) -> settings::WorkCap {
            match self {
                WorkCap::Off => settings::WorkCap::Off,
                WorkCap::Multiple { multiple, floor } => settings::WorkCap::Multiple {
                    multiple,
                    floor: work::Units::new(floor),
                },
            }
        }
    }

    /// Written form of [`settings::Caps`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Caps {
        /// Measure cut caps against engine row count.
        Engine,
        /// Measure cut caps against engine nonzero count.
        EngineNonzeros,
        /// Measure cut caps against problem row count.
        Problem,
    }

    impl Caps {
        /// Converts runtime cap basis to its written form.
        pub fn of(caps: settings::Caps) -> Caps {
            match caps {
                settings::Caps::Engine => Caps::Engine,
                settings::Caps::EngineNonzeros => Caps::EngineNonzeros,
                settings::Caps::Problem => Caps::Problem,
            }
        }

        /// Rebuilds runtime cap basis from its written form.
        pub fn rebuild(self) -> settings::Caps {
            match self {
                Caps::Engine => settings::Caps::Engine,
                Caps::EngineNonzeros => settings::Caps::EngineNonzeros,
                Caps::Problem => settings::Caps::Problem,
            }
        }
    }

    /// Written form of [`settings::Gain`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Gain {
        /// Measure round gain in floating point.
        Float,
        /// Require at least one grid step of improvement.
        Grid,
        /// Require improvement on a grid halved `u32` times.
        Scaled(u32),
        /// Stop after `rounds` without a grid step when the gap is at least `wide` steps.
        Stepped {
            /// Consecutive non-stepping rounds ending the root loop.
            rounds: u64,
            /// Minimum gap in grid steps for a round to count.
            wide: u64,
        },
    }

    impl Gain {
        /// Converts runtime gain test to its written form.
        pub fn of(gain: settings::Gain) -> Gain {
            match gain {
                settings::Gain::Float => Gain::Float,
                settings::Gain::Grid => Gain::Grid,
                settings::Gain::Scaled(shift) => Gain::Scaled(shift.get()),
                settings::Gain::Stepped(stepped) => Gain::Stepped {
                    rounds: stepped.rounds(),
                    wide: stepped.wide(),
                },
            }
        }

        /// Rebuilds runtime gain test from its written form.
        pub fn rebuild(self) -> settings::Gain {
            match self {
                Gain::Float => settings::Gain::Float,
                Gain::Grid => settings::Gain::Grid,
                Gain::Scaled(halvings) => settings::Gain::Scaled(settings::Shift::from(halvings)),
                Gain::Stepped { rounds, wide } => {
                    settings::Gain::Stepped(settings::Stepped::new(rounds, wide))
                }
            }
        }
    }
}
pub mod presolve {
    //! Written exact primal presolve settings (`Presolve`, `Strengthen`).

    use serde::{Deserialize, Serialize};

    use milp_core::presolve::settings;

    /// Serialized form of [`settings::Settings`]; omitted when [`Presolve::Off`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Presolve {
        /// Presolve disabled.
        Off,
        /// Presolve enabled with round, effort, minimum-reduction, and strengthening controls.
        On {
            /// Maximum presolve rounds.
            rounds: u32,
            /// Effort budget multiplier.
            effort: u32,
            /// Minimum removed-nonzero threshold in thousandths.
            least: u32,
            /// Whether exact primal row strengthening runs inside presolve.
            #[serde(
                default = "Strengthen::off",
                skip_serializing_if = "Strengthen::is_off"
            )]
            strengthen: Strengthen,
        },
    }

    impl Presolve {
        /// Returns [`Presolve::Off`].
        pub fn off() -> Presolve {
            Presolve::Off
        }

        /// Returns `true` when `self` is [`Presolve::Off`].
        pub fn is_off(&self) -> bool {
            *self == Presolve::Off
        }

        /// Converts runtime presolve settings to their written form.
        pub fn of(settings: settings::Settings) -> Presolve {
            match settings.mode {
                settings::Mode::Off => Presolve::Off,
                settings::Mode::On(caps) => Presolve::On {
                    rounds: caps.rounds(),
                    effort: caps.effort(),
                    least: caps.least(),
                    strengthen: Strengthen::of(settings.strengthen),
                },
            }
        }

        /// Rebuilds runtime presolve settings from their written form.
        pub fn rebuild(self) -> settings::Settings {
            match self {
                Presolve::Off => settings::Settings::off(),
                Presolve::On {
                    rounds,
                    effort,
                    least,
                    strengthen,
                } => settings::Settings {
                    mode: settings::Mode::On(settings::Caps::new(rounds, effort, least)),
                    strengthen: strengthen.rebuild(),
                },
            }
        }
    }

    /// Written form of [`settings::Strengthen`]; omitted when [`Strengthen::Off`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Strengthen {
        /// Row strengthening disabled.
        #[default]
        Off,
        /// Row strengthening enabled.
        On,
    }

    impl Strengthen {
        /// Returns [`Strengthen::Off`].
        pub fn off() -> Strengthen {
            Strengthen::Off
        }

        /// Returns `true` when `self` is [`Strengthen::Off`].
        pub fn is_off(&self) -> bool {
            *self == Strengthen::Off
        }

        /// Converts runtime row-strengthening switch to its written form.
        pub fn of(value: settings::Strengthen) -> Strengthen {
            match value {
                settings::Strengthen::Off => Strengthen::Off,
                settings::Strengthen::On => Strengthen::On,
            }
        }

        /// Rebuilds runtime row-strengthening switch from its written form.
        pub fn rebuild(self) -> settings::Strengthen {
            match self {
                Strengthen::Off => settings::Strengthen::Off,
                Strengthen::On => settings::Strengthen::On,
            }
        }
    }
}
pub mod propagate {
    //! Written clique and implication propagation settings.

    use serde::{Deserialize, Serialize};

    use crate::settings::written::toggle;
    use crate::tree::propagate;

    /// Serialized form of [`propagate::Settings`].
    ///
    /// Omitted when equal to [`Propagate::absent`] so older bundles replay without the store.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Propagate {
        /// Whether implication propagation is enabled.
        pub implications: toggle::Toggle,
        /// Whether clique propagation is enabled.
        pub cliques: toggle::Toggle,
        /// Whether the store is restricted to the active level (`On`) or all levels (`Off`).
        pub level_k: toggle::Toggle,
        /// Work interval between store sweeps.
        pub sweep: u64,
        /// When the level's store is constructed.
        #[serde(default, skip_serializing_if = "Build::is_begin")]
        pub build: Build,
    }

    impl Propagate {
        /// Converts runtime propagation settings to their written form.
        pub fn of(settings: propagate::Settings) -> Propagate {
            let toggle = |switch: propagate::Switch| match switch {
                propagate::Switch::On => toggle::Toggle::On,
                propagate::Switch::Off => toggle::Toggle::Off,
            };

            Propagate {
                implications: toggle(settings.implications),
                cliques: toggle(settings.cliques),
                level_k: match settings.level {
                    propagate::Mode::Level => toggle::Toggle::On,
                    propagate::Mode::AllLevels => toggle::Toggle::Off,
                },
                sweep: settings.sweep,
                build: Build::of(settings.build),
            }
        }

        /// Rebuilds runtime propagation settings from their written form.
        pub fn rebuild(self) -> propagate::Settings {
            let switch = |toggle: toggle::Toggle| match toggle {
                toggle::Toggle::On => propagate::Switch::On,
                toggle::Toggle::Off => propagate::Switch::Off,
            };

            propagate::Settings {
                implications: switch(self.implications),
                cliques: switch(self.cliques),
                level: match self.level_k {
                    toggle::Toggle::On => propagate::Mode::Level,
                    toggle::Toggle::Off => propagate::Mode::AllLevels,
                },
                sweep: self.sweep,
                build: self.build.rebuild(),
            }
        }

        /// Returns the baseline disabled propagation settings read when omitted from a bundle.
        pub fn absent() -> Propagate {
            Propagate::of(propagate::Settings::default())
        }

        /// Returns `true` when `self` equals [`Propagate::absent`].
        pub fn is_absent(&self) -> bool {
            *self == Propagate::absent()
        }
    }

    /// Written form of [`propagate::Build`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Build {
        /// Build the store when the level begins.
        #[default]
        Begin,
        /// Defer building the store until the branch-and-bound tree opens.
        Tree,
        /// Defer building the store until the branch-and-bound tree processes at least this many nodes.
        After(u32),
    }

    impl Build {
        /// Converts runtime build timing to its written form.
        pub fn of(build: propagate::Build) -> Build {
            match build {
                propagate::Build::Begin => Build::Begin,
                propagate::Build::Tree => Build::Tree,
                propagate::Build::After(nodes) => Build::After(nodes),
            }
        }

        /// Returns `true` when `self` is [`Build::Begin`].
        pub fn is_begin(&self) -> bool {
            *self == Build::Begin
        }

        /// Rebuilds runtime build timing from its written form.
        pub fn rebuild(self) -> propagate::Build {
            match self {
                Build::Begin => propagate::Build::Begin,
                Build::Tree => propagate::Build::Tree,
                Build::After(nodes) => propagate::Build::After(nodes),
            }
        }
    }
}
pub mod proving {
    //! Written LP bound-proving cadence (`Proving`).

    use serde::{Deserialize, Serialize};

    use crate::tree::settings;

    /// When the search's root LPs prove an unfinished chunk's exact bound: at every chunk or only
    /// where it is read; written only off every chunk, so a bundle at the default reads as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Proving {
        /// `each` variant.
        Each,
        /// `asked` variant.
        Asked,
        /// `cutoff` variant.
        Cutoff,
    }

    impl Proving {
        /// Returns the `each` baseline [`Proving`].
        pub fn each() -> Proving {
            Proving::Each
        }

        /// Returns `true` when `self` equals the `each` baseline.
        pub fn is_each(&self) -> bool {
            *self == Proving::Each
        }

        /// Converts runtime settings to [`Proving`].
        pub fn of(proving: settings::Proving) -> Proving {
            match proving {
                settings::Proving::Each => Proving::Each,
                settings::Proving::Asked => Proving::Asked,
                settings::Proving::Cutoff => Proving::Cutoff,
            }
        }

        /// Rebuilds runtime settings from [`Proving`].
        pub fn rebuild(self) -> settings::Proving {
            match self {
                Proving::Each => settings::Proving::Each,
                Proving::Asked => settings::Proving::Asked,
                Proving::Cutoff => settings::Proving::Cutoff,
            }
        }
    }
}
pub mod pump {
    //! Written root feasibility pump settings.

    use serde::{Deserialize, Serialize};

    use crate::tree::pump;

    /// Serialized form of [`pump::Settings`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Pump {
        /// Feasibility pump mode.
        pub mode: Mode,
        /// When the pump first becomes due.
        pub seat: Seat,
        /// Maximum binary pump rounds.
        pub binary_rounds: u32,
        /// Maximum general-integer pump rounds.
        pub integer_rounds: u32,
        /// Work cap as a multiple of root LP work.
        pub work: u32,
        /// Extra work grains beyond the root LP multiple.
        pub grains: u32,
        /// Flip count `(min, max)` range on cycle perturbation.
        pub flips: (u32, u32),
    }

    impl Pump {
        /// Returns the written pump settings, or `None` when equal to the default.
        pub fn of(pump: pump::Settings) -> Option<Pump> {
            (pump != pump::Settings::default()).then_some(Pump {
                mode: Mode::of(pump.mode),
                seat: Seat::of(pump.seat),
                binary_rounds: pump.binary_rounds,
                integer_rounds: pump.integer_rounds,
                work: pump.work,
                grains: pump.grains,
                flips: pump.flips,
            })
        }

        /// Rebuilds runtime pump settings, defaulting when `None`.
        pub fn rebuild(pump: Option<Pump>) -> pump::Settings {
            let Some(pump) = pump else {
                return pump::Settings::default();
            };

            pump::Settings {
                mode: pump.mode.rebuild(),
                seat: pump.seat.rebuild(),
                binary_rounds: pump.binary_rounds,
                integer_rounds: pump.integer_rounds,
                work: pump.work,
                grains: pump.grains,
                flips: pump.flips,
            }
        }
    }

    /// Written form of [`pump::Mode`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Mode {
        /// Disable the root feasibility pump.
        Off,
        /// Project toward integer feasibility only.
        Feasibility,
        /// Blend feasibility projection with objective direction.
        Objective,
    }

    impl Mode {
        /// Converts runtime pump mode to its written form.
        pub fn of(mode: pump::Mode) -> Mode {
            match mode {
                pump::Mode::Off => Mode::Off,
                pump::Mode::Feasibility => Mode::Feasibility,
                pump::Mode::Objective => Mode::Objective,
            }
        }

        /// Rebuilds runtime pump mode from its written form.
        pub fn rebuild(self) -> pump::Mode {
            match self {
                Mode::Off => pump::Mode::Off,
                Mode::Feasibility => pump::Mode::Feasibility,
                Mode::Objective => pump::Mode::Objective,
            }
        }
    }

    /// Written form of [`pump::Seat`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Seat {
        /// Seat after a root cut round.
        RootRound,
        /// Seat immediately after the root LP.
        RootLp,
    }

    impl Seat {
        /// Converts runtime pump seating to its written form.
        pub fn of(seat: pump::Seat) -> Seat {
            match seat {
                pump::Seat::RootRound => Seat::RootRound,
                pump::Seat::RootLp => Seat::RootLp,
            }
        }

        /// Rebuilds runtime pump seating from its written form.
        pub fn rebuild(self) -> pump::Seat {
            match self {
                Seat::RootRound => pump::Seat::RootRound,
                Seat::RootLp => pump::Seat::RootLp,
            }
        }
    }
}
pub mod purge {
    //! Written root-loop cut-purging settings (`Purge`).

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings::purge;

    use crate::settings::written::toggle;

    /// Serialized form of [`purge::Purge`]; omitted when all options are off.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Purge {
        /// Purge slack basic cuts during root rounds.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub root: toggle::Toggle,
        /// Purge newly slack cuts at root cleanup.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub cleanup: toggle::Toggle,
        /// Optional LP row age limit before purging.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub lp_age: Option<u16>,
        /// Purge slack basic cuts when an incumbent improves.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub incumbent: toggle::Toggle,
        /// Deactivate dominated cut rows.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub dominated: toggle::Toggle,
        /// Re-offer purged cuts from the pool when violated again.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub reoffer: toggle::Toggle,
        /// Optional cut-pool age limit before removal.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub pool_age: Option<u16>,
        /// Round index at which aging starts.
        #[serde(default, skip_serializing_if = "Purge::is_zero")]
        pub start: u16,
        /// Age cuts that were not selected rather than only non-violated cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub age_unselected: toggle::Toggle,
    }

    impl Purge {
        /// Returns the all-off legacy baseline omitted from bundles.
        pub fn off() -> Purge {
            Purge::of(purge::Purge::default())
        }

        /// Returns `true` when `self` equals [`Purge::off`].
        pub fn is_off(&self) -> bool {
            *self == Purge::off()
        }

        /// Converts runtime purge settings to their written form.
        pub fn of(settings: purge::Purge) -> Purge {
            let on = |on: bool| match on {
                true => toggle::Toggle::On,
                false => toggle::Toggle::Off,
            };

            Purge {
                root: on(settings.root == purge::Root::Basic),
                cleanup: on(settings.cleanup == purge::Cleanup::New),
                lp_age: settings.lp_age.map(purge::Age::get),
                incumbent: on(settings.incumbent == purge::Incumbent::Basic),
                dominated: on(settings.dominated == purge::Dominated::Deactivated),
                reoffer: on(settings.reoffer == purge::Reoffer::On),
                pool_age: settings.pool_age.map(purge::Age::get),
                start: settings.start.get(),
                age_unselected: on(settings.age_on == purge::AgeOn::NotSelected),
            }
        }

        /// Rebuilds runtime purge settings from their written form.
        pub fn rebuild(self) -> purge::Purge {
            let on = |toggle: toggle::Toggle| toggle == toggle::Toggle::On;

            purge::Purge {
                root: match on(self.root) {
                    true => purge::Root::Basic,
                    false => purge::Root::Off,
                },
                cleanup: match on(self.cleanup) {
                    true => purge::Cleanup::New,
                    false => purge::Cleanup::Off,
                },
                lp_age: self.lp_age.map(purge::Age::new),
                incumbent: match on(self.incumbent) {
                    true => purge::Incumbent::Basic,
                    false => purge::Incumbent::Off,
                },
                dominated: match on(self.dominated) {
                    true => purge::Dominated::Deactivated,
                    false => purge::Dominated::Kept,
                },
                reoffer: match on(self.reoffer) {
                    true => purge::Reoffer::On,
                    false => purge::Reoffer::Off,
                },
                pool_age: self.pool_age.map(purge::Age::new),
                start: purge::Age::new(self.start),
                age_on: match on(self.age_unselected) {
                    true => purge::AgeOn::NotSelected,
                    false => purge::AgeOn::NotViolated,
                },
            }
        }

        fn is_zero(start: &u16) -> bool {
            *start == 0
        }
    }
}
pub mod raise {
    //! Written root bound-raise mode (`Raise`).

    use serde::{Deserialize, Serialize};

    use milp_simplex::engine::settings;

    /// How the search's node LPs wait for their perturbation's raise: on the working objective or on
    /// degenerate pivots; written only off the objective, so a bundle at the default reads as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Raise {
        /// `objective` variant.
        Objective,
        /// `steps` variant.
        Steps,
    }

    impl Raise {
        /// Returns the `objective` baseline [`Raise`].
        pub fn objective() -> Raise {
            Raise::Objective
        }

        /// Returns `true` when `self` equals the `objective` baseline.
        pub fn is_objective(&self) -> bool {
            *self == Raise::Objective
        }

        /// Converts runtime settings to [`Raise`].
        pub fn of(raise: settings::Raise) -> Raise {
            match raise {
                settings::Raise::Objective => Raise::Objective,
                settings::Raise::Steps => Raise::Steps,
            }
        }

        /// Rebuilds runtime settings from [`Raise`].
        pub fn rebuild(self) -> settings::Raise {
            match self {
                Raise::Objective => settings::Raise::Objective,
                Raise::Steps => settings::Raise::Steps,
            }
        }
    }
}
pub mod refactor {
    //! Written LP basis refactorization trigger (`Refactor`).

    use serde::{Deserialize, Serialize};

    use milp_simplex::engine::settings;

    /// The engine's refactorisation trigger for the search's node LPs: a fixed update count, or the
    /// count raised with the rows and ended early once the solves' cost stops amortising; written only
    /// when it is not the fixed count, so a bundle at the default reads as before.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Refactor {
        /// `update limit` variant.
        UpdateLimit,
        /// `amortised` variant.
        Amortised,
    }

    impl Refactor {
        /// Returns the `update limit` baseline [`Refactor`].
        pub fn update_limit() -> Refactor {
            Refactor::UpdateLimit
        }

        /// Returns `true` when `self` equals the `update limit` baseline.
        pub fn is_update_limit(&self) -> bool {
            *self == Refactor::UpdateLimit
        }

        /// Converts runtime settings to [`Refactor`].
        pub fn of(trigger: settings::Trigger) -> Refactor {
            match trigger {
                settings::Trigger::UpdateLimit => Refactor::UpdateLimit,
                settings::Trigger::Amortised => Refactor::Amortised,
            }
        }

        /// Rebuilds runtime settings from [`Refactor`].
        pub fn rebuild(self) -> settings::Trigger {
            match self {
                Refactor::UpdateLimit => settings::Trigger::UpdateLimit,
                Refactor::Amortised => settings::Trigger::Amortised,
            }
        }
    }
}
pub mod reference {
    //! Written root cut-loop bound-gain reference (`Reference`).

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings;

    /// What the root loop weighed a round's gain against with no incumbent.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Reference {
        /// `size` variant.
        Size,
        /// `cumulative` variant.
        Cumulative,
        /// `proven` variant.
        Proven,
    }

    impl Reference {
        /// The bound's own size, as every bundle written before the reference was a setting ran.
        pub fn first() -> Reference {
            Reference::Size
        }

        /// Returns `true` when `self` equals the `first` baseline.
        pub fn is_first(&self) -> bool {
            *self == Reference::first()
        }

        /// Converts runtime settings to [`Reference`].
        pub fn of(reference: settings::Reference) -> Reference {
            match reference {
                settings::Reference::Size => Reference::Size,
                settings::Reference::Cumulative => Reference::Cumulative,
                settings::Reference::Proven => Reference::Proven,
            }
        }

        /// Rebuilds runtime settings from [`Reference`].
        pub fn rebuild(self) -> settings::Reference {
            match self {
                Reference::Size => settings::Reference::Size,
                Reference::Cumulative => settings::Reference::Cumulative,
                Reference::Proven => settings::Reference::Proven,
            }
        }
    }
}
pub mod run_on {
    //! Written near-bound tree run-on policy (`RunOn`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::settings::written;
    use crate::tree::settings as search_settings;

    /// No run-on, or one while the incumbent is within `steps` grid steps of the bound, its room held
    /// to `most` units and to `part` of the allowance where those are written; written only when a
    /// level runs on.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum RunOn {
        /// `off` variant.
        Off,
        /// `near` variant.
        Near {
            /// Written `steps` setting.
            steps: u32,
            /// Written `most` setting.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            most: Option<u64>,
            /// Written `part` setting.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            part: Option<written::Ratio>,
        },
    }

    impl RunOn {
        /// Returns the `off` baseline [`RunOn`].
        pub fn off() -> RunOn {
            RunOn::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == RunOn::Off
        }

        /// Converts runtime settings to [`RunOn`].
        pub fn of(listed: search_settings::RunOn) -> RunOn {
            match listed {
                search_settings::RunOn::Off => RunOn::Off,
                search_settings::RunOn::Near { steps, most, part } => RunOn::Near {
                    steps,
                    most: most.map(work::Units::get),
                    part: part.map(|part| written::Ratio {
                        numerator: part.numerator(),
                        denominator: part.denominator().get(),
                    }),
                },
            }
        }

        /// Rebuilds runtime settings from [`RunOn`].
        pub fn rebuild(self) -> Result<search_settings::RunOn, written::Error> {
            Ok(match self {
                RunOn::Off => search_settings::RunOn::Off,
                RunOn::Near { steps, most, part } => search_settings::RunOn::Near {
                    steps,
                    most: most.map(work::Units::new),
                    part: part
                        .map(|part| ratio::Ratio::new(part.numerator, part.denominator))
                        .transpose()?,
                },
            })
        }
    }
}
pub mod scaling {
    //! Written LP matrix scaling policy (`Scaling`).

    use serde::{Deserialize, Serialize};

    use milp_simplex::engine::settings;

    /// Matrix scaling strategy for LP solves; written only when not `box_row` so earlier bundles replay
    /// unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Scaling {
        /// `box_row` variant (default single-pass box/row scaling).
        BoxRow,
        /// `equilibrated` variant (four-pass alternating power-of-two equilibration).
        Equilibrated,
    }

    impl Scaling {
        /// Returns the `box_row` baseline [`Scaling`].
        pub fn box_row() -> Scaling {
            Scaling::BoxRow
        }

        /// Returns `true` when `self` equals the `box_row` baseline.
        pub fn is_box_row(&self) -> bool {
            *self == Scaling::BoxRow
        }

        /// Converts runtime settings to [`Scaling`].
        pub fn of(scaling: settings::Scaling) -> Scaling {
            match scaling {
                settings::Scaling::BoxRow => Scaling::BoxRow,
                settings::Scaling::Equilibrated => Scaling::Equilibrated,
            }
        }

        /// Rebuilds runtime settings from [`Scaling`].
        pub fn rebuild(self) -> settings::Scaling {
            match self {
                Scaling::BoxRow => settings::Scaling::BoxRow,
                Scaling::Equilibrated => settings::Scaling::Equilibrated,
            }
        }
    }
}
pub mod schedule {
    //! Written level-scheduler settings (`Schedule`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::schedule;

    use crate::settings::written::{self, again, levels, past, stall};

    /// How a job's budget is shared across levels and passes: `levels`, `stall`, `run_on`, `again`,
    /// and `past`, each omitted when at its default. Retired weighted-slice competition fields
    /// (`floor`, `window`, `setup`, `decline`) in older replay bundles are accepted and ignored on
    /// deserialization and omitted when writing new bundles.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Schedule {
        #[serde(
            default = "levels::Levels::even",
            skip_serializing_if = "levels::Levels::is_even"
        )]
        /// Written `levels` setting.
        pub levels: levels::Levels,
        #[serde(
            default = "stall::Stall::off",
            skip_serializing_if = "stall::Stall::is_off"
        )]
        /// Written `stall` setting.
        pub stall: stall::Stall,
        #[serde(
            default = "stall::Stall::off",
            skip_serializing_if = "stall::Stall::is_off"
        )]
        /// Written `run on` setting.
        pub run_on: stall::Stall,
        #[serde(
            default = "again::Again::whole",
            skip_serializing_if = "again::Again::is_whole"
        )]
        /// Written `again` setting.
        pub again: again::Again,
        #[serde(
            default = "past::Past::unbounded",
            skip_serializing_if = "past::Past::is_unbounded"
        )]
        /// Written `past` setting.
        pub past: past::Past,
    }

    impl Default for Schedule {
        fn default() -> Schedule {
            Schedule::of(schedule::Settings::default())
        }
    }

    impl Schedule {
        /// Returns `true` when `self` equals the `default` baseline.
        pub fn is_default(&self) -> bool {
            *self == Schedule::default()
        }

        /// Converts runtime settings to [`Schedule`].
        pub fn of(settings: schedule::Settings) -> Schedule {
            Schedule {
                levels: levels::Levels::of(settings.levels),
                stall: stall::Stall::of(settings.stall),
                run_on: stall::Stall::of(settings.run_on),
                again: again::Again::of(settings.again),
                past: past::Past::of(settings.past),
            }
        }

        /// Rebuilds runtime settings from [`Schedule`].
        pub fn rebuild(self) -> Result<schedule::Settings, written::Error> {
            Ok(schedule::Settings {
                levels: self.levels.rebuild()?,
                stall: self.stall.rebuild()?,
                run_on: self.run_on.rebuild()?,
                again: self.again.rebuild()?,
                past: self.past.rebuild()?,
            })
        }
    }
}
pub mod search {
    //! Written branch-and-bound search settings.

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::settings::written::{
        self, conflict, devex, first_level, lend, link, opening, plunging, propagate, proving,
        pump, raise, refactor, run_on, scaling, search_modes, thrift, toggle, tree, tree_memory,
    };
    use crate::tree::settings as search_settings;

    /// Serialized form of [`crate::tree::settings::Settings`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Search {
        /// LP pivot cap multiplier.
        pub pivot_factor: u32,
        /// LP pivot cap floor.
        pub pivot_floor: u32,
        /// Optional open-node cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub open_nodes: Option<u32>,
        /// Plunge depth ratio.
        pub plunge: written::Ratio,
        /// Reliability branching observation threshold.
        pub reliability: u32,
        /// Strong-branching lookahead candidates.
        pub lookahead: u32,
        /// Depth-decay schedule for strong-branching lookahead.
        #[serde(
            default = "search_modes::LookaheadSchedule::fixed",
            skip_serializing_if = "search_modes::LookaheadSchedule::is_fixed"
        )]
        pub lookahead_schedule: search_modes::LookaheadSchedule,
        /// Pivot cap per strong-branching probe.
        pub strong_pivots: u32,
        /// Strong-branching thrift policy.
        #[serde(
            default = "thrift::Thrift::off",
            skip_serializing_if = "thrift::Thrift::is_off"
        )]
        pub thrift: thrift::Thrift,
        /// Hybrid branching scoring policy.
        #[serde(
            default = "search_modes::HybridMode::unobserved_only",
            skip_serializing_if = "search_modes::HybridMode::is_unobserved_only"
        )]
        pub hybrid: search_modes::HybridMode,
        /// Work budget for strong-branching probes.
        pub probe_budget: u64,
        /// Per-node cumulative probe work cap policy.
        #[serde(
            default = "search_modes::NodeProbeCap::off",
            skip_serializing_if = "search_modes::NodeProbeCap::is_off"
        )]
        pub node_probe_cap: search_modes::NodeProbeCap,
        /// Node interval between rounding dives.
        pub dive_period: u32,
        /// Early rounding dive interval.
        #[serde(default, skip_serializing_if = "Search::is_zero")]
        pub dive_early: u32,
        /// Node threshold ending early rounding dives.
        #[serde(default, skip_serializing_if = "Search::is_zero")]
        pub dive_until: u32,
        /// Pivot limit per rounding dive LP.
        pub dive_pivots: u32,
        /// Work budget for rounding dives.
        pub dive_budget: u64,
        /// Grain multiplier for rounding dives.
        #[serde(
            default = "search_modes::Scale::one",
            skip_serializing_if = "search_modes::Scale::is_one"
        )]
        pub dive_grains: search_modes::Scale,
        /// LP-free shift-and-propagate heuristic at root and periodic no-incumbent tree nodes.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub rapid: toggle::Toggle,
        /// Start set and matrix-size bounds for LP-free shift-and-propagate (`rapid`).
        #[serde(
            default = "search_modes::RapidStarts::standard",
            skip_serializing_if = "search_modes::RapidStarts::is_standard"
        )]
        pub rapid_starts: search_modes::RapidStarts,
        /// LP-seeded and objective-targeted feasibility jump at root and periodic no-incumbent nodes.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub lp_jump: toggle::Toggle,
        /// Relative-gap scaling and intermediate-target polish retries on jump polish.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub scaled_polish: toggle::Toggle,
        /// Extended no-incumbent starts (`LpFloor`, `Lock`), wider repair shifts, and 16k-column caps.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub extended_no_inc: toggle::Toggle,
        /// Early root primal sprint enabled immediately after root LP and initial cuts.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub root_sprint: toggle::Toggle,
        /// Adaptive work-driven effort policy.
        #[serde(
            default = "search_modes::Effort::legacy",
            skip_serializing_if = "search_modes::Effort::is_legacy"
        )]
        pub effort: search_modes::Effort,
        /// Root VUB holdout settings.
        #[serde(
            default = "link::Link::absent",
            skip_serializing_if = "link::Link::is_absent"
        )]
        pub link: link::Link,
        /// Off-path conflict shadow measurement toggle.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub shadowing: toggle::Toggle,
        /// Plunging selection rule.
        #[serde(
            default = "plunging::Plunging::rule",
            skip_serializing_if = "plunging::Plunging::is_rule"
        )]
        pub plunging: plunging::Plunging,
        /// Dual-proof conflict learning settings.
        #[serde(
            default = "conflict::Conflict::absent",
            skip_serializing_if = "conflict::Conflict::is_absent"
        )]
        pub conflict: conflict::Conflict,
        /// Clique and implication propagation settings.
        #[serde(
            default = "propagate::Propagate::absent",
            skip_serializing_if = "propagate::Propagate::is_absent"
        )]
        pub propagate: propagate::Propagate,
        /// Cross-level held-row propagation and bounded binary probing toggle.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub hold_propagate: toggle::Toggle,
        /// Immediate row propagation after node reduced-cost fixing.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub rc_propagate: toggle::Toggle,
        /// Root bound-raise source.
        #[serde(
            default = "raise::Raise::objective",
            skip_serializing_if = "raise::Raise::is_objective"
        )]
        pub raise: raise::Raise,
        /// Dual Devex pricing mode.
        #[serde(
            default = "devex::Devex::off",
            skip_serializing_if = "devex::Devex::is_off"
        )]
        pub devex: devex::Devex,
        /// Basis refactorization trigger.
        #[serde(
            default = "refactor::Refactor::update_limit",
            skip_serializing_if = "refactor::Refactor::is_update_limit"
        )]
        pub refactor: refactor::Refactor,
        /// LP matrix scaling strategy.
        #[serde(
            default = "scaling::Scaling::box_row",
            skip_serializing_if = "scaling::Scaling::is_box_row"
        )]
        pub scaling: scaling::Scaling,
        /// Minimum LP row count for dual rules.
        #[serde(
            default = "search_modes::DualRows::never",
            skip_serializing_if = "search_modes::DualRows::is_never"
        )]
        pub dual_rows: search_modes::DualRows,
        /// Optional separate minimum row count for Devex pricing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub devex_rows: Option<u32>,
        /// Bound-proving cadence.
        #[serde(
            default = "proving::Proving::each",
            skip_serializing_if = "proving::Proving::is_each"
        )]
        pub bound: proving::Proving,
        /// Grain multiplier for root LP chunking.
        #[serde(
            default = "search_modes::Scale::one",
            skip_serializing_if = "search_modes::Scale::is_one"
        )]
        pub scale: search_modes::Scale,
        /// Opening-slice mode.
        #[serde(
            default = "opening::Opening::whole",
            skip_serializing_if = "opening::Opening::is_whole"
        )]
        pub opening: opening::Opening,
        /// Root relaxation lending policy.
        #[serde(
            default = "lend::Lend::open",
            skip_serializing_if = "lend::Lend::is_open"
        )]
        pub lend: lend::Lend,
        /// First-level restriction policy.
        #[serde(
            default = "first_level::FirstLevel::every",
            skip_serializing_if = "first_level::FirstLevel::is_every"
        )]
        pub first: first_level::FirstLevel,
        /// Near-bound run-on policy.
        #[serde(
            default = "run_on::RunOn::off",
            skip_serializing_if = "run_on::RunOn::is_off"
        )]
        pub run_on: run_on::RunOn,
        /// Tree-node lending policy for neighbourhood search.
        #[serde(
            default = "tree::Tree::off",
            skip_serializing_if = "tree::Tree::is_off"
        )]
        pub tree: tree::Tree,
        /// Periodic no-incumbent tree-node RENS lending schedule.
        #[serde(
            default = "tree::TreeRens::off",
            skip_serializing_if = "tree::TreeRens::is_off"
        )]
        pub tree_rens: tree::TreeRens,
        /// Allow in-tree neighbourhood lending down to any positive gap and relax early node gates when gap <= 5%.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub polish_gap: toggle::Toggle,
        /// Allow early RINS lending after 2 nodes on tight-gap or heavy-node trees.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub early_rins: toggle::Toggle,
        /// Deterministic bounded root-restart policy.
        #[serde(
            default = "plunging::Restarts::off",
            skip_serializing_if = "plunging::Restarts::is_off"
        )]
        pub restarts: plunging::Restarts,
        /// Per-node cutting-plane admission gate below the root.
        #[serde(
            default = "search_modes::NodeCutGate::always",
            skip_serializing_if = "search_modes::NodeCutGate::is_always"
        )]
        pub node_cut_gate: search_modes::NodeCutGate,
        /// Open-node tree memory budget policy.
        #[serde(
            default = "tree_memory::TreeMemory::standing",
            skip_serializing_if = "tree_memory::TreeMemory::is_standing"
        )]
        pub tree_memory: tree_memory::TreeMemory,
        /// Optional root feasibility pump override.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub pump: Option<pump::Pump>,
        /// Integral candidate submission work weight per 64 entries.
        #[serde(default, skip_serializing_if = "Search::is_zero")]
        pub submit_per_64: u32,
    }

    impl Search {
        /// Converts runtime search settings to their written form.
        pub fn of(settings: crate::tree::settings::Settings) -> Search {
            let crate::tree::settings::Settings {
                lp:
                    search_settings::Lp {
                        pivot_factor,
                        pivot_floor,
                        raise,
                        devex,
                        refactor,
                        scaling,
                        dual_rows,
                        devex_rows,
                        bound,
                        scale,
                        holdout,
                    },
                branching:
                    search_settings::Branching {
                        reliability,
                        lookahead,
                        lookahead_schedule,
                        strong_pivots,
                        thrift,
                        probe_budget,
                        node_probe_cap,
                        hybrid,
                    },
                diving:
                    search_settings::Diving {
                        period: dive_period,
                        early: dive_early,
                        until: dive_until,
                        pivots: dive_pivots,
                        budget: dive_budget,
                        grains: dive_grains,
                        rapid,
                        rapid_starts,
                        lp_jump,
                        scaled_polish,
                        extended_no_inc,
                    },
                frontier:
                    search_settings::Frontier {
                        open_nodes,
                        plunge,
                        plunging,
                        rins: tree,
                        tree_rens,
                        polish_gap,
                        early_rins,
                        restarts,
                        node_cut_gate,
                        memory: tree_memory,
                    },
                propagation:
                    search_settings::Propagation {
                        store: propagate,
                        hold: hold_propagate,
                        conflict,
                        shadowing,
                        cutoff: _,
                        rc_propagate,
                    },
                level:
                    search_settings::Level {
                        opening,
                        lend,
                        first,
                        run_on,
                        root_sprint,
                        pump,
                        submit_per_64,
                    },
                effort,
            } = settings;

            Search {
                pivot_factor,
                pivot_floor: pivot_floor.get(),
                open_nodes: open_nodes.get(),
                plunge: written::Ratio {
                    numerator: plunge.numerator(),
                    denominator: plunge.denominator().get(),
                },
                reliability: reliability.get(),
                lookahead: lookahead.get(),
                lookahead_schedule: search_modes::LookaheadSchedule::of(lookahead_schedule),
                strong_pivots: strong_pivots.get(),
                thrift: thrift::Thrift::of(thrift),
                hybrid: search_modes::HybridMode::of(hybrid),
                probe_budget: probe_budget.get(),
                node_probe_cap: search_modes::NodeProbeCap::of(node_probe_cap),
                dive_period: dive_period.get().unwrap_or(0),
                dive_early: dive_early.get().unwrap_or(0),
                dive_until: dive_until.get().unwrap_or(0),
                dive_pivots: dive_pivots.get(),
                dive_budget: dive_budget.get(),
                dive_grains: search_modes::Scale::of(dive_grains),
                rapid: toggle::Toggle::of_propagate(rapid),
                rapid_starts: search_modes::RapidStarts::of(rapid_starts),
                lp_jump: toggle::Toggle::of_propagate(lp_jump),
                scaled_polish: toggle::Toggle::of_propagate(scaled_polish),
                extended_no_inc: toggle::Toggle::of_propagate(extended_no_inc),
                root_sprint: toggle::Toggle::of_propagate(root_sprint),
                effort: search_modes::Effort::of(effort),
                link: link::Link::of(holdout),
                shadowing: toggle::Toggle::of_shadowing(shadowing),
                plunging: plunging::Plunging::of(plunging),
                conflict: conflict::Conflict::of(conflict),
                propagate: propagate::Propagate::of(propagate),
                hold_propagate: toggle::Toggle::of_hold_propagate(hold_propagate),
                rc_propagate: toggle::Toggle::of_propagate(rc_propagate),
                raise: raise::Raise::of(raise),
                devex: devex::Devex::of(devex),
                refactor: refactor::Refactor::of(refactor),
                scaling: scaling::Scaling::of(scaling),
                dual_rows: search_modes::DualRows::of(dual_rows),
                devex_rows: devex_rows.map(search_settings::Rows::get),
                bound: proving::Proving::of(bound),
                scale: search_modes::Scale::of(scale),
                opening: opening::Opening::of(opening),
                lend: lend::Lend::of(lend),
                first: first_level::FirstLevel::of(first),
                run_on: run_on::RunOn::of(run_on),
                tree: tree::Tree::of(tree),
                tree_rens: tree::TreeRens::of(tree_rens),
                polish_gap: toggle::Toggle::of_propagate(polish_gap),
                early_rins: toggle::Toggle::of_propagate(early_rins),
                restarts: plunging::Restarts::of(restarts),
                node_cut_gate: search_modes::NodeCutGate::of(node_cut_gate),
                tree_memory: tree_memory::TreeMemory::of(tree_memory),
                pump: pump::Pump::of(pump),
                submit_per_64,
            }
        }

        /// Rebuilds runtime search settings from their written form.
        pub fn rebuild(self) -> Result<crate::tree::settings::Settings, written::Error> {
            Ok(crate::tree::settings::Settings {
                lp: search_settings::Lp {
                    pivot_factor: self.pivot_factor,
                    pivot_floor: self.pivot_floor.into(),
                    raise: self.raise.rebuild(),
                    devex: self.devex.rebuild(),
                    refactor: self.refactor.rebuild(),
                    scaling: self.scaling.rebuild(),
                    dual_rows: self.dual_rows.rebuild(),
                    devex_rows: self.devex_rows.map(search_settings::Rows::new),
                    bound: self.bound.rebuild(),
                    scale: self.scale.rebuild(),
                    holdout: self.link.rebuild()?,
                },
                branching: search_settings::Branching {
                    reliability: search_settings::Observations::new(self.reliability),
                    lookahead: search_settings::Candidates::new(self.lookahead),
                    lookahead_schedule: self.lookahead_schedule.rebuild(),
                    strong_pivots: self.strong_pivots.into(),
                    thrift: self.thrift.rebuild()?,
                    probe_budget: work::Units::new(self.probe_budget),
                    node_probe_cap: self.node_probe_cap.rebuild(),
                    hybrid: self.hybrid.rebuild(),
                },
                diving: search_settings::Diving {
                    period: search_settings::Nodes::new(self.dive_period),
                    early: search_settings::Nodes::new(self.dive_early),
                    until: search_settings::Nodes::new(self.dive_until),
                    pivots: self.dive_pivots.into(),
                    budget: work::Units::new(self.dive_budget),
                    grains: self.dive_grains.rebuild(),
                    rapid: self.rapid.propagate(),
                    rapid_starts: self.rapid_starts.rebuild(),
                    lp_jump: self.lp_jump.propagate(),
                    scaled_polish: self.scaled_polish.propagate(),
                    extended_no_inc: self.extended_no_inc.propagate(),
                },
                frontier: search_settings::Frontier {
                    open_nodes: self
                        .open_nodes
                        .map_or(search_settings::Nodes::off(), search_settings::Nodes::new),
                    plunge: ratio::Ratio::new(self.plunge.numerator, self.plunge.denominator)?,
                    plunging: self.plunging.rebuild(),
                    rins: self.tree.rebuild()?,
                    tree_rens: self.tree_rens.rebuild(),
                    polish_gap: self.polish_gap.propagate(),
                    early_rins: self.early_rins.propagate(),
                    restarts: self.restarts.rebuild(),
                    node_cut_gate: self.node_cut_gate.rebuild()?,
                    memory: self.tree_memory.rebuild()?,
                },
                propagation: search_settings::Propagation {
                    store: self.propagate.rebuild(),
                    hold: self.hold_propagate.hold_propagate(),
                    conflict: self.conflict.rebuild()?,
                    shadowing: self.shadowing.shadowing(),
                    cutoff: crate::tree::settings::Cutoff::Every,
                    rc_propagate: self.rc_propagate.propagate(),
                },
                level: search_settings::Level {
                    opening: self.opening.rebuild(),
                    lend: self.lend.rebuild(),
                    first: self.first.rebuild(),
                    run_on: self.run_on.rebuild()?,
                    root_sprint: self.root_sprint.propagate(),
                    pump: pump::Pump::rebuild(self.pump),
                    submit_per_64: self.submit_per_64,
                },
                effort: self.effort.rebuild()?,
            })
        }

        fn is_zero(count: &u32) -> bool {
            *count == 0
        }
    }
}
pub mod search_modes {
    //! Written scalar threshold and scale wrappers (`DualRows`, `Scale`) for branch-and-bound search settings.

    use std::num::NonZeroU32;

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::effort;
    use crate::settings::written;
    use crate::tree::settings;

    /// Written minimum LP row count for Devex pricing and refactorization triggers.
    ///
    /// Omitted when equal to [`settings::Rows::NEVER`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct DualRows(u32);

    impl DualRows {
        /// Returns the sentinel value disabling row-count gating.
        pub fn never() -> DualRows {
            DualRows(settings::Rows::NEVER.get())
        }

        /// Returns `true` when `self` equals [`DualRows::never`].
        pub fn is_never(&self) -> bool {
            *self == DualRows::never()
        }

        /// Converts a runtime row threshold to its written form.
        pub fn of(rows: settings::Rows) -> DualRows {
            DualRows(rows.get())
        }

        /// Rebuilds a runtime row threshold from its written form.
        pub fn rebuild(self) -> settings::Rows {
            settings::Rows::new(self.0)
        }
    }

    /// Written grain multiplier for root LP chunking and rounding dives.
    ///
    /// Omitted when equal to one so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct Scale(u32);

    impl Scale {
        /// Returns a unit scale (`1`).
        pub fn one() -> Scale {
            Scale(1)
        }

        /// Returns `true` when `self` is one.
        pub fn is_one(&self) -> bool {
            self.0 == 1
        }

        /// Converts a runtime scale to its written form.
        pub fn of(scale: settings::Scale) -> Scale {
            Scale(scale.get())
        }

        /// Rebuilds a runtime scale from its written form.
        pub fn rebuild(self) -> settings::Scale {
            settings::Scale::new(self.0)
        }
    }

    /// Written strong-branching lookahead decay schedule.
    ///
    /// Omitted when equal to [`LookaheadSchedule::Fixed`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum LookaheadSchedule {
        /// Keep lookahead constant at every depth.
        #[default]
        Fixed,
        /// Decay lookahead across depth and disable probing once probes reach `1/2` of node work.
        DepthDecayed,
    }

    impl LookaheadSchedule {
        /// Returns the legacy `fixed` baseline [`LookaheadSchedule`].
        pub fn fixed() -> LookaheadSchedule {
            LookaheadSchedule::Fixed
        }

        /// Returns `true` when `self` equals [`LookaheadSchedule::Fixed`].
        pub fn is_fixed(&self) -> bool {
            *self == LookaheadSchedule::Fixed
        }

        /// Converts runtime [`settings::LookaheadSchedule`] to its written form.
        pub fn of(schedule: settings::LookaheadSchedule) -> LookaheadSchedule {
            match schedule {
                settings::LookaheadSchedule::Fixed => LookaheadSchedule::Fixed,
                settings::LookaheadSchedule::DepthDecayed => LookaheadSchedule::DepthDecayed,
            }
        }

        /// Rebuilds runtime [`settings::LookaheadSchedule`] from its written form.
        pub fn rebuild(self) -> settings::LookaheadSchedule {
            match self {
                LookaheadSchedule::Fixed => settings::LookaheadSchedule::Fixed,
                LookaheadSchedule::DepthDecayed => settings::LookaheadSchedule::DepthDecayed,
            }
        }
    }

    /// Written per-node cumulative probe work limit policy.
    ///
    /// Omitted when equal to [`NodeProbeCap::Off`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum NodeProbeCap {
        /// No per-node cumulative probe cap.
        #[default]
        Off,
        /// Leave `depth == 0` uncapped and cap cumulative probe work per node at `2 * grain` when
        /// `depth > 0`, halved to `1 * grain` once probes reach `1/3` of node work.
        DepthScaled,
    }

    impl NodeProbeCap {
        /// Returns the legacy `off` baseline [`NodeProbeCap`].
        pub fn off() -> NodeProbeCap {
            NodeProbeCap::Off
        }

        /// Returns `true` when `self` equals [`NodeProbeCap::Off`].
        pub fn is_off(&self) -> bool {
            *self == NodeProbeCap::Off
        }

        /// Converts runtime [`settings::NodeProbeCap`] to its written form.
        pub fn of(cap: settings::NodeProbeCap) -> NodeProbeCap {
            match cap {
                settings::NodeProbeCap::Off => NodeProbeCap::Off,
                settings::NodeProbeCap::DepthScaled => NodeProbeCap::DepthScaled,
            }
        }

        /// Rebuilds runtime [`settings::NodeProbeCap`] from its written form.
        pub fn rebuild(self) -> settings::NodeProbeCap {
            match self {
                NodeProbeCap::Off => settings::NodeProbeCap::Off,
                NodeProbeCap::DepthScaled => settings::NodeProbeCap::DepthScaled,
            }
        }
    }

    /// Serialized [`effort::EffortSpec`] configuration for adaptive work-driven effort control.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub struct EffortSpec {
        /// Guaranteed minimum simplex pivots per strong-branching probe side.
        pub min_probe_pivots: NonZeroU32,
        /// Upper simplex pivot ceiling under observation-rate escalation.
        pub max_probe_pivots: NonZeroU32,
        /// Minimum unresolved probe sides before escalation triggers.
        pub min_observation_samples: u64,
        /// Target observed-to-unresolved ratio.
        pub observation_target: written::Ratio,
        /// Target strong-branching share of effective LP ticks.
        pub sb_target_share: written::Ratio,
        /// Minimum scale factor when depth, share, and reliability saturate.
        pub min_sb_scale: written::Ratio,
        /// Depth attenuation half-life.
        pub depth_half_life: NonZeroU32,
        /// LP tick floor in denominator.
        pub lp_floor: u64,
        /// Base two-sided probes targeted per node at full scale.
        pub base_node_probes: NonZeroU32,
        /// Base LP-tick cooldown for first-point heuristic.
        pub first_point_cooldown: u64,
        /// Base LP-tick cooldown for LP-guided dives.
        pub dive_cooldown: u64,
        /// Base LP-tick cooldown for rapid dives.
        pub rapid_cooldown: u64,
        /// Base LP-tick cooldown for LP jumps.
        pub lp_jump_cooldown: u64,
        /// Base LP-tick cooldown for RINS.
        pub rins_cooldown: u64,
        /// Base LP-tick cooldown for tree RENS.
        pub tree_rens_cooldown: u64,
        /// Base LP-tick cooldown for tail completion.
        pub tail_cooldown: u64,
        /// Base LP-tick cooldown for bounded restarts.
        pub restart_cooldown: u64,
        /// Exponential miss backoff cap shift.
        pub backoff_cap_shift: u32,
        /// Minimum root primal sprint budget.
        pub base_root_sprint: u64,
        /// Multiplier on `max(base_root_sprint, root_lp_ticks)`.
        pub root_sprint_factor: NonZeroU32,
    }

    impl EffortSpec {
        /// Converts runtime [`effort::EffortSpec`] to [`EffortSpec`].
        pub fn of(spec: effort::EffortSpec) -> EffortSpec {
            EffortSpec {
                min_probe_pivots: spec.min_probe_pivots,
                max_probe_pivots: spec.max_probe_pivots,
                min_observation_samples: spec.min_observation_samples,
                observation_target: ratio_of(spec.observation_target),
                sb_target_share: ratio_of(spec.sb_target_share),
                min_sb_scale: ratio_of(spec.min_sb_scale),
                depth_half_life: spec.depth_half_life,
                lp_floor: spec.lp_floor.get(),
                base_node_probes: spec.base_node_probes,
                first_point_cooldown: spec.first_point_cooldown.get(),
                dive_cooldown: spec.dive_cooldown.get(),
                rapid_cooldown: spec.rapid_cooldown.get(),
                lp_jump_cooldown: spec.lp_jump_cooldown.get(),
                rins_cooldown: spec.rins_cooldown.get(),
                tree_rens_cooldown: spec.tree_rens_cooldown.get(),
                tail_cooldown: spec.tail_cooldown.get(),
                restart_cooldown: spec.restart_cooldown.get(),
                backoff_cap_shift: spec.backoff_cap_shift,
                base_root_sprint: spec.base_root_sprint.get(),
                root_sprint_factor: spec.root_sprint_factor,
            }
        }

        /// Rebuilds runtime [`effort::EffortSpec`] from [`EffortSpec`].
        pub fn rebuild(self) -> Result<effort::EffortSpec, written::Error> {
            Ok(effort::EffortSpec {
                min_probe_pivots: self.min_probe_pivots,
                max_probe_pivots: self.max_probe_pivots,
                min_observation_samples: self.min_observation_samples,
                observation_target: ratio::Ratio::new(
                    self.observation_target.numerator,
                    self.observation_target.denominator,
                )?,
                sb_target_share: ratio::Ratio::new(
                    self.sb_target_share.numerator,
                    self.sb_target_share.denominator,
                )?,
                min_sb_scale: ratio::Ratio::new(
                    self.min_sb_scale.numerator,
                    self.min_sb_scale.denominator,
                )?,
                depth_half_life: self.depth_half_life,
                lp_floor: work::Units::new(self.lp_floor),
                base_node_probes: self.base_node_probes,
                first_point_cooldown: work::Units::new(self.first_point_cooldown),
                dive_cooldown: work::Units::new(self.dive_cooldown),
                rapid_cooldown: work::Units::new(self.rapid_cooldown),
                lp_jump_cooldown: work::Units::new(self.lp_jump_cooldown),
                rins_cooldown: work::Units::new(self.rins_cooldown),
                tree_rens_cooldown: work::Units::new(self.tree_rens_cooldown),
                tail_cooldown: work::Units::new(self.tail_cooldown),
                restart_cooldown: work::Units::new(self.restart_cooldown),
                backoff_cap_shift: self.backoff_cap_shift,
                base_root_sprint: work::Units::new(self.base_root_sprint),
                root_sprint_factor: self.root_sprint_factor,
            })
        }
    }

    fn ratio_of(r: ratio::Ratio) -> written::Ratio {
        written::Ratio {
            numerator: r.numerator(),
            denominator: r.denominator().get(),
        }
    }

    /// Written adaptive search effort policy.
    ///
    /// Omitted when equal to [`Effort::Legacy`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Effort {
        /// Legacy fixed thresholds.
        #[default]
        Legacy,
        /// Adaptive work-driven effort control with serialized parameters.
        Adaptive(EffortSpec),
    }

    impl Effort {
        /// Returns the legacy baseline [`Effort`].
        pub fn legacy() -> Effort {
            Effort::Legacy
        }

        /// Returns `true` when `self` equals [`Effort::Legacy`].
        pub fn is_legacy(&self) -> bool {
            *self == Effort::Legacy
        }

        /// Converts runtime [`effort::EffortMode`] to [`Effort`].
        pub fn of(mode: effort::EffortMode) -> Effort {
            match mode {
                effort::EffortMode::Legacy => Effort::Legacy,
                effort::EffortMode::Adaptive(spec) => Effort::Adaptive(EffortSpec::of(spec)),
            }
        }

        /// Rebuilds runtime [`effort::EffortMode`] from [`Effort`].
        pub fn rebuild(self) -> Result<effort::EffortMode, written::Error> {
            match self {
                Effort::Legacy => Ok(effort::EffortMode::Legacy),
                Effort::Adaptive(spec) => Ok(effort::EffortMode::Adaptive(spec.rebuild()?)),
            }
        }
    }

    /// Written hybrid branching scoring policy.
    ///
    /// Omitted when equal to [`HybridMode::UnobservedOnly`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HybridMode {
        /// Blend secondary signals only until both sides are observed.
        #[default]
        UnobservedOnly,
        /// Always blend secondary signals and break degenerate zero-gain ties deterministically.
        Always,
    }

    impl HybridMode {
        /// Returns the legacy `unobserved_only` baseline [`HybridMode`].
        pub fn unobserved_only() -> HybridMode {
            HybridMode::UnobservedOnly
        }

        /// Returns `true` when `self` equals the legacy `unobserved_only` baseline.
        pub fn is_unobserved_only(&self) -> bool {
            *self == HybridMode::UnobservedOnly
        }

        /// Converts runtime [`settings::HybridMode`] to its written form.
        pub fn of(mode: settings::HybridMode) -> HybridMode {
            match mode {
                settings::HybridMode::UnobservedOnly => HybridMode::UnobservedOnly,
                settings::HybridMode::Always => HybridMode::Always,
            }
        }

        /// Rebuilds runtime [`settings::HybridMode`] from its written form.
        pub fn rebuild(self) -> settings::HybridMode {
            match self {
                HybridMode::UnobservedOnly => settings::HybridMode::UnobservedOnly,
                HybridMode::Always => settings::HybridMode::Always,
            }
        }
    }

    /// Written rapid shift-and-propagate start-set policy.
    ///
    /// Omitted when equal to [`RapidStarts::Standard`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum RapidStarts {
        /// Standard start set capped at `8_192` columns and `150_000` nonzeros.
        #[default]
        Standard,
        /// Extended start set (`Lock` and `LpFloor`) capped at `32_768` columns and `350_000` nonzeros.
        Extended,
    }

    impl RapidStarts {
        /// Returns the legacy `standard` baseline [`RapidStarts`].
        pub fn standard() -> RapidStarts {
            RapidStarts::Standard
        }

        /// Returns `true` when `self` equals [`RapidStarts::Standard`].
        pub fn is_standard(&self) -> bool {
            *self == RapidStarts::Standard
        }

        /// Converts runtime [`settings::RapidStarts`] to its written form.
        pub fn of(starts: settings::RapidStarts) -> RapidStarts {
            match starts {
                settings::RapidStarts::Standard => RapidStarts::Standard,
                settings::RapidStarts::Extended => RapidStarts::Extended,
            }
        }

        /// Rebuilds runtime [`settings::RapidStarts`] from its written form.
        pub fn rebuild(self) -> settings::RapidStarts {
            match self {
                RapidStarts::Standard => settings::RapidStarts::Standard,
                RapidStarts::Extended => settings::RapidStarts::Extended,
            }
        }
    }

    /// Written per-node cutting-plane admission gate.
    ///
    /// Omitted when equal to [`NodeCutGate::Always`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum NodeCutGate {
        /// Always admit node cuts when `pool.node.separation` is enabled.
        #[default]
        Always,
        /// Admit node cuts only when relative gap `<= max_gap` or root cuts made no progress.
        GapOrRootStall {
            /// Maximum relative gap admitting node cuts regardless of root cut progress.
            max_gap: crate::settings::written::Ratio,
        },
    }

    impl NodeCutGate {
        /// Returns the legacy `always` baseline [`NodeCutGate`].
        pub fn always() -> NodeCutGate {
            NodeCutGate::Always
        }

        /// Returns `true` when `self` equals [`NodeCutGate::Always`].
        pub fn is_always(&self) -> bool {
            *self == NodeCutGate::Always
        }

        /// Converts runtime [`settings::NodeCutGate`] to its written form.
        pub fn of(gate: settings::NodeCutGate) -> NodeCutGate {
            match gate {
                settings::NodeCutGate::Always => NodeCutGate::Always,
                settings::NodeCutGate::GapOrRootStall { max_gap } => NodeCutGate::GapOrRootStall {
                    max_gap: crate::settings::written::Ratio {
                        numerator: max_gap.numerator(),
                        denominator: max_gap.denominator().get(),
                    },
                },
            }
        }

        /// Rebuilds runtime [`settings::NodeCutGate`] from its written form.
        pub fn rebuild(self) -> Result<settings::NodeCutGate, crate::settings::written::Error> {
            match self {
                NodeCutGate::Always => Ok(settings::NodeCutGate::Always),
                NodeCutGate::GapOrRootStall { max_gap } => {
                    Ok(settings::NodeCutGate::GapOrRootStall {
                        max_gap: milp_core::model::ratio::Ratio::new(
                            max_gap.numerator,
                            max_gap.denominator,
                        )?,
                    })
                }
            }
        }
    }
}
pub mod selection {
    //! Written cutting-plane candidate selection settings.

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings::selection;

    use crate::settings::written::toggle;

    /// Serialized form of [`selection::Selection`].
    ///
    /// Omitted when equal to [`Selection::default_selection`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Selection {
        /// Parallelism threshold between selected cuts.
        #[serde(
            default = "Parallel::loose",
            skip_serializing_if = "Parallel::is_loose"
        )]
        pub parallel: Parallel,
        /// Candidate cut ranking score.
        #[serde(
            default = "Score::efficacy",
            skip_serializing_if = "Score::is_efficacy"
        )]
        pub score: Score,
        /// Whether cut persistence scoring is enabled.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub persistence: toggle::Toggle,
        /// Whether per-column selection limits are enabled.
        #[serde(
            default = "toggle::Toggle::off",
            skip_serializing_if = "toggle::Toggle::is_off"
        )]
        pub per_column: toggle::Toggle,
    }

    impl Selection {
        /// Returns the legacy baseline selection settings omitted from bundles.
        pub fn default_selection() -> Selection {
            Selection {
                parallel: Parallel::Loose,
                score: Score::Efficacy,
                persistence: toggle::Toggle::Off,
                per_column: toggle::Toggle::Off,
            }
        }

        /// Returns `true` when `self` equals [`Selection::default_selection`].
        pub fn is_default(&self) -> bool {
            *self == Selection::default_selection()
        }

        /// Converts runtime selection settings to their written form.
        pub fn of(settings: selection::Selection) -> Selection {
            let on = |on: bool| match on {
                true => toggle::Toggle::On,
                false => toggle::Toggle::Off,
            };

            Selection {
                parallel: Parallel::of(settings.parallel),
                score: Score::of(settings.score),
                persistence: on(settings.persistence == selection::Persistence::On),
                per_column: on(settings.per_column == selection::PerColumn::On),
            }
        }

        /// Rebuilds runtime selection settings from their written form.
        pub fn rebuild(self) -> selection::Selection {
            selection::Selection {
                parallel: self.parallel.rebuild(),
                score: self.score.rebuild(),
                persistence: match self.persistence {
                    toggle::Toggle::On => selection::Persistence::On,
                    toggle::Toggle::Off => selection::Persistence::Off,
                },
                per_column: match self.per_column {
                    toggle::Toggle::On => selection::PerColumn::On,
                    toggle::Toggle::Off => selection::PerColumn::Off,
                },
            }
        }
    }

    /// Written form of [`selection::Parallel`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Parallel {
        /// Loose orthogonality filter.
        Loose,
        /// Medium orthogonality filter.
        Half,
        /// Tight orthogonality filter.
        Tight,
    }

    impl Parallel {
        /// Returns the default [`Parallel::Loose`] filter.
        pub fn loose() -> Parallel {
            Parallel::Loose
        }

        /// Returns `true` when `self` is [`Parallel::Loose`].
        pub fn is_loose(&self) -> bool {
            *self == Parallel::Loose
        }

        /// Converts runtime parallelism filter to its written form.
        pub fn of(parallel: selection::Parallel) -> Parallel {
            match parallel {
                selection::Parallel::Loose => Parallel::Loose,
                selection::Parallel::Half => Parallel::Half,
                selection::Parallel::Tight => Parallel::Tight,
            }
        }

        /// Rebuilds runtime parallelism filter from its written form.
        pub fn rebuild(self) -> selection::Parallel {
            match self {
                Parallel::Loose => selection::Parallel::Loose,
                Parallel::Half => selection::Parallel::Half,
                Parallel::Tight => selection::Parallel::Tight,
            }
        }
    }

    /// Written form of [`selection::Score`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Score {
        /// Rank candidates by Euclidean efficacy.
        Efficacy,
        /// Rank candidates by movable-column score.
        Movable,
        /// Rank candidates by integrality score.
        Integral,
    }

    impl Score {
        /// Returns the default [`Score::Efficacy`] ranking.
        pub fn efficacy() -> Score {
            Score::Efficacy
        }

        /// Returns `true` when `self` is [`Score::Efficacy`].
        pub fn is_efficacy(&self) -> bool {
            *self == Score::Efficacy
        }

        /// Converts runtime score rule to its written form.
        pub fn of(score: selection::Score) -> Score {
            match score {
                selection::Score::Efficacy => Score::Efficacy,
                selection::Score::Movable => Score::Movable,
                selection::Score::Integral => Score::Integral,
            }
        }

        /// Rebuilds runtime score rule from its written form.
        pub fn rebuild(self) -> selection::Score {
            match self {
                Score::Efficacy => selection::Score::Efficacy,
                Score::Movable => selection::Score::Movable,
                Score::Integral => selection::Score::Integral,
            }
        }
    }
}
pub mod share {
    //! Written root cut-loop minimum gap-closure share (`Share`).

    use serde::{Deserialize, Serialize};

    use milp_core::cut::settings;

    use crate::settings::written;

    /// The share of the gap a round of the root loop had to close, as the ratio it was set as.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Share {
        /// Written `numerator` setting.
        pub numerator: u32,
        /// Written `denominator` setting.
        pub denominator: u32,
    }

    impl Share {
        /// A thousandth, as every bundle written before the share was a setting ran, fixed here rather
        /// than read from the setting's default, so a bundle without the key replays it whatever the default.
        pub fn first() -> Share {
            Share {
                numerator: 1,
                denominator: 1_000,
            }
        }

        /// Returns `true` when `self` equals the `first` baseline.
        pub fn is_first(&self) -> bool {
            *self == Share::first()
        }

        /// Converts runtime settings to [`Share`].
        pub fn of(share: settings::Share) -> Share {
            Share {
                numerator: share.numerator(),
                denominator: share.denominator(),
            }
        }

        /// Rebuilds runtime settings from [`Share`].
        pub fn rebuild(self) -> Result<settings::Share, written::Error> {
            settings::Share::new(self.numerator, self.denominator)
                .ok_or(written::Error::Setting { name: "pool.share" })
        }
    }
}
pub mod stall {
    //! Written level-run stall detection rule (`Stall`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::schedule;
    use milp_core::model::ratio;

    use crate::settings::written;

    /// Whether a level's run ends once the work since the last slice that closed any gap reaches the
    /// written part of the work up to it, and under `quiet` also where no slice closed any; written
    /// only when it does.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Stall {
        /// `off` variant.
        Off,
        /// `after` variant.
        After(written::Ratio),
        /// `quiet` variant.
        Quiet(written::Ratio),
    }

    impl Stall {
        /// Returns the `off` baseline [`Stall`].
        pub fn off() -> Stall {
            Stall::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Stall::Off
        }

        /// Converts runtime settings to [`Stall`].
        pub fn of(stall: schedule::Stall) -> Stall {
            match stall {
                schedule::Stall::Off => Stall::Off,
                schedule::Stall::After(after) => Stall::After(Stall::written(after)),
                schedule::Stall::Quiet(after) => Stall::Quiet(Stall::written(after)),
            }
        }

        /// Rebuilds runtime settings from [`Stall`].
        pub fn rebuild(self) -> Result<schedule::Stall, written::Error> {
            Ok(match self {
                Stall::Off => schedule::Stall::Off,
                Stall::After(after) => {
                    schedule::Stall::After(ratio::Ratio::new(after.numerator, after.denominator)?)
                }
                Stall::Quiet(after) => {
                    schedule::Stall::Quiet(ratio::Ratio::new(after.numerator, after.denominator)?)
                }
            })
        }

        fn written(after: ratio::Ratio) -> written::Ratio {
            written::Ratio {
                numerator: after.numerator(),
                denominator: after.denominator().get(),
            }
        }
    }
}
pub mod steered {
    //! Written post-member unsteered/steered construction settings.

    pub mod gate {
        //! Written gating rules for the post-member steered/unsteered construction pass.

        use serde::{Deserialize, Serialize};

        use milp_core::control::work;
        use milp_core::model::ratio;

        use crate::member::steered::gate;
        use crate::settings::written;

        /// Written form of [`gate::Gate`].
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Gate {
            /// Always run the pass.
            #[default]
            Always,
            /// Run when the root LP has not finished after `after` work units.
            Unrooted {
                /// Minimum work spent since level open.
                after: u64,
            },
            /// Run when no incumbent is held yet.
            Unheld,
            /// Run when the relative gap exceeds `above` for incumbents found by `by`.
            Gapped {
                /// Minimum relative optimality gap threshold.
                above: written::Ratio,
                /// Which incumbent finders count as holding an incumbent.
                #[serde(default, skip_serializing_if = "By::is_member")]
                by: By,
            },
        }

        impl Gate {
            /// Returns `true` when `self` is [`Gate::Always`].
            pub fn is_always(&self) -> bool {
                *self == Gate::Always
            }

            /// Converts a runtime gate to its written form.
            pub fn of(gate: gate::Gate) -> Gate {
                match gate {
                    gate::Gate::Always => Gate::Always,
                    gate::Gate::Unrooted { after } => Gate::Unrooted { after: after.get() },
                    gate::Gate::Unheld => Gate::Unheld,
                    gate::Gate::Gapped { above, by } => Gate::Gapped {
                        above: written::Ratio {
                            numerator: above.numerator(),
                            denominator: above.denominator().get(),
                        },
                        by: By::of(by),
                    },
                }
            }

            /// Rebuilds a runtime gate from its written form.
            pub fn rebuild(self) -> Result<gate::Gate, written::Error> {
                Ok(match self {
                    Gate::Always => gate::Gate::Always,
                    Gate::Unrooted { after } => gate::Gate::Unrooted {
                        after: work::Units::new(after),
                    },
                    Gate::Unheld => gate::Gate::Unheld,
                    Gate::Gapped { above, by } => gate::Gate::Gapped {
                        above: ratio::Ratio::new(above.numerator, above.denominator)?,
                        by: by.rebuild(),
                    },
                })
            }
        }

        /// Written form of [`gate::By`].
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum By {
            /// Admit only incumbents found by portfolio members.
            #[default]
            Member,
            /// Admit incumbents from any source.
            Any,
        }

        impl By {
            /// Returns `true` when `self` is [`By::Member`].
            pub fn is_member(&self) -> bool {
                *self == By::Member
            }

            /// Converts runtime incumbent-finder filter to its written form.
            pub fn of(by: gate::By) -> By {
                match by {
                    gate::By::Member => By::Member,
                    gate::By::Any => By::Any,
                }
            }

            /// Rebuilds runtime incumbent-finder filter from its written form.
            pub fn rebuild(self) -> gate::By {
                match self {
                    By::Member => gate::By::Member,
                    By::Any => gate::By::Any,
                }
            }
        }

        /// Written form of [`gate::Held`].
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Held {
            /// Count any incumbent as held.
            #[default]
            Any,
            /// Count only incumbents not carried from a warm start.
            Unstarted,
        }

        impl Held {
            /// Returns `true` when `self` is [`Held::Any`].
            pub fn is_any(&self) -> bool {
                *self == Held::Any
            }

            /// Converts runtime held-incumbent filter to its written form.
            pub fn of(held: gate::Held) -> Held {
                match held {
                    gate::Held::Any => Held::Any,
                    gate::Held::Unstarted => Held::Unstarted,
                }
            }

            /// Rebuilds runtime held-incumbent filter from its written form.
            pub fn rebuild(self) -> gate::Held {
                match self {
                    Held::Any => gate::Held::Any,
                    Held::Unstarted => gate::Held::Unstarted,
                }
            }
        }
    }

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::member::steered::{self, after};
    use crate::settings::written;

    /// Serialized post-member steered/unsteered construction settings.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Steered {
        /// Pass disabled.
        Off,
        /// Pass enabled with the given arm, gating, and post-member construction options.
        On {
            /// Construction arm.
            arm: Arm,
            /// Optional reading cap for post-member constructions.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            readings: Option<u64>,
            /// Optional level-work share for post-member constructions.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            after_share: Option<written::Ratio>,
            /// Gating condition on the level state.
            #[serde(default, skip_serializing_if = "gate::Gate::is_always")]
            gate: gate::Gate,
            /// Optional per-construction entry cap.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            after_entries: Option<u64>,
            /// Early-stop policy for post-member constructions.
            #[serde(default, skip_serializing_if = "Stop::is_never")]
            after_stop: Stop,
            /// Construction ordering policy.
            #[serde(default, skip_serializing_if = "Order::is_queued")]
            after_order: Order,
            /// Row-pressure fallback policy.
            #[serde(default, skip_serializing_if = "Fallback::is_off")]
            after_fallback: Fallback,
            /// Which incumbents count as held for gating.
            #[serde(default, skip_serializing_if = "gate::Held::is_any")]
            held: gate::Held,
        },
    }

    impl Steered {
        /// Returns [`Steered::Off`].
        pub fn off() -> Steered {
            Steered::Off
        }

        /// Returns `true` when `self` is [`Steered::Off`].
        pub fn is_off(&self) -> bool {
            *self == Steered::Off
        }

        /// Converts runtime steered-construction settings to their written form.
        pub fn of(settings: steered::Settings) -> Steered {
            let fraction = |ratio: ratio::Ratio| written::Ratio {
                numerator: ratio.numerator(),
                denominator: ratio.denominator().get(),
            };
            let Some(arm) = Arm::of(settings.arm) else {
                return Steered::Off;
            };

            Steered::On {
                arm,
                readings: (settings.pass.readings != after::After::default().readings)
                    .then_some(settings.pass.readings),
                after_share: settings.pass.share.map(fraction),
                gate: gate::Gate::of(settings.gate),
                after_entries: settings.pass.entries,
                after_stop: Stop::of(settings.pass.stop),
                after_order: Order::of(settings.pass.order),
                after_fallback: Fallback::of(settings.pass.fallback),
                held: gate::Held::of(settings.held),
            }
        }

        /// Rebuilds runtime steered-construction settings from their written form.
        pub fn rebuild(self) -> Result<steered::Settings, written::Error> {
            let defaults = steered::Settings::default();
            let Steered::On {
                arm,
                readings,
                after_share,
                gate: gated,
                after_entries,
                after_stop,
                after_order,
                after_fallback,
                held,
            } = self
            else {
                return Ok(defaults);
            };

            Ok(steered::Settings {
                arm: arm.rebuild(),
                pass: after::After {
                    readings: readings.unwrap_or(defaults.pass.readings),
                    share: after_share
                        .map(|share| ratio::Ratio::new(share.numerator, share.denominator))
                        .transpose()?
                        .or(defaults.pass.share),
                    entries: after_entries.or(defaults.pass.entries),
                    stop: after_stop.rebuild(),
                    order: after_order.rebuild(),
                    fallback: after_fallback.rebuild(),
                },
                gate: gated.rebuild()?,
                held: held.rebuild(),
            })
        }
    }

    /// Written form of an enabled [`steered::Arm`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Arm {
        /// Unsteered constructions.
        Unsteered,
    }

    impl Arm {
        /// Converts a runtime arm to its written form, returning `None` for [`steered::Arm::Off`].
        pub fn of(arm: steered::Arm) -> Option<Arm> {
            match arm {
                steered::Arm::Off => None,
                steered::Arm::Unsteered => Some(Arm::Unsteered),
            }
        }

        /// Rebuilds a runtime arm from its written form.
        pub fn rebuild(self) -> steered::Arm {
            match self {
                Arm::Unsteered => steered::Arm::Unsteered,
            }
        }
    }

    /// Written form of [`after::Fallback`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Fallback {
        /// Disable row-pressure fallback rounds.
        #[default]
        Off,
        /// Run a row-pressure fallback pass with the configured weighting and backtrack cap.
        Pressed {
            /// Whether a cost-ordered tie-broken round runs first.
            #[serde(default, skip_serializing_if = "Tied::is_skipped")]
            tied: Tied,
            /// Row weighting rule.
            weight: Weight,
            /// Maximum fill backtracks.
            backtracks: u32,
        },
    }

    impl Fallback {
        /// Returns `true` when `self` is [`Fallback::Off`].
        pub fn is_off(&self) -> bool {
            *self == Fallback::Off
        }

        /// Converts runtime fallback settings to their written form.
        pub fn of(fallback: after::Fallback) -> Fallback {
            match fallback {
                after::Fallback::Off => Fallback::Off,
                after::Fallback::Pressed {
                    tied,
                    weight,
                    backtracks,
                } => Fallback::Pressed {
                    tied: Tied::of(tied),
                    weight: Weight::of(weight),
                    backtracks,
                },
            }
        }

        /// Rebuilds runtime fallback settings from their written form.
        pub fn rebuild(self) -> after::Fallback {
            match self {
                Fallback::Off => after::Fallback::Off,
                Fallback::Pressed {
                    tied,
                    weight,
                    backtracks,
                } => after::Fallback::Pressed {
                    tied: tied.rebuild(),
                    weight: weight.rebuild(),
                    backtracks,
                },
            }
        }
    }

    /// Written form of [`after::Tied`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Tied {
        /// Skip the cost-ordered tie-broken preliminary round.
        #[default]
        Skipped,
        /// Run a cost-ordered tie-broken round before the pressure round.
        First,
    }

    impl Tied {
        /// Returns `true` when `self` is [`Tied::Skipped`].
        pub fn is_skipped(&self) -> bool {
            *self == Tied::Skipped
        }

        /// Converts runtime tie-round policy to its written form.
        pub fn of(tied: after::Tied) -> Tied {
            match tied {
                after::Tied::Skipped => Tied::Skipped,
                after::Tied::First => Tied::First,
            }
        }

        /// Rebuilds runtime tie-round policy from its written form.
        pub fn rebuild(self) -> after::Tied {
            match self {
                Tied::Skipped => after::Tied::Skipped,
                Tied::First => after::Tied::First,
            }
        }
    }

    /// Written form of [`after::Weight`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Weight {
        /// Weight rows evenly.
        #[default]
        Even,
        /// Weight tighter rows more heavily.
        Tight,
    }

    impl Weight {
        /// Converts runtime row weighting to its written form.
        pub fn of(weight: after::Weight) -> Weight {
            match weight {
                after::Weight::Even => Weight::Even,
                after::Weight::Tight => Weight::Tight,
            }
        }

        /// Rebuilds runtime row weighting from its written form.
        pub fn rebuild(self) -> after::Weight {
            match self {
                Weight::Even => after::Weight::Even,
                Weight::Tight => after::Weight::Tight,
            }
        }
    }

    /// Written form of [`after::Order`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Order {
        /// Run constructions in queue order.
        #[default]
        Queued,
        /// Run shortfall constructions last.
        ShortfallLast,
    }

    impl Order {
        /// Returns `true` when `self` is [`Order::Queued`].
        pub fn is_queued(&self) -> bool {
            *self == Order::Queued
        }

        /// Converts runtime construction order to its written form.
        pub fn of(order: after::Order) -> Order {
            match order {
                after::Order::Queued => Order::Queued,
                after::Order::ShortfallLast => Order::ShortfallLast,
            }
        }

        /// Rebuilds runtime construction order from its written form.
        pub fn rebuild(self) -> after::Order {
            match self {
                Order::Queued => after::Order::Queued,
                Order::ShortfallLast => after::Order::ShortfallLast,
            }
        }
    }

    /// Written form of [`after::Stop`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Stop {
        /// Run all scheduled constructions without early stop.
        #[default]
        Never,
        /// Stop after finding the first feasible point when no incumbent exists.
        Point,
        /// Stop after finding the first rival to the current incumbent.
        Rival,
    }

    impl Stop {
        /// Returns `true` when `self` is [`Stop::Never`].
        pub fn is_never(&self) -> bool {
            *self == Stop::Never
        }

        /// Converts runtime stop policy to its written form.
        pub fn of(stop: after::Stop) -> Stop {
            match stop {
                after::Stop::Never => Stop::Never,
                after::Stop::Point => Stop::Point,
                after::Stop::Rival => Stop::Rival,
            }
        }

        /// Rebuilds runtime stop policy from its written form.
        pub fn rebuild(self) -> after::Stop {
            match self {
                Stop::Never => after::Stop::Never,
                Stop::Point => after::Stop::Point,
                Stop::Rival => after::Stop::Rival,
            }
        }
    }
}
pub mod thrift {
    //! Written strong-branching pivot-thrift rule (`Thrift`).

    use serde::{Deserialize, Serialize};

    use milp_core::model::ratio;

    use crate::settings::written;
    use crate::tree::settings as search_settings;

    /// When strong branching takes fewer pivots per child: never, or once the level's probes have
    /// spent `share` of its node work, then `pivots` each. A bundle written before the setting was
    /// solved without it, so one with no `thrift` key reads as off, and off is never written.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Thrift {
        /// `off` variant.
        Off,
        /// `share` variant.
        Share {
            /// Written `share` setting.
            share: written::Ratio,
            /// Written `pivots` setting.
            pivots: u32,
        },
    }

    impl Thrift {
        /// Returns the `off` baseline [`Thrift`].
        pub fn off() -> Thrift {
            Thrift::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Thrift::Off
        }

        /// Converts runtime settings to [`Thrift`].
        pub fn of(thrift: search_settings::Thrift) -> Thrift {
            match thrift {
                search_settings::Thrift::Off => Thrift::Off,
                search_settings::Thrift::Share { share, pivots } => Thrift::Share {
                    share: written::Ratio {
                        numerator: share.numerator(),
                        denominator: share.denominator().get(),
                    },
                    pivots: pivots.get(),
                },
            }
        }

        /// Rebuilds runtime settings from [`Thrift`].
        pub fn rebuild(self) -> Result<search_settings::Thrift, written::Error> {
            Ok(match self {
                Thrift::Off => search_settings::Thrift::Off,
                Thrift::Share { share, pivots } => search_settings::Thrift::Share {
                    share: ratio::Ratio::new(share.numerator, share.denominator)?,
                    pivots: pivots.into(),
                },
            })
        }
    }
}
pub mod toggle {
    //! Written two-variant `on`/`off` switch (`Toggle`).

    use serde::{Deserialize, Serialize};

    /// A setting that is on or off: the cut loop or one cut family, the search's shadow, a pass after
    /// a level's members, or a switch of the caller's own.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Toggle {
        /// `on` variant.
        On,
        /// `off` variant.
        Off,
    }

    impl Toggle {
        /// Returns the `off` baseline [`Toggle`].
        pub fn off() -> Toggle {
            Toggle::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Toggle::Off
        }

        /// Converts runtime conflict-shadowing setting to [`Toggle`].
        pub fn of_shadowing(shadowing: crate::tree::settings::Shadowing) -> Toggle {
            match shadowing {
                crate::tree::settings::Shadowing::On => Toggle::On,
                crate::tree::settings::Shadowing::Off => Toggle::Off,
            }
        }

        /// Rebuilds runtime conflict-shadowing setting from [`Toggle`].
        pub fn shadowing(self) -> crate::tree::settings::Shadowing {
            match self {
                Toggle::On => crate::tree::settings::Shadowing::On,
                Toggle::Off => crate::tree::settings::Shadowing::Off,
            }
        }

        /// Converts runtime held-row propagation setting to [`Toggle`].
        pub fn of_hold_propagate(hold_propagate: crate::tree::settings::HoldPropagate) -> Toggle {
            match hold_propagate {
                crate::tree::settings::HoldPropagate::On => Toggle::On,
                crate::tree::settings::HoldPropagate::Off => Toggle::Off,
            }
        }

        /// Rebuilds runtime held-row propagation setting from [`Toggle`].
        pub fn hold_propagate(self) -> crate::tree::settings::HoldPropagate {
            match self {
                Toggle::On => crate::tree::settings::HoldPropagate::On,
                Toggle::Off => crate::tree::settings::HoldPropagate::Off,
            }
        }

        /// Converts runtime propagation switch to [`Toggle`].
        pub fn of_propagate(switch: crate::tree::propagate::Switch) -> Toggle {
            match switch {
                crate::tree::propagate::Switch::On => Toggle::On,
                crate::tree::propagate::Switch::Off => Toggle::Off,
            }
        }

        /// Rebuilds runtime propagation switch from [`Toggle`].
        pub fn propagate(self) -> crate::tree::propagate::Switch {
            match self {
                Toggle::On => crate::tree::propagate::Switch::On,
                Toggle::Off => crate::tree::propagate::Switch::Off,
            }
        }
    }
}
pub mod tree {
    //! Written tree-node neighbourhood lending policy (`Tree`).

    use serde::{Deserialize, Serialize};

    use crate::settings::written::{self, allowance};
    use crate::tree::settings as search_settings;
    use crate::tree::settings::tree;

    /// No neighbourhood search at the tree's nodes, or one on the node-counted gate and the allowance
    /// written; written only when a level's tree lends.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Tree {
        /// `off` variant.
        Off,
        /// `rins` variant.
        Rins {
            /// Written `period` setting.
            period: u32,
            /// Written `min nodes` setting.
            min_nodes: u32,
            /// Written `wait` setting.
            wait: u32,
            /// Written `allowance` setting.
            allowance: allowance::Allowance,
        },
    }

    impl Tree {
        /// Returns the `off` baseline [`Tree`].
        pub fn off() -> Tree {
            Tree::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == Tree::Off
        }

        /// Converts runtime settings to [`Tree`].
        pub fn of(listed: tree::Tree) -> Tree {
            match listed {
                tree::Tree::Off => Tree::Off,
                tree::Tree::Rins {
                    period,
                    min_nodes,
                    wait,
                    allowance,
                } => Tree::Rins {
                    period: period.get().unwrap_or(0),
                    min_nodes: min_nodes.get().unwrap_or(0),
                    wait: wait.get().unwrap_or(0),
                    allowance: allowance::Allowance::of(allowance),
                },
            }
        }

        /// Rebuilds runtime settings from [`Tree`].
        pub fn rebuild(self) -> Result<tree::Tree, written::Error> {
            Ok(match self {
                Tree::Off => tree::Tree::Off,
                Tree::Rins {
                    period,
                    min_nodes,
                    wait,
                    allowance,
                } => tree::Tree::Rins {
                    period: search_settings::Nodes::new(period),
                    min_nodes: search_settings::Nodes::new(min_nodes),
                    wait: search_settings::Nodes::new(wait),
                    allowance: allowance.rebuild()?,
                },
            })
        }
    }

    /// Written form of [`tree::TreeRens`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum TreeRens {
        /// Never lend open-tree node optima for RENS while no incumbent is held.
        #[default]
        Off,
        /// Periodic tree RENS schedule.
        Periodic {
            /// First processed node count eligible for tree RENS lending.
            start: u32,
            /// Base node interval between consecutive tree RENS lends.
            period: u32,
            /// Maximum tree RENS lends per level.
            max_runs: u32,
            /// Work cap in multiples of `grain` per tree RENS sub-solve.
            grains: u32,
        },
    }

    impl TreeRens {
        /// Returns the `off` baseline [`TreeRens`].
        pub fn off() -> TreeRens {
            TreeRens::Off
        }

        /// Returns `true` when `self` equals the `off` baseline.
        pub fn is_off(&self) -> bool {
            *self == TreeRens::Off
        }

        /// Converts runtime settings to [`TreeRens`].
        pub fn of(listed: tree::TreeRens) -> TreeRens {
            match listed {
                tree::TreeRens::Off => TreeRens::Off,
                tree::TreeRens::Periodic {
                    start,
                    period,
                    max_runs,
                    grains,
                } => TreeRens::Periodic {
                    start: start.get().unwrap_or(0),
                    period: period.get().unwrap_or(0),
                    max_runs,
                    grains,
                },
            }
        }

        /// Rebuilds runtime settings from [`TreeRens`].
        pub fn rebuild(self) -> tree::TreeRens {
            match self {
                TreeRens::Off => tree::TreeRens::Off,
                TreeRens::Periodic {
                    start,
                    period,
                    max_runs,
                    grains,
                } => tree::TreeRens::Periodic {
                    start: search_settings::Nodes::new(start),
                    period: search_settings::Nodes::new(period),
                    max_runs,
                    grains,
                },
            }
        }
    }
}
pub mod tree_memory {
    //! Written branch-and-bound tree memory budget settings.

    use serde::{Deserialize, Serialize};

    use milp_core::control::memory;
    use milp_core::model::ratio;

    use crate::settings::written;
    use crate::tree::settings::tree_memory;

    /// Serialized form of [`tree_memory::TreeMemory`].
    ///
    /// Omitted when equal to [`TreeMemory::standing`] so older bundles replay unchanged.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct TreeMemory {
        /// Optional hard byte cap for open tree nodes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub hard: Option<u64>,
        /// Soft cap as a fraction of the hard cap.
        pub soft: written::Ratio,
        /// Optional explicit soft byte cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub soft_bytes: Option<u64>,
        /// Warm-start basis retention policy.
        #[serde(
            default = "WarmPart::standing",
            skip_serializing_if = "WarmPart::is_default"
        )]
        pub warm: WarmPart,
        /// Node-selection switch policy past the soft cap.
        #[serde(
            default = "Switch::standing",
            skip_serializing_if = "Switch::is_default"
        )]
        pub switch: Switch,
        /// Weight-shedding policy after switching.
        #[serde(
            default = "Shedding::standing",
            skip_serializing_if = "Shedding::is_default"
        )]
        pub shedding: Shedding,
    }

    impl TreeMemory {
        /// Returns the default written tree memory settings.
        pub fn standing() -> TreeMemory {
            TreeMemory::of(tree_memory::TreeMemory::default())
        }

        /// Returns `true` when `self` equals [`TreeMemory::standing`].
        pub fn is_standing(&self) -> bool {
            *self == TreeMemory::standing()
        }

        /// Converts runtime tree memory settings to their written form.
        pub fn of(listed: tree_memory::TreeMemory) -> TreeMemory {
            TreeMemory {
                hard: listed.hard.map(memory::Bytes::get),
                soft: written::Ratio {
                    numerator: listed.soft.numerator(),
                    denominator: listed.soft.denominator().get(),
                },
                soft_bytes: listed.soft_bytes.map(memory::Bytes::get),
                warm: WarmPart::of(listed.warm),
                switch: Switch::of(listed.switch),
                shedding: Shedding::of(listed.shedding),
            }
        }

        /// Rebuilds runtime tree memory settings from their written form.
        pub fn rebuild(self) -> Result<tree_memory::TreeMemory, written::Error> {
            Ok(tree_memory::TreeMemory {
                hard: self.hard.map(memory::Bytes::new),
                soft: ratio::Ratio::new(self.soft.numerator, self.soft.denominator)?,
                soft_bytes: self.soft_bytes.map(memory::Bytes::new),
                warm: self.warm.rebuild(),
                switch: self.switch.rebuild(),
                shedding: self.shedding.rebuild(),
            })
        }
    }

    /// Written form of [`tree_memory::Shedding`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Shedding {
        /// Keep edge weights after switching.
        Off,
        /// Shed edge weights on nodes created after switching.
        Switched,
    }

    impl Shedding {
        /// Returns the search default shedding policy.
        pub fn standing() -> Shedding {
            Shedding::of(tree_memory::Shedding::default())
        }

        /// Returns `true` when `self` equals [`Shedding::standing`].
        pub fn is_default(&self) -> bool {
            *self == Shedding::standing()
        }

        /// Converts runtime shedding policy to its written form.
        pub fn of(listed: tree_memory::Shedding) -> Shedding {
            match listed {
                tree_memory::Shedding::Off => Shedding::Off,
                tree_memory::Shedding::Switched => Shedding::Switched,
            }
        }

        /// Rebuilds runtime shedding policy from its written form.
        pub fn rebuild(self) -> tree_memory::Shedding {
            match self {
                Shedding::Off => tree_memory::Shedding::Off,
                Shedding::Switched => tree_memory::Shedding::Switched,
            }
        }
    }

    /// Written form of [`tree_memory::Switch`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Switch {
        /// Do not switch traversal mode past the soft cap.
        Off,
        /// Switch to depth-first traversal permanently once the soft cap is reached.
        OneWay,
        /// Switch to depth-first past the soft cap and back once below it.
        Back,
    }

    impl Switch {
        /// Returns the search default switch policy.
        pub fn standing() -> Switch {
            Switch::of(tree_memory::Switch::default())
        }

        /// Returns `true` when `self` equals [`Switch::standing`].
        pub fn is_default(&self) -> bool {
            *self == Switch::standing()
        }

        /// Converts runtime switch policy to its written form.
        pub fn of(listed: tree_memory::Switch) -> Switch {
            match listed {
                tree_memory::Switch::Off => Switch::Off,
                tree_memory::Switch::OneWay => Switch::OneWay,
                tree_memory::Switch::Back => Switch::Back,
            }
        }

        /// Rebuilds runtime switch policy from its written form.
        pub fn rebuild(self) -> tree_memory::Switch {
            match self {
                Switch::Off => tree_memory::Switch::Off,
                Switch::OneWay => tree_memory::Switch::OneWay,
                Switch::Back => tree_memory::Switch::Back,
            }
        }
    }

    /// Written form of [`tree_memory::WarmPart`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum WarmPart {
        /// Keep warm-start bases on open nodes.
        Kept,
        /// Keep warm-start bases only while below the soft cap.
        BelowSoft,
        /// Never attach warm-start bases to new nodes.
        Never,
        /// Do not store warm-start bases in the warm pool.
        Unstored,
    }

    impl WarmPart {
        /// Returns the search default warm-start retention policy.
        pub fn standing() -> WarmPart {
            WarmPart::of(tree_memory::WarmPart::default())
        }

        /// Returns `true` when `self` equals [`WarmPart::standing`].
        pub fn is_default(&self) -> bool {
            *self == WarmPart::standing()
        }

        /// Converts runtime warm-start policy to its written form.
        pub fn of(listed: tree_memory::WarmPart) -> WarmPart {
            match listed {
                tree_memory::WarmPart::Kept => WarmPart::Kept,
                tree_memory::WarmPart::BelowSoft => WarmPart::BelowSoft,
                tree_memory::WarmPart::Never => WarmPart::Never,
                tree_memory::WarmPart::Unstored => WarmPart::Unstored,
            }
        }

        /// Rebuilds runtime warm-start policy from its written form.
        pub fn rebuild(self) -> tree_memory::WarmPart {
            match self {
                WarmPart::Kept => tree_memory::WarmPart::Kept,
                WarmPart::BelowSoft => tree_memory::WarmPart::BelowSoft,
                WarmPart::Never => tree_memory::WarmPart::Never,
                WarmPart::Unstored => tree_memory::WarmPart::Unstored,
            }
        }
    }
}
pub mod weights {
    //! Written deterministic work-unit weights (`Weights`).

    use serde::{Deserialize, Serialize};

    use milp_core::control::work;

    /// Serialized form of [`work::Weights`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Weights {
        /// Work units per simplex pivot.
        pub pivot: u32,
        /// Work units per 64 basis refactorization rows.
        pub refactor_per_64_rows: u32,
        /// Work units per 64 touched entries.
        pub touched_per_64: u32,
        /// Fixed work units per branch-and-bound node.
        pub node: u32,
        /// Work units per 64 scanned entries.
        pub line_scan_per_64: u32,
        /// Work units per 64 propagation entries.
        pub propagation_per_64: u32,
        /// Work units per 64 cut-separation entries.
        pub separation_per_64: u32,
        /// Work units per 64 repair entries.
        pub repair_per_64: u32,
        /// Work units per 64 read entries.
        #[serde(default, skip_serializing_if = "Weights::is_nothing")]
        pub read_per_64: u32,
        /// Work units per 64 post-member polish entries.
        #[serde(
            default = "Weights::polish_committed",
            skip_serializing_if = "Weights::polish_as_committed"
        )]
        pub polish_per_64: u32,
        /// Optional search build scan weight per 64 entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub search_scan_per_64: Option<u32>,
        /// Work units per exact completion run.
        #[serde(default, skip_serializing_if = "Weights::is_nothing")]
        pub completion_run: u32,
        /// Optional work units per kept completion entry.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub completion_kept: Option<u32>,
        /// Work units per 64 column-stage screening entries.
        #[serde(default, skip_serializing_if = "Weights::is_nothing")]
        pub screen_per_64: u32,
        /// Work units per 64 structure-preparation entries.
        #[serde(default, skip_serializing_if = "Weights::is_nothing")]
        pub structure_per_64: u32,
        /// Work units per 64 row-classification entries.
        #[serde(default, skip_serializing_if = "Weights::is_nothing")]
        pub classification_per_64: u32,
        /// Optional work units per 1024 exact objective entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub objective_per_1024: Option<u32>,
        /// Optional work units per 64 exact bound entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub bound_per_64: Option<u32>,
        /// Optional work units per 64 corrected-kernel entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub corrected_kernel_per_64: Option<u32>,
        /// Optional work units per 64 corrected-fraction entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub corrected_fraction_per_64: Option<u32>,
        /// Optional work units per 64 corrected-integer entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub corrected_integer_per_64: Option<u32>,
        /// Optional work units per 64 widened-kernel entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub widened_kernel_per_64: Option<u32>,
        /// Optional work units per 64 widened-fraction entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub widened_fraction_per_64: Option<u32>,
        /// Optional work units per 64 widened-integer entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub widened_integer_per_64: Option<u32>,
        /// Optional work units per 64 verified exact bound entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub verified_per_64: Option<u32>,
        /// Optional work units per 64 projected exact bound entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub projected_per_64: Option<u32>,
        /// Optional work units per 64 root-shifted entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub shifted_per_64: Option<u32>,
        /// Optional work units per 64 visit-propagation entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub visit_propagation_per_64: Option<u32>,
        /// Optional work units per 1024 fixed bookkeeping entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub fixed_per_1024: Option<u32>,
        /// Optional work units per 1024 narrowed bookkeeping entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub narrowed_per_1024: Option<u32>,
        /// Optional work units per 1024 kept bookkeeping entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub kept_per_1024: Option<u32>,
        /// Optional work units per 1024 accepted bookkeeping entries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub accepted_per_1024: Option<u32>,
    }

    impl Weights {
        /// Converts runtime work weights to their written form.
        pub fn of(weights: work::Weights) -> Weights {
            let work::Weights {
                pivot,
                refactor_per_64_rows,
                touched_per_64,
                node,
                line_scan_per_64,
                propagation_per_64,
                separation_per_64,
                repair_per_64,
                read_per_64,
                polish_per_64,
                search_scan_per_64,
                completion_run,
                completion_kept,
                screen_per_64,
                structure_per_64,
                classification_per_64,
                objective_per_1024,
                bound_per_64,
                corrected_kernel_per_64,
                corrected_fraction_per_64,
                corrected_integer_per_64,
                widened_kernel_per_64,
                widened_fraction_per_64,
                widened_integer_per_64,
                verified_per_64,
                projected_per_64,
                shifted_per_64,
                visit_propagation_per_64,
                fixed_per_1024,
                narrowed_per_1024,
                kept_per_1024,
                accepted_per_1024,
            } = weights;

            Weights {
                pivot,
                refactor_per_64_rows,
                touched_per_64,
                node,
                line_scan_per_64,
                propagation_per_64,
                separation_per_64,
                repair_per_64,
                read_per_64,
                polish_per_64,
                search_scan_per_64: search_scan_per_64.filter(|scan| *scan != line_scan_per_64),
                completion_run,
                completion_kept,
                screen_per_64,
                structure_per_64,
                classification_per_64,
                objective_per_1024,
                bound_per_64,
                corrected_kernel_per_64,
                corrected_fraction_per_64,
                corrected_integer_per_64,
                widened_kernel_per_64,
                widened_fraction_per_64,
                widened_integer_per_64,
                verified_per_64,
                projected_per_64,
                shifted_per_64,
                visit_propagation_per_64: visit_propagation_per_64
                    .filter(|visit| *visit != propagation_per_64),
                fixed_per_1024,
                narrowed_per_1024,
                kept_per_1024,
                accepted_per_1024,
            }
        }

        /// Rebuilds runtime work weights from their written form.
        pub fn rebuild(self) -> work::Weights {
            let Weights {
                pivot,
                refactor_per_64_rows,
                touched_per_64,
                node,
                line_scan_per_64,
                propagation_per_64,
                separation_per_64,
                repair_per_64,
                read_per_64,
                polish_per_64,
                search_scan_per_64,
                completion_run,
                completion_kept,
                screen_per_64,
                structure_per_64,
                classification_per_64,
                objective_per_1024,
                bound_per_64,
                corrected_kernel_per_64,
                corrected_fraction_per_64,
                corrected_integer_per_64,
                widened_kernel_per_64,
                widened_fraction_per_64,
                widened_integer_per_64,
                verified_per_64,
                projected_per_64,
                shifted_per_64,
                visit_propagation_per_64,
                fixed_per_1024,
                narrowed_per_1024,
                kept_per_1024,
                accepted_per_1024,
            } = self;

            work::Weights {
                pivot,
                refactor_per_64_rows,
                touched_per_64,
                node,
                line_scan_per_64,
                propagation_per_64,
                separation_per_64,
                repair_per_64,
                read_per_64,
                polish_per_64,
                search_scan_per_64,
                completion_run,
                completion_kept,
                screen_per_64,
                structure_per_64,
                classification_per_64,
                objective_per_1024,
                bound_per_64,
                corrected_kernel_per_64,
                corrected_fraction_per_64,
                corrected_integer_per_64,
                widened_kernel_per_64,
                widened_fraction_per_64,
                widened_integer_per_64,
                verified_per_64,
                projected_per_64,
                shifted_per_64,
                visit_propagation_per_64,
                fixed_per_1024,
                narrowed_per_1024,
                kept_per_1024,
                accepted_per_1024,
            }
        }

        fn is_nothing(weight: &u32) -> bool {
            *weight == 0
        }

        fn polish_committed() -> u32 {
            work::Weights::default().polish_per_64
        }

        fn polish_as_committed(polish_per_64: &u32) -> bool {
            *polish_per_64 == Weights::polish_committed()
        }
    }
}

use serde::{Deserialize, Serialize};

use milp_core::control::work;

use crate::settings;

/// Every setting of a solve in its serialized replay-bundle form.
///
/// The caller's own keys are flattened between `pool` and `presolve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Settings<C> {
    /// Deterministic work weights.
    pub weights: weights::Weights,
    /// Work slice in work units.
    pub slice: u64,
    /// Work grain in work units.
    pub grain: u64,
    /// Branch-and-bound search settings.
    pub search: search::Search,
    /// Enabled cutting-plane families.
    pub cuts: cuts::Cuts,
    /// Gomory separator settings.
    #[serde(default, skip_serializing_if = "gomory::Gomory::is_default")]
    pub gomory: gomory::Gomory,
    /// Cut pool management settings.
    #[serde(
        default = "pool::Pool::first",
        skip_serializing_if = "pool::Pool::is_first"
    )]
    pub pool: pool::Pool,
    /// Caller-specific keys flattened into the top-level JSON object.
    #[serde(flatten)]
    pub caller: C,
    /// Exact primal presolve settings.
    #[serde(
        default = "presolve::Presolve::off",
        skip_serializing_if = "presolve::Presolve::is_off"
    )]
    pub presolve: presolve::Presolve,
    /// Post-member unsteered/steered construction settings.
    #[serde(
        default = "steered::Steered::off",
        skip_serializing_if = "steered::Steered::is_off"
    )]
    pub steered: steered::Steered,
    /// First-point construction settings.
    #[serde(
        default = "first_point::FirstPoint::off",
        skip_serializing_if = "first_point::FirstPoint::is_off"
    )]
    pub first_point: first_point::FirstPoint,
    /// Disjoint block pre-search settings.
    #[serde(
        default = "blocks::Blocks::default_on",
        skip_serializing_if = "blocks::Blocks::is_default"
    )]
    pub blocks: blocks::Blocks,
    /// Open-and-drop pass settings.
    #[serde(
        default = "opendrop::Opendrop::off",
        skip_serializing_if = "opendrop::Opendrop::is_off"
    )]
    pub opendrop: opendrop::Opendrop,
    /// Post-member polish settings.
    #[serde(default, skip_serializing_if = "polish::Polish::is_default")]
    pub polish: polish::Polish,
    /// Post-member neighbourhood search settings.
    #[serde(
        default = "neighbourhood::Neighbourhood::off",
        skip_serializing_if = "neighbourhood::Neighbourhood::is_off"
    )]
    pub neighbourhood: neighbourhood::Neighbourhood,
    /// Level scheduler settings.
    #[serde(default, skip_serializing_if = "schedule::Schedule::is_default")]
    pub schedule: schedule::Schedule,
    /// Last-level tie-break search allowance.
    #[serde(default)]
    pub ties: Ties,
    /// Per-level VIPR certificate recording setting.
    #[serde(
        default = "certificate::Certificate::off",
        skip_serializing_if = "certificate::Certificate::is_off"
    )]
    pub certificate: certificate::Certificate,
}

impl<C> Settings<C> {
    /// Serializes `settings` together with caller-specific `caller` keys.
    pub fn of(settings: &settings::Settings, caller: C) -> Settings<C> {
        Settings {
            weights: weights::Weights::of(settings.weights),
            slice: settings.slice.get(),
            grain: settings.grain.get(),
            search: search::Search::of(settings.search),
            cuts: cuts::Cuts::of(settings.cuts),
            gomory: gomory::Gomory::of(settings.gomory),
            pool: pool::Pool::of(settings.pool),
            caller,
            presolve: presolve::Presolve::of(settings.presolve),
            steered: steered::Steered::of(settings.heuristics.steered),
            first_point: first_point::FirstPoint::of(settings.heuristics.first_point),
            blocks: blocks::Blocks::of(settings.heuristics.blocks),
            opendrop: opendrop::Opendrop::of(settings.heuristics.opendrop),
            polish: polish::Polish::of(settings.heuristics.polish),
            neighbourhood: neighbourhood::Neighbourhood::of(settings.heuristics.neighbourhood),
            schedule: schedule::Schedule::of(settings.schedule),
            ties: Ties::of(settings.ties),
            certificate: certificate::Certificate::of(settings.certificate),
        }
    }

    /// Reconstructs validated solver settings from their written form.
    ///
    /// Fails closed with [`Error::Setting`] / [`Error::Fraction`] on out-of-range fields.
    /// Certificate overrides are applied last.
    pub fn rebuild(&self) -> Result<settings::Settings, Error> {
        Ok(self.certificate.rebuild(settings::Settings {
            weights: self.weights.rebuild(),
            slice: work::Units::new(self.slice),
            grain: work::Units::new(self.grain),
            search: self.search.rebuild()?,
            cuts: self.cuts.rebuild(),
            gomory: self.gomory.rebuild()?,
            pool: self.pool.rebuild()?,
            presolve: self.presolve.rebuild(),
            heuristics: settings::Heuristics {
                steered: self.steered.rebuild()?,
                first_point: self.first_point.rebuild()?,
                blocks: self.blocks.rebuild(),
                opendrop: self.opendrop.rebuild(),
                polish: self.polish.rebuild()?,
                neighbourhood: self.neighbourhood.rebuild()?,
            },
            schedule: self.schedule.rebuild()?,
            ties: self.ties.rebuild(),
            certificate: settings::Certificate::Off,
        }))
    }
}

/// Errors returned when rebuilding validated settings from a serialized replay bundle.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A serialized setting field is out of its valid range.
    #[error("the bundle's setting `{name}` is out of range")]
    Setting {
        /// Name of the invalid setting field.
        name: &'static str,
    },
    /// A serialized ratio is not a valid fraction in `[0, 1]`.
    #[error("the bundle's setting is not a fraction of one: {0}")]
    Fraction(#[from] milp_core::model::ratio::Error),
    /// A serialized setting requires an opt-in Cargo feature that was not compiled in.
    #[error("the bundle's setting `{name}` requires Cargo feature `{feature}`")]
    Feature {
        /// Name of the setting requiring the feature.
        name: &'static str,
        /// Required Cargo feature name.
        feature: &'static str,
    },
}

/// Fraction serialized as a numerator/denominator pair and validated on rebuild.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ratio {
    /// Fraction numerator.
    pub numerator: u32,
    /// Fraction denominator.
    pub denominator: u32,
}

/// Serialized form of [`settings::Ties`].
///
/// Bundles written before this key existed searched ties in full, so absent keys deserialize as
/// [`Ties::Full`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ties {
    /// Search tie-breaks until proven or the budget ends.
    #[default]
    Full,
    /// Spend at most this many work units after proving the optimal value.
    Allowance(u64),
}

impl Ties {
    /// Converts runtime tie settings to their written form.
    pub fn of(setting: settings::Ties) -> Ties {
        match setting {
            settings::Ties::Full => Ties::Full,
            settings::Ties::Allowance(allowance) => Ties::Allowance(allowance.get()),
        }
    }

    /// Rebuilds runtime tie settings from their written form.
    pub fn rebuild(self) -> settings::Ties {
        match self {
            Ties::Full => settings::Ties::Full,
            Ties::Allowance(allowance) => settings::Ties::Allowance(work::Units::new(allowance)),
        }
    }
}
