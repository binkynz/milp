//! Search tuning settings, checked option newtypes, and tree-memory policies.

pub mod tree {
    //! Node-counted RINS neighborhood lending configuration for a level's search tree.
    //!
    //! # References
    //!
    //! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::heur::allowance;
    use crate::tree::settings;

    /// Periodic relaxation-enforced neighbourhood search (RENS) lending schedule when no incumbent is held.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum TreeRens {
        /// Never lend open-tree node optima for RENS while no incumbent is held.
        #[default]
        Off,
        /// Lend a fractional node LP optimum while no incumbent is held starting at `start` processed
        /// nodes, repeating with exponentially growing gap `period * 2^run` up to `max_runs` runs.
        Periodic {
            /// First processed node count eligible for tree RENS lending.
            start: settings::Nodes,
            /// Base node interval between consecutive tree RENS lends.
            period: settings::Nodes,
            /// Maximum tree RENS lends per level.
            max_runs: u32,
            /// Work cap in multiples of `grain` per tree RENS sub-solve.
            grains: u32,
        },
    }

    /// Whether a level's tree lends node LP optima to a companion RINS neighborhood search.
    ///
    /// Lending is gated purely on deterministic node counts rather than wall clock or budget.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Tree {
        /// Never lend node optima.
        #[default]
        Off,
        /// Lend a node optimum on its first fractional pass when an incumbent is held more than two
        /// grid steps and 0.5% relative gap above every open node's bound and the node-count gates are
        /// satisfied.
        Rins {
            /// Minimum nodes between consecutive lends.
            period: settings::Nodes,
            /// Minimum tree nodes processed before the first lend.
            min_nodes: settings::Nodes,
            /// Minimum nodes since the last incumbent change before lending.
            wait: settings::Nodes,
            /// Work allowance policy consumed by the caller's neighborhood search.
            allowance: allowance::Allowance,
        },
    }

    impl Tree {
        // The allowance's growth with success: up to as much again, at the success rate.
        const BOOST: u32 = 1;
        // A later call runs while the allowance covers this many of its mean calls.
        const MULT: u32 = 2;
        // No call past this many grains, the neighbourhood pass's own largest cap.
        const MOST_GRAINS: u64 = 128;

        /// Builds [`Tree::Rins`] with standard work allowance scaled from `share` and `grain`.
        pub fn rins(
            period: settings::Nodes,
            min_nodes: settings::Nodes,
            wait: settings::Nodes,
            share: ratio::Ratio,
            grain: work::Units,
        ) -> Tree {
            let boost = ratio::Ratio::new(Tree::BOOST, 1).unwrap_or(ratio::Ratio::ZERO);

            Tree::Rins {
                period,
                min_nodes,
                wait,
                allowance: allowance::Allowance {
                    share,
                    offset: work::Units::new(0),
                    boost,
                    boost_cap: boost,
                    mult: Tree::MULT,
                    least: grain,
                    most: work::Units::new(grain.get().saturating_mul(Tree::MOST_GRAINS)),
                },
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::work;
        use milp_core::model::ratio;

        use crate::heur::{allowance, ledger};
        use crate::tree::settings;
        use crate::tree::settings::tree;

        // The constructor lends on the nodes given and spends a share of the core's work grown by at most
        // as much again with success, a first call from one grain, a later one while it covers twice the
        // mean call, and no call past 128 grains.
        #[test]
        fn rins_builds_its_allowance_from_the_grain() {
            let share = ratio::Ratio::new(1, 10).unwrap();
            let grain = work::Units::new(1_000);
            let built = tree::Tree::rins(
                settings::Nodes::new(64),
                settings::Nodes::new(100),
                settings::Nodes::new(32),
                share,
                grain,
            );
            let whole = ratio::Ratio::new(1, 1).unwrap();

            assert_eq!(
                built,
                tree::Tree::Rins {
                    period: settings::Nodes::new(64),
                    min_nodes: settings::Nodes::new(100),
                    wait: settings::Nodes::new(32),
                    allowance: allowance::Allowance {
                        share,
                        offset: work::Units::new(0),
                        boost: whole,
                        boost_cap: whole,
                        mult: 2,
                        least: grain,
                        most: work::Units::new(128_000),
                    },
                }
            );
            let tree::Tree::Rins { allowance, .. } = built else {
                panic!("built off");
            };
            let fresh = ledger::Ledger::default();
            // A tenth of 10,000 doubled by the first success rate (1/1) covers one grain.
            assert_eq!(
                allowance.cap(&fresh, work::Units::new(10_000)),
                Some(work::Units::new(2_000))
            );
            assert_eq!(allowance.cap(&fresh, work::Units::new(4_999)), None);
            assert_eq!(
                allowance.cap(&fresh, work::Units::new(u64::MAX / 2)),
                Some(work::Units::new(128_000))
            );
        }
    }
}
pub mod tree_memory {
    //! Tree memory budgets, depth-first pressure switching, and warm-start weight retention.

    use milp_core::control::memory;
    use milp_core::model::ratio;

    /// Declared byte-budget policy for a solve's branch-and-bound trees.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct TreeMemory {
        /// Optional hard byte budget past which the job stops cleanly with all open nodes retained.
        pub hard: Option<memory::Bytes>,
        /// Share of `hard` used as the soft budget when `soft_bytes` is unset.
        pub soft: ratio::Ratio,
        /// Optional explicit soft byte budget overriding `soft` of `hard`.
        pub soft_bytes: Option<memory::Bytes>,
        /// Policy controlling which warm-start basis components new node records retain.
        pub warm: WarmPart,
        /// Depth-first switching policy when tree bytes cross the soft budget.
        pub switch: Switch,
        /// Whether records created after switching depth-first drop dual steepest-edge weights.
        pub shedding: Shedding,
    }

    impl TreeMemory {
        /// Sentinel soft budget used when neither `soft_bytes` nor a job hard budget is set.
        pub const SOFT_ALONE: memory::Bytes = memory::Bytes::new(1 << 32);

        /// Resolves the active soft byte budget from `soft_bytes`, `soft` of `hard`, or
        /// [`TreeMemory::SOFT_ALONE`].
        pub fn soft_budget(&self, hard: Option<memory::Bytes>) -> memory::Bytes {
            let shared = || {
                hard.map(|hard| {
                    let share = u128::from(hard.get())
                        .saturating_mul(u128::from(self.soft.numerator()))
                        / u128::from(self.soft.denominator().get());
                    memory::Bytes::new(u64::try_from(share).unwrap_or(u64::MAX))
                })
            };

            self.soft_bytes
                .or_else(shared)
                .unwrap_or(TreeMemory::SOFT_ALONE)
        }
    }

    impl Default for TreeMemory {
        fn default() -> TreeMemory {
            TreeMemory {
                hard: None,
                soft: ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO),
                soft_bytes: None,
                warm: WarmPart::default(),
                switch: Switch::default(),
                shedding: Shedding::default(),
            }
        }
    }

    /// Whether new node records drop dual steepest-edge weights after the tree switches depth-first.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Shedding {
        /// Keep weights according to [`TreeMemory::warm`] regardless of depth-first switching.
        #[default]
        Off,
        /// Drop weights from newly created warm starts while the tree is in depth-first mode.
        Switched,
    }

    /// Queue-order switching behavior when tree bytes exceed the soft budget.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Switch {
        /// Never switch away from best-bound order.
        #[default]
        Off,
        /// Switch to newest-first (depth-first) order permanently once above the soft budget.
        OneWay,
        /// Switch depth-first above the soft budget and back to best-bound below half the soft budget.
        Back,
    }

    /// Which warm-start snapshot components queued node records retain for jumps.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum WarmPart {
        /// Retain both basis statuses and dual steepest-edge weights at every memory level.
        Kept,
        /// Retain weights while below a configured soft budget, dropping weights above it.
        #[default]
        BelowSoft,
        /// Retain basis statuses only; never store dual weights.
        Never,
        /// Shed the warm-start snapshot entirely when pushing a node into the queue.
        Unstored,
    }
}

mod defaults {
    //! Default search settings and pivot-cap/dual-rule helpers separated from option types so the settings module stays cohesive.

    use milp_core::control::work;
    use milp_core::lp::pivots;
    use milp_core::model::ratio;
    use milp_simplex::engine::settings;

    use crate::conflict;
    use crate::node::{self, start};
    use crate::tree::settings::{tree, tree_memory};
    use crate::tree::{holdout, propagate, pump};

    impl super::Settings {
        /// Computes the pivot cap for an LP solve starting from `start`.
        pub fn cap(&self, start: start::Start) -> pivots::Pivots {
            self.lp.cap(start)
        }

        /// Selects the dual simplex pricing and refactorisation rules for an LP with `rows` rows.
        pub fn rules(&self, rows: u32) -> settings::DualRules {
            self.lp.rules(rows)
        }

        /// Returns `true` when the `nodes`-th node at `place` is due a rounding dive.
        pub fn dive_due(&self, place: node::Place, nodes: u64) -> bool {
            self.diving.due(place, nodes)
        }
    }

    impl super::Lp {
        /// Computes the pivot cap for an LP solve starting from `start`.
        pub fn cap(&self, start: start::Start) -> pivots::Pivots {
            let floor = u64::from(self.pivot_floor);
            let cap = match start {
                start::Start::Root { size } => floor.saturating_add(size.saturating_mul(2)),
                start::Start::Warm { mean: Some(mean) } => {
                    floor.max(mean.saturating_mul(u64::from(self.pivot_factor)))
                }
                start::Start::Warm { mean: None } => floor,
            };

            pivots::Pivots::new(u32::try_from(cap).unwrap_or(u32::MAX))
        }

        /// Selects the dual simplex pricing and refactorisation rules for an LP with `rows` rows.
        pub fn rules(&self, rows: u32) -> settings::DualRules {
            let raised = settings::DualRules {
                raise: self.raise,
                ..settings::DualRules::default()
            };

            let devex = match self.devex_rows.unwrap_or(self.dual_rows).admits(rows) {
                true => self.devex,
                false => raised.devex,
            };
            let refactor = match self.dual_rows.admits(rows) {
                true => self.refactor,
                false => raised.refactor,
            };

            settings::DualRules {
                devex,
                refactor,
                scaling: self.scaling,
                ..raised
            }
        }
    }

    impl super::Diving {
        /// Returns `true` when the `nodes`-th node at `place` is due a rounding dive.
        pub fn due(&self, place: node::Place, nodes: u64) -> bool {
            match place {
                node::Place::Root => true,
                node::Place::Child => {
                    self.period.divides(nodes)
                        || (nodes < self.until.get().map_or(0, u64::from)
                            && self.early.divides(nodes))
                }
            }
        }
    }

    impl Default for super::Lp {
        fn default() -> super::Lp {
            super::Lp {
                pivot_factor: 10,
                pivot_floor: pivots::Pivots::new(200),
                raise: settings::Raise::Objective,
                devex: settings::Devex::Off,
                refactor: settings::Trigger::Amortised,
                scaling: settings::Scaling::BoxRow,
                dual_rows: super::Rows::new(16_384),
                devex_rows: None,
                bound: super::Proving::Each,
                scale: super::Scale::new(1),
                holdout: holdout::Settings::default(),
            }
        }
    }

    impl Default for super::Branching {
        fn default() -> super::Branching {
            super::Branching {
                reliability: super::Observations::new(4),
                lookahead: super::Candidates::new(8),
                lookahead_schedule: super::LookaheadSchedule::Fixed,
                strong_pivots: pivots::Pivots::new(32),
                thrift: super::Thrift::Off,
                probe_budget: work::Units::new(4_096),
                node_probe_cap: super::NodeProbeCap::Off,
                hybrid: super::HybridMode::UnobservedOnly,
            }
        }
    }

    impl Default for super::Diving {
        fn default() -> super::Diving {
            super::Diving {
                period: super::Nodes::new(64),
                early: super::Nodes::new(0),
                until: super::Nodes::new(0),
                pivots: pivots::Pivots::new(64),
                budget: work::Units::new(8_192),
                grains: super::Scale::new(1),
                rapid: propagate::Switch::Off,
                rapid_starts: super::RapidStarts::Standard,
                lp_jump: propagate::Switch::Off,
                scaled_polish: propagate::Switch::Off,
                extended_no_inc: propagate::Switch::Off,
            }
        }
    }

    impl Default for super::Frontier {
        fn default() -> super::Frontier {
            super::Frontier {
                open_nodes: super::Nodes::off(),
                plunge: ratio::Ratio::new(1, 4).unwrap_or(ratio::Ratio::ZERO),
                plunging: super::Plunging::Rule,
                rins: tree::Tree::Off,
                tree_rens: tree::TreeRens::Off,
                polish_gap: propagate::Switch::Off,
                early_rins: propagate::Switch::Off,
                restarts: super::Restarts::Off,
                node_cut_gate: super::NodeCutGate::Always,
                memory: tree_memory::TreeMemory::default(),
            }
        }
    }

    impl Default for super::Propagation {
        fn default() -> super::Propagation {
            super::Propagation {
                store: propagate::Settings::default(),
                hold: super::HoldPropagate::Off,
                conflict: conflict::Settings::default(),
                shadowing: super::Shadowing::Off,
                cutoff: super::Cutoff::Every,
                rc_propagate: propagate::Switch::Off,
            }
        }
    }

    impl Default for super::Level {
        fn default() -> super::Level {
            super::Level {
                opening: super::Opening::Whole,
                lend: super::Lend::Open,
                first: super::First::Every,
                run_on: super::RunOn::Off,
                root_sprint: propagate::Switch::Off,
                pump: pump::Settings::default(),
                submit_per_64: 0,
            }
        }
    }
}

use std::fmt;

use milp_core::control::work;
use milp_core::lp::{formulation, objective, pivots};
use milp_core::model::{level, ratio};
use milp_simplex::engine::settings;
use milp_simplex::solve;

use crate::conflict;
use crate::effort;
use crate::tree::{self as search_tree, holdout, propagate, pump};

/// Tuning parameters controlling branch-and-bound search, grouped by subsystem.
///
/// [`Default`] provides the production preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Settings {
    /// LP solve pivot caps, dual pricing/refactorisation rules, chunk proving, and root holdout.
    pub lp: Lp,
    /// Variable selection, reliability branching, strong-branching probes, and thrift.
    pub branching: Branching,
    /// Rounding-dive schedule, pivot caps, and work budgets.
    pub diving: Diving,
    /// Branch-and-bound tree plunging, open-node limits, memory policy, and RINS lending.
    pub frontier: Frontier,
    /// Structural propagation, cross-level held-row probing, conflict learning, and cutoffs.
    pub propagation: Propagation,
    /// Level opening, root pump, root relaxation lending, first-level scoping, and run-on.
    pub level: Level,
    /// Work-driven effort control policy governing branching adaptation and heuristic schedules.
    pub effort: effort::EffortMode,
}

/// LP pivot caps, dual pricing/refactorisation rules, chunk proving, and root holdout settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lp {
    /// Multiplier on observed mean warm-node pivots when sizing a warm node's pivot cap.
    pub pivot_factor: u32,
    /// Minimum pivot cap applied to both warm nodes and level roots.
    pub pivot_floor: pivots::Pivots,
    /// Dual simplex perturbation raise rule.
    pub raise: settings::Raise,
    /// Dual pricing rule applied to LPs meeting `devex_rows` (or `dual_rows`).
    pub devex: settings::Devex,
    /// Routine refactorisation trigger applied to LPs meeting `dual_rows`.
    pub refactor: settings::Trigger,
    /// Matrix scaling strategy applied to LP solves.
    pub scaling: settings::Scaling,
    /// Minimum LP row count for applying configured `refactor` (and default `devex`) rules.
    pub dual_rows: Rows,
    /// Optional separate minimum LP row count for applying `devex` pricing.
    pub devex_rows: Option<Rows>,
    /// When unfinished root LP chunks prove exact dual bounds.
    pub bound: Proving,
    /// Multi-grain chunk scale applied to long root LPs.
    pub scale: Scale,
    /// Variable upper bound root holdout settings.
    pub holdout: holdout::Settings,
}

/// Reliability branching, strong-branching lookahead, and probe thrift settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Branching {
    /// Per-side observation threshold before trusting a column's pseudocosts without probing.
    pub reliability: Observations,
    /// Consecutive non-improving strong-branch candidates before stopping a node's scan.
    pub lookahead: Candidates,
    /// Depth-decay schedule applied to [`Branching::lookahead`].
    pub lookahead_schedule: LookaheadSchedule,
    /// Pivot budget per strong-branch child probe.
    pub strong_pivots: pivots::Pivots,
    /// Reduced strong-branch pivot cap once probing dominates node work.
    pub thrift: Thrift,
    /// Probe work budget per slice before yielding control back to the portfolio.
    pub probe_budget: work::Units,
    /// Per-node cumulative probe work cap across slice yields.
    pub node_probe_cap: NodeProbeCap,
    /// Policy for blending conflict, closure, inference, and fractionality into branching scores.
    pub hybrid: HybridMode,
}

impl Branching {
    /// Computes the effective consecutive non-improving lookahead count at `depth` given
    /// accumulated tree `spent`.
    pub fn effective_lookahead(self, depth: u32, spent: search_tree::Spent) -> Candidates {
        let base = self.lookahead.get();
        match self.lookahead_schedule {
            LookaheadSchedule::Fixed => self.lookahead,
            LookaheadSchedule::DepthDecayed => {
                let half = ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO);
                if depth > 0 && spent.node_work().get() >= 524_288 && spent.probes_reach(half) {
                    return Candidates::new(0);
                }
                let decayed = match depth {
                    0 => base,
                    1 | 2 => (base / 2).max(2).min(base),
                    3..=5 => 2.min(base),
                    _ => 1.min(base),
                };

                Candidates::new(decayed)
            }
        }
    }

    /// Computes the optional cumulative per-node probe work cap at `depth` for `grain` and
    /// accumulated tree `spent`.
    pub fn node_probe_limit(
        self,
        depth: u32,
        grain: work::Units,
        spent: search_tree::Spent,
    ) -> Option<work::Units> {
        match self.node_probe_cap {
            NodeProbeCap::Off => None,
            NodeProbeCap::DepthScaled => {
                if depth == 0 {
                    return None;
                }
                let third = ratio::Ratio::new(1, 3).unwrap_or(ratio::Ratio::ZERO);
                let mult = match spent.probes_reach(third) {
                    true => 1_u64,
                    false => 2_u64,
                };

                Some(work::Units::new(grain.get().saturating_mul(mult)))
            }
        }
    }

    /// Computes effective strong-branching controls at `depth` from `controller`.
    ///
    /// In adaptive mode, throttles `lookahead`, `max_probes`, and `node_probe_cap` smoothly while
    /// preserving the simplex pivot floor [`effort::EffortSpec::min_probe_pivots`]. In legacy
    /// mode, delegates to the legacy `effective_lookahead`, `node_probe_limit`, and `thrift` rules.
    pub fn decision(
        self,
        controller: &effort::EffortController,
        depth: u32,
        reliable_fraction: ratio::Ratio,
        grain: work::Units,
        spent: search_tree::Spent,
    ) -> effort::BranchDecision {
        match controller.mode() {
            effort::EffortMode::Adaptive(_) => {
                let base_max_probes = self
                    .lookahead
                    .get()
                    .saturating_mul(16)
                    .max(self.lookahead.get());
                controller.branch_decision(
                    depth,
                    reliable_fraction,
                    self.lookahead.get(),
                    base_max_probes,
                    self.strong_pivots.get(),
                )
            }
            effort::EffortMode::Legacy => {
                let lookahead = self.effective_lookahead(depth, spent).get();
                let pivots = self.thrift.pivots(self.strong_pivots, spent).get();
                let node_probe_cap = self
                    .node_probe_limit(depth, grain, spent)
                    .unwrap_or(work::Units::new(u64::MAX));
                let active = lookahead > 0 && pivots > 0;
                // Legacy mode preserves exact legacy caps directly without adaptive pivot floors.
                let mut legacy = effort::EffortController::from_mode(effort::EffortMode::Legacy)
                    .branch_decision(0, ratio::Ratio::ZERO, lookahead, 0, pivots);
                legacy.lookahead = lookahead;
                legacy.max_probes = if active { u32::MAX } else { 0 };
                legacy.probe_pivots = if active { pivots } else { 0 };
                legacy.node_probe_cap = if active {
                    node_probe_cap
                } else {
                    work::Units::new(0)
                };
                legacy
            }
        }
    }
}

/// Strong-branching lookahead decay schedule across tree depth and accumulated probe work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LookaheadSchedule {
    /// Keep [`Branching::lookahead`] constant at every depth ([`Branching::default()`]).
    #[default]
    Fixed,
    /// Decay lookahead with node depth (`d0: lookahead`, `d<=2: (lookahead/2).max(2)`,
    /// `d<=5: 2`, `d>=6: 1`) and disable probing at `depth > 0` once node work reaches `524_288`
    /// and probes reach `1/2` of node work.
    DepthDecayed,
}

/// Per-node cumulative strong-branching probe work limit policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NodeProbeCap {
    /// Do not cap cumulative probe work per node across slice yields ([`Branching::default()`]).
    #[default]
    Off,
    /// Leave `depth == 0` uncapped and cap cumulative probe work per node at `2 * grain` when
    /// `depth > 0`, halving to `1 * grain` once probes reach `1/3` of node work.
    DepthScaled,
}

/// Rounding-dive schedule, pivot cap, and deterministic work budget settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Diving {
    /// Node period between rounding dives once past `until`.
    pub period: Nodes,
    /// Early node period between rounding dives while node count is below `until`.
    pub early: Nodes,
    /// Node-count cutoff below which `early` schedules additional rounding dives.
    pub until: Nodes,
    /// Maximum simplex pivots per LP solve inside a rounding dive.
    pub pivots: pivots::Pivots,
    /// Maximum total deterministic work spent by one rounding dive.
    pub budget: work::Units,
    /// Maximum grain multiple a single rounding dive may consume.
    pub grains: Scale,
    /// Whether LP-free shift-and-propagate runs at root and periodic no-incumbent tree nodes.
    pub rapid: propagate::Switch,
    /// Which start set and size caps LP-free shift-and-propagate uses when `rapid` is on.
    pub rapid_starts: RapidStarts,
    /// Whether LP-seeded and objective-targeted feasibility jump runs at the root LP and
    /// periodic no-incumbent tree nodes.
    pub lp_jump: propagate::Switch,
    /// Whether relative-gap scaling and intermediate-target polish retries are enabled on jump polish.
    pub scaled_polish: propagate::Switch,
    /// Whether extended no-incumbent starts (`LpFloor`, `Lock`), wider repair shifts, and
    /// `16_384`-column LP-dive boost caps are enabled.
    pub extended_no_inc: propagate::Switch,
}

/// Start set and matrix-size bounds for LP-free shift-and-propagate (`rapid`) heuristics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RapidStarts {
    /// Standard start set capped at `8_192` columns and `150_000` nonzeros.
    #[default]
    Standard,
    /// Extended start set (`Lock` and `LpFloor`) capped at `32_768` columns and `350_000` nonzeros.
    Extended,
}

/// Branch-and-bound tree plunging, open-node limits, RINS lending, and tree memory settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Frontier {
    /// Per-level cap on queued open nodes before abandoning the tree ([`Nodes::off`] by default).
    pub open_nodes: Nodes,
    /// Maximum fraction of the gap above the least open bound allowed while plunging.
    pub plunge: ratio::Ratio,
    /// Plunging mode ([`Plunging::Rule`] by default).
    pub plunging: Plunging,
    /// Whether a tree lends node LP optima to an external RINS neighborhood pass.
    pub rins: tree::Tree,
    /// Periodic RENS lending schedule at open-tree nodes when no incumbent is held.
    pub tree_rens: tree::TreeRens,
    /// Allow in-tree neighbourhood lending down to any positive gap and relax early node gates when gap <= 5%.
    pub polish_gap: propagate::Switch,
    /// Allow early RINS lending after 2 nodes when tight-gap or heavy per-node work is observed.
    pub early_rins: propagate::Switch,
    /// Deterministic bounded root-restart policy when conflict/closure updates accumulate.
    pub restarts: Restarts,
    /// Admission gate for per-node cutting planes below the root.
    pub node_cut_gate: NodeCutGate,
    /// Tree byte budgets, depth-first switch, and warm-start weight policy.
    pub memory: tree_memory::TreeMemory,
}

/// Structural propagation, cross-level held-row probing, conflict learning, and cutoff settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Propagation {
    /// Per-node clique and implication propagation settings.
    pub store: propagate::Settings,
    /// Whether exact cross-level domain propagation and bounded binary probing run when new
    /// held-level rows are installed.
    pub hold: HoldPropagate,
    /// Dual-proof and trail conflict-learning settings.
    pub conflict: conflict::Settings,
    /// Whether off-path conflict-learning shadow measurement runs.
    pub shadowing: Shadowing,
    /// Which levels allow non-LP cutoff readers (reduced-cost fixing, caps, objective propagation).
    pub cutoff: Cutoff,
    /// Whether row-bound propagation runs immediately after node reduced-cost fixing.
    pub rc_propagate: propagate::Switch,
}

/// Level opening, root pump, root relaxation lending, first-level scoping, and run-on settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Level {
    /// Whether setup and level-begin costs are charged whole or paid one grain per slice.
    pub opening: Opening,
    /// Which root LP point `Search::root_point` lends to steering passes.
    pub lend: Lend,
    /// Which levels apply configured root LP raise, chunk-bound, and holdout gate/hold rules.
    pub first: First,
    /// Whether near-proven levels request extra work beyond their share.
    pub run_on: RunOn,
    /// Early root primal sprint enabled immediately after root LP and initial cuts when no incumbent is held.
    pub root_sprint: propagate::Switch,
    /// Root feasibility pump settings.
    pub pump: pump::Settings,
    /// Sixty-fourths of a work unit charged to a lent job clock per unit of integral evaluation.
    pub submit_per_64: u32,
}

/// Count of consecutive strong-branching candidates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Candidates(u32);

impl Candidates {
    /// Creates a candidate count from `value`.
    pub const fn new(value: u32) -> Candidates {
        Candidates(value)
    }

    /// Returns the raw candidate count.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns this count incremented by one, saturating at `u32::MAX`.
    pub fn next(self) -> Candidates {
        Candidates(self.0.saturating_add(1))
    }
}

impl fmt::Display for Candidates {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} candidates", self.0)
    }
}

/// Which levels allow non-LP cutoff readers (reduced-cost fixing, level caps, objective sweeps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cutoff {
    /// Admit cutoff readers at every level.
    #[default]
    Every,
    /// Admit cutoff readers only at levels whose grid is stated solely by integer columns.
    Integral,
}

impl Cutoff {
    /// Returns `true` when cutoff readers are admitted at `level` in `formulation`.
    pub fn admits(self, formulation: &formulation::Formulation, level: level::Id) -> bool {
        match self {
            Cutoff::Every => true,
            Cutoff::Integral => {
                formulation
                    .problem()
                    .objectives()
                    .level(level)
                    .is_some_and(|listed| {
                        objective::Integral::new(formulation.problem()).holds(listed)
                    })
            }
        }
    }
}

/// Which levels apply the configured root LP raise, chunk-bound, and holdout gate/hold rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum First {
    /// Apply configured rules on every level.
    #[default]
    Every,
    /// Apply configured rules only on level `0`; later levels use defaults.
    Job,
    /// Apply configured rules only on the first level this search begins; later levels use defaults.
    Search,
}

impl First {
    // Whether a level the search begins, from where it stands, takes the defaults: before its
    // first level the search is idle.
    pub(crate) fn later(self, level: level::Id, begun: &search_tree::Begun) -> bool {
        match self {
            First::Every => false,
            First::Job => level.get() > 0,
            First::Search => matches!(begun, search_tree::Begun::Level { .. }),
        }
    }
}

/// Whether exact cross-level domain propagation and bounded binary probing run when new
/// held-level rows are installed at a lexicographic level transition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HoldPropagate {
    /// Do not run cross-level held-row propagation or binary probing.
    #[default]
    Off,
    /// Run exact activity propagation and bounded binary probing off newly installed held rows
    /// whenever proof recording is inactive.
    On,
}

/// Which root LP optimum [`crate::tree::Search::root_point`] lends to steering heuristics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Lend {
    /// Lend only the settled root node's optimum once the tree is open.
    #[default]
    Open,
    /// Also lend the first finished root LP point before the tree settles.
    Finished,
    /// Lend the first finished root LP point before settlement only while the level is undecided.
    Undecided,
}

/// Optional node count used for open-node caps and dive/RINS periods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nodes(Option<u32>);

impl Nodes {
    /// Creates an active node count of `value`.
    pub const fn new(value: u32) -> Nodes {
        Nodes(Some(value))
    }

    /// Creates a disabled (`None`) node limit or period.
    pub const fn off() -> Nodes {
        Nodes(None)
    }

    /// Returns the underlying count, or `None` when disabled.
    pub fn get(self) -> Option<u32> {
        self.0
    }

    /// Returns `true` when `open` meets or exceeds this cap (always `false` when off).
    pub fn reached(self, open: usize) -> bool {
        self.0
            .is_some_and(|limit| usize::try_from(limit).is_ok_and(|limit| open >= limit))
    }

    /// Returns `true` when `count` is a multiple of this period (`false` for zero or off).
    pub fn divides(self, count: u64) -> bool {
        self.0
            .is_some_and(|period| count.checked_rem(u64::from(period)) == Some(0))
    }
}

impl fmt::Display for Nodes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => write!(formatter, "{value} nodes"),
            None => write!(formatter, "off"),
        }
    }
}

/// Count of pseudocost observations recorded on one side of a column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Observations(u32);

impl Observations {
    /// Creates an observation count from `value`.
    pub const fn new(value: u32) -> Observations {
        Observations(value)
    }

    /// Returns the raw observation count.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns this count incremented by one, saturating at `u32::MAX`.
    pub fn next(self) -> Observations {
        Observations(self.0.saturating_add(1))
    }
}

impl fmt::Display for Observations {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} observations", self.0)
    }
}

/// How setup and level-begin work is charged across slices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Opening {
    /// Charge full setup work in the slice where it runs.
    #[default]
    Whole,
    /// Defer setup work as debt paid at most one grain per slice before actions execute.
    Grained,
}

/// Child-plunging policy after branching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Plunging {
    /// Follow the gap-ratio plunge rule.
    #[default]
    Rule,
    /// Always plunge into the preferred child unless it can only tie the incumbent.
    Always,
    /// Never plunge; always select from the open-node queue.
    Never,
    /// Always plunge while the level holds no incumbent, then follow [`Plunging::Rule`].
    Unheld,
}

/// Hybrid branching candidate scoring policy combining LP pseudocosts with secondary signals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HybridMode {
    /// Blend conflict, closure, inference, and fractionality only until both sides are observed.
    #[default]
    UnobservedOnly,
    /// Always blend conflict, closure, inference, and fractionality, breaking degenerate
    /// zero-gain ties deterministically instead of falling back to static column order.
    Always,
}

/// Admission gate for per-node cutting planes below the root.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NodeCutGate {
    /// Always admit node cuts when `pool.node.separation` is enabled.
    #[default]
    Always,
    /// Admit node cuts only when the relative primal-dual gap is within `max_gap` or root
    /// cutting planes made no dual-bound progress.
    GapOrRootStall {
        /// Maximum relative primal-dual gap admitting node cuts regardless of root progress.
        max_gap: ratio::Ratio,
    },
}

/// Deterministic bounded root-restart policy when conflict/closure updates accumulate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Restarts {
    /// Never restart the tree frontier (required under VIPR certification).
    #[default]
    Off,
    /// Restart back to the root frontier up to `max_restarts` times after at least
    /// `cooldown_nodes` processed nodes when at least `min_activity` conflict or closure
    /// updates have accumulated.
    Bounded {
        /// Maximum number of root restarts permitted per level.
        max_restarts: u16,
        /// Minimum processed nodes between consecutive restarts.
        cooldown_nodes: u64,
        /// Minimum conflict/closure updates required to justify a restart.
        min_activity: u64,
    },
}

/// When an unfinished chunk of a level's root LP proves its exact dual bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Proving {
    /// Prove an exact bound at the end of every unfinished root chunk.
    Each,
    /// Defer proving until a checkpoint, tree opening, or level close reads the bound.
    Asked,
    /// Like [`Proving::Asked`], plus prove immediately when the iterate objective reaches cutoff.
    Cutoff,
}

impl Proving {
    /// Maps this setting to the LP engine's per-chunk bound proving mode.
    pub fn bound(self) -> solve::Bound {
        match self {
            Proving::Each => solve::Bound::Each,
            Proving::Asked | Proving::Cutoff => solve::Bound::Asked,
        }
    }
}

/// Minimum LP row count at which configured dual pricing and refactorisation rules apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rows(u32);

impl Rows {
    /// Sentinel disabling configured dual rules for every LP size.
    pub const NEVER: Rows = Rows(u32::MAX);
    /// Threshold applying configured dual rules to every LP.
    pub const EVERY: Rows = Rows(0);

    /// Creates a row-count floor from `rows`.
    pub const fn new(rows: u32) -> Rows {
        Rows(rows)
    }

    /// Returns the raw row-count threshold.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` when an LP with `rows` rows meets this floor (never under [`Rows::NEVER`]).
    pub fn admits(self, rows: u32) -> bool {
        self != Rows::NEVER && rows >= self.0
    }
}

/// Whether a near-proven level requests additional search work past its allocated share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RunOn {
    /// Never request run-on work.
    #[default]
    Off,
    /// Request run-on work when the incumbent lies within `steps` objective grid steps of the
    /// proven bound.
    Near {
        /// Maximum grid steps separating incumbent and proven bound.
        steps: u32,
        /// Optional hard cap on run-on work units.
        most: Option<work::Units>,
        /// Optional share of the job's beyond-share allowance (defaults to `1/2`).
        part: Option<ratio::Ratio>,
    },
}

impl RunOn {
    /// Returns `true` when `bound < value` and `value - bound` lies within `steps` grid units.
    pub fn near(self, value: i128, bound: i128, grid: i128) -> bool {
        let RunOn::Near { steps, .. } = self else {
            return false;
        };
        let reach = grid.max(1).saturating_mul(i128::from(steps));

        bound < value && value.saturating_sub(bound) <= reach
    }

    /// Computes how many run-on units a level with `share` may request from `beyond` allowance.
    pub fn room(self, share: work::Units, beyond: Option<work::Units>) -> work::Units {
        let RunOn::Near { most, part, .. } = self else {
            return work::Units::new(0);
        };
        let held = |beyond: work::Units| match part {
            Some(part) => beyond.portion(
                u64::from(part.numerator()),
                u64::from(part.denominator().get()),
            ),
            None => beyond.portion(1, 2),
        };
        let room = beyond.map_or(share, |beyond| share.min(held(beyond)));

        most.map_or(room, |most| room.min(most))
    }
}

/// Grain multiplier applied to long root LP chunks and rounding dives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Scale(u32);

impl Scale {
    /// Number of single-grain root chunks completed before scaling engages.
    pub const LONG: u64 = 16;

    /// Creates a grain multiplier from `grains` (`0` behaves as `1`).
    pub const fn new(grains: u32) -> Scale {
        Scale(grains)
    }

    /// Returns the raw grain count.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Clamps this scale to `1` whenever a finite job work `limit` is active.
    pub fn under(self, limit: Option<work::Limit>) -> Scale {
        match limit {
            Some(work::Limit::At(_)) => Scale(1),
            Some(work::Limit::Off) | None => self,
        }
    }

    /// Multiplies `grain` by at least one grain.
    pub fn times(self, grain: work::Units) -> work::Units {
        work::Units::new(grain.get().saturating_mul(u64::from(self.0.max(1))))
    }

    /// Returns the work target for root chunk index `chunks`.
    pub fn target(self, grain: work::Units, chunks: u64) -> work::Units {
        match chunks >= Scale::LONG {
            true => self.times(grain),
            false => grain,
        }
    }
}

/// Whether off-path shadow conflict-learning measurement runs beside the search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Shadowing {
    /// Shadow measurement disabled.
    #[default]
    Off,
    /// Shadow measurement enabled (emits trace events without affecting decisions or work).
    On,
}

/// Strong-branching pivot thrift policy when probing consumes a large share of tree work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Thrift {
    /// Always use [`Branching::strong_pivots`].
    #[default]
    Off,
    /// Switch to `pivots` once probes reach `share` of the level tree's node work.
    Share {
        /// Probe-to-node work share threshold.
        share: ratio::Ratio,
        /// Reduced strong-branch pivot cap applied once the threshold is reached.
        pivots: pivots::Pivots,
    },
}

impl Thrift {
    /// Selects the active strong-branch pivot cap given `strong` and accumulated tree `spent`.
    pub fn pivots(self, strong: pivots::Pivots, spent: search_tree::Spent) -> pivots::Pivots {
        match self {
            Thrift::Share { share, pivots } if spent.probes_reach(share) => pivots,
            Thrift::Off | Thrift::Share { .. } => strong,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::control::work;
    use milp_core::model::{level, ratio};
    use milp_core::space::record;
    use milp_simplex::engine::settings as engine_settings;

    use crate::tree::{self, constants, holdout, settings};
    use crate::{conflict, node};

    // The default settings build every LP below 16,384 rows with the engine's default rules and every
    // larger one with the amortised refactorisation trigger alone; a floor gives the configured rules
    // to the LPs of at least its rows alone, and the never floor to none. The Devex rule's own floor,
    // when set, gates the pricing rule alone.
    #[test]
    fn the_dual_rules_apply_only_from_the_row_floor() {
        let defaults = settings::Settings::default();
        let expected_small = engine_settings::DualRules {
            raise: engine_settings::Raise::Objective,
            ..engine_settings::DualRules::default()
        };
        for rows in [0, 1, 8_824, 16_383] {
            assert_eq!(defaults.rules(rows), expected_small);
        }
        for rows in [16_384, u32::MAX] {
            assert_eq!(
                defaults.rules(rows),
                engine_settings::DualRules {
                    devex: defaults.lp.devex,
                    refactor: engine_settings::Trigger::Amortised,
                    ..expected_small
                }
            );
        }

        let floored = settings::Settings {
            lp: settings::Lp {
                raise: engine_settings::Raise::Steps,
                devex: engine_settings::Devex::Always,
                refactor: engine_settings::Trigger::Amortised,
                dual_rows: settings::Rows::new(4_096),
                ..defaults.lp
            },
            ..defaults
        };
        let small = engine_settings::DualRules {
            raise: engine_settings::Raise::Steps,
            ..engine_settings::DualRules::default()
        };
        let large = engine_settings::DualRules {
            devex: engine_settings::Devex::Always,
            refactor: engine_settings::Trigger::Amortised,
            ..small
        };
        assert_eq!(floored.rules(4_095), small);
        assert_eq!(floored.rules(4_096), large);
        assert_eq!(floored.rules(u32::MAX), large);

        let never = settings::Settings {
            lp: settings::Lp {
                dual_rows: settings::Rows::NEVER,
                ..floored.lp
            },
            ..floored
        };
        assert_eq!(never.rules(u32::MAX), small);
        let every = settings::Settings {
            lp: settings::Lp {
                dual_rows: settings::Rows::EVERY,
                ..floored.lp
            },
            ..floored
        };
        assert_eq!(every.rules(0), large);

        // The Devex rule's own floor reaches smaller LPs than the refactorisation trigger's, and an
        // unset one is the shared floor.
        let apart = settings::Settings {
            lp: settings::Lp {
                devex: engine_settings::Devex::Account,
                devex_rows: Some(settings::Rows::new(8_192)),
                ..defaults.lp
            },
            ..defaults
        };
        assert_eq!(apart.rules(8_191), expected_small);
        assert_eq!(
            apart.rules(8_192),
            engine_settings::DualRules {
                devex: engine_settings::Devex::Account,
                ..expected_small
            }
        );
        assert_eq!(
            apart.rules(16_384),
            engine_settings::DualRules {
                devex: engine_settings::Devex::Account,
                refactor: engine_settings::Trigger::Amortised,
                ..expected_small
            }
        );
        let shared = settings::Settings {
            lp: settings::Lp {
                devex_rows: None,
                ..apart.lp
            },
            ..apart
        };
        assert_eq!(shared.rules(8_192), expected_small);
        assert_eq!(shared.rules(16_384), apart.rules(16_384));

        let equilibrated = settings::Settings {
            lp: settings::Lp {
                scaling: engine_settings::Scaling::Equilibrated,
                ..defaults.lp
            },
            ..defaults
        };
        assert_eq!(
            equilibrated.rules(0),
            engine_settings::DualRules {
                scaling: engine_settings::Scaling::Equilibrated,
                ..expected_small
            }
        );
    }

    // By default a child dives on every 64th node alone; a small-tree period adds its own nodes only
    // below its count, and either at zero adds none. A dive's cap is its grains of the grain, zero
    // grains reading as one.
    #[test]
    fn a_dive_falls_on_its_period_and_below_its_count_on_the_early_period() {
        let defaults = settings::Settings::default();
        assert!(defaults.dive_due(node::Place::Root, 3));
        let due = |settings: settings::Settings| {
            (1..=300)
                .filter(|&count| settings.dive_due(node::Place::Child, count))
                .collect::<Vec<u64>>()
        };
        assert_eq!(due(defaults), vec![64, 128, 192, 256]);

        let early = settings::Settings {
            diving: settings::Diving {
                early: settings::Nodes::new(8),
                until: settings::Nodes::new(40),
                ..defaults.diving
            },
            ..defaults
        };
        assert_eq!(due(early), vec![8, 16, 24, 32, 64, 128, 192, 256]);
        for (period, until) in [(0, 40), (8, 0)] {
            let off = settings::Settings {
                diving: settings::Diving {
                    early: settings::Nodes::new(period),
                    until: settings::Nodes::new(until),
                    ..defaults.diving
                },
                ..defaults
            };
            assert_eq!(due(off), due(defaults));
        }

        let grain = work::Units::new(8_192);
        assert_eq!(defaults.diving.grains.times(grain), grain);
        assert_eq!(settings::Scale::new(0).times(grain), grain);
        assert_eq!(
            settings::Scale::new(2).times(grain),
            work::Units::new(16_384)
        );
    }

    // By default the learning reads the proof of a node's LP and of the level's root, never a
    // strong-branch child's, and the objective at the last level alone; read in full, every closing
    // and every level.
    #[test]
    fn a_childs_proof_and_an_earlier_levels_objective_are_read_only_when_named() {
        let defaults = settings::Settings::default().propagation.conflict;
        let read: Vec<record::Site> = record::Site::ALL
            .into_iter()
            .filter(|&site| defaults.children.reads(site))
            .collect();
        assert_eq!(
            read,
            record::Site::ALL
                .into_iter()
                .filter(|site| !site.name().starts_with("strong_"))
                .collect::<Vec<record::Site>>()
        );
        assert!(
            read.contains(&record::Site::NodeInfeasible)
                && read.contains(&record::Site::NodeCutoff)
        );
        assert!(defaults.levels.reads(level::Position::Last));
        assert!(!defaults.levels.reads(level::Position::Earlier));

        assert!(
            record::Site::ALL
                .into_iter()
                .all(|site| conflict::Children::Read.reads(site))
        );
        assert!(conflict::Levels::Every.reads(level::Position::Earlier));
        assert!(conflict::Levels::Every.reads(level::Position::Last));
    }

    // Off, every strong-branch child gets the search's pivots; under a share, the thrift's pivots
    // from the first probe whose level's probes reach that share of its node work, never before any
    // node work, and the search's again below it.
    #[test]
    fn strong_branching_takes_the_thrifts_pivots_once_probes_reach_their_share() {
        let strong = milp_core::lp::pivots::Pivots::new(32);
        let cheap = milp_core::lp::pivots::Pivots::new(8);
        let spent = |nodes: u64, probes: u64| {
            tree::Spent::new(
                work::Units::new(nodes),
                work::Units::new(probes),
                work::Units::new(0),
            )
        };
        let off = settings::Thrift::Off;
        assert_eq!(settings::Settings::default().branching.thrift, off);
        assert_eq!(off.pivots(strong, spent(8, 8)), strong);

        let share = settings::Thrift::Share {
            share: milp_core::model::ratio::Ratio::new(7, 8).unwrap(),
            pivots: cheap,
        };
        assert_eq!(share.pivots(strong, spent(0, 0)), strong);
        assert_eq!(share.pivots(strong, spent(8, 6)), strong);
        assert_eq!(share.pivots(strong, spent(8, 7)), cheap);
        assert_eq!(share.pivots(strong, spent(800, 701)), cheap);
        assert_eq!(share.pivots(strong, spent(801, 700)), strong);
        assert_eq!(share.pivots(strong, spent(u64::MAX, u64::MAX)), cheap);

        let spent = spent(0, 0)
            .acted(work::Units::new(80))
            .probed(work::Units::new(70));
        assert_eq!(share.pivots(strong, spent), cheap);
        assert_eq!(
            share.pivots(strong, spent.acted(work::Units::new(1))),
            strong
        );
    }

    // A level's node rounds reach the node settings' work share once their work times its
    // denominator reaches the node actions' work times its numerator, never before any node work;
    // the probes' tally moves neither side.
    #[test]
    fn node_rounds_reach_their_work_share_of_the_trees_node_work() {
        let spent = |nodes: u64, cuts: u64| {
            tree::Spent::new(
                work::Units::new(nodes),
                work::Units::new(0),
                work::Units::new(cuts),
            )
        };
        assert!(!spent(0, 0).cuts_reach(1, 8));
        assert!(!spent(80, 9).cuts_reach(1, 8));
        assert!(spent(80, 10).cuts_reach(1, 8));
        assert!(spent(u64::MAX, u64::MAX).cuts_reach(1, 8));
        assert!(spent(1, 0).cuts_reach(0, 8));

        let spent = spent(0, 0)
            .acted(work::Units::new(40))
            .probed(work::Units::new(40))
            .cut(work::Units::new(9));
        assert!(!spent.cuts_reach(1, 4));
        assert!(spent.cut(work::Units::new(1)).cuts_reach(1, 4));
    }

    // The root LP's four rules hold at every level by default. Held to the job's first level, every
    // later level of the job takes their defaults and level 0 the rules given; held to the search's
    // first level, the first level the search begins, at whatever level, takes the rules given, and
    // every other field stays as given.
    #[test]
    fn the_first_level_gate_gives_later_levels_the_default_root_rules() {
        let given = settings::Settings {
            lp: settings::Lp {
                raise: engine_settings::Raise::Steps,
                bound: settings::Proving::Asked,
                holdout: holdout::Settings {
                    gate: holdout::Gate::Bare,
                    hold: holdout::Hold::InPlace,
                    ..holdout::Settings::default()
                },
                pivot_factor: 3,
                ..settings::Lp::default()
            },
            ..settings::Settings::default()
        };
        let constants = |first| {
            constants::Constants::new(
                milp_core::cut::families::Families::of(milp_core::cut::families::Mode::On),
                milp_core::cut::gomory::settings::Settings::default(),
                milp_core::cut::settings::Settings::default(),
                settings::Settings {
                    level: settings::Level {
                        first,
                        ..given.level
                    },
                    ..given
                },
                work::Weights::default(),
                work::Grain::new(work::Units::new(32), work::Units::new(32)),
                milp_core::control::net::SafetyNet::Off,
            )
        };
        let later = settings::Settings {
            lp: settings::Lp {
                raise: engine_settings::Raise::Objective,
                bound: settings::Proving::Each,
                holdout: holdout::Settings {
                    gate: holdout::Gate::Progress,
                    hold: holdout::Hold::Rebuild,
                    ..given.lp.holdout
                },
                ..given.lp
            },
            ..given
        };
        let idle = crate::tree::Begun::Idle;
        for level in [0, 1, 4] {
            let level = milp_core::model::level::Id::new(level);
            for first in [settings::First::Every, settings::First::Search] {
                let at = constants(first).at(level, &idle).settings();
                assert_eq!(
                    at,
                    settings::Settings {
                        level: settings::Level {
                            first,
                            ..given.level
                        },
                        ..given
                    }
                );
            }
            let at = constants(settings::First::Job).at(level, &idle).settings();
            let expected = match level.get() {
                0 => given,
                _ => later,
            };
            assert_eq!(
                at,
                settings::Settings {
                    level: settings::Level {
                        first: settings::First::Job,
                        ..expected.level
                    },
                    ..expected
                }
            );
        }
    }

    // The run-on asks only for an open level within its steps of the grid, and for the share held to
    // half of what the allowance still holds, or to the part and the most it is given; off, for none.
    #[test]
    fn the_run_on_asks_only_near_the_bound_and_for_half_the_allowance() {
        let near = settings::RunOn::Near {
            steps: 4,
            most: None,
            part: None,
        };
        assert!(!settings::RunOn::Off.near(11, 10, 1));
        assert!(near.near(14, 10, 1));
        assert!(!near.near(15, 10, 1));
        assert!(near.near(30, 10, 5));
        assert!(!near.near(10, 10, 1));
        assert!(!near.near(9, 10, 1));
        let share = work::Units::new(1_000);
        assert_eq!(near.room(share, None), share);
        assert_eq!(
            near.room(share, Some(work::Units::new(1_200))),
            work::Units::new(600)
        );
        assert_eq!(near.room(share, Some(work::Units::new(5_000))), share);
        assert_eq!(
            settings::RunOn::Off.room(share, Some(work::Units::new(5_000))),
            work::Units::new(0)
        );
        let held = settings::RunOn::Near {
            steps: 4,
            most: Some(work::Units::new(700)),
            part: Some(ratio::Ratio::new(1, 4).unwrap()),
        };
        assert_eq!(held.room(share, None), work::Units::new(700));
        assert_eq!(
            held.room(share, Some(work::Units::new(2_000))),
            work::Units::new(500)
        );
        assert_eq!(
            held.room(share, Some(work::Units::new(5_000))),
            work::Units::new(700)
        );
    }

    #[test]
    fn depth_decayed_lookahead_and_depth_scaled_probe_cap_follow_depth_and_probe_share() {
        let base = settings::Branching::default();
        let decayed = settings::Branching {
            lookahead_schedule: settings::LookaheadSchedule::DepthDecayed,
            node_probe_cap: settings::NodeProbeCap::DepthScaled,
            ..base
        };
        let empty = tree::Spent::default();
        assert_eq!(base.effective_lookahead(8, empty), base.lookahead);
        assert_eq!(
            decayed.effective_lookahead(0, empty),
            settings::Candidates::new(8)
        );
        assert_eq!(
            decayed.effective_lookahead(1, empty),
            settings::Candidates::new(4)
        );
        assert_eq!(
            decayed.effective_lookahead(2, empty),
            settings::Candidates::new(4)
        );
        assert_eq!(
            decayed.effective_lookahead(3, empty),
            settings::Candidates::new(2)
        );
        assert_eq!(
            decayed.effective_lookahead(5, empty),
            settings::Candidates::new(2)
        );
        assert_eq!(
            decayed.effective_lookahead(6, empty),
            settings::Candidates::new(1)
        );

        let heavy_small_nodes = tree::Spent::new(
            work::Units::new(100_000),
            work::Units::new(60_000),
            work::Units::new(0),
        );
        assert_eq!(
            decayed.effective_lookahead(3, heavy_small_nodes),
            settings::Candidates::new(2)
        );
        let heavy_probes = tree::Spent::new(
            work::Units::new(524_288),
            work::Units::new(262_144),
            work::Units::new(0),
        );
        assert_eq!(
            decayed.effective_lookahead(0, heavy_probes),
            settings::Candidates::new(8)
        );
        assert_eq!(
            decayed.effective_lookahead(1, heavy_probes),
            settings::Candidates::new(0)
        );

        let grain = work::Units::new(2_048);
        assert_eq!(base.node_probe_limit(1, grain, empty), None);
        assert_eq!(decayed.node_probe_limit(0, grain, empty), None);
        assert_eq!(
            decayed.node_probe_limit(1, grain, empty),
            Some(work::Units::new(4_096))
        );
        let third_probes = tree::Spent::new(
            work::Units::new(3_000),
            work::Units::new(1_000),
            work::Units::new(0),
        );
        assert_eq!(
            decayed.node_probe_limit(1, grain, third_probes),
            Some(work::Units::new(2_048))
        );
    }
}
