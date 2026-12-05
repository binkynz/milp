//! Unified solver settings ([`Settings::default`], [`Settings::without_heuristics`],
//! [`Settings::certifiable`], [`Settings::certified`]) and optional `serde`-gated replay-bundle
//! serialization.

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
pub mod written;

use milp_core::control::{memory, schedule, work};
use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::cut::settings as cut_settings;
use milp_core::lp::pivots;
use milp_core::model::ratio;

use crate::member::{
    blocks, first_point, guided_repair, neighbourhood, opendrop, polish, rescue, steered,
};
use crate::tree::settings as search_settings;

/// Complete configuration for one solve through `milp-search::outer`.
///
/// [`Default`] returns the production general-purpose solver configuration;
/// [`Settings::without_heuristics`] disables all primal heuristic passes, and
/// [`Settings::certifiable`] / [`Settings::certified`] adjust a configuration for exact VIPR
/// proof recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Deterministic work weights used by the work meter.
    pub weights: work::Weights,
    /// Work slice handed to one portfolio turn.
    pub slice: work::Units,
    /// Work grain separating job limit checks and polish allowances.
    pub grain: work::Units,
    /// Branch-and-bound search settings.
    pub search: crate::tree::settings::Settings,
    /// Enabled cutting-plane families.
    pub cuts: milp_core::cut::families::Families,
    /// Gomory mixed-integer cut separator settings.
    pub gomory: milp_core::cut::gomory::settings::Settings,
    /// Cut pool management and root loop settings.
    pub pool: milp_core::cut::settings::Settings,
    /// Exact primal presolve settings.
    pub presolve: milp_core::presolve::settings::Settings,
    /// Pre-search, first-point, steered, and post-member primal heuristic passes.
    pub heuristics: Heuristics,
    /// Level scheduler settings.
    pub schedule: schedule::Settings,
    /// Allowance for last-level tie-break search after proving the optimal value.
    pub ties: Ties,
    /// Whether per-level VIPR proof certificates are recorded and their per-level byte cap.
    pub certificate: Certificate,
}

/// Primal heuristic and pre-/post-member construction settings grouped under [`Settings::heuristics`].
///
/// [`Default`] matches [`Heuristics::off`], disabling every heuristic pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Heuristics {
    /// Post-member unsteered/steered construction settings.
    pub steered: steered::Settings,
    /// First-point construction stage settings.
    pub first_point: first_point::Settings,
    /// Disjoint block pre-search settings.
    pub blocks: blocks::Settings,
    /// Open-and-drop post-member pass settings.
    pub opendrop: opendrop::Settings,
    /// Post-member polish and guided repair settings.
    pub polish: polish::Settings,
    /// Post-member neighbourhood search settings.
    pub neighbourhood: neighbourhood::Settings,
}

impl Heuristics {
    /// Returns a configuration with every primal heuristic pass disabled.
    pub fn off() -> Heuristics {
        Heuristics {
            steered: steered::Settings::default(),
            first_point: first_point::Settings::default(),
            blocks: blocks::Settings::default(),
            opendrop: opendrop::Settings::default(),
            polish: polish::Settings {
                seed: polish::Switch::Off,
                improve: polish::Switch::Off,
                moves: polish::Switch::Off,
                guided_repair: guided_repair::Switch::Off,
                rescue: rescue::Switch::Off,
                ..polish::Settings::default()
            },
            neighbourhood: neighbourhood::Settings::default(),
        }
    }
}

impl Default for Heuristics {
    fn default() -> Heuristics {
        Heuristics::off()
    }
}

impl Settings {
    /// Returns `self` with every primal heuristic and pre-/post-member heuristic pass disabled.
    ///
    /// Disables [`Settings::heuristics`] (via [`Heuristics::off`]), the root pump, rounding dive
    /// budget, and in-tree RINS.
    #[must_use]
    pub fn without_heuristics(self) -> Settings {
        Settings {
            heuristics: Heuristics::off(),
            search: search_settings::Settings {
                branching: search_settings::Branching {
                    hybrid: search_settings::HybridMode::UnobservedOnly,
                    ..self.search.branching
                },
                diving: search_settings::Diving {
                    budget: work::Units::new(0),
                    rapid: crate::tree::propagate::Switch::Off,
                    rapid_starts: search_settings::RapidStarts::Standard,
                    lp_jump: crate::tree::propagate::Switch::Off,
                    scaled_polish: crate::tree::propagate::Switch::Off,
                    extended_no_inc: crate::tree::propagate::Switch::Off,
                    ..self.search.diving
                },
                frontier: search_settings::Frontier {
                    rins: search_settings::tree::Tree::Off,
                    tree_rens: search_settings::tree::TreeRens::Off,
                    polish_gap: crate::tree::propagate::Switch::Off,
                    early_rins: crate::tree::propagate::Switch::Off,
                    restarts: search_settings::Restarts::Off,
                    node_cut_gate: search_settings::NodeCutGate::Always,
                    ..self.search.frontier
                },
                level: search_settings::Level {
                    pump: crate::tree::pump::Settings::default(),
                    ..self.search.level
                },
                ..self.search
            },
            ..self
        }
    }

    /// Returns [`Settings::default`] configured for VIPR proof recording at [`Certificate::CAP`].
    pub fn certifiable() -> Settings {
        Settings::default().certified(Certificate::CAP)
    }

    /// Returns `self` adjusted for VIPR proof recording up to `cap` bytes per level.
    ///
    /// Turns off every switch a written proof cannot state: presolve, cut families, node-cut
    /// separation and cut-pool purging, strong branching lookahead, tree neighbourhood search,
    /// clause conflict learning, clique and implication stores, cross-level held-row probing,
    /// guided repair, and post-member rescue, while enabling LP-proof conflicts and integral
    /// cutoffs.
    pub fn certified(self, cap: memory::Bytes) -> Settings {
        Settings {
            presolve: milp_core::presolve::settings::Settings::off(),
            cuts: milp_core::cut::families::Families::of(milp_core::cut::families::Mode::Off),
            pool: cut_settings::Settings {
                node: cut_settings::node::Node::default(),
                purge: cut_settings::purge::Purge::default(),
                root_fixing: cut_settings::RootFixing::Off,
                ..self.pool
            },
            search: crate::tree::settings::Settings {
                branching: search_settings::Branching {
                    lookahead: crate::tree::settings::Candidates::new(0),
                    lookahead_schedule: search_settings::LookaheadSchedule::Fixed,
                    node_probe_cap: search_settings::NodeProbeCap::Off,
                    hybrid: search_settings::HybridMode::UnobservedOnly,
                    ..self.search.branching
                },
                diving: search_settings::Diving {
                    rapid: crate::tree::propagate::Switch::Off,
                    rapid_starts: search_settings::RapidStarts::Standard,
                    lp_jump: crate::tree::propagate::Switch::Off,
                    scaled_polish: crate::tree::propagate::Switch::Off,
                    extended_no_inc: crate::tree::propagate::Switch::Off,
                    ..self.search.diving
                },
                frontier: search_settings::Frontier {
                    rins: search_settings::tree::Tree::Off,
                    tree_rens: search_settings::tree::TreeRens::Off,
                    polish_gap: crate::tree::propagate::Switch::Off,
                    early_rins: crate::tree::propagate::Switch::Off,
                    restarts: search_settings::Restarts::Off,
                    node_cut_gate: search_settings::NodeCutGate::Always,
                    ..self.search.frontier
                },
                propagation: search_settings::Propagation {
                    cutoff: crate::tree::settings::Cutoff::Integral,
                    hold: search_settings::HoldPropagate::Off,
                    rc_propagate: crate::tree::propagate::Switch::Off,
                    store: crate::tree::propagate::Settings {
                        implications: crate::tree::propagate::Switch::Off,
                        cliques: crate::tree::propagate::Switch::Off,
                        ..self.search.propagation.store
                    },
                    conflict: crate::conflict::Settings {
                        proofs: crate::conflict::Switch::On,
                        clauses: crate::conflict::Learning::Off,
                        children: crate::conflict::Children::Skipped,
                        ..self.search.propagation.conflict
                    },
                    ..self.search.propagation
                },
                ..self.search
            },
            heuristics: Heuristics {
                polish: polish::Settings {
                    guided_repair: guided_repair::Switch::Off,
                    rescue: rescue::Switch::Off,
                    ..self.heuristics.polish
                },
                neighbourhood: neighbourhood::Settings {
                    soft_rins: crate::tree::propagate::Switch::Off,
                    local_branching: crate::tree::propagate::Switch::Off,
                    proximity: crate::tree::propagate::Switch::Off,
                    ..self.heuristics.neighbourhood
                },
                ..self.heuristics
            },
            certificate: Certificate::On { cap },
            ..self
        }
    }

    // A presolve kept only when it removes at least this many thousandths of the nonzeros.
    const PRESOLVE_LEAST: u32 = 100;
    // The share of a level's node work its probes must have spent before each strong-branch child
    // gets the thrift's pivots, and those pivots.
    const THRIFT_SHARE: (u32, u32) = (7, 8);
    const THRIFT_PIVOTS: u32 = 8;
    // The open-and-close move's reading limit, in readings of the problem's entries.
    const MOVE_READINGS: u64 = 32;
    // A level whose root LP finished and whose incumbent is within this many grid steps of its
    // bound runs its tree on past the share, from the job's allowance for work past every share.
    const RUN_ON_STEPS: u32 = 32;
    // A neighbourhood child that fixes less than this share of its integer columns and leaves at
    // least this many free stops after this many grains with no point better than its cutoff.
    const STALL_BELOW: (u32, u32) = (17, 20);
    const STALL_FREE: u64 = 1_000;
    const STALL_GRAINS: u64 = 16;
    // The root loop's stepped gain test: the rounds in a row without a step of the grid that end
    // it, and the gap to the incumbent, in steps, from which such a round counts.
    const STEPPED_ROUNDS: u64 = 1;
    const STEPPED_WIDE: u64 = 16;
    // The backtracks the fill may take in the steered constructions' round by row pressure.
    const FALLBACK_BACKTRACKS: u32 = 1_024;
}

impl Default for Settings {
    /// Returns the canonical general-purpose solver configuration.
    ///
    /// Enables the `blocks` pre-search pass, sequential branch-and-cut with strengthened exact
    /// primal presolve, cutting planes with integral-fraction cut scoring (`Score::Integral`),
    /// multi-pass root Gomory cut re-arming (`gomory.max_passes = Count::new(3)`), root cut-loop
    /// work cap (`Multiple { multiple: 2, floor: 65_536 }`), and root-loop reduced-cost fixing
    /// (`pool.root_fixing = RootFixing::On`), dual-proof and trail conflict-clause learning,
    /// clique and implication propagation, cross-level held-row propagation, post-reduced-cost-fixing
    /// node propagation (`search.propagation.rc_propagate = Switch::On`), strong-branching thrift,
    /// equilibrated LP matrix scaling, step-based perturbation stall raises (`Raise::Steps`),
    /// account-switched dual Devex pricing (`Devex::Account` at default `dual_rows = 16_384`,
    /// `devex_rows = None`), early diversified child rounding dives (`early = 8`, `until = 64`,
    /// `budget = 32_768`, `grains = 4`) with LP-free shift-and-propagate
    /// (`search.diving.rapid = Switch::On`) and LP-seeded / objective-cutoff feasibility jump
    /// (`search.diving.lp_jump = Switch::On`), in-tree RINS (`period = 32`, `min_nodes = 8`,
    /// `wait = 8`), periodic no-incumbent tree RENS
    /// (`search.frontier.tree_rens = TreeRens::Periodic { start: 1, period: 8, max_runs: 8, grains: 32 }`),
    /// near-gap unblocked polishing (`search.frontier.polish_gap = Switch::On`), near-bound
    /// run-on, started first-point constructions with weighted feasibility jump
    /// (`jump_readings = 256`, `jump_idle = 64`, `jump_ceiling = 1 << 20`) and pre-cut root
    /// feasibility pump (`search.level.pump.seat = Seat::RootLp`, `work = 2`), unstarted-gated
    /// bounded unsteered constructions (`pass.share = 1/2`, `pass.entries = 16_000_000`),
    /// post-member guided repair, drop pass, neighbourhood polish (`floor = 1/4`), and
    /// post-member feasibility and cutoff-jump rescue (`heuristics.polish.rescue = rescue::Switch::On`),
    /// and integral-evaluation work charging (`submit_per_64 = 64`).
    fn default() -> Settings {
        let grain = work::Units::new(8_192);
        let caps = milp_core::presolve::settings::Caps::default();

        Settings {
            weights: work::Weights::default(),
            slice: work::Units::new(8_192),
            grain,
            search: crate::tree::settings::Settings {
                lp: search_settings::Lp {
                    raise: milp_simplex::engine::settings::Raise::Steps,
                    devex: milp_simplex::engine::settings::Devex::Account,
                    scaling: milp_simplex::engine::settings::Scaling::Equilibrated,
                    ..search_settings::Lp::default()
                },
                branching: search_settings::Branching {
                    lookahead_schedule: search_settings::LookaheadSchedule::DepthDecayed,
                    thrift: search_settings::Thrift::Share {
                        share: ratio::Ratio::new(
                            Settings::THRIFT_SHARE.0,
                            Settings::THRIFT_SHARE.1,
                        )
                        .unwrap_or(ratio::Ratio::ZERO),
                        pivots: pivots::Pivots::new(Settings::THRIFT_PIVOTS),
                    },
                    node_probe_cap: search_settings::NodeProbeCap::DepthScaled,
                    hybrid: search_settings::HybridMode::UnobservedOnly,
                    ..search_settings::Branching::default()
                },
                diving: search_settings::Diving {
                    early: search_settings::Nodes::new(8),
                    until: search_settings::Nodes::new(64),
                    budget: work::Units::new(32_768),
                    grains: search_settings::Scale::new(4),
                    rapid: crate::tree::propagate::Switch::On,
                    rapid_starts: search_settings::RapidStarts::Extended,
                    lp_jump: crate::tree::propagate::Switch::On,
                    scaled_polish: crate::tree::propagate::Switch::On,
                    extended_no_inc: crate::tree::propagate::Switch::Off,
                    ..search_settings::Diving::default()
                },
                frontier: search_settings::Frontier {
                    rins: search_settings::tree::Tree::rins(
                        search_settings::Nodes::new(32),
                        search_settings::Nodes::new(8),
                        search_settings::Nodes::new(8),
                        ratio::Ratio::new(1, 10).unwrap_or(ratio::Ratio::ZERO),
                        grain,
                    ),
                    tree_rens: search_settings::tree::TreeRens::Periodic {
                        start: search_settings::Nodes::new(1),
                        period: search_settings::Nodes::new(8),
                        max_runs: 8,
                        grains: 32,
                    },
                    polish_gap: crate::tree::propagate::Switch::On,
                    early_rins: crate::tree::propagate::Switch::On,
                    restarts: search_settings::Restarts::Bounded {
                        max_restarts: 4,
                        cooldown_nodes: 256,
                        min_activity: 64,
                    },
                    ..search_settings::Frontier::default()
                },
                propagation: search_settings::Propagation {
                    store: crate::tree::propagate::Settings {
                        implications: crate::tree::propagate::Switch::On,
                        cliques: crate::tree::propagate::Switch::On,
                        level: crate::tree::propagate::Mode::Level,
                        build: crate::tree::propagate::Build::After(8),
                        ..crate::tree::propagate::Settings::default()
                    },
                    hold: search_settings::HoldPropagate::On,
                    rc_propagate: crate::tree::propagate::Switch::On,
                    conflict: crate::conflict::Settings {
                        proofs: crate::conflict::Switch::On,
                        objective: crate::conflict::Switch::On,
                        clauses: crate::conflict::Learning::On,
                        children: crate::conflict::Children::Skipped,
                        ..crate::conflict::Settings::default()
                    },
                    ..search_settings::Propagation::default()
                },
                level: search_settings::Level {
                    lend: crate::tree::settings::Lend::Undecided,
                    run_on: crate::tree::settings::RunOn::Near {
                        steps: Settings::RUN_ON_STEPS,
                        most: None,
                        part: None,
                    },
                    pump: crate::tree::pump::Settings {
                        seat: crate::tree::pump::Seat::RootLp,
                        work: 2,
                        ..crate::tree::pump::Settings::feasibility()
                    },
                    submit_per_64: 64,
                    ..search_settings::Level::default()
                },
            },
            cuts: milp_core::cut::families::Families::of(milp_core::cut::families::Mode::On)
                .with(milp_core::cut::Family::Gomory),
            gomory: milp_core::cut::gomory::settings::Settings {
                candidates: gomory_settings::Count::new(10),
                limit: gomory_settings::Limit::Own(
                    ratio::Ratio::new(1, 1).unwrap_or(ratio::Ratio::ZERO),
                ),
                progress: gomory_settings::Progress::Grid,
                room: gomory_settings::Room::Stall,
                aside: gomory_settings::Aside::Apart,
                max_passes: gomory_settings::Count::new(3),
                ..milp_core::cut::gomory::settings::Settings::default()
            },
            pool: milp_core::cut::settings::Settings {
                gain: milp_core::cut::settings::Gain::Stepped(cut_settings::Stepped::new(
                    Settings::STEPPED_ROUNDS,
                    Settings::STEPPED_WIDE,
                )),
                selection: cut_settings::selection::Selection {
                    score: cut_settings::selection::Score::Integral,
                    ..cut_settings::selection::Selection::default()
                },
                append: milp_core::cut::settings::Append::Batch,
                work_cap: cut_settings::WorkCap::Multiple {
                    multiple: 2,
                    floor: work::Units::new(65_536),
                },
                root_fixing: cut_settings::RootFixing::On,
                ..milp_core::cut::settings::Settings::default()
            },
            presolve: milp_core::presolve::settings::Settings {
                mode: milp_core::presolve::settings::Mode::On(
                    milp_core::presolve::settings::Caps::new(
                        caps.rounds(),
                        caps.effort(),
                        Settings::PRESOLVE_LEAST,
                    ),
                ),
                strengthen: milp_core::presolve::settings::Strengthen::On,
            },
            heuristics: Heuristics {
                steered: steered::Settings {
                    arm: steered::Arm::Unsteered,
                    gate: steered::gate::Gate::Gapped {
                        above: ratio::Ratio::new(1, 3).unwrap_or(ratio::Ratio::ZERO),
                        by: steered::gate::By::Member,
                    },
                    held: steered::gate::Held::Unstarted,
                    pass: steered::after::After {
                        stop: steered::after::Stop::Rival,
                        order: steered::after::Order::ShortfallLast,
                        share: Some(ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO)),
                        entries: Some(16_000_000),
                        fallback: steered::after::Fallback::Pressed {
                            tied: steered::after::Tied::First,
                            weight: steered::after::Weight::Tight,
                            backtracks: Settings::FALLBACK_BACKTRACKS,
                        },
                        ..steered::after::After::default()
                    },
                },
                first_point: first_point::Settings {
                    pre_lp: first_point::PreLpScope::Off,
                    jump: polish::Switch::On,
                    jump_readings: 256,
                    jump_idle: 64,
                    jump_ceiling: work::Units::new(1 << 20),
                    ..first_point::Settings::started()
                },
                blocks: blocks::Settings {
                    switch: blocks::Switch::On,
                    ..blocks::Settings::default()
                },
                opendrop: opendrop::Settings {
                    switch: opendrop::Switch::On,
                    ..opendrop::Settings::default()
                },
                polish: polish::Settings {
                    move_readings: Settings::MOVE_READINGS,
                    again: polish::Again::Unmoved,
                    first: polish::First::Lowered,
                    guided_repair: guided_repair::Switch::On,
                    rescue: rescue::Switch::On,
                    ..polish::Settings::default()
                },
                neighbourhood: neighbourhood::Settings {
                    switch: neighbourhood::Switch::On,
                    part: ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO),
                    floor: ratio::Ratio::new(1, 4).unwrap_or(ratio::Ratio::ZERO),
                    grains: 128,
                    levels: neighbourhood::Levels::Every,
                    stall: neighbourhood::Stall::After {
                        grains: Settings::STALL_GRAINS,
                        below: ratio::Ratio::new(Settings::STALL_BELOW.0, Settings::STALL_BELOW.1)
                            .unwrap_or(ratio::Ratio::ZERO),
                        free: Settings::STALL_FREE,
                    },
                    spent: neighbourhood::Spent::Smaller,
                    soft_rins: crate::tree::propagate::Switch::On,
                    local_branching: crate::tree::propagate::Switch::On,
                    proximity: crate::tree::propagate::Switch::On,
                    radius: neighbourhood::Radius::DEFAULT,
                    ..neighbourhood::Settings::default()
                },
            },
            schedule: schedule::Settings {
                again: schedule::Again::ClosingKept(
                    ratio::Ratio::new(1, 1).unwrap_or(ratio::Ratio::ZERO),
                ),
                past: schedule::Past::Unbounded,
                ..schedule::Settings::default()
            },
            ties: Ties::Allowance(work::Units::new(grain.get().saturating_mul(Ties::GRAINS))),
            certificate: Certificate::Off,
        }
    }
}

/// Whether a solve records per-level VIPR proof data and its byte cap per level.
///
/// Past `cap`, the level is reported uncertified without changing the solve itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Certificate {
    /// Do not record proof data.
    Off,
    /// Record proof data up to `cap` bytes per level.
    On {
        /// Maximum recorded proof bytes per level.
        cap: memory::Bytes,
    },
}

impl Certificate {
    /// Default per-level proof cap (one gibibyte).
    pub const CAP: memory::Bytes = memory::Bytes::new(1 << 30);

    /// Returns `true` when proof recording is enabled.
    pub fn on(self) -> bool {
        matches!(self, Certificate::On { .. })
    }
}

/// How long the last level searches among points of its proven optimal value for the
/// rank-minimal tie-break winner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ties {
    /// Search until tie-break optimality is proven or the solve budget ends.
    Full,
    /// Spend at most this much work after the optimal value is proven on each component.
    Allowance(work::Units),
}

impl Ties {
    /// Grains of tie-search work after the proof point in [`Settings::default`].
    pub const GRAINS: u64 = 64;

    /// Returns the post-proof work allowance, or `None` for [`Ties::Full`].
    pub fn allowance(self) -> Option<work::Units> {
        match self {
            Ties::Full => None,
            Ties::Allowance(allowance) => Some(allowance),
        }
    }
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use milp_core::control::{memory, work};
    use milp_core::model::ratio;
    use milp_core::presolve::settings as presolve_settings;

    use crate::member::{
        blocks, first_point, guided_repair, neighbourhood, opendrop, polish, steered,
    };
    use crate::settings;
    use crate::tree::settings as search_settings;
    use crate::tree::settings::tree as search_tree;

    fn assert_without_heuristics(base: settings::Settings) {
        let search_only = base.without_heuristics();
        assert_eq!(search_only.heuristics, settings::Heuristics::off());
        assert_eq!(search_only.heuristics, settings::Heuristics::default());
        assert_eq!(
            search_only.heuristics.first_point,
            first_point::Settings::default()
        );
        assert_eq!(search_only.heuristics.steered.arm, steered::Arm::Off);
        assert_eq!(
            search_only.heuristics.opendrop.switch,
            opendrop::Switch::Off
        );
        assert_eq!(
            search_only.heuristics.neighbourhood.switch,
            neighbourhood::Switch::Off
        );
        assert_eq!(search_only.heuristics.polish.seed, polish::Switch::Off);
        assert_eq!(search_only.heuristics.polish.improve, polish::Switch::Off);
        assert_eq!(search_only.heuristics.polish.moves, polish::Switch::Off);
        assert_eq!(
            search_only.heuristics.polish.guided_repair,
            guided_repair::Switch::Off
        );
        assert_eq!(search_only.heuristics.blocks.switch, blocks::Switch::Off);

        assert_eq!(
            search_only.search.level.pump,
            crate::tree::pump::Settings::default()
        );
        assert_eq!(search_only.search.diving.budget, work::Units::new(0));
        assert_eq!(search_only.search.frontier.rins, search_tree::Tree::Off);

        // Unrelated top-level and search subsystem fields remain untouched.
        assert_eq!(search_only.weights, base.weights);
        assert_eq!(search_only.slice, base.slice);
        assert_eq!(search_only.grain, base.grain);
        assert_eq!(search_only.cuts, base.cuts);
        assert_eq!(search_only.gomory, base.gomory);
        assert_eq!(search_only.pool, base.pool);
        assert_eq!(search_only.presolve, base.presolve);
        assert_eq!(search_only.schedule, base.schedule);
        assert_eq!(search_only.ties, base.ties);
        assert_eq!(search_only.certificate, base.certificate);

        assert_eq!(search_only.search.lp, base.search.lp);
        assert_eq!(
            search_only.search.branching,
            search_settings::Branching {
                hybrid: search_settings::HybridMode::UnobservedOnly,
                ..base.search.branching
            }
        );
        assert_eq!(search_only.search.diving.period, base.search.diving.period);
        assert_eq!(search_only.search.diving.early, base.search.diving.early);
        assert_eq!(search_only.search.diving.until, base.search.diving.until);
        assert_eq!(search_only.search.diving.pivots, base.search.diving.pivots);
        assert_eq!(search_only.search.diving.grains, base.search.diving.grains);
        assert_eq!(
            search_only.search.frontier.open_nodes,
            base.search.frontier.open_nodes
        );
        assert_eq!(
            search_only.search.frontier.plunge,
            base.search.frontier.plunge
        );
        assert_eq!(
            search_only.search.frontier.plunging,
            base.search.frontier.plunging
        );
        assert_eq!(
            search_only.search.frontier.memory,
            base.search.frontier.memory
        );
        assert_eq!(
            search_only.search.propagation.store,
            base.search.propagation.store
        );
        assert_eq!(
            search_only.search.propagation.hold,
            base.search.propagation.hold
        );
        assert_eq!(
            search_only.search.propagation.conflict,
            base.search.propagation.conflict
        );
        assert_eq!(
            search_only.search.propagation.shadowing,
            base.search.propagation.shadowing
        );
        assert_eq!(
            search_only.search.propagation.cutoff,
            base.search.propagation.cutoff
        );
        assert_eq!(search_only.search.level.opening, base.search.level.opening);
        assert_eq!(search_only.search.level.lend, base.search.level.lend);
        assert_eq!(search_only.search.level.first, base.search.level.first);
        assert_eq!(search_only.search.level.run_on, base.search.level.run_on);
        assert_eq!(
            search_only.search.level.submit_per_64,
            base.search.level.submit_per_64
        );
    }

    #[test]
    fn heuristics_default_matches_off_and_disables_all_six_passes() {
        let off = settings::Heuristics::off();
        assert_eq!(settings::Heuristics::default(), off);

        assert_eq!(off.steered, steered::Settings::default());
        assert_eq!(off.steered.arm, steered::Arm::Off);
        assert!(!off.steered.after());

        assert_eq!(off.first_point, first_point::Settings::default());
        assert_eq!(off.first_point.mode, first_point::Mode::Off);
        assert!(!off.first_point.on());
        assert_eq!(off.first_point.fix, polish::Switch::Off);
        assert_eq!(off.first_point.child, polish::Switch::Off);
        assert_eq!(off.first_point.dives, polish::Switch::Off);
        assert_eq!(off.first_point.jump, polish::Switch::Off);

        assert_eq!(off.blocks, blocks::Settings::default());
        assert_eq!(off.blocks.switch, blocks::Switch::Off);
        assert!(!off.blocks.on());

        assert_eq!(off.opendrop, opendrop::Settings::default());
        assert_eq!(off.opendrop.switch, opendrop::Switch::Off);
        assert!(!off.opendrop.on());

        assert_eq!(off.polish.seed, polish::Switch::Off);
        assert_eq!(off.polish.improve, polish::Switch::Off);
        assert_eq!(off.polish.moves, polish::Switch::Off);
        assert_eq!(off.polish.guided_repair, guided_repair::Switch::Off);
        assert_eq!(
            off.polish,
            polish::Settings {
                seed: polish::Switch::Off,
                improve: polish::Switch::Off,
                moves: polish::Switch::Off,
                guided_repair: guided_repair::Switch::Off,
                ..polish::Settings::default()
            }
        );

        assert_eq!(off.neighbourhood, neighbourhood::Settings::default());
        assert_eq!(off.neighbourhood.switch, neighbourhood::Switch::Off);
        assert!(!off.neighbourhood.runs());
    }

    #[test]
    fn default_enables_general_preset_and_without_heuristics_disables_all_primal_passes() {
        let defaults = settings::Settings::default();

        assert_eq!(
            defaults.presolve.strengthen,
            presolve_settings::Strengthen::On
        );
        assert_eq!(
            defaults.pool.work_cap,
            milp_core::cut::settings::WorkCap::Multiple {
                multiple: 2,
                floor: work::Units::new(65_536),
            }
        );
        assert_eq!(
            defaults.heuristics.steered.held,
            steered::gate::Held::Unstarted
        );
        let half = ratio::Ratio::new(1, 2);
        assert!(half.is_ok());
        if let Ok(half) = half {
            assert_eq!(
                defaults.heuristics.steered.pass,
                steered::after::After {
                    stop: steered::after::Stop::Rival,
                    order: steered::after::Order::ShortfallLast,
                    share: Some(half),
                    entries: Some(16_000_000),
                    fallback: steered::after::Fallback::Pressed {
                        tied: steered::after::Tied::First,
                        weight: steered::after::Weight::Tight,
                        backtracks: 1_024,
                    },
                    ..steered::after::After::default()
                }
            );
        }
        assert_eq!(
            defaults.heuristics.first_point,
            first_point::Settings {
                pre_lp: first_point::PreLpScope::Off,
                jump: polish::Switch::On,
                jump_readings: 256,
                jump_idle: 64,
                jump_ceiling: work::Units::new(1 << 20),
                ..first_point::Settings::started()
            }
        );
        assert_eq!(
            defaults.heuristics.first_point.mode,
            first_point::Mode::NoIncumbent
        );
        assert_eq!(defaults.heuristics.first_point.fix, polish::Switch::On);
        assert_eq!(defaults.heuristics.first_point.child, polish::Switch::Off);
        assert_eq!(defaults.heuristics.first_point.dives, polish::Switch::On);
        assert_eq!(defaults.heuristics.first_point.jump, polish::Switch::On);
        assert_eq!(defaults.heuristics.first_point.jump_readings, 256);
        assert_eq!(defaults.heuristics.first_point.jump_idle, 64);
        assert_eq!(
            defaults.heuristics.first_point.jump_ceiling,
            work::Units::new(1 << 20)
        );
        let quarter = ratio::Ratio::new(1, 4);
        assert!(quarter.is_ok());
        if let Ok(quarter) = quarter {
            assert_eq!(defaults.heuristics.neighbourhood.floor, quarter);
        }
        assert_eq!(
            defaults.search.lp.raise,
            milp_simplex::engine::settings::Raise::Steps
        );
        assert_eq!(
            defaults.search.lp.devex,
            milp_simplex::engine::settings::Devex::Account
        );
        assert_eq!(
            defaults.search.lp.scaling,
            milp_simplex::engine::settings::Scaling::Equilibrated
        );
        assert_eq!(
            defaults.search.lp.dual_rows,
            search_settings::Rows::new(16_384)
        );
        assert_eq!(defaults.search.lp.devex_rows, None);
        assert_eq!(defaults.search.diving.early, search_settings::Nodes::new(8));
        assert_eq!(
            defaults.search.diving.until,
            search_settings::Nodes::new(64)
        );
        assert_eq!(defaults.search.diving.budget, work::Units::new(32_768));
        assert_eq!(
            defaults.search.diving.grains,
            search_settings::Scale::new(4)
        );
        assert_eq!(
            defaults.search.propagation.hold,
            search_settings::HoldPropagate::On
        );
        assert_eq!(
            defaults.search.propagation.conflict.clauses,
            crate::conflict::Learning::On
        );
        assert_eq!(
            defaults.search.propagation.store,
            crate::tree::propagate::Settings {
                implications: crate::tree::propagate::Switch::On,
                cliques: crate::tree::propagate::Switch::On,
                level: crate::tree::propagate::Mode::Level,
                build: crate::tree::propagate::Build::After(8),
                ..crate::tree::propagate::Settings::default()
            }
        );
        let tenth = ratio::Ratio::new(1, 10);
        assert!(tenth.is_ok());
        if let Ok(tenth) = tenth {
            assert_eq!(
                defaults.search.frontier.rins,
                search_tree::Tree::rins(
                    search_settings::Nodes::new(32),
                    search_settings::Nodes::new(8),
                    search_settings::Nodes::new(8),
                    tenth,
                    defaults.grain,
                )
            );
        }
        assert_eq!(
            defaults.search.level.pump,
            crate::tree::pump::Settings {
                seat: crate::tree::pump::Seat::RootLp,
                work: 2,
                ..crate::tree::pump::Settings::feasibility()
            }
        );
        assert_eq!(
            defaults.gomory.max_passes,
            milp_core::cut::gomory::settings::Count::new(3)
        );
        assert_eq!(
            defaults.search.diving.lp_jump,
            crate::tree::propagate::Switch::On
        );
        assert_eq!(
            defaults.search.frontier.polish_gap,
            crate::tree::propagate::Switch::On
        );
        assert_eq!(
            defaults.search.frontier.tree_rens,
            search_tree::TreeRens::Periodic {
                start: search_settings::Nodes::new(1),
                period: search_settings::Nodes::new(8),
                max_runs: 8,
                grains: 32,
            }
        );
        assert_eq!(defaults.search.level.submit_per_64, 64);
        assert_eq!(
            defaults.pool.selection.score,
            milp_core::cut::settings::selection::Score::Integral
        );

        assert_without_heuristics(defaults);

        let cap = memory::Bytes::new(1 << 20);
        let certified = defaults.certified(cap);
        assert!(certified.certificate.on());
        assert_eq!(certified.certificate, settings::Certificate::On { cap });
        assert_eq!(certified.presolve, presolve_settings::Settings::off());
        assert_eq!(
            certified.cuts,
            milp_core::cut::families::Families::of(milp_core::cut::families::Mode::Off)
        );
        assert_eq!(
            certified.search.branching.lookahead,
            search_settings::Candidates::new(0)
        );
        assert_eq!(certified.search.frontier.rins, search_tree::Tree::Off);
        assert_eq!(
            certified.search.frontier.tree_rens,
            search_tree::TreeRens::Off
        );
        assert_eq!(
            certified.search.frontier.polish_gap,
            crate::tree::propagate::Switch::Off
        );
        assert_eq!(
            certified.search.frontier.restarts,
            search_settings::Restarts::Off
        );
        assert_eq!(
            certified.search.diving.lp_jump,
            crate::tree::propagate::Switch::Off
        );
        assert_eq!(
            certified.search.propagation.cutoff,
            search_settings::Cutoff::Integral
        );
        assert_eq!(
            certified.search.propagation.hold,
            search_settings::HoldPropagate::Off
        );
        assert_eq!(
            certified.search.propagation.store.implications,
            crate::tree::propagate::Switch::Off
        );
        assert_eq!(
            certified.search.propagation.store.cliques,
            crate::tree::propagate::Switch::Off
        );
        assert_eq!(
            certified.search.propagation.conflict.proofs,
            crate::conflict::Switch::On
        );
        assert_eq!(
            certified.search.propagation.conflict.clauses,
            crate::conflict::Learning::Off
        );
        assert_eq!(
            certified.heuristics.polish.guided_repair,
            guided_repair::Switch::Off
        );
        let gated_node = settings::Settings {
            pool: milp_core::cut::settings::Settings {
                node: milp_core::cut::settings::node::Node {
                    separation: milp_core::cut::settings::node::Separation::On,
                    min_nodes: 48,
                    ..milp_core::cut::settings::node::Node::default()
                },
                purge: milp_core::cut::settings::purge::Purge {
                    root: milp_core::cut::settings::purge::Root::Basic,
                    lp_age: Some(milp_core::cut::settings::purge::Age::new(10)),
                    ..milp_core::cut::settings::purge::Purge::default()
                },
                ..defaults.pool
            },
            ..defaults
        }
        .certified(cap);
        assert_eq!(
            gated_node.pool.node,
            milp_core::cut::settings::node::Node::default()
        );
        assert_eq!(
            gated_node.pool.purge,
            milp_core::cut::settings::purge::Purge::default()
        );

        assert_eq!(
            settings::Settings::certifiable(),
            defaults.certified(settings::Certificate::CAP)
        );
    }

    #[test]
    fn first_jump_written_omits_default_ceiling_and_round_trips_override() {
        use crate::settings::written::first_jump;

        let default_jump = first_point::Settings {
            jump: polish::Switch::On,
            ..first_point::Settings::default()
        };
        let written_default = first_jump::FirstJump::of(default_jump);
        assert!(written_default.is_some());
        if let Some(written_default) = written_default {
            assert_eq!(written_default.jump_ceiling, None);
            let json_default = serde_json::to_string(&written_default);
            assert!(json_default.is_ok());
            if let Ok(json_default) = json_default {
                assert!(!json_default.contains("jump_ceiling"));
                let decoded_default: Result<first_jump::FirstJump, _> =
                    serde_json::from_str(&json_default);
                assert!(decoded_default.is_ok());
                if let Ok(decoded_default) = decoded_default {
                    assert_eq!(
                        first_jump::FirstJump::rebuild(
                            Some(decoded_default),
                            first_point::Settings::default()
                        ),
                        default_jump
                    );
                }
            }
        }

        let default_first = settings::Settings::default().heuristics.first_point;
        let written_default_first = first_jump::FirstJump::of(default_first);
        assert!(written_default_first.is_some());
        if let Some(written_default_first) = written_default_first {
            assert_eq!(written_default_first.jump_ceiling, Some(1 << 20));
            let json_default_first = serde_json::to_string(&written_default_first);
            assert!(json_default_first.is_ok());
            if let Ok(json_default_first) = json_default_first {
                let decoded_default_first: Result<first_jump::FirstJump, _> =
                    serde_json::from_str(&json_default_first);
                assert!(decoded_default_first.is_ok());
                if let Ok(decoded_default_first) = decoded_default_first {
                    assert_eq!(
                        first_jump::FirstJump::rebuild(
                            Some(decoded_default_first),
                            first_point::Settings::started()
                        ),
                        default_first
                    );
                }
            }
        }
    }

    #[test]
    fn search_scaling_written_omits_default_and_round_trips_equilibrated() {
        use crate::settings::written::search;

        let search_default = crate::tree::settings::Settings::default();
        let written_default = search::Search::of(search_default);
        assert!(written_default.scaling.is_box_row());
        assert!(written_default.raise.is_objective());
        let json_default = serde_json::to_string(&written_default);
        assert!(json_default.is_ok());
        if let Ok(json_default) = json_default {
            assert!(!json_default.contains("\"scaling\""));
            assert!(!json_default.contains("\"raise\""));
            let decoded_default: Result<search::Search, _> = serde_json::from_str(&json_default);
            assert!(decoded_default.is_ok());
            if let Ok(decoded_default) = decoded_default {
                assert_eq!(decoded_default.rebuild().ok(), Some(search_default));
            }
        }

        let outer_default = settings::Settings::default().search;
        assert_eq!(
            outer_default.lp.raise,
            milp_simplex::engine::settings::Raise::Steps
        );
        let written_outer = search::Search::of(outer_default);
        assert_eq!(
            written_outer.scaling,
            crate::settings::written::scaling::Scaling::Equilibrated
        );
        assert_eq!(
            written_outer.raise,
            crate::settings::written::raise::Raise::Steps
        );
        let json_outer = serde_json::to_string(&written_outer);
        assert!(json_outer.is_ok());
        if let Ok(json_outer) = json_outer {
            assert!(json_outer.contains("\"scaling\":\"equilibrated\""));
            assert!(json_outer.contains("\"raise\":\"steps\""));
            let decoded_outer: Result<search::Search, _> = serde_json::from_str(&json_outer);
            assert!(decoded_outer.is_ok());
            if let Ok(decoded_outer) = decoded_outer {
                assert_eq!(decoded_outer.rebuild().ok(), Some(outer_default));
            }
        }
    }
}
