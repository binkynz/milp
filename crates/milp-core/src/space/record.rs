//! Solver event recorder seam, trace events, pruning sites, stretches, and search counters.

use std::time::Duration;

use milp_simplex::exact;

use crate::control::{tally, work};
use crate::space::{lazy, shared};
use crate::{certificate, cut};

/// Write-only sink for method work counts, wall-clock spans, trace events, and optional proof
/// readings.
pub trait Recorder {
    /// Records raw work counts.
    fn count(&mut self, tally: tally::Tally);

    /// Records a wall-clock span measurement.
    fn time(&mut self, span: Span);

    /// Records a structured solver trace event.
    fn event(&mut self, event: Event);

    /// Returns the optional proof-writing [`certificate::Sink`], or `None` when not certifying.
    fn sink(&mut self) -> Option<&mut dyn certificate::Sink> {
        None
    }
}

/// Cumulative search node counts read back from shared state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counters {
    nodes: u64,
    warm_nodes: u64,
    warm_pivots: u64,
}

impl Counters {
    /// Total search nodes solved.
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Nodes solved starting from their parent's warm basis.
    pub fn warm_nodes(&self) -> u64 {
        self.warm_nodes
    }

    /// Simplex pivots taken across warm-started nodes.
    pub fn warm_pivots(&self) -> u64 {
        self.warm_pivots
    }

    /// Returns a copy updated with one solved node of `pivots` pivots and `warmth`.
    pub fn node(self, pivots: u64, warmth: Warmth) -> Counters {
        let warm = match warmth {
            Warmth::Root => 0,
            Warmth::Warm => 1,
        };

        Counters {
            nodes: self.nodes.saturating_add(1),
            warm_nodes: self.warm_nodes.saturating_add(warm),
            warm_pivots: self.warm_pivots.saturating_add(warm * pivots),
        }
    }
}

/// Which post-member construction pass built a candidate point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Constructed {
    /// Seed rescue construction on a level without an incumbent.
    Seed,
    /// Construction steered by a member's point.
    Steered,
}

/// Cumulative pivots and engine-call chunk count for a root LP solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Effort {
    pivots: u64,
    chunks: u64,
}

impl Effort {
    /// Returns a copy adding one chunk of `pivots` pivots.
    pub fn chunked(self, pivots: u64) -> Effort {
        Effort {
            pivots: self.pivots.saturating_add(pivots),
            chunks: self.chunks.saturating_add(1),
        }
    }

    /// Total pivots accumulated across chunks.
    pub fn pivots(&self) -> u64 {
        self.pivots
    }

    /// Number of LP chunks executed.
    pub fn chunks(&self) -> u64 {
        self.chunks
    }
}

/// Structured trace event emitted by solver methods during execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    /// The active level's root was opened.
    Opened,
    /// One chunk of the root LP finished.
    Chunked {
        /// Simplex pivots executed in the chunk.
        pivots: u64,
    },
    /// The root LP reached optimality.
    Rooted {
        /// Exact root LP bound before the level's constant offset.
        before: exact::Value,
        /// Level constant offset.
        offset: i128,
        /// Cumulative root LP pivots and chunks.
        effort: Effort,
        /// Whether an incumbent was already held at root optimum.
        held: bool,
        /// Whether the formulation had any assigned branching classes.
        classed: bool,
    },
    /// Root cutting-plane loop updated the dual bound.
    Reached {
        /// Exact bound reached after cutting planes.
        after: exact::Value,
    },
    /// Root cutting-plane loop finished and appended these cuts.
    Cut(cut::Cuts),
    /// A cut round paused mid-slice and resumed in the next slice.
    Resumed,
    /// A branch-and-bound node's LP was solved.
    Node {
        /// Simplex pivots taken at the node.
        pivots: u64,
        /// Whether the solve started warm or from the root basis.
        warmth: Warmth,
        /// Node depth below the tree root.
        depth: u32,
    },
    /// Node LP refactorisation count for reporting.
    Refactored {
        /// Number of refactorisations.
        count: u64,
    },
    /// A node LP was re-solved after strong-branching tightenings.
    Resolved {
        /// Simplex pivots taken on re-solve.
        pivots: u64,
    },
    /// Route by which the node LP reached the active node.
    Arrived(Route),
    /// A construction heuristic completed.
    Constructed {
        /// Which construction pass ran.
        by: Constructed,
        /// Outcome when a point was offered, or `None` if no point was produced.
        offered: Option<shared::Offered>,
        /// Number of candidate points evaluated.
        points: u64,
        /// Work spent by the construction pass.
        work: work::Units,
    },
    /// A construction pass was skipped by its gate.
    Gated(Constructed),
    /// A rounding dive completed.
    Dived {
        /// Simplex pivots taken during the dive.
        pivots: u64,
        /// Work spent by the dive.
        work: work::Units,
        /// Outcome when a point was offered, or `None`.
        offered: Option<shared::Offered>,
        /// Whether an engine fault during the dive was contained in release mode.
        contained: bool,
    },
    /// A root feasibility pump run completed.
    Pumped {
        /// Simplex pivots taken by the pump engine.
        pivots: u64,
        /// Work spent by the pump.
        work: work::Units,
        /// Outcome of the last offered point, if any.
        offered: Option<shared::Offered>,
    },
    /// One strong-branching probe finished.
    Probed {
        /// Simplex pivots taken by the probe.
        pivots: u64,
    },
    /// Strong branching yielded at a slice boundary with candidates remaining.
    Yielded,
    /// A node, probed child, or dive step was pruned.
    Pruned(Prune),
    /// Bounds fixed at a node from closed strong-branching children.
    StrongFixed {
        /// Number of bounds fixed.
        count: u64,
        /// Depth of the node where fixings were derived.
        depth: u32,
    },
    /// Work spent probing at a node of `depth`.
    ProbeWork {
        /// Work units spent probing.
        units: u64,
        /// Depth of the node.
        depth: u32,
    },
    /// Bound changes added to a node's subtree.
    Fixed {
        /// Number of bound changes.
        count: u64,
    },
    /// The active level's root LP solved for the first time.
    Solved,
    /// A repair heuristic run completed.
    Repaired {
        /// Outcome of the repair run.
        how: Repaired,
        /// Work spent since the previous repair event.
        work: work::Units,
    },
    /// A lazy constraint family rejected a candidate with violated rows.
    Lazy {
        /// Candidate provenance.
        source: lazy::Source,
        /// Rejecting lazy family id.
        family: lazy::Id,
        /// Number of violated rows returned.
        rows: u64,
    },
}

/// Pruning event payload recording where a node/child closed and its tree depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Prune {
    /// Specific mechanism that closed the node or child.
    pub site: Site,
    /// Tree depth below the level's root.
    pub depth: u32,
}

/// Specific mechanism that pruned a node, strong-branch child, or dive step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Site {
    /// Node LP proved infeasible.
    NodeInfeasible,
    /// Node LP dual bound reached or exceeded the cutoff.
    NodeCutoff,
    /// Strong-branch child LP proved infeasible.
    StrongInfeasible,
    /// Strong-branch child LP reached or exceeded the cutoff.
    StrongCutoff,
    /// Strong-branch bound crossed the column's opposite bound.
    StrongEmpty,
    /// Both children of a branching candidate closed during strong branching.
    StrongBoth,
    /// Bound propagation emptied a column domain.
    PropagationEmpty,
    /// Engine refused a bound change because the box became empty.
    BoxEmpty,
    /// Tie-breaking walk proved no better tie rank exists in the node.
    Tie,
    /// Node bound was already dominated by the incumbent.
    Dominated,
    /// Rounding dive step left no feasible point.
    DiveDead,
    /// Learned conflict row propagation emptied the domain.
    ConflictEmpty,
    /// Objective-cutoff propagation emptied the domain.
    ObjectiveEmpty,
    /// Stored clique or implication propagation emptied the domain.
    StoreEmpty,
}

impl Site {
    /// All 14 pruning sites in canonical order.
    pub const ALL: [Site; 14] = [
        Site::NodeInfeasible,
        Site::NodeCutoff,
        Site::StrongInfeasible,
        Site::StrongCutoff,
        Site::StrongEmpty,
        Site::StrongBoth,
        Site::PropagationEmpty,
        Site::BoxEmpty,
        Site::Tie,
        Site::Dominated,
        Site::DiveDead,
        Site::ConflictEmpty,
        Site::ObjectiveEmpty,
        Site::StoreEmpty,
    ];

    /// Canonical lowercase snake_case name of this pruning site.
    pub fn name(self) -> &'static str {
        match self {
            Site::NodeInfeasible => "node_infeasible",
            Site::NodeCutoff => "node_cutoff",
            Site::StrongInfeasible => "strong_infeasible",
            Site::StrongCutoff => "strong_cutoff",
            Site::StrongEmpty => "strong_empty",
            Site::StrongBoth => "strong_both",
            Site::PropagationEmpty => "propagation_empty",
            Site::BoxEmpty => "box_empty",
            Site::Tie => "tie",
            Site::Dominated => "dominated",
            Site::DiveDead => "dive_dead",
            Site::ConflictEmpty => "conflict_empty",
            Site::ObjectiveEmpty => "objective_empty",
            Site::StoreEmpty => "store_empty",
        }
    }
}

/// Outcome of a repair heuristic run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Repaired {
    /// Repaired point improved the incumbent.
    Improved,
    /// Repaired point was accepted but did not beat the incumbent.
    Kept,
    /// Repaired point was refused by the evaluator or caller oracle.
    Refused,
    /// Required coverage or demand remained unmet.
    Unmet,
    /// A broken row could not be repaired.
    Broken,
}

/// Transition route taken by the node LP to reach a search node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    /// Jumped from the level's root state.
    Jump,
    /// Plunged directly from the parent node.
    Plunge,
    /// Resumed a held parent hot-start state.
    Resume,
    /// Fell back to root because the parent hold became stale.
    Fallback,
}

/// Wall-clock duration of a setup or action span (diagnostic only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Span {
    /// Wall time spent in setup.
    Setup(Duration),
    /// Wall time spent in one search action.
    Action(Duration),
}

/// Multi-action tracing span accumulating deterministic work and optional engine counters.
#[derive(Clone, Debug)]
pub struct Stretch {
    span: tracing::Span,
    work: work::Units,
    engine: Option<Box<EngineCounts>>,
}

impl Stretch {
    /// Wraps `span` with zero accumulated work.
    pub fn new(span: tracing::Span) -> Stretch {
        Stretch {
            span,
            work: work::Units::new(0),
            engine: None,
        }
    }

    /// Creates an inactive stretch holding [`tracing::Span::none`].
    pub fn idle() -> Stretch {
        Stretch::new(tracing::Span::none())
    }

    /// Initializes the stretch with `span()` if it is currently idle, otherwise returns `self`.
    pub fn begun(self, span: impl FnOnce() -> tracing::Span) -> Stretch {
        match self.span.is_none() {
            true => Stretch::new(span()),
            false => self,
        }
    }

    /// Borrows the underlying tracing span.
    pub fn span(&self) -> &tracing::Span {
        &self.span
    }

    /// Returns total work units charged to this stretch.
    pub fn work(&self) -> work::Units {
        self.work
    }

    /// Adds `units` to the stretch's work total and records it on the span.
    pub fn charge(&mut self, units: work::Units) {
        self.work = self.work.add(units);
        self.span.record("work", self.work.get());
    }

    /// Accumulates engine pivots, refactorised rows, and touched entries on enabled spans.
    pub fn engine(&mut self, pivots: u64, refactored: u64, touched: u64) {
        if self.span.is_disabled() {
            return;
        }
        let engine = self.engine.get_or_insert_with(Box::default);
        engine.pivots = engine.pivots.saturating_add(pivots);
        engine.refactored = engine.refactored.saturating_add(refactored);
        engine.touched = engine.touched.saturating_add(touched);
        self.span.record("pivots", engine.pivots);
        self.span.record("refactored", engine.refactored);
        self.span.record("touched", engine.touched);
    }
}

/// Whether a node's LP solve started from the root basis or warm-started from its parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Warmth {
    /// Started from the level's root basis.
    Root,
    /// Warm-started from the parent node's basis.
    Warm,
}

#[derive(Clone, Copy, Debug, Default)]
struct EngineCounts {
    pivots: u64,
    refactored: u64,
    touched: u64,
}
