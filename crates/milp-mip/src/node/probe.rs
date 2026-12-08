//! Parallel strong-branching probe batch reduction and hot-start hold management.

use std::cmp::Ordering;

use milp_core::domain;
use milp_core::model::column;
use milp_exact::number;
use milp_lp::node as lp_node;

use crate::metrics;
use crate::node::{branch, pseudocost, state};

/// Outcome of probing one side (`Down` or `Up`) of a candidate variable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum SideProbeOutcome {
    /// Child LP solved to optimality with floating-point objective `objective` and optional exact
    /// dual lower bound `exact_bound`.
    Solved {
        /// Floating-point child LP objective.
        objective: f64,
        /// Exact safe dual lower bound when available.
        exact_bound: Option<number::Rational>,
    },
    /// Child LP proved infeasible or exceeded the cutoff (closed).
    Closed {
        /// Columns extracted from any global Farkas conflict row.
        learned_columns: Vec<column::Id>,
        /// Optional short conflict clause extracted from a global Farkas certificate.
        learned_clause: Option<state::LearnedClauseRecord>,
    },
    /// Child LP hit pivot budget or numerical stop without proving optimality or infeasibility.
    Unfinished {
        /// Optional exact safe dual lower bound at the stopped iterate.
        exact_bound: Option<number::Rational>,
    },
}

impl SideProbeOutcome {
    /// Returns `true` when this probe side is closed (infeasible or cutoff).
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        matches!(self, Self::Closed { .. })
    }

    /// Extracts the optional exact dual lower bound from this side probe.
    #[must_use]
    pub fn exact_bound(&self) -> Option<number::Rational> {
        match self {
            Self::Solved { exact_bound, .. } | Self::Unfinished { exact_bound } => {
                exact_bound.clone()
            }
            Self::Closed { .. } => None,
        }
    }
}

/// Paired `(Down, Up)` probe outcome for a single candidate (used in shallow parallel SB batching).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeBatchResult {
    /// Candidate that was probed.
    pub candidate: branch::BranchCandidate,
    /// Outcome of probing `x <= below`.
    pub down: SideProbeOutcome,
    /// Outcome of probing `x >= below + 1`.
    pub up: SideProbeOutcome,
}

impl ProbeBatchResult {
    /// Creates a [`ProbeBatchResult`].
    #[must_use]
    pub const fn new(
        candidate: branch::BranchCandidate,
        down: SideProbeOutcome,
        up: SideProbeOutcome,
    ) -> Self {
        Self {
            candidate,
            down,
            up,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeResume {
    Clean,
    NeedsResume,
}

/// Parent hot-start hold and resume status carried across strong-branching probes.
pub(crate) struct ProbeSession {
    pub hold: Option<lp_node::NodeHold>,
    pub resume: ProbeResume,
}

impl ProbeSession {
    pub(crate) fn capture(lp: &mut lp_node::NodeLp) -> Self {
        Self {
            hold: Some(lp.hold()),
            resume: ProbeResume::Clean,
        }
    }
}

pub(crate) fn scale_nonzero(base: u32, ppm: u64) -> u32 {
    if base == 0 {
        return 0;
    }
    let scaled =
        (u64::from(base).saturating_mul(ppm) + (metrics::PPM_SCALE / 2)) / metrics::PPM_SCALE;

    u32::try_from(scaled.max(1)).unwrap_or(u32::MAX)
}

pub(crate) fn update_best(
    best: &mut Option<(
        branch::BranchCandidate,
        f64,
        Option<number::Rational>,
        Option<number::Rational>,
    )>,
    cand: branch::BranchCandidate,
    score: f64,
    down_bound: Option<number::Rational>,
    up_bound: Option<number::Rational>,
) {
    let replace = match best {
        None => true,
        Some((best_cand, best_score, _, _)) => match score.total_cmp(best_score) {
            Ordering::Greater => true,
            Ordering::Equal => cand.column < best_cand.column,
            Ordering::Less => false,
        },
    };
    if replace {
        *best = Some((cand, score, down_bound, up_bound));
    }
}

pub(crate) enum ProbeSink<'a> {
    Table(&'a mut pseudocost::PseudocostTable),
    Delta {
        base: &'a pseudocost::PseudocostTable,
        delta: &'a mut pseudocost::PseudocostDelta,
    },
}

impl ProbeSink<'_> {
    fn base(&self) -> &pseudocost::PseudocostTable {
        match self {
            Self::Table(table) => table,
            Self::Delta { base, .. } => base,
        }
    }

    fn record_conflict_bumps(&mut self, columns: &[column::Id]) {
        if columns.is_empty() {
            return;
        }
        match self {
            Self::Table(table) => {
                table.step_conflict_decay();
                for &col in columns {
                    table.bump_conflict(col, 1.0);
                }
            }
            Self::Delta { delta, .. } => {
                for &col in columns {
                    delta.conflict_bumps.push((col, 1.0));
                }
            }
        }
    }

    fn record_closure(&mut self, col: column::Id) {
        match self {
            Self::Table(table) => table.record_closure(col),
            Self::Delta { delta, .. } => delta.closures.push(col),
        }
    }

    fn record_inference(&mut self, col: column::Id, count: f64) {
        match self {
            Self::Table(table) => table.record_inference(col, count),
            Self::Delta { delta, .. } => delta.inferences.push((col, count)),
        }
    }

    fn observe(
        &mut self,
        col: column::Id,
        dir: pseudocost::BranchDirection,
        distance: f64,
        gain: f64,
    ) {
        match self {
            Self::Table(table) => table.observe(col, dir, distance, gain),
            Self::Delta { delta, .. } => {
                if distance > 0.0 && distance.is_finite() && gain.is_finite() {
                    let per = gain.max(0.0) / distance;
                    if per.is_finite() {
                        delta
                            .observations
                            .push(pseudocost::PseudocostObservation::new(col, dir, per));
                    }
                }
            }
        }
    }
}

pub(crate) fn reduce_with_sink(
    ordered: &[(branch::BranchCandidate, f64)],
    results: &[ProbeBatchResult],
    parent_obj: f64,
    mut sink: ProbeSink<'_>,
) -> (
    Option<branch::BranchChoice>,
    Option<branch::BranchCandidate>,
) {
    if ordered.is_empty() {
        return (None, None);
    }
    let mut fixes: Vec<branch::BoundFix> = Vec::new();
    let mut best: Option<(
        branch::BranchCandidate,
        f64,
        Option<number::Rational>,
        Option<number::Rational>,
    )> = None;

    for (cand, est_score) in ordered {
        if let Some(res) = results.iter().find(|r| r.candidate.column == cand.column) {
            let d_closed = res.down.is_closed();
            let u_closed = res.up.is_closed();

            if let SideProbeOutcome::Closed {
                learned_columns, ..
            } = &res.down
            {
                sink.record_conflict_bumps(learned_columns);
            }
            if let SideProbeOutcome::Closed {
                learned_columns, ..
            } = &res.up
            {
                sink.record_conflict_bumps(learned_columns);
            }

            if d_closed && u_closed {
                sink.record_closure(cand.column);
                return (Some(branch::BranchChoice::Prune), Some(*cand));
            }
            if d_closed {
                sink.record_closure(cand.column);
                sink.record_inference(cand.column, 1.0);
                if let Some(next_lo) = cand.below.checked_add(1) {
                    fixes.push(branch::BoundFix {
                        column: cand.column,
                        side: domain::Side::Lower,
                        value: next_lo,
                    });
                }
                continue;
            }
            if u_closed {
                sink.record_closure(cand.column);
                sink.record_inference(cand.column, 1.0);
                fixes.push(branch::BoundFix {
                    column: cand.column,
                    side: domain::Side::Upper,
                    value: cand.below,
                });
                continue;
            }

            let gain_down = match &res.down {
                SideProbeOutcome::Solved { objective, .. } => {
                    let g = (*objective - parent_obj).max(0.0);
                    sink.observe(
                        cand.column,
                        pseudocost::BranchDirection::Down,
                        cand.dist_down,
                        g,
                    );
                    g
                }
                _ => sink.base().estimate(
                    cand.column,
                    pseudocost::BranchDirection::Down,
                    cand.dist_down,
                ),
            };
            let gain_up = match &res.up {
                SideProbeOutcome::Solved { objective, .. } => {
                    let g = (*objective - parent_obj).max(0.0);
                    sink.observe(
                        cand.column,
                        pseudocost::BranchDirection::Up,
                        cand.dist_up,
                        g,
                    );
                    g
                }
                _ => {
                    sink.base()
                        .estimate(cand.column, pseudocost::BranchDirection::Up, cand.dist_up)
                }
            };

            let probed_score = pseudocost::PseudocostTable::product_score(gain_down, gain_up);
            let db = res.down.exact_bound();
            let ub = res.up.exact_bound();
            update_best(&mut best, *cand, probed_score, db, ub);
        } else {
            update_best(&mut best, *cand, *est_score, None, None);
        }
    }

    if !fixes.is_empty() {
        return (Some(branch::BranchChoice::Fix(fixes)), None);
    }

    (
        best.map(
            |(candidate, _, down_bound, up_bound)| branch::BranchChoice::Branch {
                candidate,
                down_bound,
                up_bound,
            },
        ),
        None,
    )
}
