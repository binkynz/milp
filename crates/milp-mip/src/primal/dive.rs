//! Five-strategy LP-guided diving ([`DivingDriver`]) and multi-pass post-root sprint
//! orchestration ([`crate::primal::sprint::RootSprint`]).
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{basis, node as lp_node, propagation, solver, structure};

use crate::config::{self, types};
use crate::node::{self, branch, candidate, pseudocost};
use crate::primal::{self, sprint};

const RAY_EPS: f64 = 1e-6;
pub(crate) const ROUND_PROP_BACKTRACKS: usize = 10;

/// The eight LP-guided variable-selection and rounding-direction diving strategies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiveStrategy {
    /// Dive on the integer variable closest to integrality.
    Fractional,
    /// Dive toward fewer structural locks (tie-broken by objective cost).
    Coefficient,
    /// Normalize fractionality by column degree `min_frac / (degree + 1)`.
    VectorLength,
    /// Ray linesearch from root LP point toward current iterate.
    Linesearch,
    /// Follow incumbent values when present, or cheapest pseudocost direction otherwise.
    Guided,
    /// Prefer variables aligned with reduced-cost tightening and minimal slack bound room.
    BasisRoom,
    /// Prioritize high-conflict and high-inference variables from node history.
    Conflict,
    /// Dive toward the side minimizing expected pseudocost objective degradation.
    Pseudocost,
}

impl DiveStrategy {
    /// Total number of diving strategies.
    pub const COUNT: usize = 8;

    /// All eight strategies in canonical rotation order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Fractional,
        Self::Coefficient,
        Self::VectorLength,
        Self::Linesearch,
        Self::Guided,
        Self::BasisRoom,
        Self::Conflict,
        Self::Pseudocost,
    ];

    /// Dense zero-based index (`0..8`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fractional => 0,
            Self::Coefficient => 1,
            Self::VectorLength => 2,
            Self::Linesearch => 3,
            Self::Guided => 4,
            Self::BasisRoom => 5,
            Self::Conflict => 6,
            Self::Pseudocost => 7,
        }
    }
}

/// Target problem, structure, strategy, and bounds inside [`DiveRequest`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DiveTarget<'a> {
    /// Active working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Selected diving strategy.
    pub strategy: DiveStrategy,
    /// Active column bounds at dive start.
    pub bounds: &'a [domain::Bounds],
}

/// Optional primal and pseudocost guidance vectors inside [`DiveRequest`].
#[non_exhaustive]
#[derive(Clone, Copy, Default)]
pub struct DiveHints<'a> {
    /// Optional root LP primal values for `Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional incumbent integer values for `Guided`.
    pub incumbent_values: Option<&'a [i64]>,
    /// Optional pseudocost table for `Guided`.
    pub pseudocosts: Option<&'a pseudocost::PseudocostTable>,
    /// Optional integer LP cutoff.
    pub cutoff: Option<i64>,
}

/// Diving configuration and cancellation control inside [`DiveRequest`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DiveControl<'a> {
    /// Diving configuration parameters.
    pub config: &'a config::DiveConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

/// Request bundle for [`DivingDriver::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DiveRequest<'a> {
    /// Problem, structure, active level, strategy, and bounds.
    pub target: DiveTarget<'a>,
    /// Optional root point, incumbent values, pseudocosts, and cutoff.
    pub hints: DiveHints<'a>,
    /// Configuration parameters and cooperative cancellation token.
    pub control: DiveControl<'a>,
}

impl<'a> DiveRequest<'a> {
    /// Creates a [`DiveRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        strategy: DiveStrategy,
        bounds: &'a [domain::Bounds],
        config: &'a config::DiveConfig,
    ) -> Self {
        Self {
            target: DiveTarget {
                problem,
                structure,
                active_level,
                strategy,
                bounds,
            },
            hints: DiveHints {
                root_point: None,
                incumbent_values: None,
                pseudocosts: None,
                cutoff: None,
            },
            control: DiveControl {
                config,
                cancel: None,
            },
        }
    }

    /// Attaches optional root LP values, incumbent values, and pseudocosts.
    #[must_use]
    pub const fn with_guidance(
        mut self,
        root_point: Option<&'a [f64]>,
        incumbent_values: Option<&'a [i64]>,
        pseudocosts: Option<&'a pseudocost::PseudocostTable>,
    ) -> Self {
        self.hints.root_point = root_point;
        self.hints.incumbent_values = incumbent_values;
        self.hints.pseudocosts = pseudocosts;
        self
    }

    /// Attaches an optional cutoff and cancellation token.
    #[must_use]
    pub const fn with_cutoff_and_cancel(
        mut self,
        cutoff: Option<i64>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.hints.cutoff = cutoff;
        self.control.cancel = cancel;
        self
    }
}

/// Outcome of an LP-guided dive, root sprint, or feasibility pump invocation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiveOutcome {
    /// Produced an integral candidate ready for [`candidate::CandidateEvaluator`].
    Candidate(candidate::CandidatePoint),
    /// Exhausted frame or backtracks without finding a feasible integral assignment.
    NoPoint,
    /// Halted promptly on cooperative cancellation.
    Cancelled,
}

/// Five-strategy LP-guided diving driver with reversible backtracking and propagation tail
/// completion.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DivingDriver;

impl DivingDriver {
    /// Creates a [`DivingDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes an LP-guided dive from `lp`'s current iterate, restoring `lp` via `mark` / `undo`
    /// and `parent_basis` before returning.
    pub fn run(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        parent_basis: Option<&basis::BasisSnapshot>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let lp_mark = lp.mark();
        if lp.iterate().is_none() {
            if let Some(snap) = parent_basis {
                let _ = lp.load_basis_or_adapt(snap);
            }
            let mut warm_req = lp_node::NodeSolveRequest::default();
            warm_req.pivot_limit = solver::PivotLimit::new(
                req.control
                    .config
                    .pass
                    .pivots
                    .get()
                    .saturating_mul(16)
                    .max(2_048),
            );
            warm_req.cutoff = req.hints.cutoff;
            warm_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;
            if !matches!(
                lp.solve_with_cancel(warm_req, frame.clock_mut(), req.control.cancel),
                Ok(lp_node::NodeOutcome::Optimal { .. })
            ) {
                let _ = lp.undo(lp_mark);
                if let Some(snap) = parent_basis {
                    let _ = lp.load_basis_or_adapt(snap);
                }
                return DiveOutcome::NoPoint;
            }
        }
        let outcome = self.run_inner(req, lp, frame);
        let _ = lp.undo(lp_mark);
        if let Some(snap) = parent_basis {
            let _ = lp.load_basis_or_adapt(snap);
        }

        outcome
    }

    fn run_inner(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let mut active_boxes = primal::active_bounds_vec(req.target.problem, req.target.bounds);
        let costs = primal::level_costs(req.target.problem, req.target.active_level);
        let degrees = primal::column_degrees(req.target.problem);

        let no_inc_boost =
            req.hints.incumbent_values.is_none() && req.control.config.lp_free.rapid.is_on();
        let max_backtracks = if no_inc_boost { 8_usize } else { 4_usize };
        let mut backtracks = 0_usize;
        let mut batch_cap = req
            .control
            .config
            .pass
            .cadence
            .batch
            .cap_for_columns(req.target.problem.columns().len());
        let mut prop = primal::propagator_with_structure(
            req.target.problem,
            req.target.structure,
            &active_boxes,
        );

        loop {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.control.cancel) {
                if let Some(pt) = tail_complete(
                    req.target.problem,
                    req.target.structure,
                    &active_boxes,
                    lp,
                    frame,
                ) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return if clock::CancelToken::flag_cancelled(req.control.cancel) {
                    DiveOutcome::Cancelled
                } else {
                    DiveOutcome::NoPoint
                };
            }

            let (primals, frac_basic) = {
                let Some(iter) = lp.iterate() else {
                    return DiveOutcome::NoPoint;
                };
                let primals = iter.col_values();
                let frac_basic: Option<Vec<(column::Id, bool)>> = if req.target.strategy
                    == DiveStrategy::BasisRoom
                {
                    Some(
                        req.target
                            .problem
                            .columns()
                            .iter()
                            .filter_map(|(id, col)| {
                                if col.integrality() != column::Integrality::Integer
                                    || active_boxes
                                        .get(id.slot())
                                        .copied()
                                        .is_none_or(domain::Bounds::is_fixed)
                                {
                                    return None;
                                }
                                let v = primals.get(id.slot()).copied().unwrap_or(0.0);
                                if !v.is_finite() || (v - v.round()).abs() <= node::INTEGRALITY_EPS
                                {
                                    return None;
                                }
                                Some((
                                    id,
                                    iter.col_status(id) == Some(basis::VarBasisStatus::Basic),
                                ))
                            })
                            .collect(),
                    )
                } else {
                    None
                };
                (primals, frac_basic)
            };
            let basis_hint: Option<Vec<(column::Id, bool, f64)>> = frac_basic.map(|entries| {
                if let Some(tab) = lp.tableau() {
                    entries
                        .into_iter()
                        .map(|(id, is_basic)| (id, is_basic, tab.reduced_cost(id).unwrap_or(0.0)))
                        .collect()
                } else {
                    entries
                        .into_iter()
                        .map(|(id, is_basic)| (id, is_basic, 0.0))
                        .collect()
                }
            });
            let picks = pick_dive_candidates(
                req,
                &active_boxes,
                &primals,
                &costs,
                &degrees,
                basis_hint.as_deref(),
            );

            if picks.is_empty() {
                let int_vals: Vec<i64> = req
                    .target
                    .problem
                    .columns()
                    .iter()
                    .map(|(id, col)| {
                        if col.integrality() == column::Integrality::Integer {
                            let v = primals.get(id.slot()).copied().unwrap_or(0.0);
                            let b = active_boxes
                                .get(id.slot())
                                .copied()
                                .unwrap_or(domain::Bounds::ZERO);
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0
                        }
                    })
                    .collect();
                return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                    point::Point::new(int_vals),
                ));
            }

            let mut step_advanced = false;
            loop {
                if frame.is_expired() || clock::CancelToken::flag_cancelled(req.control.cancel) {
                    break;
                }
                let step_mark = lp.mark();
                let prop_mark = prop.mark();
                let saved_boxes = active_boxes.clone();
                let batch_size =
                    if req.hints.incumbent_values.is_none() && picks.len() > 16 && batch_cap > 1 {
                        (picks.len() / 8).clamp(1, batch_cap)
                    } else {
                        1
                    };

                let mut tighten_ok = true;
                for &(col, dir, below) in picks.iter().take(batch_size) {
                    let (side, val) = match dir {
                        pseudocost::BranchDirection::Down => (domain::Side::Upper, below),
                        pseudocost::BranchDirection::Up => match below.checked_add(1) {
                            Some(v) => (domain::Side::Lower, v),
                            None => {
                                tighten_ok = false;
                                break;
                            }
                        },
                    };
                    if !tighten_box(&mut active_boxes, col, side, val)
                        || matches!(
                            lp.tighten(col, side, val),
                            Err(_) | Ok(solver::Tightened::Empty)
                        )
                        || prop.tighten(col, side, val)
                            == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                        break;
                    }
                }

                if tighten_ok {
                    if prop.propagate(4_096, frame.clock_mut())
                        == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                    } else {
                        sync_prop_into_lp(req.target.problem, &prop, &mut active_boxes, lp);
                    }
                }

                if tighten_ok {
                    let mut lp_req = lp_node::NodeSolveRequest::default();
                    lp_req.pivot_limit =
                        solver::PivotLimit::new(req.control.config.pass.pivots.get().max(512));
                    lp_req.cutoff = req.hints.cutoff;
                    lp_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;

                    match lp.solve_with_cancel(lp_req, frame.clock_mut(), req.control.cancel) {
                        Ok(lp_node::NodeOutcome::Optimal { .. }) => {
                            step_advanced = true;
                            break;
                        }
                        Ok(lp_node::NodeOutcome::Unsolved { .. }) => {
                            if let Some(pt) = tail_complete(
                                req.target.problem,
                                req.target.structure,
                                &active_boxes,
                                lp,
                                frame,
                            ) {
                                return DiveOutcome::Candidate(
                                    candidate::CandidatePoint::ReducedIntegral(pt),
                                );
                            }
                        }
                        _ => {}
                    }
                }

                // Dead end: undo and shrink batch first before spending alternate-side backtracks.
                let _ = lp.undo(step_mark);
                prop.undo(prop_mark);
                active_boxes = saved_boxes;
                if batch_size > 1 {
                    batch_cap = (batch_cap / 2).max(1);
                    continue;
                }
                break;
            }
            if step_advanced {
                continue;
            }
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.control.cancel) {
                continue;
            }
            if backtracks >= max_backtracks {
                if let Some(pt) = tail_complete(
                    req.target.problem,
                    req.target.structure,
                    &active_boxes,
                    lp,
                    frame,
                ) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return DiveOutcome::NoPoint;
            }
            backtracks = backtracks.saturating_add(1);

            if let Some(&(col, dir, below)) = picks.first() {
                let (alt_side, alt_val) = match dir {
                    pseudocost::BranchDirection::Down => match below.checked_add(1) {
                        Some(v) => (domain::Side::Lower, v),
                        None => return DiveOutcome::NoPoint,
                    },
                    pseudocost::BranchDirection::Up => (domain::Side::Upper, below),
                };
                if !tighten_box(&mut active_boxes, col, alt_side, alt_val)
                    || matches!(
                        lp.tighten(col, alt_side, alt_val),
                        Err(_) | Ok(solver::Tightened::Empty)
                    )
                    || prop.tighten(col, alt_side, alt_val)
                        == propagation::activity::PropagationVerdict::Empty
                {
                    return DiveOutcome::NoPoint;
                }
                let mut lp_req = lp_node::NodeSolveRequest::default();
                lp_req.pivot_limit =
                    solver::PivotLimit::new(req.control.config.pass.pivots.get().max(512));
                lp_req.cutoff = req.hints.cutoff;
                let alt_res = lp.solve_with_cancel(lp_req, frame.clock_mut(), req.control.cancel);
                if !matches!(alt_res, Ok(lp_node::NodeOutcome::Optimal { .. })) {
                    if let Some(pt) = tail_complete(
                        req.target.problem,
                        req.target.structure,
                        &active_boxes,
                        lp,
                        frame,
                    ) {
                        return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                            pt,
                        ));
                    }
                    return DiveOutcome::NoPoint;
                }
            } else {
                return DiveOutcome::NoPoint;
            }
        }
    }
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn pick_dive_candidates(
    req: &DiveRequest<'_>,
    boxes: &[domain::Bounds],
    primals: &[f64],
    costs: &[i64],
    degrees: &[u32],
    basis_hint: Option<&[(column::Id, bool, f64)]>,
) -> Vec<(column::Id, pseudocost::BranchDirection, i64)> {
    let mut scored: Vec<(f64, u32, f64, column::Id, pseudocost::BranchDirection, i64)> = Vec::new();
    for (col_id, col_def) in req.target.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        let v = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if !v.is_finite() || (v - v.round()).abs() <= node::INTEGRALITY_EPS {
            continue;
        }
        let Some(cand) = branch::BranchCandidate::from_lp(col_id, b, v) else {
            continue;
        };
        let d_down = cand.dist_down;
        let d_up = cand.dist_up;
        let closer_dir = if d_down <= d_up {
            pseudocost::BranchDirection::Down
        } else {
            pseudocost::BranchDirection::Up
        };
        let min_frac = d_down.min(d_up);

        let (dir, primary, sec_u32, tert) = match req.target.strategy {
            DiveStrategy::Fractional => (closer_dir, normalize_zero(min_frac), 0, 0.0),
            DiveStrategy::Coefficient => {
                let lc = req
                    .target
                    .structure
                    .locks
                    .counts(col_id, req.target.active_level, None);
                let cost = costs
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(0)
                    .to_f64()
                    .unwrap_or(0.0);
                let dir = if lc.down < lc.up {
                    pseudocost::BranchDirection::Down
                } else if lc.up < lc.down {
                    pseudocost::BranchDirection::Up
                } else if cost > 0.0 {
                    pseudocost::BranchDirection::Down
                } else if cost < 0.0 {
                    pseudocost::BranchDirection::Up
                } else {
                    closer_dir
                };
                let locks_used = match dir {
                    pseudocost::BranchDirection::Down => lc.down,
                    pseudocost::BranchDirection::Up => lc.up,
                };
                let worse = match dir {
                    pseudocost::BranchDirection::Down => -cost * d_down,
                    pseudocost::BranchDirection::Up => cost * d_up,
                };
                (
                    dir,
                    normalize_zero(worse),
                    locks_used,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::VectorLength => {
                let deg = f64::from(degrees.get(col_id.slot()).copied().unwrap_or(0));
                let score = min_frac / (deg + 1.0);
                (
                    closer_dir,
                    normalize_zero(score),
                    0,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::Linesearch => {
                if let Some(root_p) = req.hints.root_point
                    && let Some(&r_val) = root_p.get(col_id.slot())
                {
                    let diff = v - r_val;
                    if diff.abs() > RAY_EPS {
                        if diff > 0.0 {
                            (
                                pseudocost::BranchDirection::Up,
                                normalize_zero(d_up / diff),
                                0,
                                0.0,
                            )
                        } else {
                            (
                                pseudocost::BranchDirection::Down,
                                normalize_zero(d_down / (-diff)),
                                0,
                                0.0,
                            )
                        }
                    } else {
                        continue;
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
            DiveStrategy::Guided => {
                if let Some(inc) = req.hints.incumbent_values
                    && let Some(&target) = inc.get(col_id.slot())
                {
                    let dir = if target <= cand.below {
                        pseudocost::BranchDirection::Down
                    } else {
                        pseudocost::BranchDirection::Up
                    };
                    let gap = (v - target.to_f64().unwrap_or(0.0)).abs();
                    let dist = match dir {
                        pseudocost::BranchDirection::Down => d_down,
                        pseudocost::BranchDirection::Up => d_up,
                    };
                    (dir, normalize_zero(gap), 0, normalize_zero(dist))
                } else if let Some(pc) = req.hints.pseudocosts {
                    let ed = pc.estimate(col_id, pseudocost::BranchDirection::Down, d_down);
                    let eu = pc.estimate(col_id, pseudocost::BranchDirection::Up, d_up);
                    if ed <= eu {
                        (
                            pseudocost::BranchDirection::Down,
                            normalize_zero(ed),
                            0,
                            normalize_zero(min_frac),
                        )
                    } else {
                        (
                            pseudocost::BranchDirection::Up,
                            normalize_zero(eu),
                            0,
                            normalize_zero(min_frac),
                        )
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
            DiveStrategy::BasisRoom => {
                let (is_basic, rc) = basis_hint
                    .and_then(|entries| {
                        entries
                            .binary_search_by_key(&col_id, |&(c, _, _)| c)
                            .ok()
                            .and_then(|idx| entries.get(idx).copied())
                    })
                    .map_or((false, 0.0), |(_, b_flag, rc_v)| {
                        (b_flag, if rc_v.is_finite() { rc_v } else { 0.0 })
                    });
                let (dir, move_dist, rc_pen) = if rc > RAY_EPS {
                    (pseudocost::BranchDirection::Down, d_down, rc * d_down)
                } else if rc < -RAY_EPS {
                    (pseudocost::BranchDirection::Up, d_up, (-rc) * d_up)
                } else {
                    (closer_dir, min_frac, 0.0)
                };
                let span = b
                    .upper()
                    .saturating_sub(b.lower())
                    .max(1)
                    .to_f64()
                    .unwrap_or(1.0);
                let room_ratio = move_dist / span;
                let basic_tier = u32::from(!is_basic);
                (
                    dir,
                    normalize_zero(rc_pen + 1e-3 * room_ratio),
                    basic_tier,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::Conflict => {
                if let Some(pc) = req.hints.pseudocosts {
                    let h_score = pc.hybrid_score(
                        col_id,
                        0.0,
                        0.0,
                        d_down,
                        d_up,
                        types::HybridBranchMode::Always,
                    );
                    let lc =
                        req.target
                            .structure
                            .locks
                            .counts(col_id, req.target.active_level, None);
                    let dir = if lc.down < lc.up {
                        pseudocost::BranchDirection::Down
                    } else if lc.up < lc.down {
                        pseudocost::BranchDirection::Up
                    } else {
                        closer_dir
                    };
                    (dir, normalize_zero(-h_score), 0, normalize_zero(min_frac))
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
            DiveStrategy::Pseudocost => {
                if let Some(pc) = req.hints.pseudocosts {
                    let ed = pc.estimate(col_id, pseudocost::BranchDirection::Down, d_down);
                    let eu = pc.estimate(col_id, pseudocost::BranchDirection::Up, d_up);
                    let (dir, best_est, alt_est) = if ed <= eu {
                        (pseudocost::BranchDirection::Down, ed, eu)
                    } else {
                        (pseudocost::BranchDirection::Up, eu, ed)
                    };
                    let ratio = best_est / (1.0 + alt_est);
                    (dir, normalize_zero(ratio), 0, normalize_zero(min_frac))
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
        };

        scored.push((primary, sec_u32, tert, col_id, dir, cand.below));
    }

    if scored.is_empty() && req.target.strategy != DiveStrategy::Fractional {
        let fallback_req = DiveRequest {
            target: DiveTarget {
                strategy: DiveStrategy::Fractional,
                ..req.target
            },
            ..*req
        };
        return pick_dive_candidates(&fallback_req, boxes, primals, costs, degrees, None);
    }

    scored.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    scored
        .into_iter()
        .map(|(_, _, _, col, dir, below)| (col, dir, below))
        .collect()
}

fn tighten_box(
    boxes: &mut [domain::Bounds],
    col: column::Id,
    side: domain::Side,
    value: i64,
) -> bool {
    let Some(cur) = boxes.get_mut(col.slot()) else {
        return false;
    };
    let (lo, hi) = match side {
        domain::Side::Lower => (cur.lower().max(value), cur.upper()),
        domain::Side::Upper => (cur.lower(), cur.upper().min(value)),
    };
    if lo > hi {
        return false;
    }
    if let Ok(next) = domain::Bounds::new(lo, hi) {
        *cur = next;
        true
    } else {
        false
    }
}

fn sync_prop_into_lp(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    boxes: &mut [domain::Bounds],
    lp: &mut lp_node::NodeLp,
) {
    for (col_id, _) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            continue;
        };
        let Some(cur) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if let domain::Endpoint::Finite(lo) = lo_ep
            && lo > cur.lower()
            && tighten_box(boxes, col_id, domain::Side::Lower, lo)
        {
            let _ = lp.tighten(col_id, domain::Side::Lower, lo);
        }
        if let domain::Endpoint::Finite(hi) = hi_ep
            && hi < cur.upper()
            && tighten_box(boxes, col_id, domain::Side::Upper, hi)
        {
            let _ = lp.tighten(col_id, domain::Side::Upper, hi);
        }
    }
}

fn tail_complete(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    boxes: &[domain::Bounds],
    lp: &lp_node::NodeLp,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<point::Point> {
    let lp_vals = lp.iterate().map(|it| it.col_values()).unwrap_or_default();
    let vals = sprint::round_with_propagation(problem, structure_store, boxes, &lp_vals, frame);
    if primal::count_pure_int_violations(problem, &vals) == 0 {
        Some(point::Point::new(vals))
    } else {
        None
    }
}
