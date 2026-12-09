//! Root-sprint portfolio cycling shift-and-propagate, LP diving, and feasibility jump.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::{clock, domain};
use milp_lp::{basis, node as lp_node, propagation, structure};

use crate::config;
use crate::primal::{self, dive, jump, shift};

/// Individual pass executed inside [`RootSprint`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootSprintPass {
    /// LP-free multi-start shift-and-propagate constructive pass.
    ShiftPropagate,
    /// LP-guided diving pass.
    Diving,
    /// LP-free feasibility jump walk pass.
    FeasibilityJump,
}

/// Outcome reported for a single sub-pass executed inside [`RootSprint`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassOutcome {
    /// Sub-pass produced a verified integral candidate.
    Candidate,
    /// Sub-pass finished without producing an integral candidate.
    NoCandidate,
}

/// Request bundle for [`RootSprint::run`] and [`RootSprint::run_with_recorder`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RootSprintRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Solver configuration.
    pub config: &'a config::EngineConfig,
    /// Node LP raw work spent at sprint start.
    pub node_lp_raw: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RootSprintRequest<'a> {
    /// Creates a [`RootSprintRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        config: &'a config::EngineConfig,
        node_lp_raw: u64,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            config,
            node_lp_raw,
            cancel: None,
        }
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Root-sprint orchestrator cycling constructive, LP-guided diving, and jump passes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootSprint;

impl RootSprint {
    /// Creates a [`RootSprint`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes up to 4 sprint cycles metered directly on `clock`.
    pub fn run(
        &self,
        req: &RootSprintRequest<'_>,
        lp: &mut lp_node::NodeLp,
        clock: &mut clock::WorkClock,
        rng: &mut clock::DeterministicRng,
    ) -> dive::DiveOutcome {
        self.run_with_recorder(req, lp, clock, rng, |_, _, _| {})
    }

    /// Executes up to 4 sprint cycles metered on `clock`, invoking `on_pass(pass, spent, outcome)`
    /// after each sub-pass so callers can update heuristic portfolio statistics without coupling
    /// [`crate::primal`] to [`crate::schedule`].
    pub fn run_with_recorder(
        &self,
        req: &RootSprintRequest<'_>,
        lp: &mut lp_node::NodeLp,
        clock: &mut clock::WorkClock,
        rng: &mut clock::DeterministicRng,
        mut on_pass: impl FnMut(RootSprintPass, u64, PassOutcome),
    ) -> dive::DiveOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let cfg = req.config;
        let cancel = req.cancel;
        if cfg.search.dive.sprint.enabled.is_off() {
            return dive::DiveOutcome::NoPoint;
        }
        let budget = cfg
            .search
            .dive
            .sprint
            .work_factor
            .get()
            .saturating_mul(cfg.search.dive.sprint.base_work.get().max(req.node_lp_raw))
            .min(primal::ROOT_SPRINT_MAX_WORK);
        let stage_cap = (budget / 3).max(primal::ROOT_SPRINT_STAGE_MIN);
        let bounds = primal::active_bounds_vec(problem, &[]);
        let parent_basis = lp.save_basis(basis::WeightRetention::Keep);
        let relaxed = lp
            .iterate()
            .map_or_else(|| vec![0.0; problem.columns().len()], |it| it.col_values());

        let mut total_elapsed = 0_u64;
        for cycle in 0..4_u32 {
            if total_elapsed >= budget || clock::CancelToken::flag_cancelled(cancel) {
                break;
            }
            let room = budget.saturating_sub(total_elapsed).min(stage_cap);
            let before_cycle = total_elapsed;

            if cycle == 0 && cfg.search.dive.lp_free.rapid.is_on() {
                let mut frame = clock.push_frame(room);
                let sreq = shift::ShiftRequest::new(
                    problem,
                    structure_store,
                    active_level,
                    &bounds,
                    &relaxed,
                    cfg.search.dive.lp_free.rapid_starts,
                )
                .with_cancel(cancel);
                let out = shift::ShiftPropagate::new().run(&sreq, &mut frame);
                let used = frame.finish();
                let res = match out {
                    primal::LpFreeOutcome::Candidate(c) => dive::DiveOutcome::Candidate(c),
                    primal::LpFreeOutcome::Cancelled => dive::DiveOutcome::Cancelled,
                    primal::LpFreeOutcome::NoPoint => dive::DiveOutcome::NoPoint,
                };
                on_pass(
                    RootSprintPass::ShiftPropagate,
                    used,
                    if matches!(res, dive::DiveOutcome::Candidate(_)) {
                        PassOutcome::Candidate
                    } else {
                        PassOutcome::NoCandidate
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, dive::DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let strategy = match cycle % 4 {
                0 => dive::DiveStrategy::Coefficient,
                1 => dive::DiveStrategy::Fractional,
                2 => dive::DiveStrategy::VectorLength,
                _ => dive::DiveStrategy::Guided,
            };
            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 {
                let mut frame = clock.push_frame(rem);
                let dreq = dive::DiveRequest::new(
                    problem,
                    structure_store,
                    active_level,
                    strategy,
                    &bounds,
                    &cfg.search.dive,
                )
                .with_guidance(Some(&relaxed), None, None)
                .with_cutoff_and_cancel(None, cancel);
                let res = dive::DivingDriver::new().run(&dreq, lp, Some(&parent_basis), &mut frame);
                let used = frame.finish();
                on_pass(
                    RootSprintPass::Diving,
                    used,
                    if matches!(res, dive::DiveOutcome::Candidate(_)) {
                        PassOutcome::Candidate
                    } else {
                        PassOutcome::NoCandidate
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, dive::DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 && cfg.search.dive.lp_free.lp_jump.is_on() {
                let seed: Vec<i64> = bounds
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let v = relaxed.get(i).copied().unwrap_or(0.0);
                        if v.is_finite() {
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0_i64.clamp(b.lower(), b.upper())
                        }
                    })
                    .collect();
                let mut frame = clock.push_frame(rem);
                let jreq = jump::JumpRequest::new(
                    problem,
                    active_level,
                    &bounds,
                    &seed,
                    jump::JumpConfig::default(),
                )
                .with_cancel(cancel);
                let out = jump::FeasibilityJump::new().run(&jreq, rng, &mut frame);
                let used = frame.finish();
                let res = match out {
                    primal::LpFreeOutcome::Candidate(c) => dive::DiveOutcome::Candidate(c),
                    primal::LpFreeOutcome::Cancelled => dive::DiveOutcome::Cancelled,
                    primal::LpFreeOutcome::NoPoint => dive::DiveOutcome::NoPoint,
                };
                on_pass(
                    RootSprintPass::FeasibilityJump,
                    used,
                    if matches!(res, dive::DiveOutcome::Candidate(_)) {
                        PassOutcome::Candidate
                    } else {
                        PassOutcome::NoCandidate
                    },
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, dive::DiveOutcome::NoPoint) {
                    return res;
                }
            }

            if total_elapsed == before_cycle {
                break;
            }
        }

        dive::DiveOutcome::NoPoint
    }
}

pub(crate) fn round_with_propagation(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum ColumnPriority {
        Binary,
        General,
    }
    struct RoundingCand {
        priority: ColumnPriority,
        frac: f64,
        col: column::Id,
    }

    let mut prop = primal::propagator_with_structure(problem, structure_store, boxes);
    let mut order: Vec<RoundingCand> = problem
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .map(|(id, _)| {
            let b = boxes
                .get(id.slot())
                .copied()
                .unwrap_or(domain::Bounds::ZERO);
            let priority = if b.lower() >= 0 && b.upper() <= 1 {
                ColumnPriority::Binary
            } else {
                ColumnPriority::General
            };
            let v = lp_vals.get(id.slot()).copied().unwrap_or(0.0);
            let frac = if v.is_finite() {
                (v - v.round()).abs()
            } else {
                0.5
            };
            RoundingCand {
                priority,
                frac,
                col: id,
            }
        })
        .collect();
    order.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| a.frac.total_cmp(&b.frac))
            .then_with(|| a.col.cmp(&b.col))
    });

    let mut chosen_vals: Vec<i64> = boxes.iter().map(|b| b.lower()).collect();
    let mut backtracks = 0_usize;

    for cand in order {
        let col = cand.col;
        let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        let v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
        let nearest = if v.is_finite() {
            v.round().to_i64().unwrap_or(0).clamp(lo, hi)
        } else {
            0_i64.clamp(lo, hi)
        };
        if lo == hi || frame.is_expired() {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
            continue;
        }

        let mark = prop.mark();
        let ok = prop.tighten(col, domain::Side::Lower, nearest)
            != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col, domain::Side::Upper, nearest)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(2_048, frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if ok {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        } else {
            prop.undo(mark);
            if backtracks < dive::ROUND_PROP_BACKTRACKS {
                backtracks = backtracks.saturating_add(1);
                let alt = if nearest < hi {
                    nearest + 1
                } else {
                    nearest - 1
                }
                .clamp(lo, hi);
                let mark2 = prop.mark();
                let ok2 = prop.tighten(col, domain::Side::Lower, alt)
                    != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col, domain::Side::Upper, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(2_048, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if ok2 {
                    if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                        *slot = alt;
                    }
                    continue;
                }
                prop.undo(mark2);
            }
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        }
    }

    chosen_vals
}
