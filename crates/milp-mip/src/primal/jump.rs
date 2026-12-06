//! LP-free weighted-violation walk heuristics: [`FeasibilityJump`], [`CutoffJump`], and
//! [`Breakout`] local repair.
//!
//! # References
//!
//! - Bo Luteberget, Giorgio Sartor (2023). Feasibility jump: An LP-free Lagrangian MIP heuristic.
//!   Mathematical Programming Computation 15(2):365-388.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_core::{clock, domain};

use crate::node::candidate;
use crate::primal::{self, jump_walk, row_eval};

const BREAKOUT_MAX_IDLE: u32 = 16;

/// Walk focus mode for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WalkFocus {
    /// Sample uniformly from columns with positive score.
    Uniform,
    /// Bias sampling toward variables appearing in violated rows.
    #[default]
    ViolatedRow,
}

/// Parameters controlling [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpConfig {
    /// Number of candidate variables sampled per step (default `35`).
    pub sample: u32,
    /// Maximum work units spent without a 10% weighted-penalty reduction (default `64_000`).
    pub idle_limit: u64,
    /// Row weight threshold triggering halving (default `1 << 20`).
    pub weight_cap: u64,
    /// Sampling focus mode.
    pub focus: WalkFocus,
    /// Constraint-row projection mode.
    pub row_mode: primal::JumpRowMode,
}

impl Default for JumpConfig {
    fn default() -> Self {
        Self {
            sample: 35,
            idle_limit: 64_000,
            weight_cap: primal::JUMP_DEFAULT_WEIGHT_CAP,
            focus: WalkFocus::ViolatedRow,
            row_mode: primal::JumpRowMode::WidenedContinuous,
        }
    }
}

impl JumpConfig {
    /// Creates default [`JumpConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Request parameters for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct JumpRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional linear objective cutoff `c^T x <= target_linear`.
    pub cutoff_linear: Option<i128>,
    /// Jump configuration parameters.
    pub config: JumpConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> JumpRequest<'a> {
    /// Creates a feasibility-jump request.
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
        config: JumpConfig,
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
            cutoff_linear: None,
            config,
            cancel: None,
        }
    }

    /// Attaches an optional objective cutoff `c^T x <= target_linear`.
    #[must_use]
    pub const fn with_cutoff(mut self, target_linear: i128) -> Self {
        self.cutoff_linear = Some(target_linear);
        self
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// LP-free weighted-violation random-walk feasibility heuristic (Luteberget & Sartor 2023).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeasibilityJump;

impl FeasibilityJump {
    /// Creates a [`FeasibilityJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs weighted-violation local search from `req` using deterministic `rng`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        jump_walk::run_jump_walk(req, rng, frame)
    }
}

/// Objective-bounded feasibility jump targeting `c^T x <= target_linear` for incumbent polishing.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutoffJump;

impl CutoffJump {
    /// Creates a [`CutoffJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs cutoff-constrained local search from `req`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        jump_walk::run_jump_walk(req, rng, frame)
    }
}

/// Request parameters for [`Breakout::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct BreakoutRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> BreakoutRequest<'a> {
    /// Creates a [`BreakoutRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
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

/// Weighted-violation breakout repair heuristic with greedy cover/gate opener selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakout;

impl Breakout {
    /// Creates a [`Breakout`] repair driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Attempts weighted-violation repair with up to `BREAKOUT_MAX_IDLE` non-improving rounds
    /// and a closing cost-reducing pass once zero violations are reached.
    pub fn run(
        &self,
        req: &BreakoutRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        let problem = req.problem;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let seed_values = req.seed_values;
        let cancel = req.cancel;
        let base_boxes = primal::active_bounds_vec(problem, bounds);
        let costs = primal::level_costs(problem, active_level);
        let mut values: Vec<i64> = base_boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                seed_values
                    .get(i)
                    .copied()
                    .unwrap_or(0)
                    .clamp(b.lower(), b.upper())
            })
            .collect();

        // Maintain incremental row activities and column-to-row adjacency for O(degree) move eval.
        let mut inc_rows = row_eval::IncrementalRows::new(problem, &values, None);
        frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz().max(1));
        let mut best_viols = inc_rows.viol_count();
        let mut best_values = values.clone();
        let mut best_penalty: u128 = inc_rows.penalty();
        let mut idle_rounds = 0_u32;

        while !frame.is_expired() && !clock::CancelToken::flag_cancelled(cancel) {
            if best_viols == 0 {
                // Closing pass: try improving objective without introducing row violations.
                for (col_id, col_def) in problem.columns().iter() {
                    if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                        break;
                    }
                    if col_def.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    let cur = best_values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let step_target = if cost > 0 { b.lower() } else { b.upper() };
                    if step_target != cur {
                        let (new_viols, _, deg) =
                            inc_rows.eval_move(col_id.slot(), cur, step_target);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if new_viols == 0 {
                            inc_rows.apply_move(&mut best_values, col_id.slot(), step_target);
                        }
                    } else {
                        frame.record(clock::CounterFamily::Polish, 1);
                    }
                }
                return primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(point::Point::new(best_values)),
                );
            }

            let mut improved_round = false;
            for r_idx in 0..problem.rows().len() {
                if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                    break;
                }
                let Some(r_id) = u32::try_from(r_idx).ok().map(row::Id::new) else {
                    continue;
                };
                let Some(row_def) = problem.rows().get(r_id) else {
                    continue;
                };
                if inc_rows.row_violation_at(r_idx) == 0 {
                    continue;
                }
                let r_act = inc_rows.activity_at(r_idx);
                let r_lo = inc_rows.lower_at(r_idx).unwrap_or(i128::MIN);
                for &(col_id, coeff) in row_def.terms() {
                    if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                        break;
                    }
                    if coeff == 0 {
                        continue;
                    }
                    let Some(col_def) = problem.columns().get(col_id) else {
                        continue;
                    };
                    if col_def.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    if b.is_fixed() {
                        continue;
                    }
                    let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let step = if r_act < r_lo {
                        if coeff > 0 { 1 } else { -1 }
                    } else if coeff > 0 {
                        -1
                    } else {
                        1
                    };
                    let cand_val = cur.saturating_add(step).clamp(b.lower(), b.upper());
                    if cand_val == cur {
                        continue;
                    }
                    let before_p = inc_rows.penalty();
                    let (new_viols, after_p, deg) =
                        inc_rows.eval_move(col_id.slot(), cur, cand_val);
                    frame.record(clock::CounterFamily::Polish, deg.max(1));
                    if after_p < before_p {
                        inc_rows.apply_move(&mut values, col_id.slot(), cand_val);
                        improved_round = true;
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            best_values = values.clone();
                        }
                    }
                }
            }
            if !improved_round {
                let bump_cost = inc_rows.bump_violated_weights(primal::JUMP_DEFAULT_WEIGHT_CAP);
                frame.record(clock::CounterFamily::Scan, bump_cost.max(1));
            }

            let cur_p = inc_rows.penalty();
            if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
                best_penalty = cur_p;
                idle_rounds = 0;
            } else {
                idle_rounds = idle_rounds.saturating_add(1);
            }
            if idle_rounds >= BREAKOUT_MAX_IDLE {
                break;
            }
            if !improved_round {
                let _ = rng.next_u64();
            }
        }

        if clock::CancelToken::flag_cancelled(cancel) {
            return primal::LpFreeOutcome::Cancelled;
        }
        if best_viols == 0 {
            primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(best_values),
            ))
        } else {
            primal::LpFreeOutcome::NoPoint
        }
    }
}
