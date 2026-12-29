//! Primal simplex pricing scan, reduced-cost refinement, Phase-I violation cost helpers, and
//! sparse unbounded recession-ray hint extraction.

use milp_core::domain::BoundSide;
use milp_core::index::{BitSet, IndexVec};
use milp_core::util::{f64_max, f64_min};

use super::overlay::PerturbOverlay;
use super::pricing::effective_dual_tol;
use super::primal_phase::PrimalPhase;
use super::ratio::PrimalBreakpoint;
use super::schedule::PricingRule;
use super::weights::EdgeWeightEngine;
use super::{ColumnView, EngineState, SimplexWorkspace};
use crate::lp::ScaledLp;
use crate::types::{Col, ColumnKind, Error, LpCol, Policy, Position, Stage, classify_col};

const HARRIS_SLACK_FRACTION: f64 = 0.5;

/// Selected entering nonbasic column for primal simplex.
#[derive(Clone, Copy, Debug)]
pub(super) struct EnteringCol {
    /// Entering extended column index.
    pub(super) col: Col,
    /// Step sign (`+1.0` increasing from lower/free, `-1.0` decreasing from upper/free).
    pub(super) sign: f64,
    /// Active (Phase-I or Phase-II) reduced cost.
    pub(super) rc: f64,
}

impl EnteringCol {
    /// Opposite bound side reached if the entering variable flips without changing basis.
    #[must_use]
    pub(super) fn target_side(self) -> BoundSide {
        if self.sign.total_cmp(&0.0).is_gt() {
            BoundSide::Upper
        } else {
            BoundSide::Lower
        }
    }
}

/// Scans admitted nonbasic columns (skipping `rejected`) for the best entering column under
/// `weights` (or smallest-index Bland rule when `rule` is [`PricingRule::Bland`]).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit primal pricing state avoids bundling transient borrows"
)]
pub(super) fn select_entering(
    lp: &ScaledLp,
    state: &EngineState,
    weights: &EdgeWeightEngine<Col>,
    rejected: &BitSet<Col>,
    col_view: ColumnView<'_>,
    base_dual_tol: f64,
    phase: PrimalPhase,
    rule: PricingRule,
) -> Result<Option<EnteringCol>, Error> {
    let is_phase1 = phase.is_phase_one();
    let is_bland = rule == PricingRule::Bland;
    let mut best: Option<(EnteringCol, f64)> = None;
    for (col, &status) in state.basis.partition().col_status().iter() {
        if status.is_basic() || !col_view.admits(col) || rejected.contains(col) {
            continue;
        }
        let rc = state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let cost = if is_phase1 {
            0.0
        } else {
            lp.min_cost(col).ok_or(Error::DimensionMismatch)?
        };
        let tol = effective_dual_tol(base_dual_tol, cost);
        let Some(sign) = status.entering_sign(rc, tol) else {
            continue;
        };
        let score = if is_bland {
            0.0
        } else {
            let w = f64_max(weights.weight_checked(col)?, weights.floor());
            (rc * rc) / w
        };
        let cand = EnteringCol { col, sign, rc };
        let better = best.is_none_or(|(cur, cur_score)| {
            if is_bland {
                col < cur.col
            } else {
                score.total_cmp(&cur_score).is_gt()
                    || (score.total_cmp(&cur_score).is_eq() && col < cur.col)
            }
        });
        if better {
            best = Some((cand, score));
        }
    }
    Ok(best.map(|(cand, _)| cand))
}

/// Recomputes `entering.col`'s reduced cost directly against the transformed column `ws.alpha`
/// to eliminate accumulated cancellation drift.
pub(super) fn refine_reduced_cost(
    lp: &ScaledLp,
    state: &mut EngineState,
    phase_costs: &IndexVec<Position, f64>,
    phase_and_tol: (bool, f64),
    col: Col,
    ws: &SimplexWorkspace,
) -> Result<Option<EnteringCol>, Error> {
    let (is_phase1, base_dual_tol) = phase_and_tol;
    let mut rc = if is_phase1 {
        0.0
    } else {
        lp.min_cost(col).ok_or(Error::DimensionMismatch)?
    };
    for &pos in ws.alpha.touched() {
        let alpha = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        let cost = if is_phase1 {
            phase_costs
                .get(pos)
                .copied()
                .ok_or(Error::DimensionMismatch)?
        } else {
            let bcol = state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            lp.min_cost(bcol).ok_or(Error::DimensionMismatch)?
        };
        rc -= cost * alpha;
    }
    if !rc.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Solve,
        });
    }
    *state
        .iterate
        .reduced_costs
        .get_mut(col)
        .ok_or(Error::DimensionMismatch)? = rc;
    let status = state
        .basis
        .partition()
        .status(col)
        .ok_or(Error::DimensionMismatch)?;
    let cost = if is_phase1 {
        0.0
    } else {
        lp.min_cost(col).ok_or(Error::DimensionMismatch)?
    };
    let tol = effective_dual_tol(base_dual_tol, cost);
    Ok(status
        .entering_sign(rc, tol)
        .map(|sign| EnteringCol { col, sign, rc }))
}

/// Computes the distance `entering.col` can travel before hitting its own opposite bound.
pub(super) fn entering_travel(
    lp: &ScaledLp,
    overlay: &PerturbOverlay,
    state: &EngineState,
    entering: EnteringCol,
) -> Result<f64, Error> {
    let x = state
        .iterate
        .primal
        .get(entering.col)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    let bound = overlay.effective_endpoint(lp, entering.col, entering.target_side())?;
    let gap = (bound - x) * entering.sign;
    if gap.is_nan() {
        return Err(Error::NumericalFailure {
            stage: Stage::Solve,
        });
    }
    Ok(f64_max(gap, 0.0))
}

/// Populates `ws.ratio` with primal breakpoints along `ws.alpha` for `entering`.
///
/// Returns `true` when at least one sub-`pivot_tol` entry above `zero_tol` blocks the entering
/// direction before `travel` (meaning omitting it could hide a finite blocking bound).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit inputs keep primal ratio collection allocation-free"
)]
pub(super) fn collect_primal_breakpoints(
    lp: &ScaledLp,
    overlay: &PerturbOverlay,
    state: &EngineState,
    phase_costs: &IndexVec<Position, f64>,
    step_info: (f64, f64),
    policy: &Policy,
    ws: &mut SimplexWorkspace,
) -> Result<(bool, f64), Error> {
    let (sign, travel) = step_info;
    let primal_tol = policy.primal_tol();
    let pivot_tol = policy.pivot_tol();
    let zero_tol = policy.zero_tol();
    ws.ratio.clear_primal();
    let slack = primal_tol * HARRIS_SLACK_FRACTION;
    let mut blocked_by_small = false;
    let mut min_small_ratio = f64::INFINITY;
    for &pos in ws.alpha.touched() {
        let alpha = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        let rate = alpha.abs();
        if rate.total_cmp(&zero_tol).is_le() {
            continue;
        }
        let col = state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        let x = state
            .iterate
            .primal
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let cost = phase_costs
            .get(pos)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let rises = (sign * alpha).total_cmp(&0.0).is_lt();
        let (heading, near) = if rises {
            (1.0, BoundSide::Lower)
        } else {
            (-1.0, BoundSide::Upper)
        };
        let sides = if cost == 0.0 {
            [None, Some(near.other())]
        } else if (cost * heading).total_cmp(&0.0).is_lt() {
            [Some(near), Some(near.other())]
        } else {
            [None, None]
        };
        if rate.total_cmp(&pivot_tol).is_le() {
            for side in sides.into_iter().flatten() {
                let bound = overlay.effective_endpoint(lp, col, side)?;
                let gap = (bound - x) * heading;
                if gap.is_nan() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Solve,
                    });
                }
                if gap.is_finite()
                    && (travel.is_infinite() || gap.total_cmp(&(travel * rate)).is_le())
                {
                    blocked_by_small = true;
                    min_small_ratio =
                        f64_min(min_small_ratio, f64_max((gap + primal_tol) / rate, 0.0));
                }
            }
            continue;
        }
        for side in sides.into_iter().flatten() {
            let bound = overlay.effective_endpoint(lp, col, side)?;
            let gap = (bound - x) * heading;
            if gap.is_nan() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if gap.is_infinite() {
                continue;
            }
            ws.ratio.push_primal(PrimalBreakpoint {
                pos,
                col,
                side,
                exact: f64_max(gap / rate, 0.0),
                relaxed: f64_max((gap + slack) / rate, 0.0),
                rate,
            });
        }
    }
    Ok((blocked_by_small, min_small_ratio))
}

/// Result of primal ratio-test selection over `ws.alpha`.
pub(super) enum PrimalStepChoice {
    /// Blocking basic variable and relaxed ratio limit.
    Pivot(PrimalBreakpoint),
    /// Entering variable hits its own opposite bound first.
    Flip,
    /// Unbounded improving direction with no blocking entry above `zero_tol`.
    Unbounded,
    /// No admissible pivot above `pivot_tol`, but an entry in `(zero_tol, pivot_tol]` blocks.
    SmallBlock,
}

/// Runs breakpoint collection and ratio-test selection for `entering`.
#[expect(
    clippy::too_many_arguments,
    reason = "keeps primal driver concise and allocation-free"
)]
pub(super) fn choose_primal_step(
    lp: &ScaledLp,
    overlay: &PerturbOverlay,
    state: &EngineState,
    phase_costs: &IndexVec<Position, f64>,
    entering: EnteringCol,
    travel: f64,
    rule: PricingRule,
    phase: PrimalPhase,
    policy: &Policy,
    ws: &mut SimplexWorkspace,
) -> Result<PrimalStepChoice, Error> {
    let (blocked, min_small_ratio) = collect_primal_breakpoints(
        lp,
        overlay,
        state,
        phase_costs,
        (entering.sign, travel),
        policy,
        ws,
    )?;
    let Some((blocking, max_ratio)) = ws.ratio.select_primal(rule, phase, entering.rc.abs()) else {
        return Ok(if blocked {
            PrimalStepChoice::SmallBlock
        } else if travel.is_finite() {
            PrimalStepChoice::Flip
        } else {
            PrimalStepChoice::Unbounded
        });
    };
    let is_flip = travel.is_finite() && travel.total_cmp(&max_ratio).is_le();
    let chosen_step = if is_flip { travel } else { blocking.exact };
    if blocked
        && chosen_step.total_cmp(&0.0).is_gt()
        && min_small_ratio.total_cmp(&chosen_step).is_lt()
    {
        Ok(PrimalStepChoice::SmallBlock)
    } else if is_flip {
        Ok(PrimalStepChoice::Flip)
    } else {
        Ok(PrimalStepChoice::Pivot(blocking))
    }
}

/// Constructs a sparse normalized recession-ray hint in structural space when primal simplex
/// detects an unbounded improving direction along `entering` and `ws.alpha`.
pub(super) fn build_unbounded_ray_hint(
    lp: &ScaledLp,
    state: &EngineState,
    entering: EnteringCol,
    ws: &SimplexWorkspace,
    zero_tol: f64,
) -> Option<Vec<(LpCol, f64)>> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let mut entries = Vec::new();
    let mut norm = 0.0_f64;

    if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, entering.col) {
        entries.push((lp_col, entering.sign));
        norm = f64_max(norm, entering.sign.abs());
    }
    for &pos in ws.alpha.touched() {
        let alpha = ws.alpha.get(pos)?;
        let dir = -entering.sign * alpha;
        if !dir.is_finite() {
            return None;
        }
        let bcol = state.basis.partition().basic_col(pos)?;
        if let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, bcol)
            && dir.abs().total_cmp(&zero_tol).is_gt()
        {
            entries.push((lp_col, dir));
            norm = f64_max(norm, dir.abs());
        }
    }
    if norm.total_cmp(&zero_tol).is_le() {
        return None;
    }
    entries.sort_unstable_by_key(|&(c, _)| c);
    for (_, val) in &mut entries {
        *val /= norm;
    }
    if entries.is_empty() {
        None
    } else {
        Some(entries)
    }
}
