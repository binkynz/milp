//! Primal simplex pricing scan (contiguous slice iteration), reduced-cost refinement,
//! breakpoint collection returning `Result<Option<f64>, Error>`, and sparse unbounded ray hints.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpCol;
use milp_core::domain::BoundSide;
use milp_core::index::TableKind;
use milp_core::units::Sign;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::PrimalDriver;
use crate::basis::{NonbasicStatus, Status};
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, Position, ScaledLp};
use crate::simplex::perturb::BoundPerturb;
use crate::simplex::pricing::Tolerances;
use crate::simplex::ratio::PrimalBreakpoint;
use crate::simplex::schedule::PricingRule;
use crate::simplex::weights::WeightState;
use crate::simplex::{EngineState, SimplexWorkspace};

const HARRIS_SLACK_FRACTION: f64 = 0.5;
const PARTIAL_PRICING_MIN_COLS: usize = 1024;
const PARTIAL_SHORTLIST_MIN: usize = 8;
const PERTURB_ESCALATE_STEP: f64 = 3.0;

/// Active phase of primal simplex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimalPhase {
    /// Minimizing the piecewise-linear sum of bound infeasibilities.
    PhaseOne,
    /// Optimizing the real objective over a primal-feasible basis.
    PhaseTwo,
}

impl PrimalPhase {
    /// Returns `true` during Phase I.
    #[must_use]
    pub(crate) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne)
    }
}

/// Selected entering nonbasic column for primal simplex.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EnteringCol {
    /// Entering extended column index.
    pub(crate) col: Col,
    /// Step sign (`Pos` increasing from lower/free, `Neg` decreasing from upper/free).
    pub(crate) sign: Sign,
    /// Active (Phase-I or Phase-II) reduced cost.
    pub(crate) rc: f64,
}

impl EnteringCol {
    /// Opposite bound side reached if the entering variable flips without changing basis.
    #[must_use]
    pub(super) const fn target_side(self) -> BoundSide {
        match self.sign {
            Sign::Pos => BoundSide::Upper,
            Sign::Neg => BoundSide::Lower,
        }
    }
}

/// Result of primal ratio-test selection over `ws.alpha`.
pub(crate) enum PrimalStepChoice {
    /// Blocking basic variable and relaxed ratio limit.
    Pivot(PrimalBreakpoint),
    /// Entering variable hits its own opposite bound first.
    Flip,
    /// Unbounded improving direction with no blocking entry above `zero_tol`.
    Unbounded,
    /// No admissible pivot above `pivot_tol`, but an entry in `(zero_tol, pivot_tol]` blocks.
    SmallBlock,
}

impl PrimalDriver<'_> {
    /// Selects an entering nonbasic column via contiguous slice iteration and deterministic
    /// partial-pricing blocks for large column counts.
    pub(super) fn select_entering(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<EnteringCol>, Error> {
        let is_phase1 = self.phase.is_phase_one();
        let is_bland = self.schedule.pricing_rule() == PricingRule::Bland;
        let statuses = self.state.basis.partition().col_status().as_slice();
        let rcs = self.state.iterate.reduced_costs().as_slice();
        let costs = self.ctx.lp.min_costs().as_slice();
        let col_count = statuses.len();
        if col_count == 0 {
            return Ok(None);
        }
        if rcs.len() < col_count || costs.len() < col_count {
            return Err(Error::DimensionMismatch);
        }
        let weights_slice = match self.weights.state() {
            WeightState::Dantzig => None,
            WeightState::Devex { weights, .. } | WeightState::SteepestEdge { weights, .. } => {
                let slice = weights.as_slice();
                if slice.len() < col_count {
                    return Err(Error::DimensionMismatch);
                }
                Some(slice)
            }
        };
        let floor = self.weights.floor().get();
        let base_dual_tol = self.ctx.policy.dual_tol();
        let rejected = &self.ws.rejected;
        let use_partial = !is_bland && col_count > PARTIAL_PRICING_MIN_COLS;
        let start = if use_partial {
            self.price_cursor % col_count
        } else {
            0
        };
        let block_len = if use_partial {
            512_usize.max(col_count / 8)
        } else {
            col_count
        };
        let _col_limit = u32::try_from(col_count).map_err(|_| Error::DimensionMismatch)?;

        let mut best: Option<(EnteringCol, f64)> = None;
        let mut found_in_block = 0_usize;
        let mut scanned = 0_usize;
        let mut next_cursor = start;

        let mut scan_range = |lo: usize, hi: usize, base_step: usize| -> Result<bool, Error> {
            let (Some(st_blk), Some(rc_blk), Some(c_blk)) =
                (statuses.get(lo..hi), rcs.get(lo..hi), costs.get(lo..hi))
            else {
                return Err(Error::DimensionMismatch);
            };
            let w_blk = match weights_slice {
                Some(ws) => Some(ws.get(lo..hi).ok_or(Error::DimensionMismatch)?),
                None => None,
            };
            for (offset, ((&status, &rc), cost_val)) in
                st_blk.iter().zip(rc_blk).zip(c_blk).enumerate()
            {
                let step = base_step.saturating_add(offset);
                let idx = lo.saturating_add(offset);
                if use_partial && step >= block_len && found_in_block >= PARTIAL_SHORTLIST_MIN {
                    return Ok(true);
                }
                next_cursor = (idx + 1) % col_count;
                if status.is_basic() {
                    continue;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "col_count validated to fit in u32 immediately above"
                )]
                let col = Col::new(idx as u32);
                if rejected.contains(col) {
                    continue;
                }
                scanned = scanned.saturating_add(1);
                if !rc.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Solve,
                    });
                }
                let cost = if is_phase1 { 0.0 } else { cost_val.get() };
                let tol = Tolerances::dual_at(base_dual_tol, cost);
                let Some(sign) = status.entering_sign(rc, tol) else {
                    continue;
                };
                found_in_block = found_in_block.saturating_add(1);
                let score = if is_bland {
                    0.0
                } else {
                    let w = match w_blk {
                        Some(slice) => f64_max(
                            slice.get(offset).copied().ok_or(Error::DimensionMismatch)?,
                            floor,
                        ),
                        None => 1.0,
                    };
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
                    if is_bland {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        };

        let stopped_early = scan_range(start, col_count, 0)?;
        if !stopped_early && start > 0 {
            let _ = scan_range(0, start, col_count - start)?;
        }
        if use_partial {
            self.price_cursor = next_cursor;
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(scanned.max(1))));
        Ok(best.map(|(cand, _)| cand))
    }

    /// Recomputes `col`'s reduced cost directly against the transformed column `ws.alpha`
    /// to eliminate accumulated cancellation drift.
    pub(super) fn refine_reduced_cost(&mut self, col: Col) -> Result<Option<EnteringCol>, Error> {
        let is_phase1 = self.phase.is_phase_one();
        let mut rc = if is_phase1 {
            0.0
        } else {
            self.ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?
        };
        for &pos in self.ws.alpha.touched() {
            let alpha = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let cost = if is_phase1 {
                self.ws
                    .phase_costs
                    .get(pos)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
                    .as_f64()
            } else {
                let bcol = self
                    .state
                    .basis
                    .partition()
                    .basic_col(pos)
                    .ok_or(Error::DimensionMismatch)?;
                self.ctx.lp.min_cost(bcol).ok_or(Error::DimensionMismatch)?
            };
            rc -= cost * alpha;
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        self.state.iterate.set_rc(col, rc)?;
        let status = self
            .state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        let cost = if is_phase1 {
            0.0
        } else {
            self.ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?
        };
        let tol = Tolerances::dual_at(self.ctx.policy.dual_tol(), cost);
        Ok(status
            .entering_sign(rc, tol)
            .map(|sign| EnteringCol { col, sign, rc }))
    }

    /// Computes the distance `entering.col` can travel before hitting its own opposite bound.
    pub(super) fn entering_travel(&self, entering: EnteringCol) -> Result<f64, Error> {
        let x = self.state.iterate.primal_val_checked(entering.col)?;
        let bound =
            self.overlay
                .effective_endpoint(self.ctx.lp, entering.col, entering.target_side())?;
        let gap = (bound - x) * entering.sign.as_f64();
        if gap.is_nan() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        Ok(f64_max(gap, 0.0))
    }

    /// Runs breakpoint collection and ratio-test selection for `entering`.
    pub(super) fn choose_step(
        &mut self,
        entering: EnteringCol,
        travel: f64,
    ) -> Result<PrimalStepChoice, Error> {
        let min_small = collect_primal_breakpoints(
            self.ctx.lp,
            &self.overlay,
            entering,
            travel,
            self.ctx.policy,
            self.state,
            self.ws,
        )?;
        let Some((blocking, max_ratio)) = self.ws.ratio.select_primal(
            self.schedule.pricing_rule(),
            self.phase,
            entering.rc.abs(),
        ) else {
            return Ok(if min_small.is_some() {
                PrimalStepChoice::SmallBlock
            } else if travel.is_finite() {
                PrimalStepChoice::Flip
            } else {
                PrimalStepChoice::Unbounded
            });
        };
        let is_flip = travel.is_finite() && travel.total_cmp(&max_ratio).is_le();
        let chosen_step = if is_flip { travel } else { blocking.exact };
        if let Some(min_small_ratio) = min_small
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
        &self,
        entering: EnteringCol,
    ) -> Option<Vec<(LpCol, f64)>> {
        let var_count = self.ctx.lp.var_count();
        let row_count = self.ctx.lp.row_count();
        let zero_tol = self.ctx.policy.zero_tol();
        let mut entries = Vec::new();
        let mut norm = 0.0_f64;

        let e_sign = entering.sign.as_f64();
        if let Some(ColumnKind::Structural(lp_col)) = entering.col.classify(var_count, row_count) {
            entries.push((lp_col, e_sign));
            norm = f64_max(norm, e_sign.abs());
        }
        for &pos in self.ws.alpha.touched() {
            let alpha = self.ws.alpha.get(pos)?;
            let dir = -e_sign * alpha;
            if !dir.is_finite() {
                return None;
            }
            let bcol = self.state.basis.partition().basic_col(pos)?;
            if let Some(ColumnKind::Structural(lp_col)) = bcol.classify(var_count, row_count)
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
        (!entries.is_empty()).then_some(entries)
    }

    pub(super) fn apply_bound_perturbation(&mut self) -> Result<(), Error> {
        let base_tol = self.ctx.policy.primal_tol();
        let row_count = self.state.basis.partition().row_count();
        for pos_idx in 0..row_count {
            let pos = Position::new(TableKind::IndexTable.check_u32(pos_idx)?);
            let bcol = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let range = self.overlay.effective_bounds(self.ctx.lp, bcol)?;
            let lo_tol = if range.is_lower_finite() {
                Tolerances::primal_at(base_tol, range.lower())
            } else {
                base_tol
            };
            let hi_tol = if range.is_upper_finite() {
                Tolerances::primal_at(base_tol, range.upper())
            } else {
                base_tol
            };
            let below = self.overlay.col_magnitude(bcol, lo_tol);
            let above = self.overlay.col_magnitude(bcol, hi_tol);
            self.overlay.widen_bound(self.ctx.lp, bcol, below, above)?;
        }
        self.overlay.escalate(PERTURB_ESCALATE_STEP);
        Ok(())
    }

    pub(super) fn restore_bounds(&mut self) -> Result<(), Error> {
        if !self.overlay.is_shifted() {
            return Ok(());
        }
        self.overlay.clear();
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let col = Col::new(TableKind::IndexTable.check_u32(idx)?);
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let range = self
                .ctx
                .lp
                .col_bounds(col)
                .ok_or(Error::DimensionMismatch)?;
            if range.is_fixed() && status != Status::Nonbasic(NonbasicStatus::Fixed) {
                self.state
                    .basis
                    .set_nonbasic_status(col, NonbasicStatus::Fixed)?;
            }
        }
        self.state
            .iterate
            .sync_all_nonbasic(self.ctx.lp, self.state.basis.partition())
    }
}

/// Populates `ws.ratio` with primal breakpoints along `ws.alpha` for `entering`.
///
/// Returns `Ok(Some(min_small_ratio))` when at least one sub-`pivot_tol` entry above `zero_tol`
/// blocks the entering direction before `travel`, or `Ok(None)` otherwise.
#[expect(
    clippy::too_many_arguments,
    reason = "shared by PrimalDriver::choose_step and unit tests without single-use ctx bags"
)]
pub(crate) fn collect_primal_breakpoints(
    lp: &ScaledLp,
    overlay: &BoundPerturb,
    entering: EnteringCol,
    travel: f64,
    policy: &crate::policy::Policy,
    state: &EngineState,
    ws: &mut SimplexWorkspace,
) -> Result<Option<f64>, Error> {
    let sign = entering.sign.as_f64();
    let primal_tol = policy.primal_tol();
    let pivot_tol = policy.pivot_tol();
    let zero_tol = policy.zero_tol();
    ws.ratio.clear_primal();
    let slack = primal_tol * HARRIS_SLACK_FRACTION;
    let mut min_small_ratio: Option<f64> = None;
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
        let x = state.iterate.primal_val_checked(col)?;
        let cost = ws
            .phase_costs
            .get(pos)
            .copied()
            .ok_or(Error::DimensionMismatch)?
            .as_f64();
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
                    let ratio = f64_max((gap + primal_tol) / rate, 0.0);
                    min_small_ratio =
                        Some(min_small_ratio.map_or(ratio, |cur| f64_min(cur, ratio)));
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
    Ok(min_small_ratio)
}
