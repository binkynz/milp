//! Two-phase primal simplex finish.
//!
//! Phase one minimizes the sum of bound violations of basic variables, phase two the
//! true objective. After an accurate crossover both start optimal and no pivot is taken.

use std::collections::BTreeSet;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_core::util::{i64_to_f64, usize_to_u64};

use super::CrossoverEngine;
use super::ratio::Rule;
use crate::counter::RunControl;
use crate::error::Error;
use crate::outcome::PhaseOutcome;
use crate::slot::{Col, Position, Row, Var};
use crate::state::{self, Status};
use crate::vector::Table;

/// Moves shorter than this count as degenerate.
const DEGENERATE_STEP: f64 = 1e-11;

/// Consecutive degenerate moves tolerated before switching to [`Rule::LowestIndex`].
const DEGENERATE_LIMIT: u32 = 60;

/// Pivot allowance independent of model size.
const BASE_PIVOTS: u64 = 1_000;

/// Pivot allowance per column.
const PIVOTS_PER_COL: u64 = 20;

/// Result of moving one entering variable.
#[derive(Clone, Copy, Debug)]
enum Move {
    /// The variable moved this far.
    Done(f64),
    /// The exchange was numerically singular.
    Rejected,
    /// Nothing blocks the move.
    Unblocked,
}

impl CrossoverEngine<'_> {
    /// Runs primal simplex until optimality, a terminal ray, a stop, or breakdown.
    ///
    /// A bounded variable still superbasic at the end means the solution is not basic, which
    /// is reported as [`PhaseOutcome::NumericalLimit`].
    pub(super) fn clean_up(&mut self, control: &mut RunControl<'_>) -> Result<PhaseOutcome, Error> {
        let limit = usize_to_u64(self.reduced.len())
            .saturating_mul(PIVOTS_PER_COL)
            .saturating_add(BASE_PIVOTS);
        let mut rejected: BTreeSet<Col> = BTreeSet::new();
        let mut degenerate = 0_u32;
        for _ in 0..limit {
            if let Some(stop) = control.stop_reason() {
                return Ok(PhaseOutcome::Stopped(stop));
            }
            let multipliers = self.price(control)?;
            let rule = if degenerate > DEGENERATE_LIMIT {
                Rule::LowestIndex
            } else {
                Rule::Stable
            };
            let Some((entering, sign)) = self.pick_entering(rule, &rejected)? else {
                if !rejected.is_empty() {
                    return Ok(PhaseOutcome::NumericalLimit);
                }
                if self.has_updates() {
                    // Confirm terminal claims against fresh factors.
                    self.rebuild(control)?;
                    continue;
                }
                return Ok(match multipliers {
                    Some(farkas) => PhaseOutcome::PrimalInfeasible { farkas },
                    None if self.has_bounded_superbasic()? => PhaseOutcome::NumericalLimit,
                    None => PhaseOutcome::Optimal,
                });
            };
            control.record_iteration();
            match self.move_entering(entering, sign, rule, control)? {
                Move::Done(step) => {
                    rejected.clear();
                    if step.total_cmp(&DEGENERATE_STEP).is_le() {
                        degenerate = degenerate.saturating_add(1);
                    } else {
                        degenerate = 0;
                    }
                }
                Move::Rejected => {
                    rejected.insert(entering);
                }
                Move::Unblocked if self.has_updates() => self.rebuild(control)?,
                Move::Unblocked if multipliers.is_none() => {
                    return Ok(PhaseOutcome::DualInfeasible {
                        ray: self.loaded_ray(entering, sign)?,
                    });
                }
                // Reducing infeasibility is always bounded, so this is breakdown.
                Move::Unblocked => return Ok(PhaseOutcome::NumericalLimit),
            }
        }
        Ok(PhaseOutcome::NumericalLimit)
    }

    /// Returns `true` when a superbasic variable has a finite bound it should rest on.
    fn has_bounded_superbasic(&self) -> Result<bool, Error> {
        for (col, &status) in self.core.state().partition().col_status().iter() {
            if status == Status::SuperBasic {
                let interval = self.interval(col)?;
                if interval.lower().is_finite() || interval.upper().is_finite() {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Refreshes `reduced` for the active phase.
    ///
    /// Returns the unscaled phase-one multipliers while some basic variable violates a
    /// bound; they form a Farkas vector once no column prices out.
    fn price(&mut self, control: &mut RunControl<'_>) -> Result<Option<IndexVec<Row, f64>>, Error> {
        let Some(costs) = self.violation_costs()? else {
            self.core.recompute_duals(self.model, control)?;
            self.reduced.clone_from(self.core.state().reduced_costs());
            return Ok(None);
        };
        let mut multipliers = self.core.solve_btran(&costs)?;
        self.charge_solve(control);
        let zero_tol = self.core.policy().zero_tol().get();
        for value in multipliers.as_mut_slice() {
            if value.abs().total_cmp(&zero_tol).is_le() {
                *value = 0.0;
            }
        }
        for var in self.model.bounds().keys() {
            let (rows, coeffs) = self.model.col(var).ok_or(Error::DimensionMismatch)?;
            let mut cost = 0.0;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let scaled = self.core.scaling().scale_coeff(row, var, i64_to_f64(coeff));
                cost -= scaled * multipliers.at(row)?;
            }
            *self.reduced.at_mut(state::structural_col(var))? = cost;
        }
        for (row, &multiplier) in multipliers.iter() {
            let col = state::logical_col(self.model.var_count(), row)?;
            *self.reduced.at_mut(col)? = multiplier;
        }
        let _ = control.record(
            CounterFamily::Scan,
            Ops::new(usize_to_u64(self.model.nnz())),
        );
        for (row, value) in multipliers.iter_mut() {
            *value = self.core.scaling().unscale_dual(row, *value);
        }
        Ok(Some(multipliers))
    }

    /// Returns the phase-one costs of basic variables, or `None` when all are feasible.
    fn violation_costs(&self) -> Result<Option<IndexVec<Position, f64>>, Error> {
        let tol = self.core.policy().primal_tol().get();
        let mut costs: IndexVec<Position, f64> = IndexVec::constant(self.model.row_count(), 0.0);
        let mut is_violated = false;
        for (position, &col) in self.core.state().partition().basic_cols().iter() {
            let value = self.value(col)?;
            let (lower, upper) = self.bounds(col)?;
            let cost = if lower.is_some_and(|bound| value.total_cmp(&(bound - tol)).is_lt()) {
                -1.0
            } else if upper.is_some_and(|bound| value.total_cmp(&(bound + tol)).is_gt()) {
                1.0
            } else {
                continue;
            };
            is_violated = true;
            *costs.at_mut(position)? = cost;
        }
        Ok(is_violated.then_some(costs))
    }

    /// Picks an improving nonbasic column and its direction.
    fn pick_entering(
        &self,
        rule: Rule,
        rejected: &BTreeSet<Col>,
    ) -> Result<Option<(Col, f64)>, Error> {
        let tol = self.core.policy().dual_tol().get();
        let mut best: Option<(Col, f64, f64)> = None;
        for (col, &status) in self.core.state().partition().col_status().iter() {
            let cost = self.reduced.at(col)?;
            if !cost.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "crossover_pricing",
                });
            }
            let Some(sign) = status.entering_sign(cost, tol) else {
                continue;
            };
            if rejected.contains(&col) {
                continue;
            }
            if rule == Rule::LowestIndex {
                return Ok(Some((col, sign)));
            }
            if best.is_none_or(|(_, _, score)| cost.abs().total_cmp(&score).is_gt()) {
                best = Some((col, sign, cost.abs()));
            }
        }
        Ok(best.map(|(col, sign, _)| (col, sign)))
    }

    /// Moves `entering` in direction `sign` to its opposite bound or into the basis.
    fn move_entering(
        &mut self,
        entering: Col,
        sign: f64,
        rule: Rule,
        control: &mut RunControl<'_>,
    ) -> Result<Move, Error> {
        self.load_image(entering, control)?;
        let blocker = self.find_blocker(sign, rule)?;
        let value = self.value(entering)?;
        let (lower, upper) = self.bounds(entering)?;
        let own = if sign.total_cmp(&0.0).is_gt() {
            upper.map(|bound| (bound, BoundSide::Upper))
        } else {
            lower.map(|bound| (bound, BoundSide::Lower))
        };
        if let Some((bound, side)) = own {
            let gap = sign * (bound - value);
            let span = milp_core::util::f64_max(gap, 0.0);
            if blocker.is_none_or(|blocker| span.total_cmp(&blocker.step).is_le()) {
                self.advance(entering, sign * span)?;
                self.set_value(entering, bound)?;
                if gap.total_cmp(&0.0).is_lt() {
                    // Snapping back onto a passed bound is not a move along the image.
                    self.core.recompute_primal_basic(self.model, control)?;
                }
                let status = self.bound_status(entering, side)?;
                self.core
                    .state_mut()
                    .partition_mut()
                    .set_nonbasic_status(entering, status)?;
                return Ok(Move::Done(span));
            }
        }
        let Some(blocker) = blocker else {
            return Ok(Move::Unblocked);
        };
        let delta = sign * blocker.step;
        if self.exchange(blocker.position, entering, blocker.status, delta, control)? {
            let _ = control.record_primal_pivot();
            Ok(Move::Done(blocker.step))
        } else {
            Ok(Move::Rejected)
        }
    }

    /// Returns the unscaled recession direction of the loaded column.
    fn loaded_ray(&self, entering: Col, sign: f64) -> Result<IndexVec<Var, f64>, Error> {
        let mut entries: Vec<(Col, f64)> = vec![(entering, sign)];
        for &position in self.image.touched() {
            entries.push((self.basic_col(position)?, -sign * self.image_at(position)?));
        }
        self.unscaled_ray(&entries)
    }
}
