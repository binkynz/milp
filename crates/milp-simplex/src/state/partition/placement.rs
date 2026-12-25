//! Variable placement, bound flips, and primal basis exchanges over a `Partition`.

use milp_core::index::Key as _;

use crate::model::column;
use crate::session;
use crate::sparse::scattered;
use crate::state::{domain, nonbasic, price, primal};
use crate::{scale, slot};

// Where each variable rests and the value that follows from it: a nonbasic sits on the bound
// its status names, and the basics move with every change to the nonbasics or to the basis.
pub(crate) struct Placement<'s> {
    domain: &'s mut domain::Domain,
    partition: &'s mut super::Partition,
    nonbasic: &'s mut nonbasic::Nonbasic,
    primal: &'s mut primal::Primal,
    price: &'s price::Price,
    moved: &'s mut primal::Moved,
}

/// Target side and movement direction for one primal simplex basis exchange.
pub(crate) struct PrimalExchange {
    pub(crate) position: slot::Position,
    pub(crate) entering: slot::Var,
    pub(crate) side: super::Status,
    pub(crate) movement_sign: f64,
}

impl<'s> Placement<'s> {
    pub(in crate::state) fn new(
        domain: &'s mut domain::Domain,
        partition: &'s mut super::Partition,
        nonbasic: &'s mut nonbasic::Nonbasic,
        primal: &'s mut primal::Primal,
        price: &'s price::Price,
        moved: &'s mut primal::Moved,
    ) -> Placement<'s> {
        Placement {
            domain,
            partition,
            nonbasic,
            primal,
            price,
            moved,
        }
    }

    // A new box for one variable. A nonbasic whose box was or becomes fixed takes the side its
    // d_j selects: a fixed variable is dual feasible with either sign, so its side may be stale
    // the moment the box widens again. Its value follows the box; a basic keeps its value and,
    // if now outside, is left for the next solve to repair. Either way the change is recorded
    // for that solve.
    pub(crate) fn reshape(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        let was_fixed = self.domain.fixed(var)?;
        self.domain.set(var, bounds, scaling.box_factor(var))?;

        let basic = self.partition.is_basic(var)?;
        if !basic && (was_fixed || bounds.is_fixed()) {
            let side = if self.price.reduced(var)? >= 0.0 {
                super::Status::Lower
            } else {
                super::Status::Upper
            };
            self.partition.rest(var, side)?;
        }

        if basic {
            self.moved.record_basic(var);
        } else {
            let (before, after) = self.settle_moving(var)?;
            self.moved.record_nonbasic(var, before, after);
        }
        Ok(())
    }

    // A whole new basis, as a snapshot describes it; the factor is the caller's to rebuild.
    pub(crate) fn restore(
        &mut self,
        partition: super::Partition,
    ) -> Result<(), session::InvariantError> {
        *self.partition = partition;
        let _ = self.nonbasic.refill(self.partition)?;
        self.moved.lose();
        self.settle_nonbasics()
    }

    pub(crate) fn settle_nonbasics(&mut self) -> Result<(), session::InvariantError> {
        self.primal
            .settle(self.partition.side_slice(), self.domain.scaled_slice())
    }

    /// Settles nonbasic variables onto `domain.rest(var, side)` while preserving interior values
    /// (such as `0.0`) already held on doubly-steered free variables.
    pub(crate) fn settle_nonbasics_preserving_free(
        &mut self,
    ) -> Result<(), session::InvariantError> {
        for slot in 0..self.partition.vars() {
            let var = slot::Var::from_slot(slot);
            if self.partition.is_basic(var)? {
                continue;
            }
            let current = self.primal.value(var)?;
            if self.domain.is_free_interior(var, current) {
                continue;
            }
            self.settle(var)?;
        }
        Ok(())
    }

    /// Updates `var`'s partition side (`Lower` or `Upper`) without overwriting its current primal
    /// value (used when moving an interior doubly-steered variable in its improving sign).
    pub(crate) fn set_side_preserving_value(
        &mut self,
        var: slot::Var,
        side: super::Status,
    ) -> Result<(), session::InvariantError> {
        self.partition.rest(var, side)
    }

    // Moves every non-fixed nonbasic whose d_j has the wrong sign beyond the tolerance to the
    // bound its sign selects; with every variable boxed this always restores dual feasibility.
    // x_B follows the recorded moves at the next update.
    pub(crate) fn flip_infeasible(
        &mut self,
        tolerance: f64,
    ) -> Result<u32, session::InvariantError> {
        const CHUNK: usize = 16;
        let vars = self.partition.vars();
        let mut flipped: u32 = 0;

        // Few are ever wrong-signed, so a chunk is first tested whole: a side is +1 at the lower
        // bound, -1 at the upper and 0 for a basic.
        for start in (0..vars).step_by(CHUNK) {
            let from = start as usize;
            let chunk = from..from.saturating_add(CHUNK).min(vars as usize);
            let (Some(sides), Some(reduced)) = (
                self.partition.side_slice().get(chunk.clone()),
                self.price.reduced_slice().get(chunk),
            ) else {
                return Err(session::InvariantError {
                    at: &"placement::flip_infeasible",
                });
            };
            let wrong = sides.iter().zip(reduced).fold(false, |wrong, (&side, &d)| {
                wrong | (f64::from(side) * d < -tolerance)
            });
            if !wrong {
                continue;
            }
            for slot in (start..vars).take(CHUNK) {
                if self.flip_if_infeasible(slot::Var::from_slot(slot), tolerance)? {
                    flipped = flipped.saturating_add(1);
                }
            }
        }
        Ok(flipped)
    }

    // Moves one non-fixed nonbasic to the bound its d_j selects if wrong-signed beyond the
    // tolerance; returns whether it flipped.
    pub(crate) fn flip_if_infeasible(
        &mut self,
        var: slot::Var,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        if self.domain.fixed(var)? {
            return Ok(false);
        }

        let d = self.price.reduced(var)?;
        let side = match self.partition.status(var)? {
            super::Status::Lower if d < -tolerance => super::Status::Upper,
            super::Status::Upper if d > tolerance => super::Status::Lower,
            _ => return Ok(false),
        };
        self.partition.rest(var, side)?;
        let (before, after) = self.settle_moving(var)?;
        self.moved.record_nonbasic(var, before, after);
        Ok(true)
    }

    /// Flips nonbasic `var` to `side` using precomputed `column = B⁻¹ a_var`, preserving exact
    /// `Ax = b` without a second FTRAN.
    pub(crate) fn flip_primal(
        &mut self,
        var: slot::Var,
        column: &scattered::Scattered<slot::Position>,
        side: super::Status,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"state::flip_primal",
        };
        let target = self.domain.rest(var, side)?.ok_or(missing)?;
        let step = target - self.primal.value(var)?;
        self.partition.rest(var, side)?;
        self.primal.set(var, target)?;
        if step != 0.0 {
            self.move_basics(column, step)?;
        }
        Ok(())
    }

    // Moves each nonbasic to its other bound, with `column` = B⁻¹ Σ a_j Δx_j over them solved
    // beforehand; returns how many moved.
    pub(crate) fn flip(
        &mut self,
        vars: &[slot::Var],
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<u32, session::InvariantError> {
        for &var in vars {
            let side = match self.partition.status(var)? {
                super::Status::Lower => super::Status::Upper,
                super::Status::Upper => super::Status::Lower,
                super::Status::Basic(_) => {
                    return Err(session::InvariantError {
                        at: &"state::flip on a basic",
                    });
                }
            };

            self.partition.rest(var, side)?;
            self.settle(var)?;
        }

        self.move_basics(column, 1.0)?;
        u32::try_from(vars.len()).map_err(|_| session::InvariantError { at: &"state::flip" })
    }

    // The primal step of a basis change: with α_q = `column`, the basic at `position` moves
    // exactly onto `side`, the bound it violated, the other basics follow, and the entering
    // variable takes its place while the leaving one becomes nonbasic on that same side.
    pub(crate) fn pivot(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        column: &scattered::Scattered<slot::Position>,
        side: super::Status,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"state::pivot",
        };
        if self.partition.is_basic(entering)? {
            return Err(missing);
        }

        let leaving = self.partition.basic_at(position)?;
        let target = self.domain.rest(leaving, side)?.ok_or(missing)?;
        let alpha = column.value(position).ok_or(missing)?;
        let step = (self.primal.value(leaving)? - target) / alpha;

        self.move_basics(column, step)?;
        self.primal.add(entering, step)?;
        self.primal.set(leaving, target)?;
        self.partition.exchange(position, entering, side)?;
        self.nonbasic.exchange(entering, leaving)
    }

    /// Exchanges `exchange.entering` into `exchange.position` while clamping EXPAND overshoot
    /// against reversing `exchange.movement_sign`.
    pub(crate) fn pivot_primal(
        &mut self,
        exchange: PrimalExchange,
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"state::pivot_primal",
        };
        if self.partition.is_basic(exchange.entering)? {
            return Err(missing);
        }

        let leaving = self.partition.basic_at(exchange.position)?;
        let target = self.domain.rest(leaving, exchange.side)?.ok_or(missing)?;
        let alpha = column.value(exchange.position).ok_or(missing)?;
        let raw_step = (self.primal.value(leaving)? - target) / alpha;
        let step = if raw_step * exchange.movement_sign >= 0.0 {
            raw_step
        } else {
            0.0
        };

        if step != 0.0 {
            self.move_basics(column, step)?;
            self.primal.add(exchange.entering, step)?;
        }
        self.primal.set(leaving, target)?;
        self.partition
            .exchange(exchange.position, exchange.entering, exchange.side)?;
        self.nonbasic.exchange(exchange.entering, leaving)
    }

    // x_B −= `column`, for B⁻¹ Σ a_j Δx_j over the moves just recorded.
    pub(crate) fn follow(
        &mut self,
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        self.move_basics(column, 1.0)
    }

    pub(crate) fn settle(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        match self.domain.rest(var, self.partition.status(var)?)? {
            Some(value) => self.primal.set(var, value),
            None => Ok(()),
        }
    }

    pub(crate) fn rest(
        &mut self,
        var: slot::Var,
        side: super::Status,
    ) -> Result<(), session::InvariantError> {
        self.partition.rest(var, side)?;
        let (before, after) = self.settle_moving(var)?;
        self.moved.record_nonbasic(var, before, after);
        Ok(())
    }

    /// Rests a fully free nonbasic at zero, inside its box, where its reduced cost must stay zero.
    pub(crate) fn rest_free(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        if self.partition.is_basic(var)? {
            return Err(session::InvariantError {
                at: &"state::rest_free on a basic",
            });
        }
        let before = self.primal.value(var)?;
        self.primal.set(var, 0.0)?;
        self.moved.record_nonbasic(var, before, 0.0);
        Ok(())
    }

    /// Turns every free nonbasic inside its box to the side from which a dual step along `row`
    /// moves its reduced cost through zero, so that it blocks the step whichever way it moves. An
    /// entry that is not a number selects no side.
    pub(crate) fn turn_free(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        direction: f64,
    ) -> Result<(), session::InvariantError> {
        for var in self.domain.free() {
            let alpha = row.value(var).unwrap_or(0.0);
            if alpha == 0.0
                || alpha.is_nan()
                || self.partition.is_basic(var)?
                || !self.domain.is_free_interior(var, self.primal.value(var)?)
            {
                continue;
            }
            let side = if direction * alpha > 0.0 {
                super::Status::Lower
            } else {
                super::Status::Upper
            };
            self.partition.rest(var, side)?;
        }
        Ok(())
    }

    // Sends every free nonbasic inside its box whose d_j left zero beyond the tolerance to the
    // stand-in its sign selects; returns how many moved. A d_j that is not a number selects none.
    pub(crate) fn leave_free(&mut self, tolerance: f64) -> Result<u32, session::InvariantError> {
        let mut left: u32 = 0;
        for var in self.domain.free() {
            let (d, before) = (self.price.reduced(var)?, self.primal.value(var)?);
            if self.partition.is_basic(var)?
                || d.is_nan()
                || d.abs() <= tolerance
                || !self.domain.is_free_interior(var, before)
            {
                continue;
            }
            let side = if d > 0.0 {
                super::Status::Lower
            } else {
                super::Status::Upper
            };
            self.partition.rest(var, side)?;
            if let Some(after) = self.domain.rest(var, side)? {
                self.primal.set(var, after)?;
                self.moved.record_nonbasic(var, before, after);
            }
            left = left.saturating_add(1);
        }
        Ok(left)
    }

    // x_B −= times · column, for a column indexed by basis position.
    fn move_basics(
        &mut self,
        column: &scattered::Scattered<slot::Position>,
        times: f64,
    ) -> Result<(), session::InvariantError> {
        for (position, value) in column.entries() {
            self.primal
                .add(self.partition.basic_at(position)?, -times * value)?;
        }
        Ok(())
    }

    // Settles the variable and returns its value before and after.
    fn settle_moving(&mut self, var: slot::Var) -> Result<(f64, f64), session::InvariantError> {
        let before = self.primal.value(var)?;

        self.settle(var)?;
        Ok((before, self.primal.value(var)?))
    }
}
