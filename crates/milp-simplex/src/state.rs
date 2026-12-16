//! Compose the iterate's boxes, partition, nonbasic row cache, primal/dual vectors, working costs and move log into one State so multi-part mutations stay consistent.

pub(crate) mod cost;
pub(crate) mod crash;
pub(crate) mod domain;
pub(crate) mod nonbasic;
pub(crate) mod partition;
pub(crate) mod price;
pub(crate) mod primal;
#[cfg(test)]
mod tests;

use crate::index::Key as _;
use crate::model::{self, column, objective, row};
use crate::session::{self, rowset};
use crate::sparse::{self, scattered};
use crate::{bound, counter, factor, policy, scale, slot};

// The engine's iterate. Each part keeps its own invariants; the methods here are the operations
// that must change several parts together, such as a nonbasic's status and its value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    domain: domain::Domain,
    partition: partition::Partition,
    nonbasic: nonbasic::Nonbasic,
    primal: primal::Primal,
    price: price::Price,
    costs: cost::Costs,
    moved: primal::Moved,
    rows: domain::Rows,
}

/// Lean snapshot of the mutable iterate restored by a hold, omitting immutable/trailed
/// `domain` and `rows` (except debug-mode assertions) and supporting in-place buffer reuse.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldState {
    partition: partition::Partition,
    nonbasic: nonbasic::Nonbasic,
    primal: primal::Primal,
    price: price::Price,
    costs: cost::HeldCosts,
    moved: primal::Moved,
    #[cfg(debug_assertions)]
    domain: domain::Domain,
}

impl State {
    pub(crate) fn slack(model: &model::Model, scaling: &scale::Scaling) -> State {
        State::from_partition(
            model,
            scaling,
            partition::Partition::slack(model.columns(), model.rows()),
            nonbasic::Nonbasic::new(scaling.by_row(), model.columns()),
        )
    }

    pub(crate) fn crash(model: &model::Model, scaling: &scale::Scaling) -> State {
        let placed = crash::crash(model, scaling);
        State::from_placed(model, scaling, &placed)
    }

    pub(crate) fn crash_auto(model: &model::Model, scaling: &scale::Scaling) -> State {
        let placed = crash::crash(model, scaling);
        let placed_count = placed.iter().filter(|entry| entry.is_some()).count();
        if placed_count > 0 && placed_count.saturating_mul(4) >= model.rows() as usize {
            State::from_placed(model, scaling, &placed)
        } else {
            State::slack(model, scaling)
        }
    }

    fn from_placed(
        model: &model::Model,
        scaling: &scale::Scaling,
        placed: &[Option<slot::Var>],
    ) -> State {
        let mut partition = partition::Partition::crash(model.columns(), model.rows(), placed);
        let mut raw_cost = vec![0_i64; model.columns() as usize];
        if let Some(entries) = model.objective(objective::Id::new(0)) {
            for &(var, cost) in entries {
                if let Some(slot) = raw_cost.get_mut(var.slot()) {
                    *slot = cost;
                }
            }
        }
        for slot in 0..model.columns() {
            let var = slot::Var::from_slot(slot);
            if partition.is_basic(var).unwrap_or(true) {
                continue;
            }
            let steering = model
                .column_steering()
                .get(var)
                .copied()
                .unwrap_or(column::Steering::NONE);
            let rest_upper = (steering.lower.is_steering() && !steering.upper.is_steering())
                || (!steering.any() && raw_cost.get(slot as usize).copied().unwrap_or(0) < 0);
            if rest_upper {
                let _ = partition.rest(var, partition::Status::Upper);
            }
        }
        for r_slot in 0..model.rows() {
            let logical = slot::Var::from_slot(model.columns().saturating_add(r_slot));
            if partition.is_basic(logical).unwrap_or(true) {
                continue;
            }
            let steering = model
                .ranges()
                .get(slot::Row::from_slot(r_slot))
                .map_or(column::Steering::NONE, |c| c.steering());
            if steering.lower.is_steering() && !steering.upper.is_steering() {
                let _ = partition.rest(logical, partition::Status::Upper);
            }
        }

        let mut nonbasic = nonbasic::Nonbasic::new(scaling.by_row(), model.columns());
        if nonbasic.refill(&partition).is_err() {
            return State::slack(model, scaling);
        }
        let _ = nonbasic.take_upkeep();

        State::from_partition(model, scaling, partition, nonbasic)
    }

    /// Moves nonbasic variables to their nearest owned bound endpoint (`|l| <= |u|` when both
    /// finite, or the single owned endpoint on half-steered variables), leaving doubly-steered
    /// variables unchanged, and settles primal values to match the updated nonbasic sides.
    pub(crate) fn reposition_for_primal_cold(&mut self, model: &model::Model) {
        let vars = self.partition.vars();
        for slot in 0..vars {
            let var = slot::Var::from_slot(slot);
            if self.partition.is_basic(var).unwrap_or(true) {
                continue;
            }
            let raw_steering = if slot < model.columns() {
                model
                    .column_steering()
                    .get(var)
                    .copied()
                    .unwrap_or(column::Steering::NONE)
            } else {
                let row = slot::Row::from_slot(slot.saturating_sub(model.columns()));
                model
                    .ranges()
                    .get(row)
                    .map_or(column::Steering::NONE, |c| c.steering())
            };
            let Ok(now_bounds) = self.domain.bounds(var) else {
                continue;
            };
            let steering = match model.bounds(var) {
                Some(built) => raw_steering.in_force(built, now_bounds),
                None => raw_steering,
            };
            let side = match (steering.lower.is_steering(), steering.upper.is_steering()) {
                (false, true) => partition::Status::Lower,
                (true, false) => partition::Status::Upper,
                (true, true) => {
                    let _ = self.primal.set(var, 0.0);
                    continue;
                }
                (false, false) => {
                    if now_bounds.lower().saturating_abs() <= now_bounds.upper().saturating_abs() {
                        partition::Status::Lower
                    } else {
                        partition::Status::Upper
                    }
                }
            };
            let _ = self.partition.rest(var, side);
        }
        if self.nonbasic.refill(&self.partition).is_ok() {
            let _ = self.nonbasic.take_upkeep();
        }
        let _ = self.placement().settle_nonbasics_preserving_free();
    }

    /// Synchronizes one nonbasic column's partition bound side and primal rest value without
    /// altering basic variables or recording `moved` updates.
    pub(crate) fn sync_nonbasic_side(
        &mut self,
        var: slot::Var,
        side: partition::Status,
    ) -> Result<(), session::InvariantError> {
        self.partition.rest(var, side)?;
        if let Some(rest) = self.domain.rest(var, side)? {
            self.primal.set(var, rest)?;
        }
        Ok(())
    }

    fn from_partition(
        model: &model::Model,
        scaling: &scale::Scaling,
        partition: partition::Partition,
        nonbasic: nonbasic::Nonbasic,
    ) -> State {
        let vars = model.columns().saturating_add(model.rows());
        let mut costs = cost::Costs::new(vars);
        costs.activate(model, scaling, objective::Id::new(0));

        State {
            domain: domain::Domain::new(model, scaling),
            partition,
            nonbasic,
            primal: primal::Primal::new(vars),
            price: price::Price::new(model.rows(), vars),
            costs,
            moved: primal::Moved::new(model.rows()),
            rows: domain::Rows::new(model.columns(), model.rows()),
        }
    }

    // What an engine starts from again after a fault: the slack basis, with nothing a solve
    // derived, holding only what callers set on `old`: its boxes and ranges, the rows it
    // deactivated and its active objective. Only integers are read from `old`; every scaled box
    // is computed again from its integer box, as a tightening computes it.
    pub(crate) fn renewed(
        model: &model::Model,
        scaling: &scale::Scaling,
        old: &State,
    ) -> Result<State, session::InvariantError> {
        let (state, _) = State::renewed_with_crash(model, scaling, old, policy::Crash::Off)?;
        Ok(state)
    }

    pub(crate) fn renewed_with_crash(
        model: &model::Model,
        scaling: &scale::Scaling,
        old: &State,
        crash: policy::Crash,
    ) -> Result<(State, bool), session::InvariantError> {
        let has_deactivated =
            (0..model.rows()).any(|r| old.rows.deactivated(slot::Row::from_slot(r)));
        let mut state = match crash {
            policy::Crash::Off => State::slack(model, scaling),
            _ if has_deactivated => State::slack(model, scaling),
            policy::Crash::Triangular => State::crash(model, scaling),
            policy::Crash::Auto => State::crash_auto(model, scaling),
        };
        state.rows = old.rows.clone();
        if !state.activate(model, scaling, old.costs.objective()) {
            return Err(session::InvariantError {
                at: "state::renewed objective",
            });
        }

        for (var, &bounds) in old.domain.boxes().iter() {
            if state.domain.bounds(var)? != bounds {
                state.placement().reshape(var, bounds, scaling)?;
            }
        }
        let crashed = state.partition.has_structurals(model.columns());
        Ok((state, crashed))
    }

    pub(crate) fn domain(&self) -> &domain::Domain {
        &self.domain
    }

    pub(crate) fn partition(&self) -> &partition::Partition {
        &self.partition
    }

    pub(crate) fn nonbasic(&self) -> &nonbasic::Nonbasic {
        &self.nonbasic
    }

    // The entries the nonbasic rows placed or moved since the last call.
    pub(crate) fn take_upkeep(&mut self) -> u64 {
        self.nonbasic.take_upkeep()
    }

    pub(crate) fn primal(&self) -> &primal::Primal {
        &self.primal
    }

    pub(crate) fn primal_mut(&mut self) -> &mut primal::Primal {
        &mut self.primal
    }

    pub(crate) fn price(&self) -> &price::Price {
        &self.price
    }

    pub(crate) fn costs(&self) -> &cost::Costs {
        &self.costs
    }

    pub(crate) fn moved(&self) -> &primal::Moved {
        &self.moved
    }

    pub(crate) fn rows(&self) -> &domain::Rows {
        &self.rows
    }

    // x_B is in line with every nonbasic again.
    pub(crate) fn settle_moved(&mut self) {
        self.moved.settle();
    }

    // The next update recomputes x_B instead of following the recorded moves.
    pub(crate) fn lose_moved(&mut self) {
        self.moved.lose();
    }

    // The entries a full copy of the iterate writes, as a hold takes one: every part's arrays,
    // counted from their lengths.
    pub(crate) fn footprint(&self) -> u64 {
        [
            self.domain.footprint(),
            self.partition.footprint(),
            self.nonbasic.footprint(),
            self.primal.footprint(),
            self.price.footprint(),
            self.costs.footprint(),
            self.moved.footprint(),
            self.rows.footprint(),
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    // The entries `resume` from `held` writes: the parts it copies, as long as the held ones.
    pub(crate) fn resumed_footprint(&self, held: &State) -> u64 {
        [
            held.partition.footprint(),
            held.nonbasic.footprint(),
            held.primal.footprint(),
            held.price.footprint(),
            self.costs.resumed_footprint(&held.costs),
            held.moved.footprint(),
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    pub(crate) fn capture_hold(&self) -> HeldState {
        HeldState {
            partition: self.partition.clone(),
            nonbasic: self.nonbasic.clone(),
            primal: self.primal.clone(),
            price: self.price.clone(),
            costs: self.costs.capture_hold(),
            moved: self.moved.clone(),
            #[cfg(debug_assertions)]
            domain: self.domain.clone(),
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldState) {
        held.partition.clone_from(&self.partition);
        held.nonbasic.clone_from(&self.nonbasic);
        held.primal.clone_from(&self.primal);
        held.price.clone_from(&self.price);
        self.costs.overwrite_hold(&mut held.costs);
        held.moved.clone_from(&self.moved);
        #[cfg(debug_assertions)]
        held.domain.clone_from(&self.domain);
    }

    pub(crate) fn resumed_hold_footprint(&self, held: &HeldState) -> u64 {
        [
            held.partition.footprint(),
            held.nonbasic.footprint(),
            held.primal.footprint(),
            held.price.footprint(),
            self.costs.resumed_hold_footprint(&held.costs),
            held.moved.footprint(),
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldState) -> Result<(), session::InvariantError> {
        #[cfg(debug_assertions)]
        if self.domain != held.domain || self.costs.objective() != held.costs.objective() {
            return Err(session::InvariantError {
                at: "state::resume off the hold's mark",
            });
        }

        self.partition.clone_from(&held.partition);
        self.nonbasic.clone_from(&held.nonbasic);
        self.primal.clone_from(&held.primal);
        self.price.clone_from(&held.price);
        self.costs.resume_hold(&held.costs);
        self.moved.clone_from(&held.moved);
        Ok(())
    }

    // The parts that say where each variable rests and what it is worth, lent together.
    pub(crate) fn placement(&mut self) -> partition::Placement<'_> {
        partition::Placement::new(
            &mut self.domain,
            &mut self.partition,
            &mut self.nonbasic,
            &mut self.primal,
            &self.price,
            &mut self.moved,
        )
    }

    // False, changing nothing, for an objective the model does not have.
    pub(crate) fn activate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        objective: objective::Id,
    ) -> bool {
        self.costs.activate(model, scaling, objective)
    }

    // A new row's logical, basic in a new position, so the basis stays nonsingular and keeps its
    // y and d. Its value comes from the next solve's prologue. The scaling is the grown model's,
    // whose row and column factors may all have changed, so the nonbasic rows are built afresh.
    pub(crate) fn append(
        &mut self,
        bounds: column::Bounds,
        factor: f64,
        strict: f64,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.domain.append(bounds, factor, strict);
        self.partition.append();
        self.primal.append();
        self.price.append();
        self.costs.append();
        self.moved.grow(self.partition.rows());
        self.rows.append();
        self.nonbasic = nonbasic::Nonbasic::new(scaling.by_row(), scaling.structurals());
        self.nonbasic.refill(&self.partition)
    }

    // A batch of new rows' logicals, each as `append` adds one, with the recorded moves dropped
    // and the nonbasic rows built afresh once over the grown model's scaling; under
    // `Charge::Rows` their upkeep is the first row's `append`'s, and `refilled_over` adds the
    // later ones' once the batch's factorisation has settled the partition they see.
    pub(crate) fn extend(
        &mut self,
        logicals: &[(column::Bounds, f64, f64)],
        scaling: &scale::Scaling,
        charge: rowset::Charge,
    ) -> Result<(), session::InvariantError> {
        let first = self.partition.rows() as usize;
        for &(bounds, factor, strict) in logicals {
            self.domain.append(bounds, factor, strict);
            self.partition.append();
            self.primal.append();
            self.price.append();
            self.costs.append();
            self.rows.append();
        }
        self.moved.grow(self.partition.rows());
        self.nonbasic = nonbasic::Nonbasic::new(scaling.by_row(), scaling.structurals());
        self.nonbasic.refill(&self.partition)?;
        if charge == rowset::Charge::Rows {
            self.nonbasic.refilled_to(first.saturating_add(1));
        }
        Ok(())
    }

    // Adds the nonbasic rows' upkeep that rebuilds over the models of each of `models` leading
    // rows would count, under the partition as it stands.
    pub(crate) fn refilled_over(&mut self, models: std::ops::Range<usize>) {
        self.nonbasic.refilled_over(models);
    }

    // Frees every listed row not yet deactivated. Every row is checked before the first change,
    // so a refused call changes nothing. Returns whether any row changed.
    pub(crate) fn deactivate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        rows: &[row::Id],
    ) -> Result<bool, row::DeactivationError> {
        let mut freed = Vec::new();
        for &row in rows {
            let var = State::logical(model, scaling, row)?;
            if !self.rows.deactivated(slot::Row::from(row)) {
                freed.push((row, var, domain::Rows::activity(model, row)?));
            }
        }

        let mut changed = false;
        for (row, var, bounds) in freed {
            let row = slot::Row::from(row);
            if self.rows.deactivated(row) {
                continue;
            }
            self.rows.deactivate(row, self.domain.bounds(var)?)?;
            self.placement().reshape(var, bounds, scaling)?;
            changed = true;
        }
        Ok(changed)
    }

    // Gives every listed deactivated row its own box back; returns whether any row changed.
    pub(crate) fn reactivate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        rows: &[row::Id],
    ) -> Result<bool, row::DeactivationError> {
        let vars = rows
            .iter()
            .map(|&row| Ok((row, State::logical(model, scaling, row)?)))
            .collect::<Result<Vec<_>, row::DeactivationError>>()?;

        let mut changed = false;
        for (row, var) in vars {
            if let Some(bounds) = self.rows.reactivate(slot::Row::from(row))? {
                self.placement().reshape(var, bounds, scaling)?;
                changed = true;
            }
        }
        Ok(changed)
    }

    // An undone box change. A deactivated row's logical keeps its activity range, and the box
    // undone to is the one it gets back when the row is reactivated.
    pub(crate) fn unwind_box(
        &mut self,
        var: slot::Var,
        previous: column::Bounds,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        if self.rows.saved(var).is_some() {
            return self.rows.keep(var, previous);
        }

        self.placement().reshape(var, previous, scaling)
    }

    // The active objective at 2^-exponent, and y and d with it, each an exact power of two.
    pub(crate) fn rescale_costs(&mut self, exponent: i32) -> counter::Pass {
        self.costs.rescale(exponent)
    }

    pub(crate) fn scale_prices(&mut self, factor: f64) -> counter::Pass {
        self.price.scale(factor)
    }

    pub(crate) fn restore_costs(&mut self) {
        self.costs.restore();
    }

    // cᵀx under the working costs: a pass over the variables whose working cost may be nonzero
    // while every value of x is finite, otherwise over every variable. Both give the same value
    // up to the sign of a zero.
    pub(crate) fn working_objective(
        &self,
    ) -> Result<(f64, counter::Pass), session::InvariantError> {
        let costs = self.costs.working_values();

        Ok(match self.primal.finiteness() {
            primal::Finiteness::Finite => (
                self.primal.dot_over(costs, self.costs.support())?,
                counter::Pass::over(self.costs.support().reads()),
            ),
            primal::Finiteness::NonFinite => (
                self.primal.dot(costs),
                counter::Pass::over(u64::from(self.partition.vars())),
            ),
        })
    }

    pub(crate) fn infeasibility(
        &self,
        var: slot::Var,
        allowance: domain::Allowance,
    ) -> Result<f64, session::InvariantError> {
        self.domain
            .violation(var, self.primal.value(var)?, allowance)
    }

    pub(crate) fn factorise(
        &mut self,
        factor: &mut factor::Factor,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        let factorised = self.partition.factorise(factor, matrix, cancel)?;

        if let factor::Factorised::Repaired { replacements } = &factorised {
            self.moved.lose();
            for &(position, displaced) in replacements {
                let side = self
                    .domain
                    .nearer(displaced, self.primal.value(displaced)?)?;

                self.partition.displace(position, displaced, side)?;
                self.placement().settle(displaced)?;
            }
            self.nonbasic.refill(&self.partition)?;
        }
        Ok(factorised)
    }

    pub(crate) fn load_basics(
        &mut self,
        solved: &scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        self.primal.load(solved, &self.partition)
    }

    // Returns the dual residual.
    #[cfg(test)]
    pub(crate) fn load_duals(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
    ) -> Result<f64, session::InvariantError> {
        self.load_duals_scoped(solved, scaling, partition::ColumnScope::All)
    }

    pub(crate) fn load_duals_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        scope: partition::ColumnScope<'_>,
    ) -> Result<f64, session::InvariantError> {
        self.price
            .load_scoped(solved, scaling, &self.costs, &self.partition, scope)
    }

    pub(crate) fn load_duals_compensated_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(f64, f64), session::InvariantError> {
        self.price
            .load_compensated_scoped(solved, scaling, &self.costs, &self.partition, scope)
    }

    pub(crate) fn load_phase1_duals_scoped(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
        w_basic: &[f64],
        scope: partition::ColumnScope<'_>,
    ) -> Result<(f64, u64), session::InvariantError> {
        self.price
            .load_phase1_scoped(solved, scaling, w_basic, &self.partition, scope)
    }

    pub(crate) fn set_reduced(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.price.set_reduced(var, value)
    }

    pub(crate) fn add_dual(
        &mut self,
        row: slot::Row,
        delta: f64,
    ) -> Result<(), session::InvariantError> {
        self.price.add_dual(row, delta)
    }

    pub(crate) fn copy_duals_from_slice(
        &mut self,
        values: &[f64],
    ) -> Result<(), session::InvariantError> {
        self.price.copy_duals_from_slice(values)
    }

    pub(crate) fn perturb(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        let delta = self.costs.perturb(var, value)?;

        self.price.add_reduced(var, delta)
    }

    pub(crate) fn step_duals(
        &mut self,
        theta: f64,
        rho: &scattered::Scattered<slot::Row>,
        row: &scattered::Scattered<slot::Var>,
        (leaving, tolerance): (slot::Var, f64),
    ) -> Result<(), session::InvariantError> {
        self.price
            .step(theta, (rho, row), leaving, &self.partition, tolerance)
    }

    pub(crate) fn step_duals_primal(
        &mut self,
        theta: f64,
        rho: &scattered::Scattered<slot::Row>,
        row: &scattered::Scattered<slot::Var>,
        (entering, leaving): (slot::Var, slot::Var),
    ) -> Result<(), session::InvariantError> {
        self.price
            .step_primal(theta, (rho, row), (entering, leaving), &self.partition)
    }

    pub(crate) fn step_phase1_duals_primal(
        &mut self,
        theta: f64,
        rho: &scattered::Scattered<slot::Row>,
        row: &scattered::Scattered<slot::Var>,
        (entering, leaving, leaving_weight): (slot::Var, slot::Var, f64),
    ) -> Result<(), session::InvariantError> {
        self.price.step_phase1_exchange(
            theta,
            (rho, row),
            (entering, leaving, leaving_weight),
            &self.partition,
        )
    }

    pub(crate) fn shift_duals_primal(
        &mut self,
        rho: &scattered::Scattered<slot::Row>,
        row: &scattered::Scattered<slot::Var>,
    ) -> Result<(), session::InvariantError> {
        self.price.shift_duals_primal(rho, row, &self.partition)
    }

    // After a pivot's flips, shifts and exchange: the nonbasics its step left beyond the dual
    // tolerance that no ratio test bounded stay listed.
    pub(crate) fn settle_crossed(&mut self, tolerance: f64) -> Result<(), session::InvariantError> {
        self.price.settle(&self.partition, &self.domain, tolerance)
    }

    // Whether the carried d holds a nonbasic a step left beyond the dual tolerance.
    pub(crate) fn crossed(&self, tolerance: f64) -> Result<bool, session::InvariantError> {
        self.price.crossed(&self.partition, &self.domain, tolerance)
    }

    // Shifts the working cost so that d_j is exactly zero; returns the d_j it removed.
    pub(crate) fn shift_to_zero(&mut self, var: slot::Var) -> Result<f64, session::InvariantError> {
        let d = self.price.reduced(var)?;

        if d != 0.0 {
            self.costs.shift(var, -d)?;
            self.price.set_reduced(var, 0.0)?;
        }
        Ok(d)
    }

    pub(crate) fn wrong_signed(&self, var: slot::Var) -> Result<bool, session::InvariantError> {
        self.price.wrong_signed(var, &self.partition)
    }

    pub(crate) fn flip_delta(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
        self.domain.flip(var, self.partition.status(var)?)
    }

    #[cfg(test)]
    pub(crate) fn set_dual(
        &mut self,
        row: slot::Row,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.price.set_dual(row, value)
    }

    fn logical(
        model: &model::Model,
        scaling: &scale::Scaling,
        row: row::Id,
    ) -> Result<slot::Var, row::DeactivationError> {
        bound::Target::Row(row)
            .var(model, scaling)
            .map_err(|_| row::DeactivationError::UnknownRow(row))
    }
}
