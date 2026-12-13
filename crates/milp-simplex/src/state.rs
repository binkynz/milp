//! Compose the iterate's boxes, partition, nonbasic row cache, primal/dual vectors, working costs and move log into one State so multi-part mutations stay consistent.

pub(crate) mod domain;
pub(crate) mod partition;
pub(crate) mod price;

use crate::index::Key as _;
use crate::model::{self, column, objective, row};
use crate::session::{self, rowset::cut};
use crate::sparse::{self, scattered};
use crate::state::domain::nonbasic;
use crate::state::partition::primal;
use crate::state::price::cost;
use crate::{bound, counter, factor, scale, slot};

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
        let mut state = State {
            rows: old.rows.clone(),
            ..State::slack(model, scaling)
        };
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
        Ok(state)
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

    // Back to a held iterate, into the buffers already here. The trail stands where it stood at
    // the hold, so the boxes and the active objective are the held ones and are not copied.
    pub(crate) fn resume(&mut self, held: &State) -> Result<(), session::InvariantError> {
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
        self.costs.resume(&held.costs);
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
        charge: cut::Charge,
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
        if charge == cut::Charge::Rows {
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
    pub(crate) fn load_duals(
        &mut self,
        solved: &scattered::Scattered<slot::Row>,
        scaling: &scale::Scaling,
    ) -> Result<f64, session::InvariantError> {
        self.price
            .load(solved, scaling, &self.costs, &self.partition)
    }

    pub(crate) fn set_reduced(
        &mut self,
        var: slot::Var,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.price.set_reduced(var, value)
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

/// Lower-triangular structural crash basis.
///
/// Deterministic column-singleton front peeling followed by a sparse Bixby column pass over untouched rows (`[front, unplaced, bixby]` permuted upper triangularity), preferring free/one-sided columns and equality/bounded rows under numerical pivot thresholds.
///
/// # References
///
/// - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
/// - Robert E. Bixby (1992). Implementing the simplex method: the initial basis. ORSA Journal on Computing 4(3):267-284.
mod crash {
    use std::collections::BTreeSet;

    use crate::index::Key as _;
    use crate::model::{self, objective};
    use crate::{policy, scale, slot};

    // Pivot acceptance thresholds on the scaled matrix, ensuring the triangular diagonal stays
    // bounded away from zero and avoiding huge multipliers during initial LU factorisation.
    const ABS_PIVOT_MIN: f64 = 1e-7;
    const COL_PIVOT_REL: f64 = 1e-2;
    const ROW_PIVOT_REL: f64 = 1e-3;

    // Deterministic floating-point total order key wrapper for sorting candidate columns.
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct ScaledCost(u64);

    impl ScaledCost {
        fn of(cost: f64) -> ScaledCost {
            let abs = if cost.is_finite() { cost.abs() } else { 0.0 };
            ScaledCost(abs.to_bits())
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RowBoundKind {
        Equality,
        Boxed,
        AtMost,
        AtLeast,
        Free,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ColSteeringKind {
        Free,
        LowerOwned,
        UpperOwned,
        Boxed,
    }

    struct Profile<'a> {
        scaling: &'a scale::Scaling,
        row_tiers: Vec<Option<u8>>,
        row_kind: Vec<RowBoundKind>,
        row_max: Vec<f64>,
        row_len: Vec<usize>,
        col_tiers: Vec<Option<u8>>,
        col_steering: Vec<ColSteeringKind>,
        col_max: Vec<f64>,
        col_cost: Vec<ScaledCost>,
        signed_cost: Vec<f64>,
    }

    struct Work {
        placed: Vec<Option<slot::Var>>,
        row_removed: Vec<bool>,
        col_used: Vec<bool>,
        col_deg: Vec<usize>,
        y_est: Vec<f64>,
        d_est: Vec<f64>,
        boxed_at_upper: Vec<bool>,
    }

    // Builds a deterministic permuted upper-triangular structural crash basis assignment.
    //
    // Each entry `placed[row]` is `Some(var)` when structural column `var` replaces row `row`'s
    // logical variable, or `None` when the row retains its logical. Under the block order
    // `[front, unplaced, bixby]` (where `front` peels column singletons and `bixby` greedily places
    // sparse columns onto rows untouched by earlier `bixby` columns), every entry strictly below the
    // diagonal of the selected basis matrix is identically zero and every diagonal entry satisfies
    // the numerical pivot thresholds.
    pub(crate) fn crash(model: &model::Model, scaling: &scale::Scaling) -> Vec<Option<slot::Var>> {
        let row_count = model.rows();
        let col_count = model.columns();
        if row_count == 0 || col_count == 0 {
            return vec![None; row_count as usize];
        }

        let (profile, mut work) = Profile::build(model, scaling, row_count, col_count);
        profile.peel_front(col_count, &mut work);
        profile.bixby_pass(col_count, &mut work);

        work.placed
    }

    impl<'a> Profile<'a> {
        fn build(
            model: &model::Model,
            scaling: &'a scale::Scaling,
            row_count: u32,
            col_count: u32,
        ) -> (Profile<'a>, Work) {
            let rows = row_count as usize;
            let cols = col_count as usize;
            let mut row_tiers = Vec::with_capacity(rows);
            let mut row_kind = Vec::with_capacity(rows);
            let mut row_max = Vec::with_capacity(rows);
            let mut row_len = Vec::with_capacity(rows);

            for slot in 0..row_count {
                let (tier, kind) = model.ranges().get(slot::Row::from_slot(slot)).map_or(
                    (None, RowBoundKind::Free),
                    |c| {
                        let steering = c.steering();
                        if steering.lower.is_steering() && steering.upper.is_steering() {
                            // Keep logicals basic in doubly-free rows.
                            (None, RowBoundKind::Free)
                        } else if !steering.any() && c.lower() == c.upper() {
                            (Some(0), RowBoundKind::Equality)
                        } else if !steering.any() {
                            (Some(1), RowBoundKind::Boxed)
                        } else if steering.lower.is_steering() {
                            (Some(2), RowBoundKind::AtMost)
                        } else {
                            (Some(2), RowBoundKind::AtLeast)
                        }
                    },
                );
                row_tiers.push(tier);
                row_kind.push(kind);

                let max_abs = scaling
                    .by_row()
                    .line(slot)
                    .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                    .unwrap_or(0.0);
                row_max.push(max_abs);
                row_len.push(scaling.by_row().length(slot).unwrap_or(0));
            }

            let mut col_tiers = Vec::with_capacity(cols);
            let mut col_steering = Vec::with_capacity(cols);
            let mut col_max = Vec::with_capacity(cols);
            let mut col_deg = Vec::with_capacity(cols);
            let mut raw_cost = vec![0.0_f64; cols];

            if let Some(entries) = model.objective(objective::Id::new(0)) {
                for &(var, cost) in entries {
                    if let Some(slot) = raw_cost.get_mut(var.slot()) {
                        *slot = (cost as f64) * scaling.column_factor(var);
                    }
                }
            }

            for slot in 0..col_count {
                let var = slot::Var::from_slot(slot);
                let (tier, steer_kind) =
                    match (model.boxes().get(var), model.column_steering().get(var)) {
                        (Some(bounds), Some(steering)) => {
                            let kind =
                                if steering.lower.is_steering() && steering.upper.is_steering() {
                                    ColSteeringKind::Free
                                } else if steering.lower.is_steering() {
                                    ColSteeringKind::UpperOwned
                                } else if steering.upper.is_steering() {
                                    ColSteeringKind::LowerOwned
                                } else {
                                    ColSteeringKind::Boxed
                                };
                            if bounds.lower() == bounds.upper() {
                                // Fixed columns always belong nonbasic, even when flagged as steering.
                                (None, kind)
                            } else if steering.lower.is_steering() && steering.upper.is_steering() {
                                (Some(0), kind)
                            } else if steering.lower.is_steering() ^ steering.upper.is_steering() {
                                (Some(1), kind)
                            } else {
                                (Some(2), kind)
                            }
                        }
                        _ => (None, ColSteeringKind::Boxed),
                    };
                col_tiers.push(tier);
                col_steering.push(steer_kind);

                let max_abs = scaling
                    .by_column()
                    .line(slot)
                    .map(|iter| iter.fold(0.0_f64, |acc, (_, v)| acc.max(v.abs())))
                    .unwrap_or(0.0);
                col_max.push(max_abs);
                col_deg.push(scaling.by_column().length(slot).unwrap_or(0));
            }

            let col_cost = raw_cost.iter().copied().map(ScaledCost::of).collect();
            let boxed_at_upper = raw_cost.iter().map(|&c| c < 0.0).collect();
            let d_est = raw_cost.clone();
            let profile = Profile {
                scaling,
                row_tiers,
                row_kind,
                row_max,
                row_len,
                col_tiers,
                col_steering,
                col_max,
                col_cost,
                signed_cost: raw_cost,
            };
            let work = Work {
                placed: vec![None; rows],
                row_removed: vec![false; rows],
                col_used: vec![false; cols],
                col_deg,
                y_est: vec![0.0; rows],
                d_est,
                boxed_at_upper,
            };

            (profile, work)
        }

        fn admissible(&self, row: usize, col: usize, val: f64) -> bool {
            let c_max = self.col_max.get(col).copied().unwrap_or(0.0);
            let r_max = self.row_max.get(row).copied().unwrap_or(0.0);
            let abs = val.abs();

            abs >= ABS_PIVOT_MIN && abs >= COL_PIVOT_REL * c_max && abs >= ROW_PIVOT_REL * r_max
        }

        fn is_row_dual_bad(&self, row: usize, cand_y: f64) -> bool {
            let tol = policy::DUAL_FEASIBILITY;
            match self
                .row_kind
                .get(row)
                .copied()
                .unwrap_or(RowBoundKind::Free)
            {
                RowBoundKind::AtMost => cand_y > tol,
                RowBoundKind::AtLeast => cand_y < -tol,
                RowBoundKind::Equality | RowBoundKind::Boxed | RowBoundKind::Free => false,
            }
        }

        fn row_induces_bad_duals(
            &self,
            r_u32: u32,
            skip_col: usize,
            cand_y: f64,
            work: &Work,
        ) -> bool {
            if cand_y == 0.0 {
                return false;
            }
            let Some(row_entries) = self.scaling.by_row().line(r_u32) else {
                return false;
            };
            let tol = policy::DUAL_FEASIBILITY;
            for (var, entry) in row_entries {
                let k = var.slot();
                if k == skip_col || work.col_used.get(k) != Some(&false) {
                    continue;
                }
                if self.col_tiers.get(k).copied().flatten().is_none() {
                    continue;
                }
                let cur_d = work.d_est.get(k).copied().unwrap_or(0.0);
                let new_d = cur_d - entry * cand_y;
                let steering = self
                    .col_steering
                    .get(k)
                    .copied()
                    .unwrap_or(ColSteeringKind::Boxed);
                let bad = match steering {
                    ColSteeringKind::Free => new_d.abs() > cur_d.abs() + tol,
                    ColSteeringKind::LowerOwned => cur_d >= -tol && new_d < -tol,
                    ColSteeringKind::UpperOwned => cur_d <= tol && new_d > tol,
                    ColSteeringKind::Boxed => {
                        let at_upper = work.boxed_at_upper.get(k).copied().unwrap_or(false);
                        if cur_d > 0.0 || (cur_d == 0.0 && !at_upper) {
                            new_d < -tol
                        } else {
                            new_d > tol
                        }
                    }
                };
                if bad {
                    return true;
                }
            }
            false
        }

        fn commit_placement(&self, r: usize, c: usize, val: f64, work: &mut Work) {
            let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
            let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
            if let Some(slot) = work.placed.get_mut(r) {
                *slot = Some(slot::Var::from_slot(c_u32));
            }
            if let Some(flag) = work.col_used.get_mut(c) {
                *flag = true;
            }
            let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
            let y_r = if val != 0.0 { d_c / val } else { 0.0 };
            if let Some(y_slot) = work.y_est.get_mut(r) {
                *y_slot = y_r;
            }
            if y_r != 0.0
                && let Some(row_entries) = self.scaling.by_row().line(r_u32)
            {
                for (var, entry) in row_entries {
                    if let Some(d_slot) = work.d_est.get_mut(var.slot()) {
                        *d_slot -= entry * y_r;
                    }
                }
            }
        }

        fn peel_front(&self, col_count: u32, work: &mut Work) {
            let mut queue: BTreeSet<(u8, bool, bool, u8, u32)> = BTreeSet::new();

            for c in 0..col_count {
                self.enqueue_if_singleton(c, work, &mut queue);
            }

            while let Some((_, _, _, _, c_u32)) = queue.pop_first() {
                let c = c_u32 as usize;
                if work.col_used.get(c).copied() != Some(false)
                    || work.col_deg.get(c).copied() != Some(1)
                {
                    continue;
                }
                let Some((row, val)) = self.scaling.by_column().line(c_u32).and_then(|mut iter| {
                    iter.find(|(r, _)| work.row_removed.get(r.slot()) == Some(&false))
                }) else {
                    continue;
                };
                let r_u32 = row.slot() as u32;
                let r = row.slot();
                let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                    continue;
                };
                if !self.admissible(r, c, val) {
                    continue;
                }
                let c_tier = self.col_tiers.get(c).copied().flatten();
                let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
                if c_tier == Some(2) && d_c.abs() > 0.0 {
                    if r_tier == 2 {
                        continue;
                    }
                    if self.row_induces_bad_duals(r_u32, c, d_c / val, work) {
                        continue;
                    }
                }

                self.commit_placement(r, c, val, work);
                if let Some(flag) = work.row_removed.get_mut(r) {
                    *flag = true;
                }

                if let Some(row_entries) = self.scaling.by_row().line(r_u32) {
                    for (var, _) in row_entries {
                        let nc = var.slot();
                        if work.col_used.get(nc) == Some(&false) {
                            if let Some(deg) = work.col_deg.get_mut(nc) {
                                *deg = deg.saturating_sub(1);
                            }
                            self.enqueue_if_singleton(var.slot() as u32, work, &mut queue);
                        }
                    }
                }
            }
        }

        fn enqueue_if_singleton(
            &self,
            c_u32: u32,
            work: &Work,
            queue: &mut BTreeSet<(u8, bool, bool, u8, u32)>,
        ) {
            let c = c_u32 as usize;
            if work.col_used.get(c) != Some(&false) || work.col_deg.get(c) != Some(&1) {
                return;
            }
            let Some(c_tier) = self.col_tiers.get(c).copied().flatten() else {
                return;
            };
            let Some((row, val)) = self.scaling.by_column().line(c_u32).and_then(|mut iter| {
                iter.find(|(r, _)| work.row_removed.get(r.slot()) == Some(&false))
            }) else {
                return;
            };
            let r = row.slot();
            let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                return;
            };
            if self.admissible(r, c, val) {
                let signed = self.signed_cost.get(c).copied().unwrap_or(0.0);
                let is_nonzero_boxed = c_tier == 2 && signed != 0.0;
                let row_dual_bad = if r_tier == 2 && val != 0.0 {
                    let cand_y = work.d_est.get(c).copied().unwrap_or(0.0) / val;
                    cand_y != 0.0 && self.is_row_dual_bad(r, cand_y)
                } else {
                    false
                };
                queue.insert((c_tier, is_nonzero_boxed, row_dual_bad, r_tier, c_u32));
            }
        }

        fn bixby_pass(&self, col_count: u32, work: &mut Work) {
            let mut row_touched = work.row_removed.clone();
            let mut candidates: Vec<(u8, usize, ScaledCost, u32)> = Vec::new();

            for c_u32 in 0..col_count {
                let c = c_u32 as usize;
                if work.col_used.get(c) != Some(&false) {
                    continue;
                }
                let Some(tier) = self.col_tiers.get(c).copied().flatten() else {
                    continue;
                };
                let len = self.scaling.by_column().length(c_u32).unwrap_or(0);
                if len == 0 {
                    continue;
                }
                let cost = self.col_cost.get(c).copied().unwrap_or(ScaledCost(0));
                candidates.push((tier, len, cost, c_u32));
            }
            candidates.sort_unstable();

            for (tier, _, _, c_u32) in candidates {
                let c = c_u32 as usize;
                let Some(iter) = self.scaling.by_column().line(c_u32) else {
                    continue;
                };
                let d_c = work.d_est.get(c).copied().unwrap_or(0.0);
                let is_nonzero_boxed = tier == 2 && d_c.abs() > 0.0;

                let mut best: Option<(bool, u8, usize, u32, f64)> = None;
                for (row, val) in iter {
                    let r = row.slot();
                    if row_touched.get(r) != Some(&false) {
                        continue;
                    }
                    let Some(r_tier) = self.row_tiers.get(r).copied().flatten() else {
                        continue;
                    };
                    if is_nonzero_boxed && r_tier == 2 {
                        continue;
                    }
                    if !self.admissible(r, c, val) {
                        continue;
                    }
                    let cand_y = d_c / val;
                    let row_dual_bad =
                        r_tier == 2 && cand_y != 0.0 && self.is_row_dual_bad(r, cand_y);
                    let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                    let len = self.row_len.get(r).copied().unwrap_or(0);
                    let better_than_best = match best {
                        None => true,
                        Some((best_bad, best_tier, best_len, best_r, _)) => {
                            (row_dual_bad, r_tier, len, r_u32)
                                < (best_bad, best_tier, best_len, best_r)
                        }
                    };
                    if !better_than_best {
                        continue;
                    }
                    if is_nonzero_boxed && self.row_induces_bad_duals(r_u32, c, cand_y, work) {
                        continue;
                    }
                    best = Some((row_dual_bad, r_tier, len, r_u32, val));
                }

                if let Some((_, _, _, r_u32, val)) = best {
                    self.commit_placement(r_u32 as usize, c, val, work);
                    if let Some(hit_rows) = self.scaling.by_column().line(c_u32) {
                        for (row, _) in hit_rows {
                            if let Some(flag) = row_touched.get_mut(row.slot()) {
                                *flag = true;
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use crate::index::Key as _;
        use crate::model::{builder, column, fixture, row};
        use crate::{policy, session};
        use crate::{scale, slot, solve, state};

        #[test]
        fn crash_prefers_free_and_skips_fixed_steered_columns() {
            let mut builder = builder::Builder::new();
            let x0 = builder
                .steered(fixture::bounds(1, 1), column::Steering::BOTH)
                .unwrap();
            let x1 = builder.column(fixture::bounds(0, 5)).unwrap();
            let x2 = builder
                .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
                .unwrap();
            builder
                .row(
                    fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
                    row::Range::Equal(4),
                )
                .unwrap();
            builder
                .row(fixture::terms([(x1, 1)]), row::Range::AtMost(3))
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms([(x0, 1), (x1, 2), (x2, 3)]))
                .unwrap();
            let built = builder.build();
            let scaling = scale::Scaling::new(&built);

            let placed = super::crash(&built, &scaling);
            let placed_vars: Vec<_> = placed.iter().copied().flatten().collect();
            // Fixed steered x0 must never enter; free x2 enters ahead of bounded columns.
            assert!(!placed_vars.contains(&slot::Var::from(x0)));
            assert!(placed_vars.contains(&slot::Var::from(x2)));

            let partition =
                state::partition::Partition::crash(built.columns(), built.rows(), &placed);
            let mut nonbasic =
                state::domain::nonbasic::Nonbasic::new(scaling.by_row(), built.columns());
            assert!(nonbasic.refill(&partition).is_ok());
            let crashed = state::State::crash(&built, &scaling);
            assert!(
                !state::State::renewed(&built, &scaling, &crashed)
                    .unwrap()
                    .partition()
                    .has_structurals(built.columns())
            );
        }

        #[test]
        fn crash_bixby_pass_and_threshold_rejection_work_without_singletons() {
            let mut builder = builder::Builder::new();
            let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
            let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
            // Zero singletons: 2x2 non-singleton equality system with non-orthogonal columns, plus
            // one column whose smaller coefficient (1 vs 200 -> 0.005 < COL_PIVOT_REL = 0.01) is
            // rejected on row 0 by numerical pivot threshold.
            builder
                .row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::Equal(4))
                .unwrap();
            builder
                .row(fixture::terms([(x0, 200), (x1, 3)]), row::Range::Equal(10))
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms([(x0, -2), (x1, -3)]))
                .unwrap();
            let built = Arc::new(builder.build());
            let scaling = scale::Scaling::new(&built);

            let placed = super::crash(&built, &scaling);
            assert!(placed.iter().any(Option::is_some));

            let tri_settings = policy::SimplexPolicy {
                crash: policy::Crash::Triangular,
                ..policy::SimplexPolicy::default()
            };
            let mut tri_engine = session::Session::new(Arc::clone(&built), tri_settings);
            // Before solve: unweighed provenance is honest, never exact unit weights, and 0 upkeep.
            assert_eq!(tri_engine.counters().touched.linear.price, 0);
            assert_eq!(
                tri_engine.dual().pricing().weights().provenance(),
                crate::dual::devex::weight::Provenance::Unweighed
            );

            let request = solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(100)),
                cutoff: None,
                bound: solve::Bound::Each,
            };
            let mut off_engine = session::Session::new(built, policy::SimplexPolicy::default());
            let off_out = off_engine.solve(request).unwrap();
            let tri_out = tri_engine.solve(request).unwrap();
            match (off_out, tri_out) {
                (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
                    let a_safe = a.safe().unwrap().unwrap().value().approximate();
                    let b_safe = b.safe().unwrap().unwrap().value().approximate();
                    assert!((a_safe - b_safe).abs() < 1e-9, "{a_safe} vs {b_safe}");
                    assert!(b_safe <= a_safe + 1e-9);
                }
                other => panic!("expected optimal solutions, got {other:?}"),
            }
            assert_eq!(
                tri_engine.dual().pricing().weights().provenance(),
                crate::dual::devex::weight::Provenance::Exact
            );
            // After solving on small LP, tableau edge weights are weighed exact norms (not stale 1.0).
            let tableau = tri_engine.tableau().unwrap();
            let mut any_non_unit = false;
            for (pos, _) in tableau.header() {
                let weight = tableau.edge_weight(&pos).unwrap();
                assert!(weight > 0.0 && weight.is_finite());
                if (weight - 1.0).abs() > 1e-6 {
                    any_non_unit = true;
                }
            }
            assert!(any_non_unit);
        }

        #[test]
        fn crash_triangular_handles_pre_solve_append_row() {
            let mut builder = builder::Builder::new();
            let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
            let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
            builder
                .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(6))
                .unwrap();
            let (builder, _) = builder
                .objective(fixture::terms([(x0, -1), (x1, -2)]))
                .unwrap();
            let built = Arc::new(builder.build());

            let mut engine = session::Session::new(
                built,
                policy::SimplexPolicy {
                    crash: policy::Crash::Triangular,
                    ..policy::SimplexPolicy::default()
                },
            );
            engine
                .append_row(fixture::terms([(x0, 1)]), row::Range::AtMost(4))
                .unwrap();
            assert_eq!(
                engine.dual().pricing().weights().provenance(),
                crate::dual::devex::weight::Provenance::Unweighed
            );

            let out = engine
                .solve(solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(100)),
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap();
            assert!(matches!(out, solve::Outcome::Optimal(_)));
            assert_eq!(
                engine.dual().pricing().weights().provenance(),
                crate::dual::devex::weight::Provenance::Exact
            );
        }

        #[test]
        fn crash_pivot_zero_fallback_preserves_tightened_bounds_and_objective() {
            // Inject an initial Residual fault at pivot 0 on a crashed structural basis and verify
            // Engine::solve falls back to slack cleanly while preserving caller tightenings, active
            // objective, work/diagnostic parity, and resetting proof multipliers.
            let mut builder = builder::Builder::new();
            let x0 = builder.column(fixture::bounds(0, 100)).unwrap();
            let x1 = builder.column(fixture::bounds(0, 100)).unwrap();
            builder
                .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(10))
                .unwrap();
            builder
                .row(fixture::terms([(x0, 1), (x1, -1)]), row::Range::AtLeast(2))
                .unwrap();
            let (mut builder, first) = builder
                .objective(fixture::terms([(x0, 1), (x1, 1)]))
                .unwrap();
            let second = builder
                .objective(fixture::terms([(x0, 2), (x1, 3)]))
                .unwrap();
            let built = Arc::new(builder.build());

            let settings = policy::SimplexPolicy {
                crash: policy::Crash::Triangular,
                ..policy::SimplexPolicy::default()
            };
            let mut crashed = session::Session::new(Arc::clone(&built), settings);
            let _ = crashed.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
            let _ = crashed.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
            crashed.activate(second).unwrap();
            assert_ne!(first, second);
            crashed
                .dual_mut()
                .basis_mut()
                .inverse_mut()
                .inject(crate::dual::basis::fault::Fault {
                    check: crate::dual::basis::fault::Check::Residual,
                    ..crate::dual::basis::fault::Fault::default()
                });

            let mut baseline = session::Session::new(
                built,
                policy::SimplexPolicy {
                    crash: policy::Crash::Off,
                    ..policy::SimplexPolicy::default()
                },
            );
            let _ = baseline.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
            let _ = baseline.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
            baseline.activate(second).unwrap();

            let request = solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(200)),
                cutoff: None,
                bound: solve::Bound::Each,
            };
            match (
                crashed.solve(request).unwrap(),
                baseline.solve(request).unwrap(),
            ) {
                (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
                    let a_val = a.safe().unwrap().unwrap().value().approximate();
                    let b_val = b.safe().unwrap().unwrap().value().approximate();
                    assert!((a_val - b_val).abs() < 1e-9, "{a_val} vs {b_val}");
                }
                other => panic!("expected optimal solutions, got {other:?}"),
            }
            assert_eq!(crashed.counters().solves, 2);
            assert_eq!(
                crashed.counters().touched.linear.factor,
                crashed.diagnostics().algebra.factor
            );
            assert_eq!(
                crashed.counters().touched.passes.eliminated,
                crashed.diagnostics().algebra.eliminated
            );
            assert!(crashed.multipliers().is_none());
        }

        #[test]
        fn crash_auto_places_triangular_blocks_without_steering_standins_across_ladder() {
            for k in [1_usize, 2, 3, 4, 8] {
                let mut builder = builder::Builder::new();
                let mut obj_terms = Vec::new();
                let mut xs = Vec::with_capacity(k);
                let mut frees = Vec::with_capacity(k);
                for idx in 0..k {
                    let f = builder
                        .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                        .unwrap();
                    let x = builder
                        .steered(
                            fixture::bounds(1, 1000),
                            column::Steering::of(
                                column::SideRole::Owned,
                                column::SideRole::Steering,
                            ),
                        )
                        .unwrap();
                    let y = builder.column(fixture::bounds(0, 10)).unwrap();
                    frees.push(f);
                    xs.push(x);
                    builder
                        .row(fixture::terms([(f, 1), (x, 2)]), row::Range::Equal(8))
                        .unwrap();
                    builder
                        .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
                        .unwrap();
                    let w = i64::try_from(idx + 1).unwrap();
                    obj_terms.extend([(f, 2), (x, 5 + (w % 3)), (y, 3)]);
                }
                let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
                let built = Arc::new(builder.build());
                let scaling = scale::Scaling::new(&built);

                let placed = super::crash(&built, &scaling);
                let placed_count = placed.iter().filter(|e| e.is_some()).count();
                assert!(
                    placed_count * 4 >= built.rows() as usize,
                    "k={k} placed={placed_count} rows={}",
                    built.rows()
                );

                let crashed_state = state::State::crash_auto(&built, &scaling);
                // No nonbasic variable/logical should rest on a steering stand-in.
                for (var, status) in crashed_state.partition().statuses() {
                    if matches!(status, state::partition::Status::Basic(_)) {
                        continue;
                    }
                    let val = crashed_state.domain().rest(var, status).unwrap().unwrap();
                    assert!(
                        val.abs() < 1e12,
                        "k={k} {var:?} at {status:?} rested on steering stand-in {val}"
                    );
                }

                let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
                let mut auto_eng = session::Session::new(
                    Arc::clone(&built),
                    policy::SimplexPolicy {
                        crash: policy::Crash::Auto,
                        ..policy::SimplexPolicy::default()
                    },
                );
                let mut off_eng =
                    session::Session::new(Arc::clone(&built), policy::SimplexPolicy::default());
                let solve::Outcome::Optimal(auto_view) = auto_eng.solve(req).unwrap() else {
                    panic!("expected auto optimal for k={k}");
                };
                let solve::Outcome::Optimal(off_view) = off_eng.solve(req).unwrap() else {
                    panic!("expected off optimal for k={k}");
                };
                assert_eq!(
                    auto_view.safe().unwrap().unwrap().value(),
                    off_view.safe().unwrap().unwrap().value()
                );
                assert!(
                    auto_eng.counters().pivots <= off_eng.counters().pivots,
                    "k={k} crash_auto pivots={} > off pivots={}",
                    auto_eng.counters().pivots,
                    off_eng.counters().pivots
                );
            }
        }

        #[test]
        fn crash_bixby_skips_flip_inducing_boxed_placements_across_ladder() {
            for k in [1_usize, 2, 3, 4, 8] {
                let mut builder = builder::Builder::new();
                let mut obj_terms = Vec::new();
                for idx in 0..k {
                    // Wide boxed block: positive-cost variable `c` alongside zero-cost boxed
                    // neighbors in an equality row. Placing `c` with `cand_y > 0` would flip
                    // zero-cost neighbors to Upper; dual-aware bixby_pass skips it.
                    let c = builder.column(fixture::bounds(0, 10)).unwrap();
                    let n1 = builder.column(fixture::bounds(0, 10)).unwrap();
                    let n2 = builder.column(fixture::bounds(0, 10)).unwrap();
                    let n3 = builder.column(fixture::bounds(0, 10)).unwrap();
                    builder
                        .row(
                            fixture::terms([(c, 1), (n1, 1), (n2, 1), (n3, 1)]),
                            row::Range::Equal(3),
                        )
                        .unwrap();
                    builder
                        .row(fixture::terms([(c, 1), (n1, 2)]), fixture::between(1, 15))
                        .unwrap();
                    let w = i64::try_from(idx + 1).unwrap();
                    obj_terms.push((c, 5 + w));
                }
                let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
                let built = builder.build();
                let scaling = scale::Scaling::new(&built);

                let mut state = state::State::crash(&built, &scaling);
                let mut dual = crate::dual::Dual::new(&scaling, policy::SimplexPolicy::default());
                let mut counters = crate::counter::Counters::default();
                let mut clk = milp_core::clock::DetClock::new(
                    milp_core::clock::WorkerId::MAIN,
                    milp_core::clock::FamilyWeights::default(),
                );
                dual.begin(solve::Pivots::new(100), None);
                dual.start(&mut state, &scaling, &mut counters, None, &mut clk)
                    .unwrap();
                let flips = state
                    .placement()
                    .flip_infeasible(policy::DUAL_FEASIBILITY)
                    .unwrap();
                assert!(
                    flips <= u32::try_from(k).unwrap(),
                    "k={k} initial flips={flips} exceeded K"
                );
            }
        }

        #[test]
        fn crash_from_placed_rests_displaced_at_most_logicals_at_finite_upper_bound() {
            let mut builder = builder::Builder::new();
            let f = builder
                .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
                .unwrap();
            let x = builder.column(fixture::bounds(0, 10)).unwrap();
            builder
                .row(fixture::terms([(f, 1), (x, 1)]), row::Range::AtMost(5))
                .unwrap();
            builder
                .row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
                .unwrap();
            let (builder, _) = builder.objective(fixture::terms([(x, 3)])).unwrap();
            let built = builder.build();
            let scaling = scale::Scaling::new(&built);

            let crashed = state::State::crash(&built, &scaling);
            // Row 0 logical (slot 2) is displaced by free column `f` (`c_f = 0`, `AtMost(5)`):
            // it must rest at Status::Upper (5), never Status::Lower (-2^53 steering).
            let logical0 = slot::Var::from_slot(2);
            assert_eq!(
                crashed.partition().status(logical0).unwrap(),
                state::partition::Status::Upper
            );
            assert_eq!(
                crashed
                    .domain()
                    .rest(logical0, state::partition::Status::Upper)
                    .unwrap(),
                Some(5.0)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::index::Key as _;
    use crate::model::{
        self, {builder, fixture},
    };
    use crate::sparse::scattered;
    use crate::state::partition::primal;
    use crate::state::price::cost;
    use crate::state::{self, domain, partition};
    use crate::{policy, scale, slot};

    // Two unit columns in one row x0 + x1 in [0, 2], costs 3 and −4.
    fn model() -> model::Model {
        let mut builder = builder::Builder::new();
        let first = builder.column(fixture::bounds(0, 1)).unwrap();
        let second = builder.column(fixture::bounds(0, 1)).unwrap();
        builder
            .row(
                fixture::terms([(first, 1), (second, 1)]),
                fixture::between(0, 2),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(first, 3), (second, -4)]))
            .unwrap();

        builder.build()
    }

    // The pair on the slack basis.
    fn pair() -> state::State {
        let model = model();

        state::State::slack(&model, &scale::Scaling::new(&model))
    }

    fn var(slot: u32) -> slot::Var {
        slot::Var::from_slot(slot)
    }

    #[test]
    fn flipping_moves_only_wrong_signed_nonbasics_and_their_values() {
        let mut state = pair();
        state.set_reduced(var(0), 3.0).unwrap();
        state.set_reduced(var(1), -4.0).unwrap();

        let flipped = state
            .placement()
            .flip_infeasible(policy::DUAL_FEASIBILITY)
            .unwrap();

        assert_eq!(flipped, 1);
        assert_eq!(
            state.partition().status(var(1)).unwrap(),
            partition::Status::Upper
        );
        assert_eq!(state.primal().value(var(1)).unwrap(), 1.0);
        assert_eq!(
            state.partition().status(var(0)).unwrap(),
            partition::Status::Lower
        );
    }

    #[test]
    fn a_basic_variable_changes_status_only_through_a_pivot() {
        let mut state = pair();
        let logical = var(2);
        let position = slot::Position::from_slot(0);
        let mut column = scattered::Scattered::new(1);
        column.add(position, -1.0, scattered::Mode::Sparse).unwrap();

        assert!(state.placement().flip(&[logical], &column).is_err());
        assert!(state.flip_delta(logical).is_err());

        state
            .placement()
            .pivot(position, var(0), &column, partition::Status::Upper)
            .unwrap();

        assert_eq!(
            state.partition().status(var(0)).unwrap(),
            partition::Status::Basic(position)
        );
        assert_eq!(
            state.partition().status(logical).unwrap(),
            partition::Status::Upper
        );
        assert_eq!(state.primal().value(logical).unwrap(), 2.0);
        assert_eq!(state.primal().value(var(0)).unwrap(), 2.0);
        assert!(
            state
                .placement()
                .pivot(position, var(0), &column, partition::Status::Lower)
                .is_err()
        );
    }

    #[test]
    fn working_costs_stay_the_sum_of_true_costs_perturbation_and_shifts() {
        let mut state = pair();

        state.perturb(var(0), 0.25).unwrap();
        state.perturb(var(0), 0.5).unwrap();
        state.set_reduced(var(1), -0.125).unwrap();
        state.shift_to_zero(var(1)).unwrap();

        assert_eq!(state.costs().working(var(0)).unwrap(), 3.5);
        assert_eq!(state.costs().working(var(1)).unwrap(), -3.875);
        assert_eq!(state.price().reduced(var(0)).unwrap(), 0.5);
        assert_eq!(state.price().reduced(var(1)).unwrap(), 0.0);
        assert!(state.costs().altered());

        state.restore_costs();

        assert_eq!(state.costs().working(var(0)).unwrap(), 3.0);
        assert_eq!(state.costs().working(var(1)).unwrap(), -4.0);
        assert!(!state.costs().altered());
    }

    // x0 ∈ [0, 2^50] is scaled by 2^16, so 10^-8 below its lower bound in scaled units is within
    // the loose tolerance and beyond the strict one, which is 2^-9 of it.
    #[test]
    fn the_strict_tolerance_caps_what_a_column_scale_loosens() {
        let mut builder = builder::Builder::new();
        let wide = builder.column(fixture::bounds(0, 1 << 50)).unwrap();
        builder
            .row(fixture::terms([(wide, 1)]), fixture::between(0, 1))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(wide, 1)])).unwrap();
        let model = builder.build();
        let mut state = state::State::slack(&model, &scale::Scaling::new(&model));

        state.primal.set(var(0), -1e-8).unwrap();
        let loose = domain::Allowance::Loose(1e-7);
        let strict = domain::Allowance::Strict(1e-7);
        assert_eq!(state.infeasibility(var(0), loose).unwrap(), 0.0);
        assert_eq!(state.infeasibility(var(0), strict).unwrap(), -1e-8);
    }

    #[test]
    fn infeasibility_is_signed_and_zero_within_the_tolerance() {
        let mut state = pair();
        let logical = var(2);

        state.primal.set(logical, 2.5).unwrap();
        assert_eq!(
            state
                .infeasibility(logical, domain::Allowance::Loose(1e-7))
                .unwrap(),
            0.5
        );

        state.primal.set(logical, -0.25).unwrap();
        assert_eq!(
            state
                .infeasibility(logical, domain::Allowance::Loose(1e-7))
                .unwrap(),
            -0.25
        );

        state.primal.set(logical, 2.0 + 1e-8).unwrap();
        assert_eq!(
            state
                .infeasibility(logical, domain::Allowance::Loose(1e-7))
                .unwrap(),
            0.0
        );

        state.primal.set(logical, f64::NAN).unwrap();
        assert!(
            state
                .infeasibility(logical, domain::Allowance::Loose(1e-7))
                .unwrap()
                .is_nan()
        );
    }

    // Perturbing and shifting list each variable once — even after a cancelling shift returns
    // `shift[var]` to zero — and restoring through the list brings every working cost back to its
    // true cost.
    #[test]
    fn restoring_the_listed_costs_restores_every_working_cost() {
        let mut state = pair();
        state.perturb(var(0), 1e-6).unwrap();
        state.perturb(var(0), 2e-6).unwrap();
        state.set_reduced(var(1), -0.5).unwrap();
        state.shift_to_zero(var(1)).unwrap();
        state.set_reduced(var(1), 0.5).unwrap();
        state.shift_to_zero(var(1)).unwrap();
        state.set_reduced(var(1), -0.25).unwrap();
        state.shift_to_zero(var(1)).unwrap();

        assert_eq!(state.costs().altered_count(), 2);
        assert!(state.costs().altered() && state.costs().differs());
        state.restore_costs();

        assert_eq!(state.costs().altered_count(), 0);
        assert!(!state.costs().altered() && !state.costs().differs());
    }

    // A box change records the net nonbasic move, or the basic whose row may now be infeasible. More
    // distinct net-moved nonbasics than an eighth of the rows, here one, lose the record, as does a
    // new basis; basic box changes and cancelling nonbasic moves never lose it.
    #[test]
    fn box_changes_are_recorded_until_too_many_or_a_new_basis_lose_them() {
        let mut state = pair();
        let scaling = scale::Scaling::new(&model());
        assert_eq!(state.moved().tracking(), primal::Tracking::Lost);
        state.settle_moved();
        assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);

        state
            .placement()
            .reshape(var(0), fixture::bounds(1, 1), &scaling)
            .unwrap();
        let nonbasics: Vec<_> = state.moved().nonbasics().collect();
        assert_eq!(nonbasics, vec![(var(0), 1.0)]);

        // Undoing var(0) back to its settled bound removes it with zero net move.
        state
            .placement()
            .reshape(var(0), fixture::bounds(0, 1), &scaling)
            .unwrap();
        assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
        assert!(!state.moved().has_nonbasics());

        // A basic box change does not count against the nonbasic limit.
        state
            .placement()
            .reshape(var(2), fixture::bounds(1, 2), &scaling)
            .unwrap();
        assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
        assert_eq!(state.moved().basics().collect::<Vec<_>>(), vec![var(2)]);

        state
            .placement()
            .reshape(var(0), fixture::bounds(1, 1), &scaling)
            .unwrap();
        assert_eq!(state.moved().tracking(), primal::Tracking::Tracked);
        state
            .placement()
            .reshape(var(1), fixture::bounds(1, 1), &scaling)
            .unwrap();
        assert_eq!(state.moved().tracking(), primal::Tracking::Lost);

        state.settle_moved();
        let partition = state.partition().clone();
        state.placement().restore(partition).unwrap();
        assert_eq!(state.moved().tracking(), primal::Tracking::Lost);
    }

    // The working objective over the support equals the sum over every variable through perturbing,
    // shifting (back to zero too), restoring, resuming a hold and appending, and reads less while the
    // support is a part of the variables.
    #[test]
    fn the_sum_over_the_support_equals_the_full_sum() {
        let mut rng = 0x5eed_u64;
        let mut next = |bound: u32| {
            rng = partition::SplitMix::mix(rng);
            u32::try_from(rng % u64::from(bound)).unwrap()
        };
        let vars = 150;
        let mut costs = cost::Costs::new(vars);
        let mut primal = primal::Primal::new(vars);
        for slot in 0..vars {
            let value = f64::from(next(2000)) / 7.0 - 100.0;
            primal.set(var(slot), value).unwrap();
        }
        let agree = |costs: &cost::Costs, primal: &primal::Primal| {
            let full = primal.dot(costs.working_values());
            let over = primal
                .dot_over(costs.working_values(), costs.support())
                .unwrap();
            assert_eq!(full, over);
        };

        agree(&costs, &primal);
        assert_eq!(costs.support().reads(), 3);
        for _ in 0..40 {
            let delta = f64::from(next(100)) / 8.0 - 6.0;
            costs.perturb(var(next(vars)), delta).unwrap();
            costs.shift(var(next(vars)), delta).unwrap();
            agree(&costs, &primal);
        }
        let shifted = var(next(vars));
        costs.shift(shifted, 0.5).unwrap();
        costs.shift(shifted, -0.5).unwrap();
        agree(&costs, &primal);
        assert!(costs.support().reads() < u64::from(vars));

        let held = costs.clone();
        costs.restore();
        agree(&costs, &primal);
        assert_eq!(costs.support().reads(), 3);
        costs.resume(&held);
        assert_eq!(costs, held);
        agree(&costs, &primal);

        costs.append();
        primal.append();
        primal.set(var(vars), 9.0).unwrap();
        costs.shift(var(vars), 2.0).unwrap();
        agree(&costs, &primal);
    }

    #[test]
    fn a_non_finite_value_sends_the_working_objective_over_every_variable() {
        let mut state = pair();
        let vars = u64::from(state.partition().vars());
        assert_eq!(
            state.working_objective().unwrap().1.count(),
            state.costs.support().reads()
        );

        state.primal.set(var(2), f64::INFINITY).unwrap();
        state.primal.set(var(2), 0.0).unwrap();
        let (objective, pass) = state.working_objective().unwrap();

        assert_eq!(pass.count(), vars);
        assert_eq!(objective, state.primal.dot(state.costs.working_values()));
    }

    #[test]
    fn dense_and_sparse_price_step_produce_identical_reduced_costs_and_crossed() {
        let cols = 120_u32;
        let mut builder = builder::Builder::new();
        let vars: Vec<_> = (0..cols)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(vars.iter().take(10).map(|&c| (c, 1))),
                fixture::between(0, 5),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);

        let mut dense_state = state::State::slack(&model, &scaling);
        let mut sparse_state = state::State::slack(&model, &scaling);
        for st in [&mut dense_state, &mut sparse_state] {
            for slot in 0..cols {
                let v = var(slot);
                st.set_reduced(v, if slot % 4 == 0 { -0.2 } else { 0.3 })
                    .unwrap();
                if slot % 4 == 0 {
                    st.placement().rest(v, partition::Status::Upper).unwrap();
                }
            }
        }

        let mut rho = scattered::Scattered::new(1);
        rho.add(slot::Row::from_slot(0), 1.5, scattered::Mode::Sparse)
            .unwrap();
        rho.tidy();

        let mut dense_row = scattered::Scattered::new(cols + 1);
        for slot in 0..cols {
            let v = var(slot);
            let alpha = match slot % 17 {
                0 => 0.0,
                1 => -0.0,
                2 => 1e-15,
                3..=6 => 1.25,
                7..=10 => -2.5,
                11 => f64::NAN,
                _ => 0.5,
            };
            dense_row.add(v, alpha, scattered::Mode::Sparse).unwrap();
        }
        dense_row.tidy();
        // Copy into a wider-capacity row so tidy leaves it Tidy with keys.len()*4 < values.len()*3 -> sparse branch.
        let mut sparse_wide_row = scattered::Scattered::new((cols + 1) * 8);
        for &(k, v) in dense_row.entries().collect::<Vec<_>>().iter() {
            sparse_wide_row.add(k, v, scattered::Mode::Sparse).unwrap();
        }
        sparse_wide_row.tidy();
        assert_eq!(dense_row.pattern(), scattered::Pattern::Tidy);
        assert!(dense_row.keys_slice().len() * 4 >= dense_row.values().len() * 3);
        assert_eq!(sparse_wide_row.pattern(), scattered::Pattern::Tidy);
        assert!(sparse_wide_row.keys_slice().len() * 4 < sparse_wide_row.values().len() * 3);

        let leaving = var(cols);
        let theta = 0.4;
        let tol = policy::DUAL_FEASIBILITY;
        dense_state
            .price
            .step(
                theta,
                (&rho, &dense_row),
                leaving,
                &dense_state.partition,
                tol,
            )
            .unwrap();
        sparse_state
            .price
            .step(
                theta,
                (&rho, &sparse_wide_row),
                leaving,
                &sparse_state.partition,
                tol,
            )
            .unwrap();

        for slot in 0..=cols {
            let v = var(slot);
            assert_eq!(
                dense_state.price.reduced(v).unwrap().to_bits(),
                sparse_state.price.reduced(v).unwrap().to_bits(),
                "slot {slot}"
            );
        }
        assert_eq!(
            dense_state.crossed(tol).unwrap(),
            sparse_state.crossed(tol).unwrap()
        );
        dense_state
            .price
            .settle(&dense_state.partition, &dense_state.domain, tol)
            .unwrap();
        sparse_state
            .price
            .settle(&sparse_state.partition, &sparse_state.domain, tol)
            .unwrap();
        assert_eq!(
            dense_state.crossed(tol).unwrap(),
            sparse_state.crossed(tol).unwrap()
        );
    }

    #[test]
    fn partition_side_and_domain_fixed_bitmap_stay_in_lockstep() {
        let mut builder = builder::Builder::new();
        let c0 = builder.column(fixture::bounds(2, 2)).unwrap();
        let c1 = builder.column(fixture::bounds(0, 5)).unwrap();
        let c2 = builder.column(fixture::bounds(1, 3)).unwrap();
        builder
            .row(
                fixture::terms([(c0, 1), (c1, 1), (c2, 1)]),
                fixture::between(4, 4),
            )
            .unwrap();
        builder
            .row(fixture::terms([(c1, 1), (c2, -1)]), fixture::between(0, 10))
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(c0, 1), (c1, 2), (c2, 3)]))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);

        let check_lockstep = |state: &state::State, count: u32| {
            let sides = state.partition.side_slice();
            let (fixed, fixed_count) = state.domain.fixed_bitmap();
            let structurals = state.partition.structurals();
            let mut seen_fixed = 0_u32;
            let mut seen_upper_structurals = 0_u32;
            for slot in 0..count {
                let v = var(slot);
                let status = state.partition.status(v).unwrap();
                let expected_side = match status {
                    partition::Status::Basic(_) => 0_i8,
                    partition::Status::Lower => 1_i8,
                    partition::Status::Upper => -1_i8,
                };
                assert_eq!(sides.get(slot as usize).copied(), Some(expected_side));
                if slot < structurals && status == partition::Status::Upper {
                    seen_upper_structurals += 1;
                }
                let is_fixed = state.domain.fixed(v).unwrap();
                assert_eq!(fixed.contains(slot), is_fixed);
                if is_fixed {
                    seen_fixed += 1;
                }
            }
            assert_eq!(fixed_count, seen_fixed);
            assert_eq!(state.partition.upper_structurals(), seen_upper_structurals);
        };

        check_lockstep(&state, 5);
        state
            .placement()
            .rest(var(1), partition::Status::Upper)
            .unwrap();
        check_lockstep(&state, 5);
        // Exchanging a logical to Upper must not increment upper_structurals.
        state
            .partition
            .exchange(
                slot::Position::from_slot(0),
                var(2),
                partition::Status::Upper,
            )
            .unwrap();
        check_lockstep(&state, 5);
        // Exchanging an Upper structural into the basis decrements upper_structurals.
        state
            .partition
            .exchange(
                slot::Position::from_slot(1),
                var(1),
                partition::Status::Lower,
            )
            .unwrap();
        state
            .domain
            .set(var(0), fixture::bounds(0, 4), 1.0)
            .unwrap();
        state
            .domain
            .set(var(1), fixture::bounds(3, 3), 1.0)
            .unwrap();
        check_lockstep(&state, 5);

        let mut cloned = state.partition.clone();
        assert_eq!(
            cloned.upper_structurals(),
            state.partition.upper_structurals()
        );
        state
            .placement()
            .rest(var(0), partition::Status::Upper)
            .unwrap();
        check_lockstep(&state, 5);
        cloned.clone_from(&state.partition);
        assert_eq!(
            cloned.upper_structurals(),
            state.partition.upper_structurals()
        );

        let appended = state.domain.append(fixture::bounds(7, 7), 1.0, 1.0);
        assert_eq!(appended, var(5));
        state.partition.append();
        check_lockstep(&state, 6);
    }

    #[test]
    fn all_lower_structural_price_step_matches_general_path() {
        let cols = 75_u32;
        let mut builder = builder::Builder::new();
        let vars: Vec<_> = (0..cols)
            .map(|_| builder.column(fixture::bounds(0, 5)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(vars.iter().take(8).map(|&c| (c, 1))),
                fixture::between(0, 10),
            )
            .unwrap();
        builder
            .row(
                fixture::terms(vars.iter().skip(8).take(8).map(|&c| (c, 1))),
                fixture::between(0, 10),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(vars.iter().map(|&c| (c, 1))))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);

        let mut dense_state = state::State::slack(&model, &scaling);
        let mut sparse_state = state::State::slack(&model, &scaling);
        for st in [&mut dense_state, &mut sparse_state] {
            // Put row 0's logical at Upper while all nonbasic structurals stay at Lower.
            st.partition
                .exchange(
                    slot::Position::from_slot(0),
                    var(0),
                    partition::Status::Upper,
                )
                .unwrap();
            assert_eq!(st.partition.upper_structurals(), 0);
            for slot in 0..cols + 2 {
                let v = var(slot);
                let d = if slot == cols {
                    -0.15
                } else if slot % 5 == 0 {
                    0.05
                } else {
                    0.4
                };
                st.set_reduced(v, d).unwrap();
            }
        }

        let mut rho = scattered::Scattered::new(2);
        rho.add(slot::Row::from_slot(1), -0.75, scattered::Mode::Sparse)
            .unwrap();
        rho.tidy();

        let mut dense_row = scattered::Scattered::new(cols + 2);
        let mut sparse_row = scattered::Scattered::new((cols + 2) * 8);
        for slot in 0..cols + 2 {
            let v = var(slot);
            let alpha = match slot % 11 {
                0 => 0.0,
                1 => -0.0,
                2..=4 => 1.5,
                5..=7 => -2.25,
                _ => 0.25,
            };
            if alpha != 0.0 {
                dense_row.add(v, alpha, scattered::Mode::Dense).unwrap();
                sparse_row.add(v, alpha, scattered::Mode::Sparse).unwrap();
            }
        }
        dense_row.tidy_dense();
        sparse_row.tidy();
        assert!(dense_row.is_dense_tidy());
        assert!(!sparse_row.is_dense_tidy());

        let leaving = var(cols + 1);
        let tol = policy::DUAL_FEASIBILITY;
        dense_state
            .price
            .step(
                0.3,
                (&rho, &dense_row),
                leaving,
                &dense_state.partition,
                tol,
            )
            .unwrap();
        sparse_state
            .price
            .step(
                0.3,
                (&rho, &sparse_row),
                leaving,
                &sparse_state.partition,
                tol,
            )
            .unwrap();

        for slot in 0..cols + 2 {
            let v = var(slot);
            assert_eq!(
                dense_state.price.reduced(v).unwrap().to_bits(),
                sparse_state.price.reduced(v).unwrap().to_bits(),
                "slot {slot}"
            );
        }
        assert_eq!(
            dense_state.crossed(tol).unwrap(),
            sparse_state.crossed(tol).unwrap()
        );
    }
}
