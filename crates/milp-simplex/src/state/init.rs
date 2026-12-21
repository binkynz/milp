//! State initialization, crash placement, cold primal repositioning, and post-fault renewal.

use super::cost;
use super::crash;
use super::domain;
use super::nonbasic;
use super::partition;
use super::price;
use super::primal;
use crate::index::Key as _;
use crate::model::{self, column, objective};
use crate::session;
use crate::{policy, scale, slot};

impl super::State {
    pub(crate) fn slack(model: &model::Model, scaling: &scale::Scaling) -> super::State {
        super::State::from_partition(
            model,
            scaling,
            partition::Partition::slack(model.columns(), model.rows()),
            nonbasic::Nonbasic::new(scaling.by_row(), model.columns()),
        )
    }

    pub(crate) fn crash(model: &model::Model, scaling: &scale::Scaling) -> super::State {
        let placed = crash::crash(model, scaling);
        super::State::from_placed(model, scaling, &placed)
    }

    pub(crate) fn try_crash(
        model: &model::Model,
        scaling: &scale::Scaling,
    ) -> Result<super::State, session::InvariantError> {
        let placed = crash::crash(model, scaling);
        super::State::try_from_placed(model, scaling, &placed)
    }

    pub(crate) fn crash_auto(model: &model::Model, scaling: &scale::Scaling) -> super::State {
        let placed = crash::crash(model, scaling);
        let placed_count = placed.iter().filter(|entry| entry.is_some()).count();
        if placed_count > 0 && placed_count.saturating_mul(4) >= model.rows() as usize {
            super::State::from_placed(model, scaling, &placed)
        } else {
            super::State::slack(model, scaling)
        }
    }

    pub(crate) fn try_crash_auto(
        model: &model::Model,
        scaling: &scale::Scaling,
    ) -> Result<super::State, session::InvariantError> {
        let placed = crash::crash(model, scaling);
        let placed_count = placed.iter().filter(|entry| entry.is_some()).count();
        if placed_count > 0 && placed_count.saturating_mul(4) >= model.rows() as usize {
            super::State::try_from_placed(model, scaling, &placed)
        } else {
            Ok(super::State::slack(model, scaling))
        }
    }

    fn from_placed(
        model: &model::Model,
        scaling: &scale::Scaling,
        placed: &[Option<slot::Var>],
    ) -> super::State {
        match super::State::try_from_placed(model, scaling, placed) {
            Ok(state) => state,
            Err(err) => {
                debug_assert!(false, "crash partition invariant failed at {}", err.at);
                super::State::slack(model, scaling)
            }
        }
    }

    fn try_from_placed(
        model: &model::Model,
        scaling: &scale::Scaling,
        placed: &[Option<slot::Var>],
    ) -> Result<super::State, session::InvariantError> {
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
            if partition.is_basic(var)? {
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
                partition.rest(var, partition::Status::Upper)?;
            }
        }
        for r_slot in 0..model.rows() {
            let logical = slot::Var::from_slot(model.columns().saturating_add(r_slot));
            if partition.is_basic(logical)? {
                continue;
            }
            let steering = model
                .ranges()
                .get(slot::Row::from_slot(r_slot))
                .map_or(column::Steering::NONE, |c| c.steering());
            if steering.lower.is_steering() && !steering.upper.is_steering() {
                partition.rest(logical, partition::Status::Upper)?;
            }
        }

        let mut nonbasic = nonbasic::Nonbasic::new(scaling.by_row(), model.columns());
        nonbasic.refill(&partition)?;
        // Cold crash construction must not bill initial refill work as pivot upkeep.
        nonbasic.clear_upkeep();

        Ok(super::State::from_partition(
            model, scaling, partition, nonbasic,
        ))
    }

    /// Moves nonbasic variables to their nearest owned bound endpoint (`|l| <= |u|` when both
    /// finite, or the single owned endpoint on half-steered variables), leaving doubly-steered
    /// variables unchanged, and settles primal values to match the updated nonbasic sides.
    pub(crate) fn reposition_for_primal_cold(
        &mut self,
        model: &model::Model,
    ) -> Result<(), session::InvariantError> {
        let vars = self.partition.vars();
        for slot in 0..vars {
            let var = slot::Var::from_slot(slot);
            if self.partition.is_basic(var)? {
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
            let now_bounds = self.domain.bounds(var)?;
            let steering = match model.bounds(var) {
                Some(built) => raw_steering.in_force(built, now_bounds),
                None => raw_steering,
            };
            let side = match (steering.lower.is_steering(), steering.upper.is_steering()) {
                (false, true) => partition::Status::Lower,
                (true, false) => partition::Status::Upper,
                (true, true) => {
                    self.primal.set(var, 0.0)?;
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
            self.partition.rest(var, side)?;
        }
        self.nonbasic.refill(&self.partition)?;
        // Cold repositioning must not bill initial refill work as pivot upkeep.
        self.nonbasic.clear_upkeep();
        self.placement().settle_nonbasics_preserving_free()
    }

    fn from_partition(
        model: &model::Model,
        scaling: &scale::Scaling,
        partition: partition::Partition,
        nonbasic: nonbasic::Nonbasic,
    ) -> super::State {
        let vars = model.columns().saturating_add(model.rows());
        let mut costs = cost::Costs::new(vars);
        costs.activate(model, scaling, objective::Id::new(0));

        super::State {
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
        old: &super::State,
    ) -> Result<super::State, session::InvariantError> {
        let (state, _) = super::State::renewed_with_crash(model, scaling, old, policy::Crash::Off)?;
        Ok(state)
    }

    pub(crate) fn renewed_with_crash(
        model: &model::Model,
        scaling: &scale::Scaling,
        old: &super::State,
        crash: policy::Crash,
    ) -> Result<(super::State, bool), session::InvariantError> {
        let has_deactivated =
            (0..model.rows()).any(|r| old.rows.deactivated(slot::Row::from_slot(r)));
        let mut state = match crash {
            policy::Crash::Off => super::State::slack(model, scaling),
            _ if has_deactivated => super::State::slack(model, scaling),
            policy::Crash::Triangular => super::State::try_crash(model, scaling)?,
            policy::Crash::Auto => super::State::try_crash_auto(model, scaling)?,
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
}
