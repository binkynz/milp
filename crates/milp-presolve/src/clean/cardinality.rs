//! Native cardinality normalization and propagation helpers for primal cleanup.

use milp_core::{clock, problem};

use crate::{pacer, record, working};

/// Outcome a normalized cardinality constraint forces on its free members.
#[derive(Clone, Copy)]
enum Settlement {
    /// The constraint still restricts its free members.
    Keep,
    /// Every assignment satisfies the constraint.
    Redundant,
    /// Every free member must take this value.
    Force(i64),
}

impl Settlement {
    /// Decides a satisfiable constraint with `free` unfixed members and residual side `rhs`.
    const fn decide(sense: problem::constraint::CardinalitySense, rhs: u32, free: u32) -> Self {
        match sense {
            problem::constraint::CardinalitySense::AtMost if rhs >= free => Self::Redundant,
            problem::constraint::CardinalitySense::AtLeast if rhs == 0 => Self::Redundant,
            problem::constraint::CardinalitySense::AtMost
            | problem::constraint::CardinalitySense::Equal
                if rhs == 0 =>
            {
                Self::Force(0)
            }
            problem::constraint::CardinalitySense::AtLeast
            | problem::constraint::CardinalitySense::Equal
                if rhs == free =>
            {
                Self::Force(1)
            }
            _ => Self::Keep,
        }
    }
}

/// Normalizes and propagates all native [`problem::constraint::CardinalityConstraint`]s.
///
/// Handles fixed `0`/`1` binaries cleanly (`rhs` reduction, tight forced 0/1 fixings,
/// redundant tautology retirement, and exact infeasibility witnesses).
pub fn reduce_cardinalities(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for k_idx in 0..ws.form.cardinalities.len() {
        if pacer::interrupted(cancel, clock) {
            return Ok(progress);
        }
        let Some(card) = ws.form.cardinalities.get(k_idx).filter(|card| card.live) else {
            continue;
        };
        clock.record_scan(card.columns.len().max(1));
        progress |= reduce_cardinality(ws, k_idx)?;
    }

    Ok(progress)
}

/// Folds fixed members out of cardinality `k_idx`, then forces or retires it when settled.
fn reduce_cardinality(
    ws: &mut working::Working,
    k_idx: usize,
) -> Result<bool, record::Contradiction> {
    let Some(card) = ws.form.cardinalities.get(k_idx) else {
        return Ok(false);
    };
    let (sense, orig_id) = (card.sense, card.orig_id);
    let is_open_guard = card.guard == working::Guard::Open;
    let mut free_cols = Vec::with_capacity(card.columns.len());
    let mut fixed_ones = 0_u32;
    let mut changed_members = false;
    for &slot in &card.columns {
        match ws.fixed_value(slot) {
            Some(1) => {
                fixed_ones = fixed_ones.saturating_add(1);
                changed_members = true;
            }
            Some(0) => {
                changed_members = true;
            }
            Some(_) => {
                return Err(ws.reject(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: orig_id,
                }));
            }
            None => free_cols.push(slot),
        }
    }

    let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);

    let max_sum = fixed_ones.saturating_add(free_u32);
    if (changed_members || is_open_guard) && card.is_violated(fixed_ones, max_sum) {
        let Some(constraint) = orig_id else {
            return Ok(false);
        };
        let rhs = card.rhs;
        return Err(ws.reject(record::Contradiction::Cardinality {
            constraint,
            min_sum: fixed_ones,
            max_sum,
            rhs,
        }));
    }
    if !is_open_guard {
        return Ok(false);
    }

    let rhs = card.rhs.saturating_sub(fixed_ones);
    if changed_members {
        if let Some(card_mut) = ws.form.cardinalities.get_mut(k_idx) {
            card_mut.rhs = rhs;
        }
        ws.replace_cardinality_columns(k_idx, free_cols.clone());
        let sp = &mut ws.log.counts.special;
        sp.cardinalities_reduced = sp.cardinalities_reduced.saturating_add(1);
    }

    let mut progress = changed_members;
    let settlement = Settlement::decide(sense, rhs, free_u32);
    if let Settlement::Force(value) = settlement {
        for &slot in &free_cols {
            let fixing = record::Fixing::IndicatorOrCardinality;
            progress |= ws.try_fix(slot, value, fixing, orig_id)?;
        }
    }
    let retired = !matches!(settlement, Settlement::Keep) && ws.retire_cardinality(k_idx);
    if retired {
        ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
    }
    // Emit `CardinalityReduced` after any forced `ColumnFixed` records so replay
    // verifies forced members are already fixed before retirement.
    if (changed_members || retired)
        && let Some(id) = orig_id
    {
        ws.log
            .records
            .push(record::Record::CardinalityReduced { constraint: id });
    }
    Ok(progress || retired)
}
