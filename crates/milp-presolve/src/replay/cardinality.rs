//! Cardinality reduction record replay helper.

use milp_core::problem;

use super::super::{record, working};
use super::contradiction;

pub(super) fn replay_cardinality_reduced_step(
    ws: &mut working::Working,
    constraint: problem::constraint::Id,
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<(), super::ReplayError> {
    let Some(k_idx) = ws
        .form
        .cardinalities
        .iter()
        .position(|card| card.live && card.orig_id == Some(constraint))
    else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };
    let Some(card) = ws.form.cardinalities.get(k_idx) else {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    };
    let sense = card.sense;
    let rhs = card.rhs;
    let cols_snapshot = card.columns.clone();

    let mut free_cols = Vec::with_capacity(cols_snapshot.len());
    let mut fixed_ones = 0_u32;
    let mut changed_members = false;
    for slot in cols_snapshot {
        match ws.fixed_value(slot) {
            Some(1) => {
                fixed_ones = fixed_ones.saturating_add(1);
                changed_members = true;
            }
            Some(0) => {
                changed_members = true;
            }
            Some(_) => {
                let col_id = problem::column::Id::new(slot);
                if let Some(c) = contradiction
                    && contradiction::is_same_contradiction_column(c, col_id)
                {
                    return Ok(());
                }
                return Err(super::ReplayError::InvalidRecord { index: idx });
            }
            None => free_cols.push(slot),
        }
    }
    let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
    if fixed_ones > rhs
        && matches!(
            sense,
            problem::constraint::CardinalitySense::AtMost
                | problem::constraint::CardinalitySense::Equal
        )
    {
        if let Some(c) = contradiction {
            return Err(super::ReplayError::UnconfirmedContradiction(c.clone()));
        }
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    let next_rhs = rhs.saturating_sub(fixed_ones);
    let retire = match sense {
        problem::constraint::CardinalitySense::AtMost => next_rhs >= free_u32 || next_rhs == 0,
        problem::constraint::CardinalitySense::AtLeast
        | problem::constraint::CardinalitySense::Equal => next_rhs == 0 || free_u32 == next_rhs,
    };
    if !changed_members && !retire {
        return Err(super::ReplayError::InvalidRecord { index: idx });
    }
    if changed_members {
        if let Some(card_mut) = ws.form.cardinalities.get_mut(k_idx) {
            card_mut.rhs = next_rhs;
        }
        ws.replace_cardinality_columns(k_idx, free_cols);
    }
    if retire {
        ws.retire_cardinality(k_idx);
    }
    Ok(())
}
