//! Native cardinality normalization and propagation helpers for primal cleanup.

use milp_core::{clock, problem};

use crate::{record, working};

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
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(card) = ws.form.cardinalities.get(k_idx) else {
            continue;
        };
        if !card.live {
            continue;
        }
        let sense = card.sense;
        let mut rhs = card.rhs;
        let orig_id = card.orig_id;
        let cols_snapshot = card.columns.clone();

        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(cols_snapshot.len().max(1)).unwrap_or(u64::MAX),
        );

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
                    let c = record::Contradiction::Column {
                        column: problem::column::Id::new(slot),
                        row: orig_id,
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                }
                None => free_cols.push(slot),
            }
        }

        if changed_members {
            if fixed_ones > rhs
                && matches!(
                    sense,
                    problem::constraint::CardinalitySense::AtMost
                        | problem::constraint::CardinalitySense::Equal
                )
            {
                let c = record::Contradiction::Cardinality {
                    constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                    min_sum: fixed_ones,
                    max_sum: fixed_ones
                        .saturating_add(u32::try_from(free_cols.len()).unwrap_or(u32::MAX)),
                    rhs,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            rhs = rhs.saturating_sub(fixed_ones);
            if let Some(card_mut) = ws.form.cardinalities.get_mut(k_idx) {
                card_mut.rhs = rhs;
            }
            ws.replace_cardinality_columns(k_idx, free_cols.clone());
            let sp = &mut ws.log.counts.special;
            sp.cardinalities_reduced = sp.cardinalities_reduced.saturating_add(1);
            if let Some(id) = orig_id {
                ws.log
                    .records
                    .push(record::Record::CardinalityReduced { constraint: id });
            }
            progress = true;
        }

        let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
        let retire_card = |ws: &mut working::Working, prog: &mut bool| {
            if ws.retire_cardinality(k_idx) {
                ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
                if !changed_members && let Some(id) = orig_id {
                    ws.log
                        .records
                        .push(record::Record::CardinalityReduced { constraint: id });
                }
                *prog = true;
            }
        };
        match sense {
            problem::constraint::CardinalitySense::AtMost => {
                if rhs >= free_u32 {
                    retire_card(ws, &mut progress);
                } else if rhs == 0 {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            0,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.log.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    retire_card(ws, &mut progress);
                }
            }
            problem::constraint::CardinalitySense::AtLeast => {
                if rhs == 0 {
                    retire_card(ws, &mut progress);
                } else if free_u32 < rhs {
                    let c = record::Contradiction::Cardinality {
                        constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                        min_sum: fixed_ones,
                        max_sum: fixed_ones.saturating_add(free_u32),
                        rhs: fixed_ones.saturating_add(rhs),
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                } else if free_u32 == rhs {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            1,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.log.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    retire_card(ws, &mut progress);
                }
            }
            problem::constraint::CardinalitySense::Equal => {
                if free_u32 < rhs {
                    let c = record::Contradiction::Cardinality {
                        constraint: orig_id.unwrap_or_else(|| problem::constraint::Id::new(0)),
                        min_sum: fixed_ones,
                        max_sum: fixed_ones.saturating_add(free_u32),
                        rhs: fixed_ones.saturating_add(rhs),
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                } else if rhs == 0 {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            0,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.log.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    retire_card(ws, &mut progress);
                } else if free_u32 == rhs {
                    for slot in &free_cols {
                        match ws.fix_column(
                            *slot,
                            1,
                            record::Fixing::IndicatorOrCardinality,
                            orig_id,
                        ) {
                            working::BoundUpdate::Infeasible => {
                                return Err(ws.log.contradiction.clone().unwrap_or(
                                    record::Contradiction::Column {
                                        column: problem::column::Id::new(*slot),
                                        row: orig_id,
                                    },
                                ));
                            }
                            working::BoundUpdate::Updated => progress = true,
                            working::BoundUpdate::Unchanged => {}
                        }
                    }
                    retire_card(ws, &mut progress);
                }
            }
        }
    }

    Ok(progress)
}
