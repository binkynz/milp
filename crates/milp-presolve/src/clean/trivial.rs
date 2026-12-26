//! Unreferenced column elimination and row contradiction witness helpers.

use milp_core::{clock, problem, space};

use super::super::{record, working};

pub(super) fn eliminate_trivial_columns(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = false;
    let n = ws.cols.boxes.len();
    clock.record_scan(n.div_ceil(8).max(1));
    let Some(col_touched) = referenced_columns(ws, cancel, clock) else {
        return Ok(false);
    };

    for slot in 0..n {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if slot.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
        let Ok(slot_u32) = u32::try_from(slot) else {
            break;
        };
        if ws.cols.eliminated.get(slot).copied().unwrap_or(true)
            || ws.cols.col_guards.get(slot).copied() == Some(working::Guard::Protected)
            || ws.cols.is_level_col(slot)
            || col_touched.get(slot).copied().unwrap_or(false)
        {
            continue;
        }
        let (all_zero, all_nonneg, all_nonpos) = ws.column_cost_sign(slot_u32);
        let Some(&b) = ws.cols.boxes.get(slot) else {
            continue;
        };
        let Some(&o) = ws.cols.opens.get(slot) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            if let Some(elim) = ws.cols.eliminated.get_mut(slot) {
                *elim = true;
                ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
                progress = true;
            }
            continue;
        }
        let target = if (all_zero || all_nonneg) && !o.lower_open {
            Some(b.lower())
        } else if all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target {
            let status = ws.fix_column(slot_u32, val, record::Fixing::Dual, None);
            if record_trivial_fix_outcome(ws, slot, slot_u32, status)? {
                progress = true;
            }
        }
    }

    Ok(progress)
}

/// Flags every column referenced by a live row, indicator, or cardinality, or returns `None` when
/// interrupted.
fn referenced_columns(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<bool>> {
    let mut col_touched = vec![false; ws.cols.boxes.len()];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        if row.live {
            clock.record_scan(row.terms.len().div_ceil(8).max(1));
            for &(s, a) in &row.terms {
                if a != 0
                    && let Some(f) = col_touched.get_mut(s as usize)
                {
                    *f = true;
                }
            }
        } else if r_idx.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
    }
    for (i_idx, ind) in ws.form.indicators.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        if ind.live {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ind.terms.len().saturating_add(1).div_ceil(8).max(1))
                    .unwrap_or(u64::MAX),
            );
            if let Some(f) = col_touched.get_mut(ind.literal as usize) {
                *f = true;
            }
            for &(s, a) in &ind.terms {
                if a != 0
                    && let Some(f) = col_touched.get_mut(s as usize)
                {
                    *f = true;
                }
            }
        } else if i_idx.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
    }
    for (k_idx, card) in ws.form.cardinalities.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        if card.live {
            clock.record_scan(card.columns.len().div_ceil(8).max(1));
            for &s in &card.columns {
                if let Some(f) = col_touched.get_mut(s as usize) {
                    *f = true;
                }
            }
        } else if k_idx.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
    }
    Some(col_touched)
}
fn record_trivial_fix_outcome(
    ws: &mut working::Working,
    slot: usize,
    slot_u32: u32,
    status: working::BoundUpdate,
) -> Result<bool, record::Contradiction> {
    match status {
        working::BoundUpdate::Infeasible => {
            let contradiction = match ws.log.contradiction.clone() {
                Some(existing) => existing,
                None => {
                    let fresh = record::Contradiction::Column {
                        column: problem::column::Id::new(slot_u32),
                        row: None,
                    };
                    ws.record_contradiction(fresh.clone());
                    fresh
                }
            };
            Err(contradiction)
        }
        working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {
            if let Some(elim) = ws.cols.eliminated.get_mut(slot) {
                *elim = true;
                ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
                return Ok(true);
            }
            Ok(false)
        }
    }
}

pub(super) fn contradiction_for_row(
    ws: &working::Working,
    r_idx: usize,
    least: i128,
    most: i128,
) -> record::Contradiction {
    let row = ws
        .row_ref(r_idx)
        .unwrap_or(record::RowRef::Synthetic(record::SyntheticRow::new(
            u32::MAX,
        )));

    record::Contradiction::Row { row, least, most }
}

/// Records and returns the contradiction of row `r_idx` over activity `[least, most]`.
pub(super) fn reject_row(
    ws: &mut working::Working,
    r_idx: usize,
    least: i128,
    most: i128,
) -> record::Contradiction {
    let contradiction = contradiction_for_row(ws, r_idx, least, most);
    ws.reject(contradiction)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use super::super::super::{record, working};

    #[test]
    fn eliminate_trivial_columns_propagates_infeasible_and_eliminates_open_col() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(1, 5).expect("x");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        // Infeasible fix outcome with no prior contradiction records it and propagates Err without eliminating.
        assert!(ws.log.contradiction.is_none());
        let expected_fresh = record::Contradiction::Column {
            column: x,
            row: None,
        };
        let res = super::record_trivial_fix_outcome(
            &mut ws,
            x.slot(),
            u32::try_from(x.slot()).expect("slot"),
            working::BoundUpdate::Infeasible,
        );
        assert_eq!(res, Err(expected_fresh.clone()));
        assert_eq!(ws.log.contradiction, Some(expected_fresh));
        assert_eq!(ws.cols.eliminated.get(x.slot()).copied(), Some(false));
        assert_eq!(ws.log.counts.cols_removed, 0);

        // Infeasible fix outcome with an existing contradiction preserves it verbatim.
        let existing = record::Contradiction::Row {
            row: record::RowRef::Synthetic(record::SyntheticRow::new(7)),
            least: 2,
            most: 1,
        };
        ws.log.contradiction = Some(existing.clone());
        let res_existing = super::record_trivial_fix_outcome(
            &mut ws,
            x.slot(),
            u32::try_from(x.slot()).expect("slot"),
            working::BoundUpdate::Infeasible,
        );
        assert_eq!(res_existing, Err(existing.clone()));
        assert_eq!(ws.log.contradiction, Some(existing));
        assert_eq!(ws.cols.eliminated.get(x.slot()).copied(), Some(false));
        assert_eq!(ws.log.counts.cols_removed, 0);

        ws.log.contradiction = None;

        // Normal execution fixes x = 1 and marks it eliminated.
        let progressed =
            super::eliminate_trivial_columns(&mut ws, space::Acceptance::Every, None, &mut clk)
                .expect("ok");
        assert!(progressed);
        assert_eq!(
            ws.fixed_value(u32::try_from(x.slot()).expect("slot")),
            Some(1)
        );
        assert_eq!(ws.cols.eliminated.get(x.slot()).copied(), Some(true));
        assert_eq!(ws.log.counts.cols_removed, 1);
    }
}
