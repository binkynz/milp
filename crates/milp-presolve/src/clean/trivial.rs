//! Unreferenced column elimination and row contradiction witness helpers.

use milp_core::{clock, problem, space};

use super::super::{record, working};

pub(super) fn eliminate_trivial_columns(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return false;
    }
    let mut progress = false;
    let n = ws.cols.boxes.len();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(n.div_ceil(8).max(1)).unwrap_or(u64::MAX),
    );
    let mut col_touched = vec![false; n];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return false;
        }
        if row.live {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(u64::MAX),
            );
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
            return false;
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
            return false;
        }
        if card.live {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(card.columns.len().div_ceil(8).max(1)).unwrap_or(u64::MAX),
            );
            for &s in &card.columns {
                if let Some(f) = col_touched.get_mut(s as usize) {
                    *f = true;
                }
            }
        } else if k_idx.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
    }

    for slot in 0..n {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return progress;
        }
        if slot.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Scan, 1);
        }
        let Ok(slot_u32) = u32::try_from(slot) else {
            break;
        };
        if ws.cols.eliminated.get(slot).copied().unwrap_or(true)
            || ws.cols.col_guards.get(slot).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(slot).copied().unwrap_or(false)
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
        if let Some(val) = target
            && ws.fix_column(slot_u32, val, record::Fixing::Dual, None)
                != working::BoundUpdate::Infeasible
            && let Some(elim) = ws.cols.eliminated.get_mut(slot)
        {
            *elim = true;
            ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
            progress = true;
        }
    }

    progress
}

pub(super) fn contradiction_for_row(
    ws: &working::Working,
    r_idx: usize,
    least: i128,
    most: i128,
) -> record::Contradiction {
    let id = ws
        .form
        .rows
        .get(r_idx)
        .and_then(|r| r.orig_id)
        .unwrap_or_else(|| problem::constraint::Id::new(0));

    record::Contradiction::Row {
        row: id,
        least,
        most,
    }
}
