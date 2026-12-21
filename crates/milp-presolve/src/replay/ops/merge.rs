//! Parallel column merge verification helpers for reduction log replay.

use milp_core::{domain, problem};

use super::super as replay;
use super::super::super::{reduce, working};
use super::is_open_pivot_column;

fn open_linear_row_profile(
    ws: &working::Working,
    col_idx: usize,
    col_slot: u32,
) -> Option<Vec<(usize, i64)>> {
    let inc = ws.inc.row_inc.get(col_idx)?;
    let mut profile = Vec::new();
    for &r_idx in inc {
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        let coeff = reduce::row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            continue;
        }
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return None;
        }
        profile.push((r_idx, coeff));
    }
    if profile.is_empty() {
        return None;
    }
    profile.sort_unstable();
    profile.dedup();
    Some(profile)
}

pub(crate) fn replay_columns_merged(
    ws: &mut working::Working,
    into: problem::column::Id,
    absorbed: problem::column::Id,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let into_idx = into.slot();
    let abs_idx = absorbed.slot();
    if into_idx == abs_idx {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Ok(into_slot), Ok(abs_slot)) = (u32::try_from(into_idx), u32::try_from(abs_idx)) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    for col_idx in [into_idx, abs_idx] {
        if !is_open_pivot_column(ws, col_idx) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
    }
    let (Some(&b_into), Some(&o_into), Some(&k_into), Some(&b_abs), Some(&o_abs), Some(&k_abs)) = (
        ws.cols.boxes.get(into_idx),
        ws.cols.opens.get(into_idx),
        ws.cols.kinds.get(into_idx),
        ws.cols.boxes.get(abs_idx),
        ws.cols.opens.get(abs_idx),
        ws.cols.kinds.get(abs_idx),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !o_into.both_bounded()
        || !o_abs.both_bounded()
        || b_into.lower() >= b_into.upper()
        || b_abs.lower() >= b_abs.upper()
        || k_into != k_abs
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let same_objectives = ws.form.objectives.iter().all(|obj| {
        obj.terms.get(&into_slot).copied().unwrap_or(0)
            == obj.terms.get(&abs_slot).copied().unwrap_or(0)
    });
    if !same_objectives {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Some(into_prof), Some(abs_prof)) = (
        open_linear_row_profile(ws, into_idx, into_slot),
        open_linear_row_profile(ws, abs_idx, abs_slot),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if into_prof != abs_prof {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Some(nlo), Some(nhi)) = (
        i128::from(b_into.lower()).checked_add(i128::from(b_abs.lower())),
        i128::from(b_into.upper()).checked_add(i128::from(b_abs.upper())),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !domain::Bounds::admits(nlo) || !domain::Bounds::admits(nhi) {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Ok(lo64), Ok(hi64)) = (i64::try_from(nlo), i64::try_from(nhi)) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Ok(widened) = domain::Bounds::new(lo64, hi64) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Some(dst) = ws.cols.boxes.get_mut(into_idx) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    *dst = widened;
    ws.dirty.binary_dirty = true;
    ws.remove_column_from_rows(abs_slot);
    for obj in &mut ws.form.objectives {
        let _ = obj.terms.remove(&abs_slot);
    }
    if let Some(elim) = ws.cols.eliminated.get_mut(abs_idx) {
        *elim = true;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use super::replay_columns_merged;
    use crate::working;

    #[test]
    fn replay_columns_merged_accepts_parallel_pair_and_rejects_self_merge() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 3).expect("x");
        let y = b.add_integer(0, 4).expect("y");
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear_domain(vec![(x, 2), (y, 2)], domain::Range::AtMost(10), tag)
            .expect("row");
        b.objective(vec![(x, 5), (y, 5)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        assert!(replay_columns_merged(&mut ws, x, x, 0).is_err());
        assert!(replay_columns_merged(&mut ws, x, y, 0).is_ok());
        assert_eq!(ws.cols.boxes.first().map(|bx| bx.upper()), Some(7));
        assert_eq!(ws.cols.eliminated.get(1).copied(), Some(true));
    }
}
