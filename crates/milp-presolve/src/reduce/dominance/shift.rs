//! Row-compatibility checks for pairwise shift-dominance reductions.

use milp_core::clock;

use super::super as reduce;
use super::super::super::working;

pub(super) fn row_guard(row: &working::WorkingRow) -> working::Guard {
    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
        working::Guard::Protected
    } else {
        working::Guard::Open
    }
}

pub(super) fn row_delta_compatible(
    lower: Option<i128>,
    upper: Option<i128>,
    guard: working::Guard,
    a_i: i64,
    a_j: i64,
    shift: super::DominanceShift,
) -> bool {
    let delta = match shift {
        super::DominanceShift::DecreaseFirst => i128::from(a_j).saturating_sub(i128::from(a_i)),
        super::DominanceShift::IncreaseFirst => i128::from(a_i).saturating_sub(i128::from(a_j)),
    };
    if matches!(guard, working::Guard::Protected) {
        return delta == 0;
    }
    match (lower, upper) {
        (Some(_), Some(_)) => delta == 0,
        (None, Some(_)) => delta <= 0,
        (Some(_), None) => delta >= 0,
        (None, None) => true,
    }
}

pub(super) fn shift_dominates(
    ws: &working::Working,
    col_i: u32,
    col_j: u32,
    shift: super::DominanceShift,
    stamp_state: &mut (&mut Vec<u32>, &mut u32),
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (row_stamp, cur_stamp) = stamp_state;
    if row_stamp.len() < ws.form.rows.len() {
        row_stamp.resize(ws.form.rows.len(), 0);
    }
    if **cur_stamp >= u32::MAX - 2 {
        row_stamp.fill(0);
        **cur_stamp = 0;
    }
    **cur_stamp = cur_stamp.saturating_add(1);
    let stamp = **cur_stamp;

    let mut checked = 0_u64;
    let mut batch = 0_usize;
    for inc_col in [col_i as usize, col_j as usize] {
        let Some(inc) = ws.inc.row_inc.get(inc_col) else {
            continue;
        };
        for &r_idx in inc {
            batch = batch.saturating_add(1);
            if batch >= 8 {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                checked = 0;
                batch = 0;
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return None;
                }
            }
            let Some(st) = row_stamp.get_mut(r_idx) else {
                continue;
            };
            if *st == stamp {
                continue;
            }
            *st = stamp;
            let Some(row) = ws.form.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            let a_i = reduce::row_coeff(&row.terms, col_i);
            let a_j = reduce::row_coeff(&row.terms, col_j);
            if a_i == 0 && a_j == 0 {
                continue;
            }
            checked = checked.saturating_add(1);
            if !row_delta_compatible(row.lower, row.upper, row_guard(row), a_i, a_j, shift) {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                return Some(false);
            }
        }
    }
    if checked > 0 || batch > 0 {
        clock.record(clock::CounterFamily::Detection, checked.max(1));
    }

    Some(true)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    #[test]
    fn row_delta_compatible_checks_sides_and_protection() {
        assert!(super::row_delta_compatible(
            None,
            Some(10),
            working::Guard::Open,
            3,
            2,
            super::super::DominanceShift::DecreaseFirst
        ));
        assert!(!super::row_delta_compatible(
            Some(0),
            Some(10),
            working::Guard::Open,
            3,
            2,
            super::super::DominanceShift::DecreaseFirst
        ));
        assert!(!super::row_delta_compatible(
            None,
            Some(10),
            working::Guard::Protected,
            3,
            2,
            super::super::DominanceShift::DecreaseFirst
        ));
    }

    #[test]
    fn shift_dominates_distinguishes_le_and_ge_rows() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).expect("x");
        let y = b.add_integer(0, 5).expect("y");
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear_domain(vec![(x, 2), (y, 1)], domain::Range::AtMost(10), tag)
            .expect("le");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut stamp = Vec::new();
        let mut cur = 0_u32;
        assert_eq!(
            super::shift_dominates(
                &ws,
                0,
                1,
                super::super::DominanceShift::DecreaseFirst,
                &mut (&mut stamp, &mut cur),
                None,
                &mut clk
            ),
            Some(true)
        );
        assert_eq!(
            super::shift_dominates(
                &ws,
                0,
                1,
                super::super::DominanceShift::IncreaseFirst,
                &mut (&mut stamp, &mut cur),
                None,
                &mut clk
            ),
            Some(false)
        );
    }
}
