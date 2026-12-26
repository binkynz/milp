//! Orbitopal staircase and adjacent-column lexicographic box tightenings.

use super::{orbitope, propagate};

pub(super) fn propagate_packing_staircase(
    spec: &orbitope::OrbitopalSpec,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<propagate::SymmetryFixing>,
    changed: &mut bool,
) -> bool {
    let m = spec.staircase_rows.min(spec.rows).min(spec.matrix.len());
    if m == 0 {
        return true;
    }
    if !propagate_staircase_rows(spec, m, bounds, fixings, changed) {
        return false;
    }
    let Some(earliest) = propagate_earliest_active_rows(spec, m, bounds, fixings, changed) else {
        return false;
    };
    propagate_backward_forcing(spec, m, &earliest, bounds, fixings, changed)
}

/// Row-level packing (`<= 1`) and partitioning (`== 1`) propagation.
fn propagate_staircase_rows(
    spec: &orbitope::OrbitopalSpec,
    m: usize,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<propagate::SymmetryFixing>,
    changed: &mut bool,
) -> bool {
    let is_partitioning = matches!(spec.kind, orbitope::OrbitopeKind::Partitioning);
    for (r_idx, row) in spec.matrix.iter().take(m).enumerate() {
        let row_is_partitioning = is_partitioning || r_idx < spec.partitioning_rows;
        let mut fixed_ones = 0_usize;
        let mut free_col: Option<u32> = None;
        let mut cand_count = 0_usize;
        for &col in row {
            let Some(&(lo, hi)) = bounds.get(col as usize) else {
                continue;
            };
            if lo > hi {
                return false;
            }
            if lo == 1 {
                fixed_ones = fixed_ones.saturating_add(1);
            }
            if hi == 1 {
                cand_count = cand_count.saturating_add(1);
                free_col = Some(col);
            }
        }
        if fixed_ones > 1 || (row_is_partitioning && cand_count == 0) {
            return false;
        }
        if fixed_ones == 1 {
            for &col in row {
                if let Some(&(lo, hi)) = bounds.get(col as usize)
                    && lo == 0
                    && hi == 1
                    && !propagate::fix_bound(
                        col,
                        0,
                        0,
                        propagate::FixingOrigin::Orbitopal,
                        bounds,
                        fixings,
                        changed,
                    )
                {
                    return false;
                }
            }
        } else if row_is_partitioning
            && cand_count == 1
            && let Some(c) = free_col
            && !propagate::fix_bound(
                c,
                1,
                1,
                propagate::FixingOrigin::Orbitopal,
                bounds,
                fixings,
                changed,
            )
        {
            return false;
        }
    }
    true
}

/// Earliest active row recurrence: in a lexicographically descending
/// packing/partitioning orbitope, column `c` cannot hold `1` at `r <= earliest_one[c - 1]`.
fn propagate_earliest_active_rows(
    spec: &orbitope::OrbitopalSpec,
    m: usize,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<propagate::SymmetryFixing>,
    changed: &mut bool,
) -> Option<Vec<Option<usize>>> {
    let mut earliest: Vec<Option<usize>> = vec![None; spec.cols];
    let mut prev_min_row: Option<usize> = None;
    for c in 0..spec.cols {
        let start_r = match (c, prev_min_row) {
            (0, _) => 0_usize,
            (_, Some(pr)) => pr.saturating_add(1),
            (_, None) => m,
        };
        let mut found: Option<usize> = None;
        for r in start_r..m {
            let Some(col) = spec.matrix.get(r).and_then(|row| row.get(c)).copied() else {
                continue;
            };
            if let Some(&(_, hi)) = bounds.get(col as usize)
                && hi >= 1
            {
                found = Some(r);
                break;
            }
        }
        if let Some(slot) = earliest.get_mut(c) {
            *slot = found;
        }
        prev_min_row = found;
    }

    for (r, row) in spec.matrix.iter().take(m).enumerate() {
        for (c, &col) in row.iter().enumerate() {
            let allowed_from = if c == 0 {
                0_usize
            } else {
                earliest
                    .get(c.saturating_sub(1))
                    .copied()
                    .flatten()
                    .map_or(m, |er| er.saturating_add(1))
            };
            if r < allowed_from
                && !propagate::fix_bound(
                    col,
                    0,
                    0,
                    propagate::FixingOrigin::Orbitopal,
                    bounds,
                    fixings,
                    changed,
                )
            {
                return None;
            }
        }
    }
    Some(earliest)
}

/// Backward forcing: if column `c >= 1` is fixed to `1` at row `r`,
/// check whether column `c - 1` has a UNIQUE admissible row in `[earliest[c-1]..r)`.
fn propagate_backward_forcing(
    spec: &orbitope::OrbitopalSpec,
    m: usize,
    earliest: &[Option<usize>],
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<propagate::SymmetryFixing>,
    changed: &mut bool,
) -> bool {
    for c in 1..spec.cols {
        let Some(first_c_one) = (0..m).find(|&r| {
            spec.matrix
                .get(r)
                .and_then(|row| row.get(c))
                .and_then(|&col| bounds.get(col as usize))
                .is_some_and(|&(lo, _)| lo == 1)
        }) else {
            continue;
        };
        let Some(min_prev) = earliest.get(c.saturating_sub(1)).copied().flatten() else {
            return false;
        };
        if min_prev >= first_c_one {
            return false;
        }
        let mut prev_cand_count = 0_usize;
        let mut only_prev_col: Option<u32> = None;
        let mut prev_already_one = false;
        for r in min_prev..first_c_one {
            if let Some(&col) = spec
                .matrix
                .get(r)
                .and_then(|row| row.get(c.saturating_sub(1)))
                && let Some(&(lo, hi)) = bounds.get(col as usize)
            {
                if lo == 1 {
                    prev_already_one = true;
                    break;
                }
                if hi == 1 {
                    prev_cand_count = prev_cand_count.saturating_add(1);
                    only_prev_col = Some(col);
                    if prev_cand_count > 1 {
                        break;
                    }
                }
            }
        }
        if !prev_already_one {
            if prev_cand_count == 0 {
                return false;
            }
            if prev_cand_count == 1
                && let Some(only_col) = only_prev_col
                && !propagate::fix_bound(
                    only_col,
                    1,
                    1,
                    propagate::FixingOrigin::Orbitopal,
                    bounds,
                    fixings,
                    changed,
                )
            {
                return false;
            }
        }
    }
    true
}

pub(super) fn propagate_adjacent_columns_lex(
    spec: &orbitope::OrbitopalSpec,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<propagate::SymmetryFixing>,
    changed: &mut bool,
) -> bool {
    for c in 0..spec.cols.saturating_sub(1) {
        let mut r = 0_usize;
        while r < spec.rows {
            let Some(row) = spec.matrix.get(r) else {
                break;
            };
            let (Some(&col_a), Some(&col_b)) = (row.get(c), row.get(c.saturating_add(1))) else {
                break;
            };
            let (Some(&(lo_a, hi_a)), Some(&(lo_b, hi_b))) =
                (bounds.get(col_a as usize), bounds.get(col_b as usize))
            else {
                break;
            };
            if lo_a > hi_a || lo_b > hi_b {
                return false;
            }
            if hi_a < lo_b {
                return false;
            }
            if lo_b > lo_a
                && !propagate::fix_bound(
                    col_a,
                    lo_b,
                    hi_a,
                    propagate::FixingOrigin::Orbitopal,
                    bounds,
                    fixings,
                    changed,
                )
            {
                return false;
            }
            if hi_a < hi_b
                && !propagate::fix_bound(
                    col_b,
                    lo_b,
                    hi_a,
                    propagate::FixingOrigin::Orbitopal,
                    bounds,
                    fixings,
                    changed,
                )
            {
                return false;
            }
            let (Some(&(n_lo_a, n_hi_a)), Some(&(n_lo_b, n_hi_b))) =
                (bounds.get(col_a as usize), bounds.get(col_b as usize))
            else {
                break;
            };
            if n_lo_a == n_hi_a && n_lo_b == n_hi_b && n_lo_a == n_lo_b {
                r = r.saturating_add(1);
                continue;
            }
            break;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use crate::{orbitope, propagate};

    #[test]
    fn backward_forcing_early_break_matches_when_later_row_is_fixed_one() {
        // 4x2 packing orbitope matrix:
        // col 0: rows 0, 1 are (0, 1) (triggers prev_cand_count > 1 early break), row 2 is (1, 1).
        // col 1: row 3 is (1, 1) (first_c_one = 3).
        let spec = orbitope::OrbitopalSpec {
            kind: orbitope::OrbitopeKind::Packing,
            rows: 4,
            cols: 2,
            staircase_rows: 4,
            partitioning_rows: 0,
            matrix: vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]],
        };
        let mut bounds = vec![
            (0_i64, 1_i64),
            (0, 1),
            (1, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (1, 1),
        ];
        let mut fixings: Vec<propagate::SymmetryFixing> = Vec::new();
        let mut changed = false;
        assert!(super::propagate_packing_staircase(
            &spec,
            &mut bounds,
            &mut fixings,
            &mut changed,
        ));
        // Only upper-triangle col 1 row 0 should be forced to 0; col 0 rows 0..2 stay unfixed.
        assert_eq!(bounds.first(), Some(&(0, 1)));
        assert_eq!(bounds.get(1), Some(&(0, 1)));
        assert_eq!(bounds.get(2), Some(&(1, 1)));
    }
}
