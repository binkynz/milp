//! Reduced costs summed over the rows with a nonzero multiplier.

use milp_core::index::{self, Key as _};

use crate::{slot, sparse};

// The largest magnitude every partial sum is proved to stay within.
const REACH: u128 = i128::MAX.unsigned_abs();

// Writes R = 2^common c − Aᵀ Y into `sums`, reading only the rows Y does not zero, which leaves out
// most of the matrix where few rows bind. The sums wrap, and `reach` proves that none did: it
// bounds |2^common c_j| + Σ_i |a_ij| |Y_i| over every column at once. None where that bound leaves
// i128, though each column's own sum may still fit; `sums` then holds nothing.
pub(super) fn reduce(
    sums: &mut index::Vec<slot::Var, i128>,
    (objective, common): (&[(slot::Var, i64)], u32),
    by_row: &sparse::Lines<slot::Var>,
    scaled: &[i128],
) -> Option<()> {
    let sums = sums.values_mut();
    sums.fill(0);
    let mut largest = 0_u64;
    for &(var, cost) in objective {
        largest = largest.max(cost.unsigned_abs());
        *sums.get_mut(var.slot())? = i128::from(cost).wrapping_shl(common);
    }
    let mut reach = 1_u128
        .checked_shl(common)?
        .checked_mul(u128::from(largest))
        .filter(|&reach| reach <= REACH)?;

    for (row, &y) in (0_u32..).zip(scaled) {
        if y == 0 {
            continue;
        }
        let (columns, coeffs) = by_row.line_slices(row)?;
        let mut weight = 0_u64;
        for (&column, &value) in columns.iter().zip(coeffs) {
            let sum = sums.get_mut(column.slot())?;
            *sum = sum.wrapping_sub(y.wrapping_mul(i128::from(value)));
            weight = weight.saturating_add(value.unsigned_abs());
        }
        // A saturated weight bounds nothing.
        if weight == u64::MAX {
            return None;
        }
        reach = y
            .unsigned_abs()
            .checked_mul(u128::from(weight))
            .and_then(|row| reach.checked_add(row))
            .filter(|&reach| reach <= REACH)?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use milp_core::index::{self, Key as _};
    use proptest::prelude::*;

    use crate::{slot, sparse};

    fn reduce(
        rows: &[Vec<(u32, i64)>],
        costs: &[i64],
        scaled: &[i128],
        common: u32,
    ) -> Option<Vec<i128>> {
        let by_row = sparse::Lines::from_lines(rows.iter().map(|row| {
            row.iter()
                .map(|&(column, value)| (slot::Var::from_slot(column), value))
        }));
        let objective: Vec<_> = (0_u32..)
            .map(slot::Var::from_slot)
            .zip(costs.iter().copied())
            .filter(|&(_, cost)| cost != 0)
            .collect();
        let mut sums = index::Vec::new();
        // What an earlier evaluation left behind.
        sums.fill(u32::try_from(costs.len()).unwrap(), 77);
        super::reduce(&mut sums, (&objective, common), &by_row, scaled)
            .map(|()| sums.values().to_vec())
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(256))]

        #[test]
        fn sums_match_each_column_taken_apart(
            costs in prop::collection::vec(-50_i64..50, 5),
            // Columns may repeat within a row.
            rows in prop::collection::vec(
                (prop::collection::vec((0_u32..5, -9_i64..9), 0..7), prop::sample::select(vec![
                    0_i128, 0, 1, -3, 1 << 70, -(1 << 90), (1 << 101) + 5,
                ])),
                0..8,
            ),
            common in 0_u32..80,
        ) {
            let (rows, scaled): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
            let mut expected: Vec<i128> =
                costs.iter().map(|&cost| i128::from(cost) << common).collect();
            for (row, &y) in rows.iter().zip(&scaled) {
                for &(column, value) in row {
                    *expected.get_mut(column as usize).unwrap() -= i128::from(value) * y;
                }
            }
            prop_assert_eq!(reduce(&rows, &costs, &scaled, common), Some(expected));
        }
    }

    #[test]
    fn a_sum_that_might_leave_i128_is_refused() {
        let half = 1_i128 << 126;
        let row = |value| vec![vec![(0, value)]];
        assert_eq!(reduce(&row(1), &[0], &[-half], 0), Some(vec![half]));
        assert_eq!(reduce(&row(2), &[0], &[half], 0), None);
        assert_eq!(reduce(&row(1), &[0], &[i128::MIN], 0), None);
        // The cost and the row fit apart but not together.
        assert_eq!(reduce(&row(1), &[1], &[-half], 126), None);
        assert_eq!(reduce(&row(1), &[2], &[0], 126), None);
        // Neither a saturated weight nor a multiplier of a zeroed row counts.
        let wide = vec![vec![(0, i64::MIN), (0, i64::MIN), (0, 1)]];
        assert_eq!(reduce(&wide, &[0], &[1], 0), None);
        assert_eq!(reduce(&wide, &[3], &[0], 4), Some(vec![48]));
    }
}
