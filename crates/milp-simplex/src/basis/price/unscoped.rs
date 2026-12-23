//! Sparse row-wise PRICE over every nonbasic, without a branch on what no processor can predict.

use milp_core::index::Key as _;

use crate::basis::workspace;
use crate::sparse::scattered;
use crate::state;
use crate::{scale, session, slot};

// The pivot row under way: its values, its members, and the members in the order they were met in
// the first `end` places of `listed`, which has one more place than there are variables.
struct Pattern<'a> {
    sides: &'a [i8],
    values: &'a mut [f64],
    member: &'a mut [u64],
    listed: &'a mut [slot::Var],
    end: usize,
}

impl Pattern<'_> {
    // Adds the terms of a short row, whose basic entries are still in it. Which variables are basic
    // or already met follows no pattern, so each is written to the list, whose end moves only past
    // a new nonbasic, and a basic one adds its term times zero. `rho` must be finite, as every
    // matrix value is, for that product to be a zero.
    #[inline]
    fn add_mixed(&mut self, (vars, values): (&[slot::Var], &[f64]), rho: f64) -> Option<()> {
        let mut end = self.end;
        for (&var, &value) in vars.iter().zip(values) {
            let slot = var.slot();
            // A side is 0 for a basic variable, else 1 or -1.
            let nonbasic = *self.sides.get(slot)? & 1;
            *self.values.get_mut(slot)? += rho * (value * f64::from(nonbasic));
            let bit = u64::from(nonbasic.unsigned_abs()) << (slot & 63);
            let word = self.member.get_mut(slot >> 6)?;
            let fresh = bit & !*word;
            *word |= bit;
            *self.listed.get_mut(end)? = var;
            end += usize::from(fresh != 0);
        }
        self.end = end;
        Some(())
    }

    // Adds the terms of the nonbasics among `vars`; `pure` promises that they all are.
    #[inline]
    fn add_chosen(
        &mut self,
        (vars, values): (&[slot::Var], &[f64]),
        rho: f64,
        pure: bool,
    ) -> Option<()> {
        for (&var, &value) in vars.iter().zip(values) {
            let slot = var.slot();
            if !pure && *self.sides.get(slot)? == 0 {
                continue;
            }
            let target = self.values.get_mut(slot)?;
            // A nonzero slot is already a member, so only a zero one needs the bitmap.
            if *target == 0.0 {
                let bit = 1_u64 << (slot & 63);
                let word = self.member.get_mut(slot >> 6)?;
                if *word & bit == 0 {
                    *word |= bit;
                    *self.listed.get_mut(self.end)? = var;
                    self.end += 1;
                }
            }
            *target += rho * value;
        }
        Some(())
    }
}

impl workspace::Workspace {
    // α_r over every nonbasic from the rows of ρ_r, in their order, into a cleared row; returns the
    // entries read.
    pub(super) fn price_rows_unscoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "price::price_rows",
        };
        let kept = state.nonbasic();
        let by_row = scaling.by_row();
        let (values, member, index) = self.tableau.row.sparse_parts_mut();
        let room = values.len().saturating_add(1);
        if self.listed.len() < room {
            self.listed.resize(room, slot::Var::from_slot(0));
        }
        let mut pattern = Pattern {
            sides: state.partition().side_slice(),
            values,
            member: member.words_mut(),
            listed: &mut self.listed,
            end: 0,
        };
        let mut priced = 0_u64;
        for (row, rho) in self.tableau.rho.entries() {
            let logical: (&[slot::Var], &[f64]) =
                (&[scaling.logical_of(row).ok_or(missing)?], &[-1.0]);
            let line = if kept.keeps(row) {
                #[cfg(debug_assertions)]
                if !kept.agrees(row, by_row, state.partition())? {
                    return Err(session::InvariantError {
                        at: "price::price_rows: the nonbasic rows left the partition",
                    });
                }
                let line = kept.row_slices(row).ok_or(missing)?;
                pattern.add_chosen(line, rho, true).ok_or(missing)?;
                pattern.add_chosen(logical, rho, false).ok_or(missing)?;
                line
            } else {
                let slot = u32::try_from(row.slot()).map_err(|_| missing)?;
                let line = by_row.line_slices(slot).ok_or(missing)?;
                if rho.is_finite() {
                    pattern.add_mixed(line, rho).ok_or(missing)?;
                    pattern.add_mixed(logical, rho).ok_or(missing)?;
                } else {
                    pattern.add_chosen(line, rho, false).ok_or(missing)?;
                    pattern.add_chosen(logical, rho, false).ok_or(missing)?;
                }
                line
            };
            priced = priced
                .saturating_add(u64::try_from(line.0.len()).unwrap_or(u64::MAX))
                .saturating_add(1);
        }
        let end = pattern.end;
        index.extend_from_slice(self.listed.get(..end).ok_or(missing)?);
        debug_assert!(self.tableau.row.tracking() == scattered::Index::Exact);
        Ok(priced)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::index::Key as _;

    use crate::slot;

    // The rows added in order by one of the two passes: the values' bits, the members' words and
    // the variables listed.
    fn priced(
        rows: &[(Vec<(u32, f64)>, f64)],
        sides: &[i8],
        mixed: bool,
    ) -> (Vec<u64>, Vec<u64>, Vec<slot::Var>) {
        let mut values = vec![0.0; sides.len()];
        let mut member = vec![0_u64; sides.len().div_ceil(64)];
        let mut listed = vec![slot::Var::from_slot(0); sides.len() + 1];
        let mut pattern = super::Pattern {
            sides,
            values: &mut values,
            member: &mut member,
            listed: &mut listed,
            end: 0,
        };
        for (row, rho) in rows {
            let (vars, terms): (Vec<_>, Vec<_>) = row
                .iter()
                .map(|&(var, value)| (slot::Var::from_slot(var), value))
                .unzip();
            if mixed {
                pattern.add_mixed((&vars, &terms), *rho).unwrap();
            } else {
                pattern.add_chosen((&vars, &terms), *rho, false).unwrap();
            }
        }
        let end = pattern.end;
        listed.truncate(end);
        let bits = values.iter().map(|value| value.to_bits()).collect();
        (bits, member, listed)
    }

    proptest! {
        // Small multipliers and values, so that sums cancel and slots return to zero.
        #[test]
        fn a_mixed_row_adds_and_lists_what_choosing_its_nonbasics_does(
            sides in prop::collection::vec(-1_i8..2, 1..200),
            rows in prop::collection::vec(
                (prop::collection::vec((any::<u32>(), -2_i32..3), 0..8), -2_i32..3),
                0..40,
            ),
        ) {
            let vars = u32::try_from(sides.len()).unwrap();
            let rows: Vec<_> = rows
                .into_iter()
                .map(|(row, rho)| {
                    let row = row
                        .into_iter()
                        .map(|(var, value)| (var % vars, f64::from(value) * 0.1))
                        .collect();
                    (row, f64::from(rho) * 0.3)
                })
                .collect();
            prop_assert_eq!(priced(&rows, &sides, true), priced(&rows, &sides, false));
        }
    }

    #[test]
    fn a_row_with_an_infinite_multiplier_leaves_the_basics_at_zero() {
        let rows = [(vec![(0, 1.0), (1, 1.0)], f64::INFINITY)];
        let (bits, _, listed) = priced(&rows, &[0, 1], false);
        assert_eq!(bits, [0, f64::INFINITY.to_bits()]);
        assert_eq!(listed, [slot::Var::from_slot(1)]);
    }
}
