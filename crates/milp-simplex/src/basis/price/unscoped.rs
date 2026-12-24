//! Sparse row-wise PRICE over every nonbasic, without a branch on what no processor can predict.

use milp_core::index::Key as _;

use crate::basis::workspace;
use crate::sparse::scattered;
use crate::state;
use crate::{scale, session, slot};

// The pivot row under way: its values, its members, and the members in the order they were met in
// the first `end` places of `listed`, which has one more place than there are variables.
struct Pattern<'a> {
    values: &'a mut [f64],
    member: &'a mut [u64],
    listed: &'a mut [slot::Var],
    end: usize,
}

impl Pattern<'_> {
    // Adds the terms of a row's nonbasics. Which of them are already met follows no pattern, so
    // each is written to the list, whose end moves only past a new one.
    #[inline]
    fn add(&mut self, (vars, values): (&[slot::Var], &[f64]), rho: f64) -> Option<()> {
        let mut end = self.end;
        for (&var, &value) in vars.iter().zip(values) {
            let slot = var.slot();
            *self.values.get_mut(slot)? += rho * value;
            let bit = 1_u64 << (slot & 63);
            let word = self.member.get_mut(slot >> 6)?;
            let fresh = *word & bit == 0;
            *word |= bit;
            *self.listed.get_mut(end)? = var;
            end += usize::from(fresh);
        }
        self.end = end;
        Some(())
    }
}

impl workspace::Workspace {
    // α_r over every nonbasic from the rows of ρ_r, in their order, into a cleared row; returns the
    // entries counted.
    pub(super) fn price_rows_unscoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"price::price_rows",
        };
        let kept = state.nonbasic();
        let sides = state.partition().side_slice();
        let (values, member, index) = self.tableau.row.sparse_parts_mut();
        let room = values.len().saturating_add(1);
        if self.listed.len() < room {
            self.listed.resize(room, slot::Var::from_slot(0));
        }
        let mut pattern = Pattern {
            values,
            member: member.words_mut(),
            listed: &mut self.listed,
            end: 0,
        };
        let mut priced = 0_u64;
        for (row, rho) in self.tableau.rho.entries() {
            let line = kept.line(row).ok_or(missing)?;
            pattern.add((line.vars, line.values), rho).ok_or(missing)?;
            let logical = scaling.logical_of(row).ok_or(missing)?;
            if *sides.get(logical.slot()).ok_or(missing)? != 0 {
                pattern.add((&[logical], &[-1.0]), rho).ok_or(missing)?;
            }
            priced = priced
                .saturating_add(u64::try_from(line.counted).unwrap_or(u64::MAX))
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

    type Priced = (Vec<u64>, Vec<u64>, Vec<slot::Var>);

    // The rows added in order: the values' bits, the members' words and the variables listed.
    fn priced(rows: &[(Vec<(u32, f64)>, f64)], vars: usize) -> Priced {
        let mut values = vec![0.0; vars];
        let mut member = vec![0_u64; vars.div_ceil(64)];
        let mut listed = vec![slot::Var::from_slot(0); vars + 1];
        let mut pattern = super::Pattern {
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
            pattern.add((&vars, &terms), *rho).unwrap();
        }
        let end = pattern.end;
        listed.truncate(end);
        let bits = values.iter().map(|value| value.to_bits()).collect();
        (bits, member, listed)
    }

    // The same by its definition: every term added to its variable's sum, and each variable
    // listed where it first appears.
    fn defined(rows: &[(Vec<(u32, f64)>, f64)], vars: usize) -> Priced {
        let mut values = vec![0.0_f64; vars];
        let mut member = vec![0_u64; vars.div_ceil(64)];
        let mut listed = Vec::new();
        for (row, rho) in rows {
            for &(var, value) in row {
                let var = slot::Var::from_slot(var);
                *values.get_mut(var.slot()).unwrap() += rho * value;
                *member.get_mut(var.slot() / 64).unwrap() |= 1 << (var.slot() % 64);
                if !listed.contains(&var) {
                    listed.push(var);
                }
            }
        }
        let bits = values.iter().map(|value| value.to_bits()).collect();
        (bits, member, listed)
    }

    proptest! {
        // Small multipliers and values, so that sums cancel and slots return to zero.
        #[test]
        fn rows_add_and_list_what_their_terms_define(
            vars in 1_u32..200,
            rows in prop::collection::vec(
                (prop::collection::vec((any::<u32>(), -2_i32..3), 0..8), -2_i32..3),
                0..40,
            ),
        ) {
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
            let vars = usize::try_from(vars).unwrap();
            prop_assert_eq!(priced(&rows, vars), defined(&rows, vars));
        }
    }
}
