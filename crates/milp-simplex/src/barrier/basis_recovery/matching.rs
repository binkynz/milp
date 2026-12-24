//! Greedy maximum-priority choice of columns that can each own a different row.
//!
//! Columns are offered in priority order and kept whenever an augmenting path gives every kept
//! column a row of its own, so the choice has full structural rank and dominates any other in
//! priority. Rows left over are for the caller's logicals. A failed search closes the rows it
//! met: no later path can leave them, so all failures together read each entry once.

use milp_core::index::Key as _;

use crate::barrier::kernel;
use crate::{scale, session, slot};

const SITE: &&str = &"basis_recovery::matching";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    Open,
    Closed,
    /// Met by the search with this number.
    Met(u32),
}

/// The rows owned so far.
#[derive(Debug)]
pub(super) struct Matching {
    owner: Vec<Option<slot::Var>>,
    mark: Vec<Mark>,
    searches: u32,
    /// Entries read.
    pub(super) work: u64,
}

// One column on the current path: the row it is trying to take and how far it has read.
#[derive(Clone, Copy, Debug)]
struct Step {
    var: slot::Var,
    next: usize,
    row: usize,
}

impl Matching {
    pub(super) fn new(rows: u32) -> Matching {
        Matching {
            owner: vec![None; rows as usize],
            mark: vec![Mark::Open; rows as usize],
            searches: 0,
            work: 0,
        }
    }

    /// The column that owns each row.
    pub(super) fn owners(&self) -> &[Option<slot::Var>] {
        &self.owner
    }

    /// Gives `var` a row, moving earlier columns to other rows if needed. Returns whether it
    /// fits.
    pub(super) fn offer(
        &mut self,
        scaling: &scale::Scaling,
        var: slot::Var,
    ) -> Result<bool, session::InvariantError> {
        self.searches += 1;
        let search = Mark::Met(self.searches);
        let mut met = Vec::new();
        let mut path = vec![Step {
            var,
            next: 0,
            row: 0,
        }];

        while let Some(step) = path.last_mut() {
            if step.next == 0
                && let Some(row) = self.unowned(scaling, step.var)?
            {
                step.row = row;
                for step in &path {
                    *kernel::at_mut(&mut self.owner, step.row, SITE)? = Some(step.var);
                }
                return Ok(true);
            }

            let Some(row) = row_at(scaling, step.var, step.next)? else {
                path.pop();
                continue;
            };
            step.next += 1;
            step.row = row.slot();
            self.work += 1;
            let mark = kernel::at_mut(&mut self.mark, row.slot(), SITE)?;
            if *mark == Mark::Closed || *mark == search {
                continue;
            }
            *mark = search;
            met.push(row.slot());
            if let Some(var) = kernel::at(&self.owner, row.slot(), SITE)? {
                path.push(Step {
                    var,
                    next: 0,
                    row: 0,
                });
            }
        }

        for row in met {
            *kernel::at_mut(&mut self.mark, row, SITE)? = Mark::Closed;
        }
        Ok(false)
    }

    // The row without an owner where the column's entry is largest.
    fn unowned(
        &mut self,
        scaling: &scale::Scaling,
        var: slot::Var,
    ) -> Result<Option<usize>, session::InvariantError> {
        let mut best: Option<(f64, usize)> = None;
        for (row, value) in scaling.entries(var)? {
            self.work += 1;
            if value != 0.0
                && kernel::at(&self.owner, row.slot(), SITE)?.is_none()
                && best.is_none_or(|(most, _)| value.abs() > most)
            {
                best = Some((value.abs(), row.slot()));
            }
        }
        Ok(best.map(|(_, row)| row))
    }
}

// The row of a column's `at`-th entry.
fn row_at(
    scaling: &scale::Scaling,
    var: slot::Var,
    at: usize,
) -> Result<Option<slot::Row>, session::InvariantError> {
    if let Some(row) = scaling.logical(var) {
        return Ok((at == 0).then_some(row));
    }
    let (rows, _) = scaling
        .by_column()
        .line_slices(kernel::narrow(var.slot(), SITE)?)
        .ok_or(session::InvariantError { at: SITE })?;

    Ok(rows.get(at).copied())
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::barrier::basis_recovery::matching;
    use crate::barrier::fixture;
    use crate::{scale, slot};

    // Three rows over four columns: x0 and x1 fit only the first two rows, as does x2.
    fn scaling() -> scale::Scaling {
        let program = fixture::program(
            &[(Some(0), None); 4],
            &[
                (vec![(0, 1), (1, 1), (2, 1)], (Some(1), None)),
                (vec![(0, 1), (2, 1)], (Some(1), None)),
                (vec![(3, 1)], (Some(1), None)),
            ],
            &[1, 1, 1, 1],
            0,
        );
        scale::Scaling::new(&program.model)
    }

    fn offered(order: &[u32]) -> (Vec<bool>, Vec<Option<usize>>) {
        let scaling = scaling();
        let mut matching = matching::Matching::new(3);
        let kept = order
            .iter()
            .map(|&slot| {
                matching
                    .offer(&scaling, slot::Var::from_slot(slot))
                    .unwrap()
            })
            .collect();
        let owners = matching
            .owners()
            .iter()
            .map(|owner| owner.map(|var| var.slot()))
            .collect();
        (kept, owners)
    }

    #[test]
    fn an_earlier_column_moves_over_for_a_later_one() {
        // x0 takes the first row, the only one x1 can have.
        assert_eq!(
            offered(&[0, 1]),
            (vec![true, true], vec![Some(1), Some(0), None])
        );
    }

    #[test]
    fn a_column_without_a_row_is_left_out_and_later_ones_still_fit() {
        assert_eq!(
            offered(&[0, 1, 2, 3]),
            (
                vec![true, true, false, true],
                vec![Some(1), Some(0), Some(3)]
            )
        );
    }

    #[test]
    fn a_logical_holds_only_its_own_row() {
        // The logicals of the first two rows leave no room for x0.
        assert_eq!(offered(&[4, 5, 0]).0, [true, true, false]);
        assert_eq!(
            offered(&[0, 4]),
            (vec![true, true], vec![Some(4), Some(0), None])
        );
        assert_eq!(offered(&[1, 4]).0, [true, false]);
    }
}
