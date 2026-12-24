//! Row-eta solves and the lazy row-to-eta transpose index.

use milp_core::index::Key as _;

use crate::sparse::scattered;
use crate::{session, slot};

// The entries a sweep may read per key of the pattern before chasing the keys' links costs less.
const SWEEP_ENTRIES_PER_KEY: usize = 8;

impl super::Etas {
    // Row etas in creation order: x_pivot −= r_kᵀx. On a tracked pattern shorter than the file
    // only the etas with an entry in a row the pattern holds are counted, and those the index
    // finds are the ones a short sweep would count, so both give the same bits and work.
    pub(crate) fn ftran_row(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.heads.is_empty() {
            return Ok(0);
        }
        match mode {
            scattered::Mode::Sparse
                if x.tracking() != scattered::Index::Lost && x.count() < self.entries.len() =>
            {
                if x.count() == 0 {
                    return Ok(0);
                }
                if self.entries.len() <= x.count().saturating_mul(SWEEP_ENTRIES_PER_KEY) {
                    self.ftran_row_swept::<true>(x)
                } else {
                    self.ftran_row_indexed(x)
                }
            }
            scattered::Mode::Sparse => self.ftran_row_swept::<false>(x),
            scattered::Mode::Dense => self.ftran_row_dense(x),
        }
    }

    // Every eta in turn. `HELD` leaves out of the count those with no entry in the pattern.
    fn ftran_row_swept<const HELD: bool>(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::ftran_row",
        };
        let mut touched: u64 = 0;
        let (x_values, x_member, x_index) = x.sparse_parts_mut();
        for head in &self.heads {
            let line = self.line(head).ok_or(missing)?;
            let sum = super::dot(line, x_values);
            if sum != 0.0 {
                let pivot_slot = head.pivot.slot();
                if x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                    x_index.push(head.pivot);
                }
                *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
            } else if HELD
                && !line.iter().any(|entry| {
                    x_member.contains(u32::try_from(entry.row.slot()).unwrap_or(u32::MAX))
                })
            {
                continue;
            }
            touched += 1 + line.len() as u64;
        }
        Ok(touched)
    }

    fn ftran_row_indexed(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::ftran_row",
        };
        let mut index = std::mem::take(&mut self.row_index);
        let touched = index
            .sync(x.values().len(), self)
            .and_then(|()| self.ftran_row_linked(x, &mut index).ok_or(missing));
        self.row_index = index;
        touched
    }

    fn ftran_row_linked(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        index: &mut RowIndex,
    ) -> Option<u64> {
        let mut touched: u64 = 0;
        let RowIndex {
            newest,
            older,
            active,
            ..
        } = index;
        active.clear();
        active.resize(self.heads.len().div_ceil(64), 0);
        let (x_values, x_member, x_index) = x.sparse_parts_mut();
        for &row in x_index.iter() {
            let mut link = *newest.get(row.slot())?;
            while link.eta != Link::NONE.eta {
                *active.get_mut((link.eta >> 6) as usize)? |= 1_u64 << (link.eta & 63);
                match older.get(link.next as usize) {
                    Some(&next) => link = next,
                    None => break,
                }
            }
        }
        for at in 0..active.len() {
            loop {
                let word = active.get_mut(at)?;
                if *word == 0 {
                    break;
                }
                let eta = u32::try_from(at << 6).ok()? + word.trailing_zeros();
                *word &= *word - 1;
                let (pivot, line) = self.eta(eta)?;
                let sum = super::dot(line, x_values);
                touched += 1 + line.len() as u64;
                if sum == 0.0 {
                    continue;
                }
                let pivot_slot = pivot.slot();
                *x_values.get_mut(pivot_slot)? += -sum;
                if !x_member.insert(u32::try_from(pivot_slot).ok()?) {
                    continue;
                }
                x_index.push(pivot);
                // Links run newest first, and only an eta still ahead reads the row just filled.
                let mut link = *newest.get(pivot_slot)?;
                while link.eta != Link::NONE.eta && link.eta > eta {
                    *active.get_mut((link.eta >> 6) as usize)? |= 1_u64 << (link.eta & 63);
                    match older.get(link.next as usize) {
                        Some(&next) => link = next,
                        None => break,
                    }
                }
            }
        }
        Some(touched)
    }

    fn ftran_row_dense(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::ftran_row",
        };
        let mut touched: u64 = 0;
        let mut wrote = false;
        let values = x.values_mut();
        for head in &self.heads {
            let line = self.line(head).ok_or(missing)?;
            let sum = super::dot(line, values);
            touched += 1 + line.len() as u64;
            if sum != 0.0 {
                *values.get_mut(head.pivot.slot()).ok_or(missing)? += -sum;
                wrote = true;
            }
        }
        if wrote {
            x.set_lost();
        }
        Ok(touched)
    }

    // Row etas transposed, newest first: x_k −= r_k · x_pivot. A tracked pattern shorter than the
    // file counts only the etas whose pivot row it holds.
    pub(crate) fn btran_row(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.heads.is_empty() {
            return Ok(0);
        }
        let held = x.tracking() != scattered::Index::Lost
            && x.count() < self.heads.len()
            && (mode == scattered::Mode::Sparse || x.count().saturating_mul(8) < x.values().len());
        match mode {
            _ if held && x.count() == 0 => Ok(0),
            _ if held => self.btran_row_swept::<true>(x),
            scattered::Mode::Sparse => self.btran_row_swept::<false>(x),
            scattered::Mode::Dense => self.btran_row_dense(x),
        }
    }

    fn btran_row_swept<const HELD: bool>(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::btran_row",
        };
        let mut touched: u64 = 0;
        let (x_values, x_member, x_index) = x.sparse_parts_mut();
        for head in self.heads.iter().rev() {
            let pivot_slot = head.pivot.slot();
            if HELD && !x_member.contains(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                continue;
            }
            let value = *x_values.get(pivot_slot).ok_or(missing)?;
            touched += 1;
            if value != 0.0 {
                let line = self.line(head).ok_or(missing)?;
                touched += line.len() as u64;
                super::axpy_sparse(line, -value, x_values, x_member, x_index)?;
            }
        }
        Ok(touched)
    }

    fn btran_row_dense(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::btran_row",
        };
        let mut touched: u64 = 0;
        let mut wrote = false;
        let values = x.values_mut();
        for head in self.heads.iter().rev() {
            let value = *values.get(head.pivot.slot()).ok_or(missing)?;
            touched += 1;
            if value != 0.0 {
                let line = self.line(head).ok_or(missing)?;
                touched += line.len() as u64;
                super::axpy_dense(line, -value, values)?;
                wrote = true;
            }
        }
        if wrote {
            x.set_lost();
        }
        Ok(touched)
    }
}

// An eta with an entry in a row, and the place in `older` of the next one, created before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    eta: u32,
    next: u32,
}

impl Link {
    const NONE: Link = Link {
        eta: u32::MAX,
        next: u32::MAX,
    };

    // An eta or a place in `older` as a link names it, but for the one `NONE` stands for.
    fn place(at: usize) -> Option<u32> {
        u32::try_from(at).ok().filter(|&at| at != Link::NONE.eta)
    }
}

// The etas with an entry in each row, newest first, brought up to date only by the solves that
// read it. The newest link lies in the row's own slot, since most rows have one or none.
#[derive(Debug, Default)]
pub(super) struct RowIndex {
    newest: Vec<Link>,
    older: Vec<Link>,
    linked_rows: Vec<slot::Row>,
    linked_etas: usize,
    active: Vec<u64>,
}

impl RowIndex {
    pub(super) fn clear(&mut self) {
        for row in self.linked_rows.drain(..) {
            if let Some(newest) = self.newest.get_mut(row.slot()) {
                *newest = Link::NONE;
            }
        }
        self.older.clear();
        self.linked_etas = 0;
    }

    // Links every eta not yet linked. A failure leaves the index empty, as links to part of an
    // eta would be taken for all of it.
    fn sync(&mut self, rows: usize, etas: &super::Etas) -> Result<(), session::InvariantError> {
        let linked = self.link(rows, etas).ok_or(session::InvariantError {
            at: &"eta::row_index",
        });
        if linked.is_err() {
            self.clear();
        }
        linked
    }

    fn link(&mut self, rows: usize, etas: &super::Etas) -> Option<()> {
        if self.newest.len() < rows {
            self.newest.resize(rows, Link::NONE);
        }
        for eta in self.linked_etas..etas.heads.len() {
            let eta = Link::place(eta)?;
            let (_, line) = etas.eta(eta)?;
            for entry in line {
                let newest = self.newest.get_mut(entry.row.slot())?;
                let next = if *newest == Link::NONE {
                    self.linked_rows.push(entry.row);
                    Link::NONE.next
                } else {
                    let at = Link::place(self.older.len())?;
                    self.older.push(*newest);
                    at
                };
                *newest = Link { eta, next };
            }
        }
        self.linked_etas = etas.heads.len();
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::factor::eta;
    use crate::slot;
    use crate::sparse::scattered;

    // Etas pivoting on row 0 with entries in rows 2 and 9.
    fn etas() -> eta::Etas {
        let mut etas = eta::Etas::new();
        for row in [2, 9] {
            etas.push(slot::Row::from_slot(row), 1.0);
        }
        etas.finish(slot::Row::from_slot(0)).unwrap();
        etas
    }

    #[test]
    fn a_link_names_every_place_but_the_one_that_stands_for_none() {
        let none = u32::MAX as usize;
        assert_eq!(super::Link::place(none - 1), Some(u32::MAX - 1));
        assert_eq!(super::Link::place(none), None);
        assert_eq!(super::Link::place(none + 1), None);
    }

    // The entry in row 2 is linked before the one in row 9 is found to be out of range.
    #[test]
    fn a_failed_sync_leaves_the_index_empty() {
        let mut index = super::RowIndex::default();

        assert!(index.sync(5, &etas()).is_err());
        assert_eq!((index.linked_etas, index.older.len()), (0, 0));
        assert!(index.linked_rows.is_empty());
        assert!(index.newest.iter().all(|&link| link == super::Link::NONE));
        index.sync(10, &etas()).unwrap();
        assert_eq!((index.linked_etas, index.linked_rows.len()), (1, 2));
    }

    #[test]
    fn an_entry_past_a_dense_vector_is_an_invariant_error() {
        let pivot = slot::Row::from_slot(0);
        let mut short = scattered::Scattered::new(5);
        short.add_sparse(pivot, 1.0).unwrap();
        let mut long = scattered::Scattered::new(10);
        long.add_sparse(pivot, 1.0).unwrap();

        for solve in [
            |x: &mut _| etas().btran_row(x, scattered::Mode::Dense),
            |x: &mut _| etas().ftran_column(x, scattered::Mode::Dense),
        ] {
            assert!(solve(&mut short.clone()).is_err());
            assert!(solve(&mut long.clone()).is_ok());
        }
    }
}
