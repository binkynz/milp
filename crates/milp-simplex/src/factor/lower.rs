//! L etas linked for hypersparse solves.
//!
//! Links rebuilt with L, guarded forward and backward bitset walks (`Route::Walk`) and a reached-set ordering that keep every route bit-identical to a sweep.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - John R. Gilbert, Tim Peierls (1988). Sparse partial pivoting in time proportional to arithmetic operations. SIAM Journal on Scientific and Statistical Computing 9(5):862-874.

use crate::factor::route as reach;
use crate::factor::{eta, route};
use crate::index::{self, Key as _};
use crate::sparse::scattered;
use crate::{session, slot};

// L as the column etas factorising produced, with the links that let a sparse right-hand side
// find the etas it reaches and the search that follows them. The links always describe the etas:
// only a rebuild writes either.
#[derive(Debug, PartialEq)]
pub(crate) struct Lower {
    rows: u32,
    etas: eta::Etas,
    links: Links,
    reach: reach::Reach,
}

impl Lower {
    pub(crate) fn new() -> Lower {
        Lower {
            rows: 0,
            etas: eta::Etas::new(),
            links: Links::new(),
            reach: reach::Reach::new(),
        }
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.etas.nonzeros()
    }

    // Empties L, lets `fill` write its etas, and links them. A fill that fails leaves L empty.
    pub(crate) fn rebuild<T>(
        &mut self,
        rows: u32,
        fill: impl FnOnce(&mut eta::Etas) -> Result<T, session::InvariantError>,
    ) -> Result<T, session::InvariantError> {
        self.etas.clear();
        let filled = fill(&mut self.etas);
        if filled.is_err() {
            self.etas.clear();
        }

        self.rows = rows;
        self.links.build(&self.etas, rows)?;
        self.reach.reset(rows);
        filled
    }

    pub(crate) fn clear(&mut self) -> Result<(), session::InvariantError> {
        self.etas.clear();
        self.rows = 0;
        self.links.build(&self.etas, 0)?;
        self.reach.reset(0);
        Ok(())
    }

    // The search starts afresh, as after `rebuild`.
    pub(crate) fn rewind(&mut self) {
        self.reach.rewind();
    }

    pub(crate) fn ftran(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut reach::Queue,
    ) -> Result<u64, session::InvariantError> {
        match route {
            route::Route::Reach => {}
            route::Route::Walk if x.tracking() == scattered::Index::Exact => {
                return self.ftran_walked(x, queue);
            }
            route::Route::Walk | route::Route::Sweep(_) => {
                return self.etas.ftran_column(x, route.mode());
            }
        }

        let missing = session::InvariantError { at: "lower::ftran" };
        let by_pivot = self.links.by_pivot_slice();
        let mut searched: u64 = 0;
        {
            let (marks, generation, bfs, found) = self.reach.explore_parts_mut();
            for &row in x.keys_slice() {
                let mark = marks.get_mut(row.slot()).ok_or(missing)?;
                if *mark != generation {
                    *mark = generation;
                    if let Some(&eta_slot) = by_pivot.get(row.slot())
                        && eta_slot != Links::NONE
                    {
                        bfs.push(slot::Row::from_slot(eta_slot));
                        found.push(eta_slot);
                    } else {
                        searched = searched.saturating_add(1);
                    }
                }
            }
            let mut head = 0_usize;
            while let Some(&eta_key) = bfs.get(head) {
                head += 1;
                let eta = slot::Eta::from_slot(u32::try_from(eta_key.slot()).unwrap_or(u32::MAX));
                let rows = self.etas.eta_rows(eta).unwrap_or_default();
                searched = searched.saturating_add(1 + rows.len() as u64);
                for &succ in rows {
                    let mark = marks.get_mut(succ.slot()).ok_or(missing)?;
                    if *mark != generation {
                        *mark = generation;
                        if let Some(&next_slot) = by_pivot.get(succ.slot())
                            && next_slot != Links::NONE
                        {
                            bfs.push(slot::Row::from_slot(next_slot));
                            found.push(next_slot);
                        } else {
                            searched = searched.saturating_add(1);
                        }
                    }
                }
            }
            bfs.clear();
        }
        self.reach
            .sort(reach::Direction::Forward, self.etas.count())?;

        let reached = self.reach.places().map(slot::Eta::from_slot);
        let applied = self.etas.ftran_column_at(reached, x, route.mode())?;
        Ok(searched + applied)
    }

    // L x = y oldest eta first, taking only the etas whose pivot row enters the pattern as the
    // pattern grows. Every other eta has x[pivot] == +0.0, which the sweep skips, so the walk
    // gives the sweep's exact bits. An eta's entries lie strictly in rows not yet pivoted when it
    // was created, so any eta they pivot has a strictly larger slot and lands beyond the last
    // slot popped from the forward queue.
    fn ftran_walked(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        queue: &mut reach::Queue,
    ) -> Result<u64, session::InvariantError> {
        let count = self.etas.count();
        if count == 0 {
            return Ok(0);
        }
        let words = reach::Queue::words(count);
        if (x.count() as u64).saturating_add(words) >= u64::from(count) / 2 {
            return self.etas.ftran_column(x, scattered::Mode::Sparse);
        }
        let missing = session::InvariantError {
            at: "lower::ftran_walked",
        };
        queue.open(count, reach::Direction::Forward);
        let mut touched = x.count() as u64;
        if queue.is_flat() {
            for &row in x.keys_slice() {
                if let Some(eta) = self.links.pivoted(row) {
                    let slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                    queue.insert_forward_flat(slot)?;
                }
            }
            let (x_values, x_member, x_index) = x.sparse_parts_mut();
            while let Some(slot) = queue.pop_forward_flat() {
                let eta = slot::Eta::from_slot(slot);
                let (pivot, rows, multipliers) = self.etas.eta_slices(eta).ok_or(missing)?;
                let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                touched += 1;
                if value == 0.0 {
                    continue;
                }
                let neg_value = -value;
                touched += rows.len() as u64;
                for (&row, &multiplier) in rows.iter().zip(multipliers) {
                    let row_slot = row.slot();
                    if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                        x_index.push(row);
                        if let Some(next) = self.links.pivoted(row) {
                            let next_slot = u32::try_from(next.slot()).map_err(|_| missing)?;
                            queue.insert_forward_flat(next_slot)?;
                        }
                    }
                    if let Some(dst) = x_values.get_mut(row_slot) {
                        *dst += multiplier * neg_value;
                    }
                }
            }
        } else {
            for &row in x.keys_slice() {
                if let Some(eta) = self.links.pivoted(row) {
                    let slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                    queue.insert_forward(slot)?;
                }
            }
            let (x_values, x_member, x_index) = x.sparse_parts_mut();
            while let Some(slot) = queue.pop_forward() {
                let eta = slot::Eta::from_slot(slot);
                let (pivot, rows, multipliers) = self.etas.eta_slices(eta).ok_or(missing)?;
                let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                touched += 1;
                if value == 0.0 {
                    continue;
                }
                let neg_value = -value;
                touched += rows.len() as u64;
                for (&row, &multiplier) in rows.iter().zip(multipliers) {
                    let row_slot = row.slot();
                    if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                        x_index.push(row);
                        if let Some(next) = self.links.pivoted(row) {
                            let next_slot = u32::try_from(next.slot()).map_err(|_| missing)?;
                            queue.insert_forward(next_slot)?;
                        }
                    }
                    if let Some(dst) = x_values.get_mut(row_slot) {
                        *dst += multiplier * neg_value;
                    }
                }
            }
        }
        Ok(touched + queue.close())
    }

    // A walk through L reads links incrementally against the full sweep budget before falling
    // back smoothly to sweeping remaining etas.
    pub(crate) fn btran(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut reach::Queue,
    ) -> Result<u64, session::InvariantError> {
        match route {
            route::Route::Reach => {}
            route::Route::Walk if x.tracking() != scattered::Index::Lost => {
                return self.btran_walked(x, queue);
            }
            route::Route::Walk | route::Route::Sweep(_) => {
                return self.etas.btran_column(x, route.mode());
            }
        }

        let missing = session::InvariantError { at: "lower::btran" };
        let by_pivot = self.links.by_pivot_slice();
        let mut searched: u64 = 0;
        {
            let (marks, generation, bfs, found) = self.reach.explore_parts_mut();
            for &row in x.keys_slice() {
                let mark = marks.get_mut(row.slot()).ok_or(missing)?;
                if *mark != generation {
                    *mark = generation;
                    bfs.push(row);
                    if let Some(&eta_slot) = by_pivot.get(row.slot())
                        && eta_slot != Links::NONE
                    {
                        found.push(eta_slot);
                    }
                }
            }
            let mut head = 0_usize;
            while let Some(&row) = bfs.get(head) {
                head += 1;
                let Some(containing) = self.links.containing(row) else {
                    bfs.clear();
                    return Err(missing);
                };
                searched = searched.saturating_add(1 + containing.len() as u64);
                for &(eta, pivot) in containing {
                    let mark = marks.get_mut(pivot.slot()).ok_or(missing)?;
                    if *mark != generation {
                        *mark = generation;
                        bfs.push(pivot);
                        found.push(Lower::place(eta));
                    }
                }
            }
            bfs.clear();
        }
        self.reach
            .sort(reach::Direction::Backward, self.etas.count())?;

        let reached = self.reach.places().map(slot::Eta::from_slot);
        let applied = self.etas.btran_column_at(reached, x, route.mode())?;
        Ok(searched + applied)
    }

    // Lᵀ x = y newest eta first, taking only the etas with an entry in a row the pattern holds,
    // found through the links as the pattern grows. Every other eta's dot product is a sum of
    // zeros, +0.0, which the sweep skips, so the walk gives the sweep's bits. An eta writes only
    // to its pivot row, whose other etas are all older, so each lands beyond the last one taken.
    // Link accounting and enqueuing run in a single fused pass over `x.keys()`, falling back
    // cleanly to partial/full column sweep whenever accumulated link work reaches the sweep
    // work budget.
    fn btran_walked(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        queue: &mut reach::Queue,
    ) -> Result<u64, session::InvariantError> {
        if self.etas.count() == 0 || x.count() == 0 {
            return Ok(0);
        }
        let swept = u64::from(self.etas.count()) + self.etas.nonzeros() as u64;
        let missing = session::InvariantError {
            at: "lower::btran_walked",
        };

        queue.open(self.etas.count(), reach::Direction::Backward);
        let mut touched = x.count() as u64;
        let mut links: u64 = 0;
        let mut overflow_init = false;
        let init_budget = swept / 4;
        for row in x.keys() {
            let containing = self.links.containing(row).ok_or(missing)?;
            let more = containing.len() as u64;
            if links.saturating_add(more) > init_budget {
                overflow_init = true;
                break;
            }
            links = links.saturating_add(more);
            for &(eta, _) in containing {
                let slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                queue.insert_backward(slot)?;
            }
        }
        if overflow_init {
            let closed = queue.close();
            return Ok(touched
                + links
                + closed
                + self.etas.btran_column(x, scattered::Mode::Sparse)?);
        }
        let mut overflow_slot = None;
        {
            let (x_values, x_member, x_index) = x.sparse_parts_mut();
            if queue.is_flat() {
                while let Some(slot) = queue.pop_backward_flat() {
                    let (pivot, rows, multipliers) = self
                        .etas
                        .eta_slices(slot::Eta::from_slot(slot))
                        .ok_or(missing)?;
                    let mut sum = 0.0;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        if let Some(&v) = x_values.get(row.slot()) {
                            sum += multiplier * v;
                        }
                    }
                    touched += 1 + rows.len() as u64;
                    if sum == 0.0 {
                        continue;
                    }
                    let pivot_slot = pivot.slot();
                    let added = x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX));
                    if added {
                        x_index.push(pivot);
                    }
                    *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                    if !added {
                        continue;
                    }
                    let containing = self.links.containing(pivot).ok_or(missing)?;
                    let more = containing.len() as u64;
                    if links.saturating_add(more) > swept {
                        overflow_slot = Some(slot);
                        break;
                    }
                    links = links.saturating_add(more);
                    for &(eta, _) in containing {
                        let eta_slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                        queue.insert_backward_flat(eta_slot)?;
                    }
                }
            } else {
                while let Some(slot) = queue.pop_backward() {
                    let (pivot, rows, multipliers) = self
                        .etas
                        .eta_slices(slot::Eta::from_slot(slot))
                        .ok_or(missing)?;
                    let mut sum = 0.0;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        if let Some(&v) = x_values.get(row.slot()) {
                            sum += multiplier * v;
                        }
                    }
                    touched += 1 + rows.len() as u64;
                    if sum == 0.0 {
                        continue;
                    }
                    let pivot_slot = pivot.slot();
                    let added = x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX));
                    if added {
                        x_index.push(pivot);
                    }
                    *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                    if !added {
                        continue;
                    }
                    let containing = self.links.containing(pivot).ok_or(missing)?;
                    let more = containing.len() as u64;
                    if links.saturating_add(more) > swept {
                        overflow_slot = Some(slot);
                        break;
                    }
                    links = links.saturating_add(more);
                    for &(eta, _) in containing {
                        let eta_slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                        queue.insert_backward(eta_slot)?;
                    }
                }
            }
        }
        if let Some(slot) = overflow_slot {
            let rest = (0..slot).rev().map(slot::Eta::from_slot);
            touched += self
                .etas
                .btran_column_at(rest, x, scattered::Mode::Sparse)?;
            return Ok(touched + links + queue.close());
        }
        Ok(touched + links + queue.close())
    }

    // An eta's place in L's order is its slot; a row that pivots no eta has none, and the
    // solve applies nothing for it.
    fn place(eta: slot::Eta) -> u32 {
        u32::try_from(eta.slot()).unwrap_or(u32::MAX)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Lower {
    fn clone(&self) -> Lower {
        Lower {
            rows: self.rows,
            etas: self.etas.clone(),
            links: self.links.clone(),
            reach: self.reach.clone(),
        }
    }

    fn clone_from(&mut self, source: &Lower) {
        self.rows = source.rows;
        self.etas.clone_from(&source.etas);
        self.links.clone_from(&source.links);
        self.reach.clone_from(&source.reach);
    }
}

// L's column etas looked up both ways, which a solve needs to find what a sparse right-hand
// side reaches: the eta each row pivots, and the etas each row has an entry in.
#[derive(Debug, PartialEq, Eq)]
struct Links {
    by_pivot: index::Vec<slot::Row, u32>,
    start: Vec<u32>,
    entries: Vec<(slot::Eta, slot::Row)>,
    cursor: Vec<u32>,
}

impl Links {
    const NONE: u32 = u32::MAX;

    fn new() -> Links {
        Links {
            by_pivot: index::Vec::new(),
            start: vec![0],
            entries: Vec::new(),
            cursor: Vec::new(),
        }
    }

    fn build(&mut self, lower: &eta::Etas, rows: u32) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "links::build" };

        self.by_pivot.fill(rows, Links::NONE);
        self.cursor.clear();
        self.cursor.resize(rows as usize + 1, 0);
        for eta in lower.all() {
            let (pivot, entries) = lower.eta(eta).ok_or(missing)?;
            *self.by_pivot.get_mut(pivot).ok_or(missing)? =
                u32::try_from(eta.slot()).map_err(|_| missing)?;
            for (row, _) in entries {
                *self.cursor.get_mut(row.slot() + 1).ok_or(missing)? += 1;
            }
        }

        let mut total = 0;
        for count in &mut self.cursor {
            total += *count;
            *count = total;
        }
        self.start.clone_from(&self.cursor);
        self.entries.clear();
        self.entries.resize(
            total as usize,
            (slot::Eta::from_slot(0), slot::Row::from_slot(0)),
        );
        for eta in lower.all() {
            let (pivot, entries) = lower.eta(eta).ok_or(missing)?;
            for (row, _) in entries {
                let next = self.cursor.get_mut(row.slot()).ok_or(missing)?;
                *self.entries.get_mut(*next as usize).ok_or(missing)? = (eta, pivot);
                *next += 1;
            }
        }
        self.cursor.clear();
        Ok(())
    }

    // The eta whose pivot is the row, if it has one.
    #[inline]
    fn pivoted(&self, row: slot::Row) -> Option<slot::Eta> {
        let slot = *self.by_pivot.get(row)?;
        (slot != Links::NONE).then(|| slot::Eta::from_slot(slot))
    }

    #[inline]
    fn by_pivot_slice(&self) -> &[u32] {
        self.by_pivot.values()
    }

    // The `(eta, pivot_row)` pairs with an entry in the row, in creation order.
    #[inline]
    fn containing(&self, row: slot::Row) -> Option<&[(slot::Eta, slot::Row)]> {
        let begin = *self.start.get(row.slot())? as usize;
        let end = *self.start.get(row.slot() + 1)? as usize;

        self.entries.get(begin..end)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Links {
    fn clone(&self) -> Links {
        Links {
            by_pivot: self.by_pivot.clone(),
            start: self.start.clone(),
            entries: self.entries.clone(),
            cursor: Vec::new(),
        }
    }

    fn clone_from(&mut self, source: &Links) {
        self.by_pivot.clone_from(&source.by_pivot);
        self.start.clone_from(&source.start);
        self.entries.clone_from(&source.entries);
        self.cursor.clear();
    }
}

#[cfg(test)]
mod tests {
    use crate::factor::{lower as factor_lower, route};
    use crate::index::Key as _;
    use crate::slot;
    use crate::sparse::scattered;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, bound: u32) -> u32 {
            u32::try_from(self.next() % u64::from(bound.max(1))).unwrap()
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    // Column etas over `rows` rows pivoted in a shuffled order, each with entries only in rows not
    // yet pivoted, as factorising writes them; a few rows stay unpivoted.
    fn lower(rng: &mut Rng, rows: u32, entries: u32) -> factor_lower::Lower {
        let mut order: Vec<u32> = (0..rows).collect();
        for at in (1..order.len()).rev() {
            order.swap(at, rng.below(u32::try_from(at + 1).unwrap()) as usize);
        }
        let mut lower = factor_lower::Lower::new();
        lower
            .rebuild(rows, |etas| {
                for (at, &pivot) in order.iter().enumerate().take(rows as usize - 3) {
                    let later = order.get(at + 1..).unwrap();
                    for _ in 0..rng.below(entries) {
                        let row = *later.get(rng.below(later.len() as u32) as usize).unwrap();
                        etas.push(slot::Row::from_slot(row), rng.unit());
                    }
                    etas.finish(slot::Row::from_slot(pivot))?;
                }
                Ok(())
            })
            .unwrap();
        lower
    }

    fn solve(
        lower: &mut factor_lower::Lower,
        rhs: &[(u32, f64)],
        rows: u32,
        route: route::Route,
    ) -> (Vec<u64>, Vec<u32>, u64) {
        let mut x = scattered::Scattered::new(rows);
        for &(row, value) in rhs {
            x.add(slot::Row::from_slot(row), value, scattered::Mode::Sparse)
                .unwrap();
        }
        let mut queue = route::Queue::new();
        let touched = lower.btran(&mut x, route, &mut queue).unwrap();
        assert_eq!(queue, route::Queue::new());

        let values = (0..rows)
            .map(|row| x.value(slot::Row::from_slot(row)).unwrap().to_bits())
            .collect();
        let mut pattern: Vec<u32> = x
            .keys()
            .map(|row| u32::try_from(row.slot()).unwrap())
            .collect();
        pattern.sort_unstable();
        (values, pattern, touched)
    }

    // The walk applies only the etas the pattern reaches, newest first, and gives the bits and the
    // pattern of the sweep over every eta and of the reached route, while reading less than the sweep
    // on a sparse right-hand side. Entries of opposite sign that cancel exactly leave rows in the
    // pattern whose value is zero, which the walk follows as the sweep reads them.
    #[test]
    fn walking_l_gives_the_sweeps_bits_and_reads_less() {
        let mut rng = Rng(5);
        let (mut walked, mut swept) = (0, 0);
        for (rows, entries) in [(40, 3), (300, 4), (300, 12)] {
            let mut lower = lower(&mut rng, rows, entries);
            for case in 0..60 {
                let mut rhs: Vec<(u32, f64)> = (0..=rng.below(4))
                    .map(|_| (rng.below(rows), rng.unit()))
                    .collect();
                if case % 5 == 0 {
                    let (row, value) = *rhs.first().unwrap();
                    rhs.push((row, -value));
                }

                let sweep = solve(
                    &mut lower,
                    &rhs,
                    rows,
                    route::Route::Sweep(scattered::Mode::Sparse),
                );
                let walk = solve(&mut lower, &rhs, rows, route::Route::Walk);
                let reach = solve(&mut lower, &rhs, rows, route::Route::Reach);
                assert_eq!((&walk.0, &walk.1), (&sweep.0, &sweep.1), "{rows} {case}");
                assert_eq!((&reach.0, &reach.1), (&sweep.0, &sweep.1), "{rows} {case}");
                walked += walk.2;
                swept += sweep.2;
            }
        }
        assert!(walked < swept, "{walked} against {swept}");
    }

    fn solve_ftran(
        lower: &mut factor_lower::Lower,
        rhs: &[(u32, f64)],
        rows: u32,
        route: route::Route,
    ) -> (Vec<u64>, Vec<u32>, u64) {
        let mut x = scattered::Scattered::new(rows);
        for &(row, value) in rhs {
            x.add(slot::Row::from_slot(row), value, scattered::Mode::Sparse)
                .unwrap();
        }
        let mut queue = route::Queue::new();
        let touched = lower.ftran(&mut x, route, &mut queue).unwrap();
        assert_eq!(queue, route::Queue::new());

        let values = (0..rows)
            .map(|row| x.value(slot::Row::from_slot(row)).unwrap().to_bits())
            .collect();
        let mut pattern: Vec<u32> = x
            .keys()
            .map(|row| u32::try_from(row.slot()).unwrap())
            .collect();
        pattern.sort_unstable();
        (values, pattern, touched)
    }

    // Forward walk through L visits only etas whose pivot row enters the pattern, giving the exact
    // bits and pattern of the sweep and reach routes while reading less on sparse inputs.
    #[test]
    fn walking_l_ftran_gives_the_sweeps_bits_and_reads_less() {
        let mut rng = Rng(11);
        let (mut walked, mut swept) = (0, 0);
        for (rows, entries) in [(40, 3), (300, 4), (300, 12)] {
            let mut lower = lower(&mut rng, rows, entries);
            for case in 0..60 {
                let mut rhs: Vec<(u32, f64)> = (0..=rng.below(4))
                    .map(|_| (rng.below(rows), rng.unit()))
                    .collect();
                if case % 5 == 0 {
                    let (row, value) = *rhs.first().unwrap();
                    rhs.push((row, -value));
                }

                let sweep = solve_ftran(
                    &mut lower,
                    &rhs,
                    rows,
                    route::Route::Sweep(scattered::Mode::Sparse),
                );
                let walk = solve_ftran(&mut lower, &rhs, rows, route::Route::Walk);
                let reach = solve_ftran(&mut lower, &rhs, rows, route::Route::Reach);
                assert_eq!((&walk.0, &walk.1), (&sweep.0, &sweep.1), "{rows} {case}");
                assert_eq!((&reach.0, &reach.1), (&sweep.0, &sweep.1), "{rows} {case}");
                walked += walk.2;
                swept += sweep.2;
            }
        }
        assert!(walked < swept, "{walked} against {swept}");
    }
}
