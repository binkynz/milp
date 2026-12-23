//! L etas linked for hypersparse solves.
//!
//! Links rebuilt with L, ordered forward and backward passes over the etas a sparse right-hand side reaches, bit-identical to a sweep, and guarded walks (`Route::Walk`) that stop where a sweep would read less.
//!
//! # References
//!
//! - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
//! - John R. Gilbert, Tim Peierls (1988). Sparse partial pivoting in time proportional to arithmetic operations. SIAM Journal on Scientific and Statistical Computing 9(5):862-874.

use milp_core::index::{self, Key as _};

use crate::factor::eta;
use crate::factor::route::{self, queue};
use crate::sparse::scattered;
use crate::{session, slot};

// L as the column etas factorising produced, with the links that let a sparse right-hand side
// find the etas it reaches. The links always describe the etas: only a rebuild writes either.
#[derive(Debug, PartialEq)]
pub(crate) struct Lower {
    rows: u32,
    etas: eta::Etas,
    links: Links,
}

impl Lower {
    pub(crate) fn new() -> Lower {
        Lower {
            rows: 0,
            etas: eta::Etas::new(),
            links: Links::new(),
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
        filled
    }

    pub(crate) fn clear(&mut self) -> Result<(), session::InvariantError> {
        self.etas.clear();
        self.rows = 0;
        self.links.build(&self.etas, 0)?;
        Ok(())
    }

    pub(crate) fn ftran(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut queue::Queue,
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
        let places = self.links.places;
        if queue::Queue::is_deep(places) {
            queue.pass(places, |pass| self.ftran_pass::<true, false>(x, pass))
        } else {
            queue.pass(places, |pass| self.ftran_pass::<false, false>(x, pass))
        }
        .ok_or(missing)
    }

    // The pass over the etas `x` reaches, oldest first. A walk counts the etas it takes and the
    // entries it applies; otherwise every row led to is counted too, whether or not a zero leads
    // there, as a search ahead of the solve would.
    #[inline]
    fn ftran_pass<const DEEP: bool, const WALK: bool>(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mut pass: queue::Pass<'_, true, DEEP>,
    ) -> Option<u64> {
        let etas = self.links.etas;
        let places = self.links.place.values();
        let (values, member, listed) = x.sparse_parts_mut();
        for &row in listed.iter() {
            let place = *places.get(row.slot())?;
            if !WALK || place < etas {
                pass.seed(place)?;
            }
        }
        let mut touched = 0_u64;
        while let Some(place) = pass.take() {
            if !WALK && place >= etas {
                touched += 1 + pass.take_rest();
                break;
            }
            let (pivot, rows, multipliers) = self.etas.eta_slices(slot::Eta::from_slot(place))?;
            touched += if WALK { 1 } else { 2 + rows.len() as u64 };
            let value = *values.get(pivot.slot())?;
            if value == 0.0 {
                if !WALK {
                    for &row in rows {
                        pass.mark(*places.get(row.slot())?)?;
                    }
                }
                continue;
            }
            touched += rows.len() as u64;
            let scale = -value;
            for (&row, &multiplier) in rows.iter().zip(multipliers) {
                let target = values.get_mut(row.slot())?;
                // A nonzero slot is already a member, and a member was marked when it became one.
                if *target == 0.0 && member.insert(u32::try_from(row.slot()).ok()?) {
                    listed.push(row);
                    let place = *places.get(row.slot())?;
                    if !WALK || place < etas {
                        pass.mark(place)?;
                    }
                }
                *target += multiplier * scale;
            }
        }
        pass.is_ordered().then_some(touched)
    }

    // L x = y oldest eta first, taking only the etas whose pivot row enters the pattern as the
    // pattern grows. Every other eta has x[pivot] == +0.0, which the sweep skips, so the walk
    // gives the sweep's exact bits. An eta's entries lie strictly in rows not yet pivoted when it
    // was created, so any eta they pivot has a strictly larger slot and lands beyond the last
    // slot popped from the forward queue.
    fn ftran_walked(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        queue: &mut queue::Queue,
    ) -> Result<u64, session::InvariantError> {
        let count = self.links.etas;
        if count == 0 {
            return Ok(0);
        }
        let words = queue::Queue::words(count);
        if (x.count() as u64).saturating_add(words) >= u64::from(count) / 2 {
            return self.etas.ftran_column(x, scattered::Mode::Sparse);
        }
        let touched = x.count() as u64;
        let walked = if queue::Queue::is_deep(count) {
            queue.pass(count, |pass| self.ftran_pass::<true, true>(x, pass))
        } else {
            queue.pass(count, |pass| self.ftran_pass::<false, true>(x, pass))
        }
        .ok_or(session::InvariantError {
            at: "lower::ftran_walked",
        })?;
        Ok(touched + walked + words)
    }

    // A walk through L reads links incrementally against the full sweep budget before falling
    // back smoothly to sweeping remaining etas.
    pub(crate) fn btran(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        route: route::Route,
        queue: &mut queue::Queue,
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
        let etas = self.links.etas;
        if queue::Queue::is_deep(etas) {
            queue.pass(etas, |pass| self.btran_pass::<true>(x, pass))
        } else {
            queue.pass(etas, |pass| self.btran_pass::<false>(x, pass))
        }
        .ok_or(missing)
    }

    // The pass over the etas with an entry in a row `x` reaches, newest first, counted like the
    // FTRAN's. A row leads to the etas it has an entry in, all older than the one it pivots.
    #[inline]
    fn btran_pass<const DEEP: bool>(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mut pass: queue::Pass<'_, false, DEEP>,
    ) -> Option<u64> {
        let places = self.links.place.values();
        let (values, member, listed) = x.sparse_parts_mut();
        let mut touched = 0_u64;
        for &row in listed.iter() {
            let place = *places.get(row.slot())?;
            if place < self.links.etas {
                pass.seed(place)?;
                continue;
            }
            let containing = self.links.containing(row)?;
            touched += 1 + containing.len() as u64;
            for &eta in containing {
                pass.seed(u32::try_from(eta.slot()).ok()?)?;
            }
        }
        while let Some(place) = pass.take() {
            let (pivot, rows, multipliers) = self.etas.eta_slices(slot::Eta::from_slot(place))?;
            let containing = self.links.containing(pivot)?;
            touched += 2 + (containing.len() + rows.len()) as u64;
            for &eta in containing {
                pass.mark(u32::try_from(eta.slot()).ok()?)?;
            }
            let sum = eta::dot_rows(rows, multipliers, values);
            if sum != 0.0 {
                if member.insert(u32::try_from(pivot.slot()).ok()?) {
                    listed.push(pivot);
                }
                *values.get_mut(pivot.slot())? += -sum;
            }
        }
        pass.is_ordered().then_some(touched)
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
        queue: &mut queue::Queue,
    ) -> Result<u64, session::InvariantError> {
        let count = self.links.etas;
        if count == 0 || x.count() == 0 {
            return Ok(0);
        }
        let touched = x.count() as u64 + queue::Queue::words(count);
        let walked = if queue::Queue::is_deep(count) {
            queue.pass(count, |pass| self.btran_walk_pass::<true>(x, pass))
        } else {
            queue.pass(count, |pass| self.btran_walk_pass::<false>(x, pass))
        }
        .ok_or(session::InvariantError {
            at: "lower::btran_walked",
        })?;
        let swept = match walked.sweep_from {
            None => 0,
            Some(end) if end == count => self.etas.btran_column(x, scattered::Mode::Sparse)?,
            Some(end) => {
                let rest = (0..end).rev().map(slot::Eta::from_slot);
                self.etas
                    .btran_column_at(rest, x, scattered::Mode::Sparse)?
            }
        };
        Ok(touched + walked.touched + swept)
    }

    #[inline]
    fn btran_walk_pass<const DEEP: bool>(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mut pass: queue::Pass<'_, false, DEEP>,
    ) -> Option<Walked> {
        let budget = u64::from(self.links.etas) + self.etas.nonzeros() as u64;
        let (values, member, listed) = x.sparse_parts_mut();
        let mut touched = 0_u64;
        let mut links = 0_u64;
        for &row in listed.iter() {
            let containing = self.links.containing(row)?;
            let more = links.saturating_add(containing.len() as u64);
            if more > budget / 4 {
                pass.take_rest();
                return Some(Walked {
                    touched: links,
                    sweep_from: Some(self.links.etas),
                });
            }
            links = more;
            for &eta in containing {
                pass.seed(u32::try_from(eta.slot()).ok()?)?;
            }
        }
        while let Some(place) = pass.take() {
            let (pivot, rows, multipliers) = self.etas.eta_slices(slot::Eta::from_slot(place))?;
            let sum = eta::dot_rows(rows, multipliers, values);
            touched += 1 + rows.len() as u64;
            if sum == 0.0 {
                continue;
            }
            let added = member.insert(u32::try_from(pivot.slot()).ok()?);
            *values.get_mut(pivot.slot())? += -sum;
            if !added {
                continue;
            }
            listed.push(pivot);
            let containing = self.links.containing(pivot)?;
            let more = links.saturating_add(containing.len() as u64);
            if more > budget {
                pass.take_rest();
                return Some(Walked {
                    touched: touched + links,
                    sweep_from: Some(place),
                });
            }
            links = more;
            for &eta in containing {
                pass.mark(u32::try_from(eta.slot()).ok()?)?;
            }
        }
        pass.is_ordered().then_some(Walked {
            touched: touched + links,
            sweep_from: None,
        })
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Lower {
    fn clone(&self) -> Lower {
        Lower {
            rows: self.rows,
            etas: self.etas.clone(),
            links: self.links.clone(),
        }
    }

    fn clone_from(&mut self, source: &Lower) {
        self.rows = source.rows;
        self.etas.clone_from(&source.etas);
        self.links.clone_from(&source.links);
    }
}

// What a backward walk read, and the eta before which a sweep must take over, if it gave up.
struct Walked {
    touched: u64,
    sweep_from: Option<u32>,
}

// L's column etas looked up both ways, which a solve needs to find what a sparse right-hand
// side reaches: the eta each row pivots, and the etas each row has an entry in.
#[derive(Debug, PartialEq, Eq)]
struct Links {
    // The eta each row pivots; a row that pivots none has a place of its own past every eta's word,
    // so that a pass meets it last. `etas` tells the two apart and `places` counts both.
    place: index::Vec<slot::Row, u32>,
    etas: u32,
    places: u32,
    start: Vec<u32>,
    entries: Vec<slot::Eta>,
    cursor: Vec<u32>,
}

impl Links {
    const NONE: u32 = u32::MAX;

    fn new() -> Links {
        Links {
            place: index::Vec::new(),
            etas: 0,
            places: 0,
            start: vec![0],
            entries: Vec::new(),
            cursor: Vec::new(),
        }
    }

    fn build(&mut self, lower: &eta::Etas, rows: u32) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "links::build" };

        self.place.fill(rows, Links::NONE);
        self.cursor.clear();
        self.cursor.resize(rows as usize + 1, 0);
        for eta in lower.all() {
            let (pivot, entries) = lower.eta(eta).ok_or(missing)?;
            *self.place.get_mut(pivot).ok_or(missing)? =
                u32::try_from(eta.slot()).map_err(|_| missing)?;
            for (row, _) in entries {
                *self.cursor.get_mut(row.slot() + 1).ok_or(missing)? += 1;
            }
        }

        self.etas = lower.count();
        self.places = self
            .etas
            .checked_next_multiple_of(u64::BITS)
            .ok_or(missing)?;
        for place in self.place.values_mut() {
            if *place == Links::NONE {
                *place = self.places;
                self.places = self.places.checked_add(1).ok_or(missing)?;
            }
        }

        let mut total = 0;
        for count in &mut self.cursor {
            total += *count;
            *count = total;
        }
        self.start.clone_from(&self.cursor);
        self.entries.clear();
        self.entries.resize(total as usize, slot::Eta::from_slot(0));
        for eta in lower.all() {
            let (_, entries) = lower.eta(eta).ok_or(missing)?;
            for (row, _) in entries {
                let next = self.cursor.get_mut(row.slot()).ok_or(missing)?;
                *self.entries.get_mut(*next as usize).ok_or(missing)? = eta;
                *next += 1;
            }
        }
        self.cursor.clear();
        Ok(())
    }

    // The etas with an entry in the row, in creation order.
    #[inline]
    fn containing(&self, row: slot::Row) -> Option<&[slot::Eta]> {
        let begin = *self.start.get(row.slot())? as usize;
        let end = *self.start.get(row.slot() + 1)? as usize;

        self.entries.get(begin..end)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Links {
    fn clone(&self) -> Links {
        Links {
            place: self.place.clone(),
            etas: self.etas,
            places: self.places,
            start: self.start.clone(),
            entries: self.entries.clone(),
            cursor: Vec::new(),
        }
    }

    fn clone_from(&mut self, source: &Links) {
        self.place.clone_from(&source.place);
        self.etas = source.etas;
        self.places = source.places;
        self.start.clone_from(&source.start);
        self.entries.clone_from(&source.entries);
        self.cursor.clear();
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::factor::route::{self, queue};
    use crate::factor::{lower as factor_lower, tests};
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
        let mut queue = queue::Queue::new();
        let touched = lower.btran(&mut x, route, &mut queue).unwrap();
        assert_eq!(queue, queue::Queue::new());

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

    // L's etas as a plain search reads them: the rows each row's eta fills, and the rows whose etas
    // have an entry in each row.
    struct Leads {
        fills: Vec<Vec<u32>>,
        filled_by: Vec<Vec<u32>>,
    }

    impl Leads {
        fn new(lower: &factor_lower::Lower, rows: u32) -> Leads {
            let mut leads = Leads {
                fills: vec![Vec::new(); rows as usize],
                filled_by: vec![Vec::new(); rows as usize],
            };
            for eta in lower.etas.all() {
                let (pivot, filled, _) = lower.etas.eta_slices(eta).unwrap();
                for &row in filled {
                    leads
                        .fills
                        .get_mut(pivot.slot())
                        .unwrap()
                        .push(row.slot() as u32);
                    leads
                        .filled_by
                        .get_mut(row.slot())
                        .unwrap()
                        .push(pivot.slot() as u32);
                }
            }
            leads
        }

        fn reached(lines: &[Vec<u32>], rhs: &[(u32, f64)]) -> (u64, Vec<usize>) {
            let lead = |row: u32| lines.get(row as usize).unwrap().as_slice();
            let met = tests::reached(rhs.iter().map(|&(row, _)| row), lead);
            let searched = met.iter().map(|&row| 1 + lead(row).len() as u64).sum();
            (searched, met.into_iter().map(|row| row as usize).collect())
        }

        fn pivots(lower: &factor_lower::Lower, row: usize) -> bool {
            lower.links.place.values().get(row).unwrap() < &lower.links.etas
        }

        // What the reached route reads: the search, the value of each eta reached, and the entries
        // applied, which are the sweep's.
        fn ftran(&self, lower: &factor_lower::Lower, rhs: &[(u32, f64)], sweep: u64) -> u64 {
            let (searched, met) = Leads::reached(&self.fills, rhs);
            let etas = met.iter().filter(|&&row| Leads::pivots(lower, row)).count();
            searched + etas as u64 + sweep - u64::from(lower.etas.count())
        }

        // Transposed, each eta reached is read whole.
        fn btran(&self, lower: &factor_lower::Lower, rhs: &[(u32, f64)]) -> u64 {
            let (searched, met) = Leads::reached(&self.filled_by, rhs);
            let read = |row: usize| {
                Leads::pivots(lower, row).then(|| 1 + self.fills.get(row).unwrap().len() as u64)
            };
            searched + met.into_iter().filter_map(read).sum::<u64>()
        }
    }

    // Flat and deep factors, with fewer cases on the large one.
    const SHAPES: [(u32, u32, u32); 4] = [(40, 3, 60), (300, 4, 60), (300, 12, 60), (66_000, 4, 6)];

    // The walk applies only the etas the pattern reaches, newest first, and gives the bits and the
    // pattern of the sweep over every eta and of the reached route, while reading less than the sweep
    // on a sparse right-hand side. Entries of opposite sign that cancel exactly leave rows in the
    // pattern whose value is zero, which the walk follows as the sweep reads them.
    #[test]
    fn walking_l_gives_the_sweeps_bits_and_reads_less() {
        let mut rng = Rng(5);
        let (mut walked, mut swept) = (0, 0);
        for (rows, entries, cases) in SHAPES {
            let mut lower = lower(&mut rng, rows, entries);
            let leads = Leads::new(&lower, rows);
            for case in 0..cases {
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
                assert_eq!(reach.2, leads.btran(&lower, &rhs), "{rows} {case}");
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
        let mut queue = queue::Queue::new();
        let touched = lower.ftran(&mut x, route, &mut queue).unwrap();
        assert_eq!(queue, queue::Queue::new());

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
        for (rows, entries, cases) in SHAPES {
            let mut lower = lower(&mut rng, rows, entries);
            let leads = Leads::new(&lower, rows);
            for case in 0..cases {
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
                assert_eq!(reach.2, leads.ftran(&lower, &rhs, sweep.2), "{rows} {case}");
                walked += walk.2;
                swept += sweep.2;
            }
        }
        assert!(walked < swept, "{walked} against {swept}");
    }
}
