//! Ordered passes over the pivots a sparse right-hand side reaches, each found, taken in the
//! factor's order and applied in a single visit.
//!
//! # References
//!
//! - John R. Gilbert, Tim Peierls (1988). Sparse partial pivoting in time proportional to arithmetic operations. SIAM Journal on Scientific and Statistical Computing 9(5):862-874.

// The words passes mark their places in, one bit a place, and a summary bit for each word. All of
// them are zero between passes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Queue {
    words: Vec<u64>,
    summary: Vec<u64>,
}

impl Queue {
    // A pass keeps the summary once its words outgrow the first-level cache, at 65,536 places.
    const DEEP_WORDS: u32 = 1024;

    pub(crate) fn new() -> Queue {
        Queue::default()
    }

    // The words that hold `places` places.
    pub(crate) fn words(places: u32) -> u64 {
        u64::from(places.div_ceil(u64::BITS))
    }

    // Whether a pass over `places` places needs the summary.
    pub(crate) fn is_deep(places: u32) -> bool {
        places.div_ceil(u64::BITS) >= Queue::DEEP_WORDS
    }

    // Runs `solve` on a pass over `places` places. One that fails may leave places marked, so the
    // words are cleared behind it.
    #[inline]
    pub(crate) fn pass<const UP: bool, const DEEP: bool, T>(
        &mut self,
        places: u32,
        solve: impl FnOnce(Pass<'_, UP, DEEP>) -> Option<T>,
    ) -> Option<T> {
        let words = places.div_ceil(u64::BITS) as usize;
        if self.words.len() < words {
            self.words.resize(words, 0);
            self.summary.resize(words.div_ceil(64), 0);
        }
        let solved = solve(Pass::new(self.words.get_mut(..words)?, &mut self.summary));
        if solved.is_none() {
            self.words.fill(0);
            self.summary.fill(0);
        }
        debug_assert!(self.is_clear());
        solved
    }

    fn is_clear(&self) -> bool {
        self.words
            .iter()
            .chain(&self.summary)
            .all(|&word| word == 0)
    }
}

// The words' room is scratch, so queues that hold the same places are the same.
impl PartialEq for Queue {
    fn eq(&self, other: &Queue) -> bool {
        let held = |queue: &Queue| queue.words.iter().rposition(|&word| word != 0);
        let (ours, theirs) = (held(self), held(other));
        ours == theirs
            && ours.is_none_or(|last| self.words.get(..=last) == other.words.get(..=last))
    }
}

impl Eq for Queue {}

// Places of a factor taken in one direction, `UP` for lowest first, one bit each. A place may only
// be marked beyond the last one taken, which is where a triangular solve's writes land, so marking
// what each pivot leads to while solving finds and orders the reached set at once. `DEEP` keeps a
// summary bit for each word, which a pass over many places needs to skip the empty ones. The words
// are zero again once every place is taken.
pub(crate) struct Pass<'a, const UP: bool, const DEEP: bool> {
    words: &'a mut [u64],
    summary: &'a mut [u64],
    // The word under way, and the last one that may hold a place.
    at: usize,
    end: usize,
    last: u32,
    misplaced: bool,
}

impl<'a, const UP: bool, const DEEP: bool> Pass<'a, UP, DEEP> {
    fn new(words: &'a mut [u64], summary: &'a mut [u64]) -> Pass<'a, UP, DEEP> {
        Pass {
            words,
            summary,
            at: if UP { usize::MAX } else { 0 },
            end: if UP { 0 } else { usize::MAX },
            last: 0,
            misplaced: false,
        }
    }

    // Marks a place before any is taken. `None` outside the factor.
    #[inline]
    pub(crate) fn seed(&mut self, place: u32) -> Option<()> {
        let word = (place >> 6) as usize;
        self.at = if UP {
            self.at.min(word)
        } else {
            self.at.max(word)
        };
        self.set(place)
    }

    // Marks a place once the first was taken. `None` outside the factor.
    #[inline]
    pub(crate) fn mark(&mut self, place: u32) -> Option<()> {
        self.misplaced |= if UP {
            place <= self.last
        } else {
            place >= self.last
        };
        self.set(place)
    }

    // Marks a slice of places before any is taken in a downward pass. The caller must supply
    // `places` in non-decreasing slot order so `first` and `last` bound every element's word.
    #[inline]
    pub(crate) fn seed_sorted_asc(&mut self, places: &[u32]) -> Option<()> {
        let (Some(&first), Some(&last)) = (places.first(), places.last()) else {
            return Some(());
        };
        let first_word = (first >> 6) as usize;
        let last_word = (last >> 6) as usize;
        if UP || last_word >= self.words.len() {
            return None;
        }
        debug_assert!(places.windows(2).all(|w| w.first() <= w.last()));
        self.at = self.at.max(last_word);
        self.end = self.end.min(first_word);
        self.set_sorted_within(places, last_word)
    }

    // Marks a slice of places once the first was taken in a downward pass, hoisting the order
    // check and lower word bound out of the loop. The caller must supply `places` in
    // non-decreasing slot order so `last >= self.last` checks every element and `first` bounds
    // `self.end`.
    #[inline]
    pub(crate) fn mark_sorted_asc(&mut self, places: &[u32]) -> Option<()> {
        let (Some(&first), Some(&last)) = (places.first(), places.last()) else {
            return Some(());
        };
        let first_word = (first >> 6) as usize;
        let last_word = (last >> 6) as usize;
        if UP || last_word >= self.words.len() {
            return None;
        }
        debug_assert!(places.windows(2).all(|w| w.first() <= w.last()));
        self.misplaced |= last >= self.last;
        self.end = self.end.min(first_word);
        self.set_sorted_within(places, last_word)
    }

    #[inline]
    fn set_sorted_within(&mut self, places: &[u32], last_word: usize) -> Option<()> {
        let words = self.words.get_mut(..=last_word)?;
        for &place in places {
            let word = (place >> 6) as usize;
            *words.get_mut(word)? |= 1_u64 << (place & 63);
            if DEEP {
                *self.summary.get_mut(word >> 6)? |= 1_u64 << (word & 63);
            }
        }
        Some(())
    }

    #[inline]
    fn set(&mut self, place: u32) -> Option<()> {
        let word = (place >> 6) as usize;
        *self.words.get_mut(word)? |= 1_u64 << (place & 63);
        if DEEP {
            *self.summary.get_mut(word >> 6)? |= 1_u64 << (word & 63);
        }
        self.end = if UP {
            self.end.max(word)
        } else {
            self.end.min(word)
        };
        Some(())
    }

    // Takes the next place in order. None is taken after a misplaced mark, which on a cycle would
    // be met again without end.
    #[inline]
    pub(crate) fn take(&mut self) -> Option<u32> {
        if self.misplaced {
            return None;
        }
        loop {
            let word = self.words.get_mut(self.at)?;
            if *word != 0 {
                let bit = Self::first(*word);
                *word ^= 1_u64 << bit;
                self.last = u32::try_from(self.at).ok()? * u64::BITS + bit;
                return Some(self.last);
            }
            if DEEP {
                self.at = self.next_word()?;
            } else {
                if self.at == self.end {
                    return None;
                }
                self.at = Self::beyond(self.at)?;
            }
        }
    }

    // The next word the summary holds, past the emptied one under way.
    #[inline]
    fn next_word(&mut self) -> Option<usize> {
        let mut group = self.at >> 6;
        *self.summary.get_mut(group)? &= !(1_u64 << (self.at & 63));
        let last = self.end >> 6;
        loop {
            let words = *self.summary.get(group)?;
            if words != 0 {
                return Some((group << 6) + Self::first(words) as usize);
            }
            if group == last {
                return None;
            }
            group = Self::beyond(group)?;
        }
    }

    // The first bit set in the pass's direction.
    #[inline]
    fn first(bits: u64) -> u32 {
        if UP {
            bits.trailing_zeros()
        } else {
            63 - bits.leading_zeros()
        }
    }

    #[inline]
    fn beyond(at: usize) -> Option<usize> {
        if UP {
            at.checked_add(1)
        } else {
            at.checked_sub(1)
        }
    }

    // How many places are left, all taken at once.
    pub(crate) fn take_rest(&mut self) -> u64 {
        let mut left = 0;
        while let Some(word) = self.words.get_mut(self.at) {
            left += u64::from(std::mem::take(word).count_ones());
            let next = if DEEP {
                self.next_word()
            } else if self.at == self.end {
                None
            } else {
                Self::beyond(self.at)
            };
            match next {
                Some(next) => self.at = next,
                None => break,
            }
        }
        left
    }

    // Whether every place was marked beyond the last one taken.
    #[inline]
    pub(crate) fn is_ordered(&self) -> bool {
        !self.misplaced
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use crate::factor::route::queue;

    // Marks `seeds`, then takes every place, marking those `leads` gives for each one taken.
    fn taken<const UP: bool>(
        queue: &mut queue::Queue,
        places: u32,
        seeds: &[u32],
        leads: impl Fn(u32) -> Vec<u32>,
    ) -> Option<Vec<u32>> {
        fn run<const UP: bool, const DEEP: bool>(
            mut pass: queue::Pass<'_, UP, DEEP>,
            seeds: &[u32],
            leads: impl Fn(u32) -> Vec<u32>,
        ) -> Option<Vec<u32>> {
            for &seed in seeds {
                pass.seed(seed)?;
            }
            let mut taken = Vec::new();
            while let Some(place) = pass.take() {
                taken.push(place);
                for next in leads(place) {
                    pass.mark(next)?;
                }
            }
            pass.is_ordered().then_some(taken)
        }
        if queue::Queue::is_deep(places) {
            queue.pass(places, |pass| run::<UP, true>(pass, seeds, leads))
        } else {
            queue.pass(places, |pass| run::<UP, false>(pass, seeds, leads))
        }
    }

    // Room on both sides of a word, of the summary's threshold and of several summary words.
    const ROOMS: [u32; 8] = [1, 63, 64, 65, 300, 65_472, 65_536, 200_000];

    #[test]
    fn the_summary_starts_at_its_threshold() {
        assert!(!queue::Queue::is_deep(65_472));
        assert!(queue::Queue::is_deep(65_536));
        assert_eq!(queue::Queue::words(65_472), 1023);
        assert_eq!(queue::Queue::words(0), 0);
    }

    #[test]
    fn a_pass_with_nothing_marked_takes_nothing() {
        let mut queue = queue::Queue::new();
        for places in [0].into_iter().chain(ROOMS) {
            assert_eq!(
                taken::<true>(&mut queue, places, &[], |_| vec![]),
                Some(vec![])
            );
            assert_eq!(
                taken::<false>(&mut queue, places, &[], |_| vec![]),
                Some(vec![])
            );
        }
    }

    #[test]
    fn a_misplaced_or_outside_mark_fails_and_leaves_the_queue_clear() {
        let mut queue = queue::Queue::new();
        for places in [300_u32, 200_000] {
            let outside = places.next_multiple_of(64) + 64;
            for wrong in [70, 69, 3, outside] {
                let found = taken::<true>(&mut queue, places, &[70, 90, 250], |_| vec![wrong]);
                assert_eq!(found, None);
                assert_eq!(queue, queue::Queue::new());
            }
            for wrong in [250, 251, 299, outside] {
                let found = taken::<false>(&mut queue, places, &[70, 90, 250], |_| vec![wrong]);
                assert_eq!(found, None);
                assert_eq!(queue, queue::Queue::new());
            }
            assert_eq!(
                taken::<true>(&mut queue, places, &[outside], |_| vec![]),
                None
            );
            assert_eq!(
                taken::<true>(&mut queue, places, &[9, 2], |_| vec![]),
                Some(vec![2, 9])
            );
        }
    }

    #[test]
    fn queues_holding_the_same_places_are_equal_whatever_their_room() {
        let mut roomy = queue::Queue::new();
        assert_eq!(
            taken::<true>(&mut roomy, 200_000, &[5], |_| vec![]),
            Some(vec![5])
        );
        assert_eq!(roomy, queue::Queue::new());
        *roomy.words.get_mut(1).unwrap() = 4;
        assert_ne!(roomy, queue::Queue::new());
        let short = queue::Queue {
            words: vec![0, 4],
            summary: vec![],
        };
        assert_eq!(roomy, short);
    }

    proptest! {
            // Each place leads to up to two beyond it, some in its own word and some far away.
            #[test]
            fn a_pass_takes_what_is_marked_once_and_in_order(
                places in prop::sample::select(ROOMS.to_vec()),
                seeds in prop::collection::vec(any::<u32>(), 0..80),
                jumps in prop::collection::vec(1_u32..9_000, 1..8),
                stop in 0_usize..40,
            ) {
                let seeds: Vec<u32> = seeds.into_iter().map(|seed| seed % places).collect();
                let hops = |place: u32| {
                    let at = place as usize % jumps.len();
                    let jump = *jumps.get(at).unwrap();
    [jump, jump % 7 + 1].into_iter().filter(move |_| !place.is_multiple_of(3))
                };
                let up = |place: u32| -> Vec<u32> {
                    hops(place).map(|hop| place + hop).filter(|&to| to < places).collect()
                };
                let down = |place: u32| -> Vec<u32> {
                    hops(place).filter_map(|hop| place.checked_sub(hop)).collect()
                };
                let met = |leads: &dyn Fn(u32) -> Vec<u32>| {
                    let mut met = BTreeSet::new();
                    let mut waiting = seeds.clone();
                    while let Some(place) = waiting.pop() {
                        if met.insert(place) {
                            waiting.extend(leads(place));
                        }
                    }
                    met
                };

                let mut queue = queue::Queue::new();
                let forward: Vec<u32> = met(&up).into_iter().collect();
                prop_assert_eq!(taken::<true>(&mut queue, places, &seeds, up), Some(forward));
                let backward: Vec<u32> = met(&down).into_iter().rev().collect();
                prop_assert_eq!(taken::<false>(&mut queue, places, &seeds, down), Some(backward.clone()));

                let mut sorted_seeds = seeds.clone();
                sorted_seeds.sort_unstable();
                let sorted_down = |place: u32| -> Vec<u32> {
                    let mut next = down(place);
                    next.sort_unstable();
                    next
                };
                fn run_sorted<const DEEP: bool>(
                    mut pass: queue::Pass<'_, false, DEEP>,
                    seeds: &[u32],
                    leads: impl Fn(u32) -> Vec<u32>,
                ) -> Option<Vec<u32>> {
                    pass.seed_sorted_asc(seeds)?;
                    let mut taken = Vec::new();
                    while let Some(place) = pass.take() {
                        taken.push(place);
                        let next = leads(place);
                        pass.mark_sorted_asc(&next)?;
                    }
                    pass.is_ordered().then_some(taken)
                }
                let batched = if queue::Queue::is_deep(places) {
                    queue.pass(places, |pass| run_sorted::<true>(pass, &sorted_seeds, sorted_down))
                } else {
                    queue.pass(places, |pass| run_sorted::<false>(pass, &sorted_seeds, sorted_down))
                };
                prop_assert_eq!(batched, Some(backward));
                prop_assert_eq!(&queue, &queue::Queue::new());

                // Taking the rest at once counts what is left and leaves the words clear.
                let held: BTreeSet<u32> = seeds.iter().copied().collect();
                let left = held.len().saturating_sub(stop) as u64;
                let rest = if queue::Queue::is_deep(places) {
                    queue.pass(places, |pass| rest::<true>(pass, &seeds, stop))
                } else {
                    queue.pass(places, |pass| rest::<false>(pass, &seeds, stop))
                };
                prop_assert_eq!(rest, Some(left));
                prop_assert_eq!(&queue, &queue::Queue::new());
            }
        }

    fn rest<const DEEP: bool>(
        mut pass: queue::Pass<'_, false, DEEP>,
        seeds: &[u32],
        stop: usize,
    ) -> Option<u64> {
        for &seed in seeds {
            pass.seed(seed)?;
        }
        for _ in 0..stop {
            pass.take();
        }
        Some(pass.take_rest())
    }

    #[test]
    fn sorted_batch_mark_and_seed_match_scalar_for_shallow_and_deep() {
        fn run<const DEEP: bool>(
            mut pass: queue::Pass<'_, false, DEEP>,
            seeds: &[u32],
            batches: &[&[u32]],
        ) -> Option<Vec<u32>> {
            pass.seed_sorted_asc(seeds)?;
            let mut out = Vec::new();
            let mut it = batches.iter();
            while let Some(place) = pass.take() {
                out.push(place);
                if let Some(&batch) = it.next() {
                    pass.mark_sorted_asc(batch)?;
                }
            }
            pass.is_ordered().then_some(out)
        }
        let mut queue = queue::Queue::new();
        for places in [300_u32, 200_000] {
            let ok = if queue::Queue::is_deep(places) {
                queue.pass(places, |p| {
                    run::<true>(p, &[2, 2, 65, 250], &[&[10, 64, 64, 200], &[], &[1, 9]])
                })
            } else {
                queue.pass(places, |p| {
                    run::<false>(p, &[2, 2, 65, 250], &[&[10, 64, 64, 200], &[], &[1, 9]])
                })
            };
            assert_eq!(ok, Some(vec![250, 200, 65, 64, 10, 9, 2, 1]));
            assert_eq!(queue, queue::Queue::new());

            // Misplaced element in batch fails and leaves queue clear.
            let bad = if queue::Queue::is_deep(places) {
                queue.pass(places, |p| run::<true>(p, &[10, 50], &[&[5, 50]]))
            } else {
                queue.pass(places, |p| run::<false>(p, &[10, 50], &[&[5, 50]]))
            };
            assert_eq!(bad, None);
            assert_eq!(queue, queue::Queue::new());

            // Out-of-range element fails in both `seed_sorted_asc` and `mark_sorted_asc` and
            // leaves the queue clear.
            let oob = places.next_multiple_of(64) + 64;
            let fail = if queue::Queue::is_deep(places) {
                queue.pass(places, |mut p: queue::Pass<'_, false, true>| {
                    p.seed_sorted_asc(&[1, oob])
                })
            } else {
                queue.pass(places, |mut p: queue::Pass<'_, false, false>| {
                    p.seed_sorted_asc(&[1, oob])
                })
            };
            assert_eq!(fail, None);
            assert_eq!(queue, queue::Queue::new());

            let mark_fail = if queue::Queue::is_deep(places) {
                queue.pass(places, |mut p: queue::Pass<'_, false, true>| {
                    p.seed_sorted_asc(&[10, 50])?;
                    assert_eq!(p.take(), Some(50));
                    p.mark_sorted_asc(&[1, oob])
                })
            } else {
                queue.pass(places, |mut p: queue::Pass<'_, false, false>| {
                    p.seed_sorted_asc(&[10, 50])?;
                    assert_eq!(p.take(), Some(50));
                    p.mark_sorted_asc(&[1, oob])
                })
            };
            assert_eq!(mark_fail, None);
            assert_eq!(queue, queue::Queue::new());
        }
        // Upward pass rejects downward sorted helpers cleanly.
        let up_seed = queue.pass(128, |mut p: queue::Pass<'_, true, false>| {
            p.seed_sorted_asc(&[1, 2])
        });
        assert_eq!(up_seed, None);
        assert_eq!(queue, queue::Queue::new());
        let up_mark = queue.pass(128, |mut p: queue::Pass<'_, true, false>| {
            p.seed(1)?;
            assert_eq!(p.take(), Some(1));
            p.mark_sorted_asc(&[2, 3])
        });
        assert_eq!(up_mark, None);
        assert_eq!(queue, queue::Queue::new());
    }
}
