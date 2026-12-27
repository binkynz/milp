//! Objective terms ranked by spread, kept current by one bit flip per box change.

use std::cmp::Reverse;

use crate::kernel::propagation::activity;
use crate::kernel::{model, trail};

/// A term's `|coeff| * width`, ordered widest first (`None` is infinite).
pub(super) type Spread = Option<Reverse<i128>>;

/// Objective terms that are not fixed, readable widest first.
///
/// Terms are ranked by a cap on their spread, which box changes leave alone. A read visits the
/// open terms in rank order, takes each spread from its current box, and stops at the first cap
/// that is too narrow.
#[derive(Clone, Debug)]
pub(super) struct SpreadRanks {
    /// Spread cap and term index, sorted.
    ranked: Vec<(Spread, u32)>,
    rank_of: Vec<u32>,
    /// Bit per rank, set while the term's column is not fixed.
    open: Vec<u64>,
    len: usize,
}

impl SpreadRanks {
    pub(super) const fn empty() -> Self {
        Self {
            ranked: Vec::new(),
            rank_of: Vec::new(),
            open: Vec::new(),
            len: 0,
        }
    }

    /// Ranks `terms` by the wider of their model box and their current box.
    pub(super) fn build(
        model: &model::Model,
        terms: &[model::CsrTerm],
        boxes: &[trail::ColBox],
    ) -> Self {
        let ranked = terms
            .iter()
            .zip(0_u32..)
            .map(|(term, idx)| {
                let slot = term.column.slot();
                let of_model = model
                    .columns()
                    .get(slot)
                    .map(|&spec| spread(term.coeff, trail::ColBox::from_spec(spec)));
                let current = boxes.get(slot).map(|&cbox| spread(term.coeff, cbox));
                let cap = of_model.into_iter().chain(current).min();
                (cap.unwrap_or(None), idx)
            })
            .collect();
        let mut ranks = Self {
            ranked,
            ..Self::empty()
        };
        ranks.rerank(terms, boxes);
        ranks
    }

    /// Restores the rank order and rereads which terms are open.
    fn rerank(&mut self, terms: &[model::CsrTerm], boxes: &[trail::ColBox]) {
        self.ranked.sort_unstable();
        self.rank_of.clear();
        self.rank_of.resize(terms.len(), u32::MAX);
        self.open.clear();
        self.open.resize(terms.len().div_ceil(64), 0);
        self.len = 0;
        for (&(_, idx), rank) in self.ranked.iter().zip(0_u32..) {
            if let Some(cell) = self.rank_of.get_mut(as_index(idx)) {
                *cell = rank;
            }
        }
        for (idx, term) in terms.iter().enumerate() {
            if let Some(cbox) = boxes.get(term.column.slot()) {
                self.set_open(idx, cbox.fixed_value().is_none());
            }
        }
    }

    /// Number of terms whose column is not fixed.
    pub(super) const fn len(&self) -> usize {
        self.len
    }

    /// Follows the column of term `idx` to a tighter box.
    #[inline]
    pub(super) fn tighten(&mut self, idx: usize, cbox: trail::ColBox) {
        self.set_open(idx, cbox.fixed_value().is_none());
    }

    /// Follows the column of term `idx` to a box that is wider on some side, raising the term's
    /// cap when the box outgrows it.
    pub(super) fn widen(&mut self, idx: usize, terms: &[model::CsrTerm], boxes: &[trail::ColBox]) {
        let Some(term) = terms.get(idx) else {
            return;
        };
        let Some(&cbox) = boxes.get(term.column.slot()) else {
            return;
        };
        self.set_open(idx, cbox.fixed_value().is_none());
        let now = spread(term.coeff, cbox);
        let rank = self.rank_of.get(idx).copied().map_or(usize::MAX, as_index);
        if let Some((cap, _)) = self.ranked.get_mut(rank)
            && now < *cap
        {
            *cap = now;
            self.rerank(terms, boxes);
        }
    }

    #[inline]
    fn set_open(&mut self, idx: usize, open: bool) {
        let Some(rank) = self.rank_of.get(idx).copied().map(as_index) else {
            return;
        };
        let Some(word) = self.open.get_mut(rank / 64) else {
            return;
        };
        let mask = 1_u64 << (rank % 64);
        if (*word & mask != 0) == open {
            return;
        }
        *word ^= mask;
        self.len = if open {
            self.len.saturating_add(1)
        } else {
            self.len.saturating_sub(1)
        };
    }

    /// Open terms whose spread satisfies `wanted`, widest first and then by index. `wanted` must
    /// hold for every spread wider than one it accepts.
    pub(super) fn select(
        &self,
        terms: &[model::CsrTerm],
        boxes: &[trail::ColBox],
        wanted: impl Fn(Spread) -> bool,
    ) -> Vec<usize> {
        let mut found = Vec::new();
        'words: for (&word, ranked) in self.open.iter().zip(self.ranked.chunks(64)) {
            let mut left = word;
            while left != 0 {
                let Some(&(cap, idx)) = ranked.get(as_index(left.trailing_zeros())) else {
                    break;
                };
                if !wanted(cap) {
                    break 'words;
                }
                left &= left.wrapping_sub(1);
                if let Some(term) = terms.get(as_index(idx))
                    && let Some(&cbox) = boxes.get(term.column.slot())
                {
                    let now = spread(term.coeff, cbox);
                    if wanted(now) {
                        found.push((now, idx));
                    }
                }
            }
        }
        found.sort_unstable();
        found.into_iter().map(|(_, idx)| as_index(idx)).collect()
    }
}

fn spread(coeff: i64, cbox: trail::ColBox) -> Spread {
    activity::term_spread(coeff, cbox).map(Reverse)
}

fn as_index(raw: u32) -> usize {
    usize::try_from(raw).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::domain;
    use milp_core::problem::{builder, column, objective};

    use super::{Spread, SpreadRanks, spread};
    use crate::kernel::{model, trail};

    fn random(state: &mut u64, below: i64) -> i64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        i64::try_from(*state >> 33).unwrap() % below
    }

    fn random_box(state: &mut u64) -> trail::ColBox {
        let lower = random(state, 6) - 3;
        let width = random(state, 5);
        trail::ColBox {
            lower: domain::Endpoint::Finite(lower),
            upper: if random(state, 9) == 0 {
                domain::Endpoint::Free
            } else {
                domain::Endpoint::Finite(lower + width)
            },
            integrality: column::Integrality::Integer,
        }
    }

    #[test]
    fn selection_matches_an_ordered_set_on_random_box_walks() {
        // Model boxes are narrower than most walked boxes, so caps are raised along the way.
        let mut mb = builder::Builder::new();
        let mut state = 7_u64;
        let mut coeffs = Vec::new();
        for _ in 0..150 {
            let col = mb.add_integer(0, 1 + random(&mut state, 2)).unwrap();
            let magnitude = 1 + random(&mut state, 12);
            coeffs.push((
                col,
                if random(&mut state, 2) == 0 {
                    magnitude
                } else {
                    -magnitude
                },
            ));
        }
        mb.add_level(
            objective::Sense::Minimize,
            coeffs,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km = model::Model::from_problem(&mb.build().unwrap()).unwrap();
        let terms = km.level_terms(0).to_vec();
        let mut boxes = km
            .columns()
            .iter()
            .map(|&spec| trail::ColBox::from_spec(spec))
            .collect::<Vec<_>>();
        let mut ranks = SpreadRanks::build(&km, &terms, &boxes);
        let mut selected = 0_usize;

        for step in 0..3_000 {
            let idx = usize::try_from(random(&mut state, 150)).unwrap();
            let next = random_box(&mut state);
            let slot = terms.get(idx).unwrap().column.slot();
            let cell = boxes.get_mut(slot).unwrap();
            let within = next.lower.finite() >= cell.lower.finite()
                && next
                    .upper
                    .finite()
                    .is_some_and(|hi| cell.upper.finite().is_none_or(|cur| hi <= cur));
            *cell = next;
            if within {
                ranks.tighten(idx, next);
            } else {
                ranks.widen(idx, &terms, &boxes);
            }

            let open: BTreeSet<(Spread, usize)> = terms
                .iter()
                .enumerate()
                .map(|(i, term)| {
                    let cbox = *boxes.get(term.column.slot()).unwrap();
                    (spread(term.coeff, cbox), i)
                })
                .filter(|&(sp, _)| sp != Some(std::cmp::Reverse(0)))
                .collect();
            assert_eq!(ranks.len(), open.len(), "step {step}");
            let gap = i128::from(random(&mut state, 50));
            let wanted = |sp: Spread| sp.is_none_or(|std::cmp::Reverse(sp)| sp > gap);
            let expected = open
                .iter()
                .take_while(|&&(sp, _)| wanted(sp))
                .map(|&(_, i)| i)
                .collect::<Vec<_>>();
            selected += expected.len();
            assert_eq!(
                ranks.select(&terms, &boxes, wanted),
                expected,
                "step {step}"
            );
        }
        assert!(selected > 0);
    }
}
