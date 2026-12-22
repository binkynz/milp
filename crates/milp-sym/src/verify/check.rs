//! Support validation and exact row checks for [`super::AutomorphismVerifier`].

use milp_core::clock;

impl super::AutomorphismVerifier {
    pub(super) fn validate_support(
        &self,
        perm: &super::Permutation,
        map: &mut super::PermMapScratch,
    ) -> bool {
        let stamp = map.begin(self.num_cols);
        let mut prev_col: Option<u32> = None;
        for &(col, img) in &perm.support {
            if prev_col.is_some_and(|prev| prev >= col) {
                return false;
            }
            prev_col = Some(col);
            let idx = col as usize;
            let img_idx = img as usize;
            if idx >= self.num_cols || img_idx >= self.num_cols {
                return false;
            }
            let Some(seen_img) = map.img_stamp.get_mut(img_idx) else {
                return false;
            };
            if *seen_img == stamp {
                return false;
            }
            *seen_img = stamp;
            if self.frozen_cols.get(idx).copied().unwrap_or(false) && col != img {
                return false;
            }
            if self.col_bounds.get(idx) != self.col_bounds.get(img_idx) {
                return false;
            }
            if let (Some(cs), Some(di)) = (map.col_stamp.get_mut(idx), map.dense_img.get_mut(idx)) {
                *cs = stamp;
                *di = img;
            } else {
                return false;
            }
        }
        for &(_, img) in &perm.support {
            if map.col_stamp.get(img as usize).copied() != Some(stamp) {
                return false;
            }
        }

        true
    }

    pub(super) fn verify_linear(
        &self,
        perm: &super::Permutation,
        scratch: &mut super::VerifyScratch,
        clock: &mut clock::DetClock,
    ) -> bool {
        if self.linear.entries.is_empty() {
            return true;
        }
        let touched = scratch.touched.collect_touched_rows(
            &self.linear.by_col,
            self.linear.entries.len(),
            perm,
        );
        let map = &scratch.perm_map;
        let mapped = &mut scratch.mapped_linear;
        let mut work = 0_u64;
        for &rid in touched {
            let Some((row, count)) = self.linear.entries.get(rid) else {
                continue;
            };
            mapped.lower = row.lower;
            mapped.upper = row.upper;
            mapped.terms.clear();
            let mut changed = false;
            let mut is_sorted = true;
            let mut prev_img: Option<u32> = None;
            for &(col, coeff) in &row.terms {
                let img = map.image_of(col);
                if img != col {
                    changed = true;
                }
                if prev_img.is_some_and(|p| p >= img) {
                    is_sorted = false;
                }
                prev_img = Some(img);
                mapped.terms.push((img, coeff));
            }
            work = work.saturating_add(u64::try_from(row.terms.len()).unwrap_or(u64::MAX));
            if !changed {
                continue;
            }
            if !is_sorted {
                mapped.terms.sort_unstable();
            }
            if &*mapped != row && self.linear.counts.get(mapped).copied().unwrap_or(0) != *count {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    pub(super) fn verify_indicators(
        &self,
        perm: &super::Permutation,
        scratch: &mut super::VerifyScratch,
        clock: &mut clock::DetClock,
    ) -> bool {
        if self.indicators.entries.is_empty() {
            return true;
        }
        let touched = scratch.touched.collect_touched_rows(
            &self.indicators.by_col,
            self.indicators.entries.len(),
            perm,
        );
        let map = &scratch.perm_map;
        let mapped = &mut scratch.mapped_indicator;
        let mut work = 0_u64;
        for &rid in touched {
            let Some((ind, count)) = self.indicators.entries.get(rid) else {
                continue;
            };
            mapped.active_on = ind.active_on;
            mapped.mode = ind.mode;
            mapped.literal = map.image_of(ind.literal);
            mapped.lower = ind.lower;
            mapped.upper = ind.upper;
            mapped.terms.clear();
            let mut changed = mapped.literal != ind.literal;
            let mut is_sorted = true;
            let mut prev_img: Option<u32> = None;
            for &(col, coeff) in &ind.terms {
                let img = map.image_of(col);
                if img != col {
                    changed = true;
                }
                if prev_img.is_some_and(|p| p >= img) {
                    is_sorted = false;
                }
                prev_img = Some(img);
                mapped.terms.push((img, coeff));
            }
            work = work.saturating_add(
                u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
            );
            if !changed {
                continue;
            }
            if !is_sorted {
                mapped.terms.sort_unstable();
            }
            if &*mapped != ind && self.indicators.counts.get(mapped).copied().unwrap_or(0) != *count
            {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }

    pub(super) fn verify_cardinalities(
        &self,
        perm: &super::Permutation,
        scratch: &mut super::VerifyScratch,
        clock: &mut clock::DetClock,
    ) -> bool {
        if self.cardinalities.entries.is_empty() {
            return true;
        }
        let touched = scratch.touched.collect_touched_rows(
            &self.cardinalities.by_col,
            self.cardinalities.entries.len(),
            perm,
        );
        let map = &scratch.perm_map;
        let mapped = &mut scratch.mapped_cardinality;
        let mut work = 0_u64;
        for &rid in touched {
            let Some((card, count)) = self.cardinalities.entries.get(rid) else {
                continue;
            };
            mapped.sense = card.sense;
            mapped.rhs = card.rhs;
            mapped.columns.clear();
            let mut changed = false;
            let mut is_sorted = true;
            let mut prev_img: Option<u32> = None;
            for &col in &card.columns {
                let img = map.image_of(col);
                if img != col {
                    changed = true;
                }
                if prev_img.is_some_and(|p| p > img) {
                    is_sorted = false;
                }
                prev_img = Some(img);
                mapped.columns.push(img);
            }
            work = work.saturating_add(u64::try_from(card.columns.len()).unwrap_or(u64::MAX));
            if !changed {
                continue;
            }
            if !is_sorted {
                mapped.columns.sort_unstable();
            }
            if &*mapped != card
                && self.cardinalities.counts.get(mapped).copied().unwrap_or(0) != *count
            {
                clock.record(clock::CounterFamily::Detection, work);
                return false;
            }
        }
        clock.record(clock::CounterFamily::Detection, work);

        true
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::graph;

    #[test]
    fn verify_with_scratch_matches_fresh_across_reuse_and_stamp_wrap() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        // x0 <-> x1 (symmetric) and x2 <-> x3 (symmetric), distinct weights between pairs.
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_linear_domain(
            vec![(x2, 2), (x3, 2)],
            domain::Range::AtMost(2),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("r1");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 3), (x3, 3)])
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let verifier = super::super::AutomorphismVerifier::from_problem(
            &prob,
            graph::DetectionContext::default(),
            &mut clk,
        )
        .expect("verifier");

        let cases = [
            (
                super::super::Permutation {
                    support: vec![(0, 1), (1, 0)],
                },
                true,
            ),
            (
                super::super::Permutation {
                    support: vec![(0, 2), (2, 0)],
                },
                false,
            ),
            (
                super::super::Permutation {
                    support: vec![(1, 0), (0, 1)],
                },
                false,
            ),
            (
                super::super::Permutation {
                    support: vec![(0, 1), (1, 1)],
                },
                false,
            ),
            (
                super::super::Permutation {
                    support: vec![(0, 99), (99, 0)],
                },
                false,
            ),
            (
                super::super::Permutation {
                    support: vec![(2, 3), (3, 2)],
                },
                true,
            ),
            (
                super::super::Permutation {
                    support: vec![(0, 1), (1, 0), (2, 3), (3, 2)],
                },
                true,
            ),
        ];

        let mut shared = super::super::VerifyScratch::default();
        // Force stamp wraparound right before the first valid permutation.
        shared.perm_map.stamp = u32::MAX;
        for (perm, expected) in &cases {
            let mut clk_shared =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut clk_fresh =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut fresh = super::super::VerifyScratch::default();
            let got_shared = verifier.verify_with_scratch(perm, &mut shared, &mut clk_shared);
            let got_fresh = verifier.verify_with_scratch(perm, &mut fresh, &mut clk_fresh);
            assert_eq!(got_shared, *expected);
            assert_eq!(got_shared, got_fresh);
            assert_eq!(
                clk_shared.spent_ticks_f64().to_bits(),
                clk_fresh.spent_ticks_f64().to_bits()
            );
        }

        // Trigger another wraparound after populated stamps to confirm stale entries are wiped.
        shared.perm_map.stamp = u32::MAX;
        for (perm, expected) in &cases {
            let mut clk_wrap =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            assert_eq!(
                verifier.verify_with_scratch(perm, &mut shared, &mut clk_wrap),
                *expected
            );
        }
    }
}
