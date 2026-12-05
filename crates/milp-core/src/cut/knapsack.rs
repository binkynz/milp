//! Lifted knapsack cover cuts with exact dynamic-programming up-lifting and down-lifting.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one linear programming problems. Operations Research 31(5):803-834.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::cut::{self, exact, separation};
use crate::lp::{binary, boxes, literal, map, vertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverOrder {
    Density,
    Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixOrder {
    AscendingWeight,
    DescendingRatio,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cover<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
}

impl<'a> Cover<'a> {
    const FIX_TOL: f64 = 1e-6;
    const MIN_EFFICACY: f64 = 1e-6;
    const MAX_DP_COVER: usize = 256;
    const MAX_DP_RHS: usize = 512;
    const MAX_F1: usize = 64;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
    ) -> Cover<'a> {
        Cover { map, boxes, point }
    }

    pub(crate) fn separate_budgeted(
        &self,
        bases: &[exact::Derivation],
        entry_budget: u64,
    ) -> separation::Separated {
        let mut touched = 0_u64;
        let mut cuts = Vec::new();
        for base in bases {
            if !cuts.is_empty() && touched >= entry_budget {
                break;
            }
            touched = touched.saturating_add((base.len() as u64).saturating_mul(4));
            if let Some(cut) = binary::Binary::new(base.terms(), base.upper(), self.map, self.boxes)
                .and_then(|knapsack| self.cover(&knapsack))
            {
                cuts.push(cut);
            }
            if touched >= entry_budget {
                break;
            }
        }

        separation::Separated::new(cuts, touched)
    }

    pub(crate) fn cover(&self, knapsack: &binary::Binary) -> Option<cut::Cut> {
        let mut capacity = knapsack.capacity();
        if capacity < 0 || knapsack.weights().len() < 2 {
            return None;
        }
        let mut gcd = 0_i128;
        for &(_, w) in knapsack.weights() {
            gcd = i128::try_from(milp_exact::integer::gcd_i128(gcd, w)).ok()?;
        }
        let scale = if gcd > 1 {
            capacity = capacity.div_euclid(gcd);
            gcd
        } else {
            1
        };

        let mut f0: Vec<(literal::Literal, i128)> = Vec::new();
        let mut f1_cand: Vec<(literal::Literal, i128)> = Vec::new();
        let mut frac: Vec<(literal::Literal, i128)> = Vec::new();
        for &(lit, raw_weight) in knapsack.weights() {
            let weight = raw_weight / scale;
            let val = lit.value(self.point);
            if val < Cover::FIX_TOL {
                f0.push((lit, weight));
            } else if val > 1.0 - Cover::FIX_TOL {
                f1_cand.push((lit, weight));
            } else {
                frac.push((lit, weight));
            }
        }

        let mut best: Option<(f64, i128, cut::Cut)> = None;
        let mut consider = |cut: Option<cut::Cut>| {
            let Some(cut) = cut else {
                return;
            };
            let violation = cut.activity(self.point) - cut.upper() as f64;
            let efficacy = cut.efficacy(self.point);
            if !violation.is_finite() || !efficacy.is_finite() || efficacy <= Cover::MIN_EFFICACY {
                return;
            }
            // Score violation relative to active (non-zero LP) columns so strong lifting of
            // zero-valued variables is never penalized by a larger Euclidean norm.
            let active_norm = cut
                .terms()
                .iter()
                .filter(|(id, _)| self.point.value(*id).abs() >= Cover::FIX_TOL)
                .map(|(_, coeff)| (*coeff as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1.0);
            let score = violation / active_norm;
            let strength: i128 = cut.terms().iter().fold(0_i128, |acc, &(_, c)| {
                acc.saturating_add(i128::from(c).abs())
            });
            let better = best.as_ref().is_none_or(|(best_score, best_strength, _)| {
                match score.total_cmp(best_score) {
                    Ordering::Greater => true,
                    Ordering::Equal => strength > *best_strength,
                    Ordering::Less => false,
                }
            });
            if better {
                best = Some((score, strength, cut));
            }
        };

        // Attempt 1: fix variables near 1 (`F_1`) when residual weights still exceed residual
        // capacity, find a cover over the residual variables, then up-lift and down-lift.
        if !f1_cand.is_empty() && !frac.is_empty() {
            for fix_order in [FixOrder::AscendingWeight, FixOrder::DescendingRatio] {
                let mut f1_sorted = f1_cand.clone();
                match fix_order {
                    FixOrder::AscendingWeight => f1_sorted.sort_by(|left, right| {
                        left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0))
                    }),
                    FixOrder::DescendingRatio => f1_sorted.sort_by(|left, right| {
                        let left_ratio = (1.0 - left.0.value(self.point)).max(0.0) / left.1 as f64;
                        let right_ratio =
                            (1.0 - right.0.value(self.point)).max(0.0) / right.1 as f64;
                        right_ratio
                            .total_cmp(&left_ratio)
                            .then_with(|| left.1.cmp(&right.1))
                            .then_with(|| left.0.cmp(&right.0))
                    }),
                }
                let mut rem_sum: i128 = frac
                    .iter()
                    .chain(f1_sorted.iter())
                    .fold(0_i128, |acc, &(_, w)| acc.saturating_add(w));
                let mut res_cap = capacity;
                let mut f1: Vec<(literal::Literal, i128)> = Vec::new();
                let mut cand = frac.clone();
                for (lit, w) in f1_sorted {
                    if f1.len() < Cover::MAX_F1
                        && w < res_cap
                        && let Some(next_cap) = res_cap.checked_sub(w)
                        && rem_sum.saturating_sub(w) > next_cap
                    {
                        f1.push((lit, w));
                        res_cap = next_cap;
                        rem_sum = rem_sum.saturating_sub(w);
                    } else {
                        cand.push((lit, w));
                    }
                }
                if !f1.is_empty() {
                    for order in [CoverOrder::Density, CoverOrder::Value] {
                        consider(self.lift_cover(&cand, &f0, &f1, res_cap, order));
                    }
                }
            }
        }

        // Attempt 2: standard cover without `F_1` fixing over all variables.
        let all_cand: Vec<(literal::Literal, i128)> = frac.into_iter().chain(f1_cand).collect();
        if !all_cand.is_empty() {
            for order in [CoverOrder::Density, CoverOrder::Value] {
                consider(self.lift_cover(&all_cand, &f0, &[], capacity, order));
            }
        }

        best.map(|(_, _, cut)| cut)
    }

    fn lift_cover(
        &self,
        cand: &[(literal::Literal, i128)],
        f0: &[(literal::Literal, i128)],
        f1: &[(literal::Literal, i128)],
        capacity: i128,
        order: CoverOrder,
    ) -> Option<cut::Cut> {
        if capacity < 0 {
            return None;
        }
        let mut ordered = cand.to_vec();
        match order {
            CoverOrder::Density => ordered.sort_by(|left, right| {
                self.ratio(left)
                    .total_cmp(&self.ratio(right))
                    .then_with(|| left.0.cmp(&right.0))
            }),
            CoverOrder::Value => ordered.sort_by(|left, right| {
                right
                    .0
                    .value(self.point)
                    .total_cmp(&left.0.value(self.point))
                    .then_with(|| right.1.cmp(&left.1))
                    .then_with(|| left.0.cmp(&right.0))
            }),
        }

        let taken: Vec<(literal::Literal, i128)> = ordered
            .into_iter()
            .scan(0_i128, |weight, item| {
                let before = *weight;
                *weight = weight.saturating_add(item.1);
                (before <= capacity).then_some(item)
            })
            .collect();
        let taken_sum = taken
            .iter()
            .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
        if taken_sum <= capacity {
            return None;
        }

        let minimal = self.minimal(taken, capacity)?;
        let size = i128::try_from(minimal.len()).ok()?;
        let mut rhs = size.checked_sub(1)?;
        let cover_lits: BTreeSet<literal::Literal> = minimal.iter().map(|&(lit, _)| lit).collect();
        let mut up_items: Vec<(literal::Literal, i128)> = cand
            .iter()
            .copied()
            .filter(|(lit, _)| !cover_lits.contains(lit))
            .chain(f0.iter().copied())
            .collect();
        up_items.sort_by(|left, right| {
            right
                .0
                .value(self.point)
                .total_cmp(&left.0.value(self.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        });

        let mut lifted: Vec<(literal::Literal, i128)> =
            minimal.iter().map(|&(lit, _)| (lit, 1_i128)).collect();
        let mut cap_cur = capacity;

        if minimal.len() <= Cover::MAX_DP_COVER && f1.len() <= Cover::MAX_F1 {
            let dp_len = match f1.is_empty() {
                true => minimal.len(),
                false => Cover::MAX_DP_RHS,
            };
            let mut dp: Vec<Option<i128>> = vec![None; dp_len];
            if let Some(zero) = dp.first_mut() {
                *zero = Some(0);
            }
            for &(_, w) in &minimal {
                Cover::dp_insert(&mut dp, 1, w);
            }

            for (lit, w) in up_items {
                let alpha = if w > cap_cur {
                    rhs.checked_add(1)?
                } else {
                    let rem = cap_cur.checked_sub(w)?;
                    let rhs_usize = usize::try_from(rhs).ok()?;
                    let k_max = (0..=rhs_usize)
                        .rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= rem))?;
                    rhs.checked_sub(i128::try_from(k_max).ok()?)?
                };
                if alpha > 0 {
                    lifted.push((lit, alpha));
                    if let Ok(step) = usize::try_from(alpha) {
                        Cover::dp_insert(&mut dp, step, w);
                    }
                }
            }

            for &(lit, w) in f1 {
                cap_cur = cap_cur.checked_add(w)?;
                if dp.last().copied().flatten().is_some_and(|dw| dw <= cap_cur) {
                    return None;
                }
                let m_max = (0..dp_len)
                    .rfind(|&k| dp.get(k).copied().flatten().is_some_and(|dw| dw <= cap_cur))?;
                let beta = i128::try_from(m_max).ok()?.saturating_sub(rhs).max(0);
                rhs = rhs.checked_add(beta)?;
                if beta > 0 {
                    lifted.push((lit, beta));
                    if let Ok(step) = usize::try_from(beta) {
                        Cover::dp_insert(&mut dp, step, w);
                    }
                }
            }
        } else {
            if !f1.is_empty() {
                return None;
            }
            // Exact sequence-independent bound using largest cover weights when cover exceeds DP cap.
            let mut largest: Vec<i128> = minimal.iter().map(|(_, weight)| *weight).collect();
            largest.sort_unstable_by(|left, right| right.cmp(left));
            let prefix: Vec<i128> = largest
                .iter()
                .scan(0_i128, |sum, weight| {
                    *sum = sum.saturating_add(*weight);
                    Some(*sum)
                })
                .collect();
            for (lit, w) in up_items {
                let alpha = if w > capacity {
                    rhs.checked_add(1)?
                } else {
                    let reached = prefix.iter().take_while(|sum| **sum <= w).count();
                    i128::try_from(reached).ok()?.min(rhs)
                };
                if alpha > 0 {
                    lifted.push((lit, alpha));
                }
            }
        }

        let restored: Vec<_> = lifted
            .into_iter()
            .map(|(literal, coefficient)| literal.restore(coefficient))
            .collect();
        let upper = restored
            .iter()
            .try_fold(rhs, |upper, (_, constant)| upper.checked_sub(*constant))?;

        exact::Derivation::new(restored.into_iter().map(|(term, _)| term), upper)?.cut(
            cut::Family::Knapsack,
            self.map,
            self.boxes,
        )
    }

    fn dp_insert(dp: &mut [Option<i128>], step: usize, weight: i128) {
        if step == 0 || step >= dp.len() {
            return;
        }
        for k in (step..dp.len()).rev() {
            if let Some(prev) = dp.get(k - step).copied().flatten()
                && let Some(cand_w) = prev.checked_add(weight)
                && let Some(slot) = dp.get_mut(k)
                && slot.is_none_or(|old| cand_w < old)
            {
                *slot = Some(cand_w);
            }
        }
    }

    fn minimal(
        &self,
        cover: Vec<(literal::Literal, i128)>,
        capacity: i128,
    ) -> Option<Vec<(literal::Literal, i128)>> {
        let mut ascending = cover;
        ascending.sort_by(|left, right| {
            left.0
                .value(self.point)
                .total_cmp(&right.0.value(self.point))
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.cmp(&right.0))
        });
        let mut total: i128 = ascending
            .iter()
            .try_fold(0_i128, |acc, &(_, w)| acc.checked_add(w))?;
        let mut kept = Vec::with_capacity(ascending.len());
        for item in ascending {
            let next = total.checked_sub(item.1)?;
            if next > capacity {
                total = next;
            } else {
                kept.push(item);
            }
        }

        Some(kept)
    }

    fn ratio(&self, item: &(literal::Literal, i128)) -> f64 {
        (1.0 - item.0.value(self.point)) / item.1 as f64
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_simplex::row;

    use crate::cut::{self, fixture, knapsack, pool};
    use crate::lp::{binary, column, literal, vertex};
    use crate::model::column as core_column;
    use crate::testing::rng;

    #[test]
    fn a_cover_lifts_each_outside_literal_by_exact_sequential_dp() {
        let weights = [5_i128, 4, 3, 7, 9, 12];
        let capacity = 9;
        let mixed = fixture::Mixed::new(
            vec![(0, 1, core_column::Integrality::Integer); 6],
            vec![(
                weights.iter().map(|weight| *weight as i64).collect(),
                row::Range::AtMost(capacity as i64),
            )],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map().clone();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let knapsack =
            binary::Binary::new(ids.iter().copied().zip(weights), capacity, &map, &boxes).unwrap();
        assert_eq!(
            knapsack.weights(),
            ids.iter()
                .zip(weights)
                .map(|(id, weight)| (
                    literal::Literal::new(*id, literal::Polarity::Positive),
                    weight
                ))
                .collect::<Vec<_>>()
                .as_slice()
        );
        let point = vertex::Vertex::new(vec![1.0, 1.0, 0.9, 0.0, 0.0, 0.0]);

        let found = knapsack::Cover::new(&map, &boxes, &point)
            .cover(&knapsack)
            .unwrap();
        // Exact DP lifting gives coefficient 2 for weight 7 (9 - 7 = 2 < min{5,4,3} = 3)
        // and 3 for weight 12 (> 9, forces x5 = 0).
        let coefficients = [1, 1, 1, 2, 2, 3];
        assert_eq!(
            found,
            cut::Cut::new(
                ids.iter().copied().zip(coefficients).collect(),
                2,
                cut::Family::Knapsack,
                pool::Proof::Legacy {
                    boxes: boxes.validity()
                }
            )
        );

        let mut tight = [false; 6];
        for chosen in 0_u32..1 << 6 {
            let picked: Vec<bool> = (0..6).map(|at| chosen & (1 << at) != 0).collect();
            let weight: i128 = weights
                .iter()
                .zip(&picked)
                .filter(|(_, picked)| **picked)
                .map(|(weight, _)| weight)
                .sum();
            if weight > capacity {
                continue;
            }
            let activity: i64 = coefficients
                .iter()
                .zip(&picked)
                .filter(|(_, picked)| **picked)
                .map(|(coefficient, _)| coefficient)
                .sum();
            assert!(activity <= found.upper(), "{chosen:06b}");
            if activity == found.upper() {
                tight
                    .iter_mut()
                    .zip(&picked)
                    .for_each(|(tight, picked)| *tight |= *picked);
            }
        }
        assert_eq!(tight, [true, true, true, true, true, false]);
    }

    #[test]
    fn down_lifting_variables_at_one_produces_valid_stronger_cuts() {
        // 5 x0 + 4 x1 + 4 x2 + 6 x3 <= 11 at x* = (1.0, 0.7, 0.7, 0.0).
        // Fixing x0 = 1 leaves residual capacity 6, cover {x1, x2} (4+4=8 > 6, rhs=1).
        // Up-lifting x3 (w=6 <= 6, rem=0) gives alpha_3 = 1; down-lifting x0 (w=5, cap=6+5=11)
        // allows {x1, x2} (w=8, lhs=2) so beta_0 = 2 - 1 = 1 -> x0 + x1 + x2 + x3 <= 2.
        let weights = [5_i64, 4, 4, 6];
        let capacity = 11_i64;
        let mixed = fixture::Mixed::new(
            vec![(0, 1, core_column::Integrality::Integer); 4],
            vec![(weights.to_vec(), row::Range::AtMost(capacity))],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map().clone();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let knapsack = binary::Binary::new(
            ids.iter().copied().zip(weights.map(i128::from)),
            i128::from(capacity),
            &map,
            &boxes,
        )
        .unwrap();
        let point = vertex::Vertex::new(vec![1.0, 0.7, 0.7, 0.0]);
        let cut = knapsack::Cover::new(&map, &boxes, &point)
            .cover(&knapsack)
            .unwrap();
        assert!(cut.efficacy(&point) > 0.1, "{cut:?}");
        fixture::Enumeration::new(&mixed).cut(&cut).unwrap();
    }

    #[test]
    fn random_knapsack_cuts_are_valid_against_exhaustive_enumeration() {
        for seed in 0..80 {
            let mut draw = rng::Rng::new(seed, 0x4B4E_4150);
            let n = draw.range(3, 8) as usize;
            let coeffs: Vec<i64> = (0..n)
                .map(|_| {
                    let mag = draw.range(1, 12) as i64;
                    if draw.range(0, 3) == 0 { -mag } else { mag }
                })
                .collect();
            let max_act: i64 = coeffs.iter().filter(|c| **c > 0).sum();
            let min_act: i64 = coeffs.iter().filter(|c| **c < 0).sum();
            let lo = min_act.max(-20);
            let hi = max_act.max(lo + 1);
            let rhs = lo + draw.range(0, (hi - lo) as u64) as i64;
            let mixed = fixture::Mixed::new(
                vec![(0, 1, core_column::Integrality::Integer); n],
                vec![(coeffs.clone(), row::Range::AtMost(rhs))],
            );
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let map = lp.formulation().map().clone();
            let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
            let Some(knapsack) = binary::Binary::new(
                ids.iter()
                    .copied()
                    .zip(coeffs.iter().map(|c| i128::from(*c))),
                i128::from(rhs),
                &map,
                &boxes,
            ) else {
                continue;
            };
            let pt_vals: Vec<f64> = (0..n)
                .map(|_| match draw.range(0, 4) {
                    0 => 0.0,
                    1 => 1.0,
                    _ => draw.uniform(0.1, 0.9),
                })
                .collect();
            let point = vertex::Vertex::new(pt_vals);
            if let Some(cut) = knapsack::Cover::new(&map, &boxes, &point).cover(&knapsack) {
                assert!(cut.efficacy(&point) > 1e-6);
                fixture::Enumeration::new(&mixed).cut(&cut).unwrap();
            }
        }
    }

    #[test]
    fn gcd_prescaling_tightens_capacity_and_separates_valid_cover() {
        let weights = [6_i64, 6, 6];
        let capacity = 15_i64;
        let mixed = fixture::Mixed::new(
            vec![(0, 1, core_column::Integrality::Integer); 3],
            vec![(weights.to_vec(), row::Range::AtMost(capacity))],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map().clone();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let knapsack = binary::Binary::new(
            ids.iter().copied().zip(weights.map(i128::from)),
            i128::from(capacity),
            &map,
            &boxes,
        )
        .unwrap();
        let point = vertex::Vertex::new(vec![0.8, 0.8, 0.8]);
        let cut = knapsack::Cover::new(&map, &boxes, &point)
            .cover(&knapsack)
            .unwrap();
        assert_eq!(cut.upper(), 2);
        fixture::Enumeration::new(&mixed).cut(&cut).unwrap();
    }

    #[test]
    fn large_cover_fallback_lifting_is_simultaneously_valid() {
        let cover_n = 257_usize;
        let outside_n = 150_usize;
        let total_n = cover_n + outside_n;
        let mut weights = vec![10_i64; cover_n];
        weights.extend(std::iter::repeat_n(16_i64, outside_n));
        let capacity = 2565_i64;
        let mixed = fixture::Mixed::new(
            vec![(0, 1, core_column::Integrality::Integer); total_n],
            vec![(weights.clone(), row::Range::AtMost(capacity))],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map().clone();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let knapsack = binary::Binary::new(
            ids.iter()
                .copied()
                .zip(weights.iter().map(|w| i128::from(*w))),
            i128::from(capacity),
            &map,
            &boxes,
        )
        .unwrap();
        let mut pt_vals = vec![0.999_f64; cover_n];
        pt_vals.extend(std::iter::repeat_n(0.0_f64, outside_n));
        let point = vertex::Vertex::new(pt_vals);
        let cut = knapsack::Cover::new(&map, &boxes, &point)
            .cover(&knapsack)
            .unwrap();
        // Feasibility check on the counterexample: cover vars = 0, all 150 outside vars = 1
        // gives weight 2400 <= 2565 and must satisfy the cut.
        let outside_ids: BTreeSet<column::Id> = ids.iter().copied().skip(cover_n).collect();
        let mut feasible_activity = 0_i128;
        for (col, coeff) in cut.terms() {
            if outside_ids.contains(col) {
                feasible_activity += i128::from(*coeff);
            }
        }
        assert!(
            feasible_activity <= i128::from(cut.upper()),
            "invalid simultaneous lifting: {feasible_activity} > {}",
            cut.upper()
        );
    }
}
