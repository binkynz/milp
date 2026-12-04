//! Lifted knapsack cover cuts.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one linear programming problems. Operations Research 31(5):803-834.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1998). Lifted cover inequalities for 0-1 integer programs: computation. INFORMS Journal on Computing 10(4):427-437.

use crate::cut::{self, exact, separation};
use crate::lp::{binary, boxes, literal, map, vertex};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cover<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
}

impl<'a> Cover<'a> {
    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
    ) -> Cover<'a> {
        Cover { map, boxes, point }
    }

    pub(crate) fn separate(&self, bases: &[exact::Derivation]) -> separation::Separated {
        let touched = bases.iter().map(|base| base.len() as u64 * 4).sum();
        let cuts = bases
            .iter()
            .filter_map(|base| {
                self.cover(&binary::Binary::new(
                    base.terms(),
                    base.upper(),
                    self.map,
                    self.boxes,
                )?)
            })
            .collect();

        separation::Separated::new(cuts, touched)
    }

    pub(crate) fn cover(&self, knapsack: &binary::Binary) -> Option<cut::Cut> {
        let capacity = knapsack.capacity();
        if capacity < 0 {
            return None;
        }
        let mut ordered: Vec<(literal::Literal, i128)> = knapsack.weights().to_vec();
        ordered.sort_by(|left, right| self.ratio(left).total_cmp(&self.ratio(right)));
        let taken: Vec<(literal::Literal, i128)> = ordered
            .into_iter()
            .scan(0_i128, |weight, item| {
                let before = *weight;
                *weight = weight.saturating_add(item.1);
                (before <= capacity).then_some(item)
            })
            .collect();
        if taken.iter().map(|(_, weight)| *weight).sum::<i128>() <= capacity {
            return None;
        }

        let minimal = self.minimal(taken, capacity);
        let missing: f64 = minimal
            .iter()
            .map(|(literal, _)| 1.0 - literal.value(self.point))
            .sum();
        if missing >= 1.0 - 1e-6 {
            return None;
        }

        let mut largest: Vec<i128> = minimal.iter().map(|(_, weight)| *weight).collect();
        largest.sort_unstable_by(|left, right| right.cmp(left));
        let prefix: Vec<i128> = largest
            .iter()
            .scan(0_i128, |sum, weight| {
                *sum = sum.saturating_add(*weight);
                Some(*sum)
            })
            .collect();
        let size = i128::try_from(minimal.len()).ok()?;
        let lifted = knapsack
            .weights()
            .iter()
            .filter(|item| !minimal.contains(item))
            .map(|(literal, weight)| {
                let reached = prefix.iter().take_while(|sum| **sum <= *weight).count();
                (*literal, i128::try_from(reached).unwrap_or(0).min(size - 1))
            })
            .filter(|(_, lift)| *lift > 0);

        let restored: Vec<_> = minimal
            .iter()
            .map(|(literal, _)| (*literal, 1))
            .chain(lifted)
            .map(|(literal, coefficient)| literal.restore(coefficient))
            .collect();
        let upper = restored
            .iter()
            .fold(size - 1, |upper, (_, constant)| upper - constant);

        exact::Derivation::new(restored.into_iter().map(|(term, _)| term), upper)?.cut(
            cut::Family::Knapsack,
            self.map,
            self.boxes,
        )
    }

    fn minimal(
        &self,
        cover: Vec<(literal::Literal, i128)>,
        capacity: i128,
    ) -> Vec<(literal::Literal, i128)> {
        let mut ascending = cover;
        ascending.sort_by(|left, right| {
            left.0
                .value(self.point)
                .total_cmp(&right.0.value(self.point))
        });
        let total: i128 = ascending.iter().map(|(_, weight)| *weight).sum();

        ascending
            .into_iter()
            .scan(total, |total, item| {
                let dropped = *total - item.1 > capacity;
                if dropped {
                    *total -= item.1;
                }
                Some((dropped, item))
            })
            .filter(|(dropped, _)| !dropped)
            .map(|(_, item)| item)
            .collect()
    }

    fn ratio(&self, item: &(literal::Literal, i128)) -> f64 {
        (1.0 - item.0.value(self.point)) / item.1 as f64
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::row;

    use crate::cut::{self, fixture, knapsack, pool};
    use crate::lp::{binary, column, literal, vertex};
    use crate::model::column as core_column;

    #[test]
    fn a_cover_lifts_each_outside_literal_by_the_largest_cover_weights_it_reaches() {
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
        let coefficients = [1, 1, 1, 1, 2, 2];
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
        assert_eq!(tight, [true, true, true, false, true, false]);
    }
}
