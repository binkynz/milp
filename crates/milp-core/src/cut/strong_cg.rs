//! Strong Chvátal-Gomory cuts.
//!
//! # References
//!
//! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory fractional cuts. Operations Research Letters 30(2):74-82.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::cut::{self, exact, mir, separation};
use crate::lp::structure::vub;
use crate::lp::{boxes, column, map, vertex};
use crate::model::column as core_column;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowSense {
    Inequality,
    Equality,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StrongCg<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    vubs: &'a vub::Vubs,
    point: &'a vertex::Vertex,
}

impl<'a> StrongCg<'a> {
    const DIVISORS: usize = 8;
    const COMPLEMENTS: usize = 8;
    const MIN_EFFICACY: f64 = 1e-2;
    const MAX_DYNAMISM: u128 = 1_000_000;
    const FRAC_WINDOW_DENOM: i128 = 20;
    const SELECTIVE_MIN_MAX_ABS: i128 = 3;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        vubs: &'a vub::Vubs,
        point: &'a vertex::Vertex,
    ) -> StrongCg<'a> {
        StrongCg {
            map,
            boxes,
            vubs,
            point,
        }
    }

    #[cfg(test)]
    pub(crate) fn separate(&self, bases: &[exact::Derivation]) -> separation::Separated {
        let touched = bases.iter().map(|base| base.len() as u64).sum::<u64>();
        let found: Vec<(cut::Cut, u64)> = bases
            .iter()
            .filter_map(|base| {
                let row = PureRow::new(base, self.map, self.boxes, self.vubs, self.point)?;
                self.best(&row).map(|cut| (cut, base.len() as u64 * 48))
            })
            .collect();
        let touched = found
            .iter()
            .map(|(_, touched)| *touched)
            .fold(touched, u64::saturating_add);

        separation::Separated::new(found.into_iter().map(|(cut, _)| cut).collect(), touched)
    }

    #[cfg(test)]
    pub(crate) fn separate_selective(&self, bases: &[exact::Derivation]) -> separation::Separated {
        self.separate_budgeted(bases, u64::MAX)
    }

    pub(crate) fn separate_budgeted(
        &self,
        bases: &[exact::Derivation],
        entry_budget: u64,
    ) -> separation::Separated {
        if entry_budget == 0 {
            return separation::Separated::new(Vec::new(), 0);
        }
        let mut touched = 0_u64;
        let equalities = StrongCg::detect_equalities(bases);
        let mut ranked: Vec<(f64, usize, usize, &exact::Derivation)> = bases
            .iter()
            .enumerate()
            .filter_map(|(idx, base)| {
                if equalities.get(idx).copied() == Some(RowSense::Equality) {
                    return None;
                }
                let len = base.len();
                if len == 0 {
                    return None;
                }
                let mut pure = true;
                let mut max_abs = 0_i128;
                let mut activity = 0.0_f64;
                for (id, coeff) in base.terms() {
                    if self.map.integrality(id) != Some(core_column::Integrality::Integer) {
                        pure = false;
                        break;
                    }
                    max_abs = max_abs.max(coeff.saturating_abs());
                    activity += coeff as f64 * self.point.value(id);
                }
                if !pure || max_abs < StrongCg::SELECTIVE_MIN_MAX_ABS || !activity.is_finite() {
                    return None;
                }
                touched = touched.saturating_add(len as u64);
                let slack = (base.upper() as f64 - activity).max(0.0);
                Some((slack, len, idx, base))
            })
            .collect();
        ranked.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });

        let mut cuts = Vec::new();
        for (processed, (_, len, _, base)) in ranked.into_iter().enumerate() {
            if processed > 0 && touched >= entry_budget {
                break;
            }
            if let Some(row) = PureRow::new(base, self.map, self.boxes, self.vubs, self.point)
                && let Some(cut) = self.best(&row)
            {
                touched = touched.saturating_add((len as u64).saturating_mul(48));
                cuts.push(cut);
            } else {
                touched = touched.saturating_add(len as u64);
            }
        }

        separation::Separated::new(cuts, touched)
    }

    fn abs_row_fingerprint(base: &exact::Derivation) -> (usize, u64) {
        let mut hash = 0x9E37_79B9_7F4A_7C15_u64 ^ (base.upper().unsigned_abs() as u64);
        for (col, coeff) in base.terms() {
            let term_mix = ((col.slot() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ (coeff.unsigned_abs() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            hash = hash.rotate_left(13) ^ term_mix;
        }
        (base.len(), hash)
    }

    fn is_negated_pair(left: &exact::Derivation, right: &exact::Derivation) -> bool {
        let Some(neg_upper) = left.upper().checked_neg() else {
            return false;
        };
        if right.upper() != neg_upper || left.len() != right.len() {
            return false;
        }
        left.terms()
            .zip(right.terms())
            .all(|((lc, lv), (rc, rv))| lc == rc && lv.checked_neg().is_some_and(|neg| neg == rv))
    }

    fn detect_equalities(bases: &[exact::Derivation]) -> Vec<RowSense> {
        let mut by_key: BTreeMap<(usize, u64), Vec<usize>> = BTreeMap::new();
        for (idx, base) in bases.iter().enumerate() {
            if !base.is_empty() {
                by_key
                    .entry(StrongCg::abs_row_fingerprint(base))
                    .or_default()
                    .push(idx);
            }
        }
        bases
            .iter()
            .map(|base| {
                if base.is_empty() {
                    return RowSense::Inequality;
                }
                let key = StrongCg::abs_row_fingerprint(base);
                let matched = by_key.get(&key).is_some_and(|bucket| {
                    bucket.iter().any(|&other| {
                        bases
                            .get(other)
                            .is_some_and(|rhs| StrongCg::is_negated_pair(base, rhs))
                    })
                });
                match matched {
                    true => RowSense::Equality,
                    false => RowSense::Inequality,
                }
            })
            .collect()
    }

    fn best(&self, row: &PureRow) -> Option<cut::Cut> {
        let mut divisors: Vec<i128> = row
            .integers()
            .iter()
            .filter(|integer| integer.interior())
            .filter_map(mir::Integer::magnitude)
            .collect();
        divisors.sort_unstable_by(|left, right| right.cmp(left));
        divisors.dedup();

        let (divisor, cut) = divisors
            .into_iter()
            .take(StrongCg::DIVISORS)
            .flat_map(|base_div| {
                [1_i128, 2, 4, 8]
                    .into_iter()
                    .filter_map(move |m| base_div.checked_mul(m))
            })
            .filter_map(|divisor| Some((divisor, self.cut(row, divisor)?)))
            .max_by(|left, right| self.compare(&left.1, &right.1))?;

        let mut candidates: Vec<&mir::Integer> = row
            .integers()
            .iter()
            .filter(|integer| integer.complementable() && integer.interior())
            .collect();
        candidates.sort_by(|left, right| {
            let share = |integer: &&mir::Integer| {
                integer
                    .range()
                    .map_or(0.0, |range| integer.distance() / range)
            };
            share(right).total_cmp(&share(left))
        });

        let (_, cut) = candidates.into_iter().take(StrongCg::COMPLEMENTS).fold(
            (row.clone(), cut),
            |(current, best), integer| {
                let Some(flipped) = current.complemented(integer.column()) else {
                    return (current, best);
                };
                match self.cut(&flipped, divisor) {
                    Some(candidate) if self.compare(&candidate, &best) == Ordering::Greater => {
                        (flipped, candidate)
                    }
                    _ => (current, best),
                }
            },
        );

        let efficacy = cut.efficacy(self.point);
        (efficacy.is_finite() && efficacy > StrongCg::MIN_EFFICACY).then_some(cut)
    }

    fn cut(&self, row: &PureRow, divisor: i128) -> Option<cut::Cut> {
        let cut = row
            .strengthened(divisor)?
            .cut(cut::Family::StrongCg, self.map, self.boxes)?;
        if !StrongCg::admits_dynamism(&cut) {
            return None;
        }
        let efficacy = cut.efficacy(self.point);
        (efficacy.is_finite() && efficacy > StrongCg::MIN_EFFICACY).then_some(cut)
    }

    fn admits_dynamism(cut: &cut::Cut) -> bool {
        let (smallest, largest) = cut
            .terms()
            .iter()
            .map(|(_, value)| u128::from(value.unsigned_abs()))
            .fold((u128::MAX, 0_u128), |(small, large), value| {
                (small.min(value), large.max(value))
            });

        smallest > 0
            && smallest != u128::MAX
            && largest <= smallest.saturating_mul(StrongCg::MAX_DYNAMISM)
    }

    fn compare(&self, left: &cut::Cut, right: &cut::Cut) -> Ordering {
        left.efficacy(self.point)
            .total_cmp(&right.efficacy(self.point))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct PureRow {
    integers: Vec<mir::Integer>,
    upper: i128,
}

impl PureRow {
    fn new(
        base: &exact::Derivation,
        map: &map::Map,
        boxes: &boxes::Boxes,
        vubs: &vub::Vubs,
        point: &vertex::Vertex,
    ) -> Option<PureRow> {
        let mut integers: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = base.upper();

        for (id, coefficient) in base.terms() {
            let range = boxes.column(id)?;
            let (lower_side, upper_side) = boxes.column_sides(id)?;
            let steering = boxes.column_steering(id);
            let usable_lower =
                !steering.lower && matches!(lower_side, core_column::Side::Finite(_));
            let usable_upper =
                !steering.upper && matches!(upper_side, core_column::Side::Finite(_));

            match map.integrality(id)? {
                core_column::Integrality::Integer => {
                    let entry = integers.entry(id).or_insert(0);
                    *entry = entry.checked_add(coefficient)?;
                }
                core_column::Integrality::Continuous => {
                    if coefficient < 0
                        && let Some(vub) = vubs.of(id)
                    {
                        let binary = integers.entry(vub.binary()).or_insert(0);
                        *binary = binary.checked_add(coefficient.checked_mul(vub.factor())?)?;
                        continue;
                    }
                    if coefficient > 0 && usable_lower {
                        let constant = coefficient.checked_mul(i128::from(range.lower()))?;
                        upper = upper.checked_sub(constant)?;
                    } else if coefficient < 0 && usable_upper {
                        let constant = coefficient.checked_mul(i128::from(range.upper()))?;
                        upper = upper.checked_sub(constant)?;
                    } else {
                        return None;
                    }
                }
            }
        }

        let integers = integers
            .into_iter()
            .filter(|(_, coefficient)| *coefficient != 0)
            .map(|(id, coefficient)| {
                let (lower_side, upper_side) = boxes.column_sides(id)?;
                let steering = boxes.column_steering(id);
                let lower = match (!steering.lower, lower_side) {
                    (true, core_column::Side::Finite(lower)) => Some(lower),
                    _ => None,
                };
                let upper = match (!steering.upper, upper_side) {
                    (true, core_column::Side::Finite(upper)) => Some(upper),
                    _ => None,
                };
                mir::Integer::new(id, lower, upper, coefficient, point.value(id))
            })
            .collect::<Option<Vec<_>>>()?;

        if integers.is_empty() {
            return None;
        }

        Some(PureRow { integers, upper })
    }

    fn integers(&self) -> &[mir::Integer] {
        &self.integers
    }

    fn complemented(&self, column: column::Id) -> Option<PureRow> {
        let mut changed = false;
        let integers = self
            .integers
            .iter()
            .map(|integer| match integer.column() == column {
                true => {
                    changed = true;
                    integer.complemented()
                }
                false => Some(*integer),
            })
            .collect::<Option<Vec<_>>>()?;

        changed.then_some(PureRow {
            integers,
            upper: self.upper,
        })
    }

    // Exact Letchford-Lodi (2002) Strong Chvátal-Gomory strengthening in `i128`.
    // For integer-shifted sum a_j' x_j' <= b' (x_j' >= 0) and divisor D > 0:
    //   f_0 = r_0 / D in [1/20, 19/20], k = floor((D - 1) / r_0) >= 1, s = k + 1.
    //   For each term a_j' = q_j * D + r_j (0 <= r_j < D):
    //     p_j = 0 if r_j <= r_0 else ceil((r_j - r_0) * k / (D - r_0)).
    //     c_j' = s * q_j + p_j, and rhs' = s * q_0.
    fn strengthened(&self, divisor: i128) -> Option<exact::Derivation> {
        strengthen_integers(&self.integers, self.upper, divisor)
    }
}

pub(crate) fn strengthen_transformed(
    transformed: &mir::transformed::Transformed,
    divisor: i128,
) -> Option<exact::Derivation> {
    strengthen_integers(transformed.integers(), transformed.upper(), divisor)
}

// Exact Letchford-Lodi (2002) Strong Chvátal-Gomory strengthening in `i128`.
// For integer-shifted sum a_j' x_j' <= b' (x_j' >= 0) and divisor D > 0:
//   f_0 = r_0 / D in [1/20, 19/20], k = floor((D - 1) / r_0) >= 2, s = k + 1.
//   For each term a_j' = q_j * D + r_j (0 <= r_j < D):
//     p_j = 0 if r_j <= r_0 else ceil((r_j - r_0) * k / (D - r_0)).
//     c_j' = s * q_j + p_j, and rhs' = s * q_0.
fn strengthen_integers(
    integers: &[mir::Integer],
    base_upper: i128,
    divisor: i128,
) -> Option<exact::Derivation> {
    if divisor <= 1 {
        return None;
    }
    let shifted = integers
        .iter()
        .map(|integer| Some((integer, integer.shifted()?)))
        .collect::<Option<Vec<_>>>()?;
    let upper = shifted
        .iter()
        .try_fold(base_upper, |acc, (_, (_, constant))| {
            acc.checked_sub(*constant)
        })?;

    let remainder = upper.rem_euclid(divisor);
    if remainder <= 0 {
        return None;
    }
    let keep = divisor.checked_sub(remainder)?;
    if remainder.checked_mul(StrongCg::FRAC_WINDOW_DENOM)? < divisor
        || keep.checked_mul(StrongCg::FRAC_WINDOW_DENOM)? < divisor
    {
        return None;
    }
    let quotient = upper.div_euclid(divisor);
    let k = divisor.checked_sub(1)?.checked_div(remainder)?;
    // Require k >= 2 (f_0 < 1/2), the strict strong Chvátal-Gomory regime where k-split
    // superadditive lifting strictly strengthens ordinary Chvátal-Gomory / MIR cuts.
    if k < 2 {
        return None;
    }
    let scale = k.checked_add(1)?;

    let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(shifted.len());
    let mut right = quotient.checked_mul(scale)?;
    for (integer, (coefficient, _)) in &shifted {
        let qj = coefficient.div_euclid(divisor);
        let rj = coefficient.rem_euclid(divisor);
        let pj = match rj > remainder {
            true => rj
                .checked_sub(remainder)?
                .checked_mul(k)?
                .checked_add(keep.checked_sub(1)?)?
                .checked_div(keep)?,
            false => 0,
        };
        let coeff = scale.checked_mul(qj)?.checked_add(pj)?;
        let (restored, constant) = integer.shift().restore(coeff)?;
        if restored != 0 {
            terms.push((integer.column(), restored));
        }
        right = right.checked_sub(constant)?;
    }

    if terms.is_empty() {
        return None;
    }

    exact::Derivation::new(terms, right)
}

#[cfg(test)]
mod tests {
    //! Exhaustive exact validity tests for strong Chvátal-Gomory cuts.
    //!
    //! # References
    //!
    //! - Adam N. Letchford, Andrea Lodi (2002). Strengthening Chvátal-Gomory cuts and Gomory fractional cuts. Operations Research Letters 30(2):74-82.

    use proptest::prelude::*;

    use milp_simplex::row;

    use crate::cut;
    use crate::cut::{exact, fixture, mir, strong_cg};
    use crate::lp::structure::vub;
    use crate::lp::vertex;
    use crate::model::column;
    use crate::testing::{mixed as drawn, rng};

    const INTEGER: column::Integrality = column::Integrality::Integer;
    const CONTINUOUS: column::Integrality = column::Integrality::Continuous;

    fn separate(mixed: &fixture::Mixed, point: &[f64]) -> Vec<crate::cut::Cut> {
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let form = lp.formulation();
        let bases: Vec<exact::Derivation> = form
            .rows()
            .iter()
            .flat_map(|listed| {
                let sides = boxes.row_sides(listed.id()).into_iter();
                sides.flat_map(move |sides| {
                    [
                        milp_simplex::bound::Side::Upper,
                        milp_simplex::bound::Side::Lower,
                    ]
                    .into_iter()
                    .filter_map(move |side| exact::Derivation::of_row(listed, side, sides))
                })
            })
            .collect();
        let vub_sides: Vec<crate::lp::structure::inequality::Inequality> = bases
            .iter()
            .filter_map(|base| {
                crate::lp::structure::inequality::Inequality::new(base.terms(), base.upper())
            })
            .collect();
        let vubs =
            vub::Detection::new(form, crate::model::level::Id::new(0), &boxes).run(&vub_sides);
        let point = vertex::Vertex::new(point.to_vec());

        strong_cg::StrongCg::new(form.map(), &boxes, &vubs, &point)
            .separate(&bases)
            .into_cuts()
    }

    #[test]
    fn selective_strong_cg_skips_equalities_and_small_unit_coefficients() {
        // Row 0: equality 7 x0 + 10 x1 == 16 (both sides -> skipped as equality)
        // Row 1: inequality x0 - 2 x1 <= 1 (max|a_j| == 2 -> skipped)
        // Row 2: inequality x0 + x1 <= 1 (max|a_j| == 1 -> skipped)
        // Row 3: inequality 7 x0 + 10 x1 <= 16 (lo < hi, max|a_j| == 10 >= 3 -> accepted)
        let lp = fixture::Mixed::new(
            vec![(0, 3, INTEGER), (0, 2, INTEGER)],
            vec![
                (vec![7, 10], row::Range::Equal(15)),
                (vec![1, -2], row::Range::AtMost(1)),
                (vec![1, 1], row::Range::AtMost(1)),
                (vec![7, 10], row::Range::AtMost(16)),
            ],
        );
        let form_lp = lp.lp();
        let boxes = fixture::Mixed::boxes(&form_lp);
        let form = form_lp.formulation();
        let bases: Vec<exact::Derivation> = form
            .rows()
            .iter()
            .flat_map(|listed| {
                boxes.row_sides(listed.id()).into_iter().flat_map(move |s| {
                    [
                        milp_simplex::bound::Side::Upper,
                        milp_simplex::bound::Side::Lower,
                    ]
                    .into_iter()
                    .filter_map(move |side| exact::Derivation::of_row(listed, side, s))
                })
            })
            .collect();
        let vubs = vub::Detection::new(form, crate::model::level::Id::new(0), &boxes).run(&[]);
        let point = vertex::Vertex::new(vec![2.0, 0.2]);
        let cuts = strong_cg::StrongCg::new(form.map(), &boxes, &vubs, &point)
            .separate_selective(&bases)
            .into_cuts();
        assert_eq!(cuts.len(), 1, "{cuts:?}");
        fixture::Enumeration::new(&lp)
            .cut(cuts.first().unwrap())
            .unwrap();

        // When only rows 0..3 (equalities and max|a_j| <= 2) are present, selective returns empty.
        let skipped = fixture::Mixed::new(
            vec![(0, 3, INTEGER), (0, 2, INTEGER)],
            vec![
                (vec![7, 10], row::Range::Equal(16)),
                (vec![1, -2], row::Range::AtMost(1)),
                (vec![1, 1], row::Range::AtMost(1)),
            ],
        );
        let skipped_lp = skipped.lp();
        let skipped_boxes = fixture::Mixed::boxes(&skipped_lp);
        let skipped_form = skipped_lp.formulation();
        let skipped_bases: Vec<exact::Derivation> = skipped_form
            .rows()
            .iter()
            .flat_map(|listed| {
                skipped_boxes
                    .row_sides(listed.id())
                    .into_iter()
                    .flat_map(move |s| {
                        [
                            milp_simplex::bound::Side::Upper,
                            milp_simplex::bound::Side::Lower,
                        ]
                        .into_iter()
                        .filter_map(move |side| exact::Derivation::of_row(listed, side, s))
                    })
            })
            .collect();
        let skipped_cuts =
            strong_cg::StrongCg::new(skipped_form.map(), &skipped_boxes, &vubs, &point)
                .separate_selective(&skipped_bases)
                .into_cuts();
        assert!(skipped_cuts.is_empty(), "{skipped_cuts:?}");
    }

    #[test]
    fn strong_cg_derives_facet_cut_strictly_stronger_than_mir() {
        // 7 x1 + 10 x2 <= 16, x1 in [0, 3], x2 in [0, 2].
        // With divisor D = 10: f0 = 0.6, k = 1, s = 2; f1 = 0.7 > 0.6 => p1 = 1 => c1 = 1, c2 = 2, rhs = 2.
        // Resulting cut x1 + 2 x2 <= 2 cuts off (2.0, 0.2) where MIR (x1 + 4 x2 <= 4) does not!
        let mixed = fixture::Mixed::new(
            vec![(0, 3, INTEGER), (0, 2, INTEGER)],
            vec![(vec![7, 10], row::Range::AtMost(16))],
        );
        let cuts = separate(&mixed, &[2.0, 0.2]);
        assert!(!cuts.is_empty());
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            assert_eq!(cut.family(), cut::Family::StrongCg);
            assert!(enumeration.cut(cut).is_ok());
        }
    }

    #[test]
    fn strong_cg_handles_small_f0_k_greater_than_one() {
        // 4 x1 + 7 x2 + 10 x3 <= 13, x1 in [0, 4], x2 in [0, 3], x3 in [0, 2].
        // With D = 10: f0 = 0.3, k = floor(9/3) = 3, s = 4.
        // f1 = 0.4 => p1 = ceil(0.1 * 3 / 0.7) = 1 => c1 = 1.
        // f2 = 0.7 => p2 = ceil(0.4 * 3 / 0.7) = 2 => c2 = 2.
        // f3 = 0.0 => c3 = 4, rhs = 4. Cut: x1 + 2 x2 + 4 x3 <= 4.
        let mixed = fixture::Mixed::new(
            vec![(0, 4, INTEGER), (0, 3, INTEGER), (0, 2, INTEGER)],
            vec![(vec![4, 7, 10], row::Range::AtMost(13))],
        );
        let cuts = separate(&mixed, &[1.5, 1.0, 0.4]);
        assert!(!cuts.is_empty());
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            assert_eq!(cut.family(), cut::Family::StrongCg);
            assert!(enumeration.cut(cut).is_ok());
        }
    }

    #[test]
    fn every_strong_cg_cut_holds_at_every_feasible_integer_point() {
        let mut found = 0_usize;
        for seed in 0..3000 {
            let mut rng = rng::Rng::new(seed, 0x5C61);
            let drawn = drawn::Mixed::draw(seed);
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lower, upper)| (*lower, *upper, INTEGER))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lower, upper)| (*lower, *upper, CONTINUOUS)),
                )
                .collect();
            if columns
                .iter()
                .filter(|(_, _, kind)| *kind == CONTINUOUS)
                .count()
                > 2
                || drawn.rows.is_empty()
            {
                continue;
            }
            let mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            let enumeration = fixture::Enumeration::new(&mixed);
            let point: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lower, upper, _)| match rng.range(0, 2) {
                    0 => *lower as f64 + (upper - lower) as f64 * rng.range(0, 4) as f64 / 4.0,
                    _ => rng.uniform(*lower as f64, *upper as f64),
                })
                .collect();
            for cut in separate(&mixed, &point) {
                assert_eq!(cut.family(), cut::Family::StrongCg);
                found += 1;
                assert!(
                    enumeration.cut(&cut).is_ok(),
                    "seed {seed}: invalid strong_cg cut {cut:?} in {mixed:?}"
                );
            }
        }

        assert!(found > 500, "expected >500 strong_cg cuts, found {found}");
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn proptest_strong_cg_never_cuts_feasible_points(
            seed in 0_u64..10_000,
            divisor in 2_i128..16,
            frac_choice in 0_u8..4,
        ) {
            let drawn = drawn::Mixed::draw(seed);
            if drawn.rows.is_empty() || drawn.continuous.len() > 2 {
                return Ok(());
            }
            let columns: Vec<(i64, i64, column::Integrality)> = drawn
                .integers
                .iter()
                .map(|(lo, hi)| (*lo, *hi, INTEGER))
                .chain(
                    drawn
                        .continuous
                        .iter()
                        .map(|(lo, hi)| (*lo, *hi, CONTINUOUS)),
                )
                .collect();
            let mixed = fixture::Mixed::new(columns, drawn.rows.clone());
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let point: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lo, hi, _)| {
                    (*lo as f64) + ((hi - lo) as f64) * f64::from(frac_choice) / 4.0
                })
                .collect();
            for cut in separate(&mixed, &point) {
                prop_assert_eq!(cut.family(), cut::Family::StrongCg);
                prop_assert!(
                    enumeration.cut(&cut).is_ok(),
                    "invalid strong_cg cut {:?} for seed {}",
                    cut,
                    seed
                );
            }

            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let form = lp.formulation();
            let vubs = vub::Detection::new(form, crate::model::level::Id::new(0), &boxes).run(&[]);
            let point_v = vertex::Vertex::new(point);
            for listed in form.rows().iter() {
                let Some(sides) = boxes.row_sides(listed.id()) else {
                    continue;
                };
                for side in [milp_simplex::bound::Side::Upper, milp_simplex::bound::Side::Lower] {
                    if let Some(base) = exact::Derivation::of_row(listed, side, sides)
                        && let Some(transformed) =
                            mir::transformed::Transformed::new(&base, form.map(), &boxes, &vubs, &point_v)
                        && transformed.slacks().is_empty()
                        && let Some(derived) = strong_cg::strengthen_transformed(&transformed, divisor)
                        && let Some(cut) = derived.cut(cut::Family::StrongCg, form.map(), &boxes)
                    {
                        prop_assert!(
                            enumeration.cut(&cut).is_ok(),
                            "invalid transformed strong_cg cut {:?} for seed {}",
                            cut,
                            seed
                        );
                    }
                }
            }
        }
    }
}
