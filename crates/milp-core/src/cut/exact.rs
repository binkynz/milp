//! Exact `i128` linear-combination derivation for validated integer cuts.
//!
//! # References
//!
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

use std::collections::BTreeMap;

use milp_simplex::{bound, coefficient, column as engine_column};

use crate::cut;
use crate::cut::{base, pool};
use crate::lp::{boxes, column, map, row, vertex};
use crate::model::column as core_column;
use crate::model::problem;
use crate::model::row as core_row;

/// Integer inequality `Σ a·x ≤ upper` over node LP columns derived exactly in `i128`.
///
/// Every arithmetic step is checked; overflow returns `None` rather than rounding or wrapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    terms: BTreeMap<column::Id, i128>,
    upper: i128,
}

impl Derivation {
    /// Builds a derivation from `(column, coefficient)` terms and right-hand side `upper`.
    ///
    /// Duplicate column terms are summed and resulting zeros dropped. Returns `None` on `i128`
    /// overflow while summing duplicate columns.
    pub fn new(
        terms: impl IntoIterator<Item = (column::Id, i128)>,
        upper: i128,
    ) -> Option<Derivation> {
        let mut terms =
            terms
                .into_iter()
                .try_fold(BTreeMap::new(), |mut merged, (id, value)| {
                    Derivation::accumulate_term(&mut merged, id, value)?;
                    Some(merged)
                })?;
        terms.retain(|_, value| *value != 0);

        Some(Derivation { terms, upper })
    }

    /// Reads one side of a node LP [`row::Row`] as a `≤` derivation from its bound `sides`.
    ///
    /// Returns `None` if the requested `side` is free (unbounded).
    pub fn of_row(
        row: &row::Row,
        side: bound::Side,
        sides: (core_column::Side, core_column::Side),
    ) -> Option<Derivation> {
        Derivation::of_side(
            row.terms()
                .iter()
                .map(|(id, value)| (*id, i128::from(*value))),
            side,
            sides,
        )
    }

    /// Reads one side of problem row `id` over node LP columns at its range in `boxes`.
    ///
    /// Returns `None` if the row or any column is unmapped, or if the requested side is free.
    pub fn of_problem_row(
        problem: &problem::MipProblem,
        id: core_row::Id,
        side: bound::Side,
        boxes: &boxes::Boxes,
    ) -> Option<Derivation> {
        let mut terms = BTreeMap::new();
        let mut upper = 0_i128;
        Derivation::add_problem_row(&mut terms, &mut upper, problem, id, side, 1, boxes)?;
        terms.retain(|_, value| *value != 0);

        Some(Derivation { terms, upper })
    }

    /// Rebuilds a base inequality exactly from `recipe` over `problem` rows and `boxes`.
    ///
    /// Returns `None` if any row or column bound is missing or free, a multiplier is zero, a
    /// negated recipe includes a non-equality row or bound substitution, or arithmetic overflows.
    pub fn of_recipe(
        recipe: &base::BaseRecipe,
        problem: &problem::MipProblem,
        boxes: &boxes::Boxes,
    ) -> Option<Derivation> {
        if recipe.negate() {
            let equalities = recipe.combination().iter().all(|(row, _)| {
                boxes
                    .problem_row_sides(*row)
                    .is_some_and(|sides| match sides {
                        (core_column::Side::Finite(lower), core_column::Side::Finite(upper)) => {
                            lower == upper
                        }
                        _ => false,
                    })
            });
            if !equalities || !recipe.substitutions().is_empty() {
                return None;
            }
        }

        let mut terms = BTreeMap::new();
        let mut upper: i128 = 0;

        for (row, multiplier) in recipe.combination() {
            let (side, factor) = match multiplier.signum() {
                1 => (bound::Side::Upper, i128::from(*multiplier)),
                -1 => (bound::Side::Lower, -i128::from(*multiplier)),
                _ => return None,
            };
            Derivation::add_problem_row(
                &mut terms, &mut upper, problem, *row, side, factor, boxes,
            )?;
        }
        for substitution in recipe.substitutions() {
            let id = boxes.map().column(substitution.column())?;
            let range = boxes.column(id)?;
            let factor = i128::from(substitution.multiplier());
            if factor <= 0 || boxes.column_steering(id).side(substitution.side()) {
                return None;
            }
            let (value, bound) = match substitution.side() {
                bound::Side::Upper => (factor, i128::from(range.upper())),
                bound::Side::Lower => (-factor, -i128::from(range.lower())),
            };
            Derivation::accumulate_term(&mut terms, id, value)?;
            upper = upper.checked_add(bound.checked_mul(factor)?)?;
        }

        if recipe.negate() {
            for value in terms.values_mut() {
                *value = value.checked_neg()?;
            }
            upper = upper.checked_neg()?;
        }
        terms.retain(|_, value| *value != 0);

        Some(Derivation { terms, upper })
    }

    /// Returns the exact `i128` right-hand side `upper`.
    pub fn upper(&self) -> i128 {
        self.upper
    }

    /// Returns the coefficient of column `id`, or `0` if absent.
    pub fn coefficient(&self, id: column::Id) -> i128 {
        self.terms.get(&id).copied().unwrap_or(0)
    }

    /// Iterates over nonzero `(column, coefficient)` terms in canonical column order.
    pub fn terms(&self) -> impl Iterator<Item = (column::Id, i128)> + '_ {
        self.terms.iter().map(|(id, value)| (*id, *value))
    }

    /// Returns the number of nonzero terms.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Returns whether the derivation has no nonzero terms.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Computes `factor * self` exactly, returning `None` on `i128` overflow.
    pub fn scale(&self, factor: i128) -> Option<Derivation> {
        if factor == 0 {
            return Some(Derivation {
                terms: BTreeMap::new(),
                upper: 0,
            });
        }
        let terms = self
            .terms
            .iter()
            .map(|(id, value)| Some((*id, value.checked_mul(factor)?)))
            .collect::<Option<BTreeMap<column::Id, i128>>>()?;
        let upper = self.upper.checked_mul(factor)?;

        Some(Derivation { terms, upper })
    }

    /// Computes `self + factor * other` exactly, returning `None` on overflow.
    pub fn plus(&self, other: &Derivation, factor: i128) -> Option<Derivation> {
        let mut terms = self.terms.clone();
        for (id, value) in other.terms() {
            Derivation::accumulate_term(&mut terms, id, value.checked_mul(factor)?)?;
        }
        terms.retain(|_, value| *value != 0);
        let upper = self.upper.checked_add(other.upper.checked_mul(factor)?)?;

        Some(Derivation { terms, upper })
    }

    fn accumulate_term(
        terms: &mut BTreeMap<column::Id, i128>,
        id: column::Id,
        delta: i128,
    ) -> Option<()> {
        let entry: &mut i128 = terms.entry(id).or_insert(0);
        *entry = entry.checked_add(delta)?;
        Some(())
    }

    fn add_problem_row(
        terms: &mut BTreeMap<column::Id, i128>,
        upper: &mut i128,
        problem: &problem::MipProblem,
        id: core_row::Id,
        side: bound::Side,
        factor: i128,
        boxes: &boxes::Boxes,
    ) -> Option<()> {
        let row = problem.rows().get(id)?;
        let (lower_side, upper_side) = boxes.problem_row_sides(id)?;
        let (negate_terms, bound) = match (side, lower_side, upper_side) {
            (bound::Side::Upper, _, core_column::Side::Finite(bound)) => (false, i128::from(bound)),
            (bound::Side::Lower, core_column::Side::Finite(bound), _) => {
                (true, i128::from(bound).checked_neg()?)
            }
            _ => return None,
        };
        for (column, coeff) in row.terms() {
            let mapped = boxes.map().column(*column)?;
            let signed = if negate_terms {
                i128::from(*coeff).checked_neg()?
            } else {
                i128::from(*coeff)
            };
            Derivation::accumulate_term(terms, mapped, signed.checked_mul(factor)?)?;
        }
        *upper = upper.checked_add(bound.checked_mul(factor)?)?;
        Some(())
    }

    /// Converts this derivation into an engine-admissible [`cut::Cut`] tagged with `family`.
    ///
    /// Divides by the GCD of coefficients (rounding `upper` down when every column is integer,
    /// otherwise dividing only when exact) and checks simplex coefficient and bound magnitude
    /// limits. Returns `None` if empty or out of engine limits.
    pub fn cut(
        &self,
        family: cut::Family,
        map: &map::Map,
        boxes: &boxes::Boxes,
    ) -> Option<cut::Cut> {
        let divisor = self
            .terms
            .values()
            .fold(0_i128, |divisor, value| Derivation::gcd(divisor, *value));
        if divisor == 0 {
            return None;
        }
        let integral = self
            .terms
            .keys()
            .all(|id| map.integrality(*id) == Some(core_column::Integrality::Integer));
        let divisor = match (integral, self.upper.rem_euclid(divisor) == 0) {
            (true, _) | (false, true) => divisor,
            (false, false) => 1,
        };

        let terms = self
            .terms
            .iter()
            .map(|(id, value)| {
                let reduced = i64::try_from(value / divisor).ok()?;
                coefficient::Coefficient::try_from(reduced).ok()?;
                Some((*id, reduced))
            })
            .collect::<Option<Vec<_>>>()?;
        let upper = i64::try_from(self.upper.div_euclid(divisor)).ok()?;
        if upper.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs() {
            return None;
        }

        Some(cut::Cut::new(
            terms,
            upper,
            family,
            pool::Proof::Legacy {
                boxes: boxes.validity(),
            },
        ))
    }

    /// Converts an overflowing exact `i128` derivation into a strictly implied, engine-admissible
    /// [`cut::Cut`] via exact bound-safe scaling (Cornuéjols, Margot and Nannicini 2013).
    ///
    /// Divides every term by an exact integer divisor `d >= 2` chosen to fit below `target_max`,
    /// rounding each coefficient toward the side whose finite non-steering column bound is nearest
    /// to `point` and shifting `upper` by `-r_j * bound_j` in exact `i128`. Returns `None` if any
    /// rounded term lacks a finite non-steering bound on the required side, if arithmetic overflows,
    /// or if the scaled cut is empty or still outside engine limits.
    pub fn relaxed_cut(
        &self,
        family: cut::Family,
        map: &map::Map,
        boxes: &boxes::Boxes,
        point: &vertex::Vertex,
        target_max: i128,
    ) -> Option<cut::Cut> {
        self.relaxed_cut_traced(family, map, boxes, point, target_max)
            .map(|(cut, _)| cut)
    }

    pub(crate) fn relaxed_cut_traced(
        &self,
        family: cut::Family,
        map: &map::Map,
        boxes: &boxes::Boxes,
        point: &vertex::Vertex,
        target_max: i128,
    ) -> Option<(cut::Cut, RelaxedTrace)> {
        if target_max <= 0 || self.terms.is_empty() {
            return None;
        }
        let max_coeff = self
            .terms
            .values()
            .map(|value| value.unsigned_abs())
            .max()
            .unwrap_or(0);
        let target_u128 = u128::try_from(target_max).ok()?;
        let mut divisor = max_coeff.div_ceil(target_u128).max(2);
        // Also ensure `|a_j / d| * |bound|` stays comfortably within `Bounds::LIMIT` so simplex
        // activity checks accept the cut even on columns with large steering boxes.
        let safe_activity = u128::try_from(engine_column::Bounds::LIMIT).ok()?
            / u128::try_from(self.terms.len().max(1)).ok()?
            / 4;
        if safe_activity > 0 {
            for (id, value) in &self.terms {
                let bounds = boxes.column(*id)?;
                let steering = boxes.column_steering(*id);
                let max_bound = [
                    (!steering.lower).then_some(bounds.lower().unsigned_abs()),
                    (!steering.upper).then_some(bounds.upper().unsigned_abs()),
                ]
                .into_iter()
                .flatten()
                .max()
                .unwrap_or(0);
                let prod = value.unsigned_abs().saturating_mul(u128::from(max_bound));
                if prod > safe_activity {
                    divisor = divisor.max(prod.div_ceil(safe_activity));
                }
            }
        }
        let d = i128::try_from(divisor).ok()?;
        if d <= 1 {
            return None;
        }

        let mut scaled_terms: Vec<(column::Id, i128)> = Vec::with_capacity(self.terms.len());
        let mut bounds: Vec<(column::Id, bound::Side, i64)> = Vec::new();
        let mut relaxed_upper = self.upper;
        for (&id, &coeff) in &self.terms {
            let (lower_side, upper_side) = boxes.column_sides(id)?;
            let steering = boxes.column_steering(id);
            let finite_lower = match (!steering.lower, lower_side) {
                (true, core_column::Side::Finite(lo)) => Some(lo),
                _ => None,
            };
            let finite_upper = match (!steering.upper, upper_side) {
                (true, core_column::Side::Finite(hi)) => Some(hi),
                _ => None,
            };
            let q_lo = coeff.div_euclid(d);
            let r_lo = coeff.checked_sub(q_lo.checked_mul(d)?)?;
            if r_lo == 0 {
                if q_lo != 0 {
                    scaled_terms.push((id, q_lo));
                }
                continue;
            }
            let q_hi = q_lo.checked_add(1)?;
            let r_hi = r_lo.checked_sub(d)?;
            let val = point.value(id);
            // Choose floor (`r_lo > 0`, uses finite lower bound) or ceil (`r_hi < 0`, uses finite
            // upper bound) to minimize exact relaxation slack `|r| * |x* - bound|` at `point`.
            let use_lower = match (finite_lower, finite_upper) {
                (Some(lo), Some(hi)) => {
                    let loss_lo = (r_lo as f64) * (val - lo as f64).max(0.0);
                    let loss_hi = ((-r_hi) as f64) * (hi as f64 - val).max(0.0);
                    loss_lo <= loss_hi
                }
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => return None,
            };
            let (q, r, side, bound_val) = match use_lower {
                true => (q_lo, r_lo, bound::Side::Lower, finite_lower?),
                false => (q_hi, r_hi, bound::Side::Upper, finite_upper?),
            };
            bounds.push((id, side, bound_val));
            // `d * q * x = coeff * x - r * x <= coeff * x - r * bound_val`.
            relaxed_upper = relaxed_upper.checked_sub(r.checked_mul(i128::from(bound_val))?)?;
            if q != 0 {
                scaled_terms.push((id, q));
            }
        }
        let cut = Derivation::finalize_relaxed(scaled_terms, relaxed_upper, d, family, map, boxes)?;

        Some((cut, RelaxedTrace { divisor: d, bounds }))
    }

    pub(crate) fn apply_relaxed_trace(
        &self,
        family: cut::Family,
        map: &map::Map,
        boxes: &boxes::Boxes,
        trace: &RelaxedTrace,
    ) -> Option<cut::Cut> {
        let d = trace.divisor();
        if d <= 1 || self.terms.is_empty() {
            return None;
        }
        let mut scaled_terms: Vec<(column::Id, i128)> = Vec::with_capacity(self.terms.len());
        let mut relaxed_upper = self.upper;
        for (&id, &coeff) in &self.terms {
            let q_lo = coeff.div_euclid(d);
            let r_lo = coeff.checked_sub(q_lo.checked_mul(d)?)?;
            if r_lo == 0 {
                if q_lo != 0 {
                    scaled_terms.push((id, q_lo));
                }
                continue;
            }
            let pos = trace
                .bounds()
                .binary_search_by_key(&id, |(col, ..)| *col)
                .ok()?;
            let &(_, side, bound_val) = trace.bounds().get(pos)?;
            let (lower_side, upper_side) = boxes.column_sides(id)?;
            let steering = boxes.column_steering(id);
            let holds = match side {
                bound::Side::Lower => {
                    !steering.lower && lower_side == core_column::Side::Finite(bound_val)
                }
                bound::Side::Upper => {
                    !steering.upper && upper_side == core_column::Side::Finite(bound_val)
                }
            };
            if !holds {
                return None;
            }
            let (q, r) = match side {
                bound::Side::Lower => (q_lo, r_lo),
                bound::Side::Upper => (q_lo.checked_add(1)?, r_lo.checked_sub(d)?),
            };
            relaxed_upper = relaxed_upper.checked_sub(r.checked_mul(i128::from(bound_val))?)?;
            if q != 0 {
                scaled_terms.push((id, q));
            }
        }

        Derivation::finalize_relaxed(scaled_terms, relaxed_upper, d, family, map, boxes)
    }

    fn finalize_relaxed(
        scaled_terms: Vec<(column::Id, i128)>,
        relaxed_upper: i128,
        d: i128,
        family: cut::Family,
        map: &map::Map,
        boxes: &boxes::Boxes,
    ) -> Option<cut::Cut> {
        if scaled_terms.is_empty() {
            return None;
        }
        let integral = scaled_terms
            .iter()
            .all(|(id, _)| map.integrality(*id) == Some(core_column::Integrality::Integer));
        let final_upper_i128 = match integral {
            true => relaxed_upper.div_euclid(d),
            false => relaxed_upper.checked_add(d.checked_sub(1)?)?.div_euclid(d),
        };
        let gcd = scaled_terms
            .iter()
            .fold(0_i128, |acc, (_, v)| Derivation::gcd(acc, *v));
        if gcd == 0 {
            return None;
        }
        let div = match (integral, final_upper_i128.rem_euclid(gcd) == 0) {
            (true, _) | (false, true) => gcd,
            (false, false) => 1,
        };
        let terms = scaled_terms
            .into_iter()
            .map(|(id, v)| {
                let reduced = i64::try_from(v / div).ok()?;
                coefficient::Coefficient::try_from(reduced).ok()?;
                Some((id, reduced))
            })
            .collect::<Option<Vec<_>>>()?;
        let upper = i64::try_from(final_upper_i128.div_euclid(div)).ok()?;
        if upper.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs() {
            return None;
        }

        Some(cut::Cut::new(
            terms,
            upper,
            family,
            pool::Proof::Legacy {
                boxes: boxes.validity(),
            },
        ))
    }

    fn of_side(
        terms: impl IntoIterator<Item = (column::Id, i128)>,
        side: bound::Side,
        (lower, upper): (core_column::Side, core_column::Side),
    ) -> Option<Derivation> {
        match (side, lower, upper) {
            (bound::Side::Upper, _, core_column::Side::Finite(upper)) => {
                Derivation::new(terms, i128::from(upper))
            }
            (bound::Side::Lower, core_column::Side::Finite(lower), _) => Derivation::new(
                terms.into_iter().map(|(id, value)| (id, -value)),
                -i128::from(lower),
            ),
            (bound::Side::Upper, _, core_column::Side::Free)
            | (bound::Side::Lower, core_column::Side::Free, _) => None,
        }
    }

    fn gcd(left: i128, right: i128) -> i128 {
        i128::try_from(milp_exact::integer::gcd_i128(left, right)).unwrap_or(1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RelaxedTrace {
    divisor: i128,
    bounds: Vec<(column::Id, bound::Side, i64)>,
}

impl RelaxedTrace {
    pub(crate) fn divisor(&self) -> i128 {
        self.divisor
    }

    pub(crate) fn bounds(&self) -> &[(column::Id, bound::Side, i64)] {
        &self.bounds
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::{bound, row};

    use crate::cut::{base, exact, fixture};
    use crate::lp::vertex;
    use crate::model::column;
    use crate::model::row as core_row;

    const INTEGER: column::Integrality = column::Integrality::Integer;

    // x1, x2 integer in [0, 3]; row 0 is x1 + x2 ≤ 3, row 1 is x1 − x2 = 1.
    fn program() -> fixture::Mixed {
        fixture::Mixed::new(
            vec![(0, 3, INTEGER), (0, 3, INTEGER)],
            vec![
                (vec![1, 1], row::Range::AtMost(3)),
                (vec![1, -1], row::Range::Equal(1)),
            ],
        )
    }

    fn rebuilt(mixed: &fixture::Mixed, recipe: &base::BaseRecipe) -> Option<exact::Derivation> {
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);

        exact::Derivation::of_recipe(recipe, lp.formulation().problem(), &boxes)
    }

    // Negating x1 + x2 ≤ 3 gives x1 + x2 ≥ 3, which cuts off (0, 0): a rebuilt side has no slack to
    // carry the negation, so only an equality may be negated.
    #[test]
    fn negating_a_combination_with_an_inequality_side_is_dropped() {
        let mixed = program();
        let inequality = core_row::Id::new(0);
        let equality = core_row::Id::new(1);

        for combination in [
            vec![(inequality, 1)],
            vec![(inequality, -1)],
            vec![(inequality, 2), (equality, 1)],
            vec![(equality, -3), (inequality, 1)],
        ] {
            let recipe = base::BaseRecipe::new(combination.clone(), Vec::new(), true);
            assert_eq!(rebuilt(&mixed, &recipe), None, "{combination:?}");
        }

        let negated = base::BaseRecipe::new(vec![(inequality, 1)], Vec::new(), true);
        let proposed = fixture::Proposed::new(BTreeMap::from([
            (base::BasePurpose::Ceiling, vec![negated.clone()]),
            (base::BasePurpose::Aggregation, vec![negated.clone()]),
            (base::BasePurpose::ZeroHalf, vec![negated.clone()]),
            (base::BasePurpose::ConflictRows, vec![negated.clone()]),
            (base::BasePurpose::VubOrder, vec![negated]),
        ]));
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in proposed.cuts(&mixed, &vertex::Vertex::new(vec![0.5, 0.5])) {
            enumeration.cut(&cut).unwrap();
        }
    }

    // A combination of equalities negates to its multipliers flipped; with a substitution the
    // substituted bound is an inequality, so the negation is dropped.
    #[test]
    fn negating_equalities_flips_the_multipliers_unless_a_bound_is_substituted() {
        let mixed = program();
        let equality = core_row::Id::new(1);

        let negated = rebuilt(
            &mixed,
            &base::BaseRecipe::new(vec![(equality, 2)], Vec::new(), true),
        )
        .unwrap();
        assert_eq!(
            Some(negated.clone()),
            rebuilt(&mixed, &base::BaseRecipe::row(equality, -2))
        );
        fixture::Enumeration::new(&mixed)
            .derivation(&negated)
            .unwrap();

        let substituted = base::BaseRecipe::new(
            vec![(equality, 1)],
            vec![base::Substitution::new(
                column::Id::new(0),
                bound::Side::Upper,
                1,
            )],
            true,
        );
        assert_eq!(rebuilt(&mixed, &substituted), None);
    }

    #[test]
    fn of_recipe_cancels_terms_substitutes_and_matches_plus() {
        let mixed = program();
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let row0 = core_row::Id::new(0);
        let row1 = core_row::Id::new(1);
        let core_x0 = column::Id::new(0);
        let core_x1 = column::Id::new(1);
        let x0 = boxes.map().column(core_x0).unwrap();
        let x1 = boxes.map().column(core_x1).unwrap();

        // (x0 + x1 <= 3) + (x0 - x1 = 1) + (x1 <= 3) = 2*x0 + x1 <= 7, and without sub = 2*x0 <= 4.
        let cancel_recipe = base::BaseRecipe::new(vec![(row0, 1), (row1, 1)], Vec::new(), false);
        let canceled = rebuilt(&mixed, &cancel_recipe).unwrap();
        assert_eq!(canceled.upper(), 4);
        assert_eq!(canceled.coefficient(x0), 2);
        assert_eq!(canceled.coefficient(x1), 0);
        assert_eq!(canceled.len(), 1);

        let problem = mixed.problem();
        let d0 =
            exact::Derivation::of_problem_row(&problem, row0, bound::Side::Upper, &boxes).unwrap();
        let d1 =
            exact::Derivation::of_problem_row(&problem, row1, bound::Side::Upper, &boxes).unwrap();
        assert_eq!(canceled, d0.plus(&d1, 1).unwrap());

        let with_sub = base::BaseRecipe::new(
            vec![(row0, 1), (row1, 1)],
            vec![base::Substitution::new(core_x1, bound::Side::Upper, 1)],
            false,
        );
        let derived = rebuilt(&mixed, &with_sub).unwrap();
        assert_eq!(derived.upper(), 7);
        assert_eq!(derived.coefficient(x0), 2);
        assert_eq!(derived.coefficient(x1), 1);
    }

    #[test]
    fn relaxed_cut_is_exact_on_mixed_and_semi_bounded_columns() {
        let mixed = program();
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let x0 = boxes.map().column(column::Id::new(0));
        let x1 = boxes.map().column(column::Id::new(1));
        assert!(x0.is_some() && x1.is_some());
        let (Some(x0), Some(x1)) = (x0, x1) else {
            return;
        };
        let point = vertex::Vertex::new(vec![1.5, 1.5]);

        // Huge derivation equivalent to `2 * (10^9) * x0 + 3 * (10^9) * x1 <= 6 * 10^9 + 1`:
        // exceeds coefficient limit for direct `cut`, so `relaxed_cut` must produce a sound cut
        // admitting every feasible integer/continuous solution of `program()`.
        let large_a = 2_000_000_003_i128;
        let large_b = 3_000_000_005_i128;
        let rhs = 6_000_000_009_i128;
        let big = exact::Derivation::new([(x0, large_a), (x1, large_b)], rhs);
        assert!(big.is_some());
        let Some(big) = big else {
            return;
        };
        let cut = big.relaxed_cut(
            crate::cut::Family::Gomory,
            map,
            &boxes,
            &point,
            1_i128 << 16,
        );
        assert!(cut.is_some());
        let Some(cut) = cut else {
            return;
        };
        // Verify every integer grid point satisfying `big` also satisfies `cut`.
        for v0 in 0_i128..=3 {
            for v1 in 0_i128..=3 {
                if large_a * v0 + large_b * v1 <= rhs {
                    let act: i128 = cut
                        .terms()
                        .iter()
                        .map(|&(id, c)| i128::from(c) * if id == x0 { v0 } else { v1 })
                        .sum();
                    assert!(
                        act <= i128::from(cut.upper()),
                        "relaxed cut rejected feasible ({v0}, {v1}): {act} > {}",
                        cut.upper()
                    );
                }
            }
        }
    }

    #[test]
    fn cut_and_relaxed_cut_reject_i64_min_upper_without_overflow() {
        let mixed = program();
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let x0 = boxes.map().column(column::Id::new(0));
        assert!(x0.is_some());
        let Some(x0) = x0 else {
            return;
        };
        let point = vertex::Vertex::new(vec![1.5, 1.5]);

        let min_upper = exact::Derivation::new([(x0, 1)], i128::from(i64::MIN));
        assert!(min_upper.is_some());
        let Some(min_upper) = min_upper else {
            return;
        };
        assert_eq!(min_upper.cut(crate::cut::Family::Gomory, map, &boxes), None);

        let scaled_min_upper = exact::Derivation::new([(x0, 2)], i128::from(i64::MIN) * 2);
        assert!(scaled_min_upper.is_some());
        let Some(scaled_min_upper) = scaled_min_upper else {
            return;
        };
        assert_eq!(
            scaled_min_upper.relaxed_cut(
                crate::cut::Family::Gomory,
                map,
                &boxes,
                &point,
                1_i128 << 16,
            ),
            None
        );
    }

    #[test]
    fn scale_and_relaxed_cut_traced_replay_exact_cut() {
        let mixed = program();
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let x0 = boxes.map().column(column::Id::new(0)).unwrap();
        let x1 = boxes.map().column(column::Id::new(1)).unwrap();
        let point = vertex::Vertex::new(vec![1.5, 1.5]);

        let large_a = (1_i128 << 66) + 3;
        let large_b = (1_i128 << 67) + 5;
        let rhs = (1_i128 << 68) + 9;
        let base = exact::Derivation::new([(x0, large_a), (x1, large_b)], rhs).unwrap();
        let scaled = base.scale(3).unwrap();
        assert_eq!(scaled.upper(), rhs * 3);
        assert_eq!(scaled.cut(crate::cut::Family::Gomory, map, &boxes), None);

        let (cut, trace) = scaled
            .relaxed_cut_traced(
                crate::cut::Family::Gomory,
                map,
                &boxes,
                &point,
                1_i128 << 16,
            )
            .unwrap();
        let replayed = scaled
            .apply_relaxed_trace(crate::cut::Family::Gomory, map, &boxes, &trace)
            .unwrap();
        assert_eq!(cut, replayed);
    }

    #[test]
    fn relaxed_cut_traced_handles_semi_bounded_steering_columns() {
        let mixed = fixture::Mixed::new(
            vec![
                (0, 5, crate::model::column::Integrality::Integer),
                (0, 3, crate::model::column::Integrality::Integer),
            ],
            vec![(vec![1, 1], milp_simplex::row::Range::AtMost(5))],
        )
        .freed(vec![(0, milp_simplex::bound::Side::Upper)]);
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let x0 = boxes.map().column(column::Id::new(0)).unwrap();
        let x1 = boxes.map().column(column::Id::new(1)).unwrap();
        let point = vertex::Vertex::new(vec![1.5, 1.5]);

        let deriv =
            exact::Derivation::new([(x0, 1_i128 << 20), (x1, (1_i128 << 20) + 1)], 1_i128 << 22)
                .unwrap();
        let (cut, trace) = deriv
            .relaxed_cut_traced(
                crate::cut::Family::Gomory,
                map,
                &boxes,
                &point,
                1_i128 << 16,
            )
            .unwrap();
        let replayed = deriv
            .apply_relaxed_trace(crate::cut::Family::Gomory, map, &boxes, &trace)
            .unwrap();
        assert_eq!(cut, replayed);
        assert!(
            cut.terms()
                .iter()
                .all(|&(_, coeff)| coeff.abs() <= 1_i64 << 20)
        );
    }
}
