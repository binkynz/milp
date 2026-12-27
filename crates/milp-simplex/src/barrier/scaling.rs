//! Power-of-two equilibration of the standard form and normalisation of its cost and right side.
//!
//! # References
//!
//! - Daniel Ruiz (2001). A scaling algorithm to equilibrate both rows and columns norms in matrices. Rutherford Appleton Laboratory Technical Report RAL-TR-2001-034.

use milp_core::index::Key as _;

use super::coord::EqIdx;
use super::{form, kernel};
use crate::{scale, session, sparse};

const SITE: &&str = &"barrier::scaling";

// Geometric passes; later ones change few exponents.
const PASSES: u32 = 8;

/// Row and column factors with the units of the primal and dual vectors.
#[derive(Clone, Debug, Default)]
pub(super) struct Scale {
    rows: Vec<f64>,
    columns: Vec<f64>,
    // The iterations see `rhs_unit · b` and `cost_unit · c`.
    rhs_unit: f64,
    cost_unit: f64,
}

impl Scale {
    /// Geometric passes followed by one that brings every column's largest entry near one.
    pub(super) fn equilibrate(
        by_column: &sparse::Lines<EqIdx, f64>,
        rows: u32,
    ) -> Result<Scale, session::InvariantError> {
        let mut scale = Scale {
            rows: vec![1.0; rows as usize],
            columns: vec![1.0; by_column.count() as usize],
            rhs_unit: 1.0,
            cost_unit: 1.0,
        };
        for _ in 0..PASSES {
            scale.pass(by_column, |least, most| (least * most).sqrt())?;
        }
        scale.pass(by_column, |_, most| most)?;
        Ok(scale)
    }

    // Divides every row, then every column, by the power of two nearest `target` of its range.
    fn pass(
        &mut self,
        by_column: &sparse::Lines<EqIdx, f64>,
        target: impl Fn(f64, f64) -> f64,
    ) -> Result<(), session::InvariantError> {
        let empty = (f64::INFINITY, 0.0_f64);
        let widen = |range: &mut (f64, f64), size: f64| {
            if size > 0.0 {
                *range = (range.0.min(size), range.1.max(size));
            }
        };
        let factor = |range: (f64, f64)| {
            if range.1 > 0.0 {
                reciprocal(target(range.0, range.1))
            } else {
                1.0
            }
        };

        let mut spans = vec![empty; self.rows.len()];
        for (column, &own) in (0_u32..).zip(&self.columns) {
            for (row, value) in by_column.line(column).into_iter().flatten() {
                widen(
                    kernel::at_mut(&mut spans, row.slot(), SITE)?,
                    value.abs() * own,
                );
            }
        }
        for (row, &span) in self.rows.iter_mut().zip(&spans) {
            *row = factor(span);
        }
        for (column, own) in (0_u32..).zip(&mut self.columns) {
            let mut span = empty;
            for (row, value) in by_column.line(column).into_iter().flatten() {
                widen(
                    &mut span,
                    value.abs() * kernel::at(&self.rows, row.slot(), SITE)?,
                );
            }
            *own = factor(span);
        }
        Ok(())
    }

    /// Picks units that bring the largest scaled cost, right-hand side, and finite upper bound
    /// to about one.
    pub(super) fn normalise(&mut self, cost: &[f64], rhs: &[f64], domains: &[form::Domain]) {
        let unit = |largest: f64| {
            if largest > 0.0 {
                reciprocal(largest)
            } else {
                1.0
            }
        };

        let cost_max = cost
            .iter()
            .zip(&self.columns)
            .fold(0.0, |most: f64, (value, factor)| {
                most.max((value * factor).abs())
            });
        let rhs_max = rhs
            .iter()
            .zip(&self.rows)
            .fold(0.0, |most: f64, (value, factor)| {
                most.max((value * factor).abs())
            });
        let primal_max =
            domains
                .iter()
                .zip(&self.columns)
                .fold(rhs_max, |most: f64, (domain, factor)| match domain {
                    form::Domain::Boxed(upper) => most.max(upper / factor),
                    _ => most,
                });

        self.cost_unit = unit(cost_max);
        self.rhs_unit = unit(primal_max);
    }

    pub(super) fn matrix(
        &self,
        by_column: &sparse::Lines<EqIdx, f64>,
    ) -> Result<sparse::Lines<EqIdx, f64>, session::InvariantError> {
        let mut lines = Vec::with_capacity(self.columns.len());
        for (column, own) in (0_u32..).zip(&self.columns) {
            let mut line = Vec::new();
            for (row, value) in by_column.line(column).into_iter().flatten() {
                line.push((row, value * own * kernel::at(&self.rows, row.slot(), SITE)?));
            }
            lines.push(line);
        }
        Ok(sparse::Lines::from_lines(lines))
    }

    pub(super) fn vectors(&self, cost: &mut [f64], rhs: &mut [f64], domains: &mut [form::Domain]) {
        for ((cost, domain), own) in cost.iter_mut().zip(domains).zip(&self.columns) {
            *cost *= own * self.cost_unit;
            if let form::Domain::Boxed(upper) = domain {
                *upper *= self.rhs_unit / own;
            }
        }
        for (rhs, own) in rhs.iter_mut().zip(&self.rows) {
            *rhs *= own * self.rhs_unit;
        }
    }

    /// Factors turning scaled primal values into unscaled ones.
    pub(super) fn primal(&self) -> impl Iterator<Item = f64> + '_ {
        self.columns.iter().map(|own| own / self.rhs_unit)
    }

    /// Factors turning scaled multipliers into unscaled ones.
    pub(super) fn dual(&self) -> impl Iterator<Item = f64> + '_ {
        self.rows.iter().map(|own| own / self.cost_unit)
    }
}

// The power of two nearest `1 / size` on a log scale, so scaling never rounds.
fn reciprocal(size: f64) -> f64 {
    scale::Scaling::power(-(size.log2().round().clamp(-900.0, 900.0) as i32))
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::barrier::coord::EqIdx;
    use crate::barrier::{form, kernel, scaling};
    use crate::sparse;

    fn spread(magnitude: i32) -> sparse::Lines<EqIdx, f64> {
        let wide = 10.0_f64.powi(magnitude);
        let line =
            |entries: [(u32, f64); 2]| entries.map(|(row, value)| (EqIdx::from_slot(row), value));

        sparse::Lines::from_lines([
            line([(0, 1.0), (1, wide)]),
            line([(1, 3.0 * wide), (2, 1.0 / wide)]),
            line([(0, -7.0), (2, 1.0)]),
        ])
    }

    #[test]
    fn factors_are_powers_of_two_and_bring_columns_near_one_at_every_magnitude() {
        for magnitude in [0, 2, 4, 6] {
            let matrix = spread(magnitude);
            let scale = scaling::Scale::equilibrate(&matrix, 3).unwrap();
            let scaled = scale.matrix(&matrix).unwrap();

            for factor in scale.rows.iter().chain(&scale.columns) {
                assert_eq!(factor.log2().fract(), 0.0, "1e{magnitude}: {factor}");
            }
            for column in 0..3 {
                let values: Vec<f64> = scaled.line(column).unwrap().map(|entry| entry.1).collect();
                let largest = kernel::largest(&values);

                assert!((0.7..1.5).contains(&largest), "1e{magnitude}: {largest}");
            }
        }
    }

    #[test]
    fn units_bring_cost_and_right_side_near_one_and_come_back_out() {
        let matrix = spread(3);
        let mut scale = scaling::Scale::equilibrate(&matrix, 3).unwrap();
        let mut cost = vec![5e5, -20.0, 0.0];
        let mut rhs = vec![0.0, 3e7, 1.0];
        let mut domains = vec![form::Domain::Boxed(640.0), form::Domain::Nonnegative];
        scale.normalise(&cost, &rhs, &domains);
        scale.vectors(&mut cost, &mut rhs, &mut domains);

        assert!((0.5..2.0).contains(&kernel::largest(&cost)), "{cost:?}");
        assert!((0.5..2.0).contains(&kernel::largest(&rhs)), "{rhs:?}");
        let Some(&form::Domain::Boxed(upper)) = domains.first() else {
            panic!("{domains:?}");
        };
        assert_eq!(upper * scale.primal().next().unwrap(), 640.0);
    }

    #[test]
    fn empty_lines_keep_unit_factors() {
        let matrix: sparse::Lines<EqIdx, f64> = sparse::Lines::from_lines([Vec::new()]);
        let mut scale = scaling::Scale::equilibrate(&matrix, 2).unwrap();
        scale.normalise(&[0.0], &[0.0, 0.0], &[]);

        assert_eq!(scale.primal().collect::<Vec<f64>>(), [1.0]);
        assert_eq!(scale.dual().collect::<Vec<f64>>(), [1.0, 1.0]);
    }

    #[test]
    fn normalise_includes_boxed_upper_bounds() {
        let matrix: sparse::Lines<EqIdx, f64> =
            sparse::Lines::from_lines([vec![(EqIdx::from_slot(0), 1.0)]]);
        let mut scale = scaling::Scale::equilibrate(&matrix, 1).unwrap();
        let mut cost = vec![1.0];
        let mut rhs = vec![0.0];
        let mut domains = vec![form::Domain::Boxed(1e8)];
        scale.normalise(&cost, &rhs, &domains);
        scale.vectors(&mut cost, &mut rhs, &mut domains);
        let Some(&form::Domain::Boxed(upper)) = domains.first() else {
            panic!("{domains:?}");
        };
        assert!((0.5..2.0).contains(&upper), "{upper:?}");
        assert_eq!(upper * scale.primal().next().unwrap(), 1e8);
    }
}
