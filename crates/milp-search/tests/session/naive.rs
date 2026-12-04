use num_bigint::BigInt;

use milp_core::lp::record;
use milp_simplex::exact;

// The weak-duality bound of a raised chunk recomputed from its multipliers alone, in exact
// integers over a common power of two: Σ_r min(y_r·L_r, y_r·U_r) + Σ_j min(r_j·l_j, r_j·u_j)
// with r = c − Aᵀy, read from the rows the chunk recorded, not the engine's.
pub struct Naive<'r> {
    raised: &'r record::Raised,
}

impl<'r> Naive<'r> {
    pub fn new(raised: &'r record::Raised) -> Naive<'r> {
        Naive { raised }
    }

    // The bound as a numerator over 2^exponent.
    pub fn bound(&self) -> (BigInt, u32) {
        let common = self
            .raised
            .multipliers()
            .iter()
            .map(|entry| i32::from(entry.exponent))
            .max()
            .unwrap_or(0)
            .max(0);
        let scaled = |numerator: i64, exponent: i16| {
            BigInt::from(numerator) << u32::try_from(common - i32::from(exponent)).unwrap()
        };
        let duals: Vec<BigInt> = self
            .raised
            .rows()
            .iter()
            .map(|recorded| {
                self.raised
                    .multipliers()
                    .iter()
                    .find(|entry| entry.row == recorded.name)
                    .map_or(BigInt::from(0), |entry| {
                        scaled(entry.numerator, entry.exponent)
                    })
            })
            .collect();

        let mut reduced: Vec<BigInt> = vec![BigInt::from(0); self.raised.columns().len()];
        for (column, cost) in self.raised.objective() {
            *reduced.get_mut(*column).unwrap() +=
                BigInt::from(*cost) << u32::try_from(common).unwrap();
        }
        let mut total = BigInt::from(0);
        for (recorded, dual) in self.raised.rows().iter().zip(&duals) {
            total += Naive::least(dual, recorded.range);
            for (column, value) in &recorded.terms {
                *reduced.get_mut(*column).unwrap() -= dual * BigInt::from(*value);
            }
        }
        for (cost, range) in reduced.iter().zip(self.raised.columns()) {
            total += Naive::least(cost, *range);
        }

        (total, u32::try_from(common).unwrap())
    }

    // Whether the recomputed bound equals the one the engine raised, exactly.
    pub fn agrees(&self) -> bool {
        let (numerator, exponent) = self.bound();
        let (recorded, at) = Naive::value(self.raised.value());

        numerator << at == recorded << exponent
    }

    // The bound plus the objective's constant, rounded up onto the level's grid.
    pub fn grid(&self) -> i128 {
        let (numerator, exponent) = self.bound();
        let unit = BigInt::from(1) << exponent;
        let ceiling = match numerator.sign() {
            num_bigint::Sign::Plus => (numerator + &unit - BigInt::from(1)) / &unit,
            num_bigint::Sign::Minus | num_bigint::Sign::NoSign => numerator / &unit,
        };
        let raised = i128::try_from(ceiling).unwrap() + self.raised.offset();
        let width = self.raised.width().unwrap();

        raised.div_euclid(width) * width + i128::from(raised.rem_euclid(width) != 0) * width
    }

    fn least(value: &BigInt, (lower, upper): (i64, i64)) -> BigInt {
        match value.sign() {
            num_bigint::Sign::Minus => value * BigInt::from(upper),
            num_bigint::Sign::NoSign | num_bigint::Sign::Plus => value * BigInt::from(lower),
        }
    }

    fn value(value: exact::Value) -> (BigInt, u32) {
        let magnitude = value
            .magnitude()
            .iter()
            .rev()
            .fold(BigInt::from(0), |total, limb| {
                (total << 64) + BigInt::from(*limb)
            });
        let signed = match value.sign() {
            std::cmp::Ordering::Less => -magnitude,
            std::cmp::Ordering::Equal | std::cmp::Ordering::Greater => magnitude,
        };

        (signed, u32::from(value.exponent()))
    }
}
