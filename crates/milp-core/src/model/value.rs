//! Exact integer and reduced rational objective values, bounds, and hold limits.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

/// Exact value, bound, or hold limit stored as a reduced fraction `numerator / denominator` with
/// positive denominator (`denominator == 1` for integers).
///
/// Whole values compare, hash, and format identically to `i128`. Use `checked_*` methods for
/// fallible exact arithmetic without overflow panics.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Value {
    numerator: i128,
    denominator: i128,
}

impl Value {
    /// Constructs a reduced rational `numerator / denominator`, returning `None` if
    /// `denominator == 0` or sign normalization overflows `i128`.
    pub fn ratio(numerator: i128, denominator: i128) -> Option<Value> {
        let (numerator, denominator) = match denominator.cmp(&0) {
            Ordering::Equal => return None,
            Ordering::Less => (numerator.checked_neg()?, denominator.checked_neg()?),
            Ordering::Greater => (numerator, denominator),
        };
        let divisor = Value::gcd(numerator.unsigned_abs(), denominator.unsigned_abs());
        let divisor = i128::try_from(divisor).ok()?;

        Some(Value {
            numerator: numerator.checked_div(divisor)?,
            denominator: denominator.checked_div(divisor)?,
        })
    }

    /// Returns the integer value if `denominator == 1`, or `None` if fractional.
    pub fn integral(self) -> Option<i128> {
        (self.denominator == 1).then_some(self.numerator)
    }

    /// Returns the reduced numerator.
    pub fn numerator(&self) -> i128 {
        self.numerator
    }

    /// Returns the positive reduced denominator.
    pub fn denominator(&self) -> i128 {
        self.denominator
    }

    /// Returns the greatest integer `<= self`.
    pub fn floor(&self) -> i128 {
        match self.integral() {
            Some(whole) => whole,
            None => self.numerator.div_euclid(self.denominator),
        }
    }

    /// Returns the least integer `>= self`.
    pub fn ceil(&self) -> i128 {
        match self.integral() {
            Some(whole) => whole,
            None => self.numerator.div_euclid(self.denominator) + 1,
        }
    }

    /// Returns a floating-point approximation for steering only.
    pub fn approximate(&self) -> f64 {
        match self.integral() {
            Some(whole) => whole as f64,
            None => self.numerator as f64 / self.denominator as f64,
        }
    }

    /// Returns the absolute value `|self|`.
    pub fn abs(&self) -> Value {
        Value {
            numerator: self.numerator.abs(),
            denominator: self.denominator,
        }
    }

    /// Exact checked addition, returning `None` if the reduced result overflows `i128`.
    pub fn checked_add(&self, other: Value) -> Option<Value> {
        match (self.integral(), other.integral()) {
            (Some(left), Some(right)) => left.checked_add(right).map(Value::from),
            _ => self.fraction_sum(other),
        }
    }

    /// Exact checked subtraction, returning `None` if the reduced result overflows `i128`.
    pub fn checked_sub(&self, other: Value) -> Option<Value> {
        self.checked_add(other.checked_neg()?)
    }

    /// Difference saturating to `i128::MIN` or `i128::MAX` on overflow.
    pub fn saturating_sub(&self, other: Value) -> Value {
        match (self.integral(), other.integral()) {
            (Some(left), Some(right)) => Value::from(left.saturating_sub(right)),
            _ => self
                .checked_sub(other)
                .unwrap_or(Value::from(match self.cmp(&other) {
                    Ordering::Less => i128::MIN,
                    Ordering::Equal | Ordering::Greater => i128::MAX,
                })),
        }
    }

    /// Exact checked multiplication, cross-canceling before multiplying; returns `None` on overflow.
    pub fn checked_mul(&self, other: Value) -> Option<Value> {
        match (self.integral(), other.integral()) {
            (Some(left), Some(right)) => left.checked_mul(right).map(Value::from),
            _ => {
                let across = Value::common(self.numerator, other.denominator)?;
                let back = Value::common(other.numerator, self.denominator)?;

                Value::ratio(
                    (self.numerator / across).checked_mul(other.numerator / back)?,
                    (self.denominator / back).checked_mul(other.denominator / across)?,
                )
            }
        }
    }

    /// Exact checked negation, returning `None` for `i128::MIN`.
    pub fn checked_neg(&self) -> Option<Value> {
        Some(Value {
            numerator: self.numerator.checked_neg()?,
            denominator: self.denominator,
        })
    }

    fn fraction_sum(&self, other: Value) -> Option<Value> {
        let divisor = Value::common(self.denominator, other.denominator)?;
        let left = self.numerator.checked_mul(other.denominator / divisor)?;
        let right = other.numerator.checked_mul(self.denominator / divisor)?;

        Value::ratio(
            left.checked_add(right)?,
            self.denominator.checked_mul(other.denominator / divisor)?,
        )
    }

    fn common(left: i128, right: i128) -> Option<i128> {
        i128::try_from(Value::gcd(left.unsigned_abs(), right.unsigned_abs())).ok()
    }

    fn gcd(left: u128, right: u128) -> u128 {
        milp_exact::integer::gcd_u128(left, right).max(1)
    }

    fn wide(left: i128, right: i128) -> (Ordering, u128, u128) {
        let sign = left.signum() * right.signum();
        let (left, right) = (left.unsigned_abs(), right.unsigned_abs());
        let half = u128::from(u64::MAX);
        let (left_high, left_low) = (left >> 64, left & half);
        let (right_high, right_low) = (right >> 64, right & half);
        let low = left_low * right_low;
        let middle_one = left_high * right_low;
        let middle_two = left_low * right_high;
        let high = left_high * right_high;
        let carry = (low >> 64) + (middle_one & half) + (middle_two & half);
        let low = (low & half) | (carry << 64);
        let high = high + (middle_one >> 64) + (middle_two >> 64) + (carry >> 64);

        (sign.cmp(&0), high, low)
    }
}

impl From<i128> for Value {
    fn from(whole: i128) -> Value {
        Value {
            numerator: whole,
            denominator: 1,
        }
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Value) -> Ordering {
        if let (Some(left), Some(right)) = (self.integral(), other.integral()) {
            return left.cmp(&right);
        }

        let (left_sign, left_high, left_low) = Value::wide(self.numerator, other.denominator);
        let (right_sign, right_high, right_low) = Value::wide(other.numerator, self.denominator);
        let magnitude = (left_high, left_low).cmp(&(right_high, right_low));

        left_sign.cmp(&right_sign).then(match left_sign {
            Ordering::Less => magnitude.reverse(),
            Ordering::Equal | Ordering::Greater => magnitude,
        })
    }
}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// A whole value hashes as its integer, and a run of whole values as a run of integers.
impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.numerator.hash(state);
        if self.integral().is_none() {
            self.denominator.hash(state);
        }
    }

    fn hash_slice<H: Hasher>(data: &[Value], state: &mut H) {
        let whole: Option<Vec<i128>> = data.iter().map(|value| value.integral()).collect();
        match whole {
            Some(whole) => i128::hash_slice(&whole, state),
            None => data.iter().for_each(|value| value.hash(state)),
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.integral() {
            Some(whole) => fmt::Debug::fmt(&whole, formatter),
            None => write!(formatter, "{}/{}", self.numerator, self.denominator),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.integral() {
            Some(whole) => fmt::Display::fmt(&whole, formatter),
            None => write!(formatter, "{}/{}", self.numerator, self.denominator),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::hash::{DefaultHasher, Hash, Hasher};

    use crate::model::value;

    fn hashed(value: &impl Hash) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);

        hasher.finish()
    }

    fn small() -> Vec<(i128, i128)> {
        (-12..=12_i128)
            .flat_map(|numerator| (-6..=6_i128).map(move |denominator| (numerator, denominator)))
            .filter(|(_, denominator)| *denominator != 0)
            .collect()
    }

    #[test]
    fn a_whole_value_is_its_integer() {
        let wholes = [i128::MIN, -7, -1, 0, 1, 123, i128::MAX];
        for left in wholes {
            let value = value::Value::from(left);
            assert_eq!(value.integral(), Some(left));
            assert_eq!(value.floor(), left);
            assert_eq!(value.ceil(), left);
            assert_eq!(hashed(&value), hashed(&left));
            assert_eq!(format!("{value:?}"), format!("{left:?}"));
            assert_eq!(format!("{value}"), format!("{left}"));
            for right in wholes {
                assert_eq!(value.cmp(&value::Value::from(right)), left.cmp(&right));
            }
        }
        let run: Vec<value::Value> = wholes.iter().copied().map(value::Value::from).collect();
        assert_eq!(hashed(&run), hashed(&wholes.to_vec()));
        assert_eq!(
            format!("{:?}", Some(value::Value::from(123))),
            format!("{:?}", Some(123_i128))
        );
    }

    #[test]
    fn fractions_reduce_and_order_by_their_cross_product() {
        assert_eq!(value::Value::ratio(1, 0), None);
        assert_eq!(value::Value::ratio(i128::MIN, -1), None);
        assert_eq!(value::Value::ratio(6, -4), value::Value::ratio(-3, 2));
        assert_eq!(value::Value::ratio(-8, -4), Some(value::Value::from(2)));
        assert_eq!(format!("{:?}", value::Value::ratio(6, -4)), "Some(-3/2)");
        for (left_numerator, left_denominator) in small() {
            let left = value::Value::ratio(left_numerator, left_denominator).unwrap();
            assert!(left.denominator() > 0);
            assert!(value::Value::from(left.floor()) <= left);
            assert!(value::Value::from(left.ceil()) >= left);
            assert!(left.ceil() - left.floor() <= 1);
            for (right_numerator, right_denominator) in small() {
                let right = value::Value::ratio(right_numerator, right_denominator).unwrap();
                let expected = (left_numerator
                    * left_denominator.signum()
                    * right_denominator.abs())
                .cmp(&(right_numerator * right_denominator.signum() * left_denominator.abs()));
                assert_eq!(left.cmp(&right), expected, "{left:?} against {right:?}");
                assert_eq!(left == right, expected == Ordering::Equal);
                if left == right {
                    assert_eq!(hashed(&left), hashed(&right));
                }
                let sum = left.checked_add(right).unwrap();
                assert_eq!(
                    sum,
                    value::Value::ratio(
                        left_numerator * right_denominator + right_numerator * left_denominator,
                        left_denominator * right_denominator
                    )
                    .unwrap()
                );
                assert_eq!(
                    left.checked_sub(right).unwrap(),
                    value::Value::ratio(
                        left_numerator * right_denominator - right_numerator * left_denominator,
                        left_denominator * right_denominator
                    )
                    .unwrap()
                );
                assert_eq!(
                    left.checked_mul(right).unwrap(),
                    value::Value::ratio(
                        left_numerator * right_numerator,
                        left_denominator * right_denominator
                    )
                    .unwrap()
                );
            }
        }
    }

    #[test]
    fn wide_products_order_exactly() {
        let near = value::Value::ratio(i128::MAX, i128::MAX - 1).unwrap();
        let nearer = value::Value::ratio(i128::MAX - 1, i128::MAX - 2).unwrap();
        assert!(near > value::Value::from(1));
        assert!(near < nearer);
        assert!(near.checked_neg().unwrap() > nearer.checked_neg().unwrap());
        assert!(near.checked_neg().unwrap() < value::Value::from(-1));
        assert!(
            value::Value::ratio(i128::MIN + 1, 3).unwrap()
                < value::Value::ratio(i128::MAX, -3).unwrap().abs()
        );
        assert!(value::Value::ratio(i128::MAX, 2).unwrap() > value::Value::from(i128::MAX / 2));
        assert!(value::Value::ratio(i128::MAX, 2).unwrap() < value::Value::from(i128::MAX / 2 + 1));
        assert_eq!(near.checked_add(nearer), None);
        assert_eq!(near.checked_mul(near), None);
        assert_eq!(
            near.checked_mul(nearer),
            value::Value::ratio(i128::MAX, i128::MAX - 2)
        );
        assert_eq!(
            value::Value::from(i128::MAX).checked_add(value::Value::from(1)),
            None
        );
    }

    #[test]
    fn fraction_arithmetic_past_i128_gives_no_value() {
        let first = (1_i128 << 64) + 1;
        let second = (1_i128 << 64) + 3;
        let left = value::Value::ratio(1, first).unwrap();
        let right = value::Value::ratio(1, second).unwrap();
        assert_eq!(left.checked_add(right), None);
        assert_eq!(left.checked_sub(right), None);
        assert_eq!(left.checked_mul(right), None);

        let shared = 1_i128 << 100;
        let third = value::Value::ratio(1, shared).unwrap();
        let fourth = value::Value::ratio(3, shared).unwrap();
        assert_eq!(
            third.checked_add(fourth),
            value::Value::ratio(1, 1_i128 << 98)
        );
        assert_eq!(
            fourth.checked_sub(third),
            value::Value::ratio(1, 1_i128 << 99)
        );
        assert_eq!(
            value::Value::ratio(shared, 3)
                .unwrap()
                .checked_mul(value::Value::ratio(3, shared).unwrap()),
            Some(value::Value::from(1))
        );
        let low = value::Value::ratio(i128::MIN, 3).unwrap();
        assert_eq!(low.checked_neg(), None);
    }
}
