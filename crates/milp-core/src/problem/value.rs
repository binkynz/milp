//! Exact integer and reduced rational objective values, bounds, and hold limits.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use milp_exact::integer;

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
    /// Exact additive identity (`0`).
    pub const ZERO: Value = Value {
        numerator: 0,
        denominator: 1,
    };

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
    pub const fn integral(self) -> Option<i128> {
        if self.denominator == 1 {
            Some(self.numerator)
        } else {
            None
        }
    }

    /// Returns the reduced numerator.
    pub const fn numerator(&self) -> i128 {
        self.numerator
    }

    /// Returns the positive reduced denominator.
    pub const fn denominator(&self) -> i128 {
        self.denominator
    }

    /// Returns the greatest integer `<= self`.
    pub const fn floor(&self) -> i128 {
        match self.integral() {
            Some(whole) => whole,
            None => self.numerator.div_euclid(self.denominator),
        }
    }

    /// Returns the least integer `>= self`.
    pub const fn ceil(&self) -> i128 {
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

    /// Returns the absolute value `|self|` (`checked_neg` safe unless `numerator == i128::MIN`).
    pub const fn abs(&self) -> Value {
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
    pub const fn checked_neg(&self) -> Option<Value> {
        match self.numerator.checked_neg() {
            Some(numerator) => Some(Value {
                numerator,
                denominator: self.denominator,
            }),
            None => None,
        }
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
        integer::gcd_u128(left, right).max(1)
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
