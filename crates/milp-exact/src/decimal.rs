//! Exact normalized base-10 decimal numbers backed by an inline `i128` fast path.
//!
//! A [`Decimal`] represents `mantissa * 10^exponent` with trailing decimal zeros stripped from
//! `mantissa` into `exponent` (and zero canonically represented as `0 * 10^0`). Exponents are
//! bounded to `[-1_000, 1_000]`, wide enough for any exact IEEE 754 `f64` printed in full while
//! keeping decimal expansions bounded.

use std::error;
use std::fmt;
use std::str::FromStr;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Mantissa {
    Small(i128),
    Big(Box<num_bigint::BigInt>),
}

impl Mantissa {
    #[inline]
    fn from_bigint(value: num_bigint::BigInt) -> Mantissa {
        match value.to_i128() {
            Some(small) => Mantissa::Small(small),
            None => Mantissa::Big(Box::new(value)),
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        match self {
            Mantissa::Small(v) => *v == 0,
            Mantissa::Big(b) => b.is_zero(),
        }
    }

    #[inline]
    fn is_negative(&self) -> bool {
        match self {
            Mantissa::Small(v) => *v < 0,
            Mantissa::Big(b) => b.is_negative(),
        }
    }

    #[inline]
    fn to_bigint(&self) -> num_bigint::BigInt {
        match self {
            Mantissa::Small(v) => num_bigint::BigInt::from(*v),
            Mantissa::Big(b) => (**b).clone(),
        }
    }

    #[inline]
    fn negated(&self) -> Mantissa {
        match self {
            Mantissa::Small(v) => match v.checked_neg() {
                Some(neg) => Mantissa::Small(neg),
                None => Mantissa::Big(Box::new(-num_bigint::BigInt::from(*v))),
            },
            Mantissa::Big(b) => Mantissa::from_bigint(-b.as_ref()),
        }
    }

    #[inline]
    fn abs(&self) -> Mantissa {
        match self {
            Mantissa::Small(v) => match v.checked_abs() {
                Some(abs) => Mantissa::Small(abs),
                None => Mantissa::Big(Box::new(num_bigint::BigInt::from(*v).abs())),
            },
            Mantissa::Big(b) => Mantissa::from_bigint(b.abs()),
        }
    }
}

/// Exact normalized decimal value `mantissa * 10^exponent`.
///
/// Values whose mantissa fits in `i128` (up to 38 decimal digits) avoid heap allocation entirely;
/// wider mantissas spill transparently to a boxed [`num_bigint::BigInt`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Decimal {
    mantissa: Mantissa,
    exponent: i32,
}

impl Decimal {
    // Wide enough for any f64 written in full; keeps every power of ten this type expands bounded.
    const EXPONENT_LIMIT: i64 = 1_000;

    fn checked_exponent(exponent: i64) -> Result<i32, Error> {
        if !(-Decimal::EXPONENT_LIMIT..=Decimal::EXPONENT_LIMIT).contains(&exponent) {
            return Err(Error::Exponent { exponent });
        }
        i32::try_from(exponent).map_err(|_| Error::Exponent { exponent })
    }

    fn normalised(mantissa: num_bigint::BigInt, exponent: i64) -> Result<Decimal, Error> {
        let mut exponent = exponent;
        if mantissa.is_zero() {
            return Ok(Decimal {
                mantissa: Mantissa::Small(0),
                exponent: 0,
            });
        }

        if let Some(mut v) = mantissa.to_i128() {
            while v % 10 == 0 {
                v /= 10;
                exponent = exponent
                    .checked_add(1)
                    .ok_or(Error::Exponent { exponent })?;
            }
            let exponent = Decimal::checked_exponent(exponent)?;

            return Ok(Decimal {
                mantissa: Mantissa::Small(v),
                exponent,
            });
        }

        let mut mantissa = mantissa;
        let ten = num_bigint::BigInt::from(10);
        while (&mantissa % &ten).is_zero() {
            mantissa /= &ten;
            exponent = exponent
                .checked_add(1)
                .ok_or(Error::Exponent { exponent })?;
        }

        let exponent = Decimal::checked_exponent(exponent)?;

        Ok(Decimal {
            mantissa: Mantissa::from_bigint(mantissa),
            exponent,
        })
    }

    /// Constructs a normalized decimal from any integer convertible to `i128`.
    pub fn integer(value: impl Into<i128>) -> Decimal {
        let mut mantissa = value.into();
        let mut exponent = 0;

        while mantissa != 0 && mantissa % 10 == 0 {
            mantissa /= 10;
            exponent += 1;
        }

        Decimal {
            mantissa: Mantissa::Small(mantissa),
            exponent,
        }
    }

    /// Returns the normalized mantissa as a [`num_bigint::BigInt`].
    pub fn mantissa(&self) -> num_bigint::BigInt {
        self.mantissa.to_bigint()
    }

    /// Returns the normalized mantissa as `i128`, or `None` if it exceeds `i128`.
    #[inline]
    pub fn mantissa_i128(&self) -> Option<i128> {
        match &self.mantissa {
            Mantissa::Small(v) => Some(*v),
            Mantissa::Big(_) => None,
        }
    }

    /// Returns the base-10 exponent.
    pub fn exponent(&self) -> i32 {
        self.exponent
    }

    /// Returns `true` if `self == 0`.
    pub fn is_zero(&self) -> bool {
        self.mantissa.is_zero()
    }

    /// Returns `true` if `self < 0`.
    pub fn is_negative(&self) -> bool {
        self.mantissa.is_negative()
    }

    /// Returns the number of digits right of the decimal point (`0` for integers).
    pub fn decimals(&self) -> u32 {
        self.exponent.min(0).unsigned_abs()
    }

    /// Multiplies `self` by `10^places`, returning [`Error::Exponent`] if the resulting exponent
    /// exceeds the supported range.
    pub fn shifted(&self, places: i32) -> Result<Decimal, Error> {
        if self.mantissa.is_zero() {
            return Ok(Decimal {
                mantissa: Mantissa::Small(0),
                exponent: 0,
            });
        }
        let exponent = i64::from(self.exponent) + i64::from(places);
        let exponent = Decimal::checked_exponent(exponent)?;

        Ok(Decimal {
            mantissa: self.mantissa.clone(),
            exponent,
        })
    }

    /// Returns `-self`.
    pub fn negated(&self) -> Decimal {
        Decimal {
            mantissa: self.mantissa.negated(),
            exponent: self.exponent,
        }
    }

    /// Returns `|self|`.
    pub fn abs(&self) -> Decimal {
        Decimal {
            mantissa: self.mantissa.abs(),
            exponent: self.exponent,
        }
    }

    /// Adds two decimals exactly, returning [`Error::Exponent`] if normalization leaves the
    /// supported exponent range.
    pub fn add(&self, other: &Decimal) -> Result<Decimal, Error> {
        let exponent = self.exponent.min(other.exponent);
        if let (Mantissa::Small(a), Mantissa::Small(b)) = (&self.mantissa, &other.mantissa)
            && let Some(pa) = 10_i128.checked_pow(self.exponent.abs_diff(exponent))
            && let Some(pb) = 10_i128.checked_pow(other.exponent.abs_diff(exponent))
            && let Some(sa) = a.checked_mul(pa)
            && let Some(sb) = b.checked_mul(pb)
            && let Some(mut sum) = sa.checked_add(sb)
        {
            if sum == 0 {
                return Ok(Decimal {
                    mantissa: Mantissa::Small(0),
                    exponent: 0,
                });
            }
            let mut exp = i64::from(exponent);
            while sum % 10 == 0 {
                sum /= 10;
                exp = exp
                    .checked_add(1)
                    .ok_or(Error::Exponent { exponent: exp })?;
            }
            return Ok(Decimal {
                mantissa: Mantissa::Small(sum),
                exponent: Decimal::checked_exponent(exp)?,
            });
        }

        let aligned = |value: &Decimal| {
            value.mantissa.to_bigint()
                * num_bigint::BigInt::from(10).pow(value.exponent.abs_diff(exponent))
        };

        Decimal::normalised(aligned(self) + aligned(other), i64::from(exponent))
    }

    /// Converts `self` to an exact `i64` when it is an integer within `i64` range.
    pub fn to_i64(&self) -> Option<i64> {
        // 10^19 already exceeds i64, so a larger exponent never needs the power expanded.
        let exponent = u32::try_from(self.exponent)
            .ok()
            .filter(|&exponent| exponent < 19)?;

        let small = match &self.mantissa {
            Mantissa::Small(v) => i64::try_from(*v).ok()?,
            Mantissa::Big(_) => return None,
        };
        small.checked_mul(10_i64.pow(exponent))
    }

    /// Parses the formatted decimal into an `f64` approximation.
    pub fn to_f64(&self) -> Option<f64> {
        self.to_string().parse().ok()
    }

    /// Converts `self` into an exact reduced [`num_rational::BigRational`].
    pub fn rational(&self) -> num_rational::BigRational {
        let power = num_bigint::BigInt::from(10).pow(self.exponent.unsigned_abs());

        if self.exponent >= 0 {
            num_rational::BigRational::from_integer(self.mantissa.to_bigint() * power)
        } else {
            num_rational::BigRational::new(self.mantissa.to_bigint(), power)
        }
    }
}

fn parse_short_decimal(text: &str) -> Option<Decimal> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || bytes.len() > 18 {
        return None;
    }
    let (negative, rest) = match *bytes.first()? {
        b'-' => (true, bytes.get(1..)?),
        b'+' => (false, bytes.get(1..)?),
        _ => (false, bytes),
    };
    if rest.is_empty() {
        return None;
    }

    let mut value = 0_u64;
    let mut frac = 0_i32;
    let mut seen_dot = false;
    let mut digits = false;
    for &byte in rest {
        if byte.is_ascii_digit() {
            digits = true;
            value = value * 10 + u64::from(byte - b'0');
            if seen_dot {
                frac += 1;
            }
        } else if byte == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return None;
        }
    }
    if !digits {
        return None;
    }
    if value == 0 {
        return Some(Decimal {
            mantissa: Mantissa::Small(0),
            exponent: 0,
        });
    }

    let mut exponent = -frac;
    while value.is_multiple_of(10) {
        value /= 10;
        exponent += 1;
    }
    let signed = i128::from(value);
    Some(Decimal {
        mantissa: Mantissa::Small(if negative { -signed } else { signed }),
        exponent,
    })
}

impl FromStr for Decimal {
    type Err = Error;

    fn from_str(text: &str) -> Result<Decimal, Error> {
        if let Some(parsed) = parse_short_decimal(text) {
            return Ok(parsed);
        }

        let invalid = || Error::Invalid {
            text: text.to_owned(),
        };
        let (number, exponent) = match text.split_once(['e', 'E', 'd', 'D']) {
            Some((number, exponent)) => {
                let digits = exponent
                    .strip_prefix('-')
                    .or_else(|| exponent.strip_prefix('+'))
                    .unwrap_or(exponent);
                if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(invalid());
                }
                (number, exponent.parse::<i64>().map_err(|_| invalid())?)
            }
            None => (text, 0),
        };
        let (negative, digits) = match number.strip_prefix('-') {
            Some(digits) => (true, digits),
            None => (false, number.strip_prefix('+').unwrap_or(number)),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));

        if whole.is_empty() && fraction.is_empty() {
            return Err(invalid());
        }
        if !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
        {
            return Err(invalid());
        }

        let places = i64::try_from(fraction.len()).map_err(|_| invalid())?;
        let base_exponent = exponent.checked_sub(places).ok_or_else(invalid)?;

        let whole_bytes = whole.as_bytes();
        let frac_bytes = fraction.as_bytes();
        let whole_lead = whole_bytes
            .iter()
            .position(|&byte| byte != b'0')
            .unwrap_or(whole_bytes.len());
        let frac_end = frac_bytes
            .iter()
            .rposition(|&byte| byte != b'0')
            .map_or(0, |pos| pos + 1);
        let (sig_whole, sig_frac, trailing_zeros) = if frac_end > 0 {
            let trimmed_frac = frac_bytes.get(..frac_end).unwrap_or(&[]);
            let frac_tail = frac_bytes.len() - frac_end;
            if whole_lead < whole_bytes.len() {
                (
                    whole_bytes.get(whole_lead..).unwrap_or(&[]),
                    trimmed_frac,
                    frac_tail,
                )
            } else {
                let frac_lead = trimmed_frac
                    .iter()
                    .position(|&byte| byte != b'0')
                    .unwrap_or(trimmed_frac.len());
                (
                    &[][..],
                    trimmed_frac.get(frac_lead..).unwrap_or(&[]),
                    frac_tail,
                )
            }
        } else if whole_lead < whole_bytes.len() {
            let trimmed_whole = whole_bytes.get(whole_lead..).unwrap_or(&[]);
            let whole_end = trimmed_whole
                .iter()
                .rposition(|&byte| byte != b'0')
                .map_or(0, |pos| pos + 1);
            (
                trimmed_whole.get(..whole_end).unwrap_or(&[]),
                &[][..],
                frac_bytes.len() + (trimmed_whole.len() - whole_end),
            )
        } else {
            return Ok(Decimal {
                mantissa: Mantissa::Small(0),
                exponent: 0,
            });
        };

        let trailing = i64::try_from(trailing_zeros).map_err(|_| invalid())?;
        let norm_exponent = base_exponent
            .checked_add(trailing)
            .ok_or(Error::Exponent { exponent: i64::MAX })?;
        let norm_exponent = Decimal::checked_exponent(norm_exponent)?;

        let total_digits = sig_whole.len().saturating_add(sig_frac.len());
        let mantissa = if total_digits <= 38 {
            let mut value = 0_u128;
            for &byte in sig_whole.iter().chain(sig_frac) {
                value = value * 10 + u128::from(byte - b'0');
            }
            if let Ok(signed) = i128::try_from(value) {
                Mantissa::Small(if negative { -signed } else { signed })
            } else if negative && value == i128::MIN.unsigned_abs() {
                Mantissa::Small(i128::MIN)
            } else {
                let mag = num_bigint::BigInt::from(value);
                Mantissa::from_bigint(if negative { -mag } else { mag })
            }
        } else {
            let mut buf = Vec::with_capacity(total_digits);
            buf.extend_from_slice(sig_whole);
            buf.extend_from_slice(sig_frac);
            let mag = num_bigint::BigInt::parse_bytes(&buf, 10).ok_or_else(invalid)?;
            Mantissa::from_bigint(if negative { -mag } else { mag })
        };

        Ok(Decimal {
            mantissa,
            exponent: norm_exponent,
        })
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = match &self.mantissa {
            Mantissa::Small(v) => v.unsigned_abs().to_string(),
            Mantissa::Big(b) => b.abs().to_string(),
        };
        let sign = if self.mantissa.is_negative() { "-" } else { "" };

        if self.exponent >= 0 {
            let zeros = "0".repeat(self.exponent.unsigned_abs() as usize);
            return write!(formatter, "{sign}{digits}{zeros}");
        }

        let places = self.exponent.unsigned_abs() as usize;
        let padded = format!("{digits:0>width$}", width = places + 1);
        let (whole, fraction) = padded
            .split_at_checked(padded.len().saturating_sub(places))
            .ok_or(fmt::Error)?;
        write!(formatter, "{sign}{whole}.{fraction}")
    }
}

/// Errors returned while parsing or shifting a [`Decimal`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Input text is not a valid decimal literal.
    Invalid {
        /// The offending input text.
        text: String,
    },
    /// Normalized exponent falls outside `[-1_000, 1_000]`.
    Exponent {
        /// The out-of-range exponent value.
        exponent: i64,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid { text } => write!(formatter, "{text:?} is not a decimal number"),
            Error::Exponent { exponent } => {
                write!(
                    formatter,
                    "the exponent {exponent} is beyond the supported range"
                )
            }
        }
    }
}

impl error::Error for Error {}

#[cfg(test)]
mod tests {
    use crate::decimal;

    #[test]
    fn parses_and_prints() {
        let cases = [
            ("1.06", "1.06"),
            ("-.4", "-0.4"),
            ("12.", "12"),
            ("1e3", "1000"),
            ("1.5D+02", "150"),
            ("-2.50E-3", "-0.0025"),
            ("0.000", "0"),
            ("+7", "7"),
        ];

        for (text, printed) in cases {
            let decimal: decimal::Decimal = text.parse().unwrap();
            assert_eq!(decimal.to_string(), printed, "{text}");
            assert_eq!(
                printed.parse::<decimal::Decimal>().unwrap(),
                decimal,
                "{text}"
            );
        }
    }

    #[test]
    fn parses_u128_and_bigint_mantissa_paths() {
        let max_38 = "9".repeat(38);
        let parsed_38: decimal::Decimal = max_38.parse().unwrap();
        assert_eq!(
            parsed_38.mantissa(),
            max_38.parse::<num_bigint::BigInt>().unwrap()
        );
        assert_eq!(parsed_38.exponent(), 0);
        assert_eq!(parsed_38.to_string(), max_38);

        let neg_frac_38 = format!("-000.000{}0000", "12345678901234567890123456789012345678");
        let parsed_frac_38: decimal::Decimal = neg_frac_38.parse().unwrap();
        assert_eq!(
            parsed_frac_38.mantissa(),
            "-12345678901234567890123456789012345678"
                .parse::<num_bigint::BigInt>()
                .unwrap()
        );
        assert_eq!(parsed_frac_38.exponent(), -41);
        assert!(parsed_frac_38.is_negative());

        let digits_39 = format!("{}1", "9".repeat(38));
        let parsed_39: decimal::Decimal = digits_39.parse().unwrap();
        assert_eq!(
            parsed_39.mantissa(),
            digits_39.parse::<num_bigint::BigInt>().unwrap()
        );
        assert_eq!(parsed_39.exponent(), 0);
        assert_eq!(parsed_39.to_string(), digits_39);

        let digits_45 = format!(
            "-00{}.{}000e+5",
            "12345678901234567890", "0000012345678901234567891"
        );
        let expected_mantissa = "-123456789012345678900000012345678901234567891"
            .parse::<num_bigint::BigInt>()
            .unwrap();
        let parsed_45: decimal::Decimal = digits_45.parse().unwrap();
        assert_eq!(parsed_45.mantissa(), expected_mantissa);
        assert_eq!(parsed_45.exponent(), -20);

        let digits_45_trailing = format!(
            "-00{}.{}000e+5",
            "12345678901234567890", "0000012345678901234567890"
        );
        let parsed_45_trailing: decimal::Decimal = digits_45_trailing.parse().unwrap();
        assert_eq!(
            parsed_45_trailing.mantissa(),
            "-12345678901234567890000001234567890123456789"
                .parse::<num_bigint::BigInt>()
                .unwrap()
        );
        assert_eq!(parsed_45_trailing.exponent(), -19);
    }

    #[test]
    fn parses_zero_negative_zero_and_trailing_zeros() {
        for text in [
            "0",
            "-0",
            "+0",
            "-0.0",
            ".000",
            "-.0",
            "-000.000e1000",
            "+0.00e-1000",
        ] {
            let decimal: decimal::Decimal = text.parse().unwrap();
            assert_eq!(decimal, decimal::Decimal::integer(0), "{text}");
            assert!(decimal.is_zero(), "{text}");
            assert!(!decimal.is_negative(), "{text}");
            assert_eq!(decimal.exponent(), 0, "{text}");
            assert_eq!(decimal.to_string(), "0", "{text}");
        }

        let cases = [
            ("12000", 12, 3, "12000"),
            ("12000.", 12, 3, "12000"),
            ("12000.000", 12, 3, "12000"),
            ("+0012000.000e-2", 12, 1, "120"),
            (".5000", 5, -1, "0.5"),
            ("-.0500d2", -5, 0, "-5"),
            ("-000.004200", -42, -4, "-0.0042"),
            ("100.050", 10005, -2, "100.05"),
            ("000001E+003", 1, 3, "1000"),
            ("-000001D-003", -1, -3, "-0.001"),
        ];
        for (text, mantissa, exponent, printed) in cases {
            let decimal: decimal::Decimal = text.parse().unwrap();
            assert_eq!(
                decimal.mantissa(),
                num_bigint::BigInt::from(mantissa),
                "{text}"
            );
            assert_eq!(decimal.exponent(), exponent, "{text}");
            assert_eq!(decimal.to_string(), printed, "{text}");
        }
    }

    #[test]
    fn rejects_exponents_beyond_the_limit() {
        assert_eq!(
            "1e1000".parse::<decimal::Decimal>().unwrap().exponent(),
            1000
        );
        assert_eq!(
            "1e-1000".parse::<decimal::Decimal>().unwrap().exponent(),
            -1000
        );
        assert_eq!(
            "1000e997".parse::<decimal::Decimal>().unwrap().exponent(),
            1000
        );
        assert_eq!(
            "0.001e-997".parse::<decimal::Decimal>().unwrap().exponent(),
            -1000
        );
        assert_eq!(
            "-1e-1000".parse::<decimal::Decimal>().unwrap().exponent(),
            -1000
        );

        for text in [
            "1e1001",
            "1000e998",
            "0.001e-998",
            "10e2147483647",
            "1e2000000000",
            "1e-1001",
            "1e99999999999999999999",
            "10e9223372036854775807",
            "1e-9223372036854775808",
            "1e-9223372036854775807",
            "0.1e-9223372036854775807",
            "0.1e-9223372036854775808",
        ] {
            assert!(text.parse::<decimal::Decimal>().is_err(), "{text}");
        }
    }

    #[test]
    fn adds_across_exponents() {
        let sum = "1.25"
            .parse::<decimal::Decimal>()
            .unwrap()
            .add(&"-300".parse().unwrap())
            .unwrap();

        assert_eq!(sum.to_string(), "-298.75");
        assert_eq!(sum.abs().to_string(), "298.75");
        assert_eq!(decimal::Decimal::integer(-1200_i128).to_string(), "-1200");
    }

    #[test]
    fn normalises_i128_and_bigint_sums_and_exponent_bounds() {
        let round = "1.25"
            .parse::<decimal::Decimal>()
            .unwrap()
            .add(&"8.75".parse().unwrap())
            .unwrap();
        assert_eq!(round.mantissa(), num_bigint::BigInt::from(1));
        assert_eq!(round.exponent(), 1);

        let cancelled = "-1e1000"
            .parse::<decimal::Decimal>()
            .unwrap()
            .add(&"1e1000".parse().unwrap())
            .unwrap();
        assert_eq!(cancelled, decimal::Decimal::integer(0));
        assert_eq!(cancelled.exponent(), 0);

        let at_limit = "1e999"
            .parse::<decimal::Decimal>()
            .unwrap()
            .add(&"9e999".parse().unwrap())
            .unwrap();
        assert_eq!(at_limit.mantissa(), num_bigint::BigInt::from(1));
        assert_eq!(at_limit.exponent(), 1000);

        let overflow_i128 = "5e1000"
            .parse::<decimal::Decimal>()
            .unwrap()
            .add(&"5e1000".parse().unwrap());
        assert_eq!(
            overflow_i128,
            Err(decimal::Error::Exponent { exponent: 1001 })
        );

        let nines_40: decimal::Decimal = "9".repeat(40).parse().unwrap();
        let power_40 = nines_40.add(&decimal::Decimal::integer(1)).unwrap();
        assert_eq!(power_40.mantissa(), num_bigint::BigInt::from(1));
        assert_eq!(power_40.exponent(), 40);

        let big_a: decimal::Decimal = format!("1{}12300", "0".repeat(35)).parse().unwrap();
        let big_b: decimal::Decimal = format!("1{}87700", "0".repeat(35)).parse().unwrap();
        let big_sum = big_a.add(&big_b).unwrap();
        assert_eq!(
            big_sum.mantissa(),
            format!("2{}1", "0".repeat(34))
                .parse::<num_bigint::BigInt>()
                .unwrap()
        );
        assert_eq!(big_sum.exponent(), 5);

        let near_overflow_a: decimal::Decimal = format!("{}5e961", "9".repeat(39)).parse().unwrap();
        let near_overflow_b: decimal::Decimal = "5e961".parse().unwrap();
        assert_eq!(
            near_overflow_a.add(&near_overflow_b),
            Err(decimal::Error::Exponent { exponent: 1001 })
        );
    }

    #[test]
    fn shifts_within_and_beyond_exponent_bounds() {
        let zero = decimal::Decimal::integer(0);
        for places in [0, 1001, -1001, i32::MAX, i32::MIN] {
            let shifted = zero.shifted(places).unwrap();
            assert_eq!(shifted, zero);
            assert_eq!(shifted.exponent(), 0);
        }

        let one = decimal::Decimal::integer(1);
        assert_eq!(one.shifted(1000).unwrap().exponent(), 1000);
        assert_eq!(one.shifted(-1000).unwrap().exponent(), -1000);
        assert_eq!(
            one.shifted(1001),
            Err(decimal::Error::Exponent { exponent: 1001 })
        );
        assert_eq!(
            one.shifted(-1001),
            Err(decimal::Error::Exponent { exponent: -1001 })
        );

        let large: decimal::Decimal = "1e1000".parse().unwrap();
        assert_eq!(large.shifted(-2000).unwrap().exponent(), -1000);
        assert_eq!(
            large.shifted(1),
            Err(decimal::Error::Exponent { exponent: 1001 })
        );
        assert!(large.shifted(i32::MAX).is_err());

        let tiny: decimal::Decimal = "1e-1000".parse().unwrap();
        assert_eq!(tiny.shifted(2000).unwrap().exponent(), 1000);
        assert_eq!(
            tiny.shifted(-1),
            Err(decimal::Error::Exponent { exponent: -1001 })
        );
        assert!(tiny.shifted(i32::MIN).is_err());

        let big: decimal::Decimal = format!("{}7", "1".repeat(40)).parse().unwrap();
        let shifted_big = big.shifted(-5).unwrap();
        assert_eq!(shifted_big.mantissa(), big.mantissa());
        assert_eq!(shifted_big.exponent(), -5);
    }

    #[test]
    fn converts_to_i64_with_overflow_and_exponent_guards() {
        assert_eq!(decimal::Decimal::integer(0).to_i64(), Some(0));
        assert_eq!(decimal::Decimal::integer(i64::MAX).to_i64(), Some(i64::MAX));
        assert_eq!(decimal::Decimal::integer(i64::MIN).to_i64(), Some(i64::MIN));
        assert_eq!(
            "9e18".parse::<decimal::Decimal>().unwrap().to_i64(),
            Some(9_000_000_000_000_000_000)
        );
        assert_eq!(
            "-9e18".parse::<decimal::Decimal>().unwrap().to_i64(),
            Some(-9_000_000_000_000_000_000)
        );
        assert_eq!(
            "-9223372036854775800"
                .parse::<decimal::Decimal>()
                .unwrap()
                .to_i64(),
            Some(-9_223_372_036_854_775_800)
        );

        for text in [
            "9223372036854775808",
            "-9223372036854775809",
            "9223372036854775810",
            "-9223372036854775810",
            "10e18",
            "1e19",
            "1e1000",
            "1.5",
            "-0.5",
            &"9".repeat(39),
        ] {
            assert_eq!(
                text.parse::<decimal::Decimal>().unwrap().to_i64(),
                None,
                "{text}"
            );
        }
    }

    #[test]
    fn rejects_garbage() {
        for text in [
            "", ".", "+.", "-.", "1.2.3", "abc", "1e", "1e+", "1e-", "--1", "+-1", " 1", "1 ",
            "1e++2", "1e+-2", "1e-+2", "1e--2", "1E++2", "1E+-2", "1d++2", "1d+-2", "1D++2",
            "1D+-2",
        ] {
            assert!(text.parse::<decimal::Decimal>().is_err(), "{text}");
        }
        assert_eq!(
            "1e+2".parse::<decimal::Decimal>().unwrap().to_string(),
            "100"
        );
        assert_eq!(
            "1e-2".parse::<decimal::Decimal>().unwrap().to_string(),
            "0.01"
        );
    }

    #[test]
    fn small_i128_and_big_mantissa_boundaries_stay_exact() {
        let max_dec: decimal::Decimal = i128::MAX.to_string().parse().unwrap();
        assert_eq!(max_dec.mantissa_i128(), Some(i128::MAX));

        let min_dec: decimal::Decimal = i128::MIN.to_string().parse().unwrap();
        assert_eq!(min_dec.mantissa_i128(), Some(i128::MIN));
        assert_eq!(min_dec.negated().mantissa_i128(), None);
        assert_eq!(
            min_dec.negated().mantissa().to_string(),
            "170141183460469231731687303715884105728"
        );

        let sum = max_dec.add(&decimal::Decimal::integer(1)).unwrap();
        assert_eq!(sum.mantissa_i128(), None);
        assert_eq!(
            sum.mantissa().to_string(),
            "170141183460469231731687303715884105728"
        );

        let back = sum.add(&decimal::Decimal::integer(-1)).unwrap();
        assert_eq!(back, max_dec);
        assert_eq!(back.mantissa_i128(), Some(i128::MAX));
    }
}
