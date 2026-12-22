//! Whitespace tokenizer and strict exact rational parser for VIPR 1.0/1.1 text.

use num_integer::Integer as _;
use num_traits::Zero as _;

/// Whitespace tokenizer for VIPR 1.0/1.1 text skipping `%` comment lines.
#[derive(Clone, Debug)]
pub struct Tokens<'t> {
    words: Vec<&'t str>,
    at: usize,
}

enum SignedInt {
    Small(i128),
    Large(num_bigint::BigInt),
}

impl SignedInt {
    fn into_big(self) -> num_bigint::BigInt {
        match self {
            SignedInt::Small(value) => num_bigint::BigInt::from(value),
            SignedInt::Large(value) => value,
        }
    }
}

impl<'t> Tokens<'t> {
    const MAX_FRACTION_DIGITS: usize = 4096;
    const MAX_SMALL_FRACTION_DIGITS: usize = 18;
    const MAX_SMALL_TOTAL_DIGITS: usize = 36;

    /// Tokenizes VIPR `text`, skipping `%` comment lines anywhere in the input.
    #[must_use]
    pub fn new(text: &'t str) -> Tokens<'t> {
        let mut words = Vec::with_capacity((text.len() / 16).min(super::MAX_PREALLOC));
        if text.is_ascii() && !text.as_bytes().contains(&b'\x0b') {
            words.extend(
                text.split('\n')
                    .map(|line| line.strip_suffix('\r').unwrap_or(line))
                    .filter(|line| !line.trim_ascii_start().starts_with('%'))
                    .flat_map(str::split_ascii_whitespace),
            );
        } else {
            words.extend(
                text.lines()
                    .filter(|line| !line.trim_start().starts_with('%'))
                    .flat_map(str::split_whitespace),
            );
        }
        Tokens { words, at: 0 }
    }

    /// Returns the number of unconsumed tokens remaining.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.words.len().saturating_sub(self.at)
    }

    /// Consumes and returns the next whitespace-delimited token.
    pub fn word(&mut self) -> Result<&'t str, String> {
        let word = self
            .words
            .get(self.at)
            .copied()
            .ok_or_else(|| "the text ends early".to_owned())?;
        self.at += 1;
        Ok(word)
    }

    /// Consumes the next token and checks that it equals `expected`.
    pub fn expect(&mut self, expected: &str) -> Result<(), String> {
        let word = self.word()?;
        match word == expected {
            true => Ok(()),
            false => Err(format!("{expected} expected, {word} read")),
        }
    }

    /// Parses the next token as a non-negative `usize` index.
    pub fn index(&mut self) -> Result<usize, String> {
        let word = self.word()?;
        word.parse()
            .map_err(|_| format!("an index expected, {word} read"))
    }

    /// Parses the next token as a signed `i64` index (`-1` permitted).
    pub fn signed(&mut self) -> Result<i64, String> {
        let word = self.word()?;
        word.parse()
            .map_err(|_| format!("an index expected, {word} read"))
    }

    /// Parses the next token as an exact rational (`p/q`, decimal, or integer).
    pub fn value(&mut self) -> Result<num_rational::BigRational, String> {
        let word = self.word()?;
        Tokens::rational(word).ok_or_else(|| format!("a value expected, {word} read"))
    }

    /// Parses the next token as a rational endpoint or `None` for `inf`/`-inf`/`+inf`.
    pub fn end(&mut self) -> Result<Option<num_rational::BigRational>, String> {
        let word = self.word()?;
        match word {
            "inf" | "-inf" | "+inf" => Ok(None),
            _ => Tokens::rational(word)
                .map(Some)
                .ok_or_else(|| format!("a value expected, {word} read")),
        }
    }

    /// Peeks at the next token without consuming it.
    #[must_use]
    pub fn peek(&self) -> Option<&'t str> {
        self.words.get(self.at).copied()
    }

    fn parse_signed_digits(raw: &str) -> Option<SignedInt> {
        let (negative, unsigned) = match raw.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, raw.strip_prefix('+').unwrap_or(raw)),
        };
        if unsigned.is_empty() || !unsigned.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if let Some(mag) = Tokens::parse_u128_digits(unsigned)
            && let Ok(signed) = i128::try_from(mag)
        {
            return Some(SignedInt::Small(if negative { -signed } else { signed }));
        }
        raw.parse().ok().map(SignedInt::Large)
    }

    fn parse_u128_digits(digits: &str) -> Option<u128> {
        if digits.len() > Tokens::MAX_SMALL_TOTAL_DIGITS {
            return None;
        }
        let mut acc = 0_u128;
        for &byte in digits.as_bytes() {
            acc = acc
                .checked_mul(10)?
                .checked_add(u128::from(byte.wrapping_sub(b'0')))?;
        }
        Some(acc)
    }

    fn parse_decimal_u128(whole: &str, fraction: &str) -> Option<u128> {
        if fraction.len() > Tokens::MAX_SMALL_FRACTION_DIGITS
            || whole.len().saturating_add(fraction.len()) > Tokens::MAX_SMALL_TOTAL_DIGITS
        {
            return None;
        }
        let mut acc = 0_u128;
        for &byte in whole.as_bytes().iter().chain(fraction.as_bytes()) {
            acc = acc
                .checked_mul(10)?
                .checked_add(u128::from(byte.wrapping_sub(b'0')))?;
        }
        Some(acc)
    }

    fn rational(word: &str) -> Option<num_rational::BigRational> {
        if let Some((numerator, denominator)) = word.split_once('/') {
            let numerator = Tokens::parse_signed_digits(numerator)?;
            let denominator = Tokens::parse_signed_digits(denominator)?;
            if let (SignedInt::Small(num), SignedInt::Small(den)) = (&numerator, &denominator) {
                if *den == 0 {
                    return None;
                }
                if *num == 0 {
                    return Some(num_rational::BigRational::zero());
                }
                let (num, den) = if *den < 0 {
                    (-*num, -*den)
                } else {
                    (*num, *den)
                };
                let g = num.gcd(&den);
                return Some(num_rational::BigRational::new_raw(
                    num_bigint::BigInt::from(num / g),
                    num_bigint::BigInt::from(den / g),
                ));
            }
            let denominator = denominator.into_big();
            if denominator.is_zero() {
                return None;
            }
            return Some(num_rational::BigRational::new(
                numerator.into_big(),
                denominator,
            ));
        }

        let (negative, unsigned) = match word.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, word.strip_prefix('+').unwrap_or(word)),
        };
        let (whole, fraction) = match unsigned.split_once('.') {
            Some((w, f)) => (w, f),
            None => (unsigned, ""),
        };
        if fraction.len() > Tokens::MAX_FRACTION_DIGITS {
            return None;
        }
        if (whole.is_empty() && fraction.is_empty())
            || !whole.bytes().all(|b| b.is_ascii_digit())
            || !fraction.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }

        if fraction.is_empty() {
            if let Some(mag) = Tokens::parse_u128_digits(whole)
                && let Ok(signed) = i128::try_from(mag)
            {
                if signed == 0 {
                    return Some(num_rational::BigRational::zero());
                }
                let value = if negative { -signed } else { signed };
                return Some(num_rational::BigRational::from_integer(
                    num_bigint::BigInt::from(value),
                ));
            }
            let magnitude: num_bigint::BigInt = whole.parse().ok()?;
            let value = if negative { -magnitude } else { magnitude };
            return Some(num_rational::BigRational::from_integer(value));
        }

        if let Some(mag) = Tokens::parse_decimal_u128(whole, fraction) {
            if mag == 0 {
                return Some(num_rational::BigRational::zero());
            }
            let scale = 10_u128.pow(u32::try_from(fraction.len()).ok()?);
            let g = mag.gcd(&scale);
            let mut numer = num_bigint::BigInt::from(mag / g);
            if negative {
                numer = -numer;
            }
            return Some(num_rational::BigRational::new_raw(
                numer,
                num_bigint::BigInt::from(scale / g),
            ));
        }

        let mut digits = String::with_capacity(whole.len().saturating_add(fraction.len()));
        digits.push_str(whole);
        digits.push_str(fraction);
        let magnitude: num_bigint::BigInt = digits.parse().ok()?;
        let scale = num_bigint::BigInt::from(10).pow(u32::try_from(fraction.len()).ok()?);
        let value = num_rational::BigRational::new(magnitude, scale);
        Some(if negative { -value } else { value })
    }
}

#[cfg(test)]
mod tests {
    use num_traits::Zero as _;

    fn parse_rat(literal: &str) -> Result<num_rational::BigRational, String> {
        let mut tokens = super::Tokens::new(literal);
        tokens.value()
    }

    #[test]
    fn ascii_vertical_tab_whitespace_and_comment_lines_match_unicode_path() {
        let input = "\x0b% comment line\nVER\x0b1.0\r\n  \x0b% indented comment\nVAR\x0b1\x0bx\n";
        let mut tokens = super::Tokens::new(input);
        let mut got = Vec::new();
        while let Some(word) = tokens.peek() {
            got.push(word);
            assert!(tokens.word().is_ok());
        }
        assert_eq!(got, vec!["VER", "1.0", "VAR", "1", "x"]);
        assert_eq!(tokens.remaining(), 0);
    }

    #[test]
    fn rational_handles_u128_i128_boundaries_and_special_zero_sign_cases() {
        // Zero and sign normalization cases.
        assert!(parse_rat("0/0").is_err());
        assert_eq!(parse_rat("0/-5"), Ok(num_rational::BigRational::zero()));
        assert_eq!(parse_rat("-0.00"), Ok(num_rational::BigRational::zero()));
        let expected_five_halves = num_rational::BigRational::new(5.into(), 2.into());
        assert_eq!(parse_rat("-10/-4"), Ok(expected_five_halves));

        // 36-digit fast path vs 37-digit BigInt fallback (integers and fractions).
        let d36 = "9".repeat(36);
        let d37 = "9".repeat(37);
        let d36_big: Result<num_bigint::BigInt, _> = d36.parse();
        let d37_big: Result<num_bigint::BigInt, _> = d37.parse();
        assert_eq!(
            parse_rat(&d36),
            d36_big
                .map(num_rational::BigRational::from_integer)
                .map_err(|err| err.to_string())
        );
        assert_eq!(
            parse_rat(&d37),
            d37_big
                .map(num_rational::BigRational::from_integer)
                .map_err(|err| err.to_string())
        );
        let frac_37 = format!("-{d37}/3");
        let expected_frac_37 = d37
            .parse::<num_bigint::BigInt>()
            .map(|n| num_rational::BigRational::new(-n, 3.into()))
            .map_err(|err| err.to_string());
        assert_eq!(parse_rat(&frac_37), expected_frac_37);

        // Leading zeros pushing length past 36 digits fall back cleanly.
        let leading_zeros = format!("{}42", "0".repeat(38));
        assert_eq!(
            parse_rat(&leading_zeros),
            Ok(num_rational::BigRational::from_integer(42.into()))
        );
        let leading_zeros_frac = format!("{}7/{}2", "0".repeat(38), "0".repeat(38));
        assert_eq!(
            parse_rat(&leading_zeros_frac),
            Ok(num_rational::BigRational::new(7.into(), 2.into()))
        );

        // 18-digit decimal fast path vs 19-digit BigInt fallback.
        let f18 = format!("0.{}1", "0".repeat(17));
        let f19 = format!("0.{}1", "0".repeat(18));
        let scale18 = num_bigint::BigInt::from(10_u64).pow(18);
        let scale19 = num_bigint::BigInt::from(10_u64).pow(19);
        assert_eq!(
            parse_rat(&f18),
            Ok(num_rational::BigRational::new(1.into(), scale18))
        );
        assert_eq!(
            parse_rat(&f19),
            Ok(num_rational::BigRational::new(1.into(), scale19))
        );
        // 18-digit negative decimal with reduction.
        let f18_neg = format!("-1.{}5", "0".repeat(17));
        let num18 = num_bigint::BigInt::from(10_u64).pow(18) + num_bigint::BigInt::from(5_u64);
        let den18 = num_bigint::BigInt::from(10_u64).pow(18);
        assert_eq!(
            parse_rat(&f18_neg),
            Ok(num_rational::BigRational::new(-num18, den18))
        );
    }
}
