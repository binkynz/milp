//! Whitespace tokenizer and strict exact rational parser for VIPR 1.0/1.1 text.

use num_traits::Zero as _;

/// Whitespace tokenizer for VIPR 1.0/1.1 text skipping `%` comment lines.
#[derive(Clone, Debug)]
pub struct Tokens<'t> {
    words: Vec<&'t str>,
    at: usize,
}

impl<'t> Tokens<'t> {
    const MAX_FRACTION_DIGITS: usize = 4096;

    /// Tokenizes VIPR `text`, skipping `%` comment lines anywhere in the input.
    #[must_use]
    pub fn new(text: &'t str) -> Tokens<'t> {
        let words = text
            .lines()
            .filter(|line| !line.trim_start().starts_with('%'))
            .flat_map(str::split_whitespace)
            .collect();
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

    fn parse_signed_digits(raw: &str) -> Option<num_bigint::BigInt> {
        let unsigned = raw
            .strip_prefix('-')
            .or_else(|| raw.strip_prefix('+'))
            .unwrap_or(raw);
        if unsigned.is_empty() || !unsigned.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        raw.parse().ok()
    }

    fn rational(word: &str) -> Option<num_rational::BigRational> {
        if let Some((numerator, denominator)) = word.split_once('/') {
            let numerator = Tokens::parse_signed_digits(numerator)?;
            let denominator = Tokens::parse_signed_digits(denominator)?;
            if denominator.is_zero() {
                return None;
            }
            return Some(num_rational::BigRational::new(numerator, denominator));
        }
        let (negative, unsigned) = match word.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => match word.strip_prefix('+') {
                Some(rest) => (false, rest),
                None => (false, word),
            },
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
        let mut digits = String::with_capacity(whole.len().saturating_add(fraction.len()));
        digits.push_str(whole);
        digits.push_str(fraction);
        let magnitude: num_bigint::BigInt = digits.parse().ok()?;
        let scale = num_bigint::BigInt::from(10).pow(u32::try_from(fraction.len()).ok()?);
        let value = num_rational::BigRational::new(magnitude, scale);
        Some(if negative { -value } else { value })
    }
}
