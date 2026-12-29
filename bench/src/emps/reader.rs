//! Rotating 71-line checksum reader and base-92 record cursor for `emps`.

use milp_core::util::u32_to_usize;

use super::number::{Number, NumberSign};

pub(super) struct Reader<'t> {
    lines: std::str::Lines<'t>,
    number: usize,
    sums: Vec<u8>,
}

impl<'t> Reader<'t> {
    const SUMS: usize = 71;
    const WIDTH: usize = 75;

    pub(super) fn new(text: &'t str) -> Self {
        Self {
            lines: text.lines(),
            number: 0,
            sums: Vec::new(),
        }
    }

    pub(super) const fn number(&self) -> usize {
        self.number
    }

    pub(super) fn next(&mut self) -> Option<&'t str> {
        let line = self.raw()?;
        assert!(
            !line.starts_with(':'),
            "emps line {}: unexpected extension line",
            self.number
        );
        self.sums.push(Self::sum(line));
        if self.sums.len() >= Self::SUMS {
            self.verify();
        }
        Some(line)
    }

    pub(super) fn required(&mut self) -> &'t str {
        self.next()
            .unwrap_or_else(|| panic!("emps line {}: file ends early", self.number))
    }

    pub(super) fn reset(&mut self) {
        self.sums.clear();
    }

    pub(super) fn flush(&mut self) {
        if !self.sums.is_empty() {
            self.verify();
        }
    }

    pub(super) fn another(&mut self) -> bool {
        self.lines.any(|line| line.starts_with("NAME"))
    }

    fn verify(&mut self) {
        let expected: String = std::iter::once(' ')
            .chain(self.sums.iter().map(|&s| char::from(s)))
            .collect();
        let line = self
            .raw()
            .unwrap_or_else(|| panic!("emps line {}: file ends early", self.number));
        assert_eq!(
            line, expected,
            "emps line {}: checksum mismatch",
            self.number
        );
        self.sums.clear();
    }

    fn raw(&mut self) -> Option<&'t str> {
        let line = self.lines.next()?;
        self.number += 1;
        assert!(
            line.len() <= Self::WIDTH && !line.contains('\r') && line.is_ascii(),
            "emps line {}: invalid line (too long, non-ASCII, or carriage return)",
            self.number
        );
        Some(line)
    }

    fn sum(line: &str) -> u8 {
        let total = line.bytes().fold(0_u32, |total, byte| {
            let value = Cursor::code(byte);
            if total & 1 == 1 {
                (total >> 1) + value + 16_384
            } else {
                (total >> 1) + value
            }
        });
        Cursor::character(total % Cursor::BASE)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Cursor<'t> {
    rest: &'t [u8],
    line: usize,
}

impl<'t> Cursor<'t> {
    const BASE: u32 = 92;
    const DIGITS: &'static [u8; 92] = b"!\"#$%&'()*+,-./0123456789;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~";
    const HALF: u32 = 46;
    const SHORT: u32 = 23;
    const SMALL: u32 = 6;
    const INTEGER: u32 = 11;
    const BIAS: i64 = 50;
    const SPLIT: u64 = 100_000_000;

    pub(super) fn new(rest: &'t str, line: usize) -> Self {
        Self {
            rest: rest.as_bytes(),
            line,
        }
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    pub(super) fn text(&self) -> &'t str {
        std::str::from_utf8(self.rest).unwrap_or_default()
    }

    fn code(byte: u8) -> u32 {
        (0_u32..)
            .zip(Self::DIGITS.iter())
            .find_map(|(idx, &d)| (d == byte).then_some(idx))
            .unwrap_or(Self::BASE)
    }

    fn character(value: u32) -> u8 {
        Self::DIGITS
            .get(u32_to_usize(value))
            .copied()
            .unwrap_or(b' ')
    }

    pub(super) fn index(&mut self) -> usize {
        let first = self.take();
        assert!(
            first < Self::HALF,
            "emps line {}: index digit out of range",
            self.line
        );
        if first >= Self::SHORT {
            return u32_to_usize(first - Self::SHORT);
        }
        let value = self.continued(u64::from(first));
        let Ok(idx) = usize::try_from(value) else {
            panic!("emps line {}: index too large", self.line);
        };
        idx
    }

    pub(super) fn number(&mut self, table: &[Number]) -> Number {
        let first = *self
            .rest
            .first()
            .unwrap_or_else(|| panic!("emps line {}: file ends early", self.line));
        let code = Self::code(first);
        if code < Self::HALF {
            let idx = self.index();
            return idx
                .checked_sub(1)
                .and_then(|slot| table.get(slot))
                .cloned()
                .unwrap_or_else(|| {
                    panic!("emps line {}: number reference outside table", self.line)
                });
        }
        let _ = self.take();

        let mut kind = code - Self::HALF;
        let sign = if kind >= Self::SHORT {
            kind -= Self::SHORT;
            NumberSign::Negative
        } else {
            NumberSign::Positive
        };
        if kind >= Self::INTEGER {
            let small = kind - Self::INTEGER;
            let value = if small >= Self::SMALL {
                u64::from(small - Self::SMALL)
            } else {
                self.continued(u64::from(small))
            };
            return Number::integer(sign, value);
        }

        let exponent = i64::from(self.take()) - Self::BIAS;
        let mut high = 0_u64;
        let mut low = u64::from(self.digit());
        for _ in 0..kind {
            let digit = u64::from(self.digit());
            if low >= Self::SPLIT {
                high = low;
                low = digit;
            } else {
                low = low * u64::from(Self::BASE) + digit;
            }
        }
        Number::float(sign, high, low, exponent)
    }

    fn continued(&mut self, first: u64) -> u64 {
        let mut value = first;
        loop {
            let digit = self.take();
            value = value
                .checked_mul(u64::from(Self::HALF))
                .and_then(|v| v.checked_add(u64::from(digit)))
                .unwrap_or_else(|| panic!("emps line {}: index too large", self.line));
            if digit >= Self::HALF {
                return value - u64::from(Self::HALF);
            }
        }
    }

    fn digit(&mut self) -> u32 {
        let d = self.take();
        assert!(
            d < Self::BASE,
            "emps line {}: character outside digits",
            self.line
        );
        d
    }

    fn take(&mut self) -> u32 {
        let (&first, rest) = self
            .rest
            .split_first()
            .unwrap_or_else(|| panic!("emps line {}: file ends early", self.line));
        self.rest = rest;
        Self::code(first)
    }
}
