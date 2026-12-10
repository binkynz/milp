//! Pure-Rust expander for Netlib's compressed LP format (`emps`).
//!
//! Expands compressed Netlib and Kennington LP archive files into standard fixed-field MPS text,
//! verifying every rotating 71-line checksum and checking every printed decimal against its exact
//! decoded value.
//!
//! # References
//!
//! - David M. Gay (1985), "Electronic mail distribution of linear programming test problems",
//!   Mathematical Programming Society COAL Bulletin 13:10-12.

use std::fmt::Write as _;

use thiserror::Error;

use milp_exact::decimal;

/// Expands a Netlib compressed LP document into standard MPS text.
pub fn expand(compressed: &str) -> Result<String, Error> {
    Expansion::new(compressed).mps()
}

/// Errors returned while expanding a Netlib compressed LP file.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Error {
    #[error("no NAME line: file holds no problem")]
    NoProblem,
    #[error("file holds more than one problem")]
    Several,
    #[error("line {line}: file ends early")]
    Truncated { line: usize },
    #[error("line {line}: invalid line (too long, non-ASCII, or carriage return)")]
    Line { line: usize },
    #[error("line {line}: unexpected extension line")]
    Extension { line: usize },
    #[error("line {line}: checksum mismatch {found:?}, expected {expected:?}")]
    CheckSum {
        line: usize,
        expected: String,
        found: String,
    },
    #[error("line {line}: {reason}")]
    Malformed { line: usize, reason: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Columns,
    Rhs,
    Ranges,
    Bounds,
}

struct Expansion<'t> {
    reader: Reader<'t>,
    names: Vec<String>,
    numbers: Vec<Number>,
    rows: usize,
    text: String,
}

impl<'t> Expansion<'t> {
    const NAME: usize = 8;
    const BOUNDS: [&'static str; 6] = ["UP", "LO", "FX", "FR", "MI", "PL"];

    fn new(compressed: &'t str) -> Expansion<'t> {
        Expansion {
            reader: Reader::new(compressed),
            names: Vec::new(),
            numbers: Vec::new(),
            rows: 0,
            text: String::new(),
        }
    }

    fn mps(mut self) -> Result<String, Error> {
        let name = loop {
            let line = self.reader.next()?.ok_or(Error::NoProblem)?;
            if line.starts_with("NAME") {
                break line;
            }
        };
        self.reader.reset();
        self.text.push_str(name);
        self.text.push('\n');

        let first = self.statistics::<8>()?;
        let [rows, _, _, nonzeros, _, rhs, _, ranges] = first;
        let [_, bounds, numbers] = self.statistics::<3>()?;
        self.reader.reset();
        self.rows = rows;

        let mut cursor = Cursor::new("", self.reader.number());
        for _ in 0..numbers {
            if cursor.is_empty() {
                cursor = self.line()?;
            }
            let num = cursor.number(&[])?;
            self.numbers.push(num);
        }

        for _ in 0..rows {
            let line = self.reader.required()?;
            let mut chars = line.chars();
            let kind = chars.next().ok_or(Error::Malformed {
                line: self.reader.number(),
                reason: "empty row line",
            })?;
            let row_name = chars.as_str();
            if self.names.is_empty() {
                self.text.push_str("ROWS\n");
            }
            let _ = writeln!(self.text, " {kind}  {row_name}");
            self.names.push(Self::stored(row_name));
        }

        self.section("COLUMNS", nonzeros, Part::Columns)?;
        self.section("RHS", rhs, Part::Rhs)?;
        self.section("RANGES", ranges, Part::Ranges)?;
        self.section("BOUNDS", bounds, Part::Bounds)?;
        self.reader.flush()?;
        self.text.push_str("ENDATA\n");

        if self.reader.another() {
            return Err(Error::Several);
        }
        Ok(self.text)
    }

    fn statistics<const N: usize>(&mut self) -> Result<[usize; N], Error> {
        let line = self.reader.required()?;
        let malformed = Error::Malformed {
            line: self.reader.number(),
            reason: "statistics line",
        };
        let values: Vec<usize> = line
            .split_whitespace()
            .take(N)
            .map(|v| {
                let parsed: i64 = v.parse().map_err(|_| malformed.clone())?;
                Ok(usize::try_from(parsed).unwrap_or(0))
            })
            .collect::<Result<_, Error>>()?;

        values.try_into().map_err(|_| malformed)
    }

    fn section(&mut self, head: &str, entries: usize, part: Part) -> Result<(), Error> {
        if entries == 0 {
            if matches!(part, Part::Columns | Part::Rhs) {
                self.text.push_str(head);
                self.text.push('\n');
            }
            return Ok(());
        }
        self.text.push_str(head);
        self.text.push('\n');

        let mut cursor = Cursor::new("", self.reader.number());
        let mut current = String::new();
        let mut pending: Option<(String, Number)> = None;
        for _ in 0..entries {
            if cursor.is_empty() {
                cursor = self.line()?;
            }
            let index = loop {
                let idx = cursor.index()?;
                if idx != 0 {
                    break idx;
                }
                if let Some((row, value)) = pending.take() {
                    let _ = writeln!(
                        self.text,
                        "    {current:<8.8}  {row:<8.8}  {:.15}",
                        value.text()
                    );
                }
                current = Self::stored(cursor.text());
                if part == Part::Columns {
                    self.names.push(current.clone());
                }
                cursor = self.line()?;
            };

            if part == Part::Bounds {
                let kind = index
                    .checked_sub(1)
                    .and_then(|k| Self::BOUNDS.get(k))
                    .ok_or(Error::Malformed {
                        line: self.reader.number(),
                        reason: "bound type out of range",
                    })?;
                if cursor.is_empty() {
                    cursor = self.line()?;
                }
                let col_idx = cursor.index()?;
                let column = self.name(self.rows + col_idx)?;
                if matches!(*kind, "FR" | "MI" | "PL") {
                    let _ = writeln!(self.text, " {kind} {current:<8.8}  {column:.8}");
                    continue;
                }
                let value = self.value(&mut cursor)?;
                let _ = writeln!(
                    self.text,
                    " {kind} {current:<8.8}  {column:<8.8}  {:.15}",
                    value.text()
                );
                continue;
            }

            let row = self.name(index)?;
            let value = self.value(&mut cursor)?;
            match pending.take() {
                None => pending = Some((row, value)),
                Some((first, earlier)) => {
                    let _ = writeln!(
                        self.text,
                        "    {current:<8.8}  {first:<8.8}  {:<15.15}{row:<8.8}  {:.15}",
                        earlier.text(),
                        value.text()
                    );
                }
            }
        }
        if let Some((row, value)) = pending {
            let _ = writeln!(
                self.text,
                "    {current:<8.8}  {row:<8.8}  {:.15}",
                value.text()
            );
        }
        Ok(())
    }

    fn value(&mut self, cursor: &mut Cursor<'t>) -> Result<Number, Error> {
        if cursor.is_empty() {
            *cursor = self.line()?;
        }
        let val = cursor.number(&self.numbers)?;
        if !val.faithful() {
            return Err(Error::Malformed {
                line: self.reader.number(),
                reason: "printed number differs from decoded value",
            });
        }
        Ok(val)
    }

    fn line(&mut self) -> Result<Cursor<'t>, Error> {
        let line = self.reader.required()?;
        Ok(Cursor::new(line, self.reader.number()))
    }

    fn name(&self, index: usize) -> Result<String, Error> {
        index
            .checked_sub(1)
            .and_then(|slot| self.names.get(slot))
            .cloned()
            .ok_or(Error::Malformed {
                line: self.reader.number(),
                reason: "name index out of range",
            })
    }

    fn stored(name: &str) -> String {
        name.chars().take(Self::NAME).collect()
    }
}

struct Reader<'t> {
    lines: std::str::Lines<'t>,
    number: usize,
    sums: Vec<u8>,
}

impl<'t> Reader<'t> {
    const SUMS: usize = 71;
    const WIDTH: usize = 75;

    fn new(text: &'t str) -> Reader<'t> {
        Reader {
            lines: text.lines(),
            number: 0,
            sums: Vec::new(),
        }
    }

    fn number(&self) -> usize {
        self.number
    }

    fn next(&mut self) -> Result<Option<&'t str>, Error> {
        let Some(line) = self.raw()? else {
            return Ok(None);
        };
        if line.starts_with(':') {
            return Err(Error::Extension { line: self.number });
        }
        self.sums.push(Self::sum(line));
        if self.sums.len() >= Self::SUMS {
            self.verify()?;
        }
        Ok(Some(line))
    }

    fn required(&mut self) -> Result<&'t str, Error> {
        self.next()?.ok_or(Error::Truncated { line: self.number })
    }

    fn reset(&mut self) {
        self.sums.clear();
    }

    fn flush(&mut self) -> Result<(), Error> {
        if self.sums.is_empty() {
            return Ok(());
        }
        self.verify()
    }

    fn another(&mut self) -> bool {
        self.lines.any(|line| line.starts_with("NAME"))
    }

    fn verify(&mut self) -> Result<(), Error> {
        let expected: String = std::iter::once(' ')
            .chain(self.sums.iter().map(|&s| char::from(s)))
            .collect();
        let line = self.raw()?.ok_or(Error::Truncated { line: self.number })?;
        if line != expected {
            return Err(Error::CheckSum {
                line: self.number,
                expected,
                found: line.to_owned(),
            });
        }
        self.sums.clear();
        Ok(())
    }

    fn raw(&mut self) -> Result<Option<&'t str>, Error> {
        let Some(line) = self.lines.next() else {
            return Ok(None);
        };
        self.number += 1;
        if line.len() > Self::WIDTH || line.contains('\r') || !line.is_ascii() {
            return Err(Error::Line { line: self.number });
        }
        Ok(Some(line))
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
struct Cursor<'t> {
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

    fn new(rest: &'t str, line: usize) -> Cursor<'t> {
        Cursor {
            rest: rest.as_bytes(),
            line,
        }
    }

    fn is_empty(&self) -> bool {
        self.rest.is_empty()
    }

    fn text(&self) -> &'t str {
        std::str::from_utf8(self.rest).unwrap_or_default()
    }

    fn code(byte: u8) -> u32 {
        Self::DIGITS
            .iter()
            .position(|&d| d == byte)
            .and_then(|pos| u32::try_from(pos).ok())
            .unwrap_or(Self::BASE)
    }

    fn character(value: u32) -> u8 {
        usize::try_from(value)
            .ok()
            .and_then(|v| Self::DIGITS.get(v))
            .copied()
            .unwrap_or(b' ')
    }

    fn index(&mut self) -> Result<usize, Error> {
        let first = self.take()?;
        if first >= Self::HALF {
            return Err(self.malformed("index digit out of range"));
        }
        if first >= Self::SHORT {
            return Ok(usize::try_from(first - Self::SHORT).unwrap_or_default());
        }
        let value = self.continued(u64::from(first))?;
        usize::try_from(value).map_err(|_| self.malformed("index too large"))
    }

    fn number(&mut self, table: &[Number]) -> Result<Number, Error> {
        let first = *self
            .rest
            .first()
            .ok_or(Error::Truncated { line: self.line })?;
        let code = Self::code(first);
        if code < Self::HALF {
            let idx = self.index()?;
            return idx
                .checked_sub(1)
                .and_then(|slot| table.get(slot))
                .cloned()
                .ok_or_else(|| self.malformed("number reference outside table"));
        }
        self.take()?;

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
                self.continued(u64::from(small))?
            };
            return Ok(Number::integer(sign, value));
        }

        let exponent = i64::from(self.take()?) - Self::BIAS;
        let mut high = 0_u64;
        let mut low = u64::from(self.digit()?);
        for _ in 0..kind {
            let digit = u64::from(self.digit()?);
            if low >= Self::SPLIT {
                high = low;
                low = digit;
            } else {
                low = low * u64::from(Self::BASE) + digit;
            }
        }
        Ok(Number::float(sign, high, low, exponent))
    }

    fn continued(&mut self, first: u64) -> Result<u64, Error> {
        let mut value = first;
        loop {
            let digit = self.take()?;
            value = value
                .checked_mul(u64::from(Self::HALF))
                .and_then(|v| v.checked_add(u64::from(digit)))
                .ok_or_else(|| self.malformed("index too large"))?;
            if digit >= Self::HALF {
                return Ok(value - u64::from(Self::HALF));
            }
        }
    }

    fn digit(&mut self) -> Result<u32, Error> {
        let d = self.take()?;
        if d >= Self::BASE {
            return Err(self.malformed("character outside digits"));
        }
        Ok(d)
    }

    fn take(&mut self) -> Result<u32, Error> {
        let (&first, rest) = self
            .rest
            .split_first()
            .ok_or(Error::Truncated { line: self.line })?;
        self.rest = rest;
        Ok(Self::code(first))
    }

    fn malformed(&self, reason: &'static str) -> Error {
        Error::Malformed {
            line: self.line,
            reason,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberSign {
    Positive,
    Negative,
}

impl NumberSign {
    fn prefix(self) -> &'static str {
        match self {
            NumberSign::Positive => "",
            NumberSign::Negative => "-",
        }
    }
}

#[derive(Clone, Debug)]
struct Number {
    text: String,
    exact: String,
}

impl Number {
    const WIDTH: usize = 12;

    fn integer(sign: NumberSign, value: u64) -> Number {
        let prefix = sign.prefix();
        Number {
            text: Self::aligned(format!("{prefix}{value}.")),
            exact: format!("{prefix}{value}"),
        }
    }

    fn float(sign: NumberSign, high: u64, low: u64, exponent: i64) -> Number {
        let prefix = sign.prefix();
        let mut digits = Vec::new();
        if high != 0 {
            let mut rem = low;
            while rem > 1 {
                digits.push(Self::digit(rem));
                rem /= 10;
            }
            Self::push(&mut digits, high);
        } else if low != 0 {
            Self::push(&mut digits, low);
        } else {
            digits.push(b'0');
        }
        let mantissa: String = digits.iter().rev().map(|&d| char::from(d)).collect();
        let limit = if sign == NumberSign::Negative { 11 } else { 12 };

        Number {
            text: Self::aligned(format!(
                "{prefix}{}",
                Self::printed(digits, exponent, limit)
            )),
            exact: format!("{prefix}{mantissa}e{exponent}"),
        }
    }

    fn text(&self) -> &str {
        &self.text
    }

    fn faithful(&self) -> bool {
        let printed: String = self.text.chars().take(15).collect();
        match (
            printed.trim().parse::<decimal::Decimal>(),
            self.exact.parse::<decimal::Decimal>(),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }

    fn printed(mut digits: Vec<u8>, exponent: i64, limit: i64) -> String {
        let mut text = String::new();
        let length = i64::try_from(digits.len()).unwrap_or(i64::MAX);
        let mut placed = length + exponent;

        if exponent > 0 && (placed < limit || exponent < 3) {
            Self::drain(&mut digits, &mut text, usize::MAX);
            text.extend(std::iter::repeat_n(
                '0',
                usize::try_from(exponent).unwrap_or(0),
            ));
            text.push('.');
            return text;
        }
        if exponent <= 0 && placed >= 0 {
            Self::drain(&mut digits, &mut text, usize::try_from(placed).unwrap_or(0));
            text.push('.');
            Self::drain(&mut digits, &mut text, usize::MAX);
            return text;
        }
        if exponent <= 0 && exponent > -limit {
            text.push('.');
            while placed < 0 {
                text.push('0');
                placed += 1;
            }
            Self::drain(&mut digits, &mut text, usize::MAX);
            return text;
        }

        let mut shown = exponent + length - 1;
        if shown == -10 {
            shown = -9;
        } else {
            if shown > 9 && shown <= length + 8 {
                loop {
                    Self::drain(&mut digits, &mut text, 1);
                    shown -= 1;
                    if shown <= 9 {
                        break;
                    }
                }
            }
            Self::drain(&mut digits, &mut text, 1);
        }
        text.push('.');
        Self::drain(&mut digits, &mut text, usize::MAX);
        text.push('E');
        if shown < 0 {
            text.push('-');
        }
        if shown != 0 {
            text.push_str(&shown.unsigned_abs().to_string());
        }
        text
    }

    fn drain(digits: &mut Vec<u8>, text: &mut String, count: usize) {
        for _ in 0..count {
            let Some(d) = digits.pop() else {
                return;
            };
            text.push(char::from(d));
        }
    }

    fn push(digits: &mut Vec<u8>, mut value: u64) {
        loop {
            digits.push(Self::digit(value));
            if value < 10 {
                return;
            }
            value /= 10;
        }
    }

    fn digit(value: u64) -> u8 {
        b'0' + u8::try_from(value % 10).unwrap_or(0)
    }

    fn aligned(text: String) -> String {
        format!("{text:>width$}", width = Self::WIDTH)
    }
}
