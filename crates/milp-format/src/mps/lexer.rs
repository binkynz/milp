//! Fixed-format card lexing, deterministic name indexing, and section header classification
//! for the MPS reader.

pub(super) mod fixed;
pub(super) mod free;
pub(super) mod name_map;

use milp_core::problem::constraint;
use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;

pub(super) enum ColumnCard<'a> {
    Marker(core_raw::RawVarKind),
    Entries { column: &'a str },
}

enum SosCard<'a> {
    Set {
        kind: mps::SosKind,
        name: &'a str,
        priority: Option<decimal::Decimal>,
    },
    Member {
        column: &'a str,
        weight: Option<decimal::Decimal>,
    },
}

pub(super) enum ResolvedSosCard<'a> {
    Set {
        kind: mps::SosKind,
        name: &'a str,
        priority: Option<decimal::Decimal>,
    },
    Member {
        column: usize,
        weight: Option<decimal::Decimal>,
    },
}

// The section a line belongs to, from the header line that opened it. NAME and a one-line
// OBJSENSE open no data section, so they leave the reader at the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Section {
    Start,
    Sense,
    ObjName,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    Indicators,
    Sos,
    End,
}

impl Section {
    pub(super) fn parse(keyword: &str) -> Option<Section> {
        match keyword {
            "NAME" => Some(Section::Start),
            "OBJSENSE" => Some(Section::Sense),
            "OBJNAME" => Some(Section::ObjName),
            "ROWS" => Some(Section::Rows),
            "COLUMNS" => Some(Section::Columns),
            "RHS" => Some(Section::Rhs),
            "RANGES" => Some(Section::Ranges),
            "BOUNDS" => Some(Section::Bounds),
            "INDICATORS" => Some(Section::Indicators),
            "SOS" => Some(Section::Sos),
            "ENDATA" => Some(Section::End),
            _ => None,
        }
    }

    // Sections the reader knows and refuses, since nonlinear objectives and constraints have no
    // representation in exact linear/MILP IR.
    pub(super) fn refused(keyword: &str) -> bool {
        matches!(keyword, "QUADOBJ" | "QSECTION" | "QMATRIX" | "QCMATRIX")
    }
}

#[inline]
pub(super) fn parse_decimal(text: &str) -> Result<decimal::Decimal, decimal::Error> {
    let bytes = text.as_bytes();
    match bytes {
        b"1" | b"1." | b"+1" | b"+1." => return Ok(decimal::Decimal::integer(1)),
        b"-1" | b"-1." => return Ok(decimal::Decimal::integer(-1)),
        b"0" | b"0." | b"-0" | b"+0" | b"-0." | b"+0." => return Ok(decimal::Decimal::integer(0)),
        _ => {}
    }
    if let Some(parsed) = parse_short_decimal_fast(bytes) {
        return Ok(parsed);
    }
    text.parse::<decimal::Decimal>()
}

#[inline]
fn parse_short_decimal_fast(bytes: &[u8]) -> Option<decimal::Decimal> {
    if bytes.is_empty() || bytes.len() > 24 {
        return None;
    }
    let (negative, rest) = match *bytes.first()? {
        b'-' => (true, bytes.get(1..)?),
        b'+' => (false, bytes.get(1..)?),
        _ => (false, bytes),
    };
    let mut value = 0_u64;
    let mut frac = 0_i32;
    let mut seen_dot = false;
    let mut seen_exp = false;
    let mut digits = 0_u8;
    let mut i = 0;
    while let Some(&b) = rest.get(i) {
        if b.is_ascii_digit() {
            if digits >= 18 {
                return None;
            }
            digits += 1;
            value = value * 10 + u64::from(b - b'0');
            if seen_dot {
                frac += 1;
            }
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else if matches!(b, b'e' | b'E' | b'd' | b'D') {
            seen_exp = true;
            i += 1;
            break;
        } else {
            return None;
        }
    }
    if digits == 0 {
        return None;
    }
    let exp = if seen_exp {
        let exp_bytes = rest.get(i..)?;
        if exp_bytes.is_empty() {
            return None;
        }
        let (exp_neg, exp_digits) = match *exp_bytes.first()? {
            b'-' => (true, exp_bytes.get(1..)?),
            b'+' => (false, exp_bytes.get(1..)?),
            _ => (false, exp_bytes),
        };
        if exp_digits.is_empty() || exp_digits.len() > 4 {
            return None;
        }
        let mut mag = 0_i32;
        for &b in exp_digits {
            if !b.is_ascii_digit() {
                return None;
            }
            mag = mag * 10 + i32::from(b - b'0');
        }
        if exp_neg { -mag } else { mag }
    } else {
        0
    };
    if value == 0 {
        return Some(decimal::Decimal::integer(0));
    }
    let mut signed = i128::from(value);
    if negative {
        signed = -signed;
    }
    let net_exp = exp.checked_sub(frac)?;
    if net_exp == 0 {
        return Some(decimal::Decimal::integer(signed));
    }
    decimal::Decimal::integer(signed).shifted(net_exp).ok()
}

#[inline]
fn is_ascii_char_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
}

#[inline]
fn fixed_field<'a>(line: &'a str, bytes: &[u8], start: usize, end: usize) -> &'a str {
    let hi_bound = end.min(bytes.len());
    let Some(slice) = bytes.get(start..hi_bound) else {
        return "";
    };
    let mut lo = 0;
    let mut hi = slice.len();
    while let Some(&b) = slice.get(lo) {
        if b > b' ' || !is_ascii_char_ws(b) {
            break;
        }
        lo += 1;
    }
    while hi > lo {
        if let Some(&b) = slice.get(hi - 1)
            && (b <= b' ' && is_ascii_char_ws(b))
        {
            hi -= 1;
        } else {
            break;
        }
    }
    line.get((start + lo)..(start + hi)).unwrap_or("")
}

#[inline]
fn is_blank(bytes: &[u8], start: usize, end: usize) -> bool {
    let hi = end.min(bytes.len());
    let Some(slice) = bytes.get(start..hi) else {
        return true;
    };
    slice.iter().all(|&byte| byte == b' ')
}

#[inline]
fn has_card_separators(bytes: &[u8]) -> bool {
    if bytes.len() >= 61 {
        return bytes.get(0..4) == Some(b"    ".as_slice())
            && bytes.get(12..14) == Some(b"  ".as_slice())
            && bytes.get(22..24) == Some(b"  ".as_slice())
            && bytes.get(36..39) == Some(b"   ".as_slice())
            && bytes.get(47..49) == Some(b"  ".as_slice())
            && bytes
                .get(61..)
                .is_none_or(|tail| tail.iter().all(|&byte| byte == b' '));
    }
    is_blank(bytes, 0, 4)
        && is_blank(bytes, 12, 14)
        && is_blank(bytes, 22, 24)
        && is_blank(bytes, 36, 39)
        && is_blank(bytes, 47, 49)
        && is_blank(bytes, 61, bytes.len())
}

fn marker(number: usize, token: &str) -> Result<core_raw::RawVarKind, mps::Error> {
    match token {
        "'INTORG'" => Ok(core_raw::RawVarKind::Integer),
        "'INTEND'" => Ok(core_raw::RawVarKind::Continuous),
        _ => Err(mps::Error::Malformed {
            line: number,
            reason: "unknown marker",
        }),
    }
}

fn parse_trigger(
    number: usize,
    value: &decimal::Decimal,
) -> Result<constraint::ActiveOn, mps::Error> {
    if value.is_zero() {
        return Ok(constraint::ActiveOn::Zero);
    }
    if value.to_i64() == Some(1) {
        return Ok(constraint::ActiveOn::One);
    }

    Err(mps::Error::Malformed {
        line: number,
        reason: "indicator trigger value must be 0 or 1",
    })
}

fn pairs(
    number: usize,
    rows: &name_map::NameMap<'_>,
    (row1, val1): (&str, &str),
    (row2, val2): (&str, &str),
    out: &mut Vec<mps::Entry>,
    malformed: impl Fn() -> mps::Error,
) -> Result<(), mps::Error> {
    out.clear();
    if row1.is_empty() || val1.is_empty() {
        return Err(malformed());
    }
    out.push(entry(number, rows, row1, val1)?);
    match (row2.is_empty(), val2.is_empty()) {
        (true, true) => {}
        (false, false) => out.push(entry(number, rows, row2, val2)?),
        _ => return Err(malformed()),
    }
    Ok(())
}

#[inline]
fn entry(
    number: usize,
    rows: &name_map::NameMap<'_>,
    row: &str,
    value: &str,
) -> Result<mps::Entry, mps::Error> {
    let row = *rows.get(row).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: row.to_owned(),
    })?;

    Ok(mps::Entry {
        row,
        value: parse_decimal(value)?,
    })
}

#[cfg(test)]
mod tests {
    use milp_exact::decimal;

    #[test]
    fn fast_decimal_matches_from_str_on_edge_cases() {
        let cases = [
            "0",
            "-0",
            "+0",
            "0.",
            "-0.",
            "+0.",
            "1",
            "1.",
            "+1",
            "+1.",
            "-1",
            "-1.",
            "2.5",
            "-12.75",
            ".02466",
            "1.5e-2",
            "-3.25E+4",
            "7d2",
            "9D-3",
            "0e9999",
            "-0.0e-9999",
            "1e1000",
            "10e1000",
            "1e-1000",
            "1e-1001",
            "123456789012345678",
            "1234567890123456789",
            "123456789012345678901234567890",
            "",
            ".",
            ".e1",
            "1e",
            "1e+",
            "1.2.3e1",
            "abc",
        ];
        for text in cases {
            assert_eq!(
                super::parse_decimal(text),
                text.parse::<decimal::Decimal>(),
                "mismatch on {text:?}"
            );
        }
    }
}
