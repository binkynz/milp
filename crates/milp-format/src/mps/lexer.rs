//! Fixed-format card lexing, deterministic name indexing, and section header classification
//! for the MPS reader.

use milp_core::problem::constraint;
use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;

pub(in crate::mps) struct NameMap<'a> {
    slots: Vec<u32>,
    entries: Vec<(&'a str, usize)>,
}

impl<'a> NameMap<'a> {
    pub(in crate::mps) fn new() -> NameMap<'a> {
        NameMap {
            slots: Vec::new(),
            entries: Vec::new(),
        }
    }

    #[inline]
    fn hash(name: &str) -> usize {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    pub(in crate::mps) fn get(&self, name: &str) -> Option<&usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash(name) & mask;
        loop {
            let slot = *self.slots.get(pos)?;
            if slot == 0 {
                return None;
            }
            let idx = (slot - 1) as usize;
            let (key, value) = self.entries.get(idx)?;
            if *key == name {
                return Some(value);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    pub(in crate::mps) fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub(in crate::mps) fn insert(&mut self, name: &'a str, value: usize) {
        if self.slots.is_empty() || (self.entries.len() + 1) * 2 > self.slots.len() {
            let next_cap = (self.slots.len() * 2).max(16);
            self.rehash(next_cap);
        }
        let mask = self.slots.len() - 1;
        let mut pos = Self::hash(name) & mask;
        loop {
            let Some(&slot) = self.slots.get(pos) else {
                return;
            };
            if slot == 0 {
                let entry_id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX - 1);
                self.entries.push((name, value));
                if let Some(dst) = self.slots.get_mut(pos) {
                    *dst = entry_id + 1;
                }
                return;
            }
            let idx = (slot - 1) as usize;
            if let Some((key, stored)) = self.entries.get_mut(idx)
                && *key == name
            {
                *stored = value;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash(&mut self, cap: usize) {
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, (key, _)) in self.entries.iter().enumerate() {
            let mut pos = Self::hash(key) & mask;
            while let Some(&slot) = self.slots.get(pos) {
                if slot == 0 {
                    if let Some(dst) = self.slots.get_mut(pos) {
                        *dst = u32::try_from(idx).unwrap_or(u32::MAX - 1) + 1;
                    }
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
    }
}

pub(in crate::mps) enum ColumnCard<'a> {
    Marker(core_raw::RawVarKind),
    Entries { column: &'a str },
}

pub(in crate::mps) enum SosCard<'a> {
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

// The section a line belongs to, from the header line that opened it. NAME and a one-line
// OBJSENSE open no data section, so they leave the reader at the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::mps) enum Section {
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
    pub(in crate::mps) fn parse(keyword: &str) -> Option<Section> {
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
    pub(in crate::mps) fn refused(keyword: &str) -> bool {
        matches!(keyword, "QUADOBJ" | "QSECTION" | "QMATRIX" | "QCMATRIX")
    }
}

pub(in crate::mps) fn fixed_row(
    number: usize,
    line: &str,
) -> Result<(mps::Kind, &str), mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    if !line.is_ascii()
        || !is_blank(line, 0, 1)
        || !is_blank(line, 3, 4)
        || !is_blank(line, 12, line.len())
    {
        return Err(malformed("a row needs a type and a name"));
    }

    let kind_token = fixed_field(line, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("a row needs a type and a name"));
    }
    let kind = mps::Kind::parse(kind_token).ok_or_else(|| malformed("unknown row type"))?;
    let name = fixed_field(line, 4, 12);
    if name.is_empty() {
        return Err(malformed("a row needs a type and a name"));
    }

    Ok((kind, name))
}

pub(in crate::mps) fn fixed_column<'a>(
    number: usize,
    line: &'a str,
    rows: &NameMap<'a>,
    out: &mut Vec<mps::Entry>,
) -> Result<ColumnCard<'a>, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    if !line.is_ascii() || !has_card_separators(line) {
        return Err(malformed("a column line needs row and value pairs"));
    }

    let name = fixed_field(line, 4, 12);
    if name.is_empty() {
        return Err(malformed("empty column line"));
    }
    let row1 = fixed_field(line, 14, 22);
    let val1 = fixed_field(line, 24, 36);
    let row2 = fixed_field(line, 39, 47);
    let val2 = fixed_field(line, 49, 61);

    if row1 == "'MARKER'" {
        if val1.is_empty() && !row2.is_empty() && val2.is_empty() {
            return marker(number, row2).map(ColumnCard::Marker);
        }
        if !val1.is_empty() && row2.is_empty() && val2.is_empty() {
            if let Ok(kind) = marker(number, val1) {
                return Ok(ColumnCard::Marker(kind));
            }
            if val1.starts_with('\'') {
                return Err(malformed("unknown marker"));
            }
        }
    }

    pairs(number, rows, (row1, val1), (row2, val2), out, || {
        malformed("a column line needs row and value pairs")
    })?;
    Ok(ColumnCard::Entries { column: name })
}

pub(in crate::mps) fn fixed_entries<'a>(
    number: usize,
    line: &'a str,
    rows: &NameMap<'a>,
    out: &mut Vec<mps::Entry>,
) -> Result<(), mps::Error> {
    let malformed = || mps::Error::Malformed {
        line: number,
        reason: "a value is missing its row",
    };
    if !line.is_ascii() || !has_card_separators(line) {
        return Err(malformed());
    }

    let row1 = fixed_field(line, 14, 22);
    let val1 = fixed_field(line, 24, 36);
    let row2 = fixed_field(line, 39, 47);
    let val2 = fixed_field(line, 49, 61);
    pairs(number, rows, (row1, val1), (row2, val2), out, malformed)
}

pub(in crate::mps) fn fixed_bound<'a>(
    number: usize,
    line: &'a str,
    columns: &NameMap<'a>,
) -> Result<mps::Bound, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    if !line.is_ascii()
        || !is_blank(line, 0, 1)
        || !is_blank(line, 3, 4)
        || !is_blank(line, 12, 14)
        || !is_blank(line, 22, 24)
        || !is_blank(line, 36, line.len())
    {
        return Err(malformed("wrong number of fields in a bound"));
    }

    let kind_token = fixed_field(line, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("empty bound line"));
    }
    if mps::Limit::refused(kind_token) {
        return Err(mps::Error::Unsupported {
            line: number,
            section: format!("BOUNDS {kind_token}"),
        });
    }
    let kind = mps::Limit::parse(kind_token).ok_or_else(|| malformed("unknown bound type"))?;
    let set_name = fixed_field(line, 4, 12);
    let col_field = fixed_field(line, 14, 22);
    let val_field = fixed_field(line, 24, 36);

    let (column_name, value) = if col_field.is_empty() {
        if kind == mps::Limit::Binary && !set_name.is_empty() && val_field.is_empty() {
            (set_name, None)
        } else {
            return Err(malformed("wrong number of fields in a bound"));
        }
    } else {
        match (kind.valued(), val_field.is_empty()) {
            (true, true) => return Err(malformed("wrong number of fields in a bound")),
            (true, false) => (col_field, Some(val_field)),
            (false, true) => (col_field, None),
            (false, false) if kind == mps::Limit::Binary => (col_field, Some(val_field)),
            (false, false) => {
                val_field.parse::<decimal::Decimal>()?;
                (col_field, None)
            }
        }
    };

    let column = *columns
        .get(column_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: column_name.to_owned(),
        })?;

    Ok(mps::Bound {
        column,
        kind,
        value: value.map(str::parse::<decimal::Decimal>).transpose()?,
    })
}

pub(in crate::mps) enum ResolvedSosCard<'a> {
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

pub(in crate::mps) fn free_indicator<'a>(
    number: usize,
    tokens: &[&'a str],
    rows: &NameMap<'a>,
    columns: &NameMap<'a>,
) -> Result<mps::Indicator, mps::Error> {
    let [kind, row_name, col_name, trigger_tok] = tokens else {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "wrong number of fields in an indicator",
        });
    };
    if *kind != "IF" {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "unknown indicator type",
        });
    }
    let row = *rows.get(row_name).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: (*row_name).to_owned(),
    })?;
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: (*col_name).to_owned(),
        })?;
    let val = trigger_tok.parse::<decimal::Decimal>()?;
    let active_on = parse_trigger(number, &val)?;

    Ok(mps::Indicator {
        row,
        column,
        active_on,
    })
}

pub(in crate::mps) fn fixed_indicator<'a>(
    number: usize,
    line: &'a str,
    rows: &NameMap<'a>,
    columns: &NameMap<'a>,
) -> Result<mps::Indicator, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    if !line.is_ascii()
        || !is_blank(line, 0, 1)
        || !is_blank(line, 3, 4)
        || !is_blank(line, 12, 14)
        || !is_blank(line, 22, 24)
        || !is_blank(line, 36, line.len())
    {
        return Err(malformed("wrong number of fields in an indicator"));
    }

    let kind_token = fixed_field(line, 1, 3);
    if kind_token.is_empty() {
        return Err(malformed("empty indicator line"));
    }
    if kind_token != "IF" {
        return Err(malformed("unknown indicator type"));
    }

    let row_name = fixed_field(line, 4, 12);
    let col_name = fixed_field(line, 14, 22);
    let val_field = fixed_field(line, 24, 36);
    if row_name.is_empty() || col_name.is_empty() || val_field.is_empty() {
        return Err(malformed("wrong number of fields in an indicator"));
    }

    let row = *rows.get(row_name).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: row_name.to_owned(),
    })?;
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: col_name.to_owned(),
        })?;
    let val = val_field.parse::<decimal::Decimal>()?;
    let active_on = parse_trigger(number, &val)?;

    Ok(mps::Indicator {
        row,
        column,
        active_on,
    })
}

pub(in crate::mps) fn fixed_sos_resolved<'a>(
    number: usize,
    line: &'a str,
    columns: &NameMap<'a>,
) -> Result<ResolvedSosCard<'a>, mps::Error> {
    match fixed_sos(number, line)? {
        SosCard::Set {
            kind,
            name,
            priority,
        } => Ok(ResolvedSosCard::Set {
            kind,
            name,
            priority,
        }),
        SosCard::Member { column, weight } => {
            let col_idx = *columns.get(column).ok_or_else(|| mps::Error::UnknownName {
                line: number,
                name: column.to_owned(),
            })?;
            Ok(ResolvedSosCard::Member {
                column: col_idx,
                weight,
            })
        }
    }
}

pub(in crate::mps) fn free_sos<'a>(
    number: usize,
    line: &'a str,
    tokens: &[&'a str],
    has_active_sos: bool,
    columns: &NameMap<'a>,
) -> Result<ResolvedSosCard<'a>, mps::Error> {
    let starts_col1 = line.as_bytes().first() == Some(&b' ')
        && line
            .as_bytes()
            .get(1)
            .is_some_and(|&b| !b.is_ascii_whitespace());
    let head = tokens.first().copied().unwrap_or("");
    let is_header = (head == "S1" || head == "S2")
        && (starts_col1
            || !has_active_sos
            || !columns.contains_key(head)
            || (tokens.len() >= 2
                && !(tokens.len() == 2
                    && tokens
                        .get(1)
                        .is_some_and(|w| w.parse::<decimal::Decimal>().is_ok()))));

    if is_header {
        let kind = mps::SosKind::parse(head).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown SOS type",
        })?;
        let rest = tokens.get(1..).unwrap_or_default();
        return match rest {
            [] => Ok(ResolvedSosCard::Set {
                kind,
                name: "",
                priority: None,
            }),
            [field] => {
                if is_blank(line, 0, 1)
                    && is_blank(line, 3, 14)
                    && let Ok(priority) = field.parse::<decimal::Decimal>()
                {
                    return Ok(ResolvedSosCard::Set {
                        kind,
                        name: "",
                        priority: Some(priority),
                    });
                }
                Ok(ResolvedSosCard::Set {
                    kind,
                    name: field,
                    priority: None,
                })
            }
            [name, priority] => Ok(ResolvedSosCard::Set {
                kind,
                name,
                priority: Some(priority.parse::<decimal::Decimal>()?),
            }),
            _ => Err(mps::Error::Malformed {
                line: number,
                reason: "wrong number of fields in SOS header",
            }),
        };
    }

    if !has_active_sos {
        return Err(mps::Error::Malformed {
            line: number,
            reason: "SOS member before S1/S2 header",
        });
    }

    let (col_name, weight) = match tokens {
        [col] => (*col, None),
        [col, weight] => (*col, Some(weight.parse::<decimal::Decimal>()?)),
        _ => {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "wrong number of fields in SOS member",
            });
        }
    };
    let column = *columns
        .get(col_name)
        .ok_or_else(|| mps::Error::UnknownName {
            line: number,
            name: col_name.to_owned(),
        })?;

    Ok(ResolvedSosCard::Member { column, weight })
}

pub(in crate::mps) fn fixed_sos<'a>(
    number: usize,
    line: &'a str,
) -> Result<SosCard<'a>, mps::Error> {
    let malformed = |reason| mps::Error::Malformed {
        line: number,
        reason,
    };
    if !line.is_ascii() || !is_blank(line, 0, 1) || !is_blank(line, 3, 4) {
        return Err(malformed("wrong field layout in SOS line"));
    }

    let kind_token = fixed_field(line, 1, 3);
    if !kind_token.is_empty() {
        let kind = mps::SosKind::parse(kind_token).ok_or_else(|| malformed("unknown SOS type"))?;
        if !is_blank(line, 12, 14) {
            return Err(malformed("wrong field layout in SOS header"));
        }
        let name = fixed_field(line, 4, 12);
        let priority = fixed_optional_decimal(number, line)?;

        return Ok(SosCard::Set {
            kind,
            name,
            priority,
        });
    }

    if !is_blank(line, 0, 4) || !is_blank(line, 12, 14) {
        return Err(malformed("wrong field layout in SOS member"));
    }
    let column = fixed_field(line, 4, 12);
    if column.is_empty() {
        return Err(malformed("empty SOS member line"));
    }
    let weight = fixed_optional_decimal(number, line)?;

    Ok(SosCard::Member { column, weight })
}

fn fixed_optional_decimal(
    number: usize,
    line: &str,
) -> Result<Option<decimal::Decimal>, mps::Error> {
    let malformed = || mps::Error::Malformed {
        line: number,
        reason: "unexpected fields in SOS line",
    };
    if !is_blank(line, 14, 22) {
        if !is_blank(line, 22, line.len()) {
            return Err(malformed());
        }
        return Ok(Some(fixed_field(line, 14, 22).parse()?));
    }
    if !is_blank(line, 24, 36) {
        if !is_blank(line, 22, 24) || !is_blank(line, 36, line.len()) {
            return Err(malformed());
        }
        return Ok(Some(fixed_field(line, 24, 36).parse()?));
    }
    if !is_blank(line, 14, line.len()) {
        return Err(malformed());
    }

    Ok(None)
}

pub(in crate::mps) fn parse_trigger(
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

pub(in crate::mps) fn fixed_field(line: &str, start: usize, end: usize) -> &str {
    line.get(start..end.min(line.len())).map_or("", str::trim)
}

pub(in crate::mps) fn is_blank(line: &str, start: usize, end: usize) -> bool {
    line.get(start..end.min(line.len()))
        .unwrap_or("")
        .bytes()
        .all(|byte| byte == b' ')
}

fn has_card_separators(line: &str) -> bool {
    is_blank(line, 0, 4)
        && is_blank(line, 12, 14)
        && is_blank(line, 22, 24)
        && is_blank(line, 36, 39)
        && is_blank(line, 47, 49)
        && is_blank(line, 61, line.len())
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

fn pairs(
    number: usize,
    rows: &NameMap<'_>,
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

fn entry(
    number: usize,
    rows: &NameMap<'_>,
    row: &str,
    value: &str,
) -> Result<mps::Entry, mps::Error> {
    let row = *rows.get(row).ok_or_else(|| mps::Error::UnknownName {
        line: number,
        name: row.to_owned(),
    })?;

    Ok(mps::Entry {
        row,
        value: value.parse::<decimal::Decimal>()?,
    })
}
