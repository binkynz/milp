//! Free- and fixed-format MPS line parser.

mod names {
    pub(super) struct NameMap<'a> {
        slots: Vec<u32>,
        entries: Vec<(&'a str, usize)>,
    }

    impl<'a> NameMap<'a> {
        pub(super) fn new() -> NameMap<'a> {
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
        pub(super) fn get(&self, name: &str) -> Option<&usize> {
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
        pub(super) fn contains_key(&self, name: &str) -> bool {
            self.get(name).is_some()
        }

        pub(super) fn insert(&mut self, name: &'a str, value: usize) {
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
}

mod fixed {
    use milp_exact::decimal;

    use crate::mps;
    use crate::mps::reader::names;
    use milp_core::raw as core_raw;

    pub(super) enum ColumnCard<'a> {
        Marker(core_raw::RawVarKind),
        Entries { column: &'a str },
    }

    pub(super) fn row(number: usize, line: &str) -> Result<(mps::Kind, &str), mps::Error> {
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

        let kind_token = field(line, 1, 3);
        if kind_token.is_empty() {
            return Err(malformed("a row needs a type and a name"));
        }
        let kind = mps::Kind::parse(kind_token).ok_or_else(|| malformed("unknown row type"))?;
        let name = field(line, 4, 12);
        if name.is_empty() {
            return Err(malformed("a row needs a type and a name"));
        }

        Ok((kind, name))
    }

    pub(super) fn column<'a>(
        number: usize,
        line: &'a str,
        rows: &names::NameMap<'a>,
        out: &mut Vec<mps::Entry>,
    ) -> Result<ColumnCard<'a>, mps::Error> {
        let malformed = |reason| mps::Error::Malformed {
            line: number,
            reason,
        };
        if !line.is_ascii() || !has_card_separators(line) {
            return Err(malformed("a column line needs row and value pairs"));
        }

        let name = field(line, 4, 12);
        if name.is_empty() {
            return Err(malformed("empty column line"));
        }
        let row1 = field(line, 14, 22);
        let val1 = field(line, 24, 36);
        let row2 = field(line, 39, 47);
        let val2 = field(line, 49, 61);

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

    pub(super) fn entries<'a>(
        number: usize,
        line: &'a str,
        rows: &names::NameMap<'a>,
        out: &mut Vec<mps::Entry>,
    ) -> Result<(), mps::Error> {
        let malformed = || mps::Error::Malformed {
            line: number,
            reason: "a value is missing its row",
        };
        if !line.is_ascii() || !has_card_separators(line) {
            return Err(malformed());
        }

        let row1 = field(line, 14, 22);
        let val1 = field(line, 24, 36);
        let row2 = field(line, 39, 47);
        let val2 = field(line, 49, 61);
        pairs(number, rows, (row1, val1), (row2, val2), out, malformed)
    }

    pub(super) fn bound<'a>(
        number: usize,
        line: &'a str,
        columns: &names::NameMap<'a>,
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

        let kind_token = field(line, 1, 3);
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
        let set_name = field(line, 4, 12);
        let col_field = field(line, 14, 22);
        let val_field = field(line, 24, 36);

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

    pub(super) fn field(line: &str, start: usize, end: usize) -> &str {
        line.get(start..end.min(line.len())).map_or("", str::trim)
    }

    fn is_blank(line: &str, start: usize, end: usize) -> bool {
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
        rows: &names::NameMap<'_>,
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
        rows: &names::NameMap<'_>,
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
}
mod section {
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
                "ENDATA" => Some(Section::End),
                _ => None,
            }
        }

        // Sections the reader knows and refuses, since a model of rows, boxes and one linear
        // objective has no place for what they say.
        pub(super) fn refused(keyword: &str) -> bool {
            matches!(
                keyword,
                "SOS" | "QUADOBJ" | "QSECTION" | "QMATRIX" | "QCMATRIX" | "INDICATORS"
            )
        }
    }
}

use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Free,
    Fixed,
}

/// Line-oriented MPS parser producing an exact [`mps::Mps`] model upon reaching `ENDATA`.
#[derive(Debug, Default)]
pub struct Reader;

impl Reader {
    /// Creates a new MPS reader.
    pub fn new() -> Reader {
        Reader
    }

    /// Parses MPS `text` (auto-detecting fixed vs free column format).
    pub fn parse(self, text: &str) -> Result<mps::Mps, mps::Error> {
        Parser::new().parse(text)
    }
}

struct Parser<'a> {
    name: String,
    sense: mps::Sense,
    objname: Option<String>,
    sections: mps::Sections,
    rows: names::NameMap<'a>,
    columns: names::NameMap<'a>,
    last_column: Option<(&'a str, usize)>,
    section: section::Section,
    format: Format,
    // The kind the last MARKER line set for the columns that follow it.
    marker: core_raw::RawVarKind,
    entries_buf: Vec<mps::Entry>,
}

impl<'a> Parser<'a> {
    fn new() -> Parser<'a> {
        Parser {
            name: String::new(),
            sense: mps::Sense::Minimise,
            objname: None,
            sections: mps::Sections::default(),
            rows: names::NameMap::new(),
            columns: names::NameMap::new(),
            last_column: None,
            section: section::Section::Start,
            format: Format::Free,
            marker: core_raw::RawVarKind::Continuous,
            entries_buf: Vec::with_capacity(4),
        }
    }

    fn parse(mut self, text: &'a str) -> Result<mps::Mps, mps::Error> {
        let mut tokens: Vec<&'a str> = Vec::with_capacity(8);
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            if line.starts_with('*') {
                continue;
            }
            if self.format == Format::Fixed
                && line.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
                && matches!(
                    self.section,
                    section::Section::Rows
                        | section::Section::Columns
                        | section::Section::Rhs
                        | section::Section::Ranges
                        | section::Section::Bounds
                )
            {
                if line.as_bytes().iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                match self.section {
                    section::Section::Rows => self.row(number, line, &[])?,
                    section::Section::Columns => self.column(number, line, &[])?,
                    section::Section::Rhs => {
                        self.read_entries(number, line, &[])?;
                        self.sections.extend_rhs(self.entries_buf.drain(..));
                    }
                    section::Section::Ranges => {
                        self.read_entries(number, line, &[])?;
                        self.sections.extend_ranges(self.entries_buf.drain(..));
                    }
                    section::Section::Bounds => self.bound(number, line, &[])?,
                    section::Section::Start
                    | section::Section::Sense
                    | section::Section::ObjName
                    | section::Section::End => {}
                }
                continue;
            }
            tokens.clear();
            if line.is_ascii() {
                Parser::split_ascii_ws(line, &mut tokens);
            } else {
                tokens.extend(line.split_whitespace());
            }

            if tokens.is_empty() {
                continue;
            }

            if line
                .as_bytes()
                .first()
                .is_some_and(|&byte| !byte.is_ascii_whitespace())
                && line.starts_with(|c: char| !c.is_whitespace())
            {
                if self.header(number, line, &tokens)? {
                    return Ok(mps::Mps::new(self.name, self.sense, self.sections)
                        .with_objname(self.objname));
                }
                continue;
            }

            match self.section {
                section::Section::Start | section::Section::End => {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "data before a section",
                    });
                }
                section::Section::Sense => self.sense(number, &tokens)?,
                section::Section::ObjName => self.objname(number, &tokens)?,
                section::Section::Rows => self.row(number, line, &tokens)?,
                section::Section::Columns => self.column(number, line, &tokens)?,
                section::Section::Rhs => {
                    self.read_entries(number, line, &tokens)?;
                    self.sections.extend_rhs(self.entries_buf.drain(..));
                }
                section::Section::Ranges => {
                    self.read_entries(number, line, &tokens)?;
                    self.sections.extend_ranges(self.entries_buf.drain(..));
                }
                section::Section::Bounds => self.bound(number, line, &tokens)?,
            }
        }

        Err(mps::Error::Malformed {
            line: 0,
            reason: "missing ENDATA",
        })
    }

    fn header(&mut self, number: usize, line: &str, tokens: &[&str]) -> Result<bool, mps::Error> {
        let keyword = tokens.first().copied().unwrap_or_default();
        if section::Section::refused(keyword) {
            return Err(mps::Error::Unsupported {
                line: number,
                section: keyword.to_owned(),
            });
        }
        let section = section::Section::parse(keyword).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown section",
        })?;

        self.section = match (section, tokens.get(1)) {
            (section::Section::Start, _) => {
                self.name = line.get(4..).unwrap_or_default().trim().to_owned();
                section::Section::Start
            }
            (section::Section::Sense, Some(sense)) => {
                self.sense(number, &[sense])?;
                section::Section::Start
            }
            (section::Section::ObjName, Some(name)) => {
                if tokens.len() > 2 {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "unexpected tokens after objective name",
                    });
                }
                self.objname(number, &[name])?;
                section::Section::Start
            }
            (section, _) => section,
        };

        Ok(self.section == section::Section::End)
    }

    fn sense(&mut self, number: usize, tokens: &[&str]) -> Result<(), mps::Error> {
        let [token] = tokens else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "unknown objective sense",
            });
        };

        self.sense = mps::Sense::parse(token).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown objective sense",
        })?;
        Ok(())
    }

    fn objname(&mut self, number: usize, tokens: &[&str]) -> Result<(), mps::Error> {
        let [token] = tokens else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "expected objective row name",
            });
        };
        if self.objname.is_some() {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "duplicate objective name",
            });
        }
        self.objname = Some((*token).to_owned());
        Ok(())
    }

    fn row(&mut self, number: usize, line: &'a str, tokens: &[&'a str]) -> Result<(), mps::Error> {
        let (kind, name) = if self.format == Format::Free && tokens.len() == 2 {
            let [kind, name] = tokens else {
                return Err(mps::Error::Malformed {
                    line: number,
                    reason: "a row needs a type and a name",
                });
            };
            let kind = mps::Kind::parse(kind).ok_or(mps::Error::Malformed {
                line: number,
                reason: "unknown row type",
            })?;
            (kind, *name)
        } else if self.format == Format::Free && tokens.len() < 2 {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a row needs a type and a name",
            });
        } else {
            let parsed = fixed::row(number, line)?;
            self.format = Format::Fixed;
            parsed
        };

        if self.rows.contains_key(name) {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "duplicate row name",
            });
        }

        let index = self.sections.push_row(mps::Row {
            name: name.to_owned(),
            kind,
        });
        self.rows.insert(name, index);
        Ok(())
    }

    fn column(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let card = match self.format {
            Format::Fixed => fixed::column(number, line, &self.rows, &mut self.entries_buf)?,
            Format::Free => match self.free_column(number, tokens) {
                Ok(card) => card,
                Err(error) if Parser::should_try_fixed(&error) => {
                    if let Ok(card) = fixed::column(number, line, &self.rows, &mut self.entries_buf)
                    {
                        self.format = Format::Fixed;
                        card
                    } else {
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            },
        };

        match card {
            fixed::ColumnCard::Marker(kind) => self.marker = kind,
            fixed::ColumnCard::Entries { column } => {
                let index = if let Some((last_name, last_index)) = self.last_column
                    && last_name == column
                {
                    last_index
                } else {
                    let index = match self.columns.get(column) {
                        Some(&index) => index,
                        None => {
                            let index = self.sections.push_column(mps::Column {
                                name: column.to_owned(),
                                kind: self.marker,
                                entries: Vec::with_capacity(4),
                            });
                            self.columns.insert(column, index);
                            index
                        }
                    };
                    self.last_column = Some((column, index));
                    index
                };
                self.sections.extend_column(
                    index,
                    self.entries_buf
                        .drain(..)
                        .filter(|entry| !entry.value.is_zero()),
                );
            }
        }
        Ok(())
    }

    fn free_column(
        &mut self,
        number: usize,
        tokens: &[&'a str],
    ) -> Result<fixed::ColumnCard<'a>, mps::Error> {
        if let [_, "'MARKER'", marker] = tokens {
            let kind = match *marker {
                "'INTORG'" => core_raw::RawVarKind::Integer,
                "'INTEND'" => core_raw::RawVarKind::Continuous,
                _ => {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "unknown marker",
                    });
                }
            };
            return Ok(fixed::ColumnCard::Marker(kind));
        }

        let [name, pairs @ ..] = tokens else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "empty column line",
            });
        };
        if pairs.is_empty() || pairs.len() % 2 != 0 {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a column line needs row and value pairs",
            });
        }

        self.pairs(number, pairs)?;
        Ok(fixed::ColumnCard::Entries { column: name })
    }

    fn read_entries(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        match self.format {
            Format::Fixed => fixed::entries(number, line, &self.rows, &mut self.entries_buf),
            Format::Free => match self.entries(number, tokens) {
                Ok(()) => Ok(()),
                Err(error) if Parser::should_try_fixed(&error) => {
                    if fixed::entries(number, line, &self.rows, &mut self.entries_buf).is_ok() {
                        self.format = Format::Fixed;
                        Ok(())
                    } else {
                        Err(error)
                    }
                }
                Err(error) => Err(error),
            },
        }
    }

    fn entries(&mut self, number: usize, tokens: &[&str]) -> Result<(), mps::Error> {
        let pairs = if tokens.len() % 2 == 1 {
            tokens.get(1..).unwrap_or_default()
        } else {
            tokens
        };

        self.pairs(number, pairs)
    }

    fn pairs(&mut self, number: usize, pairs: &[&str]) -> Result<(), mps::Error> {
        self.entries_buf.clear();
        for pair in pairs.chunks(2) {
            let [row, value] = pair else {
                return Err(mps::Error::Malformed {
                    line: number,
                    reason: "a value is missing its row",
                });
            };
            let row = *self.rows.get(row).ok_or_else(|| mps::Error::UnknownName {
                line: number,
                name: (*row).to_owned(),
            })?;

            self.entries_buf.push(mps::Entry {
                row,
                value: value.parse::<decimal::Decimal>()?,
            });
        }
        Ok(())
    }

    fn bound(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let bound = match self.format {
            Format::Fixed => fixed::bound(number, line, &self.columns)?,
            Format::Free => match self.free_bound(number, tokens) {
                Ok(bound) => bound,
                Err(error) if Parser::should_try_fixed(&error) => {
                    if let Ok(bound) = fixed::bound(number, line, &self.columns) {
                        self.format = Format::Fixed;
                        bound
                    } else {
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            },
        };

        self.sections.push_bound(bound);
        Ok(())
    }

    fn free_bound(&self, number: usize, tokens: &[&str]) -> Result<mps::Bound, mps::Error> {
        let [kind, rest @ ..] = tokens else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "empty bound line",
            });
        };
        if mps::Limit::refused(kind) {
            return Err(mps::Error::Unsupported {
                line: number,
                section: format!("BOUNDS {kind}"),
            });
        }
        let kind = mps::Limit::parse(kind).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown bound type",
        })?;
        let (column, value) = match (kind.valued(), rest) {
            (true, [_, column, value] | [column, value]) => (*column, Some(*value)),
            (false, [_, column] | [column]) if kind != mps::Limit::Binary => (*column, None),
            // The format ignores a value field on FR, MI and PL. It must still be a number, and it
            // is dropped, so the model keeps no value on those kinds and writes back without it.
            (false, [_, column, value]) if kind != mps::Limit::Binary => {
                value.parse::<decimal::Decimal>()?;
                (*column, None)
            }
            (false, [_, column, value]) if kind == mps::Limit::Binary => (*column, Some(*value)),
            (false, [first, second]) if kind == mps::Limit::Binary => {
                if self.columns.contains_key(first) && second.parse::<decimal::Decimal>().is_ok() {
                    (*first, Some(*second))
                } else {
                    (*second, None)
                }
            }
            (false, [column]) => (*column, None),
            _ => {
                return Err(mps::Error::Malformed {
                    line: number,
                    reason: "wrong number of fields in a bound",
                });
            }
        };
        let column = *self
            .columns
            .get(column)
            .ok_or_else(|| mps::Error::UnknownName {
                line: number,
                name: column.to_owned(),
            })?;

        Ok(mps::Bound {
            column,
            kind,
            value: value.map(str::parse::<decimal::Decimal>).transpose()?,
        })
    }

    fn split_ascii_ws(line: &'a str, out: &mut Vec<&'a str>) {
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0;
        while i < len {
            while let Some(&b) = bytes.get(i) {
                if !b.is_ascii_whitespace() {
                    break;
                }
                i += 1;
            }
            if i >= len {
                break;
            }
            let start = i;
            while let Some(&b) = bytes.get(i) {
                if b.is_ascii_whitespace() {
                    break;
                }
                i += 1;
            }
            if let Some(tok) = line.get(start..i) {
                out.push(tok);
            }
        }
    }

    fn should_try_fixed(error: &mps::Error) -> bool {
        matches!(
            error,
            mps::Error::Malformed { .. } | mps::Error::UnknownName { .. } | mps::Error::Decimal(..)
        )
    }
}

#[cfg(test)]
mod tests {
    use milp_core::raw as core_raw;
    use milp_exact::decimal;

    use crate::mps;

    #[test]
    fn parses_fixed_column_names_with_embedded_spaces_across_sections() {
        let text = "\
NAME          FORPLAN  (FORPLAN1)
ROWS
 N  OB1PNW20
 E  LC123
 E  DEDO3 1R
 L  BR   1 1
 G  LTSYCT
COLUMNS
    DEDO3 11  OB1PNW20        .02466   DEDO3 1R           -1.
    DEDO3 11  LC123               1.   BR   1 1            2.
    A   22 1  OB1PNW20           3.5   LTSYCT              4.
RHS
    RHS 1     LC123         7392000.   BR   1 1         2345.
RANGES
    RNG 1     LTSYCT         284990.
BOUNDS
 UP BND-1     DEDO3 11       200000.
 FX BND-1     A   22 1         2640.
ENDATA
";

        let parsed = mps::Mps::parse(text).expect("valid fixed-column MPS");
        assert_eq!(parsed.name(), "FORPLAN  (FORPLAN1)");
        assert_eq!(
            parsed
                .rows()
                .iter()
                .map(|row| row.name.as_str())
                .collect::<Vec<_>>(),
            vec!["OB1PNW20", "LC123", "DEDO3 1R", "BR   1 1", "LTSYCT"]
        );
        assert_eq!(
            parsed
                .columns()
                .iter()
                .map(|column| column.name.as_str())
                .collect::<Vec<_>>(),
            vec!["DEDO3 11", "A   22 1"]
        );
        assert_eq!(parsed.rhs().len(), 2);
        assert_eq!(parsed.ranges().len(), 1);
        assert_eq!(parsed.bounds().len(), 2);
        assert_eq!(parsed.bounds().get(1).map(|bound| bound.column), Some(1));
        assert_eq!(
            parsed
                .bounds()
                .get(1)
                .and_then(|bound| bound.value.as_ref()),
            Some(&decimal::Decimal::integer(2640))
        );
    }

    #[test]
    fn parses_fixed_column_marker_intorg_and_intend() {
        let text = "\
ROWS
 N  OB1PNW20
 E  DEDO3 1R
COLUMNS
    CONT 1    OB1PNW20            1.   DEDO3 1R            2.
    M   1     'MARKER'                 'INTORG'
    INT  1    OB1PNW20            3.   DEDO3 1R            4.
    M   2     'MARKER'                 'INTEND'
    CONT 2    OB1PNW20            5.
ENDATA
";

        let parsed = mps::Mps::parse(text).expect("fixed-column markers");
        assert_eq!(
            parsed
                .columns()
                .iter()
                .map(|column| (column.name.as_str(), column.kind))
                .collect::<Vec<_>>(),
            vec![
                ("CONT 1", core_raw::RawVarKind::Continuous),
                ("INT  1", core_raw::RawVarKind::Integer),
                ("CONT 2", core_raw::RawVarKind::Continuous),
            ]
        );
    }

    #[test]
    fn triggers_fixed_mode_from_columns_rhs_ranges_or_bounds_without_spaced_rows() {
        let text = "\
ROWS
 N  COST
 L  CAP
COLUMNS
    COL 1     COST                2.   CAP                 1.
RHS
    RHS 1     CAP                10.
RANGES
    RNG 1     CAP                 3.
BOUNDS
 UP BND 1     COL 1               8.
ENDATA
";

        let parsed = mps::Mps::parse(text).expect("fixed-column triggered in COLUMNS");
        assert_eq!(
            parsed.columns().first().map(|column| column.name.as_str()),
            Some("COL 1")
        );

        let rhs_triggered = "\
ROWS
 N  COST
 L  R   1
COLUMNS
    COL1      COST                2.   R   1               1.
RHS
    RHS 1     R   1              10.
ENDATA
";
        let parsed_rhs =
            mps::Mps::parse(rhs_triggered).expect("fixed-column triggered in ROWS/RHS");
        assert_eq!(
            parsed_rhs.rows().get(1).map(|row| row.name.as_str()),
            Some("R   1")
        );

        let bound_triggered = "\
ROWS
 N  COST
COLUMNS
    A   1     COST                2.
BOUNDS
 FX BND 1     A   1               5.
ENDATA
";
        let parsed_bound =
            mps::Mps::parse(bound_triggered).expect("fixed-column triggered in COLUMNS/BOUNDS");
        assert_eq!(
            parsed_bound.bounds().first().map(|bound| bound.column),
            Some(0)
        );
    }

    #[test]
    fn preserves_free_format_long_names_over_eight_chars() {
        let text = "\
NAME          LONGNAMES
ROWS
 N  OBJECTIVE_ROW_OVER_8
 L  CAPACITY_CONSTRAINT_OVER_8
COLUMNS
    DECISION_VAR_OVER_8  OBJECTIVE_ROW_OVER_8  12.5  CAPACITY_CONSTRAINT_OVER_8  3
RHS
    RIGHT_HAND_SIDE_SET  CAPACITY_CONSTRAINT_OVER_8  100
RANGES
    RANGE_SET_OVER_8  CAPACITY_CONSTRAINT_OVER_8  20
BOUNDS
 UP BOUND_SET_OVER_8  DECISION_VAR_OVER_8  40
ENDATA
";

        let parsed = mps::Mps::parse(text).expect("free-format long names");
        assert_eq!(
            parsed.rows().first().map(|row| row.name.as_str()),
            Some("OBJECTIVE_ROW_OVER_8")
        );
        assert_eq!(
            parsed.rows().get(1).map(|row| row.name.as_str()),
            Some("CAPACITY_CONSTRAINT_OVER_8")
        );
        assert_eq!(
            parsed.columns().first().map(|column| column.name.as_str()),
            Some("DECISION_VAR_OVER_8")
        );
        assert_eq!(
            parsed
                .bounds()
                .first()
                .and_then(|bound| bound.value.as_ref()),
            Some(&decimal::Decimal::integer(40))
        );
    }

    #[test]
    fn rejects_malformed_and_unsupported_fixed_and_free_lines() {
        let cases = [
            // Extra non-blank characters past col 12 in ROWS.
            "ROWS\n E  ROW1     EXTRA\nENDATA\n",
            // Non-blank separator col 3 in ROWS when triggering fixed mode.
            "ROWS\n E XROW 1\nENDATA\n",
            // Unknown marker in fixed COLUMNS.
            "ROWS\n N  COST\n E  R   1\nCOLUMNS\n    M   1     'MARKER'                 'BADMRK'\nENDATA\n",
            // Missing value in fixed COLUMNS.
            "ROWS\n N  COST\n E  R   1\nCOLUMNS\n    X   1     R   1\nENDATA\n",
            // Non-blank separator 36..39 in fixed COLUMNS.
            "ROWS\n N  COST\n E  R   1\nCOLUMNS\n    X   1     R   1               1.000COST\nENDATA\n",
            // Unknown column in fixed BOUNDS.
            "ROWS\n N  COST\n E  R   1\nCOLUMNS\n    X   1     R   1               1.\nBOUNDS\n UP BND 1     Y   1               5.\nENDATA\n",
        ];

        for text in cases {
            assert!(mps::Mps::parse(text).is_err(), "{text}");
        }

        // Unsupported SC bound must remain Unsupported even when fixed mode is active or attempted.
        let sc_text = "\
ROWS
 N  COST
 E  R   1
COLUMNS
    X   1     R   1               1.
BOUNDS
 SC BND 1     X   1               5.
ENDATA
";
        assert!(matches!(
            mps::Mps::parse(sc_text),
            Err(mps::Error::Unsupported { .. })
        ));
    }

    #[test]
    fn triggers_fixed_mode_on_decimal_error_from_free_parse() {
        let fr_bound = "\
ROWS
 N  COST
 E  R1
COLUMNS
    X         COST                1.   R1                  1.
BOUNDS
 FR BND 1     X
ENDATA
";
        let parsed_fr = mps::Mps::parse(fr_bound).expect("fixed-column FR bound fallback");
        assert_eq!(parsed_fr.bounds().len(), 1);
        assert_eq!(
            parsed_fr.bounds().first().map(|bound| bound.kind),
            Some(mps::Limit::Free)
        );

        let bv_bound = "\
ROWS
 N  COST
 E  R1
COLUMNS
    1         COST                1.   R1                  1.
    X         COST                2.   R1                  1.
BOUNDS
 BV BND 1     X
ENDATA
";
        let parsed_bv = mps::Mps::parse(bv_bound).expect("fixed-column BV bound fallback");
        assert_eq!(parsed_bv.bounds().len(), 1);
        assert_eq!(
            parsed_bv
                .bounds()
                .first()
                .map(|bound| (bound.column, bound.kind)),
            Some((1, mps::Limit::Binary))
        );

        let rhs_text = "\
ROWS
 N  COST
 L  1
 L  R1
COLUMNS
    X         COST                1.   1                   1.
    X         R1                  1.
RHS
    R 1 X     R1                  5.
ENDATA
";
        let parsed_rhs =
            mps::Mps::parse(rhs_text).expect("fixed-column RHS fallback on decimal::Decimal error");
        assert_eq!(parsed_rhs.rhs().len(), 1);

        let bad_decimal_text = "\
ROWS
 N  COST
 L  R1
COLUMNS
    X         COST                1.   R1                  1.
BOUNDS
 UP BND1      X              NOT_A_NUMBER
ENDATA
";
        assert!(matches!(
            mps::Mps::parse(bad_decimal_text),
            Err(mps::Error::Decimal(..))
        ));
    }
}
