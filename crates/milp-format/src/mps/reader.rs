//! Free- and fixed-format MPS line parser.

use std::fs;
use std::path::Path;

use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;
use crate::mps::lexer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Free,
    Fixed,
}

/// Parses MPS `text` (auto-detecting fixed vs free column format).
pub(super) fn parse(text: &str) -> Result<mps::Mps, mps::Error> {
    Parser::new().parse(text)
}

/// Reads and parses an MPS file (or `.gz` gzip-compressed MPS file) from `path`.
pub(super) fn read(path: &Path) -> Result<mps::Mps, mps::Error> {
    let io = |source| mps::Error::Io {
        path: path.display().to_string(),
        source,
    };
    let bytes = fs::read(path).map_err(io)?;
    let text = if path.extension().is_some_and(|ext| ext == "gz") {
        let raw = crate::decode_gzip(&bytes).map_err(io)?;
        String::from_utf8(raw).map_err(|_| mps::Error::Encoding)?
    } else {
        String::from_utf8(bytes).map_err(|_| mps::Error::Encoding)?
    };

    parse(&text)
}

struct DocBuffer {
    name: String,
    sense: mps::Sense,
    objname: Option<String>,
    sections: mps::Sections,
}

struct NameIndex<'a> {
    rows: lexer::name_map::NameMap<'a>,
    columns: lexer::name_map::NameMap<'a>,
    last_column: Option<(&'a str, usize)>,
}

struct ReadCursor<'a> {
    section: lexer::Section,
    format: Format,
    // The kind the last MARKER line set for the columns that follow it.
    marker: core_raw::RawVarKind,
    entries_buf: Vec<mps::Entry>,
    active_sos: Option<mps::Sos>,
    rhs_name: Option<&'a str>,
    ranges_name: Option<&'a str>,
    bounds_name: Option<&'a str>,
}

struct Parser<'a> {
    doc: DocBuffer,
    names: NameIndex<'a>,
    cursor: ReadCursor<'a>,
}

impl<'a> Parser<'a> {
    fn new() -> Parser<'a> {
        Parser {
            doc: DocBuffer {
                name: String::new(),
                sense: mps::Sense::Minimise,
                objname: None,
                sections: mps::Sections::default(),
            },
            names: NameIndex {
                rows: lexer::name_map::NameMap::new(),
                columns: lexer::name_map::NameMap::new(),
                last_column: None,
            },
            cursor: ReadCursor {
                section: lexer::Section::Start,
                format: Format::Free,
                marker: core_raw::RawVarKind::Continuous,
                entries_buf: Vec::with_capacity(4),
                active_sos: None,
                rhs_name: None,
                ranges_name: None,
                bounds_name: None,
            },
        }
    }

    fn parse(mut self, text: &'a str) -> Result<mps::Mps, mps::Error> {
        let mut tokens: Vec<&'a str> = Vec::with_capacity(8);
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            if line.starts_with('*') {
                continue;
            }
            if self.cursor.format == Format::Fixed
                && line.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
                && matches!(
                    self.cursor.section,
                    lexer::Section::Rows
                        | lexer::Section::Columns
                        | lexer::Section::Rhs
                        | lexer::Section::Ranges
                        | lexer::Section::Bounds
                        | lexer::Section::Indicators
                        | lexer::Section::Sos
                )
            {
                if line.as_bytes().iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                match self.cursor.section {
                    lexer::Section::Rows => self.row(number, line, &[])?,
                    lexer::Section::Columns => self.column(number, line, &[])?,
                    lexer::Section::Rhs => {
                        let name = self.read_entries(number, line, &[])?;
                        self.record_rhs_entries(name);
                    }
                    lexer::Section::Ranges => {
                        let name = self.read_entries(number, line, &[])?;
                        self.record_range_entries(name);
                    }
                    lexer::Section::Bounds => self.bound(number, line, &[])?,
                    lexer::Section::Indicators => self.indicator(number, line, &[])?,
                    lexer::Section::Sos => self.sos_line(number, line, &[])?,
                    lexer::Section::Start
                    | lexer::Section::Sense
                    | lexer::Section::ObjName
                    | lexer::Section::End => {}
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
                    return Ok(
                        mps::Mps::new(self.doc.name, self.doc.sense, self.doc.sections)
                            .with_objname(self.doc.objname),
                    );
                }
                continue;
            }

            match self.cursor.section {
                lexer::Section::Start | lexer::Section::End => {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "data before a section",
                    });
                }
                lexer::Section::Sense => self.sense(number, &tokens)?,
                lexer::Section::ObjName => self.objname(number, &tokens)?,
                lexer::Section::Rows => self.row(number, line, &tokens)?,
                lexer::Section::Columns => self.column(number, line, &tokens)?,
                lexer::Section::Rhs => {
                    let name = self.read_entries(number, line, &tokens)?;
                    self.record_rhs_entries(name);
                }
                lexer::Section::Ranges => {
                    let name = self.read_entries(number, line, &tokens)?;
                    self.record_range_entries(name);
                }
                lexer::Section::Bounds => self.bound(number, line, &tokens)?,
                lexer::Section::Indicators => self.indicator(number, line, &tokens)?,
                lexer::Section::Sos => self.sos_line(number, line, &tokens)?,
            }
        }

        Err(mps::Error::Malformed {
            line: 0,
            reason: "missing ENDATA",
        })
    }

    fn header(&mut self, number: usize, line: &str, tokens: &[&str]) -> Result<bool, mps::Error> {
        if let Some(sos) = self.cursor.active_sos.take() {
            self.doc.sections.push_sos(sos);
        }
        let keyword = tokens.first().copied().unwrap_or_default();
        if lexer::Section::refused(keyword) {
            return Err(mps::Error::Unsupported {
                line: number,
                section: keyword.to_owned(),
            });
        }
        let section = lexer::Section::parse(keyword).ok_or(mps::Error::Malformed {
            line: number,
            reason: "unknown section",
        })?;

        self.cursor.section = match (section, tokens.get(1)) {
            (lexer::Section::Start, _) => {
                self.doc.name = line.get(4..).unwrap_or_default().trim().to_owned();
                lexer::Section::Start
            }
            (lexer::Section::Sense, Some(sense)) => {
                if tokens.len() > 2 {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "unexpected tokens after objective sense",
                    });
                }
                self.sense(number, &[sense])?;
                lexer::Section::Start
            }
            (lexer::Section::ObjName, Some(name)) => {
                if tokens.len() > 2 {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "unexpected tokens after objective name",
                    });
                }
                self.objname(number, &[name])?;
                lexer::Section::Start
            }
            (section, _) => section,
        };

        Ok(self.cursor.section == lexer::Section::End)
    }

    fn sense(&mut self, number: usize, tokens: &[&str]) -> Result<(), mps::Error> {
        let [token] = tokens else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "unknown objective sense",
            });
        };

        self.doc.sense = mps::Sense::parse(token).ok_or(mps::Error::Malformed {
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
        if self.doc.objname.is_some() {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "duplicate objective name",
            });
        }
        self.doc.objname = Some((*token).to_owned());
        Ok(())
    }

    fn row(&mut self, number: usize, line: &'a str, tokens: &[&'a str]) -> Result<(), mps::Error> {
        let (kind, name) = if self.cursor.format == Format::Free && tokens.len() == 2 {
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
        } else if self.cursor.format == Format::Free && tokens.len() < 2 {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a row needs a type and a name",
            });
        } else {
            let parsed = lexer::fixed_row(number, line)?;
            self.cursor.format = Format::Fixed;
            parsed
        };

        if self.names.rows.contains_key(name) {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "duplicate row name",
            });
        }

        let index = self.doc.sections.push_row(mps::Row {
            name: name.to_owned(),
            kind,
        });
        if self.names.rows.insert(name, index).is_none() {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "row name table overflow",
            });
        }
        Ok(())
    }

    fn column(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let card = match self.cursor.format {
            Format::Fixed => {
                lexer::fixed_column(number, line, &self.names.rows, &mut self.cursor.entries_buf)?
            }
            Format::Free => {
                let free = self.free_column(number, tokens);
                self.try_fixed_fallback(free, |rows, _, buf| {
                    lexer::fixed_column(number, line, rows, buf)
                })?
            }
        };

        match card {
            lexer::ColumnCard::Marker(kind) => self.cursor.marker = kind,
            lexer::ColumnCard::Entries { column } => {
                let index = if let Some((last_name, last_index)) = self.names.last_column
                    && last_name == column
                {
                    last_index
                } else {
                    let index = match self.names.columns.get(column) {
                        Some(&index) => index,
                        None => {
                            let index = self.doc.sections.push_column(mps::Column {
                                name: column.to_owned(),
                                kind: self.cursor.marker,
                                entries: Vec::with_capacity(4),
                            });
                            if self.names.columns.insert(column, index).is_none() {
                                return Err(mps::Error::Malformed {
                                    line: number,
                                    reason: "column name table overflow",
                                });
                            }
                            index
                        }
                    };
                    self.names.last_column = Some((column, index));
                    index
                };
                self.doc.sections.extend_column(
                    index,
                    self.cursor
                        .entries_buf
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
    ) -> Result<lexer::ColumnCard<'a>, mps::Error> {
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
            return Ok(lexer::ColumnCard::Marker(kind));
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
        Ok(lexer::ColumnCard::Entries { column: name })
    }

    fn record_rhs_entries(&mut self, vec_name: &'a str) {
        let selected = self.cursor.rhs_name.get_or_insert(vec_name);
        if *selected == vec_name {
            self.doc
                .sections
                .extend_rhs(self.cursor.entries_buf.drain(..));
        } else {
            self.cursor.entries_buf.clear();
        }
    }

    fn record_range_entries(&mut self, vec_name: &'a str) {
        let selected = self.cursor.ranges_name.get_or_insert(vec_name);
        if *selected == vec_name {
            self.doc
                .sections
                .extend_ranges(self.cursor.entries_buf.drain(..));
        } else {
            self.cursor.entries_buf.clear();
        }
    }

    fn read_entries(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<&'a str, mps::Error> {
        match self.cursor.format {
            Format::Fixed => {
                lexer::fixed_entries(number, line, &self.names.rows, &mut self.cursor.entries_buf)
            }
            Format::Free => {
                let free = self.entries(number, tokens);
                self.try_fixed_fallback(free, |rows, _, buf| {
                    lexer::fixed_entries(number, line, rows, buf)
                })
            }
        }
    }

    fn entries(&mut self, number: usize, tokens: &[&'a str]) -> Result<&'a str, mps::Error> {
        let (vec_name, pairs) = if tokens.len() % 2 == 1 {
            (
                tokens.first().copied().unwrap_or_default(),
                tokens.get(1..).unwrap_or_default(),
            )
        } else {
            ("", tokens)
        };

        self.pairs(number, pairs)?;
        Ok(vec_name)
    }

    fn pairs(&mut self, number: usize, pairs: &[&str]) -> Result<(), mps::Error> {
        self.cursor.entries_buf.clear();
        for pair in pairs.chunks(2) {
            let [row, value] = pair else {
                return Err(mps::Error::Malformed {
                    line: number,
                    reason: "a value is missing its row",
                });
            };
            let row = *self
                .names
                .rows
                .get(row)
                .ok_or_else(|| mps::Error::UnknownName {
                    line: number,
                    name: (*row).to_owned(),
                })?;

            self.cursor.entries_buf.push(mps::Entry {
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
        let (set_name, bound) = match self.cursor.format {
            Format::Fixed => lexer::fixed_bound(number, line, &self.names.columns)?,
            Format::Free => {
                let disambiguated_fixed = match tokens {
                    [kind, _, second]
                        if mps::Limit::parse(kind) == Some(mps::Limit::Binary)
                            && self.names.columns.contains_key(second) =>
                    {
                        lexer::fixed_bound(number, line, &self.names.columns).ok()
                    }
                    _ => None,
                };
                if let Some(fixed) = disambiguated_fixed {
                    fixed
                } else {
                    let free = lexer::free_bound(number, tokens, &self.names.columns);
                    self.try_fixed_fallback(free, |_, cols, _| {
                        lexer::fixed_bound(number, line, cols)
                    })?
                }
            }
        };

        // The canonical writer omits the bound-set token on valueless `BV <col>` cards so
        // they stay unambiguous beside columns named `BND`; accept that shorthand alongside the
        // selected bound set while still isolating distinct explicit sets.
        let is_shorthand_bv =
            set_name.is_none() && bound.kind == mps::Limit::Binary && bound.value.is_none();
        if is_shorthand_bv {
            self.doc.sections.push_bound(bound);
        } else {
            let name = set_name.unwrap_or("");
            let selected = self.cursor.bounds_name.get_or_insert(name);
            if *selected == name {
                self.doc.sections.push_bound(bound);
            }
        }
        Ok(())
    }

    fn try_fixed_fallback<T>(
        &mut self,
        free_res: Result<T, mps::Error>,
        parse_fixed: impl FnOnce(
            &lexer::name_map::NameMap<'a>,
            &lexer::name_map::NameMap<'a>,
            &mut Vec<mps::Entry>,
        ) -> Result<T, mps::Error>,
    ) -> Result<T, mps::Error> {
        match free_res {
            Ok(val) => Ok(val),
            Err(error) if Parser::should_try_fixed(&error) => {
                if let Ok(val) = parse_fixed(
                    &self.names.rows,
                    &self.names.columns,
                    &mut self.cursor.entries_buf,
                ) {
                    self.cursor.format = Format::Fixed;
                    Ok(val)
                } else {
                    Err(error)
                }
            }
            Err(error) => Err(error),
        }
    }

    fn indicator(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let indicator = match self.cursor.format {
            Format::Fixed => {
                lexer::fixed_indicator(number, line, &self.names.rows, &self.names.columns)?
            }
            Format::Free => {
                let free =
                    lexer::free_indicator(number, tokens, &self.names.rows, &self.names.columns);
                self.try_fixed_fallback(free, |r, c, _| lexer::fixed_indicator(number, line, r, c))?
            }
        };

        self.doc.sections.push_indicator(indicator);
        Ok(())
    }

    fn sos_line(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let card = match self.cursor.format {
            Format::Fixed => lexer::fixed_sos_resolved(number, line, &self.names.columns)?,
            Format::Free => {
                let has_sos = self.cursor.active_sos.is_some();
                let free = lexer::free_sos(number, line, tokens, has_sos, &self.names.columns);
                self.try_fixed_fallback(free, |_, c, _| lexer::fixed_sos_resolved(number, line, c))?
            }
        };

        match card {
            lexer::ResolvedSosCard::Set {
                kind,
                name,
                priority,
            } => {
                if let Some(prev) = self.cursor.active_sos.take() {
                    self.doc.sections.push_sos(prev);
                }
                self.cursor.active_sos = Some(mps::Sos {
                    name: name.to_owned(),
                    kind,
                    priority,
                    entries: Vec::new(),
                });
            }
            lexer::ResolvedSosCard::Member { column, weight } => {
                let Some(active) = self.cursor.active_sos.as_mut() else {
                    return Err(mps::Error::Malformed {
                        line: number,
                        reason: "SOS member before S1/S2 header",
                    });
                };
                active.entries.push(mps::SosEntry { column, weight });
            }
        }

        Ok(())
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

    #[test]
    fn ignores_secondary_rhs_ranges_and_bounds_vectors_in_free_and_fixed_formats() {
        let free = "\
NAME MULTIVEC
ROWS
 N  OBJ
 L  R1
 L  R2
COLUMNS
    X  OBJ  1  R1  1  R2  1
RHS
    RHS1  R1  10
    RHS2  R1  20  R2  5
    RHS1  R1  12
RANGES
    RNG1  R1  3
    RNG2  R1  9  R2  4
    RNG1  R1  2
BOUNDS
    UP  BND1  X  7
    UP  BND2  X  99
    UP  BND1  X  5
ENDATA
";
        let parsed_free = mps::Mps::parse(free).expect("free multi-vector MPS");
        assert_eq!(
            parsed_free
                .rhs()
                .iter()
                .map(|e| (e.row, e.value.clone()))
                .collect::<Vec<_>>(),
            vec![
                (1, decimal::Decimal::integer(10)),
                (1, decimal::Decimal::integer(12)),
            ]
        );
        assert_eq!(
            parsed_free
                .ranges()
                .iter()
                .map(|e| (e.row, e.value.clone()))
                .collect::<Vec<_>>(),
            vec![
                (1, decimal::Decimal::integer(3)),
                (1, decimal::Decimal::integer(2)),
            ]
        );
        assert_eq!(
            parsed_free
                .bounds()
                .iter()
                .map(|b| (b.column, b.value.clone()))
                .collect::<Vec<_>>(),
            vec![
                (0, Some(decimal::Decimal::integer(7))),
                (0, Some(decimal::Decimal::integer(5))),
            ]
        );

        let fixed = "\
NAME MULTIFIX
ROWS
 N  OBJ
 L  R   1
 L  R   2
COLUMNS
    C   1     OBJ                 1.   R   1               1.
    C   1     R   2               1.
RHS
    RHS 1     R   1              10.
    RHS 2     R   1              20.   R   2               5.
RANGES
    RNG 1     R   1               3.
    RNG 2     R   1               9.   R   2               4.
BOUNDS
 UP BND 1     C   1               7.
 UP BND 2     C   1              99.
ENDATA
";
        let parsed_fixed = mps::Mps::parse(fixed).expect("fixed multi-vector MPS");
        assert_eq!(parsed_fixed.rhs().len(), 1);
        assert_eq!(
            parsed_fixed.rhs().first().map(|e| &e.value),
            Some(&decimal::Decimal::integer(10))
        );
        assert_eq!(parsed_fixed.ranges().len(), 1);
        assert_eq!(
            parsed_fixed.ranges().first().map(|e| &e.value),
            Some(&decimal::Decimal::integer(3))
        );
        assert_eq!(parsed_fixed.bounds().len(), 1);
        assert_eq!(
            parsed_fixed.bounds().first().and_then(|b| b.value.as_ref()),
            Some(&decimal::Decimal::integer(7))
        );
    }
}
