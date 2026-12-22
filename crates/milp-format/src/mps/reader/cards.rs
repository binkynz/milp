//! Section-specific card handlers for the MPS line parser.

use milp_core::raw as core_raw;

use crate::mps::{self, lexer};

impl<'a> super::Parser<'a> {
    pub(super) fn row(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let (kind, name) = if self.cursor.format == super::Format::Free && tokens.len() == 2 {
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
        } else if self.cursor.format == super::Format::Free && tokens.len() < 2 {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a row needs a type and a name",
            });
        } else {
            let parsed = lexer::fixed::fixed_row(number, line)?;
            self.cursor.format = super::Format::Fixed;
            parsed
        };

        let next_index = self.doc.sections.rows().len();
        let Some((_, inserted)) = self.names.rows.lookup_or_insert(name, next_index) else {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "row name table overflow",
            });
        };
        if !inserted {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "duplicate row name",
            });
        }

        self.doc.sections.push_row(mps::Row {
            name: name.to_owned(),
            kind,
        });
        Ok(())
    }

    pub(super) fn column(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let card = match self.cursor.format {
            super::Format::Fixed => lexer::fixed::fixed_column(
                number,
                line,
                &self.names.rows,
                &mut self.cursor.entries_buf,
            )?,
            super::Format::Free => {
                let free = self.free_column(number, tokens);
                self.try_fixed_fallback(free, |rows, _, buf| {
                    lexer::fixed::fixed_column(number, line, rows, buf)
                })?
            }
        };

        match card {
            lexer::ColumnCard::Marker(kind) => self.cursor.marker = kind,
            lexer::ColumnCard::Entries { column } => {
                if !self
                    .names
                    .last_column
                    .is_some_and(|(last_name, _)| last_name == column)
                {
                    self.flush_pending_column();
                    let next_index = self.doc.sections.columns().len();
                    let Some((index, inserted)) =
                        self.names.columns.lookup_or_insert(column, next_index)
                    else {
                        return Err(mps::Error::Malformed {
                            line: number,
                            reason: "column name table overflow",
                        });
                    };
                    if inserted {
                        self.doc.sections.push_column(mps::Column {
                            name: column.to_owned(),
                            kind: self.cursor.marker,
                            entries: Vec::new(),
                        });
                    }
                    self.names.last_column = Some((column, index));
                }
                for entry in self.cursor.entries_buf.drain(..) {
                    if !entry.value.is_zero() {
                        self.cursor.pending_col_entries.push(entry);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn flush_pending_column(&mut self) {
        if let Some((_, last_index)) = self.names.last_column {
            self.doc
                .sections
                .flush_column_entries(last_index, &mut self.cursor.pending_col_entries);
        }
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
        if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a column line needs row and value pairs",
            });
        }

        self.pairs(number, pairs)?;
        Ok(lexer::ColumnCard::Entries { column: name })
    }

    pub(super) fn record_rhs_entries(&mut self, vec_name: &'a str) {
        let selected = self.cursor.rhs_name.get_or_insert(vec_name);
        if *selected == vec_name {
            self.doc
                .sections
                .extend_rhs(self.cursor.entries_buf.drain(..));
        } else {
            self.cursor.entries_buf.clear();
        }
    }

    pub(super) fn record_range_entries(&mut self, vec_name: &'a str) {
        let selected = self.cursor.ranges_name.get_or_insert(vec_name);
        if *selected == vec_name {
            self.doc
                .sections
                .extend_ranges(self.cursor.entries_buf.drain(..));
        } else {
            self.cursor.entries_buf.clear();
        }
    }

    pub(super) fn read_entries(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<&'a str, mps::Error> {
        match self.cursor.format {
            super::Format::Fixed => lexer::fixed::fixed_entries(
                number,
                line,
                &self.names.rows,
                &mut self.cursor.entries_buf,
            ),
            super::Format::Free => {
                let free = self.entries(number, tokens);
                self.try_fixed_fallback(free, |rows, _, buf| {
                    lexer::fixed::fixed_entries(number, line, rows, buf)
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
        let mut iter = pairs.chunks_exact(2);
        for pair in &mut iter {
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
                value: lexer::parse_decimal(value)?,
            });
        }
        if !iter.remainder().is_empty() {
            return Err(mps::Error::Malformed {
                line: number,
                reason: "a value is missing its row",
            });
        }
        Ok(())
    }

    pub(super) fn bound(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let (set_name, bound) = match self.cursor.format {
            super::Format::Fixed => lexer::fixed::fixed_bound(number, line, &self.names.columns)?,
            super::Format::Free => {
                let disambiguated_fixed = match tokens {
                    [kind, _, second]
                        if mps::Limit::parse(kind) == Some(mps::Limit::Binary)
                            && self.names.columns.contains_key(second) =>
                    {
                        lexer::fixed::fixed_bound(number, line, &self.names.columns).ok()
                    }
                    _ => None,
                };
                if let Some(fixed) = disambiguated_fixed {
                    fixed
                } else {
                    let free = lexer::free::free_bound(number, tokens, &self.names.columns);
                    self.try_fixed_fallback(free, |_, cols, _| {
                        lexer::fixed::fixed_bound(number, line, cols)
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
            Err(error) if super::Parser::should_try_fixed(&error) => {
                if let Ok(val) = parse_fixed(
                    &self.names.rows,
                    &self.names.columns,
                    &mut self.cursor.entries_buf,
                ) {
                    self.cursor.format = super::Format::Fixed;
                    Ok(val)
                } else {
                    Err(error)
                }
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn indicator(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let indicator = match self.cursor.format {
            super::Format::Fixed => {
                lexer::fixed::fixed_indicator(number, line, &self.names.rows, &self.names.columns)?
            }
            super::Format::Free => {
                let free = lexer::free::free_indicator(
                    number,
                    tokens,
                    &self.names.rows,
                    &self.names.columns,
                );
                self.try_fixed_fallback(free, |r, c, _| {
                    lexer::fixed::fixed_indicator(number, line, r, c)
                })?
            }
        };

        self.doc.sections.push_indicator(indicator);
        Ok(())
    }

    pub(super) fn sos_line(
        &mut self,
        number: usize,
        line: &'a str,
        tokens: &[&'a str],
    ) -> Result<(), mps::Error> {
        let card = match self.cursor.format {
            super::Format::Fixed => {
                lexer::fixed::fixed_sos_resolved(number, line, &self.names.columns)?
            }
            super::Format::Free => {
                let has_sos = self.cursor.active_sos.is_some();
                let free =
                    lexer::free::free_sos(number, line, tokens, has_sos, &self.names.columns);
                self.try_fixed_fallback(free, |_, c, _| {
                    lexer::fixed::fixed_sos_resolved(number, line, c)
                })?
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
}
