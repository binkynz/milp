//! Canonical MPS text serializer matching the reader's grammar.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;

pub(super) fn text(mps: &mps::Mps) -> Result<String, mps::Error> {
    Formatter::new(mps).text()
}

pub(super) fn write(mps: &mps::Mps, path: &Path) -> Result<(), mps::Error> {
    let io = |source| mps::Error::Io {
        path: path.display().to_string(),
        source,
    };
    let text = text(mps)?;
    let gzipped = path.extension().is_some_and(|extension| extension == "gz");

    if !gzipped {
        return fs::write(path, text).map_err(io);
    }

    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    encoder.write_all(text.as_bytes()).map_err(io)?;
    fs::write(path, encoder.finish().map_err(io)?).map_err(io)
}

// The text of an MPS file, in the form the reader reads back to the same Mps.
struct Formatter<'m> {
    mps: &'m mps::Mps,
    fixed_width: bool,
    out: String,
    scratch: String,
}

impl<'m> Formatter<'m> {
    // A three-field column line with this second field is a marker line.
    const MARKER: &'static str = "'MARKER'";
    const FIXED_NAME_WIDTH: usize = 8;
    const FIXED_VALUE_WIDTH: usize = 12;

    fn new(mps: &'m mps::Mps) -> Formatter<'m> {
        let has_ws = |name: &str| name.bytes().any(|b| b.is_ascii_whitespace());
        let fixed_width = mps.rows().iter().any(|row| has_ws(&row.name))
            || mps.columns().iter().any(|column| has_ws(&column.name))
            || mps.sos().iter().any(|sos| has_ws(&sos.name));
        let col_entries: usize = mps.columns().iter().map(|c| c.entries.len()).sum();
        let line_est = mps
            .rows()
            .len()
            .saturating_add(col_entries)
            .saturating_add(mps.rhs().len())
            .saturating_add(mps.ranges().len())
            .saturating_add(mps.bounds().len())
            .saturating_add(mps.indicators().len())
            .saturating_add(mps.sos().len())
            .saturating_add(16);
        Formatter {
            mps,
            fixed_width,
            out: String::with_capacity(line_est.saturating_mul(28)),
            scratch: String::new(),
        }
    }

    pub(super) fn text(mut self) -> Result<String, mps::Error> {
        self.out.push_str("NAME          ");
        self.out.push_str(self.mps.name());
        self.out.push('\n');
        if self.mps.sense() == mps::Sense::Maximise {
            self.out.push_str("OBJSENSE\n    MAX\n");
        }
        if let Some(objname) = self.mps.objname() {
            self.out.push_str("OBJNAME\n    ");
            self.out.push_str(objname);
            self.out.push('\n');
        }

        self.out.push_str("ROWS\n");
        for row in self.mps.rows() {
            self.check_name(&row.name)?;
            self.out.push(' ');
            self.out.push_str(row.kind.token());
            self.out.push_str("  ");
            self.out.push_str(&row.name);
            self.out.push('\n');
        }

        self.out.push_str("COLUMNS\n");
        self.write_columns()?;

        self.out.push_str("RHS\n");
        for entry in self.mps.rhs() {
            let row_name = self.row(entry.row)?;
            self.check_name(row_name)?;
            self.out.push_str("    RHS       ");
            push_padded(&mut self.out, row_name, Formatter::FIXED_NAME_WIDTH);
            self.out.push_str("  ");
            self.push_decimal(row_name, &entry.value)?;
            self.out.push('\n');
        }

        if !self.mps.ranges().is_empty() {
            self.out.push_str("RANGES\n");
            for entry in self.mps.ranges() {
                let row_name = self.row(entry.row)?;
                self.check_name(row_name)?;
                self.out.push_str("    RNG       ");
                push_padded(&mut self.out, row_name, Formatter::FIXED_NAME_WIDTH);
                self.out.push_str("  ");
                self.push_decimal(row_name, &entry.value)?;
                self.out.push('\n');
            }
        }

        if !self.mps.bounds().is_empty() {
            self.out.push_str("BOUNDS\n");
            for bound in self.mps.bounds() {
                self.push_bound(bound)?;
            }
        }

        if !self.mps.indicators().is_empty() {
            self.out.push_str("INDICATORS\n");
            for indicator in self.mps.indicators() {
                self.push_indicator(indicator)?;
            }
        }

        if !self.mps.sos().is_empty() {
            self.out.push_str("SOS\n");
            for sos in self.mps.sos() {
                self.push_sos(sos)?;
            }
        }

        self.out.push_str("ENDATA\n");
        Ok(self.out)
    }

    fn write_columns(&mut self) -> Result<(), mps::Error> {
        let mut marker = core_raw::RawVarKind::Continuous;

        for column in self.mps.columns() {
            if column.kind != marker {
                let token = match column.kind {
                    core_raw::RawVarKind::Integer => "'INTORG'",
                    core_raw::RawVarKind::Continuous => "'INTEND'",
                };
                self.out.push_str("    MARKER    'MARKER'    ");
                self.out.push_str(token);
                self.out.push('\n');
                marker = column.kind;
            }
            // A column is declared only by its entry lines; the reader drops this zero again.
            if column.entries.is_empty() {
                let row = self.mps.rows().first().ok_or(mps::Error::Unwritable {
                    column: column.name.clone(),
                    reason: "it has no entries and the file has no row to declare it on",
                })?;
                self.push_entry(&column.name, &row.name, &decimal::Decimal::integer(0))?;
            }
            for entry in &column.entries {
                self.push_entry(&column.name, self.row(entry.row)?, &entry.value)?;
            }
        }
        if marker == core_raw::RawVarKind::Integer {
            self.out.push_str("    MARKER    'MARKER'    'INTEND'\n");
        }

        Ok(())
    }

    fn push_decimal(&mut self, owner: &str, value: &decimal::Decimal) -> Result<(), mps::Error> {
        if !self.fixed_width {
            let _ = write!(&mut self.out, "{value}");
            return Ok(());
        }
        self.scratch.clear();
        let _ = write!(&mut self.scratch, "{value}");
        if self.scratch.len() <= Formatter::FIXED_VALUE_WIDTH {
            self.out.push_str(&self.scratch);
            return Ok(());
        }
        let exp = value.exponent();
        if exp != 0 {
            let sign = if value.is_negative() { "-" } else { "" };
            let abs_val = value.abs();
            self.scratch.clear();
            let _ = write!(&mut self.scratch, "{sign}{}e{exp}", abs_val.mantissa());
            if self.scratch.len() <= Formatter::FIXED_VALUE_WIDTH {
                self.out.push_str(&self.scratch);
                return Ok(());
            }
            // Rebuild plain form for leading-zero stripping check below.
            self.scratch.clear();
            let _ = write!(&mut self.scratch, "{value}");
        }
        if let Some(frac) = self.scratch.strip_prefix("0.") {
            if 1_usize.saturating_add(frac.len()) <= Formatter::FIXED_VALUE_WIDTH {
                self.out.push('.');
                self.out.push_str(frac);
                return Ok(());
            }
        } else if let Some(frac) = self.scratch.strip_prefix("-0.")
            && 2_usize.saturating_add(frac.len()) <= Formatter::FIXED_VALUE_WIDTH
        {
            self.out.push_str("-.");
            self.out.push_str(frac);
            return Ok(());
        }
        Err(mps::Error::Unwritable {
            column: owner.to_owned(),
            reason: "value exceeds the 12-character fixed-width MPS field",
        })
    }

    fn check_name(&self, name: &str) -> Result<(), mps::Error> {
        if !self.fixed_width {
            return Ok(());
        }
        if !name.is_ascii() {
            return Err(mps::Error::Unwritable {
                column: name.to_owned(),
                reason: "name contains non-ASCII characters in fixed-width MPS mode",
            });
        }
        if name.bytes().any(|b| !b.is_ascii_graphic() && b != b' ') {
            return Err(mps::Error::Unwritable {
                column: name.to_owned(),
                reason: "name contains control characters in fixed-width MPS mode",
            });
        }
        if name.starts_with(' ') || name.ends_with(' ') {
            return Err(mps::Error::Unwritable {
                column: name.to_owned(),
                reason: "name has leading or trailing spaces in fixed-width MPS mode",
            });
        }
        if name.len() > Formatter::FIXED_NAME_WIDTH {
            return Err(mps::Error::Unwritable {
                column: name.to_owned(),
                reason: "name exceeds the 8-character fixed-width MPS field",
            });
        }

        Ok(())
    }

    fn push_entry(
        &mut self,
        column: &str,
        row: &str,
        value: &decimal::Decimal,
    ) -> Result<(), mps::Error> {
        self.check_name(column)?;
        self.check_name(row)?;
        // A zero pair in front keeps an entry on a row named like the marker off the marker form;
        // the reader drops the zero.
        self.out.push_str("    ");
        push_padded(&mut self.out, column, Formatter::FIXED_NAME_WIDTH);
        self.out.push_str("  ");
        push_padded(&mut self.out, row, Formatter::FIXED_NAME_WIDTH);
        self.out.push_str("  ");
        if row == Formatter::MARKER {
            self.out.push_str("0              ");
            push_padded(&mut self.out, row, Formatter::FIXED_NAME_WIDTH);
            self.out.push_str("  ");
        }
        self.push_decimal(column, value)?;
        self.out.push('\n');
        Ok(())
    }

    fn push_bound(&mut self, bound: &mps::Bound) -> Result<(), mps::Error> {
        let kind = bound.kind.token();
        let column = self.column_name(bound.column)?;
        self.check_name(column)?;

        match (&bound.value, bound.kind) {
            (Some(value), _) => {
                self.out.push(' ');
                self.out.push_str(kind);
                self.out.push_str(" BND       ");
                push_padded(&mut self.out, column, Formatter::FIXED_NAME_WIDTH);
                self.out.push_str("  ");
                self.push_decimal(column, value)?;
                self.out.push('\n');
            }
            // Two fields after BV read as a column and its value when they can, so the
            // column stands alone.
            (None, mps::Limit::Binary) => {
                self.out.push(' ');
                self.out.push_str(kind);
                self.out.push(' ');
                self.out.push_str(column);
                self.out.push('\n');
            }
            // The reader reads the two fields of a valued bound as a column and its value.
            (None, limit) if limit.valued() => {
                return Err(mps::Error::Unwritable {
                    column: column.to_owned(),
                    reason: "an UP, LO, FX, UI or LI bound on it has no value",
                });
            }
            (None, _) => {
                self.out.push(' ');
                self.out.push_str(kind);
                self.out.push_str(" BND       ");
                self.out.push_str(column);
                self.out.push('\n');
            }
        }
        Ok(())
    }

    fn push_indicator(&mut self, indicator: &mps::Indicator) -> Result<(), mps::Error> {
        let row = self.row(indicator.row)?;
        let column = self.column_name(indicator.column)?;
        self.check_name(row)?;
        self.check_name(column)?;
        let trigger = indicator.active_on.value();

        self.out.push_str(" IF ");
        push_padded(&mut self.out, row, Formatter::FIXED_NAME_WIDTH);
        self.out.push_str("  ");
        push_padded(&mut self.out, column, Formatter::FIXED_NAME_WIDTH);
        self.out.push_str("  ");
        let _ = writeln!(&mut self.out, "{trigger}");
        Ok(())
    }

    fn push_sos(&mut self, sos: &mps::Sos) -> Result<(), mps::Error> {
        let kind = sos.kind.token();
        let owner = if sos.name.is_empty() { kind } else { &sos.name };
        if !sos.name.is_empty() {
            self.check_name(&sos.name)?;
        }
        self.out.push(' ');
        self.out.push_str(kind);
        match (sos.name.is_empty(), &sos.priority) {
            (true, None) => {}
            (true, Some(priority)) => {
                self.out.push_str("                     ");
                self.push_decimal(owner, priority)?;
            }
            (false, None) => {
                self.out.push(' ');
                self.out.push_str(&sos.name);
            }
            (false, Some(priority)) => {
                self.out.push(' ');
                push_padded(&mut self.out, &sos.name, Formatter::FIXED_NAME_WIDTH);
                self.out.push_str("            ");
                self.push_decimal(owner, priority)?;
            }
        }
        self.out.push('\n');
        for entry in &sos.entries {
            let column = self.column_name(entry.column)?;
            self.check_name(column)?;
            self.out.push_str("    ");
            match &entry.weight {
                Some(weight) => {
                    push_padded(&mut self.out, column, Formatter::FIXED_NAME_WIDTH);
                    self.out.push_str("            ");
                    self.push_decimal(column, weight)?;
                }
                None => self.out.push_str(column),
            }
            self.out.push('\n');
        }

        Ok(())
    }

    fn column_name(&self, index: usize) -> Result<&'m str, mps::Error> {
        self.mps
            .columns()
            .get(index)
            .map(|column| column.name.as_str())
            .ok_or(mps::Error::Dangling {
                what: "column",
                index,
            })
    }

    fn row(&self, index: usize) -> Result<&'m str, mps::Error> {
        self.mps
            .rows()
            .get(index)
            .map(|row| row.name.as_str())
            .ok_or(mps::Error::Dangling { what: "row", index })
    }
}

fn push_padded(out: &mut String, text: &str, width: usize) {
    out.push_str(text);
    let len = if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    };
    for _ in len..width {
        out.push(' ');
    }
}

#[cfg(test)]
mod tests {
    use milp_core::raw as core_raw;
    use milp_exact::decimal;

    use crate::mps;

    #[test]
    fn writer_preserves_exact_padding_for_marker_row_and_sos_variants() {
        let one = decimal::Decimal::integer(1);
        let two = decimal::Decimal::integer(2);
        let ten = decimal::Decimal::integer(10);
        let rows = vec![mps::Row {
            name: "'MARKER'".to_owned(),
            kind: mps::Kind::Less,
        }];
        let cols = vec![
            mps::Column {
                name: "X1".to_owned(),
                kind: core_raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 0,
                    value: one.clone(),
                }],
            },
            mps::Column {
                name: "X2".to_owned(),
                kind: core_raw::RawVarKind::Continuous,
                entries: vec![mps::Entry {
                    row: 0,
                    value: two.clone(),
                }],
            },
        ];
        let sos = vec![
            mps::Sos {
                kind: mps::SosKind::S1,
                name: String::new(),
                priority: Some(ten.clone()),
                entries: vec![mps::SosEntry {
                    column: 0,
                    weight: Some(one),
                }],
            },
            mps::Sos {
                kind: mps::SosKind::S2,
                name: "SSET".to_owned(),
                priority: Some(ten),
                entries: vec![mps::SosEntry {
                    column: 1,
                    weight: None,
                }],
            },
        ];
        let sections = mps::Sections::new(rows, cols, Vec::new(), Vec::new(), Vec::new());
        let model = mps::Mps::new("EDGE".to_owned(), mps::Sense::Minimise, sections).with_sos(sos);
        let text = model.text();
        assert!(text.is_ok());
        let text = text.unwrap_or_default();
        assert!(
            text.contains("    X1        'MARKER'  0              'MARKER'  1\n"),
            "marker-named row padding mismatch:\n{text}"
        );
        assert!(
            text.contains(" S1                     10\n"),
            "unnamed SOS with priority padding mismatch:\n{text}"
        );
        assert!(
            text.contains(" S2 SSET                10\n"),
            "named SOS with priority padding mismatch:\n{text}"
        );
        assert!(
            text.contains("    X1                  1\n"),
            "SOS entry with weight padding mismatch:\n{text}"
        );
        assert!(
            text.contains("    X2\n"),
            "SOS entry without weight mismatch:\n{text}"
        );
    }

    #[test]
    fn writer_fixed_width_push_decimal_falls_back_from_sci_to_leading_zero_strip() {
        // 0.12345678901 (13 chars plain):
        //   sci = "12345678901e-11" (15 chars, > 12 -> fails sci check)
        //   strip "0." -> ".12345678901" (12 chars, fits!).
        // -0.1234567891 (13 chars plain):
        //   sci = "-1234567891e-10" (15 chars, > 12 -> fails sci check)
        //   strip "-0." -> "-.1234567891" (12 chars, fits!).
        let pos = "0.12345678901".parse::<decimal::Decimal>();
        let neg = "-0.1234567891".parse::<decimal::Decimal>();
        assert!(pos.is_ok() && neg.is_ok());
        let (Ok(pos), Ok(neg)) = (pos, neg) else {
            return;
        };
        let rows = vec![mps::Row {
            name: "R 1".to_owned(),
            kind: mps::Kind::Less,
        }];
        let cols = vec![
            mps::Column {
                name: "C 1".to_owned(),
                kind: core_raw::RawVarKind::Continuous,
                entries: vec![mps::Entry { row: 0, value: pos }],
            },
            mps::Column {
                name: "C 2".to_owned(),
                kind: core_raw::RawVarKind::Continuous,
                entries: vec![mps::Entry { row: 0, value: neg }],
            },
        ];
        let sections = mps::Sections::new(rows, cols, Vec::new(), Vec::new(), Vec::new());
        let model = mps::Mps::new("SCI".to_owned(), mps::Sense::Minimise, sections);
        let text = model.text();
        assert!(text.is_ok());
        let text = text.unwrap_or_default();
        assert!(
            text.contains("    C 1       R 1       .12345678901\n"),
            "expected positive leading-zero strip fallback:\n{text}"
        );
        assert!(
            text.contains("    C 2       R 1       -.1234567891\n"),
            "expected negative leading-zero strip fallback:\n{text}"
        );
    }
}
