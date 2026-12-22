//! Canonical MPS text serializer matching the reader's grammar.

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
#[derive(Clone, Copy, Debug)]
struct Formatter<'m> {
    mps: &'m mps::Mps,
    fixed_width: bool,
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
        Formatter { mps, fixed_width }
    }

    pub(super) fn text(&self) -> Result<String, mps::Error> {
        let mut lines = vec![format!("NAME          {}", self.mps.name())];
        if self.mps.sense() == mps::Sense::Maximise {
            lines.push("OBJSENSE".to_owned());
            lines.push("    MAX".to_owned());
        }
        if let Some(objname) = self.mps.objname() {
            lines.push("OBJNAME".to_owned());
            lines.push(format!("    {objname}"));
        }

        lines.push("ROWS".to_owned());
        for row in self.mps.rows() {
            self.check_name(&row.name)?;
            lines.push(format!(" {}  {}", row.kind.token(), row.name));
        }

        lines.push("COLUMNS".to_owned());
        self.columns(&mut lines)?;

        lines.push("RHS".to_owned());
        for entry in self.mps.rhs() {
            let row_name = self.row(entry.row)?;
            self.check_name(row_name)?;
            lines.push(format!(
                "    RHS       {row_name:<8}  {}",
                self.format_decimal(row_name, &entry.value)?
            ));
        }

        if !self.mps.ranges().is_empty() {
            lines.push("RANGES".to_owned());
            for entry in self.mps.ranges() {
                let row_name = self.row(entry.row)?;
                self.check_name(row_name)?;
                lines.push(format!(
                    "    RNG       {row_name:<8}  {}",
                    self.format_decimal(row_name, &entry.value)?
                ));
            }
        }

        if !self.mps.bounds().is_empty() {
            lines.push("BOUNDS".to_owned());
            for bound in self.mps.bounds() {
                lines.push(self.bound(bound)?);
            }
        }

        if !self.mps.indicators().is_empty() {
            lines.push("INDICATORS".to_owned());
            for indicator in self.mps.indicators() {
                lines.push(self.indicator(indicator)?);
            }
        }

        if !self.mps.sos().is_empty() {
            lines.push("SOS".to_owned());
            for sos in self.mps.sos() {
                self.push_sos(sos, &mut lines)?;
            }
        }

        lines.push("ENDATA".to_owned());
        Ok(lines.into_iter().map(|line| line + "\n").collect())
    }

    fn columns(&self, lines: &mut Vec<String>) -> Result<(), mps::Error> {
        let mut marker = core_raw::RawVarKind::Continuous;

        for column in self.mps.columns() {
            if column.kind != marker {
                let token = match column.kind {
                    core_raw::RawVarKind::Integer => "'INTORG'",
                    core_raw::RawVarKind::Continuous => "'INTEND'",
                };
                lines.push(format!("    MARKER    'MARKER'    {token}"));
                marker = column.kind;
            }
            // A column is declared only by its entry lines; the reader drops this zero again.
            if column.entries.is_empty() {
                let row = self.mps.rows().first().ok_or(mps::Error::Unwritable {
                    column: column.name.clone(),
                    reason: "it has no entries and the file has no row to declare it on",
                })?;
                lines.push(self.entry(&column.name, &row.name, &decimal::Decimal::integer(0))?);
            }
            for entry in &column.entries {
                lines.push(self.entry(&column.name, self.row(entry.row)?, &entry.value)?);
            }
        }
        if marker == core_raw::RawVarKind::Integer {
            lines.push("    MARKER    'MARKER'    'INTEND'".to_owned());
        }

        Ok(())
    }

    fn format_decimal(&self, owner: &str, value: &decimal::Decimal) -> Result<String, mps::Error> {
        let plain = value.to_string();
        if !self.fixed_width || plain.len() <= Formatter::FIXED_VALUE_WIDTH {
            return Ok(plain);
        }
        let exp = value.exponent();
        if exp != 0 {
            let sign = if value.is_negative() { "-" } else { "" };
            let abs_digits = value.abs().mantissa().to_string();
            let sci = format!("{sign}{abs_digits}e{exp}");
            if sci.len() <= Formatter::FIXED_VALUE_WIDTH {
                return Ok(sci);
            }
        }
        if let Some(frac) = plain.strip_prefix("0.") {
            let compact = format!(".{frac}");
            if compact.len() <= Formatter::FIXED_VALUE_WIDTH {
                return Ok(compact);
            }
        } else if let Some(frac) = plain.strip_prefix("-0.") {
            let compact = format!("-.{frac}");
            if compact.len() <= Formatter::FIXED_VALUE_WIDTH {
                return Ok(compact);
            }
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

    fn entry(
        &self,
        column: &str,
        row: &str,
        value: &decimal::Decimal,
    ) -> Result<String, mps::Error> {
        self.check_name(column)?;
        self.check_name(row)?;
        let formatted = self.format_decimal(column, value)?;
        // A zero pair in front keeps an entry on a row named like the marker off the marker form;
        // the reader drops the zero.
        Ok(if row == Formatter::MARKER {
            format!(
                "    {column:<8}  {row:<8}  {:<12}   {row:<8}  {formatted}",
                0
            )
        } else {
            format!("    {column:<8}  {row:<8}  {formatted}")
        })
    }

    fn bound(&self, bound: &mps::Bound) -> Result<String, mps::Error> {
        let kind = bound.kind.token();
        let column = self.column_name(bound.column)?;
        self.check_name(column)?;

        Ok(match (&bound.value, bound.kind) {
            (Some(value), _) => format!(
                " {kind} BND       {column:<8}  {}",
                self.format_decimal(column, value)?
            ),
            // Two fields after BV read as a column and its value when they can, so the
            // column stands alone.
            (None, mps::Limit::Binary) => format!(" {kind} {column}"),
            // The reader reads the two fields of a valued bound as a column and its value.
            (None, limit) if limit.valued() => {
                return Err(mps::Error::Unwritable {
                    column: column.to_owned(),
                    reason: "an UP, LO, FX, UI or LI bound on it has no value",
                });
            }
            (None, _) => format!(" {kind} BND       {column}"),
        })
    }

    fn indicator(&self, indicator: &mps::Indicator) -> Result<String, mps::Error> {
        let row = self.row(indicator.row)?;
        let column = self.column_name(indicator.column)?;
        self.check_name(row)?;
        self.check_name(column)?;
        let trigger = indicator.active_on.value();

        Ok(format!(" IF {row:<8}  {column:<8}  {trigger}"))
    }

    fn push_sos(&self, sos: &mps::Sos, lines: &mut Vec<String>) -> Result<(), mps::Error> {
        let kind = sos.kind.token();
        let owner = if sos.name.is_empty() { kind } else { &sos.name };
        if !sos.name.is_empty() {
            self.check_name(&sos.name)?;
        }
        let header = match (sos.name.is_empty(), &sos.priority) {
            (true, None) => format!(" {kind}"),
            (true, Some(priority)) => format!(
                " {kind} {:<8}            {}",
                "",
                self.format_decimal(owner, priority)?
            ),
            (false, None) => format!(" {kind} {}", sos.name),
            (false, Some(priority)) => format!(
                " {kind} {:<8}            {}",
                sos.name,
                self.format_decimal(owner, priority)?
            ),
        };
        lines.push(header);
        for entry in &sos.entries {
            let column = self.column_name(entry.column)?;
            self.check_name(column)?;
            let line = match &entry.weight {
                Some(weight) => {
                    format!(
                        "    {column:<8}            {}",
                        self.format_decimal(column, weight)?
                    )
                }
                None => format!("    {column}"),
            };
            lines.push(line);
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
