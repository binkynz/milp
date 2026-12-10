//! Canonical MPS text serializer matching the reader's grammar.

use std::fs;
use std::io::Write as _;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;

use milp_core::raw as core_raw;
use milp_exact::decimal;

use crate::mps;

pub(in crate::mps) fn text(mps: &mps::Mps) -> Result<String, mps::Error> {
    Formatter::new(mps).text()
}

pub(in crate::mps) fn write(mps: &mps::Mps, path: &Path) -> Result<(), mps::Error> {
    let io = |source| mps::Error::Io {
        path: path.display().to_string(),
        source,
    };
    let text = text(mps)?;
    let gzipped = path.extension().is_some_and(|extension| extension == "gz");

    if !gzipped {
        return fs::write(path, text).map_err(io);
    }

    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(text.as_bytes()).map_err(io)?;
    fs::write(path, encoder.finish().map_err(io)?).map_err(io)
}

// The text of an MPS file, in the form the reader reads back to the same Mps.
#[derive(Clone, Copy, Debug)]
struct Formatter<'m> {
    mps: &'m mps::Mps,
}

impl<'m> Formatter<'m> {
    // A three-field column line with this second field is a marker line.
    const MARKER: &'static str = "'MARKER'";

    fn new(mps: &'m mps::Mps) -> Formatter<'m> {
        Formatter { mps }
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
        lines.extend(
            self.mps
                .rows()
                .iter()
                .map(|row| format!(" {}  {}", row.kind.token(), row.name)),
        );

        lines.push("COLUMNS".to_owned());
        self.columns(&mut lines)?;

        lines.push("RHS".to_owned());
        for entry in self.mps.rhs() {
            lines.push(format!(
                "    RHS       {:<8}  {}",
                self.row(entry.row)?,
                entry.value
            ));
        }

        if !self.mps.ranges().is_empty() {
            lines.push("RANGES".to_owned());
            for entry in self.mps.ranges() {
                lines.push(format!(
                    "    RNG       {:<8}  {}",
                    self.row(entry.row)?,
                    entry.value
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
                lines.push(Formatter::entry(
                    &column.name,
                    &row.name,
                    &decimal::Decimal::integer(0),
                ));
            }
            for entry in &column.entries {
                lines.push(Formatter::entry(
                    &column.name,
                    self.row(entry.row)?,
                    &entry.value,
                ));
            }
        }
        if marker == core_raw::RawVarKind::Integer {
            lines.push("    MARKER    'MARKER'    'INTEND'".to_owned());
        }

        Ok(())
    }

    fn entry(column: &str, row: &str, value: &decimal::Decimal) -> String {
        // A zero pair in front keeps an entry on a row named like the marker off the marker form;
        // the reader drops the zero.
        if row == Formatter::MARKER {
            format!("    {column:<8}  {row:<8}  0   {row:<8}  {value}")
        } else {
            format!("    {column:<8}  {row:<8}  {value}")
        }
    }

    fn bound(&self, bound: &mps::Bound) -> Result<String, mps::Error> {
        let kind = bound.kind.token();
        let column = self.column_name(bound.column)?;

        Ok(match (&bound.value, bound.kind) {
            (Some(value), _) => format!(" {kind} BND       {column:<8}  {value}"),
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
        let trigger = indicator.active_on.value();

        Ok(format!(" IF {row:<8}  {column:<8}  {trigger}"))
    }

    fn push_sos(&self, sos: &mps::Sos, lines: &mut Vec<String>) -> Result<(), mps::Error> {
        let kind = sos.kind.token();
        let header = match (sos.name.is_empty(), &sos.priority) {
            (true, None) => format!(" {kind}"),
            (true, Some(priority)) => format!(" {kind} {:<8}            {priority}", ""),
            (false, None) => format!(" {kind} {}", sos.name),
            (false, Some(priority)) => format!(" {kind} {:<8}            {priority}", sos.name),
        };
        lines.push(header);
        for entry in &sos.entries {
            let column = self.column_name(entry.column)?;
            let line = match &entry.weight {
                Some(weight) => format!("    {column:<8}            {weight}"),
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
