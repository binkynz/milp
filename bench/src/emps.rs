//! Pure-Rust expander for Netlib's compressed LP format (`emps`).
//!
//! Expands compressed Netlib and Kennington LP archive files into standard fixed-field MPS text,
//! verifying every rotating 71-line checksum and checking every printed decimal against its exact
//! decoded value using [`milp_exact::decimal::Decimal`].
//!
//! # References
//!
//! - David M. Gay (1985), "Electronic mail distribution of linear programming test problems",
//!   Mathematical Programming Society COAL Bulletin 13:10-12.

mod number;
mod reader;

use self::number::Number;
use self::reader::{Cursor, Reader};

/// Pure-Rust decoder for Netlib compressed LP archives.
#[derive(Clone, Copy, Debug, Default)]
pub struct Emps;

impl Emps {
    /// Expands a Netlib compressed LP document into standard MPS text.
    ///
    /// # Panics
    ///
    /// Panics on missing or duplicate `NAME` lines, truncation, invalid lines, checksum
    /// mismatches, or malformed records.
    #[must_use]
    pub fn expand(compressed: &str) -> String {
        Expansion::new(compressed).mps()
    }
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

    fn new(compressed: &'t str) -> Self {
        Self {
            reader: Reader::new(compressed),
            names: Vec::new(),
            numbers: Vec::new(),
            rows: 0,
            text: String::new(),
        }
    }

    fn mps(mut self) -> String {
        let name = loop {
            let line = self
                .reader
                .next()
                .expect("emps: no NAME line: file holds no problem");
            if line.starts_with("NAME") {
                break line;
            }
        };
        self.reader.reset();
        self.text.push_str(name);
        self.text.push('\n');

        let [rows, _, _, nonzeros, _, rhs, _, ranges] = self.statistics::<8>();
        let [_, bounds, numbers] = self.statistics::<3>();
        self.reader.reset();
        self.rows = rows;

        self.read_number_table(numbers);
        self.read_rows(rows);
        self.section("COLUMNS", nonzeros, Part::Columns);
        self.section("RHS", rhs, Part::Rhs);
        self.section("RANGES", ranges, Part::Ranges);
        self.section("BOUNDS", bounds, Part::Bounds);

        self.reader.flush();
        self.text.push_str("ENDATA\n");

        assert!(
            !self.reader.another(),
            "emps: file holds more than one problem"
        );
        self.text
    }

    fn read_number_table(&mut self, count: usize) {
        let mut cursor = Cursor::new("", self.reader.number());
        for _ in 0..count {
            if cursor.is_empty() {
                cursor = self.line();
            }
            self.numbers.push(cursor.number(&[]));
        }
    }

    fn read_rows(&mut self, rows: usize) {
        for _ in 0..rows {
            let line = self.reader.required();
            let mut chars = line.chars();
            let kind = chars.next().unwrap_or_else(|| {
                panic!("emps line {}: empty row line", self.reader.number());
            });
            let row_name = chars.as_str();
            if self.names.is_empty() {
                self.text.push_str("ROWS\n");
            }
            self.push_fmt(format_args!(" {kind}  {row_name}\n"));
            self.names.push(Self::stored(row_name));
        }
    }

    fn statistics<const N: usize>(&mut self) -> [usize; N] {
        let line = self.reader.required();
        let line_no = self.reader.number();
        let values: Vec<usize> = line
            .split_whitespace()
            .take(N)
            .map(|token| {
                let parsed: i64 = token
                    .parse()
                    .unwrap_or_else(|_| panic!("emps line {line_no}: malformed statistics line"));
                if parsed < 0 {
                    0
                } else {
                    match usize::try_from(parsed) {
                        Ok(n) => n,
                        Err(err) => panic!("emps line {line_no}: statistics overflow: {err}"),
                    }
                }
            })
            .collect();
        match values.try_into() {
            Ok(arr) => arr,
            Err(found) => panic!(
                "emps line {line_no}: expected {N} statistics, found {}",
                found.len()
            ),
        }
    }

    fn section(&mut self, head: &str, entries: usize, part: Part) {
        if entries == 0 {
            if matches!(part, Part::Columns | Part::Rhs) {
                self.text.push_str(head);
                self.text.push('\n');
            }
            return;
        }
        self.text.push_str(head);
        self.text.push('\n');

        let mut cursor = Cursor::new("", self.reader.number());
        let mut current = String::new();
        let mut pending: Option<(String, Number)> = None;
        for _ in 0..entries {
            let index = self.next_section_index(&mut cursor, &mut current, &mut pending, part);
            if part == Part::Bounds {
                self.emit_bound(&mut cursor, &current, index);
            } else {
                self.emit_matrix_entry(&mut cursor, &current, index, &mut pending);
            }
        }
        if let Some((row, value)) = pending {
            self.push_fmt(format_args!(
                "    {current:<8.8}  {row:<8.8}  {:.15}\n",
                value.text()
            ));
        }
    }

    fn next_section_index(
        &mut self,
        cursor: &mut Cursor<'t>,
        current: &mut String,
        pending: &mut Option<(String, Number)>,
        part: Part,
    ) -> usize {
        if cursor.is_empty() {
            *cursor = self.line();
        }
        loop {
            let idx = cursor.index();
            if idx != 0 {
                return idx;
            }
            if let Some((row, value)) = pending.take() {
                self.push_fmt(format_args!(
                    "    {current:<8.8}  {row:<8.8}  {:.15}\n",
                    value.text()
                ));
            }
            *current = Self::stored(cursor.text());
            if part == Part::Columns {
                self.names.push(current.clone());
            }
            *cursor = self.line();
        }
    }

    fn emit_bound(&mut self, cursor: &mut Cursor<'t>, current: &str, kind_index: usize) {
        let kind = kind_index
            .checked_sub(1)
            .and_then(|k| Self::BOUNDS.get(k))
            .unwrap_or_else(|| {
                panic!(
                    "emps line {}: bound type out of range",
                    self.reader.number()
                );
            });
        if cursor.is_empty() {
            *cursor = self.line();
        }
        let col_idx = cursor.index();
        let column = self.name(self.rows + col_idx);
        if matches!(*kind, "FR" | "MI" | "PL") {
            self.push_fmt(format_args!(" {kind} {current:<8.8}  {column:.8}\n"));
        } else {
            let value = self.value(cursor);
            self.push_fmt(format_args!(
                " {kind} {current:<8.8}  {column:<8.8}  {:.15}\n",
                value.text()
            ));
        }
    }

    fn emit_matrix_entry(
        &mut self,
        cursor: &mut Cursor<'t>,
        current: &str,
        row_index: usize,
        pending: &mut Option<(String, Number)>,
    ) {
        let row = self.name(row_index);
        let value = self.value(cursor);
        match pending.take() {
            None => *pending = Some((row, value)),
            Some((first, earlier)) => {
                self.push_fmt(format_args!(
                    "    {current:<8.8}  {first:<8.8}  {:<15.15}{row:<8.8}  {:.15}\n",
                    earlier.text(),
                    value.text()
                ));
            }
        }
    }

    fn value(&mut self, cursor: &mut Cursor<'t>) -> Number {
        if cursor.is_empty() {
            *cursor = self.line();
        }
        let val = cursor.number(&self.numbers);
        assert!(
            val.faithful(),
            "emps line {}: printed number differs from decoded value",
            self.reader.number()
        );
        val
    }

    fn line(&mut self) -> Cursor<'t> {
        let line = self.reader.required();
        Cursor::new(line, self.reader.number())
    }

    fn name(&self, index: usize) -> String {
        index
            .checked_sub(1)
            .and_then(|slot| self.names.get(slot))
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                    "emps line {}: name index out of range",
                    self.reader.number()
                );
            })
    }

    fn stored(name: &str) -> String {
        name.chars().take(Self::NAME).collect()
    }

    fn push_fmt(&mut self, args: std::fmt::Arguments<'_>) {
        std::fmt::Write::write_fmt(&mut self.text, args).expect("emps: formatting MPS line failed");
    }
}
