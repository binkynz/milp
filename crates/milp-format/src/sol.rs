//! Exact rational `.sol`, `.sol.gz`, and `.json` primal solution parser and writer.
//!
//! Parses and serializes primal solution records directly into exact [`number::Rational`] values
//! without intermediate floating-point conversion or a `serde` dependency. Both line-oriented
//! `.sol` files (`=status=`, `=obj=`, `<var> <value>`) and structured `.json` objects (`status`,
//! `objective`, `values`) accept integers, reduced fractions (`"3/2"`), fixed decimals (`"-0.25"`),
//! and scientific notation (`"1e-3"`), while rejecting duplicate variable entries and malformed
//! syntax.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use thiserror::Error;

use milp_exact::number;

/// Supported primal solution serialization formats.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SolutionFormat {
    /// Line-oriented `.sol` text format (`=status=`, `=obj=`, and `<name> <value>` lines).
    Sol,
    /// Structured JSON object format with exact rational or decimal strings.
    Json,
}

impl SolutionFormat {
    /// Infers the solution format from `path`, ignoring a trailing `.gz` compression suffix.
    pub fn from_path(path: &Path) -> SolutionFormat {
        let effective = if is_gzip_path(path) {
            path.file_stem().map(Path::new)
        } else {
            Some(path)
        };

        match effective
            .and_then(|inner| inner.extension())
            .and_then(|ext| ext.to_str())
        {
            Some(ext) if ext.eq_ignore_ascii_case("json") => SolutionFormat::Json,
            _ => SolutionFormat::Sol,
        }
    }

    /// Parses solution `text` according to this format.
    pub fn parse(self, text: &str) -> Result<SolutionRecord, SolError> {
        match self {
            SolutionFormat::Sol => parse_sol(text),
            SolutionFormat::Json => parse_json(text),
        }
    }

    /// Formats `record` into text according to this format.
    pub fn write(self, record: &SolutionRecord) -> String {
        match self {
            SolutionFormat::Sol => write_sol(record),
            SolutionFormat::Json => write_json(record),
        }
    }
}

/// Exact primal solution metadata and variable assignments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SolutionRecord {
    /// Optional solution status string (for example `"optimal"`).
    pub status: Option<String>,
    /// Optional exact rational objective value.
    pub objective: Option<number::Rational>,
    /// Exact rational assignments keyed by canonical variable name.
    pub values: BTreeMap<String, number::Rational>,
}

/// Errors returned while reading, parsing, or writing `.sol` or `.json` solution files.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SolError {
    /// Filesystem or gzip stream I/O failure.
    #[error("solution I/O error at {path}: {source}")]
    Io {
        /// File path associated with the failed operation.
        path: String,
        /// Underlying OS or gzip error.
        source: io::Error,
    },
    /// Solution file bytes were not valid UTF-8.
    #[error("solution file is not valid UTF-8")]
    Encoding,
    /// Syntax or structural error in a `.sol` line.
    #[error("malformed .sol line {line}: {message}")]
    MalformedSol {
        /// 1-based source line number.
        line: usize,
        /// Description of the syntax violation.
        message: String,
    },
    /// Syntax or schema error in a JSON solution document.
    #[error("malformed JSON solution: {message}")]
    MalformedJson {
        /// Description of the JSON syntax or schema violation.
        message: String,
    },
    /// Same variable name appeared more than once in a single solution record.
    #[error("duplicate variable `{name}`")]
    DuplicateVariable {
        /// Duplicated variable name.
        name: String,
    },
    /// Same header directive (`=status=`, `=obj=`, or top-level JSON field) appeared twice.
    #[error("duplicate directive `{name}`")]
    DuplicateDirective {
        /// Duplicated directive or field name.
        name: String,
    },
    /// Numeric literal could not be parsed into an exact [`number::Rational`].
    #[error("invalid exact numeric value `{value}`: {source}")]
    InvalidNumber {
        /// Offending numeric literal.
        value: String,
        /// Underlying exact rational parse failure.
        source: number::NumericError,
    },
}

/// Parses a plain-text `.sol` solution document into an exact [`SolutionRecord`].
///
/// Blank lines and `#` comments are ignored. Recognizes `=status= <text>` and `=obj= <value>`
/// header lines, ignores other `=<tag>=` metadata lines, and rejects duplicate variables, duplicate
/// directives, malformed lines, or invalid numeric tokens.
pub fn parse_sol(text: &str) -> Result<SolutionRecord, SolError> {
    let mut status: Option<String> = None;
    let mut objective: Option<number::Rational> = None;
    let mut values = BTreeMap::new();

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let mut parts = trimmed.split_whitespace();
        let Some(head) = parts.next() else {
            continue;
        };

        if head == "=status=" {
            if status.is_some() {
                return Err(SolError::DuplicateDirective {
                    name: String::from("=status="),
                });
            }
            let rest = trimmed.strip_prefix("=status=").unwrap_or("").trim();
            if rest.is_empty() {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: String::from("missing status value after `=status=`"),
                });
            }
            status = Some(rest.to_owned());
        } else if head == "=obj=" {
            if objective.is_some() {
                return Err(SolError::DuplicateDirective {
                    name: String::from("=obj="),
                });
            }
            let Some(raw) = parts.next() else {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: String::from("missing objective value after `=obj=`"),
                });
            };
            if parts.next().is_some() {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: String::from("unexpected trailing token after `=obj=` value"),
                });
            }
            objective = Some(parse_rational(raw)?);
        } else if head.starts_with('=') {
            if !head.ends_with('=') || head.len() <= 2 {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: format!("malformed directive `{head}`"),
                });
            }
        } else {
            let Some(raw) = parts.next() else {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: format!("expected `<name> <value>` for `{head}`"),
                });
            };
            if parts.next().is_some() {
                return Err(SolError::MalformedSol {
                    line: line_no,
                    message: format!("unexpected trailing token for variable `{head}`"),
                });
            }
            if values.contains_key(head) {
                return Err(SolError::DuplicateVariable {
                    name: head.to_owned(),
                });
            }
            values.insert(head.to_owned(), parse_rational(raw)?);
        }
    }

    Ok(SolutionRecord {
        status,
        objective,
        values,
    })
}

/// Parses a JSON solution document into an exact [`SolutionRecord`] without `serde`.
///
/// Expects a JSON object with optional `"status"` (string or `null`), optional `"objective"`
/// (exact rational/decimal string or `null`), and optional `"values"` (object mapping variable
/// names to exact rational/decimal strings). Rejects duplicate keys, unknown fields, and
/// malformed JSON.
pub fn parse_json(text: &str) -> Result<SolutionRecord, SolError> {
    JsonParser::new(text).parse_record()
}

/// Reads and parses a `.sol`, `.sol.gz`, `.json`, or `.json.gz` file from `path`.
pub fn read_file(path: &Path) -> Result<SolutionRecord, SolError> {
    let io_err = |source| SolError::Io {
        path: path.display().to_string(),
        source,
    };
    let bytes = fs::read(path).map_err(io_err)?;
    let raw = if is_gzip_path(path) {
        let mut decoded = Vec::new();
        GzDecoder::new(bytes.as_slice())
            .read_to_end(&mut decoded)
            .map_err(io_err)?;
        decoded
    } else {
        bytes
    };

    let text = String::from_utf8(raw).map_err(|_| SolError::Encoding)?;
    SolutionFormat::from_path(path).parse(&text)
}

/// Formats `record` as plain-text `.sol` lines.
pub fn write_sol(record: &SolutionRecord) -> String {
    let mut out = String::new();
    if let Some(status) = &record.status {
        let _ = writeln!(out, "=status= {status}");
    }
    if let Some(objective) = &record.objective {
        let _ = writeln!(out, "=obj= {objective}");
    }
    for (name, value) in &record.values {
        let _ = writeln!(out, "{name} {value}");
    }

    out
}

/// Formats `record` as a pretty-printed JSON object with exact rational strings.
pub fn write_json(record: &SolutionRecord) -> String {
    let mut out = String::from("{\n");
    let mut need_comma = false;

    if let Some(status) = &record.status {
        out.push_str("  \"status\": ");
        push_json_string(&mut out, status);
        need_comma = true;
    }
    if let Some(objective) = &record.objective {
        if need_comma {
            out.push_str(",\n");
        }
        out.push_str("  \"objective\": ");
        push_json_string(&mut out, &objective.to_string());
        need_comma = true;
    }
    if need_comma {
        out.push_str(",\n");
    }

    if record.values.is_empty() {
        out.push_str("  \"values\": {}\n}\n");
        return out;
    }

    out.push_str("  \"values\": {\n");
    let count = record.values.len();
    for (idx, (name, value)) in record.values.iter().enumerate() {
        out.push_str("    ");
        push_json_string(&mut out, name);
        out.push_str(": ");
        push_json_string(&mut out, &value.to_string());
        if idx + 1 < count {
            out.push_str(",\n");
        } else {
            out.push('\n');
        }
    }
    out.push_str("  }\n}\n");

    out
}

/// Formats and writes `record` to `path`, inferring format and `.gz` compression from the path.
pub fn write_file(path: &Path, record: &SolutionRecord) -> Result<(), SolError> {
    let io_err = |source| SolError::Io {
        path: path.display().to_string(),
        source,
    };
    let text = SolutionFormat::from_path(path).write(record);

    if !is_gzip_path(path) {
        return fs::write(path, text).map_err(io_err);
    }

    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(text.as_bytes()).map_err(io_err)?;
    let compressed = encoder.finish().map_err(io_err)?;

    fs::write(path, compressed).map_err(io_err)
}

fn is_gzip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
}

fn parse_rational(raw: &str) -> Result<number::Rational, SolError> {
    let trimmed = raw.trim();
    trimmed
        .parse::<number::Rational>()
        .map_err(|source| SolError::InvalidNumber {
            value: raw.to_owned(),
            source,
        })
}

fn push_json_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> JsonParser<'a> {
        JsonParser {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, message: impl Into<String>) -> SolError {
        SolError::MalformedJson {
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let byte = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SolError> {
        self.skip_ws();
        match self.next_byte() {
            Some(found) if found == expected => Ok(()),
            Some(found) => Err(self.err(format!(
                "expected `{}` at byte {}, found `{}`",
                char::from(expected),
                self.pos.saturating_sub(1),
                char::from(found)
            ))),
            None => Err(self.err(format!(
                "unexpected end of JSON while expecting `{}`",
                char::from(expected)
            ))),
        }
    }

    fn parse_record(mut self) -> Result<SolutionRecord, SolError> {
        self.expect_byte(b'{')?;
        self.skip_ws();

        let mut status: Option<String> = None;
        let mut objective: Option<number::Rational> = None;
        let mut values = BTreeMap::new();
        let mut seen_status = false;
        let mut seen_objective = false;
        let mut seen_values = false;

        if self.peek() == Some(b'}') {
            self.pos += 1;
        } else {
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                self.skip_ws();

                match key.as_str() {
                    "status" => {
                        if seen_status {
                            return Err(SolError::DuplicateDirective { name: key });
                        }
                        seen_status = true;
                        status = self.parse_string_or_null()?;
                    }
                    "objective" => {
                        if seen_objective {
                            return Err(SolError::DuplicateDirective { name: key });
                        }
                        seen_objective = true;
                        objective = self
                            .parse_string_or_null()?
                            .map(|raw| parse_rational(&raw))
                            .transpose()?;
                    }
                    "values" => {
                        if seen_values {
                            return Err(SolError::DuplicateDirective { name: key });
                        }
                        seen_values = true;
                        values = self.parse_values_object()?;
                    }
                    _ => {
                        return Err(self.err(format!("unknown field `{key}`")));
                    }
                }

                self.skip_ws();
                match self.next_byte() {
                    Some(b',') => {
                        self.skip_ws();
                        if self.peek() == Some(b'}') {
                            return Err(self.err("trailing comma in JSON object"));
                        }
                    }
                    Some(b'}') => break,
                    Some(other) => {
                        return Err(self.err(format!(
                            "expected `,` or `}}`, found `{}`",
                            char::from(other)
                        )));
                    }
                    None => return Err(self.err("unterminated JSON object")),
                }
            }
        }

        self.skip_ws();
        if self.pos < self.bytes.len() {
            return Err(self.err("trailing characters after JSON object"));
        }

        Ok(SolutionRecord {
            status,
            objective,
            values,
        })
    }

    fn parse_values_object(&mut self) -> Result<BTreeMap<String, number::Rational>, SolError> {
        self.expect_byte(b'{')?;
        self.skip_ws();

        let mut values = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(values);
        }

        loop {
            self.skip_ws();
            let name = self.parse_string()?;
            self.expect_byte(b':')?;
            self.skip_ws();
            let raw = self.parse_string()?;
            if values.contains_key(&name) {
                return Err(SolError::DuplicateVariable { name });
            }
            values.insert(name, parse_rational(&raw)?);

            self.skip_ws();
            match self.next_byte() {
                Some(b',') => {
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        return Err(self.err("trailing comma in `values` object"));
                    }
                }
                Some(b'}') => break,
                Some(other) => {
                    return Err(self.err(format!(
                        "expected `,` or `}}` in `values`, found `{}`",
                        char::from(other)
                    )));
                }
                None => return Err(self.err("unterminated `values` JSON object")),
            }
        }

        Ok(values)
    }

    fn parse_string_or_null(&mut self) -> Result<Option<String>, SolError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(Some),
            Some(b'n') => {
                self.parse_null()?;
                Ok(None)
            }
            Some(other) => Err(self.err(format!(
                "expected string or `null`, found `{}`",
                char::from(other)
            ))),
            None => Err(self.err("unexpected end of JSON while expecting string or `null`")),
        }
    }

    fn parse_null(&mut self) -> Result<(), SolError> {
        let rest = self.src.get(self.pos..).unwrap_or("");
        if rest.starts_with("null") {
            self.pos += 4;
            return Ok(());
        }

        Err(self.err("invalid literal where `null` was expected"))
    }

    fn parse_string(&mut self) -> Result<String, SolError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();

        loop {
            let Some(byte) = self.peek() else {
                return Err(self.err("unterminated JSON string"));
            };
            if byte == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if byte < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            }
            if byte == b'\\' {
                self.pos += 1;
                let escaped = self.parse_escape()?;
                out.push(escaped);
                continue;
            }

            let Some(ch) = self.src.get(self.pos..).and_then(|s| s.chars().next()) else {
                return Err(self.err("unterminated JSON string"));
            };
            self.pos += ch.len_utf8();
            out.push(ch);
        }
    }

    fn parse_escape(&mut self) -> Result<char, SolError> {
        let Some(esc) = self.next_byte() else {
            return Err(self.err("unterminated escape sequence in JSON string"));
        };

        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\x08'),
            b'f' => Ok('\x0c'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => self.parse_unicode_escape(),
            other => Err(self.err(format!("invalid escape `\\{}`", char::from(other)))),
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, SolError> {
        let code = self.parse_hex_u16()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if self.next_byte() != Some(b'\\') || self.next_byte() != Some(b'u') {
                return Err(self.err("unpaired UTF-16 high surrogate in JSON string"));
            }
            let low = self.parse_hex_u16()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err(self.err("invalid UTF-16 low surrogate in JSON string"));
            }
            let combined =
                0x1_0000_u32 + (u32::from(code - 0xD800) << 10) + u32::from(low - 0xDC00);
            return char::from_u32(combined)
                .ok_or_else(|| self.err("invalid UTF-16 surrogate pair in JSON string"));
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            return Err(self.err("unpaired UTF-16 low surrogate in JSON string"));
        }

        char::from_u32(u32::from(code))
            .ok_or_else(|| self.err("invalid unicode code point in JSON string"))
    }

    fn parse_hex_u16(&mut self) -> Result<u16, SolError> {
        let mut acc: u16 = 0;
        for _ in 0..4 {
            let Some(byte) = self.next_byte() else {
                return Err(self.err("truncated \\uXXXX escape in JSON string"));
            };
            let nibble = match byte {
                b'0'..=b'9' => u16::from(byte - b'0'),
                b'a'..=b'f' => u16::from(byte - b'a' + 10),
                b'A'..=b'F' => u16::from(byte - b'A' + 10),
                _ => return Err(self.err("non-hex digit in \\uXXXX escape")),
            };
            acc = (acc << 4) | nibble;
        }

        Ok(acc)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use milp_exact::number;

    use crate::sol;

    fn rat(text: &str) -> number::Rational {
        text.parse::<number::Rational>().unwrap()
    }

    fn temp_dir(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = env::temp_dir().join(format!(
            "milp-format-sol-{label}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sol_and_json_roundtrip_with_exact_rationals() {
        let mut values = BTreeMap::new();
        values.insert(String::from("x1"), rat("3/2"));
        values.insert(String::from("x2"), rat("-0.25"));
        values.insert(String::from("x3"), rat("1e-3"));
        values.insert(String::from("z0"), rat("0"));

        let record = sol::SolutionRecord {
            status: Some(String::from("optimal")),
            objective: Some(rat("17/4")),
            values,
        };

        let sol_text = sol::write_sol(&record);
        assert_eq!(sol::parse_sol(&sol_text).unwrap(), record);

        let json_text = sol::write_json(&record);
        assert_eq!(sol::parse_json(&json_text).unwrap(), record);
        assert_eq!(
            sol::SolutionFormat::Sol
                .parse(&sol::SolutionFormat::Sol.write(&record))
                .unwrap(),
            record
        );
        assert_eq!(
            sol::SolutionFormat::Json
                .parse(&sol::SolutionFormat::Json.write(&record))
                .unwrap(),
            record
        );
    }

    #[test]
    fn parses_rational_decimal_and_scientific_strings_in_sol_and_json() {
        let sol_input = "\
# comment line
=status= optimal solution
=obj= -0.25
=gap= 0

a 3/2
b -0.25
c 1e-3
d 42
";
        let from_sol = sol::parse_sol(sol_input).unwrap();
        assert_eq!(from_sol.status.as_deref(), Some("optimal solution"));
        assert_eq!(from_sol.objective, Some(rat("-1/4")));
        assert_eq!(from_sol.values.get("a"), Some(&rat("3/2")));
        assert_eq!(from_sol.values.get("b"), Some(&rat("-1/4")));
        assert_eq!(from_sol.values.get("c"), Some(&rat("1/1000")));
        assert_eq!(from_sol.values.get("d"), Some(&rat("42")));

        let json_input = r#"{
            "status": null,
            "objective": "1e-3",
            "values": {
                "a": "3/2",
                "b": "-0.25",
                "c": "1e-3"
            }
        }"#;
        let from_json = sol::parse_json(json_input).unwrap();
        assert_eq!(from_json.status, None);
        assert_eq!(from_json.objective, Some(rat("1/1000")));
        assert_eq!(from_json.values.get("a"), Some(&rat("3/2")));
        assert_eq!(from_json.values.get("b"), Some(&rat("-1/4")));
        assert_eq!(from_json.values.get("c"), Some(&rat("1/1000")));
    }

    #[test]
    fn file_roundtrip_handles_plain_and_gzipped_sol_and_json() {
        let dir = temp_dir("files");
        let mut values = BTreeMap::new();
        values.insert(String::from("x\"a\\b"), rat("3/2"));
        values.insert(String::from("y_line\n"), rat("-0.25"));
        values.insert(String::from("eps"), rat("1e-3"));

        let json_record = sol::SolutionRecord {
            status: Some(String::from("optimal \"exact\"\t\u{1F600}")),
            objective: Some(rat("9/2")),
            values: values.clone(),
        };
        let json_path = dir.join("out.json");
        let json_gz_path = dir.join("out.json.gz");
        sol::write_file(&json_path, &json_record).unwrap();
        sol::write_file(&json_gz_path, &json_record).unwrap();
        assert_eq!(sol::read_file(&json_path).unwrap(), json_record);
        assert_eq!(sol::read_file(&json_gz_path).unwrap(), json_record);

        let mut sol_values = BTreeMap::new();
        sol_values.insert(String::from("x"), rat("3/2"));
        sol_values.insert(String::from("y"), rat("-0.25"));
        sol_values.insert(String::from("z"), rat("1e-3"));
        let sol_record = sol::SolutionRecord {
            status: Some(String::from("optimal")),
            objective: Some(rat("5/4")),
            values: sol_values,
        };
        let sol_path = dir.join("out.sol");
        let sol_gz_path = dir.join("out.sol.gz");
        sol::write_file(&sol_path, &sol_record).unwrap();
        sol::write_file(&sol_gz_path, &sol_record).unwrap();
        assert_eq!(sol::read_file(&sol_path).unwrap(), sol_record);
        assert_eq!(sol::read_file(&sol_gz_path).unwrap(), sol_record);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_variables_and_directives() {
        let dup_sol = "x 1\nx 2\n";
        assert!(matches!(
            sol::parse_sol(dup_sol),
            Err(sol::SolError::DuplicateVariable { ref name }) if name == "x"
        ));

        let dup_obj_sol = "=obj= 1\n=obj= 2\n";
        assert!(matches!(
            sol::parse_sol(dup_obj_sol),
            Err(sol::SolError::DuplicateDirective { ref name }) if name == "=obj="
        ));

        let dup_status_sol = "=status= optimal\n=status= feasible\n";
        assert!(matches!(
            sol::parse_sol(dup_status_sol),
            Err(sol::SolError::DuplicateDirective { ref name }) if name == "=status="
        ));

        let dup_json = r#"{"values": {"x": "1", "x": "2"}}"#;
        assert!(matches!(
            sol::parse_json(dup_json),
            Err(sol::SolError::DuplicateVariable { ref name }) if name == "x"
        ));

        let dup_field_json = r#"{"objective": "1", "objective": "2"}"#;
        assert!(matches!(
            sol::parse_json(dup_field_json),
            Err(sol::SolError::DuplicateDirective { ref name }) if name == "objective"
        ));
    }

    #[test]
    fn rejects_malformed_sol_json_and_invalid_numbers() {
        for bad_sol in ["x", "x 1 2", "=obj=", "=obj= 1 2", "=status=", "=bad 1"] {
            assert!(
                matches!(
                    sol::parse_sol(bad_sol),
                    Err(sol::SolError::MalformedSol { .. })
                ),
                "expected MalformedSol for {bad_sol:?}"
            );
        }

        for bad_num in ["x abc", "x 1/0", "=obj= nan"] {
            assert!(
                matches!(
                    sol::parse_sol(bad_num),
                    Err(sol::SolError::InvalidNumber { .. })
                ),
                "expected InvalidNumber for {bad_num:?}"
            );
        }

        for bad_json in [
            "",
            "[]",
            "{",
            "{\"values\": {\"x\": 1}}",
            "{\"values\": {\"x\": \"1\",}}",
            "{\"unknown\": \"1\"}",
            "{\"status\": true}",
            "{} trailing",
            "{\"status\": \"bad\\x\"}",
            "{\"status\": \"\\uD800\"}",
            "{\"status\": \"line\nbreak\"}",
        ] {
            assert!(
                matches!(
                    sol::parse_json(bad_json),
                    Err(sol::SolError::MalformedJson { .. })
                ),
                "expected MalformedJson for {bad_json:?}"
            );
        }

        assert!(matches!(
            sol::parse_json(r#"{"values": {"x": "1/0"}}"#),
            Err(sol::SolError::InvalidNumber { .. })
        ));
    }

    #[test]
    fn infers_format_from_path_with_or_without_gz() {
        assert_eq!(
            sol::SolutionFormat::from_path(&PathBuf::from("a.sol")),
            sol::SolutionFormat::Sol
        );
        assert_eq!(
            sol::SolutionFormat::from_path(&PathBuf::from("a.sol.gz")),
            sol::SolutionFormat::Sol
        );
        assert_eq!(
            sol::SolutionFormat::from_path(&PathBuf::from("a.json")),
            sol::SolutionFormat::Json
        );
        assert_eq!(
            sol::SolutionFormat::from_path(&PathBuf::from("a.json.gz")),
            sol::SolutionFormat::Json
        );
    }
}
