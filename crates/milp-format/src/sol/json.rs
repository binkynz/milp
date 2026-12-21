//! Strict RFC 8259 JSON parser for exact [`super::SolutionRecord`] values.

use std::collections::BTreeMap;

use milp_exact::number;

const MAX_FRACTION_DIGITS: usize = 4096;
const MAX_EXPONENT_DIGITS: usize = 4;

pub(super) struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    pub(super) fn new(src: &'a str) -> JsonParser<'a> {
        JsonParser {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, message: impl Into<String>) -> super::SolError {
        super::SolError::MalformedJson {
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

    fn expect_byte(&mut self, expected: u8) -> Result<(), super::SolError> {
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

    pub(super) fn parse_record(mut self) -> Result<super::SolutionRecord, super::SolError> {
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
                            return Err(super::SolError::DuplicateDirective { name: key });
                        }
                        seen_status = true;
                        status = self.parse_string_or_null()?;
                    }
                    "objective" => {
                        if seen_objective {
                            return Err(super::SolError::DuplicateDirective { name: key });
                        }
                        seen_objective = true;
                        objective = self
                            .parse_string_or_number_or_null()?
                            .map(|raw| super::parse_rational(&raw))
                            .transpose()?;
                    }
                    "values" => {
                        if seen_values {
                            return Err(super::SolError::DuplicateDirective { name: key });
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

        Ok(super::SolutionRecord {
            status,
            objective,
            values,
        })
    }

    fn parse_values_object(
        &mut self,
    ) -> Result<BTreeMap<String, number::Rational>, super::SolError> {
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
            let raw = self.parse_string_or_number()?;
            if values.contains_key(&name) {
                return Err(super::SolError::DuplicateVariable { name });
            }
            values.insert(name, super::parse_rational(&raw)?);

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

    fn parse_string_or_null(&mut self) -> Result<Option<String>, super::SolError> {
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

    fn parse_string_or_number(&mut self) -> Result<String, super::SolError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(self.err(format!(
                "expected string or number, found `{}`",
                char::from(other)
            ))),
            None => Err(self.err("unexpected end of JSON while expecting string or number")),
        }
    }

    fn parse_string_or_number_or_null(&mut self) -> Result<Option<String>, super::SolError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(Some),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(Some),
            Some(b'n') => {
                self.parse_null()?;
                Ok(None)
            }
            Some(other) => Err(self.err(format!(
                "expected string, number, or `null`, found `{}`",
                char::from(other)
            ))),
            None => {
                Err(self.err("unexpected end of JSON while expecting string, number, or `null`"))
            }
        }
    }

    fn parse_number(&mut self) -> Result<String, super::SolError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.next_byte() {
            Some(b'0') => {
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            if !matches!(self.next_byte(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos.saturating_sub(frac_start) > MAX_FRACTION_DIGITS {
                return Err(self.err("JSON number exceeds maximum fractional digit count"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let Some(first_exp) = self.next_byte() else {
                return Err(self.err("expected digit in JSON number exponent"));
            };
            if !first_exp.is_ascii_digit() {
                return Err(self.err("expected digit in JSON number exponent"));
            }
            let mut sig_exp_digits = usize::from(first_exp != b'0');
            while let Some(digit) = self.peek() {
                if !digit.is_ascii_digit() {
                    break;
                }
                self.pos += 1;
                if sig_exp_digits > 0 || digit != b'0' {
                    sig_exp_digits = sig_exp_digits.saturating_add(1);
                }
                if sig_exp_digits > MAX_EXPONENT_DIGITS {
                    return Err(self.err("JSON number exponent exceeds maximum digit count"));
                }
            }
        }
        self.src
            .get(start..self.pos)
            .map(str::to_owned)
            .ok_or_else(|| self.err("invalid JSON number slice"))
    }

    fn parse_null(&mut self) -> Result<(), super::SolError> {
        let rest = self.src.get(self.pos..).unwrap_or("");
        if rest.starts_with("null") {
            self.pos += 4;
            return Ok(());
        }

        Err(self.err("invalid literal where `null` was expected"))
    }

    fn parse_string(&mut self) -> Result<String, super::SolError> {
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

    fn parse_escape(&mut self) -> Result<char, super::SolError> {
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

    fn parse_unicode_escape(&mut self) -> Result<char, super::SolError> {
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

    fn parse_hex_u16(&mut self) -> Result<u16, super::SolError> {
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
