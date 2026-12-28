//! Streaming lexer, SHA-256 byte hasher, and parser for VIPR 1.0 proof streams.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::BufRead;
use std::str::FromStr;

use milp_core::coord::OrigCol;
use milp_core::domain::{Endpoint, Interval, ObjSense, RelSense};
use milp_core::index::IndexVec;
use milp_core::proof::vipr::{
    Certificate, Derivation, Fact, FactId, Goal, Objective, ProofStep, Solution, Statement,
    Variable,
};
use milp_exact::Rational;
use sha2::{Digest as _, Sha256};

use super::Digest;
use crate::error::Error;

const FORMAT: &str = "vipr";

/// Token paired with its one-based source line number.
struct Token {
    text: String,
    line: usize,
}

impl Token {
    fn parse_usize(&self) -> Result<usize, Error> {
        if self.text.is_empty() || !self.text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(Error::InvalidNumber {
                format: FORMAT,
                line: self.line,
                reason: "expected non-negative integer",
            });
        }
        self.text
            .parse::<usize>()
            .map_err(|_| Error::InvalidNumber {
                format: FORMAT,
                line: self.line,
                reason: "integer out of range",
            })
    }

    fn parse_rational(&self) -> Result<Rational, Error> {
        Rational::from_str(&self.text).map_err(|err| {
            let reason = match err {
                milp_exact::rational::Error::ZeroDenominator => "denominator is zero",
                _ => "invalid rational literal",
            };
            Error::InvalidNumber {
                format: FORMAT,
                line: self.line,
                reason,
            }
        })
    }
}

/// Streaming VIPR 1.0 reader that hashes every exact wire byte read.
pub(super) struct Scanner<R> {
    reader: R,
    hasher: Sha256,
    line_buf: Vec<u8>,
    tokens: VecDeque<Token>,
    line_num: usize,
    eof: bool,
}

impl<R: BufRead> Scanner<R> {
    /// Creates a new scanner over `reader`.
    pub(super) fn new(reader: R) -> Scanner<R> {
        Scanner {
            reader,
            hasher: Sha256::new(),
            line_buf: Vec::new(),
            tokens: VecDeque::new(),
            line_num: 0,
            eof: false,
        }
    }

    /// Parses a complete VIPR 1.0 [`Certificate`] and returns the SHA-256 [`Digest`] of all wire bytes.
    pub(super) fn parse_certificate(mut self) -> Result<(Certificate, Digest), Error> {
        self.parse_header()?;
        let (mut vars, var_count) = self.parse_vars()?;
        self.parse_int(&mut vars, var_count)?;
        let objective = self.parse_objective(var_count)?;
        let axioms = self.parse_constraints(var_count)?;
        let goal = self.parse_goal()?;
        let solutions = self.parse_optional_solutions(var_count)?;
        let steps = self.parse_derivations(var_count, axioms.len())?;

        if let Some(tok) = self.next_token()? {
            return Err(Error::Parse {
                format: FORMAT,
                line: tok.line,
                reason: "unexpected trailing content after DER section",
            });
        }

        let digest = Digest::new(self.hasher.finalize().into());
        let cert = Certificate {
            vars,
            objective,
            axioms,
            goal,
            solutions,
            steps,
        };
        Ok((cert, digest))
    }

    fn refill_tokens(&mut self) -> Result<(), Error> {
        while self.tokens.is_empty() && !self.eof {
            self.line_buf.clear();
            let read = self
                .reader
                .read_until(b'\n', &mut self.line_buf)
                .map_err(|source| Error::Io {
                    context: "reading vipr stream",
                    source,
                })?;
            if read == 0 {
                self.eof = true;
                break;
            }
            self.hasher.update(self.line_buf.as_slice());
            self.line_num = self.line_num.saturating_add(1);
            let text = std::str::from_utf8(self.line_buf.as_slice()).map_err(|_| Error::Parse {
                format: FORMAT,
                line: self.line_num,
                reason: "invalid UTF-8 byte sequence",
            })?;
            let content = match text.split_once('%') {
                Some((before, _)) => before,
                None => text,
            };
            let line = self.line_num;
            for piece in content.split_ascii_whitespace() {
                self.tokens.push_back(Token {
                    text: piece.to_owned(),
                    line,
                });
            }
        }
        Ok(())
    }

    fn next_token(&mut self) -> Result<Option<Token>, Error> {
        self.refill_tokens()?;
        Ok(self.tokens.pop_front())
    }

    fn expect_token(&mut self, expected: &'static str) -> Result<Token, Error> {
        self.next_token()?.ok_or(Error::UnexpectedEof {
            format: FORMAT,
            expected,
        })
    }

    fn expect_keyword(&mut self, keyword: &'static str) -> Result<(), Error> {
        let tok = self.expect_token(keyword)?;
        if tok.text != keyword {
            return Err(Error::Parse {
                format: FORMAT,
                line: tok.line,
                reason: "unexpected section keyword",
            });
        }
        Ok(())
    }

    fn parse_header(&mut self) -> Result<(), Error> {
        let kw = self.expect_token("VER")?;
        if kw.text != "VER" {
            return Err(Error::Parse {
                format: FORMAT,
                line: kw.line,
                reason: "expected VER header",
            });
        }
        let version = self.expect_token("version number")?;
        if version.text != "1.0" {
            return Err(Error::Unsupported {
                format: FORMAT,
                feature: "version",
                line: Some(version.line),
            });
        }
        Ok(())
    }

    fn parse_vars(&mut self) -> Result<(IndexVec<OrigCol, Variable>, u32), Error> {
        self.expect_keyword("VAR")?;
        let (count, _) = self.read_usize("variable count")?;
        let var_count = u32::try_from(count).map_err(|_| Error::CapacityExceeded {
            kind: "variables",
            count,
            max: u32::MAX,
        })?;
        let mut vars = IndexVec::new();
        for _ in 0..var_count {
            let name = self.expect_token("variable name")?.text;
            vars.push(Variable {
                name,
                is_integral: false,
            })?;
        }
        Ok((vars, var_count))
    }

    fn parse_int(
        &mut self,
        vars: &mut IndexVec<OrigCol, Variable>,
        var_count: u32,
    ) -> Result<(), Error> {
        self.expect_keyword("INT")?;
        let (count, count_line) = self.read_usize("integral variable count")?;
        if count > vars.len() {
            return Err(Error::Parse {
                format: FORMAT,
                line: count_line,
                reason: "integral variable count exceeds variable count",
            });
        }
        let mut seen = BTreeSet::new();
        for _ in 0..count {
            let (col, line) = self.read_col(var_count)?;
            if !seen.insert(col) {
                return Err(Error::Parse {
                    format: FORMAT,
                    line,
                    reason: "duplicate variable index in INT",
                });
            }
            vars.get_checked_mut(col)?.is_integral = true;
        }
        Ok(())
    }

    fn parse_objective(&mut self, var_count: u32) -> Result<Objective, Error> {
        self.expect_keyword("OBJ")?;
        let sense_tok = self.expect_token("objective sense")?;
        let sense = match sense_tok.text.as_str() {
            "min" => ObjSense::Minimize,
            "max" => ObjSense::Maximize,
            _ => {
                return Err(Error::Parse {
                    format: FORMAT,
                    line: sense_tok.line,
                    reason: "expected 'min' or 'max' for OBJ sense",
                });
            }
        };
        let mut merged: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        for (col, coeff) in self.read_terms(var_count)? {
            *merged.entry(col).or_default() += coeff;
        }
        merged.retain(|_, coeff| !coeff.is_zero());
        let terms = merged.into_iter().collect();
        Ok(Objective { sense, terms })
    }

    fn parse_constraints(&mut self, var_count: u32) -> Result<Vec<Fact>, Error> {
        self.expect_keyword("CON")?;
        let (count, _) = self.read_usize("constraint count")?;
        let (bound_count, bound_line) = self.read_usize("bound count")?;
        if bound_count > count {
            return Err(Error::Parse {
                format: FORMAT,
                line: bound_line,
                reason: "bound count exceeds constraint count",
            });
        }
        u32::try_from(count).map_err(|_| Error::CapacityExceeded {
            kind: "axioms",
            count,
            max: u32::MAX,
        })?;
        let mut axioms = Vec::new();
        for _ in 0..count {
            axioms.push(self.read_fact(var_count)?);
        }
        Ok(axioms)
    }

    fn parse_goal(&mut self) -> Result<Goal, Error> {
        self.expect_keyword("RTP")?;
        let mode = self.expect_token("goal specification")?;
        match mode.text.as_str() {
            "infeas" => Ok(Goal::Infeasible),
            "range" => {
                let lb = self.read_lower_endpoint()?;
                let ub = self.read_upper_endpoint()?;
                let interval = Interval::new(lb, ub).map_err(|_| Error::Parse {
                    format: FORMAT,
                    line: mode.line,
                    reason: "goal lower bound exceeds upper bound",
                })?;
                Ok(Goal::Range(interval))
            }
            _ => Err(Error::Parse {
                format: FORMAT,
                line: mode.line,
                reason: "expected 'infeas' or 'range' after RTP",
            }),
        }
    }

    fn parse_optional_solutions(&mut self, var_count: u32) -> Result<Vec<Solution>, Error> {
        let next = self.expect_token("SOL or DER")?;
        if next.text == "DER" {
            self.tokens.push_front(next);
            return Ok(Vec::new());
        }
        if next.text != "SOL" {
            return Err(Error::Parse {
                format: FORMAT,
                line: next.line,
                reason: "expected SOL or DER section",
            });
        }
        let (count, _) = self.read_usize("solution count")?;
        let mut solutions = Vec::new();
        for _ in 0..count {
            let name = self.expect_token("solution label")?.text;
            let values = self.read_solution_values(var_count)?;
            solutions.push(Solution { name, values });
        }
        Ok(solutions)
    }

    fn read_solution_values(
        &mut self,
        var_count: u32,
    ) -> Result<BTreeMap<OrigCol, Rational>, Error> {
        let head = self.expect_token("term count or 'all'")?;
        let mut values: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        if head.text == "all" {
            for index in 0..var_count {
                let value = self.read_rational("solution value")?;
                if !value.is_zero() {
                    values.insert(OrigCol::new(index), value);
                }
            }
            return Ok(values);
        }
        let count = head.parse_usize()?;
        let mut seen = BTreeSet::new();
        for _ in 0..count {
            let (col, line) = self.read_col(var_count)?;
            if !seen.insert(col) {
                return Err(Error::Parse {
                    format: FORMAT,
                    line,
                    reason: "duplicate variable index in SOL",
                });
            }
            let value = self.read_rational("solution value")?;
            if !value.is_zero() {
                values.insert(col, value);
            }
        }
        Ok(values)
    }

    fn parse_derivations(
        &mut self,
        var_count: u32,
        axiom_count: usize,
    ) -> Result<Vec<Derivation>, Error> {
        self.expect_keyword("DER")?;
        let (count, _) = self.read_usize("derivation count")?;
        let total = axiom_count
            .checked_add(count)
            .ok_or(Error::CapacityExceeded {
                kind: "facts",
                count: usize::MAX,
                max: u32::MAX,
            })?;
        u32::try_from(total).map_err(|_| Error::CapacityExceeded {
            kind: "facts",
            count: total,
            max: u32::MAX,
        })?;
        let mut steps = Vec::new();
        for _ in 0..count {
            let fact = self.read_fact(var_count)?;
            let step = self.read_reason_block()?;
            let _life = self.read_life()?;
            steps.push(Derivation { fact, step });
        }
        Ok(steps)
    }

    fn read_fact(&mut self, var_count: u32) -> Result<Fact, Error> {
        let name = self.expect_token("constraint label")?.text;
        let sense_tok = self.expect_token("constraint sense")?;
        let sense = match sense_tok.text.as_str() {
            "L" => RelSense::Le,
            "E" => RelSense::Eq,
            "G" => RelSense::Ge,
            _ => {
                return Err(Error::Parse {
                    format: FORMAT,
                    line: sense_tok.line,
                    reason: "expected 'L', 'E', or 'G' constraint sense",
                });
            }
        };
        let rhs = self.read_rational("right-hand side")?;
        let terms = self.read_terms(var_count)?;
        Ok(Fact {
            name,
            statement: Statement::new(terms, sense, rhs),
        })
    }

    fn read_terms(&mut self, var_count: u32) -> Result<Vec<(OrigCol, Rational)>, Error> {
        let head = self.expect_token("term count or 'all'")?;
        if head.text == "all" {
            let mut terms = Vec::new();
            for index in 0..var_count {
                let value = self.read_rational("coefficient")?;
                if !value.is_zero() {
                    terms.push((OrigCol::new(index), value));
                }
            }
            return Ok(terms);
        }
        let count = head.parse_usize()?;
        let mut terms = Vec::new();
        for _ in 0..count {
            let (col, _) = self.read_col(var_count)?;
            let value = self.read_rational("coefficient")?;
            if !value.is_zero() {
                terms.push((col, value));
            }
        }
        Ok(terms)
    }

    fn read_reason_block(&mut self) -> Result<ProofStep, Error> {
        let open = self.next_brace_token("'{'")?;
        if open.text != "{" {
            return Err(Error::Parse {
                format: FORMAT,
                line: open.line,
                reason: "expected '{' to start derivation reason",
            });
        }
        let kind = self.next_brace_token("derivation reason")?;
        let step = match kind.text.as_str() {
            "asm" => ProofStep::Assumption,
            "sol" => ProofStep::Solution,
            "lin" => ProofStep::Linear(self.read_multipliers()?),
            "rnd" => ProofStep::Rounded(self.read_multipliers()?),
            "uns" => ProofStep::Unsplit {
                first: self.read_fact_id()?,
                first_case: self.read_fact_id()?,
                second: self.read_fact_id()?,
                second_case: self.read_fact_id()?,
            },
            _ => {
                return Err(Error::Parse {
                    format: FORMAT,
                    line: kind.line,
                    reason: "unknown derivation reason",
                });
            }
        };
        let close = self.next_brace_token("'}'")?;
        if close.text != "}" {
            return Err(Error::Parse {
                format: FORMAT,
                line: close.line,
                reason: "expected '}' to end derivation reason",
            });
        }
        Ok(step)
    }

    fn next_brace_token(&mut self, expected: &'static str) -> Result<Token, Error> {
        let tok = self.expect_token(expected)?;
        let line = tok.line;
        if tok.text == "{" || tok.text == "}" {
            return Ok(tok);
        }
        if let Some(rest) = tok.text.strip_prefix('{') {
            self.tokens.push_front(Token {
                text: rest.to_owned(),
                line,
            });
            return Ok(Token {
                text: "{".to_owned(),
                line,
            });
        }
        if let Some(after) = tok.text.strip_prefix('}') {
            self.tokens.push_front(Token {
                text: after.to_owned(),
                line,
            });
            return Ok(Token {
                text: "}".to_owned(),
                line,
            });
        }
        if let Some((before, after)) = tok.text.split_once('}') {
            if !after.is_empty() {
                self.tokens.push_front(Token {
                    text: after.to_owned(),
                    line,
                });
            }
            self.tokens.push_front(Token {
                text: "}".to_owned(),
                line,
            });
            return Ok(Token {
                text: before.to_owned(),
                line,
            });
        }
        Ok(tok)
    }

    fn read_multipliers(&mut self) -> Result<Vec<(FactId, Rational)>, Error> {
        let count_tok = self.next_brace_token("multiplier count")?;
        let count = count_tok.parse_usize()?;
        let mut entries = Vec::new();
        for _ in 0..count {
            let id = self.read_fact_id()?;
            let mult_tok = self.next_brace_token("multiplier value")?;
            let mult = mult_tok.parse_rational()?;
            entries.push((id, mult));
        }
        Ok(entries)
    }

    fn read_fact_id(&mut self) -> Result<FactId, Error> {
        let tok = self.next_brace_token("fact index")?;
        let index = tok.parse_usize()?;
        u32::try_from(index)
            .map(FactId::new)
            .map_err(|_| Error::CapacityExceeded {
                kind: "facts",
                count: index,
                max: u32::MAX,
            })
    }

    fn read_life(&mut self) -> Result<i64, Error> {
        let tok = self.expect_token("derivation lifetime")?;
        let value = tok.text.parse::<i64>().map_err(|_| Error::InvalidNumber {
            format: FORMAT,
            line: tok.line,
            reason: "expected integer lifetime",
        })?;
        if value < -1 {
            return Err(Error::InvalidNumber {
                format: FORMAT,
                line: tok.line,
                reason: "lifetime must be at least -1",
            });
        }
        Ok(value)
    }

    fn read_usize(&mut self, expected: &'static str) -> Result<(usize, usize), Error> {
        let tok = self.expect_token(expected)?;
        let value = tok.parse_usize()?;
        Ok((value, tok.line))
    }

    fn read_col(&mut self, var_count: u32) -> Result<(OrigCol, usize), Error> {
        let (index, line) = self.read_usize("variable index")?;
        let raw = u32::try_from(index).map_err(|_| Error::Parse {
            format: FORMAT,
            line,
            reason: "variable index out of range",
        })?;
        if raw >= var_count {
            return Err(Error::Parse {
                format: FORMAT,
                line,
                reason: "variable index out of range",
            });
        }
        Ok((OrigCol::new(raw), line))
    }

    fn read_rational(&mut self, expected: &'static str) -> Result<Rational, Error> {
        let tok = self.expect_token(expected)?;
        tok.parse_rational()
    }

    fn read_lower_endpoint(&mut self) -> Result<Endpoint<Rational>, Error> {
        let tok = self.expect_token("goal lower bound")?;
        match tok.text.as_str() {
            "-inf" => Ok(Endpoint::Unbounded),
            "inf" | "+inf" => Err(Error::InvalidNumber {
                format: FORMAT,
                line: tok.line,
                reason: "lower goal endpoint cannot be +inf",
            }),
            _ => tok.parse_rational().map(Endpoint::Finite),
        }
    }

    fn read_upper_endpoint(&mut self) -> Result<Endpoint<Rational>, Error> {
        let tok = self.expect_token("goal upper bound")?;
        match tok.text.as_str() {
            "inf" | "+inf" => Ok(Endpoint::Unbounded),
            "-inf" => Err(Error::InvalidNumber {
                format: FORMAT,
                line: tok.line,
                reason: "upper goal endpoint cannot be -inf",
            }),
            _ => tok.parse_rational().map(Endpoint::Finite),
        }
    }
}
