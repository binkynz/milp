//! Buffered VIPR 1.0 certificate serializer, chunked UTF-8 derivation storage, and SHA-256 hashing.
//!
//! Streams VIPR 1.0 sections (`VER`, `VAR`, `INT`, `OBJ`, `CON`, `RTP`, `SOL`, `DER`) directly
//! through any [`std::io::Write`] sink without materializing a second full copy in memory, and
//! stores formatted derivation lines in 1 MiB UTF-8 chunks to keep peak heap usage bounded.

use std::fmt;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;

use num_rational::BigRational;
use sha2::{Digest as _, Sha256};

/// Optimization direction stated in a VIPR `OBJ` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Minimization (`min`).
    Minimise,
    /// Maximization (`max`).
    Maximise,
}

/// Linear constraint relation token in VIPR 1.0 (`G`, `L`, `E`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sense {
    /// Greater-than-or-equal (`G`).
    AtLeast,
    /// Less-than-or-equal (`L`).
    AtMost,
    /// Equality (`E`).
    Equal,
}

impl Sense {
    /// Returns the single-character VIPR 1.0 sense token (`"G"`, `"L"`, or `"E"`).
    pub fn token(self) -> &'static str {
        match self {
            Sense::AtLeast => "G",
            Sense::AtMost => "L",
            Sense::Equal => "E",
        }
    }
}

/// Claimed proof result stated in the VIPR `RTP` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Claim {
    /// Problem has no feasible solution (`infeas`).
    Infeasible,
    /// Optimal value lies within `[lower, upper]` (`range <lo> <hi>`, with `-inf`/`inf` for `None`).
    Range {
        /// Proven lower end, or `None` for `-inf`.
        lower: Option<BigRational>,
        /// Proven upper end, or `None` for `inf`.
        upper: Option<BigRational>,
    },
}

impl fmt::Display for Claim {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Claim::Infeasible => formatter.write_str("infeas"),
            Claim::Range { lower, upper } => {
                formatter.write_str("range ")?;
                match lower {
                    Some(value) => write!(formatter, "{value}")?,
                    None => formatter.write_str("-inf")?,
                }
                formatter.write_str(" ")?;
                match upper {
                    Some(value) => write!(formatter, "{value}"),
                    None => formatter.write_str("inf"),
                }
            }
        }
    }
}

/// One named linear constraint line in a VIPR 1.0 file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constraint {
    name: String,
    sense: Sense,
    rhs: BigRational,
    terms: Option<Vec<(usize, BigRational)>>,
}

impl Constraint {
    /// Creates a named constraint; `terms = None` uses the VIPR `OBJ` shorthand.
    pub fn new(
        name: String,
        sense: Sense,
        rhs: BigRational,
        terms: Option<Vec<(usize, BigRational)>>,
    ) -> Constraint {
        Constraint {
            name,
            sense,
            rhs,
            terms,
        }
    }

    /// Constraint identifier name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Constraint relation sense.
    pub fn sense(&self) -> Sense {
        self.sense
    }

    /// Explicit `(variable_index, coefficient)` terms, or `None` for `OBJ`.
    pub fn terms(&self) -> Option<&[(usize, BigRational)]> {
        self.terms.as_deref()
    }

    /// Right-hand side value.
    pub fn rhs(&self) -> &BigRational {
        &self.rhs
    }
}

impl fmt::Display for Constraint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} {}",
            self.name,
            self.sense.token(),
            self.rhs
        )?;
        let Some(terms) = &self.terms else {
            return write!(formatter, " OBJ");
        };

        write!(formatter, " {}", terms.len())?;
        for (column, value) in terms {
            write!(formatter, " {column} {value}")?;
        }
        Ok(())
    }
}

/// Justification clause for a derived VIPR 1.0 line (`asm`, `lin`, `rnd`, or `uns`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Local assumption (`asm`).
    Asm,
    /// Non-negative linear combination of earlier lines (`lin`).
    Lin(Vec<(u64, BigRational)>),
    /// Linear combination followed by Chvatal-Gomory rounding (`rnd`).
    Rnd(Vec<(u64, BigRational)>),
    /// Disjunction discharge over complementary assumptions (`uns`).
    Uns {
        /// `(derived_line, assumption_line)` for the first branch.
        first: (u64, u64),
        /// `(derived_line, assumption_line)` for the second branch.
        second: (u64, u64),
    },
}

impl fmt::Display for Reason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (word, listed) = match self {
            Reason::Asm => return write!(formatter, "{{ asm }}"),
            Reason::Uns {
                first: (i1, l1),
                second: (i2, l2),
            } => return write!(formatter, "{{ uns {i1} {l1} {i2} {l2} }}"),
            Reason::Lin(listed) => ("lin", listed),
            Reason::Rnd(listed) => ("rnd", listed),
        };
        write!(formatter, "{{ {word} {}", listed.len())?;
        for (line, multiplier) in listed {
            write!(formatter, " {line} {multiplier}")?;
        }
        write!(formatter, " }}")
    }
}

/// One derived constraint paired with its justification and lifetime (`-1` for retained).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    constraint: Constraint,
    reason: Reason,
    lifetime: i64,
}

impl Derivation {
    /// Creates a derived proof line with permanent lifetime (`-1`).
    pub fn new(constraint: Constraint, reason: Reason) -> Derivation {
        Derivation {
            constraint,
            reason,
            lifetime: -1,
        }
    }

    /// Creates a derived proof line with an explicit VIPR last-use `lifetime` index.
    pub fn with_lifetime(constraint: Constraint, reason: Reason, lifetime: i64) -> Derivation {
        Derivation {
            constraint,
            reason,
            lifetime,
        }
    }

    /// Derived constraint statement.
    pub fn constraint(&self) -> &Constraint {
        &self.constraint
    }

    /// Justification clause.
    pub fn reason(&self) -> &Reason {
        &self.reason
    }

    /// VIPR lifetime marker (`-1` if retained through the end of the proof).
    pub fn lifetime(&self) -> i64 {
        self.lifetime
    }
}

impl fmt::Display for Derivation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} {}",
            self.constraint, self.reason, self.lifetime
        )
    }
}

/// Chunked UTF-8 buffer of formatted VIPR 1.0 derivation lines.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lines {
    chunks: Vec<String>,
    count: usize,
    bytes: u64,
}

impl Lines {
    const CHUNK: usize = 1 << 20;

    /// Creates an empty formatted derivation buffer.
    pub fn new() -> Lines {
        Lines::default()
    }

    /// Formats a slice of derivations into a new `Lines` buffer.
    pub fn from_derived(derived: &[Derivation]) -> Lines {
        let mut lines = Lines::new();
        for line in derived {
            lines.push(line);
        }
        lines
    }

    /// Number of stored derivation lines.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no derivation lines are stored.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Total serialized byte length across all stored lines.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Formats and appends `line` without enforcing a byte cap.
    pub fn push(&mut self, line: &Derivation) {
        let formatted = format!("{line}");
        let _ = self.push_line(&formatted, None);
    }

    /// Appends one pre-formatted line (without trailing newline), returning `false` if `cap`
    /// would be exceeded.
    pub fn push_line(&mut self, line: &str, cap: Option<u64>) -> bool {
        let added = u64::try_from(line.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let next = self.bytes.saturating_add(added);
        if cap.is_some_and(|cap| next > cap) {
            return false;
        }
        let need = line.len().saturating_add(1);
        let start_new = match self.chunks.last() {
            None => true,
            Some(chunk) => !chunk.is_empty() && chunk.len().saturating_add(need) > Lines::CHUNK,
        };
        if start_new {
            let capacity = match self.chunks.is_empty() {
                true => need,
                false => Lines::CHUNK.max(need),
            };
            self.chunks.push(String::with_capacity(capacity));
        }
        if let Some(chunk) = self.chunks.last_mut() {
            chunk.push_str(line);
            chunk.push('\n');
        }
        self.count = self.count.saturating_add(1);
        self.bytes = next;

        true
    }

    /// Appends all chunks from `other` onto `self`.
    pub fn append(&mut self, other: Lines) {
        self.chunks.extend(other.chunks);
        self.count = self.count.saturating_add(other.count);
        self.bytes = self.bytes.saturating_add(other.bytes);
    }

    /// Iterates over every stored derivation line without its trailing newline.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.chunks.iter().flat_map(|chunk| chunk.lines())
    }

    /// Writes all stored chunks verbatim to `out`.
    pub fn write_to(&self, out: &mut impl io::Write) -> io::Result<()> {
        for chunk in &self.chunks {
            out.write_all(chunk.as_bytes())?;
        }
        Ok(())
    }
}

/// Problem header stated at the top of a VIPR 1.0 certificate (`VAR`, `INT`, `OBJ`, `CON`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    names: Vec<String>,
    integer: Vec<usize>,
    sense: Direction,
    objective: Vec<(usize, BigRational)>,
    constraints: Vec<Constraint>,
    bounds: usize,
}

impl Problem {
    /// Creates a VIPR problem header with variable `names`, `integer` indices, objective `sense`
    /// and nonzero `objective` terms, `constraints`, and leading `bounds` constraint count.
    pub fn new(
        names: Vec<String>,
        integer: Vec<usize>,
        sense: Direction,
        objective: Vec<(usize, BigRational)>,
        constraints: Vec<Constraint>,
        bounds: usize,
    ) -> Problem {
        Problem {
            names,
            integer,
            sense,
            objective,
            constraints,
            bounds,
        }
    }

    /// Variable names in column order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Indices of integer-constrained variables.
    pub fn integer(&self) -> &[usize] {
        &self.integer
    }

    /// Optimization direction.
    pub fn sense(&self) -> Direction {
        self.sense
    }

    /// Nonzero objective `(variable_index, coefficient)` terms.
    pub fn objective(&self) -> &[(usize, BigRational)] {
        &self.objective
    }

    /// Initial constraints (variable bounds followed by linear rows).
    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    /// Count of leading constraints that represent simple variable bounds.
    pub fn bounds(&self) -> usize {
        self.bounds
    }
}

/// Streaming VIPR 1.0 serializer with exact byte counting and SHA-256 digesting.
#[derive(Clone, Copy, Debug)]
pub struct Writer<'w> {
    problem: &'w Problem,
    derived: &'w Lines,
    claim: &'w Claim,
    solution: Option<&'w [(usize, BigRational)]>,
}

impl<'w> Writer<'w> {
    /// Creates a VIPR 1.0 writer for `problem`, `derived`, `claim`, and optional primal witness.
    pub fn new(
        problem: &'w Problem,
        derived: &'w Lines,
        claim: &'w Claim,
        solution: Option<&'w [(usize, BigRational)]>,
    ) -> Writer<'w> {
        Writer {
            problem,
            derived,
            claim,
            solution,
        }
    }

    /// Writes the VIPR 1.0 certificate to `path` and returns the total byte count written.
    pub fn write_path(&self, path: &Path) -> io::Result<u64> {
        let file = fs::File::create(path)?;
        let mut out = io::BufWriter::new(file);
        self.write_to(&mut out)?;
        out.flush()?;

        fs::metadata(path).map(|metadata| metadata.len())
    }

    /// Returns the exact serialized byte length without writing to disk.
    pub fn byte_len(&self) -> io::Result<u64> {
        let mut counter = ByteCounter(0);
        self.write_to(&mut counter)?;
        Ok(counter.0)
    }

    /// Computes the streaming SHA-256 digest of the serialized VIPR 1.0 certificate without
    /// buffering the full text in memory.
    pub fn sha256(&self) -> io::Result<[u8; 32]> {
        let mut sink = HashSink(Sha256::new());
        self.write_to(&mut sink)?;
        Ok(sink.0.finalize().into())
    }

    /// Streams the full VIPR 1.0 document into `out`.
    pub fn write_to(&self, out: &mut impl io::Write) -> io::Result<()> {
        let problem = self.problem;
        writeln!(out, "VER 1.0")?;
        writeln!(out, "VAR {}", problem.names().len())?;
        for name in problem.names() {
            writeln!(out, "{name}")?;
        }
        writeln!(out, "INT {}", problem.integer().len())?;
        for column in problem.integer() {
            writeln!(out, "{column}")?;
        }
        let objective = match problem.sense() {
            Direction::Minimise => "min",
            Direction::Maximise => "max",
        };
        write!(out, "OBJ {objective}\n{}", problem.objective().len())?;
        for (column, cost) in problem.objective() {
            write!(out, " {column} {cost}")?;
        }
        writeln!(out)?;
        writeln!(
            out,
            "CON {} {}",
            problem.constraints().len(),
            problem.bounds()
        )?;
        for constraint in problem.constraints() {
            writeln!(out, "{constraint}")?;
        }
        writeln!(out, "RTP {}", self.claim)?;
        match self.solution {
            Some(values) => {
                write!(out, "SOL 1\npoint {}", values.len())?;
                for (column, value) in values {
                    write!(out, " {column} {value}")?;
                }
                writeln!(out)?;
            }
            None => writeln!(out, "SOL 0")?,
        }
        writeln!(out, "DER {}", self.derived.len())?;
        self.derived.write_to(out)
    }
}

struct ByteCounter(u64);

impl io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .saturating_add(u64::try_from(buf.len()).unwrap_or(u64::MAX));
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct HashSink(Sha256);

impl io::Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
