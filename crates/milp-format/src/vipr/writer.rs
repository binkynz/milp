//! Buffered VIPR 1.0 certificate serializer, chunked UTF-8 derivation storage, and SHA-256 hashing.
//!
//! Streams VIPR 1.0 sections (`VER`, `VAR`, `INT`, `OBJ`, `CON`, `RTP`, `SOL`, `DER`) directly
//! through any [`std::io::Write`] sink without materializing a second full copy in memory, and
//! stores formatted derivation lines in 1 MiB UTF-8 chunks to keep peak heap usage bounded.

mod export;
mod lines;

use std::fmt;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;

use sha2::Digest as _;

pub use self::export::{ExportedProof, ProofExportError, export_proof};
pub use self::lines::Lines;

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
    #[must_use]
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
        lower: Option<num_rational::BigRational>,
        /// Proven upper end, or `None` for `inf`.
        upper: Option<num_rational::BigRational>,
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
    rhs: num_rational::BigRational,
    terms: Option<Vec<(usize, num_rational::BigRational)>>,
}

impl Constraint {
    /// Creates a named constraint; `terms = None` uses the VIPR `OBJ` shorthand.
    #[must_use]
    pub fn new(
        name: String,
        sense: Sense,
        rhs: num_rational::BigRational,
        terms: Option<Vec<(usize, num_rational::BigRational)>>,
    ) -> Constraint {
        Constraint {
            name,
            sense,
            rhs,
            terms,
        }
    }

    /// Constraint identifier name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Constraint relation sense.
    #[must_use]
    pub fn sense(&self) -> Sense {
        self.sense
    }

    /// Explicit `(variable_index, coefficient)` terms, or `None` for `OBJ`.
    #[must_use]
    pub fn terms(&self) -> Option<&[(usize, num_rational::BigRational)]> {
        self.terms.as_deref()
    }

    /// Right-hand side value.
    #[must_use]
    pub fn rhs(&self) -> &num_rational::BigRational {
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
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Local assumption (`asm`).
    Asm,
    /// Non-negative linear combination of earlier lines (`lin`).
    Lin(Vec<(u64, num_rational::BigRational)>),
    /// Linear combination followed by Chvatal-Gomory rounding (`rnd`).
    Rnd(Vec<(u64, num_rational::BigRational)>),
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
    #[must_use]
    pub fn new(constraint: Constraint, reason: Reason) -> Derivation {
        Derivation {
            constraint,
            reason,
            lifetime: -1,
        }
    }

    /// Creates a derived proof line with an explicit VIPR last-use `lifetime` index.
    #[must_use]
    pub fn with_lifetime(constraint: Constraint, reason: Reason, lifetime: i64) -> Derivation {
        Derivation {
            constraint,
            reason,
            lifetime,
        }
    }

    /// Derived constraint statement.
    #[must_use]
    pub fn constraint(&self) -> &Constraint {
        &self.constraint
    }

    /// Justification clause.
    #[must_use]
    pub fn reason(&self) -> &Reason {
        &self.reason
    }

    /// VIPR lifetime marker (`-1` if retained through the end of the proof).
    #[must_use]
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

/// Problem header stated at the top of a VIPR 1.0 certificate (`VAR`, `INT`, `OBJ`, `CON`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    names: Vec<String>,
    integer: Vec<usize>,
    sense: Direction,
    objective: Vec<(usize, num_rational::BigRational)>,
    constraints: Vec<Constraint>,
    bounds: usize,
}

impl Problem {
    /// Creates a VIPR problem header with variable `names`, `integer` indices, objective `sense`
    /// and nonzero `objective` terms, `constraints`, and leading `bounds` constraint count.
    #[must_use]
    pub fn new(
        names: Vec<String>,
        integer: Vec<usize>,
        sense: Direction,
        objective: Vec<(usize, num_rational::BigRational)>,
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
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Indices of integer-constrained variables.
    #[must_use]
    pub fn integer(&self) -> &[usize] {
        &self.integer
    }

    /// Optimization direction.
    #[must_use]
    pub fn sense(&self) -> Direction {
        self.sense
    }

    /// Nonzero objective `(variable_index, coefficient)` terms.
    #[must_use]
    pub fn objective(&self) -> &[(usize, num_rational::BigRational)] {
        &self.objective
    }

    /// Initial constraints (variable bounds followed by linear rows).
    #[must_use]
    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    /// Count of leading constraints that represent simple variable bounds.
    #[must_use]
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
    solution: Option<&'w [(usize, num_rational::BigRational)]>,
}

impl<'w> Writer<'w> {
    /// Creates a VIPR 1.0 writer for `problem`, `derived`, `claim`, and optional primal witness.
    #[must_use]
    pub fn new(
        problem: &'w Problem,
        derived: &'w Lines,
        claim: &'w Claim,
        solution: Option<&'w [(usize, num_rational::BigRational)]>,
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
        let mut sink = HashSink(sha2::Sha256::new());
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

struct HashSink(sha2::Sha256);

impl io::Write for HashSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
