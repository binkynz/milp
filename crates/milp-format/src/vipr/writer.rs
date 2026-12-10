//! Buffered VIPR 1.0 certificate serializer, chunked UTF-8 derivation storage, and SHA-256 hashing.
//!
//! Streams VIPR 1.0 sections (`VER`, `VAR`, `INT`, `OBJ`, `CON`, `RTP`, `SOL`, `DER`) directly
//! through any [`std::io::Write`] sink without materializing a second full copy in memory, and
//! stores formatted derivation lines in 1 MiB UTF-8 chunks to keep peak heap usage bounded.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;
use sha2::{Digest as _, Sha256};

use milp_core::problem::{self, column};
use milp_core::proof::vipr as core_vipr;
use milp_core::space;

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

/// Errors returned when exporting a [`core_vipr::ProofDag`] to a VIPR 1.0 certificate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProofExportError {
    /// Core proof verification failed against `problem` and `claim`.
    #[error(transparent)]
    InvalidProof(#[from] core_vipr::ViprError),
    /// A cutoff assumption reached the claim without being discharged (unsupported in VIPR 1.0).
    #[error("cutoff assumption at step {step:?} is not discharged for standalone VIPR 1.0 export")]
    OpenCutoffAssumption {
        /// Undischarged cutoff assumption step identifier.
        step: core_vipr::ProofStepId,
    },
    /// Claiming exact optimality in VIPR 1.0 requires a primal witness point for `SOL 1`.
    #[error("optimality VIPR claim requires a primal witness point")]
    MissingOptimalityWitness,
    /// Infeasible VIPR claims cannot carry a primal feasible witness point.
    #[error("infeasible VIPR claim cannot carry a primal witness point")]
    InfeasibleWithWitness,
    /// Primal witness width did not match `problem.columns().len()`.
    #[error("primal witness width {got} does not match problem column count {expected}")]
    WitnessWidth {
        /// Expected number of columns in the problem.
        expected: usize,
        /// Number of coordinates in the witness point.
        got: usize,
    },
    /// Explicit column name slice length did not match `problem.columns().len()`.
    #[error("column name count {got} does not match problem column count {expected}")]
    ColumnNameCount {
        /// Expected number of columns in the problem.
        expected: usize,
        /// Provided name count.
        got: usize,
    },
    /// Encountered a future core proof variant not representable in VIPR 1.0.
    #[error("proof step or claim variant cannot be represented in VIPR 1.0")]
    UnsupportedProofConstruct,
}

/// Owned VIPR 1.0 certificate components produced by [`export_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedProof {
    problem: Problem,
    derived: Lines,
    claim: Claim,
    solution: Option<Vec<(usize, BigRational)>>,
}

impl ExportedProof {
    /// Returns a streaming [`Writer`] borrowing this exported certificate.
    pub fn writer(&self) -> Writer<'_> {
        Writer::new(
            &self.problem,
            &self.derived,
            &self.claim,
            self.solution.as_deref(),
        )
    }

    /// Serializes this certificate to VIPR 1.0 text.
    pub fn to_vipr_string(&self) -> Result<String, io::Error> {
        let mut bytes = Vec::new();
        self.writer().write_to(&mut bytes)?;
        String::from_utf8(bytes).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    /// VIPR problem header and axiom constraints.
    pub fn problem(&self) -> &Problem {
        &self.problem
    }
    /// Derived VIPR lines (`DER`).
    pub fn derived(&self) -> &Lines {
        &self.derived
    }
    /// Claimed proof statement (`RTP`).
    pub fn claim(&self) -> &Claim {
        &self.claim
    }
    /// Optional primal witness coordinates (`SOL 1`).
    pub fn solution(&self) -> Option<&[(usize, BigRational)]> {
        self.solution.as_deref()
    }
}

/// Converts a verified [`core_vipr::ProofDag`] and [`core_vipr::ProofClaim`] on `problem`
/// into an [`ExportedProof`] ready for VIPR 1.0 serialization and independent verification.
///
/// Only ancestors reachable from `claim.proof_step()` are exported. Undischarged
/// `AssumptionKind::Cutoff` assumptions return [`ProofExportError::OpenCutoffAssumption`], and
/// `ProofClaim::Optimality` requires `witness` (`SOL 1`).
pub fn export_proof(
    problem: &problem::Problem,
    dag: &core_vipr::ProofDag,
    claim: &core_vipr::ProofClaim,
    witness: Option<&space::Point>,
    column_names: Option<&[String]>,
) -> Result<ExportedProof, ProofExportError> {
    dag.verify(problem, claim)?;
    let col_count = problem.columns().len();
    if let Some(names) = column_names
        && names.len() != col_count
    {
        return Err(ProofExportError::ColumnNameCount {
            expected: col_count,
            got: names.len(),
        });
    }
    let solution = match (claim, witness) {
        (core_vipr::ProofClaim::Optimality { .. }, None) => {
            return Err(ProofExportError::MissingOptimalityWitness);
        }
        (core_vipr::ProofClaim::Infeasible { .. }, Some(_)) => {
            return Err(ProofExportError::InfeasibleWithWitness);
        }
        (_, Some(point)) => {
            if point.values().len() != col_count {
                return Err(ProofExportError::WitnessWidth {
                    expected: col_count,
                    got: point.values().len(),
                });
            }
            Some(
                point
                    .values()
                    .iter()
                    .enumerate()
                    .filter(|&(_, &val)| val != 0)
                    .map(|(slot, &val)| (slot, BigRational::from_integer(BigInt::from(val))))
                    .collect(),
            )
        }
        (_, None) => None,
    };

    let reachable = reachable_steps(dag, claim.proof_step())?;
    let (obj_terms, vipr_claim) = claim_objective_and_rtp(problem, claim)?;
    let (names, integer) = column_metadata(problem, column_names);
    let axioms = collect_axioms(dag, &reachable)?;
    let derived = build_derived_lines(dag, claim.proof_step(), &reachable, &axioms)?;

    Ok(ExportedProof {
        problem: Problem::new(
            names,
            integer,
            Direction::Minimise,
            obj_terms,
            axioms.constraints,
            axioms.bound_count,
        ),
        derived,
        claim: vipr_claim,
        solution,
    })
}

fn reachable_steps(
    dag: &core_vipr::ProofDag,
    root: core_vipr::ProofStepId,
) -> Result<BTreeSet<usize>, ProofExportError> {
    let steps = dag.steps();
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];

    while let Some(step_id) = stack.pop() {
        let slot = step_id.slot();
        if !visited.insert(slot) {
            continue;
        }
        let step = steps
            .get(slot)
            .ok_or(core_vipr::ViprError::UnknownStep(step_id))?;

        match step.kind() {
            core_vipr::ProofStepKind::Axiom(_)
            | core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch) => {}
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Cutoff(_)) => {
                return Err(ProofExportError::OpenCutoffAssumption { step: step.id() });
            }
            core_vipr::ProofStepKind::Derived(deriv) => {
                stack.extend(deriv.multipliers().iter().map(|&(parent, _)| parent));
            }
            core_vipr::ProofStepKind::Unsplit(unsplit) => {
                stack.extend([
                    unsplit.left,
                    unsplit.left_assumption,
                    unsplit.right,
                    unsplit.right_assumption,
                ]);
            }
            _ => return Err(ProofExportError::UnsupportedProofConstruct),
        }
    }

    Ok(visited)
}

fn claim_objective_and_rtp(
    problem: &problem::Problem,
    claim: &core_vipr::ProofClaim,
) -> Result<(Vec<(usize, BigRational)>, Claim), ProofExportError> {
    let level_id = match claim {
        core_vipr::ProofClaim::Optimality { level, .. }
        | core_vipr::ProofClaim::DualBound { level, .. } => Some(*level),
        core_vipr::ProofClaim::Infeasible { .. } => {
            problem.objectives().levels().next().map(|(id, _)| id)
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };
    let (obj_terms, offset) = match level_id {
        None => (Vec::new(), 0),
        Some(id) => {
            let lvl = problem
                .objectives()
                .level(id)
                .ok_or(core_vipr::ViprError::ClaimNotEntailed)?;
            let obj = problem
                .objectives()
                .objective(lvl.objective())
                .ok_or(core_vipr::ViprError::ClaimNotEntailed)?;
            let terms = obj
                .terms()
                .iter()
                .filter(|&&(_, coeff)| coeff != 0)
                .map(|&(col, coeff)| (col.slot(), BigRational::from_integer(BigInt::from(coeff))))
                .collect();
            (terms, lvl.offset())
        }
    };
    let offset_rat = BigRational::from_integer(BigInt::from(offset));
    let rtp = match claim {
        core_vipr::ProofClaim::Infeasible { .. } => Claim::Infeasible,
        core_vipr::ProofClaim::DualBound { bound, .. } => Claim::Range {
            lower: Some(bound.to_big_rational() - offset_rat),
            upper: None,
        },
        core_vipr::ProofClaim::Optimality { objective, .. } => {
            let linear_val = BigRational::new(
                BigInt::from(objective.numerator()),
                BigInt::from(objective.denominator()),
            ) - offset_rat;
            Claim::Range {
                lower: Some(linear_val.clone()),
                upper: Some(linear_val),
            }
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };

    Ok((obj_terms, rtp))
}

fn column_metadata(
    problem: &problem::Problem,
    column_names: Option<&[String]>,
) -> (Vec<String>, Vec<usize>) {
    let mut names = Vec::with_capacity(problem.columns().len());
    let mut integer = Vec::new();
    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let cleaned = match column_names.and_then(|s| s.get(slot)) {
            Some(raw) if !raw.is_empty() => raw
                .chars()
                .map(|c| {
                    if c.is_whitespace() || c.is_control() {
                        '_'
                    } else {
                        c
                    }
                })
                .collect(),
            _ => format!("x{slot}"),
        };
        names.push(cleaned);
        if col.integrality() == column::Integrality::Integer {
            integer.push(slot);
        }
    }

    (names, integer)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AxiomKey {
    Row(u32, u8),
    Held(u32, u8),
    ColLower(u32),
    ColUpper(u32),
}

fn axiom_key_and_name(
    source: core_vipr::AxiomSource,
    sense: core_vipr::ProofSense,
) -> Result<(AxiomKey, String, bool), ProofExportError> {
    let (tag, sfx) = match sense {
        core_vipr::ProofSense::GreaterEqual => (0_u8, "g"),
        core_vipr::ProofSense::LessEqual => (1_u8, "l"),
        core_vipr::ProofSense::Equal => (2_u8, "e"),
    };
    let (key, name, is_bound) = match source {
        core_vipr::AxiomSource::Constraint(cid) => (
            AxiomKey::Row(cid.get(), tag),
            format!("c{}_{sfx}", cid.get()),
            false,
        ),
        core_vipr::AxiomSource::HeldConstraint(cid) => (
            AxiomKey::Held(cid.get(), tag),
            format!("h{}_{sfx}", cid.get()),
            false,
        ),
        core_vipr::AxiomSource::ColumnLower(c) => {
            (AxiomKey::ColLower(c.get()), format!("lb{}", c.get()), true)
        }
        core_vipr::AxiomSource::ColumnUpper(c) => {
            (AxiomKey::ColUpper(c.get()), format!("ub{}", c.get()), true)
        }
        _ => return Err(ProofExportError::UnsupportedProofConstruct),
    };
    Ok((key, name, is_bound))
}

fn collect_axioms(
    dag: &core_vipr::ProofDag,
    reachable: &BTreeSet<usize>,
) -> Result<CollectedAxioms, ProofExportError> {
    let (mut row_axioms, mut bound_axioms, mut seen) = (Vec::new(), Vec::new(), BTreeSet::new());
    for &slot in reachable {
        let Some(step) = dag.steps().get(slot) else {
            continue;
        };
        let core_vipr::ProofStepKind::Axiom(source) = *step.kind() else {
            continue;
        };
        let (key, name, is_bound) = axiom_key_and_name(source, step.constraint().sense())?;
        if seen.insert(key) {
            let con = to_vipr_constraint(name, step.constraint());
            if is_bound {
                bound_axioms.push((key, con));
            } else {
                row_axioms.push((key, con));
            }
        }
    }
    let bound_count = bound_axioms.len();
    let mut constraints = Vec::with_capacity(row_axioms.len() + bound_count);
    let mut line_map = BTreeMap::new();
    for (key, con) in row_axioms.into_iter().chain(bound_axioms) {
        line_map.insert(key, u64::try_from(constraints.len()).unwrap_or(u64::MAX));
        constraints.push(con);
    }
    Ok(CollectedAxioms {
        constraints,
        bound_count,
        line_map,
    })
}

struct CollectedAxioms {
    constraints: Vec<Constraint>,
    bound_count: usize,
    line_map: BTreeMap<AxiomKey, u64>,
}

fn build_derived_lines(
    dag: &core_vipr::ProofDag,
    root: core_vipr::ProofStepId,
    reachable: &BTreeSet<usize>,
    axioms: &CollectedAxioms,
) -> Result<Lines, ProofExportError> {
    let con_count = axioms.constraints.len();
    let mut lines = Lines::new();
    let mut step_line: BTreeMap<core_vipr::ProofStepId, u64> = BTreeMap::new();

    for &slot in reachable {
        let Some(step) = dag.steps().get(slot) else {
            continue;
        };
        let (prefix, reason) = match step.kind() {
            core_vipr::ProofStepKind::Axiom(source) => {
                let (key, _, _) = axiom_key_and_name(*source, step.constraint().sense())?;
                let con_idx = *axioms
                    .line_map
                    .get(&key)
                    .ok_or(core_vipr::ViprError::UnknownStep(step.id()))?;
                step_line.insert(step.id(), con_idx);
                continue;
            }
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Branch) => {
                ('a', Reason::Asm)
            }
            core_vipr::ProofStepKind::Assumption(core_vipr::AssumptionKind::Cutoff(_)) => {
                return Err(ProofExportError::OpenCutoffAssumption { step: step.id() });
            }
            core_vipr::ProofStepKind::Derived(deriv) => {
                ('d', build_derivation_reason(deriv, &step_line)?)
            }
            core_vipr::ProofStepKind::Unsplit(unsplit) => {
                let lookup = |id| {
                    step_line
                        .get(&id)
                        .copied()
                        .ok_or(core_vipr::ViprError::UnknownStep(id))
                };
                let reason = Reason::Uns {
                    first: (lookup(unsplit.left)?, lookup(unsplit.left_assumption)?),
                    second: (lookup(unsplit.right)?, lookup(unsplit.right_assumption)?),
                };
                ('d', reason)
            }
            _ => return Err(ProofExportError::UnsupportedProofConstruct),
        };
        let next_idx = u64::try_from(con_count + lines.len()).unwrap_or(u64::MAX);
        let name = format!("{prefix}{}", step.id().get());
        lines.push(&Derivation::new(
            to_vipr_constraint(name, step.constraint()),
            reason,
        ));
        step_line.insert(step.id(), next_idx);
    }

    // VIPR's Checker::claimed inspects only DER lines, so promote an Axiom root via 1*c_k.
    if let Some(step) = dag.steps().get(root.slot())
        && matches!(step.kind(), core_vipr::ProofStepKind::Axiom(_))
        && let Some(&con_idx) = step_line.get(&root)
    {
        let con = to_vipr_constraint(format!("d{}", root.get()), step.constraint());
        let one = BigRational::from_integer(BigInt::from(1));
        lines.push(&Derivation::new(con, Reason::Lin(vec![(con_idx, one)])));
    }

    Ok(lines)
}

fn build_derivation_reason(
    deriv: &core_vipr::Derivation,
    step_line: &BTreeMap<core_vipr::ProofStepId, u64>,
) -> Result<Reason, ProofExportError> {
    let mut merged: BTreeMap<u64, BigRational> = BTreeMap::new();
    for (parent_id, mult) in deriv.multipliers() {
        let line = *step_line
            .get(parent_id)
            .ok_or(core_vipr::ViprError::UnknownStep(*parent_id))?;
        *merged.entry(line).or_insert_with(BigRational::zero) += mult.to_big_rational();
    }
    let listed: Vec<(u64, BigRational)> =
        merged.into_iter().filter(|(_, c)| !c.is_zero()).collect();

    Ok(if deriv.round() {
        Reason::Rnd(listed)
    } else {
        Reason::Lin(listed)
    })
}

fn to_vipr_constraint(name: String, constraint: &core_vipr::ProofConstraint) -> Constraint {
    let sense = match constraint.sense() {
        core_vipr::ProofSense::GreaterEqual => Sense::AtLeast,
        core_vipr::ProofSense::LessEqual => Sense::AtMost,
        core_vipr::ProofSense::Equal => Sense::Equal,
    };
    let terms = constraint
        .terms()
        .iter()
        .filter(|(_, coeff)| !coeff.is_zero())
        .map(|(col, coeff)| (col.slot(), coeff.to_big_rational()))
        .collect();

    Constraint::new(name, sense, constraint.rhs().to_big_rational(), Some(terms))
}
