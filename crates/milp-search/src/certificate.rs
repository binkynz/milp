//! Exact VIPR proof certificate vocabulary, search-tree proof assembly, held-level replay, and
//! multi-level certificate manifest writing.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

pub(crate) mod deriving;
pub mod manifest;
pub mod problem;
pub mod replaying;
pub mod searching;

use std::cmp;
use std::fmt;
use std::path::PathBuf;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::certificate;
use milp_core::model::level;

use crate::certificate::manifest::uncertified;
use crate::certificate::problem::constraint;
use crate::certificate::searching::reason;

/// Whether a search's proof recording reached its byte cap.
///
/// Past the cap, no further proof data is recorded, so the emitted proof states less than the
/// search proved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Capped {
    /// Proof recording stayed within the configured cap.
    #[default]
    No,
    /// Proof recording hit the cap and dropped subsequent records.
    Yes,
}

/// Claim stated by a written VIPR proof on the file's objective (excluding any constant offset).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Claim {
    /// The stated problem has no feasible integer point.
    Infeasible,
    /// Optimal objective value lies in `[lower, upper]` (either endpoint may be unbounded).
    Range(Option<BigRational>, Option<BigRational>),
}

impl fmt::Display for Claim {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Claim::Infeasible => write!(formatter, "infeas"),
            Claim::Range(lower, upper) => {
                write!(formatter, "range ")?;
                match lower {
                    Some(lower) => write!(formatter, "{lower}")?,
                    None => write!(formatter, "-inf")?,
                }
                match upper {
                    Some(upper) => write!(formatter, " {upper}"),
                    None => write!(formatter, " inf"),
                }
            }
        }
    }
}

/// One derived constraint line in a written VIPR proof, written with last-use index `-1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    constraint: constraint::Constraint,
    reason: reason::Reason,
}

impl Derivation {
    /// Creates a derived proof line from its constraint and justification.
    pub fn new(constraint: constraint::Constraint, reason: reason::Reason) -> Derivation {
        Derivation { constraint, reason }
    }

    /// Returns the derived constraint.
    pub fn constraint(&self) -> &constraint::Constraint {
        &self.constraint
    }

    /// Returns the derivation justification.
    pub fn reason(&self) -> &reason::Reason {
        &self.reason
    }
}

impl fmt::Display for Derivation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {} -1", self.constraint, self.reason)
    }
}

/// Optimization direction of a stated problem's objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Minimize the objective.
    Minimise,
    /// Maximize the objective.
    Maximise,
}

/// Engine-held variable bound lookup at a proof reading, expressed in file units by file column.
pub trait Holding {
    /// Returns the held bound value for `column` on `side`, or `None` past the columns.
    fn held(&self, column: usize, side: Side) -> Option<BigRational>;
}

impl Holding for Vec<(BigRational, BigRational)> {
    fn held(&self, column: usize, side: Side) -> Option<BigRational> {
        self.get(column).map(|(lower, upper)| match side {
            Side::Lower => lower.clone(),
            Side::Upper => upper.clone(),
        })
    }
}

/// Lookup for the proof line stating a column's bound side.
pub trait Picking {
    /// Returns the line and value matching `held` (or the tightest stated bound when `held` is
    /// `None`).
    fn pick(
        &self,
        column: usize,
        side: Side,
        held: Option<&BigRational>,
    ) -> Option<(certificate::Line, BigRational)>;

    /// Returns `true` when at least one proof line states `column` on `side`.
    fn stated(&self, column: usize, side: Side) -> bool;
}

/// Exact conversion from fixed-width simplex exact values to arbitrary-precision rationals.
#[derive(Clone, Copy, Debug)]
pub struct Rational;

impl Rational {
    /// Converts `value` (`±magnitude / (2^exponent · odd denominator)`) to a [`BigRational`].
    pub fn of(value: &milp_simplex::exact::Value) -> BigRational {
        let whole = |limbs: [u64; 6]| {
            BigInt::from(BigUint::from_bytes_le(
                &limbs
                    .iter()
                    .flat_map(|limb| limb.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ))
        };
        let magnitude = whole(value.magnitude());
        let numerator = match value.sign() {
            cmp::Ordering::Less => -magnitude,
            cmp::Ordering::Equal | cmp::Ordering::Greater => magnitude,
        };
        let denominator = whole(value.denominator()) << usize::from(value.exponent());
        if denominator.is_zero() {
            return BigRational::from_integer(numerator);
        }

        BigRational::new(numerator, denominator)
    }
}

/// Stated row in a VIPR proof: optional lower/upper side line bindings and linear terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    lower: Option<(certificate::Line, BigRational)>,
    upper: Option<(certificate::Line, BigRational)>,
    terms: Vec<(usize, BigRational)>,
}

impl Row {
    /// Constructs a stated proof row from its optional lower/upper side lines and linear terms.
    pub fn new(
        lower: Option<(certificate::Line, BigRational)>,
        upper: Option<(certificate::Line, BigRational)>,
        terms: Vec<(usize, BigRational)>,
    ) -> Row {
        Row {
            lower,
            upper,
            terms,
        }
    }

    /// Returns the lower-side proof line and right-hand side, if present.
    pub fn lower(&self) -> Option<&(certificate::Line, BigRational)> {
        self.lower.as_ref()
    }

    /// Returns the upper-side proof line and right-hand side, if present.
    pub fn upper(&self) -> Option<&(certificate::Line, BigRational)> {
        self.upper.as_ref()
    }

    /// Returns the `(column, coefficient)` terms of the row.
    pub fn terms(&self) -> &[(usize, BigRational)] {
        &self.terms
    }
}

/// Which derived rows a search proof writes into the certificate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Rows {
    /// Write only derived rows referenced by the final claim.
    #[default]
    Read,
    /// Write every derived cut and learned row before the search tree so checkers inspect all.
    Every,
}

/// Display wrapper formatting a [`level::Rule`] for certificate manifests and problem statements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ruling(pub level::Rule);

impl fmt::Display for Ruling {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            level::Rule::Exact => write!(formatter, "exact"),
            level::Rule::Tolerance {
                numerator,
                denominator,
            } => write!(formatter, "tolerance {numerator}/{denominator}"),
            level::Rule::Absolute { amount } => write!(formatter, "absolute {amount}"),
        }
    }
}

/// Inequality or equality sense of a VIPR constraint line.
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
    /// Returns the single-letter VIPR sense token (`"G"`, `"L"`, or `"E"`).
    pub fn token(self) -> &'static str {
        match self {
            Sense::AtLeast => "G",
            Sense::AtMost => "L",
            Sense::Equal => "E",
        }
    }
}

/// Variable bound side in a VIPR proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    /// Lower bound side.
    Lower,
    /// Upper bound side.
    Upper,
}

impl Side {
    /// Returns the opposite bound side.
    pub fn other(self) -> Side {
        match self {
            Side::Lower => Side::Upper,
            Side::Upper => Side::Lower,
        }
    }

    /// Returns `"lower"` or `"upper"`.
    pub fn name(self) -> &'static str {
        match self {
            Side::Lower => "lower",
            Side::Upper => "upper",
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Report outcome of attempting to write a VIPR certificate to disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Written {
    /// Certified infeasibility written to the given path.
    Infeasible(PathBuf),
    /// Certified objective bound (and optional matching incumbent value) written to `path`.
    Bound {
        /// Output certificate path.
        path: PathBuf,
        /// Certified bound in file units and sense (including constant offset).
        bound: BigRational,
        /// Optional certified incumbent objective value.
        value: Option<BigRational>,
    },
    /// No certificate could be written for the given reason.
    Uncertified(uncertified::Uncertified),
}

impl fmt::Display for Written {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Written::Infeasible(path) => {
                writeln!(formatter, "certificate {} infeasible", path.display())
            }
            Written::Bound { path, bound, value } => {
                write!(formatter, "certificate {} bound {bound}", path.display())?;
                match value {
                    Some(value) => writeln!(formatter, " value {value}"),
                    None => writeln!(formatter),
                }
            }
            Written::Uncertified(reason) => writeln!(formatter, "uncertified {reason}"),
        }
    }
}
