//! Deterministic VIPR 1.0 text writer with inline SHA-256 wire-byte hashing.

use std::collections::BTreeMap;
use std::io::Write;

use milp_core::coord::OrigCol;
use milp_core::domain::{Endpoint, ObjSense, RelSense};
use milp_core::proof::vipr::{Certificate, Derivation, Fact, FactId, Goal, ProofStep, Solution};
use milp_exact::Rational;
use sha2::{Digest as _, Sha256};

use super::Digest;
use crate::error::{Error, Format};

/// Writer wrapper that updates a [`Sha256`] state with the exact bytes written.
struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        if let Some(slice) = buf.get(..written) {
            self.hasher.update(slice);
        }
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Emits a [`Certificate`] in canonical VIPR 1.0 text format.
pub(super) struct Emitter<W> {
    writer: HashingWriter<W>,
}

impl<W: Write> Emitter<W> {
    /// Creates an emitter targeting `writer`.
    pub(super) fn new(writer: W) -> Emitter<W> {
        Emitter {
            writer: HashingWriter {
                inner: writer,
                hasher: Sha256::new(),
            },
        }
    }

    /// Writes `cert` and returns the SHA-256 [`Digest`] of the emitted wire bytes.
    pub(super) fn write_certificate<State>(
        mut self,
        cert: &Certificate<State>,
    ) -> Result<Digest, Error> {
        self.write_str("VER 1.0\n")?;
        self.write_vars(cert)?;
        self.write_int(cert)?;
        self.write_objective(cert)?;
        self.write_axioms(cert.axioms())?;
        self.write_goal(cert.goal())?;
        self.write_solutions(cert.solutions())?;
        self.write_derivations(cert.steps())?;
        self.writer.flush().map_err(|source| Error::Io {
            context: "flushing vipr stream",
            source,
        })?;
        Ok(Digest::new(self.writer.hasher.finalize().into()))
    }

    fn write_vars<State>(&mut self, cert: &Certificate<State>) -> Result<(), Error> {
        self.write_line(format_args!("VAR {}", cert.vars().len()))?;
        for (col, var) in cert.vars().iter() {
            self.write_label(&var.name, "x", col.index())?;
            self.write_str("\n")?;
        }
        Ok(())
    }

    fn write_int<State>(&mut self, cert: &Certificate<State>) -> Result<(), Error> {
        let count = cert
            .vars()
            .iter()
            .filter(|(_, var)| var.is_integral)
            .count();
        self.write_fmt(format_args!("INT {count}"))?;
        for (col, var) in cert.vars().iter() {
            if var.is_integral {
                self.write_fmt(format_args!(" {}", col.get()))?;
            }
        }
        self.write_str("\n")
    }

    fn write_objective<State>(&mut self, cert: &Certificate<State>) -> Result<(), Error> {
        let sense = match cert.objective().sense {
            ObjSense::Minimize => "min",
            ObjSense::Maximize => "max",
        };
        self.write_line(format_args!("OBJ {sense}"))?;
        let mut merged: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        for (col, coeff) in &cert.objective().terms {
            *merged.entry(*col).or_default() += coeff;
        }
        merged.retain(|_, coeff| !coeff.is_zero());
        self.write_terms(merged.iter().map(|(&col, coeff)| (col, coeff)))?;
        self.write_str("\n")
    }

    fn write_axioms(&mut self, axioms: &[Fact]) -> Result<(), Error> {
        self.write_line(format_args!("CON {} 0", axioms.len()))?;
        for (index, axiom) in axioms.iter().enumerate() {
            self.write_fact(axiom, "c", index)?;
            self.write_str("\n")?;
        }
        Ok(())
    }

    fn write_goal(&mut self, goal: &Goal) -> Result<(), Error> {
        match goal {
            Goal::Infeasible => self.write_str("RTP infeas\n"),
            Goal::Range(interval) => {
                self.write_str("RTP range ")?;
                match interval.lower() {
                    Endpoint::Unbounded => self.write_str("-inf")?,
                    Endpoint::Finite(value) => self.write_fmt(format_args!("{value}"))?,
                }
                self.write_str(" ")?;
                match interval.upper() {
                    Endpoint::Unbounded => self.write_str("inf")?,
                    Endpoint::Finite(value) => self.write_fmt(format_args!("{value}"))?,
                }
                self.write_str("\n")
            }
        }
    }

    fn write_solutions(&mut self, solutions: &[Solution]) -> Result<(), Error> {
        self.write_line(format_args!("SOL {}", solutions.len()))?;
        for (index, solution) in solutions.iter().enumerate() {
            self.write_label(&solution.name, "s", index)?;
            self.write_str(" ")?;
            let count = solution
                .values
                .values()
                .filter(|value| !value.is_zero())
                .count();
            self.write_fmt(format_args!("{count}"))?;
            for (col, value) in &solution.values {
                if !value.is_zero() {
                    self.write_fmt(format_args!(" {} {value}", col.get()))?;
                }
            }
            self.write_str("\n")?;
        }
        Ok(())
    }

    fn write_derivations(&mut self, steps: &[Derivation]) -> Result<(), Error> {
        self.write_line(format_args!("DER {}", steps.len()))?;
        for (index, derivation) in steps.iter().enumerate() {
            self.write_fact(&derivation.fact, "d", index)?;
            self.write_str(" { ")?;
            self.write_step(&derivation.step)?;
            self.write_str(" } -1\n")?;
        }
        Ok(())
    }

    fn write_fact(&mut self, fact: &Fact, prefix: &str, index: usize) -> Result<(), Error> {
        self.write_label(&fact.name, prefix, index)?;
        self.write_str(" ")?;
        let sense = match fact.statement.sense() {
            RelSense::Le => "L",
            RelSense::Eq => "E",
            RelSense::Ge => "G",
        };
        self.write_fmt(format_args!("{sense} {} ", fact.statement.rhs()))?;
        self.write_terms(
            fact.statement
                .terms()
                .iter()
                .map(|(col, coeff)| (*col, coeff)),
        )
    }

    fn write_terms<'a>(
        &mut self,
        terms: impl ExactSizeIterator<Item = (OrigCol, &'a Rational)>,
    ) -> Result<(), Error> {
        self.write_fmt(format_args!("{}", terms.len()))?;
        for (col, coeff) in terms {
            self.write_fmt(format_args!(" {} {coeff}", col.get()))?;
        }
        Ok(())
    }

    fn write_step(&mut self, step: &ProofStep) -> Result<(), Error> {
        match step {
            ProofStep::Assumption => self.write_str("asm"),
            ProofStep::Solution => self.write_str("sol"),
            ProofStep::Linear(multipliers) => self.write_multipliers("lin", multipliers),
            ProofStep::Rounded(multipliers) => self.write_multipliers("rnd", multipliers),
            ProofStep::Unsplit {
                first,
                first_case,
                second,
                second_case,
            } => self.write_fmt(format_args!(
                "uns {} {} {} {}",
                first.get(),
                first_case.get(),
                second.get(),
                second_case.get()
            )),
        }
    }

    fn write_multipliers(
        &mut self,
        tag: &str,
        multipliers: &[(FactId, Rational)],
    ) -> Result<(), Error> {
        self.write_fmt(format_args!("{tag} {}", multipliers.len()))?;
        for (id, mult) in multipliers {
            self.write_fmt(format_args!(" {} {mult}", id.get()))?;
        }
        Ok(())
    }

    fn write_label(
        &mut self,
        name: &str,
        fallback_prefix: &str,
        index: usize,
    ) -> Result<(), Error> {
        if name.is_empty() {
            return self.write_fmt(format_args!("{fallback_prefix}{index}"));
        }
        if name.bytes().any(|b| b.is_ascii_whitespace() || b == b'%') {
            return Err(Error::Unsupported {
                format: Format::Vipr,
                feature: "name with whitespace or comment marker",
                line: None,
            });
        }
        self.write_str(name)
    }

    fn write_str(&mut self, text: &str) -> Result<(), Error> {
        self.writer
            .write_all(text.as_bytes())
            .map_err(|source| Error::Io {
                context: "writing vipr stream",
                source,
            })
    }

    fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) -> Result<(), Error> {
        self.writer.write_fmt(args).map_err(|source| Error::Io {
            context: "writing vipr stream",
            source,
        })
    }

    fn write_line(&mut self, args: std::fmt::Arguments<'_>) -> Result<(), Error> {
        self.write_fmt(args)?;
        self.write_str("\n")
    }
}
