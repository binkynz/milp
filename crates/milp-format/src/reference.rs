//! Parser for external reference solution files used in offline verification harnesses.

use milp_exact::decimal;

/// Parsed reference solution status, objective value, and primal column values.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// Reported model status.
    pub status: Status,
    /// Reported exact decimal objective value, if present.
    pub objective: Option<decimal::Decimal>,
    /// Reported `(column_name, primal_value)` entries.
    pub columns: Vec<(String, f64)>,
}

impl Solution {
    /// Parses a plain-text solution file containing `Model status`, `Objective`, and `# Columns`.
    pub fn parse(text: &str) -> Result<Solution, Error> {
        let mut lines = text.lines().map(str::trim);
        let mut status = None;
        let mut objective = None;
        let mut columns = Vec::new();

        while let Some(line) = lines.next() {
            if line == "Model status" {
                status = lines.next().map(|status| match status {
                    "Optimal" => Status::Optimal,
                    "Infeasible" => Status::Infeasible,
                    other => Status::Other(other.to_owned()),
                });
            } else if let Some(value) = line
                .strip_prefix("Objective ")
                .filter(|_| objective.is_none())
            {
                objective = Some(
                    value
                        .trim()
                        .parse::<decimal::Decimal>()
                        .map_err(|_| Error::Malformed)?,
                );
            } else if let Some(count) = line
                .strip_prefix("# Columns ")
                .filter(|_| columns.is_empty())
            {
                let count: usize = count.trim().parse().map_err(|_| Error::Malformed)?;
                for line in lines.by_ref().take(count) {
                    let (name, value) = line.split_once(' ').ok_or(Error::Malformed)?;
                    let value: f64 = value.trim().parse().map_err(|_| Error::Malformed)?;
                    columns.push((name.to_owned(), value));
                }
            }
        }

        Ok(Solution {
            status: status.ok_or(Error::Malformed)?,
            objective,
            columns,
        })
    }
}

/// Reported model status in a reference solution file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Optimal solution reported.
    Optimal,
    /// Infeasibility reported.
    Infeasible,
    /// Any other status label.
    Other(String),
}

/// Errors returned while running or parsing a reference solution file.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Filesystem or process I/O error.
    #[error("running or reading {path}: {source}")]
    Io {
        /// Path or command involved.
        path: String,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// Reference runner exited with failure.
    #[error("the reference solver failed on {model}:\n{log}")]
    Failed {
        /// Model name.
        model: String,
        /// Captured stderr/stdout log.
        log: String,
    },
    /// Reference runner exceeded its time limit.
    #[error("the reference solver ran past its time limit on {model}")]
    TimedOut {
        /// Model name.
        model: String,
    },
    /// Solution text did not match the expected structure.
    #[error("the solution file is malformed")]
    Malformed,
}
