//! Parser and formatter for `.expected` benchmark expectation files.

use std::fmt;
use std::fs;
use std::path::Path;

use milp_exact::decimal;

/// Recorded expected status, objective value, scale, and optional published reference value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    /// Expected solve status.
    pub status: Status,
    /// Expected objective value in scaled integer units, if optimal.
    pub objective: Option<decimal::Decimal>,
    /// Scaling denominator relating scaled units back to original file units.
    pub scale: decimal::Decimal,
    /// Optional published exact benchmark objective value.
    pub koch: Option<decimal::Decimal>,
}

impl Expected {
    /// Reads and parses an `.expected` file from `path`.
    pub fn read(path: &Path) -> Result<Expected, Error> {
        let text = fs::read_to_string(path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;

        Expected::parse(&text)
    }

    /// Writes this expectation record to `path`.
    pub fn write(&self, path: &Path) -> Result<(), Error> {
        fs::write(path, self.to_string()).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Parses an `.expected` record from text.
    pub fn parse(text: &str) -> Result<Expected, Error> {
        let mut status = None;
        let mut objective = None;
        let mut scale = None;
        let mut koch = None;

        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let (key, value) = line.split_once(' ').ok_or(Error::Malformed {
                line: line.to_owned(),
            })?;
            let value = value.trim();

            match key {
                "status" => {
                    status = Some(match value {
                        "optimal" => Status::Optimal,
                        "infeasible" => Status::Infeasible,
                        _ => {
                            return Err(Error::Malformed {
                                line: line.to_owned(),
                            });
                        }
                    });
                }
                "objective" => objective = Some(value.parse()?),
                "scale" => scale = Some(value.parse()?),
                "koch" => koch = Some(value.parse()?),
                _ => {
                    return Err(Error::Malformed {
                        line: line.to_owned(),
                    });
                }
            }
        }

        Ok(Expected {
            status: status.ok_or(Error::Missing { key: "status" })?,
            objective,
            scale: scale.unwrap_or_else(|| decimal::Decimal::integer(1)),
            koch,
        })
    }
}

impl fmt::Display for Expected {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = match self.status {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
        };

        writeln!(formatter, "status {status}")?;
        if let Some(objective) = &self.objective {
            writeln!(formatter, "objective {objective}")?;
        }
        writeln!(formatter, "scale {}", self.scale)?;
        if let Some(koch) = &self.koch {
            writeln!(formatter, "koch {koch}")?;
        }
        Ok(())
    }
}

/// Expected outcome status in an `.expected` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Instance has a finite optimal solution.
    Optimal,
    /// Instance is infeasible.
    Infeasible,
}

/// Errors returned when reading, writing, or parsing an `.expected` file.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Filesystem I/O error.
    #[error("reading {path}: {source}")]
    Io {
        /// File path involved.
        path: String,
        /// Underlying OS error.
        source: std::io::Error,
    },
    /// Unexpected key or unparseable status line.
    #[error("malformed line {line:?}")]
    Malformed {
        /// Offending line text.
        line: String,
    },
    /// Required key omitted from file.
    #[error("missing {key}")]
    Missing {
        /// Name of the missing key.
        key: &'static str,
    },
    /// Invalid decimal literal in a numeric field.
    #[error(transparent)]
    Decimal(#[from] decimal::Error),
}
