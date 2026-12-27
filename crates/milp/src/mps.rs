//! Exact `.mps` and `.mps.gz` instance loader and solver (Cargo feature `mps`).
//!
//! Reads free- and fixed-format MPS models (including `OBJSENSE`, `OBJNAME`, `INDICATORS`, and
//! `SOS` sections when present), lowers them directly into canonical [`model::BuiltModel`]
//! instances with exact rational rescaling metadata, and looks up variables by MPS column name.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use thiserror::Error;

use milp_core::problem::builder as core_builder;
use milp_core::{raw, scale};
use milp_format::mps as format_mps;

use crate::{exec, model, options, outcome};

/// Errors returned while loading, parsing, or lowering an MPS model.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MpsError {
    /// Filesystem read failed or MPS text had invalid syntax.
    #[error("failed to parse or read MPS input: {message}")]
    Parse {
        /// Plain error detail.
        message: String,
    },
    /// Model values or constraints exceed exact solver magnitude limits.
    #[error("MPS instance cannot be lowered to exact integer bounds: {message}")]
    Unrepresentable {
        /// Plain error detail.
        message: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum RawModelError {
    UnsupportedSection,
    Lowering(MpsError),
}

struct LazyRawModel {
    parsed: format_mps::Mps,
    cached: OnceLock<Result<raw::RawModel, RawModelError>>,
}

impl LazyRawModel {
    fn new(parsed: format_mps::Mps) -> Self {
        Self {
            parsed,
            cached: OnceLock::new(),
        }
    }

    fn get(&self) -> Result<&raw::RawModel, RawModelError> {
        self.cached
            .get_or_init(|| {
                format_mps::to_raw(&self.parsed).map_err(|e| match e {
                    format_mps::MpsRawError::UnsupportedConstruct { .. } => {
                        RawModelError::UnsupportedSection
                    }
                    other => RawModelError::Lowering(MpsError::Unrepresentable {
                        message: other.to_string(),
                    }),
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// Parsed MPS model ready to inspect, solve, and verify in original MPS coordinates.
#[derive(Clone)]
pub struct LoadedMps {
    name: String,
    sense: model::Sense,
    num_raw_rows: usize,
    var_by_name: BTreeMap<String, model::Var>,
    built: Option<model::BuiltModel>,
    raw_model: Arc<LazyRawModel>,
}

impl fmt::Debug for LoadedMps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedMps")
            .field("name", &self.name)
            .field("sense", &self.sense)
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("is_scaled", &self.is_scaled())
            .finish()
    }
}

impl LoadedMps {
    /// Returns the `NAME` header from the MPS file.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the optimization [`model::Sense`] declared in the MPS file.
    #[must_use]
    pub const fn sense(&self) -> model::Sense {
        self.sense
    }

    /// Returns the number of variables in the MPS instance.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.var_by_name.len()
    }

    /// Returns the number of constraint rows declared in the MPS instance.
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_raw_rows
    }

    /// Returns `true` if lossless exact rescaling is active on columns, objectives, or signs.
    #[must_use]
    pub fn is_scaled(&self) -> bool {
        self.built
            .as_ref()
            .and_then(|b| b.core_problem().rescale())
            .is_some_and(|rs| !rs.is_unscaled_coefficients())
    }

    /// Looks up a variable handle by exact MPS column name.
    #[must_use]
    pub fn var(&self, name: &str) -> Option<model::Var> {
        self.var_by_name.get(name).copied()
    }

    /// Iterates over `(name, Var)` pairs sorted lexicographically by variable name.
    pub fn vars(&self) -> impl Iterator<Item = (&str, model::Var)> + '_ {
        self.var_by_name
            .iter()
            .map(|(name, &var)| (name.as_str(), var))
    }

    /// Borrows the lowered immutable [`model::BuiltModel`], or `None` if integer rounding proved
    /// an empty domain at load time.
    #[must_use]
    pub const fn model(&self) -> Option<&model::BuiltModel> {
        self.built.as_ref()
    }

    /// Solves this MPS instance and returns exact results unscaled into original MPS units.
    pub fn solve(&self, opts: &options::Options) -> Result<outcome::Outcome, outcome::SolveError> {
        let Some(ref built) = self.built else {
            return Ok(Self::trivial_infeasible());
        };

        built.solve(opts)
    }

    /// Solves this MPS instance with warm starts, cancellation, and progress observer.
    pub fn solve_with(
        &self,
        opts: &options::Options,
        warm_starts: &[outcome::WarmStart],
        cancel: Option<&exec::CancelToken>,
        observer: Option<&mut dyn outcome::Observer>,
    ) -> Result<outcome::Outcome, outcome::SolveError> {
        let Some(ref built) = self.built else {
            return Ok(Self::trivial_infeasible());
        };

        built.solve_with(opts, warm_starts, cancel, observer)
    }

    pub(crate) fn raw_model(&self) -> Result<&raw::RawModel, RawModelError> {
        self.raw_model.get()
    }

    fn trivial_infeasible() -> outcome::Outcome {
        outcome::translate::trivial_infeasible(model::LevelId::from_slot(0))
    }
}

/// Lowers an already-parsed [`format_mps::Mps`] instance without re-serializing or re-parsing.
#[doc(hidden)]
pub fn load_parsed(parsed: format_mps::Mps) -> Result<LoadedMps, MpsError> {
    let sense = match parsed.sense() {
        format_mps::Sense::Minimise => model::Sense::Minimize,
        format_mps::Sense::Maximise => model::Sense::Maximize,
    };
    let num_raw_rows = parsed
        .rows()
        .iter()
        .filter(|r| !matches!(r.kind, format_mps::Kind::Free))
        .count();
    let name = parsed.name().to_owned();

    match parsed.to_labelled_problem(format_mps::LoweringOptions::default()) {
        Ok(labelled) => {
            let (prob, col_labels, _row_labels) = labelled.into_parts();
            let num_rows = prob.constraints().len();
            let num_orig = prob
                .rescale()
                .map_or(col_labels.len(), scale::Rescale::num_original_columns);
            let mut var_by_name = BTreeMap::new();
            let mut names = Vec::with_capacity(col_labels.len());
            for (idx, col_name) in col_labels.into_iter().enumerate() {
                let slot = u32::try_from(idx).map_err(|_| MpsError::Unrepresentable {
                    message: String::from("MPS column count exceeds u32"),
                })?;
                let v = model::Var::from_slot(slot);
                if idx < num_orig {
                    var_by_name.insert(col_name.clone(), v);
                }
                names.push(Some(col_name));
            }
            let built = model::BuiltModel::from_core(Arc::new(prob), num_rows, vec![sense], names);

            Ok(LoadedMps {
                name,
                sense,
                num_raw_rows,
                var_by_name,
                built: Some(built),
                raw_model: Arc::new(LazyRawModel::new(parsed)),
            })
        }
        Err(
            format_mps::MpsProblemError::Build(
                core_builder::Error::EmptyBounds | core_builder::Error::Unreachable,
            )
            | format_mps::MpsProblemError::Scale(scale::ScaleError::TriviallyInfeasible { .. }),
        ) => {
            let mut var_by_name = BTreeMap::new();
            for (idx, col) in parsed.columns().iter().enumerate() {
                let slot = u32::try_from(idx).map_err(|_| MpsError::Unrepresentable {
                    message: String::from("MPS column count exceeds u32"),
                })?;
                var_by_name.insert(col.name.clone(), model::Var::from_slot(slot));
            }
            Ok(LoadedMps {
                name,
                sense,
                num_raw_rows,
                var_by_name,
                built: None,
                raw_model: Arc::new(LazyRawModel::new(parsed)),
            })
        }
        Err(format_mps::MpsProblemError::Mps(e)) => Err(MpsError::Parse {
            message: e.to_string(),
        }),
        Err(other) => Err(MpsError::Unrepresentable {
            message: other.to_string(),
        }),
    }
}

/// Parses an MPS instance directly from string `text`.
pub fn load_str(text: &str) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::parse(text).map_err(|e| MpsError::Parse {
        message: e.to_string(),
    })?;

    load_parsed(parsed)
}

/// Reads and parses an `.mps` or gzip-compressed `.mps.gz` file from `path`.
pub fn load_file(path: impl AsRef<Path>) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::read(path.as_ref()).map_err(|e| MpsError::Parse {
        message: e.to_string(),
    })?;

    load_parsed(parsed)
}

#[cfg(test)]
mod tests {
    use crate::{check, exact, mps, options, outcome};

    #[test]
    fn loads_solves_and_checks_simple_mps() {
        let mps_text = "\
NAME          TINY
OBJSENSE
  MAX
ROWS
 N  OBJ
 L  R1
COLUMNS
    X1        OBJ       3   R1        1
    X2        OBJ       2   R1        1
RHS
    RHS1      R1        4.5
BOUNDS
 UP BND1      X1        2
 UI BND1      X2        5
ENDATA
";
        let loaded = mps::load_str(mps_text).expect("MPS loads");
        let out = loaded.solve(&options::Options::default()).expect("solves");
        assert!(matches!(out, outcome::Outcome::Optimal(_)));
        assert_eq!(
            out.objective(),
            Some(&exact::Rational::new(21, 2).expect("21/2"))
        );
        check::check_mps(&loaded, &out).expect("MPS checks");
    }

    #[test]
    fn raw_model_marks_indicators_as_unsupported_section() {
        let ind_mps = "\
NAME          IND
ROWS
 N  OBJ
 G  R_IND
COLUMNS
    Z         'MARKER'                 'INTORG'
    Z         OBJ       1
    X         R_IND     1
    ZEND      'MARKER'                 'INTEND'
RHS
    RHS1      R_IND     2
BOUNDS
 BV BND       Z
 UP BND       X         4
INDICATORS
    IF R_IND  Z         1
ENDATA
";
        let loaded = mps::load_str(ind_mps).expect("indicator MPS loads");
        assert!(matches!(
            loaded.raw_model(),
            Err(mps::RawModelError::UnsupportedSection)
        ));
    }
}
