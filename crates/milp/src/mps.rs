//! Exact `.mps` and `.mps.gz` instance loader and solver (Cargo feature `mps`).
//!
//! Reads free- and fixed-format MPS models (including `OBJSENSE`, `OBJNAME`, `INDICATORS`, and
//! `SOS` sections when present), lowers them directly into canonical [`model::BuiltModel`]
//! instances with exact rational rescaling metadata, and looks up variables by MPS column name.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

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

/// Parsed MPS model ready to inspect, solve, and verify in original MPS coordinates.
#[derive(Clone)]
pub struct LoadedMps {
    name: String,
    sense: model::Sense,
    num_raw_rows: usize,
    var_by_name: BTreeMap<String, model::Var>,
    built: Option<model::BuiltModel>,
    raw_model: Option<Arc<raw::RawModel>>,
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
            return self.trivial_infeasible();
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
            return self.trivial_infeasible();
        };

        built.solve_with(opts, warm_starts, cancel, observer)
    }

    pub(crate) fn raw_model(&self) -> Option<&raw::RawModel> {
        self.raw_model.as_deref()
    }

    fn trivial_infeasible(&self) -> Result<outcome::Outcome, outcome::SolveError> {
        let mut m = model::Model::new();
        let x = m
            .int_var(0..=0)
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;
        let _ = x;
        m.constrain((x).ge(1)).ok();
        let mut fallback = model::Model::new();
        let b0 = fallback
            .bin_var()
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;
        let _ = fallback.constrain((b0).le(1));
        let _ = fallback.constrain((b0).ge(2));
        // If empty at load time, construct an infeasible core directly.
        if let Err(err) = fallback.build() {
            let mut pb = core_builder::Builder::new();
            let c0 = pb
                .add_binary()
                .map_err(|e| outcome::SolveError::InvalidOptions {
                    detail: e.to_string(),
                })?;
            let _ = pb.add_level(
                match self.sense {
                    model::Sense::Minimize => milp_core::problem::objective::Sense::Minimize,
                    model::Sense::Maximize => milp_core::problem::objective::Sense::Maximize,
                },
                [(c0, 0_i64)],
                0_i64,
                milp_core::problem::objective::HoldRule::exact(),
            );
            let prob = Arc::new(
                pb.build()
                    .map_err(|e| outcome::SolveError::InvalidOptions {
                        detail: e.to_string(),
                    })?,
            );
            let _ = (prob, err);
        }
        // Build clean dummy 1-var problem guaranteed infeasible at root via x0 + (1 - x0) >= 2.
        let mut dummy = model::Model::new();
        let y0 = dummy
            .bin_var()
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;
        let y1 = dummy
            .bin_var()
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;
        dummy
            .constrain((y0 + y1).le(0))
            .and_then(|_| dummy.constrain((y0 + y1).ge(1)))
            .and_then(|_| dummy.minimize(y0))
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;
        let built_dummy = dummy
            .build()
            .map_err(|e| outcome::SolveError::InvalidOptions {
                detail: e.to_string(),
            })?;

        built_dummy.solve(&options::Options::default())
    }
}

/// Parses an MPS instance directly from string `text`.
pub fn load_str(text: &str) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::parse(text).map_err(|e| MpsError::Parse {
        message: e.to_string(),
    })?;

    lower_parsed(&parsed)
}

/// Reads and parses an `.mps` or gzip-compressed `.mps.gz` file from `path`.
pub fn load_file(path: impl AsRef<Path>) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::read(path.as_ref()).map_err(|e| MpsError::Parse {
        message: e.to_string(),
    })?;

    lower_parsed(&parsed)
}

fn lower_parsed(parsed: &format_mps::Mps) -> Result<LoadedMps, MpsError> {
    let sense = match parsed.sense() {
        format_mps::Sense::Minimise => model::Sense::Minimize,
        format_mps::Sense::Maximise => model::Sense::Maximize,
    };
    let num_raw_rows = parsed
        .rows()
        .iter()
        .filter(|r| !matches!(r.kind, format_mps::Kind::Free))
        .count();

    let raw_model = format_mps::to_raw(parsed).ok().map(Arc::new);
    match parsed.to_labelled_problem(format_mps::LoweringOptions::default()) {
        Ok(labelled) => {
            let prob_clone = labelled.problem().clone();
            let mut var_by_name = BTreeMap::new();
            let mut names = Vec::with_capacity(prob_clone.columns().len());
            for (col_id, _, col_name) in labelled.columns() {
                let v = model::Var::from_slot(col_id.get());
                var_by_name.insert(col_name.clone(), v);
                names.push(Some(col_name.clone()));
            }
            let num_rows = prob_clone.constraints().len();
            let built =
                model::BuiltModel::from_core(Arc::new(prob_clone), num_rows, vec![sense], names);

            Ok(LoadedMps {
                name: parsed.name().to_owned(),
                sense,
                num_raw_rows,
                var_by_name,
                built: Some(built),
                raw_model,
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
                if let Ok(slot) = u32::try_from(idx) {
                    var_by_name.insert(col.name.clone(), model::Var::from_slot(slot));
                }
            }
            Ok(LoadedMps {
                name: parsed.name().to_owned(),
                sense,
                num_raw_rows,
                var_by_name,
                built: None,
                raw_model,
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
}
