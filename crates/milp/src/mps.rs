//! Exact MPS parser and lossless rational rescaling loader (feature `mps`).
//!
//! Reads free and fixed MPS files via [`milp_format::mps`], lowers them to an exact
//! [`milp_core::raw::RawModel`], clears fractional coefficients and bounds into coprime integer
//! arithmetic via [`milp_core::scale::ExactScaler`], and automatically unscales objectives, dual
//! bounds, primal solutions, and rays back to the original MPS units.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

use milp_core::model::problem;
use milp_core::{raw, scale};
use milp_exact::decimal as exact_decimal;
use milp_format::mps as format_mps;

use crate::bridge::runner;
use crate::{model, options, solve};

/// Errors returned while reading, parsing, or exact-scaling an MPS instance.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MpsError {
    /// Reading the MPS file from disk failed, or the parser rejected its syntax.
    #[error("failed to read or parse MPS input: {message}")]
    Parse {
        /// Plain explanation of the I/O or syntax failure.
        message: String,
    },
    /// Model values cannot be cleared into bounded exact integer coordinates.
    #[error("MPS problem cannot be represented in exact integer engine bounds: {message}")]
    Unrepresentable {
        /// Plain explanation of the scaling or domain failure.
        message: String,
    },
    /// Lowered model validation failed.
    #[error(transparent)]
    Build(#[from] model::BuildError),
}

/// Loaded MPS instance ready to inspect, solve, or verify in original unscaled coordinates.
#[derive(Clone)]
pub struct LoadedMps {
    name: String,
    sense: model::Sense,
    raw_model: Arc<raw::RawModel>,
    var_by_name: BTreeMap<String, model::Var>,
    lowered: Option<LoweredMps>,
}

#[derive(Clone)]
struct LoweredMps {
    model: model::Model,
    rescale: Arc<scale::Rescale>,
}

impl fmt::Debug for LoadedMps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedMps")
            .field("name", &self.name)
            .field("sense", &self.sense)
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("is_scaled", &self.is_scaled())
            .field("trivially_infeasible", &self.lowered.is_none())
            .finish()
    }
}

impl LoadedMps {
    /// Returns the `NAME` header recorded in the MPS file.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the optimization [`model::Sense`] declared in the MPS file.
    #[must_use]
    pub const fn sense(&self) -> model::Sense {
        self.sense
    }

    /// Returns the number of structural variables in the MPS instance.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.raw_model.columns.len()
    }

    /// Returns the number of linear constraint rows in the MPS instance.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.raw_model.rows.len()
    }

    /// Returns `true` if lossless rescaling transformed columns, objective offset, or multipliers,
    /// or introduced synthetic slack/constant columns.
    #[must_use]
    pub fn is_scaled(&self) -> bool {
        self.lowered.as_ref().is_some_and(|l| {
            !l.rescale.is_unscaled_coefficients()
                || l.model.num_vars() != self.raw_model.columns.len()
        })
    }

    /// Looks up a variable handle by exact MPS column name.
    #[must_use]
    pub fn var(&self, name: &str) -> Option<model::Var> {
        self.var_by_name.get(name).copied()
    }

    /// Iterates over `(name, Var)` pairs in lexicographical variable name order.
    pub fn vars(&self) -> impl Iterator<Item = (&str, model::Var)> + '_ {
        self.var_by_name
            .iter()
            .map(|(name, &var)| (name.as_str(), var))
    }

    /// Returns the lowered scaled [`model::Model`], or `None` if proven trivially infeasible on an
    /// empty integer box at load time.
    #[must_use]
    pub fn model(&self) -> Option<&model::Model> {
        self.lowered.as_ref().map(|l| &l.model)
    }

    /// Solves this MPS instance and returns outcomes, solutions, and bounds unscaled back into
    /// original MPS units.
    pub fn solve(&self, options: &options::Options) -> Result<solve::Outcome, solve::SolveError> {
        self.solve_internal(options, None)
    }

    /// Solves this MPS instance while streaming unscaled progress events to `observer`.
    pub fn solve_with_observer(
        &self,
        options: &options::Options,
        observer: &mut dyn solve::Observer,
    ) -> Result<solve::Outcome, solve::SolveError> {
        self.solve_internal(options, Some(observer))
    }

    fn solve_internal(
        &self,
        options: &options::Options,
        observer: Option<&mut dyn solve::Observer>,
    ) -> Result<solve::Outcome, solve::SolveError> {
        let Some(ref lowered) = self.lowered else {
            let lvl = solve::LevelOutcome {
                level: model::LevelId::from_slot(0),
                status: solve::Verdict::Infeasible,
                objective: None,
                bound: None,
                stats: solve::Stats::default(),
            };
            return Ok(solve::Outcome::from_parts(solve::OutcomeParts {
                verdict: solve::Verdict::Infeasible,
                stop_reason: solve::StopReason::Completed,
                objective: None,
                bound: None,
                root_bound: None,
                solution: None,
                ray: None,
                levels: vec![lvl],
                stats: solve::Stats::default(),
                certificate: None,
            }));
        };

        runner::solve_with_raw(
            &lowered.model,
            Arc::clone(&self.raw_model),
            Arc::clone(&lowered.rescale),
            options,
            observer,
        )
    }

    pub(crate) fn raw_model(&self) -> &raw::RawModel {
        &self.raw_model
    }
}

/// Parses an MPS instance from string `text`.
pub fn load_str(text: &str) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::parse(text).map_err(|err| MpsError::Parse {
        message: err.to_string(),
    })?;

    lower_parsed(&parsed)
}

/// Reads and parses an MPS instance (plain or gzip-compressed `.mps.gz`) from `path`.
pub fn load_file(path: impl AsRef<Path>) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::read(path.as_ref()).map_err(|err| MpsError::Parse {
        message: err.to_string(),
    })?;

    lower_parsed(&parsed)
}

fn lower_parsed(parsed: &format_mps::Mps) -> Result<LoadedMps, MpsError> {
    let mut raw_model = format_mps::to_raw(parsed).map_err(|err| match err {
        format_mps::MpsRawError::Mps(e) => MpsError::Parse {
            message: e.to_string(),
        },
        other => MpsError::Unrepresentable {
            message: other.to_string(),
        },
    })?;

    let sense = match parsed.sense() {
        format_mps::Sense::Minimise => model::Sense::Minimize,
        format_mps::Sense::Maximise => model::Sense::Maximize,
    };

    if raw_model.objectives.is_empty() {
        let raw_sense = match sense {
            model::Sense::Minimize => raw::RawSense::Minimize,
            model::Sense::Maximize => raw::RawSense::Maximize,
        };
        let zero_obj = raw::RawObjective::new(
            "",
            raw_sense,
            Vec::new(),
            exact_decimal::Decimal::integer(0),
        );
        raw_model.objectives.push(zero_obj);
    }

    let mut var_by_name = BTreeMap::new();
    let mut names = Vec::with_capacity(raw_model.columns.len());
    for (idx, col) in raw_model.columns.iter().enumerate() {
        let slot = u32::try_from(idx).map_err(|_| MpsError::Unrepresentable {
            message: "MPS column count exceeds 32-bit index limit".to_owned(),
        })?;
        var_by_name.insert(col.name.clone(), model::Var::from_slot(slot));
        names.push(Some(col.name.clone()));
    }

    let raw_arc = Arc::new(raw_model);
    let user_row_count = raw_arc.rows.len();

    let lowered = match scale::ExactScaler::exact().scale(&raw_arc, None) {
        Ok(spec) => {
            let rescale = Arc::new(spec.rescale.clone());
            let mip_problem = problem::MipProblem::from_scaled_spec(&spec).map_err(|err| {
                MpsError::Unrepresentable {
                    message: err.to_string(),
                }
            })?;
            let mdl = model::Model::from_parts(
                Arc::new(mip_problem),
                user_row_count,
                vec![sense],
                names,
                Vec::new(),
            );
            Some(LoweredMps {
                model: mdl,
                rescale,
            })
        }
        Err(scale::ScaleError::TriviallyInfeasible { .. }) => None,
        Err(err) => {
            return Err(MpsError::Unrepresentable {
                message: err.to_string(),
            });
        }
    };

    Ok(LoadedMps {
        name: parsed.name().to_owned(),
        sense,
        raw_model: raw_arc,
        var_by_name,
        lowered,
    })
}
