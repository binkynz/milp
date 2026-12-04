//! Exact MPS file loading, lossless rational scaling, solving, and rescaling back to original
//! file units.
//!
//! Enabled by the `mps` Cargo feature. Parses plain `.mps` and gzip-compressed `.mps.gz` files
//! into exact decimal values, clears fractional bounds, coefficients, and costs into an exact
//! integer [`model::Model`], and maps solved primal values, objectives, dual bounds, and rays back
//! into the original unscaled MPS coordinate system without floating-point rounding.

use std::collections::BTreeMap;
use std::path::Path;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::rational as exact_rational;
use milp_format::entry::{self, scaled};
use milp_format::{instance, mps as format_mps};

use crate::{exact, model, options, solve};

/// Errors returned while parsing or lowering an MPS problem.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum MpsError {
    /// Failed to parse or validate the MPS text or file.
    #[error("MPS parse error: {message}")]
    Parse {
        /// Diagnostic description from the MPS parser.
        message: String,
    },
    /// A scaled coefficient, bound, side, offset, or activity exceeded exact 64-bit solver limits.
    #[error("MPS model exceeds exact representable limits after scaling: {message}")]
    Unrepresentable {
        /// Exact scaling diagnostic.
        message: String,
    },
    /// Failed while constructing the lowered [`model::Model`].
    #[error(transparent)]
    Build(#[from] model::BuildError),
}

/// Parsed and losslessly scaled MPS problem ready to inspect or solve.
///
/// Use [`LoadedMps::solve`] to solve the model and automatically map the returned objective, dual
/// bound, primal solution, and recession ray back into the original unscaled MPS units and sense.
#[derive(Clone, Debug)]
pub struct LoadedMps {
    name: String,
    sense: model::Sense,
    var_names: Vec<String>,
    by_name: BTreeMap<String, model::Var>,
    rescale: entry::Rescale,
    offset_in_model: bool,
    state: LoadedState,
}

#[derive(Clone, Debug)]
enum LoadedState {
    Ready(model::Model),
    TriviallyInfeasible,
}

impl LoadedMps {
    /// Returns the `NAME` header of the parsed MPS file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the optimization [`model::Sense`] (`Minimize` by default unless `OBJSENSE` sets
    /// `MAX`).
    pub const fn sense(&self) -> model::Sense {
        self.sense
    }

    /// Returns the number of variables in the MPS file.
    pub fn num_vars(&self) -> usize {
        self.var_names.len()
    }

    /// Looks up a variable handle by its MPS column name.
    pub fn var(&self, name: &str) -> Option<model::Var> {
        self.by_name.get(name).copied()
    }

    /// Iterates over all `(name, Var)` pairs in MPS column order.
    pub fn vars(&self) -> impl Iterator<Item = (&str, model::Var)> + '_ {
        self.var_names
            .iter()
            .enumerate()
            .filter_map(|(slot, name)| {
                u32::try_from(slot)
                    .ok()
                    .map(|s| (name.as_str(), model::Var::from_slot(s)))
            })
    }

    /// Returns `true` if continuous columns, objective costs, or the constant offset required
    /// non-unit scaling relative to the raw MPS file.
    pub fn is_scaled(&self) -> bool {
        !self.rescale.is_identity()
    }

    /// Borrows the lowered integer-scaled [`model::Model`], or `None` if inward rounding of
    /// fractional integer bounds or an unreachable row already proved infeasibility at load time.
    pub fn model(&self) -> Option<&model::Model> {
        match &self.state {
            LoadedState::Ready(mdl) => Some(mdl),
            LoadedState::TriviallyInfeasible => None,
        }
    }

    /// Solves the MPS problem under `options` and rescales all returned objective values, bounds,
    /// primal assignments, and recession rays back into the original unscaled MPS units and sense.
    pub fn solve(&self, options: &options::Options) -> Result<solve::Outcome, solve::SolveError> {
        let LoadedState::Ready(mdl) = &self.state else {
            return Ok(infeasible_outcome());
        };
        let raw = mdl.solve(options)?;

        Ok(self.rescale_outcome(raw))
    }

    fn rescale_outcome(&self, raw: solve::Outcome) -> solve::Outcome {
        if self.rescale.is_identity() && self.offset_in_model {
            return raw;
        }

        let rescale_val = |v: &exact::Rational| -> exact::Rational {
            // `mdl` returns values in `self.sense`. Convert back to minimized scaled space first.
            let min_scaled = match self.sense {
                model::Sense::Minimize => v.to_big(),
                model::Sense::Maximize => -v.to_big(),
            };
            let with_offset = if self.offset_in_model {
                min_scaled
            } else {
                min_scaled + BigRational::from_integer(BigInt::from(self.rescale.offset()))
            };
            let unscaled_min = with_offset / self.rescale.sigma();
            match self.sense {
                model::Sense::Minimize => exact::Rational::from_big(unscaled_min),
                model::Sense::Maximize => exact::Rational::from_big(-unscaled_min),
            }
        };

        let objective = raw.objective().map(rescale_val);
        let bound = raw.bound().map(rescale_val);
        let solution = raw.solution().map(|sol| {
            let scaled_vec: Vec<BigRational> = sol.iter().map(|(_, v)| v.to_big()).collect();
            let unscaled = self.rescale.values(&scaled_vec);
            solve::Solution::new(
                unscaled
                    .into_iter()
                    .map(exact::Rational::from_big)
                    .collect(),
            )
        });
        let ray = raw.ray().and_then(|r| self.rescale_ray(r));
        let ray_overflowed = raw.ray().is_some() && ray.is_none();
        let status = if ray_overflowed
            && matches!(
                raw.status(),
                solve::Status::Unbounded | solve::Status::InfeasibleOrUnbounded
            ) {
            solve::Status::Unknown
        } else {
            raw.status()
        };
        let root_bound = raw.root_bound().map(|rb| {
            let sigma_f = self.rescale.sigma().to_f64().unwrap_or(1.0);
            let off_f = if self.offset_in_model {
                0.0
            } else {
                self.rescale.offset() as f64
            };
            match self.sense {
                model::Sense::Minimize => (rb + off_f) / sigma_f,
                model::Sense::Maximize => (rb - off_f) / sigma_f,
            }
        });
        let levels = raw
            .levels()
            .iter()
            .map(|lvl| solve::LevelOutcome {
                level: lvl.level,
                status: if ray_overflowed
                    && matches!(
                        lvl.status,
                        solve::Status::Unbounded | solve::Status::InfeasibleOrUnbounded
                    ) {
                    solve::Status::Unknown
                } else {
                    lvl.status
                },
                objective: lvl.objective.as_ref().map(rescale_val),
                bound: lvl.bound.as_ref().map(rescale_val),
            })
            .collect();

        solve::Outcome::from_parts(solve::OutcomeParts {
            status,
            stop_reason: raw.stop_reason(),
            objective,
            bound,
            root_bound,
            solution,
            ray,
            levels,
            stats: raw.stats(),
            certificate: raw.certificate().cloned(),
        })
    }

    fn rescale_ray(&self, ray: &solve::Ray) -> Option<solve::Ray> {
        if self.rescale.columns().is_empty() {
            return Some(ray.clone());
        }
        let scales: BTreeMap<usize, &BigInt> = self
            .rescale
            .columns()
            .iter()
            .map(|(col, scale)| (*col, scale))
            .collect();
        let unscaled: Vec<(model::Var, BigRational)> = ray
            .iter()
            .map(|(var, val)| {
                let r = match scales.get(&var.index()) {
                    Some(scale) => BigRational::new(BigInt::from(val), (*scale).clone()),
                    None => BigRational::from_integer(BigInt::from(val)),
                };
                (var, r)
            })
            .collect();
        let common_den = exact_rational::Rational::common_denom(unscaled.iter().map(|(_, r)| r));
        let scaled_ints: Vec<(model::Var, BigInt)> = unscaled
            .into_iter()
            .map(|(var, r)| (var, exact_rational::Rational::scale_to(&r, &common_den)))
            .collect();
        let divisor = scaled_ints.iter().fold(BigInt::zero(), |acc, (_, v)| {
            if acc.is_one() {
                acc
            } else {
                exact_rational::Rational::gcd(acc, v.abs())
            }
        });
        let entries: Vec<(model::Var, i128)> = scaled_ints
            .into_iter()
            .map(|(var, v)| {
                let red = if divisor.is_zero() || divisor.is_one() {
                    v
                } else {
                    v / &divisor
                };
                Some((var, red.to_i128()?))
            })
            .collect::<Option<Vec<_>>>()?;

        Some(solve::Ray::new(ray.level(), entries))
    }
}

/// Parses an MPS model from text and lowers it with exact rational scaling into a [`LoadedMps`].
pub fn load_str(text: &str) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::parse(text).map_err(|err| MpsError::Parse {
        message: err.to_string(),
    })?;

    lower_parsed(&parsed)
}

/// Reads and parses a plain `.mps` or gzip-compressed `.mps.gz` file from `path` into a
/// [`LoadedMps`].
pub fn load_file(path: impl AsRef<Path>) -> Result<LoadedMps, MpsError> {
    let parsed = format_mps::Mps::read(path.as_ref()).map_err(|err| MpsError::Parse {
        message: err.to_string(),
    })?;

    lower_parsed(&parsed)
}

fn lower_parsed(parsed: &format_mps::Mps) -> Result<LoadedMps, MpsError> {
    let lowered =
        scaled::Scaled::of(parsed, entry::Integrality::Kept).map_err(|err| match err {
            entry::Error::Format(e) => MpsError::Parse {
                message: e.to_string(),
            },
            entry::Error::Unrepresentable(e) => MpsError::Unrepresentable {
                message: e.to_string(),
            },
            entry::Error::ScalingInvariant => MpsError::Unrepresentable {
                message: "internal scaling invariant violation".to_owned(),
            },
        })?;

    let sense = match parsed.sense() {
        format_mps::Sense::Minimise => model::Sense::Minimize,
        format_mps::Sense::Maximise => model::Sense::Maximize,
    };
    let inst = lowered.instance();
    let var_names: Vec<String> = inst.columns.iter().map(|c| c.name.clone()).collect();
    let by_name: BTreeMap<String, model::Var> = var_names
        .iter()
        .enumerate()
        .filter_map(|(slot, name)| {
            u32::try_from(slot)
                .ok()
                .map(|s| (name.clone(), model::Var::from_slot(s)))
        })
        .collect();

    if lowered.emptied().is_some() {
        return Ok(LoadedMps {
            name: inst.name.clone(),
            sense,
            var_names,
            by_name,
            rescale: lowered.rescale().clone(),
            offset_in_model: false,
            state: LoadedState::TriviallyInfeasible,
        });
    }

    let mut b = model::Builder::new();
    let mut vars = Vec::with_capacity(inst.columns.len());
    for (col, &(lo_side, hi_side)) in inst.columns.iter().zip(lowered.sides()) {
        let bounds = model::Bounds::new(lo_side.finite(), hi_side.finite())
            .map_err(model::BuildError::from)?;
        let kind = match col.kind {
            instance::Kind::Integer => model::VarKind::Integer,
            instance::Kind::Continuous => model::VarKind::Continuous,
        };
        let var = match b.add_named_var(col.name.clone(), bounds, kind) {
            Ok(v) => v,
            Err(model::BuildError::InvalidName { .. }) => b.add_var(bounds, kind)?,
            Err(e) => return Err(MpsError::Build(e)),
        };
        vars.push(var);
    }

    for row in &inst.rows {
        let range = match row.range {
            instance::Range::Equal(v) => model::Range::equal(v),
            instance::Range::AtLeast(v) => model::Range::at_least(v),
            instance::Range::AtMost(v) => model::Range::at_most(v),
            instance::Range::Between { lower, upper } => {
                model::Range::between(lower, upper).map_err(model::BuildError::from)?
            }
        };
        let terms = row
            .terms
            .iter()
            .filter_map(|t| vars.get(t.column as usize).map(|&var| (var, t.value)));
        b.add_row(terms, range)?;
    }

    let mut obj_terms = Vec::new();
    for t in inst
        .objectives
        .first()
        .map_or(&[][..], |o| o.terms.as_slice())
    {
        let Some(&var) = vars.get(t.column as usize) else {
            return Err(MpsError::Unrepresentable {
                message: format!("objective references out-of-range column {}", t.column),
            });
        };
        let coeff = match sense {
            model::Sense::Minimize => t.value,
            model::Sense::Maximize => {
                t.value
                    .checked_neg()
                    .ok_or_else(|| MpsError::Unrepresentable {
                        message: "objective coefficient negation overflowed i64".to_owned(),
                    })?
            }
        };
        obj_terms.push((var, coeff));
    }

    let oriented_offset = match sense {
        model::Sense::Minimize => lowered.rescale().offset(),
        model::Sense::Maximize => -lowered.rescale().offset(),
    };
    let (model_offset, offset_in_model) = match i64::try_from(oriented_offset) {
        Ok(off) => (off, true),
        Err(_) => (0, false),
    };
    b.set_objective_with_offset(sense, obj_terms, model_offset)?;

    let state = match b.build() {
        Ok(mdl) => LoadedState::Ready(mdl),
        Err(model::BuildError::UnreachableRow) => LoadedState::TriviallyInfeasible,
        Err(err) => return Err(MpsError::Build(err)),
    };

    Ok(LoadedMps {
        name: inst.name.clone(),
        sense,
        var_names,
        by_name,
        rescale: lowered.rescale().clone(),
        offset_in_model,
        state,
    })
}

fn infeasible_outcome() -> solve::Outcome {
    solve::Outcome::from_parts(solve::OutcomeParts {
        status: solve::Status::Infeasible,
        stop_reason: solve::StopReason::Completed,
        objective: None,
        bound: None,
        root_bound: None,
        solution: None,
        ray: None,
        levels: vec![solve::LevelOutcome {
            level: model::LevelId::from_slot(0),
            status: solve::Status::Infeasible,
            objective: None,
            bound: None,
        }],
        stats: solve::Stats::default(),
        certificate: None,
    })
}
