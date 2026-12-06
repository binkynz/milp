//! Methods on handle, configuration, verdict, and certificate types in [`solver`].

use std::sync::atomic::AtomicBool;

use milp_core::{clock, scale};
use milp_exact::number;
use milp_simplex::engine::settings as simplex_settings;

use crate::solver;
use crate::solver::{polish, verify};

impl solver::Var {
    /// Creates a variable handle from a zero-based slot index.
    #[must_use]
    pub const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based variable index as `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }

    /// Returns the raw zero-based `u32` slot index.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.0
    }
}

impl solver::Row {
    /// Creates a row handle from a zero-based slot index.
    #[must_use]
    pub const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based constraint row index as `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }

    /// Returns the raw zero-based `u32` slot index.
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.0
    }
}

impl solver::PivotLimit {
    /// Minimum pivot limit (`0`).
    pub const MIN: u32 = 0;
    /// Maximum pivot limit (`u32::MAX`).
    pub const MAX: u32 = u32::MAX;
    /// Default Netlib-scale pivot limit (`1_000_000`).
    pub const DEFAULT: Self = Self(1_000_000);

    /// Wraps a raw `u32` pivot limit.
    #[must_use]
    pub const fn new(pivots: u32) -> Self {
        Self(pivots)
    }

    /// Returns the raw `u32` pivot cap.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for solver::PivotLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl solver::LpOptions {
    /// Default row threshold above which amortised refactorization triggers activate.
    pub const DEFAULT_AMORTISED_ROWS: usize = 10_000;

    /// Returns default [`solver::LpOptions`] (`Equilibrated`, `PolishMode::Auto`, `PresolveMode::Auto`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scaling: solver::ScalingMode::Equilibrated,
            polish: solver::PolishMode::Auto,
            presolve: solver::PresolveMode::Auto,
            pivot_limit: None,
            refactor_amortised_rows: Self::DEFAULT_AMORTISED_ROWS,
        }
    }

    /// Returns a copy with `scaling` updated.
    #[must_use]
    pub const fn with_scaling(mut self, scaling: solver::ScalingMode) -> Self {
        self.scaling = scaling;
        self
    }

    /// Returns a copy with `polish` updated.
    #[must_use]
    pub const fn with_polish(mut self, polish: solver::PolishMode) -> Self {
        self.polish = polish;
        self
    }

    /// Returns a copy with `presolve` updated.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: solver::PresolveMode) -> Self {
        self.presolve = presolve;
        self
    }

    /// Returns a copy with `pivot_limit` updated.
    #[must_use]
    pub const fn with_pivot_limit(mut self, pivot_limit: Option<solver::PivotLimit>) -> Self {
        self.pivot_limit = pivot_limit;
        self
    }
}

impl Default for solver::LpOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl solver::FarkasProof {
    /// Returns the non-zero `(solver::Row, number::Rational)` dual multipliers forming the Farkas ray.
    #[must_use]
    pub fn multipliers(&self) -> &[(solver::Row, number::Rational)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin proved by
    /// [`solver::FarkasProof::multipliers`].
    #[must_use]
    pub const fn margin(&self) -> &number::Rational {
        &self.margin
    }
}

impl solver::Ray {
    /// Returns the non-zero ray component for `var`, or `None` if `var` has zero step.
    #[must_use]
    pub fn get(&self, var: solver::Var) -> Option<&number::Rational> {
        self.entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|at| self.entries.get(at))
            .map(|(_, entry)| entry)
    }

    /// Iterates over all non-zero `(solver::Var, &number::Rational)` ray components in canonical order.
    pub fn iter(&self) -> impl Iterator<Item = (solver::Var, &number::Rational)> + '_ {
        self.entries.iter().map(|(var, entry)| (*var, entry))
    }
}

impl solver::LpOutcome {
    pub(crate) fn simple(verdict: solver::LpVerdict, pivots: u64) -> Self {
        Self {
            verdict,
            exact: solver::ExactOutcome::default(),
            scaled: solver::ScaledOutcome::default(),
            proof: solver::FeasibilityProof::default(),
            pivots,
        }
    }

    /// Returns the terminal [`solver::LpVerdict`].
    #[must_use]
    pub const fn verdict(&self) -> solver::LpVerdict {
        self.verdict
    }

    /// Returns the exact unscaled objective value in original sense, if verified.
    #[must_use]
    pub const fn objective(&self) -> Option<&number::Rational> {
        self.exact.objective.as_ref()
    }

    /// Returns the exact unscaled dual bound in original sense, if verified.
    #[must_use]
    pub const fn bound(&self) -> Option<&number::Rational> {
        self.exact.bound.as_ref()
    }

    /// Returns the exact unscaled primal value of `var`, if available.
    #[must_use]
    pub fn primal(&self, var: solver::Var) -> Option<&number::Rational> {
        self.exact.primals.as_ref()?.get(var.index())
    }

    /// Returns the dense slice of exact unscaled primal values, if available.
    #[must_use]
    pub fn primals_slice(&self) -> Option<&[number::Rational]> {
        self.exact.primals.as_deref()
    }

    /// Iterates over `(solver::Var, &number::Rational)` exact unscaled primal values in variable order.
    pub fn primals(&self) -> Option<impl Iterator<Item = (solver::Var, &number::Rational)> + '_> {
        self.exact.primals.as_ref().map(|vals| {
            vals.iter().enumerate().filter_map(|(slot, val)| {
                u32::try_from(slot)
                    .ok()
                    .map(|s| (solver::Var::from_slot(s), val))
            })
        })
    }

    /// Returns the exact dual multiplier of `row`, if available.
    #[must_use]
    pub fn dual(&self, row: solver::Row) -> Option<&number::Rational> {
        self.exact.duals.as_ref()?.get(row.index())
    }

    /// Iterates over `(solver::Row, &number::Rational)` exact dual multipliers in row order.
    pub fn duals(&self) -> Option<impl Iterator<Item = (solver::Row, &number::Rational)> + '_> {
        self.exact.duals.as_ref().map(|vals| {
            vals.iter().enumerate().filter_map(|(slot, val)| {
                u32::try_from(slot)
                    .ok()
                    .map(|s| (solver::Row::from_slot(s), val))
            })
        })
    }

    /// Returns the exact reduced cost of `var`, if available.
    #[must_use]
    pub fn reduced_cost(&self, var: solver::Var) -> Option<&number::Rational> {
        self.exact.reduced_costs.as_ref()?.get(var.index())
    }

    /// Iterates over `(solver::Var, &number::Rational)` exact reduced costs in variable order.
    pub fn reduced_costs(
        &self,
    ) -> Option<impl Iterator<Item = (solver::Var, &number::Rational)> + '_> {
        self.exact.reduced_costs.as_ref().map(|vals| {
            vals.iter().enumerate().filter_map(|(slot, val)| {
                u32::try_from(slot)
                    .ok()
                    .map(|s| (solver::Var::from_slot(s), val))
            })
        })
    }

    /// Returns the exact minimized objective value in scaled coordinates, if verified.
    #[must_use]
    pub const fn scaled_objective(&self) -> Option<&number::Rational> {
        self.scaled.objective.as_ref()
    }

    /// Returns the exact minimized dual bound in scaled coordinates, if verified.
    #[must_use]
    pub const fn scaled_bound(&self) -> Option<&number::Rational> {
        self.scaled.bound.as_ref()
    }

    /// Returns the exact primal vector in scaled coordinates (including any auxiliary columns), if
    /// available.
    #[must_use]
    pub fn scaled_primals(&self) -> Option<&[number::Rational]> {
        self.scaled.primals.as_deref()
    }

    /// Returns the exact [`solver::FarkasProof`] when [`solver::LpOutcome::verdict`] is
    /// [`solver::LpVerdict::Infeasible`].
    #[must_use]
    pub const fn farkas(&self) -> Option<&solver::FarkasProof> {
        self.proof.farkas.as_ref()
    }

    /// Returns the exact recession [`solver::Ray`] when unbounded or infeasible-or-unbounded.
    #[must_use]
    pub const fn ray(&self) -> Option<&solver::Ray> {
        self.proof.ray.as_ref()
    }

    /// Returns total dual simplex pivots performed during this solve call.
    #[must_use]
    pub const fn pivots(&self) -> u64 {
        self.pivots
    }
}

pub(crate) struct ActiveModel<'a> {
    pub(crate) active_cols: &'a [verify::ActiveCol],
    pub(crate) row_views: &'a [verify::RowView<'a>],
    pub(crate) col_count: usize,
    pub(crate) costs_min: Option<&'a [i64]>,
}

pub(crate) struct RayCandidate<'a> {
    pub(crate) rescale: Option<&'a scale::Rescale>,
    pub(crate) ray: Vec<(u32, i128)>,
    pub(crate) primals: Option<Vec<number::Rational>>,
    pub(crate) pivots: u64,
}

pub(crate) struct RayOutcomeInput<'a> {
    pub(crate) model: ActiveModel<'a>,
    pub(crate) eng_settings: simplex_settings::Settings,
    pub(crate) candidate: RayCandidate<'a>,
}

pub(crate) fn resolve_ray_outcome(
    input: RayOutcomeInput<'_>,
    clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> Result<solver::LpOutcome, solver::LpError> {
    let RayOutcomeInput {
        model:
            ActiveModel {
                active_cols,
                row_views,
                col_count,
                costs_min,
            },
        eng_settings,
        candidate:
            RayCandidate {
                rescale,
                ray,
                primals,
                pivots,
            },
    } = input;
    let (resolved_primals, total_pivots) = match primals {
        Some(p) => (Some(p), pivots),
        None => {
            if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
                return Ok(solver::LpOutcome::simple(
                    solver::LpVerdict::Cancelled,
                    pivots,
                ));
            }
            let zero = polish::check_zero_objective_feasibility(
                active_cols,
                row_views,
                eng_settings,
                clock,
                cancel,
            );
            let total = pivots.saturating_add(zero.pivots);
            match zero.check {
                polish::ZeroObjCheck::Feasible(p) => (Some(p), total),
                polish::ZeroObjCheck::Infeasible(farkas) => {
                    return Ok(solver::LpOutcome {
                        proof: solver::FeasibilityProof {
                            farkas: Some(farkas),
                            ray: None,
                        },
                        ..solver::LpOutcome::simple(solver::LpVerdict::Infeasible, total)
                    });
                }
                polish::ZeroObjCheck::Cancelled => {
                    return Ok(solver::LpOutcome::simple(
                        solver::LpVerdict::Cancelled,
                        total,
                    ));
                }
                polish::ZeroObjCheck::Unknown => (None, total),
            }
        }
    };

    let ray_entries = match rescale {
        Some(scale_map) => {
            let mut dense = vec![number::Rational::zero(); col_count];
            for (slot, val) in ray {
                if let Some(dst) = usize::try_from(slot).ok().and_then(|i| dense.get_mut(i)) {
                    *dst = number::Rational::from(val);
                }
            }
            scale_map
                .unscale_ray(&dense)?
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_zero())
                .filter_map(|(i, v)| {
                    u32::try_from(i)
                        .ok()
                        .map(|s| (solver::Var::from_slot(s), v))
                })
                .collect()
        }
        None => ray
            .into_iter()
            .map(|(slot, val)| (solver::Var::from_slot(slot), number::Rational::from(val)))
            .collect(),
    };

    let (unscaled_primals, objective, scaled_objective) = match (rescale, &resolved_primals) {
        (Some(scale_map), Some(sp)) => {
            let (obj, s_obj) = if let Some(costs) = costs_min {
                let mut acc = number::Rational::zero();
                for (&c, x) in costs.iter().zip(sp) {
                    if c != 0 && !x.is_zero() {
                        acc = acc + x * number::Rational::from(c);
                    }
                }
                let unscaled = if scale_map.objectives().is_empty() {
                    acc.clone()
                } else {
                    scale_map.unscale_objective(0, &acc)?
                };
                (Some(unscaled), Some(acc))
            } else {
                (None, None)
            };
            (Some(scale_map.unscale_primal(sp)?), obj, s_obj)
        }
        (None, Some(sp)) => (Some(sp.clone()), None, None),
        (_, None) => (None, None, None),
    };
    let verdict = if unscaled_primals.is_some() {
        solver::LpVerdict::Unbounded
    } else {
        solver::LpVerdict::InfeasibleOrUnbounded
    };

    Ok(solver::LpOutcome {
        verdict,
        exact: solver::ExactOutcome {
            objective,
            bound: None,
            primals: unscaled_primals,
            duals: None,
            reduced_costs: None,
        },
        scaled: solver::ScaledOutcome {
            objective: scaled_objective,
            bound: None,
            primals: resolved_primals,
        },
        proof: solver::FeasibilityProof {
            farkas: None,
            ray: Some(solver::Ray {
                entries: ray_entries,
            }),
        },
        pivots: total_pivots,
    })
}
