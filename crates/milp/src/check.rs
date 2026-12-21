//! Independent exact rational feasibility, integrality, objective, and recession ray verifier.
//!
//! Verifies candidate solutions and solve [`outcome::Outcome`]s directly against [`model::BuiltModel`]
#![cfg_attr(feature = "mps", doc = "(and optionally [`crate::mps::LoadedMps`])")]
//! using exact rational arithmetic with zero floating-point tolerance.

use std::fmt;

use num_traits::Zero as _;
use thiserror::Error;

use milp_core::{check as core_check, problem, proof};
use milp_exact::number;

#[cfg(feature = "mps")]
use crate::mps;
use crate::{exact, model, outcome};

/// Whether integer-variable integrality is enforced during verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CheckMode {
    /// Enforce all bounds, rows, indicators, cardinalities, and integrality constraints (default).
    #[default]
    Integral,
    /// Check LP relaxation feasibility only (ignore integer-variable integrality).
    Relaxed,
}

impl CheckMode {
    const fn to_core(self) -> core_check::CheckMode {
        match self {
            Self::Integral => core_check::CheckMode::Integral,
            Self::Relaxed => core_check::CheckMode::Relaxed,
        }
    }
}

/// Variable bound mismatch detail.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnMismatch {
    /// Zero-based variable index.
    pub column: usize,
    /// Optional or default variable label.
    pub name: String,
    /// Candidate value.
    pub value: exact::Rational,
    /// Violated bound limit.
    pub bound: exact::Rational,
}

impl fmt::Display for ColumnMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "variable {} ({}) value {} violated bound {}",
            self.column, self.name, self.value, self.bound
        )
    }
}

/// Integrality mismatch detail on a discrete variable.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegralityMismatch {
    /// Zero-based variable index.
    pub column: usize,
    /// Variable label.
    pub name: String,
    /// Non-integral candidate value.
    pub value: exact::Rational,
}

impl fmt::Display for IntegralityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "variable {} ({}) value {} is not integral",
            self.column, self.name, self.value
        )
    }
}

/// Linear constraint activity mismatch detail.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMismatch {
    /// Zero-based constraint index.
    pub row: usize,
    /// Constraint label.
    pub name: String,
    /// Exact row activity `a^T x`.
    pub activity: exact::Rational,
    /// Violated activity limit.
    pub bound: exact::Rational,
}

impl fmt::Display for RowMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "constraint {} ({}) activity {} violated bound {}",
            self.row, self.name, self.activity, self.bound
        )
    }
}

/// Exact verification failure reported by `check_*` functions.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Violation {
    /// Vector length did not match model variable count.
    #[error("point length {actual} does not match model variable count {expected}")]
    LengthMismatch {
        /// Expected variable count.
        expected: usize,
        /// Provided point length.
        actual: usize,
    },
    /// Variable violated its lower bound.
    #[error("lower bound violated: {0}")]
    ColumnLower(Box<ColumnMismatch>),
    /// Variable violated its upper bound.
    #[error("upper bound violated: {0}")]
    ColumnUpper(Box<ColumnMismatch>),
    /// Discrete variable was assigned a fractional value in [`CheckMode::Integral`].
    #[error("integrality violated: {0}")]
    Integrality(Box<IntegralityMismatch>),
    /// Row violated its lower bound.
    #[error("row lower bound violated: {0}")]
    RowLower(Box<RowMismatch>),
    /// Row violated its upper bound.
    #[error("row upper bound violated: {0}")]
    RowUpper(Box<RowMismatch>),
    /// Native indicator implication did not hold.
    #[error("indicator constraint {constraint} payload violated while active")]
    IndicatorViolated {
        /// Zero-based constraint index.
        constraint: usize,
    },
    /// Native cardinality constraint failed.
    #[error("cardinality constraint {constraint} sum {sum} vs rhs {rhs}")]
    CardinalityViolated {
        /// Zero-based constraint index.
        constraint: usize,
        /// Exact active member count.
        sum: u64,
        /// Required rhs.
        rhs: u32,
    },
    /// Evaluated objective values differed from those claimed by [`outcome::Outcome`].
    #[error("reported objective at level {level} was {reported}, expected {computed}")]
    ObjectiveMismatch {
        /// Level index.
        level: usize,
        /// Claimed objective.
        reported: exact::Rational,
        /// Independently computed objective.
        computed: exact::Rational,
    },
    /// Exact recession ray verification failed.
    #[error("recession ray failed exact verification: {detail}")]
    InvalidRay {
        /// Reason ray verification failed.
        detail: String,
    },
    /// Verification could not proceed due to missing witness or unsupported structural index.
    #[error("verification error: {detail}")]
    InvalidInput {
        /// Detail.
        detail: String,
    },
}

/// Verified objective vector and check mode produced by [`check_model`] or [`check_point`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckReport {
    /// Mode used during verification.
    pub mode: CheckMode,
    /// Exact evaluated objective values in priority order (in original model units and sense).
    pub objectives: Vec<exact::Rational>,
}

/// Independently verifies `solution` against `built` in exact rational arithmetic using
/// [`CheckMode::Integral`].
pub fn check_model(
    built: &model::BuiltModel,
    solution: &outcome::Solution,
) -> Result<CheckReport, Violation> {
    check_point(built, solution.values(), CheckMode::Integral)
}

/// Independently verifies raw rational coordinates `point` against `built` under `mode`.
pub fn check_point(
    built: &model::BuiltModel,
    point: &[exact::Rational],
    mode: CheckMode,
) -> Result<CheckReport, Violation> {
    let raw_point: Vec<number::Rational> = point
        .iter()
        .cloned()
        .map(exact::Rational::into_number)
        .collect();
    let vals = core_check::check_problem_original(built.core_problem(), &raw_point, mode.to_core())
        .map_err(map_core_violation)?;
    let objectives = vals.into_iter().map(exact::Rational::from_number).collect();

    Ok(CheckReport { mode, objectives })
}

/// Independently verifies an exact integer recession `ray` (and optional `base` primal point)
/// against `built`.
pub fn check_ray(
    built: &model::BuiltModel,
    base: Option<&outcome::Solution>,
    ray: &outcome::Ray,
) -> Result<(), Violation> {
    check_ray_with_held_levels(built, base, ray, proof::HeldLevels::AllEarlier)
}

fn check_ray_with_held_levels(
    built: &model::BuiltModel,
    base: Option<&outcome::Solution>,
    ray: &outcome::Ray,
    held_levels: proof::HeldLevels<'_>,
) -> Result<(), Violation> {
    let prob = built.core_problem();
    let num_vars = built.num_vars();
    let lvl = ray.level().to_core();

    let scaled_entries: Vec<(problem::column::Id, i128)> = match prob.rescale() {
        Some(rs) => {
            for &(var, step) in ray.entries() {
                if var.index() >= num_vars && step != 0 {
                    return Err(Violation::InvalidRay {
                        detail: format!(
                            "ray entry references out-of-range variable index {} (model has {num_vars})",
                            var.index()
                        ),
                    });
                }
            }
            let mut scaled_rats = Vec::with_capacity(num_vars);
            for slot in 0..num_vars {
                let var = u32::try_from(slot)
                    .map(model::Var::from_slot)
                    .map_err(|_| Violation::InvalidInput {
                        detail: String::from("column index overflowed u32"),
                    })?;
                let step = ray.step(var);
                let col_scale =
                    rs.column_scales()
                        .get(slot)
                        .ok_or_else(|| Violation::InvalidInput {
                            detail: String::from("missing column scale during ray check"),
                        })?;
                scaled_rats.push((number::Rational::from(step) * col_scale).into_big_rational());
            }
            let lcm = milp_exact::rational::Rational::common_denom(scaled_rats.iter());
            let mut entries = Vec::new();
            for (slot, rat) in scaled_rats.into_iter().enumerate() {
                let scaled_big: num_bigint::BigInt =
                    milp_exact::rational::Rational::scale_to(&rat, &lcm);
                if !scaled_big.is_zero() {
                    let s128 = i128::try_from(&scaled_big).map_err(|_| Violation::InvalidRay {
                        detail: String::from("scaled ray entry overflowed i128"),
                    })?;
                    let col = u32::try_from(slot)
                        .map(problem::column::Id::new)
                        .map_err(|_| Violation::InvalidInput {
                            detail: String::from("column index overflowed u32"),
                        })?;
                    entries.push((col, s128));
                }
            }
            entries
        }
        None => ray
            .entries()
            .iter()
            .filter(|(_, s)| *s != 0)
            .map(|&(v, s)| (v.to_column(), s))
            .collect(),
    };

    let core_ray = proof::Ray::new(scaled_entries);
    if let Some(sol) = base {
        let _ = check_point(built, sol.values(), CheckMode::Integral)?;
        let raw_rats: Vec<number::Rational> = sol
            .values()
            .iter()
            .cloned()
            .map(exact::Rational::into_number)
            .collect();
        let scaled_base = match prob.rescale() {
            Some(rs) => {
                let mut scaled =
                    rs.scale_primal(&raw_rats)
                        .map_err(|_| Violation::InvalidInput {
                            detail: String::from(
                                "base point failed problem rescaling during ray check",
                            ),
                        })?;
                if prob.columns().len() > scaled.len() {
                    scaled.resize(prob.columns().len(), number::Rational::zero());
                }
                scaled
            }
            None => raw_rats,
        };
        core_ray
            .check_at_rationals_with_held_levels(
                prob,
                &scaled_base,
                proof::RayCheck {
                    level: lvl,
                    effects: &[],
                    families: &[],
                    held_levels,
                },
            )
            .map_err(|e| Violation::InvalidRay {
                detail: format!("{e:?}"),
            })?;
        return Ok(());
    }

    core_ray
        .check_with_held_levels(prob, lvl, &[], &[], held_levels)
        .map_err(|e| Violation::InvalidRay {
            detail: format!("{e:?}"),
        })?;

    Ok(())
}

/// Independently verifies every primal claim, objective vector, and recession ray in `out`
/// against `built`.
pub fn check_outcome(built: &model::BuiltModel, out: &outcome::Outcome) -> Result<(), Violation> {
    match out {
        outcome::Outcome::Optimal(opt) => {
            let report = check_model(built, opt.solution())?;
            verify_objectives(opt.objectives(), &report.objectives)
        }
        outcome::Outcome::Feasible(feas) => {
            let report = check_model(built, feas.solution())?;
            verify_objectives(feas.objectives(), &report.objectives)
        }
        outcome::Outcome::Unbounded(unb) => {
            if let Some(base) = unb.base_solution() {
                let _ = check_model(built, base)?;
            }
            if let Some(ray) = unb.ray() {
                let target_lvl = ray.level().to_core();
                let enforced_holds = enforced_hold_levels(unb.levels(), target_lvl);
                let held_levels = if unb.levels().is_empty() {
                    proof::HeldLevels::AllEarlier
                } else {
                    proof::HeldLevels::Only(&enforced_holds)
                };
                check_ray_with_held_levels(built, unb.base_solution(), ray, held_levels)?;
            }
            Ok(())
        }
        outcome::Outcome::Infeasible(_) | outcome::Outcome::Unknown(_) => Ok(()),
    }
}

/// Independently checks an unscaled MPS solve outcome directly against original MPS declarations.
#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub fn check_mps(loaded: &mps::LoadedMps, out: &outcome::Outcome) -> Result<(), Violation> {
    if let Some(built) = loaded.model() {
        check_outcome(built, out)?;
    }
    if let (Some(sol), Some(claimed_obj)) = (out.solution(), out.objective()) {
        let raw_mdl = match loaded.raw_model() {
            Ok(raw_mdl) => raw_mdl,
            Err(mps::RawModelError::UnsupportedSection) => return Ok(()),
            Err(mps::RawModelError::Lowering(e)) => {
                return Err(Violation::InvalidInput {
                    detail: e.to_string(),
                });
            }
        };
        let raw_pt: Vec<number::Rational> = sol
            .values()
            .iter()
            .cloned()
            .map(exact::Rational::into_number)
            .collect();
        let vals = core_check::check_raw(raw_mdl, &raw_pt, core_check::CheckMode::Integral)
            .map_err(map_core_violation)?;
        if let Some(computed) = vals.first().cloned().map(exact::Rational::from_number)
            && &computed != claimed_obj
        {
            return Err(Violation::ObjectiveMismatch {
                level: 0,
                reported: claimed_obj.clone(),
                computed,
            });
        }
    }

    Ok(())
}

fn enforced_hold_levels(
    levels: &[outcome::LevelOutcome],
    target_lvl: problem::objective::LevelId,
) -> Vec<problem::objective::LevelId> {
    levels
        .iter()
        .filter(|info| {
            info.level.to_core() < target_lvl
                && matches!(info.hold, outcome::LevelHold::Enforced(_))
        })
        .map(|info| info.level.to_core())
        .collect()
}

fn verify_objectives(
    reported: &[exact::Rational],
    computed: &[exact::Rational],
) -> Result<(), Violation> {
    if reported.len() != computed.len() {
        return Err(Violation::InvalidInput {
            detail: format!(
                "reported objective count {} does not match model objective level count {}",
                reported.len(),
                computed.len()
            ),
        });
    }
    for (idx, (rep, comp)) in reported.iter().zip(computed.iter()).enumerate() {
        if rep != comp {
            return Err(Violation::ObjectiveMismatch {
                level: idx,
                reported: rep.clone(),
                computed: comp.clone(),
            });
        }
    }

    Ok(())
}

fn map_core_violation(v: core_check::Violation) -> Violation {
    match v {
        core_check::Violation::LengthMismatch { expected, actual } => {
            Violation::LengthMismatch { expected, actual }
        }
        core_check::Violation::ColumnLower(c) => Violation::ColumnLower(Box::new(ColumnMismatch {
            column: c.column,
            name: c.name,
            value: exact::Rational::from_number(c.value),
            bound: exact::Rational::from_number(c.bound),
        })),
        core_check::Violation::ColumnUpper(c) => Violation::ColumnUpper(Box::new(ColumnMismatch {
            column: c.column,
            name: c.name,
            value: exact::Rational::from_number(c.value),
            bound: exact::Rational::from_number(c.bound),
        })),
        core_check::Violation::Integrality(i) => {
            Violation::Integrality(Box::new(IntegralityMismatch {
                column: i.column,
                name: i.name,
                value: exact::Rational::from_number(i.value),
            }))
        }
        core_check::Violation::RowLower(r) => Violation::RowLower(Box::new(RowMismatch {
            row: r.row,
            name: r.name,
            activity: exact::Rational::from_number(r.activity),
            bound: exact::Rational::from_number(r.bound),
        })),
        core_check::Violation::RowUpper(r) => Violation::RowUpper(Box::new(RowMismatch {
            row: r.row,
            name: r.name,
            activity: exact::Rational::from_number(r.activity),
            bound: exact::Rational::from_number(r.bound),
        })),
        core_check::Violation::Indicator(ind) => Violation::IndicatorViolated {
            constraint: ind.constraint,
        },
        core_check::Violation::Cardinality(card) => Violation::CardinalityViolated {
            constraint: card.constraint,
            sum: card
                .active_count
                .as_i128()
                .and_then(|v| u64::try_from(v).ok())
                .unwrap_or(u64::MAX),
            rhs: card.rhs,
        },
        other => Violation::InvalidInput {
            detail: other.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::{check, exact, model, options, outcome};

    #[test]
    fn check_model_and_outcome_verify_exact_solution() {
        let mut m = model::Model::new();
        let x = m.int_var(0..=5).expect("x");
        let y = m.real_var(0.0..=5.0).expect("y");
        m.constrain((2 * x + y).le(7)).expect("c1");
        m.maximize(3 * x + 2 * y).expect("obj");
        let built = m.build().expect("builds");

        let out = built.solve(&options::Options::default()).expect("solves");
        assert!(matches!(out, outcome::Outcome::Optimal(_)));
        check::check_outcome(&built, &out).expect("outcome checks");

        let bad = outcome::Solution::new(vec![
            exact::Rational::from_i64(4),
            exact::Rational::from_i64(0),
        ]);
        assert!(check::check_model(&built, &bad).is_err());
    }

    #[test]
    fn check_ray_rejects_inactive_only_if_and_iff_rays_at_base_solution() {
        for use_iff in [false, true] {
            let mut m = model::Model::new();
            let u1 = m.bin_var().expect("u1");
            let u2 = m.bin_var().expect("u2");
            let x = m.int_var(0..).expect("x");
            m.constrain((u1 + u2).le(1)).expect("mutex");
            if use_iff {
                m.constrain(u1.is_one().iff(x.ge(10))).expect("c1");
                m.constrain(u2.is_one().iff(x.ge(10))).expect("c2");
            } else {
                m.constrain(u1.is_one().only_if(x.ge(10))).expect("c1");
                m.constrain(u2.is_one().only_if(x.ge(10))).expect("c2");
            }
            m.minimize(-x).expect("obj");
            let built = m.build().expect("builds");

            let fake_ray = outcome::Ray::new(model::LevelId::from_slot(0), vec![(x, 1)]);
            let base_zero = outcome::Solution::new(vec![
                exact::Rational::ZERO,
                exact::Rational::ZERO,
                exact::Rational::ZERO,
            ]);
            assert!(check::check_ray(&built, Some(&base_zero), &fake_ray).is_err());
        }
    }

    #[test]
    fn check_ray_rejects_rescaled_fractional_base_point_on_unfixed_only_if() {
        let half = exact::Rational::from_i64(1)
            .checked_div(&exact::Rational::from_i64(2))
            .expect("1/2");
        let one = exact::Rational::from_i64(1);
        let mut m = model::Model::new();
        let w = m.real_var(half.clone()..=one).expect("w");
        let x = m.int_var(0..).expect("x");
        let y = m.bin_var().expect("y");
        m.constrain(y.is_one().implies(x.le(0))).expect("if");
        m.constrain(y.is_one().only_if((x + 2 * w).ge(5)))
            .expect("only_if");
        m.minimize(-x).expect("obj");
        let built = m.build().expect("builds");
        assert!(built.core_problem().rescale().is_some());

        let base = outcome::Solution::new(vec![half, exact::Rational::ZERO, exact::Rational::ZERO]);
        let invalid_ray = outcome::Ray::new(model::LevelId::from_slot(0), vec![(x, 1)]);
        assert!(check::check_ray(&built, Some(&base), &invalid_ray).is_err());

        let out = built.solve(&options::Options::default()).expect("solves");
        assert!(out.is_optimal(), "expected Optimal(-3), got {out:?}");
        assert_eq!(out.objective(), Some(&exact::Rational::from_i64(-3)));
        check::check_outcome(&built, &out).expect("outcome checks");
    }

    #[test]
    fn check_ray_rejects_out_of_range_nonzero_entry_on_rescaled_model() {
        let half = exact::Rational::from_i64(1)
            .checked_div(&exact::Rational::from_i64(2))
            .expect("1/2");
        let mut m = model::Model::new();
        let x = m.real_var(half..).expect("x");
        m.minimize(-x).expect("obj");
        let built = m.build().expect("builds");
        assert!(built.core_problem().rescale().is_some());

        let oob_var = model::Var::from_slot(10);
        let ray = outcome::Ray::new(model::LevelId::from_slot(0), vec![(x, 1), (oob_var, 1)]);
        assert!(matches!(
            check::check_ray(&built, None, &ray),
            Err(check::Violation::InvalidRay { .. })
        ));
    }

    #[test]
    fn enforced_hold_levels_excludes_none_and_dropped() {
        let lvl = |slot: u32, hold: outcome::LevelHold| outcome::LevelOutcome {
            level: model::LevelId::from_slot(slot),
            status: outcome::LevelStatus::Optimal,
            objective: None,
            dual_bound: None,
            hold,
            nodes: 0,
            work_units: 0,
        };
        let levels = vec![
            lvl(0, outcome::LevelHold::None),
            lvl(1, outcome::LevelHold::Enforced(exact::Rational::ZERO)),
            lvl(2, outcome::LevelHold::DroppedUnsettled),
            lvl(3, outcome::LevelHold::Enforced(exact::Rational::ZERO)),
        ];
        let held = check::enforced_hold_levels(&levels, model::LevelId::from_slot(3).to_core());
        assert_eq!(held, vec![model::LevelId::from_slot(1).to_core()]);
    }

    #[test]
    fn verify_objectives_rejects_length_mismatch() {
        let zero = exact::Rational::ZERO;
        assert!(matches!(
            check::verify_objectives(&[], std::slice::from_ref(&zero)),
            Err(check::Violation::InvalidInput { .. })
        ));
        assert!(matches!(
            check::verify_objectives(&[zero.clone(), zero.clone()], std::slice::from_ref(&zero)),
            Err(check::Violation::InvalidInput { .. })
        ));
        check::verify_objectives(std::slice::from_ref(&zero), std::slice::from_ref(&zero))
            .expect("equal lengths pass");
    }
}
