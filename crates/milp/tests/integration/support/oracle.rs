//! Thin `milp` facade adapter over [`milp_testkit::oracle`].

use std::str::FromStr as _;

use num_traits::Zero as _;

use milp::{exact, lp, model, options};
use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_testkit::oracle as core_oracle;

pub use milp_testkit::oracle::{ColumnSpec, HoldSpec, LpBoundCheck, OracleOutcome, RowSpec};

/// Native indicator constraint specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndicatorSpec {
    pub literal: usize,
    pub active_on: model::ActiveOn,
    pub mode: model::IndicatorMode,
    pub terms: Vec<(usize, i64)>,
    pub range: domain::Range,
}

/// Native binary cardinality specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardinalitySpec {
    pub vars: Vec<usize>,
    pub sense: model::CardinalitySense,
    pub rhs: u32,
}

/// Lexicographic objective level specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveSpec {
    pub sense: model::Sense,
    pub terms: Vec<(usize, i64)>,
    pub offset: i64,
    pub hold: HoldSpec,
}

/// Deterministic tie-breaking entry in [`SmallMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieSpec {
    pub var: usize,
    pub direction: model::TieDirection,
}

/// Canonical small MILP description suitable for brute-force enumeration and solver lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmallMilp {
    pub name: String,
    pub columns: Vec<ColumnSpec>,
    pub rows: Vec<RowSpec>,
    pub indicators: Vec<IndicatorSpec>,
    pub cardinalities: Vec<CardinalitySpec>,
    pub objectives: Vec<ObjectiveSpec>,
    pub ties: Vec<TieSpec>,
}

impl SmallMilp {
    /// Converts this specification into a `milp_testkit::oracle::SmallMilp`.
    #[must_use]
    pub fn to_core(&self) -> core_oracle::SmallMilp {
        core_oracle::SmallMilp {
            name: self.name.clone(),
            columns: self.columns.clone(),
            rows: self.rows.clone(),
            indicators: self
                .indicators
                .iter()
                .map(|ind| core_oracle::IndicatorSpec {
                    literal: ind.literal,
                    active_on: map_active_on(ind.active_on),
                    mode: map_indicator_mode(ind.mode),
                    terms: ind.terms.clone(),
                    range: ind.range,
                })
                .collect(),
            cardinalities: self
                .cardinalities
                .iter()
                .map(|card| core_oracle::CardinalitySpec {
                    vars: card.vars.clone(),
                    sense: map_card_sense(card.sense),
                    rhs: card.rhs,
                })
                .collect(),
            objectives: self
                .objectives
                .iter()
                .map(|obj| core_oracle::ObjectiveSpec {
                    sense: map_sense(obj.sense),
                    terms: obj.terms.clone(),
                    offset: obj.offset,
                    hold: obj.hold.clone(),
                })
                .collect(),
            ties: self
                .ties
                .iter()
                .map(|tie| core_oracle::TieSpec {
                    var: tie.var,
                    direction: map_tie_dir(tie.direction),
                })
                .collect(),
        }
    }

    /// Converts this specification into a facade [`model::BuiltModel`].
    pub fn to_built_model(&self) -> Result<model::BuiltModel, model::BuildError> {
        let mut m = model::Model::new();
        let mut vars = Vec::with_capacity(self.columns.len());
        for (idx, col) in self.columns.iter().enumerate() {
            let v = match col.kind {
                column::Integrality::Integer => {
                    m.int_var_named(format!("x{idx}"), col.lower..=col.upper)?
                }
                column::Integrality::Continuous => {
                    m.real_var_named(format!("x{idx}"), col.lower..=col.upper)?
                }
            };
            vars.push(v);
        }

        for row in &self.rows {
            let expr = linear_expr_from_terms(&vars, &row.terms);
            m.constrain(domain_range_to_constraint(expr, row.range))?;
        }

        for ind in &self.indicators {
            let Some(&lit) = vars.get(ind.literal) else {
                continue;
            };
            let trigger = model::Trigger::new(lit, ind.active_on);
            let expr = linear_expr_from_terms(&vars, &ind.terms);
            let payload = domain_range_to_constraint(expr, ind.range);
            m.indicator_with_mode(trigger, ind.mode, payload)?;
        }

        for card in &self.cardinalities {
            let members: Vec<model::Var> = card
                .vars
                .iter()
                .filter_map(|&idx| vars.get(idx).copied())
                .collect();
            m.cardinality(members, card.sense, card.rhs)?;
        }

        for obj in &self.objectives {
            let mut expr = linear_expr_from_terms(&vars, &obj.terms);
            if obj.offset != 0 {
                expr = expr + exact::Rational::from_i64(obj.offset);
            }
            let rule = match obj.hold {
                HoldSpec::Exact => model::HoldRule::Exact,
                HoldSpec::Absolute(val) => model::HoldRule::Absolute(
                    options::AbsoluteTolerance::new(exact::Rational::from_i64(val)).map_err(
                        |_| model::BuildError::InvalidIndicator {
                            reason: "negative hold tolerance",
                        },
                    )?,
                ),
                HoldSpec::Relative(num, den) => {
                    model::HoldRule::Relative(options::ToleranceRatio::new(num, den).map_err(
                        |_| model::BuildError::InvalidIndicator {
                            reason: "invalid tolerance ratio",
                        },
                    )?)
                }
            };
            m.add_level(obj.sense, expr, rule)?;
        }

        for tie in &self.ties {
            if let Some(&v) = vars.get(tie.var) {
                m.add_tie_break(v, tie.direction)?;
            }
        }

        m.build()
    }

    /// Converts this specification directly into a `milp_core::problem::Problem`.
    #[must_use]
    pub fn to_problem(&self) -> Option<problem::Problem> {
        self.to_core().to_problem()
    }

    /// Returns the total number of integer assignments if it fits in `u64`.
    #[must_use]
    pub fn integer_cardinality(&self) -> Option<u64> {
        self.to_core().integer_cardinality()
    }

    /// Enumerates all feasible integer assignments when every column is integer and the domain
    /// cardinality does not exceed `limit`.
    #[must_use]
    pub fn enumerate_feasible_integer_points(&self, limit: u64) -> Option<Vec<Vec<i64>>> {
        self.to_core().enumerate_feasible_integer_points(limit)
    }
}

/// Independent brute-force solver delegating to [`core_oracle::BruteForce`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BruteForce {
    inner: core_oracle::BruteForce,
}

impl BruteForce {
    /// Creates an enumerator capped at `max_assignments` integer combinations.
    #[must_use]
    pub const fn with_limit(max_assignments: u64) -> Self {
        Self {
            inner: core_oracle::BruteForce::with_limit(max_assignments),
        }
    }

    /// Solves `milp` exactly by brute-force integer enumeration (plus exact `milp::lp` completion
    /// when continuous columns are present).
    pub fn solve(&self, milp: &SmallMilp) -> OracleOutcome {
        let core_mip = milp.to_core();
        self.inner.solve_with(&core_mip, complete_continuous)
    }
}

fn complete_continuous(
    milp: &core_oracle::SmallMilp,
    int_vals: &[i64],
    cont_cols: &[usize],
    cont_slot: &[Option<usize>],
) -> core_oracle::ContinuousResult {
    let mut lm = lp::LpModel::new();
    let mut lp_vars = Vec::with_capacity(cont_cols.len());
    for &c in cont_cols {
        let Some(spec) = milp.columns.get(c) else {
            return core_oracle::ContinuousResult::Incomplete;
        };
        let Ok(v) = lm.real_var(spec.lower..=spec.upper) else {
            return core_oracle::ContinuousResult::Incomplete;
        };
        lp_vars.push(v);
    }

    let mut push_row = |terms: &[(usize, i64)], range: domain::Range| -> Option<bool> {
        match core_oracle::substitute_linear_row(terms, range, int_vals, cont_slot) {
            core_oracle::SubstitutedRow::Satisfied => Some(true),
            core_oracle::SubstitutedRow::Violated => Some(false),
            core_oracle::SubstitutedRow::Overflow => None,
            core_oracle::SubstitutedRow::Constraint {
                lp_terms,
                lower,
                upper,
            } => {
                let mapped: Vec<(lp::Var, i64)> = lp_terms
                    .into_iter()
                    .filter_map(|(slot, coeff)| lp_vars.get(slot).copied().map(|lv| (lv, coeff)))
                    .collect();
                let res = match (lower, upper) {
                    (Some(l), Some(h)) => lm.add_range(mapped, l, h),
                    (Some(l), None) => lm.add_ge(mapped, l),
                    (None, Some(h)) => lm.add_le(mapped, h),
                    (None, None) => return Some(true),
                };
                Some(res.is_ok())
            }
        }
    };

    for row in &milp.rows {
        match push_row(&row.terms, row.range) {
            Some(true) => {}
            Some(false) => return core_oracle::ContinuousResult::Infeasible,
            None => return core_oracle::ContinuousResult::Incomplete,
        }
    }

    for ind in &milp.indicators {
        let lit_val = int_vals.get(ind.literal).copied().unwrap_or(0);
        let trigger_holds = match ind.active_on {
            constraint::ActiveOn::Zero => lit_val == 0,
            constraint::ActiveOn::One => lit_val == 1,
        };
        let touches_cont = ind.terms.iter().any(|&(c, _)| {
            milp.columns
                .get(c)
                .is_some_and(|spec| spec.kind == column::Integrality::Continuous)
        });
        if touches_cont {
            if trigger_holds {
                match push_row(&ind.terms, ind.range) {
                    Some(true) => {}
                    Some(false) => return core_oracle::ContinuousResult::Infeasible,
                    None => return core_oracle::ContinuousResult::Incomplete,
                }
            }
        } else if !core_oracle::eval_indicator_integer(ind, int_vals) {
            return core_oracle::ContinuousResult::Infeasible;
        }
    }

    if let Some(obj) = milp.objectives.first() {
        let obj_terms: Vec<(lp::Var, i64)> = obj
            .terms
            .iter()
            .filter_map(|&(col, coeff)| {
                cont_slot
                    .get(col)
                    .copied()
                    .flatten()
                    .and_then(|s| lp_vars.get(s).copied())
                    .map(|lv| (lv, coeff))
            })
            .collect();
        let facade_sense = match obj.sense {
            objective::Sense::Minimize => model::Sense::Minimize,
            objective::Sense::Maximize => model::Sense::Maximize,
        };
        if lm.set_objective(facade_sense, obj_terms).is_err() {
            return core_oracle::ContinuousResult::Incomplete;
        }
    }

    let mut solver = match lm.build() {
        Ok(s) => s,
        Err(lp::LpError::Build(
            model::BuildError::UnreachableRow | model::BuildError::EmptyBounds,
        )) => {
            return core_oracle::ContinuousResult::Infeasible;
        }
        Err(_) => return core_oracle::ContinuousResult::Incomplete,
    };
    let Ok(sol) = solver.solve() else {
        return core_oracle::ContinuousResult::Incomplete;
    };
    match sol.status() {
        lp::Status::Optimal => {
            let mut full = Vec::with_capacity(milp.columns.len());
            for (idx, col) in milp.columns.iter().enumerate() {
                if col.kind == column::Integrality::Integer {
                    let v = int_vals.get(idx).copied().unwrap_or(0);
                    full.push(num_rational::BigRational::from_integer(
                        num_bigint::BigInt::from(v),
                    ));
                } else {
                    let Some(slot) = cont_slot.get(idx).copied().flatten() else {
                        return core_oracle::ContinuousResult::Incomplete;
                    };
                    let Some(lv) = lp_vars.get(slot).copied() else {
                        return core_oracle::ContinuousResult::Incomplete;
                    };
                    let Some(r) = sol.primal(lv) else {
                        return core_oracle::ContinuousResult::Incomplete;
                    };
                    let Ok(br) = rational_to_big(r) else {
                        return core_oracle::ContinuousResult::Incomplete;
                    };
                    full.push(br);
                }
            }
            core_oracle::ContinuousResult::Optimal(full)
        }
        lp::Status::Infeasible => core_oracle::ContinuousResult::Infeasible,
        _ => core_oracle::ContinuousResult::Incomplete,
    }
}

fn rational_to_big(value: &exact::Rational) -> Result<num_rational::BigRational, String> {
    num_rational::BigRational::from_str(&value.to_string())
        .map_err(|e| format!("failed to parse exact rational `{value}`: {e}"))
}

/// Independently verifies an optimal [`lp::LpSolution`] via [`core_oracle::verify_lp_optimal_exact`].
pub fn verify_lp_optimal(
    sense: model::Sense,
    bounds: &[LpBoundCheck],
    rows: &[RowSpec],
    costs: &[i64],
    vars: &[lp::Var],
    row_handles: &[lp::Row],
    sol: &lp::LpSolution,
) -> Result<(), String> {
    let obj = rational_to_big(sol.objective().ok_or("optimal LP missing objective")?)?;
    let safe = rational_to_big(
        sol.safe_dual_bound()
            .ok_or("optimal LP missing safe dual bound")?,
    )?;

    let mut primals = Vec::with_capacity(vars.len());
    for &v in vars {
        let val = sol
            .primal(v)
            .ok_or_else(|| format!("missing primal for var {}", v.index()))?;
        primals.push(rational_to_big(val)?);
    }

    let duals_populated = row_handles
        .iter()
        .any(|&rh| sol.dual(rh).is_some_and(|v| !v.is_zero()));
    let rcs_populated = vars
        .iter()
        .any(|&v| sol.reduced_cost(v).is_some_and(|r| !r.is_zero()));

    let dual_vec: Option<Vec<num_rational::BigRational>> = if duals_populated || rcs_populated {
        let mut out = Vec::with_capacity(row_handles.len());
        let mut complete = true;
        for &rh in row_handles {
            if let Some(dv) = sol.dual(rh) {
                out.push(rational_to_big(dv)?);
            } else {
                complete = false;
                break;
            }
        }
        complete.then_some(out)
    } else {
        None
    };

    let rc_vec: Option<Vec<Option<num_rational::BigRational>>> = if dual_vec.is_some() {
        let mut out = Vec::with_capacity(vars.len());
        for &v in vars {
            out.push(sol.reduced_cost(v).map(rational_to_big).transpose()?);
        }
        Some(out)
    } else {
        None
    };

    core_oracle::verify_lp_optimal_exact(&core_oracle::OptimalLpWitness {
        sense: map_sense(sense),
        bounds,
        rows,
        costs,
        objective: &obj,
        safe_dual_bound: &safe,
        primals: &primals,
        duals: dual_vec.as_deref(),
        reduced_costs: rc_vec.as_deref(),
    })
}

/// Independently verifies an infeasible [`lp::LpSolution`]'s [`lp::FarkasProof`].
pub fn verify_lp_infeasible(
    bounds: &[LpBoundCheck],
    rows: &[RowSpec],
    row_handles: &[lp::Row],
    sol: &lp::LpSolution,
) -> Result<(), String> {
    let farkas = sol.farkas().ok_or("infeasible LP missing FarkasProof")?;
    let claimed_margin = rational_to_big(farkas.margin())?;
    let mut multipliers = vec![num_rational::BigRational::zero(); row_handles.len()];
    for &(rh, ref mult) in farkas.multipliers() {
        let slot = multipliers
            .get_mut(rh.index())
            .ok_or_else(|| format!("Farkas row {} out of range", rh.index()))?;
        *slot += rational_to_big(mult)?;
    }
    core_oracle::verify_lp_infeasible_exact(bounds, rows, &claimed_margin, &multipliers)
}

/// Independently verifies an unbounded [`lp::LpSolution`]'s recession ray [`lp::LpRay`].
pub fn verify_lp_ray(
    sense: model::Sense,
    bounds: &[LpBoundCheck],
    rows: &[RowSpec],
    costs: &[i64],
    vars: &[lp::Var],
    sol: &lp::LpSolution,
) -> Result<(), String> {
    let ray = sol.ray().ok_or("unbounded LP missing LpRay")?;
    let steps: Vec<i128> = vars.iter().map(|&v| ray.step(v)).collect();
    core_oracle::verify_lp_ray_exact(map_sense(sense), bounds, rows, costs, &steps)
}

fn map_active_on(active_on: model::ActiveOn) -> constraint::ActiveOn {
    match active_on {
        model::ActiveOn::Zero => constraint::ActiveOn::Zero,
        model::ActiveOn::One => constraint::ActiveOn::One,
        _ => constraint::ActiveOn::One,
    }
}

fn map_indicator_mode(mode: model::IndicatorMode) -> constraint::IndicatorMode {
    match mode {
        model::IndicatorMode::If => constraint::IndicatorMode::If,
        model::IndicatorMode::OnlyIf => constraint::IndicatorMode::OnlyIf,
        model::IndicatorMode::Iff => constraint::IndicatorMode::Iff,
        _ => constraint::IndicatorMode::If,
    }
}

fn map_card_sense(sense: model::CardinalitySense) -> constraint::CardinalitySense {
    match sense {
        model::CardinalitySense::AtMost => constraint::CardinalitySense::AtMost,
        model::CardinalitySense::AtLeast => constraint::CardinalitySense::AtLeast,
        model::CardinalitySense::Equal => constraint::CardinalitySense::Equal,
        _ => constraint::CardinalitySense::AtMost,
    }
}

fn map_sense(sense: model::Sense) -> objective::Sense {
    match sense {
        model::Sense::Minimize => objective::Sense::Minimize,
        model::Sense::Maximize => objective::Sense::Maximize,
        _ => objective::Sense::Minimize,
    }
}

fn map_tie_dir(dir: model::TieDirection) -> core_oracle::TieDirection {
    match dir {
        model::TieDirection::Minimize => core_oracle::TieDirection::Minimize,
        model::TieDirection::Maximize => core_oracle::TieDirection::Maximize,
        _ => core_oracle::TieDirection::Minimize,
    }
}

fn linear_expr_from_terms(vars: &[model::Var], terms: &[(usize, i64)]) -> model::LinearExpr {
    let mut expr = model::LinearExpr::zero();
    for &(idx, coeff) in terms {
        if let Some(&v) = vars.get(idx) {
            expr += coeff * v;
        }
    }
    expr
}

fn domain_range_to_constraint(
    expr: model::LinearExpr,
    range: domain::Range,
) -> model::LinearConstraint {
    match range {
        domain::Range::AtMost(v) => expr.le(v),
        domain::Range::AtLeast(v) => expr.ge(v),
        domain::Range::Equal(v) => expr.eq(v),
        domain::Range::Between(b) => expr.between(b.lower(), b.upper()),
    }
}
