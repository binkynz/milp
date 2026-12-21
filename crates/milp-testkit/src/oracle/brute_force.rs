//! Brute-force enumerator and exact constraint/objective evaluators for [`spec::SmallMilp`].

use std::cmp::Ordering;

use num_traits::{Signed as _, Zero as _};

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};

use super::spec;

/// Exact outcome returned by [`BruteForce`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleOutcome {
    /// No integer assignment admits an exact feasible completion.
    Infeasible,
    /// Optimal lexicographic objective vector and one exact primal witness achieving it.
    Optimal {
        /// Exact optimal values for each objective level.
        objectives: Vec<num_rational::BigRational>,
        /// Exact primal witness values in column order.
        values: Vec<num_rational::BigRational>,
    },
    /// Enumeration aborted because the Cartesian product exceeded `max_assignments` or continuous
    /// completion was undecided or incompatible with multi-level / reverse indicators.
    Incomplete,
}

/// Result of substituting fixed integer variables into a linear row before continuous LP solve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubstitutedRow {
    /// Non-empty residual continuous linear row with adjusted bounds.
    Constraint {
        /// `(continuous_slot, coefficient)` pairs.
        lp_terms: Vec<(usize, i64)>,
        /// Adjusted lower bound, if any.
        lower: Option<i64>,
        /// Adjusted upper bound, if any.
        upper: Option<i64>,
    },
    /// Row vanished and is satisfied identically.
    Satisfied,
    /// Row vanished and is violated identically.
    Violated,
    /// Adjusted bound exceeded `i64` range.
    Overflow,
}

/// Result of completing a fixed integer assignment over continuous columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuousResult {
    /// Exact primal completion across all columns (integer and continuous).
    Optimal(Vec<num_rational::BigRational>),
    /// Continuous completion is infeasible for this integer assignment.
    Infeasible,
    /// Continuous completion could not be decided.
    Incomplete,
}

/// Independent brute-force solver for small pure-integer and mixed-integer MILP instances.
#[derive(Clone, Copy, Debug)]
pub struct BruteForce {
    max_assignments: u64,
}

impl Default for BruteForce {
    fn default() -> Self {
        Self {
            max_assignments: 50_000,
        }
    }
}

impl BruteForce {
    /// Creates an enumerator capped at `max_assignments` integer combinations.
    #[must_use]
    pub const fn with_limit(max_assignments: u64) -> Self {
        Self { max_assignments }
    }

    /// Solves `milp` exactly by brute-force integer enumeration, delegating continuous completions
    /// (when continuous columns exist) to `complete_lp`.
    pub fn solve_with<F>(&self, milp: &spec::SmallMilp, mut complete_lp: F) -> OracleOutcome
    where
        F: FnMut(&spec::SmallMilp, &[i64], &[usize], &[Option<usize>]) -> ContinuousResult,
    {
        let Some(card) = milp.integer_cardinality() else {
            return OracleOutcome::Incomplete;
        };
        if card == 0 {
            return OracleOutcome::Infeasible;
        }
        if card > self.max_assignments {
            return OracleOutcome::Incomplete;
        }

        let has_continuous = milp
            .columns
            .iter()
            .any(|c| c.kind == column::Integrality::Continuous);
        if !has_continuous {
            return self.solve_pure_integer(milp);
        }

        self.solve_mixed_with(milp, &mut complete_lp)
    }

    /// Solves a pure-integer `milp` exactly without needing a continuous LP solver.
    #[must_use]
    pub fn solve_pure_integer(&self, milp: &spec::SmallMilp) -> OracleOutcome {
        let Some(mut feasible) = milp.enumerate_feasible_integer_points(self.max_assignments)
        else {
            return OracleOutcome::Incomplete;
        };
        if feasible.is_empty() {
            return OracleOutcome::Infeasible;
        }

        let level_count = milp.objectives.len().max(1);
        for lvl_idx in 0..level_count {
            let Some(obj_spec) = milp.objectives.get(lvl_idx) else {
                break;
            };
            let mut best_val: Option<i128> = None;
            for pt in &feasible {
                let val = eval_obj_i128(obj_spec, pt);
                best_val = Some(match best_val {
                    None => val,
                    Some(cur) => match obj_spec.sense {
                        objective::Sense::Minimize => cur.min(val),
                        objective::Sense::Maximize => cur.max(val),
                    },
                });
            }
            let Some(opt_val) = best_val else {
                return OracleOutcome::Infeasible;
            };
            let opt_rat =
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(opt_val));
            let tol = match obj_spec.hold {
                spec::HoldSpec::Exact => num_rational::BigRational::zero(),
                spec::HoldSpec::Absolute(v) => {
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(v))
                }
                spec::HoldSpec::Relative(num, den) => {
                    if num == 0 || opt_rat.is_zero() {
                        num_rational::BigRational::zero()
                    } else {
                        opt_rat.abs()
                            * num_rational::BigRational::new(
                                num_bigint::BigInt::from(num),
                                num_bigint::BigInt::from(den),
                            )
                    }
                }
            };
            feasible.retain(|pt| {
                let val = num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                    eval_obj_i128(obj_spec, pt),
                ));
                match obj_spec.sense {
                    objective::Sense::Minimize => val <= &opt_rat + &tol,
                    objective::Sense::Maximize => val >= &opt_rat - &tol,
                }
            });
            if feasible.is_empty() {
                return OracleOutcome::Infeasible;
            }
        }

        let best_pt = feasible
            .into_iter()
            .min_by(|a, b| compare_ties_i64(milp, a, b).then_with(|| a.cmp(b)));
        let Some(chosen) = best_pt else {
            return OracleOutcome::Infeasible;
        };

        let objectives = if milp.objectives.is_empty() {
            vec![num_rational::BigRational::zero()]
        } else {
            milp.objectives
                .iter()
                .map(|o| {
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(
                        eval_obj_i128(o, &chosen),
                    ))
                })
                .collect()
        };
        let values = chosen
            .into_iter()
            .map(|v| num_rational::BigRational::from_integer(num_bigint::BigInt::from(v)))
            .collect();

        OracleOutcome::Optimal { objectives, values }
    }

    fn solve_mixed_with<F>(&self, milp: &spec::SmallMilp, complete_lp: &mut F) -> OracleOutcome
    where
        F: FnMut(&spec::SmallMilp, &[i64], &[usize], &[Option<usize>]) -> ContinuousResult,
    {
        if milp.objectives.len() > 1 || !milp.ties.is_empty() {
            return OracleOutcome::Incomplete;
        }
        for ind in &milp.indicators {
            let touches_cont = ind.terms.iter().any(|&(c, _)| {
                milp.columns
                    .get(c)
                    .is_some_and(|spec| spec.kind == column::Integrality::Continuous)
            });
            if touches_cont && ind.mode != constraint::IndicatorMode::If {
                return OracleOutcome::Incomplete;
            }
        }

        let int_cols: Vec<usize> = milp
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == column::Integrality::Integer)
            .map(|(idx, _)| idx)
            .collect();
        let cont_cols: Vec<usize> = milp
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == column::Integrality::Continuous)
            .map(|(idx, _)| idx)
            .collect();

        let mut cont_slot = vec![None; milp.columns.len()];
        for (slot, &c) in cont_cols.iter().enumerate() {
            if let Some(dst) = cont_slot.get_mut(c) {
                *dst = Some(slot);
            }
        }

        let mut current: Vec<i64> = milp.columns.iter().map(|c| c.lower).collect();
        let mut best_obj: Option<num_rational::BigRational> = None;
        let mut best_vals: Option<Vec<num_rational::BigRational>> = None;
        let obj_spec = milp.objectives.first();
        let sense = obj_spec.map_or(objective::Sense::Minimize, |o| o.sense);

        loop {
            if check_integer_only_constraints(milp, &current) {
                match complete_lp(milp, &current, &cont_cols, &cont_slot) {
                    ContinuousResult::Infeasible => {}
                    ContinuousResult::Incomplete => return OracleOutcome::Incomplete,
                    ContinuousResult::Optimal(full_vals) => {
                        let obj = obj_spec.map_or_else(num_rational::BigRational::zero, |o| {
                            eval_obj_rational(o, &full_vals)
                        });
                        let is_better = match (&best_obj, sense) {
                            (None, _) => true,
                            (Some(cur), objective::Sense::Minimize) => obj < *cur,
                            (Some(cur), objective::Sense::Maximize) => obj > *cur,
                        };
                        if is_better {
                            best_obj = Some(obj);
                            best_vals = Some(full_vals);
                        }
                    }
                }
            }
            if !advance_assignment(&mut current, &int_cols, &milp.columns) {
                break;
            }
        }

        match (best_obj, best_vals) {
            (Some(obj), Some(values)) => OracleOutcome::Optimal {
                objectives: vec![obj],
                values,
            },
            _ => OracleOutcome::Infeasible,
        }
    }
}

/// Substitutes fixed integer variables into a linear row, producing a residual continuous row.
#[must_use]
pub fn substitute_linear_row(
    terms: &[(usize, i64)],
    range: domain::Range,
    int_vals: &[i64],
    cont_slot: &[Option<usize>],
) -> SubstitutedRow {
    let mut const_part = 0_i128;
    let mut lp_terms = Vec::new();
    for &(col, coeff) in terms {
        if let Some(Some(slot)) = cont_slot.get(col) {
            lp_terms.push((*slot, coeff));
        } else {
            let xv = int_vals.get(col).copied().unwrap_or(0);
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(xv)) else {
                return SubstitutedRow::Overflow;
            };
            let Some(sum) = const_part.checked_add(prod) else {
                return SubstitutedRow::Overflow;
            };
            const_part = sum;
        }
    }

    let (lo_opt, hi_opt) = range.bounds();
    let lo_adj = lo_opt.map(|l| i128::from(l) - const_part);
    let hi_adj = hi_opt.map(|h| i128::from(h) - const_part);
    if lp_terms.is_empty() {
        if let Some(l) = lo_adj
            && l > 0
        {
            return SubstitutedRow::Violated;
        }
        if let Some(h) = hi_adj
            && h < 0
        {
            return SubstitutedRow::Violated;
        }
        return SubstitutedRow::Satisfied;
    }

    let lo_i64 = lo_adj.and_then(|v| i64::try_from(v).ok());
    let hi_i64 = hi_adj.and_then(|v| i64::try_from(v).ok());
    if (lo_adj.is_some() && lo_i64.is_none()) || (hi_adj.is_some() && hi_i64.is_none()) {
        return SubstitutedRow::Overflow;
    }
    if lo_i64.is_none() && hi_i64.is_none() {
        return SubstitutedRow::Satisfied;
    }

    SubstitutedRow::Constraint {
        lp_terms,
        lower: lo_i64,
        upper: hi_i64,
    }
}

/// Checks whether all pure-integer cardinality constraints hold for `int_vals`.
#[must_use]
pub fn check_integer_only_constraints(milp: &spec::SmallMilp, int_vals: &[i64]) -> bool {
    milp.cardinalities
        .iter()
        .all(|card| eval_cardinality(card, int_vals))
}

/// Checks whether all linear, indicator, and cardinality constraints hold for integer `values`.
#[must_use]
pub fn check_integer_assignment(milp: &spec::SmallMilp, values: &[i64]) -> bool {
    for row in &milp.rows {
        let sum = eval_terms_i128(&row.terms, values);
        if !range_holds_i128(row.range, sum) {
            return false;
        }
    }
    for ind in &milp.indicators {
        if !eval_indicator_integer(ind, values) {
            return false;
        }
    }
    for card in &milp.cardinalities {
        if !eval_cardinality(card, values) {
            return false;
        }
    }
    true
}

/// Evaluates an indicator constraint on an integer assignment.
#[must_use]
pub fn eval_indicator_integer(ind: &spec::IndicatorSpec, values: &[i64]) -> bool {
    let lit_val = values.get(ind.literal).copied().unwrap_or(0);
    let active = match ind.active_on {
        constraint::ActiveOn::Zero => lit_val == 0,
        constraint::ActiveOn::One => lit_val == 1,
    };
    let payload_holds = range_holds_i128(ind.range, eval_terms_i128(&ind.terms, values));
    match ind.mode {
        constraint::IndicatorMode::If => !active || payload_holds,
        constraint::IndicatorMode::OnlyIf => !payload_holds || active,
        constraint::IndicatorMode::Iff => active == payload_holds,
        _ => false,
    }
}

/// Evaluates a binary cardinality constraint on an integer assignment.
#[must_use]
pub fn eval_cardinality(card: &spec::CardinalitySpec, values: &[i64]) -> bool {
    let sum: i128 = card
        .vars
        .iter()
        .map(|&idx| i128::from(values.get(idx).copied().unwrap_or(0)))
        .sum();
    let rhs = i128::from(card.rhs);
    match card.sense {
        constraint::CardinalitySense::AtMost => sum <= rhs,
        constraint::CardinalitySense::AtLeast => sum >= rhs,
        constraint::CardinalitySense::Equal => sum == rhs,
    }
}

/// Evaluates a linear expression on integer values in `i128`.
#[must_use]
pub fn eval_terms_i128(terms: &[(usize, i64)], values: &[i64]) -> i128 {
    terms.iter().fold(0_i128, |acc, &(col, coeff)| {
        let v = values.get(col).copied().unwrap_or(0);
        acc + i128::from(coeff) * i128::from(v)
    })
}

/// Evaluates an objective level specification on integer values in `i128`.
#[must_use]
pub fn eval_obj_i128(spec: &spec::ObjectiveSpec, values: &[i64]) -> i128 {
    eval_terms_i128(&spec.terms, values) + i128::from(spec.offset)
}

/// Evaluates an objective level specification on exact rational values.
#[must_use]
pub fn eval_obj_rational(
    spec: &spec::ObjectiveSpec,
    values: &[num_rational::BigRational],
) -> num_rational::BigRational {
    let mut sum = num_rational::BigRational::from_integer(num_bigint::BigInt::from(spec.offset));
    for &(col, coeff) in &spec.terms {
        if let Some(xv) = values.get(col) {
            sum += xv * num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
        }
    }
    sum
}

/// Compares two integer assignments under `milp.ties`.
#[must_use]
pub fn compare_ties_i64(milp: &spec::SmallMilp, a: &[i64], b: &[i64]) -> Ordering {
    for tie in &milp.ties {
        let va = a.get(tie.var).copied().unwrap_or(0);
        let vb = b.get(tie.var).copied().unwrap_or(0);
        let ord = match tie.direction {
            spec::TieDirection::Minimize => va.cmp(&vb),
            spec::TieDirection::Maximize => vb.cmp(&va),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Returns whether `activity` lies within `range`.
#[must_use]
pub fn range_holds_i128(range: domain::Range, activity: i128) -> bool {
    let (lo_opt, hi_opt) = range.bounds();
    if let Some(lo) = lo_opt
        && activity < i128::from(lo)
    {
        return false;
    }
    if let Some(hi) = hi_opt
        && activity > i128::from(hi)
    {
        return false;
    }
    true
}

/// Advances an odometer over `cols` within `[spec.lower, spec.upper]`.
pub fn advance_assignment(values: &mut [i64], cols: &[usize], specs: &[spec::ColumnSpec]) -> bool {
    for &idx in cols.iter().rev() {
        let (Some(slot), Some(spec)) = (values.get_mut(idx), specs.get(idx)) else {
            return false;
        };
        if *slot < spec.upper {
            *slot += 1;
            return true;
        }
        *slot = spec.lower;
    }
    false
}
