//! Brute-force exact oracle for small pure-integer and mixed-integer linear programs.
//!
//! Enumerates every integer assignment in canonical lexicographic order and, when continuous
//! columns are present, completes each integer assignment exactly using [`milp_lp::completion`]
//! without trusting any branch-and-bound search, presolve, cutting-plane, or heuristic code.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{clock, domain, raw};
use milp_exact::decimal;
use milp_lp::completion;

/// Canonical small MILP description suitable for brute-force enumeration and solver lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmallMilp {
    pub name: String,
    pub columns: Vec<ColumnSpec>,
    pub rows: Vec<RowSpec>,
    /// Lexicographic minimization objectives (primary first).
    pub objectives: Vec<Vec<(usize, i64)>>,
}

/// Column specification in a [`SmallMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpec {
    pub lower: i64,
    pub upper: i64,
    pub kind: column::Integrality,
}

/// Linear constraint row in a [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSpec {
    pub terms: Vec<(usize, i64)>,
    pub range: domain::Range,
}

/// Exact outcome returned by [`BruteForce::solve`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleOutcome {
    /// No integer assignment admits an exact feasible completion.
    Infeasible,
    /// Optimal lexicographic objective vector and one exact primal witness achieving it.
    Optimal {
        objectives: Vec<BigRational>,
        values: Vec<BigRational>,
    },
    /// Enumeration aborted because the integer Cartesian product exceeded `max_assignments` or an
    /// exact continuous completion returned `Undecided`.
    Incomplete,
}

impl SmallMilp {
    /// Converts this specification into a [`raw::RawModel`].
    pub fn to_raw(&self) -> raw::RawModel {
        let d = decimal::Decimal::integer;
        let columns = self
            .columns
            .iter()
            .enumerate()
            .map(|(idx, col)| {
                let kind = match col.kind {
                    column::Integrality::Integer => raw::RawVarKind::Integer,
                    column::Integrality::Continuous => raw::RawVarKind::Continuous,
                };
                raw::RawColumn::new(
                    format!("x{idx}"),
                    kind,
                    raw::RawBounds::new(Some(d(col.lower)), Some(d(col.upper))),
                )
            })
            .collect();
        let rows = self
            .rows
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let terms = r.terms.iter().map(|&(c, v)| (c, d(v))).collect();
                let (lo, hi) = r.range.bounds();
                raw::RawRow::new(format!("r{idx}"), terms, lo.map(d), hi.map(d))
                    .unwrap_or_else(|err| unreachable!("invalid SmallMilp row: {err}"))
            })
            .collect();
        let objectives = self
            .objectives
            .iter()
            .enumerate()
            .map(|(idx, obj)| {
                let terms = obj.iter().map(|&(c, v)| (c, d(v))).collect();
                raw::RawObjective::minimize(format!("obj{idx}"), terms)
            })
            .collect();

        raw::RawModel::new(self.name.clone(), columns, rows, objectives)
            .unwrap_or_else(|err| unreachable!("invalid SmallMilp model: {err}"))
    }

    /// Lowers this specification into a [`problem::MipProblem`].
    pub fn to_problem(&self) -> Option<problem::MipProblem> {
        let mut built = builder::Builder::new();
        let mut cols = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            let bounds = domain::Bounds::new(col.lower, col.upper).ok()?;
            cols.push(built.column_domain(bounds, col.kind).ok()?);
        }

        for (idx, r) in self.rows.iter().enumerate() {
            let terms: Vec<(column::Id, i64)> = r
                .terms
                .iter()
                .map(|&(c, v)| cols.get(c).map(|&id| (id, v)))
                .collect::<Option<Vec<_>>>()?;
            let range = r.range;
            let tag = u32::try_from(idx).ok()?;
            built
                .row_domain(terms, range, row::Origin::Model(row::Tag::new(tag)))
                .ok()?;
        }

        let level_count = self.objectives.len().max(1);
        for (idx, obj_terms) in self.objectives.iter().enumerate() {
            let terms: Vec<(column::Id, i64)> = obj_terms
                .iter()
                .map(|&(c, v)| cols.get(c).map(|&id| (id, v)))
                .collect::<Option<Vec<_>>>()?;
            let obj_id = built.objective(terms).ok()?;
            let position = if idx + 1 == level_count {
                level::Position::Last
            } else {
                level::Position::Earlier
            };
            built
                .level(level::Level::new(
                    obj_id,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    position,
                ))
                .ok()?;
        }
        if self.objectives.is_empty() {
            let obj_id = built.objective(Vec::new()).ok()?;
            built
                .level(level::Level::new(
                    obj_id,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .ok()?;
        }

        Some(built.build())
    }

    /// Total number of integer combinations in the finite integer box, or `None` on overflow.
    pub fn integer_cardinality(&self) -> Option<u64> {
        let mut total = 1_u64;
        for col in &self.columns {
            if col.kind != column::Integrality::Integer {
                continue;
            }
            if col.upper < col.lower {
                return Some(0);
            }
            let span = i128::from(col.upper) - i128::from(col.lower) + 1;
            let span_u64 = u64::try_from(span).ok()?;
            total = total.checked_mul(span_u64)?;
        }

        Some(total)
    }
}

/// Independent brute-force solver for small MILP instances.
#[derive(Clone, Copy, Debug)]
pub struct BruteForce {
    max_assignments: u64,
}

impl Default for BruteForce {
    fn default() -> BruteForce {
        BruteForce {
            max_assignments: 50_000,
        }
    }
}

impl BruteForce {
    /// Creates an enumerator capped at `max_assignments` integer points.
    pub fn with_limit(max_assignments: u64) -> BruteForce {
        BruteForce { max_assignments }
    }

    /// Solves `milp` exactly by enumerating all integer assignments.
    ///
    /// For pure-integer models, every assignment is checked directly in exact `i128` arithmetic.
    /// For mixed-integer models, each integer assignment is completed over continuous variables via
    /// [`milp_lp::completion::Completion`] minimizing the primary objective; note that multi-level
    /// lexicographic objectives on mixed models are exact when secondary levels price only integer
    /// columns.
    pub fn solve(&self, milp: &SmallMilp) -> OracleOutcome {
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

        self.solve_mixed(milp)
    }

    fn solve_pure_integer(&self, milp: &SmallMilp) -> OracleOutcome {
        let int_cols: Vec<usize> = (0..milp.columns.len()).collect();
        let mut current: Vec<i64> = milp.columns.iter().map(|c| c.lower).collect();
        let mut best_objs: Option<Vec<i128>> = None;
        let mut best_vals: Option<Vec<i64>> = None;

        loop {
            if check_integer_rows(milp, &current) {
                let objs = eval_objectives_i128(milp, &current);
                if best_objs.as_ref().is_none_or(|b| objs < *b) {
                    best_objs = Some(objs);
                    best_vals = Some(current.clone());
                }
            }
            if !advance_assignment(&mut current, &int_cols, &milp.columns) {
                break;
            }
        }

        match (best_objs, best_vals) {
            (Some(objs), Some(vals)) => OracleOutcome::Optimal {
                objectives: objs
                    .into_iter()
                    .map(|v| BigRational::from_integer(BigInt::from(v)))
                    .collect(),
                values: vals
                    .into_iter()
                    .map(|v| BigRational::from_integer(BigInt::from(v)))
                    .collect(),
            },
            _ => OracleOutcome::Infeasible,
        }
    }

    fn solve_mixed(&self, milp: &SmallMilp) -> OracleOutcome {
        let Some(prob) = milp.to_problem() else {
            return OracleOutcome::Incomplete;
        };
        let primary_costs: Vec<(column::Id, i64)> = prob
            .objectives()
            .objectives()
            .first()
            .map(|o| o.terms().to_vec())
            .unwrap_or_default();

        let int_cols: Vec<usize> = milp
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == column::Integrality::Integer)
            .map(|(idx, _)| idx)
            .collect();
        let int_ids: Vec<column::Id> = int_cols
            .iter()
            .filter_map(|&idx| u32::try_from(idx).ok().map(column::Id::new))
            .collect();
        let mut current: Vec<i64> = milp.columns.iter().map(|c| c.lower).collect();
        let mut best_objs: Option<Vec<BigRational>> = None;
        let mut best_vals: Option<Vec<BigRational>> = None;
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        loop {
            let fixed: Vec<completion::FixedVar> = int_cols
                .iter()
                .zip(&int_ids)
                .filter_map(|(&idx, &id)| {
                    current
                        .get(idx)
                        .map(|&val| completion::FixedVar::new(id, val))
                })
                .collect();
            let req = completion::CompletionRequest::single_level(&prob, &fixed, &primary_costs);
            let completed = completion::Completion::complete(&req, &mut work_clock, None);
            match completed.status {
                completion::CompletionStatus::Optimal => {
                    let Some(raw_vals) = completed.values else {
                        return OracleOutcome::Incomplete;
                    };
                    let values: Vec<BigRational> = raw_vals
                        .into_iter()
                        .map(|r| r.into_big_rational())
                        .collect();
                    let objs = eval_objectives_rational(milp, &values);
                    if best_objs.as_ref().is_none_or(|b| objs < *b) {
                        best_objs = Some(objs);
                        best_vals = Some(values);
                    }
                }
                completion::CompletionStatus::Infeasible | completion::CompletionStatus::Cutoff => {
                }
                completion::CompletionStatus::Feasible
                | completion::CompletionStatus::Aborted
                | completion::CompletionStatus::Undecided => {
                    return OracleOutcome::Incomplete;
                }
                _ => return OracleOutcome::Incomplete,
            }
            if !advance_assignment(&mut current, &int_cols, &milp.columns) {
                break;
            }
        }

        match (best_objs, best_vals) {
            (Some(objectives), Some(values)) => OracleOutcome::Optimal { objectives, values },
            _ => OracleOutcome::Infeasible,
        }
    }
}

fn advance_assignment(values: &mut [i64], int_cols: &[usize], specs: &[ColumnSpec]) -> bool {
    for &idx in int_cols.iter().rev() {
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

fn check_integer_rows(milp: &SmallMilp, values: &[i64]) -> bool {
    milp.rows.iter().all(|row| {
        let mut sum = 0_i128;
        for &(col, coeff) in &row.terms {
            let val = values.get(col).copied().unwrap_or(0);
            sum += i128::from(coeff) * i128::from(val);
        }
        match row.range {
            domain::Range::Equal(v) => sum == i128::from(v),
            domain::Range::AtLeast(v) => sum >= i128::from(v),
            domain::Range::AtMost(v) => sum <= i128::from(v),
            domain::Range::Between(b) => {
                sum >= i128::from(b.lower()) && sum <= i128::from(b.upper())
            }
        }
    })
}

fn eval_objectives_i128(milp: &SmallMilp, values: &[i64]) -> Vec<i128> {
    if milp.objectives.is_empty() {
        return vec![0];
    }
    milp.objectives
        .iter()
        .map(|terms| {
            terms.iter().fold(0_i128, |acc, &(col, coeff)| {
                let val = values.get(col).copied().unwrap_or(0);
                acc + i128::from(coeff) * i128::from(val)
            })
        })
        .collect()
}

fn eval_objectives_rational(milp: &SmallMilp, values: &[BigRational]) -> Vec<BigRational> {
    if milp.objectives.is_empty() {
        return vec![BigRational::zero()];
    }
    milp.objectives
        .iter()
        .map(|terms| {
            terms
                .iter()
                .fold(BigRational::zero(), |acc, &(col, coeff)| {
                    let val = values.get(col).cloned().unwrap_or_else(BigRational::zero);
                    acc + BigRational::from_integer(BigInt::from(coeff)) * val
                })
        })
        .collect()
}
