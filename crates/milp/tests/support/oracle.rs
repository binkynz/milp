//! Independent brute-force exact oracle for small pure-integer, mixed-integer, indicator,
//! cardinality, multi-objective (Exact/Absolute/Relative holds + tie-breaking), and LP verification.

#![allow(dead_code)]

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};

use milp::{exact, lp, model, options};
use milp_core::domain;
use milp_core::problem::{self, builder, column, constraint, metadata, objective};

/// Column domain specification in [`SmallMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpec {
    pub lower: i64,
    pub upper: i64,
    pub kind: column::Integrality,
}

/// Linear constraint specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSpec {
    pub terms: Vec<(usize, i64)>,
    pub range: domain::Range,
}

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

/// Lexicographic hold rule inside [`ObjectiveSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldSpec {
    Exact,
    Absolute(i64),
    Relative(u32, u32),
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
    /// Enumeration aborted because the Cartesian product exceeded `max_assignments` or continuous
    /// completion was undecided or incompatible with multi-level / reverse indicators.
    Incomplete,
}

impl SmallMilp {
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

    /// Lowers this specification directly into a [`problem::Problem`].
    pub fn to_problem(&self) -> Option<problem::Problem> {
        let mut pb = builder::Builder::new();
        let mut cols = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            let cid = match col.kind {
                column::Integrality::Integer => pb.add_integer(col.lower, col.upper).ok()?,
                column::Integrality::Continuous => pb.add_continuous(col.lower, col.upper).ok()?,
            };
            cols.push(cid);
        }

        let mut tag_id = 0_u32;
        for row in &self.rows {
            let terms: Vec<(column::Id, i64)> = row
                .terms
                .iter()
                .filter_map(|&(c, v)| cols.get(c).map(|&id| (id, v)))
                .collect();
            pb.add_linear_domain(
                terms,
                row.range,
                constraint::Origin::Model(constraint::Tag::new(tag_id)),
            )
            .ok()?;
            tag_id = tag_id.saturating_add(1);
        }

        for ind in &self.indicators {
            let &lit = cols.get(ind.literal)?;
            let terms: Vec<(column::Id, i64)> = ind
                .terms
                .iter()
                .filter_map(|&(c, v)| cols.get(c).map(|&id| (id, v)))
                .collect();
            let active_on = match ind.active_on {
                model::ActiveOn::Zero => constraint::ActiveOn::Zero,
                model::ActiveOn::One => constraint::ActiveOn::One,
                _ => unreachable!("unexpected ActiveOn variant"),
            };
            let mode = match ind.mode {
                model::IndicatorMode::If => constraint::IndicatorMode::If,
                model::IndicatorMode::OnlyIf => constraint::IndicatorMode::OnlyIf,
                model::IndicatorMode::Iff => constraint::IndicatorMode::Iff,
                _ => unreachable!("unexpected IndicatorMode variant"),
            };
            pb.add_indicator_domain(
                lit,
                active_on,
                mode,
                terms,
                ind.range,
                constraint::Origin::Model(constraint::Tag::new(tag_id)),
            )
            .ok()?;
            tag_id = tag_id.saturating_add(1);
        }

        for card in &self.cardinalities {
            let members: Vec<column::Id> = card
                .vars
                .iter()
                .filter_map(|&idx| cols.get(idx).copied())
                .collect();
            let sense = match card.sense {
                model::CardinalitySense::AtMost => constraint::CardinalitySense::AtMost,
                model::CardinalitySense::AtLeast => constraint::CardinalitySense::AtLeast,
                model::CardinalitySense::Equal => constraint::CardinalitySense::Equal,
                _ => unreachable!("unexpected CardinalitySense variant"),
            };
            pb.add_cardinality(
                members,
                sense,
                card.rhs,
                constraint::Origin::Model(constraint::Tag::new(tag_id)),
            )
            .ok()?;
            tag_id = tag_id.saturating_add(1);
        }

        if self.objectives.is_empty() {
            pb.add_level(
                objective::Sense::Minimize,
                Vec::<(column::Id, i64)>::new(),
                0_i64,
                objective::HoldRule::exact(),
            )
            .ok()?;
        } else {
            for obj in &self.objectives {
                let terms: Vec<(column::Id, i64)> = obj
                    .terms
                    .iter()
                    .filter_map(|&(c, v)| cols.get(c).map(|&id| (id, v)))
                    .collect();
                let sense = match obj.sense {
                    model::Sense::Minimize => objective::Sense::Minimize,
                    model::Sense::Maximize => objective::Sense::Maximize,
                    _ => unreachable!("unexpected Sense variant"),
                };
                let rule = match obj.hold {
                    HoldSpec::Exact => objective::HoldRule::exact(),
                    HoldSpec::Absolute(v) => {
                        objective::HoldRule::absolute_i128(i128::from(v)).ok()?
                    }
                    HoldSpec::Relative(n, d) => objective::HoldRule::relative(n, d).ok()?,
                };
                pb.add_level(sense, terms, obj.offset, rule).ok()?;
            }
        }

        for (idx, tie) in self.ties.iter().enumerate() {
            let &col = cols.get(tie.var)?;
            let coord = u32::try_from(idx).ok()?;
            let dir = match tie.direction {
                model::TieDirection::Minimize => -1_i64,
                model::TieDirection::Maximize => 1_i64,
                _ => unreachable!("unexpected TieDirection variant"),
            };
            pb.tie(metadata::TieEntry::new(
                metadata::TieCoordinate::new(coord),
                col,
                dir,
            ))
            .ok()?;
        }

        pb.build().ok()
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

    /// Enumerates all brute-force feasible integer points for pure-integer models within `limit`.
    pub fn enumerate_feasible_integer_points(&self, limit: u64) -> Option<Vec<Vec<i64>>> {
        if self
            .columns
            .iter()
            .any(|c| c.kind == column::Integrality::Continuous)
        {
            return None;
        }
        let card = self.integer_cardinality()?;
        if card > limit {
            return None;
        }
        if card == 0 {
            return Some(Vec::new());
        }

        let mut points = Vec::new();
        let all_cols: Vec<usize> = (0..self.columns.len()).collect();
        let mut current: Vec<i64> = self.columns.iter().map(|c| c.lower).collect();
        loop {
            if check_integer_assignment(self, &current) {
                points.push(current.clone());
            }
            if !advance_assignment(&mut current, &all_cols, &self.columns) {
                break;
            }
        }

        Some(points)
    }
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

    /// Solves `milp` exactly by brute-force integer enumeration (plus exact `milp::lp` completion
    /// when continuous columns are present).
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
                // Zero-cost feasibility objective
                break;
            };
            let mut best_val: Option<i128> = None;
            for pt in &feasible {
                let val = eval_obj_i128(obj_spec, pt);
                best_val = Some(match best_val {
                    None => val,
                    Some(cur) => match obj_spec.sense {
                        model::Sense::Minimize => cur.min(val),
                        model::Sense::Maximize => cur.max(val),
                        _ => unreachable!("unexpected Sense variant"),
                    },
                });
            }
            let Some(opt_val) = best_val else {
                return OracleOutcome::Infeasible;
            };
            let opt_rat = BigRational::from_integer(BigInt::from(opt_val));
            let tol = match obj_spec.hold {
                HoldSpec::Exact => BigRational::zero(),
                HoldSpec::Absolute(v) => BigRational::from_integer(BigInt::from(v)),
                HoldSpec::Relative(num, den) => {
                    if num == 0 || opt_rat.is_zero() {
                        BigRational::zero()
                    } else {
                        opt_rat.abs() * BigRational::new(BigInt::from(num), BigInt::from(den))
                    }
                }
            };
            feasible.retain(|pt| {
                let val = BigRational::from_integer(BigInt::from(eval_obj_i128(obj_spec, pt)));
                match obj_spec.sense {
                    model::Sense::Minimize => val <= &opt_rat + &tol,
                    model::Sense::Maximize => val >= &opt_rat - &tol,
                    _ => unreachable!("unexpected Sense variant"),
                }
            });
            if feasible.is_empty() {
                return OracleOutcome::Infeasible;
            }
        }

        // Select canonical best remaining candidate breaking ties by `milp.ties`, then point order.
        let best_pt = feasible
            .into_iter()
            .min_by(|a, b| compare_ties_i64(milp, a, b).then_with(|| a.cmp(b)));
        let Some(chosen) = best_pt else {
            return OracleOutcome::Infeasible;
        };

        let objectives = if milp.objectives.is_empty() {
            vec![BigRational::zero()]
        } else {
            milp.objectives
                .iter()
                .map(|o| BigRational::from_integer(BigInt::from(eval_obj_i128(o, &chosen))))
                .collect()
        };
        let values = chosen
            .into_iter()
            .map(|v| BigRational::from_integer(BigInt::from(v)))
            .collect();

        OracleOutcome::Optimal { objectives, values }
    }

    fn solve_mixed(&self, milp: &SmallMilp) -> OracleOutcome {
        // Mixed-integer brute-force supports single-level objectives and forward-only (`If`)
        // continuous-touching indicators cleanly.
        if milp.objectives.len() > 1 || !milp.ties.is_empty() {
            return OracleOutcome::Incomplete;
        }
        for ind in &milp.indicators {
            let touches_cont = ind.terms.iter().any(|&(c, _)| {
                milp.columns
                    .get(c)
                    .is_some_and(|spec| spec.kind == column::Integrality::Continuous)
            });
            if touches_cont && ind.mode != model::IndicatorMode::If {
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
        let mut best_obj: Option<BigRational> = None;
        let mut best_vals: Option<Vec<BigRational>> = None;
        let obj_spec = milp.objectives.first();
        let sense = obj_spec.map_or(model::Sense::Minimize, |o| o.sense);

        loop {
            if check_integer_only_constraints(milp, &current) {
                match complete_continuous(milp, &current, &cont_cols, &cont_slot) {
                    ContinuousResult::Infeasible => {}
                    ContinuousResult::Incomplete => return OracleOutcome::Incomplete,
                    ContinuousResult::Optimal(full_vals) => {
                        let obj = obj_spec
                            .map_or_else(BigRational::zero, |o| eval_obj_rational(o, &full_vals));
                        let is_better = match (&best_obj, sense) {
                            (None, _) => true,
                            (Some(cur), model::Sense::Minimize) => obj < *cur,
                            (Some(cur), model::Sense::Maximize) => obj > *cur,
                            _ => unreachable!("unexpected Sense variant"),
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

enum ContinuousResult {
    Optimal(Vec<BigRational>),
    Infeasible,
    Incomplete,
}

fn complete_continuous(
    milp: &SmallMilp,
    int_vals: &[i64],
    cont_cols: &[usize],
    cont_slot: &[Option<usize>],
) -> ContinuousResult {
    let mut lm = lp::LpModel::new();
    let mut lp_vars = Vec::with_capacity(cont_cols.len());
    for &c in cont_cols {
        let Some(spec) = milp.columns.get(c) else {
            return ContinuousResult::Incomplete;
        };
        let Ok(v) = lm.real_var(spec.lower..=spec.upper) else {
            return ContinuousResult::Incomplete;
        };
        lp_vars.push(v);
    }

    let mut push_substituted = |terms: &[(usize, i64)], range: domain::Range| -> Option<bool> {
        let mut const_part = 0_i128;
        let mut lp_terms = Vec::new();
        for &(col, coeff) in terms {
            if let Some(Some(slot)) = cont_slot.get(col) {
                if let Some(&lv) = lp_vars.get(*slot) {
                    lp_terms.push((lv, coeff));
                }
            } else {
                let xv = int_vals.get(col).copied().unwrap_or(0);
                const_part = const_part.checked_add(i128::from(coeff) * i128::from(xv))?;
            }
        }
        let (lo_opt, hi_opt) = range.bounds();
        let lo_adj = lo_opt.map(|l| i128::from(l) - const_part);
        let hi_adj = hi_opt.map(|h| i128::from(h) - const_part);
        if lp_terms.is_empty() {
            if let Some(l) = lo_adj
                && l > 0
            {
                return Some(false);
            }
            if let Some(h) = hi_adj
                && h < 0
            {
                return Some(false);
            }
            return Some(true);
        }
        let lo_i64 = lo_adj.and_then(|v| i64::try_from(v).ok());
        let hi_i64 = hi_adj.and_then(|v| i64::try_from(v).ok());
        if lo_adj.is_some() && lo_i64.is_none() || hi_adj.is_some() && hi_i64.is_none() {
            return None;
        }
        let res = match (lo_i64, hi_i64) {
            (Some(l), Some(h)) => lm.add_range(lp_terms, l, h),
            (Some(l), None) => lm.add_ge(lp_terms, l),
            (None, Some(h)) => lm.add_le(lp_terms, h),
            (None, None) => return Some(true),
        };
        if res.is_err() {
            return Some(false);
        }
        Some(true)
    };

    for row in &milp.rows {
        match push_substituted(&row.terms, row.range) {
            Some(true) => {}
            Some(false) => return ContinuousResult::Infeasible,
            None => return ContinuousResult::Incomplete,
        }
    }

    for ind in &milp.indicators {
        let lit_val = int_vals.get(ind.literal).copied().unwrap_or(0);
        let trigger_holds = match ind.active_on {
            model::ActiveOn::Zero => lit_val == 0,
            model::ActiveOn::One => lit_val == 1,
            _ => unreachable!("unexpected ActiveOn variant"),
        };
        let touches_cont = ind.terms.iter().any(|&(c, _)| {
            milp.columns
                .get(c)
                .is_some_and(|spec| spec.kind == column::Integrality::Continuous)
        });
        if touches_cont {
            if trigger_holds {
                match push_substituted(&ind.terms, ind.range) {
                    Some(true) => {}
                    Some(false) => return ContinuousResult::Infeasible,
                    None => return ContinuousResult::Incomplete,
                }
            }
        } else if !eval_indicator_integer(ind, int_vals) {
            return ContinuousResult::Infeasible;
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
        if lm.set_objective(obj.sense, obj_terms).is_err() {
            return ContinuousResult::Incomplete;
        }
    }

    let mut solver = match lm.build() {
        Ok(s) => s,
        Err(lp::LpError::Build(
            model::BuildError::UnreachableRow | model::BuildError::EmptyBounds,
        )) => {
            return ContinuousResult::Infeasible;
        }
        Err(_) => return ContinuousResult::Incomplete,
    };
    let Ok(sol) = solver.solve() else {
        return ContinuousResult::Incomplete;
    };
    match sol.status() {
        lp::Status::Optimal => {
            let mut full = Vec::with_capacity(milp.columns.len());
            for (idx, col) in milp.columns.iter().enumerate() {
                if col.kind == column::Integrality::Integer {
                    let v = int_vals.get(idx).copied().unwrap_or(0);
                    full.push(BigRational::from_integer(BigInt::from(v)));
                } else {
                    let Some(slot) = cont_slot.get(idx).copied().flatten() else {
                        return ContinuousResult::Incomplete;
                    };
                    let Some(lv) = lp_vars.get(slot).copied() else {
                        return ContinuousResult::Incomplete;
                    };
                    let Some(r) = sol.primal(lv) else {
                        return ContinuousResult::Incomplete;
                    };
                    full.push(r.to_big());
                }
            }
            ContinuousResult::Optimal(full)
        }
        lp::Status::Infeasible => ContinuousResult::Infeasible,
        _ => ContinuousResult::Incomplete,
    }
}

fn check_integer_only_constraints(milp: &SmallMilp, int_vals: &[i64]) -> bool {
    for card in &milp.cardinalities {
        if !eval_cardinality(card, int_vals) {
            return false;
        }
    }
    true
}

fn check_integer_assignment(milp: &SmallMilp, values: &[i64]) -> bool {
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

fn eval_indicator_integer(ind: &IndicatorSpec, values: &[i64]) -> bool {
    let lit_val = values.get(ind.literal).copied().unwrap_or(0);
    let active = match ind.active_on {
        model::ActiveOn::Zero => lit_val == 0,
        model::ActiveOn::One => lit_val == 1,
        _ => unreachable!("unexpected ActiveOn variant"),
    };
    let payload_holds = range_holds_i128(ind.range, eval_terms_i128(&ind.terms, values));
    match ind.mode {
        model::IndicatorMode::If => !active || payload_holds,
        model::IndicatorMode::OnlyIf => !payload_holds || active,
        model::IndicatorMode::Iff => active == payload_holds,
        _ => unreachable!("unexpected IndicatorMode variant"),
    }
}

fn eval_cardinality(card: &CardinalitySpec, values: &[i64]) -> bool {
    let sum: i128 = card
        .vars
        .iter()
        .map(|&idx| i128::from(values.get(idx).copied().unwrap_or(0)))
        .sum();
    let rhs = i128::from(card.rhs);
    match card.sense {
        model::CardinalitySense::AtMost => sum <= rhs,
        model::CardinalitySense::AtLeast => sum >= rhs,
        model::CardinalitySense::Equal => sum == rhs,
        _ => false,
    }
}

fn eval_terms_i128(terms: &[(usize, i64)], values: &[i64]) -> i128 {
    terms.iter().fold(0_i128, |acc, &(col, coeff)| {
        let v = values.get(col).copied().unwrap_or(0);
        acc + i128::from(coeff) * i128::from(v)
    })
}

fn eval_obj_i128(spec: &ObjectiveSpec, values: &[i64]) -> i128 {
    eval_terms_i128(&spec.terms, values) + i128::from(spec.offset)
}

fn eval_obj_rational(spec: &ObjectiveSpec, values: &[BigRational]) -> BigRational {
    let mut sum = BigRational::from_integer(BigInt::from(spec.offset));
    for &(col, coeff) in &spec.terms {
        if let Some(xv) = values.get(col) {
            sum += xv * BigRational::from_integer(BigInt::from(coeff));
        }
    }
    sum
}

fn compare_ties_i64(milp: &SmallMilp, a: &[i64], b: &[i64]) -> Ordering {
    for tie in &milp.ties {
        let va = a.get(tie.var).copied().unwrap_or(0);
        let vb = b.get(tie.var).copied().unwrap_or(0);
        let ord = match tie.direction {
            model::TieDirection::Minimize => va.cmp(&vb),
            model::TieDirection::Maximize => vb.cmp(&va),
            _ => Ordering::Equal,
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn range_holds_i128(range: domain::Range, activity: i128) -> bool {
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

fn advance_assignment(values: &mut [i64], cols: &[usize], specs: &[ColumnSpec]) -> bool {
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

/// Exact bound specification for independent LP solution/Farkas/ray checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpBoundCheck {
    Bounded { lower: i64, upper: i64 },
    AtLeast(i64),
    AtMost(i64),
    Free,
}

/// Independently verifies an optimal [`lp::LpSolution`] (primals, objective, safe bound, dual
/// signs, reduced costs, and complementary slackness) in exact [`BigRational`] arithmetic.
pub fn verify_lp_optimal(
    sense: model::Sense,
    bounds: &[LpBoundCheck],
    rows: &[RowSpec],
    costs: &[i64],
    vars: &[lp::Var],
    row_handles: &[lp::Row],
    sol: &lp::LpSolution,
) -> Result<(), String> {
    let obj = sol.objective().ok_or("optimal LP missing objective")?;
    let safe = sol
        .safe_dual_bound()
        .ok_or("optimal LP missing safe dual bound")?;
    let bound_ok = match sense {
        model::Sense::Minimize => safe <= obj,
        model::Sense::Maximize => safe >= obj,
        _ => unreachable!("unexpected Sense variant"),
    };
    if !bound_ok {
        return Err(format!(
            "optimal LP safe dual bound {safe} contradicts {sense:?} objective {obj}"
        ));
    }

    let mut x = Vec::with_capacity(vars.len());
    for (&v, &b) in vars.iter().zip(bounds) {
        let val = sol
            .primal(v)
            .ok_or_else(|| format!("missing primal for var {}", v.index()))?;
        let r = val.to_big();
        match b {
            LpBoundCheck::Bounded { lower, upper } => {
                if r < BigRational::from_integer(BigInt::from(lower))
                    || r > BigRational::from_integer(BigInt::from(upper))
                {
                    return Err(format!(
                        "primal x[{}] = {r} outside [{lower}, {upper}]",
                        v.index()
                    ));
                }
            }
            LpBoundCheck::AtLeast(lo) => {
                if r < BigRational::from_integer(BigInt::from(lo)) {
                    return Err(format!("primal x[{}] = {r} < {lo}", v.index()));
                }
            }
            LpBoundCheck::AtMost(hi) => {
                if r > BigRational::from_integer(BigInt::from(hi)) {
                    return Err(format!("primal x[{}] = {r} > {hi}", v.index()));
                }
            }
            LpBoundCheck::Free => {}
        }
        x.push(r);
    }

    for (idx, row) in rows.iter().enumerate() {
        let mut act = BigRational::zero();
        for &(col, coeff) in &row.terms {
            if let Some(xv) = x.get(col) {
                act += xv * BigRational::from_integer(BigInt::from(coeff));
            }
        }
        let ok = match row.range {
            domain::Range::Equal(v) => act == BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtLeast(v) => act >= BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtMost(v) => act <= BigRational::from_integer(BigInt::from(v)),
            domain::Range::Between(b) => {
                act >= BigRational::from_integer(BigInt::from(b.lower()))
                    && act <= BigRational::from_integer(BigInt::from(b.upper()))
            }
        };
        if !ok {
            return Err(format!("row {idx} activity {act} violates {:?}", row.range));
        }
    }

    let mut exact_obj = BigRational::zero();
    for (xv, &cost) in x.iter().zip(costs) {
        exact_obj += xv * BigRational::from_integer(BigInt::from(cost));
    }
    if exact_obj != obj.to_big() {
        return Err(format!(
            "exact c^T x = {exact_obj} != claimed objective {}",
            obj.to_big()
        ));
    }

    let duals_populated = row_handles
        .iter()
        .any(|&rh| sol.dual(rh).is_some_and(|v| !v.is_zero()));
    let rcs_populated = vars
        .iter()
        .any(|&v| sol.reduced_cost(v).is_some_and(|r| !r.is_zero()));
    if !duals_populated && !rcs_populated {
        return Ok(());
    }

    let sign = if sense == model::Sense::Maximize {
        BigInt::from(-1)
    } else {
        BigInt::from(1)
    };
    let mut y_min = Vec::with_capacity(row_handles.len());
    for (&rh, row) in row_handles.iter().zip(rows) {
        let Some(dv) = sol.dual(rh) else {
            return Ok(());
        };
        let y_i = dv.to_big() * BigRational::from_integer(sign.clone());
        let sign_ok = match row.range {
            domain::Range::AtLeast(_) => !y_i.is_negative(),
            domain::Range::AtMost(_) => !y_i.is_positive(),
            domain::Range::Equal(_) | domain::Range::Between(_) => true,
        };
        if !sign_ok {
            return Err(format!(
                "dual y[{}] = {y_i} has wrong sign for {:?}",
                rh.index(),
                row.range
            ));
        }
        y_min.push(y_i);
    }

    let mut d_exact: Vec<BigRational> = costs
        .iter()
        .map(|&c| BigRational::from_integer(BigInt::from(c) * &sign))
        .collect();
    for (row, y_i) in rows.iter().zip(&y_min) {
        if y_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = d_exact.get_mut(col) {
                *slot -= y_i * BigRational::from_integer(BigInt::from(coeff));
            }
        }
    }

    for (col, (&v, &b)) in vars.iter().zip(bounds).enumerate() {
        let Some(d_calc) = d_exact.get(col) else {
            continue;
        };
        if let Some(rc) = sol.reduced_cost(v) {
            let claimed_rc = rc.to_big() * BigRational::from_integer(sign.clone());
            if *d_calc != claimed_rc {
                return Err(format!(
                    "reduced cost mismatch on col {col}: computed {d_calc} != claimed {claimed_rc}"
                ));
            }
        }
        let Some(xv) = x.get(col) else {
            continue;
        };
        let (has_lo, lo_val, has_hi, hi_val) = match b {
            LpBoundCheck::Bounded { lower, upper } => (true, lower, true, upper),
            LpBoundCheck::AtLeast(lo) => (true, lo, false, 0),
            LpBoundCheck::AtMost(hi) => (false, 0, true, hi),
            LpBoundCheck::Free => (false, 0, false, 0),
        };
        if d_calc.is_positive()
            && (!has_lo || *xv != BigRational::from_integer(BigInt::from(lo_val)))
        {
            return Err(format!(
                "col {col} has positive reduced cost {d_calc} away from lower bound"
            ));
        }
        if d_calc.is_negative()
            && (!has_hi || *xv != BigRational::from_integer(BigInt::from(hi_val)))
        {
            return Err(format!(
                "col {col} has negative reduced cost {d_calc} away from upper bound"
            ));
        }
    }

    Ok(())
}

/// Independently verifies an infeasible [`lp::LpSolution`]'s [`lp::FarkasProof`] in exact
/// [`BigRational`] arithmetic.
pub fn verify_lp_infeasible(
    bounds: &[LpBoundCheck],
    rows: &[RowSpec],
    row_handles: &[lp::Row],
    sol: &lp::LpSolution,
) -> Result<(), String> {
    let farkas = sol.farkas().ok_or("infeasible LP missing FarkasProof")?;
    let claimed_margin = farkas.margin().to_big();
    if !claimed_margin.is_positive() {
        return Err(format!("Farkas margin is not positive: {claimed_margin}"));
    }

    let mut v = vec![BigRational::zero(); row_handles.len()];
    for &(rh, ref mult) in farkas.multipliers() {
        let slot = v
            .get_mut(rh.index())
            .ok_or_else(|| format!("Farkas row {} out of range", rh.index()))?;
        *slot += mult.to_big();
    }

    let mut row_part = BigRational::zero();
    for (idx, (row, v_i)) in rows.iter().zip(&v).enumerate() {
        if v_i.is_zero() {
            continue;
        }
        let side = if v_i.is_positive() {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtLeast(b) => b,
                domain::Range::Between(b) => b.lower(),
                domain::Range::AtMost(_) => {
                    return Err(format!(
                        "Farkas multiplier v[{idx}] > 0 uses missing lower bound"
                    ));
                }
            }
        } else {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtMost(b) => b,
                domain::Range::Between(b) => b.upper(),
                domain::Range::AtLeast(_) => {
                    return Err(format!(
                        "Farkas multiplier v[{idx}] < 0 uses missing upper bound"
                    ));
                }
            }
        };
        row_part += v_i * BigRational::from_integer(BigInt::from(side));
    }

    let mut col_coeff = vec![BigRational::zero(); bounds.len()];
    for (row, v_i) in rows.iter().zip(&v) {
        if v_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = col_coeff.get_mut(col) {
                *slot -= v_i * BigRational::from_integer(BigInt::from(coeff));
            }
        }
    }

    let mut col_part = BigRational::zero();
    for (col, (d_j, &b)) in col_coeff.iter().zip(bounds).enumerate() {
        if d_j.is_zero() {
            continue;
        }
        let side = if d_j.is_positive() {
            match b {
                LpBoundCheck::Bounded { lower, .. } | LpBoundCheck::AtLeast(lower) => lower,
                LpBoundCheck::AtMost(_) | LpBoundCheck::Free => {
                    return Err(format!("Farkas col {col} uses free lower side"));
                }
            }
        } else {
            match b {
                LpBoundCheck::Bounded { upper, .. } | LpBoundCheck::AtMost(upper) => upper,
                LpBoundCheck::AtLeast(_) | LpBoundCheck::Free => {
                    return Err(format!("Farkas col {col} uses free upper side"));
                }
            }
        };
        col_part += d_j * BigRational::from_integer(BigInt::from(side));
    }

    let margin = row_part + col_part;
    if !margin.is_positive() {
        return Err(format!("exact Farkas evaluation {margin} is not positive"));
    }

    Ok(())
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
    let mut any_nonzero = false;
    let mut steps = vec![0_i128; vars.len()];
    for (slot, &v) in vars.iter().enumerate() {
        let s = ray.step(v);
        if s != 0 {
            any_nonzero = true;
        }
        if let Some(dst) = steps.get_mut(slot) {
            *dst = s;
        }
    }
    if !any_nonzero {
        return Err("recession ray is identically zero".to_owned());
    }

    for (idx, (&step, &b)) in steps.iter().zip(bounds).enumerate() {
        match b {
            LpBoundCheck::Bounded { .. } if step != 0 => {
                return Err(format!("ray moves bounded var {idx} by {step}"));
            }
            LpBoundCheck::AtLeast(_) if step < 0 => {
                return Err(format!("ray violates lower bound on var {idx} ({step})"));
            }
            LpBoundCheck::AtMost(_) if step > 0 => {
                return Err(format!("ray violates upper bound on var {idx} ({step})"));
            }
            _ => {}
        }
    }

    for (ridx, row) in rows.iter().enumerate() {
        let act: i128 = row
            .terms
            .iter()
            .map(|&(c, coeff)| i128::from(coeff) * steps.get(c).copied().unwrap_or(0))
            .sum();
        let ok = match row.range {
            domain::Range::Equal(_) => act == 0,
            domain::Range::AtLeast(_) => act >= 0,
            domain::Range::AtMost(_) => act <= 0,
            domain::Range::Between(_) => act == 0,
        };
        if !ok {
            return Err(format!(
                "ray row {ridx} activity {act} violates {:?}",
                row.range
            ));
        }
    }

    let obj_slope: i128 = costs
        .iter()
        .enumerate()
        .map(|(c, &cost)| i128::from(cost) * steps.get(c).copied().unwrap_or(0))
        .sum();
    let improves = match sense {
        model::Sense::Minimize => obj_slope < 0,
        model::Sense::Maximize => obj_slope > 0,
        _ => unreachable!("unexpected Sense variant"),
    };
    if !improves {
        return Err(format!(
            "ray objective slope {obj_slope} does not strictly improve {sense:?}"
        ));
    }

    Ok(())
}
