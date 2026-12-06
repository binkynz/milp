//! Independent exact LP verification backed by [`milp_exact::dixon`] and exact dyadic/rational
//! arithmetic.
//!
//! Verifies LP optimality (within scaled engine tolerances and exact rational basis optimality),
//! bit-exact safe dual lower bounds, Farkas infeasibility certificates, and improving recession
//! rays for both boxed and free-side steered models.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, and Daniel G. Espinoza (2007), "Exact
//!   solutions to linear programming problems", Operations Research Letters 35(6):693-699.
//! - Thorsten Koch (2004), "The final NETLIB-LP results", Operations Research Letters
//!   32(2):138-142.
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{domain, raw};
use milp_exact::{decimal, rational};

use crate::checker::{self, lp_tolerances, lp_vertex};

#[derive(Clone, Copy, Debug)]
pub(super) struct ExtractedTerm {
    pub(super) column: u32,
    pub(super) value: i64,
}

#[derive(Clone, Debug)]
pub(super) struct ExtractedRow {
    pub(super) terms: Vec<ExtractedTerm>,
    pub(super) range: domain::Range,
}

#[derive(Clone, Debug)]
pub(super) struct ExtractedLp {
    pub(super) columns: Vec<(i64, i64)>,
    pub(super) rows: Vec<ExtractedRow>,
    pub(super) objective_terms: Vec<ExtractedTerm>,
}

impl ExtractedLp {
    fn from_raw(model: &raw::RawModel, objective: usize) -> Result<ExtractedLp, checker::Failure> {
        let mut columns = Vec::with_capacity(model.columns.len());
        for col in &model.columns {
            let lo = col
                .bounds
                .lower()
                .ok_or(checker::Failure::Shape)
                .and_then(decimal_to_i64)?;
            let hi = col
                .bounds
                .upper()
                .ok_or(checker::Failure::Shape)
                .and_then(decimal_to_i64)?;
            columns.push((lo, hi));
        }

        let mut rows = Vec::with_capacity(model.rows.len());
        for row in &model.rows {
            let mut terms = Vec::with_capacity(row.terms.len());
            for (c, d) in &row.terms {
                let column = u32::try_from(*c).map_err(|_| checker::Failure::Shape)?;
                let value = decimal_to_i64(d)?;
                terms.push(ExtractedTerm { column, value });
            }
            let range = match (row.lower.as_ref(), row.upper.as_ref()) {
                (Some(lo), Some(hi)) => {
                    let lo_i = decimal_to_i64(lo)?;
                    let hi_i = decimal_to_i64(hi)?;
                    if lo_i == hi_i {
                        domain::Range::Equal(lo_i)
                    } else {
                        domain::Range::between(lo_i, hi_i).map_err(|_| checker::Failure::Shape)?
                    }
                }
                (Some(lo), None) => domain::Range::AtLeast(decimal_to_i64(lo)?),
                (None, Some(hi)) => domain::Range::AtMost(decimal_to_i64(hi)?),
                (None, None) => return Err(checker::Failure::Shape),
            };
            rows.push(ExtractedRow { terms, range });
        }

        let obj = model
            .objectives
            .get(objective)
            .ok_or(checker::Failure::Shape)?;
        let mut objective_terms = Vec::with_capacity(obj.terms.len());
        for (c, d) in &obj.terms {
            let column = u32::try_from(*c).map_err(|_| checker::Failure::Shape)?;
            let raw_val = decimal_to_i64(d)?;
            let value = match obj.sense {
                raw::RawSense::Minimize => raw_val,
                raw::RawSense::Maximize => raw_val.checked_neg().ok_or(checker::Failure::Shape)?,
            };
            objective_terms.push(ExtractedTerm { column, value });
        }

        Ok(ExtractedLp {
            columns,
            rows,
            objective_terms,
        })
    }
}

fn decimal_to_i64(d: &decimal::Decimal) -> Result<i64, checker::Failure> {
    let r = d.rational();
    if !r.is_integer() {
        return Err(checker::Failure::Shape);
    }

    r.numer().to_i64().ok_or(checker::Failure::Shape)
}

/// Independent exact LP checker sharing no numerical state with the LP engine.
#[derive(Clone, Debug)]
pub struct LpChecker {
    lp: ExtractedLp,
    costs: Vec<BigRational>,
    boxes: lp_tolerances::Boxes,
    scale: lp_tolerances::Scale,
}

impl LpChecker {
    const PRIMAL_FEASIBILITY: i64 = 10_000_000;
    const DUAL_FEASIBILITY: i64 = 10_000_000;
    const SAFETY: i64 = 10;
    const TOLERANCE_FACTOR: u64 = 1_000_000;

    /// Builds an exact checker for a fully boxed [`raw::RawModel`].
    pub fn new(model: &raw::RawModel, objective: usize) -> Result<LpChecker, checker::Failure> {
        let lp = ExtractedLp::from_raw(model, objective)?;
        let boxes = lp_tolerances::Boxes::new(&lp)?;
        LpChecker::assembled(lp, &[], boxes)
    }

    /// Builds an exact checker for a model whose free column sides (`free` per column as
    /// `(free_lower, free_upper)`) are represented as steering sides at `±2^53`.
    pub fn steered(
        model: &raw::RawModel,
        objective: usize,
        free: &[(bool, bool)],
    ) -> Result<LpChecker, checker::Failure> {
        let lp = ExtractedLp::from_raw(model, objective)?;
        let boxes = lp_tolerances::Boxes::steered(&lp, free)?;
        LpChecker::assembled(lp, free, boxes)
    }

    fn assembled(
        lp: ExtractedLp,
        free: &[(bool, bool)],
        boxes: lp_tolerances::Boxes,
    ) -> Result<LpChecker, checker::Failure> {
        let mut costs = vec![BigRational::zero(); lp.columns.len()];
        for term in &lp.objective_terms {
            *costs
                .get_mut(term.column as usize)
                .ok_or(checker::Failure::Shape)? = rational::Rational::integer(term.value);
        }
        let scale = lp_tolerances::Scale::new(&lp, free);

        Ok(LpChecker {
            lp,
            costs,
            boxes,
            scale,
        })
    }

    /// Replaces column and row boxes (e.g., at a branch-and-bound node).
    pub fn with_boxes(
        self,
        columns: Vec<(i64, i64)>,
        rows: Vec<(i64, i64)>,
    ) -> Result<LpChecker, checker::Failure> {
        let boxes = self.boxes.replaced(columns, rows)?;
        Ok(LpChecker { boxes, ..self })
    }

    /// Returns clipped row bounds `(lower, upper)`.
    pub fn rows(&self) -> &[(i64, i64)] {
        &self.boxes.rows
    }

    /// Returns per-row steering flags `(lower, upper)` when constructed via [`LpChecker::steered`].
    pub fn row_steering(&self) -> Vec<(bool, bool)> {
        let n = self.boxes.columns.len();
        self.boxes.steering.as_ref().map_or_else(Vec::new, |st| {
            (0..self.boxes.rows.len())
                .map(|r| st.sides(n + r))
                .collect()
        })
    }

    /// Verifies an optimal LP claim against exact scaled primal, dual, reduced-cost, and
    /// a-posteriori duality-gap tolerances.
    pub fn optimal(&self, claim: &checker::Claim) -> Result<checker::Report, checker::Failure> {
        let n = self.boxes.columns.len();
        let m = self.boxes.rows.len();
        if claim.iterate.x.len() != n
            || claim.iterate.d.len() != n
            || claim.basis.columns.len() != n
            || claim.iterate.y.len() != m
            || claim.basis.rows.len() != m
        {
            return Err(checker::Failure::Shape);
        }

        if self.costs.iter().all(BigRational::is_integer) {
            return self.optimal_dyadic(claim);
        }

        self.optimal_rational(claim)
    }

    /// Verifies the claimed exact safe dual lower bound against exact weak-duality evaluation of
    /// its multipliers and optional reference optimum.
    pub fn safe(
        &self,
        claim: &checker::Claim,
        optimum: Option<&BigRational>,
    ) -> Result<BigRational, checker::Failure> {
        let claimed = claim
            .certificate
            .bound
            .as_ref()
            .ok_or(checker::Failure::Shape)?;
        let mut y = self.expand_multipliers(&claim.certificate.multipliers)?;
        for (row, value) in &claim.certificate.correction {
            *y.get_mut(*row as usize).ok_or(checker::Failure::Shape)? += value;
        }
        let exact = self.proven_for(&y, &self.costs)?;

        let valid = match claim.certificate.bound_kind {
            checker::BoundKind::Exact => *claimed == exact,
            checker::BoundKind::Floored => *claimed <= exact,
        };
        if !valid {
            return Err(checker::Failure::SafeMismatch {
                claimed: claimed.to_f64().unwrap_or(f64::NAN),
                exact: exact.to_f64().unwrap_or(f64::NAN),
            });
        }
        if let Some(opt) = optimum.filter(|opt| exact > **opt) {
            return Err(checker::Failure::SafeAboveOptimum {
                bound: exact.to_f64().unwrap_or(f64::NAN),
                optimum: opt.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(claimed.clone())
    }

    /// Solves the claimed basis `(B x_B = b, B^T y = c_B)` in exact rationals (via
    /// [`milp_exact::dixon::solve_pair_i64_scaled`] with Markowitz Gaussian elimination fallback)
    /// and returns `Ok(Some(exact_objective))` when the basis is exactly primal and dual feasible.
    pub fn optimum(&self, claim: &checker::Claim) -> Result<Option<BigRational>, checker::Failure> {
        lp_vertex::Vertex {
            rows: &self.lp.rows,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum(claim)
    }

    /// Solves the claimed basis `(B x_B = b, B^T y = c_B)` in exact rationals and returns
    /// `Ok(Some((exact_objective, primals)))` when the basis is exactly primal and dual feasible.
    pub fn optimum_with_primals(
        &self,
        claim: &checker::Claim,
    ) -> Result<Option<(BigRational, Vec<BigRational>)>, checker::Failure> {
        lp_vertex::Vertex {
            rows: &self.lp.rows,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum_with_primals(claim)
    }

    /// Like [`LpChecker::optimum_with_primals`], returning common-denominator integer numerators
    /// `(obj_num, primal_nums, common_den)` without per-coordinate rational reductions.
    pub fn optimum_scaled_with_primals(
        &self,
        claim: &checker::Claim,
    ) -> Result<Option<(BigInt, Vec<BigInt>, BigInt)>, checker::Failure> {
        lp_vertex::Vertex {
            rows: &self.lp.rows,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum_scaled_with_primals(claim)
    }

    /// Evaluates a safe dual lower bound from exact dyadic row multipliers.
    pub fn evaluate(
        &self,
        multipliers: &[checker::Multiplier],
    ) -> Result<BigRational, checker::Failure> {
        let y = self.expand_multipliers(multipliers)?;
        self.proven_for(&y, &self.costs)
    }

    /// Verifies a Farkas infeasibility proof from exact dyadic row multipliers, returning the
    /// strictly positive contradiction margin.
    pub fn farkas(
        &self,
        multipliers: &[checker::Multiplier],
    ) -> Result<BigRational, checker::Failure> {
        let v = self.expand_multipliers(multipliers)?;
        let zero = vec![BigRational::zero(); self.boxes.columns.len()];
        let margin = self.proven_for(&v, &zero)?;
        if !margin.is_positive() {
            return Err(checker::Failure::NotInfeasible {
                margin: margin.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(margin)
    }

    /// Verifies an exact recession ray `(column, delta)` proving unboundedness of the free LP:
    /// nonzero direction moving only toward free sides, preserving all row bounds, and strictly
    /// decreasing the objective.
    pub fn ray(&self, entries: &[(usize, BigRational)]) -> Result<BigRational, checker::Failure> {
        let n = self.boxes.columns.len();
        let mut dir = vec![BigRational::zero(); n];
        for (col, val) in entries {
            *dir.get_mut(*col).ok_or(checker::Failure::Shape)? += val;
        }
        if dir.iter().all(BigRational::is_zero) {
            return Err(checker::Failure::InvalidRay {
                reason: "zero direction".to_owned(),
            });
        }
        for (col, delta) in dir.iter().enumerate() {
            let (free_lo, free_hi) = self.boxes.sides(col);
            if delta.is_positive() && !free_hi {
                return Err(checker::Failure::InvalidRay {
                    reason: format!("column {col} has finite upper bound"),
                });
            }
            if delta.is_negative() && !free_lo {
                return Err(checker::Failure::InvalidRay {
                    reason: format!("column {col} has finite lower bound"),
                });
            }
        }
        let act = self.activity_rational(&dir);
        for (r, moved) in act.iter().enumerate() {
            let (free_lo, free_hi) = self.boxes.sides(n + r);
            let (written_lo, written_hi) = self.boxes.written(n + r);
            let has_lo = !free_lo || written_lo.is_some();
            let has_hi = !free_hi || written_hi.is_some();
            if moved.is_negative() && has_lo {
                return Err(checker::Failure::InvalidRay {
                    reason: format!("row {r} moves negatively against lower side"),
                });
            }
            if moved.is_positive() && has_hi {
                return Err(checker::Failure::InvalidRay {
                    reason: format!("row {r} moves positively against upper side"),
                });
            }
        }
        let slope = rational::Rational::dot(&self.costs, &dir);
        if !slope.is_negative() {
            return Err(checker::Failure::InvalidRay {
                reason: format!("objective slope {slope} is not strictly negative"),
            });
        }

        Ok(slope)
    }

    fn optimal_dyadic(&self, claim: &checker::Claim) -> Result<checker::Report, checker::Failure> {
        let x = rational::Dyadic::floats(&claim.iterate.x).ok_or(checker::Failure::NotFinite)?;
        let y = rational::Dyadic::floats(&claim.iterate.y).ok_or(checker::Failure::NotFinite)?;
        let claimed_d =
            rational::Dyadic::floats(&claim.iterate.d).ok_or(checker::Failure::NotFinite)?;

        let y_shift = rational::Dyadic::common_shift(&y);
        let y_int: Vec<BigInt> = y.iter().map(|v| v.scaled_to(y_shift)).collect();
        let Some(d_num) = self.reduced_dyadic(&y_int, y_shift) else {
            return self.optimal_rational(claim);
        };
        let activity = self.activity_dyadic(&x);
        let mut delta = BigRational::zero();

        for (col, (((((&value, d), &claimed), &status), &(lower, upper)), &col_scale)) in x
            .iter()
            .zip(&d_num)
            .zip(&claimed_d)
            .zip(&claim.basis.columns)
            .zip(&self.boxes.columns)
            .zip(&self.scale.columns)
            .enumerate()
        {
            let primal_exp = lp_tolerances::Scale::primal_column(col_scale);
            let dual_exp = self.scale.objective - col_scale;
            let (diff_num, diff_shift) = lp_tolerances::reduced_diff(d, y_shift, claimed);
            if rational::Dyadic::exceeds_scaled_unit(
                &diff_num,
                diff_shift,
                Self::TOLERANCE_FACTOR,
                dual_exp,
            ) {
                let exact = rational::Dyadic::from_bigint_shifted(d.clone(), y_shift);
                return Err(checker::Failure::ReducedCost {
                    column: col,
                    claimed: claimed.to_rational().to_f64().unwrap_or(f64::NAN),
                    exact: exact.to_f64().unwrap_or(f64::NAN),
                });
            }
            if let Some(share) = lp_tolerances::measure_column_dyadic(
                value,
                (d, y_shift),
                status,
                (lower, upper),
                (primal_exp, dual_exp),
                Self::TOLERANCE_FACTOR,
            )
            .map_err(|v| v.at(checker::Target::Column(col)))?
            {
                delta += share;
            }
        }

        for (r, ((((act, y_i), &status), (&(lower, upper), &row_scale)), &primal_exp)) in activity
            .iter()
            .zip(&y_int)
            .zip(&claim.basis.rows)
            .zip(self.boxes.rows.iter().zip(&self.scale.rows))
            .zip(&self.scale.primal_rows)
            .enumerate()
        {
            let dual_exp = self.scale.objective - row_scale;
            if let Some(share) = lp_tolerances::measure_scaled_dyadic(
                (&act.0, act.1),
                (y_i, y_shift),
                status,
                (lower, upper),
                (primal_exp, dual_exp),
                Self::TOLERANCE_FACTOR,
            )
            .map_err(|v| v.at(checker::Target::Row(r)))?
            {
                delta += share;
            }
        }

        let x_shift = rational::Dyadic::common_shift(&x);
        let mut obj_acc = BigInt::zero();
        for (cost, &val) in self.costs.iter().zip(&x) {
            if cost.is_zero() || val.mantissa == 0 {
                continue;
            }
            obj_acc += cost.numer() * val.scaled_to(x_shift);
        }
        let objective = rational::Dyadic::from_bigint_shifted(obj_acc, x_shift);
        let bound = self.boxes.bound_dyadic(&y_int, &d_num, y_shift);
        let gap = &objective - &bound;
        if gap.abs() > delta {
            return Err(checker::Failure::Gap {
                gap: gap.to_f64().unwrap_or(f64::NAN),
                delta: delta.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(checker::Report {
            objective,
            bound,
            delta,
        })
    }

    fn optimal_rational(
        &self,
        claim: &checker::Claim,
    ) -> Result<checker::Report, checker::Failure> {
        let x = rational::Rational::floats(&claim.iterate.x).ok_or(checker::Failure::NotFinite)?;
        let y = rational::Rational::floats(&claim.iterate.y).ok_or(checker::Failure::NotFinite)?;
        let claimed_d =
            rational::Rational::floats(&claim.iterate.d).ok_or(checker::Failure::NotFinite)?;
        let activity = self.activity_rational(&x);
        let d = self.reduced_rational(&y, &self.costs);
        let mut delta = BigRational::zero();

        for (col, (((((val, d_val), claimed), &status), &(lower, upper)), &col_scale)) in x
            .iter()
            .zip(&d)
            .zip(&claimed_d)
            .zip(&claim.basis.columns)
            .zip(&self.boxes.columns)
            .zip(&self.scale.columns)
            .enumerate()
        {
            let primal_tol = rational::Rational::scaled(
                Self::SAFETY,
                Self::PRIMAL_FEASIBILITY,
                lp_tolerances::Scale::primal_column(col_scale),
            );
            let dual_tol = rational::Rational::scaled(
                Self::SAFETY,
                Self::DUAL_FEASIBILITY,
                self.scale.objective - col_scale,
            );
            if (d_val - claimed).abs() > dual_tol {
                return Err(checker::Failure::ReducedCost {
                    column: col,
                    claimed: claimed.to_f64().unwrap_or(f64::NAN),
                    exact: d_val.to_f64().unwrap_or(f64::NAN),
                });
            }
            delta += lp_tolerances::measure_rational(
                val,
                d_val,
                status,
                (lower, upper),
                (&primal_tol, &dual_tol),
            )
            .map_err(|v| v.at(checker::Target::Column(col)))?;
        }

        for (r, ((((val, y_val), &status), (&(lower, upper), &row_scale)), &primal_exp)) in activity
            .iter()
            .zip(&y)
            .zip(&claim.basis.rows)
            .zip(self.boxes.rows.iter().zip(&self.scale.rows))
            .zip(&self.scale.primal_rows)
            .enumerate()
        {
            let primal_tol =
                rational::Rational::scaled(Self::SAFETY, Self::PRIMAL_FEASIBILITY, primal_exp);
            let dual_tol = rational::Rational::scaled(
                Self::SAFETY,
                Self::DUAL_FEASIBILITY,
                self.scale.objective - row_scale,
            );
            delta += lp_tolerances::measure_rational(
                val,
                y_val,
                status,
                (lower, upper),
                (&primal_tol, &dual_tol),
            )
            .map_err(|v| v.at(checker::Target::Row(r)))?;
        }

        let objective = rational::Rational::dot(&self.costs, &x);
        let bound = self.boxes.bound(&y, &d);
        let gap = &objective - &bound;
        if gap.abs() > delta {
            return Err(checker::Failure::Gap {
                gap: gap.to_f64().unwrap_or(f64::NAN),
                delta: delta.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(checker::Report {
            objective,
            bound,
            delta,
        })
    }

    fn proven_for(
        &self,
        y: &[BigRational],
        costs: &[BigRational],
    ) -> Result<BigRational, checker::Failure> {
        if let Some((y_int, d_num, common_den)) = self.reduced_numerators(y, costs) {
            return self.boxes.proven_scaled(&y_int, &d_num, &common_den);
        }
        let d = self.reduced_rational(y, costs);
        self.boxes.proven(y, &d)
    }

    fn expand_multipliers(
        &self,
        mults: &[checker::Multiplier],
    ) -> Result<Vec<BigRational>, checker::Failure> {
        let mut y = vec![BigRational::zero(); self.boxes.rows.len()];
        for m in mults {
            let power = BigInt::from(2).pow(u32::from(m.exponent.unsigned_abs()));
            let numer = BigInt::from(m.numerator);
            let value = if m.exponent >= 0 {
                BigRational::new(numer, power)
            } else {
                BigRational::from_integer(numer * power)
            };
            *y.get_mut(m.row as usize).ok_or(checker::Failure::Shape)? += value;
        }

        Ok(y)
    }

    fn activity_rational(&self, x: &[BigRational]) -> Vec<BigRational> {
        let common_den = rational::Rational::common_denom(x.iter());
        let x_int: Vec<BigInt> = x
            .iter()
            .map(|v| rational::Rational::scale_to(v, &common_den))
            .collect();
        self.lp
            .rows
            .iter()
            .map(|row| {
                let mut sum = BigInt::zero();
                for term in &row.terms {
                    if let Some(val) = x_int.get(term.column as usize)
                        && !val.is_zero()
                    {
                        sum += val * term.value;
                    }
                }
                if sum.is_zero() {
                    BigRational::zero()
                } else if common_den.is_one() {
                    BigRational::from_integer(sum)
                } else {
                    BigRational::new(sum, common_den.clone())
                }
            })
            .collect()
    }

    fn activity_dyadic(&self, x: &[rational::Dyadic]) -> Vec<(BigInt, u32)> {
        self.lp
            .rows
            .iter()
            .map(|row| {
                let row_shift = row
                    .terms
                    .iter()
                    .filter(|t| t.value != 0)
                    .filter_map(|t| x.get(t.column as usize))
                    .filter(|d| d.mantissa != 0 && d.exponent < 0)
                    .map(|d| d.exponent.unsigned_abs())
                    .max()
                    .unwrap_or(0);
                let mut small = 0_i128;
                let mut big: Option<BigInt> = None;
                for term in &row.terms {
                    if term.value == 0 {
                        continue;
                    }
                    let Some(&d) = x.get(term.column as usize) else {
                        continue;
                    };
                    if d.mantissa == 0 {
                        continue;
                    }
                    let left =
                        u32::try_from(i64::from(d.exponent) + i64::from(row_shift)).unwrap_or(0);
                    if big.is_none()
                        && left <= 60
                        && let Some(shifted) = i128::from(d.mantissa).checked_shl(left)
                        && let Some(prod) = shifted.checked_mul(i128::from(term.value))
                        && let Some(next) = small.checked_add(prod)
                    {
                        small = next;
                    } else {
                        let acc = big.get_or_insert_with(|| BigInt::from(small));
                        let scaled = d.scaled_to(row_shift);
                        match term.value {
                            1 => *acc += scaled,
                            -1 => *acc -= scaled,
                            v => *acc += scaled * v,
                        }
                    }
                }
                let sum = big.unwrap_or_else(|| BigInt::from(small));
                if sum.is_zero() {
                    (sum, 0)
                } else {
                    (sum, row_shift)
                }
            })
            .collect()
    }

    fn reduced_dyadic(&self, y_int: &[BigInt], y_shift: u32) -> Option<Vec<BigInt>> {
        if !self.costs.iter().all(BigRational::is_integer) {
            return None;
        }
        let mut d_num: Vec<BigInt> = self
            .costs
            .iter()
            .map(|c| {
                let n = c.numer();
                if n.is_zero() || y_shift == 0 {
                    n.clone()
                } else {
                    n << y_shift
                }
            })
            .collect();
        for (row, y_i) in self.lp.rows.iter().zip(y_int) {
            if y_i.is_zero() {
                continue;
            }
            for term in &row.terms {
                if let Some(slot) = d_num.get_mut(term.column as usize) {
                    match term.value {
                        0 => {}
                        1 => *slot -= y_i,
                        -1 => *slot += y_i,
                        val => *slot -= y_i * val,
                    }
                }
            }
        }

        Some(d_num)
    }

    fn reduced_numerators(
        &self,
        y: &[BigRational],
        costs: &[BigRational],
    ) -> Option<(Vec<BigInt>, Vec<BigInt>, BigInt)> {
        if !costs.iter().all(BigRational::is_integer) {
            return None;
        }
        let common_den = rational::Rational::common_denom(y.iter());
        let y_int: Vec<BigInt> = y
            .iter()
            .map(|v| rational::Rational::scale_to(v, &common_den))
            .collect();
        let shift = rational::Rational::power_of_two_shift(&common_den);
        let mut d_num: Vec<BigInt> = costs
            .iter()
            .map(|c| {
                let n = c.numer();
                if n.is_zero() || common_den.is_one() {
                    n.clone()
                } else if let Some(s) = shift {
                    n << s
                } else {
                    n * &common_den
                }
            })
            .collect();
        for (row, y_i) in self.lp.rows.iter().zip(&y_int) {
            if y_i.is_zero() {
                continue;
            }
            for term in &row.terms {
                if let Some(slot) = d_num.get_mut(term.column as usize) {
                    match term.value {
                        0 => {}
                        1 => *slot -= y_i,
                        -1 => *slot += y_i,
                        val => *slot -= y_i * val,
                    }
                }
            }
        }

        Some((y_int, d_num, common_den))
    }

    fn reduced_rational(&self, y: &[BigRational], costs: &[BigRational]) -> Vec<BigRational> {
        if let Some((_, d_num, common_den)) = self.reduced_numerators(y, costs) {
            return rational::Rational::to_rationals(&d_num, &common_den);
        }
        let mut d = costs.to_vec();
        for (row, y_i) in self.lp.rows.iter().zip(y) {
            for term in &row.terms {
                if let Some(slot) = d.get_mut(term.column as usize) {
                    *slot -= y_i * rational::Rational::integer(term.value);
                }
            }
        }

        d
    }
}
