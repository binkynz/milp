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
//! - Harry M. Markowitz (1957), "The elimination form of the inverse and its application to
//!   linear programming", Management Science 3(3):255-269.

use std::cmp::Ordering;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::dixon;
use milp_exact::rational;
use milp_format::instance;
use milp_simplex::bound::{self, correction, listing};
use milp_simplex::{basis, column, exact, row, solution};

/// Claimed LP basis, primal/dual iterate, and safe dual bound witness produced by an LP solve.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub d: Vec<f64>,
    pub columns: Vec<Status>,
    pub rows: Vec<Status>,
    pub multipliers: Vec<Multiplier>,
    /// Corrected row multipliers (possibly non-dyadic) added to `multipliers`.
    pub correction: Vec<(u32, BigRational)>,
    pub bound: Option<BigRational>,
    pub bound_kind: BoundKind,
}

/// Whether [`Claim::bound`] must match exact multiplier evaluation or may be floored from a wide
/// correction pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundKind {
    #[default]
    Exact,
    Floored,
}

/// Basis status of a structural column or logical row variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Basic,
    Lower,
    Upper,
}

/// Exact dyadic row multiplier `numerator / 2^exponent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    pub row: u32,
    pub numerator: i64,
    pub exponent: i16,
}

/// Structural column or constraint row referenced by a checker diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Column(usize),
    Row(usize),
}

/// Verification failure reported by [`LpChecker`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum Failure {
    #[error("claim dimensions do not match instance shape")]
    Shape,
    #[error("claim contains a non-finite floating-point value")]
    NotFinite,
    #[error("{target:?} is outside its bounds by {by}")]
    Primal { target: Target, by: f64 },
    #[error("{target:?} is nonbasic but {by} away from its bound")]
    Position { target: Target, by: f64 },
    #[error("{target:?} is dual infeasible by {by}")]
    Dual { target: Target, by: f64 },
    #[error("column {column} claims reduced cost {claimed}, exact c - A^T y gives {exact}")]
    ReducedCost {
        column: usize,
        claimed: f64,
        exact: f64,
    },
    #[error("duality gap {gap} exceeds a-posteriori bound {delta}")]
    Gap { gap: f64, delta: f64 },
    #[error("claimed safe bound {claimed} differs from exact evaluation {exact}")]
    SafeMismatch { claimed: f64, exact: f64 },
    #[error("safe bound {bound} lies above exact optimum {optimum}")]
    SafeAboveOptimum { bound: f64, optimum: f64 },
    #[error("claim statuses do not select exactly one basic variable per row")]
    Basis,
    #[error("claimed basis matrix is singular")]
    Singular,
    #[error("certificate picks a steering side of {target:?}, which bounds nothing")]
    OnSteering { target: Target },
    #[error("multipliers do not prove infeasibility (margin {margin})")]
    NotInfeasible { margin: f64 },
    #[error("ray does not prove unboundedness: {reason}")]
    InvalidRay { reason: String },
}

/// Exact summary returned when [`LpChecker::optimal`] succeeds.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub objective: BigRational,
    pub bound: BigRational,
    pub delta: BigRational,
}

/// Converts a [`milp_simplex::exact::Value`] into an arbitrary-precision [`BigRational`].
pub fn engine_rational(value: &exact::Value) -> BigRational {
    let limbs_to_uint = |limbs: [u64; 6]| {
        let bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();
        BigUint::from_bytes_le(&bytes)
    };
    let sign = match value.sign() {
        Ordering::Less => Sign::Minus,
        Ordering::Equal => Sign::NoSign,
        Ordering::Greater => Sign::Plus,
    };

    BigRational::new(
        BigInt::from_biguint(sign, limbs_to_uint(value.magnitude())),
        BigInt::from(2).pow(u32::from(value.exponent()))
            * BigInt::from_biguint(Sign::Plus, limbs_to_uint(value.denominator())),
    )
}

/// Converts a slice of engine dyadic row multipliers into [`Multiplier`] entries.
pub fn multipliers_from_slice(items: &[(row::Id, bound::Multiplier)]) -> Vec<Multiplier> {
    items
        .iter()
        .map(|(row, mult)| Multiplier {
            row: row.get(),
            numerator: mult.numerator(),
            exponent: mult.exponent(),
        })
        .collect()
}

/// Extracts a complete [`Claim`] from a [`solution::View`] for checking with [`LpChecker`].
pub fn claim_from_view(
    columns: &[column::Id],
    rows: &[row::Id],
    view: &solution::View<'_>,
) -> Result<Claim, Failure> {
    let map_status = |s: basis::Status| match s {
        basis::Status::Basic => Status::Basic,
        basis::Status::Lower => Status::Lower,
        basis::Status::Upper => Status::Upper,
    };
    let safe_correction = view.safe_correction().map_err(|_| Failure::Shape)?;
    let safe_wide = match &safe_correction {
        Some(_) => None,
        None => view.safe_wide_correction().map_err(|_| Failure::Shape)?,
    };
    let correction = match (&safe_correction, &safe_wide) {
        (Some((_, corr)), _) => corrected_multipliers(corr),
        (None, Some((_, list))) => listed_multipliers(list),
        (None, None) => Vec::new(),
    };
    let bound_kind = match safe_wide {
        Some(_) => BoundKind::Floored,
        None => BoundKind::Exact,
    };

    let x: Vec<f64> = columns
        .iter()
        .map(|&col| view.value(col).ok_or(Failure::Shape))
        .collect::<Result<_, _>>()?;
    let y: Vec<f64> = rows
        .iter()
        .map(|&r| view.dual(r).ok_or(Failure::Shape))
        .collect::<Result<_, _>>()?;
    let d: Vec<f64> = columns
        .iter()
        .map(|&col| view.reduced_cost(col).ok_or(Failure::Shape))
        .collect::<Result<_, _>>()?;
    let col_statuses: Vec<Status> = columns
        .iter()
        .map(|&col| view.status(col).map(map_status).ok_or(Failure::Shape))
        .collect::<Result<_, _>>()?;
    let row_statuses: Vec<Status> = rows
        .iter()
        .map(|&r| view.row_status(r).map(map_status).ok_or(Failure::Shape))
        .collect::<Result<_, _>>()?;
    let multipliers = view
        .safe_multipliers()
        .map_err(|_| Failure::Shape)?
        .map(|(_, listed)| multipliers_from_slice(listed))
        .unwrap_or_default();
    let bound = view
        .safe()
        .map_err(|_| Failure::Shape)?
        .map(|safe| engine_rational(&safe.value()));

    Ok(Claim {
        x,
        y,
        d,
        columns: col_statuses,
        rows: row_statuses,
        multipliers,
        correction,
        bound,
        bound_kind,
    })
}

fn corrected_multipliers(corr: &correction::Correction) -> Vec<(u32, BigRational)> {
    corr.multipliers()
        .iter()
        .map(|(r, v)| (r.get(), engine_rational(v)))
        .collect()
}

fn listed_multipliers(list: &listing::Listing) -> Vec<(u32, BigRational)> {
    list.multipliers()
        .iter()
        .map(|(r, entry)| (r.get(), wide_entry_rational(entry)))
        .collect()
}

fn wide_entry_rational(entry: &listing::Entry) -> BigRational {
    let limbs_to_uint = |limbs: &[u64]| {
        let bytes: Vec<u8> = limbs.iter().flat_map(|l| l.to_le_bytes()).collect();
        BigUint::from_bytes_le(&bytes)
    };
    let sign = match entry.sign() {
        Ordering::Less => Sign::Minus,
        Ordering::Equal => Sign::NoSign,
        Ordering::Greater => Sign::Plus,
    };
    BigRational::new(
        BigInt::from_biguint(sign, limbs_to_uint(entry.numerator())),
        BigInt::from(2).pow(entry.exponent())
            * BigInt::from_biguint(Sign::Plus, limbs_to_uint(entry.denominator())),
    )
}

/// Independent exact LP checker sharing no numerical state with the simplex engine.
#[derive(Clone, Debug)]
pub struct LpChecker<'i> {
    instance: &'i instance::Instance,
    costs: Vec<BigRational>,
    boxes: Boxes,
    scale: Scale,
}

impl<'i> LpChecker<'i> {
    const PRIMAL_FEASIBILITY: i64 = 10_000_000;
    const DUAL_FEASIBILITY: i64 = 10_000_000;
    const SAFETY: i64 = 10;
    const TOLERANCE_FACTOR: u64 = 1_000_000;

    /// Builds an exact checker for a fully boxed [`instance::Instance`].
    pub fn new(
        instance: &'i instance::Instance,
        objective: usize,
    ) -> Result<LpChecker<'i>, Failure> {
        LpChecker::assembled(instance, objective, &[], || Boxes::new(instance))
    }

    /// Builds an exact checker for a model whose free column sides (`free` per column as
    /// `(free_lower, free_upper)`) are represented as steering sides at `±2^53`.
    pub fn steered(
        instance: &'i instance::Instance,
        objective: usize,
        free: &[(bool, bool)],
    ) -> Result<LpChecker<'i>, Failure> {
        LpChecker::assembled(instance, objective, free, || Boxes::steered(instance, free))
    }

    fn assembled(
        instance: &'i instance::Instance,
        objective: usize,
        free: &[(bool, bool)],
        make_boxes: impl FnOnce() -> Result<Boxes, Failure>,
    ) -> Result<LpChecker<'i>, Failure> {
        let terms = instance
            .objectives
            .get(objective)
            .map(|obj| obj.terms.as_slice())
            .ok_or(Failure::Shape)?;
        let mut costs = vec![BigRational::zero(); instance.columns.len()];
        for term in terms {
            *costs.get_mut(term.column as usize).ok_or(Failure::Shape)? =
                rational::Rational::integer(term.value);
        }

        Ok(LpChecker {
            instance,
            costs,
            boxes: make_boxes()?,
            scale: Scale::new(instance, terms, free),
        })
    }

    /// Replaces column and row boxes (e.g., at a branch-and-bound node).
    pub fn with_boxes(
        self,
        columns: Vec<(i64, i64)>,
        rows: Vec<(i64, i64)>,
    ) -> Result<LpChecker<'i>, Failure> {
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
    pub fn optimal(&self, claim: &Claim) -> Result<Report, Failure> {
        let n = self.boxes.columns.len();
        let m = self.boxes.rows.len();
        if claim.x.len() != n
            || claim.d.len() != n
            || claim.columns.len() != n
            || claim.y.len() != m
            || claim.rows.len() != m
        {
            return Err(Failure::Shape);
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
        claim: &Claim,
        optimum: Option<&BigRational>,
    ) -> Result<BigRational, Failure> {
        let claimed = claim.bound.as_ref().ok_or(Failure::Shape)?;
        let mut y = self.expand_multipliers(&claim.multipliers)?;
        for (row, value) in &claim.correction {
            *y.get_mut(*row as usize).ok_or(Failure::Shape)? += value;
        }
        let exact = self.proven_for(&y, &self.costs)?;

        let valid = match claim.bound_kind {
            BoundKind::Exact => *claimed == exact,
            BoundKind::Floored => *claimed <= exact,
        };
        if !valid {
            return Err(Failure::SafeMismatch {
                claimed: claimed.to_f64().unwrap_or(f64::NAN),
                exact: exact.to_f64().unwrap_or(f64::NAN),
            });
        }
        if let Some(opt) = optimum.filter(|opt| exact > **opt) {
            return Err(Failure::SafeAboveOptimum {
                bound: exact.to_f64().unwrap_or(f64::NAN),
                optimum: opt.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(claimed.clone())
    }

    /// Solves the claimed basis `(B x_B = b, B^T y = c_B)` in exact rationals (via
    /// [`milp_exact::dixon::solve_pair_i64_scaled`] with Markowitz Gaussian elimination fallback)
    /// and returns `Ok(Some(exact_objective))` when the basis is exactly primal and dual feasible.
    pub fn optimum(&self, claim: &Claim) -> Result<Option<BigRational>, Failure> {
        Vertex {
            instance: self.instance,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum(claim)
    }

    /// Solves the claimed basis `(B x_B = b, B^T y = c_B)` in exact rationals and returns
    /// `Ok(Some((exact_objective, primals)))` when the basis is exactly primal and dual feasible.
    pub fn optimum_with_primals(
        &self,
        claim: &Claim,
    ) -> Result<Option<(BigRational, Vec<BigRational>)>, Failure> {
        Vertex {
            instance: self.instance,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum_with_primals(claim)
    }

    /// Like [`LpChecker::optimum_with_primals`], returning common-denominator integer numerators
    /// `(obj_num, primal_nums, common_den)` without per-coordinate rational reductions.
    pub fn optimum_scaled_with_primals(
        &self,
        claim: &Claim,
    ) -> Result<Option<(BigInt, Vec<BigInt>, BigInt)>, Failure> {
        Vertex {
            instance: self.instance,
            costs: &self.costs,
            boxes: &self.boxes,
        }
        .optimum_scaled_with_primals(claim)
    }

    /// Evaluates a safe dual lower bound from exact dyadic row multipliers.
    pub fn evaluate(&self, multipliers: &[Multiplier]) -> Result<BigRational, Failure> {
        let y = self.expand_multipliers(multipliers)?;
        self.proven_for(&y, &self.costs)
    }

    /// Verifies a Farkas infeasibility proof from exact dyadic row multipliers, returning the
    /// strictly positive contradiction margin.
    pub fn farkas(&self, multipliers: &[Multiplier]) -> Result<BigRational, Failure> {
        let v = self.expand_multipliers(multipliers)?;
        let zero = vec![BigRational::zero(); self.boxes.columns.len()];
        let margin = self.proven_for(&v, &zero)?;
        if !margin.is_positive() {
            return Err(Failure::NotInfeasible {
                margin: margin.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(margin)
    }

    /// Verifies an exact recession ray `(column, delta)` proving unboundedness of the free LP:
    /// nonzero direction moving only toward free sides, preserving all row bounds, and strictly
    /// decreasing the objective.
    pub fn ray(&self, entries: &[(usize, BigRational)]) -> Result<BigRational, Failure> {
        let n = self.boxes.columns.len();
        let mut dir = vec![BigRational::zero(); n];
        for (col, val) in entries {
            *dir.get_mut(*col).ok_or(Failure::Shape)? += val;
        }
        if dir.iter().all(BigRational::is_zero) {
            return Err(Failure::InvalidRay {
                reason: "zero direction".to_owned(),
            });
        }
        for (col, delta) in dir.iter().enumerate() {
            let (free_lo, free_hi) = self.boxes.sides(col);
            if delta.is_positive() && !free_hi {
                return Err(Failure::InvalidRay {
                    reason: format!("column {col} has finite upper bound"),
                });
            }
            if delta.is_negative() && !free_lo {
                return Err(Failure::InvalidRay {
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
                return Err(Failure::InvalidRay {
                    reason: format!("row {r} moves negatively against lower side"),
                });
            }
            if moved.is_positive() && has_hi {
                return Err(Failure::InvalidRay {
                    reason: format!("row {r} moves positively against upper side"),
                });
            }
        }
        let slope = rational::Rational::dot(&self.costs, &dir);
        if !slope.is_negative() {
            return Err(Failure::InvalidRay {
                reason: format!("objective slope {slope} is not strictly negative"),
            });
        }

        Ok(slope)
    }

    fn optimal_dyadic(&self, claim: &Claim) -> Result<Report, Failure> {
        let x = rational::Dyadic::floats(&claim.x).ok_or(Failure::NotFinite)?;
        let y = rational::Dyadic::floats(&claim.y).ok_or(Failure::NotFinite)?;
        let claimed_d = rational::Dyadic::floats(&claim.d).ok_or(Failure::NotFinite)?;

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
            .zip(&claim.columns)
            .zip(&self.boxes.columns)
            .zip(&self.scale.columns)
            .enumerate()
        {
            let primal_exp = Scale::primal_column(col_scale);
            let dual_exp = self.scale.objective - col_scale;
            let (diff_num, diff_shift) = reduced_diff(d, y_shift, claimed);
            if rational::Dyadic::exceeds_scaled_unit(
                &diff_num,
                diff_shift,
                Self::TOLERANCE_FACTOR,
                dual_exp,
            ) {
                let exact = rational::Dyadic::from_bigint_shifted(d.clone(), y_shift);
                return Err(Failure::ReducedCost {
                    column: col,
                    claimed: claimed.to_rational().to_f64().unwrap_or(f64::NAN),
                    exact: exact.to_f64().unwrap_or(f64::NAN),
                });
            }
            if let Some(share) = measure_column_dyadic(
                value,
                (d, y_shift),
                status,
                (lower, upper),
                (primal_exp, dual_exp),
                Self::TOLERANCE_FACTOR,
            )
            .map_err(|v| v.at(Target::Column(col)))?
            {
                delta += share;
            }
        }

        for (r, ((((act, y_i), &status), (&(lower, upper), &row_scale)), &primal_exp)) in activity
            .iter()
            .zip(&y_int)
            .zip(&claim.rows)
            .zip(self.boxes.rows.iter().zip(&self.scale.rows))
            .zip(&self.scale.primal_rows)
            .enumerate()
        {
            let dual_exp = self.scale.objective - row_scale;
            if let Some(share) = measure_scaled_dyadic(
                (&act.0, act.1),
                (y_i, y_shift),
                status,
                (lower, upper),
                (primal_exp, dual_exp),
                Self::TOLERANCE_FACTOR,
            )
            .map_err(|v| v.at(Target::Row(r)))?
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
            return Err(Failure::Gap {
                gap: gap.to_f64().unwrap_or(f64::NAN),
                delta: delta.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(Report {
            objective,
            bound,
            delta,
        })
    }

    fn optimal_rational(&self, claim: &Claim) -> Result<Report, Failure> {
        let x = rational::Rational::floats(&claim.x).ok_or(Failure::NotFinite)?;
        let y = rational::Rational::floats(&claim.y).ok_or(Failure::NotFinite)?;
        let claimed_d = rational::Rational::floats(&claim.d).ok_or(Failure::NotFinite)?;
        let activity = self.activity_rational(&x);
        let d = self.reduced_rational(&y, &self.costs);
        let mut delta = BigRational::zero();

        for (col, (((((val, d_val), claimed), &status), &(lower, upper)), &col_scale)) in x
            .iter()
            .zip(&d)
            .zip(&claimed_d)
            .zip(&claim.columns)
            .zip(&self.boxes.columns)
            .zip(&self.scale.columns)
            .enumerate()
        {
            let primal_tol = rational::Rational::scaled(
                Self::SAFETY,
                Self::PRIMAL_FEASIBILITY,
                Scale::primal_column(col_scale),
            );
            let dual_tol = rational::Rational::scaled(
                Self::SAFETY,
                Self::DUAL_FEASIBILITY,
                self.scale.objective - col_scale,
            );
            if (d_val - claimed).abs() > dual_tol {
                return Err(Failure::ReducedCost {
                    column: col,
                    claimed: claimed.to_f64().unwrap_or(f64::NAN),
                    exact: d_val.to_f64().unwrap_or(f64::NAN),
                });
            }
            delta += measure_rational(val, d_val, status, (lower, upper), (&primal_tol, &dual_tol))
                .map_err(|v| v.at(Target::Column(col)))?;
        }

        for (r, ((((val, y_val), &status), (&(lower, upper), &row_scale)), &primal_exp)) in activity
            .iter()
            .zip(&y)
            .zip(&claim.rows)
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
            delta += measure_rational(val, y_val, status, (lower, upper), (&primal_tol, &dual_tol))
                .map_err(|v| v.at(Target::Row(r)))?;
        }

        let objective = rational::Rational::dot(&self.costs, &x);
        let bound = self.boxes.bound(&y, &d);
        let gap = &objective - &bound;
        if gap.abs() > delta {
            return Err(Failure::Gap {
                gap: gap.to_f64().unwrap_or(f64::NAN),
                delta: delta.to_f64().unwrap_or(f64::NAN),
            });
        }

        Ok(Report {
            objective,
            bound,
            delta,
        })
    }

    fn proven_for(&self, y: &[BigRational], costs: &[BigRational]) -> Result<BigRational, Failure> {
        if let Some((y_int, d_num, common_den)) = self.reduced_numerators(y, costs) {
            return self.boxes.proven_scaled(&y_int, &d_num, &common_den);
        }
        let d = self.reduced_rational(y, costs);
        self.boxes.proven(y, &d)
    }

    fn expand_multipliers(&self, mults: &[Multiplier]) -> Result<Vec<BigRational>, Failure> {
        let mut y = vec![BigRational::zero(); self.boxes.rows.len()];
        for m in mults {
            let power = BigInt::from(2).pow(u32::from(m.exponent.unsigned_abs()));
            let numer = BigInt::from(m.numerator);
            let value = if m.exponent >= 0 {
                BigRational::new(numer, power)
            } else {
                BigRational::from_integer(numer * power)
            };
            *y.get_mut(m.row as usize).ok_or(Failure::Shape)? += value;
        }

        Ok(y)
    }

    fn activity_rational(&self, x: &[BigRational]) -> Vec<BigRational> {
        let common_den = rational::Rational::common_denom(x.iter());
        let x_int: Vec<BigInt> = x
            .iter()
            .map(|v| rational::Rational::scale_to(v, &common_den))
            .collect();
        self.instance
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
        self.instance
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
        for (row, y_i) in self.instance.rows.iter().zip(y_int) {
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
        for (row, y_i) in self.instance.rows.iter().zip(&y_int) {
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
        for (row, y_i) in self.instance.rows.iter().zip(y) {
            for term in &row.terms {
                if let Some(slot) = d.get_mut(term.column as usize) {
                    *slot -= y_i * rational::Rational::integer(term.value);
                }
            }
        }

        d
    }
}

fn reduced_diff(d_num: &BigInt, y_shift: u32, claimed: rational::Dyadic) -> (BigInt, u32) {
    if claimed.mantissa == 0 {
        return (d_num.abs(), y_shift);
    }
    let net = i64::from(claimed.exponent) + i64::from(y_shift);
    if net >= 0 {
        ((d_num - claimed.scaled_to(y_shift)).abs(), y_shift)
    } else {
        let shift = claimed.exponent.unsigned_abs();
        let extra = shift - y_shift;
        (
            ((d_num << extra) - BigInt::from(claimed.mantissa)).abs(),
            shift,
        )
    }
}

#[derive(Clone, Debug)]
struct Boxes {
    columns: Vec<(i64, i64)>,
    built: Vec<(i64, i64)>,
    rows: Vec<(i64, i64)>,
    steering: Option<Steering>,
}

impl Boxes {
    fn new(instance: &instance::Instance) -> Result<Boxes, Failure> {
        let columns: Vec<(i64, i64)> = instance
            .columns
            .iter()
            .map(|c| (c.lower, c.upper))
            .collect();
        let rows = instance
            .rows
            .iter()
            .map(|r| Boxes::clip(&columns, r))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Boxes {
            built: columns.clone(),
            columns,
            rows,
            steering: None,
        })
    }

    fn steered(instance: &instance::Instance, free: &[(bool, bool)]) -> Result<Boxes, Failure> {
        let columns: Vec<(i64, i64)> = instance
            .columns
            .iter()
            .map(|c| (c.lower, c.upper))
            .collect();
        let (steering, rows) = Steering::clip(&columns, free, &instance.rows)?;
        Ok(Boxes {
            built: columns.clone(),
            columns,
            rows,
            steering: Some(steering),
        })
    }

    fn replaced(&self, columns: Vec<(i64, i64)>, rows: Vec<(i64, i64)>) -> Result<Boxes, Failure> {
        if columns.len() != self.columns.len() || rows.len() != self.rows.len() {
            return Err(Failure::Shape);
        }
        Ok(Boxes {
            columns,
            built: self.built.clone(),
            rows,
            steering: self.steering.clone(),
        })
    }

    fn sides(&self, var: usize) -> (bool, bool) {
        let Some(st) = &self.steering else {
            return (false, false);
        };
        let (lo, hi) = st.sides(var);
        match (self.columns.get(var), self.built.get(var)) {
            (Some(&(cur_lo, cur_hi)), Some(&(b_lo, b_hi))) => {
                (lo && cur_lo == b_lo, hi && cur_hi == b_hi)
            }
            _ => (lo, hi),
        }
    }

    fn written(&self, var: usize) -> (Option<i64>, Option<i64>) {
        self.steering
            .as_ref()
            .map_or((None, None), |st| st.written(var))
    }

    fn proven(&self, y: &[BigRational], d: &[BigRational]) -> Result<BigRational, Failure> {
        if self.steering.is_some() {
            let n = self.columns.len();
            let picked = |var: usize, w: &BigRational| {
                let (lo, hi) = self.sides(var);
                (w.is_positive() && lo) || (w.is_negative() && hi)
            };
            if let Some(target) = y
                .iter()
                .enumerate()
                .find(|&(r, w)| picked(n + r, w))
                .map(|(r, _)| Target::Row(r))
                .or_else(|| {
                    d.iter()
                        .enumerate()
                        .find(|&(c, w)| picked(c, w))
                        .map(|(c, _)| Target::Column(c))
                })
            {
                return Err(Failure::OnSteering { target });
            }
        }
        Ok(self.bound(y, d))
    }

    fn proven_scaled(
        &self,
        y_int: &[BigInt],
        d_num: &[BigInt],
        common_den: &BigInt,
    ) -> Result<BigRational, Failure> {
        if self.steering.is_some() {
            let n = self.columns.len();
            let picked = |var: usize, w: &BigInt| {
                let (lo, hi) = self.sides(var);
                (w.is_positive() && lo) || (w.is_negative() && hi)
            };
            if let Some(target) = y_int
                .iter()
                .enumerate()
                .find(|&(r, w)| picked(n + r, w))
                .map(|(r, _)| Target::Row(r))
                .or_else(|| {
                    d_num
                        .iter()
                        .enumerate()
                        .find(|&(c, w)| picked(c, w))
                        .map(|(c, _)| Target::Column(c))
                })
            {
                return Err(Failure::OnSteering { target });
            }
        }
        Ok(self.bound_scaled(y_int, d_num, common_den))
    }

    fn bound_scaled(&self, y_int: &[BigInt], d_num: &[BigInt], common_den: &BigInt) -> BigRational {
        let acc = self.bound_sum_scaled(y_int, d_num);
        if acc.is_zero() {
            return BigRational::zero();
        }
        if common_den.is_one() {
            BigRational::from_integer(acc)
        } else if let Some(shift) = rational::Rational::power_of_two_shift(common_den) {
            rational::Dyadic::from_bigint_shifted(acc, shift)
        } else {
            BigRational::new(acc, common_den.clone())
        }
    }

    fn bound_dyadic(&self, y_int: &[BigInt], d_num: &[BigInt], shift: u32) -> BigRational {
        rational::Dyadic::from_bigint_shifted(self.bound_sum_scaled(y_int, d_num), shift)
    }

    fn bound_sum_scaled(&self, y_int: &[BigInt], d_num: &[BigInt]) -> BigInt {
        let mut acc = BigInt::zero();
        let mut add = |val: &BigInt, &(lower, upper): &(i64, i64)| {
            if val.is_zero() {
                return;
            }
            let (lo, hi) = (lower.min(upper), lower.max(upper));
            let picked = if val.is_positive() { lo } else { hi };
            match picked {
                0 => {}
                1 => acc += val,
                -1 => acc -= val,
                _ => acc += val * i128::from(picked),
            }
        };
        for (y_val, range) in y_int.iter().zip(&self.rows) {
            add(y_val, range);
        }
        for (d_val, bounds) in d_num.iter().zip(&self.columns) {
            add(d_val, bounds);
        }

        acc
    }

    fn bound(&self, y: &[BigRational], d: &[BigRational]) -> BigRational {
        let common_den = rational::Rational::common_denom(y.iter().chain(d.iter()));
        let mut acc = BigInt::zero();
        let mut add = |val: &BigRational, &(lower, upper): &(i64, i64)| {
            if val.is_zero() {
                return;
            }
            let (lo, hi) = (lower.min(upper), lower.max(upper));
            let picked = if val.is_positive() { lo } else { hi };
            acc += rational::Rational::scale_to(val, &common_den) * i128::from(picked);
        };
        for (y_val, range) in y.iter().zip(&self.rows) {
            add(y_val, range);
        }
        for (d_val, bounds) in d.iter().zip(&self.columns) {
            add(d_val, bounds);
        }
        if acc.is_zero() {
            BigRational::zero()
        } else if common_den.is_one() {
            BigRational::from_integer(acc)
        } else {
            BigRational::new(acc, common_den)
        }
    }

    fn clip(columns: &[(i64, i64)], row: &instance::Row) -> Result<(i64, i64), Failure> {
        let (act_lo, act_hi) = row
            .terms
            .iter()
            .try_fold((0_i128, 0_i128), |(lo, hi), term| {
                let &(c_lo, c_hi) = columns.get(term.column as usize)?;
                let at_lo = i128::from(term.value) * i128::from(c_lo);
                let at_hi = i128::from(term.value) * i128::from(c_hi);
                Some((
                    lo.checked_add(at_lo.min(at_hi))?,
                    hi.checked_add(at_lo.max(at_hi))?,
                ))
            })
            .ok_or(Failure::Shape)?;
        let (lo, hi) = match row.range {
            instance::Range::Equal(v) => (i128::from(v), i128::from(v)),
            instance::Range::AtLeast(v) => (i128::from(v), act_hi),
            instance::Range::AtMost(v) => (act_lo, i128::from(v)),
            instance::Range::Between { lower, upper } => (i128::from(lower), i128::from(upper)),
        };
        let lower = i64::try_from(lo.max(act_lo)).map_err(|_| Failure::Shape)?;
        let upper = i64::try_from(hi.min(act_hi)).map_err(|_| Failure::Shape)?;
        Ok((lower, upper))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Steering {
    sides: Vec<(bool, bool)>,
    written: Vec<(Option<i64>, Option<i64>)>,
}

type ClippedRow = ((bool, bool), (Option<i64>, Option<i64>), (i64, i64));

impl Steering {
    const LIMIT: i128 = 1 << 53;

    fn clip(
        columns: &[(i64, i64)],
        free: &[(bool, bool)],
        rows: &[instance::Row],
    ) -> Result<(Steering, Vec<(i64, i64)>), Failure> {
        if free.len() != columns.len() {
            return Err(Failure::Shape);
        }
        let mut sides = free.to_vec();
        let mut written = vec![(None, None); free.len()];
        let mut boxes = Vec::with_capacity(rows.len());
        for row in rows {
            let (st, own, clipped) = Steering::clip_row(columns, free, row)?;
            sides.push(st);
            written.push(own);
            boxes.push(clipped);
        }
        Ok((Steering { sides, written }, boxes))
    }

    fn sides(&self, var: usize) -> (bool, bool) {
        self.sides.get(var).copied().unwrap_or((false, false))
    }

    fn written(&self, var: usize) -> (Option<i64>, Option<i64>) {
        self.written.get(var).copied().unwrap_or((None, None))
    }

    fn clip_row(
        columns: &[(i64, i64)],
        free: &[(bool, bool)],
        row: &instance::Row,
    ) -> Result<ClippedRow, Failure> {
        let mut low = 0_i128;
        let mut high = 0_i128;
        let (mut st_lo, mut st_hi) = (false, false);
        for term in &row.terms {
            let col = term.column as usize;
            let &(c_lo, c_hi) = columns.get(col).ok_or(Failure::Shape)?;
            let &(f_lo, f_hi) = free.get(col).ok_or(Failure::Shape)?;
            let at_lo = i128::from(term.value) * i128::from(c_lo);
            let at_hi = i128::from(term.value) * i128::from(c_hi);
            low = low.checked_add(at_lo.min(at_hi)).ok_or(Failure::Shape)?;
            high = high.checked_add(at_lo.max(at_hi)).ok_or(Failure::Shape)?;
            let (to_lo, to_hi) = if term.value < 0 {
                (f_hi, f_lo)
            } else {
                (f_lo, f_hi)
            };
            st_lo |= to_lo;
            st_hi |= to_hi;
        }
        let (own_lo, own_hi) = match row.range {
            instance::Range::Equal(v) => (Some(v), Some(v)),
            instance::Range::AtLeast(v) => (Some(v), None),
            instance::Range::AtMost(v) => (None, Some(v)),
            instance::Range::Between { lower, upper } => (Some(lower), Some(upper)),
        };
        let req_lo = own_lo.map_or(low, i128::from);
        let req_hi = own_hi.map_or(high, i128::from);
        let mut lower = req_lo.max(low);
        let mut upper = req_hi.min(high);
        if lower > upper && req_lo > high && st_hi {
            upper = lower;
        } else if lower > upper && req_hi < low && st_lo {
            lower = upper;
        }
        let steering = (
            st_lo && own_lo.is_none_or(|own| i128::from(own) < low),
            st_hi && own_hi.is_none_or(|own| i128::from(own) > high),
        );
        let sat = |side: i128, steers: bool| {
            let clamped = if steers {
                side.clamp(-Steering::LIMIT, Steering::LIMIT)
            } else {
                side
            };
            i64::try_from(clamped).map_err(|_| Failure::Shape)
        };
        let written = (own_lo.filter(|_| steering.0), own_hi.filter(|_| steering.1));
        Ok((
            steering,
            written,
            (sat(lower, steering.0)?, sat(upper, steering.1)?),
        ))
    }
}

#[derive(Clone, Debug)]
struct Scale {
    columns: Vec<i32>,
    rows: Vec<i32>,
    primal_rows: Vec<i32>,
    objective: i32,
}

impl Scale {
    const OBJECTIVE_EXPONENT: i32 = 10;
    const WIDE_BOX: u64 = 1 << 10;
    const SCALED_BITS: i32 = 4;
    const COLUMN_LIMIT: i32 = 32;
    const CHECKED_BOX_EXPONENT: u32 = 14;
    const WIDE_BOX_EXPONENT: u32 = 46;
    const WIDE_COLUMN_LIMIT: i32 = 16;
    const PRIMAL_COLUMN_LIMIT: i32 = 10;

    fn new(
        instance: &instance::Instance,
        costs: &[instance::Term],
        free: &[(bool, bool)],
    ) -> Scale {
        let largest = |c: &instance::Column| c.lower.unsigned_abs().max(c.upper.unsigned_abs());
        let has_free = free.iter().any(|&(lo, hi)| lo || hi);
        let reaches = |exp: u32| {
            instance
                .columns
                .iter()
                .any(|c| largest(c) >= (1_u64 << exp))
        };
        let limit = if (has_free && reaches(Self::CHECKED_BOX_EXPONENT))
            || reaches(Self::WIDE_BOX_EXPONENT)
        {
            Self::WIDE_COLUMN_LIMIT
        } else {
            Self::COLUMN_LIMIT
        };
        let columns: Vec<i32> = instance
            .columns
            .iter()
            .map(|c| Self::column(largest(c), limit))
            .collect();
        let col_shift = |t: &instance::Term| columns.get(t.column as usize).copied().unwrap_or(0);
        let rows: Vec<i32> = instance
            .rows
            .iter()
            .map(|r| {
                Self::row(
                    r.terms
                        .iter()
                        .filter(|t| t.value != 0)
                        .map(|t| Self::floor_log2(t.value.unsigned_abs()) + col_shift(t)),
                )
            })
            .collect();
        let primal_rows: Vec<i32> = instance
            .rows
            .iter()
            .map(|r| {
                Self::row(
                    r.terms
                        .iter()
                        .filter(|t| t.value != 0)
                        .map(|t| Self::floor_log2(t.value.unsigned_abs())),
                )
            })
            .zip(&rows)
            .map(|(raw, &scaled)| scaled.min(raw + Self::PRIMAL_COLUMN_LIMIT))
            .collect();
        let max_cost = costs
            .iter()
            .filter(|t| t.value != 0)
            .map(|t| Self::ceil_log2(t.value.unsigned_abs()) + col_shift(t))
            .max()
            .unwrap_or(0);
        Scale {
            columns,
            rows,
            primal_rows,
            objective: (max_cost - Self::OBJECTIVE_EXPONENT).max(0),
        }
    }

    fn primal_column(col: i32) -> i32 {
        col.min(Self::PRIMAL_COLUMN_LIMIT)
    }

    fn column(largest: u64, limit: i32) -> i32 {
        if largest <= Self::WIDE_BOX {
            return 0;
        }
        (Self::floor_log2(largest) + 1 - Self::SCALED_BITS).clamp(0, limit)
    }

    fn row(magnitudes: impl Iterator<Item = i32>) -> i32 {
        let range = magnitudes.fold(None, |r: Option<(i32, i32)>, m| {
            Some(r.map_or((m, m), |(lo, hi)| (lo.min(m), hi.max(m))))
        });
        range.map_or(0, |(lo, hi)| (lo + hi + 1).div_euclid(2))
    }

    fn floor_log2(v: u64) -> i32 {
        63 - i32::try_from(v.leading_zeros()).unwrap_or(63)
    }

    fn ceil_log2(v: u64) -> i32 {
        if v <= 1 {
            0
        } else {
            Self::floor_log2(v - 1) + 1
        }
    }
}

enum Violation {
    Primal(BigRational),
    Position(BigRational),
    Dual(BigRational),
}

impl Violation {
    fn at(self, target: Target) -> Failure {
        match self {
            Violation::Primal(by) => Failure::Primal {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
            Violation::Position(by) => Failure::Position {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
            Violation::Dual(by) => Failure::Dual {
                target,
                by: by.to_f64().unwrap_or(f64::NAN),
            },
        }
    }
}

fn measure_rational(
    value: &BigRational,
    d: &BigRational,
    status: Status,
    (lower, upper): (i64, i64),
    (primal_tol, dual_tol): (&BigRational, &BigRational),
) -> Result<BigRational, Violation> {
    let lo = rational::Rational::integer(lower);
    let hi = rational::Rational::integer(upper);
    let outside = if *value < lo {
        &lo - value
    } else if *value > hi {
        value - &hi
    } else {
        BigRational::zero()
    };
    if outside > *primal_tol {
        return Err(Violation::Primal(outside));
    }
    let fixed = lo == hi;
    let (position, dual_viol) = match status {
        Status::Basic => (BigRational::zero(), d.abs()),
        Status::Lower => ((value - &lo).abs(), (-d).max(BigRational::zero())),
        Status::Upper => ((value - &hi).abs(), d.clone().max(BigRational::zero())),
    };
    if position > *primal_tol {
        return Err(Violation::Position(position));
    }
    let dual_viol = if fixed {
        BigRational::zero()
    } else {
        dual_viol
    };
    if dual_viol > *dual_tol {
        return Err(Violation::Dual(dual_viol));
    }
    Ok(dual_viol * (hi - lo) + d.abs() * (outside + position))
}

fn measure_column_dyadic(
    value: rational::Dyadic,
    (d_num, d_shift): (&BigInt, u32),
    status: Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let (outside, position, val_shift) = if value.mantissa == 0 {
        let out_i = if 0 < lower {
            i128::from(lower)
        } else if 0 > upper {
            -i128::from(upper)
        } else {
            0
        };
        let pos_i = match status {
            Status::Basic => 0,
            Status::Lower => i128::from(lower).abs(),
            Status::Upper => i128::from(upper).abs(),
        };
        if out_i == 0 && pos_i == 0 {
            return finish_dual_only(
                (d_num, d_shift),
                status,
                (lower, upper),
                dual_exp,
                tol_factor,
            );
        }
        (BigInt::from(out_i), BigInt::from(pos_i), 0_u32)
    } else {
        let (diff_lo, val_shift) = value.sub_i64(lower);
        let (diff_hi, _) = if lower == upper {
            (diff_lo.clone(), val_shift)
        } else {
            value.sub_i64(upper)
        };
        let outside = if diff_lo.is_negative() {
            -diff_lo.clone()
        } else if diff_hi.is_positive() {
            diff_hi.clone()
        } else {
            BigInt::zero()
        };
        let position = match status {
            Status::Basic => BigInt::zero(),
            Status::Lower => diff_lo.abs(),
            Status::Upper => diff_hi.abs(),
        };
        (outside, position, val_shift)
    };

    finish_dyadic(
        (outside, position, val_shift),
        (d_num, d_shift),
        status,
        (lower, upper),
        (primal_exp, dual_exp),
        tol_factor,
    )
}

fn measure_scaled_dyadic(
    (val_num, val_shift): (&BigInt, u32),
    (d_num, d_shift): (&BigInt, u32),
    status: Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let lo_s = if lower == 0 {
        BigInt::zero()
    } else if val_shift == 0 {
        BigInt::from(lower)
    } else {
        BigInt::from(lower) << val_shift
    };
    let hi_s = if upper == lower {
        lo_s.clone()
    } else if upper == 0 {
        BigInt::zero()
    } else if val_shift == 0 {
        BigInt::from(upper)
    } else {
        BigInt::from(upper) << val_shift
    };
    let outside = if *val_num < lo_s {
        &lo_s - val_num
    } else if *val_num > hi_s {
        val_num - &hi_s
    } else {
        BigInt::zero()
    };
    let position = match status {
        Status::Basic => BigInt::zero(),
        Status::Lower => (val_num - &lo_s).abs(),
        Status::Upper => (val_num - &hi_s).abs(),
    };
    finish_dyadic(
        (outside, position, val_shift),
        (d_num, d_shift),
        status,
        (lower, upper),
        (primal_exp, dual_exp),
        tol_factor,
    )
}

fn finish_dual_only(
    (d_num, d_shift): (&BigInt, u32),
    status: Status,
    (lower, upper): (i64, i64),
    dual_exp: i32,
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    let Some(dv) = dual_violation(d_num, status, lower == upper) else {
        return Ok(None);
    };
    if rational::Dyadic::exceeds_scaled_unit(&dv, d_shift, tol_factor, dual_exp) {
        return Err(Violation::Dual(rational::Dyadic::from_bigint_shifted(
            dv, d_shift,
        )));
    }
    let width = i128::from(upper) - i128::from(lower);
    Ok(Some(rational::Dyadic::from_bigint_shifted(
        dv * width,
        d_shift,
    )))
}

fn finish_dyadic(
    (outside, position, val_shift): (BigInt, BigInt, u32),
    (d_num, d_shift): (&BigInt, u32),
    status: Status,
    (lower, upper): (i64, i64),
    (primal_exp, dual_exp): (i32, i32),
    tol_factor: u64,
) -> Result<Option<BigRational>, Violation> {
    if !outside.is_zero()
        && rational::Dyadic::exceeds_scaled_unit(&outside, val_shift, tol_factor, primal_exp)
    {
        return Err(Violation::Primal(rational::Dyadic::from_bigint_shifted(
            outside, val_shift,
        )));
    }
    if !position.is_zero()
        && rational::Dyadic::exceeds_scaled_unit(&position, val_shift, tol_factor, primal_exp)
    {
        return Err(Violation::Position(rational::Dyadic::from_bigint_shifted(
            position, val_shift,
        )));
    }
    let dv = dual_violation(d_num, status, lower == upper);
    if let Some(d_v) = &dv
        && rational::Dyadic::exceeds_scaled_unit(d_v, d_shift, tol_factor, dual_exp)
    {
        return Err(Violation::Dual(rational::Dyadic::from_bigint_shifted(
            d_v.clone(),
            d_shift,
        )));
    }
    let has_primal = !outside.is_zero() || !position.is_zero();
    if dv.is_none() && (!has_primal || d_num.is_zero()) {
        return Ok(None);
    }
    let mut share = BigRational::zero();
    if let Some(d_v) = dv {
        let width = i128::from(upper) - i128::from(lower);
        share += rational::Dyadic::from_bigint_shifted(d_v * width, d_shift);
    }
    if has_primal && !d_num.is_zero() {
        let primal_sum = outside + position;
        share += rational::Dyadic::from_bigint_shifted(
            d_num.abs() * primal_sum,
            d_shift.saturating_add(val_shift),
        );
    }

    Ok(Some(share))
}

fn dual_violation(d_num: &BigInt, status: Status, fixed: bool) -> Option<BigInt> {
    if fixed || d_num.is_zero() {
        return None;
    }
    match status {
        Status::Basic => Some(d_num.abs()),
        Status::Lower => d_num.is_negative().then(|| -d_num),
        Status::Upper => d_num.is_positive().then(|| d_num.clone()),
    }
}

struct Vertex<'c, 'i> {
    instance: &'i instance::Instance,
    costs: &'c [BigRational],
    boxes: &'c Boxes,
}

struct BasisLayout {
    n: usize,
    m: usize,
    statuses: Vec<Status>,
    boxes: Vec<(i64, i64)>,
    unknown: Vec<Option<usize>>,
    basic: Vec<usize>,
}

#[derive(Clone, Copy)]
enum ReturnPrimals {
    No,
    Yes,
}

impl<'c, 'i> Vertex<'c, 'i> {
    fn optimum(&self, claim: &Claim) -> Result<Option<BigRational>, Failure> {
        Ok(self
            .solve_optimum(claim, ReturnPrimals::No)?
            .map(|(obj, _, _)| obj))
    }

    fn optimum_with_primals(
        &self,
        claim: &Claim,
    ) -> Result<Option<(BigRational, Vec<BigRational>)>, Failure> {
        Ok(self
            .solve_optimum(claim, ReturnPrimals::Yes)?
            .map(|(obj, nums, den)| {
                let primals = nums
                    .into_iter()
                    .map(|n| BigRational::new(n, den.clone()))
                    .collect();
                (obj, primals)
            }))
    }

    fn optimum_scaled_with_primals(
        &self,
        claim: &Claim,
    ) -> Result<Option<(BigInt, Vec<BigInt>, BigInt)>, Failure> {
        let Some((obj, nums, den)) = self.solve_optimum(claim, ReturnPrimals::Yes)? else {
            return Ok(None);
        };
        if !obj.denom().is_one() && *obj.denom() != den {
            // Rational-cost fallback: rescale to a common denominator.
            let combined = obj.denom() * &den;
            let obj_num = obj.numer() * &den;
            let scaled_nums = nums.into_iter().map(|n| n * obj.denom()).collect();
            return Ok(Some((obj_num, scaled_nums, combined)));
        }
        let obj_num = if obj.denom().is_one() {
            obj.numer() * &den
        } else {
            obj.numer().clone()
        };
        Ok(Some((obj_num, nums, den)))
    }

    fn solve_optimum(
        &self,
        claim: &Claim,
        return_primals: ReturnPrimals,
    ) -> Result<Option<(BigRational, Vec<BigInt>, BigInt)>, Failure> {
        let layout = self.layout(claim)?;
        let (x_basic, y_scaled) = match self.solve_pair_fast(&layout)? {
            Some(pair) => pair,
            None => {
                let (primal, dual) = self.prepare_rational(&layout)?;
                let x_basic = primal.solve_scaled().ok_or(Failure::Singular)?;
                let y_scaled = dual.solve_scaled().ok_or(Failure::Singular)?;
                (x_basic, y_scaled)
            }
        };

        self.finish_optimum(&layout, x_basic, y_scaled, return_primals)
    }

    fn finish_optimum(
        &self,
        layout: &BasisLayout,
        (x_nums_basic, x_den): (Vec<BigInt>, BigInt),
        (y_nums, y_den): (Vec<BigInt>, BigInt),
        return_primals: ReturnPrimals,
    ) -> Result<Option<(BigRational, Vec<BigInt>, BigInt)>, Failure> {
        let zero = BigInt::zero();
        let d_signs = self
            .reduced_signs_scaled(&y_nums, &y_den)
            .unwrap_or_else(|| {
                let y_rat = rational::Rational::to_rationals(&y_nums, &y_den);
                let mut d = self.costs.to_vec();
                for (row, y_i) in self.instance.rows.iter().zip(&y_rat) {
                    for term in &row.terms {
                        if let Some(slot) = d.get_mut(term.column as usize) {
                            *slot -= y_i * rational::Rational::integer(term.value);
                        }
                    }
                }
                let zero_r = BigRational::zero();
                d.into_iter().map(|v| v.cmp(&zero_r)).collect()
            });
        let y_signs: Vec<Ordering> = y_nums.iter().map(|v| v.cmp(&zero)).collect();

        let (feasible, optimal) = match self.boxes.steering {
            None => Self::check_boxed(layout, &x_nums_basic, &x_den, &d_signs, &y_signs),
            Some(_) => Self::check_free(
                layout,
                &x_nums_basic,
                &x_den,
                &d_signs,
                &y_signs,
                self.boxes,
            ),
        };
        if !feasible || !optimal {
            return Ok(None);
        }

        let build_primals = |x_den: &BigInt| -> Vec<BigInt> {
            if matches!(return_primals, ReturnPrimals::No) {
                return Vec::new();
            }
            (0..layout.n)
                .map(|var| match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => x_nums_basic.get(slot).cloned().unwrap_or_else(BigInt::zero),
                    None => Self::scaled_bound(
                        Self::nonbasic_value(var, &layout.statuses, &layout.boxes),
                        x_den,
                    ),
                })
                .collect()
        };

        if self.costs.iter().all(BigRational::is_integer) {
            let mut obj_num_i128 = 0_i128;
            let mut obj_num_big: Option<BigInt> = None;
            let x_den_i128 = x_den.to_i128();
            for (var, cost) in self.costs.iter().enumerate() {
                if cost.is_zero() {
                    continue;
                }
                let c_num = cost.numer();
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        let Some(x_num) = x_nums_basic.get(slot) else {
                            continue;
                        };
                        if x_num.is_zero() {
                            continue;
                        }
                        if obj_num_big.is_none()
                            && let Some(c_i) = c_num.to_i128()
                            && let Some(x_i) = x_num.to_i128()
                            && let Some(prod) = c_i.checked_mul(x_i)
                            && let Some(next) = obj_num_i128.checked_add(prod)
                        {
                            obj_num_i128 = next;
                        } else {
                            let acc = obj_num_big.get_or_insert_with(|| BigInt::from(obj_num_i128));
                            *acc += c_num * x_num;
                        }
                    }
                    None => {
                        let nb = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        if nb == 0 {
                            continue;
                        }
                        if obj_num_big.is_none()
                            && let (Some(c_i), Some(den_i)) = (c_num.to_i128(), x_den_i128)
                            && let Some(cn) = c_i.checked_mul(i128::from(nb))
                            && let Some(prod) = cn.checked_mul(den_i)
                            && let Some(next) = obj_num_i128.checked_add(prod)
                        {
                            obj_num_i128 = next;
                        } else {
                            let acc = obj_num_big.get_or_insert_with(|| BigInt::from(obj_num_i128));
                            *acc += c_num * Self::scaled_bound(nb, &x_den);
                        }
                    }
                }
            }
            let total_num = obj_num_big.unwrap_or_else(|| BigInt::from(obj_num_i128));
            let primals = build_primals(&x_den);
            return Ok(Some((
                BigRational::new(total_num, x_den.clone()),
                primals,
                x_den,
            )));
        }

        let mut objective = BigRational::zero();
        for (var, cost) in self.costs.iter().enumerate() {
            if cost.is_zero() {
                continue;
            }
            let x_var = match layout.unknown.get(var).copied().flatten() {
                Some(slot) => {
                    let num = x_nums_basic.get(slot).cloned().unwrap_or_else(BigInt::zero);
                    BigRational::new(num, x_den.clone())
                }
                None => BigRational::from_integer(BigInt::from(Self::nonbasic_value(
                    var,
                    &layout.statuses,
                    &layout.boxes,
                ))),
            };
            objective += cost * x_var;
        }
        let primals = build_primals(&x_den);
        Ok(Some((objective, primals, x_den)))
    }

    fn reduced_signs_scaled(&self, y_nums: &[BigInt], y_den: &BigInt) -> Option<Vec<Ordering>> {
        if !self.costs.iter().all(BigRational::is_integer) {
            return None;
        }
        if let Some(signs) = self.reduced_signs_i128(y_nums, y_den) {
            return Some(signs);
        }
        let mut d_num: Vec<BigInt> = if y_den.is_one() {
            self.costs.iter().map(|c| c.numer().clone()).collect()
        } else {
            self.costs.iter().map(|c| c.numer() * y_den).collect()
        };
        for (row, y_i) in self.instance.rows.iter().zip(y_nums) {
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
        let zero = BigInt::zero();
        Some(d_num.into_iter().map(|n| n.cmp(&zero)).collect())
    }

    fn reduced_signs_i128(&self, y_nums: &[BigInt], y_den: &BigInt) -> Option<Vec<Ordering>> {
        let den_i128 = y_den.to_i128()?;
        let y_i128: Vec<i128> = y_nums.iter().map(BigInt::to_i128).collect::<Option<_>>()?;
        let mut d_num = Vec::with_capacity(self.costs.len());
        for cost in self.costs {
            let c_i128 = cost.numer().to_i128()?;
            d_num.push(c_i128.checked_mul(den_i128)?);
        }
        for (row, &y_i) in self.instance.rows.iter().zip(&y_i128) {
            if y_i == 0 {
                continue;
            }
            for term in &row.terms {
                let slot = d_num.get_mut(term.column as usize)?;
                let prod = y_i.checked_mul(i128::from(term.value))?;
                *slot = slot.checked_sub(prod)?;
            }
        }
        Some(d_num.into_iter().map(|v| v.cmp(&0_i128)).collect())
    }

    fn solve_pair_fast(&self, layout: &BasisLayout) -> Result<Option<dixon::ScaledPair>, Failure> {
        if layout.m == 0 {
            let empty = (Vec::new(), BigInt::one());
            return Ok(Some((empty.clone(), empty)));
        }
        for r in 0..layout.m {
            let var = layout.n + r;
            if layout.unknown.get(var).copied().flatten().is_some()
                && self.costs.get(var).is_some_and(|c| !c.is_zero())
            {
                return self.solve_pair_fast_full(layout);
            }
        }

        let mut struct_slot = vec![None; layout.n];
        let mut dual_rhs = Vec::new();
        for (col, slot_out) in struct_slot.iter_mut().enumerate() {
            if layout.unknown.get(col).copied().flatten().is_some() {
                let Ok(idx) = u32::try_from(dual_rhs.len()) else {
                    return Ok(None);
                };
                match self.costs.get(col) {
                    None => {
                        *slot_out = Some(idx);
                        dual_rhs.push(BigInt::zero());
                    }
                    Some(val) if val.is_integer() => {
                        *slot_out = Some(idx);
                        dual_rhs.push(val.numer().clone());
                    }
                    Some(_) => return Ok(None),
                }
            }
        }

        let k = dual_rhs.len();
        let mut piv_rows = Vec::with_capacity(k);
        let mut primal_rows = Vec::with_capacity(k);
        let mut primal_rhs = Vec::with_capacity(k);
        let mut basic_logical_nb: Vec<Option<i128>> = vec![Some(0); layout.m];
        let mut basic_logical_nb_big: Vec<Option<BigInt>> = Vec::new();
        let mut scratch: Vec<(u32, i64)> = Vec::new();

        for (row_idx, constraint) in self.instance.rows.iter().enumerate() {
            scratch.clear();
            let mut nb_small = 0_i128;
            let mut nb_big: Option<BigInt> = None;

            for term in &constraint.terms {
                let col = term.column as usize;
                let value = term.value;
                if value == 0 {
                    continue;
                }
                if let Some(s_idx) = struct_slot.get(col).copied().flatten() {
                    scratch.push((s_idx, value));
                } else {
                    let nonbasic = Self::nonbasic_value(col, &layout.statuses, &layout.boxes);
                    if nonbasic != 0 {
                        let prod = i128::from(value) * i128::from(nonbasic);
                        if let Some(big) = nb_big.as_mut() {
                            *big += prod;
                        } else if let Some(next) = nb_small.checked_add(prod) {
                            nb_small = next;
                        } else {
                            nb_big = Some(BigInt::from(nb_small) + prod);
                        }
                    }
                }
            }

            if layout
                .unknown
                .get(layout.n + row_idx)
                .copied()
                .flatten()
                .is_some()
            {
                if let Some(big) = nb_big {
                    if basic_logical_nb_big.is_empty() {
                        basic_logical_nb_big.resize(layout.m, None);
                    }
                    if let Some(slot) = basic_logical_nb_big.get_mut(row_idx) {
                        *slot = Some(big);
                    }
                } else if let Some(slot) = basic_logical_nb.get_mut(row_idx) {
                    *slot = Some(nb_small);
                }
                continue;
            }

            let Some(merged) = Self::merge_row_terms(&mut scratch) else {
                return Ok(None);
            };
            if merged.is_empty() {
                return Err(Failure::Singular);
            }
            let s_nb = Self::nonbasic_value(layout.n + row_idx, &layout.statuses, &layout.boxes);
            let rhs = match nb_big {
                Some(big) => BigInt::from(s_nb) - big,
                None => match i128::from(s_nb).checked_sub(nb_small) {
                    Some(v) => BigInt::from(v),
                    None => BigInt::from(s_nb) - BigInt::from(nb_small),
                },
            };
            piv_rows.push(row_idx);
            primal_rows.push(merged);
            primal_rhs.push(rhs);
        }

        if piv_rows.len() != k {
            return Err(Failure::Singular);
        }

        let (x_s_nums, x_den, y_p_nums, y_den) = if k == 0 {
            (Vec::new(), BigInt::one(), Vec::new(), BigInt::one())
        } else {
            let Some(((xn, xd), (yn, yd))) =
                dixon::solve_pair_i64_scaled(k, &primal_rows, &primal_rhs, &dual_rhs)
            else {
                return Ok(None);
            };
            (xn, xd, yn, yd)
        };

        let mut y_nums = vec![BigInt::zero(); layout.m];
        for (&row_idx, y_val) in piv_rows.iter().zip(y_p_nums) {
            if let Some(slot) = y_nums.get_mut(row_idx) {
                *slot = y_val;
            }
        }

        let mut x_nums_basic = vec![BigInt::zero(); layout.m];
        for (col, s_opt) in struct_slot.iter().enumerate() {
            if let Some(s_idx) = *s_opt
                && let Some(full_slot) = layout.unknown.get(col).copied().flatten()
                && let (Some(dst), Some(src)) = (
                    x_nums_basic.get_mut(full_slot),
                    x_s_nums.get(s_idx as usize),
                )
            {
                *dst = src.clone();
            }
        }

        let x_den_i128 = x_den.to_i128();
        let x_s_i128: Option<Vec<i128>> = if x_s_nums.is_empty() {
            Some(Vec::new())
        } else {
            x_s_nums.iter().map(BigInt::to_i128).collect()
        };

        for (row_idx, constraint) in self.instance.rows.iter().enumerate() {
            let Some(full_slot) = layout.unknown.get(layout.n + row_idx).copied().flatten() else {
                continue;
            };
            let nb_big = basic_logical_nb_big.get(row_idx).and_then(|o| o.as_ref());
            let nb_small = basic_logical_nb
                .get(row_idx)
                .copied()
                .flatten()
                .unwrap_or(0);

            if nb_big.is_none()
                && let (Some(den_i), Some(xs_i)) = (x_den_i128, x_s_i128.as_deref())
                && let Some(init) = nb_small.checked_mul(den_i)
            {
                let mut acc = Some(init);
                for term in &constraint.terms {
                    let Some(s_idx) = struct_slot.get(term.column as usize).copied().flatten()
                    else {
                        continue;
                    };
                    let Some(&x_j) = xs_i.get(s_idx as usize) else {
                        acc = None;
                        break;
                    };
                    let Some(prod) = i128::from(term.value).checked_mul(x_j) else {
                        acc = None;
                        break;
                    };
                    let Some(next) = acc.and_then(|v| v.checked_add(prod)) else {
                        acc = None;
                        break;
                    };
                    acc = Some(next);
                }
                if let (Some(val), Some(dst)) = (acc, x_nums_basic.get_mut(full_slot)) {
                    *dst = BigInt::from(val);
                    continue;
                }
            }

            let mut val = match nb_big {
                Some(b) => b * &x_den,
                None if nb_small == 0 => BigInt::zero(),
                None => BigInt::from(nb_small) * &x_den,
            };
            for term in &constraint.terms {
                if term.value == 0 {
                    continue;
                }
                if let Some(s_idx) = struct_slot.get(term.column as usize).copied().flatten()
                    && let Some(x_j) = x_s_nums.get(s_idx as usize)
                    && !x_j.is_zero()
                {
                    val += x_j * term.value;
                }
            }
            if let Some(dst) = x_nums_basic.get_mut(full_slot) {
                *dst = val;
            }
        }

        Ok(Some(((x_nums_basic, x_den), (y_nums, y_den))))
    }

    fn merge_row_terms(scratch: &mut [(u32, i64)]) -> Option<Vec<(u32, i64)>> {
        scratch.sort_unstable_by_key(|&(col, _)| col);
        let mut merged: Vec<(u32, i64)> = Vec::with_capacity(scratch.len());
        for &(col, val) in scratch.iter() {
            if let Some((last_col, last_val)) = merged.last_mut()
                && *last_col == col
            {
                let sum = last_val.checked_add(val)?;
                if sum == 0 {
                    merged.pop();
                } else {
                    *last_val = sum;
                }
            } else {
                merged.push((col, val));
            }
        }
        Some(merged)
    }

    fn solve_pair_fast_full(
        &self,
        layout: &BasisLayout,
    ) -> Result<Option<dixon::ScaledPair>, Failure> {
        let mut dual_rhs = Vec::with_capacity(layout.m);
        for &var in &layout.basic {
            match self.costs.get(var) {
                Some(val) if val.is_integer() => dual_rhs.push(val.numer().clone()),
                Some(_) => return Ok(None),
                None => dual_rhs.push(BigInt::zero()),
            }
        }

        let mut primal_rows = Vec::with_capacity(layout.m);
        let mut primal_rhs = Vec::with_capacity(layout.m);
        let mut scratch: Vec<(u32, i64)> = Vec::new();
        for (row_idx, constraint) in self.instance.rows.iter().enumerate() {
            scratch.clear();
            let mut rhs_small = 0_i128;
            let mut rhs_big: Option<BigInt> = None;
            let logical = (layout.n + row_idx, -1_i64);
            let terms = constraint
                .terms
                .iter()
                .map(|t| (t.column as usize, t.value));

            for (var, value) in terms.chain([logical]) {
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        let Ok(slot_u32) = u32::try_from(slot) else {
                            return Ok(None);
                        };
                        if value != 0 {
                            scratch.push((slot_u32, value));
                        }
                    }
                    None => {
                        let nonbasic = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        if nonbasic == 0 || value == 0 {
                            continue;
                        }
                        let prod = i128::from(value) * i128::from(nonbasic);
                        if let Some(big) = rhs_big.as_mut() {
                            *big -= prod;
                        } else if let Some(next) = rhs_small.checked_sub(prod) {
                            rhs_small = next;
                        } else {
                            rhs_big = Some(BigInt::from(rhs_small) - prod);
                        }
                    }
                }
            }

            let Some(merged) = Self::merge_row_terms(&mut scratch) else {
                return Ok(None);
            };
            if merged.is_empty() {
                return Err(Failure::Singular);
            }
            primal_rows.push(merged);
            primal_rhs.push(rhs_big.unwrap_or_else(|| BigInt::from(rhs_small)));
        }

        Ok(dixon::solve_pair_i64_scaled(
            layout.m,
            &primal_rows,
            &primal_rhs,
            &dual_rhs,
        ))
    }

    fn layout(&self, claim: &Claim) -> Result<BasisLayout, Failure> {
        let n = self.boxes.columns.len();
        let m = self.boxes.rows.len();
        if claim.columns.len() != n || claim.rows.len() != m {
            return Err(Failure::Shape);
        }
        let statuses: Vec<Status> = claim.columns.iter().chain(&claim.rows).copied().collect();
        let boxes: Vec<(i64, i64)> = self
            .boxes
            .columns
            .iter()
            .chain(&self.boxes.rows)
            .copied()
            .collect();
        let mut unknown = vec![None; n + m];
        let mut basic = Vec::new();
        for (var, (status, slot)) in statuses.iter().zip(&mut unknown).enumerate() {
            if *status == Status::Basic {
                *slot = Some(basic.len());
                basic.push(var);
            }
        }
        if basic.len() != m {
            return Err(Failure::Basis);
        }

        Ok(BasisLayout {
            n,
            m,
            statuses,
            boxes,
            unknown,
            basic,
        })
    }

    fn prepare_rational(
        &self,
        layout: &BasisLayout,
    ) -> Result<(RationalSystem, RationalSystem), Failure> {
        let mut primal = RationalSystem::new(layout.m);
        let mut by_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); layout.n];
        for (row_idx, constraint) in self.instance.rows.iter().enumerate() {
            let mut coeffs = BTreeMap::new();
            let mut rhs = BigRational::zero();
            let logical = (layout.n + row_idx, -1_i64);
            let terms = constraint
                .terms
                .iter()
                .map(|t| (t.column as usize, t.value));
            for (var, value) in terms.clone().chain([logical]) {
                match layout.unknown.get(var).copied().flatten() {
                    Some(slot) => {
                        *coeffs.entry(slot).or_insert_with(BigRational::zero) +=
                            rational::Rational::integer(value);
                    }
                    None => {
                        let nb = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                        rhs -= rational::Rational::integer(value) * rational::Rational::integer(nb);
                    }
                }
            }
            for (col, value) in terms {
                if let Some(entries) = by_col.get_mut(col) {
                    entries.push((row_idx, value));
                }
            }
            if !primal.add(coeffs, rhs) {
                return Err(Failure::Singular);
            }
        }

        let mut dual = RationalSystem::new(layout.m);
        for &var in &layout.basic {
            let col_entries: Vec<(usize, i64)> = match by_col.get(var) {
                Some(entries) => entries.clone(),
                None => vec![(var.saturating_sub(layout.n), -1)],
            };
            let coeffs: BTreeMap<usize, BigRational> = col_entries
                .into_iter()
                .map(|(r, v)| (r, rational::Rational::integer(v)))
                .collect();
            let cost = self
                .costs
                .get(var)
                .cloned()
                .unwrap_or_else(BigRational::zero);
            if !dual.add(coeffs, cost) {
                return Err(Failure::Singular);
            }
        }

        Ok((primal, dual))
    }

    fn nonbasic_value(var: usize, statuses: &[Status], boxes: &[(i64, i64)]) -> i64 {
        match (statuses.get(var), boxes.get(var)) {
            (Some(Status::Upper), Some(&(_, upper))) => upper,
            (_, Some(&(lower, _))) => lower,
            (_, None) => 0,
        }
    }

    fn scaled_bound(bound: i64, den: &BigInt) -> BigInt {
        if bound == 0 {
            BigInt::zero()
        } else if den.is_one() {
            BigInt::from(bound)
        } else {
            BigInt::from(bound) * den
        }
    }

    fn check_boxed(
        layout: &BasisLayout,
        x_nums: &[BigInt],
        den: &BigInt,
        d_signs: &[Ordering],
        y_signs: &[Ordering],
    ) -> (bool, bool) {
        let den_i128 = den.to_i128();
        let feasible = layout.boxes.iter().enumerate().all(|(var, &(lo, hi))| {
            match layout.unknown.get(var).copied().flatten() {
                Some(slot) => x_nums.get(slot).is_some_and(|v| {
                    if let (Some(vi), Some(di)) = (v.to_i128(), den_i128)
                        && let (Some(s_lo), Some(s_hi)) = (
                            i128::from(lo).checked_mul(di),
                            i128::from(hi).checked_mul(di),
                        )
                    {
                        return vi >= s_lo && vi <= s_hi;
                    }
                    *v >= Self::scaled_bound(lo, den) && *v <= Self::scaled_bound(hi, den)
                }),
                None => {
                    let v = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                    v >= lo && v <= hi
                }
            }
        });
        let optimal = d_signs
            .iter()
            .copied()
            .chain(y_signs.iter().copied())
            .zip(&layout.statuses)
            .zip(&layout.boxes)
            .all(|((sign, status), &(lo, hi))| match status {
                _ if lo == hi => true,
                Status::Basic => true,
                Status::Lower => sign != Ordering::Less,
                Status::Upper => sign != Ordering::Greater,
            });
        (feasible, optimal)
    }

    fn check_free(
        layout: &BasisLayout,
        x_nums: &[BigInt],
        den: &BigInt,
        d_signs: &[Ordering],
        y_signs: &[Ordering],
        in_force: &Boxes,
    ) -> (bool, bool) {
        let den_i128 = den.to_i128();
        let feasible = layout.boxes.iter().enumerate().all(|(var, &(lo, hi))| {
            let (free_lo, free_hi) = in_force.sides(var);
            let (written_lo, written_hi) = in_force.written(var);
            let lower = (!free_lo).then_some(lo).or(written_lo);
            let upper = (!free_hi).then_some(hi).or(written_hi);
            match layout.unknown.get(var).copied().flatten() {
                Some(slot) => x_nums.get(slot).is_some_and(|v| {
                    if let (Some(vi), Some(di)) = (v.to_i128(), den_i128)
                        && let (Some(s_lo), Some(s_hi)) = (
                            lower.map_or(Some(None), |l| i128::from(l).checked_mul(di).map(Some)),
                            upper.map_or(Some(None), |u| i128::from(u).checked_mul(di).map(Some)),
                        )
                    {
                        return s_lo.is_none_or(|b| vi >= b) && s_hi.is_none_or(|b| vi <= b);
                    }
                    lower.is_none_or(|l| *v >= Self::scaled_bound(l, den))
                        && upper.is_none_or(|u| *v <= Self::scaled_bound(u, den))
                }),
                None => {
                    let v = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                    lower.is_none_or(|l| v >= l) && upper.is_none_or(|u| v <= u)
                }
            }
        });
        let optimal = d_signs
            .iter()
            .copied()
            .chain(y_signs.iter().copied())
            .zip(&layout.statuses)
            .zip(&layout.boxes)
            .enumerate()
            .all(|(var, ((sign, status), &(lo, hi)))| {
                if *status == Status::Basic {
                    return true;
                }
                let (free_lo, free_hi) = in_force.sides(var);
                let v = Self::nonbasic_value(var, &layout.statuses, &layout.boxes);
                let at_lo = !free_lo && v == lo;
                let at_hi = !free_hi && v == hi;
                (sign != Ordering::Less || at_hi) && (sign != Ordering::Greater || at_lo)
            });
        (feasible, optimal)
    }
}

struct RationalSystem {
    unknowns: usize,
    equations: Vec<(BTreeMap<usize, BigRational>, BigRational)>,
}

impl RationalSystem {
    const MARKOWITZ_SEARCH: usize = 8;

    fn new(unknowns: usize) -> RationalSystem {
        RationalSystem {
            unknowns,
            equations: Vec::new(),
        }
    }

    fn add(&mut self, mut coeffs: BTreeMap<usize, BigRational>, rhs: BigRational) -> bool {
        coeffs.retain(|_, v| !v.is_zero());
        if coeffs.is_empty() || coeffs.keys().any(|&c| c >= self.unknowns) {
            return false;
        }
        self.equations.push((coeffs, rhs));
        true
    }

    fn solve_scaled(&self) -> Option<dixon::ScaledSolution> {
        if self.unknowns == 0 {
            return self
                .equations
                .is_empty()
                .then(|| (Vec::new(), BigInt::one()));
        }
        if self.equations.len() != self.unknowns {
            return None;
        }
        if let Some(sol) = dixon::solve_rational_equations_scaled(self.unknowns, &self.equations) {
            return Some(sol);
        }
        let sol = self.solve_gaussian()?;
        let den = rational::Rational::common_denom(sol.iter());
        let nums = sol
            .iter()
            .map(|v| rational::Rational::scale_to(v, &den))
            .collect();
        Some((nums, den))
    }

    fn solve_gaussian(&self) -> Option<Vec<BigRational>> {
        let one = BigRational::from_integer(BigInt::from(1));
        let neg_one = BigRational::from_integer(BigInt::from(-1));

        let mut rows: Vec<Option<(BTreeMap<usize, BigRational>, BigRational)>> =
            self.equations.iter().cloned().map(Some).collect();
        let mut col_rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.unknowns];
        let mut row_order: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut col_order: BTreeSet<(usize, usize)> = BTreeSet::new();

        for (r, (coeffs, _)) in self.equations.iter().enumerate() {
            row_order.insert((coeffs.len(), r));
            for &c in coeffs.keys() {
                col_rows.get_mut(c)?.insert(r);
            }
        }
        for (c, set) in col_rows.iter().enumerate() {
            col_order.insert((set.len(), c));
        }

        let mut eliminated: Vec<(usize, BTreeMap<usize, BigRational>, BigRational)> =
            Vec::with_capacity(self.unknowns);

        for _ in 0..self.unknowns {
            let (pr, pc) = Self::select_pivot(&rows, &col_rows, &row_order, &col_order)?;
            let (mut coeffs, mut rhs) = rows.get_mut(pr)?.take()?;
            row_order.remove(&(coeffs.len(), pr));
            for &c in coeffs.keys() {
                let set = col_rows.get_mut(c)?;
                col_order.remove(&(set.len(), c));
                set.remove(&pr);
                if c != pc {
                    col_order.insert((set.len(), c));
                }
            }
            let pivot_val = coeffs.remove(&pc)?;
            if pivot_val.is_zero() {
                return None;
            }
            if pivot_val == neg_one {
                for v in coeffs.values_mut() {
                    *v = -v.clone();
                }
                rhs = -rhs;
            } else if pivot_val != one {
                for v in coeffs.values_mut() {
                    *v = v.clone() / &pivot_val;
                }
                rhs /= &pivot_val;
            }

            let affected = std::mem::take(col_rows.get_mut(pc)?);
            for other_r in affected {
                let (other_coeffs, other_rhs) = rows.get_mut(other_r)?.as_mut()?;
                row_order.remove(&(other_coeffs.len(), other_r));
                let factor = other_coeffs.remove(&pc)?;
                if factor == one {
                    *other_rhs -= &rhs;
                } else if factor == neg_one {
                    *other_rhs += &rhs;
                } else {
                    *other_rhs -= &factor * &rhs;
                }
                for (&col, val) in &coeffs {
                    let delta = if factor == one {
                        val.clone()
                    } else if factor == neg_one {
                        -val
                    } else {
                        &factor * val
                    };
                    match other_coeffs.entry(col) {
                        Entry::Occupied(mut occ) => {
                            *occ.get_mut() -= delta;
                            if occ.get().is_zero() {
                                occ.remove();
                                let set = col_rows.get_mut(col)?;
                                col_order.remove(&(set.len(), col));
                                set.remove(&other_r);
                                col_order.insert((set.len(), col));
                            }
                        }
                        Entry::Vacant(vac) => {
                            if !delta.is_zero() {
                                vac.insert(-delta);
                                let set = col_rows.get_mut(col)?;
                                col_order.remove(&(set.len(), col));
                                set.insert(other_r);
                                col_order.insert((set.len(), col));
                            }
                        }
                    }
                }
                row_order.insert((other_coeffs.len(), other_r));
            }
            eliminated.push((pc, coeffs, rhs));
        }

        let mut sol = vec![BigRational::zero(); self.unknowns];
        for (pc, coeffs, rhs) in eliminated.into_iter().rev() {
            let mut val = rhs;
            for (c, coeff) in coeffs {
                val -= coeff * sol.get(c)?;
            }
            *sol.get_mut(pc)? = val;
        }

        Some(sol)
    }

    fn select_pivot(
        rows: &[Option<(BTreeMap<usize, BigRational>, BigRational)>],
        col_rows: &[BTreeSet<usize>],
        row_order: &BTreeSet<(usize, usize)>,
        col_order: &BTreeSet<(usize, usize)>,
    ) -> Option<(usize, usize)> {
        let &(r_len, r_idx) = row_order.iter().next()?;
        let &(c_len, c_idx) = col_order.iter().next()?;
        if r_len == 0 || c_len == 0 {
            return None;
        }
        if r_len == 1 {
            let (coeffs, _) = rows.get(r_idx)?.as_ref()?;
            let &pc = coeffs.keys().next()?;
            return Some((r_idx, pc));
        }
        if c_len == 1 {
            let &pr = col_rows.get(c_idx)?.iter().next()?;
            return Some((pr, c_idx));
        }
        let mut best: Option<((usize, usize, usize), (usize, usize))> = None;
        for &(len, r) in row_order.iter().take(Self::MARKOWITZ_SEARCH) {
            let (coeffs, _) = rows.get(r)?.as_ref()?;
            for &c in coeffs.keys() {
                let col_len = col_rows.get(c)?.len();
                let score = len
                    .saturating_sub(1)
                    .saturating_mul(col_len.saturating_sub(1));
                let key = (score, r, c);
                if best.is_none_or(|(bk, _)| key < bk) {
                    best = Some((key, (r, c)));
                }
            }
        }
        best.map(|(_, pair)| pair)
    }
}
