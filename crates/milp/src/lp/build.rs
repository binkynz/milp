//! Model construction and pure-LP lowering onto [`milp_simplex::session::Session`].

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::problem::column;
use milp_core::{domain, scale};
use milp_exact::{integer, number, rational as exact_rational};
use milp_simplex::{model as simplex_model, policy as simplex_policy, session as simplex_session};

use crate::{exact, lp, model, options};

struct PendingLpVar {
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
}

struct PendingLpRow {
    terms: Vec<(lp::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
}

struct PendingLpObj {
    sense: model::Sense,
    terms: Vec<(lp::Var, exact::Rational)>,
    constant: exact::Rational,
}

/// Incremental exact linear programming formulation builder.
#[derive(Default)]
pub struct LpModel {
    vars: Vec<PendingLpVar>,
    rows: Vec<PendingLpRow>,
    objective: Option<PendingLpObj>,
}

impl LpModel {
    /// Creates an empty incremental LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with bounds (`0..=10`, `0..`, `0.0..=1.5`, `..`, etc.).
    pub fn real_var(&mut self, bounds: impl model::RealBounds) -> Result<lp::Var, lp::LpError> {
        let raw = model::extract_real_bounds(bounds)?;
        let slot = u32::try_from(self.vars.len()).map_err(|_| lp::LpError::Overflow)?;
        self.vars.push(PendingLpVar {
            lower: raw.lower,
            upper: raw.upper,
        });

        Ok(lp::Var::from_slot(slot))
    }

    /// Alias for [`LpModel::real_var`] adding a variable over `0..`, `0..=10`, etc.
    pub fn var(&mut self, bounds: impl model::RealBounds) -> Result<lp::Var, lp::LpError> {
        self.real_var(bounds)
    }

    /// Adds a non-negative continuous variable (`x >= 0`).
    pub fn nonneg_var(&mut self) -> Result<lp::Var, lp::LpError> {
        self.real_var(0..)
    }

    /// Adds an unconstrained free continuous variable (`-∞ < x < +∞`).
    pub fn free_var(&mut self) -> Result<lp::Var, lp::LpError> {
        self.real_var(..)
    }

    /// Adds a linear constraint constructed via `.le`, `.ge`, `.eq`, or `.between`.
    pub fn constrain(&mut self, row: lp::LpRowSpec) -> Result<lp::Row, lp::LpError> {
        let (terms, lower, upper) = row.into_parts()?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| lp::LpError::Overflow)?;
        self.rows.push(PendingLpRow {
            terms,
            lower,
            upper,
        });

        Ok(lp::Row::from_slot(slot))
    }

    /// Adds `terms <= rhs`.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, None, Some(rhs))
    }

    /// Adds `terms >= rhs`.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs), None)
    }

    /// Adds `terms == rhs`.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds `lower <= terms <= upper`.
    pub fn add_range<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(lower), Some(upper))
    }

    fn add_raw_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::LpError> {
        let rat_terms: Vec<(lp::Var, exact::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        let lo = lower.map(|l| exact::into_scalar_value(l).into_rational());
        let hi = upper.map(|u| exact::into_scalar_value(u).into_rational());
        if let (Some(l), Some(h)) = (&lo, &hi)
            && l > h
        {
            return Err(lp::LpError::Build(model::BuildError::EmptyBounds));
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| lp::LpError::Overflow)?;
        self.rows.push(PendingLpRow {
            terms: rat_terms,
            lower: lo,
            upper: hi,
        });

        Ok(lp::Row::from_slot(slot))
    }

    /// Sets the minimization objective from an [`lp::LpExpr`].
    pub fn minimize(&mut self, expr: impl Into<lp::LpExpr>) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        self.objective = Some(PendingLpObj {
            sense: model::Sense::Minimize,
            terms,
            constant,
        });

        Ok(())
    }

    /// Sets the maximization objective from an [`lp::LpExpr`].
    pub fn maximize(&mut self, expr: impl Into<lp::LpExpr>) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        self.objective = Some(PendingLpObj {
            sense: model::Sense::Maximize,
            terms,
            constant,
        });

        Ok(())
    }

    /// Sets the LP objective from explicit sense and scalar `(var, coeff)` terms.
    pub fn set_objective<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
    ) -> Result<(), lp::LpError> {
        let rat_terms = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        self.objective = Some(PendingLpObj {
            sense,
            terms: rat_terms,
            constant: exact::Rational::ZERO,
        });

        Ok(())
    }

    /// Validates all bounds, rows, and objective and creates an incremental [`lp::LpSolver`].
    pub fn build(self) -> Result<lp::LpSolver, lp::LpError> {
        build_from_parts(self.vars, self.rows, self.objective)
    }
}

fn build_from_parts(
    vars: Vec<PendingLpVar>,
    rows: Vec<PendingLpRow>,
    objective: Option<PendingLpObj>,
) -> Result<lp::LpSolver, lp::LpError> {
    let num_vars = vars.len();
    let mut col_scales = Vec::with_capacity(num_vars);
    let mut prime_bounds = Vec::with_capacity(num_vars);
    let mut all_unit_col_scales = true;

    for v in &vars {
        if let (Some(l), Some(h)) = (&v.lower, &v.upper)
            && l > h
        {
            return Err(lp::LpError::Build(model::BuildError::EmptyBounds));
        }
        if let Some((lo_i64, hi_i64)) = try_integer_bounds(v.lower.as_ref(), v.upper.as_ref()) {
            col_scales.push(number::Rational::one());
            prime_bounds.push((lo_i64, hi_i64));
            continue;
        }
        all_unit_col_scales = false;
        let lo_big = v.lower.as_ref().map(exact::Rational::to_big);
        let hi_big = v.upper.as_ref().map(exact::Rational::to_big);
        let lcm = exact_rational::Rational::common_denom(lo_big.iter().chain(hi_big.iter()));
        let lo_i64 = lo_big
            .as_ref()
            .map(|r| big_to_domain_bound(&exact_rational::Rational::scale_to(r, &lcm)))
            .transpose()?;
        let hi_i64 = hi_big
            .as_ref()
            .map(|r| big_to_domain_bound(&exact_rational::Rational::scale_to(r, &lcm)))
            .transpose()?;
        col_scales.push(number::Rational::from_big(BigRational::from_integer(lcm)));
        prime_bounds.push((lo_i64, hi_i64));
    }

    let mut mirror_rows = Vec::with_capacity(rows.len());
    for r in rows {
        if all_unit_col_scales
            && let Some(fast_row) =
                try_fast_integer_row(&r.terms, r.lower.as_ref(), r.upper.as_ref(), num_vars)?
        {
            mirror_rows.push(fast_row);
            continue;
        }
        let mut empty_row_ok = true;
        let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
        for (v, c) in r.terms {
            if v.index() >= num_vars {
                return Err(lp::LpError::UnknownVar(v));
            }
            if c.is_zero() {
                continue;
            }
            let cs = col_scales
                .get(v.index())
                .ok_or(lp::LpError::UnknownVar(v))?;
            let term_rat = c.into_big() / cs.to_big_rational();
            let next = match combined.remove(&v.index()) {
                Some(prev) => prev + term_rat,
                None => term_rat,
            };
            if !next.is_zero() {
                combined.insert(v.index(), next);
            }
        }
        if combined.is_empty() {
            if let Some(ref lo) = r.lower
                && lo.is_positive()
            {
                empty_row_ok = false;
            }
            if let Some(ref hi) = r.upper
                && hi.is_negative()
            {
                empty_row_ok = false;
            }
            if !empty_row_ok {
                return Err(lp::LpError::Build(model::BuildError::UnreachableRow));
            }
            mirror_rows.push(lp::session::MirrorRow {
                terms: Vec::new(),
                range: None,
                scale: number::Rational::one(),
            });
            continue;
        }
        let scaled_terms_rat = combined
            .into_iter()
            .map(|(idx, big)| (idx, exact::Rational::from_big(big)));
        let (scaled, factor) =
            exact::scale::scale_rational_row_with_scale(scaled_terms_rat, r.lower, r.upper)?;
        let range = opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;
        mirror_rows.push(lp::session::MirrorRow {
            terms: scaled.terms,
            range: Some(range),
            scale: factor,
        });
    }

    let pending_obj = objective.unwrap_or(PendingLpObj {
        sense: model::Sense::Minimize,
        terms: Vec::new(),
        constant: exact::Rational::ZERO,
    });
    let mirror_obj = scale_lp_objective(&pending_obj, &col_scales, num_vars)?;

    let derived = options::derive_policies(&options::Options::default(), None).map_err(|e| {
        lp::LpError::Simplex {
            detail: e.to_string(),
        }
    })?;

    lp::session::build_solver(
        prime_bounds,
        mirror_rows,
        mirror_obj,
        col_scales,
        derived.simplex,
    )
}

pub(crate) fn scale_lp_objective_from_public(
    sense: model::Sense,
    terms: Vec<(lp::Var, exact::Rational)>,
    constant: exact::Rational,
    col_scales: &[number::Rational],
) -> Result<lp::session::MirrorObjective, lp::LpError> {
    let pending = PendingLpObj {
        sense,
        terms,
        constant,
    };

    scale_lp_objective(&pending, col_scales, col_scales.len())
}

fn scale_lp_objective(
    obj: &PendingLpObj,
    col_scales: &[number::Rational],
    num_vars: usize,
) -> Result<lp::session::MirrorObjective, lp::LpError> {
    if col_scales.iter().all(|cs| cs.as_i128() == Some(1))
        && let Some(fast_obj) = try_fast_integer_objective(obj, num_vars)?
    {
        return Ok(fast_obj);
    }

    let mut combined: BTreeMap<usize, BigRational> = BTreeMap::new();
    for &(v, ref c) in &obj.terms {
        if v.index() >= num_vars {
            return Err(lp::LpError::UnknownVar(v));
        }
        if c.is_zero() {
            continue;
        }
        let cs = col_scales
            .get(v.index())
            .ok_or(lp::LpError::UnknownVar(v))?;
        let mut rat = c.to_big() / cs.to_big_rational();
        if obj.sense == model::Sense::Maximize {
            rat = -rat;
        }
        let next = match combined.remove(&v.index()) {
            Some(prev) => prev + rat,
            None => rat,
        };
        if !next.is_zero() {
            combined.insert(v.index(), next);
        }
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    let (divisor, sigma) = if gcd.is_zero() {
        (BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(BigRational::new(common_den, gcd)),
        )
    };

    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let coeff = (val / &divisor).to_i64().ok_or(lp::LpError::Overflow)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(lp::LpError::Overflow);
        }
        if coeff != 0 {
            out_terms.push((idx, coeff));
        }
    }

    let raw_sense = match obj.sense {
        model::Sense::Minimize => milp_core::raw::RawSense::Minimize,
        model::Sense::Maximize => milp_core::raw::RawSense::Maximize,
    };
    let obj_rescale =
        scale::ObjectiveRescale::new(raw_sense, sigma, obj.constant.clone().into_number());

    Ok(lp::session::MirrorObjective {
        sense: obj.sense,
        terms: out_terms,
        rescale: obj_rescale,
    })
}

pub(crate) fn build_from_built(built: &model::BuiltModel) -> Result<lp::LpSolver, lp::LpError> {
    if built.num_levels() != 1 {
        return Err(lp::LpError::NotPureLp {
            reason: "model defines multiple objective levels; incremental LP supports a single objective",
        });
    }
    if !built.lazy_callbacks().is_empty() {
        return Err(lp::LpError::NotPureLp {
            reason: "model registers dynamic lazy callbacks",
        });
    }
    let prob = built.core_problem();
    if !prob
        .constraints()
        .iter()
        .all(|(_, item)| item.as_linear().is_some())
    {
        return Err(lp::LpError::NotPureLp {
            reason: "model contains indicator or cardinality constraints",
        });
    }
    for (_, col) in prob.columns().iter() {
        if col.integrality() != column::Integrality::Continuous {
            return Err(lp::LpError::NotPureLp {
                reason: "model contains integer variables",
            });
        }
    }

    let num_vars = built.num_vars();
    let mut prime_bounds = Vec::with_capacity(num_vars);
    for (_, col) in prob.columns().iter() {
        let lo = match col.lower() {
            column::Side::Finite(v) => Some(v),
            column::Side::Free => None,
        };
        let hi = match col.upper() {
            column::Side::Finite(v) => Some(v),
            column::Side::Free => None,
        };
        prime_bounds.push((lo, hi));
    }

    let col_scales = match prob.rescale() {
        Some(rs) => rs.column_scales().to_vec(),
        None => vec![number::Rational::one(); num_vars],
    };

    let mut mirror_rows = Vec::with_capacity(built.num_rows());
    for (_, item) in prob.constraints().iter().take(built.num_rows()) {
        let Some(lin) = item.as_linear() else {
            return Err(lp::LpError::NotPureLp {
                reason: "non-linear constraint encountered during LP lowering",
            });
        };
        let terms: Vec<(usize, i64)> = lin
            .terms()
            .iter()
            .map(|&(cid, coeff)| (cid.slot(), coeff))
            .collect();
        mirror_rows.push(lp::session::MirrorRow {
            terms,
            range: Some(lin.range()),
            scale: number::Rational::one(),
        });
    }

    let (_, lvl0) = prob
        .objectives()
        .levels()
        .next()
        .ok_or(lp::LpError::NotPureLp {
            reason: "model has no objective level",
        })?;
    let core_obj = prob
        .objectives()
        .objective(lvl0.objective())
        .ok_or(lp::LpError::NotPureLp {
            reason: "missing primary objective terms",
        })?;
    let obj_terms: Vec<(usize, i64)> = core_obj
        .terms()
        .iter()
        .map(|&(cid, c)| (cid.slot(), c))
        .collect();
    let sense = built
        .sense(model::LevelId::from_slot(0))
        .unwrap_or(model::Sense::Minimize);
    let obj_rescale = match prob.rescale().and_then(|rs| rs.objectives().first()) {
        Some(or) => or.clone(),
        None => scale::ObjectiveRescale::new(
            milp_core::raw::RawSense::Minimize,
            number::Rational::one(),
            number::Rational::from(lvl0.offset()),
        ),
    };

    let derived = options::derive_policies(&options::Options::default(), None).map_err(|e| {
        lp::LpError::Simplex {
            detail: e.to_string(),
        }
    })?;

    lp::session::build_solver(
        prime_bounds,
        mirror_rows,
        lp::session::MirrorObjective {
            sense,
            terms: obj_terms,
            rescale: obj_rescale,
        },
        col_scales,
        derived.simplex,
    )
}

pub(crate) type RebuiltSimplexSession = (
    simplex_session::Session,
    Vec<simplex_model::column::Id>,
    Vec<Option<simplex_model::row::Id>>,
);

pub(crate) fn rebuild_simplex_session(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[lp::session::MirrorRow],
    obj: &lp::session::MirrorObjective,
    policy: simplex_policy::SimplexPolicy,
) -> Result<RebuiltSimplexSession, lp::LpError> {
    let mut pb = simplex_model::builder::Builder::new();
    let mut col_ids = Vec::with_capacity(prime_bounds.len());
    for &(lo, hi) in prime_bounds {
        let bounds = lp::check_domain_bounds(lo, hi)?;
        let steering = lp::steering_from_bounds(lo, hi);
        let sid = pb
            .steered(bounds, steering)
            .map_err(lp::map_simplex_build_err)?;
        col_ids.push(sid);
    }

    let obj_terms = simplex_terms(&obj.terms, &col_ids)?;
    let (mut ob, _) = pb
        .lp_objective(obj_terms)
        .map_err(|rej| lp::map_simplex_build_err(rej.error()))?;

    let mut row_ids = Vec::with_capacity(rows.len());
    for row in rows {
        if row.terms.is_empty() {
            row_ids.push(None);
            continue;
        }
        let Some(range) = row.range else {
            row_ids.push(None);
            continue;
        };
        let st = simplex_terms(&row.terms, &col_ids)?;
        if st.is_empty() {
            row_ids.push(None);
            continue;
        }
        let rid = ob.row(st, range).map_err(lp::map_simplex_build_err)?;
        row_ids.push(Some(rid));
    }

    let built_model = Arc::new(ob.build());
    let sess = simplex_session::Session::new(built_model, policy);

    Ok((sess, col_ids, row_ids))
}

fn simplex_terms(
    terms: &[(usize, i64)],
    col_ids: &[simplex_model::column::Id],
) -> Result<simplex_model::term::Terms, lp::LpError> {
    let mapped = terms
        .iter()
        .filter_map(|&(slot, coeff)| col_ids.get(slot).copied().map(|sid| (sid, coeff)));

    simplex_model::term::Terms::from_values(mapped).map_err(|e| lp::LpError::Simplex {
        detail: e.to_string(),
    })
}

pub(crate) fn opt_bounds_to_domain_range(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<domain::Range, lp::LpError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo == hi {
                Ok(domain::Range::Equal(lo))
            } else {
                domain::Range::between(lo, hi).map_err(|_| lp::LpError::Overflow)
            }
        }
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(lp::LpError::Build(model::BuildError::InfiniteConstraint)),
    }
}

fn big_to_domain_bound(val: &BigInt) -> Result<i64, lp::LpError> {
    let v128 = val.to_i128().ok_or(lp::LpError::Overflow)?;
    if !domain::Bounds::admits(v128) {
        return Err(lp::LpError::Overflow);
    }

    i64::try_from(v128).map_err(|_| lp::LpError::Overflow)
}

type OptI64Pair = (Option<i64>, Option<i64>);

fn try_integer_bounds(
    lower: Option<&exact::Rational>,
    upper: Option<&exact::Rational>,
) -> Option<OptI64Pair> {
    let to_bound = |opt: Option<&exact::Rational>| -> Option<Option<i64>> {
        match opt {
            None => Some(None),
            Some(r) => {
                let v = r.as_i128()?;
                if !domain::Bounds::admits(v) {
                    return None;
                }
                Some(i64::try_from(v).ok())
            }
        }
    };

    Some((to_bound(lower)?, to_bound(upper)?))
}

fn combine_integer_terms(raw_terms: &mut [(usize, i128)]) -> Option<(Vec<(usize, i128)>, u128)> {
    raw_terms.sort_unstable_by_key(|&(idx, _)| idx);
    let mut combined: Vec<(usize, i128)> = Vec::with_capacity(raw_terms.len());
    for &(idx, c128) in raw_terms.iter() {
        if let Some((prev_idx, prev_val)) = combined.last_mut()
            && *prev_idx == idx
        {
            *prev_val = prev_val.checked_add(c128)?;
            continue;
        }
        combined.push((idx, c128));
    }
    combined.retain(|&(_, c128)| c128 != 0);

    let mut gcd = 0_u128;
    for &(_, val) in &combined {
        gcd = integer::gcd_u128(gcd, val.unsigned_abs());
    }

    Some((combined, gcd))
}

fn reduce_integer_terms(combined: Vec<(usize, i128)>, divisor: i128) -> Option<Vec<(usize, i64)>> {
    let mut out_terms = Vec::with_capacity(combined.len());
    for (idx, val) in combined {
        let reduced = if divisor > 1 { val / divisor } else { val };
        if !domain::Coefficient::admits(reduced) {
            return None;
        }
        let coeff = i64::try_from(reduced).ok()?;
        if coeff != 0 {
            out_terms.push((idx, coeff));
        }
    }

    Some(out_terms)
}

fn try_fast_integer_row(
    terms: &[(lp::Var, exact::Rational)],
    lower: Option<&exact::Rational>,
    upper: Option<&exact::Rational>,
    num_vars: usize,
) -> Result<Option<lp::session::MirrorRow>, lp::LpError> {
    let Some((lo_i64, hi_i64)) = try_integer_bounds(lower, upper) else {
        return Ok(None);
    };

    let mut raw_terms = Vec::with_capacity(terms.len());
    for (v, c) in terms {
        if v.index() >= num_vars {
            return Err(lp::LpError::UnknownVar(*v));
        }
        if c.is_zero() {
            continue;
        }
        let Some(c128) = c.as_i128() else {
            return Ok(None);
        };
        raw_terms.push((v.index(), c128));
    }

    let Some((combined, mut gcd)) = combine_integer_terms(&mut raw_terms) else {
        return Ok(None);
    };
    if combined.is_empty() {
        if lo_i64.is_some_and(|v| v > 0) || hi_i64.is_some_and(|v| v < 0) {
            return Err(lp::LpError::Build(model::BuildError::UnreachableRow));
        }
        return Ok(Some(lp::session::MirrorRow {
            terms: Vec::new(),
            range: None,
            scale: number::Rational::one(),
        }));
    }

    if let Some(lo) = lo_i64 {
        gcd = integer::gcd_u128(gcd, u128::from(lo.unsigned_abs()));
    }
    if let Some(hi) = hi_i64 {
        gcd = integer::gcd_u128(gcd, u128::from(hi.unsigned_abs()));
    }
    let divisor_i128 = if gcd <= 1 {
        1_i128
    } else {
        let Ok(d) = i128::try_from(gcd) else {
            return Ok(None);
        };
        d
    };

    let Some(out_terms) = reduce_integer_terms(combined, divisor_i128) else {
        return Ok(None);
    };
    if out_terms.is_empty() {
        return Ok(None);
    }

    let reduce_bound = |opt: Option<i64>| -> Option<Option<i64>> {
        match opt {
            None => Some(None),
            Some(v) => {
                let reduced = i128::from(v) / divisor_i128;
                if !domain::Bounds::admits(reduced) {
                    return None;
                }
                Some(i64::try_from(reduced).ok())
            }
        }
    };
    let Some(scaled_lo) = reduce_bound(lo_i64) else {
        return Ok(None);
    };
    let Some(scaled_hi) = reduce_bound(hi_i64) else {
        return Ok(None);
    };
    let range = opt_bounds_to_domain_range(scaled_lo, scaled_hi)?;
    let scale = if divisor_i128 <= 1 {
        number::Rational::one()
    } else {
        let Ok(r) = number::Rational::new(1, divisor_i128) else {
            return Ok(None);
        };
        r
    };

    Ok(Some(lp::session::MirrorRow {
        terms: out_terms,
        range: Some(range),
        scale,
    }))
}

fn try_fast_integer_objective(
    obj: &PendingLpObj,
    num_vars: usize,
) -> Result<Option<lp::session::MirrorObjective>, lp::LpError> {
    let mut raw_terms = Vec::with_capacity(obj.terms.len());
    for (v, c) in &obj.terms {
        if v.index() >= num_vars {
            return Err(lp::LpError::UnknownVar(*v));
        }
        if c.is_zero() {
            continue;
        }
        let Some(mut c128) = c.as_i128() else {
            return Ok(None);
        };
        if obj.sense == model::Sense::Maximize {
            let Some(neg) = c128.checked_neg() else {
                return Ok(None);
            };
            c128 = neg;
        }
        raw_terms.push((v.index(), c128));
    }

    let Some((combined, gcd)) = combine_integer_terms(&mut raw_terms) else {
        return Ok(None);
    };
    let divisor_i128 = if gcd <= 1 {
        1_i128
    } else {
        let Ok(d) = i128::try_from(gcd) else {
            return Ok(None);
        };
        d
    };

    let Some(out_terms) = reduce_integer_terms(combined, divisor_i128) else {
        return Ok(None);
    };

    let sigma = if divisor_i128 <= 1 {
        number::Rational::one()
    } else {
        let Ok(r) = number::Rational::new(1, divisor_i128) else {
            return Ok(None);
        };
        r
    };
    let raw_sense = match obj.sense {
        model::Sense::Minimize => milp_core::raw::RawSense::Minimize,
        model::Sense::Maximize => milp_core::raw::RawSense::Maximize,
    };
    let obj_rescale =
        scale::ObjectiveRescale::new(raw_sense, sigma, obj.constant.clone().into_number());

    Ok(Some(lp::session::MirrorObjective {
        sense: obj.sense,
        terms: out_terms,
        rescale: obj_rescale,
    }))
}
