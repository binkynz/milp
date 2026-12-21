//! Scaled-space mirror model state and simplex session construction/mutation helpers.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_traits::Zero as _;

use milp_exact::number;
use milp_simplex::{model as simplex_model, policy as simplex_policy, session as simplex_session};

use crate::scale;

/// Owned scaled-space mirror model kept synchronized with the live simplex session.
pub struct SessionModel {
    col_ids: Vec<simplex_model::column::Id>,
    row_ids: Vec<Option<simplex_model::row::Id>>,
    prime_bounds: Vec<(Option<i64>, Option<i64>)>,
    rows: Vec<crate::MirrorRow>,
    objective: crate::MirrorObjective,
    col_scales: Vec<number::Rational>,
    scale_gen: u64,
}

impl SessionModel {
    pub(super) fn new(
        col_ids: Vec<simplex_model::column::Id>,
        row_ids: Vec<Option<simplex_model::row::Id>>,
        prime_bounds: Vec<(Option<i64>, Option<i64>)>,
        rows: Vec<crate::MirrorRow>,
        objective: crate::MirrorObjective,
        col_scales: Vec<number::Rational>,
    ) -> Self {
        Self {
            col_ids,
            row_ids,
            prime_bounds,
            rows,
            objective,
            col_scales,
            scale_gen: 0,
        }
    }

    /// Number of structural variables.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.prime_bounds.len()
    }

    /// Number of mirror rows.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Simplex column identifiers in variable-slot order.
    #[must_use]
    pub fn col_ids(&self) -> &[simplex_model::column::Id] {
        &self.col_ids
    }

    /// Simplex row identifiers in row-slot order (`None` for tautological empty rows).
    #[must_use]
    pub fn row_ids(&self) -> &[Option<simplex_model::row::Id>] {
        &self.row_ids
    }

    /// Scaled-space `(lower, upper)` bounds in variable-slot order.
    #[must_use]
    pub fn prime_bounds(&self) -> &[(Option<i64>, Option<i64>)] {
        &self.prime_bounds
    }

    /// Scaled mirror rows.
    #[must_use]
    pub fn rows(&self) -> &[crate::MirrorRow] {
        &self.rows
    }

    /// Scaled mirror objective.
    #[must_use]
    pub const fn objective(&self) -> &crate::MirrorObjective {
        &self.objective
    }

    /// Column scaling factors mapping original `x` to scaled `x_s = cs * x`.
    #[must_use]
    pub fn col_scales(&self) -> &[number::Rational] {
        &self.col_scales
    }

    /// Generation counter incremented whenever column scaling changes.
    #[must_use]
    pub const fn scale_gen(&self) -> u64 {
        self.scale_gen
    }

    /// Returns a borrowed [`crate::MirrorView`] over this model.
    #[must_use]
    pub fn as_view(&self) -> crate::MirrorView<'_> {
        crate::MirrorView {
            prime_bounds: &self.prime_bounds,
            rows: &self.rows,
            objective: &self.objective,
            col_scales: &self.col_scales,
            col_ids: &self.col_ids,
        }
    }

    /// Returns the unscaled exact `(lower, upper)` bounds of `var`, or `None` if unknown.
    #[must_use]
    pub fn unscaled_bounds(
        &self,
        var: crate::Var,
    ) -> Option<(Option<number::Rational>, Option<number::Rational>)> {
        let &(lo_opt, hi_opt) = self.prime_bounds.get(var.index())?;
        let cs = self.col_scales.get(var.index())?;
        let unscale_ep = |opt: Option<i64>| -> Option<Option<number::Rational>> {
            match opt {
                None => Some(None),
                Some(v) => {
                    let num = number::Rational::from(i128::from(v));
                    Some(Some(num.checked_div(cs)?))
                }
            }
        };
        Some((unscale_ep(lo_opt)?, unscale_ep(hi_opt)?))
    }

    /// Builds a dense minimization cost vector indexed by column slot.
    #[must_use]
    pub fn costs_min_vec(&self) -> Vec<i64> {
        let mut costs_min = vec![0_i64; self.prime_bounds.len()];
        for &(slot, coeff) in &self.objective.terms {
            if let Some(dst) = costs_min.get_mut(slot) {
                *dst = coeff;
            }
        }
        costs_min
    }

    /// Finds the mirror row slot corresponding to simplex row `rid`.
    #[must_use]
    pub fn find_user_row(&self, rid: simplex_model::row::Id) -> Option<usize> {
        self.row_ids.iter().position(|opt| *opt == Some(rid))
    }

    pub(super) fn push_empty_row(&mut self) {
        self.rows.push(crate::MirrorRow {
            terms: Vec::new(),
            range: None,
            scale: number::Rational::one(),
        });
        self.row_ids.push(None);
    }

    pub(super) fn set_prime_bounds(&mut self, idx: usize, pair: (Option<i64>, Option<i64>)) {
        if let Some(slot) = self.prime_bounds.get_mut(idx) {
            *slot = pair;
        }
    }

    pub(super) fn set_col_scale(&mut self, idx: usize, cs: number::Rational) {
        if let Some(slot) = self.col_scales.get_mut(idx) {
            *slot = cs;
        }
    }

    pub(super) fn bump_scale_gen(&mut self) {
        self.scale_gen = self.scale_gen.wrapping_add(1);
    }

    pub(super) fn set_ids(
        &mut self,
        col_ids: Vec<simplex_model::column::Id>,
        row_ids: Vec<Option<simplex_model::row::Id>>,
    ) {
        self.col_ids = col_ids;
        self.row_ids = row_ids;
    }

    pub(super) fn swap_rescaled(
        &mut self,
        next_bounds: Vec<(Option<i64>, Option<i64>)>,
        next_rows: Vec<crate::MirrorRow>,
        next_obj: crate::MirrorObjective,
        next_scales: Vec<number::Rational>,
    ) -> RescaledParts {
        RescaledParts {
            full_bounds: std::mem::replace(&mut self.prime_bounds, next_bounds),
            rows: std::mem::replace(&mut self.rows, next_rows),
            obj: std::mem::replace(&mut self.objective, next_obj),
            col_scales: std::mem::replace(&mut self.col_scales, next_scales),
        }
    }

    pub(super) fn restore_rescaled(
        &mut self,
        full_bounds: Vec<(Option<i64>, Option<i64>)>,
        rows: Vec<crate::MirrorRow>,
        obj: crate::MirrorObjective,
        col_scales: Vec<number::Rational>,
        scale_gen: u64,
    ) {
        self.prime_bounds = full_bounds;
        self.rows = rows;
        self.objective = obj;
        self.col_scales = col_scales;
        self.scale_gen = scale_gen;
    }
}

/// Previous mirror scaling state returned by `SessionModel::swap_rescaled`.
pub(super) struct RescaledParts {
    pub(super) full_bounds: Vec<(Option<i64>, Option<i64>)>,
    pub(super) rows: Vec<crate::MirrorRow>,
    pub(super) obj: crate::MirrorObjective,
    pub(super) col_scales: Vec<number::Rational>,
}

/// Tuple returned by [`rebuild_simplex_session`].
pub type RebuiltSimplexSession = (
    simplex_session::Session,
    Vec<simplex_model::column::Id>,
    Vec<Option<simplex_model::row::Id>>,
);

/// Builds a fresh [`simplex_session::Session`] from scaled-space bounds, rows, objective, and
/// simplex policy.
pub(crate) fn rebuild_simplex_session(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    obj: &crate::MirrorObjective,
    policy: simplex_policy::SimplexPolicy,
) -> Result<RebuiltSimplexSession, crate::LpError> {
    let mut pb = simplex_model::builder::Builder::new();
    let mut col_ids = Vec::with_capacity(prime_bounds.len());
    for &(lo, hi) in prime_bounds {
        let bounds = scale::check_domain_bounds(lo, hi)?;
        let steering = scale::steering_from_bounds(lo, hi);
        let sid = pb
            .steered(bounds, steering)
            .map_err(crate::map_simplex_build_err)?;
        col_ids.push(sid);
    }

    let obj_terms = simplex_terms(&obj.terms, &col_ids)?;
    let (mut ob, _) = pb
        .objective(obj_terms)
        .map_err(|rej| crate::map_simplex_build_err(rej.error()))?;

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
        let rid = ob.row(st, range).map_err(crate::map_simplex_build_err)?;
        row_ids.push(Some(rid));
    }

    let built_model = Arc::new(ob.build());
    let sess = simplex_session::Session::new(built_model, policy);

    Ok((sess, col_ids, row_ids))
}

pub(super) fn scale_rational_mirror_row(
    terms: &[(crate::Var, number::Rational)],
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
    col_scales: &[number::Rational],
) -> Result<crate::MirrorRow, crate::LpError> {
    if let (Some(lo), Some(hi)) = (lower, upper)
        && lo > hi
    {
        return Err(crate::LpError::EmptyBounds);
    }

    let num_vars = col_scales.len();
    let mut combined: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for (v, c) in terms {
        if v.index() >= num_vars {
            return Err(crate::LpError::UnknownVar(*v));
        }
        if c.is_zero() {
            continue;
        }
        let cs = col_scales
            .get(v.index())
            .ok_or(crate::LpError::UnknownVar(*v))?;
        let term_rat = c.to_big_rational() / cs.to_big_rational();
        let next = match combined.remove(&v.index()) {
            Some(prev) => prev + term_rat,
            None => term_rat,
        };
        if !next.is_zero() {
            combined.insert(v.index(), next);
        }
    }

    if combined.is_empty() {
        if lower.is_some_and(number::Rational::is_positive)
            || upper.is_some_and(number::Rational::is_negative)
        {
            return Err(crate::LpError::UnreachableRow);
        }
        return Ok(crate::MirrorRow {
            terms: Vec::new(),
            range: None,
            scale: number::Rational::one(),
        });
    }

    let rat_iter = combined
        .into_iter()
        .map(|(idx, big)| (idx, number::Rational::from_big(big)));
    let (scaled, factor) =
        scale::scale_rational_row_with_scale(rat_iter, lower.cloned(), upper.cloned())?;
    let domain_range = scale::opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;

    Ok(crate::MirrorRow {
        terms: scaled.terms,
        range: Some(domain_range),
        scale: factor,
    })
}

pub(super) fn append_rational_row(
    model: &mut SessionModel,
    session: &mut simplex_session::Session,
    terms: &[(crate::Var, number::Rational)],
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
) -> Result<crate::Row, crate::LpError> {
    let slot = u32::try_from(model.num_rows()).map_err(|_| crate::LpError::Overflow)?;
    let row = scale_rational_mirror_row(terms, lower, upper, model.col_scales())?;
    if row.terms.is_empty() || row.range.is_none() {
        model.push_empty_row();
        return Ok(crate::Row::from_slot(slot));
    }
    let Some(range) = row.range else {
        model.push_empty_row();
        return Ok(crate::Row::from_slot(slot));
    };
    let st = simplex_terms(&row.terms, model.col_ids())?;
    let rid = session
        .append_row(st, range)
        .map_err(|e| crate::LpError::Simplex {
            detail: e.to_string(),
        })?;
    model.rows.push(row);
    model.row_ids.push(Some(rid));

    Ok(crate::Row::from_slot(slot))
}

pub(super) fn replace_objective(
    model: &mut SessionModel,
    session: &mut simplex_session::Session,
    sense: crate::LpSense,
    terms: &[(crate::Var, number::Rational)],
    constant: &number::Rational,
) -> Result<(), crate::LpError> {
    let num_vars = model.num_vars();
    let mut mapped = Vec::with_capacity(terms.len());
    for (v, c) in terms {
        if v.index() >= num_vars {
            return Err(crate::LpError::UnknownVar(*v));
        }
        mapped.push((v.index(), c.clone()));
    }
    let next_obj = scale::scale_objective(sense, &mapped, constant, model.col_scales())?;
    let st = simplex_terms(&next_obj.terms, model.col_ids())?;
    session
        .replace_objective(st)
        .map_err(|e| crate::LpError::Simplex {
            detail: e.to_string(),
        })?;
    model.objective = next_obj;

    Ok(())
}

fn simplex_terms(
    terms: &[(usize, i64)],
    col_ids: &[simplex_model::column::Id],
) -> Result<simplex_model::term::Terms, crate::LpError> {
    let mapped = terms
        .iter()
        .filter_map(|&(slot, coeff)| col_ids.get(slot).copied().map(|sid| (sid, coeff)));

    simplex_model::term::Terms::from_values(mapped).map_err(|e| crate::LpError::Simplex {
        detail: e.to_string(),
    })
}
