//! Starting bases for root relaxations, carried across projection, presolve, and restarts.
//!
//! A carried basis is only a hint: a shape or projection mismatch starts cold, while internal
//! invariant faults and simplex engine faults propagate loudly.

use milp_core::space::coord;
use milp_core::{clock, domain, invariant, problem, util};
use milp_heur::submip;
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, direct, session};
use milp_presolve::{postsolve, record};
use milp_simplex::session::snapshot;

use crate as search;
use crate::branch::state;

#[cfg(test)]
mod tests;

/// Basis that a root relaxation starts from.
#[derive(Clone, Copy)]
pub(crate) enum WarmBasis<'a> {
    /// Taken on this formulation, possibly under other cuts.
    Solved(&'a basis::BasisState),
    /// Renamed from another formulation and not yet settled on a relaxation.
    Carried(&'a postsolve::ProblemBasis),
}

impl<'a> WarmBasis<'a> {
    /// Picks the basis to start from, preferring a carried one.
    pub(crate) fn first_of(
        carried: Option<&'a postsolve::ProblemBasis>,
        solved: Option<&'a basis::BasisState>,
    ) -> Option<Self> {
        carried
            .map(Self::Carried)
            .or_else(|| solved.map(Self::Solved))
    }

    /// Loads this basis onto `lp`, the relaxation of `km`, or returns `Ok(false)` to start cold.
    pub(crate) fn load(
        self,
        lp: &mut session::LpSession,
        km: &model::Model,
        clock: &mut clock::DetClock,
    ) -> Result<bool, search::SearchError> {
        match self {
            Self::Solved(state) => Ok(search::load_basis_or_cold(lp, state)?),
            Self::Carried(carried) => match settle(carried, km, lp.lowered(), clock)
                .map_err(|detail| search::SearchError::Invariant { detail })?
            {
                Some(state) => Ok(search::load_basis_or_cold(lp, &state)?),
                None => Ok(false),
            },
        }
    }
}

/// Settles `carried` on the relaxation `lowered` of `km`, leaving its pricing weights behind.
///
/// Returns `Ok(None)` only when the captured shape does not match `lowered`.
fn settle(
    carried: &postsolve::ProblemBasis,
    km: &model::Model,
    lowered: &direct::LoweredModel,
    clock: &mut clock::DetClock,
) -> Result<Option<basis::BasisState>, invariant::Error> {
    let settled = match carried.lower(km, lowered) {
        Ok(settled) => settled,
        Err(err) if err.at() == "postsolve::basis::lower_shape" => return Ok(None),
        Err(err) => return Err(err),
    };
    clock.record(
        clock::CounterFamily::Scan,
        settled
            .touched()
            .saturating_add(util::sat_u64(settled.statuses().len())),
    );
    let statuses: Vec<_> = settled
        .statuses()
        .iter()
        .map(|status| match status {
            basis::BasisStatus::Basic => snapshot::Status::Basic,
            basis::BasisStatus::Lower => snapshot::Status::Lower,
            basis::BasisStatus::Upper => snapshot::Status::Upper,
        })
        .collect();
    let snap = snapshot::Snapshot::from_statuses(&lowered.simplex_model, &statuses)
        .map_err(|_| invariant::Error::new(&"warm::settle::snapshot"))?;
    Ok(Some(basis::BasisState::from_snapshot_only(snap)))
}

/// Renames `carried` onto the problem that `postsolve` lifts from, charging the scan to `clock`.
pub(crate) fn crush(
    carried: &postsolve::ProblemBasis,
    postsolve: &postsolve::Postsolve,
    clock: &mut clock::DetClock,
) -> Result<postsolve::ProblemBasis, invariant::Error> {
    let forward = postsolve.forward()?;
    clock.record(
        clock::CounterFamily::Scan,
        util::sat_u64(
            forward
                .orig_cols()
                .saturating_add(forward.orig_rows())
                .saturating_add(forward.reduced_cols())
                .saturating_add(forward.reduced_rows()),
        ),
    );
    forward.crush_basis(carried)
}

/// Renames the parent basis `hint` of `km` onto its projection `sub_prob` under `spec`.
///
/// Returns `Ok(None)` without a hint of matching shape, when the projection has columns of its own,
/// or when `spec` minimizes another objective, under which the parent basis is not dual feasible.
pub(crate) fn project(
    hint: &submip::WarmBasisHint<'_>,
    km: &model::Model,
    spec: &submip::SubMipSpec,
    sub_prob: &problem::Problem,
    clock: &mut clock::DetClock,
) -> Result<Option<postsolve::ProblemBasis>, invariant::Error> {
    if spec.override_objective.is_some() {
        return Ok(None);
    }
    let Some(lowered) = hint.parent_lowered else {
        return Ok(None);
    };
    let cols = projected_columns(km, spec);
    let rows = projected_rows(km, &cols, sub_prob);
    let card_nnz: usize = (0..km.num_cardinalities())
        .map(|slot| km.cardinality_columns(slot).len())
        .sum();
    clock.record(
        clock::CounterFamily::Scan,
        util::sat_u64(
            km.linear_nnz()
                .saturating_add(card_nnz)
                .saturating_add(sub_prob.constraints().len())
                .saturating_add(spec.tightened_bounds.len())
                .saturating_add(spec.fixed_integers.len())
                .saturating_add(cols.len().saturating_mul(2))
                .saturating_add(rows.len().saturating_mul(2)),
        ),
    );
    let Some(forward) = renaming(&cols, &rows, sub_prob) else {
        return Ok(None);
    };
    let parent = match postsolve::ProblemBasis::capture(hint.basis, km, lowered) {
        Ok(parent) => parent,
        Err(err)
            if matches!(
                err.at(),
                "postsolve::basis::capture_shape" | "postsolve::basis::lowering_shape"
            ) =>
        {
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    forward.crush_basis(&parent).map(Some)
}

/// Renames `state`, taken on the relaxation `lowered` of `old`, onto the restarted `new`.
///
/// Both formulations reduce the same original problem, which links their columns and constraints.
/// Returns `Ok(None)` when `new` has a column that `old` had eliminated or shapes do not match.
pub(crate) fn across_restart(
    state: &basis::BasisState,
    lowered: &direct::LoweredModel,
    old: &state::LevelContext,
    new: &state::LevelContext,
    clock: &mut clock::DetClock,
) -> Result<Option<postsolve::ProblemBasis>, invariant::Error> {
    let before = old.problems.postsolve.forward()?;
    let after = new.problems.postsolve.forward()?;
    clock.record(
        clock::CounterFamily::Scan,
        util::sat_u64(
            before
                .orig_cols()
                .saturating_add(before.orig_rows())
                .saturating_add(before.reduced_cols())
                .saturating_add(before.reduced_rows())
                .saturating_add(after.reduced_cols())
                .saturating_add(after.reduced_rows()),
        ),
    );
    let mut cols = vec![None; before.reduced_cols()];
    for (id, _) in old.problems.original_problem.columns().iter() {
        if let (Some(from), to) = (before.col(id.into())?, after.col(id.into())?) {
            let Some(slot) = cols.get_mut(from.slot()) else {
                return Ok(None);
            };
            *slot = to;
        }
    }
    let mut rows = vec![None; before.reduced_rows()];
    for (id, _) in old.problems.original_problem.constraints().iter() {
        if let (Some(from), to) = (before.row(id.into())?, after.row(id.into())?) {
            let Some(slot) = rows.get_mut(from.slot()) else {
                return Ok(None);
            };
            *slot = to;
        }
    }
    let Some(forward) = renaming(&cols, &rows, &new.problems.problem) else {
        return Ok(None);
    };
    let parent = match postsolve::ProblemBasis::capture(state, &old.problems.kernel_model, lowered)
    {
        Ok(parent) => parent,
        Err(err)
            if matches!(
                err.at(),
                "postsolve::basis::capture_shape" | "postsolve::basis::lowering_shape"
            ) =>
        {
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    forward.crush_basis(&parent).map(Some)
}

/// Builds the map that sends each column and constraint to its listed image in `onto`.
fn renaming(
    cols: &[Option<coord::PresolvedCol>],
    rows: &[Option<coord::PresolvedRow>],
    onto: &problem::Problem,
) -> Option<postsolve::ForwardMap> {
    let mut sources = vec![None; onto.columns().len()];
    for (slot, image) in cols.iter().enumerate() {
        if let Some(image) = image {
            *sources.get_mut(image.slot())? = Some(coord::OrigCol::new(u32::try_from(slot).ok()?));
        }
    }
    let map = postsolve::PostsolveMap {
        orig_cols: cols.len(),
        reduced_cols: sources.len(),
        col_fates: cols
            .iter()
            .map(|image| match *image {
                Some(image) => postsolve::Fate::Kept(image),
                None => postsolve::Fate::Fixed {
                    value: 0,
                    fixing: record::Fixing::FixedInitially,
                },
            })
            .collect(),
        row_fates: rows
            .iter()
            .map(|image| match *image {
                Some(constraint) => postsolve::RowFate::Kept {
                    constraint,
                    constant: 0,
                },
                None => postsolve::RowFate::Removed,
            })
            .collect(),
        reduced_to_orig: sources.into_iter().collect::<Option<_>>()?,
        substitutions: Vec::new(),
        transforms: Vec::new(),
        obj_offsets: Vec::new(),
        runs: Vec::new(),
    };
    postsolve::Postsolve::from_map(map, Vec::new())
        .with_reduced(onto)
        .forward()
        .ok()
}

/// Image of every column of `km` in its projection under `spec`, which lists the unfixed columns
/// in order.
fn projected_columns(
    km: &model::Model,
    spec: &submip::SubMipSpec,
) -> Vec<Option<coord::PresolvedCol>> {
    let mut boxes: Vec<_> = km
        .columns()
        .iter()
        .map(|col| (col.lower.finite(), col.upper.finite()))
        .collect();
    for &(col, side, value) in &spec.tightened_bounds {
        if let Some((lower, upper)) = boxes.get_mut(col.slot()) {
            match side {
                domain::Side::Lower => *lower = Some(lower.map_or(value, |cur| cur.max(value))),
                domain::Side::Upper => *upper = Some(upper.map_or(value, |cur| cur.min(value))),
            }
        }
    }
    for &(col, value) in &spec.fixed_integers {
        if let Some(bounds) = boxes.get_mut(col.slot()) {
            *bounds = (Some(value), Some(value));
        }
    }
    let mut next = 0_u32;
    boxes
        .into_iter()
        .map(|(lower, upper)| {
            (lower.is_none() || lower != upper).then(|| {
                let id = coord::PresolvedCol::new(next);
                next = next.saturating_add(1);
                id
            })
        })
        .collect()
}

/// Image of every constraint of `km` in its projection `sub_prob`, which lists the surviving ones
/// of each kind in order.
///
/// Of rows that project onto the same terms, an earlier one may stand in for the survivor.
fn projected_rows(
    km: &model::Model,
    cols: &[Option<coord::PresolvedCol>],
    sub_prob: &problem::Problem,
) -> Vec<Option<coord::PresolvedRow>> {
    let image = |col: problem::column::Id| {
        let image = cols.get(col.slot()).copied().flatten();
        image.map(coord::PresolvedCol::id)
    };
    let total = km
        .num_linear()
        .saturating_add(km.num_indicators())
        .saturating_add(km.num_cardinalities());
    let mut rows = vec![None; total];

    let mut linear = sub_prob
        .constraints()
        .iter()
        .filter_map(|(id, row)| match row.kind() {
            problem::constraint::ConstraintKind::Linear(lin) => Some((id, lin.terms())),
            _ => None,
        })
        .peekable();
    for (slot, row) in km.linear_rows().iter().enumerate() {
        let terms = km
            .linear_terms(slot)
            .iter()
            .filter_map(|term| image(term.column).map(|col| (col, term.coeff)));
        if let Some((id, _)) = linear.next_if(|(_, kept)| kept.iter().copied().eq(terms))
            && let Some(entry) = rows.get_mut(row.id.slot())
        {
            *entry = Some(id.into());
        }
    }

    let mut cards = sub_prob
        .constraints()
        .iter()
        .filter_map(|(id, row)| match row.kind() {
            problem::constraint::ConstraintKind::Cardinality(card) => Some((id, card.columns())),
            _ => None,
        })
        .peekable();
    for (slot, card) in km.cardinalities().iter().enumerate() {
        let members = km
            .cardinality_columns(slot)
            .iter()
            .filter_map(|&col| image(col));
        if let Some((id, _)) = cards.next_if(|(_, kept)| kept.iter().copied().eq(members))
            && let Some(entry) = rows.get_mut(card.id.slot())
        {
            *entry = Some(id.into());
        }
    }
    rows
}
