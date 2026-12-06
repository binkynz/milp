//! Neighborhood sub-MIP construction (`Rins`, `Rens`, `LocalBranching`, `Proximity`, `Fixing`).

use std::cmp::Ordering;

use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_core::model::{builder, column, level, problem, row};

use crate::config::types;
use crate::node;
use crate::primal::submip;

/// Problem, level, domain bounds, and neighborhood kind inside [`NeighborhoodSpec`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SubMipTarget<'a> {
    /// Parent working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Active domain bounds at the parent node/root.
    pub bounds: &'a [domain::Bounds],
    /// Neighborhood kind (`Rins`, `Rens`, `LocalBranching`, `Proximity`, or `Fixing`).
    pub kind: submip::SubMipKind,
}

/// Optional primal and partial-fixing hints inside [`NeighborhoodSpec`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubMipHints<'a> {
    /// Reference LP relaxation primal values (`Rins` / `Rens`).
    pub relaxed: Option<&'a [f64]>,
    /// Reference incumbent integer values (`Rins`, `LocalBranching`, `Proximity`).
    pub incumbent: Option<&'a [i64]>,
    /// Pre-propagated partial `(column, value)` integer fixings for `Fixing`.
    pub fixed_assignments: Option<&'a [(column::Id, i64)]>,
}

/// Neighborhood construction thresholds inside [`NeighborhoodSpec`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeighborhoodParams {
    /// Minimum fixed-integer ratio in per-mille (`0..=1_000`) for soft `Rins`/`Rens`.
    pub floor_per_mille: types::PerMille,
    /// Hamming-ball radius `k` for `LocalBranching`.
    pub radius: u32,
    /// Linear objective cutoff `c^T x <= target_linear` for `Proximity`.
    pub proximity_target_linear: Option<i64>,
}

/// Specification used to construct a neighborhood sub-MIP child problem.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NeighborhoodSpec<'a> {
    /// Parent problem, active level, domain bounds, and neighborhood kind.
    pub target: SubMipTarget<'a>,
    /// Reference LP values, incumbent values, and partial fixings.
    pub hints: SubMipHints<'a>,
    /// Fixing-floor, Hamming-radius, and proximity-target parameters.
    pub params: NeighborhoodParams,
}

impl<'a> NeighborhoodSpec<'a> {
    /// Creates a [`NeighborhoodSpec`] for `kind`.
    #[must_use]
    pub fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        kind: submip::SubMipKind,
    ) -> Self {
        Self {
            target: SubMipTarget {
                problem,
                active_level,
                bounds,
                kind,
            },
            hints: SubMipHints {
                relaxed: None,
                incumbent: None,
                fixed_assignments: None,
            },
            params: NeighborhoodParams {
                floor_per_mille: const { types::PerMille::const_or_zero(250) },
                radius: 20,
                proximity_target_linear: None,
            },
        }
    }

    /// Attaches reference LP relaxation and/or incumbent primal vectors.
    #[must_use]
    pub const fn with_references(
        mut self,
        relaxed: Option<&'a [f64]>,
        incumbent: Option<&'a [i64]>,
    ) -> Self {
        self.hints.relaxed = relaxed;
        self.hints.incumbent = incumbent;
        self
    }

    /// Attaches partial integer fixings for [`submip::SubMipKind::Fixing`].
    #[must_use]
    pub const fn with_fixed_assignments(
        mut self,
        fixed_assignments: Option<&'a [(column::Id, i64)]>,
    ) -> Self {
        self.hints.fixed_assignments = fixed_assignments;
        self
    }

    /// Sets the soft fixing floor in per-mille, Hamming radius, and proximity target.
    #[must_use]
    pub const fn with_params(
        mut self,
        floor_per_mille: types::PerMille,
        radius: u32,
        proximity_target_linear: Option<i64>,
    ) -> Self {
        self.params.floor_per_mille = floor_per_mille;
        self.params.radius = radius;
        self.params.proximity_target_linear = proximity_target_linear;
        self
    }
}

pub(crate) fn build_rins(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let lp = spec.hints.relaxed?;
    let inc = spec.hints.incumbent?;
    let mut updated = base_boxes.to_vec();
    let mut fixed_count = 0_usize;
    let mut total_ints = 0_usize;
    let mut soft_pool: Vec<(f64, column::Id, i64)> = Vec::new();

    for (col_id, col_def) in spec.target.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let lv = lp.get(col_id.slot()).copied().unwrap_or(0.0);
        let iv = inc
            .get(col_id.slot())
            .copied()
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper());
        let diff = (lv - iv.to_f64().unwrap_or(0.0)).abs();
        if diff <= node::INTEGRALITY_EPS {
            if let Ok(fb) = domain::Bounds::fixed(iv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        } else {
            soft_pool.push((diff, col_id, iv));
        }
    }

    if total_ints <= 1 {
        return None;
    }
    let target = (total_ints
        .saturating_mul(usize::try_from(spec.params.floor_per_mille.get()).unwrap_or(0)))
    .div_ceil(1_000)
    .min(total_ints.saturating_sub(1));
    if fixed_count < target {
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, col_id, iv) in soft_pool {
            if fixed_count >= target {
                break;
            }
            if let Ok(fb) = domain::Bounds::fixed(iv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        }
    }
    if fixed_count == 0 || fixed_count >= total_ints {
        return None;
    }

    rebuild_with_bounds(spec.target.problem, &updated, &[], None)
}

/// Controls whether fractional variables in [`build_rens_with_mode`] are floor/ceil tightened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RensFractionalMode {
    Tighten,
    LeaveOpen,
}

pub(crate) fn build_rens(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    build_rens_with_mode(spec, base_boxes, RensFractionalMode::Tighten)
}

pub(crate) fn build_rens_with_mode(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
    fractional_mode: RensFractionalMode,
) -> Option<problem::MipProblem> {
    let lp = spec.hints.relaxed?;
    let mut updated = base_boxes.to_vec();
    let mut fixed_count = 0_usize;
    let mut tightened_count = 0_usize;
    let mut total_ints = 0_usize;
    let mut extra_cands: Vec<(f64, u64, column::Id, i64)> = Vec::new();
    let mut abs_costs = vec![0_u64; spec.target.problem.columns().len()];
    if let Some(lvl) = spec
        .target
        .problem
        .objectives()
        .level(spec.target.active_level)
        && let Some(obj) = spec.target.problem.objectives().objective(lvl.objective())
    {
        for (col_id, coeff) in obj.terms() {
            if let Some(cell) = abs_costs.get_mut(col_id.slot()) {
                *cell = (*cell).max(coeff.unsigned_abs());
            }
        }
    }

    for (col_id, col_def) in spec.target.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let lv = lp.get(col_id.slot()).copied().unwrap_or(0.0);
        if !lv.is_finite() {
            continue;
        }
        let rounded = lv.round();
        let diff = (lv - rounded).abs();
        if diff <= node::INTEGRALITY_EPS
            && let Some(rv) = rounded.to_i64()
        {
            let rv = rv.clamp(b.lower(), b.upper());
            if let Ok(fb) = domain::Bounds::fixed(rv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        } else {
            if let Some(target) = rounded.to_i64() {
                let clamped = target.clamp(b.lower(), b.upper());
                let cost = abs_costs.get(col_id.slot()).copied().unwrap_or(0);
                extra_cands.push((diff, cost, col_id, clamped));
            }
            if fractional_mode == RensFractionalMode::Tighten
                && let (Some(lo_raw), Some(hi_raw)) = (lv.floor().to_i64(), lv.ceil().to_i64())
            {
                let lo = lo_raw.clamp(b.lower(), b.upper());
                let hi = hi_raw.clamp(lo, b.upper());
                if (lo > b.lower() || hi < b.upper())
                    && let Ok(nb) = domain::Bounds::new(lo, hi)
                    && let Some(slot) = updated.get_mut(col_id.slot())
                {
                    *slot = nb;
                    tightened_count = tightened_count.saturating_add(1);
                }
            }
        }
    }

    if total_ints <= 1 {
        return None;
    }
    let required = usize::try_from(
        u128::from(spec.params.floor_per_mille.get())
            .saturating_mul(u128::try_from(total_ints).unwrap_or(u128::MAX))
            .div_ceil(1_000_u128),
    )
    .unwrap_or(usize::MAX)
    .min(total_ints.saturating_sub(1));
    if fractional_mode == RensFractionalMode::Tighten
        && fixed_count < required
        && !extra_cands.is_empty()
    {
        extra_cands.sort_by(|(ld, lc, lid, _), (rd, rc, rid, _)| {
            ld.total_cmp(rd)
                .then_with(|| rc.cmp(lc))
                .then_with(|| lid.cmp(rid))
        });
        let need = required.saturating_sub(fixed_count);
        for (_, _, col_id, target) in extra_cands.into_iter().take(need) {
            if let Ok(fb) = domain::Bounds::fixed(target)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        }
    }
    if (fixed_count == 0 && tightened_count == 0) || fixed_count >= total_ints {
        return None;
    }

    rebuild_with_bounds(spec.target.problem, &updated, &[], None)
}

pub(crate) fn build_fixing(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let fixed = spec.hints.fixed_assignments?;
    if fixed.is_empty() {
        return None;
    }
    let mut updated = base_boxes.to_vec();
    let mut applied = 0_usize;
    for &(col_id, val) in fixed {
        let Some(col_def) = spec.target.problem.columns().get(col_id) else {
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = updated.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        let clamped = val.clamp(b.lower(), b.upper());
        if let Ok(fb) = domain::Bounds::fixed(clamped)
            && let Some(slot) = updated.get_mut(col_id.slot())
        {
            *slot = fb;
            applied = applied.saturating_add(1);
        }
    }
    if applied == 0 {
        return None;
    }
    let remaining_ints = spec
        .target
        .problem
        .columns()
        .iter()
        .filter(|(cid, cdef)| {
            cdef.integrality() == column::Integrality::Integer
                && updated.get(cid.slot()).is_some_and(|b| !b.is_fixed())
        })
        .count();
    if remaining_ints == 0 {
        return None;
    }

    rebuild_with_bounds(spec.target.problem, &updated, &[], None)
}

pub(crate) fn build_local_branching(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let inc = spec.hints.incumbent?;
    let mut terms = Vec::new();
    let mut ones = 0_i64;
    let mut binaries = 0_u32;

    for (col_id, col_def) in spec.target.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.lower() == 0 && b.upper() == 1 {
            binaries = binaries.saturating_add(1);
            let iv = inc.get(col_id.slot()).copied().unwrap_or(0);
            if iv == 1 {
                terms.push((col_id, -1));
                ones = ones.saturating_add(1);
            } else {
                terms.push((col_id, 1));
            }
        }
    }
    if binaries <= 2 || spec.params.radius == 0 || spec.params.radius >= binaries {
        return None;
    }
    let rhs = i64::from(spec.params.radius).checked_sub(ones)?;
    let extra_row = row::Row::at_most(terms, rhs, row::Origin::Level(spec.target.active_level));

    rebuild_with_bounds(spec.target.problem, base_boxes, &[extra_row], None)
}

pub(crate) fn build_proximity(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let inc = spec.hints.incumbent?;
    let target_linear = spec.params.proximity_target_linear?;
    let lvl = spec
        .target
        .problem
        .objectives()
        .level(spec.target.active_level)?;
    let obj = spec
        .target
        .problem
        .objectives()
        .objective(lvl.objective())?;
    let cutoff_row = row::Row::at_most(
        obj.terms().to_vec(),
        target_linear,
        row::Origin::Level(spec.target.active_level),
    );

    let mut hamming_terms = Vec::new();
    let mut ones = 0_i128;
    for (col_id, col_def) in spec.target.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.lower() == 0 && b.upper() == 1 {
            let iv = inc.get(col_id.slot()).copied().unwrap_or(0);
            if iv == 1 {
                hamming_terms.push((col_id, -1_i64));
                ones = ones.saturating_add(1);
            } else {
                hamming_terms.push((col_id, 1_i64));
            }
        }
    }
    if hamming_terms.is_empty() {
        return None;
    }

    rebuild_with_bounds(
        spec.target.problem,
        base_boxes,
        &[cutoff_row],
        Some((hamming_terms, ones)),
    )
}

pub(crate) fn rebuild_with_bounds(
    src: &problem::MipProblem,
    bounds: &[domain::Bounds],
    extra_rows: &[row::Row],
    override_obj: Option<(Vec<(column::Id, i64)>, i128)>,
) -> Option<problem::MipProblem> {
    let mut built = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(src.columns().len());

    for (idx, (_, col_def)) in src.columns().iter().enumerate() {
        let b = bounds.get(idx).copied()?;
        let new_col = column::Column::from_domain(b, col_def.integrality());
        col_ids.push(built.add_column(new_col).ok()?);
    }

    let remap_terms = |terms: &[(column::Id, i64)]| -> Option<Vec<(column::Id, i64)>> {
        terms
            .iter()
            .map(|&(c, coeff)| Some((*col_ids.get(c.slot())?, coeff)))
            .collect()
    };

    for (_, r_def) in src.rows().iter() {
        let terms = remap_terms(r_def.terms())?;
        built
            .add_row(row::Row::from_domain(
                terms,
                r_def.domain_range(),
                r_def.origin(),
            ))
            .ok()?;
    }
    for er in extra_rows {
        let terms = remap_terms(er.terms())?;
        built
            .add_row(row::Row::from_domain(terms, er.domain_range(), er.origin()))
            .ok()?;
    }

    if let Some((hamming_terms, offset)) = override_obj {
        let mapped = remap_terms(&hamming_terms)?;
        let oid = built.objective(mapped).ok()?;
        built
            .level(level::Level::new(
                oid,
                offset,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
    } else {
        let mut obj_ids = Vec::new();
        for obj in src.objectives().objectives() {
            let mapped = remap_terms(obj.terms())?;
            obj_ids.push(built.objective(mapped).ok()?);
        }
        for (_, lvl) in src.objectives().levels() {
            let oid = *obj_ids.get(lvl.objective().slot())?;
            built
                .level(level::Level::new(
                    oid,
                    lvl.offset(),
                    lvl.grid(),
                    lvl.rule(),
                    None,
                    lvl.position(),
                ))
                .ok()?;
        }
    }

    let built_prob = built.build();
    let _ = Ordering::Equal;
    built_prob.with_families(src.families().clone()).ok()
}
