//! Activity propagation sweeps, post-sweep level-row re-elision, and problem reconstruction.

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_heur as heur;
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use super::face_fixings;
use super::lower_hold;
use crate as search;

pub(super) enum SweepOutcome {
    Infeasible,
    Tightened(Vec<problem::column::Column>),
}

pub(super) fn run_activity_sweep(
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    clock: &mut clock::DetClock,
) -> Result<SweepOutcome, search::SearchError> {
    let km = Arc::new(model::Model::from_problem(prob)?);
    let mut kt = trail::Trail::from_model(&km);
    let st = structure::Structure::default();
    let mut prop = propagation::Propagation::new(Arc::clone(&km));
    clock.record(
        clock::CounterFamily::Scan,
        prop.setup_ops()
            .saturating_add(heur::verify::trail_setup_ops(&km, None)),
    );

    let sweep_cap = policy::DetBudget::from_ticks(1_024)
        .sub_ticks()
        .max(u64::try_from(km.total_nnz().saturating_mul(16)).unwrap_or(u64::MAX / 4));
    let mut frame = clock.push_frame_sub_ticks(sweep_cap.max(1));
    let outcome = prop.propagate(&mut kt, &st, active_level, None, frame.clock_mut());
    let _ = frame.finish();
    match outcome {
        propagation::PropagateOutcome::Consistent { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {}
        propagation::PropagateOutcome::Conflict { .. } => {
            return Ok(SweepOutcome::Infeasible);
        }
        propagation::PropagateOutcome::Invariant(err) => {
            return Err(search::SearchError::Invariant { detail: err });
        }
    }

    let mut cols: Vec<problem::column::Column> = prob.columns().iter().map(|(_, c)| *c).collect();
    for (slot, cbox) in kt.boxes().iter().enumerate() {
        let Some(col) = cols.get_mut(slot) else {
            continue;
        };
        let lo = match cbox.lower {
            domain::Endpoint::Finite(v) => problem::column::Side::Finite(v),
            domain::Endpoint::Free => problem::column::Side::Free,
        };
        let hi = match cbox.upper {
            domain::Endpoint::Finite(v) => problem::column::Side::Finite(v),
            domain::Endpoint::Free => problem::column::Side::Free,
        };
        if let (problem::column::Side::Finite(l), problem::column::Side::Finite(u)) = (lo, hi)
            && l > u
        {
            return Ok(SweepOutcome::Infeasible);
        }
        *col = problem::column::Column::sided(lo, hi, col.integrality()).map_err(|err| {
            search::SearchError::Model {
                detail: err.to_string(),
            }
        })?;
    }

    Ok(SweepOutcome::Tightened(cols))
}

/// Re-elides every level row against `cols`, returning `false` once one is infeasible.
pub(super) fn re_elide_level_rows(
    cols: &mut [problem::column::Column],
    constraints: &mut [Option<problem::constraint::Constraint>],
) -> Result<bool, search::SearchError> {
    for slot in constraints.iter_mut() {
        let Some(con) = slot.as_ref() else {
            continue;
        };
        if !matches!(con.origin(), problem::constraint::Origin::Level(_)) {
            continue;
        }
        let Some(lin) = con.as_linear() else {
            continue;
        };
        match elide_level_row(cols, lin)? {
            LevelRowOutcome::Unchanged => {}
            LevelRowOutcome::Redundant => *slot = None,
            LevelRowOutcome::Infeasible => return Ok(false),
            LevelRowOutcome::Shortened(next_lin) => {
                *slot = Some(problem::constraint::Constraint::linear(
                    next_lin,
                    con.origin(),
                ));
            }
        }
    }

    Ok(true)
}

/// What the current column bounds make of one level row.
enum LevelRowOutcome {
    Unchanged,
    /// Implied by the column bounds, possibly after moving into one of them.
    Redundant,
    Infeasible,
    /// Equivalent row without its fixed columns.
    Shortened(problem::constraint::LinearConstraint),
}

/// A level row's fixed part, its unfixed terms, and their activity span.
struct LevelRowActivity {
    shift: i128,
    kept: Vec<(problem::column::Id, i64)>,
    /// Smallest activity of `kept`, `None` when unbounded.
    min: Option<i128>,
    /// Largest activity of `kept`, `None` when unbounded.
    max: Option<i128>,
}

impl LevelRowActivity {
    /// Scans `lin` over `cols`; `None` when a sum overflows or a column is unknown.
    fn scan(
        cols: &[problem::column::Column],
        lin: &problem::constraint::LinearConstraint,
    ) -> Option<Self> {
        let mut shift = 0_i128;
        let mut kept = Vec::with_capacity(lin.terms().len());
        let mut span_min = 0_i128;
        let mut span_max = 0_i128;
        let mut open_min = false;
        let mut open_max = false;

        for &(col_id, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(fixed_val) = face_fixings::fixed_col_value(cols, col_id) {
                let prod = i128::from(coeff).checked_mul(i128::from(fixed_val))?;
                shift = shift.checked_add(prod)?;
                continue;
            }
            kept.push((col_id, coeff));
            let col = cols.get(col_id.slot())?;
            let a = i128::from(coeff);
            let lo = col
                .lower()
                .finite()
                .and_then(|v| a.checked_mul(i128::from(v)));
            let hi = col
                .upper()
                .finite()
                .and_then(|v| a.checked_mul(i128::from(v)));
            let (t_min, t_max) = if coeff > 0 { (lo, hi) } else { (hi, lo) };
            match t_min {
                Some(v) => span_min = span_min.checked_add(v)?,
                None => open_min = true,
            }
            match t_max {
                Some(v) => span_max = span_max.checked_add(v)?,
                None => open_max = true,
            }
        }

        Some(Self {
            shift,
            kept,
            min: (!open_min).then_some(span_min),
            max: (!open_max).then_some(span_max),
        })
    }
}

/// Drops, tightens into a bound, or shortens the level row `lin` over `cols`.
fn elide_level_row(
    cols: &mut [problem::column::Column],
    lin: &problem::constraint::LinearConstraint,
) -> Result<LevelRowOutcome, search::SearchError> {
    let Some(activity) = LevelRowActivity::scan(cols, lin) else {
        return Ok(LevelRowOutcome::Unchanged);
    };
    let (lo_b, hi_b) = lin.range().bounds();
    let adj_lo = lo_b.and_then(|l| i128::from(l).checked_sub(activity.shift));
    let adj_hi = hi_b.and_then(|h| i128::from(h).checked_sub(activity.shift));
    if (lo_b.is_some() && adj_lo.is_none()) || (hi_b.is_some() && adj_hi.is_none()) {
        return Ok(LevelRowOutcome::Unchanged);
    }

    let kept = activity.kept;
    if kept.is_empty() {
        let feasible = adj_lo.is_none_or(|l| 0 >= l) && adj_hi.is_none_or(|u| 0 <= u);
        return Ok(if feasible {
            LevelRowOutcome::Redundant
        } else {
            LevelRowOutcome::Infeasible
        });
    }

    if kept.len() == 1
        && adj_lo.is_none()
        && let Some(u) = adj_hi
        && let Some(&(col_id, coeff)) = kept.first()
        && let Some(col) = cols.get(col_id.slot())
        && col.integrality() == problem::column::Integrality::Integer
        && let Some((side, val128)) = lower_hold::integer_singleton_bound(u, coeff)
        && let Ok(v64) = i64::try_from(val128)
        && domain::Bounds::admits(val128)
        && let Some(col_mut) = cols.get_mut(col_id.slot())
    {
        return Ok(if face_fixings::tighten_column_side(col_mut, side, v64)? {
            LevelRowOutcome::Redundant
        } else {
            LevelRowOutcome::Infeasible
        });
    }

    let lower_redundant = adj_lo.is_none_or(|l| activity.min.is_some_and(|min| min >= l));
    let upper_redundant = adj_hi.is_none_or(|u| activity.max.is_some_and(|max| max <= u));
    if lower_redundant && upper_redundant {
        return Ok(LevelRowOutcome::Redundant);
    }

    if kept.len() < lin.terms().len()
        && let Ok(next_range) = range_from_i128_opt(adj_lo, adj_hi)
    {
        return Ok(LevelRowOutcome::Shortened(
            problem::constraint::LinearConstraint::new(kept, next_range),
        ));
    }

    Ok(LevelRowOutcome::Unchanged)
}

/// Rebuilds `source` over `cols` and the constraints still present, remapping its level rows,
/// constraint keys, and constraint annotations. Rows past `orig_constraint_count` are new.
pub(super) fn rebuild_problem(
    source: &problem::Problem,
    cols: Vec<problem::column::Column>,
    constraints: Vec<Option<problem::constraint::Constraint>>,
    orig_constraint_count: Option<usize>,
) -> Result<problem::Problem, search::SearchError> {
    let old_len = orig_constraint_count.unwrap_or_else(|| source.constraints().len());
    let packed = PackedConstraints::pack(source, constraints, old_len)?;
    let next_objs = remap_objectives(source, &packed.old_to_new);
    let annotations = remap_annotations(source, &packed.annotations);
    let next_keys = if source.keys().is_empty() {
        problem::metadata::Keys::default()
    } else {
        problem::metadata::Keys::new(source.keys().columns().to_vec(), packed.keys)
    };

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(packed.constraints),
        next_objs,
        source.tie().clone(),
        source.priorities().clone(),
        annotations,
    );
    let keyed = base
        .keyed(next_keys)
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })?;
    let with_fam = keyed
        .with_families(source.families().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })?;

    Ok(if let Some(rescale) = source.rescale() {
        with_fam.with_rescale(rescale.clone())
    } else {
        with_fam
    })
}

/// Constraints left after dropping removed rows, with the metadata that follows them.
struct PackedConstraints {
    constraints: Vec<problem::constraint::Constraint>,
    old_to_new: Vec<Option<problem::constraint::Id>>,
    /// Values of each constraint annotation of the source, in entry order.
    annotations: Vec<Vec<Option<u32>>>,
    keys: Vec<Option<problem::metadata::CallerKey>>,
}

impl PackedConstraints {
    fn pack(
        source: &problem::Problem,
        rows: Vec<Option<problem::constraint::Constraint>>,
        old_len: usize,
    ) -> Result<Self, search::SearchError> {
        let mut old_to_new = vec![None; old_len];
        let mut constraints = Vec::with_capacity(rows.len());
        let mut annotations = Vec::new();
        let mut keys = Vec::new();

        let old_con_keys = source.keys().constraints();
        let old_ann_cons: Vec<_> = source
            .annotations()
            .entries()
            .iter()
            .filter(|e| e.target() == problem::metadata::AnnotationTarget::Constraints)
            .collect();
        if !old_ann_cons.is_empty() {
            annotations.resize(old_ann_cons.len(), Vec::new());
        }

        for (idx, maybe_con) in rows.into_iter().enumerate() {
            let Some(con) = maybe_con else {
                continue;
            };
            let Ok(new_id_u32) = u32::try_from(constraints.len()) else {
                return Err(search::SearchError::Model {
                    detail: "constraint count exceeded u32 limit".to_owned(),
                });
            };
            if idx < old_len {
                if let Some(dst) = old_to_new.get_mut(idx) {
                    *dst = Some(problem::constraint::Id::new(new_id_u32));
                }
                if !source.keys().is_empty() {
                    keys.push(old_con_keys.get(idx).copied().flatten());
                }
                for (ann_slot, ann_entry) in old_ann_cons.iter().enumerate() {
                    if let Some(vec) = annotations.get_mut(ann_slot) {
                        vec.push(ann_entry.values().get(idx).copied().flatten());
                    }
                }
            } else {
                if !source.keys().is_empty() {
                    keys.push(None);
                }
                for vec in &mut annotations {
                    vec.push(None);
                }
            }
            constraints.push(con);
        }

        Ok(Self {
            constraints,
            old_to_new,
            annotations,
            keys,
        })
    }
}

/// The objectives of `source` with each level row renumbered through `old_to_new`.
fn remap_objectives(
    source: &problem::Problem,
    old_to_new: &[Option<problem::constraint::Id>],
) -> problem::objective::Objectives {
    let mut next_levels = Vec::with_capacity(source.objectives().levels().count());
    for (_, lvl) in source.objectives().levels() {
        let remapped_row = lvl
            .row()
            .and_then(|old_id| old_to_new.get(old_id.slot()).copied().flatten());
        next_levels.push(problem::objective::Level::new(
            lvl.objective(),
            lvl.offset(),
            lvl.grid(),
            lvl.rule(),
            remapped_row,
            lvl.position(),
        ));
    }

    problem::objective::Objectives::new(source.objectives().objectives().to_vec(), next_levels)
}

/// The annotations of `source` with the constraint entries' values replaced, in order, by
/// `constraint_values`.
fn remap_annotations(
    source: &problem::Problem,
    constraint_values: &[Vec<Option<u32>>],
) -> problem::metadata::Annotations {
    let mut ann_entries = Vec::new();
    let mut con_ann_cursor = 0_usize;
    for entry in source.annotations().entries() {
        match entry.target() {
            problem::metadata::AnnotationTarget::Columns => {
                ann_entries.push(entry.clone());
            }
            problem::metadata::AnnotationTarget::Constraints => {
                let vals = constraint_values
                    .get(con_ann_cursor)
                    .cloned()
                    .unwrap_or_default();
                con_ann_cursor = con_ann_cursor.saturating_add(1);
                ann_entries.push(problem::metadata::AnnotationEntry::new(
                    entry.key(),
                    entry.target(),
                    vals,
                ));
            }
        }
    }

    problem::metadata::Annotations::new(ann_entries)
}

fn range_from_i128_opt(
    lower: Option<i128>,
    upper: Option<i128>,
) -> Result<domain::Range, search::SearchError> {
    match (lower, upper) {
        (Some(l), Some(u)) => {
            let l64 = i64::try_from(l).map_err(|_| search::SearchError::Model {
                detail: "level constraint lower RHS overflow".to_owned(),
            })?;
            let u64v = i64::try_from(u).map_err(|_| search::SearchError::Model {
                detail: "level constraint upper RHS overflow".to_owned(),
            })?;
            if l64 == u64v {
                Ok(domain::Range::Equal(l64))
            } else {
                domain::Range::between(l64, u64v).map_err(|err| search::SearchError::Model {
                    detail: err.to_string(),
                })
            }
        }
        (Some(l), None) => {
            let l64 = i64::try_from(l).map_err(|_| search::SearchError::Model {
                detail: "level constraint lower RHS overflow".to_owned(),
            })?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(u)) => {
            let u64v = i64::try_from(u).map_err(|_| search::SearchError::Model {
                detail: "level constraint upper RHS overflow".to_owned(),
            })?;
            Ok(domain::Range::AtMost(u64v))
        }
        (None, None) => Ok(domain::Range::AtLeast(0)),
    }
}
