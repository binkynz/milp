//! Sparse/dense objective projection and cut-objective parallelism helpers.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::{self, column, objective};
use milp_model::kernel::cut;

pub(super) enum ObjectiveProjection {
    Dense {
        coeffs: Vec<f64>,
        norm: f64,
    },
    Sparse {
        terms: Vec<(column::Id, f64)>,
        norm: f64,
    },
}

pub(super) fn objective_vector(
    problem: &problem::Problem,
    level: Option<objective::LevelId>,
    work_ops: &mut u64,
) -> Option<ObjectiveProjection> {
    let obj = match level {
        Some(lid) => problem
            .objectives()
            .level(lid)
            .and_then(|lvl| problem.objectives().objective(lvl.objective())),
        None => problem
            .objectives()
            .levels()
            .next()
            .and_then(|(_, lvl)| problem.objectives().objective(lvl.objective()))
            .or_else(|| problem.objectives().objectives().first()),
    }?;
    if obj.terms().is_empty() {
        return None;
    }
    let col_count = problem.columns().len();
    if obj.terms().len().saturating_mul(16) < col_count {
        *work_ops = work_ops
            .saturating_add(u64::try_from(obj.terms().len().div_ceil(4).max(1)).unwrap_or(1));
        let mut by_col: BTreeMap<column::Id, f64> = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            let val = coeff as f64;
            if val != 0.0 {
                let entry = by_col.entry(col).or_insert(0.0);
                *entry += val;
            }
        }
        let mut terms: Vec<(column::Id, f64)> = Vec::with_capacity(by_col.len());
        let mut sq_sum = 0.0_f64;
        for (col, val) in by_col {
            if val != 0.0 {
                sq_sum += val * val;
                terms.push((col, val));
            }
        }
        let norm = sq_sum.sqrt();

        return (norm.is_finite() && norm > 0.0)
            .then_some(ObjectiveProjection::Sparse { terms, norm });
    }

    *work_ops = work_ops.saturating_add(u64::try_from(col_count.div_ceil(8).max(1)).unwrap_or(1));
    let mut coeffs = vec![0.0_f64; col_count];
    for &(col, coeff) in obj.terms() {
        if let Some(slot) = coeffs.get_mut(col.slot()) {
            *slot += coeff as f64;
        }
    }
    let sq_sum: f64 = coeffs.iter().map(|&v| v * v).sum();
    let norm = sq_sum.sqrt();

    (norm.is_finite() && norm > 0.0).then_some(ObjectiveProjection::Dense { coeffs, norm })
}

pub(super) fn objective_parallelism(
    cut: &cut::Cut,
    obj: Option<&ObjectiveProjection>,
    work_ops: &mut u64,
) -> f64 {
    let Some(proj) = obj else {
        return 0.0;
    };
    let cut_norm = cut.norm();
    if !cut_norm.is_finite() || cut_norm <= 0.0 {
        return 0.0;
    }
    let (dot, obj_norm) = match proj {
        ObjectiveProjection::Dense { coeffs, norm } => {
            let d: f64 = cut
                .terms()
                .iter()
                .map(|&(col, coeff)| {
                    (coeff as f64) * coeffs.get(col.slot()).copied().unwrap_or(0.0)
                })
                .sum();
            (d, *norm)
        }
        ObjectiveProjection::Sparse { terms, norm } => {
            let cut_terms = cut.terms();
            let mut d = 0.0_f64;
            if terms.len() <= cut_terms.len().saturating_mul(4) {
                *work_ops = work_ops.saturating_add(
                    u64::try_from(
                        cut_terms
                            .len()
                            .saturating_add(terms.len())
                            .div_ceil(8)
                            .max(1),
                    )
                    .unwrap_or(1),
                );
                let mut i = 0_usize;
                let mut j = 0_usize;
                while let (Some(&(c_cut, a_cut)), Some(&(c_obj, a_obj))) =
                    (cut_terms.get(i), terms.get(j))
                {
                    match c_cut.cmp(&c_obj) {
                        Ordering::Less => i = i.saturating_add(1),
                        Ordering::Greater => j = j.saturating_add(1),
                        Ordering::Equal => {
                            d += (a_cut as f64) * a_obj;
                            i = i.saturating_add(1);
                            j = j.saturating_add(1);
                        }
                    }
                }
            } else {
                *work_ops = work_ops
                    .saturating_add(u64::try_from(cut_terms.len().div_ceil(4).max(1)).unwrap_or(1));
                for &(c_cut, a_cut) in cut_terms {
                    if let Ok(pos) = terms.binary_search_by_key(&c_cut, |&(c, _)| c)
                        && let Some(&(_, a_obj)) = terms.get(pos)
                    {
                        d += (a_cut as f64) * a_obj;
                    }
                }
            }
            (d, *norm)
        }
    };

    (dot.abs() / (obj_norm * cut_norm)).clamp(0.0, 1.0)
}
