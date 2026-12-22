//! Sparse/dense objective projection and cut-objective parallelism helpers.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::{self, column, objective};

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
    cut_terms: &[(column::Id, i64)],
    cut_norm: f64,
    obj: Option<&ObjectiveProjection>,
    work_ops: &mut u64,
) -> f64 {
    let Some(proj) = obj else {
        return 0.0;
    };
    if !cut_norm.is_finite() || cut_norm <= 0.0 {
        return 0.0;
    }
    let (dot, obj_norm) = match proj {
        ObjectiveProjection::Dense { coeffs, norm } => {
            let d: f64 = cut_terms
                .iter()
                .map(|&(col, coeff)| {
                    (coeff as f64) * coeffs.get(col.slot()).copied().unwrap_or(0.0)
                })
                .sum();
            (d, *norm)
        }
        ObjectiveProjection::Sparse { terms, norm } => {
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
                if let (
                    Some(&(c_first, _)),
                    Some(&(c_last, _)),
                    Some(&(o_first, _)),
                    Some(&(o_last, _)),
                ) = (
                    cut_terms.first(),
                    cut_terms.last(),
                    terms.first(),
                    terms.last(),
                ) && c_last >= o_first
                    && o_last >= c_first
                {
                    let mut left = cut_terms;
                    let mut right = terms.as_slice();
                    while let (Some((&(c_cut, a_cut), l_rest)), Some((&(c_obj, a_obj), r_rest))) =
                        (left.split_first(), right.split_first())
                    {
                        match c_cut.cmp(&c_obj) {
                            Ordering::Less => left = l_rest,
                            Ordering::Greater => right = r_rest,
                            Ordering::Equal => {
                                d += (a_cut as f64) * a_obj;
                                left = l_rest;
                                right = r_rest;
                            }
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

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};

    #[test]
    fn sparse_objective_parallelism_handles_range_disjoint_and_overlap() {
        let mut b = builder::Builder::new();
        let n_cols = 64_usize;
        let mut cols = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            cols.push(b.add_integer(0, 10).expect("col"));
        }
        let c10 = *cols.get(10).expect("c10");
        let c20 = *cols.get(20).expect("c20");
        let c50 = *cols.get(50).expect("c50");
        let c55 = *cols.get(55).expect("c55");
        b.add_level(
            objective::Sense::Minimize,
            [(c10, 3), (c20, 4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut obj_ops = 0_u64;
        let proj = super::objective_vector(&prob, None, &mut obj_ops);
        assert!(matches!(
            proj,
            Some(super::ObjectiveProjection::Sparse { .. })
        ));

        // Range-disjoint cut: columns [50, 55] vs sparse objective [10, 20].
        let disjoint_terms = [(c50, 3_i64), (c55, 4_i64)];
        let mut disjoint_ops = 0_u64;
        let disjoint_par =
            super::objective_parallelism(&disjoint_terms, 5.0, proj.as_ref(), &mut disjoint_ops);
        assert_eq!(disjoint_par.to_bits(), 0.0_f64.to_bits());
        assert_eq!(disjoint_ops, 1);

        // Overlapping cut: shares c10 (coeff 3) and c20 (coeff 4) -> cos == 1.0.
        let overlap_terms = [(c10, 3_i64), (c20, 4_i64)];
        let mut overlap_ops = 0_u64;
        let overlap_par =
            super::objective_parallelism(&overlap_terms, 5.0, proj.as_ref(), &mut overlap_ops);
        assert_eq!(overlap_par.to_bits(), 1.0_f64.to_bits());
        assert_eq!(overlap_ops, 1);
    }
}
