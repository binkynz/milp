//! Exact lexicographic hold lowering, optimal-face fixing extraction, attached-level-row
//! elision, GCD fractional hold scaling, and bounded activity propagation sweeps.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_heur::heur;
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;
use milp_presolve::presolve::{postsolve, record};

use crate::branch::reduced_costs;
use crate::search;

/// Outcome of lowering lexicographic holds and optimal-face domain fixings onto a formulation.
#[derive(Clone, Debug)]
pub(crate) enum HoldApplyOutcome {
    /// Holds and domain fixings applied consistently, yielding an updated formulation.
    Applied(Box<problem::Problem>),
    /// Applied holds and fixings proved the formulation infeasible by domain or activity check.
    Infeasible,
}

/// Inputs required to extract sound domain fixings valid across the settled optimal face of a level.
pub(crate) struct FaceExtractionInput<'a> {
    pub(crate) problem: &'a problem::Problem,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) exact_hold_satisfied: bool,
    pub(crate) postsolve: Option<&'a postsolve::Postsolve>,
    pub(crate) safe_rc: Option<&'a reduced_costs::SafeReducedCostTable>,
    pub(crate) incumbent: &'a number::Rational,
}

/// Extracts exact `(column, side, value)` domain fixings in `input.problem` coordinates valid
/// for every feasible point satisfying settled holds and optimality of `input.active_level`.
#[must_use]
pub(crate) fn extract_optimal_face_fixings(
    input: FaceExtractionInput<'_>,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut raw = Vec::new();

    if let Some(ps) = input.postsolve {
        collect_presolve_face_fixings(ps, &mut raw);
    }

    if input.exact_hold_satisfied {
        if let Some(rc_table) = input.safe_rc {
            for (red_col, side, val) in rc_table.exact_optimal_face_fixings(input.incumbent) {
                map_reduced_fixing_to_parent(
                    input.problem,
                    input.postsolve,
                    red_col,
                    side,
                    val,
                    &mut raw,
                );
            }
        }
        collect_zero_row_face_fixings(input.problem, input.active_level, &mut raw);
    }

    canonicalize_face_fixings(input.problem, raw)
}

/// Lowers `holds` and `face_fixings` onto `source`, eliding attached or redundant level rows,
/// scaling fractional continuous holds via exact GCD multipliers, and running a deterministic
/// kernel activity propagation sweep.
pub(crate) fn apply_exact_holds_and_face_fixings(
    source: &problem::Problem,
    holds: &[(problem::objective::LevelId, number::Rational)],
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
    active_level: problem::objective::LevelId,
    clock: &mut clock::DetClock,
) -> Result<HoldApplyOutcome, search::SearchError> {
    let mut cols: Vec<problem::column::Column> = source.columns().iter().map(|(_, c)| *c).collect();
    if !apply_fixings_to_columns(&mut cols, face_fixings)? {
        return Ok(HoldApplyOutcome::Infeasible);
    }

    if holds.is_empty() && face_fixings.is_empty() {
        return Ok(HoldApplyOutcome::Applied(Box::new(source.clone())));
    }

    let mut constraints: Vec<Option<problem::constraint::Constraint>> = source
        .constraints()
        .iter()
        .map(|(_, c)| Some(c.clone()))
        .collect();

    for &(lvl_id, ref limit) in holds {
        if !lower_single_hold(source, &mut cols, &mut constraints, lvl_id, limit)? {
            return Ok(HoldApplyOutcome::Infeasible);
        }
    }

    let mut tentative = rebuild_problem(source, cols, constraints, None)?;
    match run_activity_sweep(&tentative, active_level, clock)? {
        SweepOutcome::Infeasible => return Ok(HoldApplyOutcome::Infeasible),
        SweepOutcome::Tightened(next_cols) => {
            let mut next_constraints: Vec<Option<problem::constraint::Constraint>> = tentative
                .constraints()
                .iter()
                .map(|(_, c)| Some(c.clone()))
                .collect();
            let mut clean_cols = next_cols;
            if !re_elide_level_rows(&mut clean_cols, &mut next_constraints)? {
                return Ok(HoldApplyOutcome::Infeasible);
            }
            tentative = rebuild_problem(
                &tentative,
                clean_cols,
                next_constraints,
                Some(tentative.constraints().len()),
            )?;
        }
    }

    Ok(HoldApplyOutcome::Applied(Box::new(tentative)))
}

fn collect_presolve_face_fixings(
    ps: &postsolve::Postsolve,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(fates) = ps.column_fates() else {
        return;
    };
    let mut dual_or_dominated = BTreeSet::new();
    for rec in ps.records() {
        match *rec {
            record::Record::ColumnFixed {
                column,
                fixing: record::Fixing::Dual,
                ..
            }
            | record::Record::ColumnDominated { column, .. } => {
                dual_or_dominated.insert(column.slot());
            }
            _ => {}
        }
    }
    for (slot, fate) in fates.iter().enumerate() {
        if let postsolve::Fate::Fixed { value, fixing } = *fate
            && fixing != record::Fixing::Dual
            && !dual_or_dominated.contains(&slot)
            && let Ok(idx) = u32::try_from(slot)
        {
            let col = problem::column::Id::new(idx);
            out.push((col, domain::Side::Lower, value));
            out.push((col, domain::Side::Upper, value));
        }
    }
}

fn map_reduced_fixing_to_parent(
    parent: &problem::Problem,
    postsolve_opt: Option<&postsolve::Postsolve>,
    red_col: problem::column::Id,
    side: domain::Side,
    val: i64,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(ps) = postsolve_opt else {
        out.push((red_col, side, val));
        return;
    };
    if ps.is_identity() {
        out.push((red_col, side, val));
        return;
    }
    if let Some(orig_col) = ps.unmerged_original_column(red_col) {
        out.push((orig_col, side, val));
        return;
    }
    if let Some(run) = ps.runs().iter().find(|r| r.reduced_rep == red_col) {
        invert_merged_run_fixing(parent, run, side, val, out);
    }
}

fn invert_merged_run_fixing(
    parent: &problem::Problem,
    run: &postsolve::RunSplit,
    side: domain::Side,
    val: i64,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(rep_col) = parent.columns().get(run.orig_rep) else {
        return;
    };
    let (Some(rep_lo), Some(rep_hi)) = (rep_col.lower().finite(), rep_col.upper().finite()) else {
        return;
    };
    if rep_lo > rep_hi || rep_lo != run.orig_rep_lower || rep_hi != run.orig_rep_upper {
        return;
    }

    let mut run_members = Vec::with_capacity(run.members.len().saturating_add(1));
    run_members.push((run.orig_rep, rep_lo, rep_hi));
    let mut total_lower = i128::from(rep_lo);
    let mut total_upper = i128::from(rep_hi);
    for &(col_id, lower_hint, upper_hint) in &run.members {
        let Some(col) = parent.columns().get(col_id) else {
            return;
        };
        let (Some(lo), Some(hi)) = (col.lower().finite(), col.upper().finite()) else {
            return;
        };
        if lo > hi || lo != lower_hint || hi != upper_hint {
            return;
        }
        total_lower = match total_lower.checked_add(i128::from(lo)) {
            Some(sum) => sum,
            None => return,
        };
        total_upper = match total_upper.checked_add(i128::from(hi)) {
            Some(sum) => sum,
            None => return,
        };
        run_members.push((col_id, lo, hi));
    }

    match side {
        domain::Side::Upper => {
            let val128 = i128::from(val);
            if val128 < total_lower {
                return;
            }
            for (col_id, lo, hi) in run_members {
                let others_lo = total_lower.saturating_sub(i128::from(lo));
                let ub = val128.saturating_sub(others_lo);
                if ub < i128::from(hi)
                    && let Ok(ub_i64) = i64::try_from(ub)
                {
                    out.push((col_id, domain::Side::Upper, ub_i64));
                }
            }
        }
        domain::Side::Lower => {
            let val128 = i128::from(val);
            if val128 > total_upper {
                return;
            }
            for (col_id, lo, hi) in run_members {
                let others_hi = total_upper.saturating_sub(i128::from(hi));
                let lb = val128.saturating_sub(others_hi);
                if lb > i128::from(lo)
                    && let Ok(lb_i64) = i64::try_from(lb)
                {
                    out.push((col_id, domain::Side::Lower, lb_i64));
                }
            }
        }
    }
}

fn collect_zero_row_face_fixings(
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let has_active_constraint = prob.constraints().iter().any(|(_, con)| match con.kind() {
        problem::constraint::ConstraintKind::Linear(lin) => lin.terms().iter().any(|&(c, a)| {
            a != 0
                && prob
                    .columns()
                    .get(c)
                    .is_some_and(|col| !col.finite().is_some_and(domain::Bounds::is_fixed))
        }),
        problem::constraint::ConstraintKind::Indicator(_) => true,
        problem::constraint::ConstraintKind::Cardinality(card) => !card.columns().is_empty(),
        _ => true,
    });
    if has_active_constraint {
        return;
    }

    let Some(lvl) = prob.objectives().level(active_level) else {
        return;
    };
    let Some(obj) = prob.objectives().objective(lvl.objective()) else {
        return;
    };

    for &(col_id, coeff) in obj.terms() {
        if coeff == 0 {
            continue;
        }
        let Some(col) = prob.columns().get(col_id) else {
            continue;
        };
        if col.finite().is_some_and(domain::Bounds::is_fixed) {
            continue;
        }
        if coeff > 0 {
            if let Some(lo) = col.lower().finite() {
                out.push((col_id, domain::Side::Upper, lo));
            }
        } else if let Some(hi) = col.upper().finite() {
            out.push((col_id, domain::Side::Lower, hi));
        }
    }
}

fn canonicalize_face_fixings(
    prob: &problem::Problem,
    raw: Vec<(problem::column::Id, domain::Side, i64)>,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut best: BTreeMap<(problem::column::Id, domain::Side), i64> = BTreeMap::new();
    for (col_id, side, val) in raw {
        let Some(col) = prob.columns().get(col_id) else {
            continue;
        };
        let redundant = match side {
            domain::Side::Lower => col.lower().finite().is_some_and(|lo| val <= lo),
            domain::Side::Upper => col.upper().finite().is_some_and(|hi| val >= hi),
        };
        if redundant {
            continue;
        }
        best.entry((col_id, side))
            .and_modify(|cur| {
                *cur = match side {
                    domain::Side::Lower => (*cur).max(val),
                    domain::Side::Upper => (*cur).min(val),
                };
            })
            .or_insert(val);
    }

    best.into_iter().map(|((c, s), v)| (c, s, v)).collect()
}

fn apply_fixings_to_columns(
    cols: &mut [problem::column::Column],
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
) -> Result<bool, search::SearchError> {
    for &(col_id, side, value) in face_fixings {
        let Some(col) = cols.get_mut(col_id.slot()) else {
            continue;
        };
        if !tighten_column_side(col, side, value)? {
            return Ok(false);
        }
    }

    Ok(true)
}

fn tighten_column_side(
    col: &mut problem::column::Column,
    side: domain::Side,
    value: i64,
) -> Result<bool, search::SearchError> {
    let mut lo = col.lower();
    let mut hi = col.upper();
    match side {
        domain::Side::Lower => {
            let next = lo.finite().map_or(value, |cur| cur.max(value));
            lo = problem::column::Side::Finite(next);
        }
        domain::Side::Upper => {
            let next = hi.finite().map_or(value, |cur| cur.min(value));
            hi = problem::column::Side::Finite(next);
        }
    }
    if let (problem::column::Side::Finite(l), problem::column::Side::Finite(u)) = (lo, hi)
        && l > u
    {
        return Ok(false);
    }
    *col = problem::column::Column::sided(lo, hi, col.integrality()).map_err(|err| {
        search::SearchError::Model {
            detail: err.to_string(),
        }
    })?;

    Ok(true)
}

fn fixed_col_value(cols: &[problem::column::Column], col_id: problem::column::Id) -> Option<i64> {
    cols.get(col_id.slot())
        .and_then(|c| c.finite())
        .filter(|b| b.is_fixed())
        .map(domain::Bounds::lower)
}

fn lower_single_hold(
    source: &problem::Problem,
    cols: &mut [problem::column::Column],
    constraints: &mut Vec<Option<problem::constraint::Constraint>>,
    lvl_id: problem::objective::LevelId,
    limit: &number::Rational,
) -> Result<bool, search::SearchError> {
    let Some(listed) = source.objectives().level(lvl_id) else {
        return Ok(true);
    };
    let Some(obj) = source.objectives().objective(listed.objective()) else {
        return Ok(true);
    };

    let mut rhs_rat =
        limit.to_big_rational() - BigRational::from_integer(BigInt::from(listed.offset()));
    let mut unfixed_terms = Vec::with_capacity(obj.terms().len());
    for &(col_id, coeff) in obj.terms() {
        if coeff == 0 {
            continue;
        }
        if let Some(fixed_val) = fixed_col_value(cols, col_id) {
            let delta = BigInt::from(coeff) * BigInt::from(fixed_val);
            rhs_rat -= BigRational::from_integer(delta);
        } else {
            unfixed_terms.push((col_id, coeff));
        }
    }

    if unfixed_terms.is_empty() {
        clear_level_rows(constraints, lvl_id);
        return Ok(!rhs_rat.is_negative());
    }

    let all_integer = unfixed_terms.iter().all(|&(c, _)| {
        cols.get(c.slot())
            .is_some_and(|col| col.integrality() == problem::column::Integrality::Integer)
    });

    let (scaled_terms, rhs_i64) = if all_integer {
        simplify_integer_hold_row(&unfixed_terms, &rhs_rat)?
    } else {
        scale_fractional_hold_row(&unfixed_terms, &rhs_rat)?
    };

    if scaled_terms.len() == 1
        && let Some(&(col_id, coeff)) = scaled_terms.first()
        && let Some(col) = cols.get(col_id.slot())
    {
        let exact_singleton = if col.integrality() == problem::column::Integrality::Integer {
            Some(if coeff > 0 {
                (
                    domain::Side::Upper,
                    floor_div_i128(i128::from(rhs_i64), i128::from(coeff)),
                )
            } else {
                (
                    domain::Side::Lower,
                    ceil_div_i128(-i128::from(rhs_i64), -i128::from(coeff)),
                )
            })
        } else if i128::from(rhs_i64) % i128::from(coeff) == 0 {
            let bound_128 = i128::from(rhs_i64) / i128::from(coeff);
            Some(if coeff > 0 {
                (domain::Side::Upper, bound_128)
            } else {
                (domain::Side::Lower, bound_128)
            })
        } else {
            None
        };

        if let Some((side, bound_128)) = exact_singleton
            && let Ok(bound_i64) = i64::try_from(bound_128)
            && domain::Bounds::admits(bound_128)
            && let Some(col_mut) = cols.get_mut(col_id.slot())
        {
            clear_level_rows(constraints, lvl_id);
            return tighten_column_side(col_mut, side, bound_i64);
        }
    }

    if update_existing_level_row(constraints, lvl_id, &scaled_terms, rhs_i64) {
        return Ok(true);
    }
    if let Some(attached_id) = listed.row()
        && try_elide_attached_row(cols, constraints, attached_id, &scaled_terms, rhs_i64)
    {
        return Ok(true);
    }

    let lin =
        problem::constraint::LinearConstraint::new(scaled_terms, domain::Range::AtMost(rhs_i64));
    constraints.push(Some(problem::constraint::Constraint::linear(
        lin,
        problem::constraint::Origin::Level(lvl_id),
    )));

    Ok(true)
}

fn clear_level_rows(
    constraints: &mut [Option<problem::constraint::Constraint>],
    lvl_id: problem::objective::LevelId,
) {
    for slot in constraints.iter_mut() {
        if let Some(con) = slot
            && con.origin() == problem::constraint::Origin::Level(lvl_id)
        {
            *slot = None;
        }
    }
}

fn update_existing_level_row(
    constraints: &mut [Option<problem::constraint::Constraint>],
    lvl_id: problem::objective::LevelId,
    scaled_terms: &[(problem::column::Id, i64)],
    rhs_i64: i64,
) -> bool {
    let mut updated = false;
    for slot in constraints.iter_mut() {
        let Some(con) = slot.as_ref() else {
            continue;
        };
        if con.origin() != problem::constraint::Origin::Level(lvl_id) {
            continue;
        }
        if !updated {
            let effective_rhs = if let Some(cur_lin) = con.as_linear()
                && cur_lin.terms() == scaled_terms
                && let domain::Range::AtMost(cur_hi) = cur_lin.range()
            {
                cur_hi.min(rhs_i64)
            } else {
                rhs_i64
            };
            let lin = problem::constraint::LinearConstraint::new(
                scaled_terms.to_vec(),
                domain::Range::AtMost(effective_rhs),
            );
            *slot = Some(problem::constraint::Constraint::linear(
                lin,
                problem::constraint::Origin::Level(lvl_id),
            ));
            updated = true;
        } else {
            *slot = None;
        }
    }

    updated
}

fn try_elide_attached_row(
    cols: &[problem::column::Column],
    constraints: &mut [Option<problem::constraint::Constraint>],
    attached_id: problem::constraint::Id,
    held_terms: &[(problem::column::Id, i64)],
    held_rhs: i64,
) -> bool {
    let Some(slot) = constraints.get_mut(attached_id.slot()) else {
        return false;
    };
    let Some(con) = slot.as_ref() else {
        return false;
    };
    let Some(lin) = con.as_linear() else {
        return false;
    };

    let mut fixed_shift = 0_i128;
    let mut att_unfixed = Vec::with_capacity(lin.terms().len());
    for &(col_id, coeff) in lin.terms() {
        if coeff == 0 {
            continue;
        }
        if let Some(fixed_val) = fixed_col_value(cols, col_id) {
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(fixed_val)) else {
                return false;
            };
            let Some(next) = fixed_shift.checked_add(prod) else {
                return false;
            };
            fixed_shift = next;
        } else {
            att_unfixed.push((col_id, coeff));
        }
    }

    let Some(scale_rat) = proportional_positive_ratio(&att_unfixed, held_terms) else {
        return false;
    };
    let (rhs_num, rhs_den) = (
        scale_rat.numer() * BigInt::from(held_rhs),
        scale_rat.denom().clone(),
    );
    let (lo, hi) = lin.range().bounds();

    let unfixed_all_int = att_unfixed.iter().all(|&(c, _)| {
        cols.get(c.slot())
            .is_some_and(|col| col.integrality() == problem::column::Integrality::Integer)
    });
    let adj_ub_big = if unfixed_all_int {
        floor_div_bigint(&rhs_num, &rhs_den)
    } else if (&rhs_num % &rhs_den).is_zero() {
        &rhs_num / &rhs_den
    } else {
        return false;
    };

    let Some(adj_ub) = BigInt::to_i128(&adj_ub_big) else {
        return false;
    };
    let Some(full_ub) = adj_ub.checked_add(fixed_shift) else {
        return false;
    };
    let Ok(full_ub_i64) = i64::try_from(full_ub) else {
        return false;
    };

    let new_hi = Some(hi.map_or(full_ub_i64, |cur| cur.min(full_ub_i64)));
    let next_range = match (lo, new_hi) {
        (Some(l), Some(u)) if l > u => return false,
        (Some(l), Some(u)) if l == u => domain::Range::Equal(l),
        (Some(l), Some(u)) => match domain::Range::between(l, u) {
            Ok(r) => r,
            Err(_) => return false,
        },
        (None, Some(u)) => domain::Range::AtMost(u),
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, None) => return false,
    };

    let updated = problem::constraint::LinearConstraint::new(lin.terms().to_vec(), next_range);
    *slot = Some(problem::constraint::Constraint::linear(
        updated,
        con.origin(),
    ));

    true
}

fn proportional_positive_ratio(
    att_terms: &[(problem::column::Id, i64)],
    held_terms: &[(problem::column::Id, i64)],
) -> Option<BigRational> {
    if att_terms.len() != held_terms.len() || att_terms.is_empty() {
        return None;
    }
    let mut ratio: Option<BigRational> = None;
    for (&(c_a, v_a), &(c_h, v_h)) in att_terms.iter().zip(held_terms.iter()) {
        if c_a != c_h || v_h == 0 || v_a == 0 {
            return None;
        }
        let r = BigRational::new(BigInt::from(v_a), BigInt::from(v_h));
        if !r.is_positive() {
            return None;
        }
        match &ratio {
            None => ratio = Some(r),
            Some(expected) if *expected != r => return None,
            Some(_) => {}
        }
    }

    ratio
}

fn simplify_integer_hold_row(
    terms: &[(problem::column::Id, i64)],
    rhs_rat: &BigRational,
) -> Result<(Vec<(problem::column::Id, i64)>, i64), search::SearchError> {
    let rhs_floor = floor_big_rational(rhs_rat);
    let g = gcd_coeffs_bigint(terms);
    let div_rhs = if g > BigInt::from(1_i64) {
        floor_div_bigint(&rhs_floor, &g)
    } else {
        rhs_floor
    };
    let div_terms: Option<Vec<(problem::column::Id, i64)>> = terms
        .iter()
        .map(|&(c, a)| {
            let scaled = BigInt::from(a) / &g;
            i64::try_from(&scaled)
                .ok()
                .filter(|&v| domain::Coefficient::admits(i128::from(v)))
                .map(|v| (c, v))
        })
        .collect();
    if let (Some(st), Ok(rhs_i64)) = (div_terms, i64::try_from(&div_rhs))
        && domain::Bounds::admits(i128::from(rhs_i64))
    {
        return Ok((st, rhs_i64));
    }

    Err(search::SearchError::Model {
        detail: "integer lexicographic hold RHS exceeds representable i64 range".to_owned(),
    })
}

fn scale_fractional_hold_row(
    terms: &[(problem::column::Id, i64)],
    rhs_rat: &BigRational,
) -> Result<(Vec<(problem::column::Id, i64)>, i64), search::SearchError> {
    let n = rhs_rat.numer().clone();
    let d = rhs_rat.denom().clone();
    let row_gcd = gcd_coeffs_bigint(terms);
    let g_all = gcd_bigint(row_gcd, n.abs());

    let scaled_rhs = &n / &g_all;
    let Some(rhs_i64) = i64::try_from(&scaled_rhs)
        .ok()
        .filter(|&rhs| domain::Bounds::admits(i128::from(rhs)))
    else {
        return Err(search::SearchError::Model {
            detail: "fractional lexicographic hold RHS exceeds the row-side limit".to_owned(),
        });
    };

    let mut out_terms = Vec::with_capacity(terms.len());
    for &(col, a) in terms {
        let num = BigInt::from(a) * &d;
        let coeff_big = num / &g_all;
        let Ok(coeff_i64) = i64::try_from(&coeff_big) else {
            return Err(search::SearchError::Model {
                detail: "fractional lexicographic hold scaling exceeds coefficient range"
                    .to_owned(),
            });
        };
        if !domain::Coefficient::admits(i128::from(coeff_i64)) {
            return Err(search::SearchError::Model {
                detail: "fractional lexicographic hold coefficient exceeds 2^46 limit".to_owned(),
            });
        }
        out_terms.push((col, coeff_i64));
    }

    Ok((out_terms, rhs_i64))
}

enum SweepOutcome {
    Infeasible,
    Tightened(Vec<problem::column::Column>),
}

fn run_activity_sweep(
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
    if matches!(outcome, propagation::PropagateOutcome::Conflict { .. }) {
        return Ok(SweepOutcome::Infeasible);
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

fn re_elide_level_rows(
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

        let mut shift = 0_i128;
        let mut kept = Vec::with_capacity(lin.terms().len());
        let mut span_min = 0_i128;
        let mut span_max = 0_i128;
        let mut open_min = false;
        let mut open_max = false;
        let mut overflow = false;

        for &(col_id, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(fixed_val) = fixed_col_value(cols, col_id) {
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(fixed_val))
                    && let Some(next) = shift.checked_add(prod)
                {
                    shift = next;
                } else {
                    overflow = true;
                }
                continue;
            }
            kept.push((col_id, coeff));
            let Some(col) = cols.get(col_id.slot()) else {
                overflow = true;
                continue;
            };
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
                Some(v) => match span_min.checked_add(v) {
                    Some(s) => span_min = s,
                    None => overflow = true,
                },
                None => open_min = true,
            }
            match t_max {
                Some(v) => match span_max.checked_add(v) {
                    Some(s) => span_max = s,
                    None => overflow = true,
                },
                None => open_max = true,
            }
        }

        if overflow {
            continue;
        }

        let (lo_b, hi_b) = lin.range().bounds();
        let adj_lo = lo_b.and_then(|l| i128::from(l).checked_sub(shift));
        let adj_hi = hi_b.and_then(|h| i128::from(h).checked_sub(shift));
        if (lo_b.is_some() && adj_lo.is_none()) || (hi_b.is_some() && adj_hi.is_none()) {
            continue;
        }

        if kept.is_empty() {
            let feasible = adj_lo.is_none_or(|l| 0 >= l) && adj_hi.is_none_or(|u| 0 <= u);
            if !feasible {
                return Ok(false);
            }
            *slot = None;
            continue;
        }

        if kept.len() == 1
            && adj_lo.is_none()
            && let Some(u) = adj_hi
            && let Some(&(col_id, coeff)) = kept.first()
            && let Some(col) = cols.get(col_id.slot())
            && col.integrality() == problem::column::Integrality::Integer
        {
            let (side, val128) = if coeff > 0 {
                (domain::Side::Upper, floor_div_i128(u, i128::from(coeff)))
            } else {
                (domain::Side::Lower, ceil_div_i128(-u, -i128::from(coeff)))
            };
            if let Ok(v64) = i64::try_from(val128)
                && domain::Bounds::admits(val128)
                && let Some(col_mut) = cols.get_mut(col_id.slot())
            {
                if !tighten_column_side(col_mut, side, v64)? {
                    return Ok(false);
                }
                *slot = None;
                continue;
            }
        }

        let lower_redundant = adj_lo.is_none_or(|l| !open_min && span_min >= l);
        let upper_redundant = adj_hi.is_none_or(|u| !open_max && span_max <= u);
        if lower_redundant && upper_redundant {
            *slot = None;
            continue;
        }

        if kept.len() < lin.terms().len()
            && let Ok(next_range) = range_from_i128_opt(adj_lo, adj_hi)
        {
            let next_lin = problem::constraint::LinearConstraint::new(kept, next_range);
            *slot = Some(problem::constraint::Constraint::linear(
                next_lin,
                con.origin(),
            ));
        }
    }

    Ok(true)
}

fn rebuild_problem(
    source: &problem::Problem,
    cols: Vec<problem::column::Column>,
    constraints: Vec<Option<problem::constraint::Constraint>>,
    orig_constraint_count: Option<usize>,
) -> Result<problem::Problem, search::SearchError> {
    let old_len = orig_constraint_count.unwrap_or_else(|| source.constraints().len());
    let mut old_to_new = vec![None; old_len];
    let mut packed_cons = Vec::with_capacity(constraints.len());
    let mut remapped_ann = Vec::new();
    let mut remapped_keys = Vec::new();

    let old_con_keys = source.keys().constraints();
    let old_ann_cons: Vec<_> = source
        .annotations()
        .entries()
        .iter()
        .filter(|e| e.target() == problem::metadata::AnnotationTarget::Constraints)
        .collect();
    if !old_ann_cons.is_empty() {
        remapped_ann.resize(old_ann_cons.len(), Vec::new());
    }

    for (idx, maybe_con) in constraints.into_iter().enumerate() {
        let Some(con) = maybe_con else {
            continue;
        };
        let Ok(new_id_u32) = u32::try_from(packed_cons.len()) else {
            return Err(search::SearchError::Model {
                detail: "constraint count exceeded u32 limit".to_owned(),
            });
        };
        if idx < old_len {
            if let Some(dst) = old_to_new.get_mut(idx) {
                *dst = Some(problem::constraint::Id::new(new_id_u32));
            }
            if !source.keys().is_empty() {
                remapped_keys.push(old_con_keys.get(idx).copied().flatten());
            }
            for (ann_slot, ann_entry) in old_ann_cons.iter().enumerate() {
                if let Some(vec) = remapped_ann.get_mut(ann_slot) {
                    vec.push(ann_entry.values().get(idx).copied().flatten());
                }
            }
        } else {
            if !source.keys().is_empty() {
                remapped_keys.push(None);
            }
            for vec in &mut remapped_ann {
                vec.push(None);
            }
        }
        packed_cons.push(con);
    }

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
    let next_objs =
        problem::objective::Objectives::new(source.objectives().objectives().to_vec(), next_levels);

    let mut ann_entries = Vec::new();
    let mut con_ann_cursor = 0_usize;
    for entry in source.annotations().entries() {
        match entry.target() {
            problem::metadata::AnnotationTarget::Columns => {
                ann_entries.push(entry.clone());
            }
            problem::metadata::AnnotationTarget::Constraints => {
                let vals = remapped_ann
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

    let next_keys = if source.keys().is_empty() {
        problem::metadata::Keys::default()
    } else {
        problem::metadata::Keys::new(source.keys().columns().to_vec(), remapped_keys)
    };

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(packed_cons),
        next_objs,
        source.tie().clone(),
        source.priorities().clone(),
        problem::metadata::Annotations::new(ann_entries),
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

fn gcd_bigint(mut a: BigInt, mut b: BigInt) -> BigInt {
    a = a.abs();
    b = b.abs();
    while !b.is_zero() {
        let r = a % &b;
        a = b;
        b = r;
    }

    if a.is_zero() { BigInt::from(1_i64) } else { a }
}

fn gcd_coeffs_bigint(terms: &[(problem::column::Id, i64)]) -> BigInt {
    let mut g = BigInt::zero();
    for &(_, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        g = if g.is_zero() {
            BigInt::from(coeff).abs()
        } else {
            gcd_bigint(g, BigInt::from(coeff).abs())
        };
        if g == BigInt::from(1_i64) {
            return g;
        }
    }

    if g.is_zero() { BigInt::from(1_i64) } else { g }
}

fn floor_big_rational(r: &BigRational) -> BigInt {
    floor_div_bigint(r.numer(), r.denom())
}

fn floor_div_bigint(num: &BigInt, den: &BigInt) -> BigInt {
    let (q, rem) = (num / den, num % den);
    if !rem.is_zero() && (num.is_negative() != den.is_negative()) {
        q - 1_i64
    } else {
        q
    }
}

const fn floor_div_i128(num: i128, den: i128) -> i128 {
    let q = num / den;
    let r = num % den;
    if r != 0 && ((num < 0) != (den < 0)) {
        q - 1
    } else {
        q
    }
}

const fn ceil_div_i128(num: i128, den: i128) -> i128 {
    let q = num / den;
    let r = num % den;
    if r != 0 && ((num > 0) == (den > 0)) {
        q + 1
    } else {
        q
    }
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

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::problem::{self, builder, objective};
    use milp_core::{clock, domain};
    use milp_exact::number;

    #[test]
    fn scales_fractional_continuous_hold_with_exact_gcd() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_continuous(0, 10).unwrap();
        let x1 = mb.add_continuous(0, 10).unwrap();
        let obj = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                obj,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Earlier,
            ))
            .unwrap();
        let tail = mb.objective(vec![(x0, 1)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                tail,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
        let prob = mb.build().unwrap();

        let lim =
            number::Rational::from_big(BigRational::new(BigInt::from(3_i64), BigInt::from(2_i64)));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = super::apply_exact_holds_and_face_fixings(
            &prob,
            &[(objective::LevelId::new(0), lim)],
            &[],
            objective::LevelId::new(1),
            &mut clk,
        )
        .expect("hold lowering succeeds");

        let super::HoldApplyOutcome::Applied(updated) = out else {
            panic!("expected consistent fractional hold");
        };
        let level_con = updated
            .constraints()
            .iter()
            .find(|(_, c)| {
                c.origin() == problem::constraint::Origin::Level(objective::LevelId::new(0))
            })
            .expect("expected exact scaled level row")
            .1;
        let lin = level_con.as_linear().expect("linear hold row");
        assert_eq!(lin.terms(), &[(x0, 2), (x1, 4)]);
        assert_eq!(lin.range(), domain::Range::AtMost(1));
    }

    // A continuous hold whose reduced side passes the row-side limit is refused, as an integer
    // hold is, instead of building a row the problem cannot hold; at the limit it is kept.
    #[test]
    fn refuses_a_fractional_hold_past_the_row_side_limit() {
        let limit = i128::from(domain::Bounds::LIMIT);
        for (numerator, kept) in [
            (limit, true),
            (3 * limit, true),
            (3 * (limit + 1), false),
            (limit << 8, false),
        ] {
            let mut mb = builder::Builder::new();
            let x0 = mb.add_continuous(0, domain::Bounds::LIMIT).unwrap();
            let x1 = mb.add_continuous(0, domain::Bounds::LIMIT).unwrap();
            let obj = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
            let _ = mb
                .level(objective::Level::new(
                    obj,
                    0,
                    None,
                    objective::HoldRule::exact(),
                    None,
                    objective::Position::Earlier,
                ))
                .unwrap();
            let tail = mb.objective(vec![(x0, 1)]).unwrap();
            let _ = mb
                .level(objective::Level::new(
                    tail,
                    0,
                    None,
                    objective::HoldRule::exact(),
                    None,
                    objective::Position::Last,
                ))
                .unwrap();
            let prob = mb.build().unwrap();
            let lim = number::Rational::from_big(BigRational::new(
                BigInt::from(numerator),
                BigInt::from(2_i64),
            ));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

            let out = super::apply_exact_holds_and_face_fixings(
                &prob,
                &[(objective::LevelId::new(0), lim)],
                &[],
                objective::LevelId::new(1),
                &mut clk,
            );

            assert_eq!(out.is_ok(), kept, "numerator {numerator}");
        }
    }

    #[test]
    fn elides_attached_level_row_instead_of_adding_duplicate() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let link = mb
            .add_linear_domain(
                vec![(x0, 2), (x1, 4)],
                domain::Range::between(0, 10).unwrap(),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .unwrap();
        let obj = mb.objective(vec![(x0, 1), (x1, 2)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                obj,
                0,
                None,
                objective::HoldRule::exact(),
                Some(link),
                objective::Position::Earlier,
            ))
            .unwrap();
        let tail = mb.objective(vec![(x0, 1)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                tail,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
        let prob = mb.build().unwrap();

        let lim = number::Rational::from(2_i64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = super::apply_exact_holds_and_face_fixings(
            &prob,
            &[(objective::LevelId::new(0), lim)],
            &[],
            objective::LevelId::new(1),
            &mut clk,
        )
        .expect("hold lowering succeeds");

        let super::HoldApplyOutcome::Applied(updated) = out else {
            panic!("expected consistent elided hold");
        };
        assert_eq!(updated.constraints().len(), 1);
        let lin = updated
            .constraints()
            .get(link)
            .and_then(problem::constraint::Constraint::as_linear)
            .expect("attached row remains linear");
        assert_eq!(lin.range(), domain::Range::between(0, 4).unwrap());
    }
}
