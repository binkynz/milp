//! Localized lift-and-project disjunctive cutting planes (CGLP).
//!
//! Separates split cuts over single-variable integer disjunctions `x_k <= floor \/ x_k >= ceil`
//! on localized submatrices around each fractional integer variable, solving each CGLP subproblem
//! internally via `milp_simplex::engine::Engine::solve_with_cancel(..., cancel)` and rationalizing
//! the resulting multipliers into exact `i128` two-arm [`cut::SplitProof`] certificates.
//!
//! # References
//!
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols (1993). A lift-and-project cutting plane
//!   algorithm for mixed 0-1 programs. Mathematical Programming 58(1-3):295-324.
//! - Egon Balas, Michael Perregaard (2003). A precise correspondence between lift-and-project cuts,
//!   simple disjunctive cuts, and mixed integer Gomory cuts for 0-1 MIPs. Mathematical Programming
//!   94(2-3):221-245.
//! - Michael Perregaard, Egon Balas (2001). Generating cuts from multiple-term disjunctions.
//!   In IPCO 2001, Lecture Notes in Computer Science 2081, Springer, pp. 348-360.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use milp_core::domain;
use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::space::validity;
use milp_lp::node as lp_node;
use milp_lp::structure;
use milp_simplex::engine::settings as simplex_settings;
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::{
    coefficient as simplex_coeff, column as simplex_col, engine as simplex_engine,
    outcome as simplex_outcome, row as simplex_row, solve as simplex_solve, term as simplex_term,
};

use crate::{cut, exact, separate};

const MAX_CAND_ROW_LEN: usize = 256;
const MAX_SLACK: f64 = 0.5;
const TIGHT_SLACK: f64 = 1e-4;
const MAX_ROW_COEFF: i64 = 1_i64 << 30;
const MIN_EFFICACY_RATIO: f64 = 1e-3;

#[derive(Clone, Copy, Debug)]
struct Disjunction {
    col: model_col::Id,
    floor: i64,
    ceil: i64,
    is_binary: bool,
}

#[derive(Clone, Debug)]
struct LocalRow {
    premise: cut::RowPremise,
    terms: Vec<(model_col::Id, i64)>,
    rhs: i64,
    slack: f64,
    max_abs: i64,
    validity: validity::Validity,
}

struct Submatrix {
    rows: Vec<LocalRow>,
    cols: Vec<model_col::Id>,
    max_abs: i64,
}

#[derive(Clone, Copy, Debug)]
enum ArmChoice {
    First,
    Second,
}

struct ReconcileState {
    beta_0: i128,
    beta_1: i128,
    arm0_cols: Vec<(cut::ColumnPremise, i128)>,
    arm1_cols: Vec<(cut::ColumnPremise, i128)>,
}

struct RawMultipliers {
    u: Vec<f64>,
    v: Vec<f64>,
    u0: f64,
    v0: f64,
    s0_lo: Vec<f64>,
    s0_hi: Vec<f64>,
    s1_lo: Vec<f64>,
    s1_hi: Vec<f64>,
    scale: f64,
}

/// Separates disjunctive split cuts using localized lift-and-project CGLP subproblems with
/// cooperative `env.control.cancel` polling.
#[must_use]
pub fn separate(
    lp: &mut lp_node::NodeLp,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let (rows, col_to_rows, mut work) = collect_active_rows(lp, env);
    if rows.len() < 2 {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let disjunctions = select_disjunctions(env, &rows, &col_to_rows);
    if disjunctions.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let stall_limit = env.control.settings.cglp.stall_limit.as_usize();
    let mut cuts = Vec::new();
    let mut seen: BTreeSet<(Vec<(model_col::Id, i64)>, i64)> = BTreeSet::new();
    let mut zero_streak = 0_usize;
    let mut attempted = 0_usize;

    for disj in disjunctions {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        let first_grace =
            attempted == 0 && work < env.control.budget.saturating_add(env.control.budget / 2);
        if (!first_grace && work >= env.control.budget) || zero_streak >= stall_limit {
            break;
        }
        attempted = attempted.saturating_add(1);
        let sub = extract_submatrix(env, disj.col, &rows, &col_to_rows, &mut work);
        if sub.rows.len() < 2 || sub.cols.len() < 2 {
            continue;
        }
        let (cut_opt, sub_work, cancelled) = solve_disjunction(env, disj, &sub);
        work = work.saturating_add(sub_work);
        if cancelled {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if let Some(cut) = cut_opt {
            let key = (cut.terms().to_vec(), cut.upper());
            if seen.insert(key) {
                cuts.push(cut);
                zero_streak = 0;
                continue;
            }
        }
        zero_streak = zero_streak.saturating_add(1);
    }

    separate::SeparationResult::completed(cuts, work)
}

fn collect_active_rows(
    lp: &lp_node::NodeLp,
    env: &separate::SeparationEnv<'_>,
) -> (Vec<LocalRow>, BTreeMap<model_col::Id, Vec<usize>>, u64) {
    let mut rows = Vec::new();
    let mut col_to_rows: BTreeMap<model_col::Id, Vec<usize>> = BTreeMap::new();
    let mut work = 0_u64;

    for (row_id, listed) in env.model.problem.rows().iter() {
        let row_validity = match listed.origin() {
            model_row::Origin::Model(_) => env.model.problem.validity(),
            model_row::Origin::Level(lvl) => {
                let view = model_level::View::new(lvl, model_level::Position::Earlier);
                if env.scope.level > lvl {
                    view.after()
                } else {
                    model_level::View::new(env.scope.level, model_level::Position::Last).at_cutoff()
                }
            }
        };
        if !structure::is_valid_at(row_validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let len = listed.terms().len();
        if len == 0 || len > MAX_CAND_ROW_LEN {
            continue;
        }
        work = work.saturating_add(u64::try_from(len).unwrap_or(0));
        let Some(&sides) = env.relaxation.row_sides.get(row_id.slot()) else {
            continue;
        };
        let act: f64 = listed
            .terms()
            .iter()
            .map(|&(c, v)| (v as f64) * env.relaxation.point.get(c.slot()).copied().unwrap_or(0.0))
            .sum();
        if !act.is_finite() {
            continue;
        }
        let max_term = listed
            .terms()
            .iter()
            .map(|&(_, c)| c.saturating_abs())
            .max()
            .unwrap_or(0);
        if max_term > MAX_ROW_COEFF {
            continue;
        }

        if let Some(hi) = sides.exact_upper()
            && hi.saturating_abs() <= MAX_ROW_COEFF
        {
            let slack = ((hi as f64) - act).max(0.0);
            if slack <= MAX_SLACK {
                let idx = rows.len();
                let terms = listed.terms().to_vec();
                for &(c, _) in &terms {
                    col_to_rows.entry(c).or_default().push(idx);
                }
                rows.push(LocalRow {
                    premise: cut::RowPremise::problem(row_id, domain::Side::Upper, 1, hi),
                    terms,
                    rhs: hi,
                    slack,
                    max_abs: max_term.max(hi.saturating_abs()),
                    validity: row_validity,
                });
            }
        }
        if let Some(lo) = sides.exact_lower()
            && lo.saturating_abs() <= MAX_ROW_COEFF
            && let Some(neg_rhs) = lo.checked_neg()
        {
            let slack = (act - (lo as f64)).max(0.0);
            if slack <= MAX_SLACK
                && let Some(neg_terms) = listed
                    .terms()
                    .iter()
                    .map(|&(c, v)| Some((c, v.checked_neg()?)))
                    .collect::<Option<Vec<_>>>()
            {
                let idx = rows.len();
                for &(c, _) in &neg_terms {
                    col_to_rows.entry(c).or_default().push(idx);
                }
                rows.push(LocalRow {
                    premise: cut::RowPremise::problem(row_id, domain::Side::Lower, 1, lo),
                    terms: neg_terms,
                    rhs: neg_rhs,
                    slack,
                    max_abs: max_term.max(neg_rhs.saturating_abs()),
                    validity: row_validity,
                });
            }
        }
    }

    for ac in lp.active_cuts_list() {
        if !structure::is_valid_at(ac.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if separate::join_validity(env.scope.validity, ac.validity, env.scope.lineage).is_none() {
            continue;
        }
        let len = ac.terms.len();
        if len == 0 || len > MAX_CAND_ROW_LEN || ac.upper.saturating_abs() > MAX_ROW_COEFF {
            continue;
        }
        work = work.saturating_add(u64::try_from(len).unwrap_or(0));
        let act: f64 = ac
            .terms
            .iter()
            .map(|&(c, v)| (v as f64) * env.relaxation.point.get(c.slot()).copied().unwrap_or(0.0))
            .sum();
        if !act.is_finite() {
            continue;
        }
        let max_term = ac
            .terms
            .iter()
            .map(|&(_, c)| c.saturating_abs())
            .max()
            .unwrap_or(0);
        if max_term > MAX_ROW_COEFF {
            continue;
        }
        let slack = ((ac.upper as f64) - act).max(0.0);
        if slack <= MAX_SLACK {
            let idx = rows.len();
            for &(c, _) in &ac.terms {
                col_to_rows.entry(c).or_default().push(idx);
            }
            rows.push(LocalRow {
                premise: cut::RowPremise::cut(ac.row_ref, ac.upper),
                terms: ac.terms,
                rhs: ac.upper,
                slack,
                max_abs: max_term.max(ac.upper.saturating_abs()),
                validity: ac.validity,
            });
        }
    }

    for list in col_to_rows.values_mut() {
        list.sort_by(|&l_idx, &r_idx| {
            let l = rows.get(l_idx);
            let r = rows.get(r_idx);
            match (l, r) {
                (Some(l), Some(r)) => {
                    let lt = l.slack > TIGHT_SLACK;
                    let rt = r.slack > TIGHT_SLACK;
                    lt.cmp(&rt)
                        .then_with(|| l.slack.total_cmp(&r.slack))
                        .then_with(|| l.terms.len().cmp(&r.terms.len()))
                        .then_with(|| l_idx.cmp(&r_idx))
                }
                _ => l_idx.cmp(&r_idx),
            }
        });
    }

    (rows, col_to_rows, work)
}

fn select_disjunctions(
    env: &separate::SeparationEnv<'_>,
    rows: &[LocalRow],
    col_to_rows: &BTreeMap<model_col::Id, Vec<usize>>,
) -> Vec<Disjunction> {
    let min_frac = env.control.settings.cglp.min_frac.approximate();
    let mut ranked: Vec<(Disjunction, (bool, f64, usize))> = Vec::new();
    for (col, info) in env.model.problem.columns().iter() {
        if info.integrality() != model_col::Integrality::Integer {
            continue;
        }
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        if !val.is_finite() {
            continue;
        }
        let floor_f = val.floor();
        let frac = val - floor_f;
        if frac < min_frac || frac > 1.0 - min_frac || floor_f.abs() > (MAX_ROW_COEFF as f64) {
            continue;
        }
        let floor = floor_f as i64;
        let Some(ceil) = floor.checked_add(1) else {
            continue;
        };
        if ceil.saturating_abs() > MAX_ROW_COEFF {
            continue;
        }
        let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
            continue;
        };
        if sides.exact_lower().is_some_and(|l| floor < l)
            || sides.exact_upper().is_some_and(|h| ceil > h)
        {
            continue;
        }
        let Some(row_list) = col_to_rows.get(&col) else {
            continue;
        };
        let tight_deg = row_list
            .iter()
            .filter(|&&idx| rows.get(idx).is_some_and(|r| r.slack <= TIGHT_SLACK))
            .count();
        if tight_deg == 0 {
            continue;
        }
        let is_binary = sides.exact_lower() == Some(0) && sides.exact_upper() == Some(1);
        let dist_mid = (frac - 0.5).abs();
        ranked.push((
            Disjunction {
                col,
                floor,
                ceil,
                is_binary,
            },
            (is_binary, dist_mid, tight_deg),
        ));
    }

    ranked.sort_by(|l, r| {
        r.1.0
            .cmp(&l.1.0)
            .then_with(|| l.1.1.total_cmp(&r.1.1))
            .then_with(|| r.1.2.cmp(&l.1.2))
            .then_with(|| l.0.col.cmp(&r.0.col))
    });

    ranked.into_iter().map(|(d, _)| d).collect()
}

fn extract_submatrix(
    env: &separate::SeparationEnv<'_>,
    seed_col: model_col::Id,
    rows: &[LocalRow],
    col_to_rows: &BTreeMap<model_col::Id, Vec<usize>>,
    work: &mut u64,
) -> Submatrix {
    let max_rows = env.control.settings.cglp.max_rows.as_usize();
    let max_cols = env.control.settings.cglp.max_cols.as_usize();
    let mut chosen_rows = BTreeSet::new();
    let mut chosen_cols = BTreeSet::new();
    let mut queue = VecDeque::new();
    chosen_cols.insert(seed_col);
    queue.push_back(seed_col);

    while let Some(col) = queue.pop_front() {
        if chosen_rows.len() >= max_rows || chosen_cols.len() >= max_cols {
            break;
        }
        let Some(row_list) = col_to_rows.get(&col) else {
            continue;
        };
        for &r_idx in row_list {
            if chosen_rows.len() >= max_rows {
                break;
            }
            if chosen_rows.contains(&r_idx) {
                continue;
            }
            let Some(row) = rows.get(r_idx) else {
                continue;
            };
            if chosen_cols.len().saturating_add(row.terms.len()) > max_cols
                && !chosen_rows.is_empty()
            {
                continue;
            }
            chosen_rows.insert(r_idx);
            *work = work.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
            for &(c, _) in &row.terms {
                if chosen_cols.insert(c) {
                    queue.push_back(c);
                }
            }
        }
    }

    let local_rows: Vec<LocalRow> = chosen_rows
        .into_iter()
        .filter_map(|idx| rows.get(idx).cloned())
        .collect();
    let local_cols: Vec<model_col::Id> = chosen_cols.into_iter().collect();
    let max_abs = local_rows
        .iter()
        .map(|r| r.max_abs)
        .max()
        .unwrap_or(1)
        .max(1);

    Submatrix {
        rows: local_rows,
        cols: local_cols,
        max_abs,
    }
}

fn solve_disjunction(
    env: &separate::SeparationEnv<'_>,
    disj: Disjunction,
    sub: &Submatrix,
) -> (Option<cut::Cut>, u64, bool) {
    let mut builder = simplex_builder::Builder::new();
    let Ok(col_upper) = simplex_col::Bounds::new(0, 1_i64 << 30) else {
        return (None, 0, false);
    };
    let Ok(alpha_bounds) = simplex_col::Bounds::new(-(1_i64 << 30), 1_i64 << 30) else {
        return (None, 0, false);
    };
    let Ok(beta_bounds) = simplex_col::Bounds::new(-(1_i64 << 35), 1_i64 << 35) else {
        return (None, 0, false);
    };

    let m = sub.rows.len();
    let n = sub.cols.len();
    let mut u_vars = Vec::with_capacity(m);
    let mut v_vars = Vec::with_capacity(m);
    for _ in 0..m {
        let Ok(u) = builder.column(col_upper) else {
            return (None, 0, false);
        };
        let Ok(v) = builder.column(col_upper) else {
            return (None, 0, false);
        };
        u_vars.push(u);
        v_vars.push(v);
    }
    let (Ok(u0), Ok(v0)) = (builder.column(col_upper), builder.column(col_upper)) else {
        return (None, 0, false);
    };

    let mut s0_lo: Vec<Option<simplex_col::Id>> = Vec::with_capacity(n);
    let mut s0_hi: Vec<Option<simplex_col::Id>> = Vec::with_capacity(n);
    let mut s1_lo: Vec<Option<simplex_col::Id>> = Vec::with_capacity(n);
    let mut s1_hi: Vec<Option<simplex_col::Id>> = Vec::with_capacity(n);
    let mut alpha_vars = Vec::with_capacity(n);

    for &col in &sub.cols {
        let Ok(a_var) = builder.column(alpha_bounds) else {
            return (None, 0, false);
        };
        alpha_vars.push(a_var);
        let sides = env.relaxation.col_sides.get(col.slot());
        let has_lo = sides
            .and_then(|s| s.exact_lower())
            .is_some_and(|l| l.saturating_abs() <= MAX_ROW_COEFF);
        let has_hi = sides
            .and_then(|s| s.exact_upper())
            .is_some_and(|h| h.saturating_abs() <= MAX_ROW_COEFF);
        s0_lo.push(has_lo.then(|| builder.column(col_upper).ok()).flatten());
        s0_hi.push(has_hi.then(|| builder.column(col_upper).ok()).flatten());
        s1_lo.push(has_lo.then(|| builder.column(col_upper).ok()).flatten());
        s1_hi.push(has_hi.then(|| builder.column(col_upper).ok()).flatten());
    }
    let Ok(beta_var) = builder.column(beta_bounds) else {
        return (None, 0, false);
    };

    // Normalization constraint: sum(u) + sum(v) + u0 + v0 = 10_000.
    const NORM_TARGET: i64 = 10_000;
    let mut norm_terms: Vec<(simplex_col::Id, i64)> = Vec::new();
    for &u in &u_vars {
        norm_terms.push((u, 1));
    }
    for &v in &v_vars {
        norm_terms.push((v, 1));
    }
    norm_terms.push((u0, 1));
    norm_terms.push((v0, 1));
    let Ok(norm_t) = simplex_term::Terms::from_values(norm_terms) else {
        return (None, 0, false);
    };
    if builder
        .row(norm_t, simplex_row::Range::Equal(NORM_TARGET))
        .is_err()
    {
        return (None, 0, false);
    }

    // Column dual coupling constraints on arm 0 and arm 1:
    // sum_i u_i A_{ij} - s0_lo_j + s0_hi_j + (u0 if j==k) - alpha_j = 0
    // sum_i v_i A_{ij} - s1_lo_j + s1_hi_j - (v0 if j==k) - alpha_j = 0
    let mut col_row_coeffs: BTreeMap<model_col::Id, Vec<(usize, i64)>> = BTreeMap::new();
    for (r_idx, row) in sub.rows.iter().enumerate() {
        for &(c, coeff) in &row.terms {
            col_row_coeffs.entry(c).or_default().push((r_idx, coeff));
        }
    }

    for (j, &col) in sub.cols.iter().enumerate() {
        let mut t0: Vec<(simplex_col::Id, i64)> = Vec::new();
        let mut t1: Vec<(simplex_col::Id, i64)> = Vec::new();
        if let Some(entries) = col_row_coeffs.get(&col) {
            for &(r_idx, coeff) in entries {
                if let Some(&uv) = u_vars.get(r_idx) {
                    t0.push((uv, coeff));
                }
                if let Some(&vv) = v_vars.get(r_idx) {
                    t1.push((vv, coeff));
                }
            }
        }
        if col == disj.col {
            t0.push((u0, 1));
            t1.push((v0, -1));
        }
        if let Some(Some(s)) = s0_lo.get(j) {
            t0.push((*s, -1));
        }
        if let Some(Some(s)) = s0_hi.get(j) {
            t0.push((*s, 1));
        }
        if let Some(Some(s)) = s1_lo.get(j) {
            t1.push((*s, -1));
        }
        if let Some(Some(s)) = s1_hi.get(j) {
            t1.push((*s, 1));
        }
        if let Some(&av) = alpha_vars.get(j) {
            t0.push((av, -1));
            t1.push((av, -1));
        }
        let (Ok(st0), Ok(st1)) = (
            simplex_term::Terms::from_values(t0),
            simplex_term::Terms::from_values(t1),
        ) else {
            return (None, 0, false);
        };
        if builder.row(st0, simplex_row::Range::Equal(0)).is_err()
            || builder.row(st1, simplex_row::Range::Equal(0)).is_err()
        {
            return (None, 0, false);
        }
    }

    // Beta constraints:
    // sum_i u_i b_i - sum_j s0_lo_j l_j + sum_j s0_hi_j u_j + u0 * floor - beta <= 0
    // sum_i v_i b_i - sum_j s1_lo_j l_j + sum_j s1_hi_j u_j - v0 * ceil  - beta <= 0
    let mut b0: Vec<(simplex_col::Id, i64)> = Vec::new();
    let mut b1: Vec<(simplex_col::Id, i64)> = Vec::new();
    for (r_idx, row) in sub.rows.iter().enumerate() {
        if row.rhs != 0 {
            if let Some(&uv) = u_vars.get(r_idx) {
                b0.push((uv, row.rhs));
            }
            if let Some(&vv) = v_vars.get(r_idx) {
                b1.push((vv, row.rhs));
            }
        }
    }
    if disj.floor != 0 {
        b0.push((u0, disj.floor));
    }
    if disj.ceil != 0 {
        let Some(neg_ceil) = disj.ceil.checked_neg() else {
            return (None, 0, false);
        };
        b1.push((v0, neg_ceil));
    }
    for (j, &col) in sub.cols.iter().enumerate() {
        let sides = env.relaxation.col_sides.get(col.slot());
        if let Some(lo) = sides.and_then(|s| s.exact_lower())
            && lo != 0
            && let Some(neg_lo) = lo.checked_neg()
        {
            if let Some(Some(s)) = s0_lo.get(j) {
                b0.push((*s, neg_lo));
            }
            if let Some(Some(s)) = s1_lo.get(j) {
                b1.push((*s, neg_lo));
            }
        }
        if let Some(hi) = sides.and_then(|s| s.exact_upper())
            && hi != 0
        {
            if let Some(Some(s)) = s0_hi.get(j) {
                b0.push((*s, hi));
            }
            if let Some(Some(s)) = s1_hi.get(j) {
                b1.push((*s, hi));
            }
        }
    }
    b0.push((beta_var, -1));
    b1.push((beta_var, -1));
    let (Ok(sb0), Ok(sb1)) = (
        simplex_term::Terms::from_values(b0),
        simplex_term::Terms::from_values(b1),
    ) else {
        return (None, 0, false);
    };
    if builder.row(sb0, simplex_row::Range::AtMost(0)).is_err()
        || builder.row(sb1, simplex_row::Range::AtMost(0)).is_err()
    {
        return (None, 0, false);
    }

    // Objective: maximize alpha^T x* - beta  <=> minimize beta - alpha^T x*.
    const OBJ_SCALE: f64 = 1_000.0;
    let mut obj_terms: Vec<(simplex_col::Id, i64)> = Vec::new();
    for (j, &col) in sub.cols.iter().enumerate() {
        let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let scaled = (-x_val * OBJ_SCALE).round();
        if scaled.is_finite()
            && let Some(c) = i64_within_coeff_limit(scaled)
            && c != 0
            && let Some(&av) = alpha_vars.get(j)
        {
            obj_terms.push((av, c));
        }
    }
    if let Some(b_cost) = i64_within_coeff_limit(OBJ_SCALE) {
        obj_terms.push((beta_var, b_cost));
    }
    let Ok(obj) = simplex_term::Terms::from_values(obj_terms) else {
        return (None, 0, false);
    };
    let Ok((built, _)) = builder.objective(obj) else {
        return (None, 0, false);
    };

    let mut sub_engine = simplex_engine::Engine::new(
        Arc::new(built.build()),
        simplex_settings::Settings::default(),
    );
    let mut cancelled = false;
    let vals: Option<BTreeMap<simplex_col::Id, f64>> = match sub_engine.solve_with_cancel(
        simplex_solve::Request {
            budget: simplex_solve::Budget {
                pivots: simplex_solve::Pivots::new(env.control.settings.cglp.max_pivots.get()),
            },
            cutoff: None,
            bound: simplex_solve::Bound::Asked,
        },
        env.control.cancel,
    ) {
        Ok(simplex_outcome::Outcome::Optimal(view)) => Some(view.values().collect()),
        Ok(simplex_outcome::Outcome::Unsolved(u))
            if u.cause == simplex_outcome::Cause::Cancelled =>
        {
            cancelled = true;
            None
        }
        _ => None,
    };

    let counters = sub_engine.counters();
    let sub_work = counters
        .pivots
        .saturating_mul(16)
        .saturating_add(counters.touched.ftran)
        .saturating_add(counters.touched.btran)
        .saturating_add(counters.touched.update);

    if cancelled {
        return (None, sub_work, true);
    }
    let Some(vals) = vals else {
        return (None, sub_work, false);
    };

    let read_pos = |id: simplex_col::Id| -> f64 { vals.get(&id).copied().unwrap_or(0.0).max(0.0) };
    let u0_f = read_pos(u0);
    let v0_f = read_pos(v0);
    if u0_f <= 1e-7 || v0_f <= 1e-7 {
        return (None, sub_work, false);
    }
    let u_f: Vec<f64> = u_vars.iter().map(|&id| read_pos(id)).collect();
    let v_f: Vec<f64> = v_vars.iter().map(|&id| read_pos(id)).collect();
    let s0_lo_f: Vec<f64> = s0_lo.iter().map(|opt| opt.map_or(0.0, read_pos)).collect();
    let s0_hi_f: Vec<f64> = s0_hi.iter().map(|opt| opt.map_or(0.0, read_pos)).collect();
    let s1_lo_f: Vec<f64> = s1_lo.iter().map(|opt| opt.map_or(0.0, read_pos)).collect();
    let s1_hi_f: Vec<f64> = s1_hi.iter().map(|opt| opt.map_or(0.0, read_pos)).collect();

    let max_mult = u_f
        .iter()
        .chain(&v_f)
        .chain(&s0_lo_f)
        .chain(&s0_hi_f)
        .chain(&s1_lo_f)
        .chain(&s1_hi_f)
        .chain([u0_f, v0_f].iter())
        .copied()
        .fold(0.0_f64, f64::max);
    if max_mult <= 1e-9 || !max_mult.is_finite() {
        return (None, sub_work, false);
    }

    let max_int_mult = ((1_i64 << 28) / sub.max_abs.max(1)).clamp(100, 10_000) as f64;
    let mults = RawMultipliers {
        u: u_f,
        v: v_f,
        u0: u0_f,
        v0: v0_f,
        s0_lo: s0_lo_f,
        s0_hi: s0_hi_f,
        s1_lo: s1_lo_f,
        s1_hi: s1_hi_f,
        scale: max_int_mult / max_mult,
    };

    let cut = rationalize_and_strengthen(env, disj, sub, &mults);
    (cut, sub_work, false)
}

fn rationalize_and_strengthen(
    env: &separate::SeparationEnv<'_>,
    disj: Disjunction,
    sub: &Submatrix,
    mults: &RawMultipliers,
) -> Option<cut::Cut> {
    let to_int = |x: f64| -> Option<i128> {
        let r = (x * mults.scale).round();
        if !r.is_finite() || r <= 0.0 || r > 1e15 {
            return None;
        }
        Some(r as i128)
    };

    let u0_int = to_int(mults.u0)?;
    let v0_int = to_int(mults.v0)?;
    let mut raw0: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut raw1: BTreeMap<model_col::Id, i128> = BTreeMap::new();
    let mut beta_0 = u0_int.checked_mul(i128::from(disj.floor))?;
    let mut beta_1 = v0_int.checked_mul(i128::from(disj.ceil))?.checked_neg()?;
    let mut arm0_rows = Vec::new();
    let mut arm1_rows = Vec::new();
    let mut joined_validity = env.scope.validity;

    for (i, row) in sub.rows.iter().enumerate() {
        let mut row_used = false;
        if let Some(&uf) = mults.u.get(i)
            && let Some(ui) = to_int(uf)
        {
            row_used = true;
            for &(col, coeff) in &row.terms {
                let entry = raw0.entry(col).or_insert(0);
                *entry = entry.checked_add(ui.checked_mul(i128::from(coeff))?)?;
            }
            beta_0 = beta_0.checked_add(ui.checked_mul(i128::from(row.rhs))?)?;
            arm0_rows.push((cut::SplitPremise::Row(row.premise), ui));
        }
        if let Some(&vf) = mults.v.get(i)
            && let Some(vi) = to_int(vf)
        {
            row_used = true;
            for &(col, coeff) in &row.terms {
                let entry = raw1.entry(col).or_insert(0);
                *entry = entry.checked_add(vi.checked_mul(i128::from(coeff))?)?;
            }
            beta_1 = beta_1.checked_add(vi.checked_mul(i128::from(row.rhs))?)?;
            arm1_rows.push((cut::SplitPremise::Row(row.premise), vi));
        }
        if row_used {
            joined_validity =
                separate::join_validity(joined_validity, row.validity, env.scope.lineage)?;
        }
    }

    *raw0.entry(disj.col).or_insert(0) = raw0
        .get(&disj.col)
        .copied()
        .unwrap_or(0)
        .checked_add(u0_int)?;
    *raw1.entry(disj.col).or_insert(0) = raw1
        .get(&disj.col)
        .copied()
        .unwrap_or(0)
        .checked_sub(v0_int)?;

    let mut alpha: Vec<(model_col::Id, i128)> = Vec::with_capacity(sub.cols.len());
    let mut disj_terms: Vec<(model_col::Id, i128)> = vec![(disj.col, 1)];
    let mut state = ReconcileState {
        beta_0,
        beta_1,
        arm0_cols: Vec::new(),
        arm1_cols: Vec::new(),
    };
    let mut int_indices = Vec::new();

    for (j, &col) in sub.cols.iter().enumerate() {
        let r0 = raw0.get(&col).copied().unwrap_or(0);
        let r1 = raw1.get(&col).copied().unwrap_or(0);
        let is_int = env
            .model
            .problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == model_col::Integrality::Integer);
        if col != disj.col && is_int {
            int_indices.push((j, col, r0, r1));
            continue;
        }
        let sides = env.relaxation.col_sides.get(col.slot())?;
        let s0l = mults.s0_lo.get(j).copied().and_then(to_int).unwrap_or(0);
        let s0h = mults.s0_hi.get(j).copied().and_then(to_int).unwrap_or(0);
        let s1l = mults.s1_lo.get(j).copied().and_then(to_int).unwrap_or(0);
        let s1h = mults.s1_hi.get(j).copied().and_then(to_int).unwrap_or(0);

        let a0 = r0.checked_sub(s0l)?.checked_add(s0h)?;
        let a1 = r1.checked_sub(s1l)?.checked_add(s1h)?;
        if s0l > 0 {
            let lo = sides.exact_lower()?;
            state.beta_0 = state.beta_0.checked_sub(s0l.checked_mul(i128::from(lo))?)?;
            state
                .arm0_cols
                .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), s0l));
        }
        if s0h > 0 {
            let hi = sides.exact_upper()?;
            state.beta_0 = state.beta_0.checked_add(s0h.checked_mul(i128::from(hi))?)?;
            state
                .arm0_cols
                .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), s0h));
        }
        if s1l > 0 {
            let lo = sides.exact_lower()?;
            state.beta_1 = state.beta_1.checked_sub(s1l.checked_mul(i128::from(lo))?)?;
            state
                .arm1_cols
                .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), s1l));
        }
        if s1h > 0 {
            let hi = sides.exact_upper()?;
            state.beta_1 = state.beta_1.checked_add(s1h.checked_mul(i128::from(hi))?)?;
            state
                .arm1_cols
                .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), s1h));
        }

        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let reconciled = reconcile_column(col, a0, a1, *sides, val, &mut state)?;
        if reconciled != 0 {
            alpha.push((col, reconciled));
        }
    }

    // Balas-Ceria-Cornuéjols modular split strengthening on integer columns (`col != disj.col`).
    let sum_uv = u0_int.checked_add(v0_int)?;
    for (j, col, r0, r1) in int_indices {
        let sides = env.relaxation.col_sides.get(col.slot())?;
        let x_val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        let mut cands_m = vec![0_i128];
        if let Some(diff) = r1.checked_sub(r0) {
            let m_floor = diff.div_euclid(sum_uv);
            if m_floor != 0 {
                cands_m.push(m_floor);
            }
            if let Some(m_ceil) = m_floor.checked_add(1)
                && m_ceil != 0
            {
                cands_m.push(m_ceil);
            }
        }

        let mut best: Option<(
            f64,
            i128,
            i128,
            Option<(ArmChoice, domain::Side, i64, i128)>,
        )> = None;
        for m in cands_m {
            let (Some(a0), Some(a1)) = (
                m.checked_mul(u0_int).and_then(|d| r0.checked_add(d)),
                m.checked_mul(v0_int).and_then(|d| r1.checked_sub(d)),
            ) else {
                continue;
            };
            if a0 == a1 {
                let score = (a0 as f64) * x_val - (state.beta_0.max(state.beta_1) as f64);
                let replace = best.is_none_or(|(bs, bm, ..)| {
                    score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && m.abs() < bm.abs())
                });
                if replace {
                    best = Some((score, m, a0, None));
                }
                continue;
            }
            let Some(gap) = a1.checked_sub(a0).and_then(i128::checked_abs) else {
                continue;
            };
            if let Some(lo) = sides.exact_lower()
                && let Some(delta_rhs) = gap.checked_mul(i128::from(lo))
            {
                let coeff = a0.min(a1);
                let (arm_choice, nb0, nb1) = if a0 > a1 {
                    (
                        ArmChoice::First,
                        state.beta_0.checked_sub(delta_rhs),
                        Some(state.beta_1),
                    )
                } else {
                    (
                        ArmChoice::Second,
                        Some(state.beta_0),
                        state.beta_1.checked_sub(delta_rhs),
                    )
                };
                if let (Some(nb0), Some(nb1)) = (nb0, nb1) {
                    let score = (coeff as f64) * x_val - (nb0.max(nb1) as f64);
                    let replace = best.is_none_or(|(bs, bm, ..)| {
                        score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && m.abs() < bm.abs())
                    });
                    if replace {
                        best = Some((
                            score,
                            m,
                            coeff,
                            Some((arm_choice, domain::Side::Lower, lo, gap)),
                        ));
                    }
                }
            }
            if let Some(hi) = sides.exact_upper()
                && let Some(delta_rhs) = gap.checked_mul(i128::from(hi))
            {
                let coeff = a0.max(a1);
                let (arm_choice, nb0, nb1) = if a0 < a1 {
                    (
                        ArmChoice::First,
                        state.beta_0.checked_add(delta_rhs),
                        Some(state.beta_1),
                    )
                } else {
                    (
                        ArmChoice::Second,
                        Some(state.beta_0),
                        state.beta_1.checked_add(delta_rhs),
                    )
                };
                if let (Some(nb0), Some(nb1)) = (nb0, nb1) {
                    let score = (coeff as f64) * x_val - (nb0.max(nb1) as f64);
                    let replace = best.is_none_or(|(bs, bm, ..)| {
                        score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && m.abs() < bm.abs())
                    });
                    if replace {
                        best = Some((
                            score,
                            m,
                            coeff,
                            Some((arm_choice, domain::Side::Upper, hi, gap)),
                        ));
                    }
                }
            }
        }

        let Some((_, best_m, coeff, fix_opt)) = best else {
            let s0l = mults.s0_lo.get(j).copied().and_then(to_int).unwrap_or(0);
            let s0h = mults.s0_hi.get(j).copied().and_then(to_int).unwrap_or(0);
            let s1l = mults.s1_lo.get(j).copied().and_then(to_int).unwrap_or(0);
            let s1h = mults.s1_hi.get(j).copied().and_then(to_int).unwrap_or(0);
            let a0 = r0.checked_sub(s0l)?.checked_add(s0h)?;
            let a1 = r1.checked_sub(s1l)?.checked_add(s1h)?;
            if a0 != a1 {
                return None;
            }
            if s0l > 0 {
                let lo = sides.exact_lower()?;
                state.beta_0 = state.beta_0.checked_sub(s0l.checked_mul(i128::from(lo))?)?;
                state
                    .arm0_cols
                    .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), s0l));
            }
            if s0h > 0 {
                let hi = sides.exact_upper()?;
                state.beta_0 = state.beta_0.checked_add(s0h.checked_mul(i128::from(hi))?)?;
                state
                    .arm0_cols
                    .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), s0h));
            }
            if s1l > 0 {
                let lo = sides.exact_lower()?;
                state.beta_1 = state.beta_1.checked_sub(s1l.checked_mul(i128::from(lo))?)?;
                state
                    .arm1_cols
                    .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), s1l));
            }
            if s1h > 0 {
                let hi = sides.exact_upper()?;
                state.beta_1 = state.beta_1.checked_add(s1h.checked_mul(i128::from(hi))?)?;
                state
                    .arm1_cols
                    .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), s1h));
            }
            if a0 != 0 {
                alpha.push((col, a0));
            }
            continue;
        };

        if best_m != 0 {
            disj_terms.push((col, best_m));
        }
        if let Some((arm_choice, side, bound_val, gap)) = fix_opt {
            let delta = gap.checked_mul(i128::from(bound_val))?;
            let premise = cut::ColumnPremise::new(col, side, bound_val);
            match (arm_choice, side) {
                (ArmChoice::First, domain::Side::Lower) => {
                    state.beta_0 = state.beta_0.checked_sub(delta)?;
                    state.arm0_cols.push((premise, gap));
                }
                (ArmChoice::First, domain::Side::Upper) => {
                    state.beta_0 = state.beta_0.checked_add(delta)?;
                    state.arm0_cols.push((premise, gap));
                }
                (ArmChoice::Second, domain::Side::Lower) => {
                    state.beta_1 = state.beta_1.checked_sub(delta)?;
                    state.arm1_cols.push((premise, gap));
                }
                (ArmChoice::Second, domain::Side::Upper) => {
                    state.beta_1 = state.beta_1.checked_add(delta)?;
                    state.arm1_cols.push((premise, gap));
                }
            }
        }
        if coeff != 0 {
            alpha.push((col, coeff));
        }
    }

    if alpha.is_empty() {
        return None;
    }

    let final_beta = state.beta_0.max(state.beta_1);
    let mut w0 = vec![(cut::SplitPremise::Assumed, u0_int)];
    w0.extend(arm0_rows);
    for (p, w) in state.arm0_cols {
        w0.push((cut::SplitPremise::Column(p), w));
    }
    let mut w1 = vec![(cut::SplitPremise::Assumed, v0_int)];
    w1.extend(arm1_rows);
    for (p, w) in state.arm1_cols {
        w1.push((cut::SplitPremise::Column(p), w));
    }

    let deriv = exact::Derivation::new(alpha, final_beta)?;
    let split_proof = cut::SplitProof::new(
        disj_terms,
        i128::from(disj.floor),
        [cut::SplitArm::new(1, w0), cut::SplitArm::new(1, w1)],
    );
    let proof = cut::CutProof::split(joined_validity, split_proof);
    let cut = deriv.into_cut(
        cut::SeparatorSlot::Cglp,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )?;

    let cfg = env.control.settings.cglp;
    if cut.support() > cfg.max_support.as_usize() {
        return None;
    }
    let max_dyn = u128::from(cfg.max_dynamism.get());
    if !cut.dynamism().is_some_and(|d| d <= max_dyn) {
        return None;
    }
    let min_eff = cfg.min_efficacy.approximate().max(MIN_EFFICACY_RATIO);
    let eff = cut.efficacy(env.relaxation.point);
    let _ = disj.is_binary;

    (eff.is_finite() && eff >= min_eff).then_some(cut)
}

fn reconcile_column(
    col: model_col::Id,
    a0: i128,
    a1: i128,
    sides: milp_lp::node::view::BoundSides,
    x_val: f64,
    state: &mut ReconcileState,
) -> Option<i128> {
    if a0 == a1 {
        return Some(a0);
    }
    let gap = a1.checked_sub(a0)?.checked_abs()?;
    let can_lo = sides.exact_lower().map(|lo| {
        (
            lo,
            if a0 > a1 {
                ArmChoice::First
            } else {
                ArmChoice::Second
            },
        )
    });
    let can_hi = sides.exact_upper().map(|hi| {
        (
            hi,
            if a0 < a1 {
                ArmChoice::First
            } else {
                ArmChoice::Second
            },
        )
    });

    enum SideChoice {
        Lower(i64, ArmChoice),
        Upper(i64, ArmChoice),
    }

    let chosen = match (can_lo, can_hi) {
        (Some((lo, arm_lo)), Some((hi, arm_hi))) => {
            let lo_score = (a0.min(a1) as f64) * x_val
                - (match arm_lo {
                    ArmChoice::First => state.beta_0 - gap.saturating_mul(i128::from(lo)),
                    ArmChoice::Second => state.beta_1 - gap.saturating_mul(i128::from(lo)),
                } as f64);
            let hi_score = (a0.max(a1) as f64) * x_val
                - (match arm_hi {
                    ArmChoice::First => state.beta_0 + gap.saturating_mul(i128::from(hi)),
                    ArmChoice::Second => state.beta_1 + gap.saturating_mul(i128::from(hi)),
                } as f64);
            if lo_score.total_cmp(&hi_score) != Ordering::Less {
                SideChoice::Lower(lo, arm_lo)
            } else {
                SideChoice::Upper(hi, arm_hi)
            }
        }
        (Some((lo, arm)), None) => SideChoice::Lower(lo, arm),
        (None, Some((hi, arm))) => SideChoice::Upper(hi, arm),
        (None, None) => return None,
    };

    match chosen {
        SideChoice::Lower(lo, arm) => {
            let delta = gap.checked_mul(i128::from(lo))?;
            let premise = cut::ColumnPremise::new(col, domain::Side::Lower, lo);
            match arm {
                ArmChoice::First => {
                    state.beta_0 = state.beta_0.checked_sub(delta)?;
                    state.arm0_cols.push((premise, gap));
                }
                ArmChoice::Second => {
                    state.beta_1 = state.beta_1.checked_sub(delta)?;
                    state.arm1_cols.push((premise, gap));
                }
            }
            Some(a0.min(a1))
        }
        SideChoice::Upper(hi, arm) => {
            let delta = gap.checked_mul(i128::from(hi))?;
            let premise = cut::ColumnPremise::new(col, domain::Side::Upper, hi);
            match arm {
                ArmChoice::First => {
                    state.beta_0 = state.beta_0.checked_add(delta)?;
                    state.arm0_cols.push((premise, gap));
                }
                ArmChoice::Second => {
                    state.beta_1 = state.beta_1.checked_add(delta)?;
                    state.arm1_cols.push((premise, gap));
                }
            }
            Some(a0.max(a1))
        }
    }
}

fn i64_within_coeff_limit(v: f64) -> Option<i64> {
    if !v.is_finite() || v.abs() > (simplex_coeff::Coefficient::LIMIT as f64) {
        return None;
    }
    Some(v as i64)
}
