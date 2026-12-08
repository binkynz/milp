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

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::domain;
use milp_core::model::{column as model_col, level as model_level, row as model_row};
use milp_core::space::validity;
use milp_lp::node as lp_node;
use milp_lp::structure;

use crate::separate::cglp_solve;
use crate::{cut, separate};

const MAX_CAND_ROW_LEN: usize = 256;
const MAX_SLACK: f64 = 0.5;
const TIGHT_SLACK: f64 = 1e-4;
pub(super) const MAX_ROW_COEFF: i64 = 1_i64 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DomainKind {
    General,
    Binary,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Disjunction {
    pub(super) col: model_col::Id,
    pub(super) floor: i64,
    pub(super) ceil: i64,
}

#[derive(Clone, Copy, Debug)]
struct RankedDisjunction {
    disj: Disjunction,
    domain: DomainKind,
    dist_mid: f64,
    tight_deg: usize,
}

#[derive(Clone, Debug)]
pub(super) struct LocalRow {
    pub(super) premise: cut::RowPremise,
    pub(super) terms: Vec<(model_col::Id, i64)>,
    pub(super) rhs: i64,
    pub(super) slack: f64,
    pub(super) max_abs: i64,
    pub(super) validity: validity::Validity,
}

pub(super) struct Submatrix {
    pub(super) rows: Vec<LocalRow>,
    pub(super) cols: Vec<model_col::Id>,
    pub(super) max_abs: i64,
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
        let outcome = cglp_solve::solve_disjunction(env, disj, &sub);
        work = work.saturating_add(outcome.work);
        if outcome.status == separate::SeparationStatus::Cancelled {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if let Some(cut) = outcome.cut {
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
    let mut ranked: Vec<RankedDisjunction> = Vec::new();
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
        let domain = if sides.exact_lower() == Some(0) && sides.exact_upper() == Some(1) {
            DomainKind::Binary
        } else {
            DomainKind::General
        };
        let dist_mid = (frac - 0.5).abs();
        ranked.push(RankedDisjunction {
            disj: Disjunction { col, floor, ceil },
            domain,
            dist_mid,
            tight_deg,
        });
    }

    ranked.sort_by(|l, r| {
        r.domain
            .cmp(&l.domain)
            .then_with(|| l.dist_mid.total_cmp(&r.dist_mid))
            .then_with(|| r.tight_deg.cmp(&l.tight_deg))
            .then_with(|| l.disj.col.cmp(&r.disj.col))
    });

    ranked.into_iter().map(|entry| entry.disj).collect()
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
