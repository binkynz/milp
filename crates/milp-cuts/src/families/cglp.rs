//! Localized lift-and-project disjunctive cutting planes (CGLP).
//!
//! Separates split cuts over single-variable integer disjunctions `x_k <= floor \/ x_k >= ceil`
//! on localized submatrices around each fractional integer variable, solving each CGLP subproblem
//! internally via [`crate::families::cglp::solve`] and rationalizing the resulting multipliers into exact
//! `i128` two-arm [`cut_proof::SplitProof`] certificates.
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

pub(super) mod solve;
pub(super) mod strengthen;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::problem::column;
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::cut_proof;
use milp_model::kernel::structure;

use crate::env as separate;
use crate::families::cglp::solve as cglp_solve;

const MAX_SLACK: f64 = 0.5;
const TIGHT_SLACK: f64 = 1e-4;
const MIN_FRAC: f64 = 1e-3;
pub(super) const MAX_ROW_COEFF: i64 = 1_i64 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DomainKind {
    General,
    Binary,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Disjunction {
    pub(super) col: column::Id,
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
    pub(super) premise: cut_proof::RowPremise,
    pub(super) terms: Vec<(column::Id, i64)>,
    pub(super) rhs: i64,
    pub(super) slack: f64,
    pub(super) max_abs: i64,
    pub(super) validity: validity::Validity,
}

pub(super) struct Submatrix {
    pub(super) rows: Vec<LocalRow>,
    pub(super) cols: Vec<column::Id>,
    pub(super) max_abs: i64,
}

struct ActiveRows {
    rows: Vec<LocalRow>,
    col_to_rows: BTreeMap<column::Id, Vec<usize>>,
    work: u64,
    cancelled: bool,
}

/// Separates disjunctive split cuts using localized lift-and-project CGLP subproblems with
/// cooperative cancellation polling.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let active = collect_active_rows(env, bases);
    if active.cancelled {
        return separate::SeparationResult::cancelled(Vec::new(), active.work);
    }
    let rows = active.rows;
    let col_to_rows = active.col_to_rows;
    let mut work = active.work;
    if rows.len() < 2 {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let disjunctions = select_disjunctions(env, &rows, &col_to_rows);
    if disjunctions.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }

    let max_disj = env.control.settings.cglp.max_disjunctions.as_usize();
    let stall_limit = (max_disj / 4).clamp(2, 6);
    let mut cuts = Vec::new();
    let mut seen: BTreeSet<(Vec<(column::Id, i64)>, i64)> = BTreeSet::new();
    let mut zero_streak = 0_usize;

    for disj in disjunctions.into_iter().take(max_disj) {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        let rem_work = env.control.budget.saturating_sub(work);
        if rem_work == 0 || zero_streak >= stall_limit {
            break;
        }
        let sub = extract_submatrix(env, disj.col, &rows, &col_to_rows, &mut work);
        if sub.rows.len() < 2 || sub.cols.len() < 2 {
            continue;
        }
        let rem_for_lp = env.control.budget.saturating_sub(work);
        if rem_for_lp < 64 {
            break;
        }
        let outcome = cglp_solve::solve_disjunction(env, disj, &sub, rem_for_lp);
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
    env: &separate::SeparationEnv<'_>,
    bases: &[separate::BaseInequality],
) -> ActiveRows {
    let mut rows = Vec::new();
    let mut col_to_rows: BTreeMap<column::Id, Vec<usize>> = BTreeMap::new();
    let mut work = 0_u64;
    let scan_budget = (env.control.budget / 2).max(1);

    let sort_cost = util::sat_u64(bases.len().div_ceil(8));
    let ordered_indices: Vec<usize> = if sort_cost < scan_budget {
        work = work.saturating_add(sort_cost);
        let mut ranked: Vec<(usize, usize)> = bases
            .iter()
            .enumerate()
            .filter_map(|(idx, base)| {
                let len = base.derivation.len();
                (len > 0).then_some((len, idx))
            })
            .collect();
        ranked.sort_unstable();
        ranked.into_iter().map(|(_, idx)| idx).collect()
    } else {
        (0..bases.len()).collect()
    };

    for base_idx in ordered_indices {
        if env.is_cancelled() {
            return ActiveRows {
                rows,
                col_to_rows,
                work,
                cancelled: true,
            };
        }
        if work >= scan_budget {
            break;
        }
        let Some(base) = bases.get(base_idx) else {
            continue;
        };
        let [(premise, 1)] = base.rows.as_slice() else {
            work = work.saturating_add(1);
            continue;
        };
        if !structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage)
            || separate::join_validity(env.scope.validity, base.validity, env.scope.lineage)
                .is_none()
        {
            work = work.saturating_add(1);
            continue;
        }
        let len = base.derivation.len();
        if len == 0 {
            continue;
        }

        let Ok(rhs) = i64::try_from(base.derivation.upper()) else {
            work = work.saturating_add(1);
            continue;
        };
        if rhs.saturating_abs() > MAX_ROW_COEFF {
            work = work.saturating_add(1);
            continue;
        }
        let mut terms = Vec::with_capacity(len);
        let mut max_abs = rhs.saturating_abs();
        let mut act = 0.0_f64;
        let mut ok = true;
        for (col, coeff) in base.derivation.terms() {
            work = work.saturating_add(1);
            if work >= scan_budget {
                ok = false;
                break;
            }
            let Ok(c_i64) = i64::try_from(coeff) else {
                ok = false;
                break;
            };
            if c_i64.saturating_abs() > MAX_ROW_COEFF {
                ok = false;
                break;
            }
            max_abs = max_abs.max(c_i64.saturating_abs());
            act += (c_i64 as f64) * env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
            terms.push((col, c_i64));
        }
        if !ok || !act.is_finite() {
            continue;
        }
        let slack = ((rhs as f64) - act).max(0.0);
        if slack <= MAX_SLACK {
            let idx = rows.len();
            for &(c, _) in &terms {
                col_to_rows.entry(c).or_default().push(idx);
            }
            rows.push(LocalRow {
                premise: *premise,
                terms,
                rhs,
                slack,
                max_abs,
                validity: base.validity,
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

    ActiveRows {
        rows,
        col_to_rows,
        work,
        cancelled: false,
    }
}

fn select_disjunctions(
    env: &separate::SeparationEnv<'_>,
    rows: &[LocalRow],
    col_to_rows: &BTreeMap<column::Id, Vec<usize>>,
) -> Vec<Disjunction> {
    let mut ranked: Vec<RankedDisjunction> = Vec::new();
    for (col, info) in env.model.problem.columns().iter() {
        if info.integrality() != column::Integrality::Integer {
            continue;
        }
        let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
        if !val.is_finite() {
            continue;
        }
        let floor_f = val.floor();
        let frac = val - floor_f;
        if !(MIN_FRAC..=1.0 - MIN_FRAC).contains(&frac) || floor_f.abs() > (MAX_ROW_COEFF as f64) {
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
    seed_col: column::Id,
    rows: &[LocalRow],
    col_to_rows: &BTreeMap<column::Id, Vec<usize>>,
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
        if chosen_rows.len() >= max_rows
            || chosen_cols.len() >= max_cols
            || *work >= env.control.budget
            || env.is_cancelled()
        {
            break;
        }
        let Some(row_list) = col_to_rows.get(&col) else {
            continue;
        };
        for &r_idx in row_list {
            if chosen_rows.len() >= max_rows || *work >= env.control.budget || env.is_cancelled() {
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
    let local_cols: Vec<column::Id> = chosen_cols.into_iter().collect();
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

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::structure;

    use crate::env as separate;
    use crate::exact;
    use crate::settings;

    #[test]
    fn collect_active_rows_admits_long_rows_smoothly_across_255_256_257_within_budget() {
        for row_len in [255_usize, 256, 257, 300] {
            let mut pb = builder::Builder::new();
            let mut cols = Vec::with_capacity(row_len);
            for _ in 0..row_len {
                cols.push(pb.add_binary().unwrap());
            }
            let terms: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
            pb.add_linear_domain(
                terms,
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let c0 = *cols.first().unwrap();
            let lvl = pb
                .add_level(
                    objective::Sense::Minimize,
                    [(c0, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let prob = pb.build().unwrap();
            let st = structure::Structure::new();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let mut point = vec![0.0_f64; row_len];
            if let Some(slot) = point.first_mut() {
                *slot = 1.0;
            }
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), lvl),
            )
            .with_control(separate::PassControl::new(
                settings::CutSettings::default(),
                10_000,
                None,
            ));

            let active = super::collect_active_rows(&env, &bases);
            assert!(
                !active.cancelled,
                "row_len={row_len} should not be cancelled"
            );
            assert_eq!(
                active.rows.len(),
                1,
                "row_len={row_len} must be admitted without a 256-term cliff"
            );
            assert!(active.work > 0);
        }

        // Tight budget stops collect_active_rows smoothly without scanning past scan_budget.
        let mut pb = builder::Builder::new();
        let mut cols = Vec::with_capacity(300);
        for _ in 0..300 {
            cols.push(pb.add_binary().unwrap());
        }
        let terms: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
        pb.add_linear_domain(
            terms,
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let c0 = *cols.first().unwrap();
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(c0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.0_f64; 300];
        if let Some(slot) = point.first_mut() {
            *slot = 1.0;
        }
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(
            settings::CutSettings::default(),
            64,
            None,
        ));
        let active = super::collect_active_rows(&env, &bases);
        assert!(active.rows.is_empty());
        assert!(active.work <= 64);
    }
}
