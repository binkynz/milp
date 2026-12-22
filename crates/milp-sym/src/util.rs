//! Shared internal helpers for symmetry extraction and graph construction.

use milp_core::problem;

use super::{factors, orbitope};

/// Returns `true` when `lex` overlaps any active orbitope matrix or static binary lex pair.
pub(super) fn lex_factor_covered(
    lex: &factors::LexFactor,
    orbitopes: &[orbitope::OrbitopalSpec],
    check_orbitopes: bool,
    static_lex_pairs: &[factors::BinaryLexPair],
) -> bool {
    let in_omega = |slot: usize| lex.omega_rank.get(slot).copied().flatten().is_some();
    if static_lex_pairs.iter().any(|p| in_omega(p.leader.slot())) {
        return true;
    }
    check_orbitopes
        && orbitopes
            .iter()
            .any(|spec| spec.matrix.iter().flatten().any(|&c| in_omega(c as usize)))
}

/// Returns the canonical representative of `x` in union-find array `parent`
/// with iterative path compression.
pub(super) fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while let Some(&p) = parent.get(root) {
        if p == root {
            break;
        }
        root = p;
    }
    while x != root {
        let Some(&next) = parent.get(x) else {
            break;
        };
        if let Some(p) = parent.get_mut(x) {
            *p = root;
        }
        x = next;
    }

    root
}

/// Unions the sets containing `a` and `b`, attaching the larger root under the smaller.
pub(super) fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        let lo = ra.min(rb);
        let hi = ra.max(rb);
        if let Some(p) = parent.get_mut(hi) {
            *p = lo;
        }
    }
}

/// Returns a per-column flag marking integer columns bounded exactly to `[0, 1]`.
pub(super) fn binary_column_flags(problem: &problem::Problem) -> Vec<bool> {
    let bounds_vec = problem.steering_bounds();
    problem
        .columns()
        .iter()
        .map(|(cid, col)| {
            let is_int = matches!(col.integrality(), problem::column::Integrality::Integer);
            let (lo, hi) = match bounds_vec.get(cid.slot()) {
                Some(Ok(b)) => (b.lower(), b.upper()),
                _ => (col.bounds().lower(), col.bounds().upper()),
            };
            is_int && lo == 0 && hi == 1
        })
        .collect()
}

/// Marks every column appearing in `con` as frozen in `frozen_cols`.
pub(super) fn freeze_constraint_columns(
    con: &problem::constraint::Constraint,
    frozen_cols: &mut [bool],
) -> Result<(), super::graph::GraphError> {
    match con.kind() {
        problem::constraint::ConstraintKind::Linear(row) => {
            for &(col, _) in row.terms() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Indicator(ind) => {
            if let Some(flag) = frozen_cols.get_mut(ind.literal().slot()) {
                *flag = true;
            }
            for &(col, _) in ind.terms() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Cardinality(card) => {
            for &col in card.columns() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        _ => return Err(super::graph::GraphError::UnsupportedConstraintKind),
    }

    Ok(())
}
