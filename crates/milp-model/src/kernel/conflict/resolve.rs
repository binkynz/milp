//! 1-UIP conflict resolution with `BTreeSet` deduplication and incremental depth merging.

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::problem::column;

use crate::kernel::{model, trail};

/// Learned clause returned by 1-UIP conflict resolution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedClause {
    /// Normalized disjunction (first entry is highest-level; 1-UIP when unique at current depth).
    pub literals: Vec<trail::Literal>,
    /// Pivot literal (asserting 1-UIP only when `backtrack_level` is below current depth).
    pub asserting: trail::Literal,
    /// Backtrack level (below current depth only when a unique current-level literal remained).
    pub backtrack_level: u32,
    /// Literal block distance across trail decision levels.
    pub lbd: u16,
    /// Clause identifiers resolved from [`trail::TrailReason::Clause`] premises during 1-UIP.
    pub resolved_clauses: Vec<trail::ClauseId>,
}

impl super::ConflictStore {
    /// 1-UIP conflict resolution helper operating over the active trail and
    /// caller-supplied extra premise lookup `extra_reason(column, side, reason)`.
    ///
    /// Resolves literals falsified at the current decision level backward along
    /// [`trail::Trail::entries`] until a single asserting literal remains at the
    /// current decision depth (or resolves down cleanly at depth 0).
    ///
    /// `work_ops` is incremented by the number of elements the resolution touched: input
    /// conflict literals normalized, trail entries visited, literals merged per resolution
    /// step, and resolvent literals whose falsification depth was merged.
    /// The caller charges this count to its clock whether or not a clause is returned.
    pub fn resolve_1uip<F>(
        &self,
        conflict_literals: &[trail::Literal],
        km: &model::Model,
        trail: &trail::Trail,
        mut extra_reason: F,
        work_ops: &mut u64,
    ) -> Option<LearnedClause>
    where
        F: FnMut(column::Id, domain::Side, i64, trail::TrailReason) -> Option<Vec<trail::Literal>>,
    {
        let current_depth = trail.depth();
        *work_ops = work_ops.saturating_add(len_u64(conflict_literals.len()));
        let mut resolvent = trail::normalize_disjunction(conflict_literals);
        if resolvent.is_empty() || resolvent.len() > self.max_width {
            return None;
        }
        if current_depth == 0 {
            let first = *resolvent.first()?;
            return Some(LearnedClause {
                literals: resolvent,
                asserting: first,
                backtrack_level: 0,
                lbd: 1,
                resolved_clauses: Vec::new(),
            });
        }

        let mut depths = Vec::with_capacity(resolvent.len());
        let mut next_depths = Vec::with_capacity(resolvent.len());
        fill_falsified_depths(&resolvent, trail, &mut depths);
        *work_ops = work_ops.saturating_add(len_u64(resolvent.len()));
        let mut current_level_count = count_at_depth(&depths, current_depth);
        let mut seen_resolvents: BTreeSet<trail::Literal> = BTreeSet::new();
        let mut resolved_clauses: Vec<trail::ClauseId> = Vec::new();
        let mut combined: Vec<trail::Literal> = Vec::new();
        let mut next_resolvent: Vec<trail::Literal> = Vec::new();
        for entry in trail.entries().iter().rev() {
            if entry.depth < current_depth || current_level_count <= 1 {
                break;
            }
            *work_ops = work_ops.saturating_add(1);

            let derived_lit = trail::Literal::new(entry.column, entry.side, entry.applied);
            if derived_lit.negated_integer(km.columns()).is_none() {
                continue;
            }
            let target_side = entry.side.other();
            let pos =
                resolvent.partition_point(|l| (l.column, l.side) < (entry.column, target_side));
            let Some(&matched_lit) = resolvent.get(pos) else {
                continue;
            };
            if matched_lit.column != entry.column || matched_lit.side != target_side {
                continue;
            }
            // Only resolve at the exact trail step that first falsified `matched_lit`.
            let falsified_at_entry = match target_side {
                domain::Side::Upper => {
                    entry.applied > matched_lit.value
                        && entry
                            .previous
                            .finite()
                            .is_none_or(|prev| prev <= matched_lit.value)
                }
                domain::Side::Lower => {
                    entry.applied < matched_lit.value
                        && entry
                            .previous
                            .finite()
                            .is_none_or(|prev| prev >= matched_lit.value)
                }
            };
            if !falsified_at_entry {
                continue;
            }
            if !seen_resolvents.insert(matched_lit) {
                continue;
            }

            let (used_clause_id, antecedent) = match entry.reason {
                trail::TrailReason::Clause { id } => match self.clause_slice(id) {
                    Some(clause) if !clause.is_empty() => {
                        (Some(id), Some(Premise::Borrowed(clause)))
                    }
                    _ => (
                        None,
                        extra_reason(entry.column, entry.side, entry.applied, entry.reason)
                            .map(Premise::Owned),
                    ),
                },
                other => (
                    None,
                    extra_reason(entry.column, entry.side, entry.applied, other)
                        .map(Premise::Owned),
                ),
            };
            let Some(premise) = antecedent else {
                continue;
            };

            combined.clear();
            for &lit in &resolvent {
                if lit != matched_lit {
                    combined.push(lit);
                }
            }
            for &lit in premise.as_slice() {
                if lit != derived_lit {
                    combined.push(lit);
                }
            }
            *work_ops = work_ops.saturating_add(len_u64(combined.len()));
            trail::normalize_disjunction_into(&combined, &mut next_resolvent);
            if !next_resolvent.is_empty() && next_resolvent.len() <= self.max_width {
                if let Some(cid) = used_clause_id {
                    resolved_clauses.push(cid);
                }
                let new_cur_count = merge_falsified_depths(
                    &resolvent,
                    &depths,
                    &next_resolvent,
                    trail,
                    current_depth,
                    &mut next_depths,
                );
                *work_ops = work_ops.saturating_add(len_u64(next_resolvent.len()));
                std::mem::swap(&mut resolvent, &mut next_resolvent);
                std::mem::swap(&mut depths, &mut next_depths);
                current_level_count = new_cur_count;
            }
        }

        let asserting_pos = depths.iter().position(|&d| d == current_depth).unwrap_or(0);
        if asserting_pos > 0 && asserting_pos < resolvent.len() {
            resolvent.swap(0, asserting_pos);
            depths.swap(0, asserting_pos);
        }
        let asserting = *resolvent.first()?;

        let max_other_depth = depths
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        depths.retain(|&d| d > 0);
        depths.sort_unstable();
        depths.dedup();
        let lbd = u16::try_from(depths.len().max(1)).unwrap_or(u16::MAX);

        Some(LearnedClause {
            literals: resolvent,
            asserting,
            backtrack_level: max_other_depth,
            lbd,
            resolved_clauses,
        })
    }
}

enum Premise<'a> {
    Borrowed(&'a [trail::Literal]),
    Owned(Vec<trail::Literal>),
}

impl Premise<'_> {
    fn as_slice(&self) -> &[trail::Literal] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec,
        }
    }
}

fn literal_falsified_depth(lit: trail::Literal, trail: &trail::Trail) -> u32 {
    let Some(cbox) = trail.box_of(lit.column) else {
        return 0;
    };
    if !lit.falsified_by(cbox) {
        return 0;
    }

    trail.falsified_depth(lit)
}

fn fill_falsified_depths(resolvent: &[trail::Literal], trail: &trail::Trail, out: &mut Vec<u32>) {
    out.clear();
    out.extend(resolvent.iter().map(|&l| literal_falsified_depth(l, trail)));
}

/// Reuses cached falsification depths for literals unchanged between `prev` and `next`
/// (both strictly sorted by `(column, side)`), querying `trail` only for newly introduced
/// or threshold-weakened literals. Returns the updated count of literals falsified at
/// `current_depth`.
fn merge_falsified_depths(
    prev: &[trail::Literal],
    prev_depths: &[u32],
    next: &[trail::Literal],
    trail: &trail::Trail,
    current_depth: u32,
    out: &mut Vec<u32>,
) -> usize {
    out.clear();
    out.reserve(next.len());
    let mut old_idx = 0_usize;
    let mut cur_count = 0_usize;
    for &lit in next {
        let key = (lit.column, lit.side);
        while let Some(&old_lit) = prev.get(old_idx)
            && (old_lit.column, old_lit.side) < key
        {
            old_idx = old_idx.saturating_add(1);
        }
        let depth = if let (Some(&old_lit), Some(&old_depth)) =
            (prev.get(old_idx), prev_depths.get(old_idx))
            && old_lit == lit
        {
            old_idx = old_idx.saturating_add(1);
            old_depth
        } else {
            literal_falsified_depth(lit, trail)
        };
        if depth == current_depth {
            cur_count = cur_count.saturating_add(1);
        }
        out.push(depth);
    }

    cur_count
}

fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

fn count_at_depth(depths: &[u32], depth: u32) -> usize {
    depths.iter().filter(|&&d| d == depth).count()
}
