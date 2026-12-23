//! 1-UIP conflict resolution with direct sorted merging and incremental depth merging.

use milp_core::domain;
use milp_core::problem::column;
use milp_core::util;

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
        let mut resolved_clauses: Vec<trail::ClauseId> = Vec::new();
        let mut combined: Vec<trail::Literal> = Vec::new();
        let mut next_resolvent: Vec<trail::Literal> = Vec::new();
        let (Some(first_lit), Some(last_lit)) = (resolvent.first(), resolvent.last()) else {
            return None;
        };
        let mut min_col = first_lit.column;
        let mut max_col = last_lit.column;
        let cols = km.columns();
        for entry in trail.entries().iter().rev() {
            if entry.depth < current_depth || current_level_count <= 1 {
                break;
            }
            *work_ops = work_ops.saturating_add(1);

            if entry.column < min_col || entry.column > max_col {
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
            // Trail steps tighten each `(column, side)` strictly monotonically, so `matched_lit`
            // satisfies `falsified_at_entry` at most once during the reverse trail walk.
            let derived_lit = trail::Literal::new(entry.column, entry.side, entry.applied);
            if derived_lit.negated_integer(cols).is_none() {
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

            let input_count = merge_resolvent_into(
                &resolvent,
                matched_lit,
                premise.as_slice(),
                derived_lit,
                &mut next_resolvent,
                &mut combined,
            );
            *work_ops = work_ops.saturating_add(len_u64(input_count));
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
                if let (Some(first_lit), Some(last_lit)) = (resolvent.first(), resolvent.last()) {
                    min_col = first_lit.column;
                    max_col = last_lit.column;
                }
            }
        }

        if depths.is_empty() || depths.len() != resolvent.len() {
            return None;
        }
        let asserting_pos = depths
            .iter()
            .position(|&d| d == current_depth)
            .unwrap_or_else(|| {
                let mut best_pos = 0_usize;
                let mut best_depth = 0_u32;
                for (idx, &d) in depths.iter().enumerate() {
                    if d > best_depth {
                        best_depth = d;
                        best_pos = idx;
                    }
                }
                best_pos
            });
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

fn merge_resolvent_into(
    resolvent: &[trail::Literal],
    matched_lit: trail::Literal,
    premise: &[trail::Literal],
    derived_lit: trail::Literal,
    out: &mut Vec<trail::Literal>,
    combined: &mut Vec<trail::Literal>,
) -> usize {
    let premise_sorted = premise
        .windows(2)
        .all(|w| matches!(w, [a, b] if (a.column, a.side) <= (b.column, b.side)));
    if premise_sorted {
        out.clear();
        out.reserve(resolvent.len().saturating_add(premise.len()));
        let mut r_iter = resolvent.iter().copied();
        let mut p_iter = premise.iter().copied();
        let mut next_r = r_iter.find(|&l| l != matched_lit);
        let mut next_p = p_iter.find(|&l| l != derived_lit);
        let mut input_count = 0_usize;
        let mut push_weakened = |lit: trail::Literal| {
            if let Some(last) = out.last_mut()
                && last.column == lit.column
                && last.side == lit.side
            {
                match last.side {
                    domain::Side::Lower => last.value = last.value.min(lit.value),
                    domain::Side::Upper => last.value = last.value.max(lit.value),
                }
            } else {
                out.push(lit);
            }
        };
        loop {
            match (next_r, next_p) {
                (Some(a), Some(b)) => {
                    if (a.column, a.side) <= (b.column, b.side) {
                        push_weakened(a);
                        next_r = r_iter.find(|&l| l != matched_lit);
                    } else {
                        push_weakened(b);
                        next_p = p_iter.find(|&l| l != derived_lit);
                    }
                    input_count = input_count.saturating_add(1);
                }
                (Some(a), None) => {
                    push_weakened(a);
                    input_count = input_count.saturating_add(1);
                    for rest in r_iter.by_ref() {
                        if rest != matched_lit {
                            push_weakened(rest);
                            input_count = input_count.saturating_add(1);
                        }
                    }
                    break;
                }
                (None, Some(b)) => {
                    push_weakened(b);
                    input_count = input_count.saturating_add(1);
                    for rest in p_iter.by_ref() {
                        if rest != derived_lit {
                            push_weakened(rest);
                            input_count = input_count.saturating_add(1);
                        }
                    }
                    break;
                }
                (None, None) => break,
            }
        }
        return input_count;
    }

    combined.clear();
    combined.reserve(resolvent.len().saturating_add(premise.len()));
    for &lit in resolvent {
        if lit != matched_lit {
            combined.push(lit);
        }
    }
    for &lit in premise {
        if lit != derived_lit {
            combined.push(lit);
        }
    }
    trail::normalize_disjunction_into(combined, out);
    combined.len()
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
    let mut old_iter = prev.iter().copied().zip(prev_depths.iter().copied());
    let mut next_old = old_iter.next();
    let mut cur_count = 0_usize;
    for &lit in next {
        let key = (lit.column, lit.side);
        while let Some((old_lit, _)) = next_old
            && (old_lit.column, old_lit.side) < key
        {
            next_old = old_iter.next();
        }
        let depth = if let Some((old_lit, old_depth)) = next_old
            && old_lit == lit
        {
            next_old = old_iter.next();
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
    util::sat_u64(len)
}

fn count_at_depth(depths: &[u32], depth: u32) -> usize {
    depths.iter().filter(|&&d| d == depth).count()
}
