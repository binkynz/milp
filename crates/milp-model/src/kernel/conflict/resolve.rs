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
        let resolvent = trail::normalize_disjunction(conflict_literals);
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

        let mut state = Resolvent::new(resolvent, current_depth, trail)?;
        *work_ops = work_ops.saturating_add(len_u64(state.literals.len()));
        let mut resolved_clauses: Vec<trail::ClauseId> = Vec::new();
        let cols = km.columns();
        for entry in trail.entries().iter().rev() {
            if entry.depth < current_depth || state.current_level_count <= 1 {
                break;
            }
            *work_ops = work_ops.saturating_add(1);

            let Some(matched_lit) = state.falsified_by(entry) else {
                continue;
            };
            // Trail steps tighten each `(column, side)` strictly monotonically, so `matched_lit`
            // is falsified by exactly one entry of the reverse trail walk.
            let derived_lit = trail::Literal::new(entry.column, entry.side, entry.applied);
            if derived_lit.negated_integer(cols).is_none() {
                continue;
            }

            let clause = match entry.reason {
                trail::TrailReason::Clause { id } => self
                    .clause_slice(id)
                    .filter(|clause| !clause.is_empty())
                    .map(|clause| (id, clause)),
                _ => None,
            };
            let premise = match clause {
                Some((_, clause)) => Premise::Borrowed(clause),
                None => match extra_reason(entry.column, entry.side, entry.applied, entry.reason) {
                    Some(literals) => Premise::Owned(literals),
                    None => continue,
                },
            };

            let input_count = state.merge(matched_lit, premise.as_slice(), derived_lit);
            *work_ops = work_ops.saturating_add(len_u64(input_count));
            if !state.next.is_empty() && state.next.len() <= self.max_width {
                resolved_clauses.extend(clause.map(|(id, _)| id));
                state.advance(trail, current_depth);
                *work_ops = work_ops.saturating_add(len_u64(state.literals.len()));
            }
        }

        state.into_learned(current_depth, resolved_clauses)
    }
}

/// Working clause of a resolution walk with the falsification depth of every literal.
struct Resolvent {
    /// Strictly sorted by `(column, side)`.
    literals: Vec<trail::Literal>,
    depths: Vec<u32>,
    current_level_count: usize,
    min_col: column::Id,
    max_col: column::Id,
    /// Candidate resolvent produced by [`Self::merge`].
    next: Vec<trail::Literal>,
    next_depths: Vec<u32>,
    combined: Vec<trail::Literal>,
}

impl Resolvent {
    fn new(
        literals: Vec<trail::Literal>,
        current_depth: u32,
        trail: &trail::Trail,
    ) -> Option<Self> {
        let min_col = literals.first()?.column;
        let max_col = literals.last()?.column;
        let mut depths = Vec::with_capacity(literals.len());
        depths.extend(literals.iter().map(|&l| literal_falsified_depth(l, trail)));
        Some(Self {
            current_level_count: depths.iter().filter(|&&d| d == current_depth).count(),
            next_depths: Vec::with_capacity(literals.len()),
            literals,
            depths,
            min_col,
            max_col,
            next: Vec::new(),
            combined: Vec::new(),
        })
    }

    /// The literal that `entry` was the first trail step to falsify, if any.
    #[inline]
    fn falsified_by(&self, entry: &trail::TrailEntry) -> Option<trail::Literal> {
        if entry.column < self.min_col || entry.column > self.max_col {
            return None;
        }
        let side = entry.side.other();
        let pos = self
            .literals
            .partition_point(|l| (l.column, l.side) < (entry.column, side));
        let lit = *self.literals.get(pos)?;
        if lit.column != entry.column || lit.side != side {
            return None;
        }
        let previous = entry.previous.finite();
        let first_falsified = match side {
            domain::Side::Upper => {
                entry.applied > lit.value && previous.is_none_or(|prev| prev <= lit.value)
            }
            domain::Side::Lower => {
                entry.applied < lit.value && previous.is_none_or(|prev| prev >= lit.value)
            }
        };
        first_falsified.then_some(lit)
    }

    /// Resolves `matched_lit` against `premise` into `next`, returning the literals merged.
    fn merge(
        &mut self,
        matched_lit: trail::Literal,
        premise: &[trail::Literal],
        derived_lit: trail::Literal,
    ) -> usize {
        merge_resolvent_into(
            &self.literals,
            matched_lit,
            premise,
            derived_lit,
            &mut self.next,
            &mut self.combined,
        )
    }

    /// Adopts the merged candidate.
    fn advance(&mut self, trail: &trail::Trail, current_depth: u32) {
        self.current_level_count = merge_falsified_depths(
            &self.literals,
            &self.depths,
            &self.next,
            trail,
            current_depth,
            &mut self.next_depths,
        );
        std::mem::swap(&mut self.literals, &mut self.next);
        std::mem::swap(&mut self.depths, &mut self.next_depths);
        if let (Some(first), Some(last)) = (self.literals.first(), self.literals.last()) {
            self.min_col = first.column;
            self.max_col = last.column;
        }
    }

    /// Puts the asserting literal first: one at `current_depth`, else the first deepest one.
    fn into_learned(
        self,
        current_depth: u32,
        resolved_clauses: Vec<trail::ClauseId>,
    ) -> Option<LearnedClause> {
        let Self {
            mut literals,
            mut depths,
            ..
        } = self;
        if depths.is_empty() || depths.len() != literals.len() {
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
        if asserting_pos > 0 && asserting_pos < literals.len() {
            literals.swap(0, asserting_pos);
            depths.swap(0, asserting_pos);
        }
        let asserting = *literals.first()?;

        let backtrack_level = depths.iter().skip(1).copied().max().unwrap_or(0);
        depths.retain(|&d| d > 0);
        depths.sort_unstable();
        depths.dedup();
        let lbd = u16::try_from(depths.len().max(1)).unwrap_or(u16::MAX);

        Some(LearnedClause {
            literals,
            asserting,
            backtrack_level,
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
