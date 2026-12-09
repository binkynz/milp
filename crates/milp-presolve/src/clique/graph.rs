//! Binary variable implication graph and strongly connected component equivalence analysis.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::row;

use crate::clique;
use crate::implied;
use crate::scheduler;
use crate::working::{row as working_row, strengthen};

const DEFAULT_EDGE_LIMIT: usize = 250_000;
const CLIQUE_PAIRWISE_LIMIT: usize = 32;
const MAX_BUCKET_EDGES: usize = 256;

/// Controls whether binary cliques are expanded into pairwise implications when building the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliquePopulation {
    ExpandPairwise,
    RowsAndVubsOnly,
}

/// Source justifying an edge or implied bound inside [`ImplicationGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Witness {
    Row(row::Id),
    Probing,
}

/// Non-binary bound deduction `literal => (column side value)` stored in the implication graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ImpliedBound {
    pub(crate) column: u32,
    pub(crate) side: domain::Side,
    pub(crate) value: i64,
    pub(crate) witness: Witness,
}

/// Directed binary equivalence or complement substitution discovered by SCC condensation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BinaryEquivalence {
    pub(crate) column: u32,
    pub(crate) representative: u32,
    pub(crate) polarity: clique::Polarity,
}

/// Output of iterative Tarjan SCC condensation over binary literals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SccAnalysis {
    pub(crate) forced: Vec<(u32, clique::Polarity)>,
    pub(crate) equivalences: Vec<BinaryEquivalence>,
    pub(crate) conflict_col: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TarjanFrame {
    node: usize,
    edge_pos: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackMark {
    Off,
    On,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SubstitutionRole {
    KeptAnchor,
    Substitutable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SccMember {
    lit: clique::Literal,
    role: SubstitutionRole,
}

/// Directed implication graph over packed binary literals alongside VUB implied bounds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ImplicationGraph {
    edges: Vec<Vec<(clique::Literal, Witness)>>,
    bounds: Vec<Vec<ImpliedBound>>,
    edge_count: usize,
    bound_count: usize,
    edge_limit: usize,
}

impl ImplicationGraph {
    pub(crate) fn new(num_cols: usize) -> Self {
        let num_lits = num_cols.saturating_mul(2);

        Self {
            edges: vec![Vec::new(); num_lits],
            bounds: vec![Vec::new(); num_lits],
            edge_count: 0,
            bound_count: 0,
            edge_limit: DEFAULT_EDGE_LIMIT,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.edge_count == 0 && self.bound_count == 0
    }

    pub(crate) fn edges_of(&self, lit: clique::Literal) -> &[(clique::Literal, Witness)] {
        lit.index()
            .and_then(|idx| self.edges.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn bounds_of(&self, lit: clique::Literal) -> &[ImpliedBound] {
        lit.index()
            .and_then(|idx| self.bounds.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn add_implication(
        &mut self,
        from: clique::Literal,
        to: clique::Literal,
        witness: Witness,
    ) {
        if from == to {
            return;
        }
        let (Some(idx), Some(idx_c)) = (from.index(), to.negated().index()) else {
            return;
        };
        let contra_to = from.negated();
        let need_fwd = self
            .edges
            .get(idx)
            .is_some_and(|bucket| !bucket.iter().any(|&(dest, _)| dest == to));
        let same_pair = idx == idx_c && to == contra_to;
        let need_rev = !same_pair
            && self
                .edges
                .get(idx_c)
                .is_some_and(|bucket| !bucket.iter().any(|&(dest, _)| dest == contra_to));
        let added = usize::from(need_fwd).saturating_add(usize::from(need_rev));
        if added == 0 || self.edge_count.saturating_add(added) > self.edge_limit {
            return;
        }
        if need_fwd
            && self
                .edges
                .get(idx)
                .is_none_or(|bucket| bucket.len() >= MAX_BUCKET_EDGES)
        {
            return;
        }
        if need_rev
            && self
                .edges
                .get(idx_c)
                .is_none_or(|bucket| bucket.len() >= MAX_BUCKET_EDGES)
        {
            return;
        }
        if need_fwd && let Some(bucket) = self.edges.get_mut(idx) {
            bucket.push((to, witness));
            self.edge_count = self.edge_count.saturating_add(1);
        }
        if need_rev && let Some(bucket_c) = self.edges.get_mut(idx_c) {
            bucket_c.push((contra_to, witness));
            self.edge_count = self.edge_count.saturating_add(1);
        }
    }

    pub(crate) fn add_implied_bound(&mut self, from: clique::Literal, bound: ImpliedBound) {
        let Some(idx) = from.index() else {
            return;
        };
        let Some(bucket) = self.bounds.get_mut(idx) else {
            return;
        };
        if !bucket.iter().any(|existing| {
            existing.column == bound.column
                && existing.side == bound.side
                && match bound.side {
                    domain::Side::Lower => existing.value >= bound.value,
                    domain::Side::Upper => existing.value <= bound.value,
                }
        }) {
            bucket.push(bound);
            self.bound_count = self.bound_count.saturating_add(1);
        }
    }

    pub(crate) fn populate_from<'a>(
        &mut self,
        rows: impl Iterator<Item = clique::RowSlice<'a>>,
        cliques: &clique::CliqueTable,
        columns: working_row::ColumnView<'_>,
        scheduler: Option<&mut scheduler::PresolveScheduler<'_>>,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        self.populate_from_mode(
            rows,
            cliques,
            columns,
            CliquePopulation::ExpandPairwise,
            scheduler,
            cancel,
        )
    }

    pub(crate) fn populate_from_mode<'a>(
        &mut self,
        rows: impl Iterator<Item = clique::RowSlice<'a>>,
        cliques: &clique::CliqueTable,
        columns: working_row::ColumnView<'_>,
        mode: CliquePopulation,
        scheduler: Option<&mut scheduler::PresolveScheduler<'_>>,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        let mut sched_opt = scheduler;
        if mode == CliquePopulation::ExpandPairwise {
            for clique in cliques.cliques() {
                if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                    return false;
                }
                let k = u64::try_from(clique.literals.len()).unwrap_or(0);
                let pair_work = if clique.literals.len() > CLIQUE_PAIRWISE_LIMIT {
                    1
                } else {
                    k.saturating_mul(k.saturating_sub(1)) / 2
                }
                .max(1);
                if let Some(sched) = sched_opt.as_deref_mut()
                    && !sched.record_work(pair_work).is_running()
                {
                    return false;
                }
                if clique.literals.len() > CLIQUE_PAIRWISE_LIMIT {
                    continue;
                }
                for (i, &l_i) in clique.literals.iter().enumerate() {
                    for &l_j in clique.literals.iter().skip(i.saturating_add(1)) {
                        self.add_implication(l_i, l_j.negated(), Witness::Row(clique.row));
                    }
                }
            }
        }
        for slice in rows {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return false;
            }
            if let Some(sched) = sched_opt.as_deref_mut()
                && !sched.record_work(1).is_running()
            {
                return false;
            }
            if slice.placement == clique::RowPlacement::Aside {
                continue;
            }
            if slice.terms.len() == 2 {
                self.extract_two_var_row(slice, columns);
            } else {
                self.extract_vub_row(slice, columns);
            }
        }
        self.normalize();

        true
    }

    pub(crate) fn normalize(&mut self) {
        for bucket in &mut self.edges {
            bucket.sort_unstable();
            bucket.dedup_by_key(|(lit, _)| *lit);
        }
        for bucket in &mut self.bounds {
            bucket.sort_unstable();
            bucket.dedup_by(|right, left| {
                left.column == right.column && left.side == right.side && left.value == right.value
            });
        }
    }

    /// Iterative Tarjan SCC over binary literals identifying forced variables and equivalences.
    pub(crate) fn analyze(
        &self,
        can_substitute: impl Fn(u32) -> bool,
        cancel: Option<&AtomicBool>,
    ) -> Option<SccAnalysis> {
        let n = self.edges.len();
        let mut index_counter = 0_u32;
        let mut indices: Vec<Option<u32>> = vec![None; n];
        let mut lowlink: Vec<u32> = vec![0; n];
        let mut on_stack = vec![StackMark::Off; n];
        let mut tarjan_stack: Vec<usize> = Vec::new();
        let mut call_stack: Vec<TarjanFrame> = Vec::new();
        let mut comp_id: Vec<Option<u32>> = vec![None; n];
        let mut components: Vec<Vec<usize>> = Vec::new();

        for start in 0..n {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return None;
            }
            if indices.get(start).copied().flatten().is_some() {
                continue;
            }
            if self.edges.get(start).is_none_or(Vec::is_empty) {
                continue;
            }
            if let Some(slot) = indices.get_mut(start) {
                *slot = Some(index_counter);
            }
            if let Some(low) = lowlink.get_mut(start) {
                *low = index_counter;
            }
            index_counter = index_counter.saturating_add(1);
            if let Some(flag) = on_stack.get_mut(start) {
                *flag = StackMark::On;
            }
            tarjan_stack.push(start);
            call_stack.push(TarjanFrame {
                node: start,
                edge_pos: 0,
            });

            while let Some(frame) = call_stack.last_mut() {
                let u = frame.node;
                let e_pos = frame.edge_pos;
                let next_neighbor = self
                    .edges
                    .get(u)
                    .and_then(|list| list.get(e_pos))
                    .and_then(|&(lit, _)| lit.index());
                if let Some(w) = next_neighbor {
                    frame.edge_pos = e_pos.saturating_add(1);
                    if w >= n {
                        continue;
                    }
                    if indices.get(w).copied().flatten().is_none() {
                        if let Some(slot) = indices.get_mut(w) {
                            *slot = Some(index_counter);
                        }
                        if let Some(low) = lowlink.get_mut(w) {
                            *low = index_counter;
                        }
                        index_counter = index_counter.saturating_add(1);
                        if let Some(flag) = on_stack.get_mut(w) {
                            *flag = StackMark::On;
                        }
                        tarjan_stack.push(w);
                        call_stack.push(TarjanFrame {
                            node: w,
                            edge_pos: 0,
                        });
                    } else if on_stack.get(w).copied() == Some(StackMark::On) {
                        let w_idx = indices.get(w).copied().flatten().unwrap_or(u32::MAX);
                        if let Some(u_low) = lowlink.get_mut(u) {
                            *u_low = (*u_low).min(w_idx);
                        }
                    }
                } else {
                    let u_low = lowlink.get(u).copied().unwrap_or(u32::MAX);
                    let u_idx = indices.get(u).copied().flatten().unwrap_or(u32::MAX);
                    if u_low == u_idx {
                        let cid = u32::try_from(components.len()).unwrap_or(u32::MAX);
                        let mut comp = Vec::new();
                        while let Some(node) = tarjan_stack.pop() {
                            if let Some(flag) = on_stack.get_mut(node) {
                                *flag = StackMark::Off;
                            }
                            if let Some(cid_slot) = comp_id.get_mut(node) {
                                *cid_slot = Some(cid);
                            }
                            comp.push(node);
                            if node == u {
                                break;
                            }
                        }
                        components.push(comp);
                    }
                    call_stack.pop();
                    if let Some(parent) = call_stack.last()
                        && let Some(p_low) = lowlink.get_mut(parent.node)
                    {
                        *p_low = (*p_low).min(u_low);
                    }
                }
            }
        }

        let mut analysis = SccAnalysis::default();
        let mut forced_map: BTreeMap<u32, clique::Polarity> = BTreeMap::new();
        for comp in &components {
            if comp.len() < 2 {
                continue;
            }
            let members: Vec<SccMember> = comp
                .iter()
                .filter_map(|&raw| {
                    let raw_u32 = u32::try_from(raw).ok()?;
                    let lit = clique::Literal::from_raw(raw_u32);
                    Some(SccMember {
                        lit,
                        role: if can_substitute(lit.column()) {
                            SubstitutionRole::Substitutable
                        } else {
                            SubstitutionRole::KeptAnchor
                        },
                    })
                })
                .collect();
            let mut by_col: BTreeMap<u32, clique::Polarity> = BTreeMap::new();
            let mut conflict_in_scc = None;
            for member in &members {
                if let Some(prev) = by_col.get(&member.lit.column())
                    && *prev != member.lit.polarity()
                {
                    conflict_in_scc = Some(member.lit.column());
                    break;
                }
                by_col.insert(member.lit.column(), member.lit.polarity());
            }
            if let Some(col) = conflict_in_scc {
                analysis.conflict_col = Some(col);
                return Some(analysis);
            }
            // Pick canonical survivor (smallest KeptAnchor or smallest column id).
            let Some(rep) = members
                .iter()
                .min_by_key(|m| (m.role, m.lit.column()))
                .copied()
            else {
                continue;
            };
            for member in members {
                if member.role != SubstitutionRole::Substitutable
                    || member.lit.column() == rep.lit.column()
                {
                    continue;
                }
                let relation_pol = if member.lit.polarity() == rep.lit.polarity() {
                    clique::Polarity::Positive
                } else {
                    clique::Polarity::Negated
                };
                analysis.equivalences.push(BinaryEquivalence {
                    column: member.lit.column(),
                    representative: rep.lit.column(),
                    polarity: relation_pol,
                });
            }
        }
        // Check bounded transitive self-contradiction `lit ->* ~lit` (means `~lit` is forced).
        const MAX_TRANSITIVE_STEPS: usize = 250_000;
        let num_cols = n / 2;
        let mut reach_stamp = vec![0_u32; n];
        let mut reach_stack: Vec<usize> = Vec::new();
        let mut stamp_id = 0_u32;
        let mut total_steps = 0_usize;
        for col_idx in 0..num_cols {
            if total_steps >= MAX_TRANSITIVE_STEPS
                || scheduler::PresolveScheduler::flag_cancelled(cancel)
            {
                break;
            }
            let Ok(col_u32) = u32::try_from(col_idx) else {
                break;
            };
            let (Some(pos_lit), Some(neg_lit)) = (
                clique::Literal::new(col_u32, clique::Polarity::Positive),
                clique::Literal::new(col_u32, clique::Polarity::Negated),
            ) else {
                continue;
            };
            let pos_reaches_neg = if pos_lit
                .index()
                .is_some_and(|i| self.edges.get(i).is_some_and(|e| !e.is_empty()))
            {
                stamp_id = stamp_id.wrapping_add(1);
                if stamp_id == 0 {
                    reach_stamp.fill(0);
                    stamp_id = 1;
                }
                self.reaches_stamped(
                    pos_lit,
                    neg_lit,
                    &mut reach_stamp,
                    &mut reach_stack,
                    stamp_id,
                    &mut total_steps,
                )
            } else {
                false
            };
            let neg_reaches_pos = if neg_lit
                .index()
                .is_some_and(|i| self.edges.get(i).is_some_and(|e| !e.is_empty()))
            {
                stamp_id = stamp_id.wrapping_add(1);
                if stamp_id == 0 {
                    reach_stamp.fill(0);
                    stamp_id = 1;
                }
                self.reaches_stamped(
                    neg_lit,
                    pos_lit,
                    &mut reach_stamp,
                    &mut reach_stack,
                    stamp_id,
                    &mut total_steps,
                )
            } else {
                false
            };
            if pos_reaches_neg && neg_reaches_pos {
                analysis.conflict_col = Some(col_u32);
                return Some(analysis);
            }
            if pos_reaches_neg {
                forced_map.insert(col_u32, clique::Polarity::Negated);
            } else if neg_reaches_pos {
                forced_map.insert(col_u32, clique::Polarity::Positive);
            }
        }
        analysis.forced = forced_map.into_iter().collect();
        analysis.equivalences.sort_unstable_by_key(|e| e.column);
        analysis.equivalences.dedup_by_key(|e| e.column);

        Some(analysis)
    }

    fn reaches_stamped(
        &self,
        start: clique::Literal,
        target: clique::Literal,
        reach_stamp: &mut [u32],
        stack: &mut Vec<usize>,
        stamp: u32,
        total_steps: &mut usize,
    ) -> bool {
        const MAX_PER_SOURCE_STEPS: usize = 4_096;
        let Some(start_idx) = start.index() else {
            return false;
        };
        let Some(target_idx) = target.index() else {
            return false;
        };
        if self.edges.get(start_idx).is_none_or(Vec::is_empty) {
            return false;
        }
        stack.clear();
        stack.push(start_idx);
        let mut local_steps = 0_usize;
        while let Some(u) = stack.pop() {
            if u == target_idx {
                return true;
            }
            if local_steps >= MAX_PER_SOURCE_STEPS {
                break;
            }
            if reach_stamp.get(u).copied().unwrap_or(stamp) == stamp {
                continue;
            }
            if let Some(slot) = reach_stamp.get_mut(u) {
                *slot = stamp;
            }
            local_steps = local_steps.saturating_add(1);
            *total_steps = total_steps.saturating_add(1);
            if let Some(neighbors) = self.edges.get(u) {
                for &(lit, _) in neighbors {
                    if let Some(v) = lit.index()
                        && reach_stamp.get(v).copied().unwrap_or(stamp) != stamp
                    {
                        stack.push(v);
                    }
                }
            }
        }

        false
    }

    fn extract_two_var_row(
        &mut self,
        slice: clique::RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) {
        let [(c0, a0), (c1, a1)] = slice.terms else {
            return;
        };
        let (Some(i0), Some(i1)) = (usize::try_from(*c0).ok(), usize::try_from(*c1).ok()) else {
            return;
        };
        let u0 = strengthen::RowMath::is_unit_span_integer(
            i0,
            columns.boxes,
            columns.opens,
            columns.kinds,
        );
        let u1 = strengthen::RowMath::is_unit_span_integer(
            i1,
            columns.boxes,
            columns.opens,
            columns.kinds,
        );
        if u0 && u1 {
            let (Some(b0), Some(b1), Some(&k1)) = (
                columns.boxes.get(i0),
                columns.boxes.get(i1),
                columns.kinds.get(i1),
            ) else {
                return;
            };
            for v0 in [b0.lower(), b0.upper()] {
                let Some(pol0) = clique::unit_polarity(columns, *c0, v0) else {
                    continue;
                };
                let Some(lit0) = clique::Literal::new(*c0, pol0) else {
                    continue;
                };
                let t0 = i128::from(*a0).saturating_mul(i128::from(v0));
                let lo_val = slice.lower.and_then(|l| l.checked_sub(t0)).and_then(|rem| {
                    let a = i128::from(*a1);
                    if a > 0 {
                        implied::Quotient::up(rem, a, k1)
                    } else {
                        None
                    }
                });
                let hi_val = slice.upper.and_then(|u| u.checked_sub(t0)).and_then(|rem| {
                    let a = i128::from(*a1);
                    if a > 0 {
                        implied::Quotient::down(rem, a, k1)
                    } else {
                        None
                    }
                });
                if let Some(lo) = lo_val
                    && lo > i128::from(b1.lower())
                    && lo >= i128::from(b1.upper())
                    && let Some(pol1) = clique::unit_polarity(columns, *c1, b1.upper())
                    && let Some(lit1) = clique::Literal::new(*c1, pol1)
                {
                    self.add_implication(lit0, lit1, Witness::Row(slice.id));
                }
                if let Some(hi) = hi_val
                    && hi < i128::from(b1.upper())
                    && hi <= i128::from(b1.lower())
                    && let Some(pol1) = clique::unit_polarity(columns, *c1, b1.lower())
                    && let Some(lit1) = clique::Literal::new(*c1, pol1)
                {
                    self.add_implication(lit0, lit1, Witness::Row(slice.id));
                }
                // Check negative coefficient `a1 < 0`.
                if *a1 < 0 {
                    let a = i128::from(*a1);
                    let rev_hi = slice
                        .lower
                        .and_then(|l| l.checked_sub(t0))
                        .and_then(|rem| implied::Quotient::down(rem, a, k1));
                    let rev_lo = slice
                        .upper
                        .and_then(|u| u.checked_sub(t0))
                        .and_then(|rem| implied::Quotient::up(rem, a, k1));
                    if let Some(lo) = rev_lo
                        && lo > i128::from(b1.lower())
                        && lo >= i128::from(b1.upper())
                        && let Some(pol1) = clique::unit_polarity(columns, *c1, b1.upper())
                        && let Some(lit1) = clique::Literal::new(*c1, pol1)
                    {
                        self.add_implication(lit0, lit1, Witness::Row(slice.id));
                    }
                    if let Some(hi) = rev_hi
                        && hi < i128::from(b1.upper())
                        && hi <= i128::from(b1.lower())
                        && let Some(pol1) = clique::unit_polarity(columns, *c1, b1.lower())
                        && let Some(lit1) = clique::Literal::new(*c1, pol1)
                    {
                        self.add_implication(lit0, lit1, Witness::Row(slice.id));
                    }
                }
            }
            return;
        }
        self.extract_vub_row(slice, columns);
    }

    fn extract_vub_row(
        &mut self,
        slice: clique::RowSlice<'_>,
        columns: working_row::ColumnView<'_>,
    ) {
        if slice.terms.len() != 2 {
            return;
        }
        let [(c0, a0), (c1, a1)] = slice.terms else {
            return;
        };
        let (Some(i0), Some(i1)) = (usize::try_from(*c0).ok(), usize::try_from(*c1).ok()) else {
            return;
        };
        let u0 = strengthen::RowMath::is_unit_span_integer(
            i0,
            columns.boxes,
            columns.opens,
            columns.kinds,
        );
        let u1 = strengthen::RowMath::is_unit_span_integer(
            i1,
            columns.boxes,
            columns.opens,
            columns.kinds,
        );
        if u0 == u1 {
            return;
        }
        let ((bin_col, bin_a, bin_idx), (gen_col, gen_a, gen_idx)) = if u0 {
            ((*c0, *a0, i0), (*c1, *a1, i1))
        } else {
            ((*c1, *a1, i1), (*c0, *a0, i0))
        };
        let (Some(&_bin_b), Some(&gen_b), Some(&gen_open), Some(&gen_kind)) = (
            columns.boxes.get(bin_idx),
            columns.boxes.get(gen_idx),
            columns.opens.get(gen_idx),
            columns.kinds.get(gen_idx),
        ) else {
            return;
        };
        for pol in [clique::Polarity::Negated, clique::Polarity::Positive] {
            let Some(lit) = clique::Literal::new(bin_col, pol) else {
                continue;
            };
            let Some(val) = clique::unit_literal_value(columns, lit) else {
                continue;
            };
            let Some(shift) = i128::from(bin_a).checked_mul(i128::from(val)) else {
                continue;
            };
            let lo_side = slice.lower.and_then(|l| l.checked_sub(shift));
            let hi_side = slice.upper.and_then(|u| u.checked_sub(shift));
            let ded = implied::Implied::from_rest(
                (Some(0), Some(0)),
                (lo_side, hi_side),
                gen_a,
                gen_kind,
            );
            for item in ded.into_iter().flatten() {
                let (side, bound_val) = item;
                let Ok(v) = i64::try_from(bound_val) else {
                    continue;
                };
                let strictly_tighter = match side {
                    domain::Side::Lower => gen_open.is_lower_open() || v > gen_b.lower(),
                    domain::Side::Upper => gen_open.is_upper_open() || v < gen_b.upper(),
                };
                if strictly_tighter && domain::Bounds::admits(bound_val) {
                    self.add_implied_bound(
                        lit,
                        ImpliedBound {
                            column: gen_col,
                            side,
                            value: v,
                            witness: Witness::Row(slice.id),
                        },
                    );
                }
            }
        }
    }
}
