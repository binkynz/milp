//! Structural guard-graph construction and implied-partner target calculation.

use std::collections::BTreeSet;

use milp_core::{clock, domain, util};
use milp_model::kernel::{model, structure};

use super::rows;

/// Guard edges between movable columns, with structural column priorities.
pub(super) struct GuardGraph {
    pub(super) edges: Vec<Vec<rows::ImpliedGuardEdge>>,
    pub(super) prio: Vec<u64>,
    /// `reverse[x]` lists the columns with a guard edge to `x`.
    pub(super) reverse: Vec<Vec<usize>>,
    pub(super) is_hub: Vec<bool>,
}

impl GuardGraph {
    pub(super) fn empty(ncols: usize) -> Self {
        Self {
            edges: vec![Vec::new(); ncols],
            prio: vec![0; ncols],
            reverse: vec![Vec::new(); ncols],
            is_hub: vec![false; ncols],
        }
    }
}

/// Maximum number of unique budget-expired skeleton payloads retained per run for
/// deferred retry or sibling completion.
///
/// Once this cap is reached, additional unique expired hashes are still inserted into
/// [`RunMemo::deferred_int_hashes`] (preventing redundant inline retries within the
/// same run), while their coordinate payloads are dropped without evicting earlier
/// entries so memory stays bounded and promotion order remains prefix-deterministic.
pub(super) const MAX_DEFERRED_SKELETONS: usize = 32;

/// State shared by the passes of one walk run.
#[derive(Default)]
pub(super) struct RunMemo {
    /// Integer assignments definitively settled by completion (or proven infeasible).
    pub(super) tried_int_hashes: BTreeSet<u64>,
    /// All unique integer assignments whose inline completion expired or stopped undecided,
    /// including any discovered after [`MAX_DEFERRED_SKELETONS`] payloads were retained.
    pub(super) deferred_int_hashes: BTreeSet<u64>,
    /// First [`MAX_DEFERRED_SKELETONS`] unique budget-expired integer skeletons held for
    /// retry or deferred sibling completion as `(skel_hash, values)` in deterministic
    /// discovery order; later unique entries keep only their hash in `deferred_int_hashes`.
    pub(super) deferred_skeletons: Vec<(u64, Vec<i64>)>,
    /// Guard graphs by movable mask (integer columns, all columns), fixed for a run.
    pub(super) guards: [Option<GuardGraph>; 2],
}

/// Records `skel_hash` as deferred and retains up to [`MAX_DEFERRED_SKELETONS`] unique
/// skeleton payloads in deterministic discovery order.
///
/// Returns `true` only the first time `skel_hash` is recorded in `deferred_int_hashes`.
/// Past [`MAX_DEFERRED_SKELETONS`], new unique hashes are still tracked in
/// `deferred_int_hashes` while `vals` is dropped so earlier retained entries stay intact.
///
/// Takes the deferred fields separately so callers may keep `memo.guards` borrowed.
pub(super) fn record_deferred(
    deferred_int_hashes: &mut BTreeSet<u64>,
    deferred_skeletons: &mut Vec<(u64, Vec<i64>)>,
    skel_hash: u64,
    vals: Vec<i64>,
) -> bool {
    if !deferred_int_hashes.insert(skel_hash) {
        return false;
    }
    if deferred_skeletons.len() < MAX_DEFERRED_SKELETONS {
        deferred_skeletons.push((skel_hash, vals));
    }
    true
}

/// Literal of a clique member as `(side, value)` when it holds and when it does not.
const fn literal_sides(
    polarity: structure::BinaryPolarity,
) -> ((domain::Side, i64), (domain::Side, i64)) {
    match polarity {
        structure::BinaryPolarity::One => ((domain::Side::Lower, 1), (domain::Side::Upper, 0)),
        structure::BinaryPolarity::Zero => ((domain::Side::Upper, 0), (domain::Side::Lower, 1)),
    }
}

const fn implication(
    trigger: (domain::Side, i64),
    implied: (domain::Side, i64),
) -> rows::GuardRule {
    rows::GuardRule::Implication {
        trigger_side: trigger.0,
        trigger_val: trigger.1,
        implied_side: implied.0,
        implied_val: implied.1,
    }
}

/// Collects guard edges, charging the scan in batches that carry over from step to step.
struct GuardBuilder<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    scores: &'a rows::JumpScores,
    edges: Vec<Vec<rows::ImpliedGuardEdge>>,
    scan_ops: u64,
}

/// Scan batch of the per-edge steps.
const EDGE_BATCH: u64 = 64;
/// Scan batch of the per-row steps.
const ROW_BATCH: u64 = 256;

impl GuardBuilder<'_> {
    /// Counts `ops` and charges them once they fill `batch`; returns `true` when that spent the
    /// frame.
    fn scan(&mut self, ops: usize, batch: u64, frame: &mut clock::ClockFrame<'_>) -> bool {
        self.scan_ops = self.scan_ops.saturating_add(util::sat_u64(ops));
        if self.scan_ops < batch {
            return false;
        }
        frame.record(clock::CounterFamily::Scan, self.scan_ops.div_ceil(8));
        self.scan_ops = 0;

        frame.is_expired()
    }

    fn push(&mut self, from: usize, partner: usize, rule: rows::GuardRule) {
        if let Some(list) = self.edges.get_mut(from) {
            list.push(rows::ImpliedGuardEdge { partner, rule });
        }
    }

    /// Whether an edge between the two columns could move both.
    fn links(&self, a: usize, b: usize) -> bool {
        a != b && self.scores.is_movable(a) && self.scores.is_movable(b)
    }

    /// Column priorities from row counts, raised by the short covering and equality rows.
    fn base_priorities(&mut self, frame: &mut clock::ClockFrame<'_>) -> Vec<u64> {
        let km = self.km;
        let mut prio = vec![0_u64; km.num_cols()];
        for (p, spec) in prio.iter_mut().zip(km.columns()) {
            if self.scan(1, EDGE_BATCH, frame) {
                break;
            }
            let deg = km
                .col_linear_entries(spec.id)
                .len()
                .saturating_add(km.literal_indicator_slots(spec.id).len().saturating_mul(2))
                .saturating_add(km.col_cardinality_slots(spec.id).len().saturating_mul(4));
            *p = util::sat_u64(deg);
        }

        for (r, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let (lo_r, hi_r) = row.range.bounds();
            let covers =
                lo_r.is_some_and(|l| l > 0) || matches!((lo_r, hi_r), (Some(l), Some(u)) if l == u);
            if !covers {
                self.scan(1, ROW_BATCH, frame);
                continue;
            }
            let terms = km.linear_terms(r);
            let wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
                .unwrap_or(1);
            for term in terms {
                if let Some(p) = prio.get_mut(term.column.slot()) {
                    *p = p.saturating_add(wt);
                }
                if self.scan(1, ROW_BATCH, frame) {
                    break;
                }
            }
        }

        prio
    }

    fn add_clique_pairs(&mut self, frame: &mut clock::ClockFrame<'_>) {
        // Most cliques are pairs, so the incident clique count sizes each edge list up front.
        for (list, spec) in self.edges.iter_mut().zip(self.km.columns()) {
            list.reserve_exact(self.st.cliques.cliques_of(spec.id).len());
        }
        for clq in self.st.cliques.records() {
            if self.scan(1, EDGE_BATCH, frame) {
                break;
            }
            let [m0, m1] = clq.members.as_slice() else {
                continue;
            };
            let (c0, c1) = (m0.column.slot(), m1.column.slot());
            if !self.links(c0, c1) {
                continue;
            }
            let (on0, off0) = literal_sides(m0.polarity);
            let (on1, off1) = literal_sides(m1.polarity);
            let exactly_one = clq.sense == structure::CliqueSense::ExactlyOne;
            self.push(c0, c1, implication(on0, off1));
            if exactly_one {
                self.push(c0, c1, implication(off0, on1));
            }
            self.push(c1, c0, implication(on1, off0));
            if exactly_one {
                self.push(c1, c0, implication(off1, on0));
            }
        }
    }

    fn add_implications(&mut self, frame: &mut clock::ClockFrame<'_>) {
        for edge in self.st.implications.edges() {
            if self.scan(1, EDGE_BATCH, frame) {
                break;
            }
            let (c0, c1) = (edge.trigger.column.slot(), edge.implied.column.slot());
            if self.links(c0, c1) {
                let rule = implication(
                    (edge.trigger.side, edge.trigger.value),
                    (edge.implied.side, edge.implied.value),
                );
                self.push(c0, c1, rule);
            }
        }
    }

    fn add_variable_bounds(&mut self, frame: &mut clock::ClockFrame<'_>) {
        for spec in self.km.columns() {
            if frame.is_expired() {
                break;
            }
            for vub in self.st.vubs.entries_of(spec.id) {
                if self.scan(1, EDGE_BATCH, frame) {
                    break;
                }
                let (c_var, c_bin) = (vub.variable.slot(), vub.binary.slot());
                if !self.links(c_var, c_bin) {
                    continue;
                }
                let rule = |partner_is_var| rows::GuardRule::Vub {
                    factor: vub.factor,
                    offset: vub.offset,
                    partner_is_var,
                };
                self.push(c_bin, c_var, rule(true));
                self.push(c_var, c_bin, rule(false));
            }
        }
    }

    fn add_indicators(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let km = self.km;
        for (i_slot, ind) in km.indicators().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let lit_c = ind.literal.slot();
            if !self.scores.is_movable(lit_c) {
                continue;
            }
            for term in km.indicator_terms(i_slot) {
                let p_c = term.column.slot();
                if !self.links(p_c, lit_c) {
                    continue;
                }
                if self.scan(1, EDGE_BATCH, frame) {
                    break;
                }
                self.push(p_c, lit_c, rows::GuardRule::IndicatorToggle);
                self.push(lit_c, p_c, rows::GuardRule::IndicatorToggle);
            }
        }
    }

    /// Marks the columns of linear rows with more than two terms.
    fn long_row_columns(&mut self, frame: &mut clock::ClockFrame<'_>) -> Vec<bool> {
        let km = self.km;
        let mut in_long_row = vec![false; km.num_cols()];
        for r in 0..km.num_linear() {
            if frame.is_expired() {
                break;
            }
            let terms = km.linear_terms(r);
            if terms.len() > 2 {
                for term in terms {
                    if let Some(flag) = in_long_row.get_mut(term.column.slot()) {
                        *flag = true;
                    }
                }
            }
            self.scan(terms.len().max(1), ROW_BATCH, frame);
        }

        in_long_row
    }

    /// Reverses the edges, marks the hubs, and adds each column's best partner to its priority. A
    /// hub has two or more guard partners, one of them in a linear row of more than two terms.
    fn into_graph(mut self, frame: &mut clock::ClockFrame<'_>, base_prio: &[u64]) -> GuardGraph {
        let ncols = self.km.num_cols();
        let in_long_row = self.long_row_columns(frame);
        let mut prio = base_prio.to_vec();
        let mut is_hub = vec![false; ncols];
        let mut reverse: Vec<Vec<usize>> = vec![Vec::new(); ncols];
        let mut edges = std::mem::take(&mut self.edges);
        for (u, list) in edges.iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let mut max_partner = 0_u64;
            let mut long_partner = false;
            for edge in list {
                let x = edge.partner;
                max_partner = max_partner.max(base_prio.get(x).copied().unwrap_or(0));
                long_partner |= in_long_row.get(x).copied().unwrap_or(false);
                if let Some(sources) = reverse.get_mut(x)
                    && sources.last() != Some(&u)
                {
                    sources.push(u);
                }
            }
            if let Some(h) = is_hub.get_mut(u) {
                *h = list.len() >= 2 && long_partner;
            }
            if let Some(p) = prio.get_mut(u) {
                *p = p.saturating_add(max_partner);
            }
            self.scan(list.len().max(1), ROW_BATCH, frame);
        }

        for list in &mut edges {
            if frame.is_expired() || self.scan(list.len().max(1), EDGE_BATCH, frame) {
                break;
            }
            if list.len() > 1 {
                list.sort_unstable_by(|a, b| {
                    let pa = prio.get(a.partner).copied().unwrap_or(0);
                    let pb = prio.get(b.partner).copied().unwrap_or(0);
                    pb.cmp(&pa).then_with(|| a.partner.cmp(&b.partner))
                });
            }
        }
        if self.scan_ops > 0 {
            frame.record(clock::CounterFamily::Scan, self.scan_ops.div_ceil(8).max(1));
        }

        GuardGraph {
            edges,
            prio,
            reverse,
            is_hub,
        }
    }
}

pub(super) fn build_guard_graph_and_prios(
    km: &model::Model,
    st: &structure::Structure,
    scores: &rows::JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> GuardGraph {
    let mut builder = GuardBuilder {
        km,
        st,
        scores,
        edges: vec![Vec::new(); km.num_cols()],
        scan_ops: 0,
    };
    let base_prio = builder.base_priorities(frame);
    builder.add_clique_pairs(frame);
    builder.add_implications(frame);
    builder.add_variable_bounds(frame);
    builder.add_indicators(frame);

    builder.into_graph(frame, &base_prio)
}

pub(super) fn implied_partner_target(
    edge: rows::ImpliedGuardEdge,
    (_col_a, new_a): (usize, i64),
    (old_b, lo_b, hi_b): (i64, i64, i64),
) -> Option<i64> {
    match edge.rule {
        rows::GuardRule::IndicatorToggle => {
            (hi_b.saturating_sub(lo_b) == 1).then_some(if old_b == lo_b { hi_b } else { lo_b })
        }
        rows::GuardRule::Implication {
            trigger_side,
            trigger_val,
            implied_side,
            implied_val,
        } => {
            let triggered = match trigger_side {
                domain::Side::Lower => new_a >= trigger_val,
                domain::Side::Upper => new_a <= trigger_val,
            };
            if !triggered {
                return None;
            }
            let cand_b = match implied_side {
                domain::Side::Lower if old_b < implied_val => implied_val.clamp(lo_b, hi_b),
                domain::Side::Upper if old_b > implied_val => implied_val.clamp(lo_b, hi_b),
                _ => return None,
            };
            (cand_b != old_b).then_some(cand_b)
        }
        rows::GuardRule::Vub {
            factor,
            offset,
            partner_is_var,
        } => {
            if partner_is_var {
                let limit = factor.checked_mul(i128::from(new_a))?.checked_add(offset)?;
                if i128::from(old_b) <= limit {
                    return None;
                }
                let cand_b = i64::try_from(limit).ok()?.clamp(lo_b, hi_b);
                (cand_b != old_b).then_some(cand_b)
            } else {
                let cur_rhs = factor.checked_mul(i128::from(old_b))?.checked_add(offset)?;
                if i128::from(new_a) <= cur_rhs {
                    return None;
                }
                if hi_b.saturating_sub(lo_b) != 1 {
                    return None;
                }
                let cand_b = if old_b == lo_b { hi_b } else { lo_b };
                let alt_rhs = factor
                    .checked_mul(i128::from(cand_b))?
                    .checked_add(offset)?;
                (i128::from(new_a) <= alt_rhs).then_some(cand_b)
            }
        }
    }
}
