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

pub(super) fn build_guard_graph_and_prios(
    km: &model::Model,
    st: &structure::Structure,
    scores: &rows::JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) -> GuardGraph {
    let ncols = km.num_cols();
    let cols = km.columns();
    let mut guard_edges = vec![Vec::new(); ncols];
    let mut base_prio = vec![0_u64; ncols];
    let mut scan_ops = 0_u64;

    for (c, spec) in cols.iter().enumerate() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        let deg = km
            .col_linear_entries(spec.id)
            .len()
            .saturating_add(km.literal_indicator_slots(spec.id).len().saturating_mul(2))
            .saturating_add(km.col_cardinality_slots(spec.id).len().saturating_mul(4));
        if let Some(p) = base_prio.get_mut(c) {
            *p = util::sat_u64(deg);
        }
    }

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let (lo_r, hi_r) = row.range.bounds();
        if lo_r.is_some_and(|l| l > 0) || matches!((lo_r, hi_r), (Some(l), Some(u)) if l == u) {
            let terms = km.linear_terms(r);
            let wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
                .unwrap_or(1);
            for term in terms {
                scan_ops = scan_ops.saturating_add(1);
                if let Some(p) = base_prio.get_mut(term.column.slot()) {
                    *p = p.saturating_add(wt);
                }
                if scan_ops >= 256 {
                    frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
        } else {
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 256 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
            }
        }
    }

    let lit_side_val = |pol: structure::BinaryPolarity| match pol {
        structure::BinaryPolarity::One => (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64),
        structure::BinaryPolarity::Zero => (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64),
    };
    // Most cliques are pairs, so the incident clique count sizes each edge list up front.
    for (list, spec) in guard_edges.iter_mut().zip(cols) {
        list.reserve_exact(st.cliques.cliques_of(spec.id).len());
    }
    for clq in st.cliques.records() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if clq.members.len() != 2 {
            continue;
        }
        let (Some(m0), Some(m1)) = (clq.members.first(), clq.members.get(1)) else {
            continue;
        };
        let (c0, c1) = (m0.column.slot(), m1.column.slot());
        if c0 == c1 || !scores.is_movable(c0) || !scores.is_movable(c1) {
            continue;
        }
        let (on0_s, on0_v, off0_s, off0_v) = lit_side_val(m0.polarity);
        let (on1_s, on1_v, off1_s, off1_v) = lit_side_val(m1.polarity);
        if let Some(list) = guard_edges.get_mut(c0) {
            list.push(rows::ImpliedGuardEdge {
                partner: c1,
                rule: rows::GuardRule::Implication {
                    trigger_side: on0_s,
                    trigger_val: on0_v,
                    implied_side: off1_s,
                    implied_val: off1_v,
                },
            });
            if clq.sense == structure::CliqueSense::ExactlyOne {
                list.push(rows::ImpliedGuardEdge {
                    partner: c1,
                    rule: rows::GuardRule::Implication {
                        trigger_side: off0_s,
                        trigger_val: off0_v,
                        implied_side: on1_s,
                        implied_val: on1_v,
                    },
                });
            }
        }
        if let Some(list) = guard_edges.get_mut(c1) {
            list.push(rows::ImpliedGuardEdge {
                partner: c0,
                rule: rows::GuardRule::Implication {
                    trigger_side: on1_s,
                    trigger_val: on1_v,
                    implied_side: off0_s,
                    implied_val: off0_v,
                },
            });
            if clq.sense == structure::CliqueSense::ExactlyOne {
                list.push(rows::ImpliedGuardEdge {
                    partner: c0,
                    rule: rows::GuardRule::Implication {
                        trigger_side: off1_s,
                        trigger_val: off1_v,
                        implied_side: on0_s,
                        implied_val: on0_v,
                    },
                });
            }
        }
    }

    for edge in st.implications.edges() {
        scan_ops = scan_ops.saturating_add(1);
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        let (c0, c1) = (edge.trigger.column.slot(), edge.implied.column.slot());
        if c0 == c1 || !scores.is_movable(c0) || !scores.is_movable(c1) {
            continue;
        }
        if let Some(list) = guard_edges.get_mut(c0) {
            list.push(rows::ImpliedGuardEdge {
                partner: c1,
                rule: rows::GuardRule::Implication {
                    trigger_side: edge.trigger.side,
                    trigger_val: edge.trigger.value,
                    implied_side: edge.implied.side,
                    implied_val: edge.implied.value,
                },
            });
        }
    }

    for spec in cols {
        if frame.is_expired() {
            break;
        }
        for vub in st.vubs.entries_of(spec.id) {
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let c_var = vub.variable.slot();
            let c_bin = vub.binary.slot();
            if c_var == c_bin || !scores.is_movable(c_var) || !scores.is_movable(c_bin) {
                continue;
            }
            if let Some(list) = guard_edges.get_mut(c_bin) {
                list.push(rows::ImpliedGuardEdge {
                    partner: c_var,
                    rule: rows::GuardRule::Vub {
                        factor: vub.factor,
                        offset: vub.offset,
                        partner_is_var: true,
                    },
                });
            }
            if let Some(list) = guard_edges.get_mut(c_var) {
                list.push(rows::ImpliedGuardEdge {
                    partner: c_bin,
                    rule: rows::GuardRule::Vub {
                        factor: vub.factor,
                        offset: vub.offset,
                        partner_is_var: false,
                    },
                });
            }
        }
    }

    for (i_slot, ind) in km.indicators().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let lit_c = ind.literal.slot();
        if !scores.is_movable(lit_c) {
            continue;
        }
        for term in km.indicator_terms(i_slot) {
            let p_c = term.column.slot();
            if p_c == lit_c || !scores.is_movable(p_c) {
                continue;
            }
            scan_ops = scan_ops.saturating_add(1);
            if scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            if let Some(list) = guard_edges.get_mut(p_c) {
                list.push(rows::ImpliedGuardEdge {
                    partner: lit_c,
                    rule: rows::GuardRule::IndicatorToggle,
                });
            }
            if let Some(list) = guard_edges.get_mut(lit_c) {
                list.push(rows::ImpliedGuardEdge {
                    partner: p_c,
                    rule: rows::GuardRule::IndicatorToggle,
                });
            }
        }
    }

    // A hub has two or more guard partners, one of them in a linear row of more than two terms.
    let mut in_long_row = vec![false; ncols];
    for (r, _) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(r);
        scan_ops = scan_ops.saturating_add(u64::try_from(terms.len().max(1)).unwrap_or(1));
        if terms.len() > 2 {
            for term in terms {
                if let Some(flag) = in_long_row.get_mut(term.column.slot()) {
                    *flag = true;
                }
            }
        }
        if scan_ops >= 256 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
        }
    }
    let mut col_struct_prio = base_prio.clone();
    let mut is_hub = vec![false; ncols];
    let mut guard_in: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    for (u, edges) in guard_edges.iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        scan_ops = scan_ops.saturating_add(u64::try_from(edges.len().max(1)).unwrap_or(1));
        let mut max_partner = 0_u64;
        let mut long_partner = false;
        for edge in edges {
            let x = edge.partner;
            max_partner = max_partner.max(base_prio.get(x).copied().unwrap_or(0));
            long_partner |= in_long_row.get(x).copied().unwrap_or(false);
            if let Some(list) = guard_in.get_mut(x)
                && list.last() != Some(&u)
            {
                list.push(u);
            }
        }
        if let Some(h) = is_hub.get_mut(u) {
            *h = edges.len() >= 2 && long_partner;
        }
        if let Some(p) = col_struct_prio.get_mut(u) {
            *p = p.saturating_add(max_partner);
        }
        if scan_ops >= 256 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
        }
    }

    for list in &mut guard_edges {
        if frame.is_expired() {
            break;
        }
        scan_ops = scan_ops.saturating_add(u64::try_from(list.len().max(1)).unwrap_or(1));
        if scan_ops >= 64 {
            frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
            scan_ops = 0;
            if frame.is_expired() {
                break;
            }
        }
        if list.len() > 1 {
            list.sort_unstable_by(|a, b| {
                let pa = col_struct_prio.get(a.partner).copied().unwrap_or(0);
                let pb = col_struct_prio.get(b.partner).copied().unwrap_or(0);
                pb.cmp(&pa).then_with(|| a.partner.cmp(&b.partner))
            });
        }
    }

    if scan_ops > 0 {
        frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
    }

    GuardGraph {
        edges: guard_edges,
        prio: col_struct_prio,
        reverse: guard_in,
        is_hub,
    }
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
