//! Clique and GUB extraction, implication graph, Tarjan SCC collapse, and clique activity tightening.
//!
//! Extracts exact binary cliques across both linear constraints (set packing,
//! partitioning, and binary knapsack conflict pairs) and native [`working::WorkingCardinality`]
//! constraints (`rhs == 1`), deduplicates subsumed cliques, derives directed binary
//! implications, and contracts forced/equivalent binaries via Tarjan's strongly
//! connected components while retaining partial discoveries under work limits.
//!
//! # References
//!
//! - Robert Tarjan (1972). Depth-first search and linear graph algorithms.
//!   SIAM Journal on Computing 1(2):146-160.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{math, record, working};
use crate::kernel;

/// Candidate binary clique extracted before subsumption and table insertion.
struct RawClique {
    members: Vec<kernel::structure::BinaryLiteral>,
    sense: kernel::structure::CliqueSense,
    orig_id: Option<problem::constraint::Id>,
    linear_row_idx: Option<usize>,
    pure_at_most_one: bool,
}

/// Maximum clique width expanded into pairwise implications and Tarjan SCC edges.
/// Larger cliques stay exact inside [`kernel::structure::CliqueTable`] for linear-time propagation.
const CLIQUE_PAIRWISE_LIMIT: usize = 32;

/// Global cap on directed edges inserted into the temporary clique/Tarjan implication graph.
const DEFAULT_IMPLICATION_EDGE_LIMIT: usize = 250_000;

/// Extracted root structural tables plus binary equivalence collapse result.
pub struct CliqueAnalysis {
    /// Deduplicated binary cliques (`CliqueTable`).
    pub cliques: kernel::structure::CliqueTable,
    /// Generalized upper bound records.
    pub gubs: kernel::structure::GubTable,
    /// Directed binary implications (`lit -> implied`).
    pub implications: kernel::structure::ImplicationTable,
    /// Whether any column fixings or binary equivalences occurred in `Working`.
    pub modified: bool,
}

/// Runs clique/GUB detection, binary implication closure, Tarjan SCC equivalence
/// extraction, and clique-partitioned activity tightening without losing partial progress.
pub fn run(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<CliqueAnalysis, record::Contradiction> {
    let mut cliques = kernel::structure::CliqueTable::new();
    let mut gubs = kernel::structure::GubTable::new();
    let mut implications = kernel::structure::ImplicationTable::new();
    let mut raw_cliques: Vec<RawClique> = Vec::new();
    let root_val = kernel::structure::global_validity();

    extract_linear_cliques(ws, &mut raw_cliques, cancel, clock);
    extract_cardinality_cliques(ws, &mut raw_cliques, cancel, clock);

    // Subsumption filter: keep maximal packing/partitioning cliques deterministically,
    // breaking same-length ties in favor of `ExactlyOne` over `AtMostOne`.
    raw_cliques.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| {
                let a_eq = matches!(a.sense, kernel::structure::CliqueSense::ExactlyOne);
                let b_eq = matches!(b.sense, kernel::structure::CliqueSense::ExactlyOne);
                b_eq.cmp(&a_eq)
            })
            .then_with(|| a.members.cmp(&b.members))
    });
    let mut kept_cliques: Vec<(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )> = Vec::new();
    let mut lit_to_kept: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut subsumption_modified = false;
    let can_retire_rows = !matches!(acceptance, space::Acceptance::Refusing);

    for cand in raw_cliques {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if cand.members.len() < 2 {
            continue;
        }
        if let Some(subsuming_len) =
            find_subsuming_clique(&cand.members, &kept_cliques, &lit_to_kept, cancel, clock)
        {
            // Only retire pure `AtMostOne` linear rows (open lower bound, open guard):
            // a kept superset clique (`>=` length) already enforces every conflict inside it.
            if can_retire_rows
                && cand.pure_at_most_one
                && let Some(r_idx) = cand.linear_row_idx
                && let Some(row) = ws.rows.get_mut(r_idx)
                && row.live
                && matches!(row.guard, working::Guard::Open)
            {
                row.live = false;
                ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                if let Some(id) = row.orig_id {
                    ws.records.push(record::Record::RowRemoved { row: id });
                }
                subsumption_modified = true;
            }
            // Keep `ExactlyOne` cliques when only a strictly larger clique subsumes them
            // so `GubTable` and `== 1` implications retain the exact partition.
            if !matches!(cand.sense, kernel::structure::CliqueSense::ExactlyOne)
                || subsuming_len == cand.members.len()
            {
                continue;
            }
        }
        let cid_opt = cand.orig_id;
        let rec = kernel::structure::CliqueRecord {
            members: cand.members.clone(),
            sense: cand.sense,
            support: cid_opt,
            validity: root_val,
        };
        let clique_idx = cliques.insert(rec);
        for &m in &cand.members {
            lit_to_kept
                .entry(literal_node_id(m))
                .or_default()
                .push(kept_cliques.len());
        }
        if matches!(cand.sense, kernel::structure::CliqueSense::ExactlyOne)
            && let Some(first) = cand.members.first()
        {
            gubs.insert(kernel::structure::GubLink {
                target: first.column,
                clique_index: clique_idx,
                support: cid_opt,
                validity: root_val,
            });
        }
        kept_cliques.push((cand.members, cand.sense, cand.orig_id));
        ws.counts.cliques_extracted = ws.counts.cliques_extracted.saturating_add(1);
    }

    // Build directed binary implication graph (`lit -> target`) for small cliques, keeping
    // wide cliques in `CliqueTable` to avoid `O(|C|^2)` implication explosions.
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut adj_edge_count = 0_usize;
    let lit_count = ws.boxes.len().saturating_mul(2);
    for (members, sense, orig_id) in &kept_cliques {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || implications.edges().len() >= DEFAULT_IMPLICATION_EDGE_LIMIT
            || adj_edge_count >= DEFAULT_IMPLICATION_EDGE_LIMIT
        {
            break;
        }
        let deg = members.len();
        if deg > CLIQUE_PAIRWISE_LIMIT {
            clock.record(clock::CounterFamily::Detection, 1);
            continue;
        }
        for (i, &lit_a) in members.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel)
                || clock.is_frame_expired()
                || implications.edges().len() >= DEFAULT_IMPLICATION_EDGE_LIMIT
                || adj_edge_count >= DEFAULT_IMPLICATION_EDGE_LIMIT
            {
                break;
            }
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(deg.saturating_sub(1)).unwrap_or(u64::MAX),
            );
            let trig = literal_node_id(lit_a);
            let trig_neg = trig ^ 1;
            for (j, &lit_b) in members.iter().enumerate() {
                if i == j {
                    continue;
                }
                if implications.edges().len() >= DEFAULT_IMPLICATION_EDGE_LIMIT
                    || adj_edge_count >= DEFAULT_IMPLICATION_EDGE_LIMIT
                {
                    break;
                }
                let neg_b = literal_node_id(lit_b) ^ 1;
                adj.entry(trig).or_default().push(neg_b);
                adj_edge_count = adj_edge_count.saturating_add(1);
                let imp_target = negated_literal(lit_b);
                implications.insert(kernel::structure::ImplicationEdge {
                    trigger: kernel::trail::Literal::from_indicator(
                        lit_a.column,
                        match lit_a.polarity {
                            kernel::structure::BinaryPolarity::One => {
                                problem::constraint::ActiveOn::One
                            }
                            kernel::structure::BinaryPolarity::Zero => {
                                problem::constraint::ActiveOn::Zero
                            }
                        },
                    ),
                    implied: kernel::trail::Literal::from_indicator(
                        imp_target.column,
                        match imp_target.polarity {
                            kernel::structure::BinaryPolarity::One => {
                                problem::constraint::ActiveOn::One
                            }
                            kernel::structure::BinaryPolarity::Zero => {
                                problem::constraint::ActiveOn::Zero
                            }
                        },
                    ),
                    support: *orig_id,
                    validity: root_val,
                });

                if matches!(sense, kernel::structure::CliqueSense::ExactlyOne) && deg == 2 {
                    adj.entry(trig_neg)
                        .or_default()
                        .push(literal_node_id(lit_b));
                    adj_edge_count = adj_edge_count.saturating_add(1);
                }
            }
        }
    }

    // Native binary indicator unit implications: `(lit == active) => x_j == v` (or bound).
    for ind in &ws.indicators {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || adj_edge_count >= DEFAULT_IMPLICATION_EDGE_LIMIT
        {
            break;
        }
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        if ind.terms.len() == 1 {
            let Some(&(target, a)) = ind.terms.first() else {
                continue;
            };
            if ws.is_binary(target) && a != 0 {
                let trig = match ind.active_on {
                    problem::constraint::ActiveOn::One => ind.literal.saturating_mul(2),
                    problem::constraint::ActiveOn::Zero => ind.literal.saturating_mul(2) | 1,
                };
                if let (Some(lo), Some(hi)) = (ind.lower, ind.upper) {
                    let zero_ok = 0 >= lo && 0 <= hi;
                    let one_ok = i128::from(a) >= lo && i128::from(a) <= hi;
                    if zero_ok && !one_ok {
                        let dst = target.saturating_mul(2) | 1;
                        adj.entry(trig).or_default().push(dst);
                        adj_edge_count = adj_edge_count.saturating_add(1);
                    } else if one_ok && !zero_ok {
                        let dst = target.saturating_mul(2);
                        adj.entry(trig).or_default().push(dst);
                        adj_edge_count = adj_edge_count.saturating_add(1);
                    }
                }
            }
        }
    }

    for list in adj.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    // Run Tarjan SCC over `0..lit_count`: check `comp[x] == comp[!x]` (contradiction) and
    // contract equivalent literals `(target = source)` / `(target = 1 - source)` without losing
    // partial work discovered prior to any budget expiration!
    let mut modified = subsumption_modified
        | harvest_tarjan_equivalences(ws, lit_count, &adj, acceptance, cancel, clock)?;

    // Also run clique-partitioned activity check on linear rows for extra bound tightening!
    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        modified |= tighten_with_cliques(ws, &cliques, acceptance, cancel, clock)?;
    }

    Ok(CliqueAnalysis {
        cliques,
        gubs,
        implications,
        modified,
    })
}

fn extract_linear_cliques(
    ws: &working::Working,
    raw: &mut Vec<RawClique>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for (r_idx, row) in ws.rows.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live || row.terms.len() < 2 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8)).unwrap_or(1),
        );
        if row
            .terms
            .iter()
            .all(|&(s, a)| ws.is_binary(s) && a.unsigned_abs() == 1)
        {
            let neg_count = i128::try_from(row.terms.iter().filter(|&&(_, a)| a < 0).count())
                .unwrap_or(i128::MAX);
            let shifted_hi = row.upper.and_then(|u| u.checked_add(neg_count));
            let shifted_lo = row.lower.and_then(|l| l.checked_add(neg_count));
            if shifted_hi == Some(1) {
                let mut members: Vec<_> = row
                    .terms
                    .iter()
                    .map(|&(s, a)| kernel::structure::BinaryLiteral {
                        column: problem::column::Id::new(s),
                        polarity: if a > 0 {
                            kernel::structure::BinaryPolarity::One
                        } else {
                            kernel::structure::BinaryPolarity::Zero
                        },
                    })
                    .collect();
                members.sort_unstable();
                members.dedup();
                let sense = if shifted_lo == Some(1) {
                    kernel::structure::CliqueSense::ExactlyOne
                } else {
                    kernel::structure::CliqueSense::AtMostOne
                };
                let pure_at_most_one = row.lower.is_none()
                    && matches!(sense, kernel::structure::CliqueSense::AtMostOne);
                raw.push(RawClique {
                    members,
                    sense,
                    orig_id: row.orig_id,
                    linear_row_idx: Some(r_idx),
                    pure_at_most_one,
                });
            }
            continue;
        }

        if let Some(u) = row.upper
            && row.terms.iter().all(|&(s, _)| ws.is_binary(s))
        {
            let neg_sum: i128 = row
                .terms
                .iter()
                .filter(|&&(_, a)| a < 0)
                .map(|&(_, a)| i128::from(a).abs())
                .sum();
            let norm_rhs = u.saturating_add(neg_sum);
            if norm_rhs > 0 {
                let half_rhs = norm_rhs / 2;
                let mut large: Vec<_> = row
                    .terms
                    .iter()
                    .filter(|&&(_, a)| i128::from(a).abs() > half_rhs)
                    .map(|&(s, a)| kernel::structure::BinaryLiteral {
                        column: problem::column::Id::new(s),
                        polarity: if a > 0 {
                            kernel::structure::BinaryPolarity::One
                        } else {
                            kernel::structure::BinaryPolarity::Zero
                        },
                    })
                    .collect();
                large.sort_unstable();
                large.dedup();
                if large.len() >= 2 {
                    raw.push(RawClique {
                        members: large,
                        sense: kernel::structure::CliqueSense::AtMostOne,
                        orig_id: row.orig_id,
                        linear_row_idx: Some(r_idx),
                        pure_at_most_one: false,
                    });
                }
            }
        }
    }
}

fn extract_cardinality_cliques(
    ws: &working::Working,
    raw: &mut Vec<RawClique>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for card in &ws.cardinalities {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !card.live || card.columns.len() < 2 || card.rhs != 1 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(card.columns.len().div_ceil(8)).unwrap_or(1),
        );
        let sense = match card.sense {
            problem::constraint::CardinalitySense::AtMost => {
                kernel::structure::CliqueSense::AtMostOne
            }
            problem::constraint::CardinalitySense::Equal => {
                kernel::structure::CliqueSense::ExactlyOne
            }
            problem::constraint::CardinalitySense::AtLeast => continue,
        };
        let mut members: Vec<_> = card
            .columns
            .iter()
            .filter(|&&s| ws.is_binary(s))
            .map(|&s| kernel::structure::BinaryLiteral {
                column: problem::column::Id::new(s),
                polarity: kernel::structure::BinaryPolarity::One,
            })
            .collect();
        members.sort_unstable();
        members.dedup();
        if members.len() >= 2 {
            raw.push(RawClique {
                members,
                sense,
                orig_id: card.orig_id,
                linear_row_idx: None,
                pure_at_most_one: false,
            });
        }
    }
}

fn find_subsuming_clique(
    members: &[kernel::structure::BinaryLiteral],
    kept: &[(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )],
    lit_to_kept: &BTreeMap<u32, Vec<usize>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<usize> {
    let mut best_list: Option<&[usize]> = None;
    for &lit in members {
        let list = lit_to_kept.get(&literal_node_id(lit))?;
        if best_list.is_none_or(|cur| list.len() < cur.len()) {
            best_list = Some(list.as_slice());
        }
    }
    let candidates = best_list?;
    for &k_idx in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        let Some((sup, _, _)) = kept.get(k_idx) else {
            continue;
        };
        if sup.len() < members.len() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(members.len().div_ceil(8)).unwrap_or(1),
        );
        if is_sorted_subset(members, sup) {
            return Some(sup.len());
        }
    }

    None
}

fn is_sorted_subset(
    sub: &[kernel::structure::BinaryLiteral],
    sup: &[kernel::structure::BinaryLiteral],
) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let mut j = 0_usize;
    for item in sub {
        while let Some(s) = sup.get(j) {
            if s < item {
                j = j.saturating_add(1);
            } else {
                break;
            }
        }
        if sup.get(j) != Some(item) {
            return false;
        }
        j = j.saturating_add(1);
    }

    true
}

fn harvest_tarjan_equivalences(
    ws: &mut working::Working,
    lit_count: usize,
    adj: &BTreeMap<u32, Vec<u32>>,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if adj.is_empty() || lit_count < 2 {
        return Ok(false);
    }
    let mut index = vec![u32::MAX; lit_count];
    let mut lowlink = vec![u32::MAX; lit_count];
    let mut on_stack = vec![false; lit_count];
    let mut comp_of = vec![u32::MAX; lit_count];
    let mut stack = Vec::new();
    let mut cur_index = 0_u32;
    let mut num_comps = 0_u32;

    // Iterative Tarjan DFS over active nodes referenced in `adj` so deep graphs never overflow stack.
    let mut active_nodes: Vec<u32> = adj.keys().copied().collect();
    active_nodes.sort_unstable();

    struct Frame {
        node: u32,
        next_edge: usize,
    }
    let mut dfs_stack: Vec<Frame> = Vec::new();

    for start in active_nodes {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if index.get(start as usize).copied() != Some(u32::MAX) {
            continue;
        }
        if let Some(slot) = index.get_mut(start as usize) {
            *slot = cur_index;
        }
        if let Some(slot) = lowlink.get_mut(start as usize) {
            *slot = cur_index;
        }
        cur_index = cur_index.saturating_add(1);
        if let Some(slot) = on_stack.get_mut(start as usize) {
            *slot = true;
        }
        stack.push(start);
        dfs_stack.push(Frame {
            node: start,
            next_edge: 0,
        });

        while let Some(top) = dfs_stack.last_mut() {
            let u = top.node;
            let nbrs = adj.get(&u).map_or(&[][..], Vec::as_slice);
            if let Some(&v) = nbrs.get(top.next_edge) {
                top.next_edge = top.next_edge.saturating_add(1);
                let v_idx = v as usize;
                let v_discovery = index.get(v_idx).copied().unwrap_or(u32::MAX);
                if v_discovery == u32::MAX {
                    if let Some(slot) = index.get_mut(v_idx) {
                        *slot = cur_index;
                    }
                    if let Some(slot) = lowlink.get_mut(v_idx) {
                        *slot = cur_index;
                    }
                    cur_index = cur_index.saturating_add(1);
                    if let Some(slot) = on_stack.get_mut(v_idx) {
                        *slot = true;
                    }
                    stack.push(v);
                    dfs_stack.push(Frame {
                        node: v,
                        next_edge: 0,
                    });
                } else if on_stack.get(v_idx).copied().unwrap_or(false) {
                    let lo_u = lowlink.get(u as usize).copied().unwrap_or(u32::MAX);
                    if v_discovery < lo_u
                        && let Some(slot) = lowlink.get_mut(u as usize)
                    {
                        *slot = v_discovery;
                    }
                }
            } else {
                let u_idx = u as usize;
                let popped_node = u;
                dfs_stack.pop();
                let lo_u = lowlink.get(u_idx).copied().unwrap_or(u32::MAX);
                if let Some(parent) = dfs_stack.last() {
                    let p_idx = parent.node as usize;
                    let lo_p = lowlink.get(p_idx).copied().unwrap_or(u32::MAX);
                    if lo_u < lo_p
                        && let Some(slot) = lowlink.get_mut(p_idx)
                    {
                        *slot = lo_u;
                    }
                }
                if lo_u == index.get(u_idx).copied().unwrap_or(u32::MAX) {
                    let comp_id = num_comps;
                    num_comps = num_comps.saturating_add(1);
                    while let Some(w) = stack.pop() {
                        if let Some(slot) = on_stack.get_mut(w as usize) {
                            *slot = false;
                        }
                        if let Some(slot) = comp_of.get_mut(w as usize) {
                            *slot = comp_id;
                        }
                        if w == popped_node {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Check contradictions (`x` and `!x` in same SCC) and direct self-forcing (`x -> !x`).
    let mut progress = false;
    let num_cols = ws.boxes.len();
    for col in 0..num_cols {
        let pos = col.saturating_mul(2);
        let neg = pos | 1;
        let cp = comp_of.get(pos).copied().unwrap_or(u32::MAX);
        let cn = comp_of.get(neg).copied().unwrap_or(u32::MAX);
        if cp != u32::MAX && cp == cn {
            let col_u32 = u32::try_from(col).unwrap_or(u32::MAX);
            let c = record::Contradiction::Column {
                column: problem::column::Id::new(col_u32),
                row: None,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
        let Ok(pos_u32) = u32::try_from(pos) else {
            continue;
        };
        let Ok(neg_u32) = u32::try_from(neg) else {
            continue;
        };
        let Ok(col_u32) = u32::try_from(col) else {
            continue;
        };
        if adj.get(&pos_u32).is_some_and(|n| n.contains(&neg_u32)) {
            match ws.fix_column(col_u32, 0, record::Fixing::Implication, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col_u32),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        } else if adj.get(&neg_u32).is_some_and(|n| n.contains(&pos_u32)) {
            match ws.fix_column(col_u32, 1, record::Fixing::Implication, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col_u32),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(progress);
    }

    // Group literals sharing a finished SCC -> lowest slot positive literal becomes representative!
    let mut scc_groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (lit_idx, &cid) in comp_of.iter().enumerate() {
        if cid != u32::MAX
            && let Ok(lit_u32) = u32::try_from(lit_idx)
        {
            scc_groups.entry(cid).or_default().push(lit_u32);
        }
    }
    let mut substituted_cols = vec![false; num_cols];
    for group in scc_groups.into_values() {
        if group.len() < 2 {
            continue;
        }
        let Some(&rep_lit) = group.first() else {
            continue;
        };
        let rep_col = rep_lit / 2;
        if !ws.is_binary(rep_col) {
            continue;
        }
        for &other_lit in group.iter().skip(1) {
            let other_col = other_lit / 2;
            if other_col == rep_col
                || !ws.is_binary(other_col)
                || ws.col_guards.get(other_col as usize).copied() == Some(working::Guard::Protected)
                || substituted_cols
                    .get(other_col as usize)
                    .copied()
                    .unwrap_or(true)
            {
                continue;
            }
            if let Some(flag) = substituted_cols.get_mut(other_col as usize) {
                *flag = true;
            }
            // Same polarity (`other_lit % 2 == rep_lit % 2`) => `other - rep = 0`; else `other + rep = 1`.
            let same = (other_lit & 1) == (rep_lit & 1);
            let (rep_coeff, rhs_val) = if same {
                (-1_i64, 0_i128)
            } else {
                (1_i64, 1_i128)
            };
            let eq_row = working::WorkingRow {
                terms: if other_col < rep_col {
                    vec![(other_col, 1), (rep_col, rep_coeff)]
                } else {
                    vec![(rep_col, rep_coeff), (other_col, 1)]
                },
                lower: Some(rhs_val),
                upper: Some(rhs_val),
                live: true,
                guard: working::Guard::Open,
                origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                orig_id: None,
                shadow_of_indicator: None,
            };
            ws.push_linear_row(eq_row);
            ws.records.push(record::Record::BinaryEquivalent {
                target: problem::column::Id::new(other_col),
                source: problem::column::Id::new(rep_col),
                relation: if same {
                    record::Relation::Equal
                } else {
                    record::Relation::Complement
                },
            });
            progress = true;
        }
    }

    Ok(progress)
}

struct CliqueRowGroup {
    c_idx: usize,
    all_members_present: bool,
    const_offset: i128,
    min_contrib: i128,
    max_contrib: i128,
    terms: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
}

fn tighten_with_cliques(
    ws: &mut working::Working,
    cliques: &kernel::structure::CliqueTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if cliques.records().is_empty() {
        return Ok(false);
    }
    // Index each binary column to all cliques containing it (with its polarity in that clique).
    // `cliques` is ordered largest-first, so smaller `c_idx` breaks ties toward larger cliques.
    let mut col_cliques: Vec<Vec<(usize, kernel::structure::BinaryPolarity)>> =
        vec![Vec::new(); ws.boxes.len()];
    let mut any_indexed = false;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        for m in &rec.members {
            if let Some(entries) = col_cliques.get_mut(m.column.slot()) {
                entries.push((c_idx, m.polarity));
                any_indexed = true;
            }
        }
    }
    if !any_indexed {
        return Ok(false);
    }

    let mut progress = false;
    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(row) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row.live || row.terms.len() < 2 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8)).unwrap_or(1),
        );

        let Some(groups) = assign_row_clique_groups(ws, &row.terms, &col_cliques, cliques, clock)
        else {
            continue;
        };
        if groups.is_empty() {
            continue;
        }

        let mut term_group: Vec<Option<usize>> = vec![None; row.terms.len()];
        for (g_idx, grp) in groups.iter().enumerate() {
            for &(t_idx, _, _, _) in &grp.terms {
                if let Some(slot) = term_group.get_mut(t_idx) {
                    *slot = Some(g_idx);
                }
            }
        }

        let Some((clique_least, open_least, clique_most, open_most)) =
            compute_clique_row_span(ws, &row.terms, &term_group, &groups)
        else {
            continue;
        };

        // Check infeasibility on upper and lower row sides.
        if open_least == 0
            && let Some(hi) = row.upper
            && clique_least > hi
        {
            let c = record::Contradiction::Row {
                row: row
                    .orig_id
                    .unwrap_or_else(|| problem::constraint::Id::new(0)),
                least: clique_least,
                most: if open_most == 0 { clique_most } else { 0 },
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
        if open_most == 0
            && let Some(lo) = row.lower
            && clique_most < lo
        {
            let c = record::Contradiction::Row {
                row: row
                    .orig_id
                    .unwrap_or_else(|| problem::constraint::Id::new(0)),
                least: if open_least == 0 { clique_least } else { 0 },
                most: clique_most,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }

        // Tighten clique literals and non-clique integer columns using clique-tightened bounds.
        if apply_clique_group_fixings(
            ws,
            &row,
            &groups,
            clique_least,
            open_least,
            clique_most,
            open_most,
        )? {
            progress = true;
        }
        if apply_non_clique_implied_bounds(
            ws,
            &row,
            &term_group,
            clique_least,
            open_least,
            clique_most,
            open_most,
        )? {
            progress = true;
        }

        // Retire redundant open rows (or drop one redundant side) only when none of the
        // supporting cliques originated from this row itself.
        if row.orig_id.is_some()
            && matches!(row.guard, working::Guard::Open)
            && !matches!(acceptance, space::Acceptance::Refusing)
            && groups.iter().all(|g| {
                cliques
                    .records()
                    .get(g.c_idx)
                    .is_some_and(|rec| rec.support != row.orig_id)
            })
        {
            let upper_redundant = row
                .upper
                .is_none_or(|hi| open_most == 0 && clique_most <= hi);
            let lower_redundant = row
                .lower
                .is_none_or(|lo| open_least == 0 && clique_least >= lo);
            if upper_redundant && lower_redundant {
                if let Some(r_mut) = ws.rows.get_mut(r_idx)
                    && r_mut.live
                {
                    r_mut.live = false;
                    ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                    if let Some(id) = row.orig_id {
                        ws.records.push(record::Record::RowRemoved { row: id });
                    }
                    progress = true;
                }
            } else if upper_redundant && row.upper.is_some() {
                if let Some(r_mut) = ws.rows.get_mut(r_idx)
                    && r_mut.live
                {
                    r_mut.upper = None;
                    ws.mark_row_dirty(r_idx);
                    progress = true;
                }
            } else if lower_redundant
                && row.lower.is_some()
                && let Some(r_mut) = ws.rows.get_mut(r_idx)
                && r_mut.live
            {
                r_mut.lower = None;
                ws.mark_row_dirty(r_idx);
                progress = true;
            }
        }
    }

    Ok(progress)
}

fn assign_row_clique_groups(
    ws: &working::Working,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    clock: &mut clock::DetClock,
) -> Option<Vec<CliqueRowGroup>> {
    let mut hits: BTreeMap<usize, usize> = BTreeMap::new();
    for &(slot, a) in terms {
        if a == 0 || !ws.is_binary(slot) {
            continue;
        }
        let Some(entries) = col_cliques.get(slot as usize) else {
            continue;
        };
        if !entries.is_empty() {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(entries.len().div_ceil(8)).unwrap_or(1),
            );
        }
        for &(c_idx, _) in entries {
            let count = hits.entry(c_idx).or_insert(0);
            *count = count.saturating_add(1);
        }
    }
    let mut multi_cliques: Vec<(usize, usize)> =
        hits.into_iter().filter(|&(_, count)| count >= 2).collect();
    if multi_cliques.is_empty() {
        return Some(Vec::new());
    }
    // Larger hit count first; tie-break by smaller `c_idx` (larger clique).
    multi_cliques.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut term_assigned = vec![false; terms.len()];
    let mut groups: Vec<CliqueRowGroup> = Vec::new();
    for (c_idx, _) in multi_cliques {
        let Some(rec) = cliques.records().get(c_idx) else {
            continue;
        };
        let mut selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
        let mut const_offset = 0_i128;

        for (t_idx, &(slot, a)) in terms.iter().enumerate() {
            if term_assigned.get(t_idx).copied().unwrap_or(true) || a == 0 || !ws.is_binary(slot) {
                continue;
            }
            let Some(entries) = col_cliques.get(slot as usize) else {
                continue;
            };
            let Some(&(_, pol)) = entries.iter().find(|&&(ci, _)| ci == c_idx) else {
                continue;
            };
            let a_w = i128::from(a);
            let (offset, lit_w) = match pol {
                kernel::structure::BinaryPolarity::One => (0_i128, a_w),
                kernel::structure::BinaryPolarity::Zero => (a_w, a_w.checked_neg()?),
            };
            const_offset = const_offset.checked_add(offset)?;
            selected.push((t_idx, slot, pol, lit_w));
        }

        if selected.len() < 2 {
            continue;
        }
        for &(t_idx, _, _, _) in &selected {
            if let Some(flag) = term_assigned.get_mut(t_idx) {
                *flag = true;
            }
        }
        let all_members_present = selected.len() == rec.members.len()
            && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
        let mut min_lit = if all_members_present { i128::MAX } else { 0 };
        let mut max_lit = if all_members_present { i128::MIN } else { 0 };
        for &(_, _, _, w) in &selected {
            min_lit = min_lit.min(w);
            max_lit = max_lit.max(w);
        }
        let min_contrib = const_offset.checked_add(min_lit)?;
        let max_contrib = const_offset.checked_add(max_lit)?;
        groups.push(CliqueRowGroup {
            c_idx,
            all_members_present,
            const_offset,
            min_contrib,
            max_contrib,
            terms: selected,
        });
    }

    Some(groups)
}

fn compute_clique_row_span(
    ws: &working::Working,
    terms: &[(u32, i64)],
    term_group: &[Option<usize>],
    groups: &[CliqueRowGroup],
) -> Option<(i128, usize, i128, usize)> {
    let mut clique_least = 0_i128;
    let mut open_least = 0_usize;
    let mut clique_most = 0_i128;
    let mut open_most = 0_usize;

    for (t_idx, &(slot, a)) in terms.iter().enumerate() {
        if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
            continue;
        }
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        let a_w = i128::from(a);
        if a > 0 {
            if o.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        } else {
            if o.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.upper()))?;
                clique_least = clique_least.checked_add(term)?;
            }
            if o.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                let term = a_w.checked_mul(i128::from(b.lower()))?;
                clique_most = clique_most.checked_add(term)?;
            }
        }
    }

    for grp in groups {
        clique_least = clique_least.checked_add(grp.min_contrib)?;
        clique_most = clique_most.checked_add(grp.max_contrib)?;
    }

    Some((clique_least, open_least, clique_most, open_most))
}

fn apply_clique_group_fixings(
    ws: &mut working::Working,
    row: &working::WorkingRow,
    groups: &[CliqueRowGroup],
    clique_least: i128,
    open_least: usize,
    clique_most: i128,
    open_most: usize,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for grp in groups {
        let Some(rest_least) = clique_least.checked_sub(grp.min_contrib) else {
            continue;
        };
        let Some(rest_most) = clique_most.checked_sub(grp.max_contrib) else {
            continue;
        };
        for (pos, &(_, slot, pol, w)) in grp.terms.iter().enumerate() {
            // Check whether setting literal `L_j = 1` violates either row side.
            let mut forbid_one = false;
            if open_least == 0
                && let Some(hi) = row.upper
                && let Some(one_least) = rest_least
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(w))
                && one_least > hi
            {
                forbid_one = true;
            }
            if !forbid_one
                && open_most == 0
                && let Some(lo) = row.lower
                && let Some(one_most) = rest_most
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(w))
                && one_most < lo
            {
                forbid_one = true;
            }
            if forbid_one {
                let val = match pol {
                    kernel::structure::BinaryPolarity::One => 0,
                    kernel::structure::BinaryPolarity::Zero => 1,
                };
                if fix_clique_column(ws, slot, val, row.orig_id)? {
                    progress = true;
                }
                continue;
            }

            // Check whether setting literal `L_j = 0` violates either row side.
            let mut rem_min = if grp.all_members_present {
                i128::MAX
            } else {
                0
            };
            let mut rem_max = if grp.all_members_present {
                i128::MIN
            } else {
                0
            };
            for (other_pos, &(_, _, _, ow)) in grp.terms.iter().enumerate() {
                if other_pos != pos {
                    rem_min = rem_min.min(ow);
                    rem_max = rem_max.max(ow);
                }
            }
            let mut forbid_zero = false;
            if open_least == 0
                && let Some(hi) = row.upper
                && let Some(zero_least) = rest_least
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(rem_min))
                && zero_least > hi
            {
                forbid_zero = true;
            }
            if !forbid_zero
                && open_most == 0
                && let Some(lo) = row.lower
                && let Some(zero_most) = rest_most
                    .checked_add(grp.const_offset)
                    .and_then(|v| v.checked_add(rem_max))
                && zero_most < lo
            {
                forbid_zero = true;
            }
            if forbid_zero {
                let val = match pol {
                    kernel::structure::BinaryPolarity::One => 1,
                    kernel::structure::BinaryPolarity::Zero => 0,
                };
                if fix_clique_column(ws, slot, val, row.orig_id)? {
                    progress = true;
                }
            }
        }
    }

    Ok(progress)
}

fn apply_non_clique_implied_bounds(
    ws: &mut working::Working,
    row: &working::WorkingRow,
    term_group: &[Option<usize>],
    clique_least: i128,
    open_least: usize,
    clique_most: i128,
    open_most: usize,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for (t_idx, &(slot, a)) in row.terms.iter().enumerate() {
        if term_group.get(t_idx).copied().flatten().is_some() || a == 0 {
            continue;
        }
        let idx = slot as usize;
        if !ws
            .kinds
            .get(idx)
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
        {
            continue;
        }
        let (Some(b), Some(o)) = (ws.boxes.get(idx).copied(), ws.opens.get(idx).copied()) else {
            continue;
        };
        let coeff = i128::from(a);

        // Upper row side: a^T x <= U
        if let Some(u) = row.upper {
            if a > 0 && (open_least == 0 || (open_least == 1 && o.lower_open)) {
                let min_rest = if o.lower_open {
                    Some(clique_least)
                } else {
                    coeff
                        .checked_mul(i128::from(b.lower()))
                        .and_then(|c| clique_least.checked_sub(c))
                };
                if let Some(rest) = min_rest
                    && let Some(rem) = u.checked_sub(rest)
                    && let Some(raw_ub) = math::RowMath::floor_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(val))
                    && (o.upper_open || val < b.upper())
                    && tighten_clique_column(ws, slot, domain::Side::Upper, val, row.orig_id)?
                {
                    progress = true;
                }
            } else if a < 0 && (open_least == 0 || (open_least == 1 && o.upper_open)) {
                let min_rest = if o.upper_open {
                    Some(clique_least)
                } else {
                    coeff
                        .checked_mul(i128::from(b.upper()))
                        .and_then(|c| clique_least.checked_sub(c))
                };
                if let Some(rest) = min_rest
                    && let Some(rem) = u.checked_sub(rest)
                    && let Some(raw_lb) = math::RowMath::ceil_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(val))
                    && (o.lower_open || val > b.lower())
                    && tighten_clique_column(ws, slot, domain::Side::Lower, val, row.orig_id)?
                {
                    progress = true;
                }
            }
        }

        // Refresh box/open in case upper-side check tightened this column.
        let (Some(b2), Some(o2)) = (ws.boxes.get(idx).copied(), ws.opens.get(idx).copied()) else {
            continue;
        };
        if let Some(l) = row.lower {
            if a > 0 && (open_most == 0 || (open_most == 1 && o2.upper_open)) {
                let max_rest = if o2.upper_open {
                    Some(clique_most)
                } else {
                    coeff
                        .checked_mul(i128::from(b2.upper()))
                        .and_then(|c| clique_most.checked_sub(c))
                };
                if let Some(rest) = max_rest
                    && let Some(rem) = l.checked_sub(rest)
                    && let Some(raw_lb) = math::RowMath::ceil_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_lb)
                    && domain::Bounds::admits(i128::from(val))
                    && (o2.lower_open || val > b2.lower())
                    && tighten_clique_column(ws, slot, domain::Side::Lower, val, row.orig_id)?
                {
                    progress = true;
                }
            } else if a < 0 && (open_most == 0 || (open_most == 1 && o2.lower_open)) {
                let max_rest = if o2.lower_open {
                    Some(clique_most)
                } else {
                    coeff
                        .checked_mul(i128::from(b2.lower()))
                        .and_then(|c| clique_most.checked_sub(c))
                };
                if let Some(rest) = max_rest
                    && let Some(rem) = l.checked_sub(rest)
                    && let Some(raw_ub) = math::RowMath::floor_div(rem, coeff)
                    && let Ok(val) = i64::try_from(raw_ub)
                    && domain::Bounds::admits(i128::from(val))
                    && (o2.upper_open || val < b2.upper())
                    && tighten_clique_column(ws, slot, domain::Side::Upper, val, row.orig_id)?
                {
                    progress = true;
                }
            }
        }
    }

    Ok(progress)
}

fn fix_clique_column(
    ws: &mut working::Working,
    slot: u32,
    value: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    match ws.fix_column(slot, value, record::Fixing::Implication, witness) {
        working::BoundUpdate::Infeasible => {
            Err(ws
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: witness,
                }))
        }
        working::BoundUpdate::Updated => Ok(true),
        working::BoundUpdate::Unchanged => Ok(false),
    }
}

fn tighten_clique_column(
    ws: &mut working::Working,
    slot: u32,
    side: domain::Side,
    value: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    match ws.tighten_bound(slot, side, value, record::Fixing::Implication, witness) {
        working::BoundUpdate::Infeasible => {
            Err(ws
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(slot),
                    row: witness,
                }))
        }
        working::BoundUpdate::Updated => Ok(true),
        working::BoundUpdate::Unchanged => Ok(false),
    }
}

const fn literal_node_id(lit: kernel::structure::BinaryLiteral) -> u32 {
    let base = (lit.column.get()).saturating_mul(2);
    match lit.polarity {
        kernel::structure::BinaryPolarity::One => base,
        kernel::structure::BinaryPolarity::Zero => base | 1,
    }
}

const fn negated_literal(
    lit: kernel::structure::BinaryLiteral,
) -> kernel::structure::BinaryLiteral {
    kernel::structure::BinaryLiteral {
        column: lit.column,
        polarity: lit.polarity.negated(),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};

    use super::super::clique;
    use super::super::working;

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn proper_subset_at_most_one_row_is_subsumed_and_retired() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 1).unwrap();
        let x1 = b.add_integer(0, 1).unwrap();
        let x2 = b.add_integer(0, 1).unwrap();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            tag,
        )
        .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(1), tag)
            .unwrap();
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        assert!(analysis.modified);
        assert_eq!(analysis.cliques.records().len(), 1);
        assert_eq!(
            analysis.cliques.records().first().map(|r| r.members.len()),
            Some(3)
        );
        assert!(ws.rows.first().is_some_and(|r| r.live));
        assert!(ws.rows.get(1).is_some_and(|r| !r.live));
    }

    #[test]
    fn mixed_polarity_clique_tightens_both_clique_and_non_clique_columns() {
        // Mixed-polarity clique: x0 + (1 - x1) <= 1 (i.e. x0 - x1 <= 0).
        // Row: 5 x0 - 3 x1 + 4 x2 >= 5, with all binaries.
        // Without clique awareness, max(5 x0 - 3 x1) = 5 so x2 stays [0, 1].
        // With clique awareness, max(5 x0 - 3 x1) = 2 so 4 x2 >= 3 forces x2 = 1.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 1).unwrap();
        let x1 = b.add_integer(0, 1).unwrap();
        let x2 = b.add_integer(0, 1).unwrap();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear_domain(vec![(x0, 1), (x1, -1)], domain::Range::AtMost(0), tag)
            .unwrap();
        b.add_linear_domain(
            vec![(x0, 5), (x1, -3), (x2, 4)],
            domain::Range::AtLeast(5),
            tag,
        )
        .unwrap();
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(x2, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        assert!(analysis.modified);
        assert_eq!(
            ws.boxes.get(x2.slot()).copied(),
            Some(domain::Bounds::new(1, 1).unwrap())
        );

        // ExactlyOne clique: y0 + y1 == 1, row: -4 y0 + 8 y1 <= 4.
        // Naive least without y1 is -4 so y1 <= 1; with ExactlyOne, y1 = 1 forces y0 = 0
        // giving activity 8 > 4, so y1 must be fixed to 0.
        let mut b2 = problem::builder::Builder::new();
        let y0 = b2.add_integer(0, 1).unwrap();
        let y1 = b2.add_integer(0, 1).unwrap();
        b2.add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::Equal(1), tag)
            .unwrap();
        b2.add_linear_domain(vec![(y0, -4), (y1, 8)], domain::Range::AtMost(4), tag)
            .unwrap();
        b2.add_level(
            problem::objective::Sense::Minimize,
            vec![(y0, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob2 = b2.build().unwrap();

        let mut clk2 = test_clock();
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).unwrap();
        let analysis2 = clique::run(&mut ws2, space::Acceptance::Every, None, &mut clk2).unwrap();

        assert!(analysis2.modified);
        assert_eq!(
            ws2.boxes.get(y1.slot()).copied(),
            Some(domain::Bounds::new(0, 0).unwrap())
        );
    }
}
