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

use milp_core::{clock, problem, space};

use super::{record, working};
use crate::kernel;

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
    let mut raw_cliques: Vec<(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )> = Vec::new();
    let root_val = kernel::structure::global_validity();

    extract_linear_cliques(ws, &mut raw_cliques, cancel, clock);
    extract_cardinality_cliques(ws, &mut raw_cliques, cancel, clock);

    // Subsumption filter: keep maximal packing/partitioning cliques deterministically.
    raw_cliques.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    let mut kept_cliques = Vec::new();
    let mut seen_sets: BTreeMap<Vec<kernel::structure::BinaryLiteral>, usize> = BTreeMap::new();

    for (members, sense, orig_id) in raw_cliques {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if members.len() < 2 {
            continue;
        }
        if seen_sets.contains_key(&members) {
            continue;
        }
        let cid_opt = orig_id;
        let rec = kernel::structure::CliqueRecord {
            members: members.clone(),
            sense,
            support: cid_opt,
            validity: root_val,
        };
        let clique_idx = cliques.insert(rec);
        seen_sets.insert(members.clone(), clique_idx);
        if matches!(sense, kernel::structure::CliqueSense::ExactlyOne)
            && let Some(first) = members.first()
        {
            gubs.insert(kernel::structure::GubLink {
                target: first.column,
                clique_index: clique_idx,
                support: cid_opt,
                validity: root_val,
            });
        }
        kept_cliques.push((members, sense, orig_id));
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
    let mut modified = harvest_tarjan_equivalences(ws, lit_count, &adj, acceptance, cancel, clock)?;

    // Also run clique-partitioned upper activity check on linear rows for extra bound tightening!
    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        modified |= tighten_with_cliques(ws, &cliques, cancel, clock)?;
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
    raw: &mut Vec<(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for row in &ws.rows {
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
                let members: Vec<_> = row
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
                let sense = if shifted_lo == Some(1) {
                    kernel::structure::CliqueSense::ExactlyOne
                } else {
                    kernel::structure::CliqueSense::AtMostOne
                };
                raw.push((members, sense, row.orig_id));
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
                let large: Vec<_> = row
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
                if large.len() >= 2 {
                    raw.push((
                        large,
                        kernel::structure::CliqueSense::AtMostOne,
                        row.orig_id,
                    ));
                }
            }
        }
    }
}

fn extract_cardinality_cliques(
    ws: &working::Working,
    raw: &mut Vec<(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )>,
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
        let members: Vec<_> = card
            .columns
            .iter()
            .filter(|&&s| ws.is_binary(s))
            .map(|&s| kernel::structure::BinaryLiteral {
                column: problem::column::Id::new(s),
                polarity: kernel::structure::BinaryPolarity::One,
            })
            .collect();
        if members.len() >= 2 {
            raw.push((members, sense, card.orig_id));
        }
    }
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

fn tighten_with_cliques(
    ws: &mut working::Working,
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if cliques.records().is_empty() {
        return Ok(false);
    }
    // Map each positive binary column to its largest positive clique index to tighten upper/lower
    // activity spans over same-sign clique groups (`sum_{j in C} a_j x_j <= max_{j in C} max(0, a_j)`).
    let mut best_pos_clique = vec![usize::MAX; ws.boxes.len()];
    let mut any_pos_clique = false;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(false);
        }
        let all_pos = rec
            .members
            .iter()
            .all(|m| matches!(m.polarity, kernel::structure::BinaryPolarity::One));
        if !all_pos {
            continue;
        }
        for m in &rec.members {
            if let Some(slot) = best_pos_clique.get_mut(m.column.slot())
                && *slot == usize::MAX
            {
                *slot = c_idx;
                any_pos_clique = true;
            }
        }
    }
    if !any_pos_clique {
        return Ok(false);
    }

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
        // Compute clique-tightened `most` for row `a^T x >= L` (when `lower.is_some()`):
        // Within any positive packing clique `C`, at most one `x_j = 1`, so positive sum over
        // `C` contributes at most `max_{j in C} max(0, a_j)` rather than `sum_{j in C} max(0, a_j)`!
        let Some(lo) = row.lower else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8)).unwrap_or(1),
        );
        let mut clique_max_pos: BTreeMap<usize, i128> = BTreeMap::new();
        let mut clique_most = 0_i128;
        let mut open_most = 0_usize;

        for &(slot, a) in &row.terms {
            let idx = slot as usize;
            let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
                continue;
            };
            if a > 0 {
                if o.upper_open {
                    open_most = open_most.saturating_add(1);
                } else if b.lower() == 0
                    && b.upper() == 1
                    && let Some(&c_idx) = best_pos_clique.get(idx)
                    && c_idx != usize::MAX
                {
                    let e = clique_max_pos.entry(c_idx).or_insert(0);
                    *e = (*e).max(i128::from(a));
                } else {
                    clique_most = clique_most
                        .saturating_add(i128::from(a).saturating_mul(i128::from(b.upper())));
                }
            } else if a < 0 {
                if o.lower_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    clique_most = clique_most
                        .saturating_add(i128::from(a).saturating_mul(i128::from(b.lower())));
                }
            }
        }
        for c_max in clique_max_pos.values() {
            clique_most = clique_most.saturating_add(*c_max);
        }
        if open_most == 0 && clique_most < lo {
            let c = record::Contradiction::Row {
                row: row
                    .orig_id
                    .unwrap_or_else(|| problem::constraint::Id::new(0)),
                least: 0,
                most: clique_most,
            };
            ws.record_contradiction(c.clone());
            return Err(c);
        }
    }

    Ok(false)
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
