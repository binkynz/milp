//! Clique and GUB extraction, implication graph, Tarjan SCC collapse, and clique activity tightening.
//!
//! Extracts exact binary cliques across both linear constraints (set packing,
//! partitioning, and binary knapsack conflict pairs) and native [`working::WorkingCardinality`]
//! constraints (`rhs == 1`), deduplicates subsumed cliques, derives directed binary
//! implications, and contracts forced/equivalent binaries via Tarjan's strongly
//! connected components while retaining partial discoveries under work limits.
//!
//! A knapsack row's conflict graph is a threshold graph, so its star cliques are also kept as one
//! family record; covering-clique lookups for GUB links answer from it positionally.
//!
//! # References
//!
//! - Robert Tarjan (1972). Depth-first search and linear graph algorithms.
//!   SIAM Journal on Computing 1(2):146-160.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Vašek Chvátal and Peter L. Hammer (1977). Aggregation of inequalities in integer
//!   programming. Annals of Discrete Mathematics 1:145-162.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, space};
use milp_model::kernel;

use super::{record, working};

mod bin_imps;
pub(super) mod coeff;
mod cover;
pub(crate) mod cover_index;
mod extract;
mod extract_cards;
mod fix;
pub(crate) mod scc;
#[cfg(test)]
mod tests;
mod tighten;

/// Candidate binary clique extracted before subsumption and table insertion.
struct RawClique {
    members: Vec<kernel::structure::BinaryLiteral>,
    sense: kernel::structure::CliqueSense,
    orig_id: Option<problem::constraint::Id>,
    linear_row_idx: Option<usize>,
    pure_at_most_one: bool,
    family: Option<cover::FamilyTag>,
}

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
    /// Covering-clique index over `cliques`.
    pub(crate) cover: cover_index::CoverIndex,
    /// Revisions at which `implications` was last fully harvested for SCC equivalences.
    pub(crate) scc_settled: Option<scc::SettledRevision>,
}

/// Extracts deduplicated cliques from `ws` without mutating `ws` or `cover`/`gubs`.
struct ExtractedCliques {
    cliques: kernel::structure::CliqueTable,
    gubs: kernel::structure::GubTable,
    cover: cover_index::CoverIndex,
    retired_rows: Vec<usize>,
}

fn extract_dedup_cliques(
    ws: &working::Working,
    can_retire_rows: bool,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> ExtractedCliques {
    let mut cliques = kernel::structure::CliqueTable::new();
    let mut gubs = kernel::structure::GubTable::new();
    let mut raw_cliques: Vec<RawClique> = Vec::new();
    let mut cover = cover_index::CoverIndex::default();
    let root_val = kernel::structure::global_validity();

    let mut star_budget = ws.form.rows.len().saturating_mul(4).max(32_768);
    extract::extract_linear_cliques(
        ws,
        &mut raw_cliques,
        &mut cover,
        &mut star_budget,
        cancel,
        clock,
    );
    extract_cards::extract_cardinality_cliques(ws, &mut raw_cliques, cancel, clock);
    if raw_cliques.is_empty()
        || clock::CancelToken::any_cancelled(cancel)
        || clock.is_frame_expired()
    {
        return ExtractedCliques {
            cliques,
            gubs,
            cover,
            retired_rows: Vec::new(),
        };
    }

    // Subsumption filter: keep maximal packing/partitioning cliques deterministically,
    // breaking same-length ties in favor of `ExactlyOne` over `AtMostOne`.
    // `find_subsuming_clique` relies on this non-increasing length order for early exit.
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
    let lit_count = ws.cols.boxes.len().saturating_mul(2);
    let mut lit_to_kept: Vec<Vec<usize>> = vec![Vec::new(); lit_count];
    let mut kept_masks: Vec<u64> = Vec::new();
    let mut retired_rows: Vec<usize> = Vec::new();

    for cand in raw_cliques {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if cand.members.len() < 2 {
            continue;
        }
        let cand_mask = extract_cards::literal_mask(&cand.members);
        if let Some(subsuming_len) = extract_cards::find_subsuming_clique(
            &cand.members,
            cand_mask,
            cliques.records(),
            &kept_masks,
            &lit_to_kept,
            cancel,
            clock,
        ) {
            if can_retire_rows
                && cand.pure_at_most_one
                && let Some(r_idx) = cand.linear_row_idx
            {
                retired_rows.push(r_idx);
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
        let sense = cand.sense;
        let family = cand.family;
        let first_col = cand.members.first().map(|m| m.column);
        let rec = kernel::structure::CliqueRecord {
            members: cand.members,
            sense,
            support: cid_opt,
            validity: root_val,
        };
        let clique_idx = cliques.insert(rec);
        let inserted = cliques.records().get(clique_idx);
        debug_assert!(
            inserted.is_some(),
            "inserted clique record must exist at returned index"
        );
        if let Some(inserted) = inserted {
            cover.register(clique_idx, &inserted.members, family);
            for &m in &inserted.members {
                let node_id = fix::literal_node_id(m) as usize;
                debug_assert!(
                    node_id < lit_to_kept.len(),
                    "clique literal node id must fit within lit_to_kept"
                );
                if let Some(list) = lit_to_kept.get_mut(node_id) {
                    debug_assert!(
                        list.last()
                            .and_then(|&prev_idx| cliques.records().get(prev_idx))
                            .is_none_or(|prev| prev.members.len() >= inserted.members.len()),
                        "lit_to_kept must stay ordered by non-increasing clique length"
                    );
                    list.push(clique_idx);
                }
            }
        }
        kept_masks.push(cand_mask);
        if matches!(sense, kernel::structure::CliqueSense::ExactlyOne)
            && let Some(target) = first_col
        {
            gubs.insert(kernel::structure::GubLink {
                target,
                clique_index: kernel::structure::CliqueId::new(clique_idx),
                support: cid_opt,
                validity: root_val,
            });
        }
    }

    ExtractedCliques {
        cliques,
        gubs,
        cover,
        retired_rows,
    }
}

/// Runs clique/GUB detection, binary implication closure, Tarjan SCC equivalence
/// extraction, and clique-partitioned activity tightening without losing partial progress.
pub(super) fn run(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<CliqueAnalysis, record::Contradiction> {
    let can_retire_rows = !matches!(acceptance, space::Acceptance::Refusing);
    let ExtractedCliques {
        cliques,
        gubs,
        mut cover,
        retired_rows,
    } = extract_dedup_cliques(ws, can_retire_rows, cancel, clock);
    let mut implications = kernel::structure::ImplicationTable::new();
    let root_val = kernel::structure::global_validity();
    let mut subsumption_modified = false;

    for r_idx in retired_rows {
        // Only retire pure `AtMostOne` linear rows (open lower bound, open guard, non-shadow):
        // a kept superset clique (`>=` length) already enforces every conflict inside it.
        if ws.form.rows.get(r_idx).is_some_and(|row| {
            row.live
                && matches!(row.guard, working::Guard::Open)
                && row.shadow_of_indicator.is_none()
        }) {
            let orig_id = ws.form.rows.get(r_idx).and_then(|row| row.orig_id);
            if ws.retire_row(r_idx) {
                ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.log.records.push(record::Record::RowRemoved { row: id });
                }
                subsumption_modified = true;
            }
        }
    }
    ws.log.counts.cliques_extracted = ws
        .log
        .counts
        .cliques_extracted
        .saturating_add(cliques.records().len());

    cover.seal(clock);

    // Build directed binary implication graph (`lit -> target`) with an O(|C|) prefix/suffix
    // gadget for cliques of size >= 3, avoiding O(|C|^2) pairwise edge expansion.
    let mut adj: Vec<(u32, u32)> = Vec::new();
    let mut seen_imps: BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)> = BTreeSet::new();
    let lit_count = ws.cols.boxes.len().saturating_mul(2);
    let mut next_aux_node = u32::try_from(lit_count).unwrap_or(u32::MAX);
    let mut adj_cap = 0_usize;
    let mut bin_cap = 0_usize;
    for rec in cliques.records() {
        let deg = rec.members.len();
        if deg == 2 {
            let edges = if matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne) {
                4_usize
            } else {
                2_usize
            };
            adj_cap = adj_cap.saturating_add(edges);
            bin_cap = bin_cap.saturating_add(edges);
        } else if deg >= 3 {
            adj_cap = adj_cap.saturating_add(deg.saturating_mul(6));
        }
    }
    adj.reserve(adj_cap);
    let mut bin_buf = bin_imps::BinImpBuffer::with_capacity(bin_cap);
    for rec in cliques.records() {
        let members = &rec.members;
        let sense = rec.sense;
        let orig_id = rec.support;
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let deg = members.len();
        if deg < 2 {
            continue;
        }
        if deg == 2 {
            let (Some(&lit_a), Some(&lit_b)) = (members.first(), members.get(1)) else {
                continue;
            };
            clock.record(clock::CounterFamily::Detection, 1);
            let trig_a = fix::literal_node_id(lit_a);
            let trig_b = fix::literal_node_id(lit_b);
            adj.push((trig_a, trig_b ^ 1));
            adj.push((trig_b, trig_a ^ 1));
            bin_buf.push(trig_a, trig_b ^ 1, orig_id);
            bin_buf.push(trig_b, trig_a ^ 1, orig_id);
            if matches!(sense, kernel::structure::CliqueSense::ExactlyOne) {
                adj.push((trig_a ^ 1, trig_b));
                adj.push((trig_b ^ 1, trig_a));
                bin_buf.push(trig_a ^ 1, trig_b, orig_id);
                bin_buf.push(trig_b ^ 1, trig_a, orig_id);
            }
            continue;
        }

        // O(|C|) prefix/suffix implication gadget for cliques of arbitrary width `deg >= 3`:
        // `p_i -> !l_i`, `p_i -> p_{i-1}`, `l_i -> p_{i-1}`, `s_i -> !l_i`, `s_i -> s_{i+1}`, `l_i -> s_{i+1}`.
        let Some(deg_u32) = u32::try_from(deg).ok() else {
            continue;
        };
        let Some(aux_end) = deg_u32
            .checked_mul(2)
            .and_then(|span| next_aux_node.checked_add(span))
        else {
            break;
        };
        let p_base = next_aux_node;
        let s_base = next_aux_node.saturating_add(deg_u32);
        next_aux_node = aux_end;
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(deg.div_ceil(4).max(1)).unwrap_or(1),
        );
        for (i, &lit_i) in members.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            let Ok(i_u32) = u32::try_from(i) else {
                break;
            };
            let node_i = fix::literal_node_id(lit_i);
            let neg_i = node_i ^ 1;
            let p_i = p_base.saturating_add(i_u32);
            let s_i = s_base.saturating_add(i_u32);
            adj.push((p_i, neg_i));
            adj.push((s_i, neg_i));
            if i_u32 > 0 {
                let p_prev = p_base.saturating_add(i_u32.saturating_sub(1));
                adj.push((p_i, p_prev));
                adj.push((node_i, p_prev));
            }
            if i_u32.saturating_add(1) < deg_u32 {
                let s_next = s_base.saturating_add(i_u32.saturating_add(1));
                adj.push((s_i, s_next));
                adj.push((node_i, s_next));
            }
        }
    }

    // 2-variable linear binary-binary and VUB/VLB implications for probing & Tarjan SCC.
    let mut extra_imps = kernel::structure::ImplicationTable::new();
    let mut imp_ctx = extract::LinearImplicationCtx {
        adj: &mut adj,
        implications: &mut extra_imps,
        seen_imps: &mut seen_imps,
        root_val,
    };
    extract::populate_two_var_linear_implications(ws, &mut imp_ctx, cancel, clock);

    // Native binary indicator unit implications: `(lit == active) => x_j bound/value`.
    for ind in &ws.form.indicators {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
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
            if a == 0 {
                continue;
            }
            let trig = match ind.active_on {
                problem::constraint::ActiveOn::One => ind.literal.saturating_mul(2),
                problem::constraint::ActiveOn::Zero => ind.literal.saturating_mul(2) | 1,
            };
            let trig_lit = kernel::trail::Literal::from_indicator(
                problem::column::Id::new(ind.literal),
                ind.active_on,
            );
            if ws.is_binary(target) {
                if let (Some(lo), Some(hi)) = (ind.lower, ind.upper) {
                    let zero_ok = 0 >= lo && 0 <= hi;
                    let one_ok = i128::from(a) >= lo && i128::from(a) <= hi;
                    if zero_ok && !one_ok {
                        let dst = target.saturating_mul(2) | 1;
                        adj.push((trig, dst));
                        adj.push((dst ^ 1, trig ^ 1));
                        cover_index::push_unique_implication(
                            &mut extra_imps,
                            &mut seen_imps,
                            kernel::structure::ImplicationEdge {
                                trigger: trig_lit,
                                implied: kernel::trail::Literal::upper(
                                    problem::column::Id::new(target),
                                    0,
                                ),
                                support: ind.orig_id,
                                validity: root_val,
                            },
                        );
                    } else if one_ok && !zero_ok {
                        let dst = target.saturating_mul(2);
                        adj.push((trig, dst));
                        adj.push((dst ^ 1, trig ^ 1));
                        cover_index::push_unique_implication(
                            &mut extra_imps,
                            &mut seen_imps,
                            kernel::structure::ImplicationEdge {
                                trigger: trig_lit,
                                implied: kernel::trail::Literal::lower(
                                    problem::column::Id::new(target),
                                    1,
                                ),
                                support: ind.orig_id,
                                validity: root_val,
                            },
                        );
                    }
                }
            } else {
                extract::record_scalar_bound_implications(
                    ws,
                    &mut extra_imps,
                    &mut seen_imps,
                    extract::ScalarBoundEdgeSpec {
                        trigger: trig_lit,
                        var: target,
                        a_var: a,
                        bounds: (ind.lower, ind.upper),
                        support: ind.orig_id,
                        validity: root_val,
                    },
                );
            }
        }
    }

    bin_buf.flush_with_extra(lit_count, &extra_imps, &mut implications);

    let graph = scc::ImplicationGraph::from_edges(adj);

    // Run Tarjan SCC over `0..lit_count`: check `comp[x] == comp[!x]` (contradiction) and
    // contract equivalent literals `(target = source)` / `(target = 1 - source)` without losing
    // partial work discovered prior to any budget expiration!
    let tarjan_modified =
        scc::harvest_tarjan_equivalences(ws, lit_count, &graph, acceptance, cancel, clock)?;
    let mut modified = subsumption_modified | tarjan_modified;
    // `adj` contains every binary edge of `implications` and its contrapositive, so this pass
    // also settles the table until probing adds edges or the model changes.
    let scc_settled =
        scc::SettledRevision::after_pass(ws, &implications, acceptance, cancel, clock);

    // Also run clique-partitioned activity check on linear rows for extra bound tightening!
    // If Tarjan modified columns/rows, defer clique coefficient tightening until the next
    // extraction so emitted `CoefficientTightened` records match replay-time cliques.
    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        modified |= tighten::tighten_with_cliques(
            ws,
            &cliques,
            acceptance,
            tarjan_modified,
            cancel,
            clock,
        )?;
    }

    Ok(CliqueAnalysis {
        cliques,
        gubs,
        implications,
        modified,
        cover,
        scc_settled,
    })
}

/// Harvests SCC equivalences over `analysis.implications`, or returns at once when neither the
/// table nor the model changed since the last finished pass.
pub(super) fn settle_scc(
    ws: &mut working::Working,
    analysis: &mut CliqueAnalysis,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let current = scc::SettledRevision::current(ws, &analysis.implications, acceptance);
    if analysis.scc_settled == Some(current) {
        return Ok(false);
    }
    let progressed =
        scc::harvest_implication_scc(ws, &analysis.implications, acceptance, cancel, clock)?;
    analysis.scc_settled =
        scc::SettledRevision::after_pass(ws, &analysis.implications, acceptance, cancel, clock);
    Ok(progressed)
}

/// Extracts GUB links over `analysis.cliques` and tightens each supporting row by its covering
/// clique, recording any change in `analysis.modified`.
///
/// It runs in its own frame after [`run`]: one link costs a single row scan plus one covering
/// clique, whereas the full clique partition can exhaust its frame on a few hub rows.
pub(super) fn link_gubs(
    ws: &mut working::Working,
    analysis: &mut CliqueAnalysis,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(), record::Contradiction> {
    extract_gub_links(
        ws,
        &analysis.cliques,
        &analysis.cover,
        &mut analysis.gubs,
        kernel::structure::global_validity(),
        cancel,
        clock,
    );
    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        analysis.modified |=
            tighten::tighten_with_gub_links(ws, &analysis.cliques, &analysis.gubs, cancel, clock)?;
    }
    Ok(())
}

fn extract_gub_links(
    ws: &working::Working,
    cliques: &kernel::structure::CliqueTable,
    index: &cover_index::CoverIndex,
    gubs: &mut kernel::structure::GubTable,
    validity: milp_core::space::validity::Validity,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    if cliques.records().is_empty() {
        return;
    }

    let mut seen_gubs: BTreeSet<(problem::column::Id, kernel::structure::CliqueId)> = gubs
        .links()
        .iter()
        .map(|link| (link.target, link.clique_index))
        .collect();
    let mut active_terms: Vec<(u32, i64)> = Vec::new();
    let mut bin_terms: Vec<(u32, i64)> = Vec::new();
    let mut non_bin: Vec<(u32, i64)> = Vec::new();

    for row in &ws.form.rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live
            || row.shadow_of_indicator.is_some()
            || !matches!(row.guard, working::Guard::Open)
            || (row.lower.is_none() && row.upper.is_none())
        {
            continue;
        }
        let Some(row_id) = row.orig_id else {
            continue;
        };
        if row.terms.len() < 3 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        active_terms.clear();
        for &(slot, coeff) in &row.terms {
            if coeff != 0 && ws.fixed_value(slot).is_none() {
                active_terms.push((slot, coeff));
            }
        }
        if active_terms.len() < 3 {
            continue;
        }

        bin_terms.clear();
        non_bin.clear();
        for &(slot, coeff) in &active_terms {
            if ws.is_binary(slot) {
                bin_terms.push((slot, coeff));
            } else {
                non_bin.push((slot, coeff));
            }
        }
        if non_bin.len() > 1 {
            continue;
        }

        let search = cover::CoverSearch {
            row_id,
            cliques,
            index,
        };
        if let &[(target_slot, _)] = non_bin.as_slice() {
            if bin_terms.len() >= 2
                && let Some(c_idx) = search.covering_clique(target_slot, &bin_terms, clock)
            {
                let target = problem::column::Id::new(target_slot);
                let c_id = kernel::structure::CliqueId::new(c_idx);
                if seen_gubs.insert((target, c_id)) {
                    gubs.insert(kernel::structure::GubLink {
                        target,
                        clique_index: c_id,
                        support: Some(row_id),
                        validity,
                    });
                }
            }
        } else if bin_terms.len() >= 3 {
            let is_weighted_or_eq = bin_terms.iter().any(|&(_, a)| a.unsigned_abs() != 1)
                || (row.lower.is_some() && row.lower == row.upper);
            if !is_weighted_or_eq {
                continue;
            }
            let best = search.leave_one_out_cover(&bin_terms, cancel, clock);
            if let Some((t_slot, c_idx)) = best {
                let target = problem::column::Id::new(t_slot);
                let c_id = kernel::structure::CliqueId::new(c_idx);
                if seen_gubs.insert((target, c_id)) {
                    gubs.insert(kernel::structure::GubLink {
                        target,
                        clique_index: c_id,
                        support: Some(row_id),
                        validity,
                    });
                }
            }
        }
    }
}
