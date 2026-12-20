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

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem, space};
use milp_model::kernel;

use super::{math, record, working};

/// Candidate binary clique extracted before subsumption and table insertion.
struct RawClique {
    members: Vec<kernel::structure::BinaryLiteral>,
    sense: kernel::structure::CliqueSense,
    orig_id: Option<problem::constraint::Id>,
    linear_row_idx: Option<usize>,
    pure_at_most_one: bool,
    family: Option<FamilyTag>,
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
    pub(crate) cover: CoverIndex,
}

/// Extracts deduplicated cliques from `ws` without mutating `ws` or `cover`/`gubs`.
struct ExtractedCliques {
    cliques: kernel::structure::CliqueTable,
    kept_cliques: Vec<(
        Vec<kernel::structure::BinaryLiteral>,
        kernel::structure::CliqueSense,
        Option<problem::constraint::Id>,
    )>,
    gubs: kernel::structure::GubTable,
    cover: CoverIndex,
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
    let mut cover = CoverIndex::default();
    let root_val = kernel::structure::global_validity();

    extract_linear_cliques(ws, &mut raw_cliques, &mut cover, cancel, clock);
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
    let mut retired_rows: Vec<usize> = Vec::new();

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
        let rec = kernel::structure::CliqueRecord {
            members: cand.members.clone(),
            sense: cand.sense,
            support: cid_opt,
            validity: root_val,
        };
        let clique_idx = cliques.insert(rec);
        cover.register(clique_idx, &cand.members, cand.family);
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
    }

    ExtractedCliques {
        cliques,
        kept_cliques,
        gubs,
        cover,
        retired_rows,
    }
}

/// Runs clique/GUB detection, binary implication closure, Tarjan SCC equivalence
/// extraction, and clique-partitioned activity tightening without losing partial progress.
pub fn run(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<CliqueAnalysis, record::Contradiction> {
    let can_retire_rows = !matches!(acceptance, space::Acceptance::Refusing);
    let ExtractedCliques {
        cliques,
        kept_cliques,
        gubs,
        mut cover,
        retired_rows,
    } = extract_dedup_cliques(ws, can_retire_rows, cancel, clock);
    let mut implications = kernel::structure::ImplicationTable::new();
    let root_val = kernel::structure::global_validity();
    let mut subsumption_modified = false;

    for r_idx in retired_rows {
        // Only retire pure `AtMostOne` linear rows (open lower bound, open guard):
        // a kept superset clique (`>=` length) already enforces every conflict inside it.
        if ws
            .rows
            .get(r_idx)
            .is_some_and(|row| row.live && matches!(row.guard, working::Guard::Open))
        {
            let orig_id = ws.rows.get(r_idx).and_then(|row| row.orig_id);
            if ws.retire_row(r_idx) {
                ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                if let Some(id) = orig_id {
                    ws.records.push(record::Record::RowRemoved { row: id });
                }
                subsumption_modified = true;
            }
        }
    }
    ws.counts.cliques_extracted = ws
        .counts
        .cliques_extracted
        .saturating_add(kept_cliques.len());

    cover.seal(clock);

    // Build directed binary implication graph (`lit -> target`) with an O(|C|) prefix/suffix
    // gadget for cliques of size >= 3, avoiding O(|C|^2) pairwise edge expansion.
    let mut adj: Vec<(u32, u32)> = Vec::new();
    let mut seen_imps: BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)> = BTreeSet::new();
    let lit_count = ws.boxes.len().saturating_mul(2);
    let mut next_aux_node = u32::try_from(lit_count).unwrap_or(u32::MAX);
    for (members, sense, orig_id) in &kept_cliques {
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
            let trig_a = literal_node_id(lit_a);
            let trig_b = literal_node_id(lit_b);
            adj.push((trig_a, trig_b ^ 1));
            adj.push((trig_b, trig_a ^ 1));
            push_unique_implication(
                &mut implications,
                &mut seen_imps,
                kernel::structure::ImplicationEdge {
                    trigger: binary_lit_to_trail(lit_a),
                    implied: binary_lit_to_trail(negated_literal(lit_b)),
                    support: *orig_id,
                    validity: root_val,
                },
            );
            push_unique_implication(
                &mut implications,
                &mut seen_imps,
                kernel::structure::ImplicationEdge {
                    trigger: binary_lit_to_trail(lit_b),
                    implied: binary_lit_to_trail(negated_literal(lit_a)),
                    support: *orig_id,
                    validity: root_val,
                },
            );
            if matches!(sense, kernel::structure::CliqueSense::ExactlyOne) {
                adj.push((trig_a ^ 1, trig_b));
                adj.push((trig_b ^ 1, trig_a));
                push_unique_implication(
                    &mut implications,
                    &mut seen_imps,
                    kernel::structure::ImplicationEdge {
                        trigger: binary_lit_to_trail(negated_literal(lit_a)),
                        implied: binary_lit_to_trail(lit_b),
                        support: *orig_id,
                        validity: root_val,
                    },
                );
                push_unique_implication(
                    &mut implications,
                    &mut seen_imps,
                    kernel::structure::ImplicationEdge {
                        trigger: binary_lit_to_trail(negated_literal(lit_b)),
                        implied: binary_lit_to_trail(lit_a),
                        support: *orig_id,
                        validity: root_val,
                    },
                );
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
            let node_i = literal_node_id(lit_i);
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
    let mut imp_ctx = LinearImplicationCtx {
        adj: &mut adj,
        implications: &mut implications,
        seen_imps: &mut seen_imps,
        root_val,
    };
    populate_two_var_linear_implications(ws, &mut imp_ctx, cancel, clock);

    // Native binary indicator unit implications: `(lit == active) => x_j bound/value`.
    for ind in &ws.indicators {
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
                        push_unique_implication(
                            &mut implications,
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
                        push_unique_implication(
                            &mut implications,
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
                record_scalar_bound_implications(
                    ws,
                    &mut implications,
                    &mut seen_imps,
                    ScalarBoundEdgeSpec {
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

    let graph = ImplicationGraph::from_edges(adj);

    // Run Tarjan SCC over `0..lit_count`: check `comp[x] == comp[!x]` (contradiction) and
    // contract equivalent literals `(target = source)` / `(target = 1 - source)` without losing
    // partial work discovered prior to any budget expiration!
    let mut modified = subsumption_modified
        | harvest_tarjan_equivalences(ws, lit_count, &graph, acceptance, cancel, clock)?;

    // Also run clique-partitioned activity check on linear rows for extra bound tightening!
    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        modified |= tighten_with_cliques(ws, &cliques, acceptance, cancel, clock)?;
    }

    Ok(CliqueAnalysis {
        cliques,
        gubs,
        implications,
        modified,
        cover,
    })
}

/// Extracts GUB links over `analysis.cliques` and tightens each supporting row by its covering
/// clique, recording any change in `analysis.modified`.
///
/// It runs in its own frame after [`run`]: one link costs a single row scan plus one covering
/// clique, whereas the full clique partition can exhaust its frame on a few hub rows.
pub fn link_gubs(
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
            tighten_with_gub_links(ws, &analysis.cliques, &analysis.gubs, cancel, clock)?;
    }
    Ok(())
}

fn extract_gub_links(
    ws: &working::Working,
    cliques: &kernel::structure::CliqueTable,
    index: &CoverIndex,
    gubs: &mut kernel::structure::GubTable,
    validity: milp_core::space::validity::Validity,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    if cliques.records().is_empty() {
        return;
    }

    let mut seen_gubs: BTreeSet<(problem::column::Id, usize)> = gubs
        .links()
        .iter()
        .map(|link| (link.target, link.clique_index))
        .collect();
    let mut active_terms: Vec<(u32, i64)> = Vec::new();
    let mut bin_terms: Vec<(u32, i64)> = Vec::new();
    let mut non_bin: Vec<(u32, i64)> = Vec::new();

    for row in &ws.rows {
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

        let search = CoverSearch {
            row_id,
            cliques,
            index,
        };
        if let &[(target_slot, _)] = non_bin.as_slice() {
            if bin_terms.len() >= 2
                && let Some(c_idx) = search.covering_clique(target_slot, &bin_terms, clock)
            {
                let target = problem::column::Id::new(target_slot);
                if seen_gubs.insert((target, c_idx)) {
                    gubs.insert(kernel::structure::GubLink {
                        target,
                        clique_index: c_idx,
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
                if seen_gubs.insert((target, c_idx)) {
                    gubs.insert(kernel::structure::GubLink {
                        target,
                        clique_index: c_idx,
                        support: Some(row_id),
                        validity,
                    });
                }
            }
        }
    }
}

/// Covering-clique queries of one row against a clique table and its [`CoverIndex`].
#[derive(Clone, Copy)]
struct CoverSearch<'a> {
    row_id: problem::constraint::Id,
    cliques: &'a kernel::structure::CliqueTable,
    index: &'a CoverIndex,
}

/// Running best `(key, clique, target)`, ties going to the lower clique then target index.
#[derive(Default)]
struct CoverBest(Option<(CoverKey, usize, u32)>);

impl CoverBest {
    fn offer(&mut self, key: CoverKey, c_idx: usize, t_slot: u32) {
        if self.0.is_none_or(|(b, b_idx, b_slot)| {
            key > b || (key == b && (c_idx, t_slot) < (b_idx, b_slot))
        }) {
            self.0 = Some((key, c_idx, t_slot));
        }
    }
}

impl<'a> CoverSearch<'a> {
    /// Smallest-index best clique containing every term of `bin_terms` but not `target_slot`.
    fn covering_clique(
        self,
        target_slot: u32,
        bin_terms: &[(u32, i64)],
        clock: &mut clock::DetClock,
    ) -> Option<usize> {
        if bin_terms.len() < 2 {
            return None;
        }
        let mut best = CoverBest::default();
        let lists: Vec<&[usize]> = bin_terms
            .iter()
            .map(|&(slot, _)| self.index.plain_of(slot))
            .collect();
        for c_idx in common_cliques(lists, clock) {
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id)
                || member_position(rec, target_slot).is_some()
                || clique_cover_gap(rec, bin_terms, 0, clock) != Some(None)
            {
                continue;
            }
            best.offer(cover_key(rec, bin_terms.len(), 0), c_idx, target_slot);
        }

        // A cover holds at most one light term, so the family is heavy in one of any two.
        let mut meter = OpMeter::default();
        let slots = bin_terms.iter().map(|&(slot, _)| slot);
        let candidates = self
            .index
            .heavy_candidates(slots, 2, bin_terms.len(), &mut meter);
        let mut positions: Vec<Option<usize>> = Vec::with_capacity(bin_terms.len());
        for fid in candidates {
            meter.flush(clock);
            let Some(fam) = self.probe(fid, bin_terms, 0, &mut positions, &mut meter) else {
                continue;
            };
            let mut shape = FamilyShape::default();
            for &at in positions.iter().flatten() {
                shape.add(at, fam.cutoff);
            }
            let (exclude, cost) = self.index.position(target_slot, fid);
            meter.add(cost.saturating_add(fam.star_probes()));
            if let Some((_, c_idx)) = fam.cover(shape, exclude)
                && let Some(rec) = self.cliques.records().get(c_idx)
            {
                best.offer(cover_key(rec, bin_terms.len(), 0), c_idx, target_slot);
            }
        }
        meter.finish(clock);

        best.0.map(|(_, c_idx, _)| c_idx)
    }

    /// Best `(target, clique)` where the clique covers every term of `bin_terms` except `target`.
    ///
    /// Outside the star families, a cover of any target but the rarest term holds that term, so
    /// its cliques are probed for a single miss; covers of the rarest term are the cliques common
    /// to every other term. A covering family is heavy in one of the three terms with the fewest
    /// heavy families and answers each target positionally.
    fn leave_one_out_cover(
        self,
        bin_terms: &[(u32, i64)],
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<(u32, usize)> {
        record_ops(clock, bin_terms.len());
        let mut best = CoverBest::default();
        if !self.plain_leave_one_out(bin_terms, &mut best, cancel, clock)
            || !self.family_leave_one_out(bin_terms, &mut best, cancel, clock)
        {
            return None;
        }
        best.0.map(|(_, c_idx, t_slot)| (t_slot, c_idx))
    }

    /// Plain-clique part of [`Self::leave_one_out_cover`]; `false` when stopped early.
    fn plain_leave_one_out(
        self,
        bin_terms: &[(u32, i64)],
        best: &mut CoverBest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut rarest: Option<(usize, usize)> = None;
        let mut empty = 0_usize;
        for (pos, &(slot, _)) in bin_terms.iter().enumerate() {
            let cnt = self.index.plain_of(slot).len();
            empty = empty.saturating_add(usize::from(cnt == 0));
            if rarest.is_none_or(|(_, best)| cnt < best) {
                rarest = Some((pos, cnt));
            }
        }
        let Some((r_pos, r_cnt)) = rarest else {
            return true;
        };
        let Some(&(r_slot, r_coeff)) = bin_terms.get(r_pos) else {
            return true;
        };
        // A cover misses one term, so a clique-free term must be the target.
        if empty > usize::from(r_cnt == 0) {
            return true;
        }
        let min_len = bin_terms.len().saturating_sub(1);
        for &c_idx in self.index.plain_of(r_slot) {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return false;
            }
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id) || rec.members.len() < min_len {
                continue;
            }
            if let Some(Some(pos)) = clique_cover_gap(rec, bin_terms, 1, clock)
                && let Some(&(t_slot, a_x)) = bin_terms.get(pos)
            {
                best.offer(cover_key(rec, min_len, a_x.unsigned_abs()), c_idx, t_slot);
            }
        }

        let lists: Vec<&[usize]> = bin_terms
            .iter()
            .filter(|&&(slot, _)| slot != r_slot)
            .map(|&(slot, _)| self.index.plain_of(slot))
            .collect();
        for c_idx in common_cliques(lists, clock) {
            let Some(rec) = self.cliques.records().get(c_idx) else {
                continue;
            };
            if rec.support == Some(self.row_id)
                || clique_cover_gap(rec, bin_terms, 1, clock) != Some(Some(r_pos))
            {
                continue;
            }
            best.offer(
                cover_key(rec, min_len, r_coeff.unsigned_abs()),
                c_idx,
                r_slot,
            );
        }
        true
    }

    /// Star-family part of [`Self::leave_one_out_cover`]; `false` when stopped early.
    fn family_leave_one_out(
        self,
        bin_terms: &[(u32, i64)],
        best: &mut CoverBest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        let min_len = bin_terms.len().saturating_sub(1);
        // A cover misses one term and holds at most one light one, so the family is heavy in
        // one of any three terms.
        let mut meter = OpMeter::default();
        let slots = bin_terms.iter().map(|&(slot, _)| slot);
        let candidates = self.index.heavy_candidates(slots, 3, min_len, &mut meter);
        let mut positions: Vec<Option<usize>> = Vec::with_capacity(bin_terms.len());
        for fid in candidates {
            meter.flush(clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return false;
            }
            let Some(fam) = self.probe(fid, bin_terms, 1, &mut positions, &mut meter) else {
                continue;
            };
            let mut shape = FamilyShape::default();
            for &at in positions.iter().flatten() {
                shape.add(at, fam.cutoff);
            }
            let mut offer = |t_pos: usize, cover: Option<(usize, usize)>| {
                if let Some((_, c_idx)) = cover
                    && let Some(rec) = self.cliques.records().get(c_idx)
                    && let Some(&(t_slot, a_t)) = bin_terms.get(t_pos)
                {
                    best.offer(cover_key(rec, min_len, a_t.unsigned_abs()), c_idx, t_slot);
                }
            };
            if let Some(t_pos) = positions.iter().position(Option::is_none) {
                meter.add(fam.star_probes());
                offer(t_pos, fam.cover(shape, None));
            } else if shape.tails <= 2 {
                meter.add(positions.len().saturating_mul(fam.star_probes()));
                for (t_pos, &at) in positions.iter().enumerate() {
                    if let Some(at) = at {
                        offer(t_pos, fam.cover(shape.without(at, fam.cutoff), Some(at)));
                    }
                }
            }
        }
        meter.finish(clock);
        true
    }

    /// Positions of `bin_terms` in family `fid`, unless the family is supported by this row or
    /// misses more than `max_missing` terms.
    fn probe(
        self,
        fid: u32,
        bin_terms: &[(u32, i64)],
        max_missing: usize,
        positions: &mut Vec<Option<usize>>,
        meter: &mut OpMeter,
    ) -> Option<&'a StarFamily> {
        meter.add(1);
        let fam = self.index.families.get(usize::try_from(fid).ok()?)?;
        if fam.support == Some(self.row_id) {
            return None;
        }
        positions.clear();
        let mut misses = 0_usize;
        for &(slot, _) in bin_terms {
            let (at, cost) = self.index.position(slot, fid);
            meter.add(cost);
            if at.is_none() {
                misses = misses.saturating_add(1);
                if misses > max_missing {
                    return None;
                }
            }
            positions.push(at);
        }
        Some(fam)
    }
}

/// Elementary operations charged to detection work in whole units of eight, carrying the
/// remainder so that many small steps are not each rounded up.
#[derive(Default)]
struct OpMeter(usize);

impl OpMeter {
    fn add(&mut self, ops: usize) {
        self.0 = self.0.saturating_add(ops);
    }

    fn flush(&mut self, clock: &mut clock::DetClock) {
        let units = self.0 / 8;
        if units > 0 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(units).unwrap_or(u64::MAX),
            );
            self.0 %= 8;
        }
    }

    /// Charges the remainder, rounded up.
    fn finish(self, clock: &mut clock::DetClock) {
        if self.0 > 0 {
            record_ops(clock, self.0);
        }
    }
}

/// Charges `ops` elementary operations to detection work, at the rate of a row scan.
fn record_ops(clock: &mut clock::DetClock, ops: usize) {
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(ops.div_ceil(8)).unwrap_or(u64::MAX).max(1),
    );
}

/// Cover preference: exactly-one, exact size, fewer members, row-backed, then target weight.
type CoverKey = (bool, bool, usize, bool, u64);

fn cover_key(rec: &kernel::structure::CliqueRecord, covered: usize, weight: u64) -> CoverKey {
    (
        rec.sense == kernel::structure::CliqueSense::ExactlyOne,
        rec.members.len() == covered,
        usize::MAX.saturating_sub(rec.members.len()),
        rec.support.is_some(),
        weight,
    )
}

/// Cliques common to every sorted incidence list of `lists`: the lists are intersected from the
/// shortest, each step charging the cheaper of a merge and a binary search per survivor.
fn common_cliques(mut lists: Vec<&[usize]>, clock: &mut clock::DetClock) -> Vec<usize> {
    lists.sort_by_key(|list| list.len());
    record_ops(clock, lists.len().saturating_mul(ceil_log2(lists.len())));
    let mut iter = lists.into_iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    let mut common: Vec<usize> = first.to_vec();
    for list in iter {
        if common.is_empty() {
            break;
        }
        let search = common.len().saturating_mul(ceil_log2(list.len()));
        let merge = common.len().saturating_add(list.len());
        record_ops(clock, search.min(merge));
        if search < merge {
            common.retain(|c| list.binary_search(c).is_ok());
        } else {
            let mut rest = list.iter().peekable();
            common.retain(|&c| {
                while rest.next_if(|&&x| x < c).is_some() {}
                rest.peek() == Some(&&c)
            });
        }
    }
    common
}

/// `ceil(log2(n + 1))`, the probes of one binary search over `n` items.
fn ceil_log2(n: usize) -> usize {
    usize::try_from(usize::BITS.saturating_sub(n.leading_zeros())).unwrap_or(usize::MAX)
}

/// Position of column `slot` among the sorted members of `rec`.
fn member_position(rec: &kernel::structure::CliqueRecord, slot: u32) -> Option<usize> {
    rec.members
        .binary_search_by_key(&slot, |m| m.column.get())
        .ok()
}

/// Kept clique of a knapsack row's star family.
#[derive(Clone, Copy)]
enum FamilyMember {
    /// The pairwise conflicting heaviest items.
    Primary,
    /// The star of tail offset `j`.
    Star(usize),
}

/// Family owning a raw clique.
#[derive(Clone, Copy)]
struct FamilyTag {
    family: u32,
    member: FamilyMember,
}

/// Conflict structure of one knapsack row, a threshold graph.
///
/// Items are sorted by weight: items `0..=cutoff` pairwise conflict (the primary clique) and
/// tail item `cutoff + 1 + j` conflicts with items `0..=reach[j]` (its star). `reach` is
/// non-increasing, so a cover query is a binary search rather than a scan of every star.
struct StarFamily {
    support: Option<problem::constraint::Id>,
    cutoff: usize,
    reach: Vec<usize>,
    /// Kept clique index of the primary clique and of each star.
    primary: Option<usize>,
    stars: Vec<Option<usize>>,
    runs: Vec<StarRun>,
}

/// Maximal tail range ending at `end` with one reach (one star size), its second-lowest kept
/// clique, and the best kept star `(run, clique)` of this and earlier runs.
#[derive(Clone, Copy)]
struct StarRun {
    end: usize,
    size: usize,
    second: Option<usize>,
    upto: Option<(usize, usize)>,
}

/// Positions of a term set inside one family: the heaviest two at most `cutoff`, and the tail.
#[derive(Clone, Copy, Default)]
struct FamilyShape {
    top: Option<usize>,
    next: Option<usize>,
    tails: usize,
    tail: Option<usize>,
    other_tail: Option<usize>,
}

impl FamilyShape {
    fn add(&mut self, pos: usize, cutoff: usize) {
        if pos > cutoff {
            self.tails = self.tails.saturating_add(1);
            self.other_tail = self.tail;
            self.tail = Some(pos);
        } else if self.top.is_none_or(|t| pos > t) {
            self.next = self.top;
            self.top = Some(pos);
        } else if self.next.is_none_or(|n| pos > n) {
            self.next = Some(pos);
        }
    }

    /// The shape without the term at `pos` (valid for one removal).
    fn without(self, pos: usize, cutoff: usize) -> Self {
        let mut out = self;
        if pos > cutoff {
            out.tails = out.tails.saturating_sub(1);
            if out.tail == Some(pos) {
                out.tail = out.other_tail;
            }
            out.other_tail = None;
        } else if out.top == Some(pos) {
            out.top = out.next;
            out.next = None;
        } else if out.next == Some(pos) {
            out.next = None;
        }
        out
    }
}

impl StarFamily {
    /// Binary-search probes of one cover query.
    fn star_probes(&self) -> usize {
        2_usize.saturating_mul(ceil_log2(self.reach.len()))
    }

    /// Tail offsets whose star holds every item up to `pos`: a prefix of the tail.
    fn reach_end(&self, pos: usize) -> usize {
        self.reach.partition_point(|&r| r >= pos)
    }

    /// Runs ending at or before tail offset `end`.
    fn runs_before(&self, end: usize) -> usize {
        self.runs.partition_point(|run| run.end <= end)
    }

    /// Best kept star `(size, clique)` over the run-aligned tail range `start..end`. Star size
    /// strictly falls from run to run, so the best of `..end` is it if it lies in the range.
    fn best_in(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let (first, last) = (self.runs_before(start), self.runs_before(end));
        let (run, c_idx) = self.runs.get(last.checked_sub(1)?)?.upto?;
        (run >= first).then(|| Some((self.runs.get(run)?.size, c_idx)))?
    }

    /// Best kept star over tail offsets `..end` other than `skip`.
    fn best_without(&self, end: usize, skip: usize) -> Option<(usize, usize)> {
        let best = self.best_in(0, end)?;
        let skipped = self.stars.get(skip).copied().flatten();
        if skip >= end || skipped != Some(best.1) {
            return Some(best);
        }
        let run = self.runs.partition_point(|r| r.end <= skip);
        let here = self.runs.get(run)?;
        if let Some(c_idx) = here.second {
            return Some((here.size, c_idx));
        }
        let (prev, c_idx) = self.runs.get(run.checked_sub(1)?)?.upto?;
        Some((self.runs.get(prev)?.size, c_idx))
    }

    /// Smallest, then lowest-index, kept clique `(size, clique)` holding every position of
    /// `shape` and not position `exclude`.
    fn cover(&self, shape: FamilyShape, exclude: Option<usize>) -> Option<(usize, usize)> {
        let cutoff = self.cutoff;
        match (shape.tails, shape.tail) {
            (0, _) => {
                let top = shape.top?;
                let end = self.reach_end(top);
                let star = match exclude {
                    // Stars avoiding a heavy item `q` reach below it.
                    Some(q) if q <= cutoff => self.best_in(self.reach_end(q), end),
                    Some(q) => self.best_without(end, q.saturating_sub(cutoff).saturating_sub(1)),
                    None => self.best_in(0, end),
                };
                let primary = self
                    .primary
                    .filter(|_| exclude.is_none_or(|q| q > cutoff))
                    .map(|c_idx| (cutoff.saturating_add(1), c_idx));
                match (primary, star) {
                    (Some(p), Some(s)) => Some(p.min(s)),
                    (p, s) => p.or(s),
                }
            }
            // Tail items never conflict with each other, so only the one tail item's star can.
            (1, Some(t)) => {
                let j = t.checked_sub(cutoff)?.checked_sub(1)?;
                let reach = *self.reach.get(j)?;
                if shape.top.is_some_and(|p| p > reach)
                    || exclude.is_some_and(|q| q <= reach || q == t)
                {
                    return None;
                }
                Some((
                    reach.saturating_add(2),
                    self.stars.get(j).copied().flatten()?,
                ))
            }
            _ => None,
        }
    }
}

/// Covering-clique index over a [`kernel::structure::CliqueTable`].
///
/// Knapsack star cliques number one per tail item and share their heavy prefix, so a column
/// can sit in thousands of them. They are kept as one [`StarFamily`] per row, indexed per
/// column by `(family, position)`; every other kept clique stays in a per-column list. A cover
/// lookup then costs the families of its terms times a binary search, not the stars.
#[derive(Default)]
pub(crate) struct CoverIndex {
    families: Vec<StarFamily>,
    /// `(family, position)` per column slot, sorted by family.
    family_of_col: Vec<Vec<(u32, u32)>>,
    /// `(largest clique, family)` for the families in which the column is heavy (twice its
    /// weight exceeds the capacity), per column slot, by descending size then family. Light
    /// items never conflict with each other, so a cover holds at most one light term.
    heavy_of_col: Vec<Vec<(Reverse<usize>, u32)>>,
    /// Kept cliques outside every family per column slot, ascending.
    plain_of_col: Vec<Vec<usize>>,
}

impl CoverIndex {
    /// Indexes every clique of `cliques` as plain.
    #[cfg(test)]
    fn plain(cliques: &kernel::structure::CliqueTable) -> Self {
        let mut out = Self::default();
        for (c_idx, rec) in cliques.records().iter().enumerate() {
            out.register(c_idx, &rec.members, None);
        }
        out
    }

    /// Records the family of one knapsack row, `lits` (with their heaviness) in weight order;
    /// its cliques are bound by [`Self::register`] as they are kept.
    fn add_family(
        &mut self,
        support: Option<problem::constraint::Id>,
        cutoff: usize,
        reach: Vec<usize>,
        lits: impl Iterator<Item = (kernel::structure::BinaryLiteral, bool)>,
        clock: &mut clock::DetClock,
    ) {
        let Ok(fid) = u32::try_from(self.families.len()) else {
            return;
        };
        let size = reach
            .first()
            .map_or(0, |r| r.saturating_add(2))
            .max(cutoff.saturating_add(1));
        let mut count = 0_usize;
        for (pos, (lit, heavy)) in lits.enumerate() {
            let Ok(pos) = u32::try_from(pos) else {
                break;
            };
            if let Some(list) = grow_slot(&mut self.family_of_col, lit.column.slot()) {
                list.push((fid, pos));
            }
            if heavy && let Some(list) = grow_slot(&mut self.heavy_of_col, lit.column.slot()) {
                list.push((Reverse(size), fid));
            }
            count = count.saturating_add(1);
        }
        record_ops(clock, count);
        self.families.push(StarFamily {
            support,
            cutoff,
            stars: vec![None; reach.len()],
            reach,
            primary: None,
            runs: Vec::new(),
        });
    }

    /// Binds kept clique `c_idx` to its family slot, or lists it per column when plain.
    fn register(
        &mut self,
        c_idx: usize,
        members: &[kernel::structure::BinaryLiteral],
        family: Option<FamilyTag>,
    ) {
        if let Some(tag) = family {
            let Some(fam) = usize::try_from(tag.family)
                .ok()
                .and_then(|f| self.families.get_mut(f))
            else {
                return;
            };
            match tag.member {
                FamilyMember::Primary => fam.primary = Some(c_idx),
                FamilyMember::Star(j) => {
                    if let Some(slot) = fam.stars.get_mut(j) {
                        *slot = Some(c_idx);
                    }
                }
            }
            return;
        }
        for m in members {
            if let Some(list) = grow_slot(&mut self.plain_of_col, m.column.slot())
                && list.last() != Some(&c_idx)
            {
                list.push(c_idx);
            }
        }
    }

    /// Builds each family's runs once every clique is bound, one pass over its stars.
    fn seal(&mut self, clock: &mut clock::DetClock) {
        let mut ops = 0_usize;
        for fam in &mut self.families {
            ops = ops.saturating_add(fam.reach.len());
            fam.runs.clear();
            let mut upto: Option<(usize, usize)> = None;
            let mut start = 0_usize;
            while let Some(&r) = fam.reach.get(start) {
                let len = fam
                    .reach
                    .get(start..)
                    .map_or(0, |rest| rest.iter().take_while(|&&x| x == r).count());
                let end = start.saturating_add(len.max(1));
                let (mut first, mut second) = (None, None);
                for &c_idx in fam.stars.get(start..end).unwrap_or(&[]).iter().flatten() {
                    if first.is_none_or(|f| c_idx < f) {
                        second = first;
                        first = Some(c_idx);
                    } else if second.is_none_or(|s| c_idx < s) {
                        second = Some(c_idx);
                    }
                }
                if let Some(f) = first {
                    upto = Some((fam.runs.len(), f));
                }
                fam.runs.push(StarRun {
                    end,
                    size: r.saturating_add(2),
                    second,
                    upto,
                });
                start = end;
            }
        }
        for list in &mut self.heavy_of_col {
            ops = ops.saturating_add(list.len().saturating_mul(ceil_log2(list.len())));
            list.sort_unstable();
        }
        record_ops(clock, ops);
    }

    fn plain_of(&self, slot: u32) -> &[usize] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.plain_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    fn families_of(&self, slot: u32) -> &[(u32, u32)] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.family_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    fn heavy_of(&self, slot: u32) -> &[(Reverse<usize>, u32)] {
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.heavy_of_col.get(s))
            .map_or(&[], Vec::as_slice)
    }

    /// Families with a clique of at least `min_size` that are heavy in one of the `k` columns
    /// of `slots` with the fewest such families: one pass over the columns, a binary search per
    /// column, and a merge of the chosen lists.
    fn heavy_candidates(
        &self,
        slots: impl Iterator<Item = u32>,
        k: usize,
        min_size: usize,
        meter: &mut OpMeter,
    ) -> Vec<u32> {
        let mut fewest: Vec<(usize, u32)> = Vec::with_capacity(k.saturating_add(1));
        for slot in slots {
            let list = self.heavy_of(slot);
            let len = list.partition_point(|&(Reverse(size), _)| size >= min_size);
            meter.add(ceil_log2(list.len()).saturating_add(k));
            let key = (len, slot);
            let at = fewest.partition_point(|&f| f <= key);
            if at < k {
                fewest.insert(at, key);
                fewest.truncate(k);
            }
        }
        let mut out: Vec<(Reverse<usize>, u32)> = Vec::new();
        for &(len, slot) in &fewest {
            let list = self.heavy_of(slot).get(..len).unwrap_or(&[]);
            meter.add(out.len().saturating_add(len));
            out = merge_unique(&out, list);
        }
        out.into_iter().map(|(_, fid)| fid).collect()
    }

    /// Position of column `slot` in family `fid`, with the probes of the binary search.
    fn position(&self, slot: u32, fid: u32) -> (Option<usize>, usize) {
        let list = self.families_of(slot);
        let at = list
            .binary_search_by_key(&fid, |&(f, _)| f)
            .ok()
            .and_then(|i| list.get(i))
            .and_then(|&(_, pos)| usize::try_from(pos).ok());
        (at, ceil_log2(list.len()))
    }
}

/// Sorted union of two ascending lists.
fn merge_unique<T: Ord + Copy>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len().saturating_add(b.len()));
    let (mut a, mut b) = (a.iter().peekable(), b.iter().peekable());
    loop {
        let next = match (a.peek(), b.peek()) {
            (Some(&&x), Some(&&y)) if x <= y => {
                a.next();
                if x == y {
                    b.next();
                }
                x
            }
            (_, Some(&&y)) => {
                b.next();
                y
            }
            (Some(&&x), None) => {
                a.next();
                x
            }
            (None, None) => break,
        };
        out.push(next);
    }
    out
}

/// The list at `slot`, growing `table` on demand.
fn grow_slot<T>(table: &mut Vec<Vec<T>>, slot: usize) -> Option<&mut Vec<T>> {
    if slot >= table.len()
        && let Some(len) = slot.checked_add(1)
    {
        table.resize_with(len, Vec::new);
    }
    table.get_mut(slot)
}

/// Which terms of `bin_terms` `rec` misses: `Some(None)` for none, `Some(Some(pos))` for exactly
/// the term at `pos`, and `None` for more than `max_missing`, or when `rec` holds a term under
/// both polarities. Probing stops at the first rejection and charges one binary search per probe.
fn clique_cover_gap(
    rec: &kernel::structure::CliqueRecord,
    bin_terms: &[(u32, i64)],
    max_missing: usize,
    clock: &mut clock::DetClock,
) -> Option<Option<usize>> {
    let mut probes = 0_usize;
    let mut missing: Option<usize> = None;
    let mut rejected = false;
    for (pos, &(slot, _)) in bin_terms.iter().enumerate() {
        probes = probes.saturating_add(1);
        match member_position(rec, slot) {
            // Members are sorted by literal, so both polarities of a column are adjacent.
            Some(at) => {
                let same = |i: Option<usize>| {
                    i.and_then(|i| rec.members.get(i))
                        .is_some_and(|m| m.column.get() == slot)
                };
                if same(at.checked_sub(1)) || same(at.checked_add(1)) {
                    rejected = true;
                }
            }
            None if missing.is_none() && max_missing > 0 => missing = Some(pos),
            None => rejected = true,
        }
        if rejected {
            break;
        }
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(
            probes
                .saturating_mul(ceil_log2(rec.members.len()))
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(u64::MAX),
    );
    if rejected { None } else { Some(missing) }
}

fn binary_lit_to_trail(lit: kernel::structure::BinaryLiteral) -> kernel::trail::Literal {
    kernel::trail::Literal::from_indicator(
        lit.column,
        match lit.polarity {
            kernel::structure::BinaryPolarity::One => problem::constraint::ActiveOn::One,
            kernel::structure::BinaryPolarity::Zero => problem::constraint::ActiveOn::Zero,
        },
    )
}

fn push_unique_implication(
    implications: &mut kernel::structure::ImplicationTable,
    seen: &mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    edge: kernel::structure::ImplicationEdge,
) {
    if edge.trigger.column == edge.implied.column {
        return;
    }
    let key = (
        edge.trigger.column.get(),
        edge.trigger.side,
        edge.trigger.value,
        edge.implied.column.get(),
        edge.implied.side,
        edge.implied.value,
    );
    if seen.insert(key) {
        let _ = implications.insert(edge);
    }
}

struct LinearImplicationCtx<'a> {
    adj: &'a mut Vec<(u32, u32)>,
    implications: &'a mut kernel::structure::ImplicationTable,
    seen_imps: &'a mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    root_val: milp_core::space::validity::Validity,
}

struct ScalarBoundEdgeSpec {
    trigger: kernel::trail::Literal,
    var: u32,
    a_var: i64,
    bounds: (Option<i128>, Option<i128>),
    support: Option<problem::constraint::Id>,
    validity: milp_core::space::validity::Validity,
}

fn populate_two_var_linear_implications(
    ws: &working::Working,
    ctx: &mut LinearImplicationCtx<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for row in &ws.rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !row.live || row.shadow_of_indicator.is_some() || row.terms.len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (row.terms.first(), row.terms.get(1)) else {
            continue;
        };
        if c0 == c1 || a0 == 0 || a1 == 0 {
            continue;
        }
        let b0 = ws.is_binary(c0);
        let b1 = ws.is_binary(c1);
        if !b0 && !b1 {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        if b0 && b1 {
            let satisfies = |sum: i128| -> bool {
                row.lower.is_none_or(|lo| sum >= lo) && row.upper.is_none_or(|hi| sum <= hi)
            };
            for (src, a_src, dst, a_dst) in [(c0, a0, c1, a1), (c1, a1, c0, a0)] {
                for v_src in [0_i64, 1_i64] {
                    let s_term = i128::from(a_src).saturating_mul(i128::from(v_src));
                    let ok0 = satisfies(s_term);
                    let ok1 = satisfies(s_term.saturating_add(i128::from(a_dst)));
                    let trig_node = if v_src == 1 {
                        src.saturating_mul(2)
                    } else {
                        src.saturating_mul(2) | 1
                    };
                    let trig_lit = if v_src == 1 {
                        kernel::trail::Literal::lower(problem::column::Id::new(src), 1)
                    } else {
                        kernel::trail::Literal::upper(problem::column::Id::new(src), 0)
                    };
                    if !ok0 && !ok1 {
                        // Self-forcing: `src == v_src` is infeasible -> `src == v_src => src == 1 - v_src`.
                        ctx.adj.push((trig_node, trig_node ^ 1));
                    } else if !ok0 && ok1 {
                        let dst_node = dst.saturating_mul(2);
                        ctx.adj.push((trig_node, dst_node));
                        ctx.adj.push((dst_node ^ 1, trig_node ^ 1));
                        push_unique_implication(
                            ctx.implications,
                            ctx.seen_imps,
                            kernel::structure::ImplicationEdge {
                                trigger: trig_lit,
                                implied: kernel::trail::Literal::lower(
                                    problem::column::Id::new(dst),
                                    1,
                                ),
                                support: row.orig_id,
                                validity: ctx.root_val,
                            },
                        );
                    } else if ok0 && !ok1 {
                        let dst_node = dst.saturating_mul(2) | 1;
                        ctx.adj.push((trig_node, dst_node));
                        ctx.adj.push((dst_node ^ 1, trig_node ^ 1));
                        push_unique_implication(
                            ctx.implications,
                            ctx.seen_imps,
                            kernel::structure::ImplicationEdge {
                                trigger: trig_lit,
                                implied: kernel::trail::Literal::upper(
                                    problem::column::Id::new(dst),
                                    0,
                                ),
                                support: row.orig_id,
                                validity: ctx.root_val,
                            },
                        );
                    }
                }
            }
        } else {
            let (bin, a_bin, var, a_var) = if b0 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            for v_bin in [0_i64, 1_i64] {
                let Some(shift) = i128::from(a_bin).checked_mul(i128::from(v_bin)) else {
                    continue;
                };
                let rem_lo = row.lower.and_then(|l| l.checked_sub(shift));
                let rem_hi = row.upper.and_then(|u| u.checked_sub(shift));
                let trig_lit = if v_bin == 1 {
                    kernel::trail::Literal::lower(problem::column::Id::new(bin), 1)
                } else {
                    kernel::trail::Literal::upper(problem::column::Id::new(bin), 0)
                };
                record_scalar_bound_implications(
                    ws,
                    ctx.implications,
                    ctx.seen_imps,
                    ScalarBoundEdgeSpec {
                        trigger: trig_lit,
                        var,
                        a_var,
                        bounds: (rem_lo, rem_hi),
                        support: row.orig_id,
                        validity: ctx.root_val,
                    },
                );
            }
        }
    }
}

fn record_scalar_bound_implications(
    ws: &working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    seen_imps: &mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    spec: ScalarBoundEdgeSpec,
) {
    let var_idx = spec.var as usize;
    let (Some(&b), Some(&o), Some(&k)) = (
        ws.boxes.get(var_idx),
        ws.opens.get(var_idx),
        ws.kinds.get(var_idx),
    ) else {
        return;
    };
    let is_int = matches!(k, problem::column::Integrality::Integer);
    let a_w = i128::from(spec.a_var);
    let (rem_lo, rem_hi) = spec.bounds;

    let lb_num = if spec.a_var > 0 { rem_lo } else { rem_hi };
    if let Some(num) = lb_num
        && let Some(raw_lb) = if is_int {
            math::RowMath::ceil_div(num, a_w)
        } else {
            math::RowMath::floor_div(num, a_w)
        }
        && domain::Bounds::admits(raw_lb)
        && let Ok(val) = i64::try_from(raw_lb)
        && (o.lower_open || val > b.lower())
    {
        push_unique_implication(
            implications,
            seen_imps,
            kernel::structure::ImplicationEdge {
                trigger: spec.trigger,
                implied: kernel::trail::Literal::lower(problem::column::Id::new(spec.var), val),
                support: spec.support,
                validity: spec.validity,
            },
        );
    }

    let ub_num = if spec.a_var > 0 { rem_hi } else { rem_lo };
    if let Some(num) = ub_num
        && let Some(raw_ub) = if is_int {
            math::RowMath::floor_div(num, a_w)
        } else {
            math::RowMath::ceil_div(num, a_w)
        }
        && domain::Bounds::admits(raw_ub)
        && let Ok(val) = i64::try_from(raw_ub)
        && (o.upper_open || val < b.upper())
    {
        push_unique_implication(
            implications,
            seen_imps,
            kernel::structure::ImplicationEdge {
                trigger: spec.trigger,
                implied: kernel::trail::Literal::upper(problem::column::Id::new(spec.var), val),
                support: spec.support,
                validity: spec.validity,
            },
        );
    }
}

fn extract_linear_cliques(
    ws: &working::Working,
    raw: &mut Vec<RawClique>,
    index: &mut CoverIndex,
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
            let total_i128 = i128::try_from(row.terms.len()).unwrap_or(i128::MAX);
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
                    family: None,
                });
            } else if let Some(target_lo) = total_i128.checked_sub(1)
                && shifted_lo == Some(target_lo)
            {
                let mut members: Vec<_> = row
                    .terms
                    .iter()
                    .map(|&(s, a)| kernel::structure::BinaryLiteral {
                        column: problem::column::Id::new(s),
                        polarity: if a > 0 {
                            kernel::structure::BinaryPolarity::Zero
                        } else {
                            kernel::structure::BinaryPolarity::One
                        },
                    })
                    .collect();
                members.sort_unstable();
                members.dedup();
                let sense = if shifted_hi == Some(target_lo) {
                    kernel::structure::CliqueSense::ExactlyOne
                } else {
                    kernel::structure::CliqueSense::AtMostOne
                };
                let pure_at_most_one = row.upper.is_none()
                    && matches!(sense, kernel::structure::CliqueSense::AtMostOne);
                raw.push(RawClique {
                    members,
                    sense,
                    orig_id: row.orig_id,
                    linear_row_idx: Some(r_idx),
                    pure_at_most_one,
                    family: None,
                });
            }
            continue;
        }

        // General knapsack & mixed binary + bounded cliques on both `<=` (`row.upper`) and `>=` (`row.lower`).
        let mut bin_terms: Vec<(u32, i64)> = Vec::new();
        let mut nonbin_min = 0_i128;
        let mut nonbin_max = 0_i128;
        let mut open_min = 0_usize;
        let mut open_max = 0_usize;
        let mut span_ok = true;

        for &(s, a) in &row.terms {
            if a == 0 {
                continue;
            }
            if ws.is_binary(s) {
                bin_terms.push((s, a));
                continue;
            }
            let idx = s as usize;
            let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
                span_ok = false;
                break;
            };
            let aw = i128::from(a);
            if a > 0 {
                if o.lower_open {
                    open_min = open_min.saturating_add(1);
                } else if let Some(next) = aw
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| nonbin_min.checked_add(v))
                {
                    nonbin_min = next;
                } else {
                    span_ok = false;
                    break;
                }
                if o.upper_open {
                    open_max = open_max.saturating_add(1);
                } else if let Some(next) = aw
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| nonbin_max.checked_add(v))
                {
                    nonbin_max = next;
                } else {
                    span_ok = false;
                    break;
                }
            } else {
                if o.upper_open {
                    open_min = open_min.saturating_add(1);
                } else if let Some(next) = aw
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| nonbin_min.checked_add(v))
                {
                    nonbin_min = next;
                } else {
                    span_ok = false;
                    break;
                }
                if o.lower_open {
                    open_max = open_max.saturating_add(1);
                } else if let Some(next) = aw
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| nonbin_max.checked_add(v))
                {
                    nonbin_max = next;
                } else {
                    span_ok = false;
                    break;
                }
            }
        }
        if !span_ok || bin_terms.len() < 2 {
            continue;
        }

        if let Some(u) = row.upper
            && open_min == 0
            && let Some(eff_u) = u.checked_sub(nonbin_min)
        {
            let mut neg_sum = 0_i128;
            let mut sum_ok = true;
            for &(_, a) in &bin_terms {
                if a < 0 {
                    if let Some(next) = neg_sum.checked_add(i128::from(a).abs()) {
                        neg_sum = next;
                    } else {
                        sum_ok = false;
                        break;
                    }
                }
            }
            if sum_ok
                && let Some(norm_rhs) = eff_u.checked_add(neg_sum)
                && norm_rhs > 0
            {
                emit_knapsack_cliques(
                    &bin_terms,
                    norm_rhs,
                    KnapsackRowMeta {
                        orig_id: row.orig_id,
                        linear_row_idx: r_idx,
                        flip_polarity: false,
                    },
                    raw,
                    index,
                    cancel,
                    clock,
                );
            }
        }

        if let Some(l) = row.lower
            && open_max == 0
            && let Some(eff_u_neg) = nonbin_max.checked_sub(l)
        {
            let mut pos_sum = 0_i128;
            let mut sum_ok = true;
            for &(_, a) in &bin_terms {
                if a > 0 {
                    if let Some(next) = pos_sum.checked_add(i128::from(a)) {
                        pos_sum = next;
                    } else {
                        sum_ok = false;
                        break;
                    }
                }
            }
            if sum_ok
                && let Some(norm_rhs) = eff_u_neg.checked_add(pos_sum)
                && norm_rhs > 0
            {
                emit_knapsack_cliques(
                    &bin_terms,
                    norm_rhs,
                    KnapsackRowMeta {
                        orig_id: row.orig_id,
                        linear_row_idx: r_idx,
                        flip_polarity: true,
                    },
                    raw,
                    index,
                    cancel,
                    clock,
                );
            }
        }
    }
}

struct KnapsackRowMeta {
    orig_id: Option<problem::constraint::Id>,
    linear_row_idx: usize,
    flip_polarity: bool,
}

fn emit_knapsack_cliques(
    bin_terms: &[(u32, i64)],
    norm_rhs: i128,
    meta: KnapsackRowMeta,
    raw: &mut Vec<RawClique>,
    index: &mut CoverIndex,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    let Ok(cap_u128) = u128::try_from(norm_rhs) else {
        return;
    };
    if cap_u128 == 0 {
        return;
    }
    let mut bin_weights: Vec<(kernel::structure::BinaryLiteral, u128)> = bin_terms
        .iter()
        .filter_map(|&(s, a)| {
            let abs_a = i128::from(a).unsigned_abs();
            (abs_a > 0).then(|| {
                let positive = if meta.flip_polarity { a < 0 } else { a > 0 };
                let lit = kernel::structure::BinaryLiteral {
                    column: problem::column::Id::new(s),
                    polarity: if positive {
                        kernel::structure::BinaryPolarity::One
                    } else {
                        kernel::structure::BinaryPolarity::Zero
                    },
                };
                (lit, abs_a)
            })
        })
        .collect();
    if bin_weights.len() < 2 {
        return;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(bin_weights.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    bin_weights.sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let Some(&(_, first_w)) = bin_weights.first() else {
        return;
    };
    if bin_weights.iter().all(|&(_, w)| w == first_w) {
        if first_w > 0 && cap_u128 / first_w == 1 {
            let mut lits: Vec<_> = bin_weights.into_iter().map(|(lit, _)| lit).collect();
            lits.sort_unstable();
            lits.dedup();
            if lits.len() >= 2 {
                raw.push(RawClique {
                    members: lits,
                    sense: kernel::structure::CliqueSense::AtMostOne,
                    orig_id: meta.orig_id,
                    linear_row_idx: Some(meta.linear_row_idx),
                    pure_at_most_one: false,
                    family: None,
                });
            }
        }
        return;
    }
    let mut cutoff = 0_usize;
    for idx in 1..bin_weights.len() {
        let (Some(&(_, prev)), Some(&(_, curr))) =
            (bin_weights.get(idx.saturating_sub(1)), bin_weights.get(idx))
        else {
            return;
        };
        if prev.saturating_add(curr) > cap_u128 {
            cutoff = idx;
        } else {
            break;
        }
    }
    if cutoff == 0 {
        return;
    }
    // Row terms are sorted by column, so strictly increasing slots mean distinct columns.
    let distinct = bin_terms
        .iter()
        .zip(bin_terms.iter().skip(1))
        .all(|(a, b)| a.0 < b.0);
    let family = distinct
        .then(|| u32::try_from(index.families.len()).ok())
        .flatten();
    let tag = |member| family.map(|family| FamilyTag { family, member });
    let mut reach: Vec<usize> = Vec::new();
    let mut primary: Vec<_> = bin_weights
        .iter()
        .take(cutoff.saturating_add(1))
        .map(|&(lit, _)| lit)
        .collect();
    primary.sort_unstable();
    primary.dedup();
    if primary.len() >= 2 {
        raw.push(RawClique {
            members: primary,
            sense: kernel::structure::CliqueSense::AtMostOne,
            orig_id: meta.orig_id,
            linear_row_idx: Some(meta.linear_row_idx),
            pure_at_most_one: false,
            family: tag(FamilyMember::Primary),
        });
    }
    let mut m = cutoff;
    for &(lit_k, w_k) in bin_weights.iter().skip(cutoff.saturating_add(1)) {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || first_w.saturating_add(w_k) <= cap_u128
        {
            break;
        }
        while m > 0
            && bin_weights
                .get(m)
                .is_none_or(|&(_, w_m)| w_m.saturating_add(w_k) <= cap_u128)
        {
            m = m.saturating_sub(1);
        }
        if !bin_weights
            .get(m)
            .is_some_and(|&(_, w_m)| w_m.saturating_add(w_k) > cap_u128)
        {
            // Unreachable (item 0 conflicts with `k`); stopping keeps tail offsets contiguous.
            break;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(m.div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut star: Vec<_> = bin_weights
            .iter()
            .take(m.saturating_add(1))
            .map(|&(lit, _)| lit)
            .collect();
        star.push(lit_k);
        star.sort_unstable();
        star.dedup();
        if star.len() >= 2 {
            raw.push(RawClique {
                members: star,
                sense: kernel::structure::CliqueSense::AtMostOne,
                orig_id: meta.orig_id,
                linear_row_idx: Some(meta.linear_row_idx),
                pure_at_most_one: false,
                family: tag(FamilyMember::Star(reach.len())),
            });
        }
        reach.push(m);
    }
    if family.is_some() {
        let lits = bin_weights
            .iter()
            .take(cutoff.saturating_add(1).saturating_add(reach.len()))
            .map(|&(lit, w)| (lit, w.saturating_mul(2) > cap_u128));
        index.add_family(meta.orig_id, cutoff, reach, lits, clock);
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
                family: None,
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

fn binary_literal_node(ws: &working::Working, lit: kernel::trail::Literal) -> Option<u32> {
    let slot = u32::try_from(lit.column.slot()).ok()?;
    if !ws.is_binary(slot) {
        return None;
    }
    match (lit.side, lit.value) {
        (domain::Side::Lower, 1) => slot.checked_mul(2),
        (domain::Side::Upper, 0) => slot.checked_mul(2).map(|v| v | 1),
        _ => None,
    }
}

/// Runs Tarjan SCC contradiction, self-forcing, and binary-equivalence extraction
/// over directed implications in `implications`, bounded smoothly by `clock` and `cancel`.
pub(crate) fn harvest_implication_scc(
    ws: &mut working::Working,
    implications: &kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if clock::CancelToken::any_cancelled(cancel)
        || clock.is_frame_expired()
        || implications.edges().is_empty()
    {
        return Ok(false);
    }
    let lit_count = ws.boxes.len().saturating_mul(2);
    if lit_count < 2 {
        return Ok(false);
    }

    let root_val = kernel::structure::global_validity();
    let mut adj: Vec<(u32, u32)> = Vec::new();
    for edge in implications.edges() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if edge.validity != root_val {
            continue;
        }
        let (Some(u), Some(v)) = (
            binary_literal_node(ws, edge.trigger),
            binary_literal_node(ws, edge.implied),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        adj.push((u, v));
        adj.push((v ^ 1, u ^ 1));
    }
    if adj.is_empty() {
        return Ok(false);
    }
    let graph = ImplicationGraph::from_edges(adj);

    harvest_tarjan_equivalences(ws, lit_count, &graph, acceptance, cancel, clock)
}

/// Directed implication graph in compressed sparse-row form.
///
/// Built once from a `(source, target)` edge list that is sorted and deduplicated, so every
/// neighbour slice is strictly increasing and `sources` lists the nodes
/// with outgoing edges in ascending order. Lookups are `O(1)` slice accesses instead of
/// ordered-map searches.
struct ImplicationGraph {
    /// `offsets[u]..offsets[u + 1]` indexes the targets of node `u`; length `node_bound + 1`.
    offsets: Vec<usize>,
    /// Concatenated strictly increasing target lists.
    targets: Vec<u32>,
    /// Nodes with at least one outgoing edge, ascending.
    sources: Vec<u32>,
    /// One past the largest node referenced as a source or a target (`0` when empty).
    node_bound: usize,
}

impl ImplicationGraph {
    fn from_edges(mut edges: Vec<(u32, u32)>) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let node_bound = edges
            .iter()
            .map(|&(u, v)| u.max(v))
            .max()
            .map_or(0, |m| (m as usize).saturating_add(1));
        let mut offsets = vec![0_usize; node_bound.saturating_add(1)];
        let mut sources: Vec<u32> = Vec::new();
        for &(u, _) in &edges {
            if let Some(count) = offsets.get_mut((u as usize).saturating_add(1)) {
                *count = count.saturating_add(1);
            }
            if sources.last() != Some(&u) {
                sources.push(u);
            }
        }
        let mut running = 0_usize;
        for slot in &mut offsets {
            running = running.saturating_add(*slot);
            *slot = running;
        }
        let targets = edges.into_iter().map(|(_, v)| v).collect();
        Self {
            offsets,
            targets,
            sources,
            node_bound,
        }
    }

    fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    fn node_bound(&self) -> usize {
        self.node_bound
    }

    fn sources(&self) -> &[u32] {
        &self.sources
    }

    fn neighbors(&self, u: u32) -> &[u32] {
        let idx = u as usize;
        match (
            self.offsets.get(idx),
            self.offsets.get(idx.saturating_add(1)),
        ) {
            (Some(&start), Some(&end)) => self.targets.get(start..end).unwrap_or(&[]),
            _ => &[],
        }
    }

    fn has_edge(&self, u: u32, v: u32) -> bool {
        self.neighbors(u).binary_search(&v).is_ok()
    }
}

fn harvest_tarjan_equivalences(
    ws: &mut working::Working,
    lit_count: usize,
    graph: &ImplicationGraph,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if graph.is_empty() || lit_count < 2 {
        return Ok(false);
    }
    let total_nodes = lit_count.max(graph.node_bound());

    let mut index = vec![u32::MAX; total_nodes];
    let mut lowlink = vec![u32::MAX; total_nodes];
    let mut on_stack = vec![false; total_nodes];
    let mut comp_of = vec![u32::MAX; total_nodes];
    let mut stack = Vec::new();
    let mut cur_index = 0_u32;
    let mut num_comps = 0_u32;

    // Iterative Tarjan DFS over nodes with outgoing edges (ascending) so deep graphs never overflow stack.
    let active_nodes = graph.sources();

    struct Frame {
        node: u32,
        next_edge: usize,
    }
    let mut dfs_stack: Vec<Frame> = Vec::new();
    let mut edge_visits = 0_u64;
    let mut dfs_aborted = false;

    for start in active_nodes.iter().copied() {
        if dfs_aborted || clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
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
            edge_visits = edge_visits.saturating_add(1);
            if edge_visits.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    dfs_aborted = true;
                    break;
                }
            }
            let u = top.node;
            let nbrs = graph.neighbors(u);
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
        if col % 32 == 0 {
            clock.record(clock::CounterFamily::Detection, 1);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
        }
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
        if graph.has_edge(pos_u32, neg_u32) {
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
        } else if graph.has_edge(neg_u32, pos_u32) {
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

    // Group real binary literals sharing a finished SCC -> lowest un-substituted binary becomes representative.
    let mut scc_groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (lit_idx, &cid) in comp_of.iter().take(lit_count).enumerate() {
        if cid != u32::MAX
            && let Ok(lit_u32) = u32::try_from(lit_idx)
        {
            scc_groups.entry(cid).or_default().push(lit_u32);
        }
    }
    let mut substituted_cols = vec![false; num_cols];
    for rec in &ws.records {
        if let record::Record::BinaryEquivalent { target, .. } = rec
            && let Some(flag) = substituted_cols.get_mut(target.slot())
        {
            *flag = true;
        }
    }
    for group in scc_groups.into_values() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if group.len() < 2 {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        let Some(&rep_lit) = group.iter().find(|&&lit| {
            let col = lit / 2;
            ws.is_binary(col) && !substituted_cols.get(col as usize).copied().unwrap_or(true)
        }) else {
            continue;
        };
        let rep_col = rep_lit / 2;
        for &other_lit in &group {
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

/// Per-column clique membership lists `(clique index, member polarity)` in ascending clique order.
type ColumnCliqueIndex = Vec<Vec<(usize, kernel::structure::BinaryPolarity)>>;

/// Whether [`index_clique_columns`] registered at least one in-range clique member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColumnIndexCoverage {
    /// No clique member maps to a working column.
    Empty,
    /// At least one working column carries a clique membership.
    Indexed,
}

/// Working rows backing every clique in `groups`, or `None` when a clique has no supporting
/// row, is supported by `own` itself, or comes from a row that is dead or clique-weakened.
fn clique_backing_rows(
    ws: &working::Working,
    cliques: &kernel::structure::CliqueTable,
    groups: &[CliqueRowGroup],
    own: Option<problem::constraint::Id>,
) -> Option<Vec<usize>> {
    groups
        .iter()
        .map(|g| {
            let support = cliques.records().get(g.c_idx)?.support?;
            if Some(support) == own {
                return None;
            }
            let r_idx = ws.orig_row_map.get(support.slot()).copied().flatten()?;
            let live = ws.rows.get(r_idx).is_some_and(|r| r.live);
            (live && !ws.clique_weakened_rows.contains(&r_idx)).then_some(r_idx)
        })
        .collect()
}

/// Indexes each binary column to all cliques containing it (with its polarity in that clique).
///
/// `cliques` is ordered largest-first, so smaller clique indices break ties toward larger cliques.
/// The `O(total members)` build is charged to `clock`; cancellation or frame expiry returns
/// `None` before any row tightening starts.
fn index_clique_columns(
    num_cols: usize,
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(ColumnCliqueIndex, ColumnIndexCoverage)> {
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(num_cols.div_ceil(8)).unwrap_or(u64::MAX),
    );
    let mut col_cliques: ColumnCliqueIndex = vec![Vec::new(); num_cols];
    let mut coverage = ColumnIndexCoverage::Empty;
    for (c_idx, rec) in cliques.records().iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(rec.members.len().div_ceil(8)).unwrap_or(u64::MAX),
        );
        for m in &rec.members {
            if let Some(entries) = col_cliques.get_mut(m.column.slot()) {
                entries.push((c_idx, m.polarity));
                coverage = ColumnIndexCoverage::Indexed;
            }
        }
    }

    Some((col_cliques, coverage))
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
    let Some((col_cliques, ColumnIndexCoverage::Indexed)) =
        index_clique_columns(ws.boxes.len(), cliques, cancel, clock)
    else {
        return Ok(false);
    };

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

        let Some(groups) = assign_row_clique_groups(
            ws,
            row.orig_id,
            &row.terms,
            &col_cliques,
            cliques,
            cancel,
            clock,
        ) else {
            continue;
        };
        if groups.is_empty() {
            continue;
        }

        let Some((row_progress, (clique_least, open_least, clique_most, open_most))) =
            tighten_row_by_groups(ws, &row, &groups)?
        else {
            continue;
        };
        progress |= row_progress;

        // Retire redundant open rows (or drop one redundant side) only when every supporting
        // clique comes from another live row that keeps its sides: a clique derived from a row
        // this rule already weakened (or from no row) is not implied by the reduced rows, so
        // two rows could otherwise drop each other's side and the reduced model would admit
        // points the original rejects.
        let backing_rows = (row.orig_id.is_some()
            && matches!(row.guard, working::Guard::Open)
            && !matches!(acceptance, space::Acceptance::Refusing)
            && !ws.clique_backing_rows.contains(&r_idx))
        .then(|| clique_backing_rows(ws, cliques, &groups, row.orig_id))
        .flatten();
        if let Some(backing) = backing_rows {
            let upper_redundant = row
                .upper
                .is_none_or(|hi| open_most == 0 && clique_most <= hi);
            let lower_redundant = row
                .lower
                .is_none_or(|lo| open_least == 0 && clique_least >= lo);
            let weakened = if upper_redundant && lower_redundant {
                if ws.retire_row(r_idx) {
                    ws.counts.rows_removed = ws.counts.rows_removed.saturating_add(1);
                    if let Some(id) = row.orig_id {
                        ws.records.push(record::Record::RowRemoved { row: id });
                    }
                    true
                } else {
                    false
                }
            } else if upper_redundant && row.upper.is_some() {
                if let Some(r_mut) = ws.rows.get_mut(r_idx)
                    && r_mut.live
                {
                    r_mut.upper = None;
                    ws.mark_row_dirty(r_idx);
                    true
                } else {
                    false
                }
            } else if lower_redundant
                && row.lower.is_some()
                && let Some(r_mut) = ws.rows.get_mut(r_idx)
                && r_mut.live
            {
                r_mut.lower = None;
                ws.mark_row_dirty(r_idx);
                true
            } else {
                false
            };
            if weakened {
                ws.clique_weakened_rows.insert(r_idx);
                ws.clique_backing_rows.extend(backing);
                progress = true;
            }
        }

        // Tighten one-sided open linear row coefficients using clique-partitioned activity spans.
        if !clock::CancelToken::any_cancelled(cancel)
            && !clock.is_frame_expired()
            && tighten_row_coefficients(ws, r_idx, &col_cliques, cliques, cancel, clock)
        {
            progress = true;
        }
    }

    Ok(progress)
}

/// Tightens every linear row that supports a GUB link with that link's covering clique.
///
/// Each link costs one binary search into its sorted clique per row term, charged to `clock`.
fn tighten_with_gub_links(
    ws: &mut working::Working,
    cliques: &kernel::structure::CliqueTable,
    gubs: &kernel::structure::GubTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;
    for link in gubs.links() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(r_idx) = link
            .support
            .and_then(|id| ws.orig_row_map.get(id.slot()).copied().flatten())
        else {
            continue;
        };
        let (Some(row), Some(rec)) = (
            ws.rows.get(r_idx).filter(|r| r.live).cloned(),
            cliques.records().get(link.clique_index),
        ) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(
                row.terms
                    .len()
                    .saturating_mul(ceil_log2(rec.members.len()))
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );
        // `members` is sorted by literal, hence by column.
        let mut selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
        let mut const_offset = 0_i128;
        for (t_idx, &(slot, a)) in row.terms.iter().enumerate() {
            if a == 0 || !ws.is_binary(slot) {
                continue;
            }
            let Some(pol) = rec
                .members
                .binary_search_by_key(&slot, |m| m.column.get())
                .ok()
                .and_then(|pos| rec.members.get(pos))
                .map(|m| m.polarity)
            else {
                continue;
            };
            let Some((offset, lit_w)) = literal_weight(a, pol) else {
                continue;
            };
            let Some(next) = const_offset.checked_add(offset) else {
                continue;
            };
            const_offset = next;
            selected.push((t_idx, slot, pol, lit_w));
        }
        if selected.len() < 2 {
            continue;
        }
        let Some(group) = finish_clique_group(link.clique_index, rec, selected, const_offset)
        else {
            continue;
        };
        if let Some((row_progress, _)) = tighten_row_by_groups(ws, &row, &[group])? {
            progress |= row_progress;
        }
    }

    Ok(progress)
}

/// Clique-partitioned row activity `(least, open_least, most, open_most)`.
type CliqueRowSpan = (i128, usize, i128, usize);

/// Checks `row` against its clique-partitioned span and applies the implied literal fixings
/// and integer bounds; `None` when the span overflows.
fn tighten_row_by_groups(
    ws: &mut working::Working,
    row: &working::WorkingRow,
    groups: &[CliqueRowGroup],
) -> Result<Option<(bool, CliqueRowSpan)>, record::Contradiction> {
    let mut term_group: Vec<Option<usize>> = vec![None; row.terms.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }

    let Some((clique_least, open_least, clique_most, open_most)) =
        compute_clique_row_span(ws, &row.terms, &term_group, groups)
    else {
        return Ok(None);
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
    let fixed = apply_clique_group_fixings(
        ws,
        row,
        groups,
        clique_least,
        open_least,
        clique_most,
        open_most,
    )?;
    let bounded = apply_non_clique_implied_bounds(
        ws,
        row,
        &term_group,
        clique_least,
        open_least,
        clique_most,
        open_most,
    )?;

    Ok(Some((
        fixed || bounded,
        (clique_least, open_least, clique_most, open_most),
    )))
}

/// Splits term `a * x` into a constant and a literal weight for a clique member of polarity `pol`.
fn literal_weight(a: i64, pol: kernel::structure::BinaryPolarity) -> Option<(i128, i128)> {
    let a_w = i128::from(a);
    match pol {
        kernel::structure::BinaryPolarity::One => Some((0, a_w)),
        kernel::structure::BinaryPolarity::Zero => Some((a_w, a_w.checked_neg()?)),
    }
}

/// Builds the clique group of `rec` from its selected row terms; `None` on overflow.
fn finish_clique_group(
    c_idx: usize,
    rec: &kernel::structure::CliqueRecord,
    selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
    const_offset: i128,
) -> Option<CliqueRowGroup> {
    let all_members_present = selected.len() == rec.members.len()
        && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
    let mut min_lit = if all_members_present { i128::MAX } else { 0 };
    let mut max_lit = if all_members_present { i128::MIN } else { 0 };
    for &(_, _, _, w) in &selected {
        min_lit = min_lit.min(w);
        max_lit = max_lit.max(w);
    }
    Some(CliqueRowGroup {
        c_idx,
        all_members_present,
        const_offset,
        min_contrib: const_offset.checked_add(min_lit)?,
        max_contrib: const_offset.checked_add(max_lit)?,
        terms: selected,
    })
}

fn compute_clique_term_slack(
    pos: usize,
    a: i64,
    upper_side: bool,
    term_group: &[Option<usize>],
    groups: &[CliqueRowGroup],
    span_anchor: i128,
) -> Option<i128> {
    if let Some(g_idx) = term_group.get(pos).copied().flatten() {
        let grp = groups.get(g_idx)?;
        let (g_pos, &(_, _, pol, w)) = grp
            .terms
            .iter()
            .enumerate()
            .find(|&(_, &(t_idx, _, _, _))| t_idx == pos)?;
        let fixed_lit_one = if upper_side {
            (matches!(pol, kernel::structure::BinaryPolarity::One) && a < 0)
                || (matches!(pol, kernel::structure::BinaryPolarity::Zero) && a > 0)
        } else {
            (matches!(pol, kernel::structure::BinaryPolarity::One) && a > 0)
                || (matches!(pol, kernel::structure::BinaryPolarity::Zero) && a < 0)
        };
        let rest_anchor = span_anchor.checked_sub(if upper_side {
            grp.max_contrib
        } else {
            grp.min_contrib
        })?;
        let grp_tight = if fixed_lit_one {
            grp.const_offset.checked_add(w)
        } else if upper_side {
            let mut rem_max = if grp.all_members_present {
                i128::MIN
            } else {
                0
            };
            for (other_pos, &(_, _, _, ow)) in grp.terms.iter().enumerate() {
                if other_pos != g_pos {
                    rem_max = rem_max.max(ow);
                }
            }
            (rem_max != i128::MIN)
                .then(|| grp.const_offset.checked_add(rem_max))
                .flatten()
        } else {
            let mut rem_min = if grp.all_members_present {
                i128::MAX
            } else {
                0
            };
            for (other_pos, &(_, _, _, ow)) in grp.terms.iter().enumerate() {
                if other_pos != g_pos {
                    rem_min = rem_min.min(ow);
                }
            }
            (rem_min != i128::MAX)
                .then(|| grp.const_offset.checked_add(rem_min))
                .flatten()
        }?;

        rest_anchor.checked_add(grp_tight)
    } else if upper_side {
        if a > 0 {
            span_anchor.checked_sub(i128::from(a))
        } else {
            span_anchor.checked_add(i128::from(a))
        }
    } else if a < 0 {
        span_anchor.checked_sub(i128::from(a))
    } else {
        span_anchor.checked_add(i128::from(a))
    }
}

struct TermCoeffStep {
    pos: usize,
    old_a: i64,
    new_a: i64,
    col_lower: i64,
}

fn update_tightened_clique_state(
    step: TermCoeffStep,
    term_group: &[Option<usize>],
    groups: &mut [CliqueRowGroup],
    clique_least: &mut i128,
    clique_most: &mut i128,
) -> bool {
    let old_w = i128::from(step.old_a);
    let new_w = i128::from(step.new_a);
    let Some(delta_w) = new_w.checked_sub(old_w) else {
        return false;
    };

    if let Some(g_idx) = term_group.get(step.pos).copied().flatten() {
        let Some(grp) = groups.get_mut(g_idx) else {
            return false;
        };
        let Some(term_entry) = grp.terms.iter_mut().find(|entry| entry.0 == step.pos) else {
            return false;
        };
        match term_entry.2 {
            kernel::structure::BinaryPolarity::One => {
                term_entry.3 = new_w;
            }
            kernel::structure::BinaryPolarity::Zero => {
                let (Some(next_const), Some(neg_new)) =
                    (grp.const_offset.checked_add(delta_w), new_w.checked_neg())
                else {
                    return false;
                };
                grp.const_offset = next_const;
                term_entry.3 = neg_new;
            }
        }
        let mut min_lit = if grp.all_members_present {
            i128::MAX
        } else {
            0
        };
        let mut max_lit = if grp.all_members_present {
            i128::MIN
        } else {
            0
        };
        for &(_, _, _, w) in &grp.terms {
            min_lit = min_lit.min(w);
            max_lit = max_lit.max(w);
        }
        let (Some(next_min), Some(next_max)) = (
            grp.const_offset.checked_add(min_lit),
            grp.const_offset.checked_add(max_lit),
        ) else {
            return false;
        };
        let (Some(new_least), Some(new_most)) = (
            clique_least
                .checked_sub(grp.min_contrib)
                .and_then(|v| v.checked_add(next_min)),
            clique_most
                .checked_sub(grp.max_contrib)
                .and_then(|v| v.checked_add(next_max)),
        ) else {
            return false;
        };
        grp.min_contrib = next_min;
        grp.max_contrib = next_max;
        *clique_least = new_least;
        *clique_most = new_most;

        true
    } else {
        let l = i128::from(step.col_lower);
        let Some(lp1) = l.checked_add(1) else {
            return false;
        };
        let (old_min, old_max) = if step.old_a >= 0 {
            let (Some(mn), Some(mx)) = (old_w.checked_mul(l), old_w.checked_mul(lp1)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (old_w.checked_mul(lp1), old_w.checked_mul(l)) else {
                return false;
            };
            (mn, mx)
        };
        let (new_min, new_max) = if step.new_a >= 0 {
            let (Some(mn), Some(mx)) = (new_w.checked_mul(l), new_w.checked_mul(lp1)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (new_w.checked_mul(lp1), new_w.checked_mul(l)) else {
                return false;
            };
            (mn, mx)
        };
        let (Some(new_least), Some(new_most)) = (
            clique_least
                .checked_sub(old_min)
                .and_then(|v| v.checked_add(new_min)),
            clique_most
                .checked_sub(old_max)
                .and_then(|v| v.checked_add(new_max)),
        ) else {
            return false;
        };
        *clique_least = new_least;
        *clique_most = new_most;

        true
    }
}

fn tighten_row_coefficients(
    ws: &mut working::Working,
    r_idx: usize,
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row) = ws.rows.get(r_idx).cloned() else {
        return false;
    };
    if !row.live
        || !matches!(row.guard, working::Guard::Open)
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
        || row.lower.is_none() == row.upper.is_none()
    {
        return false;
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(row.terms.len().div_ceil(8)).unwrap_or(u64::MAX),
    );
    let Some(mut groups) = assign_row_clique_groups(
        ws,
        row.orig_id,
        &row.terms,
        col_cliques,
        cliques,
        cancel,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
    }
    let mut term_group: Vec<Option<usize>> = vec![None; row.terms.len()];
    for (g_idx, grp) in groups.iter().enumerate() {
        for &(t_idx, _, _, _) in &grp.terms {
            if let Some(slot) = term_group.get_mut(t_idx) {
                *slot = Some(g_idx);
            }
        }
    }
    let Some((mut clique_least, open_least, mut clique_most, open_most)) =
        compute_clique_row_span(ws, &row.terms, &term_group, &groups)
    else {
        return false;
    };

    let upper_side = match (row.lower, row.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };

    let mut terms = row.terms;
    let mut cur_lo = row.lower;
    let mut cur_hi = row.upper;
    let orig_id = row.orig_id;
    let mut any_changed = false;

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if any_changed {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().div_ceil(8)).unwrap_or(u64::MAX),
            );
        }
        let mut step_applied = false;
        let mut state_ok = true;

        for pos in 0..terms.len() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            let Some(&(slot, a)) = terms.get(pos) else {
                continue;
            };
            if a.unsigned_abs() <= 1
                || !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.boxes,
                    &ws.opens,
                    &ws.kinds,
                )
            {
                continue;
            }
            let Some(&bounds) = ws.boxes.get(slot as usize) else {
                continue;
            };
            // Slack evaluation and the incremental group refresh each scan the term's group once.
            let group_len = term_group
                .get(pos)
                .copied()
                .flatten()
                .and_then(|g_idx| groups.get(g_idx))
                .map_or(0, |grp| grp.terms.len());
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(group_len.div_ceil(4))
                    .unwrap_or(u64::MAX)
                    .saturating_add(1),
            );

            let span_anchor = if upper_side {
                clique_most
            } else {
                clique_least
            };
            let Some(m_slack) =
                compute_clique_term_slack(pos, a, upper_side, &term_group, &groups, span_anchor)
            else {
                continue;
            };
            let Some(step) = math::RowMath::try_step_unit_span_tighten_with_slack(
                (cur_lo, cur_hi),
                m_slack,
                bounds.lower(),
                a,
            ) else {
                continue;
            };

            if let Some(entry) = terms.get_mut(pos) {
                entry.1 = step.new_coeff;
            }
            cur_lo = step.next_lower;
            cur_hi = step.next_upper;
            ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
            if let Some(id) = orig_id {
                ws.records.push(record::Record::CoefficientTightened {
                    row: id,
                    column: problem::column::Id::new(slot),
                    coeff: step.new_coeff,
                });
            }
            step_applied = true;

            if !update_tightened_clique_state(
                TermCoeffStep {
                    pos,
                    old_a: a,
                    new_a: step.new_coeff,
                    col_lower: bounds.lower(),
                },
                &term_group,
                &mut groups,
                &mut clique_least,
                &mut clique_most,
            ) {
                state_ok = false;
                break;
            }
        }

        if !step_applied {
            break;
        }
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.terms = terms.clone();
            row_mut.lower = cur_lo;
            row_mut.upper = cur_hi;
        }
        ws.mark_row_dirty(r_idx);
        any_changed = true;
        if !state_ok {
            break;
        }
    }

    any_changed
}

/// Verifies whether clique-partitioned slack extracted from `ws` justifies tightening
/// `col_slot` on open linear `row` to `new_coeff`.
pub(super) fn verify_row_coeff_tighten_with_cliques(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    if !row.live
        || !matches!(row.guard, working::Guard::Open)
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
        || row.lower.is_none() == row.upper.is_none()
    {
        return false;
    }
    let Some((pos, old_a)) = row
        .terms
        .iter()
        .enumerate()
        .find_map(|(i, &(s, a))| (s == col_slot && a != 0).then_some((i, a)))
    else {
        return false;
    };
    if old_a.unsigned_abs() <= 1
        || !math::RowMath::is_unit_span_integer(col_slot as usize, &ws.boxes, &ws.opens, &ws.kinds)
    {
        return false;
    }
    let Some(&bounds) = ws.boxes.get(col_slot as usize) else {
        return false;
    };
    if row
        .terms
        .iter()
        .filter(|&&(s, a)| a != 0 && ws.is_binary(s))
        .count()
        < 2
    {
        return false;
    }

    let extracted = extract_dedup_cliques(ws, false, None, clock);
    if extracted.cliques.records().is_empty() {
        return false;
    }
    let Some((col_cliques, ColumnIndexCoverage::Indexed)) =
        index_clique_columns(ws.boxes.len(), &extracted.cliques, None, clock)
    else {
        return false;
    };
    let Some(groups) = assign_row_clique_groups(
        ws,
        row.orig_id,
        &row.terms,
        &col_cliques,
        &extracted.cliques,
        None,
        clock,
    ) else {
        return false;
    };
    if groups.is_empty() {
        return false;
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
        return false;
    };

    let upper_side = match (row.lower, row.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };
    let span_anchor = if upper_side {
        clique_most
    } else {
        clique_least
    };
    let Some(m_slack) =
        compute_clique_term_slack(pos, old_a, upper_side, &term_group, &groups, span_anchor)
    else {
        return false;
    };
    math::RowMath::try_step_unit_span_tighten_with_slack(
        (row.lower, row.upper),
        m_slack,
        bounds.lower(),
        old_a,
    )
    .is_some_and(|step| step.new_coeff == new_coeff)
}

/// Partitions a row's binary terms into disjoint clique groups by greedy hit-count priority.
///
/// Every clique membership of every binary term is gathered once as a
/// `(clique, term, polarity)` hit and stably sorted by `(clique, term)`, so each clique's row hits
/// form one contiguous run. Runs with at least two hits are visited by descending hit count (ties
/// toward the smaller clique index, i.e. the larger clique), and each run claims its terms that
/// are still unassigned, using the polarity of the column's first membership entry for that
/// clique. The whole partition costs `O(H log H)` for `H` row-local clique memberships, all of
/// it charged to `clock`; cancellation or frame expiry returns `None` so callers skip only this
/// row while keeping every row already processed.
fn assign_row_clique_groups(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<CliqueRowGroup>> {
    let mut hits: Vec<(usize, usize, kernel::structure::BinaryPolarity)> = Vec::new();
    for (t_idx, &(slot, a)) in terms.iter().enumerate() {
        if a == 0 || !ws.is_binary(slot) {
            continue;
        }
        let Some(entries) = col_cliques.get(slot as usize) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return None;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(entries.len().div_ceil(8)).unwrap_or(u64::MAX),
        );
        for &(c_idx, pol) in entries {
            if let Some(id) = row_orig_id
                && cliques
                    .records()
                    .get(c_idx)
                    .is_some_and(|rec| rec.support == Some(id))
            {
                continue;
            }
            hits.push((c_idx, t_idx, pol));
        }
    }
    if hits.len() < 2 {
        return Some(Vec::new());
    }
    // Price the sort, run segmentation, run ordering, and claiming pass: `H (1 + log2 H) / 8`.
    let log_hits = u64::from(usize::BITS.saturating_sub(hits.len().leading_zeros()));
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(hits.len().div_ceil(8))
            .unwrap_or(u64::MAX)
            .saturating_mul(log_hits.saturating_add(1)),
    );
    // Stable sort: equal `(clique, term)` keys keep column-entry order, so the first entry wins.
    hits.sort_by_key(|&(c_idx, t_idx, _)| (c_idx, t_idx));

    // One `(start, end)` run per clique hit at least twice by this row.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start = 0_usize;
    while let Some(&(c_idx, _, _)) = hits.get(start) {
        let len = hits
            .get(start..)
            .map_or(0, |tail| {
                tail.iter().take_while(|hit| hit.0 == c_idx).count()
            })
            .max(1);
        let end = start.saturating_add(len);
        if len >= 2 {
            runs.push((start, end));
        }
        start = end;
    }
    if runs.is_empty() {
        return Some(Vec::new());
    }
    // Larger hit count first; runs start in ascending clique order, so ties break toward the
    // smaller clique index (larger clique).
    runs.sort_by_key(|&(run_start, run_end)| {
        (Reverse(run_end.saturating_sub(run_start)), run_start)
    });

    let mut term_assigned = vec![false; terms.len()];
    let mut groups: Vec<CliqueRowGroup> = Vec::new();
    for (run_start, run_end) in runs {
        let Some(run) = hits.get(run_start..run_end) else {
            continue;
        };
        let Some(&(c_idx, _, _)) = run.first() else {
            continue;
        };
        let Some(rec) = cliques.records().get(c_idx) else {
            continue;
        };
        let mut selected: Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)> = Vec::new();
        let mut const_offset = 0_i128;
        let mut prev_term: Option<usize> = None;

        for &(_, t_idx, pol) in run {
            if prev_term == Some(t_idx) {
                continue;
            }
            prev_term = Some(t_idx);
            if term_assigned.get(t_idx).copied().unwrap_or(true) {
                continue;
            }
            let Some(&(slot, a)) = terms.get(t_idx) else {
                continue;
            };
            let (offset, lit_w) = literal_weight(a, pol)?;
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
        groups.push(finish_clique_group(c_idx, rec, selected, const_offset)?);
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
        // The two extreme weights on each side give every leave-one-out extreme in `O(k)`.
        let weights = || grp.terms.iter().map(|&(_, _, _, w)| w).enumerate();
        let low = two_extremes(weights(), |a, b| a < b);
        let high = two_extremes(weights(), |a, b| a > b);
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
            let mut rem_min = leave_one_out(low, pos).unwrap_or(i128::MAX);
            let mut rem_max = leave_one_out(high, pos).unwrap_or(i128::MIN);
            if !grp.all_members_present {
                rem_min = rem_min.min(0);
                rem_max = rem_max.max(0);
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

/// First and second extreme `(position, weight)` under `better`, ties toward the lower position.
type TwoExtremes = (Option<(usize, i128)>, Option<(usize, i128)>);

fn two_extremes(
    weights: impl Iterator<Item = (usize, i128)>,
    better: impl Fn(i128, i128) -> bool,
) -> TwoExtremes {
    let mut first: Option<(usize, i128)> = None;
    let mut second: Option<(usize, i128)> = None;
    for (pos, w) in weights {
        if first.is_none_or(|(_, f)| better(w, f)) {
            second = first;
            first = Some((pos, w));
        } else if second.is_none_or(|(_, s)| better(w, s)) {
            second = Some((pos, w));
        }
    }
    (first, second)
}

/// Extreme weight over every position except `pos`.
fn leave_one_out((first, second): TwoExtremes, pos: usize) -> Option<i128> {
    match first {
        Some((p, _)) if p == pos => second.map(|(_, w)| w),
        other => other.map(|(_, w)| w),
    }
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
    use std::collections::BTreeMap;

    use milp_core::{clock, domain, problem, space};
    use milp_model::kernel;

    use super::super::clique;
    use super::super::record;
    use super::super::working;

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn rows_cannot_drop_each_others_side_through_their_own_cliques_across_ladder() {
        // Row A covers `0..k`, row B covers `1..=k`, both `== 1`. A clique supported by B spans
        // A's columns and one supported by A spans B's, so either `<= 1` side is implied by the
        // other row, but dropping both admits `x_0 = x_k = 1`.
        for k in [2_u32, 3, 8, 31] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let xs: Vec<_> = (0..=k).map(|_| b.add_binary().unwrap()).collect();
            let row_a: Vec<_> = xs.iter().take(k as usize).map(|&c| (c, 1)).collect();
            let row_b: Vec<_> = xs.iter().skip(1).map(|&c| (c, 1)).collect();
            b.add_linear_domain(row_a, domain::Range::Equal(1), tag)
                .unwrap();
            b.add_linear_domain(row_b, domain::Range::Equal(1), tag)
                .unwrap();
            b.objective(xs.iter().map(|&c| (c, 1)).collect()).unwrap();
            let prob = b.build().unwrap();

            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let members: Vec<_> = xs
                .iter()
                .map(|&column| kernel::structure::BinaryLiteral {
                    column,
                    polarity: kernel::structure::BinaryPolarity::One,
                })
                .collect();
            let mut cliques = kernel::structure::CliqueTable::new();
            for support in [1_u32, 0] {
                cliques.insert(kernel::structure::CliqueRecord {
                    members: members.clone(),
                    sense: kernel::structure::CliqueSense::AtMostOne,
                    support: Some(problem::constraint::Id::new(support)),
                    validity: kernel::structure::global_validity(),
                });
            }
            let _ = clique::tighten_with_cliques(
                &mut ws,
                &cliques,
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .unwrap();

            let uppers = ws
                .rows
                .iter()
                .filter(|r| r.live && r.upper == Some(1))
                .count();
            assert!(uppers >= 1, "k={k}: both rows lost their <= 1 side");
            assert!(
                ws.rows.iter().all(|r| r.live && r.lower == Some(1)),
                "k={k}: lower sides must stay"
            );
        }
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

    #[test]
    fn lower_and_mixed_cliques_two_var_implications_and_coeff_tightening() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_binary().unwrap();
        let x3 = b.add_binary().unwrap();
        let w = b.add_integer(1, 4).unwrap();
        let c = b.add_integer(0, 50).unwrap();

        // Lower-side unit clique: x0 + x1 >= 1 => AtMostOne({x0=0, x1=0}).
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), tag)
            .unwrap();
        // Mixed binary+bounded lower clique: 4*x2 + 4*x3 - w >= 2 (w in [1, 4], max_nonbin = -1):
        // negated: -4*x2 - 4*x3 + w <= -2 => (1-x2) + (1-x3) -> 4*(1-x2) + 4*(1-x3) <= 5 (norm_rhs=5, half=2).
        b.add_linear_domain(
            vec![(x2, 4), (x3, 4), (w, -1)],
            domain::Range::AtLeast(2),
            tag,
        )
        .unwrap();
        // 2-var VUB row: c - 20*x0 <= 5 => x0 == 1 => c <= 25, x0 == 0 => c <= 5.
        b.add_linear_domain(vec![(c, 1), (x0, -20)], domain::Range::AtMost(5), tag)
            .unwrap();
        // Row whose coefficients tighten only with clique span:
        // AtMostOne({x0=0, x1=0}) forces 3*x0 + 3*x1 >= 3, so pinning x2 = 1 gives
        // min(5*1 + 3*x0 + 3*x1) = 8 > 4 (m_slack = 8, d = 4) => tightens coeff of x2 from 5 to 1!
        b.add_linear_domain(
            vec![(x2, 5), (x0, 3), (x1, 3)],
            domain::Range::AtLeast(4),
            tag,
        )
        .unwrap();
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1), (c, 1)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        assert!(analysis.cliques.records().iter().any(|cl| {
            cl.members
                .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                    x0,
                    milp_model::kernel::structure::BinaryPolarity::Zero,
                ))
                && cl
                    .members
                    .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                        x1,
                        milp_model::kernel::structure::BinaryPolarity::Zero,
                    ))
        }));
        assert!(analysis.cliques.records().iter().any(|cl| {
            cl.members
                .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                    x2,
                    milp_model::kernel::structure::BinaryPolarity::Zero,
                ))
                && cl
                    .members
                    .contains(&milp_model::kernel::structure::BinaryLiteral::new(
                        x3,
                        milp_model::kernel::structure::BinaryPolarity::Zero,
                    ))
        }));
        assert!(analysis.implications.edges().iter().any(|e| {
            e.trigger == milp_model::kernel::trail::Literal::upper(x0, 0)
                && e.implied == milp_model::kernel::trail::Literal::upper(c, 5)
        }));
        assert!(ws.counts.coeffs_tightened >= 1);
    }

    #[test]
    fn star_clique_extraction_recovers_primary_and_star_cliques_for_both_row_senses() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_binary().unwrap();
        let x3 = b.add_binary().unwrap();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let y3 = b.add_binary().unwrap();
        // 8*x0 + 7*x1 + 4*x2 + 3*x3 <= 10 -> primary {x0=1, x1=1, x2=1}, star {x0=1, x3=1}.
        b.add_linear_domain(
            vec![(x0, 8), (x1, 7), (x2, 4), (x3, 3)],
            domain::Range::AtMost(10),
            tag,
        )
        .unwrap();
        // 8*y0 + 7*y1 + 4*y2 + 3*y3 >= 12 -> primary {y0=0, y1=0, y2=0}, star {y0=0, y3=0}.
        b.add_linear_domain(
            vec![(y0, 8), (y1, 7), (y2, 4), (y3, 3)],
            domain::Range::AtLeast(12),
            tag,
        )
        .unwrap();
        b.objective(vec![
            (x0, 1),
            (x1, 1),
            (x2, 1),
            (x3, 1),
            (y0, 1),
            (y1, 1),
            (y2, 1),
            (y3, 1),
        ])
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        let lit_one = |c| {
            milp_model::kernel::structure::BinaryLiteral::new(
                c,
                milp_model::kernel::structure::BinaryPolarity::One,
            )
        };
        let lit_zero = |c| {
            milp_model::kernel::structure::BinaryLiteral::new(
                c,
                milp_model::kernel::structure::BinaryPolarity::Zero,
            )
        };
        assert!(
            analysis
                .cliques
                .records()
                .iter()
                .any(|cl| cl.members == vec![lit_one(x0), lit_one(x1), lit_one(x2)])
        );
        assert!(
            analysis
                .cliques
                .records()
                .iter()
                .any(|cl| cl.members == vec![lit_one(x0), lit_one(x3)])
        );
        assert!(
            analysis
                .cliques
                .records()
                .iter()
                .any(|cl| cl.members == vec![lit_zero(y0), lit_zero(y1), lit_zero(y2)])
        );
        assert!(
            analysis
                .cliques
                .records()
                .iter()
                .any(|cl| cl.members == vec![lit_zero(y0), lit_zero(y3)])
        );
    }

    #[test]
    fn extract_gub_links_recovers_epigraph_and_weighted_binary_gubs() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let b0 = b.add_binary().unwrap();
        let b1 = b.add_binary().unwrap();
        let b2 = b.add_binary().unwrap();
        let y_assign = b.add_binary().unwrap();
        let z_epi = b.add_continuous(0, 1_000).unwrap();

        b.add_linear_domain(
            vec![(b0, 1), (b1, 1), (b2, 1)],
            domain::Range::Equal(1),
            tag,
        )
        .unwrap();
        b.add_linear_domain(
            vec![(z_epi, 1), (b0, -12), (b1, -18)],
            domain::Range::AtLeast(0),
            tag,
        )
        .unwrap();
        b.add_linear_domain(
            vec![(y_assign, 4), (b0, -4), (b1, -2)],
            domain::Range::AtMost(0),
            tag,
        )
        .unwrap();
        b.objective(vec![(z_epi, 1), (y_assign, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let mut analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
        clique::link_gubs(&mut ws, &mut analysis, None, &mut clk).unwrap();

        assert!(analysis.gubs.links().iter().any(|g| g.target == z_epi));
        assert!(analysis.gubs.links().iter().any(|g| g.target == y_assign));
    }

    #[test]
    fn gub_links_fix_targets_beyond_the_plain_row_span_across_ladder() {
        // Block j: `sum_i y_ji <= 1` (the clique) and `sum_i y_ji - 2 x_j >= 0`. The plain span
        // of the second row allows `x_j = 1`; its GUB link caps the clique part at 1, so x_j = 0.
        for blocks in [1_u32, 2, 3] {
            for m in [2_u32, 3, 8, 31] {
                let mut b = problem::builder::Builder::new();
                let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
                let mut cliques = kernel::structure::CliqueTable::new();
                let mut targets = Vec::new();
                let mut members_all = Vec::new();
                for j in 0..blocks {
                    let ys: Vec<_> = (0..m).map(|_| b.add_binary().unwrap()).collect();
                    let x = b.add_binary().unwrap();
                    b.add_linear_domain(
                        ys.iter().map(|&c| (c, 1)).collect(),
                        domain::Range::AtMost(1),
                        tag,
                    )
                    .unwrap();
                    let mut gub_row: Vec<_> = ys.iter().map(|&c| (c, 1)).collect();
                    gub_row.push((x, -2));
                    b.add_linear_domain(gub_row, domain::Range::AtLeast(0), tag)
                        .unwrap();
                    let members: Vec<_> = ys
                        .iter()
                        .map(|&column| kernel::structure::BinaryLiteral {
                            column,
                            polarity: kernel::structure::BinaryPolarity::One,
                        })
                        .collect();
                    cliques.insert(kernel::structure::CliqueRecord {
                        members,
                        sense: kernel::structure::CliqueSense::AtMostOne,
                        support: Some(problem::constraint::Id::new(2 * j)),
                        validity: kernel::structure::global_validity(),
                    });
                    targets.push(x);
                    members_all.extend(ys);
                }
                b.objective(targets.iter().map(|&c| (c, -1)).collect())
                    .unwrap();
                let prob = b.build().unwrap();

                let mut clk = test_clock();
                let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                let mut gubs = kernel::structure::GubTable::new();
                clique::extract_gub_links(
                    &ws,
                    &cliques,
                    &clique::CoverIndex::plain(&cliques),
                    &mut gubs,
                    kernel::structure::global_validity(),
                    None,
                    &mut clk,
                );
                assert_eq!(gubs.links().len(), blocks as usize, "blocks={blocks} m={m}");

                let before = clk.spent_sub_ticks();
                assert!(
                    clique::tighten_with_gub_links(&mut ws, &cliques, &gubs, None, &mut clk)
                        .unwrap()
                );
                let charged = clk.spent_sub_ticks().saturating_sub(before);
                for &x in &targets {
                    assert_eq!(ws.fixed_value(x.get()), Some(0), "blocks={blocks} m={m}");
                }
                assert!(
                    members_all
                        .iter()
                        .all(|y| ws.fixed_value(y.get()).is_none())
                );

                // One binary search over `m` members per row term, for `m + 1` terms per block.
                let probes = u64::from(u32::BITS - m.leading_zeros());
                let ops = u64::from(blocks) * (u64::from(m + 1) * probes).div_ceil(8);
                let unit =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
                        .weights()
                        .rate(clock::CounterFamily::Detection);
                assert_eq!(charged, ops * u64::from(unit), "blocks={blocks} m={m}");
            }
        }
    }

    #[test]
    fn gub_cover_search_matches_a_per_target_oracle_and_charges_list_lengths_across_ladder() {
        for n in [3_u32, 4, 8, 16] {
            // Clique `t` holds every column but `t`; larger noise cliques and edges overlap them.
            let mut cliques = kernel::structure::CliqueTable::new();
            let lit = |c: u32| kernel::structure::BinaryLiteral {
                column: problem::column::Id::new(c),
                polarity: kernel::structure::BinaryPolarity::One,
            };
            let mut sets: Vec<Vec<u32>> = (0..n)
                .map(|t| (0..n).filter(|&c| c != t).collect())
                .collect();
            sets.push((0..n + 2).filter(|&c| c != 1).collect());
            sets.extend((1..n).map(|c| vec![0, c]));
            for set in &sets {
                cliques.insert(kernel::structure::CliqueRecord {
                    members: set.iter().map(|&c| lit(c)).collect(),
                    sense: kernel::structure::CliqueSense::AtMostOne,
                    support: None,
                    validity: kernel::structure::global_validity(),
                });
            }
            let row_id = problem::constraint::Id::new(0);
            let terms: Vec<(u32, i64)> = (0..n).map(|c| (c, i64::from(c % 3) + 1)).collect();

            // Oracle: per target, the smallest exact cover of the others, then the heaviest target.
            let oracle = terms
                .iter()
                .filter_map(|&(t, a)| {
                    let (c_idx, rec) = cliques.records().iter().enumerate().find(|(_, r)| {
                        let cols: Vec<u32> = r.members.iter().map(|m| m.column.get()).collect();
                        !cols.contains(&t)
                            && terms.iter().all(|&(c, _)| c == t || cols.contains(&c))
                            && r.members.len() == terms.len() - 1
                    })?;
                    Some((a, std::cmp::Reverse((c_idx, t)), rec.members.len()))
                })
                .max()
                .map(|(_, std::cmp::Reverse((c_idx, t)), _)| (t, c_idx));

            let mut clk = test_clock();
            let index = clique::CoverIndex::plain(&cliques);
            let search = clique::CoverSearch {
                row_id,
                cliques: &cliques,
                index: &index,
            };
            let found = search.leave_one_out_cover(&terms, None, &mut clk);
            assert_eq!(found, oracle, "n={n}");

            // Intersecting the incidence lists costs at most a merge of all of them.
            let slots: Vec<u32> = terms.iter().map(|&(c, _)| c).collect();
            let naive: Vec<usize> = (0..cliques.records().len())
                .filter(|&i| {
                    slots
                        .iter()
                        .all(|&c| cliques.cliques_of(problem::column::Id::new(c)).contains(&i))
                })
                .collect();
            let mut clk = test_clock();
            let lists = slots
                .iter()
                .map(|&c| cliques.cliques_of(problem::column::Id::new(c)))
                .collect();
            assert_eq!(clique::common_cliques(lists, &mut clk), naive);
            let incidence: usize = slots
                .iter()
                .map(|&c| cliques.cliques_of(problem::column::Id::new(c)).len())
                .sum();
            let unit = u64::from(clk.weights().rate(clock::CounterFamily::Detection));
            let bound = u64::try_from(2 * incidence + slots.len() * 8).unwrap() * unit;
            assert!(clk.spent_sub_ticks() <= bound, "n={n}");
        }
    }

    #[test]
    fn leave_one_out_extremes_match_a_rescan_across_ladder() {
        for k in [2_usize, 3, 8, 31] {
            // Repeating weights exercise ties at both extremes.
            let weights: Vec<i128> = (0..k)
                .map(|i| i128::try_from((i * 7) % 5).unwrap() - 2)
                .collect();
            let low = clique::two_extremes(weights.iter().copied().enumerate(), |a, b| a < b);
            let high = clique::two_extremes(weights.iter().copied().enumerate(), |a, b| a > b);
            for pos in 0..k {
                let others = || {
                    weights
                        .iter()
                        .enumerate()
                        .filter(move |&(p, _)| p != pos)
                        .map(|(_, &w)| w)
                };
                assert_eq!(clique::leave_one_out(low, pos), others().min(), "k={k}");
                assert_eq!(clique::leave_one_out(high, pos), others().max(), "k={k}");
            }
        }
    }

    #[test]
    fn large_clique_above_32_members_enters_tarjan_and_equates_literals() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut xs = Vec::new();
        for _ in 0..40 {
            xs.push(b.add_binary().unwrap());
        }
        let clique_terms: Vec<_> = xs.iter().map(|&c| (c, 1)).collect();
        b.add_linear_domain(clique_terms, domain::Range::AtMost(1), tag)
            .unwrap();
        let x0 = xs.first().copied().unwrap();
        let x39 = xs.get(39).copied().unwrap();
        b.add_linear_domain(vec![(x0, 1), (x39, 1)], domain::Range::AtLeast(1), tag)
            .unwrap();
        let obj: Vec<_> = xs
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, (i + 1) as i64))
            .collect();
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        assert!(analysis.modified);
        assert!(ws.records.iter().any(|rec| {
            matches!(
                rec,
                record::Record::BinaryEquivalent {
                    target,
                    source,
                    relation: record::Relation::Complement,
                } if *target == x39 && *source == x0
            )
        }));
    }

    #[test]
    fn clique_row_tightens_four_plus_terms_to_fixpoint_without_sweep_cliff() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut a = Vec::new();
        let mut c = Vec::new();
        for _ in 0..4 {
            let ak = b.add_binary().unwrap();
            let ck = b.add_binary().unwrap();
            b.add_linear_domain(vec![(ak, 1), (ck, 1)], domain::Range::AtMost(1), tag)
                .unwrap();
            a.push(ak);
            c.push(ck);
        }
        let mut big_terms = Vec::new();
        for k in 0..4 {
            big_terms.push((a.get(k).copied().unwrap(), 10));
            big_terms.push((c.get(k).copied().unwrap(), 1));
        }
        b.add_linear_domain(big_terms, domain::Range::AtMost(38), tag)
            .unwrap();
        let obj: Vec<_> = a
            .iter()
            .chain(c.iter())
            .enumerate()
            .map(|(i, &col)| (col, (i + 1) as i64))
            .collect();
        b.objective(obj).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();

        assert!(analysis.modified);
        assert_eq!(ws.counts.coeffs_tightened, 4);
        let tightened_row = ws
            .rows
            .iter()
            .find(|r| r.live && r.terms.len() == 8)
            .expect("8-term row remains live");
        assert_eq!(tightened_row.upper, Some(10));
    }

    /// Comparable projection of one `CliqueRowGroup`.
    type GroupView = (
        usize,
        bool,
        i128,
        i128,
        i128,
        Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>,
    );

    fn group_views(groups: &[clique::CliqueRowGroup]) -> Vec<GroupView> {
        groups
            .iter()
            .map(|g| {
                (
                    g.c_idx,
                    g.all_members_present,
                    g.const_offset,
                    g.min_contrib,
                    g.max_contrib,
                    g.terms.clone(),
                )
            })
            .collect()
    }

    /// Direct rescanning oracle for the row clique partition: count hits per clique, visit
    /// cliques hit at least twice by descending count then ascending index, and let each claim
    /// its still-unassigned terms with the polarity of the column's first entry for it.
    fn reference_group_views(
        ws: &working::Working,
        row_orig_id: Option<problem::constraint::Id>,
        terms: &[(u32, i64)],
        col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
        cliques: &kernel::structure::CliqueTable,
    ) -> Vec<GroupView> {
        let excluded = |c_idx: usize| {
            row_orig_id.is_some()
                && cliques
                    .records()
                    .get(c_idx)
                    .is_some_and(|rec| rec.support == row_orig_id)
        };
        let mut hit_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for &(slot, a) in terms {
            if a == 0 || !ws.is_binary(slot) {
                continue;
            }
            for &(c_idx, _) in col_cliques.get(slot as usize).unwrap() {
                if !excluded(c_idx) {
                    *hit_counts.entry(c_idx).or_insert(0) += 1;
                }
            }
        }
        let mut multi: Vec<(usize, usize)> = hit_counts
            .into_iter()
            .filter(|&(_, count)| count >= 2)
            .collect();
        multi.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));

        let mut assigned = vec![false; terms.len()];
        let mut out = Vec::new();
        for (c_idx, _) in multi {
            let rec = cliques.records().get(c_idx).unwrap();
            let mut selected = Vec::new();
            let mut const_offset = 0_i128;
            for (t_idx, &(slot, a)) in terms.iter().enumerate() {
                if *assigned.get(t_idx).unwrap() || a == 0 || !ws.is_binary(slot) {
                    continue;
                }
                let entries = col_cliques.get(slot as usize).unwrap();
                let Some(&(_, pol)) = entries.iter().find(|e| e.0 == c_idx) else {
                    continue;
                };
                let w = i128::from(a);
                let (offset, lit_w) = match pol {
                    kernel::structure::BinaryPolarity::One => (0, w),
                    kernel::structure::BinaryPolarity::Zero => (w, -w),
                };
                const_offset += offset;
                selected.push((t_idx, slot, pol, lit_w));
            }
            if selected.len() < 2 {
                continue;
            }
            for s in &selected {
                *assigned.get_mut(s.0).unwrap() = true;
            }
            let all_present = selected.len() == rec.members.len()
                && matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
            let lo = selected.iter().map(|s| s.3).min().unwrap();
            let hi = selected.iter().map(|s| s.3).max().unwrap();
            let (min_lit, max_lit) = if all_present {
                (lo, hi)
            } else {
                (lo.min(0), hi.max(0))
            };
            out.push((
                c_idx,
                all_present,
                const_offset,
                const_offset + min_lit,
                const_offset + max_lit,
                selected,
            ));
        }
        out
    }

    /// Builds `n` binaries with precedence rows `x_i - x_{i+k} <= 0` for `k = 1..=stride`, one
    /// dense knapsack row over every column, and the matching clique table: mixed-polarity pair
    /// cliques `{x_i = 1, x_{i+k} = 0}`, one `ExactlyOne` triple on the first three columns, and
    /// one pair clique supported by the knapsack row itself (which the row must ignore).
    fn precedence_knapsack_fixture(
        n: usize,
        stride: usize,
    ) -> (
        working::Working,
        usize,
        kernel::structure::CliqueTable,
        clock::DetClock,
    ) {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
        for (i, &xi) in xs.iter().enumerate() {
            for &xj in xs.iter().skip(i + 1).take(stride) {
                b.add_linear_domain(vec![(xi, 1), (xj, -1)], domain::Range::AtMost(0), tag)
                    .unwrap();
            }
        }
        let knapsack: Vec<_> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i64::try_from(i % 7).unwrap() + 2))
            .collect();
        b.add_linear_domain(
            knapsack,
            domain::Range::AtMost(i64::try_from(n).unwrap()),
            tag,
        )
        .unwrap();
        b.objective(vec![(xs.first().copied().unwrap(), 1)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let row_idx = ws.rows.iter().position(|r| r.terms.len() == n).unwrap();
        let row_id = ws.rows.get(row_idx).unwrap().orig_id;

        let lit = |x: problem::column::Id, pol: kernel::structure::BinaryPolarity| {
            kernel::structure::BinaryLiteral::new(x, pol)
        };
        let record = |members: Vec<kernel::structure::BinaryLiteral>,
                      sense: kernel::structure::CliqueSense,
                      support: Option<problem::constraint::Id>| {
            kernel::structure::CliqueRecord {
                members,
                sense,
                support,
                validity: kernel::structure::global_validity(),
            }
        };
        let one = kernel::structure::BinaryPolarity::One;
        let zero = kernel::structure::BinaryPolarity::Zero;
        let mut table = kernel::structure::CliqueTable::new();
        table.insert(record(
            xs.iter().take(3).map(|&x| lit(x, one)).collect(),
            kernel::structure::CliqueSense::ExactlyOne,
            None,
        ));
        table.insert(record(
            xs.iter().skip(3).take(2).map(|&x| lit(x, one)).collect(),
            kernel::structure::CliqueSense::AtMostOne,
            row_id,
        ));
        for (i, &xi) in xs.iter().enumerate() {
            for &xj in xs.iter().skip(i + 1).take(stride) {
                table.insert(record(
                    vec![lit(xi, one), lit(xj, zero)],
                    kernel::structure::CliqueSense::AtMostOne,
                    None,
                ));
            }
        }
        (ws, row_idx, table, clk)
    }

    #[test]
    fn row_clique_partition_matches_rescanning_oracle_and_charges_near_linear_work() {
        for stride in 1..=3_usize {
            // `(charged sub-ticks, row length)` per rung, compared by exact cross-multiplication.
            let mut rung_work: Vec<(u128, u128)> = Vec::new();
            let mut prev_work = 0_u64;
            for n in [100_usize, 1_000, 10_000] {
                let (ws, row_idx, table, mut clk) = precedence_knapsack_fixture(n, stride);
                let (col_cliques, coverage) =
                    clique::index_clique_columns(ws.boxes.len(), &table, None, &mut clk).unwrap();
                assert_eq!(coverage, clique::ColumnIndexCoverage::Indexed);
                let row = ws.rows.get(row_idx).unwrap();
                assert!(
                    row.orig_id.is_some(),
                    "self-support exclusion needs a row id"
                );

                let before = clk.spent_sub_ticks();
                let groups = clique::assign_row_clique_groups(
                    &ws,
                    row.orig_id,
                    &row.terms,
                    &col_cliques,
                    &table,
                    None,
                    &mut clk,
                )
                .unwrap();
                let work = clk.spent_sub_ticks().saturating_sub(before);

                // Disjoint groups of at least two terms that never use the row's own clique.
                let mut seen = vec![false; row.terms.len()];
                for grp in &groups {
                    assert!(grp.terms.len() >= 2);
                    assert_ne!(grp.c_idx, 1, "self-supported clique must be ignored");
                    for &(t_idx, _, _, _) in &grp.terms {
                        let slot = seen.get_mut(t_idx).unwrap();
                        assert!(!*slot);
                        *slot = true;
                    }
                }
                assert!(groups.iter().any(|g| g.c_idx == 0 && g.all_members_present));
                // The oracle is `O(cliques * terms)`; check it on the sizes where that is cheap.
                if n <= 1_000 {
                    assert_eq!(
                        group_views(&groups),
                        reference_group_views(&ws, row.orig_id, &row.terms, &col_cliques, &table)
                    );
                }

                assert!(work > prev_work, "charged work must grow with the row");
                prev_work = work;
                rung_work.push((u128::from(work), u128::try_from(n).unwrap()));
            }
            // Per-term work `w_i / n_i` may grow by at most 3x between any two rungs.
            for &(w_hi, n_hi) in &rung_work {
                for &(w_lo, n_lo) in &rung_work {
                    assert!(
                        w_hi * n_lo <= 3 * w_lo * n_hi,
                        "per-term work must stay near-linear across the ladder: {rung_work:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn row_clique_partition_and_index_stop_smoothly_on_expiry_or_cancellation() {
        let (ws, row_idx, table, mut clk) = precedence_knapsack_fixture(200, 2);
        let row = ws.rows.get(row_idx).unwrap();
        let (col_cliques, _) =
            clique::index_clique_columns(ws.boxes.len(), &table, None, &mut clk).unwrap();

        // An exhausted frame skips the row instead of partitioning it.
        {
            let mut frame = clk.push_frame_sub_ticks(0);
            let expired = frame.clock_mut();
            assert!(clique::index_clique_columns(ws.boxes.len(), &table, None, expired).is_none());
            assert!(
                clique::assign_row_clique_groups(
                    &ws,
                    row.orig_id,
                    &row.terms,
                    &col_cliques,
                    &table,
                    None,
                    expired,
                )
                .is_none()
            );
        }

        let cancel = clock::CancelToken::new();
        cancel.cancel();
        assert!(
            clique::index_clique_columns(ws.boxes.len(), &table, Some(&cancel), &mut clk).is_none()
        );
        assert!(
            clique::assign_row_clique_groups(
                &ws,
                row.orig_id,
                &row.terms,
                &col_cliques,
                &table,
                Some(&cancel),
                &mut clk,
            )
            .is_none()
        );

        // A table whose members lie outside the working columns indexes nothing.
        let (empty_cols, coverage) =
            clique::index_clique_columns(0, &table, None, &mut clk).unwrap();
        assert!(empty_cols.is_empty());
        assert_eq!(coverage, clique::ColumnIndexCoverage::Empty);
    }

    #[test]
    fn implication_graph_matches_ordered_map_adjacency_across_scaling_ladder() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: u32| -> u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((state >> 33) % u64::from(bound)).unwrap()
        };
        for k in 1_u32..=3 {
            for (nodes, edge_count) in [(4_u32, 6_usize), (40, 150), (400, 2_000)] {
                let nodes = nodes.saturating_mul(k);
                let edge_count = edge_count.saturating_mul(usize::try_from(k).unwrap());
                let mut edges = Vec::new();
                for _ in 0..edge_count {
                    edges.push((next(nodes), next(nodes)));
                }
                // Duplicates and self-loops must collapse exactly as the ordered-map form does.
                if let Some(&first) = edges.first() {
                    edges.push(first);
                    edges.push((first.0, first.0));
                }

                let mut reference: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
                for &(u, v) in &edges {
                    reference.entry(u).or_default().push(v);
                }
                for list in reference.values_mut() {
                    list.sort_unstable();
                    list.dedup();
                }
                let ref_bound = reference
                    .iter()
                    .flat_map(|(&u, nbrs)| core::iter::once(u).chain(nbrs.iter().copied()))
                    .max()
                    .map_or(0, |m| usize::try_from(m).unwrap() + 1);

                let graph = clique::ImplicationGraph::from_edges(edges);
                assert_eq!(graph.is_empty(), reference.is_empty());
                assert_eq!(graph.node_bound(), ref_bound);
                let ref_sources: Vec<u32> = reference.keys().copied().collect();
                assert_eq!(graph.sources(), ref_sources.as_slice());
                for u in 0..nodes.saturating_add(2) {
                    let expected = reference.get(&u).map_or(&[][..], Vec::as_slice);
                    assert_eq!(graph.neighbors(u), expected);
                    for v in 0..nodes.saturating_add(2) {
                        assert_eq!(graph.has_edge(u, v), expected.contains(&v));
                    }
                }
            }
        }
        let empty = clique::ImplicationGraph::from_edges(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.node_bound(), 0);
        assert!(empty.sources().is_empty());
        assert!(empty.neighbors(0).is_empty());
    }

    /// Deterministic generator for the cover-index fixtures.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next()).unwrap() % n.max(1)
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum WeightProfile {
        Geometric,
        Uniform,
        TwoLevel,
        Equal,
    }

    fn profile_weights(profile: WeightProfile, n: usize, rng: &mut Lcg) -> Vec<i64> {
        let mut geo = 4_000_i64;
        (0..n)
            .map(|i| match profile {
                WeightProfile::Geometric => {
                    geo = geo * 97 / 100 + 1;
                    geo
                }
                WeightProfile::Uniform => 1 + i64::try_from(rng.below(100)).unwrap(),
                WeightProfile::TwoLevel if i < n / 4 => 60 + i64::try_from(rng.below(5)).unwrap(),
                WeightProfile::TwoLevel => 15 + i64::try_from(rng.below(5)).unwrap(),
                WeightProfile::Equal => 10,
            })
            .collect()
    }

    /// `k` knapsack rows of `n` items over shared columns, a `>=` row and a row with negated
    /// terms, a duplicate of the first, packing rows over heavy prefixes (some subsuming stars),
    /// a partitioning row, cardinality rows, and continuous targets.
    struct StarFixture {
        prob: problem::Problem,
        /// Columns of each knapsack row, heaviest first.
        rows: Vec<Vec<problem::column::Id>>,
        targets: Vec<problem::column::Id>,
        row_ids: Vec<problem::constraint::Id>,
    }

    fn star_fixture(n: usize, k: usize, profile: WeightProfile, rng: &mut Lcg) -> StarFixture {
        linked_star_fixture(n, k, profile, 0, rng)
    }

    /// [`star_fixture`] plus `links` rows `z - 5 x_a - 5 x_b <= 0` per knapsack row over
    /// disjoint heavy pairs, each `z` a fresh target.
    fn linked_star_fixture(
        n: usize,
        k: usize,
        profile: WeightProfile,
        links: usize,
        rng: &mut Lcg,
    ) -> StarFixture {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let shared: Vec<_> = (0..n + n / 2).map(|_| b.add_binary().unwrap()).collect();
        let complement: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
        let negated: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
        let targets: Vec<_> = (0..2).map(|_| b.add_continuous(0, 100).unwrap()).collect();
        let mut rows = Vec::new();
        let mut row_ids = Vec::new();
        let mut first_row = None;
        // `k` `<=` rows share columns; a `>=` row and a row with negated terms get their own,
        // since their conflicts on `x = 0` literals would contradict the packing rows.
        for r in 0..k + 2 {
            let mut cols = match r.checked_sub(k) {
                None => shared.clone(),
                Some(0) => complement.clone(),
                Some(_) => negated.clone(),
            };
            for i in (1..cols.len()).rev() {
                cols.swap(i, rng.below(i + 1));
            }
            cols.truncate(n);
            let mut w = profile_weights(profile, n, rng);
            w.sort_unstable_by(|a, b| b.cmp(a));
            let w1 = *w.get(1).unwrap();
            let cap = w1 + *w.get(n / 3).unwrap() + i64::try_from(rng.below(3)).unwrap();
            let total: i64 = w.iter().sum();
            // Negating a term and shifting the bound moves its conflicts to `x = 0`.
            let negate = |i: usize| r == k + 1 && i % 4 == 1;
            let shift: i64 = (0..n)
                .filter(|&i| negate(i))
                .map(|i| *w.get(i).unwrap())
                .sum();
            let terms: Vec<_> = cols
                .iter()
                .zip(&w)
                .enumerate()
                .map(|(i, (&c, &a))| (c, if negate(i) { -a } else { a }))
                .collect();
            let range = if r == k {
                // sum w (1 - x) <= cap  <=>  sum w x >= total - cap.
                domain::Range::AtLeast(total - cap)
            } else {
                domain::Range::AtMost(cap - shift)
            };
            if first_row.is_none() {
                first_row = Some((terms.clone(), range));
            }
            row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
            rows.push(cols);
        }
        let (terms, range) = first_row.unwrap();
        row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
        // Packing rows over heavy prefixes of the shared rows, plus one partitioning row.
        for (r, cols) in rows.iter().take(k).enumerate() {
            for extra in 0..3 {
                let heavy = 1 + rng.below(n / 2 + 1);
                let mut set: Vec<_> = cols.iter().take(heavy).copied().collect();
                set.push(*cols.get(rng.below(n)).unwrap());
                set.sort_unstable();
                set.dedup();
                if set.len() < 2 {
                    continue;
                }
                let range = if r == 0 && extra == 0 {
                    domain::Range::Equal(1)
                } else {
                    domain::Range::AtMost(1)
                };
                let terms = set.iter().map(|&c| (c, 1)).collect();
                row_ids.push(b.add_linear_domain(terms, range, tag).unwrap());
            }
            let card: Vec<_> = cols.iter().rev().take(3).copied().collect();
            row_ids.push(
                b.add_cardinality(card, problem::constraint::CardinalitySense::AtMost, 1, tag)
                    .unwrap(),
            );
        }
        let mut targets = targets;
        for cols in rows.iter().take(k) {
            for pair in cols.chunks(2).take(links) {
                let z = b.add_continuous(0, 100).unwrap();
                let mut terms = vec![(z, 1)];
                terms.extend(pair.iter().map(|&c| (c, -5)));
                row_ids.push(
                    b.add_linear_domain(terms, domain::Range::AtMost(0), tag)
                        .unwrap(),
                );
                targets.push(z);
            }
        }
        let all = shared.iter().chain(&complement).chain(&negated);
        b.objective(all.map(|&c| (c, 1)).collect()).unwrap();
        StarFixture {
            prob: b.build().unwrap(),
            rows,
            targets,
            row_ids,
        }
    }

    /// Occurrences of column `col` among the sorted members of `rec`.
    fn column_count(rec: &kernel::structure::CliqueRecord, col: u32) -> usize {
        rec.members.iter().filter(|m| m.column.get() == col).count()
    }

    /// Exhaustive scan of [`clique::CoverSearch::covering_clique`].
    fn oracle_cover(
        cliques: &kernel::structure::CliqueTable,
        row_id: problem::constraint::Id,
        target: u32,
        terms: &[(u32, i64)],
    ) -> Option<usize> {
        let mut best: Option<(clique::CoverKey, std::cmp::Reverse<usize>)> = None;
        for (c_idx, rec) in cliques.records().iter().enumerate() {
            if rec.support == Some(row_id)
                || column_count(rec, target) > 0
                || terms.iter().any(|&(c, _)| column_count(rec, c) != 1)
            {
                continue;
            }
            let cand = (
                clique::cover_key(rec, terms.len(), 0),
                std::cmp::Reverse(c_idx),
            );
            best = best.max(Some(cand));
        }
        best.map(|(_, std::cmp::Reverse(c_idx))| c_idx)
    }

    /// Exhaustive scan of [`clique::CoverSearch::leave_one_out_cover`].
    fn oracle_leave_one_out(
        cliques: &kernel::structure::CliqueTable,
        row_id: problem::constraint::Id,
        terms: &[(u32, i64)],
    ) -> Option<(u32, usize)> {
        let mut best: Option<(clique::CoverKey, std::cmp::Reverse<(usize, u32)>)> = None;
        for (c_idx, rec) in cliques.records().iter().enumerate() {
            if rec.support == Some(row_id) || terms.iter().any(|&(c, _)| column_count(rec, c) > 1) {
                continue;
            }
            let missing: Vec<_> = terms
                .iter()
                .filter(|&&(c, _)| column_count(rec, c) == 0)
                .collect();
            let &[&(t, a)] = missing.as_slice() else {
                continue;
            };
            let key = clique::cover_key(rec, terms.len() - 1, a.unsigned_abs());
            best = best.max(Some((key, std::cmp::Reverse((c_idx, t)))));
        }
        best.map(|(_, std::cmp::Reverse((c_idx, t)))| (t, c_idx))
    }

    /// Distinct columns of `row`, biased toward its heavy prefix.
    fn sample_terms(row: &[problem::column::Id], len: usize, rng: &mut Lcg) -> Vec<(u32, i64)> {
        let mut cols: Vec<u32> = Vec::new();
        for _ in 0..4 * len {
            if cols.len() == len {
                break;
            }
            let span = rng.below(row.len()) + 1;
            let pos = rng.below(span);
            let c = row.get(pos).unwrap().get();
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        cols.sort_unstable();
        cols.iter()
            .map(|&c| (c, 1 + i64::try_from(rng.below(4)).unwrap()))
            .collect()
    }

    #[test]
    fn star_family_cover_matches_exhaustive_oracle_across_ladder() {
        let mut rng = Lcg(7);
        let (mut family_hits, mut subsumed_stars, mut queries) = (0_usize, 0_usize, 0_usize);
        let (mut models, mut plain_hits) = (0_usize, 0_usize);
        for n in [4_usize, 16, 64, 256] {
            for profile in [
                WeightProfile::Geometric,
                WeightProfile::Uniform,
                WeightProfile::TwoLevel,
                WeightProfile::Equal,
            ] {
                for k in [1_usize, 2, 3] {
                    let fx = star_fixture(n, k, profile, &mut rng);
                    let mut clk = test_clock();
                    let mut ws = working::Working::from_problem(&fx.prob, None, &mut clk).unwrap();
                    let analysis =
                        clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
                    models += 1;
                    let cliques = &analysis.cliques;
                    let owned: std::collections::BTreeSet<usize> = analysis
                        .cover
                        .families
                        .iter()
                        .flat_map(|f| f.primary.iter().chain(f.stars.iter().flatten()))
                        .copied()
                        .collect();
                    subsumed_stars += analysis
                        .cover
                        .families
                        .iter()
                        .map(|f| f.stars.iter().filter(|s| s.is_none()).count())
                        .sum::<usize>();
                    let mut ids = fx.row_ids.clone();
                    ids.push(problem::constraint::Id::new(u32::MAX - 1));
                    for q in 0..120 {
                        let row = fx.rows.get(q % fx.rows.len()).unwrap();
                        let row_id = *ids.get(rng.below(ids.len())).unwrap();
                        let search = clique::CoverSearch {
                            row_id,
                            cliques,
                            index: &analysis.cover,
                        };
                        let ctx = format!("n={n} {profile:?} k={k} q={q}");

                        let terms = sample_terms(row, 2 + q % 3, &mut rng);
                        let target = if q % 2 == 0 {
                            fx.targets.get(q % fx.targets.len()).unwrap().get()
                        } else {
                            row.get(rng.below(row.len())).unwrap().get()
                        };
                        if terms.len() >= 2 && terms.iter().all(|&(c, _)| c != target) {
                            let found = search.covering_clique(target, &terms, &mut clk);
                            assert_eq!(
                                found,
                                oracle_cover(cliques, row_id, target, &terms),
                                "{ctx}"
                            );
                            family_hits += usize::from(found.is_some_and(|c| owned.contains(&c)));
                            plain_hits += usize::from(found.is_some_and(|c| !owned.contains(&c)));
                            queries += 1;
                        }

                        let terms = sample_terms(row, 3 + q % 3, &mut rng);
                        if terms.len() >= 3 {
                            let found = search.leave_one_out_cover(&terms, None, &mut clk);
                            assert_eq!(
                                found,
                                oracle_leave_one_out(cliques, row_id, &terms),
                                "{ctx}"
                            );
                            family_hits +=
                                usize::from(found.is_some_and(|(_, c)| owned.contains(&c)));
                            plain_hits +=
                                usize::from(found.is_some_and(|(_, c)| !owned.contains(&c)));
                            queries += 1;
                        }
                    }
                }
            }
        }
        // The ladder must exercise family answers and stars lost to subsumption.
        assert_eq!(models, 48);
        assert!(
            family_hits > 0 && plain_hits > 0,
            "{family_hits}/{plain_hits}/{queries}"
        );
        assert!(subsumed_stars > 0);
    }

    #[test]
    fn star_family_cover_charge_is_sublinear_in_family_size() {
        // `sum (2n - i) x_i <= 3n`: items below `n / 2` pairwise conflict and tail item `k`
        // reaches `n - k - 1`, so item 0 sits in about `n / 2` stars. A scan of its cliques grows
        // with `n`; the family lookup grows with `log n`.
        let mut charges = Vec::new();
        for n in [16_i64, 64, 256, 1024] {
            let mut b = problem::builder::Builder::new();
            let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
            let target = b.add_continuous(0, 100).unwrap();
            let terms = cols.iter().zip(0..).map(|(&c, i)| (c, 2 * n - i)).collect();
            b.add_linear_domain(terms, domain::Range::AtMost(3 * n), tag)
                .unwrap();
            b.objective(cols.iter().map(|&c| (c, 1)).collect()).unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
            let col = |i: usize| cols.get(i).unwrap().get();
            let degree = analysis
                .cliques
                .cliques_of(cols.first().copied().unwrap())
                .len();
            assert!(
                degree * 2 >= usize::try_from(n).unwrap() - 2,
                "n={n}: {degree}"
            );
            let cutoff = analysis.cover.families.first().unwrap().cutoff;

            let search = clique::CoverSearch {
                row_id: problem::constraint::Id::new(u32::MAX - 1),
                cliques: &analysis.cliques,
                index: &analysis.cover,
            };
            let pair = [(col(0), 1), (col(1), 1)];
            let triple = [(col(0), 1), (col(1), 2), (col(cutoff + 1), 3)];
            let before = clk.spent_sub_ticks();
            let cover = search.covering_clique(target.get(), &pair, &mut clk);
            let loo = search.leave_one_out_cover(&triple, None, &mut clk);
            charges.push((n, clk.spent_sub_ticks() - before));
            let row_id = search.row_id;
            assert_eq!(
                cover,
                oracle_cover(&analysis.cliques, row_id, target.get(), &pair)
            );
            assert_eq!(
                loo,
                oracle_leave_one_out(&analysis.cliques, row_id, &triple)
            );
            assert!(cover.is_some() && loo.is_some(), "n={n}");
        }
        let (n0, c0) = *charges.first().unwrap();
        let log = |n: i64| u64::try_from(clique::ceil_log2(usize::try_from(n).unwrap())).unwrap();
        for &(n, c) in &charges {
            assert!(c * log(n0) <= c0 * log(n), "n={n}: {c} vs n={n0}: {c0}");
        }
    }

    #[test]
    fn gub_link_count_is_monotone_in_frame_without_cliff() {
        for k in [1_usize, 2, 3] {
            let mut rng = Lcg(23);
            let links = 4;
            let fx = linked_star_fixture(48, k, WeightProfile::Geometric, links, &mut rng);
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&fx.prob, None, &mut clk).unwrap();
            let analysis = clique::run(&mut ws, space::Acceptance::Every, None, &mut clk).unwrap();
            let count_links = |clk: &mut clock::DetClock| {
                let mut gubs = kernel::structure::GubTable::new();
                clique::extract_gub_links(
                    &ws,
                    &analysis.cliques,
                    &analysis.cover,
                    &mut gubs,
                    kernel::structure::global_validity(),
                    None,
                    clk,
                );
                gubs.links()
                    .iter()
                    .filter(|g| fx.targets.contains(&g.target))
                    .count()
            };
            let mut clk = test_clock();
            let full = count_links(&mut clk);
            let cost = clk.spent_sub_ticks();
            assert_eq!(full, k * links, "k={k}");

            // Rows are linked in order and completed links are kept, so a larger frame never
            // finds fewer links.
            let mut last = 0;
            for share in [1_u64, 2, 4, 8, 16, 32, 64] {
                let mut clk = test_clock();
                let mut frame = clk.push_frame_sub_ticks(cost * share / 64);
                let found = count_links(frame.clock_mut());
                assert!(found >= last, "k={k} share={share}: {found} < {last}");
                last = found;
            }
            assert_eq!(last, full, "k={k}");
        }
    }

    #[test]
    fn tighten_row_coefficients_avoids_duplicate_sweep_zero_clock_charge_ladder() {
        for &len in &[16_usize, 64, 256] {
            let mut b = problem::builder::Builder::new();
            let mut cols = Vec::with_capacity(len);
            for _ in 0..len {
                cols.push(b.add_binary().unwrap());
            }
            let (Some(&c0), Some(&c1)) = (cols.first(), cols.get(1)) else {
                panic!("expected at least 2 columns");
            };
            b.add_linear_domain(
                vec![(c0, 1), (c1, 1)],
                domain::Range::AtMost(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .unwrap();
            let row_terms: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
            b.add_linear_domain(
                row_terms,
                domain::Range::AtMost(i64::try_from(len).unwrap()),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .unwrap();
            let prob = b.build().unwrap();

            let mut ws_clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut ws_clk).unwrap();

            let mut cliques = kernel::structure::CliqueTable::new();
            let _ = cliques.insert(kernel::structure::CliqueRecord {
                members: vec![
                    kernel::structure::BinaryLiteral {
                        column: c0,
                        polarity: kernel::structure::BinaryPolarity::One,
                    },
                    kernel::structure::BinaryLiteral {
                        column: c1,
                        polarity: kernel::structure::BinaryPolarity::One,
                    },
                ],
                sense: kernel::structure::CliqueSense::AtMostOne,
                support: None,
                validity: kernel::structure::global_validity(),
            });
            let mut col_cliques = vec![Vec::new(); len];
            if let Some(list) = col_cliques.first_mut() {
                list.push((0, kernel::structure::BinaryPolarity::One));
            }
            if let Some(list) = col_cliques.get_mut(1) {
                list.push((0, kernel::structure::BinaryPolarity::One));
            }

            let mut clk = test_clock();
            let before = clk.spent_sub_ticks();
            let changed = clique::tighten_row_coefficients(
                &mut ws,
                1,
                &col_cliques,
                &cliques,
                None,
                &mut clk,
            );
            assert!(!changed, "len={len}");
            let spent = clk.spent_sub_ticks().saturating_sub(before);

            let mut expected_clk = test_clock();
            expected_clk.record(
                clock::CounterFamily::Detection,
                u64::try_from(len.div_ceil(8).saturating_add(5)).unwrap(),
            );
            assert_eq!(spent, expected_clk.spent_sub_ticks(), "len={len}");
        }
    }
}
