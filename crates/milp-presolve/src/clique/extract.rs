//! Two-variable implication extraction and linear clique discovery.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, util};
use milp_model::kernel;

use super::{bin_imps, cover_index, extract_cards};
use crate::{math, pacer, working};

pub(super) struct LinearImplicationCtx<'a> {
    pub(super) adj: &'a mut Vec<(u32, u32)>,
    pub(super) implications: &'a mut kernel::structure::ImplicationTable,
    pub(super) seen_imps: &'a mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    pub(super) root_val: milp_core::space::validity::Validity,
}

impl LinearImplicationCtx<'_> {
    /// Records `trigger => dst = value` between binary literal node `trigger` and binary column
    /// `dst`, together with its contrapositive graph edge.
    fn push_binary(
        &mut self,
        trigger: u32,
        dst: u32,
        value: i64,
        support: Option<problem::constraint::Id>,
    ) {
        let dst_node = binary_node(dst, value);
        self.adj.push((trigger, dst_node));
        self.adj.push((dst_node ^ 1, trigger ^ 1));
        cover_index::push_unique_implication(
            self.implications,
            self.seen_imps,
            kernel::structure::ImplicationEdge {
                trigger: bin_imps::node_to_trail(trigger),
                implied: bin_imps::node_to_trail(dst_node),
                support,
                validity: self.root_val,
            },
        );
    }

    /// Records the bounds that binary node `trigger` implies on `var` through
    /// `lower <= a_var * var <= upper`.
    fn push_scalar_bounds(
        &mut self,
        ws: &working::Working,
        trigger: u32,
        (var, a_var): (u32, i64),
        (lower, upper): (Option<i128>, Option<i128>),
        support: Option<problem::constraint::Id>,
    ) {
        let var_idx = var as usize;
        let (Some(&b), Some(&o), Some(&k)) = (
            ws.cols.boxes.get(var_idx),
            ws.cols.opens.get(var_idx),
            ws.cols.kinds.get(var_idx),
        ) else {
            return;
        };
        let is_int = matches!(k, problem::column::Integrality::Integer);
        let a_w = i128::from(a_var);
        let mut push = |implied| {
            cover_index::push_unique_implication(
                self.implications,
                self.seen_imps,
                kernel::structure::ImplicationEdge {
                    trigger: bin_imps::node_to_trail(trigger),
                    implied,
                    support,
                    validity: self.root_val,
                },
            );
        };
        let col = problem::column::Id::new(var);

        let (lb_num, ub_num) = if a_var > 0 {
            (lower, upper)
        } else {
            (upper, lower)
        };
        if let Some(num) = lb_num
            && let Some(raw_lb) = if is_int {
                util::ceil_div_i128(num, a_w)
            } else {
                util::floor_div_i128(num, a_w)
            }
            && domain::Bounds::admits(raw_lb)
            && let Ok(val) = i64::try_from(raw_lb)
            && (o.lower_open || val > b.lower())
        {
            push(kernel::trail::Literal::lower(col, val));
        }
        if let Some(num) = ub_num
            && let Some(raw_ub) = if is_int {
                util::floor_div_i128(num, a_w)
            } else {
                util::ceil_div_i128(num, a_w)
            }
            && domain::Bounds::admits(raw_ub)
            && let Ok(val) = i64::try_from(raw_ub)
            && (o.upper_open || val < b.upper())
        {
            push(kernel::trail::Literal::upper(col, val));
        }
    }
}

/// Implication graph node of binary literal `slot = value`.
const fn binary_node(slot: u32, value: i64) -> u32 {
    let base = slot.saturating_mul(2);
    if value == 1 { base } else { base | 1 }
}

pub(super) fn populate_two_var_linear_implications(
    ws: &working::Working,
    ctx: &mut LinearImplicationCtx<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for row in &ws.form.rows {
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
                    let trigger = binary_node(src, v_src);
                    match (ok0, ok1) {
                        // `src == v_src` is infeasible, so it implies its own negation.
                        (false, false) => ctx.adj.push((trigger, trigger ^ 1)),
                        (false, true) => ctx.push_binary(trigger, dst, 1, row.orig_id),
                        (true, false) => ctx.push_binary(trigger, dst, 0, row.orig_id),
                        (true, true) => {}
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
                ctx.push_scalar_bounds(
                    ws,
                    binary_node(bin, v_bin),
                    (var, a_var),
                    (rem_lo, rem_hi),
                    row.orig_id,
                );
            }
        }
    }
}

/// Records unit implications of native binary indicators: `lit == active => x_j` bound or value.
pub(super) fn populate_indicator_implications(
    ws: &working::Working,
    ctx: &mut LinearImplicationCtx<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for ind in &ws.form.indicators {
        if pacer::interrupted(cancel, clock) {
            break;
        }
        if !ind.live || !ind.mode.includes_if() || !ws.is_binary(ind.literal) {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);
        let &[(target, a)] = ind.terms.as_slice() else {
            continue;
        };
        if a == 0 {
            continue;
        }
        let trigger = binary_node(ind.literal, ind.active_on.value());
        if !ws.is_binary(target) {
            let bounds = (ind.lower, ind.upper);
            ctx.push_scalar_bounds(ws, trigger, (target, a), bounds, ind.orig_id);
            continue;
        }
        if let (Some(lo), Some(hi)) = (ind.lower, ind.upper) {
            let zero_ok = 0 >= lo && 0 <= hi;
            let one_ok = i128::from(a) >= lo && i128::from(a) <= hi;
            if zero_ok != one_ok {
                ctx.push_binary(trigger, target, i64::from(one_ok), ind.orig_id);
            }
        }
    }
}

/// Builds the clique of an all-unit binary row that is a packing in its literals or, when
/// `lower` demands all but one term, in their complements.
fn unit_row_clique(r_idx: usize, row: &working::WorkingRow) -> Option<super::RawClique> {
    let neg_count =
        i128::try_from(row.terms.iter().filter(|&&(_, a)| a < 0).count()).unwrap_or(i128::MAX);
    let total_i128 = i128::try_from(row.terms.len()).unwrap_or(i128::MAX);
    let shifted_hi = row.upper.and_then(|u| u.checked_add(neg_count));
    let shifted_lo = row.lower.and_then(|l| l.checked_add(neg_count));
    let (flip, exact, one_sided) = if shifted_hi == Some(1) {
        (false, shifted_lo == Some(1), row.lower.is_none())
    } else {
        let target_lo = total_i128.checked_sub(1)?;
        if shifted_lo != Some(target_lo) {
            return None;
        }
        (true, shifted_hi == Some(target_lo), row.upper.is_none())
    };
    let mut members: Vec<_> = row
        .terms
        .iter()
        .map(|&(s, a)| extract_cards::signed_literal(s, (a > 0) != flip))
        .collect();
    members.sort_unstable();
    members.dedup();
    Some(super::RawClique {
        members,
        sense: if exact {
            kernel::structure::CliqueSense::ExactlyOne
        } else {
            kernel::structure::CliqueSense::AtMostOne
        },
        orig_id: row.orig_id,
        linear_row_idx: Some(r_idx),
        pure_at_most_one: one_sided && !exact,
        family: None,
    })
}

pub(super) fn extract_linear_cliques(
    ws: &working::Working,
    raw: &mut Vec<super::RawClique>,
    index: &mut cover_index::CoverIndex,
    star_budget: &mut usize,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) {
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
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
            raw.extend(unit_row_clique(r_idx, row));
            continue;
        }

        // General knapsack & mixed binary + bounded cliques on both `<=` (`row.upper`) and `>=` (`row.lower`).
        let (bin_terms, rest): (Vec<_>, Vec<_>) = row
            .terms
            .iter()
            .copied()
            .filter(|&(_, a)| a != 0)
            .partition(|&(s, _)| ws.is_binary(s));
        if bin_terms.len() < 2 {
            continue;
        }
        let Some(span) = math::Span::over(&rest, &ws.cols.boxes, &ws.cols.opens) else {
            continue;
        };
        let upper_cap = (span.open_least == 0)
            .then(|| row.upper?.checked_sub(span.least))
            .flatten();
        let lower_cap = (span.open_most == 0)
            .then(|| span.most.checked_sub(row.lower?))
            .flatten();
        for (cap, flip_polarity) in [(upper_cap, false), (lower_cap, true)] {
            // Complementing every negative literal weight shifts the capacity by its magnitude.
            let Some(norm_rhs) = cap.and_then(|cap| {
                let complemented = bin_terms
                    .iter()
                    .filter(|&&(_, a)| (a > 0) == flip_polarity)
                    .try_fold(0_i128, |acc, &(_, a)| acc.checked_add(i128::from(a).abs()))?;
                cap.checked_add(complemented)
            }) else {
                continue;
            };
            if norm_rhs <= 0 {
                continue;
            }
            extract_cards::emit_knapsack_cliques(
                &bin_terms,
                norm_rhs,
                extract_cards::KnapsackRowMeta {
                    orig_id: row.orig_id,
                    linear_row_idx: r_idx,
                    flip_polarity,
                },
                &mut extract_cards::CliqueSink {
                    raw,
                    index,
                    star_budget,
                },
                cancel,
                clock,
            );
        }
    }
}
