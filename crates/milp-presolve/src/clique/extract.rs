//! Two-variable implication extraction and linear clique discovery.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::cover_index;
use super::extract_cards;
use crate::{math, working};

pub(super) struct LinearImplicationCtx<'a> {
    pub(super) adj: &'a mut Vec<(u32, u32)>,
    pub(super) implications: &'a mut kernel::structure::ImplicationTable,
    pub(super) seen_imps: &'a mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    pub(super) root_val: milp_core::space::validity::Validity,
}

pub(super) struct ScalarBoundEdgeSpec {
    pub(super) trigger: kernel::trail::Literal,
    pub(super) var: u32,
    pub(super) a_var: i64,
    pub(super) bounds: (Option<i128>, Option<i128>),
    pub(super) support: Option<problem::constraint::Id>,
    pub(super) validity: milp_core::space::validity::Validity,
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
                        cover_index::push_unique_implication(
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
                        cover_index::push_unique_implication(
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

pub(super) fn record_scalar_bound_implications(
    ws: &working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    seen_imps: &mut BTreeSet<(u32, domain::Side, i64, u32, domain::Side, i64)>,
    spec: ScalarBoundEdgeSpec,
) {
    let var_idx = spec.var as usize;
    let (Some(&b), Some(&o), Some(&k)) = (
        ws.cols.boxes.get(var_idx),
        ws.cols.opens.get(var_idx),
        ws.cols.kinds.get(var_idx),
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
        cover_index::push_unique_implication(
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
        cover_index::push_unique_implication(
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
                raw.push(super::RawClique {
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
                raw.push(super::RawClique {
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
            let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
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
                extract_cards::emit_knapsack_cliques(
                    &bin_terms,
                    norm_rhs,
                    extract_cards::KnapsackRowMeta {
                        orig_id: row.orig_id,
                        linear_row_idx: r_idx,
                        flip_polarity: false,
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
                extract_cards::emit_knapsack_cliques(
                    &bin_terms,
                    norm_rhs,
                    extract_cards::KnapsackRowMeta {
                        orig_id: row.orig_id,
                        linear_row_idx: r_idx,
                        flip_polarity: true,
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
}
