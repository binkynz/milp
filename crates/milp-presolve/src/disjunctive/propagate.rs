//! Branch propagation loop and row-bound implied tightening for [`super::SparseBranchEngine`].

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::super::{disjunctive_eval, math, working};

impl super::SparseBranchEngine {
    /// Probes tentative assumption `col = val` using `O(deg)` watched/residual propagation
    /// across linear rows (arbitrary length), native indicators, native cardinalities, and
    /// implication edges.
    pub fn probe_branch(
        &mut self,
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        col: u32,
        val: i64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> super::BranchOutcome {
        self.begin_branch();
        if self
            .cols
            .tighten_branch_col(ws, col, domain::Side::Lower, val)
            .is_none()
            || self
                .cols
                .tighten_branch_col(ws, col, domain::Side::Upper, val)
                .is_none()
        {
            return super::BranchOutcome::Infeasible { witness: None };
        }

        let mut head = 0_usize;
        while let Some(&c_slot) = self.cols.queue.get(head) {
            head = head.saturating_add(1);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return super::BranchOutcome::Interrupted;
            }
            let c_idx = c_slot as usize;
            let Some((old_box, new_box)) = self.cols.flush_col(ws, c_slot) else {
                continue;
            };
            let (new_lo, new_hi, new_lo_o, new_hi_o) = new_box.as_tuple();

            // 1. Direct binary implication edges.
            if !new_lo_o && !new_hi_o && new_lo == new_hi {
                let cid = problem::column::Id::new(c_slot);
                for &edge_idx in implications.edges_of(cid) {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return super::BranchOutcome::Interrupted;
                    }
                    let Some(edge) = implications.edges().get(edge_idx) else {
                        continue;
                    };
                    if edge.trigger.value == new_lo {
                        clock.record(clock::CounterFamily::Propagation, 1);
                        if self
                            .cols
                            .tighten_branch_col(
                                ws,
                                edge.implied.column.get(),
                                edge.implied.side,
                                edge.implied.value,
                            )
                            .is_none()
                        {
                            return super::BranchOutcome::Infeasible {
                                witness: edge.support,
                            };
                        }
                    }
                }
            }

            // 2. O(deg) incremental residual activity updates on incident linear rows (NO row length cap!).
            if let Some(inc_rows) = ws.inc.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return super::BranchOutcome::Interrupted;
                    }
                    let Some(row) = ws.form.rows.get(r_idx) else {
                        continue;
                    };
                    if !row.live {
                        continue;
                    }
                    let Some(coeff) = row
                        .terms
                        .binary_search_by_key(&c_slot, |&(s, _)| s)
                        .ok()
                        .and_then(|pos| row.terms.get(pos))
                        .map(|&(_, a)| a)
                    else {
                        continue;
                    };
                    let Some(mut span) = self.ensure_row_span(r_idx) else {
                        continue;
                    };
                    if !disjunctive_eval::apply_coeff_delta(
                        &mut span,
                        coeff,
                        old_box.as_tuple(),
                        new_box.as_tuple(),
                    ) {
                        continue;
                    }
                    self.rows.update(r_idx, span);
                    clock.record(clock::CounterFamily::Propagation, 1);

                    if span.is_infeasible(row.lower, row.upper) {
                        return super::BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }

                    // Propagate tight slacks across arbitrary row lengths!
                    if !self.propagate_row_bounds(
                        ws,
                        disjunctive_eval::RowSpec {
                            terms: row.terms.as_slice(),
                            lower: row.lower,
                            upper: row.upper,
                        },
                        span,
                        clock,
                    ) {
                        return super::BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }
                }
            }

            // 3. Native indicator triggers & payload contrapositives across arbitrary row lengths!
            if !new_lo_o
                && !new_hi_o
                && new_lo == new_hi
                && let Some(lit_inds) = ws.inc.ind_lit_inc.get(c_idx)
            {
                for &i_idx in lit_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return super::BranchOutcome::Interrupted;
                    }
                    let Some(ind) = ws.form.indicators.get(i_idx) else {
                        continue;
                    };
                    if !ind.live {
                        continue;
                    }
                    let row_spec = disjunctive_eval::RowSpec {
                        terms: &ind.terms,
                        lower: ind.lower,
                        upper: ind.upper,
                    };
                    if ind.active_on.matches_i64(new_lo) && ind.mode.includes_if() {
                        if let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                        {
                            clock.record(
                                clock::CounterFamily::Propagation,
                                u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                            );
                            if span.is_infeasible(ind.lower, ind.upper) {
                                return super::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                            if !self.propagate_row_bounds(ws, row_spec, span, clock)
                                || !disjunctive_eval::check_activated_indicator_against_rows(
                                    self.cols.boxes_view(ws),
                                    row_spec,
                                    cancel,
                                    clock,
                                )
                            {
                                return super::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        }
                    } else if !ind.active_on.matches_i64(new_lo)
                        && ind.mode.includes_only_if()
                        && let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                        && span.always_satisfied(ind.lower, ind.upper)
                    {
                        return super::BranchOutcome::Infeasible {
                            witness: ind.orig_id,
                        };
                    }
                }
            }

            if let Some(pay_inds) = ws.inc.ind_pay_inc.get(c_idx) {
                for &i_idx in pay_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return super::BranchOutcome::Interrupted;
                    }
                    let Some(ind) = ws.form.indicators.get(i_idx) else {
                        continue;
                    };
                    if !ind.live {
                        continue;
                    }
                    let row_spec = disjunctive_eval::RowSpec {
                        terms: &ind.terms,
                        lower: ind.lower,
                        upper: ind.upper,
                    };
                    let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                    else {
                        continue;
                    };
                    clock.record(
                        clock::CounterFamily::Propagation,
                        u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                    );
                    if span.is_infeasible(ind.lower, ind.upper) && ind.mode.includes_if() {
                        // Active payload impossible -> force literal OFF!
                        let off = ind.active_on.other().value();
                        if self
                            .cols
                            .tighten_branch_col(ws, ind.literal, domain::Side::Lower, off)
                            .is_none()
                            || self
                                .cols
                                .tighten_branch_col(ws, ind.literal, domain::Side::Upper, off)
                                .is_none()
                        {
                            return super::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    } else if span.always_satisfied(ind.lower, ind.upper)
                        && ind.mode.includes_only_if()
                    {
                        let on = ind.active_on.value();
                        if self
                            .cols
                            .tighten_branch_col(ws, ind.literal, domain::Side::Lower, on)
                            .is_none()
                            || self
                                .cols
                                .tighten_branch_col(ws, ind.literal, domain::Side::Upper, on)
                                .is_none()
                        {
                            return super::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    } else if let Some((lit_lo, lit_hi, false, false)) =
                        self.cols.cur_box(ws, ind.literal)
                        && lit_lo == lit_hi
                        && ind.active_on.matches_i64(lit_lo)
                        && ind.mode.includes_if()
                    {
                        if span.is_infeasible(ind.lower, ind.upper) {
                            return super::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                        if !self.propagate_row_bounds(ws, row_spec, span, clock)
                            || !disjunctive_eval::check_activated_indicator_against_rows(
                                self.cols.boxes_view(ws),
                                row_spec,
                                cancel,
                                clock,
                            )
                        {
                            return super::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }
            }

            // 4. Native cardinality constraint propagation (`AtMost`, `AtLeast`, `Equal`).
            if let Some(cards) = ws.inc.card_inc.get(c_idx) {
                for &k_idx in cards {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return super::BranchOutcome::Interrupted;
                    }
                    let Some(card) = ws.form.cardinalities.get(k_idx) else {
                        continue;
                    };
                    if !card.live {
                        continue;
                    }
                    clock.record(
                        clock::CounterFamily::Propagation,
                        u64::try_from(card.columns.len().div_ceil(8).max(1)).unwrap_or(1),
                    );
                    let mut ones = 0_u32;
                    let mut free_cols = Vec::new();
                    for &member in &card.columns {
                        if let Some((mlo, mhi, false, false)) = self.cols.cur_box(ws, member) {
                            if mlo == 1 && mhi == 1 {
                                ones = ones.saturating_add(1);
                            } else if mlo == 0 && mhi == 1 {
                                free_cols.push(member);
                            }
                        }
                    }
                    let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
                    match card.sense {
                        problem::constraint::CardinalitySense::AtMost => {
                            if ones > card.rhs {
                                return super::BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .cols
                                        .tighten_branch_col(ws, m, domain::Side::Upper, 0)
                                        .is_none()
                                    {
                                        return super::BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                        problem::constraint::CardinalitySense::AtLeast => {
                            if ones.saturating_add(free_u32) < card.rhs {
                                return super::BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones.saturating_add(free_u32) == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .cols
                                        .tighten_branch_col(ws, m, domain::Side::Lower, 1)
                                        .is_none()
                                    {
                                        return super::BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                        problem::constraint::CardinalitySense::Equal => {
                            if ones > card.rhs || ones.saturating_add(free_u32) < card.rhs {
                                return super::BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .cols
                                        .tighten_branch_col(ws, m, domain::Side::Upper, 0)
                                        .is_none()
                                    {
                                        return super::BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            } else if ones.saturating_add(free_u32) == card.rhs
                                && !free_cols.is_empty()
                            {
                                for m in free_cols {
                                    if self
                                        .cols
                                        .tighten_branch_col(ws, m, domain::Side::Lower, 1)
                                        .is_none()
                                    {
                                        return super::BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let changes: Vec<super::BranchChange> = self
            .cols
            .touched_cols
            .iter()
            .filter_map(|&slot| {
                let (lo, hi, false, false) = self.cols.cur_box(ws, slot)? else {
                    return None;
                };
                Some(super::BranchChange {
                    col: slot,
                    lower: lo,
                    upper: hi,
                })
            })
            .collect();

        super::BranchOutcome::Feasible { changes }
    }

    fn propagate_row_bounds(
        &mut self,
        ws: &working::Working,
        row: disjunctive_eval::RowSpec<'_>,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut implied = std::mem::take(&mut self.refresh.implied_buf);
        disjunctive_eval::collect_row_implied(
            self.cols.boxes_view(ws),
            row,
            span,
            &mut implied,
            clock,
        );
        let mut ok = true;
        for i in 0..implied.len() {
            let Some(&(col, side, val)) = implied.get(i) else {
                continue;
            };
            if self.cols.tighten_branch_col(ws, col, side, val).is_none() {
                ok = false;
                break;
            }
        }
        self.refresh.implied_buf = implied;
        ok
    }
}
