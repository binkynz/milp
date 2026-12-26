//! Clique-aware row coefficient tightening and verification.

mod assign;
mod verify;

use milp_core::{clock, problem, util};
use milp_model::kernel;

use super::tighten;
use crate::{math, working};

type GroupTermVec = Vec<(usize, u32, kernel::structure::BinaryPolarity, i128)>;

/// Reusable scratch buffers for per-row clique group partitioning and coefficient tightening.
#[derive(Default)]
pub(super) struct CliqueScratch {
    hits: Vec<(usize, usize, kernel::structure::BinaryPolarity)>,
    runs: Vec<(usize, usize)>,
    term_assigned: Vec<bool>,
    pub(super) term_group: Vec<Option<usize>>,
    term_vec_pool: Vec<GroupTermVec>,
    per_term_charges: Vec<u64>,
    sort_charge: u64,
    owned_terms: Vec<(u32, i64)>,
}

impl CliqueScratch {
    /// Returns every group's term buffer to the internal pool and clears `groups`.
    pub(super) fn recycle_groups(&mut self, groups: &mut Vec<tighten::CliqueRowGroup>) {
        for mut grp in groups.drain(..) {
            grp.terms.clear();
            self.term_vec_pool.push(grp.terms);
        }
    }

    fn replay_assign_clock(
        &self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        for &cost in &self.per_term_charges {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return false;
            }
            clock.record(clock::CounterFamily::Detection, cost);
        }
        if self.sort_charge > 0 {
            clock.record(clock::CounterFamily::Detection, self.sort_charge);
        }
        true
    }
}

/// Tightens coefficients on row `r_idx` reusing the already-computed `groups`,
/// `scratch.term_group`, and `span` from an unmodified row, while replaying the
/// exact `DetClock` charges and cancellation checks of group assignment.
pub(super) fn tighten_row_coefficients_reusing_groups(
    ws: &mut working::Working,
    r_idx: usize,
    groups: &mut [tighten::CliqueRowGroup],
    span: tighten::CliqueRowSpan,
    scratch: &mut CliqueScratch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    if !is_tightenable_one_sided_row(row_ref) {
        return false;
    }
    clock.record(
        clock::CounterFamily::Detection,
        util::sat_u64(row_ref.terms.len().div_ceil(8)),
    );
    if !scratch.replay_assign_clock(cancel, clock) || groups.is_empty() {
        return false;
    }
    tighten_row_coefficients_from_state(ws, r_idx, groups, span, scratch, cancel, clock)
}

fn is_tightenable_one_sided_row(row_ref: &working::WorkingRow) -> bool {
    row_ref.live
        && matches!(row_ref.guard, working::Guard::Open)
        && row_ref.shadow_of_indicator.is_none()
        && row_ref.terms.len() >= 2
        && row_ref.lower.is_none() != row_ref.upper.is_none()
}

fn tighten_row_coefficients_from_state(
    ws: &mut working::Working,
    r_idx: usize,
    groups: &mut [tighten::CliqueRowGroup],
    span: tighten::CliqueRowSpan,
    scratch: &mut CliqueScratch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let (mut clique_least, open_least, mut clique_most, open_most) = span;
    let Some(row_ref) = ws.form.rows.get(r_idx) else {
        return false;
    };
    let upper_side = match (row_ref.lower, row_ref.upper) {
        (None, Some(_)) if open_most == 0 => true,
        (Some(_), None) if open_least == 0 => false,
        _ => return false,
    };

    let terms_len = row_ref.terms.len();
    let mut cur_lo = row_ref.lower;
    let mut cur_hi = row_ref.upper;
    let term_group = &scratch.term_group;
    let owned_terms = &mut scratch.owned_terms;
    let mut has_owned = false;
    let mut any_changed = false;

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if any_changed {
            clock.record(
                clock::CounterFamily::Detection,
                util::sat_u64(terms_len.div_ceil(8)),
            );
        }
        let mut step_applied = false;
        let mut state_ok = true;

        for pos in 0..terms_len {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            let term_opt = if has_owned {
                owned_terms.get(pos).copied()
            } else {
                ws.form
                    .rows
                    .get(r_idx)
                    .and_then(|r| r.terms.get(pos).copied())
            };
            let Some((slot, a)) = term_opt else {
                continue;
            };
            if a.unsigned_abs() <= 1
                || !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.cols.boxes,
                    &ws.cols.opens,
                    &ws.cols.kinds,
                )
            {
                continue;
            }
            let Some(&bounds) = ws.cols.boxes.get(slot as usize) else {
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
            let Some(m_slack) = tighten::compute_clique_term_slack(
                pos,
                a,
                upper_side,
                term_group,
                groups,
                span_anchor,
            ) else {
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

            if !has_owned {
                let Some(row_terms) = ws.form.rows.get(r_idx).map(|r| r.terms.as_slice()) else {
                    break;
                };
                owned_terms.clear();
                owned_terms.extend_from_slice(row_terms);
                has_owned = true;
            }
            if let Some(entry) = owned_terms.get_mut(pos) {
                entry.1 = step.new_coeff;
            }
            cur_lo = step.next_lower;
            cur_hi = step.next_upper;
            ws.log.counts.coeffs_tightened = ws.log.counts.coeffs_tightened.saturating_add(1);
            ws.log_coefficient_tightened(r_idx, slot, step.new_coeff);
            step_applied = true;

            if !tighten::update_tightened_clique_state(
                tighten::TermCoeffStep {
                    pos,
                    old_a: a,
                    new_a: step.new_coeff,
                    col_lower: bounds.lower(),
                },
                term_group,
                groups,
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
        any_changed = true;
        if !state_ok {
            break;
        }
    }

    if any_changed && has_owned {
        if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
            if row_mut.terms.len() == owned_terms.len() {
                row_mut.terms.copy_from_slice(owned_terms);
            } else {
                row_mut.terms.clear();
                row_mut.terms.extend_from_slice(owned_terms);
            }
            row_mut.lower = cur_lo;
            row_mut.upper = cur_hi;
        }
        ws.mark_row_dirty(r_idx);
    }

    any_changed
}

/// Cliques of one working state, indexed by column.
pub(crate) struct IndexedCliques {
    table: kernel::structure::CliqueTable,
    columns: tighten::ColumnCliqueIndex,
}

impl IndexedCliques {
    /// Extracts the cliques of `ws`; `None` when it has none.
    pub(crate) fn extract(ws: &working::Working, clock: &mut clock::DetClock) -> Option<Self> {
        let table = super::extract_dedup_cliques(ws, false, None, clock).cliques;
        match tighten::index_clique_columns(ws.cols.boxes.len(), &table, None, clock) {
            Some((columns, tighten::ColumnIndexCoverage::Indexed)) => Some(Self { table, columns }),
            _ => None,
        }
    }
}

/// Verifies whether the slack `row` keeps under `cliques` justifies tightening `col_slot` to
/// `new_coeff`.
///
/// `cliques` must predate every step of the run on `row`: a tightened row can itself become a
/// clique that absorbs the one justifying the next step.
pub(crate) fn verify_row_coeff_tighten_with_cliques(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_slot: u32,
    new_coeff: i64,
    cliques: &IndexedCliques,
    clock: &mut clock::DetClock,
) -> bool {
    verify::verify_row_coeff_tighten_with_cliques(ws, row, col_slot, new_coeff, cliques, clock)
}

pub(super) fn assign_row_clique_groups(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<Vec<tighten::CliqueRowGroup>> {
    assign::assign_row_clique_groups(ws, row_orig_id, terms, col_cliques, cliques, cancel, clock)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal row partitioner threads reusable scratch and output buffer without extra allocation"
)]
pub(super) fn assign_row_clique_groups_into(
    ws: &working::Working,
    row_orig_id: Option<problem::constraint::Id>,
    terms: &[(u32, i64)],
    col_cliques: &[Vec<(usize, kernel::structure::BinaryPolarity)>],
    cliques: &kernel::structure::CliqueTable,
    scratch: &mut CliqueScratch,
    groups: &mut Vec<tighten::CliqueRowGroup>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    assign::assign_row_clique_groups_into(
        ws,
        row_orig_id,
        terms,
        col_cliques,
        cliques,
        scratch,
        groups,
        cancel,
        clock,
    )
}

pub(super) fn compute_clique_row_span(
    ws: &working::Working,
    terms: &[(u32, i64)],
    term_group: &[Option<usize>],
    groups: &[tighten::CliqueRowGroup],
) -> Option<(i128, usize, i128, usize)> {
    verify::compute_clique_row_span(ws, terms, term_group, groups)
}
