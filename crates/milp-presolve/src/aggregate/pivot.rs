//! Equality row summarization and policy-bounded pivot candidate selection.

use milp_core::{clock, domain, problem};
use milp_exact::integer;
use milp_model::policy;

use super::super::{math, pacer, reduce, working};
use super::doubleton;

struct RowSummary {
    row_span: Option<math::Span>,
    max_abs1: u128,
    max_abs1_count: usize,
    max_abs2: u128,
    non_int_count: usize,
    first_non_int_slot: Option<u32>,
}

fn summarize_row(
    ws: &working::Working,
    terms: &[(u32, i64)],
    prefix_gcd: &mut Vec<u128>,
    suffix_gcd: &mut Vec<u128>,
) -> RowSummary {
    let len = terms.len();
    let row_span = math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens);

    let mut max_abs1 = 0_u128;
    let mut max_abs1_count = 0_usize;
    let mut max_abs2 = 0_u128;
    let mut non_int_count = 0_usize;
    let mut first_non_int_slot: Option<u32> = None;

    prefix_gcd.resize(len, 0);
    let mut acc_pre = 0_u128;
    for (pos, &(slot, c)) in terms.iter().enumerate() {
        if let Some(out) = prefix_gcd.get_mut(pos) {
            *out = acc_pre;
        }
        if c != 0 {
            let abs_c = u128::from(c.unsigned_abs());
            if acc_pre != 1 {
                acc_pre = if acc_pre == 0 {
                    abs_c
                } else {
                    integer::gcd_u128(acc_pre, abs_c)
                };
            }
            if abs_c > max_abs1 {
                max_abs2 = max_abs1;
                max_abs1 = abs_c;
                max_abs1_count = 1;
            } else if abs_c == max_abs1 {
                max_abs1_count = max_abs1_count.saturating_add(1);
            } else if abs_c > max_abs2 {
                max_abs2 = abs_c;
            }
            if ws
                .cols
                .kinds
                .get(slot as usize)
                .copied()
                .is_some_and(|k| !matches!(k, problem::column::Integrality::Integer))
            {
                non_int_count = non_int_count.saturating_add(1);
                if first_non_int_slot.is_none() {
                    first_non_int_slot = Some(slot);
                }
            }
        }
    }

    suffix_gcd.resize(len, 0);
    let mut acc_suf = 0_u128;
    for (pos, &(_, c)) in terms.iter().enumerate().rev() {
        if let Some(out) = suffix_gcd.get_mut(pos) {
            *out = acc_suf;
        }
        if c != 0 && acc_suf != 1 {
            let abs_c = u128::from(c.unsigned_abs());
            acc_suf = if acc_suf == 0 {
                abs_c
            } else {
                integer::gcd_u128(acc_suf, abs_c)
            };
        }
    }

    RowSummary {
        row_span,
        max_abs1,
        max_abs1_count,
        max_abs2,
        non_int_count,
        first_non_int_slot,
    }
}

fn passes_dynamism_fast(summary: &RowSummary, a_k: i64, max_dynamism: policy::PositiveU64) -> bool {
    let piv_abs = u128::from(a_k.unsigned_abs());
    if piv_abs == 0 {
        return false;
    }
    let max_other = if piv_abs == summary.max_abs1 && summary.max_abs1_count == 1 {
        summary.max_abs2
    } else {
        summary.max_abs1
    };
    max_other <= piv_abs.saturating_mul(u128::from(max_dynamism.get()))
}

fn objective_divisible(ws: &working::Working, slot: u32, denom: i64) -> bool {
    if denom <= 1 {
        return true;
    }
    let denom_i = i128::from(denom);
    ws.form.objectives.iter().all(|obj| {
        let c = obj.coeff(slot);
        c == 0 || c % denom_i == 0
    })
}

/// Equality row under pivot selection.
struct PivotRow<'a> {
    index: usize,
    rhs: i128,
    terms: &'a [(u32, i64)],
    summary: RowSummary,
}

/// Admissible pivot column with its reduced substitution denominator.
struct Candidate {
    idx: usize,
    slot: u32,
    coeff: i64,
    denom: i64,
    bounds: domain::Bounds,
    open: math::Open,
    kind: problem::column::Integrality,
}

impl Candidate {
    /// Checks term `pos` against protection, integrality, dynamism, and denominator limits.
    fn admit(
        ws: &working::Working,
        row: &PivotRow<'_>,
        ctx: &super::RoundSweepCtx<'_>,
        pos: usize,
        (slot, a_k): (u32, i64),
    ) -> Option<Self> {
        if a_k == 0 {
            return None;
        }
        let idx = usize::try_from(slot).ok()?;
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.is_level_col(idx)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            return None;
        }
        let (&bounds, &open, &kind) = (
            ws.cols.boxes.get(idx)?,
            ws.cols.opens.get(idx)?,
            ws.cols.kinds.get(idx)?,
        );
        if open.both_bounded() && bounds.is_fixed() {
            return None;
        }
        let summary = &row.summary;
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let rest_all_int = summary.non_int_count == 0
            || (summary.non_int_count == 1 && summary.first_non_int_slot == Some(slot));
        if is_int && !rest_all_int {
            return None;
        }
        if !passes_dynamism_fast(summary, a_k, ctx.max_dynamism) {
            return None;
        }

        let (&pre_g, &suf_g) = (ctx.prefix_gcd.get(pos)?, ctx.suffix_gcd.get(pos)?);
        let denom_abs = u128::from(a_k.unsigned_abs());
        let rhs_num = if a_k > 0 {
            row.rhs
        } else {
            row.rhs.checked_neg()?
        };
        let g = if denom_abs == 1 {
            1
        } else {
            let rest_g = if pre_g == 1 || suf_g == 1 {
                1
            } else {
                integer::gcd_u128(pre_g, suf_g)
            };
            if rest_g == 1 {
                1
            } else {
                let d_rhs = integer::gcd_u128(denom_abs, rhs_num.unsigned_abs());
                if d_rhs == 1 {
                    1
                } else {
                    integer::gcd_u128(d_rhs, rest_g)
                }
            }
        };
        if g == 0 {
            return None;
        }
        let denom = i64::try_from(denom_abs / g).ok()?;
        if denom < 1 || (denom > 1 && (is_int || denom > reduce::subst::MAX_PIVOT_DENOM)) {
            return None;
        }
        objective_divisible(ws, slot, denom).then_some(Self {
            idx,
            slot,
            coeff: a_k,
            denom,
            bounds,
            open,
            kind,
        })
    }

    fn formula(&self, ws: &working::Working, row: &PivotRow<'_>) -> Option<working::Formula> {
        reduce::subst::build_formula(ws, self.slot, self.coeff, row.rhs, row.terms, self.kind)
    }

    /// Returns whether the pivot row and other incident rows imply both bounds of the column.
    fn is_implied_free(
        &self,
        ws: &working::Working,
        row: &PivotRow<'_>,
        ctx: &mut super::RoundSweepCtx<'_>,
        row_edits: &reduce::subst::edit::RowEdits,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> bool {
        // Admission requires every other column of an integer pivot's row to be integer.
        let integrality = if matches!(self.kind, problem::column::Integrality::Integer) {
            reduce::witness::PivotRowIntegrality::AllInteger
        } else {
            reduce::witness::PivotRowIntegrality::HasContinuous
        };
        let (lo_piv, hi_piv) = row
            .summary
            .row_span
            .and_then(|sp| sp.without_term(self.coeff, self.bounds, self.open))
            .map_or((false, false), |rest_sp| {
                reduce::witness::pivot_implied_free_sides_from_rest_span(
                    self.bounds,
                    self.open,
                    self.coeff,
                    row.rhs,
                    rest_sp,
                    integrality,
                )
            });
        (lo_piv && hi_piv)
            || reduce::witness::has_incident_witnesses_with_edits(
                &mut reduce::witness::WitnessView {
                    ws,
                    row_spans: ctx.row_spans,
                    row_edits,
                },
                row.index,
                self.slot,
                (lo_piv, hi_piv),
                cancel,
                clock,
            )
    }
}

/// Best candidate of each substitution kind, ordered by `(scaled, denom, degree, column)`.
#[derive(Default)]
struct BestPivots {
    implied: Option<(bool, i64, usize, i128, working::Formula)>,
    singleton: Option<(bool, i64, working::Formula)>,
    doubleton: Option<(bool, i64, usize, working::Formula)>,
}

impl BestPivots {
    fn admits_implied(&self, key: (bool, i64, usize, u32)) -> bool {
        self.implied
            .as_ref()
            .is_none_or(|b| (b.0, b.1, b.2, b.4.column) > key)
    }

    /// Records `cand` as a singleton-bound pivot, returning whether it was taken.
    fn offer_singleton(
        &mut self,
        ws: &working::Working,
        row: &PivotRow<'_>,
        cand: &Candidate,
    ) -> bool {
        let scaled = cand.denom > 1;
        if self.implied.is_none()
            && reduce::subst::is_zero_cost(ws, cand.slot)
            && self
                .singleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2.column) > (scaled, cand.denom, cand.slot))
            && let Some(formula) = cand.formula(ws, row)
        {
            self.singleton = Some((scaled, formula.denom, formula));
            return true;
        }
        false
    }

    /// Records `cand` as a doubleton pivot when its box projects exactly onto the other column.
    fn offer_doubleton(
        &mut self,
        ws: &working::Working,
        row: &PivotRow<'_>,
        cand: &Candidate,
        deg: usize,
    ) {
        let scaled = cand.denom > 1;
        if self.implied.is_none()
            && self.singleton.is_none()
            && self
                .doubleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2, b.3.column) > (scaled, cand.denom, deg, cand.slot))
            && let Some(formula) = cand.formula(ws, row)
            && doubleton::doubleton_box_projection(ws, &formula).is_some()
        {
            self.doubleton = Some((scaled, formula.denom, deg, formula));
        }
    }

    fn into_choice(self) -> Option<super::RoundPivotChoice> {
        let Self {
            implied,
            singleton,
            doubleton,
        } = self;
        implied
            .map(|(_, _, _, fill, f)| super::RoundPivotChoice::Implied(f, fill))
            .or_else(|| singleton.map(|(_, _, f)| super::RoundPivotChoice::SingletonBound(f)))
            .or_else(|| doubleton.map(|(_, _, _, f)| super::RoundPivotChoice::Doubleton(f)))
    }
}

pub(super) fn select_pivot_candidate_with_policy(
    ws: &working::Working,
    (pivot_row_idx, rhs_eq): (usize, i128),
    terms: &[(u32, i64)],
    ctx: &mut super::RoundSweepCtx<'_>,
    row_edits: &reduce::subst::edit::RowEdits,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<super::RoundPivotChoice> {
    let row = PivotRow {
        index: pivot_row_idx,
        rhs: rhs_eq,
        terms,
        summary: summarize_row(ws, terms, ctx.prefix_gcd, ctx.suffix_gcd),
    };
    ctx.row_spans.insert(pivot_row_idx, row.summary.row_span);

    let mut best = BestPivots::default();
    for (pos, &term) in terms.iter().enumerate() {
        if pacer::interrupted(cancel, clock) {
            break;
        }
        let Some(cand) = Candidate::admit(ws, &row, ctx, pos, term) else {
            continue;
        };
        let inc_len = ws.inc.row_inc.get(cand.idx).map_or(0, Vec::len);
        clock.record(clock::CounterFamily::Detection, pacer::scan_units(inc_len));
        let deg = ctx
            .degrees
            .degree_with_edits(ws, row_edits, cand.idx, cand.slot);
        if deg == 0 {
            continue;
        }

        let max_fill = if cand.coeff.unsigned_abs() == 1 {
            reduce::subst::MAX_SUBSTITUTE_FILL
        } else {
            reduce::subst::MAX_SCALED_SUBSTITUTE_FILL
        };
        let net_fill = super::pivot_net_fill(terms.len(), deg);
        let fill_ok = net_fill <= 0
            || (ctx.max_cum_fill > 0
                && net_fill <= max_fill
                && ctx.cum_net_fill.saturating_add(net_fill) <= ctx.max_cum_fill);
        let scaled = cand.denom > 1;
        if fill_ok
            && best.admits_implied((scaled, cand.denom, deg, cand.slot))
            && cand.is_implied_free(ws, &row, ctx, row_edits, cancel, clock)
            && let Some(formula) = cand.formula(ws, &row)
        {
            best.implied = Some((scaled, formula.denom, deg, net_fill, formula));
            continue;
        }
        if deg == 1 && best.offer_singleton(ws, &row, &cand) {
            continue;
        }
        if terms.len() == 2 && fill_ok {
            best.offer_doubleton(ws, &row, &cand, deg);
        }
    }
    best.into_choice()
}
