//! Candidate ranking and Big-M switch scoring for binary probing.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::cmp::Reverse;

use milp_core::{clock, domain, util};

use super::{math, working};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCandidateKey {
    ind_impact: Reverse<usize>,
    big_m_impact: Reverse<usize>,
    total_impact: Reverse<usize>,
    card_count: Reverse<usize>,
    col_slot: u32,
}

/// Row-derived scores by column.
struct RowScores {
    /// Live rows holding the column.
    degree: Vec<usize>,
    /// Sizes of the rows the column switches between redundant and binding.
    big_m: Vec<usize>,
}

/// Charges scanned terms in whole operations of eight, carrying the remainder across rows.
struct ScanMeter<'a> {
    clock: Option<&'a mut clock::DetClock>,
    cancel: Option<&'a clock::CancelToken>,
    terms: usize,
}

impl ScanMeter<'_> {
    /// Adds `terms` and reports whether the scan must stop.
    fn scan(&mut self, terms: usize) -> bool {
        self.terms = self.terms.saturating_add(terms);
        if let Some(clk) = self.clock.as_deref_mut() {
            let ops = self.terms / 8;
            if ops > 0 {
                clk.record(clock::CounterFamily::Propagation, util::sat_u64(ops));
                self.terms %= 8;
            }
            if clk.is_frame_expired() {
                return true;
            }
        }

        clock::CancelToken::any_cancelled(self.cancel)
    }
}

pub(super) fn rank_binary_probe_candidates_metered(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: Option<&mut clock::DetClock>,
) -> (Vec<u32>, Vec<u32>) {
    let mut meter = ScanMeter {
        clock,
        cancel,
        terms: 0,
    };
    let candidates: Vec<u32> = (0_u32..)
        .zip(&ws.cols.eliminated)
        .filter(|&(slot, &eliminated)| !eliminated && ws.is_binary(slot))
        .map(|(slot, _)| slot)
        .collect();
    if meter.scan(ws.cols.eliminated.len()) || candidates.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let scores = score_rows(ws, &candidates, &mut meter);

    let mut keyed = Vec::new();
    for col_slot in candidates {
        if meter.scan(1) {
            break;
        }
        let slot = col_slot as usize;
        let mut ind_impact = 0_usize;
        if let Some(ind_list) = ws.inc.ind_lit_inc.get(slot) {
            for &i_idx in ind_list {
                let Some(ind) = ws.form.indicators.get(i_idx) else {
                    continue;
                };
                if !ind.live {
                    continue;
                }
                meter.scan(ind.terms.len().max(1));
                let coupled_deg: usize = ind
                    .terms
                    .iter()
                    .map(|&(t_col, _)| scores.degree.get(t_col as usize).copied().unwrap_or(0))
                    .sum();
                ind_impact = ind_impact.saturating_add(1).saturating_add(
                    ind.terms
                        .len()
                        .saturating_mul(1usize.saturating_add(coupled_deg)),
                );
            }
        }
        let big_m_impact = scores.big_m.get(slot).copied().unwrap_or(0);
        let card_cnt = ws.inc.card_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&k| ws.form.cardinalities.get(k).is_some_and(|c| c.live))
                .count()
        });
        let row_cnt = scores.degree.get(slot).copied().unwrap_or(0);
        let pay_cnt = ws.inc.ind_pay_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&i| ws.form.indicators.get(i).is_some_and(|ind| ind.live))
                .count()
        });
        let total_impact = ind_impact
            .saturating_add(big_m_impact.saturating_mul(2))
            .saturating_add(card_cnt.saturating_mul(4))
            .saturating_add(row_cnt)
            .saturating_add(pay_cnt.saturating_mul(2));
        if total_impact == 0 {
            continue;
        }

        keyed.push(ProbeCandidateKey {
            ind_impact: Reverse(ind_impact),
            big_m_impact: Reverse(big_m_impact),
            total_impact: Reverse(total_impact),
            card_count: Reverse(card_cnt),
            col_slot,
        });
    }
    meter.scan(keyed.len());
    keyed.sort_unstable();
    let (ind_triggers, rest): (Vec<_>, Vec<_>) = keyed
        .into_iter()
        .partition(|k| k.ind_impact.0 > 0 || k.big_m_impact.0 > 0);
    let slots = |keys: Vec<ProbeCandidateKey>| keys.into_iter().map(|k| k.col_slot).collect();

    (slots(ind_triggers), slots(rest))
}

/// Scores `candidates` in one pass over the live rows.
///
/// Only rows listed for a candidate matter unless indicators ask for the degrees of their payload
/// columns, so when the candidates are few the pass visits just those rows.
fn score_rows(ws: &working::Working, candidates: &[u32], meter: &mut ScanMeter<'_>) -> RowScores {
    let mut scores = RowScores {
        degree: vec![0; ws.cols.boxes.len()],
        big_m: vec![0; ws.cols.boxes.len()],
    };
    let listed = |slot: &u32| {
        ws.inc
            .row_inc
            .get(*slot as usize)
            .map_or(&[][..], Vec::as_slice)
    };
    let listings = candidates
        .iter()
        .fold(0_usize, |acc, slot| acc.saturating_add(listed(slot).len()));
    let few = listings < ws.form.rows.len() && !ws.form.indicators.iter().any(|ind| ind.live);
    let rows: Vec<usize> = if few {
        meter.scan(listings);
        let mut rows: Vec<usize> = candidates.iter().flat_map(listed).copied().collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    } else {
        (0..ws.form.rows.len()).collect()
    };
    for r_idx in rows {
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if meter.scan(if row.live { row.terms.len() } else { 1 }) {
            break;
        }
        if !row.live {
            continue;
        }
        for &(slot, coeff) in &row.terms {
            if coeff != 0
                && let Some(dst) = scores.degree.get_mut(slot as usize)
            {
                *dst = dst.saturating_add(1);
            }
        }
        if row.terms.len() < 2 || row.lower.is_some() == row.upper.is_some() {
            continue;
        }
        if let Some((cand_slot, weight)) = detect_row_big_m_switch(ws, row)
            && let Some(dst) = scores.big_m.get_mut(cand_slot as usize)
        {
            *dst = dst.saturating_add(weight);
        }
    }

    scores
}

/// Unfixed-term statistics that decide which binary switches a row's big-M structure.
#[derive(Default)]
struct SwitchTally {
    total_unfixed: usize,
    has_non_binary: bool,
    has_wide_span: bool,
    /// Largest binary coefficient magnitude, its column, and the runner-up magnitude.
    top_abs: u128,
    top_slot: u32,
    second_abs: u128,
    /// Count and last column of positive unit-span terms.
    pos_units: (usize, u32),
    /// Count and last column of negative unit-span terms.
    neg_units: (usize, u32),
}

impl SwitchTally {
    /// Tallies `terms`; `None` when one refers to an eliminated or unknown column.
    fn over(ws: &working::Working, terms: &[(u32, i64)]) -> Option<Self> {
        let mut tally = Self::default();
        for &(slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let idx = usize::try_from(slot).ok()?;
            let (&b, &o) = (ws.cols.boxes.get(idx)?, ws.cols.opens.get(idx)?);
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            if ws.cols.eliminated.get(idx).copied().unwrap_or(true) {
                return None;
            }
            tally.total_unfixed = tally.total_unfixed.saturating_add(1);
            if ws.is_binary(slot) {
                let mag = i128::from(coeff).unsigned_abs();
                if mag > tally.top_abs {
                    tally.second_abs = tally.top_abs;
                    tally.top_abs = mag;
                    tally.top_slot = slot;
                } else if mag > tally.second_abs {
                    tally.second_abs = mag;
                }
            } else {
                tally.has_non_binary = true;
            }
            if math::RowMath::is_unit_span_integer(
                idx,
                &ws.cols.boxes,
                &ws.cols.opens,
                &ws.cols.kinds,
            ) {
                let units = if coeff > 0 {
                    &mut tally.pos_units
                } else {
                    &mut tally.neg_units
                };
                *units = (units.0.saturating_add(1), slot);
            } else {
                tally.has_wide_span = true;
            }
        }
        Some(tally)
    }

    /// Binary standing alone with its sign against at least two others in an all-unit-span row.
    fn lone_opposite_sign(&self, ws: &working::Working) -> Option<u32> {
        if self.has_wide_span {
            return None;
        }
        let lone = |(count, slot): (usize, u32), others: usize| {
            (count == 1 && others >= 2 && ws.is_binary(slot)).then_some(slot)
        };
        lone(self.neg_units, self.pos_units.0).or_else(|| lone(self.pos_units, self.neg_units.0))
    }
}

fn detect_row_big_m_switch(
    ws: &working::Working,
    row: &working::WorkingRow,
) -> Option<(u32, usize)> {
    let tally = SwitchTally::over(ws, &row.terms)?;
    if tally.total_unfixed < 3 && !(tally.total_unfixed == 2 && tally.has_non_binary) {
        return None;
    }
    let lone = tally.lone_opposite_sign(ws);
    let cand_slot = if tally.top_abs > tally.second_abs {
        tally.top_slot
    } else {
        lone?
    };

    let (rest_span, cand_coeff, cand_hits) =
        span_without_candidate(&row.terms, cand_slot, &ws.cols.boxes, &ws.cols.opens)?;
    if cand_hits != 1 {
        return None;
    }

    let span_0 = rest_span;
    let span_1 = math::Span {
        least: rest_span.least.checked_add(cand_coeff)?,
        most: rest_span.most.checked_add(cand_coeff)?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    let full_span = math::Span {
        least: rest_span.least.checked_add(cand_coeff.min(0))?,
        most: rest_span.most.checked_add(cand_coeff.max(0))?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    if full_span.always_satisfied(row.lower, row.upper) {
        return None;
    }

    let red_0 = span_0.always_satisfied(row.lower, row.upper);
    let red_1 = span_1.always_satisfied(row.lower, row.upper);
    if red_0 == red_1 {
        return None;
    }

    let active_val = if red_0 { 1_i128 } else { 0_i128 };
    let is_switch = tally.has_non_binary
        || lone.is_some()
        || tally.top_abs >= tally.second_abs.saturating_mul(2)
        || (!tally.has_wide_span
            && residual_unit_amo(
                ws, &row.terms, cand_slot, cand_coeff, active_val, row.lower, row.upper,
            ));
    if !is_switch {
        return None;
    }

    Some((cand_slot, tally.total_unfixed))
}

fn span_without_candidate(
    terms: &[(u32, i64)],
    cand_slot: u32,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> Option<(math::Span, i128, usize)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_usize;
    let mut open_most = 0_usize;
    let mut cand_coeff = 0_i128;
    let mut cand_hits = 0_usize;

    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        let coeff = i128::from(a);
        if slot == cand_slot {
            cand_coeff = cand_coeff.checked_add(coeff)?;
            cand_hits = cand_hits.saturating_add(1);
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let bounds = *boxes.get(idx)?;
        let open = *opens.get(idx)?;
        if a > 0 {
            if open.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
            if open.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
        } else {
            if open.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
            if open.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
        }
    }

    Some((
        math::Span {
            least,
            most,
            open_least,
            open_most,
        },
        cand_coeff,
        cand_hits,
    ))
}

fn residual_unit_amo(
    ws: &working::Working,
    terms: &[(u32, i64)],
    cand_slot: u32,
    cand_coeff: i128,
    active_val: i128,
    lower: Option<i128>,
    upper: Option<i128>,
) -> bool {
    let cand_shift = cand_coeff.saturating_mul(active_val);
    let mut min_sum = 0_i128;
    let mut max_sum = 0_i128;
    let mut count = 0_usize;
    let mut min1 = u128::MAX;
    let mut min2 = u128::MAX;

    for &(slot, a) in terms {
        if a == 0 || slot == cand_slot {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            return false;
        };
        let coeff = i128::from(a);
        if o.both_bounded() && b.is_fixed() {
            let fixed = coeff.saturating_mul(i128::from(b.lower()));
            min_sum = min_sum.saturating_add(fixed);
            max_sum = max_sum.saturating_add(fixed);
            continue;
        }
        if !math::RowMath::is_unit_span_integer(idx, &ws.cols.boxes, &ws.cols.opens, &ws.cols.kinds)
        {
            return false;
        }
        let (c_lo, c_hi) = if coeff > 0 {
            (
                coeff.saturating_mul(i128::from(b.lower())),
                coeff.saturating_mul(i128::from(b.upper())),
            )
        } else {
            (
                coeff.saturating_mul(i128::from(b.upper())),
                coeff.saturating_mul(i128::from(b.lower())),
            )
        };
        min_sum = min_sum.saturating_add(c_lo);
        max_sum = max_sum.saturating_add(c_hi);
        let mag = coeff.unsigned_abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
        } else if mag < min2 {
            min2 = mag;
        }
        count = count.saturating_add(1);
    }

    if count < 2 {
        return false;
    }
    let min_pair = min1.saturating_add(min2);
    if let Some(hi) = upper
        && let Some(rhs) = hi.checked_sub(cand_shift)
        && let Some(slack) = rhs.checked_sub(min_sum)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }
    if let Some(lo) = lower
        && let Some(lhs) = lo.checked_sub(cand_shift)
        && let Some(slack) = max_sum.checked_sub(lhs)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }

    false
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn tag(i: usize) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(
            u32::try_from(i).expect("row"),
        ))
    }

    /// `n` integer pairs in equality rows, then `bins` binaries switching one integer each.
    fn model(n: usize, bins: usize) -> working::Working {
        let mut b = problem::builder::Builder::new();
        let ints: Vec<_> = (0..n).map(|_| b.add_integer(0, 9).expect("int")).collect();
        for (i, pair) in ints.windows(2).enumerate() {
            let terms = pair.iter().map(|&x| (x, 1)).collect();
            b.add_linear_domain(terms, domain::Range::Equal(9), tag(i))
                .expect("eq");
        }
        for (i, &x) in ints.iter().enumerate().take(bins) {
            let y = b.add_binary().expect("bin");
            b.add_linear_domain(vec![(x, 1), (y, -9)], domain::Range::AtMost(0), tag(n + i))
                .expect("switch");
        }
        b.objective(vec![]).expect("objective");
        working::Working::from_problem(&b.build().expect("problem"), None, &mut test_clock())
            .expect("workspace")
    }

    fn rank_cost(ws: &working::Working) -> (Vec<u32>, Vec<u32>, u64) {
        let mut clk = test_clock();
        let (triggers, rest) =
            super::rank_binary_probe_candidates_metered(ws, None, Some(&mut clk));
        (triggers, rest, clk.spent_sub_ticks())
    }

    #[test]
    fn rows_without_candidates_are_not_scanned() {
        let (triggers, rest, sparse) = rank_cost(&model(4_096, 2));
        assert_eq!((triggers, rest), (vec![4_096, 4_097], vec![]));
        let (_, _, none) = rank_cost(&model(4_096, 0));
        let mut clk = test_clock();
        clk.record(clock::CounterFamily::Propagation, 4_096 / 8);
        // Two listed rows add at most one operation each over the column pass.
        assert_eq!(none, clk.spent_sub_ticks());
        assert!(sparse <= none + 2 * (none / 512), "{sparse} vs {none}");
    }

    #[test]
    fn listed_rows_and_all_rows_rank_alike() {
        let ws = model(64, 8);
        let candidates: Vec<u32> = (64..72).collect();
        let every: Vec<u32> = (0..72).collect();
        let mut meter = super::ScanMeter {
            clock: None,
            cancel: None,
            terms: 0,
        };
        let few = super::score_rows(&ws, &candidates, &mut meter);
        let all = super::score_rows(&ws, &every, &mut meter);
        assert_eq!(few.big_m, all.big_m);
        assert_eq!(few.degree.get(64..), all.degree.get(64..));
        assert_ne!(few.degree, all.degree);
    }

    #[test]
    fn stale_incidence_does_not_count_towards_the_degree() {
        let mut ws = model(8, 2);
        ws.replace_row_terms(7, vec![(0, 1)]);
        let mut meter = super::ScanMeter {
            clock: None,
            cancel: None,
            terms: 0,
        };
        let scores = super::score_rows(&ws, &[8, 9], &mut meter);
        assert_eq!(scores.degree.get(8..), Some(&[0, 1][..]));
    }
}
