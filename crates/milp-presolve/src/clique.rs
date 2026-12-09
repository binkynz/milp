//! Exact clique table extraction, subsumption, probing implication graphs, and clique-partitioned
//! activity tightening.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

pub(crate) mod bounds;
pub(crate) mod graph;
pub(crate) mod pass;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::row;

use crate::scheduler;
use crate::working::{row as working_row, strengthen};

pub(crate) const MAX_CLIQUES: usize = 65_536;
const MAX_STAR_CLIQUES_PER_ROW: usize = 8;

/// Polarity of a unit-span integer literal in a clique or implication graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Polarity {
    Negated,
    Positive,
}

impl Polarity {
    pub(crate) fn from_coeff(coeff: i128) -> Self {
        if coeff < 0 {
            Self::Negated
        } else {
            Self::Positive
        }
    }
}

pub(crate) fn unit_polarity(
    columns: working_row::ColumnView<'_>,
    col_slot: u32,
    value: i64,
) -> Option<Polarity> {
    let idx = usize::try_from(col_slot).ok()?;
    if !strengthen::RowMath::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds)
    {
        return None;
    }
    let b = *columns.boxes.get(idx)?;
    if value == b.lower() {
        Some(Polarity::Negated)
    } else if value == b.upper() {
        Some(Polarity::Positive)
    } else {
        None
    }
}

pub(crate) fn unit_literal_value(
    columns: working_row::ColumnView<'_>,
    lit: Literal,
) -> Option<i64> {
    let idx = usize::try_from(lit.column()).ok()?;
    if !strengthen::RowMath::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds)
    {
        return None;
    }
    let b = *columns.boxes.get(idx)?;

    Some(match lit.polarity() {
        Polarity::Positive => b.upper(),
        Polarity::Negated => b.lower(),
    })
}

/// Compact packed binary literal `(column << 1) | polarity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Literal(u32);

impl Literal {
    pub(crate) fn new(col: u32, polarity: Polarity) -> Option<Self> {
        let bit = match polarity {
            Polarity::Negated => 0_u32,
            Polarity::Positive => 1_u32,
        };

        col.checked_shl(1).map(|shifted| Self(shifted | bit))
    }

    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub(crate) const fn negated(self) -> Self {
        Self(self.0 ^ 1)
    }

    pub(crate) const fn column(self) -> u32 {
        self.0 >> 1
    }

    pub(crate) const fn polarity(self) -> Polarity {
        if (self.0 & 1) == 0 {
            Polarity::Negated
        } else {
            Polarity::Positive
        }
    }

    pub(crate) fn index(self) -> Option<usize> {
        usize::try_from(self.0).ok()
    }
}

/// Whether a clique forces `sum lit_j <= 1` (`AtMostOne`) or `sum lit_j = 1` (`ExactlyOne`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliqueKind {
    AtMostOne,
    ExactlyOne,
}

/// Whether a clique covers every live variable of its witness row or only a subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliqueCoverage {
    Subset,
    FullRow,
}

/// Whether a row participates directly in clique/VUB extraction or is held aside (protected).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowPlacement {
    Active,
    Aside,
}

/// Extracted binary/unit-span packing or partitioning clique tied to its witness row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Clique {
    pub(crate) row: row::Id,
    pub(crate) kind: CliqueKind,
    pub(crate) literals: Vec<Literal>,
    pub(crate) coverage: CliqueCoverage,
}

/// Borrowed view of one row for clique and implication extraction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowSlice<'a> {
    pub(crate) id: row::Id,
    pub(crate) terms: &'a [(u32, i64)],
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
    pub(crate) placement: RowPlacement,
}

/// Single-row or multi-clique witness justification attached to clique bound records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CliqueWitness {
    #[default]
    None,
    Single(row::Id),
    Multiple,
}

impl CliqueWitness {
    pub(crate) fn add(self, row_id: row::Id) -> Self {
        match self {
            Self::None => Self::Single(row_id),
            Self::Single(existing) if existing == row_id => Self::Single(existing),
            Self::Single(_) | Self::Multiple => Self::Multiple,
        }
    }

    pub(crate) const fn single_row(self) -> Option<row::Id> {
        match self {
            Self::Single(r) => Some(r),
            Self::None | Self::Multiple => None,
        }
    }
}

/// Whether clique extraction hit its configured cap or completed cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Truncation {
    #[default]
    Complete,
    Truncated,
}

/// Extracted set-packing and set-partitioning cliques indexed by packed [`Literal`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CliqueTable {
    cliques: Vec<Clique>,
    by_literal: Vec<Vec<usize>>,
    by_row: BTreeMap<u32, Vec<usize>>,
    free_slots: Vec<usize>,
    active_count: usize,
    truncation: Truncation,
    exact_count: usize,
}

impl CliqueTable {
    pub(crate) fn extract<'a>(
        rows: impl Iterator<Item = RowSlice<'a>>,
        columns: working_row::ColumnView<'_>,
        max_cliques: usize,
        scheduler: Option<&mut scheduler::PresolveScheduler<'_>>,
        cancel: Option<&AtomicBool>,
    ) -> Option<Self> {
        let cap = max_cliques.min(MAX_CLIQUES);
        let num_lits = columns.boxes.len().saturating_mul(2);
        let mut table = Self {
            cliques: Vec::new(),
            by_literal: vec![Vec::new(); num_lits],
            by_row: BTreeMap::new(),
            free_slots: Vec::new(),
            active_count: 0,
            truncation: Truncation::Complete,
            exact_count: 0,
        };
        let mut sched_opt = scheduler;

        for slice in rows {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return None;
            }
            if let Some(sched) = sched_opt.as_deref_mut()
                && !sched.record_work(1).is_running()
            {
                return None;
            }
            if slice.placement == RowPlacement::Aside || slice.terms.len() < 2 {
                continue;
            }
            if table.active_count >= cap {
                table.truncation = Truncation::Truncated;
                break;
            }
            let extracted = extract_row_cliques(slice, columns);
            for c in extracted {
                if table.active_count >= cap {
                    table.truncation = Truncation::Truncated;
                    break;
                }
                let c_idx = table.cliques.len();
                for &lit in &c.literals {
                    if let Some(lit_idx) = lit.index()
                        && let Some(bucket) = table.by_literal.get_mut(lit_idx)
                    {
                        bucket.push(c_idx);
                    }
                }
                if c.kind == CliqueKind::ExactlyOne {
                    table.exact_count = table.exact_count.saturating_add(1);
                }
                table.active_count = table.active_count.saturating_add(1);
                table.by_row.entry(c.row.get()).or_default().push(c_idx);
                table.cliques.push(c);
            }
        }

        Some(table)
    }

    pub(crate) fn refresh_rows(
        &mut self,
        dirty_rows: &[u32],
        rows: &[working_row::Row],
        columns: working_row::ColumnView<'_>,
        max_cliques: usize,
    ) -> bool {
        if self.truncation == Truncation::Truncated {
            return false;
        }
        let cap = max_cliques.min(MAX_CLIQUES);
        for &row_slot in dirty_rows {
            self.remove_row_cliques(row_slot);
            let Ok(r_idx) = usize::try_from(row_slot) else {
                continue;
            };
            let Some(listed) = rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() == working_row::Guard::Protected
                || listed.terms().len() < 2
            {
                continue;
            }
            let slice = RowSlice {
                id: row::Id::new(row_slot),
                terms: listed.terms(),
                lower: listed.lower(),
                upper: listed.upper(),
                placement: RowPlacement::Active,
            };
            let extracted = extract_row_cliques(slice, columns);
            for c in extracted {
                if self.active_count >= cap {
                    self.truncation = Truncation::Truncated;
                    return false;
                }
                let c_idx = if let Some(slot) = self.free_slots.pop() {
                    slot
                } else {
                    self.cliques.len()
                };
                for &lit in &c.literals {
                    if let Some(lit_idx) = lit.index()
                        && let Some(bucket) = self.by_literal.get_mut(lit_idx)
                        && let Err(pos) = bucket.binary_search(&c_idx)
                    {
                        bucket.insert(pos, c_idx);
                    }
                }
                if c.kind == CliqueKind::ExactlyOne {
                    self.exact_count = self.exact_count.saturating_add(1);
                }
                self.active_count = self.active_count.saturating_add(1);
                self.by_row.entry(row_slot).or_default().push(c_idx);
                if let Some(slot) = self.cliques.get_mut(c_idx) {
                    *slot = c;
                } else {
                    self.cliques.push(c);
                }
            }
        }

        true
    }

    fn remove_row_cliques(&mut self, row_slot: u32) {
        let Some(indices) = self.by_row.remove(&row_slot) else {
            return;
        };
        for c_idx in indices {
            let Some(clique) = self.cliques.get_mut(c_idx) else {
                continue;
            };
            let literals = std::mem::take(&mut clique.literals);
            if literals.is_empty() {
                continue;
            }
            if clique.kind == CliqueKind::ExactlyOne {
                self.exact_count = self.exact_count.saturating_sub(1);
            }
            for lit in literals {
                if let Some(lit_idx) = lit.index()
                    && let Some(bucket) = self.by_literal.get_mut(lit_idx)
                    && let Ok(pos) = bucket.binary_search(&c_idx)
                {
                    bucket.remove(pos);
                }
            }
            self.active_count = self.active_count.saturating_sub(1);
            self.free_slots.push(c_idx);
        }
    }

    pub(crate) fn cliques(&self) -> &[Clique] {
        &self.cliques
    }

    pub(crate) fn by_literal(&self, lit: Literal) -> &[usize] {
        lit.index()
            .and_then(|idx| self.by_literal.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn has_column(&self, col_slot: u32) -> bool {
        let neg = Literal::new(col_slot, Polarity::Negated)
            .is_some_and(|l| !self.by_literal(l).is_empty());
        let pos = Literal::new(col_slot, Polarity::Positive)
            .is_some_and(|l| !self.by_literal(l).is_empty());

        neg || pos
    }

    pub(crate) fn get(&self, idx: usize) -> Option<&Clique> {
        self.cliques.get(idx)
    }

    pub(crate) const fn has_exact_cliques(&self) -> bool {
        self.exact_count > 0
    }
}

/// Checks whether a row is a pure at-most-one binary/unit-span packing row (`sum lit_j <= 1`).
pub(crate) fn pure_at_most_one_literals(
    slice: RowSlice<'_>,
    columns: working_row::ColumnView<'_>,
) -> Option<Vec<Literal>> {
    let mut live: Vec<(u32, i64)> = Vec::new();
    let mut fixed_sum = 0_i128;
    for &(slot, a) in slice.terms {
        if a == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let bounds = *columns.boxes.get(idx)?;
        let open = *columns.opens.get(idx)?;
        if open.both_bounded() && bounds.is_fixed() {
            fixed_sum =
                fixed_sum.checked_add(i128::from(a).checked_mul(i128::from(bounds.lower()))?)?;
            continue;
        }
        live.push((slot, a));
    }
    if live.len() < 2 || has_duplicate_slots(&live) {
        return None;
    }
    let lower = match slice.lower {
        Some(lo) => Some(lo.checked_sub(fixed_sum)?),
        None => None,
    };
    let upper = match slice.upper {
        Some(hi) => Some(hi.checked_sub(fixed_sum)?),
        None => None,
    };
    let span = working_row::Span::over(&live, columns.boxes, columns.opens)?;
    let (sense_upper, side) = match (lower, upper) {
        (None, Some(u)) => (true, u),
        (Some(l), None) => (false, l),
        (Some(l), Some(u)) => {
            if span.open().0 == 0 && span.least() >= l {
                (true, u)
            } else if span.open().1 == 0 && span.most() <= u {
                (false, l)
            } else {
                return None;
            }
        }
        (None, None) => return None,
    };
    let rhs = if sense_upper {
        side
    } else {
        side.checked_neg()?
    };
    let mut lits = Vec::with_capacity(live.len());
    let mut inactive_sum = 0_i128;
    let mut max_w = 0_u128;
    let mut weights = Vec::with_capacity(live.len());
    for &(slot, raw_a) in &live {
        let idx = usize::try_from(slot).ok()?;
        if !strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            return None;
        }
        let b = *columns.boxes.get(idx)?;
        let a = if sense_upper {
            raw_a
        } else {
            raw_a.checked_neg()?
        };
        let w = i128::from(a).unsigned_abs();
        let inactive_val = if a > 0 { b.lower() } else { b.upper() };
        inactive_sum =
            inactive_sum.checked_add(i128::from(a).checked_mul(i128::from(inactive_val))?)?;
        max_w = max_w.max(w);
        weights.push(w);
        lits.push(Literal::new(slot, Polarity::from_coeff(i128::from(a)))?);
    }
    let cap = rhs.checked_sub(inactive_sum)?;
    if cap < 0 {
        return None;
    }
    let cap_u128 = u128::try_from(cap).ok()?;
    if max_w > cap_u128 {
        return None;
    }
    weights.sort_unstable_by_key(|&w| Reverse(w));
    let last = *weights.last()?;
    let second_last = *weights.get(weights.len().saturating_sub(2))?;
    if last.saturating_add(second_last) <= cap_u128 {
        return None;
    }
    lits.sort_unstable();

    Some(lits)
}

fn extract_row_cliques(slice: RowSlice<'_>, columns: working_row::ColumnView<'_>) -> Vec<Clique> {
    if has_duplicate_slots(slice.terms) {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(lits) = exact_partition_literals(slice, columns) {
        out.push(Clique {
            row: slice.id,
            kind: CliqueKind::ExactlyOne,
            literals: lits,
            coverage: CliqueCoverage::FullRow,
        });
        return out;
    }
    if let Some(lits) = pure_at_most_one_literals(slice, columns) {
        out.push(Clique {
            row: slice.id,
            kind: CliqueKind::AtMostOne,
            literals: lits,
            coverage: CliqueCoverage::FullRow,
        });
        return out;
    }
    if let Some(upper) = slice.upper {
        extract_side_knapsack(slice, upper, domain::Side::Upper, columns, &mut out);
    }
    if let Some(lower) = slice.lower
        && slice.lower != slice.upper
    {
        extract_side_knapsack(slice, lower, domain::Side::Lower, columns, &mut out);
    }

    out
}

fn exact_partition_literals(
    slice: RowSlice<'_>,
    columns: working_row::ColumnView<'_>,
) -> Option<Vec<Literal>> {
    let (Some(lo), Some(hi)) = (slice.lower, slice.upper) else {
        return None;
    };
    if lo != hi {
        return None;
    }
    let mut first_abs = None;
    let mut fixed_sum = 0_i128;
    let mut live: Vec<(u32, i128, i64, i64)> = Vec::new();
    for &(slot, a) in slice.terms {
        if a == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let (Some(&b), Some(&open)) = (columns.boxes.get(idx), columns.opens.get(idx)) else {
            return None;
        };
        if open.both_bounded() && b.is_fixed() {
            let term = i128::from(a).checked_mul(i128::from(b.lower()))?;
            fixed_sum = fixed_sum.checked_add(term)?;
            continue;
        }
        if !strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            return None;
        }
        let w = a.unsigned_abs();
        match first_abs {
            None => first_abs = Some(w),
            Some(prev) if prev != w => return None,
            _ => {}
        }
        live.push((slot, i128::from(a), b.lower(), b.upper()));
    }
    if live.len() < 2 {
        return None;
    }
    let w_i128 = i128::from(first_abs?);
    let rem_rhs = lo.checked_sub(fixed_sum)?;

    for sign in [1_i128, -1_i128] {
        let mut inactive_sum = 0_i128;
        let mut lits = Vec::with_capacity(live.len());
        let mut ok = true;
        for &(slot, a, b_lo, b_hi) in &live {
            let Some(sa) = a.checked_mul(sign) else {
                ok = false;
                break;
            };
            let inactive_val = if sa > 0 { b_lo } else { b_hi };
            let Some(term) = sa.checked_mul(i128::from(inactive_val)) else {
                ok = false;
                break;
            };
            let Some(next) = inactive_sum.checked_add(term) else {
                ok = false;
                break;
            };
            inactive_sum = next;
            let Some(lit) = Literal::new(slot, Polarity::from_coeff(sa)) else {
                ok = false;
                break;
            };
            lits.push(lit);
        }
        if !ok {
            continue;
        }
        if rem_rhs
            .checked_mul(sign)
            .and_then(|v| v.checked_sub(inactive_sum))
            == Some(w_i128)
        {
            lits.sort_unstable();
            return Some(lits);
        }
    }

    None
}

fn extract_side_knapsack(
    slice: RowSlice<'_>,
    raw_side: i128,
    sense: domain::Side,
    columns: working_row::ColumnView<'_>,
    out: &mut Vec<Clique>,
) {
    let mut signed_terms: Vec<(u32, i128)> = Vec::new();
    let mut rhs = match sense {
        domain::Side::Upper => raw_side,
        domain::Side::Lower => {
            let Some(neg) = raw_side.checked_neg() else {
                return;
            };
            neg
        }
    };
    let mut rest_min = 0_i128;
    let mut bin_weights: Vec<(Literal, u128)> = Vec::new();
    for &(slot, raw_a) in slice.terms {
        if raw_a == 0 {
            continue;
        }
        let a = match sense {
            domain::Side::Upper => i128::from(raw_a),
            domain::Side::Lower => {
                let Some(neg) = i128::from(raw_a).checked_neg() else {
                    return;
                };
                neg
            }
        };
        let Ok(idx) = usize::try_from(slot) else {
            return;
        };
        let (Some(&b), Some(&open)) = (columns.boxes.get(idx), columns.opens.get(idx)) else {
            return;
        };
        if open.both_bounded() && b.is_fixed() {
            let Some(term) = a.checked_mul(i128::from(b.lower())) else {
                return;
            };
            let Some(next_rhs) = rhs.checked_sub(term) else {
                return;
            };
            rhs = next_rhs;
            continue;
        }
        if strengthen::RowMath::is_unit_span_integer(
            idx,
            columns.boxes,
            columns.opens,
            columns.kinds,
        ) {
            let inactive_val = if a > 0 { b.lower() } else { b.upper() };
            let Some(term) = a.checked_mul(i128::from(inactive_val)) else {
                return;
            };
            let Some(next_rest) = rest_min.checked_add(term) else {
                return;
            };
            rest_min = next_rest;
            if let Some(lit) = Literal::new(slot, Polarity::from_coeff(a)) {
                bin_weights.push((lit, a.unsigned_abs()));
            }
        } else {
            let open_lo = open.is_lower_open();
            let open_hi = open.is_upper_open();
            let contrib = if a > 0 {
                if open_lo {
                    return;
                }
                a.checked_mul(i128::from(b.lower()))
            } else {
                if open_hi {
                    return;
                }
                a.checked_mul(i128::from(b.upper()))
            };
            let Some(term) = contrib else {
                return;
            };
            let Some(next_rest) = rest_min.checked_add(term) else {
                return;
            };
            rest_min = next_rest;
            signed_terms.push((slot, a));
        }
    }
    if bin_weights.len() < 2 {
        return;
    }
    let Some(cap) = rhs.checked_sub(rest_min) else {
        return;
    };
    if cap < 0 {
        return;
    }
    let Ok(cap_u128) = u128::try_from(cap) else {
        return;
    };
    bin_weights.sort_unstable_by_key(|&(lit, w)| (Reverse(w), lit));
    let Some(&(_, first_w)) = bin_weights.first() else {
        return;
    };
    if bin_weights.iter().all(|&(_, w)| w == first_w) {
        if first_w > 0 && cap_u128 / first_w == 1 {
            let mut lits: Vec<Literal> = bin_weights.into_iter().map(|(lit, _)| lit).collect();
            lits.sort_unstable();
            out.push(Clique {
                row: slice.id,
                kind: CliqueKind::AtMostOne,
                literals: lits,
                coverage: CliqueCoverage::Subset,
            });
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
    let mut primary: Vec<Literal> = bin_weights
        .iter()
        .take(cutoff.saturating_add(1))
        .map(|&(lit, _)| lit)
        .collect();
    primary.sort_unstable();
    out.push(Clique {
        row: slice.id,
        kind: CliqueKind::AtMostOne,
        literals: primary,
        coverage: CliqueCoverage::Subset,
    });
    let mut m = cutoff;
    let mut stars = 0_usize;
    for &(lit_k, w_k) in bin_weights.iter().skip(cutoff.saturating_add(1)) {
        if stars >= MAX_STAR_CLIQUES_PER_ROW || first_w.saturating_add(w_k) <= cap_u128 {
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
            continue;
        }
        let mut star: Vec<Literal> = bin_weights
            .iter()
            .take(m.saturating_add(1))
            .map(|&(lit, _)| lit)
            .collect();
        star.push(lit_k);
        star.sort_unstable();
        out.push(Clique {
            row: slice.id,
            kind: CliqueKind::AtMostOne,
            literals: star,
            coverage: CliqueCoverage::Subset,
        });
        stars = stars.saturating_add(1);
    }
}

fn has_duplicate_slots(terms: &[(u32, i64)]) -> bool {
    let mut prev: Option<u32> = None;
    let mut sorted = true;
    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        if let Some(p) = prev {
            if p == slot {
                return true;
            }
            if p > slot {
                sorted = false;
                break;
            }
        }
        prev = Some(slot);
    }
    if sorted {
        return false;
    }

    let mut seen: Vec<u32> = terms
        .iter()
        .filter_map(|&(slot, a)| (a != 0).then_some(slot))
        .collect();
    seen.sort_unstable();

    seen.windows(2).any(|w| matches!(w, [a, b] if a == b))
}
