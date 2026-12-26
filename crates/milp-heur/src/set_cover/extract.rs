//! Extraction of set-covering and packing rows from the linear and cardinality constraints.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, problem};
use milp_model::kernel::{model, structure, trail};

use super::cover_model::CoverTerm;

/// `sum(weight * col) >= rhs` over free binaries, some of them complemented.
pub(super) struct RawCoverRow {
    pub(super) terms: Vec<CoverTerm>,
    pub(super) rhs: i64,
    pub(super) orig_linear_row: Option<usize>,
}

impl RawCoverRow {
    /// A cover row without complemented columns.
    fn plain(
        terms: impl IntoIterator<Item = (usize, i64)>,
        rhs: i64,
        orig_linear_row: Option<usize>,
    ) -> Self {
        Self {
            terms: terms
                .into_iter()
                .map(|(col, weight)| CoverTerm {
                    col,
                    sense_one: true,
                    weight,
                })
                .collect(),
            rhs,
            orig_linear_row,
        }
    }
}

/// `sum(weight * col) <= cap` over free binaries.
pub(super) struct RawPackRow {
    pub(super) terms: Vec<(usize, i64)>,
    pub(super) cap: i64,
    pub(super) orig_linear_row: Option<usize>,
}

/// `sum(weight * x) >= rhs` over nonnegative columns that are not free binaries.
struct DemandRow {
    terms: Vec<(usize, i64)>,
    rhs: i64,
}

/// `sum(weight * x) <= bin_cap * bin + rhs_offset` over the same kind of columns.
struct CapRow {
    orig_linear_row: usize,
    bin_col_slot: usize,
    bin_cap: i64,
    rhs_offset: i64,
    terms: Vec<(usize, i64)>,
}

/// Free binaries, fixed values, and variable upper bounds of the working boxes.
struct ColumnRoles {
    is_free_binary: Vec<bool>,
    fixed_val: Vec<Option<i64>>,
    /// Free binary, factor, and offset of the first usable variable upper bound per column.
    vub_of: Vec<Option<(usize, i128, i128)>>,
}

fn is_stopped(frame: &clock::ClockFrame<'_>, cancel: Option<&clock::CancelToken>) -> bool {
    frame.is_expired() || clock::CancelToken::any_cancelled(cancel)
}

impl ColumnRoles {
    /// Returns `None` when no binary is free or the run is stopped.
    fn scan(
        km: &model::Model,
        st: &structure::Structure,
        local_boxes: Option<&[trail::ColBox]>,
        frame: &mut clock::ClockFrame<'_>,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let mut roles = Self {
            is_free_binary: vec![false; ncols],
            fixed_val: vec![None; ncols],
            vub_of: vec![None; ncols],
        };
        for (c, spec) in km.columns().iter().enumerate() {
            if (c & 63) == 0 {
                if is_stopped(frame, cancel) {
                    return None;
                }
                frame.record(clock::CounterFamily::Detection, 8);
            }
            let cbox = local_boxes
                .and_then(|lb| lb.get(c))
                .copied()
                .unwrap_or(trail::ColBox {
                    lower: spec.lower,
                    upper: spec.upper,
                    integrality: spec.integrality,
                });
            let (lo, hi) = (cbox.lower.finite(), cbox.upper.finite());
            if lo.is_some() && lo == hi {
                if let Some(fixed) = roles.fixed_val.get_mut(c) {
                    *fixed = lo;
                }
            } else if spec.binary
                && lo.unwrap_or(0) <= 0
                && hi.unwrap_or(1) >= 1
                && let Some(free) = roles.is_free_binary.get_mut(c)
            {
                *free = true;
            }
        }
        if !roles.is_free_binary.contains(&true) {
            return None;
        }

        for (c, spec) in km.columns().iter().enumerate() {
            if (c & 63) == 0 {
                if is_stopped(frame, cancel) {
                    return None;
                }
                frame.record(clock::CounterFamily::Detection, 4);
            }
            let usable = st
                .vubs
                .entries_of(spec.id)
                .iter()
                .find(|vub| vub.factor > 0 && roles.is_free_binary(vub.binary.slot()));
            if let (Some(vub), Some(slot)) = (usable, roles.vub_of.get_mut(c)) {
                *slot = Some((vub.binary.slot(), vub.factor, vub.offset));
            }
        }

        Some(roles)
    }

    fn is_free_binary(&self, slot: usize) -> bool {
        self.is_free_binary.get(slot).copied().unwrap_or(false)
    }

    fn fixed_value(&self, slot: usize) -> Option<i64> {
        self.fixed_val.get(slot).copied().flatten()
    }

    /// Whether the column is nonnegative and not a free binary.
    fn is_flow(&self, slot: usize, cols: &[model::ColumnSpec]) -> bool {
        !self.is_free_binary(slot)
            && cols
                .get(slot)
                .is_some_and(|cs| cs.lower.finite().is_some_and(|l| l >= 0))
    }
}

/// `sum(positive weight * col) >= rhs` with `rhs >= 1`.
struct PositiveDemand<'a> {
    terms: Cow<'a, [(usize, i64)]>,
    rhs: i128,
}

/// A linear row with its fixed columns moved into the range.
struct StrippedRow {
    lo: Option<i128>,
    hi: Option<i128>,
    terms: Vec<(usize, i64)>,
}

impl StrippedRow {
    /// Returns `None` when a fixed product overflows.
    fn new(
        bounds: (Option<i64>, Option<i64>),
        raw_terms: &[model::CsrTerm],
        roles: &ColumnRoles,
    ) -> Option<Self> {
        let mut lo = bounds.0.map(i128::from);
        let mut hi = bounds.1.map(i128::from);
        let mut terms = Vec::new();
        for term in raw_terms {
            if term.coeff == 0 {
                continue;
            }
            let slot = term.column.slot();
            if let Some(fixed) = roles.fixed_value(slot) {
                let prod = i128::from(term.coeff).checked_mul(i128::from(fixed))?;
                lo = lo.and_then(|l| l.checked_sub(prod));
                hi = hi.and_then(|h| h.checked_sub(prod));
            } else {
                terms.push((slot, term.coeff));
            }
        }

        Some(Self { lo, hi, terms })
    }

    fn is_positive(&self) -> bool {
        self.terms.iter().all(|&(_, a)| a > 0)
    }

    fn is_negative(&self) -> bool {
        self.terms.iter().all(|&(_, a)| a < 0)
    }

    /// The row, negated if need be, as a demand on positive terms, if it has that form.
    fn as_demand(&self) -> Option<PositiveDemand<'_>> {
        if let Some(lo) = self.lo
            && lo >= 1
            && self.is_positive()
        {
            return Some(PositiveDemand {
                terms: Cow::Borrowed(&self.terms),
                rhs: lo,
            });
        }
        let rhs = self.hi.filter(|&hi| hi <= -1)?.checked_neg()?;
        if !self.is_negative() {
            return None;
        }

        Some(PositiveDemand {
            terms: Cow::Owned(negated(&self.terms)?),
            rhs,
        })
    }
}

fn negated(terms: &[(usize, i64)]) -> Option<Vec<(usize, i64)>> {
    terms
        .iter()
        .map(|&(slot, a)| a.checked_neg().map(|na| (slot, na)))
        .collect()
}

/// Cover and packing rows found so far, with what the capacity surrogate needs.
pub(super) struct RawRows {
    pub(super) covers: Vec<RawCoverRow>,
    pub(super) packs: Vec<RawPackRow>,
    demands: Vec<DemandRow>,
    caps: Vec<CapRow>,
    demand_count: Vec<u32>,
    cap_count: Vec<u32>,
    /// Last capacity row of each column with its weight there.
    cap_of: Vec<Option<(usize, i64)>>,
}

impl RawRows {
    /// Collects every cover and packing row over the free binaries of the boxes. Returns `None`
    /// when no binary is free or the run is stopped.
    pub(super) fn collect(
        km: &model::Model,
        st: &structure::Structure,
        local_boxes: Option<&[trail::ColBox]>,
        frame: &mut clock::ClockFrame<'_>,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<Self> {
        let roles = ColumnRoles::scan(km, st, local_boxes, frame, cancel)?;
        let ncols = km.num_cols();
        let mut rows = Self {
            covers: Vec::new(),
            packs: Vec::new(),
            demands: Vec::new(),
            caps: Vec::new(),
            demand_count: vec![0; ncols],
            cap_count: vec![0; ncols],
            cap_of: vec![None; ncols],
        };
        for (r, row) in km.linear_rows().iter().enumerate() {
            if is_stopped(frame, cancel) {
                return None;
            }
            let raw_terms = km.linear_terms(r);
            if raw_terms.is_empty() {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(raw_terms.len().div_ceil(8)).unwrap_or(1),
            );
            if let Some(stripped) = StrippedRow::new(row.range.bounds(), raw_terms, &roles)
                && !stripped.terms.is_empty()
            {
                rows.add_linear(r, &stripped, &roles, km.columns());
            }
        }
        rows.add_capacity_surrogate();

        for slot in 0..km.cardinalities().len() {
            if is_stopped(frame, cancel) {
                return None;
            }
            rows.add_cardinality(km, slot, &roles, frame);
        }

        Some(rows)
    }

    fn add_linear(
        &mut self,
        orig_row: usize,
        row: &StrippedRow,
        roles: &ColumnRoles,
        cols: &[model::ColumnSpec],
    ) {
        if row.terms.iter().all(|&(s, _)| roles.is_free_binary(s)) {
            self.add_pure_binary(orig_row, row);
            return;
        }

        if let Some(PositiveDemand { terms, rhs }) = row.as_demand() {
            if let Some((projected, cover_rhs)) = project_vub_cover(&terms, rhs, roles) {
                self.covers
                    .push(RawCoverRow::plain(projected, cover_rhs, Some(orig_row)));
            }
            if terms.iter().all(|&(s, _)| roles.is_flow(s, cols))
                && let Ok(rhs) = i64::try_from(rhs)
            {
                self.add_demand(terms.into_owned(), rhs);
            }
        }

        if row.terms.len() < 2 {
            return;
        }
        let cap_row = row
            .hi
            .and_then(|hi| detect_single_bin_cap_row(orig_row, &row.terms, hi, roles, cols))
            .or_else(|| {
                let neg_lo = row.lo?.checked_neg()?;
                detect_single_bin_cap_row(orig_row, &negated(&row.terms)?, neg_lo, roles, cols)
            });
        if let Some(cap_row) = cap_row {
            self.add_cap(cap_row);
        }
    }

    fn add_pure_binary(&mut self, orig_row: usize, row: &StrippedRow) {
        let neg_lo = row.lo.and_then(i128::checked_neg);
        let neg_hi = row.hi.and_then(i128::checked_neg);
        if row.is_positive() {
            self.add_positive_binary(orig_row, &row.terms, row.lo, row.hi);
            return;
        }
        let neg_terms = negated(&row.terms);
        if row.is_negative() {
            if let Some(terms) = neg_terms {
                self.add_positive_binary(orig_row, &terms, neg_hi, neg_lo);
            }
            return;
        }

        // Complement the negative terms for `>= lo` and the positive terms for `<= hi`.
        if let Some(lo) = row.lo {
            self.add_complemented_cover(orig_row, &row.terms, lo);
        }
        if let (Some(neg_hi), Some(terms)) = (neg_hi, neg_terms) {
            self.add_complemented_cover(orig_row, &terms, neg_hi);
        }
    }

    fn add_positive_binary(
        &mut self,
        orig_row: usize,
        terms: &[(usize, i64)],
        lo: Option<i128>,
        hi: Option<i128>,
    ) {
        if let Some(lo) = lo
            && lo >= 1
            && let Ok(rhs) = i64::try_from(lo)
        {
            self.covers.push(RawCoverRow::plain(
                terms.iter().copied(),
                rhs,
                Some(orig_row),
            ));
        }
        if let Some(hi) = hi
            && hi >= 0
            && let Ok(cap) = i64::try_from(hi)
        {
            self.packs.push(RawPackRow {
                terms: terms.to_vec(),
                cap,
                orig_linear_row: Some(orig_row),
            });
        }
    }

    /// Adds `sum(terms) >= lo` with every negative term complemented, unless it always holds.
    fn add_complemented_cover(&mut self, orig_row: usize, raw_terms: &[(usize, i64)], lo: i128) {
        let mut terms = Vec::with_capacity(raw_terms.len());
        let mut neg_off = 0_i128;
        for &(col, coeff) in raw_terms {
            let sense_one = coeff > 0;
            let Some(weight) = coeff.checked_abs() else {
                return;
            };
            if !sense_one {
                neg_off = neg_off.saturating_add(i128::from(weight));
            }
            terms.push(CoverTerm {
                col,
                sense_one,
                weight,
            });
        }
        if let Some(shifted) = lo.checked_add(neg_off)
            && shifted >= 1
            && let Ok(rhs) = i64::try_from(shifted)
        {
            self.covers.push(RawCoverRow {
                terms,
                rhs,
                orig_linear_row: Some(orig_row),
            });
        }
    }

    fn add_demand(&mut self, terms: Vec<(usize, i64)>, rhs: i64) {
        for &(xs, _) in &terms {
            if let Some(cnt) = self.demand_count.get_mut(xs) {
                *cnt = cnt.saturating_add(1);
            }
        }
        self.demands.push(DemandRow { terms, rhs });
    }

    fn add_cap(&mut self, cap_row: CapRow) {
        let cap_idx = self.caps.len();
        for &(xs, w) in &cap_row.terms {
            if let Some(cnt) = self.cap_count.get_mut(xs) {
                *cnt = cnt.saturating_add(1);
            }
            if let Some(slot) = self.cap_of.get_mut(xs) {
                *slot = Some((cap_idx, w));
            }
        }
        self.caps.push(cap_row);
    }

    /// Adds a cardinality row over its free binaries: `AtLeast` covers, `AtMost` packs, and
    /// `Equal` does both.
    fn add_cardinality(
        &mut self,
        km: &model::Model,
        slot: usize,
        roles: &ColumnRoles,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        use problem::constraint::CardinalitySense;

        let columns = km.cardinality_columns(slot);
        frame.record(
            clock::CounterFamily::Detection,
            u64::try_from(columns.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let fixed_ones = columns
            .iter()
            .filter(|c| roles.fixed_value(c.slot()).is_some_and(|v| v > 0))
            .count();
        let Some((card, rem_rhs)) = km.cardinalities().get(slot).and_then(|card| {
            let rem_rhs = card.rhs.checked_sub(u32::try_from(fixed_ones).ok()?)?;
            Some((card, i64::from(rem_rhs)))
        }) else {
            return;
        };
        let terms: Vec<(usize, i64)> = columns
            .iter()
            .map(|c| c.slot())
            .filter(|&s| roles.is_free_binary(s))
            .map(|s| (s, 1))
            .collect();
        if terms.is_empty() {
            return;
        }

        if matches!(
            card.sense,
            CardinalitySense::AtLeast | CardinalitySense::Equal
        ) && rem_rhs > 0
        {
            self.covers
                .push(RawCoverRow::plain(terms.iter().copied(), rem_rhs, None));
        }
        if matches!(
            card.sense,
            CardinalitySense::AtMost | CardinalitySense::Equal
        ) {
            self.packs.push(RawPackRow {
                terms,
                cap: rem_rhs,
                orig_linear_row: None,
            });
        }
    }

    /// Adds one cover row over the capacity binaries: they must open enough capacity for the
    /// demand of every row whose columns lie in exactly one demand and one capacity row.
    fn add_capacity_surrogate(&mut self) {
        let mut total_demand = 0_i128;
        let mut used_caps = BTreeSet::new();
        for demand in &self.demands {
            if let Some((least, row_caps)) = self.least_capacity_use(demand) {
                total_demand = total_demand.saturating_add(least);
                used_caps.extend(row_caps);
            }
        }
        if total_demand <= 0 || used_caps.len() < 2 {
            return;
        }

        let mut bin_caps: BTreeMap<usize, i128> = BTreeMap::new();
        let mut cap_rhs_adj = 0_i128;
        let mut orig_linear_row: Option<usize> = None;
        for cap in used_caps.into_iter().filter_map(|idx| self.caps.get(idx)) {
            orig_linear_row.get_or_insert(cap.orig_linear_row);
            let entry = bin_caps.entry(cap.bin_col_slot).or_insert(0);
            *entry = entry.saturating_add(i128::from(cap.bin_cap));
            cap_rhs_adj = cap_rhs_adj.saturating_add(i128::from(cap.rhs_offset));
        }
        let surrogate_rhs = total_demand.saturating_sub(cap_rhs_adj);
        let terms: Option<Vec<(usize, i64)>> = bin_caps
            .into_iter()
            .filter(|&(_, cap)| cap > 0)
            .map(|(col, cap)| i64::try_from(cap).ok().map(|weight| (col, weight)))
            .collect();
        if surrogate_rhs > 0
            && let Ok(rhs) = i64::try_from(surrogate_rhs)
            && let Some(terms) = terms
            && terms.len() >= 2
        {
            self.covers
                .push(RawCoverRow::plain(terms, rhs, orig_linear_row));
        }
    }

    /// Least capacity that meets `demand`, with the capacity rows of its columns. Returns `None`
    /// when a column lies in another demand row or not in exactly one capacity row.
    fn least_capacity_use(&self, demand: &DemandRow) -> Option<(i128, Vec<usize>)> {
        let mut least = i128::MAX;
        let mut row_caps = Vec::with_capacity(demand.terms.len());
        for &(xs, alpha) in &demand.terms {
            if alpha <= 0
                || self.demand_count.get(xs).copied() != Some(1)
                || self.cap_count.get(xs).copied() != Some(1)
            {
                return None;
            }
            let (cap_idx, w) = self.cap_of.get(xs).copied().flatten()?;
            let term_lb = i128::from(w).saturating_mul(i128::from(demand.rhs)) / i128::from(alpha);
            if term_lb <= 0 {
                return None;
            }
            least = least.min(term_lb);
            row_caps.push(cap_idx);
        }

        (least < i128::MAX).then_some((least, row_caps))
    }
}

/// Replaces every column by the binary of its variable upper bound; `None` when one has no such
/// bound or the projected row always holds.
fn project_vub_cover(
    terms: &[(usize, i64)],
    rhs: i128,
    roles: &ColumnRoles,
) -> Option<(Vec<(usize, i64)>, i64)> {
    let mut agg: BTreeMap<usize, i128> = BTreeMap::new();
    let mut rhs_adj = rhs;
    for &(slot, coeff) in terms {
        let c = i128::from(coeff);
        if roles.is_free_binary(slot) {
            let slot_acc = agg.entry(slot).or_insert(0);
            *slot_acc = slot_acc.checked_add(c)?;
            continue;
        }
        let (bin_slot, factor, offset) = roles.vub_of.get(slot).copied().flatten()?;
        let term_f = c.checked_mul(factor)?;
        let term_off = c.checked_mul(offset)?;
        rhs_adj = rhs_adj.checked_sub(term_off)?;
        let slot_acc = agg.entry(bin_slot).or_insert(0);
        *slot_acc = slot_acc.checked_add(term_f)?;
    }
    if rhs_adj <= 0 || agg.is_empty() {
        return None;
    }
    let rhs_i64 = i64::try_from(rhs_adj).ok()?;
    let out: Option<Vec<(usize, i64)>> = agg
        .into_iter()
        .filter(|&(_, a)| a > 0)
        .map(|(s, a)| i64::try_from(a).ok().map(|v| (s, v)))
        .collect();
    let vec = out?;
    (!vec.is_empty()).then_some((vec, rhs_i64))
}

/// Reads the row as a capacity row of a single free binary, if it has that form.
fn detect_single_bin_cap_row(
    orig_linear_row: usize,
    unfixed: &[(usize, i64)],
    hi: i128,
    roles: &ColumnRoles,
    cols: &[model::ColumnSpec],
) -> Option<CapRow> {
    let mut bin_term: Option<(usize, i64)> = None;
    let mut pos_terms = Vec::new();
    for &(slot, coeff) in unfixed {
        if coeff < 0 && roles.is_free_binary(slot) {
            if bin_term.is_some() {
                return None;
            }
            let cap = coeff.checked_neg()?;
            bin_term = Some((slot, cap));
        } else if coeff > 0 && roles.is_flow(slot, cols) {
            pos_terms.push((slot, coeff));
        } else {
            return None;
        }
    }
    let (bin_col_slot, bin_cap) = bin_term?;
    if pos_terms.is_empty() {
        return None;
    }
    let rhs_offset = i64::try_from(hi).ok()?;

    Some(CapRow {
        orig_linear_row,
        bin_col_slot,
        bin_cap,
        rhs_offset,
        terms: pos_terms,
    })
}
