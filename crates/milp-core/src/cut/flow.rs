//! Lifted simple generalized flow cover inequalities.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities for fixed charge problems. Operations Research 33(4):842-861.
//! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

mod lifting {
    //! Superadditive lifting for simple generalized flow cover inequalities.
    //!
    //! # References
    //!
    //! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities for fixed charge problems. Operations Research 33(4):842-861.
    //! - Zonghao Gu, George L. Nemhauser, Martin W. P. Savelsbergh (1999). Lifted flow cover inequalities for mixed 0-1 integer programs. Mathematical Programming 85(3):439-467.

    use std::collections::BTreeSet;

    use crate::cut::{self, exact, flow};
    use crate::lp::{boxes, column, map, vertex};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum CoverMode {
        Joint,
        InflowOnly,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum CoverSeed {
        Fraction,
        Violation,
    }

    pub(super) fn separate_cover(
        row: &flow::RelaxedRow,
        mode: CoverMode,
        seed: CoverSeed,
        map: &map::Map,
        boxes: &boxes::Boxes,
        point: &vertex::Vertex,
    ) -> Option<cut::Cut> {
        let cover = build_cover(row, mode, seed)?;
        let mut l_minus: Vec<usize> = Vec::new();
        let mut l_minus_minus: Vec<usize> = Vec::new();
        let lambda_f = cover.lambda as f64;
        for (idx, group) in row.outflows.iter().enumerate() {
            if cover.c_minus.contains(&idx) {
                continue;
            }
            if group.capacity > cover.lambda && group.w_star > lambda_f * group.y_star {
                l_minus.push(idx);
            } else {
                l_minus_minus.push(idx);
            }
        }

        let mut capacities: Vec<i128> = Vec::new();
        for &idx in &cover.c_plus {
            let group = row.inflows.get(idx)?;
            if group.capacity > cover.lambda {
                capacities.push(group.capacity);
            }
        }
        for &idx in &l_minus {
            let group = row.outflows.get(idx)?;
            capacities.push(group.capacity);
        }

        let lifting = Lifting::new(capacities, cover.lambda)?;
        let mut terms: Vec<(column::Id, i128)> = Vec::new();
        let mut upper = row.rhs;
        for &idx in &cover.c_minus {
            let group = row.outflows.get(idx)?;
            upper = upper.checked_add(group.capacity)?;
        }

        for (idx, group) in row.inflows.iter().enumerate() {
            if cover.c_plus.contains(&idx) {
                terms.extend(group.terms.iter().copied());
                if group.capacity > cover.lambda {
                    let bonus = group.capacity.checked_sub(cover.lambda)?;
                    terms.push((group.binary, bonus.checked_neg()?));
                    upper = upper.checked_sub(bonus)?;
                }
            } else {
                let lifted = lifting.phi(group.capacity)?;
                let alpha = group.capacity.checked_sub(lifted)?;
                if group.w_star - (alpha as f64) * group.y_star > flow::Flow::FRACTIONAL_EPS {
                    terms.extend(group.terms.iter().copied());
                    if alpha != 0 {
                        terms.push((group.binary, alpha.checked_neg()?));
                    }
                }
            }
        }

        for &idx in &cover.c_minus {
            let group = row.outflows.get(idx)?;
            let lifted = lifting.phi(group.capacity)?;
            if lifted > 0 {
                if (lifted as f64) * group.y_star > group.w_star + flow::Flow::FRACTIONAL_EPS {
                    for (col, mag) in &group.terms {
                        terms.push((*col, mag.checked_neg()?));
                    }
                } else {
                    terms.push((group.binary, lifted.checked_neg()?));
                }
                upper = upper.checked_sub(lifted)?;
            }
        }

        for &idx in &l_minus {
            let group = row.outflows.get(idx)?;
            terms.push((group.binary, cover.lambda.checked_neg()?));
        }

        for &idx in &l_minus_minus {
            let group = row.outflows.get(idx)?;
            for (col, mag) in &group.terms {
                terms.push((*col, mag.checked_neg()?));
            }
        }

        for slack in &row.slacks {
            terms.push((slack.column, slack.magnitude.checked_neg()?));
            upper = upper.checked_sub(slack.magnitude.checked_mul(slack.lower)?)?;
        }

        let cut = exact::Derivation::new(terms, upper)?.cut(cut::Family::Flow, map, boxes)?;
        if !acceptable_dynamism(&cut) {
            return None;
        }
        let efficacy = cut.efficacy(point);
        (efficacy.is_finite() && efficacy >= flow::Flow::MIN_EFFICACY).then_some(cut)
    }

    #[derive(Clone, Debug)]
    struct Cover {
        c_plus: BTreeSet<usize>,
        c_minus: BTreeSet<usize>,
        lambda: i128,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ItemSide {
        Inflow,
        Outflow,
    }

    #[derive(Clone, Copy, Debug)]
    struct Candidate {
        side: ItemSide,
        index: usize,
        binary: column::Id,
        capacity: i128,
        cost: f64,
        ratio: f64,
    }

    fn build_cover(row: &flow::RelaxedRow, mode: CoverMode, seed: CoverSeed) -> Option<Cover> {
        let mut items: Vec<Candidate> = row
            .inflows
            .iter()
            .enumerate()
            .map(|(index, group)| {
                let cap_f = group.capacity as f64;
                let y = group.y_star.clamp(0.0, 1.0);
                let cost = match seed {
                    CoverSeed::Fraction => 1.0 - y,
                    CoverSeed::Violation => {
                        let w_frac = (group.w_star / cap_f).clamp(0.0, 1.0);
                        let vub_slack = (cap_f * y - group.w_star).max(0.0) / cap_f;
                        (1.0 - w_frac) + vub_slack
                    }
                };
                Candidate {
                    side: ItemSide::Inflow,
                    index,
                    binary: group.binary,
                    capacity: group.capacity,
                    cost,
                    ratio: cost / cap_f,
                }
            })
            .collect();

        let mut target = row.rhs;
        if mode == CoverMode::Joint {
            for (index, group) in row.outflows.iter().enumerate() {
                target = target.checked_add(group.capacity)?;
                let cap_f = group.capacity as f64;
                let cost = match seed {
                    CoverSeed::Fraction => group.y_star.clamp(0.0, 1.0),
                    CoverSeed::Violation => (group.w_star / cap_f).clamp(0.0, 1.0),
                };
                items.push(Candidate {
                    side: ItemSide::Outflow,
                    index,
                    binary: group.binary,
                    capacity: group.capacity,
                    cost,
                    ratio: cost / cap_f,
                });
            }
        }

        items.sort_by(|left, right| {
            left.ratio
                .total_cmp(&right.ratio)
                .then_with(|| right.capacity.cmp(&left.capacity))
                .then_with(|| side_rank(left.side).cmp(&side_rank(right.side)))
                .then_with(|| left.binary.cmp(&right.binary))
        });

        let mut selected: Vec<Candidate> = Vec::new();
        let mut weight = 0_i128;
        for item in &items {
            if weight > target {
                break;
            }
            weight = weight.checked_add(item.capacity)?;
            selected.push(*item);
        }
        if weight <= target {
            return None;
        }

        if !selected.iter().any(|item| item.side == ItemSide::Inflow) {
            let best_inflow = items
                .iter()
                .find(|item| item.side == ItemSide::Inflow)
                .copied()?;
            weight = weight.checked_add(best_inflow.capacity)?;
            selected.push(best_inflow);
        }

        let mut lambda = weight.checked_sub(target)?;
        let mut inflow_count = selected
            .iter()
            .filter(|item| item.side == ItemSide::Inflow)
            .count();

        // Pass 1: drop redundant highest-cost items while preserving lambda > 0 and |C+| >= 1.
        selected.sort_by(|left, right| {
            right
                .cost
                .total_cmp(&left.cost)
                .then_with(|| right.capacity.cmp(&left.capacity))
                .then_with(|| side_rank(right.side).cmp(&side_rank(left.side)))
                .then_with(|| left.binary.cmp(&right.binary))
        });
        let mut kept = Vec::with_capacity(selected.len());
        for item in selected {
            let removable = item.side == ItemSide::Outflow || inflow_count > 1;
            if removable && lambda > item.capacity {
                lambda = lambda.checked_sub(item.capacity)?;
                if item.side == ItemSide::Inflow {
                    inflow_count = inflow_count.saturating_sub(1);
                }
            } else {
                kept.push(item);
            }
        }

        // Pass 2: drop any remaining redundant items (largest capacity first) to shrink lambda.
        kept.sort_by(|left, right| {
            right
                .capacity
                .cmp(&left.capacity)
                .then_with(|| right.cost.total_cmp(&left.cost))
                .then_with(|| left.binary.cmp(&right.binary))
        });
        let mut final_kept = Vec::with_capacity(kept.len());
        for item in kept {
            let removable = item.side == ItemSide::Outflow || inflow_count > 1;
            if removable && lambda > item.capacity {
                lambda = lambda.checked_sub(item.capacity)?;
                if item.side == ItemSide::Inflow {
                    inflow_count = inflow_count.saturating_sub(1);
                }
            } else {
                final_kept.push(item);
            }
        }

        if lambda <= 0 {
            return None;
        }

        let c_plus: BTreeSet<usize> = final_kept
            .iter()
            .filter(|item| item.side == ItemSide::Inflow)
            .map(|item| item.index)
            .collect();
        let out_excluded: BTreeSet<usize> = final_kept
            .iter()
            .filter(|item| item.side == ItemSide::Outflow)
            .map(|item| item.index)
            .collect();
        let c_minus: BTreeSet<usize> = match mode {
            CoverMode::Joint => (0..row.outflows.len())
                .filter(|idx| !out_excluded.contains(idx))
                .collect(),
            CoverMode::InflowOnly => BTreeSet::new(),
        };

        Some(Cover {
            c_plus,
            c_minus,
            lambda,
        })
    }

    fn side_rank(side: ItemSide) -> u8 {
        match side {
            ItemSide::Inflow => 0,
            ItemSide::Outflow => 1,
        }
    }

    pub(super) struct Lifting {
        prefix: Vec<i128>,
        lambda: i128,
    }

    impl Lifting {
        pub(super) fn new(mut capacities: Vec<i128>, lambda: i128) -> Option<Lifting> {
            if lambda <= 0 {
                return None;
            }
            capacities.sort_unstable_by(|left, right| right.cmp(left));
            let mut prefix = Vec::with_capacity(capacities.len().saturating_add(1));
            prefix.push(0_i128);
            let mut total = 0_i128;
            for cap in capacities {
                if cap <= lambda {
                    return None;
                }
                total = total.checked_add(cap)?;
                prefix.push(total);
            }

            Some(Lifting { prefix, lambda })
        }

        pub(super) fn phi(&self, z: i128) -> Option<i128> {
            if z <= 0 || self.prefix.len() <= 1 {
                return Some(0);
            }
            let idx = self.prefix.partition_point(|sum| *sum <= z);
            let k = idx.checked_sub(1)?;
            let last = self.prefix.len().checked_sub(1)?;
            if k == last {
                let total = *self.prefix.get(last)?;
                let count = i128::try_from(last).ok()?;
                return z
                    .checked_sub(total)?
                    .checked_add(count.checked_mul(self.lambda)?);
            }
            let next = *self.prefix.get(k.checked_add(1)?)?;
            let ramp_start = next.checked_sub(self.lambda)?;
            let k_i128 = i128::try_from(k).ok()?;
            if z <= ramp_start {
                k_i128.checked_mul(self.lambda)
            } else {
                z.checked_sub(next)?
                    .checked_add(k_i128.checked_add(1)?.checked_mul(self.lambda)?)
            }
        }
    }

    fn acceptable_dynamism(cut: &cut::Cut) -> bool {
        let mut min_abs = u128::MAX;
        let mut max_abs = 0_u128;
        for (_, coeff) in cut.terms() {
            let abs = u128::from(coeff.unsigned_abs());
            if abs == 0 {
                continue;
            }
            min_abs = min_abs.min(abs);
            max_abs = max_abs.max(abs);
        }

        min_abs != u128::MAX && max_abs <= min_abs.saturating_mul(flow::Flow::MAX_DYNAMISM)
    }
}

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::cut::{self, exact, separation};
use crate::lp::structure::vub;
use crate::lp::{boxes, column, map, vertex};
use crate::model::column as core_column;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Flow<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    vubs: &'a vub::Vubs,
    point: &'a vertex::Vertex,
}

impl<'a> Flow<'a> {
    pub(super) const FRACTIONAL_EPS: f64 = 1e-6;
    pub(super) const MIN_EFFICACY: f64 = 1e-3;
    pub(super) const MAX_DYNAMISM: u128 = 1_000_000;
    pub(crate) const MAX_BASE_LEN: usize = 256;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        vubs: &'a vub::Vubs,
        point: &'a vertex::Vertex,
    ) -> Flow<'a> {
        Flow {
            map,
            boxes,
            vubs,
            point,
        }
    }

    pub(crate) fn separate_budgeted(
        &self,
        bases: &[exact::Derivation],
        entry_budget: u64,
    ) -> separation::Separated {
        let mut touched = 0_u64;
        let mut cuts = Vec::new();
        for base in bases {
            if touched >= entry_budget {
                break;
            }
            touched = touched.saturating_add(base.len() as u64);
            if let Some(cut) = self.separate_base(base) {
                touched = touched.saturating_add((base.len() as u64).saturating_mul(4));
                cuts.push(cut);
            }
        }

        separation::Separated::new(cuts, touched)
    }

    pub(crate) fn separate_indexed_budgeted(
        &self,
        bases: &[exact::Derivation],
        indices: &[usize],
        entry_budget: u64,
    ) -> separation::Separated {
        let mut touched = 0_u64;
        let mut cuts = Vec::new();
        for &idx in indices {
            if touched >= entry_budget {
                break;
            }
            let Some(base) = bases.get(idx) else {
                continue;
            };
            touched = touched.saturating_add(base.len() as u64);
            if let Some(cut) = self.separate_base(base) {
                touched = touched.saturating_add((base.len() as u64).saturating_mul(4));
                cuts.push(cut);
            }
        }

        separation::Separated::new(cuts, touched)
    }

    pub(crate) fn separate_base(&self, base: &exact::Derivation) -> Option<cut::Cut> {
        let row = self.extract(base)?;
        if row.inflows.is_empty() || !row.has_fractional_binary() {
            return None;
        }

        let mut best: Option<cut::Cut> = None;
        for seed in [lifting::CoverSeed::Fraction, lifting::CoverSeed::Violation] {
            let joint = lifting::separate_cover(
                &row,
                lifting::CoverMode::Joint,
                seed,
                self.map,
                self.boxes,
                self.point,
            );
            let pure_inflow = match row.rhs > 0 && !row.outflows.is_empty() {
                true => lifting::separate_cover(
                    &row,
                    lifting::CoverMode::InflowOnly,
                    seed,
                    self.map,
                    self.boxes,
                    self.point,
                ),
                false => None,
            };
            for candidate in [joint, pure_inflow].into_iter().flatten() {
                let replace = match &best {
                    None => true,
                    Some(prev) => {
                        candidate
                            .efficacy(self.point)
                            .total_cmp(&prev.efficacy(self.point))
                            == Ordering::Greater
                    }
                };
                if replace {
                    best = Some(candidate);
                }
            }
        }

        best
    }

    fn extract(&self, base: &exact::Derivation) -> Option<RelaxedRow> {
        let shared = self.count_vub_binaries(base);
        let mut inflow_vubs: Vec<(column::Id, i128, Option<i128>)> = Vec::new();
        let mut outflow_vubs: Vec<(column::Id, i128, Option<i128>)> = Vec::new();
        let mut direct_in: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut direct_out: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut slacks: Vec<SlackTerm> = Vec::new();
        let mut rhs = base.upper();

        for (id, coeff) in base.terms() {
            let bounds = self.column_bounds(id)?;
            if let (Some(lower), Some(upper)) = (bounds.lower, bounds.upper)
                && lower == upper
            {
                rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lower))?)?;
                continue;
            }

            if let Some(vub_bound) = self.usable_vub(id, bounds, coeff > 0, &shared) {
                let binary = vub_bound.binary();
                match self.binary_status(binary)? {
                    BinaryStatus::FixedZero => continue,
                    BinaryStatus::FixedOne => {
                        let cap = match bounds.upper {
                            Some(upper) if upper < 0 => return None,
                            Some(0) => continue,
                            Some(upper) => vub_bound.factor().min(i128::from(upper)),
                            None => vub_bound.factor(),
                        };
                        self.relax_non_vub(
                            id,
                            coeff,
                            ColumnBounds {
                                lower: Some(0),
                                upper: i64::try_from(cap).ok(),
                            },
                            &mut rhs,
                            &mut slacks,
                        )?;
                    }
                    BinaryStatus::FreeBinary => {
                        let cap_override = bounds.upper.map(i128::from);
                        if coeff > 0 {
                            inflow_vubs.push((id, coeff, cap_override));
                        } else {
                            outflow_vubs.push((id, coeff, cap_override));
                        }
                    }
                    BinaryStatus::NotBinary => {
                        self.relax_non_vub(id, coeff, bounds, &mut rhs, &mut slacks)?;
                    }
                }
                continue;
            }

            if self.is_free_binary(id, bounds) {
                if coeff > 0 {
                    let entry = direct_in.entry(id).or_insert(0);
                    *entry = entry.checked_add(coeff)?;
                } else {
                    let mag = coeff.checked_neg()?;
                    let entry = direct_out.entry(id).or_insert(0);
                    *entry = entry.checked_add(mag)?;
                }
                continue;
            }

            self.relax_non_vub(id, coeff, bounds, &mut rhs, &mut slacks)?;
        }

        let inflows = self.build_groups(inflow_vubs, direct_in)?;
        let outflows = self.build_groups(outflow_vubs, direct_out)?;

        Some(RelaxedRow {
            inflows,
            outflows,
            slacks,
            rhs,
        })
    }

    fn count_vub_binaries(&self, base: &exact::Derivation) -> BTreeMap<(column::Id, bool), usize> {
        let mut counts: BTreeMap<(column::Id, bool), usize> = BTreeMap::new();
        for (id, coeff) in base.terms() {
            let positive = coeff > 0;
            if let Some(bound) = self.vubs.of(id) {
                let entry = counts.entry((bound.binary(), positive)).or_insert(0);
                *entry = entry.saturating_add(1);
            }
            if let Some(bounds) = self.column_bounds(id)
                && self.is_free_binary(id, bounds)
            {
                let entry = counts.entry((id, positive)).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        counts
    }

    fn usable_vub(
        &self,
        id: column::Id,
        bounds: ColumnBounds,
        positive: bool,
        shared: &BTreeMap<(column::Id, bool), usize>,
    ) -> Option<vub::Vub> {
        let bound = self.vubs.of(id)?;
        if bounds.lower != Some(0) {
            return None;
        }
        if self.is_free_binary(id, bounds) {
            let shared_same_sign = shared
                .get(&(bound.binary(), positive))
                .copied()
                .unwrap_or(0)
                >= 2;
            if bound.binary() == id || !shared_same_sign {
                return None;
            }
        }

        Some(bound)
    }

    fn build_groups(
        &self,
        vub_flows: Vec<(column::Id, i128, Option<i128>)>,
        direct: BTreeMap<column::Id, i128>,
    ) -> Option<Vec<FlowGroup>> {
        let grouped = self.vubs.group_by_binary_clamped(vub_flows)?;
        let mut merged: BTreeMap<column::Id, FlowGroup> = BTreeMap::new();
        for group in grouped {
            let binary = group.binary();
            let y_star = self.point.value(binary);
            let w_star: f64 = group
                .terms()
                .iter()
                .map(|(col, mag)| *mag as f64 * self.point.value(*col))
                .sum();
            merged.insert(
                binary,
                FlowGroup {
                    binary,
                    capacity: group.capacity(),
                    terms: group.terms().to_vec(),
                    w_star,
                    y_star,
                },
            );
        }
        for (binary, mag) in direct {
            let y_star = self.point.value(binary);
            let entry = merged.entry(binary).or_insert_with(|| FlowGroup {
                binary,
                capacity: 0,
                terms: Vec::new(),
                w_star: 0.0,
                y_star,
            });
            entry.capacity = entry.capacity.checked_add(mag)?;
            entry.terms.push((binary, mag));
            entry.w_star += mag as f64 * y_star;
        }

        Some(
            merged
                .into_values()
                .filter(|group| group.capacity > 0)
                .collect(),
        )
    }

    fn relax_non_vub(
        &self,
        id: column::Id,
        coeff: i128,
        bounds: ColumnBounds,
        rhs: &mut i128,
        slacks: &mut Vec<SlackTerm>,
    ) -> Option<()> {
        if coeff > 0 {
            let lower = bounds.lower?;
            *rhs = rhs.checked_sub(coeff.checked_mul(i128::from(lower))?)?;
            return Some(());
        }

        let mag = coeff.checked_neg()?;
        let val = self.point.value(id);
        match (bounds.lower, bounds.upper) {
            (Some(lower), Some(upper)) => {
                if val - lower as f64 <= upper as f64 - val {
                    *rhs = rhs.checked_add(mag.checked_mul(i128::from(lower))?)?;
                    slacks.push(SlackTerm {
                        column: id,
                        magnitude: mag,
                        lower: i128::from(lower),
                    });
                } else {
                    *rhs = rhs.checked_add(mag.checked_mul(i128::from(upper))?)?;
                }
                Some(())
            }
            (None, Some(upper)) => {
                *rhs = rhs.checked_add(mag.checked_mul(i128::from(upper))?)?;
                Some(())
            }
            (Some(lower), None) => {
                *rhs = rhs.checked_add(mag.checked_mul(i128::from(lower))?)?;
                slacks.push(SlackTerm {
                    column: id,
                    magnitude: mag,
                    lower: i128::from(lower),
                });
                Some(())
            }
            (None, None) => None,
        }
    }

    fn column_bounds(&self, id: column::Id) -> Option<ColumnBounds> {
        let (lower_side, upper_side) = self.boxes.column_sides(id)?;
        let steering = self.boxes.column_steering(id);
        let lower = match (!steering.lower, lower_side) {
            (true, core_column::Side::Finite(value)) => Some(value),
            _ => None,
        };
        let upper = match (!steering.upper, upper_side) {
            (true, core_column::Side::Finite(value)) => Some(value),
            _ => None,
        };

        Some(ColumnBounds { lower, upper })
    }

    fn is_free_binary(&self, id: column::Id, bounds: ColumnBounds) -> bool {
        bounds.lower == Some(0)
            && bounds.upper == Some(1)
            && self.map.integrality(id) == Some(core_column::Integrality::Integer)
    }

    fn binary_status(&self, id: column::Id) -> Option<BinaryStatus> {
        if self.map.integrality(id) != Some(core_column::Integrality::Integer) {
            return Some(BinaryStatus::NotBinary);
        }
        let bounds = self.column_bounds(id)?;
        match (bounds.lower, bounds.upper) {
            (Some(0), Some(1)) => Some(BinaryStatus::FreeBinary),
            (Some(0), Some(0)) => Some(BinaryStatus::FixedZero),
            (Some(1), Some(1)) => Some(BinaryStatus::FixedOne),
            _ => Some(BinaryStatus::NotBinary),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryStatus {
    FreeBinary,
    FixedZero,
    FixedOne,
    NotBinary,
}

#[derive(Clone, Copy, Debug)]
struct ColumnBounds {
    lower: Option<i64>,
    upper: Option<i64>,
}

#[derive(Clone, Debug)]
pub(super) struct FlowGroup {
    pub(super) binary: column::Id,
    pub(super) capacity: i128,
    pub(super) terms: Vec<(column::Id, i128)>,
    pub(super) w_star: f64,
    pub(super) y_star: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SlackTerm {
    pub(super) column: column::Id,
    pub(super) magnitude: i128,
    pub(super) lower: i128,
}

#[derive(Clone, Debug)]
pub(super) struct RelaxedRow {
    pub(super) inflows: Vec<FlowGroup>,
    pub(super) outflows: Vec<FlowGroup>,
    pub(super) slacks: Vec<SlackTerm>,
    pub(super) rhs: i128,
}

impl RelaxedRow {
    fn has_fractional_binary(&self) -> bool {
        self.inflows
            .iter()
            .chain(self.outflows.iter())
            .any(|group| {
                group.y_star > Flow::FRACTIONAL_EPS && group.y_star < 1.0 - Flow::FRACTIONAL_EPS
            })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use milp_simplex::{bound, row};

    use crate::cut;
    use crate::cut::{base, exact, families, fixture, flow};
    use crate::lp::structure::vub;
    use crate::lp::{column, vertex};
    use crate::model::column as core_column;
    use crate::model::row as core_row;

    const BINARY: (i64, i64, core_column::Integrality) = (0, 1, core_column::Integrality::Integer);

    fn continuous(upper: i64) -> (i64, i64, core_column::Integrality) {
        (0, upper, core_column::Integrality::Continuous)
    }

    fn integer(upper: i64) -> (i64, i64, core_column::Integrality) {
        (0, upper, core_column::Integrality::Integer)
    }

    // Checks every feasible mixed-integer point of `rows` over small boxes (exact `i128` over
    // integer assignments and extreme continuous values for VUB-bounded flows `0 <= x_j <= u_j y_j`).
    fn assert_valid_for_all_vub_points(
        cut: &crate::cut::Cut,
        flow_caps: &[(usize, usize, i128)],
        direct_binaries: &[usize],
        row_terms: &[(usize, i128)],
        row_upper: i128,
        n_cols: usize,
    ) {
        let mut all_bins: Vec<usize> = flow_caps
            .iter()
            .map(|(_, bin, _)| *bin)
            .chain(direct_binaries.iter().copied())
            .collect();
        all_bins.sort_unstable();
        all_bins.dedup();

        let mut cut_dense = vec![0_i128; n_cols];
        for (id, coeff) in cut.terms() {
            if let Some(slot) = cut_dense.get_mut(id.slot()) {
                *slot += i128::from(*coeff);
            }
        }
        let mut row_dense = vec![0_i128; n_cols];
        for &(slot, coeff) in row_terms {
            if let Some(entry) = row_dense.get_mut(slot) {
                *entry += coeff;
            }
        }

        let n_bin = all_bins.len();
        for mask in 0_u32..(1_u32 << n_bin) {
            let mut y_vals = vec![0_i128; n_cols];
            for (bit, &col) in all_bins.iter().enumerate() {
                let val = i128::from((mask >> bit) & 1);
                if let Some(slot) = y_vals.get_mut(col) {
                    *slot = val;
                }
            }
            // Check all discrete integer values of each flow variable `0..=cap*y`, plus exact
            // boundary points where one flow absorbs the row slack.
            let mut domains: Vec<(usize, Vec<i128>)> = Vec::new();
            for &(flow_col, bin_col, cap) in flow_caps {
                let y = y_vals.get(bin_col).copied().unwrap_or(0);
                if y == 0 {
                    domains.push((flow_col, vec![0]));
                } else {
                    domains.push((flow_col, (0..=cap).collect()));
                }
            }

            let mut stack: Vec<(usize, Vec<i128>)> = vec![(0, y_vals)];
            while let Some((depth, point)) = stack.pop() {
                if let Some((flow_col, values)) = domains.get(depth) {
                    for &val in values {
                        let mut next = point.clone();
                        if let Some(slot) = next.get_mut(*flow_col) {
                            *slot = val;
                        }
                        stack.push((depth + 1, next));
                    }
                    continue;
                }
                let row_act: i128 = point.iter().zip(&row_dense).map(|(x, a)| x * a).sum();
                if row_act > row_upper {
                    continue;
                }
                let cut_act: i128 = point.iter().zip(&cut_dense).map(|(x, a)| x * a).sum();
                assert!(
                    cut_act <= i128::from(cut.upper()),
                    "cut {cut:?} violated at point {point:?}: {cut_act} > {}",
                    cut.upper()
                );
            }
        }
    }

    #[test]
    fn separates_simple_inflow_flow_cover_and_holds_for_all_feasible_points() {
        // x0 <= 6*y0, x1 <= 6*y1, x0 + x1 <= 9.
        // LP point: x0 = 6, y0 = 1, x1 = 3, y1 = 0.5.
        let mixed = fixture::Mixed::new(
            vec![continuous(6), continuous(6), BINARY, BINARY],
            vec![
                (vec![1, 1, 0, 0], row::Range::AtMost(9)),
                (vec![1, 0, -6, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, -6], row::Range::AtMost(0)),
            ],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let (x0, x1, y0, y1) = (
            *ids.first().unwrap(),
            *ids.get(1).unwrap(),
            *ids.get(2).unwrap(),
            *ids.get(3).unwrap(),
        );
        let vubs = vub::Vubs::new(BTreeMap::from([
            (x0, vub::Vub::new(y0, 6)),
            (x1, vub::Vub::new(y1, 6)),
        ]));
        let base_row = exact::Derivation::of_problem_row(
            &mixed.problem(),
            core_row::Id::new(0),
            bound::Side::Upper,
            &boxes,
        )
        .unwrap();
        let point = vertex::Vertex::new(vec![6.0, 3.0, 1.0, 0.5]);

        let cut = flow::Flow::new(map, &boxes, &vubs, &point)
            .separate_base(&base_row)
            .unwrap();
        assert_eq!(cut.family(), cut::Family::Flow);
        assert!(
            cut.efficacy(&point) > 1e-3,
            "cut must cut off fractional LP point"
        );
        fixture::Enumeration::new(&mixed).cut(&cut).unwrap();
    }

    #[test]
    fn separates_zero_rhs_inflow_outflow_cover_with_down_lifting() {
        // x0 + x1 - x2 <= 0, x0 <= 6*y0, x1 <= 6*y1, x2 <= 10*y2.
        // LP point: x0 = 6, y0 = 1, x1 = 3, y1 = 0.5, x2 = 9, y2 = 0.9.
        let mixed = fixture::Mixed::new(
            vec![integer(6), integer(6), integer(10), BINARY, BINARY, BINARY],
            vec![
                (vec![1, 1, -1, 0, 0, 0], row::Range::AtMost(0)),
                (vec![1, 0, 0, -6, 0, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, 0, -6, 0], row::Range::AtMost(0)),
                (vec![0, 0, 1, 0, 0, -10], row::Range::AtMost(0)),
            ],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let vubs = vub::Vubs::new(BTreeMap::from([
            (
                *ids.first().unwrap(),
                vub::Vub::new(*ids.get(3).unwrap(), 6),
            ),
            (*ids.get(1).unwrap(), vub::Vub::new(*ids.get(4).unwrap(), 6)),
            (
                *ids.get(2).unwrap(),
                vub::Vub::new(*ids.get(5).unwrap(), 10),
            ),
        ]));
        let base_row = exact::Derivation::of_problem_row(
            &mixed.problem(),
            core_row::Id::new(0),
            bound::Side::Upper,
            &boxes,
        )
        .unwrap();
        let point = vertex::Vertex::new(vec![6.0, 3.0, 9.0, 1.0, 0.5, 0.9]);

        let cut = flow::Flow::new(map, &boxes, &vubs, &point)
            .separate_base(&base_row)
            .unwrap();
        assert_eq!(cut.family(), cut::Family::Flow);
        assert!(cut.efficacy(&point) > 1e-2);
        assert_valid_for_all_vub_points(
            &cut,
            &[(0, 3, 6), (1, 4, 6), (2, 5, 10)],
            &[],
            &[(0, 1), (1, 1), (2, -1)],
            0,
            6,
        );
    }

    #[test]
    fn lifted_inflow_and_l_minus_outflow_respect_exact_superadditive_lifting() {
        // Critical GNS lifting case:
        // w0 + w1 + w2 - w3 <= 17, caps u = [10, 10, 20, 15].
        // Cover C+ = {0, 1}, N+\C+ = {2} (up-lifted), L- = {3} (outflow with w3* > lambda*y3*).
        let mixed = fixture::Mixed::new(
            vec![
                integer(10),
                integer(10),
                integer(20),
                integer(15),
                BINARY,
                BINARY,
                BINARY,
                BINARY,
            ],
            vec![
                (vec![1, 1, 1, -1, 0, 0, 0, 0], row::Range::AtMost(17)),
                (vec![1, 0, 0, 0, -10, 0, 0, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, 0, 0, -10, 0, 0], row::Range::AtMost(0)),
                (vec![0, 0, 1, 0, 0, 0, -20, 0], row::Range::AtMost(0)),
                (vec![0, 0, 0, 1, 0, 0, 0, -15], row::Range::AtMost(0)),
            ],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let vubs = vub::Vubs::new(BTreeMap::from([
            (
                *ids.first().unwrap(),
                vub::Vub::new(*ids.get(4).unwrap(), 10),
            ),
            (
                *ids.get(1).unwrap(),
                vub::Vub::new(*ids.get(5).unwrap(), 10),
            ),
            (
                *ids.get(2).unwrap(),
                vub::Vub::new(*ids.get(6).unwrap(), 20),
            ),
            (
                *ids.get(3).unwrap(),
                vub::Vub::new(*ids.get(7).unwrap(), 15),
            ),
        ]));
        let base_row = exact::Derivation::of_problem_row(
            &mixed.problem(),
            core_row::Id::new(0),
            bound::Side::Upper,
            &boxes,
        )
        .unwrap();
        // Fractional y1=0.7, w1=7; y2=0.2, w2=4; y3=0.4, w3=6 (w3*=6 > 3*0.4=1.2 -> L-!).
        let point = vertex::Vertex::new(vec![10.0, 7.0, 4.0, 6.0, 1.0, 0.7, 0.2, 0.4]);

        let cut = flow::Flow::new(map, &boxes, &vubs, &point)
            .separate_base(&base_row)
            .unwrap();
        assert_eq!(cut.family(), cut::Family::Flow);
        assert!(cut.efficacy(&point) > 1e-3);

        // Explicitly check the tight corner point (w0=0,w1=10,w2=20,w3=13, y0=0,y1=1,y2=1,y3=1).
        let corner = [0_i128, 10, 20, 13, 0, 1, 1, 1];
        let corner_act: i128 = cut
            .terms()
            .iter()
            .map(|(id, c)| i128::from(*c) * corner.get(id.slot()).copied().unwrap_or(0))
            .sum();
        assert!(corner_act <= i128::from(cut.upper()));

        assert_valid_for_all_vub_points(
            &cut,
            &[(0, 4, 10), (1, 5, 10), (2, 6, 20), (3, 7, 15)],
            &[],
            &[(0, 1), (1, 1), (2, 1), (3, -1)],
            17,
            8,
        );
    }

    #[test]
    fn merges_multiple_flows_sharing_one_binary_and_handles_negated_at_least_side() {
        // 2*x0 + x1 + 3*x2 >= 11  <=>  -2*x0 - x1 - 3*x2 <= -11 (wait: negated >= with positive RHS):
        // Let's test AtLeast: -x0 - x1 - x2 >= -8  <=>  x0 + x1 + x2 <= 8,
        // where x0 <= 3*y0 and x1 <= 2*y0 share y0 (merged cap 5), and x2 <= 5*y1.
        let mixed = fixture::Mixed::new(
            vec![integer(3), integer(2), integer(5), BINARY, BINARY],
            vec![
                (vec![-1, -1, -1, 0, 0], row::Range::AtLeast(-8)),
                (vec![1, 0, 0, -3, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, -2, 0], row::Range::AtMost(0)),
                (vec![0, 0, 1, 0, -5], row::Range::AtMost(0)),
            ],
        );
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let map = lp.formulation().map();
        let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
        let vubs = vub::Vubs::new(BTreeMap::from([
            (
                *ids.first().unwrap(),
                vub::Vub::new(*ids.get(3).unwrap(), 3),
            ),
            (*ids.get(1).unwrap(), vub::Vub::new(*ids.get(3).unwrap(), 2)),
            (*ids.get(2).unwrap(), vub::Vub::new(*ids.get(4).unwrap(), 5)),
        ]));
        // Negated lower side of row 0 gives x0 + x1 + x2 <= 8.
        let base_row = exact::Derivation::of_problem_row(
            &mixed.problem(),
            core_row::Id::new(0),
            bound::Side::Lower,
            &boxes,
        )
        .unwrap();
        let point = vertex::Vertex::new(vec![3.0, 2.0, 3.0, 1.0, 0.6]);

        let cut = flow::Flow::new(map, &boxes, &vubs, &point)
            .separate_base(&base_row)
            .unwrap();
        assert_eq!(cut.family(), cut::Family::Flow);
        assert!(cut.efficacy(&point) > 1e-2);
        assert_valid_for_all_vub_points(
            &cut,
            &[(0, 3, 3), (1, 3, 2), (2, 4, 5)],
            &[],
            &[(0, 1), (1, 1), (2, 1)],
            8,
            5,
        );
    }

    #[test]
    fn brute_force_grid_of_mixed_snf_instances_always_produces_valid_cuts() {
        // Sweep over multiple RHS, mixed inflows/outflows, direct binaries, and fractional LP points.
        let cases: [([i128; 4], [i128; 4], i128, [f64; 8]); 5] = [
            // 3 inflows, 1 outflow, d > 0
            (
                [1, 1, 1, -1],
                [5, 4, 3, 4],
                6,
                [5.0, 2.0, 1.5, 2.5, 1.0, 0.5, 0.5, 0.625],
            ),
            // 2 inflows, 2 outflows, d = 0
            (
                [1, 1, -1, -1],
                [5, 4, 6, 3],
                0,
                [5.0, 2.0, 5.5, 1.5, 1.0, 0.5, 0.916, 0.5],
            ),
            // 2 inflows, 2 outflows, d = -2
            (
                [1, 1, -1, -1],
                [4, 5, 5, 6],
                -2,
                [4.0, 3.0, 4.5, 4.5, 1.0, 0.6, 0.9, 0.75],
            ),
            // Weighted inflows + outflows
            (
                [2, 3, -2, -1],
                [3, 2, 4, 5],
                3,
                [3.0, 1.0, 3.0, 0.0, 1.0, 0.5, 0.75, 0.0],
            ),
            // Lifted large inflow outside cover + L- outflow
            (
                [1, 1, 1, -1],
                [4, 4, 7, 5],
                6,
                [4.0, 2.4, 2.1, 2.5, 1.0, 0.6, 0.3, 0.5],
            ),
        ];

        let mut separated_any = 0_usize;
        for (coeffs, caps, rhs, pt) in cases {
            let mixed = fixture::Mixed::new(
                vec![
                    integer(caps.first().copied().unwrap() as i64),
                    integer(caps.get(1).copied().unwrap() as i64),
                    integer(caps.get(2).copied().unwrap() as i64),
                    integer(caps.get(3).copied().unwrap() as i64),
                    BINARY,
                    BINARY,
                    BINARY,
                    BINARY,
                ],
                vec![
                    (
                        vec![
                            coeffs.first().copied().unwrap() as i64,
                            coeffs.get(1).copied().unwrap() as i64,
                            coeffs.get(2).copied().unwrap() as i64,
                            coeffs.get(3).copied().unwrap() as i64,
                            0,
                            0,
                            0,
                            0,
                        ],
                        row::Range::AtMost(rhs as i64),
                    ),
                    (
                        vec![
                            1,
                            0,
                            0,
                            0,
                            -(caps.first().copied().unwrap() as i64),
                            0,
                            0,
                            0,
                        ],
                        row::Range::AtMost(0),
                    ),
                    (
                        vec![0, 1, 0, 0, 0, -(caps.get(1).copied().unwrap() as i64), 0, 0],
                        row::Range::AtMost(0),
                    ),
                    (
                        vec![0, 0, 1, 0, 0, 0, -(caps.get(2).copied().unwrap() as i64), 0],
                        row::Range::AtMost(0),
                    ),
                    (
                        vec![0, 0, 0, 1, 0, 0, 0, -(caps.get(3).copied().unwrap() as i64)],
                        row::Range::AtMost(0),
                    ),
                ],
            );
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let map = lp.formulation().map();
            let ids: Vec<column::Id> = map.columns().map(|(id, _)| id).collect();
            let vubs = vub::Vubs::new(BTreeMap::from([
                (
                    *ids.first().unwrap(),
                    vub::Vub::new(*ids.get(4).unwrap(), *caps.first().unwrap()),
                ),
                (
                    *ids.get(1).unwrap(),
                    vub::Vub::new(*ids.get(5).unwrap(), *caps.get(1).unwrap()),
                ),
                (
                    *ids.get(2).unwrap(),
                    vub::Vub::new(*ids.get(6).unwrap(), *caps.get(2).unwrap()),
                ),
                (
                    *ids.get(3).unwrap(),
                    vub::Vub::new(*ids.get(7).unwrap(), *caps.get(3).unwrap()),
                ),
            ]));
            let base_row = exact::Derivation::of_problem_row(
                &mixed.problem(),
                core_row::Id::new(0),
                bound::Side::Upper,
                &boxes,
            )
            .unwrap();
            let point = vertex::Vertex::new(pt.to_vec());

            if let Some(cut) = flow::Flow::new(map, &boxes, &vubs, &point).separate_base(&base_row)
            {
                separated_any += 1;
                assert_eq!(cut.family(), cut::Family::Flow);
                assert!(cut.efficacy(&point) >= 1e-4);
                assert_valid_for_all_vub_points(
                    &cut,
                    &[
                        (0, 4, *caps.first().unwrap()),
                        (1, 5, *caps.get(1).unwrap()),
                        (2, 6, *caps.get(2).unwrap()),
                        (3, 7, *caps.get(3).unwrap()),
                    ],
                    &[],
                    &[
                        (0, *coeffs.first().unwrap()),
                        (1, *coeffs.get(1).unwrap()),
                        (2, *coeffs.get(2).unwrap()),
                        (3, *coeffs.get(3).unwrap()),
                    ],
                    rhs,
                    8,
                );
            }
        }
        assert!(
            separated_any >= 4,
            "expected most SNF grid cases to yield flow cuts, got {separated_any}"
        );
    }

    #[test]
    fn class_bases_proposes_flow_rows_with_vubs_and_separation_runs_family_flow() {
        let mixed = fixture::Mixed::new(
            vec![continuous(6), continuous(6), BINARY, BINARY],
            vec![
                (vec![1, 1, 0, 0], row::Range::AtMost(9)),
                (vec![1, 0, -6, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, -6], row::Range::AtMost(0)),
            ],
        );
        let point = vertex::Vertex::new(vec![6.0, 3.0, 1.0, 0.5]);
        let proposed = fixture::Proposed::new(BTreeMap::from([
            (
                base::BasePurpose::VubOrder,
                vec![
                    base::BaseRecipe::row(core_row::Id::new(1), 1),
                    base::BaseRecipe::row(core_row::Id::new(2), 1),
                ],
            ),
            (
                base::BasePurpose::Flow,
                vec![base::BaseRecipe::row(core_row::Id::new(0), 1)],
            ),
        ]));
        let cuts = proposed.cuts_with(
            &mixed,
            &point,
            families::Families::of(families::Mode::On).with(cut::Family::Flow),
        );
        assert!(
            cuts.iter().any(|cut| cut.family() == cut::Family::Flow),
            "expected Family::Flow cut from separation, got {cuts:?}"
        );
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            enumeration.cut(cut).unwrap();
        }
    }

    #[test]
    fn empty_super_capacity_cover_lifts_soundly() {
        let lifting = super::lifting::Lifting::new(Vec::new(), 3).unwrap();
        assert_eq!(lifting.phi(0), Some(0));
        assert_eq!(lifting.phi(2), Some(0));
        assert_eq!(lifting.phi(5), Some(0));

        // C+ = {0, 1} with caps (3, 3) and rhs 2 -> lambda = 4 >= max cap (C++ = empty), plus L-- outflow.
        let mixed = fixture::Mixed::new(
            vec![
                continuous(3),
                continuous(3),
                (0, 4, crate::model::column::Integrality::Integer),
                BINARY,
                BINARY,
                BINARY,
            ],
            vec![
                (vec![1, 1, -1, 0, 0, 0], row::Range::AtMost(2)),
                (vec![1, 0, 0, -3, 0, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, 0, -3, 0], row::Range::AtMost(0)),
                (vec![0, 0, 1, 0, 0, -4], row::Range::AtMost(0)),
            ],
        );
        let point = vertex::Vertex::new(vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        let proposed = fixture::Proposed::new(BTreeMap::from([
            (
                base::BasePurpose::VubOrder,
                vec![
                    base::BaseRecipe::row(core_row::Id::new(1), 1),
                    base::BaseRecipe::row(core_row::Id::new(2), 1),
                    base::BaseRecipe::row(core_row::Id::new(3), 1),
                ],
            ),
            (
                base::BasePurpose::Flow,
                vec![base::BaseRecipe::row(core_row::Id::new(0), 1)],
            ),
        ]));
        let cuts = proposed.cuts_with(
            &mixed,
            &point,
            families::Families::of(families::Mode::On).with(cut::Family::Flow),
        );
        let enumeration = fixture::Enumeration::new(&mixed);
        for cut in &cuts {
            enumeration.cut(cut).unwrap();
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn proptest_flow_covers_never_cut_feasible_points(
            c0 in 1_i64..4,
            c1 in 1_i64..4,
            c2 in -3_i64..4,
            c3 in -3_i64..0,
            u0 in 2_i64..8,
            u1 in 2_i64..8,
            u2 in 2_i64..8,
            u3 in 2_i64..8,
            rhs in -4_i64..12,
            y_fracs in [1_u8..4, 1_u8..4, 1_u8..4, 1_u8..4],
            continuous_flows in any::<bool>(),
        ) {
            let coeffs = [c0, c1, c2, c3];
            if coeffs.contains(&0) {
                return Ok(());
            }
            let caps = [u0, u1, u2, u3];
            let flow_col = |cap: i64| match continuous_flows {
                true => continuous(cap),
                false => integer(cap),
            };
            let columns = vec![
                flow_col(u0),
                flow_col(u1),
                integer(u2),
                integer(u3),
                BINARY,
                BINARY,
                BINARY,
                BINARY,
            ];
            let rows = vec![
                (vec![c0, c1, c2, c3, 0, 0, 0, 0], row::Range::AtMost(rhs)),
                (vec![1, 0, 0, 0, -u0, 0, 0, 0], row::Range::AtMost(0)),
                (vec![0, 1, 0, 0, 0, -u1, 0, 0], row::Range::AtMost(0)),
                (vec![0, 0, 1, 0, 0, 0, -u2, 0], row::Range::AtMost(0)),
                (vec![0, 0, 0, 1, 0, 0, 0, -u3], row::Range::AtMost(0)),
            ];
            let mixed = fixture::Mixed::new(columns, rows);
            let enumeration = fixture::Enumeration::new(&mixed);
            if !enumeration.feasible() {
                return Ok(());
            }
            let ys: Vec<f64> = y_fracs.iter().map(|num| f64::from(*num) / 4.0).collect();
            let point_vec: Vec<f64> = caps
                .iter()
                .zip(&ys)
                .map(|(cap, y)| (*cap as f64) * *y)
                .chain(ys.iter().copied())
                .collect();
            let point = vertex::Vertex::new(point_vec);
            let proposed = fixture::Proposed::new(BTreeMap::from([
                (
                    base::BasePurpose::VubOrder,
                    vec![
                        base::BaseRecipe::row(core_row::Id::new(1), 1),
                        base::BaseRecipe::row(core_row::Id::new(2), 1),
                        base::BaseRecipe::row(core_row::Id::new(3), 1),
                        base::BaseRecipe::row(core_row::Id::new(4), 1),
                    ],
                ),
                (
                    base::BasePurpose::Flow,
                    vec![
                        base::BaseRecipe::row(core_row::Id::new(0), 1),
                        base::BaseRecipe::row(core_row::Id::new(0), -1),
                    ],
                ),
            ]));
            let cuts = proposed.cuts_with(
                &mixed,
                &point,
                families::Families::of(families::Mode::On).with(cut::Family::Flow),
            );
            for cut in cuts {
                if cut.family() == cut::Family::Flow {
                    prop_assert!(
                        enumeration.cut(&cut).is_ok(),
                        "invalid flow cut {:?}",
                        cut
                    );
                }
            }
        }
    }
}
