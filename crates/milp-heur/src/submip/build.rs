//! Sub-MIP column/row projection, activity classification, and cutoff tightening.

mod indicator;

use milp_core::{clock, domain, problem, util};
use milp_exact::number;
use milp_model::kernel::model;

use crate::{self as heur, verify};

fn shift_linear_terms_and_range(
    terms: impl Iterator<Item = (usize, i64)>,
    range: domain::Range,
    fixed_dense: &[Option<i64>],
    old_to_new: &[Option<problem::column::Id>],
) -> Option<(Vec<(problem::column::Id, i64)>, domain::Range)> {
    let mut fixed_contrib: i128 = 0;
    let mut mapped = Vec::new();

    for (old_slot, coeff) in terms {
        if let Some(fixed_val) = fixed_dense.get(old_slot).copied().flatten() {
            fixed_contrib =
                fixed_contrib.checked_add(i128::from(coeff).checked_mul(i128::from(fixed_val))?)?;
        } else if let Some(new_col) = old_to_new.get(old_slot).copied().flatten() {
            mapped.push((new_col, coeff));
        }
    }

    let (r_lo, r_hi) = range.bounds();
    let shifted_lo = match r_lo {
        Some(l) => Some(i64::try_from(i128::from(l).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };
    let shifted_hi = match r_hi {
        Some(h) => Some(i64::try_from(i128::from(h).checked_sub(fixed_contrib)?).ok()?),
        None => None,
    };

    let shifted_range = match (shifted_lo, shifted_hi) {
        (Some(l), Some(h)) if l == h => domain::Range::Equal(l),
        (Some(l), Some(h)) => domain::Range::between(l, h).ok()?,
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, Some(h)) => domain::Range::AtMost(h),
        (None, None) => return None,
    };

    Some((mapped, shifted_range))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowActivityStatus {
    Infeasible,
    Redundant,
    Active,
}

fn linear_row_activity_bounds(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
) -> Option<(Option<i128>, Option<i128>)> {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);

    for &(new_col, coeff) in mapped {
        if coeff == 0 {
            continue;
        }
        let &old_slot = new_to_old.get(new_col.slot())?;
        let &lo_ep = lower_dense.get(old_slot)?;
        let &hi_ep = upper_dense.get(old_slot)?;

        let c = i128::from(coeff);
        let (min_bound, max_bound) = if coeff > 0 {
            (lo_ep.finite(), hi_ep.finite())
        } else {
            (hi_ep.finite(), lo_ep.finite())
        };

        act_lo = act_lo.and_then(|acc| {
            let b = i128::from(min_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });
        act_hi = act_hi.and_then(|acc| {
            let b = i128::from(max_bound?);
            c.checked_mul(b)?.checked_add(acc)
        });

        if act_lo.is_none() && act_hi.is_none() {
            return Some((None, None));
        }
    }

    Some((act_lo, act_hi))
}

pub(super) fn classify_linear_row(
    lower_dense: &[domain::Endpoint],
    upper_dense: &[domain::Endpoint],
    new_to_old: &[usize],
    mapped: &[(problem::column::Id, i64)],
    shifted: domain::Range,
) -> RowActivityStatus {
    let Some((act_lo, act_hi)) =
        linear_row_activity_bounds(lower_dense, upper_dense, new_to_old, mapped)
    else {
        return RowActivityStatus::Active;
    };

    let (r_lo, r_hi) = shifted.bounds();
    let too_high = r_hi.is_some_and(|hi| act_lo.is_some_and(|a| a > i128::from(hi)));
    let too_low = r_lo.is_some_and(|lo| act_hi.is_some_and(|a| a < i128::from(lo)));
    if too_high || too_low {
        return RowActivityStatus::Infeasible;
    }

    let lo_ok = r_lo.is_none_or(|lo| act_lo.is_some_and(|a| a >= i128::from(lo)));
    let hi_ok = r_hi.is_none_or(|hi| act_hi.is_some_and(|a| a <= i128::from(hi)));
    if lo_ok && hi_ok {
        RowActivityStatus::Redundant
    } else {
        RowActivityStatus::Active
    }
}

fn side_to_endpoint(side: problem::column::Side) -> domain::Endpoint {
    match side {
        problem::column::Side::Finite(v) => domain::Endpoint::Finite(v),
        problem::column::Side::Free => domain::Endpoint::Free,
    }
}

/// Objective the fixed columns contribute to level `slot`; `None` on overflow.
fn fixed_objective(km: &model::Model, slot: usize, fixed_dense: &[Option<i64>]) -> Option<i128> {
    km.level_terms(slot).iter().try_fold(0_i128, |sum, term| {
        match fixed_dense.get(term.column.slot()).copied().flatten() {
            Some(fixed) => sum.checked_add(i128::from(term.coeff).checked_mul(i128::from(fixed))?),
            None => Some(sum),
        }
    })
}

pub(super) fn compute_cutoff_bound_i64(
    orig_km: &model::Model,
    fixed_dense: &[Option<i64>],
    spec: &super::SubMipSpec,
) -> Option<i64> {
    if spec.override_objective.is_some() {
        return None;
    }
    let cutoff_upper = spec.cutoff_objective_upper.as_ref()?;
    let orig_lvl = orig_km.levels().get(spec.active_slot)?;
    let orig_terms = orig_km.level_terms(spec.active_slot);
    let strict_int = orig_lvl.position == problem::objective::Position::Last
        && orig_terms.iter().all(|t| {
            orig_km
                .columns()
                .get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
        });
    let fixed_c = fixed_objective(orig_km, spec.active_slot, fixed_dense)?;
    let total_offset = orig_lvl.offset.checked_add(fixed_c)?;
    let shifted = cutoff_upper.clone() - number::Rational::from(total_offset);
    let ceil_i128 = if let Some(whole) = shifted.as_i128() {
        whole
    } else {
        i128::try_from(&shifted.ceil_bigint()).ok()?
    };
    let bound_i128 = if strict_int {
        ceil_i128.checked_sub(1)?
    } else {
        ceil_i128
    };

    i64::try_from(bound_i128).ok()
}

fn endpoint_to_side(endpoint: domain::Endpoint) -> problem::column::Side {
    endpoint
        .finite()
        .map_or(problem::column::Side::Free, problem::column::Side::Finite)
}

/// Builds the sub-MIP that `spec` leaves of `km` with `extra_cols` appended. Returns `None` when the
/// fixings admit no point, no column is left, or the frame expires.
pub(super) fn build_sub_model(
    km: &model::Model,
    spec: &super::SubMipSpec,
    extra_cols: &[problem::column::Column],
    frame: &mut clock::ClockFrame<'_>,
) -> Result<Option<super::ProjectedSubModel>, heur::HeurError> {
    Ok(project_sub_model(km, spec, extra_cols, frame))
}

fn project_sub_model(
    km: &model::Model,
    spec: &super::SubMipSpec,
    extra_cols: &[problem::column::Column],
    frame: &mut clock::ClockFrame<'_>,
) -> Option<super::ProjectedSubModel> {
    // Dense setup: the fixed table, lower/upper collects, crossing and fixed-value sweep,
    // old-to-new map, plus tightened bounds and fixed integers.
    let base_cols = km.num_cols();
    let total_cols = base_cols.saturating_add(extra_cols.len());
    let dense_setup_ops = base_cols
        .saturating_add(total_cols.saturating_mul(4))
        .saturating_add(spec.tightened_bounds.len())
        .saturating_add(spec.fixed_integers.len());
    frame.record(
        clock::CounterFamily::Scan,
        util::sat_u64(dense_setup_ops.max(1)),
    );
    let mut boxes = DenseBoxes::new(km, extra_cols);
    boxes.apply(km, spec)?;
    let mut out = SubModelEmitter::with_columns(km, extra_cols, boxes, frame)?;

    for (r, row) in km.linear_rows().iter().enumerate() {
        let terms = km.linear_terms(r).iter();
        out.add_row(terms.map(|t| (t.column.slot(), t.coeff)), row.range, frame)?;
    }
    for extra in &spec.extra_rows {
        let terms = extra.terms.iter();
        out.add_row(terms.map(|&(c, w)| (c.slot(), w)), extra.range, frame)?;
    }
    for (slot, ind) in km.indicators().iter().enumerate() {
        out.add_indicator(km, slot, ind, frame)?;
    }
    for (slot, card) in km.cardinalities().iter().enumerate() {
        out.add_cardinality(km.cardinality_columns(slot), card, frame)?;
    }
    out.add_objective(km, spec, frame)?;

    out.finish(km, spec, frame)
}

/// Boxes and fixed values of the base and extra columns, by old slot.
struct DenseBoxes {
    /// Base columns only.
    fixed: Vec<Option<i64>>,
    lower: Vec<domain::Endpoint>,
    upper: Vec<domain::Endpoint>,
}

impl DenseBoxes {
    fn new(km: &model::Model, extra_cols: &[problem::column::Column]) -> Self {
        let base = km.columns().iter();
        let extra = extra_cols.iter();
        Self {
            fixed: vec![None; km.num_cols()],
            lower: base
                .clone()
                .map(|c| c.lower)
                .chain(extra.clone().map(|c| side_to_endpoint(c.lower())))
                .collect(),
            upper: base
                .map(|c| c.upper)
                .chain(extra.map(|c| side_to_endpoint(c.upper())))
                .collect(),
        }
    }

    /// Applies the tightened bounds and fixings of `spec`; `None` when they cross.
    fn apply(&mut self, km: &model::Model, spec: &super::SubMipSpec) -> Option<()> {
        for &(col, side, val) in &spec.tightened_bounds {
            let (bound, tightens): (_, fn(i64, i64) -> bool) = match side {
                domain::Side::Lower => (self.lower.get_mut(col.slot()), |val, cur| val > cur),
                domain::Side::Upper => (self.upper.get_mut(col.slot()), |val, cur| val < cur),
            };
            if let Some(bound) = bound
                && bound.finite().is_none_or(|cur| tightens(val, cur))
            {
                *bound = domain::Endpoint::Finite(val);
            }
        }

        for (c, (lower, upper)) in self.lower.iter().zip(&self.upper).enumerate() {
            let (Some(lo), Some(hi)) = (lower.finite(), upper.finite()) else {
                continue;
            };
            if lo > hi {
                return None;
            }
            if lo == hi
                && let Some(fixed) = self.fixed.get_mut(c)
            {
                *fixed = Some(lo);
            }
        }

        for &(col, val) in &spec.fixed_integers {
            let slot = col.slot();
            if slot >= km.num_cols() {
                continue;
            }
            if self.fixed_value(slot).is_some_and(|prev| prev != val) {
                return None;
            }
            self.fix(slot, val)?;
            if let Some(fixed) = self.fixed.get_mut(slot) {
                *fixed = Some(val);
            }
        }

        Some(())
    }

    fn fixed_value(&self, slot: usize) -> Option<i64> {
        self.fixed.get(slot).copied().flatten()
    }

    /// Shrinks the box of `slot` to `val`; `None` when it lies outside.
    fn fix(&mut self, slot: usize, val: i64) -> Option<()> {
        let lower = self.lower.get_mut(slot)?;
        let upper = self.upper.get_mut(slot)?;
        if !verify::in_endpoint_box_i64(*lower, *upper, val) {
            return None;
        }
        *lower = domain::Endpoint::Finite(val);
        *upper = domain::Endpoint::Finite(val);

        Some(())
    }
}

/// Sub-model under construction. Its methods return `None` when the sub-MIP is infeasible or
/// cannot be built.
struct SubModelEmitter {
    builder: problem::builder::Builder,
    boxes: DenseBoxes,
    old_to_new: Vec<Option<problem::column::Id>>,
    new_to_old: Vec<usize>,
    tag_counter: u32,
    emitted_terms: usize,
}

impl SubModelEmitter {
    /// Starts a sub-model with every column that is not fixed.
    fn with_columns(
        km: &model::Model,
        extra_cols: &[problem::column::Column],
        boxes: DenseBoxes,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let mut builder = problem::builder::Builder::new();
        let mut old_to_new = vec![None; km.num_cols().saturating_add(extra_cols.len())];
        let mut new_to_old = Vec::new();
        for (old_slot, new_id) in old_to_new.iter_mut().enumerate() {
            if frame.is_expired() {
                return None;
            }
            if boxes.fixed_value(old_slot).is_some() {
                continue;
            }
            let column = match km.columns().get(old_slot) {
                Some(spec) => problem::column::Column::sided(
                    endpoint_to_side(boxes.lower.get(old_slot).copied().unwrap_or(spec.lower)),
                    endpoint_to_side(boxes.upper.get(old_slot).copied().unwrap_or(spec.upper)),
                    spec.integrality,
                )
                .ok()?,
                None => *extra_cols.get(old_slot.checked_sub(km.num_cols())?)?,
            };
            *new_id = Some(builder.add_column(column).ok()?);
            new_to_old.push(old_slot);
        }
        if new_to_old.is_empty() {
            return None;
        }
        frame.record(clock::CounterFamily::Setup, util::sat_u64(new_to_old.len()));

        Some(Self {
            builder,
            boxes,
            old_to_new,
            new_to_old,
            tag_counter: 0,
            emitted_terms: 0,
        })
    }

    fn new_id(&self, old_slot: usize) -> Option<problem::column::Id> {
        self.old_to_new.get(old_slot).copied().flatten()
    }

    fn next_origin(&mut self) -> problem::constraint::Origin {
        let origin =
            problem::constraint::Origin::Model(problem::constraint::Tag::new(self.tag_counter));
        self.tag_counter = self.tag_counter.saturating_add(1);

        origin
    }

    /// Counts an emitted constraint of `terms` terms.
    fn note_emitted(&mut self, terms: usize, frame: &mut clock::ClockFrame<'_>) {
        self.emitted_terms = self.emitted_terms.saturating_add(terms);
        frame.record(clock::CounterFamily::Setup, 1);
    }

    /// Projects a linear row given by old slots.
    fn add_row(
        &mut self,
        terms: impl ExactSizeIterator<Item = (usize, i64)>,
        range: domain::Range,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        if frame.is_expired() {
            return None;
        }
        frame.record(
            clock::CounterFamily::Scan,
            util::sat_u64(terms.len().max(1)),
        );
        let (mapped, shifted) =
            shift_linear_terms_and_range(terms, range, &self.boxes.fixed, &self.old_to_new)?;

        self.emit_linear(mapped, shifted, frame)
    }

    /// Emits a row over new columns unless the boxes already imply it.
    fn emit_linear(
        &mut self,
        mapped: Vec<(problem::column::Id, i64)>,
        range: domain::Range,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        if mapped.is_empty() {
            return range.contains(0).then_some(());
        }
        match classify_linear_row(
            &self.boxes.lower,
            &self.boxes.upper,
            &self.new_to_old,
            &mapped,
            range,
        ) {
            RowActivityStatus::Infeasible => return None,
            RowActivityStatus::Redundant => return Some(()),
            RowActivityStatus::Active => {}
        }
        let origin = self.next_origin();
        let terms = mapped.len();
        self.builder.add_linear_domain(mapped, range, origin).ok()?;
        self.note_emitted(terms, frame);

        Some(())
    }

    fn add_cardinality(
        &mut self,
        members: &[problem::column::Id],
        card: &model::CardinalitySpec,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        use problem::constraint::CardinalitySense;

        if frame.is_expired() {
            return None;
        }
        frame.record(
            clock::CounterFamily::Scan,
            util::sat_u64(members.len().max(1)),
        );
        let mut fixed_ones: u32 = 0;
        let mut open_cols = Vec::new();
        for col in members {
            if let Some(fixed) = self.boxes.fixed_value(col.slot()) {
                fixed_ones = fixed_ones.saturating_add(u32::from(fixed > 0));
            } else {
                open_cols.extend(self.new_id(col.slot()));
            }
        }
        if open_cols.is_empty() {
            let holds = match card.sense {
                CardinalitySense::AtMost => fixed_ones <= card.rhs,
                CardinalitySense::AtLeast => fixed_ones >= card.rhs,
                CardinalitySense::Equal => fixed_ones == card.rhs,
            };
            return holds.then_some(());
        }
        let Some(rem_rhs) = card.rhs.checked_sub(fixed_ones) else {
            return (card.sense == CardinalitySense::AtLeast).then_some(());
        };
        if card.sense != CardinalitySense::AtMost
            && open_cols.len() < usize::try_from(rem_rhs).unwrap_or(usize::MAX)
        {
            return None;
        }
        let origin = self.next_origin();
        let terms = open_cols.len();
        self.builder
            .add_cardinality(open_cols, card.sense, rem_rhs, origin)
            .ok()?;
        self.note_emitted(terms, frame);

        Some(())
    }

    /// Adds the objective of `spec` as the only level, with its cutoff as a row.
    fn add_objective(
        &mut self,
        km: &model::Model,
        spec: &super::SubMipSpec,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        let map = |slot: usize, coeff: i64| self.new_id(slot).map(|id| (id, coeff));
        let terms: Vec<(problem::column::Id, i64)> = match &spec.override_objective {
            Some(terms) => terms
                .iter()
                .filter_map(|&(col, coeff)| map(col.slot(), coeff))
                .collect(),
            None if spec.active_slot < km.levels().len() => km
                .level_terms(spec.active_slot)
                .iter()
                .filter_map(|t| map(t.column.slot(), t.coeff))
                .collect(),
            None => Vec::new(),
        };
        if terms.is_empty() {
            if !fixed_objective_meets_cutoff(km, &self.boxes.fixed, spec) {
                return None;
            }
        } else if let Some(bound) = compute_cutoff_bound_i64(km, &self.boxes.fixed, spec) {
            self.emit_linear(terms.clone(), domain::Range::AtMost(bound), frame)?;
        }

        let objective = self.builder.objective(terms).ok()?;
        self.builder
            .level(problem::objective::Level::new(
                objective,
                0_i128,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .ok()?;

        Some(())
    }

    fn finish(
        self,
        km: &model::Model,
        spec: &super::SubMipSpec,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<super::ProjectedSubModel> {
        let sub_prob = self.builder.build().ok()?;
        let obj_source_terms = spec
            .override_objective
            .as_ref()
            .map_or_else(|| km.level_terms(spec.active_slot).len(), Vec::len);
        let build_ops = obj_source_terms
            .saturating_add(self.emitted_terms)
            .saturating_add(self.new_to_old.len().saturating_mul(2));
        frame.record(clock::CounterFamily::Scan, util::sat_u64(build_ops.max(1)));

        Some(super::ProjectedSubModel {
            sub_prob,
            fixed_dense: self.boxes.fixed,
            new_to_old: self.new_to_old,
        })
    }
}

/// Whether an objective without open columns meets the cutoff of `spec`, strictly so on the last
/// level. An overflow counts as meeting it.
fn fixed_objective_meets_cutoff(
    km: &model::Model,
    fixed_dense: &[Option<i64>],
    spec: &super::SubMipSpec,
) -> bool {
    let (None, Some(cutoff), Some(level)) = (
        &spec.override_objective,
        &spec.cutoff_objective_upper,
        km.levels().get(spec.active_slot),
    ) else {
        return true;
    };
    let Some(value) = fixed_objective(km, spec.active_slot, fixed_dense)
        .and_then(|fixed| level.offset.checked_add(fixed))
        .map(number::Rational::from)
    else {
        return true;
    };

    if level.position == problem::objective::Position::Last {
        value < *cutoff
    } else {
        value <= *cutoff
    }
}
