//! Trial bound-propagation committers, fixing-ratio gates, and neighborhood cut rows.

use milp_core::{clock, domain, invariant, problem, space, util};
use milp_exact::number;
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};
use milp_model::policy;

use crate::verify::completion_stage::setup;
use crate::{adapter_budget, submip, verify};

pub(super) struct TrialPropCtx<'a> {
    pub(super) trial_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) prop_active: &'a mut bool,
    pub(super) prop_budget: u64,
    pub(super) prop_spent: &'a mut u64,
    pub(super) clock: &'a mut clock::DetClock,
}

pub(super) struct UnfixedIntTracker {
    fixed_flags: Vec<bool>,
    free_ints: usize,
}

impl UnfixedIntTracker {
    pub(super) fn new(km: &model::Model, trail_state: &trail::Trail) -> Self {
        let mut fixed_flags = vec![true; km.num_cols()];
        let mut free_ints = 0_usize;
        for (slot, spec) in km.columns().iter().enumerate() {
            if spec.integrality == problem::column::Integrality::Integer
                && trail_state
                    .box_of(spec.id)
                    .is_some_and(|b| b.fixed_value().is_none())
            {
                if let Some(flag) = fixed_flags.get_mut(slot) {
                    *flag = false;
                }
                free_ints = free_ints.saturating_add(1);
            }
        }

        Self {
            fixed_flags,
            free_ints,
        }
    }

    pub(super) const fn free_ints(&self) -> usize {
        self.free_ints
    }

    pub(super) fn advance(
        &mut self,
        km: &model::Model,
        trail_state: &trail::Trail,
        prev_entries: usize,
    ) {
        let entries = trail_state.entries();
        let start = prev_entries.min(entries.len());
        for entry in entries.get(start..).unwrap_or(&[]) {
            let slot = entry.column.slot();
            if self.fixed_flags.get(slot).copied().unwrap_or(true) {
                continue;
            }
            if km
                .columns()
                .get(slot)
                .is_some_and(|s| s.integrality == problem::column::Integrality::Integer)
                && trail_state
                    .box_of(entry.column)
                    .is_some_and(|b| b.fixed_value().is_some())
                && let Some(flag) = self.fixed_flags.get_mut(slot)
            {
                *flag = true;
                self.free_ints = self.free_ints.saturating_sub(1);
            }
        }
    }
}

pub(super) fn prop_budget_sub_ticks(km: &model::Model, heur_policy: &policy::HeurPolicy) -> u64 {
    let nnz = util::sat_u64(km.total_nnz().max(1));
    let scaled_sub = clock::DetClock::work_units_to_sub_ticks((nnz / 2).max(1_024));
    let cap_eighth = heur_policy.submip.submip_work_cap.sub_ticks() / 8;

    scaled_sub.min(cap_eighth)
}

pub(super) fn try_commit_fixing(
    ctx: &mut TrialPropCtx<'_>,
    col_id: problem::column::Id,
    val: i64,
) -> Result<Option<bool>, invariant::Error> {
    let Some(cbox) = ctx.trial_trail.box_of(col_id) else {
        return Ok(None);
    };
    if !verify::in_endpoint_box_i64(cbox.lower, cbox.upper, val) {
        return Ok(None);
    }
    if cbox.fixed_value() == Some(val) {
        return Ok(Some(false));
    }

    let mut scope = trail_scope::PropagationScope::new(ctx.trial_trail, ctx.prop);
    if !verify::push_decision_checked(
        scope.trail_mut(),
        trail::Literal::lower(col_id, val),
        &"neighborhood::try_commit_fixing::lower",
    )? || !verify::propagate_literal_checked(
        scope.trail_mut(),
        trail::Literal::upper(col_id, val),
        trail::TrailReason::Decision,
        &"neighborhood::try_commit_fixing::upper",
    )? {
        return Ok(None);
    }

    if !*ctx.prop_active {
        scope.commit();
        return Ok(Some(true));
    }

    let rem = ctx.prop_budget.saturating_sub(*ctx.prop_spent);
    if rem == 0 {
        *ctx.prop_active = false;
        scope.commit();
        return Ok(Some(true));
    }

    let mut pframe = ctx.clock.push_frame_sub_ticks(rem);
    let (tr_ref, prop_ref) = scope.parts();
    let out = prop_ref.propagate(tr_ref, ctx.st, ctx.level_id, None, pframe.clock_mut());
    *ctx.prop_spent = ctx.prop_spent.saturating_add(pframe.finish());

    match out {
        propagation::PropagateOutcome::Consistent { .. } => {
            scope.commit();
            Ok(Some(true))
        }
        propagation::PropagateOutcome::Conflict { .. } => {
            scope.rollback_and_record(ctx.clock);
            Ok(None)
        }
        propagation::PropagateOutcome::Invariant(err) => {
            scope.rollback();
            Err(err)
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            scope.rollback_and_record(ctx.clock);
            let mut fix_scope = trail_scope::TrailScope::new(ctx.trial_trail);
            if !verify::push_decision_checked(
                &mut fix_scope,
                trail::Literal::lower(col_id, val),
                &"neighborhood::try_commit_fixing_reapply::lower",
            )? || !verify::propagate_literal_checked(
                &mut fix_scope,
                trail::Literal::upper(col_id, val),
                trail::TrailReason::Decision,
                &"neighborhood::try_commit_fixing_reapply::upper",
            )? {
                return Ok(None);
            }
            fix_scope.commit();
            Ok(Some(true))
        }
    }
}

pub(super) fn try_commit_interval(
    ctx: &mut TrialPropCtx<'_>,
    col_id: problem::column::Id,
    new_lower: Option<i64>,
    new_upper: Option<i64>,
) -> Result<bool, invariant::Error> {
    let mut scope = trail_scope::PropagationScope::new(ctx.trial_trail, ctx.prop);

    if let Some(fl) = new_lower
        && !verify::push_decision_checked(
            scope.trail_mut(),
            trail::Literal::lower(col_id, fl),
            &"neighborhood::try_commit_interval::lower",
        )?
    {
        return Ok(false);
    }
    if let Some(ce) = new_upper
        && !verify::propagate_literal_checked(
            scope.trail_mut(),
            trail::Literal::upper(col_id, ce),
            trail::TrailReason::Decision,
            &"neighborhood::try_commit_interval::upper",
        )?
    {
        return Ok(false);
    }

    if !*ctx.prop_active {
        scope.commit();
        return Ok(true);
    }

    let rem = ctx.prop_budget.saturating_sub(*ctx.prop_spent);
    if rem == 0 {
        *ctx.prop_active = false;
        scope.commit();
        return Ok(true);
    }

    let mut pframe = ctx.clock.push_frame_sub_ticks(rem);
    let (tr_ref, prop_ref) = scope.parts();
    let out = prop_ref.propagate(tr_ref, ctx.st, ctx.level_id, None, pframe.clock_mut());
    *ctx.prop_spent = ctx.prop_spent.saturating_add(pframe.finish());

    match out {
        propagation::PropagateOutcome::Consistent { .. } => {
            scope.commit();
            Ok(true)
        }
        propagation::PropagateOutcome::Conflict { .. } => {
            scope.rollback_and_record(ctx.clock);
            Ok(false)
        }
        propagation::PropagateOutcome::Invariant(err) => {
            scope.rollback();
            Err(err)
        }
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            *ctx.prop_active = false;
            scope.rollback_and_record(ctx.clock);
            Ok(false)
        }
    }
}

/// Integer fixings committed one at a time on a propagated trail of the neighborhood.
pub(super) struct TrialFixings<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    cancel: Option<&'a clock::CancelToken>,
    level_id: problem::objective::LevelId,
    trail: trail::Trail,
    prop: propagation::Propagation,
    prop_active: bool,
    prop_budget: u64,
    prop_spent: u64,
    unfixed: UnfixedIntTracker,
    pub(super) fixed: Vec<(problem::column::Id, i64)>,
}

impl<'a> TrialFixings<'a> {
    /// Propagates the starting boxes. `None` when they admit no point or the setup does not fit.
    pub(super) fn start(
        km: &'a model::Model,
        st: &'a structure::Structure,
        ctx: &super::SubMipContext<'_>,
        cancel: Option<&'a clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Self>, invariant::Error> {
        let prop_budget = prop_budget_sub_ticks(km, ctx.heur_policy);
        let base_req = setup::BaseRequest {
            km,
            st,
            shared_model: ctx.shared_model,
            root_prop: ctx.root_prop,
            local_boxes: ctx.local_boxes,
            active_slot: ctx.active_slot,
            built_trail: None,
            first_run: setup::FirstRun::Capped(prop_budget),
        };
        let setup::BaseState::Ready(base) = setup::base_propagation(base_req, clock)? else {
            return Ok(None);
        };
        let unfixed = UnfixedIntTracker::new(km, &base.trail);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.num_cols().div_ceil(8).max(1)).unwrap_or(1),
        );

        Ok(Some(Self {
            km,
            st,
            cancel,
            level_id: setup::objective_level_id(km, ctx.active_slot),
            trail: base.trail,
            prop: base.prop,
            prop_active: base.settled,
            prop_budget,
            prop_spent: base.first_run_sub_ticks,
            unfixed,
            fixed: Vec::new(),
        }))
    }

    pub(super) const fn free_ints(&self) -> usize {
        self.unfixed.free_ints()
    }

    /// Whether fixings are still propagated.
    pub(super) const fn is_propagating(&self) -> bool {
        self.prop_active
    }

    pub(super) const fn trail(&self) -> &trail::Trail {
        &self.trail
    }

    fn trial_ctx<'b>(&'b mut self, clock: &'b mut clock::DetClock) -> TrialPropCtx<'b> {
        TrialPropCtx {
            trial_trail: &mut self.trail,
            prop: &mut self.prop,
            st: self.st,
            level_id: self.level_id,
            prop_active: &mut self.prop_active,
            prop_budget: self.prop_budget,
            prop_spent: &mut self.prop_spent,
            clock,
        }
    }

    /// Fixes `col` to `val` unless that conflicts.
    pub(super) fn fix(
        &mut self,
        col: problem::column::Id,
        val: i64,
        clock: &mut clock::DetClock,
    ) -> Result<(), invariant::Error> {
        let prev_entries = self.trail.entries().len();
        if let Some(is_new) = try_commit_fixing(&mut self.trial_ctx(clock), col, val)? {
            if is_new {
                self.fixed.push((col, val));
            }
            self.unfixed.advance(self.km, &self.trail, prev_entries);
        }

        Ok(())
    }

    /// Fixes every candidate in order while at least two integers are free. Returns `false` when
    /// the run is cancelled.
    pub(super) fn fix_all(
        &mut self,
        cands: impl IntoIterator<Item = (problem::column::Id, i64)>,
        clock: &mut clock::DetClock,
    ) -> Result<bool, invariant::Error> {
        let mut scan = adapter_budget::BatchedScan::new(16);
        for (col, val) in cands {
            if clock::CancelToken::any_cancelled(self.cancel) {
                return Ok(false);
            }
            if clock.is_frame_expired() || self.free_ints() <= 1 {
                break;
            }
            scan.add(1, clock);
            self.fix(col, val, clock)?;
        }
        scan.flush(clock);

        Ok(true)
    }

    /// Whether to go on fixing toward `target` fixed columns.
    pub(super) fn wants_more(&self, target: usize, clock: &clock::DetClock) -> bool {
        self.fixed.len() < target
            && self.free_ints() > 1
            && !clock.is_frame_expired()
            && !clock::CancelToken::any_cancelled(self.cancel)
    }

    /// Tightens the given sides of `col` unless that conflicts. Returns `true` if kept.
    pub(super) fn tighten(
        &mut self,
        col: problem::column::Id,
        new_lower: Option<i64>,
        new_upper: Option<i64>,
        clock: &mut clock::DetClock,
    ) -> Result<bool, invariant::Error> {
        let prev_entries = self.trail.entries().len();
        let is_kept = try_commit_interval(&mut self.trial_ctx(clock), col, new_lower, new_upper)?;
        if is_kept {
            self.unfixed.advance(self.km, &self.trail, prev_entries);
        }

        Ok(is_kept)
    }
}

/// Integers to fix out of `total_ints` for the policy's fixing ratio, leaving at least one free.
pub(super) fn fixing_target(total_ints: usize, submip_policy: &policy::SubMipPolicy) -> usize {
    let per_mille = usize::try_from(submip_policy.min_fixing_ratio_per_mille.get())
        .unwrap_or(0)
        .min(999);

    total_ints
        .saturating_mul(per_mille)
        .div_ceil(1_000)
        .min(total_ints.saturating_sub(1))
}

pub(super) fn meets_fixing_ratio(
    total_ints: usize,
    fixed_count: usize,
    min_ratio_per_mille: policy::PerMille,
) -> bool {
    if total_ints == 0 {
        return false;
    }
    util::ratio_per_mille(fixed_count, total_ints) >= min_ratio_per_mille.get()
        && fixed_count < total_ints
}

pub(super) fn build_binary_hamming_row(
    targets: &[(problem::column::Id, i64)],
    radius: usize,
) -> Option<submip::SubMipExtraRow> {
    let mut terms = Vec::with_capacity(targets.len());
    let mut ones_count: i64 = 0;

    for &(col, val) in targets {
        if val == 0 {
            terms.push((col, 1_i64));
        } else if val == 1 {
            terms.push((col, -1_i64));
            ones_count = ones_count.saturating_add(1);
        }
    }
    if terms.is_empty() {
        return None;
    }

    let k = i64::try_from(radius).ok()?;
    let rhs = k.saturating_sub(ones_count);

    Some(submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(rhs),
    })
}

pub(super) struct DistanceTerms {
    pub(super) terms: Vec<(problem::column::Id, i64)>,
    pub(super) ones: i128,
    pub(super) tracked_vars: usize,
    pub(super) extra_cols: Vec<problem::column::Column>,
    pub(super) extra_rows: Vec<submip::SubMipExtraRow>,
}

pub(super) fn derive_local_branching_radius(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    incumbent: &[number::Rational],
    relaxation: Option<&space::Relaxed>,
    tracked_vars: usize,
    submip_policy: &policy::SubMipPolicy,
    clock: &mut clock::DetClock,
) -> usize {
    let free_per_mille =
        usize::try_from(1_000_u32.saturating_sub(submip_policy.min_fixing_ratio_per_mille.get()))
            .unwrap_or(500);
    let policy_k = tracked_vars
        .saturating_mul(free_per_mille)
        .checked_div(2_000)
        .unwrap_or(2)
        .max(2);

    let Some(rel) = relaxation else {
        return policy_k.min(tracked_vars);
    };

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    let mut frac_dist = 0.0_f64;
    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let lo_ep = local_boxes
            .and_then(|boxes| boxes.get(c))
            .map_or(spec.lower, |b| b.lower);
        let hi_ep = local_boxes
            .and_then(|boxes| boxes.get(c))
            .map_or(spec.upper, |b| b.upper);
        let (Some(lo), Some(hi)) = (lo_ep.finite(), hi_ep.finite()) else {
            continue;
        };
        if lo >= hi {
            continue;
        }
        let Some(rx) = rel.value(spec.id) else {
            continue;
        };
        if !rx.is_finite() {
            continue;
        }
        if let Some(iv) = incumbent.get(c).and_then(verify::rational_to_i64) {
            let diff = ((rx - (iv as f64)).abs() / ((hi - lo) as f64).max(1.0)).clamp(0.0, 1.0);
            if diff > 0.05 {
                frac_dist += diff;
            }
        }
    }

    let frac_k = if frac_dist > 0.5 {
        (frac_dist.ceil() as usize).saturating_mul(2).max(2)
    } else {
        policy_k
    };

    frac_k
        .min(policy_k.max(frac_k / 2))
        .clamp(2, tracked_vars.max(2))
        .min(tracked_vars)
}

impl DistanceTerms {
    /// Tracks a binary column at `val`; other values add nothing.
    fn add_binary(&mut self, col: problem::column::Id, val: i64) {
        let coeff = match val {
            0 => 1,
            1 => {
                self.ones = self.ones.saturating_add(1);
                -1
            }
            _ => return,
        };
        self.terms.push((col, coeff));
        self.tracked_vars = self.tracked_vars.saturating_add(1);
    }

    /// Tracks whether a general integer over `[lo, hi]` leaves `val`, with a binary per direction.
    /// `None` when a slack column cannot be built.
    fn add_general(
        &mut self,
        base_cols: usize,
        col: problem::column::Id,
        (lo, hi): (i64, i64),
        val: i64,
    ) -> Option<()> {
        let down_span = i128::from(val).checked_sub(i128::from(lo))?;
        let up_span = i128::from(hi).checked_sub(i128::from(val))?;
        let fits = |span: i128| span == 0 || domain::Coefficient::admits(span);
        if !fits(down_span) || !fits(up_span) {
            return Some(());
        }

        let mut slacks = Vec::with_capacity(2);
        if down_span > 0 {
            let coeff = i64::try_from(down_span).ok()?;
            slacks.push(self.add_slack(base_cols, (col, coeff), domain::Range::AtLeast(val))?);
        }
        if up_span > 0 {
            let coeff = i64::try_from(up_span.checked_neg()?).ok()?;
            slacks.push(self.add_slack(base_cols, (col, coeff), domain::Range::AtMost(val))?);
        }
        if slacks.len() == 2 {
            self.extra_rows.push(submip::SubMipExtraRow {
                terms: slacks.into_iter().map(|slack| (slack, 1)).collect(),
                range: domain::Range::AtMost(1),
            });
        }
        self.tracked_vars = self.tracked_vars.saturating_add(1);

        Some(())
    }

    /// Adds a binary that relaxes `col` in `range` by `coeff` when it is one.
    fn add_slack(
        &mut self,
        base_cols: usize,
        (col, coeff): (problem::column::Id, i64),
        range: domain::Range,
    ) -> Option<problem::column::Id> {
        let slot = u32::try_from(base_cols.checked_add(self.extra_cols.len())?).ok()?;
        let slack = problem::column::Id::new(slot);
        self.extra_cols
            .push(problem::column::Column::binary().ok()?);
        self.extra_rows.push(submip::SubMipExtraRow {
            terms: vec![(col, 1), (slack, coeff)],
            range,
        });
        self.terms.push((slack, 1));

        Some(slack)
    }
}

/// Finite bounds of `spec` inside `local`, unless a side is open or the box holds one value.
fn open_finite_box(spec: &model::ColumnSpec, local: Option<&trail::ColBox>) -> Option<(i64, i64)> {
    let local_lo = local.and_then(|cbox| cbox.lower.finite());
    let local_hi = local.and_then(|cbox| cbox.upper.finite());
    let lo = spec.lower.finite().max(local_lo)?;
    let hi = match (spec.upper.finite(), local_hi) {
        (Some(root), Some(local)) => root.min(local),
        (root, local) => root.or(local)?,
    };

    (lo < hi).then_some((lo, hi))
}

/// Terms measuring the distance to `incumbent` over the open bounded integer columns.
pub(super) fn collect_distance_slacks(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    incumbent: &[number::Rational],
) -> Option<DistanceTerms> {
    let mut out = DistanceTerms {
        terms: Vec::new(),
        ones: 0,
        tracked_vars: 0,
        extra_cols: Vec::new(),
        extra_rows: Vec::new(),
    };
    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let local = local_boxes.and_then(|boxes| boxes.get(c));
        let Some((lo, hi)) = open_finite_box(spec, local) else {
            continue;
        };
        let val = incumbent.get(c).and_then(verify::rational_to_i64);
        if (lo, hi) == (0, 1) {
            if let Some(val) = val {
                out.add_binary(spec.id, val);
            }
            continue;
        }
        let val = val.unwrap_or(lo).clamp(lo, hi);
        out.add_general(km.num_cols(), spec.id, (lo, hi), val)?;
    }

    Some(out)
}

pub(super) fn build_strict_cutoff_rows(
    km: &model::Model,
    active_slot: usize,
    incumbent_obj: &number::Rational,
) -> Vec<submip::SubMipExtraRow> {
    let Some(level) = km.levels().get(active_slot) else {
        return Vec::new();
    };
    let terms_slice = km.level_terms(active_slot);
    if terms_slice.is_empty() {
        return Vec::new();
    }

    let shifted_obj = incumbent_obj.clone() - number::Rational::from(level.offset);
    let Some(obj_f64) = verify::rational_to_f64(&shifted_obj) else {
        return Vec::new();
    };
    if !obj_f64.is_finite() {
        return Vec::new();
    }

    let eps = if level.grid.is_some() { 1.0 } else { 1e-4 };
    let cutoff_i64 = if let Some(int_v) = shifted_obj.as_i128() {
        let step = 1_i128;
        let Ok(c) = i64::try_from(int_v.saturating_sub(step)) else {
            return Vec::new();
        };
        c
    } else {
        let f = (obj_f64 - eps).floor();
        if f >= (i64::MAX as f64) || f <= (i64::MIN as f64) {
            return Vec::new();
        }
        verify::round_f64_in_box(
            domain::Endpoint::Finite(i64::MIN / 4),
            domain::Endpoint::Finite(i64::MAX / 4),
            f,
        )
    };

    let terms = terms_slice.iter().map(|t| (t.column, t.coeff)).collect();

    vec![submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(cutoff_i64),
    }]
}
