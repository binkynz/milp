//! Global dual lock fixing and marginal singleton bound exchange.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::{clock, domain, problem, space};
use milp_model::policy;

use super::{math, record, reduce, reduce_dominance, working};

pub(crate) fn dual_fix_with_policy(
    ws: &mut working::Working,
    problem: &problem::Problem,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = reduce_dominance::fix_dominated_cols_with_policy(
        ws,
        acceptance,
        probing_roi,
        reduce_dominance::DominanceScope::OpenOnly,
        cancel,
        clock,
    )?;
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(progress);
    }
    ws.recompute_locks(problem, clock);

    for idx in 0..ws.cols.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
        {
            continue;
        }
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let locks = ws.lock_counts(slot);
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let target = if locks.down == 0 && all_nonneg && !o.lower_open {
            Some(b.lower())
        } else if locks.up == 0 && all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target {
            match ws.fix_column(slot, val, record::Fixing::Dual, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= run_marginal_singletons(ws, problem, cancel, clock)?;
    }

    Ok(progress)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MarginalRowSide {
    Lower,
    Upper,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexCostProfile {
    ZeroAll,
    Single { obj_idx: usize, coeff: i128 },
    ParetoNonNegative,
    ParetoNonPositive,
    Mixed,
}

impl LexCostProfile {
    const fn is_zero(self) -> bool {
        matches!(self, Self::ZeroAll)
    }

    const fn is_nonnegative(self) -> bool {
        match self {
            Self::ZeroAll | Self::ParetoNonNegative => true,
            Self::Single { coeff, .. } => coeff >= 0,
            Self::ParetoNonPositive | Self::Mixed => false,
        }
    }

    const fn single_coeff(self) -> Option<(usize, i128)> {
        match self {
            Self::Single { obj_idx, coeff } => Some((obj_idx, coeff)),
            Self::ZeroAll | Self::ParetoNonNegative | Self::ParetoNonPositive | Self::Mixed => None,
        }
    }

    fn merge_term(self, obj_idx: usize, coeff: i128) -> Self {
        if coeff == 0 {
            return self;
        }
        match self {
            Self::ZeroAll => Self::Single { obj_idx, coeff },
            Self::Single {
                obj_idx: prev_idx,
                coeff: prev_coeff,
            } => {
                if prev_idx == obj_idx {
                    Self::Single { obj_idx, coeff }
                } else if prev_coeff > 0 && coeff > 0 {
                    Self::ParetoNonNegative
                } else if prev_coeff < 0 && coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonNegative => {
                if coeff > 0 {
                    Self::ParetoNonNegative
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonPositive => {
                if coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::Mixed => Self::Mixed,
        }
    }
}

#[derive(Clone, Copy)]
struct LevelSpec {
    obj_slot: usize,
    rule: problem::objective::HoldRule,
    position: problem::objective::Position,
}

#[derive(Clone, Copy)]
struct MarginalCandidate {
    col_slot: u32,
    target: i64,
    abs_cost: u128,
    abs_coeff: u64,
    cost_profile: LexCostProfile,
    min_act: i128,
    max_act: i128,
    delta_act: i128,
}

struct MarginalContext<'a> {
    live_degrees: &'a [u32],
    is_merged_head: &'a [bool],
    pinned_objs: &'a [bool],
    level_order: &'a [LevelSpec],
    has_tol_before_last: bool,
}

fn run_marginal_singletons(
    ws: &mut working::Working,
    problem: &problem::Problem,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let live_degrees = count_live_degrees(ws, clock);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }
    let mut is_merged_head = vec![false; ws.cols.boxes.len()];
    for merge in ws.xform.merges() {
        if let Some(flag) = is_merged_head.get_mut(merge.rep as usize) {
            *flag = true;
        }
    }
    let (pinned_objs, level_order, has_tol_before_last) =
        build_level_metadata(problem, ws.form.objectives.len());
    let ctx = MarginalContext {
        live_degrees: &live_degrees,
        is_merged_head: &is_merged_head,
        pinned_objs: &pinned_objs,
        level_order: &level_order,
        has_tol_before_last,
    };

    let row_count = ws.form.rows.len();
    let mut terms: Vec<(u32, i64)> = Vec::new();
    let mut progress = false;
    let mut skip_batch = 0_usize;

    for row_idx in 0..row_count {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row) = ws.form.rows.get(row_idx) else {
            continue;
        };
        if !row.live
            || row.guard != working::Guard::Open
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
            || (row.upper.is_none() && row.lower.is_none())
        {
            skip_batch = skip_batch.saturating_add(1);
            if skip_batch >= 8 {
                clock.record(clock::CounterFamily::Detection, 1);
                skip_batch = 0;
            }
            continue;
        }
        if skip_batch > 0 {
            clock.record(clock::CounterFamily::Detection, 1);
            skip_batch = 0;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut has_singleton = false;
        let mut has_coupled = false;
        for &(col_slot, coeff) in &row.terms {
            if coeff != 0
                && let Ok(idx) = usize::try_from(col_slot)
                && let Some(&deg) = live_degrees.get(idx)
            {
                if deg == 1 {
                    has_singleton = true;
                } else if deg >= 2 {
                    has_coupled = true;
                }
            }
        }
        if !has_singleton || !has_coupled {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        terms.clear();
        terms.extend_from_slice(&row.terms);
        let upper = row.upper;
        let lower = row.lower;

        if let Some(rhs) = upper {
            progress |= fix_marginal_side(ws, &ctx, &terms, MarginalRowSide::Upper, rhs)?;
        }
        if let Some(rhs) = lower {
            progress |= fix_marginal_side(ws, &ctx, &terms, MarginalRowSide::Lower, rhs)?;
        }
    }
    if skip_batch > 0 {
        clock.record(clock::CounterFamily::Detection, 1);
    }

    Ok(progress)
}

fn count_live_degrees(ws: &working::Working, clock: &mut clock::DetClock) -> Vec<u32> {
    let mut degrees = vec![0_u32; ws.cols.boxes.len()];
    let mut ops = ws.cols.boxes.len();
    for row in &ws.form.rows {
        if !row.live {
            continue;
        }
        ops = ops.saturating_add(row.terms.len());
        for &(col_slot, coeff) in &row.terms {
            if coeff != 0
                && let Ok(col_idx) = usize::try_from(col_slot)
                && let Some(deg) = degrees.get_mut(col_idx)
            {
                *deg = deg.saturating_add(1);
            }
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ops.div_ceil(4).max(1)).unwrap_or(1),
    );

    degrees
}

fn build_level_metadata(
    problem: &problem::Problem,
    num_objs: usize,
) -> (Vec<bool>, Vec<LevelSpec>, bool) {
    let mut pinned = vec![false; num_objs];
    let mut level_order = Vec::new();
    for (_, lvl) in problem.objectives().levels() {
        let obj_slot = lvl.objective().slot();
        level_order.push(LevelSpec {
            obj_slot,
            rule: lvl.rule(),
            position: lvl.position(),
        });
        if (lvl.row().is_some() || lvl.grid().is_some_and(|g| g > 1))
            && let Some(flag) = pinned.get_mut(obj_slot)
        {
            *flag = true;
        }
    }

    let has_tol_before_last = if num_objs <= 1 {
        false
    } else {
        let mut covered = vec![false; num_objs];
        for lvl in &level_order {
            if let Some(slot) = covered.get_mut(lvl.obj_slot) {
                *slot = true;
            }
        }
        !covered.into_iter().all(|c| c)
            || level_order.iter().any(|lvl| {
                lvl.position == problem::objective::Position::Earlier
                    && lvl.rule != problem::objective::HoldRule::Exact
            })
    };

    (pinned, level_order, has_tol_before_last)
}

fn column_cost_profile(ws: &working::Working, col_slot: u32) -> LexCostProfile {
    let mut profile = LexCostProfile::ZeroAll;
    for (obj_idx, obj) in ws.form.objectives.iter().enumerate() {
        let coeff = obj.terms.get(&col_slot).copied().unwrap_or(0);
        profile = profile.merge_term(obj_idx, coeff);
    }

    profile
}

fn touches_pinned_objective(ws: &working::Working, pinned_objs: &[bool], col_slot: u32) -> bool {
    ws.form.objectives.iter().enumerate().any(|(idx, obj)| {
        pinned_objs.get(idx).copied().unwrap_or(false)
            && obj.terms.get(&col_slot).copied().unwrap_or(0) != 0
    })
}

fn term_activity(
    coeff: i64,
    bounds: domain::Bounds,
    open: math::Open,
) -> Option<(Option<i128>, Option<i128>)> {
    let a = i128::from(coeff);
    if coeff > 0 {
        let min = if open.lower_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        let max = if open.upper_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        Some((min, max))
    } else {
        let min = if open.upper_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        let max = if open.lower_open {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        Some((min, max))
    }
}

fn worst_act(cand: &MarginalCandidate, side: MarginalRowSide) -> i128 {
    match side {
        MarginalRowSide::Upper => cand.max_act,
        MarginalRowSide::Lower => cand.min_act,
    }
}

fn relax_act(cand: &MarginalCandidate, side: MarginalRowSide) -> i128 {
    match side {
        MarginalRowSide::Upper => cand.min_act,
        MarginalRowSide::Lower => cand.max_act,
    }
}

fn mul_u128_u64(a: u128, b: u64) -> (u64, u128) {
    let mask = u128::from(u64::MAX);
    let a_lo = a & mask;
    let a_hi = a >> 64;
    let b_wide = u128::from(b);
    let p_lo = a_lo.saturating_mul(b_wide);
    let p_hi = a_hi.saturating_mul(b_wide).saturating_add(p_lo >> 64);
    let top = u64::try_from(p_hi >> 64).unwrap_or(u64::MAX);
    let low = (p_hi << 64) | (p_lo & mask);

    (top, low)
}

fn cmp_ratio_desc(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[working::WorkingObjective],
    level_order: &[LevelSpec],
) -> Ordering {
    match (lhs.cost_profile.is_zero(), rhs.cost_profile.is_zero()) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        (false, false) => {}
    }

    if objectives.len() <= 1
        || (lhs.cost_profile.single_coeff().is_some()
            && lhs.cost_profile.single_coeff().map(|(i, _)| i)
                == rhs.cost_profile.single_coeff().map(|(i, _)| i))
    {
        let lhs_cross = mul_u128_u64(lhs.abs_cost, rhs.abs_coeff);
        let rhs_cross = mul_u128_u64(rhs.abs_cost, lhs.abs_coeff);
        return rhs_cross.cmp(&lhs_cross);
    }

    for lvl in level_order {
        let Some(obj) = objectives.get(lvl.obj_slot) else {
            continue;
        };
        let l_c = obj
            .terms
            .get(&lhs.col_slot)
            .copied()
            .unwrap_or(0)
            .unsigned_abs();
        let r_c = obj
            .terms
            .get(&rhs.col_slot)
            .copied()
            .unwrap_or(0)
            .unsigned_abs();
        let ord = mul_u128_u64(r_c, lhs.abs_coeff).cmp(&mul_u128_u64(l_c, rhs.abs_coeff));
        if ord != Ordering::Equal {
            return ord;
        }
    }

    Ordering::Equal
}

fn cmp_candidate_order(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[working::WorkingObjective],
    level_order: &[LevelSpec],
) -> Ordering {
    cmp_ratio_desc(lhs, rhs, objectives, level_order).then_with(|| lhs.col_slot.cmp(&rhs.col_slot))
}

fn shares_single_objective(
    continuous: &[MarginalCandidate],
    integers: &[MarginalCandidate],
) -> bool {
    let mut common: Option<usize> = None;
    for cand in continuous.iter().chain(integers) {
        if cand.cost_profile.is_zero() {
            continue;
        }
        let Some((obj_idx, _)) = cand.cost_profile.single_coeff() else {
            return false;
        };
        match common {
            None => common = Some(obj_idx),
            Some(prev) if prev != obj_idx => return false,
            _ => {}
        }
    }

    true
}

fn fix_marginal_side(
    ws: &mut working::Working,
    ctx: &MarginalContext<'_>,
    terms: &[(u32, i64)],
    side: MarginalRowSide,
    rhs: i128,
) -> Result<bool, record::Contradiction> {
    let mut rest_worst = 0_i128;
    let mut continuous = Vec::new();
    let mut integers = Vec::new();

    for &(col_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            return Ok(false);
        };
        let (Some(&bounds), Some(&open), Some(&kind), Some(&deg)) = (
            ws.cols.boxes.get(col_idx),
            ws.cols.opens.get(col_idx),
            ws.cols.kinds.get(col_idx),
            ctx.live_degrees.get(col_idx),
        ) else {
            return Ok(false);
        };
        let Some((min_opt, max_opt)) = term_activity(coeff, bounds, open) else {
            return Ok(false);
        };
        let term_worst = match side {
            MarginalRowSide::Upper => max_opt,
            MarginalRowSide::Lower => min_opt,
        };
        let add_to_rest = |acc: i128| -> Option<i128> { acc.checked_add(term_worst?) };

        let open_singleton = deg == 1
            && !ws.cols.eliminated.get(col_idx).copied().unwrap_or(true)
            && !ctx.is_merged_head.get(col_idx).copied().unwrap_or(false)
            && ws.cols.col_guards.get(col_idx).copied() == Some(working::Guard::Open)
            && !ws.cols.level_cols.get(col_idx).copied().unwrap_or(false)
            && !reduce::has_live_indicator_or_card(ws, col_idx)
            && !touches_pinned_objective(ws, ctx.pinned_objs, col_slot)
            && open.both_bounded()
            && bounds.lower() < bounds.upper();
        if !open_singleton {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let cost = column_cost_profile(ws, col_slot);
        if matches!(cost, LexCostProfile::Mixed) {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let profitable = if cost.is_zero() {
            true
        } else {
            let cost_nonneg = cost.is_nonnegative();
            match side {
                MarginalRowSide::Upper => (coeff > 0 && !cost_nonneg) || (coeff < 0 && cost_nonneg),
                MarginalRowSide::Lower => (coeff > 0 && cost_nonneg) || (coeff < 0 && !cost_nonneg),
            }
        };
        if !profitable {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(false);
            };
            rest_worst = next;
            continue;
        }

        let (Some(min_act), Some(max_act)) = (min_opt, max_opt) else {
            return Ok(false);
        };
        let Some(delta_act) = max_act.checked_sub(min_act) else {
            return Ok(false);
        };
        let target = match side {
            MarginalRowSide::Upper => {
                if coeff > 0 {
                    bounds.upper()
                } else {
                    bounds.lower()
                }
            }
            MarginalRowSide::Lower => {
                if coeff > 0 {
                    bounds.lower()
                } else {
                    bounds.upper()
                }
            }
        };
        let abs_cost = match cost.single_coeff() {
            Some((_, val)) => val.unsigned_abs(),
            None if cost.is_zero() => 0,
            None => 1,
        };
        let candidate = MarginalCandidate {
            col_slot,
            target,
            abs_cost,
            abs_coeff: coeff.unsigned_abs(),
            cost_profile: cost,
            min_act,
            max_act,
            delta_act,
        };
        match kind {
            problem::column::Integrality::Continuous => continuous.push(candidate),
            problem::column::Integrality::Integer => integers.push(candidate),
        }
    }

    if continuous.is_empty() && integers.is_empty() {
        return Ok(false);
    }
    let total_cands = continuous.len().saturating_add(integers.len());
    if ws.form.objectives.len() > 1
        && total_cands > 1
        && !shares_single_objective(&continuous, &integers)
        && ctx.has_tol_before_last
    {
        return Ok(false);
    }

    let objectives = &ws.form.objectives;
    let level_order = ctx.level_order;
    continuous.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));
    integers.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));

    let mut plan = Vec::with_capacity(total_cands);
    if let Some(first_cont) = continuous.first() {
        let mut int_iter = integers.iter();
        if let Some(top_int) = int_iter.next() {
            if cmp_ratio_desc(top_int, first_cont, objectives, level_order) != Ordering::Greater {
                plan.push(*top_int);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(top_int, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
            for rem in int_iter {
                let Some(next) = rest_worst.checked_add(worst_act(rem, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
        }
        plan.extend_from_slice(&continuous);
    } else if let Some(top_int) = integers.first() {
        let weight = top_int.abs_coeff;
        for item in integers {
            if item.abs_coeff == weight {
                plan.push(item);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(&item, side)) else {
                    return Ok(false);
                };
                rest_worst = next;
            }
        }
    }

    if plan.is_empty() {
        return Ok(false);
    }

    let mut plan_relax = 0_i128;
    for cand in &plan {
        let Some(next) = plan_relax.checked_add(relax_act(cand, side)) else {
            return Ok(false);
        };
        plan_relax = next;
    }

    let capacity = match side {
        MarginalRowSide::Upper => rhs
            .checked_sub(rest_worst)
            .and_then(|v| v.checked_sub(plan_relax)),
        MarginalRowSide::Lower => rest_worst
            .checked_add(plan_relax)
            .and_then(|v| v.checked_sub(rhs)),
    };
    let Some(mut remaining) = capacity else {
        return Ok(false);
    };
    if remaining < 0 {
        return Ok(false);
    }

    let mut progress = false;
    for cand in plan {
        if remaining < cand.delta_act {
            break;
        }
        match ws.fix_column(cand.col_slot, cand.target, record::Fixing::Dual, None) {
            working::BoundUpdate::Updated => {
                remaining = remaining.saturating_sub(cand.delta_act);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {
                remaining = remaining.saturating_sub(cand.delta_act);
            }
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(cand.col_slot),
                        row: None,
                    },
                ));
            }
        }
    }

    Ok(progress)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    #[test]
    fn run_marginal_singletons_meters_non_qualifying_rows_and_expires_tiny_frame() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..16).map(|_| b.add_binary().expect("bin")).collect();
        // Every variable has degree >= 2 across these 32 rows, so all rows fail `has_singleton`
        // after scanning every term.
        for r in 0..32_u32 {
            let terms: Vec<_> = x.iter().map(|&c| (c, 1)).collect();
            b.add_linear_domain(terms, domain::Range::AtMost(10), tag(r))
                .expect("row");
        }
        b.objective(x.iter().map(|&c| (c, 1)).collect())
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut deg_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = super::count_live_degrees(&ws, &mut deg_clk);
        let degree_only_sub = deg_clk.spent_sub_ticks();
        let before = clk.spent_sub_ticks();
        let progressed = super::run_marginal_singletons(&mut ws, &prob, None, &mut clk)
            .expect("run_marginal_singletons");
        assert!(!progressed);
        let after = clk.spent_sub_ticks();
        assert!(after.saturating_sub(before) > degree_only_sub);

        // Tiny frame above degree setup expires cleanly inside the non-qualifying row scan.
        let mut clk_tiny =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws_tiny = working::Working::from_problem(&prob, None, &mut clk_tiny).expect("ws2");
        let mut frame = clk_tiny.push_frame_sub_ticks(degree_only_sub.saturating_add(1));
        let progressed_tiny =
            super::run_marginal_singletons(&mut ws_tiny, &prob, None, frame.clock_mut())
                .expect("run_marginal_singletons_tiny");
        assert!(!progressed_tiny);
        assert!(frame.is_expired());
    }
}
