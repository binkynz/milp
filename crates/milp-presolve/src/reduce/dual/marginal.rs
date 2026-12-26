//! Cost-profile ordering and side-wise marginal singleton fixing helpers.

use std::cmp::Ordering;

use milp_core::{domain, problem};

use super::super::super::{math, record, working};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MarginalRowSide {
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
pub(super) struct LevelSpec {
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

pub(super) struct MarginalContext<'a> {
    pub(super) live_degrees: &'a [u32],
    pub(super) is_merged_head: &'a [bool],
    pub(super) pinned_objs: &'a [bool],
    pub(super) level_order: &'a [LevelSpec],
    pub(super) has_tol_before_last: bool,
}

pub(super) fn build_level_metadata(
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
        let coeff = obj.coeff(col_slot);
        profile = profile.merge_term(obj_idx, coeff);
    }

    profile
}

fn touches_pinned_objective(ws: &working::Working, pinned_objs: &[bool], col_slot: u32) -> bool {
    ws.form.objectives.iter().enumerate().any(|(idx, obj)| {
        pinned_objs.get(idx).copied().unwrap_or(false) && obj.coeff(col_slot) != 0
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
        let l_c = obj.coeff(lhs.col_slot).unsigned_abs();
        let r_c = obj.coeff(rhs.col_slot).unsigned_abs();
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

/// What one term contributes to a marginal row.
enum TermRole {
    /// Stays at its worst activity, the given one.
    Rest(i128),
    /// May be fixed at its cheapest bound.
    Candidate(MarginalCandidate, problem::column::Integrality),
}

/// Terms of a marginal row split by role.
struct MarginalSplit {
    /// Summed worst activity of the terms that are not fixed.
    rest_worst: i128,
    continuous: Vec<MarginalCandidate>,
    integers: Vec<MarginalCandidate>,
}

impl MarginalSplit {
    /// Splits `terms`, or returns `None` when an activity overflows or is unbounded.
    fn of(
        ws: &working::Working,
        ctx: &MarginalContext<'_>,
        terms: &[(u32, i64)],
        side: MarginalRowSide,
    ) -> Option<Self> {
        let mut split = Self {
            rest_worst: 0,
            continuous: Vec::new(),
            integers: Vec::new(),
        };
        for &(col_slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            match term_role(ws, ctx, (col_slot, coeff), side)? {
                TermRole::Rest(worst) => split.keep(worst)?,
                TermRole::Candidate(cand, problem::column::Integrality::Continuous) => {
                    split.continuous.push(cand);
                }
                TermRole::Candidate(cand, problem::column::Integrality::Integer) => {
                    split.integers.push(cand);
                }
            }
        }
        Some(split)
    }

    /// Adds a term of worst activity `worst` to the rest.
    fn keep(&mut self, worst: i128) -> Option<()> {
        self.rest_worst = self.rest_worst.checked_add(worst)?;
        Some(())
    }

    /// Orders the candidates to fix, moving the ones left out into the rest.
    fn into_plan(
        mut self,
        objectives: &[working::WorkingObjective],
        level_order: &[LevelSpec],
        side: MarginalRowSide,
    ) -> Option<(Vec<MarginalCandidate>, i128)> {
        let by_ratio = |lhs: &MarginalCandidate, rhs: &MarginalCandidate| {
            cmp_candidate_order(lhs, rhs, objectives, level_order)
        };
        let mut continuous = std::mem::take(&mut self.continuous);
        let mut integers = std::mem::take(&mut self.integers);
        continuous.sort_by(by_ratio);
        integers.sort_by(by_ratio);

        let mut plan = Vec::with_capacity(continuous.len().saturating_add(integers.len()));
        if let Some(first_cont) = continuous.first() {
            // Only the best integer candidate may precede the divisible ones.
            for (rank, cand) in integers.into_iter().enumerate() {
                if rank == 0
                    && cmp_ratio_desc(&cand, first_cont, objectives, level_order)
                        != Ordering::Greater
                {
                    plan.push(cand);
                } else {
                    self.keep(worst_act(&cand, side))?;
                }
            }
            plan.extend_from_slice(&continuous);
        } else if let Some(weight) = integers.first().map(|top| top.abs_coeff) {
            for cand in integers {
                if cand.abs_coeff == weight {
                    plan.push(cand);
                } else {
                    self.keep(worst_act(&cand, side))?;
                }
            }
        }
        Some((plan, self.rest_worst))
    }
}

/// Whether `col_slot` appears in one live row only and nothing else pins it.
fn is_open_singleton(ws: &working::Working, ctx: &MarginalContext<'_>, col_slot: u32) -> bool {
    let col_idx = col_slot as usize;
    ctx.live_degrees.get(col_idx).copied() == Some(1)
        && !ws.cols.eliminated.get(col_idx).copied().unwrap_or(true)
        && !ctx.is_merged_head.get(col_idx).copied().unwrap_or(false)
        && ws.cols.col_guards.get(col_idx).copied() == Some(working::Guard::Open)
        && !ws.cols.is_level_col(col_idx)
        && !super::super::has_live_indicator_or_card(ws, col_idx)
        && !touches_pinned_objective(ws, ctx.pinned_objs, col_slot)
}

fn term_role(
    ws: &working::Working,
    ctx: &MarginalContext<'_>,
    (col_slot, coeff): (u32, i64),
    side: MarginalRowSide,
) -> Option<TermRole> {
    let col_idx = col_slot as usize;
    let bounds = ws.cols.boxes.get(col_idx).copied()?;
    let open = ws.cols.opens.get(col_idx).copied()?;
    let kind = ws.cols.kinds.get(col_idx).copied()?;
    let (min_opt, max_opt) = term_activity(coeff, bounds, open)?;
    let rest = || {
        match side {
            MarginalRowSide::Upper => max_opt,
            MarginalRowSide::Lower => min_opt,
        }
        .map(TermRole::Rest)
    };
    if !is_open_singleton(ws, ctx, col_slot)
        || !open.both_bounded()
        || bounds.lower() >= bounds.upper()
    {
        return rest();
    }
    let cost = column_cost_profile(ws, col_slot);
    // The bound that uses up the row; worth fixing at only when it does not cost.
    let at_upper = (coeff > 0) == (side == MarginalRowSide::Upper);
    if matches!(cost, LexCostProfile::Mixed)
        || (!cost.is_zero() && at_upper == cost.is_nonnegative())
    {
        return rest();
    }
    let (min_act, max_act) = (min_opt?, max_opt?);
    let abs_cost = match cost.single_coeff() {
        Some((_, val)) => val.unsigned_abs(),
        None if cost.is_zero() => 0,
        None => 1,
    };
    let candidate = MarginalCandidate {
        col_slot,
        target: if at_upper {
            bounds.upper()
        } else {
            bounds.lower()
        },
        abs_cost,
        abs_coeff: coeff.unsigned_abs(),
        cost_profile: cost,
        min_act,
        max_act,
        delta_act: max_act.checked_sub(min_act)?,
    };
    Some(TermRole::Candidate(candidate, kind))
}

/// Plans the fixings of one row side, in order, with the activity they may use up.
fn plan_marginal_side(
    ws: &working::Working,
    ctx: &MarginalContext<'_>,
    terms: &[(u32, i64)],
    side: MarginalRowSide,
    rhs: i128,
) -> Option<(Vec<MarginalCandidate>, i128)> {
    let split = MarginalSplit::of(ws, ctx, terms, side)?;
    let total_cands = split.continuous.len().saturating_add(split.integers.len());
    if ws.form.objectives.len() > 1
        && total_cands > 1
        && !shares_single_objective(&split.continuous, &split.integers)
        && ctx.has_tol_before_last
    {
        return None;
    }
    let (plan, rest_worst) = split.into_plan(&ws.form.objectives, ctx.level_order, side)?;
    let relaxed = plan
        .iter()
        .try_fold(0_i128, |acc, cand| acc.checked_add(relax_act(cand, side)))?;
    let capacity = match side {
        MarginalRowSide::Upper => rhs.checked_sub(rest_worst)?.checked_sub(relaxed)?,
        MarginalRowSide::Lower => rest_worst.checked_add(relaxed)?.checked_sub(rhs)?,
    };
    Some((plan, capacity))
}

pub(super) fn fix_marginal_side(
    ws: &mut working::Working,
    ctx: &MarginalContext<'_>,
    terms: &[(u32, i64)],
    side: MarginalRowSide,
    rhs: i128,
) -> Result<bool, record::Contradiction> {
    let Some((plan, mut remaining)) = plan_marginal_side(ws, ctx, terms, side, rhs) else {
        return Ok(false);
    };
    let mut progress = false;
    for cand in plan {
        // Every candidate moves the activity, so a negative capacity stops at the first.
        if remaining < cand.delta_act {
            break;
        }
        progress |= ws.try_fix(cand.col_slot, cand.target, record::Fixing::Dual, None)?;
        remaining = remaining.saturating_sub(cand.delta_act);
    }
    Ok(progress)
}
