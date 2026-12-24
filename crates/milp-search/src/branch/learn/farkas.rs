//! Exact Farkas dual-ray aggregation, row-origin validity narrowing, and integer-slack
//! premise widening for dual-infeasibility conflict clause extraction.

use std::collections::BTreeMap;

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::space::validity;
use milp_model::kernel::{conflict, model, trail as kernel_trail};
use milp_model::lp_bridge::session;

use super::farkas_extract;
use crate::branch::{trail, validity_guard};

pub(super) struct FarkasConflictAnalysis {
    pub(super) support_columns: Vec<column::Id>,
    pub(super) initial_literals: Vec<kernel_trail::Literal>,
    pub(super) validity: validity::Validity,
}

pub(super) enum NarrowFarkas {
    Done {
        analysis: Option<FarkasConflictAnalysis>,
        ops: u64,
    },
    Overflow {
        ops: u64,
    },
}

/// A ray row whose multiplier rests on the finite end `rhs` of its range.
pub(super) struct ChargedRow<'a> {
    pub(super) multiplier: session::DyadicMultiplier,
    pub(super) origin: &'a session::FarkasRowOrigin,
    pub(super) rhs: i64,
}

/// The rows of a ray that its conflict is drawn from, without those charged on an open side.
pub(super) struct ChargedRows<'a> {
    pub(super) rows: Vec<ChargedRow<'a>>,
    /// Largest multiplier exponent in `rows`.
    pub(super) max_exp: i32,
    omitted: u64,
}

impl<'a> ChargedRows<'a> {
    /// Returns `None` if a row is unknown to `km` or no row is left.
    pub(super) fn of_ray(km: &model::Model, ray: &'a session::FarkasRay) -> Option<Self> {
        let mut rows = Vec::with_capacity(ray.entries.len());
        let mut omitted = 0_u64;
        for entry in &ray.entries {
            let multiplier = entry.multiplier;
            if multiplier.numerator == 0 {
                continue;
            }
            match charged_side(row_range(km, &entry.origin)?, multiplier) {
                Some(rhs) => rows.push(ChargedRow {
                    multiplier,
                    origin: &entry.origin,
                    rhs,
                }),
                None => omitted = omitted.saturating_add(1),
            }
        }
        let max_exp = rows
            .iter()
            .map(|row| i32::from(row.multiplier.exponent))
            .max()?;

        Some(Self {
            rows,
            max_exp,
            omitted,
        })
    }
}

fn row_range(km: &model::Model, origin: &session::FarkasRowOrigin) -> Option<domain::Range> {
    match origin {
        session::FarkasRowOrigin::LinearRow(slot) => {
            km.linear_rows().get(*slot).map(|row| row.range)
        }
        session::FarkasRowOrigin::CardinalityRow(slot) => km
            .cardinalities()
            .get(*slot)
            .map(|card| card.sense.to_domain_range(card.rhs)),
        session::FarkasRowOrigin::GlobalCut { range, .. }
        | session::FarkasRowOrigin::NodeLocal { range, .. } => Some(*range),
    }
}

/// The end of `range` that `multiplier` rests on, or `None` where `range` leaves that side open.
///
/// The simplex engine zeroes a multiplier on an open side unless the built column boxes bound the
/// row's activity there, and charges it that activity otherwise. Leaving such a row out moves its
/// terms to the working boxes, which lie within the built ones, so the other rows prove no less.
const fn charged_side(range: domain::Range, multiplier: session::DyadicMultiplier) -> Option<i64> {
    let (lower, upper) = range.bounds();

    if multiplier.numerator > 0 {
        lower
    } else {
        upper
    }
}

#[derive(Clone, Copy)]
pub(super) enum ResolvedRowTerms<'a> {
    Linear(&'a [model::CsrTerm]),
    Unit(&'a [column::Id]),
    Pairs(&'a [(column::Id, i64)]),
}

pub(super) fn checked_mul_pow2_i128(val: i128, shift: u32) -> Option<i128> {
    if val == 0 || shift == 0 {
        return Some(val);
    }
    if shift >= 127 {
        return None;
    }
    let shifted = val.wrapping_shl(shift);
    ((shifted >> shift) == val).then_some(shifted)
}

pub(super) fn resolve_farkas_row<'a>(
    ctx: super::LearnContext<'a>,
    active_level: objective::LevelId,
    origin: &'a session::FarkasRowOrigin,
    validity_scope: validity::Validity,
) -> Option<(validity::Validity, ResolvedRowTerms<'a>, u64)> {
    let km = ctx.kernel_model;
    match origin {
        session::FarkasRowOrigin::LinearRow(slot) => {
            let row_spec = km.linear_rows().get(*slot)?;
            let row_val = row_origin_validity(row_spec.origin, ctx.base_validity, active_level);
            let joined = super::join_validity(validity_scope, row_val, ctx.lineage)?;
            let terms = km.linear_terms(*slot);
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, ResolvedRowTerms::Linear(terms), op))
        }
        session::FarkasRowOrigin::CardinalityRow(slot) => {
            let card_spec = km.cardinalities().get(*slot)?;
            let joined = super::join_validity(
                validity_scope,
                row_origin_validity(card_spec.origin, ctx.base_validity, active_level),
                ctx.lineage,
            )?;
            let cols = km.cardinality_columns(*slot);
            let op = u64::try_from(cols.len()).unwrap_or(1).max(1);
            Some((joined, ResolvedRowTerms::Unit(cols), op))
        }
        session::FarkasRowOrigin::GlobalCut { terms, .. } => {
            let cut_val = objective::View::new(active_level, objective::Position::Last).at_cutoff();
            let joined = super::join_validity(validity_scope, cut_val, ctx.lineage)?;
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, ResolvedRowTerms::Pairs(terms), op))
        }
        session::FarkasRowOrigin::NodeLocal { terms, .. } => {
            let joined = super::join_validity(
                validity_scope,
                validity::Validity::below(ctx.node_id),
                ctx.lineage,
            )?;
            let op = u64::try_from(terms.len()).unwrap_or(1).max(1);
            Some((joined, ResolvedRowTerms::Pairs(terms), op))
        }
    }
}

pub(super) trait ExactWeight: Ord + Clone {
    fn is_zero_weight(&self) -> bool;
    fn checked_mul_u64(&self, rhs: u64) -> Option<Self>;
    fn checked_sub_assign(&mut self, rhs: &Self) -> bool;
    fn floor_div_u64(num: &Self, den: &Self) -> u64;
}

impl ExactWeight for u128 {
    fn is_zero_weight(&self) -> bool {
        *self == 0
    }

    fn checked_mul_u64(&self, rhs: u64) -> Option<Self> {
        self.checked_mul(u128::from(rhs))
    }

    fn checked_sub_assign(&mut self, rhs: &Self) -> bool {
        if let Some(next) = self.checked_sub(*rhs) {
            *self = next;
            true
        } else {
            false
        }
    }

    fn floor_div_u64(num: &Self, den: &Self) -> u64 {
        num.checked_div(*den)
            .map_or(0, |q| u64::try_from(q).unwrap_or(u64::MAX))
    }
}

impl ExactWeight for num_bigint::BigInt {
    fn is_zero_weight(&self) -> bool {
        <num_bigint::BigInt as num_traits::Zero>::is_zero(self)
    }

    fn checked_mul_u64(&self, rhs: u64) -> Option<Self> {
        Some(self * num_bigint::BigInt::from(rhs))
    }

    fn checked_sub_assign(&mut self, rhs: &Self) -> bool {
        if *self >= *rhs {
            *self -= rhs;
            true
        } else {
            false
        }
    }

    fn floor_div_u64(num: &Self, den: &Self) -> u64 {
        num.checked_div(den)
            .map_or(0, |q| q.to_u64().unwrap_or(u64::MAX))
    }
}

pub(super) struct DualProofCandidate<W> {
    pub(super) col: column::Id,
    pub(super) side_used: domain::Side,
    pub(super) bound_val: i64,
    pub(super) root_bound: Option<i64>,
    pub(super) abs_coeff: W,
    pub(super) origin: trail::BoxOrigin,
}

#[derive(Clone, Copy)]
pub(super) struct FarkasColumnBound {
    pub(super) side_used: domain::Side,
    pub(super) bound_val: i64,
    pub(super) root_bound: Option<i64>,
    pub(super) at_root: bool,
    pub(super) origin: trail::BoxOrigin,
}

#[derive(Clone, Copy)]
pub(super) struct WidenEnv<'a> {
    pub(super) ctx: super::LearnContext<'a>,
    pub(super) active_position: objective::Position,
    pub(super) branch_trail: &'a trail::BranchTrail,
    pub(super) clauses: &'a conflict::ConflictStore,
}

fn max_literal_shift(side_used: domain::Side, bound_val: i64) -> u64 {
    let dist = match side_used {
        domain::Side::Lower => i128::from(bound_val) - (i128::from(-domain::BOUND_LIMIT) + 1),
        domain::Side::Upper => (i128::from(domain::BOUND_LIMIT) - 1) - i128::from(bound_val),
    };
    u64::try_from(dist.max(0)).unwrap_or(0)
}

fn apply_widening_step(side_used: domain::Side, bound_val: i64, step: u64) -> Option<i64> {
    let moved = match side_used {
        domain::Side::Lower => i128::from(bound_val) - i128::from(step),
        domain::Side::Upper => i128::from(bound_val) + i128::from(step),
    };
    i64::try_from(moved).ok()
}

fn negated_integer_literal(
    col: column::Id,
    side_used: domain::Side,
    widened_bound: i64,
) -> Option<kernel_trail::Literal> {
    match side_used {
        domain::Side::Lower => widened_bound
            .checked_sub(1)
            .map(|v| kernel_trail::Literal::upper(col, v)),
        domain::Side::Upper => widened_bound
            .checked_add(1)
            .map(|v| kernel_trail::Literal::lower(col, v)),
    }
}

fn narrow_validity_from_trail(
    env: WidenEnv<'_>,
    col: column::Id,
    side_used: domain::Side,
    threshold: i64,
    validity_scope: &mut validity::Validity,
) -> Option<()> {
    validity_guard::narrow_farkas_premise(
        env.ctx.kernel_model,
        env.ctx.structure,
        env.branch_trail,
        env.clauses,
        (
            env.ctx.base_validity,
            env.ctx.active_level,
            env.active_position,
            env.ctx.lineage,
            env.ctx.node_id,
        ),
        (col, side_used, threshold),
        validity_scope,
    )
}

// Relaxes steered non-exact bounds when slack permits and widens surviving general-integer
// bounds strictly toward their root limits using remaining integer infeasibility slack.
pub(super) fn widen_farkas_candidates<W: ExactWeight>(
    env: WidenEnv<'_>,
    candidates: Vec<DualProofCandidate<W>>,
    mut slack: W,
    mut validity_scope: validity::Validity,
    ops: &mut u64,
) -> Option<(Vec<kernel_trail::Literal>, validity::Validity)> {
    if slack.is_zero_weight() {
        let mut lits = Vec::with_capacity(candidates.len());
        // The caller's `acc` scan already charged 1 op per candidate; avoid
        // double-charging `Correction384` work units on zero-slack rays.
        for c in candidates {
            if c.origin != trail::BoxOrigin::Exact {
                return None;
            }
            narrow_validity_from_trail(env, c.col, c.side_used, c.bound_val, &mut validity_scope)?;
            lits.push(negated_integer_literal(c.col, c.side_used, c.bound_val)?);
        }
        return Some((lits, validity_scope));
    }

    let mut exact = Vec::with_capacity(candidates.len());
    for c in candidates {
        *ops = ops.saturating_add(1);
        if c.origin == trail::BoxOrigin::Exact {
            exact.push(c);
            continue;
        }
        let root = c.root_bound?;
        let delta = c.bound_val.abs_diff(root);
        let cost = c.abs_coeff.checked_mul_u64(delta)?;
        if !slack.checked_sub_assign(&cost) {
            return None;
        }
    }

    let mut lits = Vec::with_capacity(exact.len());
    for c in exact {
        *ops = ops.saturating_add(1);
        let mut widened = c.bound_val;
        if slack >= c.abs_coeff {
            let raw_step = W::floor_div_u64(&slack, &c.abs_coeff);
            let max_strict = match c.root_bound {
                Some(root) => c.bound_val.abs_diff(root).saturating_sub(1),
                None => u64::MAX,
            };
            let max_repr = max_literal_shift(c.side_used, c.bound_val);
            let step = raw_step.min(max_strict).min(max_repr);
            if step > 0
                && let Some(cost) = c.abs_coeff.checked_mul_u64(step)
                && let Some(next_bound) = apply_widening_step(c.side_used, c.bound_val, step)
                && slack.checked_sub_assign(&cost)
            {
                widened = next_bound;
            }
        }
        narrow_validity_from_trail(env, c.col, c.side_used, widened, &mut validity_scope)?;
        lits.push(negated_integer_literal(c.col, c.side_used, widened)?);
    }

    Some((lits, validity_scope))
}

pub(super) fn read_farkas_candidate_bound(
    ctx: super::LearnContext<'_>,
    col: column::Id,
    is_positive_coeff: bool,
    branch_trail: &trail::BranchTrail,
) -> Option<FarkasColumnBound> {
    let col_spec = ctx.kernel_model.columns().get(col.slot())?;
    let cbox = branch_trail.box_of(col)?;
    let side_used = if is_positive_coeff {
        domain::Side::Lower
    } else {
        domain::Side::Upper
    };
    let bound_val = match side_used {
        domain::Side::Lower => cbox.lower.finite()?,
        domain::Side::Upper => cbox.upper.finite()?,
    };
    let root_bound = match side_used {
        domain::Side::Lower => col_spec.lower.finite(),
        domain::Side::Upper => col_spec.upper.finite(),
    };
    let at_root = match side_used {
        domain::Side::Lower => root_bound.is_some_and(|root_lo| bound_val <= root_lo),
        domain::Side::Upper => root_bound.is_some_and(|root_hi| bound_val >= root_hi),
    };
    let origin = branch_trail.origin_of(col, side_used);
    Some(FarkasColumnBound {
        side_used,
        bound_val,
        root_bound,
        at_root,
        origin,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FarkasClauseStatus {
    Excluded,
    StrictlyInfeasible,
}

pub(super) fn finalize_farkas_analysis(
    clause_status: FarkasClauseStatus,
    max_clause_len: usize,
    lits: &[kernel_trail::Literal],
    support_columns: Vec<column::Id>,
    validity: validity::Validity,
) -> FarkasConflictAnalysis {
    let initial_literals =
        if clause_status == FarkasClauseStatus::StrictlyInfeasible && !lits.is_empty() {
            let norm = kernel_trail::normalize_disjunction(lits);
            if !norm.is_empty() && norm.len() <= max_clause_len {
                norm
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
    FarkasConflictAnalysis {
        support_columns,
        initial_literals,
        validity,
    }
}

pub(super) fn extract_farkas_conflict(
    ctx: super::LearnContext<'_>,
    active_position: objective::Position,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    clock: &mut clock::DetClock,
) -> Option<FarkasConflictAnalysis> {
    let charged = ChargedRows::of_ray(ctx.kernel_model, ray)?;

    match farkas_extract::extract_farkas_narrow(
        ctx,
        active_position,
        &charged,
        branch_trail,
        clauses,
    ) {
        NarrowFarkas::Done { analysis, ops } => {
            clock.record(
                clock::CounterFamily::Correction384,
                ops.saturating_add(charged.omitted).max(1),
            );
            analysis
        }
        NarrowFarkas::Overflow { ops } => {
            let ops = ops.saturating_add(charged.omitted);
            if ops > 0 {
                clock.record(clock::CounterFamily::Correction384, ops);
            }
            farkas_extract::extract_farkas_wide(
                ctx,
                active_position,
                &charged,
                branch_trail,
                clauses,
                clock,
            )
        }
    }
}

fn row_origin_validity(
    origin: constraint::Origin,
    base_validity: validity::Validity,
    active_level: objective::LevelId,
) -> validity::Validity {
    validity_guard::origin_validity(origin, base_validity, active_level)
}

pub(super) fn accumulate_farkas_row(
    acc: &mut BTreeMap<column::Id, num_bigint::BigInt>,
    rhs: &mut num_bigint::BigInt,
    neg_mult: &num_bigint::BigInt,
    row_rhs: i64,
    terms: impl Iterator<Item = (column::Id, i64)>,
) {
    *rhs += neg_mult * num_bigint::BigInt::from(row_rhs);
    for (col, coeff) in terms {
        if coeff != 0 {
            let delta = neg_mult * num_bigint::BigInt::from(coeff);
            let entry = acc
                .entry(col)
                .or_insert_with(|| num_bigint::BigInt::from(0_i64));
            *entry += delta;
        }
    }
}

#[cfg(test)]
mod tests;
