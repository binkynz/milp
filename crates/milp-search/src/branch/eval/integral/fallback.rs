//! Fallback branching for LP-integral relaxation points rejected by exact checks.

use milp_core::problem::{self, column, constraint};
use milp_core::{clock, invariant};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, session};

use crate::branch::{self, spawn, store, trail};

/// Fallback branching step together with the children it spawned.
pub type FallbackSplit = (Box<branch::BranchStep>, Vec<store::StoredNode>);

/// Shared inputs of the splits tried for one rejected node.
struct Splitter<'a> {
    node: &'a store::StoredNode,
    parent_basis: basis::BasisState,
    node_allocator: &'a mut store::NodeAllocator,
    clock: &'a mut clock::DetClock,
}

impl Splitter<'_> {
    /// Splits the node on `col`, or returns `None` when `col` is fixed or continuous.
    fn split_on(
        &mut self,
        col: column::Id,
        req: spawn::FallbackBranchRequest<'_>,
    ) -> Option<FallbackSplit> {
        let children = spawn::split_column_children(
            col,
            req,
            self.node,
            Some(&self.parent_basis),
            self.node_allocator,
            self.clock,
        )?;

        Some(fallback_split(children, req))
    }
}

fn fallback_split(
    children: Vec<store::StoredNode>,
    req: spawn::FallbackBranchRequest<'_>,
) -> FallbackSplit {
    let step = spawn::fallback_branch_step(&children, req.parent_lower.cloned());

    (Box::new(step), children)
}

/// Spawns midpoint branching children when an LP-integral relaxation point failed feasibility or
/// indicator checks while unfixed discrete variables remain open in `trail`.
///
/// Fails when an indicator literal of the kernel model has no column in the problem.
pub fn fallback_branch_rejected_integral(
    req: super::IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Result<Option<FallbackSplit>, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    let vals: Vec<i128> = prob
        .columns()
        .iter()
        .map(|(col_id, _)| {
            primals
                .get(col_id.slot())
                .copied()
                .filter(|v| v.is_finite())
                .map_or(0, |v| i128::from(v.round() as i64))
        })
        .collect();

    let fb_req = spawn::FallbackBranchRequest {
        prob,
        trail,
        parent_lower: req.node_lower,
        primals_approx: None,
    };
    let mut splitter = Splitter {
        node: req.node,
        parent_basis: lp.capture_basis(basis::CaptureWeights::Include),
        node_allocator,
        clock,
    };

    // Prefer branching directly on unfixed indicator literals (or payload integers) for violated indicators.
    for (slot, ind) in km.indicators().iter().enumerate() {
        if !is_indicator_violated(prob, km, (slot, ind), &vals)? {
            continue;
        }
        let payload = km.indicator_terms(slot).iter().map(|term| term.column);
        for col in std::iter::once(ind.literal).chain(payload) {
            if let Some(split) = splitter.split_on(col, fb_req) {
                return Ok(Some(split));
            }
        }
    }

    splitter.clock.record_scan(prob.columns().len().max(1));
    if let Some(best_col) = most_fractional_unfixed_column(prob, trail, primals) {
        let frac_req = spawn::FallbackBranchRequest {
            primals_approx: Some(primals),
            ..fb_req
        };
        if let Some(split) = splitter.split_on(best_col, frac_req) {
            return Ok(Some(split));
        }
    }

    Ok(spawn::fallback_branch_children(
        fb_req,
        splitter.node,
        Some(&splitter.parent_basis),
        splitter.node_allocator,
        splitter.clock,
    )
    .map(|children| fallback_split(children, fb_req)))
}

/// Checks whether the rounded point `vals` breaks an indicator; one with a continuous payload
/// always counts as violated, because rounding says nothing about its activity.
fn is_indicator_violated(
    prob: &problem::Problem,
    km: &model::Model,
    (slot, ind): (usize, &model::IndicatorSpec),
    vals: &[i128],
) -> Result<bool, branch::BranchError> {
    let lit_val = vals
        .get(ind.literal.slot())
        .copied()
        .ok_or_else(|| invariant::Error::new(&"eval::integral::fallback::indicator_literal"))?;
    let lit_active = lit_val == i128::from(ind.active_on.value());
    let has_continuous_payload = km.indicator_terms(slot).iter().any(|t| {
        prob.columns()
            .get(t.column)
            .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
    });
    if has_continuous_payload {
        return Ok(true);
    }

    Ok(
        model::Model::evaluate_terms_exact(km.indicator_terms(slot), vals).is_none_or(|act| {
            let payload_ok = ind.range.contains(act);
            match ind.mode {
                constraint::IndicatorMode::If => lit_active && !payload_ok,
                constraint::IndicatorMode::OnlyIf => payload_ok && !lit_active,
                constraint::IndicatorMode::Iff => lit_active != payload_ok,
                _ => true,
            }
        }),
    )
}

/// Returns the unfixed integer column whose value is furthest from integral (lowest index on
/// ties), or `None` when every open column sits exactly on an integer.
fn most_fractional_unfixed_column(
    prob: &problem::Problem,
    trail: &trail::BranchTrail,
    primals: &[f64],
) -> Option<column::Id> {
    let mut best_frac: Option<(f64, column::Id)> = None;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = trail.box_of(col_id) else {
            continue;
        };
        let is_unfixed = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(l), Some(h)) => l < h,
            _ => true,
        };
        if !is_unfixed {
            continue;
        }
        let Some(&val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let frac = (val - val.round()).abs();
        if frac > 0.0
            && best_frac.is_none_or(|(best_f, best_id)| match frac.total_cmp(&best_f) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => col_id < best_id,
                std::cmp::Ordering::Less => false,
            })
        {
            best_frac = Some((frac, col_id));
        }
    }

    best_frac.map(|(_, col_id)| col_id)
}
