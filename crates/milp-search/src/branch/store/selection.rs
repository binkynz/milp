//! Continuous gap-aware plunging, best-projection scoring, and open-node selection rules.

use std::cmp::Reverse;

use milp_core::space::node as space_node;
use milp_exact::number;
use milp_model::policy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlungePick {
    Plunge,
    Dip,
    Backtrack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OpenPickReason {
    PeriodicDip,
    Backtrack,
}

impl super::FrontierQueue {
    pub(super) fn first_live_last_child(&self) -> Option<space_node::NodeId> {
        self.plunge
            .last_children
            .iter()
            .flatten()
            .copied()
            .find(|cid| self.indices.nodes.contains_key(cid))
    }

    fn first_live_plunge_node(&self) -> Option<space_node::NodeId> {
        self.first_live_last_child().or_else(|| {
            self.plunge
                .last_sibling
                .filter(|s| self.indices.nodes.contains_key(s))
        })
    }

    pub(super) fn record_step_degradation(&mut self, deg: f64) {
        if !deg.is_finite() || deg < 0.0 {
            return;
        }
        self.stats.step_deg_obs = self.stats.step_deg_obs.saturating_add(1);
        let alpha = if self.stats.step_deg_obs <= 4 {
            1.0 / (self.stats.step_deg_obs as f64)
        } else {
            0.15
        };
        self.stats.avg_step_deg = (1.0 - alpha) * self.stats.avg_step_deg + alpha * deg;
    }

    fn effective_best_dual_bound(&self) -> Option<f64> {
        let queue_lb = self
            .min_dual_bound()
            .map(|r| r.to_f64_lossy())
            .filter(|v| v.is_finite());
        let ctx_lb = self
            .selection
            .selection_ctx
            .best_dual_bound
            .filter(|v| v.is_finite());
        match (ctx_lb, queue_lb) {
            (Some(c), Some(q)) => Some(c.max(q)),
            (c, q) => c.or(q),
        }
    }

    pub(super) fn gap_fraction(&self) -> f64 {
        let Some(inc) = self
            .selection
            .selection_ctx
            .incumbent_obj
            .filter(|v| v.is_finite())
        else {
            return 1.0;
        };
        if self.selection.incumbent_state == super::IncumbentState::Absent {
            return 1.0;
        }
        let Some(best_lb) = self.effective_best_dual_bound() else {
            return 1.0;
        };
        if inc <= best_lb {
            return 0.0;
        }
        let gap = inc - best_lb;
        if !gap.is_finite() {
            return 1.0;
        }
        let root_abs = self.stats.root_dual_bound.map_or(0.0, f64::abs);
        let denom = best_lb.abs().max(root_abs).max(1.0);
        let rel = gap / denom;
        if !rel.is_finite() {
            return 1.0;
        }
        (rel / (1.0 + rel)).clamp(0.0, 1.0)
    }

    fn stall_factor(&self) -> f64 {
        let s = f64::from(self.selection.selection_ctx.dual_stall_epochs);
        let dual_stall = (s / (s + 4.0)).clamp(0.0, 1.0);
        match self.selection.regime {
            Some(reg) => dual_stall.max(0.5 * reg.primal_stall_ema()).clamp(0.0, 1.0),
            None => dual_stall,
        }
    }

    fn queue_pressure(&self) -> f64 {
        let open = self.indices.nodes.len() as f64;
        let processed = self
            .selection
            .selection_ctx
            .nodes_processed
            .max(self.plunge.pop_count)
            .max(1) as f64;
        let ratio = open / (open + processed);
        let mem_ratio = (open / (self.memory.switch_limit.max(1) as f64)).clamp(0.0, 1.0);
        ratio.max(mem_ratio).clamp(0.0, 1.0)
    }

    pub(super) fn plunge_bound_tolerance(&self) -> f64 {
        let gap = self.gap_fraction();
        let stall = self.stall_factor();
        let pressure = self.queue_pressure();
        // Wide open gaps and absent incumbents explore deeply via plunging; narrowing gaps and
        // sustained dual-bound stalls progressively tighten back toward best-bound selection.
        let base_tol = 0.08 + 0.82 * gap;
        let stall_tighten = 1.0 - 0.35 * stall * (1.0 - gap);
        let tightened = base_tol * stall_tighten;
        (tightened + (1.0 - tightened) * 0.85 * pressure).clamp(0.05, 0.98)
    }

    fn plunge_cadence(&self) -> u64 {
        let gap_pm = fraction_to_per_mille(self.gap_fraction());
        let stall_epochs = u64::from(self.selection.selection_ctx.dual_stall_epochs);
        let stall_pm = (stall_epochs.saturating_mul(1_000)) / stall_epochs.saturating_add(4);
        let open = u64::try_from(self.indices.nodes.len()).unwrap_or(u64::MAX);
        let processed = self
            .selection
            .selection_ctx
            .nodes_processed
            .max(self.plunge.pop_count)
            .max(1);
        let ratio_pm = open.saturating_mul(1_000) / open.saturating_add(processed);
        let mem_limit = u64::try_from(self.memory.switch_limit.max(1)).unwrap_or(u64::MAX);
        let mem_pm = (open.saturating_mul(1_000) / mem_limit).min(1_000);
        let pressure_pm = ratio_pm.max(mem_pm);

        let mult_pm = (1_000_u64
            .saturating_add(gap_pm / 4)
            .saturating_add(pressure_pm / 2))
        .saturating_sub(stall_pm.saturating_mul(1_000_u64.saturating_sub(gap_pm)) / 2_500)
        .clamp(600, 2_000);
        let base = u64::from(self.policy.pre_incumbent_plunge_limit.get().max(1));
        base.saturating_mul(mult_pm).div_ceil(1_000).max(1)
    }

    pub(super) fn compute_projection_score(&self, node: &super::StoredNode) -> f64 {
        let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return f64::NEG_INFINITY;
        };
        let est = node.bound.estimate.to_f64_lossy();
        let local_deg = if est.is_finite() {
            let diff = est - lb;
            if diff.is_finite() { diff.max(0.0) } else { 0.0 }
        } else {
            0.0
        };
        let depth_f = f64::from(node.tree.depth);
        let root_slope = if node.tree.depth > 0
            && let Some(root_lb) = self.stats.root_dual_bound
        {
            let diff = lb - root_lb;
            if diff.is_finite() {
                diff.max(0.0) / depth_f
            } else {
                0.0
            }
        } else {
            0.0
        };
        let blended_rate = if self.stats.step_deg_obs > 0 {
            0.5 * self.stats.avg_step_deg + 0.5 * root_slope
        } else {
            root_slope
        };
        // Shallow open nodes carry larger remaining branching degradation than deep nodes at the
        // same verified lower bound, decaying smoothly with tree depth.
        let rem_proxy = 1.0 / (1.0 + 0.25 * depth_f);
        let score = lb + local_deg + blended_rate * rem_proxy;
        if score.is_finite() { score } else { lb }
    }

    pub(super) fn live_projection_score(
        &self,
        node: &super::StoredNode,
        reason: OpenPickReason,
    ) -> f64 {
        let Some(lb) = node
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return f64::NEG_INFINITY;
        };
        let proj = self.compute_projection_score(node);
        let deg = proj - lb;
        if !deg.is_finite() || deg <= 0.0 {
            return lb;
        }
        let gap = self.gap_fraction();
        let stall_decay =
            1.0 / (1.0 + 0.5 * f64::from(self.selection.selection_ctx.dual_stall_epochs));
        let dip_scale = match reason {
            OpenPickReason::PeriodicDip => 0.5,
            OpenPickReason::Backtrack => 1.0,
        };
        let regime_scale = match self.selection.regime {
            Some(reg) => (0.50 + reg.steering().primal_weight).clamp(0.50, 1.35),
            None => 1.0,
        };
        let proj_weight = (0.05 + 0.80 * gap) * stall_decay * dip_scale * regime_scale;
        let weighted = lb + proj_weight * deg;
        if weighted.is_finite() { weighted } else { lb }
    }

    fn within_plunge_tolerance(&self, cid: space_node::NodeId) -> bool {
        let Some(child) = self.indices.nodes.get(&cid) else {
            return false;
        };
        let Some(child_lb) = child
            .bound
            .lower
            .as_ref()
            .map(number::Rational::to_f64_lossy)
            .filter(|v| v.is_finite())
        else {
            return true;
        };
        let Some(best_lb) = self.effective_best_dual_bound() else {
            return true;
        };
        let Some(inc) = self
            .selection
            .selection_ctx
            .incumbent_obj
            .filter(|v| v.is_finite())
        else {
            return true;
        };
        if self.selection.incumbent_state == super::IncumbentState::Absent {
            return true;
        }
        let span = inc - best_lb;
        if !span.is_finite() {
            return true;
        }
        let tol = self.plunge_bound_tolerance();
        let limit = best_lb + tol * span.max(0.0);
        if limit.is_finite() {
            child_lb <= limit
        } else {
            true
        }
    }

    fn try_pop_plunge_child(&self) -> Option<space_node::NodeId> {
        let cid = self.first_live_plunge_node()?;
        if self.plunge.plunge_run < self.plunge_cadence() && self.within_plunge_tolerance(cid) {
            Some(cid)
        } else {
            None
        }
    }

    pub(super) fn best_bound_dip_period(&self) -> u64 {
        if self.selection.incumbent_state == super::IncumbentState::Absent {
            return 4;
        }
        let gap = self.gap_fraction();
        let stall = self.stall_factor();
        let raw = 3.0 * gap * (1.0 - 0.5 * stall);
        if !raw.is_finite() || raw >= 2.5 {
            4
        } else if raw >= 1.5 {
            3
        } else if raw >= 0.5 {
            2
        } else {
            1
        }
    }

    fn pick_best_open(&self, reason: OpenPickReason) -> Option<space_node::NodeId> {
        let dip_period = self.best_bound_dip_period();
        if self
            .plunge
            .dip_count
            .saturating_add(1)
            .is_multiple_of(dip_period)
        {
            return self.indices.by_lower.first().map(|k| k.id);
        }

        let candidates = [
            self.indices.by_lower.first().map(|k| k.id),
            self.indices.by_projection.first().map(|k| k.id),
            self.indices.by_estimate.first().map(|k| k.id),
        ];
        let mut best_node: Option<&super::StoredNode> = None;
        let mut best_score = f64::INFINITY;
        for cid in candidates.into_iter().flatten() {
            let Some(node) = self.indices.nodes.get(&cid) else {
                continue;
            };
            let score = self.live_projection_score(node, reason);
            let better = match best_node {
                None => true,
                Some(prev) => {
                    score
                        .total_cmp(&best_score)
                        .then_with(|| Reverse(node.tree.depth).cmp(&Reverse(prev.tree.depth)))
                        .then_with(|| node.id.cmp(&prev.id))
                        == std::cmp::Ordering::Less
                }
            };
            if better {
                best_node = Some(node);
                best_score = score;
            }
        }

        best_node.map(|n| n.id)
    }

    pub(super) fn pick_next_id(&self) -> Option<(space_node::NodeId, PlungePick)> {
        if self.memory.active {
            return self
                .indices
                .by_dfs
                .first()
                .map(|k| (k.id, PlungePick::Plunge));
        }

        match self.policy.mode {
            policy::NodeSelectionMode::BestBound => self
                .indices
                .by_lower
                .first()
                .map(|k| (k.id, PlungePick::Plunge)),
            policy::NodeSelectionMode::BestEstimate => self
                .indices
                .by_estimate
                .first()
                .map(|k| (k.id, PlungePick::Plunge)),
            policy::NodeSelectionMode::HybridPlungeEstimate => {
                if let Some(cid) = self.try_pop_plunge_child() {
                    return Some((cid, PlungePick::Plunge));
                }
                if let Some(cid) = self.first_live_plunge_node()
                    && self.within_plunge_tolerance(cid)
                {
                    return self
                        .pick_best_open(OpenPickReason::PeriodicDip)
                        .map(|id| (id, PlungePick::Dip));
                }
                self.pick_best_open(OpenPickReason::Backtrack)
                    .map(|id| (id, PlungePick::Backtrack))
            }
            _ => self
                .indices
                .by_lower
                .first()
                .map(|k| (k.id, PlungePick::Plunge)),
        }
    }
}

pub(super) fn ordered_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        return u64::MAX;
    }
    let bits = v.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

fn fraction_to_per_mille(frac: f64) -> u64 {
    if !frac.is_finite() || frac >= 1.0 {
        return 1_000;
    }
    if frac <= 0.0 {
        return 0;
    }
    let target = frac * 1_000.0;
    let mut lo = 0_u32;
    let mut hi = 1_000_u32;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f64::from(mid) <= target + 0.5 {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    u64::from(lo)
}
