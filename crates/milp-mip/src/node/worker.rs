//! Worker-local domain trail, LP relaxation, policy cursors, and incumbent evaluation helpers.

use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, problem, value};
use milp_core::space::validity;
use milp_core::{clock, domain};
use milp_cuts::{pool, scheduler};
use milp_exact::number;
use milp_lp::{node as lp_node, propagation, solver, structure, symmetry as lp_symmetry};

use crate::config;
use crate::metrics;
use crate::node::{branch, explain, learn, pseudocost, reduced_costs, state, store, trail};

/// Worker identity, monotonic work clock, deterministic PRNG, and node-ID allocator.
#[non_exhaustive]
pub struct WorkerRuntime {
    /// Logical worker identifier.
    pub worker_id: clock::WorkerId,
    /// Worker-local monotonic deterministic work clock.
    pub clock: clock::WorkClock,
    /// Deterministic PRNG keyed by `(seed, level, restart, worker)`.
    pub rng: clock::DeterministicRng,
    /// Worker-strided [`store::NodeId`] allocator.
    pub node_allocator: store::WorkerNodeAllocator,
}

/// Per-component zero-yield exponential cooldown state for dynamic orbital propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ComponentBackoff {
    pub(crate) zero_yield_streak: u32,
    pub(crate) cooldown_remaining: u32,
}

/// Reusable worker-local buffers for node symmetry propagation.
pub(crate) struct SymmetryScratch {
    pub(crate) bounds: Vec<domain::Bounds>,
    pub(crate) bounds_initialized: bool,
    pub(crate) branch_deltas: Vec<(column::Id, domain::Side, i64)>,
    pub(crate) active_fixings: Vec<(column::Id, domain::Side, i64)>,
    pub(crate) extra_stabilized: Vec<column::Id>,
    pub(crate) extra_activity_bounds: Vec<(column::Id, domain::Side, i64)>,
    pub(crate) dirty_components: Vec<bool>,
    pub(crate) orbital_canonical_touched: Vec<bool>,
    pub(crate) component_statuses: Vec<lp_symmetry::ComponentStepStatus>,
    pub(crate) component_backoff: Vec<ComponentBackoff>,
}

impl SymmetryScratch {
    pub(crate) const fn new() -> Self {
        Self {
            bounds: Vec::new(),
            bounds_initialized: false,
            branch_deltas: Vec::new(),
            active_fixings: Vec::new(),
            extra_stabilized: Vec::new(),
            extra_activity_bounds: Vec::new(),
            dirty_components: Vec::new(),
            orbital_canonical_touched: Vec::new(),
            component_statuses: Vec::new(),
            component_backoff: Vec::new(),
        }
    }
}

/// Worker-owned node LP solver, exact activity propagator, bound trail, and local cut store.
#[non_exhaustive]
pub struct WorkerRelaxation {
    /// Warm-started search-node LP relaxation solver.
    pub node_lp: lp_node::NodeLp,
    /// Cached exact `i128` activity propagator reused cleanly across search nodes.
    pub(crate) activity_prop: propagation::activity::OwnedActivityPropagator,
    /// Reversible exact domain trail with justification reasons.
    pub trail: trail::DomainTrail,
    /// Worker-local cutting-plane cache.
    pub local_cuts: pool::LocalCutStore,
    /// Reusable worker-local scratch buffers for node symmetry propagation.
    pub(crate) symmetry_scratch: SymmetryScratch,
}

/// Worker-local copies of cut and branching schedulers.
#[non_exhaustive]
pub struct WorkerPolicies {
    /// Worker-local copy of the persistent cut scheduler.
    pub cut_scheduler: scheduler::CutScheduler,
    /// Worker-local branching scheduler.
    pub branch_scheduler: branch::BranchScheduler,
}

/// Buffered worker deltas flushed into [`state::WorkerEpochOutput`] at each epoch barrier.
#[non_exhaustive]
pub struct WorkerPendingDeltas {
    /// Pending pseudocost delta buffered for the next epoch barrier.
    pub pseudocosts: pseudocost::PseudocostDelta,
    /// Pending learned conflict clauses buffered for the next epoch barrier.
    pub learned_clauses: Vec<state::LearnedClauseRecord>,
    /// Pending metrics delta buffered for the next epoch barrier.
    pub metrics: metrics::MetricsDelta,
}

/// Lock-free worker-local search state (`Send`, zero interior mutability).
#[non_exhaustive]
pub struct WorkerState {
    /// Identity, work clock, deterministic PRNG, and strided node allocator.
    pub runtime: WorkerRuntime,
    /// Warm-started node LP, activity propagator, reversible trail, and local cut cache.
    pub relaxation: WorkerRelaxation,
    /// Cut and branching policies.
    pub policies: WorkerPolicies,
    /// Buffered pseudocost and metrics deltas for the next barrier.
    pub pending: WorkerPendingDeltas,
}

impl WorkerState {
    /// Creates a new worker state initialized for `(ctx, worker_id, generation, cfg)`.
    pub fn new(
        ctx: &state::LevelContext,
        worker_id: clock::WorkerId,
        generation: u16,
        cfg: &config::EngineConfig,
    ) -> Result<Self, lp_node::NodeError> {
        let lp_opts = cfg.relaxation.lp.to_lp_options();
        let mut node_lp = lp_node::NodeLp::new(Arc::clone(&ctx.problems.problem), lp_opts)?;
        if let Some(lvl) = ctx
            .problems
            .problem
            .objectives()
            .level(ctx.objective.active_level)
        {
            node_lp.activate_objective(lvl.objective())?;
        }
        let trail = trail::DomainTrail::from_problem(&ctx.problems.problem);
        let activity_prop =
            propagation::activity::OwnedActivityPropagator::from_problem_with_gub_links(
                Arc::clone(&ctx.problems.problem),
                ctx.problems.structure.gub_links.records(),
            );
        let clock = clock::WorkClock::new(worker_id, cfg.control.work.family_weights());
        let rng = clock::DeterministicRng::new(
            cfg.runtime.seed,
            ctx.objective.active_level.get(),
            u32::from(generation),
            worker_id,
        );

        Ok(Self {
            runtime: WorkerRuntime {
                worker_id,
                clock,
                rng,
                node_allocator: store::WorkerNodeAllocator::new(worker_id, 1),
            },
            relaxation: WorkerRelaxation {
                node_lp,
                activity_prop,
                trail,
                local_cuts: pool::LocalCutStore::new(),
                symmetry_scratch: SymmetryScratch::new(),
            },
            policies: WorkerPolicies {
                cut_scheduler: scheduler::CutScheduler::new(cfg.search.heur.pace.lp_floor.get()),
                branch_scheduler: branch::BranchScheduler::new(),
            },
            pending: WorkerPendingDeltas {
                pseudocosts: pseudocost::PseudocostDelta::new(worker_id),
                learned_clauses: Vec::new(),
                metrics: metrics::MetricsDelta::new(worker_id),
            },
        })
    }

    /// Runs exact `i128` activity propagation over `ctx.problems.problem` starting from exact
    /// `trail` bounds, synchronizing any newly tightened bounds and row justifications back into
    /// `trail` and `node_lp`.
    pub fn propagate_activity(
        &mut self,
        ctx: &state::LevelContext,
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        self.propagate_activity_deltas(ctx, &[], &[], max_entries, depth)
    }

    pub(crate) fn propagate_activity_deltas(
        &mut self,
        ctx: &state::LevelContext,
        fixings: &[reduced_costs::GlobalFixing],
        deltas: &[store::NodeBoundDelta],
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        self.propagate_activity_with_extra(ctx, fixings, deltas, &[], max_entries, depth)
    }

    pub(crate) fn propagate_activity_with_extra(
        &mut self,
        ctx: &state::LevelContext,
        fixings: &[reduced_costs::GlobalFixing],
        deltas: &[store::NodeBoundDelta],
        extra_bounds: &[(column::Id, domain::Side, i64)],
        max_entries: u64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        let prop_mark = self.relaxation.activity_prop.mark();
        if depth == 0 {
            self.relaxation.activity_prop.enqueue_all();
        }
        let mut domain_empty = false;
        for fixing in fixings {
            if fixing.validity.reach().holds_at(ctx.objective.active_level)
                && fixing.validity.region() == validity::Region::Global
                && self
                    .relaxation
                    .activity_prop
                    .tighten(fixing.column, fixing.side, fixing.value)
                    == propagation::activity::PropagationVerdict::Empty
            {
                domain_empty = true;
                break;
            }
        }
        if !domain_empty {
            for delta in deltas {
                if self
                    .relaxation
                    .activity_prop
                    .tighten(delta.column, delta.side, delta.value)
                    == propagation::activity::PropagationVerdict::Empty
                {
                    domain_empty = true;
                    break;
                }
            }
        }
        if !domain_empty {
            for &(col, side, val) in extra_bounds {
                if self.relaxation.activity_prop.tighten(col, side, val)
                    == propagation::activity::PropagationVerdict::Empty
                {
                    domain_empty = true;
                    break;
                }
            }
        }
        let verdict = if domain_empty {
            propagation::activity::PropagationVerdict::Empty
        } else {
            let prop_before = self.runtime.clock.spent_raw();
            let v = self
                .relaxation
                .activity_prop
                .propagate(max_entries, &mut self.runtime.clock);
            let prop_spent = self.runtime.clock.spent_raw().saturating_sub(prop_before);
            self.pending
                .metrics
                .record_phase(metrics::Phase::PropagationConflict, prop_spent);
            if v == propagation::activity::PropagationVerdict::Empty {
                propagation::activity::PropagationVerdict::Empty
            } else {
                let mut res = propagation::activity::PropagationVerdict::Holds;
                for event in self.relaxation.activity_prop.propagated_bounds() {
                    let event_depth = self.propagated_event_depth(ctx, event, depth);
                    let reason = match event.origin {
                        propagation::activity::PropagationOrigin::Row => {
                            trail::TrailReason::Propagation { row: event.row }
                        }
                        propagation::activity::PropagationOrigin::GubLink {
                            link_index,
                            clique_row,
                        } => trail::TrailReason::GubPropagation {
                            row: event.row,
                            clique_row,
                            link_index: u32::try_from(link_index).unwrap_or(u32::MAX),
                        },
                        _ => trail::TrailReason::Propagation { row: event.row },
                    };
                    let out = self.relaxation.trail.tighten(
                        event.column,
                        event.side,
                        event.value,
                        event_depth,
                        reason,
                        ctx.objective.base_validity,
                    );
                    if out == trail::TightenOutcome::Empty {
                        res = propagation::activity::PropagationVerdict::Empty;
                        break;
                    }
                    if out == trail::TightenOutcome::Tightened
                        && matches!(
                            self.relaxation
                                .node_lp
                                .tighten(event.column, event.side, event.value),
                            Ok(solver::Tightened::Empty)
                        )
                    {
                        res = propagation::activity::PropagationVerdict::Empty;
                        break;
                    }
                }
                res
            }
        };
        self.relaxation.activity_prop.undo(prop_mark);

        verdict
    }

    /// Runs a single pass of objective-cutoff domain propagation against `cutoff`, returning
    /// [`propagation::activity::PropagationVerdict::Empty`] when `c^T x <= cutoff` becomes
    /// domain-infeasible on the worker trail.
    pub(crate) fn propagate_objective_cutoff(
        &mut self,
        ctx: &state::LevelContext,
        cfg: &config::EngineConfig,
        cutoff: i64,
        depth: u32,
    ) -> propagation::activity::PropagationVerdict {
        if !cfg.search.conflict.switches.objective_prop.is_on() || cutoff == i64::MAX {
            return propagation::activity::PropagationVerdict::Holds;
        }
        let Some(cutoff_rhs) =
            i128::from(cutoff).checked_add(ctx.objective.cutoff_config.objective_offset)
        else {
            return propagation::activity::PropagationVerdict::Holds;
        };
        let before = self.runtime.clock.spent_raw();
        let outcome = learn::ConflictAnalyzer::propagate_objective_cutoff(
            &ctx.problems.problem,
            ctx.objective.active_level,
            cutoff_rhs,
            depth,
            &mut self.relaxation.trail,
            &mut self.runtime.clock,
        );
        let spent = self.runtime.clock.spent_raw().saturating_sub(before);
        self.pending
            .metrics
            .record_phase(metrics::Phase::PropagationConflict, spent);
        if outcome == trail::TightenOutcome::Empty {
            propagation::activity::PropagationVerdict::Empty
        } else {
            propagation::activity::PropagationVerdict::Holds
        }
    }

    fn propagated_event_depth(
        &self,
        ctx: &state::LevelContext,
        event: propagation::activity::PropagatedBound,
        max_depth: u32,
    ) -> u32 {
        if max_depth == 0 {
            return 0;
        }
        if let propagation::activity::PropagationOrigin::GubLink { link_index, .. } = event.origin {
            return self.propagated_gub_event_depth(ctx, link_index, event, max_depth);
        }
        let Some(row_def) = ctx.problems.problem.rows().get(event.row) else {
            return max_depth;
        };
        let Some(a_t) = row_def
            .terms()
            .iter()
            .find(|&&(c, coeff)| c == event.column && coeff != 0)
            .map(|&(_, coeff)| coeff)
        else {
            return max_depth;
        };
        let from_upper_row = matches!(
            (event.side, a_t > 0),
            (domain::Side::Upper, true) | (domain::Side::Lower, false)
        );
        let mut event_depth = 0_u32;
        for &(col, coeff) in row_def.terms() {
            if col == event.column || coeff == 0 {
                continue;
            }
            let (Some(bounds), Some(origin)) = (
                self.relaxation.trail.bounds(col),
                self.relaxation.trail.origin(col),
            ) else {
                return max_depth;
            };
            let ant_side = if from_upper_row {
                if coeff > 0 {
                    domain::Side::Lower
                } else {
                    domain::Side::Upper
                }
            } else if coeff > 0 {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            };
            let (val, exact) = match ant_side {
                domain::Side::Lower => (bounds.lower(), origin.lower == trail::BoundOrigin::Exact),
                domain::Side::Upper => (bounds.upper(), origin.upper == trail::BoundOrigin::Exact),
            };
            if !exact {
                return max_depth;
            }
            if explain::is_root_bound(&ctx.problems.problem, col, ant_side, val) {
                continue;
            }
            let d = self.relaxation.trail.premise_depth(col, ant_side, val);
            event_depth = event_depth.max(d);
            if event_depth >= max_depth {
                return max_depth;
            }
        }

        event_depth.min(max_depth)
    }

    fn propagated_gub_event_depth(
        &self,
        ctx: &state::LevelContext,
        link_index: usize,
        event: propagation::activity::PropagatedBound,
        max_depth: u32,
    ) -> u32 {
        let Some(link) = ctx.problems.structure.gub_links.records().get(link_index) else {
            return max_depth;
        };
        if event.column == link.target {
            let mut fixed_one_depth: Option<u32> = None;
            let mut fixed_zero_depth = 0_u32;
            for term in &link.terms {
                let (Some(bounds), Some(origin)) = (
                    self.relaxation.trail.bounds(term.literal.column),
                    self.relaxation.trail.origin(term.literal.column),
                ) else {
                    return max_depth;
                };
                let (one_side, one_val, zero_side, zero_val) = match term.literal.polarity {
                    structure::graph::LiteralPolarity::Positive => {
                        (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64)
                    }
                    structure::graph::LiteralPolarity::Negative => {
                        (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64)
                    }
                    _ => return max_depth,
                };
                let one_exact = match one_side {
                    domain::Side::Lower => {
                        origin.lower == trail::BoundOrigin::Exact && bounds.lower() >= one_val
                    }
                    domain::Side::Upper => {
                        origin.upper == trail::BoundOrigin::Exact && bounds.upper() <= one_val
                    }
                };
                if one_exact {
                    let d = if explain::is_root_bound(
                        &ctx.problems.problem,
                        term.literal.column,
                        one_side,
                        one_val,
                    ) {
                        0
                    } else {
                        self.relaxation
                            .trail
                            .premise_depth(term.literal.column, one_side, one_val)
                    };
                    fixed_one_depth = Some(fixed_one_depth.map_or(d, |prev| prev.min(d)));
                    continue;
                }
                let zero_exact = match zero_side {
                    domain::Side::Lower => {
                        origin.lower == trail::BoundOrigin::Exact && bounds.lower() >= zero_val
                    }
                    domain::Side::Upper => {
                        origin.upper == trail::BoundOrigin::Exact && bounds.upper() <= zero_val
                    }
                };
                if zero_exact
                    && !explain::is_root_bound(
                        &ctx.problems.problem,
                        term.literal.column,
                        zero_side,
                        zero_val,
                    )
                {
                    let d = self.relaxation.trail.premise_depth(
                        term.literal.column,
                        zero_side,
                        zero_val,
                    );
                    fixed_zero_depth = fixed_zero_depth.max(d);
                }
            }

            return fixed_one_depth.unwrap_or(fixed_zero_depth).min(max_depth);
        }

        let Some(term) = link.terms.iter().find(|t| t.literal.column == event.column) else {
            return max_depth;
        };
        let (Some(bounds), Some(origin)) = (
            self.relaxation.trail.bounds(link.target),
            self.relaxation.trail.origin(link.target),
        ) else {
            return max_depth;
        };
        let a_x = link.target_coeff;
        let lo_val = (origin.lower == trail::BoundOrigin::Exact).then_some(bounds.lower());
        let hi_val = (origin.upper == trail::BoundOrigin::Exact).then_some(bounds.upper());
        let (min_ax, min_side, min_bound) = if a_x > 0 {
            (
                lo_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Lower,
                bounds.lower(),
            )
        } else {
            (
                hi_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Upper,
                bounds.upper(),
            )
        };
        let (max_ax, max_side, max_bound) = if a_x > 0 {
            (
                hi_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Upper,
                bounds.upper(),
            )
        } else {
            (
                lo_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Lower,
                bounds.lower(),
            )
        };
        let side_depth = |side: domain::Side, val: i64| -> u32 {
            if explain::is_root_bound(&ctx.problems.problem, link.target, side, val) {
                0
            } else {
                self.relaxation.trail.premise_depth(link.target, side, val)
            }
        };
        let mut best: Option<u32> = None;
        if let (Some(hi), Some(m), Some(rhs)) = (
            link.upper,
            min_ax,
            link.upper.and_then(|u| u.checked_add(term.weight)),
        ) && m > rhs
        {
            let _ = hi;
            let d = side_depth(min_side, min_bound);
            best = Some(best.map_or(d, |prev| prev.min(d)));
        }
        if let (Some(lo), Some(m), Some(rhs)) = (
            link.lower,
            max_ax,
            link.lower.and_then(|l| l.checked_add(term.weight)),
        ) && m < rhs
        {
            let _ = lo;
            let d = side_depth(max_side, max_bound);
            best = Some(best.map_or(d, |prev| prev.min(d)));
        }

        best.unwrap_or(max_depth).min(max_depth)
    }

    /// Flushes buffered clock, metrics, pseudocost, and cut-scheduler deltas into a
    /// [`state::WorkerEpochOutput`] ready for epoch barrier synchronization.
    pub fn flush_epoch_output(&mut self) -> state::WorkerEpochOutput {
        let wid = self.runtime.worker_id;
        let mut out = state::WorkerEpochOutput::new(wid);
        let mut metrics_delta = self.pending.metrics;
        metrics_delta.work.clock_delta = Some(self.runtime.clock.take_delta());
        out.metrics = metrics_delta;
        self.pending.metrics = metrics::MetricsDelta::new(wid);

        out.learning.pseudocosts = std::mem::replace(
            &mut self.pending.pseudocosts,
            pseudocost::PseudocostDelta::new(wid),
        );
        out.learning.cuts.learned_clauses = std::mem::take(&mut self.pending.learned_clauses);
        out.learning.cuts.cut_snapshot = self.policies.cut_scheduler.take_worker_snapshot(wid);

        out
    }
}

pub(crate) fn rational_to_value_floor(r: &number::Rational) -> value::Value {
    if let Some((n, d)) = r.as_ratio_i128()
        && let Some(val) = value::Value::ratio(n, d)
    {
        return val;
    }
    let floored = r.to_big_rational().floor().to_integer();
    let clamped = floored.to_i128().unwrap_or_else(|| {
        if floored.is_negative() {
            i128::MIN
        } else {
            i128::MAX
        }
    });

    value::Value::from(clamped)
}

pub(crate) fn compute_tie_vector_exact(
    problem: &problem::MipProblem,
    values: &[number::Rational],
) -> Vec<number::Rational> {
    let entries = problem.tie().entries();
    if entries.is_empty() {
        return Vec::new();
    }
    let max_coord = entries
        .iter()
        .map(|e| e.coordinate().get())
        .max()
        .unwrap_or(0);
    let len = usize::try_from(max_coord).unwrap_or(0).saturating_add(1);
    let mut acc = vec![BigRational::zero(); len];
    for entry in entries {
        let Some(val) = values.get(entry.column().slot()) else {
            continue;
        };
        let coord = usize::try_from(entry.coordinate().get()).unwrap_or(0);
        if let Some(slot) = acc.get_mut(coord) {
            let term =
                BigRational::from_integer(BigInt::from(entry.scale())) * val.to_big_rational();
            *slot += term;
        }
    }

    acc.into_iter().map(number::Rational::from_big).collect()
}

pub(crate) fn compute_tie_vector(
    problem: &problem::MipProblem,
    values: &[number::Rational],
) -> Vec<i64> {
    let entries = problem.tie().entries();
    if entries.is_empty() {
        return Vec::new();
    }
    let max_coord = entries
        .iter()
        .map(|e| e.coordinate().get())
        .max()
        .unwrap_or(0);
    let mut acc = vec![0_i128; usize::try_from(max_coord).unwrap_or(0).saturating_add(1)];
    for entry in entries {
        if let Some(val) = values
            .get(entry.column().slot())
            .and_then(number::Rational::as_i128)
            && let Some(slot) = acc.get_mut(usize::try_from(entry.coordinate().get()).unwrap_or(0))
        {
            *slot = slot.saturating_add(i128::from(entry.scale()).saturating_mul(val));
        }
    }

    acc.into_iter()
        .map(|v| i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX))).unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level};
    use milp_core::{clock, domain};
    use milp_lp::{propagation, structure};
    use milp_presolve::postsolve;

    use crate::config::{self, types};
    use crate::node::{state, worker};

    #[test]
    fn propagate_objective_cutoff_respects_switch_and_detects_empty() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(2, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(1, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let obj = b.objective(vec![(x, 3), (y, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let ps = Arc::new(postsolve::Postsolve::identity());
        let raw_struct = structure::Structure::new();
        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&prob),
            prob,
            ps,
            &raw_struct,
            level::Id::new(0),
            Vec::new(),
        ));

        let mut cfg_off = config::EngineConfig::default();
        cfg_off.search.conflict.switches.objective_prop = types::FeatureSwitch::Off;
        let mut w_off = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg_off).unwrap();
        assert_eq!(
            w_off.propagate_objective_cutoff(&ctx, &cfg_off, 5, 0),
            propagation::activity::PropagationVerdict::Holds
        );

        let cfg_on = config::EngineConfig::default();
        let mut w_on = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg_on).unwrap();
        // Minimum possible 3x + 2y = 3*2 + 2*1 = 8 > 5 -> Empty.
        assert_eq!(
            w_on.propagate_objective_cutoff(&ctx, &cfg_on, 5, 0),
            propagation::activity::PropagationVerdict::Empty
        );
        // Cutoff 10 allows x <= floor((10 - 2)/3) = 2, y <= floor((10 - 6)/2) = 2.
        let mut w_tight =
            worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg_on).unwrap();
        assert_eq!(
            w_tight.propagate_objective_cutoff(&ctx, &cfg_on, 10, 0),
            propagation::activity::PropagationVerdict::Holds
        );
        assert_eq!(w_tight.relaxation.trail.bounds(x).unwrap().upper(), 2);
        assert_eq!(w_tight.relaxation.trail.bounds(y).unwrap().upper(), 2);
        assert_eq!(
            w_tight.relaxation.trail.bounds(x).unwrap(),
            domain::Bounds::new(2, 2).unwrap()
        );
    }
}
