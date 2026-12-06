//! LP-free constructive primal heuristics: lock-aware [`Rounding`], multi-start
//! [`crate::primal::shift::ShiftPropagate`], constructive propagation dives
//! ([`crate::primal::lock_fixing::lock_fixing_detailed`],
//! [`crate::primal::interval_sweep::lock_fixing_seed`]), and exact one-opt coordinate interval sweeps.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.
//! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-based
//!   primal heuristics for mixed integer programming. Annals of Operations Research.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::node::candidate;
use crate::primal::{self, interval_sweep};

/// Request parameters for [`Rounding::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RoundingRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// LP relaxation primal values.
    pub relaxed: &'a [f64],
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RoundingRequest<'a> {
    /// Creates a [`RoundingRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        relaxed: &'a [f64],
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            bounds,
            relaxed,
            cancel: None,
        }
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Lock-aware and lazy-capability-aware LP relaxation rounding heuristic.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rounding;

impl Rounding {
    /// Creates a [`Rounding`] heuristic driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Rounds fractional integer columns of `req.relaxed` using structural locks (and honoring
    /// [`candidate::CandidateEvaluator::combined_lazy_locks`]) with [`propagation::activity::ActivityPropagator`].
    pub fn run(
        &self,
        req: &RoundingRequest<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let relaxed = req.relaxed;
        let cancel = req.cancel;
        let base_boxes = primal::active_bounds_vec(problem, bounds);
        let costs = primal::level_costs(problem, active_level);
        let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, &base_boxes);

        let mut int_cols: Vec<(f64, column::Id)> = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                continue;
            };
            if b.is_fixed() {
                continue;
            }
            let lp_val = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            let frac = if lp_val.is_finite() {
                (lp_val - lp_val.round()).abs()
            } else {
                0.5
            };
            int_cols.push((frac, col_id));
        }

        int_cols.sort_by(|(fa, ca), (fb, cb)| fa.total_cmp(fb).then_with(|| ca.cmp(cb)));

        let mut fallback_vals: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(col_id, _)| {
                let b = base_boxes
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(domain::Bounds::ZERO);
                let rv = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
                primal::round_f64_clamped(rv, b.lower(), b.upper())
            })
            .collect();
        let mut free_int_cols = Vec::with_capacity(int_cols.len());

        for &(_, col_id) in &int_cols {
            free_int_cols.push(col_id);
        }

        for (_, col_id) in int_cols {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                return if clock::CancelToken::flag_cancelled(cancel) {
                    primal::LpFreeOutcome::Cancelled
                } else {
                    primal::LpFreeOutcome::NoPoint
                };
            }
            let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
                continue;
            };
            let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
            let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
            if lo == hi {
                if let Some(slot) = fallback_vals.get_mut(col_id.slot()) {
                    *slot = lo;
                }
                continue;
            }
            let lp_val = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            let floor_val = primal::floor_f64_clamped(lp_val, lo, hi);
            let ceil_val = if lp_val.is_finite() {
                primal::ceil_f64_clamped(lp_val, lo, hi)
            } else {
                floor_val
            };

            let target = if floor_val == ceil_val {
                floor_val
            } else {
                let locks = structure_store.locks.counts(col_id, active_level, None);
                let lazy_locks =
                    candidate::CandidateEvaluator::combined_lazy_locks(problem, col_id);
                let (down_l, up_l) = match lazy_locks {
                    Some(ll) => (
                        locks.down.saturating_add(ll.down()),
                        locks.up.saturating_add(ll.up()),
                    ),
                    None => (locks.down, locks.up),
                };
                if down_l < up_l {
                    floor_val
                } else if up_l < down_l {
                    ceil_val
                } else {
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost > 0 {
                        floor_val
                    } else if cost < 0 {
                        ceil_val
                    } else {
                        primal::round_f64_clamped(lp_val, lo, hi)
                    }
                }
            };

            let mark = prop.mark();
            let mut chosen = target;
            if prop.tighten(col_id, domain::Side::Lower, chosen)
                == propagation::activity::PropagationVerdict::Empty
                || prop.tighten(col_id, domain::Side::Upper, chosen)
                    == propagation::activity::PropagationVerdict::Empty
                || prop.propagate(4_096, frame.clock_mut())
                    == propagation::activity::PropagationVerdict::Empty
            {
                prop.undo(mark);
                let alt = if chosen == floor_val {
                    ceil_val
                } else {
                    floor_val
                };
                let mark_alt = prop.mark();
                let alt_ok = alt != chosen
                    && prop.tighten(col_id, domain::Side::Lower, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col_id, domain::Side::Upper, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(4_096, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if alt_ok {
                    chosen = alt;
                } else {
                    prop.undo(mark_alt);
                }
            }
            if let Some(slot) = fallback_vals.get_mut(col_id.slot()) {
                *slot = chosen;
            }
            frame.record(clock::CounterFamily::Polish, 1);
        }

        if let primal::LpFreeOutcome::Candidate(cand) = build_integral_outcome(problem, &prop) {
            return primal::LpFreeOutcome::Candidate(cand);
        }
        if !frame.is_expired()
            && !clock::CancelToken::flag_cancelled(cancel)
            && interval_sweep::sweep_coordinate_seed(
                problem,
                &base_boxes,
                &free_int_cols,
                &mut fallback_vals,
                frame,
                cancel,
            )
        {
            return primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(fallback_vals),
            ));
        }

        primal::LpFreeOutcome::NoPoint
    }
}

pub(crate) fn build_integral_outcome(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
) -> primal::LpFreeOutcome {
    let mut vals = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            return primal::LpFreeOutcome::NoPoint;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if col_def.integrality() == column::Integrality::Integer && lo != hi {
            return primal::LpFreeOutcome::NoPoint;
        }
        vals.push(lo);
    }

    // Pure-integer rows must hold; mixed rows are delegated to CandidateEvaluator continuous completion.
    for (_, r_def) in problem.rows().iter() {
        let pure_int = r_def.terms().iter().all(|(col, _)| {
            problem
                .columns()
                .get(*col)
                .is_some_and(|d| d.integrality() == column::Integrality::Integer)
        });
        if pure_int && primal::row_violation(r_def, &vals) > 0 {
            return primal::LpFreeOutcome::NoPoint;
        }
    }

    primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
        point::Point::new(vals),
    ))
}

/// Chooses the lowest-violation starting integer vector among standard box endpoints
/// (`Zero`, `Lower`, `Upper`, `Cost`, `Lock`), breaking ties by lowest level objective and canonical
/// order (Berthold 2006).
#[must_use]
pub(crate) fn best_box_seed_with_viols(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
) -> (usize, Vec<i64>) {
    let base_boxes = primal::active_bounds_vec(problem, bounds);
    let costs = primal::level_costs(problem, active_level);
    let mut best: Option<(usize, i128, Vec<i64>)> = None;

    for kind in [
        BoxSeedKind::Zero,
        BoxSeedKind::Lock,
        BoxSeedKind::Cost,
        BoxSeedKind::Lower,
        BoxSeedKind::Upper,
    ] {
        let candidate: Vec<i64> = problem
            .columns()
            .iter()
            .enumerate()
            .map(|(slot, (col_id, col_def))| {
                let b = base_boxes
                    .get(slot)
                    .copied()
                    .unwrap_or(domain::Bounds::ZERO);
                if col_def.integrality() != column::Integrality::Integer || b.is_fixed() {
                    return 0_i64.clamp(b.lower(), b.upper());
                }
                let c = costs.get(slot).copied().unwrap_or(0);
                let cost_end = if c < 0 { b.upper() } else { b.lower() };
                match kind {
                    BoxSeedKind::Zero => 0_i64.clamp(b.lower(), b.upper()),
                    BoxSeedKind::Lower => b.lower(),
                    BoxSeedKind::Upper => b.upper(),
                    BoxSeedKind::Cost => cost_end,
                    BoxSeedKind::Lock => {
                        let locks = structure_store.locks.counts(col_id, active_level, None);
                        if locks.down < locks.up {
                            b.lower()
                        } else if locks.up < locks.down {
                            b.upper()
                        } else {
                            cost_end
                        }
                    }
                }
            })
            .collect();
        let viols = primal::count_violated_rows(problem, &candidate);
        let obj: i128 = candidate.iter().zip(&costs).fold(0_i128, |acc, (&v, &c)| {
            acc.saturating_add(i128::from(v).saturating_mul(i128::from(c)))
        });
        let replace = match &best {
            None => true,
            Some((bv, bo, _)) => viols < *bv || (viols == *bv && obj < *bo),
        };
        if replace {
            best = Some((viols, obj, candidate));
        }
    }

    best.map_or_else(
        || {
            (
                usize::MAX,
                base_boxes
                    .iter()
                    .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                    .collect(),
            )
        },
        |(v, _, pts)| (v, pts),
    )
}

/// Evaluates the five standard box-corner points (`Zero`, `Lock`, `Cost`, `Lower`, `Upper`) and
/// returns the point with fewest violated rows (breaking ties by objective value).
#[must_use]
pub fn best_box_seed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
) -> Vec<i64> {
    best_box_seed_with_viols(problem, structure_store, active_level, bounds).1
}

#[derive(Clone, Copy)]
enum BoxSeedKind {
    Zero,
    Lock,
    Cost,
    Lower,
    Upper,
}
