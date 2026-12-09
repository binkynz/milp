//! Two-stage projection-LP feasibility pump (`Binaries` -> `Integers`) with objective
//! blending and stall-cycle perturbation.
//!
//! # References
//!
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.
//! - Tobias Achterberg, Timo Berthold (2007). Improving the feasibility pump. Discrete
//!   Optimization 4(1):77-86.
//! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming
//!   Computation 1(2-3):201-222.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::config;
use crate::config::types;
use crate::node::{self, candidate};
use crate::primal::{self, dive, pump_lp};

const PPM_SCALE: u64 = 1_000_000;
const NEAR_INTEGRAL_TOL: f64 = 1e-4;
const MAX_NEAR_VIOLS: usize = 256;
const MAX_MID_REPAIR_VIOLS: usize = 64;
const DEFAULT_RANDOM_FLIPS: usize = 10;
const NOISE_MODULUS: u64 = 1_001;
const NOISE_SCALE: f64 = 1_000.0;
const NOISE_OFFSET: f64 = 0.3;
const FLIP_SCORE_THRESHOLD: f64 = 0.5;
const HISTORY_WINDOW: usize = 12;
const FP2_ACTIVE_COL_LIMIT: usize = 2_048;
const FP2_PROP_CAP_MIN: u64 = 256;
const FP2_PROP_CAP_MAX: u64 = 2_048;
const EMA_PREV_WEIGHT: f64 = 0.8;
const EMA_CUR_WEIGHT: f64 = 0.2;
const DIST_IMPROVEMENT_RATIO: f64 = 0.9;

fn decay_blend_share(blend_share: u64, stall_rounds: u32, blend: &config::PumpBlendConfig) -> u64 {
    if blend_share == 0 || stall_rounds >= blend.stall_zero_rounds.get() {
        return 0;
    }
    let next = blend_share.saturating_mul(u64::from(blend.decay_ppm.get())) / PPM_SCALE;
    if next < u64::from(blend.min_ppm.get()) {
        0
    } else {
        next
    }
}

/// Request bundle for [`FeasibilityPump::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct PumpRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Optional initial LP relaxation point.
    pub seed_relaxed: Option<&'a [f64]>,
    /// Pump configuration parameters.
    pub config: &'a config::DiveConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> PumpRequest<'a> {
    /// Creates a [`PumpRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        config: &'a config::DiveConfig,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            seed_relaxed: None,
            config,
            cancel: None,
        }
    }

    /// Attaches an optional LP relaxation seed point.
    #[must_use]
    pub const fn with_seed(mut self, seed_relaxed: Option<&'a [f64]>) -> Self {
        self.seed_relaxed = seed_relaxed;
        self
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Two-stage projection-LP feasibility pump (`Binaries` -> `Integers`) using
/// [`milp_lp::solver::LpBuilder`] and [`clock::ClockFrame`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeasibilityPump;

impl FeasibilityPump {
    /// Creates a [`FeasibilityPump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs the two-stage feasibility pump described by `req`, bounded by `frame`.
    pub fn run(
        &self,
        req: &PumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> dive::DiveOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let seed_relaxed = req.seed_relaxed;
        let cfg = req.config;
        let cancel = req.cancel;
        if cfg.pump.mode == types::PumpMode::Off {
            return dive::DiveOutcome::NoPoint;
        }
        let boxes = primal::active_bounds_vec(problem, &[]);
        let binary_cols: Vec<column::Id> = problem
            .columns()
            .iter()
            .filter(|(id, c)| {
                c.integrality() == column::Integrality::Integer
                    && boxes
                        .get(id.slot())
                        .is_some_and(|b| b.lower() >= 0 && b.upper() <= 1 && !b.is_fixed())
            })
            .map(|(id, _)| id)
            .collect();
        let general_int_cols: Vec<column::Id> = problem
            .columns()
            .iter()
            .filter(|(id, c)| {
                c.integrality() == column::Integrality::Integer
                    && boxes
                        .get(id.slot())
                        .is_some_and(|b| !b.is_fixed() && (b.lower() < 0 || b.upper() > 1))
            })
            .map(|(id, _)| id)
            .collect();

        let mut all_int_cols: Vec<column::Id> =
            Vec::with_capacity(binary_cols.len().saturating_add(general_int_cols.len()));
        all_int_cols.extend_from_slice(&binary_cols);
        all_int_cols.extend_from_slice(&general_int_cols);
        all_int_cols.sort_unstable();

        if all_int_cols.is_empty() {
            return dive::DiveOutcome::NoPoint;
        }

        let costs = primal::level_costs(problem, active_level);
        let mut base_pump_lp = pump_lp::build_base_pump_lp(problem, &boxes, &costs);

        let has_continuous = problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() != column::Integrality::Integer);

        let mut lp_vals = match seed_relaxed {
            Some(s) if s.len() == problem.columns().len() => s.to_vec(),
            _ => match base_pump_lp.as_mut().and_then(|base| {
                base.lp
                    .solve_steered_primals(
                        cfg.pump.pivots.initial_lp.get(),
                        frame.clock_mut(),
                        cancel,
                    )
                    .ok()
                    .flatten()
                    .map(|mut v| {
                        v.truncate(base.num_orig_cols);
                        v
                    })
            }) {
                Some(v) => v,
                None => match pump_lp::solve_initial_relaxation(
                    problem,
                    active_level,
                    &boxes,
                    cfg.pump.pivots.initial_lp.get(),
                    frame,
                    cancel,
                ) {
                    Some(v) => v,
                    None => return dive::DiveOutcome::NoPoint,
                },
            },
        };

        let locks_list: Vec<(u32, u32)> = problem
            .columns()
            .iter()
            .map(|(id, _)| {
                let lc = structure_store.locks.counts(id, active_level, None);
                (lc.down, lc.up)
            })
            .collect();

        let base_prop = primal::propagator_with_structure(problem, structure_store, &boxes);
        let nnz: u64 = problem
            .rows()
            .iter()
            .map(|(_, r)| u64::try_from(r.terms().len()).unwrap_or(0))
            .sum::<u64>()
            .max(1);
        let mid_repair_cap = nnz.saturating_mul(8).clamp(4_096, 16_384);
        let prop_round_cap = (nnz / 2).clamp(FP2_PROP_CAP_MIN, FP2_PROP_CAP_MAX);
        let max_restarts = if problem.columns().len() <= FP2_ACTIVE_COL_LIMIT
            && binary_cols.len().saturating_add(general_int_cols.len()) <= 1_024
        {
            2_usize
        } else {
            1_usize
        };

        let mut tried: BTreeSet<Vec<i64>> = BTreeSet::new();
        let mut best_near: Option<(usize, Vec<i64>)> = None;
        let initial_lp = lp_vals.clone();
        struct PumpStageSpec {
            scope: pump_lp::PumpStageScope,
            max_rounds: u32,
            stall_cap: u32,
        }
        let mut stages: Vec<PumpStageSpec> = Vec::with_capacity(2);
        if !binary_cols.is_empty() {
            stages.push(PumpStageSpec {
                scope: pump_lp::PumpStageScope::BinaryOnly,
                max_rounds: cfg.pump.bounds.binary_rounds.get(),
                stall_cap: cfg.pump.bounds.binary_stall.get(),
            });
        }
        if !general_int_cols.is_empty() {
            stages.push(PumpStageSpec {
                scope: pump_lp::PumpStageScope::AllIntegers,
                max_rounds: cfg.pump.bounds.integer_rounds.get(),
                stall_cap: cfg.pump.bounds.integer_stall.get(),
            });
        }
        if stages.is_empty() {
            return dive::DiveOutcome::NoPoint;
        }

        for restart in 0..max_restarts {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                break;
            }
            if restart > 0 {
                lp_vals = perturb_seed_primals(&initial_lp, &boxes, rng);
            }
            let mut mid_repairs_used = 0_u32;
            for &PumpStageSpec {
                scope,
                max_rounds,
                stall_cap,
            } in &stages
            {
                let active_cols = match scope {
                    pump_lp::PumpStageScope::BinaryOnly => &binary_cols,
                    pump_lp::PumpStageScope::AllIntegers => &all_int_cols,
                };
                let mut history: Vec<Vec<i64>> = Vec::new();
                let mut stall_rounds = 0_u32;
                let mut best_dist: Option<f64> = None;
                let mut ema_infeas = 0.0_f64;
                let mut blend_share = if cfg.pump.mode == types::PumpMode::Objective {
                    u64::from(cfg.pump.blend.initial_ppm.get())
                } else {
                    0_u64
                };

                for round_idx in 0..max_rounds {
                    if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                        break;
                    }
                    let mut rounded = if !history.is_empty() {
                        round_propagated_fp2(
                            problem,
                            &base_prop,
                            &boxes,
                            active_cols,
                            &lp_vals,
                            prop_round_cap,
                            frame,
                        )
                    } else {
                        primal::round_nearest_direct(problem, &boxes, &lp_vals)
                    };
                    frame.record(
                        clock::CounterFamily::Scan,
                        u64::try_from(active_cols.len()).unwrap_or(1).max(1),
                    );
                    let mut active_frac_sum = 0.0_f64;
                    let mut all_active_near = true;
                    for c in active_cols {
                        let lv = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                        let tv = rounded
                            .get(c.slot())
                            .copied()
                            .unwrap_or(0)
                            .to_f64()
                            .unwrap_or(0.0);
                        let gap = (lv - tv).abs();
                        active_frac_sum += gap;
                        if gap > NEAR_INTEGRAL_TOL {
                            all_active_near = false;
                        }
                    }
                    let avg_infeas =
                        active_frac_sum / active_cols.len().max(1).to_f64().unwrap_or(1.0);
                    ema_infeas = if round_idx == 0 {
                        avg_infeas
                    } else {
                        EMA_PREV_WEIGHT * ema_infeas + EMA_CUR_WEIGHT * avg_infeas
                    };

                    let viols = pump_lp::count_row_feasibility_violations(problem, &rounded);
                    if (viols == 0
                        || (has_continuous
                            && all_active_near
                            && (scope != pump_lp::PumpStageScope::BinaryOnly
                                || general_int_cols.is_empty())))
                        && tried.insert(rounded.clone())
                    {
                        let cont_ok = !has_continuous
                            || pump_lp::complete_continuous_feasible(
                                &mut base_pump_lp,
                                problem,
                                &costs,
                                &rounded,
                                &cfg.pump.pivots,
                                frame,
                                cancel,
                            );
                        if cont_ok {
                            return dive::DiveOutcome::Candidate(
                                candidate::CandidatePoint::ReducedIntegral(point::Point::new(
                                    rounded,
                                )),
                            );
                        }
                    }
                    if viols > 0 && viols <= MAX_NEAR_VIOLS {
                        let replace = best_near.as_ref().is_none_or(|(bv, _)| viols < *bv);
                        if replace {
                            best_near = Some((viols, rounded.clone()));
                        }
                    }

                    // Cycle detection, bounded mid-pump jump repair, and random perturbation.
                    let key: Vec<i64> = active_cols
                        .iter()
                        .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                        .collect();
                    if (blend_share == 0 || stall_rounds > 0)
                        && history.contains(&key)
                        && viols > 0
                        && viols <= MAX_MID_REPAIR_VIOLS
                        && mid_repairs_used < 2
                        && !frame.is_expired()
                    {
                        mid_repairs_used = mid_repairs_used.saturating_add(1);
                        let mid_jreq = primal::jump::JumpRequest::new(
                            problem,
                            active_level,
                            &boxes,
                            &rounded,
                            primal::jump::JumpConfig::default(),
                        )
                        .with_cancel(cancel);
                        let mut mid_jframe = frame.push_frame(mid_repair_cap);
                        let mid_jout = primal::jump::FeasibilityJump::new().run(
                            &mid_jreq,
                            rng,
                            &mut mid_jframe,
                        );
                        let _ = mid_jframe.finish();
                        if let primal::LpFreeOutcome::Candidate(cand) = mid_jout {
                            return dive::DiveOutcome::Candidate(cand);
                        }
                    }
                    if history.last() == Some(&key) {
                        let lo_f = cfg.pump.flips.min.get().min(cfg.pump.flips.max.get());
                        let hi_f = cfg.pump.flips.min.get().max(cfg.pump.flips.max.get());
                        let span = u64::from(hi_f.saturating_sub(lo_f)).saturating_add(1);
                        let flips = usize::try_from(u64::from(lo_f) + rng.next_bounded(span))
                            .unwrap_or(DEFAULT_RANDOM_FLIPS);
                        let mut ranked: Vec<(f64, column::Id)> = active_cols
                            .iter()
                            .copied()
                            .map(|c| {
                                let lp_v = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                                let t_v = rounded
                                    .get(c.slot())
                                    .copied()
                                    .unwrap_or(0)
                                    .to_f64()
                                    .unwrap_or(0.0);
                                ((lp_v - t_v).abs(), c)
                            })
                            .collect();
                        ranked.sort_by(|(da, ca), (db, cb)| {
                            db.total_cmp(da).then_with(|| ca.cmp(cb))
                        });
                        for &(_, col) in ranked.iter().take(flips) {
                            pump_lp::flip_target(col, &boxes, &lp_vals, &mut rounded);
                        }
                    } else if history.contains(&key) {
                        for &col in active_cols {
                            let lp_v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
                            let t_v = rounded
                                .get(col.slot())
                                .copied()
                                .unwrap_or(0)
                                .to_f64()
                                .unwrap_or(0.0);
                            let noise = rng.next_bounded(NOISE_MODULUS).to_f64().unwrap_or(0.0)
                                / NOISE_SCALE
                                - NOISE_OFFSET;
                            if (lp_v - t_v).abs() + noise.max(0.0) > FLIP_SCORE_THRESHOLD {
                                pump_lp::flip_target(col, &boxes, &lp_vals, &mut rounded);
                            }
                        }
                    }
                    history.push(
                        active_cols
                            .iter()
                            .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                            .collect(),
                    );
                    if history.len() > HISTORY_WINDOW {
                        history.remove(0);
                    }

                    // Solve projection LP toward `rounded` in place with EMA distance boost
                    // once initial objective-blending rounds have had a chance to steer quality.
                    let proj = pump_lp::ProjectionSpec {
                        problem,
                        boxes: &boxes,
                        target: &rounded,
                        locks: &locks_list,
                        costs: &costs,
                        blend_share_ppm: blend_share,
                        ema_infeas: if round_idx >= 4 { ema_infeas } else { 0.0 },
                        scope,
                        pivots: &cfg.pump.pivots,
                    };
                    let Some(next_lp) =
                        pump_lp::solve_projection_lp(&mut base_pump_lp, &proj, frame, cancel)
                    else {
                        break;
                    };
                    lp_vals = next_lp;

                    let dist: f64 = active_cols
                        .iter()
                        .map(|c| {
                            let lv = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                            let tv = rounded
                                .get(c.slot())
                                .copied()
                                .unwrap_or(0)
                                .to_f64()
                                .unwrap_or(0.0);
                            (lv - tv).abs()
                        })
                        .sum();
                    if dist <= node::INTEGRALITY_EPS {
                        let final_pt = primal::round_nearest_direct(problem, &boxes, &lp_vals);
                        if (pump_lp::count_row_feasibility_violations(problem, &final_pt) == 0
                            || (has_continuous
                                && (scope != pump_lp::PumpStageScope::BinaryOnly
                                    || general_int_cols.is_empty())))
                            && tried.insert(final_pt.clone())
                        {
                            let cont_ok = !has_continuous
                                || pump_lp::complete_continuous_feasible(
                                    &mut base_pump_lp,
                                    problem,
                                    &costs,
                                    &final_pt,
                                    &cfg.pump.pivots,
                                    frame,
                                    cancel,
                                );
                            if cont_ok {
                                return dive::DiveOutcome::Candidate(
                                    candidate::CandidatePoint::ReducedIntegral(point::Point::new(
                                        final_pt,
                                    )),
                                );
                            }
                        }
                        if stall_rounds >= stall_cap {
                            break;
                        }
                    }
                    if best_dist.is_none_or(|b| dist < b * DIST_IMPROVEMENT_RATIO) {
                        best_dist = Some(dist);
                        stall_rounds = 0;
                    } else {
                        stall_rounds = stall_rounds.saturating_add(1);
                        if stall_rounds >= stall_cap {
                            break;
                        }
                    }
                    blend_share = decay_blend_share(blend_share, stall_rounds, &cfg.pump.blend);
                }
            }
        }

        if clock::CancelToken::flag_cancelled(cancel) {
            return dive::DiveOutcome::Cancelled;
        }
        if let Some((_, near_vals)) = best_near {
            let jreq = primal::jump::JumpRequest::new(
                problem,
                active_level,
                &boxes,
                &near_vals,
                primal::jump::JumpConfig::default(),
            )
            .with_cancel(cancel);
            let mut jump_frame = frame.clock_mut().push_frame(primal::PUMP_JUMP_WORK_CAP);
            let jump_out = primal::jump::FeasibilityJump::new().run(&jreq, rng, &mut jump_frame);
            let _ = jump_frame.finish();
            if let primal::LpFreeOutcome::Candidate(cand) = jump_out {
                return dive::DiveOutcome::Candidate(cand);
            }
        }

        dive::DiveOutcome::NoPoint
    }
}

fn round_propagated_fp2(
    problem: &problem::MipProblem,
    base_prop: &propagation::activity::ActivityPropagator<'_>,
    boxes: &[domain::Bounds],
    active_cols: &[column::Id],
    lp_vals: &[f64],
    prop_round_cap: u64,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let mut vals = primal::round_nearest_direct(problem, boxes, lp_vals);
    if active_cols.len() > FP2_ACTIVE_COL_LIMIT {
        return vals;
    }
    let mut order: Vec<(f64, column::Id)> = active_cols
        .iter()
        .copied()
        .filter_map(|col| {
            let lv = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
            let frac = if lv.is_finite() {
                (lv - lv.round()).abs()
            } else {
                0.5
            };
            (frac > NEAR_INTEGRAL_TOL).then_some((frac, col))
        })
        .collect();
    if order.is_empty() {
        return vals;
    }
    order.sort_by(|(fa, ca), (fb, cb)| fa.total_cmp(fb).then_with(|| ca.cmp(cb)));

    let mut prop = base_prop.clone();
    let mut prop_frame = frame.push_frame(prop_round_cap);
    for (_, col) in order {
        if prop_frame.is_expired() {
            break;
        }
        let Some(base_b) = boxes.get(col.slot()).copied() else {
            continue;
        };
        let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(base_b.lower()).max(base_b.lower());
        let hi = hi_ep.finite().unwrap_or(base_b.upper()).min(base_b.upper());
        if lo > hi {
            continue;
        }
        let target = vals.get(col.slot()).copied().unwrap_or(lo).clamp(lo, hi);
        if lo == hi {
            if let Some(cell) = vals.get_mut(col.slot()) {
                *cell = lo;
            }
            continue;
        }
        let mark = prop.mark();
        let ok = prop.tighten(col, domain::Side::Lower, target)
            != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col, domain::Side::Upper, target)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(64, prop_frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if ok {
            if let Some(cell) = vals.get_mut(col.slot()) {
                *cell = target;
            }
            continue;
        }
        prop.undo(mark);
        let alt = if target > lo { target - 1 } else { target + 1 }.clamp(lo, hi);
        let alt_mark = prop.mark();
        let alt_ok = alt != target
            && prop.tighten(col, domain::Side::Lower, alt)
                != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col, domain::Side::Upper, alt)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(64, prop_frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if alt_ok {
            if let Some(cell) = vals.get_mut(col.slot()) {
                *cell = alt;
            }
        } else {
            prop.undo(alt_mark);
        }
    }
    let _ = prop_frame.finish();

    vals
}

fn perturb_seed_primals(
    base: &[f64],
    boxes: &[domain::Bounds],
    rng: &mut clock::DeterministicRng,
) -> Vec<f64> {
    base.iter()
        .enumerate()
        .map(|(slot, &v)| {
            let Some(b) = boxes.get(slot).copied() else {
                return v;
            };
            if b.is_fixed() || !v.is_finite() {
                return v;
            }
            let lo = b.lower().to_f64().unwrap_or(0.0);
            let hi = b.upper().to_f64().unwrap_or(0.0);
            let draw = rng.next_bounded(101).to_f64().unwrap_or(50.0) / 100.0;
            let sample = lo + draw * (hi - lo);
            0.75 * v + 0.25 * sample
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure;

    use crate::config;
    use crate::primal::{dive, pump};

    #[test]
    fn feasibility_pump_finds_feasible_point() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let store = structure::Structure::new();
        let cfg = config::EngineConfig::default();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rng = clock::DeterministicRng::new(1, 0, 0, clock::WorkerId::MAIN);
        let mut p_frame = clk.push_frame(100_000);
        let preq = pump::PumpRequest::new(&problem, &store, level::Id::new(0), &cfg.search.dive)
            .with_seed(Some(&[0.5, 0.5]));
        let p_out = pump::FeasibilityPump::new().run(&preq, &mut rng, &mut p_frame);
        assert!(matches!(p_out, dive::DiveOutcome::Candidate(_)));
    }

    #[test]
    fn feasibility_pump_handles_general_integer_interior_targets() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 2), (y, 2)],
            5,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let store = structure::Structure::new();
        let cfg = config::EngineConfig::default();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut rng = clock::DeterministicRng::new(11, 0, 0, clock::WorkerId::MAIN);
        let mut p_frame = clk.push_frame(200_000);
        // Seed rounds to interior targets [1, 1], exercising in-place interior distance updates.
        let preq = pump::PumpRequest::new(&problem, &store, level::Id::new(0), &cfg.search.dive)
            .with_seed(Some(&[1.4, 1.4]));
        let p_out = pump::FeasibilityPump::new().run(&preq, &mut rng, &mut p_frame);
        assert!(matches!(p_out, dive::DiveOutcome::Candidate(_)));
    }

    #[test]
    fn decay_blend_share_zeros_below_min_and_on_stall_limit() {
        let blend = config::PumpBlendConfig::default();
        let decayed = super::decay_blend_share(blend.initial_ppm.get().into(), 0, &blend);
        assert!(decayed > 0 && decayed < u64::from(blend.initial_ppm.get()));

        assert_eq!(
            super::decay_blend_share(u64::from(blend.min_ppm.get()), 0, &blend),
            0
        );
        assert_eq!(
            super::decay_blend_share(
                u64::from(blend.initial_ppm.get()),
                blend.stall_zero_rounds.get(),
                &blend,
            ),
            0
        );
    }

    #[test]
    fn stage2_pump_tracks_binary_columns_and_fails_closed_without_base_lp() {
        let mut b = builder::Builder::new();
        let bin = b.add_column(column::Column::binary().unwrap()).unwrap();
        let int_col = b
            .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
            .unwrap();
        let cont = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Require bin = 1 and int_col >= 1; fractional seed [0.5, 1.0, 0.0] has integral int_col
        // while bin is fractional.
        b.add_row(row::Row::at_least(
            vec![(bin, 2), (cont, 1)],
            2,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        b.add_row(row::Row::at_least(
            vec![(int_col, 1)],
            1,
            row::Origin::Model(row::Tag::new(1)),
        ))
        .unwrap();
        let obj = b
            .objective(vec![(bin, 1), (int_col, 1), (cont, 2)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);
        let costs = crate::primal::level_costs(&problem, level::Id::new(0));
        assert!(!super::pump_lp::complete_continuous_feasible(
            &mut None,
            &problem,
            &costs,
            &[0, 1, 0],
            &config::PumpPivotConfig::default(),
            &mut frame,
            None,
        ));
        let _ = frame.finish();

        let store = structure::Structure::new();
        let cfg = config::EngineConfig::default();
        let mut rng = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::MAIN);
        let mut p_frame = clk.push_frame(200_000);
        let preq = pump::PumpRequest::new(&problem, &store, level::Id::new(0), &cfg.search.dive)
            .with_seed(Some(&[0.5, 1.0, 0.0]));
        let p_out = pump::FeasibilityPump::new().run(&preq, &mut rng, &mut p_frame);
        match p_out {
            dive::DiveOutcome::Candidate(
                crate::node::candidate::CandidatePoint::ReducedIntegral(pt),
            ) => {
                assert!(
                    pt.value(bin).is_some_and(|v| v == 0 || v == 1),
                    "binary must stay valid binary"
                );
            }
            dive::DiveOutcome::NoPoint => {}
            other => panic!("unexpected pump outcome: {other:?}"),
        }
    }
}
