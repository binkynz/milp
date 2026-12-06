//! Two-stage projection-LP feasibility pump (`Binaries` -> `Integers`) with objective
//! blending and stall-cycle perturbation.
//!
//! # References
//!
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.
//! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming
//!   Computation 1(2-3):201-222.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain, raw};
use milp_lp::{solver, structure};

use crate::config;
use crate::config::types;
use crate::node::{self, candidate};
use crate::primal::{self, dive};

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

        if binary_cols.is_empty() && general_int_cols.is_empty() {
            return dive::DiveOutcome::NoPoint;
        }

        let costs = primal::level_costs(problem, active_level);
        let mut base_pump_lp = build_base_pump_lp(problem, &boxes, &costs);

        let has_continuous = problem
            .columns()
            .iter()
            .any(|(_, c)| c.integrality() != column::Integrality::Integer);

        let mut lp_vals = match seed_relaxed {
            Some(s) if s.len() == problem.columns().len() => s.to_vec(),
            _ => match base_pump_lp.as_mut().and_then(|base| {
                base.lp
                    .solve_steered_primals(5_000, frame.clock_mut(), cancel)
                    .ok()
                    .flatten()
            }) {
                Some(v) => v,
                None => {
                    match solve_initial_relaxation(problem, active_level, &boxes, frame, cancel) {
                        Some(v) => v,
                        None => return dive::DiveOutcome::NoPoint,
                    }
                }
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

        let mut tried: BTreeSet<Vec<i64>> = BTreeSet::new();
        let mut best_near: Option<(usize, Vec<i64>)> = None;
        struct PumpStageSpec {
            scope: PumpStageScope,
            max_rounds: u32,
            stall_cap: u32,
        }
        let mut stages: Vec<PumpStageSpec> = Vec::with_capacity(2);
        if !binary_cols.is_empty() {
            stages.push(PumpStageSpec {
                scope: PumpStageScope::BinaryOnly,
                max_rounds: cfg.pump.bounds.binary_rounds.get(),
                stall_cap: 70,
            });
        }
        if !general_int_cols.is_empty() {
            stages.push(PumpStageSpec {
                scope: PumpStageScope::AllIntegers,
                max_rounds: cfg.pump.bounds.integer_rounds.get(),
                stall_cap: 200,
            });
        }
        if stages.is_empty() {
            return dive::DiveOutcome::NoPoint;
        }

        for PumpStageSpec {
            scope,
            max_rounds,
            stall_cap,
        } in stages
        {
            let active_cols = match scope {
                PumpStageScope::BinaryOnly => &binary_cols,
                PumpStageScope::AllIntegers => &general_int_cols,
            };
            let mut history: Vec<Vec<i64>> = Vec::new();
            let mut stall_rounds = 0_u32;
            let mut best_dist: Option<f64> = None;
            let mut blend_share = if cfg.pump.mode == types::PumpMode::Objective {
                500_000_u64
            } else {
                0_u64
            };

            for _round in 0..max_rounds {
                if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                    break;
                }
                let mut rounded = primal::round_nearest_direct(problem, &boxes, &lp_vals);
                frame.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(active_cols.len()).unwrap_or(1).max(1),
                );
                let all_active_near = active_cols.iter().all(|c| {
                    let lv = lp_vals.get(c.slot()).copied().unwrap_or(0.0);
                    let tv = rounded
                        .get(c.slot())
                        .copied()
                        .unwrap_or(0)
                        .to_f64()
                        .unwrap_or(0.0);
                    (lv - tv).abs() <= 1e-4
                });
                let viols = count_row_feasibility_violations(problem, &rounded);
                if (viols == 0
                    || (has_continuous
                        && all_active_near
                        && (scope != PumpStageScope::BinaryOnly || general_int_cols.is_empty())))
                    && tried.insert(rounded.clone())
                {
                    let cont_ok = !has_continuous
                        || complete_continuous_feasible(
                            &mut base_pump_lp,
                            problem,
                            &costs,
                            &rounded,
                            frame,
                            cancel,
                        );
                    if cont_ok {
                        return dive::DiveOutcome::Candidate(
                            candidate::CandidatePoint::ReducedIntegral(point::Point::new(rounded)),
                        );
                    }
                }
                if viols > 0 && viols <= 256 {
                    let replace = best_near.as_ref().is_none_or(|(bv, _)| viols < *bv);
                    if replace {
                        best_near = Some((viols, rounded.clone()));
                    }
                }

                // Cycle detection & random perturbation over active columns.
                let key: Vec<i64> = active_cols
                    .iter()
                    .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                    .collect();
                if history.last() == Some(&key) {
                    let lo_f = cfg.pump.flips.min.get().min(cfg.pump.flips.max.get());
                    let hi_f = cfg.pump.flips.min.get().max(cfg.pump.flips.max.get());
                    let span = u64::from(hi_f.saturating_sub(lo_f)).saturating_add(1);
                    let flips =
                        usize::try_from(u64::from(lo_f) + rng.next_bounded(span)).unwrap_or(10);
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
                    ranked.sort_by(|(da, ca), (db, cb)| db.total_cmp(da).then_with(|| ca.cmp(cb)));
                    for &(_, col) in ranked.iter().take(flips) {
                        flip_target(col, &boxes, &lp_vals, &mut rounded);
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
                        let noise = rng.next_bounded(1_001).to_f64().unwrap_or(0.0) / 1_000.0 - 0.3;
                        if (lp_v - t_v).abs() + noise.max(0.0) > 0.5 {
                            flip_target(col, &boxes, &lp_vals, &mut rounded);
                        }
                    }
                }
                history.push(
                    active_cols
                        .iter()
                        .map(|c| rounded.get(c.slot()).copied().unwrap_or(0))
                        .collect(),
                );
                if history.len() > 3 {
                    history.remove(0);
                }

                // Solve projection LP toward `rounded`, reusing warm persistent `base_pump_lp`
                // whenever all active projection targets sit at column bounds.
                let proj = ProjectionSpec {
                    problem,
                    boxes: &boxes,
                    target: &rounded,
                    locks: &locks_list,
                    costs: &costs,
                    blend_share_ppm: blend_share,
                    scope,
                };
                let Some(next_lp) = solve_projection_lp(&mut base_pump_lp, &proj, frame, cancel)
                else {
                    break;
                };
                lp_vals = next_lp;
                if blend_share >= 10_000 {
                    blend_share = blend_share.saturating_mul(7) / 10;
                }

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
                    if (count_row_feasibility_violations(problem, &final_pt) == 0
                        || (has_continuous
                            && (scope != PumpStageScope::BinaryOnly
                                || general_int_cols.is_empty())))
                        && tried.insert(final_pt.clone())
                    {
                        let cont_ok = !has_continuous
                            || complete_continuous_feasible(
                                &mut base_pump_lp,
                                problem,
                                &costs,
                                &final_pt,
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
                if best_dist.is_none_or(|b| dist < b * 0.9) {
                    best_dist = Some(dist);
                    stall_rounds = 0;
                } else {
                    stall_rounds = stall_rounds.saturating_add(1);
                    if stall_rounds >= stall_cap {
                        break;
                    }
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

fn flip_target(col: column::Id, boxes: &[domain::Bounds], lp_vals: &[f64], rounded: &mut [i64]) {
    let Some(b) = boxes.get(col.slot()).copied() else {
        return;
    };
    let Some(cur) = rounded.get_mut(col.slot()) else {
        return;
    };
    if b.lower() >= 0 && b.upper() <= 1 {
        *cur = b.lower().saturating_add(b.upper()).saturating_sub(*cur);
    } else {
        let cur_f = cur.to_f64().unwrap_or(0.0);
        let lp_v = lp_vals.get(col.slot()).copied().unwrap_or(cur_f);
        let dir = if lp_v >= cur_f { 1 } else { -1 };
        let next = cur.saturating_add(dir).clamp(b.lower(), b.upper());
        *cur = if next == *cur {
            cur.saturating_sub(dir).clamp(b.lower(), b.upper())
        } else {
            next
        };
    }
}

fn count_row_feasibility_violations(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| {
            let mut act_int = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            for &(col, coeff) in r.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(col_def) = problem.columns().get(col) else {
                    continue;
                };
                if col_def.integrality() == column::Integrality::Integer {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act_int =
                        act_int.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                } else {
                    let (tlo, thi) = primal::continuous_term_range(
                        i128::from(coeff),
                        col_def.lower(),
                        col_def.upper(),
                    );
                    cont_min = match (cont_min, tlo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, thi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
            }
            let (lo, hi) = r.bounds();
            let lo_broken = match (lo, cont_max) {
                (Some(l), Some(cm)) => act_int.saturating_add(cm) < i128::from(l),
                _ => false,
            };
            let hi_broken = match (hi, cont_min) {
                (Some(h), Some(cm)) => act_int.saturating_add(cm) > i128::from(h),
                _ => false,
            };
            lo_broken || hi_broken
        })
        .count()
}

fn solve_initial_relaxation(
    problem: &problem::MipProblem,
    active_level: level::Id,
    boxes: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let costs = primal::level_costs(problem, active_level);
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let mut lp = builder.build().ok()?;
    let out = lp
        .solve_with_cancel(5_000, frame.clock_mut(), cancel)
        .ok()?;
    let primals = out.primals_slice()?;

    Some(
        primals
            .iter()
            .map(|r| {
                let b = r.to_big_rational();
                b.numer().to_f64().unwrap_or(0.0) / b.denom().to_f64().unwrap_or(1.0)
            })
            .collect(),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PumpStageScope {
    BinaryOnly,
    AllIntegers,
}

struct ProjectionSpec<'a> {
    problem: &'a problem::MipProblem,
    boxes: &'a [domain::Bounds],
    target: &'a [i64],
    locks: &'a [(u32, u32)],
    costs: &'a [i64],
    blend_share_ppm: u64,
    scope: PumpStageScope,
}

struct BasePumpLp {
    lp: solver::LpSolver,
    vars: Vec<solver::Var>,
}

fn build_base_pump_lp(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    costs: &[i64],
) -> Option<BasePumpLp> {
    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }
    let obj_terms: Vec<(solver::Var, i64)> = vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    let lp = builder.build_with_options(opts).ok()?;

    Some(BasePumpLp { lp, vars })
}

fn complete_continuous_feasible(
    base: &mut Option<BasePumpLp>,
    problem: &problem::MipProblem,
    costs: &[i64],
    rounded: &[i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let Some(base_lp) = base.as_mut() else {
        return true;
    };
    let mark = base_lp.lp.mark();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(&var) = base_lp.vars.get(col_id.slot()) else {
            let _ = base_lp.lp.undo(mark);
            return false;
        };
        let target = rounded.get(col_id.slot()).copied().unwrap_or(0);
        if matches!(
            base_lp.lp.tighten(var, solver::Side::Lower, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) || matches!(
            base_lp.lp.tighten(var, solver::Side::Upper, target),
            Ok(solver::Tightened::Empty) | Err(_)
        ) {
            let _ = base_lp.lp.undo(mark);
            return false;
        }
    }
    let obj_terms: Vec<(solver::Var, i64)> = base_lp
        .vars
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = costs.get(i).copied().unwrap_or(0);
            (c != 0).then_some((v, c))
        })
        .collect();
    let ok = base_lp
        .lp
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .is_ok()
        && base_lp
            .lp
            .solve_steered_primals(1_000, frame.clock_mut(), cancel)
            .ok()
            .flatten()
            .is_some();
    let _ = base_lp.lp.undo(mark);

    ok
}

fn solve_projection_lp(
    base: &mut Option<BasePumpLp>,
    spec: &ProjectionSpec<'_>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<f64>> {
    let problem = spec.problem;
    let boxes = spec.boxes;
    let target = spec.target;
    let locks = spec.locks;
    let costs = spec.costs;
    let blend_share_ppm = spec.blend_share_ppm;
    let scope = spec.scope;

    // Fast persistent warm-started path whenever no interior split slacks are needed
    // (always holds in binary stage and whenever general-integer targets sit at bounds).
    let needs_interior = scope != PumpStageScope::BinaryOnly
        && problem.columns().iter().any(|(col_id, col_def)| {
            if col_def.integrality() != column::Integrality::Integer {
                return false;
            }
            let Some(b) = boxes.get(col_id.slot()).copied() else {
                return false;
            };
            if b.is_fixed() {
                return false;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                return false;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            t > b.lower() && t < b.upper()
        });

    if !needs_interior && let Some(base_lp) = base.as_mut() {
        let mut obj_terms: Vec<(solver::Var, i64)> = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let b = boxes.get(col_id.slot()).copied()?;
            if b.is_fixed() {
                continue;
            }
            let is_bin = b.lower() >= 0 && b.upper() <= 1;
            if scope == PumpStageScope::BinaryOnly && !is_bin {
                continue;
            }
            let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
            if (dl == 0) != (ul == 0) {
                continue;
            }
            let t = target
                .get(col_id.slot())
                .copied()
                .unwrap_or(b.lower())
                .clamp(b.lower(), b.upper());
            let var = *base_lp.vars.get(col_id.slot())?;
            let dist_w = if blend_share_ppm > 0 {
                1_000_i64
            } else {
                1_i64
            };
            if t == b.lower() {
                obj_terms.push((var, dist_w));
            } else if t == b.upper() {
                obj_terms.push((var, -dist_w));
            }
        }
        if blend_share_ppm > 0 {
            let obj_scale = i64::try_from(blend_share_ppm / 1_000).unwrap_or(0);
            if obj_scale > 0 {
                for (idx, &v) in base_lp.vars.iter().enumerate() {
                    let c = costs.get(idx).copied().unwrap_or(0);
                    if c != 0
                        && let Some(sc) = c.checked_mul(obj_scale)
                    {
                        obj_terms.push((v, sc));
                    }
                }
            }
        }
        base_lp
            .lp
            .set_objective(raw::RawSense::Minimize, obj_terms)
            .ok()?;

        return base_lp
            .lp
            .solve_steered_primals(2_000, frame.clock_mut(), cancel)
            .ok()?;
    }

    let mut builder = solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        let b = boxes.get(col_id.slot()).copied()?;
        vars.push(builder.add_bounded(b.lower(), b.upper()).ok()?);
    }
    for (_, r_def) in problem.rows().iter() {
        let terms: Vec<(solver::Var, i64)> = r_def
            .terms()
            .iter()
            .filter_map(|&(c, v)| Some((*vars.get(c.slot())?, v)))
            .collect();
        builder.add_row(terms, r_def.domain_range()).ok()?;
    }

    let mut obj_terms: Vec<(solver::Var, i64)> = Vec::new();
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        let is_bin = b.lower() >= 0 && b.upper() <= 1;
        if scope == PumpStageScope::BinaryOnly && !is_bin {
            continue;
        }
        let (dl, ul) = locks.get(col_id.slot()).copied().unwrap_or((0, 0));
        if (dl == 0) != (ul == 0) {
            continue;
        }
        let t = target
            .get(col_id.slot())
            .copied()
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper());
        let var = *vars.get(col_id.slot())?;
        let dist_w = if blend_share_ppm > 0 {
            1_000_i64
        } else {
            1_i64
        };
        if t == b.lower() {
            obj_terms.push((var, dist_w));
        } else if t == b.upper() {
            obj_terms.push((var, -dist_w));
        } else if let Some(span) = b.upper().checked_sub(b.lower()) {
            let d_var = builder.add_bounded(0, span).ok()?;
            let _ = builder.add_ge([(d_var, 1), (var, -1)], -t);
            let _ = builder.add_ge([(d_var, 1), (var, 1)], t);
            obj_terms.push((d_var, dist_w));
        }
    }

    if blend_share_ppm > 0 {
        let obj_scale = i64::try_from(blend_share_ppm / 1_000).unwrap_or(0);
        if obj_scale > 0 {
            for (idx, &v) in vars.iter().enumerate() {
                let c = costs.get(idx).copied().unwrap_or(0);
                if c != 0
                    && let Some(sc) = c.checked_mul(obj_scale)
                {
                    obj_terms.push((v, sc));
                }
            }
        }
    }

    builder
        .set_objective(raw::RawSense::Minimize, obj_terms)
        .ok()?;
    let opts = solver::LpOptions::new().with_presolve(solver::PresolveMode::Off);
    let mut lp = builder.build_with_options(opts).ok()?;
    let primals = lp
        .solve_steered_primals(2_000, frame.clock_mut(), cancel)
        .ok()??;

    Some(
        vars.iter()
            .map(|v| primals.get(v.index()).copied().unwrap_or(0.0))
            .collect(),
    )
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
}
